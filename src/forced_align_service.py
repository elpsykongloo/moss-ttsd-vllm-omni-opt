"""Serve native Transformers forced alignment with balanced, pipelined GPU batch workers."""

import asyncio
import multiprocessing
import os
import queue as std_queue
import tempfile
import threading
import time
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


class Timestamp(TypedDict):
    text: str
    start_time: float
    end_time: float


class AlignRequest(BaseModel):
    audio: str
    text: str = Field(min_length=1)
    language: str = Field(pattern="^(Chinese|English)$")


@dataclass
class AlignmentTask:
    request: AlignRequest
    future: asyncio.Future[list[Timestamp]]


def _allowed_roots() -> list[Path]:
    roots = [
        Path.cwd().resolve(),
        Path("/tmp").resolve(),
        Path(tempfile.gettempdir()).resolve(),
    ]
    raw = os.environ.get("ALIGN_ALLOWED_DIRS", "")
    for item in raw.split(":"):
        item = item.strip()
        if item:
            roots.append(Path(item).resolve())
    return roots


def _is_path_allowed(audio: Path, roots: list[Path]) -> bool:
    return any(audio.is_relative_to(root) for root in roots)


def _gpu_worker_main(
    model_path: str,
    gpu: int,
    req_q: multiprocessing.Queue,
    resp_q: multiprocessing.Queue,
    cache_cleanup_mib: int,
    prep_threads: int,
) -> None:
    """Dedicated GPU worker with overlapped CPU-prep -> GPU-forward -> CPU-decode."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    import torch
    from transformers import AutoModelForTokenClassification, AutoProcessor

    torch.set_num_threads(2)
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForTokenClassification.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        local_files_only=True,
    ).eval()

    resp_q.put(
        (
            "ready",
            {
                "gpu": str(gpu),
                "model": model.config.architectures,
                "allocated_bytes": int(torch.cuda.memory_allocated()),
                "reserved_bytes": int(torch.cuda.memory_reserved()),
            },
        )
    )

    prep_out_q: std_queue.Queue[Any] = std_queue.Queue(maxsize=4)
    decode_in_q: std_queue.Queue[Any] = std_queue.Queue(maxsize=4)
    cleanup_bytes = cache_cleanup_mib * 1024 * 1024 if cache_cleanup_mib > 0 else 0
    ts_token_id = model.config.timestamp_token_id

    def prep_loop() -> None:
        while True:
            item = req_q.get()
            if item is None:
                prep_out_q.put(None)
                return
            batch_id, batch_reqs = item
            try:
                inputs, words = processor.prepare_forced_aligner_inputs(
                    audio=[r["audio"] for r in batch_reqs],
                    transcript=[r["text"] for r in batch_reqs],
                    language=[r["language"] for r in batch_reqs],
                )
                prep_out_q.put((batch_id, inputs, words, None))
            except Exception as exc:
                prep_out_q.put((batch_id, None, None, exc))

    def decode_loop() -> None:
        while True:
            item = decode_in_q.get()
            if item is None:
                return
            batch_id, logits_cpu, input_ids_cpu, words, err = item
            if err is not None:
                resp_q.put(("result", batch_id, None, err))
                continue
            try:
                timestamps = processor.decode_forced_alignment(
                    logits=logits_cpu,
                    input_ids=input_ids_cpu,
                    word_lists=words,
                    timestamp_token_id=ts_token_id,
                )
                resp_q.put(("result", batch_id, timestamps, None))
            except Exception as exc:
                resp_q.put(("result", batch_id, None, exc))

    prep_thread = threading.Thread(target=prep_loop, daemon=True)
    decode_thread = threading.Thread(target=decode_loop, daemon=True)
    prep_thread.start()
    decode_thread.start()

    try:
        while True:
            item = prep_out_q.get()
            if item is None:
                decode_in_q.put(None)
                break
            batch_id, inputs, words, err = item
            if err is not None:
                decode_in_q.put((batch_id, None, None, None, err))
                continue
            try:
                input_ids_cpu = inputs["input_ids"].cpu()
                inputs_gpu = inputs.to(model.device, model.dtype, non_blocking=True)
                with torch.inference_mode():
                    outputs = model(**inputs_gpu)
                logits_cpu = outputs.logits.to("cpu", non_blocking=False)
                del inputs_gpu, outputs, inputs
                if cleanup_bytes and torch.cuda.memory_reserved() > cleanup_bytes:
                    torch.cuda.empty_cache()
                decode_in_q.put((batch_id, logits_cpu, input_ids_cpu, words, None))
            except Exception as exc:
                torch.cuda.empty_cache()
                decode_in_q.put((batch_id, None, None, None, exc))
    finally:
        prep_thread.join(timeout=5.0)
        decode_thread.join(timeout=5.0)


class _GpuAlignWorker:
    def __init__(
        self,
        gpu: int,
        model_path: str,
        batch_size: int,
        concurrency: int,
        batch_wait_s: float,
        cache_cleanup_mib: int,
    ) -> None:
        self.gpu = gpu
        self.batch_size = batch_size
        self.batch_wait_s = batch_wait_s
        self.queue: asyncio.Queue[AlignmentTask] = asyncio.Queue(maxsize=concurrency)
        self.in_flight: int = 0
        self.status: dict[str, object] = {"gpu": str(gpu)}
        ctx = multiprocessing.get_context("spawn")
        self._req_q: multiprocessing.Queue = ctx.Queue(maxsize=8)
        self._resp_q: multiprocessing.Queue = ctx.Queue(maxsize=16)
        self._proc = ctx.Process(
            target=_gpu_worker_main,
            args=(model_path, gpu, self._req_q, self._resp_q, cache_cleanup_mib, 2),
            daemon=True,
        )
        self._pending_batches: dict[int, list[AlignmentTask]] = {}
        self._next_batch_id = 0
        self._loop: asyncio.AbstractEventLoop | None = None
        self._reader_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self.task: asyncio.Task[None] | None = None

    def start_process(self) -> None:
        self._proc.start()

    def wait_ready(self) -> dict[str, object]:
        kind, payload = self._resp_q.get(timeout=300)
        if kind != "ready":
            raise RuntimeError(f"Unexpected worker message on GPU {self.gpu}: {kind}")
        self.status = payload
        return payload

    def start_async_loops(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._reader_thread = threading.Thread(target=self._resp_reader, daemon=True)
        self._reader_thread.start()
        self.task = asyncio.create_task(self._dispatch_loop())

    def _resp_reader(self) -> None:
        assert self._loop is not None
        while not self._stop_event.is_set():
            try:
                msg = self._resp_q.get(timeout=0.5)
            except std_queue.Empty:
                if not self._proc.is_alive():
                    self._loop.call_soon_threadsafe(self._fail_all, RuntimeError(f"Align worker GPU {self.gpu} died"))
                    return
                continue
            if msg is None:
                return
            _, batch_id, timestamps, err = msg
            self._loop.call_soon_threadsafe(
                self._complete_batch, batch_id, timestamps, err
            )

    def _fail_all(self, error: Exception) -> None:
        for batch in list(self._pending_batches.values()):
            for task in batch:
                if not task.future.done():
                    task.future.set_exception(error)
        self._pending_batches.clear()

    def _complete_batch(
        self,
        batch_id: int,
        timestamps: list[list[Timestamp]] | None,
        err: Exception | None,
    ) -> None:
        batch = self._pending_batches.pop(batch_id, None)
        if not batch:
            return
        try:
            if err is not None:
                for task in batch:
                    if not task.future.done():
                        task.future.set_exception(err)
            else:
                assert timestamps is not None
                for task, alignment in zip(batch, timestamps, strict=True):
                    if not task.future.done():
                        task.future.set_result(alignment)
        finally:
            self.in_flight -= len(batch)
            for _ in batch:
                self.queue.task_done()

    async def _dispatch_loop(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            first = await self.queue.get()
            pending = [first]
            if self.batch_size > 1 and self.batch_wait_s > 0:
                deadline = time.perf_counter() + self.batch_wait_s
                while len(pending) < self.batch_size:
                    while len(pending) < self.batch_size and not self.queue.empty():
                        pending.append(self.queue.get_nowait())
                    if len(pending) >= self.batch_size:
                        break
                    rem = deadline - time.perf_counter()
                    if rem <= 0:
                        break
                    try:
                        nxt = await asyncio.wait_for(self.queue.get(), timeout=rem)
                        pending.append(nxt)
                    except asyncio.TimeoutError:
                        break
            else:
                while len(pending) < self.batch_size and not self.queue.empty():
                    pending.append(self.queue.get_nowait())

            self._next_batch_id += 1
            batch_id = self._next_batch_id
            self._pending_batches[batch_id] = pending
            payload = [task.request.model_dump() for task in pending]
            await loop.run_in_executor(None, self._req_q.put, (batch_id, payload))

    async def shutdown(self) -> None:
        self._stop_event.set()
        if self.task is not None:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
        try:
            self._req_q.put_nowait(None)
        except Exception:
            pass
        self._proc.join(timeout=10.0)
        if self._proc.is_alive():
            self._proc.terminate()
            self._proc.join(timeout=5.0)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    model_path = os.environ["ALIGN_MODEL"]
    gpu_ids = [
        int(value.strip())
        for value in os.environ.get("ALIGN_GPUS", "0,1,2,3,4,5,6,7").split(",")
        if value.strip()
    ]
    concurrency = int(os.environ.get("ALIGN_CONCURRENCY", "256"))
    batch_size = int(os.environ.get("ALIGN_BATCH_SIZE", "4"))
    batch_wait_ms = float(os.environ.get("ALIGN_BATCH_WAIT_MS", "5"))
    cache_cleanup_mib = int(os.environ.get("ALIGN_CACHE_CLEANUP_MIB", "8192"))
    if not 1 <= concurrency <= 4096 or batch_size < 1:
        raise ValueError("Alignment concurrency must be 1..4096 and batch size positive")

    app.state.concurrency = concurrency
    app.state.capacity = asyncio.Semaphore(concurrency)
    app.state.allowed_roots = _allowed_roots()
    app.state.rr_cursor = 0

    workers = [
        _GpuAlignWorker(
            gpu=gpu,
            model_path=model_path,
            batch_size=batch_size,
            concurrency=concurrency,
            batch_wait_s=batch_wait_ms / 1000.0,
            cache_cleanup_mib=cache_cleanup_mib,
        )
        for gpu in gpu_ids
    ]
    for w in workers:
        w.start_process()

    loop = asyncio.get_running_loop()
    try:
        with ThreadPoolExecutor(max_workers=len(workers)) as init_pool:
            app.state.workers_meta = await asyncio.gather(
                *(loop.run_in_executor(init_pool, w.wait_ready) for w in workers)
            )
        for w in workers:
            w.start_async_loops(loop)
        app.state.align_workers = workers
        app.state.workers = app.state.workers_meta
        app.state.tasks = [w.task for w in workers if w.task is not None]
        yield
    finally:
        await asyncio.gather(*(w.shutdown() for w in workers), return_exceptions=True)


app = FastAPI(lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, object]:
    for w in app.state.align_workers:
        if (w.task is not None and w.task.done()) or not w._proc.is_alive():
            raise HTTPException(
                status_code=503, detail=f"Alignment batch worker GPU {w.gpu} stopped"
            )
    return {
        "status": "healthy",
        "concurrency": app.state.concurrency,
        "workers": [
            {**w.status, "in_flight": w.in_flight, "qsize": w.queue.qsize()}
            for w in app.state.align_workers
        ],
    }


def _select_worker(app_state: Any) -> _GpuAlignWorker:
    workers: list[_GpuAlignWorker] = app_state.align_workers
    n = len(workers)
    start = app_state.rr_cursor
    best = workers[start]
    best_idx = start
    best_load = best.in_flight
    for offset in range(1, n):
        idx = (start + offset) % n
        load = workers[idx].in_flight
        if load < best_load:
            best_load = load
            best_idx = idx
            best = workers[idx]
    app_state.rr_cursor = (best_idx + 1) % n
    return best


@app.post("/align")
async def align(request: AlignRequest) -> dict[str, object]:
    audio = Path(request.audio).resolve()
    if not _is_path_allowed(audio, app.state.allowed_roots):
        raise HTTPException(
            status_code=422, detail="Audio must be inside the project or allowed temp dir"
        )
    if not audio.is_file():
        raise HTTPException(status_code=422, detail="Audio file does not exist")
    async with app.state.capacity:
        future: asyncio.Future[list[Timestamp]] = (
            asyncio.get_running_loop().create_future()
        )
        worker = _select_worker(app.state)
        worker.in_flight += 1
        worker_task = worker.task
        assert worker_task is not None
        try:
            await worker.queue.put(AlignmentTask(request, future))
        except BaseException:
            worker.in_flight -= 1
            raise
        await asyncio.wait((future, worker_task), return_when=asyncio.FIRST_COMPLETED)
        if worker_task.done() and not future.done():
            worker_task.result()
            raise HTTPException(
                status_code=503, detail="Alignment batch worker stopped"
            )
        timestamps = await future
        return {"timestamps": timestamps}
