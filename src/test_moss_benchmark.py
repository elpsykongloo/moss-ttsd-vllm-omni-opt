import asyncio
import hashlib
import io
import json
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np
import soundfile as sf

from src.moss_chunkwise import format_tts_input_text, main, parse_settings, select_reference_pair


class MossBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.project_root = Path(__file__).resolve().parents[1]
        launch = subprocess.run(
            [
                "bash",
                "-c",
                'exec() { printf "%s\\0" "$@"; }; entrypoint=$1; shift; source "$entrypoint"',
                "capture-launch",
                str(cls.project_root / "scripts/chunkwise"),
            ],
            cwd=cls.project_root / ".cache",
            capture_output=True,
            text=True,
            check=True,
        )
        cls.launch_arguments = launch.stdout.split("\0")[:-1]
        cls.settings = parse_settings(cls.launch_arguments[3:])

    @staticmethod
    def _make_test_references(root: Path, cn_id: str, en_id: str) -> Path:
        ref_root = root / "tts-references"
        audio_dir = ref_root / "registered"
        audio_dir.mkdir(parents=True, exist_ok=True)
        entries = []
        for lang, ref_id in (("CN", cn_id), ("CN", "test-cn-other"), ("EN", en_id), ("EN", "test-en-other")):
            wav_path = audio_dir / f"{ref_id}.wav"
            sf.write(wav_path, np.full(2400, 0.05, dtype=np.float32), 24000, format="WAV", subtype="PCM_16")
            digest = hashlib.sha256(wav_path.read_bytes()).hexdigest()
            entries.append(
                {
                    "id": ref_id,
                    "language": lang,
                    "path": f"registered/{ref_id}.wav",
                    "sha256": digest,
                }
            )
        (ref_root / "references.json").write_text(
            json.dumps({"references": entries}), encoding="utf-8"
        )
        return ref_root

    def test_single_reference_is_used_for_both_speakers(self) -> None:
        reference = {"id": "single-cn-voice"}
        self.assertEqual(
            select_reference_pair([reference], "row-id"), (reference, reference)
        )

    def test_multiple_references_remain_distinct_and_deterministic(self) -> None:
        references = [{"id": "voice-a"}, {"id": "voice-b"}, {"id": "voice-c"}]
        selected = select_reference_pair(references, "row-id")
        self.assertEqual(selected, select_reference_pair(references, "row-id"))
        self.assertNotEqual(selected[0]["id"], selected[1]["id"])

    def test_two_chinese_references_assign_distinct_speakers(self) -> None:
        references = [{"id": "existing-cn"}, {"id": "new-cn"}]
        selected = select_reference_pair(references, "chinese-row")
        self.assertEqual({voice["id"] for voice in selected}, {"existing-cn", "new-cn"})

    def test_configured_speaker_two_is_fixed_and_speaker_one_is_other_voice(
        self,
    ) -> None:
        references = [
            {"id": "questioner-a"},
            {"id": "assistant-fixed"},
            {"id": "questioner-b"},
        ]
        selected = select_reference_pair(references, "row-id", "assistant-fixed")
        self.assertEqual(selected[1]["id"], "assistant-fixed")
        self.assertNotEqual(selected[0]["id"], "assistant-fixed")
        self.assertEqual(
            selected,
            select_reference_pair(references, "row-id", "assistant-fixed"),
        )

    def test_work_queue_round_robins_across_datasets(self) -> None:
        audio_buffer = io.BytesIO()
        sf.write(audio_buffer, np.full(24000, 0.1), 24000, format="WAV")
        audio = audio_buffer.getvalue()
        aligned_datasets = []

        def respond(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                return httpx.Response(200, json={"status": "healthy"})
            if request.url.path == "/v1/audio/speech":
                return httpx.Response(200, content=audio)
            payload = json.loads(request.content)
            text = payload["text"]
            dataset = "alpha" if "alpha" in text else "beta"
            aligned_datasets.append(dataset)
            tokens = text.split()
            return httpx.Response(
                200,
                json={
                    "timestamps": [
                        {
                            "text": token,
                            "start_time": index * 0.5,
                            "end_time": index * 0.5 + 0.2,
                        }
                        for index, token in enumerate(tokens)
                    ]
                },
            )

        client_type = httpx.AsyncClient
        transport = httpx.MockTransport(respond)
        project_cache = Path(".cache/tmp").resolve()
        project_cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=project_cache) as temporary:
            temporary_root = Path(temporary)
            input_root = temporary_root / "data"
            for dataset in ("alpha", "beta"):
                dataset_root = input_root / dataset
                dataset_root.mkdir(parents=True)
                records = [
                    {
                        "id": f"{dataset}-{index}",
                        "language": "EN",
                        "people": [{"people_id": 0}, {"people_id": 1}],
                        "complete_content": [
                            {"people_id": 0, "text": dataset},
                            {"people_id": 1, "text": "reply"},
                        ],
                    }
                    for index in range(10)
                ]
                (dataset_root / "distilled.jsonl").write_text(
                    "".join(json.dumps(record) + "\n" for record in records),
                    encoding="utf-8",
                )
            ref_root = self._make_test_references(
                temporary_root,
                self.settings.speaker_two_cn_reference_id,
                self.settings.speaker_two_en_reference_id,
            )
            settings = replace(
                self.settings,
                input_root=input_root,
                reference_root=ref_root,
                output_path=temporary_root / "output",
                concurrency=1,
                flush_every=1,
            )
            with patch(
                "src.moss_chunkwise.httpx.AsyncClient",
                side_effect=lambda **kwargs: client_type(transport=transport, **kwargs),
            ):
                asyncio.run(main(settings))

        self.assertEqual(aligned_datasets[:8], ["alpha", "beta"] * 4)

    def test_all_datasets_process_every_row_and_resume_skips_published_ids(
        self,
    ) -> None:
        audio_buffer = io.BytesIO()
        sf.write(audio_buffer, np.full(24000, 0.1), 24000, format="WAV")
        audio = audio_buffer.getvalue()
        calls = {"tts": 0}
        audio_paths = []
        should_fail = {"once": True}

        async def respond(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                return httpx.Response(200, json={"status": "healthy"})
            if request.url.path == "/v1/audio/speech":
                self.assertEqual(
                    json.loads(request.content)["extra_params"],
                    {
                        "temperature": 1.0,
                        "top_p": 0.9,
                        "top_k": 50,
                        "audio_temperature": 1.1,
                        "audio_top_p": 0.85,
                        "audio_top_k": 30,
                        "audio_repetition_penalty": 1.1,
                    },
                )
                calls["tts"] += 1
                await asyncio.sleep(0)
                if (
                    "Failure" in json.loads(request.content)["input"]
                    and should_fail["once"]
                ):
                    should_fail["once"] = False
                    return httpx.Response(500, json={"error": "temporary failure"})
                return httpx.Response(200, content=audio)
            payload = json.loads(request.content)
            self.assertTrue(Path(payload["audio"]).exists())
            audio_paths.append(Path(payload["audio"]))
            tokens = payload["text"].split()
            return httpx.Response(
                200,
                json={
                    "timestamps": [
                        {
                            "text": token,
                            "start_time": index * 0.5,
                            "end_time": index * 0.5 + 0.2,
                        }
                        for index, token in enumerate(tokens)
                    ]
                },
            )

        client_type = httpx.AsyncClient
        transport = httpx.MockTransport(respond)
        project_cache = Path(".cache/tmp").resolve()
        project_cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=project_cache) as temporary:
            temporary_root = Path(temporary)
            input_root = temporary_root / "data"
            output = temporary_root / "standard"
            for dataset, row_count in (("alpha", 61), ("beta", 2)):
                dataset_root = input_root / dataset
                dataset_root.mkdir(parents=True)
                source = dataset_root / "distilled_test.jsonl"
                records = [
                    {
                        "id": f"{dataset}-{index}",
                        "language": "EN" if dataset == "alpha" else "CN",
                        "people": [{"people_id": 0}, {"people_id": 1}],
                        "complete_content": [
                            {"people_id": 0, "text": "Hello"},
                            {"people_id": 1, "text": "Hi"},
                        ],
                    }
                    for index in range(row_count)
                ]
                source.write_text(
                    "".join(
                        json.dumps(record) + "\n" for record in [*records, records[0]]
                    ),
                    encoding="utf-8",
                )
                if dataset == "beta":
                    failed_record = dict(records[0])
                    failed_record["id"] = "retry-row"
                    failed_record["complete_content"] = [
                        {"people_id": 0, "text": "Failure"},
                        {"people_id": 1, "text": "Hi"},
                    ]
                    second_source = dataset_root / "distilled_second.jsonl"
                    second_source.write_text(
                        json.dumps(records[0]) + "\n" + json.dumps(failed_record),
                        encoding="utf-8",
                    )
                    incomplete_source = dataset_root / "distilled_in_progress.jsonl"
                    incomplete_source.write_text('{"id":', encoding="utf-8")
            ref_root = self._make_test_references(
                temporary_root,
                self.settings.speaker_two_cn_reference_id,
                self.settings.speaker_two_en_reference_id,
            )
            settings = replace(
                self.settings,
                input_root=input_root,
                reference_root=ref_root,
                output_path=output,
                concurrency=256,
                flush_every=10,
                retry_attempts=1,
            )
            with patch(
                "src.moss_chunkwise.httpx.AsyncClient",
                side_effect=lambda **kwargs: client_type(transport=transport, **kwargs),
            ):
                with self.assertRaises(SystemExit) as failure:
                    asyncio.run(main(settings))
                self.assertEqual(failure.exception.code, 1)
                self.assertEqual(calls["tts"], 64)
                asyncio.run(main(settings))
                self.assertEqual(calls["tts"], 65)
                asyncio.run(main(settings))
                self.assertEqual(calls["tts"], 65)
                new_record = dict(records[0], id="beta-new")
                with source.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(new_record) + "\n")
                asyncio.run(main(settings))
                self.assertEqual(calls["tts"], 66)

            alpha_rows = (output / "standard/alpha.jsonl").read_text().splitlines()
            beta_rows = (output / "standard/beta.jsonl").read_text().splitlines()
            self.assertEqual(len(alpha_rows), 61)
            self.assertEqual(len(beta_rows), 4)
            self.assertEqual(len({json.loads(row)["id"] for row in beta_rows}), 4)
            self.assertEqual(incomplete_source.read_text(encoding="utf-8"), '{"id":')
            self.assertTrue(all(json.loads(row)["ready"] for row in alpha_rows))
            for row in alpha_rows + beta_rows:
                exported = json.loads(row)
                self.assertFalse(exported["audio_retained"])
                self.assertEqual(exported["audio_path"], [])
            self.assertFalse((output / "standard/audio").exists())
            self.assertTrue(all(not audio_path.exists() for audio_path in audio_paths))

    def test_dataset_selection_limits_processing_to_configured_dataset(self) -> None:
        audio_buffer = io.BytesIO()
        sf.write(audio_buffer, np.full(24000, 0.1), 24000, format="WAV")
        audio = audio_buffer.getvalue()
        tts_calls = []
        audio_paths = []
        align_calls = []

        def respond(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                return httpx.Response(200, json={"status": "healthy"})
            if request.url.path == "/v1/audio/speech":
                tts_calls.append(request.url.path)
                return httpx.Response(200, content=audio)
            payload = json.loads(request.content)
            audio_paths.append(Path(payload["audio"]))
            align_calls.append(request.url.path)
            if len(align_calls) == 1:
                return httpx.Response(200, json={"timestamps": "invalid"})
            tokens = payload["text"].split()
            return httpx.Response(
                200,
                json={
                    "timestamps": [
                        {
                            "text": token,
                            "start_time": index * 0.5,
                            "end_time": index * 0.5 + 0.2,
                        }
                        for index, token in enumerate(tokens)
                    ]
                },
            )

        client_type = httpx.AsyncClient
        transport = httpx.MockTransport(respond)
        project_cache = Path(".cache/tmp").resolve()
        project_cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=project_cache) as temporary:
            temporary_root = Path(temporary)
            input_root = temporary_root / "data"
            for dataset in ("alpha", "beta"):
                dataset_root = input_root / dataset
                dataset_root.mkdir(parents=True)
                source = dataset_root / "distilled_test.jsonl"
                record = {
                    "id": dataset,
                    "language": "EN",
                    "people": [{"people_id": 0}, {"people_id": 1}],
                    "complete_content": [
                        {"people_id": 0, "text": "Hello"},
                        {"people_id": 1, "text": "Hi"},
                    ],
                }
                source.write_text(json.dumps(record) + "\n", encoding="utf-8")
            output = temporary_root / "standard"
            (output / "standard").mkdir(parents=True)
            (output / "standard/beta.jsonl").write_bytes(b'{"id":"interrupted"')
            ref_root = self._make_test_references(
                temporary_root,
                self.settings.speaker_two_cn_reference_id,
                self.settings.speaker_two_en_reference_id,
            )
            settings = replace(
                self.settings,
                input_root=input_root,
                reference_root=ref_root,
                datasets=("beta",),
                output_path=output,
                concurrency=2,
                retry_delay_seconds=0,
            )
            with patch(
                "src.moss_chunkwise.httpx.AsyncClient",
                side_effect=lambda **kwargs: client_type(transport=transport, **kwargs),
            ):
                asyncio.run(main(settings))

            self.assertEqual(len(tts_calls), 2)
            self.assertFalse((output / "standard/alpha.jsonl").exists())
            self.assertEqual(
                len((output / "standard/beta.jsonl").read_text().splitlines()), 1
            )
            exported = json.loads(
                (output / "standard/beta.jsonl").read_text().splitlines()[0]
            )
            self.assertFalse(exported["audio_retained"])
            self.assertEqual(exported["audio_path"], [])
            self.assertFalse((output / "standard/audio").exists())
            self.assertTrue(all(not audio_path.exists() for audio_path in audio_paths))

    def test_retain_audio_encodes_bit_exact_pcm16_flac(self) -> None:
        t = np.arange(24000, dtype=np.float64) / 24000.0
        orig_pcm16 = np.round(
            18000.0 * np.sin(2.0 * np.pi * 440.0 * t)
            + 9000.0 * np.cos(2.0 * np.pi * 1234.5 * t)
        ).astype(np.int16)
        audio_buffer = io.BytesIO()
        sf.write(audio_buffer, orig_pcm16, 24000, format="WAV", subtype="PCM_16")
        audio = audio_buffer.getvalue()
        audio_paths = []

        def respond(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                return httpx.Response(200, json={"status": "healthy"})
            if request.url.path == "/v1/audio/speech":
                return httpx.Response(200, content=audio)
            payload = json.loads(request.content)
            audio_paths.append(Path(payload["audio"]))
            tokens = payload["text"].split()
            return httpx.Response(
                200,
                json={
                    "timestamps": [
                        {
                            "text": token,
                            "start_time": index * 0.4,
                            "end_time": index * 0.4 + 0.2,
                        }
                        for index, token in enumerate(tokens)
                    ]
                },
            )

        client_type = httpx.AsyncClient
        transport = httpx.MockTransport(respond)
        project_cache = Path(".cache/tmp").resolve()
        project_cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=project_cache) as temporary:
            temporary_root = Path(temporary)
            input_root = temporary_root / "data"
            dataset_root = input_root / "beta"
            dataset_root.mkdir(parents=True)
            record = {
                "id": "beta-flac-1",
                "language": "EN",
                "people": [{"people_id": 0}, {"people_id": 1}],
                "complete_content": [
                    {"people_id": 0, "text": "Hello"},
                    {"people_id": 1, "text": "Hi"},
                ],
            }
            (dataset_root / "distilled_test.jsonl").write_text(
                json.dumps(record) + "\n", encoding="utf-8"
            )
            output = temporary_root / "output"
            ref_root = self._make_test_references(
                temporary_root,
                self.settings.speaker_two_cn_reference_id,
                self.settings.speaker_two_en_reference_id,
            )
            settings = replace(
                self.settings,
                input_root=input_root,
                reference_root=ref_root,
                datasets=("beta",),
                output_path=output,
                concurrency=2,
                flush_every=1,
                retain_audio=True,
                retry_delay_seconds=0,
            )
            with patch(
                "src.moss_chunkwise.httpx.AsyncClient",
                side_effect=lambda **kwargs: client_type(transport=transport, **kwargs),
            ):
                asyncio.run(main(settings))

            exported = json.loads(
                (output / "standard/beta.jsonl").read_text().splitlines()[0]
            )
            self.assertTrue(exported["audio_retained"])
            self.assertEqual(
                exported["audio_path"], ["standard/audio/beta/beta-flac-1.flac"]
            )
            flac_path = output / exported["audio_path"][0]
            self.assertTrue(flac_path.is_file())
            info = sf.info(str(flac_path))
            self.assertEqual(info.format, "FLAC")
            self.assertEqual(info.subtype, "PCM_16")
            self.assertEqual(info.samplerate, 24000)
            self.assertEqual(info.channels, 1)
            decoded_pcm16, decoded_sr = sf.read(str(flac_path), dtype="int16")
            self.assertEqual(decoded_sr, 24000)
            self.assertTrue(np.array_equal(orig_pcm16, decoded_pcm16))
            self.assertTrue(all(not audio_path.exists() for audio_path in audio_paths))

    def test_runtime_arguments_are_rejected(self) -> None:
        response = subprocess.run(
            [
                "bash",
                str(self.project_root / "scripts/chunkwise"),
                "--concurrency",
                "8",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(response.returncode, 2)
        self.assertIn("Usage:", response.stderr)

    def test_shell_supplies_all_chunkwise_defaults(self) -> None:
        self.assertEqual(self.launch_arguments[1:3], ["-m", "src.moss_chunkwise"])
        self.assertEqual(self.settings.input_root, Path("data"))
        self.assertEqual(self.settings.datasets, ())
        self.assertEqual(self.settings.output_path, Path("chunkwise_data"))
        self.assertEqual(self.settings.concurrency, 1024)
        self.assertEqual(self.settings.flush_every, 64)
        self.assertEqual(self.settings.temporary_root, Path("/tmp/moss_chunkwise_opt"))
        self.assertEqual(self.settings.deployment_config, Path("configs/moss-ttsd-1gpu-opt.yaml"))
        self.assertEqual(self.settings.ref_audio_mode, "file")
        self.assertFalse(self.settings.retain_audio)
        self.assertEqual(
            self.settings.tts_url,
            ",".join(f"http://127.0.0.1:{p}" for p in range(8100, 8108)),
        )
        self.assertEqual(self.settings.tts_temperature, 1.0)
        self.assertEqual(self.settings.tts_top_p, 0.9)
        self.assertEqual(self.settings.tts_top_k, 50)
        self.assertEqual(self.settings.audio_temperature, 1.1)
        self.assertEqual(self.settings.audio_top_p, 0.85)
        self.assertEqual(self.settings.audio_top_k, 30)
        self.assertEqual(self.settings.audio_repetition_penalty, 1.1)
        self.assertEqual(self.settings.cleanup_interval_seconds, 600)

    def test_audio_sampling_overrides_forwarded_in_extra_params(self) -> None:
        audio_buffer = io.BytesIO()
        sf.write(audio_buffer, np.full(24000, 0.1), 24000, format="WAV")
        audio = audio_buffer.getvalue()
        captured_extra_params = []

        def respond(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                return httpx.Response(200, json={"status": "healthy"})
            if request.url.path == "/v1/audio/speech":
                captured_extra_params.append(json.loads(request.content)["extra_params"])
                return httpx.Response(200, content=audio)
            payload = json.loads(request.content)
            tokens = payload["text"].split()
            return httpx.Response(
                200,
                json={
                    "timestamps": [
                        {
                            "text": token,
                            "start_time": index * 0.4,
                            "end_time": index * 0.4 + 0.2,
                        }
                        for index, token in enumerate(tokens)
                    ]
                },
            )

        client_type = httpx.AsyncClient
        transport = httpx.MockTransport(respond)
        project_cache = Path(".cache/tmp").resolve()
        project_cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=project_cache) as temporary:
            temporary_root = Path(temporary)
            input_root = temporary_root / "data"
            dataset_root = input_root / "beta"
            dataset_root.mkdir(parents=True)
            record = {
                "id": "beta-audio-sampling-1",
                "language": "EN",
                "people": [{"people_id": 0}, {"people_id": 1}],
                "complete_content": [
                    {"people_id": 0, "text": "Hello"},
                    {"people_id": 1, "text": "Hi"},
                ],
            }
            (dataset_root / "distilled_test.jsonl").write_text(
                json.dumps(record) + "\n", encoding="utf-8"
            )
            parsed = parse_settings(
                self.launch_arguments[3:]
                + [
                    "--audio-temperature",
                    "1.3",
                    "--audio-top-p",
                    "0.85",
                    "--audio-top-k",
                    "40",
                    "--audio-repetition-penalty",
                    "1.15",
                ]
            )
            ref_root = self._make_test_references(
                temporary_root,
                parsed.speaker_two_cn_reference_id,
                parsed.speaker_two_en_reference_id,
            )
            settings = replace(
                parsed,
                input_root=input_root,
                reference_root=ref_root,
                datasets=("beta",),
                output_path=temporary_root / "output",
                concurrency=1,
                flush_every=1,
                retry_delay_seconds=0,
            )
            with patch(
                "src.moss_chunkwise.httpx.AsyncClient",
                side_effect=lambda **kwargs: client_type(transport=transport, **kwargs),
            ):
                asyncio.run(main(settings))
                # Also verify omitting all --audio-* flags leaves audio_* out of extra_params
                omitted = replace(
                    settings,
                    output_path=temporary_root / "output_omitted",
                    audio_temperature=None,
                    audio_top_p=None,
                    audio_top_k=None,
                    audio_repetition_penalty=None,
                )
                asyncio.run(main(omitted))

        self.assertEqual(
            captured_extra_params,
            [
                {
                    "temperature": 1.0,
                    "top_p": 0.9,
                    "top_k": 50,
                    "audio_temperature": 1.3,
                    "audio_top_p": 0.85,
                    "audio_top_k": 40,
                    "audio_repetition_penalty": 1.15,
                },
                {
                    "temperature": 1.0,
                    "top_p": 0.9,
                    "top_k": 50,
                },
            ],
        )

        with self.assertRaises(ValueError):
            asyncio.run(main(replace(settings, audio_temperature=0.0)))
        with self.assertRaises(ValueError):
            asyncio.run(main(replace(settings, audio_top_p=1.5)))
        with self.assertRaises(ValueError):
            asyncio.run(main(replace(settings, audio_top_k=0)))
        with self.assertRaises(ValueError):
            asyncio.run(main(replace(settings, audio_repetition_penalty=0.0)))
        self.assertEqual(self.settings.retry_attempts, 3)

    def test_internal_runner_requires_explicit_configuration(self) -> None:
        with patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit) as failure:
                parse_settings([])
        self.assertEqual(failure.exception.code, 2)

    def test_selected_datasets_survive_argument_parsing(self) -> None:
        arguments = self.launch_arguments[3:]
        index = arguments.index("--datasets") + 1
        arguments[index:index] = ["medlineplus", "dataset with spaces"]
        settings = parse_settings(arguments)
        self.assertEqual(settings.datasets, ("medlineplus", "dataset with spaces"))



    def test_cn_nospace_tags_and_language_continuation(self) -> None:
        cn_msgs = [
            {"people_id": 0, "text": "午休刷喜剧综艺；挺有意思。"},
            {"people_id": 1, "text": "葱油饼真香！"},
        ]
        en_msgs = [
            {"people_id": 0, "text": "Hello there."},
            {"people_id": 1, "text": "Hi!"},
        ]
        self.assertEqual(
            format_tts_input_text(cn_msgs, "CN", normalize=True),
            "[S1]午休刷喜剧综艺，挺有意思。[S2]葱油饼真香！",
        )
        self.assertEqual(
            format_tts_input_text(en_msgs, "EN", normalize=True),
            "[S1] Hello there. [S2] Hi!",
        )
        self.assertIs(self.settings.continuation_cn, False)
        self.assertIs(self.settings.continuation_en, True)

if __name__ == "__main__":
    unittest.main()
