# MOSS-TTSD vLLM-Omni Optimization (`moss-ttsd-vllm-omni-opt`)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Upstream](https://img.shields.io/badge/vllm--omni-v0.34.0%20%40%2006a2882-brightgreen)](patches/vllm-omni/README.md)
[![Hardware](https://img.shields.io/badge/Verified-8x%20NVIDIA%20H200-76B900)](#end-to-end-8x-nvidia-h200-throughput)

**English** | **[简体中文](README_zh.md)**

High-throughput, mathematically lossless serving optimizations, decoupled audio/text sampling (M6), multi-GPU ForcedAlign orchestration, and end-to-end equivalence verification for **[OpenMOSS/MOSS-TTSD-v1.0](https://huggingface.co/OpenMOSS-Team/MOSS-TTSD-v1.0)** on **[vllm-project/vllm-omni](https://github.com/vllm-project/vllm-omni)** (`v0.34.0`, commit `06a2882`).

On **8× NVIDIA H200 (141 GB HBM3e, 700 W TDP)**, this optimization stack pushes sustained end-to-end MOSS-TTSD + Qwen3-ForcedAligner synthesis from **6,250 dialogues/h** (stock `vllm-omni`) to **57,748 dialogues/h** (**9.24×** steady-state, **8.43×** full wall-clock, **99.7%** 8-GPU linear scaling, pinned at **688.3 W/GPU = 98.3% TDP**) with **zero quality degradation** (BF16 Stage 0 + strict IEEE-754 FP32 Stage 1, paired duration shift `-0.15%`, KS `p = 0.9997`).

---

## Key Highlights

- **9.24× Lossless End-to-End Speedup (6,250 → 57,748 dialogues/h)**:
  - Eliminates **5× `O(B·T²)`** full-history tensor copies per decode step and cuts Stage 0 non-backbone hot-path overhead by **~400×** (`~65 ms/step` at `B=32` → `~0.16 ms/step` at `B=128`).
  - Zero-sync UVA GPU slot state (`delay_model_state.py`), Triton fused decode embeddings, GPU delay logits masking, bit-exact 2-token Triton Gumbel sampler (`1.55 ms → 26 µs`), fused FP32 audio-head top-k/top-p sampler (`194 µs → 31 µs`), and Hopper SM90 PDL auto-backbone for `mode=0` FULL CUDA Graph.
  - Stage 1 strict-FP32 codec decoder accelerates **10.8×** (`783 → 8,440 frames/s` at `101.3–107.8 dB` SNR) via fused FP32 `RoPE + RingKVCache` and `LayerScale + Add + LayerNorm` Triton kernels + CUDA Graph capture (`[1, 2, 4, 8, 16]`).
  - User-space `cuda_mps: true` (+28.9% wall-clock speedup with Stage 0/1 overlap), `8×1-GPU` independent instances (+4.9% TTS latency & flat VRAM vs single multi-replica APIServer), and 3-stage pipelined multi-GPU `Qwen3-ForcedAligner`.
- **Decoupled Audio/Text Sampling & Official Model-Card Parity (M6)**:
  - Fixes a stock `vllm-omni` bug where `modeling_moss_tts_talker.py` hardcoded `audio_temp=1.7, top_k=25` and silently ignored YAML/API overrides.
  - Adds per-request / YAML / env `audio_{temperature,top_p,top_k,repetition_penalty,repetition_penalty_window}` with FP32 nucleus filtering and a strictly per-request **`2 KB` GPU bitmask** repetition penalty (`< 6e-8` max probability diff vs official `MOSS-TTSD-v1.0/inference_utils.py`).
  - Verified on a 4-arm 128-dialogue A/B benchmark with independent **`Qwen3-ASR-1.7B-hf`** WER/CER + blind human listening: **Arm D** (100% official `MOSS-TTSD-v1.0` defaults: `text=1.1/0.9/50, rp=1.0`, `audio=1.1/0.9/50, rp=1.1`) achieves **128/128 (100%)** completion, **99.0%** normal 1st-pass, **CN CER 2.65%** (down from `6.56%`), **EN WER 2.60%** (normal **1.83%**), and highest steady-state throughput.
- **Opt-In 100% Bit-Exact Lossless FLAC Audio Retention**:
  - Controlled by `RETAIN_AUDIO=false` (default, **0 GiB** audio disk usage) or `RETAIN_AUDIO=true` (24 kHz `PCM_16` FLAC: **0** sample diffs across `219,492,480` PCM16 samples, **40.87%** storage savings `1.94 TiB → 1.15 TiB` per 324k dialogues, `51.3 ms/file`).
- **Clean Patch-Based Packaging & Full Verification Suite**:
  - All `vllm-omni` changes are packaged as **4 clean `git format-patch` commits** (10 files, `+3,543 / -421` lines) with an automated apply script (`scripts/apply_vllm_omni_patches.sh`) and 3 strict equivalence gates (`verify/`).

---

## Why Stock `vllm-omni` Stalls at ~6,000 Dialogues/h on 8× H200

Simply raising `max_num_seqs` (`16 → 32`) on stock `vllm-omni 0.34.0` (`enforce_eager: true`) barely improves throughput (`~5,000 → ~6,250 dlg/h`, leaving H200 GPUs at only **35% TDP / 247 W**):

1. **`O(B)` Python hot-path wall**: Each decode step runs serial Python loops over the batch (`t_step(B) ≈ 15 ms + 2.0 ms·B` → `~65 ms/step` overhead at `B=32`), completely starving H200 tensor cores.
2. **5× `O(B·T²)` full-history tensor copies**: Every step copies the entire `[1..T]` delay token/audio history across the worker, snapshot, de-delay processor, and Stage 0→1 data plane.
3. **Host-GPU synchronization & 155K vocab sort on audio-only steps**: Audio-only delay steps still ran the full 155K LM head + sort + Gumbel even when only 2 control tokens were valid (`1.55 ms/step`), plus `item()` syncs inside slot bookkeeping.
4. **Stage 1 eager FP32 codec bottleneck**: Stock Stage 1 decoded at only `783 fr/s` (`~62×` realtime), creating backpressure under high Stage 0 concurrency.
5. **Serving & alignment contention**: Single multi-replica APIServer serialized preprocessing; `ForcedAlign` round-robin scheduling piled jobs onto GPU 0/1 (`136.6 GiB` VRAM spike).

---

## Architecture & Optimization Stack

```mermaid
flowchart LR
    Client["Async Multi-Endpoint Client\n(src/moss_chunkwise.py)\nconc=1024, file:// refs, optional FLAC"]
    subgraph TTS["8× Independent 1-GPU MOSS-TTSD Instances (ports 8100–8107, CUDA MPS)"]
        S0["Stage 0: Talker (BF16, FULL CG + PDL)\nB=128, gmu=0.52, PrefixCache\nZero-Sync UVA State + Triton Samplers\nPer-Req 2KB Bitmask RepPenalty"]
        SHM["O(1) Streaming De-Delay\nSHM Connector (cf=50)"]
        S1["Stage 1: Codec Decoder (Strict FP32)\nB=128, gmu=0.22, CG [1,2,4,8,16]\nFused RoPE+RingKV & LS+LN (8,440 fr/s)"]
        S0 --> SHM --> S1
    end
    subgraph Align["Multi-GPU ForcedAlign Service (port 8092)"]
        FA["Qwen3-ForcedAligner-0.6B\nLeast-in-Flight + 3-Stage Pipeline\n8-GPU BS=2 (0.513s mean)"]
    end
    Client -- "Least-in-Flight HTTP" --> TTS
    TTS -- "24 kHz PCM_16 WAV (/tmp)" --> Client
    Client -- "Local /tmp Path" --> Align
    Align -- "320ms Chunkwise JSONL\n(+ Optional Lossless FLAC)" --> Client
```

### Summary of Patches (`patches/vllm-omni/`)

| Patch | Milestone | Scope & Key Changes |
|---|---|---|
| `0001` | **M1–M3** | Eliminates 5× `O(B·T²)` copies (`_DelayCodeRowsSnapshot`, `mm_outputs_fresh_per_step=True`, `has_postprocess=False`, `omni_pooler_payload_include_hidden=False`, `O(1)` streaming de-delay, skip `include_token_history`); adds `RequestOutputKind.FINAL_ONLY`; vectorizes `compute_logits` & `preprocess_decode_batch_mrv2` (+ Triton `audio_embed` + prefix-cache `_omni_num_computed_tokens` `ref_offset` bugfix); batched audio sampling; Stage 1 FP32 `_ResidualQ` LUT + shared RoPE/mask + unlocked `_gpu_stream_output` + batched multi-chunk decode; drops unused API `audio_tokenizer.decoder` (`-4 GiB`) & offloads `proc(...)` to `asyncio.to_thread`. |
| `0002` | **M4–M5** | **M4**: Zero-sync UVA GPU slot state (`delay_model_state.py`, `15 µs`), `fused_decode_embed` (`20 µs`), GPU `apply_delay_logits_mask` (`0.0` diff), bit-exact 2-token Triton Gumbel sampler `sample_delay_audio_2tok` (`26 µs` vs `1.55 ms`). **M5**: Fused FP32 `sample_audio_head_topk` (`194 µs → 31 µs`), Stage 1 strict-FP32 fused `RoPE+RingKVCache` & `LayerScale+Add+LN` (`codec_ring_kernels.py`, `8,440 fr/s`, `101–108 dB` SNR), Hopper SM90 PDL auto-backbone (`MOSS_DELAY_USE_PDL_BACKBONE=auto`) for `mode=0` FULL CUDA Graph. |
| `0003` | **M6** | Decoupled `audio_{temperature,top_p,top_k,repetition_penalty,repetition_penalty_window}` + text overrides (`request > YAML extra_args > env > defaults`), FP32 nucleus `top_p`, strictly per-request `(capacity, n_vq, 32)` `int32` bitmask repetition penalty (`2 KB`/req, `uint32` bit-31 safe). |
| `0004` | **M6 fix** | Ensures `update_seen_mask=any_rp` keeps updating bitmasks for `window=0` slots in mixed-window batches. |

---

## Benchmarks & Equivalence Verification

### End-to-End 8× NVIDIA H200 Throughput

All runs execute the full **MOSS-TTSD v1.0 → 24 kHz WAV → Qwen3-ForcedAligner-0.6B → 320 ms chunkwise JSONL** pipeline with zero quality/alignment gate relaxations (`diff tts_align_chunks.py == 0`, BF16 Stage 0, strict FP32 Stage 1).

| Configuration | Dataset (`conc`) | Steady-State (`dlg/h`) | Wall-Clock (`dlg/h`) | Codec Throughput (`fr/s/GPU`) | GPU Power (Mean / Max) | Peak VRAM (`GiB`) |
|---|---|---:|---:|---:|---:|---:|
| **Stock `vllm-omni 0.34.0`** (`eager`, `B=32`, 1×8-rep) | `prod_512` (`256`) | `6,250.0` (`1.00×`) | `4,138.6` (`1.00×`) | `387.4` | `247.2 W` (35% TDP) | `136.6` (GPU0 pile-up) |
| **Optimized Lossless (M1–M5 + CG + MPS + 8×1-GPU)** | `prod_512` (`1024`) | `79,386.3` *(burst)* | `17,641.3` (`4.26×`) | `4,758.5` *(burst)* | `490–530 W` | `120–125` (flat) |
| **Optimized Lossless (Sustained Peak)** | `prod_2048` (`1024`) | **`57,748.0` (`9.24×`)** | **`34,886.2` (`8.43×`)** | **`3,576.4` (`9.23×`)** | **`688.3 W / 699.8 W` (98.3% TDP)** | **`120.1–124.5` (`-12.0 GiB`)** |

> **Scaling & Ablation Notes**:
> - **8-GPU Linear Scaling**: **99.7%** scaling efficiency across 8× NVIDIA H200 (`5,507 W` aggregate power).
> - **User-Space CUDA MPS (`cuda_mps: true`)**: `+28.9%` wall-clock speedup (`511 W → 626 W`) by overlapping Stage 0 and Stage 1 CUDA streams.
> - **Topology (`8×1-GPU` vs `1×N-replica`)**: `+4.9%` faster TTS mean latency and `+6.7%` faster p50, eliminating single-APIServer event-loop serialization.
> - **ForcedAlign (`Qwen3-ForcedAligner-0.6B`)**: 8-GPU `BS=2` sustains `0.513 s` mean latency (`1 GPU BS=2 = 20.9k dlg/h`, `2 GPU BS=4 = 35.4k dlg/h`).

### Strict Lossless Equivalence Gates (Gates 1–3)

| Gate | Verification Scope | Result |
|---|---|---|
| **Gate 1 — Kernel & Operator Exactness** (`verify/test_equiv.py`, `test_m4_equiv.py`, `test_m5_equiv.py`, `test_stage1_equiv.py`, `test_sampling_ab_equiv.py`) | `compute_logits`, `preprocess_decode_batch_mrv2` (incl. prefix-cache hit), `apply_delay_logits_mask`, `advance_delay_state`, 2-token Gumbel, Triton audio-head CDF, Stage 1 FP32 codec, M6 `top_p` + bitmask `rep_penalty` vs official `inference_utils.py` | **PASS**: `0.0` diff on logits/preprocess/mask/state; `512/512` 2-tok Gumbel; `10,000/10,000` Triton CDF (`max_cdf_err = 0.0`); Stage 1 **`101.3–107.8 dB` SNR** (`cf=25/50/100`); M6 max prob diff **`≤ 5.96e-8`** |
| **Gate 2 — End-to-End Distribution & Acoustics** (`verify/audit_quality.py` on `prod_512` A/B) | Paired duration shift, two-sample KS test, CN/EN speech pacing, RMS loudness, clipping/NaN/repair counts | **PASS**: paired duration **`-0.15%`**, KS **`p = 0.9997`** (CN `p = 0.9968`, EN `p = 0.9969`), pacing CN `4.808` vs `4.802 ch/s`, EN `3.063` vs `3.062 w/s`, RMS `-21.95` vs `-21.91 dBFS`, `0` NaN/clipping/repairs |
| **Gate 3 — Benchmark Integrity & Zero Relaxation** (`verify/audit_benchmark.py`) | `tts_align_chunks.py` SHA-256 identity, `os.fsync`, no quantization, 0 HTTP 4xx/5xx / CUDA OOM / tracebacks | **PASS**: `diff_line_count = 0`, `0` HTTP/CUDA/OOM errors |

### 4-Arm Decoupled Sampling A/B (`ab_sampling_128`, Independent `Qwen3-ASR-1.7B-hf`)

Evaluated on **128 dialogues** (`100` normal + `28` failure-harvested hard cases; `64` CN + `64` EN) using independent `Qwen3-ASR-1.7B-hf` (silence-valley chunking + `max_new_tokens=1024`) plus anonymized blind human listening (`12` items):

| Arm | Text Sampling (`T / p / k / rp`) | Audio Sampling (`T / p / k / rp`) | Published | 1st-Pass (Normal) | CN CER (All / Hard) | EN WER (All / Normal) | Duration (Ratio) | TurnGap p50 / p90 | Steady Throughput |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `arm_a` | `1.7 / 0.8 / 25 / 1.0` | `1.7 / 1.0 / 25 / 1.0` | `128/128` | `96.9%` (`99.0%`) | `4.24%` / `8.36%` | `3.29%` / `2.43%` | `142.7s` (`1.000×`) | `320 / 960 ms` | `38,168 dlg/h` |
| `arm_b` *(legacy mismatch)* | `1.1 / 0.9 / 50 / 1.0` | `1.7 / 1.0 / 25 / 1.0` | `126/128` | `92.2%` (`95.0%`) | `6.56%` / `5.57%` | `3.37%` / `2.40%` | `141.2s` (`1.002×`) | `320 / 960 ms` | `37,688 dlg/h` |
| `arm_c` *(official no-rp)* | `1.1 / 0.9 / 50 / 1.0` | `1.1 / 0.9 / 50 / 1.0` | `124/128` | `84.4%` (`87.0%`) | `2.77%` / `2.97%` | `2.48%` / `1.97%` | `152.3s` (`1.098×`) | `960 / 1600 ms` | `32,010 dlg/h` |
| **`arm_d` (Default, Official Full)** | **`1.1 / 0.9 / 50 / 1.0`** | **`1.1 / 0.9 / 50 / 1.1`** | **`128/128`** | **`96.9%` (`99.0%`)** | **`2.65%` / `2.82%`** | **`2.60%` / `1.83%`** | **`138.4s` (`0.976×`)** | **`640 / 960 ms`** | **`39,570 dlg/h`** |

Full breakdown is available in [verify/ab_sampling_eval_report.md](verify/ab_sampling_eval_report.md). **Arm D** is promoted as the default production configuration in `configs/moss-ttsd-1gpu-opt.yaml`, `configs/moss-ttsd-vllm-omni.yaml`, and `scripts/chunkwise`.

### Opt-In Lossless 24 kHz FLAC Retention (`verify/test_retain_audio_flac.py`)

| Mode | Bit-Exactness (`219.5M` PCM16 samples) | Mean Size (`142.9s` dialogue) | Compression / Savings | Encode Speed (16 threads) | Projected 324k Dialogues |
|---|---:|---:|---:|---:|---:|
| `RETAIN_AUDIO=false` *(default)* | — | `0 B` | `100%` saved | — | **`0 GiB`** |
| Uncompressed 24 kHz WAV | baseline | `6.54 MiB` | `1.00×` | — | `1.94 TiB` |
| **`RETAIN_AUDIO=true` (FLAC `PCM_16`)** | **`0` sample diffs (100% lossless)** | **`3.87 MiB`** | **`1.69×` (`40.87%` saved)** | **`51.3 ms/file` (`896k dlg/h`)** | **`1.15 TiB`** |

---

## Repository Structure

```text
.
├── patches/vllm-omni/              # 4 clean git format-patch commits onto vllm-omni@06a2882
│   ├── 0001-M1-M3-lossless-hot-path-streaming-dedelay-api.patch
│   ├── 0002-M4-M5-zero-sync-delay-state-triton-samplers-stage1-ringkv-pdl.patch
│   ├── 0003-M6-decoupled-audio-text-sampling-top-p-bitmask-rep-penalty.patch
│   ├── 0004-M6-fix-mixed-window-seen-mask.patch
│   └── README.md
├── configs/
│   ├── moss-ttsd-1gpu-opt.yaml     # Default 1-GPU template for 8x1-GPU serving (Arm D + MPS + FULL CG)
│   ├── moss-ttsd-vllm-omni.yaml    # 8-replica single-APIServer production config (Arm D)
│   ├── moss-ttsd-vllm-omni.stock.yaml # Stock eager baseline config
│   └── ab_sampling/                # 4-arm sampling A/B deployment configs (arm_a..arm_d)
├── scripts/
│   ├── apply_vllm_omni_patches.sh  # Checkout vllm-omni@06a2882 & apply all 4 patches cleanly
│   ├── serve_moss_tts_multi        # Launch 8x1-GPU independent MOSS-TTSD instances (ports 8100..8107)
│   ├── serve_moss_tts              # Launch single/multi-replica MOSS-TTSD server
│   ├── serve_forced_align          # Launch multi-GPU Qwen3-ForcedAligner FastAPI service (port 8092)
│   ├── chunkwise                   # Production async synthesis + alignment runner (Arm D, FLAC switch)
│   ├── test_moss_services          # End-to-end smoke test entrypoint
│   ├── test_moss_alignment         # Alignment sample test entrypoint
│   └── project_env.sh              # Project-local cache/env loader (supports optional .env.local)
├── src/
│   ├── moss_chunkwise.py           # Async multi-endpoint TTS + Align client with lossless FLAC support
│   ├── forced_align_service.py     # Multi-GPU Qwen3-ForcedAligner service (least-in-flight + 3-stage pipeline)
│   ├── tts_align_chunks.py         # 320ms chunkwise alignment & turn segmentation rules
│   ├── chunkwise_format.py         # Dialogue formatting & validation helpers
│   ├── moss_service_smoke.py       # Service smoke runner
│   ├── moss_alignment_samples.py   # Alignment diagnostic runner
│   └── test_*.py                   # Pure-CPU unit test suite (31 tests)
├── verify/
│   ├── test_equiv.py               # Gate 1: M1-M3 stock vs patched numerical equivalence
│   ├── test_stage1_equiv.py        # Gate 1: Stage 1 strict-FP32 codec SNR equivalence
│   ├── test_m4_equiv.py            # Gate 1: M4 zero-sync GPU Delay state & 2-tok Gumbel
│   ├── test_m5_equiv.py            # Gate 1: M5 Triton top-k & Stage 1 fused RoPE+RingKV / LS+LN
│   ├── test_sampling_ab_equiv.py   # Gate 1: M6 top_p & bitmask rep_penalty vs official inference_utils
│   ├── test_retain_audio_flac.py   # Bit-exact PCM_16 FLAC contract & compression test
│   ├── audit_quality.py            # Gate 2: End-to-end statistical & acoustic A/B audit
│   ├── audit_benchmark.py          # Gate 3: Throughput, zero-relaxation, and GPU telemetry audit
│   ├── eval_qwen3_asr_ab.py        # Multi-GPU Qwen3-ASR-1.7B WER/CER & blind pack evaluator
│   └── ab_sampling_eval_report.md  # Sanitized 4-arm A/B evaluation summary
├── bench_harness.py                # Reproducible benchmark harness with nvidia-smi telemetry
├── run_8gpu_peak.sh                # 8x H200 peak benchmark launcher
├── run_baseline.sh                 # Stock vllm-omni baseline launcher
├── run_sampling_ab.sh              # Automated 4-arm sampling A/B + ASR launcher
├── env.sh                          # Shared environment variables
└── LICENSE                         # Apache-2.0
```

---

## Quickstart

### 1. Prepare Checkpoints & Environments

Download the open-source checkpoints (or point `MOSS_TTSD_MODEL`, `MOSS_TTS_CODEC_PATH`, and `ALIGN_MODEL` to your local directories via `.env.local`):

- [`OpenMOSS-Team/MOSS-TTSD-v1.0`](https://huggingface.co/OpenMOSS-Team/MOSS-TTSD-v1.0) → `checkpoints/OpenMOSS-Team/MOSS-TTSD-v1.0`
- [`OpenMOSS-Team/MOSS-Audio-Tokenizer`](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer) → `checkpoints/OpenMOSS-Team/MOSS-Audio-Tokenizer`
- [`Qwen/Qwen3-ForcedAligner-0.6B`](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B) → `checkpoints/Qwen/Qwen3-ForcedAligner-0.6B-hf`

Prepare two project-local virtualenvs (or reuse your existing `vllm-omni` & `transformers` environments):
- `.venv-moss`: `vllm` + `vllm-omni` dependencies + `soundfile`, `pyyaml`, `httpx`
- `.venv-align`: `torch`, `transformers`, `fastapi`, `uvicorn`, `soundfile`, `scipy`

### 2. Apply the `vllm-omni` Patch Series

```bash
./scripts/apply_vllm_omni_patches.sh
.venv-moss/bin/pip install --no-build-isolation --no-deps -e ./vllm-omni
```

### 3. Configure Reference Voices (Optional `.env.local`)

Place your speaker reference registry under `data/tts-references/` (`references.json` + registered WAVs) and configure default assistant voice IDs in a gitignored `.env.local`:

```bash
cat > .env.local <<'EOF'
export SPEAKER_TWO_CN_REFERENCE_ID="your-cn-voice-id"
export SPEAKER_TWO_EN_REFERENCE_ID="your-en-voice-id"
EOF
```

### 4. Launch Services (8× NVIDIA H200)

```bash
# Terminal 1: Start multi-GPU Qwen3-ForcedAligner (port 8092)
ALIGN_GPUS="0,1,2,3,4,5,6,7" ALIGN_BATCH_SIZE=2 ALIGN_CONCURRENCY=1024 \
  ./scripts/serve_forced_align

# Terminal 2: Start 8x1-GPU MOSS-TTSD instances (ports 8100..8107, Arm D + CUDA MPS + FULL CG)
./scripts/serve_moss_tts_multi
```

> **Note on Distributed / FUSE Filesystems**: `scripts/serve_moss_tts_multi` forces `export TMPDIR=/tmp` because `nvidia-cuda-mps-control` named pipes fail on CPFS/FUSE mounts.

### 5. Run Production Synthesis

```bash
# Default: Arm D sampling, 8 endpoints, RETAIN_AUDIO=false (0 GiB audio storage)
./scripts/chunkwise

# Retain 100% bit-exact 24 kHz PCM_16 FLAC audio under chunkwise_data/standard/audio/
RETAIN_AUDIO=true ./scripts/chunkwise
```

### 6. Run Verification & Unit Tests

```bash
# Pure-CPU unit tests (deployment YAML contracts, chunkwise CLI, FLAC switch, alignment rules)
.venv-moss/bin/python -m unittest -v \
  src.test_moss_benchmark \
  src.test_tts_align_chunks \
  src.test_script_entrypoints

# GPU Gate 1 equivalence suites (set STOCK_VLLM_OMNI_ROOT to an unpatched vllm-omni@06a2882 checkout)
CUDA_VISIBLE_DEVICES=0 .venv-moss/bin/python verify/test_equiv.py --device cuda:0
CUDA_VISIBLE_DEVICES=0 .venv-moss/bin/python verify/test_m4_equiv.py --device cuda:0
CUDA_VISIBLE_DEVICES=0 .venv-moss/bin/python verify/test_m5_equiv.py --device cuda:0
CUDA_VISIBLE_DEVICES=0 .venv-moss/bin/python verify/test_stage1_equiv.py --device cuda:0
CUDA_VISIBLE_DEVICES=0 .venv-moss/bin/python verify/test_sampling_ab_equiv.py --device cuda:0
```

---

## Upstream Attribution & License

- Released under the **[Apache-2.0 License](LICENSE)**.
- Built on top of **[vllm-project/vllm-omni](https://github.com/vllm-project/vllm-omni)** (`v0.34.0`, commit `06a2882`, Apache-2.0), **[OpenMOSS/MOSS-TTS](https://github.com/OpenMOSS/MOSS-TTS)** (`MOSS-TTSD-v1.0` & `MOSS-Audio-Tokenizer`, Apache-2.0), and **Qwen3-ForcedAligner / Qwen3-ASR**.
