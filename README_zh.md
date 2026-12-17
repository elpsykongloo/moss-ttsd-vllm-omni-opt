# MOSS-TTSD vLLM-Omni 极致无损推理优化 (`moss-ttsd-vllm-omni-opt`)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Upstream](https://img.shields.io/badge/vllm--omni-v0.34.0%20%40%2006a2882-brightgreen)](patches/vllm-omni/README.md)
[![Hardware](https://img.shields.io/badge/Verified-8x%20NVIDIA%20H200-76B900)](#8-nvidia-h200-端到端性能基准)

**[English](README.md)** | **简体中文**

面向 **[OpenMOSS/MOSS-TTSD-v1.0](https://huggingface.co/OpenMOSS-Team/MOSS-TTSD-v1.0)** 与 **[vllm-project/vllm-omni](https://github.com/vllm-project/vllm-omni)**（`v0.34.0`，commit `06a2882`）的高吞吐、数学严格无损推理优化套件，包含 `vllm-omni` 核心加速补丁（M1–M6）、`8×1-GPU + CUDA MPS` 生产部署配置、多卡 `Qwen3-ForcedAligner` 流水线、可选 100% 无损 FLAC 音频留存开关，以及全链路 Gate 1–3 等价性与 ASR 评测验证工具。

在 **8× NVIDIA H200（141 GB HBM3e，700 W TDP）** 上，本优化将端到端「MOSS-TTSD 合成 → 24 kHz WAV → Qwen3-ForcedAligner → 320 ms chunkwise JSONL」的持续稳态吞吐从原版 `vllm-omni` 的 **6,250 条对话/小时** 提升至 **57,748 条对话/小时**（稳态 **9.24×**、全墙钟 **8.43×**、8 卡线性扩展效率 **99.7%**、GPU 稳态功耗打满至 **688.3 W/卡 = 98.3% TDP**），且严格保持**零可见质量劣化**（Stage 0 全程 BF16、Stage 1 严格 IEEE-754 FP32、对齐规则 0-diff、配对时长漂移 `-0.15%`、KS 检验 `p = 0.9997`）。

---

## 核心亮点

- **9.24× 严格无损端到端加速（6,250 → 57,748 条对话/小时）**：
  - 彻底消除原版单步 **5 处 `O(B·T²)`** 全历史张量拷贝，将 Stage 0 非主干热路径开销压低约 **400×**（`B=32` 时 `~65 ms/step` → `B=128` 时 `~0.16 ms/step`）。
  - 实现零同步 UVA GPU Slot 状态管理（`delay_model_state.py`）、Triton 融合解码 Embedding、GPU 端 Delay Logits Mask、bit-exact 2-token Triton Gumbel 采样器（`1.55 ms → 26 µs`）、融合 FP32 音频头 Top-K/Top-P 采样器（`194 µs → 31 µs`），以及适配 `mode=0` FULL CUDA Graph 的 Hopper SM90 PDL 自动主干切换。
  - Stage 1 严格 FP32 编解码器通过融合 FP32 `RoPE + RingKVCache` 与 `LayerScale + Add + LayerNorm` Triton Kernel 及 CUDA Graph 捕获（`[1, 2, 4, 8, 16]`），吞吐提升 **10.8×**（`783 → 8,440 frames/s`，波形信噪比 **`101.3–107.8 dB`**）。
  - 启用用户态 `cuda_mps: true`（Stage 0/1 并发重叠，墙钟额外提速 **+28.9%**）、`8×1-GPU` 独立实例拓扑（相比单 APIServer 8 副本，TTS 平均延迟快 **+4.9%**、显存完全拉平），以及 3 阶段流水线多卡 `Qwen3-ForcedAligner`。
- **解耦文本/音频采样与官方模型卡参数对齐（M6）**：
  - 修复原版 `modeling_moss_tts_talker.py` 硬编码 `audio_temp=1.7, top_k=25`、静默忽略外部 YAML/API 音频采样参数的 Bug。
  - 支持按请求 / YAML `extra_args` / 环境变量独立配置 `audio_{temperature,top_p,top_k,repetition_penalty,repetition_penalty_window}`，内置 FP32 `top_p` 截断与严格按请求隔离的 **`2 KB` GPU Bitmask 重复惩罚**（与官方 `MOSS-TTSD-v1.0/inference_utils.py` 概率最大误差 `< 6e-8`）。
  - 经 4 方案 128 题（100 常规 + 28 困难样本）独立 **`Qwen3-ASR-1.7B-hf`** WER/CER 评测与 12 题匿名人工盲听验证，**Arm D**（100% 官方 `MOSS-TTSD-v1.0` 默认值：`text=1.1/0.9/50, rp=1.0`，`audio=1.1/0.9/50, rp=1.1`）以 **128/128 (100%)** 完成率、**99.0%** 常规首通率、**中文 CER 2.65%**（较旧版错配方案 `6.56%` 大幅下降）、**英文 WER 2.60%**（常规 **1.83%**）及最高稳态吞吐胜出，已设为默认生产配置。
- **可选 100% Bit-Exact 无损 24 kHz FLAC 音频留存开关**：
  - 默认 `RETAIN_AUDIO=false`（对齐入库后立即清理临时 WAV，音频占盘 **0 GiB**）；显式开启 `RETAIN_AUDIO=true` 时自动以 24 kHz `PCM_16` 无损 FLAC 落盘（跨 `219,492,480` 采样点 **0** 差异、省盘 **40.87%**，`32.4 万` 条对话从 `1.94 TiB` 降至 `1.15 TiB`，单文件编码仅 `51.3 ms`）。
- **干净的补丁化组织与完整验证体系**：
  - 所有 `vllm-omni` 改动均整理为 **4 个干净的 `git format-patch` 补丁**（仅触及 10 个文件，`+3,543 / -421` 行），配套一键打补丁脚本（`scripts/apply_vllm_omni_patches.sh`）与 Gate 1–3 全套自动化验证脚本（`verify/`）。

---

## 问题诊断：为什么原版 `vllm-omni` 在 8× H200 上卡在 ~6,000 条/小时？

在原版 `vllm-omni 0.34.0`（`enforce_eager: true`）上单纯将 `max_num_seqs` 从 `16` 翻倍到 `32`，吞吐仅从 `~5,000` 涨到 `~6,250 dlg/h`，8 张 H200 平均功耗仅 **247 W（35% TDP）**。根因有 5 点：

1. **`O(B)` 串行 Python 热路径墙**：每个 decode step 存在按 batch 串行循环（`t_step(B) ≈ 15 ms + 2.0 ms·B`，`B=32` 时仅框架开销就达 `~65 ms/step`），导致 GPU Tensor Core 严重饥饿。
2. **每步 5 处 `O(B·T²)` 全历史张量拷贝**：Worker、Output Snapshot、De-Delay 处理器与 Stage 0→1 数据面在每一步都会重复拷贝完整 `[1..T]` 历史序列。
3. **纯音频步仍跑 155K 词表头与 Host-GPU 同步**：纯音频 Delay 步仅 2 个合法控制 token，原版却仍计算 155K LM Head + 排序 + Gumbel（`1.55 ms/step`），叠加槽位状态维护中的同步开销。
4. **Stage 1 Eager FP32 编解码瓶颈**：原版 Stage 1 仅 `783 fr/s`，在高并发下反压 Stage 0。
5. **服务拓扑与对齐调度失衡**：单 APIServer 8 副本导致事件循环与预处理串行化；ForcedAlign 轮询调度不均引发 GPU 0/1 堆积（峰值显存冲至 `136.6 GiB`）。

---

## 系统架构与补丁拆解

```mermaid
flowchart LR
    Client["异步多端点客户端\n(src/moss_chunkwise.py)\nconc=1024, file:// 零拷贝, 可选无损 FLAC"]
    subgraph TTS["8× 独立单卡 MOSS-TTSD 实例（端口 8100–8107，CUDA MPS）"]
        S0["Stage 0: Talker (BF16, FULL CG + PDL)\nB=128, gmu=0.52, PrefixCache\n零同步 UVA 状态 + Triton 采样\n按请求隔离 2KB Bitmask RepPenalty"]
        SHM["O(1) 流式 De-Delay\nSHM 连接器 (cf=50)"]
        S1["Stage 1: Codec 解码 (严格 FP32)\nB=128, gmu=0.22, CG [1,2,4,8,16]\n融合 RoPE+RingKV & LS+LN (8,440 fr/s)"]
        S0 --> SHM --> S1
    end
    subgraph Align["多卡 ForcedAlign 服务（端口 8092）"]
        FA["Qwen3-ForcedAligner-0.6B\n最少在途调度 + 3 阶段流水线\n8 卡 BS=2（均值 0.513s）"]
    end
    Client -- "Least-in-Flight HTTP" --> TTS
    TTS -- "24 kHz PCM_16 WAV (/tmp)" --> Client
    Client -- "本地 /tmp 路径" --> Align
    Align -- "320ms Chunkwise JSONL\n（+ 可选无损 FLAC）" --> Client
```

### `vllm-omni` 补丁清单（`patches/vllm-omni/`）

| 补丁编号 | 里程碑 | 核心改动说明 |
|---|---|---|
| `0001` | **M1–M3** | 消除 5 处 `O(B·T²)` 历史拷贝（`_DelayCodeRowsSnapshot`、`mm_outputs_fresh_per_step=True`、`has_postprocess=False`、`omni_pooler_payload_include_hidden=False`、`O(1)` 流式 de-delay、跳过 `include_token_history`）；新增 `RequestOutputKind.FINAL_ONLY`；向量化 `compute_logits` 与 `preprocess_decode_batch_mrv2`（含 Triton `audio_embed` 与 PrefixCache `_omni_num_computed_tokens` 偏移 Bug 修复）；批量音频采样；Stage 1 FP32 `_ResidualQ` LUT + 共享 RoPE/Mask + 解锁 `_gpu_stream_output` + 批量多块解码；API 进程移除未使用的 `audio_tokenizer.decoder`（省 `4 GiB` 显存）并将 `proc(...)` 下放至 `asyncio.to_thread`。 |
| `0002` | **M4–M5** | **M4**：零同步 UVA GPU Slot 状态（`delay_model_state.py`，`15 µs`）、`fused_decode_embed`（`20 µs`）、GPU 端 `apply_delay_logits_mask`（`0.0` 误差）、bit-exact 2-token Triton Gumbel 采样器 `sample_delay_audio_2tok`（`1.55 ms → 26 µs`）。**M5**：融合 FP32 `sample_audio_head_topk`（`194 µs → 31 µs`）、Stage 1 严格 FP32 融合 `RoPE+RingKVCache` 与 `LayerScale+Add+LN`（`codec_ring_kernels.py`，`8,440 fr/s`，`101–108 dB` SNR）、面向 `mode=0` FULL CUDA Graph 的 Hopper SM90 PDL 自动主干（`MOSS_DELAY_USE_PDL_BACKBONE=auto`）。 |
| `0003` | **M6** | 解耦音频与文本采样参数（优先级：`请求参数 > YAML extra_args > 环境变量 > 默认值`），新增 FP32 `top_p` 截断与严格按请求隔离的 `(capacity, n_vq, 32)` `int32` Bitmask 重复惩罚（每请求仅占 `2 KB`，`uint32` bit-31 安全）。 |
| `0004` | **M6 修复** | 修复混合窗口 batch 中 `window=0` 槽位 `update_seen_mask=any_rp` 更新逻辑。 |

---

## 8× NVIDIA H200 端到端性能基准

以下所有实测均跑完完整 **MOSS-TTSD v1.0 → 24 kHz WAV → Qwen3-ForcedAligner-0.6B → 320 ms chunkwise JSONL** 生产链路，无任何质量或对齐门槛放松（`diff tts_align_chunks.py == 0`，Stage 0 全 BF16，Stage 1 严格 FP32）。

| 方案配置 | 数据集（并发） | 稳态吞吐（`dlg/h`） | 全墙钟吞吐（`dlg/h`） | Codec 吞吐（`fr/s/GPU`） | GPU 功耗（均值 / 峰值） | 峰值显存（`GiB`） |
|---|---|---:|---:|---:|---:|---:|
| **原版 `vllm-omni 0.34.0`**（`eager`, `B=32`, 1×8 副本） | `prod_512`（`256`） | `6,250.0`（`1.00×`） | `4,138.6`（`1.00×`） | `387.4` | `247.2 W`（35% TDP） | `136.6`（GPU0 堆积） |
| **无损优化版（M1–M5 + CG + MPS + 8×1-GPU）** | `prod_512`（`1024`） | `79,386.3` *（短窗爆发）* | `17,641.3`（`4.26×`） | `4,758.5` *（短窗）* | `490–530 W` | `120–125`（均匀） |
| **无损优化版（长稳态满载实测）** | `prod_2048`（`1024`） | **`57,748.0`（`9.24×`）** | **`34,886.2`（`8.43×`）** | **`3,576.4`（`9.23×`）** | **`688.3 W / 699.8 W`（98.3% TDP）** | **`120.1–124.5`（`-12.0 GiB`）** |

> **关键消融实测结论**：
> - **8 卡线性扩展效率**：**99.7%**（整机 GPU 总功耗达 **5,507 W**）。
> - **用户态 CUDA MPS（`cuda_mps: true`）**：单此一项带来 **+28.9%** 墙钟提速（单卡功耗 `511 W → 626 W`）。
> - **服务拓扑（`8×1-GPU` vs `1×N-replica`）**：TTS 平均延迟快 **+4.9%**、p50 快 **+6.7%**，彻底消除单 APIServer 串行瓶颈。
> - **ForcedAlign 性能**：8 卡 `BS=2` 持续均值 **`0.513 s`**（单卡 `BS=2` 可达 `20.9k dlg/h`，2 卡 `BS=4` 可达 `35.4k dlg/h`）。

### 严格无损等价性门禁（Gate 1–3）

| 门禁 | 验证内容 | 实测结果 |
|---|---|---|
| **Gate 1 — 算子与内核数值等价**（`verify/test_equiv.py`, `test_m4_equiv.py`, `test_m5_equiv.py`, `test_stage1_equiv.py`, `test_sampling_ab_equiv.py`） | `compute_logits`、`preprocess_decode_batch_mrv2`（含 PrefixCache 命中）、`apply_delay_logits_mask`、`advance_delay_state`、2-token Gumbel、Triton 音频头 CDF、Stage 1 FP32 编解码器、M6 `top_p` + Bitmask `rep_penalty` 对比官方 `inference_utils.py` | **全部通过**：logits/preprocess/mask/state 最大差 **`0.0`**；2-tok Gumbel `512/512` 精确匹配；Triton CDF `10,000/10,000`（`max_cdf_err = 0.0`）；Stage 1 波形信噪比 **`101.3–107.8 dB`**（`cf=25/50/100`）；M6 最大概率差 **`≤ 5.96e-8`** |
| **Gate 2 — 端到端分布与声学一致**（`verify/audit_quality.py`，`prod_512` A/B） | 配对音频时长漂移、双样本 KS 检验、中英文语速、RMS 响度、削波/NaN/修复计数 | **全部通过**：配对时长 **`-0.15%`**，KS **`p = 0.9997`**（中文 `p = 0.9968`，英文 `p = 0.9969`）；语速 CN `4.808` vs `4.802 字/s`、EN `3.063` vs `3.062 词/s`；RMS `-21.95` vs `-21.91 dBFS`；`0` NaN/削波/修复 |
| **Gate 3 — 基准完整性与零放松审计**（`verify/audit_benchmark.py`） | `tts_align_chunks.py` SHA-256 零改动、`os.fsync` 落盘保障、禁用量化、0 条 HTTP 4xx/5xx / CUDA OOM / Traceback | **全部通过**：`diff_line_count = 0`，`0` 异常错误 |

### 4 方案解耦采样 A/B 实测（`ab_sampling_128`，独立 `Qwen3-ASR-1.7B-hf`）

在 **128 条对话**（`100` 常规 + `28` 困难失败样本；中英文各 `64` 条）上使用独立 `Qwen3-ASR-1.7B-hf`（静音谷切分 + `max_new_tokens=1024`）评测，并结合 12 题匿名人工盲听验证：

| 方案 | 文本采样（`T / p / k / rp`） | 音频采样（`T / p / k / rp`） | 最终发布 | 首通率（常规） | 中文 CER（总 / 困难） | 英文 WER（总 / 常规） | 均值时长（比值） | 轮次停顿 p50 / p90 | 稳态吞吐 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `arm_a` | `1.7 / 0.8 / 25 / 1.0` | `1.7 / 1.0 / 25 / 1.0` | `128/128` | `96.9%`（`99.0%`） | `4.24%` / `8.36%` | `3.29%` / `2.43%` | `142.7s`（`1.000×`） | `320 / 960 ms` | `38,168 dlg/h` |
| `arm_b` *（旧版错配）* | `1.1 / 0.9 / 50 / 1.0` | `1.7 / 1.0 / 25 / 1.0` | `126/128` | `92.2%`（`95.0%`） | `6.56%` / `5.57%` | `3.37%` / `2.40%` | `141.2s`（`1.002×`） | `320 / 960 ms` | `37,688 dlg/h` |
| `arm_c` *（官方无 rp）* | `1.1 / 0.9 / 50 / 1.0` | `1.1 / 0.9 / 50 / 1.0` | `124/128` | `84.4%`（`87.0%`） | `2.77%` / `2.97%` | `2.48%` / `1.97%` | `152.3s`（`1.098×`） | `960 / 1600 ms` | `32,010 dlg/h` |
| **`arm_d`（默认推荐，官方完整版）** | **`1.1 / 0.9 / 50 / 1.0`** | **`1.1 / 0.9 / 50 / 1.1`** | **`128/128`** | **`96.9%`（`99.0%`）** | **`2.65%` / `2.82%`** | **`2.60%` / `1.83%`** | **`138.4s`（`0.976×`）** | **`640 / 960 ms`** | **`39,570 dlg/h`** |

完整评测报告见 [verify/ab_sampling_eval_report.md](verify/ab_sampling_eval_report.md)。`configs/moss-ttsd-1gpu-opt.yaml`、`configs/moss-ttsd-vllm-omni.yaml` 与 `scripts/chunkwise` 均已默认切换为 **Arm D**。

### 可选无损 24 kHz FLAC 音频留存基准（`verify/test_retain_audio_flac.py`）

| 模式 | Bit-Exact 校验（`2.195 亿` 采样点） | 单条均体积（`142.9s`） | 压缩比 / 省盘 | 16 线程编码吞吐 | 32.4 万条对话预估占盘 |
|---|---:|---:|---:|---:|---:|
| `RETAIN_AUDIO=false` *（默认）* | — | `0 B` | 省 `100%` | — | **`0 GiB`** |
| 未压缩 24 kHz WAV | 基线 | `6.54 MiB` | `1.00×` | — | `1.94 TiB` |
| **`RETAIN_AUDIO=true`（无损 FLAC `PCM_16`）** | **`0` 差异（100% 声学无损）** | **`3.87 MiB`** | **`1.69×`（省 `40.87%`）** | **`51.3 ms/条`（`89.6 万条/h`）** | **`1.15 TiB`** |

---

## 快速开始

### 1. 准备模型权重与虚拟环境

下载开源权重（或在 gitignored 的 `.env.local` 中通过 `MOSS_TTSD_MODEL`、`MOSS_TTS_CODEC_PATH`、`ALIGN_MODEL` 指向已有路径）：

- [`OpenMOSS-Team/MOSS-TTSD-v1.0`](https://huggingface.co/OpenMOSS-Team/MOSS-TTSD-v1.0) → `checkpoints/OpenMOSS-Team/MOSS-TTSD-v1.0`
- [`OpenMOSS-Team/MOSS-Audio-Tokenizer`](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer) → `checkpoints/OpenMOSS-Team/MOSS-Audio-Tokenizer`
- [`Qwen/Qwen3-ForcedAligner-0.6B`](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B) → `checkpoints/Qwen/Qwen3-ForcedAligner-0.6B-hf`

准备两个项目内虚拟环境：
- `.venv-moss`：`vllm` + `vllm-omni` 依赖 + `soundfile`, `pyyaml`, `httpx`
- `.venv-align`：`torch`, `transformers`, `fastapi`, `uvicorn`, `soundfile`, `scipy`

### 2. 一键应用 `vllm-omni` 优化补丁

```bash
./scripts/apply_vllm_omni_patches.sh
.venv-moss/bin/pip install --no-build-isolation --no-deps -e ./vllm-omni
```

### 3. 配置参考音色（可选 `.env.local`）

将音色注册表置于 `data/tts-references/`（`references.json` 与参考 WAV），并在 `.env.local`（已被 `.gitignore` 忽略）中指定固定助手音色 ID：

```bash
cat > .env.local <<'EOF'
export SPEAKER_TWO_CN_REFERENCE_ID="your-cn-voice-id"
export SPEAKER_TWO_EN_REFERENCE_ID="your-en-voice-id"
EOF
```

### 4. 启动 8× NVIDIA H200 生产服务

```bash
# 终端 1：启动多卡 Qwen3-ForcedAligner 服务（端口 8092）
ALIGN_GPUS="0,1,2,3,4,5,6,7" ALIGN_BATCH_SIZE=2 ALIGN_CONCURRENCY=1024 \
  ./scripts/serve_forced_align

# 终端 2：启动 8×1-GPU MOSS-TTSD 独立实例（端口 8100..8107，默认 Arm D + CUDA MPS + FULL CG）
./scripts/serve_moss_tts_multi
```

> **共享文件系统提示**：`scripts/serve_moss_tts_multi` 内置 `export TMPDIR=/tmp`，避免 CPFS/FUSE 挂载点导致 `nvidia-cuda-mps-control` 创建命名管道失败。

### 5. 运行批量对话合成

```bash
# 默认模式：Arm D 采样、8 端点负载均衡、RETAIN_AUDIO=false（不留存音频）
./scripts/chunkwise

# 开启 100% 无损 24 kHz PCM_16 FLAC 音频留存（保存至 chunkwise_data/standard/audio/）
RETAIN_AUDIO=true ./scripts/chunkwise
```

### 6. 运行单测与等价性验证

```bash
# 纯 CPU 单元测试（部署 YAML 契约、chunkwise 入口、FLAC 开关、对齐规则）
.venv-moss/bin/python -m unittest -v \
  src.test_moss_benchmark \
  src.test_tts_align_chunks \
  src.test_script_entrypoints

# GPU Gate 1 等价性验证（将 STOCK_VLLM_OMNI_ROOT 指向未打补丁的 vllm-omni@06a2882 目录）
CUDA_VISIBLE_DEVICES=0 .venv-moss/bin/python verify/test_equiv.py --device cuda:0
CUDA_VISIBLE_DEVICES=0 .venv-moss/bin/python verify/test_m4_equiv.py --device cuda:0
CUDA_VISIBLE_DEVICES=0 .venv-moss/bin/python verify/test_m5_equiv.py --device cuda:0
CUDA_VISIBLE_DEVICES=0 .venv-moss/bin/python verify/test_stage1_equiv.py --device cuda:0
CUDA_VISIBLE_DEVICES=0 .venv-moss/bin/python verify/test_sampling_ab_equiv.py --device cuda:0
```

---

## 致谢与开源协议

- 本仓库采用 **[Apache-2.0 协议](LICENSE)** 开源。
- 基于 **[vllm-project/vllm-omni](https://github.com/vllm-project/vllm-omni)**（`v0.34.0`，commit `06a2882`，Apache-2.0）、**[OpenMOSS/MOSS-TTS](https://github.com/OpenMOSS/MOSS-TTS)**（`MOSS-TTSD-v1.0` & `MOSS-Audio-Tokenizer`，Apache-2.0）及 **Qwen3-ForcedAligner / Qwen3-ASR** 构建。
