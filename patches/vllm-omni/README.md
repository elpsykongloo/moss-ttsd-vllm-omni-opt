# vLLM-Omni Patch Series for MOSS-TTSD

- **Upstream repository**: [`vllm-project/vllm-omni`](https://github.com/vllm-project/vllm-omni)
- **Base version / commit**: `v0.34.0` (`06a2882`)
- **Footprint**: 11 files changed (`+3,704` / `-426` lines), Apache-2.0

## Patch Summary

1. **`0001-M1-M3-lossless-hot-path-streaming-dedelay-api.patch`**
   - Eliminates 5× `O(B·T²)` full-history tensor copies per step (`_DelayCodeRowsSnapshot`, `mm_outputs_fresh_per_step=True`, `has_postprocess=False`, `omni_pooler_payload_include_hidden=False`, `O(1)` streaming de-delay `talker2codec_delay_async_chunk[_batch]` with `per_step_batch=True`, skipped `include_token_history` in `omni_data_plane.py`).
   - Adds Stage 0 `RequestOutputKind.FINAL_ONLY`, vectorized `compute_logits` & `preprocess_decode_batch_mrv2` (Triton `audio_embed` + prefix-cache `_omni_num_computed_tokens` `ref_offset` fix), batched `_sample_audio_codes_batch`.
   - Stage 1 strict-FP32 `_ResidualQ` LUT, shared RoPE/mask, unlocked `_gpu_stream_output`, batched multi-chunk decode; drops unused `audio_tokenizer.decoder` on API process (`-4 GiB` VRAM) and offloads `proc(...)` to `asyncio.to_thread`.
2. **`0002-M4-M5-zero-sync-delay-state-triton-samplers-stage1-ringkv-pdl.patch`**
   - M4: Zero-sync UVA GPU slot state (`delay_model_state.py`, `delay_state_kernels.py`, `~15 µs/step`), `fused_decode_embed` (`20 µs`), GPU `apply_delay_logits_mask` (`0.0` diff), bit-exact 2-token Triton Gumbel sampler `sample_delay_audio_2tok` (`26 µs` replacing `1.55 ms/step` 155K head+sort+Gumbel).
   - M5: Fused FP32 `sample_audio_head_topk` (`194 µs → 31 µs`), Stage 1 strict-FP32 fused `RoPE + RingKVCache` and `LayerScale + Add + LN` (`codec_ring_kernels.py`, `8,440 fr/s` = `10.8×` stock at `101–108 dB` SNR), Hopper SM90 PDL auto-backbone (`MOSS_DELAY_USE_PDL_BACKBONE=auto`) for `mode=0` FULL CUDA Graph.
3. **`0003-M6-decoupled-audio-text-sampling-top-p-bitmask-rep-penalty.patch`**
   - Fixes the stock hardcoded `audio_temp=1.7, top_k=25` bug and exposes decoupled per-request / YAML / env audio sampling overrides (`audio_temperature`, `audio_top_p`, `audio_top_k`, `audio_repetition_penalty`, `audio_repetition_penalty_window`).
   - Adds FP32 nucleus (`top_p`) filtering and strictly per-request `(capacity, n_vq, 32)` `int32` bitmask `audio_repetition_penalty` (`2 KB`/request, `uint32` bit-31 safe, `< 6e-8` max probability diff vs official `MOSS-TTSD-v1.0/inference_utils.py`).
4. **`0004-M6-fix-mixed-window-seen-mask.patch`**
   - Fixes `update_seen_mask=any_rp` so `window=0` slots keep updating their bitmask when batched alongside windowed repetition-penalty requests.
5. **`0005-M7-ttsd-continuation-concat-prompt-and-left-context.patch`**
   - Adds `ref_text_2` and `ref_silence_ms` fields to `OpenAICreateSpeechRequest` and implements `_encode_ttsd_concat_prompt` (concatenated `[wav1, gap, wav2]` reference encoding with bounded LRU cache) plus `_format_ttsd_continuation_prefix` for official MOSS-TTSD two-speaker continuation mode.
   - Recovers continuation `audio_lengths` via `ref_code_len` in `MossTTSDelayTalkerForGeneration._initial_state` when prefix caching or chunked prefill skips `<|audio_start|>`, and propagates `pending_left_ctx` (`left_context_size`) through streaming de-delay `talker2codec_delay_async_chunk[_batch]`.

## Apply Automatically

```bash
./scripts/apply_vllm_omni_patches.sh
```
