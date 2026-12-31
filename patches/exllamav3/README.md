# patches/exllamav3 — the `multi-node-rocm` branch of ExLlamaV3

Thirty-eight commits on top of the PR #449 (`dsv41f`) base of ExLlamaV3 that add the
cross-host tensor-parallel runtime this deployment runs on and its decode and prefill
performance work. Generated with:

    git format-patch d45e8961..multi-node-rocm

(`0008`–`0011` were exported with `git format-patch --start-number 8
0e259659..multi-node-rocm`, `0012` with `git format-patch -1 63776921`, `0014` with `git format-patch -1
25cd9a2d --start-number 14`, `0015` with `git format-patch -1 bf86feee --start-number 15`, `0016`–`0019` with `git format-patch --start-number 16` atop `0001`–`0015`; `0013` is the diff of publish commit `faa86f1` with its
mail header, so `git am` takes the whole series.)

Upstream / base:

- Repository: <https://github.com/anoane/exllamav3-anemone> (fork of
  turboderp/ExLlamaV3, PR #449 "DeepseekV4.1: Tensor-parallel support")
- Base commit: `d45e89611738e9134f72f5c9679cc9eae113bba8` (branch `dsv41f`)
- Resulting branch head: `63776921` (`multi-node-rocm`); `0e259659` is the
  head after `0007`, which includes the DSV4 per-worker recurrent-`wshift`
  readback fix required for long-context serving.

Commits (in order):

1. `0001` TP: add cross-host NCCL collectives
2. `0002` TP: separate cross-host rank from CUDA device
3. `0003` TP: add symmetric cross-host model runtime
4. `0004` TP: Close an overflow segment's handle once its tensor is copied
5. `0005` Kernels: Never destroy the static per-device workspaces
6. `0006` TP: add scoped cross-host sync modes
7. `0007` TP: cross-host: read back recurrent wshift from the non-output rank
   worker (the long-context fix; source commit `0e259659` in the deployment
   README)
8. `0008` TP: decode all-reduces over the OdinLink stream API (odl_ar2;
   needs `odl_ar2/libodl_ar2.so`, enabled by `EXL3_TP_ODL_AR2=1`)
9. `0009` DeepseekV41: Engram reads host ids and stages its rows at pass start
10. `0010` DSV4Attention: candidate readers score per row without host syncs
11. `0011` TP: optional placement of whole-on-one-rank shared experts
    (`EXL3_TP_SHARED_EXPERT_DEVICE`)
12. `0012` RDNA MoE decode: expert-range shards (TP) and the 6-row scratch
    (TP ranks take the RDNA decode kernels instead of the cooperative ones;
    `EXL3_ROCM_MOE_DECODE_RANGE=0` reverts; rebuild the extension)
13. `0013` TP3: power-of-two attention group split (`pow2_units`; heads
    32/16/16 at world 3, unchanged at world 2)
14. `0014` TP: decode all-reduces over the OdinLink mesh at world size >= 3
    (odl_ar3; needs `odl_ar3/libodl_ar3.so`, enabled by `EXL3_TP_ODL_AR3=1`)
15. `0015` TP: open overflow segments without registering them with the resource
    tracker (Python < 3.13: a consumer's register + unregister removed the producer's
    entry in the host's shared tracker, so each overflow segment's unlink raised KeyError
    there, ~35,000 tracebacks per model load in every rank log; Python only, no rebuild)
16. `0016` RDNA MoE decode: shared-expert TP split and hybrid fold
    (`EXL3_ROCM_MOE_SH_FOLD=1`, `EXL3_ROCM_MOE_SH_FOLD_MAX_BSZ=1`, `EXL3_MOE_DEC_FUSE_IN=0`;
    splits all 40 6-bit shared experts across ranks alongside tensor-split routed MoE, using
    a 4-launch pre-rotated fold at `bsz == 1` and multi-row `shared_experts->run_bszN` +
    fused `exl3_rocm_moe_merge_shared` at `bsz >= 2`; rebuild the extension)
17. `0017` TP decode: Engram prefetch ordering (`EXL3_ROW_PREFETCH_SERIAL=1`, co-staged
    scale prefetch, `EXL3_ENGRAM_SCALE_RAM=first` for ~3.07 GiB RAM-resident `layers.1`
    scale table), `EXL3_HC_FOLD=1` under TP and `export_state_layers`, `EXL3_DSA_N_SPLITS`
    cap (default 8) for eager `dsa_triton`, and opt-in `exllamav3/util/tp_prof.py` profiler
    (`EXL3_TP_PROFILE=1`; Python only, no rebuild)
18. `0018` TP: shard DSpark drafter across ranks (`model_tp_dspark.py`, `EXL3_TP_DSPARK_TP=1`
    default at TP=3): shards `mtp.0..2` attention (`4/2/2`, `2/4/2`, `2/4/2`), MoE + shared
    experts (`768/768/768`), and `markov_w2`, reuses trunk `Embedding` and sharded `lm_head`,
    adds exact 24-byte FP32 `odl_ar3` all-reduce (`all_reduce_fp32_exact`) for 5-step Markov
    argmax, expands draft inputs on GPU, skips worker-side confidence/sync, and calls
    `malloc_trim(0)` + RAM prefaulting (+6.4 GiB free VRAM on Box1; Python only, no rebuild)
19. `0019` DSV4 decode: k-norm-only single-launch `rope.cu` (`q_head_norm=False`), folded HC
    RMSNorm limit lifted from `D/4 <= 1024` to `<= 2048` (`D <= 8192`, folding all 79
    `hc_apply` + 80 `RMSNorm` launches into `hc_mix_fused`), batched `_build_x_fan` (39/40
    layers, guarding gate-less `compress_rate=1` layer 20), and `BC_DSV4Attention` C++ AOT
    fastpath (`EXL3_BC_DSA=1`, `EXL3_GRAPHS=0`) for `q_head_norm=False` + shared KV/indexer
    layers (36/40 dense, 32/40 top-k via `shared_indices`; rebuild the extension)

20. `0020` MoE: native mixed 3/4-bit per-expert quantization support (`EXL3_MIXED_BITS_34` /
    `EXL3_MIXED_BITS_ANY` in `exl3_gemv_multirow_rdna.{cuh,cu}`, `block_sparse_mlp.py`,
    `multilinear.py`, `moe_batch_recon.py`) for `model-3.84bpw` (rebuild the extension)
21. `0021` Add Ergo-1.1T architecture (`ErgoConfig`/`ErgoModel`, `RopeStyle.GPTJ` 3:1
    sliding/global attention, FP32 residual stream + `ErgoResidualGate`, `fp32_weight`
    RMSNorm `eps=1e-12`, per-expert output RMSNorm with FP16 `relu2` overflow scaling,
    NVMe `pread` `tok_embeddings` streaming, expert-range TP `85/85/86`, TP-split shared
    experts)
22. `0022` Prevent TP load VRAM fragmentation and unified-memory glibc RSS bloat
23. `0023` ROCm: fused 5-launch RDNA Ergo MoE decode kernel (`exl3_rocm_ergo_moe_decode`,
    `bsz <= 8` directly and `bsz <= 64` in 8-row chunks; `EXL3_ROCM_ERGO_MOE=0` opts out;
    rebuild the extension) and cross-host expert-slice TP load (`-6.7 GiB` transient RAM/box,
    cutting 3-box Ergo cold boot from ~222 s to ~71 s)
24. `0024` DSpark: standalone `DSparkDraftModel` (`Amazon-FMR/Ergo-dspark`) TP-split drafter
    with FP16 draft ring, chunked `update_kv` (`<=16` rows), automatic in-place `suh`/`svh`
    rescaling + FP32 residual/RMSNorm for large-weight BF16-trained drafters, and `BCAttn`
    `window_right` fix
25. `0025` TP: multi-chunk `odl_ar3` latency path up to `EXL3_TP_ODL_AR3_CHUNK_MAX`
    (default `512 KiB`) so `D=8192` DSpark draft (`128 KiB`) and verify (`bsz=5..8`)
    all-reduces stay on the 1-hop OdinLink mesh instead of falling back to host-synced RCCL
26. `0026` Ergo-1.1T Wave 1-3 decode & prefill speedups: in-process cross-host TP workers +
    compute-weighted TP split (`1.06,1.06,0.88`), C++ `BC_Attention` `ROPESTYLE_NONE` norm-only
    fastpath + 1M `split_config` fix, fused 10-matrix DSpark `update_kv` + `tok_embeddings` GPU
    LRU cache, native `fp32` `ext.rms_norm` + register-resident `ext.ergo_post_gate_norm` +
    `BC_MLP::run_bszN`, verify-time active expert deduplication (`exl3_ergo_moe_dot_bkt`), and
    pipelined RDNA `exl3_moe` (`MOE_ACT_ERGO_RELU2` + `exl3_moe_gather_ergo`) + gateless
    `BatchReconLayer` prefill (rebuild the extension)
27. `0027` Ergo MoE: restore combined `[routed, shared]` `odl_ar3` collective (191 -> 128
    cross-box barriers/step) + fused `RES_POST` `shared_experts_post_norm` in `block_sparse_mlp.py`
28. `0028` Long-context decode & DSpark speedups: preserve host `cache_seqlens_cpu` in
    `model_tp_fn.py` for `BC_Attention::split_config`, RDNA 3.5 (`gfx115x`) `(32, 4, 2)`
    paged-decode tile + `BLOCK_ROWS=64` single-pass KV verify/draft + WGP-to-CU split sizing
    (`attn_cu_count`), `EXL3_DSPARK_WINDOW` runtime drafter sliding-window cap, and per-session
    drafter KV rings (`mp_dspark_tp_clear_ring`)
29. `0029` Cache: bound `HostPool` to `512 MiB` (`EXL3_HOST_POOL_MAX_MIB`) with FIFO eviction
    and `malloc_trim` byte accounting, and route `DSV4LayerState.stash()` `idx_ovl` through
    `host_copy` to prevent unbounded RAM growth across multi-session cold reloads and
    variable-length ring stashes
30. `0030` DS4.1 prefill speedups: multi-group fused `ext.exl3_moe` dispatch for mixed-bit
    (`mixed_K`) MoE layers (`EXL3_MOE_MIXED_FUSED=1`, grouping `(4,4,4)`/`(3,3,3)`/`(3,3,4)`
    into the shared deterministic scratch + `exl3_moe_gather` path) and per-head-count
    `dsa_mqa` prefill tiling for `D=512, QC=0` (`EXL3_DSA_MQA_TUNE=1`: `H=16`
    `BD=256/BN=64/KC=64/warps=4`, `H=32` `BD=512/BN=32/KC=32/warps=8`)
31. `0031` DS4.1-1214 native `MXFP4` & `[32,32]` UE8M0 `FP8` support + RDNA 3.5 (`gfx1151`)
    HIP kernels: `LinearMXFP4` and `LinearFP8` TP-split loaders (zero conversion step);
    channel-swizzled `v_perm_b32` + `v_dot2_f32_f16` `rocm_fp8_gemv`, `rocm_fp8_grouped_gemv`,
    `rocm_fp8_gated_mlp`, `rocm_mxfp4_gemv`, and zero-barrier `M=1` / deduplicated `M>=2`
    `rocm_mxfp4_moe_decode`; zero-sync on-the-fly `BM=64` RDNA 3.5 WMMA
    (`v_wmma_f32_16x16x16_f16_w32`) `rocm_mxfp4_moe_prefill`; `BC_DSV4Attention::set_fp8`
    C++ AOT fastpath across 36/40 FP8 trunk attention layers; fused 3-layer MTP `update_kv`
    with 64-slot pinned DMA ring + HIP Markov argmax (`rocm_dspark_markov_max`/`pick`); and
    `64 KiB` glibc `M_MMAP_THRESHOLD` pinning for unified-memory TP loads

32. `0032` DS4.1 batched multi-session decode and batched TP-split DSpark drafter: batched projection fastpath (`_forward_cached_batch_proj`, `EXL3_DSV4_BATCH_PROJ=1`) for V4.1/FP8 `DSV4Attention` running `Q/K/V`, compressor, indexer queries, and grouped `wo_a`/`wo_b` once over all `B * S` rows; raise RDNA FP8 GEMV cutoff from `16` to `32` (`EXL3_FP8_GEMV_MAX_M=32` in `fp8.py`, `dsv4.py`, `mlp.py`, `dspark.py`, `fp8_rdna.cu` — rebuild the extension) to eliminate the `M > 16` FP16 dequant cliff; per-slot `export_states` slicing in `mp_model_forward` for `B > 1`; and batched TP-split DSpark drafting + KV refresh (`mp_dspark_tp_draft_batch` with `x[:, :s_run]` sharded `lm_head` slicing & cached scratch buffers, `mp_dspark_tp_update_kv_batch`)

33. `0033` TP multi-chunk `odl_ar3` big-mesh prefill collectives and cross-chunk `Engram` NVMe prefetch: split `> 10,485,760`-element FP32 prefill collectives into back-to-back stream-ordered `odl3_enqueue_big` slices (`EXL3_TP_ODL_AR3_BIG_MULTI=4`) so `EXL3_TP_SPAN=3584/4096` stays on the 1-hop OdinLink Thunderbolt mesh instead of falling back to host-synced RCCL, and stage the next prefill chunk's `Engram` `RowTable` entries (`next_input_ids` / `EXL3_ENGRAM_NEXT_PREFETCH=1`) asynchronously behind trailing transformer layers

34. `0034` ROCm: deterministic RDNA 3.5 WMMA `MXFP4` MoE prefill kernels (`mxfp4_rdna.cu`; rebuild the extension): zero-spill 2-tier `BM=32/64` dispatch (`small_up/down` scalar + `wmma_up_v2/wmma_down_v2` with XOR-swizzled LDS, expert-ID K-swizzle, and `waves_per_eu(6)`), replacing non-deterministic `atomicAdd` with coalesced FP32 `out_sorted` + `d_inv_slots` + canonical fixed-`k` `float4` gather (`2.71×` faster at `M=4096`, `0.000e+00` run-to-run variance, `rel_err=3.46e-5`)

35. `0035` DS4.1: bounded decoder replay prefill and 2-half `odl_ar3` block overlap (`deepseek_v41.py`, `model_tp_fn.py`, `model_tp_odl.py`, `model_tp_backend.py`, `block_sparse_mlp.py`, `dsv4.py`, `transformer.py`): skip redundant decoder-layer (`20..39`) prefill rows before `prompt_len - EXL3_DSV4_DECODER_REPLAY` (default `144`; preserves exact KV compression on layer 20 and sliding-window bounds, `KL < 0.005`), drop unused `y_sorted` scratch in MXFP4 MoE prefill (`-275 MiB`/box), and pipeline row-independent `o_proj` / mHC / MoE+shared across two `[0:mid]`/`[mid:seq]` halves (`EXL3_TP_PREFILL_OVERLAP=1`) overlapping async `odl_ar3` big-mesh collectives on a dedicated non-blocking HIP stream behind GPU compute

36. `0036` ROCm: native RDNA 3.5 WMMA DSA prefill attention/indexer (`dsa_wmma_rdna.{cuh,cu}`, `bindings.cpp`, `dsa_triton.py`; rebuild the extension) and bounded host `Engram` row cache (`row_table.py`): `rocm_dsa_attn_prefill` (`H=16/32`, `D_c=448 + D_r=64`, register-resident `Q`, single `K==V` load, DPP online softmax, fused eq. 26 de-rotation; `2.63–4.10×` faster than Triton, `max_diff=3e-5`) and `rocm_dsa_indexer_prefill` (16-wave `256×32` WMMA scorer with causal block skip; `2.44–3.17×` faster, bit-exact) gated by `EXL3_ROCM_DSA_WMMA=1`, plus `POSIX_FADV_RANDOM` (`EXL3_ROW_FADV_RANDOM=1`) and a collision-free bounded direct-mapped host raw-row cache (`EXL3_ROW_CACHE_MB=256`) in `RowTable`

37. `0037` ROCm: fused 2-launch `MXFP4+FP8` MoE decode and C++ AOT `BC_MXFP4MoE` (`mxfp4_rdna.{cuh,cu}`, `fp8_rdna.cu`, `blocksparse_mlp.{h,cpp}`, `blocksparse_mlp_bc.h`, `bindings.cpp`, `block_sparse_mlp.py`; rebuild the extension): fuses routed MXFP4 `gate+up+SwiGLU` + optional FP8 shared expert `gate+up+SwiGLU` (Launch 1, with zero-LDS `nt==1` fastpath) and canonical unique-expert `down+reduce+shared down` (Launch 2) from `7 -> 2` launches/layer (`-195` launches/token plain, `-210`/round DSpark, zero `c1`/`c2`/`gu` scratch traffic, bit-exact `det=0`), fuses FP8 `gate+up+SwiGLU` in `rocm_fp8_gated_mlp` (`3 -> 2` launches), and runs `routing_ds3_nogroup` + fused MoE+shared in one GIL-free C++ AOT call (`BC_MXFP4MoE`, gated by `EXL3_ROCM_MXFP4_FUSED_BC=1`)

38. `0038` ROCm: native HIP DSA decode attention/indexer, `3/3/2` (`24/24/16`) head split, and vision replay fix (`dsa_wmma_rdna.{cuh,cu}`, `bindings.cpp`, `dsv4_attn.cpp`, `bc_dsa.py`, `dsa_triton.py`, `dsa_mqa.py`, `dsv4.py`, `model_tp_fn.py`; rebuild the extension): adds RDNA 3.5 WMMA split-K decode attention (`rocm_dsa_attn_decode`, `H in {16, 24, 32}`, **`6.2–9.8×`** faster than Triton at `H=24`, cutting 40L decode attention from `2.59 ms` to `0.45–0.74 ms`), extends `rocm_dsa_attn_prefill` to `H=24`, and adds head-parallel WMMA `fewq` decode indexer (`rocm_dsa_indexer_decode`, **`4.5–5.8×`** faster than Triton); wires directly into `BC_DSV4Attention` (eliminating Triton decode AOT compiles — `2.1 s` warm-up — and narrowing `dsa_topk_gr` to `[0, ec)`); enables balanced `3/3/2` (`24/24/16`) attention head splits across all 40 layers on TP=3 (`pow2_units=False`, `EXL3_DSV4_POW2_GROUPS=1` reverts, keeping rank 2 at `16` heads, with a `pow2` fallback guard in `dsa_mqa.py`); and fixes bounded decoder replay in `model_tp_fn.py` to slice `input_ids`, invalidate cached `_vl_rows` masks, and skip `nc_chunk` vision chunks

Apply with `git am` to preserve authorship and commit identity:

    git clone https://github.com/anoane/exllamav3-anemone.git exllamav3-dsv41f
    cd exllamav3-dsv41f
    git fetch origin dsv41f
    git checkout -b multi-node-rocm d45e89611738e9134f72f5c9679cc9eae113bba8
    git am /path/to/patches/exllamav3/*.patch

`setup.sh` performs these steps automatically into `src/exllamav3-dsv41f`.

License: ExLlamaV3 is MIT (Copyright (c) 2025 Turboderp); these patches are
MIT (Copyright (c) 2026 David Canar), see the repository LICENSE/NOTICE.
