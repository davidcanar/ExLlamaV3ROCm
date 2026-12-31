# ExLlamaV3ROCm

Serve **DeepSeek-V4.1-Flash-1214** (native full-precision `MXFP4 + FP8`, TP=3), **DeepSeek-V4.1-Flash-1017** (EXL3 `2.9 / 3.84 bpw`, TP=2 or TP=3), and **Ergo-1.1T** (TP=3) across **two or three AMD Strix Halo (`gfx1151`, 128 GB) machines** linked over Thunderbolt / USB4 cables.

This repository packages the full working stack: a one-shot installer (`setup.sh`), 36 ExLlamaV3 ROCm & multi-node tensor-parallel patches, OdinLink-Five multi-cable Thunderbolt transport (`odl_ar2` / `odl_ar3` 1-hop collectives, Linux `7.2–7.4` kernel compatible), and an OpenAI-compatible HTTP server with **DSpark speculative decoding**, **multi-session KV prefix caching**, **NVMe disk spill**, and **vision input** (DS4.1).

---

## Supported Configurations

| | DeepSeek-V4.1-Flash-1214 (TP=3) | DeepSeek-V4.1-Flash-1017 (TP=3) | DeepSeek-V4.1-Flash-1017 (TP=2) | Ergo-1.1T (TP=3) |
| --- | --- | --- | --- | --- |
| **Model** | [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) or [`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8) | DeepSeek-V4.1-Flash-1017 | DeepSeek-V4.1-Flash-1017 | `Amazon-FMR/Ergo` (1.1T total / 55B active MoE) |
| **Hardware** | 3 × 128 GB Strix Halo, 3-cable triangle | 3 × 128 GB Strix Halo, 3-cable triangle | 2 × 128 GB Strix Halo, 1 USB4 cable | 3 × 128 GB Strix Halo, 3-cable triangle |
| **Quantization** | **Native HF checkpoint** (`475.25 GiB` total: `286 GiB` `MXFP4` routed MoE + `[32,32]` UE8M0 `FP8` dense/shared + `189.2 GiB` NVMe-streamed Engrams — zero re-quantization) | `3.84 bpw` mixed 3/4-bit (`256 GiB`) or `3.5 bpw` (`240 GiB`) + Engram (`189 GiB`) | `2.9 bpw` EXL3 (`196 GiB`) + Engram (`189 GiB`) | `ergo-k6`: `2/3`-bit routed MoE + 6-bit dense (`331 GiB` GTT + `8 GiB` NVMe-streamed embeddings) |
| **Speculative Drafter** | TP-split native `1214` DSpark MTP (`MXFP4 + FP8`, built-in) | TP-split DSpark MTP (`dspark-k6` 6-bit or built-in) | DSpark MTP (built-in 4-bit) | TP-split `ergo-dspark-k6` (6-bit, `2.42 GiB`, `4K` window) |
| **Context Window** | **1M** tokens | **1M** tokens | **512K** tokens | **1M** tokens (`k2v2` quantized global KV, FP16 SWA) |
| **Prefix Cache & Spill** | 12 sessions + per-rank NVMe spill | 12 sessions + per-rank NVMe spill | 4 sessions + per-rank NVMe spill | 8 sessions + per-rank NVMe spill + 8 isolated GPU drafter rings |
| **Concurrency** | Up to 8 streams (**batched plain ≤6 / batched DSpark ≤4**) | Up to 8 streams (**batched plain ≤6 / batched DSpark ≤4**) | 1 active stream | 1 active stream |
| **Vision (Images)** | Supported (up to 100 images/req) | Supported (up to 100 images/req) | Supported (up to 16 images/req) | Text-only model |
| **Reasoning & Tools** | `reasoning_content` + DSML tool calls | `reasoning_content` + DSML tool calls | `reasoning_content` + DSML tool calls | `<ctrl1>/<ctrl2>` reasoning + `<ctrl3>/<ctrl4>` JSON tool calls |
| **Decode Collective** | `odl_ar3` (1-hop mesh) + big-path mesh prefill | `odl_ar3` (1-hop mesh) + big-path mesh prefill | `odl_ar2` (1-hop, 1 cable) | Multi-chunk `odl_ar3` + mesh reduce-scatter/all-gather prefill |
| **Controller (Box1)** | `./tools/ds41/ds41_1214_start.sh` | `./tools/ds41/tp3_start.sh` | `./exl3ds4.sh` | `./tools/ds41/ergo_start.sh` |
| **OpenAI `model` ID** | `deepseek-v4.1-flash` | `deepseek-v4.1-flash` | `deepseek-v4.1-flash` | `ergo-1.1t` |

---

## Measured Performance

All numbers below were measured end-to-end over HTTP (`:1234`) on Strix Halo (`gfx1151`) machines running Fedora 44 (validated on kernels `7.2.14` and Fedora Koji `7.4.0-59.fc46`) with OdinLink Thunderbolt collectives enabled.

### 1. DeepSeek-V4.1-Flash-1214 — TP=3 (Native `MXFP4 + Block FP8`, 475 GiB, 1M context)

Measured on [`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8) (identical tensor layout and sizes to [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)) running directly from the native 48-shard Hugging Face checkpoint with zero EXL3 conversion:

| Workload | Throughput | Latency / Round | DSpark Stats |
| --- | ---: | ---: | ---: |
| Plain decode (`speculative: false`, `T=0`) | **25.4 tok/s** | 39.4 ms/tok | — |
| DSpark, short prose (`T=0`, 192 tok) | **35.0 tok/s** | 68.6 ms/rd | 2.40 tok/rd |
| DSpark, thinking + math reasoning (`T=0.6`, 512 tok) | **47.1 tok/s** | 77.6 ms/rd | 70.7% acc (3.66 tok/rd) |
| DSpark, sustained coding (`T=0`, 512 tok) | **47.6–50.1 tok/s** | **75.7–78.0 ms/rd** | **77.1–81.4% acc** (3.71–3.79 tok/rd) |
| DSpark, 12.6K context coding (`T=0`, top-k regime) | **42.1 tok/s** | **75.0 ms/rd** | 70.4% acc (3.16 tok/rd) |
| Cold prefill (`8.5K / 17.0K / 21.3K / 25.6K / 29.9K` tok, bounded replay `144`) | **1,120–1,479 tok/s** | 7.6 s / 12.2 s / 14.9 s / 17.6 s / 20.2 s | Linux `7.4` + patches `0034`–`0036` (up from `491–498 tok/s`; **2.97×** at 29.9K; `KL=0.0049` vs exact, `KL=0.0` run-to-run) |
| Cold prefill (`17.0K / 21.3K` tok, exact 40-layer `replay=0`) | **733–778 tok/s** | 23.2 s / 27.4 s | Zero replay approximation (`+48–56%` over baseline from WMMA MoE + WMMA DSA + `odl_ar3` overlap) |
| Prefix-cached 11.8K follow-up TTFT | — | **0.93 s** | 99.83% cache hit |

#### Cold Prefill Optimization Progression (`patches/exllamav3/0034`–`0036`, `odl_ar3`, Linux `7.4`)

| Configuration | ~8.5K tok | ~17.0K tok | ~21.3K tok | ~25.6K tok | ~29.9K tok | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Previous baseline (`0033`, Linux `7.2.14`) | 490.9 tok/s | 495.0 tok/s | — | — | 498.3 tok/s | `16.7 s / 33.0 s / 57.7 s` |
| Fedora Koji Linux `7.4.0-59.fc46` baseline | — | — | 505.3 tok/s | — | — | Updated `thunderbolt` + `odl_tb5` (`0014`) + USB4 IRQ affinity |
| + Deterministic WMMA MXFP4 MoE (`0034`) + `odl_ar3` 2-half overlap (`0035`, `replay=0`) | 653.9 tok/s | — | 697.1 tok/s | — | — | Exact 40-layer; `MXFP4` MoE `66.2 -> 24.4 ms` (**2.71×**) |
| + Bounded decoder replay `144` (`0035`) + `odl_ar3` 2-half overlap | 1,156.4 tok/s | — | 1,305.3 tok/s | 1,318.3 tok/s | — | `1-wave` `odl3_big_wait_kernel` + `[0:mid]/[mid:seq]` pipeline |
| **Full stack (`0034`–`0036`, `replay=0`, exact 40-layer)** | — | **733.4 tok/s** | **778.2 tok/s** | — | — | `+48–56%` exact; WMMA DSA attn (**2.6–4.1×**) + indexer (**2.5×**) |
| **Full stack (`0034`–`0036`, `replay=144`, default)** | **1,119.7 tok/s** | **1,390.6 tok/s** | **1,428.1 tok/s** | **1,457.0 tok/s** | **1,479.2 tok/s** | **2.97×** at 29.9K (`20.2 s` vs `57.7 s`); `KL=0.00000000` run-to-run, `KL=0.0049` vs exact |

- **Verification:** `KL=0.00000000` run-to-run determinism across 40 layers/3 nodes; `KL=0.0049` and `top1=100%` (`exact16=True`) for `replay=144` vs exact `replay=0`; identical DSpark acceptance (`2.0189` at 8.5K); `12.5–14.5 GiB` `MemAvailable` per box.

#### Concurrent Multi-Session Batched Decode (`x1–x6`, 256 tok/stream, thinking on)

True batched decode across concurrent sessions inside `proto 6` (patch `0032` + `tp_engine.py`: batched `DSV4Attention` projections, `EXL3_FP8_GEMV_MAX_M=32`, multi-chunk `odl_ar3`, batched TP-split DSpark drafting & verify with automatic verify-row budgeting `EXL3_TP_BATCH_SPEC_MAX_M=12` and adaptive low-acceptance `k=0` bypass):

| Mode | Load | Avg TTFT | Aggregate Decode | Per-Stream | Scale vs `x1` | Wall Time |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Default DSpark Auto — Code (`T=0.0`)** | **x1** | 583 ms | **46.6 tok/s** | 46.6 tok/s | 1.00× | 6.1 s |
| | **x2** | 1,128 ms | **58.4 tok/s** | 30.7 tok/s | **1.25×** | 9.9 s |
| | **x3** | 1,655 ms | **64.5 tok/s** | 22.4 tok/s | **1.38×** | 13.6 s |
| | **x4** | 2,187 ms | **69.4 tok/s** | 17.7 tok/s | **1.49×** | 17.0 s |
| **Default DSpark Auto — Prose (`T=1.0`, `top_p=0.95`)** | **x1** | 582 ms | **28.4 tok/s** | 28.4 tok/s | 1.00× | 9.6 s |
| | **x2** | 1,150 ms | **41.2 tok/s** | 21.1 tok/s | **1.45×** | 13.6 s |
| | **x3** | 1,676 ms | **41.0 tok/s** | 14.6 tok/s | **1.44×** | 20.4 s |
| | **x4** | 2,192 ms | **47.2 tok/s** | 12.1 tok/s | **1.66×** | 23.9 s |
| **Plain Batched (`speculative: false`, Prose `T=1.0`)** | **x1** | 557 ms | **25.5 tok/s** | 25.5 tok/s | 1.00× | 10.6 s |
| | **x2** | 1,097 ms | **38.0 tok/s** | 19.0 tok/s | **1.49×** | 14.6 s |
| | **x3** | 1,665 ms | **47.8 tok/s** | 15.9 tok/s | **1.88×** | 17.7 s |
| | **x4** | 2,188 ms | **53.8 tok/s** | 13.4 tok/s | **2.11×** | 21.2 s |
| | **x6** | 3,254 ms | **63.1 tok/s** | 10.5 tok/s | **2.48×** | 27.6 s |

- **Cold boot & headroom:** Boots to `/health` HTTP 200 in **~207–217 s**, leaving **~14.0 / 14.0 / 15.0 GiB `MemAvailable`** across `Box1 / Box2 / Box3` (`EXL3_TP_SPAN=4096`, `EXL3_TP_BUDGETS=111.5,112.5,109.0`, `EXL3_TP_INPROC_WORKER=1`, glibc `64 KiB` `M_MMAP_THRESHOLD` keeping `RssAnon` at `~5.1–5.7 GiB/box`).

### 2. DeepSeek-V4.1-Flash-1017 — TP=2 (`2.9 bpw`, 512K context)

| Prompt Length | DSpark (greedy) | DSpark (sampled T=1.0) | Plain Decode |
| --- | ---: | ---: | ---: |
| 847 tokens | **34.8 tok/s** | **34.5 tok/s** | 25.4 tok/s |
| 25,669 tokens | **36.4 tok/s** | **30.4 tok/s** | 24.5 tok/s |
| 62,822 tokens | **35.6 tok/s** | **33.2 tok/s** | 24.3 tok/s |

- **Prefill:** ~300 tok/s cold; cached 19.8K follow-up answers in **0.47 s** TTFT (vs. 65 s cold).
- **Headroom:** ~3.6 GiB free RAM on Box1, ~2.0 GiB on Box2.

### 3. DeepSeek-V4.1-Flash-1017 — TP=3 (`3.84 bpw` + `dspark-k6` / `3.5 bpw`, 1M context)

| Workload | Throughput | Latency / Round | DSpark Acceptance |
| --- | ---: | ---: | ---: |
| Plain decode (`speculative: false`) | **31.0 tok/s** | 32.3 ms/tok | — |
| DSpark, short replies (greedy / T=0.7) | **39.1–42.2 tok/s** | 54.0–55.3 ms/rd | 78.6% |
| DSpark, sustained code (512 tok, 6-bit drafter) | **59.6–61.0 tok/s** | 76.3 ms/rd | 82.9% (4.4 tok/rd) |
| DSpark, 11.5K context (top-k regime) | **55.6 tok/s** | 79.5 ms/rd | 78.0% |

- **Prefill:** **~497–511 tok/s** cold sustained (28K–105K context, **207 s** for 105K tokens; up from ~360 tok/s via multi-group fused mixed-bit MoE `0030`, per-H `dsa_mqa` tiling, `EXL3_TP_ODL_AR3_BIG=1`, and proto-6 tail-only DSpark priming); cached 10K NVMe-spilled conversation reloads in **0.8 s**.
- **6-bit vs. 4-bit drafter (`model-3.84bpw`):** Using the extracted 6-bit drafter (`~/exl3ds4/dspark-k6`, default when present) improves sustained code from 55.8 -> **59.6–60.8 tok/s** and short prose acceptance from 65.0% -> **78.9%**.
- **Headroom:** **~24–30 GiB free VRAM** on Box1 (after DSpark + Vision) and **~19–23 GiB available RAM** per box.

### 4. Ergo-1.1T — TP=3 (`ergo-k6` + `ergo-dspark-k6`, 1M `k2v2` context)

| Workload | Context | Throughput | Latency | DSpark Stats |
| --- | ---: | ---: | ---: | --- |
| Plain decode (`speculative: false`) | Short / 64.5K | **12.6–12.9** / **12.0 tok/s** | 78.0 / 83.6 ms/tok | — |
| DSpark, short coding (greedy / T=0.7) | Short | **25.0–27.2 tok/s** | 37–40 ms/tok | 77–88% acc (4.7–5.3 tok/rd) |
| DSpark, short prose (greedy) | Short | **17.6–18.1 tok/s** (up to **28.9** summary) | 55–57 ms/tok | 63–66% acc (2.45 tok/rd) |
| DSpark, 2K coding/guide (`T=0`) | **64.4K -> 66.5K** | **23.4 tok/s** | 42.7 ms/tok | **87.8% acc** (4.17 tok/rd) |
| DSpark, resumed `<ctrl1>` thinking + prose (`T=0.6`, after intervening session) | **64.5K** | **15.5 tok/s** | 144.0 ms/rd | **65.4% acc** (`99.9%` prefix cached) |
| Cold prefill | 1.7K / **64.5K** | **118.7** / **134.9 tok/s** | 14.4 s / 477.8 s | Tail-only drafter priming |
| Prefix-cached follow-up TTFT | 1.7K / **66.5K** | **2,560** / **64,019 eff. tok/s** | **0.69 s** / **1.15 s** | 98.7–99.95% cache hit |

- **Cold boot & headroom:** Loads across all 3 boxes in **~60–81 s**, leaving **~2.5–3.6 GiB `MemAvailable`** balanced across all 3 boxes (`3.58 / 3.00 / 2.51 GiB` on `box1`/`box2`/`box3` with `EXL3_TP_BUDGETS=109.8,111.7,112.3`) and zero swap thrashing under multi-agent or long-context workloads.
- **6-bit dense quantization quality (`ergo-k6` vs. BF16 dense, 32,752 held-out tokens):** KL **0.01689**, Top-1 **97.49%**, PPL `3.9011 -> 3.9128` (`+0.30%`).

---

## Requirements

- **Machines:** 2 (TP=2) or 3 (TP=3) AMD Strix Halo (`gfx1151`) machines with **128 GB unified memory** each.
- **OS:** Fedora 44 (validated on kernels `7.2.14-200.fc44.x86_64` and Koji `7.4.0-59.fc46.x86_64`), same username and install path (`~/exl3ds4`) on every box, with passwordless SSH (`BatchMode=yes`) from Box1 to Box2 and Box3.
- **Cables & network:**
  - **TP=2:** 1 USB4/Thunderbolt cable between Box1 (`10.0.2.1`) and Box2 (`10.0.2.2`).
  - **TP=3:** 3 USB4/Thunderbolt cables wired in a triangle so every box connects directly to both peers:

| Box | Thunderbolt IP | Role |
| --- | --- | --- |
| **Box1** | `10.0.2.1` | Rank 0, HTTP API (`:1234`), controller & watchdog |
| **Box2** | `10.0.2.2` | Rank 1 worker |
| **Box3** | `10.0.2.3` | Rank 2 worker (TP=3 only) |

- **Disk space per box:**
  - DeepSeek-V4.1-Flash-1214 TP=3 (native `MXFP4 + FP8`): ~475.3 GiB (`286 GiB` GPU weights + `189.2 GiB` NVMe-streamed Engrams in 48 shards) + optional spill cache
  - DeepSeek-V4.1-Flash-1017 TP=2 (`2.9 bpw`): ~385 GiB (`196 GiB` model + `189 GiB` Engram) + optional spill cache
  - DeepSeek-V4.1-Flash-1017 TP=3 (`3.84 bpw`): ~456 GiB (`256 GiB` model + `189 GiB` Engram + `11 GiB` `dspark-k6`)
  - Ergo-1.1T TP=3 (`ergo-k6`): ~342 GiB (`339 GiB` model + `2.4 GiB` `ergo-dspark-k6`)

---

## Installation

### Step 1 — Clone and build the software stack (on every box)

Run on **all boxes** at the same path (`~/exl3ds4`). `setup.sh` is idempotent and installs the Python 3.12 venv, ROCm 10.1 / PyTorch wheels, patched ExLlamaV3 (`patches/exllamav3/0001..0036`), OdinLink userspace/RCCL plugin, `odl_ar2`/`odl_ar3`, and the native `gfx1151` C++/HIP extension:

```bash
git clone https://github.com/davidcanar/ExLlamaV3ROCm.git ~/exl3ds4
cd ~/exl3ds4

# Use --no-model if you plan to download DS4.1 3.84bpw or Ergo-1.1T instead of the default 2.9bpw checkpoint:
./setup.sh --no-model
# (Or run `./setup.sh` without flags to also download DS4.1 2.9bpw + Engram automatically for TP=2.)
```

> **Prerequisites:** `git rsync cmake make gcc curl sha256sum` and `kernel-devel` matching the running kernel (`uv` is installed automatically if missing).

### Step 2 — Configure unified memory & OdinLink Thunderbolt modules (root, once per box)

1. Add the unified-memory parameters to your GRUB kernel command line (allocates up to 124 GiB GTT/VRAM on 128 GB systems):
   ```text
   amd_iommu=off amdgpu.gttsize=126976 ttm.pages_limit=32505856
   ```
2. Build and install the patched `thunderbolt` core + `odl_tb5` driver and reboot:
   ```bash
   cd ~/exl3ds4
   odinlink-multilink/build.sh
   sudo odinlink-multilink/install.sh
   printf 'omit_drivers+=" thunderbolt "\n' | sudo tee /etc/dracut.conf.d/60-odl-multilink.conf
   sudo dracut --force --regenerate-all && sudo reboot
   ```
3. After rebooting all boxes, verify the fabric and GPU extension on every box:
   ```bash
   /usr/local/bin/odl-state                                          # 1 ready device per cable (2/box on TP=3)
   source ~/exl3ds4/env.sh && python ~/exl3ds4/scripts/smoke_torch.py --require-ext
   ```

If a box boots late and `odl-state` shows an unready link, run `sudo systemctl restart odinlink` on all boxes together. For Thunderbolt interface IP setup (`10.0.2.1/2/3`) and kernel-update steps, see [odinlink-multilink/docs/RUNBOOK.md](odinlink-multilink/docs/RUNBOOK.md).

### Step 3 — Download / prepare model checkpoints (mirror to the same path on every box)

Download on one box and copy to peers over Thunderbolt (`rsync` or `scripts/sync_model_to_box1.sh`) so every box has the same folder path.

#### Option A — DeepSeek-V4.1-Flash-1214 (TP=3, Native `MXFP4 + FP8` — recommended, zero quantization needed)

Patch `0031` loads `DeepSeek-V4.1-Flash-1214` **directly from its native 48-shard Hugging Face checkpoint** (`MXFP4` routed experts + `[32, 32]` UE8M0 `FP8` dense/shared + built-in `1214` DSpark MTP drafter + NVMe-streamed `model-00047/00048` Engram shards + Vision tower) with **no EXL3 conversion step**. Download **either** the official checkpoint or the derisked/abliterated release we currently serve into `~/exl3ds4/model-1214-fp8` and mirror that folder to all 3 boxes:

```bash
# Either 1) Official DeepSeek-V4.1-Flash-1214 release (475.25 GiB, 48 shards):
~/exl3ds4/.venv/bin/hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
    --local-dir ~/exl3ds4/model-1214-fp8

# Or 2) Derisked / abliterated release currently used in our live TP=3 deployment (475.25 GiB, 48 shards):
~/exl3ds4/.venv/bin/hf download Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8 \
    --local-dir ~/exl3ds4/model-1214-fp8
```

- Shards `model-00047-of-00048.safetensors` and `model-00048-of-00048.safetensors` (`189.2 GiB`) inside `model-1214-fp8` hold the `1214` Engram tables and are streamed automatically from NVMe (`tp_engine.py` detects them in place; no separate `engram-src-1214` copy is required).

#### Option B — DeepSeek-V4.1-Flash-1017 (TP=2, `2.9 bpw`)

If you ran `./setup.sh` without `--no-model`, both folders are already downloaded and SHA-verified. Otherwise:

```bash
~/exl3ds4/.venv/bin/hf download LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw \
    --local-dir ~/exl3ds4/model
~/exl3ds4/.venv/bin/hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 \
    model-00047-of-00048.safetensors model-00048-of-00048.safetensors \
    --local-dir ~/exl3ds4/engram-src-1017
```

#### Option C — DeepSeek-V4.1-Flash-1017 (TP=3, `3.84 bpw` or `3.5 bpw`)

```bash
# Recommended 3.84 bpw (mixed 3/4-bit per-expert MoE, supported natively by patch 0020):
~/exl3ds4/.venv/bin/hf download ChimeraWerks/DeepSeek-V4.1-Flash-1017-EXL3-3.84bpw-abliterated \
    --local-dir ~/exl3ds4/model-3.84bpw

# Mandatory Engram source shards (shared across all DS4.1 quants):
~/exl3ds4/.venv/bin/hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 \
    model-00047-of-00048.safetensors model-00048-of-00048.safetensors \
    --local-dir ~/exl3ds4/engram-src-1017
```

- `tp3_start.sh` auto-selects `~/exl3ds4/model-3.84bpw` -> `model-3.5bpw` -> `model` in that order.
- *(Optional)* To use the 6-bit MTP drafter alongside `model-3.84bpw`, place the extracted 6-bit MTP checkpoint in `~/exl3ds4/dspark-k6` on all 3 boxes (`tp3_start.sh` enables it automatically when present; pass `EXL3_TP_DSPARK_MODEL_DIR=none` to use the built-in 4-bit drafter).

#### Option D — Ergo-1.1T (TP=3, `ergo-k6` + `ergo-dspark-k6`)

Ergo-1.1T fits inside `3 × 128 GB` by pairing `2/3`-bit routed MoE experts (`315.75 GiB`) with calibrated 6-bit EXL3 dense layers (`15.29 GiB`, replacing `39.5 GiB` BF16 dense weights) plus NVMe-streamed FP32 `tok_embeddings` (`8.00 GiB`, `0 GiB` RAM) and a 6-bit EXL3 drafter (`2.42 GiB`):

1. Download the base routed experts from [`Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks`](https://huggingface.co/Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks).
2. Requantize the BF16 dense projections (`q/k/v/o_proj`, L0 MLP, 63 `shared_experts`, `lm_head`) to 6-bit EXL3 `mul1` using [`scripts/requant_ergo_dense_k6.py`](scripts/requant_ergo_dense_k6.py) and place the resulting checkpoint in `~/exl3ds4/ergo-k6` on all 3 boxes.
3. Quantize [`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark) to 6-bit EXL3 `mul1` using [`scripts/quant_ergo_dspark_k6.py`](scripts/quant_ergo_dspark_k6.py) and place it in `~/exl3ds4/ergo-dspark-k6` on all 3 boxes.

---

## Running & Switching Configurations

Always manage the cluster from **Box1**. Run **one stack at a time** (all three share the GPUs and ports `1234` / `29650` / `29651`).

### DeepSeek-V4.1-Flash — TP=2 (Box1 + Box2)

```bash
~/exl3ds4/exl3ds4.sh start      # probes cable map, starts rank 1 + rank 0 (~2 min load)
~/exl3ds4/exl3ds4.sh status     # exit code 0 ready, 3 loading, 1 down
~/exl3ds4/exl3ds4.sh logs       # follow rank 0 (logs rank1 / logs all)
~/exl3ds4/exl3ds4.sh stop       # stop both boxes
~/exl3ds4/exl3ds4.sh probe      # print live cable map (when stopped)
```

### DeepSeek-V4.1-Flash-1214 — TP=3 Native `MXFP4 + FP8` (Box1 + Box2 + Box3)

```bash
~/exl3ds4/tools/ds41/ds41_1214_start.sh start     # serves ~/exl3ds4/model-1214-fp8 (~3.5 min load) + watchdog
~/exl3ds4/tools/ds41/ds41_1214_start.sh status    # checks HTTP /health, workers, and watchdog
~/exl3ds4/tools/ds41/ds41_1214_start.sh logs      # follow rank 0 log
~/exl3ds4/tools/ds41/ds41_1214_start.sh restart   # clean stop + start preserving 1214 defaults
~/exl3ds4/tools/ds41/ds41_1214_start.sh stop      # stops watchdog and all 3 boxes
~/exl3ds4/tools/ds41/ds41_1214_start.sh probe     # print 3-box cable map (when stopped)
```

- To serve a custom checkpoint path, pass `EXL3_TP_MODEL_DIR=/path/to/checkpoint ~/exl3ds4/tools/ds41/ds41_1214_start.sh start`.

### DeepSeek-V4.1-Flash-1017 — TP=3 EXL3 `3.84 bpw` (Box1 + Box2 + Box3)

```bash
~/exl3ds4/tools/ds41/tp3_start.sh start     # probes cables, starts ranks 1 & 2, rank 0, + watchdog
~/exl3ds4/tools/ds41/tp3_start.sh status    # checks HTTP /health, workers, and watchdog
~/exl3ds4/tools/ds41/tp3_start.sh logs      # follow rank 0 log
~/exl3ds4/tools/ds41/tp3_start.sh restart   # clean stop + start preserving settings
~/exl3ds4/tools/ds41/tp3_start.sh stop      # stops watchdog and all 3 boxes
~/exl3ds4/tools/ds41/tp3_start.sh probe     # print 3-box cable map (when stopped)
```

### Ergo-1.1T — TP=3 (Box1 + Box2 + Box3)

```bash
~/exl3ds4/tools/ds41/ergo_start.sh start    # serves ~/exl3ds4/ergo-k6 + ergo-dspark-k6 (~75 s load)
~/exl3ds4/tools/ds41/ergo_start.sh status   # checks HTTP /health, workers, and watchdog
~/exl3ds4/tools/ds41/ergo_start.sh restart  # clean stop + start preserving Ergo defaults
~/exl3ds4/tools/ds41/ergo_start.sh stop     # stops watchdog and all 3 boxes (cleans /dev/shm)
```

### Switching between DeepSeek-V4.1-1214, DeepSeek-V4.1-1017, and Ergo-1.1T (TP=3)

If multiple checkpoints reside on all 3 boxes, switching requires zero code changes:

```bash
# Ergo-1.1T -> DeepSeek-V4.1-Flash-1214 (native MXFP4 + FP8)
~/exl3ds4/tools/ds41/ergo_start.sh stop && ~/exl3ds4/tools/ds41/ds41_1214_start.sh start

# DeepSeek-V4.1-Flash-1214 -> Ergo-1.1T
~/exl3ds4/tools/ds41/ds41_1214_start.sh stop && ~/exl3ds4/tools/ds41/ergo_start.sh start

# Ergo-1.1T -> DeepSeek-V4.1-Flash-1017 (EXL3 3.84bpw)
~/exl3ds4/tools/ds41/ergo_start.sh stop && ~/exl3ds4/tools/ds41/tp3_start.sh start
```

> **Watchdog note:** Both TP=3 launchers start a watchdog on Box1 (`~/exl3ds4/logs/tp3-watchdog.log`) that restarts all three ranks cleanly if any rank exits or hits an unrecoverable worker error (never judging by HTTP, so long prefills are never mistaken for hangs). Always stop TP=3 via `tp3_start.sh stop` or `ergo_start.sh stop` (or disable with `EXL3_TP3_WATCHDOG=0`).

---

## Using the OpenAI-Compatible API

All three stacks expose the same HTTP API on Box1 (`0.0.0.0:1234`):

- `POST /v1/chat/completions` (streaming & non-streaming)
- `POST /v1/completions`
- `GET /v1/models`, `GET /health`, `GET /metrics` (Prometheus), `GET /tp/status`

### Example requests

```bash
# DeepSeek-V4.1-Flash (TP=2 or TP=3)
curl http://localhost:1234/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
    "model": "deepseek-v4.1-flash",
    "messages": [{"role": "user", "content": "Write a Python binary search."}],
    "max_tokens": 512
  }'

# Ergo-1.1T (TP=3)
curl http://localhost:1234/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
    "model": "ergo-1.1t",
    "messages": [{"role": "user", "content": "Explain Raft leader election concisely."}],
    "max_tokens": 512,
    "chat_template_kwargs": {"enable_thinking": true}
  }'
```

### Per-request extensions

| Field | Effect |
| --- | --- |
| `"speculative": false` | Disable DSpark for this request (enabled by default for greedy and sampled decoding) |
| `"spec_k": N` | Cap speculative draft length (`1..5` on DS4.1, `1..7` on Ergo-1.1T) |
| `"cache_prompt": false` | Bypass prefix cache lookup and checkpoint saving for this request |
| `"cache_salt": "..."` | Isolate or reset the prompt-cache namespace |
| `"session": 1..4` | Pin a specific conversation slot (normally omitted; prefix auto-matching routes automatically) |
| `"chat_template_kwargs"` | DS4.1: `{"thinking": false}` (or `"reasoning_effort"`); Ergo-1.1T: `{"enable_thinking": false}` |
| `"decoder_replay": N` | Override bounded decoder replay rows (`144` default, `0` forces full 40-layer prefill) |
| `"prefill_overlap": bool` | Toggle 2-half `odl_ar3` prefill compute/comm overlap for this request |

- **Vision (DS4.1 TP=2 / TP=3):** Send standard OpenAI `{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}` parts; DSpark, prefix caching, and SSE streaming all compose with vision.
- **Multi-session KV cache & NVMe spill:** Independent conversations share the KV pool (`EXL3_TP_SESSIONS=12` / `EXL3_TP_CONCURRENCY=8` / `EXL3_DEFAULT_MAX_TOKENS=262144` on DS4.1 with post-turn unused KV page trimming and bounded `512 MiB` `HostPool`; `8` / `1` on Ergo-1.1T) and are matched automatically by prompt prefix. When more conversations arrive, the LRU session spills to per-rank NVMe images (with `POSIX_FADV_DONTNEED` page-cache release and `malloc_trim(0)`) and reloads transparently on its next turn instead of re-prefilling. On Ergo-1.1T, each of the 8 hot sessions owns an isolated GPU drafter KV ring (`8 × 20` pages = `300 MiB` at `4K` window) so multi-agent tool workflows avoid spill churn and keep speculative acceptance intact.

---

## Configuration & Key Knobs

### Customizing hosts / addresses (for other rigs)

| Variable | Default | Meaning |
| --- | --- | --- |
| `EXL3DS4_ROOT` | Checkout dir | Install root (must match on every box) |
| `EXL3_BOX2`, `EXL3_BOX3` | `10.0.2.2`, `10.0.2.3` | SSH targets for TP=3 workers (from Box1) |
| `EXL3DS4_REMOTE` | `davidcanar@10.0.2.2` | SSH target for TP=2 rank 1 (from Box1) |
| `EXLLAMA_MASTER_ADDR` | `10.0.2.1` | Rank 0 rendezvous & control-channel address |
| `EXL3_HTTP_PORT` | `1234` | OpenAI HTTP listen port on Box1 |
| `EXL3_IFACE` | Auto-detected `thunderbolt*` | Override NCCL bootstrap network interface |
| `EXL3_TP3_NO_PROBE` / `EXL3_TP2_NO_PROBE` | Unset | Set `1` to skip OdinLink cable probing and use explicit `ODL_RCCL_PEERS_*` |

### Runtime tuning & feature toggles

| Variable | DS4.1 TP=3 Default | Ergo-1.1T TP=3 Default | Purpose |
| --- | --- | --- | --- |
| `EXL3_TP_BUDGETS` | `111.5,112.5,109.0` (`1214`) / `101,101,98` (`1017`) | `109.8,111.7,112.3` | Per-rank weight budget (GiB) |
| `EXL3_TP_SPAN` | `4096` (`1214`) / `2048` (`1017`) | `512` | Prefill chunk rows (multi-chunk `odl_ar3` mesh + cross-chunk Engram prefetch) |
| `EXL3_DSV4_DECODER_REPLAY` | `144` (`0` disables) | — | Bounded decoder replay window for layers `20..39` during DS4.1 prefill (`0035`) |
| `EXL3_TP_PREFILL_OVERLAP` | `1` | `1` | 2-half `TransformerBlock` compute/comm pipeline over async `odl_ar3` big mesh (`0035`) |
| `EXL3_ROCM_DSA_WMMA` | `1` | — | Native RDNA 3.5 WMMA DSA prefill attention & indexer kernels (`0036`) |
| `EXL3_ROW_CACHE_MB` / `FADV_RANDOM` | `256` / `1` | `256` / `1` | Bounded direct-mapped host `Engram` raw-row cache (MiB) + `POSIX_FADV_RANDOM` (`0036`) |
| `EXL3_TP_IRQ_AFFINITY` | `1` | `1` | Exclude USB4/Thunderbolt DMA ring MSI-X IRQ CPUs (and SMT siblings) from worker threads |
| `EXL3_NATIVE_FP8_FP4` | `1` (`1214`) | `1` | Load native `MXFP4` + `[32,32]` UE8M0 `FP8` weights without dequantizing to FP16 |
| `EXL3_TP_COMPUTE_WEIGHTS` | Uniform | `1.06,1.06,0.88` | Asymmetric head/channel split (`3/3/2` KV heads on Ergo to keep Box3 light) |
| `EXL3_TP_CACHE_TOKENS` / `SAFE_CTX` | `1048576` | `1048576` | Shared KV pool & advertised max context |
| `EXL3_TP_KV_BITS` | `fp16` (DSA) | `k2v2` | Quantized global KV cache (`3.75/3.75/2.50 GiB` on Ergo) |
| `EXL3_TP_DSPARK` | `1` | `1` | Enable TP-split DSpark speculative decoding (`0` disables) |
| `EXL3_DSPARK_CONF` | `0.5` | `0.58` | Drafter confidence cutoff threshold |
| `EXL3_DSPARK_WINDOW` | Full | `4096` | Runtime drafter attention sliding window cap |
| `EXL3_TP_SESSIONS` / `CONCURRENCY` | `12` / `8` | `8` / `1` | Cached conversation slots / concurrent in-flight requests |
| `EXL3_TP_BATCH_DECODE` / `BATCH_SPEC` | `1` / `1` | `1` / `1` | Batched multi-session plain (`<=6`) & DSpark (`<=4`) decode inside proto 6 |
| `EXL3_TP_BATCH_SPEC_MAX_M` / `ADAPT` | `12` / `1` | `12` / `1` | Auto verify-row budget (`B=2/3: k<=3`, `B=4: k<=2`) + adaptive `k=0` bypass |
| `EXL3_FP8_GEMV_MAX_M` | `32` | `32` | RDNA 3.5 FP8 GEMV row threshold before FP16 `dequant_kn` fallback |
| `EXL3_DEFAULT_MAX_TOKENS` | `262144` | `262144` | Default reply token budget when omitted (unused KV pages trim at turn end) |
| `EXL3_TP_DISK_CACHE` | `1` (`100 GiB`) | `1` (`100 GiB`) | Per-rank NVMe conversation spill tier |
| `EXL3_TP_ODL_AR3` / `ODL_AR3_BIG` | `1` / `0` | `1` / `1` | 1-hop OdinLink mesh all-reduces (decode + big prefill path) |
| `EXL3_TP_INPROC_WORKER` | `0` | `1` | Run TP worker in-process on each box (`+1.75 GiB` VRAM saved) |
| `EXL3_TP_EMBED_STREAM_FROM_DISK` | `0` | `1` | Stream FP32 `tok_embeddings` from NVMe (`0 GiB` RAM) + GPU LRU cache |
| `EXL3_GRAPHS` | `0` | `0` | Keep `0` on ROCm (avoids HIP graph kernarg pool growth) |

Full knob reference: [tools/ds41/README.md](tools/ds41/README.md#knobs-and-defaults).

---

## Key Engineering Highlights (`patches/exllamav3/0001..0036`)

- **DS4.1-1214 Prefill Acceleration Stack (`0034`–`0036`, `odl_ar3`, Linux `7.4`):** Lifted cold prefill from `491–498 tok/s` to **`1,120–1,479 tok/s`** (`8.5K–29.9K` tokens, **2.97×** at `29.9K`; `733–778 tok/s` even with exact 40-layer `replay=0`) with **`KL=0.00000000`** run-to-run determinism and zero decode regression:
  - **Linux `7.4` + OdinLink compatibility (`patches/linux/0001`, `patches/odinlink/0014`, `odinlink-multilink/build.sh`):** Updated `thunderbolt` XDomain patch and `odl_tb5` `tb_service` probe API (`LINUX_VERSION_CODE >= 7.4`) plus `objtool`/`sign-file` `kbuild` helper builds for Fedora Koji `7.4.0-59.fc46`, and added automatic USB4 DMA IRQ CPU affinity (`EXL3_TP_IRQ_AFFINITY=1`).
  - **Deterministic RDNA 3.5 WMMA MXFP4 MoE Prefill (`0034`):** Zero-spill 2-tier `BM=32/64` kernels (`small_up/down` + `wmma_up_v2/wmma_down_v2` with XOR-swizzled LDS, expert-ID K-swizzle, `waves_per_eu(6)`), replacing non-deterministic `atomicAdd` with coalesced FP32 `out_sorted` + `d_inv_slots` + canonical fixed-`k` `float4` gather (`66.2 -> 24.4 ms` at `M=4096`, **2.71×**, `0.000e+00` variance, `rel_err=3.46e-5`).
  - **Bounded Decoder Replay + 2-Half `odl_ar3` Overlap (`0035`, `odl_ar3.hip`):** Skips redundant decoder-layer (`20..39`) rows prior to `prompt_len - 144` (`EXL3_DSV4_DECODER_REPLAY=144`, `KL=0.0049` vs exact `replay=0`, identical DSpark acceptance), splits `odl3_big_wait_kernel<<<1, 1>>>` so GPU polling uses 1 lane instead of 40 CUs, and overlaps 3 of 4 big all-reduces per layer behind `[0:mid]`/`[mid:seq]` `o_proj`/MoE compute (`EXL3_TP_PREFILL_OVERLAP=1`, `+10–14%`).
  - **Native RDNA 3.5 WMMA DSA Attention/Indexer + Host Engram Row Cache (`0036`):** Replaces Triton prefill attention (`H=32`: `27.4 -> 10.4 ms` **2.63×**, `H=16`: `24.4 -> 5.95 ms` **4.10×**, `max_diff=3e-5`) and lightning indexer (`T=16K`: `24.2 -> 9.64 ms` **2.51×**, bit-exact) with dedicated `gfx1151` HIP WMMA kernels (`EXL3_ROCM_DSA_WMMA=1`), and adds `POSIX_FADV_RANDOM` + a collision-free `256 MiB` host raw-row cache in `RowTable` (`EXL3_ROW_CACHE_MB=256`).

- **DS4.1-1214 Prefill Speedups (`0030`, `0033` + `tp_engine.py`):** Sustained cold prefill lifted from `~405–420` to **~491–498 tok/s** (`+22–26%`, zero `odl_ar3` NACKs, zero decode regression) via per-`H` `dsa_mqa` prefill tiling (`EXL3_DSA_MQA_TUNE=1`, `2.28×` faster `H=16` on `box3`), `EXL3_TP_SPAN=4096` filling `BM=64` MXFP4 WMMA tiles (`384` experts `top-6` = `64` rows/expert), multi-chunk `odl3_enqueue_big` (`EXL3_TP_ODL_AR3_BIG_MULTI=4`) keeping `>10.48M`-element collectives on the 1-hop OdinLink Thunderbolt mesh, and cross-chunk asynchronous `Engram` NVMe `RowTable` prefetching (`EXL3_ENGRAM_NEXT_PREFETCH=1`) behind trailing layers.

- **Batched Multi-Session Decode & Batched DSpark (`0032` + `tp_engine.py`):** True batched plain (`<=6` streams, up to **2.48×** scaling / **63.1 tok/s**) and batched TP-split DSpark speculative decode (`<=4` streams, up to **69.4 tok/s** code / **47.2 tok/s** `T=1.0` prose) inside `proto 6`; batched `DSV4Attention` `Q/K/V`/compressor/indexer/`wo_a`/`wo_b` projections (`EXL3_DSV4_BATCH_PROJ=1`), `EXL3_FP8_GEMV_MAX_M=32` eliminating the `M > 16` dequant cliff, `x[:, :s_run]` sharded `lm_head` slicing in `mp_dspark_tp_draft_batch`, post-admission inbox draining, automatic `M<=12` draft-length budgeting, and adaptive low-acceptance `k=0` bypass with warm drafter KV rings.

- **DeepSeek-V4.1-Flash-1214 Native `MXFP4 + Block FP8` (`0031`):** Zero-conversion TP-split `LinearMXFP4` (`286 GiB` e2m1 + UE8M0) and `LinearFP8` (`[32, 32]` E4M3FN + UE8M0) loaders; channel-swizzled RDNA 3.5 `v_perm_b32` + `v_dot2_f32_f16` `rocm_fp8_gemv` / `rocm_fp8_grouped_gemv` (`180–206 GB/s` cold DRAM), `rocm_fp8_gated_mlp`, and zero-barrier `M=1` / deduplicated `M>=2` `rocm_mxfp4_moe_decode` (`200–220 GB/s`); zero-sync on-the-fly `BM=64` RDNA 3.5 WMMA (`v_wmma_f32_16x16x16_f16_w32`) `rocm_mxfp4_moe_prefill` (`30.3 ms/layer`); `BC_DSV4Attention::set_fp8` C++ AOT whole-attention fastpath on 36/40 FP8 trunk layers; fused 3-layer MTP `update_kv` + HIP Markov argmax; and `64 KiB` glibc `M_MMAP_THRESHOLD` pinning (`13–16 GiB` free RAM/box).

- **Transport (`0008`, `0014`, `0025`, `0026`):** `odl_ar2` / `odl_ar3` 1-hop OdinLink mesh collectives (~28 µs vs. ~140 µs RCCL), multi-chunk `odl_ar3` up to `512 KiB` for `D=8192` decode/verify, and stream-ordered mesh reduce-scatter + all-gather for prefill (`EXL3_TP_ODL_AR3_BIG=1`).
- **DeepSeek-V4.1 ROCm Decode (`0012`–`0020`):** Native mixed 3/4-bit MoE (`0020`), shared-expert TP split + hybrid fold (`0016`), serialized Engram prefetch + RAM-resident scale table (`0017`), TP-split DSpark drafter with 24-byte exact FP32 `odl_ar3` Markov argmax (`0018`), folded `D=5120` HyperConnection RMSNorm, and `BC_DSV4Attention` C++ AOT fastpath (`0019`).
- **Ergo-1.1T Architecture & Wave 1–4 Speedups (`0021`–`0028`):**
  - `ErgoModel` (3:1 local GPT-J RoPE / global NoPE, FP32 residual gates, per-expert RMSNorm, NVMe-streamed embeddings + GPU LRU cache, asymmetric `3/3/2` KV-head compute split, in-process cross-host workers).
  - Fused RDNA MoE decode (`exl3_rocm_ergo_moe_decode`), verify-time active expert deduplication (`exl3_ergo_moe_dot_bkt`), pipelined RDNA `exl3_moe` prefill (`MOE_ACT_ERGO_RELU2`), fused `ext.ergo_post_gate_norm`, and combined `[routed, shared]` MoE collectives (`191 -> 128` barriers/step).
  - Long-context RDNA 3.5 decode (`0028`): host `cache_seqlens_cpu` in `BC_Attention::split_config`, `BLOCK_ROWS=64` single-pass verify/draft KV + `(32, 4, 2)` tile + WGP-to-CU split sizing (`2.7×` faster 64K `q2/2` global verify attention), `EXL3_DSPARK_WINDOW=4096`, isolated per-session drafter rings, and tail-only prefill drafter priming.

Details on every patch: [patches/exllamav3/README.md](patches/exllamav3/README.md). Benchmarks & architecture deep dives: [docs/PERFORMANCE.md](docs/PERFORMANCE.md), [docs/tp3-runtime.md](docs/tp3-runtime.md), [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

---

## Known Limitations & Security

- **Security:** The HTTP server binds `0.0.0.0:1234` with **no authentication** — keep it on a trusted LAN or behind a reverse proxy.
- **Unified memory is tight:** GPU allocations come from system RAM (especially on TP=2 and Ergo-1.1T TP=3); avoid running other memory-heavy jobs on the nodes while serving.
- **Fault recovery:** If a rank dies mid-request, all ranks must restart (`tp3_start.sh` watchdog handles this automatically on TP=3); in-flight requests and the volatile session/NVMe cache reset on restart.
- **OdinLink CRC drops:** `odl_ar3` detects and retransmits dropped frames on both the decode (stream `243`) and big prefill (`EXL3_TP_ODL_AR3_BIG=1`, stream `244`) paths via instant gap NACKs + timeout NACKs, and latches a fail-fast GPU wait timeout (`ODL3_WAIT_MS`, default `30000` ms) so unrecoverable peer failures exit cleanly for the watchdog instead of spinning.

---

## Repository Layout

```text
setup.sh, env.sh              One-shot installer and shared ROCm/HIP environment
exl3ds4.sh                    TP=2 controller (DeepSeek-V4.1): start | stop | restart | status | logs | probe
tools/ds41/                   OpenAI HTTP server, TP engine, launchers, and 700+ CPU unit tests
  ds41_1214_start.sh          TP=3 controller + watchdog (DeepSeek-V4.1-Flash-1214 native MXFP4+FP8)
  tp3_start.sh                TP=3 controller + watchdog (DeepSeek-V4.1-Flash-1017 EXL3)
  ergo_start.sh               TP=3 controller + watchdog (Ergo-1.1T)
  tp3_serve.py / tp3_worker.py  TP=3 rank 0 server & rank 1..N-1 workers
  tp_serve.py / tp_rank1.py   TP=2 rank 0 server & rank 1 worker
  tp_engine.py                Lockstep TP runtime, DSpark loop, prefix caching, session & disk managers
  ergo_chat.py, ergo_parse.py Ergo chat template and streaming reasoning/tool-call parser
  odl_peer_probe.py           Per-boot OdinLink cable-map prober
patches/exllamav3/            36 ExLlamaV3 patches (git am) on PR #449 (d45e8961)
patches/odinlink/             13 OdinLink-Five patches (driver fixes, multi-cable demux, Linux 7.4 API, RCCL plugin)
patches/linux/                Linux thunderbolt core source-XDomain protocol patch
odinlink-multilink/           Kernel module build/install scripts and RUNBOOK
odl_ar2/, odl_ar3/            1-hop OdinLink all-reduce libraries for TP=2 and TP=3
scripts/                      Native build, smoke tests, model sync, and Ergo 6-bit quantizer scripts
perf/, perf/tp3/              Benchmarks, profilers, and correctness checks
docs/                         PERFORMANCE.md, DEVELOPMENT.md, tp3-runtime.md, tp3-review-2026-11-02.md
```

---

## Sources & Licenses

- **ExLlamaV3:** `anoane/exllamav3-anemone` branch `dsv41f` @ `d45e8961` (MIT)
- **OdinLink-Five:** `Geramy/OdinLink-Five` @ `4534f58` (userspace MIT, kernel driver GPL-2.0)
- **Linux `drivers/thunderbolt` patch:** GPL-2.0
- **HTTP server layer:** vendored from [Kyojin](https://github.com/Yamz-Labs/kyojin) 1.8.2 (`e2f37564`, MIT)

This repository is MIT licensed. Model weights are not redistributed. See [NOTICE](NOTICE) and [LICENSE](LICENSE).
