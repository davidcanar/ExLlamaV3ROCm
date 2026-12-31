# ExLlamaV3ROCm

Run **DeepSeek-V4.1-Flash-1214** (native `MXFP4 + FP8`, TP=3), **DeepSeek-V4.1-Flash-1017** (EXL3, TP=2/3), and **Ergo-1.1T** (TP=3) across **2 or 3 AMD Strix Halo (`gfx1151`, 128 GB)** nodes over Thunderbolt / USB4 using OdinLink 1-hop mesh collectives (`odl_ar2` / `odl_ar3`), an OpenAI-compatible server, **DSpark speculative decoding**, **multi-session KV prefix caching + NVMe spill**, and **vision input** (DS4.1).

Includes a one-shot installer (`setup.sh`), 38 `git am` ExLlamaV3 ROCm/TP patches (`0001`–`0038`), and Linux `7.2–7.4` OdinLink Thunderbolt drivers.

---

## Supported Stacks

| Stack | Checkpoint | Hardware | Context | Concurrency | Launcher (Box1) | `model` ID |
| --- | --- | --- | --- | --- | --- | --- |
| **DS4.1-1214 (TP=3)** *(recommended)* | Native HF [`DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) or [`1214-DERISKED-FP8`](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8) (`475 GiB`: `MXFP4` MoE + `[32,32]` UE8M0 `FP8` + `189 GiB` NVMe Engram) | 3 × 128 GB, 3-cable triangle | **1M** | 8 streams (`<=6` plain / `<=4` DSpark batched) | `./tools/ds41/ds41_1214_start.sh` | `deepseek-v4.1-flash` |
| **DS4.1-1017 (TP=3)** | EXL3 `3.84` / `3.5 bpw` + Engram (`445–456 GiB`) | 3 × 128 GB, 3-cable triangle | **1M** | 8 streams (`<=6` / `<=4` batched) | `./tools/ds41/tp3_start.sh` | `deepseek-v4.1-flash` |
| **DS4.1-1017 (TP=2)** | EXL3 `2.9 bpw` + Engram (`385 GiB`) | 2 × 128 GB, 1 USB4 cable | **512K** | 1 stream | `./exl3ds4.sh` | `deepseek-v4.1-flash` |
| **Ergo-1.1T (TP=3)** | `ergo-k6` (`2/3`-bit MoE + 6-bit dense, `k2v2` KV) + `ergo-dspark-k6` (`342 GiB`) | 3 × 128 GB, 3-cable triangle | **1M** | 1 stream (8 cached sessions) | `./tools/ds41/ergo_start.sh` | `ergo-1.1t` |

---

## Measured Performance

End-to-end over HTTP (`:1234`) on 3 × Strix Halo (`gfx1151`, Fedora 44, Linux `7.4.0-59.fc46`) with OdinLink Thunderbolt collectives and desktop DPM `high` on Box1/Box2 (`auto` on portable Box3):

### DeepSeek-V4.1-Flash-1214 — TP=3 (`patches/exllamav3/0001..0038`)

| Workload | Throughput | Latency | Notes |
| --- | ---: | ---: | --- |
| **Plain decode** (`speculative: false`, `T=0`, 192 tok) | **28.5 tok/s** | **35.1 ms/tok** | Up from `25.4 tok/s` (`+12.0%`), bit-exact deterministic |
| **DSpark prose** (`T=0`, 192 tok) | **38.1 tok/s** | ~63 ms/rd | Up from `35.0 tok/s` |
| **DSpark sustained coding** (`T=0`, 512 tok) | **48.3–59.9 tok/s** | **76.9 ms/rd** | Up to `4.60 tok/rd`, bit-exact 512-tok determinism |
| **DSpark 15.8K context coding** (`T=0`, top-k) | **48.8 tok/s** | — | Plain: `24.1 tok/s`; HIP `fewq` + HIP split-K decode |
| **Batched concurrent** (`x2` / `x4` plain, `x2` DSpark) | **39.1 / 59.8 / 46.3 tok/s** | — | Aggregate across concurrent sessions (`proto 6`) |
| **Cold prefill** (`10.3K / 25.9K / 36.5K`, `replay=144`) | **1,477 / 1,508 / 1,566 tok/s** | 7.0 / 17.2 / 23.3 s | **3.14×** over `498 tok/s` baseline (`KL=0.0` run-to-run, `KL=0.0049` vs exact) |
| **Cold prefill** (`17.0K / 21.3K`, exact `replay=0`) | **733 / 778 tok/s** | 23.2 / 27.4 s | Exact 40-layer (`+48–56%` over baseline) |
| **Prefix cache hit** (`10.5K`) / **Vision OCR** (`336` tok) | — | **0.65 s** / **2.09 s** | `11.9×` faster TTFT; exact OCR |

- **Boot & headroom:** `2.1 s` warm-up (zero Triton decode AOT compiles), `12.2 / 13.9 / 15.2 GiB` `MemAvailable` and `51 / 49 / 57°C` edge temps across Box1 / Box2 / Box3.

### Other Validated Stacks

| Stack | Plain TG | DSpark TG (Code / Prose) | Cold Prefill | Prefix Hit TTFT |
| --- | ---: | ---: | ---: | ---: |
| **DS4.1-1017 TP=3** (`3.84 bpw` + `dspark-k6`) | 31.0 tok/s | 59.6–61.0 / 39.1–42.2 tok/s (`55.6` @ 11.5K) | 497–511 tok/s | 0.80 s (10K spill) |
| **DS4.1-1017 TP=2** (`2.9 bpw`, 512K) | 24.3–25.4 tok/s | 34.8–36.4 tok/s (up to 62.8K) | ~300 tok/s | 0.47 s (19.8K) |
| **Ergo-1.1T TP=3** (`ergo-k6` + `ergo-dspark-k6`) | 12.0–12.9 tok/s | 25.0–27.2 / 17.6–18.1 tok/s (`23.4` @ 64K) | 119–135 tok/s | 1.15 s (66.5K) |

---

## Setup

**Requirements:** 2 or 3 × 128 GB Strix Halo machines on Fedora 44 (Linux `7.2–7.4`), identical username and install path (`~/exl3ds4`), passwordless SSH from Box1 (`10.0.2.1`) to Box2 (`10.0.2.2`) and Box3 (`10.0.2.3`), and USB4/Thunderbolt cables wired in a line (TP=2) or triangle (TP=3).

### 1. Clone and build (every box)

```bash
git clone https://github.com/davidcanar/ExLlamaV3ROCm.git ~/exl3ds4
cd ~/exl3ds4
./setup.sh --no-model   # installs venv, ROCm 10.1 wheels, ExLlamaV3 (0001..0038), OdinLink, odl_ar2/3, hip ext
```

### 2. Unified memory & OdinLink kernel driver (root, once per box)

Add to GRUB kernel cmdline (`124 GiB` GTT):
```text
amd_iommu=off amdgpu.gttsize=126976 ttm.pages_limit=32505856
```

Build/install patched `thunderbolt` + `odl_tb5` and reboot:
```bash
cd ~/exl3ds4
odinlink-multilink/build.sh && sudo odinlink-multilink/install.sh
printf 'omit_drivers+=" thunderbolt "\n' | sudo tee /etc/dracut.conf.d/60-odl-multilink.conf
sudo dracut --force --regenerate-all && sudo reboot
```

Verify after reboot (see [odinlink-multilink/docs/RUNBOOK.md](odinlink-multilink/docs/RUNBOOK.md) for IP setup):
```bash
/usr/local/bin/odl-state
source ~/exl3ds4/env.sh && python ~/exl3ds4/scripts/smoke_torch.py --require-ext
```

### 3. Download checkpoint (mirror to the same path on every box)

```bash
# Recommended: DS4.1-1214 native MXFP4 + FP8 (475 GiB, Engram shards 47-48 included)
~/exl3ds4/.venv/bin/hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --local-dir ~/exl3ds4/model-1214-fp8
# (or Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8)
```

For DS4.1-1017 EXL3 (`2.9`/`3.84 bpw`) or Ergo-1.1T (`scripts/requant_ergo_dense_k6.py`, `scripts/quant_ergo_dspark_k6.py`), see [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

---

## Running & API

Manage the cluster from **Box1** (run one stack at a time):

```bash
# DS4.1-1214 TP=3 (native MXFP4 + FP8)
~/exl3ds4/tools/ds41/ds41_1214_start.sh start|status|logs|restart|stop|probe

# DS4.1-1017 TP=3 (EXL3) / TP=2 / Ergo-1.1T TP=3
~/exl3ds4/tools/ds41/tp3_start.sh start|stop
~/exl3ds4/exl3ds4.sh start|stop
~/exl3ds4/tools/ds41/ergo_start.sh start|stop
```

OpenAI-compatible HTTP API on `http://<box1>:1234` (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/metrics`, `/tp/status`):

```bash
curl http://localhost:1234/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "deepseek-v4.1-flash",
  "messages": [{"role": "user", "content": "Write a Python binary search."}],
  "max_tokens": 512
}'
```

**Useful per-request fields:** `"speculative": false`, `"spec_k": 1..5`, `"cache_prompt": false`, `"session": 1..12`, `"decoder_replay": 0|144`, `"prefill_overlap": bool`, `"chat_template_kwargs": {"thinking": false}` (DS4.1) / `{"enable_thinking": false}` (Ergo). Vision accepts standard OpenAI `image_url` data URIs.

*(Optional desktop tuning)* On desktop-cooled boxes (Box1/Box2; leave portable nodes like Box3 on `auto`), setting `echo high | sudo tee /sys/class/drm/card*/device/power_dpm_force_performance_level` locks `fclk=2000 MHz` / `sclk=2360 MHz` at `49–51°C`.

---

## Key Runtime Knobs

| Variable | Default (`1214` TP=3) | Purpose |
| --- | --- | --- |
| `EXL3_TP_BUDGETS` | `111.5,112.5,109.0` | Per-rank weight budget (GiB) |
| `EXL3_TP_SPAN` | `4096` | Prefill chunk rows (multi-chunk `odl_ar3` + next-chunk Engram prefetch) |
| `EXL3_DSV4_DECODER_REPLAY` | `144` (`0` = exact 40L) | Bounded decoder replay for DS4.1 layers `20..39` (`0035`) |
| `EXL3_TP_PREFILL_OVERLAP` | `1` | 2-half block pipeline overlapping async `odl_ar3` collectives (`0035`) |
| `EXL3_ROCM_DSA_WMMA` | `1` | Native RDNA 3.5 HIP WMMA DSA prefill & decode attention/indexer (`0036`, `0038`) |
| `EXL3_ROCM_MXFP4_FUSED_BC` | `1` | Fused 2-launch MXFP4+FP8 MoE decode + C++ AOT `BC_MXFP4MoE` (`0037`) |
| `EXL3_DSV4_POW2_GROUPS` | `0` *(auto)* | Balanced `3/3/2` (`24/24/16`) head split (`1` restores `4/2/2`, `0038`) |
| `EXL3_ROW_CACHE_MB` / `FADV_RANDOM` | `256` / `1` | Bounded host Engram raw-row cache (MiB) + `POSIX_FADV_RANDOM` (`0036`) |
| `EXL3_TP_IRQ_AFFINITY` | `1` | Exclude USB4/Thunderbolt DMA IRQ CPUs from worker threads |
| `EXL3_TP_DSPARK` / `BATCH_DECODE` | `1` / `1` | TP-split DSpark drafter & concurrent batched decode (`proto 6`) |
| `EXL3_GRAPHS` | `0` | Keep `0` on ROCm (avoids HIP graph kernarg pool growth) |

Full knob & host-override reference: [tools/ds41/README.md](tools/ds41/README.md#knobs-and-defaults).

---

## Engineering Highlights (`patches/exllamav3/0001..0038`)

- **Decode TG Stack (`0037`–`0038`):** Fused 2-launch MXFP4+FP8 MoE decode (`7 -> 2` launches/layer, zero scratch traffic, bit-exact) + GIL-free C++ `BC_MXFP4MoE`; native RDNA 3.5 HIP split-K decode attention (**`6.2–9.8×`** faster than Triton at `H=24`) and WMMA `fewq` indexer (**`4.5–5.8×`** faster) inside `BC_DSV4Attention` (`2.1 s` warm-up); balanced `3/3/2` (`24/24/16`) head split keeping Box3 at `16` heads; and vision `decoder_keep_from` `input_ids`/`_vl_rows` fix.
- **Prefill Stack (`0033`–`0036`, `odl_ar3`, Linux `7.4`):** Deterministic 2-tier RDNA 3.5 WMMA MXFP4 MoE prefill (**`2.71×`**, `KL=0.0`); native HIP WMMA DSA prefill attention (**`2.6–4.1×`**) & indexer (**`2.5×`**); bounded decoder replay (`144`) + 2-half async `odl_ar3` overlap; `256 MiB` host Engram row cache; and Linux `7.4` `thunderbolt`/`odl_tb5` compatibility + USB4 IRQ affinity.
- **Multi-Node Transport & Native Formats (`0001`–`0032`):** 1-hop OdinLink mesh collectives (`odl_ar2`/`odl_ar3` ~28 µs vs ~140 µs RCCL), native `MXFP4 + [32,32] FP8` RDNA 3.5 kernels (`0031`), TP-split DSpark + batched multi-session serving (`0018`, `0032`), NVMe KV spill, and Ergo-1.1T `k2v2` support (`0021`–`0029`).

Full patch list: [patches/exllamav3/README.md](patches/exllamav3/README.md). Deep dives: [docs/PERFORMANCE.md](docs/PERFORMANCE.md), [docs/tp3-runtime.md](docs/tp3-runtime.md), [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

---

## Notes & Licenses

- **Security:** HTTP binds `0.0.0.0:1234` without auth — keep on a trusted LAN or behind a reverse proxy.
- **Fault recovery:** A watchdog on Box1 restarts all ranks cleanly if any worker exits; always stop TP=3 via the stack's `stop` command.
- **Licenses:** MIT (this repo, ExLlamaV3 `anoane/exllamav3-anemone` @ `d45e8961`, OdinLink userspace, Kyojin `1.8.2`); GPL-2.0 (`odl_tb5` kernel driver & Linux `thunderbolt` patch). Model weights are not redistributed. See [NOTICE](NOTICE) and [LICENSE](LICENSE).
