"""Quantize Amazon-FMR/Ergo-dspark (6.03 GiB BF16) to 6-bit EXL3 (mul1) on local GV100(s).

Quantizes fc.weight + all 5 Qwen3 decoder layers (q/k/v/o + gate/up/down = 36 matrices) to 6-bit EXL3
using identity Hessian (uncalibrated_quantize, matching ExLlamaV3's DFlash converter; ~0.0002 rel RMS
at 6-bit), while keeping all norms, markov_w1/w2, and confidence_head byte-exact.

Output size: ~2.47 GiB total (~0.83 GiB/box when TP-split across 3 Strix Halo boxes).
"""
from __future__ import annotations

import argparse
import gc
import json
import pathlib
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, r"C:\ergo_quant_cache\exl3_sm70")

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3


def quantize_one(
    key: str,
    w_out_in: torch.Tensor,
    bits: int,
    device: torch.device,
    seed: int,
) -> tuple[str, float, dict[str, torch.Tensor]]:
    # w_out_in is [out, in] BF16 -> EXL3 expects [in, out] FP32
    w_in_out = w_out_in.T.contiguous().to(device=device, dtype=torch.float32)
    in_dim = w_in_out.shape[0]
    H_eye = torch.eye(in_dim, dtype=torch.float32, device=device)
    H_data = {
        "H": H_eye,
        "count": 1,
        "finalized": False,
        "L": None,
        "first_key": key,
        "device": device,
        "num_total": in_dim,
        "inf_nan": torch.zeros(2, dtype=torch.long, device=device),
    }
    qargs = {
        "K": bits,
        "mul1": True,
        "mcg": False,
        "seed": seed,
        "sigma_reg": 0.025,
        "apply_out_scales": None,
        "no_refit": in_dim >= 32768,
        "devices": [device],
    }
    wq, perr, tensors = quantize_exl3(w_in_out, H_data, qargs, return_weight_q=(in_dim < 32768), verbose=False)
    rel_rms = float((wq.float() - w_in_out).pow(2).mean().sqrt() / (w_in_out.pow(2).mean().sqrt() + 1e-12)) if wq is not None else float(perr) ** 0.5
    out = {f"{key}.{k}": v.cpu().contiguous() for k, v in tensors.items()}
    del w_in_out, H_eye, H_data, wq, tensors
    torch.cuda.empty_cache()
    return key, rel_rms, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=r"D:\Projects\exllamav3rocm\models\Ergo-dspark")
    ap.add_argument("--dst", default=r"D:\Projects\exllamav3rocm\models\Ergo-dspark-k6")
    ap.add_argument("--bits", type=int, default=6)
    ap.add_argument("--num-gpus", type=int, default=2)
    args = ap.parse_args()

    src = pathlib.Path(args.src)
    dst = pathlib.Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)

    n_gpu = min(args.num_gpus, torch.cuda.device_count())
    devices = [torch.device(f"cuda:{i}") for i in range(n_gpu)]
    print(f"Quantizing {src} -> {dst} at {args.bits}-bit EXL3 (mul1) using {devices}", flush=True)

    quant_suffixes = (
        "fc.weight",
        ".q_proj.weight",
        ".k_proj.weight",
        ".v_proj.weight",
        ".o_proj.weight",
        ".gate_proj.weight",
        ".up_proj.weight",
        ".down_proj.weight",
    )

    out_tensors: dict[str, torch.Tensor] = {}
    to_quant: list[tuple[str, torch.Tensor]] = []

    with safe_open(str(src / "model.safetensors"), framework="pt", device="cpu") as f:
        for k in sorted(f.keys()):
            t = f.get_tensor(k)
            if k.endswith(quant_suffixes):
                base = k[:-7]  # strip .weight
                to_quant.append((base, t))
            else:
                out_tensors[k] = t.contiguous()

    print(f"Found {len(to_quant)} matrices to quantize, {len(out_tensors)} tensors kept byte-exact", flush=True)
    t0 = time.time()

    # Quantize fc.weight first (40960x8192 needs ~10 GiB VRAM), then layers 0..4 in parallel across GPUs
    for idx, (base, w) in enumerate(to_quant):
        if base == "fc":
            ts = time.time()
            _, rrms, qt = quantize_one(base, w, args.bits, devices[0], seed=4200 + idx)
            out_tensors.update(qt)
            print(f"  [{idx+1:2d}/{len(to_quant)}] {base:40s} {tuple(w.shape)} | rel_RMS={rrms:.5f} ({time.time()-ts:.1f}s)", flush=True)
            break

    rest = [(i, base, w) for i, (base, w) in enumerate(to_quant) if base != "fc"]

    def worker(gpu_idx: int, jobs: list[tuple[int, str, torch.Tensor]]):
        dev = devices[gpu_idx]
        results = []
        for idx, base, w in jobs:
            ts = time.time()
            _, rrms, qt = quantize_one(base, w, args.bits, dev, seed=4200 + idx)
            print(f"  [gpu{gpu_idx}] {base:40s} {tuple(w.shape)} | rel_RMS={rrms:.5f} ({time.time()-ts:.1f}s)", flush=True)
            results.append(qt)
        return results

    shards = [rest[g::n_gpu] for g in range(n_gpu)]
    with ThreadPoolExecutor(max_workers=n_gpu) as ex:
        futs = [ex.submit(worker, g, shards[g]) for g in range(n_gpu)]
        for fut in futs:
            for qt in fut.result():
                out_tensors.update(qt)

    gc.collect()
    torch.cuda.empty_cache()

    out_sf = dst / "model.safetensors"
    save_file(out_tensors, str(out_sf))
    sz_gib = out_sf.stat().st_size / 2**30

    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    cfg["quantization_config"] = {
        "quant_method": "exl3",
        "version": "1.2.0",
        "codebook": "mul1",
        "bits": args.bits,
        "uncalibrated": True,
    }
    (dst / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    for extra in ("LICENSE.md", "README.md"):
        if (src / extra).exists():
            shutil.copy2(src / extra, dst / extra)

    print(f"DONE in {time.time()-t0:.1f}s! Wrote {out_sf} ({sz_gib:.3f} GiB, {len(out_tensors)} tensors)", flush=True)


if __name__ == "__main__":
    main()
