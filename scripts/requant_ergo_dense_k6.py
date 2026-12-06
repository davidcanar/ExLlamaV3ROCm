#!/usr/bin/env python3
r"""
Calibrated EXL3 6-bit (mul1) re-quantization of Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks
dense weights (64 attention layers, 63 shared experts, Layer 0 dense FFN) + output head (lm_head).

- Keeps Mia-AiLab's 315.75 GiB routed experts (up=2 / down=3, mcg) 100% untouched.
- Keeps tok_embeddings.weight (8.00 GiB F32) in its own shard for NVMe pread streaming.
- Splits fused attention wqkv [10240, 8192] into separate q_proj [8192, 8192], k_proj [1024, 8192],
  v_proj [1024, 8192] EXL3 6-bit tensors (better per-matrix scaling + zero custom fused-QKV EXL3
  slicing needed in Attention / SlidingAttention TP split).
- Properly accounts for Ergo's checkpoint orientation:
    * wqkv, wo, L0 up/down, output.weight: PyTorch (out, in) -> transpose to (in, out) for EXL3
    * shared_up_proj, shared_down_proj, gate_kernel: stored ALREADY (in, out)!
- Runs a Layer 0 + Layer 1 parity check against transformers.models.ergo.ErgoDecoderLayer first.
- Carries 128 calibration rows (262,144 tokens) + 16 held-out eval rows (32,768 tokens) in parallel
  through both BF16-dense (ref) and 6-bit-dense (quant) streams to report exact end-to-end KL,
  Top-1 agreement, and PPL drift vs Mia-AiLab BF16 dense.
- Checkpoints every completed layer to C:\ergo_quant_cache\ergo_k6_work\ for instant resume.
r"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pathlib
import random
import sys
import time
from typing import Any

# Put all HuggingFace / temp caches on C:\ergo_quant_cache
os.environ.setdefault("HF_HOME", r"C:\ergo_quant_cache\hf_home")
os.environ.setdefault("HF_DATASETS_CACHE", r"C:\ergo_quant_cache\hf_datasets")
os.environ.setdefault("TMPDIR", r"C:\ergo_quant_cache\tmp")
os.environ.setdefault("TEMP", r"C:\ergo_quant_cache\tmp")

sys.path.insert(0, r"C:\ergo_quant_cache\exl3_sm70")

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig, AutoTokenizer
from transformers.models.ergo.modeling_ergo import (
    ErgoDecoderLayer,
    ErgoRotaryEmbedding,
    apply_rotary_pos_emb,
)

import exllamav3_sm70_ext as ext
from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3


MODEL_DIR = pathlib.Path(r"D:\Projects\exllamav3rocm\models\Ergo-1.1T-EXL3-4x-DGX-Sparks")
WORK_DIR = pathlib.Path(r"C:\ergo_quant_cache\ergo_k6_work")
CAL_CACHE = pathlib.Path(r"C:\ergo_quant_cache\cal_ergo_144x2048.pt")


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Calibration + held-out dataset builder (Ergo chat + tools + code + prose)
# ---------------------------------------------------------------------------

SYNTH_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a slice of lines from a workspace file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Execute a shell command and return stdout/stderr and exit code.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact target snippet in a source file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "target": {"type": "string"},
                    "replacement": {"type": "string"},
                },
                "required": ["path", "target", "replacement"],
            },
        },
    },
]


def _render_ergo_chat(tok, messages: list[dict], tools: list[dict] | None = None) -> str:
    return tok.apply_chat_template(
        messages,
        tools=tools,
        tokenize=False,
        add_generation_prompt=False,
    )


def _synthetic_agent_dialogues(tok, count: int) -> list[str]:
    r"""Generate realistic Ergo SWE/tool-call formatted dialogues using local codebase files.r"""
    code_files = sorted(pathlib.Path(r"C:\ergo_quant_cache\exl3_sm70").rglob("*.py")) + \
                 sorted(pathlib.Path(r"C:\ergo_quant_cache\exl3_sm70").rglob("*.cu")) + \
                 sorted(pathlib.Path(r"C:\ergo_quant_cache\exl3_sm70").rglob("*.cuh"))
    rng = random.Random(1337)
    rng.shuffle(code_files)
    texts = []
    for i in range(count):
        fp = code_files[i % len(code_files)]
        raw = fp.read_text(errors="ignore")
        lines = raw.splitlines()
        start = rng.randint(0, max(0, len(lines) - 80))
        snippet = "\n".join(lines[start : start + 70])
        msgs = [
            {
                "role": "system",
                "content": "You are Ergo, a helpful software engineering agent.",
            },
            {
                "role": "user",
                "content": f"Inspect `{fp.name}` around line {start + 1} and check for potential edge-case bugs or precision issues.",
            },
            {
                "role": "assistant",
                "content": f"I will inspect `{fp.name}` first.",
                "tool_calls": [
                    {
                        "id": f"call_{i}_1",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": json.dumps(
                                {"path": str(fp.name), "start_line": start + 1, "end_line": start + 70}
                            ),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": f"call_{i}_1",
                "name": "read_file",
                "content": snippet,
            },
            {
                "role": "assistant",
                "content": (
                    f"Looking at `{fp.name}` lines {start + 1}..{start + min(70, len(lines) - start)}:\n"
                    f"1. Verify input dimensions and device guards before launching GPU work.\n"
                    f"2. Ensure FP32 accumulation is preserved where numerical dynamic range matters.\n"
                    f"3. Let's run the unit test suite to confirm current behavior."
                ),
                "tool_calls": [
                    {
                        "id": f"call_{i}_2",
                        "type": "function",
                        "function": {
                            "name": "run_shell",
                            "arguments": json.dumps({"command": f"pytest -q tests/test_{fp.stem}.py"}),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": f"call_{i}_2",
                "name": "run_shell",
                "content": "12 passed in 1.42s",
            },
            {
                "role": "assistant",
                "content": "All 12 tests pass cleanly. No regressions found in this module.",
            },
        ]
        try:
            texts.append(_render_ergo_chat(tok, msgs, tools=SYNTH_TOOLS))
        except Exception:
            # Fallback if template expects slightly different tool_call schema
            plain = (
                f"System<ctrl0>You are Ergo, a model built by Amazon.<ctrl100>\n"
                f"User<ctrl0>Inspect {fp.name} lines {start+1}-{start+70} for bugs.<ctrl100>\n"
                f"Assistant<ctrl0>Reading {fp.name}:\n```python\n{snippet}\n```\n"
                f"Verified tensor shapes, device placement, and numerical stability.<ctrl100>"
            )
            texts.append(plain)
    return texts


def build_or_load_calibration(
    mdir: pathlib.Path,
    cache_path: pathlib.Path,
    n_cal: int = 128,
    n_eval: int = 16,
    seq_len: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    if cache_path.exists():
        d = torch.load(cache_path, map_location="cpu", weights_only=False)
        if d["cal"].shape == (n_cal, seq_len) and d["eval"].shape == (n_eval, seq_len):
            log(f"Loaded cached calibration tokens from {cache_path}: cal={tuple(d['cal'].shape)}, eval={tuple(d['eval'].shape)}")
            return d["cal"], d["eval"], d["eval_kinds"]

    from datasets import load_dataset

    tok = AutoTokenizer.from_pretrained(str(mdir))
    tmpl_path = mdir / "chat_template.jinja"
    if tmpl_path.exists():
        tok.chat_template = tmpl_path.read_text(encoding="utf-8")
    bos = tok.bos_token_id if tok.bos_token_id is not None else 2
    eos = tok.eos_token_id if tok.eos_token_id is not None else 1

    def pack_texts(texts: list[str], n_rows: int) -> torch.Tensor:
        buf: list[int] = []
        rows: list[list[int]] = []
        for txt in texts:
            ids = tok.encode(txt, add_special_tokens=False)
            if not ids:
                continue
            buf.append(bos)
            buf.extend(ids)
            buf.append(eos)
            while len(buf) >= seq_len and len(rows) < n_rows:
                rows.append(buf[:seq_len])
                buf = buf[seq_len:]
            if len(rows) >= n_rows:
                break
        if len(rows) < n_rows:
            raise RuntimeError(f"Only packed {len(rows)}/{n_rows} rows of length {seq_len}")
        return torch.tensor(rows, dtype=torch.long)

    log("Building calibration & held-out dataset (prose, code, chat, Ergo tool-calls)...")

    # 1) Prose / technical (wikitext-103-raw-v1)
    log("  Fetching prose (wikitext-103-raw-v1)...")
    ds_wiki = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
    prose_texts = []
    acc = []
    for ex in ds_wiki:
        t = ex["text"].strip()
        if t:
            acc.append(t)
        if len(acc) >= 30:
            prose_texts.append("\n".join(acc))
            acc = []
        if len(prose_texts) >= 240:
            break
    prose_rows = pack_texts(prose_texts, 36)  # 32 cal + 4 eval

    # 2) Code (iamtarun/python_code_instructions_18k_alpaca + local C++/CUDA/Python)
    log("  Fetching code (iamtarun/python_code_instructions_18k_alpaca)...")
    code_texts = []
    try:
        ds_code = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True)
        for ex in ds_code:
            msgs = [
                {"role": "user", "content": (ex.get("instruction", "") + "\n" + ex.get("input", "")).strip()},
                {"role": "assistant", "content": ex.get("output", "").strip()},
            ]
            try:
                code_texts.append(_render_ergo_chat(tok, msgs))
            except Exception:
                code_texts.append(f"User<ctrl0>{msgs[0]['content']}<ctrl100>\nAssistant<ctrl0>{msgs[1]['content']}<ctrl100>")
            if len(code_texts) >= 800:
                break
    except Exception as e:
        log(f"  Warning: HF code dataset failed ({e}), falling back to local source files")
    # Also include raw C++/CUDA/Python code from exl3_sm70 & exllamav3rocm_clone
    for root_dir in [pathlib.Path(r"C:\ergo_quant_cache\exl3_sm70"), pathlib.Path(r"D:\Projects\exllamav3rocm_clone")]:
        if root_dir.exists():
            for fp in sorted(root_dir.rglob("*")):
                if fp.suffix in (".py", ".cu", ".cuh", ".cpp", ".h", ".sh", ".md") and fp.stat().st_size < 300_000:
                    code_texts.append(fp.read_text(errors="ignore"))
    code_rows = pack_texts(code_texts, 44)  # 40 cal + 4 eval

    # 3) Chat & reasoning (openai/gsm8k + HuggingFaceH4/ultrachat_200k)
    log("  Fetching chat/reasoning (gsm8k + ultrachat_200k)...")
    chat_texts = []
    try:
        ds_gsm = load_dataset("openai/gsm8k", "main", split="train", streaming=True)
        for ex in ds_gsm:
            msgs = [
                {"role": "user", "content": ex["question"].strip()},
                {"role": "assistant", "content": ex["answer"].strip()},
            ]
            try:
                chat_texts.append(_render_ergo_chat(tok, msgs))
            except Exception:
                chat_texts.append(f"User<ctrl0>{msgs[0]['content']}<ctrl100>\nAssistant<ctrl0>{msgs[1]['content']}<ctrl100>")
            if len(chat_texts) >= 300:
                break
    except Exception as e:
        log(f"  Warning: gsm8k failed: {e}")
    try:
        ds_uc = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
        for ex in ds_uc:
            msgs = ex.get("messages", [])
            if msgs:
                try:
                    chat_texts.append(_render_ergo_chat(tok, msgs))
                except Exception:
                    parts = [f"{m['role'].capitalize()}<ctrl0>{m['content']}<ctrl100>" for m in msgs]
                    chat_texts.append("\n".join(parts))
            if len(chat_texts) >= 650:
                break
    except Exception as e:
        log(f"  Warning: ultrachat failed: {e}")
    chat_rows = pack_texts(chat_texts, 40)  # 36 cal + 4 eval

    # 4) Tool-call agentic sessions (Ergo chat template + tool schemas)
    log("  Building Ergo tool-call sessions...")
    tool_texts = _synthetic_agent_dialogues(tok, 120)
    tool_rows = pack_texts(tool_texts, 24)  # 20 cal + 4 eval

    # Split cleanly into cal (128) and held-out eval (16 = 4 per domain)
    cal = torch.cat([prose_rows[:32], code_rows[:40], chat_rows[:36], tool_rows[:20]], dim=0)
    ev = torch.cat([prose_rows[32:36], code_rows[40:44], chat_rows[36:40], tool_rows[20:24]], dim=0)
    ev_kinds = ["prose"] * 4 + ["code"] * 4 + ["chat"] * 4 + ["tools"] * 4

    assert cal.shape == (n_cal, seq_len), cal.shape
    assert ev.shape == (n_eval, seq_len), ev.shape

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cal": cal, "eval": ev, "eval_kinds": ev_kinds}, cache_path)
    log(f"Saved calibration cache to {cache_path}: cal={tuple(cal.shape)}, eval={tuple(ev.shape)}")
    return cal, ev, ev_kinds


# ---------------------------------------------------------------------------
# Checkpoint reader for Mia-AiLab Ergo
# ---------------------------------------------------------------------------

class MiaCheckpoint:
    def __init__(self, mdir: pathlib.Path):
        self.mdir = mdir
        idx = json.loads((mdir / "model.safetensors.index.json").read_text())
        self.wm: dict[str, str] = idx["weight_map"]

    def keys_with_prefix(self, prefix: str) -> list[str]:
        return [k for k in self.wm if k.startswith(prefix)]

    def load_keys(self, keys: list[str], device: str = "cpu") -> dict[str, torch.Tensor]:
        by_file: dict[str, list[str]] = {}
        for k in keys:
            by_file.setdefault(self.wm[k], []).append(k)
        out: dict[str, torch.Tensor] = {}
        for fn, ks in by_file.items():
            with safe_open(str(self.mdir / fn), framework="pt", device=device) as f:
                for k in ks:
                    out[k] = f.get_tensor(k)
        return out

    def load_dense_layer(self, idx: int, device: str = "cpu") -> dict[str, torch.Tensor]:
        return self.load_keys(self.keys_with_prefix(f"layers.{idx}."), device=device)


# ---------------------------------------------------------------------------
# Exact Ergo layer primitives on GV100 (FP32 residual/norms, FP16 TensorCore GEMMs)
# ---------------------------------------------------------------------------

def ergo_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), weight.shape, weight.float(), eps)


def ergo_residual_gate(y_normed_f32: torch.Tensor, residual_f32: torch.Tensor, gate_w_f32: torch.Tensor) -> torch.Tensor:
    w = gate_w_f32.float()
    a = torch.sigmoid(w)
    b = torch.sqrt(1.0 + a) * torch.exp(-0.5 * F.softplus(w))
    return a * y_normed_f32.float() + b * residual_f32.float()


class ErgoAttnContext:
    def __init__(self, config, device: torch.device):
        self.config = config
        self.device = device
        self.rot = ErgoRotaryEmbedding(config).to(device)
        self.cache: dict[int, Any] = {}

    def get(self, seq_len: int):
        if seq_len not in self.cache:
            pos = torch.arange(seq_len, device=self.device).unsqueeze(0)
            dummy = torch.zeros(1, seq_len, 1, dtype=torch.float32, device=self.device)
            pe = {}
            for lt in self.rot.rope_type:
                cos, sin = self.rot(dummy, pos, lt)
                pe[lt] = (cos.float(), sin.float())
            # Build causal & sliding-window boolean masks (True = attend)
            q_pos = torch.arange(seq_len, device=self.device)[:, None]
            k_pos = torch.arange(seq_len, device=self.device)[None, :]
            causal = k_pos <= q_pos
            win = self.config.sliding_window
            sliding = causal & ((q_pos - k_pos) < win)
            self.cache[seq_len] = (pe, {"full_attention": causal, "sliding_attention": sliding})
        return self.cache[seq_len]


def run_attention_sublayer(
    x_in_f16: torch.Tensor,  # [B, T, H] fp16
    w_q: torch.Tensor,       # [H, H] fp16 (in, out)
    w_k: torch.Tensor,       # [H, KV] fp16 (in, out)
    w_v: torch.Tensor,       # [H, KV] fp16 (in, out)
    q_norm_w: torch.Tensor,  # [128] fp32
    k_norm_w: torch.Tensor,  # [128] fp32
    layer_type: str,
    attn_ctx: ErgoAttnContext,
    config,
) -> torch.Tensor:
    r"""Returns pre-o_proj attention output [B, T, H] fp16 (for H_wo capture + wo projection).r"""
    B, T, H = x_in_f16.shape
    nh = config.num_attention_heads
    nkv = config.num_key_value_heads
    hd = config.head_dim
    pe_map, mask_map = attn_ctx.get(T)

    q = (x_in_f16 @ w_q).view(B, T, nh, hd)
    k = (x_in_f16 @ w_k).view(B, T, nkv, hd)
    v = (x_in_f16 @ w_v).view(B, T, nkv, hd)

    q = ergo_rms_norm(q, q_norm_w, config.rms_norm_eps).to(torch.float16).transpose(1, 2)
    k = ergo_rms_norm(k, k_norm_w, config.rms_norm_eps).to(torch.float16).transpose(1, 2)
    v = v.transpose(1, 2)

    if layer_type in pe_map:
        cos, sin = pe_map[layer_type]
        q, k = apply_rotary_pos_emb(q.float(), k.float(), cos, sin)
        q, k = q.to(torch.float16), k.to(torch.float16)

    # GQA repeat
    n_rep = nh // nkv
    k_rep = k.repeat_interleave(n_rep, dim=1)
    v_rep = v.repeat_interleave(n_rep, dim=1)

    # PyTorch SDPA (uses fast math/mem-efficient attention on sm_70!)
    if layer_type == "full_attention":
        o = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True)
    else:
        mask = mask_map["sliding_attention"]
        o = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=mask)

    return o.transpose(1, 2).contiguous().view(B, T, H)


def run_mia_routed_experts_chunked(
    x_flat_f16: torch.Tensor,   # [N, 8192] fp16 on GPU
    topk_idx: torch.Tensor,     # [N, 8] long on GPU
    topk_w: torch.Tensor,       # [N, 8] fp32 on GPU
    expert_shard_path: pathlib.Path,
    layer_idx: int,
    expert_norm_scale: torch.Tensor,  # [256, 8192] fp32 on GPU
    eps: float,
    chunk_experts: int = 32,
) -> torch.Tensor:
    r"""
    Exact Ergo routed MoE forward using Mia-AiLab's mcg 2/3-bit experts reconstructed on GV100.
    Reconstructs `chunk_experts` at a time into reusable FP16 buffers (~4 GiB VRAM for 32 experts).
    r"""
    dev = x_flat_f16.device
    N, H = x_flat_f16.shape
    I = 4096
    acc = torch.zeros((N, H), dtype=torch.float32, device=dev)

    # Pre-group token assignments by expert once
    k = topk_idx.shape[1]
    flat_e = topk_idx.reshape(-1)
    flat_tok = torch.arange(N, device=dev).repeat_interleave(k)
    flat_w = topk_w.reshape(-1)
    order = torch.argsort(flat_e)
    sorted_e = flat_e[order]
    sorted_tok = flat_tok[order]
    sorted_w = flat_w[order]
    counts = torch.bincount(sorted_e, minlength=256).cpu().tolist()
    offsets = [0] * 257
    for e in range(256):
        offsets[e + 1] = offsets[e] + counts[e]

    up_buf = torch.empty((H, I), dtype=torch.float16, device=dev)
    dn_buf = torch.empty((I, H), dtype=torch.float16, device=dev)
    prefix = f"model.layers.{layer_idx}.mlp.experts"

    with safe_open(str(expert_shard_path), framework="pt", device=str(dev)) as f:
        for e in range(256):
            cnt = counts[e]
            if cnt == 0:
                continue
            lo, hi = offsets[e], offsets[e + 1]
            toks = sorted_tok[lo:hi]
            ws = sorted_w[lo:hi]

            # Reconstruct up_proj (K=2, mcg) and down_proj (K=3, mcg)
            p_u = f"{prefix}.{e}.up_proj"
            ext.reconstruct_had_slice(
                up_buf, f.get_tensor(f"{p_u}.trellis"), f.get_tensor(f"{p_u}.suh"), f.get_tensor(f"{p_u}.svh"),
                2.0, True, False, 0,
            )
            p_d = f"{prefix}.{e}.down_proj"
            ext.reconstruct_had_slice(
                dn_buf, f.get_tensor(f"{p_d}.trellis"), f.get_tensor(f"{p_d}.suh"), f.get_tensor(f"{p_d}.svh"),
                3.0, True, False, 0,
            )

            # Process in chunks of 16384 tokens so even ultra-hot experts stay <1.5 GiB scratch VRAM
            # Dynamic row scaling prevents FP16 overflow in relu(u)^2 (e.g. L5 expert 206 hits 173k > 65504!)
            for c0 in range(0, cnt, 16384):
                c1 = min(c0 + 16384, cnt)
                toks_c = toks[c0:c1]
                ws_c = ws[c0:c1]
                xe = x_flat_f16[toks_c]
                a32 = F.relu(xe @ up_buf).float().square()
                row_scale = (a32.amax(dim=-1, keepdim=True) / 4096.0).clamp(min=1.0)
                a16 = (a32 / row_scale).to(torch.float16)
                y = (a16 @ dn_buf).float() * row_scale
                y_norm = F.rms_norm(y, (H,), eps=eps) * expert_norm_scale[e]
                acc.index_add_(0, toks_c, y_norm.to(torch.float16).float() * ws_c.unsqueeze(1))

    return acc


def run_router(
    x_flat_f16: torch.Tensor,
    gate_kernel_in_out: torch.Tensor,  # [8192, 256] BF16/FP32
    router_bias: torch.Tensor,         # [256] FP32
    top_k: int,
    scale_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Exact ErgoTopkRouter: FP32 accumulation on matmul
    logits = x_flat_f16.float() @ gate_kernel_in_out.float()
    scores = torch.sigmoid(logits)
    topk_idx = (scores + router_bias.float()).topk(top_k, dim=-1, sorted=False).indices
    topk_w = scores.gather(1, topk_idx)
    topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20) * scale_factor
    return topk_idx, topk_w


# ---------------------------------------------------------------------------
# EXL3 6-bit (mul1) quantization helper
# ---------------------------------------------------------------------------

def make_H_data(H_mat: torch.Tensor, count: int, key: str, dev: torch.device) -> dict:
    return {
        "H": H_mat.to(device=dev, dtype=torch.float32),
        "count": int(count),
        "finalized": False,
        "L": None,
        "first_key": key,
        "device": dev,
        "num_total": int(count) * H_mat.shape[0],
        "inf_nan": torch.zeros(2, dtype=torch.long, device=dev),
    }


def quantize_matrix_k6(
    w_in_out_f32: torch.Tensor,
    H_data: dict,
    key: str,
    bits: int,
    devices: list[torch.device],
    seed: int,
    return_wq: bool = True,
) -> tuple[torch.Tensor | None, float, dict[str, torch.Tensor]]:
    qargs = {
        "K": bits,
        "mul1": True,
        "mcg": False,
        "seed": seed,
        "sigma_reg": 0.025,
        "apply_out_scales": None,
        "no_refit": w_in_out_f32.shape[0] >= 32768 or w_in_out_f32.numel() > 5e8,
        "devices": devices,
    }
    wq, perr, out_t = quantize_exl3(w_in_out_f32, H_data, qargs, return_weight_q=return_wq, verbose=False)
    # Move output packed tensors to CPU immediately to keep VRAM clean
    cpu_t = {f"{key}.{k}": v.detach().cpu().contiguous() for k, v in out_t.items()}
    return (wq.to(torch.float16) if wq is not None else None), float(perr), cpu_t


# ---------------------------------------------------------------------------
# Parity self-test against transformers.models.ergo.ErgoDecoderLayer
# ---------------------------------------------------------------------------

@torch.inference_mode()
def verify_layer_parity(ckpt: MiaCheckpoint, config, dev: torch.device) -> None:
    log("Running Layer 0 + Layer 1 reference parity check against transformers ErgoDecoderLayer...")
    attn_ctx = ErgoAttnContext(config, dev)
    torch.manual_seed(0)
    B, T, H = 2, 128, config.hidden_size
    h0 = torch.randn(B, T, H, dtype=torch.float32, device=dev) * 0.5

    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
    rot = ErgoRotaryEmbedding(config).to(dev)
    pos = torch.arange(T, device=dev).unsqueeze(0)
    dummy = torch.zeros(B, T, 1, dtype=torch.float32, device=dev)
    kw = dict(config=config, inputs_embeds=dummy, attention_mask=None, cache=None, position_ids=pos)
    masks = {
        "full_attention": create_causal_mask(**kw),
        "sliding_attention": create_sliding_window_causal_mask(**kw),
    }
    pe_ref = {lt: rot(dummy, pos, lt) for lt in rot.rope_type}

    for idx in (0, 1):
        p = f"layers.{idx}."
        sparse = config.mlp_layer_types[idx] != "dense"
        lt = config.layer_types[idx]
        Tn = ckpt.load_dense_layer(idx, device=str(dev))

        # Build transformers reference layer (all weights in FP32/FP16 on GPU)
        sd = {
            "input_layernorm.weight": Tn[p + "attention_norm.weight"].float(),
            "post_attention_layernorm.weight": Tn[p + "post_attention_norm.weight"].float(),
            "pre_feedforward_layernorm.weight": Tn[p + "ffn_norm.weight"].float(),
            "post_feedforward_layernorm.weight": Tn[p + "post_ffn_norm.weight"].float(),
            "attention_residual_gate.weight": Tn[p + "post_attention_residual.scale"].float(),
            "feedforward_residual_gate.weight": Tn[p + "post_ffn_residual.scale"].float(),
            "self_attn.qkv_proj.weight": Tn[p + "attention.wqkv.weight"].to(torch.float16),
            "self_attn.o_proj.weight": Tn[p + "attention.wo.weight"].to(torch.float16),
            "self_attn.q_norm.weight": Tn[p + "attention.q_norm.weight"].float(),
            "self_attn.k_norm.weight": Tn[p + "attention.k_norm.weight"].float(),
        }
        if not sparse:
            sd["mlp.up_proj.weight"] = Tn[p + "feed_forward.up.weight"].to(torch.float16)
            sd["mlp.down_proj.weight"] = Tn[p + "feed_forward.down.weight"].to(torch.float16)
        else:
            # Test attention + shared_experts parity (skip loading all 256 BF16 experts into ref)
            sd["mlp.gate.linear.weight"] = Tn[p + "feed_forward.gate_kernel"].T.contiguous().float()
            sd["mlp.gate.e_score_correction_bias"] = Tn[p + "feed_forward.router_bias"].float()
            sd["mlp.shared_experts.up_proj.weight"] = Tn[p + "feed_forward.shared_up_proj"].T.contiguous().to(torch.float16)
            sd["mlp.shared_experts.down_proj.weight"] = Tn[p + "feed_forward.shared_down_proj"].T.contiguous().to(torch.float16)
            sd["mlp.shared_experts.norm.weight"] = Tn[p + "feed_forward.shared_expert_output_norm.scale"].float()
            sd["mlp.experts.post_expert_norm.weight"] = Tn[p + "feed_forward.expert_output_norm.scale"].float()
            sd["mlp.experts.up_proj"] = torch.zeros(1, H, 4096, dtype=torch.float16, device=dev).expand(256, H, 4096)
            sd["mlp.experts.down_proj"] = torch.zeros(1, 4096, H, dtype=torch.float16, device=dev).expand(256, 4096, H)

        with torch.device("meta"):
            ref_layer = ErgoDecoderLayer(config, idx)
        ref_layer.load_state_dict(sd, strict=True, assign=True)
        ref_layer.eval()

        # Run transformers reference
        ref_out = ref_layer(
            h0,
            position_embeddings=pe_ref.get(lt),
            attention_mask=masks[lt],
            cache=None,
            position_ids=pos,
        )

        # Run our custom fast path
        wqkv_t = Tn[p + "attention.wqkv.weight"].T.contiguous().to(torch.float16)
        wq, wk, wv = wqkv_t.split([8192, 1024, 1024], dim=1)
        wo = Tn[p + "attention.wo.weight"].T.contiguous().to(torch.float16)

        x_att = ergo_rms_norm(h0, Tn[p + "attention_norm.weight"], config.rms_norm_eps).to(torch.float16)
        att_pre = run_attention_sublayer(
            x_att, wq, wk, wv,
            Tn[p + "attention.q_norm.weight"], Tn[p + "attention.k_norm.weight"],
            lt, attn_ctx, config,
        )
        att_out = att_pre @ wo
        h_mid = ergo_residual_gate(
            ergo_rms_norm(att_out.float(), Tn[p + "post_attention_norm.weight"], config.rms_norm_eps),
            h0,
            Tn[p + "post_attention_residual.scale"],
        )
        x_ffn = ergo_rms_norm(h_mid, Tn[p + "ffn_norm.weight"], config.rms_norm_eps).to(torch.float16)
        if not sparse:
            w_up = Tn[p + "feed_forward.up.weight"].T.contiguous().to(torch.float16)
            w_dn = Tn[p + "feed_forward.down.weight"].T.contiguous().to(torch.float16)
            ffn_out = (F.relu(x_ffn @ w_up).float().square().to(torch.float16) @ w_dn).float()
        else:
            # Shared expert ONLY (since ref has zeroed routed experts)
            w_su = Tn[p + "feed_forward.shared_up_proj"].contiguous().to(torch.float16)
            w_sd = Tn[p + "feed_forward.shared_down_proj"].contiguous().to(torch.float16)
            sh_a = F.relu(x_ffn @ w_su).float().square().to(torch.float16)
            sh_y = sh_a @ w_sd
            ffn_out = ergo_rms_norm(sh_y.float(), Tn[p + "feed_forward.shared_expert_output_norm.scale"], config.rms_norm_eps).to(torch.float16).float()
        our_out = ergo_residual_gate(
            ergo_rms_norm(ffn_out, Tn[p + "post_ffn_norm.weight"], config.rms_norm_eps),
            h_mid,
            Tn[p + "post_ffn_residual.scale"],
        )

        rel_err = (our_out - ref_out).pow(2).mean().sqrt().item() / ref_out.pow(2).mean().sqrt().item()
        max_err = (our_out - ref_out).abs().max().item()
        log(f"  Parity Layer {idx} ({'MoE+shared' if sparse else 'dense'}): rel_RMS={rel_err:.6e}, max_abs={max_err:.6e}")
        assert rel_err < 1e-3, f"Parity check failed on layer {idx}: rel_err={rel_err}"

        del ref_layer, sd, Tn, wqkv_t, wq, wk, wv, wo
        gc.collect()
        torch.cuda.empty_cache()

    log("Reference parity PASSED cleanly (both dense and transposed shared_experts verified)!")


# ---------------------------------------------------------------------------
# Full 64-layer + lm_head calibrated 6-bit dense quantization
# ---------------------------------------------------------------------------

@torch.inference_mode()
def run_quantization(args):
    mdir = pathlib.Path(args.model_dir)
    work_dir = pathlib.Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda:0")
    devices = [torch.device(f"cuda:{i}") for i in range(args.num_gpus)]
    log(f"Using devices for EXL3 quantize_tiles: {[str(d) for d in devices]} | dense_bits={args.dense_bits} | head_bits={args.head_bits}")

    config = AutoConfig.from_pretrained(str(mdir))
    config._attn_implementation = "sdpa"
    ckpt = MiaCheckpoint(mdir)

    if not args.skip_parity:
        verify_layer_parity(ckpt, config, dev)

    cal_ids, eval_ids, eval_kinds = build_or_load_calibration(
        mdir, CAL_CACHE, n_cal=args.cal_rows, n_eval=args.eval_rows, seq_len=args.seq_len
    )

    attn_ctx = ErgoAttnContext(config, dev)
    state_path = work_dir / "stream_state.pt"
    report_path = work_dir / "report.json"
    report: dict[str, Any] = json.loads(report_path.read_text()) if report_path.exists() else {"layers": {}}

    # Resume or initialize FP32 hidden-state streams in CPU RAM
    if state_path.exists():
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        start_layer = int(st["next_layer"])
        h_cal = st["h_cal"]
        h_eval_ref = st["h_eval_ref"]
        h_eval_q = st["h_eval_q"]
        log(f"Resuming from Layer {start_layer} (loaded saved streams from {state_path})")
    else:
        log("Loading tok_embeddings.weight (8 GiB F32) for initial hidden states...")
        emb = ckpt.load_keys(["tok_embeddings.weight"], device="cpu")["tok_embeddings.weight"]
        h_cal = emb[cal_ids].float().contiguous()       # [128, 2048, 8192] F32 = 8.0 GiB
        h_eval_ref = emb[eval_ids].float().contiguous() # [16, 2048, 8192] F32 = 1.0 GiB
        h_eval_q = h_eval_ref.clone()
        del emb
        gc.collect()
        start_layer = 0
        log(f"Initialized streams: h_cal={tuple(h_cal.shape)} ({h_cal.numel()*4/2**30:.2f} GiB)")

    B_MB = args.micro_batch  # 4 rows = 8192 tokens per GPU micro-batch
    H_DIM = config.hidden_size

    def apply_attn_half_batched(
        h_cpu: torch.Tensor,
        Tn: dict[str, torch.Tensor],
        p: str,
        lt: str,
        wq: torch.Tensor,
        wk: torch.Tensor,
        wv: torch.Tensor,
        wo: torch.Tensor,
        collect_H_in: torch.Tensor | None = None,
        collect_H_wo: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out_cpu = torch.empty_like(h_cpu)
        n_rows = h_cpu.shape[0]
        an_w = Tn[p + "attention_norm.weight"]
        qn_w = Tn[p + "attention.q_norm.weight"]
        kn_w = Tn[p + "attention.k_norm.weight"]
        pan_w = Tn[p + "post_attention_norm.weight"]
        par_s = Tn[p + "post_attention_residual.scale"]
        for b0 in range(0, n_rows, B_MB):
            hb = h_cpu[b0 : b0 + B_MB].to(dev, non_blocking=True)
            x = ergo_rms_norm(hb, an_w, config.rms_norm_eps).to(torch.float16)
            if collect_H_in is not None:
                xf = x.reshape(-1, H_DIM).float()
                collect_H_in.addmm_(xf.T, xf)
            att_pre = run_attention_sublayer(x, wq, wk, wv, qn_w, kn_w, lt, attn_ctx, config)
            if collect_H_wo is not None:
                af = att_pre.reshape(-1, H_DIM).float()
                collect_H_wo.addmm_(af.T, af)
            att_out = att_pre @ wo
            hb_mid = ergo_residual_gate(
                ergo_rms_norm(att_out.float(), pan_w, config.rms_norm_eps),
                hb,
                par_s,
            )
            out_cpu[b0 : b0 + B_MB].copy_(hb_mid.cpu())
        return out_cpu

    t_all = time.time()
    for idx in range(start_layer, config.num_hidden_layers):
        t_l = time.time()
        p = f"layers.{idx}."
        lt = config.layer_types[idx]
        sparse = config.mlp_layer_types[idx] != "dense"
        layer_out_path = work_dir / f"layer_{idx:03d}.safetensors"

        Tn = ckpt.load_dense_layer(idx, device=str(dev))
        out_tensors: dict[str, torch.Tensor] = {}
        layer_errs: dict[str, float] = {}

        # Preserve all non-quantized tensors for this layer byte-exact (CPU copy)
        quant_skip = {
            p + "attention.wqkv.weight",
            p + "attention.wo.weight",
            p + "feed_forward.up.weight",
            p + "feed_forward.down.weight",
            p + "feed_forward.shared_up_proj",
            p + "feed_forward.shared_down_proj",
        }
        for k, v in Tn.items():
            if k not in quant_skip:
                out_tensors[k] = v.detach().cpu().contiguous()

        # --- 1) Attention Q/K/V Hessian capture & 6-bit quantization ---
        n_tok_cal = h_cal.shape[0] * h_cal.shape[1]
        H_attn = torch.zeros((H_DIM, H_DIM), dtype=torch.float32, device=dev)
        an_w = Tn[p + "attention_norm.weight"]
        for b0 in range(0, h_cal.shape[0], B_MB):
            hb = h_cal[b0 : b0 + B_MB].to(dev, non_blocking=True)
            xf = ergo_rms_norm(hb, an_w, config.rms_norm_eps).to(torch.float16).reshape(-1, H_DIM).float()
            H_attn.addmm_(xf.T, xf)

        wqkv_bf = Tn[p + "attention.wqkv.weight"].T.contiguous()  # (8192, 10240)
        wq_bf, wk_bf, wv_bf = wqkv_bf.split([8192, 1024, 1024], dim=1)
        wo_bf = Tn[p + "attention.wo.weight"].T.contiguous()      # (8192, 8192)

        # Share finalized H_attn across q_proj, k_proj, v_proj
        H_attn_data = make_H_data(H_attn, n_tok_cal, p + "attention.q_proj", dev)
        wq_q, perr_q, t_q = quantize_matrix_k6(wq_bf.float(), H_attn_data, p + "attention.q_proj", args.dense_bits, devices, seed=1000 + idx * 10 + 1)
        wk_q, perr_k, t_k = quantize_matrix_k6(wk_bf.float(), H_attn_data, p + "attention.k_proj", args.dense_bits, devices, seed=1000 + idx * 10 + 2)
        wv_q, perr_v, t_v = quantize_matrix_k6(wv_bf.float(), H_attn_data, p + "attention.v_proj", args.dense_bits, devices, seed=1000 + idx * 10 + 3)
        out_tensors.update(t_q)
        out_tensors.update(t_k)
        out_tensors.update(t_v)
        layer_errs.update({"q_proj": perr_q, "k_proj": perr_k, "v_proj": perr_v})
        del H_attn_data, H_attn

        # --- 2) Attention wo Hessian capture (using quantized q/k/v!) & 6-bit quantization ---
        H_wo = torch.zeros((H_DIM, H_DIM), dtype=torch.float32, device=dev)
        qn_w = Tn[p + "attention.q_norm.weight"]
        kn_w = Tn[p + "attention.k_norm.weight"]
        for b0 in range(0, h_cal.shape[0], B_MB):
            hb = h_cal[b0 : b0 + B_MB].to(dev, non_blocking=True)
            x = ergo_rms_norm(hb, an_w, config.rms_norm_eps).to(torch.float16)
            att_pre = run_attention_sublayer(x, wq_q, wk_q, wv_q, qn_w, kn_w, lt, attn_ctx, config)
            af = att_pre.reshape(-1, H_DIM).float()
            H_wo.addmm_(af.T, af)

        H_wo_data = make_H_data(H_wo, n_tok_cal, p + "attention.wo", dev)
        wo_q, perr_o, t_o = quantize_matrix_k6(wo_bf.float(), H_wo_data, p + "attention.wo", args.dense_bits, devices, seed=1000 + idx * 10 + 4)
        out_tensors.update(t_o)
        layer_errs["wo"] = perr_o
        del H_wo_data, H_wo

        # Advance attention half for cal (quant), eval_q (quant), and eval_ref (BF16)
        h_cal_mid = apply_attn_half_batched(h_cal, Tn, p, lt, wq_q, wk_q, wv_q, wo_q)
        h_eval_q_mid = apply_attn_half_batched(h_eval_q, Tn, p, lt, wq_q, wk_q, wv_q, wo_q)
        h_eval_ref_mid = apply_attn_half_batched(
            h_eval_ref, Tn, p, lt,
            wq_bf.to(torch.float16), wk_bf.to(torch.float16), wv_bf.to(torch.float16), wo_bf.to(torch.float16),
        )
        del wq_q, wk_q, wv_q, wo_q, wq_bf, wk_bf, wv_bf, wo_bf, wqkv_bf
        torch.cuda.empty_cache()

        # --- 3) FFN half: Layer 0 dense OR Layers 1..63 MoE (quantize shared, keep Mia routed) ---
        fn_w = Tn[p + "ffn_norm.weight"]
        pfn_w = Tn[p + "post_ffn_norm.weight"]
        pfr_s = Tn[p + "post_ffn_residual.scale"]

        H_ffn_in = torch.zeros((H_DIM, H_DIM), dtype=torch.float32, device=dev)
        for b0 in range(0, h_cal_mid.shape[0], B_MB):
            hb = h_cal_mid[b0 : b0 + B_MB].to(dev, non_blocking=True)
            xf = ergo_rms_norm(hb, fn_w, config.rms_norm_eps).to(torch.float16).reshape(-1, H_DIM).float()
            H_ffn_in.addmm_(xf.T, xf)

        if not sparse:
            # Layer 0 dense FFN: up [8192, 32768], down [32768, 8192]
            w_up_bf = Tn[p + "feed_forward.up.weight"].T.contiguous()
            w_dn_bf = Tn[p + "feed_forward.down.weight"].T.contiguous()
            H_up_data = make_H_data(H_ffn_in, n_tok_cal, p + "feed_forward.up", dev)
            w_up_q, perr_up, t_up = quantize_matrix_k6(w_up_bf.float(), H_up_data, p + "feed_forward.up", args.dense_bits, devices, seed=1000 + idx * 10 + 5)
            out_tensors.update(t_up)
            layer_errs["ffn_up"] = perr_up
            del H_up_data, H_ffn_in
            torch.cuda.empty_cache()

            I0 = config.first_dense_intermediate_size  # 32768
            H_dn = torch.zeros((I0, I0), dtype=torch.float32, device=dev)
            for b0 in range(0, h_cal_mid.shape[0], B_MB):
                hb = h_cal_mid[b0 : b0 + B_MB].to(dev, non_blocking=True)
                xf = ergo_rms_norm(hb, fn_w, config.rms_norm_eps).to(torch.float16).reshape(-1, H_DIM)
                a = F.relu(xf @ w_up_q).float().square()
                H_dn.addmm_(a.T, a)
            H_dn_data = make_H_data(H_dn, n_tok_cal, p + "feed_forward.down", dev)
            w_up_q_cpu = w_up_q.cpu()
            w_up_bf_cpu = w_up_bf.cpu()
            del w_up_q, w_up_bf
            torch.cuda.empty_cache()
            w_dn_q, perr_dn, t_dn = quantize_matrix_k6(w_dn_bf.float(), H_dn_data, p + "feed_forward.down", args.dense_bits, devices, seed=1000 + idx * 10 + 6)
            out_tensors.update(t_dn)
            layer_errs["ffn_down"] = perr_dn
            del H_dn_data, H_dn
            torch.cuda.empty_cache()
            w_up_q = w_up_q_cpu.to(dev)
            w_up_bf = w_up_bf_cpu.to(dev)
            del w_up_q_cpu, w_up_bf_cpu

            def run_dense_ffn(h_mid_cpu, wu, wd):
                out_c = torch.empty_like(h_mid_cpu)
                for b0 in range(0, h_mid_cpu.shape[0], B_MB):
                    hb = h_mid_cpu[b0 : b0 + B_MB].to(dev, non_blocking=True)
                    x = ergo_rms_norm(hb, fn_w, config.rms_norm_eps).to(torch.float16)
                    a = F.relu(x @ wu).float().square().to(torch.float16)
                    y = (a @ wd).float()
                    out_c[b0 : b0 + B_MB].copy_(
                        ergo_residual_gate(ergo_rms_norm(y, pfn_w, config.rms_norm_eps), hb, pfr_s).cpu()
                    )
                return out_c

            h_cal = run_dense_ffn(h_cal_mid, w_up_q, w_dn_q)
            h_eval_q = run_dense_ffn(h_eval_q_mid, w_up_q, w_dn_q)
            h_eval_ref = run_dense_ffn(h_eval_ref_mid, w_up_bf.to(torch.float16), w_dn_bf.to(torch.float16))
            del w_up_q, w_dn_q, w_up_bf, w_dn_bf
        else:
            # MoE layer: shared_up_proj and shared_down_proj are ALREADY stored (in, out) in Mia!
            w_su_bf = Tn[p + "feed_forward.shared_up_proj"].contiguous()
            w_sd_bf = Tn[p + "feed_forward.shared_down_proj"].contiguous()

            H_su_data = make_H_data(H_ffn_in, n_tok_cal, p + "feed_forward.shared_up_proj", dev)
            w_su_q, perr_su, t_su = quantize_matrix_k6(w_su_bf.float(), H_su_data, p + "feed_forward.shared_up_proj", args.dense_bits, devices, seed=1000 + idx * 10 + 5)
            out_tensors.update(t_su)
            layer_errs["shared_up"] = perr_su
            del H_su_data, H_ffn_in

            H_sd = torch.zeros((H_DIM, H_DIM), dtype=torch.float32, device=dev)
            for b0 in range(0, h_cal_mid.shape[0], B_MB):
                hb = h_cal_mid[b0 : b0 + B_MB].to(dev, non_blocking=True)
                xf = ergo_rms_norm(hb, fn_w, config.rms_norm_eps).to(torch.float16).reshape(-1, H_DIM)
                a = F.relu(xf @ w_su_q).float().square()
                H_sd.addmm_(a.T, a)
            H_sd_data = make_H_data(H_sd, n_tok_cal, p + "feed_forward.shared_down_proj", dev)
            w_sd_q, perr_sd, t_sd = quantize_matrix_k6(w_sd_bf.float(), H_sd_data, p + "feed_forward.shared_down_proj", args.dense_bits, devices, seed=1000 + idx * 10 + 6)
            out_tensors.update(t_sd)
            layer_errs["shared_down"] = perr_sd
            del H_sd_data, H_sd

            # Advance all 3 streams through Mia's routed experts in ONE single pass over model-experts-LL.safetensors!
            # Concatenate [h_cal_mid (128), h_eval_q_mid (16), h_eval_ref_mid (16)] -> route & run routed experts once!
            # Wait: 160 * 2048 * 8192 * 2 B = 5.0 GiB FP16 -> fits easily in 30 GiB GV100 VRAM!
            # Process in 2 halves (80 rows = 2.5 GiB) if needed, or all 160 rows in ONE pass over the 5 GiB expert shard!
            n_c, n_e = h_cal_mid.shape[0], h_eval_q_mid.shape[0]
            all_mid = torch.cat([h_cal_mid, h_eval_q_mid, h_eval_ref_mid], dim=0)  # [160, 2048, 8192] CPU F32
            N_all = all_mid.shape[0] * all_mid.shape[1]

            gate_w = Tn[p + "feed_forward.gate_kernel"]
            r_bias = Tn[p + "feed_forward.router_bias"]
            exp_norm = Tn[p + "feed_forward.expert_output_norm.scale"]
            sh_norm = Tn[p + "feed_forward.shared_expert_output_norm.scale"]
            exp_shard = mdir / f"model-experts-{idx:02d}.safetensors"

            # Prepare x_all_f16 on GPU (160*2048*8192*2B = 5.0 GiB) + routing indices/weights
            x_all_f16 = torch.empty((N_all, H_DIM), dtype=torch.float16, device=dev)
            topk_all = torch.empty((N_all, config.num_experts_per_tok), dtype=torch.long, device=dev)
            topw_all = torch.empty((N_all, config.num_experts_per_tok), dtype=torch.float32, device=dev)
            T_len = all_mid.shape[1]
            for b0 in range(0, all_mid.shape[0], B_MB):
                b1 = min(b0 + B_MB, all_mid.shape[0])
                hb = all_mid[b0:b1].to(dev, non_blocking=True)
                xf = ergo_rms_norm(hb, fn_w, config.rms_norm_eps).to(torch.float16).reshape(-1, H_DIM)
                t_idx, t_w = run_router(xf, gate_w, r_bias, config.num_experts_per_tok, config.moe_routed_scaling_factor)
                r0, r1 = b0 * T_len, b1 * T_len
                x_all_f16[r0:r1].copy_(xf)
                topk_all[r0:r1].copy_(t_idx)
                topw_all[r0:r1].copy_(t_w)

            # Process routed experts in 2 halves (80 rows = 2.5 GiB input + 5.0 GiB FP32 acc) so
            # peak GPU memory stays under ~10 GiB even when other processes share GPU 0.
            routed_all = torch.empty((N_all, H_DIM), dtype=torch.float16, device="cpu")
            half_rows = (all_mid.shape[0] + 1) // 2
            for r_row0 in range(0, all_mid.shape[0], half_rows):
                r_row1 = min(r_row0 + half_rows, all_mid.shape[0])
                r0, r1 = r_row0 * T_len, r_row1 * T_len
                torch.cuda.empty_cache()
                routed_half = run_mia_routed_experts_chunked(
                    x_all_f16[r0:r1], topk_all[r0:r1], topw_all[r0:r1], exp_shard, idx, exp_norm, config.rms_norm_eps
                )
                routed_all[r0:r1].copy_(routed_half.to(torch.float16).cpu())
                del routed_half
                torch.cuda.empty_cache()
            del topk_all, topw_all

            # Combine with shared expert (quantized for cal & eval_q; BF16 for eval_ref) + residual gate
            w_su_bf16 = w_su_bf.to(torch.float16)
            w_sd_bf16 = w_sd_bf.to(torch.float16)
            all_next = torch.empty_like(all_mid)
            for b0 in range(0, all_mid.shape[0], B_MB):
                b1 = min(b0 + B_MB, all_mid.shape[0])
                is_ref = b0 >= (n_c + n_e)
                # Ensure micro-batch doesn't cross ref boundary (n_c=128, n_e=16 are multiples of B_MB=4)
                wsu = w_su_bf16 if is_ref else w_su_q
                wsd = w_sd_bf16 if is_ref else w_sd_q
                r0, r1 = b0 * T_len, b1 * T_len
                xf = x_all_f16[r0:r1]
                sh_a32 = F.relu(xf @ wsu).float().square()
                sh_scale = (sh_a32.amax(dim=-1, keepdim=True) / 4096.0).clamp(min=1.0)
                sh_a16 = (sh_a32 / sh_scale).to(torch.float16)
                sh_d32 = (sh_a16 @ wsd).float() * sh_scale
                sh_y = ergo_rms_norm(sh_d32, sh_norm, config.rms_norm_eps).to(torch.float16).float()
                ffn_y = (routed_all[r0:r1].to(dev, non_blocking=True).float() + sh_y).view(b1 - b0, T_len, H_DIM)
                hb = all_mid[b0:b1].to(dev, non_blocking=True)
                hb_next = ergo_residual_gate(ergo_rms_norm(ffn_y, pfn_w, config.rms_norm_eps), hb, pfr_s)
                all_next[b0:b1].copy_(hb_next.cpu())

            assert torch.isfinite(all_next).all(), f"Non-finite hidden state after Layer {idx}!"

            h_cal = all_next[:n_c].contiguous()
            h_eval_q = all_next[n_c : n_c + n_e].contiguous()
            h_eval_ref = all_next[n_c + n_e :].contiguous()
            del all_mid, all_next, x_all_f16, routed_all, w_su_q, w_sd_q, w_su_bf, w_sd_bf, w_su_bf16, w_sd_bf16

        # Save completed layer tensors atomically
        save_file(out_tensors, str(layer_out_path))

        # Measure eval hidden-state drift against Mia BF16-dense stream
        h_diff = (h_eval_q - h_eval_ref).pow(2).sum(-1).sqrt() / (h_eval_ref.pow(2).sum(-1).sqrt() + 1e-12)
        h_err_med = h_diff.median().item()
        h_err_mean = h_diff.mean().item()

        dt = time.time() - t_l
        elapsed = time.time() - t_all
        done_n = idx - start_layer + 1
        rem_n = config.num_hidden_layers - 1 - idx
        eta_min = (elapsed / done_n) * rem_n / 60.0

        report["layers"][str(idx)] = {
            "proxy_err": layer_errs,
            "eval_hidden_rel_med": h_err_med,
            "eval_hidden_rel_mean": h_err_mean,
            "seconds": round(dt, 1),
        }
        report_path.write_text(json.dumps(report, indent=2))

        err_str = " ".join(f"{k}={v:.5f}" for k, v in layer_errs.items())
        log(f"Layer {idx:02d}/63 done in {dt:5.1f}s (ETA {eta_min:4.1f}m) | {err_str} | eval_h_err med={h_err_med*100:.2f}%")

        del Tn, out_tensors, h_cal_mid, h_eval_q_mid, h_eval_ref_mid
        gc.collect()
        torch.cuda.empty_cache()

        # Checkpoint streams every 4 layers (and at the end) so resume is painless
        if (idx + 1) % 4 == 0 or idx == config.num_hidden_layers - 1:
            tmp_st = work_dir / "stream_state.pt.tmp"
            torch.save(
                {"next_layer": idx + 1, "h_cal": h_cal, "h_eval_ref": h_eval_ref, "h_eval_q": h_eval_q},
                tmp_st,
            )
            os.replace(tmp_st, state_path)

    # --- 4) Final norm + lm_head (output.weight) 6-bit quantization & end-to-end eval ---
    head_path = work_dir / "head_k6.safetensors"
    top = ckpt.load_keys(["norm.weight", "output.weight"], device=str(dev))
    norm_w = top["norm.weight"].float()
    w_head_bf = top["output.weight"]  # BF16 [262144, 8192] on GPU (4.0 GiB)

    if not head_path.exists():
        log("Capturing lm_head Hessian & quantizing output.weight [8192, 262144] to EXL3 6-bit mul1...")
        t_h = time.time()
        H_head = torch.zeros((H_DIM, H_DIM), dtype=torch.float32, device=dev)
        n_tok_cal = h_cal.shape[0] * h_cal.shape[1]
        for b0 in range(0, h_cal.shape[0], B_MB):
            hb = h_cal[b0 : b0 + B_MB].to(dev, non_blocking=True)
            xf = ergo_rms_norm(hb, norm_w, config.rms_norm_eps).to(torch.float16).reshape(-1, H_DIM).float()
            H_head.addmm_(xf.T, xf)

        H_head_data = make_H_data(H_head, n_tok_cal, "output", dev)
        # Convert BF16 [262144, 8192] -> FP32 [8192, 262144] on CPU first to avoid GPU OOM during transpose
        w_head_in_out = w_head_bf.cpu().T.contiguous().float()
        del w_head_bf
        torch.cuda.empty_cache()

        _, perr_head, t_head = quantize_matrix_k6(w_head_in_out, H_head_data, "output", args.head_bits, devices, seed=9999, return_wq=False)
        t_head["norm.weight"] = norm_w.cpu().contiguous()
        save_file(t_head, str(head_path))
        del w_head_in_out, H_head_data, H_head, t_head
        gc.collect()
        torch.cuda.empty_cache()
        report["lm_head"] = {"proxy_err": perr_head, "seconds": round(time.time() - t_h, 1)}
        report_path.write_text(json.dumps(report, indent=2))
        log(f"Quantized lm_head in {time.time()-t_h:.1f}s | proxy_err={perr_head:.6f}")
    else:
        del w_head_bf
        log(f"Loaded existing {head_path}")

    # --- 5) End-to-end held-out KL / Top-1 / PPL evaluation vs Mia-AiLab BF16 dense ---
    log("Evaluating end-to-end held-out KL divergence, Top-1 agreement, and PPL vs Mia BF16 dense...")
    w_head_bf = ckpt.load_keys(["output.weight"], device="cpu")["output.weight"]  # [262144, 8192] BF16 CPU
    with safe_open(str(head_path), framework="pt", device=str(dev)) as f:
        ht = f.get_tensor("output.trellis")
        hsuh = f.get_tensor("output.suh")
        hsvh = f.get_tensor("output.svh")
    # Reconstruct 6-bit lm_head in chunks of 32768 vocab columns so VRAM stays small!
    V = config.vocab_size
    V_CHUNK = 32768
    w_head_q_cpu = torch.empty((H_DIM, V), dtype=torch.float16, device="cpu")
    rec_buf = torch.empty((H_DIM, V_CHUNK), dtype=torch.float16, device=dev)
    for v0 in range(0, V, V_CHUNK):
        ext.reconstruct_had_slice(rec_buf, ht, hsuh, hsvh[v0 : v0 + V_CHUNK], float(args.head_bits), False, True, v0)
        w_head_q_cpu[:, v0 : v0 + V_CHUNK].copy_(rec_buf.cpu())
    del ht, hsuh, hsvh, rec_buf
    torch.cuda.empty_cache()

    # Evaluate row by row on GPU (1 row = 2048 tokens -> 2048 x 262144 FP32 logits = 2.0 GiB)
    w_head_bf_gpu = w_head_bf.T.contiguous().to(device=dev, dtype=torch.float16)  # 4.0 GiB
    w_head_q_gpu = w_head_q_cpu.to(dev)                                           # 4.0 GiB
    del w_head_bf, w_head_q_cpu

    by_kind: dict[str, dict[str, float]] = {}
    all_kl, all_agree, all_nll_ref, all_nll_q, all_n = 0.0, 0, 0.0, 0.0, 0
    for r in range(h_eval_ref.shape[0]):
        kind = eval_kinds[r]
        targets = eval_ids[r, 1:].to(dev)  # [2047]
        xr = ergo_rms_norm(h_eval_ref[r, :-1].to(dev), norm_w, config.rms_norm_eps).to(torch.float16)
        xq = ergo_rms_norm(h_eval_q[r, :-1].to(dev), norm_w, config.rms_norm_eps).to(torch.float16)

        # Compute FP32 logits in slices of 256 tokens to stay under 6 GiB VRAM
        kl_sum, agree_sum, nll_r_sum, nll_q_sum = 0.0, 0, 0.0, 0.0
        for t0 in range(0, xr.shape[0], 256):
            t1 = min(t0 + 256, xr.shape[0])
            lr = (xr[t0:t1] @ w_head_bf_gpu).float()
            lq = (xq[t0:t1] @ w_head_q_gpu).float()
            tgt = targets[t0:t1]
            lp_r = F.log_softmax(lr, dim=-1)
            lp_q = F.log_softmax(lq, dim=-1)
            p_r = lp_r.exp()
            kl = (p_r * (lp_r - lp_q)).sum(dim=-1)
            kl_sum += kl.sum().item()
            agree_sum += (lr.argmax(dim=-1) == lq.argmax(dim=-1)).sum().item()
            nll_r_sum += (-lp_r.gather(1, tgt.unsqueeze(1)).squeeze(1)).sum().item()
            nll_q_sum += (-lp_q.gather(1, tgt.unsqueeze(1)).squeeze(1)).sum().item()
        n = xr.shape[0]
        rec = by_kind.setdefault(kind, {"kl": 0.0, "agree": 0.0, "nll_r": 0.0, "nll_q": 0.0, "n": 0})
        rec["kl"] += kl_sum
        rec["agree"] += agree_sum
        rec["nll_r"] += nll_r_sum
        rec["nll_q"] += nll_q_sum
        rec["n"] += n
        all_kl += kl_sum
        all_agree += agree_sum
        all_nll_ref += nll_r_sum
        all_nll_q += nll_q_sum
        all_n += n

    eval_summary = {
        "tokens": all_n,
        "kl_vs_mia_bf16_dense": all_kl / all_n,
        "top1_agree": all_agree / all_n,
        "ppl_mia_bf16_dense": math.exp(all_nll_ref / all_n),
        "ppl_k6_dense": math.exp(all_nll_q / all_n),
        "by_kind": {
            k: {
                "tokens": v["n"],
                "kl": v["kl"] / v["n"],
                "top1": v["agree"] / v["n"],
                "ppl_ref": math.exp(v["nll_r"] / v["n"]),
                "ppl_q": math.exp(v["nll_q"] / v["n"]),
            }
            for k, v in by_kind.items()
        },
    }
    report["eval"] = eval_summary
    report_path.write_text(json.dumps(report, indent=2))
    log(
        f"END-TO-END EVAL ({all_n} held-out tokens vs Mia BF16-dense): "
        f"KL={eval_summary['kl_vs_mia_bf16_dense']:.5f} | "
        f"Top-1={eval_summary['top1_agree']*100:.2f}% | "
        f"PPL {eval_summary['ppl_mia_bf16_dense']:.4f} -> {eval_summary['ppl_k6_dense']:.4f}"
    )
    for k, v in eval_summary["by_kind"].items():
        log(f"  {k:6s}: KL={v['kl']:.5f} | Top-1={v['top1']*100:.2f}% | PPL {v['ppl_ref']:.4f} -> {v['ppl_q']:.4f}")

    # --- 6) Assemble final 4 dense-k6 shards + index.k6.json + config.k6.json in MODEL_DIR ---
    if not args.skip_assemble:
        assemble_output(mdir, work_dir, args.dense_bits, args.head_bits)


def assemble_output(mdir: pathlib.Path, work_dir: pathlib.Path, dense_bits: int, head_bits: int) -> None:
    log(f"Assembling final 6-bit dense shards into {mdir} (non-destructive: keeps original Mia files)...")
    orig_idx = json.loads((mdir / "model.safetensors.index.json").read_text())
    new_wm: dict[str, str] = {}

    # Keep all Mia routed expert mappings + tok_embeddings (model-dense-00002-of-00011.safetensors)
    for k, v in orig_idx["weight_map"].items():
        if v.startswith("model-experts-") or k == "tok_embeddings.weight":
            new_wm[k] = v

    # Pack head + layers 0..63 into 4 balanced shards (~4 GiB each)
    shard_groups = [
        ("model-dense-k6-00001-of-00004.safetensors", ["head"] + list(range(0, 12))),
        ("model-dense-k6-00002-of-00004.safetensors", list(range(12, 30))),
        ("model-dense-k6-00003-of-00004.safetensors", list(range(30, 48))),
        ("model-dense-k6-00004-of-00004.safetensors", list(range(48, 64))),
    ]
    total_dense_k6_bytes = 0
    for shard_name, items in shard_groups:
        tensors: dict[str, torch.Tensor] = {}
        for it in items:
            src = work_dir / ("head_k6.safetensors" if it == "head" else f"layer_{it:03d}.safetensors")
            with safe_open(str(src), framework="pt", device="cpu") as f:
                for k in f.keys():
                    tensors[k] = f.get_tensor(k)
                    new_wm[k] = shard_name
        dst = mdir / shard_name
        save_file(tensors, str(dst))
        sz = dst.stat().st_size
        total_dense_k6_bytes += sz
        log(f"  Wrote {shard_name}: {len(tensors)} tensors, {sz / 2**30:.3f} GiB")

    # Compute exact total size across new_wm files
    unique_files = sorted(set(new_wm.values()))
    total_bytes = sum((mdir / fn).stat().st_size for fn in unique_files)
    ram_bytes = sum((mdir / fn).stat().st_size for fn in unique_files if fn != "model-dense-00002-of-00011.safetensors")

    idx_out = {
        "metadata": {
            "total_size": total_bytes,
            "ram_weights_excluding_nvme_embed": ram_bytes,
            "dense_k6_bytes": total_dense_k6_bytes,
        },
        "weight_map": new_wm,
    }
    (mdir / "model.safetensors.index.k6.json").write_text(json.dumps(idx_out, indent=2))

    cfg = json.loads((mdir / "config.json").read_text())
    cfg["quantization_config"]["dense_bits"] = dense_bits
    cfg["quantization_config"]["head_bits"] = head_bits
    cfg["quantization_config"]["dense_codebook"] = "mul1"
    cfg["quantization_config"]["qkv_split"] = True
    cfg["quantization_config"]["quantized_scope"] = "routed_experts_mcg_2_3_and_dense_head_mul1_6"
    (mdir / "config.k6.json").write_text(json.dumps(cfg, indent=2))

    log(
        f"Assembly complete! Dense-k6 shards={total_dense_k6_bytes/2**30:.2f} GiB | "
        f"Total RAM weights (excl. 8 GiB NVMe tok_embeddings)={ram_bytes/2**30:.2f} GiB "
        f"({ram_bytes/3/2**30:.2f} GiB/box across 3 boxes)!"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(MODEL_DIR))
    ap.add_argument("--work-dir", default=str(WORK_DIR))
    ap.add_argument("--dense-bits", type=int, default=6)
    ap.add_argument("--head-bits", type=int, default=6)
    ap.add_argument("--cal-rows", type=int, default=128)
    ap.add_argument("--eval-rows", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--num-gpus", type=int, default=2)
    ap.add_argument("--skip-parity", action="store_true")
    ap.add_argument("--skip-assemble", action="store_true")
    args = ap.parse_args()
    run_quantization(args)


if __name__ == "__main__":
    main()
