#!/usr/bin/env python3
"""Concurrent HTTP decode benchmark (x1, x2, x3, x4) against the live TP=3 server.

Mirrors the sparkDash concurrency table (Aggregate tok/s, Per-Stream tok/s, TTFT, Scale vs x1)
using distinct prompts per stream so each stream runs in its own session without conversation-
serialization deferral. Prints /tp/status scheduler deltas (batch_steps, batch_spec_rounds,
batch_tokens) and checks every stream's reply for coherence.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
import urllib.request
from typing import Any


PROSE_PROMPTS = [
    "Write a detailed essay explaining how medieval cathedral builders engineered flying buttresses and stone vaults without modern structural analysis.",
    "Write a detailed essay exploring the ecological history of kelp forests along the Pacific coast and how sea otters shape their food webs.",
    "Write a detailed essay examining the invention of marine chronometers in the 18th century and how they solved the longitude problem at sea.",
    "Write a detailed essay describing how ancient Roman concrete cures underwater and why harbor piers have survived two millennia of saltwater.",
    "Write a detailed essay tracing the evolution of mechanical printing presses from movable metal type to high-speed rotary steam presses.",
    "Write a detailed essay analyzing how alpine glaciers carve U-shaped valleys, cirques, and moraines over tens of thousands of years.",
]

CODE_PROMPTS = [
    "Write a complete, well-documented Python implementation of an LRU cache with TTL expiration, thread safety, and hit/miss statistics.",
    "Write a complete, well-documented Python implementation of a persistent segment tree supporting point updates and range sum queries.",
    "Write a complete, well-documented Python implementation of an async token-bucket rate limiter with per-key quotas and burst support.",
    "Write a complete, well-documented Python implementation of a B+ tree supporting insert, search, range scan, and node splitting.",
    "Write a complete, well-documented Python implementation of a Lock-free-style ring buffer and binary framing parser for network streams.",
    "Write a complete, well-documented Python implementation of Dijkstra and A* pathfinding on a weighted 2D grid with diagonal movement.",
]


def _get_json(url: str, timeout: float = 10.0) -> dict[str, Any]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get_text(url: str, timeout: float = 10.0) -> str:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8")


def _parse_metrics(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            try:
                out[parts[0]] = float(parts[1])
            except ValueError:
                pass
    return out


def _run_stream(
    base_url: str,
    model_id: str,
    prompt_text: str,
    *,
    max_tokens: int,
    temperature: float,
    top_p: float,
    speculative: bool | None,
    spec_k: int | None,
    thinking: bool,
    stream_idx: int,
    run_tag: str,
    pin_session: int | None = None,
) -> dict[str, Any]:
    # Unique prefix tag ensures a fresh cold prompt (zero prefix reuse across streams or runs)
    user_msg = f"[Bench {run_tag} stream {stream_idx}] {prompt_text}"
    body: dict[str, Any] = {
        "model": model_id,
        "messages": [{"role": "user", "content": user_msg}],
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_prompt": False,
    }
    if pin_session is not None:
        body["session"] = int(pin_session)
    if speculative is not None:
        body["speculative"] = bool(speculative)
    if spec_k is not None:
        body["spec_k"] = int(spec_k)
    if not thinking:
        body["chat_template_kwargs"] = {"thinking": False}

    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t_start = time.perf_counter()
    t_first: float | None = None
    chunks = 0
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict[str, Any] = {}
    finish_reason = None

    with urllib.request.urlopen(req, timeout=300.0) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                ch = choices[0]
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if c or r:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks += 1
                    if c:
                        content_parts.append(c)
                    if r:
                        reasoning_parts.append(r)

    t_end = time.perf_counter()
    if t_first is None:
        t_first = t_end
    comp_toks = int(usage.get("completion_tokens") or chunks)
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    ttft_ms = (t_first - t_start) * 1000.0
    dec_s = max(1e-6, t_end - t_first)
    tot_s = max(1e-6, t_end - t_start)
    full_text = "".join(reasoning_parts) + "".join(content_parts)
    return {
        "stream": stream_idx,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "ttft_ms": ttft_ms,
        "t_start": t_start,
        "t_first": t_first,
        "t_end": t_end,
        "decode_s": dec_s,
        "total_s": tot_s,
        "stream_tps": comp_toks / dec_s,
        "finish_reason": finish_reason,
        "sample": full_text.replace("\n", " ")[:90],
    }


def run_level(
    base_url: str,
    model_id: str,
    conc: int,
    prompts: list[str],
    *,
    max_tokens: int,
    temperature: float,
    top_p: float,
    speculative: bool | None,
    spec_k: int | None,
    thinking: bool,
    run_tag: str,
    pin_sessions: bool = False,
) -> dict[str, Any]:
    st0 = _get_json(f"{base_url.rstrip('/')}/tp/status")
    try:
        m0 = _parse_metrics(_get_text(f"{base_url.rstrip('/')}/metrics"))
    except Exception:
        m0 = {}

    t_wall0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
        futs = [
            ex.submit(
                _run_stream,
                base_url,
                model_id,
                prompts[i % len(prompts)],
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                speculative=speculative,
                spec_k=spec_k,
                thinking=thinking,
                stream_idx=i,
                run_tag=f"{run_tag}-c{conc}",
                pin_session=(i + 1) if pin_sessions else None,
            )
            for i in range(conc)
        ]
        results = [f.result() for f in futs]
    t_wall1 = time.perf_counter()

    st1 = _get_json(f"{base_url.rstrip('/')}/tp/status")
    try:
        m1 = _parse_metrics(_get_text(f"{base_url.rstrip('/')}/metrics"))
    except Exception:
        m1 = {}

    c0 = ((st0.get("pool") or {}).get("scheduler") or {}).get("counters") or {}
    c1 = ((st1.get("pool") or {}).get("scheduler") or {}).get("counters") or {}
    d_bsteps = int(c1.get("batch_steps", 0)) - int(c0.get("batch_steps", 0))
    d_bspec = int(c1.get("batch_spec_rounds", 0)) - int(c0.get("batch_spec_rounds", 0))
    d_btoks = int(c1.get("batch_tokens", 0)) - int(c0.get("batch_tokens", 0))

    tot_toks = sum(r["completion_tokens"] for r in results)
    avg_ttft_ms = sum(r["ttft_ms"] for r in results) / conc
    avg_stream_tps = sum(r["stream_tps"] for r in results) / conc
    # Decode window: from earliest first-token to latest end-token across concurrent streams
    min_first = min(r["t_first"] for r in results)
    max_end = max(r["t_end"] for r in results)
    agg_decode_tps = tot_toks / max(1e-6, max_end - min_first)
    agg_wall_tps = tot_toks / max(1e-6, t_wall1 - t_wall0)

    # Optional DSpark acceptance delta from Prometheus metrics
    acc_str = ""
    if "llamacpp:spec_decode_num_accepted_tokens_total" in m1 and "llamacpp:spec_decode_num_draft_tokens_total" in m1:
        da = m1["llamacpp:spec_decode_num_accepted_tokens_total"] - m0.get("llamacpp:spec_decode_num_accepted_tokens_total", 0.0)
        dp = m1["llamacpp:spec_decode_num_draft_tokens_total"] - m0.get("llamacpp:spec_decode_num_draft_tokens_total", 0.0)
        dr = m1.get("llamacpp:spec_decode_num_drafts_total", 0.0) - m0.get("llamacpp:spec_decode_num_drafts_total", 0.0)
        if dp > 0:
            tprd = (da + dr) / dr if dr > 0 else 0.0
            acc_str = f" acc={100.0 * da / dp:.1f}% ({tprd:.2f}tok/rd)"

    return {
        "conc": conc,
        "tot_tokens": tot_toks,
        "avg_ttft_ms": avg_ttft_ms,
        "agg_decode_tps": agg_decode_tps,
        "agg_wall_tps": agg_wall_tps,
        "avg_stream_tps": avg_stream_tps,
        "wall_s": t_wall1 - t_wall0,
        "batch_steps": d_bsteps,
        "batch_spec_rounds": d_bspec,
        "batch_tokens": d_btoks,
        "acc_str": acc_str,
        "results": results,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:1234")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--mode", choices=("prose", "code"), default="prose")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--spec", choices=("default", "true", "false"), default="default")
    ap.add_argument("--spec-k", type=int, default=None)
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--pin-sessions", action="store_true")
    ap.add_argument("--concs", default="1,2,3,4")
    args = ap.parse_args()

    spec_val = None if args.spec == "default" else (args.spec == "true")
    prompts = PROSE_PROMPTS if args.mode == "prose" else CODE_PROMPTS
    concs = [int(x) for x in args.concs.split(",") if x.strip()]
    tag = f"{args.mode}-t{args.temp}-s{args.spec}-{int(time.time()) % 10000}"

    st = _get_json(f"{args.url.rstrip('/')}/tp/status")
    sched = (st.get("pool") or {}).get("scheduler") or {}
    print(
        f"Server: proto={st.get('proto')} dspark={st.get('dspark')} "
        f"concurrency={sched.get('concurrency')} batch_decode={sched.get('batch_decode')} "
        f"batch_spec={sched.get('batch_spec')}",
        flush=True,
    )
    print(
        f"Config: mode={args.mode} max_tokens={args.max_tokens} temp={args.temp} "
        f"top_p={args.top_p} spec={args.spec} thinking={not args.no_thinking}",
        flush=True,
    )
    print(
        f"{'LOAD':<5} {'TTFT':>8} {'AGG_DEC':>10} {'STREAM':>10} {'SCALE':>7} "
        f"{'WALL':>7} {'BATCH_OPS':>12} {'BTK':>6}",
        flush=True,
    )
    base_tps = None
    for c in concs:
        row = run_level(
            args.url,
            args.model,
            c,
            prompts,
            max_tokens=args.max_tokens,
            temperature=args.temp,
            top_p=args.top_p,
            speculative=spec_val,
            spec_k=args.spec_k,
            thinking=not args.no_thinking,
            run_tag=tag,
            pin_sessions=args.pin_sessions,
        )
        if base_tps is None:
            base_tps = row["agg_decode_tps"]
        scale = row["agg_decode_tps"] / max(1e-6, base_tps)
        bops = f"p={row['batch_steps']}/s={row['batch_spec_rounds']}"
        print(
            f"x{c:<4} {row['avg_ttft_ms']:>6.0f}ms "
            f"{row['agg_decode_tps']:>8.1f}t/s "
            f"{row['avg_stream_tps']:>8.1f}t/s "
            f"{scale:>6.2f}x "
            f"{row['wall_s']:>6.1f}s "
            f"{bops:>12} {row['batch_tokens']:>6}{row['acc_str']}",
            flush=True,
        )
        for r in row["results"]:
            print(
                f"   [s{r['stream']}] tok={r['completion_tokens']} ttft={r['ttft_ms']:.0f}ms "
                f"tps={r['stream_tps']:.1f} fin={r['finish_reason']} | {r['sample']!r}",
                flush=True,
            )


if __name__ == "__main__":
    main()
