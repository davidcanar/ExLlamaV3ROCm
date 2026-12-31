#!/usr/bin/env python3
"""Rank-0 entry point of the THREE-node OpenAI-compatible DS4.1 server (run this on Box1).

This is tp_serve.py with one change: the single rank-1 control channel becomes a
tp3_channel.MultiControlChannel over N-1 workers (world size 3 = Box2 + Box3),
so TPEngine fans every op out to all workers and verifies their replies match.
The 2-node stack (tp_serve.py / tp_rank1.py) is untouched; run this instead of
it when EXL3_TP_WORLD_SIZE=3 with tools/ds41/tp3_worker.sh on the worker boxes.

Original module docstring follows.

The HTTP/chat/parser layer is Kyojin's, vendored verbatim in this folder (MIT, see LICENSE.kyojin):
`ds41_serve.py` (create_app and all request handling), `ds41_chat.py` (prompt rendering),
`ds41_parse.py` (thinking / tool-call parsing), `ds41_engine.py` (engine contract + stub) and the
`serve_*` / `startup_health` helpers. This module only wires that layer to the two-node
tensor-parallel engine of `tp_engine.py`: load Box1's half of the weights exactly like
scripts/tp_ds41_generate.py does, accept the rank-1 control channel, then serve HTTP. The port
answers during the load with progress (vendored startup_health early listener): /health reports
503 "loading" with the current stage until the model, rank 1 and the warm-up are done.

Endpoints (all inherited from the vendored layer): /health, /v1/models, /metrics,
/v1/chat/completions (stream and non-stream), /v1/completions, /completion, /tokenize,
/apply-template -- plus /tp/status (this module): rank-1 liveness, request counter, context.

Box2 runs tp_rank1.py for the lifetime of this server (see tools/ds41/tp_serve_odl.sh, which
starts both ranks with the same environment scripts/run_rank.sh uses).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from aiohttp import web

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import ds41_engine  # noqa: E402
import ds41_parse  # noqa: E402
import ds41_serve as serve  # noqa: E402  (vendored Kyojin tools/ds41/serve.py, verbatim)
import startup_health  # noqa: E402
import tp_engine  # noqa: E402
import tp3_channel  # noqa: E402

DEFAULT_MODEL = os.environ.get("EXL3_TP_MODEL_DIR", tp_engine.DEFAULT_MODEL_DIR)
DEFAULT_CONTROL_HOST = os.environ.get("EXLLAMA_MASTER_ADDR", "10.0.2.1")
DEFAULT_CONTROL_PORT = tp_engine.env_int("EXL3_TP_CONTROL_PORT", 29651)
DEFAULT_SAFE_CTX = tp_engine.env_int("EXL3_TP_SAFE_CTX", 750)

# The vendored server surface, re-exported for the vendored tests (they load this module).
Defaults = serve.Defaults
MODEL_CARD_SAMPLING = serve.MODEL_CARD_SAMPLING
build_defaults = serve.build_defaults
pack_sampling = serve.pack_sampling
parse_engine_opts = serve.parse_engine_opts
effort_arg = serve.effort_arg

ROUTES = {**serve.ROUTES, "/tp/status": ("GET",)}


def create_app(engine: Any, model_id: str, defaults: Defaults | None = None) -> web.Application:
    """The vendored app plus /tp/status and the TP teardown hook."""
    if getattr(engine, "model_family", "ds41") == "ergo":
        import ergo_chat, ergo_parse
        serve.ds41_chat = ergo_chat
        serve.ds41_parse = ergo_parse
    app = serve.create_app(engine, model_id, defaults)
    app.router.add_get("/tp/status", _tp_status)
    if hasattr(engine, "close"):
        app.on_cleanup.append(_tp_cleanup)
    return app


async def _tp_cleanup(app: web.Application) -> None:
    close = getattr(app["engine"], "close", None)
    if close is not None:
        try:
            await asyncio.get_running_loop().run_in_executor(None, close)
        except Exception:                                              # noqa: BLE001  (best effort at shutdown)
            pass


async def _tp_status(request: web.Request) -> web.Response:
    engine = request.app["engine"]
    ping = getattr(engine, "rank1_ping", None)
    rank1 = "unknown"
    if ping is not None:
        rank1 = await asyncio.get_running_loop().run_in_executor(None, ping)
    sessions = int(getattr(engine, "sessions", 1))
    out = {
        "status": "ok" if rank1 in ("ok", "busy", "unknown") else "degraded",
        "source": "exl3-tp-serve", "rank1": rank1, "proto": tp_engine.PROTO,
        "dspark": bool(getattr(engine, "dspark", False)),
        "vision": bool(getattr(engine, "supports_vision", False)),
        "requests": getattr(engine, "requests", None),
        "ctx": getattr(engine, "ctx", None), "sessions": sessions,
    }
    if sessions > 1:
        out["proto"] = int(getattr(engine, "proto", tp_engine.PROTO_SESSIONS))
        status = getattr(engine, "session_status", None)
        if callable(status):
            out["pool"] = status()          # slots, pages used/free, per-session detail, counters
    return web.json_response(out)


def build_tp_engine(args: argparse.Namespace) -> Any:
    """Load the rank-0 model half, wait for rank 1, verify it, and build the TPEngine."""
    rank = tp_engine.env_int("EXL3_TP_NODE_RANK", 0)
    world = tp_engine.env_int("EXL3_TP_WORLD_SIZE", 2)
    if rank != 0:
        raise SystemExit("tp3_serve.py serves rank 0; ranks 1..N-1 run tp3_worker.py (tools/ds41/tp3_worker.sh)")
    startup_health.stage("model")
    backend = tp_engine.TPModelBackend.load(rank=rank, world_size=world,
                                            model_dir=str(Path(args.model).expanduser()), log=print)
    startup_health.stage("workers")
    world = tp_engine.env_int("EXL3_TP_WORLD_SIZE", 3)
    nworkers = world - 1
    channel = tp3_channel.MultiControlChannel.listen_many(
        args.control_host, args.control_port, nworkers,
        accept_timeout=tp_engine.env_float("EXL3_TP_ACCEPT_TIMEOUT", 1800.0), log=print)
    vision = getattr(backend, "vision", None) is not None
    sessions = max(1, int(getattr(args, "sessions", 0) or 0) or
                   tp_engine.env_int("EXL3_TP_SESSIONS", 1))
    env_sessions = tp_engine.env_int("EXL3_TP_SESSIONS", 1)
    if args.sessions is not None and env_sessions != sessions:
        print(f"tp3-serve: --sessions {sessions} overrides EXL3_TP_SESSIONS={env_sessions}; the "
              f"launcher can only forward the env var -- export it on every box too", flush=True)
    # Interleaved requests (EXL3_TP_CONCURRENCY >= 2, needs sessions >= 2): proto 6, and every
    # worker must have loaded as many live request slots (checked below)
    concurrency = max(1, tp_engine.env_int("EXL3_TP_CONCURRENCY", 1))
    if concurrency > 1 and sessions < 2:
        startup_health.abort("EXL3_TP_CONCURRENCY >= 2 needs EXL3_TP_SESSIONS >= 2")
        raise SystemExit(f"tp3-serve: EXL3_TP_CONCURRENCY={concurrency} needs the multi-session engine "
                         f"(EXL3_TP_SESSIONS >= 2 on every box): each request in flight owns a session")
    if concurrency > sessions:
        startup_health.abort("EXL3_TP_CONCURRENCY exceeds EXL3_TP_SESSIONS")
        raise SystemExit(f"tp3-serve: EXL3_TP_CONCURRENCY={concurrency} exceeds EXL3_TP_SESSIONS={sessions}")
    proto = (tp_engine.PROTO_INTERLEAVE if concurrency > 1 else
             tp_engine.PROTO if sessions < 2 else tp_engine.PROTO_SESSIONS)
    page_size = int(getattr(backend, "page_size", 256) or 256)
    pool_pages = int(backend.cache_tokens) // page_size
    hello = {"op": "hello", "proto": proto, "vocab_size": backend.vocab_size,
             "dspark": bool(backend.dspark), "vision": vision}
    if proto >= tp_engine.PROTO_SESSIONS:
        hello.update({"sessions": sessions, "pool_pages": pool_pages, "page_size": page_size})
    if proto >= tp_engine.PROTO_INTERLEAVE:
        hello["concurrency"] = concurrency
    # Same per-worker verification tp_serve.py applies to its single rank 1; the
    # workers' hello_ok all report rank 1 (the worker class predates tp3), which
    # the multi-channel normalizes away when comparing replies.
    channel.send(hello)
    image_skip = True        # every worker must accept row-less history images (image_skip)
    batch_decode = True      # every worker must speak proto-6 batch_* frames
    for i in range(nworkers):
        reply = channel.channels[i].recv()
        image_skip = image_skip and bool(reply.get("image_skip", False))
        batch_decode = batch_decode and bool(reply.get("batch_decode", False))
        if reply.get("op") != "hello_ok" or int(reply.get("proto", -1)) != proto:
            startup_health.abort(f"worker {i + 1} handshake failed: {reply}")
            raise SystemExit(f"tp3-serve: worker {i + 1} handshake failed: {reply}")
        if not bool(reply.get("vision_capable", False)):
            startup_health.abort(f"worker {i + 1} does not speak this control protocol's "
                                 f"vision frames (proto {proto}); sync tools/ds41 everywhere")
            raise SystemExit(f"tp3-serve: worker {i + 1} lacks vision support -- restart all "
                             "ranks with the same tools/ds41")
        if int(reply.get("vocab_size", -1)) != backend.vocab_size:
            startup_health.abort(f"worker {i + 1} loaded a different vocabulary")
            raise SystemExit(f"tp3-serve: vocab mismatch with worker {i + 1} "
                             f"({reply.get('vocab_size')} != {backend.vocab_size}); "
                             "the model folders differ")
        if bool(reply.get("dspark")) != bool(backend.dspark):
            startup_health.abort(f"worker {i + 1} DSpark state mismatch")
            raise SystemExit(f"tp3-serve: DSpark mismatch with worker {i + 1} "
                             f"(rank 0 {bool(backend.dspark)}, worker {bool(reply.get('dspark'))}); "
                             "restart ALL ranks with EXL3_TP_DSPARK set the same way")
        # Ranks that split the MoE experts differently would sum mismatched partials in every
        # MoE all-reduce: wrong output with no error anywhere, so refuse to serve at all
        here_ts = bool(getattr(backend, "moe_tensor_split", False))
        if bool(reply.get("moe_tensor_split", False)) != here_ts:
            startup_health.abort(f"worker {i + 1} MoE layout mismatch")
            raise SystemExit(f"tp3-serve: MoE layout mismatch with worker {i + 1} (rank 0 "
                             f"moe_tensor_split={here_ts}, worker "
                             f"{bool(reply.get('moe_tensor_split', False))}); restart ALL ranks with "
                             "the same tools/ds41 and EXL3_TP_MOE_TENSOR_SPLIT (tp3_start.sh forwards it)")
        here_dtp = bool(getattr(backend, "dspark_tp", False))
        if bool(reply.get("dspark_tp", False)) != here_dtp:
            startup_health.abort(f"worker {i + 1} DSpark TP mismatch")
            raise SystemExit(f"tp3-serve: DSpark TP mismatch with worker {i + 1} (rank 0 "
                             f"dspark_tp={here_dtp}, worker {bool(reply.get('dspark_tp', False))}); "
                             "restart ALL ranks with the same EXL3_TP_DSPARK_TP")
        if proto >= tp_engine.PROTO_SESSIONS:
            if int(reply.get("sessions", -1)) != sessions:
                startup_health.abort(f"worker {i + 1} session count mismatch")
                raise SystemExit(
                    f"tp3-serve: worker {i + 1} serves {reply.get('sessions')} sessions, this "
                    f"rank {sessions}; export EXL3_TP_SESSIONS={sessions} on every box")
            if int(reply.get("pool_pages", -1)) != pool_pages:
                startup_health.abort(f"worker {i + 1} pool geometry mismatch")
                raise SystemExit(
                    f"tp3-serve: worker {i + 1}'s pool holds {reply.get('pool_pages')} pages, "
                    f"this rank's {pool_pages}; EXL3_TP_CACHE_TOKENS must match on every rank")
        if proto >= tp_engine.PROTO_INTERLEAVE and int(reply.get("concurrency", -1)) != concurrency:
            startup_health.abort(f"worker {i + 1} concurrency mismatch")
            raise SystemExit(f"tp3-serve: worker {i + 1} runs {reply.get('concurrency')} requests at once, "
                             f"this rank {concurrency}; export EXL3_TP_CONCURRENCY={concurrency} on every box")
    print(f"tp3-serve: {nworkers} worker(s) connected and verified (vocab {backend.vocab_size}, "
          f"dspark {'on' if backend.dspark else 'off'}, proto {proto})", flush=True)
    if sessions > 1:
        print(f"tp-serve: multi-session serving ON ({sessions} slots over the shared "
              f"{pool_pages}-page pool, dynamic noncontiguous pages; per-request \"session\" "
              f"ids 1..{sessions}; /tp/status reports the pool)", flush=True)
    if concurrency > 1:
        bmode = "batched decode" if (batch_decode and tp_engine.env_truthy("EXL3_TP_BATCH_DECODE", True)) else "one model step at a time"
        print(f"tp-serve: interleaved requests ON (up to {concurrency} in flight, {bmode}, "
              f"fair share by GPU time; /tp/status pool.scheduler)", flush=True)
    if vision:
        print("tp-serve: vision on (rank 0 tower + aligner loaded; content-stable image ids use the "
              "prefix cache; " + ("a request encodes and ships only the images past its restore "
                                  "point)" if image_skip else
                                  "a worker without image_skip: every request ships every image)"),
              flush=True)
    else:
        print("tp-serve: vision off (image requests are refused with 400; EXL3_TP_VISION=0, a "
              "degraded load or a text-only model -- see the load log)", flush=True)
    if backend.dspark:
        which = "greedy and sampled requests" if tp_engine.SPEC_SAMPLED else "greedy requests (temperature 0)"
        print(f"tp-serve: DSpark speculative decoding on (block {backend.dspark_block}, max_history "
              f"{tp_engine.MAX_HISTORY}); {which} draft by default -- "
              f"send \"speculative\": false per request to opt out, \"spec_k\": 1..{backend.dspark_block} to cap",
              flush=True)
    tokenizer = ds41_engine.HFTokenizer(Path(args.model).expanduser() / "tokenizer.json")
    ctx = int(args.max_ctx) if args.max_ctx else DEFAULT_SAFE_CTX
    ctx = max(16, min(ctx, backend.cache_tokens - 2))
    return tp_engine.TPEngine(backend, channel, tokenizer, ctx=ctx,
                              eos_id=tp_engine.eos_id_of(args.model, tokenizer), seed=args.seed,
                              sessions=sessions, concurrency=concurrency,
                              on_fatal=tp_engine.exit_on_fatal_hook(lambda line: print(line, flush=True)),
                              log=lambda line: print(line, flush=True),   # the launchers log to a file
                              image_skip=image_skip, batch_decode=batch_decode)


def _prefix_cache_line(engine) -> str:
    """The startup log's prefix-cache sentence. Single-session engines report the one
    PrefixCache; multi-session engines (mgr) hold one PrefixCache NAMESPACE PER SESSION,
    so 'engine.prefix is None' there does NOT mean caching is off -- it means per-session
    caching is on (governed by EXL3_TP_PREFIX_SLOTS/_MIN, not EXL3_TP_PREFIX_CACHE alone)."""
    px = getattr(engine, "prefix", None)
    mgr = getattr(engine, "mgr", None)
    if mgr is not None:
        return ("on, per session (" + f"{mgr.prefix_slots} checkpoints of the recurrent state per slot, "
                f"prompts from {mgr.min_tokens} tokens, end-of-reply checkpoints "
                f"{'on' if mgr.save_end else 'off'}; per request \"cache_prompt\": false opts out)")
    if px is not None:
        return (f"on ({px.slots} checkpoints of the recurrent state, prompts from {px.min_tokens} tokens, "
                f"end-of-reply checkpoints {'on' if px.save_end else 'off'}; per request "
                f"\"cache_prompt\": false opts out)")
    return "off (EXL3_TP_PREFIX_CACHE=0): every request re-prefills"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="model folder (weights, config.json, tokenizer.json)")
    parser.add_argument("--model-id", default="deepseek-v4.1-flash", help="id reported by /v1/models and echoed in replies")
    parser.add_argument("--host", default="0.0.0.0", help="HTTP bind address (default 0.0.0.0, the LAN head node)")
    parser.add_argument("--port", type=int, default=8080, help="HTTP port (default 8080)")
    parser.add_argument("-c", "--max-ctx", type=int, default=None,
                        help=f"serving context in tokens (default {DEFAULT_SAFE_CTX}, the validated safe limit; "
                             "prompt + reply tokens must stay within it until the DSV4 wshift readback is fixed)")
    parser.add_argument("--loader", default="tp",
                        help="'tp' (default: the two-node engine), 'stub' (canned replies, no GPU, single host, "
                             "for HTTP-layer checks) or module:function")
    parser.add_argument("--control-host", default=DEFAULT_CONTROL_HOST,
                        help="address rank 1 connects to (default $EXLLAMA_MASTER_ADDR or 10.0.2.1)")
    parser.add_argument("--control-port", type=int, default=DEFAULT_CONTROL_PORT,
                        help="rank-0 control channel port (default $EXL3_TP_CONTROL_PORT or 29651)")
    parser.add_argument("--seed", type=int, default=None, help="sampling generator seed (temperature > 0 requests)")
    parser.add_argument("--sessions", type=int, default=None,
                        help="cached conversation slots (default $EXL3_TP_SESSIONS or 1; >= 2 enables the "
                             "multi-session engine: dynamic shared-pool pages, proto 5)")
    parser.add_argument("--engine-opt", action="append", default=[], metavar="KEY=VALUE",
                        help="extra keyword argument for a module:function loader (JSON value or plain string); repeatable")
    parser.add_argument("--default-temperature", type=float, default=None,
                        help="used when a request omits temperature (default: generation_config.json, else 1.0)")
    parser.add_argument("--default-top-p", type=float, default=None,
                        help="used when a request omits top_p (default: generation_config.json, else 1.0)")
    parser.add_argument("--default-max-tokens", type=int, default=None,
                        help="reply budget when a request omits max_tokens, thinking included")
    parser.add_argument("--default-reasoning-effort", type=serve.effort_arg, default=None,
                        help="thinking effort when a request omits it: minimal, low, medium, high, xhigh, max or an integer 1..100")
    parser.add_argument("--default-thinking", choices=("on", "off"), default="on",
                        help="thinking mode when a request does not choose (default: on)")
    args = parser.parse_args()

    engine_opts = serve.parse_engine_opts(args.engine_opt)
    defaults = serve.build_defaults(args)
    tp_engine.apply_irq_cpu_affinity(log=print)

    if args.loader == "tp":
        startup_health.check_model_dir("tp3-serve", args.model, ("config.json", "tokenizer.json"))
        startup_health.start("tp3-serve", ["model", "workers", "warm-up"], args.host, args.port, routes=ROUTES)
        try:
            engine = build_tp_engine(args)
        except BaseException as exc:                                  # noqa: BLE001
            startup_health.abort(f"{type(exc).__name__}: {exc}")
            raise
    else:
        startup_health.check_model_dir("tp3-serve", args.model, ("config.json", "tokenizer.json"))
        startup_health.start("tp3-serve", ["model", "warm-up"], args.host, args.port, routes=ROUTES)
        try:
            startup_health.stage("model")
            engine = ds41_engine.load_model(str(Path(args.model).expanduser()),
                                            int(args.max_ctx or 65536), loader=args.loader, **engine_opts)
        except BaseException as exc:                                  # noqa: BLE001
            startup_health.abort(f"{type(exc).__name__}: {exc}")
            raise

    # One tiny request end to end (both ranks) before serving; EXL3_SERVE_WARMUP=0 skips it.
    if hasattr(engine, "warmup") and os.environ.get("EXL3_SERVE_WARMUP", "1") != "0":
        startup_health.stage("warm-up")
        print(f"tp-serve: warm-up {engine.warmup():.1f} s", flush=True)

    app = create_app(engine, args.model_id, defaults)
    reqlog = app["reqlog"]
    print(f"tp-serve: {reqlog.describe()}", flush=True)
    print(f"tp-serve: {app['ping'].describe()}", flush=True)
    print(f"tp-serve: defaults temperature {defaults.temperature}, top_p {defaults.top_p}, thinking "
          f"{'on' if defaults.thinking else 'off'}, effort {defaults.reasoning_effort}", flush=True)
    be = getattr(engine, "backend", None)
    print(f"tp-serve: ctx {getattr(engine, 'ctx', '?')} tokens"
          + (f" (cache {be.cache_tokens}, prefill chunk {be.span} rows, block tables sized to the cache)"
             if be is not None else "")
          + f", {int(getattr(engine, 'sessions', 1))} session slot(s), "
          + (f"{int(getattr(engine, 'concurrency', 1))} interleaved requests in flight (proto 6)"
             if int(getattr(engine, "concurrency", 1)) > 1 else
             "one in-flight request"
             + (" (multi-session: GPU work serialized, queueing in the server)"
                if int(getattr(engine, "sessions", 1)) > 1 else "")),
          flush=True)
    if be is not None:
        print("tp-serve: prefix cache " + _prefix_cache_line(engine), flush=True)
    reqlog.log("serve_start", model=Path(args.model).name, model_id=args.model_id, pid=os.getpid(),
               ctx=getattr(engine, "ctx", None), sessions=int(getattr(engine, "sessions", 1)),
               heartbeat_s=reqlog.heartbeat_s, sse_ping_s=app["ping"].interval_s or None, loader=args.loader)
    sock = startup_health.finish()          # the early listener's socket: no refused connections
    if sock is not None:
        web.run_app(app, sock=sock)
    else:
        web.run_app(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
