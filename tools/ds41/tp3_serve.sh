#!/usr/bin/env bash
# Rank-0 (Box1) environment for the THREE-node DS4.1 TP server: HTTP head node.
# usage: tp3_serve.sh [http-port] [master-port] [control-port]
# Workers: tools/ds41/tp3_worker.sh 1 on Box2 and 2 on Box3 (tp3_start.sh
# orchestrates all three).
set -euo pipefail

HTTP_PORT=${1:-1234}
MASTER_PORT=${2:-29650}
CONTROL_PORT=${3:-29651}
ROOT="${EXL3DS4_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
ODL_BUILD="${EXL3_ODL_BUILD:-$HOME/.cache/odinlink/build}"

ulimit -n 65536
export EXL3_TP_NODE_RANK=0
export EXL3_TP_WORLD_SIZE=3
export EXL3_TP_LOCAL_DEVICE=0
export EXL3_TP_DISPATCH_TIMEOUT=1800
export EXL3_TP_CONTROL_PORT=$CONTROL_PORT
# Rank 0's OdinLink (Thunderbolt) identity: the control channel, the torch TCPStore
# rendezvous (init_method tcp://10.0.2.1:<port>) and RCCL's bootstrap all ride that rail.
# Every box reaches 10.0.2.1 over its own USB4 cable (Box2 straight over its /32 route,
# Box3 via 10.0.2.4 on its box1 cable), so no LAN or DHCP address is involved.
export EXLLAMA_MASTER_ADDR=${EXLLAMA_MASTER_ADDR:-10.0.2.1}
export EXLLAMA_MASTER_PORT=$MASTER_PORT
# RCCL's socket transport rides the same rail: use the interface that actually holds
# 10.0.2.1 (names follow NetworkManager's profile binding across reloads).
iface_for_ip() { ip -o -4 addr show 2>/dev/null | awk -v ip="$1" '$4 ~ "^"ip"/" {print $2; exit}'; }
DETECTED_IFACE=$(iface_for_ip 10.0.2.1 || true)
export NCCL_SOCKET_IFNAME=${EXL3_IFACE:-${DETECTED_IFACE:-thunderbolt0}}
export NCCL_IB_DISABLE=1
export NCCL_NET=ODL_TB5
# Cable map: tp3_start.sh probes it on every start (tools/ds41/odl_peer_probe.py) and passes
# ODL_RCCL_PEERS in; the default below is only the fallback for a direct launch (measured
# 2026-11-02 after the 10:42 odl_tb5 reload: Box1 dev0=Box3, dev1=Box2)
export ODL_RCCL_LOCAL_IP=${ODL_RCCL_LOCAL_IP:-10.0.2.1}
export ODL_RCCL_PEERS=${ODL_RCCL_PEERS:-10.0.2.2=1,10.0.2.3=0}
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export NCCL_MAX_NCHANNELS=${NCCL_MAX_NCHANNELS:-4}
export EXL3_TP_NCCL_SYNC=${EXL3_TP_NCCL_SYNC:-stream}
export EXL3_TP_ODL_AR2=0
# Decode-sized all-reduces over the OdinLink mesh (odl_ar3: one hop to each peer over its own
# cable, stream-ordered, no host sync; ~40 us vs ~170 us for 3-rank RCCL at 10 KB). Prefill-sized
# collectives stay on RCCL. Every rank must agree (the setup is collective and falls back to RCCL
# on all ranks if any rank has it off). Build: ~/exl3ds4/odl_ar3/build.sh on every box.
# Cap PyTorch OpenMP threads well below 32 logical CPUs so tiny CPU ops never
# barrier-stall against odl_ar3's 2 spinning progress threads.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-8}
export EXL3_TP_SPIN_RECV=${EXL3_TP_SPIN_RECV:-15}
export EXL3_TP_ODL_AR3=${EXL3_TP_ODL_AR3:-1}
export EXL3_TP_ODL_AR3_BIG=${EXL3_TP_ODL_AR3_BIG:-1}
# Conversation cache: 12 slots share the one 512K pool, a returning
# conversation is matched by its prompt prefix, and when all slots are hot the least-recently-
# used one spills to a per-rank NVMe image. The session count, the pool geometry and the disk
# knobs must match on every rank (tp3_start.sh forwards overrides; the handshake refuses a
# mismatch). EXL3_TP_SESSIONS=1 is the single-conversation engine.
export EXL3_TP_SESSIONS=${EXL3_TP_SESSIONS:-12}
# Interleaved requests (proto 6): up to EXL3_TP_CONCURRENCY requests in flight at once, each in
# its own session with its own live cache slot, taking turns one model step at a time (fair
# share by GPU time). Default 8 (updated 2026-12-06; SESSIONS=12), or EXL3_TP_SESSIONS if that is
# smaller; 1 = one request at a time, the proto-5 engine (the rollback). Must match on every
# rank (it sizes each rank's cache slots; the handshake refuses a mismatch; tp3_worker.sh has
# the same default) and may not exceed EXL3_TP_SESSIONS. EXL3_TP_INTERLEAVE_CHUNK (rank 0,
# default 512) = prefill rows per step while other requests run.
export EXL3_TP_CONCURRENCY=${EXL3_TP_CONCURRENCY:-$(( EXL3_TP_SESSIONS < 8 ? EXL3_TP_SESSIONS : 8 ))}
# Image input: rank 0 loads the vision tower + aligner (~0.7 GiB) beside its shard and ships
# the rows of the images a request reads past its restore point (workers never load it).
export EXL3_TP_VISION=${EXL3_TP_VISION:-1}
export EXL3_TP_MAX_IMAGES=${EXL3_TP_MAX_IMAGES:-100}
export EXL3_TP_MAX_BODY_MIB=${EXL3_TP_MAX_BODY_MIB:-256}
export EXL3_TP_DISK_CACHE=${EXL3_TP_DISK_CACHE:-1}
export EXL3_TP_DISK_CACHE_DIR=${EXL3_TP_DISK_CACHE_DIR:-$ROOT/diskcache}
# 100 GiB per box: these boxes serve nothing else, and a spilled conversation costs ~68 MB +
# ~3.3 KB per token (a full 1M-token conversation ~3.3 GB), so ~25 full-context conversations
# or a few hundred 100K ones survive on NVMe. Images last until the server restarts.
export EXL3_TP_DISK_CACHE_GIB=${EXL3_TP_DISK_CACHE_GIB:-100}
export EXL3_TP_DISK_TIMEOUT=${EXL3_TP_DISK_TIMEOUT:-300}
# Prefix cache diagnostics: log cache hits, cold reloads, evictions, and miss divergence offsets.
export EXL3_TP_PREFIX_LOG=${EXL3_TP_PREFIX_LOG:-1}
# 4 checkpoints/session + 3-token pre-tail guard: covers BPE merges (`</tool_result>\n\n...` at
# prompt_len - 3) and retains the pre-fork checkpoint across a 1-turn compaction/summary fork.
export EXL3_TP_PREFIX_SLOTS=${EXL3_TP_PREFIX_SLOTS:-4}
export EXL3_TP_PREFIX_TAIL_GUARD=${EXL3_TP_PREFIX_TAIL_GUARD:-3}
export EXL3_TP_SESSION_HEADER_SLACK=${EXL3_TP_SESSION_HEADER_SLACK:-4}
# SSE keep-alive: a long prefill (100K tokens is minutes) sends no data, and clients with a read
# timeout drop the stream (which cancels the job). Rank 0 only: it is the HTTP layer.
export KYOJIN_SSE_PING_S=${KYOJIN_SSE_PING_S:-30}
export EXL3_TP_BUDGETS=${EXL3_TP_BUDGETS:-101,101,98}
# Hybrid shared-expert TP split + fold: bsz==1 uses 4-launch pre-rotated fold, bsz>=2
# (DSpark verify) uses multi-row shared GEMV + fused merge; EXL3_MOE_DEC_FUSE_IN=0 avoids
# APU power-throttling from redundant per-block LDS rotations.
export EXL3_ROCM_MOE_SH_FOLD=${EXL3_ROCM_MOE_SH_FOLD:-1}
export EXL3_ROCM_MOE_SH_FOLD_MAX_BSZ=${EXL3_ROCM_MOE_SH_FOLD_MAX_BSZ:-1}
export EXL3_MOE_DEC_FUSE_IN=${EXL3_MOE_DEC_FUSE_IN:-0}
# Model selection: the 3.5 bpw quant when this box has it (TP=3 has the room, ~80 GiB of
# weights per rank), else the 2.9 bpw one in $ROOT/model; export EXL3_TP_MODEL_DIR to serve
# another checkpoint. Paths must mirror on every box: tp3_start.sh resolves the folder once
# and forwards it to both workers, so the three ranks always load the same one.
if [ -z "${EXL3_TP_MODEL_DIR:-}" ]; then
    if [ -f "$ROOT/model-3.84bpw/config.json" ]; then
        EXL3_TP_MODEL_DIR=$ROOT/model-3.84bpw
    elif [ -f "$ROOT/model-3.5bpw/config.json" ]; then
        EXL3_TP_MODEL_DIR=$ROOT/model-3.5bpw
    else
        EXL3_TP_MODEL_DIR=$ROOT/model
    fi
fi
export EXL3_TP_MODEL_DIR
# Weight overlay: default to the verified mrfakename 6-bit abliterated overlay for model-3.5bpw
# when present; export EXL3_TP_OVERLAY=none to serve the unedited base weights.
if [ -z "${EXL3_TP_OVERLAY:-}" ] && [ "$EXL3_TP_MODEL_DIR" = "$ROOT/model-3.5bpw" ] && [ -f "$ROOT/overlays/abliterated-mrfakename-k6.safetensors" ]; then
    EXL3_TP_OVERLAY=$ROOT/overlays/abliterated-mrfakename-k6.safetensors
fi
export EXL3_TP_OVERLAY
# 1M context (the model's own limit: max_position_embeddings 1048576, YaRN x16). The DSA KV
# pools cost ~1.6 GiB per rank per 512K tokens; must match on every rank (pool geometry).
export EXL3_TP_SAFE_CTX=${EXL3_TP_SAFE_CTX:-1048576}
export EXL3_TP_CACHE_TOKENS=${EXL3_TP_CACHE_TOKENS:-1048576}
# DSpark (MTP speculative decoding) across all three ranks; opt out with
# EXL3_TP_DSPARK=0. Validated after the pow2 split landed.
export EXL3_TP_DSPARK=${EXL3_TP_DSPARK:-1}
if [ -z "${EXL3_TP_DSPARK_MODEL_DIR:-}" ] && [ "$EXL3_TP_MODEL_DIR" = "$ROOT/model-3.84bpw" ] && [ -f "$ROOT/dspark-k6/config.json" ]; then
    EXL3_TP_DSPARK_MODEL_DIR=$ROOT/dspark-k6
fi
export EXL3_TP_DSPARK_MODEL_DIR=${EXL3_TP_DSPARK_MODEL_DIR:-}
export LD_LIBRARY_PATH="$ODL_BUILD/rccl:$ODL_BUILD/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_PRELOAD="$ROOT/.venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib/libhsa-runtime64.so.1${LD_PRELOAD:+:$LD_PRELOAD}"
if [ -n "${EXL3_SRC_DIR:-}" ]; then
    SRC_DIR="$EXL3_SRC_DIR"
elif [ -d "$ROOT/src/exllamav3-ergo" ]; then
    SRC_DIR="$ROOT/src/exllamav3-ergo"
else
    SRC_DIR="$ROOT/src/exllamav3-dsv41f"
fi
export PYTHONPATH="$SRC_DIR${PYTHONPATH:+:$PYTHONPATH}"

cd "$SRC_DIR"
export EXL3_DEFAULT_MAX_TOKENS=${EXL3_DEFAULT_MAX_TOKENS:-65536}
MODEL_ID_ARGS=()
if [ -n "${EXL3_TP_MODEL_ID:-}" ]; then
    MODEL_ID_ARGS=(--model-id "$EXL3_TP_MODEL_ID")
fi
MAX_TOK_ARGS=()
if [ -n "${EXL3_DEFAULT_MAX_TOKENS:-}" ] && [ "${EXL3_DEFAULT_MAX_TOKENS}" != "0" ]; then
    MAX_TOK_ARGS=(--default-max-tokens "$EXL3_DEFAULT_MAX_TOKENS")
fi
exec "$ROOT/.venv/bin/python" "$ROOT/tools/ds41/tp3_serve.py" \
    --host 0.0.0.0 --port "$HTTP_PORT" --control-port "$CONTROL_PORT" \
    --control-host "$EXLLAMA_MASTER_ADDR" "${MODEL_ID_ARGS[@]}" "${MAX_TOK_ARGS[@]}"
