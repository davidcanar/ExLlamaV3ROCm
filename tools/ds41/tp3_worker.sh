#!/usr/bin/env bash
# Worker (rank 1..N-1) environment for the THREE-node DS4.1 TP server.
# usage: tp3_worker.sh <node-rank> [master-port] [control-port]
#
# Differences from the two-node tp_rank1.sh:
#   - EXL3_TP_WORLD_SIZE=3, rank from the argument (Box2=1, Box3=2)
#   - bootstrap/rendezvous + control channel ride the Thunderbolt rail: rank 0's
#     OdinLink identity 10.0.2.1 is reachable from every box (Box2 straight over its
#     /32 route, Box3 via 10.0.2.4 on the box1 cable), so no LAN/DHCP IP is involved
#   - both OdinLink cables visible to RCCL (no ODL_RCCL_DEVICES pinning) with
#     per-peer routing via the negotiated net plugin (odinlink 0009)
#   - EXL3_TP_ODL_AR2=0: the odl_ar2 decode path is 2-party; RCCL handles all
#     collectives at world size 3
#
# The ODL_RCCL_PEERS defaults below are only a fallback: tp3_start.sh probes the live cable
# map on every start (tools/ds41/odl_peer_probe.py) and passes each rank its own map. Device
# indices follow XDomain probe order and DO change across reloads (odinlink-multilink
# docs/RUNBOOK.md, "mapping is NOT stable"); "./tp3_start.sh probe" prints the current one.
set -euo pipefail

NODE_RANK=${1:?usage: tp3_worker.sh <node-rank 1|2> [master-port] [control-port]}
MASTER_PORT=${2:-29650}
CONTROL_PORT=${3:-29651}
ROOT="${EXL3DS4_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
ODL_BUILD="${EXL3_ODL_BUILD:-$HOME/.cache/odinlink/build}"

case "$NODE_RANK" in
1)  # Box2: dev0=Box3, dev1=Box1 (measured 2026-11-02 after the 10:42 reload; the old
    # 10.0.2.1=0,10.0.2.3=1 default was stale and cross-wired RCCL -> 3-rank warmup hangs)
    LOCAL_IP=${EXL3_TP_LOCAL_IP_OVERRIDE:-10.0.2.2}
    PEERS=${ODL_RCCL_PEERS:-10.0.2.1=1,10.0.2.3=0}
    IFACE_FALLBACK=thunderbolt1            # the rail that holds 10.0.2.2 today
    ;;
2)  # Box3: dev0=Box1, dev1=Box2 (measured 2026-11-02)
    LOCAL_IP=${EXL3_TP_LOCAL_IP_OVERRIDE:-10.0.2.3}
    PEERS=${ODL_RCCL_PEERS:-10.0.2.1=0,10.0.2.2=1}
    IFACE_FALLBACK=thunderbolt0            # the rail that holds 10.0.2.3 today
    ;;
*)  echo "tp3_worker.sh: rank must be 1 or 2" >&2; exit 2;;
esac

# RCCL's socket transport and bootstrap ride the OdinLink rail, never the LAN: use the
# interface that actually holds this rank's Thunderbolt address (names follow
# NetworkManager's profile binding across reloads and odl_tb5 loads).
iface_for_ip() { ip -o -4 addr show 2>/dev/null | awk -v ip="$1" '$4 ~ "^"ip"/" {print $2; exit}'; }
DETECTED_IFACE=$(iface_for_ip "$LOCAL_IP" || true)
IFACE=${EXL3_IFACE:-${DETECTED_IFACE:-$IFACE_FALLBACK}}

ulimit -n 65536
export EXL3_TP_NODE_RANK=$NODE_RANK
export EXL3_TP_WORLD_SIZE=3
export EXL3_TP_LOCAL_DEVICE=0
export EXL3_TP_DISPATCH_TIMEOUT=1800
export EXL3_TP_CONTROL_PORT=$CONTROL_PORT
export EXLLAMA_MASTER_ADDR=${EXLLAMA_MASTER_ADDR:-10.0.2.1}
export EXLLAMA_MASTER_PORT=$MASTER_PORT
export NCCL_SOCKET_IFNAME=$IFACE
export NCCL_IB_DISABLE=1
export NCCL_NET=ODL_TB5
export ODL_RCCL_LOCAL_IP=$LOCAL_IP
export ODL_RCCL_PEERS=$PEERS
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export NCCL_MAX_NCHANNELS=${NCCL_MAX_NCHANNELS:-4}
export EXL3_TP_NCCL_SYNC=${EXL3_TP_NCCL_SYNC:-stream}
export EXL3_TP_ODL_AR2=0
# odl_ar3 mesh decode all-reduces (see tp3_serve.sh); must match on every rank
# Cap PyTorch OpenMP threads well below 32 logical CPUs so tiny CPU ops never
# barrier-stall against odl_ar3's 2 spinning progress threads.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-8}
export EXL3_TP_SPIN_RECV=${EXL3_TP_SPIN_RECV:-15}
export EXL3_TP_ODL_AR3=${EXL3_TP_ODL_AR3:-1}
export EXL3_TP_ODL_AR3_BIG=${EXL3_TP_ODL_AR3_BIG:-1}
# First-light simplifications: single session, no vision tower, no NVMe tier.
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
# rank (it sizes each rank's cache slots; the handshake refuses a mismatch; tp3_serve.sh has
# the same default) and may not exceed EXL3_TP_SESSIONS. EXL3_TP_INTERLEAVE_CHUNK (rank 0,
# default 512) = prefill rows per step while other requests run.
export EXL3_TP_CONCURRENCY=${EXL3_TP_CONCURRENCY:-$(( EXL3_TP_SESSIONS < 8 ? EXL3_TP_SESSIONS : 8 ))}
# Vision runs on rank 0 only (this rank just receives image rows); the per-request image cap
# must match rank 0's.
export EXL3_TP_VISION=${EXL3_TP_VISION:-1}
export EXL3_TP_MAX_IMAGES=${EXL3_TP_MAX_IMAGES:-100}
export EXL3_TP_DISK_CACHE=${EXL3_TP_DISK_CACHE:-1}
export EXL3_TP_DISK_CACHE_DIR=${EXL3_TP_DISK_CACHE_DIR:-$ROOT/diskcache}
# 100 GiB per box: these boxes serve nothing else, and a spilled conversation costs ~68 MB +
# ~3.3 KB per token (a full 1M-token conversation ~3.3 GB), so ~25 full-context conversations
# or a few hundred 100K ones survive on NVMe. Images last until the server restarts.
export EXL3_TP_DISK_CACHE_GIB=${EXL3_TP_DISK_CACHE_GIB:-100}
export EXL3_TP_DISK_TIMEOUT=${EXL3_TP_DISK_TIMEOUT:-300}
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
exec "$ROOT/.venv/bin/python" "$ROOT/tools/ds41/tp3_worker.py"
