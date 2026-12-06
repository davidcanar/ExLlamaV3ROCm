#!/usr/bin/env bash
# Launch Ergo-1.1T (6-bit dense + Mia 2/3-bit routed experts + NVMe tok_embeddings +
# 6-bit TP-split Ergo-dspark drafter + 1M quantized KV cache + 4 cached sessions)
# on the 3-node Strix Halo TP=3 stack using tp3_start.sh.
set -euo pipefail
ROOT="${EXL3DS4_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"

if [ -z "${EXL3_SRC_DIR:-}" ]; then
    if [ -d "$ROOT/src/exllamav3-ergo" ]; then
        export EXL3_SRC_DIR="$ROOT/src/exllamav3-ergo"
    else
        export EXL3_SRC_DIR="$ROOT/src/exllamav3-dsv41f"
    fi
fi
export EXL3_TP_MODEL_ID="${EXL3_TP_MODEL_ID:-ergo-1.1t}"
export EXL3_TP_MODEL_DIR="${EXL3_TP_MODEL_DIR:-$ROOT/ergo-k6}"
export EXL3_TP_BUDGETS="${EXL3_TP_BUDGETS:-111.4,111.5,110.9}"
export EXL3_TP_COMPUTE_WEIGHTS="${EXL3_TP_COMPUTE_WEIGHTS:-1.06,1.06,0.88}"
export EXL3_TP_ODL_AR3_BIG="${EXL3_TP_ODL_AR3_BIG:-1}"
export EXL3_EMBED_GPU_CACHE_ROWS="${EXL3_EMBED_GPU_CACHE_ROWS:-1024}"
export EXL3_TP_DSPARK="${EXL3_TP_DSPARK:-1}"
export EXL3_TP_DSPARK_MODEL_DIR="${EXL3_TP_DSPARK_MODEL_DIR:-$ROOT/ergo-dspark-k6}"
export EXL3_DSPARK_CONF="${EXL3_DSPARK_CONF:-0.58}"
export EXL3_DSPARK_WINDOW="${EXL3_DSPARK_WINDOW:-8192}"
export EXL3_TP_OVERLAY=none
export EXL3_TP_VISION="${EXL3_TP_VISION:-0}"
export EXL3_TP_MOE_TENSOR_SPLIT=0
export EXL3_TP_EMBED_STREAM_FROM_DISK="${EXL3_TP_EMBED_STREAM_FROM_DISK:-1}"
export EXL3_TP_CACHE_TOKENS="${EXL3_TP_CACHE_TOKENS:-1048576}"
export EXL3_TP_SAFE_CTX="${EXL3_TP_SAFE_CTX:-1048576}"
export EXL3_TP_KV_BITS="${EXL3_TP_KV_BITS:-k2v2}"
export EXL3_TP_SESSIONS="${EXL3_TP_SESSIONS:-4}"
export EXL3_TP_CONCURRENCY="${EXL3_TP_CONCURRENCY:-1}"
export EXL3_TP_DISK_CACHE="${EXL3_TP_DISK_CACHE:-1}"
export EXL3_TP_DISK_CACHE_DIR="${EXL3_TP_DISK_CACHE_DIR:-$ROOT/diskcache-ergo}"
export EXL3_TP_PREFIX_MIN="${EXL3_TP_PREFIX_MIN:-64}"
export EXL3_TP_PREFIX_LOG="${EXL3_TP_PREFIX_LOG:-1}"
export EXL3_TP_MEM_FLOOR="${EXL3_TP_MEM_FLOOR:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export EXL3_TP_SPAN="${EXL3_TP_SPAN:-512}"

exec "$ROOT/tools/ds41/tp3_start.sh" "$@"
