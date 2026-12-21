#!/usr/bin/env bash
# Launch DeepSeek-V4.1-Flash-1214 (native MXFP4 routed experts + [32,32] UE8M0 FP8 dense/shared +
# NVMe-streamed 1214 Engrams + TP-split native 1214 DSpark MTP drafter + rank-0 Vision tower +
# 1M context across 12 sessions / 8 concurrent streams) on the 3-node Strix Halo TP=3 stack.
set -euo pipefail
ROOT="${EXL3DS4_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"

export EXL3_SRC_DIR="${EXL3_SRC_DIR:-$ROOT/src/exllamav3-dsv41f}"
export EXL3_TP_MODEL_DIR="${EXL3_TP_MODEL_DIR:-$ROOT/model-1214-fp8}"
if [ -z "${EXL3_TP_ENGRAM_DIR:-}" ] && [ ! -f "$EXL3_TP_MODEL_DIR/model-00047-of-00048.safetensors" ]; then
    export EXL3_TP_ENGRAM_DIR="$ROOT/engram-src-1214"
fi
export EXL3_TP_DSPARK="${EXL3_TP_DSPARK:-1}"
export EXL3_TP_DSPARK_MODEL_DIR="${EXL3_TP_DSPARK_MODEL_DIR:-self}"
export EXL3_TP_OVERLAY="${EXL3_TP_OVERLAY:-none}"
export EXL3_NATIVE_FP8_FP4="${EXL3_NATIVE_FP8_FP4:-1}"
export EXL3_TP_INPROC_WORKER="${EXL3_TP_INPROC_WORKER:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export MALLOC_MMAP_THRESHOLD_="${MALLOC_MMAP_THRESHOLD_:-65536}"
export MALLOC_TRIM_THRESHOLD_="${MALLOC_TRIM_THRESHOLD_:-65536}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
export EXL3_TP_MOE_TENSOR_SPLIT="${EXL3_TP_MOE_TENSOR_SPLIT:-1}"
export EXL3_TP_SPAN="${EXL3_TP_SPAN:-4096}"
export EXL3_TP_BUDGETS="${EXL3_TP_BUDGETS:-111.5,112.5,109.0}"
export EXL3_DSA_MQA_TUNE="${EXL3_DSA_MQA_TUNE:-1}"
export EXL3_ENGRAM_NEXT_PREFETCH="${EXL3_ENGRAM_NEXT_PREFETCH:-1}"
export EXL3_TP_DISK_CACHE_DIR="${EXL3_TP_DISK_CACHE_DIR:-$ROOT/diskcache-1214}"
export EXL3_TP_DISK_CACHE_GIB="${EXL3_TP_DISK_CACHE_GIB:-20}"
export EXL3_DEFAULT_MAX_TOKENS="${EXL3_DEFAULT_MAX_TOKENS:-65536}"
export EXL3_TP_PREFIX_SLOTS="${EXL3_TP_PREFIX_SLOTS:-4}"
export EXL3_TP_PREFIX_TAIL_GUARD="${EXL3_TP_PREFIX_TAIL_GUARD:-3}"
export EXL3_TP_SESSION_HEADER_SLACK="${EXL3_TP_SESSION_HEADER_SLACK:-4}"
export EXL3_TP_PREFIX_LOG="${EXL3_TP_PREFIX_LOG:-1}"

exec "$ROOT/tools/ds41/tp3_start.sh" "$@"
