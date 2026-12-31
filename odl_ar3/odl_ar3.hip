// odl_ar3.hip -- N-rank (full-mesh, N <= 4) SUM all-reduce over the OdinLink (odl_tb5) stream API
// for the decode- and prefill-sized collectives of the exllamav3 cross-host TP backend at world
// size >= 3 (model_tp_odl.py, EXL3_TP_ODL_AR3=1, EXL3_TP_ODL_AR3_BIG=1).
//
// Small (decode) path (stream ODL3_SID, default 243):
//   stream:  [stage src -> pinned send slot + doorbell] -> [wait for every peer + canonical sum]
//   CPU:     one progress thread per peer cable: doorbell -> stream_send of the send slot to that
//            peer; nonblocking stream_recv of that peer's message into its pinned receive slot,
//            published with a release store to the slot flag the GPU kernel spins on
//
// Big (prefill) path (stream ODL3_BIG_SID, default 244):
//   stream:  [stage fp32->bf16] [door rs] [wait rs + sum own shard -> bown + dst] [door ag] [wait ag -> dst]
//   CPU:     one sender and one receiver thread per peer cable. Every chunk message carries a
//            self-describing header (op, phase, chunk, nchunks, payload_len); dropped frames
//            (RX CRC / fragment gap) are recovered via instant gap NACKs and timeout NACKs without
//            desynchronizing the stream.
//
// Fail-fast abort: any fatal transport error or GPU wait timeout (ODL3_WAIT_MS, default 30000 ms)
// latches a sticky system-scope `abort` flag in pinned shared memory so all remaining queued GPU
// kernels and progress threads exit immediately instead of spinning at 100% GPU.
//
// Build: odl_ar3/build.sh (hipcc from the project venv, -lodl_tb5 from ~/.cache/odinlink).

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <odl_tb5/odl_tb5.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <stdint.h>
#include <time.h>
#include <dirent.h>

#define ODL3_MAX_RANKS 4
#define ODL3_MAX_PEERS (ODL3_MAX_RANKS - 1)
#define ODL3_MAX_DEVS 8
#define ODL3_MAX_BYTES (64u << 10)            /* latency path of the driver */
#define ODL3_NSLOTS 3                         /* 3: a slot is never written while the GPU may read it */
#define ODL3_HDR 64                           /* per-message header ahead of the payload */
#define ODL3_SLOT (ODL3_MAX_BYTES + ODL3_HDR) /* slot stride (send and receive) */
#define ODL3_MSG_DATA 1u
#define ODL3_MSG_NACK 2u
#define ODL3_MSG_MAGIC 0x4f443344u            /* "OD3D" */
#define ODL3_PING_MAGIC 0x4f444c34u           /* "ODL4" */

/* Big-path chunked message protocol */
#define ODL3_BIG_MSG (1u << 20)               /* 1 MiB max payload per chunk (fits 2 MiB rx_asm_max) */
#define ODL3_BIG_HDR 64u                      /* cache-line aligned header before chunk payload */
#define ODL3_BIG_BUF (ODL3_BIG_HDR + ODL3_BIG_MSG)
#define ODL3_BIG_MAX_CHUNKS 64u               /* 64-bit chunk bitmap => up to 64 MiB per shard */
#define ODL3_BIG_MAGIC 0x4f444c42u            /* "ODLB" */
#define ODL3_BIG_DATA 1u
#define ODL3_BIG_NACK 2u

struct odl3_ping { uint32_t magic, rank, world, max_bytes, nslots, pad; };
struct odl3_msg_hdr { uint32_t magic, type; uint64_t round; };   /* DATA: payload follows at ODL3_HDR */

struct odl3_big_msg_hdr {
    uint32_t magic;
    uint32_t type;        /* ODL3_BIG_DATA or ODL3_BIG_NACK */
    uint64_t op;          /* collective sequence number (1, 2, ...) */
    uint64_t n;           /* total fp32 elements of op (DATA), or 0 (NACK) */
    uint64_t mask;        /* NACK: bitmask of missing chunks (~0ull = all); DATA: 0 */
    uint32_t phase;       /* 0 = reduce-scatter, 1 = all-gather */
    uint32_t chunk;       /* DATA: chunk index 0..nchunks-1 */
    uint32_t nchunks;     /* DATA: total chunks for this (op, phase) (1..64) */
    uint32_t payload_len; /* DATA: payload bytes following ODL3_BIG_HDR */
};

static_assert(sizeof(struct odl3_msg_hdr) <= ODL3_HDR, "small header exceeds ODL3_HDR");
static_assert(sizeof(struct odl3_big_msg_hdr) <= ODL3_BIG_HDR, "big header exceeds ODL3_BIG_HDR");

struct odl3_big_nack_slot {
    int pending;
    int is_gap;
    uint64_t op;
    uint64_t mask;
};

struct odl3_shared {
    uint64_t doorbell;                         /* last staged round, GPU release-store */
    uint32_t slot_nbytes[ODL3_NSLOTS];         /* wire bytes of the round staged in each slot */
    int kernel_err;                            /* wait timeout latch (GPU writes) */
    int thread_err;                            /* progress-thread error latch */
    int abort;                                 /* sticky fatal abort latch (host or GPU writes) */
    int pad0;
    uint64_t pad[3];
    uint64_t recv_flag[ODL3_MAX_PEERS][ODL3_NSLOTS * 8];   /* [peer][slot * 8]: own cache line */
};

struct odl3_peer {
    odl_tb5_t h;
    int dev;
    int rank;                                  /* peer rank on this cable (-1 = none found) */
    uint8_t sid;
    char *recv_buf, *recv_buf_dev;             /* NSLOTS * SLOT, pinned */
    pthread_t tid;
    int started;
    /* big (prefill-sized) path: a second, BLOCKING handle on the same cable with its own stream */
    odl_tb5_t bh;
    uint8_t bsid;
    char *brs, *brs_dev;                       /* reduce-scatter: our shard as this peer sent it */
    char *bag, *bag_dev;                       /* all-gather: this peer's reduced shard */
    char *btx_buf;                             /* host TX chunk staging buffer (ODL3_BIG_BUF) */
    char *brx_buf;                             /* host RX chunk staging buffer (ODL3_BIG_BUF) */
    pthread_mutex_t bnack_mu;
    int bnack_mu_init;
    int bnack_flag;                            /* fast-path atomic hint: any tx_nack/rx_nack pending */
    struct odl3_big_nack_slot tx_nack[2];      /* outbound NACKs to send to peer (phase 0/1) */
    struct odl3_big_nack_slot rx_nack[2];      /* inbound NACKs from peer requesting resends (phase 0/1) */
    pthread_t stid, rtid;
    int bstarted;
};

static struct odl3_peer devs_[ODL3_MAX_DEVS];
static int ndevs_;
static struct odl3_peer *peer_of_rank_[ODL3_MAX_RANKS];   /* rank -> cable (NULL = self) */
static int my_rank_ = -1, world_ = 0, npeers_ = 0;
static char *send_buf_, *send_buf_dev_;
static struct odl3_shared *shr_, *shr_dev_;
static uint64_t host_seq_;
static int inited_, opened_;
static uint64_t hot_ns_ = 50000000ull;          /* ODL3_HOT_US: hot-spin window after activity */
static volatile int progress_exit_;
static uint8_t sid_ = 243;
static uint64_t nack_ns_ = 10000000ull;         /* ODL3_NACK_US: small-path timeout NACK */
static uint64_t big_nack_ns_ = 50000000ull;     /* ODL3_BIG_NACK_US: big-path idle timeout NACK (50 ms) */
static uint64_t big_partial_ns_ = 20000000ull;  /* ODL3_BIG_PARTIAL_US: big-path partial-phase stall NACK (20 ms) */
static uint64_t wait_ms_ = 30000ull;            /* ODL3_WAIT_MS: GPU wait wall-clock timeout (30 s) */
static uint64_t wait_ticks_ = 3000000000ull;    /* wait_ms_ * wall_clock_khz */
static uint64_t test_drop_;                     /* ODL3_TEST_DROP=N: skip first send of every Nth small round */
static uint64_t big_test_drop_;                 /* ODL3_BIG_TEST_DROP=N: skip first send of every Nth big chunk */
static uint64_t big_tx_seq_;                    /* monotonic counter for big_test_drop_ */
static uint64_t st_nacks_, st_resends_, st_dups_, st_aheads_;           /* small-path recovery counters */
static uint64_t st_big_nacks_, st_big_resends_, st_big_dups_, st_big_gaps_; /* big-path recovery counters */

static inline void latch_fatal_error(void) {
    if (shr_) {
        __atomic_store_n(&shr_->thread_err, 1, __ATOMIC_RELAXED);
        __atomic_store_n(&shr_->abort, 1, __ATOMIC_RELEASE);
    }
}

static inline int is_aborted(void) {
    return progress_exit_ || (shr_ && __atomic_load_n(&shr_->abort, __ATOMIC_ACQUIRE));
}

extern "C" {
uint32_t odl3_max_bytes(void) { return ODL3_MAX_BYTES; }
int odl3_last_error(void) {
    if (!shr_) return 0;
    int e = __atomic_load_n(&shr_->kernel_err, __ATOMIC_ACQUIRE) |
            __atomic_load_n(&shr_->thread_err, __ATOMIC_ACQUIRE) |
            __atomic_load_n(&shr_->abort, __ATOMIC_ACQUIRE);
    __atomic_store_n(&shr_->kernel_err, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&shr_->thread_err, 0, __ATOMIC_RELAXED);
    return e;
}
uint64_t odl3_seq(void) { return host_seq_; }
int odl3_peer_rank_of_dev(int i) { return (i >= 0 && i < ndevs_) ? devs_[i].rank : -1; }
int odl3_dev_index(int i) { return (i >= 0 && i < ndevs_) ? devs_[i].dev : -1; }
int odl3_num_devs(void) { return ndevs_; }
/* recovery counters: NACKs sent, rounds resent, duplicates dropped, rounds received ahead of a gap */
void odl3_stats(uint64_t *out4) {
    out4[0] = __atomic_load_n(&st_nacks_, __ATOMIC_RELAXED);
    out4[1] = __atomic_load_n(&st_resends_, __ATOMIC_RELAXED);
    out4[2] = __atomic_load_n(&st_dups_, __ATOMIC_RELAXED);
    out4[3] = __atomic_load_n(&st_aheads_, __ATOMIC_RELAXED);
}
/* big-path recovery counters: NACKs sent, chunks resent, duplicate chunks dropped, gaps detected */
void odl3_big_stats(uint64_t *out4) {
    out4[0] = __atomic_load_n(&st_big_nacks_, __ATOMIC_RELAXED);
    out4[1] = __atomic_load_n(&st_big_resends_, __ATOMIC_RELAXED);
    out4[2] = __atomic_load_n(&st_big_dups_, __ATOMIC_RELAXED);
    out4[3] = __atomic_load_n(&st_big_gaps_, __ATOMIC_RELAXED);
}
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}

/* ---- small-path progress: one thread per peer cable ----
 *
 * Loss recovery. The raw DMA path can drop a frame (RX CRC error, or a frame lost with no error
 * flag); the driver then discards the whole message (fragment gap) and nothing retransmits it.
 * Every message therefore carries {round} in a header, and the receiver of round k NACKs it when
 *   - round k + 1 arrives first (a certain gap: rounds travel in order on a stream), or
 *   - it has waited ODL3_NACK_US for round k while its own GPU already needs it.
 * The sender resends round k from its send slot, which is provably intact: slot k % 3 is only
 * rewritten by stage(k + 3), which needs every peer's round k + 2, which no peer can send before
 * receiving our round k. Duplicates (a resend racing a late original) are dropped by round number.
 */
static int send_msg(struct odl3_peer *p, const void *buf, uint32_t len) {
    uint64_t t0 = now_ns();
    for (;;) {
        if (is_aborted()) return -1;
        int ret = odl_tb5_stream_send(p->h, p->sid, sid_, buf, len);
        if (ret == 0) return 0;
        if (ret != -EAGAIN && ret != -EINTR) {
            if (!progress_exit_)
                fprintf(stderr, "odl_ar3: stream_send to rank %d failed: %d\n", p->rank, ret);
            return -1;
        }
        if (now_ns() - t0 > 2000000000ull) {
            if (!progress_exit_)
                fprintf(stderr, "odl_ar3: stream_send to rank %d starved\n", p->rank);
            return -1;
        }
    }
}

static int post_round(struct odl3_peer *p, uint64_t s, int resend) {
    uint32_t slot = (uint32_t)(s % ODL3_NSLOTS);
    uint32_t nbytes = __atomic_load_n(&shr_->slot_nbytes[slot], __ATOMIC_ACQUIRE);
    char *msg = send_buf_ + (uint64_t)slot * ODL3_SLOT;
    struct odl3_msg_hdr *h = (struct odl3_msg_hdr *)msg;   /* host-written; the GPU writes only the payload */
    h->magic = ODL3_MSG_MAGIC; h->type = ODL3_MSG_DATA; h->round = s;
    if (test_drop_ && !resend && s % test_drop_ == 0) return 0;   /* simulated loss: the peer must NACK it */
    return send_msg(p, msg, ODL3_HDR + nbytes);
}

static int send_nack(struct odl3_peer *p, uint64_t r) {
    struct odl3_msg_hdr h = { ODL3_MSG_MAGIC, ODL3_MSG_NACK, r };
    __atomic_add_fetch(&st_nacks_, 1, __ATOMIC_RELAXED);
    return send_msg(p, &h, sizeof h);
}

struct thread_arg { struct odl3_peer *p; int pidx; };
static struct thread_arg targs_[ODL3_MAX_PEERS];

static void *progress_main(void *arg) {
    struct odl3_peer *p = ((struct thread_arg *)arg)->p;
    int pidx = ((struct thread_arg *)arg)->pidx;
    uint64_t posted = 0, rcvd = 0, ahead = 0, last_act = now_ns();
    uint64_t wait_since = 0, last_nack = 0;
    while (!is_aborted()) {
        uint64_t s = __atomic_load_n(&shr_->doorbell, __ATOMIC_ACQUIRE);
        if (s > posted) {
            int fail = 0;
            while (posted < s) {
                posted++;
                if (post_round(p, posted, 0)) { latch_fatal_error(); fail = 1; break; }
            }
            if (fail) break;
            last_act = now_ns();
        }
        /* receive whatever comes next into the slot of the next expected round */
        uint32_t slot = (uint32_t)((rcvd + 1) % ODL3_NSLOTS);
        char *dst = p->recv_buf + (uint64_t)slot * ODL3_SLOT;
        uint8_t src_id = 0;
        uint32_t actual = 0;
        int ret = odl_tb5_stream_recv(p->h, p->sid, dst, ODL3_SLOT, &src_id, &actual);
        if (ret == 0) {
            struct odl3_msg_hdr h;
            memcpy(&h, dst, sizeof h);
            last_act = now_ns();
            if (src_id != sid_ || actual < sizeof h || h.magic != ODL3_MSG_MAGIC) {
                fprintf(stderr, "odl_ar3: malformed message from rank %d (src %u, %u bytes)\n", p->rank, src_id, actual);
                latch_fatal_error();
                break;
            } else if (h.type == ODL3_MSG_NACK) {
                if (h.round >= 1 && h.round <= posted && h.round + ODL3_NSLOTS > posted) {
                    __atomic_add_fetch(&st_resends_, 1, __ATOMIC_RELAXED);
                    if (post_round(p, h.round, 1)) { latch_fatal_error(); break; }
                }
            } else if (h.round == rcvd + 1) {
                __atomic_store_n(&shr_->recv_flag[pidx][slot * 8], rcvd + 1, __ATOMIC_RELEASE);
                rcvd++;
                wait_since = 0;
                if (ahead == rcvd + 1) {
                    uint32_t as = (uint32_t)(ahead % ODL3_NSLOTS);
                    __atomic_store_n(&shr_->recv_flag[pidx][as * 8], ahead, __ATOMIC_RELEASE);
                    rcvd = ahead;
                    ahead = 0;
                }
            } else if (h.round == rcvd + 2 && !ahead) {
                /* round rcvd + 1 was lost: keep this one in its own slot and ask for the missing one */
                uint32_t as = (uint32_t)(h.round % ODL3_NSLOTS);
                memcpy(p->recv_buf + (uint64_t)as * ODL3_SLOT, dst, actual);
                ahead = h.round;
                __atomic_add_fetch(&st_aheads_, 1, __ATOMIC_RELAXED);
                if (send_nack(p, rcvd + 1)) { latch_fatal_error(); break; }
                last_nack = now_ns();
            } else if (h.round <= rcvd || h.round == ahead) {
                __atomic_add_fetch(&st_dups_, 1, __ATOMIC_RELAXED);
            } else {
                fprintf(stderr, "odl_ar3: round %llu from rank %d while expecting %llu\n",
                        (unsigned long long)h.round, p->rank, (unsigned long long)(rcvd + 1));
                latch_fatal_error();
                break;
            }
        } else if (ret != -EAGAIN && ret != -EINTR) {
            if (!progress_exit_)
                fprintf(stderr, "odl_ar3: stream_recv from rank %d failed: %d\n", p->rank, ret);
            latch_fatal_error();
            break;
        }
        /* timeout NACK: our GPU needs round rcvd + 1 (we staged it) and it has not come */
        uint64_t now = now_ns();
        if (s > rcvd) {
            if (!wait_since) wait_since = now;
            uint64_t since = last_nack > wait_since ? last_nack : wait_since;
            if (now - since > nack_ns_) {
                if (send_nack(p, rcvd + 1)) { latch_fatal_error(); break; }
                last_nack = now;
            }
        } else {
            wait_since = 0;
        }
        if (now - last_act > hot_ns_ && s <= rcvd) usleep(200);
    }
    return NULL;
}

/* ---- GPU kernels ---- */
struct odl3_srcs { const void *p[ODL3_MAX_RANKS]; };   /* per rank: receive slot, or NULL = own src */

/* stage: own contribution (wire dtype) into the send slot, then ring the doorbell (one block) */
template <int DT>
__global__ void odl3_stage_kernel(char *__restrict__ slot_buf, const void *__restrict__ src, uint32_t n,
                                  struct odl3_shared *sh, uint32_t slot, uint64_t seq) {
    if (__hip_atomic_load(&sh->abort, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)) return;
    if (DT == 3) {
        __hip_bfloat16 *o = (__hip_bfloat16 *)slot_buf;
        const float *s = (const float *)src;
        for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) o[i] = __float2bfloat16(s[i]);
    } else if (DT == 2) {
        float *o = (float *)slot_buf;
        const float *s = (const float *)src;
        for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) o[i] = s[i];
    } else {
        uint16_t *o = (uint16_t *)slot_buf;
        const uint16_t *s = (const uint16_t *)src;
        for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) o[i] = s[i];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t wire = n * (DT == 2 ? 4u : 2u);
        __hip_atomic_store(&sh->slot_nbytes[slot], wire, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&sh->doorbell, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__device__ __forceinline__ bool odl3_wait(uint64_t *flag, uint64_t seq, int *err,
                                          int *abort_flag, uint64_t timeout_ticks) {
    if (__hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) >= seq)
        return true;
    if (__hip_atomic_load(abort_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)) {
        __hip_atomic_store(err, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        return false;
    }
    /* Fast path (~50 us): tight poll, zero wall_clock64 / abort traffic */
    for (int i = 0; i < 1024; i++) {
        __builtin_amdgcn_s_sleep(2);
        if (__hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) >= seq)
            return true;
    }
    /* Slow path: check abort_flag + real wall-clock timeout with progressive backoff */
    uint64_t t0 = wall_clock64();
    uint64_t iters = 0;
    for (;;) {
        if (__hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) >= seq)
            return true;
        if (__hip_atomic_load(abort_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)) {
            __hip_atomic_store(err, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            return false;
        }
        if ((iters & 63ull) == 0 && (wall_clock64() - t0) >= timeout_ticks) {
            __hip_atomic_store(err, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            __hip_atomic_store(abort_flag, 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            return false;
        }
        iters++;
        if (iters < 4096) __builtin_amdgcn_s_sleep(2);
        else if (iters < 32768) __builtin_amdgcn_s_sleep(16);
        else __builtin_amdgcn_s_sleep(64);
    }
}

template <int DT> __device__ __forceinline__ float odl3_load(const void *p, uint32_t i) {
    if (DT == 0 || DT == 3) return __bfloat162float(((const __hip_bfloat16 *)p)[i]);
    if (DT == 1) return __half2float(((const __half *)p)[i]);
    return ((const float *)p)[i];
}

/* own contribution, exactly as the peers see it on the wire */
template <int DT> __device__ __forceinline__ float odl3_own(const void *src, uint32_t i) {
    if (DT == 3) return __bfloat162float(__float2bfloat16(((const float *)src)[i]));
    return odl3_load<DT>(src, i);
}

/* thread 0 waits for every peer's message of this round, then all threads sum the N contributions
 * in canonical rank order into dst (in place allowed: each element is read before it is written) */
template <int DT>
__global__ void odl3_wait_sum_kernel(void *dst, const void *src, struct odl3_srcs rs, int world,
                                     uint32_t n, uint64_t *flags, int npeers, uint64_t seq,
                                     int *err, int *abort_flag, uint64_t timeout_ticks) {
    __shared__ int s_abort;
    if (threadIdx.x == 0) {
        int ok = 1;
        for (int p = 0; p < npeers; p++)
            if (!odl3_wait(flags + p * (ODL3_NSLOTS * 8), seq, err, abort_flag, timeout_ticks)) { ok = 0; break; }
        s_abort = !ok;
    }
    __syncthreads();
    if (s_abort) return;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        float acc = 0.0f;
        for (int r = 0; r < world; r++)
            acc += rs.p[r] ? odl3_load<DT>(rs.p[r], i) : odl3_own<DT>(src, i);
        if (DT == 3)      ((float *)dst)[i] = __bfloat162float(__float2bfloat16(acc));
        else if (DT == 0) ((__hip_bfloat16 *)dst)[i] = __float2bfloat16(acc);
        else if (DT == 1) ((__half *)dst)[i] = __float2half(acc);
        else              ((float *)dst)[i] = acc;
    }
}

/* ======================================================================================
 * Big (prefill-sized) path: mesh reduce-scatter + all-gather, fp32 in/out over a bf16 wire
 *
 * Self-healing chunked transport on stream ODL3_BIG_SID (default 244):
 *   - Every DATA message is ODL3_BIG_HDR + <= 1 MiB payload, carrying (op, phase, chunk,
 *     nchunks, n, payload_len). Every NACK message carries (op, phase, missing_mask).
 *   - big_send_main is the SOLE sender on stream 244 (no concurrent TX on one stream).
 *     big_recv_main posts outbound NACKs (tx_nack) and inbound resend requests (rx_nack)
 *     into tiny mutex-guarded mailboxes (20 ns critical section, never held across I/O).
 *   - Both bsend_[2] and bown_[2] are double-buffered by op parity (op & 1).
 *     * Phase-0 NACK for op k is honored iff k == rs_sent: bsend_[k & 1] cannot be
 *       overwritten until stage(k + 2), which requires final(k + 1) -> peer's ag(k + 1)
 *       -> peer receiving our rs(k + 1), impossible while rs_sent == k.
 *     * Phase-1 NACK for op k is honored iff k == ag_sent: bown_[k & 1] cannot be
 *       overwritten until reduce(k + 2), which requires peer's rs(k + 2) -> peer's
 *       final(k + 1) -> peer receiving our ag(k + 1), impossible while ag_sent == k.
 *   - Receive buffers (p->brs, p->bag) allow phase 0 of op k+1 to land in p->brs while
 *     a lost chunk of phase 1 of op k is still being recovered in p->bag (and vice versa
 *     for ag(k) landing in p->bag while rs(k) recovers in p->brs): in both cases the peer
 *     could only transmit the later phase after we completed reading the earlier buffer.
 * ====================================================================================== */
struct odl3_big_shared {
    uint64_t door_rs;                          /* last op whose bf16 tensor is staged */
    uint64_t door_ag;                          /* last op whose reduced own shard is in bown */
    uint64_t n[2];                             /* elements of op, by parity */
    uint64_t pad[4];
    uint64_t rs_flag[ODL3_MAX_PEERS * 8];      /* [pidx * 8]: last op whose shard from pidx landed */
    uint64_t ag_flag[ODL3_MAX_PEERS * 8];
};

static int big_req_, big_on_;
static uint64_t big_max_n_ = 2048ull * 5120ull;   /* ODL3_BIG_MAX_ELEMS */
static uint64_t big_shard_max_;
static char *bsend_[2], *bsend_dev_[2];           /* staged bf16 tensor, double-buffered by op parity */
static char *bown_[2], *bown_dev_[2];             /* our reduced shard, by op parity */
static struct odl3_big_shared *bsh_, *bsh_dev_;
static uint64_t big_seq_;
static uint8_t big_sid_ = 244;

__host__ __device__ static inline void odl3_shard(uint64_t n, int world, int r, uint64_t *off, uint64_t *len) {
    uint64_t per = ((n + (uint64_t)world - 1) / (uint64_t)world + 63ull) & ~63ull;
    uint64_t o = per * (uint64_t)r, e;
    if (o > n) o = n;
    e = o + per;
    if (e > n) e = n;
    *off = o; *len = e - o;
}

static inline uint64_t big_full_mask(uint32_t nchunks) {
    return (nchunks >= 64u) ? ~0ull : ((1ull << nchunks) - 1ull);
}

static inline uint32_t big_num_chunks(uint64_t total_bytes) {
    return total_bytes ? (uint32_t)((total_bytes + ODL3_BIG_MSG - 1ull) / ODL3_BIG_MSG) : 1u;
}

static void big_post_nack(struct odl3_peer *p, struct odl3_big_nack_slot *slots,
                          uint64_t op, uint32_t phase, uint64_t mask, int is_gap) {
    pthread_mutex_lock(&p->bnack_mu);
    struct odl3_big_nack_slot *s = &slots[phase & 1u];
    if (s->pending && s->op == op) {
        s->mask |= mask;
        s->is_gap |= is_gap;
    } else if (!s->pending || op >= s->op) {
        s->pending = 1;
        s->is_gap = is_gap;
        s->op = op;
        s->mask = mask;
    }
    __atomic_store_n(&p->bnack_flag, 1, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&p->bnack_mu);
}

static int big_send_raw(struct odl3_peer *p, uint8_t bsid, const void *buf, uint32_t len) {
    uint64_t t0 = now_ns();
    for (;;) {
        if (is_aborted()) return -1;
        int ret = odl_tb5_stream_send(p->bh, bsid, big_sid_, buf, len);
        if (ret == 0) return 0;
        if (ret != -EINTR && ret != -EAGAIN) {
            if (!progress_exit_)
                fprintf(stderr, "odl_ar3: big send to rank %d failed: %d\n", p->rank, ret);
            latch_fatal_error();
            return -1;
        }
        if (now_ns() - t0 > 5000000000ull) {
            if (!progress_exit_)
                fprintf(stderr, "odl_ar3: big send to rank %d starved\n", p->rank);
            latch_fatal_error();
            return -1;
        }
        usleep(50);
    }
}

static int big_send_chunk(struct odl3_peer *p, uint8_t bsid, uint64_t op, uint32_t phase, uint64_t n,
                          uint32_t chunk, uint32_t nchunks, const char *base_buf,
                          uint64_t total_bytes, int is_resend) {
    uint64_t chunk_off = (uint64_t)chunk * ODL3_BIG_MSG;
    uint32_t plen = 0;
    if (total_bytes > chunk_off) {
        uint64_t rem = total_bytes - chunk_off;
        plen = rem > ODL3_BIG_MSG ? ODL3_BIG_MSG : (uint32_t)rem;
    }
    if (!is_resend && big_test_drop_) {
        uint64_t seq = __atomic_add_fetch(&big_tx_seq_, 1, __ATOMIC_RELAXED);
        if (seq % big_test_drop_ == 0) return 0;   /* simulated drop for recovery testing */
    }
    struct odl3_big_msg_hdr h;
    memset(&h, 0, sizeof h);
    h.magic = ODL3_BIG_MAGIC;
    h.type = ODL3_BIG_DATA;
    h.op = op;
    h.n = n;
    h.mask = 0;
    h.phase = phase;
    h.chunk = chunk;
    h.nchunks = nchunks;
    h.payload_len = plen;
    memcpy(p->btx_buf, &h, sizeof h);
    if (plen) memcpy(p->btx_buf + ODL3_BIG_HDR, base_buf + chunk_off, plen);
    return big_send_raw(p, bsid, p->btx_buf, ODL3_BIG_HDR + plen);
}

static int big_send_nack(struct odl3_peer *p, uint8_t bsid, uint64_t op, uint32_t phase, uint64_t mask, int is_gap) {
    struct odl3_big_msg_hdr h;
    memset(&h, 0, sizeof h);
    h.magic = ODL3_BIG_MAGIC;
    h.type = ODL3_BIG_NACK;
    h.op = op;
    h.n = 0;
    h.mask = mask;
    h.phase = phase;
    h.chunk = is_gap ? 1u : 0u;
    h.nchunks = 0;
    h.payload_len = 0;
    uint64_t k = __atomic_add_fetch(&st_big_nacks_, 1, __ATOMIC_RELAXED);
    if (!big_test_drop_ && (k <= 5 || (k % 100) == 0)) {
        fprintf(stderr, "odl_ar3: rank%d big NACK -> rank %d (op %llu phase %u mask 0x%llx; total %llu)\n",
                my_rank_, p->rank, (unsigned long long)op, phase,
                (unsigned long long)mask, (unsigned long long)k);
    }
    return big_send_raw(p, bsid, &h, sizeof h);
}

static int service_big_nacks(struct odl3_peer *p, uint8_t bsid,
                             uint64_t rs_sent, uint64_t rs_n, uint32_t rs_chunks_sent, uint64_t rs_start_ns,
                             uint64_t ag_sent, uint64_t ag_n, uint32_t ag_chunks_sent, uint64_t ag_start_ns) {
    struct odl3_big_nack_slot tx[2], rx[2];
    pthread_mutex_lock(&p->bnack_mu);
    __atomic_store_n(&p->bnack_flag, 0, __ATOMIC_RELEASE);
    for (int ph = 0; ph < 2; ph++) {
        tx[ph] = p->tx_nack[ph];
        rx[ph] = p->rx_nack[ph];
        p->tx_nack[ph].pending = 0;
        p->rx_nack[ph].pending = 0;
    }
    pthread_mutex_unlock(&p->bnack_mu);

    for (int ph = 0; ph < 2; ph++) {
        if (tx[ph].pending && tx[ph].mask) {
            if (big_send_nack(p, bsid, tx[ph].op, (uint32_t)ph, tx[ph].mask, tx[ph].is_gap) < 0)
                return -1;
        }
    }

    uint64_t fresh_guard = big_nack_ns_ / 2;
    if (fresh_guard > 10000000ull) fresh_guard = 10000000ull;

    /* Inbound NACK for phase 0 (reduce-scatter): bsend_[op & 1] is provably intact iff op == rs_sent */
    if (rx[0].pending && rx[0].op == rs_sent && rs_chunks_sent > 0) {
        if (!(rx[0].mask == ~0ull && !rx[0].is_gap && (now_ns() - rs_start_ns) < fresh_guard)) {
            uint64_t off, len;
            odl3_shard(rs_n, world_, p->rank, &off, &len);
            uint64_t total_bytes = len * 2;
            uint32_t nchunks = big_num_chunks(total_bytes);
            uint32_t lim = rs_chunks_sent < nchunks ? rs_chunks_sent : nchunks;
            for (uint32_t c = 0; c < lim; c++) {
                if (rx[0].mask & (1ull << c)) {
                    __atomic_add_fetch(&st_big_resends_, 1, __ATOMIC_RELAXED);
                    if (big_send_chunk(p, bsid, rs_sent, 0, rs_n, c, nchunks,
                                       bsend_[rs_sent & 1] + off * 2, total_bytes, 1) < 0)
                        return -1;
                }
            }
        }
    }

    /* Inbound NACK for phase 1 (all-gather): bown_[op & 1] is provably intact iff op == ag_sent */
    if (rx[1].pending && rx[1].op == ag_sent && ag_chunks_sent > 0) {
        if (!(rx[1].mask == ~0ull && !rx[1].is_gap && (now_ns() - ag_start_ns) < fresh_guard)) {
            uint64_t moff, mlen;
            odl3_shard(ag_n, world_, my_rank_, &moff, &mlen);
            uint64_t total_bytes = mlen * 2;
            uint32_t nchunks = big_num_chunks(total_bytes);
            uint32_t lim = ag_chunks_sent < nchunks ? ag_chunks_sent : nchunks;
            for (uint32_t c = 0; c < lim; c++) {
                if (rx[1].mask & (1ull << c)) {
                    __atomic_add_fetch(&st_big_resends_, 1, __ATOMIC_RELAXED);
                    if (big_send_chunk(p, bsid, ag_sent, 1, ag_n, c, nchunks,
                                       bown_[ag_sent & 1], total_bytes, 1) < 0)
                        return -1;
                }
            }
        }
    }
    return 0;
}

struct big_arg { struct odl3_peer *p; int pidx; };
static struct big_arg bargs_[ODL3_MAX_PEERS];

static void *big_send_main(void *arg) {
    struct odl3_peer *p = ((struct big_arg *)arg)->p;
    uint8_t bsid = p->bsid;
    uint64_t rs_sent = 0, rs_n = 0, rs_start_ns = 0;
    uint32_t rs_chunks_sent = 0;
    uint64_t ag_sent = 0, ag_n = 0, ag_start_ns = 0;
    uint32_t ag_chunks_sent = 0;
    uint64_t last_act = now_ns();

    while (!is_aborted()) {
        if (__atomic_load_n(&p->bnack_flag, __ATOMIC_ACQUIRE)) {
            if (service_big_nacks(p, bsid, rs_sent, rs_n, rs_chunks_sent, rs_start_ns,
                                  ag_sent, ag_n, ag_chunks_sent, ag_start_ns) < 0)
                break;
            last_act = now_ns();
        }

        /* Priority: finish ag(rs_sent) before starting rs(rs_sent + 1) so rs_sent - ag_sent <= 1 */
        if (ag_sent < rs_sent) {
            if (__atomic_load_n(&bsh_->door_ag, __ATOMIC_ACQUIRE) >= rs_sent) {
                uint64_t op = rs_sent;
                uint64_t n = rs_n;
                uint64_t moff, mlen;
                odl3_shard(n, world_, my_rank_, &moff, &mlen);
                uint64_t total_bytes = mlen * 2;
                uint32_t nchunks = big_num_chunks(total_bytes);
                ag_sent = op;
                ag_n = n;
                ag_chunks_sent = 0;
                ag_start_ns = now_ns();
                int fail = 0;
                for (uint32_t c = 0; c < nchunks; c++) {
                    if (big_send_chunk(p, bsid, op, 1, n, c, nchunks, bown_[op & 1], total_bytes, 0) < 0) {
                        fail = 1; break;
                    }
                    ag_chunks_sent = c + 1;
                    if (__atomic_load_n(&p->bnack_flag, __ATOMIC_ACQUIRE)) {
                        if (service_big_nacks(p, bsid, rs_sent, rs_n, rs_chunks_sent, rs_start_ns,
                                              ag_sent, ag_n, ag_chunks_sent, ag_start_ns) < 0) {
                            fail = 1; break;
                        }
                    }
                }
                if (fail) break;
                last_act = now_ns();
                continue;
            }
            usleep(10);
            continue;
        }

        /* ag_sent == rs_sent: check if GPU staged the next collective */
        if (__atomic_load_n(&bsh_->door_rs, __ATOMIC_ACQUIRE) > rs_sent) {
            uint64_t op = rs_sent + 1;
            uint64_t n = __atomic_load_n(&bsh_->n[op & 1], __ATOMIC_ACQUIRE);
            uint64_t off, len;
            odl3_shard(n, world_, p->rank, &off, &len);
            uint64_t total_bytes = len * 2;
            uint32_t nchunks = big_num_chunks(total_bytes);
            rs_sent = op;
            rs_n = n;
            rs_chunks_sent = 0;
            rs_start_ns = now_ns();
            int fail = 0;
            for (uint32_t c = 0; c < nchunks; c++) {
                if (big_send_chunk(p, bsid, op, 0, n, c, nchunks, bsend_[op & 1] + off * 2, total_bytes, 0) < 0) {
                    fail = 1; break;
                }
                rs_chunks_sent = c + 1;
                if (__atomic_load_n(&p->bnack_flag, __ATOMIC_ACQUIRE)) {
                    if (service_big_nacks(p, bsid, rs_sent, rs_n, rs_chunks_sent, rs_start_ns,
                                          ag_sent, ag_n, ag_chunks_sent, ag_start_ns) < 0) {
                        fail = 1; break;
                    }
                }
            }
            if (fail) break;
            last_act = now_ns();
            continue;
        }

        usleep((now_ns() - last_act > hot_ns_) ? 200 : 10);
    }
    return NULL;
}

struct big_rx_phase {
    uint64_t n;
    uint64_t got_mask;
    uint64_t nacked_mask;
    uint32_t nchunks;
};

static void *big_recv_main(void *arg) {
    struct odl3_peer *p = ((struct big_arg *)arg)->p;
    int pidx = ((struct big_arg *)arg)->pidx;
    uint8_t bsid = p->bsid;
    uint64_t rx_rs_op = 1, rx_ag_op = 1;
    struct big_rx_phase rs, ag;
    memset(&rs, 0, sizeof rs);
    memset(&ag, 0, sizeof ag);
    uint64_t rs_wait_since = 0, rs_last_rx = 0, rs_last_nack = 0;
    uint64_t ag_wait_since = 0, ag_last_rx = 0, ag_last_nack = 0;

    while (!is_aborted()) {
        uint64_t drs = __atomic_load_n(&bsh_->door_rs, __ATOMIC_ACQUIRE);
        uint64_t dag = __atomic_load_n(&bsh_->door_ag, __ATOMIC_ACQUIRE);
        int active = (rs.got_mask != 0) || (ag.got_mask != 0) || (drs >= rx_rs_op) || (dag >= rx_ag_op);
        int wret = odl_tb5_stream_wait_rx(p->bh, bsid, active ? 5u : 10u);

        if (wret == 0) {
            uint8_t src = 0;
            uint32_t got = 0;
            int rret = odl_tb5_stream_recv(p->bh, bsid, p->brx_buf, ODL3_BIG_BUF, &src, &got);
            if (rret == -EINTR || rret == -EAGAIN) continue;
            if (rret == -ESHUTDOWN && progress_exit_) break;
            if (rret < 0) {
                if (!progress_exit_)
                    fprintf(stderr, "odl_ar3: big recv from rank %d failed: %d\n", p->rank, rret);
                latch_fatal_error();
                break;
            }
            if (src != big_sid_ || got < sizeof(struct odl3_big_msg_hdr)) {
                fprintf(stderr, "odl_ar3: malformed big msg from rank %d (src %u, %u bytes)\n",
                        p->rank, src, got);
                latch_fatal_error();
                break;
            }
            struct odl3_big_msg_hdr h;
            memcpy(&h, p->brx_buf, sizeof h);
            if (h.magic != ODL3_BIG_MAGIC || h.phase > 1u || h.op == 0) {
                fprintf(stderr, "odl_ar3: corrupt big header from rank %d (magic 0x%x op %llu phase %u)\n",
                        p->rank, h.magic, (unsigned long long)h.op, h.phase);
                latch_fatal_error();
                break;
            }
            uint64_t now = now_ns();
            if (h.type == ODL3_BIG_NACK) {
                if (h.mask) big_post_nack(p, p->rx_nack, h.op, h.phase, h.mask, h.chunk != 0);
            } else if (h.type == ODL3_BIG_DATA) {
                if (h.n == 0 || h.n > big_max_n_ || h.nchunks == 0 || h.nchunks > ODL3_BIG_MAX_CHUNKS ||
                    h.chunk >= h.nchunks || got != ODL3_BIG_HDR + h.payload_len) {
                    fprintf(stderr, "odl_ar3: bad big data hdr from rank %d (op %llu ph %u n %llu c %u/%u plen %u got %u)\n",
                            p->rank, (unsigned long long)h.op, h.phase, (unsigned long long)h.n,
                            h.chunk, h.nchunks, h.payload_len, got);
                    latch_fatal_error();
                    break;
                }
                uint64_t off, len;
                odl3_shard(h.n, world_, h.phase == 0 ? my_rank_ : p->rank, &off, &len);
                uint64_t total_bytes = len * 2;
                uint32_t exp_nchunks = big_num_chunks(total_bytes);
                uint64_t chunk_off = (uint64_t)h.chunk * ODL3_BIG_MSG;
                uint32_t exp_plen = 0;
                if (total_bytes > chunk_off) {
                    uint64_t rem = total_bytes - chunk_off;
                    exp_plen = rem > ODL3_BIG_MSG ? ODL3_BIG_MSG : (uint32_t)rem;
                }
                if (h.nchunks != exp_nchunks || h.payload_len != exp_plen) {
                    fprintf(stderr, "odl_ar3: big chunk geometry mismatch from rank %d (op %llu ph %u c %u/%u vs %u, plen %u vs %u)\n",
                            p->rank, (unsigned long long)h.op, h.phase, h.chunk, h.nchunks, exp_nchunks, h.payload_len, exp_plen);
                    latch_fatal_error();
                    break;
                }

                if (h.phase == 0) {
                    /* Cross-op gap detection: peer sent rs(op) so peer already finished sending ag(op - 1) */
                    if (h.op == rx_ag_op + 1) {
                        uint64_t miss = ag.nchunks ? (big_full_mask(ag.nchunks) & ~ag.got_mask) : ~0ull;
                        uint64_t todo = miss & ~ag.nacked_mask;
                        if (todo) {
                            __atomic_add_fetch(&st_big_gaps_, 1, __ATOMIC_RELAXED);
                            big_post_nack(p, p->tx_nack, rx_ag_op, 1, todo, 1);
                            ag.nacked_mask |= todo;
                            ag_last_nack = now;
                        }
                    }
                    if (h.op < rx_rs_op) {
                        __atomic_add_fetch(&st_big_dups_, 1, __ATOMIC_RELAXED);
                    } else if (h.op > rx_rs_op) {
                        fprintf(stderr, "odl_ar3: big rs op %llu from rank %d while expecting %llu\n",
                                (unsigned long long)h.op, p->rank, (unsigned long long)rx_rs_op);
                        latch_fatal_error();
                        break;
                    } else {
                        if (rs.nchunks == 0) {
                            rs.n = h.n;
                            rs.nchunks = h.nchunks;
                        } else if (h.n != rs.n || h.nchunks != rs.nchunks) {
                            fprintf(stderr, "odl_ar3: big rs size mismatch from rank %d (op %llu)\n",
                                    p->rank, (unsigned long long)h.op);
                            latch_fatal_error();
                            break;
                        }
                        uint64_t bit = 1ull << h.chunk;
                        if (rs.got_mask & bit) {
                            __atomic_add_fetch(&st_big_dups_, 1, __ATOMIC_RELAXED);
                        } else {
                            if (h.payload_len)
                                memcpy(p->brs + chunk_off, p->brx_buf + ODL3_BIG_HDR, h.payload_len);
                            rs.got_mask |= bit;
                            rs_last_rx = now;
                            if (rs.got_mask == big_full_mask(rs.nchunks)) {
                                __atomic_store_n(&bsh_->rs_flag[pidx * 8], rx_rs_op, __ATOMIC_RELEASE);
                                rx_rs_op++;
                                memset(&rs, 0, sizeof rs);
                                rs_wait_since = rs_last_rx = rs_last_nack = 0;
                            } else {
                                uint64_t gap = ((1ull << h.chunk) - 1ull) & ~rs.got_mask;
                                uint64_t todo = gap & ~rs.nacked_mask;
                                if (todo) {
                                    __atomic_add_fetch(&st_big_gaps_, 1, __ATOMIC_RELAXED);
                                    big_post_nack(p, p->tx_nack, rx_rs_op, 0, todo, 1);
                                    rs.nacked_mask |= todo;
                                    rs_last_nack = now;
                                }
                            }
                        }
                    }
                } else {
                    /* Cross-phase gap detection: peer sent ag(op) so peer already finished sending rs(op) */
                    if (h.op == rx_rs_op) {
                        uint64_t miss = rs.nchunks ? (big_full_mask(rs.nchunks) & ~rs.got_mask) : ~0ull;
                        uint64_t todo = miss & ~rs.nacked_mask;
                        if (todo) {
                            __atomic_add_fetch(&st_big_gaps_, 1, __ATOMIC_RELAXED);
                            big_post_nack(p, p->tx_nack, rx_rs_op, 0, todo, 1);
                            rs.nacked_mask |= todo;
                            rs_last_nack = now;
                        }
                    }
                    if (h.op < rx_ag_op) {
                        __atomic_add_fetch(&st_big_dups_, 1, __ATOMIC_RELAXED);
                    } else if (h.op > rx_ag_op) {
                        fprintf(stderr, "odl_ar3: big ag op %llu from rank %d while expecting %llu\n",
                                (unsigned long long)h.op, p->rank, (unsigned long long)rx_ag_op);
                        latch_fatal_error();
                        break;
                    } else {
                        if (ag.nchunks == 0) {
                            ag.n = h.n;
                            ag.nchunks = h.nchunks;
                        } else if (h.n != ag.n || h.nchunks != ag.nchunks) {
                            fprintf(stderr, "odl_ar3: big ag size mismatch from rank %d (op %llu)\n",
                                    p->rank, (unsigned long long)h.op);
                            latch_fatal_error();
                            break;
                        }
                        uint64_t bit = 1ull << h.chunk;
                        if (ag.got_mask & bit) {
                            __atomic_add_fetch(&st_big_dups_, 1, __ATOMIC_RELAXED);
                        } else {
                            if (h.payload_len)
                                memcpy(p->bag + chunk_off, p->brx_buf + ODL3_BIG_HDR, h.payload_len);
                            ag.got_mask |= bit;
                            ag_last_rx = now;
                            if (ag.got_mask == big_full_mask(ag.nchunks)) {
                                __atomic_store_n(&bsh_->ag_flag[pidx * 8], rx_ag_op, __ATOMIC_RELEASE);
                                rx_ag_op++;
                                memset(&ag, 0, sizeof ag);
                                ag_wait_since = ag_last_rx = ag_last_nack = 0;
                            } else {
                                uint64_t gap = ((1ull << h.chunk) - 1ull) & ~ag.got_mask;
                                uint64_t todo = gap & ~ag.nacked_mask;
                                if (todo) {
                                    __atomic_add_fetch(&st_big_gaps_, 1, __ATOMIC_RELAXED);
                                    big_post_nack(p, p->tx_nack, rx_ag_op, 1, todo, 1);
                                    ag.nacked_mask |= todo;
                                    ag_last_nack = now;
                                }
                            }
                        }
                    }
                }
            } else {
                fprintf(stderr, "odl_ar3: unknown big msg type %u from rank %d\n", h.type, p->rank);
                latch_fatal_error();
                break;
            }
        } else if (wret == -ESHUTDOWN && progress_exit_) {
            break;
        } else if (wret != -ETIMEDOUT && wret != -EINTR) {
            if (!progress_exit_)
                fprintf(stderr, "odl_ar3: big wait_rx from rank %d failed: %d\n", p->rank, wret);
            latch_fatal_error();
            break;
        }

        /* Timeout NACK check (recovers trailing/single-chunk/bidirectional/lost-NACK drops) */
        uint64_t now = now_ns();
        drs = __atomic_load_n(&bsh_->door_rs, __ATOMIC_ACQUIRE);
        dag = __atomic_load_n(&bsh_->door_ag, __ATOMIC_ACQUIRE);

        int rs_partial = (rs.got_mask != 0);
        if (rs_partial || drs >= rx_rs_op) {
            if (!rs_wait_since) rs_wait_since = now;
            uint64_t thr = rs_partial ? big_partial_ns_ : big_nack_ns_;
            uint64_t ref = rs_last_rx > rs_wait_since ? rs_last_rx : rs_wait_since;
            uint64_t since = rs_last_nack > ref ? rs_last_nack : ref;
            if (now - since >= thr) {
                uint64_t miss = rs.nchunks ? (big_full_mask(rs.nchunks) & ~rs.got_mask) : ~0ull;
                if (miss) {
                    big_post_nack(p, p->tx_nack, rx_rs_op, 0, miss, 0);
                    rs_last_nack = now;
                }
            }
        } else {
            rs_wait_since = 0;
        }

        int ag_partial = (ag.got_mask != 0);
        if (ag_partial || dag >= rx_ag_op) {
            if (!ag_wait_since) ag_wait_since = now;
            uint64_t thr = ag_partial ? big_partial_ns_ : big_nack_ns_;
            uint64_t ref = ag_last_rx > ag_wait_since ? ag_last_rx : ag_wait_since;
            uint64_t since = ag_last_nack > ref ? ag_last_nack : ref;
            if (now - since >= thr) {
                uint64_t miss = ag.nchunks ? (big_full_mask(ag.nchunks) & ~ag.got_mask) : ~0ull;
                if (miss) {
                    big_post_nack(p, p->tx_nack, rx_ag_op, 1, miss, 0);
                    ag_last_nack = now;
                }
            }
        } else {
            ag_wait_since = 0;
        }
    }
    return NULL;
}

__global__ void odl3_big_stage_kernel(__hip_bfloat16 *__restrict__ out, const float *__restrict__ src,
                                      uint64_t n, int *abort_flag) {
    if (__hip_atomic_load(abort_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)) return;
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x)
        out[i] = __float2bfloat16(src[i]);
    __threadfence_system();
}

__global__ void odl3_big_door_kernel(uint64_t *door, uint64_t *nslot, uint64_t n, uint64_t op, int *abort_flag) {
    if (__hip_atomic_load(abort_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)) return;
    __threadfence_system();
    if (nslot) __hip_atomic_store(nslot, n, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    __hip_atomic_store(door, op, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

/* 1-wave wait kernel: spins on peer flags using 1 lane (1/40th of 1 CU) instead of 120 blocks
 * across all 40 CUs, leaving 99.7% of the GPU free for concurrent compute on another HIP stream. */
__global__ void odl3_big_wait_kernel(uint64_t *flags, int npeers, uint64_t op,
                                     int *err, int *abort_flag, uint64_t timeout_ticks) {
    if (threadIdx.x == 0) {
        for (int p = 0; p < npeers; p++)
            if (!odl3_wait(flags + p * 8, op, err, abort_flag, timeout_ticks))
                return;
        __threadfence_system();
    }
}

/* own shard: canonical-order sum of every rank's bf16 contribution -> bf16 bown + fp32 dst */
__global__ void odl3_big_reduce_kernel(float *dst, const float *src, __hip_bfloat16 *bown, struct odl3_srcs rs,
                                       int world, uint64_t off, uint64_t len, int *abort_flag) {
    if (__hip_atomic_load(abort_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)) return;
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < len; i += (uint64_t)gridDim.x * blockDim.x) {
        float acc = 0.0f;
        for (int r = 0; r < world; r++)
            acc += rs.p[r] ? __bfloat162float(((const __hip_bfloat16 *)rs.p[r])[i])
                           : __bfloat162float(__float2bfloat16(src[off + i]));
        __hip_bfloat16 v = __float2bfloat16(acc);
        bown[i] = v;
        dst[off + i] = __bfloat162float(v);
    }
    __threadfence_system();
}

struct odl3_big_ag { const __hip_bfloat16 *p[ODL3_MAX_PEERS]; uint64_t off[ODL3_MAX_PEERS], len[ODL3_MAX_PEERS]; };

__global__ void odl3_big_final_kernel(float *dst, struct odl3_big_ag ag, int npeers, int *abort_flag) {
    if (__hip_atomic_load(abort_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)) return;
    for (int p = 0; p < npeers; p++)
        for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < ag.len[p]; i += (uint64_t)gridDim.x * blockDim.x)
            dst[ag.off[p] + i] = __bfloat162float(ag.p[p][i]);
}

static int odl3_big_open_dev(struct odl3_peer *p) {
    if (odl_tb5_open(&p->bh, p->dev) < 0) { fprintf(stderr, "odl_ar3: big open dev %d failed\n", p->dev); return -1; }
    uint8_t got = 0;
    int ret = odl_tb5_stream_open(p->bh, big_sid_, &got);
    if (ret < 0 || got != big_sid_) { fprintf(stderr, "odl_ar3: dev %d big stream_open(%u) failed: %d\n", p->dev, big_sid_, ret); return -1; }
    p->bsid = got;
    if (hipHostMalloc((void **)&p->brs, big_shard_max_ * 2, hipHostMallocDefault) != hipSuccess ||
        hipHostMalloc((void **)&p->bag, big_shard_max_ * 2, hipHostMallocDefault) != hipSuccess ||
        hipHostGetDevicePointer((void **)&p->brs_dev, p->brs, 0) != hipSuccess ||
        hipHostGetDevicePointer((void **)&p->bag_dev, p->bag, 0) != hipSuccess)
        { fprintf(stderr, "odl_ar3: big pinned receive buffers failed\n"); return -1; }
    if (posix_memalign((void **)&p->btx_buf, 64, ODL3_BIG_BUF) != 0 ||
        posix_memalign((void **)&p->brx_buf, 64, ODL3_BIG_BUF) != 0)
        { fprintf(stderr, "odl_ar3: big staging buffers failed\n"); return -1; }
    if (pthread_mutex_init(&p->bnack_mu, NULL) != 0)
        { fprintf(stderr, "odl_ar3: big mutex init failed\n"); return -1; }
    p->bnack_mu_init = 1;
    p->bnack_flag = 0;
    memset(p->tx_nack, 0, sizeof p->tx_nack);
    memset(p->rx_nack, 0, sizeof p->rx_nack);
    return 0;
}

static int odl3_big_alloc(void) {
    uint64_t off, len;
    odl3_shard(big_max_n_, world_, 0, &off, &len);
    big_shard_max_ = len;
    uint64_t max_chunks = big_num_chunks(big_shard_max_ * 2);
    if (max_chunks > ODL3_BIG_MAX_CHUNKS) {
        fprintf(stderr, "odl_ar3: big shard %llu bytes exceeds %u chunk limit\n",
                (unsigned long long)(big_shard_max_ * 2), ODL3_BIG_MAX_CHUNKS);
        return -1;
    }
    if (hipHostMalloc((void **)&bsend_[0], big_max_n_ * 2, hipHostMallocDefault) != hipSuccess ||
        hipHostMalloc((void **)&bsend_[1], big_max_n_ * 2, hipHostMallocDefault) != hipSuccess ||
        hipHostMalloc((void **)&bown_[0], big_shard_max_ * 2, hipHostMallocDefault) != hipSuccess ||
        hipHostMalloc((void **)&bown_[1], big_shard_max_ * 2, hipHostMallocDefault) != hipSuccess ||
        hipHostMalloc((void **)&bsh_, sizeof *bsh_, hipHostMallocDefault) != hipSuccess ||
        hipHostGetDevicePointer((void **)&bsend_dev_[0], bsend_[0], 0) != hipSuccess ||
        hipHostGetDevicePointer((void **)&bsend_dev_[1], bsend_[1], 0) != hipSuccess ||
        hipHostGetDevicePointer((void **)&bown_dev_[0], bown_[0], 0) != hipSuccess ||
        hipHostGetDevicePointer((void **)&bown_dev_[1], bown_[1], 0) != hipSuccess ||
        hipHostGetDevicePointer((void **)&bsh_dev_, (void *)bsh_, 0) != hipSuccess)
        { fprintf(stderr, "odl_ar3: big pinned buffers failed\n"); return -1; }
    memset(bsh_, 0, sizeof *bsh_);
    return 0;
}

extern "C" {
int odl3_big_ready(void) { return big_on_; }
uint64_t odl3_big_max_elems(void) { return big_on_ ? big_max_n_ : 0; }
}

/* ---- public API ---- */

/* Open every /dev/odl_tb5_N whose link comes up within wait_ms, open stream ODL3_SID on it (nonblocking
 * fd) and allocate the pinned slots. The caller then runs a cross-rank barrier, odl3_handshake(), a
 * second barrier and odl3_start(). Returns the number of usable cables, or < 0 on error. */
extern "C" int odl3_open(int rank, int world, int wait_ms) {
    if (opened_) return ndevs_;
    if (world < 2 || world > ODL3_MAX_RANKS || rank < 0 || rank >= world) {
        fprintf(stderr, "odl_ar3: bad rank %d / world %d\n", rank, world); return -1;
    }
    const char *e;
    if ((e = getenv("ODL3_SID"))) sid_ = (uint8_t)atoi(e);
    if ((e = getenv("ODL3_HOT_US"))) hot_ns_ = (uint64_t)atoll(e) * 1000ull;
    if ((e = getenv("ODL3_NACK_US")) && atoll(e) > 0) nack_ns_ = (uint64_t)atoll(e) * 1000ull;
    if ((e = getenv("ODL3_BIG_NACK_US")) && atoll(e) > 0) big_nack_ns_ = (uint64_t)atoll(e) * 1000ull;
    if ((e = getenv("ODL3_BIG_PARTIAL_US")) && atoll(e) > 0) big_partial_ns_ = (uint64_t)atoll(e) * 1000ull;
    if ((e = getenv("ODL3_WAIT_MS")) && atoll(e) > 0) wait_ms_ = (uint64_t)atoll(e);
    if ((e = getenv("ODL3_TEST_DROP")) && atoll(e) > 0) test_drop_ = (uint64_t)atoll(e);
    if (test_drop_ && (e = getenv("ODL3_TEST_DROP_RANK")) && atoi(e) != rank) test_drop_ = 0;
    if ((e = getenv("ODL3_BIG_TEST_DROP")) && atoll(e) > 0) big_test_drop_ = (uint64_t)atoll(e);
    if (big_test_drop_) {
        const char *dr = getenv("ODL3_BIG_TEST_DROP_RANK");
        if (!dr) dr = getenv("ODL3_TEST_DROP_RANK");
        if (dr && atoi(dr) != rank) big_test_drop_ = 0;
    }
    if ((e = getenv("ODL3_BIG"))) big_req_ = atoi(e) != 0;
    if ((e = getenv("ODL3_BIG_SID"))) big_sid_ = (uint8_t)atoi(e);
    if ((e = getenv("ODL3_BIG_MAX_ELEMS")) && atoll(e) > 0) big_max_n_ = (uint64_t)atoll(e);
    my_rank_ = rank; world_ = world; ndevs_ = 0;

    int cur_dev = 0, wall_khz = 100000;
    if (hipGetDevice(&cur_dev) != hipSuccess) cur_dev = 0;
    if (hipDeviceGetAttribute(&wall_khz, hipDeviceAttributeWallClockRate, cur_dev) != hipSuccess || wall_khz <= 0)
        wall_khz = 100000;
    wait_ticks_ = wait_ms_ * (uint64_t)wall_khz;

    /* candidate devices: ODL3_DEVS="0,1" or every /dev/odl_tb5_N */
    int cand[ODL3_MAX_DEVS], ncand = 0;
    if ((e = getenv("ODL3_DEVS")) && *e) {
        char buf[64]; strncpy(buf, e, sizeof buf - 1); buf[sizeof buf - 1] = 0;
        for (char *t = strtok(buf, ","); t && ncand < ODL3_MAX_DEVS; t = strtok(NULL, ",")) cand[ncand++] = atoi(t);
    } else {
        for (int i = 0; i < ODL3_MAX_DEVS; i++) {
            char path[64]; snprintf(path, sizeof path, "/dev/odl_tb5_%d", i);
            if (access(path, F_OK) == 0) cand[ncand++] = i;
        }
    }
    for (int c = 0; c < ncand; c++) {
        struct odl3_peer *p = &devs_[ndevs_];
        memset(p, 0, sizeof *p);
        p->rank = -1; p->dev = cand[c];
        if (odl_tb5_open(&p->h, p->dev) < 0) { fprintf(stderr, "odl_ar3: open dev %d failed\n", p->dev); continue; }
        if (odl_tb5_wait_peer(p->h, wait_ms) < 0) { fprintf(stderr, "odl_ar3: dev %d link not ready, skipped\n", p->dev); odl_tb5_close(p->h); continue; }
        uint8_t got = 0;
        int ret = odl_tb5_stream_open(p->h, sid_, &got);
        if (ret < 0 || got != sid_) { fprintf(stderr, "odl_ar3: dev %d stream_open(%u) failed: %d\n", p->dev, sid_, ret); odl_tb5_close(p->h); return -1; }
        p->sid = got;
        int fd = odl_tb5_get_fd(p->h);
        if (fcntl(fd, F_SETFL, fcntl(fd, F_GETFL, 0) | O_NONBLOCK) < 0) { perror("odl_ar3: O_NONBLOCK"); return -1; }
        if (hipHostMalloc((void **)&p->recv_buf, ODL3_NSLOTS * ODL3_SLOT, hipHostMallocDefault) != hipSuccess ||
            hipHostGetDevicePointer((void **)&p->recv_buf_dev, p->recv_buf, 0) != hipSuccess)
            { fprintf(stderr, "odl_ar3: pinned receive slots failed\n"); return -1; }
        memset(p->recv_buf, 0, ODL3_NSLOTS * ODL3_SLOT);
        ndevs_++;
    }
    if (ndevs_ < world - 1) { fprintf(stderr, "odl_ar3: %d usable cable(s), need %d\n", ndevs_, world - 1); return -1; }
    if (hipHostMalloc((void **)&send_buf_, ODL3_NSLOTS * ODL3_SLOT, hipHostMallocDefault) != hipSuccess ||
        hipHostMalloc((void **)&shr_, sizeof *shr_, hipHostMallocDefault) != hipSuccess ||
        hipHostGetDevicePointer((void **)&send_buf_dev_, send_buf_, 0) != hipSuccess ||
        hipHostGetDevicePointer((void **)&shr_dev_, (void *)shr_, 0) != hipSuccess)
        { fprintf(stderr, "odl_ar3: pinned send slots failed\n"); return -1; }
    memset(send_buf_, 0, ODL3_NSLOTS * ODL3_SLOT);
    memset(shr_, 0, sizeof *shr_);
    /* big path: its streams must be open on every rank before barrier 1, like the small ones */
    if (big_req_) {
        int ok = odl3_big_alloc() == 0;
        for (int i = 0; ok && i < ndevs_; i++) ok = odl3_big_open_dev(&devs_[i]) == 0;
        big_on_ = ok;
        if (!ok) fprintf(stderr, "odl_ar3: big path unavailable on rank %d\n", rank);
    }
    opened_ = 1;
    return ndevs_;
}

/* Ping every cable with our rank and read each peer's ping back (call between two cross-rank
 * barriers). Builds the rank -> cable map. Returns 0 when world - 1 distinct peers were found. */
extern "C" int odl3_handshake(int timeout_ms) {
    if (!opened_) return -1;
    struct odl3_ping mine = { ODL3_PING_MAGIC, (uint32_t)my_rank_, (uint32_t)world_, ODL3_MAX_BYTES, ODL3_NSLOTS, 0 };
    for (int i = 0; i < ndevs_; i++)
        if (odl_tb5_stream_send(devs_[i].h, devs_[i].sid, sid_, &mine, sizeof mine) != 0)
            fprintf(stderr, "odl_ar3: ping send on dev %d failed\n", devs_[i].dev);
    int found = 0;
    uint64_t t0 = now_ns();
    while (found < world_ - 1 && now_ns() - t0 < (uint64_t)timeout_ms * 1000000ull) {
        for (int i = 0; i < ndevs_; i++) {
            if (devs_[i].rank >= 0) continue;
            struct odl3_ping theirs; uint8_t sidr = 0; uint32_t alen = 0;
            int r = odl_tb5_stream_recv(devs_[i].h, devs_[i].sid, &theirs, sizeof theirs, &sidr, &alen);
            if (r == -EAGAIN || r == -EINTR) continue;
            if (r < 0) { fprintf(stderr, "odl_ar3: ping recv on dev %d failed: %d\n", devs_[i].dev, r); return -1; }
            if (alen != sizeof theirs || sidr != sid_ || theirs.magic != ODL3_PING_MAGIC ||
                theirs.world != (uint32_t)world_ || theirs.max_bytes != ODL3_MAX_BYTES ||
                theirs.nslots != ODL3_NSLOTS || theirs.rank >= (uint32_t)world_ || theirs.rank == (uint32_t)my_rank_) {
                fprintf(stderr, "odl_ar3: bad ping on dev %d (len %u rank %u world %u)\n",
                        devs_[i].dev, alen, theirs.rank, theirs.world);
                return -1;
            }
            if (peer_of_rank_[theirs.rank]) { fprintf(stderr, "odl_ar3: rank %u reachable on two cables\n", theirs.rank); return -1; }
            devs_[i].rank = (int)theirs.rank;
            peer_of_rank_[theirs.rank] = &devs_[i];
            found++;
        }
        if (found < world_ - 1) usleep(100);
    }
    if (found < world_ - 1) { fprintf(stderr, "odl_ar3: handshake found %d of %d peers\n", found, world_ - 1); return -1; }
    return 0;
}

extern "C" int odl3_start(void) {
    if (!opened_) return -1;
    if (inited_) return 0;
    host_seq_ = 0;
    big_seq_ = 0;
    big_tx_seq_ = 0;
    st_nacks_ = st_resends_ = st_dups_ = st_aheads_ = 0;
    st_big_nacks_ = st_big_resends_ = st_big_dups_ = st_big_gaps_ = 0;
    progress_exit_ = 0;
    memset(shr_, 0, sizeof *shr_);
    if (bsh_) memset(bsh_, 0, sizeof *bsh_);
    npeers_ = 0;
    for (int r = 0; r < world_; r++) {
        if (r == my_rank_) continue;
        struct odl3_peer *p = peer_of_rank_[r];
        if (!p) { fprintf(stderr, "odl_ar3: no cable to rank %d\n", r); return -1; }
        targs_[npeers_].p = p;
        targs_[npeers_].pidx = npeers_;
        if (pthread_create(&p->tid, NULL, progress_main, &targs_[npeers_])) { fprintf(stderr, "odl_ar3: progress thread failed\n"); return -1; }
        p->started = 1;
        npeers_++;
    }
    if (big_on_) {
        for (int i = 0; i < npeers_; i++) {
            struct odl3_peer *p = targs_[i].p;
            p->bnack_flag = 0;
            memset(p->tx_nack, 0, sizeof p->tx_nack);
            memset(p->rx_nack, 0, sizeof p->rx_nack);
            bargs_[i].p = p;
            bargs_[i].pidx = i;
            if (pthread_create(&p->stid, NULL, big_send_main, &bargs_[i]) ||
                pthread_create(&p->rtid, NULL, big_recv_main, &bargs_[i]))
                { fprintf(stderr, "odl_ar3: big threads failed\n"); return -1; }
            p->bstarted = 1;
        }
    }
    inited_ = 1;
    fprintf(stderr, "odl_ar3: rank%d ready, world %d, sid %u, hot %llu us, wait %llu ms, big %s; peers:",
            my_rank_, world_, sid_, (unsigned long long)(hot_ns_ / 1000),
            (unsigned long long)wait_ms_, big_on_ ? "on" : "off");
    for (int i = 0; i < npeers_; i++) fprintf(stderr, " rank%d@dev%d", targs_[i].p->rank, targs_[i].p->dev);
    fprintf(stderr, "\n");
    return 0;
}

/* Enqueue one all-reduce on `stream`: dst = sum over ranks of src, stream-ordered, in place allowed.
 * dtype: 0 bf16, 1 fp16, 2 fp32, 3 fp32 over a bf16 wire. nbytes is the size of src. */
extern "C" int odl3_enqueue(void *stream, void *dst, const void *src, uint32_t nbytes, int dtype) {
    if (!inited_ || __atomic_load_n(&shr_->abort, __ATOMIC_ACQUIRE)) return -1;
    uint32_t elt = (dtype == 2 || dtype == 3) ? 4u : 2u;
    uint32_t n = nbytes / elt;
    uint32_t wire = n * (dtype == 2 ? 4u : 2u);
    if (wire == 0 || wire > ODL3_MAX_BYTES) return -1;
    host_seq_++;
    uint64_t s = host_seq_;
    uint32_t slot = (uint32_t)(s % ODL3_NSLOTS);
    hipStream_t hs = (hipStream_t)stream;
    char *send_slot = send_buf_dev_ + (uint64_t)slot * ODL3_SLOT + ODL3_HDR;
    struct odl3_srcs rs;
    for (int r = 0; r < ODL3_MAX_RANKS; r++) rs.p[r] = NULL;
    for (int i = 0; i < npeers_; i++)
        rs.p[targs_[i].p->rank] = targs_[i].p->recv_buf_dev + (uint64_t)slot * ODL3_SLOT + ODL3_HDR;
    uint64_t *flags = &shr_dev_->recv_flag[0][slot * 8];
    int *err = &shr_dev_->kernel_err;
    int *abort_flag = &shr_dev_->abort;
    uint32_t blocks = (n + 8191) / 8192;
    if (blocks < 1) blocks = 1;
    if (blocks > 8) blocks = 8;
    switch (dtype) {
    case 0:
        hipLaunchKernelGGL(odl3_stage_kernel<0>, dim3(1), dim3(1024), 0, hs, send_slot, src, n, shr_dev_, slot, s);
        hipLaunchKernelGGL(odl3_wait_sum_kernel<0>, dim3(blocks), dim3(1024), 0, hs, dst, src, rs, world_, n, flags, npeers_, s, err, abort_flag, wait_ticks_);
        break;
    case 1:
        hipLaunchKernelGGL(odl3_stage_kernel<1>, dim3(1), dim3(1024), 0, hs, send_slot, src, n, shr_dev_, slot, s);
        hipLaunchKernelGGL(odl3_wait_sum_kernel<1>, dim3(blocks), dim3(1024), 0, hs, dst, src, rs, world_, n, flags, npeers_, s, err, abort_flag, wait_ticks_);
        break;
    case 2:
        hipLaunchKernelGGL(odl3_stage_kernel<2>, dim3(1), dim3(1024), 0, hs, send_slot, src, n, shr_dev_, slot, s);
        hipLaunchKernelGGL(odl3_wait_sum_kernel<2>, dim3(blocks), dim3(1024), 0, hs, dst, src, rs, world_, n, flags, npeers_, s, err, abort_flag, wait_ticks_);
        break;
    case 3:
        hipLaunchKernelGGL(odl3_stage_kernel<3>, dim3(1), dim3(1024), 0, hs, send_slot, src, n, shr_dev_, slot, s);
        hipLaunchKernelGGL(odl3_wait_sum_kernel<3>, dim3(blocks), dim3(1024), 0, hs, dst, src, rs, world_, n, flags, npeers_, s, err, abort_flag, wait_ticks_);
        break;
    default:
        return -1;
    }
    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

/* Enqueue one big all-reduce (fp32 in/out over a bf16 wire, dtype 3 only) on `stream`: mesh
 * reduce-scatter + all-gather, stream-ordered, in place allowed. nbytes is the size of src. */
extern "C" int odl3_enqueue_big(void *stream, void *dst, const void *src, uint64_t nbytes, int dtype) {
    if (!inited_ || !big_on_ || dtype != 3 || __atomic_load_n(&shr_->abort, __ATOMIC_ACQUIRE)) return -1;
    uint64_t n = nbytes / 4;
    if (n == 0 || n > big_max_n_) return -1;
    big_seq_++;
    uint64_t op = big_seq_;
    hipStream_t hs = (hipStream_t)stream;
    uint64_t off, len;
    odl3_shard(n, world_, my_rank_, &off, &len);
    struct odl3_srcs rs;
    struct odl3_big_ag ag;
    for (int r = 0; r < ODL3_MAX_RANKS; r++) rs.p[r] = NULL;
    for (int i = 0; i < npeers_; i++) {
        struct odl3_peer *p = targs_[i].p;
        rs.p[p->rank] = p->brs_dev;
        ag.p[i] = (const __hip_bfloat16 *)p->bag_dev;
        odl3_shard(n, world_, p->rank, &ag.off[i], &ag.len[i]);
    }
    int *err = &shr_dev_->kernel_err;
    int *abort_flag = &shr_dev_->abort;
    uint32_t gs = (uint32_t)((n + 1023) / 1024); if (gs > 240) gs = 240;
    uint32_t gr = (uint32_t)((len + 1023) / 1024); if (gr < 1) gr = 1; if (gr > 120) gr = 120;
    hipLaunchKernelGGL(odl3_big_stage_kernel, dim3(gs), dim3(1024), 0, hs,
                       (__hip_bfloat16 *)bsend_dev_[op & 1], (const float *)src, n, abort_flag);
    hipLaunchKernelGGL(odl3_big_door_kernel, dim3(1), dim3(1), 0, hs,
                       &bsh_dev_->door_rs, &bsh_dev_->n[op & 1], n, op, abort_flag);
    hipLaunchKernelGGL(odl3_big_wait_kernel, dim3(1), dim3(1), 0, hs,
                       bsh_dev_->rs_flag, npeers_, op, err, abort_flag, wait_ticks_);
    hipLaunchKernelGGL(odl3_big_reduce_kernel, dim3(gr), dim3(1024), 0, hs, (float *)dst, (const float *)src,
                       (__hip_bfloat16 *)bown_dev_[op & 1], rs, world_, off, len, abort_flag);
    hipLaunchKernelGGL(odl3_big_door_kernel, dim3(1), dim3(1), 0, hs,
                       &bsh_dev_->door_ag, (uint64_t *)NULL, (uint64_t)0, op, abort_flag);
    hipLaunchKernelGGL(odl3_big_wait_kernel, dim3(1), dim3(1), 0, hs,
                       bsh_dev_->ag_flag, npeers_, op, err, abort_flag, wait_ticks_);
    hipLaunchKernelGGL(odl3_big_final_kernel, dim3(gr), dim3(1024), 0, hs, (float *)dst, ag, npeers_,
                       abort_flag);
    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

/* Stop the progress threads and close the cables; call once all enqueued work has completed. */
extern "C" void odl3_shutdown(void) {
    if (inited_ && (st_nacks_ | st_resends_ | st_dups_ | st_aheads_))
        fprintf(stderr, "odl_ar3: rank%d recovered losses: %llu NACKs sent, %llu rounds resent, "
                "%llu duplicates dropped, %llu early rounds held\n", my_rank_,
                (unsigned long long)st_nacks_, (unsigned long long)st_resends_,
                (unsigned long long)st_dups_, (unsigned long long)st_aheads_);
    if (inited_ && (st_big_nacks_ | st_big_resends_ | st_big_dups_ | st_big_gaps_))
        fprintf(stderr, "odl_ar3: rank%d recovered big losses: %llu NACKs sent, %llu chunks resent, "
                "%llu duplicates dropped, %llu gaps detected\n", my_rank_,
                (unsigned long long)st_big_nacks_, (unsigned long long)st_big_resends_,
                (unsigned long long)st_big_dups_, (unsigned long long)st_big_gaps_);
    if (inited_) {
        progress_exit_ = 1;
        if (shr_) __atomic_store_n(&shr_->abort, 1, __ATOMIC_RELEASE);
        for (int i = 0; i < npeers_; i++)
            if (targs_[i].p->started) { pthread_join(targs_[i].p->tid, NULL); targs_[i].p->started = 0; }
        for (int i = 0; i < npeers_; i++) {
            struct odl3_peer *p = targs_[i].p;
            if (!p->bstarted) continue;
            /* closing the stream wakes wait_rx / stream_recv with -ESHUTDOWN */
            if (p->bsid) { odl_tb5_stream_close(p->bh, p->bsid); p->bsid = 0; }
            pthread_join(p->stid, NULL);
            pthread_join(p->rtid, NULL);
            p->bstarted = 0;
        }
        inited_ = 0;
    }
    if (opened_) {
        for (int i = 0; i < ndevs_; i++) {
            odl_tb5_stream_close(devs_[i].h, devs_[i].sid);
            odl_tb5_close(devs_[i].h);
            if (devs_[i].bh) {
                if (devs_[i].bsid) odl_tb5_stream_close(devs_[i].bh, devs_[i].bsid);
                odl_tb5_close(devs_[i].bh);
                devs_[i].bh = NULL;
            }
            if (devs_[i].btx_buf) { free(devs_[i].btx_buf); devs_[i].btx_buf = NULL; }
            if (devs_[i].brx_buf) { free(devs_[i].brx_buf); devs_[i].brx_buf = NULL; }
            if (devs_[i].bnack_mu_init) { pthread_mutex_destroy(&devs_[i].bnack_mu); devs_[i].bnack_mu_init = 0; }
        }
        for (int r = 0; r < ODL3_MAX_RANKS; r++) peer_of_rank_[r] = NULL;
        ndevs_ = 0;
        opened_ = 0;
        big_on_ = 0;
    }
}
