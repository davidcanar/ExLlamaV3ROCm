from types import SimpleNamespace
import torch
import pytest

from tp_engine import TPModelBackend, SessionAlloc


class _DummyTokenizer:
    actual_vocab_size = 262144


class _DummyModel:
    def __init__(self):
        self.prefill_calls = []
        self.dispatches = []
        self.active_devices = [0, 1, 2]

    def tp_localize_devices(self, devs):
        return [0]

    def tp_worker_dispatch_wait_multi(self, devs, fn, args):
        self.dispatches.append((fn.__name__, args))
        return [(0, [])]

    def prefill(self, ids_tensor, params):
        self.prefill_calls.append((int(ids_tensor.shape[1]), "export_state_layers" in params))


def test_tail_only_prefill_drafter_priming_and_session_ring():
    """Prefill chunks completely before `n - draft_window_rows` skip tap export and drafter update_kv,
    while trailing chunks export taps and route to `alloc.sid`'s drafter ring."""
    mdl = _DummyModel()
    bts = [torch.tensor([[s * 10 + i for i in range(64)]], dtype=torch.int32) for s in range(4)]
    be = TPModelBackend(
        model=mdl,
        cache=object(),
        tokenizer=_DummyTokenizer(),
        span=512,
        cache_tokens=16384,
        dspark=True,
        dspark_tp=True,
        export_layers=frozenset({2, 16, 30, 44, 58}),
        dspark_block=7,
        page_size=256,
        draft_window_rows=1024,
        draft_bts=bts,
        slots=1,
        architecture="ErgoForCausalLM",
    )
    # 4,097 prompt tokens -> n = 4,096 (8 chunks of 512). With draft_window_rows=1024,
    # prime_from = 3072: first 6 chunks (b <= 3072) must NOT export/prime; last 2 chunks MUST.
    ids = [100] * 4097
    state = SimpleNamespace(slot=0, position=0)
    alloc = SessionAlloc(pages=list(range(20)), page_size=256, sid=2)

    orig_check = be._check_alloc
    be._check_alloc = lambda *a, **kw: None
    try:
        be.prefill(ids, state, spec=True, start=0, alloc=alloc)
    finally:
        be._check_alloc = orig_check

    assert len(mdl.prefill_calls) == 8
    exported_flags = [exp for _, exp in mdl.prefill_calls]
    assert exported_flags == [False, False, False, False, False, False, True, True]
    assert len(mdl.dispatches) == 2
    assert mdl.dispatches[0] == ("mp_dspark_tp_update_kv", (3072, 0, None, 2))
    assert mdl.dispatches[1] == ("mp_dspark_tp_update_kv", (3584, 0, None, 2))


def test_bind_session_routes_draft_and_refresh_to_session_ring():
    """`bind_session(sid)` keeps `state.slot` (`0`) for trunk tap lookup while routing drafter KV
    reads/writes/clears to session ring `sid`."""
    mdl = _DummyModel()
    bts = [torch.tensor([[s]], dtype=torch.int32) for s in range(4)]
    be = TPModelBackend(
        model=mdl,
        cache=object(),
        tokenizer=_DummyTokenizer(),
        span=512,
        cache_tokens=16384,
        dspark=True,
        dspark_tp=True,
        export_layers=frozenset({2}),
        dspark_block=7,
        page_size=256,
        draft_window_rows=8192,
        draft_bts=bts,
        slots=1,
        architecture="ErgoForCausalLM",
    )
    state = SimpleNamespace(slot=0)
    be.bind_session(3)
    be.bind(state)
    assert int(be.draft_bt[0, 0].item()) == 3

    be.draft(anchor=42, position=1000, k_cap=5)
    be.refresh_draft_kv(None, accepted=4, position=1004)
    be.clear_draft_ring(3)

    assert mdl.dispatches == [
        ("mp_dspark_tp_draft", (42, 1000, 5, 3)),
        ("mp_dspark_tp_update_kv", (1004, 0, 4, 3)),
        ("mp_dspark_tp_clear_ring", (3,)),
    ]


def test_mp_dspark_tp_clear_ring_zeros_only_target_ring():
    from exllamav3.model.model_tp_dspark import mp_dspark_tp_clear_ring
    from exllamav3.constants import PAGE_SIZE

    ring = 2
    n_rings = 4
    total_pages = n_rings * ring
    k = torch.ones((total_pages, PAGE_SIZE, 3, 128), dtype=torch.float16)
    v = torch.ones((total_pages, PAGE_SIZE, 3, 128), dtype=torch.float16)
    cl = SimpleNamespace(k=k, v=v)
    dc = SimpleNamespace(layers={(0, 0): cl})
    ctx = {
        "dspark_tp": {
            "ring": ring,
            "draft_bts": [torch.zeros((1, 8), dtype=torch.int32) for _ in range(n_rings)],
            "draft_cache": dc,
        }
    }
    mp_dspark_tp_clear_ring(ctx, ring_slot=2)
    # Ring 2 occupies pages [4, 6); rings 0, 1, 3 must remain all-ones.
    assert float(k[:4].abs().min().item()) == 1.0
    assert float(k[4:6].abs().max().item()) == 0.0
    assert float(v[4:6].abs().max().item()) == 0.0
    assert float(k[6:].abs().min().item()) == 1.0
