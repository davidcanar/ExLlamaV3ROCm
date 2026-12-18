"""Batched multi-session decode (Phase 1 plain + Phase 2 DSpark spec) inside proto 6.

Tests TPEngine + Rank1Worker end-to-end over a real loopback ControlChannel with CPU
stand-in backends that implement forward_batch / verify_batch / draft_batch /
refresh_draft_kv_batch and verify per-session KV isolation, per-session drafter ring
integrity, heterogeneous k_i < k_max padding & rewind (k_max - a_i), mid-batch stop/EOS/
cancel, mixed plain+spec+prefill scheduling, RankLocalError settling, protocol guards,
and EXL3_TP_BATCH_DECODE / EXL3_TP_BATCH_SPEC env opt-outs.
"""
from __future__ import annotations

import asyncio
import sys
import threading
import time
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tp_engine  # noqa: E402
from test_tp_control import free_port  # noqa: E402
from test_tp_interleave import IlvBackend, IlvRanks, IlvSpecBackend, _hello  # noqa: E402
from test_tp_prefix_cache import Tok, ids_of, prompt  # noqa: E402
from test_tp_sessions import PAGE, VOCAB, _RecordingChannel  # noqa: E402


class BatchBackend(IlvBackend):
    """Plain interleave backend with batched decode (`forward_batch`)."""

    def forward_batch(self, tokens, positions, states, allocs):
        assert len(tokens) == len(positions) == len(states) == len(allocs) >= 1
        rec = []
        rows = []
        for tok, pos, st, alloc in zip(tokens, positions, states, allocs):
            self._claim(st, alloc)
            assert st["pos"] == int(pos), (st["pos"], pos)
            self._feed(st, int(tok))
            rec.append((st["serial"], int(tok), int(pos)))
            rows.append(self._row(self._next(st)))
        self.calls.append(("forward_batch", tuple(rec)))
        self._wait()
        return torch.stack(rows, dim=0)


class BatchSpecBackend(IlvSpecBackend):
    """Spec interleave backend with batched draft, padded batched verify, and batched KV refresh.

    Tracks per-session drafter rings keyed by `sid` (matching real multi-session ring_slot = sid)
    so any cross-session ring mixup or wrong rewind count trips `stale_drafts` or an assertion.
    """

    dspark_tp = True

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._bound_ring: int | None = None
        self.fail_next_verify_local = False

    def bind_session(self, sid: int | None) -> None:
        self._bound_ring = None if sid is None else int(sid)

    def _ring_key(self, st, ring_slot=None):
        if ring_slot is not None:
            return int(ring_slot)
        if self._bound_ring is not None:
            return int(self._bound_ring)
        alloc = st.get("alloc")
        if alloc is not None:
            return int(alloc.sid)
        return int(st["slot"])

    def _ring(self, st, ring_slot=None):
        return self.rings.setdefault(self._ring_key(st, ring_slot), {})

    def _dwrite(self, st, p, ring_slot=None):
        self._ring(st, ring_slot)[p % self.RING] = (p, st["hist"][p + 1])

    def _state_by_slot(self, slot: int):
        for st in self._live_states.values():
            if st["slot"] == int(slot):
                return st
        raise AssertionError(f"no live state occupies slot {slot}")

    def _state(self, pos: int, hist: list, restored=None) -> dict:
        if not hasattr(self, "_live_states"):
            self._live_states = {}
        st = super()._state(pos, hist, restored=restored)
        self._live_states[st["serial"]] = st
        return st

    def restore(self, stash, position):
        st = super().restore(stash, position)
        if stash.get("pages") and stash.get("sid") is not None:
            st["alloc"] = tp_engine.SessionAlloc(stash["pages"], self.page_size, stash["sid"])
        return st

    def release_state(self, state):
        self._live_states.pop(state["serial"], None)
        super().release_state(state)

    def prefill(self, ids, state, spec=False, start=0, embeddings=None, alloc=None):
        out = super().prefill(ids, state, spec, start, embeddings, alloc)
        return out

    def forward_batch(self, tokens, positions, states, allocs):
        assert len(tokens) == len(positions) == len(states) == len(allocs) >= 1
        rec = []
        rows = []
        for tok, pos, st, alloc in zip(tokens, positions, states, allocs):
            self._claim(st, alloc)
            assert st["pos"] == int(pos), (st["pos"], pos)
            self._feed(st, int(tok))
            rec.append((st["serial"], int(tok), int(pos)))
            rows.append(self._row(self._next(st)))
        self.calls.append(("forward_batch", tuple(rec)))
        self._wait()
        return torch.stack(rows, dim=0)

    def _sim_draft_one(self, st, anchor: int, position: int, k_cap: int, ring_slot: int):
        ring = self._ring(st, ring_slot)
        if any(ring.get(q % self.RING) != (q, st["hist"][q + 1]) for q in self._window(position)):
            self.stale_drafts += 1
        k = max(0, min(self.dspark_block, int(k_cap)))
        # Produce varied lengths / match prefixes across streams so padding & partial accepts fire
        good = self.rounds % (k + 1) if k else 0
        self.rounds += 1
        alloc = st["alloc"]
        saved = {i: self.rows.get(int(alloc.pages[i // self.page_size]), {}).get(i % self.page_size)
                 for i in range(position, position + k + 1)}
        sim = {"pos": position, "hist": list(st["hist"][: position + 1]), "alloc": alloc}
        drafts, tok = [], int(anchor)
        for i in range(k):
            self._feed(sim, tok)
            tok = self._next(sim)
            drafts.append(tok if i < good else 32 + (tok - 31) % 95)
            tok = drafts[-1]
        for i, v in saved.items():
            if v is not None:
                page = int(alloc.pages[i // self.page_size])
                self.rows.setdefault(page, {})[i % self.page_size] = v
        return k, drafts

    def draft(self, anchor, position, k_cap, slot=None):
        st = self._state_by_slot(slot) if slot is not None else self.bound
        assert st is not None and st["pos"] == int(position), "draft for unbound/mispositioned state"
        rs = self._ring_key(st)
        self.calls.append(("draft", st["serial"], int(anchor), int(position), int(k_cap)))
        return self._sim_draft_one(st, int(anchor), int(position), int(k_cap), rs)

    def draft_batch(self, anchors, positions, k_caps, ring_slots):
        assert len(anchors) == len(positions) == len(k_caps) == len(ring_slots) >= 1
        ks = []
        drafts_list = []
        rec = []
        for a, pos, kc, rs in zip(anchors, positions, k_caps, ring_slots):
            matches = [st for st in self._live_states.values() if st["alloc"] is not None and st["alloc"].sid == int(rs)]
            assert len(matches) == 1, f"expected 1 live state for sid {rs}, found {len(matches)}"
            st = matches[0]
            assert st["pos"] == int(pos), (st["pos"], pos)
            k, ds = self._sim_draft_one(st, int(a), int(pos), int(kc), int(rs))
            ks.append(k)
            drafts_list.append(ds)
            rec.append((st["serial"], int(a), int(pos), int(kc)))
        self.calls.append(("draft_batch", tuple(rec)))
        return ks, drafts_list

    def verify_batch(self, windows, positions, states, allocs):
        assert len(windows) == len(positions) == len(states) == len(allocs) >= 1
        s = len(windows[0])
        assert s >= 1 and all(len(w) == s for w in windows)
        rec = []
        all_rows = []
        for w, pos, st, alloc in zip(windows, positions, states, allocs):
            self._claim(st, alloc)
            assert st["pos"] == int(pos), (st["pos"], pos)
            rows = []
            for t in w:
                self._feed(st, int(t))
                rows.append(self._row(self._next(st)))
            all_rows.append(torch.stack(rows, dim=0))
            rec.append((st["serial"], tuple(int(t) for t in w), int(pos)))
        self.calls.append(("verify_batch", tuple(rec)))
        self._wait()
        if self.fail_next_verify_local:
            self.fail_next_verify_local = False
            raise tp_engine.RankLocalError("injected rank-0 local logits copy failure")
        return torch.stack(all_rows, dim=0), {"export_states": ["batch_taps"]}

    def refresh_draft_kv(self, taps, accepted, position, slot=None):
        st = self._state_by_slot(slot) if slot is not None else self.bound
        assert st is not None and st["pos"] == int(position), (st["pos"] if st else None, position)
        rs = self._ring_key(st)
        self.calls.append(("refresh", st["serial"], int(accepted), int(position)))
        for p in range(int(position) - int(accepted), int(position)):
            self._dwrite(st, p, rs)

    def refresh_draft_kv_batch(self, taps, accepteds, positions, slots, ring_slots):
        assert len(accepteds) == len(positions) == len(slots) == len(ring_slots) >= 1
        rec = []
        for acc, pos, sl, rs in zip(accepteds, positions, slots, ring_slots):
            st = self._state_by_slot(sl)
            assert st["pos"] == int(pos), (st["pos"], pos)
            for p in range(int(pos) - int(acc), int(pos)):
                self._dwrite(st, p, int(rs))
            rec.append((st["serial"], int(acc), int(pos)))
        self.calls.append(("refresh_batch", tuple(rec)))


class BatchSpecNonTPBackend(BatchSpecBackend):
    """Spec backend with rank-0-only drafter (`dspark_tp = False`) + batched trunk verify."""

    dspark_tp = False


def _serial_ref(ids, max_tokens=16, *, stop=(), eos_id=None):
    """Ground-truth single-request reply from a clean proto-5 engine."""
    r = IlvRanks(spec=False, sessions=2, concurrency=1, delay=0.0, span=max(64, len(ids)),
                 backend_cls=BatchBackend)
    try:
        if eos_id is not None:
            r.engine.eos_id = eos_id
        txt, st = r.run(ids, max_tokens=max_tokens, stop=list(stop))
        return txt, st
    finally:
        r.stop()


def _mirrored_calls(be):
    keep = {"new_state", "restore", "prefill", "forward", "forward_batch",
            "verify", "verify_batch", "rewind", "stash", "drop_stash", "release_state"}
    return [c for c in be.calls if c[0] in keep]


def test_hello_ok_advertises_batch_decode():
    r_old = IlvRanks(spec=False, sessions=4, concurrency=2, delay=0.0, backend_cls=IlvBackend)
    try:
        assert r_old.hello_ok["batch_decode"] is False
        assert r_old.engine._batch_decode is False
        assert r_old.engine._batch_spec is False
    finally:
        r_old.stop()

    r_new = IlvRanks(spec=True, sessions=4, concurrency=2, delay=0.0, backend_cls=BatchSpecBackend)
    try:
        assert r_new.hello_ok["batch_decode"] is True
        assert r_new.engine._batch_decode is True
        assert r_new.engine._batch_spec is True
        st = r_new.engine.scheduler_status()
        assert st["batch_decode"] is True and st["batch_spec"] is True
    finally:
        r_new.stop()


def test_batch_plain_four_streams_exact_parity():
    prompts = [prompt(f"plain-stream-{i}-body-", 20 + i * 5) for i in range(4)]
    max_toks = [18, 12, 24, 15]
    refs = [_serial_ref(p, m)[0] for p, m in zip(prompts, max_toks)]

    r = IlvRanks(spec=False, sessions=6, concurrency=4, delay=0.002, backend_cls=BatchBackend)
    try:
        results = r.gather(*[r.one(f"s{i}", prompts[i], max_tokens=max_toks[i]) for i in range(4)])
        for i, (txt, st) in enumerate(results):
            assert txt == refs[i], f"stream {i} mismatch: {txt!r} != {refs[i]!r}"
            assert st["new_tokens"] == max_toks[i]
            assert st["spec_used"] is False
        assert r.engine.sched_counters["batch_steps"] > 0
        assert r.engine.sched_counters["batch_tokens"] >= 2 * r.engine.sched_counters["batch_steps"]
        assert any(f.get("op") == "batch_step" for f in r.frames)
        assert _mirrored_calls(r.be0) == _mirrored_calls(r.be1)
        assert r.be0.states == r.be0.released and r.be1.states == r.be1.released
        assert not r.errors and not r.fatal
        r.check()
    finally:
        r.stop()


@pytest.mark.parametrize("cls,expect_batch_draft", [
    (BatchSpecBackend, True),
    (BatchSpecNonTPBackend, False),
])
def test_batch_spec_four_streams_heterogeneous_k_parity(cls, expect_batch_draft):
    prompts = [prompt(f"spec-stream-{i}-body-", 24 + i * 6) for i in range(4)]
    max_toks = [22, 17, 29, 14]
    spec_ks = [5, 2, 4, 1]
    refs = [_serial_ref(p, m)[0] for p, m in zip(prompts, max_toks)]

    r = IlvRanks(spec=True, sessions=6, concurrency=4, delay=0.002, backend_cls=cls)
    try:
        results = r.gather(*[
            r.one(f"s{i}", prompts[i], max_tokens=max_toks[i], spec_k=spec_ks[i])
            for i in range(4)
        ])
        for i, (txt, st) in enumerate(results):
            assert txt == refs[i], f"stream {i} mismatch: {txt!r} != {refs[i]!r}"
            assert st["new_tokens"] == max_toks[i]
            assert st["spec_used"] is True
        assert r.engine.sched_counters["batch_spec_rounds"] > 0
        assert any(f.get("op") == "batch_round" for f in r.frames)
        assert any(f.get("op") == "batch_accept" for f in r.frames)
        assert any(f.get("op") == "batch_draft" for f in r.frames) is expect_batch_draft
        # Heterogeneous k padding must actually have fired (different k_i inside the same round)
        assert any(len(set(f["ks"])) > 1 for f in r.frames if f.get("op") == "batch_round")
        assert r.be0.stale_drafts == 0 and r.be1.stale_drafts == 0
        assert _mirrored_calls(r.be0) == _mirrored_calls(r.be1)
        assert r.be0.states == r.be0.released and r.be1.states == r.be1.released
        assert not r.errors and not r.fatal
        r.check()
    finally:
        r.stop()


def test_batch_spec_sampled_and_mixed_greedy_sampled():
    prompts = [prompt(f"mix-temp-{i}-", 22 + i * 3) for i in range(4)]
    ref0 = _serial_ref(prompts[0], 18)[0]
    ref2 = _serial_ref(prompts[2], 18)[0]

    r = IlvRanks(spec=True, sessions=6, concurrency=4, delay=0.002, backend_cls=BatchSpecBackend)
    try:
        async def run_one(name, ids, temp):
            stats = {}
            out = []
            async for piece in r.engine.generate(
                "", prompt_ids=list(ids), max_tokens=18,
                temperature=temp, top_p=0.9 if temp > 0 else 1.0, stop=[], stats=stats,
            ):
                out.append(piece)
            return "".join(out), stats

        results = r.gather(
            run_one("g0", prompts[0], 0.0),
            run_one("s1", prompts[1], 0.8),
            run_one("g2", prompts[2], 0.0),
            run_one("s3", prompts[3], 1.0),
        )
        assert results[0][0] == ref0
        assert results[2][0] == ref2
        for txt, st in results:
            assert st["new_tokens"] == 18 and st["spec_used"] is True
        assert r.engine.sched_counters["batch_spec_rounds"] > 0
        assert r.be0.stale_drafts == 0 and r.be1.stale_drafts == 0
        assert _mirrored_calls(r.be0) == _mirrored_calls(r.be1)
        assert not r.errors and not r.fatal
        r.check()
    finally:
        r.stop()


def test_batch_spec_k_cap_zero_and_env_batch_spec_k(monkeypatch):
    # 1. max_tokens=1 for all concurrent spec streams -> k_caps=[0,0,0] -> k_max=0, no batch_draft
    prompts = [prompt(f"one-tok-{i}-", 18 + i) for i in range(3)]
    refs = [_serial_ref(p, 1)[0] for p in prompts]
    r = IlvRanks(spec=True, sessions=4, concurrency=3, delay=0.002, backend_cls=BatchSpecBackend)
    try:
        results = r.gather(*[r.one(f"o{i}", prompts[i], max_tokens=1) for i in range(3)])
        for i, (txt, st) in enumerate(results):
            assert txt == refs[i] and st["new_tokens"] == 1
        assert not any(f.get("op") == "batch_draft" for f in r.frames)
        assert any(f.get("op") == "batch_round" and f["k_max"] == 0 for f in r.frames)
        assert not r.errors and not r.fatal
        r.check()
    finally:
        r.stop()

    # 2. EXL3_TP_BATCH_SPEC_K=2 caps batched k_max <= 2
    monkeypatch.setenv("EXL3_TP_BATCH_SPEC_K", "2")
    refs2 = [_serial_ref(p, 16)[0] for p in prompts]
    r2 = IlvRanks(spec=True, sessions=4, concurrency=3, delay=0.002, backend_cls=BatchSpecBackend)
    try:
        results = r2.gather(*[r2.one(f"c{i}", prompts[i], max_tokens=16) for i in range(3)])
        for i, (txt, _) in enumerate(results):
            assert txt == refs2[i]
        brounds = [f for f in r2.frames if f.get("op") == "batch_round"]
        assert brounds and all(f["k_max"] <= 2 for f in brounds)
        assert not r2.errors and not r2.fatal
        r2.check()
    finally:
        r2.stop()


@pytest.mark.parametrize("spec", [False, True])
def test_batch_stop_words_eos_and_mid_batch_cancel(spec):
    prompts = [prompt(f"stop-case-{i}-", 20 + i * 4) for i in range(4)]
    refs = [_serial_ref(p, 24)[0] for p in prompts]
    # Pick a stop substring inside stream 1's reference output, and an eos token inside stream 0's
    eos_tok = ord(refs[0][5])
    stop_sub = refs[1][6:9]

    cls = BatchSpecBackend if spec else BatchBackend
    r = IlvRanks(spec=spec, sessions=6, concurrency=4, delay=0.002, backend_cls=cls)
    try:
        r.engine.eos_id = eos_tok

        async def run_all():
            cancel_ev = asyncio.Event()

            async def run_c():
                stats = {}
                out = []
                async for piece in r.engine.generate(
                    "", prompt_ids=list(prompts[2]), max_tokens=24,
                    temperature=0.0, top_p=1.0, stop=[], cancel=cancel_ev, stats=stats,
                ):
                    out.append(piece)
                    if len("".join(out)) >= 4:
                        cancel_ev.set()
                return "".join(out), stats

            return await asyncio.gather(
                r.one("eos", prompts[0], max_tokens=24),
                r.one("stop", prompts[1], max_tokens=24, stop=[stop_sub]),
                run_c(),
                r.one("full", prompts[3], max_tokens=24),
            )

        res0, res1, res2, res3 = asyncio.run(run_all())
        r.sync()
        assert res0[1]["eos"] is True and res0[1]["eos_reason"] == "eos"
        assert res0[0] == refs[0][:5]
        assert res1[1]["eos_reason"] == "stop_word"
        assert stop_sub in res1[0]
        assert res2[1]["eos_reason"] == "cancelled" and res2[1]["new_tokens"] < 24
        assert res3[0] == refs[3] and res3[1]["new_tokens"] == 24
        assert _mirrored_calls(r.be0) == _mirrored_calls(r.be1)
        assert r.be0.states == r.be0.released and r.be1.states == r.be1.released
        assert not r.errors and not r.fatal
        r.check()
    finally:
        r.stop()


def test_batch_mixed_plain_spec_and_long_prefill_interleave():
    p_plain = [prompt(f"mp-{i}-", 20 + i * 3) for i in range(2)]
    p_spec = [prompt(f"ms-{i}-", 22 + i * 3) for i in range(2)]
    p_long = prompt("mlong-", 120)
    refs_p = [_serial_ref(p, 16)[0] for p in p_plain]
    refs_s = [_serial_ref(p, 16)[0] for p in p_spec]
    ref_l = _serial_ref(p_long, 12)[0]

    r = IlvRanks(spec=True, sessions=6, concurrency=5, span=64, chunk=32, delay=0.002,
                 backend_cls=BatchSpecBackend)
    try:
        results = r.gather(
            r.one("p0", p_plain[0], max_tokens=16, speculative=False),
            r.one("p1", p_plain[1], max_tokens=16, speculative=False),
            r.one("s0", p_spec[0], max_tokens=16, speculative=True),
            r.one("s1", p_spec[1], max_tokens=16, speculative=True),
            r.one("long", p_long, max_tokens=12, speculative=True),
        )
        assert results[0][0] == refs_p[0] and results[0][1]["spec_used"] is False
        assert results[1][0] == refs_p[1] and results[1][1]["spec_used"] is False
        assert results[2][0] == refs_s[0] and results[2][1]["spec_used"] is True
        assert results[3][0] == refs_s[1] and results[3][1]["spec_used"] is True
        assert results[4][0] == ref_l and results[4][1]["spec_used"] is True
        assert r.engine.sched_counters["batch_steps"] > 0
        assert r.engine.sched_counters["batch_spec_rounds"] > 0
        assert r.be0.stale_drafts == 0 and r.be1.stale_drafts == 0
        assert _mirrored_calls(r.be0) == _mirrored_calls(r.be1)
        assert not r.errors and not r.fatal
        r.check()
    finally:
        r.stop()


def test_batch_spec_rank_local_error_settles_cleanly():
    p0, p1 = prompt("err-0-", 20), prompt("err-1-", 22)
    p_after = prompt("after-ok-", 20)
    ref_after = _serial_ref(p_after, 10)[0]

    r = IlvRanks(spec=True, sessions=4, concurrency=2, delay=0.002, backend_cls=BatchSpecBackend)
    try:
        r.be0.fail_next_verify_local = True

        async def run_two():
            return await asyncio.gather(
                r.one("e0", p0, max_tokens=10),
                r.one("e1", p1, max_tokens=10),
                return_exceptions=True,
            )

        res = asyncio.run(run_two())
        assert all(isinstance(x, tp_engine.RankLocalError) for x in res), res
        assert not r.fatal and not r.errors
        # Rank 1 must have settled the failed batch (batch_accept [0, 0] + end for both)
        assert any(f.get("op") == "batch_accept" and f.get("accepteds") == [0, 0] for f in r.frames)
        # Engine stays completely healthy for subsequent requests!
        txt, st = r.run(p_after, max_tokens=10)
        assert txt == ref_after and st["new_tokens"] == 10
        assert r.be0.states == r.be0.released and r.be1.states == r.be1.released
        assert not r.fatal and not r.errors
        r.check()
    finally:
        r.stop()


def test_batch_env_opt_outs(monkeypatch):
    prompts = [prompt(f"opt-{i}-", 20 + i * 2) for i in range(2)]
    refs = [_serial_ref(p, 12)[0] for p in prompts]

    monkeypatch.setenv("EXL3_TP_BATCH_DECODE", "0")
    r0 = IlvRanks(spec=True, sessions=4, concurrency=2, delay=0.002, backend_cls=BatchSpecBackend)
    try:
        assert r0.engine._batch_decode is False and r0.engine._batch_spec is False
        res = r0.gather(r0.one("a", prompts[0], max_tokens=12), r0.one("b", prompts[1], max_tokens=12))
        assert res[0][0] == refs[0] and res[1][0] == refs[1]
        assert not any(str(f.get("op", "")).startswith("batch_") for f in r0.frames)
        r0.check()
    finally:
        r0.stop()

    monkeypatch.setenv("EXL3_TP_BATCH_DECODE", "1")
    monkeypatch.setenv("EXL3_TP_BATCH_SPEC", "0")
    r1 = IlvRanks(spec=True, sessions=4, concurrency=2, delay=0.002, backend_cls=BatchSpecBackend)
    try:
        assert r1.engine._batch_decode is True and r1.engine._batch_spec is False
        # Plain batches, spec stays solo
        res_p = r1.gather(
            r1.one("pa", prompts[0], max_tokens=12, speculative=False),
            r1.one("pb", prompts[1], max_tokens=12, speculative=False),
        )
        assert res_p[0][0] == refs[0] and res_p[1][0] == refs[1]
        assert any(f.get("op") == "batch_step" for f in r1.frames)
        res_s = r1.gather(
            r1.one("sa", prompts[0], max_tokens=12, speculative=True),
            r1.one("sb", prompts[1], max_tokens=12, speculative=True),
        )
        assert res_s[0][0] == refs[0] and res_s[1][0] == refs[1]
        assert not any(f.get("op") == "batch_round" for f in r1.frames)
        r1.check()
    finally:
        r1.stop()


@pytest.mark.parametrize("bad_frame,expected_sub", [
    ({"op": "batch_step", "reqs": [], "tokens": []}, "non-empty reqs"),
    ({"op": "batch_step", "reqs": [1, 1], "tokens": [50, 50]}, "duplicate request id"),
    ({"op": "batch_step", "reqs": [1], "tokens": [50, 51]}, "malformed batch_step"),
    ({"op": "batch_step", "reqs": [99], "tokens": [50]}, "not running"),
    ({"op": "batch_round", "reqs": [1], "ks": [0], "k_max": 0, "windows": [[50]]}, "without a spec request"),
    ({"op": "batch_accept", "reqs": [1], "accepteds": [0]}, "without batch_round"),
])
def test_batch_worker_protocol_guards(bad_frame, expected_sub):
    port = free_port()
    be1 = BatchSpecBackend(pool_pages=16, page_size=PAGE, slots=2)
    errors = []

    def rank1():
        try:
            chan = tp_engine.ControlChannel.connect("127.0.0.1", port, deadline_s=10.0)
            chan.set_recv_timeout(None)
            w = tp_engine.Rank1Worker(be1, chan, sessions=2, concurrency=2, log=lambda *_: None)
            w.serve_forever()
        except BaseException as exc:
            errors.append(exc)

    th = threading.Thread(target=rank1, daemon=True)
    th.start()
    chan = tp_engine.ControlChannel.listen("127.0.0.1", port, accept_timeout=10.0)
    try:
        ok = _hello(chan, sessions=2, pool_pages=16, page_size=PAGE, dspark=True, concurrency=2)
        assert ok["op"] == "hello_ok" and ok["batch_decode"] is True
        ids = prompt("guard-", 10)
        chan.send({"op": "begin", "req": 1, "ids": list(ids), "session": 1, "pages": [0, 1]})
        chan.send({"op": "chunk", "req": 1, "a": 0, "b": len(ids) - 1})
        chan.send(bad_frame)
        err = chan.recv()
        assert err.get("op") == "error" and expected_sub in err.get("message", ""), err
    finally:
        chan.close()
        th.join(timeout=5.0)
    assert errors and isinstance(errors[0], tp_engine.ProtocolError)


class ZeroAcceptSpecBackend(BatchSpecBackend):
    """Spec stand-in whose drafter always proposes wrong tokens (0 accepted drafts/round),
    exercising adaptive low-acceptance k=0 bypass and periodic re-probing."""

    def _sim_draft_one(self, st, anchor: int, position: int, k_cap: int, ring_slot: int):
        k, ds = super()._sim_draft_one(st, anchor, position, k_cap, ring_slot)
        # Flip every draft token so accepted == 0 on every drafted round
        bad = [32 + (t - 31) % 95 for t in ds]
        return k, bad


def test_batch_spec_auto_k_budget_and_adaptive_bypass():
    prompts = [prompt(f"adapt-{i}-", 20 + i * 3) for i in range(4)]
    refs = [_serial_ref(p, 18)[0] for p in prompts]

    r = IlvRanks(spec=True, sessions=6, concurrency=4, delay=0.002, backend_cls=ZeroAcceptSpecBackend)
    try:
        results = r.gather(*[r.one(f"a{i}", prompts[i], max_tokens=18) for i in range(4)])
        for i, (txt, st) in enumerate(results):
            assert txt == refs[i] and st["new_tokens"] == 18
        brounds = [f for f in r.frames if f.get("op") == "batch_round" and len(f["reqs"]) == 4]
        assert brounds
        # Auto M<=12 budget caps B=4 rounds to k_max <= 2
        assert all(f["k_max"] <= 2 for f in brounds)
        # Adaptive bypass must fire after 3 low-acceptance rounds (k_max == 0) AND keep re-probing
        assert any(f["k_max"] == 0 for f in brounds)
        assert sum(1 for f in brounds if f["k_max"] > 0) >= 4
        assert r.be0.stale_drafts == 0 and r.be1.stale_drafts == 0
        assert _mirrored_calls(r.be0) == _mirrored_calls(r.be1)
        r.check()
    finally:
        r.stop()

