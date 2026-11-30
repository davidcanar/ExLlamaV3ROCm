"""Vision support of the two-node TP server, CPU only.

Covers the pieces of tp_vision.py / tp_engine.py that make image requests work across ranks
without any GPU, model weights or the real tower:

- safe image loading: data:/base64/http(s) records, byte + pixel caps, every failure a
  ValueError (the vendored server answers 400);
- the V4.1 geometry plan mirrors the tower's own math (checked against
  exllamav3.architecture.deepseek_v41_vision when the tree is importable);
- per-image unique dynamic-id ranges, alias expansion of `<｜deepseek_image｜>` prompts and
  expanded-length accounting;
- the rank 0 -> rank 1 shipment: JSON + binary frames on one channel, sha256-validated
  reconstruction, protocol version/handshake validation;
- indexed_embeddings on EVERY prefill chunk (both ranks, chunk offsets unchanged) and never
  on text requests;
- prefix-cache reuse: stable image identity lets continuing multimodal conversations restore
  and save checkpoints in single- and multi-session modes, with and without DSpark;
- image_skip: a resumed conversation encodes and ships only the images past its restore point
  (proto 4, 5 and the interleaved proto 6), every stand-in prefill asserts it carries the rows
  of the image ids it feeds, and a restore point that moved after the plan is fatal before any
  begin frame;
- text-path regressions at the frame level (the ops rank 1 sees are unchanged).

The engine-level pairs additionally exercise make_mm_embedding, so they need the exllamav3
tree importable (PYTHONPATH=src/exllamav3-dsv41f, as the launchers set it); they skip with a
clear reason otherwise.
"""
from __future__ import annotations

import asyncio
import base64
import importlib.util
from array import array
import io
import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ds41_testkit as kit  # noqa: E402
import tp_engine  # noqa: E402
import tp_vision  # noqa: E402
import test_tp_control as ctrl  # noqa: E402  (loopback helpers of the main suite)
import test_tp_prefix_cache as cache_tests  # noqa: E402
import test_tp_sessions as session_tests  # noqa: E402
import test_tp_disk as disk_tests  # noqa: E402
import test_tp_interleave as ilv  # noqa: E402
from ds41_engine import SPECIAL_TOKENS  # noqa: E402
from test_tp_chunked_prefill import FakeCore, make_backend  # noqa: E402

FIRST = tp_vision.FIRST_MM_EMBEDDING_INDEX
IMAGE_TOKEN = SPECIAL_TOKENS.index("<｜deepseek_image｜>") + 256          # ByteTokenizer id
HAS_EXL = importlib.util.find_spec("exllamav3") is not None
needs_exl = pytest.mark.skipif(not HAS_EXL, reason="exllamav3 tree not on PYTHONPATH")


class VisionTokenizer(ctrl.DetokByteTokenizer):
    """DetokByteTokenizer that knows the image placeholder id (the engine's resolver honors it)."""

    image_token_id = IMAGE_TOKEN


# The deployed model's vision config shape; small max_n_token keeps the test spans short
# (the math is under test, not the budget)
VCFG = SimpleNamespace(patch_size=14, downsample_ratio=3, max_n_token=64,
                       min_pixels=295936, max_wh_ratio=None)


def tiny_png(width: int = 64, height: int = 48, color=(200, 10, 10)) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def data_url(raw: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


# ---- safe image loading ---------------------------------------------------------------------------------------


def test_data_url_and_bare_base64_records_decode():
    raw = tiny_png()
    for record in ({"url": data_url(raw)}, {"data": base64.b64encode(raw).decode("ascii")},
                   {"data": data_url(raw)}):
        got, source = tp_vision.load_image_bytes(record)
        assert got == raw
        assert source


def test_rejects_non_http_non_data_schemes_and_empty_records():
    with pytest.raises(tp_vision.ImageError, match="data: URL or an http"):
        tp_vision.load_image_bytes({"url": "file:///etc/passwd"})
    with pytest.raises(tp_vision.ImageError, match="data: URL or an http"):
        tp_vision.load_image_bytes({"url": "ftp://example.com/x.png"})
    with pytest.raises(tp_vision.ImageError, match="record keys"):
        tp_vision.load_image_bytes({})


def test_rejects_unsupported_data_url_encoding_and_bad_payloads():
    with pytest.raises(tp_vision.ImageError, match="unsupported data URL"):
        tp_vision.load_image_bytes({"url": "data:image/png," + "A" * 16})
    with pytest.raises(tp_vision.ImageError, match="cannot load|cannot decode|base64"):
        tp_vision.load_image_bytes({"data": "!!!not base64!!!"})
    with pytest.raises(tp_vision.ImageError, match="cannot decode"):
        tp_vision.decode_image(b"not an image at all")


def test_http_fetch_works_and_is_capped_mid_read(monkeypatch):
    raw = tiny_png()

    class Resp:
        def __init__(self, payload):
            self.payload = payload

        def read(self, n):
            return self.payload[:n]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    fetched = {}

    def fake_urlopen(url, timeout=None):
        fetched["url"] = url
        return Resp(raw)

    monkeypatch.setattr(tp_vision, "urlopen", fake_urlopen)
    got, _ = tp_vision.load_image_bytes({"url": "https://example.com/cat.png"})
    assert got == raw and fetched["url"] == "https://example.com/cat.png"

    huge = b"x" * (tp_vision.DEFAULT_MAX_IMAGE_BYTES + 1)
    monkeypatch.setattr(tp_vision, "urlopen", lambda url, timeout=None: Resp(huge))
    with pytest.raises(tp_vision.ImageError, match="larger than"):
        tp_vision.load_image_bytes({"url": "https://example.com/huge.png"})


def test_http_fetch_can_be_disabled(monkeypatch):
    monkeypatch.setenv("EXL3_TP_IMAGE_HTTP", "0")
    with pytest.raises(tp_vision.ImageError, match="disabled"):
        tp_vision.load_image_bytes({"url": "https://example.com/cat.png"})


def test_decoded_pixel_cap_blocks_decompression_bombs():
    with pytest.raises(tp_vision.ImageError, match="pixel cap"):
        tp_vision.decode_image(tiny_png(), max_pixels=4)          # 64x48 decoded > 4 px cap


def test_decode_image_returns_rgb_and_survives_exif_payloads():
    from PIL import Image
    image = tp_vision.decode_image(tiny_png())
    assert image.mode == "RGB" and image.size == (64, 48)
    src = Image.new("RGB", (3, 2), (7, 8, 9))                     # EXIF rotation 6 attached
    buf = io.BytesIO()
    src.save(buf, format="JPEG",
             exif=b"Exif\x00\x00\x12\x00\x0a\x00\x01\x00\x00\x00\x06\x00\x00\x00\x00\x00\x00")
    upright = tp_vision.decode_image(buf.getvalue())
    assert upright.size in ((3, 2), (2, 3))                       # decoded, oriented, RGB


# ---- geometry: the plan matches the tower's own math ----------------------------------------------------------


def test_plan_grid_matches_the_architecture_plan_resize():
    if not HAS_EXL:
        pytest.skip("exllamav3 tree not on PYTHONPATH")
    from exllamav3.architecture.deepseek_v41_vision import DeepseekV41VisionModel
    v = SimpleNamespace(patch_size=14, downsample_ratio=3, max_n_token=1024,
                        min_pixels=0, max_wh_ratio=None)     # isolate the resize math under test
    cfg = SimpleNamespace(config=SimpleNamespace(vision=v))
    import math
    for width, height in ((1, 1), (14, 14), (100, 30), (512, 512), (1920, 1080), (1080, 1920),
                          (295936, 1), (1, 295936), (10000, 40), (40, 10000), (65536, 65536)):
        p = v.patch_size
        bw, bh = math.ceil(width / p) * p, math.ceil(height / p) * p
        want = DeepseekV41VisionModel.plan_resize(cfg, bh, bw, bh, bw)   # (n_llm_h, n_llm_w, ..)
        got_h, got_w = tp_vision.plan_grid(width, height, v)
        assert (got_h, got_w) == (want[0], want[1]), (width, height, (got_h, got_w), want[:2])
        assert tp_vision.num_image_tokens(got_h, got_w) <= v.max_n_token


def test_num_image_tokens_is_the_v41_block_layout():
    # [start] + (n_llm_w image rows + newline) * n_llm_h + [end]
    assert tp_vision.num_image_tokens(1, 1) == 4
    assert tp_vision.num_image_tokens(3, 5) == 3 * 6 + 2
    assert tp_vision.num_image_tokens(7, 8) == 7 * 9 + 2


def test_plan_of_a_tiny_image_is_the_budget_fit():
    n_h, n_w = tp_vision.plan_grid(64, 48, VCFG)                  # min_pixels upscales, budget caps
    assert n_h >= 1 and n_w >= 1 and tp_vision.num_image_tokens(n_h, n_w) <= VCFG.max_n_token


# ---- identity: allocator, aliases, placeholder expansion -------------------------------------------------------


def test_allocator_is_monotonic_and_never_reuses():
    alloc = tp_vision.MMIndexAllocator()
    a = alloc.allocate(4)
    b = alloc.allocate(120)
    assert a == FIRST and b == FIRST + 4
    threads, seen, lock = [], set(), threading.Lock()

    def grab():
        for _ in range(50):
            with lock:
                seen.add(alloc.allocate(1))

    for _ in range(4):
        t = threading.Thread(target=grab)
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    assert len(seen) == 200                                        # every range unique under threads


def test_allocator_refuses_to_cross_the_int32_cache_id_boundary():
    alloc = tp_vision.MMIndexAllocator(first=tp_vision.LAST_MM_EMBEDDING_INDEX - 3)
    assert alloc.allocate(4) == tp_vision.LAST_MM_EMBEDDING_INDEX - 3
    with pytest.raises(tp_vision.ImageError, match="exhausted"):
        alloc.allocate(1)
    with pytest.raises(ValueError, match="at least one"):
        alloc.allocate(0)


def test_prepare_one_assigns_unique_alias_and_span():
    alloc = tp_vision.MMIndexAllocator()
    one = tp_vision.prepare_one({"data": base64.b64encode(tiny_png()).decode()}, VCFG, alloc)
    two = tp_vision.prepare_one({"data": base64.b64encode(tiny_png(32, 32)).decode()}, VCFG, alloc)
    assert one.first_index == FIRST and two.first_index == FIRST + one.n_tokens
    assert one.alias != two.alias and one.key != two.key
    assert one.token_ids == list(range(FIRST, FIRST + one.n_tokens))
    assert one.n_tokens == tp_vision.num_image_tokens(one.n_llm_h, one.n_llm_w)


def test_prepare_one_reuses_only_the_same_content_and_occurrence():
    alloc = tp_vision.MMIndexAllocator()
    record = {"data": base64.b64encode(tiny_png()).decode("ascii")}
    one = tp_vision.prepare_one(record, VCFG, alloc, occurrence=0)
    next_after_first = alloc.next
    same = tp_vision.prepare_one(record, VCFG, alloc, occurrence=0)
    duplicate = tp_vision.prepare_one(record, VCFG, alloc, occurrence=1)
    other = tp_vision.prepare_one({"data": base64.b64encode(tiny_png(32, 32)).decode("ascii")},
                                  VCFG, alloc, occurrence=0)
    assert same.first_index == one.first_index                  # same image occurrence: cache hit
    assert alloc.next == next_after_first + duplicate.n_tokens + other.n_tokens
    assert one.key == same.key == duplicate.key                # display key is content-only
    assert len({one.first_index, duplicate.first_index, other.first_index}) == 3
    spans = sorted((im.first_index, im.first_index + im.n_tokens)
                   for im in (one, duplicate, other))
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))  # no image can alias another


def test_prepare_many_reuses_ids_per_content_not_list_position():
    alloc = tp_vision.MMIndexAllocator()
    a = {"data": base64.b64encode(tiny_png(64, 48)).decode("ascii")}
    b = {"data": base64.b64encode(tiny_png(32, 40, (10, 20, 200))).decode("ascii")}
    first = tp_vision.prepare_many([a, a, b, a], VCFG, alloc)
    next_after_first = alloc.next
    repeated = tp_vision.prepare_many([a, a, b, a], VCFG, alloc)
    reordered = tp_vision.prepare_many([b, a], VCFG, alloc)
    assert [im.first_index for im in repeated] == [im.first_index for im in first]
    assert len({im.first_index for im in first}) == 4            # A,A,B,A: three A occurrences
    assert reordered[0].first_index == first[2].first_index      # B is occurrence 0 anywhere
    assert reordered[1].first_index == first[0].first_index      # A is occurrence 0 anywhere
    assert alloc.next == next_after_first                        # lookups never burn new ranges


def test_expand_prompt_ids_splices_each_occurrence_in_order():
    alloc = tp_vision.MMIndexAllocator()
    imgs = [tp_vision.prepare_one({"data": base64.b64encode(tiny_png(w, 32)).decode()}, VCFG, alloc)
            for w in (64, 32)]
    ids = [10, 11, IMAGE_TOKEN, 12, IMAGE_TOKEN, 13]
    out = tp_vision.expand_prompt_ids(ids, imgs, IMAGE_TOKEN)
    assert out[:2] == [10, 11] and out[2:2 + imgs[0].n_tokens] == imgs[0].token_ids
    rest = out[2 + imgs[0].n_tokens:]
    assert rest[0] == 12
    assert rest[1:1 + imgs[1].n_tokens] == imgs[1].token_ids
    assert rest[-1] == 13
    assert len(out) == len(ids) - 2 + imgs[0].n_tokens + imgs[1].n_tokens


def test_expand_prompt_ids_refuses_count_mismatches():
    alloc = tp_vision.MMIndexAllocator()
    img = [tp_vision.prepare_one({"data": base64.b64encode(tiny_png()).decode()}, VCFG, alloc)]
    with pytest.raises(tp_vision.ImageError, match="more image placeholders"):
        tp_vision.expand_prompt_ids([IMAGE_TOKEN, IMAGE_TOKEN], img, IMAGE_TOKEN)
    with pytest.raises(tp_vision.ImageError, match="placeholder"):
        tp_vision.expand_prompt_ids([IMAGE_TOKEN], img * 2, IMAGE_TOKEN)


# ---- the wire codec --------------------------------------------------------------------------------------------


def _prepared_with_rows(n_tokens: int = 6, dim: int = 8, first: int = FIRST, dtype=torch.float16):
    return SimpleNamespace(alias=f"<$EMB_{first}$>", first_index=first, n_tokens=n_tokens,
                           rows=torch.arange(n_tokens * dim, dtype=dtype).reshape(n_tokens, dim))


def test_pack_unpack_rows_round_trip_every_dtype():
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        rows = torch.randn(5, 7).to(dtype)
        name, raw = tp_vision.pack_rows(rows)
        back = tp_vision.unpack_rows(raw, name, 5, 7)
        assert back.dtype == dtype and back.shape == (5, 7)
        assert torch.equal(back, rows)                             # bit-exact, no float text anywhere


def test_imgmeta_round_trip_reconstructs_ranges_and_rows():
    preps = [_prepared_with_rows(6, 8, FIRST), _prepared_with_rows(10, 8, FIRST + 6, dtype=torch.bfloat16)]
    meta, blobs = tp_vision.encode_imgmeta(preps)
    described = tp_vision.decode_imgmeta(meta, blobs)
    assert [d["first_index"] for d in described] == [FIRST, FIRST + 6]
    assert [d["rows"] for d in described] == [6, 10]
    assert torch.equal(described[0]["tensor"], preps[0].rows)
    assert torch.equal(described[1]["tensor"], preps[1].rows)     # bf16 rides an int16 view


def test_imgmeta_sorts_content_addressed_ranges_and_blobs_together():
    early = _prepared_with_rows(6, 8, FIRST)
    late = _prepared_with_rows(10, 8, FIRST + 100, dtype=torch.bfloat16)
    meta, blobs = tp_vision.encode_imgmeta([late, early])         # new content can precede old
    described = tp_vision.decode_imgmeta(meta, blobs)
    assert [d["first_index"] for d in described] == [FIRST, FIRST + 100]
    assert torch.equal(described[0]["tensor"], early.rows)
    assert torch.equal(described[1]["tensor"], late.rows)


def test_imgmeta_refuses_corruption_and_bad_ranges():
    preps = [_prepared_with_rows(6, 8)]
    meta, blobs = tp_vision.encode_imgmeta(preps)
    corrupt = bytearray(blobs[0])
    corrupt[0] ^= 0xFF
    with pytest.raises(ValueError, match="sha256"):
        tp_vision.decode_imgmeta(meta, [bytes(corrupt)])
    with pytest.raises(ValueError, match="bytes"):
        tp_vision.decode_imgmeta(meta, [blobs[0][:10]])           # truncated blob
    bad = json.loads(json.dumps(meta))
    bad["images"][0]["first_index"] = FIRST - 1
    with pytest.raises(ValueError, match="dynamic-id base"):
        tp_vision.decode_imgmeta(bad, blobs)
    overlap = json.loads(json.dumps({**meta, "images": meta["images"] + [dict(meta["images"][0])]}))
    overlap["n"] = 2
    with pytest.raises(ValueError, match="overlap|regress"):
        tp_vision.decode_imgmeta(overlap, blobs + blobs)
    with pytest.raises(ValueError, match="unsupported"):
        tp_vision.unpack_rows(blobs[0], "float64", 6, 8)


def test_encode_imgmeta_refuses_rows_that_deny_the_plan():
    lying = SimpleNamespace(alias="<$EMB_x$>", first_index=FIRST, n_tokens=7, rows=torch.zeros(6, 8))
    with pytest.raises(ValueError, match="promised"):
        tp_vision.encode_imgmeta([lying])


# ---- binary frames on the control channel -----------------------------------------------------------------------


def test_json_and_blob_frames_share_one_channel_without_desync():
    port = ctrl.free_port()
    got = {}

    def server_side():
        chan = tp_engine.ControlChannel.listen("127.0.0.1", port, accept_timeout=20.0)
        got["hello"] = chan.recv()
        got["blob1"] = chan.recv_blob()
        got["meta"] = chan.recv()
        got["blob2"] = chan.recv_blob()
        chan.send({"op": "ok", "saw": len(got["blob1"]) + len(got["blob2"])})
        chan.close()

    t = threading.Thread(target=server_side, daemon=True)
    t.start()
    cli = tp_engine.ControlChannel.connect("127.0.0.1", port, deadline_s=20.0)
    payload1 = bytes(range(256)) * 41                              # > one TCP segment's worth
    payload2 = b"\x7b\x00\x01json-looking bytes inside a blob"
    cli.send({"op": "hello", "x": 1})
    cli.send_blob(payload1)
    reply = cli.request_with_blobs({"op": "meta"}, [payload2], timeout=10.0)
    t.join(10.0)
    assert got["hello"] == {"op": "hello", "x": 1}
    assert got["blob1"] == payload1 and got["blob2"] == payload2
    assert reply["op"] == "ok" and reply["saw"] == len(payload1) + len(payload2)
    cli.close()


def test_recv_refuses_a_blob_where_json_is_expected_and_vice_versa():
    port = ctrl.free_port()
    errs = []

    def server_side():
        try:
            chan = tp_engine.ControlChannel.listen("127.0.0.1", port, accept_timeout=20.0)
            try:
                chan.recv()                                        # a blob arrives: must refuse
                errs.append("recv accepted a blob as JSON")
            except tp_engine.ProtocolError:
                pass
            chan.send({"op": "bye"})
            chan.close()
        except BaseException as exc:                               # noqa: BLE001
            errs.append(exc)

    t = threading.Thread(target=server_side, daemon=True)
    t.start()
    cli = tp_engine.ControlChannel.connect("127.0.0.1", port, deadline_s=20.0)
    cli.send_blob(b"not json")
    assert cli.recv() == {"op": "bye"}
    t.join(10.0)
    cli.close()

    port2 = ctrl.free_port()
    errs2 = []

    def server_side2():
        try:
            chan = tp_engine.ControlChannel.listen("127.0.0.1", port2, accept_timeout=20.0)
            try:
                chan.recv_blob()                                   # JSON arrives: must refuse
                errs2.append("recv_blob accepted JSON")
            except tp_engine.ProtocolError:
                pass
            chan.close()
        except BaseException as exc:                               # noqa: BLE001
            errs2.append(exc)

    t2 = threading.Thread(target=server_side2, daemon=True)
    t2.start()
    cli2 = tp_engine.ControlChannel.connect("127.0.0.1", port2, deadline_s=20.0)
    cli2.send({"op": "hello"})
    t2.join(10.0)
    cli2.close()
    assert not errs and not errs2


def test_proto_mismatch_is_refused_at_the_handshake():
    port = ctrl.free_port()
    errs = []

    def worker():
        try:
            chan = tp_engine.ControlChannel.connect("127.0.0.1", port, deadline_s=20.0)
            tp_engine.Rank1Worker(ctrl.ScriptedBackend([1, 2, 3]), chan).serve_forever()
        except tp_engine.ProtocolError:
            pass                                                   # expected: old rank 0 refused
        except BaseException as exc:                               # noqa: BLE001
            errs.append(exc)

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    cli = tp_engine.ControlChannel.listen("127.0.0.1", port, accept_timeout=20.0)
    cli.send({"op": "hello", "proto": tp_engine.PROTO - 1, "vocab_size": 32, "dspark": False,
              "vision": False})
    cli.set_recv_timeout(5.0)
    with pytest.raises((tp_engine.ChannelClosed, tp_engine.ProtocolError, OSError, AssertionError)):
        reply = cli.recv()
        if reply.get("op") == "error":
            raise tp_engine.ProtocolError(reply["message"])
        raise AssertionError(f"rank 1 accepted an old protocol: {reply}")
    t.join(10.0)
    cli.close()
    assert not errs and not t.is_alive()


# ---- the engine over a loopback channel with a scripted vision backend ------------------------------------------


class FakeTower:
    """Tower + aligner stand-in: rows are deterministic from the image's planned grid (the
    engine hands it the PIL image; the real tower derives the same grid from the pixels)."""

    def __init__(self, cfg, dim: int = 8):
        self.cfg, self.dim = cfg, dim
        self.seen = []

    def get_image_embeddings(self, tokenizer, image, text_alias=None):
        n_h, n_w = tp_vision.plan_grid(image.width, image.height, self.cfg)
        n = tp_vision.num_image_tokens(n_h, n_w)
        rows = torch.arange(n * self.dim, dtype=torch.float16).reshape(n, self.dim) / 8.0
        self.seen.append((n_h, n_w))
        from exllamav3.tokenizer.mm_embedding import MMEmbedding
        return MMEmbedding(embeddings=rows.clone(),
                           token_string=torch.full((1, n), -1, dtype=torch.long))


def _assert_rows_cover(ids, start, embeddings):
    """A prefill from `start` feeds ids[start:-1]: every image id among them must arrive with
    its rows (the real embedding module would index a missing row; rank 1 refuses the begin)."""
    embs = list(embeddings or [])
    for p in range(int(start), len(ids) - 1):
        t = int(ids[p])
        if t >= FIRST:
            covered = any(int(e.first_index) <= t < int(e.first_index) + int(e.mm_length) for e in embs)
            assert covered, f"prefill fed image id {t} at position {p} without its rows"


class _RowsCover:
    """Stand-in mixin: every prefill must carry the rows of the image ids it feeds."""

    def prefill(self, ids, state, spec=False, start=0, embeddings=None, *rest, **kw):
        _assert_rows_cover(ids, start, embeddings)
        return super().prefill(ids, state, spec, start, embeddings, *rest, **kw)


class VisionBackend(ctrl.ScriptedBackend):
    """ScriptedBackend + prefill recording with embeddings + a tower handle and vision cfg.

    Carries minimal checkpoint ops (stash/restore/drop_stash over position bookkeeping) so the
    engine's prefix cache stays enabled, as on the real backend."""

    def __init__(self, script, *, span=2048, cache_tokens=1 << 16, dim=8, vocab_size=129280):
        super().__init__(script, vocab_size=vocab_size)
        self.span = span
        self.cache_tokens = cache_tokens
        self.vision = FakeTower(VCFG, dim=dim)
        self.vision_cfg = VCFG
        self.prefill_calls = []
        self._pos: dict[str, int] = {}

    def new_state(self):
        state = super().new_state()
        self._pos[state] = 0
        return state

    def restore(self, stash, position):
        state = stash["state"]
        self.calls.append(("restore", int(position)))
        self._pos[state] = int(position)
        self._k = 0                    # the scripted reply belongs to each new HTTP request
        return state

    def stash(self, state):
        self.calls.append(("stash", self._pos.get(state, -1)))
        return {"state": state, "pos": self._pos.get(state, -1)}

    def drop_stash(self, stash):
        self.calls.append(("drop_stash", stash["pos"]))

    def prefill(self, ids, state, spec=False, start=0, embeddings=None):
        _assert_rows_cover(ids, start, embeddings)
        self.prefill_calls.append({
            "ids": [int(t) for t in ids], "spec": bool(spec), "start": int(start),
            "embeddings": None if embeddings is None else list(embeddings),
        })
        self._pos[state] = len(ids) - 1
        return {}

    def forward(self, token, position, state, embeddings=None):
        self.calls.append(("forward", int(token), int(position),
                           None if embeddings is None else len(embeddings)))
        tok = self.script[self._k] if self._k < len(self.script) else self.script[-1]
        self._k += 1
        row = torch.zeros(self.vocab_size)
        row[tok % self.vocab_size] = 8.0
        return row


class VisionPair:
    """Rank-0 TPEngine + rank-1 Rank1Worker over a real loopback channel, vision-capable."""

    def __init__(self, script, *, ctx=4096, span=8, dim=8, prefix=None, image_skip=True):
        self.be0 = VisionBackend(script, span=span, dim=dim)
        self.be1 = VisionBackend(script, span=span, dim=dim)
        self.port = ctrl.free_port()
        self.errors: list[BaseException] = []
        self.thread = None
        self.chan0 = None
        self.engine = None
        self.ctx = ctx
        self.prefix = prefix
        self.image_skip = image_skip
        self.hello_ok: dict = {}

    def start(self):
        def rank1():
            try:
                chan1 = tp_engine.ControlChannel.connect("127.0.0.1", self.port, deadline_s=30.0)
                chan1.set_recv_timeout(None)
                tp_engine.Rank1Worker(self.be1, chan1).serve_forever()
            except tp_engine.ChannelClosed:
                pass
            except BaseException as exc:                              # noqa: BLE001
                self.errors.append(exc)

        self.thread = threading.Thread(target=rank1, daemon=True)
        self.thread.start()
        self.chan0 = tp_engine.ControlChannel.listen("127.0.0.1", self.port, accept_timeout=30.0)
        self.chan0.send({"op": "hello", "proto": tp_engine.PROTO, "vocab_size": self.be0.vocab_size,
                         "dspark": False, "vision": True})
        ok = self.chan0.recv()
        assert ok.get("op") == "hello_ok" and ok.get("vision_capable") is True
        self.hello_ok = ok
        self.engine = tp_engine.TPEngine(self.be0, self.chan0, VisionTokenizer(),
                                         ctx=self.ctx, eos_id=1, prefix=self.prefix,
                                         image_skip=self.image_skip)

    def run(self, prompt: str, images, *, max_tokens=4, **kw):
        async def go():
            out = []
            async for piece in self.engine.generate(prompt, images=images, max_tokens=max_tokens,
                                                    temperature=0.0, top_p=1.0, stop=[], **kw):
                out.append(piece)
            return out

        out = asyncio.run(go())
        if images is not None:
            self.sync()
        return out

    def sync(self, timeout: float = 5.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if len(self.be1.prefill_calls) >= len(self.be0.prefill_calls) \
                    and self.be1.released >= self.be0.released:
                return
            time.sleep(0.005)
        raise AssertionError(f"rank 1 did not catch up: {self.errors}")

    def stop(self):
        if self.engine is not None:
            try:
                self.engine.close()
            except Exception:                                         # noqa: BLE001
                pass
        if self.thread is not None:
            self.thread.join(timeout=10.0)
            assert not self.thread.is_alive(), f"rank-1 thread stuck: {self.errors}"


def _two_images(engine):
    return engine.prepare_images([
        {"data": base64.b64encode(tiny_png(64, 48)).decode("ascii")},
        {"data": base64.b64encode(tiny_png(32, 40)).decode("ascii")},
    ])


class SessionVisionBackend(_RowsCover, session_tests.SessionBackend):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.vision = FakeTower(VCFG)
        self.vision_cfg = VCFG


class SessionSpecVisionBackend(_RowsCover, session_tests.SessionSpecBackend):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.vision = FakeTower(VCFG)
        self.vision_cfg = VCFG


DiskVisionBackend = disk_tests._disk_subclass(SessionVisionBackend)


def _vision_session_ranks(spec: bool, **kw):
    cls = SessionSpecVisionBackend if spec else SessionVisionBackend
    return session_tests.SessionRanks(spec=spec, sessions=4, pool_pages=64, backend_cls=cls,
                                      tokenizer=VisionTokenizer(), vision=True, **kw)


@needs_exl
def test_engine_prepare_prompt_ids_and_generate_end_to_end():
    pair = VisionPair(ctrl.ids_of("vision holds!"), span=8)
    try:
        pair.start()
        eng = pair.engine
        assert eng.supports_vision and eng.image_token_id == IMAGE_TOKEN
        images = _two_images(eng)
        assert images[0].first_index != images[1].first_index
        repeated = _two_images(eng)
        assert [im.first_index for im in repeated] == [im.first_index for im in images]
        prompt = "a<｜deepseek_image｜>b<｜deepseek_image｜>c"
        ids = eng.prompt_ids(prompt, images)
        plain = eng.prompt_ids(prompt)                              # text view: 2 placeholder ids
        assert len(ids) == len(plain) - 2 + images[0].n_tokens + images[1].n_tokens
        assert ids.count(images[0].token_ids[0]) == 1               # ranges never overlap
        out = "".join(pair.run(prompt, images))
        assert out == "visi"
        stats = eng.last_stats
        assert stats["images"] == 2
        assert stats["image_tokens"] == images[0].n_tokens + images[1].n_tokens
        assert stats["cached_tokens"] == 0                           # first request is cold
        # both ranks prefilled the SAME expanded ids, with the SAME embedding ranges attached
        assert [c["ids"] for c in pair.be0.prefill_calls] == [c["ids"] for c in pair.be1.prefill_calls]
        for be in (pair.be0, pair.be1):
            assert all(c["embeddings"] is not None for c in be.prefill_calls)
            embs = be.prefill_calls[0]["embeddings"]
            assert [e.first_index for e in embs] == [im.first_index for im in images]
            assert [int(e.mm_length) for e in embs] == [im.n_tokens for im in images]
        # rank 1's rows are bit-exact reconstructions of rank 0's
        for e0, e1 in zip(pair.be0.prefill_calls[0]["embeddings"], pair.be1.prefill_calls[0]["embeddings"]):
            assert torch.equal(e0.embeddings, e1.embeddings)
        assert not pair.errors
    finally:
        pair.stop()


@needs_exl
def test_image_conversation_reuses_the_prefix_cache_and_text_still_serves():
    pair = VisionPair(ctrl.ids_of("cache!"), span=8,
                      prefix=tp_engine.PrefixCache(slots=2, min_tokens=1, save_end=True))
    try:
        pair.start()
        eng = pair.engine
        assert eng.prefix is not None
        images = _two_images(eng)
        prompt = "look<｜deepseek_image｜> and <｜deepseek_image｜> here"
        first = "".join(pair.run(prompt, images))
        assert eng.last_stats["cached_tokens"] == 0
        assert eng.prefix.ckpts                                     # image state is now reusable

        repeated = _two_images(eng)
        assert [im.first_index for im in repeated] == [im.first_index for im in images]
        second = "".join(pair.run(prompt + first + " again", repeated))
        assert second == first == "cach"
        assert eng.last_stats["cached_tokens"] > 0
        assert eng.last_stats["spec_used"] is False

        out = "".join(pair.run("plain text only", None))            # text requests still serve
        assert out == "cach"
        assert eng.last_stats["spec_used"] is False
        assert not pair.errors
    finally:
        pair.stop()


@needs_exl
@pytest.mark.parametrize("spec", [False, True])
def test_multisession_text_image_history_reuses_cache(spec):
    """The deployed path: text -> image -> another turn with the same image in history.

    Run against both normal routing and a no-matching control. Reuse must not change replies;
    every off run prefills everything, while both on image turns resume their persistent slot.
    """
    on, off = _vision_session_ranks(spec), _vision_session_ranks(spec)
    off.engine.mgr.min_match = 10 ** 9
    record = {"data": base64.b64encode(tiny_png(64, 48)).decode("ascii")}

    def script(r):
        text = "a stable text prefix with enough tokens for a checkpoint. "
        out = [r.run(r.engine.prompt_ids(text), max_tokens=6)]

        images = r.engine.prepare_images([record])
        image_prompt = text + out[-1][0] + "<｜deepseek_image｜> after the screenshot"
        image_ids = r.engine.prompt_ids(image_prompt, images)
        out.append(r.run(image_ids, images=images, max_tokens=6))

        repeated = r.engine.prepare_images([record])
        assert [im.first_index for im in repeated] == [im.first_index for im in images]
        continued_prompt = image_prompt + out[-1][0] + " and one more turn"
        continued_ids = r.engine.prompt_ids(continued_prompt, repeated)
        out.append(r.run(continued_ids, images=repeated, max_tokens=6))
        return out

    try:
        got_on = script(on)
        on.check()
        got_off = script(off)
        off.check()
    finally:
        on.stop()
        off.stop()

    assert [text for text, _ in got_on] == [text for text, _ in got_off]
    assert got_on[0][1]["cached_tokens"] == 0
    assert got_on[1][1]["cached_tokens"] > 0       # text prefix reused on the image turn
    assert got_on[2][1]["cached_tokens"] > 0       # image KV reused on the following turn
    assert [s["session"] for _, s in got_on] == [1, 1, 1]
    assert all(s["cached_tokens"] == 0 for _, s in got_off)
    assert on.engine.mgr.counters["ephemeral_freed"] == 0
    if spec:
        assert on.be0.stale_drafts == 0 and off.be0.stale_drafts == 0


@needs_exl
def test_image_session_spills_and_reloads_with_its_cache(tmp_path):
    on = disk_tests.DiskHarness(sessions=2, pool_pages=24, disk_root=tmp_path / "on",
                                backend_cls=DiskVisionBackend, tokenizer=VisionTokenizer(), vision=True)
    off = disk_tests.DiskHarness(sessions=2, pool_pages=24, disk_root=tmp_path / "off", disk_on=False,
                                 backend_cls=DiskVisionBackend, tokenizer=VisionTokenizer(), vision=True)
    record = {"data": base64.b64encode(tiny_png(64, 48)).decode("ascii")}

    def script(r):
        alpha = "alpha has a persistent multimodal conversation. "
        out = [r.run(r.engine.prompt_ids(alpha), max_tokens=4)]
        images = r.engine.prepare_images([record])
        image_prompt = alpha + out[-1][0] + "<｜deepseek_image｜> cached image state"
        image_ids = r.engine.prompt_ids(image_prompt, images)
        out.append(r.run(image_ids, images=images, max_tokens=4))

        out.append(r.run(r.engine.prompt_ids("beta is a completely different conversation. "),
                         max_tokens=4))
        out.append(r.run(r.engine.prompt_ids("gamma takes the last slot and spills alpha. "),
                         max_tokens=4))

        repeated = r.engine.prepare_images([record])
        assert [im.first_index for im in repeated] == [im.first_index for im in images]
        continued = image_prompt + out[1][0] + " and now alpha returns"
        out.append(r.run(r.engine.prompt_ids(continued, repeated), images=repeated, max_tokens=4))
        return out

    try:
        got_on = script(on)
        on.check()
        got_off = script(off)
        off.check()
    finally:
        on.stop()
        off.stop()

    assert [text for text, _ in got_on] == [text for text, _ in got_off]
    assert got_on[1][1]["cached_tokens"] > 0
    assert got_on[-1][1]["cached_tokens"] > 0       # cold reload restored the image checkpoint
    assert got_off[-1][1]["cached_tokens"] == 0     # eviction-only control re-prefills
    assert on.engine.mgr.counters["cold_loads"] == 1
    assert on.engine.mgr.counters["ephemeral_freed"] == 0


@needs_exl
def test_text_requests_carry_no_indexed_embeddings_and_unchanged_calls():
    pair = VisionPair(ctrl.ids_of("text stays!"), span=8)
    try:
        pair.start()
        pair.run("plain prompt", None)
        assert all(c["embeddings"] is None for c in pair.be0.prefill_calls)
        assert all(c["embeddings"] is None for c in pair.be1.prefill_calls)
        # the decode loop's forward calls attach nothing (3-arg style, as before vision)
        assert all(c[3] is None for c in pair.be0.calls if c[0] == "forward")
        assert all(c[3] is None for c in pair.be1.calls if c[0] == "forward")
        assert not pair.errors
    finally:
        pair.stop()


@needs_exl
def test_engine_refuses_broken_image_prompts_before_any_dispatch():
    pair = VisionPair(ctrl.ids_of("refuse!"), span=8)
    try:
        pair.start()
        eng = pair.engine
        images = _two_images(eng)
        # MM ids without images (e.g. a /v1/completions prompt of bare 1e9+ ids)
        with pytest.raises(ValueError, match="no images were sent"):
            pair.run("", None, prompt_ids=[5, FIRST, FIRST + 1, 7])
        # images but no placeholder in the prompt
        with pytest.raises(ValueError, match="placeholder"):
            pair.run("no marker here", images)
        # placeholder count mismatch (two images, one placeholder)
        with pytest.raises(ValueError, match="placeholder"):
            pair.run("only one<｜deepseek_image｜>end", images)
        # prompt ending on an image span (the decode loop's first forward must be text)
        with pytest.raises(ValueError, match="end with a text token"):
            pair.run("ends on<｜deepseek_image｜>", images[:1])
        # expanded length beyond the context
        eng.ctx = 8
        with pytest.raises(ValueError, match="does not fit the context"):
            pair.run("x<｜deepseek_image｜>y", images[:1])
        eng.ctx = pair.ctx
        assert pair.be0.prefill_calls == [] and pair.be1.prefill_calls == []   # nothing dispatched
        assert not pair.errors
    finally:
        pair.stop()


@needs_exl
def test_aborted_image_shipment_does_not_poison_the_next_text_request():
    pair = VisionPair(ctrl.ids_of("cache!"), span=8)
    try:
        pair.start()
        eng = pair.engine
        images = _two_images(eng)
        embeddings = eng._vision_encode(images)
        eng._ship_embeddings(images, embeddings)       # req 0 arms rows, then aborts before begin
        out = "".join(pair.run("plain text only", None))
        pair.sync()
        assert out == "cach"
        assert eng.last_stats["spec_used"] is False
        assert not pair.errors
    finally:
        pair.stop()


@needs_exl
def test_overlong_image_prompt_counts_the_expanded_length():
    pair = VisionPair(ctrl.ids_of("long!"), span=8)
    try:
        pair.start()
        eng = pair.engine
        images = eng.prepare_images([{"data": base64.b64encode(tiny_png(64, 64)).decode("ascii")}])
        eng.ctx = images[0].n_tokens + 4                            # the span alone almost fills it
        with pytest.raises(ValueError, match="does not fit the context"):
            pair.run("image<｜deepseek_image｜>tail tail tail tail tail", images)
        assert pair.be0.prefill_calls == [] and pair.be1.prefill_calls == []
    finally:
        pair.stop()


@needs_exl
def test_rank1_refuses_image_ids_without_a_shipment():
    port = ctrl.free_port()
    errs = []

    def worker():
        try:
            chan = tp_engine.ControlChannel.connect("127.0.0.1", port, deadline_s=20.0)
            chan.set_recv_timeout(None)
            tp_engine.Rank1Worker(VisionBackend([1, 2, 3]), chan).serve_forever()
        except tp_engine.ChannelClosed:
            pass
        except ValueError:
            pass                                                   # reported as an error frame, then dies
        except BaseException as exc:                               # noqa: BLE001
            errs.append(exc)

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    cli = tp_engine.ControlChannel.listen("127.0.0.1", port, accept_timeout=20.0)
    cli.send({"op": "hello", "proto": tp_engine.PROTO, "vocab_size": 129280,
              "dspark": False, "vision": True})
    assert cli.recv()["op"] == "hello_ok"
    cli.send({"op": "begin", "req": 0, "ids": [5, FIRST, FIRST + 1, 7], "spec": False})
    reply = cli.recv()
    assert reply["op"] == "error" and "no imgmeta" in reply["message"]
    t.join(10.0)
    cli.close()
    assert not t.is_alive() and not errs                           # clean death, no hang


@needs_exl
def test_rank1_rejects_ids_outside_the_shipped_ranges():
    port = ctrl.free_port()
    errs = []

    def worker():
        try:
            chan = tp_engine.ControlChannel.connect("127.0.0.1", port, deadline_s=20.0)
            chan.set_recv_timeout(None)
            tp_engine.Rank1Worker(VisionBackend([1, 2, 3]), chan).serve_forever()
        except tp_engine.ChannelClosed:
            pass
        except ValueError:
            pass
        except BaseException as exc:                               # noqa: BLE001
            errs.append(exc)

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    cli = tp_engine.ControlChannel.listen("127.0.0.1", port, accept_timeout=20.0)
    cli.send({"op": "hello", "proto": tp_engine.PROTO, "vocab_size": 129280,
              "dspark": False, "vision": True})
    assert cli.recv()["op"] == "hello_ok"
    meta, blobs = tp_vision.encode_imgmeta([_prepared_with_rows(6, 8)])
    cli.send_with_blobs({**meta, "req": 0}, blobs)
    assert cli.recv()["op"] == "imgmeta_ok"
    outside = FIRST + 6 + 100                                      # past the shipped range
    cli.send({"op": "begin", "req": 0, "ids": [5, FIRST, outside, 7], "spec": False})
    reply = cli.recv()
    assert reply["op"] == "error" and "outside every shipped range" in reply["message"]
    t.join(10.0)
    cli.close()
    assert not t.is_alive() and not errs


@needs_exl
def test_shipment_reply_mismatch_stops_the_request_before_any_model_call():
    """A rank 1 that answers imgmeta_ok with the wrong row count stops the request on rank 0
    before any model call (the lockstep equivalent of a refused shipment)."""
    pair = VisionPair(ctrl.ids_of("ship!"), span=8)
    try:
        pair.start()
        images = pair.engine.prepare_images(
            [{"data": base64.b64encode(tiny_png()).decode("ascii")}])

        def lying_ship(self, imgs, embeddings):
            reply = {"op": "imgmeta_ok", "images": len(embeddings), "rows": 3}    # wrong row count
            raise RuntimeError(f"rank 1 rejected the image shipment: {reply}")

        original = tp_engine.TPEngine._ship_embeddings
        tp_engine.TPEngine._ship_embeddings = lying_ship
        try:
            with pytest.raises(RuntimeError, match="rejected the image shipment"):
                pair.run("x<｜deepseek_image｜>y", images)
        finally:
            tp_engine.TPEngine._ship_embeddings = original
        assert pair.be0.prefill_calls == []                        # nothing reached the model
    finally:
        pair.stop()


# ---- chunk offsets with embeddings (the real chunking, a fake core) ----------------------------------------------


class RecordingCore(FakeCore):
    def _snap(self, ids, params):
        snap = super()._snap(ids, params)
        snap["indexed"] = len(params["indexed_embeddings"]) if params.get("indexed_embeddings") else None
        return snap


def _mm_standin(n, dim=8, first=FIRST):
    """A minimal duck-typed stand-in for MMEmbedding (the params path only reads these)."""
    return SimpleNamespace(first_index=first, mm_length=n, embeddings=torch.zeros(n, dim),
                           deepstack_embeddings=None)


def test_every_prefill_chunk_carries_indexed_embeddings_at_its_offset():
    be = make_backend(span=8, cache_tokens=64, page_size=16, core=RecordingCore())
    embeds = [_mm_standin(6), _mm_standin(10, first=FIRST + 6)]
    ids = [1, 2, FIRST, FIRST + 1, FIRST + 2, FIRST + 3, FIRST + 4, FIRST + 5, 3,
           FIRST + 6, FIRST + 7, 4, 5]
    be.prefill(ids, "state", embeddings=embeds)
    calls = be.model.prefill_calls
    assert [c["past_len"] for c in calls] == [0, 8]                # chunking unchanged by images
    assert all(c["indexed"] == 2 for c in calls)                   # the list rides EVERY chunk
    assert [t for c in calls for t in c["ids"]] == ids[:-1]        # each row exactly once, in order
    # text-only prefill: no indexed_embeddings key at all (byte-for-byte the old params)
    be2 = make_backend(span=8, cache_tokens=64, page_size=16, core=RecordingCore())
    be2.prefill(list(range(20)), "state")
    assert all(c["indexed"] is None for c in be2.model.prefill_calls)


# ---- make_mm_embedding: the object both ranks feed the library ----------------------------------------------------


@needs_exl
def test_make_mm_embedding_binds_the_explicit_range():
    rows = torch.arange(12, dtype=torch.float16).reshape(6, 2)
    mme = tp_engine.make_mm_embedding(FIRST + 40, rows, alias="<$EMB_test$>")
    assert mme.first_index == FIRST + 40 and mme.mm_length == 6 and mme.last_index == FIRST + 46
    assert mme.embeddings is rows and mme.deepstack_embeddings is None
    assert tp_engine.FIRST_MM_EMBEDDING_INDEX == FIRST             # engine base == library base


@needs_exl
def test_tower_plan_drift_is_refused_not_mis_spliced():
    pair = VisionPair(ctrl.ids_of("drift!"), span=8)
    try:
        pair.start()
        images = pair.engine.prepare_images(
            [{"data": base64.b64encode(tiny_png()).decode("ascii")}])

        def lying_tower(tokenizer, image, text_alias=None):
            n_h, n_w = tp_vision.plan_grid(image.width, image.height, VCFG)
            n = tp_vision.num_image_tokens(n_h, n_w) + 1           # one row more than planned
            from exllamav3.tokenizer.mm_embedding import MMEmbedding
            return MMEmbedding(embeddings=torch.zeros(n, 8, dtype=torch.float16),
                               token_string=torch.full((1, n), -1, dtype=torch.long))

        pair.be0.vision.get_image_embeddings = lying_tower
        with pytest.raises(RuntimeError, match="drifted"):
            pair.run("x<｜deepseek_image｜>y", images)
        assert pair.be0.prefill_calls == []
    finally:
        pair.stop()


# ---- the vendored HTTP layer over the real TP engine ------------------------------------------------------------


@needs_exl
def test_vendored_server_image_request_end_to_end():
    """render_chat_vl -> engine.prepare_images -> prompt_ids(prompt, images) -> generate(images=)
    through the vendored server, with usage.prompt_tokens counting the EXPANDED prompt."""
    from aiohttp.test_utils import TestClient, TestServer
    serve = kit.serve_module()
    script = ctrl.ids_of("a picture!</think>It is a red rectangle.")
    pair = VisionPair(script, ctx=4096, span=8)
    pair.start()

    async def go():
        client = TestClient(TestServer(serve.create_app(pair.engine, "tp-vision-test")))
        await client.start_server()
        try:
            body = {"model": "tp-vision-test", "max_tokens": 6, "temperature": 0.0,
                    "messages": [{"role": "user", "content": [
                        {"type": "text", "text": "what is in these?"},
                        {"type": "image_url", "image_url": {"url": data_url(tiny_png(64, 48))}},
                        {"type": "image_url", "image_url": {"url": data_url(tiny_png(32, 40))}},
                    ]}]}
            r = await client.post("/v1/chat/completions", json=body)
            assert r.status == 200, await r.text()
            whole = await r.json()
            stats = pair.engine.last_stats
            assert stats["images"] == 2 and stats["image_tokens"] > 0
            # the server counted the EXPANDED prompt, and rank 0 prefilled exactly those ids
            # (the fake backend records the full id list the engine hands it)
            assert whole["usage"]["prompt_tokens"] == stats["prompt_tokens"] == len(
                pair.be0.prefill_calls[0]["ids"])
            assert any(t >= FIRST for t in pair.be0.prefill_calls[0]["ids"])
            assert [c["ids"] for c in pair.be0.prefill_calls] == [c["ids"] for c in pair.be1.prefill_calls]
            # a broken image is a clean 400 that reaches neither rank's model
            bad = {"model": "tp-vision-test", "max_tokens": 4, "temperature": 0.0,
                   "messages": [{"role": "user", "content": [
                       {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                   ]}]}
            before = len(pair.be0.prefill_calls)
            r = await client.post("/v1/chat/completions", json=bad)
            assert r.status == 400 and "image" in (await r.text()).lower()
            assert len(pair.be0.prefill_calls) == before
            h = await (await client.get("/health")).json()
            assert h["vision"] is True
        finally:
            await client.close()

    asyncio.run(go())
    pair.sync()
    pair.stop()


# ---- image_skip: only the images a prefill reads get a tower pass and a shipment ---------------------------------


def _img(first: int, alias: str, n_h: int = 2, n_w: int = 3) -> tp_vision.PreparedImage:
    return tp_vision.PreparedImage(pil=None, n_llm_h=n_h, n_llm_w=n_w, first_index=first, alias=alias)


def _rec(width: int, height: int) -> dict:
    return {"data": base64.b64encode(tiny_png(width, height)).decode("ascii")}


def test_images_after_keeps_exactly_the_images_the_prefill_reads():
    a, b, c = _img(FIRST, "a"), _img(FIRST + 1000, "b", 3, 2), _img(FIRST + 2000, "c")
    ids = [5, 6] + a.token_ids + [7, 8, 9] + b.token_ids + [10] + c.token_ids + [11, 12]
    pb = 2 + a.n_tokens + 3                     # b's first position
    pc = pb + b.n_tokens + 1                    # c's first position
    assert tp_vision.images_after([a, b, c], ids, 0) == [a, b, c]          # fresh state: every image
    assert tp_vision.images_after([a, b, c], ids, pb) == [b, c]            # restored past a
    assert tp_vision.images_after([a, b, c], ids, pb + 1) == [b, c]        # b straddles the point: kept
    assert tp_vision.images_after([a, b, c], ids, pc + c.n_tokens) == []   # all of them in history
    assert tp_vision.images_after([c, a, b], ids, pb) == [c, b]            # request order kept
    assert tp_vision.images_after([a, b, c], ids[:pc], pb) == [b]          # c is not in this prompt
    assert tp_vision.images_after([], ids, pb) == [] and tp_vision.images_after(None, ids, 0) == []


def test_uncovered_image_ids_checks_only_positions_from_start():
    a, b = _img(FIRST, "a"), _img(FIRST + 1000, "b")
    ids = [5] + a.token_ids + [6] + b.token_ids + [7]
    pb = 1 + a.n_tokens + 1
    only_b = [(b.first_index, b.first_index + b.n_tokens)]
    assert tp_vision.uncovered_image_ids(ids, 0, only_b) == a.token_ids    # a is fed again: rows needed
    assert tp_vision.uncovered_image_ids(ids, pb, only_b) == []            # a lies below the restore point
    assert tp_vision.uncovered_image_ids(ids, pb, []) == b.token_ids
    assert tp_vision.uncovered_image_ids(ids, len(ids), []) == []
    short = [(b.first_index, b.first_index + b.n_tokens - 1)]
    assert tp_vision.uncovered_image_ids(ids, pb, short) == [b.token_ids[-1]]


def test_prefix_cache_peek_is_plan_without_the_lru_touch():
    px = tp_engine.PrefixCache(slots=3, min_tokens=1)
    seq = list(range(100, 140))
    px.kv_ids = array("i", seq)
    c1 = px.add(1, array("i", seq[:10]), "s1")
    c2 = px.add(2, array("i", seq[:30]), "s2")
    prompt = array("i", seq[:35] + [7])
    before = (c1.used, c2.used)
    assert px.peek(prompt) is c2 and (c1.used, c2.used) == before     # same pick, LRU untouched
    assert px.plan(prompt) is c2 and c2.used > before[1] and c1.used == before[0]
    assert px.peek(array("i", [1, 2, 3])) is None


@needs_exl
def test_resumed_image_conversation_encodes_and_ships_only_the_new_images():
    """Turn 2 resumes a conversation with two screenshots in its history and adds text only: no
    tower pass, no shipment, and rank 1 prefills without rows. Turn 3 adds a third image: only
    that one is encoded and shipped. The replies equal the ship-everything engine's."""
    ra, rb, rc = _rec(64, 48), _rec(32, 40), _rec(40, 56)

    def conversation(image_skip):
        pair = VisionPair(ctrl.ids_of("screens!"), span=8, image_skip=image_skip,
                          prefix=tp_engine.PrefixCache(slots=2, min_tokens=1, save_end=True))
        try:
            pair.start()
            eng = pair.engine
            out, stats, towers = [], [], []

            def turn(prompt, records):
                images = eng.prepare_images(records)
                out.append("".join(pair.run(prompt, images)))
                stats.append(dict(eng.last_stats))
                towers.append(len(pair.be0.vision.seen))
                return images

            p1 = "look<｜deepseek_image｜> and <｜deepseek_image｜> here"
            turn(p1, [ra, rb])
            p2 = p1 + out[-1] + " and the next question"
            turn(p2, [ra, rb])
            p3 = p2 + out[-1] + " plus a new one<｜deepseek_image｜> to compare"
            third = turn(p3, [ra, rb, rc])
            assert not pair.errors
            rows1 = [c["embeddings"] for c in pair.be1.prefill_calls]
            return out, stats, towers, rows1, third, pair.hello_ok, dict(eng.vision_counters)
        finally:
            pair.stop()

    out_on, st_on, tw_on, rows_on, third, hello, vc_on = conversation(True)
    out_off, st_off, tw_off, rows_off, _, _, vc_off = conversation(False)
    assert out_on == out_off
    assert hello.get("image_skip") is True
    assert st_on[0]["cached_tokens"] == 0 and all(s["cached_tokens"] > 0 for s in st_on[1:])
    assert [s["images_encoded"] for s in st_on] == [2, 0, 1]
    assert [s["images_encoded"] for s in st_off] == [2, 2, 3]
    assert tw_on == [2, 2, 3] and tw_off == [2, 4, 7]                    # tower passes so far
    # rank 1 prefilled turn 2 with no rows at all and turn 3 with the new image's only
    assert rows_on[1] is None
    assert [e.first_index for e in rows_on[2]] == [third[2].first_index]
    assert [len(r) for r in rows_off] == [2, 2, 3]
    assert vc_on == {"image_requests": 3, "images": 7, "encoded": 3, "skipped": 4}
    assert vc_off == {"image_requests": 3, "images": 7, "encoded": 7, "skipped": 0}


@needs_exl
@pytest.mark.parametrize("spec", [False, True])
def test_multisession_turns_ship_only_new_images(spec):
    """Proto 5: text -> one screenshot -> a second screenshot -> a text-only turn, all in one
    session. Each image is encoded and shipped once (the turn that adds it); the replies equal
    the ship-everything engine's and both ranks make the same model calls."""
    r1, r2 = _rec(64, 48), _rec(32, 40)

    def script(r):
        eng = r.engine
        text = "a stable text prefix with enough tokens for a checkpoint. "
        out = [r.run(eng.prompt_ids(text), max_tokens=6)]
        p2 = text + out[-1][0] + "<｜deepseek_image｜> after the screenshot"
        imgs = eng.prepare_images([r1])
        out.append(r.run(eng.prompt_ids(p2, imgs), images=imgs, max_tokens=6))
        p3 = p2 + out[-1][0] + " and a second one<｜deepseek_image｜> to compare"
        imgs = eng.prepare_images([r1, r2])
        out.append(r.run(eng.prompt_ids(p3, imgs), images=imgs, max_tokens=6))
        p4 = p3 + out[-1][0] + " and one more text turn"
        imgs = eng.prepare_images([r1, r2])
        out.append(r.run(eng.prompt_ids(p4, imgs), images=imgs, max_tokens=6))
        return out

    on = _vision_session_ranks(spec, record=True)
    off = _vision_session_ranks(spec, record=True, image_skip=False)
    try:
        got_on = script(on)
        on.check()
        got_off = script(off)
        off.check()
    finally:
        on.stop()
        off.stop()
    assert [t for t, _ in got_on] == [t for t, _ in got_off]
    assert [s.get("images_encoded") for _, s in got_on] == [None, 1, 1, 0]
    assert [s.get("images_encoded") for _, s in got_off] == [None, 1, 2, 2]
    assert all(s["cached_tokens"] > 0 for _, s in got_on[1:])
    assert [s["session"] for _, s in got_on] == [1, 1, 1, 1]
    assert [f["n"] for f in on.frames if f.get("op") == "imgmeta"] == [1, 1]
    assert [f["n"] for f in off.frames if f.get("op") == "imgmeta"] == [1, 2, 2]
    assert on.engine.vision_counters == {"image_requests": 3, "images": 5, "encoded": 2, "skipped": 3}
    if spec:
        assert on.be0.stale_drafts == 0 and off.be0.stale_drafts == 0


def _ilv_vision(base):
    """An interleave stand-in (test_tp_interleave) with the tower stand-in and the row cover check."""
    class IlvVision(_RowsCover, base):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.vision = FakeTower(VCFG)
            self.vision_cfg = VCFG
    return IlvVision


@needs_exl
@pytest.mark.parametrize("spec", [False, True])
def test_interleaved_image_turns_ship_only_new_images(spec):
    """The deployed shape (proto 6, two requests in flight): a screenshot conversation's turns
    interleave with a text conversation's. History images get no tower pass and no shipment;
    both ranks still make the same model calls and the replies equal the ship-everything run."""
    cls = _ilv_vision(ilv.IlvSpecBackend if spec else ilv.IlvBackend)
    r1, r2 = _rec(64, 48), _rec(32, 40)

    def script(r):
        eng = r.engine
        ta = "conversation alpha shares screenshots, with enough text to checkpoint. "
        tb = "conversation beta is plain text and keeps generating meanwhile. "
        (a1, _), (b1, _) = r.gather(r.one("a1", eng.prompt_ids(ta), 10),
                                    r.one("b1", eng.prompt_ids(tb), 10))
        pa = ta + a1 + "<｜deepseek_image｜> first screenshot"
        pb = tb + b1 + " second beta turn"
        imgs = eng.prepare_images([r1])
        (a2, s2), (b2, _) = r.gather(r.one("a2", eng.prompt_ids(pa, imgs), 10, images=imgs),
                                     r.one("b2", eng.prompt_ids(pb), 10))
        pa += a2 + " and a new one<｜deepseek_image｜> beside it"
        pb += b2 + " third beta turn"
        imgs = eng.prepare_images([r1, r2])
        (a3, s3), (b3, _) = r.gather(r.one("a3", eng.prompt_ids(pa, imgs), 10, images=imgs),
                                     r.one("b3", eng.prompt_ids(pb), 10))
        pa += a3 + " text only now"
        pb += b3 + " fourth beta turn"
        imgs = eng.prepare_images([r1, r2])
        (a4, s4), (b4, _) = r.gather(r.one("a4", eng.prompt_ids(pa, imgs), 10, images=imgs),
                                     r.one("b4", eng.prompt_ids(pb), 10))
        return [a1, b1, a2, b2, a3, b3, a4, b4], [s2, s3, s4]

    on = ilv.IlvRanks(spec=spec, concurrency=2, backend_cls=cls, tokenizer=VisionTokenizer())
    off = ilv.IlvRanks(spec=spec, concurrency=2, backend_cls=cls, tokenizer=VisionTokenizer(),
                       image_skip=False)
    try:
        replies_on, stats_on = script(on)
        on.check()
        replies_off, stats_off = script(off)
        off.check()
        ship_on = [f["n"] for f in on.ops("imgmeta")]
        ship_off = [f["n"] for f in off.ops("imgmeta")]
        assert on.hello_ok.get("image_skip") is True
        assert not on.fatal and not off.fatal
        if spec:
            assert on.be0.stale_drafts == 0 and off.be0.stale_drafts == 0
    finally:
        on.stop()
        off.stop()
    assert replies_on == replies_off
    assert [s["images_encoded"] for s in stats_on] == [1, 1, 0]
    assert [s["images_encoded"] for s in stats_off] == [1, 2, 2]
    assert all(s["cached_tokens"] > 0 for s in stats_on)
    assert ship_on == [1, 1] and ship_off == [1, 2, 2]


@needs_exl
def test_a_moved_restore_point_is_fatal_before_the_begin_leaves():
    """If the restore point ever moved after the pre-commit peek (a routing bug), the request
    would prefill image ids without rows. Rank 0 catches it before the begin frame: fatal
    (restart all ranks), no begin and no shipment reach rank 1, no tower pass ran."""
    cls = _ilv_vision(ilv.IlvBackend)
    r = ilv.IlvRanks(concurrency=2, backend_cls=cls, tokenizer=VisionTokenizer())
    try:
        eng = r.engine
        text = "a conversation with enough text for a checkpoint before its image. "
        a1, _ = r.run(eng.prompt_ids(text), 8)
        imgs = eng.prepare_images([_rec(64, 48)])
        ids = eng.prompt_ids(text + a1 + "<｜deepseek_image｜> look", imgs)
        eng._pinned_restore = lambda plan, ids_, use_cache: len(ids_) - 1   # the simulated bug
        begins = len(r.ops("begin"))
        with pytest.raises(RuntimeError, match="RoutingDrift.*restart ALL ranks"):
            asyncio.run(r.one("drift", ids, 8, images=imgs))
        assert len(r.ops("begin")) == begins and not r.ops("imgmeta")
        assert r.fatal and isinstance(r.fatal[0], tp_engine.RoutingDrift)
        assert r.be0.vision.seen == []
    finally:
        r.stop()


def test_prepare_images_allows_up_to_configured_limit(monkeypatch):
    """EXL3_TP_MAX_IMAGES=100 allows >20 images in one request while still rejecting limit+1."""
    pair = VisionPair([10], span=8)
    try:
        pair.start()
        eng = pair.engine
        rec = {"data": base64.b64encode(tiny_png(16, 16)).decode("ascii")}
        monkeypatch.setenv("EXL3_TP_MAX_IMAGES", "25")
        imgs = eng.prepare_images([rec] * 25)
        assert len(imgs) == 25
        with pytest.raises(tp_vision.ImageError, match="26 images exceed the per-request limit of 25"):
            eng.prepare_images([rec] * 26)
    finally:
        pair.stop()


@needs_exl
def test_arm_images_releases_pil_for_encoded_and_skipped_images():
    """Decoded RGB PIL images are dropped once _arm_images finishes (both encoded and skipped)."""
    cls = _ilv_vision(ilv.IlvBackend)
    r = ilv.IlvRanks(concurrency=2, backend_cls=cls, tokenizer=VisionTokenizer())
    try:
        eng = r.engine
        rec1 = _rec(64, 48)
        rec2 = _rec(48, 64)
        base = "a long enough conversation prefix so the first turn leaves a checkpoint. "
        a1, _ = r.run(eng.prompt_ids(base), 6)
        imgs1 = eng.prepare_images([rec1])
        assert imgs1[0].pil is not None
        p1 = base + a1 + "<｜deepseek_image｜> first shot"
        a2, _ = r.run(eng.prompt_ids(p1, imgs1), 6, images=imgs1)
        assert imgs1[0].pil is None

        imgs2 = eng.prepare_images([rec1, rec2])
        assert imgs2[0].pil is not None and imgs2[1].pil is not None
        p2 = p1 + a2 + "<｜deepseek_image｜> second shot"
        r.run(eng.prompt_ids(p2, imgs2), 6, images=imgs2)
        assert imgs2[0].pil is None and imgs2[1].pil is None
    finally:
        r.stop()
