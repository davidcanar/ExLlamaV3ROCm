"""Ergo-1.1T streaming output parser (reasoning <ctrl1>..<ctrl2>, content, <ctrl3>JSON<ctrl4> tool calls).

Drop-in sibling of ds41_parse.py with the exact same StreamParser / split_events / parse_completion contract.
"""
from __future__ import annotations

import json
import uuid
from typing import Any

from ds41_parse import Event, _partial_suffix, split_events

THINK_CLOSE = "<ctrl2>"
CALL_OPEN = "<ctrl3>"
CALL_CLOSE = "<ctrl4>"
EOS = "<ctrl100>"

_REASON_MARKERS = (THINK_CLOSE, EOS)
_CONTENT_MARKERS = (CALL_OPEN, EOS)
_CALL_MARKERS = (CALL_CLOSE, EOS)


def _find_first(text: str, markers: tuple[str, ...]) -> tuple[int, str | None]:
    best_i = -1
    best_m = None
    for m in markers:
        i = text.find(m)
        if i != -1 and (best_i == -1 or i < best_i):
            best_i = i
            best_m = m
    return best_i, best_m


class StreamParser:
    """Incremental parser for Ergo assistant outputs."""

    def __init__(self, thinking: bool = True, parse_tools: bool = True):
        self.mode = "reasoning" if thinking else "content"  # reasoning | content | call | end
        self.parse_tools = parse_tools
        self.buf = ""
        self.call_buf = ""
        self.call_index = 0
        self.truncated = False

    def feed(self, chunk: str) -> list[Event]:
        if not chunk or self.mode == "end":
            return []
        self.buf += chunk
        out: list[Event] = []
        self._drain(out, final=False)
        return out

    def finish(self) -> list[Event]:
        out: list[Event] = []
        if self.mode != "end":
            self._drain(out, final=True)
        return out

    def _emit_call(self, out: list[Event], raw_json: str) -> None:
        raw = raw_json.strip()
        try:
            obj = json.loads(raw)
        except Exception:
            self.truncated = True
            return
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
            self.truncated = True
            return
        name = obj["name"]
        args = obj.get("arguments", {})
        if isinstance(args, str):
            args_str = args
        else:
            args_str = json.dumps(args, ensure_ascii=False, separators=(",", ":"))
        idx = self.call_index
        self.call_index += 1
        call_id = f"call_{uuid.uuid4().hex[:24]}"
        out.append(("tool_start", idx, call_id, name, None))
        if args_str:
            out.append(("tool_args", idx, args_str))
        out.append(("tool_end", idx))

    def _drain(self, out: list[Event], final: bool) -> None:
        while self.buf and self.mode != "end":
            if self.mode == "reasoning":
                pos, marker = _find_first(self.buf, _REASON_MARKERS)
                if marker is not None:
                    if pos > 0:
                        out.append(("reasoning", self.buf[:pos]))
                    self.buf = self.buf[pos + len(marker) :]
                    self.mode = "content" if marker == THINK_CLOSE else "end"
                    continue
                hold = 0 if final else _partial_suffix(self.buf, _REASON_MARKERS)
                emit_n = len(self.buf) - hold
                if emit_n > 0:
                    out.append(("reasoning", self.buf[:emit_n]))
                    self.buf = self.buf[emit_n:]
                break

            elif self.mode == "content":
                markers = _CONTENT_MARKERS if self.parse_tools else (EOS,)
                pos, marker = _find_first(self.buf, markers)
                if marker is not None:
                    if pos > 0:
                        out.append(("content", self.buf[:pos]))
                    self.buf = self.buf[pos + len(marker) :]
                    if marker == CALL_OPEN:
                        self.call_buf = ""
                        self.mode = "call"
                    else:
                        self.mode = "end"
                    continue
                hold = 0 if final else _partial_suffix(self.buf, markers)
                emit_n = len(self.buf) - hold
                if emit_n > 0:
                    out.append(("content", self.buf[:emit_n]))
                    self.buf = self.buf[emit_n:]
                break

            elif self.mode == "call":
                pos, marker = _find_first(self.buf, _CALL_MARKERS)
                if marker is not None:
                    self.call_buf += self.buf[:pos]
                    self.buf = self.buf[pos + len(marker) :]
                    if marker == CALL_CLOSE:
                        self._emit_call(out, self.call_buf)
                        self.call_buf = ""
                        self.mode = "content"
                    else:
                        self.truncated = True
                        self.call_buf = ""
                        self.mode = "end"
                    continue
                if final:
                    self.call_buf += self.buf
                    self.buf = ""
                    if self.call_buf.strip():
                        self.truncated = True
                    self.mode = "end"
                else:
                    hold = _partial_suffix(self.buf, _CALL_MARKERS)
                    take = len(self.buf) - hold
                    if take > 0:
                        self.call_buf += self.buf[:take]
                        self.buf = self.buf[take:]
                break

        if final:
            if self.mode == "call":
                self.truncated = True
                self.call_buf = ""
            self.mode = "end"
            self.buf = ""


def parse_completion(text: str, thinking: bool = True, parse_tools: bool = True) -> dict[str, Any]:
    parser = StreamParser(thinking, parse_tools)
    events = parser.feed(text) + parser.finish()
    msg = split_events(events)
    msg["truncated"] = parser.truncated
    return msg
