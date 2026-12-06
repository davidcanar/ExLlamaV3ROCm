import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ergo_chat, ergo_parse

def test_render_basic_and_tools():
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    }]
    msgs = [
        {"role": "user", "content": "Weather in NYC?"},
        {
            "role": "assistant",
            "reasoning_content": "Call weather tool.",
            "content": "",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"NYC"}'}},
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "72F sunny"},
    ]
    p = ergo_chat.render_chat(msgs, tools, thinking=True)
    assert p.startswith("<bos>System<ctrl0>")
    assert "The tool definition is:" in p
    assert "Assistant<ctrl0><ctrl1>Call weather tool.<ctrl2><ctrl3>" in p
    assert "CodeExecutor<ctrl0>72F sunny<ctrl100>" in p
    assert p.endswith("\nAssistant<ctrl0><ctrl1>")

    p_no_think = ergo_chat.render_chat([{"role": "user", "content": "hi"}], thinking=False)
    assert p_no_think.endswith("\nAssistant<ctrl0><ctrl1><ctrl2>")

def test_stream_parser_chunk_invariance():
    raw = (
        "Let me check the file.<ctrl2>Sure, checking now."
        '<ctrl3>{"name":"read_file","arguments":{"path":"a.py","line":10}}<ctrl4>'
        '<ctrl3>{"name":"run","arguments":{"cmd":"pytest"}}<ctrl4><ctrl100>ignored'
    )
    ref = ergo_parse.parse_completion(raw, thinking=True, parse_tools=True)
    assert ref["reasoning_content"] == "Let me check the file."
    assert ref["content"] == "Sure, checking now."
    assert not ref["truncated"]
    assert len(ref["tool_calls"]) == 2
    assert ref["tool_calls"][0]["function"]["name"] == "read_file"
    assert ref["tool_calls"][0]["function"]["arguments"] == '{"path":"a.py","line":10}'
    assert ref["tool_calls"][1]["function"]["name"] == "run"

    # Feed 1-char, 2-char, 3-char, 5-char chunks to prove split-tag safety
    for step in (1, 2, 3, 5):
        p = ergo_parse.StreamParser(thinking=True, parse_tools=True)
        evs = []
        for i in range(0, len(raw), step):
            evs.extend(p.feed(raw[i:i+step]))
        evs.extend(p.finish())
        got = ergo_parse.split_events(evs)
        assert got["reasoning_content"] == ref["reasoning_content"]
        assert got["content"] == ref["content"]
        assert [c["function"] for c in got["tool_calls"]] == [c["function"] for c in ref["tool_calls"]]
        assert not p.truncated

def test_truncated_tool_call():
    res = ergo_parse.parse_completion('think<ctrl2>hi<ctrl3>{"name":"x","arg', thinking=True)
    assert res["reasoning_content"] == "think"
    assert res["content"] == "hi"
    assert res["tool_calls"] == []
    assert res["truncated"]

if __name__ == "__main__":
    test_render_basic_and_tools()
    test_stream_parser_chunk_invariance()
    test_truncated_tool_call()
    print("ALL ERGO CHAT & PARSE TESTS PASSED!")
