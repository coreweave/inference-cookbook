# SPDX-FileCopyrightText: 2026 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: inference-cookbook

import json

import pytest


def test_tool_call_text_becomes_tool_calls():
    from cwtrain.integrations.gym_tool_calls import with_tool_calls

    tools = [
        {
            "type": "function",
            "function": {
                "name": "search",
                "parameters": {"properties": {"queries": {"type": "array"}}},
            },
        }
    ]
    text = (
        "Searching.\n<tool_call>\n<function=search>\n<parameter=queries>\n"
        '["a"]\n</parameter>\n</function>\n</tool_call>\n'
    )
    response = {"choices": [{"finish_reason": "stop", "message": {"content": text}}]}
    choice = with_tool_calls(response, tools)["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] == "Searching."
    call = choice["message"]["tool_calls"][0]["function"]
    assert call["name"] == "search" and json.loads(call["arguments"]) == {"queries": ["a"]}
    # without tools, or with tool calls already parsed, the response is unchanged
    plain = {"choices": [{"finish_reason": "stop", "message": {"content": text}}]}
    assert with_tool_calls(plain, None)["choices"][0]["message"]["content"] == text
    parsed = {"choices": [{"message": {"content": "", "tool_calls": [{"id": "x"}]}}]}
    assert with_tool_calls(parsed, tools)["choices"][0]["message"]["tool_calls"] == [{"id": "x"}]


def test_tool_call_entrypoint_is_self_contained(tmp_path):
    from cwtrain.integrations import gym_tool_calls

    with pytest.raises(FileNotFoundError):
        gym_tool_calls.install(tmp_path)
    model = tmp_path / gym_tool_calls.MODEL_DIR
    model.mkdir(parents=True)
    (model / "app.py").write_text("")
    source = gym_tool_calls.install(tmp_path).read_text()
    assert "import cwtrain" not in source and "from cwtrain" not in source


@pytest.mark.parametrize("wrapped", [False, True])
def test_glm_arguments_follow_tool_schema(wrapped):
    from cwtrain.integrations.gym_tool_calls import parse_tool_calls

    # GLM's chat template writes strings verbatim and JSON-encodes other argument types.
    arguments = {
        "query": "123",
        "empty": "",
        "literal": '  true\n<tag>café & tea</tag>\n"quoted"  ',
        "count": 3,
        "score": 1.5,
        "exact": True,
        "sources": ["a", "b"],
        "filters": {"year": 2026},
        "cursor": None,
    }
    types = [
        "string",
        "string",
        "string",
        "integer",
        "number",
        "boolean",
        "array",
        "object",
        "null",
    ]
    function = {
        "name": "search",
        "parameters": {
            "type": "object",
            "properties": {key: {"type": kind} for key, kind in zip(arguments, types, strict=True)},
        },
    }
    tool = {"type": "function", "function": function} if wrapped else function
    text = (
        "Searching.\n<tool_call>search"
        + "".join(
            f"<arg_key>{key}</arg_key><arg_value>"
            + (value if isinstance(value, str) else json.dumps(value))
            + "</arg_value>"
            for key, value in arguments.items()
        )
        + "</tool_call>"
    )

    content, calls = parse_tool_calls(text, [tool])

    assert content == "Searching."
    assert len(calls) == 1
    assert calls[0]["type"] == "function"
    assert calls[0]["function"]["name"] == "search"
    assert json.loads(calls[0]["function"]["arguments"]) == arguments


def test_glm_tool_call_becomes_gym_tool_call():
    from cwtrain.integrations.gym_tool_calls import with_tool_calls

    tools = [{"type": "function", "function": {"name": "search"}}]
    response = {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "content": "<think>Find the source.</think>\n<tool_call>search"
                    "<arg_key>query</arg_key><arg_value>example query</arg_value></tool_call>",
                },
            }
        ],
    }

    choice = with_tool_calls(response, tools)["choices"][0]

    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] == "<think>Find the source.</think>"
    call = choice["message"]["tool_calls"][0]
    assert call["id"].startswith("call_")
    assert json.loads(call["function"]["arguments"]) == {"query": "example query"}


def test_tool_calls_keep_source_order_and_support_no_arguments():
    from cwtrain.integrations.gym_tool_calls import parse_tool_calls

    text = (
        "First. <tool_call>search<arg_key>query</arg_key><arg_value>a</arg_value></tool_call>"
        "\n<tool_call><function=browse><parameter=url>b</parameter></function></tool_call>"
        "\n<tool_call> done </tool_call>"
    )
    content, calls = parse_tool_calls(text)

    assert content == "First."
    assert [call["function"]["name"] for call in calls] == ["search", "browse", "done"]
    assert len({call["id"] for call in calls}) == 3
    assert [json.loads(call["function"]["arguments"]) for call in calls] == [
        {"query": "a"},
        {"url": "b"},
        {},
    ]


@pytest.mark.parametrize(
    "text",
    [
        "<tool_call>search<arg_key>query</arg_key><arg_value>unfinished",
        "<tool_call>search<arg_key>query</arg_key></tool_call>",
        "<tool_call>search<arg_value>missing key</arg_value></tool_call>",
        "<tool_call>search<arg_key>   </arg_key><arg_value>blank key</arg_value></tool_call>",
        "<tool_call>search<arg_key>query</arg_key><arg_value>unclosed"
        "<arg_key>limit</arg_key><arg_value>5</arg_value></tool_call>",
        "<tool_call>search<arg_key>query</arg_key><arg_value>a</arg_value>extra</tool_call>",
        "<tool_call>search invalid argument</tool_call>",
        "<tool_call><function=search><parameter=q>missing close</parameter></tool_call>",
        '<tool_call>{"name":"search","arguments":{"query":"x"}}</tool_call>',
        "<tool_call></tool_call>",
    ],
)
def test_incomplete_or_malformed_glm_call_remains_text(text):
    from cwtrain.integrations.gym_tool_calls import parse_tool_calls

    assert parse_tool_calls(text) == (text, [])


@pytest.mark.parametrize(
    "payload",
    [
        "See <tool_call> tag",
        "Close </tool_call> tag",
        "Example: <tool_call>foo</tool_call>",
    ],
)
def test_nemotron_parameter_may_contain_literal_tool_call_tags(payload):
    from cwtrain.integrations.gym_tool_calls import parse_tool_calls

    text = (
        "Writing.\n<tool_call>\n<function=write_file>\n<parameter=content>\n"
        f"{payload}\n</parameter>\n</function>\n</tool_call>\n"
    )
    content, calls = parse_tool_calls(text)

    assert content == "Writing."
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "write_file"
    assert json.loads(calls[0]["function"]["arguments"]) == {"content": payload}


def test_glm_unknown_tool_names_remain_text_when_tools_provided():
    from cwtrain.integrations.gym_tool_calls import parse_tool_calls

    tools = [
        {"type": "function", "function": {"name": "search"}},
        {"type": "function", "function": {"name": "done"}},
    ]
    assert parse_tool_calls("<tool_call>example</tool_call>", tools) == (
        "<tool_call>example</tool_call>",
        [],
    )
    assert parse_tool_calls(
        "<tool_call>unknown<arg_key>query</arg_key><arg_value>x</arg_value></tool_call>",
        tools,
    ) == (
        "<tool_call>unknown<arg_key>query</arg_key><arg_value>x</arg_value></tool_call>",
        [],
    )
    content, calls = parse_tool_calls("<tool_call>done</tool_call>", tools)
    assert content == ""
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "done"
    assert json.loads(calls[0]["function"]["arguments"]) == {}


def test_leading_literal_tool_call_tag_does_not_swallow_valid_call():
    from cwtrain.integrations.gym_tool_calls import parse_tool_calls

    text = (
        "Use <tool_call> to invoke tools.\n"
        "<tool_call>search<arg_key>query</arg_key><arg_value>ok</arg_value></tool_call>"
    )
    content, calls = parse_tool_calls(text)

    assert content == "Use <tool_call> to invoke tools."
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "search"
    assert json.loads(calls[0]["function"]["arguments"]) == {"query": "ok"}


def test_glm_unknown_and_invalid_typed_arguments_remain_strings():
    from cwtrain.integrations.gym_tool_calls import parse_tool_calls

    tools = [{"name": "search", "parameters": {"properties": {"count": {"type": "integer"}}}}]
    text = (
        "<tool_call>search<arg_key>query</arg_key><arg_value>123</arg_value>"
        "<arg_key>count</arg_key><arg_value>not a number</arg_value></tool_call>"
    )
    _, calls = parse_tool_calls(text, tools)

    assert json.loads(calls[0]["function"]["arguments"]) == {
        "query": "123",
        "count": "not a number",
    }
