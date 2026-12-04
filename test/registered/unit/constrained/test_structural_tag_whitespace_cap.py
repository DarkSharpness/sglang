"""Whitespace caps on tool-call structural tags.

Unbounded, a JSON value boundary inside a tool-call tag keeps admitting
whitespace, so a call can run to max_tokens. These tests drive the real
XGrammar backend with a byte-level tokenizer.
"""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from xgrammar import TokenizerInfo

from sglang.srt.constrained.utils import fill_json_whitespace_cap
from sglang.srt.constrained.xgrammar_backend import XGrammarGrammarBackend
from sglang.srt.entrypoints.openai import serving_chat
from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(5.0, "base-a-test-cpu")

_SCHEMA = {
    "type": "object",
    "properties": {
        "loc": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "n": {"type": "integer"}},
            "required": ["city", "n"],
        }
    },
    "required": ["loc"],
}
_TOOLS = [
    Tool(
        type="function",
        function=Function(name="get_weather", strict=True, parameters=_SCHEMA),
    )
]
_CITY = '{"city": "Paris' + " " * 40 + 'spring",'
# Each prefix ends at a JSON value boundary inside the nested argument object.
_PREFIX = {
    "glm47": "<tool_call>get_weather<arg_key>loc</arg_key><arg_value>" + _CITY,
    "qwen3_coder": "<tool_call>\n<function=get_weather>\n<parameter=loc>\n" + _CITY,
    "kimi_k3": '<|open|>tools<|sep|><|open|>call tool="get_weather" index="1"'
    '<|sep|><|open|>argument key="loc" type="object"<|sep|>' + _CITY,
    # Legacy structural tag.
    "qwen": '<tool_call>\n{"name":"get_weather", "arguments":{"loc": ' + _CITY,
}


class _ByteTokenizer:
    def init_xgrammar(self):
        return TokenizerInfo([bytes([i]) for i in range(256)], stop_token_ids=[0]), None


def _matcher(tag_dict, backend_cap=None):
    backend = XGrammarGrammarBackend(
        _ByteTokenizer(), 256, max_whitespace_cnt=backend_cap
    )
    grammar = backend.dispatch_structural_tag(json.dumps(tag_dict))
    return grammar.matcher


def _spaces_accepted(matcher, limit=200):
    n = 0
    while n < limit and matcher.accept_string(" "):
        n += 1
    return n


def _tool_tag(parser_name, cap):
    kind, tag = FunctionCallParser(_TOOLS, parser_name).get_structure_constraint(
        "required"
    )
    assert kind == "structural_tag"
    with patch.object(
        serving_chat,
        "get_serving",
        return_value=SimpleNamespace(tool_call_max_whitespace_cnt=cap),
    ):
        serving_chat._cap_tool_call_whitespace((kind, tag))
    return tag.model_dump(by_alias=True)


class TestToolCallWhitespaceCap(unittest.TestCase):
    def test_generated_tags_cap_whitespace_at_value_boundary(self):
        for name, prefix in _PREFIX.items():
            for cap, expected in ((0, 200), (16, 16)):
                with self.subTest(parser=name, cap=cap):
                    matcher = _matcher(_tool_tag(name, cap))
                    # Whitespace inside a string is never capped.
                    self.assertTrue(matcher.accept_string(prefix))
                    self.assertEqual(_spaces_accepted(matcher), expected)
                    self.assertTrue(matcher.accept_string('"n": 3}'))

    def test_pretty_printed_call_still_accepted(self):
        args = json.dumps({"city": "Paris", "n": 3}, indent=2)
        matcher = _matcher(_tool_tag("qwen3_coder", 16))
        self.assertTrue(
            matcher.accept_string(
                "<tool_call>\n<function=get_weather>\n<parameter=loc>\n"
                + args
                + "\n</parameter>\n</function>\n</tool_call>"
            )
        )

    def test_json_schema_constraint_untouched(self):
        constraint = ("json_schema", {"type": "object"})
        self.assertIs(serving_chat._cap_tool_call_whitespace(constraint), constraint)
        self.assertIsNone(serving_chat._cap_tool_call_whitespace(None))


class TestFillJsonWhitespaceCap(unittest.TestCase):
    def test_fills_only_unset_json_nodes(self):
        tag = {
            "type": "structural_tag",
            "format": {
                "type": "sequence",
                "elements": [
                    {"type": "json_schema", "json_schema": {"type": "object"}},
                    {
                        "type": "tag",
                        "begin": "<a>",
                        "content": {
                            "type": "json_schema",
                            "json_schema": {"type": "string"},
                            "max_whitespace_cnt": 4,
                        },
                        "end": "</a>",
                    },
                    {"type": "regex", "pattern": "x"},
                ],
            },
        }
        fill_json_whitespace_cap(tag, 16)
        elements = tag["format"]["elements"]
        self.assertEqual(elements[0]["max_whitespace_cnt"], 16)
        self.assertEqual(elements[1]["content"]["max_whitespace_cnt"], 4)
        self.assertNotIn("max_whitespace_cnt", elements[2])
        self.assertNotIn("max_whitespace_cnt", elements[0]["json_schema"])

    def test_none_cap_is_noop(self):
        tag = {"type": "json_schema", "json_schema": {}}
        fill_json_whitespace_cap(tag, None)
        self.assertNotIn("max_whitespace_cnt", tag)

    def test_legacy_tag_takes_one_top_level_cap(self):
        tag = {"structures": [{"begin": "<a>", "schema": {}, "end": "</a>"}]}
        tag["triggers"] = ["<a>"]
        fill_json_whitespace_cap(tag, 16)
        self.assertEqual(tag["max_whitespace_cnt"], 16)
        self.assertNotIn("max_whitespace_cnt", tag["structures"][0])


class TestBackendWhitespaceSetting(unittest.TestCase):
    """--constrained-json-max-whitespace-cnt now reaches structural tags."""

    def test_backend_cap_applies_to_unset_nodes(self):
        tag = {
            "type": "structural_tag",
            "format": {
                "type": "tag",
                "begin": "<a>",
                "content": {"type": "json_schema", "json_schema": _SCHEMA},
                "end": "</a>",
            },
        }
        for backend_cap, expected in ((None, 200), (8, 8)):
            with self.subTest(backend_cap=backend_cap):
                matcher = _matcher(tag, backend_cap=backend_cap)
                self.assertTrue(matcher.accept_string('<a>{"loc": {"city": "x",'))
                self.assertEqual(_spaces_accepted(matcher), expected)

    def test_tag_cap_overrides_backend_cap(self):
        legacy = {
            "type": "structural_tag",
            "structures": [{"begin": "<a>", "schema": _SCHEMA, "end": "</a>"}],
            "triggers": ["<a>"],
            "max_whitespace_cnt": 16,
        }
        matcher = _matcher(legacy, backend_cap=4)
        self.assertTrue(matcher.accept_string('<a>{"loc": {"city": "x",'))
        self.assertEqual(_spaces_accepted(matcher), 16)


if __name__ == "__main__":
    unittest.main()
