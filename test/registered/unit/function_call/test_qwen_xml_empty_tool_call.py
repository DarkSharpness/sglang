"""Zero-argument Qwen XML tool calls under xgrammar structural tags.

The Qwen XML chat template renders a call with no arguments as
``<function=NAME>\\n</function>``. xgrammar's builtin ``qwen_3_coder`` tag
rejects that form (it requires a second newline) and lets the model pad
whitespace instead. These tests check that SGLang's rewrite accepts the
template's form without loosening parameter constraints. No server or model.
"""

import json
import unittest

from sglang.srt.entrypoints.openai.protocol import Function, Tool, ToolChoice
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.function_call.qwen3_coder_detector import Qwen3CoderDetector
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(2.0, "base-a-test-cpu")

try:
    import xgrammar
    from xgrammar import Grammar
    from xgrammar.testing import _is_grammar_accept_string
except ImportError:  # pragma: no cover
    xgrammar = None


def _tool(name, parameters, strict=True):
    return Tool(
        type="function",
        function=Function(name=name, parameters=parameters, strict=strict),
    )


def _call(name, body=""):
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


EMPTY_SCHEMA = {"type": "object", "properties": {}, "required": []}


@unittest.skipIf(xgrammar is None, "xgrammar is not installed")
class TestQwenXmlEmptyToolCall(CustomTestCase):
    def _grammar(self, tools, tool_choice, parser="qwen3_coder", thinking=False):
        fcp = FunctionCallParser(tools, parser)
        constraint = fcp.get_structure_constraint(
            tool_choice, parallel_tool_calls=True, thinking_mode=thinking
        )
        self.assertIsNotNone(constraint)
        kind, tag = constraint
        self.assertEqual(kind, "structural_tag")
        return Grammar.from_structural_tag(tag)

    def _accepts(self, grammar, text):
        return _is_grammar_accept_string(grammar, text)

    def test_empty_schema_accepts_template_form(self):
        tools = [_tool("get_time", EMPTY_SCHEMA)]
        named = ToolChoice(type="function", function={"name": "get_time"})
        for parser in ("qwen3_coder", "granite_toolcall_parser"):
            for choice in ("auto", "required", named):
                with self.subTest(parser=parser, choice=choice):
                    g = self._grammar(tools, choice, parser=parser)
                    self.assertTrue(self._accepts(g, _call("get_time")))
                    self.assertTrue(self._accepts(g, _call("get_time", "\n")))
                    self.assertFalse(self._accepts(g, _call("get_time", "\t")))
                    self.assertFalse(self._accepts(g, _call("get_time", "   \n")))
                    self.assertFalse(
                        self._accepts(
                            g,
                            _call("get_time", "<parameter=tz>UTC</parameter>\n"),
                        )
                    )

        result = Qwen3CoderDetector().detect_and_parse(_call("get_time"), tools)
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "get_time")
        self.assertEqual(json.loads(result.calls[0].parameters), {})

    def test_reasoning_wrapper_is_rewritten(self):
        tools = [_tool("get_time", EMPTY_SCHEMA)]
        g = self._grammar(tools, "required", thinking=True)
        self.assertTrue(self._accepts(g, "plan</think>\n\n" + _call("get_time")))

    def test_optional_parameters(self):
        tools = [
            _tool(
                "list_files",
                {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "additionalProperties": False,
                },
            )
        ]
        g = self._grammar(tools, "required")
        self.assertTrue(self._accepts(g, _call("list_files")))
        self.assertTrue(
            self._accepts(g, _call("list_files", "<parameter=path>.</parameter>\n"))
        )
        # The newline after the last parameter is still required.
        self.assertFalse(
            self._accepts(g, _call("list_files", "<parameter=path>.</parameter>"))
        )
        self.assertFalse(
            self._accepts(g, _call("list_files", "<parameter=other>x</parameter>\n"))
        )

    def test_anyof_accepting_empty_object(self):
        tools = [
            _tool(
                "ping",
                {
                    "anyOf": [
                        {
                            "type": "object",
                            "properties": {},
                            "additionalProperties": False,
                        },
                        {
                            "type": "object",
                            "properties": {"host": {"type": "string"}},
                            "required": ["host"],
                            "additionalProperties": False,
                        },
                    ]
                },
            )
        ]
        g = self._grammar(tools, "auto")
        self.assertTrue(self._accepts(g, _call("ping")))
        self.assertTrue(
            self._accepts(g, _call("ping", "<parameter=host>localhost</parameter>\n"))
        )
        self.assertFalse(
            self._accepts(g, _call("ping", "<parameter=bad>x</parameter>\n"))
        )

    def test_required_parameters_unchanged(self):
        tools = [
            _tool(
                "get_weather",
                {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                    "additionalProperties": False,
                },
            )
        ]
        g = self._grammar(tools, "required")
        self.assertFalse(self._accepts(g, _call("get_weather")))
        self.assertFalse(self._accepts(g, _call("get_weather", "\n")))
        self.assertTrue(
            self._accepts(
                g, _call("get_weather", "<parameter=city>Paris</parameter>\n")
            )
        )

    def test_const_rejecting_empty_object(self):
        tools = [
            _tool(
                "set_mode",
                {"type": "object", "properties": {}, "const": {"mode": "auto"}},
            )
        ]
        g = self._grammar(tools, "required")
        self.assertFalse(self._accepts(g, _call("set_mode")))

    def test_non_strict_tool(self):
        tools = [_tool("get_time", {"type": "object", "properties": {}}, strict=False)]
        g = self._grammar(tools, "required")
        self.assertTrue(self._accepts(g, _call("get_time")))

    def test_token_level_close_allowed_and_tab_blocked(self):
        from xgrammar import GrammarCompiler, GrammarMatcher, TokenizerInfo

        vocab = [
            "<tool_call>",
            "<function=",
            "get_time",
            ">",
            "\n",
            "\t",
            "</function>",
            "</tool_call>",
            "<|im_end|>",
        ]
        info = TokenizerInfo(vocab, stop_token_ids=[vocab.index("<|im_end|>")])
        tag = Qwen3CoderDetector().get_structural_tag(
            tools=[_tool("get_time", EMPTY_SCHEMA)], tool_choice="required"
        )
        compiled = GrammarCompiler(info).compile_structural_tag(tag)

        matcher = GrammarMatcher(compiled)
        self.assertTrue(matcher.accept_string("<tool_call>\n<function=get_time>\n"))
        self.assertTrue(matcher.accept_token(vocab.index("</function>")))
        self.assertTrue(matcher.accept_string("\n</tool_call>"))
        self.assertTrue(matcher.accept_token(vocab.index("<|im_end|>")))
        self.assertTrue(matcher.is_terminated())

        matcher = GrammarMatcher(compiled)
        self.assertTrue(matcher.accept_string("<tool_call>\n<function=get_time>\n"))
        self.assertFalse(matcher.accept_token(vocab.index("\t")))


if __name__ == "__main__":
    unittest.main()
