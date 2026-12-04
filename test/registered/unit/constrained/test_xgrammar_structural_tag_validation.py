"""Unit tests for JSON Schema validation inside XGrammar structural tags.

XGrammar compiles schemas with e.g. ``multipleOf`` or ``uniqueItems`` but
silently drops those assertions. ``dispatch_json`` rejects them; schemas nested
in structural tags (legacy ``structures``, new-style ``json_schema`` nodes and
deprecated ``qwen_xml_parameter`` nodes) must be rejected the same way.
"""

import json
import unittest

from xgrammar import TokenizerInfo

from sglang.srt.constrained.base_grammar_backend import InvalidGrammarObject
from sglang.srt.constrained.xgrammar_backend import (
    XGrammarGrammar,
    XGrammarGrammarBackend,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_VOCAB_SIZE = 256

_MULTIPLE_OF = {
    "type": "object",
    "properties": {"value": {"type": "number", "multipleOf": 0.5}},
    "required": ["value"],
}
_UNIQUE_ITEMS = {
    "type": "object",
    "properties": {
        "value": {"type": "array", "items": {"type": "string"}, "uniqueItems": True}
    },
    "required": ["value"],
}
_SUPPORTED = {
    "type": "object",
    "properties": {"value": {"type": "integer", "minimum": 3, "maximum": 9}},
    "required": ["value"],
}
# Instance-valued keywords may contain schema-like data; it is not a schema.
_SUPPORTED_WITH_INSTANCE_DATA = {
    "type": "object",
    "properties": {"value": {"type": "object", "default": {"multipleOf": 2}}},
}


class _ByteTokenizer:
    @staticmethod
    def init_xgrammar():
        vocab = [bytes([i]) for i in range(_VOCAB_SIZE)]
        return TokenizerInfo(vocab, stop_token_ids=[0]), None


def _legacy_tag(schema):
    return {
        "type": "structural_tag",
        "structures": [{"begin": "<f>", "schema": schema, "end": "</f>"}],
        "triggers": ["<f>"],
    }


def _json_schema_tag(schema, style="json"):
    return {
        "type": "structural_tag",
        "format": {
            "type": "triggered_tags",
            "triggers": ["<f>"],
            "tags": [
                {
                    "type": "tag",
                    "begin": "<f>",
                    "content": {
                        "type": "json_schema",
                        "json_schema": schema,
                        "style": style,
                    },
                    "end": "</f>",
                }
            ],
        },
    }


def _qwen_xml_parameter_tag(schema):
    return {
        "type": "structural_tag",
        "format": {
            "type": "tag",
            "begin": "<f>",
            "content": {"type": "qwen_xml_parameter", "json_schema": schema},
            "end": "</f>",
        },
    }


def _dispatch_tag(schema):
    # Formats the sanitizer does not enumerate must still be walked.
    return {
        "type": "structural_tag",
        "format": {
            "type": "dispatch",
            "rules": [
                ["<f>", {"type": "json_schema", "json_schema": schema}],
            ],
            "loop": False,
        },
    }


_TAG_BUILDERS = {
    "legacy": _legacy_tag,
    "json_schema": _json_schema_tag,
    "json_schema_qwen_xml": lambda s: _json_schema_tag(s, style="qwen_xml"),
    "qwen_xml_parameter": _qwen_xml_parameter_tag,
    "dispatch": _dispatch_tag,
}


class TestXGrammarStructuralTagValidation(unittest.TestCase):
    def setUp(self):
        self.backend = XGrammarGrammarBackend(_ByteTokenizer(), _VOCAB_SIZE)

    def _dispatch(self, tag):
        return self.backend.dispatch_structural_tag(json.dumps(tag))

    def _accepts(self, grammar, text):
        matcher = grammar.matcher
        return matcher.accept_string(text) and matcher.is_completed()

    def test_unsupported_nested_keywords_rejected(self):
        for name, build in _TAG_BUILDERS.items():
            for keyword, schema in (
                ("multipleOf", _MULTIPLE_OF),
                ("uniqueItems", _UNIQUE_ITEMS),
            ):
                with self.subTest(tag=name, keyword=keyword):
                    grammar = self._dispatch(build(schema))
                    self.assertIsInstance(grammar, InvalidGrammarObject)
                    self.assertIn(keyword, grammar.error_message)
                    self.assertIn("#/properties/value", grammar.error_message)

    def test_supported_nested_schemas_compile(self):
        for name, build in _TAG_BUILDERS.items():
            for schema in (_SUPPORTED, _SUPPORTED_WITH_INSTANCE_DATA, {}, True):
                with self.subTest(tag=name, schema=schema):
                    grammar = self._dispatch(build(schema))
                    self.assertIsInstance(grammar, XGrammarGrammar)

    def test_missing_nested_schema_is_sanitized(self):
        tag = _legacy_tag(None)
        self.assertIsInstance(self._dispatch(tag), XGrammarGrammar)
        tag = _json_schema_tag(None)
        self.assertIsInstance(self._dispatch(tag), XGrammarGrammar)

    def test_supported_constraints_still_enforced(self):
        grammar = self._dispatch(_qwen_xml_parameter_tag(_SUPPORTED))
        self.assertIsInstance(grammar, XGrammarGrammar)
        self.assertTrue(self._accepts(grammar, "<f><parameter=value>6</parameter></f>"))
        grammar = self._dispatch(_qwen_xml_parameter_tag(_SUPPORTED))
        self.assertFalse(
            self._accepts(grammar, "<f><parameter=value>10</parameter></f>")
        )

    def test_malformed_tag_keeps_compile_error(self):
        tag = _json_schema_tag(_MULTIPLE_OF)
        tag["format"]["tags"][0]["content"]["type"] = "not_a_format"
        grammar = self._dispatch(tag)
        self.assertIsInstance(grammar, InvalidGrammarObject)
        self.assertNotIn("not supported by xgrammar", grammar.error_message)

    def test_strict_qwen3_coder_tool_rejected(self):
        from sglang.srt.entrypoints.openai.protocol import Function, Tool
        from sglang.srt.function_call.function_call_parser import (
            FunctionCallParser,
        )

        def constraint(parameters, strict):
            tool = Tool(
                type="function",
                function=Function(name="f", parameters=parameters, strict=strict),
            )
            parser = FunctionCallParser([tool], "qwen3_coder")
            kind, value = parser.get_structure_constraint(
                "required", parallel_tool_calls=False
            )
            self.assertEqual(kind, "structural_tag")
            if hasattr(value, "model_dump"):
                value = value.model_dump(by_alias=True)
            return value

        grammar = self._dispatch(constraint(_UNIQUE_ITEMS, strict=True))
        self.assertIsInstance(grammar, InvalidGrammarObject)
        self.assertIn("uniqueItems", grammar.error_message)

        # Non-strict tools do not constrain arguments, so nothing to reject.
        grammar = self._dispatch(constraint(_UNIQUE_ITEMS, strict=False))
        self.assertIsInstance(grammar, XGrammarGrammar)


if __name__ == "__main__":
    unittest.main()
