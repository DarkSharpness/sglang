"""Local JSON Schema ``$ref`` resolution for schema-typed tool-call parsers.

Pydantic emits nested models, enums and aliases as ``#/$defs/...`` references
that carry no ``type`` of their own. Detectors that coerce argument values
from the request schema must resolve them, or a referenced integer, object or
array comes back as a JSON string.
"""

import copy
import json
import time
import unittest

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call.hunyuan_detector import HunyuanDetector
from sglang.srt.function_call.minimax_m3 import MINIMAX_NS_TOKEN, MinimaxM3Detector
from sglang.srt.function_call.qwen3_coder_detector import Qwen3CoderDetector
from sglang.srt.function_call.utils import resolve_local_schema_ref
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PARAMETERS = {
    "type": "object",
    "$defs": {
        "Count": {"type": "integer"},
        "Point": {
            "type": "object",
            "properties": {
                "x": {"$ref": "#/$defs/Count"},
                "y": {"type": "integer"},
            },
        },
        "Mode": {"type": "string", "enum": ["fast", "slow"]},
    },
    "definitions": {"Flag": {"type": "boolean"}},
    "properties": {
        "count": {"$ref": "#/$defs/Count", "description": "how many"},
        "maybe": {"anyOf": [{"$ref": "#/$defs/Count"}, {"type": "null"}]},
        "point": {"$ref": "#/$defs/Point"},
        "points": {"type": "array", "items": {"$ref": "#/$defs/Point"}},
        "mode": {"$ref": "#/$defs/Mode"},
        "flag": {"$ref": "#/definitions/Flag"},
        "loop": {"$ref": "#/$defs/Missing"},
    },
}


def _tools():
    return [
        Tool(
            type="function",
            function=Function(
                name="f", description="", parameters=copy.deepcopy(PARAMETERS)
            ),
        )
    ]


def _collect(calls):
    params = "".join(c.parameters or "" for c in calls)
    return json.loads(params)


class TestResolveLocalSchemaRef(CustomTestCase):
    def test_resolves_node_with_sibling_override(self):
        root = {"$defs": {"A": {"type": "integer", "description": "a"}}}
        out = resolve_local_schema_ref({"$ref": "#/$defs/A", "description": "b"}, root)
        self.assertEqual(out, {"type": "integer", "description": "b"})

    def test_resolves_union_branches_and_chains(self):
        root = {
            "$defs": {"A": {"$ref": "#/$defs/B"}, "B": {"type": "number"}},
            "properties": {"p": {"type": "boolean"}},
        }
        out = resolve_local_schema_ref(
            {"anyOf": [{"$ref": "#/$defs/A"}, {"$ref": "#/properties/p"}]}, root
        )
        self.assertEqual(out["anyOf"], [{"type": "number"}, {"type": "boolean"}])

    def test_escaped_pointer_and_draft07_definitions(self):
        root = {"definitions": {"a/b~c": {"type": "string"}}}
        out = resolve_local_schema_ref({"$ref": "#/definitions/a~1b~0c"}, root)
        self.assertEqual(out, {"type": "string"})

    def test_cycle_missing_and_remote_refs_stay_unresolved(self):
        root = {"$defs": {"A": {"$ref": "#/$defs/B"}, "B": {"$ref": "#/$defs/A"}}}
        out = resolve_local_schema_ref({"$ref": "#/$defs/A"}, root)
        self.assertIn("$ref", out)
        for ref in ("#/$defs/Missing", "https://example.com/s.json", "#/$defs/A/x"):
            self.assertEqual(
                resolve_local_schema_ref({"$ref": ref}, root), {"$ref": ref}
            )
        self.assertEqual(
            resolve_local_schema_ref({"$ref": "#/a"}, None), {"$ref": "#/a"}
        )

    def test_does_not_mutate_inputs(self):
        root = copy.deepcopy(PARAMETERS)
        schema = root["properties"]["maybe"]
        before = copy.deepcopy(root)
        resolve_local_schema_ref(schema, root)
        self.assertEqual(root, before)

    def test_reference_dag_expansion_is_bounded(self):
        # D_i = anyOf[D_{i+1}, D_{i+1}] expands to 2**40 nodes if unbounded.
        depth = 40
        defs = {
            f"D{i}": {"anyOf": [{"$ref": f"#/$defs/D{i + 1}"}] * 2}
            for i in range(depth)
        }
        defs[f"D{depth}"] = {"type": "integer"}
        start = time.monotonic()
        resolve_local_schema_ref({"$ref": "#/$defs/D0"}, {"$defs": defs})
        self.assertLess(time.monotonic() - start, 1.0)


class TestQwen3CoderLocalRefs(CustomTestCase):
    TEXT = (
        "<tool_call>\n<function=f>\n"
        "<parameter=count>\n5\n</parameter>\n"
        "<parameter=maybe>\n7\n</parameter>\n"
        '<parameter=point>\n{"x": 1, "y": 2}\n</parameter>\n'
        '<parameter=points>\n[{"x": 3, "y": 4}]\n</parameter>\n'
        "<parameter=mode>\nfast\n</parameter>\n"
        "<parameter=flag>\ntrue\n</parameter>\n"
        "<parameter=loop>\n9\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    EXPECTED = {
        "count": 5,
        "maybe": 7,
        "point": {"x": 1, "y": 2},
        "points": [{"x": 3, "y": 4}],
        "mode": "fast",
        "flag": True,
        "loop": "9",
    }

    def test_non_streaming(self):
        result = Qwen3CoderDetector().detect_and_parse(self.TEXT, _tools())
        self.assertEqual(json.loads(result.calls[0].parameters), self.EXPECTED)

    def test_streaming(self):
        detector, tools, calls = Qwen3CoderDetector(), _tools(), []
        for i in range(0, len(self.TEXT), 7):
            calls += detector.parse_streaming_increment(
                self.TEXT[i : i + 7], tools
            ).calls
        self.assertEqual(_collect(calls), self.EXPECTED)


class TestMinimaxM3LocalRefs(CustomTestCase):
    SEGMENTS = (
        "<tool_call>",
        '<invoke name="f">',
        "<count>5",
        "</count>",
        "<point>",
        "<x>1",
        "</x>",
        "<y>2",
        "</y>",
        "</point>",
        "<points>",
        "<item>",
        "<x>3",
        "</x>",
        "<y>4",
        "</y>",
        "</item>",
        "</points>",
        "<flag>true",
        "</flag>",
        "<mode>fast",
        "</mode>",
        "</invoke>",
        "</tool_call>",
    )
    EXPECTED = {
        "count": 5,
        "point": {"x": 1, "y": 2},
        "points": [{"x": 3, "y": 4}],
        "flag": True,
        "mode": "fast",
    }

    def test_non_streaming(self):
        text = "".join(MINIMAX_NS_TOKEN + s for s in self.SEGMENTS)
        result = MinimaxM3Detector().detect_and_parse(text, _tools())
        self.assertEqual(json.loads(result.calls[0].parameters), self.EXPECTED)

    def test_streaming(self):
        detector, tools, calls = MinimaxM3Detector(), _tools(), []
        for s in self.SEGMENTS:
            calls += detector.parse_streaming_increment(
                MINIMAX_NS_TOKEN + s, tools
            ).calls
        self.assertEqual(_collect(calls), self.EXPECTED)


class TestHunyuanLocalRefs(CustomTestCase):
    TEXT = (
        "<tool_calls><tool_call>f<tool_sep>"
        "<arg_key>count</arg_key><arg_value>5</arg_value>"
        "<arg_key>maybe</arg_key><arg_value>7</arg_value>"
        '<arg_key>point</arg_key><arg_value>{"x": 1, "y": 2}</arg_value>'
        '<arg_key>points</arg_key><arg_value>[{"x": 3, "y": 4}]</arg_value>'
        "<arg_key>mode</arg_key><arg_value>fast</arg_value>"
        "<arg_key>flag</arg_key><arg_value>true</arg_value>"
        "</tool_call></tool_calls>"
    )
    EXPECTED = {
        "count": 5,
        "maybe": 7,
        "point": {"x": 1, "y": 2},
        "points": [{"x": 3, "y": 4}],
        "mode": "fast",
        "flag": True,
    }

    def test_non_streaming(self):
        result = HunyuanDetector().detect_and_parse(self.TEXT, _tools())
        self.assertEqual(json.loads(result.calls[0].parameters), self.EXPECTED)

    def test_streaming(self):
        detector, tools, calls = HunyuanDetector(), _tools(), []
        for ch in self.TEXT:
            calls += detector.parse_streaming_increment(ch, tools).calls
        self.assertEqual(_collect(calls), self.EXPECTED)


if __name__ == "__main__":
    unittest.main()
