from typing import Any, Dict, Optional

from pydantic import BaseModel


def is_legacy_structural_tag(obj: Dict) -> bool:
    # test whether an object is a legacy structural tag
    # see `StructuralTagResponseFormat` at `sglang.srt.entrypoints.openai.protocol`
    if obj.get("structures", None) is not None:
        assert obj.get("triggers", None) is not None
        return True
    else:
        assert obj.get("format", None) is not None
        return False


def fill_json_whitespace_cap(node: Any, cap: Optional[int]) -> None:
    """Set ``max_whitespace_cnt`` on every JSON-schema format in a structural
    tag that leaves it unset, in place.

    Accepts XGrammar structural-tag models, their dict form and SGLang's legacy
    structural tag (whose single top-level cap the XGrammar backend applies to
    every structure). Explicit caps win; string contents are never capped, since
    XGrammar bounds only syntactic whitespace.
    """
    if cap is None:
        return
    if isinstance(node, BaseModel):
        fields = type(node).model_fields
        if "max_whitespace_cnt" in fields and (
            getattr(node, "type", None) == "json_schema" or "structures" in fields
        ):
            if node.max_whitespace_cnt is None:
                node.max_whitespace_cnt = cap
            return
        for name in fields:
            fill_json_whitespace_cap(getattr(node, name), cap)
    elif isinstance(node, dict):
        if node.get("type") == "json_schema" and "json_schema" in node:
            if node.get("max_whitespace_cnt") is None:
                node["max_whitespace_cnt"] = cap
            return
        if node.get("structures") is not None:
            if node.get("max_whitespace_cnt") is None:
                node["max_whitespace_cnt"] = cap
            return
        for value in node.values():
            fill_json_whitespace_cap(value, cap)
    elif isinstance(node, (list, tuple)):
        for value in node:
            fill_json_whitespace_cap(value, cap)
