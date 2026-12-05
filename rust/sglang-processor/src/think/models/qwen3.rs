//! Qwen3 through Qwen3.8 (`Qwen3Detector` in `parser/reasoning_parser.py`):
//! a `<tool_call>` anywhere also ends the reasoning, and the template's
//! `</think>\n\n` separator is not answer content.

use crate::think::{ReasoningDefault, TagConfig};

pub(super) const THINK: TagConfig = TagConfig {
    start: "<think>",
    end: "</think>",
    tool_start: Some("<tool_call>"),
    reasoning_default: ReasoningDefault::on_unless("enable_thinking"),
    tool_start_at_line_start: false,
    end_separator: "\n\n",
};
