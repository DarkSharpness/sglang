"""Which chat requests have their stop strings matched only after the
reasoning: serving marks a request only when its reasoning parser returns as
answer exactly the text after the think end the scheduler tracks."""

import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
from sglang.srt.parser.reasoning_parser import ReasoningParser

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _serving(parser="qwen3", encoding_adapter=None):
    serving = OpenAIServingChat.__new__(OpenAIServingChat)
    serving._reasoning_detector = ReasoningParser(parser).detector
    serving._encoding_adapter = encoding_adapter
    return serving


def _request(**kwargs):
    kwargs.setdefault("stop", ["</b>"])
    return ChatCompletionRequest(
        model="m", messages=[{"role": "user", "content": "hi"}], **kwargs
    )


def _marks(serving, request, require_reasoning=True):
    sampling_params = {"stop": request.stop, "stop_regex": request.stop_regex}
    return serving._stops_match_after_reasoning(
        request, require_reasoning, sampling_params
    )


class TestStopsMatchAfterReasoning(unittest.TestCase):
    def test_think_tag_parsers_are_marked(self):
        for parser in ("qwen3", "glm45", "hunyuan", "deepseek-v41"):
            with self.subTest(parser=parser):
                self.assertTrue(_marks(_serving(parser), _request()))

    def test_stop_regex_alone_is_marked(self):
        self.assertTrue(_marks(_serving(), _request(stop=None, stop_regex=["x"])))

    def test_parsers_with_their_own_format_are_not_marked(self):
        # Their parsers can take text before the tracked think end as answer.
        for parser in ("kimi_k3", "muse", "inkling", "minimax-m3", "xing4_0"):
            with self.subTest(parser=parser):
                self.assertFalse(_marks(_serving(parser), _request()))

    def test_encoded_chat_formats_are_not_marked(self):
        self.assertFalse(_marks(_serving(encoding_adapter=object()), _request()))

    def test_requests_whose_answer_may_precede_the_think_end_are_not_marked(self):
        serving = _serving()
        self.assertFalse(_marks(serving, _request(), require_reasoning=False))
        self.assertFalse(_marks(serving, _request(stop=None)))
        self.assertFalse(_marks(serving, _request(separate_reasoning=False)))
        self.assertFalse(
            _marks(
                serving,
                _request(chat_template_kwargs={"force_nonempty_content": True}),
            )
        )
        continued = ChatCompletionRequest(
            model="m",
            messages=[
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "<think>a</think>b"},
            ],
            stop=["</b>"],
            continue_final_message=True,
        )
        self.assertFalse(_marks(serving, continued))


if __name__ == "__main__":
    unittest.main()
