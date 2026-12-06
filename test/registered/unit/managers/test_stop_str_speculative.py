"""Regression for stop-string / stop-regex finishing under speculative decoding
(multi-token commits): a stop committed mid-chunk must (1) trigger the finish
check and (2) set finished_len so the emitted output is trimmed at the stop, not
leaking tokens accepted after it. Drives the real `Req.update_finish_state` with
a fake tokenizer; pure CPU. Each test guards a distinct branch of
`_locate_str_stop_finished_len` / `_check_str_based_finish`."""

import unittest
from array import array

from sglang.srt.managers.req import Req
from sglang.srt.sampling.sampling_params import (
    REQUEST_STOP_AFTER_REASONING_KEY,
    SamplingParams,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

# Token id -> decoded text; decode() concatenates. Distinct symbols so no
# accidental cross-matches (10-39 are lowercase letters).
STOP_ID = 1
EOS_ID = 2
ID_TO_TEXT = {
    STOP_ID: "STOP",
    EOS_ID: "",
    **{i: chr(ord("a") + i % 26) for i in range(10, 40)},
    60: "a",
    61: ".",
    62: "b",
    63: ".",
    70: "X",
    71: "Y",
}

# "STOP" (index 3) sits 6 tokens back: outside the old (stop_str_max_len + 1)
# window, inside the one widened by new_accepted_len.
MIDCHUNK = [10, 11, 12, STOP_ID, 20, 21, 22, 23, 24]


class _FakeTokenizer:
    eos_token_id = -1
    additional_stop_token_ids = None

    def decode(self, ids):
        return "".join(ID_TO_TEXT[int(i)] for i in ids)


class _MockTokenizerForNormalize:
    """Mock tokenizer for normalize() - returns char-count as token list."""

    def encode(self, s, add_special_tokens=False):
        return list(range(len(s)))  # One "token" per character


def _make_req(output_ids, stop=None, stop_regex=None, eos_token_ids=frozenset()):
    sp = SamplingParams(max_new_tokens=1000, stop=stop, stop_regex=stop_regex)
    sp.normalize(tokenizer=_MockTokenizerForNormalize())  # char-based stop_str_max_len
    req = Req(
        rid="t",
        origin_input_text="",
        origin_input_ids=array("q", [0]),
        sampling_params=sp,
        eos_token_ids=eos_token_ids,
        vocab_size=10_000,
    )
    req.tokenizer = _FakeTokenizer()
    req.output_ids = array("q", output_ids)
    return req


class TestStopStrSpeculative(unittest.TestCase):
    # --- _locate_str_stop_finished_len: loop match / fallback / empty loop / span ---
    def test_stop_str_midchunk(self):
        # Loop match: "STOP" (index 3) finishes; finished_len lands just past it,
        # so the 5 trailing tokens are dropped.
        req = _make_req(MIDCHUNK, stop=["STOP"])
        req.update_finish_state(new_accepted_len=6)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_reason.matched, "STOP")
        self.assertEqual(req.finished_len, 4)

    def test_stop_str_wins_over_eos_in_same_step(self):
        # A step accepting both the stop string and EOS must finish as
        # FINISH_MATCHED_STR with finished_len past the stop string, not as
        # FINISH_MATCHED_TOKEN trimming only the EOS token (which leaks "STOP").
        req = _make_req(
            [10, 11, STOP_ID, EOS_ID], stop=["STOP"], eos_token_ids={EOS_ID}
        )
        req.update_finish_state(new_accepted_len=4)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_reason.matched, "STOP")
        self.assertEqual(req.finished_len, 3)

    def test_stop_str_at_chunk_end_uses_full_len(self):
        # Stop is the last token -> loop never matches before the full window ->
        # fallback returns len(output_ids).
        req = _make_req([10, 11, 12, 20, 21, STOP_ID], stop=["STOP"])
        req.update_finish_state(new_accepted_len=6)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_len, 6)

    def test_stop_str_non_spec_single_token(self):
        # new_accepted_len == 1: locate's range is empty -> fallback (non-spec
        # path preserved, no extra decode).
        req = _make_req([10, 11, STOP_ID], stop=["STOP"])
        req.update_finish_state(new_accepted_len=1)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_len, 3)

    def test_stop_str_spanning_two_tokens(self):
        # "XY" completes only once both tokens (70, 71) are decoded -> finished_len
        # covers both; trailing tokens dropped.
        req = _make_req([10, 11, 70, 71, 20, 21], stop=["XY"])
        req.update_finish_state(new_accepted_len=6)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_len, 4)

    # --- regex matched() branch ---
    def test_stop_regex_midchunk(self):
        req = _make_req([10, 11, 70, 71, 20, 21], stop_regex=[r"XY"])
        req.update_finish_state(new_accepted_len=6)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_reason.matched, r"XY")
        self.assertEqual(req.finished_len, 4)

    def test_stop_regex_end_anchored_trims_at_first_match(self):
        # Documents current behavior: text "a.b." matches `\.$` at the chunk end,
        # but locate scans growing prefixes and stops at the FIRST period ("a."),
        # so finished_len == 2 and "b." is dropped.
        req = _make_req([60, 61, 62, 63], stop_regex=[r"\.$"])
        req.update_finish_state(new_accepted_len=4)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_reason.matched, r"\.$")
        self.assertEqual(req.finished_len, 2)

    def test_stop_regex_end_anchored_midchunk(self):
        """An end-anchored stop_regex that matches only after a token accepted
        mid-step ("a." in "a.b") must still finish the request."""
        req = _make_req([60, 61, 62], stop_regex=[r"[.!?]\s*$"])
        req.update_finish_state(new_accepted_len=3)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_reason.matched, r"[.!?]\s*$")
        self.assertEqual(req.finished_len, 2)


THINK_END_ID = 80
ID_TO_TEXT[THINK_END_ID] = "</think>"


def _feed(req, ids, step, think_end_ids=(THINK_END_ID,)):
    """Commit ids step tokens at a time, tracking reasoning before the finish
    check as the batch result processor does."""
    for pos in range(0, len(ids), step):
        chunk = ids[pos : pos + step]
        req.output_ids.extend(chunk)
        req.update_reasoning_tokens(chunk, list(think_end_ids))
        req.update_finish_state(new_accepted_len=len(chunk))
        if req.finished():
            return


class TestStopStrAfterReasoning(unittest.TestCase):
    """For a request serving marked (its parser starts the answer at the think
    end), a stop string the model writes while reasoning must not finish it:
    stops delimit the answer."""

    def _req(self, mark=True, **kwargs):
        req = _make_req([], **kwargs)
        req.require_reasoning = True
        if mark:
            req.sampling_params.custom_params = {REQUEST_STOP_AFTER_REASONING_KEY: True}
        return req

    def test_stop_in_reasoning_is_ignored(self):
        for step in (1, 3, 8):
            with self.subTest(step=step):
                req = self._req(stop=["STOP"])
                # reasoning: a b STOP c </think> | answer: d STOP e
                _feed(req, [10, 11, STOP_ID, 12, THINK_END_ID, 13, STOP_ID, 14], step)
                self.assertTrue(req.finished())
                self.assertEqual(req.finished_reason.matched, "STOP")
                self.assertEqual(req.finished_len, 7)

    def test_stop_only_in_reasoning_never_fires(self):
        req = self._req(stop=["STOP"])
        _feed(req, [10, STOP_ID, 11], 1)
        self.assertFalse(req.finished())
        self.assertFalse(req.check_match_stop_str_prefix())

    def test_stop_regex_in_reasoning_is_ignored(self):
        req = self._req(stop_regex=[r"S.OP"])
        _feed(req, [10, STOP_ID, THINK_END_ID, 11, STOP_ID, 12], 6)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_len, 5)

    def test_unmarked_request_matches_reasoning_too(self):
        req = self._req(mark=False, stop=["STOP"])
        _feed(req, [10, STOP_ID, THINK_END_ID, 11, STOP_ID], 1)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_len, 2)

    def test_marked_request_without_think_end_ids_matches_everything(self):
        # No tracked think end (the parser has no usable ids): nothing gates.
        req = self._req(stop=["STOP"])
        for token in [10, STOP_ID]:
            req.output_ids.append(token)
            req.update_finish_state()
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_len, 2)

    def test_without_reasoning_tracking_stop_still_matches_everything(self):
        req = _make_req([], stop=["STOP"])
        for token in [10, STOP_ID]:
            req.output_ids.append(token)
            req.update_finish_state()
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_len, 2)


if __name__ == "__main__":
    unittest.main()
