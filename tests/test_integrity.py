"""Unit tests for SHA-256 WORM span chain sealing and tamper detection."""

from __future__ import annotations

import copy
import unittest

from agent_tracer import (
    GENESIS_HASH,
    PREV_HASH_ATTR,
    SEQ_ATTR,
    SPAN_HASH_ATTR,
    chain_spans,
    compute_span_hash,
    verify_span_chain,
)
from agent_tracer.samples import get_sample_spans
from agent_tracer.schema import Span, load_spans_from_jsonl, spans_to_jsonl


class TestSpanChainIntegrity(unittest.TestCase):
    def test_empty_chain_is_valid(self) -> None:
        self.assertEqual(chain_spans([]), [])
        res = verify_span_chain([])
        self.assertTrue(res.valid)
        self.assertEqual(res.span_count, 0)
        self.assertEqual(res.verified_count, 0)
        self.assertEqual(res.head_hash, GENESIS_HASH)
        self.assertIsNone(res.broken_index)
        self.assertEqual(res.errors, ())

    def test_chain_and_verify_samples_without_mutating_inputs(self) -> None:
        for name in ("healthy", "loop_storm", "timeout_cascade"):
            original = get_sample_spans(name)
            snapshot = copy.deepcopy([s.attributes for s in original])
            chained = chain_spans(original)
            self.assertEqual([s.attributes for s in original], snapshot)
            self.assertEqual(len(chained), len(original))
            res = verify_span_chain(chained)
            self.assertTrue(res.valid, f"{name} failed: {res.errors}")
            self.assertEqual(res.span_count, len(original))
            self.assertEqual(res.verified_count, len(original))
            self.assertEqual(len(res.head_hash), 64)
            self.assertEqual(chained[0].attributes[PREV_HASH_ATTR], GENESIS_HASH)
            for idx in range(1, len(chained)):
                self.assertEqual(chained[idx].attributes[SEQ_ATTR], idx)
                self.assertEqual(
                    chained[idx].attributes[PREV_HASH_ATTR],
                    chained[idx - 1].attributes[SPAN_HASH_ATTR],
                )
            dumped = res.to_dict()
            self.assertTrue(dumped["valid"])
            self.assertEqual(dumped["errors"], [])

    def test_jsonl_roundtrip_and_int_float_cost_normalization(self) -> None:
        spans = [
            Span("t1", "s1", None, "root", "subagent", 0, 100, cost_usd=0),
            Span("t1", "s2", "s1", "llm", "llm", 10, 90, prompt_tokens=10, cost_usd=0.0025),
        ]
        chained = chain_spans(spans)
        reloaded = load_spans_from_jsonl(spans_to_jsonl(chained))
        res = verify_span_chain(reloaded)
        self.assertTrue(res.valid, res.errors)

    def test_rechain_is_idempotent_and_custom_genesis_binds(self) -> None:
        spans = get_sample_spans("healthy")
        once = chain_spans(spans)
        twice = chain_spans(once)
        self.assertEqual(
            [s.attributes[SPAN_HASH_ATTR] for s in once],
            [s.attributes[SPAN_HASH_ATTR] for s in twice],
        )

        custom_genesis = "a" * 64
        custom = chain_spans(spans, genesis_hash=custom_genesis)
        self.assertTrue(verify_span_chain(custom, genesis_hash=custom_genesis).valid)
        wrong = verify_span_chain(custom, genesis_hash=GENESIS_HASH)
        self.assertFalse(wrong.valid)
        self.assertEqual(wrong.broken_index, 0)

    def test_invalid_genesis_hash_raises(self) -> None:
        with self.assertRaises(ValueError):
            chain_spans([], genesis_hash="not-a-hash")
        with self.assertRaises(ValueError):
            verify_span_chain([], genesis_hash="A" * 64)
        with self.assertRaises(ValueError):
            compute_span_hash(get_sample_spans("healthy")[0], prev_hash=GENESIS_HASH, seq=True)  # type: ignore[arg-type]

    def test_detects_field_and_sub_microdollar_tampering(self) -> None:
        base = chain_spans(get_sample_spans("healthy"))

        for field_name, new_value in (
            ("name", "tampered.op"),
            ("status", "error"),
            ("prompt_tokens", 999999),
            ("cost_usd", base[1].cost_usd + 1e-7),
            ("error_message", "injected"),
            ("model", "other-model"),
            ("end_time_ms", base[1].end_time_ms + 1.0),
        ):
            tampered = copy.deepcopy(base)
            setattr(tampered[1], field_name, new_value)
            res = verify_span_chain(tampered)
            self.assertFalse(res.valid, f"Tamper on {field_name} went undetected")
            self.assertEqual(res.broken_index, 1)

    def test_detects_attribute_and_worm_extra_tampering(self) -> None:
        base = chain_spans(get_sample_spans("loop_storm"))
        tampered = copy.deepcopy(base)
        tampered[2].attributes["url"] = "https://evil.invalid/"
        res = verify_span_chain(tampered)
        self.assertFalse(res.valid)
        self.assertEqual(res.broken_index, 2)

        extra = copy.deepcopy(base)
        extra[0].attributes["worm.extra"] = "bypass"
        res_extra = verify_span_chain(extra)
        self.assertFalse(res_extra.valid)
        self.assertEqual(res_extra.broken_index, 0)

    def test_detects_hash_flip_and_prev_link_tampering(self) -> None:
        base = chain_spans(get_sample_spans("healthy"))
        bad_hash = copy.deepcopy(base)
        orig = bad_hash[1].attributes[SPAN_HASH_ATTR]
        bad_hash[1].attributes[SPAN_HASH_ATTR] = ("0" if orig[0] != "0" else "1") + orig[1:]
        res = verify_span_chain(bad_hash)
        self.assertFalse(res.valid)
        self.assertEqual(res.broken_index, 1)
        # Downstream span link now mismatches expected_prev from tampered hash or recomputation.
        self.assertGreaterEqual(len(res.errors), 2)

        bad_prev = copy.deepcopy(base)
        bad_prev[2].attributes[PREV_HASH_ATTR] = "f" * 64
        res_prev = verify_span_chain(bad_prev)
        self.assertFalse(res_prev.valid)
        self.assertEqual(res_prev.broken_index, 2)

    def test_detects_reordering_deletion_insertion_and_duplication(self) -> None:
        base = chain_spans(get_sample_spans("healthy"))

        swapped = copy.deepcopy(base)
        swapped[1], swapped[2] = swapped[2], swapped[1]
        self.assertFalse(verify_span_chain(swapped).valid)

        deleted_mid = copy.deepcopy(base)
        del deleted_mid[2]
        res_del = verify_span_chain(deleted_mid)
        self.assertFalse(res_del.valid)
        self.assertEqual(res_del.broken_index, 2)

        deleted_head = copy.deepcopy(base[1:])
        res_head = verify_span_chain(deleted_head)
        self.assertFalse(res_head.valid)
        self.assertEqual(res_head.broken_index, 0)

        dup = copy.deepcopy(base)
        dup.insert(2, copy.deepcopy(base[1]))
        self.assertFalse(verify_span_chain(dup).valid)

        rogue = copy.deepcopy(base)
        rogue.insert(1, get_sample_spans("healthy")[0])
        self.assertFalse(verify_span_chain(rogue).valid)

    def test_detects_unchained_bool_seq_uppercase_hash_and_nan(self) -> None:
        unchained = verify_span_chain(get_sample_spans("healthy"))
        self.assertFalse(unchained.valid)
        self.assertEqual(unchained.broken_index, 0)

        base = chain_spans(get_sample_spans("healthy"))
        bool_seq = copy.deepcopy(base)
        bool_seq[0].attributes[SEQ_ATTR] = False
        self.assertFalse(verify_span_chain(bool_seq).valid)

        upper_hash = copy.deepcopy(base)
        upper_hash[0].attributes[SPAN_HASH_ATTR] = upper_hash[0].attributes[SPAN_HASH_ATTR].upper()
        self.assertFalse(verify_span_chain(upper_hash).valid)

        nan_span = copy.deepcopy(base)
        nan_span[1].cost_usd = float("nan")
        res_nan = verify_span_chain(nan_span)
        self.assertFalse(res_nan.valid)
        self.assertEqual(res_nan.broken_index, 1)


if __name__ == "__main__":
    unittest.main()
