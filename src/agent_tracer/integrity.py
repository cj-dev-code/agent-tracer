"""SHA-256 WORM (write-once, read-many) hash-chain utilities for span integrity."""

from __future__ import annotations

import copy
import hashlib
import hmac
import json
import re
from dataclasses import dataclass
from typing import Any, Sequence

from agent_tracer.schema import Span

GENESIS_HASH = "0" * 64
PREV_HASH_ATTR = "worm.prev_hash"
SPAN_HASH_ATTR = "worm.hash"
SEQ_ATTR = "worm.seq"
_WORM_ATTRS = frozenset({PREV_HASH_ATTR, SPAN_HASH_ATTR, SEQ_ATTR})
_SHA256_HEX_RE = re.compile(r"\A[0-9a-f]{64}\Z")


def _validate_sha256_hex(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _SHA256_HEX_RE.fullmatch(value):
        raise ValueError(f"Invalid {label}: expected 64 lowercase hex characters")
    return value


def _canonical_span_payload(span: Span) -> dict[str, Any]:
    """Extract deterministic, unrounded span content excluding WORM metadata."""
    for label, val in (
        ("start_time_ms", span.start_time_ms),
        ("end_time_ms", span.end_time_ms),
        ("cost_usd", span.cost_usd),
    ):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"Invalid {label}: expected number, got {val!r}")
    for label, val in (
        ("prompt_tokens", span.prompt_tokens),
        ("completion_tokens", span.completion_tokens),
    ):
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(f"Invalid {label}: expected int, got {val!r}")
    clean_attrs = {
        k: v for k, v in span.attributes.items() if k not in _WORM_ATTRS
    }
    return {
        "trace_id": span.trace_id,
        "span_id": span.span_id,
        "parent_span_id": span.parent_span_id,
        "name": span.name,
        "kind": span.kind,
        "start_time_ms": float(span.start_time_ms),
        "end_time_ms": float(span.end_time_ms),
        "prompt_tokens": span.prompt_tokens,
        "completion_tokens": span.completion_tokens,
        "cost_usd": float(span.cost_usd),
        "status": span.status,
        "error_type": span.error_type,
        "error_message": span.error_message,
        "agent_id": span.agent_id,
        "model": span.model,
        "attributes": clean_attrs,
    }


def compute_span_hash(span: Span, *, prev_hash: str, seq: int) -> str:
    """Compute the SHA-256 digest binding a span's content, sequence index, and prev_hash."""
    _validate_sha256_hex(prev_hash, "prev_hash")
    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
        raise ValueError(f"Invalid seq: expected non-negative int, got {seq!r}")
    envelope = {
        "seq": seq,
        "prev_hash": prev_hash,
        "span": _canonical_span_payload(span),
    }
    canonical = json.dumps(
        envelope,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def chain_spans(
    spans: Sequence[Span],
    *,
    genesis_hash: str = GENESIS_HASH,
) -> list[Span]:
    """Return new Spans sealed into an append-only SHA-256 WORM hash chain.

    Original Span instances are never mutated. Re-chaining already-chained spans
    strips prior WORM metadata keys before recomputing digests.
    """
    prev_hash = _validate_sha256_hex(genesis_hash, "genesis_hash")
    chained: list[Span] = []
    for seq, span in enumerate(spans):
        digest = compute_span_hash(span, prev_hash=prev_hash, seq=seq)
        attrs = copy.deepcopy(span.attributes)
        attrs[SEQ_ATTR] = seq
        attrs[PREV_HASH_ATTR] = prev_hash
        attrs[SPAN_HASH_ATTR] = digest
        chained.append(
            Span(
                trace_id=span.trace_id,
                span_id=span.span_id,
                parent_span_id=span.parent_span_id,
                name=span.name,
                kind=span.kind,
                start_time_ms=span.start_time_ms,
                end_time_ms=span.end_time_ms,
                prompt_tokens=span.prompt_tokens,
                completion_tokens=span.completion_tokens,
                cost_usd=span.cost_usd,
                status=span.status,
                error_type=span.error_type,
                error_message=span.error_message,
                agent_id=span.agent_id,
                model=span.model,
                attributes=attrs,
            )
        )
        prev_hash = digest
    return chained


@dataclass(frozen=True, slots=True)
class ChainVerificationResult:
    """Outcome of verifying a SHA-256 WORM span chain."""

    valid: bool
    span_count: int
    verified_count: int
    head_hash: str
    broken_index: int | None
    errors: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "span_count": self.span_count,
            "verified_count": self.verified_count,
            "head_hash": self.head_hash,
            "broken_index": self.broken_index,
            "errors": list(self.errors),
        }


def verify_span_chain(
    spans: Sequence[Span],
    *,
    genesis_hash: str = GENESIS_HASH,
) -> ChainVerificationResult:
    """Verify sequential order, link continuity, and SHA-256 digests of chained spans."""
    expected_prev = _validate_sha256_hex(genesis_hash, "genesis_hash")
    errors: list[str] = []
    broken_index: int | None = None
    verified_count = 0
    head_hash = expected_prev

    for idx, span in enumerate(spans):
        attrs = span.attributes
        seq = attrs.get(SEQ_ATTR)
        prev_hash = attrs.get(PREV_HASH_ATTR)
        recorded_hash = attrs.get(SPAN_HASH_ATTR)
        span_errors: list[str] = []

        if isinstance(seq, bool) or not isinstance(seq, int):
            span_errors.append(
                f"Span index {idx} ({span.span_id}): missing or invalid {SEQ_ATTR}"
            )
        elif seq != idx:
            span_errors.append(
                f"Span index {idx} ({span.span_id}): expected {SEQ_ATTR}={idx}, got {seq}"
            )

        if not isinstance(prev_hash, str) or not _SHA256_HEX_RE.fullmatch(prev_hash):
            span_errors.append(
                f"Span index {idx} ({span.span_id}): missing or invalid {PREV_HASH_ATTR}"
            )
        elif not hmac.compare_digest(prev_hash, expected_prev):
            span_errors.append(
                f"Span index {idx} ({span.span_id}): {PREV_HASH_ATTR} mismatch "
                f"(expected {expected_prev}, got {prev_hash})"
            )

        if not isinstance(recorded_hash, str) or not _SHA256_HEX_RE.fullmatch(recorded_hash):
            span_errors.append(
                f"Span index {idx} ({span.span_id}): missing or invalid {SPAN_HASH_ATTR}"
            )
            next_expected = expected_prev
        else:
            try:
                computed = compute_span_hash(span, prev_hash=expected_prev, seq=idx)
            except (TypeError, ValueError) as exc:
                span_errors.append(
                    f"Span index {idx} ({span.span_id}): cannot hash span payload: {exc}"
                )
            else:
                if not hmac.compare_digest(recorded_hash, computed):
                    span_errors.append(
                        f"Span index {idx} ({span.span_id}): {SPAN_HASH_ATTR} mismatch "
                        f"(expected {computed}, got {recorded_hash})"
                    )
            next_expected = recorded_hash

        if span_errors:
            if broken_index is None:
                broken_index = idx
            errors.extend(span_errors)
        else:
            verified_count += 1
            head_hash = recorded_hash  # type: ignore[assignment]

        expected_prev = next_expected

    return ChainVerificationResult(
        valid=(len(errors) == 0),
        span_count=len(spans),
        verified_count=verified_count,
        head_hash=head_hash,
        broken_index=broken_index,
        errors=tuple(errors),
    )
