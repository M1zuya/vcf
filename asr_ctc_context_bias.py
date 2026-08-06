"""Low-latency context biasing for SenseVoice CTC output.

The text context only proposes conservative near-homophone candidates.  The
original SenseVoice CTC posterior then decides whether a candidate is still
acoustically plausible.  No second ASR inference is performed.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Sequence

import numpy as np
from pypinyin import lazy_pinyin

_CONTENT_RE = re.compile(r"[\u3400-\u9fffA-Za-z0-9]")


@dataclass(frozen=True)
class CTCContextDecision:
    text: str
    raw_text: str
    changed: bool = False
    reason: str = "unchanged"
    candidate: str | None = None
    phonetic_score: float = 0.0
    raw_ctc_score: float | None = None
    candidate_ctc_score: float | None = None
    acoustic_delta_per_token: float | None = None
    max_acoustic_loss_per_token: float | None = None
    backend: str = "none"
    elapsed_ms: float = 0.0
    acoustic_available: bool = False
    fallback_allowed: bool = False

    def as_log_record(self) -> dict[str, object]:
        def rounded(value: float | None) -> float | None:
            return None if value is None else round(value, 4)

        return {
            "raw": self.raw_text,
            "corrected": self.text,
            "changed": self.changed,
            "reason": self.reason,
            "candidate": self.candidate,
            "phonetic_score": round(self.phonetic_score, 4),
            "raw_ctc_score": rounded(self.raw_ctc_score),
            "candidate_ctc_score": rounded(self.candidate_ctc_score),
            "acoustic_delta_per_token": rounded(self.acoustic_delta_per_token),
            "max_acoustic_loss_per_token": rounded(self.max_acoustic_loss_per_token),
            "backend": self.backend,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "acoustic_available": self.acoustic_available,
            "fallback_allowed": self.fallback_allowed,
        }


def unavailable_decision(raw_text: str, reason: str) -> CTCContextDecision:
    """Build a decision which explicitly permits the legacy text fallback."""
    return CTCContextDecision(
        text=raw_text,
        raw_text=raw_text,
        reason=reason,
        fallback_allowed=True,
    )


def _repeat_period(text: str) -> int | None:
    for size in range(1, len(text) // 2 + 1):
        if len(text) % size == 0 and text == text[:size] * (len(text) // size):
            return size
    return None


def _compact(text: str) -> str:
    return "".join(_CONTENT_RE.findall(text or ""))


def _soft_syllable(syllable: str) -> str:
    value = syllable.lower().replace("眉", "v")
    for source, target in (("zh", "z"), ("ch", "c"), ("sh", "s")):
        if value.startswith(source):
            value = target + value[len(source):]
            break
    if value.endswith("ng"):
        value = value[:-1]
    return value


def _aligned_phonetic_matrix(
    similarities: Sequence[Sequence[float]],
    context_start: int,
    candidate_length: int,
) -> float:
    """Fuzzy pinyin alignment that tolerates one CTC insertion/deletion."""
    if not similarities or candidate_length <= 0:
        return 0.0
    gap_penalty = 0.30
    previous = [-gap_penalty * index for index in range(candidate_length + 1)]
    for row in range(1, len(similarities) + 1):
        current = [-gap_penalty * row]
        for column in range(1, candidate_length + 1):
            similarity = similarities[row - 1][context_start + column - 1]
            current.append(max(
                previous[column - 1] + similarity,
                previous[column] - gap_penalty,
                current[column - 1] - gap_penalty,
            ))
        previous = current
    return max(0.0, previous[-1] / max(len(similarities), candidate_length))


def _context_candidates(
    raw_text: str,
    recent_assistant_text: str,
    limit: int = 4,
) -> list[tuple[str, float]]:
    """Recall short context spans for GPU-parallel acoustic verification."""
    query = _compact(raw_text)
    context = _compact(recent_assistant_text)
    if not context or not 2 <= len(query) <= 12:
        return []

    query_pinyin = [_soft_syllable(item) for item in lazy_pinyin(query, errors="ignore")]
    context_pinyin = [_soft_syllable(item) for item in lazy_pinyin(context, errors="ignore")]
    similarities = [
        [SequenceMatcher(None, query_item, context_item).ratio()
         for context_item in context_pinyin]
        for query_item in query_pinyin
    ]
    query_repeat = _repeat_period(query)
    scored: dict[str, float] = {}
    for candidate_length in range(max(2, len(query) - 1), min(len(context), len(query) + 1) + 1):
        for start in range(len(context) - candidate_length + 1):
            candidate = context[start:start + candidate_length]
            if candidate == query:
                continue
            if query_repeat is not None and candidate_length == len(query):
                if _repeat_period(candidate) != query_repeat:
                    continue
            score = _aligned_phonetic_matrix(similarities, start, candidate_length)
            if score >= 0.58:
                scored[candidate] = max(scored.get(candidate, 0.0), score)
    return sorted(scored.items(), key=lambda item: item[1], reverse=True)[:limit]


def _normalise_token_ids(tokenizer: Any, text: str) -> list[int]:
    ids = tokenizer.encode(text)
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    while isinstance(ids, list) and len(ids) == 1 and isinstance(ids[0], list):
        ids = ids[0]
    return [int(token) for token in ids]


def _numpy_ctc_score(log_probs: np.ndarray, token_ids: Sequence[int], blank: int) -> float:
    """Exact CTC sequence log probability with a vectorised state update."""
    if not token_ids or log_probs.shape[0] == 0:
        return float("-inf")
    extended = np.empty(2 * len(token_ids) + 1, dtype=np.int64)
    extended[0::2] = blank
    extended[1::2] = token_ids
    previous = np.full(len(extended), -np.inf, dtype=np.float64)
    previous[0] = log_probs[0, blank]
    previous[1] = log_probs[0, extended[1]]
    skip_allowed = np.zeros(len(extended), dtype=bool)
    skip_allowed[2:] = (extended[2:] != blank) & (extended[2:] != extended[:-2])

    for frame in log_probs[1:]:
        step = np.full_like(previous, -np.inf)
        skip = np.full_like(previous, -np.inf)
        step[1:] = previous[:-1]
        skip[2:] = np.where(skip_allowed[2:], previous[:-2], -np.inf)
        previous = np.logaddexp(np.logaddexp(previous, step), skip) + frame[extended]
    return float(np.logaddexp(previous[-1], previous[-2]))


def _score_sequences(
    log_probs: Any,
    token_sequences: Sequence[Sequence[int]],
    blank: int,
) -> tuple[list[float], str]:
    """Score candidates together on GPU, with a deterministic NumPy fallback."""
    try:
        import torch
        import torch.nn.functional as torch_functional

        if isinstance(log_probs, torch.Tensor) and log_probs.is_cuda:
            frame_scores = log_probs.detach().float()
            if frame_scores.ndim == 3:
                frame_scores = frame_scores[0]
            batch_size = len(token_sequences)
            targets = torch.tensor(
                [token for sequence in token_sequences for token in sequence],
                dtype=torch.long,
                device=frame_scores.device,
            )
            input_lengths = torch.full(
                (batch_size,), frame_scores.shape[0], dtype=torch.long,
                device=frame_scores.device,
            )
            target_lengths = torch.tensor(
                [len(sequence) for sequence in token_sequences],
                dtype=torch.long,
                device=frame_scores.device,
            )
            batched = frame_scores.unsqueeze(1).expand(-1, batch_size, -1).contiguous()
            losses = torch_functional.ctc_loss(
                batched,
                targets,
                input_lengths,
                target_lengths,
                blank=blank,
                reduction="none",
                zero_infinity=True,
            )
            return [-float(value) for value in losses.detach().cpu().tolist()], "gpu_parallel_ctc"
    except (ImportError, RuntimeError, ValueError):
        pass

    if hasattr(log_probs, "detach"):
        values = log_probs.detach().float().cpu().numpy()
    else:
        values = np.asarray(log_probs, dtype=np.float32)
    if values.ndim == 3:
        values = values[0]
    return [
        _numpy_ctc_score(values, sequence, blank)
        for sequence in token_sequences
    ], "numpy_ctc"


def rerank_with_ctc_context(
    raw_text: str,
    recent_assistant_text: str,
    log_probs: Any,
    tokenizer: Any,
    *,
    blank_id: int = 0,
    normal_max_loss_per_token: float = 3.0,
    repeated_max_loss_per_token: float = 5.2,
) -> CTCContextDecision:
    """Apply context bias only when both text and CTC evidence are acceptable."""
    started = time.perf_counter()
    query = _compact(raw_text)
    context = _compact(recent_assistant_text)
    if not context:
        return CTCContextDecision(
            text=raw_text,
            raw_text=raw_text,
            reason="candidate_no_recent_assistant_context",
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            acoustic_available=True,
        )
    if query in context:
        return CTCContextDecision(
            text=raw_text,
            raw_text=raw_text,
            reason="candidate_already_matches_context",
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            acoustic_available=True,
        )
    candidates = _context_candidates(raw_text, recent_assistant_text)
    if not candidates:
        return CTCContextDecision(
            text=raw_text,
            raw_text=raw_text,
            reason="candidate_no_eligible_candidate",
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            acoustic_available=True,
        )

    try:
        # FunASR may append punctuation after decoding.  Punctuation has no
        # corresponding context-candidate token and must not skew CTC scores.
        raw_ids = _normalise_token_ids(tokenizer, query)
        encoded_candidates = [
            (candidate, score, _normalise_token_ids(tokenizer, candidate))
            for candidate, score in candidates
        ]
        vocabulary_size = int(log_probs.shape[-1])
        if (
            not raw_ids
            or any(not ids for _, _, ids in encoded_candidates)
            or any(
                token < 0 or token >= vocabulary_size
                for token in raw_ids + [
                    token for _, _, ids in encoded_candidates for token in ids
                ]
            )
        ):
            return unavailable_decision(raw_text, "invalid_candidate_tokens")

        scores, backend = _score_sequences(
            log_probs,
            [raw_ids] + [ids for _, _, ids in encoded_candidates],
            blank_id,
        )
        raw_score = scores[0]
        ranked = []
        for (candidate, phonetic_score, candidate_ids), candidate_score in zip(
            encoded_candidates, scores[1:]
        ):
            delta_per_token = (candidate_score - raw_score) / max(1, len(candidate_ids))
            repeated = (
                _repeat_period(_compact(raw_text)) is not None
                and _repeat_period(candidate) is not None
            )
            acoustic_limit = repeated_max_loss_per_token if repeated else normal_max_loss_per_token
            accepted = bool(
                np.isfinite(delta_per_token)
                and delta_per_token >= -acoustic_limit
            )
            # Phonetic recall and acoustic evidence jointly rank a small beam.
            combined = phonetic_score + 0.20 * min(0.0, delta_per_token / acoustic_limit)
            ranked.append((accepted, combined, candidate, phonetic_score,
                           candidate_score, delta_per_token, acoustic_limit))
        ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
        accepted, _, candidate, phonetic_score, candidate_score, delta_per_token, limit = ranked[0]
        return CTCContextDecision(
            text=candidate if accepted else raw_text,
            raw_text=raw_text,
            changed=accepted,
            reason="ctc_context_accepted" if accepted else "ctc_acoustic_rejected",
            candidate=candidate,
            phonetic_score=phonetic_score,
            raw_ctc_score=raw_score,
            candidate_ctc_score=candidate_score,
            acoustic_delta_per_token=delta_per_token,
            max_acoustic_loss_per_token=limit,
            backend=backend,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            acoustic_available=True,
        )
    except Exception as error:
        decision = unavailable_decision(raw_text, f"ctc_scoring_error:{type(error).__name__}")
        return CTCContextDecision(
            **{**decision.__dict__, "elapsed_ms": (time.perf_counter() - started) * 1000.0}
        )
