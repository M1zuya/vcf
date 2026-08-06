"""Conservative ASR correction using the immediately preceding reply."""

from __future__ import annotations

import re
import random
from dataclasses import dataclass
from difflib import SequenceMatcher

from pypinyin import lazy_pinyin


_CONTENT_RE = re.compile(r"[\u3400-\u9fffA-Za-z0-9]")
_CHINESE_RE = re.compile(r"[\u3400-\u9fff]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_NON_CHINESE_SPEECH_RE = re.compile(r"[\u3040-\u30ff\uac00-\ud7af\ufffd]")
_UNKNOWN_TOKEN_RE = re.compile(r"(?:<|\[)\s*unk\s*(?:>|\])", re.IGNORECASE)
_ALLOWED_SINGLE_UTTERANCES = frozenset(
    "嗯啊哦噢好对行是停讲说走来去能会想要不没有在喂嗨谢再"
)
_ASR_CLARIFICATION_REPLIES = {
    "su_shi": (
        "方才那句话我没听真切，你能再说一遍吗？",
        "这句我没有听清，劳烦你再说一次，可以吗？",
    ),
    "li_bai": (
        "方才那句我没听清，你再说一遍如何？",
        "这句话听得不真切，你能再说一次吗？",
    ),
    "li_qingzhao": (
        "方才那句话有些含混，你能再说一遍吗？",
        "这句我听得不够真切，劳烦你再说一次，可以吗？",
    ),
}
_REPLY_RANDOM = random.SystemRandom()


@dataclass(frozen=True)
class ASRCorrection:
    text: str
    changed: bool = False
    score: float = 0.0
    source: str | None = None
    reason: str = "unchanged"
    candidate: str | None = None
    candidates: tuple[tuple[str, float], ...] = ()
    threshold: float | None = None
    second_score: float = 0.0

    def as_log_record(self, raw_text: str) -> dict[str, object]:
        """Return a compact, JSON-serializable correction decision record."""
        return {
            "raw": raw_text,
            "corrected": self.text,
            "changed": self.changed,
            "reason": self.reason,
            "source": self.source,
            "candidate": self.candidate,
            "score": round(self.score, 4),
            "second_score": round(self.second_score, 4),
            "threshold": self.threshold,
            "candidates": [
                {"text": text, "score": round(score, 4)}
                for text, score in self.candidates
            ],
        }


@dataclass(frozen=True)
class ASRClarification:
    required: bool = False
    reason: str = "clear"

    def as_log_record(
        self,
        raw_text: str,
        correction: ASRCorrection | None = None,
    ) -> dict[str, object]:
        return {
            "raw": raw_text,
            "required": self.required,
            "reason": self.reason,
            "correction_reason": correction.reason if correction else None,
            "correction_score": round(correction.score, 4) if correction else 0.0,
        }


def _compact(text: str) -> str:
    return "".join(_CONTENT_RE.findall(text or ""))


def assess_asr_for_clarification(
    asr_text: str,
    recent_assistant_text: str = "",
    correction: ASRCorrection | None = None,
    asr_error: bool = False,
) -> ASRClarification:
    """Ask for repetition only for observable ASR uncertainty.

    Unusual claims and uncommon words are intentionally not rejected here.
    The gate handles empty/garbled output and unresolved near-homophone cases;
    semantic uncertainty remains a dialogue-policy decision.
    """
    raw = str(asr_text or "").strip()
    if asr_error:
        return ASRClarification(True, "asr_exception")
    if not raw:
        return ASRClarification(True, "empty_result")
    if _UNKNOWN_TOKEN_RE.search(raw) or _NON_CHINESE_SPEECH_RE.search(raw):
        return ASRClarification(True, "garbled_script")

    content = _compact(raw)
    if not content:
        return ASRClarification(True, "no_content")

    chinese_count = len(_CHINESE_RE.findall(raw))
    latin_count = len(_LATIN_RE.findall(raw))
    if latin_count and (chinese_count == 0 or latin_count >= max(2, chinese_count)):
        return ASRClarification(True, "foreign_or_mixed_fragment")

    if len(content) == 1:
        if content.isdigit() and str(recent_assistant_text).rstrip().endswith(("？", "?")):
            return ASRClarification()
        if content not in _ALLOWED_SINGLE_UTTERANCES:
            return ASRClarification(True, "isolated_fragment")

    if correction and not correction.changed:
        if correction.reason == "ambiguous_candidates":
            return ASRClarification(True, "ambiguous_context_candidates")
        if (
            correction.reason == "below_threshold"
            and correction.threshold is not None
            and correction.score >= correction.threshold - 0.025
            and len(content) <= 8
        ):
            return ASRClarification(True, "uncertain_context_near_match")
    return ASRClarification()


def get_asr_clarification_reply(character_id: str, variant: int | None = None) -> str:
    """Return a short in-character repetition request without invoking the LLM."""
    replies = _ASR_CLARIFICATION_REPLIES.get(
        str(character_id or ""),
        _ASR_CLARIFICATION_REPLIES["su_shi"],
    )
    if variant is None:
        return _REPLY_RANDOM.choice(replies)
    return replies[variant % len(replies)]


def _repeat_period(text: str) -> int | None:
    for size in range(1, len(text) // 2 + 1):
        if len(text) % size == 0 and text == text[:size] * (len(text) // size):
            return size
    return None


def _soft_syllable(syllable: str) -> str:
    value = syllable.lower().replace("ü", "v")
    for source, target in (("zh", "z"), ("ch", "c"), ("sh", "s")):
        if value.startswith(source):
            value = target + value[len(source):]
            break
    if value.endswith("ng"):
        value = value[:-1]
    return value


def _phonetic_score(left: str, right: str) -> float:
    left_pinyin = [_soft_syllable(item) for item in lazy_pinyin(left, errors="ignore")]
    right_pinyin = [_soft_syllable(item) for item in lazy_pinyin(right, errors="ignore")]
    if not left_pinyin or len(left_pinyin) != len(right_pinyin):
        return 0.0
    return sum(
        SequenceMatcher(None, a, b).ratio()
        for a, b in zip(left_pinyin, right_pinyin)
    ) / len(left_pinyin)


def correct_asr_with_recent_reply(
    asr_text: str,
    recent_assistant_text: str,
) -> ASRCorrection:
    """Correct a short near-homophone only when the previous reply disambiguates it.

    The correction scope is intentionally narrow: 2-12 content characters,
    an equal-length phrase that was actually spoken in the immediately
    preceding assistant reply, and a high phonetic score with a clear winner.
    Repeated short phrases receive a slightly lower threshold because this is
    the common user-echo case (for example 深度深度 -> 争渡争渡).
    """
    query = _compact(asr_text)
    context = _compact(recent_assistant_text)
    if not context:
        return ASRCorrection(asr_text, reason="no_recent_assistant_context")
    if not 2 <= len(query) <= 12:
        return ASRCorrection(asr_text, reason="query_length_out_of_range")
    if len(context) < len(query):
        return ASRCorrection(asr_text, reason="context_shorter_than_query")
    if query in context:
        return ASRCorrection(asr_text, reason="already_matches_context")

    repeat_period = _repeat_period(query)
    scored: dict[str, float] = {}
    for start in range(len(context) - len(query) + 1):
        candidate = context[start:start + len(query)]
        if candidate == query:
            continue
        if repeat_period is not None and _repeat_period(candidate) != repeat_period:
            continue
        scored[candidate] = max(scored.get(candidate, 0.0), _phonetic_score(query, candidate))

    if not scored:
        return ASRCorrection(asr_text, reason="no_eligible_candidate")
    ranked = sorted(scored.items(), key=lambda item: item[1], reverse=True)
    best_text, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    threshold = 0.82 if repeat_period is not None else 0.90
    top_candidates = tuple(ranked[:3])
    if best_score < threshold:
        return ASRCorrection(
            asr_text,
            score=best_score,
            reason="below_threshold",
            candidate=best_text,
            candidates=top_candidates,
            threshold=threshold,
            second_score=second_score,
        )
    if best_score - second_score < 0.08:
        return ASRCorrection(
            asr_text,
            score=best_score,
            reason="ambiguous_candidates",
            candidate=best_text,
            candidates=top_candidates,
            threshold=threshold,
            second_score=second_score,
        )
    return ASRCorrection(
        best_text,
        changed=True,
        score=best_score,
        source="recent_assistant",
        reason="corrected_unique_high_confidence",
        candidate=best_text,
        candidates=top_candidates,
        threshold=threshold,
        second_score=second_score,
    )
