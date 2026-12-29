"""
TRUST-RAG V2 — Decision Extractor
===================================
Reads the yes/no/maybe decision that a model stated in its answer.

A decision is only ever read, never inferred. An answer resolves to one of:
  1. "stated"   : the answer itself states a decision
  2. "followup" : it does not, but the same model gave one when asked again
                  (see BiomedicalGenerator.generate)
  3. "unparsed" : neither; scored as incorrect

Usage
-----
    from src.decision_extractor import DecisionExtractor
    extractor = DecisionExtractor()
    result = extractor.extract("The evidence shows... FINAL ANSWER: YES")
    result["decision"], result["method"]   # "yes", "stated"
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from src.utils import get_logger

logger = get_logger(__name__)

UNPARSED = "unparsed"

# The word must end its phrase, so "the answer is no longer clear" and an
# echoed "YES, NO, or MAYBE" are not read as decisions.
_WORD = (
    r"[\"'(\[]*\b(yes|no|maybe)\b"
    r"(?!\s*[,/|]?\s*(?:or\s+)?(?:yes|no|maybe)\b)"
    r"(?=[^\S\n]*(?:[^\w\s]|\n|$))"
)
_FINAL = re.compile(
    r"\bfinal\s+(?:answer|decision|conclusion|verdict)\s*(?:is\b|:|-)?\s*:?\s*" + _WORD,
    re.IGNORECASE,
)
_MARKED = re.compile(
    r"\b(?:answer|decision|conclusion|verdict)"
    r"(?:\s+to\s+(?:this|the)(?:\s+research)?\s+question)?\s*(?:is\b|:)\s*:?\s*" + _WORD,
    re.IGNORECASE,
)
# Unlabelled decisions: alone on a line, or in capitals at the start of a line
# ("YES, a coordinator improves...") or the end of the text ("Therefore, YES.").
_BARE = re.compile(
    r"^\s*(?i:(yes|no|maybe))\s*[.!]?\s*$"
    r"|^\s*(YES|NO|MAYBE)(?=\s*[,.:;!—–-])(?!\s*,\s*(?:or\s+)?(?:YES|NO|MAYBE)\b)"
    r"|(?<!or )\b(YES|NO|MAYBE)\s*[.!]?\s*\Z",
    re.MULTILINE,
)


def parse_decision(text: str | None) -> str | None:
    """Return the decision stated in ``text``, or None if there isn't one.

    A labelled decision beats an unlabelled one, and the last label wins
    because models sometimes revise themselves. Unlabelled decisions that
    disagree with each other are treated as no decision.
    """
    if not text:
        return None
    text = re.sub(r"[*_`#]+", "", text)  # drop Markdown emphasis

    for pattern in (_FINAL, _MARKED):
        matches = pattern.findall(text)
        if matches:
            return matches[-1].lower()

    bare = {next(g for g in m.groups() if g).lower() for m in _BARE.finditer(text)}
    return bare.pop() if len(bare) == 1 else None


class DecisionExtractor:
    """Resolve saved answers to yes/no/maybe, or "unparsed"."""

    @classmethod
    def from_config(cls, config: dict | None = None) -> "DecisionExtractor":
        return cls()

    def extract(self, text: str, followup_output: str | None = None) -> dict[str, str]:
        """Return {"decision": ..., "method": "stated" | "followup" | "unparsed"}."""
        decision = parse_decision(text)
        if decision:
            return {"decision": decision, "method": "stated"}

        decision = parse_decision(followup_output)
        if decision:
            return {"decision": decision, "method": "followup"}

        return {"decision": UNPARSED, "method": "unparsed"}

    def extract_batch(self, gen_outputs: list[dict[str, Any]]) -> list[dict[str, str]]:
        """Extract decisions from saved generation records."""
        results = [
            self.extract(g["raw_output"], g.get("followup_output")) for g in gen_outputs
        ]
        logger.info(f"Decision extraction: {summarize_decisions(gen_outputs, results)}")
        return results


def summarize_decisions(
    gen_outputs: list[dict[str, Any]], decisions: list[dict[str, str]]
) -> dict[str, Any]:
    """Counts showing how decisions were obtained and how many answers were cut off."""
    methods = Counter(d["method"] for d in decisions)
    n = len(decisions)
    return {
        "n_answers": n,
        "stated": methods["stated"],
        "followup": methods["followup"],
        "unparsed": methods["unparsed"],
        "unparsed_rate": round(methods["unparsed"] / n, 4) if n else None,
        "hit_token_limit": sum(g.get("finish_reason") == "length" for g in gen_outputs),
    }
