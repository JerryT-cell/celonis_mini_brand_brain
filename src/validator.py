"""
Brand Constitution validator.

A deterministic, post-generation compliance layer. The LLM is instructed to
follow the Brand Constitution, but instructions are not enforcement — so every
generated answer is also checked programmatically against pattern-based rules.

This is intentionally *not* an LLM-as-judge (which a production system might add
for nuanced rules like "unsupported claims"). It is a fast, explainable,
zero-cost safety net for the rules that can be checked with text patterns.

Design principle: the user is a brand-team member with judgment, not an external
customer. So the validator never withholds the answer — it annotates it:

    🟢 CLEAN    — all checks pass; answer returned as-is.
    🟡 FLAGGED  — soft violations (e.g. an uncited superlative); answer returned
                  with a warning to verify before publishing.
    🔴 BLOCKED  — hard violations (e.g. a named competitor); answer returned but
                  marked non-compliant, with the offending content surfaced.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum


class Severity(str, Enum):
    """Compliance tiers, ordered CLEAN < FLAGGED < BLOCKED."""

    CLEAN = "clean"
    FLAGGED = "flagged"
    BLOCKED = "blocked"


_SEVERITY_ORDER = {Severity.CLEAN: 0, Severity.FLAGGED: 1, Severity.BLOCKED: 2}


@dataclass
class Violation:
    """A single rule violation found in an answer."""

    rule_id: str
    rule_name: str
    severity: Severity
    message: str
    matches: list[str] = field(default_factory=list)


@dataclass
class ValidationResult:
    """The aggregate outcome of validating one answer."""

    status: Severity
    violations: list[Violation] = field(default_factory=list)

    @property
    def is_clean(self) -> bool:
        return self.status == Severity.CLEAN

    @property
    def is_flagged(self) -> bool:
        return self.status == Severity.FLAGGED

    @property
    def is_blocked(self) -> bool:
        return self.status == Severity.BLOCKED


# --- Rule data ---------------------------------------------------------------

# Rule 4 — process-mining / automation competitors that must never be named.
# (Bare "SAP" is deliberately excluded: Celonis works *alongside* SAP, so the
# name appears legitimately; only "SAP Signavio" / "Signavio" are competitors.)
COMPETITORS = [
    "SAP Signavio",
    "Signavio",
    "UiPath",
    "Microsoft Power Automate",
    "Power Automate",
    "IBM Process Mining",
    "Software AG",
    "ARIS",
    "Apromore",
    "Minit",
    "QPR",
    "Mehrwerk",
    "Lana Labs",
    "Mavim",
    "Blue Prism",
    "Automation Anywhere",
    "Pegasystems",
    "Appian",
]

# Rule 7 — superlatives that require a verifiable third-party citation.
SUPERLATIVES = [
    "best",
    "leading",
    "#1",
    "number one",
    "world-class",
    "world class",
    "unrivaled",
    "unrivalled",
    "unmatched",
    "fastest",
    "largest",
    "most advanced",
    "the only",
    "the first",
]

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_CITATION = re.compile(r"\[source\b", re.IGNORECASE)

# Rule 1 — miscategorization. Matches "Celonis is a/an/the [..] process mining
# tool / analytics company / AI platform", but NOT approved phrasing like
# "traditional process mining tools" (no "Celonis is a ..." appositive there).
_CATEGORY_RE = re.compile(
    r"\bcelonis\b\s*,?\s*(?:is\s+)?(?:a|an|the)\s+(?:[\w-]+\s+){0,2}"
    r"(process[\s-]?mining|analytics|ai)[\s-]+"
    r"(company|tool|tools|platform|vendor|software|solution)",
    re.IGNORECASE,
)

# Rule 6 — ERP/CRM replacement claims, with a negation guard so that approved
# phrasing ("works alongside, does not replace, ERP") is not flagged.
_ERP_REPLACE = re.compile(r"\breplac(?:e|es|ed|ing|ement)\b", re.IGNORECASE)
_ERP_TARGET = re.compile(r"\b(erp|crm|sap)\b", re.IGNORECASE)
_ERP_NEGATION = re.compile(
    r"\b(not|never|n't|alongside|rather than|instead of|complement|"
    r"works? with|without|augment)\b",
    re.IGNORECASE,
)

# Rule 2 — terms that must be capitalized exactly (case-sensitive lowercase hits).
_CAP_PATTERNS = {
    "Celonis": re.compile(r"\bcelonis\b"),
    "Celosphere": re.compile(r"\bcelosphere\b"),
    "Process Intelligence": re.compile(r"\bprocess intelligence\b"),
}


def _word_pattern(term: str) -> str:
    """Word-boundary pattern for alphanumeric terms; literal for the rest (#1)."""
    if term[:1].isalnum() and term[-1:].isalnum():
        return rf"\b{re.escape(term)}\b"
    return re.escape(term)


# --- Individual checks -------------------------------------------------------


def _check_competitors(answer: str) -> Violation | None:
    found = [
        name
        for name in COMPETITORS
        if re.search(rf"\b{re.escape(name)}\b", answer, re.IGNORECASE)
    ]
    if not found:
        return None
    names = ", ".join(f'"{n}"' for n in found)
    return Violation(
        rule_id="rule_4",
        rule_name="No Competitor Naming",
        severity=Severity.BLOCKED,
        message=(
            f"Names competitor(s) {names}, which violates Brand Constitution "
            "Rule 4. Remove the competitor reference before publishing."
        ),
        matches=found,
    )


def _check_category(answer: str) -> Violation | None:
    matches = [m.group(0).strip() for m in _CATEGORY_RE.finditer(answer)]
    if not matches:
        return None
    examples = ", ".join(f'"{t}"' for t in matches)
    return Violation(
        rule_id="rule_1",
        rule_name="Category Sovereignty",
        severity=Severity.BLOCKED,
        message=(
            f"Miscategorizes Celonis ({examples}). Celonis must be described as "
            "a Process Intelligence company (Brand Constitution Rule 1)."
        ),
        matches=matches,
    )


def _check_erp_replacement(answer: str) -> Violation | None:
    matches = []
    for sentence in _SENTENCE_SPLIT.split(answer):
        if (
            re.search(r"\bcelonis\b", sentence, re.IGNORECASE)
            and _ERP_REPLACE.search(sentence)
            and _ERP_TARGET.search(sentence)
            and not _ERP_NEGATION.search(sentence)
        ):
            matches.append(sentence.strip())
    if not matches:
        return None
    return Violation(
        rule_id="rule_6",
        rule_name="No ERP Replacement Claims",
        severity=Severity.BLOCKED,
        message=(
            "Claims Celonis replaces ERP/CRM systems, which violates Brand "
            "Constitution Rule 6 — Celonis works alongside them. Reword before "
            "publishing."
        ),
        matches=matches,
    )


def _check_superlatives(answer: str) -> Violation | None:
    found: list[str] = []
    for sentence in _SENTENCE_SPLIT.split(answer):
        if _CITATION.search(sentence):
            continue  # superlative backed by a citation is allowed
        for term in SUPERLATIVES:
            if re.search(_word_pattern(term), sentence, re.IGNORECASE):
                found.append(term)
    found = sorted(set(found), key=str.lower)
    if not found:
        return None
    terms = ", ".join(f'"{w}"' for w in found)
    return Violation(
        rule_id="rule_7",
        rule_name="Tone Guardrails",
        severity=Severity.FLAGGED,
        message=(
            f"Uses superlative(s) {terms} without a third-party citation. "
            "Verify before publishing (Brand Constitution Rule 7)."
        ),
        matches=found,
    )


def _check_capitalization(answer: str) -> Violation | None:
    matches = [correct for correct, pattern in _CAP_PATTERNS.items() if pattern.search(answer)]
    if not matches:
        return None
    terms = ", ".join(matches)
    return Violation(
        rule_id="rule_2",
        rule_name="Capitalization Standards",
        severity=Severity.FLAGGED,
        message=(
            f"Incorrect capitalization detected for: {terms}. These terms must "
            "be capitalized exactly (Brand Constitution Rule 2)."
        ),
        matches=matches,
    )


def _check_citations(answer: str) -> Violation | None:
    if _CITATION.search(answer):
        return None
    return Violation(
        rule_id="rule_3",
        rule_name="Source Citations",
        severity=Severity.FLAGGED,
        message=(
            "The answer contains no [Source N] citations, so its claims cannot "
            "be traced to approved brand material. Verify before publishing "
            "(Brand Constitution Rule 3)."
        ),
        matches=[],
    )


_CHECKS = (
    _check_competitors,
    _check_category,
    _check_erp_replacement,
    _check_superlatives,
    _check_capitalization,
    _check_citations,
)


def validate_answer(answer: str) -> ValidationResult:
    """Run every Brand Constitution check and return the aggregate result.

    The overall status is the most severe individual violation found.
    """
    violations = [v for check in _CHECKS if (v := check(answer)) is not None]

    status = Severity.CLEAN
    for violation in violations:
        if _SEVERITY_ORDER[violation.severity] > _SEVERITY_ORDER[status]:
            status = violation.severity

    return ValidationResult(status=status, violations=violations)
