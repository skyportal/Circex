"""Detects a circular that withdraws something, and what it withdraws.

A retraction still names the event and often restates its position, so an
extraction that ignores the withdrawal reads as a fresh detection downstream.
What is withdrawn matters as much: "SVOM trigger sb26121801 is not a GRB" takes
back the trigger and everything reported in response to it, where "GRB 260903A:
Retraction of optical counterpart of GCN 45501" takes back one report of a
counterpart and leaves the burst, and any other counterpart, standing.
"""

from __future__ import annotations

import re
from typing import Final, Literal

from circex.extract.regex.regex_events import GCN_XREF_PATTERN

# What a retraction withdraws: the trigger itself (and so the whole event), a
# reported counterpart (or the circulars reporting it), a redshift, or a
# position.
RetractionScope = Literal["trigger", "counterpart", "redshift", "position"]

# Anchored on the subject line, where a retraction announces itself. Matching the
# body instead picks up the "false alarm rate" boilerplate that every IceCube
# alert carries, and the asides of circulars that only mention someone else's
# withdrawal ("during Fermi trigger 792220053 inspection (also known as GRB
# 260208A, retracted by Fermi team)", GCN 43640).
#
# Phrases saying that what precedes them is not real.
_NOT_REAL_RE: Final = re.compile(
    r"\b(?:is|are)\s+not\s+(?:an?\s+)?(?:GRB|burst|real|astrophysical)"
    r"|\bnot\s+astrophysical"
    r"|\bprobably\s+a\s+noise"
    r"|\bconsistent\s+with\s+noise"
    r"|\bspurious\b"
    r"|\bnot\s+a\s+real\s+(?:event|source|transient)"
    r"|\bno\s+longer\s+believe"
    r"|\bnot\s+of\s+astrophysical\s+origin"
    r"|\bis\s+a\s+false\s+trigger\b"
    r"|\bactually\s+(?:an?\s+)?solar\s+flare\b",
    re.I,
)
# Words announcing a withdrawal. "retracted" is handled apart: it is also an
# adjective for someone else's withdrawal.
_RETRACT_RE: Final = re.compile(r"\bretract(?:ions?|ing|s)?\b|\bwithdrawal\b", re.I)
_RETRACTED_RE: Final = re.compile(r"\bretracted\b", re.I)
# "inside retracted Fermi error-box" (GCN 43640) describes a region by the
# withdrawal of its trigger; the circular itself withdraws nothing. "Candidate
# retracted due to H1 data quality" and "Swift ToO observations (retracted)" do.
_ATTRIBUTIVE_BEFORE_RE: Final = re.compile(
    r"\b(?:the|a|an|its|their|this|that|inside|in|within|of|from|on|near|previously|earlier)"
    r"\s+$",
    re.I,
)

# A subject is read clause by clause: in "GRB 250211A: SVOM trigger sb25021103 is
# not a GRB" the event label before the colon is not what the clause withdraws.
_CLAUSE_SPLIT_RE: Final = re.compile(r"[:;]")

# What the withdrawn phrase is about, tried in this order. A trigger word beats a
# counterpart word: "The EP-WXT trigger 01709131153 is not a real source" and
# "Retraction of GW compact binary merger candidate" withdraw triggers.
_REDSHIFT_WORDS: Final = re.compile(r"\bredshift|\bhost\b", re.I)
_POSITION_WORDS: Final = re.compile(
    r"\bposition|\blocali[sz]ation|\bBALROG\b|\berror[\s-]*(?:box|circle|region)", re.I
)
_TRIGGER_WORDS: Final = re.compile(
    r"\btrigger|\balert|\bnotice\b|\bGW\b|\bgravitational|\bmerger|\bbinary\b|\bneutrino",
    re.I,
)
_COUNTERPART_WORDS: Final = re.compile(
    r"\bcounterpart|\bafterglow|\bOT\b|\boptical|\bnear-?\s?IR\b|\bNIR\b|\binfrared"
    r"|\bX-?ray|\bXRT\b|\bUVOT\b|\bLAT\b|\bradio\b|\bkilonova|\bsupernova"
    r"|\bcandidate|\bsource|\bdetection|\btransient",
    re.I,
)


def _words_scope(phrase: str) -> RetractionScope | None:
    if _REDSHIFT_WORDS.search(phrase):
        return "redshift"
    if _POSITION_WORDS.search(phrase):
        return "position"
    if _TRIGGER_WORDS.search(phrase):
        return "trigger"
    if _COUNTERPART_WORDS.search(phrase):
        return "counterpart"
    return None


def _clause_scopes(subject: str) -> list[RetractionScope]:
    """What each withdrawing clause of the subject withdraws.

    "X is not a GRB" withdraws X, and the trigger when X says nothing more
    ("Swift Trigger 1513439: consistent with noise and not astrophysical").
    "Retraction of X" and "X retraction" withdraw what their clause names, or,
    naming nothing ("Radio Detection of SGR 0501+4516: Retraction"), what the
    subject does; a circular withdrawn only by number is a report taken back
    whole. An attributive "retracted Fermi error-box" withdraws nothing.
    """
    cites = bool(GCN_XREF_PATTERN.search(subject))
    scopes: list[RetractionScope] = []
    for clause in _CLAUSE_SPLIT_RE.split(subject):
        if (match := _NOT_REAL_RE.search(clause)) is not None:
            scopes.append(_words_scope(clause[: match.start()]) or "trigger")
        elif _RETRACT_RE.search(clause) or any(
            _ATTRIBUTIVE_BEFORE_RE.search(clause[: m.start()]) is None
            for m in _RETRACTED_RE.finditer(clause)
        ):
            scope = _words_scope(clause) or _words_scope(subject)
            scopes.append(scope or ("counterpart" if cites else "trigger"))
    return scopes


# A subject withdrawing several things withdraws the broadest of them.
_BREADTH: Final[dict[RetractionScope, int]] = {
    "trigger": 3,
    "counterpart": 2,
    "position": 1,
    "redshift": 0,
}


def retraction_scope(subject: str | None) -> RetractionScope | None:
    """What the subject line withdraws, or None when it withdraws nothing."""
    scopes = _clause_scopes(subject or "")
    if not scopes:
        return None
    return max(scopes, key=_BREADTH.__getitem__)


def is_retraction(subject: str | None) -> bool:
    """Whether the subject line withdraws something reported earlier."""
    return retraction_scope(subject) is not None
