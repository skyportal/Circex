"""Passages a circular spends on a source it says is not the transient.

A circular reporting a non-detection often mentions the one thing it did see:

    We note the presence of a source approximately 1' from the NuSTAR
    localisation ... at:

    R.A (J2000) : 05:43:38.77
    Dec. (J2000) : -40:56:28.17

    For this source, we measure a magnitude of r = 24.18 +/- 0.10 (AB). Given
    its significant distance from the NuSTAR localisation, we interpret this
    source to be unrelated.

(GCN 46400.) Read without that last sentence, the passage is a position and a
detection for the transient, and on Fritz it became exactly that while the
circular's actual result, r > 25.0, was lost. `unrelated_spans` returns the
character ranges of such passages so the extractors can step around them.

It is deliberately narrow. A declaration only counts when its subject is the
source itself ("this source", "the object", "it", "which"), because "the
transient is unrelated to the neutrino" says the transient is real and merely
not the neutrino's, and "not associated with any catalogued source" says the
opposite of unrelated: it is new.
"""

from __future__ import annotations

import re
from typing import Final

_SOURCE_NOUN: Final = r"(?:source|object)"

# Who the declaration is about. "the other source" and "a second object" name a
# source in the same breath as declaring it, so they also introduce it.
_SUBJECT: Final = (
    r"(?:\b(?:this|the|that)\s+(?:[\w-]+\s+){0,2}?" + _SOURCE_NOUN + r"\b"
    r"|\b(?:another|a\s+second|a\s+third|the\s+other)\s+(?:[\w-]+\s+){0,2}?" + _SOURCE_NOUN + r"\b"
    r"|\bit\b|\bwhich\b)"
)

# "not associated with any catalogued source" and "unrelated to the host galaxy"
# are said of the counterpart itself; they rule out an identification with
# something else, not the source's connection to the event.
_NOT_THE_EVENT: Final = (
    r"(?!\s+(?:with|to)\s+(?:any\b|an?\s+(?:known|catalog|previous|galax|host|star)"
    r"|known|catalog|previous|galax|host|star|its\s+host"
    r"|the\s+(?:[\w-]+\s+)?(?:galaxy|host|star)))"
)

_DECLARATION: Final = (
    r"(?:(?:unrelated"
    r"|not\s+(?:physically\s+|directly\s+|causally\s+)?(?:associated|related|connected)"
    r"|unlikely\s+to\s+be\s+(?:physically\s+)?(?:associated|related|connected))"
    + _NOT_THE_EVENT
    + r"|(?:a\s+)?chance\s+(?:coincidence|alignment|superposition)"
    r"|an?\s+(?:Galactic\s+)?foreground\s+star"
    r"|an?\s+known\s+variable(?:\s+star)?)"
)

# The words between subject and declaration stay inside one clause; a decimal
# point is not the end of one.
_DECLARATION_RE: Final = re.compile(
    r"(?P<subject>"
    + _SUBJECT
    + r")(?P<gap>(?:[^.;!?\n]|\.(?=\d)){0,60}?)\b(?P<decl>"
    + _DECLARATION
    + r")",
    re.IGNORECASE,
)

# "is not unrelated", "may be unrelated", "whether it is unrelated": the circular
# is not settling the question, so the source keeps its data.
_HEDGE_RE: Final = re.compile(
    r"\b(?:not|no|never|nor|cannot|can't|unlikely|may|might|could|possibly|whether|if"
    r"|unless|rule[sd]?\s+out)\b",
    re.IGNORECASE,
)

# How a circular introduces a source it is about to describe.
_INTRODUCTION_RE: Final = re.compile(
    r"\b(?:an?|another)\s+"
    r"(?:(?:second|third|faint(?:er)?|bright(?:er)?|new|point(?:-like)?|red|blue|nearby"
    r"|further|additional|uncatalog(?:u)?ed|stellar|extended|optical|X-ray|radio"
    r"|NIR|infrared|variable|transient)[\s-]+){0,2}"
    r"(?:source|object|candidate)\b",
    re.IGNORECASE,
)

# A source with a TNS designation has a home of its own: SkyPortal keys it on
# that name, so its position and photometry go to it rather than to the event,
# and the circular saying it is unrelated to the event takes nothing from it.
_TNS_NAME_RE: Final = re.compile(r"\b(?:AT|SN)\s?\d{4}[a-z]{1,4}\b")

# A paragraph break is a line holding nothing but whitespace.
_PARAGRAPH_BREAK_RE: Final = re.compile(r"\n[ \t\r\f\v]*\n")
_SENTENCE_END_RE: Final = re.compile(r"[.!?][\"')\]]*(?=\s|$)")

# How far back an introduction may sit from the sentence that disowns its
# source. 46400 puts the coordinates in a block of their own between the two,
# so the walk may cross that block and the paragraph before it, but no further:
# beyond that the nearest introduction is as likely to be the transient's.
_WALK_BACK_CHARS: Final = 600
_WALK_BACK_PARAGRAPHS: Final = 2


def _paragraph_bounds(text: str, pos: int) -> tuple[int, int]:
    start = 0
    for brk in _PARAGRAPH_BREAK_RE.finditer(text, 0, pos):
        start = brk.end()
    nxt = _PARAGRAPH_BREAK_RE.search(text, pos)
    return start, nxt.start() if nxt is not None else len(text)


def _sentence_start(text: str, pos: int) -> int:
    para_start, _ = _paragraph_bounds(text, pos)
    start = para_start
    for end in _SENTENCE_END_RE.finditer(text, para_start, pos):
        start = end.end()
    while start < pos and text[start].isspace():
        start += 1
    return start


def _sentence_end(text: str, pos: int) -> int:
    _, para_end = _paragraph_bounds(text, pos)
    end = _SENTENCE_END_RE.search(text, pos, para_end)
    return end.end() if end is not None else para_end


def _walk_back_limit(text: str, pos: int) -> int:
    """Earliest offset the introduction of a source may sit at."""
    limit = max(0, pos - _WALK_BACK_CHARS)
    breaks = list(_PARAGRAPH_BREAK_RE.finditer(text, limit, pos))
    if len(breaks) > _WALK_BACK_PARAGRAPHS:
        limit = breaks[-(_WALK_BACK_PARAGRAPHS + 1)].end()
    return limit


def _last_introduction(text: str, lo: int, hi: int) -> re.Match[str] | None:
    found = None
    for match in _INTRODUCTION_RE.finditer(text, lo, hi):
        found = match
    return found


def _is_hedged(text: str, match: re.Match[str]) -> bool:
    if _HEDGE_RE.search(match.group("gap")):
        return True
    # The clause leading into the subject: "we cannot exclude that it is ...".
    clause_start = max(
        text.rfind(".", 0, match.start()),
        text.rfind(";", 0, match.start()),
        text.rfind(",", 0, match.start()),
        text.rfind("\n", 0, match.start()),
    )
    return bool(_HEDGE_RE.search(text, clause_start + 1, match.start()))


def _merge(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def unrelated_spans(body: str) -> list[tuple[int, int]]:
    """Character ranges describing a source the circular declares unrelated.

    Each runs from the sentence introducing that source to the end of the
    sentence declaring it unrelated, not associated, a chance coincidence, a
    foreground star or a known variable. With no introduction in reach, the
    declaration's own paragraph stands in for the passage about the source.
    """
    ranges: list[tuple[int, int]] = []
    for match in _DECLARATION_RE.finditer(body):
        if _is_hedged(body, match):
            continue
        passage = _passage(body, match)
        if _TNS_NAME_RE.search(body, *passage):
            continue
        ranges.append(passage)
    return _merge(ranges)


def _passage(body: str, match: re.Match[str]) -> tuple[int, int]:
    """The range about the source a declaration disowns."""
    sentence_start = _sentence_start(body, match.start())
    end = _sentence_end(body, match.end("decl"))

    # A source introduced in the declaring sentence itself, or named by the
    # subject ("another source ... is unrelated"), needs no search; nor does
    # "which", which points back into its own sentence.
    introduced_here = _last_introduction(body, sentence_start, match.end("subject"))
    if introduced_here is not None or match.group("subject").lower() == "which":
        return sentence_start, end

    intro = _last_introduction(body, _walk_back_limit(body, sentence_start), sentence_start)
    if intro is not None:
        return _sentence_start(body, intro.start()), end
    return _paragraph_bounds(body, match.start())


def in_spans(pos: int, spans: list[tuple[int, int]]) -> bool:
    """Whether offset `pos` lies inside any of `spans`."""
    return any(start <= pos < end for start, end in spans)
