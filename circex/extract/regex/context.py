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

It is deliberately narrow, because a passage it returns loses its position
and photometry:

- A declaration only counts when its subject is the source itself ("this
  source", "the object", "it", "which"), because "the transient is unrelated
  to the neutrino" says the transient is real and merely not the neutrino's.
- "Not associated with" (or "unrelated to") only disowns a source when what
  follows is the event: the GRB, the burst, the neutrino, the NuSTAR transient,
  GRB 261201A, S190425z. "Not associated with any catalogued source" says the
  opposite of unrelated, that the source is new, and "not associated with NGC
  4567" rules out a host, not the event.
- "Chance coincidence" is no declaration when it is what a probability is of:
  "the probability that this source is a chance coincidence is below 1%",
  "which makes a chance alignment very improbable".
- "Too red to be a foreground star" denies the declaration it contains.

A passage runs from the introduction of the source ("a source", "a faint
object", "SDSS J1234+5678") to the end of the declaring sentence. Only an
anaphoric subject ("this source", "it") sends the search back for that
introduction; a subject that names its own referent ("The object 5 arcsec to
the north", "another source") keeps the passage to its sentence, as does an
anaphor with no matching introduction in reach. No passage reaches back past a
sentence that names the afterglow or counterpart, so the transient's own
coordinates and magnitudes are never inside one.
"""

from __future__ import annotations

import re
from typing import Final

_SOURCE_NOUN: Final = r"(?:source|object)"

# Who the declaration is about: "this source", "the faint object", "it",
# "which", or "another source" and "a second object", which name a source in
# the same breath as declaring it.
_SUBJECT: Final = (
    r"(?:\b(?:this|the|that)\s+(?:[\w-]+\s+){0,2}?" + _SOURCE_NOUN + r"\b"
    r"|\b(?:another|a\s+second|a\s+third|the\s+other)\s+(?:[\w-]+\s+){0,2}?" + _SOURCE_NOUN + r"\b"
    r"|\bit\b|\bwhich\b)"
)

# What "not associated with" must be followed by to disown a source: the event.
# A word qualifying the event's noun is anything but a host or a preposition,
# so "the GRB host" and "the host of the burst" stay out.
_QUALIFIER: Final = r"(?!(?:host|galax\w*|of|from|in|at|and|or|near|nearby|its|their)\b)[\w/.+'’-]+"
_EVENT_NOUN: Final = (
    r"(?:GRBs?|gamma-ray\s+bursts?|bursts?|neutrinos?|triggers?|alerts?|events?|mergers?|FRBs?"
    r"|transients?|gravitational[-\s]waves?|GW|X-ray\s+(?:sources?|transients?|afterglow"
    r"|counterpart|emission|flare))"
)
_EVENT_INSTRUMENT: Final = (
    r"(?:NuSTAR|EP|Einstein\s+Probe|EP-WXT|EP-FXT|WXT|FXT|Swift|BAT|XRT|Fermi|GBM|LAT|SVOM"
    r"|ECLAIRs|GRM|MXT|GECAM|Konus(?:-Wind)?|IPN|INTEGRAL|MAXI|IceCube|KM3NeT|LIGO|Virgo"
    r"|KAGRA|LVK|AGILE|HXMT|Insight-HXMT|AstroSat|CALET)"
)
_EVENT_DESIGNATION: Final = (
    r"(?:GRB\s?\d{6}[A-Z]?|EP\s?\d{6}[a-z]?|IceCube-?\d{6}[A-Z]?|S\d{6}[a-z]{1,3}"
    r"|FRB\s?\d{6,8}[A-Z]?|" + _EVENT_INSTRUMENT + r"(?:\s+Transient)?\s+\d{6}[A-Za-z]?)"
)
_EVENT_TARGET: Final = (
    r"(?:(?:the|this|that)\s+(?:" + _QUALIFIER + r"\s+){0,4}?" + _EVENT_NOUN + r"(?![\w-])"
    r"|(?:the|this|that)\s+(?:"
    + _QUALIFIER
    + r"\s+){0,3}?"
    + _EVENT_INSTRUMENT
    + r"(?:[\s/-]+"
    + _QUALIFIER
    + r"){0,3}?\s+(?:sources?|position|localization|localisation"
    r"|error\s+(?:circle|region|box)|region|detection|signal)\b"
    r"|(?:(?:the|this|that)\s+)?(?:" + _QUALIFIER + r"\s+){0,3}?" + _EVENT_DESIGNATION + r"\b)"
    r"(?!['’]s\s+host|\s+host)"
)
# The declaration stands alone ("we interpret this source to be unrelated.")
# or names the event as what the source is not associated with.
_ABOUT_THE_EVENT: Final = r"(?=(?!\s+(?:with|to)\b)|\s+(?:with|to)\s+" + _EVENT_TARGET + r")"

_DECLARATION: Final = (
    r"(?:(?:unrelated"
    r"|not\s+(?:physically\s+|directly\s+|causally\s+)?(?:associated|related|connected)"
    r"|unlikely\s+to\s+be\s+(?:physically\s+)?(?:associated|related|connected))"
    + _ABOUT_THE_EVENT
    + r"|(?P<chance>(?:a\s+)?chance\s+(?:coincidence|alignment|superposition))"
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

# "is not unrelated", "may be unrelated", "whether it is unrelated", "the
# probability that this source is unrelated", "too red to be a foreground star":
# the circular is not settling the question, so the source keeps its data.
_HEDGE_RE: Final = re.compile(
    r"\b(?:not|no|never|nor|cannot|can't|unlikely|may|might|could|possibly|whether|if"
    r"|unless|rule[sd]?\s+out|probabilit\w*|improbab\w*|likelihood|rather\s+than|instead\s+of"
    r"|too\s+[\w-]+(?:\s+[\w-]+)?\s+to\s+be)\b",
    re.IGNORECASE,
)
# A chance coincidence the circular weighs rather than asserts: "which makes a
# chance alignment very improbable", "a chance coincidence probability of 0.3%",
# "a chance alignment is excluded".
_CHANCE_HEDGE_RE: Final = re.compile(
    r"\b(?:probabilit\w*|improbab\w*|unlikel\w*|likelihood|low|small|negligibl\w*|exclud\w*"
    r"|rule[sd]?\s+out|odds|p[_\s-]?cc|false[-\s]alarm)\b",
    re.IGNORECASE,
)
# Where the clause a chance coincidence sits in ends.
_CLAUSE_END_RE: Final = re.compile(r"[;:,(\n!?]|\.(?!\d)")
# What opens a clause; the point of "r = 23.40" opens none.
_CLAUSE_SEPARATOR_RE: Final = re.compile(r"[;,\n]|\.(?!\d)")
_CLAUSE_REACH: Final = 400

# How a circular introduces a source it is about to describe: "a faint source",
# "another object", or a catalogued star by its designation.
_INTRODUCTION_RE: Final = re.compile(
    r"\b(?:an?|another)\s+"
    r"(?:(?:second|third|faint(?:er)?|bright(?:er)?|new|point(?:-like)?|red|blue|nearby"
    r"|further|additional|uncatalog(?:u)?ed|stellar|extended|optical|X-ray|radio"
    r"|NIR|infrared|variable|transient)[\s-]+){0,2}"
    r"(?:source|object|candidate)\b"
    r"|\b(?:SDSS|2MASS|WISEA?|PSO|DES)\s?J\d{4,}(?:\.\d+)?[+\-−]\d{4,}(?:\.\d+)?"
    r"|\bUSNO-?(?:A2\.0|B1\.0)\s+\d{4}-\d{5,}"
    r"|\bUCAC4\s+\d{3}-\d{6}"
    r"|\bGaia\s+(?:E?DR\d)\s+\d{10,}"
    r"|\bTYC\s+\d+-\d+-\d+",
    re.IGNORECASE,
)

# A sentence that says the afterglow or counterpart is there. The search for an
# introduction never crosses one: the source introduced before it is the
# transient's, however the declaration's subject reads. "The X-ray afterglow
# position" and "no optical counterpart" claim nothing.
_COUNTERPART_RE: Final = re.compile(
    r"\b(?:afterglow|counterpart)s?\b"
    r"(?!\s+(?:position|localization|localisation|error|region|circle|search))",
    re.IGNORECASE,
)
_NEGATION_RE: Final = re.compile(
    r"\b(?:no|not|any|without|lack|absence|nor|neither)\b", re.IGNORECASE
)

# What sits between "which" and the source it may refer back to, when it refers
# to something else: "0.5 arcsec from an SDSS galaxy, which ...".
_OTHER_ANTECEDENT_RE: Final = re.compile(
    r"\b(?:an?|the)\s+(?:[\w/-]+\s+){0,3}?(?:galax(?:y|ies)|stars?|position|localization"
    r"|localisation|error\s+(?:circle|region|box)|region|host)\b",
    re.IGNORECASE,
)

# A subject that locates what it is about ("The object 5 arcsec to the north",
# "The source at RA = ...") names its own referent and needs no introduction.
_LOCATOR_RE: Final = re.compile(
    r"\s*,?\s*(?:\(|[~≈]?\d|(?:at|located|lying|situated|seen|detected|visible|near|nearby"
    r"|next|close|offset|north\w*|south\w*|east\w*|west\w*|NE|NW|SE|SW|to\s+the|in\s+the"
    r"|on\s+the|with)\b)",
    re.IGNORECASE,
)
_DETERMINERS: Final = frozenset({"this", "that", "the"})
# The first word of "another source", "a second object", "a third source".
_SELF_NAMING_SUBJECTS: Final = ("another", "a")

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


def _introductions(text: str, lo: int, hi: int) -> list[re.Match[str]]:
    return list(_INTRODUCTION_RE.finditer(text, lo, hi))


def _clause_start(text: str, pos: int) -> int:
    """Offset of the separator opening the clause that holds `pos`, or -1."""
    start = -1
    for separator in _CLAUSE_SEPARATOR_RE.finditer(text, max(0, pos - _CLAUSE_REACH), pos):
        start = separator.start()
    return start


def _claims_counterpart(text: str, lo: int, hi: int) -> bool:
    """Whether [lo, hi) says the afterglow or counterpart is there."""
    for claim in _COUNTERPART_RE.finditer(text, lo, hi):
        if not _NEGATION_RE.search(text, _clause_start(text, claim.start()) + 1, claim.start()):
            return True
    return False


def _is_hedged(text: str, match: re.Match[str]) -> bool:
    if _HEDGE_RE.search(match.group("gap")):
        return True
    # The clause leading into the subject: "we cannot exclude that it is ...".
    clause_start = _clause_start(text, match.start())
    if _HEDGE_RE.search(text, clause_start + 1, match.start()):
        return True
    if match.group("chance") is None:
        return False
    # A chance coincidence weighed after the fact: "... very improbable".
    tail_end = _CLAUSE_END_RE.search(text, match.end("decl"))
    tail = text[match.end("decl") : tail_end.start() if tail_end is not None else len(text)]
    return bool(_CHANCE_HEDGE_RE.search(tail))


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
    sentence declaring it unrelated to the event, not associated with it, a
    chance coincidence, a foreground star or a known variable. With no
    introduction to go back to, the declaring sentence alone stands in.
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


def _start_at(body: str, at: int) -> int:
    """Where a passage about the source introduced (or named) at `at` starts.

    The start of its sentence, unless the sentence first gives the counterpart
    or introduces another source: then the introduction itself, so the passage
    holds none of their data.
    """
    sentence_start = _sentence_start(body, at)
    if _claims_counterpart(body, sentence_start, at) or _introductions(body, sentence_start, at):
        return at
    return sentence_start


def _descriptors(subject: str) -> list[str]:
    """The words qualifying the subject's noun: "bright" in "The bright object"."""
    words = [w for w in subject.lower().split() if w not in _DETERMINERS]
    return words[:-1]


# "the other object" refers back to the one introduced as "another", "a second"
# or "an additional" object.
_OTHER_INTRODUCTION_RE: Final = re.compile(r"another|second|third|further|additional")


def _matches(intro: re.Match[str], descriptors: list[str]) -> bool:
    """Whether `intro` introduced the source a subject with these descriptors means."""
    text = intro.group(0).lower()
    return all(
        _OTHER_INTRODUCTION_RE.search(text) if word == "other" else word in text
        for word in descriptors
    )


def _passage(body: str, match: re.Match[str]) -> tuple[int, int]:
    """The range about the source a declaration disowns."""
    subject = match.group("subject")
    words = subject.lower().split()
    sentence_start = _sentence_start(body, match.start())
    end = _sentence_end(body, match.end("decl"))
    own_sentence = (_start_at(body, match.start()), end)

    # "another source", "a second object", or a definite subject that locates
    # what it means ("The object 5 arcsec to the north") names its referent.
    if words[0] in _SELF_NAMING_SUBJECTS:
        return own_sentence
    if words[0] == "the" and _LOCATOR_RE.match(match.group("gap")):
        return own_sentence

    if words == ["which"]:
        return _which_passage(body, match, sentence_start, end)

    # An anaphor ("this source", "it", "the bright object") refers back to the
    # nearest introduction it fits, in its own sentence or within reach before
    # it, but never across a sentence that gives the counterpart.
    descriptors = _descriptors(subject) if words != ["it"] else []
    lo = _walk_back_limit(body, sentence_start)
    for intro in reversed(_introductions(body, lo, match.start())):
        if _claims_counterpart(body, intro.start(), match.start()):
            break
        if _matches(intro, descriptors):
            return _start_at(body, intro.start()), end
    return own_sentence


def _which_passage(
    body: str, match: re.Match[str], sentence_start: int, end: int
) -> tuple[int, int]:
    """The range a declaration with "which" for its subject disowns.

    "which" points back into its own sentence: to the source introduced there,
    unless something else (a galaxy, a star, a position) or the counterpart
    comes between; otherwise to the clause just before it.
    """
    intros = _introductions(body, sentence_start, match.start())
    if intros:
        intro = intros[-1]
        between = (intro.end(), match.start())
        if not _OTHER_ANTECEDENT_RE.search(body, *between) and not _claims_counterpart(
            body, *between
        ):
            return _start_at(body, intro.start()), end
    # The clause holding the antecedent ends at the comma before "which".
    head = match.start()
    while head > sentence_start and body[head - 1] in " ,\t\r\n":
        head -= 1
    clause = max(sentence_start, _clause_start(body, head) + 1)
    if _claims_counterpart(body, clause, match.start()):
        return match.start(), end
    return clause, end


def in_spans(pos: int, spans: list[tuple[int, int]]) -> bool:
    """Whether offset `pos` lies inside any of `spans`."""
    return any(start <= pos < end for start, end in spans)
