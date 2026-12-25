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

A passage loses its position and photometry, and a counterpart wrongly
disowned leaves its circular with nothing to post. Every attempt to recognise
a declaration by its words and then list the wordings that deny it ("too blue
for a foreground star", "inconsistent with a foreground star", "not
associated in NED with any known galaxy") has missed the next one, so a
declaration counts only in one of a few explicit forms, a copula or an
interpretation verb tying the source straight to the verdict:

    this source is (most likely) unrelated to the GRB
    it is not associated with GRB 261201A
    the object 5 arcsec to the north is a foreground star
    ..., which is a known variable star
    we interpret this source to be unrelated.
    we consider this source not associated with the NuSTAR transient

- The subject is the source ("this source", "the faint object", "it",
  "which", "another source") and opens its clause, so "the probability that
  this source is ...", "we exclude that this source is ..." and "the colours
  of this source are ..." declare nothing.
- The verdict follows the copula or the interpretation verb at once, so "is
  too blue for a foreground star", "is not unrelated" and "may be unrelated"
  declare nothing either.
- "Unrelated", "not related" and "not associated" must go straight on to the
  event (the GRB, the burst, the neutrino, the NuSTAR transient, GRB 261201A,
  S190425z) as what the source is not associated with. "Not associated with
  any catalogued source" says the source is new, "unrelated to the nearby
  galaxy NGC 1234" rules out a host, and "not associated (within 3 arcsec)
  with ..." no longer says which. Only after an interpretation verb may the
  verdict end its sentence without naming the event.
- A chance coincidence is no verdict: circulars weigh one ("the probability
  that this source is a chance coincidence is below 1%") far more often than
  they assert it.

A passage starts at the source it is about and runs to the end of the
declaring sentence. A subject that names its own referent ("another source",
"the object 5 arcsec to the north") starts it. "It", "this source" and
"which" refer back to the nearest noun phrase before them, and the passage
starts there only if that phrase introduces a single source, object, star or
catalogued star that fits the subject, and no mention of the afterglow,
counterpart or transient lies between; a galaxy, a host, or a phrase the
subject does not fit stops the search with no passage at all. So the
transient's own coordinates and magnitudes, given before a star the circular
then disowns, are never inside one.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Final

_SOURCE_NOUN: Final = r"(?:source|object)"
_ADJECTIVE: Final = r"(?:[\w-]+\s+)"

# The subject of a declaration: "this source", "the faint object", or "another
# source" and "a second object", which name a source in the same breath as
# declaring it. "It" and "which" are added per form below.
_NOUN_SUBJECT: Final = (
    r"\b(?:(?:this|that|the)\s+"
    + _ADJECTIVE
    + r"{0,2}?"
    + _SOURCE_NOUN
    + r"|(?:another|a\s+second|a\s+third)\s+"
    + _ADJECTIVE
    + r"{0,2}?"
    + _SOURCE_NOUN
    + r")\b"
)

# What may stand between a noun subject and its verb: where the source lies
# ("The object 5 arcsec to the north is"), its magnitude in brackets ("The
# object (r = 18.20) is"), or an aside set off by commas ("Another source, 8
# arcsec away at r = 18.90, is"). A decimal point ends none of them; a
# paragraph break ends all of them.
_PHRASE_CHAR: Final = r"(?:[^,;.!?()\n]|\.(?=\d)|\n(?![ \t]*\n))"
_LOCATOR_WORD: Final = (
    r"(?:[~≈]?\d|(?:at|located|lying|situated|seen|detected|visible|near|nearby|next|close"
    r"|offset|north\w*|south\w*|east\w*|west\w*|NE|NW|SE|SW|to\s+the|in\s+the|on\s+the|with)\b)"
)
_MODIFIER: Final = (
    r"(?:\s*\([^()]{0,80}\)"
    r"|\s*," + _PHRASE_CHAR + r"{1,80}?,"
    r"|\s+" + _LOCATOR_WORD + _PHRASE_CHAR + r"{0,60}?)"
)

# What "unrelated to" or "not associated with" must name to disown a source:
# the event. A word qualifying the event's noun is anything but a host, a
# preposition, or a word that makes it another event ("the earlier GRB
# 261101A"), so "the GRB host" and "the host of the burst" stay out.
_QUALIFIER: Final = (
    r"(?!(?:host|galax\w*|of|from|in|at|and|or|near|nearby|its|their|earlier|previous|prior"
    r"|past|older|other|another)\b)[\w/.+'’-]+"
)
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

# The verdicts. The ones about the event name it at once: whatever else follows
# "not associated" ("in NED with any known galaxy", ", given its offset, with
# the host galaxy") leaves the sentence saying something else.
_EVENT_VERDICT: Final = (
    r"(?:unrelated"
    r"|not\s+(?:physically\s+|directly\s+|causally\s+)?(?:associated|related|connected)"
    r"|unlikely\s+to\s+be\s+(?:physically\s+)?(?:associated|related|connected))"
)
_STAR_VERDICT: Final = (
    r"(?:an?\s+(?:Galactic\s+)?foreground\s+star"
    r"|an?\s+known\s+variable(?:\s+(?:star|source|object))?)(?![\w-])(?!\s+or\b)"
)
_VERDICT: Final = (
    r"(?:" + _EVENT_VERDICT + r"\s+(?:with|to)\s+" + _EVENT_TARGET + r"|" + _STAR_VERDICT + r")"
)
# After an interpretation verb the verdict may also end its sentence: "we
# interpret this source to be unrelated."
_INTERPRETED_VERDICT: Final = (
    r"(?:" + _VERDICT + r"|" + _EVENT_VERDICT + r"(?=\s*(?:[.!?;](?!\d)|\Z)))"
)
_ADVERB: Final = (
    r"(?:(?:(?:most|very|highly)\s+)?(?:likely|probably)|therefore|thus|hence|clearly"
    r"|certainly|almost\s+certainly|evidently|then|also)\s+"
)

# "<subject> is (likely) <verdict>".
_COPULA_RE: Final = re.compile(
    r"(?P<subject>" + _NOUN_SUBJECT + r"|\bit\b|\bwhich\b)"
    r"(?P<modifier>" + _MODIFIER + r"{0,3}?)"
    r"\s+(?:is|was|appears\s+to\s+be|seems\s+to\s+be)\s+"
    r"(?:" + _ADVERB + r"){0,2}"
    r"(?P<verdict>" + _VERDICT + r")",
    re.IGNORECASE,
)
# "we interpret <subject> to be <verdict>", "we consider <subject> <verdict>",
# "we conclude that <subject> is <verdict>".
_INTERPRETATION_RE: Final = re.compile(
    r"(?P<lead>\bwe)\s+(?:(?:therefore|thus|hence|also|then|now|finally|consequently)\s+)?"
    r"(?:interpret|consider|believe|conclude|regard|identify)(?:s|ed)?\s+(?:that\s+)?"
    r"(?P<subject>" + _NOUN_SUBJECT + r"|\bit\b)"
    r"(?P<modifier>" + _MODIFIER + r"{0,3}?)"
    r"\s+(?:(?:to\s+be|as\s+being|as|is)\s+)?"
    r"(?:" + _ADVERB + r"){0,2}"
    r"(?P<verdict>" + _INTERPRETED_VERDICT + r")",
    re.IGNORECASE,
)

# Where a clause opens, and the words that may come before its subject. The
# point of "r = 23.40" opens none.
_CLAUSE_BOUNDARY_RE: Final = re.compile(r"[,;:(\[]|[.!?](?=\s)|\n[ \t\r\f\v]*\n")
_CONNECTIVES_RE: Final = re.compile(
    r"(?:\s*\b(?:and|but|so|thus|hence|therefore|however|while|whereas|since|because"
    r"|consequently|moreover|furthermore|also|then|finally)\b,?)*\s*",
    re.IGNORECASE,
)
_CLAUSE_REACH: Final = 300

# A noun phrase a subject may refer back to. Only a single source, object,
# candidate or star, or a catalogued star, can be the source declared; a galaxy,
# a host or more than one thing in between means "it" may be any of them.
_PREMODIFIER: Final = (
    r"(?!(?:the|an?|this|that|these|those|its|their|our|of|from|in|at|on|to|with|and|or|but"
    r"|is|are|was|were|be|been|by|for|as|near|which|we|it)\b)[\w-]+,?"
)
_DESIGNATION: Final = (
    r"\b(?:SDSS|2MASS|WISEA?|PSO|DES)\s?J\d{4,}(?:\.\d+)?[+\-−]\d{4,}(?:\.\d+)?"
    r"|\bUSNO-?(?:A2\.0|B1\.0)\s+\d{4}-\d{5,}"
    r"|\bUCAC4\s+\d{3}-\d{6}"
    r"|\bGaia\s+(?:E?DR\d)\s+\d{10,}"
    r"|\bTYC\s+\d+-\d+-\d+"
)
_NOUN_PHRASE_RE: Final = re.compile(
    r"\b(?:an?|another)\s+(?P<premodifiers>(?:" + _PREMODIFIER + r"\s+){0,3}?)"
    r"(?P<head>sources?|objects?|candidates?|stars?|galax(?:y|ies)|AGNs?|quasars?|QSOs?|hosts?)"
    r"(?![\w-])"
    r"|\bthe\s+(?:" + _PREMODIFIER + r"\s+){0,3}?"
    r"(?P<definite>stars?|galax(?:y|ies)|AGNs?|quasars?|QSOs?|hosts?)(?![\w-])"
    r"|(?P<designation>" + _DESIGNATION + r")",
    re.IGNORECASE,
)
_ANTECEDENT_HEADS: Final = frozenset({"source", "object", "candidate", "star"})

# A sentence that says the afterglow, counterpart or transient is there. No
# passage reaches back across one: the source introduced before it is the
# transient's, however the declaration's subject reads. "The X-ray afterglow
# position" and "no optical counterpart" claim nothing, and neither does "the
# NuSTAR transient", which is the event.
_COUNTERPART_RE: Final = re.compile(
    r"\b(?:afterglow|counterpart|transient)s?\b"
    r"(?!\s+(?:position|localization|localisation|error|region|circle|search))",
    re.IGNORECASE,
)
_EVENT_QUALIFIED_RE: Final = re.compile(
    r"(?:\b(?:X-ray|gamma-ray|hard|soft|high-energy|" + _EVENT_INSTRUMENT + r")[\s/-]+){1,3}\Z",
    re.IGNORECASE,
)
_NEGATION_RE: Final = re.compile(
    r"\b(?:no|not|any|without|lack|absence|nor|neither)\b", re.IGNORECASE
)
# What opens a clause for the negation test; the point of "r = 23.40" opens none.
_CLAUSE_SEPARATOR_RE: Final = re.compile(r"[;,\n]|\.(?!\d)")

# A subject that locates what it is about ("The object 5 arcsec to the north",
# "The source at RA = ...") names its own referent and needs no antecedent.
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

# How far back an antecedent may sit from the sentence that disowns its source.
# 46400 puts the coordinates in a block of their own between the two, so the
# walk may cross that block and the paragraph before it, but no further:
# beyond that the nearest noun phrase is as likely to be the transient's.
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
    """Earliest offset the antecedent of a source may sit at."""
    limit = max(0, pos - _WALK_BACK_CHARS)
    breaks = list(_PARAGRAPH_BREAK_RE.finditer(text, limit, pos))
    if len(breaks) > _WALK_BACK_PARAGRAPHS:
        limit = breaks[-(_WALK_BACK_PARAGRAPHS + 1)].end()
    return limit


def _opens_clause(text: str, at: int) -> bool:
    """Whether only connectives ("and", "thus", "while") open the clause before `at`."""
    lo = max(0, at - _CLAUSE_REACH)
    start = lo if lo == 0 else -1
    for boundary in _CLAUSE_BOUNDARY_RE.finditer(text, lo, at):
        start = boundary.end()
    return start >= 0 and _CONNECTIVES_RE.fullmatch(text, start, at) is not None


def _clause_start(text: str, pos: int) -> int:
    """Offset of the separator opening the clause that holds `pos`, or -1."""
    start = -1
    for separator in _CLAUSE_SEPARATOR_RE.finditer(text, max(0, pos - _CLAUSE_REACH), pos):
        start = separator.start()
    return start


def _claims_counterpart(text: str, lo: int, hi: int) -> bool:
    """Whether [lo, hi) says the afterglow, counterpart or optical transient is there."""
    for claim in _COUNTERPART_RE.finditer(text, lo, hi):
        if claim.group(0).lower().startswith("transient") and _EVENT_QUALIFIED_RE.search(
            text[max(0, claim.start() - 60) : claim.start()]
        ):
            continue
        if not _NEGATION_RE.search(text, _clause_start(text, claim.start()) + 1, claim.start()):
            return True
    return False


def _merge(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _declarations(body: str) -> Iterator[re.Match[str]]:
    """Every declaration in an explicit form whose subject opens its clause."""
    for pattern, lead in ((_COPULA_RE, "subject"), (_INTERPRETATION_RE, "lead")):
        pos = 0
        while (match := pattern.search(body, pos)) is not None:
            subject = match.group("subject").lower()
            # "it" and "which" take no aside: "it, as noted, is ..." is not
            # the form, and only a noun can be located or measured.
            bare = subject in ("it", "which") and match.group("modifier")
            # "which" opens a relative clause wherever it stands.
            opens = subject == "which" or _opens_clause(body, match.start(lead))
            if opens and not bare:
                yield match
                pos = match.end()
            else:
                # The search resumes inside the rejected match, so a declaration
                # starting there is still found.
                pos = match.start() + 1


def unrelated_spans(body: str) -> list[tuple[int, int]]:
    """Character ranges describing a source the circular declares unrelated.

    Each runs from the source the declaration is about to the end of the
    sentence declaring it unrelated to the event, not associated with it, a
    foreground star or a known variable. A declaration whose subject refers
    back to something that cannot be that source yields none.
    """
    ranges: list[tuple[int, int]] = []
    for match in _declarations(body):
        passage = _passage(body, match)
        if passage is None or _TNS_NAME_RE.search(body, *passage):
            continue
        ranges.append(passage)
    return _merge(ranges)


def _descriptors(subject: str) -> list[str]:
    """The words qualifying the subject's noun: "bright" in "The bright object"."""
    words = [w for w in subject.lower().split() if w not in _DETERMINERS]
    return words[:-1]


# "the other object" refers back to the one introduced as "another", "a second"
# or "an additional" object.
_OTHER_INTRODUCTION_RE: Final = re.compile(r"another|second|third|further|additional")


def _fits(phrase: re.Match[str], descriptors: list[str]) -> bool:
    """Whether `phrase` can be the source a subject with these descriptors means."""
    head = (phrase.group("head") or phrase.group("definite") or "").lower()
    if phrase.group("designation") is None and head not in _ANTECEDENT_HEADS:
        return False
    text = phrase.group(0).lower()
    return all(
        _OTHER_INTRODUCTION_RE.search(text) if word == "other" else word in text
        for word in descriptors
    )


def _passage(body: str, match: re.Match[str]) -> tuple[int, int] | None:
    """The range about the source a declaration disowns, or None if unsure which."""
    subject = match.group("subject")
    words = subject.lower().split()
    subject_start = match.start("subject")
    end = _sentence_end(body, match.end("verdict"))

    # "another source", "a second object", or a definite subject that locates
    # what it means ("The object 5 arcsec to the north") names its referent,
    # and whatever its sentence said before it is about something else.
    if words[0] in _SELF_NAMING_SUBJECTS:
        return subject_start, end
    if words[0] == "the" and _LOCATOR_RE.match(match.group("modifier")):
        return subject_start, end

    # "which" refers back into its own sentence; "this source", "the bright
    # object" and "it" may reach back across a few sentences.
    sentence_start = _sentence_start(body, subject_start)
    if words == ["which"]:
        lo, descriptors = sentence_start, []
    else:
        lo = _walk_back_limit(body, sentence_start)
        descriptors = _descriptors(subject) if words != ["it"] else []
    phrases = list(_NOUN_PHRASE_RE.finditer(body, lo, subject_start))
    if not phrases:
        # Nothing to refer back to: the declaration itself is the passage.
        return subject_start, end
    nearest = phrases[-1]
    if not _fits(nearest, descriptors) or _claims_counterpart(body, nearest.start(), subject_start):
        return None
    return nearest.start(), end


def in_spans(pos: int, spans: list[tuple[int, int]]) -> bool:
    """Whether offset `pos` lies inside any of `spans`."""
    return any(start <= pos < end for start, end in spans)
