"""Values a circular writes that are not its own measurement of the transient.

A follow-up circular puts its result beside others it did not measure:

    The representative 5-sigma point-source limiting magnitude ... is 20.13
    mag in the clear band. ... NOT reported 5-sigma limits of r > 23.9 and
    z > 21.5 mag (Zhu et al., GCN 45882), and SVOM/VT reported 3-sigma limits
    of VT_B > 23.4 and VT_R > 23.1 mag (Ma et al., GCN 45884).

(GCN 46087.) Read as rows, the NOT and VT limits became Xinglong's own, at
Xinglong's epoch, beside the circulars that had already posted them. GCN
42751 measures its candidate at r = 20.52 and then the archival source
beneath it "in the deeper Legacy Source images, with an AB magnitude of
r = 24.18", and the archival value was posted as the transient. GCN 41061
says what a radio flux density "would be ~4 mJy" at the time of its
observations: a prediction.

`foreign_value_spans` returns the character ranges of such values, each with
what it is (quoted, archival or predicted), so the magnitude parsers can step
around them and the text guards can drop a row whichever extractor read it.
A range covers the values themselves, not their sentence, since one sentence
often holds both kinds: "It has brightened from an archival magnitude of
r = 19.8+/-0.1 (Pan-STARRS) to r = 16.9+/-0.1" (GCN 39218).

A value is quoted when

- it sits inside a bracket citing another circular: "(Sanchez-Sierras et al.,
  GCN 46408 of r = 21.00 +/- 0.04 mag)" (GCN 46410);
- a bracket citing another circular follows it with nothing in between but
  units, the sigma or when it was taken: "R = 22.2 mag (Pankov et al.,
  GCN46018)" (GCN 46023), "g = 17.785 mag (AB) at 0.951 hours after the
  EP-WXT trigger (Mu et al., GCN 46547)" (GCN 46548);
- it is what someone "reported": "NOT reported 5-sigma limits of r > 23.9",
  "the r-band magnitude reported by Pan-STARRS (GCN 39244) is r = 20.45"
  (GCN 39249), or "our earlier determination r > 23.2" (GCN 39868).

A bracket naming no circular ("(Dey et al., 2019)") cites a method or a
catalogue, not the source of a value.

A value is archival when it is an archival, catalogued, tabulated or host
magnitude, a galaxy's ("a faint galaxy with g = 24.91, ..."), or what a survey
shows: "seen in the deeper Legacy Source images, with an AB magnitude of",
"listed in Legacy Survey DR11 ... with g = 25.37", "z > 23.7 AB in the Legacy
Survey". A survey only calibrating or subtracting ("calibrated against the
Pan-STARRS catalog", "image subtraction with the Legacy Survey template")
claims nothing, and neither does one the transient is absent from ("not
present in archival imaging, with an AB magnitude of i ~ 21.1"), unless what
follows is a depth the survey reaches: "No corresponding object is visible in
the Legacy Survey down to an AB magnitude of i > 24.2" (GCN 42142) is the
survey's limit, not the circular's.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Final, Literal

ForeignKind = Literal["quoted", "archival", "predicted"]
ForeignSpan = tuple[int, int, ForeignKind]

# ---- a written value, and a run of them ----

_NUM: Final = r"\d+(?:\.\d+)?"
# A number ends where no digit, nor a decimal point leading one, follows, so a
# value closing its sentence ("r > 21.5.") still ends there; "RA=17:40:53.8"
# is a sexagesimal coordinate, not a value of 17.
_END: Final = r"(?!\d)(?!\.\d)(?!:\d)"
_ERR: Final = r"(?:\s*(?:±|\+/\s*[-−–�]|\+[-−]|\+-)\s*\d+(?:\.\d+)?)"
_CMP: Final = r"(?:>=|<=|[=~≈><≥≤:])"
_UNIT: Final = r"(?:\s*(?:mags?|mJy|uJy|μJy|µJy|micro-?Jy)\b(?:\s*/\s*beam)?)"
_SYSTEM: Final = r"(?:\s*\(\s*(?:AB|Vega)\b[^()]{0,30}\)|\s*\b(?:AB|Vega)\b(?:\s+mags?\b)?)"
# "r = 24.18", "VT_B > 23.4", "photo-z = 0.72", "z~19.3": a name and a value.
_NAMED: Final = (
    r"(?:(?<![\w'’-])[A-Za-z][\w'’-]{0,7}\s*(?:[-\s]?band\s*)?"
    + _CMP
    + r"\s*(?:~\s*)?\d{1,2}(?:\.\d+)?"
    + _END
    + r")"
)
# "22.02", "about 20.6": a decimal standing for a magnitude on its own, not an
# offset ("0.31\" from the afterglow position"), an angle or a percentage.
_BARE: Final = (
    r"(?:(?<![\w.])(?:~\s*|about\s+|approximately\s+)?\d{1,2}\.\d+"
    + _END
    + r"(?!\s*(?:[\"″'’”%]|arc|deg|sigma|σ)))"
)
# "~4 mJy": a flux density needs its unit to be one.
_FLUX: Final = r"(?:(?:~\s*|about\s+|approximately\s+)?" + _NUM + r"\s*(?:mJy|uJy|μJy|µJy))"
_ITEM: Final = (
    r"(?:(?:" + _NAMED + "|" + _FLUX + "|" + _BARE + ")" + _ERR + "?" + _UNIT + "?" + _SYSTEM + "?)"
)
_SEP: Final = r"(?:\s*(?:,|;|&|\band\b|\bor\b)\s*(?:and\s+)?)"
_LIST_RE: Final = re.compile(_ITEM + r"(?:" + _SEP + _ITEM + r")*", re.IGNORECASE)

# Between a cue and the values it introduces: no sentence end, no comma (it
# would open an aside that may be the circular's own measurement), a bracket
# only whole.
_GAP: Final = r"(?:[^.;,()\n]|\.(?=\d)|\([^()]*\))"
# The words that may open a bracketed run of values: "(with magnitudes of g =".
_LEAD_IN: Final = (
    r"\(?\s*(?:(?:with\s+)?(?:(?:reported|AB|PSF)\s+)?(?:magnitudes?|mags?)(?:\s+of)?\s*:?\s*)?"
)
# A comma an archival clause may still cross: ", with an AB magnitude of" (GCN
# 42751), ", down to limits" (GCN 39727). Any other aside may be the
# circular's own result.
_ASIDE: Final = r"(?:,\s*(?:with|at|down\s+to)\b" + _GAP + r"{0,40}?)?"

# ---- quoted ----

# A bracket citing another circular: "(Zhu et al., GCN 45882)", "(GCN 39244)",
# "(Pankov et al., GCN46018)".
_CITES_CIRCULAR_RE: Final = re.compile(r"\bGCNs?|\bATel\b|\bCirc\b", re.IGNORECASE)
_BRACKET_RE: Final = re.compile(r"\([^()]*\)")
# A citation after a value names who reported it: authors or the circular
# itself. "(referenced to the comparison star of GCN #207)" (GCN 242) and
# "(based on stars mentioned in Belkin et al., GCN 34047)" (GCN 34060) say how
# the circular's own value was calibrated, and "(see also Hu et al., GCN
# 29249 ...)" (GCN 29255) points to others' results beside its own.
_ATTRIBUTION_RE: Final = re.compile(
    r"\(\s*(?:GCNs?\b|ATel\b"
    r"|(?:(?:van|de|der|von|del|da|di|du|le|la)\s+)*[A-Z][\w'’./-]*"
    r"(?:\s+(?:[A-Z][\w'’./-]*|team|collaboration)){0,3}(?:\s+et\s+al\b|\s*(?:,|;|&|\band\b)))"
)
# What may stand between a value and the citation that makes it the cited
# circular's: the sigma, "respectively", and when it was taken.
_TIME_TAKEN: Final = (
    r"(?:\s*,?\s*(?:at|taken|obtained|measured)?\s*(?:about\s+|~\s*|approximately\s+)?"
    + _NUM
    + r"\s*(?:s|sec|seconds?|min|mins|minutes?|h|hr|hrs|hours?|d|days?)\b"
    r"(?:\s*(?:after|post|since|from)[-\s]+(?:the\s+)?(?:[\w/-]+\s+){0,2}?"
    r"(?:trigger|burst|T_?0|detection|explosion|event|merger)\b|\s*post[-\s]?(?:burst|trigger))?)"
)
_TRAILER_RE: Final = re.compile(
    r"(?:\s*\(\s*\d+(?:\.\d+)?\s*[-\s]?sigma\s*\)|\s*,?\s*respectively|" + _TIME_TAKEN + r")*"
    r"\s*(?P<citation>\([^()]*\))",
    re.IGNORECASE,
)
_REPORTED_CUE_RE: Final = re.compile(
    # "NOT reported 5-sigma limits of", "previously reported magnitudes of".
    r"\breported\s+(?:(?:an?|the)\s+)?(?:\d+(?:\.\d+)?\s*[-\s]?sigma\s+)?"
    r"(?:(?:upper|lower)\s+)?(?:limits?|limiting\s+magnitudes?|magnitudes?|detections?"
    r"|brightness|photometry)\s+(?:of\s+|at\s+)?"
    # "the r-band magnitude reported by Pan-STARRS (GCN 39244) is".
    r"|\b(?:magnitudes?|limits?|brightness|values?|photometry)\s+(?:previously\s+)?reported\s+"
    r"by\s+" + _GAP + r"{1,80}?\s+(?:is|was|are|were|of)\s+"
    # "our earlier determination".
    r"|\bour\s+(?:earlier|previous|prior|first)\s+(?:[\w-]+\s+){0,2}?"
    r"(?:determination|limit|measurement|estimate|report|detection|magnitude)s?\s+(?:of\s+)?",
    re.IGNORECASE,
)
# "Lamb et al. (GCN 2239) measured a fading from i* = 23.48": the authors of
# another circular, and what they found.
_AUTHORS_FOUND_RE: Final = re.compile(
    r"\b[A-Z][\w'’-]+\s+(?:et\s+al\.?|and\s+[A-Z][\w'’-]+)\s*\((?:GCNs?|ATel)\b[^()]*\)\s+"
    r"(?:measured|reported|found|derived|detected|obtained|estimated)\b"
)

# ---- archival ----

_SURVEY: Final = (
    r"(?:(?:DESI\s+)?Legacy\s+(?:Imaging\s+)?(?:Surveys?|Source)|\bLS\s*DR\s*\d+|DECaLS|DELVE"
    r"|\bSDSS\b|Pan-?STARRS1?\s+(?:catalogu?e?s?|DR\s*\d|3pi)|\bPS1\s+(?:catalogu?e?s?|DR\s*\d"
    r"|images?)|SkyMapper|\bHSC\b|UKIDSS|\bVHS\b|Vista\s+Hemisphere|\bDSS\b|2MASS|USNO|APASS"
    r"|\bGaia\b|\bWISE\b|GALEX|archival\s+(?:images?|imaging|data))"
)
_ARCHIVAL_CUE_RE: Final = re.compile(
    "|".join(
        (
            # "an archival magnitude of", "the APASS archival value", "an
            # archival object is visible in the Legacy Survey underlying the
            # optical afterglow (".
            r"\barchival\s+(?:magnitudes?|values?|photometry|objects?|sources?|counterparts?"
            r"|detections?|brightness)\b",
            # "its tabulated magnitudes", "a catalogued source", not "an
            # un-catalogued source" (GCN 16851).
            r"(?<![\w-])(?:tabulated|catalogu?ed?|catalog)\s+(?:magnitudes?|values?|objects?"
            r"|sources?)\b",
            # "the Legacy Survey host magnitude of", "the candidate host has an
            # r-band magnitude of".
            r"\b(?:candidate\s+)?host(?:\s+galaxy)?(?:['’]s)?\s+(?:[\w']+[-\s]band\s+)?"
            r"(?:magnitudes?|brightness)\b",
            r"\b(?:candidate\s+)?host(?:\s+galaxy)?\s+(?:has|is\s+at|at)\b",
            # "upper limits on underlying emission of".
            r"\bunderlying\s+(?:emission|sources?|objects?|galax(?:y|ies)|hosts?)\b",
            # "a faint galaxy with", "a galaxy present in the Legacy Survey
            # catalog (Dey et al., 2019) with magnitudes".
            r"\bgalax(?:y|ies)\b" + _GAP + r"{0,80}?\bwith\b",
            # "in the Pan-STARRS catalog with a PSF magnitude of", "in Legacy
            # Surveys DR10 catalog with g=23.0".
            r"\bin\s+(?:the\s+)?" + _SURVEY + r"[\w\s]{0,20}?(?:\s+catalogu?e?s?)?"
            r"\s*(?:\([^()]*\)\s*)?with\b",
            # "(AB) magnitudes from the Legacy survey", not "magnitudes in SDSS
            # filters" (GCN 35673), which names a photometric system.
            r"\bmagnitudes?\s+(?:from|in)\s+(?:the\s+)?"
            + _SURVEY
            + r"(?!\s+(?:filters?|bands?|system|photometric))",
        )
    ),
    re.IGNORECASE,
)
# A catalogue by its name alone, as a value attributed to it names it: "in
# SDSS-DR12", "compared to SDSS (r = 18.66 +/- 0.02) and PanStarrs (r = 18.65
# +/- 0.01) surveys" (GCN 40779).
# Case-sensitive, so that no English word ("pair-wise") passes for one.
_CATALOGUE: Final = (
    r"(?-i:(?:\bSDSS|Pan-?(?:STARRS|[Ss]tarrs)1?|\bPS1|(?:DESI\s+)?Legacy\s+(?:Imaging\s+)?"
    r"[Ss]urveys?|\bLS(?=\s*DR)|DECaLS|DELVE|Sky[Mm]apper|\bHSC|UKIDSS|\bVHS|\bDSS|2MASS"
    r"|USNO(?:-[AB]\d(?:\.\d)?)?|APASS|\bG(?:aia|AIA)|\bWISE|GALEX)(?:[-\s]?E?DR\s*\d+(?:\.\d+)?)?)\b"
)
# "The magnitudes of J222746.80+384743.9 in SDSS-DR12 are g = 21.54 +/- 0.06
# and r = 20.58 +/- 0.04" (GCN 41112): an object's magnitudes as a catalogue
# lists them. Not "magnitudes of the afterglow in SDSS filters", a system, nor
# "the magnitude of afterglow derieved from USNO-b1.0 is R=20.4+/-0.2" (GCN
# 7550), the transient's own, calibrated against the catalogue.
_CATALOGUED_OBJECT_RE: Final = re.compile(
    r"\bmagnitudes?\s+of\s+(?:the\s+)?"
    r"(?:(?!(?:afterglow|transient|counterpart|OT|candidate|[\w-]+ed)\b)[\w+.:\[\]/-]+\s+){1,3}?"
    r"(?:in|from)\s+(?:the\s+)?" + _CATALOGUE + r"(?!\s+(?:filters?|bands?|system|photometric))",
    re.IGNORECASE,
)
# The values a catalogue's name carries in a bracket straight after it.
_CATALOGUE_BRACKET_RE: Final = re.compile(_CATALOGUE + r"\s*\(\s*", re.IGNORECASE)
_CLOSE_RE: Final = re.compile(r"\s*\)")
# "..., which can be transformed by Lupton 2005 transformation into R = 20.31
# +/- 0.11" (GCN 41112): a catalogue's values converted to another band are
# still the catalogue's.
_CONVERTED_RE: Final = re.compile(
    r"\s*,?\s*(?:(?:which|that)\s+(?:(?:can|could|may|might|would)\s+be\s+|(?:is|are|was|were)\s+)?)?"
    r"(?:transformed|converted|translated|corresponds?|corresponding)\b"
    r"(?:[^.;\n]|\.(?=\d)|(?<=\bal)\.){0,80}?\b(?:into|to)\s+(?:[\w'’-]+\s+){0,4}?"
    r"(?=" + _ITEM + ")",
    re.IGNORECASE,
)
# "can be marginally seen in the deeper Legacy Source images", "is listed in
# Legacy Survey DR11", "Nothing is visible at this location in the Legacy
# Survey".
_PRESENCE_RE: Final = re.compile(
    r"\b(?:listed|present|catalogu?ed|visible|seen|detected|appears?|identified|found)"
    r"(?:\s+[\w-]+){0,4}?\s+in\s+(?:the\s+)?(?:(?:deeper|archival|DESI)\s+)*" + _SURVEY,
    re.IGNORECASE,
)
_NEGATED_RE: Final = re.compile(
    r"\b(?:no|not|nothing|never|neither|nor|without|absent)\b[^.;,]{0,40}\Z", re.IGNORECASE
)
# A limit after a survey the transient is absent from is the survey's depth.
_DEPTH_RE: Final = re.compile(r"\bdown\s+to\b|\blimits?\b|\bdepth\b", re.IGNORECASE)
# The circular's own detection opening the sentence an archival cue sits in,
# unless the cue is what it detected: "we find a very compact galaxy with a
# magnitude of V = 24.6" (GCN 872) still gives the galaxy's.
_OWN_DETECTION_RE: Final = re.compile(
    r"\bwe\s+(?:[\w-]+\s+)?(?:detect|measure|observe|obtain|find|derive)\w*", re.IGNORECASE
)
_VERB_OBJECT_RE: Final = re.compile(
    r"\s+(?:(?:a|an|the|its)\s+)?(?:[\w-]+\s+){0,3}?", re.IGNORECASE
)
_OBJECT_CUE_RE: Final = re.compile(
    r"\W*(?:galax|host|candidate\s+host|archival\s+(?:object|source))", re.IGNORECASE
)
# Calibration and subtraction use a survey's stars without measuring in it.
_TOOL_BEFORE_RE: Final = re.compile(
    r"(?:calibrat\w*|subtract\w*|templates?|reference|comparison|calibrators?|stars?"
    r"|relative\s+to|against|using|with\s+respect\s+to)\s+(?:[\w-]+\s+){0,3}\Z",
    re.IGNORECASE,
)
# "(r = 24.28 mag, z = 23.73 mag) catalogued object in the Legacy Survey",
# "z > 23.7 AB in the Legacy Survey", "r ~ 24.16 mag in CFHT archival images":
# the survey named straight after the values.
_SURVEY_AFTER_RE: Final = re.compile(
    r"\s*\)?\s*(?:(?:in|from)\s+(?:the\s+)?(?-i:[A-Z][\w-]*\s+){0,2}?(?:(?:deeper|archival|DESI)\s+)*"
    + _SURVEY
    + r"|catalogu?ed\s+(?:objects?|sources?|galax(?:y|ies)))",
    re.IGNORECASE,
)
# What may join a second run of values to an archival one in the same breath
# ("with g = 21.1 in DR1 and at several epochs at g = 22.5 in DR2"), short of
# turning to the transient ("... (Pan-STARRS) to r = 16.9").
_CONTINUATION_RE: Final = re.compile(
    r"(?!"
    + _GAP
    + r"*?\b(?:to|we|our|while|whereas|but|than|now|compared|versus|vs)\b)"
    + _GAP
    + r"{1,40}?(?="
    + _ITEM
    + ")",
    re.IGNORECASE,
)

# ---- predicted ----

_PREDICTED_CUE_RE: Final = re.compile(
    r"\b(?:predicted|expected|extrapolated)\s+(?:[\w+-]+\s+){0,3}?(?:magnitudes?|mag|flux"
    r"(?:\s+density)?|brightness|values?|SN|supernova)\b"
    r"|\bwould\s+(?:be|have|reach)\b",
    re.IGNORECASE,
)


def _values_after(text: str, pos: int, reach: int, aside: bool) -> re.Match[str] | None:
    """The run of values a cue ending at `pos` introduces, within `reach` chars."""
    gap = _GAP + "{0," + str(reach) + "}?" + (_ASIDE if aside else "")
    lead = re.compile(gap + _LEAD_IN + "(?=" + _ITEM + ")", re.IGNORECASE).match(text, pos)
    if lead is None:
        return None
    return _LIST_RE.match(text, lead.end())


def _archival_run(text: str, values: re.Match[str]) -> tuple[int, int]:
    """The archival run starting with `values`, carried on through what continues it."""
    end = values.end()
    for _ in range(2):
        joint = _CONTINUATION_RE.match(text, end) or _CONVERTED_RE.match(text, end)
        more = _LIST_RE.match(text, joint.end()) if joint is not None else None
        if more is None:
            break
        end = more.end()
    return values.start(), end


def _quoted_spans(text: str) -> list[ForeignSpan]:
    spans: list[ForeignSpan] = []
    for bracket in _BRACKET_RE.finditer(text):
        if _CITES_CIRCULAR_RE.search(bracket.group(0)) and _LIST_RE.search(bracket.group(0)):
            spans.append((bracket.start(), bracket.end(), "quoted"))
    for values in _LIST_RE.finditer(text):
        trailer = _TRAILER_RE.match(text, values.end())
        if trailer is None:
            continue
        citation = trailer.group("citation")
        if _CITES_CIRCULAR_RE.search(citation) and _ATTRIBUTION_RE.match(citation):
            spans.append((values.start(), trailer.end(), "quoted"))
    for cue in _REPORTED_CUE_RE.finditer(text):
        found = _values_after(text, cue.end(), 0, aside=False)
        if found is not None:
            spans.append((found.start(), found.end(), "quoted"))
    for cue in _AUTHORS_FOUND_RE.finditer(text):
        found = _values_after(text, cue.end(), 60, aside=False)
        if found is not None:
            spans.append((*_archival_run(text, found), "quoted"))
    return spans


# A full stop ending a sentence, not an abbreviation: "Osborne et al., GCN
# Circ. 23704" (GCN 23749) runs on.
_SENTENCE_BREAK_RE: Final = re.compile(
    r"(?<!\bal)(?<!\bCirc)(?<!\bFig)(?<!\bvs)(?<!\bapprox)(?<!\b[A-Za-z])\.\s+(?=[A-Z(])"
    r"|\n[ \t]*\n"
)


def _sentence_start(text: str, pos: int) -> int:
    start = 0
    for brk in _SENTENCE_BREAK_RE.finditer(text, max(0, pos - 600), pos):
        start = brk.end()
    return start


def _archival_spans(text: str) -> list[ForeignSpan]:
    spans: list[ForeignSpan] = []
    for cue in _ARCHIVAL_CUE_RE.finditer(text):
        # "We detect a source coincident with the XRT position and possible
        # host galaxy (...) with w = 20.32" (GCN 23749): the values are the
        # detection's, which the sentence opened with.
        # "differential photometry relative to the Pan-STARRS catalog
        # magnitudes results in an afterglow brightness of" (GCN 35087).
        if _TOOL_BEFORE_RE.search(text, max(0, cue.start() - 60), cue.start()):
            continue
        own = _OWN_DETECTION_RE.search(text, _sentence_start(text, cue.start()), cue.start())
        if own is not None and not (
            _OBJECT_CUE_RE.match(cue.group(0))
            and _VERB_OBJECT_RE.fullmatch(text, own.end(), cue.start())
        ):
            continue
        found = _values_after(text, cue.end(), 100, aside=True)
        if found is not None:
            spans.append((*_archival_run(text, found), "archival"))
    for cue in _PRESENCE_RE.finditer(text):
        if _TOOL_BEFORE_RE.search(text, max(0, cue.start() - 60), cue.start()):
            continue
        found = _values_after(text, cue.end(), 100, aside=True)
        if found is None:
            continue
        clause = max(text.rfind(".", 0, cue.start()), text.rfind(";", 0, cue.start())) + 1
        negated = _NEGATED_RE.search(text, clause, cue.start()) is not None
        if negated and not _DEPTH_RE.search(text, cue.end(), found.start()):
            continue
        spans.append((*_archival_run(text, found), "archival"))
    for cue in _CATALOGUED_OBJECT_RE.finditer(text):
        found = _values_after(text, cue.end(), 20, aside=False)
        if found is not None:
            spans.append((*_archival_run(text, found), "archival"))
    for name in _CATALOGUE_BRACKET_RE.finditer(text):
        found = _LIST_RE.match(text, name.end())
        if found is not None and _CLOSE_RE.match(text, found.end()):
            spans.append((found.start(), found.end(), "archival"))
    for values in _LIST_RE.finditer(text):
        if _SURVEY_AFTER_RE.match(text, values.end()):
            spans.append((values.start(), values.end(), "archival"))
    return spans


def _predicted_spans(text: str) -> list[ForeignSpan]:
    spans: list[ForeignSpan] = []
    for cue in _PREDICTED_CUE_RE.finditer(text):
        found = _values_after(text, cue.end(), 60, aside=False)
        if found is not None:
            spans.append((found.start(), found.end(), "predicted"))
    return spans


def foreign_value_spans(text: str) -> list[ForeignSpan]:
    """Ranges of values `text` states that are not its own measurement of the transient.

    Each is (start, end, kind): quoted from another circular, archival (a
    survey's, a catalogue's, a host's or a galaxy's), or predicted. Sorted by
    start; ranges may overlap.
    """
    return list(_foreign_value_spans(text))


# The magnitude parser and the text guards both ask, of the same body.
@lru_cache(maxsize=32)
def _foreign_value_spans(text: str) -> tuple[ForeignSpan, ...]:
    return tuple(sorted(_quoted_spans(text) + _archival_spans(text) + _predicted_spans(text)))


def foreign_kind_at(pos: int, spans: list[ForeignSpan]) -> ForeignKind | None:
    """What the value at offset `pos` is, if it lies inside one of `spans`."""
    for start, end, kind in spans:
        if start <= pos < end:
            return kind
    return None
