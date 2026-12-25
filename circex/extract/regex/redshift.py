"""Redshift parser: 'z = X.XXX' with optional error + method/type heuristics.

The plan's headline regex is `z\\s*[=~]\\s*(\\d+\\.\\d+)` plus ±200-char context
windows for spec/photo and host/em/abs. We implement both.

A circular states redshifts for more than the transient: a galaxy that falls
in the error box, a quasar an X-ray source turns out to be, an association it
rules out, another burst it compares with, the absorbers along the sightline.
Each reading says whose redshift it is, the subject line says which one the
circular announces, and a measure or type cue counts only for the redshift it
describes.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Final

from circex.schema import Redshift, RedshiftMeasure, RedshiftType, Span

# The negative lookbehind rejects a color index ("g-z = 0.48", "i-z = 0.9"): the
# trailing "z" is a filter band, not a redshift. "photo-z" (preceded by "o-") is
# not a filter letter, so it still matches (and is filtered by context instead).
# "z_spec = 0.0765" (GCN 46231) names its measure in the symbol. "z_phot" is
# left to "photometric redshift of": what circulars write it for is mostly a
# catalogue's guess for whatever lies near the position.
_Z_RE = re.compile(
    r"(?<![ugrizyUBVRIJHK]-)\bz(?:[-_]?spec)?\s*[=~≈]\s*(\d+\.\d+)"
    r"(?:\s*±\s*(\d+\.\d+))?",
    re.IGNORECASE,
)
_ALT_RE = re.compile(
    r"\b(?:redshift\s+(?:of\s+)?)(\d+\.\d+)",
    re.IGNORECASE,
)
# Bound-redshift phrasings the current Redshift schema cannot represent.
# Examples: "z <= 1.61", "z =< 1.61", "z >= 0.2", "z < 2.5".
# Per docs/labeling_spec.md, when one of these fires the extractor sets
# redshift = None and appends the literal phrase to extraction_meta.notes.
_Z_BOUND_RE = re.compile(
    r"\bz\s*(<=?|>=?|=<|=>|≤|≥)\s*(\d+\.\d+)",
    re.IGNORECASE,
)

# Context-window heuristics. Search ±200 chars around the redshift match.
_CONTEXT_WINDOW = 200

# A real redshift is well below this; a "z = 19.21" match is the Sloan z-band
# MAGNITUDE, not a redshift (the highest known spectroscopic redshifts are ~11).
_MAX_PLAUSIBLE_Z = 12.0

# A redshift can belong to a *nearby, explicitly-unassociated* object (typically a
# catalog galaxy offset from the transient) rather than to the transient itself —
# e.g. 44834's "red galaxy ... at 18.9\" from the optical counterpart ... photo-z =
# 0.343 ... association very unlikely". Grabbing that z would post a wrong redshift.
# If the context around the match carries an offset/association-doubt cue, skip it.
_NEARBY_OBJECT_RE = re.compile(
    r"association\s+(?:is\s+)?(?:very\s+)?unlikely"
    r"|unlikely\s+to\s+be\s+associated"
    r"|\bP_?cc\b"  # chance-coincidence probability, cited to argue non-association
    r"|\d+(?:\.\d+)?\s*(?:\"|''|arcsec|arcseconds?)\s+(?:from|away|offset)"
    r"|offset\s+of\s+\d",
    re.IGNORECASE,
)

# The words that say how a redshift was measured. A photometric one is named as
# such ("photometry" and "photometric data" describe magnitudes, not a
# redshift); a spectroscopic one by its method or by the lines it was read
# from.
_PHOTOMETRIC_RE: Final = re.compile(
    r"photometric(?:ally)?\s+(?:\w+\s+)?redshifts?|photo[-_\s]?zs?\b|\bz[-_]?phot\b"
    r"|\bphot[-_]?z\b",
    re.IGNORECASE,
)
_SPECTROSCOPIC_RE: Final = re.compile(
    r"spectroscop\w*|\bspectr(?:um|a)\b|\bspec[-_]?z\b|\bz[-_]?spec\b",
    re.IGNORECASE,
)
# A gamma-ray circular fits a spectrum too: "using the redshift of z=0.0505 and
# the power law function with an exponential high-energy cutoff spectrum" (GCN
# 46422) says nothing about how that redshift was measured.
_HIGH_ENERGY_SPECTRUM_RE: Final = re.compile(
    r"\b(?:keV|MeV|GeV|power[-\s]law|photon\s+index|Band\s+function|cutoff|time-averaged"
    r"|X-ray|gamma-ray|fluence)\b",
    re.IGNORECASE,
)
_SPECTRUM_CONTEXT = 60
_HOST_RE = re.compile(r"\bhost(?:\s+galaxy)?\b", re.IGNORECASE)
# "absorption line" is one phrasing among several -- a trough, a feature, a
# system. Bare "absorption" is not enough: Galactic absorption is extinction.
_EMISSION_RE = re.compile(r"\bemission[- ](?:lines?|features?|components?)", re.IGNORECASE)
_ABSORPTION_RE = re.compile(
    r"\babsorption[- ](?:lines?|features?|troughs?|systems?|components?)",
    re.IGNORECASE,
)

# ---- statements of a redshift ----------------------------------------------

# A number counts as a statement of a redshift only where it is the value the
# word for it is set to, so "0.04" in "0.04 mag" is none. Nor is the error of
# another redshift: in "a photometric redshift = 0.10 +/- 0.07" (GCN 18118) the
# 0.07 is not a redshift.
_REDSHIFT_WORD_RE: Final = re.compile(
    r"(?:\bz\b|redshifts?|z[-_]?(?:phot|spec)|(?:photo|phot|spec)[-_\s]?z)(?![A-Za-z])",
    re.IGNORECASE,
)
# What may stand between that word and the value: "z = ", "redshift of ",
# "at a redshift of approximately ", "redshift of the host (so far not
# catalogued) to be z = ". It ends in a connective or is empty ("redshift 0.3").
_REDSHIFT_LEAD_RE: Final = re.compile(
    r"(?:[\s\S]*?(?:=|~|≈|∼|≃|:|\bof|\bat|\bis|\bbe|\bapprox(?:imately|\.)?|\babout|\baround))?"
    r"\s*$",
    re.IGNORECASE,
)
# Another quantity between the word and the value makes the value part of it.
_OTHER_QUANTITY_RE: Final = re.compile(r"\d\.\d|±|\+/-|\+/−|\+-|\+−|[<>≤≥]")
_PARAGRAPH_BREAK_RE: Final = re.compile(r"\n[ \t\r\f\v]*\n")
_REDSHIFT_LEAD_REACH = 40
_DECIMAL_RE: Final = re.compile(r"(?<![\d.])\d+\.\d+(?!\d)")
# Values closer than this, in units of (1 + z), are one redshift (~3000 km/s).
_SAME_REDSHIFT = 0.01

# (start, end, value) of a number that states a redshift.
Statement = tuple[int, int, float]


def states_the_redshift(text: str, start: int) -> bool:
    """Whether the number at `start` is the value a redshift word just before it is set to."""
    lo = max(0, start - _REDSHIFT_LEAD_REACH)
    lead = text[lo:start]
    words = list(_REDSHIFT_WORD_RE.finditer(lead))
    if not words:
        return False
    between = lead[words[-1].end() :]
    if _PARAGRAPH_BREAK_RE.search(between) or _OTHER_QUANTITY_RE.search(between):
        return False
    return _REDSHIFT_LEAD_RE.fullmatch(between) is not None


def redshift_statements(text: str, lo: int = 0, hi: int | None = None) -> list[Statement]:
    """Every number in text[lo:hi] that states a redshift, in order."""
    hi = len(text) if hi is None else hi
    out: list[Statement] = []
    for m in _DECIMAL_RE.finditer(text[:hi], lo):
        value = float(m.group(0))
        if value < _MAX_PLAUSIBLE_Z and states_the_redshift(text, m.start()):
            out.append((m.start(), m.end(), value))
    return out


def same_redshift(a: float, b: float) -> bool:
    """Whether two stated values are one redshift, read to different precision
    or from different lines: "z = 4.32 +- 0.01 ... at z = 4.322 ... the
    Ly-alpha break seen at z = 4.340" (GCN 46419)."""
    return abs(a - b) <= _SAME_REDSHIFT * (1 + max(a, b))


def owns_cue(statements: list[Statement], cue_start: int, cue_end: int, value: float) -> bool:
    """Whether a measure or type cue describes a statement of `value`.

    A cue describes the redshift it sits nearest. "a common redshift of z =
    0.950. This value is consistent with the photometric solution z_phot =
    1.12" (GCN 40024) states an X-shooter value and a catalogue one: the word
    "photometric" is the 1.12's, and lending it to the 0.950 ranked a
    spectrum's redshift below a field galaxy's. With no other redshift stated,
    every cue around the value is its own, as it always was.
    """

    def gap(statement: Statement) -> int:
        return max(0, statement[0] - cue_end, cue_start - statement[1])

    own = [gap(s) for s in statements if same_redshift(s[2], value)]
    others = [gap(s) for s in statements if not same_redshift(s[2], value)]
    if not others:
        return True
    return bool(own) and min(own) <= min(others)


_MEASURE_CUES: Final[tuple[tuple[re.Pattern[str], RedshiftMeasure], ...]] = (
    (_PHOTOMETRIC_RE, "photometric"),
    (_SPECTROSCOPIC_RE, "spectroscopic"),
    (_EMISSION_RE, "spectroscopic"),
    (_ABSORPTION_RE, "spectroscopic"),
)
_TYPE_CUES: Final[tuple[tuple[re.Pattern[str], RedshiftType], ...]] = (
    (_HOST_RE, "host"),
    (_EMISSION_RE, "emission"),
    (_ABSORPTION_RE, "absorption"),
)


def _own_cues(
    pattern: re.Pattern[str],
    text: str,
    statement: Statement,
    statements: list[Statement],
    around: tuple[int, int] | None = None,
) -> list[re.Match[str]]:
    """The matches of `pattern` within reach of `around` (the statement itself,
    or the whole 'z = X' it is read from) that describe the statement's value."""
    start, end, value = statement
    start, end = around or (start, end)
    lo, hi = max(0, start - _CONTEXT_WINDOW), min(len(text), end + _CONTEXT_WINDOW)
    return [
        m
        for m in pattern.finditer(text[:hi], lo)
        if owns_cue(statements, m.start(), m.end(), value)
    ]


def measure_at(
    text: str,
    statement: Statement,
    statements: list[Statement],
    around: tuple[int, int] | None = None,
) -> tuple[int, RedshiftMeasure] | None:
    """(distance, measure) of the nearest measure cue that describes `statement`.

    Both words appear together whenever a circular compares its own measurement
    with someone else's: "the photometric redshift of 0.995 +- 0.352, which is
    marginally consistent with the redshift of 1.673 obtained with GTC
    spectroscopy". Taking the first rule labelled that photometric value
    spectroscopic, so the cue is chosen by distance instead, and only among the
    cues that describe this value rather than another one (see `owns_cue`).
    """
    start = statement[0]
    best: tuple[int, RedshiftMeasure] | None = None
    for pattern, measure in _MEASURE_CUES:
        for cue in _own_cues(pattern, text, statement, statements, around):
            if cue.group(0).lower().startswith("spectr") and _HIGH_ENERGY_SPECTRUM_RE.search(
                text[: cue.end() + _SPECTRUM_CONTEXT], max(0, cue.start() - _SPECTRUM_CONTEXT)
            ):
                continue
            distance = min(abs(cue.start() - start), abs(cue.end() - start))
            if best is None or distance < best[0]:
                best = (distance, measure)
    return best


def type_at(
    text: str,
    statement: Statement,
    statements: list[Statement],
    around: tuple[int, int] | None = None,
) -> RedshiftType | None:
    """Host, emission or absorption, from a cue that describes `statement`."""
    for pattern, kind in _TYPE_CUES:
        if _own_cues(pattern, text, statement, statements, around):
            return kind
    return None


# ---- whose redshift ----------------------------------------------------------

# Where a sentence ends: a blank line, or a full stop before a capital or the
# end of the text, but not after an abbreviation or an initial ("et al.",
# "e.g.", "M. A. Williams").
_SENTENCE_END_RE: Final = re.compile(
    r"\n[ \t\r\f\v]*\n"
    r"|(?<!\bal)(?<!\be\.g)(?<!\bi\.e)(?<!\bcf)(?<!\bvs)(?<!\bFig)(?<!\bNo)(?<!\bDec)"
    r"(?<!\bapprox)(?<!\b[A-Z])[.!?](?=\s+[A-Z(\[\"']|\s*$)"
)


@functools.lru_cache(maxsize=32)
def _sentence_starts(text: str) -> tuple[tuple[int, bool], ...]:
    """Where each sentence of `text` starts, and whether a blank line precedes it."""
    starts = [(0, True)]
    for m in _SENTENCE_END_RE.finditer(text):
        starts.append((m.end(), m.group(0).startswith("\n")))
    return tuple(starts)


def _passage(text: str, start: int, end: int) -> tuple[int, int]:
    """The sentence a value sits in, with the one before it in its paragraph.

    A field galaxy is often introduced in one sentence and given its redshift
    in the next: "We note the presence of the Emission-line Galaxy ESO 340-26
    in the BAT error box. This is a bright ... galaxy at z ~ 0.018" (GCN 39473).
    """
    starts = _sentence_starts(text)
    index = max(i for i, (s, _) in enumerate(starts) if s <= start)
    lo = starts[index][0]
    if index > 0 and not starts[index][1]:
        lo = starts[index - 1][0]
    later = [s for s, _ in starts if s > end]
    return lo, later[0] if later else len(text)


def _sentence_start(text: str, pos: int) -> int:
    return max(s for s, _ in _sentence_starts(text) if s <= pos)


# A galaxy named by a catalogue designation, unique enough to find again in
# another circular.
_CATALOGUE_RE: Final = re.compile(
    r"\b(?:ESO\s?\d{2,3}-(?:G\s?)?\d+|(?:NGC|UGC|UGCA|PGC|LEDA|HyperLEDA|CGCG|KUG|Mrk)\s?\d+"
    r"|IC\s?\d{3,}|MCG\s?[+-]?\d{1,2}-\d{2}-\d{3}"
    r"|(?:2MASX|2MASS|SDSS|WISEA?|WISExSCOS|GALEXASC|PSO|DESI|LS)\s?J[\d.]+[+-][\d.]+"
    r"|Gaia\s+DR\d\s+\d{6,}|2dFGRS\s?[A-Z]+\d+[A-Z]*\d*|6dFGS\s?g?[\d.]+[+-][\d.]+"
    r"|GLADE\+?\s?\d+)",
    re.IGNORECASE,
)
# A galaxy a redshift may be stated for: one named by a catalogue, or by the word.
_GALAXY_RE: Final = re.compile(rf"\bgalax(?:y|ies)\b|{_CATALOGUE_RE.pattern}", re.IGNORECASE)
# The region a trigger localizes its event to, which a field galaxy happens to
# fall in: an error box, or a gravitational-wave skymap's contour ("in the 51%
# localisation contour of the S250206dm updated skymap", GCN 39286).
_ERROR_REGION_RE: Final = re.compile(
    r"\berror\s*(?:box|circle|region|ellipse)"
    r"|\b(?:locali[sz]ation|uncertainty|credible|containment|probability)\s+"
    r"(?:region|area|circle|contour|volume)|\bsky\s*map\b",
    re.IGNORECASE,
)
# An error circle a few arcseconds across, which a galaxy inside is the likely
# host of rather than a chance member: "the SDSS galaxy located inside the XRT
# error circle of GRB 090417B" (GCN 9156).
_FINE_REGION_RE: Final = re.compile(
    r"\b(?:XRT|UVOT|Chandra|optical|radio|VLA|ATCA|enhanced)\b[^.;]{0,20}$", re.IGNORECASE
)
# ...or one named after the noun: "several faint sources in the uncertainty
# circle of the XRT (GCN 3752)" (GCN 3758, whose star-forming galaxy at z = 0.422
# is the burst's host).
_FINE_REGION_AFTER_RE: Final = re.compile(
    r"\s+(?:of|from)\s+(?:the\s+)?(?:Swift[/ -]?)?(?:XRT|UVOT|Chandra|VLA|ATCA)\b", re.IGNORECASE
)
# A catalogued active galaxy: whatever an X-ray source matched to it is, its
# redshift is the quasar's ("XRT source #2 is consistent with SDSS
# J223038.66-003108.3, a known QSO at z = 1.32", GCN 43047).
_KNOWN_QUASAR_RE: Final = re.compile(
    r"\b(?:known|catalogued|cataloged)\s+(?:QSO|quasar|AGN|blazar)s?\b"
    r"|\bclassified\s+as\s+an?\s+(?:QSO|quasar|AGN|blazar)\b",
    re.IGNORECASE,
)
# What ties a galaxy to the transient: it hosts it, lies under it, the
# transient is associated with it, or sits on, in or at the edge of it; or the
# circular calls its redshift the burst's ("reinforcing that this is the
# likely GRB redshift", GCN 43429).
_TIES: Final = (
    r"\bhost(?!s)\b(?!\s+association)|\bunderlying\b|(?<!chance\s)\bcoinciden(?:t|ce)\b"
    r"|\bsuperpos|\bsuperimpos|\bon\s+top\s+of\b|\boutskirts?\b|\bedge\s+of\b"
    r"|\bconsistent\s+with\s+being\s+in\b|\bassociated\s+with\b"
    r"|\bredshift\s+of\s+(?:the\s+)?(?:GRB(?:\s?\d{6}[A-Z]?)?|burst|transient|event)\b"
    r"|\b(?:GRB|burst)\s+redshift\b"
    r"|\boffset\b[^.]{0,80}?\b(?:nucleus|centre|center|core)\b"
    r"|\b(?:located|lies|lying|lie|sits|situated|embedded|resides?|residing)\s+(?:with)?in\s+"
    r"(?:[\w-]+\s+){0,3}?galax"
    r"|\b(?:afterglow|counterpart|transient|OT|SN|supernova)\b[^.]{0,80}?"
    r"\b(?:in|on|within|at)\s+(?:the\s+|this\s+|an?\s+)?(?:[\w-]+\s+){0,3}?galaxy"
)
_TIED_RE: Final = re.compile(_TIES, re.IGNORECASE)
# A sentence that names the galaxy needs less: "a clear residual spatially
# consistent with the nucleus of the galaxy Gaia DR3 2587044864659595392" (GCN
# 45831), "at the counterpart position ..., inside the galaxy Gaia DR3
# 2587044864659595392" (GCN 45853).
_NAMED_TIED_RE: Final = re.compile(rf"{_TIES}|\bnucle(?:us|ar)\b|\binside\b", re.IGNORECASE)
_HOST_TIE_RE: Final = re.compile(r"\bhost(?!s)\b(?!\s+association)", re.IGNORECASE)
# A redshift several galaxies share is none's own: "the location of GRB
# 260610B / AT2026owq is in the vicinity of a number of nearby (z ~ 0.1, or D ~
# 400-500 Mpc) galaxies" (GCN 44910), "Three objects within the Swift/XRT
# error circle have photometric redshifts of z ~ 0.5" (GCN 43398).
_SEVERAL_GALAXIES_RE: Final = re.compile(r"\bgalaxies\b", re.IGNORECASE)
_SEVERAL_REDSHIFTS_RE: Final = re.compile(r"\bredshifts\b[^.;]{0,30}$", re.IGNORECASE)
# A galaxy the transient is associated with only on supposition: "If
# associated with the reported nearby galaxy at z = 0.055, this corresponds to
# an absolute magnitude upper limit of ..." (GCN 46209).
_CONDITIONAL_ASSOCIATION_RE: Final = re.compile(
    r"\b(?:if|assuming|should)\b[^.;]{0,80}?\bassociated\s+with\b", re.IGNORECASE
)
# A tie that is only supposed, or denied, ties nothing: "If this transient is
# located within this galaxy, its estimated 0.5-10 keV luminosity is ..." (GCN
# 45826), "no sign of any other transients ... within or close to ESO 340-26"
# (GCN 39494), "it is unlikely that WISEA J163202.83-693109.0 is the host
# galaxy to AT2025ber" (GCN 39286).
_UNASSERTED_RE: Final = re.compile(
    r"\b(?:if(?!\s+compared)|assuming|whether|would|unless|unlikely|no|not|nor|neither)\b",
    re.IGNORECASE,
)


def _ties(text: str, lo: int, hi: int, pattern: re.Pattern[str] = _TIED_RE) -> bool:
    """Whether text[lo:hi] asserts that a galaxy in it is the transient's."""
    for m in pattern.finditer(text[:hi], lo):
        clause = text[max(lo, _sentence_start(text, m.start())) : m.start()]
        if not _UNASSERTED_RE.search(clause):
            return True
    return False


def _name_pattern(name: str) -> re.Pattern[str]:
    """A catalogue designation however it is spaced: "ESO 340-26", "ESO340-26"."""
    parts = [re.escape(c) for c in re.sub(r"\s+", "", name)]
    return re.compile(r"(?<![\w.+-])" + r"\s*".join(parts) + r"(?!\w|\.\d)", re.IGNORECASE)


def galaxy_tied(text: str, name: str) -> bool:
    """Whether `text` places the transient in the galaxy designated `name`.

    A galaxy first noted in an error box can turn out to be the host: GCN
    45826 lists Gaia DR3 2587044864659595392 in the EP-FXT error circle, and
    GCN 45831 finds the counterpart "spatially consistent with the nucleus of
    the galaxy Gaia DR3 2587044864659595392". A sentence naming the galaxy has
    to say so outright.
    """
    for m in _name_pattern(name).finditer(text):
        starts = _sentence_starts(text)
        lo = max(s for s, _ in starts if s <= m.start())
        later = [s for s, _ in starts if s > m.end()]
        if _ties(text, lo, later[0] if later else len(text), _NAMED_TIED_RE):
            return True
    return False


def _coarse_region(text: str, lo: int, hi: int) -> bool:
    """Whether text[lo:hi] names an error region wider than a fine X-ray position."""
    return any(
        _FINE_REGION_RE.search(text[max(lo, m.start() - 30) : m.start()]) is None
        and _FINE_REGION_AFTER_RE.match(text, m.end()) is None
        for m in _ERROR_REGION_RE.finditer(text[:hi], lo)
    )


def _field_object(
    text: str, start: int, end: int, subject: str = ""
) -> tuple[str, str | None] | None:
    """(cue, catalogue name) if the value at [start, end) is a field object's redshift.

    A subject that calls the circular's galaxy the host ("VLT probable redshift
    of the candidate host galaxy", GCN 7152) ties it as the passage would.
    """
    if _HOST_TIE_RE.search(subject):
        return None
    lo, hi = _passage(text, start, end)
    before = text[lo:start]
    quasars = list(_KNOWN_QUASAR_RE.finditer(before))
    if quasars and not _ties(text, lo, hi, _HOST_TIE_RE):
        return quasars[-1].group(0), None
    galaxies = list(_GALAXY_RE.finditer(before))
    sentence = _sentence_start(text, start)
    several = _SEVERAL_GALAXIES_RE.search(text[sentence:hi]) or _SEVERAL_REDSHIFTS_RE.search(
        text[sentence:start]
    )
    if several is not None and not _ties(text, lo, hi):
        return several.group(0), None
    if not galaxies:
        return None
    names = list(_CATALOGUE_RE.finditer(before))
    name = names[-1].group(0) if names else None
    if name is not None and galaxy_tied(text, name):
        return None
    conditional = _CONDITIONAL_ASSOCIATION_RE.search(text[:start], sentence)
    if conditional is not None and galaxies[-1].start() + lo > conditional.start():
        return conditional.group(0), name
    if not _coarse_region(text, lo, hi) or _ties(text, lo, hi):
        return None
    return galaxies[-1].group(0), name


def field_object_at(text: str, start: int, end: int, subject: str = "") -> str | None:
    """The cue, if the value at [start, end) is a field object's redshift.

    A trigger circular lists what falls in its error box: "We note the
    presence of the Emission-line Galaxy ESO 340-26 in the BAT error box. This
    is a bright (B=14.8, R=10.9) extended (1.4 arcmin) galaxy at z ~ 0.018"
    (GCN 39473). That galaxy is in the box by chance until a circular ties it
    to the transient; GRB 250225B turned out to lie at z = 0.950 (GCN 40024).
    A galaxy named before the value in its passage, with an error region
    beside it, is such an object unless the passage says the transient lies in
    it (its host, underlying, coincident, the transient in its outskirts), or
    the circular says so in any sentence naming the galaxy by its designation.
    So is a redshift its sentence gives for several galaxies, one for a galaxy
    the transient is associated with only "if" it is, and a known quasar's
    wherever it lies, unless it is the host.
    """
    found = _field_object(text, start, end, subject)
    return found[0] if found is not None else None


# A redshift a circular says the transient is not associated with: "Our
# redshift measurement rules out an association between the object in the
# Legacy Survey and ESO 340-26 at z = 0.018" (GCN 40024), "the GRB is unrelated
# to the nearby z = 0.0166 galaxy" (GCN 6952). Ruling out "a classical long-GRB
# at z = 0.076" (GCN 31235) or "a contribution from a SN1998bw-like supernova
# redshifted to z = 0.105" (GCN 2493) is no verdict on the redshift, so only an
# association is ruled out this way.
_RULED_OUT_RE: Final = re.compile(
    r"\b(?:rul(?:es?|ed|ing)\s+out|exclud(?:es?|ed|ing))\s+(?:an?\s+|the\s+|any\s+)?"
    r"(?:[\w-]+\s+){0,2}?association\b"
    r"|\bunrelated\s+to\b"
    r"|\bnot\s+(?:be\s+)?(?:physically\s+)?associated\s+with\b",
    re.IGNORECASE,
)
_CANNOT_RE: Final = re.compile(
    r"\b(?:cannot|can\s+not|can't|could\s+not|unable|impossible|not\s+possible)\b",
    re.IGNORECASE,
)
_RULED_OUT_REACH = 160


def ruled_out_at(text: str, start: int, end: int) -> str | None:
    """The cue, if the value at [start, end) is one the circular rules out.

    The verdict comes before the value in its clause, with no other redshift
    between them, and is not hedged away ("we cannot fully exclude the
    possibility that AT2019pjv is not directly associated with MCG +05-41-001
    at z = 0.023", GCN 25665).
    """
    lo = max(_sentence_start(text, start), start - _RULED_OUT_REACH)
    verdicts = [
        m
        for m in _RULED_OUT_RE.finditer(text[:start], lo)
        if not re.search(r"[;:]", text[m.end() : start])
    ]
    if not verdicts:
        return None
    verdict = verdicts[-1]
    if _CANNOT_RE.search(text[: verdict.start()], _sentence_start(text, verdict.start())):
        return None
    if redshift_statements(text, verdict.end(), start):
        return None
    return verdict.group(0)


def ruled_out_redshifts(text: str) -> set[float]:
    """Every redshift `text` rules out the transient's association with."""
    return {
        value
        for start, end, value in redshift_statements(text)
        if ruled_out_at(text, start, end) is not None
    }


def parse_redshift(text: str) -> Redshift | None:
    """Return a Redshift if the text contains z = X.XXX or 'redshift of X.XXX'."""
    result = parse_redshift_with_span(text)
    return result[0] if result is not None else None


def parse_redshift_bound(text: str) -> tuple[str, Span] | None:
    """Return (phrase, Span) for the first bound-redshift mention in `text`, or None.

    Bound redshifts (e.g. "z <= 1.61") cannot be represented in the current
    Redshift point-value schema. The composer in RegexExtractor writes the
    matched phrase to extraction_meta.notes and records a "_redshift_bound"
    provenance key; it does NOT populate Redshift.redshift.
    """
    match = _Z_BOUND_RE.search(text)
    if not match:
        return None
    phrase = match.group(0)
    span = Span(start=match.start(), end=match.end(), snippet=phrase)
    return phrase, span


def context_around(text: str, start: int, end: int) -> str:
    """The +/-200 characters a redshift is read in."""
    return text[max(0, start - _CONTEXT_WINDOW) : min(len(text), end + _CONTEXT_WINDOW)]


def disclaimed_at(text: str, start: int, end: int, subject: str = "") -> str | None:
    """The cue, if this position sits in a nearby-or-conditional-object context,
    is a field object's redshift, or is one the circular rules out."""
    match = _NEARBY_OBJECT_RE.search(context_around(text, start, end))
    if match is not None:
        return match.group(0)
    return field_object_at(text, start, end, subject) or ruled_out_at(text, start, end)


def disclaimed_value(text: str, value: float) -> str | None:
    """The cue, if every mention of `value` in `text` is one the circular hedges.

    A circular can name a candidate host's catalogue redshift and the
    transient's own; only a value that appears nowhere undisclaimed is dropped.
    """
    mentions = list(re.finditer(re.escape(f"{value:g}"), text))
    if not mentions:
        return None
    cues = [disclaimed_at(text, m.start(), m.end()) for m in mentions]
    return cues[0] if all(cues) else None


# A redshift stated for another event: "only one previous GRB (GRB030329 at
# z=0.168) has remained brighter than r=20 mag" (GCN 44096, about GRB
# 260310A).
_EVENT_AT_Z_RE: Final = re.compile(
    r"\b((?:GRB|SN|AT|EP|FRB|XRF)\s?\d{6}[A-Za-z]{0,3})\b[^.;\n]{0,12}?"
    r"(?:\bat\s+(?:a\s+)?|\(\s*)$",
    re.IGNORECASE,
)


def _another_event(text: str, start: int, subject: str) -> str | None:
    """The designation, if the 'z = X' starting at `start` is stated for an event
    the subject does not name."""
    match = _EVENT_AT_Z_RE.search(text[max(0, start - 40) : start])
    if match is None:
        return None
    name = re.sub(r"\s+", "", match.group(1)).upper()
    return None if name in re.sub(r"\s+", "", subject).upper() else match.group(1)


@dataclass(frozen=True)
class _Reading:
    redshift: Redshift
    span: Span
    # Why the circular does not give it as the transient's, if it does not.
    disclaimer: str | None = None
    # The catalogue designation of the field galaxy it is given for, if any.
    galaxy: str | None = None


def _readings(text: str, subject: str = "") -> Iterator[_Reading]:
    """Every 'z = X' and 'redshift of X' in `text`, in the order they are tried.

    With the circular's `subject`, one stated for an event it does not name is
    disclaimed too.
    """
    # Each pattern is exhausted before the next is tried, as it always was:
    # merging them by position promotes a superseded value over the correction
    # that follows it ("the redshift of 1.7 ... was due to mis-identification
    # ... the correct redshift is z=2.42").
    matches = [*_Z_RE.finditer(text), *_ALT_RE.finditer(text)]
    statements = redshift_statements(text)
    for match in matches:
        z = float(match.group(1))
        if z >= _MAX_PLAUSIBLE_Z:
            continue  # a "z = 19.21" match is a z-band magnitude, not a redshift
        err: float | None = None
        if _Z_RE.match(match.group(0)) is not None:
            try:
                err_str = match.group(2)
            except IndexError:
                err_str = None
            if err_str:
                err = float(err_str)

        context = context_around(text, match.start(), match.end())
        at, until = match.start(1), match.end(1)
        own: Statement = (at, until, z)
        known = statements if own in statements else [*statements, own]
        around = (match.start(), match.end())
        measure = measure_at(text, own, known, around)
        redshift = Redshift(
            redshift=z,
            redshift_error=err,
            redshift_measure=measure[1] if measure is not None else None,
            redshift_type=type_at(text, own, known, around),
        )
        span = Span(start=match.start(), end=match.end(), snippet=match.group(0))

        # A redshift the circular attributes to a nearby object, or associates
        # only conditionally, rather than to the transient; one it gives for a
        # galaxy that merely falls in the error box; one it rules out.
        if (nearby := _NEARBY_OBJECT_RE.search(context)) is not None:
            yield _Reading(redshift, span, nearby.group(0))
        elif (field := _field_object(text, at, until, subject)) is not None:
            yield _Reading(redshift, span, field[0], field[1])
        elif subject and (other := _another_event(text, match.start(), subject)) is not None:
            yield _Reading(redshift, span, other)
        else:
            yield _Reading(redshift, span, ruled_out_at(text, at, until))


# ---- the subject's headline ------------------------------------------------

# The redshift a circular announces in its subject line: "GRB 251122A /
# EP251122a: VLT/X-shooter host redshift z = 1.765" (GCN 43490), "GRB 260511B:
# OSIRIS+/GTC redshift z=2.006" (GCN 44565).
_SUBJECT_Z_RE: Final = re.compile(
    r"(?:\bz(?:[-_]?(?:spec|phot))?\s*[=~≈∼]\s*"
    r"|\bredshifts?\s+(?:of\s+|at\s+)?(?:z\s*[=~≈∼]\s*)?)(\d+\.\d+)",
    re.IGNORECASE,
)
_SUBJECT_PHOTOMETRIC_RE: Final = re.compile(
    r"\bphoto(?:metric|[-_\s]?z)|\bz[-_]?phot\b", re.IGNORECASE
)
_SUBJECT_SPECTROSCOPIC_RE: Final = re.compile(
    r"\bspectr(?:oscop\w*|um|a)\b|\bz[-_]?spec\b", re.IGNORECASE
)


def subject_redshift(subject: str) -> float | None:
    """The redshift a subject line announces as the circular's result, if any.

    The body of such a circular routinely states other redshifts first: the
    hypotheses it rejects ("the [O II] 3727/3729 doublet (at z = 3.87)", GCN
    43490), intervening absorbers ("C IV absorbers ... at z = 1.146", GCN
    40266), the value it corrects ("the spectral features reported ... at z =
    1.460", GCN 43249). A subject about a galaxy in the error box ("set limits
    on a source from the z =0.034 galaxy within the error circle", GCN 44070),
    or any galaxy it does not call the host ("Nearby Galaxy Cluster Abell 995
    is at z=0.0865", GCN 5995), or that doubts or rules out its value,
    announces nothing.
    """
    match = _SUBJECT_Z_RE.search(subject)
    if match is None:
        return None
    value = float(match.group(1))
    if value >= _MAX_PLAUSIBLE_Z or _NEARBY_OBJECT_RE.search(subject):
        return None
    if (
        _ERROR_REGION_RE.search(subject) or _GALAXY_RE.search(subject, 0, match.start())
    ) and not _TIED_RE.search(subject):
        return None
    if ruled_out_at(subject, match.start(1), match.end(1)) is not None:
        return None
    return value


def subject_measure(subject: str) -> RedshiftMeasure | None:
    """The measure a subject names for the redshift it announces."""
    if _SUBJECT_PHOTOMETRIC_RE.search(subject):
        return "photometric"
    if _SUBJECT_SPECTROSCOPIC_RE.search(subject):
        return "spectroscopic"
    return None


def headline_reading(text: str, subject: str) -> tuple[Redshift, Span] | None:
    """The body's statement of the redshift the subject announces, if both have one.

    The subject vouches for the value, so a statement the body's own words
    would have set aside still stands. A measure the subject names wins over
    the words beside the value: "NOT spectroscopic redshift z = 0.572" (GCN
    42227).
    """
    headline = subject_redshift(subject)
    if headline is None:
        return None
    # The value itself before a neighbour within the tolerance: "C IV absorbers
    # ... at z = ... 1.518, and 1.520" under "redshift confirmation z = 1.520"
    # (GCN 40266).
    readings = sorted(
        (r for r in _readings(text) if r.redshift.redshift is not None),
        key=lambda r: r.redshift.redshift != headline,
    )
    for reading in readings:
        if reading.redshift.redshift is not None and same_redshift(
            reading.redshift.redshift, headline
        ):
            redshift = reading.redshift
            if (measure := subject_measure(subject)) is not None:
                redshift = redshift.model_copy(update={"redshift_measure": measure})
            return redshift, reading.span
    return None


def parse_redshift_with_span(text: str, subject: str = "") -> tuple[Redshift, Span] | None:
    """Same as parse_redshift, but also return a Span pointing at the z-match.

    Every match is considered, not just the first: photometry writes `z = 21.3`
    for the Sloan band, and stopping there would miss the redshift below it.
    The one the subject announces, if the body states it, comes before them all.
    """
    if subject and (headline := headline_reading(text, subject)) is not None:
        return headline
    for reading in _readings(text, subject):
        if reading.disclaimer is None:
            return reading.redshift, reading.span
    return None


def field_galaxy_redshifts(text: str) -> list[tuple[str, Redshift, Span]]:
    """(designation, redshift, span) for each redshift `text` gives only for a
    catalogued galaxy that falls in the error region (see `field_object_at`)."""
    return [
        (reading.galaxy, reading.redshift, reading.span)
        for reading in _readings(text)
        if reading.galaxy is not None
    ]
