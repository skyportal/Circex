"""Magnitude parsers: single-row prose mentions + multi-row tables.

Per PDF Phase 2, multi-row tables are where regex visibly fails — the parser is
intentionally conservative. It should return ROWS on cleanly-formatted column-aligned
tables, and return NOTHING on irregular prose (rather than fabricating).

Mag-system inference rules (matching docs/labeling_spec.md):
  Sloan g/r/i/z/y → AB
  Bessel U/B/V/R/I → Vega
  2MASS J/H/K/Ks → Vega
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Final

from circex.extract.regex.context import unrelated_spans
from circex.extract.timing import (
    epoch_from_absolute,
    epoch_from_offset,
    is_date_only,
    stated_epochs,
    stated_trigger_epochs,
    stated_trigger_time,
)
from circex.schema import MagSystem, PhotometryExt, Span

# Filter classification.
# Filter tokens circulars use, beyond the Johnson/Sloan/NIR letters: Swift's UVOT
# set, HST's F###W names, and the several spellings of "no filter".
_UVOT = ("uvw1", "uvw2", "uvm2", "white")
_SVOM_VT = ("VT_B", "VT_R")
_UNFILTERED = ("unfiltered", "clear", "CR", "CV")

_SLOAN: Final[frozenset[str]] = frozenset({"u", "g", "r", "i", "z", "y"})
_BESSEL: Final[frozenset[str]] = frozenset({"U", "B", "V", "R", "I"})
# Y is the NIR band near 1.02 um, distinct from the Sloan/PS1 y near 0.96 um
# that the lowercase token means. Case is the only thing telling them apart.
_NIR: Final[frozenset[str]] = frozenset({"Y", "J", "H", "K", "Ks"})

# Wide and survey-specific filters. "q" is MeerLICHT/BlackGEM's wide band, which
# sncosmo carries no curve for, so it is recognised and left without a bandpass
# rather than approximated by a neighbour.
_WIDE: Final[frozenset[str]] = frozenset({"L", "o", "c", "w", "q"})

_HST: Final[frozenset[str]] = frozenset(
    {
        "F450W",
        "F555W",
        "F606W",
        "F702W",
        "F775W",
        "F814W",
        "F850LP",
        "F110W",
        "F125W",
        "F160W",
    }
)
_KNOWN_FILTERS: Final[frozenset[str]] = (
    _SLOAN
    | _BESSEL
    | _NIR
    | _WIDE
    | _HST
    | frozenset(_UVOT)
    | frozenset(_SVOM_VT)
    | frozenset(_UNFILTERED)
    | frozenset({"clear", "C", "W", "Rc", "Ic"})
)

# Circulars write the Sloan prime with an ASCII quote or, when the text has been
# through a word processor, a typographic one.
_PRIMES = "'\u2019\u02b9\u2032"

# Single-mag patterns. Matches "r = 18.42 ± 0.05", "R=22.1+/-0.3", "K_s = 19.0",
_FILTER_TOKEN = (
    r"(?:[Ff]\d{3}[A-Za-z]{1,2}"
    r"|" + "|".join(_SVOM_VT) + r""
    r"|" + "|".join(_UVOT) + r""
    r"|" + "|".join(_UNFILTERED) + r""
    r"|[UBVRI]c|[ugriz][p" + _PRIMES + r"]|[UBVRIJHKYLgrizyuCWocwq]s?)"
)

# "5-sigma upper limit: J = 19.07" states a limit in the syntax of a detection.
# Scoped to the clause before the value so a limit mentioned in an earlier
# sentence does not turn a real detection into a non-detection.
_LIMIT_CLAUSE_RE = re.compile(
    r"(?:(?P<sigma>\d+(?:\.\d+)?)\s*[-\s]?\s*sigma\s+)?"
    r"(?:upper[-\s]?limits?|limiting\s+magnitudes?|non[-\s]?detections?"
    # bare "limit" is too loose, but "down to a limit of" is not
    r"|down\s+to\s+(?:a|the)\s+limit)"
    r"[^.;:]*[:\s]\s*$",
    re.IGNORECASE,
)

# "down to a 3-sigma upper limit of about 20.6 mag": the depth is stated in
# prose and the band named in a neighbouring sentence, so no filter sits beside
# the number. `mag` is mandatory, because the same phrasing carries X-ray limits
# in ph/cm2/s and counts/s, which are not magnitudes.
_BARE_LIMIT_RE = re.compile(
    r"(?:(?P<sigma>\d+(?:\.\d+)?)\s*[-–\s]?\s*sigma\s+)?"
    r"(?:upper[-\s]?limits?|limiting\s+magnitudes?)"
    r"\s*(?:of|is|was|are|were|[:=~])\s*"
    r"(?:a\s+|about\s+|approximately\s+|around\s+|~\s*)*"
    r"(?P<limit>\d{1,2}\.\d{1,3})\s*mag\b"
    r"(?:[^.;]{0,30}?\(?\s*(?P<sigma_after>\d+(?:\.\d+)?)\s*[-–\s]?\s*sigma)?",
    re.IGNORECASE,
)

# "an r'-band magnitude of 22.1 +/- 0.1", "the i-band magnitude is about 21.8":
# the band names the measurement from in front rather than sitting beside the
# value. The phrase welds the two together, so there is no pairing to guess.
_BAND_PROSE_RE = re.compile(
    rf"""
    (?<![A-Za-z0-9])
    (?P<filter>{_FILTER_TOKEN})
    \s*[-\s]?\s*band\s+
    (?:AB\s+|Vega\s+)?
    (?:magnitudes?|mag|brightness)\s+
    (?:of|is|was|=|:)\s*
    (?:about\s+|approximately\s+|around\s+|~\s*)*
    (?P<mag>\d{{1,2}}\.\d{{1,3}})
    (?:\s*(?:±|\+/[-−]|\+[-−])\s*(?P<err>\d+\.\d+))?
    """,
    re.VERBOSE | re.IGNORECASE,
)

# "with a limiting mag of ~20.5": the anchor names the unit itself, so unlike
# _BARE_LIMIT_RE there is no trailing "mag" to demand -- an X-ray limit in
# counts/s is never introduced as a limiting magnitude.
_LIMITING_MAG_RE = re.compile(
    r"(?:(?P<sigma>\d+(?:\.\d+)?)\s*[-–\s]?\s*sigma\s+)?"
    r"limiting\s+mag(?:nitude)?s?\b"
    r"\s*(?:of|is|was|are|were|[:=~])\s*"
    r"(?:a\s+|about\s+|approximately\s+|around\s+|~\s*)*"
    r"(?P<limit>\d{1,2}\.\d{1,3})"
    r"(?:[^.;]{0,30}?\(?\s*(?P<sigma_after>\d+(?:\.\d+)?)\s*[-–\s]?\s*sigma)?",
    re.IGNORECASE,
)

# "in R-band", "the r' filter": the band a bare limit refers to.
_BAND_CONTEXT_RE = re.compile(
    rf"(?<![A-Za-z0-9])(?P<filter>{_FILTER_TOKEN})\s*[-\s]?\s*(?:band|filter)\b",
    re.IGNORECASE,
)


# upper limits: "r > 22.5", "m > 22 (3-sigma)".
_DETECTION_RE = re.compile(
    rf"""
    (?<![A-Za-z0-9])                       # mid-token letters are not filters ("Ar=", "f125W")
    (?P<filter>{_FILTER_TOKEN})            # filter
    \s*[=~]\s*
    (?P<mag>\d{{1,2}}\.\d{{1,3}})              # magnitude
    (?:\s*(?:±|\+/[-−]|\+[-−]|[+\-])\s*(?P<err>\d+\.\d+))?  # error: ±, +/-, +-
    """,
    re.VERBOSE,
)

_UPPER_LIMIT_RE = re.compile(
    rf"""
    (?<![A-Za-z0-9])
    (?P<filter>{_FILTER_TOKEN})
    \s*>\s*
    (?P<limit>\d{{1,2}}\.\d{{1,3}})
    (?:.{{0,40}}?(?P<sigma>\d+(?:\.\d+)?)\s*[-–]?\s*sigma)?
    """,
    re.VERBOSE | re.IGNORECASE,
)

# "1.1 hr   VT_B   50*50 sec   > 23.6 mag": a table whose header is pipe-ruled
# but whose rows are laid out by eye, so neither the pipe parser nor a column
# split reaches them. The filter and its limit sit on one line with the exposure
# between, so the pair is read directly. The gap may not cross a comma, an "="
# or another filter's clause, which keeps this from pairing one row's band with
# the next one's limit.
_SPACED_UPPER_LIMIT_RE = re.compile(
    rf"""
    (?<![A-Za-z0-9])
    (?P<filter>{_FILTER_TOKEN})
    (?![A-Za-z])                       # "in" must not read as the i band
    (?P<gap>[^|\n<>=,;]{{1,40}}?)
    >\s*
    (?P<limit>\d{{1,2}}\.\d{{1,3}})
    """,
    re.VERBOSE,
)


# Space-separated detection, as written in fixed-width single-row tables and
# terse prose: "Rc     23.08 +/- 0.18", "r 19.5 ± 0.05". The mandatory +/- (or
# ±) error term after a whitespace-separated mag is a strong precision guard —
# it distinguishes a real magnitude measurement from incidental "<letter>
# <number>" pairs. Cousins (Rc, Ic) and primed-Sloan (r', rp) filters are
# accepted here and normalized to their base band. This intentionally does NOT
# parse multi-row tables (the documented regex/LLM boundary); it recovers the
# common single-detection line the column-split parser drops.
_SPACED_DETECTION_RE = re.compile(
    rf"""
    (?<![A-Za-z0-9])
    (?P<filter>{_FILTER_TOKEN})
    \s+
    (?P<mag>\d{{1,2}}\.\d{{1,3}})
    \s*(?:±|\+/-|\+/−)\s*
    (?P<err>\d+\.\d+)
    """,
    re.VERBOSE,
)


def normalize_filter(token: str) -> str:
    """Strip a Cousins 'c' suffix (Rc->R) or a prime marker (r'/rp->r)."""
    # HST filters are written either way round ("F125W", "m_f125W").
    if _HST_TOKEN_RE.fullmatch(token):
        return token.upper()
    if len(token) == 2 and token[0] in "UBVRI" and token[1] == "c":
        return token[0]
    if len(token) == 2 and token[0] in "ugriz" and token[1] in "p" + _PRIMES:
        return token[0]
    return token


_HST_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"[Ff]\d{3}[A-Za-z]{1,2}")


# Circulars that state their system say so plainly, and it overrides the filter
# convention: NIR is usually Vega, but "J = 19.07 mag (AB)" is not.
_STATED_AB_RE = re.compile(
    r"\(\s*AB\s*\)|\bAB\s+(?:mag(?:nitude)?s?|system|photometric)"
    r"|magnitudes?\s+(?:are\s+)?(?:given\s+|reported\s+|calibrated\s+)?in\s+"
    r"(?:the\s+)?AB\b",
    re.IGNORECASE,
)
_STATED_VEGA_RE = re.compile(
    r"\(\s*Vega\s*\)|\bVega\s+(?:mag(?:nitude)?s?|system|photometric)"
    r"|magnitudes?\s+(?:are\s+)?(?:given\s+|reported\s+|calibrated\s+)?in\s+"
    r"(?:the\s+)?Vega\b",
    re.IGNORECASE,
)


def _clause_before(text: str, at: int, window: int = 90) -> str:
    """Text back to the previous sentence break, so a clause cannot reach past it."""
    start = max(0, at - window)
    segment = text[start:at]
    for stop in (". ", "\n\n"):
        cut = segment.rfind(stop)
        if cut != -1:
            segment = segment[cut + len(stop) :]
    return segment


def stated_mag_system(text: str) -> MagSystem | None:
    """The system the text names, or None when it names neither or both.

    A circular aggregating several telescopes can quote both, and there is no
    way to tell here which row is which, so it defers to the filter convention.
    """
    ab = _STATED_AB_RE.search(text) is not None
    vega = _STATED_VEGA_RE.search(text) is not None
    if ab and not vega:
        return "AB"
    if vega and not ab:
        return "Vega"
    return None


def infer_mag_system(filter_name: str) -> MagSystem | None:
    """Heuristic AB/Vega inference based on filter name conventions."""
    if filter_name in _SLOAN:
        return "AB"
    if filter_name in _BESSEL or filter_name in _NIR:
        return "Vega"
    return None


# Canonical-bandpass crosswalk (sncosmo / SkyPortal vocabulary). The raw filter
# token is always kept on PhotometryExt.filter; this populates the sibling
# `bandpass` field so downstream consumers (e.g. SkyPortal/ICARE) get a
# normalized name. `clear`/`C` (unfiltered) have no canonical bandpass.
_BANDPASS_CROSSWALK: Final[dict[str, str]] = {
    # Sloan (AB)
    "u": "sdssu",
    "g": "sdssg",
    "r": "sdssr",
    "i": "sdssi",
    "z": "sdssz",
    "y": "ps1::y",
    # Bessel (Vega)
    "U": "bessellux",
    "B": "bessellb",
    "V": "bessellv",
    "R": "bessellr",
    "I": "besselli",
    # Cousins R/I, as the circulars write them.
    "Rc": "bessellr",
    "Ic": "besselli",
    # Swift/UVOT, which names its filters in lower case.
    "uvw1": "uvot::uvw1",
    "uvw2": "uvot::uvw2",
    "uvm2": "uvot::uvm2",
    "white": "uvot::white",
    # SVOM's Visible Telescope, whose blue and red channels SkyPortal defines.
    "VT_B": "svomvtb",
    "VT_R": "svomvtr",
    # HST, where sncosmo registers the bare name. F814W is deliberately absent:
    # it exists only as uvf814w (WFC3/UVIS), and ACS carries an F814W too, so the
    # bare name does not say which instrument took the measurement.
    "F555W": "f555w",
    "F606W": "f606w",
    "F775W": "f775w",
    "F850LP": "f850lp",
    "F110W": "f110w",
    "F125W": "f125w",
    "F160W": "f160w",
    # Unfiltered. "ps1::open" is the open-filter response, so it records that
    # no filter was used rather than asserting a band: another telescope's
    # optics differ, but the alternative is discarding the measurement.
    # W is MASTER's white light, which names no target system.
    "clear": "ps1::open",
    "unfiltered": "ps1::open",
    "C": "ps1::open",
    "W": "ps1::open",
    # AAVSO's CR and CV: clear light the observer has already reduced to an R
    # or V sequence, so the number is stated on that scale and belongs with it.
    # The unfiltered response is far wider than either, leaving a colour term
    # the observer absorbed and we cannot recover -- GCN 7657 reports CR=19.2
    # and R=19.5 for one source -- so treat these as R and V of lesser accuracy.
    "CR": "bessellr",
    "CV": "bessellv",
    # 2MASS / NIR (Vega)
    # sncosmo carries no NIR Y, so this approximates it with the PS1 y that
    # sits ~60 nm blueward. Revisit once a Y band lands upstream.
    "Y": "ps1::y",
    "J": "2massj",
    "H": "2massh",
    "K": "2massks",
    "Ks": "2massks",
}


# A filter name alone does not always name a band. Swift/UVOT's `v`, `b` and
# `u` are its own filters rather than Bessell's or Sloan's, and an instrument
# that observes in one band states the band nowhere: a Swift/XRT row says only
# "XRT". Both are settled by the telescope beside the filter.
_UVOT_BANDPASSES = {
    "v": "uvot::v",
    "b": "uvot::b",
    "u": "uvot::u",
    "w1": "uvot::uvw1",
    "w2": "uvot::uvw2",
    "m2": "uvot::uvm2",
    "uvw1": "uvot::uvw1",
    "uvw2": "uvot::uvw2",
    "uvm2": "uvot::uvm2",
    "white": "uvot::white",
    "white_fc": "uvot::white",
}

# Instruments with a single band, named as SkyPortal registers them. Keyed by a
# substring of the telescope as circulars write it.
_SINGLE_BAND_INSTRUMENTS = (
    ("swift/xrt", "swiftxrt"),
    ("swift xrt", "swiftxrt"),
    ("xrt", "swiftxrt"),
    ("nicer", "nicerxti"),
    ("ep-wxt", "epwxt"),
    ("ep/wxt", "epwxt"),
    ("wxt", "epwxt"),
    ("ep-fxt", "epfxt"),
    ("ep/fxt", "epfxt"),
    ("fxt", "epfxt"),
    ("svom/mxt", "svommxt"),
    ("mxt", "svommxt"),
    ("eclairs", "svomeclairs"),
    ("svom/grm", "svomgrm"),
    ("grm", "svomgrm"),
)

# SVOM's visible telescope has two, told apart by the filter.
_SVOM_VT_BANDPASSES = {"b": "svomvtb", "r": "svomvtr"}


def infer_bandpass(filter_name: str) -> str | None:
    """Map a recognized filter token to its canonical bandpass name, or None."""
    return _BANDPASS_CROSSWALK.get(filter_name)


def infer_bandpass_for(filter_name: str | None, telescope: str | None) -> str | None:
    """The bandpass a row states, reading the telescope where the filter is
    ambiguous or absent.

    The telescope is consulted first: `u` on Swift/UVOT is uvot::u, not sdssu,
    and the crosswalk cannot tell them apart.
    """
    scope = (telescope or "").lower()
    name = (filter_name or "").strip()

    if "uvot" in scope:
        band = _UVOT_BANDPASSES.get(name.lower())
        if band:
            return band
    if "svom" in scope and "vt" in scope:
        band = _SVOM_VT_BANDPASSES.get(name.lower())
        if band:
            return band
    for fragment, band in _SINGLE_BAND_INSTRUMENTS:
        if fragment in scope or fragment == name.lower():
            return band

    if not name:
        return None
    # A primed Sloan filter is the unprimed one: r' and r are the same band.
    return infer_bandpass(name) or infer_bandpass(name.rstrip("'\u2032"))


# Optical magnitudes run roughly 5 to 30; the deepest reported limits sit just
# under 30, so a larger number is something else wearing a filter name.
_MAG_MIN, _MAG_MAX = 5.0, 30.0


def _plausible_mag(filter_name: str, mag: float) -> bool:
    """Reject obvious non-photometric values (e.g., 'z = 1.61' for redshift).

    The lowercase Sloan filter 'z' overlaps with redshift notation, so z-band
    mags must additionally be > 10.
    """
    if not _MAG_MIN < mag < _MAG_MAX:
        return False
    return not (filter_name == "z" and mag < 10.0)


# Clauses describing a NON-transient object — a nearby/host galaxy, a reference or
# comparison star — can state magnitudes that are not the transient's (e.g. 44834's
# "a red galaxy with g = 21.69 ..."). Photometry inside such a clause is excluded.
_CONTAMINANT_RE = re.compile(
    r"red\s+galaxy|host\s+galaxy|nearby\s+galaxy|underlying\s+galaxy"
    r"|background\s+galaxy|foreground\s+galaxy"
    r"|reference\s+star|comparison\s+star|calibration\s+star|field\s+star|nearby\s+star",
    re.IGNORECASE,
)


# "GRB240618.80 (trigger No 740430582, 22h 48m 28.80s, +71d 41m 24.0s, R=74.88)
# errorbox" reports the radius of an error box. R is a length here, and 58 of
# these fall inside the plausible magnitude range, so no bound separates them
# from real photometry; the surrounding template is what identifies them.
_ERRORBOX_RE = re.compile(r"\(\s*trigger\s+No\b[^)]*\)\s*errorbox", re.IGNORECASE)


def _errorbox_ranges(text: str) -> list[tuple[int, int]]:
    """Char ranges of error-box declarations, whose R is a radius, not a band."""
    return [(m.start(), m.end()) for m in _ERRORBOX_RE.finditer(text)]


# Circulars link to image cutouts, and a query string reads like photometry:
# "dss_search?...&h=15.0&w=15.0&f=gif" offers w = 15.0, which is a width in
# arcmin. Nothing inside a URL is a measurement.
_URL_RE: Final[re.Pattern[str]] = re.compile(r"\b(?:https?|ftp)://\S+", re.IGNORECASE)


def _url_ranges(text: str) -> list[tuple[int, int]]:
    """Char ranges covered by URLs, whose parameters are not measurements."""
    return [(m.start(), m.end()) for m in _URL_RE.finditer(text)]


def _contaminant_ranges(text: str) -> list[tuple[int, int]]:
    """Char ranges of clauses about non-transient objects (galaxy / reference star).

    Each runs from the contaminant phrase to the end of its sentence, so
    magnitudes attributed to that object are dropped from the transient's photometry.
    A passage about a source the circular itself calls unrelated is one too:
    GCN 46400 measures r = 24.18 for such a source beside its own r > 25.0.
    """
    ranges: list[tuple[int, int]] = []
    for m in _CONTAMINANT_RE.finditer(text):
        end_match = re.search(r"\.(?:\s|$)", text[m.start() :])
        end = m.start() + end_match.end() if end_match else len(text)
        ranges.append((m.start(), end))
    return ranges + unrelated_spans(text)


def _in_ranges(pos: int, ranges: list[tuple[int, int]]) -> bool:
    return any(s <= pos < e for s, e in ranges)


# "our clear coadd images": an unfiltered token is itself the band, so it needs
# no following "band"/"filter" the way a lettered one does.
_UNFILTERED_CONTEXT_RE = re.compile(
    r"(?<![A-Za-z0-9])(?P<filter>" + "|".join(_UNFILTERED) + r")\s+"
    r"(?:co-?add|stack|combined|image|exposure|frame)\w*",
    re.IGNORECASE,
)


def _context_filter(text: str, pos: int, window: int = 400) -> str | None:
    """The band named most recently before `pos`, for a limit that names none."""
    start = max(0, pos - window)
    matches = list(_BAND_CONTEXT_RE.finditer(text, start, pos))
    matches += list(_UNFILTERED_CONTEXT_RE.finditer(text, start, pos))
    for match in sorted(matches, key=lambda m: m.start(), reverse=True):
        raw = match.group("filter")
        if raw.lower() in _UNFILTERED:
            return raw.lower()
        name = raw if raw in _KNOWN_FILTERS else normalize_filter(raw)
        if name in _KNOWN_FILTERS:
            return name
    return None


def parse_single_mags(text: str) -> list[PhotometryExt]:
    """Extract single-row magnitude mentions ('r = 18.42 ± 0.05', 'R > 22.5')."""
    return [p for p, _ in parse_single_mags_with_spans(text)]


def parse_single_mags_with_spans(text: str) -> list[tuple[PhotometryExt, Span]]:
    """Same as parse_single_mags, plus per-row Spans into the source text."""
    rows: list[tuple[PhotometryExt, Span]] = []
    consumed: list[tuple[int, int]] = []  # char ranges already claimed
    # non-transient (galaxy / ref-star) clauses, and error-box radii
    excluded = _contaminant_ranges(text) + _errorbox_ranges(text) + _url_ranges(text)

    for match in _DETECTION_RE.finditer(text):
        raw = match.group("filter")
        # Rc stays Rc; r' and rp fold to r. Checking the raw token first keeps a
        # Cousins band distinguishable from its Johnson counterpart.
        filter_name = raw if raw in _KNOWN_FILTERS else normalize_filter(raw)
        if filter_name not in _KNOWN_FILTERS:
            continue
        if _in_ranges(match.start(), excluded):
            continue
        mag = float(match.group("mag"))
        if not _plausible_mag(filter_name, mag):
            continue
        err = float(match.group("err")) if match.group("err") else None
        limit_clause = _LIMIT_CLAUSE_RE.search(_clause_before(text, match.start()))
        consumed.append((match.start(), match.end()))
        rows.append(
            (
                PhotometryExt(
                    filter=filter_name,
                    mag=None if limit_clause else mag,
                    mag_error=None if limit_clause else err,
                    limiting_mag=mag if limit_clause else None,
                    limiting_mag_sigma=(
                        float(limit_clause.group("sigma"))
                        if limit_clause and limit_clause.group("sigma")
                        else None
                    ),
                    mag_system=infer_mag_system(filter_name),
                    bandpass=infer_bandpass(filter_name),
                ),
                Span(start=match.start(), end=match.end(), snippet=match.group(0)),
            )
        )

    # Space-separated form ("Rc  23.08 +/- 0.18"). Skip ranges already matched
    # by the '=' form above so a value isn't double-counted.
    for match in _SPACED_DETECTION_RE.finditer(text):
        if any(s < match.end() and match.start() < e for s, e in consumed):
            continue
        if _in_ranges(match.start(), excluded):
            continue
        base = normalize_filter(match.group("filter"))
        if base not in _KNOWN_FILTERS:
            continue
        mag = float(match.group("mag"))
        if not _plausible_mag(base, mag):
            continue
        rows.append(
            (
                PhotometryExt(
                    filter=base,
                    mag=mag,
                    mag_error=float(match.group("err")),
                    mag_system=infer_mag_system(base),
                    bandpass=infer_bandpass(base),
                ),
                Span(start=match.start(), end=match.end(), snippet=match.group(0)),
            )
        )

    # Band-before-value prose ("an r'-band magnitude of 22.1 +/- 0.1").
    for match in _BAND_PROSE_RE.finditer(text):
        if any(s < match.end() and match.start() < e for s, e in consumed):
            continue
        if _in_ranges(match.start(), excluded):
            continue
        raw = match.group("filter")
        filter_name = raw if raw in _KNOWN_FILTERS else normalize_filter(raw)
        if filter_name not in _KNOWN_FILTERS:
            continue
        mag = float(match.group("mag"))
        if not _plausible_mag(filter_name, mag):
            continue
        err = float(match.group("err")) if match.group("err") else None
        limit_clause = _LIMIT_CLAUSE_RE.search(_clause_before(text, match.start()))
        consumed.append((match.start(), match.end()))
        rows.append(
            (
                PhotometryExt(
                    filter=filter_name,
                    mag=None if limit_clause else mag,
                    mag_error=None if limit_clause else err,
                    limiting_mag=mag if limit_clause else None,
                    limiting_mag_sigma=(
                        float(limit_clause.group("sigma"))
                        if limit_clause and limit_clause.group("sigma")
                        else None
                    ),
                    is_detection=not limit_clause,
                    mag_system=infer_mag_system(filter_name),
                    bandpass=infer_bandpass(filter_name),
                ),
                Span(start=match.start(), end=match.end(), snippet=match.group(0)),
            )
        )

    # The direct "R > 21.3" form first, so a row it already covers is not also
    # read by the spaced pattern and counted twice.
    claimed: list[tuple[int, int]] = []
    for match in _UPPER_LIMIT_RE.finditer(text):
        claimed.append((match.start(), match.end()))
        raw = match.group("filter")
        # Rc stays Rc; r' and rp fold to r. Checking the raw token first keeps a
        # Cousins band distinguishable from its Johnson counterpart.
        filter_name = raw if raw in _KNOWN_FILTERS else normalize_filter(raw)
        if filter_name not in _KNOWN_FILTERS:
            continue
        if _in_ranges(match.start(), excluded):
            continue
        limit = float(match.group("limit"))
        sigma = float(match.group("sigma")) if match.group("sigma") else None
        rows.append(
            (
                PhotometryExt(
                    filter=filter_name,
                    limiting_mag=limit,
                    limiting_mag_sigma=sigma,
                    mag_system=infer_mag_system(filter_name),
                    bandpass=infer_bandpass(filter_name),
                ),
                Span(start=match.start(), end=match.end(), snippet=match.group(0)),
            )
        )

    # Limits stated without a filter beside them, the band taken from context.
    claimed = [(span.start, span.end) for _, span in rows]
    for match in _LIMITING_MAG_RE.finditer(text):
        if _in_ranges(match.start(), excluded) or _in_ranges(match.start(), claimed):
            continue
        filter_name = _context_filter(text, match.start())
        if filter_name is None:
            continue
        limit = float(match.group("limit"))
        if not _plausible_mag(filter_name, limit):
            continue
        stated_sigma = match.group("sigma") or match.group("sigma_after")
        claimed.append((match.start(), match.end()))
        rows.append(
            (
                PhotometryExt(
                    filter=filter_name,
                    limiting_mag=limit,
                    limiting_mag_sigma=float(stated_sigma) if stated_sigma else None,
                    is_detection=False,
                    mag_system=infer_mag_system(filter_name),
                    bandpass=infer_bandpass(filter_name),
                ),
                Span(start=match.start(), end=match.end(), snippet=match.group(0)),
            )
        )

    for match in _BARE_LIMIT_RE.finditer(text):
        if _in_ranges(match.start(), excluded) or _in_ranges(match.start(), claimed):
            continue
        filter_name = _context_filter(text, match.start())
        if filter_name is None:
            continue
        limit = float(match.group("limit"))
        if not _plausible_mag(filter_name, limit):
            continue
        stated_sigma = match.group("sigma") or match.group("sigma_after")
        rows.append(
            (
                PhotometryExt(
                    filter=filter_name,
                    limiting_mag=limit,
                    limiting_mag_sigma=float(stated_sigma) if stated_sigma else None,
                    is_detection=False,
                    mag_system=infer_mag_system(filter_name),
                    bandpass=infer_bandpass(filter_name),
                ),
                Span(start=match.start(), end=match.end(), snippet=match.group(0)),
            )
        )

    for match in _SPACED_UPPER_LIMIT_RE.finditer(text):
        if _in_ranges(match.start(), excluded) or _in_ranges(match.start(), claimed):
            continue
        raw = match.group("filter")
        filter_name = raw if raw in _KNOWN_FILTERS else normalize_filter(raw)
        if filter_name not in _KNOWN_FILTERS:
            continue
        limit = float(match.group("limit"))
        if not _plausible_mag(filter_name, limit):
            continue
        rows.append(
            (
                PhotometryExt(
                    filter=filter_name,
                    limiting_mag=limit,
                    # These tables state their sigma in the header, not the row,
                    # so the row on its own does not say.
                    limiting_mag_sigma=None,
                    mag_system=infer_mag_system(filter_name),
                    bandpass=infer_bandpass(filter_name),
                ),
                Span(start=match.start(), end=match.end(), snippet=match.group(0)),
            )
        )

    return rows


# ---- Multi-row table detector ----

_COLUMN_SPLIT_RE = re.compile(r"\s{2,}|\t")
_HEADER_KEYWORDS = {
    "date",
    "mjd",
    "epoch",
    "filter",
    "band",
    "mag",
    "magnitude",
    "err",
    "error",
    "exp",
    "exptime",
    "exposure",
}


def _looks_like_header(line: str) -> bool:
    """Cheap heuristic: line is a header if it contains 2+ table keywords."""
    tokens = {_header_word(token) for token in _COLUMN_SPLIT_RE.split(line)}
    return len(tokens & _HEADER_KEYWORDS) >= 2


def _looks_like_table_row(line: str, expected_columns: int) -> bool:
    """A data row has roughly the expected number of fields and at least one numeric."""
    fields = [f for f in _COLUMN_SPLIT_RE.split(line.strip()) if f]
    if not (expected_columns - 1 <= len(fields) <= expected_columns + 1):
        return False
    return any(re.search(r"\d", f) for f in fields)


# A rule drawn under a header: "-----", "=====", "_____".
_RULE_RE = re.compile(r"^\s*[-=_]{3,}\s*$")


_ERR_WORDS = frozenset({"err", "err.", "error", "magerr", "merr", "uncertainty"})


def _strip_word(word: str) -> str:
    return word.strip(":.,()[]").lower()


def _header_word(field: str) -> str:
    """The word a header cell is named by: "Mag. (AB)" -> "mag", "MJD (mid)" -> "mjd".

    A cell often carries a unit or qualifier after the name, and matching the
    whole cell leaves the column unclassified and its values dropped.
    """
    first = field.strip().split()[0] if field.strip() else ""
    return _strip_word(first)


def _classify_columns(header_line: str) -> dict[int, str]:
    """Return a dict mapping column index -> semantic role (filter, mag, err, ...).

    A cell is named by its first word, stripped of the punctuation headers carry
    ("Err\\n", "mag.", "Filter:", "Mag. (AB)"); matching the whole cell leaves the
    column unclassified and its values silently dropped.
    """
    fields = [f for f in _COLUMN_SPLIT_RE.split(header_line) if f]
    classification: dict[int, str] = {}
    for i, field in enumerate(fields):
        # An uncertainty keyword anywhere in the cell settles it: "Mag err" names
        # the error column, not a second magnitude one.
        if _ERR_WORDS & {_strip_word(w) for w in field.split()}:
            classification[i] = "mag_error"
            continue
        token = _header_word(field)
        if token in classification.values():
            continue  # "Mag" then "Mag. Range": the first column carrying a role owns it
        if token in {"filter", "band"}:
            classification[i] = "filter"
        elif token in {"mag", "magnitude"}:
            classification[i] = "mag"
        elif token in {"date", "mjd", "epoch"} or re.search(r"\bUTC?\b", field):
            # "Mid-time (UT)" (GCN 45966): each row's own clock time. A cell
            # that turns out to hold an offset instead reads as no date.
            classification[i] = "date"
        elif token in {"exp", "exptime", "exposure"}:
            classification[i] = "exposure"
    return classification


# ---- Markdown / pipe-delimited tables ----
#
# "| Tmid-T0 (h) | Filter | Mag (AB) |" — common in modern circulars (GRANDMA,
# GOTO, LAST, ICARE style). Columns split on "|"; the "| --- | --- |" separator
# row is skipped. Time columns are an absolute UT datetime OR a relative offset
# (Tmid-T0 / t-t0 / TGRB, in hours) resolved against a supplied trigger time.
# Mag cells carry "X +/- Y" and optionally "(... limit: Z)".

_PIPE_MAG_RE = re.compile(r"(?P<mag>\d{1,2}\.\d{1,4})\s*(?:±|\+/-|\+/−)\s*(?P<err>\d+\.\d+)")
_PIPE_LIMIT_RE = re.compile(r"limit[:\s]*(?P<lim>\d{1,2}\.\d{1,4})", re.IGNORECASE)


def _pipe_cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _is_separator_row(cells: list[str]) -> bool:
    return all(re.fullmatch(r"[-:\s]*", c) for c in cells)


def _classify_pipe_columns(cells: list[str]) -> dict[int, str]:
    roles: dict[int, str] = {}
    for i, tok in enumerate(cells):
        t = tok.lower()
        if "filter" in t or t == "band":
            roles[i] = "filter"
        elif re.search(r"mag[\s_.-]*err|(?<![a-z])err", t):
            # Checked BEFORE "mag": a "MagErr" column would otherwise classify as
            # a second mag column and overwrite the real one (ZTF/GROWTH template).
            # "_" is a word character, so the separator set is spelt out rather
            # than left to \b, which never fires inside "mag_err".
            roles[i] = "mag_err"
        elif re.search(r"\blim(?:it|iting)?\b|maglim", t):
            roles[i] = "limit"
        elif "mag" in t:  # mag / magnitude / abmag / mag (ab)
            roles[i] = "mag"
        elif re.search(r"\bra\b", t):
            roles[i] = "ra"
        elif re.search(r"\bdec\b", t):
            roles[i] = "dec"
        elif "name" in t and not re.search(r"telescope|instrument|observatory|facility", t):
            # The IAU designation is the object's name; a survey's internal one
            # is an alias for it, so the two columns are kept apart.
            roles[i] = "iau_name" if re.search(r"\biau\b|\btns\b", t) else "name"
        elif re.fullmatch(r"m?jd(\s*[\(\[].*)?", t):
            # A bare number rather than a written date: Swope heads it JD, the
            # Kinder tables MJD. Which of the two it is comes from the value.
            roles[i] = "numeric_epoch"
        elif re.search(r"t0|tgrb|t-t|tmid", t) and re.search(r"h\b|hour|hr", t):
            roles[i] = "rel_hours"
        elif re.search(r"mid[\s_.-]*time", t) and not re.search(r"date|\butc?\b", t):
            # "mid-time (t-T0)", "mid time after T0 (s)": an offset from the
            # trigger, with its unit in the header or in each cell. A mid-time
            # headed in UT is a clock time and stays absolute.
            roles[i] = "rel_mid"
        elif (
            re.search(r"\bstart", t)
            and _header_unit(tok) is not None
            and not re.search(r"date|(?<![a-z])utc?(?![a-z])|jd", t)
        ):
            # "start time (min)" (GCN 45575): each exposure's start, counted from
            # T0 in the unit the header gives. Read like a mid-time: an
            # exposure's start dates it as well as a prose "began at" does.
            roles[i] = "rel_mid"
        elif re.search(r"mid-?time|date|\but\b|utc", t):
            roles[i] = "abs_time"
    return roles


# "(s)", "[min]", "(hr)": the unit a header gives a column of bare numbers.
# SVOM/VT writes it as a bare last word, "MidTime min" (GCN 40170).
_HEADER_UNIT_RE = re.compile(
    r"[(\[]\s*(s|secs?|seconds?|min|mins|minutes?|h|hrs?|hours?|d|days?)\s*[)\]]"
    r"|(?<=[a-z])\s+(s|secs?|seconds?|min|mins|minutes?|h|hrs?|hours?|d|days?)\s*$",
    re.IGNORECASE,
)
# "9.73 min", "263 sec", "5.242 hour", or a bare number in a column whose
# header names the unit.
_OFFSET_CELL_RE = re.compile(
    r"\s*(?P<value>\d+(?:\.\d+)?)\s*"
    r"(?P<unit>s|secs?|seconds?|min|mins|minutes?|h|hrs?|hours?|d|days?)?\s*",
    re.IGNORECASE,
)


def _header_unit(cell: str) -> str | None:
    """The time unit a header cell states, as epoch_from_offset spells it."""
    m = _HEADER_UNIT_RE.search(cell.strip())
    return (m.group(1) or m.group(2))[0].lower() if m else None


def _offset_epoch(
    cell: str, header_unit: str | None, trigger_time: datetime | None
) -> tuple[float, str] | None:
    """T0 plus the offset a relative time cell states, when T0 and a unit are known."""
    m = _OFFSET_CELL_RE.fullmatch(cell)
    if trigger_time is None or m is None:
        return None
    unit = m.group("unit")[0].lower() if m.group("unit") else header_unit
    if unit is None:
        return None
    return epoch_from_offset(trigger_time, float(m.group("value")), unit)


# "VT_B mag(AB)", "r-band mag", "Vmag": a column holding one band's magnitudes,
# in a wide table that gives each band its own column instead of a filter
# column. The band is whatever the header names before "mag".
_BAND_MAG_HEADER_RE = re.compile(
    r"(?P<band>[^\s*|]+?)[\s_-]*(?:band[\s_-]*)?mag(?:nitude)?s?\b(?P<rest>.*)",
    re.IGNORECASE,
)


def _band_mag_columns(cells: list[str]) -> dict[int, tuple[str, MagSystem | None]]:
    """Columns that each hold one band's magnitudes: index -> (filter, stated system)."""
    columns: dict[int, tuple[str, MagSystem | None]] = {}
    for i, cell in enumerate(cells):
        m = _BAND_MAG_HEADER_RE.fullmatch(cell.strip().strip("*").strip())
        if m is None:
            continue
        band = normalize_filter(m.group("band"))
        if band not in _KNOWN_FILTERS:
            continue
        rest = m.group("rest")
        system: MagSystem | None = (
            "AB"
            if re.search(r"\bAB\b", rest)
            else "Vega"
            if re.search(r"\bVega\b", rest, re.I)
            else None
        )
        columns[i] = (band, system)
    return columns


# "+----+" / "+===+" frame lines of ASCII-boxed tables (no "|" in them), which
# would otherwise terminate the data-row scan before the first row is reached.
_PIPE_FRAME_RE = re.compile(r"^\s*\+[-=+\s]*\+?\s*$")


def _decimal_degrees(cell: str | None) -> float | None:
    """A coordinate cell as decimal degrees, or None when it is not one."""
    if not cell:
        return None
    m = re.fullmatch(r"([+-]?\d{1,3}(?:\.\d+)?)", cell.strip())
    return float(m.group(1)) if m else None


# A Julian Date is about 2.4 million; a Modified one is five figures. Nothing
# observed sits anywhere near between, so the number says which it is and a
# mislabelled header cannot put an observation 2.4 million days out.
_MJD_RANGE = (40000.0, 80000.0)  # 1968 to 2065
_JD_RANGE = (2440000.0, 2480000.0)


def _epoch_from_number(cell: str | None) -> tuple[float, str] | None:
    """(obs_mjd, obs_time) from a bare JD or MJD cell, or None.

    A Modified date is passed through as it stands; epoch_from_absolute already
    reads one. A Julian date is shifted onto the same scale first.
    """
    m = re.search(r"\d{4,7}(?:\.\d+)?", cell or "")
    if not m:
        return None
    value = float(m.group())
    if _JD_RANGE[0] <= value <= _JD_RANGE[1]:
        value -= 2400000.5
    elif not (_MJD_RANGE[0] <= value <= _MJD_RANGE[1]):
        return None
    return epoch_from_absolute(f"{value:.6f}")


@dataclass(frozen=True)
class _TableClock:
    """What a pipe table's rows are timed with."""

    trigger_time: datetime | None = None
    # The unit a relative mid-time column's header gives its bare numbers.
    rel_unit: str | None = None
    # The column stating each row's exposure ("6x70 s", "15"), and its header's unit.
    exposure_col: int | None = None
    exposure_unit: str | None = None
    # T0 is stated twice over: outright, and implied by an exposure time given
    # with its offset from it.
    corroborated: bool = False


# "6x70 s", "33*70", "20x20s", "15": a row's total exposure, frames times length.
_EXPOSURE_CELL_RE = re.compile(
    r"(?:(?P<frames>\d+)\s*[x\u00d7*]\s*)?(?P<length>\d+(?:\.\d+)?)\s*"
    r"(?P<unit>s|secs?|seconds?|min|mins|minutes?|h|hrs?|hours?)?\b",
    re.IGNORECASE,
)
_EXPOSURE_HEADER_RE = re.compile(r"\bexp(?:osure|time|\.|\b)", re.IGNORECASE)
_SECONDS_PER_UNIT: Final[dict[str, float]] = {"s": 1.0, "m": 60.0, "h": 3600.0}
# Without a stated exposure, an offset and an absolute time this far apart are
# not one exposure's start and middle.
_UNKNOWN_EXPOSURE_SECONDS = 3600.0
# Rounding in the two columns: an offset given to 0.01 h is 18 s either way.
_EPOCH_ROUNDING_SECONDS = 60.0
# A table date at least this far from a corroborated T0 plus the row's own
# offset is a slip of the date, not a different reference time.
_DATE_SLIP_DAYS = 1.0
# How closely two statements of T0 must agree to corroborate it.
_T0_AGREEMENT_DAYS = 5.0 / 86400.0


def _exposure_seconds(cell: str | None, header_unit: str | None) -> float | None:
    """A row's total exposure in seconds, from its exposure cell."""
    m = _EXPOSURE_CELL_RE.search(cell or "")
    if m is None:
        return None
    unit = (m.group("unit") or header_unit or "s")[0].lower()
    frames = int(m.group("frames")) if m.group("frames") else 1
    return frames * float(m.group("length")) * _SECONDS_PER_UNIT.get(unit, 1.0)


def _pipe_row_epoch(by: dict[str, str], clock: _TableClock) -> tuple[float, str] | None:
    """A pipe row's epoch from whichever time column it has.

    A relative mid-time is the measurement's own epoch, where an absolute
    column is as often the exposure's start, so it is preferred when T0 is
    known -- unless the two are further apart than the exposure (an hour when
    none is stated), which says T0 is not the one these offsets count from, and
    the absolute time is kept. Not when the circular states T0 twice over and
    the absolute time is a day or more off it: GCN 43189's "2025-10-13T17:44:04"
    for an exposure 7.5 min after a T0 of 2025-12-22T17:05:46, which "began
    observing the field at 2025-12-22T17:10:47, 300.27 seconds after T0"
    confirms. A mid-time column holding clock times is read as one; hours from
    T0 are the last resort.
    """
    absolute = None
    for role in ("abs_time", "rel_mid"):
        if by.get(role) and (absolute := epoch_from_absolute(by[role])) is not None:
            break
    if absolute is None and by.get("numeric_epoch"):
        absolute = _epoch_from_number(by["numeric_epoch"])
    if by.get("rel_mid"):
        mid = _offset_epoch(by["rel_mid"], clock.rel_unit, clock.trigger_time)
        if mid is not None:
            if absolute is None:
                return mid
            exposure = _exposure_seconds(by.get("exposure"), clock.exposure_unit)
            tolerance = (exposure or _UNKNOWN_EXPOSURE_SECONDS) + _EPOCH_ROUNDING_SECONDS
            apart = abs(mid[0] - absolute[0])
            if apart * 86400.0 <= tolerance or (clock.corroborated and apart >= _DATE_SLIP_DAYS):
                return mid
    if absolute is not None:
        return absolute
    if by.get("rel_hours") and clock.trigger_time is not None:
        num = re.search(r"[-+]?\d+(?:\.\d+)?", by["rel_hours"])
        if num:
            return epoch_from_offset(clock.trigger_time, float(num.group()), "h")
    return None


def _row_times(cells: list[str], roles: dict[int, str], clock: _TableClock) -> dict[str, str]:
    """A row's cells by role, with its exposure cell alongside when the table has one."""
    by = {role: cells[idx] for idx, role in roles.items() if idx < len(cells)}
    if clock.exposure_col is not None and clock.exposure_col < len(cells):
        by["exposure"] = cells[clock.exposure_col]
    return by


def _parse_wide_row(
    cells: list[str],
    roles: dict[int, str],
    bands: dict[int, tuple[str, MagSystem | None]],
    clock: _TableClock,
) -> list[PhotometryExt]:
    """One row per band column of a wide table line, all at the line's epoch."""
    epoch = _pipe_row_epoch(_row_times(cells, roles, clock), clock)
    rows: list[PhotometryExt] = []
    for idx, (band, system) in bands.items():
        if idx >= len(cells):
            continue
        # Some circulars arrive with the plus-minus sign lost to U+FFFD, and
        # some type it "+/" with the minus dropped ("17.51 +/0.01").
        cell = re.sub(r"\+/(?![-\u2212])", "\u00b1", cells[idx].replace("\ufffd", "\u00b1"))
        parsed = _parse_mag_cell(cell)
        if parsed is None:
            continue
        mag, err, limit = parsed
        if any(v is not None and not _plausible_mag(band, v) for v in (mag, limit)):
            continue
        rows.append(
            PhotometryExt(
                filter=band,
                mag=mag,
                mag_error=err,
                limiting_mag=limit,
                mag_system=system or infer_mag_system(band),
                bandpass=infer_bandpass(band),
                obs_mjd=epoch[0] if epoch else None,
                obs_time=epoch[1] if epoch else None,
            )
        )
    return rows


def _parse_pipe_row(
    cells: list[str],
    roles: dict[int, str],
    clock: _TableClock,
    prose_filter: str | None = None,
) -> PhotometryExt | None:
    by = {role: cells[idx] for idx, role in roles.items() if idx < len(cells)}
    m = _PIPE_MAG_RE.search(by.get("mag", ""))
    mag = float(m.group("mag")) if m else None
    err = float(m.group("err")) if m else None
    if mag is None:
        # Bare magnitude cell ("19.78") — the error lives in its own MagErr column.
        bare = re.fullmatch(r"(\d{1,2}\.\d{1,4})", by.get("mag", "").strip())
        if bare:
            mag = float(bare.group(1))
    if err is None and by.get("mag_err"):
        err_m = re.search(r"\d+(?:\.\d+)?", by["mag_err"])
        if err_m:
            err = float(err_m.group())
    lim_m = _PIPE_LIMIT_RE.search(by.get("mag", ""))
    limit = float(lim_m.group("lim")) if lim_m else None
    if limit is None:
        # "> 24.3": a table states a non-detection as an inequality rather than
        # spelling out the word the cell pattern above looks for.
        bound = re.fullmatch(r"[><]\s*(\d{1,2}\.\d{1,4})", by.get("mag", "").strip())
        if bound:
            limit = float(bound.group(1))
    if limit is None:
        stated = re.fullmatch(r"[~><]?\s*(\d{1,2}\.\d{1,4})", by.get("limit", "").strip())
        if stated:
            limit = float(stated.group(1))
    if mag is None and limit is None:
        return None

    # A table listing several candidates gives each row its own object; without
    # carrying that, two candidates' magnitudes would land on one light curve.
    # A row may carry both an internal and an IAU designation, in separate
    # columns, and either may be blank. The IAU name is the object's; a survey's
    # internal name becomes an alias for it, and stands in when there is no IAU
    # name yet, which is common for a fresh candidate.
    def _named(role: str) -> list[str]:
        return [
            cells[idx].strip()
            for idx in sorted(roles)
            if roles[idx] == role and idx < len(cells) and cells[idx].strip()
        ]

    iau, internal = _named("iau_name"), _named("name")
    named = iau + internal
    object_name: str | None = named[0] if named else None
    object_aliases = [n for n in named if n != object_name]
    row_ra = _decimal_degrees(by.get("ra"))
    row_dec = _decimal_degrees(by.get("dec"))
    # Filter: "Rc (Vega)" -> "Rc" -> R. Require a recognized, mappable filter.
    # A candidate table names no band per row -- it states one in prose for the
    # whole circular -- so that is accepted in place of a column.
    raw = by.get("filter")
    base = normalize_filter(re.split(r"[ (]", raw.strip())[0]) if raw else None
    if base is None and prose_filter is not None:
        base = prose_filter
    if base is None or base not in _KNOWN_FILTERS:
        return None
    # A wide table repeating filter/mag/error per band can have its mag column
    # misread, so hold a pipe row to the same plausibility the prose parsers use.
    for value in (mag, limit):
        if value is not None and not _plausible_mag(base, value):
            return None
    ep = _pipe_row_epoch(_row_times(cells, roles, clock), clock)
    obs_mjd, obs_time = ep if ep is not None else (None, None)
    return PhotometryExt(
        filter=base,
        mag=mag,
        mag_error=err,
        limiting_mag=limit,
        mag_system=infer_mag_system(base),
        bandpass=infer_bandpass(base),
        obs_mjd=obs_mjd,
        obs_time=obs_time,
        object_name=object_name,
        object_aliases=object_aliases,
        ra=row_ra,
        dec=row_dec,
    )


def parse_pipe_table_with_spans(
    text: str, trigger_time: datetime | None = None
) -> list[tuple[PhotometryExt, Span]]:
    """Parse pipe-delimited magnitude tables. Per-row Spans; relative times use T0.

    T0 is the caller's trigger time, else the one the circular itself states,
    which is how a feed that is never handed a trigger time can still place a
    table of offsets. A T0 read from the prose is dropped for a table when it
    would put every one of its exposures before the first exposure time the
    circular states ahead of the table. A wide table, one magnitude column per
    band, gives one row per band column of each line.
    """
    rows: list[tuple[PhotometryExt, Span]] = []
    t0: list[datetime | None] = []

    def trigger() -> datetime | None:
        # Read from the prose only when a table needs it.
        if not t0:
            t0.append(trigger_time if trigger_time is not None else stated_trigger_time(text))
        return t0[0]

    def table_rows(
        start: int,
        end: int,
        roles: dict[int, str],
        bands: dict[int, tuple[str, MagSystem | None]],
        clock: _TableClock,
    ) -> list[tuple[PhotometryExt, Span]]:
        out: list[tuple[PhotometryExt, Span]] = []
        for j in range(start, end):
            # Blank lines and ASCII box frames sit inside a table without "|".
            if "|" not in lines[j]:
                continue
            cells = _pipe_cells(lines[j])
            if _is_separator_row(cells):
                continue
            if bands:
                parsed = _parse_wide_row(cells, roles, bands, clock)
            else:
                one = _parse_pipe_row(cells, roles, clock, prose_filter)
                parsed = [one] if one is not None else []
            row_text = lines[j].rstrip("\r\n")
            span = Span(start=offsets[j], end=offsets[j] + len(row_text), snippet=row_text)
            out.extend((row, span) for row in parsed)
        return out

    # A candidate table names no band per row; the circular states one in prose.
    prose_filter = _context_filter(text, len(text), window=len(text))
    lines = text.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    i = 0
    while i < len(lines):
        if "|" not in lines[i]:
            i += 1
            continue
        header = _pipe_cells(lines[i])
        roles = _classify_pipe_columns(header)
        # Header needs a mag or limit column plus at least one more recognized column
        # (filter / time) — guards against a stray prose line with a "|".
        if not {"mag", "limit"} & set(roles.values()) or len(roles) < 2:
            i += 1
            continue
        bands = {} if "filter" in roles.values() else _band_mag_columns(header)
        rel_unit = next((_header_unit(header[k]) for k, r in roles.items() if r == "rel_mid"), None)
        relative = bool({"rel_mid", "rel_hours"} & set(roles.values()))
        exposure_col = next(
            (
                k
                for k, cell in enumerate(header)
                if k not in roles and _EXPOSURE_HEADER_RE.search(cell)
            ),
            None,
        )
        t0_here = trigger() if relative else trigger_time
        clock = _TableClock(
            trigger_time=t0_here,
            rel_unit=rel_unit,
            exposure_col=exposure_col,
            exposure_unit=_header_unit(header[exposure_col]) if exposure_col is not None else None,
            corroborated=relative and _corroborated(text, t0_here),
        )
        j = i + 1
        while j < len(lines):
            if not lines[j].strip():
                # Some templates space their rows out. A blank run only ends the
                # table when nothing table-shaped follows it.
                k = j
                while k < len(lines) and not lines[k].strip():
                    k += 1
                if k < len(lines) and ("|" in lines[k] or _PIPE_FRAME_RE.match(lines[k])):
                    j = k
                    continue
                break
            if "|" not in lines[j] and not _PIPE_FRAME_RE.match(lines[j]):
                break
            j += 1
        table = table_rows(i + 1, j, roles, bands, clock)
        if relative and trigger_time is None and clock.trigger_time is not None:
            untied = table_rows(i + 1, j, roles, bands, replace(clock, trigger_time=None))
            if _offsets_precede_the_observations(
                text, offsets[i], clock.trigger_time, table, untied
            ):
                table = untied
        rows.extend(table)
        i = max(j, i + 1)
    return rows


def _corroborated(text: str, trigger_time: datetime | None) -> bool:
    """Whether the circular states this T0 twice: outright and through an offset from it."""
    t0 = epoch_from_offset(trigger_time, 0.0, "s") if trigger_time is not None else None
    if t0 is None:
        return False
    agreeing = [t for t in stated_trigger_epochs(text) if abs(t - t0[0]) <= _T0_AGREEMENT_DAYS]
    return len(agreeing) >= 2


# Slack for rounding between a stated start and a table's offsets from T0.
_START_SLACK_DAYS = 10.0 / 1440.0


def _offsets_precede_the_observations(
    text: str,
    table_start: int,
    trigger_time: datetime,
    timed: list[tuple[PhotometryExt, Span]],
    untied: list[tuple[PhotometryExt, Span]],
) -> bool:
    """Whether T0 puts every exposure it times before the first one stated ahead of the table.

    `timed` is the table read with T0 and `untied` the same table read without
    it, so the rows whose epochs differ are the ones T0 placed. GCN 44828 read
    "up to 2026-06-01 20:46:47 UTC (T0-T = 3d)" as T0 and put four detections
    three days before "The first epoch began at 2026-06-04 20:35:04 UTC". Only
    offsets after T0 count: a pre-trigger row is meant to precede the rest.

    Only an exposure time stated before the table (at `table_start`) counts.
    The prose leading up to a table describes the observations it lists; what
    follows it is as often a later epoch or a spectrum ("observed again by the
    NOT starting at ..."), which a correct T0 puts every row before too, and
    comparing with that dropped the T0 and collapsed the rows onto it.
    """
    t0 = epoch_from_offset(trigger_time, 0.0, "s")
    if t0 is None or len(timed) != len(untied):
        return False
    placed = [
        a.obs_mjd
        for (a, _), (b, _) in zip(timed, untied, strict=True)
        if a.obs_mjd is not None and a.obs_mjd != b.obs_mjd and a.obs_mjd >= t0[0]
    ]
    if not placed:
        return False
    stated = [
        pair[0]
        for pos, pair in stated_epochs(text)
        if pos < table_start and not is_date_only(pair[1]) and pair[0] >= t0[0] - _START_SLACK_DAYS
    ]
    return bool(stated) and max(placed) < min(stated) - _START_SLACK_DAYS


_REGION_CENTRE_HEADER_RE = re.compile(r"\bcent(?:er|re)\b", re.IGNORECASE)


def parse_pipe_candidate_with_span(text: str) -> tuple[list[str], float, float, Span] | None:
    """Counterpart designation + decimal-degree position from a candidate table.

    The ZTF/GROWTH follow-up template announces a counterpart candidate as a
    pipe table with Name / RA (deg) / DEC (deg) / Filter / Mag columns (e.g.
    GCN 45198). Returns (names, ra, dec, span-of-row) ONLY when the table has
    exactly one data row: a single named candidate is a claimed counterpart,
    while a multi-row list is a survey product that must not become one source
    (same convention as the labeling spec's wide-field-search rule).
    """
    lines = text.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    i = 0
    while i < len(lines):
        if "|" not in lines[i]:
            i += 1
            continue
        header = _pipe_cells(lines[i])
        roles = _classify_pipe_columns(header)
        vals = set(roles.values())
        # "Annulus Center RA" heads where a region is centred, not where an
        # object is: GCN 42019's IPN annulus has a radius of 113 degrees.
        centred = any(
            role in ("ra", "dec") and _REGION_CENTRE_HEADER_RE.search(header[idx])
            for idx, role in roles.items()
        )
        if not ({"ra", "dec"} <= vals) or centred:
            i += 1
            continue
        hits: list[tuple[list[str], float, float, Span]] = []
        j = i + 1
        while j < len(lines) and ("|" in lines[j] or _PIPE_FRAME_RE.match(lines[j])):
            if _PIPE_FRAME_RE.match(lines[j]):
                j += 1
                continue
            cells = _pipe_cells(lines[j])
            if not _is_separator_row(cells):
                by: dict[str, list[str]] = {}
                for idx, role in roles.items():
                    if idx < len(cells):
                        by.setdefault(role, []).append(cells[idx])
                try:
                    ra = float(by["ra"][0])
                    dec = float(by["dec"][0])
                except (KeyError, IndexError, ValueError):
                    j += 1
                    continue
                if 0.0 <= ra <= 360.0 and -90.0 <= dec <= 90.0:
                    names = [n for n in by.get("iau_name", []) + by.get("name", []) if n]
                    row_text = lines[j].rstrip("\r\n")
                    span = Span(start=offsets[j], end=offsets[j] + len(row_text), snippet=row_text)
                    hits.append((names, ra, dec, span))
            j += 1
        if len(hits) == 1:
            return hits[0]
        i = max(j, i + 1)
    return None


# ---- Fixed-width "Date UTstart t-T0 Exp. Filter Mag Err. UL" tables ----
#
# The SAO-RAS / IKI GRB follow-up template (GCN 44852, 44858, 44862, 44877):
#
#   Date       UTstart  t-T0    Exp.   Filter Mag +/- Err.    UL
#   2026.06.08 20:01:14 4.01102 12*300 Rc     23.08 +/- 0.18  23.8
#
# The Date and UTstart columns are ONE datetime token in the data but TWO header
# columns, which defeats the whitespace-column parser. Parse the row directly,
# anchored on a leading datetime with mandatory seconds (so looser generic tables
# like "2024-01-02 04:30 r ..." are left to parse_mag_table). Mag/Err come as
# "23.08 +/- 0.18" or space-separated "21.35  0.14"; the trailing float is the UL.

_FIXEDW_ROW_RE = re.compile(
    r"""^[ \t]*
    (?P<dt>\d{4}[.\-]\d{2}[.\-]\d{2}[ T]\d{2}:\d{2}:\d{2})   # date + time (secs required)
    \s+(?P<offset_d>[\d.]+)                                   # t-T0, mid-exposure (days)
    \s+\S+                                                    # exposure (12*300, 26x150)
    \s+(?P<filter>[A-Za-z']{1,4})                             # filter (Rc, R)
    \s+(?P<mag>\d{1,2}\.\d{1,3})                              # mag
    \s*(?:\+/-\s*)?(?P<err>\d{1,2}\.\d{1,3})                  # err (+/- optional)
    (?:\s+(?P<ul>\d{1,2}\.\d{1,3}))?                          # UL (3-sigma limit)
    """,
    re.VERBOSE,
)


def _looks_like_fixedw_header(line: str) -> bool:
    low = line.lower()
    return (
        "date" in low
        and "filter" in low
        and "mag" in low
        and ("utstart" in low or "t-t0" in low or "exp" in low)
    )


# Swift/UVOT reports every band as "filter Tstart Tstop Exposure Mag", with the
# two times in seconds since the trigger. The epoch is the middle of the
# exposure, so it needs T0; the rest of the row stands on its own.
#
# The filter names are UVOT's own -- its v, b and u are not Bessell's or Sloan's
# -- so the telescope is recorded and skyportal_map resolves the band from it.
_UVOT_FILTERS = "white|wh|uvw1|uvw2|uvm2|w1|w2|m2|v|b|u"
_UVOT_LIMIT_WORDS: Final[re.Pattern[str]] = re.compile(
    r"upper\s*limit|\bU\.?L\.?\b|non-?detection", re.IGNORECASE
)
# The three numbers are Tstart, Tstop and the exposure, and then the magnitude.
# Anything after it is commentary -- "3-sigma UL", "uncertain detection" -- and
# is not part of the measurement.
_UVOT_TAIL = r"""
    [ \t]+(?P<tstart>\d[\d,]*(?:\.\d+)?)
    [ \t]+(?P<tstop>\d[\d,]*(?:\.\d+)?)
    [ \t]+(?P<exp>\d[\d,]*(?:\.\d+)?)
    [ \t]+(?P<limit>[<>][ \t]*)?(?P<mag>\d{1,2}\.\d{1,2})
    (?:[ \t]*(?:\+/[-\u2212]|±|\+[-\u2212])?[ \t]*(?P<err>\d+\.\d{1,3}))?
    (?:[ \t]+(?P<tail>\S.*?))?
    [ \t]*$
"""
_UVOT_ROW_RE: Final[re.Pattern[str]] = re.compile(
    rf"""^[ \t]*(?P<filter>{_UVOT_FILTERS})
    (?:_?(?:fc|FC)|[ \t]*\([ \t]*fc[ \t]*\))?   # a band's finding-chart exposure
    {_UVOT_TAIL}""",
    re.VERBOSE | re.IGNORECASE,
)
# A band observed more than once lists the filter on the first row only.
_UVOT_CONTINUATION_RE: Final[re.Pattern[str]] = re.compile(rf"""^[ \t]+{_UVOT_TAIL}""", re.VERBOSE)


def _uvot_row(
    match: re.Match[str], base: str, trigger_time: datetime | None
) -> PhotometryExt | None:
    """One row of the table, or None where the numbers do not hold together."""

    def _num(name: str) -> float:
        # the longer exposures are written with thousands separators
        return float(match.group(name).replace(",", ""))

    tstart, tstop = _num("tstart"), _num("tstop")
    # Tstart before Tstop, and an exposure that fits inside the window they
    # bracket: three numbers in a row are otherwise easy to come by.
    if tstop <= tstart or _num("exp") > (tstop - tstart) + 1.0:
        return None
    value = float(match.group("mag"))
    if not _plausible_mag(base, value):
        return None
    # Some tables mark the limit with ">", others only in the words beside it.
    tail = match.groupdict().get("tail") or ""
    is_limit = match.group("limit") is not None or _UVOT_LIMIT_WORDS.search(tail) is not None
    epoch = (
        epoch_from_offset(trigger_time, (tstart + tstop) / 2.0, "s")
        if trigger_time is not None
        else None
    )
    err = match.group("err")
    return PhotometryExt(
        filter=base,
        mag=None if is_limit else value,
        mag_error=None if is_limit or not err else float(err),
        limiting_mag=value if is_limit else None,
        is_detection=not is_limit,
        telescope="Swift/UVOT",
        instrument="UVOT",
        mag_system=infer_mag_system(base),
        bandpass=infer_bandpass(base),
        obs_mjd=epoch[0] if epoch else None,
        obs_time=epoch[1] if epoch else None,
    )


def parse_uvot_table_with_spans(
    text: str, trigger_time: datetime | None = None
) -> list[tuple[PhotometryExt, Span]]:
    """Parse Swift/UVOT's filter/Tstart/Tstop/exposure table. Per-row Spans.

    Rows are dated to the middle of their own exposure, which is what the two
    times bracket. Without a trigger time they are still read -- the band and
    the magnitude do not depend on it -- and left undated.
    """
    rows: list[tuple[PhotometryExt, Span]] = []
    offset = 0
    carried: str | None = None
    for line in text.splitlines(keepends=True):
        stripped = line.rstrip("\r\n")
        match = _UVOT_ROW_RE.match(stripped)
        if match is not None:
            raw = match.group("filter").lower()
            carried = {"wh": "white", "w1": "uvw1", "w2": "uvw2", "m2": "uvm2"}.get(raw, raw)
            base = carried
        elif carried is not None and (match := _UVOT_CONTINUATION_RE.match(stripped)):
            base = carried
        else:
            # A blank line spaces a table out; anything else ends it, and with it
            # the filter a later row would otherwise inherit from far away.
            if stripped.strip():
                carried = None
            offset += len(line)
            continue
        row = _uvot_row(match, base, trigger_time)
        if row is not None:
            rows.append(
                (
                    row,
                    Span(
                        start=offset + match.start(),
                        end=offset + match.end(),
                        snippet=stripped.strip(),
                    ),
                )
            )
        offset += len(line)
    return rows


def parse_fixed_width_table_with_spans(
    text: str, trigger_time: datetime | None = None
) -> list[tuple[PhotometryExt, Span]]:
    """Parse the SAO-RAS/IKI fixed-width photometry template. Per-row Spans.

    A row is only accepted when a matching header sits within the preceding few
    lines (a units subheader can intervene), keeping the datetime-anchored regex
    from matching stray prose elsewhere in the body.
    """
    rows: list[tuple[PhotometryExt, Span]] = []
    lines = text.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    for j, line in enumerate(lines):
        if not any(_looks_like_fixedw_header(lines[k]) for k in range(max(0, j - 3), j)):
            continue
        m = _FIXEDW_ROW_RE.match(line)
        if m is None:
            continue
        base = normalize_filter(m.group("filter"))
        if base not in _KNOWN_FILTERS:
            continue
        # The datetime column is when the exposures started; t-T0 is their
        # mid-point, which is the epoch of the measurement.
        ep = None
        if trigger_time is not None:
            ep = epoch_from_offset(trigger_time, float(m.group("offset_d")), "d")
        if ep is None:
            ep = epoch_from_absolute(m.group("dt").replace(".", "-"))
        obs_mjd, obs_time = ep if ep is not None else (None, None)
        row_text = line.rstrip("\r\n")
        rows.append(
            (
                PhotometryExt(
                    filter=base,
                    mag=float(m.group("mag")),
                    mag_error=float(m.group("err")),
                    limiting_mag=float(m.group("ul")) if m.group("ul") else None,
                    mag_system=infer_mag_system(base),
                    bandpass=infer_bandpass(base),
                    obs_mjd=obs_mjd,
                    obs_time=obs_time,
                ),
                Span(start=offsets[j], end=offsets[j] + len(row_text), snippet=row_text),
            )
        )
    return rows


def parse_mag_table(text: str) -> list[PhotometryExt]:
    """Detect column-aligned magnitude tables and parse rows.

    Conservative: requires an explicit header line with table keywords. Prose-style
    "we measured r = 18.42" is NOT picked up here (use parse_single_mags). This
    parser is the one that the PDF expects to lose on irregular table layouts.
    """
    return [p for p, _ in parse_mag_table_with_spans(text)]


_CELL_MAG_RE = re.compile(
    r"^(?P<limit>[<>])?\s*(?P<mag>\d{1,2}(?:\.\d+)?)"
    r"(?:\s*(?:±|\+/[-−]|\+-)\s*(?P<err>\d+(?:\.\d+)?))?$"
)


def _parse_mag_cell(cell: str) -> tuple[float | None, float | None, float | None] | None:
    """Split a magnitude cell into (mag, error, limit).

    A single column often carries the whole measurement — "22.73 +/- 0.26" for a
    detection, "> 22.37" for an upper limit — so a bare float() drops the row.
    """
    m = _CELL_MAG_RE.match(cell.strip().replace("−", "-"))
    if m is None:
        return None
    value = float(m.group("mag"))
    if m.group("limit"):
        return None, None, value
    err = float(m.group("err")) if m.group("err") else None
    return value, err, None


def parse_mag_table_with_spans(text: str) -> list[tuple[PhotometryExt, Span]]:
    """Same as parse_mag_table, plus per-row Spans covering each data line."""
    rows: list[tuple[PhotometryExt, Span]] = []
    # Use keepends=True so we can compute absolute offsets for each line.
    lines = text.splitlines(keepends=True)
    line_offsets: list[int] = [0]
    for line in lines:
        line_offsets.append(line_offsets[-1] + len(line))

    i = 0
    while i < len(lines):
        line = lines[i]
        if not _looks_like_header(line):
            i += 1
            continue

        cols = _classify_columns(line)
        if "filter" not in cols.values() or "mag" not in cols.values():
            i += 1
            continue

        header_fields = [f for f in _COLUMN_SPLIT_RE.split(line.strip()) if f]
        expected = len(header_fields)

        j = i + 1
        # A rule drawn under the header is not a row, but nor is it the end.
        while j < len(lines) and _RULE_RE.match(lines[j]):
            j += 1
        while j < len(lines) and _looks_like_table_row(lines[j], expected):
            data_fields = [f for f in _COLUMN_SPLIT_RE.split(lines[j].strip()) if f]
            row_data: dict[str, str] = {}
            for idx, role in cols.items():
                if idx < len(data_fields):
                    row_data[role] = data_fields[idx]

            filter_token = row_data.get("filter")
            mag_token = row_data.get("mag")
            parsed = _parse_mag_cell(mag_token) if mag_token else None
            if filter_token and parsed is not None:
                mag, err, limit = parsed
                if err is None and (err_token := row_data.get("mag_error")) is not None:
                    try:
                        err = float(err_token)
                    except ValueError:
                        err = None
                row_start = line_offsets[j]
                row_text = lines[j].rstrip("\r\n")
                row_end = row_start + len(row_text)
                obs_mjd, obs_time = (None, None)
                if (epoch := epoch_from_absolute(row_data.get("date"))) is not None:
                    obs_mjd, obs_time = epoch
                rows.append(
                    (
                        PhotometryExt(
                            filter=filter_token,
                            mag=mag,
                            mag_error=err,
                            limiting_mag=limit,
                            mag_system=infer_mag_system(filter_token),
                            bandpass=infer_bandpass(filter_token),
                            obs_mjd=obs_mjd,
                            obs_time=obs_time,
                        ),
                        Span(start=row_start, end=row_end, snippet=row_text),
                    )
                )
            j += 1
        i = j if j > i + 1 else i + 1

    return rows
