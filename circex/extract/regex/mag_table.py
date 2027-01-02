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
from collections.abc import Iterator
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Final

from circex.extract.regex.attribution import foreign_value_spans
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
    r"|[UBVRI]c|[UBVRI]_[cC]|[ugriz][p" + _PRIMES + r"]|[UBVRIJHKYLgrizyuCWocwq]s?)"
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
    (?:\s*(?:±|\+\s*/\s*[-−]|\+[-−])\s*(?P<err>\d+\.\d+))?
    """,
    re.VERBOSE | re.IGNORECASE,
)

# "with a limiting mag of ~20.5": the anchor names the unit itself, so unlike
# _BARE_LIMIT_RE there is no trailing "mag" to demand -- an X-ray limit in
# counts/s is never introduced as a limiting magnitude. How the limit was
# measured may come between: "The representative 5-sigma point-source limiting
# magnitude measured from blank-sky apertures on the observed stack is 20.13
# mag in the clear band" (GCN 46087).
_LIMITING_MAG_RE = re.compile(
    r"(?:(?P<sigma>\d+(?:\.\d+)?)\s*[-–\s]?\s*sigma\s+)?"
    r"limiting\s+mag(?:nitude)?s?\b"
    r"(?:\s+(?:measured|derived|estimated|determined|obtained|reached)\s+(?:from|in|on|with|using)"
    r"\b[^.;:,=<>()\d]{0,80}?(?=\s(?:is|was)\b))?"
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
    # error: ±, +/-, +-, or "+ /-" as GCN 44530 spaces it
    (?:\s*(?:±|\+\s*/\s*[-−]|\+[-−]|[+\-])\s*(?P<err>\d+\.\d+))?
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
    \s*(?:±|\+\s*/\s*[-−])\s*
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
    # "R_C > 17.1" (GCN 44653) is Cousins R too, not R beside a clear "C".
    if len(token) == 3 and token[0] in "UBVRI" and token[1] == "_" and token[2] in "cC":
        return token[0]
    if len(token) == 2 and token[0] in "ugriz" and token[1] in "p" + _PRIMES:
        return token[0]
    return token


_HST_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"[Ff]\d{3}[A-Za-z]{1,2}")


# Circulars that state their system say so plainly, and it overrides the filter
# convention: NIR is usually Vega, but "J = 19.07 mag (AB)" is not.
_STATED_AB_RE = re.compile(
    r"\(\s*AB\s*[),;]|\bAB\s+(?:mag(?:nitude)?s?|system|photometric)"
    r"|\d\.\d+\s*AB\b"
    r"|magnitudes?\s+(?:are\s+)?(?:given\s+|reported\s+|calibrated\s+)?in\s+"
    r"(?:the\s+)?AB\b",
    re.IGNORECASE,
)
_STATED_VEGA_RE = re.compile(
    r"\(\s*Vega\s*[),;]|\bVega\s+(?:mag(?:nitude)?s?|system|photometric)"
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


def settle_mag_systems(rows: list[PhotometryExt], text: str) -> None:
    """Give each magnitude the system `text` states, or else its filter's usual one.

    A text naming both systems leaves each row the one it was read with.
    """
    stated = stated_mag_system(text)
    for row in rows:
        if row.mag is None and row.limiting_mag is None:
            continue
        if stated is not None:
            row.mag_system = stated
        elif row.mag_system is None or not re.search(rf"\b{row.mag_system}\b", text):
            base = normalize_filter(row.filter) if row.filter else ""
            if infer_bandpass(base) is not None:
                row.mag_system = infer_mag_system(base)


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
    # Word-bounded: the "Infrared Galaxy Survey" whose stars GCN 37250
    # calibrates against is no red galaxy.
    r"\bred\s+galaxy|host\s+galaxy|nearby\s+galaxy|underlying\s+galaxy"
    r"|background\s+galaxy|foreground\s+galaxy"
    # "the flux density of the galaxy core is ~4.4 mJy" (GCN 7193); "an
    # unrelated source 12" Northwest of the afterglow position with flux
    # density of ~0.19 mJy" (GCN 21356).
    r"|galaxy\s+(?:core|nucleus)|\bunrelated\s+(?:[\w-]+\s+)?(?:source|object|star|galaxy)"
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


# The stars a circular calibrates against carry no magnitude of their own in
# its sentence: "photometric calibration against SkyMapper reference stars, we
# measure an AB magnitude of r = 20.14" (GCN 46410) is the transient's. One
# named star does: "the reference star USNO-B1.0 1144-0210607 ..., assuming
# R=16.46" (GCN 9610).
_CALIBRATES_WITH_RE: Final = re.compile(
    r"(?:calibrat\w*|relative|against|using|based\s+on|with\s+respect)\s+(?:to\s+)?"
    r"(?:(?:the|a|an|nearby|several|\d+)\s+)*(?:[\w-]+\s+){0,2}\Z",
    re.IGNORECASE,
)


def _contaminant_ranges(text: str) -> list[tuple[int, int]]:
    """Char ranges of clauses about non-transient objects (galaxy / reference star).

    Each runs from the contaminant phrase to the end of its sentence, so
    magnitudes attributed to that object are dropped from the transient's photometry.
    A passage about a source the circular itself calls unrelated is one too:
    GCN 46400 measures r = 24.18 for such a source beside its own r > 25.0.
    """
    ranges: list[tuple[int, int]] = []
    for m in _CONTAMINANT_RE.finditer(text):
        plural_star = m.group(0).lower().endswith("star") and text[m.end() : m.end() + 1] == "s"
        if plural_star and _CALIBRATES_WITH_RE.search(text, max(0, m.start() - 60), m.start()):
            continue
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


# "i.e. upper limiting AB magnitude of H > 23.3" (GCN 43615): the "i" of an
# abbreviation is no filter, though nothing but a full stop follows it.
_ABBREVIATION_AFTER_RE: Final = re.compile(r"\.[A-Za-z]\.")
_ABBREVIATION_BEFORE_RE: Final = re.compile(r"(?<![A-Za-z])[A-Za-z]\.\Z")
# "g-r > 0.4 mag", "(r-i=0.76)": a colour index pairs two bands, and its value
# is a difference of magnitudes, not one.
_COLOUR_BEFORE_RE: Final = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{1,2}\s?[-\u2212\u2013]\s?\Z")
_COLOUR_AFTER_RE: Final = re.compile(r"\s?[-\u2212\u2013]\s?[A-Za-z]{1,2}(?![A-Za-z])")


def _not_a_band(text: str, match: re.Match[str]) -> bool:
    """Whether the filter token of `match` is a letter of an abbreviation or colour."""
    start, end = match.start("filter"), match.end("filter")
    before = text[max(0, start - 6) : start]
    if _ABBREVIATION_AFTER_RE.match(text, end) or _ABBREVIATION_BEFORE_RE.search(before):
        return True
    return bool(_COLOUR_BEFORE_RE.search(before) or _COLOUR_AFTER_RE.match(text, end))


def _foreign_ranges(text: str) -> list[tuple[int, int]]:
    """Where the values the circular quotes, finds in archives or predicts are written."""
    return [(start, end) for start, end, _ in foreign_value_spans(text)]


def parse_single_mags(text: str) -> list[PhotometryExt]:
    """Extract single-row magnitude mentions ('r = 18.42 ± 0.05', 'R > 22.5')."""
    return [p for p, _ in parse_single_mags_with_spans(text)]


def parse_single_mags_with_spans(text: str) -> list[tuple[PhotometryExt, Span]]:
    """Same as parse_single_mags, plus per-row Spans into the source text."""
    rows: list[tuple[PhotometryExt, Span]] = []
    consumed: list[tuple[int, int]] = []  # char ranges already claimed
    # non-transient (galaxy / ref-star) clauses, and error-box radii
    excluded = _contaminant_ranges(text) + _errorbox_ranges(text) + _url_ranges(text)
    # Values another circular, an archive or a prediction supplied: the match
    # starts at its filter, but the value is what the range covers.
    foreign = _foreign_ranges(text)

    for match in _DETECTION_RE.finditer(text):
        raw = match.group("filter")
        # Rc stays Rc; r' and rp fold to r. Checking the raw token first keeps a
        # Cousins band distinguishable from its Johnson counterpart.
        filter_name = raw if raw in _KNOWN_FILTERS else normalize_filter(raw)
        if filter_name not in _KNOWN_FILTERS:
            continue
        if _in_ranges(match.start(), excluded) or _in_ranges(match.start("mag"), foreign):
            continue
        if _not_a_band(text, match):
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
        if _in_ranges(match.start(), excluded) or _in_ranges(match.start("mag"), foreign):
            continue
        if _not_a_band(text, match):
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
        if _in_ranges(match.start(), excluded) or _in_ranges(match.start("mag"), foreign):
            continue
        if _not_a_band(text, match):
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
        if _in_ranges(match.start(), excluded) or _in_ranges(match.start("limit"), foreign):
            continue
        if _not_a_band(text, match):
            continue
        limit = float(match.group("limit"))
        # "g-r>0.4 mag" (GCN 39639) bounds a colour; no magnitude limit is that bright.
        if not _plausible_mag(filter_name, limit):
            continue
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
        if _in_ranges(match.start("limit"), foreign):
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
        if _in_ranges(match.start("limit"), foreign):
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
        # A limit another pattern has already read keeps the filter written
        # beside it, not one picked up further back.
        if _in_ranges(match.start("limit"), claimed) or _in_ranges(match.start("limit"), foreign):
            continue
        if _not_a_band(text, match):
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
        elif re.fullmatch(r"filt\.?", t):
            roles[i] = "filt"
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
        elif re.search(r"\bdecl?\b", t):
            roles[i] = "dec"
        elif "name" in t and not re.search(r"telescope|instrument|observatory|facility", t):
            # The IAU designation is the object's name; a survey's internal one
            # is an alias for it, so the two columns are kept apart. DECam heads
            # the TNS one "ATNAME" and Rubin "tnsName" (GCN 39934, 43257).
            roles[i] = "iau_name" if re.search(r"\biau\b|\btns|\bat[\s_]*name\b", t) else "name"
        elif re.fullmatch(r"(?:internal[\s_]*|source[\s_]*)?id(?:[\s_].*)?", t):
            roles[i] = "id"
        elif re.fullmatch(r"m?jd(\s*[\(\[].*)?", t):
            # A bare number rather than a written date: Swope heads it JD, the
            # Kinder tables MJD. Which of the two it is comes from the value.
            roles[i] = "numeric_epoch"
        elif re.search(r"t0|tgrb|t-t|tmid", t) and re.search(r"h\b|hour|hr", t):
            roles[i] = "rel_hours"
        elif re.search(r"t0|tgrb|t-t|tmid", t) and _header_unit(tok) is not None:
            # "T-T0 (s)" (GCN 41409), "Tmid-T0 (min)", "t-T0 (d)": the same
            # offset from the trigger in another unit, which the header gives.
            roles[i] = "rel_offset"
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
    # Two headers mean one thing only in a candidate table, one naming its
    # objects or placing them. An "id" beside a TNS name or a position is the
    # survey's own name for the row's object ("ZTF25aaffzpx | AT 2025baz", GCN
    # 39228); elsewhere it numbers the observations. ZTF heads each candidate's
    # band "Filt" (GCN 42677), and read as no filter at all every row took the
    # band the prose names last. MASTER heads its logs "Filt." too, but those
    # list a limit per field tiled across an error box (2230 of them for
    # S250206dm, GCN 39259), not measurements of the transient, and stay unread.
    candidate_table = "iau_name" in roles.values() or {"ra", "dec"} <= set(roles.values())
    for i, role in list(roles.items()):
        if role in ("id", "filt"):
            if candidate_table:
                roles[i] = "name" if role == "id" else "filter"
            else:
                del roles[i]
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


# "VT_B mag(AB)", "r-band mag", "Vmag", "R (AB mag)": a column holding one
# band's magnitudes, in a wide table that gives each band its own column
# instead of a filter column. The band is whatever the header names before "mag".
_BAND_MAG_HEADER_RE = re.compile(
    r"(?P<band>[^\s*|]+?)[\s_-]*(?:band[\s_-]*)?(?:\(\s*(?P<system>AB|Vega)\s+)?"
    r"mag(?:nitude)?s?\b(?P<rest>.*)",
    re.IGNORECASE,
)
# "MAG_R" (DECam, GCN 39934), "mag_g" (GCN 39462), "mag_J" (GCN 41734): the band
# after "mag". A colour column, "mag_r-mag_i", names two bands and no magnitude.
_MAG_BAND_HEADER_RE = re.compile(
    r"mag(?:nitude)?[\s_-]+(?P<band>[A-Za-z][A-Za-z']?)(?P<rest>\s*[(\[].*)?",
    re.IGNORECASE,
)
# "g", "i": a bare band, which Rubin writes beside its "unc_g" (GCN 42707). Only
# a band with an uncertainty column of its own is taken: a lone "z" heads a
# redshift as often as a band.
_BARE_BAND_HEADER_RE = re.compile(r"(?P<band>[A-Za-z][A-Za-z']?)(?P<rest>\s*[(\[].*)?")
# An uncertainty column that names no band: it belongs to the band column before it.
_GENERIC_ERROR_HEADER_RE = re.compile(
    r"(?:mag(?:nitude)?[\s_.-]*)?(?:err(?:or)?|unc(?:ertainty)?)\.?|magerr|±|\+/-",
    re.IGNORECASE,
)
# A capitalised header ("MAG_G | MAG_R | MAG_I | MAG_Z") does not say a band's
# case. G and Z exist only as Sloan bands, so a table naming either uses Sloan's
# r and i too, never Bessell's R and I.
_SLOAN_ONLY_CAPITALS = frozenset({"G", "Z"})


@dataclass(frozen=True)
class _BandColumn:
    """One band's magnitudes in a wide table, with the columns that go with them."""

    band: str
    system: MagSystem | None
    # Its own uncertainty column: "MAG_R_ERR", "unc_g", or a bare "Err" after it.
    error_col: int | None = None
    # Its own epoch column: Rubin times each band apart, "mjd_g" (GCN 43257).
    epoch_col: int | None = None


def _band_companion(cells: list[str], idx: int, band: str, pattern: str) -> int | None:
    """The column whose header `pattern` names as `band`'s own, if any."""
    b = re.escape(band)
    own = re.compile(pattern.format(b=b), re.IGNORECASE)
    return next(
        (k for k, cell in enumerate(cells) if k != idx and own.fullmatch(cell.strip())),
        None,
    )


_OWN_ERROR_HEADER = (
    r"(?:mag(?:nitude)?[\s_-]*)?{b}[\s_-]*(?:mag[\s_-]*)?(?:err(?:or)?|unc(?:ertainty)?)"
    r"|(?:unc(?:ertainty)?|err(?:or)?|e|sigma)[\s_-]*(?:mag[\s_-]*)?{b}"
)
_OWN_EPOCH_HEADER = r"m?jd[\s_-]*{b}|{b}[\s_-]*m?jd"


def _error_column(cells: list[str], idx: int, band: str) -> int | None:
    """The uncertainty column of the band column at `idx`: its own, or a bare one after it."""
    own = _band_companion(cells, idx, band, _OWN_ERROR_HEADER)
    if own is not None:
        return own
    following = cells[idx + 1].strip() if idx + 1 < len(cells) else ""
    return idx + 1 if _GENERIC_ERROR_HEADER_RE.fullmatch(following) else None


def _band_mag_columns(cells: list[str]) -> dict[int, _BandColumn]:
    """Columns that each hold one band's magnitudes, by index."""
    found: dict[int, tuple[str, MagSystem | None]] = {}
    for i, cell in enumerate(cells):
        text = cell.strip().strip("*").strip()
        m = _BAND_MAG_HEADER_RE.fullmatch(text) or _MAG_BAND_HEADER_RE.fullmatch(text)
        bare = m is None and (m := _BARE_BAND_HEADER_RE.fullmatch(text)) is not None
        if m is None:
            continue
        raw = m.group("band")
        if bare and _error_column(cells, i, raw) is None:
            continue
        stated = (m.groupdict().get("system") or "") + " " + (m.group("rest") or "")
        system: MagSystem | None = (
            "AB"
            if re.search(r"\bAB\b", stated)
            else "Vega"
            if re.search(r"\bVega\b", stated, re.I)
            else None
        )
        found[i] = (raw, system)
    capitals = [raw for i, (raw, _) in found.items() if cells[i] == cells[i].upper()]
    sloan = bool(_SLOAN_ONLY_CAPITALS & set(capitals))
    columns: dict[int, _BandColumn] = {}
    for i, (raw, system) in found.items():
        band = normalize_filter(raw.lower() if sloan and raw in capitals and len(raw) == 1 else raw)
        if band not in _KNOWN_FILTERS:
            continue
        epoch_col = _band_companion(cells, i, raw, _OWN_EPOCH_HEADER)
        columns[i] = _BandColumn(band, system, _error_column(cells, i, raw), epoch_col)
    return columns


# "+----+" / "+===+" frame lines of ASCII-boxed tables (no "|" in them), which
# would otherwise terminate the data-row scan before the first row is reached.
_PIPE_FRAME_RE = re.compile(r"^\s*\+[-=+\s]*\+?\s*$")
# The same frame after a word processor: ZTF's "±–––––-+" (GCN 39639), whose
# "+-" became a plus-minus sign and whose hyphens became en dashes.
_TYPESET_FRAME_RE = re.compile(r"^\s*[+±][-=+\s–—]*[+±]?\s*$")


def _is_frame(line: str) -> bool:
    """A box-drawing line inside a pipe table, which neither ends it nor is a row.

    parse_pipe_candidate_with_span keeps to the plain frame. It makes its one row
    the circular's own position, and the typeset tables are the ZTF neutrino
    template's, whose lone row is as often a quasar the circular rules out
    ("IceCube-250309A: No candidates", GCN 39638); a row read here places only
    the candidate it names.
    """
    return bool(_PIPE_FRAME_RE.match(line) or _TYPESET_FRAME_RE.match(line))


# "03:04:13.52", "-03:07:30.82" (GOTO, GCN 41406), "03h 47m 22.56s", "-74d 14' 45.7\""
# (Swift-XRT), "11 09 55.90": a sexagesimal cell, hours for RA and degrees for Dec.
_SEXAGESIMAL_CELL_RE = re.compile(
    r"(?P<sign>[+\-−]?)\s*(?P<a>\d{1,3})\s*(?:[hd°:]\s*|\s+)"
    r"(?P<b>\d{1,2})\s*(?:[m'′’:]\s*|\s+)"
    r"(?P<c>\d{1,2}(?:\.\d+)?)\s*[s\"″”]?"
)


def _cell_degrees(cell: str | None, *, ra: bool) -> float | None:
    """A coordinate cell as decimal degrees, decimal or sexagesimal, or None.

    Read only as decimal, every GOTO candidate table, which writes its
    positions sexagesimal, left its candidates with no position and their
    photometry with nowhere to go (GCN 41406).
    """
    text = (cell or "").strip()
    if (decimal := re.fullmatch(r"[+\-]?\d{1,3}(?:\.\d+)?", text)) is not None:
        value = float(decimal.group())
    elif (m := _SEXAGESIMAL_CELL_RE.fullmatch(text)) is not None:
        whole, minutes, seconds = int(m.group("a")), int(m.group("b")), float(m.group("c"))
        if minutes >= 60 or seconds >= 60 or (ra and (whole >= 24 or m.group("sign"))):
            return None
        value = (whole + minutes / 60 + seconds / 3600) * (15 if ra else 1)
        if m.group("sign") in ("-", "−"):
            value = -value
    else:
        return None
    return value if (0 <= value < 360 if ra else -90 <= value <= 90) else None


def _cell_position(by: dict[str, str]) -> tuple[float, float] | None:
    """A row's own position from its RA and Dec cells, both or neither."""
    ra = _cell_degrees(by.get("ra"), ra=True)
    dec = _cell_degrees(by.get("dec"), ra=False)
    return (ra, dec) if ra is not None and dec is not None else None


# The columns that say which object a candidate table's row is.
_IDENTITY_ROLES = frozenset({"iau_name", "name", "ra", "dec"})

# A name cell saying there is no name: DECam's ATNAME "N/A" for a candidate
# not yet reported to TNS (GCN 39992).
_NO_NAME_RE: Final = re.compile(r"n/?a|none|null|nan|tbd|[-–—\s]*", re.IGNORECASE)


def _row_identity(
    cells: list[str], roles: dict[int, str]
) -> tuple[str | None, list[str], tuple[float, float] | None]:
    """(object name, its other names, its position) from a candidate table's row.

    A table listing several candidates gives each row its own object; without
    carrying that, two candidates' magnitudes would land on one light curve.
    A row may carry both an internal and an IAU designation, in separate
    columns, and either may be blank. The IAU name is the object's; a survey's
    internal name becomes an alias for it, and stands in when there is no IAU
    name yet, which is common for a fresh candidate. A cell of dashes ("--",
    "–––-") or one saying "N/A" holds no name -- read as one, GCN 39992's 13
    candidates without a TNS name shared one light curve -- and a footnote mark
    is not part of one ("ZTF25aceekrn*", GCN 42677).
    """

    def _named(role: str) -> list[str]:
        return [
            cells[idx].strip().rstrip("*†‡").strip()
            for idx in sorted(roles)
            if roles[idx] == role
            and idx < len(cells)
            and re.search(r"\w", cells[idx])
            and not _NO_NAME_RE.fullmatch(cells[idx].strip().rstrip("*†‡").strip())
        ]

    named = _named("iau_name") + _named("name")
    object_name = named[0] if named else None
    aliases = [n for n in named if n != object_name]
    by = {role: cells[idx] for idx, role in roles.items() if idx < len(cells)}
    return object_name, aliases, _cell_position(by)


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
    # The unit of a "T-T0 (s)" column, which times a row only when nothing else does.
    offset_unit: str | None = None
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
    confirms. A mid-time column holding clock times is read as one; an offset
    from T0 in hours or another unit is the last resort.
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
    for role, unit in (("rel_hours", "h"), ("rel_offset", clock.offset_unit)):
        if by.get(role) and clock.trigger_time is not None and unit is not None:
            num = re.search(r"[-+]?\d+(?:\.\d+)?", by[role])
            if num:
                return epoch_from_offset(clock.trigger_time, float(num.group()), unit)
    return None


def _absolute_of_two(first: str, second: str) -> str:
    """The one absolute time two time columns of a row give.

    "| Start Time (UTC) | End Time (UTC) |" (GCN 40069) dates the row by its
    start, where the second column used to overwrite it; "| Date | Time (UTC) |"
    is one datetime written across both.
    """
    pair = epoch_from_absolute(first)
    if pair is not None and not is_date_only(pair[1]):
        return first
    if pair is not None and _CLOCK_CELL_RE.fullmatch(second.strip()):
        return f"{first.strip()} {second.strip()}"
    return second if epoch_from_absolute(second) is not None or pair is None else first


# A time of day on its own in a table cell: "20:23:26.87", "21:41:52".
_CLOCK_CELL_RE = re.compile(r"\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:\s*UTC?)?", re.IGNORECASE)


def _row_times(cells: list[str], roles: dict[int, str], clock: _TableClock) -> dict[str, str]:
    """A row's cells by role, with its exposure cell alongside when the table has one."""
    by: dict[str, str] = {}
    for idx in sorted(roles):
        if idx >= len(cells):
            continue
        role = roles[idx]
        if role == "abs_time" and role in by:
            by[role] = _absolute_of_two(by[role], cells[idx])
        else:
            by[role] = cells[idx]
    if clock.exposure_col is not None and clock.exposure_col < len(cells):
        by["exposure"] = cells[clock.exposure_col]
    return by


def _cell_number(cells: list[str], idx: int) -> float | None:
    """The bare number a cell holds ("0.03"), or None ("N/A", "-", a missing cell)."""
    stated = re.fullmatch(r"\d+(?:\.\d+)?", cells[idx].strip()) if idx < len(cells) else None
    return float(stated.group()) if stated else None


def _parse_wide_row(
    cells: list[str],
    roles: dict[int, str],
    bands: dict[int, _BandColumn],
    clock: _TableClock,
) -> list[PhotometryExt]:
    """One row per band column of a wide table line, each under its own band.

    Rows are at the line's epoch unless the band has an epoch column of its
    own. Read as one magnitude column, KMTNet's "R (AB mag) | I (AB mag)"
    posted each candidate's I value as its R (GCN 42867).
    """
    line_epoch = _pipe_row_epoch(_row_times(cells, roles, clock), clock)
    object_name, aliases, position = _row_identity(cells, roles)
    rows: list[PhotometryExt] = []
    for idx, column in bands.items():
        if idx >= len(cells):
            continue
        band = column.band
        # Some circulars arrive with the plus-minus sign lost to U+FFFD, and
        # some type it "+/" with the minus dropped ("17.51 +/0.01").
        cell = re.sub(r"\+/(?![-\u2212])", "\u00b1", cells[idx].replace("\ufffd", "\u00b1"))
        parsed = _parse_mag_cell(cell)
        if parsed is None:
            continue
        mag, err, limit = parsed
        if any(v is not None and not _plausible_mag(band, v) for v in (mag, limit)):
            continue
        if err is None and mag is not None and column.error_col is not None:
            err = _cell_number(cells, column.error_col)
        epoch = line_epoch
        if column.epoch_col is not None and column.epoch_col < len(cells):
            epoch = _epoch_from_number(cells[column.epoch_col]) or line_epoch
        rows.append(
            PhotometryExt(
                filter=band,
                mag=mag,
                mag_error=err,
                limiting_mag=limit,
                mag_system=column.system or infer_mag_system(band),
                bandpass=infer_bandpass(band),
                obs_mjd=epoch[0] if epoch else None,
                obs_time=epoch[1] if epoch else None,
                object_name=object_name,
                object_aliases=aliases,
                ra=position[0] if position else None,
                dec=position[1] if position else None,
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

    object_name, object_aliases, position = _row_identity(cells, roles)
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
        ra=position[0] if position else None,
        dec=position[1] if position else None,
    )


def _table_end(lines: list[str], header: int) -> int:
    """The index just past the last line of the pipe table headed at `header`."""
    j = header + 1
    while j < len(lines):
        if not lines[j].strip():
            # Some templates space their rows out. A blank run only ends the
            # table when nothing table-shaped follows it.
            k = j
            while k < len(lines) and not lines[k].strip():
                k += 1
            if k < len(lines) and ("|" in lines[k] or _is_frame(lines[k])):
                j = k
                continue
            break
        if "|" not in lines[j] and not _is_frame(lines[j]):
            break
        j += 1
    return j


def _aligned_cells(line: str, header_line: str, width: int) -> list[str]:
    """A row's cells under the header's columns.

    GOTO's template gives a candidate's later epoch a row of its own whose
    name and coordinates are left blank by indenting it to its first filled
    column (GCN 41406):

        Name       | RA(J2000)   | Dec(J2000)   |  T-T0 (h) |  Filter | Mag (AB)
        GOTO25fzq  | 03:04:13.52 | -03:07:30.82 |    0.54   |  L      | 18.71 ± 0.14
                                                |    1.67   |  L      | 19.49 ± 0.18

    Split on "|" alone, its offset, filter and magnitude fall under Name, RA and
    Dec and the row is lost. The header's bars up to the row's first one count
    the columns it leaves blank.
    """
    cells = _pipe_cells(line)
    if (
        len(cells) >= width
        or header_line.lstrip().startswith("|")
        or not re.match(r"[ \t]+\|", line)
    ):
        return cells
    bar = line.expandtabs().index("|")
    skipped = sum(1 for at, ch in enumerate(header_line.expandtabs()) if ch == "|" and at <= bar)
    return [""] * min(skipped, width - len(cells)) + cells


def _split_position_cell(cells: list[str], roles: dict[int, str], width: int) -> list[str]:
    """Cells with an RA cell that holds both coordinates split under RA and Dec.

    GOTO's "| GOTO25aeb | AT2025bar | 11:22:43.66, -45:34:28.58 | 20.32 +/- 0.15 |"
    (GCN 39215) puts Dec in the RA column, which shifts the magnitude under Dec.
    """
    ra = next((k for k, role in roles.items() if role == "ra"), None)
    if ra is None or roles.get(ra + 1) != "dec" or len(cells) != width - 1 or ra >= len(cells):
        return cells
    parts = [p for p in re.split(r"\s*,\s*", cells[ra].strip()) if p]
    if (
        len(parts) == 2
        and _cell_degrees(parts[0], ra=True) is not None
        and _cell_degrees(parts[1], ra=False) is not None
    ):
        return [*cells[:ra], *parts, *cells[ra + 1 :]]
    return cells


def _table_rows(
    lines: list[str], header: int, end: int, roles: dict[int, str]
) -> Iterator[tuple[int, list[str]]]:
    """(line index, cells) for each data row of the pipe table headed at `header`.

    A candidate table leaves a row's name and position blank when it is a
    further measurement of the object above it (GCN 41406's second GOTO epoch):
    those cells are carried down, so the row stays that object's.
    """
    width = len(_pipe_cells(lines[header]))
    identity = [k for k, role in roles.items() if role in _IDENTITY_ROLES]
    named = any(roles[k] in ("iau_name", "name") for k in identity)
    above: list[str] | None = None
    for j in range(header + 1, end):
        # Blank lines and ASCII box frames sit inside a table without "|".
        if "|" not in lines[j]:
            continue
        cells = _pipe_cells(lines[j])
        if _is_separator_row(cells):
            continue
        cells = _split_position_cell(_aligned_cells(lines[j], lines[header], width), roles, width)
        if named and above is not None and not any(k < len(cells) and cells[k] for k in identity):
            cells = [
                above[k] if k in identity and k < len(above) else cell
                for k, cell in enumerate(cells)
            ]
        above = cells
        yield j, cells


# The columns that time a table's rows.
_TIME_ROLES = frozenset({"abs_time", "rel_mid", "rel_hours", "rel_offset", "numeric_epoch"})
# Columns a list of the galaxies around a transient carries and a light curve
# does not: their photometric redshifts, the chance each is a coincidence, how
# far each lies, which is the host (GCN 46441's "| Separation (\") | Type |
# Mag g | ... | photo_z | p_cc |", GCN 27227's "HOST SEP | HOST MAG_i").
_CATALOGUE_HEADER_RE: Final = re.compile(
    r"photo[-_\s]?z|z[-_\s]?phot|\bp[-_\s]?cc\b|(?<![a-z])host|galax|separation|\bsep\b"
    r"|\boffset|dist(?:ance)?\b",
    re.IGNORECASE,
)


def _photometry_header(
    line: str,
) -> tuple[list[str], dict[int, str], dict[int, _BandColumn]] | None:
    """(cells, column roles, band columns) of a pipe line heading a photometry table, or None.

    It needs a mag or limit column plus at least one more recognized column
    (filter / time), which keeps a stray prose line with a "|" from heading
    one. A band column is a magnitude column: Rubin heads its own "g | unc_g"
    (GCN 42707).
    """
    header = _pipe_cells(line)
    roles = _classify_pipe_columns(header)
    bands = {} if "filter" in roles.values() else _band_mag_columns(header)
    if not ({"mag", "limit"} & set(roles.values()) or bands) or len(roles) + len(bands) < 2:
        return None
    return header, roles, bands


def _catalogue_table(
    text: str, at: int, header: list[str], roles: dict[int, str], bands: dict[int, _BandColumn]
) -> bool:
    """Whether the pipe table headed at offset `at` lists catalogued objects, not measurements.

    A catalogue gives no time of observation, which a light curve always has,
    and the rows of a survey's band columns name no candidate either: GCN
    46441's two Legacy Survey galaxies beside its TESS transient, whose g, r, i
    and z were read as the transient's eight magnitudes and, read first,
    displaced the circular's own limit. An untimed table is one too when its
    header carries a catalogue's columns, or when the sentence leading into it
    is about a galaxy or a star other than the transient, as a magnitude in
    prose would be.
    """
    values = set(roles.values())
    if values & _TIME_ROLES or any(column.epoch_col is not None for column in bands.values()):
        return False
    if bands and not (values & {"iau_name", "name"} or {"ra", "dec"} <= values):
        return True
    if any(_CATALOGUE_HEADER_RE.search(cell) for cell in header):
        return True
    return _in_ranges(at, _contaminant_ranges(text))


def catalogue_table_spans(text: str) -> list[tuple[int, int]]:
    """Char ranges of the pipe tables in `text` that list catalogued objects (see above).

    The table parser skips them; the text guards drop a row any extractor read
    only from one.
    """
    lines = text.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    found: list[tuple[int, int]] = []
    i = 0
    while i < len(lines):
        read = _photometry_header(lines[i]) if "|" in lines[i] else None
        if read is None or not _catalogue_table(text, offsets[i], *read):
            i += 1
            continue
        j = max(_table_end(lines, i), i + 1)
        found.append((offsets[i], offsets[j]))
        i = j
    return found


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
        header: int,
        end: int,
        roles: dict[int, str],
        bands: dict[int, _BandColumn],
        clock: _TableClock,
    ) -> list[tuple[PhotometryExt, Span]]:
        out: list[tuple[PhotometryExt, Span]] = []
        for j, cells in _table_rows(lines, header, end, roles):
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
        read = _photometry_header(lines[i])
        if read is None:
            i += 1
            continue
        header, roles, bands = read
        if _catalogue_table(text, offsets[i], header, roles, bands):
            i = max(_table_end(lines, i), i + 1)
            continue
        rel_unit = next((_header_unit(header[k]) for k, r in roles.items() if r == "rel_mid"), None)
        offset_unit = next(
            (_header_unit(header[k]) for k, r in roles.items() if r == "rel_offset"), None
        )
        relative = bool({"rel_mid", "rel_hours", "rel_offset"} & set(roles.values()))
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
            offset_unit=offset_unit,
            exposure_col=exposure_col,
            exposure_unit=_header_unit(header[exposure_col]) if exposure_col is not None else None,
            corroborated=relative and _corroborated(text, t0_here),
        )
        j = _table_end(lines, i)
        table = table_rows(i, j, roles, bands, clock)
        if relative and trigger_time is None and clock.trigger_time is not None:
            untied = table_rows(i, j, roles, bands, replace(clock, trigger_time=None))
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


def parse_table_positions_with_spans(text: str) -> list[tuple[list[str], float, float, Span]]:
    """(names, ra, dec, span of row) for each candidate a pipe table names and places.

    Every name the row gives is kept, the IAU one first, and positions are read
    decimal or sexagesimal. A row is read whether or not its magnitude can be:
    GOTO's "| GOTO26fqf | AT2026ong | 314.468601 | 34.277287 | 19.54 ± 0.10 |"
    (GCN 44864) names no band, which only the prose gives, so the candidate's
    light curve comes from the prose and its position only from here.
    """
    lines = text.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    found: list[tuple[list[str], float, float, Span]] = []
    i = 0
    while i < len(lines):
        if "|" not in lines[i]:
            i += 1
            continue
        roles = _classify_pipe_columns(_pipe_cells(lines[i]))
        values = set(roles.values())
        if not ({"ra", "dec"} <= values and {"iau_name", "name"} & values):
            i += 1
            continue
        j = _table_end(lines, i)
        for k, cells in _table_rows(lines, i, j, roles):
            name, aliases, position = _row_identity(cells, roles)
            if name is None or position is None:
                continue
            names = [name, *aliases]
            if any(seen == names and (ra, dec) == position for seen, ra, dec, _ in found):
                continue  # a further epoch of the row above
            row_text = lines[k].rstrip("\r\n")
            span = Span(start=offsets[k], end=offsets[k] + len(row_text), snippet=row_text)
            found.append((names, position[0], position[1], span))
        i = max(j, i + 1)
    return found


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
