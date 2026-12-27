"""X-ray and gamma-ray photometry: energy flux over a stated band.

High-energy circulars report a band-integrated energy flux ("The derived
0.5-10 keV upper limit is about 1.0e-13 erg cm^-2 s^-1"), so neither `filter`
nor `mag` applies and the band is identified by its energy range.

Two neighbouring quantities share the word "erg" and are not photometry: a
fluence carries no per-second term (erg cm^-2) and a luminosity no per-area term
(erg s^-1). Both are rejected by requiring cm^-2 and s^-1 in the unit.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

from circex.extract.regex.mag_table import _contaminant_ranges, _in_ranges
from circex.extract.timing import apply_epoch, is_date_only, stated_epochs
from circex.schema import CircularExtraction, PhotometryExt, Span

# Instrument mention -> bandpass. The instrument names the band far more
# reliably than the quoted energy range, which overlaps across missions:
# 0.5-10 keV fits EP-FXT, SVOM MXT and Swift XRT equally well.
_INSTRUMENT_BANDPASS: Final[tuple[tuple[str, str], ...]] = (
    (r"EP[-/\s]?WXT|\bWXT\b", "epwxt"),
    (r"EP[-/\s]?FXT|\bFXT\b", "epfxt"),
    (r"SVOM[-/\s]?MXT|\bMXT\b", "svommxt"),
    (r"ECLAIRs", "svomeclairs"),
    (r"SVOM[-/\s]?GRM|\bGRM\b", "svomgrm"),
    (r"Swift[-/\s]?XRT|\bXRT\b", "swiftxrt"),
    (r"NICER|\bXTI\b", "nicerxti"),
    # Hard X-ray and gamma-ray monitors.
    (r"Swift[-/\s]?BAT|\bBAT\b", "swiftbat"),
    (r"Fermi[-/\s]?GBM|\bGBM\b", "fermigbm"),
    (r"Fermi[-/\s]?LAT|\bLAT\b", "fermilat"),
    (r"Konus[-\s]?Wind|\bKonus\b", "konus"),
    (r"SPI[-/\s]?ACS", "integralacs"),
    (r"IBIS[/\s]?ISGRI|\bISGRI\b|\bIBIS\b", "integralibis"),
    (r"JEM[-\s]?X", "integraljemx"),
    (r"CGBM|\bCALET\b", "caletcgbm"),
    (r"NuSTAR", "nustar"),
    # Not the sources MAXI discovered, "MAXI J1957+032" (GCN 40375).
    (r"MAXI[-/\s]?GSC|\bMAXI\b(?!\s*J\d)", "maxigsc"),
)
_INSTRUMENT_RE: Final[tuple[tuple[re.Pattern[str], str], ...]] = tuple(
    (re.compile(pattern, re.IGNORECASE), band) for pattern, band in _INSTRUMENT_BANDPASS
)

# The fallback used when no instrument is named. Soft X-ray instruments cover
# nearly the same range, so the quoted band separates them hardly at all and the
# fallback resolves to Swift XRT, which reports most of the soft X-ray fluxes in
# the archive. Every other instrument has to be named: a 0.3-10 keV range is no
# evidence that EP observed, least of all in a circular predating its launch.
_BANDPASS_ENERGY: Final[tuple[tuple[float, float, str], ...]] = ((0.2, 12.4, "swiftxrt"),)

# "1.0e-13", "4 x 10^-14", "5e-7", "2.3 x 10-12"
_NUM = r"\d+(?:\.\d+)?(?:\s*[eE]\s*[-+]?\d+|\s*[x×]\s*10\s*[\^]?\s*[-+]?\d+)?"

# The unit must carry both cm^-2 and s^-1: a fluence (erg cm^-2) and a
# luminosity (erg s^-1) are not photometry.
_UNIT_RE = re.compile(
    r"erg\s*(?:/|\s)?\s*cm\s*[\^]?\s*-?\s*2\s*(?:/|\s)?\s*s\s*[\^]?\s*-?\s*1?"
    r"|erg\s*/\s*cm\s*\^?\s*2\s*/\s*s",
    re.IGNORECASE,
)

_BAND_RE = re.compile(
    r"(?P<lo>\d+(?:\.\d+)?)\s*[-–]\s*(?P<hi>\d+(?:\.\d+)?)\s*(?P<unit>keV|MeV|GeV)",
    re.IGNORECASE,
)

_VALUE_RE = re.compile(rf"(?P<val>{_NUM})", re.IGNORECASE)
_LIMIT_RE = re.compile(
    r"upper[\s-]?limit|\blimits?\b|not\s+detected|did\s+not\s+detect"
    r"|no\s+significant|non[\s-]?detection|no\s+(?:new\s+)?(?:X-ray\s+)?source",
    re.IGNORECASE,
)
_SIGMA_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[-\s]?sigma", re.IGNORECASE)
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")

_KEV: Final[dict[str, float]] = {"kev": 1.0, "mev": 1.0e3, "gev": 1.0e6}

# Parenthesised or +/- uncertainties sitting between the value and its unit.
_ERROR_GROUP_RE = re.compile(
    r"\(\s*[+\-±][^)]*\)|\(\s*\+/-[^)]*\)|\s*(?:\+/-|±)\s*" + _NUM,
    re.IGNORECASE,
)

# An energy flux outside this range is a parse failure, not a measurement.
_PLAUSIBLE_FLUX: Final[tuple[float, float]] = (1.0e-20, 1.0e-2)


def _to_float(token: str) -> float | None:
    """Parse '4 x 10^-14', '1.0e-13' or '2.3' into a float."""
    text = re.sub(r"\s+", "", token)
    text = re.sub(r"[x×]10\^?", "e", text, flags=re.IGNORECASE)
    try:
        return float(text)
    except ValueError:
        return None


def bandpass_for_instrument(text: str) -> str | None:
    """Bandpass of the first instrument named in `text`, by position.

    Position matters: a follow-up circular opens with the instrument that
    observed and mentions others later as context, so GCN 45497 reads "EP-FXT
    performed a follow-up observation ... within the 2.4 arcmin radius of the
    EP-WXT position", where the flux belongs to FXT and WXT only supplied the
    localization.
    """
    best: tuple[int, str] | None = None
    for pattern, band in _INSTRUMENT_RE:
        match = pattern.search(text)
        if match is not None and (best is None or match.start() < best[0]):
            best = (match.start(), band)
    return best[1] if best is not None else None


# The band each instrument observes, in keV. An instrument whose band covers
# little of a flux's stated range did not measure it: "detected by Fermi/GBM
# (...), Fermi/LAT (...) and SVOM/GRM" (GCN 43663) names the triggers of a burst
# whose 0.5-10 keV fluxes EP-FXT measured.
_INSTRUMENT_KEV: Final[dict[str, tuple[float, float]]] = {
    "epwxt": (0.5, 4.0),
    "epfxt": (0.3, 10.0),
    "svommxt": (0.2, 10.0),
    "swiftxrt": (0.3, 10.0),
    "nicerxti": (0.2, 12.0),
    "swiftbat": (15.0, 150.0),
    "fermigbm": (8.0, 4.0e4),
    "fermilat": (2.0e4, 3.0e8),
    "konus": (20.0, 1.5e4),
    "integralacs": (80.0, 1.0e4),
    "integralibis": (15.0, 1.0e4),
    "integraljemx": (3.0, 35.0),
    "caletcgbm": (7.0, 2.0e4),
    "nustar": (3.0, 79.0),
    "maxigsc": (2.0, 30.0),
    "svomeclairs": (4.0, 150.0),
    "svomgrm": (15.0, 5.0e3),
}
_MIN_BAND_COVER: Final[float] = 0.3
_MAX_LOW_EDGE_RATIO: Final[float] = 3.0

# A mention naming where the transient was first seen or localized names the
# trigger, not the instrument a later flux was measured with: "detected by the
# Wide-field X-ray Telescope (WXT) ... at 2026-10-15T13:15:36" and "within the
# EP/WXT error circle" in GCN 45969, whose fluxes are EP-FXT's; "also detected
# as GRB 250311A by MAXI" in GCN 39700.
_CONTEXT_BEFORE_RE = re.compile(
    r"\b(?:detected|discovered|triggered|triggers?|identified|localized|localised|detections?)\b"
    r"(?:\s+[\w,()/-]+){0,10}?\s+by\s+(?:the\s+)?(?:(?:[\w/-]+|\([^()]*\))(?:\s*,)?\s+){0,8}?\(?\Z"
    # "The transient triggered the Wide-field X-ray Telescope (WXT)" (GCN 46366).
    r"|\btriggered\s+(?:the\s+)?(?:[\w-]+\s+){0,4}\(?\Z"
    # "compared to the flux reported by previous MXT observations" (GCN 40027).
    r"|\b(?:reported\s+by|compared\s+(?:to|with)|than|previous|earlier|prior)\b"
    r"(?:\s+[\w/-]+){0,4}?\s+\Z",
    re.IGNORECASE,
)
_CONTEXT_AFTER_RE = re.compile(
    r"[\s)\]-]*(?:(?:error|uncertainty)\s+(?:circle|region|box)|positions?|locali[sz]ations?"
    r"|triggers?|triggered|detections?|detected|discovered|alerts?|uncertainty|region"
    r"|cent(?:re|er)|radius)\b",
    re.IGNORECASE,
)


def _covers(band: str, lo_kev: float, hi_kev: float) -> bool:
    """Whether `band`'s instrument observes enough of [lo, hi] to have measured a flux there.

    Its band has to cover a good part of the range and reach down near the
    range's low end: ECLAIRs (4-150 keV) overlaps 0.3-10 keV, but a soft X-ray
    flux is not one it measures.
    """
    known = _INSTRUMENT_KEV.get(band)
    if known is None:
        return True
    overlap = min(hi_kev, known[1]) - max(lo_kev, known[0])
    covered = overlap > 0 and overlap >= _MIN_BAND_COVER * (hi_kev - lo_kev)
    return covered and known[0] <= _MAX_LOW_EDGE_RATIO * lo_kev


def _is_context(text: str, start: int, end: int) -> bool:
    """Whether the instrument mention at text[start:end] names a trigger or a localization."""
    if _CONTEXT_BEFORE_RE.search(text, max(0, start - 160), start):
        return True
    return _CONTEXT_AFTER_RE.match(text, end) is not None


@dataclass(frozen=True)
class _Mention:
    start: int
    band: str
    context: bool


def _mentions(text: str) -> list[_Mention]:
    """Every instrument mention in `text`, by position, each read for context once."""
    found = [
        _Mention(m.start(), band, _is_context(text, m.start(), m.end()))
        for pattern, band in _INSTRUMENT_RE
        for m in pattern.finditer(text)
    ]
    return sorted(found, key=lambda mention: mention.start)


def _bandpass_for_clause(
    mentions: list[_Mention], start: int, end: int, lo_kev: float, hi_kev: float
) -> str | None:
    """The instrument that measured the flux in the clause text[start:end].

    The first instrument the clause names, else the first the circular names,
    unless that mention only says where the transient was first seen or
    localized, or names an instrument whose band misses the flux's: then the
    observer is the one the clause names otherwise, else the nearest named
    before it (a circular reporting a detection and then a follow-up gives
    each its own paragraph, GCN 45069). With none before, the trigger's own
    flux follows its detection (GCN 44690), so the first mention stands if
    its band fits, and only then is the first observer named after taken.
    """
    inside_all = [m for m in mentions if start <= m.start < end]
    first = inside_all[0] if inside_all else (mentions[0] if mentions else None)
    if first is None:
        return None
    fits = _covers(first.band, lo_kev, hi_kev)
    if not first.context and fits:
        return first.band
    observers = [m for m in mentions if not m.context and _covers(m.band, lo_kev, hi_kev)]
    inside = [m.band for m in observers if start <= m.start < end]
    before = [m.band for m in observers if m.start < start]
    after = [m.band for m in observers if m.start >= end]
    if inside:
        return inside[0]
    if before:
        return before[-1]
    if fits or not after:
        return first.band
    return after[0]


def bandpass_for_band(lo_kev: float, hi_kev: float) -> str | None:
    """Bandpass whose energy range best overlaps [lo, hi], or None."""
    best, best_overlap = None, 0.0
    for b_lo, b_hi, name in _BANDPASS_ENERGY:
        overlap = min(hi_kev, b_hi) - max(lo_kev, b_lo)
        if overlap <= 0:
            continue
        fraction = overlap / (max(hi_kev, b_hi) - min(lo_kev, b_lo))
        if fraction > best_overlap + 1e-9:
            best, best_overlap = name, fraction
    return best if best_overlap >= 0.5 else None


def parse_xray_with_spans(text: str) -> list[tuple[PhotometryExt, Span]]:
    """X-ray energy-flux rows with Spans into the source text.

    One row per clause that states a flux, its unit, and an energy band. A
    clause missing any of the three yields nothing.
    """
    if _UNIT_RE.search(text) is None:
        return []
    excluded = _contaminant_ranges(text)
    mentions = _mentions(text)
    out: list[tuple[PhotometryExt, Span]] = []
    offset = 0
    for clause in _CLAUSE_SPLIT_RE.split(text):
        start = text.index(clause, offset)
        offset = start + len(clause)
        if _in_ranges(start, excluded):
            continue
        row = _parse_clause(clause, start, mentions)
        if row is not None:
            out.append((row, Span(start=start, end=start + len(clause), snippet=clause)))
    return out


def _parse_clause(clause: str, offset: int, mentions: list[_Mention]) -> PhotometryExt | None:
    unit = _UNIT_RE.search(clause)
    if unit is None:
        return None
    band = _BAND_RE.search(clause)
    if band is None:
        return None
    scale = _KEV[band.group("unit").lower()]
    lo = float(band.group("lo")) * scale
    hi = float(band.group("hi")) * scale
    if lo >= hi:
        return None

    # The flux value is the last number before the unit, once the energy band and
    # any uncertainty have been removed: "3.5e-12 +/- 2.1e-12" must not yield the
    # error, and "2.6 (+1.1, -0.9) e-14" must rejoin its mantissa and exponent.
    head = clause[: unit.start()]
    if band.end() <= unit.start():
        head = head[: band.start()] + " " * (band.end() - band.start()) + head[band.end() :]
    head = _ERROR_GROUP_RE.sub(" ", head)
    values = [v for v in (_to_float(m.group("val")) for m in _VALUE_RE.finditer(head)) if v]
    if not values:
        return None
    value = values[-1]
    if not _PLAUSIBLE_FLUX[0] < abs(value) < _PLAUSIBLE_FLUX[1]:
        return None

    is_limit = _LIMIT_RE.search(clause) is not None
    sigma_match = _SIGMA_RE.search(clause)
    bandpass = _bandpass_for_clause(mentions, offset, offset + len(clause), lo, hi)
    if bandpass is None:
        bandpass = bandpass_for_band(lo, hi)

    row = PhotometryExt(
        energy_band_kev=[lo, hi],
        bandpass=bandpass,
        mag_system="AB",
    )
    if is_limit:
        row.limiting_energy_flux = value
        row.limiting_mag_sigma = float(sigma_match.group(1)) if sigma_match else 3.0
    else:
        row.energy_flux = value
    row.is_detection = not is_limit
    return row


def resolve_xray_epochs(extraction: CircularExtraction, body: str) -> int:
    """Time each X-ray row from the exposure stated last before it, in place.

    A circular reporting an EP-WXT detection and then its EP-FXT follow-up
    states both times, each before its own flux: "The transient started at
    2026-06-28T10:04:53 ... flux is 7.18e-11" and then "EP-FXT performed a
    follow-up observation ... starting at 2026-06-29T09:55:12 ... flux is
    1.61e-13" (GCN 45069). The single circular-level epoch put the FXT fluxes a
    day early, at the WXT trigger. A circular stating one time has nothing to
    choose between and is left alone. Only clock times count: a bare date is
    the day of an earlier observation the circular cites ("Our FXT
    observation on 2026-10-10 revealed ...", GCN 45996), a clock time's own
    date written apart from it, or one end of a window ("between 22:21 UT on
    2025 April 7 and 03:36 UT on 2025 April 8", GCN 40130). Returns how many
    rows were re-timed.
    """
    if not any(row.energy_band_kev is not None for row in extraction.photometry):
        return 0
    epochs = [(pos, pair) for pos, pair in stated_epochs(body) if not is_date_only(pair[1])]
    if len({round(pair[0], 5) for _, pair in epochs}) < 2:
        return 0
    timed = 0
    for index, row in enumerate(extraction.photometry):
        if row.energy_band_kev is None:
            continue
        span = extraction.provenance.get(f"photometry[{index}]")
        if span is None:
            continue
        before = [pair for pos, pair in epochs if pos < span.start]
        if not before:
            continue
        pair = before[-1]
        if row.obs_mjd is not None and abs(row.obs_mjd - pair[0]) < 1e-6:
            continue
        apply_epoch(row, pair)
        timed += 1
    return timed
