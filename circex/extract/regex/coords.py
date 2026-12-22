"""Sexagesimal RA/Dec parser via astropy.

Accepts the common circular notations:
  - "RA = 12h34m56.7s, Dec = -23d45m12.3s"
  - "RA = 12:34:56.7, Dec = -23:45:12.3"
  - "(J2000) 12h34m56.7s -23d45m12.3s"
  - "(RA, Dec) = 14h 57m 49.59s +28d 49m 03.0s"  (combined label, space-separated)
  - Decimal degrees: "RA = 191.532, Dec = -23.7534"

Always returns decimal degrees in ICRS J2000. None if no pair is found.
"""

from __future__ import annotations

import re

import astropy.units as u
from astropy.coordinates import SkyCoord

from circex.extract.regex.context import in_spans, unrelated_spans
from circex.schema import Span

# Reusable RA / Dec value sub-patterns (shared by both pair regexes below).
# Each accepts sexagesimal (with optional interior spaces), decimal degrees, or a
# bare integer-degree fallback.
# Some circulars reach us with the degree/arcmin/arcsec symbols replaced by
# U+FFFD. Accepting it as a unit keeps a sexagesimal coordinate whole; without
# it the match stops after the degrees and the value is silently truncated.
_BAD = "\ufffd"
_DEG = rf"[d°:{_BAD}]+"
_MIN = rf"[m':{_BAD}]+"
_SEC = rf"[s\"{_BAD}]*"

# Sexagesimal written with spaces and no unit letters: "RA (J2000) = 11 09 29.61".
# It must precede the bare-degree fallback, which would otherwise match the hours
# alone and read 11h09m as 11 degrees.
_RA_SPACED = r"\d{1,2}\s+\d{1,2}\s+\d{1,2}(?:\.\d+)?"
_DEC_SPACED = r"[+\-]?\d{1,2}\s+\d{1,2}\s+\d{1,2}(?:\.\d+)?"

_RA_INNER = (
    rf"(?:\d{{1,2}}[h:{_BAD}]+\s*\d{{1,2}}[m':{_BAD}]+\s*\d{{1,2}}(?:\.\d+)?[s\"{_BAD}]*"
    rf"|{_RA_SPACED}"
    rf"|\d{{1,2}}[h:{_BAD}]+\s*\d{{1,2}}[m':{_BAD}]+"  # 12h57m, no seconds
    r"|\d{1,3}\.\d+"  # 191.532 decimal degrees
    r"|\d{1,3})"  # 191 (fallback)
)
_DEC_INNER = (
    rf"(?:[+\-]?\d{{1,2}}{_DEG}\s*\d{{1,2}}{_MIN}\s*\d{{1,2}}(?:\.\d+)?{_SEC}"
    rf"|{_DEC_SPACED}"
    rf"|[+\-]?\d{{1,2}}{_DEG}\s*\d{{1,2}}{_MIN}"  # -17d51m, no arcseconds
    r"|[+\-]?\d{1,2}\.\d+"
    r"|[+\-]?\d{1,2})"
)

# Labels, which circulars punctuate several ways: RA, R.A., R.A. (J2000).
_EPOCH = r"(?:\s*\((?:J2000(?:\.0)?|ICRS|FK5)\))?"
_RA_LABEL = r"\bR\.?\s?A\.?" + _EPOCH
_DEC_LABEL = r"\bDec(?:l)?\.?" + _EPOCH

# Interleaved labels: "RA = <ra> ... Dec = <dec>". The gap is [\s\S] rather than
# . so the pair can straddle a line break, which SVOM's discovery circulars do:
#   R.A. (J2000) = 22h37m45s
#   Dec. (J2000) = 53d14m02s
_PAIR_RE = re.compile(
    _RA_LABEL
    + r"\s*[=:]?\s*(?P<ra>"
    + _RA_INNER
    + r")[\s\S]{0,40}?"
    + _DEC_LABEL
    + r"\s*[=:]?\s*(?P<dec>"
    + _DEC_INNER
    + r")",
    re.IGNORECASE,
)

# Combined label then both values: "(RA, Dec) = <ra> <dec>" / "RA, Decl. = <ra> <dec>".
# The separator is optional because SVOM writes no "=" at all:
#   The localization of the best alert is R.A., Dec. 339.4431, 53.2195 degrees
_PAIR_COMBINED_RE = re.compile(
    r"\(?\s*" + _RA_LABEL + r"\s*,\s*" + _DEC_LABEL + r"\s*\)?\s*(?:[=:]\s*)?"
    r"(?P<ra>" + _RA_INNER + r")\s*,?\s+(?P<dec>" + _DEC_INNER + r")",
    re.IGNORECASE,
)


def _restore_units(token: str, letters: str) -> str:
    """Put back sexagesimal unit letters that arrived as U+FFFD."""
    out: list[str] = []
    seen = 0
    for ch in token:
        if ch == "\ufffd":
            if out and out[-1] in letters:
                continue  # a multi-byte symbol collapses to one letter
            if seen < len(letters):
                out.append(letters[seen])
                seen += 1
            continue
        if ch in letters:
            seen = letters.index(ch) + 1
        out.append(ch)
    return "".join(out)


_SPACED_RE = re.compile(r"^([-+]?\d{1,3})\s+(\d{1,2})\s+(\d{1,2}(?:\.\d+)?)$")


def _parse_one_ra(token: str) -> str:
    """Normalize an RA token into a string astropy can parse."""
    spaced = _SPACED_RE.match(token.strip())
    if spaced is not None:
        return "{}h{}m{}s".format(*spaced.groups())
    token = _restore_units(token.replace(" ", ""), "hms")
    if ":" in token:
        return token  # 12:34:56.7
    if "h" in token.lower():
        return token  # 12h34m56.7s
    return token  # decimal degrees


def _parse_one_dec(token: str) -> str:
    spaced = _SPACED_RE.match(token.strip())
    if spaced is not None:
        return "{}d{}m{}s".format(*spaced.groups())
    token = _restore_units(token.replace(" ", ""), "dms")
    # Replace ASCII colons with explicit DMS letters if it's sexagesimal; SkyCoord
    # accepts colons only with explicit unit hints.
    return token


def parse_coords(text: str) -> tuple[float, float] | None:
    """Find the first RA/Dec pair in text and return (ra_deg, dec_deg) ICRS J2000."""
    result = parse_coords_with_span(text)
    return result[0] if result is not None else None


# A circular states positions for things that are not the transient: the host
# galaxy, an unrelated galaxy the slit crossed, or the boresight of an instrument
# that saw nothing. Whichever anchor sits nearest before the coordinates owns them.
_NOT_TRANSIENT_RE = re.compile(
    r"\b(?:host|nearby|neighbou?ring|foreground|companion)\s+galax(?:y|ies)"
    r"|\bgalaxy\s+candidate"
    r"|\b(?:reference|comparison|field|standard)\s+stars?"
    r"|\bfield\s+of\s+view|\bFOV\b|\bboresight"
    r"|\b(?:latitude|longitude)\b",
    re.I,
)
_IS_TRANSIENT_RE = re.compile(
    r"\b(?:afterglow|counterpart|transient|burst|source|positions?|detected"
    r"|optical|X-ray|radio)\b",
    re.I,
)
_ANCHOR_WINDOW = 160


def _describes_transient(text: str, at: int) -> bool:
    """Whether the nearest preceding anchor marks these coordinates as the transient's."""
    before = text[max(0, at - _ANCHOR_WINDOW) : at]
    others = _NOT_TRANSIENT_RE.findall(before)
    if not others:
        return True
    nearest = before.rfind(others[-1])
    return any(m.start() > nearest for m in _IS_TRANSIENT_RE.finditer(before))


def _is_sexagesimal(ra_token: str, dec_token: str) -> bool:
    return bool(re.search(r"[hHmMsSdDoO':\"°]", ra_token + dec_token))


def _pair_degrees(match: re.Match[str]) -> tuple[float, float] | None:
    """The (ra, dec) a pair match states, in decimal degrees."""
    ra_token = _parse_one_ra(match.group("ra"))
    dec_token = _parse_one_dec(match.group("dec"))
    try:
        if _is_sexagesimal(ra_token, dec_token):
            coord = SkyCoord(ra_token, dec_token, unit=(u.hourangle, u.deg), frame="icrs")
        else:
            coord = SkyCoord(float(ra_token), float(dec_token), unit=(u.deg, u.deg), frame="icrs")
    except Exception:
        return None
    return float(coord.ra.deg), float(coord.dec.deg)


def parse_coords_with_span(
    text: str,
) -> tuple[tuple[float, float], Span] | None:
    """Same as parse_coords, but also return a Span covering the RA/Dec match.

    A pair inside a passage about a source the circular calls unrelated is
    passed over for the next one: that position is not the transient's.
    """
    unrelated = unrelated_spans(text)
    match = None
    for pattern in (_PAIR_RE, _PAIR_COMBINED_RE):
        for candidate in pattern.finditer(text):
            if in_spans(candidate.start(), unrelated):
                continue
            if _describes_transient(text, candidate.start()):
                match = candidate
                break
        if match is not None:
            break
    if not match:
        return None

    degrees = _pair_degrees(match)
    if degrees is None:
        return None
    span = Span(start=match.start(), end=match.end(), snippet=match.group(0))
    return degrees, span


# ---- the uncertainty a circular states for a position ----
#
# Without one a position is taken for a point, and an error circle of a degree
# or more becomes a source on Fritz. The phrasings, from a survey of the
# circulars that carry coordinates:
#
#   Fermi GBM  "RA = 352.3, Dec = -45.4 (J2000 degrees, ...), with a statistical
#               uncertainty of 15.4 degrees."
#   Fermi LAT  "RA, Dec = 98.59, -29.37 (degrees, J2000)\n\nwith an error radius
#               of 0.26 deg (90% containment, statistical error only)."
#   IceCube    "RA = 320.45 (+1.59, -1.35) deg, Decl. = 24.58 (+1.68, -1.56) deg
#               90% PSF containment"
#   EP         "R.A. = 33.939 deg, DEC = 17.759 deg (J2000) with an uncertainty
#               of 3 arcmin in radius"
#   SVOM       "with a 90% confidence level (C.L.) radius of 9.81 arcmin",
#              "with a 90% C.L. radius of 89” (including 25 arcseconds ...)",
#              "with an uncertainty of 0.5\"."
#   GECAM      "Err: 5.64 deg (1-sigma, statistical only)", "Error = 3.7 degrees"
#   EP-FXT     "Localization error radius = 10 arcsec"
#   SYSU       "(RA, Dec = 35.5409, -0.6357 deg, J2000; 10 arcsec uncertainty at
#               90% confidence; ...)"
#   D50        "(RA, Dec (J2000) = 96.414, +64.556 deg, r = 3.1')"
#   VLA        "Dec (J2000): -29:32:43.16 +/- 0.10 arcseconds"
#   MASTER     "RA, Dec = 98.59, -29.37 +-0.26 (J2000)"
#   Swift      "with an uncertainty of 3.5 arcseconds (radius, 90% containment)",
#              "with an estimated uncertainty of 0.61 arc sec."
#
# Every form carries an angular unit except MASTER's, which states the error
# straight after decimal degrees and so in degrees. A number with no angular
# unit ("a systematic uncertainty of 0.05 mag", "an error of 2 s") is never
# read as a radius.

_NUMBER = r"(?:\d+(?:\.\d+)?|\.\d+)"
# Longest spellings first, so '' is two primes and not one, and "arcsec" is not
# cut short at "arc".
_ANGLE_UNIT = (
    r"(?:arc\s*-?\s*min(?:ute)?s?|amin"
    r"|arc\s*-?\s*sec(?:ond)?s?|asec"
    r"|deg(?:ree)?s?"
    r"|''|′′|[°′″\"”'’])(?![A-Za-z])"
)
_ABOUT = (
    r"(?:(?:about|approximately|approx\.?|roughly|(?:less|better|smaller)\s+than"
    r"|~|≈|∼|<|≲|≤)\s*)?"
)
_QUALIFIER = (
    r"(?P<qual>(?:(?:positional|position|localization|localisation|statistical"
    r"|systematic|total|combined|estimated)(?:\s+and\s+|\s*\+\s*|\s+))*)"
)
_KEYWORD = (
    r"(?:error\s+(?:radius|circle|box)(?:\s+radius)?|containment\s+radius"
    r"|uncertaint(?:y|ies)|accuracy|err(?:or)?|radius)"
)

# "with a statistical uncertainty of 15.4 degrees", "radius of 9.81 arcmin",
# "ERR= 2.42 arcmins", "Err: 5.64 deg".
_KEYWORD_FIRST_RE = re.compile(
    r"\b"
    + _QUALIFIER
    + _KEYWORD
    + r"\b\s*(?:(?:of|is|=|:|equals?)\s*)?"
    + _ABOUT
    + r"(?P<value>"
    + _NUMBER
    + r")\s*(?P<unit>"
    + _ANGLE_UNIT
    + r")",
    re.IGNORECASE,
)

# "10 arcsec uncertainty at 90% confidence", "a 20 arcsec error radius".
_VALUE_FIRST_RE = re.compile(
    r"(?<![\w.])(?P<value>"
    + _NUMBER
    + r")\s*(?P<unit>"
    + _ANGLE_UNIT
    + r")[ \t]*(?:\(?\s*\d+(?:\.\d+)?\s*%\s*(?:C\.?L\.?|confidence|containment)?\s*\)?[ \t]*)?"
    + _QUALIFIER
    + r"(?:error\s+(?:radius|circle|box)|uncertaint(?:y|ies)|radius|error)\b",
    re.IGNORECASE,
)

# "r = 3.1'": a radius written as a variable, which only an angular unit tells
# apart from an r-band magnitude.
_RADIUS_VARIABLE_RE = re.compile(
    r"(?<![\w'′])r\s*=\s*" + _ABOUT + r"(?P<value>" + _NUMBER + r")\s*(?P<unit>" + _ANGLE_UNIT + ")"
)

# Per-coordinate errors: "(+1.59, -1.35) deg", "(+1.10 -1.01 deg 90% PSF".
_ASYMMETRIC_RE = re.compile(
    r"(?<![\w.])\(?\s*(?P<a>[+\-−]\s*" + _NUMBER + r")\s*(?:" + _ANGLE_UNIT + r")?\s*[,/]?\s*"
    r"(?P<b>[+\-−]\s*" + _NUMBER + r")\s*\)?\s*(?P<unit>" + _ANGLE_UNIT + ")"
)

_PLUS_MINUS = r"(?:±|\+/-|\+/−|\+-|\+−)"
_SYMMETRIC_RE = re.compile(
    _PLUS_MINUS + r"\s*(?P<value>" + _NUMBER + r")\s*(?P<unit>" + _ANGLE_UNIT + ")",
    re.IGNORECASE,
)
# MASTER's unitless error, read only where it directly follows the declination.
_BARE_PLUS_MINUS_RE = re.compile(r"\s*" + _PLUS_MINUS + r"\s*(?P<value>" + _NUMBER + r")(?![\d.])")

# An angle in the same clause as these words measures something other than the
# position's own error: "within the reported 9.81 arcmin 90% confidence region",
# "a search radius of 5 arcmin", "a 2.0-arcsec-diameter aperture".
_NOT_OWN_ERROR_RE = re.compile(
    r"\b(?:within|inside|outside|beyond|search\w*|aperture|from|away|offset|separat\w*"
    r"|distance)\b",
    re.IGNORECASE,
)

# How far past a pair its uncertainty may be stated. The longest real gap is
# GBM's "(J2000 degrees, equivalent to J2000 23h 29m, -45d 23'), with a
# statistical uncertainty of", well inside this.
_ERROR_WINDOW = 300
_PARAGRAPH_BREAK_RE = re.compile(r"\n[ \t\r\f\v]*\n")
# A restatement of the same position in other units ("which is equivalent to:"
# then the sexagesimal form) is not the next position; rounding is all that
# separates the two.
_SAME_POSITION_DEG = 0.02


def _unit_to_degrees(value: float, unit: str) -> float:
    unit = unit.lower().replace(" ", "").replace("-", "")
    if unit.startswith(("arcmin", "amin")) or unit in ("'", "′", "’"):
        return value / 60.0
    if unit.startswith(("arcsec", "asec")) or unit in ("''", "′′", '"', "”", "″"):
        return value / 3600.0
    return value


def _clause_before(text: str, at: int, lo: int) -> str:
    """Text from the start of the clause holding offset `at` up to it."""
    start = max(text.rfind(sep, lo, at) for sep in (". ", ".\n", ";", ",", "(", "\n"))
    return text[max(start, lo) : at]


def _own_pair(text: str, span: Span) -> re.Match[str] | None:
    """The pair match `span` was cut from, recovered from its offsets."""
    for pattern in (_PAIR_RE, _PAIR_COMBINED_RE):
        match = pattern.match(text, span.start)
        if match is not None and match.end() == span.end:
            return match
    return None


def _error_region_end(text: str, span: Span, own: re.Match[str] | None) -> int:
    """Where the text that can speak for this pair's uncertainty stops."""
    end = min(len(text), span.end + _ERROR_WINDOW)
    # At most one paragraph break: "(degrees, J2000)\n\nwith an error radius of".
    breaks = list(_PARAGRAPH_BREAK_RE.finditer(text, span.end, end))
    if len(breaks) > 1:
        end = breaks[1].start()

    own_degrees = _pair_degrees(own) if own is not None else None
    for pattern in (_PAIR_RE, _PAIR_COMBINED_RE):
        for nxt in pattern.finditer(text, span.end, end):
            degrees = _pair_degrees(nxt)
            if (
                own_degrees is not None
                and degrees is not None
                and abs(degrees[0] - own_degrees[0]) < _SAME_POSITION_DEG
                and abs(degrees[1] - own_degrees[1]) < _SAME_POSITION_DEG
            ):
                continue
            end = min(end, nxt.start())
            break
    return end


def parse_position_error(text: str, span: Span) -> float | None:
    """The uncertainty [deg] a circular states for the coordinate pair at `span`.

    Read from the pair's own text and what follows it, up to the next position,
    a second paragraph break, or a few hundred characters. Per-coordinate errors
    are folded into one circular radius by taking the largest, which never
    understates the region. None when the circular states no uncertainty.
    """
    own = _own_pair(text, span)
    end = _error_region_end(text, span, own)

    # A keyword phrase is the circular telling us the radius; take the first.
    # It follows the pair: inside it, "-54.4603 deg" is the declination.
    found: list[tuple[int, float]] = []
    for pattern in (_KEYWORD_FIRST_RE, _VALUE_FIRST_RE, _RADIUS_VARIABLE_RE):
        for match in pattern.finditer(text, span.end, end):
            qualifier = (match.groupdict().get("qual") or "").lower()
            if "systematic" in qualifier and not re.search(
                r"statistical|total|combined", qualifier
            ):
                continue  # a systematic term on its own is a component, not the radius
            if _NOT_OWN_ERROR_RE.search(_clause_before(text, match.start(), span.start)):
                continue
            degrees = _unit_to_degrees(float(match.group("value")), match.group("unit"))
            found.append((match.start(), degrees))
            break
    if found:
        degrees = min(found)[1]
        return degrees if 0.0 < degrees <= 180.0 else None

    # Errors written beside each coordinate: the largest bounds them all. A
    # signed coordinate is not one ("RA = +12.3, Dec = -45.6 deg" reads as a
    # plus and a minus followed by a unit), so the values themselves are skipped.
    values = (
        [(own.start("ra"), own.end("ra")), (own.start("dec"), own.end("dec"))]
        if own is not None
        else []
    )
    errors: list[float] = []
    for match in _ASYMMETRIC_RE.finditer(text, span.start, end):
        if any(lo <= match.start("a") < hi or lo <= match.start("b") < hi for lo, hi in values):
            continue
        signs = {match.group("a").lstrip()[0], match.group("b").lstrip()[0]}
        if "+" not in signs or not signs - {"+"}:
            continue  # one error each way, not two numbers that happen to be signed
        for key in ("a", "b"):
            value = float(re.sub(r"[+\-−\s]", "", match.group(key)))
            errors.append(_unit_to_degrees(value, match.group("unit")))
    for match in _SYMMETRIC_RE.finditer(text, span.start, end):
        errors.append(_unit_to_degrees(float(match.group("value")), match.group("unit")))
    decimal = own is not None and not _is_sexagesimal(
        _parse_one_ra(own.group("ra")), _parse_one_dec(own.group("dec"))
    )
    if not errors and decimal:
        bare = _BARE_PLUS_MINUS_RE.match(text, span.end)
        if bare is not None:
            errors.append(float(bare.group("value")))
    errors = [e for e in errors if 0.0 < e <= 180.0]
    return max(errors) if errors else None


# IPN triangulation error box, as the Konus-Wind/IPN circulars write it:
#
#     RA(2000), deg                 Dec(2000), deg
#    ---------------------------------------------
#    Center:
#     350.841 (23h 23m 22s) +12.853 (+12d 51' 11")
#
# The decimal degrees come first on the line, with the sexagesimal form in
# parentheses after each. These circulars carry the only position an IPN- or
# Konus-localized burst gets, so without this they extract no position at all.
_IPN_CENTER_RE = re.compile(
    r"Center:\s*\n\s*(?P<ra>\d{1,3}\.\d+)\s*(?:\([^)]*\))?\s*"
    r"(?P<dec>[+\-−]?\d{1,2}\.\d+)",
    re.IGNORECASE,
)

# "its maximum dimension is 2.45 deg (the minimum one is 19 arcmin)"
_IPN_DIMENSION_RE = re.compile(
    r"maximum\s+dimension\s+is\s+(?P<amaj>\d+(?:\.\d+)?)\s*(?P<amaj_unit>deg|arcmin)"
    r"(?:[^.]{0,60}?minimum\s+one\s+is\s+(?P<amin>\d+(?:\.\d+)?)\s*(?P<amin_unit>deg|arcmin))?",
    re.IGNORECASE,
)

_ARCMIN_PER_DEG = 60.0


def _to_degrees(value: str, unit: str) -> float:
    return float(value) / _ARCMIN_PER_DEG if unit.lower() == "arcmin" else float(value)


def parse_ipn_error_box(text: str) -> tuple[float, float, list[float] | None] | None:
    """Centre and extent of an IPN error box, as (ra, dec, [semi-major, semi-minor]).

    The extent is the stated box dimensions halved, in degrees; None when the
    circular gives a centre but no dimensions.
    """
    centre = _IPN_CENTER_RE.search(text)
    if centre is None:
        return None
    ra = float(centre.group("ra"))
    dec = float(centre.group("dec").replace("−", "-"))
    if not (0.0 <= ra <= 360.0 and -90.0 <= dec <= 90.0):
        return None

    extent: list[float] | None = None
    dims = _IPN_DIMENSION_RE.search(text)
    if dims is not None:
        amaj = _to_degrees(dims.group("amaj"), dims.group("amaj_unit")) / 2.0
        extent = [amaj]
        if dims.group("amin"):
            extent.append(_to_degrees(dims.group("amin"), dims.group("amin_unit")) / 2.0)
    return ra, dec, extent


def parse_ipn_error_box_with_span(
    text: str,
) -> tuple[tuple[float, float, list[float] | None], Span] | None:
    """Same as parse_ipn_error_box, plus the Span covering the centre line."""
    result = parse_ipn_error_box(text)
    if result is None:
        return None
    match = _IPN_CENTER_RE.search(text)
    assert match is not None  # parse_ipn_error_box just matched it
    return result, Span(start=match.start(), end=match.end(), snippet=match.group(0))
