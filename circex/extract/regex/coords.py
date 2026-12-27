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

import math
import re
from typing import Final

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
# The same goes for the typographic minute and second marks, primes or curly
# quotes: GCN 40361's "+29° 13′ 02.7" was read as Dec +29 and moved GRB
# 250506A 13 arcmin; "Dec(J2000) = -22° 26′ 41.8″" (Swift-XRT, GCN 39437) and
# "Dec. = +32° 28’ 20”" (SVOM, GCN 41131) were cut to whole degrees.
_BAD = "\ufffd"
_PRIMES = "′’ʹ"
_SECONDS = "″”ʺ"
_DEG = rf"[d°:{_BAD}]+"
_MIN = rf"[m':{_PRIMES}{_BAD}]+"
_SEC = rf"[s\"{_SECONDS}{_BAD}]*"

# Sexagesimal written with spaces and no unit letters: "RA (J2000) = 11 09 29.61".
# It must precede the bare-degree fallback, which would otherwise match the hours
# alone and read 11h09m as 11 degrees.
_RA_SPACED = r"\d{1,2}\s+\d{1,2}\s+\d{1,2}(?:\.\d+)?"
_DEC_SPACED = r"[+\-]?\d{1,2}\s+\d{1,2}\s+\d{1,2}(?:\.\d+)?"

_RA_INNER = (
    rf"(?:\d{{1,2}}[h:{_BAD}]+\s*\d{{1,2}}{_MIN}\s*\d{{1,2}}(?:\.\d+)?{_SEC}"
    rf"|{_RA_SPACED}"
    rf"|\d{{1,2}}[h:{_BAD}]+\s*\d{{1,2}}{_MIN}"  # 12h57m, no seconds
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


# Astropy reads primes as minutes and seconds but not curly quotes.
_ASCII_MARKS = str.maketrans({"′": "'", "’": "'", "ʹ": "'", "″": '"', "”": '"', "ʺ": '"'})


def _parse_one_ra(token: str) -> str:
    """Normalize an RA token into a string astropy can parse."""
    spaced = _SPACED_RE.match(token.strip())
    if spaced is not None:
        return "{}h{}m{}s".format(*spaced.groups())
    token = _restore_units(token.replace(" ", "").translate(_ASCII_MARKS), "hms")
    if ":" in token:
        return token  # 12:34:56.7
    if "h" in token.lower():
        return token  # 12h34m56.7s
    return token  # decimal degrees


def _parse_one_dec(token: str) -> str:
    spaced = _SPACED_RE.match(token.strip())
    if spaced is not None:
        return "{}d{}m{}s".format(*spaced.groups())
    token = _restore_units(token.replace(" ", "").translate(_ASCII_MARKS), "dms")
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
    r"|\b(?:latitude|longitude)\b"
    r"|\bminor\s+planets?\b|\basteroids?\b",
    re.I,
)
_IS_TRANSIENT_RE = re.compile(
    r"\b(?:afterglow|counterpart|transient|burst|source|positions?|detected"
    r"|optical|X-ray|radio)\b",
    re.I,
)
_ANCHOR_WINDOW = 160

# Words directly before a pair that name it as something else's, whatever was
# said earlier in the sentence:
#   a pointing   "At the time of the merger, Astrosat's nominal pointing is
#                 RA,DEC = 00:46:53.8, 42:11:36.4" (GCN 41443), "the Glowbug
#                 boresight was pointed towards", "I pointed at the coordinates",
#                 "DDOTI automatically pointed the region centred in"
#   a field      "Based on the coordinates of the field center (RA=..." (GCN
#                 39353), "we managed to image the field centered at position"
#   a galaxy     "we do note a bright galaxy at (RA=..." (GCN 39218), "the bright
#                 galaxy PSO J348.1125+41.2291, centered at" (GCN 44417)
#   a catalogued "Source 1: EPF_J180814.9-384246 (1eRASS J180815.0-384254)"
#   source       (GCN 40300)
# A field centred on another position ("centred on the XRT position") restates
# that position, which may well be the transient's, so it is not one of these.
_FIELD_WORD = r"(?:field|tile|frame|image|mosaic|pointing)s?"
_LABEL_END = r"\s*(?:[:=(]\s*)?$"
_LABELLED_OTHER_RE = re.compile(
    r"(?:\b(?:point(?:ed|ing)|boresight|attitude|optical\s+axis)"
    r"(?:\s+(?:is|was|were|at|to|towards|in|on|the|a|its|direction|axis|position|region"
    r"|field|area|cent(?:er|re|ered|red)|coordinates?))*"
    r"|\b" + _FIELD_WORD + r"\s+cent(?:er|re)s?(?:\s+(?:is|was|at))?"
    r"|\bcent(?:er|re)\s+of\s+the\s+" + _FIELD_WORD + r"(?:\s+(?:is|was|at))?"
    r"|\b" + _FIELD_WORD + r"\b[^.;\n]{0,40}?\bcent(?:ered|red)\s+(?:at|on|in)"
    r"(?:\s+(?:the\s+)?(?:position|coordinates?))?"
    r"|\((?:1eRASS|eRASS\d?|1RXS|2RXS|4XMM|2SXPS|XMMSL\d|2CXO|CXO|Gaia\s+DR\d|TYC|2MASS|WISEA?)"
    r"\s*J?[\d.+\-:\s]+\)"
    r")" + _LABEL_END,
    re.IGNORECASE,
)
# A galaxy, perhaps by name, whose own coordinates these are...
_GALAXY_LABEL_RE = re.compile(
    r"\bgalax(?:y|ies)(?:\s+(?-i:[A-Z0-9])[\w.+\-]*){0,3}\s*,?"
    r"(?:\s*(?:is\s+)?(?:located|cent(?:ered|red)|found|lying)?\s*\b(?:at|on))?" + _LABEL_END,
    re.IGNORECASE,
)
# ...unless it is what the subject is measured from or seen in: "we detect a
# transient source 9-3 arcmin from the galaxy at RA = ..." (GCN 39258).
_GALAXY_AS_REFERENCE_RE = re.compile(
    r"\b(?:from|of|near|to|in|within|inside|around|beside|behind|on)\s+"
    r"(?:(?:the|a|an|its|this|that|their)\s+)?(?:[\w-]+\s+)?$",
    re.IGNORECASE,
)
_LABEL_REACH = 120


def _labelled_as_other(text: str, at: int) -> bool:
    """Whether the words right before the pair at `at` say whose position it is, and not
    the transient's."""
    before = text[max(0, at - _LABEL_REACH) : at]
    if _LABELLED_OTHER_RE.search(before) is not None:
        return True
    galaxy = _GALAXY_LABEL_RE.search(before)
    return galaxy is not None and not _GALAXY_AS_REFERENCE_RE.search(before, 0, galaxy.start())


def _describes_transient(text: str, at: int) -> bool:
    """Whether the nearest preceding anchor marks these coordinates as the transient's."""
    if _labelled_as_other(text, at):
        return False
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


def parse_later_coords_with_spans(text: str, after: int) -> list[tuple[tuple[float, float], Span]]:
    """Every pair starting at or past offset `after` that may be the transient's, in order.

    Pairs inside a passage about a source the circular calls unrelated, or
    anchored to a host galaxy, a field star or a boresight, are left out, as
    `parse_coords_with_span` leaves them out.
    """
    unrelated = unrelated_spans(text)
    candidates = sorted(
        (match for pattern in (_PAIR_RE, _PAIR_COMBINED_RE) for match in pattern.finditer(text)),
        key=lambda match: match.start(),
    )
    found: list[tuple[tuple[float, float], Span]] = []
    covered = after
    for match in candidates:
        # Both patterns can read the same coordinates; the first reading holds.
        if match.start() < covered:
            continue
        covered = match.end()
        if in_spans(match.start(), unrelated) or not _describes_transient(text, match.start()):
            continue
        degrees = _pair_degrees(match)
        if degrees is not None:
            span = Span(start=match.start(), end=match.end(), snippet=match.group(0))
            found.append((degrees, span))
    return found


# ---- the uncertainty a circular states for a position ----
#
# A position whose stated error is coarser than this describes a region, not a
# transient (SkyPortal mapping holds a source to the same bound). An Einstein
# Probe detection gives the WXT position to 3 arcmin and then the FXT position
# of the same source to 20 arcsec; only the second can place a source.
PRECISE_POSITION_ERROR_DEG: Final = 0.02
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
# "ERR= 2.42 arcmins", "Err: 5.64 deg", "The uncertainty on this position is
# 4.8 arcminutes" (GCN 39041).
_KEYWORD_FIRST_RE = re.compile(
    r"\b"
    + _QUALIFIER
    + _KEYWORD
    + r"\b\s*(?P<own>(?:on|of|for|in)\s+(?:this|its)\s+(?:position|localization|localisation)\s+)?"
    + r"(?:(?:of|is|=|:|equals?)\s*)?"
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
# A magnitude or flux unit after the number ("+/- 0.05 mag", "+/- 3 uJy")
# names what it measures, so it is not the position's error; an angle unit is
# read by _SYMMETRIC_RE instead. Any other word is not a unit: MASTER hard-wraps
# its lines ("+-0.26 (J2000))\nat 2026-12-06 ..."), and "+-5.4 J2000" gives the
# epoch, so only the rest of the number's own line is looked at, and only for
# those units.
_BARE_PLUS_MINUS_RE = re.compile(
    r"\s*" + _PLUS_MINUS + r"\s*(?P<value>" + _NUMBER + r")(?![\d.])"
    r"(?![ \t]*(?:%|(?:mag(?:nitude)?s?|AB|Vega|erg|(?:m|u|µ|μ|n|micro|mu|\\mu)?Jy)(?![A-Za-z])))",
    re.IGNORECASE,
)

# An angle in the same clause as these words measures something other than the
# position's own error: "within the reported 9.81 arcmin 90% confidence region",
# "a search radius of 5 arcmin", "a 2.0-arcsec-diameter aperture".
_NOT_OWN_ERROR_RE = re.compile(
    r"\b(?:within|inside|outside|beyond|search\w*|aperture|from|away|offset|separat\w*"
    r"|distance)\b",
    re.IGNORECASE,
)

# A parenthesis opened straight after another region holds that region's size:
# "inside the EP-WXT error circle (radius 3 arcmin)", "consistent with the
# SVOM/MXT position (90% C.L. radius of 89 arcsec)", "in the error circle of
# Swift/BAT (3 arcmin)".
_OTHER_REGION_BEFORE_PAREN_RE = re.compile(
    r"\b(?:within|inside|outside|consistent\s+with|compatible\s+with|coinciden\w*\s+with)\b"
    r"|\bthe\s+(?:[\w/.+-]+\s+){0,4}?"
    r"(?:error\s+(?:circle|region|box|ellipse|radius)|position|localization|localisation|region)"
    r"(?:\s+of\s+(?:the\s+)?[\w/.+-]+(?:\s+[\w/.+-]+)?)?\s*$",
    re.IGNORECASE,
)
# A clause whose subject is another instrument's localization states that
# one's error: "; the Swift/XRT enhanced position has an uncertainty of 3.5
# arcsec", ", and the EP-WXT error radius is 3 arcmin". The words that may
# qualify the position's own restatement, or the kind of error it states, are
# few.
_NAMED_REGION_RE = re.compile(
    r"\bthe\s+(?P<qualifiers>(?:[\w/.+-]+\s+){1,4}?)"
    r"(?:position|localization|localisation|error\s+(?:circle|region|box|ellipse|radius))\b",
    re.IGNORECASE,
)
_OWN_POSITION_QUALIFIERS = frozenset(
    {"best", "refined", "final", "optical", "source", "transient", "counterpart", "afterglow"}
    | {"measured", "derived", "astrometric", "our", "its", "same", "new", "above", "this"}
    | {"statistical", "systematic", "total", "combined", "estimated", "positional", "nominal"}
)

# The missions and instruments whose regions an optical position is reported
# against. Their acronyms are matched as written: "EP" is Einstein Probe, "ep"
# is nothing.
_INSTRUMENT_WORD = (
    r"(?:EP|WXT|FXT|XRT|BAT|UVOT|GBM|LAT|MXT|ECLAIRs|GRM|GECAM|NuSTAR|INTEGRAL|IBIS|Konus|Wind"
    r"|IPN|MAXI|IceCube|KM3NeT|LIGO|Virgo|KAGRA|LVK|AGILE|HXMT|Insight|AstroSat|CZTI|Chandra"
    r"|XMM|Newton|eROSITA|Fermi|Swift|SVOM|Einstein\s+Probe)"
)
_INSTRUMENT_NAME = (
    r"(?<![\w-])(?P<instrument>" + _INSTRUMENT_WORD + r"(?:[/-]" + _INSTRUMENT_WORD + r")*)"
    r"(?![\w-])"
)
_INSTRUMENT_NAME_RE = re.compile(_INSTRUMENT_WORD + r"(?:[/-]" + _INSTRUMENT_WORD + r")*")
# An instrument qualifying the error noun states its own region's size: "the
# EP-WXT error radius is", "while GBM has an uncertainty of", "the XRT 90%
# error radius". Only words describing that error may stand between the two,
# so "the UVOT image, with an uncertainty of" is not one.
_INSTRUMENT_ERROR_RE = re.compile(
    _INSTRUMENT_NAME
    + r"(?:['’]s)?(?i:(?:\s+(?:\d+(?:\.\d+)?%|\d+(?:\.\d+)?-?sigma|\d+σ|C\.L\.?|CL|positional"
    r"|position|localization|localisation|statistical|systematic|total|combined|estimated"
    r"|enhanced|refined|on-?board|on-?ground|ground|best|final|quoted|reported|nominal|source"
    r"|detection|burst|trigger|alert|has|have|had|gives?|gave|reports?|provides?|quotes?"
    r"|yields?|an?|the|its|with)){0,4}?"
    r"\s+(?:error\s+(?:radius|circle|box|region|ellipse)|uncertaint(?:y|ies)|errors?|accuracy"
    r"|radius|position|localization|localisation)\b)"
)
# The same instrument's position introduced in the pair's own sentence makes
# the error it names this pair's: "The EP/WXT position is R.A. = ..., and the
# WXT error radius is 3 arcmin."
_INSTRUMENT_POSITION_RE = re.compile(
    _INSTRUMENT_NAME
    + r"(?i:(?:\s+(?:on-?board|on-?ground|ground|refined|enhanced|best|final|updated|improved"
    r"|initial))*\s+(?:position|localization|localisation|location))\b"
)
# "of" after the error noun says whose error it is. "Of the order of",
# "of about" or a number is the error itself, and "of this position" or "of
# the optical transient" is this pair's own.
_OWN_OF = (
    r"(?:(?:the|this|its|our)\s+)?(?:(?:"
    + "|".join(sorted(_OWN_POSITION_QUALIFIERS))
    + r")\s+){0,2}(?:position|localization|localisation|coordinates|source|transient"
    r"|counterpart|afterglow|object)\b"
)
_OF_ANOTHER = (
    r"\s+of\s+(?!" + _OWN_OF + r"|the\s+order\b)"
    r"(?:(?:the|this|that|its|their|an?)\s+|(?-i:[A-Z]))"
)
_ERROR_NOUN = (
    r"(?:error\s+(?:radius|circle|box|region|ellipse)|uncertaint(?:y|ies)|errors?|err|accuracy"
    r"|localization|localisation|position|radius)"
)
# "the localization of the GBM burst has an uncertainty of 5.4 deg", "the
# error circle of the WXT source has a radius of 3 arcmin".
_REGION_OF_ANOTHER_RE = re.compile(r"\b" + _ERROR_NOUN + _OF_ANOTHER, re.IGNORECASE)
# What may follow a value-first error to say whose it is: "the 3 arcmin
# uncertainty of the WXT".
_OF_ANOTHER_RE = re.compile(_OF_ANOTHER, re.IGNORECASE)
# A next sentence that starts on an error noun but goes on with whose it is:
# "The error circle of the WXT source has a radius of 3 arcmin."
_NOUN_OF_ANOTHER_RE = re.compile(
    r"(?:\s+(?:circle|radius|region|box|ellipse))?" + _OF_ANOTHER, re.IGNORECASE
)
# How far before a pair its own sentence is searched for the instrument whose
# position it is; "The EP/WXT position of the source is" sits well inside.
_LEAD_REACH = 300

# Where a clause starts. The full stop of an abbreviation ("90% C.L. radius")
# starts none.
_CLAUSE_START_RE = re.compile(r"(?<!\b[A-Za-z])\.\s|[;,\n]")
_CLAUSE_OR_BRACKET_START_RE = re.compile(r"(?<!\b[A-Za-z])\.\s|[;,\n(]")

# How far past a pair its uncertainty may be stated. The longest real gap is
# GBM's "(J2000 degrees, equivalent to J2000 23h 29m, -45d 23'), with a
# statistical uncertainty of", well inside this.
_ERROR_WINDOW = 300
_PARAGRAPH_BREAK_RE = re.compile(r"\n[ \t\r\f\v]*\n")
# A restatement of the same position in other units ("which is equivalent to:"
# then the sexagesimal form) is not the next position. Only the rounding of the
# same numbers separates the two: a unit in the last digit each of them writes,
# since a circular may truncate rather than round (GCN 46496 gives 312.998 for
# 20h51m59.670s, which is 312.9986), and never less than an arcsecond. An X-ray
# centre 30 arcsec from an optical counterpart is another position, and its
# error is not this one's.
_SAME_POSITION_FLOOR_DEG = 1.0 / 3600.0
# A sentence ends at a full stop before a capital or a bracket, or at a blank
# line. An initial ("R. Gupta", "R.A."), "et al." or "Dec." ends none.
_SENTENCE_BREAK_RE = re.compile(
    r"(?<!\b[A-Za-z])(?<!\bal)(?<!\bDec)(?<!\bDecl)(?<!\bapprox)(?<!\be\.g)(?<!\bi\.e)"
    r"\.(?=\s+[A-Z(\[])"
    r"|\n[ \t\r\f\v]*\n"
)
# The next sentence still speaks for the position when it goes on with it:
# "(degrees, J2000)\n\nwith an error radius of 0.26 deg" (GCN 46412), "This
# position has an uncertainty of 0.5 arcsec", "The positional uncertainty is
# 0.3 arcsec". "The Fermi GBM localization has a statistical uncertainty of
# 5.4 degrees" is about another one.
_CONTINUES_POSITION_RE = re.compile(
    r"\s*(?:with\b"
    r"|(?:the|this|its)\s+(?:(?:best|refined|final|optical|positional|position|localization"
    r"|localisation|statistical|systematic|estimated|total|astrometric)\s+){0,2}"
    r"(?:position|localization|localisation|uncertaint\w*|errors?|accuracy)\b"
    r"|(?:(?:positional|position|localization|localisation|statistical|estimated|total)\s+)?"
    r"(?:uncertaint\w*|errors?|err|accuracy)\b)",
    re.IGNORECASE,
)


# An error stated in a bracket after the noun that introduces the pair, just
# before it: "the following, improved coordinates (0.3" accuracy):" (GCN
# 43008), "an X-ray source ... at the position (with an uncertainty of 10"):"
# (GCN 44749).
_LEAD_IN_ERROR_RE = re.compile(
    r"\b(?:coordinates|position)\s*\(\s*(?:with\s+an?\s+)?(?:"
    r"(?:(?:positional|astrometric|position)\s+)?(?:uncertainty|accuracy|error)\s*"
    r"(?:(?:of|is|=|:)\s*)?" + _ABOUT + r"(?P<v1>" + _NUMBER + r")\s*(?P<u1>" + _ANGLE_UNIT + r")"
    r"|" + _ABOUT + r"(?P<v2>" + _NUMBER + r")\s*(?P<u2>" + _ANGLE_UNIT + r")\s*"
    r"(?:(?:positional|astrometric)\s+)?(?:uncertainty|accuracy|error)"
    r")[^()]{0,30}\)[\s:]*$",
    re.IGNORECASE,
)
_LEAD_IN_REACH = 120


def _unit_to_degrees(value: float, unit: str) -> float:
    unit = unit.lower().replace(" ", "").replace("-", "")
    if unit.startswith(("arcmin", "amin")) or unit in ("'", "′", "’"):
        return value / 60.0
    if unit.startswith(("arcsec", "asec")) or unit in ("''", "′′", '"', "”", "″"):
        return value / 3600.0
    return value


def _clause_start(text: str, at: int, lo: int, pattern: re.Pattern[str]) -> int:
    start = lo
    for separator in pattern.finditer(text, lo, at):
        start = separator.start()
    return start


def _clause_before(text: str, at: int, lo: int) -> str:
    """Text from the start of the clause (or bracket) holding offset `at` up to it."""
    return text[_clause_start(text, at, lo, _CLAUSE_OR_BRACKET_START_RE) : at]


def _last_instrument_word(name: str) -> str:
    """The instrument an "EP/WXT" or "Swift-XRT" name ends on, lower-cased."""
    return re.split(r"[/\s-]+", name.strip())[-1].lower()


def _names_own_instrument(text: str, lo: int, instrument: str) -> bool:
    """Whether the sentence holding the pair at `lo` introduces it as `instrument`'s position."""
    lead_start = max(0, lo - _LEAD_REACH)
    for brk in _SENTENCE_BREAK_RE.finditer(text, lead_start, lo):
        lead_start = brk.end()
    wanted = _last_instrument_word(instrument)
    return any(
        _last_instrument_word(named.group("instrument")) == wanted
        for named in _INSTRUMENT_POSITION_RE.finditer(text, lead_start, lo)
    )


def _measures_another_region(text: str, at: int, lo: int) -> bool:
    """Whether the angle whose value starts at `at` sizes something other than the pair's error.

    `lo` is the pair's start; nothing before it is read. The clause read runs
    up to the value, so it holds the error noun and what qualifies it.
    """
    clause = _clause_before(text, at, lo)
    if _NOT_OWN_ERROR_RE.search(clause):
        return True
    named = _NAMED_REGION_RE.search(clause)
    if named is not None:
        foreign = [
            word
            for word in named.group("qualifiers").split()
            if word.lower() not in _OWN_POSITION_QUALIFIERS
        ]
        # "the WXT error radius" after "The EP/WXT position is ..." is the
        # pair's own; any other word, or another instrument, is not.
        if foreign and not all(
            _INSTRUMENT_NAME_RE.fullmatch(word) and _names_own_instrument(text, lo, word)
            for word in foreign
        ):
            return True
    if _REGION_OF_ANOTHER_RE.search(clause):
        return True
    instrument = _INSTRUMENT_ERROR_RE.search(clause)
    if instrument is not None and not _names_own_instrument(
        text, lo, instrument.group("instrument")
    ):
        return True
    # Inside a parenthesis still open at `at`, the clause before the bracket
    # says whose angle it is.
    opened = at - len(clause)
    if opened > lo and text.startswith("(", opened) and ")" not in clause:
        outer = _clause_start(text, opened, lo, _CLAUSE_START_RE)
        if _OTHER_REGION_BEFORE_PAREN_RE.search(text, outer, opened):
            return True
    return False


def _continues_position(text: str, at: int) -> bool:
    """Whether the sentence starting at `at` goes on about the position before it."""
    continuation = _CONTINUES_POSITION_RE.match(text, at)
    if continuation is None:
        return False
    # "The error circle of the WXT source ..." names another region's error.
    return _NOUN_OF_ANOTHER_RE.match(text, continuation.end()) is None


def _own_pair(text: str, span: Span) -> re.Match[str] | None:
    """The pair match `span` was cut from, recovered from its offsets."""
    for pattern in (_PAIR_RE, _PAIR_COMBINED_RE):
        match = pattern.match(text, span.start)
        if match is not None and match.end() == span.end:
            return match
    return None


def _last_digit_deg(token: str, *, ra: bool, sexagesimal: bool) -> float:
    """A unit in the last digit `token` writes, in degrees."""
    fields = re.findall(r"\d+(?:\.\d+)?", token)
    if not fields:
        return 0.0
    unit = 10.0 ** -len(fields[-1].partition(".")[2])
    if not sexagesimal:
        return unit
    # Hours (or degrees), minutes, seconds: each field a sixtieth of the last.
    return unit * (15.0 if ra else 1.0) / 60.0 ** (min(len(fields), 3) - 1)


# A position stating no error is a point only if it is written as finely as one.
# Optical positions are written to 0.1 s of RA (1.5 arcsec) or better; GBM,
# LAT and EP/WXT centres to 0.001 deg (3.6 arcsec) or coarser, and their
# errors are not always in words this module reads: GCN 46402's Fermi
# candidate, "RA = 321.38 deg, Decl. = 24.66 deg (0.13 deg 99% containment, ...)",
# is no source.
POINT_PRECISION_DEG: Final = 2.0 / 3600.0


def written_precision(text: str, span: Span) -> float | None:
    """The coarser of the last digits the pair at `span` writes [deg], or None."""
    own = _own_pair(text, span)
    if own is None:
        return None
    sexagesimal = _is_sexagesimal(_parse_one_ra(own.group("ra")), _parse_one_dec(own.group("dec")))
    return max(
        _last_digit_deg(own.group("ra"), ra=True, sexagesimal=sexagesimal),
        _last_digit_deg(own.group("dec"), ra=False, sexagesimal=sexagesimal),
    )


def _same_position(a: re.Match[str], b: re.Match[str]) -> bool:
    """Whether pair `b` restates pair `a`, differing by no more than rounding."""
    a_deg, b_deg = _pair_degrees(a), _pair_degrees(b)
    if a_deg is None or b_deg is None:
        return False
    a_sex = _is_sexagesimal(_parse_one_ra(a.group("ra")), _parse_one_dec(a.group("dec")))
    b_sex = _is_sexagesimal(_parse_one_ra(b.group("ra")), _parse_one_dec(b.group("dec")))
    for axis, group in enumerate(("ra", "dec")):
        ra = group == "ra"
        tolerance = max(
            _SAME_POSITION_FLOOR_DEG,
            _last_digit_deg(a.group(group), ra=ra, sexagesimal=a_sex)
            + _last_digit_deg(b.group(group), ra=ra, sexagesimal=b_sex),
        )
        diff = abs(a_deg[axis] - b_deg[axis])
        if ra:
            diff = min(diff, 360.0 - diff)
        if diff > tolerance:
            return False
    return True


def _error_region_end(text: str, span: Span, own: re.Match[str] | None) -> int:
    """Where the text that can speak for this pair's uncertainty stops."""
    end = min(len(text), span.end + _ERROR_WINDOW)
    # At most one paragraph break: "(degrees, J2000)\n\nwith an error radius of".
    breaks = list(_PARAGRAPH_BREAK_RE.finditer(text, span.end, end))
    if len(breaks) > 1:
        end = breaks[1].start()

    # The next position ends it, unless it is this one restated.
    restated: list[tuple[int, int]] = []
    for pattern in (_PAIR_RE, _PAIR_COMBINED_RE):
        for nxt in pattern.finditer(text, span.end, end):
            if own is not None and _same_position(own, nxt):
                restated.append((nxt.start(), nxt.end()))
                continue
            end = min(end, nxt.start())
            break

    # So does the end of the sentence, unless the next one goes on about the
    # same position; a full stop inside a restated pair ("R.A.") is no end,
    # and nor is a blank line before one: GCN 39884 gives "ra=248.18018,
    # dec=61.63347 (J2000), corresponding to:", the sexagesimal form a blank
    # line down, and only then "with an uncertainty of 1.0 arcsec".
    for brk in _SENTENCE_BREAK_RE.finditer(text, span.end, end):
        if any(
            lo <= brk.start() < hi or (brk.end() <= lo and not text[brk.end() : lo].strip())
            for lo, hi in restated
        ):
            continue
        if not _continues_position(text, brk.end()):
            return brk.start()
    return end


# A sexagesimal coordinate restated in decimal degrees on its own line, as
# Swift/UVOT and others write it: "RA (J2000) = 01:08:44.62 = 17.19427 (deg.)",
# "R.A. (J2000) = 01:46:06.91 (26.5288 deg)".
_INLINE_DEGREES_RE = re.compile(
    r"[ \t]*(?:=|\()[ \t]*(?P<value>[+\-−]?\d{1,3}\.\d+)[ \t]*(?:\(?\s*deg|°)",
    re.IGNORECASE,
)


def _restated_disagreement(text: str, own: re.Match[str]) -> float:
    """How far apart [deg] a pair's two written forms put it, beyond their rounding.

    Zero when the pair is not restated inline or both forms agree.
    """
    ra_token, dec_token = own.group("ra"), own.group("dec")
    if not _is_sexagesimal(_parse_one_ra(ra_token), _parse_one_dec(dec_token)):
        return 0.0
    degrees = _pair_degrees(own)
    if degrees is None:
        return 0.0
    worst = 0.0
    for axis, group in enumerate(("ra", "dec")):
        inline = _INLINE_DEGREES_RE.match(text, own.end(group))
        if inline is None:
            continue
        written = inline.group("value").replace("−", "-")
        ra = group == "ra"
        tolerance = max(
            _SAME_POSITION_FLOOR_DEG,
            _last_digit_deg(own.group(group), ra=ra, sexagesimal=True)
            + _last_digit_deg(written, ra=ra, sexagesimal=False),
        )
        diff = abs(float(written) - degrees[axis])
        if ra:
            diff = min(diff, 360.0 - diff)
        if diff > tolerance:
            on_sky = diff * math.cos(math.radians(degrees[1])) if ra else diff
            worst = max(worst, on_sky)
    return worst


def parse_position_error(text: str, span: Span) -> float | None:
    """The uncertainty [deg] a circular states for the coordinate pair at `span`.

    Read from the pair's own text and what follows it, up to the next position
    that is not this one restated, the end of the sentence (unless the next
    one goes on about this position), a second paragraph break, or a few
    hundred characters; failing that, from a bracket just before the pair
    ("improved coordinates (0.3" accuracy):"). An angle that sizes another
    region, such as the X-ray error circle the position lies in, is not its
    error. Per-coordinate errors
    are folded into one circular radius by taking the largest, which never
    understates the region. None when the circular states no uncertainty.

    A pair written two ways that disagree is good to no better than their
    disagreement, whatever error it states: GCN 40981 gives "01:08:44.62 =
    17.19427 (deg.)", 28 arcsec apart, with an uncertainty of 0.42 arcsec.
    """
    stated = _stated_position_error(text, span)
    own = _own_pair(text, span)
    disagreement = _restated_disagreement(text, own) if own is not None else 0.0
    if disagreement > 0.0:
        return max(stated or 0.0, disagreement)
    return stated


def _stated_position_error(text: str, span: Span) -> float | None:
    """The uncertainty [deg] the circular's words state for the pair at `span`."""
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
            # "The uncertainty on this position is" names its own position.
            names_own = bool(match.groupdict().get("own"))
            if not names_own and _measures_another_region(text, match.start("value"), span.start):
                continue
            # A value-first error says whose it is after its noun: "the 3
            # arcmin uncertainty of the WXT".
            if _OF_ANOTHER_RE.match(text, match.end()):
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
    return max(errors) if errors else _lead_in_error(text, span)


def _lead_in_error(text: str, span: Span) -> float | None:
    """The uncertainty [deg] a bracket just before the pair states for it, or None."""
    lead = _LEAD_IN_ERROR_RE.search(text, max(0, span.start - _LEAD_IN_REACH), span.start)
    if lead is None:
        return None
    value, unit = lead.group("v1", "u1") if lead.group("v1") else lead.group("v2", "u2")
    degrees = _unit_to_degrees(float(value), unit)
    return degrees if 0.0 < degrees <= 180.0 else None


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
