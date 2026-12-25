"""Observation-epoch resolution for photometry rows (ICARE P0 #2).

Two sources of a row's epoch:

1. An absolute UT / MJD stated in the row (a table's Date/MJD column) — parsed
   here with no trigger time needed.
2. A relative offset ("T+234s") plus a trigger time T0 — resolved here.

Both produce an `(obs_mjd, obs_time)` pair: MJD (UTC) as a float and an ISO-8601
UTC string. T0 is treated as immutable per circular (true for a published GRB
trigger), so resolving relative offsets at extraction time and caching the
result is safe.

A circular that gives only a calendar date yields a date-only pair: MJD at
midday of that UT date and the bare date ("2026-12-16") as the ISO string. The
true time is anywhere in that day, so midday is never more than half a day out,
where midnight was up to a whole day out. A row carrying such a pair takes an
`obs_mjd_error` of DATE_ONLY_MJD_ERROR so consumers can tell it apart.
"""

from __future__ import annotations

import bisect
import functools
import itertools
import math
import re
from collections.abc import Callable, Iterator
from datetime import UTC, date, datetime, time, timedelta

from astropy.time import Time
from dateutil import parser as date_parser

from circex.schema import CircularExtraction, PhotometryExt

# Plausible MJD range so a bare number is read as MJD, not a year or a count:
# 40000 = 1968-05-24, 90000 = 2031-09-04. GCN circulars fall well inside this.
_MJD_LO = 40000.0
_MJD_HI = 90000.0

_UNIT_SECONDS: dict[str, float] = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}

# Half a day: a date with no time of day puts the observation anywhere in that
# UT day, and midday is at most this far from wherever it was.
DATE_ONLY_MJD_ERROR = 0.5

# MJD 0 is 1858-11-17, so a calendar date's MJD is a difference of ordinals.
_MJD_ORDINAL = date(1858, 11, 17).toordinal()
_DATE_ONLY_ISO_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def is_date_only(obs_time: str | None) -> bool:
    """Whether an ISO string names a day and nothing finer."""
    return obs_time is not None and _DATE_ONLY_ISO_RE.fullmatch(obs_time) is not None


def date_only_pair(day_mjd: float) -> tuple[float, str]:
    """The date-only pair for the UT day an MJD falls in: midday, and the date."""
    day = math.floor(day_mjd)
    return day + 0.5, date.fromordinal(day + _MJD_ORDINAL).isoformat()


def _date_only(dt: datetime) -> tuple[float, str]:
    day = dt.astimezone(UTC).date() if dt.tzinfo else dt.date()
    return date_only_pair(float(day.toordinal() - _MJD_ORDINAL))


def date_only_epoch(token: str | None) -> tuple[float, str] | None:
    """The date-only pair a token states, or None if it states a time of day too."""
    pair = epoch_from_absolute(token)
    return pair if pair is not None and is_date_only(pair[1]) else None


def apply_epoch(row: PhotometryExt, pair: tuple[float, str]) -> None:
    """Set a row's epoch in place, with the uncertainty a date-only epoch carries.

    Assignment skips the model's validators, so the date-only flag has to be
    set here rather than left to PhotometryExt.
    """
    row.obs_mjd, row.obs_time = pair
    row.obs_mjd_error = DATE_ONLY_MJD_ERROR if is_date_only(pair[1]) else None


def _to_pair(dt_or_mjd: datetime | float) -> tuple[float, str]:
    """Normalize a datetime or MJD float to (obs_mjd, obs_time ISO-8601 UTC)."""
    if isinstance(dt_or_mjd, datetime):
        dt = dt_or_mjd if dt_or_mjd.tzinfo else dt_or_mjd.replace(tzinfo=UTC)
        t = Time(dt.astimezone(UTC))
        return float(t.mjd), dt.astimezone(UTC).isoformat().replace("+00:00", "Z")
    t = Time(dt_or_mjd, format="mjd")
    iso = str(t.utc.isot)
    return float(dt_or_mjd), iso if iso.endswith("Z") else iso + "Z"


# A circular repeats its dates (a table's date column, the prose citing it),
# and parsing one takes dateutil and astropy, so each token is read once.
@functools.lru_cache(maxsize=4096)
def epoch_from_absolute(token: str | None) -> tuple[float, str] | None:
    """Parse an absolute date/MJD token into (obs_mjd, obs_time), or None.

    Accepts bare MJD numbers (within the plausible range), ISO-8601, and the
    loose 'YYYY-MM-DD HH:MM' forms common in circular tables, including the
    'YYYY-MM-DD_HH:MM' and 'YYYY-MM-DD at HH:MM' separators radio circulars use.
    A token naming only a day (no clock, no decimal day) gives a date-only pair.
    """
    if not token:
        return None
    token = re.sub(r"(?:_|\s+at\s+)(?=\d{2}:\d{2})", " ", token.strip())
    if not token:
        return None
    # Bare MJD number.
    try:
        val = float(token)
    except ValueError:
        pass
    else:
        if _MJD_LO < val < _MJD_HI:
            # "MJD 61379" with no decimal point names a day, not its midnight.
            if "." not in token and val == math.floor(val):
                return date_only_pair(val)
            return _to_pair(val)
        return None  # a number outside MJD range isn't a date we trust
    # Calendar date/time.
    token, day_fraction = _split_fractional_day(token)
    dt = _parse_complete_date(token)
    if dt is None:
        return None
    if day_fraction is not None:
        return _to_pair(float(Time(dt.replace(tzinfo=UTC)).mjd) + day_fraction)
    if ":" not in token and (dt.hour, dt.minute, dt.second, dt.microsecond) == (0, 0, 0, 0):
        return _date_only(dt)
    return _to_pair(dt)


# Two defaults a year apart: whatever dateutil fills in from the default rather
# than from the token comes out different, and a date it had to invent is worse
# than no date at all.
_DEFAULT_A = datetime(1904, 1, 1, tzinfo=UTC)
_DEFAULT_B = datetime(1905, 2, 2, tzinfo=UTC)


def _parse_complete_date(token: str) -> datetime | None:
    """Parse a token only if it states its own year, month and day."""
    try:
        a = date_parser.parse(token, default=_DEFAULT_A)
        b = date_parser.parse(token, default=_DEFAULT_B)
    except (ValueError, OverflowError):
        return None
    return a if a == b else None


def _split_fractional_day(token: str) -> tuple[str, float | None]:
    """Separate a decimal day from its date: "Aug 18.85" is the 18th at 20:24 UT.

    A token carrying a clock time already states it, so it is left alone. None
    means no decimal day was written, which is not the same as ".0": "Aug 18.0"
    states midnight, "Aug 18" states only the day.
    """
    if ":" in token:
        return token, None
    match = re.search(r"\b(\d{1,2})\.(\d+)\b", token)
    if match is None:
        return token, None
    cleaned = token[: match.start()] + match.group(1) + token[match.end() :]
    return cleaned, float("0." + match.group(2))


def normalize_pair(obs_mjd: float | None, obs_time: str | None) -> tuple[float, str] | None:
    """Given whichever of (obs_mjd, obs_time) is set, return both. None if neither.

    obs_mjd wins when both are present (numeric, unambiguous). Used to backfill
    the missing half of the pair on PhotometryExt (e.g. an LLM that set only the
    ISO time).
    """
    if obs_mjd is not None:
        return _to_pair(obs_mjd)
    return epoch_from_absolute(obs_time)


def epoch_from_offset(trigger_time: datetime, value: float, unit: str) -> tuple[float, str] | None:
    """Resolve T0 + offset into (obs_mjd, obs_time). None if the unit is unknown."""
    seconds = _UNIT_SECONDS.get(unit)
    if seconds is None:
        return None
    base = trigger_time if trigger_time.tzinfo else trigger_time.replace(tzinfo=UTC)
    mjd = float(Time(base.astimezone(UTC)).mjd) + (value * seconds) / 86400.0
    return _to_pair(mjd)


# Month names as circulars write them: "August", "Aug", "Sept".
_MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?"
    r"|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
# "2023-03-12", "2017 August 18", "2017-Aug-19", "20 August 2017",
# "August 18 2017", "August 18th 2017".
_ORDINAL = r"(?:st|nd|rd|th)?"
# Astronomical dates carry the time as a decimal day ("2017 Aug 18.85 UT"), so
# the day-of-month may be fractional wherever it appears.
_DAY = r"\d{1,2}(?:\.\d+)?"
_DATE = (
    rf"(?:\d{{4}}[-.]\d{{2}}[-.]\d{{2}}(?:\.\d+)?"
    rf"|\d{{4}}[-.\s]+{_MONTH}[-.\s]+{_DAY}{_ORDINAL}"
    rf"|{_DAY}{_ORDINAL}[-.\s]+{_MONTH}[-.\s]+\d{{4}}"
    rf"|{_MONTH}\s+{_DAY}{_ORDINAL}[,\s]+\d{{4}})"
)
# Radio circulars separate date from time with "_" or " at " as often as a space.
_TIME = r"(?:(?:[ T_]|\s+at\s+)\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?"
# Anything up to the end of the sentence, so "et al." and "2024 Dec 14" do not
# cut the search short the way a bare period would. A period after a single
# capital is an initial ("PI: G. Anderson"), not a sentence end.
_WITHIN_SENTENCE = r"(?:(?!(?<![A-Z])\.\s+[A-Z])[\s\S]){0,200}?"

# An absolute observation datetime stated in prose, near observation language:
# "We observed from 2026-06-05 03:41 to 03:51 UTC", "beginning at 2017 August 18
# 02:09:00 UT". Captures the first datetime that follows an observation verb.
# "Trigger" is not one: a circular dates the trigger as often as its own
# exposures, usually first, and reading T0 as the epoch stamps every row at the
# burst itself. An offset from the trigger is, though: "74 sec after trigger
# time at 2026-11-13 14:32:14 UT" dates an exposure that long after T0.
# The nouns sharing a stem ("observatory", "detector", "imager") are left out:
# "EP is a space X-ray observatory" says nothing about when anything was seen.
_AFTER_TRIGGER = (
    r"\d\s*(?:s|sec|seconds?|ks|min|mins|minutes?|h|hr|hrs|hours?|d|days?)\s+"
    r"after\s+(?:the\s+)?(?:[\w/-]+\s+){0,2}?trigger"
)
# "On the night of" dates a ground-based observation; the DDOTI and COLIBRI
# templates put it 200 characters of citations and site names after their verb:
# "We observe the field of GRB 260223A (Fermi Team, GCN Circ. 43808) with the
# DDOTI/OAN wide-field imager at the Observatorio ... on the night of 2026-02-23
# UTC" (GCN 43811). "A total of 6x300 s were secured in the SDSS r band, with a
# mean epoch 2026 Oct 11.85154 UT" (GCN 45912) names its epoch outright, and a
# survey telescope "covered the field of ... GRB 250128B (...) at 2025-01-28
# 17:36:35 UT" (GCN 39062).
_VERB = (
    r"(?:observ(?!ator)|imag(?!er)|obtain|acquir|expos|integrat|detect(?!or)|begin|began"
    r"|start|monitor|carried\s+out|on\s+target|(?<![a-z])cover(?:ed|ing)\b|night\s+of"
    rf"|(?:mean|mid|median)[\s-]?epoch|{_AFTER_TRIGGER})\w*"
)
_VERB_RE = re.compile(_VERB, re.IGNORECASE)
# "Observations started at 23:15 UT on August 18th 2017" puts the time before
# the date. Without this the date still parses and the time silently becomes
# midnight, which is wrong by up to a day.
_TIME_FIRST_RE = re.compile(
    rf"\bat\s+(?P<clock>\d{{1,2}}:\d{{2}}(?::\d{{2}}(?:\.\d+)?)?)\s*(?:UTC?\b)?\s*"
    rf"on\s+(?P<date>{_DATE})",
    re.IGNORECASE,
)
_DATETIME_RE = re.compile(rf"{_DATE}{_TIME}", re.IGNORECASE)
# How far a sentence may run past its verb before the date has to have come.
# The same boundary rule as _WITHIN_SENTENCE, which is only ever compiled
# case-blind: there a period after any letter is no sentence end, so "Smith et
# al. GCN 46546" or an "Err. UL" header does not cut the verb off from its date.
_REACH_CHARS = 200
_REACH_STOP_RE = re.compile(r"(?<![A-Z])\.\s+[A-Z]", re.IGNORECASE)
# A bracket never closed would hide the rest of the text from the count; this
# bounds the walk regardless.
_REACH_RAW_CHARS = 3 * _REACH_CHARS


def _reach_end(text: str, start: int) -> int:
    """Where the sentence running from `start` stops being in reach of it.

    Bracketed asides do not count toward the reach, and no sentence ends
    inside one: DDOTI's "detected by Fermi/GBM (Fermi GBM Team, GCN Circ.
    42221) and SVOM/ECLAIRS (...) with the DDOTI wide-field imager at the
    Observatorio ... (http://ddoti.astroscu.unam.mx) from 2025-10-14 02:41"
    (GCN 42241) runs a hundred characters of citations and a URL between its
    verb and its date.
    """
    depth = counted = 0
    i, stop = start, min(len(text), start + _REACH_RAW_CHARS)
    while i < stop and counted < _REACH_CHARS:
        ch = text[i]
        if ch in "([":
            depth += 1
        elif ch in ")]" and depth:
            depth -= 1
        elif depth == 0:
            if _REACH_STOP_RE.match(text, i):
                break
            counted += 1
        i += 1
    return i


# The same sentence with the date first: "On 2017 Aug 18 UT in the process of
# observing several galaxies". The verb still has to be there, so a bare date in
# a citation is not mistaken for an observation epoch.
_OBS_EPOCH_REVERSED_RE = re.compile(
    rf"\bon\s+(?P<date>{_DATE}{_TIME})\s*(?:UTC?\b)?{_WITHIN_SENTENCE}(?P<verb>{_VERB})",
    re.IGNORECASE,
)
# "on 2026-12-21 from 13:17:57 to 13:27:51 UT", "on 2026 December 5 at MJD
# 61379.470": the date and the time of day are often written apart. Reading
# only the first half put these epochs at the start of the day, 11 to 17 hours
# before the exposures they date.
_TIME_OF_DAY_AFTER_RE = re.compile(
    r"[ \t]*(?:UTC?\b)?[ \t]*,?[ \t]*\(?[ \t]*"
    r"(?:(?:from|at|between|starting\s+at|beginning\s+at)\s+)?(?:~\s*)?"
    r"(?:(?P<clock>\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?)(?![\d.:])"
    r"|MJD\s*[=:]?\s*(?P<mjd>\d{5}\.\d+))",
    re.IGNORECASE,
)
_MJD_MENTION_RE = re.compile(r"\bMJD\s*[=:~]?\s*(?P<mjd>\d{5}\.\d+)", re.IGNORECASE)

# Gamma-ray, X-ray, neutrino and gravitational-wave facilities: what a circular
# means by "detected by" when the detection is the trigger rather than an exposure.
# "Wide-field X-ray Telescope" is WXT spelled out: "detected by the Wide-field
# X-ray Telescope (WXT) onboard the Einstein Probe (EP) mission at
# 2026-10-15T13:15:36 UTC" (GCN 45969) dates the trigger, and the EP-FXT
# fluxes that circular reports began 15 hours later.
_TRIGGER_FACILITY = (
    r"(?:Swift|BAT|Fermi|GBM|LAT|SVOM|ECLAIRs|GRM|EP|Einstein\s+Probe|WXT"
    r"|Wide[-\s]field\s+X-?ray\s+Telescope|INTEGRAL|IBIS"
    r"|Konus(?:-Wind)?|MAXI|AGILE|GECAM|Insight-HXMT|HXMT|IPN|CALET|AstroSat|CZTI|IceCube"
    r"|LIGO|Virgo|KAGRA|LVK)"
)
# The follow-up telescopes those same missions carry. "Detected by Swift/UVOT
# at 11:02 UT" or "by EP-FXT" dates an exposure, not the trigger, so naming one
# of these after the mission takes the trigger reading away.
_FOLLOW_UP_INSTRUMENT = (
    r"(?:UVOT|XRT|FXT|MXT|VT|GWAC|[CF]-?GFT|UVIT|SXT|OMC|JEM-?X"
    r"|X-?ray\s+Telescope|UV(?:/|\s+)Optical|Visible\s+Telescope)"
)
_TRIGGER_INSTRUMENT = rf"{_TRIGGER_FACILITY}\b(?![\s/-]*{_FOLLOW_UP_INSTRUMENT}\b)"
# "T0", "T_0", "T_{0}", but not "T0+5 min", "(T0-T = 3d)", "T0 - 11 s" or a
# "t-T0" column header, which measure from the trigger rather than date it. Any
# sign or dash after the T0 counts, whether ASCII or a typeset minus or dash.
_T0 = r"(?<![-\u2212\u2013\u2014])\bT_?\{?0\}?(?!\w|\s*[-+\u2212\u2013\u2014])"
# Words that put the datetime they lead up to on the trigger. "Pre-trigger"
# data is an exposure taken before the trigger, not the trigger itself.
_TRIGGER_CUE_RE = re.compile(
    rf"(?<!pre-)(?<!pre\s)\btrigger(?:ed|s|ing)?\b|{_T0}|\bburst\s+time\b"
    rf"|\b(?:detected|discovered)\s+by\s+(?:the\s+)?{_TRIGGER_INSTRUMENT}"
    rf"|\b{_TRIGGER_INSTRUMENT}(?:/[\w-]+)?\s+(?:detected|discovered)\b",
    re.IGNORECASE,
)
# "2.4 hours after the BAT trigger at 14:24 UT" measures from the trigger rather
# than dating it, so the datetime that follows is still the exposure's. So does
# "the last non-detection before the trigger was at ...", with or without a
# number: what comes before the trigger is an exposure.
_OFFSET_BEFORE_CUE_RE = re.compile(
    r"\d\s*(?:s|sec|seconds?|ks|min|mins|minutes?|h|hr|hrs|hours?|d|days?)\s+"
    r"(?:after|since|post|from)\s+(?:the\s+)?(?:[\w/-]+\s+){0,3}\Z",
    re.IGNORECASE,
)
_BEFORE_CUE_RE = re.compile(
    r"\b(?:before|prior\s+to|preceding)\s+(?:the\s+)?(?:[\w/-]+\s+){0,3}\Z", re.IGNORECASE
)
# Unless the datetime is the trigger's own: "2 hours before the Fermi/GBM
# trigger time of 2026-12-16 10:56:25 UT", "Prior to the Swift/BAT trigger at
# ...". The cue runs straight into it.
_CUE_RUNS_INTO_DATETIME_RE = re.compile(
    r"(?:\s+time)?\s*(?:(?:of|at|on)\s+|[:=]\s*)?\Z", re.IGNORECASE
)
# What follows a trigger time: "2026-12-16T10:56:25 UTC(T0)", "... UT by Swift/BAT".
_TRIGGER_MARK_AFTER_RE = re.compile(
    rf"\s*(?:UTC?\b)?\s*[(\[]?\s*(?:[=:]\s*|hereafter\s+|i\.e\.\s*)?(?:{_T0}|trigger\s+time\b)"
    rf"|\s*(?:UTC?\b)?\s*,?\s*by\s+(?:the\s+)?{_TRIGGER_INSTRUMENT}",
    re.IGNORECASE,
)
# "began at 2026-12-16T11:01:29 UTC, 304 seconds after T0": an exposure time
# with its offset from the trigger, which together date the trigger.
_OFFSET_FROM_T0_AFTER_RE = re.compile(
    r"\s*(?:UTC?\b)?\s*[,(]?\s*(?:i\.e\.,?\s*)?(?:~\s*|about\s+)?"
    r"(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>s|sec|seconds?|min|mins|minutes?|h|hr|hrs|hours?)\s+"
    rf"(?:after|post|since)\s+(?:the\s+)?(?:[\w/-]+\s+)?(?:{_T0}|trigger\b|burst\b)",
    re.IGNORECASE,
)
# "began at 2026-06-04 20:35:04 UTC (T-T0 = 0.275 h)": the same offset written
# as a difference from T0 (GCN 44828). Only "T - T0" itself: "T0 - T" counts
# back from the trigger, and days are too coarse to date one.
_T_MINUS_T0_AFTER_RE = re.compile(
    r"\s*(?:UTC?\b)?\s*[,(\[]?\s*T\s*[-\u2212\u2013]\s*T_?\{?0\}?\s*[=~:]\s*"
    r"(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>s|sec|seconds?|min|mins|minutes?|h|hr|hrs|hours?)\b",
    re.IGNORECASE,
)
_OFFSET_UNIT_SECONDS = {"s": 1.0, "m": 60.0, "h": 3600.0}
# "detected at L=19.58 AB mag at 2026-12-01 10:28:34 UT (t0 +7.47h)", "began at
# 2026-12-01 09:56:47 UT, (+6.94h post trigger)" (GCN 46404), "a pre-trigger
# 5-sigma detection of the source at 2025-05-21 01:24:41 (-20.95h pre-trigger
# )" (GCN 40522): the offset written as T0 plus or minus it, which dates T0
# just as "304 seconds after T0" does.
_FROM_TRIGGER = r"(?:post|after|pre)[\s-]+(?:the\s+)?trigger"
_T0_SIGNED_AFTER_RE = re.compile(
    rf"\s*(?:UTC?\b)?\s*,?\s*[(\[]\s*(?:T_?\{{?0\}}?\s*(?=[+\u2212-])|(?=[^)\]]*{_FROM_TRIGGER}))"
    r"(?P<sign>[+\u2212-])\s*(?P<value>\d+(?:\.\d+)?)\s*"
    r"(?P<unit>s|sec|seconds?|min|mins|minutes?|h|hr|hrs|hours?)\b"
    rf"(?:\s*{_FROM_TRIGGER})?\s*[)\]]",
    re.IGNORECASE,
)

# A datetime given with how long after the trigger it came is an exposure time,
# whatever trigger words lead up to it: "covered the field of Fermi and Swift
# triggered GRB 250128B (...) at 2025-01-28 17:36:35 UT (+1.23h post-trigger)"
# (GCN 39062), "detected by SVOM/ECLAIRs with the 0.5m VIRT ... on 2025-03-28
# starting at 06:52:58.6 (T-mid ~ T0 + 10.5 hrs)" (GCN 40059), "from
# 2025-10-14 02:41 to 03:08 (8.80 to 9.45 hours after the trigger)" (GCN
# 42241). The time of day or the end of the range a bare date runs into comes
# first; only a few filler words may open the aside, so a later clause about
# another instrument ("..., and XRT began 93 s after the trigger") does not count.
_CLOCK = r"\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?"
_OFFSET_UNIT = r"(?:s|sec|secs|seconds?|ks|min|mins|minutes?|h|hr|hrs|hours?|d|days?)"
_OFFSET_VALUE = r"[+~\u223c]?\s*\d+(?:\.\d+)?"
_EXPOSURE_OFFSET_AFTER_RE = re.compile(
    rf"[ \t]*(?:UTC?\b)?[ \t]*"
    rf"(?:,?[ \t]*(?:(?:from|at|starting\s+at|beginning\s+at)\s+)?{_CLOCK}[ \t]*(?:UTC?\b)?[ \t]*)?"
    rf"(?:(?:to|until|-|\u2013)\s*(?:\d{{4}}-\d{{2}}-\d{{2}}[ T])?{_CLOCK}[ \t]*(?:UTC?\b)?[ \t]*)?"
    r"[,(\[][ \t]*"
    r"(?:(?:i\.e\.|e\.?g\.?|respectively|corresponding\s+to|that\s+is|which\s+is|approx\w*\.?"
    r"|about|around|roughly|from|at|T[-_\s]?mid|mid[-\s]?time)[ \t,:]*[~=\u223c]?[ \t]*)*"
    rf"(?:{_OFFSET_VALUE}\s*(?:{_OFFSET_UNIT}\s*)?(?:(?:to|-|\u2013)\s*{_OFFSET_VALUE}\s*)?"
    rf"{_OFFSET_UNIT}\s+(?:after|post|since|from)[\s-]+(?:the\s+)?(?:[\w/-]+\s+){{0,2}}?"
    r"(?:T_?\{?0\}?|trigger|burst|event)\b"
    r"|T_?\{?0\}?\s*\+\s*\d|T\s*\+\s*\d|T\s*[-\u2212\u2013]\s*T_?\{?0\}?\s*[=~:]\s*\d)",
    re.IGNORECASE,
)

# A clause runs back no further than this from the datetime it leads up to.
_CLAUSE_CHARS = 160
_SENTENCE_END_RE = re.compile(r"(?<![A-Z])\.\s+[A-Z]|\n[ \t]*\n")


def _clause_before(text: str, at: int) -> str:
    """The clause leading up to `at`, with any bracketed aside taken out.

    It runs back to a sentence end, a comma or semicolon, or the bracket `at`
    sits inside. A bracketed aside on the way (a citation, "(trigger No
    818052300, ...)") is stepped over rather than ending it, and left out, since
    its commas and its words are its own.
    """
    depth = 0
    kept: list[str] = []
    i = at - 1
    stop = max(0, at - _CLAUSE_CHARS)
    while i >= stop:
        ch = text[i]
        if ch in ")]":
            depth += 1
        elif ch in "([":
            if depth == 0:
                break
            depth -= 1
        elif depth == 0:
            if ch in ",;" or _SENTENCE_END_RE.match(text, i):
                break
            kept.append(ch)
        i -= 1
    return "".join(reversed(kept))


def _trigger_cues(segment: str) -> list[int]:
    """Where in `segment` each cue naming the trigger as the thing a datetime dates ends.

    A trigger measured from ("2.4 hours after the BAT trigger") dates nothing,
    and is left out. So is one an exposure came before ("the last non-detection
    before the trigger was at"), unless the cue runs straight into the end of
    `segment`, where the datetime is: then the datetime is the trigger's.
    """
    cues = []
    for cue in _TRIGGER_CUE_RE.finditer(segment):
        lead = segment[: cue.start()]
        if _OFFSET_BEFORE_CUE_RE.search(lead) is not None:
            continue
        if (
            _BEFORE_CUE_RE.search(lead) is not None
            and _CUE_RUNS_INTO_DATETIME_RE.match(segment, cue.end()) is None
        ):
            continue
        cues.append(cue.end())
    return cues


def _is_trigger_epoch(text: str, start: int, end: int) -> bool:
    """Whether the datetime at text[start:end] dates the trigger, not an exposure.

    It does when a trigger mark follows it ("UTC (T0)", "by Swift/BAT"), or when
    the last cue in its own clause is the trigger rather than observation
    language: "After the trigger by SVOM/ECLAIRs at ...", "Swift/BAT triggered
    on GRB 260101A at ...". The clause, not the sentence, decides, so "ATCA
    observed the GRB, first detected by Fermi, ... on 2023-11-20" keeps its date.
    A datetime followed by how long after the trigger it came never dates it,
    and the telescope that took it, named after the trigger ("detected by EP-WXT
    with the LCO network ... on"), makes it the exposure's.
    """
    if _EXPOSURE_OFFSET_AFTER_RE.match(text, end):
        return False
    if _TRIGGER_MARK_AFTER_RE.match(text, end):
        return True
    clause = _clause_before(text, start)
    cues = _trigger_cues(clause)
    if not cues:
        return False
    observed_at = max(
        (
            *(verb.start() for verb in _VERB_RE.finditer(clause)),
            *(m.start() for m in _OBSERVED_WITH_RE.finditer(clause) if _is_follow_up(m.group())),
        ),
        default=-1,
    )
    # "detected by Fermi" and "MAXI/GSC detected" are both a verb and a trigger
    # cue; the trigger wins.
    return cues[-1] > observed_at


# "We observed the field of the new transient event EP251102a (...) detected by
# the Einstein Probe Wide-field X-ray Telescope (EP-WXT) with the Las Cumbres
# Observatory (LCO) network in the r-band on 2025-11-03 08:33:04" (GCN 42546):
# the date hangs on the telescope that observed, not on the mission that
# detected. The clause it is read from has its bracketed asides taken out.
_OBSERVED_WITH_RE = re.compile(
    r"\b(?:with|using)\s+(?:the\s+|a\s+|an\s+)?(?:[\w./+-]+\s+){0,6}?"
    r"(?:telescopes?|imagers?|cameras?|network|observatory|spectrographs?)\b",
    re.IGNORECASE,
)
_HIGH_ENERGY_RE = re.compile(
    rf"\b{_TRIGGER_FACILITY}\b|burst\s+alert|gamma|x-?ray|monitor", re.IGNORECASE
)


def _is_follow_up(phrase: str) -> bool:
    """Whether a "with the ... telescope" phrase names a follow-up, not a trigger instrument."""
    return _HIGH_ENERGY_RE.search(phrase) is None


# "Launched on January 9, 2024, EP is a space X-ray observatory": the mission's
# own history, in the boilerplate closing many circulars.
_LAUNCH_RE = re.compile(r"\blaunch(?:ed|es|ing)?\b", re.IGNORECASE)
# "between 2008-08-04 and 2026-11-23": the ends of a span of data, not of an
# exposure, when they are days apart. Only "between" or "from" opens one: "the
# two observations started at D1 and D2" names two exposures, not a span.
_SPAN_SEPARATOR = r"(?:\s+(?:and|to|until)\s+|\s*[-\u2013]\s*)"
_SPAN_OPENS_RE = re.compile(r"\b(?:between|from)\s+\Z", re.IGNORECASE)
_SPAN_END_AFTER_RE = re.compile(
    rf"\s*(?:UTC?\b)?{_SPAN_SEPARATOR}(?P<other>{_DATE}{_TIME})", re.IGNORECASE
)
_SPAN_START_BEFORE_RE = re.compile(
    rf"\b(?:between|from)\s+(?P<other>{_DATE}{_TIME})\s*(?:UTC?\b)?{_SPAN_SEPARATOR}\Z",
    re.IGNORECASE,
)


def _is_span_end(text: str, start: int, end: int, here: float) -> bool:
    """Whether the datetime at text[start:end] opens or closes a span a day or more long."""
    opens = _SPAN_OPENS_RE.search(text, max(0, start - 20), start) is not None
    after = _SPAN_END_AFTER_RE.match(text, end) if opens else None
    before = _SPAN_START_BEFORE_RE.search(text, max(0, start - 80), start)
    for m in (after, before):
        other = epoch_from_absolute(m.group("other")) if m is not None else None
        if other is not None and abs(other[0] - here) >= 1.0:
            return True
    return False


# "an order of magnitude higher than the previous detection before 2026-09-14"
# (GCN 45661): a date something happened before bounds it, and dates no
# exposure. "Since" and "until" are left alone: "MASTER OT ... since 2025-10-23
# 03:04:54UT with m_OT=18.0" and "did not start until 2026-12-16T12:51:21" date
# the exposures themselves.
_BOUND_BEFORE_RE = re.compile(r"\b(?:before|prior\s+to)\s+(?:the\s+)?\Z", re.IGNORECASE)
# "These pointings are identical to the first epoch observations from March
# 29th, 2025 (GCN 39934)" (GCN 39992, whose own epoch began a day later): a
# date credited to another circular is that circular's epoch. Only a bare
# citation counts: "started on 2026-10-08 at 01:57:25 UT (~10.9 hr after the
# EP/WXT trigger time; Wen et al., GCN 45847)" (GCN 45864) cites the trigger.
_CITED_AFTER_RE = re.compile(
    r"\s*(?:UTC?\b)?\s*[,;]?\s*\(\s*(?:[^()\d;]{0,60}?\bet\s+al\.?,?\s*)?GCNs?\b",
    re.IGNORECASE,
)


def _is_exposure_epoch(text: str, start: int, end: int, here: float) -> bool:
    """Whether the datetime at text[start:end], stating MJD `here`, can date an exposure.

    Not when it is the trigger's time, the mission's launch date, a bound
    ("before 2026-09-14"), one end of a span of data days long, or a date
    another circular is cited for.
    """
    if _is_trigger_epoch(text, start, end):
        return False
    if _LAUNCH_RE.search(_clause_before(text, start)) is not None:
        return False
    if _BOUND_BEFORE_RE.search(text, max(0, start - 20), start) is not None:
        return False
    if _CITED_AFTER_RE.match(text, end) is not None:
        return False
    return not _is_span_end(text, start, end, here)


def _epoch_at(text: str, start: int, end: int) -> tuple[float, str] | None:
    """The epoch the datetime at text[start:end] states.

    A bare date is completed by a time of day written straight after it, when
    there is one, else by the first exposure start its paragraph goes on to
    give as a bare time of day; otherwise it stays date-only.
    """
    pair = epoch_from_absolute(text[start:end])
    if pair is None or not is_date_only(pair[1]):
        return pair
    more = _TIME_OF_DAY_AFTER_RE.match(text, end)
    if more is None:
        return _later_start_that_day(text, end, _mjd_date(pair[0])) or pair
    if more.group("clock"):
        return epoch_from_absolute(f"{text[start:end]} {more.group('clock')}") or pair
    mjd = float(more.group("mjd"))
    # An MJD naming a different day than the date beside it is not its time.
    return _to_pair(mjd) if math.floor(mjd) == math.floor(pair[0]) else pair


# "on the night of 2025-02-18/19": a night written as the two dates it spans
# leaves which one a time of day falls on open.
_SECOND_DAY_AFTER_RE = re.compile(
    r"\s*(?:/|-|\u2013|&|and|to)\s*\d{1,2}(?:st|nd|rd|th)?\b(?![-:.]\d)"
)


def _later_start_that_day(text: str, end: int, day: date) -> tuple[float, str] | None:
    """The first exposure start the text goes on to give for the date ending at `end`.

    "on the night of 2026-02-23 UTC. DDOTI observed from 04:26 UTC to 04:36
    UTC" (GCN 43811): the date and the time of day are written a sentence
    apart, often a paragraph apart, and the date alone is half a day out. The
    start is a bare time of day in the date's paragraph or the next one, not
    the trigger's, with nothing on the way to it or in its own sentence naming
    another day.
    """
    if _SECOND_DAY_AFTER_RE.match(text, end):
        return None
    # The end of the next paragraph: the second paragraph break on, if any.
    breaks = list(itertools.islice(_PARAGRAPH_BREAK_RE.finditer(text, end), 2))
    stop = breaks[1].start() if len(breaks) == 2 else len(text)
    for m in _CLOCK_ONLY_RE.finditer(text, end, stop):
        if _is_trigger_epoch(text, m.start(), m.end()):
            continue
        clock = _clock_time(m.group("clock"))
        if clock is None:
            continue
        sentence_end = _SENTENCE_END_RE.search(text, m.end())
        through = text[end : sentence_end.start() + 1 if sentence_end else len(text)]
        if _names_another_day(through, {day}):
            return None
        return _to_pair(datetime.combine(day, clock, tzinfo=UTC))
    return None


def _time_first_epochs(text: str) -> Iterator[tuple[int, tuple[float, str]]]:
    for m in _TIME_FIRST_RE.finditer(text):
        pair = epoch_from_absolute(f"{m.group('date')} {m.group('clock')}")
        if pair is not None and _is_exposure_epoch(text, m.start(), m.end(), pair[0]):
            yield m.start(), pair


def _verb_first_epochs(text: str) -> Iterator[tuple[int, tuple[float, str]]]:
    """Each datetime following observation language within its sentence.

    Every datetime in reach of a verb is a candidate, not only the first, so a
    trigger time standing between the verb and the exposure time is stepped
    over rather than taken.
    """
    for verb in _VERB_RE.finditer(text):
        reach = _reach_end(text, verb.end())
        pos = verb.end()
        while (m := _DATETIME_RE.search(text, pos)) is not None and m.start() <= reach:
            pos = m.end()
            pair = _epoch_at(text, m.start(), m.end())
            if pair is not None and _is_exposure_epoch(text, m.start(), m.end(), pair[0]):
                yield m.start(), pair


def _date_first_epochs(text: str) -> Iterator[tuple[int, tuple[float, str]]]:
    for m in _OBS_EPOCH_REVERSED_RE.finditer(text):
        start, end = m.start("date"), m.end("date")
        pair = _epoch_at(text, start, end)
        if pair is None or not _is_exposure_epoch(text, start, end, pair[0]):
            continue
        # "On 2026-01-01 at 12:00 UT Swift/BAT triggered ..., and we observed":
        # the date belongs to whatever the sentence says first.
        if _trigger_cues(text[end : m.start("verb")]):
            continue
        yield start, pair


def _acquisition_epochs(text: str) -> Iterator[tuple[int, tuple[float, str]]]:
    for m in _ACQUISITION_RE.finditer(text):
        pair = epoch_from_absolute(f"{m.group('date')} {m.group('clock')}")
        if pair is not None:
            yield m.start("clock"), pair


def _mjd_epochs(text: str) -> Iterator[tuple[int, tuple[float, str]]]:
    for m in _MJD_MENTION_RE.finditer(text):
        mjd = float(m.group("mjd"))
        if _MJD_LO < mjd < _MJD_HI and _is_exposure_epoch(text, m.start(), m.end(), mjd):
            yield m.start(), _to_pair(mjd)


# A spectroscopy circular states two clocks: the acquisition image, which is
# what the photometry it quotes was measured from, and the spectrum, which is
# what the rest of the circular is about. "started at 03:51:03 UT of 21 Sep
# 2026" -- time first, then the date, joined by "of" as often as "on".
_ACQUISITION_RE = re.compile(
    rf"\bacquisition\s+(?:image|frame|exposure)s?\b{_WITHIN_SENTENCE}"
    rf"\b(?:at|from)\s+(?P<clock>\d{{1,2}}:\d{{2}}(?::\d{{2}}(?:\.\d+)?)?)"
    rf"\s*(?:UTC?\b)?\s*(?:on|of)\s+(?P<date>{_DATE})",
    re.IGNORECASE,
)


def parse_acquisition_epoch(text: str) -> tuple[float, str] | None:
    """When the photometry came off an acquisition image, that image's time.

    The magnitudes in a spectroscopy circular are measured on the acquisition
    frame, minutes before the spectrum the circular goes on to describe. Timing
    them from the spectrum is wrong by that gap.
    """
    match = _ACQUISITION_RE.search(text)
    if match is None:
        return None
    return epoch_from_absolute(f"{match.group('date')} {match.group('clock')}")


def parse_observation_epoch(text: str) -> tuple[float, str] | None:
    """First absolute observation datetime stated in prose, as (obs_mjd, obs_time).

    Looks for a calendar datetime following observation language ("observed ...
    2026-06-05 03:41"), stepping over any that dates the trigger instead. Used
    to time prose photometry lists whose epoch lives in a separate sentence
    rather than a per-row column. A bare date gives a date-only pair, unless the
    circular states a time of day for that date somewhere else. None if none.
    """
    return _first_observation_epoch(text)


# "no evidence of the source prior to the GRB trigger time in previous GOTO
# observations taken at 2026-03-28 11:41:26 (-22.91h)" (GCN 44169), "the most
# recent survey image of the field, taken at 13:37:58 UT on 2026-01-24 (0.75
# days prior to the GRB trigger)" (GCN 43514), "pre-GRB GOTO observations taken
# at 19:59:53 on 2026-01-28 (t0-58.66h)" (GCN 43586): an image from before the
# trigger, which dates its own limit but not what the circular detected after.
_PRE_TRIGGER_CLAUSE_RE = re.compile(
    r"\bpre-?(?:trigger|GRB|burst|explosion)\b|\bprevious\b|\bmost\s+recent\b|\btemplates?\b"
    r"|\breference\s+(?:images?|epoch)\b|\blast\s+non-?detection\b"
    r"|\b(?:prior\s+to|before)\s+the\s+(?:[\w/-]+\s+){0,2}?(?:trigger|burst|GRB|alert)\b",
    re.IGNORECASE,
)
_PRE_TRIGGER_AFTER_RE = re.compile(
    r"[^.()\n]{0,40}?\(\s*(?:~\s*)?(?:\d+(?:\.\d+)?\s*[a-z]+\s+(?:prior\s+to|before)\b"
    r"|T_?0\s*[-\u2212]\s*\d|[-\u2212]\s*\d+(?:\.\d+)?\s*(?:s|min|h|hr|hrs|hours?|d|days?)\b)",
    re.IGNORECASE,
)


def _is_pre_trigger(text: str, pos: int) -> bool:
    """Whether the epoch stated at `pos` is an image taken before the trigger."""
    if _PRE_TRIGGER_CLAUSE_RE.search(_clause_before(text, pos)) is not None:
        return True
    return _PRE_TRIGGER_AFTER_RE.match(text, pos) is not None


def _first_observation_epoch(
    text: str, accept: Callable[[int], bool] | None = None
) -> tuple[float, str] | None:
    """parse_observation_epoch, considering only epochs stated where `accept` allows.

    An image taken before the trigger dates the circular's observations only
    when the circular states no other.
    """
    found: tuple[float, str] | None = None
    before: tuple[float, str] | None = None
    for finder in (_time_first_epochs, _verb_first_epochs, _date_first_epochs):
        for pos, pair in finder(text):
            if accept is not None and not accept(pos):
                continue
            if _is_pre_trigger(text, pos):
                before = before or pair
                continue
            precise = not is_date_only(pair[1])
            if found is None:
                if precise:
                    return pair
                found = pair
            elif precise and math.floor(pair[0]) == math.floor(found[0]):
                return pair
    return found or before


def stated_epochs(text: str) -> list[tuple[int, tuple[float, str]]]:
    """Every exposure time the circular states, with the offset it is stated at.

    Observation datetimes in any form parse_observation_epoch reads, acquisition
    image times, and bare "MJD 61379.470" mentions; trigger times left out.
    Sorted by position, so an epoch can be paired with the measurement it sits
    beside when a circular states several.
    """
    found: dict[int, tuple[float, str]] = {}
    for finder in (
        _acquisition_epochs,
        _time_first_epochs,
        _verb_first_epochs,
        _date_first_epochs,
        _mjd_epochs,
    ):
        for pos, pair in finder(text):
            found.setdefault(pos, pair)
    return sorted(found.items())


def _as_datetime(iso: str) -> datetime:
    return datetime.fromisoformat(iso.replace("Z", "+00:00"))


def _trigger_times(text: str) -> Iterator[datetime]:
    """Trigger times the circular states outright, then those it implies.

    An implied one comes from an exposure time stated with its offset from the
    trigger: "began at 2026-12-16T11:01:29 UTC, 304 seconds after T0". Not from
    the end of a span: "taken between 2026-11-30 19:37:18 UT and 2026-11-30
    20:07:04 UT (t0 -7.38h)" (GCN 46404) gives the span's offset, not its end's.
    """
    implied: list[datetime] = []
    for m in _DATETIME_RE.finditer(text):
        pair = epoch_from_absolute(m.group(0))
        if pair is None or is_date_only(pair[1]):
            continue
        if _is_trigger_epoch(text, m.start(), m.end()):
            yield _as_datetime(pair[1])
        elif _SPAN_START_BEFORE_RE.search(text, max(0, m.start() - 80), m.start()) is not None:
            continue
        elif (
            offset := _OFFSET_FROM_T0_AFTER_RE.match(text, m.end())
            or _T_MINUS_T0_AFTER_RE.match(text, m.end())
            or _T0_SIGNED_AFTER_RE.match(text, m.end())
        ) is not None:
            seconds = (
                float(offset.group("value")) * _OFFSET_UNIT_SECONDS[offset.group("unit")[0].lower()]
            )
            if offset.groupdict().get("sign") in ("-", "\u2212"):
                seconds = -seconds
            implied.append(_as_datetime(pair[1]) - timedelta(seconds=seconds))
    for m in _TIME_FIRST_RE.finditer(text):
        if not _is_trigger_epoch(text, m.start(), m.end()):
            continue
        pair = epoch_from_absolute(f"{m.group('date')} {m.group('clock')}")
        if pair is not None:
            yield _as_datetime(pair[1])
    yield from implied


def stated_trigger_epochs(text: str) -> list[float]:
    """MJDs of every trigger time the circular states or implies."""
    return [_to_pair(when)[0] for when in _trigger_times(text)]


def stated_trigger_time(text: str) -> datetime | None:
    """The trigger time T0 the circular states, or implies, if any."""
    return next(_trigger_times(text), None)


def _stated_mid_time(body: str, trigger_time: datetime | None) -> tuple[float, str] | None:
    """T0 plus a mid-exposure offset the circular states, when both are known."""
    if trigger_time is None:
        return None
    from circex.extract.regex.dates import parse_mid_time_offset

    offset = parse_mid_time_offset(body)
    if offset is None:
        return None
    return epoch_from_offset(trigger_time, offset.value, offset.unit)


def resolve_object_epochs(extraction: CircularExtraction, body: str) -> set[int]:
    """Time each candidate's rows from the paragraph that discusses it.

    A circular tabulating several candidates gives the table one epoch column at
    most, then describes each object in its own paragraph with the time it was
    seen. Applying the circular's single epoch to every row would put one
    object's measurement at another's time, so each object is timed from the
    paragraph that names it -- and only when that paragraph names no other.

    Returns the identities of the rows timed this way, so the circular-level
    backfill can tell them from a table that carried its own dates.
    """
    rows_by_object: dict[str, list[PhotometryExt]] = {}
    for row in extraction.photometry:
        if row.obs_mjd is not None or row.obs_time is not None or not row.object_name:
            continue
        rows_by_object.setdefault(row.object_name, []).append(row)
    if not rows_by_object:
        return set()

    # Every designation an object answers to, so a paragraph using the survey's
    # internal name is still recognised as being about the IAU-named object.
    aliases: dict[str, set[str]] = {}
    for row in extraction.photometry:
        if row.object_name:
            aliases.setdefault(row.object_name, {row.object_name}).update(row.object_aliases)

    timed: set[int] = set()
    for paragraph in re.split(r"\n\s*\n", body):
        named = [
            name for name, names in aliases.items() if any(alias in paragraph for alias in names)
        ]
        # Two objects in one paragraph leaves the time ambiguous; skip it rather
        # than attach one object's epoch to the other.
        if len(named) != 1:
            continue
        rows = rows_by_object.get(named[0])
        if not rows or _OWN_REDETECTION_RE.search(paragraph) is not None:
            continue
        values = [r.mag if r.mag is not None else r.limiting_mag for r in rows]

        def own_measurement(
            pos: int, text: str = paragraph, own: list[float | None] = values
        ) -> bool:
            return _dates_the_rows(text, pos, own)

        pair = _first_observation_epoch(paragraph, own_measurement)
        if pair is None:
            continue
        for row in rows:
            apply_epoch(row, pair)
            timed.add(id(row))
        rows_by_object.pop(named[0], None)
    return timed


# "first detected on 2026-10-20 at a r-band magnitude of 20.3", "at r = 20.3",
# "rose to about 18.6 mag": a magnitude a sentence states.
_SENTENCE_MAG_RE = re.compile(
    r"\bmag(?:nitude)?s?\s*(?:of|=|:|~|\u2248)?\s*(?:about\s+|~\s*)?(?P<a>\d{1,2}\.\d{1,3})\b"
    r"|\b[A-Za-z]{1,2}\s*(?:=|~|\u2248|>|<)\s*(?P<b>\d{1,2}\.\d{1,3})\b"
    r"|\b(?P<c>\d{1,2}\.\d{1,3})\s*(?:\(?(?:AB|Vega)\)?\s*)?mag\b",
    re.IGNORECASE,
)
# Below this a "g-r=0.2" is a colour and a "z = 0.31" a redshift, not a magnitude.
_LEAST_MAGNITUDE = 5.0
# Prose rounds the table's magnitude ("L = 19.3" for 19.29), so a value this
# close is the row's own. Another measurement differs by more: GCN 46370's
# discovery at 20.3 against the table's 19.29.
_SAME_MAGNITUDE = 0.1


# "ZTF23aabbszx is a nuclear source, and was first detected on 2023-01-25"
# (GCN 40421), "Forced photometry reveals ZTF pre-detections beginning on
# 2025-01-19" (GCN 39288): the candidate's history, 800 days before the
# neutrino in the first, where the magnitude its table gives is from the
# follow-up the circular reports. "ZTF25acammho/AT 2025abwy was inititally
# detected on 2025-10-03 in r-band, and was then redetected in our ToO
# observations three weeks later" (GCN 42521) is the same history, misspelt.
_HISTORY_RE = re.compile(
    r"\b(?:(?:first|initial(?:ly)?|ini\w*ally|originally|earliest)\s+"
    r"(?:detected|detection|seen|reported|observed|identified)|discovered|discovery\s+date"
    r"|pre-?detections?|forced\s+photometry|peak(?:ed|s)?|predates?|last\s+non-?detection)\b",
    re.IGNORECASE,
)
# "...and was then redetected in our ToO observations three weeks later"
# (GCN 42521): the object's rows are from the circular's own observations,
# whatever date its paragraph gives for its past.
_OWN_REDETECTION_RE = re.compile(
    r"\b(?:re-?detected|recovered|detected\s+again)\s+(?:\w+\s+){0,2}?in\s+(?:our|these|this)\b",
    re.IGNORECASE,
)


def _is_history(text: str, pos: int) -> bool:
    """Whether the epoch stated at `pos` dates the object's history rather than a measurement."""
    return _HISTORY_RE.search(_clause_before(text, pos)) is not None


def _sentence_around(text: str, pos: int) -> str:
    """The sentence of `text` that the offset `pos` falls in."""
    start = 0
    for m in _SENTENCE_END_RE.finditer(text, 0, pos):
        start = m.start() + 1
    end_match = _SENTENCE_END_RE.search(text, pos)
    return text[start : end_match.start() + 1 if end_match else len(text)]


def _sentence_states(text: str, pos: int, own: list[float | None]) -> tuple[bool, bool]:
    """Whether the sentence at `pos` states magnitudes, and whether one is the object's own.

    Prose rounds the table's magnitude ("L = 19.3" for 19.29), so one within
    _SAME_MAGNITUDE of a row's is that row's.
    """
    stated = [
        float(v)
        for m in _SENTENCE_MAG_RE.finditer(_sentence_around(text, pos))
        if (v := m.group("a") or m.group("b") or m.group("c")) is not None
        and float(v) >= _LEAST_MAGNITUDE
    ]
    mine = [v for v in own if v is not None]
    # Rounded first, so float noise in 19.4 - 19.3 does not tip it over.
    return bool(stated), any(round(abs(s - v), 6) <= _SAME_MAGNITUDE for s in stated for v in mine)


def _dates_the_rows(text: str, pos: int, own: list[float | None]) -> bool:
    """Whether the epoch stated at `pos` in an object's paragraph dates the object's rows.

    Not when its sentence gives the object another magnitude: "ZTF26accqpcr
    was first detected on 2026-10-20 at a r-band magnitude of 20.3" (GCN 46370)
    dates the discovery, not the table's r = 19.29. Nor when it dates the
    object's history without giving the rows' own magnitude: "was first
    detected on 2023-01-25" (GCN 40421) is the discovery of a source whose
    table magnitude comes from this circular's follow-up.
    """
    stated, its_own = _sentence_states(text, pos, own)
    if stated and not its_own:
        return False
    return its_own or not _is_history(text, pos)


# A row's offset from T0 in a whitespace table with a "T-T0 (start-end)"
# column: "D50   6.8-31.1 min   CR > 21.6" (GCN 46523). A range is the stack's
# start and end, a single value the exposure's own offset.
_T_MINUS_T0_COLUMN_RE = re.compile(r"\bT\s*[-\u2212\u2013]\s*T_?\{?0\}?(?!\w)", re.IGNORECASE)
_OFFSET_RANGE_RE = re.compile(
    r"(?<![\d.])(?P<lo>\d+(?:\.\d+)?)(?:\s*(?:-|\u2013|to)\s*(?P<hi>\d+(?:\.\d+)?))?\s*"
    r"(?P<unit>s|secs?|seconds?|min|mins|minutes?|h|hrs?|hours?|d|days?)\b",
    re.IGNORECASE,
)
# A cell lines up with its header to within this many characters.
_COLUMN_SLACK = 6


def _t_minus_t0_column_epoch(
    body: str, value: float, trigger_time: datetime
) -> tuple[float, str] | None:
    """T0 plus the offset in the T-T0 column of the one line stating `value`.

    The column is found from its header, the nearest line above in the same
    block that names T-T0, and the offset must sit under it, so an exposure
    time or a note elsewhere on the line is not taken for it.
    """
    lines = body.splitlines()
    token = f"{value:g}"
    hits = [i for i, line in enumerate(lines) if token in line]
    if len(hits) != 1:
        return None
    row = hits[0]
    for i in range(row - 1, -1, -1):
        if not lines[i].strip():
            return None
        header = _T_MINUS_T0_COLUMN_RE.search(lines[i])
        if header is None:
            continue
        cells = [
            m
            for m in _OFFSET_RANGE_RE.finditer(lines[row])
            if abs(m.start() - header.start()) <= _COLUMN_SLACK
        ]
        if len(cells) != 1:
            return None
        lo, hi = float(cells[0].group("lo")), cells[0].group("hi")
        offset = (lo + float(hi)) / 2.0 if hi is not None else lo
        return epoch_from_offset(trigger_time, offset, cells[0].group("unit")[0].lower())
    return None


# "obtained a series of unfiltered images starting at 00:13:21 UT (D50)": a
# time of day with no date of its own, which the trigger's date completes.
# "We observed from 03:01 to 03:53 UTC" (GCN 40117) puts the UT after the end
# of the range.
_CLOCK_ONLY_RE = re.compile(
    rf"\b(?:at|from|starting\s+at|beginning\s+at|between)\s+(?P<clock>{_CLOCK})\s*"
    rf"(?:UTC?\b|(?=(?:to|until|and|-|\u2013)\s*{_CLOCK}\s*UTC?\b))",
    re.IGNORECASE,
)
_DATE_JUST_BEFORE_RE = re.compile(rf"{_DATE}\s*(?:UTC?\b)?\s*,?\s*\Z", re.IGNORECASE)
# How far before T0 a time of day may fall and still be on T0's date: a
# prompt-phase exposure can start shortly before the trigger.
_BEFORE_TRIGGER_SLACK = timedelta(hours=1)
# A day a sentence names without its year: "On Dec 18", "18th December". Not
# a declination written "Dec 12 34 56" or "Dec 12:34:56".
_MONTH_DAY = r"(?:[12]\d|3[01]|0?[1-9])"
_MONTH_DAY_RE = re.compile(
    rf"\b(?P<month>{_MONTH})\.?\s+(?P<day>{_MONTH_DAY})(?:st|nd|rd|th)?\b"
    r"(?!:|\s+\d{1,2}\s+\d)"
    rf"|\b(?P<day2>{_MONTH_DAY})(?:st|nd|rd|th)?\s+(?P<month2>{_MONTH})\b",
    re.IGNORECASE,
)
_MONTH_NUMBERS = {
    name: number
    for number, name in enumerate(
        ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"),
        start=1,
    )
}
# Words that move a time of day off the day it would otherwise fall on: "two
# nights later", "on the second night", "the following evening".
_OTHER_DAY_RE = re.compile(
    r"\b(?:next|following|previous|preceding|second|third|fourth|fifth|subsequent)\s+"
    r"(?:night|day|evening|morning)s?\b"
    r"|\b(?:nights?|days?|evenings?|mornings?)\s+(?:later|after(?:wards)?|earlier|before)\b"
    r"|\b(?:tomorrow|yesterday)\b",
    re.IGNORECASE,
)
_PARAGRAPH_BREAK_RE = re.compile(r"\n[ \t]*\n")


def _paragraph_through_sentence(text: str, pos: int) -> str:
    """The paragraph `pos` falls in, up to the end of the sentence it falls in."""
    start = 0
    for m in _PARAGRAPH_BREAK_RE.finditer(text, 0, pos):
        start = m.end()
    end_match = _SENTENCE_END_RE.search(text, pos)
    return text[start : end_match.start() + 1 if end_match else len(text)]


def _mjd_date(mjd: float) -> date:
    return date.fromordinal(math.floor(mjd) + _MJD_ORDINAL)


def _names_another_day(text: str, days: set[date]) -> bool:
    """Whether `text` names a day other than `days`, or says it is another day.

    A full date, an MJD, or a month and day ("On Dec 18", whose year is the
    one any of `days` has), and words like "two nights later".
    """
    if _OTHER_DAY_RE.search(text) is not None:
        return True
    for m in _DATETIME_RE.finditer(text):
        pair = epoch_from_absolute(m.group(0))
        if pair is not None and _mjd_date(pair[0]) not in days:
            return True
    for m in _MJD_MENTION_RE.finditer(text):
        mjd = float(m.group("mjd"))
        if _MJD_LO < mjd < _MJD_HI and _mjd_date(mjd) not in days:
            return True
    month_days = {(d.month, d.day) for d in days}
    for m in _MONTH_DAY_RE.finditer(text):
        month = _MONTH_NUMBERS[(m.group("month") or m.group("month2"))[:3].lower()]
        if (month, int(m.group("day") or m.group("day2"))) not in month_days:
            return True
    return False


def _clock_time(clock: str) -> time | None:
    """An "HH:MM[:SS.s]" time of day, or None when it is not a valid one."""
    hour, minute, *more = clock.split(":")
    seconds = float(more[0]) if more else 0.0
    if int(hour) > 23 or int(minute) > 59 or seconds >= 60.0:
        return None
    micro = min(999_999, int(round(seconds % 1 * 1e6)))
    return time(int(hour), int(minute), int(seconds), micro)


def _clock_only_start(body: str, trigger_time: datetime) -> tuple[float, str] | None:
    """The first exposure start stated as a bare time of day, dated from T0.

    It is the first occurrence of that time of day from an hour before T0 on,
    so "00:13:21 UT" after a T0 of 23:58 the evening before rolls over to the
    next day. Prose that puts that time on another day ("on 2026-12-22,
    starting at 20:13 UT", "Two nights later ... starting at", "on 2026-12-22.
    The observations began at 20:13 UT") leaves T0's date with nothing to say
    about it, and the start is not used. That prose is the time's sentence and
    the rest of its paragraph before it.
    """
    t0 = trigger_time if trigger_time.tzinfo else trigger_time.replace(tzinfo=UTC)
    t0 = t0.astimezone(UTC)
    for verb in _VERB_RE.finditer(body):
        reach = _reach_end(body, verb.end())
        for m in _CLOCK_ONLY_RE.finditer(body, verb.end(), reach):
            before = body[max(0, m.start() - 40) : m.start()]
            if _DATE_JUST_BEFORE_RE.search(before) or _is_trigger_epoch(body, m.start(), m.end()):
                continue
            clock = _clock_time(m.group("clock"))
            if clock is None:
                continue
            when = datetime.combine(t0.date(), clock, tzinfo=UTC)
            while when < t0 - _BEFORE_TRIGGER_SLACK:
                when += timedelta(days=1)
            # The first start is on a day T0 cannot supply, and any later one
            # is no earlier: none of them is dated from T0. T0's own date,
            # stated beside it, is no other day.
            lead_up = _paragraph_through_sentence(body, m.start())
            if _names_another_day(lead_up, {t0.date(), when.date()}):
                return None
            return _to_pair(when)
    return None


def _time_from_trigger(rows: list[PhotometryExt], body: str, trigger_time: datetime) -> int:
    """Time untimed rows from a T0 the circular states but no exposure time, in place.

    Each row takes its own offset from T0 where its line gives one (a T-T0
    column, or a single offset beside the magnitude); the rest take the first
    exposure start the circular states as a bare time of day. Returns how many
    rows were timed.
    """
    from circex.extract.regex.dates import parse_time_offsets

    timed = 0
    for row in rows:
        value = row.mag if row.mag is not None else row.limiting_mag
        if value is None:
            continue
        pair = _t_minus_t0_column_epoch(body, value, trigger_time)
        if pair is None and (line := _line_containing(body, value)) is not None:
            offsets = parse_time_offsets(line)
            if len(offsets) == 1:
                pair = epoch_from_offset(trigger_time, offsets[0].value, offsets[0].unit)
        if pair is not None:
            apply_epoch(row, pair)
            timed += 1
    rest = [r for r in rows if r.obs_mjd is None and r.obs_time is None]
    if rest and (start := _clock_only_start(body, trigger_time)) is not None:
        for row in rest:
            apply_epoch(row, start)
            timed += 1
    return timed


# A Julian Date as a table prints it, "2460962.3649074" (GCN 42269), and a
# Modified one with its fraction, "61079.44815970" (GCN 43657). The fraction is
# what makes a bare number an epoch rather than a count or an exposure, and a
# JD is about 2.4 million where an MJD of this era has five figures. A period
# after it may end the sentence: "reaching V = 17.848 +/- 0.509 at JD
# 2460962.47774." (GCN 42251).
_JD_TOKEN_RE = re.compile(r"(?<![\d.])24\d{5}\.\d+(?!\d|\.\d)")
_MJD_TOKEN_RE = re.compile(r"(?<![\d.])[4-7]\d{4}\.\d{2,}(?!\d|\.\d)")
_JD_MINUS_MJD = 2400000.5
# The time of day a table gives its date in the next column: "| 2026-03-18 |
# 20:23:26.87 |" (GCN 44119), "2026-02-17     00:15:22" (GCN 43774), or with a
# stray space before the T, "2025-01-09 T11:51:01" (GCN 38891).
_CLOCK_NEXT_COLUMN_RE = re.compile(
    rf"[^\S\n]*(?:\(?UTC?\)?[^\S\n]*)?(?:\|[^\S\n]*)?(?:T[^\S\n]*)?(?P<clock>{_CLOCK})(?![\d:])",
    re.IGNORECASE,
)
# A clock in a column of its own is a time of day only where the table says
# so: the column after the date is headed "Start_UT" (GCN 44119), "Start
# Time" (GCN 43774), "|UTstart|" (GCN 39425) or "UT start" (GCN 46110).
# "| Disc. date | RA | Dec |" puts a sexagesimal right ascension there.
_COLUMN_GAP_RE = re.compile(r"\||[^\S\n]{2,}|\t")
_HEADER_CELL_SPLIT_RE = re.compile(r"[^\S\n]*\|[^\S\n]*|[^\S\n]{2,}|\t+")
_DATE_HEADER_RE = re.compile(r"date", re.IGNORECASE)
_TIME_HEADER_RE = re.compile(
    r"time|start|\bmid|\bend\b|hh:mm|clock|(?<![a-z])utc?(?![a-z])", re.IGNORECASE
)
_POSITION_HEADER_RE = re.compile(
    r"(?<![a-z])(?:ra|dec|decl)(?![a-z])|r\.a\.|right\s+asc|\balpha\b|\bdelta\b|[\u03b1\u03b4]",
    re.IGNORECASE,
)
# How far above a row its table's header may be: units lines, rules, and the
# telescope lines GCN 46110 puts under each row stand between them.
_HEADER_LOOKBACK_LINES = 12
_MARKED_UT_AFTER_RE = re.compile(r"[^\S\n]*\(?UTC?\b", re.IGNORECASE)


def _header_after_date(body: str, pos: int) -> str | None:
    """The header of the column after the date column, in the table the text at `pos` is in.

    The header is the nearest line above that names a date column and is not
    itself a row; None when there is none, or nothing follows the date.
    """
    end = body.rfind("\n", 0, pos)
    for _ in range(_HEADER_LOOKBACK_LINES):
        if end < 0:
            return None
        start = body.rfind("\n", 0, end) + 1
        line = body[start:end]
        end = start - 1
        if _DATE_HEADER_RE.search(line) is None or _DATETIME_RE.search(line) is not None:
            continue
        cells = [c for c in _HEADER_CELL_SPLIT_RE.split(line.strip()) if c]
        at = next((i for i, cell in enumerate(cells) if _DATE_HEADER_RE.search(cell)), len(cells))
        return cells[at + 1] if at + 1 < len(cells) else None
    return None


def _clock_dates_the_day(body: str, date_end: int, more: re.Match[str]) -> bool:
    """Whether the clock `more` found after a date at `date_end` is that date's time of day.

    Written beside the date, or marked UT, it is. In a column of its own it is
    only where the header of the column after the date says it holds times,
    not positions.
    """
    gap = body[date_end : more.start("clock")]
    if re.search(r"(?<![a-z])utc?(?![a-z])", gap, re.IGNORECASE) or _MARKED_UT_AFTER_RE.match(
        body, more.end()
    ):
        return True
    if _COLUMN_GAP_RE.search(gap) is None:
        return True
    header = _header_after_date(body, date_end)
    return (
        header is not None
        and _TIME_HEADER_RE.search(header) is not None
        and _POSITION_HEADER_RE.search(header) is None
    )


# What may stand between a magnitude and the time it was taken at for that time
# to be the magnitude's own: "L=19.58+/-0.08 AB mag at 2026-12-01 10:28:34 UT",
# "18.73 +/- 0.09 AB mag (+0.74h) at 2026-03-29 11:20:38 UT" (GCN 44169),
# "i = 21.23 +/- 0.04 (mid time: 2025-12-02T06:07:27" (GCN 42951), "z =
# 22.25+/-0.13, midtime: 2026-08-10 at 04:47:47 UT" (GCN 45340), "g = 21.10
# +/- 0.12,2025-11-03T22:30:38 UTC" (GCN 42577). The epoch may be labelled
# and bracketed, "g = 19.22 +/- 0.13 mag (MJD=60100.20252)" (GCN 33934), "V =
# 17.244 +/- 0.213 at mean JD 2460962.42529" (GCN 42251), or wrapped onto the
# next line, "R = 19.10 +/- 0.05 at\n2025-05-01 09:10:00 UT".
_JD_LABEL = r"(?:(?:mid|mean|median)[\s-]*)?[MHB]?JD\s*[:=~]?\s*"
_MEASURED_AT_RE = re.compile(
    r"\s*(?:\(?(?:AB|Vega)\)?\s*)?(?:mag(?:nitude)?s?\.?\s*)?(?:\([^()]{0,40}\)\s*)?"
    rf"(?:,?\s*(?:(?:taken|obtained|observed|measured)\s+)?(?:at|on)\s+(?:{_JD_LABEL})?"
    r"|,?\s*\(?\s*(?:(?:mid|mean|median)[\s-]*(?:time|epoch)|epoch)\s*(?:[:=]\s*|(?:at|of)\s+)?"
    rf"(?:{_JD_LABEL})?"
    rf"|,?\s*[(\[]\s*(?:{_JD_LABEL})?"
    r"|(?P<comma>\s*,\s*))",
    re.IGNORECASE,
)
# An epoch followed by a colon heads what comes after it: in "2025-05-01 10:00
# UT: r = 20.10 +/- 0.05, 2025-05-02 11:00 UT: r = 20.50" each date is the
# next magnitude's, not the one before it.
_LABELS_NEXT_RE = re.compile(r"[^\S\n]*(?:\(?UTC?\b\)?[^\S\n]*)?:(?!\d)", re.IGNORECASE)
# A magnitude as prose writes it, with its error: what an epoch written
# straight after belongs to, whether or not it became a row.
_MAGNITUDE_STATED_RE = re.compile(
    r"(?:\b[A-Za-z]{1,2}'?\s*(?:=|~|≈|>|<)\s*|\bmag(?:nitude)?s?\s*(?:of|=|:|~)?\s*)"
    r"\d{1,2}\.\d{1,3}(?:\s*(?:\+/-|\+-|±|\+/−)\s*\d+(?:\.\d+)?)?",
    re.IGNORECASE,
)
# How far past a measurement its own epoch may be written.
_MEASURED_AT_REACH = 160
_CLAUSE_BREAK_RE = re.compile(r"[,;\n]")
# "L=19.44 +/- 0.06 AB mag (t0 +8.59h)", "L=19.54 +/- 0.09 (+9.71h)" (GCN 46404),
# "L = 19.72 +/- 0.10 AB mag (+3.19h post trigger)" (GCN 40522): the
# magnitude's own offset from T0.
_MEASURED_OFFSET_RE = re.compile(
    r"\s*(?:\(?(?:AB|Vega)\)?\s*)?(?:mag(?:nitude)?s?\.?\s*)?[(\[]\s*(?:T_?\{?0\}?\s*)?"
    r"(?P<sign>[+\u2212-])\s*(?P<value>\d+(?:\.\d+)?)\s*"
    rf"(?P<unit>s|sec|seconds?|min|mins|minutes?|h|hr|hrs|hours?|d|days?)(?:\s*{_FROM_TRIGGER})?"
    r"\s*[)\]]",
    re.IGNORECASE,
)
# Two epochs with only this between them are one span or one table row's
# columns ("between 19:37:18 UT and 20:07:04 UT", "| 2025-04-25 | 2460790.527 |"),
# so the row is timed from where the span starts.
_ONE_SPAN_GAP_RE = re.compile(
    r"[\s|,]*(?:[(\uff08]?\s*UTC?\b\s*[)\uff09]?[\s|,]*)?(?:(?:and|to|until|-|\u2013)[\s|]*)?",
    re.IGNORECASE,
)


def _row_epoch_marks(
    body: str, published: datetime | None
) -> list[tuple[int, int, tuple[float, str]]]:
    """Every exposure time the body states, as (start, end, epoch), in text order.

    A calendar date with or without a time of day, a time of day put before
    its date, and a bare JD or MJD; trigger times, launch dates, bounds and
    dates credited to other circulars left out, and so is anything after the
    circular was published.
    """
    found: list[tuple[int, int, tuple[float, str]]] = []
    for m in _DATETIME_RE.finditer(body):
        start, end = m.start(), m.end()
        pair = epoch_from_absolute(m.group(0))
        if pair is None:
            continue
        if is_date_only(pair[1]):
            more = _CLOCK_NEXT_COLUMN_RE.match(body, end)
            if more is None:
                more = _TIME_OF_DAY_AFTER_RE.match(body, end)
            elif not _clock_dates_the_day(body, end, more):
                more = None
            clock = more.groupdict().get("clock") if more is not None else None
            if more is not None and clock:
                full = epoch_from_absolute(f"{m.group(0)} {clock}")
                if full is not None:
                    pair, end = full, more.end()
        found.append((start, end, pair))
    for m in _TIME_FIRST_RE.finditer(body):
        pair = epoch_from_absolute(f"{m.group('date')} {m.group('clock')}")
        if pair is not None:
            found.append((m.start("clock"), m.end(), pair))
    if published is not None:
        # Where the text is, for "R = 21.59 on Apr 18, 20:14 UT" (GCN 44351)
        # to read as the magnitude's own: its month and day, or time of day.
        # One joined to another epoch dates neither (GCN 40455).
        found.extend(
            (m.start("clock") if m.group("clock") else m.start("month2"), m.end(), pair)
            for m, pair in _yearless_epochs(body, published)
            if _YEARLESS_ALSO_RE.match(body, m.end()) is None
        )
    for m in _JD_TOKEN_RE.finditer(body):
        found.append((m.start(), m.end(), _to_pair(float(m.group()) - _JD_MINUS_MJD)))
    for m in _MJD_TOKEN_RE.finditer(body):
        found.append((m.start(), m.end(), _to_pair(float(m.group()))))
    latest = _to_pair(published)[0] + 1.0 if published is not None else _MJD_HI
    kept: list[tuple[int, int, tuple[float, str]]] = []
    covered = -1
    for start, end, pair in sorted(found, key=lambda mark: (mark[0], -mark[1])):
        # The date inside "at 19:59:53 on 2026-01-28" is part of that epoch,
        # kept or left out with it.
        if end <= covered:
            continue
        covered = end
        if _MJD_LO < pair[0] <= latest and _is_exposure_epoch(body, start, end, pair[0]):
            kept.append((start, end, pair))
    return kept


def _span_start_of(
    marks: list[tuple[int, int, tuple[float, str]]], body: str, *, first: bool = False
) -> tuple[float, str] | None:
    """The epoch a row is timed from among the marks before it: the last span's start.

    Marks with only separators between them are one span or one table row's
    columns ("from 2025-09-17 13:15:02 (UTC) to 2025-09-17 13:42:39 (UTC)", GCN
    41854); its first precise epoch stands for it, else its first. With
    `first`, the first span rather than the last.
    """
    if not marks:
        return None
    if first:
        group = [marks[0]]
        for mark in marks[1:]:
            if _ONE_SPAN_GAP_RE.fullmatch(body, group[-1][1], mark[0]) is None:
                break
            group.append(mark)
    else:
        group = [marks[-1]]
        for mark in reversed(marks[:-1]):
            if _ONE_SPAN_GAP_RE.fullmatch(body, mark[1], group[0][0]) is None:
                break
            group.insert(0, mark)
    precise = [pair for _, _, pair in group if not is_date_only(pair[1])]
    return precise[0] if precise else group[0][2]


# Where a row's sentence ends. A period after a capital is an initial ("PI: G.
# Anderson") and ends nothing, but one after the UT closing a datetime does:
# "measured on / 2022-01-21 09:54 UT. ZTF22aaajecp increased its luminosity to
# r=19.04" (GCN 31590) is two sentences, and read as one it dated the r=19.04
# to the last upper limit, three weeks before the transient was first seen.
_ROW_SENTENCE_END_RE = re.compile(r"(?:(?<![A-Z])|(?<=\bUT)|(?<=\bUTC))\.\s+[A-Z]")


class _Sentences:
    """The sentences of a body, each cut to its line, found once for all its rows.

    A period inside brackets ends no sentence: "covering the SVOM/MXT
    (Saccardi et al. GCN 45534) and EP/FXT (Mao et al. GCN 45543) error
    circles" (GCN 45556) is one.
    """

    def __init__(self, body: str) -> None:
        self.size = len(body)
        self.newlines = [m.start() for m in re.finditer("\n", body)]
        self.paragraphs = [m.end() for m in _PARAGRAPH_BREAK_RE.finditer(body)]
        self.cuts: list[int] = []
        depth = 0
        for m in re.finditer(r"[\n()\[\].]", body):
            ch = m.group()
            if ch == "\n":
                depth = 0
            elif ch in "([":
                depth += 1
            elif ch in ")]":
                depth = max(0, depth - 1)
            elif depth == 0 and _ROW_SENTENCE_END_RE.match(body, m.start()) is not None:
                self.cuts.append(m.start())

    def bounds(self, start: int, end: int) -> tuple[int, int]:
        """Where the sentence that text[start:end] sits in begins and ends."""
        k = bisect.bisect_left(self.newlines, start)
        lo = self.newlines[k - 1] + 1 if k else 0
        k = bisect.bisect_left(self.newlines, end)
        hi = self.newlines[k] if k < len(self.newlines) else self.size
        k = bisect.bisect_left(self.cuts, start)
        if k:
            lo = max(lo, self.cuts[k - 1] + 1)
        k = bisect.bisect_left(self.cuts, end)
        if k < len(self.cuts) and self.cuts[k] < hi:
            hi = self.cuts[k] + 1
        return lo, hi

    def paragraph_start(self, pos: int) -> int:
        """Where the paragraph `pos` falls in begins."""
        k = bisect.bisect_right(self.paragraphs, pos)
        return self.paragraphs[k - 1] if k else 0


_Mark = tuple[int, int, tuple[float, str]]


def _measured_at(body: str, end: int, mark: _Mark, next_start: int) -> bool:
    """Whether `mark` is the epoch written straight after the measurement ending at `end`.

    Only words like "mag (MJD=" or "at" stand between them, on one line or
    wrapped onto the next. An epoch heading what follows it ("2025-05-02 11:00
    UT: r = 20.50") is not the one before's, and one after a bare comma is the
    measurement's only when no other measurement follows it in the clause.
    """
    gap = _MEASURED_AT_RE.fullmatch(body, end, mark[0])
    if gap is None or _PARAGRAPH_BREAK_RE.search(body, end, mark[0]) is not None:
        return False
    if body.count("\n", end, mark[0]) > 1 or _LABELS_NEXT_RE.match(body, mark[1]):
        return False
    if gap.group("comma") is not None:
        clause = _CLAUSE_BREAK_RE.search(body, mark[1])
        if "\n" in body[end : mark[0]] or next_start < (clause.start() if clause else len(body)):
            return False
    return True


def _own_marks(
    body: str, spans: list[tuple[int, int]], marks: list[_Mark]
) -> dict[int, tuple[int, int]]:
    """The epoch written straight after each measurement, by where it starts: its span."""
    starts = [m[0] for m in marks]
    span_starts = sorted(s for s, _ in spans)
    owned: dict[int, tuple[int, int]] = {}
    for start, end in sorted(set(spans)):
        k = bisect.bisect_left(span_starts, end)
        next_start = span_starts[k] if k < len(span_starts) else len(body)
        stop = min(next_start, end + _MEASURED_AT_REACH)
        for i in range(bisect.bisect_left(starts, end), bisect.bisect_left(starts, stop)):
            if _measured_at(body, end, marks[i], next_start):
                owned.setdefault(marks[i][0], (start, end))
                break
    return owned


def _follows_measurement(body: str, lo: int, mark: _Mark) -> bool:
    """Whether a magnitude written between `lo` and `mark` has `mark` as its own epoch.

    "first detected by MASTER with r = 18.50 at MJD 60796.20, is clearly
    detected in our stacked images with r = 20.10": MASTER's epoch, not ours,
    whether or not MASTER's value became a row.
    """
    return any(
        _measured_at(body, m.end(), mark, len(body))
        for m in _MAGNITUDE_STATED_RE.finditer(body, max(lo, mark[0] - _MEASURED_AT_REACH), mark[0])
    )


def resolve_row_epochs(
    extraction: CircularExtraction,
    body: str,
    trigger_time: datetime | None = None,
    published: datetime | None = None,
) -> set[int]:
    """Time each row from the epoch written on its own line or in its own sentence, in place.

    A table states a time per row in a column the parser may not have read
    ("(JD)" in GCN 42269, "Time (MJD)" in GCN 43657, "DATE-OBS (Start_time)"
    in GCN 41431, a JD column of a table only the prose parser reads in GCN
    40263), and prose states one beside each magnitude: "detected at L=19.58
    AB mag at 2026-12-01 10:28:34 UT (t0 +7.47h)" (GCN 46404), "previous GOTO
    observations taken at 2026-03-28 11:41:26 (-22.91h) down to a 3-sigma
    depth of L>20.10" (GCN 44169). Giving every row the circular's single
    time instead put each at one instant, and consumers kept only the first.

    A row is timed from the epoch written straight after it ("... AB mag at
    <time>", "(MJD=60100.26712)", "(t0 +8.59h)" with T0 known), else from the
    nearest one before it on its line and in its sentence with no other
    measurement in between, else from what the measurement before it in that
    sentence was timed from that way, else from the sentence before, in the
    same paragraph, under the same rule. An epoch written straight after
    another measurement is that one's alone, and a detection is not timed from
    a date its clause gives for the last upper limit. A row a table dated to
    the day only takes a time of day for that same day, and none takes a date
    more than a day before its trigger's designation unless its sentence says
    the image came before the trigger.

    Returns the identities of the rows timed this way.
    """
    rows = extraction.photometry
    placed: list[tuple[int, int, int]] = []
    for idx in range(len(rows)):
        span = extraction.provenance.get(f"photometry[{idx}]")
        if span is not None and 0 <= span.start < span.end <= len(body):
            placed.append((span.start, span.end, idx))
    if not placed:
        return set()
    placed.sort()
    if not any(_needs_epoch(rows[idx]) for _, _, idx in placed):
        return set()
    marks = _row_epoch_marks(body, published)
    starts = [m[0] for m in marks]
    sentences = _Sentences(body)
    owned = _own_marks(body, [(s, e) for s, e, _ in placed], marks)
    own_of = {span: mark for mark, span in owned.items()}
    span_starts = sorted(s for s, _, _ in placed)
    span_ends = sorted(e for _, e, _ in placed)
    t0: list[datetime | None] = []
    fired = _designation_day(extraction, published)
    timed: set[int] = set()
    # The epoch each sentence's last measurement timed from before it took,
    # for the ones after it.
    carried: dict[int, tuple[float, str]] = {}
    stated: list[tuple[float, str] | None] = []

    def free(lo: int, hi: int, span: tuple[int, int]) -> list[_Mark]:
        """The marks in [lo, hi) not written straight after another measurement."""
        return [
            m
            for m in marks[bisect.bisect_left(starts, lo) : bisect.bisect_left(starts, hi)]
            if owned.get(m[0], span) == span and not _follows_measurement(body, lo, m)
        ]

    for start, end, idx in placed:
        row = rows[idx]
        if not _needs_epoch(row):
            continue
        day_only = row.obs_mjd is not None
        sentence, sentence_end = sentences.bounds(start, end)
        # Another measurement bounds the row's reach; a line's other bands share its span.
        k = bisect.bisect_right(span_ends, start)
        lo = max(sentence, span_ends[k - 1]) if k else sentence
        own = own_of.get((start, end))
        pair = marks[bisect.bisect_left(starts, own)][2] if own is not None else None
        k = bisect.bisect_left(span_starts, end)
        hi = min(sentence_end, span_starts[k]) if k < len(span_starts) else sentence_end
        if pair is None and (offset := _MEASURED_OFFSET_RE.match(body, end, hi)) is not None:
            if not t0:
                t0.append(trigger_time or stated_trigger_time(body))
            if t0[0] is not None:
                sign = -1.0 if offset.group("sign") != "+" else 1.0
                pair = epoch_from_offset(
                    t0[0], sign * float(offset.group("value")), offset.group("unit")[0].lower()
                )
        shared = pair is None
        if pair is None:
            before = free(lo, end, (start, end))
            if row.mag is not None:
                # "The last ZTF upper limit before the first detection was
                # measured on 2022-01-21 09:54 UT" (GCN 31590) dates no detection.
                before = [m for m in before if not _dates_a_non_detection(body, m[0])]
            pair = _span_start_of(before, body)
        if pair is None:
            pair = carried.get(sentence)
        if pair is None and lo == sentence > 0:
            # "A 300 s I-band image was obtained on Sep. 10 starting at 01:49
            # UT (...). No optical transient is detected ... down to I = 20.61
            # mag" (GCN 45556): the sentence before, in the same paragraph and
            # with no other measurement in between, unless it dates the
            # object's history or the row's own sentence names another day.
            k = bisect.bisect_right(span_ends, start)
            earlier = max(
                sentences.bounds(sentence - 1, sentence - 1)[0],
                sentences.paragraph_start(start),
                span_ends[k - 1] if k else 0,
            )
            pair = _span_start_of(
                [
                    m
                    for m in free(earlier, sentence, (start, end))
                    if not _is_history(body, m[0])
                    and (row.mag is None or not _dates_a_non_detection(body, m[0]))
                ],
                body,
                first=True,
            )
            if pair is not None and _names_another_day_note(
                body[sentence:sentence_end], _mjd_date(pair[0])
            ):
                pair = None
        if pair is None or (day_only and not _same_day_clock(pair, row.obs_mjd)):
            continue
        if is_date_only(pair[1]):
            # "2025-02-20: r > 25.0 mag" (GCN 39421) names the night whose start
            # the prose gives to the second: the row's day, at that time.
            if not stated:
                stated.append(parse_observation_epoch(body))
            if stated[0] is not None and _same_day_clock(stated[0], pair[0]):
                pair = stated[0]
        if (
            fired is not None
            and pair[0] < fired - _BEFORE_DESIGNATION_DAYS
            and not _says_pre_trigger(body[sentence:sentence_end])
        ):
            continue
        apply_epoch(row, pair)
        timed.add(id(row))
        if shared:
            # An epoch the row's own measurement claimed is not passed on:
            # "r = 20.46 ... (MJD = 60796.5457) and i = 20.10" leaves the i
            # band's time to its own.
            carried[sentence] = pair
    return timed


def _needs_epoch(row: PhotometryExt) -> bool:
    """Whether a row is untimed, or timed to the day only."""
    if row.obs_mjd is None and row.obs_time is None:
        return True
    return row.obs_mjd is not None and is_date_only(row.obs_time)


# "The last ZTF upper limit before the first detection was measured on"
# (GCN 31590), "the last non-detection was on": a date the source was not seen on.
_NON_DETECTION_DATE_RE = re.compile(
    r"\b(?:last|latest|previous|most\s+recent)\s+(?:[\w/-]+\s+){0,2}?"
    r"(?:upper\s+limits?|non-?detections?)\b",
    re.IGNORECASE,
)


def _dates_a_non_detection(body: str, pos: int) -> bool:
    """Whether the epoch stated at `pos` is the date of a last non-detection."""
    return _NON_DETECTION_DATE_RE.search(_clause_before(body, pos)) is not None


# "The 5-sigma limiting magnitudes of the images are g>24.8, i>23.9 (08-20) and
# g>23.9, i>23.2 (08-21)" (GCN 41480): a month and day in brackets.
_DAY_NOTE_RE = re.compile(r"\(\s*(?P<month>[01]?\d)[-/](?P<day>[0-3]?\d)\s*\)")


def _names_another_day_note(sentence: str, day: date) -> bool:
    """Whether a sentence names a day other than `day`, in words or as a bracketed "(08-20)"."""
    if _names_another_day(sentence, {day}):
        return True
    return any(
        (int(m.group("month")), int(m.group("day"))) != (day.month, day.day)
        for m in _DAY_NOTE_RE.finditer(sentence)
    )


def _same_day_clock(pair: tuple[float, str], day_mjd: float | None) -> bool:
    """Whether `pair` gives a time of day on the day `day_mjd` falls on."""
    return (
        day_mjd is not None
        and not is_date_only(pair[1])
        and math.floor(pair[0]) == math.floor(day_mjd)
    )


# "GRB 250329A", "EP260329b", "IceCube-250207A", "LIGO/Virgo/KAGRA S250328ae",
# "FRB 20250316A", "sb25061218": a trigger's designation carries the UT day it
# fired on.
_DESIGNATION_DAY_RE = re.compile(
    r"\b(?:GRB|EP|IceCube-|S|FRB|sb)\s?(?:20(?=\d{6}[A-Z]))?(?P<yy>\d{2})(?P<mm>\d{2})(?P<dd>\d{2})"
    r"(?:[A-Za-z]{1,3}|\d{2})?\b"
)
# A row's own line or sentence dated more than this before its trigger's day
# is a slip of the date, not an exposure: GCN 39922's table gives
# "2025-03-21" for an observation of GRB 250329A 1.49 h after the trigger.
_BEFORE_DESIGNATION_DAYS = 1.0
# How a sentence says what it dates came before the trigger: "(-22.91h)",
# "(t0-58.66h)", or the words _PRE_TRIGGER_CLAUSE_RE looks for.
_NEGATIVE_OFFSET_RE = re.compile(r"\(\s*(?:~\s*)?(?:T_?0\s*)?[-\u2212]\s*\d", re.IGNORECASE)


# Without a publication date, a two-digit year this high is the 1990s: GRB
# designations began in 1991, and none is from the 2090s.
_LAST_20TH_CENTURY_YY = 90


def _designation_day(
    extraction: CircularExtraction, published: datetime | None = None
) -> float | None:
    """The MJD of the earliest day the event's trigger designations name, if any.

    The century is the one that puts the day no later than the circular:
    "GRB 990123" (GCN 260) fired in 1999, and read as 2099 it put every
    epoch the circular states more than a day before its trigger.
    """
    names = extraction.event.event_name if extraction.event is not None else None
    if names is None:
        return None
    days = []
    for name in [names] if isinstance(names, str) else names:
        for m in _DESIGNATION_DAY_RE.finditer(name):
            yy, month, day_of_month = int(m.group("yy")), int(m.group("mm")), int(m.group("dd"))
            try:
                day = date(2000 + yy, month, day_of_month)
                if (published is not None and day > published.date() + timedelta(days=1)) or (
                    published is None and yy >= _LAST_20TH_CENTURY_YY
                ):
                    day = date(1900 + yy, month, day_of_month)
            except ValueError:
                continue
            days.append(float(day.toordinal() - _MJD_ORDINAL))
    return min(days, default=None)


def _says_pre_trigger(sentence: str) -> bool:
    """Whether a sentence says the image it dates was taken before the trigger."""
    return (
        _PRE_TRIGGER_CLAUSE_RE.search(sentence) is not None
        or _NEGATIVE_OFFSET_RE.search(sentence) is not None
    )


def _kind(row: PhotometryExt) -> tuple[str | None, str | None, bool]:
    """A row's object, filter, and whether it is a detection rather than a limit."""
    return row.object_name, row.filter, row.mag is not None


def resolve_observation_epoch(
    extraction: CircularExtraction,
    body: str,
    trigger_time: datetime | None = None,
    timed_per_object: set[int] | None = None,
    published: datetime | None = None,
) -> None:
    """Backfill a single circular-level observation epoch onto untimed rows, in place.

    For prose photometry lists ("g = 19.69 +/- 0.04", magnitudes on their own
    lines) the observation time is stated once, in a separate sentence, not per
    row. When EVERY photometry row lacks an epoch and the body states one
    observation datetime, apply it to all rows. Guarded to all-untimed so a
    partially-dated table is never clobbered; notes the inference for the record.

    A circular whose only full datetime is the trigger's ("T0 = 2026-12-20
    00:06:32 UT") still times its exposures from it: each row from its own
    offset from T0, else from a bare time of day ("starting at 00:13:21 UT") on
    T0's date, rather than leaving every row untimed.

    With the circular's publication date, a time of day it puts on a month and
    day without a year dates the exposures too, or the time of a day the prose
    otherwise gives only as a date.
    """
    if not extraction.photometry:
        return
    # Rows already timed from their own object's paragraph, or from their own
    # line or sentence, are not evidence that this table carried dates, so they
    # neither block the backfill nor take it.
    per_object = timed_per_object or set()
    pending = [r for r in extraction.photometry if id(r) not in per_object]
    if not pending:
        return
    if any(r.obs_mjd is not None or r.obs_time is not None for r in pending):
        return
    # A datetime in the prose is usually when the exposures began; where the
    # circular also states the mid-time, that is the epoch of the measurement.
    pair = _stated_mid_time(body, trigger_time) or parse_observation_epoch(body)
    if published is not None and (pair is None or is_date_only(pair[1])):
        yearless = _yearless_observation_epoch(body, published)
        if yearless is not None and (
            pair is None or math.floor(yearless[0]) == math.floor(pair[0])
        ):
            pair = yearless
    if pair is not None:
        # Nor does a detection, or a limit, whose filter has another the text
        # times on its own at the circular's single time: that time is the
        # other's. GCN 40522 states it for a pre-trigger detection, "at
        # 2025-05-21 01:24:41 (-20.95h pre-trigger) with L = 19.38", not for
        # its L = 19.72 at +3.19 h; GCN 41490 for its own r = 20.9, not for
        # the host's r = 21.79 from the Legacy Survey.
        taken = {
            (_kind(r), round(r.obs_mjd, 5))
            for r in extraction.photometry
            if id(r) in per_object and r.obs_mjd is not None
        }
        pending = [r for r in pending if (_kind(r), round(pair[0], 5)) not in taken]
        if not pending:
            return
    if pair is None:
        t0 = trigger_time or stated_trigger_time(body)
        if t0 is not None and (timed := _time_from_trigger(pending, body, t0)):
            extraction.extraction_meta.notes.append(
                f"{timed} photometry row(s) timed from the trigger time {_to_pair(t0)[1]} "
                "and the offsets or time of day the circular states"
            )
        return
    for row in pending:
        apply_epoch(row, pair)
    extraction.extraction_meta.notes.append(
        f"observation epoch {pair[1]} (single circular-level time) applied to "
        f"{len(pending)} of {len(extraction.photometry)} photometry row(s)"
    )


def resolve_inline_offsets(
    extraction: CircularExtraction, body: str, trigger_time: datetime | None
) -> None:
    """Pair each row with an offset stated on its own line, in place.

    A circular that lists several epochs usually writes each one beside its
    magnitude ("r = 20.92 +/- 0.19 AB (mid-time 38.66 min after the trigger)").
    The offsets are only ambiguous when they sit apart from the measurements, so
    a row is timed here when exactly one offset shares its line.
    """
    from circex.extract.regex.dates import parse_time_offsets

    if trigger_time is None or not extraction.photometry:
        return

    untimed = [r for r in extraction.photometry if r.obs_mjd is None and r.obs_time is None]
    if not untimed:
        return

    for row in untimed:
        value = row.mag if row.mag is not None else row.limiting_mag
        if value is None:
            continue
        line = _line_containing(body, value)
        if line is None:
            continue
        offsets = parse_time_offsets(line)
        if len(offsets) != 1:
            continue
        pair = epoch_from_offset(trigger_time, offsets[0].value, offsets[0].unit)
        if pair is None:
            continue
        apply_epoch(row, pair)


_INLINE_MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*"
# "Sep 25.171   16.44   Rc   300 x 4   >18.9": the older tables give the month
# and a decimal day beside each magnitude and leave the year to the reader.
_INLINE_DATE_RE = re.compile(rf"\b({_INLINE_MONTH})\s+(\d{{1,2}}(?:\.\d+)?)\b", re.IGNORECASE)


def _year_for(month_day: str, published: datetime) -> tuple[float, str] | None:
    """`month_day` in the year that puts it shortly before publication.

    A circular published in January reports on December, so the previous year
    is tried as well. The window back is a season rather than a year: reports
    follow their observation by days or weeks, and allowing a year lets a date
    land in the wrong one -- measured against the burst dates the subjects
    name, widening 90 days to 400 bought no extra rows and six wrong ones.
    """
    best = None
    for year in (published.year, published.year - 1):
        pair = epoch_from_absolute(f"{year} {month_day}")
        if pair is None:
            continue
        published_mjd = _to_pair(published)[0]
        if not (-2.0 <= published_mjd - pair[0] <= 90.0):
            continue
        if best is None or pair[0] > best[0]:
            best = pair
    return best


# "At 01:46 UTC, March 30th, the Dark Energy Camera (DECam) began the second
# epoch" (GCN 39992), "Our first observation was done at 20:36:20 UT on October
# 13" (GCN 42492), "starting on Sep 24, 04:24 UT" (GCN 45717), "obtained on
# Sep. 10 starting at 01:49 UT", "(mid-time Sep. 12 03:16 UT" (GCN 45556): a
# time of day and a month and day, the year left to the circular's own date.
_YEARLESS_EPOCH_RE = re.compile(
    rf"\bat\s+(?P<clock>{_CLOCK})\s*(?:UTC?\b)?\s*,?\s*(?:on\s+)?"
    rf"(?P<month>{_MONTH})\.?\s+(?P<day>{_MONTH_DAY})(?:st|nd|rd|th)?\b(?![,\s]*\d{{4}})"
    rf"|\b(?:on|mid-?time)\s+(?P<month2>{_MONTH})\.?\s+(?P<day2>{_MONTH_DAY})(?:st|nd|rd|th)?\b"
    rf"(?![,\s]*\d{{4}}),?\s+(?:(?:starting|beginning)\s+)?(?:at\s+)?(?P<clock2>{_CLOCK})\s*UTC?\b",
    re.IGNORECASE,
)
# "At 01:20 UTC April 6th and 00:14 UTC April 25th" (GCN 40455): a second
# epoch joined to the first.
_YEARLESS_ALSO_RE = re.compile(
    rf"\s*(?:,|and|&)\s*(?:at\s+)?{_CLOCK}\s*(?:UTC?\b)?\s*,?\s*(?:on\s+)?{_MONTH}\.?\s+{_MONTH_DAY}",
    re.IGNORECASE,
)


def _yearless_observation_epoch(body: str, published: datetime) -> tuple[float, str] | None:
    """The first exposure time the body gives as a time of day on a month and day.

    One joined to another ("At 01:20 UTC April 6th and 00:14 UTC April 25th",
    GCN 40455) leaves which of them dates the photometry open, and is not taken.
    """
    for m, pair in _yearless_epochs(body, published):
        return None if _YEARLESS_ALSO_RE.match(body, m.end()) is not None else pair
    return None


def _yearless_epochs(
    body: str, published: datetime
) -> Iterator[tuple[re.Match[str], tuple[float, str]]]:
    """Each exposure time the body gives as a time of day on a month and day."""
    for m in _YEARLESS_EPOCH_RE.finditer(body):
        month, day_of_month = (
            m.group("month") or m.group("month2"),
            m.group("day") or m.group("day2"),
        )
        day = _year_for(f"{month} {day_of_month}", published)
        clock = m.group("clock") or m.group("clock2")
        pair = epoch_from_absolute(f"{day[1]} {clock}") if day is not None else None
        if pair is not None and _is_exposure_epoch(body, m.start(), m.end(), pair[0]):
            yield m, pair


def resolve_inline_dates(
    extraction: CircularExtraction, body: str, published: datetime | None
) -> None:
    """Date each row from a month and day written on its own line, in place.

    Only the year is missing from these, and only the circular's own date
    supplies it. A row is timed when exactly one such date shares its line, the
    same rule inline offsets are held to.
    """
    # Without a month and day anywhere, no line has one: the search per row
    # below is a scan of the whole body.
    if published is None or not extraction.photometry or _INLINE_DATE_RE.search(body) is None:
        return
    for row in extraction.photometry:
        if row.obs_mjd is not None or row.obs_time is not None:
            continue
        value = row.mag if row.mag is not None else row.limiting_mag
        if value is None:
            continue
        line = _line_containing(body, value)
        if line is None:
            continue
        found = _INLINE_DATE_RE.findall(line)
        if len(found) != 1:
            continue
        pair = _year_for(f"{found[0][0]} {found[0][1]}", published)
        if pair is not None:
            apply_epoch(row, pair)


def _line_containing(body: str, value: float) -> str | None:
    """The one line stating this magnitude, or None if it is not unique."""
    token = f"{value:g}"
    hits = [line for line in body.splitlines() if token in line]
    return hits[0] if len(hits) == 1 else None


# "from 2016/03 28.14 to 2016/03 28.39 UTC": RATIR and others state the window
# the whole set of bands was stacked over, rather than an epoch per row. The
# date forms here are the ones epoch_from_absolute already reads; only the
# sentence around them is new.
_WINDOW_DATE = r"20[0-4]\d[/-]\s?\d{1,2}[\s/-]\d{1,2}\.\d+"
_STATED_WINDOW_RE = re.compile(
    rf"\bfrom\s+(?P<start>{_WINDOW_DATE})\s+to\s+(?P<end>{_WINDOW_DATE})",
    re.IGNORECASE,
)


def resolve_stated_window(extraction: CircularExtraction, body: str) -> None:
    """Date rows from the one observing window the circular states, in place.

    The measurement is the stack over that window, so its mid-point is the
    epoch -- the same convention as a stated mid-exposure time. Applied only
    when the body names a single window: several windows cannot be paired with
    rows without guessing which band came from which.
    """
    if not extraction.photometry:
        return
    windows = set()
    for m in _STATED_WINDOW_RE.finditer(body):
        start = epoch_from_absolute(m.group("start"))
        end = epoch_from_absolute(m.group("end"))
        if start is None or end is None or end[0] < start[0]:
            continue
        windows.add((start[0], end[0]))
    if len(windows) != 1:
        return
    (lo, hi) = next(iter(windows))
    pair = normalize_pair((lo + hi) / 2.0, None)
    if pair is None:
        return
    for row in extraction.photometry:
        if row.obs_mjd is None and row.obs_time is None:
            apply_epoch(row, pair)


def resolve_relative_epochs(extraction: CircularExtraction, trigger_time: datetime | None) -> None:
    """Fill obs_mjd/obs_time on rows that lack an epoch, in place.

    Conservative single-epoch rule: only applied when the circular has exactly
    one distinct relative offset (one time_offset, or several that resolve to
    the same MJD) and a trigger time is known. That single epoch is applied to
    every photometry row still missing a time. Multiple distinct offsets are
    ambiguous to pair with rows, so those are left null rather than guessed.
    """
    if trigger_time is None or not extraction.photometry:
        return
    resolved: set[tuple[float, str]] = set()
    for off in extraction.time_offsets:
        pair = epoch_from_offset(trigger_time, off.value, off.unit)
        if pair is not None:
            resolved.add(pair)
    if len(resolved) != 1:
        return
    pair = next(iter(resolved))
    for row in extraction.photometry:
        if row.obs_mjd is None and row.obs_time is None:
            apply_epoch(row, pair)
