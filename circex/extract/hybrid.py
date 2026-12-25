"""HybridExtractor — per-field routing between regex and a grammar-constrained LLM.

Each field is served by whichever extractor's *failure mode that field can
tolerate*. This is the production system the four-way eval points to: a regular
expression is precise on lexically regular / structured fields and silent on
semantically mediated ones, while a constrained language model is the reverse.
Routing each field to its stronger extractor dominates either one alone.

The routing table below is grounded in a measured bake-off on 805 optical
circulars:

  - event names       -> regex   (regex emits fewer false-positive designations)
  - coordinates       -> regex   (the LLM emits 0% localizations as prompted;
                                   regex converts sexagesimal -> degrees)
  - photometry        -> LLM     (2,648 rows vs 964 — reads prose + odd tables)
  - classification    -> LLM     (regex classification is event-type defaults
                                   plus star-name contaminants — precision-poor)
  - redshift          -> LLM     (constrained F1 0.935 > regex 0.862)

For fields where both can contribute, the routing is primary -> secondary: the
secondary fills in only when the primary produced nothing. Provenance spans are
carried over from whichever extractor supplied each field, so the merged result
round-trips through ``to_label_fields`` for snippet-level human validation.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from datetime import datetime

from circex.data.telescopes import canonicalize_telescope
from circex.extract.guards import apply_text_guards
from circex.extract.protocol import Circular, Extractor
from circex.extract.regex.mag_table import infer_bandpass_for, normalize_filter
from circex.extract.regex.redshift import disclaimed_value
from circex.extract.regex.telescope import parse_telescope_with_span
from circex.extract.timing import (
    DATE_ONLY_MJD_ERROR,
    apply_epoch,
    date_only_pair,
    epoch_from_offset,
    is_date_only,
    parse_acquisition_epoch,
    parse_observation_epoch,
    stated_epochs,
    stated_trigger_epochs,
)
from circex.schema import (
    CircularExtraction,
    Classification,
    ExtractionMeta,
    PhotometryExt,
    Redshift,
)
from circex.schema.span import Span

# field name -> (primary source, secondary source | None). Source is "regex" | "llm".
# A field taken from a source also inherits that source's provenance spans.
_ROUTING: dict[str, tuple[str, str | None]] = {
    "event": ("regex", "llm"),  # fewer false-positive designations
    "localization": ("regex", None),  # LLM emits no coordinates as prompted
    "follow_up": ("llm", "regex"),
    "datetime_": ("llm", "regex"),
    "time_offsets": ("llm", None),  # only the LLM produces these
    "photometry": ("llm", "regex"),  # 2,648 vs 964 rows
    "spectroscopy": ("llm", "regex"),
    "classification": ("llm", None),  # regex classification is defaults + contaminants
    "redshift": ("llm", "regex"),  # constrained F1 0.935 > regex 0.862
    "reporter": ("llm", "regex"),
}


# The LLM writes an X-ray band or a radio frequency into `filter` as prose
# ("0.5-10 keV"), which carries no bandpass and routes to no instrument. Regex
# parses those into energy_band_kev/frequency_ghz, so its structured rows stand
# in for the LLM's prose ones.
_BAND_AS_FILTER_RE = re.compile(
    r"\d\s*(?:-|–|to)\s*\d.*\b(?:keV|MeV|GHz|MHz)\b|\b(?:keV|GHz|MHz)\b", re.I
)


def _settle_redshift(
    fields: dict[str, object], body: str, regex_source: CircularExtraction
) -> str | None:
    """Reconcile the two readings of a redshift. Returns a note, if there is one.

    The LLM is the better reader of the number, but it answers the question it
    was asked and reports whatever redshift the circular contains. A catalogue
    redshift for a galaxy the authors offer as a *candidate* host -- hedged with
    a chance-coincidence probability, an offset, an "if associated" -- is not
    the transient's, and the regex already knows how to spot that context.
    """
    redshift = fields.get("redshift")
    if not isinstance(redshift, Redshift) or redshift.redshift is None:
        return None

    if (cue := disclaimed_value(body, redshift.redshift)) is not None:
        fields["redshift"] = None
        return (
            f"redshift {redshift.redshift:g} dropped: stated only for a "
            f"conditionally associated object ({cue!r})"
        )

    # Same number, two readings of what kind it is: the regex read the words
    # beside it, so its answer stands where it has one.
    from_regex = regex_source.redshift
    if (
        from_regex is not None
        and from_regex.redshift == redshift.redshift
        and from_regex.redshift_type is not None
        and from_regex.redshift_type != redshift.redshift_type
    ):
        fields["redshift"] = redshift.model_copy(update={"redshift_type": from_regex.redshift_type})
    return None


def _regex_epoch(regex_source: CircularExtraction) -> tuple[float, str] | None:
    """The single epoch regex read, when its rows agree on one.

    A row parsed from a table carries the epoch that row states, which is more
    specific than a time recovered from the prose: a table giving the
    mid-exposure beats "starting at 13:44 UT" by half the exposure. Rows
    disagreeing means several epochs, and no one of them speaks for the rest.
    """
    epochs = {
        (row.obs_mjd, row.obs_time)
        for row in regex_source.photometry
        if row.obs_mjd is not None and row.obs_time is not None
    }
    return epochs.pop() if len(epochs) == 1 else None


# Two readings of one measurement agree on the band and on the number to within
# this many magnitudes; anything looser could pair two epochs of a light curve.
_SAME_MAG_TOL = 0.01
# An epoch this close to a stated trigger time is the trigger itself. A
# follow-up exposure is seldom centred on the burst to within seconds, so a row
# stamped there was usually given T0 for want of its own time.
_TRIGGER_TOL_DAYS = 10.0 / 86400.0
# Observations that straddle the trigger, where T0 is a fair epoch: GWAC's
# "upper limits ... from -127 s to 101 seconds post the trigger" or "from
# T0-11 s to T0+101 sec" (GCN 46508), "during the prompt emission phase".
_COVERS_TRIGGER_RE = re.compile(
    r"\b(?:from|between)\s+(?:T_?0\s*)?[-\u2212\u2013]\s*\d+(?:\.\d+)?\s*"
    r"(?:s|sec|seconds?|min|mins|minutes?)\b"
    r"|\bduring\s+(?:the\s+)?(?:[\w-]+\s+){0,2}?prompt\b"
    r"|\bsimultaneous(?:ly)?\s+(?:with|to)\s+(?:the\s+)?(?:[\w/-]+\s+){0,2}?"
    r"(?:trigger|burst|prompt|GRB)\b",
    re.IGNORECASE,
)
# The same words in a gamma-ray circular date a spectrum or a light curve
# ("the time-averaged spectrum from T0-0.68 s to T0+7.16 s"), not an optical
# exposure, so the sentence has to be about images or limits.
_OPTICAL_SENTENCE_RE = re.compile(
    r"\b(?:frames?|images?|exposures?|limits?|limiting|monitor\w*|observ\w*|mag(?:nitude)?s?)\b",
    re.IGNORECASE,
)
_HIGH_ENERGY_SENTENCE_RE = re.compile(
    r"\b(?:spectr\w*|keV|MeV|light\s*curve|photon\s+flux|peak\s+(?:rate|flux)|T90|counts?)\b",
    re.IGNORECASE,
)


def _covers_trigger(body: str) -> bool:
    """Whether the circular describes optical observations that straddle the trigger."""
    for m in _COVERS_TRIGGER_RE.finditer(body):
        start = max(body.rfind(". ", 0, m.start()), body.rfind("\n\n", 0, m.start())) + 1
        stop = body.find(". ", m.end())
        sentence = body[start : stop if stop >= 0 else len(body)]
        if _OPTICAL_SENTENCE_RE.search(sentence) and not _HIGH_ENERGY_SENTENCE_RE.search(sentence):
            return True
    return False


# Epochs agreeing to this many decimal places of a day (under 0.1 s) are one
# epoch written two ways, not two.
_EPOCH_DECIMALS = 6
# A time of day the circular writes as exactly midnight, which makes an MJD
# with no fraction a real time rather than a date whose time was dropped.
_STATED_MIDNIGHT_RE = re.compile(r"(?<![\d:])0?0:00(?::00(?:\.0+)?)?\s*UTC?\b|T00:00", re.I)


def _same_measurement(a: PhotometryExt, b: PhotometryExt) -> bool:
    """Whether two rows read the same number in the same band."""
    if not a.filter or not b.filter:
        return False
    if normalize_filter(a.filter.strip()) != normalize_filter(b.filter.strip()):
        return False
    return any(
        x is not None and y is not None and abs(x - y) <= _SAME_MAG_TOL
        for x, y in ((a.mag, b.mag), (a.limiting_mag, b.limiting_mag))
    )


def _take_regex_row_epochs(rows: list[PhotometryExt], regex_source: CircularExtraction) -> set[int]:
    """Give each row the epoch of the regex row that read the same measurement.

    Only when regex timed its rows apart. A table parsed row by row carries
    each row's epoch from that row's own span, but one epoch shared by every
    regex row is a circular-level time, no more specific than the prose, and
    copying it would flatten the rows the model kept apart. Returns the
    identities of the rows given an epoch.
    """
    timed = [r for r in regex_source.photometry if r.obs_mjd is not None]
    if len({round(r.obs_mjd or 0.0, _EPOCH_DECIMALS) for r in timed}) < 2:
        return set()
    taken: set[int] = set()
    for row in rows:
        epochs = {
            (r.obs_mjd, r.obs_time, r.obs_mjd_error) for r in timed if _same_measurement(row, r)
        }
        # A row matching rows at different epochs could be either of them.
        if len(epochs) != 1:
            continue
        row.obs_mjd, row.obs_time, row.obs_mjd_error = epochs.pop()
        taken.add(id(row))
    return taken


def _is_date_only_row(row: PhotometryExt, body: str) -> bool:
    """Whether a row's epoch is known only to the day.

    Either it says so, or it is an MJD with no fraction at all: a date whose
    time of day was dropped on the way, unless the circular really does state
    midnight.
    """
    if row.obs_mjd is None:
        return False
    if row.obs_mjd_error is not None:
        return row.obs_mjd_error >= DATE_ONLY_MJD_ERROR
    if row.obs_mjd != math.floor(row.obs_mjd):
        return False
    return _STATED_MIDNIGHT_RE.search(body) is None


def _settle_on(row: PhotometryExt, stated: tuple[float, str], body: str) -> None:
    """Give a row the circular's stated epoch, unless the row already says more."""
    if is_date_only(stated[1]):
        # The circular names only the day. A time the row gives on that day is
        # finer than that, so it stands; anything else yields to the date.
        same_day = row.obs_mjd is not None and math.floor(row.obs_mjd) == math.floor(stated[0])
        if same_day and not _is_date_only_row(row, body):
            return
    apply_epoch(row, stated)


def _nearest_epoch_before(
    row: PhotometryExt, body: str, candidates: list[tuple[int, tuple[float, str]]]
) -> tuple[float, str] | None:
    """The candidate stated closest before the row's magnitude in the body.

    "observed on 2026 December 5 at MJD 61379.470 ... r = 20.14. GOTO observed
    at MJD 61379.499 ... L = 20.30": each measurement follows its own epoch.
    None unless the magnitude is written exactly once.
    """
    value = row.mag if row.mag is not None else row.limiting_mag
    if value is None:
        return None
    hits = [m.start() for m in re.finditer(rf"(?<![\d.]){re.escape(f'{value:g}')}0*(?!\d)", body)]
    if len(hits) != 1:
        return None
    before = [(pos, pair) for pos, pair in candidates if pos < hits[0]]
    return max(before)[1] if before else None


def _recover_time_of_day(
    row: PhotometryExt,
    body: str,
    regex_source: CircularExtraction,
    is_trigger: Callable[[float], bool],
    preferred: tuple[float, str] | None = None,
) -> None:
    """Time a date-only row from a precise epoch stated for its day, else say it is date-only.

    The circular often states the time apart from the date the row was given
    ("on 2026 Nov 27 from 16:55:58 to 17:57 UT"), or in a regex row, or as an
    MJD. One such epoch on the row's UT date is the row's; several are paired
    by which one the row's magnitude follows, falling back to `preferred` (the
    circular's own stated epoch) when that does not settle it. With none, the
    row is put at midday of its date with half a day's uncertainty, which is
    the most the circular supports.
    """
    if row.obs_mjd is None:
        return
    day = math.floor(row.obs_mjd)
    positioned: list[tuple[int, tuple[float, str]]] = list(stated_epochs(body))
    for i, other in enumerate(regex_source.photometry):
        span = regex_source.provenance.get(f"photometry[{i}]")
        if other.obs_mjd is not None and other.obs_time is not None:
            positioned.append(
                (span.start if span is not None else -1, (other.obs_mjd, other.obs_time))
            )
    on_day = [
        (pos, pair)
        for pos, pair in positioned
        if not is_date_only(pair[1]) and math.floor(pair[0]) == day and not is_trigger(pair[0])
    ]
    distinct = {round(pair[0], _EPOCH_DECIMALS): pair for _, pair in on_day}
    if len(distinct) == 1:
        apply_epoch(row, next(iter(distinct.values())))
        return
    if distinct:
        nearest = _nearest_epoch_before(row, body, [c for c in on_day if c[0] >= 0])
        if nearest is None and preferred is not None and _is_precise_on(preferred, day):
            nearest = preferred
        if nearest is not None:
            apply_epoch(row, nearest)
            return
    apply_epoch(row, date_only_pair(row.obs_mjd))


def _is_precise_on(pair: tuple[float, str], day: int) -> bool:
    return not is_date_only(pair[1]) and math.floor(pair[0]) == day


def _prefer_stated_epoch(
    fields: dict[str, object],
    body: str,
    regex_source: CircularExtraction,
    trigger_time: datetime | None = None,
) -> str | None:
    """Settle the model's epochs against the ones the circular states, in place.

    A grammar constrains the model's syntax, not its arithmetic: it will emit a
    well-formed MJD that appears nowhere in the text. An epoch parsed from a
    character span is the more trustworthy of the two. But a circular with a
    multi-epoch table states several, and overwriting every row with the one
    stated in the prose flattens its light curve onto a single instant. So:

    1. A row regex also read, from a table that timed its rows apart, takes
       that row's epoch.
    2. Rows the model gave two or more distinct epochs keep them. Only rows
       sharing one epoch (or none) take the circular's stated epoch, and never
       the trigger time.
    3. A row the model stamped at the trigger time takes the exposure time the
       circular states instead, when it states one. When it states none the
       row keeps T0 rather than lose its epoch, and so does any row of a
       circular describing observations that straddle the trigger.
    4. A row known only to the day takes a precise time stated for that day,
       or is flagged as date-only.

    Rows that came from regex (rescued X-ray/radio rows) already carry the
    epoch regex read for them and are left alone. Returns a note when rows were
    left at the trigger time for want of anything better.
    """
    rows = fields.get("photometry")
    if not isinstance(rows, list) or not rows:
        return None
    triggers = stated_trigger_epochs(body)
    if trigger_time is not None and (t0 := epoch_from_offset(trigger_time, 0.0, "s")) is not None:
        triggers.append(t0[0])

    def is_trigger(mjd: float) -> bool:
        return any(abs(mjd - t) <= _TRIGGER_TOL_DAYS for t in triggers)

    from_regex = {id(r) for r in regex_source.photometry}
    own = [r for r in rows if isinstance(r, PhotometryExt) and id(r) not in from_regex]
    distinct = {round(r.obs_mjd, _EPOCH_DECIMALS) for r in own if r.obs_mjd is not None}

    taken = _take_regex_row_epochs(own, regex_source)
    rest = [r for r in own if id(r) not in taken]
    # Gamma-ray and X-ray rows can be the trigger's own measurement.
    at_trigger = [
        r
        for r in rest
        if r.obs_mjd is not None and r.energy_band_kev is None and is_trigger(r.obs_mjd)
    ]

    # An acquisition-image time is stated *for the photometry*, so it outranks
    # the epoch of whatever the circular went on to observe.
    candidates = (
        parse_acquisition_epoch(body),
        _regex_epoch(regex_source),
        parse_observation_epoch(body),
    )
    exposure = next(
        (c for c in candidates if c is not None and (is_date_only(c[1]) or not is_trigger(c[0]))),
        None,
    )
    note = None
    covers_trigger = _covers_trigger(body)
    if at_trigger and exposure is not None and not covers_trigger:
        for row in at_trigger:
            apply_epoch(row, exposure)
    elif at_trigger:
        reason = (
            "describes observations covering it"
            if covers_trigger
            else "states no other exposure time"
        )
        note = (
            f"{len(at_trigger)} photometry row(s) kept at the trigger time: the circular {reason}"
        )
        # Rows kept at T0 on purpose are settled: the stated epoch below would
        # otherwise move them anyway (GCN 46508 plus a later GWAC image), and
        # the note would claim a T0 the result no longer has.
        kept = {id(r) for r in at_trigger}
        rest = [r for r in rest if id(r) not in kept]

    stated = exposure if len(distinct) < 2 else None
    if stated is not None:
        for row in rest:
            # A date-only row on the stated day is left to the pass below,
            # which can tell apart several epochs the circular gives that day.
            if (
                _is_date_only_row(row, body)
                and row.obs_mjd is not None
                and _is_precise_on(stated, math.floor(row.obs_mjd))
            ):
                continue
            _settle_on(row, stated, body)

    for row in rest:
        if _is_date_only_row(row, body):
            _recover_time_of_day(row, body, regex_source, is_trigger, stated)
    return note


# A small model asked for a telescope name sometimes degenerates into a run-on
# concatenation of every name in the circular. Real names are short and say a
# thing once.
_MAX_TELESCOPE_CHARS = 64


def _is_plausible_telescope(name: str) -> bool:
    if len(name) > _MAX_TELESCOPE_CHARS:
        return False
    words = name.lower().split()
    return len(set(words)) == len(words)


def _carry_telescope(
    fields: dict[str, object], regex_source: CircularExtraction, body: str
) -> None:
    """Name the telescope on LLM rows that omit it, in place.

    The LLM owns photometry, so a telescope regex found in the prose is otherwise
    discarded along with the rows regex built.
    """
    rows = fields.get("photometry")
    if not isinstance(rows, list) or not rows:
        return
    for row in rows:
        if row.telescope and not _is_plausible_telescope(row.telescope):
            row.telescope = None
            row.telescope_canonical = None

    named = next((r for r in regex_source.photometry if r.telescope), None)
    if named is not None:
        telescope, canonical = named.telescope, named.telescope_canonical
    else:
        # Regex found no rows of its own to hang a telescope on, so read the
        # prose directly rather than leaving the LLM's rows anonymous.
        found = parse_telescope_with_span(body)
        if found is None:
            return
        telescope = found[0]
        canonical = canonicalize_telescope(telescope)

    for row in rows:
        if row.telescope:
            continue
        row.telescope = telescope
        row.telescope_canonical = canonical


def _carry_xrf_subtype(fields: dict[str, object], regex_source: CircularExtraction) -> None:
    """Keep what regex read from the prose about the class, in place.

    The LLM owns classification, so a subtype it does not emit is otherwise
    dropped; a stellar flare, which regex states outright, replaces it.
    """
    regex_cls = regex_source.classification
    if regex_cls is None:
        return
    if not regex_cls.subtype and regex_cls.classification != "UV Ceti":
        return
    chosen = fields.get("classification")
    if regex_cls.classification == "UV Ceti":
        # A circular saying the trigger was a flaring star is settling what it
        # was; the model's guess from the same text does not override that.
        fields["classification"] = regex_cls
    elif isinstance(chosen, Classification):
        if not chosen.subtype:
            chosen.subtype = regex_cls.subtype
    elif chosen is None:
        fields["classification"] = regex_cls


def _is_structured(row: PhotometryExt) -> bool:
    return row.energy_band_kev is not None or row.frequency_ghz is not None


def _rescue_structured_photometry(
    fields: dict[str, object], regex_source: CircularExtraction
) -> None:
    """Restore regex X-ray/radio rows the LLM returned as prose, in place."""
    rows = fields.get("photometry")
    if not isinstance(rows, list) or not rows:
        return
    if any(_is_structured(r) for r in rows):
        return
    structured = [r for r in regex_source.photometry if _is_structured(r)]
    if not structured:
        return
    kept = [
        r
        for r in rows
        if not (r.bandpass is None and r.filter and _BAND_AS_FILTER_RE.search(r.filter))
    ]
    fields["photometry"] = kept + structured


def _fill_bandpasses(fields: dict[str, object]) -> None:
    """Name the bandpass for any row that states a filter, in place.

    The LLM owns photometry and writes the filter it read, not a canonical
    bandpass: rows arrive as `filter="J"` with `bandpass=None`. The regex
    row-builders crosswalk every filter they recognise, so the mapping exists
    and is simply never reached for an LLM row. A magnitude with no bandpass
    cannot be plotted or fitted, which makes the row not worth having.
    """
    rows = fields.get("photometry")
    if not isinstance(rows, list):
        return
    for row in rows:
        if getattr(row, "bandpass", None) is not None:
            continue
        band = infer_bandpass_for(getattr(row, "filter", None), getattr(row, "telescope", None))
        if band is not None:
            row.bandpass = band


def _present(value: object) -> bool:
    """A field counts as populated when it is neither None nor an empty list."""
    return value is not None and value != []


def _provenance_for(source: CircularExtraction, field: str) -> dict[str, Span]:
    """Provenance entries from ``source`` that belong to ``field``.

    Keys are dotted/indexed paths (``localization.ra``, ``photometry[0]``); the
    base segment before the first ``.`` or ``[`` names the top-level field. The
    ``datetime_`` field is stored under the ``datetime`` provenance base.
    """
    accepted = {field, field.rstrip("_")}
    out: dict[str, Span] = {}
    for key, span in source.provenance.items():
        base = key.split(".", 1)[0].split("[", 1)[0]
        if base in accepted:
            out[key] = span
    return out


class HybridExtractor(Extractor):
    """Merge a regex extractor and an LLM extractor by the per-field routing table.

    `routing_overrides` replaces individual entries of the default table — e.g. a
    consumer whose regex side carries a trained SN-type classifier passes
    ``{"classification": ("llm", "regex")}`` so that classifier output survives
    when the LLM abstains (the default drops regex classification as noise).
    """

    def __init__(
        self,
        regex: Extractor,
        llm: Extractor,
        routing_overrides: dict[str, tuple[str, str | None]] | None = None,
    ) -> None:
        self._regex = regex
        self._llm = llm
        self._routing = {**_ROUTING, **(routing_overrides or {})}

    @property
    def extractor_id(self) -> str:
        return f"hybrid:{self._regex.extractor_id}+{self._llm.extractor_id}"

    def extract(self, circular: Circular) -> CircularExtraction:
        sources = {"regex": self._regex.extract(circular), "llm": self._llm.extract(circular)}
        fields: dict[str, object] = {"circular_id": circular.circular_id}
        provenance: dict[str, Span] = {}

        for field, (primary, secondary) in self._routing.items():
            value = getattr(sources[primary], field)
            chosen = primary if _present(value) else None
            if chosen is None and secondary is not None:
                alt = getattr(sources[secondary], field)
                if _present(alt):
                    value, chosen = alt, secondary
            fields[field] = value
            if chosen is not None:
                provenance.update(_provenance_for(sources[chosen], field))

        _rescue_structured_photometry(fields, sources["regex"])
        _fill_bandpasses(fields)
        _carry_telescope(fields, sources["regex"], circular.body)
        epoch_note = _prefer_stated_epoch(
            fields, circular.body, sources["regex"], circular.trigger_time
        )
        _carry_xrf_subtype(fields, sources["regex"])
        redshift_note = _settle_redshift(fields, circular.body, sources["regex"])

        # Retraction is read from the subject line, so it is the same either way
        # and never routed; without this the merged result always reads False.
        fields["retraction"] = sources["regex"].retraction

        fields["provenance"] = provenance
        fields["extraction_meta"] = ExtractionMeta(
            extractor=self.extractor_id,
            model_id=getattr(self._llm, "model_id", None),
            prompt_version=getattr(self._llm, "prompt_version", None),
            notes=[note for note in (epoch_note, redshift_note) if note],
        )
        merged = CircularExtraction(**fields)  # type: ignore[arg-type]
        return apply_text_guards(merged, circular.body, circular.subject)
