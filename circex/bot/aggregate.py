"""Aggregate an event's circulars into SkyPortal sources.

The single-circular path (`circex post`) posts one bulletin at a time. A real
transient is described across many circulars — a discovery circular carries the
position, follow-ups carry the light curve. `aggregate_event` fuses them:

  - one identity for the event, whichever of its names ("EP261216a",
    "GRB 261216B") a circular uses, and none of the events a circular merely
    cites (a gathered circular about another event is left out),
  - a source of its own for each counterpart candidate the circulars follow,
    carrying the candidate's photometry, position and redshift rather than
    lending them to the trigger,
  - position preferring the refined optical-counterpart circular over a coarse
    gamma-ray trigger box (which can be degrees off),
  - photometry unioned across every circular (each point keeps its own source
    circular id in altdata), deduped so a re-run or an overlapping report doesn't
    double-post,
  - a single redshift if any circular states a valid one.

`gather_by_xref` discovers an event's circulars from a seed by walking the GCN
cross-reference graph the extractor already recovers — no event-search API needed.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from typing import Any, Literal

import structlog

from circex.bot.designations import (
    alias_priority,
    canonical_designation,
    designation_year,
    designations_of_names,
    family,
    find_designation_spans,
    find_designations,
    is_designation,
    is_gw_superevent,
    is_neutrino,
    is_tns,
    kind,
    lacks_letter,
    slip,
    trigger_date,
)
from circex.bot.skyportal_map import (
    MAX_SOURCE_POSITION_ERROR_DEG,
    OPTICAL_GRADE_ERROR_DEG,
    PhotometryPoint,
    SkyPortalActions,
    SourceUpsert,
    coordinate_quantum_deg,
    position_error_deg,
    record_actions,
    rekey_actions,
    remap_ids,
)
from circex.extract.guards import apply_text_guards
from circex.extract.protocol import Circular, Extractor
from circex.extract.regex.coords import parse_later_coords_with_spans
from circex.extract.regex.mag_table import parse_table_positions_with_spans
from circex.extract.regex.redshift import (
    field_galaxy_redshifts,
    galaxy_tied,
    ruled_out_redshifts,
    same_redshift,
    subject_redshift,
)
from circex.extract.regex.regex_events import extract_gcn_xrefs, extract_gcn_xrefs_with_positions
from circex.extract.regex.retraction import RetractionScope, retraction_scope
from circex.schema import CircularExtraction, PhotometryExt, Span

log = structlog.get_logger(__name__)

# Prefer a refined optical-counterpart position over a coarse gamma-ray trigger box.
# Both kinds of circular carry coordinates, but the trigger box can be degrees off
# (e.g. a Fermi-GBM localization vs the arcsec MASTER OT position).
_REFINED_POSITION_CUES = re.compile(
    r"optical\s+(?:counterpart|afterglow|transient)|\bOT\b|counterpart|afterglow"
    r"|arcsec|UVOT|XRT\s+position|enhanced\s+XRT|refined\s+(?:position|localization)"
    r"|MASTER\s+OT|discover",
    re.IGNORECASE,
)
_COARSE_POSITION_CUES = re.compile(
    r"\bGBM\b|\bGRM\b|ECLAIRs|real-?time\s+localization|initial\s+localization"
    r"|error\s+(?:radius|circle)\s+of\s+\d|gamma-?ray\s+(?:burst\s+)?(?:localization|detection)",
    re.IGNORECASE,
)

_PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n")


def gather_by_xref(
    seed_id: int,
    fetch: Callable[[int], dict[str, Any] | None],
    max_hops: int = 1,
) -> list[dict[str, Any]]:
    """Collect an event's circular records by BFS over the GCN cross-reference graph.

    `fetch(circular_id)` returns a record ({circularId, subject, body, eventId})
    or None (404). `max_hops` bounds the walk: 1 = the seed plus everything it
    cites (usually the whole flurry). Records are returned in discovery order.
    A citation is not always the same event; `aggregate_event` sorts that out.
    """
    seen: dict[int, dict[str, Any]] = {}
    frontier = [seed_id]
    hops = 0
    while frontier and hops <= max_hops:
        next_frontier: list[int] = []
        for cid in frontier:
            if cid in seen:
                continue
            record = fetch(cid)
            if record is None:
                continue
            seen[cid] = record
            for xid, _, _ in extract_gcn_xrefs_with_positions(str(record.get("body") or "")):
                if xid not in seen:
                    next_frontier.append(xid)
        frontier = next_frontier
        hops += 1
    return list(seen.values())


def _position_score(record: dict[str, Any]) -> int:
    """+1 if the circular's text reads like a refined/optical position, -1 if coarse."""
    text = f"{record.get('subject', '') or ''}\n{record.get('body', '') or ''}"
    score = 0
    if _REFINED_POSITION_CUES.search(text):
        score += 1
    if _COARSE_POSITION_CUES.search(text):
        score -= 1
    return score


def _record_to_circular(record: dict[str, Any], trigger_time: datetime | None) -> Circular:
    # The submission time is what a date written without its year ("At 01:46
    # UTC, March 30th", GCN 39992) is read against.
    created_on = record.get("createdOn")
    return Circular(
        circular_id=int(record.get("circularId") or 0),
        subject=str(record.get("subject") or ""),
        body=str(record.get("body") or ""),
        event_id=record.get("eventId") or None,
        created_on=created_on if isinstance(created_on, int) else None,
        trigger_time=trigger_time,
    )


def _dedup_key(point: Any) -> tuple[Any, ...]:
    return (point.obj_id, point.filter, point.magsys, round(point.mjd, 5), point.mag)


# A line measured in the transient's own spectrum beats an association with a
# host galaxy, and a spectrum beats a colour.
_MEASURE_RANK = {"spectroscopic": 2, "photometric": 1}
_TYPE_RANK = {"emission": 2, "absorption": 2, "host": 1}

# (measure, type, circular id): how much weight a stated redshift carries.
_Rank = tuple[int, int, int]


def _redshift_rank(redshift: Any, *, announced: bool = False, circular_id: int = 0) -> _Rank:
    """How much weight a stated redshift carries; higher wins.

    A redshift its circular announces in the subject line is that circular's
    result, so no type cue read for another counts for more: a correction
    ("spectroscopic redshift at z = 1.88 (correction to GCN 40084)", GCN 41787,
    no line named beside the value) has to beat the absorption system GCN
    40084 announced at z = 2.627. A measure still counts for more: a
    photometric redshift in a subject ("COLIBRÍ photometric redshift z = 3.5",
    GCN 42855) does not beat a spectrum (GCN 42871). Of equals the newest
    wins, as a later circular refines an earlier one.
    """
    if redshift is None:
        return (0, 0, circular_id)
    return (
        _MEASURE_RANK.get(redshift.redshift_measure or "", 0),
        2 if announced else _TYPE_RANK.get(redshift.redshift_type or "", 0),
        circular_id,
    )


def _best_redshift(
    options: list[tuple[_Rank, tuple[float, float | None]]], seed: int
) -> tuple[float, float | None]:
    """The best-ranked redshift, as the circular being processed (`seed`) or,
    failing that, the first circular to give it in as good a way writes it.

    Recency decides between different redshifts; between readings of the same
    one it would only trade GCN 39071's z = 2.151 for the "z = 2.15" a later
    confirmation rounds it to.
    """
    rank, best = max(options, key=lambda option: option[0])
    if rank[2] == seed:
        return best
    return next(z for r, z in options if r[:2] == rank[:2] and same_redshift(z[0], best[0]))


# ---- identity --------------------------------------------------------------


@dataclass(frozen=True)
class _Described:
    """One gathered circular and the designations it is about."""

    index: int
    record: dict[str, Any]
    extraction: CircularExtraction
    # Trigger designations the circular states for itself.
    events: frozenset[str]
    # Counterpart designations it states for itself (eventId/subject), or, when
    # those name none, the ones its extraction names (a candidate table).
    opticals: tuple[str, ...]
    # Whether `opticals` were stated rather than taken from the extraction.
    opticals_stated: bool = True
    # Whether `events` were stated rather than taken from the extraction.
    events_stated: bool = True
    # Einstein Probe WXT trigger numbers its subject or body quotes.
    triggers: frozenset[str] = frozenset()

    @property
    def circular_id(self) -> int:
        return self.extraction.circular_id

    @property
    def body(self) -> str:
        return str(self.record.get("body") or "")


_BURST_ID = re.compile(r"(?<![A-Za-z0-9])sb\d{8}(?![A-Za-z0-9])")
# An SVOM burst id attached to the GRB name it belongs to, as SVOM and its
# follow-up teams write it: "GRB 261218C (SVOM burst-id sb26121801)", "GRB
# 261104A triggered by SVOM/ECLAIRs (sb26110402, ...", "GRB 251222A (SVOM trigger
# reference:sb25122206)", "GRB 261104A, detected by SVOM/ECLAIRs (Bernardini et
# al., GCN 46150; SVOM burst-id sb26110402)". Group 1 is the GRB name, group 2
# the id. A bare "trigger sb..." elsewhere in the body is not enough: "unlike
# the earlier SVOM trigger sb26121801 (GCN 46491)" cites another trigger.
_GRB_BURST_ID = re.compile(
    r"(?<![A-Za-z0-9])(GRB\s?\d{6}[A-Za-z]?)(?![A-Za-z0-9])"
    r"(?i:\s*,?\s*(?:(?:triggered|detected)\s+by\s+SVOM(?:/\s?ECLAIRs)?\s*)?"
    r"\(\s*(?:[^();]{0,80};\s*)?"
    r"(?:(?:detected\s+by\s+)?SVOM(?:/\s?ECLAIRs)?\s+"
    r"(?:burst[-\s]?id|trigger(?:\s+reference)?)\s*[:=]?\s*)?)"
    r"(sb\d{8})(?![A-Za-z0-9])"
)
# The two ways SVOM teams state their own trigger's id without its GRB name:
# "After the trigger by SVOM/ECLAIRs (sb26111302) at ..." and "The SVOM burst
# id is sb26111302."
_OWN_TRIGGER_BURST_ID = re.compile(
    r"(?i:\bafter\s+the\s+trigger\s+by\s+SVOM(?:/\s?ECLAIRs)?\s*\(\s*"
    r"|\bthe\s+SVOM\s+burst[-\s]?id\s+is\s+)"
    r"(sb\d{8})(?![A-Za-z0-9])"
)


# An Einstein Probe WXT trigger number, quoted beside the EP name or instead of
# it: "EP-WXT trigger 01709259209" (GCN 44140's subject), "(Trigger ID:
# 01709259209)", "EP/WXT 01709247295" (GCN 42387), "EP251102a (WXT
# 11900459650)", "(ID=11900459650)" (GCN 42544). Swift's eleven-digit ObsIDs
# ("observation ID: 00016698001", "Obs. ID") are not trigger numbers.
_EP_TRIGGER = re.compile(
    r"(?:\bEP|WXT|#|(?i:\btriggers?|\balert|(?<!observation\s)(?<!obs\.\s)(?<!obs\.)\bID))"
    r"(?:[^\w\n]{0,4}(?i:triggers?|ID|number|alert))*"
    r"[^\w\n]{0,4}(?<![\d.])(\d{11})(?!\.?\d)"
)


def _own_burst_id(body: str, grb: str) -> str | None:
    """The SVOM burst id a body gives for the circular's own GRB, if it gives one.

    Only a body naming a single burst id and no GRB but `grb` qualifies: with a
    second id or another burst in the text, an id may be the other trigger's,
    cited ("4.5 h after the false trigger of GRB 261218C (sb26121801)"). Nor
    does an id dated another day than the GRB: a burst id is sb + the
    trigger's YYMMDD + a count, so GCN 44190's "GRB 260402A triggered by
    SVOM/ECLAIRs (sb26032123, ...)" miswrites GRB 260321A's id, and taking it
    wrote the circular to that burst's source.
    """
    if len(set(_BURST_ID.findall(body))) != 1:
        return None
    if any(d != grb for d in find_designations(body) if family(d) == "GRB"):
        return None
    own: str | None = None
    for match in _GRB_BURST_ID.finditer(body):
        if canonical_designation(match.group(1)) == grb:
            own = canonical_designation(match.group(2))
            break
    else:
        trigger = _OWN_TRIGGER_BURST_ID.search(body)
        own = canonical_designation(trigger.group(1)) if trigger else None
    if own is None or own[2:8] != grb[3:9]:
        return None
    return own


def _stated_designations(record: dict[str, Any]) -> list[str]:
    """What a circular says it is about: its GCN eventId and its subject line.

    The body is left out on purpose. It cites other events ("fainter than
    GRB 221009A (GCN 32632)"), and a citation is not an identity. The one
    exception is the SVOM burst id a GRB circular gives for its own trigger:
    "GRB 261218C (SVOM burst-id sb26121801)" is how the trigger is tied to the
    sb name its retraction ("SVOM trigger sb26121801 is not a GRB") uses.
    """
    event_id = str(record.get("eventId") or "").strip()
    out = designations_of_names([event_id]) if event_id else []
    for designation in find_designations(str(record.get("subject") or "")):
        if designation not in out:
            out.append(designation)
    grbs = [d for d in out if family(d) == "GRB"]
    if len(grbs) == 1 and not any(family(d) == "sb" for d in out):
        own = _own_burst_id(str(record.get("body") or ""), grbs[0])
        if own is not None:
            out.append(own)
    return out


def _extraction_designations(extraction: CircularExtraction) -> list[str]:
    name = extraction.event.event_name if extraction.event is not None else None
    if not name:
        return []
    return designations_of_names(name if isinstance(name, list) else [name])


def _describe(index: int, record: dict[str, Any], extraction: CircularExtraction) -> _Described:
    stated = _stated_designations(record)
    extracted = _extraction_designations(extraction)
    events = [d for d in stated if kind(d) == "event"]
    opticals = [d for d in stated if kind(d) == "optical"]
    events_stated = bool(events)
    if not stated:
        # Nothing stated: fall back to the extractor's event names. Only the
        # first trigger among them counts, because an extractor reading the body
        # lists every event it mentions, citations included, in order of
        # appearance, and the circular's own event comes first.
        events = [d for d in extracted if kind(d) == "event"][:1]
    opticals_stated = bool(opticals)
    if not opticals:
        opticals = [d for d in extracted if kind(d) == "optical"]
    text = f"{record.get('subject') or ''}\n{record.get('body') or ''}"
    return _Described(
        index,
        record,
        extraction,
        frozenset(events),
        tuple(opticals),
        opticals_stated,
        events_stated,
        frozenset(_EP_TRIGGER.findall(text)),
    )


def _issued(record: Mapping[str, Any]) -> date | None:
    """The day a circular was issued, from its createdOn (ms since the epoch)."""
    value = record.get("createdOn")
    if not isinstance(value, int | float) or isinstance(value, bool):
        return None
    return datetime.fromtimestamp(value / 1000, tz=UTC).date()


def _slips(item: _Described, written: str, meant: str) -> bool:
    """Whether `item` writes `written` by mistake for `meant`, a name its gather backs.

    A name missing its letter can only be a slip. One digit off, or the other
    mission's prefix, is one only when the body names `meant` and never
    `written`; for a digit, `written` must also date the trigger after the
    circular was issued, or further from that day than `meant` does. GCN 41112
    (issued 2025-07-17) is "GRB 270713A" only in its subject and eventId and
    observes "the field of GRB 250713A", while a first circular on a burst
    citing the one of the day before is about its own burst.
    """
    how = slip(written, meant)
    if how is None:
        return False
    if how == "letter":
        return True
    in_body = find_designations(item.body)
    if meant not in in_body or written in in_body:
        return False
    if how == "prefix":
        return True
    issued, meant_on, written_on = _issued(item.record), trigger_date(meant), trigger_date(written)
    if meant_on is None:
        return False
    if written_on is None:
        return True
    if issued is None or meant_on > issued + timedelta(days=1):
        return False
    return written_on > issued + timedelta(days=1) or abs(written_on - issued) > abs(
        meant_on - issued
    )


# A guess at the EP name a trigger number has: "EP01709266106 (EP260526a?)"
# (GCN 44706, whose eventId GCN set to EP260526a), "EP#01709250693 (likely
# EP251230a)". GCN 44709 then found trigger 01709266106 no real source, while
# EP260526a was another detection (GCN 44712, notice ID 06800001478).
_HEDGE_BEFORE = re.compile(r"\b(?:likely|possibl[ey]|probabl[ey]|perhaps|maybe)\W*$", re.I)


def _hedged(text: str, designation: str) -> bool:
    """Whether `text` names `designation` only as a guess, anywhere it names it."""
    for start, end, name in find_designation_spans(text):
        if name == designation and (
            "?" in text[end : end + 2] or _HEDGE_BEFORE.search(text[max(0, start - 20) : start])
        ):
            return True
    return False


def _reconcile(described: list[_Described]) -> list[_Described]:
    """The gathered circulars, each naming its event as the others do.

    Taken as written, a slip in a circular's event name makes it a separate
    event: every circular about the real one is left out of its gather, and it
    of theirs. GCN 41112 is "GRB 270713A" for GRB 250713A, 44732's eventId
    EP260626a contradicts its subject's EP260526a, 39969's eventId is "GRB
    202503". A circular naming its event only by EP-WXT trigger number (GCN
    42387, "EP/WXT 01709247295") names nothing a gather can match, and GCN 44140
    observed "EP260329a ... (Trigger ID: 01709259209)", the number GCN 44142
    gives EP260329b. A trigger number outranks a name read from the body; a
    name another gathered circular also states is otherwise never changed.
    """
    count = Counter(d for item in described for d in item.events)
    # Trigger number -> the EP name the circulars that state one pair it with.
    paired: dict[str, set[str]] = {}
    for item in described:
        eps = [d for d in item.events if family(d) == "EP"]
        text = f"{item.record.get('subject') or ''}\n{item.body}"
        if (
            item.events_stated
            and len(eps) == 1
            and len(item.triggers) == 1
            and not _hedged(text, eps[0])
        ):
            paired.setdefault(next(iter(item.triggers)), set()).add(eps[0])
    by_trigger = {t: next(iter(eps)) for t, eps in paired.items() if len(eps) == 1}

    out: list[_Described] = []
    for item in described:
        numbered = {by_trigger[t] for t in item.triggers if t in by_trigger}
        events = set(item.events)
        if not item.events_stated and len(numbered) == 1:
            # The number outranks a name read from the body.
            events = numbered
        else:
            event_id = str(item.record.get("eventId") or "").strip()
            from_event_id = set(designations_of_names([event_id])) if event_id else set()
            in_subject = find_designations(str(item.record.get("subject") or ""))
            for written in item.events:
                if count[written] > 1:
                    continue
                rival = [d for d in in_subject if family(d) == family(written)]
                if written in from_event_id and len(rival) == 1 and count[rival[0]] > 1:
                    # The eventId against a subject the gather backs (GCN 44732).
                    events.discard(written)
                    continue
                meant = [d for d in count if d not in item.events and _slips(item, written, d)]
                # A name missing its letter beside one the circular states with
                # it is none in particular: "GRB250702 B,D,E / EP250702a" (GCN
                # 41044, eventId GRB 250702B) beside a gathered GRB250702D.
                own = [d for d in item.events if slip(written, d) == "letter"]
                if len(meant) == 1 and not own:
                    events = (events - {written}) | set(meant)
        if events != item.events:
            log.info(
                "aggregate_event_name_corrected",
                circular_id=item.circular_id,
                written=sorted(item.events - events),
                read=sorted(events - item.events),
            )
            item = replace(item, events=frozenset(events))
        out.append(item)
    return out


def _same_day_svom_ids(
    item: _Described, aliases: set[str], described: Iterable[_Described]
) -> set[str]:
    """Another SVOM burst id an item gives one of the event's GRBs, or nothing.

    SVOM numbers its ECLAIRs and GRM triggers and its broker alerts separately,
    so one burst can have two ids of the same day: GCN 42534 has "GRB 251103A
    (SVOM burst-id sb25110301)" and GCN 42552 "GRB 251103A (SVOM trigger
    reference: sb25110302)". An id the gather also gives another GRB, or states
    without this one, may belong to another trigger of that day (GRB 261218C's
    sb26121801 beside GRB 261218D's sb26121802) and is left alone.
    """
    grbs = [a for a in item.events & aliases if family(a) == "GRB"]
    new = set(item.events - aliases)
    if len(grbs) != 1 or not new or _repeated_families(item.events - aliases):
        return set()
    grb = grbs[0]
    if any(family(n) != "sb" or n[2:8] != grb[3:9] for n in new):
        return set()
    for other in described:
        if other is not item and other.events & new and grb not in other.events:
            return set()
    return new


def _repeated_families(designations: Iterable[str]) -> set[str]:
    """Families a designation list names more than one designation of.

    One trigger has one name per family. "IPN triangulation of GRB 261219E and
    GRB 261219F" names two bursts, not two names of one. Unrecognised names say
    nothing about their family and are left out.
    """
    seen: set[str] = set()
    repeated: set[str] = set()
    for designation in designations:
        name = family(designation)
        if name == "other":
            continue
        (repeated if name in seen else seen).add(name)
    return repeated


def _first_per_family(designations: Iterable[str]) -> list[str]:
    """The first designation of each family, in the order given."""
    kept: list[str] = []
    for designation in designations:
        name = family(designation)
        if name == "other" or name not in {family(k) for k in kept}:
            kept.append(designation)
    return kept


def _optical_aliases(described: Iterable[_Described]) -> dict[str, str]:
    """Survey name -> TNS name, wherever the circulars pair the two.

    A candidate row names one object under several designations, and so does a
    circular's eventId or subject holding one TNS name beside survey names
    ("ZTF26accqpcr/SN 2026ahvn"). Mapping them to the TNS name makes them count
    once. An extractor's list of every name in a body pairs nothing: a table of
    two candidates, one of them on TNS, is two objects. Nor are two names
    paired whose rows put them at different positions.
    """
    described = list(described)
    row_positions: dict[str, list[tuple[float, float]]] = {}
    for item in described:
        for row in item.extraction.photometry:
            if row.ra is None or row.dec is None:
                continue
            names = [n for n in [row.object_name, *row.object_aliases] if n]
            for designation in designations_of_names(names):
                row_positions.setdefault(designation, []).append((row.ra, row.dec))

    def apart(a: str, b: str) -> bool:
        here, there = row_positions.get(a), row_positions.get(b)
        if not here or not there:
            return False
        return min(_separation_arcsec(*p, *q) for p in here for q in there) > SAME_OBJECT_ARCSEC

    aliases: dict[str, str] = {}

    def pair(names: Iterable[str]) -> None:
        names = list(names)
        tns = {n for n in names if is_tns(n)}
        if len(tns) != 1:
            return
        target = next(iter(tns))
        for name in names:
            if name != target and not apart(name, target):
                aliases.setdefault(name, target)

    for item in described:
        if item.opticals_stated:
            pair(item.opticals)
        for row in item.extraction.photometry:
            pair(designations_of_names([n for n in [row.object_name, *row.object_aliases] if n]))
    return aliases


def _paragraph_bounds(body: str, offset: int) -> tuple[int, int]:
    """Where the blank-line-delimited paragraph of `body` containing `offset` lies."""
    start = 0
    for match in _PARAGRAPH_BREAK.finditer(body):
        if match.start() >= offset:
            return start, match.start()
        start = match.end()
    return start, len(body)


def _paragraph_at(body: str, offset: int) -> str:
    """The blank-line-delimited paragraph of `body` containing `offset`."""
    start, end = _paragraph_bounds(body, offset)
    return body[start:end]


@dataclass(frozen=True)
class _Identity:
    """Who the gathered circulars are about."""

    event_id: str | None
    aliases: tuple[str, ...]  # event_id first, then in alias_priority order
    # The event is itself an optical transient (no trigger named): it has no
    # candidates, everything the circulars report is the transient's.
    orphan: bool
    optical_alias: dict[str, str]
    event_year: int | None

    def obj(self, designation: str) -> str:
        """An optical designation as the object it names (its TNS name if known)."""
        return self.optical_alias.get(designation, designation)

    def named(self, designation: str) -> str:
        """The object a row's designation names: the event when it is one of the
        event's own names ("EP261221A" in a GRB 261221A circular), else the
        counterpart it names."""
        oid = self.obj(designation) if kind(designation) == "optical" else designation
        return self.event_id if self.event_id is not None and oid in self.aliases else oid

    def contemporaneous(self, designation: str) -> bool:
        """Whether a counterpart designation dates from around the event.

        A candidate is discovered around its trigger, so a TNS name from another
        decade ("SN 1998bw", "SN 2016hgs") in a circular is a comparison, not a
        candidate.
        """
        year = designation_year(designation)
        return self.event_year is None or year is None or abs(year - self.event_year) <= 1

    def objects(self, designations: Iterable[str]) -> set[str]:
        return {self.obj(d) for d in designations if self.contemporaneous(d)}

    def one_object(self, designations: Iterable[str]) -> str | None:
        """The single counterpart a designation list names, or None.

        A TNS name with survey names beside it is one object (the survey names
        are its aliases); two TNS names are two objects.
        """
        objects = self.objects(designations)
        tns = {o for o in objects if is_tns(o)}
        if len(tns) == 1:
            return next(iter(tns))
        if not tns and len(objects) == 1:
            return next(iter(objects))
        return None

    def tns_objects_in(self, text: str) -> set[str]:
        return {o for o in self.objects(find_designations(text)) if is_tns(o)}


def _override_id(event_name: str | list[str]) -> str | None:
    """The caller's chosen name as a source id; an optical name wins, as in to_actions."""
    names = designations_of_names(event_name if isinstance(event_name, list) else [event_name])
    optical = [n for n in names if is_tns(n)]
    chosen = optical or names
    return chosen[0] if chosen else None


def _identify(
    described: list[_Described], event_name: str | list[str] | None
) -> tuple[_Identity, set[int], list[tuple[int, list[str]]]]:
    """Name the event and decide which gathered circulars are about it.

    The seed (the first circular that names anything; the one the walk started
    from) fixes the event. Its trigger designations grow through every gathered
    circular that names one of them alongside another ("EP261216a/GRB 261216B"),
    so the event has all its names whichever one a circular uses. A circular
    naming only other triggers is about another event: it was cited, perhaps for
    comparison, and is left out.

    Returns the identity, the indices kept, and (circular id, designations) for
    each circular left out.
    """
    optical_alias = _optical_aliases(described)
    seed = next((d for d in described if d.events or d.opticals), described[0])

    aliases: set[str] = set()
    orphan = False
    if seed.events:
        # A seed naming two triggers of one family is about several events;
        # its own is the one its eventId names, which comes first.
        stated = [d for d in _stated_designations(seed.record) if d in seed.events]
        aliases = set(_first_per_family(stated or sorted(seed.events, key=alias_priority)))
        # A gravitational-wave candidate is never another name of a trigger
        # found inside its sky map: "EP-WXT trigger 01709131361 / LIGO/Virgo/
        # KAGRA S250206dm" (GCN 39214) is the flaring star EP250207a, and "S250206dm:
        # FRB 20250206A ..." (GCN 39247) the burst CHIME placed. The other trigger
        # is the one a position can belong to, and neither identity grows into
        # the other.
        if any(not is_gw_superevent(a) for a in aliases):
            aliases = {a for a in aliases if not is_gw_superevent(a)}
        gw_identity = all(is_gw_superevent(a) for a in aliases)
        grown = True
        while grown:
            grown = False
            for item in described:
                new = {n for n in item.events - aliases if is_gw_superevent(n) == gw_identity}
                if not (item.events & aliases) or not new:
                    continue
                # Only another name of this event grows it: never from a
                # circular naming two triggers of one family, and never a
                # second name in a family the event already has a name in but
                # another SVOM id the circular gives one of the event's GRBs.
                # Otherwise a joint note on two bursts merges them for good.
                if _repeated_families(item.events) or {family(n) for n in new} & {
                    family(a) for a in aliases if family(a) != "other"
                }:
                    new = _same_day_svom_ids(item, aliases, described)
                    if not new:
                        continue
                aliases |= new
                grown = True
    elif seed.opticals:
        # No trigger: an optical transient in its own right.
        orphan = True
        tns = [optical_alias.get(d, d) for d in seed.opticals if is_tns(optical_alias.get(d, d))]
        target = tns[0] if tns else seed.opticals[0]
        aliases = {target} | {d for d, t in optical_alias.items() if t == target}

    ordered = sorted(aliases, key=alias_priority)
    event_id = ordered[0] if ordered else None
    if event_name is not None and (override := _override_id(event_name)) is not None:
        event_id = override
        names = event_name if isinstance(event_name, list) else [event_name]
        aliases |= set(designations_of_names(names))
        ordered = [override, *(a for a in sorted(aliases, key=alias_priority) if a != override)]

    identity = _Identity(
        event_id=event_id,
        aliases=tuple(ordered),
        orphan=orphan,
        optical_alias=optical_alias,
        event_year=designation_year(event_id) if event_id is not None else None,
    )

    kept: set[int] = set()
    dropped: list[tuple[int, list[str]]] = []
    if not aliases:
        # Nothing names the event; nothing can be told apart either.
        return identity, {d.index for d in described}, dropped

    if orphan:
        target = identity.aliases[0]
        for item in described:
            names_it = target in {identity.obj(d) for d in item.opticals}
            if item is seed or names_it or not (item.events or item.opticals):
                kept.add(item.index)
            else:
                dropped.append((item.circular_id, sorted(item.events | set(item.opticals))))
        return identity, kept, dropped

    # Triggers first; a circular naming only counterparts is kept when one of
    # them is tied to this event by a circular that names both.
    taken = {family(a) for a in aliases} - {"other"}
    linked: set[str] = set()
    pending: list[_Described] = []
    for item in described:
        if item is not seed and (
            _repeated_families(item.events) or {family(n) for n in item.events - aliases} & taken
        ):
            # About several triggers at once, or naming the event beside a
            # second trigger of a family it already has a name in (GRB 261218D
            # "/ sb26121801" where the event is sb26121802): nothing in it can
            # be told to be this event's rather than the other's.
            dropped.append((item.circular_id, sorted(item.events)))
        elif item is seed or item.events & aliases:
            kept.add(item.index)
            linked |= {identity.obj(d) for d in item.opticals}
            linked |= {
                identity.obj(d)
                for row in item.extraction.photometry
                for d in designations_of_names([row.object_name] if row.object_name else [])
            }
        elif item.events:
            dropped.append((item.circular_id, sorted(item.events)))
        elif not item.opticals:
            kept.add(item.index)
        else:
            pending.append(item)
    # So is one the event's circulars cite as reporting its afterglow, when it
    # reports one object: GCN 42387 ("EP/WXT 01709247295: GOTO optical
    # afterglow candidate", GOTO25ixt) for EP251023a's (GCN 42398).
    cited = {c for d in described if d.index in kept for c in _cited_counterparts(d, identity)}
    for item in pending:
        if {identity.obj(d) for d in item.opticals} & linked or (
            item.circular_id in cited and identity.one_object(item.opticals) is not None
        ):
            kept.add(item.index)
        else:
            dropped.append((item.circular_id, sorted(item.opticals)))
    return identity, kept, dropped


# ---- attribution -----------------------------------------------------------


@dataclass(frozen=True)
class _Attribution:
    """Which object a kept circular's measurements belong to."""

    # The single candidate the circular is about, or None for the event itself.
    about: str | None
    # It reports several candidates without being about one of them, or its
    # event is a GW candidate or a neutrino alert, which gets no source to hold
    # measurements; whatever it does not tie to one candidate by paragraph
    # belongs to none.
    multi: bool


def _sourceless_event(event_id: str | None) -> bool:
    """Whether the event is localized by a region only and so never gets a
    source of its own: a GW candidate's sky map, a neutrino's track."""
    return event_id is not None and (is_gw_superevent(event_id) or is_neutrino(event_id))


def _attribute(item: _Described, identity: _Identity) -> _Attribution:
    if identity.orphan:
        return _Attribution(about=None, multi=False)
    about = identity.one_object(item.opticals)
    if about is not None and about != identity.event_id:
        return _Attribution(about=about, multi=False)
    # "LIGO/Virgo/KAGRA S250818k: GOTO counterpart search and upper limits" gives
    # its limit on AT 2025ulz in the paragraph naming it (GCN 41468). A neutrino
    # alert is no different: GCN 40242's z = 2.41 is the FSRQ CGRaBS
    # J1605+3001's, GCN 45695's z = 2.109 the blazar 5BZQ J0403+2600's, and both
    # reached the IceCube source an earlier run had made.
    sourceless = _sourceless_event(identity.event_id)
    return _Attribution(
        about=None, multi=sourceless or len(identity.tns_objects_in(item.body)) >= 2
    )


def _joined_in_subject(kept: Iterable[_Described], identity: _Identity) -> set[str]:
    """Candidates a kept circular's subject names together with the event.

    Only the part before the colon counts: "EP261015a/SN 2026ahoa: VLT
    discovery" pairs the two as one transient, where "GRB 261201A: LCO
    observations of AT 2026alij" reports on a candidate in the burst's field.
    """
    joined: set[str] = set()
    for item in kept:
        subject = str(item.record.get("subject") or "")
        if ":" not in subject:
            continue
        head = find_designations(subject.split(":", 1)[0])
        if not {d for d in head if kind(d) == "event"} & set(identity.aliases):
            continue
        joined |= identity.objects(d for d in head if kind(d) == "optical")
    return joined


# A designation the circulars call the event's afterglow or optical counterpart
# outright: "the optical afterglow GOTO25fzq" (GCN 41431), "the optical
# counterpart (GOTO25fzq, Kumar et al., GCN 41406)" (GCN 41409), "AT2026fgk,
# the likely counterpart to GRB 260310A" (GCN 44000), "GOTO25iym is the
# afterglow of GRB 251022A" (GCN 42386). Only these words may stand between the
# article and the noun, so "the candidate optical counterpart", "a possible
# counterpart", "an optical counterpart (GOTO26ncg/AT2026alij)" (GCN 46422, of a
# candidate still disputed), "the X-ray counterpart of" and "the optical
# counterpart candidate" all leave the object a candidate.
_CP_MODIFIERS = (
    r"(?:(?:reported|likely|confirmed)\s+)*"
    r"(?:(?:optical|NIR|near-infrared)(?:\s*(?:/|and)\s*(?:NIR|near-infrared))?\s+)?"
)
_CP_NOUN = r"(?:afterglow|counterpart)(?![\w-])(?!\s*candidates?\b)"
# The words just before the names: "the optical counterpart (", "the optical
# counterpart, also reported as ", "the afterglow of GRB260610B (" (GCN 44981),
# "an sub-threshold X-ray transient with counterpart AT 2026ndp" (GCN 44690).
_CP_BEFORE_NAMES = re.compile(
    r"\b(?:the|its|with)\s+"
    + _CP_MODIFIERS
    + _CP_NOUN
    + r"(?:\s+of\s+(?P<of>[^\s(),;]+(?:\s[^\s(),;]+)?))?"
    + r"(?:\s*,\s*(?:also\s+reported\s+as\s+)?|\s*\(\s*|\s*:\s*|\s+)$",
    re.IGNORECASE,
)
# The words just after them: an apposition ("AT 2025dws, likely optical
# counterpart of GRB 250309B", GCN 39643) or a copula ("ZTF25accpzjo as the
# afterglow to GRB 251103A", GCN 42579), never a clause ("AT2026xyz, the
# afterglow is not detected").
_CP_AFTER_NAMES = re.compile(
    r"\)?(?:\s*,\s*(?:(?:the|its)\s+)?|\s+(?:is|as|was|to\s+be)\s+(?:the|its)\s+)"
    + _CP_MODIFIERS
    + _CP_NOUN
    + r"(?!\s+(?:is|was|has|had|were|are)\b)",
    re.IGNORECASE,
)
# A subject glossing the afterglow it reports with its name: "GRB 250818B:
# optical afterglow detection with Lesedi (GOTO25fzq)" (GCN 41431). A hedge
# anywhere after the colon leaves it a candidate: "GRB 260208A: GOTO detection
# of a potential optical counterpart (GOTO26aob)" (GCN 43641).
_CP_SUBJECT_NOUN = re.compile(r"\b" + _CP_NOUN, re.IGNORECASE)
_CP_HEDGE = re.compile(
    r"\b(?:candidates?|possible|potential|tentative|putative|proposed|promising|not)\b",
    re.IGNORECASE,
)
# The counterpart named only by the circulars reporting it: "We observed the
# optical afterglow (Wortley et al., GCN 42387; Li et al., GCN 42389) of the
# X-ray transient EP251023a" (GCN 42398), where GCN 42387 reports GOTO25ixt.
_CP_CITED = re.compile(
    r"(?<!not )\b(?:the|its)\s+" + _CP_MODIFIERS + _CP_NOUN + r"\s*\((?P<cites>[^()]*)\)",
    re.IGNORECASE,
)
# What joins several names of one object: "ZTF26aapviim/AT2026hir", "ZTF25aaitvjt
# | AT2025dws", "GOTO25eyp (AT 2025rhc", "AT2026fgk, a.k.a. GOTO26buh". A bare
# comma does not: "AT 2025bay, AT 2025baz" are two candidates.
_NAME_JOINER = re.compile(r"\s*(?:[/|]|\(\s*(?:a\.k\.a\.?)?|,?\s*a\.k\.a\.?)\s*")
# How far after a statement to look for the event it is about.
_CP_EVENT_REACH = 120


def _name_chains(text: str) -> list[tuple[int, int, list[str]]]:
    """Runs of designations naming one object, as (start, end, names)."""
    chains: list[tuple[int, int, list[str]]] = []
    for start, end, name in find_designation_spans(text):
        if chains and _NAME_JOINER.fullmatch(text[chains[-1][1] : start]):
            first, _, names = chains.pop()
            chains.append((first, end, [*names, name]))
        else:
            chains.append((start, end, [name]))
    return chains


def _about_event(identity: _Identity, *texts: str) -> bool:
    """Whether a counterpart statement is about this event: the first trigger
    the texts name, if any, is one of its names."""
    events = [d for t in texts for d in find_designations(t) if kind(d) == "event"]
    return not events or events[0] in identity.aliases


def _counterpart_statements(item: _Described, identity: _Identity) -> list[list[str]]:
    """The name lists a kept circular gives for the event's own counterpart."""
    found: list[list[str]] = []

    def scan(text: str) -> None:
        for start, end, names in _name_chains(text):
            if any(kind(n) == "event" and n not in identity.aliases for n in names):
                continue
            after = text[end : end + _CP_EVENT_REACH].split("\n\n", 1)[0]
            before = _CP_BEFORE_NAMES.search(text[max(0, start - 80) : start])
            if before is not None:
                if _about_event(identity, before.group("of") or "", after):
                    found.append(names)
                continue
            if (stated := _CP_AFTER_NAMES.match(text, end)) is not None:
                reach = text[stated.end() : stated.end() + _CP_EVENT_REACH].split("\n\n", 1)[0]
                if _about_event(identity, reach):
                    found.append(names)

    subject = str(item.record.get("subject") or "")
    scan(subject)
    scan(item.body)
    head, colon, tail = subject.partition(":")
    about_event = bool(set(find_designations(head)) & set(identity.aliases))
    if colon and about_event and not _CP_HEDGE.search(tail):
        for start, end, names in _name_chains(tail):
            glossed = tail[:start].rstrip().endswith("(") and tail[end:].lstrip()[:1] == ")"
            if glossed and _CP_SUBJECT_NOUN.search(tail[:start]):
                found.append(names)
    return found


def _cited_counterparts(item: _Described, identity: _Identity) -> set[int]:
    """The circulars a kept circular cites for the event's own afterglow or counterpart.

    Only a citation standing alone counts: a statement that also names the
    object is read by its names (see _counterpart_statements).
    """
    cited: set[int] = set()
    for match in _CP_CITED.finditer(item.body):
        cites = match.group("cites")
        after = item.body[match.end() : match.end() + _CP_EVENT_REACH].split("\n\n", 1)[0]
        if not find_designations(cites) and _about_event(identity, after):
            cited |= set(extract_gcn_xrefs(cites)) - {item.circular_id}
    return cited


def _named_counterparts(kept: Iterable[_Described], identity: _Identity) -> set[str]:
    """Counterparts the kept circulars call the event's afterglow or optical counterpart.

    Each statement names one object, its TNS name and survey names alike, or
    cites the circular reporting it, which then names it. When the circulars
    between them name two objects so, neither is taken: which one is the
    event's is for its own position to show.
    """
    kept = list(kept)
    by_id = {item.circular_id: item for item in kept}
    objects: set[str] = set()
    names: set[str] = set()
    for item in kept:
        cited = [list(by_id[c].opticals) for c in _cited_counterparts(item, identity) if c in by_id]
        for chain in [*_counterpart_statements(item, identity), *cited]:
            opticals = [n for n in chain if kind(n) == "optical"]
            one = identity.one_object(opticals)
            if one is None:
                continue
            objects.add(one)
            names |= identity.objects(opticals)
    return names if len(objects) == 1 else set()


# A candidate declared not the event's counterpart, in its own sentence: "We
# therefore conclude that SN 2025absf is not the optical counterpart to GRB
# 251026B" (GCN 42519), "GOTO26fqf is thus not related to GRB 260607A" (GCN
# 44876), "AT2025mgj is not associated with GRB250521C" (GCN 40608). The words
# after "to", "with" or "of" must name the event.
_NOT_THE_COUNTERPART = re.compile(
    r"[^.;\n]{0,100}?\b(?:is|was)\s+"
    r"(?:(?:thus|therefore|hence|then|also|clearly|(?:most\s+)?likely|probably)\s+){0,2}"
    r"(?:not\s+(?:the|an?|its)\s+(?:(?:optical|true|real)\s+)?(?:counterpart|afterglow)"
    r"|unrelated|not\s+(?:physically\s+|causally\s+)?(?:related|associated|connected))"
    r"\s+(?:to|with|of)\s+(?P<target>[^.;\n]{0,60})",
    re.IGNORECASE,
)
_GENERIC_EVENT = re.compile(
    r"^(?:the|this)\s+(?:[\w-]+\s+){0,2}?(?:GRB|burst|neutrino|event|trigger|merger)s?\b",
    re.IGNORECASE,
)


def _declared_unrelated(kept: Iterable[_Described], identity: _Identity) -> set[str]:
    """Candidates a kept circular declares not the event's counterpart.

    Such a candidate is never folded into the event: not for sitting on its
    position, nor for being named its counterpart elsewhere. GCN 42519's SN Ia
    GOTO25jgl/SN 2025absf otherwise lent its redshift to GRB 251026B, whose
    only fine position GCN 42470 gave for that candidate.
    """
    out: set[str] = set()
    for item in kept:
        for _, end, names in _name_chains(item.body):
            stated = _NOT_THE_COUNTERPART.match(item.body, end)
            if stated is None:
                continue
            target = stated.group("target")
            events = [d for d in find_designations(target) if kind(d) == "event"]
            if (
                events[:1]
                and events[0] in identity.aliases
                or (not events and _GENERIC_EVENT.match(target))
            ):
                one = identity.one_object(n for n in names if kind(n) == "optical")
                if one is not None:
                    out.add(one)
    return out


def _introducing_paragraph(body: str, offset: int) -> str | None:
    """The paragraph before the one holding `offset`, when a colon ends it.

    Such a paragraph introduces the values set out below it: "We detected the
    optical counterpart candidate AT 2026fpm ... at a preliminary magnitude
    of:" (GCN 44026), "we identify a new transient, GOTO26acv (AT 2026bjf),
    ... at coordinates:" (GCN 43514).
    """
    previous: tuple[int, int] | None = None
    start = 0
    for match in _PARAGRAPH_BREAK.finditer(body):
        if match.start() >= offset:
            break
        previous, start = (start, match.start()), match.end()
    if previous is None:
        return None
    text = body[previous[0] : previous[1]]
    return text if text.rstrip().endswith(":") else None


def _value_paragraphs(body: str, offset: int) -> list[str]:
    """The paragraph a value was read from, then the one introducing it, if any."""
    intro = _introducing_paragraph(body, offset)
    return [_paragraph_at(body, offset), *([intro] if intro is not None else [])]


def _paragraph_object(item: _Described, identity: _Identity, span: Span | None) -> str | None:
    """The one candidate named in the paragraph a value was read from, if exactly
    one, or, naming none, in the paragraph introducing it with a colon."""
    if span is None:
        return None
    for paragraph in _value_paragraphs(item.body, span.start):
        named = identity.tns_objects_in(paragraph)
        if named:
            return next(iter(named)) if len(named) == 1 else None
    return None


def _opticals_in(text: str) -> list[str]:
    return [d for d in find_designations(text) if kind(d) == "optical"]


# A sentence bringing in an object of its own: "We detect a new fading source,
# the optical afterglow, at RA = ..." places that source, not a candidate the
# sentence before it named.
_NEW_OBJECT = re.compile(
    r"\b(?:an?|one|another)\s+(?:[\w-]+\s+){0,3}?"
    r"(?:source|object|transient|candidate|counterpart|afterglow)s?\b",
    re.IGNORECASE,
)
# Words before a candidate's name placing the coordinates away from it: "lies
# 8 arcsec from the candidate ...", "offset from".
_AWAY_FROM = re.compile(
    r"(?:\barc\s?(?:sec|min)\w*|\bdeg(?:rees?)?\b|[\"″′]|\boffset|\baway|\bseparat\w*|\bdistan\w*)"
    r"[^.;\n]{0,30}?\b(?:from|of|to)\s+(?:the\s+)?(?:[\w-]+\s+){0,3}$",
    re.IGNORECASE,
)
# ...or saying the candidate is not what was seen there: "which we do not
# detect", "is not related to", "unrelated".
_NOT_THE_ONE_SEEN = re.compile(
    r"\b(?:not|never|nor|no)\s+(?:[\w-]+\s+){0,2}?(?:detect\w*|see|seen|visible|found"
    r"|related|associated|connected|coincident|consistent)\b"
    r"|n['’]t\s+(?:[\w-]+\s+){0,2}?(?:detect\w*|see|find)\b|\bunrelated\b|\bundetected\b",
    re.IGNORECASE,
)


def _lead_sentences(text: str) -> list[str]:
    """The sentences of `text`, split as the sentence leading into coordinates is."""
    cuts = [0, *(m.end() for m in _LEAD_SENTENCE_END.finditer(text)), len(text)]
    return [text[a:b] for a, b in zip(cuts, cuts[1:], strict=False) if text[a:b].strip()]


def _candidate_near(
    item: _Described, identity: _Identity, span: Span | None
) -> tuple[str | None, bool]:
    """The one candidate, under any of its names, that the text leading into a
    value's coordinates places at them, and whether a paragraph introducing
    them with a colon named it. Never one of the event's names.

    The sentence leading into the coordinates decides: "We detect a new optical
    source, GOTO25iym, with coordinates:" (GCN 42386), "we identify a new
    transient, GOTO26acv (AT 2026bjf), lying on the 20th percentile contour of
    the GBM localisation map at coordinates:" (GCN 43514, the paragraph before
    them). Naming nothing and bringing in no object of its own, it refers back
    to the sentence before: "We found one new optical transient candidate,
    reported as AT 2025kze to TNS, ... The candidate coordinates are" (GCN
    40520), "A new optical source GOTO26emi is identified near the edge of the
    ECLAIRS localisation region ... The source coordinates:" (GCN 44505). A
    candidate named only after the coordinates, or placed away from them
    ("lies 8 arcsec from the candidate ...", "which we do not detect"), gets
    nothing: its own position is elsewhere, and credited with the event's it
    folded into the event. Written straight after its name, the coordinates
    are its own whatever else the sentence says.
    """
    if span is None:
        return None, False
    body = item.body
    lo, _ = _paragraph_bounds(body, span.start)
    intro = _introducing_paragraph(body, span.start)
    sentences = [
        *((s, True) for s in (_lead_sentences(intro) if intro is not None else [])),
        *((s, False) for s in _lead_sentences(body[lo : span.start])),
    ]
    if not sentences:
        return None, False
    at = len(sentences) - 1
    if not find_designations(sentences[at][0]):
        if at == 0 or _NEW_OBJECT.search(sentences[at][0]):
            return None, False
        at -= 1
    deciding, introduced = sentences[at]
    opticals = _opticals_in(deciding)
    one = identity.one_object(opticals) if opticals else None
    if one is None or identity.named(one) == identity.event_id:
        return None, False
    chains = [
        (start, end)
        for start, end, names in _name_chains(deciding)
        if one in identity.objects(n for n in names if kind(n) == "optical")
    ]
    if not chains:
        return None, False
    start, end = chains[-1]
    gap = deciding[end:]
    if at == len(sentences) - 1 and len(gap) <= _NAME_TO_POSITION_REACH and "." not in gap:
        return one, introduced
    if (
        _AWAY_FROM.search(deciding[max(0, start - 80) : start])
        or _NOT_THE_ONE_SEEN.search(deciding)
        or _NEW_OBJECT.search(gap)
    ):
        return None, False
    return one, introduced


# Where the sentence a value or a verdict is read from ends: a stop, "!" or "?"
# followed by space, whatever comes next, but not the stop of "et al." (or of
# "et. al.", as GCN 44866 writes it), "e.g." ("AT2026fgk (Hinds et al. 2026)
# has z = 0.11"), "Dec." or a capital initial. A lower-case letter is a band,
# so "... imaged the transient in filter r. Our spectrum of the afterglow shows
# ... z = 1.234" ends at "r.": the redshift is not the transient's. The
# sentence leading into coordinates is read with _LEAD_SENTENCE_END instead.
_VALUE_SENTENCE_END = re.compile(
    r"(?<!\bal)(?<!\bet)(?<!\be\.g)(?<!\bi\.e)(?<!\bcf)(?<!\bvs)(?<!\bapprox)(?<!\bDec)"
    r"(?<!\b[A-Z])[.!?][\"')\]]*(?=\s|$)"
)


def _sentence_bounds(body: str, offset: int) -> tuple[int, int]:
    """Where the sentence of `body` holding `offset` lies, within its paragraph."""
    lo, hi = _paragraph_bounds(body, offset)
    start = lo
    for end in _VALUE_SENTENCE_END.finditer(body, lo, offset):
        start = end.end()
    stop = _VALUE_SENTENCE_END.search(body, offset, hi)
    return start, stop.end() if stop is not None else hi


def _sentence_at(body: str, offset: int) -> str:
    """The sentence of `body` holding `offset`, within its paragraph."""
    start, stop = _sentence_bounds(body, offset)
    return body[start:stop]


# A sentence opening on the object the sentence before it named: "ZTF21abaytuk
# has a decay rate of 0.36 mag/day ... This transient was discovered in a galaxy
# host with an SDSS photometric redshift of 0.221" (GCN 30005).
_BACK_REFERENCE = re.compile(
    r"\s*(?:(?:This|The)\s+(?:transient|candidate|source|object)|Its)\b", re.IGNORECASE
)


def _sentence_candidate(item: _Described, identity: _Identity, span: Span | None) -> str | None:
    """The one candidate the sentence of a value names, if it names one.

    GCN 43975, about GRB 260310A, writes "AT2026fgk has a photometric redshift
    measurement of z = 0.11": the value is the candidate's whoever the
    circular is about. So is one in a sentence that refers back to the
    candidate the sentence before it names (see _BACK_REFERENCE).
    """
    if span is None:
        return None
    body = item.body
    start, stop = _sentence_bounds(body, span.start)
    opticals = _opticals_in(body[start:stop])
    if not opticals and _BACK_REFERENCE.match(body, start) is not None:
        lo, _ = _paragraph_bounds(body, span.start)
        if start > lo:
            opticals = _opticals_in(_sentence_at(body, start - 1))
    one = identity.one_object(opticals) if opticals else None
    return one if one is not None and identity.named(one) != identity.event_id else None


# A subject saying the circular found no candidate: "IceCube-250506A: No
# Transient Candidates from the Zwicky Transient Facility" (GCN 40421), "No
# Candidate Transients", "No candidates with ...". Whatever it lists, it lists
# as no candidate.
_NO_CANDIDATES_SUBJECT = re.compile(
    r"\bno\s+(?:(?:new|transient|optical|counterpart)\s+)*candidates?\b", re.IGNORECASE
)
# A source called an active galaxy: its variability, not a transient. "we
# conclude that ZTF23aabbszx is an AGN" and "a spectrum in DESI, with a
# redshift of z=0.3860 and clear AGN signatures" (GCN 40421), "ZTF25abanmjp
# likely arises from AGN variability" (GCN 41055), "Its position is coincident
# with a quasar listed in MILLIQUAS" (GCN 43079), "this object is very likely
# to be an AGN" (GCN 37739), "securing its classification as a quasar" (GCN
# 41741). Only a verdict stated as one: "may be an AGN" (GCN 30005) and "We
# disfavor this counterpart as an AGN" (GCN 45105) leave the object a
# candidate, and so does any verdict its clause doubts (see _AGN_DOUBT).
_AGN_NOUN = r"an?\s+(?:known\s+)?(?:AGN|quasar|QSO|blazar)\b"
_AGN_VERDICT = re.compile(
    r"\b(?:is|was)\s+(?:(?:most\s+|very\s+|highly\s+)?(?:likely|probably)\s+(?:to\s+be\s+)?)?"
    + _AGN_NOUN
    + r"|\b(?:found|confirmed|shown)\s+to\s+be\s+"
    + _AGN_NOUN
    + r"|\b(?:classified|classification|identified|confirmed|catalog(?:u)?ed)\s+as\s+"
    + _AGN_NOUN
    + r"|\barises?\s+from\s+AGN\s+variability\b"
    r"|\bclear\s+AGN\s+signatures?\b"
    r"|\bcoincident\s+with\s+an?\s+(?:known\s+)?(?:quasar|QSO|AGN)\b",
    re.IGNORECASE,
)
# Words before a verdict, in its clause, that negate or hedge it: "it is
# unlikely that the source is an AGN", "we cannot exclude that ... is a
# quasar", "shows no clear AGN signatures" (GCN 39270 has "unlikely to be an AGN").
_AGN_DOUBT = re.compile(
    r"\b(?:not|no|unlikely|whether|if|cannot|could|may|might|perhaps|maybe|possibl[ey]"
    r"|disfavou?r\w*|exclud\w*|rul(?:e[sd]?|ing)\s+out)\b|n['’]t\b",
    re.IGNORECASE,
)
# Where the clause leading into a verdict starts.
_CLAUSE_BREAK = re.compile(r"[,;:()]|\.\s|\n[ \t]*\n")


def _doubted_verdict(body: str, start: int) -> bool:
    """Whether the clause leading into the AGN verdict at `start` negates or hedges it."""
    lead = body[max(0, start - 160) : start]
    clause = _CLAUSE_BREAK.split(lead)[-1]
    return _AGN_DOUBT.search(clause) is not None


def _disowned(item: _Described, identity: _Identity, rows: Iterable[str]) -> set[str]:
    """The objects a circular says are no candidate of the event.

    A subject announcing no candidates disowns everything the circular lists
    (`rows` are the ids its own rows name); otherwise an object the body calls
    an AGN or a quasar is disowned, named in the verdict's sentence or, when
    the sentence names none, the only one its paragraph names. Unlike a
    transient the circular calls unrelated, which keeps a source of its own
    (see circex/extract/regex/context.py), such an object is no transient at
    all: GCN 40421's AGN ZTF23aabbszx, first detected in 2023, lent its row,
    position and DESI redshift to IceCube-250506A. The event's own names are
    never disowned; withdrawing the event is a retraction's to do.
    """

    def objects(text: str) -> set[str]:
        return {identity.named(d) for d in _opticals_in(text)}

    body = item.body
    out: set[str] = set()
    if _NO_CANDIDATES_SUBJECT.search(str(item.record.get("subject") or "")):
        out = objects(body) | {identity.named(r) for r in rows if kind(r) == "optical"}
    else:
        for verdict in _AGN_VERDICT.finditer(body):
            if _doubted_verdict(body, verdict.start()):
                continue
            named = objects(_sentence_at(body, verdict.start()))
            if not named:
                around = objects(_paragraph_at(body, verdict.start()))
                named = around if len({o for o in around if is_tns(o)} or around) == 1 else set()
            out |= named
    out.discard(identity.event_id or "")
    return out


# The row a point was read from, as its provenance note names it.
_ROW_NOTE = re.compile(r"photometry\[(\d+)\]")


def _row_index(point: PhotometryPoint) -> int | None:
    note = point.altdata.get("note")
    match = _ROW_NOTE.match(note) if isinstance(note, str) else None
    return int(match.group(1)) if match else None


def _sole_candidates_row(
    item: _Described,
    identity: _Identity,
    candidate: str,
    row: PhotometryExt | None,
    span: Span | None,
) -> bool:
    """Whether a row an event circular wrote to the event can be the one candidate
    its body names: its paragraph, or the paragraph introducing it, names that
    candidate and no other. GCN 41655 "clearly detect[s] a source consistent
    with AT 2025wkm ... and measure[s] r' = 19.97". A row whose paragraphs name
    nothing is the event's or the field's, whatever another paragraph mentions
    or calls unrelated: GCN 40211 detects SN 2025cbj, then finds "No other
    uncatalogued sources within the observed field to an average 10-sigma
    limiting AB magnitude of: w > 20.7".
    """
    if row is None or span is None:
        return False
    for paragraph in _value_paragraphs(item.body, span.start):
        opticals = _opticals_in(paragraph)
        if opticals:
            return identity.one_object(opticals) == candidate
    return False


def _names_only(
    item: _Described,
    identity: _Identity,
    span: Span | None,
    objects: Collection[str],
    *,
    reach: bool,
) -> bool:
    """Whether the text a value was read from names only `objects`: its
    sentence, or, naming none and with `reach`, its paragraph."""
    if not objects or span is None:
        return False
    texts = [_sentence_at(item.body, span.start)]
    if reach:
        texts.append(_paragraph_at(item.body, span.start))
    for text in texts:
        named = {identity.named(d) for d in _opticals_in(text)}
        if named:
            return named <= set(objects)
    return False


def _paragraph_candidate(item: _Described, identity: _Identity, span: Span | None) -> str | None:
    """The one counterpart, by any of its names, that the paragraph of a value names.

    "We detect a new optical source, GOTO25iym, with coordinates: RA,DEC (J2000)
    = 65.497023, -18.9195" (GCN 42386) places the event at GOTO25iym.
    """
    if span is None:
        return None
    paragraph = _paragraph_at(item.body, span.start)
    return identity.one_object(d for d in find_designations(paragraph) if kind(d) == "optical")


# How far before its coordinates a candidate's name may end and still be the
# object they place: "GOTO26nca/AT2026alhu (RA,Dec = 14.297061, -36.5905)" (GCN
# 46404), "AT2025adgq is located at RA,Dec (ICRS) = 00:29:31.8, -39:30:51.6"
# (GCN 42663).
_NAME_TO_POSITION_REACH = 40


def _named_positions(item: _Described, identity: _Identity) -> dict[str, tuple[float, float, Span]]:
    """Positions a circular states for candidates by name, by candidate.

    The extraction carries a position for the circular and one per photometry
    row it reads from a table, which leaves a candidate without one when its
    light curve is read from the prose: the second of GCN 46404's two GOTO
    candidates, whose position follows its name, and GOTO's AT2026ong, whose
    one-row table names no band (GCN 44864). A candidate table's row places
    the object it names, and so do coordinates written straight after a name.
    """
    found: dict[str, tuple[float, float, Span]] = {}

    def note(names: Iterable[str], ra: float, dec: float, span: Span) -> None:
        one = identity.one_object(d for d in names if kind(d) == "optical")
        if one is not None:
            found.setdefault(identity.named(one), (ra, dec, span))

    for names, ra, dec, span in parse_table_positions_with_spans(item.body):
        note(designations_of_names(names), ra, dec, span)
    chains = _name_chains(item.body)
    for (ra, dec), span in parse_later_coords_with_spans(item.body, 0):
        before = [chain for chain in chains if chain[1] <= span.start]
        if not before:
            continue
        _, end, names = before[-1]
        gap = item.body[end : span.start]
        if len(gap) <= _NAME_TO_POSITION_REACH and not re.search(r"\n\s*\n|\.\s", gap):
            note(names, ra, dec, span)
    return found


@dataclass(frozen=True)
class _Position:
    precise: bool  # no stated error, or one within MAX_SOURCE_POSITION_ERROR_DEG
    # How far off the position may be [deg]; see _position. Smaller wins.
    effective: float
    score: int
    order: int  # -index: earlier circulars win ties
    ra: float
    dec: float
    error: float | None
    # The counterpart the circular reports at these coordinates of the event's
    # (see _paragraph_candidate), if it names one.
    names: str | None = None
    quantum: float = 0.0  # the rounding of the written coordinates [deg]

    @property
    def refined(self) -> bool:
        # Only a counterpart-grade position may move a source nothing is
        # known about; one whose placement is known moves by its error (see
        # gate_position_moves).
        return self.precise and self.effective <= OPTICAL_GRADE_ERROR_DEG


# What an unstated error stands for when the coordinates are a counterpart's
# own: ground-based optical/near-infrared astrometry, good to about an
# arcsecond. A stated sub-arcsecond error still ranks ahead of it.
_UNSTATED_COUNTERPART_ERROR_DEG = 1.0 / 3600

# Words saying the coordinates are those of the counterpart itself...
_COUNTERPART_CUES = re.compile(
    r"(?<!X-ray )(?<!X-ray-)\b(?:counterpart|afterglow)s?\b"
    r"|\boptical\s+(?:transient|source|candidate)s?\b"
    r"|\b(?:near-?\s?)?infrared\s+source\b|\bNIR\s+source\b"
    r"|\bOT\b|\bpoint-like\b|\bfading\s+(?:optical\s+)?(?:source|transient)s?\b",
    re.IGNORECASE,
)
# ...and words saying they are the centre of a region: a field observed around
# the X-ray position, or where a search looked. So is an Einstein Probe source
# name (EPF_J... for FXT, EPW_J... for WXT): the coordinates listed under one
# are its X-ray centroid, whatever counterpart a sentence before mentions. GCN
# 41085 lists five such sources after "the candidate counterpart detected by
# SVOM/MXT", and GCN 41361 ("EP-FXT counterpart detection") one whose 10-arcsec
# uncertainty comes further down.
_REGION_CUES = re.compile(
    r"\berror[\s-]*(?:circle|box|region|radius|ellipse)\b"
    r"|\bcent(?:er|re)d?\s+(?:on|at)\b"
    r"|\b(?:WXT|XRT|FXT|MXT|ECLAIRs|BAT|GBM|LAT|GRM|IPN|Fermi|Swift|SVOM|EP)\b[\w/ -]{0,15}?"
    r"\b(?:position|localization|localisation)\b"
    r"|\b(?:position|localization|localisation)\s+of\s+(?:the\s+)?(?:Swift/|Fermi[/-]|SVOM/)?"
    r"(?:ECLAIRs|BAT|GBM|LAT|GRM|IPN|GECAM)\b"
    r"|\bEP[FW]_J\d{4}",
    re.IGNORECASE,
)
# The gamma-ray instruments among them: a localization of theirs is arcminutes
# across or more, a region however its coordinates are quoted.
_GAMMA_RAY_REGION = re.compile(r"\b(?:ECLAIR[sS]|BAT|GBM|LAT|GRM|IPN|GECAM|Fermi)\b")
# How far before the coordinates to look for what they are the position of.
_CUE_REACH = 200

# Words saying coordinates with a stated error are an X-ray source's: GCN
# 44690's "An uncatalogued X-ray source was detected within the WXT error
# region at R.A. = 299.0407 deg, Dec. = -48.6362 deg (J2000), with an
# uncertainty of 10 arcsec", GCN 42417's "Source 4: RA (J2000.0): 65.4968 ...
# Error: 4.8 arcsec ... Count-rate: 0.0110 ct s^-1".
_X_RAY_CUES = re.compile(
    r"\bX-?rays?\b|\b(?:XRT|FXT|MXT|XMM|Chandra|NuSTAR)\b|\bEP[FW]_J\d{4}"
    r"|\bcount[\s-]*rates?\b|\bkeV\b",
    re.IGNORECASE,
)


# Triggers whose X-ray afterglow is the transient itself.
_X_RAY_AFTERGLOW_FAMILIES = frozenset({"GRB", "EP", "sb"})


def _x_ray_afterglow_of(event_id: str | None) -> bool:
    return event_id is not None and family(event_id) in _X_RAY_AFTERGLOW_FAMILIES


def _x_ray_position(item: _Described, span: Span | None, error: float | None) -> bool:
    """Whether a circular's position is an X-ray source's rather than its optical candidate's.

    A circular about a candidate may give the X-ray source it finds there:
    "Swift-XRT detection of GOTO25iym" (GCN 42417) or "EP260518a: ... X-ray
    transient with counterpart AT 2026ndp" (GCN 44690). The stated error, a few
    arcseconds or more, is no optical astrometry, and the words around the
    coordinates name X-rays.
    """
    if span is None or error is None or error <= OPTICAL_GRADE_ERROR_DEG:
        return False
    before = item.body[max(0, span.start - _CUE_REACH) : span.start]
    paragraph = _paragraph_at(item.body, span.start)
    return bool(_X_RAY_CUES.search(before) or _X_RAY_CUES.search(paragraph))


# Where the sentence leading into coordinates ends: a full stop before a
# capital or a bracket, or a blank line; an initial, "et al." or "Dec." ends
# none.
_LEAD_SENTENCE_END = re.compile(
    r"(?<!\b[A-Za-z])(?<!\bal)(?<!\bDec)(?<!\bDecl)\.(?=\s+[A-Z(\[])|\n[ \t]*\n"
)
# How far back the sentence leading into coordinates is read.
_SENTENCE_REACH = 400
# A sentence reporting a find: a verb of finding, and the one object found. An
# X-ray or radio source is no optical astrometry, and "two uncatalogued
# sources" (GCN 39700) are not one object.
_FINDING = re.compile(
    r"\b(?:detect(?:s|ed)?|identif(?:y|ies|ied)|f(?:i|ou)nds?|found|notice[sd]?"
    r"|reveal(?:s|ed)?|discover(?:s|ed)?|see|saw|seen)\b",
    re.IGNORECASE,
)
_FOUND_OBJECT = re.compile(
    r"(?<!X-ray )(?<!X-ray-)(?<!radio )"
    r"\b(?:source|object|transient|candidate|counterpart|afterglow)\b",
    re.IGNORECASE,
)
# ...and one reporting that nothing new was found: "We do not detect any source
# within the error box of" (GCN 45589), "No new transients ... except for one
# source within the localisation region" (GCN 40643), "a brightening,
# catalogued, and seemingly round source" (GCN 40360, a known QSO). "Not
# present in the archival Pan-STARRS images" (GCN 39027) describes what was
# found.
_FOUND_NOTHING = re.compile(
    r"\bno(?:\s+[\w-]+){0,3}?\s+(?:source|object|transient|candidate|counterpart|afterglow)s?\b"
    r"|(?:\b(?:not|never|nor)|n['’]t)\s+(?:[\w-]+\s+){0,2}?"
    r"(?:detect|identif|f(?:i|ou)nd|see|seen|notice|reveal)"
    r"|\b(?:nothing|none|catalog(?:u)?ed|known)\b",
    re.IGNORECASE,
)
# ...or one it doubts, or that was there before, before or after the
# coordinates: GCN 43553's "we tentatively identify a low significance source"
# (2.6 sigma; GCN 43570 observed GCN 43555's instead, 13 arcsec away), GCN
# 41000's "bright stellar-like source with the coordinates ... also presented
# in the archival images".
_DOUBTED = re.compile(
    r"\btentative(?:ly)?\b|\blow[\s-]+significance\b|\bmarginal(?:ly)?\b"
    r"|(?<!not )\b(?:also\s+)?present(?:ed)?\s+in\s+(?:the\s+)?(?:[\w-]+\s+){0,2}?"
    r"(?:archival|template|reference)\b",
    re.IGNORECASE,
)
# Words placing what was found inside a region: "we clearly detect a source
# inside the error circle of", "consistent with the FXT 20 arcsec error circle",
# "at the edge of the EP/WXT error circle", "lying on the 20th percentile
# contour of the GBM localisation map" (GCN 43514). The region cue follows them.
_LIES_IN = re.compile(
    r"\b(?:within|inside|in|at|consistent\s+with|compatible\s+with|coinciden\w*\s+with"
    r"|(?:at|near|on)\s+the\s+(?:[\w-]+\s+){0,2}?(?:edge|border|rim|contour)\s+of)"
    r"\s+(?:the\s+|an?\s+)?(?:[\w/.+'’-]+\s+){0,5}$",
    re.IGNORECASE,
)
# Region cues that name a region's centre whatever the sentence finds.
_CENTRE_CUES = re.compile(r"\bcent(?:er|re)d?\s|\bEP[FW]_J", re.IGNORECASE)


def _reports_finding(text: str) -> bool:
    return _FINDING.search(text) is not None and _FOUND_OBJECT.search(text) is not None


def _sentence_around(body: str, span: Span) -> tuple[str, str]:
    """The sentence holding the coordinates at `span`: what leads into them, and
    what follows them up to its end."""
    lead = body[: span.start].rstrip()
    start = max(0, len(lead) - _SENTENCE_REACH)
    for brk in _LEAD_SENTENCE_END.finditer(lead, start):
        start = brk.end()
    end = _LEAD_SENTENCE_END.search(body, span.end, span.end + _SENTENCE_REACH)
    return lead[start:], body[span.end : end.start() if end else span.end + _SENTENCE_REACH]


def _places_what_it_finds(sentence: str, tail: str) -> bool:
    """Whether a sentence leading into coordinates gives them for an object it finds.

    A region named on the way says where that object lies, not where the
    coordinates are: "we clearly detect a source inside the error circle of the
    Swift/XRT X-ray afterglow (Osborne et al., GCN 40950) at coordinates"
    (GCN 40953), "Consistent with the position of the X-ray source detected by
    XRT ... and the EP/FXT localization, we notice a source at coordinates"
    (GCN 40160). Read as a region, the counterpart's arcsecond astrometry lost
    to the 3-20 arcsec X-ray position. A region's centre stays one ("centered
    at", an EPF_J source name), and so do coordinates in a bracket opened
    after the region's name: MASTER's "we found 1 optical transient within
    Swift error-box (ra=198.683 dec=5.03833 r=0.05)" (GCN 39065) gives the
    box, and in GCN 40132's "one faint object is detected inside the EP/FXT
    error circle (at coordinates ...)" it cannot be told which. `tail` is the
    rest of the sentence, after the coordinates.
    """
    if _FOUND_NOTHING.search(sentence) or _DOUBTED.search(sentence) or _DOUBTED.search(tail):
        return False
    regions = list(_REGION_CUES.finditer(sentence))
    last = regions[-1] if regions else None
    if last is not None and _CENTRE_CUES.match(last.group()):
        return False
    after = sentence[last.end() :] if last is not None else sentence
    if _reports_finding(after):
        # "Within the SVOM/ECLAIRs error box, we detect a bright uncatalogued
        # source at" (GCN 39915).
        return True
    if last is None:
        return False
    before = sentence[: last.start()]
    return (
        _reports_finding(before)
        and _LIES_IN.search(before[-80:]) is not None
        and after.rfind("(") <= after.rfind(")")
    )


def _reads_as_counterpart(item: _Described, span: Span | None, *, default: bool) -> bool:
    """Whether coordinates quoted with no error are a counterpart's own astrometry.

    The words nearest before them decide: "we detect a point-like near-infrared
    source at" places the counterpart, "centered on the EP-WXT position" restates
    an X-ray position, and "an optical transient within the error box (ra=...)"
    is read as the region, to be safe. A region named in a sentence that finds
    an object and places it there is where that object lies (see
    _places_what_it_finds). With no such words, the subject decides, and then
    `default`: a candidate's own position is a transient's.
    """
    if span is not None:
        before = item.body[max(0, span.start - _CUE_REACH) : span.start]
        counterpart = max((m.end() for m in _COUNTERPART_CUES.finditer(before)), default=-1)
        region = max((m.end() for m in _REGION_CUES.finditer(before)), default=-1)
        if region > counterpart:
            return _places_what_it_finds(*_sentence_around(item.body, span))
        if counterpart >= 0:
            return True
    subject = str(item.record.get("subject") or "")
    if _COUNTERPART_CUES.search(subject) and not _REGION_CUES.search(subject):
        return True
    return default


def _quotes_gamma_ray_region(item: _Described, span: Span | None) -> bool:
    """Whether coordinates quoted with no error are a gamma-ray localization's
    centre: "The Fermi/LAT localization (Depalo et al., GCN Circ. 43844) at RA =
    42.05, Dec = 8.033" (GCN 43854), "With the localization of ECLAIRs (RA=
    351.2451 deg, DEC= -80.3291 deg, GCN#44454)" (GCN 44470)."""
    if span is None:
        return False
    before = item.body[max(0, span.start - _CUE_REACH) : span.start]
    regions = list(_REGION_CUES.finditer(before))
    return bool(regions) and _GAMMA_RAY_REGION.search(regions[-1].group()) is not None


def _position(
    item: _Described,
    ra: float | None,
    dec: float | None,
    error: float | None,
    span: Span | None = None,
    *,
    transient: bool = False,
) -> _Position | None:
    """A position and how much to trust it.

    `effective` is the stated error, or, with none stated, a stand-in: a
    counterpart's own coordinates count as optical astrometry, anything else
    ranks after every stated source-sized error. Coordinates rounded to a few
    decimals are trusted no further than their rounding. A gamma-ray
    localization quoted by its coordinates alone is a region all the same (see
    _quotes_gamma_ray_region). `transient` says the coordinates belong to a
    counterpart candidate (a TNS or survey name).
    """
    if ra is None or dec is None:
        return None
    quantum = coordinate_quantum_deg(ra, dec, span.snippet if span else None)
    precise = error is None or error <= MAX_SOURCE_POSITION_ERROR_DEG
    if error is not None:
        assumed = error
    elif _reads_as_counterpart(item, span, default=transient):
        assumed = _UNSTATED_COUNTERPART_ERROR_DEG
    else:
        assumed = MAX_SOURCE_POSITION_ERROR_DEG
        precise = precise and not _quotes_gamma_ray_region(item, span)
    effective = max(assumed, quantum)
    return _Position(
        precise,
        effective,
        _position_score(item.record),
        -item.index,
        ra,
        dec,
        error,
        quantum=quantum,
    )


# Two positions this close are one object reported twice: survey and afterglow
# astrometry of one transient agree to about an arcsecond.
SAME_OBJECT_ARCSEC = 2.0
# Two readings of one written position: a table row's coordinates and the
# localization the extractor took from that same row.
_SAME_COORDINATES_ARCSEC = 0.5
# Two written positions closer than this, or than their rounding, are the same
# coordinates quoted twice [deg].
_SAME_COORDINATES_DEG = 1.0 / 3600


def _separation_arcsec(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """Great-circle separation of two positions [arcsec] (haversine)."""
    r1, d1, r2, d2 = map(math.radians, (ra1, dec1, ra2, dec2))
    h = math.sin((d2 - d1) / 2) ** 2 + math.cos(d1) * math.cos(d2) * math.sin((r2 - r1) / 2) ** 2
    return math.degrees(2 * math.asin(min(1.0, math.sqrt(h)))) * 3600.0


def _with_restated_errors(positions: Sequence[_Position]) -> list[_Position]:
    """`positions`, giving coordinates quoted with no error, and read as no
    counterpart's, the region's error another circular states for them.

    A circular quoting a localization by its coordinates alone quotes a
    region: GCN 42731 gives GRB 251117A's "RA=331.30, Dec = 5.57", which GCN
    42729 states to 0.72 deg (Fermi-LAT), and GCN 43854 the LAT's "RA = 42.05,
    Dec = 8.033" (0.5 deg, GCN 43844). With the stand-in error each placed a
    source on the region's centre. Coordinates agreeing to their rounding are
    the same ones.
    """
    regions = [q for q in positions if q.error is not None and not q.precise]
    out: list[_Position] = []
    for p in positions:
        if p.error is None and p.effective >= MAX_SOURCE_POSITION_ERROR_DEG:
            same = [
                q.error
                for q in regions
                if q.error is not None
                and q.order != p.order
                and _separation_arcsec(p.ra, p.dec, q.ra, q.dec)
                <= max(_SAME_COORDINATES_DEG, p.quantum + q.quantum) * 3600.0
            ]
            if same:
                error = max(same)
                p = replace(p, precise=False, effective=max(error, p.quantum), error=error)
        out.append(p)
    return out


def _witnesses(
    positions: Iterable[_Position], best: _Position
) -> tuple[tuple[float, float, float], ...]:
    """The positions other gathered circulars give for an object, as (ra, dec, error).

    A region is no witness: it agrees with anything inside it.
    """
    return tuple(
        (p.ra, p.dec, p.effective) for p in positions if p.precise and p.order != best.order
    )


def _within(a: _Position, b: _Position) -> bool:
    """Whether two positions lie within each other's errors."""
    return _separation_arcsec(a.ra, a.dec, b.ra, b.dec) <= (a.effective + b.effective) * 3600.0


def _best_position(positions: Sequence[_Position]) -> _Position:
    """The position to give an object: the best by error and then, between
    equally good ones, the one inside the most other circulars' positions.

    Three optical positions of GRB 250625A came with no error, so with the same
    1-arcsec stand-in: GCN 40828's, inside the 1.9- and 2.3-arcsec XRT
    positions of GCN 40825 and 40827, GCN 40843's 4 arcsec off both, and GCN
    40839's 11 arcsec off. Text cues and gather order picked GCN 40843's. A
    position whose error is stated still ranks by it alone: an X-ray error,
    onboard ones above all, can understate it (GCN 39754's fading optical
    counterpart lies 83 arcsec from GCN 39752's 25-arcsec SVOM/MXT position).
    """
    evidence = [p for p in positions if p.precise and p.effective < MAX_SOURCE_POSITION_ERROR_DEG]

    def rank(p: _Position) -> tuple[bool, float, int, int, int]:
        # The error decides before anything else. Ranking by text cues and
        # gather order first let a 29-arcsec ECLAIRs or a 10-arcsec EP-FXT
        # position beat the 0.5-arcsec optical counterpart whenever its circular
        # happened to be gathered first.
        inside = sum(q.order != p.order and _within(p, q) for q in evidence)
        return (p.precise, -p.effective, inside, p.score, p.order)

    return max(positions, key=rank)


def _source_at(obj_id: str, positions: list[_Position], group_ids: list[int]) -> SourceUpsert:
    """The source for an object at the best of the positions the circulars give it."""
    best = _best_position(positions)
    return SourceUpsert(
        id=obj_id,
        ra=best.ra,
        dec=best.dec,
        group_ids=group_ids,
        refined=best.refined,
        position_error=best.effective,
        witnesses=_witnesses(positions, best),
        error_stated=best.error is not None,
    )


# Two candidates this close are one transient under two names: two surveys'
# astrometry of one object agrees to a fraction of an arcsecond (0.17 to 0.68
# arcsec for the four S251112cm candidates GCN 42677 lists by their ZTF names
# and GCN 42722 by their TNS ones).
SAME_TRANSIENT_ARCSEC = 1.0


def _same_transients(candidates: Iterable[SourceUpsert]) -> dict[str, str]:
    """Each candidate on another's position, mapped to the name both are posted
    under: the TNS name before a survey's (see alias_priority)."""
    hosts: list[SourceUpsert] = []
    same: dict[str, str] = {}
    for candidate in sorted(candidates, key=lambda c: alias_priority(c.id)):
        if candidate.ra is None or candidate.dec is None:
            continue
        host = next(
            (
                h
                for h in hosts
                if h.ra is not None
                and h.dec is not None
                and _separation_arcsec(h.ra, h.dec, candidate.ra, candidate.dec)
                <= SAME_TRANSIENT_ARCSEC
            ),
            None,
        )
        if host is None:
            hosts.append(candidate)
        else:
            same[candidate.id] = host.id
    return same


def _event_anchor(
    source: SourceUpsert | None,
    identity: _Identity,
    held: HeldLookup | None,
    sourceless: bool,
) -> tuple[float, float, float] | None:
    """Where the event sits, as (ra, dec, error [deg]): its source here, else
    the source SkyPortal holds under one of its names. `sourceless` events (a GW
    candidate, a neutrino alert, an EP name without its letter, a retracted
    trigger) sit nowhere."""
    if source is not None:
        if source.ra is None or source.dec is None:
            return None
        return source.ra, source.dec, source.position_error or 0.0
    if sourceless or held is None:
        return None
    for alias in identity.aliases:
        where = held(alias)
        if where is not None and where.ra is not None and where.dec is not None:
            return where.ra, where.dec, where.error or 0.0
    return None


def _with_tied_field_redshifts(kept: list[_Described]) -> list[_Described]:
    """`kept`, giving a circular with no redshift of its own the redshift it
    notes for a field galaxy that another kept circular places the transient in.

    GCN 45826 lists "a galaxy, Gaia DR3 2587044864659595392 (Hughes et al.
    2022) with a photometric redshift of 0.184" within the EP-FXT error
    circle; on its own that is a galaxy in the box by chance. GCN 45831 then
    finds the counterpart "spatially consistent with the nucleus of the galaxy
    Gaia DR3 2587044864659595392", which makes it the host (X-shooter later
    measured z = 0.1853, GCN 45868). A designation names one galaxy, so only a
    tie by designation counts.
    """
    out: list[_Described] = []
    for item in kept:
        extraction = item.extraction
        if extraction.redshift is None or extraction.redshift.redshift is None:
            for name, redshift, span in field_galaxy_redshifts(item.body):
                if any(galaxy_tied(o.body, name) for o in kept if o.index != item.index):
                    redshift = redshift.model_copy(
                        update={"redshift_type": redshift.redshift_type or "host"}
                    )
                    extraction = extraction.model_copy(
                        update={
                            "redshift": redshift,
                            "provenance": {**extraction.provenance, "redshift": span},
                        }
                    )
                    break
        out.append(item if extraction is item.extraction else replace(item, extraction=extraction))
    return out


def _unique(items: Iterable[str]) -> list[str]:
    out: list[str] = []
    for item in items:
        if item not in out:
            out.append(item)
    return out


# ---- retractions -----------------------------------------------------------

# Where a circular's author list ends: "... report on behalf of ...", or the
# first blank line.
_AUTHOR_BLOCK_END = re.compile(r"\breports?\b|\breported\b|\bon\s+behalf\b|\n[ \t]*\n", re.I)
_AUTHOR_SPLIT = re.compile(r"[,;:&\n]|\band\b")
_NAME_TOKEN = re.compile(r"[^\W\d_][\w'’.-]*")
_NOT_A_SURNAME = frozenset({"team", "collaboration", "group", "consortium", "mission", "al"})


def _author_surnames(record: dict[str, Any]) -> list[str]:
    """The surnames of a circular's authors, in order, folded for comparison."""
    body = str(record.get("body") or "").lstrip()
    subject = str(record.get("subject") or "").strip()
    if subject and body.startswith(subject):
        # Some bodies open by repeating their subject (GCN 45499).
        body = body[len(subject) :].lstrip()
    end = _AUTHOR_BLOCK_END.search(body, 0, 3000)
    block = re.sub(r"\([^)]*\)", " ", body[: end.start() if end else 600])
    surnames: list[str] = []
    for chunk in _AUTHOR_SPLIT.split(block):
        tokens = _NAME_TOKEN.findall(chunk)
        if not tokens or not tokens[-1][0].isupper():
            continue
        # "S.J.Yin" -> "Yin"; "de Ugarte Postigo" -> "Postigo", as "de Ugarte
        # Postigo et al." is cited.
        last = [p for p in tokens[-1].split(".") if p][-1]
        folded = unicodedata.normalize("NFKD", last.replace("’", "'"))
        name = "".join(c for c in folded if not unicodedata.combining(c)).lower()
        if len(name) > 1 and name not in _NOT_A_SURNAME:
            surnames.append(name)
    return surnames


@dataclass(frozen=True)
class _Retraction:
    """What one gathered circular withdraws."""

    circular_id: int
    scope: RetractionScope
    # The earlier circulars it takes back: the ones its subject names by
    # number, or else the ones it cites that its own authors wrote, or that are
    # not gathered here to tell. Empty when it names none.
    reports: frozenset[int]
    # Whether it is this event's at all. A trigger retraction naming nothing
    # and citing nothing can be anyone's: GCN 39810 cites "GCN Circ. 9805" (for
    # 39805), a 2009 "Fermi GBM trigger 271934815 is not a GRB".
    tied: bool = True


def _retraction(
    item: _Described,
    gathered: Mapping[int, dict[str, Any]],
    kept_ids: set[int],
    aliases: set[str],
) -> _Retraction | None:
    if not item.extraction.retraction:
        return None
    subject = str(item.record.get("subject") or "")
    # An extractor may flag a retraction the subject rule cannot read; the
    # schema's retraction is the trigger's.
    scope = retraction_scope(subject) or "trigger"
    # A circular a subject withdraws by number: "Retraction of optical
    # counterpart of GCN 45501", "... detection GCN 45431".
    reports = {c for c in extract_gcn_xrefs(subject) if c < item.circular_id}
    cited = [c for c in extract_gcn_xrefs(item.body) if c < item.circular_id]
    if not reports:
        # A team withdraws its own report: "Further analysis of the optical data
        # obtained with REM (Brivio et al. GCN Circ. 40938)" in a circular by
        # Brivio et al. takes back 40938, not "the optical afterglow of GRB
        # 250704A (Cao et al., GCN Circ. 40934)" (GCN 40944). Citations name the
        # first author. A cited circular not gathered here may be the report.
        own = set(_author_surnames(item.record))
        for cid in cited:
            record = gathered.get(cid)
            first = _author_surnames(record)[:1] if record is not None else []
            if record is None or (first and first[0] in own):
                reports.add(cid)
    names_event = bool(item.events & aliases or {*item.opticals} & aliases)
    tied = not aliases or names_event or bool(set(cited) & kept_ids)
    return _Retraction(item.circular_id, scope, frozenset(reports), tied)


# What a retraction can take back from a circular, and whose it takes: every
# object's, or only the event's own.
_Field = Literal["photometry", "position", "redshift"]
_Whose = Literal["all", "event"]
_FIELDS: tuple[_Field, ...] = ("photometry", "position", "redshift")


def _positions_of(item: _Described) -> list[tuple[float, float]]:
    """Every position a circular's extraction gives: its own and its rows'."""
    loc = item.extraction.localization
    out = (
        [(loc.ra, loc.dec)]
        if loc is not None and loc.ra is not None and loc.dec is not None
        else []
    )
    out.extend(
        (r.ra, r.dec) for r in item.extraction.photometry if r.ra is not None and r.dec is not None
    )
    return out


def _restating(retractions: Iterable[_Retraction], kept: Iterable[_Described]) -> set[int]:
    """The counterpart retractions whose own position is one they withdraw.

    Such a retraction restates where the withdrawn object was; one that gives a
    position elsewhere reports the counterpart found instead (GCN 41696, 13
    arcsec from the candidate of GCN 41680 it withdraws).
    """
    kept = list(kept)
    by_id = {d.circular_id: d for d in kept}
    out: set[int] = set()
    for retraction in retractions:
        own = by_id.get(retraction.circular_id)
        if retraction.scope != "counterpart" or own is None:
            continue
        if retraction.reports:
            withdrawn = [by_id[c] for c in retraction.reports if c in by_id]
        else:
            withdrawn = [d for d in kept if d.circular_id < retraction.circular_id]
        there = [p for d in withdrawn for p in _positions_of(d)]
        if any(
            _separation_arcsec(*here, *p) <= SAME_OBJECT_ARCSEC
            for here in _positions_of(own)
            for p in there
        ):
            out.add(retraction.circular_id)
    return out


@dataclass(frozen=True)
class _Withdrawn:
    """What the gathered retractions take back from one kept circular."""

    taken: frozenset[tuple[_Field, _Whose]]
    event_id: str | None

    def takes(self, field: _Field, owner: str | None) -> bool:
        """Whether `field` of the circular goes, where it belongs to `owner`."""
        return (field, "all") in self.taken or (
            (field, "event") in self.taken and owner == self.event_id
        )


def _withdrawn_from(
    item: _Described,
    retractions: Iterable[_Retraction],
    restating: set[int],
    event_id: str | None,
) -> _Withdrawn:
    """What the gathered retractions take back from one kept circular.

    - Withdrawing the trigger takes back everything about the event, the
      retraction's own restated position and what was written after it
      included: GCN 42983 reports Swift-XRT observations of sb25120304 after
      GCN 42981 found it a stellar flare. A trigger retraction that is not the
      event's takes back only itself.
    - Withdrawing a counterpart takes back the reports it names (all they
      said), and of its own report only a redshift and a position restating
      the withdrawn one: the rest may be the counterpart found instead (GCN
      41696) or a new limit (GCN 45975). Nor does it take back what was
      written after it: GCN 45504 and 45505 report the real counterpart of
      GRB 260903A after GCN 45503 withdrew the minor planet of GCN 45501.
      Naming no report, it takes back the event's own counterpart as reported
      before it.
    - Withdrawing a redshift or a position takes back that value from the
      reports it names (or the event's, naming none) and from itself, since
      it quotes the value it withdraws.
    """
    out: set[tuple[_Field, _Whose]] = set()
    for retraction in retractions:
        cid, n = item.circular_id, retraction.circular_id
        if retraction.scope == "trigger":
            if retraction.tied or cid == n:
                out |= {(f, "all") for f in _FIELDS}
            continue
        fields: tuple[_Field, ...] = (
            _FIELDS if retraction.scope == "counterpart" else (retraction.scope,)
        )
        if cid == n:
            # Its own redshift is the withdrawn object's: GCN 45189 measures
            # the host-dominated spectrum at the counterpart it finds spurious.
            own: set[_Field] = {"redshift"} if retraction.scope == "counterpart" else set(fields)
            if n in restating:
                own.add("position")
            out |= {(f, "all") for f in own}
        elif retraction.reports:
            if cid in retraction.reports:
                out |= {(f, "all") for f in fields}
        elif cid < n:
            out |= {(f, "event") for f in fields}
    return _Withdrawn(frozenset(out), event_id)


def _retracted_ids(
    retractions: Iterable[_Retraction], owners: Mapping[int, set[str]], event_id: str | None
) -> tuple[str, ...]:
    """The ids whose already-posted photometry the gathered retractions withdraw.

    The event's when its trigger is withdrawn, or its counterpart by a report
    that names no other object; a candidate's when the withdrawn report was
    about that candidate. A report withdrawn but not gathered here, or none
    named, was the event's counterpart. A withdrawn redshift or position
    withdraws no photometry. Nor is an id flagged that a circular written
    after the counterpart retraction still reports on: what was posted to it
    since stands, and the retraction's own gather flagged it before then.
    """
    out: list[str] = []
    event = {event_id} if event_id is not None else set()
    for retraction in retractions:
        ids: set[str]
        if retraction.scope == "trigger" and retraction.tied:
            ids = event
        elif retraction.scope == "counterpart":
            gathered = [owners[c] for c in sorted(retraction.reports) if c in owners]
            ids = set().union(*gathered) if gathered else event
            later = [o for c, o in owners.items() if c > retraction.circular_id]
            ids -= set().union(*later)
        else:
            continue
        out.extend(i for i in sorted(ids) if i not in out)
    return tuple(out)


def _retraction_comment(retraction: _Retraction) -> str:
    if not retraction.tied:
        return (
            f"GCN {retraction.circular_id} withdraws a trigger it does not tie to this "
            f"event; only its own report is left out."
        )
    what = {
        "trigger": "the trigger; nothing reported about it is posted",
        "counterpart": "a counterpart",
        "redshift": "a redshift",
        "position": "a position",
    }[retraction.scope]
    reports = ", ".join(f"GCN {c}" for c in sorted(retraction.reports))
    named = f" (as reported in {reports})" if reports and retraction.scope != "trigger" else ""
    return f"GCN {retraction.circular_id} withdraws {what}{named}."


def aggregate_event(
    records: Iterable[dict[str, Any]],
    extractor: Extractor,
    *,
    trigger_time: datetime | None = None,
    instrument_map: dict[str, int] | None = None,
    bandpass_instrument_map: dict[str, int] | None = None,
    default_instrument_id: int | None = None,
    group_ids: list[int] | None = None,
    event_name: str | list[str] | None = None,
    held: HeldLookup | None = None,
) -> SkyPortalActions:
    """Fuse an event's circulars into its source, its candidates' sources, and a
    deduped, attributed light curve for each.

    `held(obj_id)` says where SkyPortal already holds a source under that id
    (None when it holds none), so that a candidate found on the event's source
    is folded into it even when no gathered circular places the event.
    """
    group_ids = group_ids or []
    records = list(records)
    if not records:
        return SkyPortalActions(
            source=None, photometry=[], redshift=None, comments=[], skipped_rows=0
        )
    # The text guards run on every extraction, not only the hybrid's: an LLM
    # extractor used on its own (claude-*, ollama) needs them just as much.
    circulars = [_record_to_circular(r, trigger_time) for r in records]
    seed = circulars[0].circular_id
    extractions = [apply_text_guards(extractor.extract(c), c.body, c.subject) for c in circulars]
    described = _reconcile(
        [
            _describe(i, rec, ext)
            for i, (rec, ext) in enumerate(zip(records, extractions, strict=True))
        ]
    )
    identity, kept_indices, dropped_records = _identify(described, event_name)
    kept = _with_tied_field_redshifts([d for d in described if d.index in kept_indices])
    event_id = identity.event_id
    gw_event = event_id is not None and is_gw_superevent(event_id)
    neutrino_event = event_id is not None and is_neutrino(event_id)
    sourceless_event = _sourceless_event(event_id)

    comments: list[str] = []
    if dropped_records:
        log.info(
            "aggregate_records_dropped",
            event_id=event_id,
            dropped=[f"GCN {cid} ({', '.join(names)})" for cid, names in dropped_records],
        )
        listed = "; ".join(f"GCN {cid} ({', '.join(names)})" for cid, names in dropped_records)
        comments.append(
            f"{len(dropped_records)} gathered circular(s) about other objects left out: {listed}."
        )

    # A retraction takes back what it withdraws and no more: the trigger and
    # everything reported in response to it, or one report of a counterpart,
    # or a redshift or a position. Without this the retraction re-posts what it
    # takes back, and the circulars it gathered would still found a source for
    # an event that never happened.
    gathered = {int(r.get("circularId") or 0): r for r in records}
    kept_ids = {d.circular_id for d in kept}
    retractions = [
        r
        for d in kept
        if (r := _retraction(d, gathered, kept_ids - {d.circular_id}, set(identity.aliases)))
        is not None
    ]
    restating = _restating(retractions, kept)
    # Every object each kept circular's measurements went to, or would have.
    owners: dict[int, set[str]] = {}

    photometry: list[PhotometryPoint] = []
    skipped_reasons: list[str] = []
    event_positions: list[_Position] = []
    candidate_order: list[str] = []
    candidate_positions: dict[str, list[_Position]] = {}
    event_redshifts: list[tuple[_Rank, tuple[float, float | None]]] = []
    candidate_redshifts: dict[str, list[tuple[_Rank, tuple[float, float | None]]]] = {}
    # A redshift any kept circular rules out is no object's here: GCN 40024's
    # X-shooter spectrum "rules out an association between the object in the
    # Legacy Survey and ESO 340-26 at z = 0.018", the galaxy GCN 39473 noted
    # in the BAT error box, whatever an earlier circular made of it.
    ruled_out = set().union(*(ruled_out_redshifts(d.body) for d in kept))

    def note_candidate(cid: str) -> None:
        if cid != event_id and cid not in candidate_order:
            candidate_order.append(cid)

    # Circulars about the event that name one candidate only, and wrote rows to
    # the event: see `SkyPortalActions.sole_candidates`.
    sole_candidates: dict[int, str] = {}
    # Positions an event-addressed circular gives for the one candidate its
    # paragraph names.
    credited: list[tuple[str, _Position]] = []
    # Candidates a kept circular declares not the event's counterpart: never
    # folded into the event, nor given its points (see _declared_unrelated).
    unrelated = _declared_unrelated(kept, identity)
    # Objects any kept circular disowns (see _disowned).
    disowned_any: set[str] = set()

    for item in kept:
        withdrawn = _withdrawn_from(item, retractions, restating, event_id)
        # The retraction decides here what it takes back of its own report.
        extraction = item.extraction.model_copy(update={"retraction": False})
        attribution = _attribute(item, identity)
        loc = extraction.localization
        error = position_error_deg(extraction)
        view = extraction
        target = attribution.about or (None if attribution.multi else event_id)
        owned = owners.setdefault(item.circular_id, set())
        if target is not None:
            owned.add(target)
        loc_owner: str | None = attribution.about
        z_owner: str | None = attribution.about
        unattributed = 0
        single = (
            identity.one_object(_opticals_in(item.body))
            if target is not None and target == event_id and not identity.orphan
            else None
        )
        if single is not None and identity.named(single) == event_id:
            single = None
        if attribution.multi:
            # Tie what can be tied to one candidate by the paragraph it was
            # read from; the rest belongs to no object in particular. Works on a
            # copy: the extraction stays as the circular reported it.
            rows = []
            for idx, row in enumerate(extraction.photometry):
                cid = None
                if row.object_name is None:
                    span = extraction.provenance.get(f"photometry[{idx}]")
                    cid = _paragraph_object(item, identity, span)
                    unattributed += cid is None
                rows.append(row.model_copy(update={"object_name": cid}) if cid else row)
            view = extraction.model_copy(update={"photometry": rows})
            loc_owner = _paragraph_object(item, identity, extraction.provenance.get("localization"))
            z_owner = _paragraph_object(item, identity, extraction.provenance.get("redshift"))
            owned |= {o for o in (loc_owner, z_owner) if o is not None}
        z_span = extraction.provenance.get("redshift")
        if (z_named := _sentence_candidate(item, identity, z_span)) is not None:
            z_owner = z_named
            owned.add(z_named)

        part = record_actions(
            view,
            target,
            instrument_map=instrument_map,
            bandpass_instrument_map=bandpass_instrument_map,
            default_instrument_id=default_instrument_id,
            group_ids=group_ids,
        )
        disowned = _disowned(
            item,
            identity,
            [*(p.obj_id for p in part.photometry), *(c.id for c in part.candidate_sources)],
        )
        disowned_any |= disowned
        # A candidate the circulars call unrelated ("SN 2025absf is not the
        # optical counterpart to GRB 251026B", GCN 42519) takes none of the
        # event's detections, though it be the only one the circular names.
        if single in disowned or single in unrelated:
            single = None

        if (
            attribution.about is not None
            and attribution.about not in disowned
            and not all(withdrawn.takes(f, attribution.about) for f in _FIELDS)
        ):
            note_candidate(attribution.about)

        # Whether every row of the circular written to the event can be the
        # sole candidate's (see `_sole_candidates_row`).
        sole, wrote_event = single is not None, False
        for point in part.photometry:
            # A row naming the event by another of its names is the event's,
            # not a candidate of its own beside it.
            oid = identity.named(point.obj_id)
            owned.add(oid)
            if withdrawn.takes("photometry", oid):
                skipped_reasons.append("retraction")
                continue
            index = _row_index(point)
            span = view.provenance.get(f"photometry[{index}]") if index is not None else None
            if oid in disowned or (
                oid == target and _names_only(item, identity, span, disowned, reach=False)
            ):
                skipped_reasons.append("disowned candidate")
                continue
            if kind(oid) == "optical":
                note_candidate(oid)
            if single is not None and oid == event_id:
                source_row = view.photometry[index] if index is not None else None
                sole = sole and _sole_candidates_row(item, identity, single, source_row, span)
                wrote_event = True
            photometry.append(point if oid == point.obj_id else replace(point, obj_id=oid))
        if sole and wrote_event and single is not None:
            sole_candidates[item.circular_id] = single
        # Where a row naming an object carries the coordinates the circular's
        # localization gives, they are that object's: GCN 40421's only
        # coordinates are a ZTF table row's, and they placed IceCube-250506A.
        loc_row: str | None = None
        for candidate in part.candidate_sources:
            cid = identity.named(candidate.id)
            owned.add(cid)
            if (
                loc is not None
                and loc.ra is not None
                and loc.dec is not None
                and candidate.ra is not None
                and candidate.dec is not None
                and _separation_arcsec(loc.ra, loc.dec, candidate.ra, candidate.dec)
                <= _SAME_COORDINATES_ARCSEC
            ):
                loc_row = loc_row or cid
            if withdrawn.takes("position", cid) or cid in disowned:
                continue
            # A row's own position is where the object it names was measured.
            pos = _position(item, candidate.ra, candidate.dec, None, transient=True)
            if cid == event_id:
                if pos is not None:
                    event_positions.append(pos)
                continue
            note_candidate(cid)
            if pos is not None:
                candidate_positions.setdefault(cid, []).append(pos)
        if loc_row is not None:
            loc_owner = None if loc_row == event_id else loc_row
        skipped_reasons.extend(part.skipped_reasons)

        prefix = f"{attribution.about}: " if attribution.about is not None else ""
        comments.extend(prefix + c for c in part.comments)
        if attribution.multi and unattributed and (gw_event or neutrino_event):
            alert = "GW candidate" if gw_event else "neutrino alert"
            comments.append(
                f"GCN {item.circular_id} is about the {alert} {event_id}; {unattributed} "
                f"photometry row(s) tied to no candidate were not posted."
            )
        elif attribution.multi and unattributed:
            comments.append(
                f"GCN {item.circular_id} reports several candidates; {unattributed} "
                f"photometry row(s) naming none of them were not posted."
            )

        loc_span = extraction.provenance.get("localization")
        # An X-ray source's position is never its optical candidate's (see
        # _x_ray_position). It is the event's when the event is a burst or an
        # X-ray transient, whose X-ray afterglow it is; a neutrino's field holds
        # X-ray sources of its own (GCN 44042's, on the quasar AT2026fpm).
        x_ray = loc_owner is not None and _x_ray_position(item, loc_span, error)
        if x_ray:
            loc_owner = None
        event_owns = not attribution.multi and (not x_ray or _x_ray_afterglow_of(event_id))
        if (
            loc is not None
            and not withdrawn.takes("position", loc_owner or event_id)
            and loc_owner not in disowned
            and not _names_only(item, identity, loc_span, disowned, reach=True)
        ):
            pos = _position(item, loc.ra, loc.dec, error, loc_span, transient=loc_owner is not None)
            if pos is not None and loc_owner is not None:
                if pos.precise:
                    note_candidate(loc_owner)
                    candidate_positions.setdefault(loc_owner, []).append(pos)
            elif pos is not None and event_owns:
                reported = None if x_ray else _paragraph_candidate(item, identity, loc_span)
                event_positions.append(replace(pos, names=reported))
                # Coordinates a paragraph gives for the one candidate it names
                # are that candidate's too, whatever the circular is about: GCN
                # 43514 ("GRB 260125A: GOTO candidate optical counterpart")
                # places GOTO26acv / AT 2026bjf, which GCN 43518 then observes.
                # Sitting on the event's position, the candidate folds into it
                # below; anywhere else it is a source of its own. Set out under
                # the paragraph introducing the candidate ("... lying on the
                # 20th percentile contour of the GBM localisation map at
                # coordinates:"), they are its astrometry, whatever region the
                # introduction says it lies in.
                near, introduced = (
                    (None, False) if x_ray else _candidate_near(item, identity, loc_span)
                )
                if introduced and error is None:
                    quantum = coordinate_quantum_deg(
                        pos.ra, pos.dec, loc_span.snippet if loc_span else None
                    )
                    pos = replace(pos, effective=max(_UNSTATED_COUNTERPART_ERROR_DEG, quantum))
                if near is not None and near not in disowned and pos.refined:
                    credited.append((near, pos))

        # A candidate the circular reports on, placed by name in its text but by
        # nothing it extracted: only candidates this circular gives something
        # to, so a name merely listed with coordinates makes no source.
        unplaced = {
            cid
            for cid in owned - {event_id}
            if not any(p.order == -item.index for p in candidate_positions.get(cid, []))
        }
        if unplaced:
            for cid, (ra, dec, span) in _named_positions(item, identity).items():
                if cid not in unplaced or cid in disowned or withdrawn.takes("position", cid):
                    continue
                pos = _position(item, ra, dec, None, span, transient=True)
                if pos is not None and pos.precise:
                    note_candidate(cid)
                    candidate_positions.setdefault(cid, []).append(pos)

        if part.redshift is not None and part.redshift[0] in ruled_out:
            log.info(
                "aggregate_redshift_ruled_out",
                circular_id=item.circular_id,
                redshift=part.redshift[0],
            )
        elif part.redshift is not None and (
            z_owner in disowned or _names_only(item, identity, z_span, disowned, reach=True)
        ):
            log.info(
                "aggregate_redshift_disowned",
                circular_id=item.circular_id,
                redshift=part.redshift[0],
            )
        elif part.redshift is not None and not withdrawn.takes("redshift", z_owner or event_id):
            headline = subject_redshift(str(item.record.get("subject") or ""))
            rank = _redshift_rank(
                extraction.redshift,
                announced=headline is not None and same_redshift(headline, part.redshift[0]),
                circular_id=item.circular_id,
            )
            if z_owner is not None and z_owner != event_id:
                note_candidate(z_owner)
                candidate_redshifts.setdefault(z_owner, []).append((rank, part.redshift))
            elif not attribution.multi:
                event_redshifts.append((rank, part.redshift))

    comments.extend(_retraction_comment(r) for r in retractions)
    retracted_ids = _retracted_ids(retractions, owners, event_id)

    # A candidate the circulars call the event's afterglow or optical counterpart
    # outright ("the optical afterglow GOTO25fzq", GCN 41431) is the event, so
    # where it was measured places the event too. Placed by GCN 41406's table,
    # GOTO25fzq otherwise stays a source of its own 4 arcsec from GRB 250818B's
    # X-ray position, too far for the same-position fold, and the afterglow's
    # light curve and redshift go to it instead of the burst. A GW candidate
    # or a neutrino alert has no source to take them.
    named = set() if identity.orphan else _named_counterparts(kept, identity)
    named -= unrelated
    afterglows: set[str] = set()
    if event_id is not None and not sourceless_event:
        afterglows = {cid for cid in named if cid in candidate_positions}
        for cid in sorted(afterglows):
            event_positions.extend(candidate_positions[cid])

    # ---- the event's own source ----
    source: SourceUpsert | None = None
    best_event: _Position | None = None
    if gw_event:
        # Every position a GW circular quotes is something else's: a satellite's
        # pointing (GCN 41443), a telescope's field, an IceCube track (GCN 39198),
        # a galaxy, a trigger inside the sky map. Its counterpart candidates
        # still become sources under their own names.
        comments.append(
            f"{event_id} is a gravitational-wave candidate, localized by a sky map; "
            f"no source created at a circular's coordinates."
        )
    elif neutrino_event:
        # A neutrino track is localized to a degree or more; the point
        # positions its circulars quote are catalogued sources and candidates
        # in that region. In 7,559 circulars from GCN 39000 on, every
        # IceCube-* source created at one sat on such an object: a 1RXS X-ray
        # source (GCN 40130), 4FGL J1606.5+2717 (GCN 40242), the AGN
        # ZTF23aabbszx (GCN 40421), FL16Y J0402.5+2615 (GCN 45310). Its
        # candidates still become sources under their own names.
        comments.append(
            f"{event_id} is a neutrino alert, localized to a region; "
            f"no source created at a circular's coordinates."
        )
    elif event_positions:
        event_positions = _with_restated_errors(event_positions)
        best_event = _best_position(event_positions)
        if not best_event.precise:
            # A region, not a counterpart; it still localizes the event.
            region = best_event.error if best_event.error is not None else best_event.effective
            comments.append(
                f"Position is an error region ({region:.3f} deg), not a counterpart; "
                f"no source created."
            )
        elif event_id is not None and lacks_letter(event_id):
            # GCN 42544's "EP251102.890" alert label read as "EP251102": a source
            # under it stays a duplicate of EP251102a, which the circulars citing
            # 42544 give its detection and position to.
            comments.append(f"Source {event_id} not created: an EP name without its letter.")
        elif event_id is not None:
            source = _source_at(event_id, event_positions, group_ids)
    elif event_id is not None and event_id not in retracted_ids:
        comments.append(
            f"Source {event_id} not created: none of the gathered circulars gives "
            f"the event's own RA/Dec."
        )

    # ---- one source per candidate with a position of its own ----
    # A candidate with no position here that a kept circular names with the
    # event before the colon of its subject ("EP261015a/SN 2026ahoa: ...") or
    # calls the event's afterglow or optical counterpart ("the optical afterglow
    # GOTO25fzq", GCN 41431) is the event's counterpart: its redshift and light
    # curve go to the event's source rather than waiting for a position. With
    # no event source here, the consumer sends them to the one the event
    # already has, if it has one and they have none of their own, unless the
    # event is a GW candidate or a neutrino alert, which take none. A candidate
    # that has a position of its own here is its own source unless it is found
    # on the event's (below) or the circulars call it the afterglow (above);
    # none a circular declares unrelated is tied.
    tied = (_joined_in_subject(kept, identity) | named) - unrelated
    # A candidate tied to the event joins it already, folded here or routed to
    # its source by the consumer; a position lent from the event's circular
    # would only let the gather's astrometric scatter split one object in two:
    # GCN 46139 puts GRB 261029A 7.5 arcsec from GCN 46073's AT2026ahaw. Nor
    # does a lent position outrank one a circular states for the candidate
    # itself: equally good, the gather's order would pick between them, and the
    # event's coordinates could carry the candidate onto the event.
    placed_itself = {cid for cid, positions in candidate_positions.items() if positions}
    for cid, pos in credited:
        if cid not in tied and cid not in placed_itself:
            note_candidate(cid)
            candidate_positions.setdefault(cid, []).append(pos)
    tied_folded: set[str] = set()
    afterglow_folded: set[str] = set()
    counterparts: list[str] = []
    candidates: list[SourceUpsert] = []
    for cid in candidate_order:
        if cid in afterglows and source is not None:
            afterglow_folded.add(cid)
            continue
        options = candidate_positions.get(cid)
        if not options:
            if cid in tied and source is not None:
                tied_folded.add(cid)
                continue
            if cid in tied and not sourceless_event:
                counterparts.append(cid)
            comments.append(f"Candidate {cid} not created: no position in the gathered circulars.")
            continue
        candidates.append(_source_at(cid, options, group_ids))

    # One transient that two circulars list under different names, a survey's
    # in one table and the TNS one in another, is one candidate: GCN 42677's
    # ZTF25aceekwp is GCN 42722's AT 2025adhu, 0.17 arcsec away.
    same = _same_transients(candidates)
    if same:
        for name, host in same.items():
            candidate_positions[host].extend(candidate_positions.pop(name, []))
            if name in candidate_redshifts:
                candidate_redshifts.setdefault(host, []).extend(candidate_redshifts.pop(name))
            if name in named:
                named.add(host)
            comments.append(f"{name} sits on {host}'s position; posted as {host}.")
        candidates = [
            _source_at(c.id, candidate_positions[c.id], group_ids)
            for c in candidates
            if c.id not in same
        ]
        photometry = [
            replace(p, obj_id=same[p.obj_id]) if p.obj_id in same else p for p in photometry
        ]

    # A candidate on the event's position is the event's counterpart under its
    # survey or TNS name, not a second object: one source, not two at the same
    # place. Its light curve and redshift go to the event. Where the event sits
    # is its position here, else where SkyPortal already holds it: after a
    # restart GCN 44160's gather places AT2026fgk 1.65 arcsec from the source
    # GRB260310A has, and none of its circulars places the burst. An event that
    # gets no source here gets none from SkyPortal either: a neutrino source an
    # earlier run made sits on some object in the track (IceCube-250207A's on
    # the supernova ZTF25aafgnar, GCN 39288), and so may one under a letterless
    # EP name.
    anchor = _event_anchor(
        source,
        identity,
        held,
        sourceless_event
        or (event_id is not None and lacks_letter(event_id))
        or event_id in retracted_ids,
    )
    # The candidate the circular placing the event here reports at its position.
    reported_at = best_event.names if source is not None and best_event is not None else None
    on_position: set[str] = set()
    by_name: set[str] = set()
    if anchor is not None:
        ra, dec, anchor_error = anchor
        for c in candidates:
            if c.ra is None or c.dec is None or c.id in unrelated:
                continue
            if source is None and held is not None and held(c.id) is not None:
                # It has a source of its own already (GRB 261201A's AT2026alij).
                continue
            apart = _separation_arcsec(ra, dec, c.ra, c.dec)
            if apart <= SAME_OBJECT_ARCSEC:
                on_position.add(c.id)
            elif (c.id in named or c.id == reported_at) and apart <= (
                anchor_error + (c.position_error or 0.0)
            ) * 3600.0:
                # Named as the event's counterpart, or reported at the event's
                # position by the circular placing it, and within both errors:
                # GCN 42398's "optical afterglow (GCN 42387)" GOTO25ixt sits 9.3
                # arcsec from the 20-arcsec EP-FXT position. Its own astrometry
                # places the event.
                by_name.add(c.id)
    if source is not None and by_name:
        source = _source_at(
            source.id,
            [*event_positions, *(p for cid in sorted(by_name) for p in candidate_positions[cid])],
            group_ids,
        )
    folded = on_position | by_name | tied_folded | afterglow_folded
    aliases = identity.aliases
    if folded and event_id is not None:
        candidates = [c for c in candidates if c.id not in folded]
        photometry = [replace(p, obj_id=event_id) if p.obj_id in folded else p for p in photometry]
        for cid in sorted(folded):
            event_redshifts.extend(candidate_redshifts.pop(cid, []))
        # The other names of a folded candidate are the event's too.
        names = folded | {name for name, host in same.items() if host in folded}
        aliases = (*aliases, *(c for c in sorted(names) if c not in aliases))
    if on_position:
        comments.append(
            f"{', '.join(sorted(on_position))} sits on {event_id}'s position; posted as {event_id}."
        )
    if by_name:
        comments.append(
            f"{', '.join(sorted(by_name))} is named as {event_id}'s counterpart and agrees "
            f"with its position; posted as {event_id}."
        )
    if tied_folded:
        comments.append(
            f"{', '.join(sorted(tied_folded))} is named as {event_id}'s counterpart "
            f"and has no position of its own here; posted as {event_id}."
        )
    if afterglow_folded:
        comments.append(
            f"{', '.join(sorted(afterglow_folded))} is called {event_id}'s afterglow "
            f"or optical counterpart; posted as {event_id}, its position among the event's."
        )

    # A later circular routinely improves on the discovery circular's guess, so
    # take the best redshift rather than the first, and of equally good ones
    # the newest (see `_redshift_rank`).
    redshift = None
    if event_redshifts:
        redshift = _best_redshift(event_redshifts, seed)
    candidate_z = tuple(
        (cid, *_best_redshift(options, seed)) for cid, options in candidate_redshifts.items()
    )

    # Dedup photometry (idempotent re-runs; overlapping reports).
    seen: set[tuple[Any, ...]] = set()
    deduped: list[PhotometryPoint] = []
    for point in photometry:
        key = _dedup_key(point)
        if key not in seen:
            seen.add(key)
            deduped.append(point)

    return SkyPortalActions(
        source=source,
        photometry=deduped,
        redshift=redshift,
        comments=_unique(comments),
        skipped_rows=len(skipped_reasons),
        skipped_reasons=tuple(skipped_reasons),
        candidate_sources=tuple(candidates),
        source_aliases=aliases,
        candidate_aliases=tuple(sorted((n, h) for n, h in same.items() if h not in folded)),
        candidate_redshifts=candidate_z,
        event_counterparts=tuple(counterparts),
        sole_candidates=tuple(sole_candidates.items()) if source is None else (),
        extractions=tuple(d.extraction for d in kept),
        retracted_ids=retracted_ids,
        unrelated_candidates=tuple(sorted((unrelated | disowned_any) - set(aliases))),
    )


# ---- the consumer's view across circulars ----------------------------------


def resolve_aliases(
    actions: SkyPortalActions,
    *,
    known: Mapping[str, str] | None = None,
    exists: Callable[[str], bool] | None = None,
) -> SkyPortalActions:
    """Write the event, and each candidate, under the id it already has.

    One circular names an event "GRB 261221A / EP261221a" while the ones before
    it said only "EP261221a"; the canonical id for the first is the GRB name,
    but the source is already EP261221a. Posting under the GRB name would split
    the event in two. `known` maps each id posted earlier in the run to the id
    it was posted under, in the order they were posted; `exists(obj_id)` asks
    SkyPortal.

    The run's own memory decides first: the id the event was first posted
    under stays its id, even when SkyPortal also holds another of its names
    (an old duplicate). Only an event the run has not posted yet is looked up,
    alias by alias in priority order. A candidate the run already posted under
    another id (folded into the event) is not created again: its points and
    redshift go to that id.
    """
    known = known or {}
    actions = _resolve_event_id(actions, known, exists)
    return _remap_candidates(actions, known, exists)


def _resolve_event_id(
    actions: SkyPortalActions, known: Mapping[str, str], exists: Callable[[str], bool] | None
) -> SkyPortalActions:
    aliases = list(actions.source_aliases)
    if not aliases:
        return actions
    remembered = [a for a in aliases if a in known]
    # A counterpart folded into the event may have been posted as a candidate of
    # its own before the circulars called it the afterglow: GOTO25fzq at GCN
    # 41406, GRB 250818B from 41407. That source is the candidate's, so a trigger
    # name the run posted the event under goes first.
    remembered = [a for a in remembered if kind(a) == "event"] or remembered
    if remembered:
        # A trigger name the run posted outranks a counterpart's: GCN 42387
        # posts GOTO25ixt as a candidate before GCN 42388 creates EP251023a,
        # and once GCN 42398 names GOTO25ixt the burst's afterglow, writing the
        # event under the survey name would strand the EP source it already has.
        order = {alias: i for i, alias in enumerate(known)}
        target = known[min(remembered, key=lambda a: (kind(known[a]) == "optical", order[a]))]
    elif len(aliases) >= 2 and exists is not None:
        target = next((a for a in sorted(aliases, key=alias_priority) if exists(a)), aliases[0])
    else:
        return actions
    if target == aliases[0]:
        return actions
    log.info("source_alias_resolved", canonical=aliases[0], existing=target)
    return rekey_actions(actions, target)


def _event_id_of(actions: SkyPortalActions) -> str | None:
    if actions.source is not None:
        return actions.source.id
    return actions.source_aliases[0] if actions.source_aliases else None


def _remap_candidates(
    actions: SkyPortalActions, known: Mapping[str, str], exists: Callable[[str], bool] | None
) -> SkyPortalActions:
    event_id = _event_id_of(actions)
    ids = {c.id for c in actions.candidate_sources}
    ids |= {cid for cid, _, _ in actions.candidate_redshifts}
    ids |= {p.obj_id for p in actions.photometry}
    ids |= set(actions.retracted_ids)
    remap = {i: known[i] for i in ids if i != event_id and known.get(i, i) != i}
    held = _held_under_another_name(actions, known, exists, set(remap) | {event_id})
    remap, held = _kept_apart(actions, remap, event_id), _kept_apart(actions, held, event_id)
    if not remap and not held:
        return actions
    log.info("candidate_alias_resolved", remap={**remap, **held})
    actions = _write_under(actions, {**remap, **held}, event_id)
    # The name it now goes by is remembered as well (see remember_aliases).
    return replace(actions, candidate_aliases=(*actions.candidate_aliases, *held.items()))


def _held_under_another_name(
    actions: SkyPortalActions,
    known: Mapping[str, str],
    exists: Callable[[str], bool] | None,
    skip: Collection[str | None],
) -> dict[str, str]:
    """Each candidate SkyPortal holds under another of its names, mapped to that name.

    GCN 42677 posted ZTF25aceekwp; GCN 42722's gather finds it again as AT
    2025adhu, and creating that would make one transient two sources. A
    candidate already written under its own id keeps it.
    """
    others: dict[str, list[str]] = {}
    for name, cid in actions.candidate_aliases:
        if cid not in skip:
            others.setdefault(cid, []).append(name)
    posted = set(known.values())
    held: dict[str, str] = {}
    for cid, names in others.items():
        if cid in known or cid in posted or (exists is not None and exists(cid)):
            continue
        target = next((known[n] for n in names if n in known), None)
        if target is None and exists is not None:
            target = next((n for n in sorted(names, key=alias_priority) if exists(n)), None)
        if target is not None and target != cid:
            held[cid] = target
    return held


def _kept_apart(
    actions: SkyPortalActions, remap: Mapping[str, str], event_id: str | None
) -> dict[str, str]:
    """`remap` without the candidates the circulars disown or declare unrelated
    mapped onto the event (see `SkyPortalActions.unrelated_candidates`)."""
    apart = set(actions.unrelated_candidates)
    event_names = {event_id, *actions.source_aliases}
    kept = {c: t for c, t in remap.items() if not (c in apart and t in event_names)}
    if len(kept) < len(remap):
        log.info(
            "unrelated_candidate_kept_apart", event_id=event_id, ids=sorted(set(remap) - set(kept))
        )
    return kept


def _write_under(
    actions: SkyPortalActions, remap: Mapping[str, str], event_id: str | None
) -> SkyPortalActions:
    """The actions with each candidate in `remap` written under the id it maps
    to; never a candidate the circulars keep apart from the event under the
    event's id, nor its redshift as the event's."""
    remap = _kept_apart(actions, remap, event_id)
    redshift = actions.redshift
    candidate_z: list[tuple[str, float, float | None]] = []
    for cid, z, z_err in actions.candidate_redshifts:
        target = remap.get(cid, cid)
        if target == event_id:
            # The event's own redshift, if it has one, is kept.
            redshift = redshift or (z, z_err)
        else:
            candidate_z.append((target, z, z_err))
    return replace(
        actions,
        candidate_sources=tuple(c for c in actions.candidate_sources if c.id not in remap),
        photometry=[
            replace(p, obj_id=remap[p.obj_id]) if p.obj_id in remap else p
            for p in actions.photometry
        ],
        redshift=redshift,
        candidate_redshifts=tuple(candidate_z),
        candidate_aliases=tuple((n, remap.get(c, c)) for n, c in actions.candidate_aliases),
        retracted_ids=remap_ids(actions.retracted_ids, remap),
    )


def mark_existing_targets(
    actions: SkyPortalActions,
    *,
    known: Mapping[str, str] | None = None,
    exists: Callable[[str], bool] | None = None,
) -> SkyPortalActions:
    """Let photometry and redshifts go to ids that need no source created here.

    A follow-up circular often carries no usable position (GCN 46419: a GTC
    redshift citing only a 0.26-degree LAT box), yet its event's source was
    placed by an earlier circular. Each id written to without an upsert here
    becomes a write target when the run posted it already or SkyPortal has it.
    """
    actions = _route_counterparts(actions, known or {}, exists)
    actions = _route_to_sole_candidates(actions, known or {}, exists)
    planned = {s.id for s in (actions.source, *actions.candidate_sources) if s is not None}
    wanted: list[str] = []
    event_id = _event_id_of(actions)
    if actions.redshift is not None and actions.source is None and event_id is not None:
        wanted.append(event_id)
    wanted.extend(p.obj_id for p in actions.photometry)
    wanted.extend(cid for cid, _, _ in actions.candidate_redshifts)
    posted = set((known or {}).values())
    existing: list[str] = []
    for obj_id in wanted:
        if obj_id in planned or obj_id in existing or not is_designation(obj_id):
            continue
        if obj_id in posted or (exists is not None and exists(obj_id)):
            existing.append(obj_id)
    if not existing:
        return actions
    return replace(actions, existing_targets=(*actions.existing_targets, *existing))


def _route_counterparts(
    actions: SkyPortalActions, known: Mapping[str, str], exists: Callable[[str], bool] | None
) -> SkyPortalActions:
    """Write the event's positionless counterpart to the source the event already has.

    GCN 44000 ("GRB 260310A / AT2026fgk: further CAHA 1.23m ...") gathers a
    position for neither; GRB260310A was placed by an earlier circular, but
    AT2026fgk never got a source, so after a restart, with no memory of the
    earlier fold, its points went nowhere. A counterpart with a source of its
    own (GRB 261201A's disputed AT2026alij) keeps it, and so do the other names
    of that object.
    """
    event_id = _event_id_of(actions)
    if not actions.event_counterparts or event_id is None:
        return actions
    posted = set(known.values())
    planned = {s.id for s in (actions.source, *actions.candidate_sources) if s is not None}

    def has_source(obj_id: str) -> bool:
        return obj_id in planned or obj_id in posted or (exists is not None and exists(obj_id))

    if any(has_source(c) for c in actions.event_counterparts) or not has_source(event_id):
        return actions
    remap = {c: event_id for c in actions.event_counterparts}
    log.info("counterpart_routed_to_event", remap=remap)
    return _write_under(actions, remap, event_id)


def _route_to_sole_candidates(
    actions: SkyPortalActions, known: Mapping[str, str], exists: Callable[[str], bool] | None
) -> SkyPortalActions:
    """Write an event circular's points to the one candidate it names, when only
    the candidate has a source to hold them.

    GCN 41655 ("EP250827b: Liverpool Telescope observations") clearly detects
    "a source consistent with AT 2025wkm" at r' = 19.97; EP250827b has only a
    2.4-arcmin WXT region, so the point waited for a source that never came,
    while AT2025wkm had one. An event SkyPortal holds keeps its circulars'
    points: a gather that places the candidate but not the event (GCN 44160,
    radio rows of GRB 260310A naming AT2026fgk) must not move them off it.
    """
    event_id = _event_id_of(actions)
    if not actions.sole_candidates or event_id is None or actions.source is not None:
        return actions
    posted = set(known.values())
    planned = {c.id for c in actions.candidate_sources}

    def has_source(obj_id: str) -> bool:
        return obj_id in planned or obj_id in posted or (exists is not None and exists(obj_id))

    if has_source(event_id):
        return actions
    route = {cid: known.get(c, c) for cid, c in actions.sole_candidates}
    route = {cid: c for cid, c in route.items() if c != event_id and has_source(c)}
    if not route:
        return actions

    def target(point: PhotometryPoint) -> str | None:
        circular = point.altdata.get("circex_circular_id")
        if point.obj_id != event_id or not isinstance(circular, int):
            return None
        return route.get(circular)

    log.info("event_points_routed_to_sole_candidate", route=route)
    return replace(
        actions,
        photometry=[
            replace(p, obj_id=t) if (t := target(p)) is not None else p for p in actions.photometry
        ],
    )


def remember_aliases(known: MutableMapping[str, str], actions: SkyPortalActions) -> None:
    """Record every id the actions wrote to, and the id each alias was written under.

    The event's aliases map to its source's id; a candidate source, and an id
    written to because it already existed, map to themselves, and a
    candidate's other names to the id it was written as. A candidate an
    earlier circular folded into the event and these circulars disown or
    declare unrelated is no name of the event any more (GCN 42519's SN
    2025absf, see `SkyPortalActions.unrelated_candidates`).
    """
    if actions.source is not None:
        for alias in (actions.source.id, *actions.source_aliases):
            known.setdefault(alias, actions.source.id)
    event_names = {
        *actions.source_aliases,
        *(known[a] for a in actions.source_aliases if a in known),
    }
    if actions.source is not None:
        event_names.add(actions.source.id)
    apart = set(actions.unrelated_candidates)
    apart |= {name for name, cid in actions.candidate_aliases if cid in apart}
    for name in apart:
        if name not in event_names and known.get(name) in event_names:
            del known[name]
    written = (*(c.id for c in actions.candidate_sources), *actions.existing_targets)
    for obj_id in written:
        known.setdefault(obj_id, obj_id)
    for name, obj_id in actions.candidate_aliases:
        if obj_id in written:
            known.setdefault(name, obj_id)


@dataclass(frozen=True)
class Placement:
    """Where SkyPortal holds a source, as far as the consumer knows."""

    ra: float | None
    dec: float | None
    # How far off that position may be [deg]; None when nothing says.
    error: float | None


# Where a source SkyPortal holds sits when nothing says: held, but where and
# how well placed is unknown.
UNKNOWN_PLACEMENT = Placement(ra=None, dec=None, error=None)


def _degrees(value: Any) -> float | None:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def placement_of(record: Mapping[str, Any]) -> Placement:
    """A source's placement from SkyPortal's record of it (GET /sources/{id}).

    Its ra_err/dec_err are the error circex sent with the position, the
    larger standing for both; an object created otherwise may have none, and
    then nothing says how good its position is.
    """
    errors = [
        e for e in map(_degrees, (record.get("ra_err"), record.get("dec_err"))) if e is not None
    ]
    return Placement(
        ra=_degrees(record.get("ra")),
        dec=_degrees(record.get("dec")),
        error=max(errors) if errors and min(errors) > 0 else None,
    )


# SkyPortal's record of a source (GET /sources/{id}: at least ra, dec, ra_err,
# dec_err), or None when it holds none under that id.
StoredLookup = Callable[[str], Mapping[str, Any] | None]
# Where SkyPortal holds the source under an id (UNKNOWN_PLACEMENT when it holds
# one but nothing says where), or None when it holds none.
HeldLookup = Callable[[str], Placement | None]


def held_in(stored: StoredLookup) -> HeldLookup:
    """A HeldLookup reading SkyPortal's own record of each source."""

    def held(obj_id: str) -> Placement | None:
        record = stored(obj_id)
        return placement_of(record) if record is not None else None

    return held


def locate_sources(
    actions: SkyPortalActions,
    *,
    stored: StoredLookup | None = None,
    exists: Callable[[str], bool] | None = None,
    placed: Mapping[str, Placement] | None = None,
) -> tuple[dict[str, Placement], set[str]]:
    """Where each source the actions upsert sits, and which SkyPortal lacks.

    SkyPortal's own record decides when there is one to ask: it holds the
    position and error any run, or any restart, last gave the source, and
    whether a move went through. Otherwise the run's memory decides, then a
    bare "it exists", which says nothing about where.
    """
    sitting: dict[str, Placement] = {}
    absent: set[str] = set()
    for upsert in (actions.source, *actions.candidate_sources):
        if upsert is None:
            continue
        if stored is not None:
            held = stored(upsert.id)
            if held is None:
                absent.add(upsert.id)
            else:
                sitting[upsert.id] = placement_of(held)
        elif placed is not None and upsert.id in placed:
            sitting[upsert.id] = placed[upsert.id]
        elif exists is not None:
            if exists(upsert.id):
                sitting[upsert.id] = UNKNOWN_PLACEMENT
            else:
                absent.add(upsert.id)
    return sitting, absent


# How far apart two positions of one object may lie, in multiples of their two
# errors added, plus SAME_OBJECT_ARCSEC of astrometric offsets. Counterpart
# positions agree within their errors. An X-ray position is quoted at 90%
# confidence and onboard ones overshoot it routinely: GCN 40014's 45-arcsec
# SVOM/MXT position lies 93 arcsec from the VT afterglow of GCN 40015, and GCN
# 41234's 3.7-arcsec XRT one 7.8 arcsec from GCN 41242's.
_COUNTERPART_REACH = 1.0
_COARSE_REACH = 3.0


def _agree(a: tuple[float, float, float], b: tuple[float, float, float]) -> bool:
    """Whether two (ra, dec, error) positions can be one object's."""
    coarser = max(a[2], b[2])
    reach = _COUNTERPART_REACH if coarser <= OPTICAL_GRADE_ERROR_DEG else _COARSE_REACH
    apart = _separation_arcsec(a[0], a[1], b[0], b[1])
    return apart <= reach * (a[2] + b[2]) * 3600.0 + SAME_OBJECT_ARCSEC


def _moves_onto(where: Placement, upsert: SourceUpsert) -> bool:
    """Whether `upsert`'s position should replace the one the source sits at."""
    new = upsert.position_error
    if where.ra is None or where.dec is None or where.error is None:
        # Held where, or how well, nothing says: perhaps on its counterpart.
        return False
    if new is None or upsert.ra is None or upsert.dec is None or not new < where.error:
        return False
    if where.error >= MAX_SOURCE_POSITION_ERROR_DEG:
        # An error at the ceiling is the stand-in for one no circular stated
        # (see _position): a rank, which says nothing about where the
        # transient lies, so it bounds no better position. GCN 39043's minor
        # planet and GCN 39648's GECAM localization centre placed sources
        # that GCN 39056's and GCN 39649's XRT positions must move.
        return True
    current = (where.ra, where.dec, where.error)
    proposed = (upsert.ra, upsert.dec, new)
    if _agree(current, proposed):
        return True
    # Strictly better and somewhere else: one of the two is wrong, and the
    # source stays where it is unless the new position wins on the evidence.
    # An error no circular stated is a stand-in, too weak to overturn a
    # position it contradicts: GCN 40839's, with none, is 11 arcsec off the
    # 1.9-arcsec XRT one, and GCN 42251's 20 arcsec off the VT afterglow.
    # Nor does a position win that another gathered circular contradicts by
    # putting the object where it sits (GCN 40839's again, against GCN 40825's
    # XRT position). Otherwise the position in place is the one nothing backs:
    # GCN 40577's candidate, which GCN 40578 found to be a minor planet, gave
    # way to GCN 40588's NIR afterglow, and GCN 40361's X-ray source on a known
    # quasar to GCN 40378's fading one.
    backing = [w for w in upsert.witnesses if _agree(w, current) and not _agree(w, proposed)]
    if not upsert.error_stated or backing:
        log.info(
            "position_move_refused",
            obj_id=upsert.id,
            separation_arcsec=round(_separation_arcsec(*current[:2], *proposed[:2]), 2),
            error_arcsec=round(where.error * 3600.0, 3),
            new_error_arcsec=round(new * 3600.0, 3),
            new_error_stated=upsert.error_stated,
            backed_by=len(backing),
        )
        return False
    return True


def gate_position_moves(
    actions: SkyPortalActions,
    sitting: Mapping[str, Placement],
    absent: Collection[str] = (),
) -> SkyPortalActions:
    """Move a source only onto a strictly better position of the same object.

    `sitting` says where each source SkyPortal already holds sits: its stored
    record, where this run put it, or UNKNOWN_PLACEMENT. `absent` names those
    it does not hold; their upserts create them in place, so nothing moves. A
    source in neither is one nothing is known about: it may exist anywhere, so
    only a counterpart-grade position (`refined` as the aggregate set it) moves
    it, since an X-ray centroid could take it off a counterpart it sits on.

    A held source moves only onto a position with a strictly smaller error.
    Every circular of an event re-aggregates its own gather, and two of them
    can pick different, equally good positions; the source never trades
    places between them. With no error stored for it, nothing says the new
    position is better, and it stays put. A better position that agrees with
    the one in place within their errors refines it (see _agree); one that
    disagrees would relocate the source, and does only on the evidence (see
    _moves_onto). The same rules hold after a restart, since SkyPortal keeps
    the error sent with each position.

    Upserts of held sources are marked `exists`, so they send no position.
    """

    def gated(upsert: SourceUpsert) -> SourceUpsert:
        if upsert.id in absent:
            moves, exists = False, False
        elif (where := sitting.get(upsert.id)) is not None:
            moves, exists = _moves_onto(where, upsert), True
        else:
            return upsert
        return replace(upsert, refined=moves, exists=exists)

    return replace(
        actions,
        source=gated(actions.source) if actions.source is not None else None,
        candidate_sources=tuple(gated(c) for c in actions.candidate_sources),
    )


def remember_positions(placed: MutableMapping[str, Placement], actions: SkyPortalActions) -> None:
    """Record where each posted source now sits.

    A source its upsert creates sits where the upsert put it, and one a
    refined position moves sits at the new one. An upsert of a source
    SkyPortal already held changes nothing there, so nothing here either: if
    the run does not know where it sits, it stays unknown. A source nothing
    was known about is taken to sit where its upsert put it, as it would if
    the upsert created it.
    """
    for upsert in (actions.source, *actions.candidate_sources):
        if upsert is None or upsert.position_error is None:
            continue
        if upsert.refined or not upsert.exists:
            placed[upsert.id] = Placement(upsert.ra, upsert.dec, upsert.position_error)
