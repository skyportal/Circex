"""Process one incoming circular into SkyPortal — the per-message pipeline.

For each circular: reconstruct its event via the cross-reference graph, aggregate
position + light curve, and post *idempotently* — a session-level `seen` set (and,
live, the source's existing photometry) means re-seeing an event never re-posts a
point. So the same handler is safe to run on every circular as it streams in.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from typing import Any

from circex.bot import aggregate_event
from circex.bot.aggregate import (
    UNKNOWN_PLACEMENT,
    HeldLookup,
    Placement,
    StoredLookup,
    gate_position_moves,
    gather_by_xref,
    held_in,
    locate_sources,
    mark_existing_targets,
    remember_aliases,
    remember_positions,
    resolve_aliases,
)
from circex.bot.poster import SkyPortalPoster
from circex.bot.skyportal_map import MAX_SOURCE_POSITION_ERROR_DEG
from circex.extract.protocol import Extractor


@dataclass
class ProcessResult:
    circular_id: int
    obj_id: str | None
    photometry_posted: int
    photometry_skipped: int  # idempotent skips (already posted)
    status: str  # posted | retracted | nothing-postable


# A photometry point is "already present" if the source already has the same
# kind of point in the same filter within _DEDUP_MJD_TOL days of it. Tolerant in
# time on purpose: the same stacked observation gets reported at its start / mid
# / end epoch across circulars (a few to tens of minutes apart), and an exact-mjd
# key would treat those as new points and duplicate them. ~0.02 d = ~29 min
# covers that. The window alone would also merge genuinely distinct measurements
# -- a 10-minute series, a table with two epochs 7 min apart -- so it is held in
# by these rules:
#   - Points one circular yields in this session at different epochs are its
#     own distinct rows and are never merged with each other.
#   - Points of one circular at the same epoch (within _SAME_ROW_MJD_TOL) are
#     one: either the identical row seen again when its event is re-aggregated,
#     or rows the extractor could not time apart and stamped with the
#     circular's single epoch. Only the first of those is posted, whatever its
#     magnitude or kind, since the rest would stack at an instant none of them
#     was taken at.
#   - A point stored on SkyPortal stands for one row of its circular. A row of
#     that circular is matched to it by the across-circulars rules below even
#     when its epoch has since been derived differently, and each stored point
#     is matched to one row at most, so its siblings are still posted.
#   - A detection and a limit are different statements, never one point.
#   - Two magnitudes in the same magsys must also agree: within _DEDUP_MAG_TOL
#     when they are one circular's row derived twice, or a point's circular is
#     unknown, and within _CROSS_CIRCULAR_MAG_TOL when two circulars report
#     them. There one observation is one value, a circular quoting another's,
#     while two telescopes minutes apart differ: GIT's r'=19.31 (GCN 46256)
#     and GMG's r=19.39 (GCN 46249) 8 min apart, LCO's 1-m r=18.75 (GCN 41913)
#     and 40-cm r=18.77 (GCN 42009) 6 min apart. SkyPortal converts magsys->AB
#     on ingest, so a stored point is compared by magnitude only against one
#     posted in AB; across systems the time decides.
#   - A row found to repeat another circular's point is remembered as its own
#     circular's row at its epoch, so a sibling stamped with that epoch, which
#     would not have been posted beside it, is not posted in its place (GCN
#     42751's archival host r=24.18, stamped with its r=20.52's epoch).
_DEDUP_MJD_TOL = 0.02
_DEDUP_MAG_TOL = 0.1
_CROSS_CIRCULAR_MAG_TOL = 0.01
# One epoch of one circular: an identical mjd up to float noise, well under a
# second.
_SAME_ROW_MJD_TOL = 1e-5


@dataclass(frozen=True)
class SeenPoint:
    """What dedup needs to know about a point already present or posted."""

    mjd: float
    # The magnitude in `magsys`, or the limiting magnitude for a non-detection.
    mag: float | None = None
    magsys: str | None = None
    # None when unknown: a point primed with its mjd alone.
    is_limit: bool | None = None
    circular_id: int | None = None
    # Primed from what SkyPortal already holds rather than derived in this
    # session, and whether a row of its circular has been matched to it yet.
    stored: bool = False
    claimed: bool = False


# Session memory: (obj_id, filter) -> points already present/posted.
SeenPhotometry = dict[tuple[str, str], list[SeenPoint]]
# What a prime callback yields per stored point; a bare mjd is still accepted.
PrimedPoint = tuple[str, str, float | SeenPoint]


def _seen_point(point: Any) -> SeenPoint:
    """A posted PhotometryPoint as dedup memory keeps it."""
    mag = getattr(point, "mag", None)
    limit = getattr(point, "limiting_mag", None)
    is_limit: bool | None
    if getattr(point, "zp", None) is not None:
        # Flux space: no magnitude to compare, and a null flux is the limit.
        is_limit, value = getattr(point, "flux", None) is None, None
    elif mag is not None:
        is_limit, value = False, mag
    elif limit is not None:
        is_limit, value = True, limit
    else:
        is_limit, value = None, None
    altdata = getattr(point, "altdata", None)
    circular = altdata.get("circex_circular_id") if isinstance(altdata, dict) else None
    magsys = getattr(point, "magsys", None)
    return SeenPoint(
        mjd=float(point.mjd),
        mag=float(value) if value is not None else None,
        magsys=str(magsys).lower() if magsys else None,
        is_limit=is_limit,
        circular_id=circular if isinstance(circular, int) else None,
    )


def seen_point_from_skyportal(stored: dict[str, Any]) -> SeenPoint | None:
    """A point as SkyPortal returns it, for priming dedup memory.

    SkyPortal serves magnitudes in AB unless asked otherwise, with mag null for
    a non-detection and its depth in limiting_mag. The circular a point came
    from is in the altdata circex wrote with it. None when it has no mjd.
    """
    mjd = stored.get("mjd")
    if mjd is None:
        return None
    mag, limit = stored.get("mag"), stored.get("limiting_mag")
    value = mag if mag is not None else limit
    altdata = stored.get("altdata")
    circular = altdata.get("circex_circular_id") if isinstance(altdata, dict) else None
    return SeenPoint(
        mjd=float(mjd),
        mag=float(value) if value is not None else None,
        magsys=str(stored.get("magsys") or "ab").lower(),
        is_limit=mag is None,
        circular_id=circular if isinstance(circular, int) else None,
        stored=True,
    )


def _same_circular(a: SeenPoint, b: SeenPoint) -> bool:
    return a.circular_id is not None and a.circular_id == b.circular_id


def _mag_tol_between(a: SeenPoint, b: SeenPoint) -> float:
    """How closely two points' magnitudes must agree to be one observation (see above).

    The tighter tolerance needs both circulars known: a point stored without
    one may be any circular's, this one's included.
    """
    known = a.circular_id is not None and b.circular_id is not None
    return _CROSS_CIRCULAR_MAG_TOL if known and not _same_circular(a, b) else _DEDUP_MAG_TOL


def _same_epoch_of_one_circular(a: SeenPoint, b: SeenPoint) -> bool:
    """Whether two points are one circular's report at one epoch (see the rules above)."""
    return _same_circular(a, b) and abs(a.mjd - b.mjd) <= _SAME_ROW_MJD_TOL


def _same_observation(
    a: SeenPoint, b: SeenPoint, tol: float = _DEDUP_MJD_TOL, mag_tol: float = _DEDUP_MAG_TOL
) -> bool:
    """Whether two points in one (object, filter) are one observation, by time and value."""
    if abs(a.mjd - b.mjd) > tol:
        return False
    if a.is_limit is not None and b.is_limit is not None and a.is_limit != b.is_limit:
        return False
    if a.mag is not None and b.mag is not None and a.magsys is not None and a.magsys == b.magsys:
        # Rounded first, so float noise in 19.41 - 19.39 does not tip it over.
        return round(abs(a.mag - b.mag), 6) <= mag_tol
    return True


def _is_duplicate(seen: SeenPhotometry, point: Any, tol: float = _DEDUP_MJD_TOL) -> bool:
    """Whether `point` is already present, by the rules above.

    Matching a row to a stored point of its own circular claims that point, and
    the row is remembered in its place, so the same row re-derived later in the
    session is still recognised while the stored point takes no second row.
    """
    known = seen.get((point.obj_id, point.filter))
    if not known:
        return False
    candidate = _seen_point(point)
    if any(_same_epoch_of_one_circular(m, candidate) for m in known):
        return True
    claimable: list[int] = []
    for i, m in enumerate(known):
        if _same_circular(m, candidate):
            if m.stored and not m.claimed and _same_observation(m, candidate, tol):
                claimable.append(i)
        elif _same_observation(m, candidate, tol, _mag_tol_between(m, candidate)):
            known.append(candidate)
            return True
    if not claimable:
        return False
    nearest = min(claimable, key=lambda i: abs(known[i].mjd - candidate.mjd))
    known[nearest] = replace(known[nearest], claimed=True)
    known.append(candidate)
    return True


def _claim_stored_rows(seen: SeenPhotometry, points: Iterable[Any]) -> None:
    """Claim each stored point that a row about to be deduped repeats exactly.

    Done before any row is matched loosely, so a sibling row minutes away
    cannot take a stored point that its own row is about to need.
    """
    for point in points:
        known = seen.get((point.obj_id, point.filter))
        if not known:
            continue
        candidate = _seen_point(point)
        for i, m in enumerate(known):
            if m.stored and not m.claimed and _same_epoch_of_one_circular(m, candidate):
                known[i] = replace(m, claimed=True)


def _remember(
    seen: SeenPhotometry,
    obj_id: str,
    filter_name: str,
    point: float | SeenPoint,
    *,
    stored: bool = False,
) -> None:
    entry = point if isinstance(point, SeenPoint) else SeenPoint(mjd=float(point))
    if stored and not entry.stored:
        entry = replace(entry, stored=True)
    seen.setdefault((obj_id, filter_name), []).append(entry)


def _exists_in(stored: StoredLookup) -> Callable[[str], bool]:
    return lambda obj_id: stored(obj_id) is not None


def _held(
    stored: StoredLookup | None,
    placed: dict[str, Placement] | None,
    known: dict[str, str] | None,
    exists: Callable[[str], bool] | None,
) -> HeldLookup | None:
    """Where SkyPortal holds each source: its own record, else where the run put
    it, else whether it is there at all."""
    if stored is not None:
        return held_in(stored)
    if placed is None and known is None and exists is None:
        return None

    def held(obj_id: str) -> Placement | None:
        if placed is not None and obj_id in placed:
            return placed[obj_id]
        if (known is not None and known.get(obj_id) == obj_id) or (
            exists is not None and exists(obj_id)
        ):
            return UNKNOWN_PLACEMENT
        return None

    return held


def process_circular(
    record: dict[str, Any],
    *,
    extractor: Extractor,
    poster: SkyPortalPoster,
    fetch: Callable[[int], dict[str, Any] | None],
    group_ids: list[int],
    instrument_map: dict[str, int] | None = None,
    default_instrument_id: int | None = None,
    seen: SeenPhotometry | None = None,
    prime: Callable[[str], Iterable[PrimedPoint]] | None = None,
    primed: set[str] | None = None,
    known_ids: dict[str, str] | None = None,
    exists: Callable[[str], bool] | None = None,
    placed: dict[str, Placement] | None = None,
    stored: StoredLookup | None = None,
) -> ProcessResult:
    """Reconstruct the circular's event, aggregate it, and post the new photometry.

    `known_ids` is the run's memory of the ids it has written to (alias -> id
    written under) and `exists(obj_id)` asks SkyPortal whether a source is
    already there; with them an event that a circular names by another of its
    designations still lands on the source it already has, and a follow-up
    with no position of its own still reaches a source placed earlier.
    `stored(obj_id)` returns SkyPortal's record of a source, or None when it
    has none; `exists` is derived from it when not given. `placed` is the
    run's memory of where it put each source (see remember_positions). Where
    a source sits also folds a candidate found on the event's source into it
    when no gathered circular places the event (see aggregate_event's `held`).

    A source is moved only onto a strictly better position that agrees with
    the one it has (see gate_position_moves): where it sits and how well comes
    from its stored record, which outlives a restart, else from `placed`. One
    SkyPortal holds that neither places stays where it is.
    """
    circular_id = int(record.get("circularId") or 0)
    if stored is not None:
        stored = functools.cache(stored)
        if exists is None:
            exists = _exists_in(stored)
    if exists is not None:
        # SkyPortal's answer cannot change before this circular posts, and the
        # position gate below asks again about ids alias resolution looked up.
        exists = functools.cache(exists)
    records = gather_by_xref(circular_id, fetch, max_hops=1)
    actions = aggregate_event(
        records,
        extractor,
        instrument_map=instrument_map or {},
        default_instrument_id=default_instrument_id,
        group_ids=group_ids,
        held=_held(stored, placed, known_ids, exists),
    )
    actions = resolve_aliases(actions, known=known_ids, exists=exists)
    actions = mark_existing_targets(actions, known=known_ids, exists=exists)
    if placed is not None or stored is not None:
        sitting, absent = locate_sources(actions, stored=stored, exists=exists, placed=placed)
        if any(e.retraction and e.circular_id == circular_id for e in actions.extractions):
            # A source whose counterpart this very circular withdraws may sit on
            # the withdrawn one, so where it sits bounds nothing and the
            # counterpart found instead can move it (GCN 41696 retracts one
            # 0.5-arcsec candidate and reports another to the same accuracy).
            for obj_id in actions.retracted_ids:
                where = sitting.get(obj_id)
                if where is not None and where.ra is not None and where.dec is not None:
                    sitting[obj_id] = replace(where, error=MAX_SOURCE_POSITION_ERROR_DEG)
        actions = gate_position_moves(actions, sitting, absent)

    # Postable means a source to write to and something to write to it: a point
    # or a redshift for the event or for one of its candidates. A candidate
    # carries its own light curve even while the event has no position of its
    # own, and a source placed by an earlier circular takes a follow-up's points
    # and redshift without being created again.
    planned = {s.id for s in (actions.source, *actions.candidate_sources) if s is not None}
    planned |= set(actions.existing_targets)
    event_id = actions.source.id if actions.source is not None else None
    if event_id is None and actions.source_aliases:
        event_id = actions.source_aliases[0]
    has_redshift = (actions.redshift is not None and event_id in planned) or any(
        cid in planned for cid, _, _ in actions.candidate_redshifts
    )
    # So does a move off a withdrawn counterpart onto the one found instead.
    moves_off_withdrawn = any(
        u is not None and u.refined and u.id in actions.retracted_ids
        for u in (actions.source, *actions.candidate_sources)
    )
    if not planned or not (
        any(p.obj_id in planned for p in actions.photometry) or has_redshift or moves_off_withdrawn
    ):
        if actions.retracted_ids:
            # Nothing to write, but the poster still hears what is withdrawn, so
            # the points already posted to those ids can be flagged.
            poster.post(
                replace(
                    actions,
                    source=None,
                    candidate_sources=(),
                    photometry=[],
                    redshift=None,
                    candidate_redshifts=(),
                    existing_targets=(),
                    comments=[],
                )
            )
            return ProcessResult(circular_id, None, 0, 0, "retracted")
        return ProcessResult(circular_id, None, 0, 0, "nothing-postable")
    # Only points with a source to go to are posted. The rest must not be
    # remembered as posted either, or a candidate that gains a position in a
    # later circular would have its earlier points skipped as duplicates.
    actions = replace(actions, photometry=[p for p in actions.photometry if p.obj_id in planned])

    if actions.source is not None:
        obj_id = actions.source.id
    elif event_id in actions.existing_targets:
        obj_id = event_id
    else:
        obj_id = (*(c.id for c in actions.candidate_sources), *actions.existing_targets)[0]
    skipped = 0
    if seen is not None:
        # Live idempotency: prime `seen` once per object from SkyPortal's existing
        # photometry so restarts don't re-post; then dedup within the session.
        # Every source this circular writes to is primed, candidates included:
        # their points are deduped against what SkyPortal already holds as well.
        if prime is not None and primed is not None:
            for planned_id in sorted(planned - primed):
                for oid, filter_name, primed_point in prime(planned_id):
                    _remember(seen, oid, filter_name, primed_point, stored=True)
                primed.add(planned_id)
        _claim_stored_rows(seen, actions.photometry)
        fresh = []
        for point in actions.photometry:
            if _is_duplicate(seen, point):
                continue
            fresh.append(point)
            # Remembered as it goes, so a later circular in the same batch
            # reporting this observation again is caught, and so is a row of
            # this circular stamped with the same epoch; its rows at other
            # epochs are not, by the same-circular rule.
            _remember(seen, point.obj_id, point.filter, _seen_point(point))
        skipped = len(actions.photometry) - len(fresh)
        actions = replace(actions, photometry=fresh)

    # Suppress the aggregate's informational note-comments on the live feed — they
    # are not deduplicated and would repeat on every circular of the event. The
    # provenance survives in each photometry point's altdata.
    actions = replace(actions, comments=[])
    poster.post(actions)
    if known_ids is not None:
        remember_aliases(known_ids, actions)
    if placed is not None:
        remember_positions(placed, actions)
    return ProcessResult(circular_id, obj_id, len(actions.photometry), skipped, "posted")


def run(
    records: Iterator[dict[str, Any]],
    *,
    extractor: Extractor,
    poster: SkyPortalPoster,
    fetch: Callable[[int], dict[str, Any] | None],
    group_ids: list[int],
    instrument_map: dict[str, int] | None = None,
    default_instrument_id: int | None = None,
    prime: Callable[[str], Iterable[PrimedPoint]] | None = None,
    on_result: Callable[[ProcessResult], None] | None = None,
    exists: Callable[[str], bool] | None = None,
    stored: StoredLookup | None = None,
) -> list[ProcessResult]:
    """Drive the consumer over a stream of circulars with session idempotency.

    `exists` and `stored` ask SkyPortal about a source, as process_circular
    describes; each circular asks afresh, since the one before may have
    created or moved it.
    """
    seen: SeenPhotometry = {}
    primed: set[str] = set()
    known_ids: dict[str, str] = {}
    placed: dict[str, Placement] = {}
    results: list[ProcessResult] = []
    for record in records:
        result = process_circular(
            record,
            extractor=extractor,
            poster=poster,
            fetch=fetch,
            group_ids=group_ids,
            instrument_map=instrument_map,
            default_instrument_id=default_instrument_id,
            seen=seen,
            prime=prime,
            primed=primed,
            known_ids=known_ids,
            exists=exists,
            placed=placed,
            stored=stored,
        )
        results.append(result)
        if on_result is not None:
            on_result(result)
    return results
