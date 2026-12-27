"""Bind an event's actions to the sources SkyPortal already holds.

The consumer (process_circular) and any other binding of circex to SkyPortal,
such as the SkyPortal plugin, route the same way through these helpers, so a
step added to one is not missing from the other: the plugin wrote GCN 42722's
AT 2025adhu as a second source beside GCN 42677's ZTF25aceekwp because its own
copy of the lookup left out the names a candidate also goes by.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace

from circex.bot.aggregate import (
    UNKNOWN_PLACEMENT,
    HeldLookup,
    Placement,
    StoredLookup,
    gate_position_moves,
    held_in,
    locate_sources,
    mark_existing_targets,
    resolve_aliases,
)
from circex.bot.skyportal_map import MAX_SOURCE_POSITION_ERROR_DEG, SkyPortalActions


def lookup_ids(actions: SkyPortalActions) -> set[str]:
    """Every id route_actions may ask SkyPortal about for these actions.

    For actions aggregated without `held`, it also covers every id
    aggregate_event asks `held` about when it aggregates them again with one:
    the event's names and its candidates'. A binding that reads SkyPortal once,
    up front, must read all of them, since an id it leaves out counts as one
    SkyPortal lacks.
    """
    ids = set(actions.source_aliases)
    ids.update(u.id for u in (actions.source, *actions.candidate_sources) if u is not None)
    ids.update(p.obj_id for p in actions.photometry)
    ids.update(cid for cid, _, _ in actions.candidate_redshifts)
    ids.update(actions.event_counterparts)
    # The names a candidate also goes by, which SkyPortal may hold it under
    # (GCN 42722's AT 2025adhu is GCN 42677's ZTF25aceekwp).
    ids.update(name for pair in actions.candidate_aliases for name in pair)
    # A candidate an event circular names alone takes its points when only the
    # candidate has a source (GCN 41103's AT 2025rhc), placed here or not.
    ids.update(cid for _, cid in actions.sole_candidates)
    ids.update(actions.retracted_ids)
    return ids


def held_lookup(
    *,
    stored: StoredLookup | None = None,
    placed: Mapping[str, Placement] | None = None,
    known: Mapping[str, str] | None = None,
    exists: Callable[[str], bool] | None = None,
) -> HeldLookup | None:
    """aggregate_event's `held`: where SkyPortal holds each source, from its own
    record, else where the run put it, else whether it is there at all."""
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


def _exists_in(stored: StoredLookup) -> Callable[[str], bool]:
    return lambda obj_id: stored(obj_id) is not None


def route_actions(
    actions: SkyPortalActions,
    circular_id: int,
    *,
    known: Mapping[str, str] | None = None,
    exists: Callable[[str], bool] | None = None,
    placed: Mapping[str, Placement] | None = None,
    stored: StoredLookup | None = None,
) -> SkyPortalActions:
    """The actions bound to the sources SkyPortal holds, in the consumer's order.

    The event goes under whichever of its ids already has a source, and so
    does a candidate held under another name (resolve_aliases); points and
    redshifts reach a source an earlier circular created, or the candidate a
    circular names alone (mark_existing_targets); and a held source moves
    only onto a strictly better position of the same object
    (gate_position_moves). `known`, `exists`, `placed` and `stored` are as
    process_circular describes; `exists` is derived from `stored` when not
    given. Routing asks about an id more than once, so slow lookups should be
    cached by the caller.

    `circular_id` is the circular being processed: a source whose counterpart
    it withdraws may sit on the withdrawn one.
    """
    if exists is None and stored is not None:
        exists = _exists_in(stored)
    actions = resolve_aliases(actions, known=known, exists=exists)
    actions = mark_existing_targets(actions, known=known, exists=exists)
    if placed is None and stored is None:
        return actions
    sitting, absent = locate_sources(actions, stored=stored, exists=exists, placed=placed)
    if any(e.retraction and e.circular_id == circular_id for e in actions.extractions):
        # Where such a source sits bounds nothing, so the counterpart found
        # instead can move it (GCN 41696 retracts one 0.5-arcsec candidate and
        # reports another to the same accuracy).
        for obj_id in actions.retracted_ids:
            where = sitting.get(obj_id)
            if where is not None and where.ra is not None and where.dec is not None:
                sitting[obj_id] = replace(where, error=MAX_SOURCE_POSITION_ERROR_DEG)
    return gate_position_moves(actions, sitting, absent)
