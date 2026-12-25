"""Tests for the consumer's alias resolution and what counts as postable (circex/consume)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from circex.bot import remember_aliases, resolve_aliases
from circex.bot.aggregate import mark_existing_targets
from circex.bot.poster import SkyPortalPoster
from circex.bot.skyportal_map import PhotometryPoint, SkyPortalActions, SourceUpsert
from circex.consume import process_circular, run
from circex.extract.protocol import Circular
from circex.schema import CircularExtraction, ExtractionMeta, Localization, PhotometryExt


def _point(obj_id: str) -> PhotometryPoint:
    return PhotometryPoint(
        obj_id=obj_id,
        mjd=61395.8,
        filter="2massj",
        magsys="vega",
        instrument_id=1,
        mag=19.0,
        magerr=0.1,
        limiting_mag=19.0,
    )


def _event(aliases: tuple[str, ...]) -> SkyPortalActions:
    return SkyPortalActions(
        source=SourceUpsert(id=aliases[0], ra=33.95, dec=17.76),
        photometry=[_point(aliases[0])],
        redshift=None,
        comments=[],
        skipped_rows=0,
        source_aliases=aliases,
    )


def test_an_alias_posted_earlier_in_the_run_wins() -> None:
    actions = resolve_aliases(_event(("GRB261221A", "EP261221a")), known={"EP261221a": "EP261221a"})
    assert actions.source is not None and actions.source.id == "EP261221a"
    assert [p.obj_id for p in actions.photometry] == ["EP261221a"]


def test_a_trigger_name_the_run_posted_outranks_an_earlier_counterpart_name() -> None:
    """GCN 42387 posts GOTO25ixt before GCN 42388 creates EP251023a; once GCN
    42398 calls GOTO25ixt the burst's afterglow, the event stays EP251023a."""
    known = {"GOTO25ixt": "GOTO25ixt", "EP251023a": "EP251023a"}
    actions = resolve_aliases(_event(("EP251023a", "GOTO25ixt")), known=known)
    assert actions.source is not None and actions.source.id == "EP251023a"
    assert [p.obj_id for p in actions.photometry] == ["EP251023a"]


def test_skyportal_is_asked_in_priority_order() -> None:
    asked: list[str] = []

    def exists(obj_id: str) -> bool:
        asked.append(obj_id)
        return obj_id == "EP261221a"

    actions = resolve_aliases(_event(("GRB261221A", "EP261221a")), exists=exists)
    assert actions.source is not None and actions.source.id == "EP261221a"
    assert asked == ["GRB261221A", "EP261221a"]


def test_when_the_canonical_id_exists_nothing_moves() -> None:
    original = _event(("GRB261221A", "EP261221a"))
    assert resolve_aliases(original, exists=lambda _: True) is original


def test_with_nothing_existing_the_canonical_id_stays() -> None:
    original = _event(("GRB261221A", "EP261221a"))
    assert resolve_aliases(original, exists=lambda _: False) is original


def test_a_single_alias_is_left_alone_without_session_memory() -> None:
    asked: list[str] = []
    original = _event(("EP261221a",))
    assert resolve_aliases(original, exists=lambda i: asked.append(i) or True) is original
    assert asked == []


def test_a_counterpart_posted_as_a_candidate_first_does_not_take_the_events_id() -> None:
    """GOTO25fzq was its own source at GCN 41406, GRB 250818B's from 41407; folded
    into the burst once called its afterglow (41409), it is an alias, and the
    burst's rows stay under the burst's id."""
    known = {"GOTO25fzq": "GOTO25fzq", "GRB250818B": "GRB250818B", "sb25081801": "GRB250818B"}
    actions = resolve_aliases(_event(("GRB250818B", "sb25081801", "GOTO25fzq")), known=known)
    assert actions.source is not None and actions.source.id == "GRB250818B"
    assert [p.obj_id for p in actions.photometry] == ["GRB250818B"]


def test_session_memory_carries_an_alias_learned_earlier() -> None:
    """Posted as GRB261221A by an aggregate that knew both names; a later one
    knowing only the EP name follows it."""
    known: dict[str, str] = {}
    remember_aliases(known, _event(("GRB261221A", "EP261221a")))
    assert known == {"GRB261221A": "GRB261221A", "EP261221a": "GRB261221A"}
    actions = resolve_aliases(_event(("EP261221a",)), known=known)
    assert actions.source is not None and actions.source.id == "GRB261221A"


def test_nothing_is_remembered_without_a_source() -> None:
    known: dict[str, str] = {}
    remember_aliases(known, replace(_event(("GRB261221A",)), source=None))
    assert known == {}


def _candidate(cid: str) -> SkyPortalActions:
    """An event with no position here, and a candidate with one, a point and a z."""
    return SkyPortalActions(
        source=None,
        photometry=[_point(cid)],
        redshift=None,
        comments=[],
        skipped_rows=0,
        candidate_sources=(SourceUpsert(id=cid, ra=44.33, dec=-13.35),),
        source_aliases=("EP261015a",),
        candidate_redshifts=((cid, 0.31, None),),
    )


def test_a_candidate_the_run_posted_as_the_event_is_written_to_the_event() -> None:
    known = {"EP261015a": "EP261015a", "AT2026ahoa": "EP261015a"}
    actions = resolve_aliases(_candidate("AT2026ahoa"), known=known)
    assert actions.candidate_sources == ()
    assert [p.obj_id for p in actions.photometry] == ["EP261015a"]
    assert actions.redshift == (0.31, None)
    assert actions.candidate_redshifts == ()


def test_the_retracted_ids_follow_the_event_to_the_id_it_has() -> None:
    """A retraction's flags go where the points it withdraws were posted: under
    the alias the event already has, with no source written here."""
    actions = replace(
        _event(("GRB261221A", "EP261221a")),
        source=None,
        photometry=[],
        retracted_ids=("GRB261221A",),
    )
    resolved = resolve_aliases(actions, known={"EP261221a": "EP261221a"})
    assert resolved.retracted_ids == ("EP261221a",)


def test_a_candidate_disowned_since_the_run_folded_it_stays_apart_from_the_event() -> None:
    """GCN 42470 folded GOTO25jgl/AT2025absf into GRB 251026B; GCN 42519 finds it a
    Type Ia "not the optical counterpart", and the run's memory sent the SN's z ~
    0.044 to the burst."""
    known = {"EP261015a": "EP261015a", "AT2026ahoa": "EP261015a"}
    actions = replace(_candidate("AT2026ahoa"), unrelated_candidates=("AT2026ahoa",))
    resolved = resolve_aliases(actions, known=known)
    assert [c.id for c in resolved.candidate_sources] == ["AT2026ahoa"]
    assert [p.obj_id for p in resolved.photometry] == ["AT2026ahoa"]
    assert resolved.redshift is None
    assert resolved.candidate_redshifts == (("AT2026ahoa", 0.31, None),)
    remember_aliases(known, mark_existing_targets(resolved, known=known))
    assert known == {"EP261015a": "EP261015a", "AT2026ahoa": "AT2026ahoa"}


def test_a_disowned_candidate_held_under_one_of_the_events_names_stays_apart() -> None:
    known = {"EP261015a": "EP261015a", "GOTO26abc": "EP261015a"}
    actions = replace(
        _candidate("AT2026ahoa"),
        candidate_aliases=(("GOTO26abc", "AT2026ahoa"),),
        unrelated_candidates=("AT2026ahoa",),
    )
    resolved = resolve_aliases(actions, known=known)
    assert [c.id for c in resolved.candidate_sources] == ["AT2026ahoa"]
    assert resolved.redshift is None
    remember_aliases(known, resolved)
    assert known == {
        "EP261015a": "EP261015a",
        "AT2026ahoa": "AT2026ahoa",
        "GOTO26abc": "AT2026ahoa",
    }


def test_a_retracted_candidate_the_run_posted_as_the_event_is_flagged_as_the_event() -> None:
    known = {"EP261015a": "EP261015a", "AT2026ahoa": "EP261015a"}
    actions = replace(_candidate("AT2026ahoa"), retracted_ids=("AT2026ahoa", "EP261015a"))
    assert resolve_aliases(actions, known=known).retracted_ids == ("EP261015a",)


def test_a_candidate_the_run_posted_as_itself_stays_itself() -> None:
    original = _candidate("AT2026alij")
    assert resolve_aliases(original, known={"AT2026alij": "AT2026alij"}) is original


def test_an_id_the_run_wrote_to_becomes_a_write_target() -> None:
    actions = replace(_candidate("AT2026ahoa"), candidate_sources=(), photometry=[])
    actions = replace(actions, redshift=(0.31, None), candidate_redshifts=())
    marked = mark_existing_targets(actions, known={"EP261015a": "EP261015a"})
    assert marked.existing_targets == ("EP261015a",)
    assert mark_existing_targets(actions, known={}).existing_targets == ()


def test_skyportal_is_asked_only_about_ids_nothing_here_creates() -> None:
    asked: list[str] = []

    def exists(obj_id: str) -> bool:
        asked.append(obj_id)
        return True

    actions = replace(_candidate("AT2026alhu"), photometry=[_point("AT2026alhu"), _point("-")])
    marked = mark_existing_targets(actions, exists=exists)
    assert marked.existing_targets == ()
    assert asked == []


def _counterpart(cid: str) -> SkyPortalActions:
    """A positionless counterpart the aggregate tied to an event with no source here."""
    return SkyPortalActions(
        source=None,
        photometry=[_point(cid), _point("GRB260310A")],
        redshift=None,
        comments=[],
        skipped_rows=0,
        source_aliases=("GRB260310A",),
        candidate_redshifts=((cid, 0.153, None),),
        event_counterparts=(cid,),
    )


def test_a_counterpart_with_no_source_is_written_to_the_events() -> None:
    marked = mark_existing_targets(_counterpart("AT2026fgk"), exists={"GRB260310A"}.__contains__)
    assert [p.obj_id for p in marked.photometry] == ["GRB260310A", "GRB260310A"]
    assert marked.redshift == (0.153, None)
    assert marked.candidate_redshifts == ()
    assert marked.existing_targets == ("GRB260310A",)


def test_the_run_posting_the_event_is_enough() -> None:
    marked = mark_existing_targets(_counterpart("AT2026fgk"), known={"GRB260310A": "GRB260310A"})
    assert {p.obj_id for p in marked.photometry} == {"GRB260310A"}


def test_a_counterpart_with_a_source_of_its_own_is_left_alone() -> None:
    exists = {"GRB260310A", "AT2026fgk"}.__contains__
    marked = mark_existing_targets(_counterpart("AT2026fgk"), exists=exists)
    assert [p.obj_id for p in marked.photometry] == ["AT2026fgk", "GRB260310A"]
    assert marked.candidate_redshifts == (("AT2026fgk", 0.153, None),)
    posted_as_itself = {"AT2026fgk": "AT2026fgk", "GRB260310A": "GRB260310A"}
    marked = mark_existing_targets(_counterpart("AT2026fgk"), known=posted_as_itself)
    assert [p.obj_id for p in marked.photometry] == ["AT2026fgk", "GRB260310A"]


def test_with_no_event_source_a_counterpart_is_not_moved() -> None:
    original = _counterpart("AT2026fgk")
    marked = mark_existing_targets(original, exists=lambda obj_id: False)
    assert marked.photometry == original.photometry
    assert marked.existing_targets == ()


def _sole_candidate() -> SkyPortalActions:
    """GCN 41655's r' detection of AT 2025wkm, written to EP250827b, which has only a
    WXT region; GCN 41635's own row is the candidate's already."""

    def point(obj_id: str, circular: int) -> PhotometryPoint:
        return replace(_point(obj_id), altdata={"circex_circular_id": circular})

    return SkyPortalActions(
        source=None,
        photometry=[point("EP250827b", 41655), point("AT2025wkm", 41635), point("EP250827b", 1)],
        redshift=None,
        comments=[],
        skipped_rows=0,
        source_aliases=("EP250827b",),
        sole_candidates=((41655, "AT2025wkm"),),
    )


def test_an_event_circulars_points_go_to_its_sole_candidate_skyportal_holds() -> None:
    marked = mark_existing_targets(_sole_candidate(), exists={"AT2025wkm"}.__contains__)
    assert [p.obj_id for p in marked.photometry] == ["AT2025wkm", "AT2025wkm", "EP250827b"]
    assert marked.existing_targets == ("AT2025wkm",)


def test_the_sole_candidate_takes_nothing_from_an_event_with_a_source() -> None:
    original = _sole_candidate()
    exists = {"AT2025wkm", "EP250827b"}.__contains__
    assert mark_existing_targets(original, exists=exists).photometry == original.photometry
    marked = mark_existing_targets(original, exists=lambda obj_id: False)
    assert marked.photometry == original.photometry


def test_candidates_and_write_targets_are_remembered_as_themselves() -> None:
    known: dict[str, str] = {}
    actions = replace(_candidate("AT2026alij"), existing_targets=("GRB261201A",))
    remember_aliases(known, actions)
    assert known == {"AT2026alij": "AT2026alij", "GRB261201A": "GRB261201A"}


def _renamed(cid: str, other: str) -> SkyPortalActions:
    """A candidate the aggregate found on another name's position (GCN 42722's AT
    2025adhu on GCN 42677's ZTF25aceekwp)."""
    return replace(
        _candidate(cid), source_aliases=("S251112cm",), candidate_aliases=((other, cid),)
    )


def test_a_candidate_the_run_posted_under_another_name_is_written_there() -> None:
    known = {"ZTF25aceekwp": "ZTF25aceekwp"}
    actions = resolve_aliases(_renamed("AT2025adhu", "ZTF25aceekwp"), known=known)
    assert actions.candidate_sources == ()
    assert [p.obj_id for p in actions.photometry] == ["ZTF25aceekwp"]
    assert actions.candidate_redshifts == (("ZTF25aceekwp", 0.31, None),)
    actions = mark_existing_targets(actions, known=known)
    remember_aliases(known, actions)
    assert known["AT2025adhu"] == "ZTF25aceekwp"


def test_after_a_restart_skyportal_says_which_name_a_candidate_has() -> None:
    actions = resolve_aliases(
        _renamed("AT2025adhu", "ZTF25aceekwp"), exists={"ZTF25aceekwp"}.__contains__
    )
    assert [p.obj_id for p in actions.photometry] == ["ZTF25aceekwp"]
    assert actions.candidate_sources == ()


def test_a_new_candidate_is_created_under_its_tns_name_and_remembers_the_other() -> None:
    known: dict[str, str] = {}
    actions = resolve_aliases(_renamed("AT2025adhu", "ZTF25aceekwp"), exists=lambda _: False)
    assert [c.id for c in actions.candidate_sources] == ["AT2025adhu"]
    remember_aliases(known, actions)
    assert known == {"AT2025adhu": "AT2025adhu", "ZTF25aceekwp": "AT2025adhu"}


def test_a_candidate_skyportal_holds_under_its_own_name_keeps_it() -> None:
    exists = {"AT2025adhu", "ZTF25aceekwp"}.__contains__
    original = _renamed("AT2025adhu", "ZTF25aceekwp")
    assert resolve_aliases(original, exists=exists).candidate_sources == original.candidate_sources


# ---- what the consumer posts ------------------------------------------------


class _Stub:
    extractor_id = "stub"

    def __init__(self, by_id: dict[int, dict[str, Any]]) -> None:
        self._by_id = by_id

    def extract(self, circular: Circular) -> CircularExtraction:
        return CircularExtraction(
            circular_id=circular.circular_id,
            extraction_meta=ExtractionMeta(extractor="stub"),
            **self._by_id.get(circular.circular_id, {}),
        )


def _row(mag: float, mjd: float) -> PhotometryExt:
    return PhotometryExt(filter="r", bandpass="sdssr", mag=mag, mag_error=0.1, obs_mjd=mjd)


class _Recorder(SkyPortalPoster):
    def __init__(self) -> None:
        super().__init__()
        self.plans: list[list[dict[str, Any]]] = []

    def post(self, actions: SkyPortalActions) -> list[dict[str, Any]]:
        plan = super().post(actions)
        self.plans.append(plan)
        return plan


def test_a_candidate_is_posted_while_the_event_has_no_position() -> None:
    """The consumer used to call this nothing-postable: no event source."""
    records = {
        1: {"circularId": 1, "eventId": "GRB 261201A", "subject": "GRB 261201A: GBM", "body": ""},
        2: {
            "circularId": 2,
            "eventId": "GRB 261201A",
            "subject": "GRB 261201A: LCO optical observations of AT 2026alij",
            "body": "cites GCN 1",
        },
    }
    stub = _Stub(
        {
            1: {"localization": Localization(ra=352.3, dec=-45.4, ra_dec_error=15.4)},
            2: {
                "localization": Localization(ra=2.7626, dec=-51.0537),
                "photometry": [_row(21.0, 61378.9)],
            },
        }
    )
    poster = _Recorder()
    result = process_circular(
        records[2],
        extractor=stub,
        poster=poster,
        fetch=records.get,
        group_ids=[1],
        default_instrument_id=1,
        seen={},
    )
    assert result.status == "posted"
    assert result.obj_id == "AT2026alij"
    assert result.photometry_posted == 1
    # The candidate's own position is optical astrometry, so an optional move
    # follows for a source that may already exist elsewhere; it is not the point.
    assert [(r["method"], r["path"]) for r in poster.plans[0] if not r.get("optional")] == [
        ("POST", "/sources"),
        ("POST", "/photometry"),
    ]


def test_points_waiting_for_a_source_are_posted_once_it_has_one() -> None:
    """A candidate's first circular has no position for it; its points must not
    be remembered as posted, or the circular that finally places it skips them."""
    records = {
        1: {
            "circularId": 1,
            "eventId": "GRB 261201A",
            "subject": "GRB 261201A: XRT afterglow",
            "body": "",
        },
        2: {
            "circularId": 2,
            "eventId": "GRB 261201A",
            "subject": "GRB 261201A: LCO optical observations of AT 2026alij",
            "body": "cites GCN 1",
        },
        3: {
            "circularId": 3,
            "eventId": "GRB 261201A",
            "subject": "GRB 261201A / SN 2026alij: position",
            "body": "cites GCN 2",
        },
    }
    stub = _Stub(
        {
            1: {
                "localization": Localization(ra=150.0, dec=20.0),
                "photometry": [_row(18.0, 61376.0)],
            },
            2: {"photometry": [_row(21.0, 61378.9)]},
            3: {"localization": Localization(ra=2.7626, dec=-51.0537)},
        }
    )
    poster = _Recorder()
    results = run(
        iter([records[1], records[2], records[3]]),
        extractor=stub,
        poster=poster,
        fetch=records.get,
        group_ids=[1],
        default_instrument_id=1,
    )
    alij_points = [
        req["payload"]["mag"]
        for plan in poster.plans
        for req in plan
        if req["path"] == "/photometry" and req["payload"]["obj_id"] == "AT2026alij"
    ]
    assert alij_points == [21.0]
    assert results[2].status == "posted"


def test_run_hands_the_exists_callback_to_each_circular() -> None:
    records = {
        1: {
            "circularId": 1,
            "eventId": "GRB 261221A",
            "subject": "GRB 261221A / EP261221a : Fermi-GBM",
            "body": "",
        }
    }
    stub = _Stub(
        {
            1: {
                "localization": Localization(ra=33.95, dec=17.76),
                "photometry": [_row(19.0, 61395.8)],
            }
        }
    )
    asked: list[str] = []

    def exists(obj_id: str) -> bool:
        asked.append(obj_id)
        return obj_id == "EP261221a"

    results = run(
        iter([records[1]]),
        extractor=stub,
        poster=SkyPortalPoster(),
        fetch=records.get,
        group_ids=[1],
        default_instrument_id=1,
        exists=exists,
    )
    assert results[0].obj_id == "EP261221a"
    assert asked == ["GRB261221A", "EP261221a"]
