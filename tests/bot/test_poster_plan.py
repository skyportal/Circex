"""Tests for the poster's request plan (circex/bot/poster.py)."""

from __future__ import annotations

from typing import Any

import pytest
import requests

from circex.bot.poster import SkyPortalPoster, render_plan
from circex.bot.skyportal_map import PhotometryPoint, SkyPortalActions, SourceUpsert


def _point(obj_id: str, mag: float = 19.0) -> PhotometryPoint:
    return PhotometryPoint(
        obj_id=obj_id,
        mjd=61380.0,
        filter="sdssr",
        magsys="ab",
        instrument_id=1,
        mag=mag,
        magerr=0.1,
        limiting_mag=mag,
    )


def _actions(**fields: Any) -> SkyPortalActions:
    base: dict[str, Any] = {
        "source": None,
        "photometry": [],
        "redshift": None,
        "comments": [],
        "skipped_rows": 0,
    }
    base.update(fields)
    return SkyPortalActions(**base)


def _calls(actions: SkyPortalActions) -> list[tuple[str, str]]:
    return [(r["method"], r["path"]) for r in SkyPortalPoster().post(actions)]


def test_candidate_sources_are_created_and_carry_their_photometry() -> None:
    actions = _actions(
        source=SourceUpsert(id="GRB261201A", ra=1.0, dec=2.0),
        candidate_sources=(SourceUpsert(id="AT2026alij", ra=2.76, dec=-51.05),),
        photometry=[_point("GRB261201A"), _point("AT2026alij")],
    )
    assert _calls(actions) == [
        ("POST", "/sources"),
        ("POST", "/sources"),
        ("POST", "/photometry"),
        ("POST", "/photometry"),
    ]


def test_candidates_are_posted_without_an_event_source() -> None:
    """The plan used to be empty whenever the event itself had no position."""
    actions = _actions(
        candidate_sources=(SourceUpsert(id="AT2026alij", ra=2.76, dec=-51.05),),
        photometry=[_point("AT2026alij"), _point("GRB261201A")],
        comments=["a note for the event"],
        redshift=(0.0505, None),
    )
    plan = SkyPortalPoster().post(actions)
    assert [(r["method"], r["path"]) for r in plan] == [
        ("POST", "/sources"),
        ("POST", "/photometry"),
    ]
    assert plan[1]["payload"]["obj_id"] == "AT2026alij"


def test_photometry_under_an_id_nothing_creates_is_not_planned() -> None:
    actions = _actions(
        source=SourceUpsert(id="GRB261201A", ra=1.0, dec=2.0),
        photometry=[_point("AT2026alhu")],
    )
    assert _calls(actions) == [("POST", "/sources")]


def test_redshifts_patch_the_event_and_each_candidate() -> None:
    actions = _actions(
        source=SourceUpsert(id="GRB261201A", ra=1.0, dec=2.0),
        candidate_sources=(SourceUpsert(id="AT2026alij", ra=2.76, dec=-51.05),),
        redshift=(0.3, 0.01),
        candidate_redshifts=(("AT2026alij", 0.0505, 0.0001), ("AT2026alhu", 0.0567, None)),
    )
    plan = SkyPortalPoster().post(actions)
    patches = [(r["path"], r["payload"]) for r in plan if r["method"] == "PATCH"]
    assert patches == [
        ("/sources/GRB261201A", {"redshift": 0.3, "redshift_error": 0.01}),
        ("/sources/AT2026alij", {"redshift": 0.0505, "redshift_error": 0.0001}),
    ]


def test_comments_go_on_the_event_source_only() -> None:
    actions = _actions(source=SourceUpsert(id="EP261221a", ra=1.0, dec=2.0), comments=["note"])
    assert ("POST", "/sources/EP261221a/comments") in _calls(actions)
    assert _calls(_actions(comments=["note"])) == []


def test_a_refined_position_is_patched_last_and_optionally() -> None:
    actions = _actions(
        source=SourceUpsert(id="EP261221a", ra=33.9522, dec=17.7635, refined=True),
        candidate_sources=(SourceUpsert(id="AT2026alij", ra=2.76, dec=-51.05),),
        photometry=[_point("EP261221a")],
        redshift=(1.2, None),
        comments=["note"],
    )
    plan = SkyPortalPoster().post(actions)
    assert plan[-1] == {
        "method": "PATCH",
        "path": "/sources/EP261221a",
        "payload": {"ra": 33.9522, "dec": 17.7635},
        "optional": True,
    }
    # The redshift patch comes before it, and only the refined source is moved.
    assert [r for r in plan if r.get("optional")] == [plan[-1]]
    assert "(optional)" in render_plan(plan)


def test_a_new_source_and_a_move_carry_the_position_error() -> None:
    """SkyPortal keeps ra_err/dec_err with the position, so a later run, or one
    after a restart, knows how good the stored position is."""
    error = 0.5 / 3600
    actions = _actions(
        source=SourceUpsert(
            id="EP261221a", ra=33.9522, dec=17.7635, refined=True, position_error=error
        ),
    )
    plan = SkyPortalPoster().post(actions)
    position = {"ra": 33.9522, "dec": 17.7635, "ra_err": error, "dec_err": error}
    assert plan[0]["payload"] == {"id": "EP261221a", **position}
    assert plan[-1]["payload"] == position


def test_the_upsert_of_a_held_source_sends_no_position() -> None:
    """SkyPortal re-indexes an existing object's healpix to whatever ra/dec an
    upsert posts while keeping its stored position."""
    actions = _actions(
        source=SourceUpsert(
            id="EP261221a", ra=33.9522, dec=17.7635, position_error=1 / 3600, exists=True
        ),
        photometry=[_point("EP261221a")],
    )
    assert SkyPortalPoster().post(actions)[0]["payload"] == {"id": "EP261221a"}


class _Resp:
    def __init__(self, status: int, body: dict[str, Any] | None = None) -> None:
        self.status_code = status
        self._body = body or {"status": "success"}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")

    def json(self) -> dict[str, Any]:
        return self._body


def test_a_refused_move_never_stops_the_post(monkeypatch: pytest.MonkeyPatch) -> None:
    """SkyPortal will not move an object with candidates; strict mode must not raise."""
    sent: list[tuple[str, str]] = []

    def fake_request(method: str, url: str, **_: Any) -> _Resp:
        sent.append((method, url))
        if method == "PATCH":
            return _Resp(
                200,
                {
                    "status": "error",
                    "message": "Cannot update the position of an object with candidates/alerts",
                },
            )
        return _Resp(200)

    monkeypatch.setattr(requests, "request", fake_request)
    actions = _actions(
        source=SourceUpsert(id="EP261221a", ra=33.9522, dec=17.7635, refined=True),
        photometry=[_point("EP261221a")],
    )
    SkyPortalPoster(token="t", live=True, continue_on_error=False).post(actions)
    assert [m for m, _ in sent] == ["POST", "POST", "PATCH"]


def test_a_required_request_still_raises_in_strict_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(requests, "request", lambda *a, **k: _Resp(400))
    actions = _actions(source=SourceUpsert(id="EP261221a", ra=1.0, dec=2.0, refined=True))
    with pytest.raises(requests.HTTPError):
        SkyPortalPoster(token="t", live=True).post(actions)


def test_an_existing_source_takes_points_and_the_event_redshift_without_a_post() -> None:
    """A follow-up whose gather places no source still writes to the one an
    earlier circular placed (GCN 46419's redshift for GRB261205A)."""
    actions = _actions(
        photometry=[_point("GRB261205A"), _point("AT2026zzz")],
        redshift=(4.32, 0.01),
        source_aliases=("GRB261205A",),
        existing_targets=("GRB261205A",),
    )
    plan = SkyPortalPoster().post(actions)
    assert [(r["method"], r["path"]) for r in plan] == [
        ("POST", "/photometry"),
        ("PATCH", "/sources/GRB261205A"),
    ]
    assert plan[0]["payload"]["obj_id"] == "GRB261205A"
    assert plan[1]["payload"] == {"redshift": 4.32, "redshift_error": 0.01}


def test_without_a_source_the_event_redshift_is_not_planned() -> None:
    actions = _actions(redshift=(4.32, 0.01), source_aliases=("GRB261205A",))
    assert _calls(actions) == []
