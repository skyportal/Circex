"""Tests for the live consumer (circex/consume)."""

from __future__ import annotations

from circex.bot.poster import SkyPortalPoster
from circex.classify import SNTypeClassifier
from circex.consume import run
from circex.extract.protocol import Circular
from circex.extract.regex import RegexExtractor

_DISCOVERY = {
    "circularId": 1,
    "subject": "GRB 010101A: discovery",
    "body": "GRB 010101A optical counterpart at RA = 150.0, Dec = +20.0 (J2000). See GCN 2.",
}
_FOLLOWUP = {
    "circularId": 2,
    "subject": "GRB 010101A: follow-up",
    "body": "GRB 010101A observed on 2024-01-02 03:00 UTC, r = 19.5 +/- 0.05. As in GCN 1.",
}


def test_consumer_streams_event_and_dedups() -> None:
    records = {1: _DISCOVERY, 2: _FOLLOWUP}

    def fetch(cid: int):
        return records.get(cid)

    results = run(
        iter([_DISCOVERY, _FOLLOWUP]),
        extractor=RegexExtractor(),
        poster=SkyPortalPoster(),  # dry-run
        fetch=fetch,
        group_ids=[3],
        default_instrument_id=7,
    )
    # first circular aggregates the event and posts the r-band point;
    # the second re-aggregates the same event -> idempotently skipped.
    assert results[0].status == "posted" and results[0].photometry_posted == 1
    assert results[1].photometry_posted == 0 and results[1].photometry_skipped == 1


def test_extractor_uses_sn_classifier_and_abstains() -> None:
    clf = SNTypeClassifier.fit(
        [
            "the transient is a type Ia supernova classified with SNID",
            "type Ia supernova spectrum near maximum",
            "GRB 200101A optical afterglow detection r = 20, no classification",
        ],
        ["Ia", "Ia", "NONE"],
        min_count=1,
    )
    ext = RegexExtractor(sn_classifier=clf)
    typed = ext.extract(
        Circular(circular_id=1, subject="", body="a clear type Ia supernova from SNID")
    )
    assert typed.classification is not None and typed.classification.classification == "Ia"
    untyped = ext.extract(
        Circular(circular_id=2, subject="", body="GRB 200103A optical afterglow detection r = 20")
    )
    assert untyped.classification is None  # classifier abstains where regex would over-fire


def test_dedup_is_epoch_tolerant() -> None:
    """Same measurement reported ~10 min apart (start vs end epoch) must not duplicate."""
    from types import SimpleNamespace

    from circex.consume.processor import _DEDUP_MJD_TOL, _is_duplicate, _remember

    seen: dict = {}
    _remember(seen, "GRB1", "sdssg", 61196.1606)  # existing: 03:51 epoch
    incoming = SimpleNamespace(obj_id="GRB1", filter="sdssg", mjd=61196.1535)  # 03:41 epoch
    assert _DEDUP_MJD_TOL > 61196.1606 - 61196.1535  # within the ~29 min window
    assert _is_duplicate(seen, incoming)  # recognized as already present, not re-posted
    # a genuinely different epoch (next day) is NOT a duplicate
    assert not _is_duplicate(seen, SimpleNamespace(obj_id="GRB1", filter="sdssg", mjd=61197.16))
    # different filter, same epoch, is not a duplicate
    assert not _is_duplicate(seen, SimpleNamespace(obj_id="GRB1", filter="sdssr", mjd=61196.1606))


# ---- dedup keeps distinct points apart ----

_T0 = 61390.455845  # 2026-12-16T10:56:25


class _StubExtractor:
    """Returns a fixed extraction per circular, whatever its text."""

    extractor_id = "stub"

    def __init__(self, extractions: dict[int, object]) -> None:
        self._extractions = extractions

    def extract(self, circular: Circular):
        return self._extractions[circular.circular_id]


def _extraction(circular_id: int, rows: list[object]):
    from circex.schema import CircularExtraction, Event, ExtractionMeta, Localization

    return CircularExtraction(
        circular_id=circular_id,
        event=Event(event_name="GRB 261216B"),
        localization=Localization(ra=303.73743, dec=81.77884),
        photometry=rows,
        extraction_meta=ExtractionMeta(extractor="stub"),
    )


def _record(circular_id: int, body: str = "") -> dict[str, object]:
    return {"circularId": circular_id, "subject": "GRB 261216B", "body": body}


def _row(filter_name: str, mjd: float, mag: float | None = None, limit: float | None = None):
    from circex.schema import PhotometryExt

    return PhotometryExt(
        filter=filter_name,
        mag=mag,
        mag_error=0.05 if mag is not None else None,
        limiting_mag=limit,
        mag_system="AB",
        obs_mjd=mjd,
    )


def _run(extractions: dict[int, object], records: list[dict[str, object]]):
    by_id = {int(r["circularId"]): r for r in records}
    return run(
        iter(records),
        extractor=_StubExtractor(extractions),
        poster=SkyPortalPoster(),
        fetch=by_id.get,
        group_ids=[3],
        default_instrument_id=7,
    )


def test_a_ten_minute_series_from_one_circular_all_survives() -> None:
    # Six r-band points ten minutes apart with nearly the same magnitude: every
    # pair is inside the time window and the magnitude tolerance, and none is
    # a duplicate of another, because they are one circular's distinct rows.
    rows = [_row("r", _T0 + k * 10 / 1440, mag=19.50 + 0.01 * k) for k in range(6)]
    (result,) = _run({1: _extraction(1, rows)}, [_record(1)])
    assert (result.photometry_posted, result.photometry_skipped) == (6, 0)


def test_a_vt_table_with_two_epochs_seven_minutes_apart_survives() -> None:
    # GCN 46458: VT_B and VT_R at T0 + 9.73 min and T0 + 16.73 min.
    rows = [
        _row("VT_B", _T0 + 9.73 / 1440, mag=19.46),
        _row("VT_R", _T0 + 9.73 / 1440, mag=18.70),
        _row("VT_B", _T0 + 16.73 / 1440, mag=20.03),
        _row("VT_R", _T0 + 16.73 / 1440, mag=19.21),
    ]
    (result,) = _run({46458: _extraction(46458, rows)}, [_record(46458)])
    assert (result.photometry_posted, result.photometry_skipped) == (4, 0)


def test_one_observation_reported_by_two_circulars_is_still_deduped() -> None:
    # The second circular reports the same stack at its mid-time, five minutes
    # after the first circular's start time, and cites it.
    extractions = {
        1: _extraction(1, [_row("r", _T0 + 0.10, mag=19.50)]),
        2: _extraction(2, [_row("r", _T0 + 0.10 + 5 / 1440, mag=19.52)]),
    }
    results = _run(extractions, [_record(1), _record(2, "As in GCN 1.")])
    assert results[0].photometry_posted == 1
    # Circular 2 re-aggregates circular 1's point (the identical row) and its
    # own report of the same observation; neither is posted again.
    assert (results[1].photometry_posted, results[1].photometry_skipped) == (0, 2)


def test_a_detection_and_a_limit_are_never_one_point() -> None:
    from types import SimpleNamespace

    from circex.consume.processor import SeenPoint, _is_duplicate, _remember

    seen: dict = {}
    _remember(seen, "GRB1", "sdssr", SeenPoint(mjd=_T0, mag=21.0, magsys="ab", is_limit=True))
    detection = SimpleNamespace(
        obj_id="GRB1", filter="sdssr", mjd=_T0 + 0.001, mag=19.5, limiting_mag=19.5, magsys="ab"
    )
    assert not _is_duplicate(seen, detection)


def test_magnitudes_a_magnitude_apart_are_two_points() -> None:
    from types import SimpleNamespace

    from circex.consume.processor import SeenPoint, _is_duplicate, _remember

    seen: dict = {}
    _remember(seen, "GRB1", "sdssr", SeenPoint(mjd=_T0, mag=19.5, magsys="ab", is_limit=False))

    def detection(mag: float, magsys: str) -> SimpleNamespace:
        return SimpleNamespace(
            obj_id="GRB1", filter="sdssr", mjd=_T0 + 0.005, mag=mag, limiting_mag=mag, magsys=magsys
        )

    assert not _is_duplicate(seen, detection(20.5, "ab"))
    assert _is_duplicate(seen, detection(19.58, "ab"))
    # A Vega magnitude cannot be held against a stored AB one: the time decides.
    assert _is_duplicate(seen, detection(20.5, "vega"))


def test_a_stored_point_primes_with_its_magnitude_and_circular() -> None:
    from circex.consume.processor import SeenPoint, seen_point_from_skyportal

    stored = {
        "mjd": _T0,
        "filter": "sdssr",
        "mag": None,
        "limiting_mag": 21.2,
        "magsys": "ab",
        "altdata": {"circex_circular_id": 46389},
    }
    assert seen_point_from_skyportal(stored) == SeenPoint(
        mjd=_T0, mag=21.2, magsys="ab", is_limit=True, circular_id=46389
    )
    assert seen_point_from_skyportal({"filter": "sdssr"}) is None
    # Stored by someone else: no altdata, magnitude defaults to AB.
    other = seen_point_from_skyportal({"mjd": _T0, "mag": 19.0, "limiting_mag": 21.0})
    assert other == SeenPoint(mjd=_T0, mag=19.0, magsys="ab", is_limit=False)


def test_a_restart_does_not_repost_a_circulars_own_points() -> None:
    # After a restart the session memory is primed from SkyPortal, which stores
    # the magnitude in AB though it was posted in Vega. The same circular's
    # same row is still recognised; its other row, 7 min later, is posted.
    from circex.consume.processor import seen_point_from_skyportal

    rows = [_row("J", _T0 + 0.2, mag=17.08), _row("J", _T0 + 0.2 + 7 / 1440, mag=17.2)]
    stored = {"mjd": _T0 + 0.2, "mag": 17.97, "limiting_mag": 17.97, "magsys": "ab"}
    stored["altdata"] = {"circex_circular_id": 46548}

    def prime(obj_id: str):
        point = seen_point_from_skyportal(stored)
        assert point is not None
        return [(obj_id, "2massj", point)]

    (result,) = run(
        iter([_record(46548)]),
        extractor=_StubExtractor({46548: _extraction(46548, rows)}),
        poster=SkyPortalPoster(),
        fetch={46548: _record(46548)}.get,
        group_ids=[3],
        default_instrument_id=7,
        prime=prime,
    )
    assert (result.photometry_posted, result.photometry_skipped) == (1, 1)
