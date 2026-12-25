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
    # The second circular quotes the first's magnitude for the same stack, at
    # its mid-time five minutes after the first circular's start time.
    extractions = {
        1: _extraction(1, [_row("r", _T0 + 0.10, mag=19.52)]),
        2: _extraction(2, [_row("r", _T0 + 0.10 + 5 / 1440, mag=19.52)]),
    }
    results = _run(extractions, [_record(1), _record(2, "As in GCN 1.")])
    assert results[0].photometry_posted == 1
    # Circular 2 re-aggregates circular 1's point (the identical row) and its
    # own report of the same observation; neither is posted again.
    assert (results[1].photometry_posted, results[1].photometry_skipped) == (0, 2)


def test_two_telescopes_minutes_apart_are_two_points() -> None:
    # GCN 46249 (GMG r=19.39, 15:23:45) and GCN 46256 (GIT r'=19.31 at MJD
    # 61357.63565): 8 min and 0.08 mag apart, two observations, not one.
    extractions = {
        46249: _extraction(46249, [_row("r", 61357.64149, mag=19.39)]),
        46256: _extraction(46256, [_row("r", 61357.63565, mag=19.31)]),
    }
    results = _run(extractions, [_record(46249), _record(46256)])
    assert [r.photometry_posted for r in results] == [1, 1]


def test_a_row_repeating_another_circulars_point_keeps_its_siblings_back() -> None:
    from types import SimpleNamespace

    from circex.consume.processor import SeenPoint, _is_duplicate, _remember

    # GCN 42751's r=20.52 and its archival host r=24.18 were stamped with one
    # epoch. When the r=20.52 repeats a point another circular already posted,
    # the host's magnitude is still not posted in its place.
    seen: dict = {}
    point = SeenPoint(mjd=_T0, mag=20.52, magsys="ab", is_limit=False, circular_id=42763)
    _remember(seen, "EP1", "sdssr", point)

    def row(mag: float) -> SimpleNamespace:
        return SimpleNamespace(
            obj_id="EP1",
            filter="sdssr",
            mjd=_T0 - 0.008,
            mag=mag,
            limiting_mag=mag,
            magsys="ab",
            altdata={"circex_circular_id": 42751},
        )

    assert _is_duplicate(seen, row(20.52))
    assert _is_duplicate(seen, row(24.18))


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
    # Marked as stored: it is matched to a re-derived row of its circular by
    # the across-circulars window, not the one-epoch rule of this session's rows.
    assert seen_point_from_skyportal(stored) == SeenPoint(
        mjd=_T0, mag=21.2, magsys="ab", is_limit=True, circular_id=46389, stored=True
    )
    assert seen_point_from_skyportal({"filter": "sdssr"}) is None
    # Stored by someone else: no altdata, magnitude defaults to AB.
    other = seen_point_from_skyportal({"mjd": _T0, "mag": 19.0, "limiting_mag": 21.0})
    assert other == SeenPoint(mjd=_T0, mag=19.0, magsys="ab", is_limit=False, stored=True)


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


# ---- rows the extractor stamped with one epoch, and points already stored ----


def test_rows_of_one_circular_at_one_epoch_post_only_the_first() -> None:
    # GCN 46263: a seven-row R light curve from 15:06 to 17:37 UT that the
    # regex reads with no time per row, so every row takes the circular's
    # single epoch. Posting them all would stack seven magnitudes at 15:06:44.
    epoch = 61357.62967592593  # 2026-11-13T15:06:44
    mags = [19.04, 19.18, 19.35, 19.50, 19.76, 19.75, 20.48]
    rows = [_row("R", epoch, mag=m) for m in mags]
    (result,) = _run({46263: _extraction(46263, rows)}, [_record(46263)])
    assert (result.photometry_posted, result.photometry_skipped) == (1, 6)


def test_a_limit_and_detections_stamped_at_one_epoch_post_only_the_first() -> None:
    # GCN 46404: AT2026alhu's detections at +7.14 h and +55.18 h and its
    # pre-trigger limit, all stamped at the 09:56:47 campaign start.
    epoch = 61375.41443287037
    rows = [
        _row("L", epoch, mag=19.71),
        _row("L", epoch, mag=20.06),
        _row("L", epoch, limit=20.44),
    ]
    for row in rows:
        row.telescope = "GOTO"  # GOTO's L is a band of its own
    (result,) = _run({46404: _extraction(46404, rows)}, [_record(46404)])
    assert (result.photometry_posted, result.photometry_skipped) == (1, 2)


def test_a_collapsed_epoch_is_not_reposted_when_its_circular_is_cited() -> None:
    epoch = 61392.827199074076  # GCN 46522's 19:51:10
    rows = [_row("R", epoch, mag=m) for m in (20.99, 21.41, 21.40, 21.77)]
    extractions = {46522: _extraction(46522, rows), 46523: _extraction(46523, [])}
    results = _run(extractions, [_record(46522), _record(46523, "As in GCN 46522.")])
    assert results[0].photometry_posted == 1
    assert results[1].photometry_posted == 0


def _restart(rows: list[object], circular_id: int, stored: list[dict[str, object]], band: str):
    """Process one circular after a restart, with `stored` already on SkyPortal."""
    from circex.consume.processor import seen_point_from_skyportal

    def prime(obj_id: str):
        points = [seen_point_from_skyportal(s) for s in stored]
        return [(obj_id, band, p) for p in points if p is not None]

    (result,) = run(
        iter([_record(circular_id)]),
        extractor=_StubExtractor({circular_id: _extraction(circular_id, rows)}),
        poster=SkyPortalPoster(),
        fetch={circular_id: _record(circular_id)}.get,
        group_ids=[3],
        default_instrument_id=7,
        prime=prime,
    )
    return result


def _stored(mjd: float, mag: float, circular_id: int) -> dict[str, object]:
    return {
        "mjd": mjd,
        "mag": mag,
        "limiting_mag": mag,
        "magsys": "ab",
        "altdata": {"circex_circular_id": circular_id},
    }


def test_a_stored_row_whose_epoch_is_rederived_is_not_reposted() -> None:
    # GCN 46470: main posted VT_B 18.66 at the 11:01:29 start; its epoch is
    # now derived as the 11:02:04 mid-time, 0.6 min later. The late row,
    # which was never stored, is still posted.
    rows = [_row("VT_B", 61390.45976851852, mag=18.66), _row("VT_B", 61390.8778587963, mag=21.63)]
    result = _restart(rows, 46470, [_stored(61390.45936342593, 18.66, 46470)], "svomvtb")
    assert (result.photometry_posted, result.photometry_skipped) == (1, 1)


def test_two_circulars_vega_points_are_kept_alike_in_a_session_and_after_a_restart() -> None:
    # GRB 251013C: GCN 42230's R=15.84 (Vega), then GCN 42333's R=15.86 and
    # R=15.84 (Vega) from another telescope, 6.8 and 1.3 min earlier. After a
    # restart SkyPortal serves 42230's point back in AB, as R=16.05; the time
    # alone dropped both of 42333's there, and the session its R=15.84.
    from circex.schema import PhotometryExt

    def vega(mjd: float, mag: float) -> PhotometryExt:
        return PhotometryExt(filter="R", mag=mag, mag_error=0.05, mag_system="Vega", obs_mjd=mjd)

    epoch = 60961.82493
    first = [vega(epoch, 15.84)]
    second = [vega(epoch - 6.8 / 1440, 15.86), vega(epoch - 1.3 / 1440, 15.84)]
    session = _run(
        {42230: _extraction(42230, first), 42333: _extraction(42333, second)},
        [_record(42230), _record(42333)],
    )
    assert [r.photometry_posted for r in session] == [1, 2]
    restart = _restart(second, 42333, [_stored(epoch, 16.05, 42230)], "bessellr")
    assert (restart.photometry_posted, restart.photometry_skipped) == (2, 0)


def test_two_circulars_ab_points_are_still_compared_after_a_restart() -> None:
    # A stored AB point is held against a row in AB as it was in the session.
    rows = [_row("r", _T0 + 5 / 1440, mag=19.52), _row("r", _T0 - 5 / 1440, mag=19.60)]
    result = _restart(rows, 2, [_stored(_T0, 19.52, 1)], "sdssr")
    assert (result.photometry_posted, result.photometry_skipped) == (1, 1)


def test_a_stored_point_takes_one_row_of_its_circular_whichever_comes_first() -> None:
    # The row 7 min after the stored one comes first; the stored point is
    # still the exact row's, so the sibling is posted.
    rows = [_row("J", _T0 + 0.2 + 7 / 1440, mag=17.2), _row("J", _T0 + 0.2, mag=17.08)]
    stored = {"mjd": _T0 + 0.2, "mag": 17.97, "limiting_mag": 17.97, "magsys": "ab"}
    stored["altdata"] = {"circex_circular_id": 46548}
    result = _restart(rows, 46548, [stored], "2massj")
    assert (result.photometry_posted, result.photometry_skipped) == (1, 1)


def test_a_stored_collapsed_epoch_takes_its_whole_stack_after_a_restart() -> None:
    # Main posted the first of GCN 46404's AT2026alhu rows stamped at 09:56:47;
    # after a restart the rest of that stack is still not posted beside it,
    # although their magnitudes and kinds differ from the stored point's.
    epoch = 61375.41443287037
    rows = [_row("L", epoch, mag=19.71), _row("L", epoch, mag=20.06), _row("L", epoch, limit=20.44)]
    for row in rows:
        row.telescope = "GOTO"
    result = _restart(rows, 46404, [_stored(epoch, 19.71, 46404)], "gotol")
    assert (result.photometry_posted, result.photometry_skipped) == (0, 3)


# ---- a later circular reprinting an earlier one's table ----

# GCN 39934 (DESGW epoch 1) and GCN 39992 (epoch 2, "These pointings are
# identical to the first epoch observations from March 29th, 2025 (GCN
# 39934)"): epoch 2's table relists AT2025gek's epoch-1 r and i to the
# hundredth, with their errors, and adds a z of its own.
_EPOCH_1 = 60763.07152777778  # 2025-03-29T01:43
_EPOCH_2 = 60764.07361111111  # 2025-03-30T01:46


def _measured(filter_name: str, mjd: float, mag: float, err: float):
    row = _row(filter_name, mjd, mag=mag)
    row.mag_error = err
    return row


def _desgw(cites: bool) -> tuple[dict[int, object], list[dict[str, object]]]:
    first = [
        _measured("r", _EPOCH_1, 20.77, 0.04),
        _measured("i", _EPOCH_1, 20.62, 0.03),
        _measured("z", _EPOCH_1, 20.69, 0.10),
    ]
    second = [
        _measured("r", _EPOCH_2, 20.77, 0.04),
        _measured("i", _EPOCH_2, 20.62, 0.03),
        _measured("z", _EPOCH_2, 21.11, 0.11),
    ]
    body = "These pointings are identical to the first epoch observations (GCN 39934)."
    records = [_record(39934), _record(39992, body if cites else "")]
    return {39934: _extraction(39934, first), 39992: _extraction(39992, second)}, records


def test_a_cited_circulars_magnitudes_reprinted_later_are_not_posted_again() -> None:
    extractions, records = _desgw(cites=True)
    first, second = _run(extractions, records)
    assert first.photometry_posted == 3
    # Only epoch 2's own z is new: its r and i are epoch 1's, reprinted.
    assert (second.photometry_posted, second.photometry_skipped) == (1, 5)


def test_a_reprint_is_caught_after_a_restart_whichever_row_comes_first() -> None:
    # Without session memory the gather holds both circulars, epoch 2's rows
    # (the seed's) first; the reprints still give way to the cited points.
    extractions, records = _desgw(cites=True)
    (result,) = run(
        iter([records[1]]),
        extractor=_StubExtractor(extractions),
        poster=SkyPortalPoster(),
        fetch={int(r["circularId"]): r for r in records}.get,
        group_ids=[3],
        default_instrument_id=7,
    )
    assert (result.photometry_posted, result.photometry_skipped) == (4, 2)


def test_a_reprint_of_a_point_already_on_skyportal_is_not_posted() -> None:
    from circex.consume.processor import seen_point_from_skyportal

    extractions, records = _desgw(cites=True)
    stored = {
        "sdssr": (20.77, 0.04),
        "sdssi": (20.62, 0.03),
        "sdssz": (20.69, 0.10),
    }

    def prime(obj_id: str):
        out = []
        for band, (mag, err) in stored.items():
            point = seen_point_from_skyportal(
                {**_stored(_EPOCH_1, mag, 39934), "magerr": err, "filter": band}
            )
            assert point is not None
            out.append((obj_id, band, point))
        return out

    (result,) = run(
        iter([records[1]]),
        extractor=_StubExtractor(extractions),
        poster=SkyPortalPoster(),
        fetch={int(r["circularId"]): r for r in records}.get,
        group_ids=[3],
        default_instrument_id=7,
        prime=prime,
    )
    assert (result.photometry_posted, result.photometry_skipped) == (1, 5)


def test_equal_magnitudes_from_a_circular_not_cited_are_two_points() -> None:
    # Without the citation nothing says the second circular quotes the first.
    extractions, records = _desgw(cites=False)
    first, second = _run(extractions, records)
    assert (first.photometry_posted, second.photometry_posted) == (3, 3)
