"""Tests for observation-epoch resolution (ICARE P0 #2)."""

from __future__ import annotations

import re
from datetime import UTC, datetime

import pytest
from astropy.time import Time

from circex.extract.protocol import Circular
from circex.extract.regex import RegexExtractor
from circex.extract.regex.dates import parse_time_offsets
from circex.extract.timing import (
    apply_epoch,
    date_only_epoch,
    date_only_pair,
    epoch_from_absolute,
    epoch_from_offset,
    is_date_only,
    normalize_pair,
    parse_acquisition_epoch,
    parse_observation_epoch,
    resolve_inline_offsets,
    resolve_observation_epoch,
    resolve_relative_epochs,
    stated_trigger_epochs,
    stated_trigger_time,
)
from circex.schema import CircularExtraction, ExtractionMeta, PhotometryExt, TimeOffset

# ---- epoch_from_absolute ----


def test_absolute_iso_date() -> None:
    pair = epoch_from_absolute("2024-01-02 04:30")
    assert pair is not None
    mjd, iso = pair
    assert abs(mjd - 60311.1875) < 1e-6
    assert iso.startswith("2024-01-02T04:30")


def test_absolute_bare_mjd() -> None:
    pair = epoch_from_absolute("60311.5")
    assert pair is not None
    mjd, _ = pair
    assert mjd == 60311.5


def test_absolute_number_outside_mjd_range_is_none() -> None:
    # A year or a small count is not a date we trust.
    assert epoch_from_absolute("2024") is None
    assert epoch_from_absolute("12") is None


def test_a_date_missing_its_year_or_month_is_none() -> None:
    # Filling the gap from today's clock yields a confident wrong date.
    assert epoch_from_absolute("Jan 24.16") is None
    assert epoch_from_absolute("Dec.12.22") is None
    assert epoch_from_absolute("15:13:13") is None
    assert epoch_from_absolute("2004 Oct 10.05") is not None


def test_absolute_garbage_is_none() -> None:
    assert epoch_from_absolute("not a date") is None
    assert epoch_from_absolute(None) is None
    assert epoch_from_absolute("") is None


# ---- epoch_from_offset ----


def test_offset_hours() -> None:
    t0 = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)
    pair = epoch_from_offset(t0, 1.0, "h")
    assert pair is not None
    mjd, iso = pair
    assert abs(mjd - (60310.0 + 1.0 / 24.0)) < 1e-6
    assert iso.startswith("2024-01-01T01:00")


def test_offset_unknown_unit_is_none() -> None:
    t0 = datetime(2024, 1, 1, tzinfo=UTC)
    assert epoch_from_offset(t0, 5.0, "weeks") is None


def test_offset_naive_datetime_treated_as_utc() -> None:
    naive = datetime(2024, 1, 1, 0, 0, 0)
    aware = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)
    assert epoch_from_offset(naive, 30.0, "s") == epoch_from_offset(aware, 30.0, "s")


# ---- normalize_pair (backfill) ----


def test_normalize_pair_from_mjd() -> None:
    pair = normalize_pair(60311.5, None)
    assert pair is not None and pair[0] == 60311.5


def test_normalize_pair_from_iso() -> None:
    pair = normalize_pair(None, "2024-01-02T04:30:00Z")
    assert pair is not None and abs(pair[0] - 60311.1875) < 1e-6


def test_normalize_pair_none() -> None:
    assert normalize_pair(None, None) is None


# ---- PhotometryExt pair backfill ----


def test_photometry_backfills_mjd_from_obs_time() -> None:
    p = PhotometryExt(filter="r", mag=20.0, obs_time="2024-01-02T04:30:00Z")
    assert p.obs_mjd is not None and abs(p.obs_mjd - 60311.1875) < 1e-6


def test_photometry_backfills_obs_time_from_mjd() -> None:
    p = PhotometryExt(filter="r", mag=20.0, obs_mjd=60311.5)
    assert p.obs_time is not None and p.obs_time.startswith("2024-01-02")


def test_photometry_no_epoch_stays_null() -> None:
    p = PhotometryExt(filter="r", mag=20.0)
    assert p.obs_mjd is None and p.obs_time is None


# ---- resolve_relative_epochs (single-epoch rule) ----


def _extraction(rows: list[PhotometryExt], offsets: list[TimeOffset]) -> CircularExtraction:
    return CircularExtraction(
        circular_id=1,
        photometry=rows,
        time_offsets=offsets,
        extraction_meta=ExtractionMeta(extractor="test"),
    )


def test_resolve_single_offset_applies_to_all_rows() -> None:
    ex = _extraction(
        [PhotometryExt(filter="r", mag=19.5), PhotometryExt(filter="g", mag=20.1)],
        [TimeOffset(value=1.0, unit="h", reference="T+")],
    )
    resolve_relative_epochs(ex, datetime(2024, 1, 1, tzinfo=UTC))
    assert all(p.obs_mjd is not None for p in ex.photometry)
    assert ex.photometry[0].obs_mjd == ex.photometry[1].obs_mjd


def test_resolve_multiple_distinct_offsets_is_ambiguous_noop() -> None:
    ex = _extraction(
        [PhotometryExt(filter="r", mag=19.5)],
        [
            TimeOffset(value=1.0, unit="h", reference="T+"),
            TimeOffset(value=5.0, unit="h", reference="T+"),
        ],
    )
    resolve_relative_epochs(ex, datetime(2024, 1, 1, tzinfo=UTC))
    assert ex.photometry[0].obs_mjd is None


def test_resolve_no_trigger_time_noop() -> None:
    ex = _extraction(
        [PhotometryExt(filter="r", mag=19.5)],
        [TimeOffset(value=1.0, unit="h", reference="T+")],
    )
    resolve_relative_epochs(ex, None)
    assert ex.photometry[0].obs_mjd is None


def test_resolve_does_not_overwrite_absolute_epoch() -> None:
    row = PhotometryExt(filter="r", mag=19.5, obs_mjd=60000.0)
    ex = _extraction([row], [TimeOffset(value=1.0, unit="h", reference="T+")])
    resolve_relative_epochs(ex, datetime(2024, 1, 1, tzinfo=UTC))
    assert ex.photometry[0].obs_mjd == 60000.0


# ---- regex extractor integration ----


def test_regex_table_resolves_absolute_epoch() -> None:
    body = (
        "Date              Filter  Mag     Err\n"
        "2024-01-02 04:30  r       20.42   0.05\n"
        "60311.5           g       21.10   0.07"
    )
    r = RegexExtractor().extract(Circular(circular_id=1, subject="", body=body))
    mjds = sorted(p.obs_mjd for p in r.photometry if p.obs_mjd is not None)
    assert len(mjds) == 2
    assert abs(mjds[0] - 60311.1875) < 1e-6


def test_regex_relative_resolved_with_trigger_time() -> None:
    body = "We observed at T+1 h and measured r = 19.5 mag."
    t0 = datetime(2024, 1, 1, tzinfo=UTC)
    r = RegexExtractor().extract(Circular(circular_id=2, subject="", body=body, trigger_time=t0))
    detected = [p for p in r.photometry if p.filter == "r"]
    assert detected and detected[0].obs_mjd is not None


def test_regex_relative_unresolved_without_trigger_time() -> None:
    body = "We observed at T+1 h and measured r = 19.5 mag."
    r = RegexExtractor().extract(Circular(circular_id=3, subject="", body=body))
    assert all(p.obs_mjd is None for p in r.photometry)


# ---- parse_observation_epoch / resolve_observation_epoch ----


def test_parse_observation_epoch_from_prose() -> None:
    from circex.extract.timing import parse_observation_epoch

    pair = parse_observation_epoch("We observed from 2026-06-05 03:41 to 03:51 UTC.")
    assert pair is not None
    mjd, iso = pair
    assert iso.startswith("2026-06-05T03:41")


def test_resolve_observation_epoch_backfills_untimed_prose_rows() -> None:
    from circex.extract.timing import resolve_observation_epoch

    ex = CircularExtraction(
        circular_id=44834,
        photometry=[PhotometryExt(filter="g", mag=19.69), PhotometryExt(filter="r", mag=19.56)],
        extraction_meta=ExtractionMeta(extractor="test"),
    )
    resolve_observation_epoch(ex, "We observed on 2026-06-05 03:41 UTC and obtained griz.")
    assert all(p.obs_mjd is not None for p in ex.photometry)
    assert ex.photometry[0].obs_mjd == ex.photometry[1].obs_mjd
    assert any("observation epoch" in n for n in ex.extraction_meta.notes)


def test_resolve_observation_epoch_does_not_clobber_timed_rows() -> None:
    from circex.extract.timing import resolve_observation_epoch

    ex = CircularExtraction(
        circular_id=1,
        photometry=[
            PhotometryExt(filter="g", mag=19.0, obs_mjd=60000.0),
            PhotometryExt(filter="r", mag=19.5),
        ],
        extraction_meta=ExtractionMeta(extractor="test"),
    )
    resolve_observation_epoch(ex, "observed on 2026-06-05 03:41 UTC")
    assert ex.photometry[0].obs_mjd == 60000.0  # any-timed guard: leave all as-is
    assert ex.photometry[1].obs_mjd is None


# Date and offset forms that radio circulars use, each drawn from a real GCN.


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # ATCA separates date from time with an underscore (GCN 33475).
        ("We observed with ATCA between 2023-03-12_02:30 UT", "2023-03-12T02:30:00Z"),
        # ...or with "at" (GCN 35155).
        ("ATCA observed on 2023-11-20 at 14:30 UT for 3 hours", "2023-11-20T14:30:00Z"),
        # Spelled-out month, year first (GCN 21545).
        ("observations beginning at 2017 August 18 02:09:00 UT", "2017-08-18T02:09:00Z"),
        # Abbreviated month with hyphens (GCN 21613).
        ("observation started on 2017-Aug-19 22:01:48 UT", "2017-08-19T22:01:48Z"),
        # Day first, with the UT label leading (GCN 21708).
        ("observations carried out on UT 20 August 2017 08:00", "2017-08-20T08:00:00Z"),
        # Abbreviated month and "at" (GCN 38640).
        ("started observing on 2024 Dec 14 at 01:36:13 UTC", "2024-12-14T01:36:13Z"),
        # A date with no time of day (GCN 34843) is date-only, not midnight.
        ("ATCA observed the burst on 2023-09-11 UT", "2023-09-11"),
    ],
)
def test_observation_epochs_radio_circulars_write(text: str, expected: str) -> None:
    result = parse_observation_epoch(text)
    assert result is not None
    assert result[1] == expected


def test_an_initial_is_not_read_as_the_end_of_the_sentence() -> None:
    """ "PI: G. Anderson" sits between the verb and the date in every PanRadio circular."""
    text = (
        "ATCA observed the long GRB 231118A, first detected by the Fermi GRB Team "
        '(GCN 35100), as part of the ATCA "PanRadio GRB" Large Project C3542 '
        "(PI: G. Anderson) on 2023-11-20 at 14:30 UT for 3 hours."
    )
    result = parse_observation_epoch(text)
    assert result is not None
    assert result[1] == "2023-11-20T14:30:00Z"


@pytest.mark.parametrize(
    ("text", "value", "unit"),
    [
        ("just 27 minutes post-burst", 27.0, "m"),
        ("(~4.5 days post-burst)", 4.5, "d"),
        ("5.9d after the Swift/BAT trigger", 5.9, "d"),
        ("53.84 days after the EP trigger", 53.84, "d"),
        ("13 hours after the Fermi trigger time", 13.0, "h"),
    ],
)
def test_offsets_measured_from_the_burst_as_well_as_the_trigger(
    text: str, value: float, unit: str
) -> None:
    offsets = parse_time_offsets(text)
    assert [(o.value, o.unit) for o in offsets] == [(value, unit)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Month DD YYYY, which the year-first and day-first forms both missed.
        (
            "attached to the Subaru telescope on August 18 2017 UT we observed the field",
            "2017-08-18",
        ),
        # an ordinal day
        ("GROND started observing on August 19th 2017", "2017-08-19"),
        # the date ahead of the verb
        (
            "On 2017 Aug 18 UT in the process of observing several galaxies",
            "2017-08-18",
        ),
        # the clock ahead of the date: without this the time became midnight
        ("Observations started at 23:15 UT on August 18th 2017.", "2017-08-18T23:15:00Z"),
    ],
)
def test_more_observation_epoch_forms(text: str, expected: str) -> None:
    result = parse_observation_epoch(text)
    assert result is not None
    assert result[1] == expected


@pytest.mark.parametrize(
    ("text", "seconds"),
    [
        ("24.3 ks after the EP trigger", 24300.0),
        ("19.2 ks after the BAT trigger", 19200.0),
        ("T+19.2 ks", 19200.0),
    ],
)
def test_kilosecond_offsets(text: str, seconds: float) -> None:
    """Swift and UVOT quote offsets in ks; the schema's units stop at seconds."""
    offsets = parse_time_offsets(text)
    assert [(o.value, o.unit) for o in offsets] == [(seconds, "s")]


@pytest.mark.parametrize(
    ("text", "expected_mjd"),
    [
        # A decimal day carries the time: Aug 18.85 is the 18th at 20:24 UT.
        ("We observed on 2017 Aug 18.85 UT.", 57983.85),
        ("Observations began on 2017 August 18.99 UT.", 57983.99),
        ("We observed the field on 2017-08-18.85 UT.", 57983.85),
        ("We observed on 2017 Aug 20.424 UT.", 57985.424),
        # An explicit clock time still wins, and a whole day is put at its
        # midday rather than its midnight.
        ("We observed on 2017 Aug 18 at 20:24 UT.", 57983.85),
        ("We observed on 2017 Aug 18 UT.", 57983.5),
    ],
)
def test_fractional_day_epoch(text: str, expected_mjd: float) -> None:
    extraction = CircularExtraction(
        circular_id=1,
        photometry=[PhotometryExt(filter="r", mag=20.0)],
        extraction_meta=ExtractionMeta(extractor="test"),
    )
    resolve_observation_epoch(extraction, text)
    assert extraction.photometry[0].obs_mjd == pytest.approx(expected_mjd, abs=1e-3)


def test_each_row_takes_the_offset_on_its_own_line():
    """GCN 45505 reported three epochs, each timed beside its magnitude.

    The circular-level rule refuses several distinct offsets as ambiguous; these
    are not ambiguous, because each sits in the clause with its measurement.
    """
    body = (
        "r = 20.92 +/- 0.19 AB (mid-time 38.66 min after the trigger);\n"
        "r = 20.46 +/- 0.19 AB (mid-time 2.30 hr after the trigger);\n"
        "r = 21.8 +/- 0.4 AB (mid-time 2.74 hr after the trigger).\n"
    )
    trigger = datetime(2026, 9, 3, 12, 36, 47, tzinfo=UTC)
    extraction = CircularExtraction(
        circular_id=45505,
        photometry=[
            PhotometryExt(filter="r", mag=20.92),
            PhotometryExt(filter="r", mag=20.46),
            PhotometryExt(filter="r", mag=21.8),
        ],
        extraction_meta=ExtractionMeta(extractor="test"),
    )
    resolve_inline_offsets(extraction, body, trigger)
    hours = [(row.obs_mjd - Time(trigger).mjd) * 24 for row in extraction.photometry]
    assert hours[0] == pytest.approx(38.66 / 60, abs=1e-3)
    assert hours[1] == pytest.approx(2.30, abs=1e-3)
    assert hours[2] == pytest.approx(2.74, abs=1e-3)


def test_an_offset_away_from_the_measurement_is_left_alone():
    # One offset in prose, magnitudes elsewhere: the per-row rule must not guess.
    body = "We observed 3 hours after the trigger.\nr = 20.9\nz = 21.4\n"
    extraction = CircularExtraction(
        circular_id=1,
        photometry=[PhotometryExt(filter="r", mag=20.9)],
        extraction_meta=ExtractionMeta(extractor="test"),
    )
    resolve_inline_offsets(extraction, body, datetime(2026, 9, 3, tzinfo=UTC))
    assert extraction.photometry[0].obs_mjd is None


def test_each_candidate_is_timed_from_its_own_paragraph():
    """GCN 45552: two candidates, each described with the time it was seen."""
    from circex.extract.timing import resolve_object_epochs
    from circex.schema import CircularExtraction, ExtractionMeta, PhotometryExt

    body = (
        "GOTO26jjg / AT 2026abfp is coincident with a galaxy. The source is "
        "detected with L = 20.58 at 09:02:46 UTC on 2026-09-11.\n\n"
        "GOTO26jjj is coincident with a galaxy. The source was covered in the "
        "single epoch reported above, beginning at 09:30:34 UTC on 2026-09-11.\n"
    )
    extraction = CircularExtraction(
        circular_id=45552,
        photometry=[
            PhotometryExt(object_name="AT 2026abfp", object_aliases=["GOTO26jjg"], mag=20.58),
            PhotometryExt(object_name="GOTO26jjj", mag=20.28),
        ],
        extraction_meta=ExtractionMeta(extractor="test", latency_ms=0.0),
    )
    assert len(resolve_object_epochs(extraction, body)) == 2
    assert [p.obs_time for p in extraction.photometry] == [
        "2026-09-11T09:02:46Z",
        "2026-09-11T09:30:34Z",
    ]


def test_a_paragraph_naming_two_objects_times_neither():
    from circex.extract.timing import resolve_object_epochs
    from circex.schema import CircularExtraction, ExtractionMeta, PhotometryExt

    body = "AT 2026aaa and AT 2026bbb were both observed at 09:02:46 UTC on 2026-09-11.\n"
    extraction = CircularExtraction(
        circular_id=1,
        photometry=[
            PhotometryExt(object_name="AT 2026aaa", mag=20.0),
            PhotometryExt(object_name="AT 2026bbb", mag=20.0),
        ],
        extraction_meta=ExtractionMeta(extractor="test", latency_ms=0.0),
    )
    assert resolve_object_epochs(extraction, body) == set()
    assert all(p.obs_time is None for p in extraction.photometry)


def test_a_stated_observing_window_dates_the_rows_it_covers():
    """RATIR gives the window the whole set of bands was stacked over rather
    than an epoch per row, so the rows take its mid-point."""
    from circex.extract.timing import resolve_stated_window
    from circex.schema import CircularExtraction, ExtractionMeta, PhotometryExt

    extraction = CircularExtraction(
        circular_id=19243,
        photometry=[
            PhotometryExt(filter="r", mag=23.84),
            PhotometryExt(filter="i", mag=23.29),
        ],
        extraction_meta=ExtractionMeta(extractor="test"),
    )
    resolve_stated_window(
        extraction,
        "observed from 2016/03 28.14 to 2016/03 28.39 UTC (17.98 to 24.15 hours "
        "after the BAT trigger)",
    )
    assert all(abs(r.obs_mjd - 57475.265) < 1e-6 for r in extraction.photometry)
    assert all(r.obs_time.startswith("2016-03-28T06:21") for r in extraction.photometry)


def test_two_windows_leave_the_rows_undated():
    """Which band came from which night is not something to guess at."""
    from circex.extract.timing import resolve_stated_window
    from circex.schema import CircularExtraction, ExtractionMeta, PhotometryExt

    extraction = CircularExtraction(
        circular_id=1,
        photometry=[PhotometryExt(filter="r", mag=23.8)],
        extraction_meta=ExtractionMeta(extractor="test"),
    )
    resolve_stated_window(
        extraction,
        "from 2016/03 28.14 to 2016/03 28.39 UTC and again from 2016/03 29.10 to 2016/03 29.20 UTC",
    )
    assert extraction.photometry[0].obs_mjd is None


def test_a_window_does_not_overwrite_an_epoch_a_row_already_has():
    from circex.extract.timing import resolve_stated_window
    from circex.schema import CircularExtraction, ExtractionMeta, PhotometryExt

    extraction = CircularExtraction(
        circular_id=1,
        photometry=[
            PhotometryExt(filter="r", mag=23.8, obs_mjd=57000.0, obs_time="2014-11-22T00:00:00Z")
        ],
        extraction_meta=ExtractionMeta(extractor="test"),
    )
    resolve_stated_window(extraction, "from 2016/03 28.14 to 2016/03 28.39 UTC")
    assert extraction.photometry[0].obs_mjd == 57000.0


def test_a_month_and_day_beside_a_magnitude_takes_the_year_from_publication():
    """The older tables write "Sep 25.171" against each row and leave the year
    to the reader, who has the circular's own date."""
    from datetime import UTC, datetime

    from circex.extract.timing import resolve_inline_dates
    from circex.schema import CircularExtraction, ExtractionMeta, PhotometryExt

    extraction = CircularExtraction(
        circular_id=2833,
        photometry=[
            PhotometryExt(filter="Rc", limiting_mag=18.9),
            PhotometryExt(filter="Ic", limiting_mag=20.6),
        ],
        extraction_meta=ExtractionMeta(extractor="test"),
    )
    body = (
        "Sep 25.171  16.44  Rc  300 x 4  >18.9   0.9m SARA\n"
        "Sep 25.191  16.89  Ic  300 x 4  >20.6   0.9m SARA"
    )
    resolve_inline_dates(extraction, body, datetime(2004, 11, 8, tzinfo=UTC))
    assert [r.obs_time[:10] for r in extraction.photometry] == [
        "2004-09-25",
        "2004-09-25",
    ]
    # each row keeps its own decimal day rather than sharing one epoch
    assert extraction.photometry[0].obs_mjd < extraction.photometry[1].obs_mjd


def test_a_december_report_published_in_january_takes_the_earlier_year():
    from datetime import UTC, datetime

    from circex.extract.timing import _year_for

    pair = _year_for("Dec 28.5", datetime(2005, 1, 6, tzinfo=UTC))
    assert pair is not None and pair[1].startswith("2004-12-28")


def test_a_date_a_season_before_publication_is_not_dated():
    """Reports follow their observation by weeks; a wider window only lets the
    year land wrong."""
    from datetime import UTC, datetime

    from circex.extract.timing import _year_for

    assert _year_for("Jan 5.0", datetime(2005, 11, 8, tzinfo=UTC)) is None


def test_acquisition_image_time_beats_the_spectrum_time():
    # GCN 45675: the magnitudes come off the acquisition frame at 03:51:03;
    # 04:00:42 is when the spectrum started, ten minutes later.
    text = (
        "The acquisition images, which started at 03:51:03 UT of 21 Sep 2026 "
        "(13h44m after the EP trigger) show the counterpart with the following "
        "photometry:\n\ng = 22.6 +/- 0.1\n\n"
        "Our observation started at 04:00:42 UT on 2026 September 21."
    )
    assert parse_acquisition_epoch(text) == (61304.16045138889, "2026-09-21T03:51:03Z")
    # The general parser still reads the spectrum, which is why the specific
    # one has to be consulted first.
    assert parse_observation_epoch(text)[1] == "2026-09-21T04:00:42Z"


def test_a_circular_without_an_acquisition_image_has_no_acquisition_epoch():
    text = "We observed the field on 2026-09-21 04:00:42 UT with X-shooter."
    assert parse_acquisition_epoch(text) is None


# ---- the trigger time is not an observation epoch ----

# GCN 46458 (SVOM/VT): T0 is the first datetime in the circular, and the table
# rows carry the exposures' own times.
_GCN_46458 = (
    "After the trigger by SVOM/ECLAIRs (sb26121602) at 2026-12-16T10:56:25 UTC(T0), "
    "SVOM performed an automatic slew on the burst location ( Zhao et al., GCN 46456). "
    "From a preliminary analysis of the 1-bit subimage and source list downloaded via "
    "the VHF network,  a credible optical candidate was detected within the SVOM/MXT\n"
    "(Zhao et al., GCN 46456) localization error circle.\n\n"
    "Details are presented below. This candidate was detected in both VT_R and VT_B. "
    "Its magnitudes are:\n \n"
    "| **date-obs (UTC)**  | **mid-time (t-T0)** | **exposure** | **VT_B mag(AB)** "
    "| **VT_R mag(AB)** |\n"
    "| ------------------- | ------------------- | ------------ | ---------------- "
    "| ---------------- |\n"
    "| 2026-12-16T11:02:39 | 9.73 min            | 6x70 s       | 19.46 \ufffd 0.10     "
    "| 18.70 \ufffd 0.01     |\n"
    "| 2026-12-16T11:09:39 | 16.73 min           | 6x70 s       | 20.03 \ufffd 0.20     "
    "| 19.21 \ufffd 0.01     |\n"
)
_SWIFT_TRIGGER_FIRST = (
    "Swift/BAT triggered on GRB 260101A at 2026-01-01 12:00:00 UT. We observed the "
    "field with the 1m telescope starting on 2026-01-01 21:05 UT and detect a source "
    "with r = 19.5 +/- 0.1."
)


def test_a_trigger_time_stated_first_is_not_the_observation_epoch() -> None:
    result = parse_observation_epoch(_GCN_46458)
    assert result is not None
    assert result[1] != "2026-12-16T10:56:25Z"
    # The first exposure's own start, from the table.
    assert result[1] == "2026-12-16T11:02:39Z"


def test_the_trigger_sentence_alone_states_no_observation_epoch() -> None:
    first_sentence = _GCN_46458.split(". From")[0]
    assert parse_observation_epoch(first_sentence) is None


def test_the_search_moves_past_the_trigger_to_the_exposure() -> None:
    result = parse_observation_epoch(_SWIFT_TRIGGER_FIRST)
    assert result is not None
    assert result[1] == "2026-01-01T21:05:00Z"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Clock first, with no verb required: the trigger still is not the epoch.
        (
            "Swift/BAT triggered on GRB 260101A at 12:00:00 UT on 2026-01-01. "
            "Observations started at 21:05 UT on 2026-01-01.",
            "2026-01-01T21:05:00Z",
        ),
        # "detected by <mission>" dates the trigger, "detected" alone does not.
        (
            "GRB 260101A was detected by Swift/BAT at 2026-01-01 12:00:00 UT. "
            "We obtained images beginning at 2026-01-01 13:10 UT.",
            "2026-01-01T13:10:00Z",
        ),
        # The mission named after the datetime.
        (
            "The burst was detected at 2026-01-01 12:00:00 UT by Fermi/GBM, and we "
            "observed it from 2026-01-01 14:00 UT.",
            "2026-01-01T14:00:00Z",
        ),
        # An offset from the trigger measures from it; the datetime is the exposure's.
        (
            "Observations began 2.4 hours after the BAT trigger at 2026-01-01 14:24 UT.",
            "2026-01-01T14:24:00Z",
        ),
        # A trigger time between the verb and the exposure time is stepped over.
        (
            "We observed GRB 260101A, which triggered BAT at 2026-01-01 12:00 UT, from "
            "2026-01-01 21:05 UT.",
            "2026-01-01T21:05:00Z",
        ),
        # GCN 45969: WXT spelled out is the trigger, and the FXT time the exposure.
        (
            "The X-ray transient EP261015a was detected by the Wide-field X-ray Telescope (WXT) "
            "onboard the Einstein Probe (EP) mission at 2026-10-15T13:15:36 UTC (Li et al., GCN "
            "45956). Follow-up observations with the Follow-up X-ray Telescope (FXT) onboard EP "
            "began at 2026-10-16T04:31:12 UTC, approximately 15.26 hours after the WXT trigger.",
            "2026-10-16T04:31:12Z",
        ),
    ],
)
def test_trigger_times_are_stepped_over(text: str, expected: str) -> None:
    result = parse_observation_epoch(text)
    assert result is not None
    assert result[1] == expected


def test_a_circular_stating_only_the_trigger_backfills_nothing() -> None:
    ex = CircularExtraction(
        circular_id=46458,
        photometry=[PhotometryExt(filter="VT_R", mag=18.70)],
        extraction_meta=ExtractionMeta(extractor="test"),
    )
    resolve_observation_epoch(ex, _GCN_46458.split(". From")[0])
    assert ex.photometry[0].obs_mjd is None


def test_the_stated_trigger_time() -> None:
    assert stated_trigger_time(_GCN_46458) == datetime(2026, 12, 16, 10, 56, 25, tzinfo=UTC)
    assert stated_trigger_time(_SWIFT_TRIGGER_FIRST) == datetime(2026, 1, 1, 12, tzinfo=UTC)
    assert stated_trigger_time("We observed on 2026-01-01 21:05 UT.") is None


@pytest.mark.parametrize(
    ("text", "trigger", "observed"),
    [
        # GCN 46470: the exposure time and its offset from T0 imply T0.
        (
            "The observation began at 2026-12-16T11:01:29 UTC, 304 seconds after T0, "
            "in the VT_B (400nm-650nm) and VT_R (650nm-1000nm) channels simultaneously.",
            datetime(2026, 12, 16, 10, 56, 25, tzinfo=UTC),
            "2026-12-16T11:01:29Z",
        ),
        # GCN 43203, with an "i.e.".
        (
            "The observation began at 2025-12-22T17:09:44 UTC, i.e. 238 seconds after T0, "
            "in the VT_B (400nm-650nm) and VT_R (650nm-1000nm) channels simultaneously.",
            datetime(2025, 12, 22, 17, 5, 46, tzinfo=UTC),
            "2025-12-22T17:09:44Z",
        ),
    ],
)
def test_a_trigger_time_implied_by_an_offset(text: str, trigger: datetime, observed: str) -> None:
    assert stated_trigger_time(text) == trigger
    # ... and the exposure time is still the observation epoch.
    result = parse_observation_epoch(text)
    assert result is not None and result[1] == observed


def test_stated_trigger_epochs_lists_each_one() -> None:
    epochs = stated_trigger_epochs(_GCN_46458)
    assert epochs == [pytest.approx(Time("2026-12-16T10:56:25", scale="utc").mjd, abs=1e-8)]


# ---- date-only epochs ----


def test_a_bare_date_is_midday_and_date_only() -> None:
    assert epoch_from_absolute("2026-12-16") == (61390.5, "2026-12-16")
    assert epoch_from_absolute("2026 Dec 16") == (61390.5, "2026-12-16")
    assert date_only_epoch("2026-12-16") == (61390.5, "2026-12-16")
    assert is_date_only("2026-12-16")


@pytest.mark.parametrize(
    "token",
    ["2026-12-16T00:00:00Z", "2026-12-16 00:00", "2026 Dec 16.0", "2026 Dec 16.47", "61390.0"],
)
def test_a_stated_time_of_day_is_not_date_only(token: str) -> None:
    pair = epoch_from_absolute(token)
    assert pair is not None and not is_date_only(pair[1])
    assert date_only_epoch(token) is None


def test_a_whole_mjd_without_a_decimal_point_names_a_day() -> None:
    assert epoch_from_absolute("61379") == (61379.5, "2026-12-05")
    assert date_only_pair(61379.47) == (61379.5, "2026-12-05")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # GCN 46548: the date, then the clock as a window.
        (
            "Our observations were carried out on 2026-12-21 from 13:17:57 to 13:27:51 UT "
            "(from ~123.6 to ~133.5 minutes after the EP-WXT trigger) under cloudy conditions.",
            "2026-12-21T13:17:57Z",
        ),
        # GCN 46464
        (
            "Our observations were carried out on 2026 Dec 16 from 11:27 to 12:27 UT, "
            "beginning 0.51 hours after the SVOM/ECLAIRs trigger.",
            "2026-12-16T11:27:00Z",
        ),
        # GCN 46389
        (
            "Our observations were carried out on 2026 Nov 27 from 16:55:58 to "
            "approximately 17:57 UT, beginning 18.86 hours after the EP/WXT trigger.",
            "2026-11-27T16:55:58Z",
        ),
        # GCN 46390
        (
            "Our observations were carried out on 2026 Nov 27 from 14:45:48 to "
            "approximately 15:49 UT, beginning 19.71 hours after the SVOM/ECLAIRs trigger.",
            "2026-11-27T14:45:48Z",
        ),
    ],
)
def test_a_time_of_day_written_after_the_date_completes_it(text: str, expected: str) -> None:
    result = parse_observation_epoch(text)
    assert result is not None
    assert result[1] == expected


def test_an_mjd_written_after_the_date_completes_it() -> None:
    # GCN 46410
    text = (
        "The 40-cm Seisi Lulin Telescope (SLT) at Lulin Observatory, Taiwan, observed "
        "the transient on 2026 December 5 at MJD 61379.470, corresponding to 4.345 days "
        "after the GRB trigger."
    )
    result = parse_observation_epoch(text)
    assert result is not None
    assert result[0] == pytest.approx(61379.470)


def test_an_mjd_on_another_day_does_not_complete_a_date() -> None:
    result = parse_observation_epoch(
        "We observed the transient on 2026 December 5 at MJD 61390.47."
    )
    assert result == (61379.5, "2026-12-05")


def test_a_time_stated_later_for_the_same_day_completes_a_bare_date() -> None:
    text = (
        "Observations were carried out on 2026-12-16 with the 2m telescope. "
        "The first frame started at 2026-12-16 11:27 UT."
    )
    result = parse_observation_epoch(text)
    assert result is not None and result[1] == "2026-12-16T11:27:00Z"


def test_a_date_with_no_time_anywhere_backfills_a_flagged_epoch() -> None:
    ex = CircularExtraction(
        circular_id=34843,
        photometry=[PhotometryExt(filter="r", mag=20.0)],
        extraction_meta=ExtractionMeta(extractor="test"),
    )
    resolve_observation_epoch(ex, "ATCA observed the burst on 2023-09-11 UT.")
    row = ex.photometry[0]
    assert (row.obs_mjd, row.obs_time, row.obs_mjd_error) == (60198.5, "2023-09-11", 0.5)


def test_a_backfilled_clock_time_carries_no_uncertainty() -> None:
    ex = CircularExtraction(
        circular_id=46389,
        photometry=[PhotometryExt(filter="J", limiting_mag=19.63)],
        extraction_meta=ExtractionMeta(extractor="test"),
    )
    resolve_observation_epoch(
        ex, "Our observations were carried out on 2026 Nov 27 from 16:55:58 to 17:57 UT."
    )
    row = ex.photometry[0]
    assert row.obs_time == "2026-11-27T16:55:58Z"
    assert row.obs_mjd_error is None


def test_a_date_column_with_no_time_gives_flagged_rows() -> None:
    body = "Date        Filter  Mag     Err\n2024-01-02  r       20.42   0.05\n"
    r = RegexExtractor().extract(Circular(circular_id=1, subject="", body=body))
    (row,) = r.photometry
    assert (row.obs_mjd, row.obs_time, row.obs_mjd_error) == (60311.5, "2024-01-02", 0.5)


def test_apply_epoch_sets_and_clears_the_flag() -> None:
    row = PhotometryExt(filter="r", mag=20.0)
    apply_epoch(row, (61390.5, "2026-12-16"))
    assert row.obs_mjd_error == 0.5
    apply_epoch(row, (61390.477, "2026-12-16T11:27:00Z"))
    assert row.obs_mjd_error is None


# ---- what is not an exposure time, found across the December 2026 circulars ----


def test_a_mission_launch_date_is_not_an_observation_epoch() -> None:
    # The boilerplate closing every EP circular (GCN 46282); with the trigger
    # time stepped over, nothing else in it dates an exposure.
    text = (
        "The transient triggered EP-WXT (ID: 01709322538) at 2026-11-15T00:22:13 (UTC).\n\n"
        "Launched on January 9, 2024, EP is a space X-ray observatory to monitor the "
        "soft X-ray sky."
    )
    assert parse_observation_epoch(text) is None


def test_the_ends_of_a_data_span_are_not_an_observation_epoch() -> None:
    # GCN 46402 (Fermi-LAT)
    text = (
        "A new 6.0 sigma excess of gamma rays was detected in an analysis of the "
        "integrated LAT data (100 MeV - 1 TeV) between 2008-08-04 and 2026-11-23."
    )
    assert parse_observation_epoch(text) is None


def test_two_observations_are_not_a_span() -> None:
    # GCN 46420: "and" joins two exposures here, so the first one stands.
    text = (
        "The first and second ToO observations started at 2026-12-06T10:08:15.917 UTC "
        "and 2026-12-07T23:22:58.917 UTC, about 15.18 hr and 28.43 hr post trigger."
    )
    result = parse_observation_epoch(text)
    assert result is not None and result[1].startswith("2026-12-06T10:08:15")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # GCN 46258 (MASTER): an offset from the trigger, then the exposure's time.
        (
            "MASTER-Kislovodsk robotic telescope was pointed to the GRB261113.60 16 sec "
            "after notice time and 74 sec after trigger time at 2026-11-13 14:32:14 UT. "
            "On our first (10s exposition) image the error box is covered.",
            "2026-11-13T14:32:14Z",
        ),
        # GCN 46405: the trigger named again inside a bracketed aside.
        (
            "MASTER-Tavrida started inspect of the Fermi GRB261204.20 (trigger No "
            "818052300,22h 43m 57.36s , +35d 11m 31.2s, R=4.93) errorbox 29640 sec after "
            "trigger time at 2026-12-04 12:58:55 UT, with upper limit up to 19.1.",
            "2026-12-04T12:58:55Z",
        ),
        # GCN 46547: the offset comes after the datetime.
        (
            "We obtained g-band images with the Xinglong 2.16-m telescope. The stack "
            "midpoint was on 2026 December 21 at 12:11:26 UT, 0.95 h after the EP/WXT "
            "trigger (Ni et al., GCN Circ. 46546).",
            "2026-12-21T12:11:26Z",
        ),
    ],
)
def test_an_exposure_dated_from_the_trigger_is_read(text: str, expected: str) -> None:
    result = parse_observation_epoch(text)
    assert result is not None
    assert result[1] == expected


def test_a_t_minus_t0_column_header_does_not_make_its_rows_trigger_times() -> None:
    # GCN 46522: the "t_mid-T0" header measures from the trigger, it does not date it.
    text = (
        "The observation details are as follows.\n\n"
        "Date       UT_start  t_mid-T0  exp.  filter obj   +/- err  UL    tel.\n"
        "2026-12-18 19:51:10  0.20057   2*300 Rc     20.99 +/- 0.09 22.5  1-m\n"
    )
    result = parse_observation_epoch(text)
    assert result is not None and result[1] == "2026-12-18T19:51:10Z"


# ---- what dates the trigger, and what only counts from it (Fritz report) ----

# GCN 44828 (LAST): the first epoch is dated with its offset from T0, and a
# pre-discovery limit is dated with an offset back from it.
_GCN_44828 = (
    "Observations of GRB 260604C were taken over 4 sequential epochs in clear band "
    "(similar to the Gaia Bp band). The first epoch began at 2026-06-04 20:35:04 UTC "
    "(T-T0 = 0.275 h). Each epoch consists of 20x20s exposures per telescope.\n\n"
    "We detect one credible optical transient within the field reported by SVOM "
    "(Gotz et al, GCN 44823) consistent with the position of AT 2026ofi (TNS Report "
    "No. 307026) reported by MASTER (Lipunov et al, GCN 44827). The transient is well "
    "detected within each epoch and shows a rapid decay, consistent with afterglow "
    "emission.\n\n"
    "| Tmid-T0 (h)  | Mag (AB)       |\n"
    "| ------------ | -------------- |\n"
    "| 0.33         | 16.42 +/- 0.02 |\n"
    "| 0.45         | 16.63 +/- 0.02 |\n"
    "| 0.57         | 16.85 +/- 0.02 |\n"
    "| 0.75         | 17.12 +/- 0.02 |\n\n"
    "Previous observations of the field yield no detections on the source positions "
    "up to 2026-06-01 20:46:47 UTC (T0-T = 3d) with a 5-sigma limiting magnitude of "
    "20.15 (AB).\n"
)


def test_a_t0_followed_by_a_sign_does_not_mark_a_trigger_time() -> None:
    # "(T0-T = 3d)" counts back from the trigger; the datetime before it is the
    # last pre-discovery image. T0 is the one the first epoch's offset implies.
    assert stated_trigger_time(_GCN_44828) == datetime(2026, 6, 4, 20, 18, 34, tzinfo=UTC)


@pytest.mark.parametrize("mark", ["(T0-T = 3d)", "(T0−3 d)", "(T0 – 3 d)", "(T0 - 3 d)"])
def test_no_sign_or_dash_after_t0_makes_it_a_trigger_mark(mark: str) -> None:
    text = f"No detections on the source position up to 2026-06-01 20:46:47 UTC {mark}."
    assert stated_trigger_time(text) is None


def test_gcn_44828_rows_are_timed_from_the_implied_trigger() -> None:
    extraction = RegexExtractor().extract(
        Circular(circular_id=44828, subject="GRB 260604C: LAST detection", body=_GCN_44828)
    )
    # The gold label puts them at T0 = 20:20:00 plus each mid-time; the T0 the
    # circular implies is 20:18:34, so each is 86 s earlier.
    gold = [
        "2026-06-04T20:39:48",
        "2026-06-04T20:47:00",
        "2026-06-04T20:54:12",
        "2026-06-04T21:05:00",
    ]
    got = [r.obs_mjd for r in extraction.photometry]
    want = [Time(t, scale="utc").mjd for t in gold]
    assert got == [pytest.approx(w, abs=2 / 1440) for w in want]


def test_pre_trigger_data_is_not_the_trigger() -> None:
    # GCN 46404: ATLAS's pre-trigger stack and GOTO's last non-detection.
    text = (
        "In pre-trigger stacked ATLAS data (forced photometry service, Shingles et al. "
        "(2021)) taken between 2026-11-30 19:37:18 UT and 2026-11-30 20:07:04 UT "
        "(t0 -7.38h) we do not detect a transient with a 5-sigma limit m_o > 20.3 mag."
    )
    assert stated_trigger_epochs(text) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "The last non-detection before the trigger was at 2026-11-30 10:11:52 UT, "
            "with L > 20.44 mag.",
            "2026-11-30T10:11:52Z",
        ),
        (
            "The optical afterglow of GRB 261216B was detected by Swift/UVOT at "
            "2026-12-16 11:02:00 UT with white = 18.52 +/- 0.10 mag.",
            "2026-12-16T11:02:00Z",
        ),
        (
            "The X-ray afterglow was detected at 2026-12-16 11:09:00 UT by EP-FXT.",
            "2026-12-16T11:09:00Z",
        ),
    ],
)
def test_follow_up_and_pre_trigger_exposures_are_not_trigger_times(
    text: str, expected: str
) -> None:
    assert stated_trigger_epochs(text) == []
    result = parse_observation_epoch(text)
    assert result is not None and result[1] == expected


@pytest.mark.parametrize(
    "text",
    [
        "The field was imaged by ZTF 2 hours before the Fermi/GBM trigger time of "
        "2026-12-16 10:56:25 UT. We detect nothing to r > 20.5.",
        "Prior to the Swift/BAT trigger at 2026-12-16 10:56:25 UT, the field was observed "
        "by ATLAS. We report o > 19.5 mag.",
    ],
)
def test_a_trigger_time_an_exposure_came_before_still_dates_the_trigger(text: str) -> None:
    # "Before the trigger" makes what precedes it an exposure, not the trigger
    # time it hangs on.
    assert stated_trigger_time(text) == datetime(2026, 12, 16, 10, 56, 25, tzinfo=UTC)
    assert parse_observation_epoch(text) is None


def test_a_high_energy_trigger_instrument_still_dates_the_trigger() -> None:
    for text in (
        "GRB 261216B was detected by Swift/BAT at 2026-12-16 10:56:25 UT.",
        "GRB 261216B was detected by Fermi-LAT at 2026-12-16 10:56:25 UT.",
        "The burst was detected at 2026-12-16 10:56:25 UT by SVOM/ECLAIRs.",
    ):
        assert stated_trigger_time(text) == datetime(2026, 12, 16, 10, 56, 25, tzinfo=UTC)


def test_a_citation_does_not_end_the_sentence_before_its_date() -> None:
    # "et al. GCN" is a citation, not a sentence end, as it was before.
    body = (
        "We observed the afterglow of GRB 261221A (Smith et al. GCN 46546) with the "
        "NOT/ALFOSC on 2026-12-21 13:17:57 UT. The afterglow has r = 21.05 +/- 0.10 mag (AB)."
    )
    extraction = RegexExtractor().extract(
        Circular(circular_id=1, subject="GRB 261221A: NOT optical observations", body=body)
    )
    assert [r.obs_time for r in extraction.photometry] == ["2026-12-21T13:17:57Z"]


# GCN 46523: the trigger is the only full datetime, then a T-T0 column.
_GCN_46523 = (
    "We observed the position of the Einstein Probe WXT trigger 01709323380 (T0 = "
    "2026-12-20 00:06:32 UT) with the D50 and SBT telescopes at Ondrejov and the "
    "FRAM-ORM telescope at La Palma. The telescopes reacted automatically to the alert "
    "and obtained a series of unfiltered images starting at 00:13:21 UT (D50), 00:13:24 "
    "UT (FRAM-ORM) and 00:13:48 UT (SBT), i.e. ~7 min after the trigger.\n\n"
    "We do not detect any new source within the WXT error circle (RA, Dec (J2000) = "
    "96.414, +64.556 deg, r = 3.1'), either in single images or in the combined frames, "
    "when comparing to the ATLAS-RefCat2 and Pan-STARRS catalogues. We obtain the "
    "following 3-sigma limits in the combined frames:\n\n"
    "Telescope   T-T0 (start-end)   Limit\n"
    "D50         6.8-31.1 min       CR > 21.6\n"
    "FRAM-ORM    7.8-36.0 min       CR > 20.1  (first two 20 s frames not included in the sum)\n"
    "SBT         7.3-20.0 min       CR > 19.1\n"
)


def test_gcn_46523_limits_are_timed_from_t0_and_their_t_minus_t0_column() -> None:
    extraction = RegexExtractor().extract(
        Circular(circular_id=46523, subject="EP-WXT trigger 01709323380", body=_GCN_46523)
    )
    t0 = Time("2026-12-20T00:06:32", scale="utc").mjd
    # Each stack at the middle of its own window.
    mids = [(6.8 + 31.1) / 2, (7.8 + 36.0) / 2, (7.3 + 20.0) / 2]
    assert [r.limiting_mag for r in extraction.photometry] == [21.6, 20.1, 19.1]
    assert [r.obs_mjd for r in extraction.photometry] == [
        pytest.approx(t0 + m / 1440, abs=1e-6) for m in mids
    ]


def test_a_bare_time_of_day_is_dated_from_t0_and_rolls_over_midnight() -> None:
    body = (
        "We observed the position of the Einstein Probe WXT trigger 01709323380 (T0 = "
        "2026-12-19 23:58:10 UT) with the D50 telescope. The telescope obtained a series "
        "of unfiltered images starting at 00:13:21 UT. We obtain CR > 21.6."
    )
    ex = CircularExtraction(
        circular_id=1,
        photometry=[PhotometryExt(filter="CR", limiting_mag=21.6)],
        extraction_meta=ExtractionMeta(extractor="test"),
    )
    resolve_observation_epoch(ex, body)
    assert ex.photometry[0].obs_time == "2026-12-20T00:13:21Z"


def test_a_bare_time_of_day_shortly_before_t0_stays_on_its_date() -> None:
    body = (
        "GRB 261216B was triggered by SVOM/ECLAIRs (T0 = 2026-12-16T10:56:25 UTC). GWAC "
        "monitored the field from 10:54:18 UT and gives G > 14.4."
    )
    ex = CircularExtraction(
        circular_id=1,
        photometry=[PhotometryExt(filter="G", limiting_mag=14.4)],
        extraction_meta=ExtractionMeta(extractor="test"),
    )
    resolve_observation_epoch(ex, body)
    assert ex.photometry[0].obs_time == "2026-12-16T10:54:18Z"


@pytest.mark.parametrize(
    "observed",
    [
        "EP261220a was detected at T0 = 2026-12-20 00:06:32 UT. On Dec 22 we observed the "
        "field with the D50 telescope starting at 20:13 UT.",
        "EP261220a was detected at T0 = 2026-12-20 00:06:32 UT. Two nights later we "
        "observed the field with the D50 telescope starting at 20:13 UT.",
    ],
)
def test_a_time_of_day_put_on_another_day_is_not_dated_from_t0(observed: str) -> None:
    ex = CircularExtraction(
        circular_id=1,
        photometry=[PhotometryExt(filter="CR", limiting_mag=20.1)],
        extraction_meta=ExtractionMeta(extractor="test"),
    )
    resolve_observation_epoch(ex, observed + "\n\nWe obtain CR > 20.1 mag.")
    assert ex.photometry[0].obs_mjd is None


@pytest.mark.parametrize(
    "observed",
    [
        # The telescope named after the trigger makes the date in its clause
        # the exposure's, and the time written after it completes it.
        "We observed the position of the Einstein Probe WXT trigger 01709323380 (T0 = "
        "2026-12-20 00:06:32 UT) with the D50 telescope on 2026-12-22, starting at 20:13 UT.",
        "We observed the position of the Einstein Probe WXT trigger 01709323380 (T0 = "
        "2026-12-20 00:06:32 UT) with the D50 telescope on 2026-12-22. The series of "
        "images started at 20:13 UT.",
    ],
)
def test_a_time_of_day_put_on_its_own_date_is_read_on_that_date(observed: str) -> None:
    ex = CircularExtraction(
        circular_id=1,
        photometry=[PhotometryExt(filter="CR", limiting_mag=20.1)],
        extraction_meta=ExtractionMeta(extractor="test"),
    )
    resolve_observation_epoch(ex, observed + "\n\nWe obtain CR > 20.1 mag.")
    assert ex.photometry[0].obs_time == "2026-12-22T20:13:00Z"
    assert ex.photometry[0].obs_mjd_error is None


def test_a_time_of_day_beside_its_own_rolled_over_date_is_still_dated_from_t0() -> None:
    # T0's own date, and the next day the time rolls over to, are no other day.
    body = (
        "EP261219a was detected at T0 = 2026-12-19 23:58:10 UT. On Dec 20 the D50 "
        "telescope obtained a series of unfiltered images starting at 00:13:21 UT. "
        "We obtain CR > 21.6."
    )
    ex = CircularExtraction(
        circular_id=1,
        photometry=[PhotometryExt(filter="CR", limiting_mag=21.6)],
        extraction_meta=ExtractionMeta(extractor="test"),
    )
    resolve_observation_epoch(ex, body)
    assert ex.photometry[0].obs_time == "2026-12-20T00:13:21Z"


# GCN 46370 (ZTF): one candidate, its first detection dated in the paragraph about it.
_GCN_46370 = (
    "We started observations in the g- and r-band beginning at 2026-11-24 01:35 UTC, "
    "approximately 18.7 hours after event time. We covered 82.6% (5.3 sq deg) of the "
    "reported localization region.\n\n"
    "+---------------------------------------------------------------------------------+\n"
    "| ZTF Name     | IAU Name   | RA (deg)    | DEC (deg)   | Filter | Mag   | MagErr |\n"
    "+---------------------------------------------------------------------------------+\n"
    "| ZTF26accqpcr | AT2026ahvn | 320.8718982 | +25.3739940 | r      | 19.29 | 0.05   |\n"
    "+---------------------------------------------------------------------------------+\n\n"
    "\n"
    "ZTF26accqpcr was first detected on 2026-10-20 at a r-band magnitude of 20.3, about "
    "a month before the neutrino arrival. It rose to about 18.6 mag within about 18 days "
    "and has since been fading, while reddening from about g-r=0.2 to g-r=1.3.\n"
)


def test_a_date_stated_beside_another_magnitude_does_not_time_the_row() -> None:
    extraction = RegexExtractor().extract(
        Circular(circular_id=46370, subject="IceCube-261123A: ZTF candidate", body=_GCN_46370)
    )
    (row,) = extraction.photometry
    assert row.mag == 19.29
    assert row.obs_time == "2026-11-24T01:35:00Z"
    assert row.obs_mjd_error is None


def test_a_date_stated_beside_the_rows_own_magnitude_still_times_it() -> None:
    body = _GCN_46370.replace("a r-band magnitude of 20.3", "a r-band magnitude of 19.29")
    extraction = RegexExtractor().extract(
        Circular(circular_id=46370, subject="IceCube-261123A: ZTF candidate", body=body)
    )
    assert extraction.photometry[0].obs_time == "2026-10-20"


def test_a_date_stated_beside_the_rows_rounded_magnitude_still_times_it() -> None:
    from circex.extract.timing import resolve_object_epochs

    # The prose rounds the table's 19.29 to 19.3; it is still this row's value.
    body = (
        "We report two candidates in the GOTO field of GRB 261201A.\n\n"
        "AT2026aaa was observed on 2026-12-01 10:00:00 UT with L = 19.3 +/- 0.1 mag.\n\n"
        "AT2026bbb was observed on 2026-12-02 11:00:00 UT and has L = 20.10.\n"
    )
    extraction = CircularExtraction(
        circular_id=1,
        photometry=[
            PhotometryExt(object_name="AT2026aaa", filter="L", mag=19.29),
            PhotometryExt(object_name="AT2026bbb", filter="L", mag=20.10),
        ],
        extraction_meta=ExtractionMeta(extractor="test"),
    )
    resolve_object_epochs(extraction, body)
    assert [r.obs_time for r in extraction.photometry] == [
        "2026-12-01T10:00:00Z",
        "2026-12-02T11:00:00Z",
    ]


# ---- epochs the PR #6 review found lost or misplaced ----

# GCN 43811 (DDOTI): the opening sentence dates the night, 200 characters of
# citation and site after its verb; the next sentence gives the time of day.
_GCN_43811 = (
    "We observe the field of GRB 260223A (Fermi Team, GCN Circ. 43808) with the "
    "DDOTI/OAN wide-field imager at the Observatorio Astronómico Nacional on Sierra "
    "San Pedro Mártir (http://ddoti.astroscu.unam.mx) on the night of 2026-02-23 UTC. "
    "DDOTI observed from 04:26 UTC to 04:36 UTC (T+14.9 minutes to T+25.3 minutes "
    "after the trigger), with a total exposure time of 8 minutes.\n\n"
    "Comparing our observations with the USNO-B1 and Pan-STARRS PS1 DR2 catalogues, "
    "we detect an uncatalogued fading source at:\n\n"
    "RA = 07:24:21.20 (111.0883 deg)\nDEC = -29:25:04.4 (-29.4179 deg)\n\n"
    "at a preliminary AB magnitude of:\n\nw = 18.30 +/- 0.13\n\nat T + 14.9 minutes."
)


def test_gcn_43811_detection_is_dated_from_its_night_and_time_of_day() -> None:
    extraction = RegexExtractor().extract(
        Circular(circular_id=43811, subject="GRB 260223A: DDOTI Optical Candidate", body=_GCN_43811)
    )
    (row,) = extraction.photometry
    assert (row.filter, row.mag) == ("w", 18.30)
    # 2026-02-23 04:26 UTC, which is also T0 + 14.9 min.
    assert row.obs_time == "2026-02-23T04:26:00Z"
    assert row.obs_mjd_error is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # GCN 39370: the time of day is a paragraph after the date.
        (
            "We observed the field of GRB 250217C detected by Fermi/GBM (Fermi GBM Team "
            "et al., GCN 39357), with the DDOTI/OAN wide-field imager on the night of "
            "2025-02-19 UTC.\n\nDDOTI observed the whole IPN error box reported by "
            "Kozyrev et al. (GCN 39365) from 03:31 UTC to 04:37 UTC (from T+27.6 to "
            "T+28.7 hours after the event) with a total exposure of 48 minutes.",
            "2025-02-19T03:31:00Z",
        ),
        # GCN 40117: the UT follows the end of the range, not its start.
        (
            "We imaged the field of GRB 250407A with the DDRAGO wide-field imager on the "
            "night of 2025-04-08 UTC.\n\nWe observed from 03:01 to 03:53 UTC (11.21 to "
            "12.09 hours after the trigger) and obtained 20 minutes of exposure.",
            "2025-04-08T03:01:00Z",
        ),
        # GCN 40620: a later mention of the previous night is another day.
        (
            "We continued our follow-up campaign of GRB 250602A with the DDOTI/OAN "
            "wide-field imager on the night of 2025-06-03 UTC.\n\nDDOTI observed the "
            "Fermi/LAT error region, from 03:51 UTC to 05:01 UTC (from T+24.7 h to "
            "T+ 25.9 h after the trigger).\n\nUnfortunately, the Fermi/LAT error region "
            "was not included in the field observed on the night of 2025-06-02 UTC.",
            "2025-06-03T03:51:00Z",
        ),
    ],
)
def test_a_night_is_completed_by_the_start_its_text_goes_on_to_give(
    text: str, expected: str
) -> None:
    result = parse_observation_epoch(text)
    assert result is not None and result[1] == expected


def test_a_night_written_as_two_dates_is_left_date_only() -> None:
    # Which of the two dates "01:10 UT" falls on is not said.
    text = (
        "We observed the field on the night of 2025-02-18/19. The observations ran "
        "from 01:10 UT to 02:00 UT."
    )
    result = parse_observation_epoch(text)
    assert result is not None and is_date_only(result[1])


def test_a_start_after_another_day_is_named_does_not_complete_a_date() -> None:
    text = (
        "We observed the field on the night of 2025-02-18 UTC. Two nights later we "
        "observed again from 01:10 UT."
    )
    result = parse_observation_epoch(text)
    assert result is not None and result[1] == "2025-02-18"


def test_bracketed_citations_do_not_count_toward_a_verbs_reach() -> None:
    # GCN 42241: a hundred characters of citations and a URL between verb and date.
    text = (
        "We observed the field of GRB 251013C detected by Fermi/GBM (Fermi GBM Team, "
        "GCN Circ. 42221) and SVOM/ECLAIRS (Rakotondrainibe et al., GCN Circ. 42222) "
        "with the DDOTI wide-field imager at the Observatorio Astronómico Nacional on "
        "Sierra San Pedro Mártir (http://ddoti.astroscu.unam.mx) from 2025-10-14 02:41 "
        "to 03:08 (8.80 to 9.45 hours after the trigger) and obtained a total of 23 "
        "minutes of exposure in the w filter."
    )
    result = parse_observation_epoch(text)
    assert result is not None and result[1] == "2025-10-14T02:41:00Z"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # GCN 39062: "triggered" in the clause, the offset after the datetime.
        (
            "The Gravitational-wave Optical Transient Observer (GOTO; Steeghs et al. "
            "2022, Dyer et al. 2024) covered the field of Fermi and Swift triggered GRB "
            "250128B (GCN 39057, 39058) at 2025-01-28 17:36:35 UT (+1.23h post-trigger).",
            "2025-01-28T17:36:35Z",
        ),
        # GCN 40059: the offset follows the time of day the date runs into.
        (
            "We observed the field of GRB 250327B (Bouchet et al., GCN 39888) detected "
            "by SVOM/ECLAIRs with the 0.5m Virgin Island Robotic Telescope (VIRT) on "
            "2025-03-28 starting at 06:52:58.6 (T-mid ~ T0 + 10.5 hrs).",
            "2025-03-28T06:52:58.600000Z",
        ),
        # GCN 40493: a time of day written after a "UT".
        (
            "GOTO performed a targeted observation in response to Swift/Burst Alert "
            "Telescope (BAT)-triggered GRB 250520A (Eyles-Ferris et al. GCN 40491) at "
            "2025-05-20 UT 02:46:48 (4.54 minutes after trigger).",
            "2025-05-20T02:46:48Z",
        ),
        # GCN 41276: the offset follows the end of the range.
        (
            "GOTO serendipitously observed the field of EP-WXT triggered event (trigger "
            "06800000803) at 2025-08-08 from 00:14:45 to 01:24:04 UT (from 43.89 min "
            "to 1.89 hours after the trigger, respectively).",
            "2025-08-08T00:14:45Z",
        ),
        # GCN 40755: "respectively" opens the aside.
        (
            "GOTO performed the targeted observations of the field of EP-WXT trigger "
            "01709178975 (Chen, et al., 40754) on 2025-06-17 from 11:35:33 to 11:47:07 UT "
            "(respectively from 13.46 mins to 25.03 mins after the trigger).",
            "2025-06-17T11:35:33Z",
        ),
        # GCN 45912: "mean epoch" names the epoch, a sentence after the verb.
        (
            "We observed again the position of the Swift and Fermi GRB 261010A (Lien et "
            "al., GCN 45889; Palafox & Jameson, GCN 45911) using the Nordic Optical "
            "Telescope (NOT) equipped with the ALFOSC imager. A total of 6x300 s were "
            "secured in the SDSS r band, with a mean epoch 2026 Oct 11.85154 UT "
            "(25.152 hr after trigger).",
            "2026-10-11T20:26:13.056Z",
        ),
    ],
)
def test_a_datetime_given_with_its_offset_from_the_trigger_is_an_exposure(
    text: str, expected: str
) -> None:
    result = parse_observation_epoch(text)
    assert result is not None and result[1] == expected
    # It may imply the trigger time; it is not one.
    assert all(abs(t - result[0]) > 1e-6 for t in stated_trigger_epochs(text))


def test_an_exposure_redefined_as_t0_implies_the_trigger_before_it() -> None:
    # GCN 40019: MXT's "T0" is the start of its own exposure, 183 s after Tb.
    text = (
        "GRB 250402A (Chen et al. GCN 40014) was observed by SVOM/MXT after an "
        "automatic SVOM slew starting at T0 = 2025-04-02T23:10:59.278 (183s after "
        "trigger time Tb)."
    )
    result = parse_observation_epoch(text)
    assert result is not None and result[1] == "2025-04-02T23:10:59.278000Z"
    assert stated_trigger_time(text) == datetime(2025, 4, 2, 23, 7, 56, 278000, tzinfo=UTC)


def test_an_offset_in_a_later_clause_about_another_instrument_keeps_the_trigger() -> None:
    text = (
        "Swift/BAT triggered on GRB 260101A at 2026-01-01 12:00:00 UT, and XRT began "
        "observing the field 93 s after the trigger."
    )
    assert stated_trigger_time(text) == datetime(2026, 1, 1, 12, tzinfo=UTC)
    assert parse_observation_epoch(text) is None


def test_the_telescope_named_after_the_trigger_makes_the_date_the_exposures() -> None:
    # GCN 42546.
    text = (
        "We observed the field of the new transient event EP251102a (Trigger ID: "
        "11900459650) detected by the Einstein Probe Wide-field X-ray Telescope "
        "(EP-WXT) with the Las Cumbres Observatory (LCO) network in the r-band on "
        "2025-11-03 08:33:04. The total exposure time was 6x300s."
    )
    result = parse_observation_epoch(text)
    assert result is not None and result[1] == "2025-11-03T08:33:04Z"


def test_a_high_energy_instrument_named_after_the_trigger_still_dates_it() -> None:
    text = (
        "GRB 261216B was detected by Swift with the Burst Alert Telescope at "
        "2026-12-16 10:56:25 UT."
    )
    assert stated_trigger_time(text) == datetime(2026, 12, 16, 10, 56, 25, tzinfo=UTC)


def test_an_instrument_that_detected_the_burst_dates_the_trigger() -> None:
    # GCN 46467: "detected" is a verb, but the trigger instrument doing it wins.
    text = (
        "SVOM/ECLAIRS detected GRB 261216B on 2026-12-06 at 10:56:25 UTC (GCN 46456). "
        "There was no Fermi-GBM on-board trigger."
    )
    assert stated_trigger_time(text) == datetime(2026, 12, 6, 10, 56, 25, tzinfo=UTC)
    assert parse_observation_epoch(text) is None


def test_a_date_something_happened_before_is_not_an_epoch() -> None:
    # GCN 45661: the WXT flux is compared with a detection before that date.
    text = (
        "The estimated flux in the 0.5-4 keV band is around 1.4 x 10^-10 erg/cm^2/s, "
        "which is an order of magnitude higher than the previous detection before "
        "2026-09-14."
    )
    assert parse_observation_epoch(text) is None


def test_an_exposure_that_did_not_start_until_a_time_starts_then() -> None:
    # GCN 46479: "until" here dates the FXT exposure, not a bound.
    text = (
        "Due to the earth elevation angle constraints, the autonomous follow-up "
        "observation with the Follow-up X-ray Telescope (FXT) on board EP did not start "
        "until 2026-12-16T12:51:21 (UTC), 2733 s after T0."
    )
    result = parse_observation_epoch(text)
    assert result is not None and result[1] == "2026-12-16T12:51:21Z"


# ---- each row's own epoch, and dates that are not the rows' ----


def _rows(body: str, subject: str, created: str | None = None):
    created_on = int(datetime.fromisoformat(created).timestamp() * 1000) if created else None
    circular = Circular(circular_id=1, subject=subject, body=body, created_on=created_on)
    return RegexExtractor().extract(circular).photometry


def _times(body: str, subject: str, created: str | None = None):
    return {
        (r.mag if r.mag is not None else r.limiting_mag): r.obs_time
        for r in _rows(body, subject, created)
    }


def _mjds(body: str, subject: str):
    return {
        (r.mag if r.mag is not None else r.limiting_mag): r.obs_mjd for r in _rows(body, subject)
    }


@pytest.mark.parametrize(
    ("subject", "body", "want"),
    [
        # GCN 42269: a "(JD)" column the whitespace table parser leaves unread.
        (
            "GRB 251013C",
            "The observations started at 20:04:39 UT of 2025/10/13.\n\n"
            "  (JD)\t \t   Mag     Err       Filter\t\n"
            "2460962.3649074\t 17.259\t  0.101\t      V\n"
            "2460962.3374884\t 16.576\t  0.044\t      V\n",
            {17.259: "2025-10-13T20:45:28", 16.576: "2025-10-13T20:05:58"},
        ),
        # GCN 43657: "Time (MJD)" in a pipe table.
        (
            "GRB 260208A",
            "We obtained a series of g- and r-band images beginning at 2026-02-08T10:43:17 "
            "(5.6 hours after the burst trigger time).\n\n"
            "Time (MJD)  | Filter | Magnitude\n"
            "61079.44815970 | g | 19.05 ± 0.05 \n"
            "61079.52940970 | r | 19.11 ± 0.05 \n",
            {19.05: "2026-02-08T10:45:20", 19.11: "2026-02-08T12:42:20"},
        ),
        # GCN 41431: a "DATE-OBS (Start_time)" column.
        (
            "GRB 250818B",
            "DATE-OBS (Start_time)   T-T0 (hrs)    Filter    Exp (s)     Magnitude (AB)\n"
            "2025-08-19 00:51:24 UT    21.37         g'        6x450s      21.39 ± 0.09\n"
            "2025-08-19 01:36:43 UT    22.13         r'        6x400s      21.58 ± 0.47\n",
            {21.39: "2025-08-19T00:51:24", 21.58: "2025-08-19T01:36:43"},
        ),
        # GCN 44119: the date in one column and its time of day in the next.
        (
            "GRB 260310A",
            "|    Date    |  Start_UT   | T_mid - T0 (days) | Filter | Exposure (s) "
            "| Magnitude (Vega) |\n"
            "| :--------: | :---------: | :---------------: | :----: | :----------: "
            "| :--------------: |\n"
            "| 2026-03-18 | 20:23:26.87 |       8.66        |   R    |   4 * 600    "
            "|  18.66 +/- 0.03  |\n"
            "| 2026-03-19 | 18:57:02.55 |       9.63        |   R    |   14 * 600   "
            "|  18.90 +/- 0.03  |\n",
            {18.66: "2026-03-18T20:23:26", 18.9: "2026-03-19T18:57:02"},
        ),
        # GCN 43774: the same written as a whitespace table.
        (
            "EP260214b",
            "Date (UT)      Start Time     T_start-T0 (hr)   Filter   Exposure      Magnitude\n"
            "--------------------------------------------------------------------------\n"
            "2026-02-17     00:15:22          ~50.82           R      300 s x 15     > 22.40\n",
            {22.4: "2026-02-17T00:15:22"},
        ),
        # GCN 40263: an LCO table only the prose parser reads, whose JD column is
        # the epoch rather than the trigger's date the prose gives.
        (
            "GRB 250424A",
            "Observations began on , starting from 2025-04-24, 17.8 hours after the GRB "
            "trigger.\n\n"
            "|Date|\t\tStart JD\t|t-T0 (hours)|\t|Exp (sec)|\t|Filter|\t|Magnitude|  \n"
            "2025-04-25\t2460790.52730\t17.78\t\t1 x 900 \tV\t\tV = 21.31+/- 0.08\n"
            "2025-04-25\t2460790.79155\t24.12\t\t1 x 900\t\tr\t\tr = 21.04 +/- 0.05\n",
            {21.31: "2025-04-25T00:39:18", 21.04: "2025-04-25T06:59:49"},
        ),
        # GCN 37830: a "Mid-Time (UT)" column of ISO times.
        (
            "GRB 241018A",
            "Several uvgriz-band images were acquired starting from 20:19:53 2024-10-18 UT.\n\n"
            "Mid-Time (UT)         Band  Total-Exp (s)  Lim-mag (AB)\n"
            "2024-10-18T20:33:07   u      180s x 2         >21.07\n"
            "2024-10-18T20:31:56   r       50s x 6         >21.53\n",
            {21.07: "2024-10-18T20:33:07", 21.53: "2024-10-18T20:31:56"},
        ),
    ],
)
def test_a_row_is_timed_from_the_time_its_own_line_gives(
    subject: str, body: str, want: dict[float, str]
) -> None:
    got = _mjds(body, subject)
    for value, iso in want.items():
        assert got[value] == pytest.approx(Time(iso, scale="utc").mjd, abs=1 / 86400)


def test_a_t_minus_t0_column_in_seconds_times_each_row() -> None:
    # GCN 41409: two VT_B rows an hour apart, which the circular's single
    # epoch used to put at one instant.
    body = (
        "SVOM/VT start the observations at 2025-08-18T03:32:27.5, 198.5 seconds after "
        "the burst, in the VT_B (400nm-650nm) and VT_R (650nm-1000nm) channels "
        "simultaneously.\n\n"
        "T-T0 (s)          | exposure time (s) | band | mag (AB) | mag err\n"
        "------------------|-------------------|------|----------|--------\n"
        "198.5             | 50                | VT_B | 17.61    | 0.03 \n"
        "3963.5            | 50                | VT_B | 19.02    | 0.03    \n"
    )
    got = _times(body, "GRB 250818B")
    assert got[17.61] == "2025-08-18T03:32:27.500Z"
    assert got[19.02] == "2025-08-18T04:35:12.500Z"


def test_two_time_columns_of_a_pipe_row_date_it_by_the_first() -> None:
    # GCN 40069: "Start Time (UTC) | End Time (UTC)"; the end used to win.
    body = (
        "Obs. No. | Start Time (UTC) | End Time (UTC) | Exposure Time (s) | Filter "
        "| Apparent mag (AB) |Telescope Name\n"
        "1 | 2025-04-04 14:32:21.91 | 2025-04-04 14:37:21.91 | 300s | g' "
        "| 15.681 +/- 0.014 | Xinglong 0.8-m Telescope.\n"
    )
    assert _times(body, "EP250404a")[15.681].startswith("2025-04-04T14:32:21")


_GCN_46404 = (
    "Observations covering the localisation area began at 2026-12-01 09:56:47 UT, "
    "(+6.94h post trigger) and continued through to 2026-12-03 11:56:27 UT "
    "(+56.94h post trigger).\n\n"
    "GOTO26ncg/AT2026alij (RA,Dec = 2.762596, -51.05367) is located within the 49% "
    "credible region and was detected at L=19.58±0.08 AB mag at 2026-12-01 10:28:34 UT "
    "(t0 +7.47h). Two further detections were made: L=19.44 ± 0.06 AB mag (t0 +8.59h) "
    "and L=19.54 ± 0.09 (+9.71h). In pre-trigger stacked ATLAS data (forced photometry "
    "service, Shingles et al. (2021)) taken between 2026-11-30 19:37:18 UT and "
    "2026-11-30 20:07:04 UT (t0 -7.38h) we do not detect a transient with a 5-sigma "
    "limit m_o > 20.3 mag.\n"
)


def test_each_prose_magnitude_takes_the_time_or_offset_written_beside_it() -> None:
    rows = {
        (r.mag if r.mag is not None else r.limiting_mag): r.obs_mjd
        for r in _rows(_GCN_46404, "GRB 261201A")
    }
    t0 = Time("2026-12-01T03:00:23", scale="utc").mjd  # 09:56:47 less 6.94 h
    assert rows[19.58] == pytest.approx(Time("2026-12-01T10:28:34", scale="utc").mjd)
    assert rows[19.44] == pytest.approx(t0 + 8.59 / 24, abs=1 / 1440)
    assert rows[19.54] == pytest.approx(t0 + 9.71 / 24, abs=1 / 1440)
    assert rows[20.3] == pytest.approx(Time("2026-11-30T19:37:18", scale="utc").mjd)


def test_a_pre_trigger_limit_takes_its_own_time_and_the_detection_its_own() -> None:
    # GCN 44169: the limit used to be stamped at the detection's 11:20:38.
    body = (
        "We detect the counterpart candidate previously reported (Li et al., GCN 44139) "
        "with an L-band magnitude of 18.73 ± 0.09 AB mag (+0.74h) at 2026-03-29 11:20:38 "
        "UT. We find no evidence of the source prior to the GRB trigger time in previous "
        "GOTO observations taken at 2026-03-28 11:41:26 (-22.91h) down to a 3-sigma depth "
        "of L>20.10 AB mag.\n"
    )
    got = _times(body, "EP260329b")
    assert got[18.73] == "2026-03-29T11:20:38Z"
    assert got[20.1] == "2026-03-28T11:41:26Z"


@pytest.mark.parametrize(
    ("body", "want"),
    [
        # GCN 42951
        (
            "We obtain the following i-band photometry:\n\n"
            "epoch 1: i = 20.84 +/- 0.07 (mid time: 2025-12-01T23:42:39, ~1.52 days post "
            "trigger);\n"
            "epoch 2: i = 21.23 +/- 0.04 (mid time: 2025-12-02T06:07:27, ~1.79 days post "
            "trigger).\n",
            {20.84: "2025-12-01T23:42:39", 21.23: "2025-12-02T06:07:27"},
        ),
        # GCN 45340
        (
            "r = 23.78+/-0.18, midtime: 2026-08-10 at 04:29:51 UT (13.54 hr post trigger)\n"
            "z = 22.25+/-0.13, midtime: 2026-08-10 at 04:47:47 UT (13.84 hr post trigger).\n",
            {23.78: "2026-08-10T04:29:51", 22.25: "2026-08-10T04:47:47"},
        ),
        # GCN 42577
        (
            "The afterglow is detected in r/g band we measured the following preliminary "
            "magnitude:\n"
            "r = 20.82 +/- 0.16,2025-11-03T20:59:45 UTC\n"
            "g = 21.10 +/- 0.12,2025-11-03T22:30:38 UTC\n",
            {20.82: "2025-11-03T20:59:45", 21.1: "2025-11-03T22:30:38"},
        ),
    ],
)
def test_a_time_written_after_each_magnitude_is_that_magnitudes(
    body: str, want: dict[float, str]
) -> None:
    got = _times(body, "GRB 251103A")
    for value, iso in want.items():
        assert got[value] is not None and got[value].startswith(iso)


def test_the_sentence_before_a_magnitude_dates_it() -> None:
    # GCN 45556: each telescope's paragraph states its start, then the limit.
    body = (
        "The field was also observed with the 1.5m telescope at the Sierra Nevada "
        "Observatory (OSN, Granada, Spain). A 300 s I-band image was obtained on Sep. 10 "
        "starting at 01:49 UT (i.e. ~14.5 hours after the trigger). No optical transient "
        "is detected within the above-mentioned error boxes down to I = 20.61 mag "
        "(3-sigma).\n"
    )
    got = _times(body, "GRB 260909A", created="2026-09-10T12:00:00+00:00")
    assert got[20.61] == "2026-09-10T01:49:00Z"


def test_a_row_whose_sentence_names_another_day_is_not_dated_from_the_one_before() -> None:
    # GCN 41480: "(08-20)" puts the first pair of limits on the first night,
    # not at the second night's 07:45 the sentence before gives.
    body = (
        "Two exposures of 30s each were acquired in each band starting at 2025-08-20 "
        "07:04 UT.  The weather was cloudy on the second night.  Three 300s exposures "
        "were taken, but only the highest-transmission image (starting at 2025-08-21 "
        "07:45 UT) was used for this analysis.  The 5-sigma limiting magnitudes of the "
        "images are g>24.8, i>23.9 (08-20) and g>23.9, i>23.2 (08-21).\n"
    )
    got = _times(body, "LIGO/Virgo/KAGRA S250818k")
    assert got[24.8] == "2025-08-20T07:04:00Z"


def test_a_typo_date_well_before_the_trigger_does_not_time_a_row() -> None:
    # GCN 39922: the table says 2025-03-21 for GRB 250329A, 1.49 h after T0.
    body = (
        "Observations began on March 29, 2025, starting 1.49 hours after the GRB "
        "trigger.\n\n"
        "|Date|\t\t|UTstart|\t|t-T0 (hours)|\t|Exp (sec)|\t|Filter|\t|Magnitude| \n"
        "2025-03-21\t05:46:30.432\t1.49\t\t1 x 600 \tB\t\tB = 22.28 +/- 0.08\n"
    )
    assert _times(body, "GRB 250329A")[22.28] == "2025-03-29"


def test_a_candidates_discovery_date_does_not_time_its_follow_up_magnitude() -> None:
    # GCN 40421: the AGN was first detected 832 days before the neutrino; the
    # table's r = 19.29 is from this ToO.
    body = (
        "We started observations in the g- and r-band beginning at 2025-05-08 04:24 UTC, "
        "approximately 38.2 hours after event time.\n\n"
        "| ZTF Name     | IAU Name  | RA (deg)    | DEC (deg)   | Filter | Mag   | MagErr |\n"
        "| ZTF23aabbszx | AT2023fyh | 116.1542766 | +35.3663416 | r      | 19.29 | 0.17   |\n"
        "\n"
        "ZTF23aabbszx is a nuclear source, and was first detected on 2023-01-25. It has a "
        "spectrum in DESI, with a redshift of z=0.3860 and clear AGN signatures.\n"
    )
    assert _times(body, "IceCube-250506A")[19.29] == "2025-05-08T04:24:00Z"


_GCN_39992 = (
    "At 01:46 UTC, March 30th, the Dark Energy Camera (DECam) began the second epoch of "
    "observations in response to the LVK alert issued for the candidate gravitational-wave "
    "event S250328ae (GCN 39898). These pointings are identical to the first epoch "
    "observations from March 29th, 2025 (GCN 39934). We measure z = 20.69 +/- 0.10 for "
    "AT2025gek.\n"
)


def test_a_date_credited_to_another_circular_is_not_this_ones_epoch() -> None:
    assert parse_observation_epoch(_GCN_39992) is None


def test_a_time_of_day_on_a_month_and_day_takes_the_circulars_year() -> None:
    got = _times(_GCN_39992, "LIGO/Virgo/KAGRA S250328ae", created="2025-04-01T10:00:00+00:00")
    assert got[20.69] == "2025-03-30T01:46:00Z"


def test_two_joined_epochs_on_months_and_days_date_nothing() -> None:
    # GCN 40455: which of the two the table comes from is left open.
    body = (
        "At 01:20 UTC April 6th and 00:14 UTC April 25th, the Dark Energy Camera (DECam) "
        "began the third and fourth epochs of observations. We measure z = 22.86 +/- 0.44 "
        "for AT2025kjv.\n"
    )
    got = _times(body, "LIGO/Virgo/KAGRA S250328ae", created="2025-04-28T10:00:00+00:00")
    assert got[22.86] is None


def test_an_image_from_before_the_trigger_does_not_date_the_circular() -> None:
    # GCN 43514: the survey image 0.75 d before the GRB came first among the
    # time-first epochs and dated the candidate's detection.
    text = (
        "The source was not present in the most recent survey image of the field, taken "
        "at 13:37:58 UT on 2026-01-24 (0.75 days prior to the GRB trigger), to a 3-sigma "
        "limiting magnitude of L > 20.95. Observations from GOTO-South covering the "
        "localisation area began at 2026-01-25 12:06:29 UT (+4.49h post trigger)."
    )
    assert parse_observation_epoch(text) == epoch_from_absolute("2026-01-25 12:06:29")
    # Alone, it still dates the limit it was taken for.
    alone = text.split(" Observations")[0]
    assert parse_observation_epoch(alone) == epoch_from_absolute("2026-01-24 13:37:58")


def test_the_circulars_time_is_not_given_to_a_row_whose_sibling_states_it() -> None:
    # GCN 41490: 03:41 is the acquisition-image r = 20.9's; the host's Legacy
    # Survey r = 21.79 beside it was taken at none of the circular's times.
    body = (
        "Observations started on 2025-08-22 at approximately 04:10 UT. From the X-shooter "
        "acquisition imaging we estimate a magnitude of r = 20.9 at 2025-08-22 03:41 UT, "
        "approximately 20.4 hr post-trigger. Given the Legacy Survey host magnitude of r = "
        "21.79 +/- 0.02, this suggests a significant transient contribution at this epoch.\n"
    )
    got = _times(body, "EP250821a")
    assert got[20.9] == "2025-08-22T03:41:00Z"
    # The host's archival magnitude is no row at all now, let alone a timed one.
    assert got.get(21.79) is None


def test_a_negative_offset_written_beside_a_pre_trigger_time_implies_t0() -> None:
    # GCN 40522: T0 is 01:24:41 plus 20.95 h, which times the +3.19 h detection.
    body = (
        "we detected the counterpart candidate reported by LAST with L = 19.72 ± 0.10 AB "
        "mag (+3.19h post trigger). We note however that we have a pre-trigger 5-sigma "
        "detection of the source at 2025-05-21 01:24:41 (-20.95h pre-trigger ) with L = "
        "19.38 ±0.19 AB mags.\n"
    )
    t0 = stated_trigger_time(body)
    assert t0 == datetime(2025, 5, 21, 22, 21, 41, tzinfo=UTC)
    got = _times(body, "GRB 250521D")
    assert got[19.72] == "2025-05-22T01:33:05.000Z"


# ---- an epoch written after one measurement is not the next one's ----


def test_a_detection_is_not_dated_to_the_last_upper_limit_before_it() -> None:
    # GCN 31590, hard-wrapped: "UT." ends the sentence that dates the last
    # upper limit, so the r=19.04 is not posted three weeks before the
    # transient was first seen.
    body = (
        "ZTF22aaajecp was first detected on 2022-02-11 10:42 UT at r=20.73 +- 0.3\n"
        "mag. The last ZTF upper limit before the first detection was measured on\n"
        "2022-01-21 09:54 UT. ZTF22aaajecp increased its luminosity to r=19.04 +-\n"
        "0.16 mag in 23.2 hours, then it faded by 0.8 mag in the following 48 hours.\n"
        "The latest detection of ZTF22aaajecp occurred on 2022-02-14 09:40 UT,\n"
        "r=19.84 +- 0.19 mag.\n"
    )
    got = _times(body, "ZTF22aaajecp/AT2022cmc: discovery", created="2022-02-14T20:00:00+00:00")
    assert got[20.73] == "2022-02-11T10:42:00Z"
    assert got[19.84] == "2022-02-14T09:40:00Z"
    assert got[19.04] is None or not got[19.04].startswith("2022-01-21")
    # The same date in the row's own sentence dates no detection either.
    one = (
        "The last ZTF upper limit was measured on 2022-01-21 09:54 UT, and "
        "ZTF22aaajecp then rose to r=19.04 +- 0.16 mag."
    )
    got = _times(one, "ZTF22aaajecp/AT2022cmc: discovery", created="2022-02-14T20:00:00+00:00")
    assert got[19.04] is None or not got[19.04].startswith("2022-01-21")


_GCN_42521 = (
    "We started observations in the g- and r-band beginning at 2025-10-26 11:02 UTC, "
    "approximately 21.2 hours after event time.\n\n"
    "| ZTF Name | IAU Name | RA (deg) | DEC (deg) | Filter | Mag | MagErr |\n"
    "| ZTF25acammho | AT 2025abwy | 144.8380039 | +15.6961873 | g | 21.13 | 0.21 |\n"
    "| ZTF25acamsai | AT 2025abtz | 146.0869065 | +14.6023944 | r | 20.75 | 0.12 |\n\n"
    "ZTF25acammho/AT 2025abwy was inititally detected on 2025-10-03 in r-band, and was "
    "then redetected in our ToO observations three weeks later. The source appears to be "
    "hostless, with a current magnitude of 21.13.\n\n"
    "ZTF25acamsai/AT 2025abtz was first detected on 2025-10-22, and appears coincident "
    "with a host galaxy of photometric redshift z=0.2.\n"
)


@pytest.mark.parametrize("wording", ["inititally", "initially", "originally"])
def test_a_candidates_initial_detection_does_not_date_its_too_magnitude(wording: str) -> None:
    # GCN 42521 (misspelt as written): the g = 21.13 is from the ToO run that
    # began 2025-10-26 11:02, as its table sibling's r = 20.75 is.
    body = _GCN_42521.replace("inititally", wording)
    got = _times(body, "IceCube-251025A: Two Transient Candidates", "2025-10-27T00:00:00+00:00")
    assert got[21.13] == "2025-10-26T11:02:00Z"
    assert got[20.75] == "2025-10-26T11:02:00Z"


def test_each_bracketed_mjd_is_the_magnitude_before_its_own() -> None:
    # GCN 33934: each r row used to take the MJD written after the g row before it.
    body = (
        "on 2023 June 5 by ZTF at g = 19.22 +/- 0.13 mag (MJD=60100.20252). ZTF also "
        "obtained a detection ~1.6 hours later at r = 18.96 +/- 0.11 mag (MJD=60100.26712). "
        "Forced photometry on P48 images revealed non-detections prior to discovery at "
        "g > 19.91 mag (MJD=60099.45061) and r > 20.14 mag (MJD=60099.40459), indicating a "
        "fast rise rate of >0.9 mag/day in g and >1.5 mag/day in r. Forced photometry also "
        "shows two detections later that night at g = 19.84 +/- 0.18 (MJD=60100.44324) and "
        "r = 19.14 +/- 0.08 (MJD=60100.42868), implying that the transient was red.\n"
    )
    got = _mjds(body, "ZTF and GIT Observations of the Candidate Optical Afterglow AT2023jxk")
    want = {
        19.22: 60100.20252,
        18.96: 60100.26712,
        19.91: 60099.45061,
        20.14: 60099.40459,
        19.84: 60100.44324,
        19.14: 60100.42868,
    }
    for value, mjd in want.items():
        assert got[value] == pytest.approx(mjd, abs=1e-6)


def test_a_detection_before_an_already_timed_one_does_not_take_its_mjd() -> None:
    # GCN 34574: the g row took the r row's MJD, and the r row none at all.
    body = (
        "ZTF also obtained detections later that night at r = 18.88 +/- 0.08 mag "
        "(MJD=60183.33919) and g = 19.27 +/- 0.16 mag (MJD=60183.40719), implying that "
        "the transient was red and fading quickly.\n"
    )
    got = _mjds(body, "AT 2023qxj: ZTF discovery of the likely afterglow of Fermi GRB 230827256")
    assert got[18.88] == pytest.approx(60183.33919, abs=1e-6)
    assert got[19.27] == pytest.approx(60183.40719, abs=1e-6)


def test_one_magnitude_per_line_takes_the_mjd_on_its_own_line() -> None:
    # GCN 37926: each row took the line above's MJD, and the first none.
    body = (
        "The afterglow is clearly detected on the stacked images, with the following "
        "magnitudes:\n \n"
        "r = 21.12 +- 0.08 mag (MJD = 60608.60)\n"
        "r = 21.17 +- 0.10 mag (MJD = 60608.62)\n"
    )
    got = _mjds(body, "GRB 241025A (EP241025a): Optical afterglow observations")
    assert got[21.12] == pytest.approx(60608.60)
    assert got[21.17] == pytest.approx(60608.62)


@pytest.mark.parametrize(
    ("subject", "created", "body", "want"),
    [
        # The MASTER detection's MJD is MASTER's, not the stacked image's.
        (
            "GRB 250501A: test",
            "2025-05-03T00:00:00+00:00",
            "We observed the field of GRB 250501A with the 1.5m telescope. Observations "
            "started at 2025-05-01 20:00:00 UT, about 15 hours after the trigger.\n\n"
            "The optical afterglow, first detected by MASTER with r = 18.50 at MJD 60796.20, "
            "is clearly detected in our stacked images with r = 20.10 +/- 0.05.\n",
            {20.1: "2025-05-01T20:00:00"},
        ),
        # "(MJD = ...)" after each band.
        (
            "GRB 250501A: test",
            "2025-05-03T00:00:00+00:00",
            "We observed the field of GRB 250501A with the 80cm telescope, starting on "
            "2025-05-01 at 13:05:49 UT. The afterglow is clearly detected on the stacked "
            "images: we measure r = 20.46 +/- 0.17 mag (MJD = 60796.5457) and i = 20.10 +/- "
            "0.10 mag (MJD = 60796.6012).\n",
            {20.46: "2025-05-01T13:05:48", 20.1: "2025-05-01T14:25:43"},
        ),
        # GCN 42251: "at mean JD" and "at JD", the second ending its sentence.
        (
            "GRB 251013C: ABObservatory optical observations",
            "2025-10-14T10:53:56+00:00",
            "The observations began on 2025 october 13 at 20:56:53 UT, approximately 2.38 "
            "hours after the trigger.\n\n"
            "From the full photometric sequence, we obtained a mean magnitude of V = 17.244 "
            "+/- 0.213 at mean JD 2460962.42529 with SNR 14.98 (AB, calibrated with the GAIA "
            "DR3 on SIMBAD).\n\n"
            "We also performed time-series photometry and obtained a light curve of the "
            "optical counterpart during our observing run and the source shows a fading "
            "trend, reaching V = 17.848 ± 0.509 at JD 2460962.47774.\n",
            {17.244: "2025-10-13T22:12:25", 17.848: "2025-10-13T23:27:56"},
        ),
        # Hard-wrapped prose: each time is on the line after its magnitude.
        (
            "GRB 250501A: test",
            "2025-05-03T00:00:00+00:00",
            "We observed the field of GRB 250501A (Swift trigger at 2025-05-01\n"
            "08:00:00 UT) with the 1m telescope. The first images were taken at\n"
            "2025-05-01 09:00:00 UT and show the afterglow with R = 19.10 +/- 0.05 at\n"
            "2025-05-01 09:10:00 UT; it faded to R = 19.80 +/- 0.08 at\n"
            "2025-05-01 11:30:00 UT.\n",
            {19.1: "2025-05-01T09:10:00", 19.8: "2025-05-01T11:30:00"},
        ),
        # "DATE: mag, DATE: mag": each date heads the magnitude after it.
        (
            "GRB 250501A: test",
            "2025-05-04T00:00:00+00:00",
            "We observed the afterglow of GRB 250501A with the 1m telescope in the r band. "
            "Our photometry is 2025-05-01 10:00 UT: r = 20.10 +/- 0.05, 2025-05-02 11:00 UT: "
            "r = 20.50 +/- 0.06, 2025-05-03 12:00 UT: r = 20.90 +/- 0.08.\n",
            {
                20.1: "2025-05-01T10:00:00",
                20.5: "2025-05-02T11:00:00",
                20.9: "2025-05-03T12:00:00",
            },
        ),
    ],
)
def test_an_epoch_after_one_measurement_is_not_the_next_ones(
    subject: str, created: str, body: str, want: dict[float, str]
) -> None:
    got = _times(body, subject, created)
    for value, iso in want.items():
        assert got[value] is not None and got[value].startswith(iso), (value, got[value])


def test_a_right_ascension_after_a_date_column_is_no_time_of_day() -> None:
    # A candidate table's "| Disc. date | RA |": the RA cell is not the time.
    body = (
        "We report the following optical candidates in the localization of S250501ab "
        "found in our ZTF observations:\n\n"
        "| Name         | Disc. date | RA          | Dec          | Filter | Mag   |\n"
        "| ZTF25aaaaaaa | 2025-05-01 | 12:34:56.78 | +12:34:56.7  | r      | 20.10 |\n"
        "| ZTF25aaaaaab | 2025-05-02 | 08:12:11.00 | -05:11:22.3  | g      | 20.50 |\n"
    )
    got = _times(body, "LIGO/Virgo/KAGRA S250501ab: ZTF candidates", "2025-05-03T00:00:00+00:00")
    assert got == {20.1: "2025-05-01", 20.5: "2025-05-02"}


def test_a_start_ut_column_split_by_blank_lines_and_telescope_lines_still_times_rows() -> None:
    # GCN 46110: telescope lines under each row; GCN 39425: blank lines between rows.
    body = (
        "Date        UT start  t-T0      Exp,    Filter Obj      Err   UL\n"
        "Obs./Tel.\n"
        "                     (mid,days) (n*s)                         (3sigma)\n"
        "2026-10-27  13:27:57  1.37418   36*120  R      21.8 +/- 0.2   22.5\n"
        "Mondy/AZT-33IK\n"
        "2026-10-27  17:03:29  1.48441   36*100  Rc     22.0 +/- 0.2   22.6\n"
        "SAO/Zeiss-1000\n\n\n"
        "2026-10-28  19:20:41  2.58316   40*100  Rc     22.7 +/- 0.3   22.7\n"
        "SAO/Zeiss-1000\n"
    )
    got = _times(body, "GRB 261026A: Mondy, SAO RAS and Terskol optical observations")
    assert got[22.0].startswith("2026-10-27T17:03:29")
    assert got[22.7].startswith("2026-10-28T19:20:41")


def test_a_1990s_designation_does_not_disable_each_rows_own_date() -> None:
    # GCN 260: "GRB990123" read as 2099 put every row more than a day before
    # its trigger, so B = 24.46 took the circular's Feb 8.6 for its own 9.6.
    body = (
        "photometric measurements in B, V and R using the star #18  published by\n"
        "Nilakshi et al. (GCN 252) give the following results:\n\n"
        "R = 23.41 (0.1)  on 1999 Feb. 8.6  - 130 mn total integration time\n"
        "V = 24.05 (0.1)  on 1999 Feb. 8.6  -  50 mn total integration time\n"
        "B = 24.46 (0.15) on 1999 Feb. 9.6  -  30 mn total integration time\n"
    )
    got = _times(body, "GRB990123 observations", created="1999-02-19T13:42:03+00:00")
    assert got[23.41] == "1999-02-08T14:24:00.000Z"
    assert got[24.46] == "1999-02-09T14:24:00.000Z"


def test_a_designation_takes_the_century_that_puts_it_before_the_circular() -> None:
    from circex.extract.timing import _designation_day
    from circex.schema import Event

    extraction = CircularExtraction(
        circular_id=260,
        event=Event(event_name="GRB 990123"),
        extraction_meta=ExtractionMeta(extractor="test"),
    )
    want = Time("1999-01-23", scale="utc").mjd
    assert _designation_day(extraction, datetime(1999, 2, 19, tzinfo=UTC)) == want
    assert _designation_day(extraction) == want
    extraction.event = Event(event_name="GRB 250329A")
    assert _designation_day(extraction) == Time("2025-03-29", scale="utc").mjd


def test_row_sentences_are_found_once_per_body() -> None:
    # Per-row timing used to rescan each row's whole line for its sentence:
    # 1500 magnitudes on one 54 KB line took seconds. Every period is now
    # looked at once, however many rows share the line.
    import circex.extract.timing as timing

    calls = 0
    pattern = timing._ROW_SENTENCE_END_RE

    class Counting:
        def match(self, text: str, pos: int = 0) -> re.Match[str] | None:
            nonlocal calls
            calls += 1
            return pattern.match(text, pos)

    body = "We observed GRB 250501A. " + "At 2025-05-01 10:00:00 UT (r = 20.1 " * 300
    timing._ROW_SENTENCE_END_RE = Counting()  # type: ignore[assignment]
    try:
        rows = _rows(body, "GRB 250501A: test", "2025-05-03T00:00:00+00:00")
    finally:
        timing._ROW_SENTENCE_END_RE = pattern
    assert len(rows) == 300
    assert calls <= body.count(".")
