"""Tests for HybridExtractor per-field routing (regex + constrained LLM)."""

from __future__ import annotations

from typing import Any

import pytest

from circex.extract.hybrid import (
    _ROUTING,
    HybridExtractor,
    _carry_telescope,
    _carry_xrf_subtype,
)
from circex.extract.protocol import Circular
from circex.schema import (
    CircularExtraction,
    Classification,
    ExtractionMeta,
    PhotometryExt,
)


def _mk(**fields: Any) -> CircularExtraction:
    base: dict[str, Any] = {"circular_id": 1, "extraction_meta": {"extractor": "x"}}
    base.update(fields)
    return CircularExtraction.model_validate(base)


class _Fake:
    def __init__(self, extraction: CircularExtraction, extractor_id: str) -> None:
        self._extraction = extraction
        self.extractor_id = extractor_id

    def extract(self, circular: Circular) -> CircularExtraction:
        return self._extraction


def test_hybrid_routes_each_field_to_its_owner() -> None:
    regex_ex = _mk(
        event={"event_name": "GRB 260604C"},
        localization={"ra": 224.4566, "dec": 28.8175},
        classification={"classification": "Orion"},  # regex contaminant — must be dropped
        provenance={
            "event": {"start": 0, "end": 11, "snippet": "GRB 260604C"},
            "localization": {"start": 10, "end": 40, "snippet": "RA=224.4566 Dec=+28.8175"},
        },
    )
    llm_ex = _mk(
        event={"event_name": "WRONG"},  # regex owns event; this must lose
        photometry=[{"mag": 19.2}],
        redshift={"redshift": 0.5},
        classification={"classification": "Ia"},
        provenance={
            "photometry[0]": {"start": 50, "end": 58, "snippet": "r = 19.2"},
            "redshift": {"start": 70, "end": 77, "snippet": "z = 0.5"},
        },
    )
    hybrid = HybridExtractor(_Fake(regex_ex, "regex-v1"), _Fake(llm_ex, "llama-server:mistral-7b"))
    m = hybrid.extract(Circular(circular_id=1, subject="", body="..."))

    # regex owns event name and coordinates
    assert m.event is not None and m.event.event_name == "GRB 260604C"
    assert m.localization is not None and m.localization.ra == 224.4566
    # LLM owns photometry, redshift, classification (regex's "Orion" is dropped)
    assert m.photometry[0].mag == 19.2
    assert m.redshift is not None and m.redshift.redshift == 0.5
    assert m.classification is not None and m.classification.classification == "Ia"
    # provenance travels with whichever extractor supplied the field
    assert m.provenance["localization"].snippet == "RA=224.4566 Dec=+28.8175"
    assert m.provenance["photometry[0]"].snippet == "r = 19.2"
    assert m.provenance["redshift"].snippet == "z = 0.5"
    assert m.extraction_meta.extractor.startswith("hybrid:")


def test_hybrid_falls_back_to_secondary_when_primary_is_empty() -> None:
    # redshift routes llm -> regex; with the LLM silent, regex fills it in.
    regex_ex = _mk(
        redshift={"redshift": 1.2},
        provenance={"redshift": {"start": 0, "end": 6, "snippet": "z=1.2"}},
    )
    hybrid = HybridExtractor(_Fake(regex_ex, "regex-v1"), _Fake(_mk(), "llm"))
    m = hybrid.extract(Circular(circular_id=1, subject="", body="x"))

    assert m.redshift is not None and m.redshift.redshift == 1.2
    assert m.provenance["redshift"].snippet == "z=1.2"


def test_hybrid_drops_llm_only_fields_when_regex_is_the_lone_source() -> None:
    # classification is LLM-only: a regex-supplied classification must never appear.
    regex_ex = _mk(classification={"classification": "RS CVn"})
    hybrid = HybridExtractor(_Fake(regex_ex, "regex-v1"), _Fake(_mk(), "llm"))
    m = hybrid.extract(Circular(circular_id=1, subject="", body="x"))

    assert m.classification is None


def test_hybrid_routing_override_keeps_classifier_fallback() -> None:
    # The consumer's SN-type classifier writes through the regex side; with the
    # override, its classification survives when the LLM abstains.
    regex_ex = _mk(classification={"classification": "Ia"})
    hybrid = HybridExtractor(
        _Fake(regex_ex, "regex-v1"),
        _Fake(_mk(), "llm"),
        routing_overrides={"classification": ("llm", "regex")},
    )
    m = hybrid.extract(Circular(circular_id=1, subject="", body="x"))

    assert m.classification is not None and m.classification.classification == "Ia"


def _stub(circular_id: int, **fields: object) -> CircularExtraction:
    return CircularExtraction(
        circular_id=circular_id,
        extraction_meta=ExtractionMeta(extractor="stub"),
        **fields,  # type: ignore[arg-type]
    )


class _Fixed:
    """Extractor returning a fixed extraction."""

    def __init__(self, result: CircularExtraction, name: str) -> None:
        self._result, self._name = result, name

    @property
    def extractor_id(self) -> str:
        return self._name

    def extract(self, circular: Circular) -> CircularExtraction:
        return self._result


def test_xray_row_survives_llm_prose_filter() -> None:
    # The LLM writes the band into `filter`; the structured regex row stands in.
    regex = _stub(
        1, photometry=[PhotometryExt(bandpass="epfxt", energy_band_kev=[0.5, 10.0], obs_mjd=6.0)]
    )
    llm = _stub(1, photometry=[PhotometryExt(filter="0.5-10 keV", obs_mjd=6.0)])
    merged = HybridExtractor(_Fixed(regex, "regex"), _Fixed(llm, "llm")).extract(
        Circular(circular_id=1, subject="s", body="b")
    )
    assert [r.bandpass for r in merged.photometry] == ["epfxt"]
    assert merged.photometry[0].energy_band_kev == [0.5, 10.0]


def test_optical_llm_rows_are_kept_alongside_rescued_rows() -> None:
    regex = _stub(
        1, photometry=[PhotometryExt(bandpass="epfxt", energy_band_kev=[0.5, 10.0], obs_mjd=6.0)]
    )
    llm = _stub(
        1,
        photometry=[
            PhotometryExt(filter="r", bandpass="sdssr", mag=20.0, obs_mjd=6.0),
            PhotometryExt(filter="0.5-10 keV", obs_mjd=6.0),
        ],
    )
    merged = HybridExtractor(_Fixed(regex, "regex"), _Fixed(llm, "llm")).extract(
        Circular(circular_id=1, subject="s", body="b")
    )
    assert sorted(r.bandpass or "" for r in merged.photometry) == ["epfxt", "sdssr"]


def test_retraction_flag_survives_the_merge() -> None:
    regex = _stub(1, retraction=True)
    llm = _stub(1, photometry=[PhotometryExt(filter="r", mag=20.0)])
    merged = HybridExtractor(_Fixed(regex, "regex"), _Fixed(llm, "llm")).extract(
        Circular(circular_id=1, subject="Trigger 1 is not a GRB", body="b")
    )
    assert merged.retraction is True


def test_every_extraction_field_is_routed_or_handled() -> None:
    # A field absent from both sets is rebuilt at its default by the merge, which
    # looks like the extractor never found it.
    handled = set(_ROUTING) | {"circular_id", "provenance", "extraction_meta", "retraction"}
    assert set(CircularExtraction.model_fields) - handled == set()


def test_telescope_survives_the_llm_owning_photometry() -> None:
    # The LLM's rows carry no telescope; the one regex read from the prose stands.
    regex = _stub(
        1,
        photometry=[
            PhotometryExt(filter="r", mag=20.0, telescope="Keck-II", telescope_canonical="Keck")
        ],
    )
    llm = _stub(1, photometry=[PhotometryExt(filter="r", mag=20.1, obs_mjd=6.0)])
    merged = HybridExtractor(_Fixed(regex, "regex"), _Fixed(llm, "llm")).extract(
        Circular(circular_id=1, subject="s", body="b")
    )
    assert [r.telescope for r in merged.photometry] == ["Keck-II"]
    assert merged.photometry[0].mag == 20.1


def test_a_telescope_the_llm_named_is_kept() -> None:
    regex = _stub(1, photometry=[PhotometryExt(filter="r", telescope="Keck-II")])
    llm = _stub(1, photometry=[PhotometryExt(filter="r", telescope="Subaru")])
    merged = HybridExtractor(_Fixed(regex, "regex"), _Fixed(llm, "llm")).extract(
        Circular(circular_id=1, subject="s", body="b")
    )
    assert [r.telescope for r in merged.photometry] == ["Subaru"]


def test_the_prose_names_the_telescope_when_regex_found_no_rows() -> None:
    # Regex parsed no photometry, so it has no row to carry a telescope from;
    # the name is still in the body.
    regex = _stub(1)
    llm = _stub(1, photometry=[PhotometryExt(filter="r", mag=20.0)])
    merged = HybridExtractor(_Fixed(regex, "regex"), _Fixed(llm, "llm")).extract(
        Circular(
            circular_id=1,
            subject="s",
            body="We observed the field at the Keck-II telescope on UT 1998 June 16.",
        )
    )
    assert merged.photometry[0].telescope == "Keck-II"
    assert merged.photometry[0].telescope_canonical == "Keck"


def test_a_stated_epoch_overrides_a_generated_one() -> None:
    # GCN 45501: the model emitted a well-formed MJD four years off; the body
    # states the observation time, and that is the one to keep.
    body = "Our observation started on 2026-09-03T13:06:41.486 UT (29.36 min after the trigger)."
    regex = _stub(1)
    llm = _stub(
        1,
        photometry=[
            PhotometryExt(filter="r", mag=17.91, obs_mjd=59868.0, obs_time="2022-10-16T00:00:00Z")
        ],
    )
    merged = HybridExtractor(_Fixed(regex, "regex"), _Fixed(llm, "llm")).extract(
        Circular(circular_id=45501, subject="s", body=body)
    )
    assert merged.photometry[0].obs_mjd == pytest.approx(61286.546, abs=1e-3)
    assert merged.photometry[0].obs_time.startswith("2026-09-03")


def test_rows_keep_their_epoch_when_the_body_states_none() -> None:
    llm = _stub(1, photometry=[PhotometryExt(filter="r", mag=20.0, obs_mjd=61200.5)])
    merged = HybridExtractor(_Fixed(_stub(1), "regex"), _Fixed(llm, "llm")).extract(
        Circular(circular_id=1, subject="s", body="No time is given here.")
    )
    assert merged.photometry[0].obs_mjd == 61200.5


def test_a_run_on_telescope_name_yields_to_the_regex_one():
    fields: dict[str, object] = {
        "photometry": [
            PhotometryExt(
                filter="r",
                mag=22.73,
                telescope=(
                    "Liverpool Telescope IO:O optical camera 2m robotic telescope "
                    "(LT2m-IO:O-cam-2m-robotic-telescope-LT2m-IO:O-cam-2m-robotic-telesc"
                ),
            )
        ]
    }
    _carry_telescope(fields, _stub(1), "observed with the 2m robotic Liverpool Telescope")
    rows = fields["photometry"]
    assert isinstance(rows, list)
    assert rows[0].telescope == "2m robotic Liverpool"


def test_the_xrf_subtype_survives_the_llm_owning_classification():
    fields: dict[str, object] = {
        "classification": Classification(classification="GRB"),
    }
    regex = _stub(1, classification=Classification(classification="GRB", subtype="XRF candidate"))
    _carry_xrf_subtype(fields, regex)
    chosen = fields["classification"]
    assert isinstance(chosen, Classification)
    assert chosen.subtype == "XRF candidate"


def test_a_table_epoch_beats_the_prose_start_time() -> None:
    # GCN 45537: the prose gives the exposure start, the table the mid-exposure
    # half an exposure later. The row parsed from the table is the specific one.
    body = (
        "A set of 38x120 sec images in the R band was obtained starting on "
        "2026-09-09 at 13:44 UT (i.e. 2.446 hours since trigger).\n\n"
        "2026-09-09 13:44:47 0.12831  38*120  R      21.6    0.1      22.7\n"
    )
    regex = _stub(
        45537,
        photometry=[
            PhotometryExt(
                filter="R",
                mag=21.6,
                obs_mjd=61292.598981,
                obs_time="2026-09-09T14:22:31Z",
            )
        ],
    )
    llm = _stub(
        45537,
        photometry=[
            PhotometryExt(filter="R", mag=21.6, obs_mjd=0.0, obs_time="1858-11-17T00:00:00Z")
        ],
    )
    merged = HybridExtractor(_Fixed(regex, "regex"), _Fixed(llm, "llm")).extract(
        Circular(circular_id=45537, subject="s", body=body)
    )
    assert merged.photometry[0].obs_time == "2026-09-09T14:22:31Z"


def test_rows_disagreeing_on_the_epoch_leave_the_body_to_speak() -> None:
    # Several epochs means no single one of them stands for the rest, so the
    # body's stated time is used as before.
    body = "Our observation started on 2026-09-03T13:06:41.486 UT (29.36 min after the trigger)."
    regex = _stub(
        1,
        photometry=[
            PhotometryExt(filter="R", obs_mjd=61292.5, obs_time="2026-09-09T12:00:00Z"),
            PhotometryExt(filter="g", obs_mjd=61292.7, obs_time="2026-09-09T16:48:00Z"),
        ],
    )
    llm = _stub(1, photometry=[PhotometryExt(filter="r", mag=17.9, obs_mjd=59868.0)])
    merged = HybridExtractor(_Fixed(regex, "regex"), _Fixed(llm, "llm")).extract(
        Circular(circular_id=1, subject="s", body=body)
    )
    assert merged.photometry[0].obs_time.startswith("2026-09-03")


# ---- multi-epoch tables and the trigger time ----

# GCN 46458: the trigger time comes first, then a table with two epochs.
_GCN_46458_BODY = (
    "After the trigger by SVOM/ECLAIRs (sb26121602) at 2026-12-16T10:56:25 UTC(T0), "
    "SVOM performed an automatic slew on the burst location ( Zhao et al., GCN 46456). "
    "This candidate was detected in both VT_R and VT_B. Its magnitudes are:\n \n"
    "| **date-obs (UTC)**  | **mid-time (t-T0)** | **exposure** | **VT_B mag(AB)** "
    "| **VT_R mag(AB)** |\n"
    "| ------------------- | ------------------- | ------------ | ---------------- "
    "| ---------------- |\n"
    "| 2026-12-16T11:02:39 | 9.73 min            | 6x70 s       | 19.46 \ufffd 0.10     "
    "| 18.70 \ufffd 0.01     |\n"
    "| 2026-12-16T11:09:39 | 16.73 min           | 6x70 s       | 20.03 \ufffd 0.20     "
    "| 19.21 \ufffd 0.01     |\n"
)
_T0_MJD = 61390.455845  # 2026-12-16T10:56:25
_MID_1 = 61390.462604  # T0 + 9.73 min
_MID_2 = 61390.467465  # T0 + 16.73 min


def _vt_rows(*epochs: float | None) -> list[PhotometryExt]:
    """The four VT measurements of GCN 46458, at the given epochs in table order."""
    mags = [
        ("VT_B", 19.46, 0.10),
        ("VT_R", 18.70, 0.01),
        ("VT_B", 20.03, 0.20),
        ("VT_R", 19.21, 0.01),
    ]
    return [
        PhotometryExt(filter=f, mag=m, mag_error=e, mag_system="AB", obs_mjd=t)
        for (f, m, e), t in zip(mags, epochs, strict=True)
    ]


def _merge(regex: CircularExtraction, llm: CircularExtraction, body: str) -> CircularExtraction:
    return HybridExtractor(_Fixed(regex, "regex"), _Fixed(llm, "llm")).extract(
        Circular(circular_id=llm.circular_id, subject="s", body=body)
    )


def test_a_two_epoch_table_keeps_both_epochs() -> None:
    # The body states one observation time; the model read two epochs off the
    # table, and neither is replaced by it.
    llm = _stub(46458, photometry=_vt_rows(_MID_1, _MID_1, _MID_2, _MID_2))
    merged = _merge(_stub(46458), llm, _GCN_46458_BODY)
    assert [r.obs_mjd for r in merged.photometry] == [_MID_1, _MID_1, _MID_2, _MID_2]


def test_rows_regex_also_read_take_the_regex_rows_epochs() -> None:
    regex = _stub(46458, photometry=_vt_rows(_MID_1, _MID_1, _MID_2, _MID_2))
    # The model has two epochs, but not the table's: the regex rows are matched
    # by band and magnitude and their own epochs taken.
    llm = _stub(46458, photometry=_vt_rows(61390.40, 61390.40, 61390.41, 61390.41))
    merged = _merge(regex, llm, _GCN_46458_BODY)
    assert [r.obs_mjd for r in merged.photometry] == [_MID_1, _MID_1, _MID_2, _MID_2]


def test_rows_flattened_onto_the_trigger_take_the_regex_rows_epochs() -> None:
    # The model put every row at T0; a regex table parse timed them apart.
    regex = _stub(46458, photometry=_vt_rows(_MID_1, _MID_1, _MID_2, _MID_2))
    llm = _stub(46458, photometry=_vt_rows(_T0_MJD, _T0_MJD, _T0_MJD, _T0_MJD))
    merged = _merge(regex, llm, _GCN_46458_BODY)
    assert [r.obs_mjd for r in merged.photometry] == [_MID_1, _MID_1, _MID_2, _MID_2]


def test_a_regex_row_at_another_magnitude_lends_no_epoch() -> None:
    regex = _stub(
        1,
        photometry=[
            PhotometryExt(filter="r", mag=19.0, obs_mjd=61390.1),
            PhotometryExt(filter="r", mag=19.5, obs_mjd=61390.2),
        ],
    )
    llm = _stub(
        1,
        photometry=[
            PhotometryExt(filter="r", mag=19.05, obs_mjd=61390.3),
            PhotometryExt(filter="r", mag=19.6, obs_mjd=61390.4),
        ],
    )
    merged = _merge(regex, llm, "No time is given here.")
    assert [r.obs_mjd for r in merged.photometry] == [61390.3, 61390.4]


def test_a_trigger_time_is_never_the_stated_epoch() -> None:
    body = (
        "Swift/BAT triggered on GRB 260101A at 2026-01-01 12:00:00 UT. We observed the "
        "field with the 1m telescope starting on 2026-01-01 21:05 UT and detect a source "
        "with r = 19.5 +/- 0.1."
    )
    llm = _stub(1, photometry=[PhotometryExt(filter="r", mag=19.5, obs_mjd=59868.3)])
    merged = _merge(_stub(1), llm, body)
    assert merged.photometry[0].obs_time == "2026-01-01T21:05:00Z"


def test_rows_stamped_at_the_trigger_lose_the_epoch() -> None:
    # Nothing else in the body dates the rows, and T0 is not an exposure time.
    body = _GCN_46458_BODY.split("| **date-obs")[0]
    llm = _stub(46458, photometry=_vt_rows(_T0_MJD, _T0_MJD, _T0_MJD, _T0_MJD))
    merged = _merge(_stub(46458), llm, body)
    assert all(r.obs_mjd is None for r in merged.photometry)


def test_the_callers_trigger_time_is_never_an_epoch_either() -> None:
    from datetime import UTC, datetime

    llm = _stub(1, photometry=[PhotometryExt(filter="r", mag=19.5, obs_mjd=_T0_MJD)])
    merged = HybridExtractor(_Fixed(_stub(1), "regex"), _Fixed(llm, "llm")).extract(
        Circular(
            circular_id=1,
            subject="s",
            body="No time is given here.",
            trigger_time=datetime(2026, 12, 16, 10, 56, 25, tzinfo=UTC),
        )
    )
    assert merged.photometry[0].obs_mjd is None


# ---- date-only epochs ----

_GCN_46389_BODY = (
    "We observed the field of EP261126a, detected by Einstein Probe/WXT (Yang et al., "
    "GCN 46378), using the Sun Yat-sen University (SYSU) 80 cm infrared telescope in "
    "the J band. Our observations were carried out on 2026 Nov 27 from 16:55:58 to "
    "approximately 17:57 UT, beginning 18.86 hours after the EP/WXT trigger, using "
    "stacked images in the J band (170 x 20 s, 3400 s total exposure).\n\n"
    "We do not detect any new source within the refined EP/FXT error circle in our "
    "stacked image, and obtain a 5-sigma upper limit of J = 19.63 mag (Vega)."
)


def test_a_date_only_row_takes_the_time_the_circular_states() -> None:
    llm = _stub(
        46389, photometry=[PhotometryExt(filter="J", limiting_mag=19.63, obs_time="2026-11-27")]
    )
    merged = _merge(_stub(46389), llm, _GCN_46389_BODY)
    row = merged.photometry[0]
    assert row.obs_time == "2026-11-27T16:55:58Z"
    assert row.obs_mjd_error is None


def test_an_mjd_with_its_time_dropped_takes_the_time_the_circular_states() -> None:
    llm = _stub(46389, photometry=[PhotometryExt(filter="J", limiting_mag=19.63, obs_mjd=61371.0)])
    merged = _merge(_stub(46389), llm, _GCN_46389_BODY)
    assert merged.photometry[0].obs_mjd == pytest.approx(61371.70553, abs=1e-5)


def test_a_date_only_row_with_no_time_stated_is_flagged() -> None:
    body = "We observed the field on 2026 Nov 27 and detect a source with J = 17.1 +/- 0.1."
    llm = _stub(1, photometry=[PhotometryExt(filter="J", mag=17.1, obs_mjd=61371.0)])
    merged = _merge(_stub(1), llm, body)
    row = merged.photometry[0]
    assert (row.obs_mjd, row.obs_time, row.obs_mjd_error) == (61371.5, "2026-11-27", 0.5)


def test_a_stated_midnight_is_a_time_not_a_dropped_one() -> None:
    body = "Our observation started at 00:00 UT on 2026 Nov 27, giving J = 17.1 +/- 0.1."
    llm = _stub(1, photometry=[PhotometryExt(filter="J", mag=17.1, obs_mjd=61371.0)])
    merged = _merge(_stub(1), llm, body)
    row = merged.photometry[0]
    assert (row.obs_mjd, row.obs_mjd_error) == (61371.0, None)


def test_a_stated_date_does_not_replace_a_time_on_that_date() -> None:
    # The body names only the day; the model's time of day on it is finer.
    body = "We observed the field on 2026 Nov 27 and detect a source with J = 17.1 +/- 0.1."
    llm = _stub(1, photometry=[PhotometryExt(filter="J", mag=17.1, obs_mjd=61371.7055)])
    merged = _merge(_stub(1), llm, body)
    assert merged.photometry[0].obs_mjd == 61371.7055
    assert merged.photometry[0].obs_mjd_error is None


def test_two_epochs_on_one_day_go_to_the_measurement_each_precedes() -> None:
    # GCN 46410: SLT at MJD 61379.470, GOTO at MJD 61379.499, each followed by
    # its own magnitude.
    body = (
        "The 40-cm Seisi Lulin Telescope (SLT) at Lulin Observatory, Taiwan, observed "
        "the transient on 2026 December 5 at MJD 61379.470, corresponding to 4.345 days "
        "after the GRB trigger. We measure an AB magnitude of r = 20.14 +/- 0.16.\n\n"
        "Independently, GOTO-South located at SSO observed the transient at MJD 61379.499, "
        "in L-band (g+r, 400-700nm) approximately 42 minutes later than the SLT epoch, "
        "and measured L = 20.30 +/- 0.15 AB mag in template subtracted images."
    )
    llm = _stub(
        46410,
        photometry=[
            PhotometryExt(filter="r", mag=20.14, mag_error=0.16, obs_time="2026-12-05"),
            PhotometryExt(filter="L", mag=20.30, mag_error=0.15, obs_time="2026-12-05"),
        ],
    )
    # The rows share one date-only epoch. The prose's first stated epoch would
    # put both at the SLT time; each is paired with the epoch it follows.
    merged = _merge(_stub(46410), llm, body)
    epochs = [r.obs_mjd for r in merged.photometry]
    assert epochs == [pytest.approx(61379.470), pytest.approx(61379.499)]
    assert all(r.obs_mjd_error is None for r in merged.photometry)


def test_gcn_46458_rows_flattened_onto_t0_are_timed_from_the_vt_table() -> None:
    # End to end with the real regex extractor: it reads the VT table and times
    # each row at T0 plus its mid-time, and the model's rows, all stamped at T0,
    # take those epochs. The report found these four points at one instant.
    from circex.extract.regex import RegexExtractor

    llm = _stub(46458, photometry=_vt_rows(_T0_MJD, _T0_MJD, _T0_MJD, _T0_MJD))
    merged = HybridExtractor(RegexExtractor(), _Fixed(llm, "llm")).extract(
        Circular(circular_id=46458, subject="GRB 261216B", body=_GCN_46458_BODY)
    )
    epochs = [r.obs_mjd for r in merged.photometry]
    assert epochs == [pytest.approx(m, abs=1e-5) for m in (_MID_1, _MID_1, _MID_2, _MID_2)]
