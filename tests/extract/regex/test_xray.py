"""X-ray energy-flux parsing, the instrument crosswalk, and flux-space mapping."""

from __future__ import annotations

import pytest

from circex.bot.skyportal_map import energy_flux_to_ujy, to_actions
from circex.extract.protocol import Circular
from circex.extract.regex.extractor import RegexExtractor
from circex.extract.regex.xray import (
    bandpass_for_band,
    bandpass_for_instrument,
    parse_xray_with_spans,
)
from circex.schema import (
    CircularExtraction,
    Event,
    ExtractionMeta,
    Localization,
    PhotometryExt,
)

# GCN 45497, an EP-FXT non-detection.
GCN_45497 = (
    "EP-FXT performed a follow-up observation of EP260901a (Liang et al., GCN 45487) "
    "starting at 2026-09-01T22:26:36 (UTC), approximately 17 hours after the WXT "
    "detection. With an exposure time of 4 ks, no significant X-ray source was "
    "detected within the 2.4 arcmin radius of the EP-WXT position. The derived "
    "0.5-10 keV upper limit is about 1.0e-13 erg cm^-2 s^-1."
)


def test_an_upper_limit_carries_its_band_and_instrument() -> None:
    rows = [row for row, _ in parse_xray_with_spans(GCN_45497)]
    assert len(rows) == 1
    row = rows[0]
    assert row.is_detection is False
    assert row.limiting_energy_flux == 1e-13
    assert row.energy_band_kev == [0.5, 10.0]
    assert row.bandpass == "epfxt"


def test_the_observing_instrument_wins_over_one_named_for_context() -> None:
    """45497 quotes the EP-WXT position; the flux is FXT's."""
    assert bandpass_for_instrument(GCN_45497) == "epfxt"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Swift/XRT observed the field", "swiftxrt"),
        ("SVOM/MXT began observing", "svommxt"),
        ("the ECLAIRs trigger", "svomeclairs"),
        ("NICER observations", "nicerxti"),
    ],
)
def test_instruments_map_to_their_bandpass(text: str, expected: str) -> None:
    assert bandpass_for_instrument(text) == expected


def test_the_band_fallback_never_names_a_spacecraft() -> None:
    """A quoted 0.3-10 keV range is not evidence that EP observed it."""
    assert bandpass_for_band(0.3, 10.0) == "swiftxrt"


@pytest.mark.parametrize(
    "text",
    [
        # a fluence carries no per-second term
        "The burst had a fluence of 9x10^-7 erg/cm^2 in the 10-1000 keV band.",
        # a luminosity carries no per-area term
        "This corresponds to a 0.3-10 keV luminosity of 2e44 erg/s.",
    ],
)
def test_fluence_and_luminosity_are_not_photometry(text: str) -> None:
    assert parse_xray_with_spans(text) == []


def test_a_quoted_uncertainty_is_not_read_as_the_value() -> None:
    rows = [
        row
        for row, _ in parse_xray_with_spans(
            "Peak Flux: 3.5e-12 +/- 2.1e-12 erg cm^-2 s^-1 (0.3-10 keV) from Swift/XRT."
        )
    ]
    assert rows[0].energy_flux == 3.5e-12


def test_an_asymmetric_error_does_not_split_the_exponent() -> None:
    """'2.6 (+1.1, -0.9) e-14' is one number, not a 2.6 followed by a 14."""
    rows = [
        row
        for row, _ in parse_xray_with_spans(
            "The XRT count rate corresponds to a 0.3-10 keV flux of "
            "2.6 (+1.1, -0.9) e-14 erg/cm^2/s."
        )
    ]
    assert rows[0].energy_flux == pytest.approx(2.6e-14)


def test_energy_flux_converts_to_a_band_averaged_flux_density() -> None:
    # 1e-13 erg/cm2/s spread over 0.5-10 keV
    assert energy_flux_to_ujy(1e-13, [0.5, 10.0]) == pytest.approx(4.353e-3, rel=1e-3)


@pytest.mark.parametrize("band", [[10.0, 0.5], [1.0], [0.0, 10.0]])
def test_an_unusable_band_converts_to_nothing(band: list[float]) -> None:
    assert energy_flux_to_ujy(1e-13, band) is None


def _extraction(row: PhotometryExt) -> CircularExtraction:
    return CircularExtraction(
        circular_id=45497,
        event=Event(event_name="EP260901a"),
        localization=Localization(ra=10.0, dec=-20.0, ra_dec_error=0.0005),
        photometry=[row],
        extraction_meta=ExtractionMeta(extractor="regex"),
    )


def test_an_xray_limit_becomes_a_null_flux_point() -> None:
    row = PhotometryExt(
        energy_band_kev=[0.5, 10.0],
        limiting_energy_flux=1e-13,
        limiting_mag_sigma=3.0,
        bandpass="epfxt",
        obs_mjd=61284.9,
    )
    payload = to_actions(_extraction(row), default_instrument_id=9).photometry[0].to_payload()
    assert payload["flux"] is None
    assert payload["fluxerr"] == pytest.approx(4.353e-3 / 3.0, rel=1e-3)
    assert payload["zp"] == 23.9
    assert payload["filter"] == "epfxt"


def test_an_xray_detection_keeps_the_original_flux_in_altdata() -> None:
    row = PhotometryExt(
        energy_band_kev=[0.3, 10.0],
        energy_flux=3.5e-12,
        energy_flux_error=2.1e-12,
        bandpass="swiftxrt",
        obs_mjd=61284.9,
    )
    point = to_actions(_extraction(row), default_instrument_id=9).photometry[0]
    assert point.altdata["energy_flux_cgs"] == 3.5e-12
    assert point.altdata["energy_band_kev"] == [0.3, 10.0]


def test_a_bandpass_routes_to_its_own_instrument() -> None:
    """EP carries both WXT and FXT, so a telescope-keyed map cannot separate them."""
    row = PhotometryExt(
        energy_band_kev=[0.5, 10.0],
        limiting_energy_flux=1e-13,
        bandpass="epfxt",
        obs_mjd=61284.9,
    )
    actions = to_actions(
        _extraction(row),
        bandpass_instrument_map={"epwxt": 1183, "epfxt": 1184},
        default_instrument_id=1180,
    )
    assert actions.photometry[0].instrument_id == 1184


def test_an_unmapped_bandpass_still_falls_back_to_the_default() -> None:
    row = PhotometryExt(
        energy_band_kev=[0.5, 10.0],
        limiting_energy_flux=1e-13,
        bandpass="epfxt",
        obs_mjd=61284.9,
    )
    actions = to_actions(_extraction(row), default_instrument_id=1180)
    point = actions.photometry[0]
    assert point.instrument_id == 1180
    assert point.altdata["instrument_fallback"] is True


# GCN 45969, EP-FXT fluxes in a circular that opens with the WXT detection.
GCN_45969 = (
    "The X-ray transient EP261015a was detected by the Wide-field X-ray Telescope (WXT) "
    "onboard the Einstein Probe (EP) mission at 2026-10-15T13:15:36 UTC (Li et al., GCN "
    "45956). Follow-up observations with the Follow-up X-ray Telescope (FXT) onboard EP began "
    "at 2026-10-16T04:31:12 UTC, approximately 15.26 hours after the WXT trigger, with an "
    "exposure time of 3231 s.\n\n"
    "We stacked the FXT-A and FXT-B data. Within the EP/WXT error circle (Li et al., GCN "
    "45956), no X-ray source was detected at the position of the optical candidate. The "
    "derived 0.5-10 keV flux upper limit is approximately 1.33 x 10^-13 erg cm^-2 s^-1 (90% "
    "confidence level)."
)


def test_45969_a_follow_up_flux_is_the_follow_up_instruments() -> None:
    rows = [row for row, _ in parse_xray_with_spans(GCN_45969)]
    assert [(r.bandpass, r.limiting_energy_flux) for r in rows] == [("epfxt", 1.33e-13)]


def test_45969_a_follow_up_flux_is_timed_from_the_follow_up_not_the_trigger() -> None:
    extraction = RegexExtractor().extract(
        Circular(circular_id=45969, subject="EP261015a: EP-FXT", body=GCN_45969)
    )
    (row,) = [r for r in extraction.photometry if r.energy_band_kev]
    assert row.obs_time == "2026-10-16T04:31:12Z"


# GCN 45069: the WXT detection and the FXT follow-up, each with its own time.
GCN_45069 = (
    "We report on the detection of an X-ray transient, designated EP260628b, by the "
    "Wide-field X-ray Telescope (WXT) on board the Einstein Probe (EP) mission. The transient "
    "started at 2026-06-28T10:04:53 (UTC) and lasted for about 1000 s.\n\n"
    "The average WXT 0.5-4 keV spectrum can be fitted by an absorbed power-law model. The "
    "derived average unabsorbed 0.5-4 keV flux is 7.18 (-1.80/+2.41) x 10^-11 erg cm^-2 "
    "s^-1.\n\n"
    "EP-FXT performed a follow-up observation of EP260628b starting at 2026-06-29T09:55:12 "
    "(UTC), approximately 1 day after the WXT detection. With an exposure time of 1.7 ks, two "
    "X-ray sources were detected within the 2.6 arcmin radius of the EP-WXT position.\n\n"
    "The first source is located at R.A. = 327.6070 deg, Dec. = -29.3276 deg. The angular "
    "separation from the WXT position is 0.28 arcmin. The derived unabsorbed 0.5-10 keV flux "
    "is 1.61 (-0.30/+0.45) x 10^-13 erg cm^-2 s^-1."
)


def test_45069_each_flux_takes_its_instrument_and_the_time_stated_before_it() -> None:
    extraction = RegexExtractor().extract(
        Circular(circular_id=45069, subject="EP260628b: EP-WXT and EP-FXT", body=GCN_45069)
    )
    rows = [(r.bandpass, r.obs_time) for r in extraction.photometry if r.energy_band_kev]
    assert rows == [("epwxt", "2026-06-28T10:04:53Z"), ("epfxt", "2026-06-29T09:55:12Z")]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # GCN 43663: the triggers a burst was detected by did not measure the flux.
        (
            "EP-FXT performed a follow-up observation on GRB 260208B detected by Fermi/GBM "
            "(The Fermi GBM team, GCN 43638), Fermi/LAT (Longo et al., GCN 43647) and SVOM/GRM "
            "(Luo et al., GCN 43650) at 2026-02-09T06:37:35 (UTC).\n\nSource 1: EPF_J063834.1\n"
            "Flux: 1.12 x 10^-13 erg/cm^2/s (observed, 0.5-10 keV)\nThe position is consistent "
            "with the source 1 detected by Swift-XRT (Evans et al., GCN 43651).",
            "epfxt",
        ),
        # GCN 39700: "also detected as GRB 250311A by MAXI" names a trigger.
        (
            "Following the detection of the fast X-ray transient EP250311a, also detected as "
            "GRB 250311A by MAXI (Tatano et al., GCN 39660), we performed an observation with "
            "the Follow-up X-ray Telescope (FXT) on board Einstein Probe. Both of the sources "
            "have the flux at the level of ~ 5e-14 erg/cm2/s in 0.5-10 keV.",
            "epfxt",
        ),
        # GCN 40027: an earlier MXT result the XRT flux is compared with.
        (
            "We have analysed 2.4 ks of XRT data for the SVOM/ECLAIRs-detected burst GRB "
            "250402A. The XRT spectrum shows fading compared to the flux reported by previous "
            "MXT observations (Maggi et al., GCN 40019).\n\nSource 1:\n  Flux: 1.9 (+/-0.5) "
            "x10-12 erg cm-2 s-1 (observed, 0.3-10 keV)\n\nThis XRT position is 1.07 arcsec "
            "away from the optical position.",
            "swiftxrt",
        ),
        # GCN 41358: XRT's prompt flux, in a circular that names BAT first.
        (
            "At 07:34:59 UT, the Swift Burst Alert Telescope (BAT) triggered and located GRB "
            "250814A. The XRT began observing the field at 07:37:54.1 UT, 174.3 seconds after "
            "the BAT trigger. This location is 57 arcseconds from the BAT onboard position. "
            "The initial flux in the 2.5 s image was 7.47e-10 erg cm^-2 s^-1 (0.2-10 keV).",
            "swiftxrt",
        ),
        # GCN 44690: the trigger's own flux, before any follow-up is named.
        (
            "EP260518a was detected by the Wide-field X-ray Telescope (WXT) aboard the Einstein "
            "Probe (EP) mission at 2026-05-18 13:44:21 UTC. The measured 0.5-4 keV flux was "
            "approximately 2.5 x 10^-11 erg cm^-2 s^-1.\n\nFollow-up observations were "
            "performed with the Follow-up X-ray Telescope (FXT) aboard EP.",
            "epwxt",
        ),
    ],
)
def test_the_instrument_that_measured_a_flux_not_one_named_for_context(
    text: str, expected: str
) -> None:
    rows = [row for row, _ in parse_xray_with_spans(text)]
    assert [r.bandpass for r in rows] == [expected]
