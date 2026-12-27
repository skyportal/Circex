"""Guards that hold an extraction to what its circular's text supports.

The cases are the ones Fritz showed: an ATCA 95 GHz "detection" read off the
photon flux in a Fermi-LAT circular (GCN 46412), a magnitude of a source GCN
46400 calls unrelated, and a host's photometric redshift with no measure
(GCN 46404).
"""

from __future__ import annotations

from typing import Any

import pytest
from structlog.testing import capture_logs

from circex.extract.guards import apply_text_guards, infer_redshift_measure
from circex.extract.hybrid import HybridExtractor
from circex.extract.protocol import Circular
from circex.schema import CircularExtraction

GCN_46412 = (
    "R. Gupta (NASA GSFC) and N. Di Lalla (Stanford University) report on behalf of the "
    "Fermi-LAT Collaboration:\n\n"
    "On December 5, 2026 Fermi-LAT detected high-energy emission from GRB 261205A, which was "
    "also detected by Fermi-GBM (trigger 818189848 / 261205790).\n\n"
    "The best LAT on-ground location is found to be\n\n"
    "RA, Dec = 98.59, -29.37 (degrees, J2000)\n\n"
    "with an error radius of 0.26 deg (90% containment, statistical error only). This was 48 "
    "deg from the LAT boresight at the time of the GBM trigger:\n\n"
    "T0 = 18:57:23.20 UT.\n\n"
    "The data from the Fermi-LAT show a significant increase in the event rate after the GBM "
    "trigger that is spatially correlated with the GBM emission with high significance. The "
    "photon flux above 100 MeV in the time interval**0-1000 s after the GBM trigger is "
    "(4.8 +/- 1.2) E-6**ph/cm2/s.\n\n"
    "The estimated photon index above 100 MeV is -2.0 +/- 0.2. The highest-energy photon is a "
    "3.6 GeV event which is observed 38 seconds after the GBM trigger.\n"
)

# GCN 46400, from the limit to the source it disowns.
GCN_46400 = (
    "In our difference image we do not identify any sources within the NuSTAR uncertainty "
    "region down to a 3-sigma upper limit of:\n\n"
    "r > 25.0 (AB)\n\n"
    "We note the presence of a source approximately 1’ from the NuSTAR localisation in "
    "our stacked image, not seen in our archival image, Legacy Survey DR11 or Euclid DR1 at:"
    "\n\n"
    "R.A (J2000) : 05:43:38.77\n"
    "Dec. (J2000) : -40:56:28.17\n\n"
    "For this source, we measure a magnitude of r = 24.18 +/- 0.10 (AB). Given its "
    "significant distance from the NuSTAR localisation, we interpret this source to be "
    "unrelated. \n\n"
    "Our photometry was calibrated using nearby stars from the Legacy Survey and is not "
    "corrected for Galactic extinction.\n"
)

# GCN 46401: a radio limit, for a body that does state a flux density.
RADIO_46401 = (
    "The Stokes I continuum image is at 8.5 GHz. From the image rms noise of 10 µJy/beam, "
    "we derive a 3σ upper limit of 30 µJy on the flux density of an unresolved radio "
    "counterpart.\n"
)

ATCA_95GHZ: dict[str, Any] = {
    "telescope": "ATCA",
    "frequency_ghz": 95.0,
    "flux_density": 4.8,
    "flux_density_error": 1.2,
    "flux_density_unit": "uJy",
    "bandpass": "radio-95GHz",
}


def _llm(circular_id: int, **fields: Any) -> CircularExtraction:
    return CircularExtraction.model_validate(
        {"circular_id": circular_id, "extraction_meta": {"extractor": "llm"}, **fields}
    )


def _span(snippet: str) -> dict[str, Any]:
    return {"start": 0, "end": len(snippet), "snippet": snippet}


# ---- radio rows ----


def test_46412_radio_row_from_a_circular_with_no_radio_content_is_dropped() -> None:
    extraction = _llm(
        46412,
        photometry=[ATCA_95GHZ],
        provenance={"photometry[0]": _span("(4.8 +/- 1.2) E-6**ph/cm2/s")},
    )
    guarded = apply_text_guards(extraction, GCN_46412)
    assert guarded.photometry == []
    assert guarded.provenance == {}


def test_a_radio_value_written_only_as_a_photon_flux_is_dropped() -> None:
    # The body states a flux density, so it is the value that gives the row away.
    body = GCN_46412 + "\n" + RADIO_46401
    extraction = _llm(
        46412,
        photometry=[
            ATCA_95GHZ,
            {"frequency_ghz": 8.5, "limiting_flux_density": 30.0, "flux_density_unit": "uJy"},
        ],
    )
    guarded = apply_text_guards(extraction, body)
    assert [(r.frequency_ghz, r.limiting_flux_density) for r in guarded.photometry] == [(8.5, 30.0)]


@pytest.mark.parametrize(
    "unit",
    ["µJy", "μJy", "uJy", "microJy", "micro-Jy", "mJy", "milliJy", "Jy", "mJy/beam"],
)
def test_any_flux_density_unit_admits_a_radio_row(unit: str) -> None:
    body = f"We detect a source at 10 GHz with a flux density of 42.2 +/- 4.5 {unit}."
    extraction = _llm(1, photometry=[{"frequency_ghz": 10.0, "flux_density": 42.2}])
    assert len(apply_text_guards(extraction, body).photometry) == 1


@pytest.mark.parametrize(
    "unit",
    ["muJy", "\\muJy", "mu Jy", "$\\mu$Jy", "µJy/beam", "uJy beam^-1", "mJy/beam", "nJy"],
)
def test_a_micro_prefix_spelled_out_in_latin_or_tex_admits_a_radio_row(unit: str) -> None:
    # A circular that writes its flux densities only as "muJy" or "\muJy" still
    # states a flux density; its radio rows are not phantoms.
    body = f"We detect the radio afterglow at 6 GHz with a flux density of 45 +/- 8 {unit}."
    extraction = _llm(1, photometry=[{"frequency_ghz": 6.0, "flux_density": 45.0}])
    assert len(apply_text_guards(extraction, body).photometry) == 1


def test_a_name_that_starts_with_jy_is_not_a_flux_density() -> None:
    body = "Jyoti et al. observed the field at 6 GHz; a flux of 45 counts was recorded."
    extraction = _llm(1, photometry=[{"frequency_ghz": 6.0, "flux_density": 45.0}])
    assert apply_text_guards(extraction, body).photometry == []


def test_a_radio_value_written_only_as_an_energy_flux_is_dropped() -> None:
    body = (
        "The estimated flux of the flare is around 1.4 x 10^(-10) erg/s/cm^2 in 0.5-4.0 keV. "
        "No radio counterpart is seen to 0.03 mJy."
    )
    extraction = _llm(1, photometry=[{"frequency_ghz": 5.5, "flux_density": 1.4}])
    assert apply_text_guards(extraction, body).photometry == []


def test_a_radio_value_the_circular_writes_as_a_flux_density_stays() -> None:
    body = "We measure a flux density of 4.8 +/- 1.2 mJy at 95 GHz with ATCA."
    extraction = _llm(1, photometry=[ATCA_95GHZ | {"flux_density_unit": "mJy"}])
    assert len(apply_text_guards(extraction, body).photometry) == 1


# ---- optical rows ----


def test_46400_magnitude_of_the_unrelated_source_is_dropped() -> None:
    extraction = _llm(
        46400,
        photometry=[
            {"filter": "r", "mag": 24.18, "mag_error": 0.10},
            {"filter": "r", "limiting_mag": 25.0, "limiting_mag_sigma": 3.0},
        ],
        provenance={
            "photometry[0]": _span("r = 24.18 +/- 0.10"),
            "photometry[1]": _span("r > 25.0"),
            "photometry[1].limiting_mag": _span("25.0"),
            "redshift": _span("z"),
        },
    )
    guarded = apply_text_guards(extraction, GCN_46400)
    assert [(r.mag, r.limiting_mag) for r in guarded.photometry] == [(None, 25.0)]
    # The surviving row's provenance follows it to its new index.
    assert set(guarded.provenance) == {
        "photometry[0]",
        "photometry[0].limiting_mag",
        "redshift",
    }
    assert guarded.provenance["photometry[0]"].snippet == "r > 25.0"


def test_trailing_zeros_still_place_a_value_in_the_unrelated_passage() -> None:
    extraction = _llm(46400, photometry=[{"filter": "r", "mag": 24.180}])
    assert apply_text_guards(extraction, GCN_46400).photometry == []


def test_a_magnitude_the_body_never_writes_stays() -> None:
    extraction = _llm(46400, photometry=[{"filter": "g", "mag": 23.71}])
    assert len(apply_text_guards(extraction, GCN_46400).photometry) == 1


def test_a_magnitude_also_written_outside_the_passage_stays() -> None:
    body = GCN_46400 + "\nIn a second epoch the transient itself has r = 24.18 +/- 0.15.\n"
    extraction = _llm(46400, photometry=[{"filter": "r", "mag": 24.18}])
    assert len(apply_text_guards(extraction, body).photometry) == 1


def test_a_counterpart_weighed_against_chance_keeps_its_magnitude() -> None:
    # A chance coincidence the circular calls improbable is the case for the
    # counterpart, not against it.
    body = (
        "We detect an uncatalogued source inside the XRT error circle at RA = 12:34:56.78, "
        "Dec = +12:34:56.7 (J2000) with r = 20.15 +/- 0.05 (AB). The probability that this "
        "source is a chance coincidence is below 1%, so we consider it the optical afterglow."
    )
    extraction = _llm(1, photometry=[{"filter": "r", "mag": 20.15, "mag_error": 0.05}])
    assert len(apply_text_guards(extraction, body).photometry) == 1


def test_a_circular_without_an_unrelated_source_keeps_every_magnitude() -> None:
    body = "We detect the afterglow at r = 24.18 +/- 0.10 (AB)."
    extraction = _llm(1, photometry=[{"filter": "r", "mag": 24.18}])
    assert len(apply_text_guards(extraction, body).photometry) == 1


# GCN 46087: Xinglong's own clear-band limit beside the limits NOT and SVOM/VT
# reported, which any extractor may read as rows of this circular.
GCN_46087 = (
    "The representative 5-sigma point-source limiting magnitude measured from blank-sky "
    "apertures on the observed stack is 20.13 mag in the clear band.\n\n"
    "NOT reported 5-sigma limits of r > 23.9 and z > 21.5 mag (Zhu et al., GCN 45882), and "
    "SVOM/VT reported 3-sigma limits of VT_B > 23.4 and VT_R > 23.1 mag (Ma et al., GCN 45884)."
)


def test_46087_limits_quoted_from_other_circulars_are_dropped() -> None:
    extraction = _llm(
        46087,
        photometry=[
            {"filter": "clear", "limiting_mag": 20.13},
            {"filter": "r", "limiting_mag": 23.9},
            {"filter": "z", "limiting_mag": 21.5},
            {"filter": "VT_B", "limiting_mag": 23.4},
            {"filter": "VT_R", "limiting_mag": 23.1},
        ],
    )
    with capture_logs() as logs:
        guarded = apply_text_guards(extraction, GCN_46087)
    assert [(r.filter, r.limiting_mag) for r in guarded.photometry] == [("clear", 20.13)]
    assert {log["reason"] for log in logs} == {
        "magnitude stated only as quoted from another circular"
    }


def test_42751_the_archival_host_magnitude_is_dropped() -> None:
    body = (
        "In the NOT image, we measure an AB magnitude of r = 20.52+/-0.04. At this location, a "
        "source can be marginally seen in the deeper Legacy Source images, with an AB magnitude "
        "of r = 24.18 +/- 0.26."
    )
    extraction = _llm(
        42751, photometry=[{"filter": "r", "mag": 20.52}, {"filter": "r", "mag": 24.18}]
    )
    assert [r.mag for r in apply_text_guards(extraction, body).photometry] == [20.52]


def test_41112_an_objects_catalogue_magnitudes_are_dropped() -> None:
    body = (
        "The magnitudes of J222746.80+384743.9 in SDSS-DR12 are g = 21.54 +/- 0.06 and r = "
        "20.58 +/- 0.04, and i = 20.13 +/- 0.04, which can be transformed by Lupton 2005 "
        "transformation into R = 20.31 +/- 0.11. The preliminary photometry of SDSS "
        "J222746.80+384743.9 is provided below:\n\n"
        "Date       UT start      t-T0     Exp.    Filter  OT     Err.      UL     Telescope\n"
        "2025-07-13 19:59:02    0.14313    67*60     R     19.28  0.14     19.7      AS-32\n"
    )
    extraction = _llm(
        41112,
        photometry=[
            {"filter": "g", "mag": 21.54},
            {"filter": "r", "mag": 20.58},
            {"filter": "i", "mag": 20.13},
            {"filter": "R", "mag": 20.31},
            {"filter": "R", "mag": 19.28},
        ],
    )
    assert [r.mag for r in apply_text_guards(extraction, body).photometry] == [19.28]


def test_46441_a_magnitude_read_from_a_table_of_galaxies_is_dropped() -> None:
    body = (
        "The optical transient was detected at a peak magnitude of 15.03+/-0.02 AB mag in "
        "TESS' broadband filter. Additionally, below, we find two nearby extended objects in "
        "LSDR11:\n\n"
        '| Separation (") | Type | Mag g        | Mag r        | Mag i        | Mag z        '
        "| photo_z       | p_cc   \n"
        "| -------------- | ---- | ------------ | ------------ | ------------ | ------------ "
        "| ------------- |------------- |\n"
        "| 3.69           | DEV  | 24.21 ± 0.21 | 23.08 ± 0.12 | 21.95 ± 0.06 | 21.28 ± 0.05 "
        "| 0.841 ± 0.208 |0.13|\n"
    )
    extraction = _llm(
        46441,
        photometry=[{"filter": "clear", "mag": 15.03}, {"filter": "g", "mag": 24.21}],
    )
    assert [r.mag for r in apply_text_guards(extraction, body).photometry] == [15.03]


def test_41061_a_predicted_flux_density_is_dropped() -> None:
    body = (
        "Extrapolating the decay, the expected 350 GHz flux density at the time of our JCMT "
        "observations would be ~4 mJy. We do not detect the source."
    )
    extraction = _llm(
        41061, photometry=[ATCA_95GHZ | {"flux_density": 4.0, "flux_density_unit": "mJy"}]
    )
    assert apply_text_guards(extraction, body).photometry == []


def test_a_quoted_value_the_circular_also_measures_stays() -> None:
    body = GCN_46087 + "\nIn our own stack we also reach r > 23.9 at the FXT position."
    extraction = _llm(46087, photometry=[{"filter": "r", "limiting_mag": 23.9}])
    assert len(apply_text_guards(extraction, body).photometry) == 1


# ---- redshift measure ----

GCN_46404_HOST = (
    "The source is 2.3” offset from B=18.75 mag galaxy with photo_z=0.04±0.01 (Legacy "
    "Survey, DR11). This redshift suggests a distance of ~180 Mpc, implying a peak absolute "
    "magnitude L=-16.8 AB mag."
)
GCN_46409_LINES = (
    "Detection of a number of narrow emission lines allows us to securely measure the "
    "redshift of the host (so far not catalogued) to be z = 0.0505 +/- 0.0001.\n\n\nThe "
    "transient spectrum is a good match to the Ca-rich SN 2016hgs."
)
GCN_46422_GBM = (
    "Assuming the optical transient AT2026alij is associated with GRB261201A, using the "
    "redshift of z=0.0505 and the power law function with an exponential high-energy cutoff "
    "spectrum, the isotropic equivalent energy of this GRB is Eiso=(7.9 +/- 1.0)E47 erg."
)


def test_a_photometric_redshift_is_named_photometric() -> None:
    extraction = _llm(46404, redshift={"redshift": 0.04, "redshift_error": 0.01})
    guarded = apply_text_guards(extraction, GCN_46404_HOST)
    assert guarded.redshift is not None
    assert guarded.redshift.redshift_measure == "photometric"


def test_a_redshift_read_from_emission_lines_is_spectroscopic() -> None:
    extraction = _llm(46409, redshift={"redshift": 0.0505})
    guarded = apply_text_guards(extraction, GCN_46409_LINES)
    assert guarded.redshift is not None
    assert guarded.redshift.redshift_measure == "spectroscopic"


def test_a_gamma_ray_spectrum_says_nothing_about_the_measure() -> None:
    assert infer_redshift_measure(GCN_46422_GBM, 0.0505) is None


def test_a_stated_measure_is_left_alone() -> None:
    extraction = _llm(46404, redshift={"redshift": 0.04, "redshift_measure": "spectroscopic"})
    guarded = apply_text_guards(extraction, GCN_46404_HOST)
    assert guarded.redshift is not None
    assert guarded.redshift.redshift_measure == "spectroscopic"


def test_a_number_that_is_not_the_redshift_lends_it_no_context() -> None:
    # "0.04" here is a magnitude error beside the word photometric.
    body = "Our photometric calibration gives r = 21.30 +/- 0.04 against PS1."
    assert infer_redshift_measure(body, 0.04) is None


# GCN 18118 (iPTF): the SN's redshift from its spectrum, then, for another
# candidate, a host's photometric redshift whose error happens to be the same
# number.
GCN_18118 = (
    "A low resolution spectrum obtained with the Double Spectrograph (DBSP) on the \n"
    "Palomar 200-inch Hale Telescope at 9:59 UT on 2015-08-07 suggest that the source is \n"
    "a Type Ia SN at a redshift of z = 0.07 (from SN features).\n\n"
    "iPTF15bwf, at the coordinates:\n"
    " RA(J2000) = 22h 35m 56.44s (338.985184 deg)\n"
    " Dec(J2000) = +23d 58' 42.7\" (+23.978529 deg)\n"
    "The source is located near the resolved galaxy SDSS J223556.44,+235842.3,\n"
    "with a photometric redshift = 0.10 +/- 0.07.\n"
)


def test_the_error_of_another_redshift_is_not_a_statement_of_this_one() -> None:
    assert infer_redshift_measure(GCN_18118, 0.07) == "spectroscopic"
    extraction = _llm(18118, redshift={"redshift": 0.07})
    guarded = apply_text_guards(extraction, GCN_18118)
    assert guarded.redshift is not None
    assert guarded.redshift.redshift_measure == "spectroscopic"


@pytest.mark.parametrize(
    "body",
    [
        pytest.param("with a photometric redshift = 0.10 +/- 0.07.", id="plus-minus"),
        pytest.param("with a photometric redshift = 0.10 ± 0.07.", id="plus-minus-sign"),
        pytest.param("a photometric redshift in the range 0.02 < z < 0.07.", id="a-bound"),
        pytest.param("a photometric redshift of 0.10, and a seeing of 0.07 arcsec", id="later"),
    ],
)
def test_a_number_inside_another_quantity_is_not_the_redshift(body: str) -> None:
    assert infer_redshift_measure(body, 0.07) is None


@pytest.mark.parametrize(
    ("body", "measure"),
    [
        ("we measure a photometric redshift of z = 0.07 for the host.", "photometric"),
        ("the host has photo_z=0.07±0.01 in Legacy Survey DR10.", "photometric"),
        ("the spectrum places the source at z~0.07.", "spectroscopic"),
        ("from the spectrum we derive a redshift of approximately 0.07.", "spectroscopic"),
        ("the spectrum gives a redshift 0.07 for the SN.", "spectroscopic"),
    ],
)
def test_the_redshift_value_itself_still_lends_its_context(body: str, measure: str) -> None:
    assert infer_redshift_measure(body, 0.07) == measure


# GCN 40024: "photometric" belongs to the catalogue's z_phot, the next value.
GCN_40024_LINES = (
    "Emission lines are detected in the visible and near-infrared arms, which we identify "
    "as H-alpha, [O III] 5007 and the [O II] 3726,3729 doublet at a common redshift of z = "
    "0.950. This value is consistent with the photometric solution z_phot = 1.12 +/- 0.18 "
    "from the Legacy Survey."
)


def test_a_cue_describing_the_next_redshift_does_not_name_this_ones_measure() -> None:
    assert infer_redshift_measure(GCN_40024_LINES, 0.95) == "spectroscopic"
    assert infer_redshift_measure(GCN_40024_LINES, 1.12) == "photometric"


# ---- a redshift that is not the transient's ----

GCN_39473_ESO = (
    "We note the presence of the Emission-line Galaxy ESO 340-26\n"
    "in the BAT error box.  This is a bright (B=14.8, R=10.9) extended\n"
    "(1.4 arcmin) galaxy at z ~ 0.018 .\n"
)


def test_a_field_galaxys_redshift_read_by_any_extractor_is_dropped() -> None:
    """GCN 39473's emission-line galaxy made 0.018 spectroscopic and outranked GRB
    250225B's X-shooter redshift."""
    extraction = _llm(
        39473,
        redshift={"redshift": 0.018},
        provenance={"redshift": _span("z ~ 0.018")},
    )
    with capture_logs() as logs:
        guarded = apply_text_guards(extraction, GCN_39473_ESO)
    assert guarded.redshift is None
    assert "redshift" not in guarded.provenance
    assert any(entry["event"] == "text_guard_dropped_redshift" for entry in logs)


GCN_44565_BODY = (
    "A number of strong metal absorption features are detected, which we interpret as due "
    "to SII, SiII, SiII*, OI, CII all at a common redshift of 2.006 +/- 0.001, which we "
    "suggest to be the redshift of GRB 260511B. Multiple intervening systems are also "
    "detected in the spectrum, including a strong system at z = 1.437 with lines due to "
    "SiII, CIV, FeII, AlII, AlIII, MgII."
)
GCN_44565_SUBJECT = "GRB 260511B: OSIRIS+/GTC redshift z=2.006"


def test_the_redshift_the_subject_announces_replaces_an_intervening_absorber() -> None:
    extraction = _llm(44565, redshift={"redshift": 1.437, "redshift_measure": "spectroscopic"})
    guarded = apply_text_guards(extraction, GCN_44565_BODY, GCN_44565_SUBJECT)
    assert guarded.redshift is not None
    assert guarded.redshift.redshift == 2.006
    assert guarded.provenance["redshift"].snippet == "redshift of 2.006"


def test_the_subject_vouches_for_the_value_the_extraction_already_has() -> None:
    extraction = _llm(44565, redshift={"redshift": 2.006})
    guarded = apply_text_guards(extraction, GCN_44565_BODY, GCN_44565_SUBJECT)
    assert guarded.redshift is not None and guarded.redshift.redshift == 2.006
    assert apply_text_guards(guarded, GCN_44565_BODY, GCN_44565_SUBJECT) == guarded


# ---- contract ----


def test_the_guard_is_pure_and_idempotent() -> None:
    extraction = _llm(
        46400,
        photometry=[{"filter": "r", "mag": 24.18}, {"filter": "r", "limiting_mag": 25.0}],
        redshift={"redshift": 0.04},
    )
    before = extraction.model_dump()
    once = apply_text_guards(extraction, GCN_46400 + GCN_46404_HOST)
    twice = apply_text_guards(once, GCN_46400 + GCN_46404_HOST)
    assert extraction.model_dump() == before
    assert twice.model_dump() == once.model_dump()
    assert len(once.photometry) == 1


def test_every_drop_is_logged_with_its_reason() -> None:
    extraction = _llm(46412, photometry=[ATCA_95GHZ])
    with capture_logs() as logs:
        apply_text_guards(extraction, GCN_46412)
    drops = [entry for entry in logs if entry["event"] == "text_guard_dropped_row"]
    assert len(drops) == 1
    assert drops[0]["circular_id"] == 46412
    assert "flux density" in drops[0]["reason"]


# ---- the hybrid extractor applies them last ----


class _Fixed:
    def __init__(self, result: CircularExtraction, name: str) -> None:
        self._result, self._name = result, name

    @property
    def extractor_id(self) -> str:
        return self._name

    def extract(self, circular: Circular) -> CircularExtraction:
        return self._result


def test_the_hybrid_extractor_strips_what_the_text_cannot_support() -> None:
    regex = _llm(46412, localization={"ra": 98.59, "dec": -29.37, "ra_dec_error": 0.26})
    llm = _llm(
        46412,
        photometry=[ATCA_95GHZ],
        provenance={"photometry[0]": _span("(4.8 +/- 1.2) E-6**ph/cm2/s")},
    )
    merged = HybridExtractor(_Fixed(regex, "regex-v1"), _Fixed(llm, "fake-llm")).extract(
        Circular(circular_id=46412, subject="GRB 261205A: Fermi-LAT detection", body=GCN_46412)
    )
    assert merged.photometry == []
    assert not any(key.startswith("photometry") for key in merged.provenance)
    assert merged.localization is not None and merged.localization.ra_dec_error == 0.26


def test_the_hybrid_extractor_keeps_the_limit_and_drops_the_unrelated_magnitude() -> None:
    regex = _llm(46400)
    llm = _llm(
        46400,
        photometry=[
            {"filter": "r", "mag": 24.18, "mag_error": 0.1},
            {"filter": "r", "limiting_mag": 25.0},
        ],
    )
    merged = HybridExtractor(_Fixed(regex, "regex-v1"), _Fixed(llm, "fake-llm")).extract(
        Circular(circular_id=46400, subject="NuSTAR Transient 261130", body=GCN_46400)
    )
    assert [(r.mag, r.limiting_mag) for r in merged.photometry] == [(None, 25.0)]
