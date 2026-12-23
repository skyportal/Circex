"""The uncertainty a circular states for a position, read into degrees.

Without it an error circle reads as a point, and on Fritz the Fermi GBM and LAT
positions of GRB 261201A and GRB 261205A became sources. The excerpts below are
from the GCN circulars named beside each.
"""

from __future__ import annotations

import math

import pytest

from circex.bot.skyportal_map import MAX_SOURCE_POSITION_ERROR_DEG, to_actions
from circex.extract.protocol import Circular
from circex.extract.regex.coords import parse_coords_with_span, parse_position_error
from circex.extract.regex.extractor import RegexExtractor

ARCSEC = 1.0 / 3600.0
ARCMIN = 1.0 / 60.0

GBM_46395 = (
    "The on-ground calculated location, using the Fermi GBM trigger data, is RA = 352.3, "
    "Dec = -45.4 (J2000 degrees, equivalent to J2000 23h 29m, -45d 23'), with a statistical "
    "uncertainty of 15.4 degrees.\n\nThe angle from the Fermi LAT boresight is 72.0 degrees.\n"
)
LAT_46412 = (
    "The best LAT on-ground location is found to be\n\nRA, Dec = 98.59, -29.37 (degrees, J2000)"
    "\n\nwith an error radius of 0.26 deg (90% containment, statistical error only). This was "
    "48 deg from the LAT boresight at the time of the GBM trigger:\n"
)
SVOM_VT_46458 = (
    "R.A. (J2000) = 20h14m56.98s\n  \nDec. (J2000) = +81d46m43.8s    \n \n"
    'with an uncertainty of 0.5". \n\nDetails are presented below.'
)
EP_46546 = (
    "The WXT position of the source is R.A. = 33.939 deg, DEC = 17.759 deg (J2000) with an "
    "uncertainty of 3 arcmin in radius (90% C.L. statistical and systematic).\n\nNo autonomous "
    "follow-up observation with the Follow-up X-ray Telescope (FXT) was performed after the "
    "WXT onboard trigger. A Target-of-Opportunity observation with the FXT was scheduled and "
    "carried out. Within the WXT error circle, an uncatalogued X-ray source was detected at "
    "R.A. = 33.9493 deg, DEC = 17.7637 deg (J2000) with an uncertainty of 20 arcsec in radius "
    "(90% C.L. statistical and systematic).\n"
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param(GBM_46395, 15.4, id="46395-fermi-gbm"),
        pytest.param(LAT_46412, 0.26, id="46412-fermi-lat"),
        pytest.param(
            "RA = 320.45 (+1.59, -1.35) deg, Decl. = 24.58 (+1.68, -1.56) deg 90% PSF "
            "containment (J2000).\n\nNo cataloged >100 MeV gamma-ray source is located within "
            "the 90% IC261123A localization error",
            1.68,  # the largest of the four, as a circle that holds them all
            id="46402-icecube-asymmetric",
        ),
        pytest.param(EP_46546, 3 * ARCMIN, id="46546-ep-wxt"),
        pytest.param(EP_46546[EP_46546.index("Within the WXT") :], 20 * ARCSEC, id="46546-ep-fxt"),
        pytest.param(SVOM_VT_46458, 0.5 * ARCSEC, id="46458-svom-vt-quote-mark"),
        pytest.param(
            "In addition, the position of this burst, as determined by Fermi-LAT, is RA = 98.59 "
            "deg, Dec = -29.37 deg (J2000 degrees), with a statistical uncertainty of 0.26 "
            "degrees. (R. Gupta (NASA GSFC) et.al., GCN#46412).",
            0.26,
            id="46413-gecam",
        ),
        pytest.param(
            "Ra: 266.29 deg \nDec: 40.6 deg\nErr: 5.64 deg (1-sigma, statistical only)\nThe "
            "systematic error of location is estimated to be several degrees.\n",
            5.64,
            id="46418-gecam-err",
        ),
        pytest.param(
            "Source 1: EPF_J002511.2-542737\nR.A., Decl. (J2000) = 6.2972, -54.4603 deg \n"
            "Localization error radius = 10 arcsec 0.5-10 keV \nFlux = 3.13e-13 erg/cm^ 2/s \n",
            10 * ARCSEC,
            id="46166-ep-fxt-error-radius",
        ),
        pytest.param(
            "R.A. (J2000) = 01h49m11s \nDec (J2000) = 09d44m38s\nwith a 90% C.L. radius of "
            "89” (including 25 arcseconds systematic error added in quadrature).",
            89 * ARCSEC,
            id="46384-svom-mxt-curly-quote",
        ),
        pytest.param(
            "(RA, Dec = 35.5409, -0.6357 deg, J2000; 10 arcsec uncertainty at 90% confidence; "
            "reported by Yang et al., GCN 46387) in our stacked image",
            10 * ARCSEC,
            id="46389-value-before-keyword",
        ),
        pytest.param(
            "We do not detect any new source within the EP/WXT position (RA, Dec (J2000) = "
            "96.414, +64.556 deg, r = 3.1'), either in single images or in the combined frames",
            3.1 * ARCMIN,
            id="46523-radius-variable",
        ),
        pytest.param(
            "RA (J2000): 06:34:25.705 +/- 0.003 seconds\nDec (J2000): -29:32:43.16 +/- 0.10 "
            "arcseconds\n\nThis is consistent with the counterpart",
            0.10 * ARCSEC,  # the RA error is in seconds of time, which is not an angle unit
            id="46447-vla-plus-minus",
        ),
        pytest.param(
            "Fermi LAT GRB 261205A (R. Gupta et al. GCN 46412, trigger 2026-12-05 18:57:23.20 "
            "UT, RA, Dec = 98.59, -29.37 +-0.26 (J2000))\nat 2026-12-06 03:26:52 UT",
            0.26,  # unitless, straight after decimal degrees
            id="46427-master-bare-plus-minus",
        ),
        pytest.param(
            "RA, Dec = 00:15:53.72, -38:49:41.6 (J2000) = 3.973846, -38.828221 (deg)\n\nwith an "
            'uncertainty of 0.2", which is 0.16" from the SVOM/VT position',
            0.2 * ARCSEC,
            id="46371-soar",
        ),
        pytest.param(
            "The WXT position of the source is R.A. = 97.818 deg, DEC = 25.109 deg (J2000) "
            "(l=188.280 deg, b=7.047 deg) with an uncertainty of 2.46 arcmin in radius",
            2.46 * ARCMIN,
            id="46556-galactic-coordinates-between",
        ),
        pytest.param(
            "R.A.= 346.32 degrees, Dec.=5.14 degrees, ERR= 2.42 arcmins), is located at about "
            "17.2 degrees from the SVOM optical axis.",
            2.42 * ARCMIN,
            id="46287-svom-grm-err",
        ),
        pytest.param(
            "RA = 01:27:10.006, Dec = +12:53:26.67 (J2000), with an uncertainty of 0.1 "
            "arcseconds and a flux density of 42.2 ± 4.5 µJy.",
            0.1 * ARCSEC,
            id="46255-vla-arcseconds",
        ),
    ],
)
def test_reads_the_stated_uncertainty(text: str, expected: float) -> None:
    hit = parse_coords_with_span(text)
    assert hit is not None
    error = parse_position_error(text, hit[1])
    assert error is not None
    assert math.isclose(error, expected, rel_tol=1e-9)


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(
            "RA: 02:57:19.83\nDec: -13:21:17.3\n\nWe measure a difference magnitude of r = "
            "22.74 +/- 0.21 (AB) at a midtime of 2026-10-16 03:06:55 UT",
            id="45955-no-error-stated",
        ),
        pytest.param(
            # The 20 arcsec belongs to the EP-FXT position cited after this one.
            "RA = 02:15:48.5 (33.9522 deg) \nDec = +17:45:48.5 (+17.7635 deg) \n\nThe source is "
            "located approximately 10 arcsec from the reported EP-FXT position (RA = 33.9493 "
            "deg, Dec = +17.7637 deg; K. R. Ni et al., GCN 46546), within the quoted 20 arcsec "
            "error radius (90% confidence)",
            id="46548-error-of-the-next-position",
        ),
        pytest.param(
            # The 9.81 arcmin is the SVOM/ECLAIRs region the candidate lies in.
            "RA (J2000): 6.336822 deg \\\nDec (J2000): -54.412962 deg\n\nThe candidate lies "
            "approximately 3.17 arcmin from the SVOM/ECLAIRs localization center, within the "
            "reported 9.81 arcmin 90% confidence region.",
            id="46164-region-the-candidate-lies-in",
        ),
        pytest.param(
            "GOTO26ncg/AT2026alij (RA,Dec = 2.762596, -51.05367) is located within the 49% "
            "credible region and was detected at L=19.58±0.08 AB mag",
            id="46404-magnitude-plus-minus",
        ),
        pytest.param(
            "RA = 191.532, Dec = -23.7534 (J2000). We measure r = 21.30 with a systematic "
            "uncertainty of 0.05 mag.",
            id="uncertainty-in-magnitudes",
        ),
        pytest.param(
            "RA = 191.532, Dec = -23.7534 (J2000). The trigger time carries an error of 2 s.",
            id="error-in-seconds",
        ),
        pytest.param(
            "RA = 191.532, Dec = -23.7534 (J2000). No source is found within a radius of "
            "5 arcmin of this position.",
            id="search-radius",
        ),
        pytest.param(
            "RA = 191.532, Dec = -23.7534 (J2000)\n\nA paragraph about something else.\n\n"
            "with an uncertainty of 3 arcmin",
            id="two-paragraphs-away",
        ),
        pytest.param(
            # "-29.37 +0.26 deg" is a minus and a plus before a unit, but the
            # minus belongs to the declination, not to an error.
            "RA = 98.59 deg, Dec = -29.37 +0.26 deg (J2000)",
            id="signed-declination-is-not-an-error",
        ),
    ],
)
def test_states_no_uncertainty(text: str) -> None:
    hit = parse_coords_with_span(text)
    assert hit is not None
    assert parse_position_error(text, hit[1]) is None


def test_a_restatement_of_the_same_position_does_not_end_the_search() -> None:
    # The decimal form is followed by the same position in sexagesimal, and only
    # then by the error: the second pair is the first in other units.
    text = (
        "RA = 123.4567, Dec = -12.3456 (RA = 08:13:49.61, Dec = -12:20:44.2) with an "
        "uncertainty of 3.5 arcseconds (radius, 90% containment)."
    )
    hit = parse_coords_with_span(text)
    assert hit is not None
    assert hit[1].snippet.startswith("RA = 123.4567")
    error = parse_position_error(text, hit[1])
    assert error is not None and math.isclose(error, 3.5 * ARCSEC)


def test_the_extractor_records_the_error_on_the_localization() -> None:
    extraction = RegexExtractor().extract(
        Circular(circular_id=46395, subject="GRB 261201A: Fermi GBM", body=GBM_46395)
    )
    assert extraction.localization is not None
    assert extraction.localization.ra == pytest.approx(352.3)
    assert extraction.localization.ra_dec_error == pytest.approx(15.4)


@pytest.mark.parametrize(
    ("circular_id", "subject", "body"),
    [
        (46395, "GRB 261201A: Fermi GBM Final Real-time Localization", GBM_46395),
        (46412, "GRB 261205A: Fermi-LAT detection", LAT_46412),
    ],
)
def test_an_error_circle_becomes_no_source(circular_id: int, subject: str, body: str) -> None:
    extraction = RegexExtractor().extract(
        Circular(circular_id=circular_id, subject=subject, body=body)
    )
    actions = to_actions(extraction)
    assert actions.source is None
    assert any("error region" in comment for comment in actions.comments)


def test_an_arcsecond_position_still_becomes_a_source() -> None:
    extraction = RegexExtractor().extract(
        Circular(
            circular_id=46458,
            subject="GRB 261216B: SVOM/VT optical detection from VHF data",
            body=SVOM_VT_46458,
        )
    )
    error = extraction.localization.ra_dec_error if extraction.localization else None
    assert isinstance(error, float) and error < MAX_SOURCE_POSITION_ERROR_DEG
    actions = to_actions(extraction)
    assert actions.source is not None
    assert actions.source.id == "GRB261216B"
    assert actions.source.ra == pytest.approx(303.7374, abs=1e-3)


# ---- another localization's error is not the position's ----
#
# An optical position is often followed by the X-ray or gamma-ray region it lies
# in. That region's radius read as the optical position's error makes the
# counterpart an error region, and no source is created for it.

OPTICAL = (
    "We detect a new source at RA = 12:34:56.78, Dec = +12:34:56.7 (J2000) with r = 20.10 "
    "+/- 0.10 (AB)."
)


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(
            OPTICAL + " It is consistent with the EP-WXT position RA = 188.745, Dec = 12.590 "
            "with an uncertainty of 3 arcmin (Li et al., GCN 12345).",
            id="x-ray-centre-30-arcsec-away",
        ),
        pytest.param(
            "The optical afterglow is at RA = 12:34:56.78, Dec = +12:34:56.7 (J2000), 40 arcsec "
            "from the SVOM/MXT position RA = 188.745, Dec = 12.585 (90% radius 1.8 arcmin).",
            id="mxt-centre-40-arcsec-away",
        ),
        pytest.param(
            "We detect a new source at RA = 12:34:56.78, Dec = +12:34:56.7 (J2000), inside the "
            "EP-WXT error circle (radius 3 arcmin), with r = 20.10 +/- 0.10 (AB).",
            id="inside-the-error-circle-bracket",
        ),
        pytest.param(
            "We detect a new source at RA = 12:34:56.78, Dec = +12:34:56.7 (J2000) within the "
            "Swift/BAT error circle (radius 3 arcmin).",
            id="within-the-error-circle-bracket",
        ),
        pytest.param(
            "We find an uncatalogued optical source at RA, Dec = 188.73659, +12.58242 (J2000) in "
            "the WXT error circle (3 arcmin radius).",
            id="the-error-circle-bracket-value-first",
        ),
        pytest.param(
            "The optical afterglow is at RA = 12:34:56.78, Dec = +12:34:56.7 (J2000), consistent "
            "with the SVOM/MXT position (90% C.L. radius of 89 arcsec; Gotz et al., GCN 46384).",
            id="consistent-with-bracket-abbreviation",
        ),
        pytest.param(
            "Optical counterpart: RA = 12:34:56.78, Dec = +12:34:56.7 (J2000); the Swift/XRT "
            "enhanced position has an uncertainty of 3.5 arcsec.",
            id="another-instrument-subject",
        ),
        pytest.param(
            "We detect a source at RA = 12:34:56.78, Dec = +12:34:56.7 (J2000). The Fermi GBM "
            "localization has a statistical uncertainty of 5.4 degrees.",
            id="next-sentence-gbm",
        ),
        pytest.param(
            "We detect a source at RA = 12:34:56.78, Dec = +12:34:56.7 (J2000) with r = 20.1. "
            "The EP-WXT position has an uncertainty of 2.5 arcmin (90% C.L.).",
            id="next-sentence-wxt",
        ),
    ],
)
def test_another_localizations_error_is_not_read(text: str) -> None:
    hit = parse_coords_with_span(text)
    assert hit is not None
    assert hit[0] == pytest.approx((188.73658, 12.58242), abs=1e-4)
    assert parse_position_error(text, hit[1]) is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param(
            # The decimal form truncates 312.9986 to 312.998: a restatement for
            # all that, so the radius after the sexagesimal form is its own.
            "we found an uncatalogued X-ray source located at R.A., Dec. 312.998, 77.035 "
            "degrees:\nR.A. (J2000) = 20h51m59.670s \nDec. (J2000) = +77d02m06.080s\nwith a "
            "90% C.L. radius of 101 arcseconds.\n\nThis location is 4.5 arcminutes from the "
            "ECLAIRs onboard position.",
            101 * ARCSEC,
            id="46496-truncated-restatement",
        ),
        pytest.param(
            "On-ground analysis of the FXT data found an uncatalogued source at R.A. = 58.6230,  "
            "DEC = -44.2932 (J2000) with an uncertainty of about 10 arcsec (radius, 90% C.L. "
            "statistical and systematic) within the WXT error circle.",
            10 * ARCSEC,
            id="46316-own-error-then-the-region-it-lies-in",
        ),
        pytest.param(
            "We detect a source at RA = 12:34:56.78, Dec = +12:34:56.7 (J2000). The positional "
            "uncertainty is 0.3 arcsec. The Fermi GBM localization has an error of 5 degrees.",
            0.3 * ARCSEC,
            id="next-sentence-continues-the-position",
        ),
        pytest.param(
            "We detect a source at RA = 12:34:56.78, Dec = +12:34:56.7 (J2000). This position "
            "has an uncertainty of 0.5 arcsec.",
            0.5 * ARCSEC,
            id="this-position",
        ),
    ],
)
def test_the_positions_own_error_is_still_read(text: str, expected: float) -> None:
    hit = parse_coords_with_span(text)
    assert hit is not None
    error = parse_position_error(text, hit[1])
    assert error is not None
    assert math.isclose(error, expected, rel_tol=1e-9)


def test_an_optical_counterpart_inside_an_x_ray_circle_becomes_a_source() -> None:
    body = (
        "We observed the field of EP261230a with the 2-m telescope starting at "
        "2026-12-30T20:00:00 UTC. We detect a new source at RA = 12:34:56.78, Dec = "
        "+12:34:56.7 (J2000), inside the EP-WXT error circle (radius 3 arcmin), with r = 20.10 "
        "+/- 0.10 (AB).\n"
    )
    extraction = RegexExtractor().extract(
        Circular(circular_id=1, subject="EP261230a: 2-m optical counterpart", body=body)
    )
    actions = to_actions(extraction)
    assert actions.source is not None
    assert actions.source.ra == pytest.approx(188.7366, abs=1e-3)
