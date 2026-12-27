"""The uncertainty a circular states for a position, read into degrees.

Without it an error circle reads as a point, and on Fritz the Fermi GBM and LAT
positions of GRB 261201A and GRB 261205A became sources. The excerpts below are
from the GCN circulars named beside each.
"""

from __future__ import annotations

import math

import pytest

from circex.bot import aggregate_event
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
        pytest.param(
            "An uncatalogued candidate is detected inside the Swift/BAT error circle at "
            "ra=248.18018, dec=61.63347 (J2000), corresponding to:\n\nRA (J2000) = 16:32:43.2\n"
            "Dec (J2000) = +61:38:00.5\nwith an uncertainty of 1.0 arcsec.\n\nThis source is not "
            "present in the archival Legacy Survey.",
            1.0 * ARCSEC,  # after the restatement a blank line down
            id="39884-svom-vt-restated-a-paragraph-down",
        ),
        pytest.param(
            "The localization of the best Alert is RA, Dec = 169.589, 3.346 (J2000). The "
            "uncertainty on this position is 4.8 arcminutes at 90% C.L. which includes 2 "
            "arcminutes of systematic uncertainty in quadrature.",
            4.8 * ARCMIN,
            id="39041-uncertainty-on-this-position",
        ),
        pytest.param(
            'We also report the following, improved coordinates (0.3" accuracy):\n\n\n'
            "RA(J2000) = 13:21:05.32\nDec(J2000) = +29:55:43.6\n\n\nA total of 4 spectra by 900 "
            "s were secured",
            0.3 * ARCSEC,  # stated in a bracket before the pair
            id="43008-gtc-accuracy-before",
        ),
        pytest.param(
            "After stacking the data from both modules, we detected an X-ray source with a "
            'significance of S/N ≈ 5.5 at the position (with an uncertainty of 10"):\n\nRA = '
            "11:22:52.1\nDec = -06:13:21.7\n\nNo X-ray source is reported at this position",
            10 * ARCSEC,
            id="44749-ep-fxt-uncertainty-before",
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
        # The next sentence starts on an error noun but says whose it is.
        pytest.param(
            OPTICAL + " The error circle of the WXT source has a radius of 3 arcmin.",
            id="next-sentence-the-error-circle-of-the-wxt-source",
        ),
        pytest.param(
            OPTICAL + " The localization of the GBM burst has an uncertainty of 5.4 deg.",
            id="next-sentence-the-localization-of-the-gbm-burst",
        ),
        pytest.param(
            OPTICAL + " The position of the X-ray source has an uncertainty of 3 arcmin.",
            id="next-sentence-the-position-of-the-x-ray-source",
        ),
        # An instrument, or "of" another thing, qualifies the error noun.
        pytest.param(
            "We detect a new source at RA = 12:34:56.78, Dec = +12:34:56.7 (J2000), r = 20.10 "
            "+/- 0.10 (AB), and the EP-WXT error radius is 3 arcmin.",
            id="the-ep-wxt-error-radius",
        ),
        pytest.param(
            "We detect a new source at RA = 12:34:56.78, Dec = +12:34:56.7 (J2000), while GBM "
            "has an uncertainty of 5 deg.",
            id="gbm-has-an-uncertainty",
        ),
        pytest.param(
            "We detect a new source at RA = 12:34:56.78, Dec = +12:34:56.7 (J2000) while the XRT "
            "error is 3 arcmin.",
            id="the-xrt-error",
        ),
        pytest.param(
            "We detect a new source at RA = 12:34:56.78, Dec = +12:34:56.7 (J2000), while the "
            "localization of the GBM burst has an uncertainty of 5.4 deg.",
            id="the-localization-of-the-gbm-burst",
        ),
        pytest.param(
            "We detect a new source at RA = 12:34:56.78, Dec = +12:34:56.7 (J2000) compared to "
            "the 3 arcmin uncertainty of the WXT.",
            id="value-first-uncertainty-of-the-wxt",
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
        pytest.param(
            # The sentence introduces the pair as the WXT position, so the WXT
            # error radius it goes on to give is this pair's.
            "The EP/WXT position is R.A. = 49.298 deg, DEC = 16.456 deg (J2000), and the WXT "
            "error radius is 3 arcmin.",
            3 * ARCMIN,
            id="the-instruments-own-position-and-error",
        ),
        pytest.param(
            "The Swift/XRT position is RA, Dec = 120.5123, -40.3211 (J2000) with the XRT 90% "
            "error radius of 3.5 arcsec.",
            3.5 * ARCSEC,
            id="the-xrt-90-percent-error-radius",
        ),
        pytest.param(
            "RA, Dec = 98.59, -29.37 (J2000) with the statistical error radius of 0.26 deg.",
            0.26,
            id="the-statistical-error-radius",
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


# ---- an Einstein Probe detection: the WXT circle, then the FXT position ----

GCN_46331 = (
    "We report on the detection of an X-ray transient by the Wide-field X-ray Telescope (WXT) "
    "on board the Einstein Probe (EP) mission, designated EP261122a. The transient triggered "
    "EP-WXT (ID: 01799322834) at 2026-11-22T06:12:37 (UTC). The WXT position of the source is "
    "R.A. = 49.298 deg, DEC = 16.456 deg (J2000) with an uncertainty of 3 arcmin in radius (90% "
    "C.L. statistical and systematic).\n\n"
    "A follow-up observation with the Follow-up X-ray Telescope (FXT) was performed "
    "automatically. Within the WXT error circle, an uncatalogued X-ray source was detected at "
    "R.A. = 49.3112 deg, DEC = 16.4443 deg (J2000) with an uncertainty of 20 arcsec in radius "
    "(90% C.L. statistical and systematic).\n\n"
    "Further information will be updated when the telemetry data is received.\n"
)
GCN_46350 = (
    "We observed the field of EP261122a (Zheng et al., GCN 46331) in the near-infrared J and Hs "
    "bands with the MDM InfraRed Astronomy inGaas Experiment (MIRAGE) instrument on the MDM 1.3 "
    "m telescope.\n\n"
    "Observations began at 2026-11-22T10:03:48 (+3.86 hours after the EP trigger) in the J band "
    "and 2026-11-22T10:27:16 (+4.24 hours) in the Hs band, lasting 1080 s in J and 1620 s in Hs. "
    "We do not detect any new source within the FXT localization error circle, setting the "
    "following 5-sigma upper limits in AB magnitudes: J > 19.93, Hs > 19.45.\n"
)


@pytest.mark.parametrize(
    ("circular_id", "body", "expected"),
    [
        pytest.param(46331, GCN_46331, (49.3112, 16.4443, 20 * ARCSEC), id="46331-fxt-20-arcsec"),
        pytest.param(46546, EP_46546, (33.9493, 17.7637, 20 * ARCSEC), id="46546-fxt-after-too"),
        pytest.param(
            46456,
            "The localization of the best alert is R.A., Dec. 303.4136, 81.7994 degrees:\n"
            "R.A. (J2000) = 20h13m39.26s\nDec. (J2000) = 81d47m57.97s\n with a 90% confidence "
            "level (C.L.) radius of 8.66 arcmin (including systematic error of 2 arcmin added in "
            "quadrature).\n\nSVOM slewed to the burst.\n\nSVOM/MXT began observing the field. "
            "Using onboard processed data we found an uncatalogued X-ray source located at R.A., "
            "Dec. 303.7716, +81.7706 degrees:\nR.A. (J2000) = 20h15m05.18027097s\nDec. (J2000) = "
            "+81d46m14.21625592s\nwith a 90% C.L. radius of 55 arcseconds.\n",
            (303.7716, 81.7706, 55 * ARCSEC),
            id="46456-svom-eclairs-then-mxt",
        ),
    ],
)
def test_a_later_position_fine_enough_for_a_source_replaces_an_error_circle(
    circular_id: int, body: str, expected: tuple[float, float, float]
) -> None:
    extraction = RegexExtractor().extract(
        Circular(circular_id=circular_id, subject="Einstein Probe detection", body=body)
    )
    loc = extraction.localization
    assert loc is not None
    assert isinstance(loc.ra_dec_error, float)
    assert (loc.ra, loc.dec, loc.ra_dec_error) == pytest.approx(expected)
    assert extraction.provenance["localization"].snippet.strip().startswith("R.A.")
    assert body[extraction.provenance["localization"].start :].startswith(
        extraction.provenance["localization"].snippet
    )


def test_a_later_position_without_a_stated_error_replaces_the_circle() -> None:
    # GCN 46540: an optical follow-up quotes the WXT circle first and then gives
    # the source it found inside it, with no error, as optical positions are
    # given. That source is the transient; the circle is only where it lies.
    body = (
        "The EP/WXT position is R.A. = 08:01:02.64, Dec. = +44:54:10.8 (J2000), with an error "
        "radius of about 3 arcmin (Gress et al., GCN 46534). We obtained three consecutive "
        "300-s exposures in the clear band.\n\nWithin the EP/WXT error circle we detect a bright "
        "source at R.A. = 08:01:00.29, Dec. = +44:53:24.12 (J2000), 12 arcsec from the ROSAT "
        "position of 1RXS J080100.9+445314 and 53 arcsec from the EP/WXT position.\n"
    )
    extraction = RegexExtractor().extract(Circular(circular_id=46540, subject="EP", body=body))
    loc = extraction.localization
    assert loc is not None
    assert loc.ra_dec_error is None
    assert (loc.ra, loc.dec) == pytest.approx((120.25121, 44.89003), abs=1e-4)


def test_a_later_position_with_a_fine_error_beats_one_without() -> None:
    body = (
        "The EP/WXT position is R.A. = 08:01:02.64, Dec. = +44:54:10.8 (J2000), with an error "
        "radius of about 3 arcmin. A nearby catalogued X-ray source lies at R.A. = 08:01:10.00, "
        "Dec. = +44:55:00.0 (J2000). The FXT detected the transient at R.A. = 08:01:00.29, "
        "Dec. = +44:53:24.12 (J2000) with an uncertainty of 10 arcsec.\n"
    )
    extraction = RegexExtractor().extract(Circular(circular_id=1, subject="EP", body=body))
    loc = extraction.localization
    assert loc is not None
    assert loc.ra_dec_error == pytest.approx(10 * ARCSEC)
    assert (loc.ra, loc.dec) == pytest.approx((120.25121, 44.89003), abs=1e-4)


def test_a_later_position_as_coarse_as_the_first_does_not_replace_it() -> None:
    body = (
        "The GBM position is RA = 120.5, Dec = -40.3 (J2000) with an uncertainty of 5 deg. "
        "The IPN annulus is centred at RA = 121.0, Dec = -41.0 (J2000) with a width of 2 deg, "
        "and the refined position is RA = 120.7, Dec = -40.5 (J2000) with an uncertainty of "
        "1.5 deg.\n"
    )
    extraction = RegexExtractor().extract(Circular(circular_id=1, subject="GRB", body=body))
    loc = extraction.localization
    assert loc is not None
    assert loc.ra == pytest.approx(120.5)
    assert loc.ra_dec_error == pytest.approx(5.0)


def test_46402_a_later_gamma_ray_centre_with_an_unread_error_does_not_replace_the_circle() -> None:
    # The Fermi candidate's "(0.13 deg 99% containment, ...)" is not an error
    # phrase this module reads, but a position written to 0.01 deg is no
    # source's whatever its error.
    body = (
        "The IceCube event was detected on 2026-11-23 at 06:54:16.99 UTC (T0) with position RA "
        "= 320.45 (+1.59, -1.35) deg, Decl. = 24.58 (+1.68, -1.56) deg 90% PSF containment "
        "(J2000).\n\nWithin the error circle for the direction of the neutrino, 0.85 deg offset "
        "from the best-fit IC261123A position, a new 6.0 sigma excess of gamma rays, Fermi "
        "J2125.5+2439, was detected. Assuming a power-law spectrum, the candidate gamma-ray "
        "source has a best-fit localization of RA = 321.38 deg, Decl. = 24.66 deg (0.13 deg 99% "
        "containment, 0.09 deg 68% containment).\n"
    )
    extraction = RegexExtractor().extract(Circular(circular_id=46402, subject="IC", body=body))
    loc = extraction.localization
    assert loc is not None
    assert (loc.ra, loc.dec, loc.ra_dec_error) == pytest.approx((320.45, 24.58, 1.68))


def test_a_wxt_first_optical_follow_up_places_its_source() -> None:
    body = (
        "We observed the field of EP261230a with the 2-m telescope starting at "
        "2026-12-30T20:00:00 UTC. The EP/WXT position is RA = 188.745, Dec = 12.590 (J2000) "
        "with an error radius of 3 arcmin (Li et al., GCN 12345). Within the WXT error circle "
        "we detect a new source at RA = 12:34:56.78, Dec = +12:34:56.7 (J2000) with r = 20.10 "
        "+/- 0.10 (AB).\n"
    )
    extraction = RegexExtractor().extract(
        Circular(circular_id=1, subject="EP261230a: 2-m optical counterpart", body=body)
    )
    actions = to_actions(extraction)
    assert actions.source is not None
    assert (actions.source.ra, actions.source.dec) == pytest.approx((188.7366, 12.5824), abs=1e-3)
    assert [row.mag for row in extraction.photometry] == [pytest.approx(20.1)]


def test_a_precise_first_position_is_kept() -> None:
    body = EP_46546[EP_46546.index("Within the WXT") :] + (
        "\nThe WXT position of the source is R.A. = 33.939 deg, DEC = 17.759 deg (J2000) with an "
        "uncertainty of 3 arcmin in radius.\n"
    )
    extraction = RegexExtractor().extract(Circular(circular_id=1, subject="EP", body=body))
    assert extraction.localization is not None
    assert extraction.localization.ra == pytest.approx(33.9493)


def test_46350_follow_up_of_an_ep_detection_posts_its_limit_at_the_fxt_position() -> None:
    # 46350 states no position; the one it gathers, 46331, gives the WXT circle
    # first and the FXT position second. On the circle alone the J limit was
    # never posted.
    def rec(cid: int, subject: str, body: str) -> dict[str, object]:
        return {
            "circularId": cid,
            "eventId": "EP261122a",
            "subject": subject,
            "body": body,
            "createdOn": 1795482514746,
        }

    actions = aggregate_event(
        [
            rec(46350, "EP261122a: Near-infrared upper limits with MDM/MIRAGE", GCN_46350),
            rec(46331, "EP261122a: Einstein Probe detection of an X-ray transient", GCN_46331),
        ],
        RegexExtractor(),
        default_instrument_id=1,
    )
    assert actions.source is not None
    assert actions.source.id == "EP261122a"
    assert (actions.source.ra, actions.source.dec) == pytest.approx((49.3112, 16.4443))
    assert any(p.limiting_mag == pytest.approx(19.93) for p in actions.photometry)


def test_a_bare_plus_minus_that_names_another_unit_is_not_the_position_error() -> None:
    """MASTER's unitless "+-0.26" after decimal degrees is the box radius; a value
    followed by "mag" is the magnitude's error and must not make the counterpart
    an error region."""
    from circex.extract.regex.coords import parse_coords_with_span, parse_position_error

    for text, expected in (
        ("RA, Dec = 98.59, -29.37 +-0.26 (J2000)", 0.26),
        ("RA, Dec = 188.73659, +12.58242 +/- 0.05 mag", None),
        ("RA, Dec = 188.73659, +12.58242 +- 0.05 magnitudes", None),
        ("RA, Dec = 188.73659, +12.58242 +- 0.05 AB", None),
        ("RA, Dec = 188.73659, +12.58242 +- 5 uJy", None),
        ("RA, Dec = 188.73659, +12.58242 +- 5%", None),
    ):
        hit = parse_coords_with_span(text)
        assert hit is not None
        assert parse_position_error(text, hit[1]) == expected, text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param(
            # MASTER hard-wraps its lines; the next line is not a unit.
            "pointed to the Fermi GBM 261205A (trigger 2026-12-05 18:57:23 UT, RA, Dec = 98.59, "
            "-29.37 +-5.4\nat 2026-12-06 03:26:52 UT, 25 seconds after the notice.",
            5.4,
            id="line-break-after-the-value",
        ),
        pytest.param(
            "pointed to the Fermi GBM 261205A, RA, Dec = 98.59, -29.37 +-5.4 J2000, at 2026-12-06",
            5.4,
            id="the-epoch-after-the-value",
        ),
        pytest.param(
            "Fermi LAT GRB 261205A (R. Gupta et al. GCN 46412, trigger 2026-12-05 18:57:23.20 "
            "UT, RA, Dec = 98.59, -29.37 +-0.26 (J2000))\nat 2026-12-06 03:26:52 UT",
            0.26,
            id="46427",
        ),
    ],
)
def test_a_bare_plus_minus_followed_by_a_word_that_is_no_unit(text: str, expected: float) -> None:
    hit = parse_coords_with_span(text)
    assert hit is not None
    assert parse_position_error(text, hit[1]) == pytest.approx(expected)


UVOT_40981 = (
    "The preliminary UVOT position is:\n"
    "    RA  (J2000) =  01:08:44.62 =  17.19427 (deg.)\n"
    "    Dec (J2000) = -17:19:26.3  = -17.32398 (deg.)\n"
    "with an estimated uncertainty of 0.42 arc sec. (radius, 90% confidence).\n"
)
UVOT_39085 = (
    "The preliminary UVOT position is:\n"
    "    RA  (J2000) =  13:14:42.41 = 198.67670 (deg.)\n"
    "    Dec (J2000) = +05:01:50.3  =   5.03064 (deg.)\n"
    "with an estimated uncertainty of 0.43 arc sec. (radius, 90% confidence).\n"
)


def test_a_position_written_two_ways_that_disagree_is_good_to_their_disagreement() -> None:
    """GCN 40981's sexagesimal RA is 28 arcsec from its own decimal degrees, which
    agree with the XRT position; read at 0.42 arcsec it moved GRB 250704A off it."""
    hit = parse_coords_with_span(UVOT_40981)
    assert hit is not None
    error = parse_position_error(UVOT_40981, hit[1])
    assert error is not None
    assert error / ARCSEC == pytest.approx(28.7, abs=0.2)


def test_two_forms_that_agree_to_their_rounding_keep_the_stated_error() -> None:
    hit = parse_coords_with_span(UVOT_39085)
    assert hit is not None
    assert parse_position_error(UVOT_39085, hit[1]) == pytest.approx(0.43 * ARCSEC)
