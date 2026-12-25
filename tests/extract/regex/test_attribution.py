"""Values a circular writes but did not measure: quoted, archival, predicted.

GCN 46087 put NOT's and SVOM/VT's limits on Fritz as Xinglong's own rows, and
GCN 42751 the Legacy Survey magnitude of the host under its candidate.
"""

from __future__ import annotations

import pytest

from circex.extract.regex.attribution import foreign_kind_at, foreign_value_spans


def _kind(text: str, value: str) -> str | None:
    """What the first written `value` in `text` is, if it is not the circular's own."""
    return foreign_kind_at(text.index(value), foreign_value_spans(text))


# ---- quoted ----

GCN_46087 = (
    "The representative 5-sigma point-source limiting magnitude measured from blank-sky "
    "apertures on the observed stack is 20.13 mag in the clear band, calibrated using PS1-r "
    "as the reference band.\n\n"
    "Other optical follow-up observations also reported non-detections in the EP/FXT error "
    "region. NOT reported 5-sigma limits of r > 23.9 and z > 21.5 mag (Zhu et al., GCN "
    "45882), and SVOM/VT reported 3-sigma limits of VT_B > 23.4 and VT_R > 23.1 mag (Ma et "
    "al., GCN 45884)."
)


@pytest.mark.parametrize("value", ["23.9", "21.5", "23.4", "23.1"])
def test_46087_limits_other_teams_reported_are_quoted(value: str) -> None:
    assert _kind(GCN_46087, value) == "quoted"


def test_46087_the_circulars_own_limit_is_its_own() -> None:
    assert _kind(GCN_46087, "20.13") is None


@pytest.mark.parametrize(
    ("text", "value"),
    [
        # GCN 46023: a citation straight after the value.
        (
            "Observation by Mondy started on ~9.8 hr after the trigger also yield a 3-sigma "
            "upper limit of R = 22.2 mag (Pankov et al., GCN46018).",
            "22.2",
        ),
        # GCN 46548: when it was taken may stand between the value and the citation.
        (
            "We note that earlier optical observations at Xinglong Observatory reported no "
            "optical counterpart, down to a 5-sigma limiting magnitude of g = 17.785 mag (AB) "
            "at 0.951 hours after the EP-WXT trigger (Mu et al., GCN 46547).",
            "17.785",
        ),
        # GCN 46410: the value inside a bracket citing another circular.
        (
            "brighter than the previously reported LCO photometry (Sanchez-Sierras et al., "
            "GCN 46408 of  r = 21.00 +/- 0.04 mag) measurement at 3.76 days",
            "21.00",
        ),
        # GCN 39249: what another survey reported.
        (
            "In addition, the r-band magnitude reported by Pan-STARRS (GCN 39244) is "
            "r = 20.45 +/- 0.2 and the time interval between our observations is ~0.7 day.",
            "20.45",
        ),
        # GCN 39868: the circular's own earlier circular.
        (
            "This limit is consistent with, but strengthens, our earlier determination "
            "r > 23.2 (Schneider et al., GCN 39863).",
            "23.2",
        ),
        # GCN 9488: what other authors found.
        (
            "Balman et al. (GCN 9487) found a 3sigma upper limit of R=21.1+/-0.5 mag at 15.2 "
            "hr after the burst.",
            "21.1",
        ),
    ],
)
def test_a_value_attributed_to_another_circular_is_quoted(text: str, value: str) -> None:
    assert _kind(text, value) == "quoted"


@pytest.mark.parametrize(
    ("text", "value"),
    [
        # GCN 29255: "see also" points to others' results beside the circular's own.
        (
            "We did not find any optical counterpart in our stacked image down to an upper "
            "limit R~23.2 (see also Hu et al., GCN 29249 and Fu et al., GCN 29250).",
            "23.2",
        ),
        # GCN 34060: a citation of the calibration, not of the value.
        (
            "The afterglow is clearly detected in the stacked frame with the brightness of "
            "R = 21.51 +/- 0.09 (based on stars mentioned in Belkin et al., GCN 34047).",
            "21.51",
        ),
        # GCN 23749: the circular's own detection of a source near a cited host.
        (
            "We detect a source coincident with the enhanced XRT position (Osborne et al., "
            "GCN Circ. 23704) and possible host galaxy (de Ugarte Postigo et al., GCN Circ. "
            "23692) with w = 20.32 +/- 0.07.",
            "20.32",
        ),
    ],
)
def test_the_circulars_own_value_beside_a_citation_stays_its_own(text: str, value: str) -> None:
    assert _kind(text, value) is None


# ---- archival ----


@pytest.mark.parametrize(
    ("text", "value"),
    [
        # GCN 42751, after the circular's own r = 20.52.
        (
            "In the NOT image, we measure an AB magnitude of r = 20.52+/-0.04, calibrated "
            "against the Pan-STARRS catalog. At this location, a source can be marginally "
            "seen in the deeper Legacy Source images, with an AB magnitude of r = 24.18 +/- "
            "0.26.",
            "24.18",
        ),
        # GCN 39218: the archival value, not what it brightened to.
        (
            "It has brightened from an archival magnitude of r = 19.8+/-0.1 (Pan-STARRS) to "
            "r = 16.9+/-0.1.",
            "19.8",
        ),
        # GCN 43931: a galaxy's catalogue photometry.
        (
            "We notice that at the position of the optical counterpart, there is a faint "
            "galaxy with g =  24.91 +/- 0.28, r =  23.90 +/- 0.17 in the Legacy Survey "
            "catalog (Dey et al., 2019).",
            "23.90",
        ),
        # GCN 41490: a host magnitude.
        (
            "Given the Legacy Survey host magnitude of r = 21.79 +/- 0.02, this suggests a "
            "significant transient contribution at this epoch.",
            "21.79",
        ),
        # GCN 46371: a catalogued source and its magnitudes.
        (
            'A source is listed in Legacy Survey DR11 at 0.31" from the afterglow position '
            "(ls_id_dr11 = 48423010763281420), with g = 25.37 +/- 0.19, r = 25.52 +/- 0.32.",
            "25.52",
        ),
        # GCN 42142: a survey the transient is absent from, down to its depth.
        (
            "No corresponding object is visible in the Legacy Survey down to an AB magnitude "
            "of i > 24.2.",
            "24.2",
        ),
        # GCN 40779: a catalogue's value in a bracket after its name.
        (
            "noted a rebrightening of ~0.3 mag of the SIMBAD object [VV2006] J131446.6+544804 "
            "compared to SDSS (r = 18.66 +/- 0.02) and PanStarrs (r = 18.65 +/- 0.01) surveys",
            "18.66",
        ),
        (
            "noted a rebrightening of ~0.3 mag of the SIMBAD object [VV2006] J131446.6+544804 "
            "compared to SDSS (r = 18.66 +/- 0.02) and PanStarrs (r = 18.65 +/- 0.01) surveys",
            "18.65",
        ),
        # GCN 533: the depth of a survey, in a bracket after its name.
        (
            "From comparison with DSS-I, we found no obvious optical GRB\ncounterparts in this "
            "part of the errorbox down to the limit of DSS\n(R~19.5).",
            "19.5",
        ),
    ],
)
def test_an_archival_or_catalogued_value_is_archival(text: str, value: str) -> None:
    assert _kind(text, value) == "archival"


# GCN 41112, whose own result is a Kitab limit and an AS-32 detection in a table.
GCN_41112 = (
    "However, our searches revealed one known, but brightened optical source "
    "J222746.80+384743.9 from the SDSS-DR12 catalog found within the localization of "
    "EPF_J222746.7+384738 (90% error radius is 10 arcsec). The magnitudes of "
    "J222746.80+384743.9 in SDSS-DR12 are g = 21.54 +/- 0.06 and r = 20.58 +/- 0.04, and i = "
    "20.13 +/- 0.04, which can be transformed by Lupton 2005 transformation into R = 20.31 "
    "+/- 0.11. The preliminary photometry of SDSS J222746.80+384743.9 is provided below:"
)


@pytest.mark.parametrize("value", ["21.54", "20.58", "20.13", "20.31"])
def test_41112_an_objects_catalogue_magnitudes_and_their_conversion_are_archival(
    value: str,
) -> None:
    assert _kind(GCN_41112, value) == "archival"


def test_39218_what_the_source_brightened_to_is_its_own() -> None:
    text = (
        "It has brightened from an archival magnitude of r = 19.8+/-0.1 (Pan-STARRS) to "
        "r = 16.9+/-0.1."
    )
    assert _kind(text, "16.9") is None


@pytest.mark.parametrize(
    ("text", "value"),
    [
        # GCN 40634: absent from archival imaging, so the magnitude is the transient's.
        (
            "Within the Swift/XRT error box, we detect a possible optical counterpart, not "
            "present in archival imaging, with an AB magnitude of i ~ 21.1.",
            "21.1",
        ),
        # GCN 41554: the same, without the comma.
        (
            "The source is not visible in the Legacy Survey and has a magnitude of "
            "r = 18.70 +- 0.02.",
            "18.70",
        ),
        # GCN 41503: a survey as the subtraction template.
        (
            "By image subtraction with the Legacy Survey template, we obtained a provisional "
            "magnitude of r = 22.8 +/- 0.3 (AB).",
            "22.8",
        ),
        # GCN 35673: SDSS names a filter system here.
        (
            "We measure the following magnitudes in SDSS filters: r' = 21.10 +/- 0.15.",
            "21.10",
        ),
        # GCN 35087: a catalogue the photometry is relative to.
        (
            "Performing differential photometry relative to the Pan-STARRS catalog magnitudes "
            "results in an afterglow brightness of g~20.7 mag.",
            "20.7",
        ),
        # GCN 7550: the afterglow's own magnitude, calibrated against a catalogue.
        (
            "We have observated the field of GRB080330\n(Mao et al. GCN 7537)  in R band with "
            "TNT\nat Xinglong observatory, the magnitude of afterglow \nderieved from "
            "USNO-b1.0 is R=20.4+/-0.2",
            "20.4",
        ),
        # GCN 40779: what the catalogued object brightened to.
        (
            "compared to SDSS (r = 18.66 +/- 0.02) and PanStarrs (r = 18.65 +/- 0.01) surveys. "
            "We obtained 1 minute of observation in r-band and measured a magnitude of r = "
            "18.37 +/- 0.07, consistent with the T120 measurements on 2025-06-12.",
            "18.37",
        ),
    ],
)
def test_a_survey_used_or_absent_leaves_the_value_the_circulars(text: str, value: str) -> None:
    assert _kind(text, value) is None


# ---- predicted ----


@pytest.mark.parametrize(
    ("text", "value"),
    [
        # GCN 41061.
        (
            "Extrapolating the decay, the expected 350 GHz flux density at the time of our "
            "JCMT observations would be ~4 mJy.",
            "4 mJy",
        ),
        # GCN 45029.
        (
            "Extrapolating the observed decay to T0+24h yields a predicted brightness of r ~ 22.0.",
            "22.0",
        ),
    ],
)
def test_a_prediction_is_predicted(text: str, value: str) -> None:
    assert _kind(text, value) == "predicted"
