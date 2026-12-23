"""Passages about a source the circular itself calls unrelated.

GCN 46400 reports a limit, r > 25.0, and then a field source it measures and
disowns. On Fritz the field source's position and magnitude became the NuSTAR
transient's and the limit was lost.
"""

from __future__ import annotations

import pytest

from circex.extract.protocol import Circular
from circex.extract.regex.context import unrelated_spans
from circex.extract.regex.coords import parse_coords_with_span
from circex.extract.regex.extractor import RegexExtractor
from circex.extract.regex.mag_table import parse_single_mags

GCN_46400 = (
    "We observed the field of the NuSTAR hard X-ray transient NuSTAR 261130 using the GMOS "
    "instrument installed on Gemini South. Observations consisted of 5 x 180s exposures in "
    "SDSS-r band and started at 08:25:41 UT on 2026-12-02 (1.60 days after the event)\n\n"
    "We performed image subtraction with our stacked image against an archival DECam r-band "
    "stacked image obtained using the NOIRLab Astro Data Lab image cutout utility. In our "
    "difference image we do not identify any sources within the NuSTAR uncertainty region "
    "down to a 3-sigma upper limit of:\n\n"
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
    "corrected for Galactic extinction. Further follow up is encouraged.\n"
)


def _covered(body: str, needle: str) -> bool:
    at = body.index(needle)
    return any(start <= at < end for start, end in unrelated_spans(body))


def test_46400_passage_runs_from_the_introduction_to_the_declaration() -> None:
    # It starts at the source itself, not at the sentence introducing it: a
    # sentence may give the transient's data before the source it disowns.
    start = GCN_46400.index("a source approximately 1’")
    end = GCN_46400.index("to be unrelated.") + len("to be unrelated.")
    assert unrelated_spans(GCN_46400) == [(start, end)]
    assert _covered(GCN_46400, "05:43:38.77")
    assert _covered(GCN_46400, "r = 24.18")
    assert _covered(GCN_46400, "we interpret this source to be unrelated")
    assert not _covered(GCN_46400, "r > 25.0")
    assert not _covered(GCN_46400, "Our photometry was calibrated")


def test_46400_keeps_its_limit_and_drops_the_unrelated_source() -> None:
    extraction = RegexExtractor().extract(
        Circular(
            circular_id=46400,
            subject="NuSTAR Transient 261130: Gemini South optical upper limits",
            body=GCN_46400,
        )
    )
    assert [(r.filter, r.mag, r.limiting_mag) for r in extraction.photometry] == [("r", None, 25.0)]
    assert extraction.localization is None


def test_coordinates_skip_to_the_next_pair_outside_the_passage() -> None:
    body = (
        "The optical afterglow is detected at RA = 10.5000, Dec = -20.2500 (J2000) with "
        "r = 20.1 +/- 0.1.\n\n" + GCN_46400[GCN_46400.index("We note the presence") :]
    )
    hit = parse_coords_with_span(body)
    assert hit is not None
    assert hit[0] == (10.5, -20.25)
    body_unrelated_first = (
        GCN_46400[GCN_46400.index("We note the presence") :]
        + "\nThe afterglow is at RA = 10.5000, Dec = -20.2500 (J2000).\n"
    )
    hit = parse_coords_with_span(body_unrelated_first)
    assert hit is not None
    assert hit[0] == (10.5, -20.25)


def test_a_source_disowned_in_one_sentence_takes_only_that_sentence() -> None:
    body = (
        "We detect the optical afterglow at r = 20.12 +/- 0.05. We also detect a faint "
        "source 5 arcsec to the north (r = 23.40 +/- 0.20), which is most likely unrelated "
        "to the burst."
    )
    mags = sorted(row.mag for row in parse_single_mags(body) if row.mag is not None)
    assert mags == [20.12]


def test_another_source_declared_a_known_variable() -> None:
    body = (
        "The afterglow has r = 21.05 +/- 0.08. Another source, 8 arcsec away at "
        "r = 18.90 +/- 0.02, is a known variable star."
    )
    mags = sorted(row.mag for row in parse_single_mags(body) if row.mag is not None)
    assert mags == [21.05]


# ---- what is not a declaration that a source is unrelated ----


def test_a_chance_coincidence_is_no_verdict() -> None:
    # Circulars weigh a chance coincidence ("the probability that this source
    # is a chance coincidence is below 1%") far more often than they assert
    # one, so not even the assertion disowns a source.
    body = "We note an object at r = 22.30 +/- 0.10. This object is likely a chance coincidence."
    assert unrelated_spans(body) == []


def test_the_transient_unrelated_to_the_neutrino_keeps_its_data() -> None:
    # GCN 46398: the transient is real, merely not the neutrino's.
    body = (
        "The spectrum matches well to templates of a Type Ia supernova, and the transient is "
        "therefore unrelated to the neutrino. The spectrum is available on TNS."
    )
    assert unrelated_spans(body) == []


def test_unrelated_phenomena_that_cannot_be_ruled_out() -> None:
    # GCN 46404.
    body = (
        "We stress that given the current dataset, we cannot rule out unrelated SN phenomena. "
        "However, the pre-trigger non-detections and apparent rapid onset of an optical decay "
        "of both objects motivates further follow-up of these objects to establish whether or "
        "not they are related to the short GRB 261201A."
    )
    assert unrelated_spans(body) == []


def test_a_counterpart_not_associated_with_any_catalogued_source() -> None:
    body = (
        "We detect a new source at RA = 10.5000, Dec = -20.2500 (J2000) with r = 20.10 +/- "
        "0.10. This source is not associated with any catalogued object in Legacy Survey DR10, "
        "and we consider it a likely counterpart."
    )
    assert unrelated_spans(body) == []
    extraction = RegexExtractor().extract(Circular(circular_id=1, subject="GRB 261201A", body=body))
    assert extraction.localization is not None
    assert [row.mag for row in extraction.photometry] == [20.1]


def test_unrelated_to_a_galaxy_is_not_unrelated_to_the_event() -> None:
    body = (
        "We detect a new source at r = 20.10 +/- 0.10. The source is unrelated to the nearby "
        "galaxy NGC 1234, which lies at a different distance."
    )
    assert unrelated_spans(body) == []


def test_hedged_declarations_are_not_declarations() -> None:
    for body in (
        "We note a source at r = 23.10 +/- 0.20. We cannot exclude that this source is "
        "unrelated to the GRB.",
        "We note a source at r = 23.10 +/- 0.20. It may be unrelated to the GRB.",
        "We note a source at r = 23.10 +/- 0.20. This source is not unrelated to the GRB.",
    ):
        assert unrelated_spans(body) == [], body


def test_something_other_than_a_source_is_unrelated() -> None:
    body = "The X-ray variability is unrelated to the optical flux, which is r = 20.10 +/- 0.10."
    assert unrelated_spans(body) == []


def test_a_source_with_its_own_designation_keeps_its_data() -> None:
    # SkyPortal keys a source with a TNS name on that name, so its data goes to
    # it rather than to the event and loses nothing by being disowned here.
    body = (
        "We note a source, AT 2026abc, at r = 21.40 +/- 0.10. Given its offset from the "
        "localisation, we consider this source unrelated to the GRB."
    )
    assert unrelated_spans(body) == []


def test_a_catalogued_star_is_the_introduction_of_the_source_it_names() -> None:
    # "It" refers back to the star named by its catalogue designation, so the
    # passage starts there and holds its magnitude.
    body = (
        "The afterglow is at r = 20.10 +/- 0.10.\n\n"
        "SDSS J123456.78+123456.7, 30 arcsec away, has r = 17.20 +/- 0.01. It is a foreground "
        "star.\n\nObservations continue."
    )
    spans = unrelated_spans(body)
    start = body.index("SDSS J1234")
    assert spans == [(start, body.index("\n\nObservations"))]
    mags = sorted(row.mag for row in parse_single_mags(body) if row.mag is not None)
    assert mags == [20.1]


# ---- the transient's own data is never inside a passage ----
#
# Each of these once matched a declaration and lost the counterpart's position
# and magnitude: the extractor kept neither, and nothing was posted.

COUNTERPART_POSITION = (188.7366, 12.5824)
_PAIR_AND_MAG = "RA = 12:34:56.78, Dec = +12:34:56.7 (J2000) with r = 20.15 +/- 0.05 (AB)"
_NEW_SOURCE = "We detect a new source at " + _PAIR_AND_MAG + "."


def _extract(body: str) -> tuple[tuple[float, float] | None, list[float | None]]:
    extraction = RegexExtractor().extract(
        Circular(circular_id=1, subject="GRB 261201A: optical afterglow", body=body)
    )
    loc = extraction.localization
    position = (round(loc.ra, 4), round(loc.dec, 4)) if loc is not None else None
    return position, [row.mag for row in extraction.photometry]


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(
            "We observed the field of GRB 261201A with the 2-m telescope. We detect an "
            "uncatalogued source inside the XRT error circle at\n\nRA = 12:34:56.78, Dec = "
            "+12:34:56.7 (J2000)\n\nwith r = 20.15 +/- 0.05 (AB). The probability that this "
            "source is a chance coincidence is below 1%, so we consider it the optical afterglow.",
            id="the-probability-that-it-is-a-chance-coincidence",
        ),
        pytest.param(
            "We detect a new source at RA = 12:34:56.78, Dec = +12:34:56.7 (J2000) with r = 20.15 "
            "+/- 0.05 (AB), 0.3 arcsec from the XRT position, which makes a chance alignment "
            "very improbable.",
            id="which-makes-a-chance-alignment-improbable",
        ),
        pytest.param(
            "We detect a fading source at RA = 12:34:56.78, Dec = +12:34:56.7 (J2000), with r = "
            "20.15 +/- 0.05 (AB) at the first epoch. Given the fading, the probability of it "
            "being a chance superposition is negligible.",
            id="the-probability-of-it-being-a-chance-superposition",
        ),
        pytest.param(
            "We detect the optical afterglow at RA = 12:34:56.78, Dec = +12:34:56.7 (J2000) with "
            "r = 20.15 +/- 0.05 (AB), 0.5 arcsec from an SDSS galaxy, which has a chance "
            "coincidence probability of 0.3%.",
            id="the-host-galaxys-chance-coincidence-probability",
        ),
        pytest.param(
            "Within the XRT error circle we detect a new source at RA = 12:34:56.78, Dec = "
            "+12:34:56.7 (J2000) with r = 20.15 +/- 0.05 (AB), which we consider the optical "
            "afterglow. The object 5 arcsec to the north is a known variable star.",
            id="the-object-5-arcsec-to-the-north",
        ),
        pytest.param(
            "We detect the optical afterglow of GRB 261201A at RA = 12:34:56.78, Dec = "
            "+12:34:56.7 (J2000) with r = 20.15 +/- 0.05 (AB). The bright object 10 arcsec south "
            "of it is a foreground star.",
            id="the-bright-object-10-arcsec-south-of-it",
        ),
        pytest.param(
            "We detect the counterpart at RA = 12:34:56.78, Dec = +12:34:56.7 (J2000), r = 20.15 "
            "+/- 0.05 (AB). The source is far too red to be a foreground star.",
            id="too-red-to-be-a-foreground-star",
        ),
        pytest.param(
            "We detect a new source at RA = 12:34:56.78, Dec = +12:34:56.7 (J2000), r = 20.15 "
            "+/- 0.05 (AB). The source is not associated with a Pan-STARRS object and is absent "
            "in DSS images.",
            id="not-associated-with-a-pan-starrs-object",
        ),
        pytest.param(
            "We detect a new source at RA = 12:34:56.78, Dec = +12:34:56.7 (J2000) with r = 20.15 "
            "+/- 0.05 (AB), fading by 1 mag over 2 days. It lies 25 arcsec from SDSS "
            "J123456.0+123430, so it is unlikely to be associated with that galaxy.",
            id="unlikely-to-be-associated-with-that-galaxy",
        ),
        pytest.param(
            "We detect the fading optical afterglow at RA = 12:34:56.78, Dec = +12:34:56.7 "
            "(J2000) with r = 20.15 +/- 0.05 (AB). Despite its proximity to NGC 4567, it is not "
            "associated with NGC 4567, whose redshift is inconsistent with the afterglow "
            "spectrum.",
            id="not-associated-with-ngc-4567",
        ),
        pytest.param(
            "We detect a new source at RA = 12:34:56.78, Dec = +12:34:56.7 (J2000) with r = 20.15 "
            "+/- 0.05 (AB), which we consider the optical afterglow. 10 arcsec away a bright red "
            "star has r = 17.30 +/- 0.01.\n\nIt is a foreground star.",
            id="an-anaphor-never-reaches-back-past-the-counterpart",
        ),
        # "it" refers to the star, galaxy or second object named just before
        # it, never past them to the source the circular reports.
        pytest.param(
            _NEW_SOURCE + " A star lies 5 arcsec to the south. It is a known variable star.",
            id="it-after-a-star",
        ),
        pytest.param(
            _NEW_SOURCE + " A second, fainter object lies 5 arcsec south. It is a foreground star.",
            id="it-after-a-second-fainter-object",
        ),
        pytest.param(
            _NEW_SOURCE + " A bright galaxy lies 5 arcsec to the south. It is not associated "
            "with the GRB.",
            id="it-after-a-galaxy",
        ),
        pytest.param(
            "A faint source lies 5 arcsec to the south. The optical transient is at "
            + _PAIR_AND_MAG
            + ". It is a foreground star.",
            id="it-never-reaches-back-past-the-optical-transient",
        ),
        # A subject that names its own referent, or the catalogued star "which"
        # follows, starts the passage; the sentence before it is the transient's.
        pytest.param(
            "We detect a fading source at " + _PAIR_AND_MAG + ", while the object 5 arcsec to "
            "the north is a foreground star.",
            id="while-the-object-to-the-north",
        ),
        pytest.param(
            "We detect a previously unknown source at " + _PAIR_AND_MAG + ", while the brighter "
            "object 6 arcsec south is a foreground star.",
            id="while-the-brighter-object",
        ),
        pytest.param(
            "The optical transient is at " + _PAIR_AND_MAG + ", 2 arcsec from Gaia DR3 "
            "1234567890123, which is a foreground star.",
            id="which-after-a-gaia-star",
        ),
        pytest.param(
            "We detect a fading source at " + _PAIR_AND_MAG + ", 3 arcsec from USNO-B1.0 "
            "1234-0567890, which is a known variable star.",
            id="which-after-a-usno-star",
        ),
        # Negated or comparative wording, which no explicit form matches.
        pytest.param(
            _NEW_SOURCE + " The colours of this source are inconsistent with a foreground star.",
            id="inconsistent-with-a-foreground-star",
        ),
        pytest.param(
            _NEW_SOURCE + " This source is too blue for a foreground star.",
            id="too-blue-for-a-foreground-star",
        ),
        pytest.param(
            _NEW_SOURCE + " The light curve of this source differs from a known variable star.",
            id="differs-from-a-known-variable-star",
        ),
        pytest.param(
            _NEW_SOURCE + " We exclude that this source is a chance coincidence.",
            id="we-exclude-a-chance-coincidence",
        ),
        pytest.param(
            _NEW_SOURCE + " This source is not associated in NED with any known galaxy.",
            id="not-associated-in-ned",
        ),
        pytest.param(
            _NEW_SOURCE + " This source is not associated (within 3 arcsec) with any catalogued "
            "object.",
            id="not-associated-within-a-bracket",
        ),
        pytest.param(
            _NEW_SOURCE + " It is not associated, given its offset, with the host galaxy.",
            id="not-associated-given-its-offset",
        ),
        pytest.param(
            _NEW_SOURCE + " This source is not associated with the earlier GRB 261101A at this "
            "location.",
            id="not-associated-with-an-earlier-burst",
        ),
    ],
)
def test_the_counterpart_keeps_its_position_and_magnitude(body: str) -> None:
    position, mags = _extract(body)
    assert position == COUNTERPART_POSITION
    assert 20.15 in mags


@pytest.mark.parametrize(
    ("body", "passage"),
    [
        pytest.param(
            _NEW_SOURCE + " A star lies 5 arcsec to the south. It is a known variable star.",
            "A star lies 5 arcsec to the south. It is a known variable star.",
            id="the-star-it-refers-to",
        ),
        pytest.param(
            _NEW_SOURCE + " A second, fainter object lies 5 arcsec south. It is a foreground star.",
            "A second, fainter object lies 5 arcsec south. It is a foreground star.",
            id="the-second-object-it-refers-to",
        ),
        pytest.param(
            "We detect a fading source at " + _PAIR_AND_MAG + ", while the object 5 arcsec to "
            "the north is a foreground star.",
            "the object 5 arcsec to the north is a foreground star.",
            id="from-the-subject-that-names-itself",
        ),
        pytest.param(
            "The optical transient is at " + _PAIR_AND_MAG + ", 2 arcsec from Gaia DR3 "
            "1234567890123, which is a foreground star.",
            "Gaia DR3 1234567890123, which is a foreground star.",
            id="from-the-star-which-follows",
        ),
    ],
)
def test_the_passage_starts_at_the_source_it_is_about(body: str, passage: str) -> None:
    start = body.index(passage)
    assert unrelated_spans(body) == [(start, start + len(passage))]


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(
            _NEW_SOURCE + " A bright galaxy lies 5 arcsec to the south. It is not associated "
            "with the GRB.",
            id="a-galaxy-in-between",
        ),
        pytest.param(
            "A faint source lies 5 arcsec to the south. The optical transient is at "
            + _PAIR_AND_MAG
            + ". It is a foreground star.",
            id="the-optical-transient-in-between",
        ),
        pytest.param(
            "We detect a faint source at r = 23.4 and a bright source at r = 19.2. The faint "
            "source is a known variable star.",
            id="a-source-the-subject-does-not-fit-in-between",
        ),
    ],
)
def test_an_anaphor_that_may_mean_something_else_disowns_nothing(body: str) -> None:
    assert unrelated_spans(body) == []


def test_an_object_that_names_itself_takes_only_its_own_sentence() -> None:
    body = (
        "We detect the optical afterglow at RA = 12:34:56.78, Dec = +12:34:56.7 (J2000) with "
        "r = 20.15 +/- 0.05 (AB). The object 5 arcsec to the north (r = 18.20 +/- 0.02) is a "
        "known variable star."
    )
    start = body.index("The object 5 arcsec")
    assert unrelated_spans(body) == [(start, len(body))]
    position, mags = _extract(body)
    assert position == COUNTERPART_POSITION
    assert mags == [20.15]


def test_a_passage_starts_after_the_counterpart_named_in_the_same_sentence() -> None:
    body = (
        "We detect the afterglow at r = 20.15 +/- 0.05 and a faint source 5 arcsec north "
        "(r = 23.40 +/- 0.20). This source is unrelated to the GRB."
    )
    assert unrelated_spans(body) == [(body.index("a faint source"), len(body))]
    assert sorted(row.mag for row in parse_single_mags(body) if row.mag is not None) == [20.15]


def test_which_after_a_catalogued_star_disowns_the_star_alone() -> None:
    body = (
        "We detect a new source at RA = 12:34:56.78, Dec = +12:34:56.7 (J2000) with r = 20.15 "
        "+/- 0.05 (AB), 0.5 arcsec from the star USNO-B1.0 1234-0567890, which is a known "
        "variable star."
    )
    assert unrelated_spans(body) == [(body.index("USNO-B1.0"), len(body))]
    assert _extract(body) == (COUNTERPART_POSITION, [20.15])


def test_with_no_introduction_the_declaring_sentence_stands_in() -> None:
    # "A star" is not how the circular introduces a source it describes, so
    # "it" has nothing to go back to: the sentence that disowns it is the
    # passage, never the paragraph that also holds the afterglow.
    body = (
        "The afterglow is at RA = 12:34:56.78, Dec = +12:34:56.7 (J2000), r = 20.15 +/- 0.05 "
        "(AB), and fading. A star 30 arcsec away has r = 17.20 +/- 0.01; it is a foreground "
        "star.\n\nObservations continue."
    )
    assert unrelated_spans(body) == [(body.index("A star"), body.index("\n\nObservations"))]
    assert _extract(body) == (COUNTERPART_POSITION, [20.15])


@pytest.mark.parametrize(
    "declaration",
    [
        "This source is unrelated to the GRB.",
        "This source is not associated with GRB 261201A.",
        "It is not related to the burst.",
        "It is unlikely to be associated with the neutrino.",
        "We consider this source not associated with the NuSTAR transient.",
        "We consider this source unrelated.",
        "The faint source is a known variable star.",
        "We interpret this source to be unrelated.",
        "We conclude that this source is not associated with the burst.",
        "Thus this source is most likely unrelated to the GRB.",
    ],
)
def test_a_source_disowned_from_the_event_still_loses_its_data(declaration: str) -> None:
    body = (
        "We detect the optical afterglow at r = 20.15 +/- 0.05 (AB). We also detect a faint "
        "source 5 arcsec north with r = 23.40 +/- 0.20. " + declaration
    )
    assert unrelated_spans(body) == [(body.index("a faint source"), len(body))]
    assert sorted(row.mag for row in parse_single_mags(body) if row.mag is not None) == [20.15]


@pytest.mark.parametrize(
    ("introduction", "subject"),
    [("a second object", "The other object"), ("another source", "The other source")],
)
def test_the_other_object_refers_back_to_a_second_one(introduction: str, subject: str) -> None:
    body = (
        "We detect the optical afterglow at r = 20.15 +/- 0.05 (AB). We also detect "
        f"{introduction} at r = 22.10 +/- 0.10. {subject} is a foreground star."
    )
    assert sorted(row.mag for row in parse_single_mags(body) if row.mag is not None) == [20.15]


def test_24204_a_supernova_suggested_unlikely_to_be_associated_declares_nothing() -> None:
    # GCN 24204 says what the observations suggest, and puts the verdict in a
    # second predicate after "is a young Type II supernova": neither is a form
    # that ties the source straight to the verdict. The sentence carries no
    # data, so nothing is lost by leaving it be.
    body = (
        "The reduced 1D spectrum shows a broad (full-width ~ 15000 km/s) emission \n"
        "line centered at 6700 Angstroms, which we associate with broad H-alpha \n"
        "from the transient.  Narrow H-alpha emission at z=0.025 (likely from the \n"
        "host galaxy) is also detected.  We cannot confirm the presence of He II \n"
        "(tentatively reported by Pavana et al., GCN 24200) or any other \n"
        "significant features at this time.  These observations suggest that this \n"
        "source is a young Type II supernova, and is unlikely to be associated \n"
        "with the BNS merger S190425z (GCN 24168)."
    )
    assert unrelated_spans(body) == []
