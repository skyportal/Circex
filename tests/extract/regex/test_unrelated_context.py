"""Passages about a source the circular itself calls unrelated.

GCN 46400 reports a limit, r > 25.0, and then a field source it measures and
disowns. On Fritz the field source's position and magnitude became the NuSTAR
transient's and the limit was lost.
"""

from __future__ import annotations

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
    assert _covered(GCN_46400, "We note the presence of a source")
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


def test_a_chance_coincidence() -> None:
    body = "We note an object at r = 22.30 +/- 0.10. This object is likely a chance coincidence."
    assert unrelated_spans(body) == [(0, len(body))]


# ---- what is not a declaration that a source is unrelated ----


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


def test_with_no_introduction_the_paragraph_stands_in() -> None:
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
