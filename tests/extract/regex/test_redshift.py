"""Tests for the redshift parser."""

from __future__ import annotations

import pytest

from circex.extract.regex.redshift import disclaimed_value, parse_redshift


def test_parse_simple_z() -> None:
    r = parse_redshift("Measurement yields z = 0.954 from spectroscopy.")
    assert r is not None
    assert r.redshift == 0.954
    assert r.redshift_measure == "spectroscopic"


def test_parse_z_with_error() -> None:
    r = parse_redshift("Spectroscopy gives z = 1.234 ± 0.005.")
    assert r is not None
    assert r.redshift == 1.234
    assert r.redshift_error == 0.005


def test_parse_redshift_of_phrase() -> None:
    r = parse_redshift("The team reports a redshift of 2.5 for the source.")
    assert r is not None
    assert r.redshift == 2.5


def test_classify_host_galaxy() -> None:
    r = parse_redshift("Host galaxy spectrum gives z = 0.198.")
    assert r is not None
    assert r.redshift_type == "host"


def test_classify_emission_lines() -> None:
    r = parse_redshift("Detected strong emission lines at z = 0.5.")
    assert r is not None
    assert r.redshift_type == "emission"


def test_classify_absorption_lines() -> None:
    r = parse_redshift("Absorption lines yield z = 3.21 in the spectrum.")
    assert r is not None
    assert r.redshift_type == "absorption"


def test_classify_photometric() -> None:
    r = parse_redshift("Photometric redshift estimate gives z = 0.42.")
    assert r is not None
    assert r.redshift_measure == "photometric"


def test_no_match() -> None:
    assert parse_redshift("This circular has no redshift information.") is None


# ---- bound redshifts (P2 #11) ----


def test_parse_redshift_bound_upper() -> None:
    from circex.extract.regex.redshift import parse_redshift_bound

    result = parse_redshift_bound("Lower limit z <= 1.61 from absorption.")
    assert result is not None
    phrase, span = result
    assert phrase == "z <= 1.61"
    assert "1.61" in span.snippet


def test_parse_redshift_bound_lower() -> None:
    from circex.extract.regex.redshift import parse_redshift_bound

    result = parse_redshift_bound("Constraint: z >= 0.2 for the host.")
    assert result is not None
    phrase, _ = result
    assert phrase == "z >= 0.2"


def test_parse_redshift_bound_legacy_notation() -> None:
    """Old-style '=<' shows up in 1990s circulars (e.g. GRB 990123)."""
    from circex.extract.regex.redshift import parse_redshift_bound

    result = parse_redshift_bound("redshift z =< 1.61 (Kelson et al.)")
    assert result is not None
    phrase, _ = result
    assert phrase == "z =< 1.61"


def test_parse_redshift_bound_does_not_match_point_value() -> None:
    from circex.extract.regex.redshift import parse_redshift_bound

    assert parse_redshift_bound("z = 0.215 +/- 0.001") is None


def test_skips_nearby_unassociated_galaxy_photoz() -> None:
    """A nearby galaxy's photo-z, explicitly disclaimed, must NOT be extracted (GCN 44834)."""
    text = (
        "We notice the presence of a red galaxy with a photo-z = 0.343 +/- 0.031 "
        '(DESI Legacy Survey) at 18.9" from the optical counterpart position. This '
        "corresponds to a Pcc ~ 0.16, which makes an association very unlikely."
    )
    assert parse_redshift(text) is None


def test_still_extracts_source_photoz() -> None:
    """A photometric redshift OF the transient (no offset/association caveat) still parses."""
    r = parse_redshift("The afterglow colours imply a photometric redshift z = 0.5.")
    assert r is not None
    assert r.redshift == 0.5


def test_zband_magnitude_is_not_a_redshift() -> None:
    """'z = 19.21 +/- 0.06' is a Sloan z-band magnitude, not a redshift (GCN 44834)."""
    assert parse_redshift("z = 19.21 +/- 0.06") is None


def test_high_but_plausible_redshift_still_parses() -> None:
    r = parse_redshift("The GRB is at a spectroscopic z = 8.2.")
    assert r is not None and r.redshift == 8.2


def test_color_index_is_not_a_redshift() -> None:
    """'g-z = 0.48' is a colour (g minus z magnitude), not a redshift (GCN 44873)."""
    assert parse_redshift("The colour g-z = 0.48 +/- 0.10 suggests a red source.") is None
    assert parse_redshift("We measure i-z = 0.9.") is None


def test_standalone_redshift_still_matches_after_color_guard() -> None:
    r = parse_redshift("A spectroscopic z = 0.48 was measured from Halpha.")
    assert r is not None and r.redshift == 0.48


def test_a_z_band_magnitude_does_not_hide_the_redshift_below_it():
    # GCN 45675: photometry writes "z = 21.3" for the Sloan band, and the
    # redshift follows further down. Stopping at the first match missed it.
    text = (
        "g = 22.6 +/- 0.1\nr = 21.6 +/- 0.1\nz = 21.3 +/- 0.2\n\n"
        "We detect the Lyman-alpha absorption trough, all under a common "
        "redshift of z = 3.582."
    )
    result = parse_redshift(text)
    assert result is not None
    assert result.redshift == 3.582


def test_an_absorption_trough_is_absorption():
    text = "the Lyman-alpha absorption trough, all under a common redshift of z = 3.582."
    result = parse_redshift(text)
    assert result is not None
    assert result.redshift_type == "absorption"


def test_galactic_absorption_is_not_a_redshift_type():
    # "corrected for absorption" is extinction, not a line identification.
    text = "The magnitudes are corrected for absorption. The host is at z = 0.42."
    result = parse_redshift(text)
    assert result is not None
    assert result.redshift_type != "absorption"


def test_a_conditionally_associated_redshift_is_reported_as_disclaimed():
    # GCN 45669: a candidate host 52" away, offered with a chance-coincidence
    # probability and an explicit "if associated".
    text = (
        "We note the presence of a bright spiral galaxy about 52 arcsec to the "
        "east of the counterpart. We estimate a Pcc ~ 0.01, making it a "
        "plausible candidate host galaxy. This galaxy has a spectroscopic "
        "redshift of z = 0.0519 from the 2dF Galaxy Redshift Survey, "
        "corresponding to a projected offset of approximately 55 kpc if "
        "associated with the transient."
    )
    assert parse_redshift(text) is None
    assert disclaimed_value(text, 0.0519) is not None


def test_a_redshift_the_circular_stands_behind_is_not_disclaimed():
    text = "all under a common redshift of z = 3.582. We infer this is the redshift."
    assert disclaimed_value(text, 3.582) is None


def test_a_superseded_redshift_does_not_outrank_its_correction():
    # GCN 7389: the "z = X" form is exhausted before "redshift of X", so the
    # retracted value quoted first does not win on position alone.
    text = (
        "The redshift of 1.7 previously quoted in GCN 7384 was due to "
        "mis-identification of the line. Based on the detection of Ly-alpha, "
        "SII, CIV, SiIV, etc. the correct redshift is z=2.42."
    )
    result = parse_redshift(text)
    assert result is not None
    assert result.redshift == 2.42


# ---- whose redshift: field galaxies, quasars, other events ----

GCN_39473_ESO = (
    "We note the presence of the Emission-line Galaxy ESO 340-26\n"
    "in the BAT error box.  This is a bright (B=14.8, R=10.9) extended\n"
    "(1.4 arcmin) galaxy at z ~ 0.018 .\n"
)


def test_a_galaxy_noted_in_the_error_box_gives_no_redshift() -> None:
    """GCN 39473: GRB 250225B turned out to lie at z = 0.950 (GCN 40024)."""
    from circex.extract.regex.redshift import field_object_at

    assert parse_redshift(GCN_39473_ESO) is None
    at = GCN_39473_ESO.index("0.018")
    assert field_object_at(GCN_39473_ESO, at, at + 5) is not None


def test_a_field_galaxys_redshift_is_skipped_for_the_hosts_photometric_one() -> None:
    """GCN 39494: the 0.018 is ESO 340-26's, used for an absolute-magnitude limit."""
    text = (
        "This source is consistent with a faint, extended object visible in the Legacy "
        "Survey (with a reported photometric redshift 1.12 +/- 0.18), and photometry "
        "suggests it has brightened by about 0.6 magnitudes.\n\n"
        "Our subtraction shows no sign of any other transients within the BAT error "
        "circle, including within or close to ESO 340-26. The 5-sigma limiting magnitude "
        "for any such transient corresponds to z > 22.7 (M_z > -12 at redshift z = 0.018)."
    )
    result = parse_redshift(text)
    assert result is not None
    assert result.redshift == 1.12
    assert result.redshift_measure == "photometric"


def test_an_afterglow_in_the_error_box_keeps_its_redshift() -> None:
    """GCN 39445: the error box is mentioned, but the redshift is the afterglow's."""
    text = (
        "The afterglow (Hauptmann et al., GCN 39436), with a redshift of 2.756 (Levan et "
        "al., GCN 39438), was clearly detected within the error box of EP/FXT."
    )
    result = parse_redshift(text)
    assert result is not None and result.redshift == 2.756


def test_a_galaxy_the_transient_sits_in_keeps_its_redshift() -> None:
    """GCN 39287: the brightening source is offset from the galaxy's nucleus."""
    text = (
        'The position of the source is offset by about 6.5" to the north of the WISEA '
        "J111002.65-075211.9 nucleus, the z=0.082 galaxy that lies within the error "
        "circle of EP250207b."
    )
    result = parse_redshift(text)
    assert result is not None and result.redshift == 0.082


GCN_45826_GAIA = (
    "Within the FXT error circle, there is a galaxy, Gaia DR3 2587044864659595392 "
    "(Hughes et al. 2022) with a photometric redshift of 0.184 (Duncan et al. 2022). If "
    "this transient is located within this galaxy, its estimated 0.5-10 keV luminosity "
    "is 1.12x10^46 erg s^-1."
)


def test_a_supposed_tie_does_not_tie_a_galaxy_to_the_transient() -> None:
    from circex.extract.regex.redshift import field_galaxy_redshifts

    assert parse_redshift(GCN_45826_GAIA) is None
    found = field_galaxy_redshifts(GCN_45826_GAIA)
    assert [(name, z.redshift) for name, z, _ in found] == [("Gaia DR3 2587044864659595392", 0.184)]


def test_a_sentence_naming_the_galaxy_can_tie_it_to_the_transient() -> None:
    """GCN 45831 places EP261006a in the galaxy GCN 45826 noted in the error circle."""
    from circex.extract.regex.redshift import galaxy_tied

    gcn_45831 = (
        "In image subtractions using Pan-STARRS templates, we identify a clear residual "
        "spatially consistent with the nucleus of the galaxy Gaia DR3 2587044864659595392."
    )
    assert galaxy_tied(gcn_45831, "Gaia DR3 2587044864659595392")
    assert not galaxy_tied(GCN_45826_GAIA, "Gaia DR3 2587044864659595392")


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(
            "* XRT source #2 is consistent with SDSS J223038.66-003108.3, a known QSO at "
            "z = 1.32 with magnitude r = 20.34 (from SDSS).",
            id="gcn-43047-known-qso",
        ),
        pytest.param(
            "If associated with the reported nearby galaxy at z = 0.055 (Waseem et al., GCN "
            "46170), this corresponds to an absolute magnitude upper limit of r > -12.4 AB.",
            id="gcn-46209-if-associated",
        ),
        pytest.param(
            "We further note that although a host association is not obvious, the location "
            "of GRB 260610B / AT2026owq is in the vicinity of a number of nearby (z ~ 0.1, "
            "or D ~ 400-500 Mpc) galaxies.",
            id="gcn-44910-several-galaxies",
        ),
        pytest.param(
            "We note that an extended galaxy is located within the Swift/XRT error circle. "
            "Three objects within the Swift/XRT error circle have photometric redshifts of "
            "z ~ 0.5 in the DESI Legacy Surveys.",
            id="gcn-43398-objects-in-the-error-circle",
        ),
    ],
)
def test_a_redshift_of_something_else_is_not_read(text: str) -> None:
    assert parse_redshift(text) is None


def test_a_galaxy_inside_a_fine_x_ray_error_circle_is_the_likely_host() -> None:
    """GCN 9156: an XRT circle is arcseconds across; a BAT box is arcminutes."""
    text = (
        "We obtained spectroscopic observations of the SDSS galaxy located inside the XRT "
        "error circle of GRB 090417B with GMOS on the Gemini-North telescope. In a combined "
        "1800 sec spectrum we detect emission lines corresponding to [OII]3727, [OIII]5006, "
        "and H-alpha at a redshift of z=0.345."
    )
    result = parse_redshift(text)
    assert result is not None and result.redshift == 0.345


def test_a_galaxy_in_the_uncertainty_circle_of_the_xrt_is_the_likely_host() -> None:
    """GCN 3758 names the XRT after the circle; its z = 0.422 galaxy is GRB 050803's host."""
    text = (
        "Imaging of the field of GRB 050803 (GCN 3748; 3757) with ESI/Keck II shows several "
        "faint sources in the uncertainty circle of the XRT (GCN 3752), including the extended "
        "object noted in GCN 3753. Spectroscopy of this source reveals it to be a star forming "
        "galaxy at z=0.422, based upon redshifted [OII], [OIII], and H-beta emission lines."
    )
    result = parse_redshift(text)
    assert result is not None and result.redshift == 0.422


def test_a_subject_naming_the_host_ties_the_galaxy_in_the_error_box() -> None:
    """GCN 7152: "VLT probable redshift of the candidate host galaxy"."""
    from circex.extract.regex.redshift import parse_redshift_with_span

    body = (
        "A spectrum (grism 300V) of the galaxy inside the BAT error box taken on Dec 28.1885 "
        "displays an emission line at 5154.77 A. Interpreting this feature as [O II] 3728 we "
        "infer a tentative redshift of z = 0.383."
    )
    subject = "GRB 071227: VLT probable redshift of the candidate host galaxy"
    assert parse_redshift_with_span(body, "GRB 071227: VLT spectroscopy") is None
    result = parse_redshift_with_span(body, subject)
    assert result is not None and result[0].redshift == 0.383


def test_a_galaxy_said_unlikely_to_be_the_host_stays_a_field_galaxy() -> None:
    """GCN 39286: a galaxy near a candidate in a gravitational-wave skymap contour."""
    text = (
        "we find one low significance candidate, AT2025ber, at 16:31:50.40 -69:31:44.29, in "
        "the 51% localisation contour of the S250206dm updated skymap.  It is in the "
        "vicinity of the NED-LVS galaxy WISEA J163202.83-693109.0, which is a galaxy with a "
        "spectroscopic redshift of z=0.07743 and a luminosity distance of 354.7 Mpc.  Given "
        "this large separation distance, it is unlikely that WISEA J163202.83-693109.0 is "
        "the host galaxy to AT2025ber."
    )
    assert parse_redshift(text) is None


def test_absorbers_listed_with_the_bursts_own_redshift_keep_it() -> None:
    """GCN 7391: three systems, the first confirmed as the redshift of GRB080310."""
    text = (
        "Most absorption lines can be explained by three systems at redshifts\n"
        "z=2.43, z=2.28, and z=1.67, confirming the probable redshift of\n"
        "GRB080310 first reported by Prochaska et al. (GCN 7388)."
    )
    result = parse_redshift(text)
    assert result is not None and result.redshift == 2.43


def test_another_bursts_redshift_is_not_this_ones() -> None:
    """GCN 44096, about GRB 260310A, compares it with GRB 030329."""
    from circex.extract.regex.redshift import parse_redshift_with_span

    text = (
        "To our knowledge only one[1] previous GRB (GRB030329 at z=0.168) has remained "
        "brighter than r=20 mag more than 10 observer-frame days after the burst."
    )
    subject = "GRB260310A: Palomar 60-inch photometry of an extremely bright late-time afterglow"
    assert parse_redshift_with_span(text, subject) is None
    assert parse_redshift_with_span(text, "GRB 030329: late photometry") is not None


# ---- ruled out ----


def test_an_association_ruled_out_rules_out_its_redshift() -> None:
    from circex.extract.regex.redshift import ruled_out_redshifts

    gcn_40024 = (
        "Our redshift measurement rules out an association between the object in the "
        "Legacy Survey and ESO 340-26 at z = 0.018."
    )
    assert ruled_out_redshifts(gcn_40024) == {0.018}
    assert parse_redshift(gcn_40024) is None


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(
            "we cannot fully exclude the possibility that AT2019pjv is not directly "
            "associated with MCG +05-41-001 at z = 0.023 (SDSS, DR12).",
            id="gcn-25665-hedged",
        ),
        pytest.param(
            "The rapid fading and relative faintness in the optical apparently rules out a "
            "classical long-GRB at z = 0.076.",
            id="gcn-31235-not-an-association",
        ),
    ],
)
def test_only_an_unhedged_association_is_ruled_out(text: str) -> None:
    from circex.extract.regex.redshift import ruled_out_redshifts

    assert ruled_out_redshifts(text) == set()


# ---- a cue describes the value it sits nearest ----

GCN_40024_LINES = (
    "We obtained two spectra of 1000 s each with the X-shooter instrument.\n\n"
    "Emission lines are detected in the visible and near-infrared arms, which we "
    "identify as H-alpha, [O III] 5007 and the [O II] 3726,3729 doublet at a common "
    "redshift of z = 0.950. This value is consistent with the photometric solution "
    "z_phot = 1.12 +/- 0.18 from the Legacy Survey."
)


def test_a_cue_for_a_neighbouring_redshift_does_not_name_this_ones_measure() -> None:
    """GCN 40024: "photometric" describes the catalogue's z_phot, not the spectrum's."""
    result = parse_redshift(GCN_40024_LINES)
    assert result is not None
    assert result.redshift == 0.95
    assert result.redshift_measure == "spectroscopic"
    assert result.redshift_type == "emission"


def test_photometric_data_is_no_photometric_redshift() -> None:
    """GCN 43249: the redshift is read from emission features; the photometry is a light curve."""
    text = (
        "However, we detect emission features of [OII], [OIII], H-beta and H-gamma from an "
        "underlying galaxy at a common redshift of z = 0.505. At a redshift of z = 0.505, "
        "the emergence of a detectable SN is expected, which explains the rebrightening "
        "observed in our photometric data."
    )
    result = parse_redshift(text)
    assert result is not None
    assert result.redshift_measure == "spectroscopic"


def test_a_redshift_written_as_z_spec_is_read_as_spectroscopic() -> None:
    """GCN 46231."""
    text = (
        "From jointly fitting H-alpha, H-beta, [O II] 3726, [O III] 4959, 5007, we estimate "
        "a spectroscopic redshift, z_spec = 0.0765 +/- 0.0002."
    )
    result = parse_redshift(text)
    assert result is not None
    assert result.redshift == 0.0765
    assert result.redshift_measure == "spectroscopic"


# ---- the subject's headline ----


@pytest.mark.parametrize(
    ("subject", "body", "value"),
    [
        pytest.param(
            "GRB 251122A / EP251122a: VLT/X-shooter host redshift z = 1.765",
            "- At the X-shooter resolution we would expect to resolve it if it was the "
            "[O II] 3727/3729 doublet (at z = 3.87).\n\n- The line is however consistent "
            "with Halpha at z = 1.765; at this redshift, both Hbeta and [O III] fall at "
            "observed wavelengths with poor atmospheric transmission.",
            1.765,
            id="gcn-43490-a-rejected-hypothesis-first",
        ),
        pytest.param(
            "GRB 260511B: OSIRIS+/GTC redshift z=2.006",
            "A number of strong metal absorption features are detected, all at a common "
            "redshift of 2.006 +/- 0.001, which we suggest to be the redshift of GRB 260511B. "
            "Multiple intervening systems are also detected in the spectrum, including a "
            "strong system at z = 1.437 with lines due to SiII, CIV, FeII.",
            2.006,
            id="gcn-44565-an-intervening-absorber",
        ),
        pytest.param(
            "EP250427a / GRB 250427A: VLT/X-shooter redshift confirmation z = 1.520",
            "C IV absorbers (1548,1550 doublet) are detected at z = 1.146, 1.222, 1.231, "
            "1.405, 1.407, 1.518, and 1.520. Our data are therefore in good agreement with "
            "the redshift value z = 1.520 already reported by Chornock et al. (GCN 40265).",
            1.52,
            id="gcn-40266-the-value-itself-before-its-neighbour",
        ),
    ],
)
def test_the_subject_announces_which_redshift_is_the_circulars(
    subject: str, body: str, value: float
) -> None:
    from circex.extract.regex.redshift import parse_redshift_with_span

    result = parse_redshift_with_span(body, subject)
    assert result is not None
    assert result[0].redshift == value


def test_a_measure_the_subject_names_wins() -> None:
    """GCN 42227: "Photometry of the afterglow" sits closer than any spectroscopic cue."""
    from circex.extract.regex.redshift import parse_redshift_with_span

    body = (
        "From the detection of multiple absorption features, including Fe II 2600, the Mg "
        "II doublet, weak Mg I, and the Ca II doublet, we infer a redshift of z = 0.572."
    )
    result = parse_redshift_with_span(body, "GRB 251013C: NOT spectroscopic redshift z = 0.572")
    assert result is not None
    assert result[0].redshift_measure == "spectroscopic"


def test_a_subject_about_a_galaxy_in_the_error_circle_announces_nothing() -> None:
    from circex.extract.regex.redshift import subject_redshift

    assert (
        subject_redshift(
            "EP260321a: Kinder observations detect a blue variable star and set limits on a "
            "source from the z =0.034 galaxy within the error circle"
        )
        is None
    )
    assert subject_redshift("GRB 251122A / EP251122a: VLT/X-shooter host redshift z = 1.765") == (
        1.765
    )
