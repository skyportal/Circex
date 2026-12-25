"""Tests for the magnitude parsers (single + table)."""

from __future__ import annotations

from datetime import UTC

import pytest

from circex.extract.regex.mag_table import (
    infer_bandpass,
    infer_mag_system,
    parse_mag_table,
    parse_single_mags,
    parse_single_mags_with_spans,
    stated_mag_system,
)


def test_infer_sloan_is_ab() -> None:
    assert infer_mag_system("r") == "AB"
    assert infer_mag_system("g") == "AB"
    assert infer_mag_system("z") == "AB"


def test_infer_bessel_is_vega() -> None:
    assert infer_mag_system("R") == "Vega"
    assert infer_mag_system("V") == "Vega"


def test_infer_nir_is_vega() -> None:
    assert infer_mag_system("J") == "Vega"
    assert infer_mag_system("Ks") == "Vega"


def test_parse_single_detection_with_error() -> None:
    rows = parse_single_mags("The OT is detected at r = 18.42 ± 0.05 mag.")
    assert any(p.filter == "r" and p.mag == 18.42 and p.mag_error == 0.05 for p in rows)


def test_parse_single_upper_limit() -> None:
    rows = parse_single_mags("3-sigma upper limit r > 22.5 in the field.")
    matches = [p for p in rows if p.filter == "r" and p.limiting_mag == 22.5]
    assert len(matches) == 1


def test_rejects_redshift_value_as_z_mag() -> None:
    """'z = 1.61' is a redshift, not a Sloan-z mag; must NOT be returned."""
    rows = parse_single_mags("Redshift z = 1.61 from absorption lines.")
    assert not any(p.filter == "z" and p.mag == 1.61 for p in rows)


def test_rejects_too_bright_mag() -> None:
    """Magnitudes below 5 are vanishingly rare in optical circulars; reject."""
    rows = parse_single_mags("Some random equation r = 3.14 in cosmology.")
    assert not any(p.filter == "r" and p.mag == 3.14 for p in rows)


def test_parse_clean_table() -> None:
    text = """
Date          Filter   Mag      Err
2020-01-01    r        18.42    0.05
2020-01-02    r        18.51    0.05
2020-01-03    g        19.10    0.07
""".strip()
    rows = parse_mag_table(text)
    assert len(rows) == 3
    assert {(p.filter, p.mag) for p in rows} == {
        ("r", 18.42),
        ("r", 18.51),
        ("g", 19.10),
    }


def test_table_trailing_error_column_is_captured() -> None:
    """Regression: the last column ('Err') was dropped because the header line
    kept its trailing newline, so 'Err\\n' failed keyword classification."""
    text = "Date          Filter   Mag      Err\n2020-01-01    r        18.42    0.05"
    rows = parse_mag_table(text)
    assert len(rows) == 1
    assert rows[0].mag == 18.42
    assert rows[0].mag_error == 0.05  # must not be None


def test_parse_empty_when_no_table() -> None:
    """Prose-only circulars should produce zero table rows (the PDF's expected failure mode)."""
    text = (
        "We observed the field with the GTC. The optical transient appears to have "
        "faded over the past 24 hours, consistent with previous reports."
    )
    assert parse_mag_table(text) == []


# ---- bandpass crosswalk (P1 #4) ----


def test_infer_bandpass_sloan() -> None:
    assert infer_bandpass("u") == "sdssu"
    assert infer_bandpass("g") == "sdssg"
    assert infer_bandpass("r") == "sdssr"
    assert infer_bandpass("i") == "sdssi"
    assert infer_bandpass("z") == "sdssz"


def test_infer_bandpass_y_is_panstarrs() -> None:
    assert infer_bandpass("y") == "ps1::y"


def test_infer_bandpass_bessel() -> None:
    assert infer_bandpass("U") == "bessellux"
    assert infer_bandpass("B") == "bessellb"
    assert infer_bandpass("V") == "bessellv"
    assert infer_bandpass("R") == "bessellr"
    assert infer_bandpass("I") == "besselli"


def test_infer_bandpass_nir() -> None:
    assert infer_bandpass("J") == "2massj"
    assert infer_bandpass("H") == "2massh"
    assert infer_bandpass("K") == "2massks"
    assert infer_bandpass("Ks") == "2massks"


def test_infer_bandpass_unfiltered_is_the_open_response() -> None:
    """Unfiltered light is recorded as such rather than discarded."""
    assert infer_bandpass("clear") == "ps1::open"
    assert infer_bandpass("C") == "ps1::open"


def test_underscored_error_column_does_not_claim_the_mag_column() -> None:
    """ "mag_err" is the error, not a second magnitude: taking it as the mag
    leaves "+/- 0.12" where the value should be and the row is lost."""
    text = (
        "|[date-obs(mid-time)] | Mid_t-T0(h) | exposure time (s) | band | mag (AB) | mag_err|\n"
        "|--------------------|--------------|-------------------|------|----------|--------|\n"
        "|2026-09-14T13:06:45 |  1.9         | 30x90s            | i    | 20.15    | +/- 0.12  |\n"
    )
    from circex.extract.regex.mag_table import parse_pipe_table_with_spans

    rows = [r for r, _ in parse_pipe_table_with_spans(text)]
    assert len(rows) == 1
    assert rows[0].filter == "i"
    assert rows[0].mag == 20.15
    assert rows[0].mag_error == 0.12


def test_upper_limit_reached_across_an_exposure_column() -> None:
    """SVOM/VT rules its header with pipes but lays the rows out by eye, so the
    limit sits a column away from the band it belongs to."""
    rows = parse_single_mags(
        "Mid time | Band | Exposure Time |  3-sigma upper limit\n"
        "1.1  hr    VT_B     50*50  sec       > 23.6 mag\n"
        "1.0  hr    VT_R     50*50  sec       > 23.5 mag\n"
    )
    assert [(r.filter, r.limiting_mag) for r in rows] == [
        ("VT_B", 23.6),
        ("VT_R", 23.5),
    ]
    assert all(r.mag is None for r in rows)


def test_a_band_letter_inside_a_word_is_not_a_limit() -> None:
    """ "no source in R down to > 21.3" states an R limit, not an i one."""
    rows = parse_single_mags("no source in R down to > 21.3")
    assert [(r.filter, r.limiting_mag) for r in rows] == [("R", 21.3)]


def test_a_limit_is_not_counted_twice() -> None:
    """The plain form is read by the direct pattern; the spaced one must not
    also claim it."""
    rows = parse_single_mags("The afterglow was not detected, r > 22.5 mag.")
    assert len([r for r in rows if r.limiting_mag == 22.5]) == 1


def test_a_url_query_string_is_not_photometry() -> None:
    """Cutout links carry "&w=15.0", a width in arcmin, which reads exactly like
    a magnitude once w is a filter."""
    rows = parse_single_mags(
        "Images at http://archive.stsci.edu/cgi-bin/dss_search?v=poss1_blue"
        "&h=15.0&w=15.0&f=gif are available. The OT is at w = 20.5 mag."
    )
    assert [(r.filter, r.mag) for r in rows] == [("w", 20.5)]


def test_hst_filter_written_in_lower_case_is_read_whole() -> None:
    """ "m_f125W" is one HST filter, not a bare W: reading it as unfiltered light
    would post a 1.25 um measurement as optical."""
    rows = parse_single_mags("Source C has an estimated m_f125W ~ 26.8 AB mag.")
    assert [r.filter for r in rows] == ["F125W"]
    assert infer_bandpass("F125W") == "f125w"


def test_master_white_light_is_the_open_response() -> None:
    assert infer_bandpass("W") == "ps1::open"


def test_single_mag_populates_bandpass() -> None:
    rows = parse_single_mags("The OT is at r = 18.42 ± 0.05 mag.")
    r_rows = [p for p in rows if p.filter == "r"]
    assert r_rows and r_rows[0].bandpass == "sdssr"
    # Raw filter token always retained.
    assert r_rows[0].filter == "r"


def test_table_rows_populate_bandpass() -> None:
    text = """
Date          Filter   Mag      Err
2020-01-01    r        18.42    0.05
2020-01-02    g        19.10    0.07
""".strip()
    rows = parse_mag_table(text)
    by_filter = {p.filter: p.bandpass for p in rows}
    assert by_filter == {"r": "sdssr", "g": "sdssg"}


# ---- space-separated detection (fixed-width tables / terse prose; GRB 260604C flurry) ----


def test_spaced_detection_with_cousins_filter() -> None:
    """The seed-circular row format: 'Rc  23.08 +/- 0.18' (no '=', Cousins R)."""
    rows = parse_single_mags("2026.06.08 20:01:14 4.01102 12*300 Rc     23.08 +/- 0.18  23.8")
    det = [p for p in rows if p.mag == 23.08]
    assert det, "the space-separated detection should be recovered"
    p = det[0]
    assert p.filter == "R" and p.mag_error == 0.18
    assert p.bandpass == "bessellr" and p.mag_system == "Vega"
    assert p.is_detection is True


def test_spaced_detection_unicode_pm() -> None:
    rows = parse_single_mags("r 19.5 ± 0.05 in good conditions")
    assert any(p.filter == "r" and p.mag == 19.5 and p.mag_error == 0.05 for p in rows)


def test_spaced_detection_requires_error_term() -> None:
    """No +/- after the mag -> not a detection (precision guard)."""
    assert parse_single_mags("We obtained 12 x 300 sec images of the field.") == []
    assert not any(p.mag == 300 for p in parse_single_mags("exposure r 300 sec"))


def test_spaced_form_does_not_double_count_equals_form() -> None:
    """'r = 18.42 ± 0.05' is matched once, not by both the '=' and spaced forms."""
    rows = [p for p in parse_single_mags("r = 18.42 ± 0.05") if p.mag == 18.42]
    assert len(rows) == 1


def test_spaced_detection_rejects_redshift_as_z_mag() -> None:
    """'z 0.215 +/- 0.001' is a redshift, not a Sloan-z mag (z<10 guard)."""
    assert not any(p.filter == "z" for p in parse_single_mags("z 0.215 +/- 0.001"))


def test_slashed_plus_minus_error_is_parsed() -> None:
    """'g = 19.69 +/- 0.04' — the +/- error form must populate mag_error (GCN 44834)."""
    from circex.extract.regex.mag_table import parse_single_mags

    rows = parse_single_mags("We detected the counterpart at g = 19.69 +/- 0.04.")
    assert len(rows) == 1
    assert rows[0].mag == 19.69
    assert rows[0].mag_error == 0.04


def test_excludes_nearby_galaxy_photometry() -> None:
    """A nearby galaxy's magnitudes must NOT be extracted as transient photometry (GCN 44834)."""
    from circex.extract.regex.mag_table import parse_single_mags

    text = (
        "The counterpart is at r = 19.56 +/- 0.03. We also notice a red galaxy with "
        "g = 21.69 +/- 0.02, r = 20.15 +/- 0.01, z = 19.10 +/- 0.01 at 18.9 arcsec offset."
    )
    rows = parse_single_mags(text)
    mags = sorted(p.mag for p in rows if p.mag is not None)
    assert mags == [19.56]  # only the transient's r-band, none of the galaxy's


def test_reference_star_photometry_excluded() -> None:
    from circex.extract.regex.mag_table import parse_single_mags

    rows = parse_single_mags("OT at R = 20.1 +/- 0.1. The comparison star has R = 15.3 +/- 0.02.")
    assert sorted(p.mag for p in rows if p.mag is not None) == [20.1]


def test_46410_stars_calibrated_against_leave_the_transients_magnitude() -> None:
    """The reference stars of a calibration carry no magnitude in that sentence."""
    text = (
        "Using the Kinder pipeline, with image subtraction performed using archival images "
        "from the DESI Legacy Imaging Surveys as templates and photometric calibration "
        "against SkyMapper reference stars, we measure an AB magnitude of r = 20.14 +/- 0.16."
    )
    assert [(p.filter, p.mag) for p in parse_single_mags(text)] == [("r", 20.14)]


def test_9610_one_named_reference_star_keeps_its_magnitude_out() -> None:
    text = (
        "The photometry is based on reference star USNO-B1.0 1144-0210607 (J2000) 14 09 58.32 "
        "+24 27 35.6), assuming R=16.46."
    )
    assert parse_single_mags(text) == []


def test_43615_the_i_of_ie_is_not_the_i_band() -> None:
    """Only the H limit the abbreviation leads up to is a row."""
    text = (
        "No new sources are detected inside the EP-FXT error circle in the subtraction, down "
        "to the limit of the least deep image, i.e. upper limiting AB magnitude of H > 23.3 "
        "(calibrated using nearby stars from the 2MASS catalog)."
    )
    assert [(p.filter, p.limiting_mag) for p in parse_single_mags(text)] == [("H", 23.3)]


@pytest.mark.parametrize(
    "text",
    [
        # GCN 39639: a colour, not an r-band limit.
        "AT2025dws is red (g−r>0.4 mag) and is coincident with a faint source.",
        # GCN 42004.
        "according to the g- and r-band dropouts with g-r > 0.68 mag and r-i ~ 1.45 mag.",
    ],
)
def test_a_colour_index_is_no_magnitude(text: str) -> None:
    assert parse_single_mags(text) == []


def test_44653_r_subscript_c_is_cousins_r_not_clear() -> None:
    rows = parse_single_mags(
        "In single images the detection limit gradually improved from R_C > 17.1 in the "
        "first frame."
    )
    assert [(p.filter, p.limiting_mag, p.bandpass) for p in rows] == [("R", 17.1, "bessellr")]


def test_44530_a_spaced_plus_minus_still_gives_the_error() -> None:
    """Without its error the detection was skipped and the galaxy's values posted instead."""
    rows = parse_single_mags(
        "The preliminary unsubtracted magnitudes derived for that source are:\n\n"
        "r = 21.32 + /- 0.03,\n\nz = 20.23 + /- 0.03.\n"
    )
    assert [(p.filter, p.mag, p.mag_error) for p in rows] == [
        ("r", 21.32, 0.03),
        ("z", 20.23, 0.03),
    ]


def test_46087_cited_limits_give_way_to_the_circulars_own() -> None:
    text = (
        "We obtained three 300-s exposures in the clear C band, for a total exposure time of "
        "900 s.\n\nThe representative 5-sigma point-source limiting magnitude measured from "
        "blank-sky apertures on the observed stack is 20.13 mag in the clear band.\n\n"
        "NOT reported 5-sigma limits of r > 23.9 and z > 21.5 mag (Zhu et al., GCN 45882), and "
        "SVOM/VT reported 3-sigma limits of VT_B > 23.4 and VT_R > 23.1 mag (Ma et al., GCN "
        "45884)."
    )
    assert [(p.bandpass, p.limiting_mag) for p in parse_single_mags(text)] == [("ps1::open", 20.13)]


def test_42751_the_archival_host_magnitude_is_not_the_transients() -> None:
    text = (
        "In the NOT image, we measure an AB magnitude of r = 20.52+/-0.04, calibrated against "
        "the Pan-STARRS catalog and not corrected for Galactic extinction. At this location, "
        "a source can be marginally seen in the deeper Legacy Source images, with an AB "
        "magnitude of r = 24.18 +/- 0.26."
    )
    assert [p.mag for p in parse_single_mags(text)] == [20.52]


# ---- pipe-delimited (markdown) tables ----


def test_pipe_table_relative_time_with_trigger() -> None:
    """'| Tmid-TGRB (hrs) | Filter | Magnitude |' resolves rows against T0 (GCN 44835)."""
    from datetime import UTC, datetime

    from circex.extract.regex.mag_table import parse_pipe_table_with_spans

    text = (
        "| Tmid-TGRB (hrs) | Filter    | Magnitude      |\n"
        "| --------------- | --------- | -------------- |\n"
        "| 1.47            | Rc (Vega) | 17.43 +/- 0.03 |\n"
        "| 3.17            | r (AB)    | 18.41 +/- 0.05 |\n"
    )
    t0 = datetime(2026, 6, 4, 20, 20, tzinfo=UTC)
    rows = [r for r, _ in parse_pipe_table_with_spans(text, t0)]
    assert len(rows) == 2
    assert rows[0].bandpass == "bessellr" and rows[0].mag == 17.43 and rows[0].mag_error == 0.03
    assert rows[0].obs_mjd is not None
    assert rows[1].bandpass == "sdssr"


def test_pipe_table_two_column_with_limit() -> None:
    """'Filter | Mag (AB)' (single pipe) with '(Magnitude limit: X)' (GCN 44857)."""
    from circex.extract.regex.mag_table import parse_pipe_table_with_spans

    text = (
        "Filter | Mag (AB)\n"
        "     g | 22.0938 ± 0.0008 (Magnitude limit: 24.6925)\n"
        "     r | 21.7162 ± 0.0005 (Magnitude limit: 23.9245)\n"
    )
    rows = [r for r, _ in parse_pipe_table_with_spans(text)]
    assert len(rows) == 2
    assert rows[0].filter == "g" and rows[0].bandpass == "sdssg"
    assert rows[0].mag == 22.0938 and rows[0].limiting_mag == 24.6925
    assert rows[0].obs_mjd is None  # time is in prose, resolved separately


def test_pipe_table_absolute_time_column() -> None:
    from circex.extract.regex.mag_table import parse_pipe_table_with_spans

    text = (
        "| mid-time(UT)        | Filter | ABmag        |\n"
        "| 2026-06-04 23:46:15 | r      | 18.45 ± 0.04 |\n"
    )
    rows = [r for r, _ in parse_pipe_table_with_spans(text)]
    assert len(rows) == 1 and rows[0].mag == 18.45 and rows[0].obs_mjd is not None


def test_pipe_table_unmappable_filter_skipped() -> None:
    """Clear/unfiltered rows (no canonical bandpass) are not emitted."""
    from circex.extract.regex.mag_table import parse_pipe_table_with_spans

    text = "| Tmid-T0 (h) | Mag (AB) |\n| 0.33 | 16.42 +/- 0.02 |\n"
    assert parse_pipe_table_with_spans(text) == []  # no filter column -> nothing postable


# ---- fixed-width SAO-RAS / IKI template ----


def test_fixed_width_saoras_template_plus_minus() -> None:
    """'2026.06.08 20:01:14 ... Rc 23.08 +/- 0.18 23.8' (GCN 44877): dotted date, +/-, UL."""
    from circex.extract.regex.mag_table import parse_fixed_width_table_with_spans

    text = (
        "Date       UTstart  t-T0    Exp.   Filter Mag +/- Err.    UL\n"
        "                    (mid,d) (n*s)                         (3-sigma)\n"
        "2026.06.08 20:01:14 4.01102 12*300 Rc     23.08 +/- 0.18  23.8\n"
    )
    rows = [r for r, _ in parse_fixed_width_table_with_spans(text)]
    assert len(rows) == 1
    r = rows[0]
    assert r.bandpass == "bessellr" and r.mag == 23.08 and r.mag_error == 0.18
    assert r.limiting_mag == 23.8
    assert r.obs_mjd is not None and abs(r.obs_mjd - 61199.834) < 0.01


def test_fixed_width_space_separated_err_and_dash_date() -> None:
    """'2026-06-05 21:31:13 ... R 21.35 0.14 22.4' (GCN 44858): dash date, no +/-, 2 rows."""
    from circex.extract.regex.mag_table import parse_fixed_width_table_with_spans

    text = (
        "Date       UTstart  t-T0    Exp.   Filter Mag    Err.    UL\n"
        "                    (mid,d) (n*s)                      (3-sigma)\n"
        "2026-06-05 21:31:13 1.07291 26x150 R      21.35  0.14   22.4\n"
        "2026-06-06 20:09:21 2.03341 46x150 R      21.53  0.19   22.3\n"
    )
    rows = [r for r, _ in parse_fixed_width_table_with_spans(text)]
    assert len(rows) == 2
    assert rows[0].mag == 21.35 and rows[0].mag_error == 0.14 and rows[0].limiting_mag == 22.4
    assert rows[1].mag == 21.53 and rows[1].obs_mjd is not None


def test_fixed_width_ignores_loose_generic_table() -> None:
    """A loose table (no exp/utstart header, minute-precision time) is left to parse_mag_table."""
    from circex.extract.regex.mag_table import parse_fixed_width_table_with_spans

    text = "Date              Filter  Mag     Err\n2024-01-02 04:30  r       20.42   0.05\n"
    assert parse_fixed_width_table_with_spans(text) == []


# ---- ZTF/GROWTH boxed candidate table (GCN 45198 template) ----

_ZTF_TABLE = """\
We are left with the following high-significance transient candidate by our
pipeline, lying within the 90.0% localization of the skymap.

+--------------------------------------------------------------------------------+
| ZTF Name     | IAU Name  | RA (deg)    | DEC (deg)   | Filter | Mag   | MagErr |
+--------------------------------------------------------------------------------+
| ZTF26abjbxfs |  AT 2026vts  | 191.3022538 | +30.5970446 | r      | 19.78 | 0.07   |
+--------------------------------------------------------------------------------+
"""


def test_pipe_table_reads_boxed_ztf_template() -> None:
    """+---+ frame lines must not end the row scan; MagErr is its own column."""
    from circex.extract.regex.mag_table import parse_pipe_table_with_spans

    rows = parse_pipe_table_with_spans(_ZTF_TABLE)
    assert len(rows) == 1
    row, span = rows[0]
    assert row.filter == "r"
    assert row.mag == 19.78
    assert row.mag_error == 0.07  # from the MagErr column, not the Mag cell
    assert "ZTF26abjbxfs" in span.snippet


def test_pipe_candidate_extracts_names_and_decimal_coords() -> None:
    from circex.extract.regex.mag_table import parse_pipe_candidate_with_span

    hit = parse_pipe_candidate_with_span(_ZTF_TABLE)
    assert hit is not None
    names, ra, dec, span = hit
    # IAU designation first: it is the name SkyPortal keys the source on, and
    # the survey's internal one is the alias
    assert names == ["AT 2026vts", "ZTF26abjbxfs"]
    assert ra == 191.3022538
    assert dec == 30.5970446
    assert "191.3022538" in span.snippet


def test_pipe_candidate_refuses_multi_row_survey_lists() -> None:
    """Two candidates = a survey product, not a claimed counterpart (spec rule)."""
    from circex.extract.regex.mag_table import parse_pipe_candidate_with_span

    multi = (
        _ZTF_TABLE.replace(
            "+--------------------------------------------------------------------------------+\n",
            "",
        )
        + "| ZTF26xxyyzzq |  AT 2026abc  | 12.5000000 | -4.1000000 | g      | 20.10 | 0.10   |\n"
    )
    assert parse_pipe_candidate_with_span(multi) is None


def test_pipe_candidate_refuses_a_region_centre() -> None:
    """GCN 42019: an IPN annulus 113 degrees in radius placed GRB 250926A at its centre."""
    from circex.extract.regex.mag_table import parse_pipe_candidate_with_span

    annulus = (
        "| Annulus Center RA (J2000, deg) | Annulus Center Dec (J2000, deg) "
        "| Annulus Radius (deg) |\n"
        "| ------------------------------ | ------------------------------- "
        "| -------------------- |\n"
        "| 356.91                         | 27.35                           "
        "| 113 +11/-10          |\n"
    )
    assert parse_pipe_candidate_with_span(annulus) is None


@pytest.mark.parametrize(
    ("text", "expected_filter", "expected_bandpass"),
    [
        # Swift/UVOT names its filters in lower case.
        ("uvw1 = 19.2 +/- 0.1", "uvw1", "uvot::uvw1"),
        ("white = 18.4 +/- 0.1", "white", "uvot::white"),
        # sncosmo registers the bare HST name for these.
        ("F555W = 24.43 +/- 0.05", "F555W", "f555w"),
        ("F850LP = 22.51 +/- 0.06", "F850LP", "f850lp"),
        # F814W is ambiguous between ACS and WFC3/UVIS, so the row keeps no
        # bandpass rather than asserting an instrument the circular did not.
        ("F814W = 22.79 +/- 0.03", "F814W", None),
    ],
)
def test_mission_filters_are_read(
    text: str, expected_filter: str, expected_bandpass: str | None
) -> None:
    rows = [row for row, _ in parse_single_mags_with_spans(text)]
    assert rows
    assert rows[0].filter == expected_filter
    assert rows[0].bandpass == expected_bandpass


def test_johnson_filters_still_read():
    # The shared filter token must not regress the letters it started with.
    rows = [row for row, _ in parse_single_mags_with_spans("R = 20.1 +/- 0.2")]
    assert rows[0].filter == "R"
    assert rows[0].bandpass == "bessellr"


def test_header_punctuation_does_not_hide_a_column():
    # "mag." with its trailing period is still the magnitude column.
    table = (
        "Tel.      Date (UT)   exp    filter  mag.\n"
        "=========================================\n"
        "NOT-2.5m  Dec.12.22   900s     R    20.07\n"
        "NOT-2.5m  Dec.12.28   300s     B    21.41\n"
    )
    rows = parse_mag_table(table)
    assert [(r.filter, r.mag) for r in rows] == [("R", 20.07), ("B", 21.41)]


def test_a_rule_under_the_header_is_not_the_end_of_the_table():
    for rule in ("-----------------------------", "=============================", "____"):
        table = f"filter  mag\n{rule}\nR   20.07\nB   21.41\n"
        assert len(parse_mag_table(table)) == 2, rule


def test_svom_vt_filters_are_read():
    rows = [row for row, _ in parse_single_mags_with_spans("VT_B > 22.5 (5 sigma)")]
    assert rows[0].filter == "VT_B"
    assert rows[0].bandpass == "svomvtb"
    assert rows[0].limiting_mag == 22.5


def test_header_units_do_not_hide_a_column():
    """A header cell is named by its first word: "Mag. (AB)" is a magnitude column."""
    rows = parse_mag_table(
        "MJD (mid)         T_mid-T_0        Filter       Mag. (AB)\n"
        "61287.03369        12.2 h           g            > 22.37\n"
        "61287.04889        12.6 h           r         22.73 ± 0.26\n"
        "61287.06252        12.9 h           z            > 21.38\n"
    )
    assert [(r.filter, r.mag, r.mag_error, r.limiting_mag, r.obs_mjd) for r in rows] == [
        ("g", None, None, 22.37, 61287.03369),
        ("r", 22.73, 0.26, None, 61287.04889),
        ("z", None, None, 21.38, 61287.06252),
    ]


def test_an_error_column_is_not_a_second_magnitude_column():
    rows = parse_mag_table(
        "+T0 (hour)     Filter    Exp (sec)   Mag     Mag err     Limit\n"
        "11.141         Rc        3x300       17.4    0.1         20.0\n"
    )
    assert [(r.filter, r.mag, r.mag_error) for r in rows] == [("Rc", 17.4, 0.1)]


def test_the_first_column_carrying_a_role_owns_it():
    rows = parse_mag_table(
        "T_start  Exposure   Filter   Mag   Mag. Range (1-sigma)\n"
        " 153       200       V      19.6    19.1 - 20.3\n"
    )
    assert [(r.filter, r.mag) for r in rows] == [("V", 19.6)]


def test_primed_sloan_filters_are_read():
    """r' and its typographic form name the same band as r."""
    assert [(p.filter, p.mag, p.bandpass) for p in parse_single_mags("r’ = 23.0 +/- 0.2")] == [
        ("r", 23.0, "sdssr")
    ]
    assert [(p.filter, p.limiting_mag) for p in parse_single_mags("g' > 22.4")] == [("g", 22.4)]


def test_a_cousins_band_keeps_its_name():
    assert [(p.filter, p.bandpass) for p in parse_single_mags("Rc = 20.1 +/- 0.1")] == [
        ("Rc", "bessellr")
    ]


def test_an_error_written_without_a_slash_is_read():
    assert [(p.mag, p.mag_error) for p in parse_single_mags("r = 22.88 +- 0.16 (AB)")] == [
        (22.88, 0.16)
    ]


def test_a_stated_system_beats_the_filter_convention():
    """NIR is Vega by convention, but "J = 19.07 mag (AB)" says otherwise."""
    assert stated_mag_system("J = 19.07 mag (AB)") == "AB"
    assert stated_mag_system("The photometry is in the AB magnitude system") == "AB"
    assert stated_mag_system("preliminary photometry (Vega)") == "Vega"
    assert stated_mag_system("no system is named here") is None
    # A circular quoting both cannot be resolved per row, so it defers.
    assert stated_mag_system("g (AB) and J (Vega)") is None


def test_an_upper_limit_written_as_an_equality():
    rows = parse_single_mags("We obtain the following 5-sigma upper limit: J = 19.07 mag (AB).")
    assert [(p.filter, p.mag, p.limiting_mag, p.limiting_mag_sigma) for p in rows] == [
        ("J", None, 19.07, 5.0)
    ]


def test_a_limit_in_an_earlier_sentence_leaves_a_detection_alone():
    rows = parse_single_mags("The limiting magnitude was 21.5. The source is at R = 20.1 +/- 0.1.")
    assert [(p.filter, p.mag, p.limiting_mag) for p in rows] == [("R", 20.1, None)]


def test_a_limit_stated_without_a_filter_beside_it_takes_the_band_from_context():
    """GCN 45536: the band is named a sentence earlier than the depth."""
    text = (
        "We obtained 3*60s frames in R-band, starting at 13:09:25 UT on 2026-09-09. "
        "No uncatalogued source was detected down to 3-sigma upper limit of about "
        "20.6 mag."
    )
    (row,) = parse_single_mags(text)
    assert row.filter == "R"
    assert row.limiting_mag == 20.6
    assert row.limiting_mag_sigma == 3.0
    assert row.is_detection is False


def test_a_bare_limit_without_a_band_anywhere_is_not_invented():
    text = "No source was detected down to a 3-sigma upper limit of about 20.6 mag."
    assert parse_single_mags(text) == []


def test_a_limit_in_flux_units_is_not_read_as_a_magnitude():
    """The same phrasing carries X-ray limits, which are not magnitudes."""
    for units in ("0.1 ph/cm2", "0.04 counts/s", "3.2e-13 erg/cm2/s"):
        text = f"We observed in R-band. In that interval the 3-sigma upper limit is {units}."
        assert parse_single_mags(text) == [], units


def test_a_confidence_limit_does_not_invent_a_sigma():
    text = (
        "Using the U filter, no new source was found down to a 90%-confidence "
        "upper limit of about 20.0 mag."
    )
    (row,) = parse_single_mags(text)
    assert row.limiting_mag == 20.0
    assert row.limiting_mag_sigma is None


def test_a_pipe_table_states_a_limit_as_an_inequality():
    """GCN 45545: VLT limits written "> 24.3" in the magnitude column."""
    from datetime import datetime

    from circex.extract.regex.mag_table import parse_pipe_table_with_spans

    body = (
        "| Band | Mid time (UT) | T-T0 (hr) | Exposure time (min) | Instrument | Magnitude (AB) |\n"
        "| - | -------------- | ------ | -- | ---------- | ------ |\n"
        "| z | 2026 Sep 10.21 | 17.65  | 20 | VLT/FORS2  | > 24.3 |\n"
        "| J | 2026 Sep 10.20 | 17.56  |  8 | VLT/HAWK-I | > 23.6 |\n"
    )
    rows = [
        p
        for p, _ in parse_pipe_table_with_spans(
            body, trigger_time=datetime(2026, 9, 9, 11, 17, 46, tzinfo=UTC)
        )
    ]
    assert [r.filter for r in rows] == ["z", "J"]
    assert [r.limiting_mag for r in rows] == [24.3, 23.6]
    assert all(r.is_detection is False for r in rows)
    assert all(r.mag is None for r in rows)


def test_a_pipe_table_column_headed_as_a_limit_holds_limits():
    """GCN 45860: Xinglong limits in an "Upper limit mag" column."""
    from circex.extract.regex.mag_table import parse_pipe_table_with_spans

    body = (
        "We obtained g-band frames.\n"
        "Obs. No. |    Start Time (UTC) |  End Time (UTC)     |Upper limit mag| Telescope\n"
        "   1     | 2026-10-07 15:27:53 | 2026-10-07 15:43:05 | 20.66 | Xinglong 0.8-m\n"
    )
    (row,) = [p for p, _ in parse_pipe_table_with_spans(body)]
    assert row.mag is None
    assert row.limiting_mag == 20.66


def test_a_pipe_table_telescope_name_column_is_not_the_object():
    """GCN 45877: a "Telescope Name" column read as each row's object."""
    from circex.extract.regex.mag_table import parse_pipe_table_with_spans

    body = (
        "Obs. No. | Time (UTC) | Exposure Time (s) | Filter | Apparent mag (AB) | Telescope Name\n"
        "  1 | 2026-10-08T15:14:46 | 3x300 s | g | 18.49 ± 0.04 | 2.16-m telescope\n"
    )
    (row,) = [p for p, _ in parse_pipe_table_with_spans(body)]
    assert row.object_name is None
    assert row.mag == 18.49


def test_a_pipe_magnitude_is_still_read_as_a_detection():
    from circex.extract.regex.mag_table import parse_pipe_table_with_spans

    body = (
        "| Band | Mid time (UT) | Magnitude |\n"
        "| - | - | - |\n"
        "| r | 2026 Sep 10.21 | 19.78 +/- 0.05 |\n"
    )
    (row,) = [p for p, _ in parse_pipe_table_with_spans(body)]
    assert row.mag == 19.78 and row.mag_error == 0.05
    assert row.limiting_mag is None


def test_uppercase_Y_is_the_nir_band_and_lowercase_y_the_optical_one():
    """Case is the only thing separating HAWK-I Y from PS1 y."""
    from circex.extract.regex.mag_table import infer_bandpass, infer_mag_system

    assert infer_bandpass("Y") == "ps1::y"
    assert infer_bandpass("y") == "ps1::y"
    assert infer_mag_system("Y") == "Vega"
    assert infer_mag_system("y") == "AB"


def test_a_band_naming_its_magnitude_from_in_front_is_read():
    """ "an r'-band magnitude of 22.1 +/- 0.1": the band qualifies, not sits beside."""
    from circex.extract.regex.mag_table import parse_single_mags

    (row,) = parse_single_mags(
        "We estimate a preliminary r'-band magnitude of 22.1 +/- 0.1 calibrated against GROND."
    )
    assert (row.filter, row.mag, row.mag_error) == ("r", 22.1, 0.1)
    assert row.is_detection is True


def test_band_prose_reads_brightness_and_an_approximate_value():
    from circex.extract.regex.mag_table import parse_single_mags

    rows = parse_single_mags(
        "The afterglow had an R-band brightness of 20.08 mag. "
        "The i-band magnitude is about 21.8 mag."
    )
    assert [(r.filter, r.mag) for r in rows] == [("R", 20.08), ("i", 21.8)]


def test_band_prose_under_a_limit_clause_is_a_non_detection():
    """GCN 20714: "The upper limit of the measured g-band magnitudes is 20.5"."""
    from circex.extract.regex.mag_table import parse_single_mags

    (row,) = parse_single_mags(
        "The upper limit of the measured g-band magnitudes is 20.5 (AB mag, 3sigma)."
    )
    assert row.limiting_mag == 20.5 and row.mag is None
    assert row.is_detection is False


def test_down_to_a_limit_makes_the_value_a_non_detection():
    """GCN 19270: "did not detect any source ... down to a limit of R~23.3 mag"."""
    from circex.extract.regex.mag_table import parse_single_mags

    (row,) = parse_single_mags(
        "We did not detect any source at the afterglow position down to a limit of R~23.3 mag."
    )
    assert row.limiting_mag == 23.3 and row.mag is None
    assert row.is_detection is False


def test_a_bare_limit_word_still_does_not_demote_a_detection():
    """Only "down to a/the limit" counts; "limit" alone stays too loose."""
    from circex.extract.regex.mag_table import parse_single_mags

    (row,) = parse_single_mags(
        "The detector limit is not relevant here; we measure R = 19.40 +/- 0.05."
    )
    assert row.mag == 19.40 and row.limiting_mag is None


def test_a_limiting_mag_needs_no_trailing_mag_word():
    """GCN 45549: "with a limiting mag of ~20.5" -- the anchor names the unit."""
    from circex.extract.regex.mag_table import parse_single_mags

    (row,) = parse_single_mags(
        "We did not detect any new source in our clear coadd images with a "
        "limiting mag of ~20.5 at a mid time of 31.5 min after the burst."
    )
    assert row.filter == "clear"
    assert row.limiting_mag == 20.5 and row.is_detection is False


def test_an_unfiltered_token_is_its_own_band_context():
    from circex.extract.regex.mag_table import parse_single_mags

    (row,) = parse_single_mags(
        "We found no source in the combined unfiltered image down to a "
        "3 sigma limiting magnitude of 18.5."
    )
    assert row.filter == "unfiltered"
    assert (row.limiting_mag, row.limiting_mag_sigma) == (18.5, 3.0)


def test_a_bare_upper_limit_without_mag_is_still_not_a_magnitude():
    """An X-ray limit in counts/s must not become photometry."""
    from circex.extract.regex.mag_table import parse_single_mags

    assert parse_single_mags("In the R-band we place a 3-sigma upper limit of 12.5 counts/s.") == []


def test_a_candidate_table_attributes_each_row_to_its_own_object():
    """GCN 45552: GOTO lists two candidates, ruled and spaced, band stated in prose."""
    from circex.extract.regex.mag_table import parse_pipe_table_with_spans

    body = (
        "Observations consisted of 4x90s exposures in the GOTO L-band filter.\n\n"
        "+------------------------------------------------------------------+\n"
        "| Internal name | IAU name | RA (J2000) | Dec (J2000) | Discovery mag (AB) |\n"
        "+------------------------------------------------------------------+\n\n"
        "|    GOTO26jjj   |            | 264.309139 |  10.532956  | 20.28 +/- 0.18 |\n\n"
        "|    GOTO26jjg   | AT 2026abfp | 261.677596 |  2.050792  | 20.58 +/- 0.19 |\n\n"
        "+------------------------------------------------------------------+\n"
    )
    rows = [p for p, _ in parse_pipe_table_with_spans(body)]
    # the IAU designation names the object; the survey's internal one is an
    # alias, and stands in when no IAU name has been assigned yet
    assert [(r.object_name, r.mag) for r in rows] == [
        ("GOTO26jjj", 20.28),
        ("AT 2026abfp", 20.58),
    ]
    assert [r.object_aliases for r in rows] == [[], ["GOTO26jjg"]]
    assert [(r.ra, r.dec) for r in rows] == [
        (264.309139, 10.532956),
        (261.677596, 2.050792),
    ]
    # no sncosmo band for GOTO's wide L, so it is read but not crosswalked
    assert all(r.filter == "L" and r.bandpass is None for r in rows)


def test_a_row_whose_magnitude_column_is_misread_is_dropped():
    """A repeated filter/mag/error layout can misplace the mag; 0.08 is not one."""
    from circex.extract.regex.mag_table import parse_pipe_table_with_spans

    body = (
        "| Name | RA | DEC | Filter | Mag | Err |\n"
        "| DG19ftnb | 167.595543 | -4.358810 | r | 0.08 | 20.39 |\n"
    )
    assert parse_pipe_table_with_spans(body) == []


def test_a_sexagesimal_candidate_row_and_its_indented_second_epoch_are_read():
    """GCN 41406: GOTO writes its positions sexagesimal and leaves a later
    epoch's name and coordinates blank by indenting the row."""
    from circex.extract.regex.mag_table import parse_pipe_table_with_spans

    body = (
        "Name       | RA(J2000)   | Dec(J2000)   |  T-T0 (h) |  Filter | Mag (AB) \n"
        "GOTO25fzq  | 03:04:13.52 | -03:07:30.82 |    0.54   |  L      | 18.71 ± 0.14\n"
        "                                        |    1.67   |  L      | 19.49 ± 0.18\n"
    )
    rows = [p for p, _ in parse_pipe_table_with_spans(body)]
    assert [(r.object_name, r.filter, r.mag, r.mag_error) for r in rows] == [
        ("GOTO25fzq", "L", 18.71, 0.14),
        ("GOTO25fzq", "L", 19.49, 0.18),
    ]
    assert {(round(r.ra, 5), round(r.dec, 5)) for r in rows} == {(46.05633, -3.12523)}


def test_a_candidate_table_in_typeset_frames_is_read():
    """GCN 39639: ZTF's "+---+" frames arrive as "±–––-+" and ended the table
    before its one row, leaving AT2025dws with no position."""
    from circex.extract.regex.mag_table import parse_pipe_table_with_spans

    body = (
        "we identified the following candidate optical afterglow:\n\n"
        "±–––––––––––––––––––––––––––––––––––––––-+\n"
        "| ZTF Name | IAU Name | RA (deg) | DEC (deg) | Filter | Mag | MagErr |\n"
        "±–––––––––––––––––––––––––––––––––––––––-+\n"
        "| ZTF25aaitvjt | AT2025dws | 210.801761 | -8.502842 | r | 18.48| 0.107 |\n"
        "±–––––––––––––––––––––––––––––––––––––––-+\n"
    )
    (row,) = [p for p, _ in parse_pipe_table_with_spans(body)]
    assert (row.object_name, row.object_aliases) == ("AT2025dws", ["ZTF25aaitvjt"])
    assert (row.ra, row.dec) == (210.801761, -8.502842)
    assert (row.filter, row.mag, row.mag_error) == ("r", 18.48, 0.107)


def test_a_candidate_tables_filt_column_gives_each_row_its_band():
    """GCN 42677: ZTF heads its per-row band "Filt"; unread, all eight rows took
    the r the prose names, six of them g-band."""
    from circex.extract.regex.mag_table import parse_pipe_table_with_spans

    body = (
        "Candidates were observed in the g- and r-band.\n\n"
        "| ZTF Name      | RA (deg)   | DEC (deg) | MJD      | Filt | Mag   | MagErr |\n"
        "| ------------- | ---------- | --------- | -------- | ---- | ----- | ------ |\n"
        "| ZTF25aceekrn* | 180.101460 | 49.047764 | 60992.43 | g    | 21.04 | 0.22   |\n"
        "| ZTF25aceemla  | 185.395940 | 56.586290 | 60992.46 | r    | 21.25 | 0.23   |\n"
    )
    rows = [p for p, _ in parse_pipe_table_with_spans(body)]
    # the footnote mark is not part of the name
    assert [(r.object_name, r.filter, r.bandpass, r.mag) for r in rows] == [
        ("ZTF25aceekrn", "g", "sdssg", 21.04),
        ("ZTF25aceemla", "r", "sdssr", 21.25),
    ]


def test_a_master_log_headed_filt_stays_unread():
    """MASTER heads its logs "Filt." too, but they list a limit per field tiled
    across the error box (GCN 39316), not measurements of the transient."""
    from circex.extract.regex.mag_table import parse_pipe_table_with_spans

    body = (
        "We obtain a following upper limits.\n\n"
        "Tmid-T0  |      Date Time      |          Site       |             Coord (J2000)"
        "          |Filt.| Expt. | Limit| Comment\n"
        "  143466 | 2025-02-13 23:34:42 |   MASTER-Kislovodsk | (07h 38m 18.21s , +60d 29m 46.9s)"
        " |   C |    60 | 15.6 |        \n"
    )
    assert parse_pipe_table_with_spans(body) == []


def test_each_band_column_gives_its_own_rows():
    """GCN 42867: KMTNet's "R (AB mag) | I (AB mag)" read as one magnitude column
    posted each candidate's I value as its R."""
    from circex.extract.regex.mag_table import parse_pipe_table_with_spans

    body = (
        "Name | RA (deg) | Dec (deg) | R (AB mag) | I (AB mag) | Date-Obs (UTC) | Redshift\n"
        "-----|----------|-----------|------------|------------|-------------------|---------\n"
        "AT2025aebs   | 354.16948 | -33.01666 | 20.42 ± 0.05 | 20.66 ± 0.07 "
        "| 2025-11-16T12:24:50 | 0.1642\n"
        "AT2025adbw   | 3.31215   | -36.40843 | 19.07 ± 0.02 | —            "
        "| 2025-11-14T14:23:37 | —\n"
    )
    rows = [p for p, _ in parse_pipe_table_with_spans(body)]
    assert [(r.object_name, r.filter, r.bandpass, r.mag, r.mag_system) for r in rows] == [
        ("AT2025aebs", "R", "bessellr", 20.42, "AB"),
        ("AT2025aebs", "I", "besselli", 20.66, "AB"),
        ("AT2025adbw", "R", "bessellr", 19.07, "AB"),
    ]
    assert rows[0].ra == 354.16948 and rows[2].ra == 3.31215


def test_a_capitalised_band_header_naming_g_or_z_is_sloan():
    """GCN 39934: DECam's "MAG_R | MAG_R_ERR | MAG_I | ..." names Sloan bands in
    capitals, and each band has its own error column."""
    from circex.extract.regex.mag_table import parse_pipe_table_with_spans

    body = (
        "| TYPE | ID | ATNAME | RA | DEC | MAG_R | MAG_R_ERR | MAG_I | MAG_I_ERR | MAG_Z "
        "| MAG_Z_ERR |\n"
        "| -------- | ------- | --------- | ---------- | ---------- | ----- | ---- | ----- "
        "| ---- | ----- | ---- |\n"
        "| SN_LIKE | 2290892 | AT2025gei | 143.636743 | 9.980209 | N/A | N/A | 20.59 | 0.03 "
        "| N/A | N/A |\n"
        "| AGN_LIKE | 2290036 | AT2025gek | 145.199481 | 10.828527 | 20.77 | 0.04 | 20.62 "
        "| 0.03 | 20.69 | 0.1 |\n"
    )
    rows = [p for p, _ in parse_pipe_table_with_spans(body)]
    assert [(r.object_name, r.filter, r.mag, r.mag_error) for r in rows] == [
        ("AT2025gei", "i", 20.59, 0.03),
        ("AT2025gek", "r", 20.77, 0.04),
        ("AT2025gek", "i", 20.62, 0.03),
        ("AT2025gek", "z", 20.69, 0.1),
    ]
    assert rows[0].object_aliases == ["2290892"]


def test_a_candidate_whose_tns_name_is_n_a_is_named_by_its_survey_id():
    """GCN 39992: DECam's ATNAME is "N/A" for a candidate not yet on TNS. Read
    as a name, it put 13 different candidates on one "N/A" light curve."""
    from circex.extract.regex.mag_table import (
        parse_pipe_table_with_spans,
        parse_table_positions_with_spans,
    )

    body = (
        "| TYPE | ID | ATNAME | RA | DEC | MAG_R | MAG_R_ERR | MAG_I | MAG_I_ERR | MAG_Z "
        "| MAG_Z_ERR |\n"
        "| -------- | ------- | --------- | ---------- | ---------- | ----- | ---- | ----- "
        "| ---- | ----- | ---- |\n"
        "| AGN_LIKE | 2291223 | N/A | 146.389563 | 13.131801 | 20.56 | 0.02 | 20.64 | 0.04 "
        "| 20.52 | 0.05 |\n"
        "| AGN_LIKE | 2292003 | N/A | 144.007084 | 9.336975 | 21.18 | 0.03 | 21.16 | 0.05 "
        "| 21.6 | 0.11 |\n"
        "| SN_LIKE | 2292854 | AT2025ggw | 142.67125 | 6.637349 | N/A  | N/A  | 20.75 | 0.04 "
        "| 20.72 | 0.06 |\n"
    )
    rows = [p for p, _ in parse_pipe_table_with_spans(body)]
    assert [(r.object_name, r.object_aliases, r.filter) for r in rows] == [
        ("2291223", [], "r"),
        ("2291223", [], "i"),
        ("2291223", [], "z"),
        ("2292003", [], "r"),
        ("2292003", [], "i"),
        ("2292003", [], "z"),
        ("AT2025ggw", ["2292854"], "i"),
        ("AT2025ggw", ["2292854"], "z"),
    ]
    assert [names for names, *_ in parse_table_positions_with_spans(body)] == [
        ["2291223"],
        ["2292003"],
        ["AT2025ggw", "2292854"],
    ]


# GCN 46441, the Legacy Survey galaxies near its TESS transient.
_GCN_46441_GALAXIES = (
    "While we cannot rule out a stellar flare, we disfavour it based on the lack of stellar "
    "source in Legacy Survey DR11 (LSDR11; Dey et al., 2019) within 21 arcseconds (the TESS "
    "pixel scale) of the transient position.  Additionally, below, we find two nearby "
    "extended objects in LSDR11:\n\n"
    '| Separation (") | Type | Mag g        | Mag r        | Mag i        | Mag z        '
    "| photo_z       | p_cc   \n"
    "| -------------- | ---- | ------------ | ------------ | ------------ | ------------ "
    "| ------------- |------------- |\n"
    "| 3.69           | DEV  | 24.21 ± 0.21 | 23.08 ± 0.12 | 21.95 ± 0.06 | 21.28 ± 0.05 "
    "| 0.841 ± 0.208 |0.13|\n"
    "| 4.43           | REX  | 23.38 ± 0.08 | 22.32 ± 0.05 | 21.86 ± 0.04 | 21.74 ± 0.06 "
    "| 0.501 ± 0.134 |0.10|\n\n"
    "where p_cc is the probability of chance coincidence of each galaxy with the transient "
    "(Bloom et al., 2002) and type is LSDR11's morphological classification.\n"
)


def test_a_table_of_catalogued_galaxies_is_not_photometry():
    """GCN 46441: the two galaxies' g, r, i and z were read as eight magnitudes
    of the transient, timed at its TESS detection."""
    from circex.extract.regex.mag_table import catalogue_table_spans, parse_pipe_table_with_spans

    assert parse_pipe_table_with_spans(_GCN_46441_GALAXIES) == []
    ((start, end),) = catalogue_table_spans(_GCN_46441_GALAXIES)
    table = _GCN_46441_GALAXIES[start:end]
    assert table.startswith("| Separation") and "21.74 ± 0.06" in table
    assert "where p_cc" not in table


def test_an_untimed_band_table_naming_no_candidate_is_not_photometry():
    from circex.extract.regex.mag_table import parse_pipe_table_with_spans

    body = "| Type | Mag g | Mag r |\n| --- | --- | --- |\n| DEV | 24.21 ± 0.21 | 23.08 ± 0.12 |\n"
    assert parse_pipe_table_with_spans(body) == []


def test_a_galaxy_table_no_longer_displaces_the_circulars_own_limit():
    """GCN 46441's table in a Swift GRB's circular: read first, the galaxies'
    magnitudes displaced the limit the circular states in prose."""
    from circex.extract.protocol import Circular
    from circex.extract.regex import RegexExtractor

    body = (
        "We observed the field of the Swift GRB 261026C with the 2m telescope starting at "
        "2026-10-26 07:28 UTC. The Swift/XRT enhanced position is RA, Dec = 63.81375, -6.47389 "
        "(J2000) with an uncertainty of 2.5 arcsec (Goad et al., GCN 46400).\n\n"
        "No new source is detected within the XRT error circle down to r > 22.5 mag. Below, we "
        "list the two nearby extended objects in the Legacy Survey DR11:\n\n"
        + _GCN_46441_GALAXIES.split("LSDR11:\n\n", 1)[1]
    )
    extraction = RegexExtractor().extract(Circular(circular_id=1, subject="GRB 261026C", body=body))
    assert [(r.filter, r.mag, r.limiting_mag) for r in extraction.photometry] == [("r", None, 22.5)]


def test_a_table_of_candidates_hosts_is_not_their_photometry():
    """GCN 27227 tabulates each DESGW candidate's host, "HOST SEP | HOST MAG_i",
    and desgw-200224-i took its host's i = 21.47 at the host's position."""
    from circex.extract.regex.mag_table import parse_pipe_table_with_spans

    body = (
        "We took 90 second i band exposures and repeated coverage of the area a second time to "
        "rule out moving objects. The candidates from our first night of observations are "
        "tabulated below:\n\n\n"
        "TNS ID  | DESGW NAME    | RA |   DEC | MAG_i\n\n"
        "2020dlt | desgw-200224-i | 172.183856 | -7.852997  | 21.47 +/- 0.05\n\n\n"
        "Candidates with a host galaxy in SDSS or 2MASS have host galaxy properties tabulated "
        "below:\n\n\n"
        "TNS ID  | DESGW NAME    | HOST ID | HOST RA   | HOST DEC | HOST SEP (°) |  HOST MAG_i "
        "| Host Redshift | SOURCE\n\n"
        "2020dlt | desgw-200224-i | 1237671140940252161 | 172.183362 | -7.853086  | 1.79 | 21.47 "
        "| 0.188+/- 0.041 | SDSS\n"
    )
    rows = [p for p, _ in parse_pipe_table_with_spans(body)]
    assert [(r.object_name, r.mag, r.mag_error, r.ra) for r in rows] == [
        ("desgw-200224-i", 21.47, 0.05, 172.183856)
    ]


def test_an_untimed_table_in_a_passage_about_a_host_galaxy_is_not_photometry():
    # As a magnitude in the same passage would be.
    from circex.extract.regex.mag_table import parse_pipe_table_with_spans

    body = (
        "The host galaxy has the following magnitudes in our stacked images:\n\n"
        "| Filter | Mag (AB) |\n| ------ | -------- |\n| r | 22.10 +/- 0.05 |\n"
    )
    assert parse_pipe_table_with_spans(body) == []


def test_a_timed_table_after_host_subtraction_is_still_read():
    """GCN 26500: the lead-in names the host galaxy, but the table is timed, and
    it is the transient's light curve after the host was subtracted."""
    from circex.extract.regex.mag_table import parse_pipe_table_with_spans

    body = (
        "We obtained a series of 180s exposures in ugri filters finding the following "
        "magnitudes (AB)\nafter host galaxy subtraction using SDSS images:\n\n"
        "JD         | mag    | err  | filter\n"
        "2458836.69 | 19.62  | 0.10 | g\n"
        "2458836.70 | 19.61  | 0.11 | g\n"
    )
    rows = [p for p, _ in parse_pipe_table_with_spans(body)]
    assert [(r.filter, r.mag) for r in rows] == [("g", 19.62), ("g", 19.61)]


def test_an_infrared_galaxy_survey_is_no_red_galaxy():
    """GCN 37250 calibrates against "VISTA Kilo-Degree Infrared Galaxy Survey
    (VIKING) stars": a "red galaxy" inside "Infrared Galaxy" lost its J limit."""
    from circex.extract.regex.mag_table import parse_pipe_table_with_spans

    body = (
        "At the candidate position given by EP/FXT, we detect no uncatalogued sources in "
        "J-band. Using nearby VISTA Kilo-Degree Infrared Galaxy Survey (VIKING) stars for "
        "preliminary calibration we derive the following limiting magnitudes, not corrected "
        "for Galactic extinction:  \n\n\n"
        "Filter | Mag (Vega)     | Total exposure time (s) \n"
        "-------|----------------|-------------------------\n"
        "J      | >21.3          | 1800\n"
    )
    (row,) = [p for p, _ in parse_pipe_table_with_spans(body)]
    assert (row.filter, row.mag, row.limiting_mag) == ("J", None, 21.3)


def test_a_colour_column_is_no_band_and_an_id_is_an_alias():
    """GCN 39318: DECam GW-MMADS gives "mag_i | mag_i_err | mag_r-mag_i"; the
    colour was read as the magnitude, and the survey's id was dropped."""
    from circex.extract.regex.mag_table import parse_pipe_table_with_spans

    body = (
        "| id | AT name | ra | dec | discovery_date (UT) | mag_i | mag_i_err | mag_r-mag_i |\n"
        "| ------------------------ | ---------- | ---------- | ---------- "
        "| ----------------------- | ------ | ----- | ----- |\n"
        "| T202502131633495m700257* | AT 2025bnt | 248.456112 | -70.049160 "
        "| 2025-02-13 06:52:20.818 | 21.359 | 0.062 | 0.886 |\n"
    )
    (row,) = [p for p, _ in parse_pipe_table_with_spans(body)]
    assert (row.filter, row.mag, row.mag_error) == ("i", 21.359, 0.062)
    assert (row.object_name, row.object_aliases) == ("AT 2025bnt", ["T202502131633495m700257"])
    assert row.obs_time is not None and row.obs_time.startswith("2025-02-13T06:52")


def test_a_bare_band_beside_its_uncertainty_is_a_magnitude_column():
    """GCN 42707 (Rubin): "g | unc_g | i | unc_i", and a dash for a band not seen."""
    from circex.extract.regex.mag_table import parse_pipe_table_with_spans

    body = (
        "| AT Name    | Observation Date [UTC] | RA      | Dec      | g     | unc_g | i     "
        "| unc_i |\n"
        "|------------|------------------------|---------|----------|-------|-------|-------"
        "|-------|\n"
        "| AT2025adhf | 2025-11-15             | 40.9351 | -55.3184 | -     | -     | 19.21 "
        "| 0.004 |\n"
    )
    (row,) = [p for p, _ in parse_pipe_table_with_spans(body)]
    assert (row.object_name, row.filter, row.mag) == ("AT2025adhf", "i", 19.21)
    assert row.mag_error == 0.004


def test_a_band_with_an_epoch_column_of_its_own_is_dated_by_it():
    """GCN 43257 (Rubin): each band is timed apart, "mjd_g | g | unc_g | mjd_i | ..."."""
    from circex.extract.regex.mag_table import parse_pipe_table_with_spans

    body = (
        "|tnsName|ra|dec|mjd_g|g|unc_g|mjd_i|i|unc_i|photoz|notes|\n"
        "|-------|--|---|-----|-|-----|-----|-|-----|------|-----|\n"
        "|AT2025aill|38.7231|-57.9901|60994.10|23.88|0.09|60994.16|22.12|0.05|-|transient|\n"
    )
    rows = [p for p, _ in parse_pipe_table_with_spans(body)]
    assert [(r.object_name, r.filter, r.mag, round(r.obs_mjd or 0, 2)) for r in rows] == [
        ("AT2025aill", "g", 23.88, 60994.10),
        ("AT2025aill", "i", 22.12, 60994.16),
    ]


def test_an_ra_cell_holding_both_coordinates_is_split():
    """GCN 39215: GOTO put "RA, Dec" in the RA column, so the magnitude sat under Dec."""
    from circex.extract.regex.mag_table import parse_pipe_table_with_spans

    body = (
        "Observations used the GOTO L-band filter.\n\n"
        "|  Internal name |  IAU name  |  RA(J2000) |  Dec(J2000)  |     Mag(AB)    |\n"
        "|    GOTO25aeb | AT2025bar | 11:22:43.66, -45:34:28.58 | 20.32 +/- 0.15 |\n"
    )
    (row,) = [p for p, _ in parse_pipe_table_with_spans(body)]
    assert (row.object_name, row.mag) == ("AT2025bar", 20.32)
    assert (round(row.ra, 5), round(row.dec, 5)) == (170.68192, -45.57461)


def test_an_id_column_outside_a_candidate_table_names_nothing():
    """An observation number is no object's name: the row stays the circular's."""
    from circex.extract.regex.mag_table import parse_pipe_table_with_spans

    body = "| ID | Date | Filter | Mag |\n| obs1 | 2025-11-15 | r | 20.1 |\n"
    (row,) = [p for p, _ in parse_pipe_table_with_spans(body)]
    assert row.object_name is None and row.mag == 20.1


def test_a_candidate_table_places_its_object_even_when_no_band_is_named():
    """GCN 44864: GOTO's one-row table, ruled and spaced, gives AT2026ong's
    position; its band is named only in prose, so its light curve is read there."""
    from circex.extract.regex.mag_table import (
        parse_pipe_table_with_spans,
        parse_table_positions_with_spans,
    )

    body = (
        "We identify one candidate optical counterpart:\n\n\n"
        "+--------------------------------------------------------------------------+\n\n"
        "|  Internal name |  IAU name  | RA (J2000) |  dec (J2000) |       AB mag      |\n\n"
        "+--------------------------------------------------------------------------+\n\n\n"
        "|    GOTO26fqf   |  AT2026ong | 314.468601 |  34.277287  | 19.54 ± 0.10 |\n\n\n"
        "+--------------------------------------------------------------------------+\n"
    )
    assert parse_pipe_table_with_spans(body) == []
    ((names, ra, dec, span),) = parse_table_positions_with_spans(body)
    assert names == ["AT2026ong", "GOTO26fqf"]
    assert (ra, dec) == (314.468601, 34.277287)
    assert "GOTO26fqf" in span.snippet


def test_unfiltered_light_records_that_no_filter_was_used():
    """ps1::open is the open-filter response, the honest home for clear light."""
    from circex.extract.regex.mag_table import infer_bandpass

    assert infer_bandpass("clear") == "ps1::open"
    assert infer_bandpass("unfiltered") == "ps1::open"
    assert infer_bandpass("C") == "ps1::open"


def test_clear_calibrated_to_a_band_takes_that_band_not_the_open_response():
    """CR and CV state the system the observer reduced to, so they land on R and
    V rather than with the genuinely unfiltered rows."""
    from circex.extract.regex.mag_table import infer_bandpass

    assert infer_bandpass("CR") == "bessellr"
    assert infer_bandpass("CV") == "bessellv"
    assert infer_bandpass("unfiltered") == "ps1::open"


def test_a_julian_date_column_dates_the_row() -> None:
    """Swope heads its epoch column JD and writes a bare number, which is 2.4
    million days off the Modified scale everything downstream uses."""
    from circex.extract.regex.mag_table import parse_pipe_table_with_spans

    rows = [
        r
        for r, _ in parse_pipe_table_with_spans(
            "|      ID   |      JD       | filter |     magnitude      |\n"
            "| AT2024hfq |  2460426.565  |   i    |   20.97 +/- 0.14   |\n"
        )
    ]
    assert len(rows) == 1
    assert rows[0].mag == 20.97
    assert rows[0].obs_mjd is not None
    assert abs(rows[0].obs_mjd - 60426.065) < 1e-3
    assert rows[0].obs_time.startswith("2024-04-26")


def test_a_modified_julian_date_column_is_taken_as_it_stands() -> None:
    from circex.extract.regex.mag_table import parse_pipe_table_with_spans

    rows = [
        r
        for r, _ in parse_pipe_table_with_spans(
            "Telescope | Filter | MJD | Exposure | Magnitude | avg. Seeing\n"
            "LOT | r | 60715.463 | 300sec * 6 | > 20.33 | 1.61\n"
        )
    ]
    assert len(rows) == 1
    assert rows[0].limiting_mag == 20.33
    assert abs(rows[0].obs_mjd - 60715.463) < 1e-6


def test_a_number_on_neither_scale_is_not_an_epoch() -> None:
    """Only the two ranges a date can sit in are accepted, so a mislabelled
    header cannot place an observation thousands of years out."""
    from circex.extract.regex.mag_table import _epoch_from_number

    assert _epoch_from_number("60715.463") is not None
    assert _epoch_from_number("2460426.565") is not None
    assert _epoch_from_number("300") is None
    assert _epoch_from_number("1234567") is None


def _uvot(text, trigger=None):
    from circex.extract.regex.mag_table import parse_uvot_table_with_spans

    return [r for r, _ in parse_uvot_table_with_spans(text, trigger)]


def test_uvot_table_reads_detections_and_limits() -> None:
    from datetime import UTC, datetime

    rows = _uvot(
        "white_FC            90          204          112         >17.0\n"
        "white               90         4145          308         18.48  0.08\n"
        "v                 4355         4555          197         >15.5\n",
        datetime(2021, 7, 30, tzinfo=UTC),
    )
    assert [(r.filter, r.mag, r.limiting_mag) for r in rows] == [
        ("white", None, 17.0),
        ("white", 18.48, None),
        ("v", None, 15.5),
    ]
    # dated to the middle of its own exposure, not its start
    assert rows[1].obs_mjd is not None
    assert all(r.instrument == "UVOT" for r in rows)


def test_uvot_continuation_row_inherits_the_filter_above_it() -> None:
    """A band observed twice names itself once."""
    rows = _uvot(
        "white        562        662       98      21.1  0.3\n"
        "             875        975       98     >21.4       3-sigma UL\n"
    )
    assert [(r.filter, r.limiting_mag) for r in rows] == [
        ("white", None),
        ("white", 21.4),
    ]


def test_uvot_filter_is_not_inherited_across_prose() -> None:
    rows = _uvot(
        "white        562        662       98      21.1  0.3\n"
        "The afterglow faded rapidly thereafter.\n"
        "             875        975       98     >21.4\n"
    )
    assert len(rows) == 1


def test_uvot_limit_stated_only_in_words_is_still_a_limit() -> None:
    """Some tables write no ">" and say it beside the number instead; reading
    one as a detection would turn a non-detection into a measurement."""
    rows = _uvot("V         191   12,136     1118      20.8  3-sigma upper limit\n")
    assert [(r.mag, r.limiting_mag) for r in rows] == [(None, 20.8)]


def test_uvot_reads_times_written_with_thousands_separators() -> None:
    rows = _uvot("uvw1       621   17,926      519      20.7  0.5    2.9\n")
    assert [(r.filter, r.mag, r.mag_error) for r in rows] == [("uvw1", 20.7, 0.5)]


def test_uvot_rejects_three_numbers_that_are_not_a_time_window() -> None:
    """Tstart must precede Tstop, and the exposure must fit between them."""
    assert _uvot("v    619    219    394    16.60  0.07\n") == []
    assert _uvot("v    219    619    9999   16.60  0.07\n") == []


# ---- SVOM/VT tables: one column per band, mid-times relative to T0 ----

# GCN 46458, the plus-minus sign arriving as U+FFFD as it does in the archive.
_VT_WIDE_TABLE = (
    "| **date-obs (UTC)**  | **mid-time (t-T0)** | **exposure** | **VT_B mag(AB)** "
    "| **VT_R mag(AB)** |\n"
    "| ------------------- | ------------------- | ------------ | ---------------- "
    "| ---------------- |\n"
    "| 2026-12-16T11:02:39 | 9.73 min            | 6x70 s       | 19.46 \ufffd 0.10     "
    "| 18.70 \ufffd 0.01     |\n"
    "| 2026-12-16T11:09:39 | 16.73 min           | 6x70 s       | 20.03 \ufffd 0.20     "
    "| 19.21 \ufffd 0.01     |\n"
)
_GCN_46458_T0 = (
    "After the trigger by SVOM/ECLAIRs (sb26121602) at 2026-12-16T10:56:25 UTC(T0), "
    "SVOM performed an automatic slew on the burst location.\n\n"
)
_T0_46458_MJD = 61390.455845  # 2026-12-16T10:56:25


def _pipe(text: str, trigger_time=None):
    from circex.extract.regex.mag_table import parse_pipe_table_with_spans

    return [row for row, _ in parse_pipe_table_with_spans(text, trigger_time)]


def test_a_wide_table_gives_one_row_per_band_column() -> None:
    rows = _pipe(_GCN_46458_T0 + _VT_WIDE_TABLE)
    assert [(r.filter, r.mag, r.mag_error) for r in rows] == [
        ("VT_B", 19.46, 0.10),
        ("VT_R", 18.70, 0.01),
        ("VT_B", 20.03, 0.20),
        ("VT_R", 19.21, 0.01),
    ]
    assert all(r.mag_system == "AB" for r in rows)
    assert [r.bandpass for r in rows] == ["svomvtb", "svomvtr", "svomvtb", "svomvtr"]


def test_a_wide_table_is_timed_from_the_stated_trigger_plus_its_mid_times() -> None:
    rows = _pipe(_GCN_46458_T0 + _VT_WIDE_TABLE)
    expected = [_T0_46458_MJD + 9.73 / 1440] * 2 + [_T0_46458_MJD + 16.73 / 1440] * 2
    assert [r.obs_mjd for r in rows] == [pytest.approx(m, abs=1e-6) for m in expected]


def test_the_callers_trigger_time_comes_before_the_stated_one() -> None:
    from datetime import datetime

    # 25 s before the stated T0: close enough to the date-obs column that the
    # offsets still count from it.
    t0 = datetime(2026, 12, 16, 10, 56, 0, tzinfo=UTC)
    (first, *_) = _pipe(_GCN_46458_T0 + _VT_WIDE_TABLE, t0)
    assert first.obs_mjd == pytest.approx(61390.455556 + 9.73 / 1440, abs=1e-6)


def test_an_offset_disagreeing_with_the_rows_own_date_gives_way_to_it() -> None:
    from datetime import datetime

    # A T0 an hour out puts T0 + 9.73 min 53 min before the row's date-obs,
    # far more than its 6x70 s exposure: the date-obs is the row's time.
    t0 = datetime(2026, 12, 16, 10, 0, 0, tzinfo=UTC)
    rows = _pipe(_GCN_46458_T0 + _VT_WIDE_TABLE, t0)
    assert [r.obs_time for r in rows] == ["2026-12-16T11:02:39Z"] * 2 + ["2026-12-16T11:09:39Z"] * 2


def test_with_no_trigger_time_a_wide_table_falls_back_to_its_dates() -> None:
    rows = _pipe(_VT_WIDE_TABLE)
    assert [r.obs_time for r in rows] == ["2026-12-16T11:02:39Z"] * 2 + ["2026-12-16T11:09:39Z"] * 2


def test_a_wide_table_reads_limits_and_a_dropped_minus_sign() -> None:
    # A ">" cell is a limit; GCN 46338 types "+/0.01" for "+/-0.01".
    text = (
        "| **date-obs (UTC)**  | **mid-time - T0** | **exposure** | **VT_B mag(AB)** "
        "| **VT_R mag(AB)** |\n"
        "| ------------------- | ----------------- | ------------ | ---------------- "
        "| ---------------- |\n"
        "| 2026-11-22T22:52:16 | 5.93 min          | 1x70s        | > 20.1           "
        "| 17.51 +/0.01     |\n"
    )
    vt_b, vt_r = _pipe(text)
    assert (vt_b.filter, vt_b.mag, vt_b.limiting_mag, vt_b.is_detection) == (
        "VT_B",
        None,
        20.1,
        False,
    )
    assert (vt_r.filter, vt_r.mag, vt_r.mag_error) == ("VT_R", 17.51, 0.01)


def test_a_long_vt_table_takes_its_offsets_unit_from_the_header() -> None:
    # GCN 46470: seconds after T0, with T0 implied by the observation start.
    text = (
        "The observation began at 2026-12-16T11:01:29 UTC, 304 seconds after T0, in the "
        "VT_B and VT_R channels simultaneously.\n\n"
        "| mid time after T0 (s) | exposure time (s) | band | mag (AB)     |\n"
        "| --------------------- | ----------------- | ---- | ------------ |\n"
        "| 339                 | 70                | VT_B | 18.66+/-0.07 |\n"
        "| 36462               | 33*70                | VT_B | 21.63+/-0.13 |\n"
    )
    rows = _pipe(text)
    assert [r.obs_mjd for r in rows] == [
        pytest.approx(_T0_46458_MJD + 339 / 86400, abs=1e-6),
        pytest.approx(_T0_46458_MJD + 36462 / 86400, abs=1e-6),
    ]


def test_a_vt_table_writes_each_offsets_unit_in_its_cell() -> None:
    # GCN 43203: seconds in one row, hours in another.
    text = (
        "The observation began at 2025-12-22T17:09:44 UTC, i.e. 238 seconds after T0.\n\n"
        " mid-time   |  exposure time   | band | mag (AB)\n"
        "------------|----------------- |-------------------\n"
        "  263 sec   |  50 sec          | VT_B |  18.27+/-0.03\n"
        "5.242 hour  |  100 sec\t       | VT_B |  19.28+/-0.04 \n"
    )
    t0 = 61031.715092593 - 238 / 86400  # 2025-12-22T17:05:46
    rows = _pipe(text)
    assert [r.obs_mjd for r in rows] == [
        pytest.approx(t0 + 263 / 86400, abs=1e-6),
        pytest.approx(t0 + 5.242 / 24, abs=1e-6),
    ]


def test_an_hours_column_is_resolved_against_an_implied_trigger_time() -> None:
    # GCN 43819: "~11.14 hr after the trigger" dates T0; the table is in hours.
    text = (
        "Observations started at 2026-02-18T16:23:38 UTC, ~11.14 hr after the trigger.\n\n"
        "| Mid_t - T0 (hr)| Exposure Time (s) | Band | Upper Limit (AB) |\n"
        "|----------------|-------------------|------|------------------|\n"
        "| 11.67          | 20x90              | i    |  20.7           |\n"
        "| 12.23          | 20x90              | r    |  20.9           |\n"
    )
    start = 61089.683079  # 2026-02-18T16:23:38
    rows = _pipe(text)
    assert [r.obs_mjd for r in rows] == [
        pytest.approx(start + (11.67 - 11.14) / 24, abs=1e-5),
        pytest.approx(start + (12.23 - 11.14) / 24, abs=1e-5),
    ]


def test_a_mid_time_column_headed_in_ut_is_still_a_clock_time() -> None:
    text = (
        "| Band | Mid time (UT) | Magnitude |\n"
        "| - | - | - |\n"
        "| r | 2026 Sep 10.21 | 19.78 +/- 0.05 |\n"
    )
    (row,) = _pipe(text)
    assert row.obs_mjd == pytest.approx(61293.21, abs=1e-6)


# GCN 44828 (LAST): hours from T0, which only the first epoch's offset dates.
_LAST_TABLE = (
    "| Tmid-T0 (h)  | Mag (AB)       |\n"
    "| ------------ | -------------- |\n"
    "| 0.33         | 16.42 +/- 0.02 |\n"
    "| 0.45         | 16.63 +/- 0.02 |\n"
    "| 0.57         | 16.85 +/- 0.02 |\n"
    "| 0.75         | 17.12 +/- 0.02 |\n\n"
)
_LAST_FIRST_EPOCH = (
    "Observations of GRB 260604C were taken over 4 sequential epochs in clear band "
    "(similar to the Gaia Bp band). The first epoch began at 2026-06-04 20:35:04 UTC "
    "(T-T0 = 0.275 h).\n\n"
)
_LAST_REFERENCE = (
    "Previous observations of the field yield no detections on the source positions up "
    "to 2026-06-01 20:46:47 UTC (T0-T = 3d) with a 5-sigma limiting magnitude of 20.15 "
    "(AB).\n"
)


def test_gcn_44828_table_is_not_timed_from_the_reference_image() -> None:
    rows = _pipe(_LAST_FIRST_EPOCH + _LAST_TABLE + _LAST_REFERENCE)
    # T0 = 20:35:04 - 0.275 h = 20:18:34, then each row's mid-time.
    t0 = 61195.0 + (20 + 18 / 60 + 34 / 3600) / 24
    assert [r.obs_mjd for r in rows] == [
        pytest.approx(t0 + h / 24, abs=1e-6) for h in (0.33, 0.45, 0.57, 0.75)
    ]


def test_a_stated_t0_that_puts_every_row_before_the_first_exposure_is_not_used() -> None:
    # Three days between the T0 stated and the first epoch: the offsets cannot
    # count from it, so the rows are left for the circular's own epoch.
    body = (
        "GRB 260604C triggered Fermi/GBM at 2026-06-01 20:46:47 UT (T0).\n\n"
        "The first epoch in clear band began at 2026-06-04 20:35:04 UTC.\n\n" + _LAST_TABLE
    )
    rows = _pipe(body)
    assert [r.mag for r in rows] == [16.42, 16.63, 16.85, 17.12]
    assert all(r.obs_mjd is None for r in rows)


@pytest.mark.parametrize(
    "later",
    [
        "The field was observed again by the NOT starting at 2026-06-05 21:00:00 UTC.\n",
        "We obtained a spectrum with the VLT on 2026-06-05 01:00:00 UT.\n",
    ],
)
def test_a_later_exposure_stated_after_the_table_keeps_a_correct_t0(later: str) -> None:
    # A follow-up epoch or a spectrum after the table is later than every row
    # a correct T0 places; it is not the first exposure the table lists.
    body = (
        "GRB 260604C was detected by Fermi/GBM at 2026-06-04 20:20:00 UTC (T0). We "
        "observed the field with LAST in clear band.\n\n" + _LAST_TABLE + later
    )
    rows = _pipe(body)
    t0 = 61195.0 + (20 + 20 / 60) / 24
    assert [r.obs_mjd for r in rows] == [
        pytest.approx(t0 + h / 24, abs=1e-6) for h in (0.33, 0.45, 0.57, 0.75)
    ]


def test_a_pre_trigger_row_does_not_make_t0_look_wrong() -> None:
    # A limit before T0 is meant to precede the first stated exposure.
    body = (
        "GRB 261201A was detected by Fermi/GBM at 2026-12-01 02:50:00 UT (T0). GOTO "
        "observations began at 2026-12-01 09:56:47 UT.\n\n"
        "| t-T0 (h) | Filter | Mag (AB)       |\n"
        "| -------- | ------ | -------------- |\n"
        "| -16.8    | g      | limit: 20.44   |\n"
        "| 7.14     | g      | 19.71 +/- 0.11 |\n"
    )
    rows = _pipe(body)
    t0 = 61375.0 + (2 + 50 / 60) / 24
    assert [r.obs_mjd for r in rows] == [
        pytest.approx(t0 - 16.8 / 24, abs=1e-6),
        pytest.approx(t0 + 7.14 / 24, abs=1e-6),
    ]


# ---- relative columns and table dates the PR #6 review found lost ----


def test_a_header_unit_written_as_a_bare_last_word_times_the_rows() -> None:
    # GCN 40170: "MidTime min", and a T0 marked "(Tb)".
    body = (
        "After the trigger by SVOM/ECLAIRs at 2025-04-19T02:29:32 UTC (Tb), SVOM performed "
        "an automatic slew on the burst.\n\n"
        "MidTime min | exposure time (s) | mag(AB) | mag err | band\n"
        "47.767 | 6x50 | 17.790| 0.02 | VT_R\n"
        "47.767 | 6x50 | 18.220| 0.01 | VT_B\n"
    )
    rows = _pipe(body)
    assert [(r.filter, r.obs_time) for r in rows] == [
        ("VT_R", "2025-04-19T03:17:18.020Z"),
        ("VT_B", "2025-04-19T03:17:18.020Z"),
    ]


def test_a_start_time_column_in_minutes_counts_from_t0() -> None:
    # GCN 45575: each limit at T0 plus its own start.
    body = (
        "After the trigger by SVOM/ECLAIRs at 2026-09-15T01:12:03   UTC (T0), SVOM "
        "performed an automatic slew on the burst location ( Liang et al., GCN 45570).\n"
        "| start time (min) | Band | Exposure (s) | 5-sigma upper limit (mag) |\n"
        "| :--- | :--- | :--- | :--- |\n"
        "| 5.42 | VT_B | 6 * 50 | > 21.5 |\n"
        "| 11.25 | VT_R | 6 * 50 | > 21.5 |\n"
        "| 81.48 | VT_B | 6 * 50 | > 21.5 |\n"
    )
    rows = _pipe(body)
    assert [(r.filter, r.limiting_mag, r.obs_time) for r in rows] == [
        ("VT_B", 21.5, "2026-09-15T01:17:28.200Z"),
        ("VT_R", 21.5, "2026-09-15T01:23:18.000Z"),
        ("VT_B", 21.5, "2026-09-15T02:33:31.800Z"),
    ]


def test_a_start_column_headed_in_ut_is_not_an_offset() -> None:
    from circex.extract.regex.mag_table import _classify_pipe_columns

    roles = _classify_pipe_columns(["Start_UT (h)", "Filter", "Mag"])
    assert roles.get(0) != "rel_mid"


# GCN 43189: the date-obs column's date is a slip; T0 is stated outright and
# again through the first exposure's offset from it.
_GCN_43189 = (
    "After the trigger by SVOM/ECLAIRs at 2025-12-22T17:05:46 UTC (T0), SVOM performed "
    "an automatic slew on the burst location (Yang et al., GCN 43188). SVOM/VT began "
    "observing the field at 2025-12-22T17:10:47, 300.27 seconds after T0, in the VT_B "
    "(400nm-650nm) and VT_R (650nm-1000nm) channels simultaneously.\n\n"
    " | date-obs (UTC) | mid-time | exposure | band | mag(AB) |\n"
    " | -------------------- | ----------- | ---------  | ----- | ------------- |\n"
    " | 2025-10-13T17:44:04 | 7.5 min | 6*50 sec | VT_B | 18.70 ± 0.01 |\n"
    " | 2025-10-13T17:44:04 | 7.5 min | 6*50 sec | VT_R | 17.89 ± 0.01 |\n"
)


def test_a_table_date_days_off_a_corroborated_t0_gives_way_to_the_offset() -> None:
    rows = _pipe(_GCN_43189)
    assert [r.obs_time for r in rows] == ["2025-12-22T17:13:16.000Z"] * 2


def test_a_table_date_days_off_a_t0_stated_once_is_kept() -> None:
    # Without the exposure that confirms it, T0 is the doubtful one.
    body = _GCN_43189.replace(", 300.27 seconds after T0,", ",")
    rows = _pipe(body)
    assert [r.obs_time for r in rows] == ["2025-10-13T17:44:04Z"] * 2


def test_a_whitespace_table_reads_each_rows_ut_column() -> None:
    # GCN 45966: "Mid-time (UT)" beside an offset column.
    from circex.extract.regex.mag_table import parse_mag_table_with_spans

    body = (
        "Mid-time (UT)          Tmid-T0 (d)  Filter  Exposure (s)  Mag (Vega)\n"
        "2026-10-15 18:19:04     9.02022      R       6 x 300     18.68 +/- 0.13\n"
        "2026-10-15 18:50:59     9.04239      I       6 x 300     18.96 +/- 0.18\n"
        "2026-10-15 19:33:34     9.07196      V       6 x 300     18.53 +/- 0.15\n"
    )
    rows = [row for row, _ in parse_mag_table_with_spans(body)]
    assert [(r.filter, r.obs_time) for r in rows] == [
        ("R", "2026-10-15T18:19:04Z"),
        ("I", "2026-10-15T18:50:59Z"),
        ("V", "2026-10-15T19:33:34Z"),
    ]
