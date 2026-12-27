"""Tests for sexagesimal RA/Dec parser."""

from __future__ import annotations

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from circex.extract.regex.coords import parse_coords


def test_parse_decimal_degrees() -> None:
    result = parse_coords("RA = 191.532, Dec = -23.7534, observed at ...")
    assert result is not None
    ra, dec = result
    assert math.isclose(ra, 191.532, abs_tol=1e-6)
    assert math.isclose(dec, -23.7534, abs_tol=1e-6)


def test_parse_sexagesimal_hms_dms() -> None:
    result = parse_coords("RA = 12h34m56.7s, Dec = -23d45m12.3s")
    assert result is not None
    ra, dec = result
    # 12h 34m 56.7s = 188.7363° ; -23d 45m 12.3s = -23.7534°
    assert math.isclose(ra, 188.7362500, abs_tol=1e-3)
    assert math.isclose(dec, -23.7534166, abs_tol=1e-3)


def test_parse_sexagesimal_colon_notation() -> None:
    result = parse_coords("RA: 12:34:56.7, Dec: -23:45:12.3")
    assert result is not None
    ra, dec = result
    assert math.isclose(ra, 188.7362500, abs_tol=1e-3)
    assert math.isclose(dec, -23.7534166, abs_tol=1e-3)


def test_parse_no_match_returns_none() -> None:
    assert parse_coords("No coordinates here in this prose.") is None


@pytest.mark.parametrize(
    "ra_deg, dec_deg",
    [
        (0.0, 0.0),
        (180.0, 45.0),
        (359.99, -89.99),
        (10.5, -10.5),
    ],
)
def test_decimal_roundtrip(ra_deg: float, dec_deg: float) -> None:
    text = f"RA = {ra_deg:.4f}, Dec = {dec_deg:.4f}"
    result = parse_coords(text)
    assert result is not None
    parsed_ra, parsed_dec = result
    assert math.isclose(parsed_ra, ra_deg, abs_tol=1e-3)
    assert math.isclose(parsed_dec, dec_deg, abs_tol=1e-3)


@given(
    st.floats(min_value=0.001, max_value=359.999, allow_nan=False, allow_infinity=False),
    st.floats(min_value=-89.999, max_value=89.999, allow_nan=False, allow_infinity=False),
)
def test_decimal_property(ra_deg: float, dec_deg: float) -> None:
    text = f"RA = {ra_deg:.6f}, Dec = {dec_deg:.6f}"
    result = parse_coords(text)
    assert result is not None
    parsed_ra, parsed_dec = result
    assert math.isclose(parsed_ra, ra_deg, abs_tol=1e-3)
    assert math.isclose(parsed_dec, dec_deg, abs_tol=1e-3)


def test_combined_label_sexagesimal_with_spaces() -> None:
    """'(RA, Dec) = 14h 57m 49.59s +28d 49m 03.0s' — combined label, spaced (GCN 44827)."""
    text = "discovered OT source at (RA, Dec) = 14h 57m 49.59s +28d 49m 03.0s on 2026-06-04."
    result = parse_coords(text)
    assert result is not None
    ra, dec = result
    assert math.isclose(ra, 224.4566, abs_tol=1e-3)
    assert math.isclose(dec, 28.8175, abs_tol=1e-3)


def test_combined_label_decimal() -> None:
    text = "The position is (RA, Dec) = 224.4566 28.8175 degrees."
    result = parse_coords(text)
    assert result is not None
    ra, dec = result
    assert math.isclose(ra, 224.4566, abs_tol=1e-3)
    assert math.isclose(dec, 28.8175, abs_tol=1e-3)


# SVOM discovery circulars carry the position in two notations, neither of which
# the parser accepted: a combined "R.A., Dec." label with no "=", and a
# split-line "R.A. (J2000) = .." / "Dec. (J2000) = ..". Because the discovery
# circular is where an event's position comes from, missing them cost the whole
# event its source and discarded every follow-up's photometry.
SVOM_45270 = """The localization of the best alert is R.A., Dec. 339.4431, 53.2195 degrees
(J2000) with a 90% confidence level (C.L.) radius of 13.0 arcminutes.

Using onboard processed data we found a new X-ray source located at:
R.A. (J2000) = 22h37m45s
Dec. (J2000) = 53d14m02s
with a 90% C.L. radius of 161 arcseconds.
"""


def test_svom_split_line_sexagesimal():
    ra, dec = parse_coords("R.A. (J2000) = 22h37m45s\nDec. (J2000) = 53d14m02s")
    assert ra == pytest.approx(339.4375, abs=1e-3)
    assert dec == pytest.approx(53.2339, abs=1e-3)


def test_svom_combined_label_without_separator():
    ra, dec = parse_coords("is R.A., Dec. 339.4431, 53.2195 degrees (J2000) with a 90%")
    assert (ra, dec) == pytest.approx((339.4431, 53.2195))


def test_svom_discovery_circular_prefers_the_refined_position():
    """Both notations appear; the refined MXT position is the one to keep."""
    ra, dec = parse_coords(SVOM_45270)
    assert ra == pytest.approx(339.4375, abs=1e-3)
    assert dec == pytest.approx(53.2339, abs=1e-3)


def test_ra_label_does_not_match_mid_word():
    assert parse_coords("The SPECTRA 12.5, Dec. 4.5 were reduced") is None


@pytest.mark.parametrize(
    "text",
    [
        # Swift's boresight in a circular that reports no detection (GCN 21524).
        "The center of the BAT FOV at T0 is RA = 36.075 deg, DEC = -52.287 deg, ROLL = 108.5 deg.",
        # The host, not the burst (GCN 38535).
        "We obtained spectroscopy of this, brighter and more likely host galaxy candidate "
        "(located at RA = 10:21:35.09, Dec = +06:19:45.4) using OSIRIS+.",
        # A foreground galaxy the slit happened to cross (GCN 38877).
        "The slit was aligned in order to cover also the nearby galaxy at coordinates "
        "RA = 13:25:18.72, Dec = +25:37:12.7, with photometric redshift z = 0.2-0.3.",
        # The centre of the imaged field in an upper-limit circular (GCN 36857).
        "We do not detect any new source in our stacked frames having a Field of View (FoV) "
        "of around 13'.0 x 13'.0 centered at R.A. = 23:30:24.55 and Dec. = +01:52:50.9.",
    ],
)
def test_position_of_another_object_is_refused(text: str) -> None:
    assert parse_coords(text) is None


def test_transient_position_survives_a_preceding_fov() -> None:
    # The FoV describes the instrument; the position that follows is still the GRB's.
    text = (
        "The GRB was detected within the extended FoV (about 0.6 deg outside the nominal "
        "18.6deg x 18.6deg FoV) of LEIA, and the on-ground calculated position is "
        "RA=60.6, Dec=-75.4, with an estimated 3-sigma error of 10 arcmin."
    )
    result = parse_coords(text)
    assert result is not None
    assert result[0] == pytest.approx(60.6)
    assert result[1] == pytest.approx(-75.4)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Degree/arcmin/arcsec symbols arrive as U+FFFD (GCN 33429, 21612).
        (
            "RA (J2000): 04h 03m 26.24s\nDec (J2000): -75�� 22��� 43.8�",
            (60.85933, -75.37883),
        ),
        (
            "RA (J2000.0) = 13h 09m 48.27s\nDec (J2000.0) = -23d 23��� 04.3�",
            (197.45112, -23.38453),
        ),
    ],
)
def test_mangled_unit_symbols_keep_full_precision(text: str, expected: tuple[float, float]) -> None:
    result = parse_coords(text)
    assert result is not None
    assert result[0] == pytest.approx(expected[0], abs=1e-4)
    assert result[1] == pytest.approx(expected[1], abs=1e-4)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Sexagesimal with spaces and no unit letters (GCN 21862, 34818).
        ("RA (J2000) = 11 09 29.61 Dec (J2000) = -54 19 34.4", (167.3734, -54.3262)),
        ("RA,DEC=00 43 54.36, +40 46 34.0", (10.9765, 40.7761)),
        ("R.A. = 17 48 20, Decl. = -01 50 00", (267.0833, -1.8333)),
        # Two components only, no seconds (GCN 21513, 21527).
        ("R.A.=12h57m, Dec.=-17d51m", (194.25, -17.85)),
        # Forms that already worked must not regress.
        ("RA = 191.532, Dec = -23.456", (191.532, -23.456)),
        ("RA (J2000) = 13h09m48.27s Dec = -23d23m04.3s", (197.4511, -23.3845)),
    ],
)
def test_coordinate_notations(text: str, expected: tuple[float, float]) -> None:
    result = parse_coords(text)
    assert result is not None
    assert result[0] == pytest.approx(expected[0], abs=2e-3)
    assert result[1] == pytest.approx(expected[1], abs=2e-3)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Primes for arcminutes and arcseconds (GCN 39437): read as "-22", the
        # EP250223a source landed 27 arcmin off its X-ray position.
        ("RA(J2000) = 06h 33m 05.91s,\nDec(J2000) = -22° 26′ 41.8″,", (98.27462, -22.44494)),
        # Curly quotes for them (GCN 41131).
        ("R.A. = 19h 58m 36s\nDec. = +32° 28’ 20”", (299.65, 32.47222)),
    ],
)
def test_prime_and_quote_symbols_keep_the_declination_whole(
    text: str, expected: tuple[float, float]
) -> None:
    result = parse_coords(text)
    assert result is not None
    assert result[0] == pytest.approx(expected[0], abs=1e-4)
    assert result[1] == pytest.approx(expected[1], abs=1e-4)


@pytest.mark.parametrize(
    "text",
    [
        # A satellite's pointing, ~88 deg from the GW sky map's peak (GCN 41443).
        "At the time of the merger, Astrosat's nominal pointing is RA,DEC = 00:46:53.8, "
        "42:11:36.4 (11.7242,42.1934), which is ~88 deg away from the maximum probability "
        "location, which severely reduces the effective area of CZTI.",
        # A ground telescope's pointing at an alert's coordinates (GCN 42269).
        "SVOM/ECLAIRs triggered and located the gamma-ray burst GRB 251013C (SVOM burst-id "
        "sb25101311) also detected by Fermi/GBM, I pointed at the coordinates RA(J2000)=23h "
        "03m 22s: Dec(J2000)=-00d 12' 37\" and started my observations",
        "DDOTI automatically pointed the region centred in RA, Dec (J2000)= 10:31:34.05 "
        "+09:16:36.1, covering about 48% of the IceCube error region.",
        # The centre of an imaged field (GCN 39353, 39204).
        "Based on the coordinates of the field center (RA=10:25:19.48, DEC=-27:41:54.00), we "
        "obtained 12 frames of 300 seconds each using the 0.6m telescope of OPD",
        "Following up LIGO/Virgo/KAGRA S250206dm (LVKC, GCN 39175) at optical wavelengths, we "
        "managed to image the field centered at position RA = 149.16, Decl. =-17.94",
        # Galaxies (GCN 39218, 44417, 40227).
        "Comparison to legacy survey observations does not reveal any plausible extragalactic "
        "counterparts to the source, consistent with earlier optical observations (Busman et "
        "al. GCN 39214), although we do note a bright galaxy at (RA=23:47:37.96, "
        "DEC=27:00:59.7) with a Legacy Survey photometric redshift of z = 0.07 +/- 0.01",
        "Our images also include the bright galaxy PSO J348.1125+41.2291, centered at RA, Dec "
        "= 348.1125, 41.2290, with reported magnitudes of g=17.03, r=16.25",
        "A catalogued Legacy Surveys DR10 (LS DR10) galaxy (RA, Dec = 217.4999, -35.0252) is "
        "visible at the position of the optical and near-IR counterpart of GRB 250424A",
        # A minor planet in the field (GCN 39043).
        "At the time of our observations, we note the presence of the minor planet designated "
        "as 2007 RT45 at RA, DEC (J2000): 11:18:42.1, +03:21:34 just outside the SVOM/ECLAIRs "
        "localisation error region.",
    ],
)
def test_coordinates_named_as_something_else_are_refused(text: str) -> None:
    assert parse_coords(text) is None


def test_a_transient_measured_from_a_galaxy_keeps_its_position() -> None:
    # The galaxy is where the offset is measured from (GCN 39258).
    text = (
        "The one exception is that in the field of 2MASS 02363571+5351138 (galaxy 6 above), we "
        "detect a transient source 9-3 arcmin from the galaxy at RA = 39.27171 and Dec = "
        "53.99079 degrees with a magnitude of r = 19.98 +/- 0.05."
    )
    assert parse_coords(text) == pytest.approx((39.27171, 53.99079))


def test_the_flaring_star_not_the_galaxy_named_first() -> None:
    # GCN 39218: EP250207a is the M9 dwarf's flare, not the galaxy it notes first.
    text = (
        "although we do note a bright galaxy at (RA=23:47:37.96, DEC=27:00:59.7) with a "
        "Legacy Survey photometric redshift of z = 0.07 +/- 0.01 (Zhou et al. 2021, MNRAS, "
        "501, 3309) within the error box.\n\nWe also note a bright flare from a high-proper "
        "motion M9 dwarf within the error box. The source is currently located at\n\n"
        "RA(J2000) = 23:47:37.44\nDEC(J2000) = 27:02:06.9\n"
    )
    result = parse_coords(text)
    assert result is not None
    assert result == pytest.approx((356.906, 27.03525), abs=1e-4)


def test_a_catalogued_x_ray_source_gives_way_to_the_uncatalogued_one() -> None:
    # GCN 40300: two known eRASS sources and one new one in the ECLAIRs circle.
    text = (
        "Source 1: EPF_J180814.9-384246 (1eRASS J180815.0-384254) \nRA (J2000): 272.0610 \n"
        "Dec (J2000): -38.7126\nFlux: 1.77 x 10^-13 erg/cm^2/s (observed, 0.5-10 keV)\n\n"
        "Source 2: EPF_J180840.1-384205 (1eRASS J180840.7-384211)\nRA (J2000): 272.1683\n"
        "Dec (J2000): -38.7025\nFlux: 4.88 x 10^-13 erg/cm^2/s (observed, 0.5-10 keV)\n\n"
        "Source 3: EPF_J180801.1-384501 (uncataloged)\nRA (J2000): 272.0057\n"
        "Dec (J2000): -38.7511\n"
    )
    assert parse_coords(text) == pytest.approx((272.0057, -38.7511))


def test_the_detection_after_a_pointing_is_the_position() -> None:
    # GCN 40076: the coordinates pointed at, then the source found there.
    text = (
        "I pointed at the coordinates RA(J2000)= 08:20:14.59 : Dec(J2000)= +35:31:42.3 and "
        "started observations with telescope of Nastro Verde Observatory.\n\n"
        "We have detected a faint source at the enhanced position reported by the Wide-field "
        "X-ray Telescope (WXT) on board the Einstein Probe (EP) mission AT following position\n\n"
        "RA (J2000.0)   08 20 15.95\nDec (J2000.0) +35 31 48.3\n"
    )
    result = parse_coords(text)
    assert result is not None
    assert result == pytest.approx((125.06646, 35.53008), abs=1e-4)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param(
            "RA  (J2000) = 14h 38m 34.04s\nDec (J2000) = +29° 13′ 02.7\n",
            (219.64183, 29.21742),
            id="40361-primes",
        ),
        pytest.param(
            "R.A. = 19h 58m 36s\nDec. = +32° 28’ 20”",
            (299.65, 32.47222),
            id="41131-curly-quotes",
        ),
        pytest.param(
            "RA (J2000): 06h 54m 25.51s\nDec (J2000): -41d 34′ 17.8″",
            (103.60629, -41.57161),
            id="39527-primes-after-letters",
        ),
    ],
)
def test_typographic_minute_and_second_marks_keep_the_declination_whole(
    text: str, expected: tuple[float, float]
) -> None:
    """GCN 40361's declination was read as +29 and moved GRB 250506A 13 arcmin."""
    result = parse_coords(text)
    assert result is not None
    assert result[0] == pytest.approx(expected[0], abs=1e-4)
    assert result[1] == pytest.approx(expected[1], abs=1e-4)
