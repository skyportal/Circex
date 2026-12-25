"""Which position a source gets, and when an existing source is moved.

Regressions from the Fritz cross-check: the aggregate ranked positions by text
cues and gather order before their error, so whichever circular a seed gathered
first won, and the new position PATCH then moved sources off their 0.5-arcsec
optical counterpart onto 10-47 arcsec X-ray centroids and back again. Excerpts
of the real GCN circulars are copied verbatim, author lists and boilerplate
trimmed.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pytest

from circex.bot import aggregate_event, gather_by_xref, to_actions
from circex.bot.aggregate import (
    UNKNOWN_PLACEMENT,
    Placement,
    gate_position_moves,
    placement_of,
    remember_positions,
)
from circex.bot.poster import SkyPortalPoster
from circex.bot.skyportal_map import (
    MAX_SOURCE_POSITION_ERROR_DEG,
    OPTICAL_GRADE_ERROR_DEG,
    SkyPortalActions,
    SourceUpsert,
    coordinate_quantum_deg,
)
from circex.consume import process_circular, run
from circex.extract.protocol import Circular
from circex.extract.regex import RegexExtractor


def _rec(cid: int, event_id: str | None, subject: str, body: str) -> dict[str, Any]:
    return {"circularId": cid, "eventId": event_id, "subject": subject, "body": body}


def _arcsec(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    d_ra = (ra1 - ra2) * math.cos(math.radians((dec1 + dec2) / 2))
    return math.hypot(d_ra, dec1 - dec2) * 3600


class _Recorder(SkyPortalPoster):
    def __init__(self) -> None:
        super().__init__()
        self.plans: list[list[dict[str, Any]]] = []

    def post(self, actions: SkyPortalActions) -> list[dict[str, Any]]:
        plan = super().post(actions)
        self.plans.append(plan)
        return plan


def _moves(plans: list[list[dict[str, Any]]]) -> list[tuple[str, float, float]]:
    return [
        (req["path"], req["payload"]["ra"], req["payload"]["dec"])
        for plan in plans
        for req in plan
        if req["method"] == "PATCH" and "ra" in req["payload"]
    ]


# ---- GRB 261122B ------------------------------------------------------------

VT_261122B = (3.973875, -38.828194)  # SVOM/VT, 0.5 arcsec
MXT_261122B = (3.978875, -38.824833)  # SVOM/MXT, 29 arcsec
SOAR_261122B = (3.973833, -38.828222)  # SOAR, 0.2 arcsec

GRB261122B = {
    46336: _rec(
        46336,
        "GRB 261122B",
        "GRB 261122B: SVOM detection of a burst",
        "At 2026-11-22T22:46:55 UTC (T0), SVOM/ECLAIRs triggered and located the gamma-ray "
        "burst GRB 261122B (SVOM burst-id sb26112202).\n\n"
        "SVOM/MXT began observing the field at 2026-11-22T22:49:45 UTC, 170 seconds after T0. "
        "Using onboard processed data we found an uncatalogued X-ray source located at R.A., "
        "Dec. 3.9789, -38.8248 degrees:\n"
        "R.A. (J2000) = 0h15m54.93s\n"
        "Dec. (J2000) = -38d49m29.40s\n"
        "with a 90% C.L. radius of 29.15 arcseconds.\n",
    ),
    46338: _rec(
        46338,
        "GRB 261122B",
        "GRB 261122B: SVOM/VT optical detection from VHF data",
        "After the trigger by SVOM/ECLAIRs (sb26112202) at 2026-11-22T22:46:55 UTC (T0), SVOM "
        "performed an automatic slew on the burst location ( Bernardini et al., GCN 46336). From "
        "a preliminary analysis of the 1-bit subimage and source list downloaded via VHF "
        "network, one credible candidate is identified, the details of which are presented "
        "below. The position of this candidate is R.A., Dec.  3.97386, -38.82820 degrees, "
        "corresponding to: \n\n"
        "R.A. (J2000) = 00h15m53.73s  \n"
        "Dec. (J2000) = -38d49m41.5s  \n\n"
        "with an uncertainty of 0.50 arcsec. This candidate was detected in both VT_R and VT_B "
        "band of the VT observations. The candidate's magnitudes are:\n"
        "| **date-obs (UTC)**  | **mid-time - T0** | **exposure** | **VT_B mag(AB)** | "
        "**VT_R mag(AB)** |\n"
        "| ------------------- | ----------------- | ------------ | ---------------- | "
        "---------------- |\n"
        "| 2026-11-22T22:52:16 | 5.93 min          | 1x70s        | 18.57 +/- 0.02   | "
        "17.51 +/0.01     |\n",
    ),
    46341: _rec(
        46341,
        "GRB 261122B",
        "GRB 261122B: LCO optical observations",
        "We observed the field of the SVOM/ECLAIRs GRB 261122B (Bernardini et al., GCN "
        "46336,46339) with the LCO 1m telescope at South African Astronomical Observatory "
        "equipped with the Sinistro instrument.\n \n"
        "The optical counterpart (Wu et al., GCN 46338; Corcoran et al., GCN 46340 ) is "
        "detected in our images.",
    ),
    # A gamma-ray circular restating the VT position rounded to 0.01 deg, next
    # to the VT error.
    46369: _rec(
        46369,
        "GRB 261122B",
        "GRB 261122B: SVOM/GRM observation",
        "SVOM/GRM was triggered in-flight by GRB 261122B at 2026-11-22T22:46:54.400 (T0), which "
        "is also detected by SVOM/ECLAIRs (Bernardini et al., GCN 46336; Dinatolo et al., GCN "
        "46365). \n\n"
        "In addition, the position of this burst, as determined by SVOM/VT (RA = 3.97 deg, Dec "
        "= -38.83 deg, Error = 0.50 arcsec, GCN #46338), is located at about 38 degrees from "
        "the SVOM optical axis, which is inside the ECLAIRs field of view.",
    ),
    46371: _rec(
        46371,
        "GRB 261122B",
        "GRB 261122B: SOAR optical detection at T0+3.2 days",
        "We observed the field of GRB 261122B (SVOM/ECLAIRs, GCN 46336; SVOM/GRM: Luo et al., "
        "GCN 46369; optical counterpart: Wu et al., GCN 46338) with the 4.1-m SOAR telescope.\n\n"
        "The optical afterglow is detected at\n\n"
        "  RA, Dec = 00:15:53.72, -38:49:41.6 (J2000) = 3.973846, -38.828221 (deg)\n\n"
        'with an uncertainty of 0.2", which is 0.16" from the SVOM/VT position (Wu et al., '
        "GCN 46338).",
    ),
}


def _aggregate(seed: int, db: dict[int, dict[str, Any]]) -> SkyPortalActions:
    return aggregate_event(
        gather_by_xref(seed, db.get), RegexExtractor(), default_instrument_id=4, group_ids=[1]
    )


def test_coordinates_rounded_to_two_decimals_are_good_to_18_arcsec() -> None:
    written = "RA = 3.97 deg, Dec = -38.83 deg, Error = 0.50 arcsec"
    assert coordinate_quantum_deg(3.97, -38.83, written) == pytest.approx(0.005)
    # Sexagesimal coordinates carry their own precision; with no text there is
    # nothing to say how they were written.
    assert coordinate_quantum_deg(3.973875, -38.828194, "R.A. = 00h15m53.73s") == 0.0
    assert coordinate_quantum_deg(3.97, -38.83, None) == 0.0


def test_the_vt_position_beats_an_mxt_position_gathered_first() -> None:
    """Seed 46341 gathers the 29-arcsec MXT circular ahead of the VT one."""
    actions = _aggregate(46341, GRB261122B)
    assert actions.source is not None
    assert _arcsec(actions.source.ra, actions.source.dec, *VT_261122B) < 0.5
    assert actions.source.refined
    assert actions.source.position_error == pytest.approx(0.5 / 3600)


def test_a_position_rounded_to_0_01_deg_never_beats_the_one_it_rounds() -> None:
    """GCN 46369 quotes the VT error beside the VT position rounded to 0.01 deg."""
    actions = _aggregate(46369, GRB261122B)
    assert actions.source is not None
    assert _arcsec(actions.source.ra, actions.source.dec, *VT_261122B) < 0.5


def test_a_rounded_position_alone_is_not_optical_grade() -> None:
    extraction = RegexExtractor().extract(
        Circular(
            circular_id=46369,
            subject=GRB261122B[46369]["subject"],
            body=GRB261122B[46369]["body"],
            event_id="GRB 261122B",
        )
    )
    source = to_actions(extraction).source
    assert source is not None
    assert not source.refined  # 18 arcsec of rounding, whatever error is quoted


def test_an_x_ray_position_never_moves_the_source() -> None:
    """The stream as it arrived: the MXT circular, the VT counterpart, circulars
    gathering both in other orders, a rounded restatement, then SOAR's 0.2 arcsec.

    The branch moved the source to MXT (46341), to (3.97, -38.83) (46369) and
    back (46371). It may only ever move onto something strictly better.
    """
    poster = _Recorder()
    run(
        iter(GRB261122B[c] for c in sorted(GRB261122B)),
        extractor=RegexExtractor(),
        poster=poster,
        fetch=GRB261122B.get,
        group_ids=[1],
        default_instrument_id=4,
    )
    created = next(
        req["payload"] for plan in poster.plans for req in plan if req["path"] == "/sources"
    )
    assert _arcsec(created["ra"], created["dec"], *VT_261122B) < 0.5
    moves = _moves(poster.plans)
    # The first sight of a counterpart-grade position also moves a source that
    # may already exist elsewhere; after that, only SOAR's better one does.
    assert len(moves) == 2
    assert _arcsec(*moves[0][1:], *VT_261122B) < 0.5
    assert _arcsec(*moves[1][1:], *SOAR_261122B) < 0.1
    assert all(_arcsec(*m[1:], *MXT_261122B) > 10 for m in moves)


# ---- GRB 261113A: a 47-arcsec MXT box gathered ahead of the VT position -----

GRB261113A = {
    46244: _rec(
        46244,
        "GRB 261113A",
        "GRB 261113A: SVOM detection of a bright burst",
        "At 2026-11-13T14:31:02 UTC (T0), SVOM/ECLAIRs triggered and located the gamma-ray "
        "burst GRB 261113A (SVOM burst-id sb26111302).\n\n"
        "SVOM/MXT began observing the field at 2026-11-13T14:33:13 UTC, 131 seconds after T0. "
        "Using onboard processed data we found an uncatalogued X-ray source located at R.A., "
        "Dec. 346.3133, 5.1560 degrees:\n"
        "R.A. (J2000) = 23h05m15s\n"
        "Dec. (J2000) = 5d09m21s\n"
        "with a 90% C.L. radius of 47 arcseconds.\n",
    ),
    46252: _rec(
        46252,
        "GRB 261113A",
        "GRB 261113A: SVOM/VT optical observation from VHF data",
        "After the trigger by SVOM/ECLAIRs (sb26111302) at 2026-11-13T14:31:02 UTC (T0), SVOM "
        "performed an automatic slew on the burst location (Saccardi, GCN 46244).\n"
        "From a preliminary analysis of the 1-bit subimage and source list downloaded via VHF "
        "network, one credible candidate is identified, the details of which are presented "
        "below.\n"
        "The position of this candidate is R.A., Dec. 346.32057, 5.17185 degrees, "
        "corresponding to:\n\n"
        "R.A. (J2000) =  23h05m16.93s    \n\n"
        "Dec. (J2000) = +05d10m18.6s \n\n"
        "with an uncertainty of 0.50 arcsec.",
    ),
    46253: _rec(
        46253,
        "GRB 261113A",
        "GRB 261113A: Optical detection with 60cm Panzhihua Telescope",
        "We observed the GRB 261113A field detected by SVOM/ECLAIRs (Saccardi et al., GCN "
        "46244). The observations were initiated at 2026-11-13T16:06:31.98 (~1.59 hours after "
        "the trigger) with the 60cm Panzhihua Telescope located at the Sichuan South Observatory "
        "(SSO), China.\n\n"
        "We clearly detect the optical counterpart (Wu et al., GCN 46252) in the stacked image.",
    ),
}


def test_the_seed_that_gathers_the_mxt_box_first_still_picks_the_vt_position() -> None:
    actions = _aggregate(46253, GRB261113A)
    assert actions.source is not None
    assert _arcsec(actions.source.ra, actions.source.dec, 346.320542, 5.171833) < 0.5


# ---- GRB 261104A: six EP-FXT sources, none of them the optical candidate ----

GRB261104A = {
    46150: _rec(
        46150,
        "GRB 261104A",
        "GRB 261104A: SVOM detection of burst",
        "At 2026-11-04T20:36:44 UTC (T0), SVOM/ECLAIRs triggered and located the gamma-ray "
        "burst GRB 261104A (SVOM burst-id sb26110402).\n\n"
        "The localization of the best alert is R.A., Dec. 6.2999, -54.4612 degrees:\n"
        "R.A. (J2000) = 0h25m11.98s\n"
        "Dec. (J2000) = -54d27m40.50s\n"
        " with a 90% confidence level (C.L.) radius of 9.81 arcmin (including systematic error "
        "of 2 arcmin added in quadrature).",
    ),
    46164: _rec(
        46164,
        "GRB 261104A",
        "GRB 261104A: DECam Detection of an Optical Counterpart Candidate",
        "We observed the field of GRB 261104A, detected by SVOM/ECLAIRs (Bernardini et al., GCN "
        "46150; SVOM burst-id sb26110402), using the Dark Energy Camera (DECam) on the 4-m "
        "Blanco telescope at CTIO.\n\n"
        "We identify an optical transient candidate, AT 2026aigl, at the following coordinates:"
        "\n\nRA (J2000): 6.336822 deg \\\nDec (J2000): -54.412962 deg\n\n"
        "The candidate lies approximately 3.17 arcmin from the SVOM/ECLAIRs localization "
        "center, within the reported 9.81 arcmin 90% confidence region.",
    ),
    46166: _rec(
        46166,
        "GRB 261104A",
        "GRB 261104A：EP-FXT follow-up observation",
        "EP-FXT performed a follow-up observation of GRB 261104A, detected by SVOM/ECLAIRs "
        "(Bernardini et al., GCN 46150), which was also observed in optical by DECam (Davis et "
        "al., GCN 46164).\n\n"
        "On-ground analysis of the EP-FXT data found six uncataloged X-ray source within the "
        "SVOM/ECLAIRs error region (Bernardini et al., GCN 46150). None of these sources has a "
        "position consistent with that of the optical counterpart candidate. The preliminary "
        "results for the X-ray source are as follow: \n\n"
        "Source 1: EPF_J002511.2-542737\n"
        "R.A., Decl. (J2000) = 6.2972, -54.4603 deg \n"
        "Localization error radius = 10 arcsec 0.5-10 keV \n\n"
        "Source 2: EPF_J002543.1-543011\n"
        "R.A., Decl. (J2000) = 6.4296, -54.5032 deg \n"
        "Localization error radius = 10 arcsec 0.5-10 keV \n",
    ),
}


def test_an_optical_candidate_with_no_stated_error_beats_an_x_ray_source() -> None:
    """Seed 46166 put the source 189 arcsec away, on FXT 'Source 1'."""
    actions = _aggregate(46166, GRB261104A)
    assert actions.source is not None
    assert _arcsec(actions.source.ra, actions.source.dec, 6.336822, -54.412962) < 0.1


# ---- EP261220a / EP261221a: what coordinates with no error are of ------------

EP_RECORDS = {
    46535: _rec(
        46535,
        "EP261220a",
        "EP261220a: refined analysis of the EP-WXT and follow-up EP-FXT observations",
        "The on-ground analysis of the FXT data detected an uncatalogued X-ray source at R.A. = "
        "96.43735 deg, DEC = 64.5167 deg (J2000), with an uncertainty of 10 arcsec in radius "
        "(90% C.L., including statistical and systematic uncertainties).",
    ),
    # Restates the 3-arcmin WXT centre as the centre of its field.
    46536: _rec(
        46536,
        "EP261220a",
        "EP261220a: Xinglong optical upper limit",
        "We observed the field of the Einstein Probe (EP) fast X-ray transient EP261220a / "
        "EP-WXT trigger 01709323380 (Wu et al., GCN 46524) with the Tsinghua-NAOC 0.8-m "
        "telescope (TNT) at Xinglong Observatory, NAOC. Our observations started at "
        "2026-12-20T13:23:12 UT and consisted of three consecutive 300-s exposures in the g "
        "band, centered on the EP-WXT position (R.A. = 06:25:39.36, Dec. = +64:33:21.6; J2000). "
        "(Shi et al., GCN 46535)",
    ),
    46548: _rec(
        46548,
        "EP261221a",
        "EP261221a: J-band infrared counterpart candidate by the SYSU 80cm infrared telescope",
        "In the stacked image, we detect a point-like near-infrared source at the following "
        "coordinates (J2000):\nRA = 02:15:48.5 (33.9522 deg) \nDec = +17:45:48.5 (+17.7635 deg)",
    ),
    46562: _rec(
        46562,
        "EP261221a",
        "EP261221a: refined analysis of the EP-WXT and follow-up EP-FXT observations",
        "Follow-up observations were reported by Zhou et al. (GCN 46548). The on-ground "
        "analysis of the FXT data identified an uncatalogued X-ray source at the position of "
        "R.A. = 33.9529 deg, Dec. = 17.7637 deg (J2000), with an uncertainty of 10 arcsec in "
        "radius (90% C.L., including statistical and systematic uncertainties).",
    ),
}


def test_a_counterparts_own_coordinates_beat_the_fxt_position() -> None:
    """EP261221a sat on the NIR counterpart until GCN 46562 moved it to FXT."""
    actions = _aggregate(46562, EP_RECORDS)
    assert actions.source is not None
    assert _arcsec(actions.source.ra, actions.source.dec, 33.952083, 17.763472) < 0.1
    assert actions.source.refined


def test_a_restated_x_ray_field_centre_never_beats_a_stated_error() -> None:
    actions = _aggregate(46536, EP_RECORDS)
    assert actions.source is not None
    assert (actions.source.ra, actions.source.dec) == (96.43735, 64.5167)
    assert not actions.source.refined  # 10 arcsec is no counterpart position


def test_a_restated_x_ray_field_centre_alone_is_never_refined() -> None:
    actions = aggregate_event([EP_RECORDS[46536]], RegexExtractor())
    assert actions.source is not None
    assert not actions.source.refined
    assert actions.source.position_error is not None
    assert actions.source.position_error > OPTICAL_GRADE_ERROR_DEG


# ---- a region named on the way to the coordinates of a source found in it ----

GRB250704A = {
    40950: _rec(
        40950,
        "GRB 250704A",
        "GRB 250704A: Swift-XRT afterglow detection",
        "A bright, fading source is detected inside the\nSVOM/ECLAIRs error region (Cao et al., "
        "GCN 40934), which we propose as\nthe GRB afterglow. Using 2029 s of PC mode data and 2 "
        "UVOT images, we\nfind an enhanced XRT position (using the XRT-UVOT alignment and\n"
        "matching UVOT field sources to the USNO-B1 catalogue): RA, Dec =\n17.19414, -17.32397 "
        "which is equivalent to:\n\nRA (J2000): 01h 08m 46.59s\nDec(J2000): -17d 19' 26.3\"\n\n"
        "with an uncertainty of 2.8 arcsec (radius, 90% confidence).\n",
    ),
    40953: _rec(
        40953,
        "GRB 250704A",
        "GRB 250704A: VLT/X-shooter afterglow discovery and spectroscopic redshift z = 1.091",
        "In images taken with the acquisition camera, we clearly detect a source inside the "
        "error circle of the Swift/XRT X-ray afterglow (Osborne et al., GCN 40950) at "
        "coordinates (J2000):\n\n\nRA = 01:08:46.69\nDec = -17:19:25.87\n\n\nThe source is well "
        "detected in the g, r, and z bands, and we measure a magnitude r = 20.48 +- 0.05 AB.\n",
    ),
}
EP250416A = {
    40154: _rec(
        40154,
        "EP250416a",
        "EP250416a: Einstein Probe detection of an X-ray transient",
        "A follow-up observation with the Follow-up X-ray Telescope (FXT) was performed "
        "automatically. Within the WXT error circle, an uncatalogued X-ray source was detected "
        "at R.A. = 256.4228 deg, DEC = 25.7755 deg (J2000) with an uncertainty of 20 arcsec in "
        "radius (90% C.L. statistical and systematic).\n",
    ),
    40160: _rec(
        40160,
        "EP250416a",
        "EP250416a: Gemini South-GMOS optical counterpart",
        "We observed the field of the Einstein Probe (EP) transient EP250416a (Zhao et al., GCN "
        "40154) using the Gemini South-GMOS in imaging mode.\n\nConsistent with the position of "
        "the X-ray source detected by XRT (target ID 19721, PI J. Kennea; "
        "https://www.swift.ac.uk/EP/) and the EP/FXT localization, we notice a source at "
        "coordinates measured from the WCS-calibrated Gemini image:\n\n\nRA = 17:05:40.83\n"
        "Dec = +25:46:31.5\n\n\nThis source had magnitude r = 22.8 +/- 0.1 (AB).\n",
    ),
}
EP250125A = {
    39027: _rec(
        39027,
        "EP250125a",
        "EP250125a: Gemini-South optical afterglow discovery and redshift z = 2.89",
        "A point-like object not present in the archival Pan-STARRS images of the field is "
        "detected in both filters at coordinates (J2000), well within the 3 arcmin-radius WXT "
        "error circle:\n\n\nRA = 11:41:27.39\nDec = -21:42:51.5\n\n\nFor this object, we measure "
        "an AB magnitude r = 21.60 +- 0.03.\n",
    ),
    39028: _rec(
        39028,
        "EP250125a",
        "EP250125a: a new X-ray transient detected by Einstein Probe",
        "An autonomous observation was performed by the Follow-up X-ray Telescope (FXT) about "
        "two minutes later. An uncatalogued source was detected at R.A. = 175.3639, DEC = "
        "-21.7138 (J2000) with an uncertainty of about 20 arcsec (radius, 90% C.L. statistical "
        "and systematic), which is consistent with the optical conterpart reported by Levan et "
        "al., GCN 39027.\n",
    ),
}


@pytest.mark.parametrize(
    ("seed", "db", "optical"),
    [
        pytest.param(40953, GRB250704A, (17.194542, -17.323853), id="40953-inside-the-xrt-circle"),
        pytest.param(40160, EP250416A, (256.420125, 25.775417), id="40160-consistent-with-fxt"),
        pytest.param(39028, EP250125A, (175.364125, -21.714306), id="39027-well-within-wxt"),
    ],
)
def test_a_source_found_inside_an_x_ray_circle_is_placed_at_its_own_coordinates(
    seed: int, db: dict[int, dict[str, Any]], optical: tuple[float, float]
) -> None:
    """Read as the region's centre, each optical counterpart got the 72-arcsec
    stand-in and the 2.8-20 arcsec X-ray position won."""
    actions = _aggregate(seed, db)
    assert actions.source is not None
    assert _arcsec(actions.source.ra, actions.source.dec, *optical) < 0.5
    assert actions.source.refined


@pytest.mark.parametrize(
    ("cid", "subject", "body"),
    [
        pytest.param(
            39065,
            "Swift GRB 250129A: Global MASTER-Net OT detection",
            "On our second (60s exposure)  set , obtained 296 sec after tigger time at "
            "2025-01-29 04:50:05 UT, we  found 1 optical transient within Swift error-box "
            "(ra=198.683 dec=5.03833 r=0.05) brighter than  18.3.\n",
            id="39065-the-error-box-in-brackets",
        ),
        pytest.param(
            40132,
            "EP250227a: Further NOT optical observations",
            "In our April 5 observation, one faint object is detected inside the EP/FXT error "
            "circle (at coordinates RA = 13:36:34.67, Dec = -13:49:23.18, magnitude r = 24.52 +- "
            "0.23 AB). Its probability of a chance association with the X-ray localization is "
            "large.\n",
            id="40132-a-bracket-after-the-circle",
        ),
        pytest.param(
            43553,
            "EP260128a: Liverpool Telescope optical observations and possible counterpart",
            "In the r’ stack and within the EP/FXT localisation, we tentatively identify a low "
            "significance source at a position\n\nRA 08:33:18.17 (128.32569 deg)\nDec "
            "-10:16:19.3 (-10.27202 deg)\n\nThe source is detected to ~2.6-sigma.\n",
            id="43553-tentative",
        ),
        pytest.param(
            41000,
            "GRB 250706A: SAO RAS optical observations",
            "In the XRT error circle (Moss et al., GCN 40988) we detected a bright \nstellar-like "
            "source with the coordinates R.A. = 18:56:04.3, \nDec. = +32:19:13.5 (J2000.0) also "
            "presented in the archival images.\n",
            id="41000-an-archival-star",
        ),
        pytest.param(
            40360,
            "GRB 250506A: TRT optical observations",
            "Within the Swift/XRT error circle (https://www.swift.ac.uk/SVOM/SVOM_FIELD00014/), a "
            "brightening, catalogued, and seemingly round source is detected at coordinates\n\n\n"
            "R.A. (J2000) = 14:38:34.03\nDec. (J2000) = +29:13:02.10\n",
            id="40360-a-catalogued-qso",
        ),
    ],
)
def test_coordinates_a_find_does_not_vouch_for_stay_the_regions(
    cid: int, subject: str, body: str
) -> None:
    actions = aggregate_event([_rec(cid, None, subject, body)], RegexExtractor())
    assert actions.source is not None
    assert actions.source.position_error == pytest.approx(MAX_SOURCE_POSITION_ERROR_DEG)
    assert not actions.source.refined


# ---- gamma-ray localizations quoted without their error --------------------

GRB251117A = {
    42729: _rec(
        42729,
        "GRB 251117A",
        "GRB 251117A: Fermi-LAT detection",
        "The best LAT on-ground location is found to be:\n\nRA, Dec = 331.30, 5.57 (J2000)\n\n"
        "with an error radius of 0.72 deg (90 % containment, statistical error only).\n",
    ),
    42731: _rec(
        42731,
        "GRB 251117A",
        "GRB 251117A: SVOM/GRM observation of a short burst",
        "In addition, the position of this burst, as determined by Fermi/LAT (RA=331.30, Dec = "
        "5.57, GCN #42729), is located at about 39.52 degrees from the SVOM optical axis, which "
        "is inside the ECLAIRs field of view.\n",
    ),
}


def test_a_localization_restated_without_its_error_places_no_source() -> None:
    actions = _aggregate(42731, GRB251117A)
    assert actions.source is None
    assert any("error region (0.720 deg)" in c for c in actions.comments)


@pytest.mark.parametrize(
    ("cid", "subject", "body"),
    [
        pytest.param(
            43854,
            "GRB 260226A: NuSTAR detection of bright prompt emission",
            "The Fermi/LAT localization (Depalo et al., GCN Circ. 43844) at RA =  42.05, Dec = "
            "8.033 implies an offset from the NuSTAR boresight of 91-deg.\n",
            id="43854-the-lat-localization",
        ),
        pytest.param(
            44470,
            "GRB 260504B: SVOM/GRM spectral analysis",
            "With the localization of ECLAIRs (RA= 351.2451 deg, DEC= -80.3291 deg, GCN#44454), "
            "the time-averaged spectrum from T0+0.10 to T0+0.34 s can be fitted by a power law.\n",
            id="44470-the-localization-of-eclairs",
        ),
        pytest.param(
            39041,
            "GRB 250127A: SVOM detection of a long burst",
            "The localization of the best Alert is RA, Dec = 169.589, 3.346 (J2000). The "
            "uncertainty on this position is 4.8 arcminutes at 90% C.L. which includes 2 "
            "arcminutes of systematic uncertainty in quadrature.\n",
            id="39041-the-uncertainty-on-this-position",
        ),
    ],
)
def test_a_gamma_ray_localization_places_no_source(cid: int, subject: str, body: str) -> None:
    actions = aggregate_event([_rec(cid, None, subject, body)], RegexExtractor())
    assert actions.source is None


# ---- the consumer's position memory ----------------------------------------


def _upsert(
    error: float,
    refined: bool = True,
    *,
    ra: float = 1.0,
    dec: float = 2.0,
    stated: bool = True,
    witnesses: tuple[tuple[float, float, float], ...] = (),
) -> SkyPortalActions:
    return SkyPortalActions(
        source=SourceUpsert(
            id="GRB1",
            ra=ra,
            dec=dec,
            refined=refined,
            position_error=error,
            error_stated=stated,
            witnesses=witnesses,
        ),
        photometry=[],
        redshift=None,
        comments=[],
        skipped_rows=0,
    )


def _source(actions: SkyPortalActions) -> SourceUpsert:
    assert actions.source is not None
    return actions.source


ARCSEC = 1.0 / 3600


def test_a_move_needs_a_strictly_better_position_than_the_one_in_place() -> None:
    placed: dict[str, Placement] = {}
    first = gate_position_moves(_upsert(0.5 * ARCSEC), placed)
    assert _source(first).refined  # nothing known yet
    remember_positions(placed, first)
    same = gate_position_moves(_upsert(0.5 * ARCSEC), placed)
    assert not _source(same).refined
    assert _source(same).exists  # held: its upsert sends no position
    better = gate_position_moves(_upsert(0.2 * ARCSEC), placed)
    assert _source(better).refined
    remember_positions(placed, better)
    assert placed["GRB1"].error == pytest.approx(0.2 * ARCSEC)


def test_an_unmoved_upsert_does_not_lower_the_bar() -> None:
    placed = {"GRB1": Placement(1.0, 2.0, 10.0 * ARCSEC)}
    coarser = gate_position_moves(_upsert(29.0 * ARCSEC, refined=False), placed)
    remember_positions(placed, coarser)
    assert placed == {"GRB1": Placement(1.0, 2.0, 10.0 * ARCSEC)}


def test_a_finer_x_ray_position_moves_a_source_placed_at_a_coarser_one() -> None:
    """EP261122a sat at the 20-arcsec FXT position of its detection circular
    for good: only a counterpart-grade position was allowed to move it, so the
    10-arcsec refined FXT position never did."""
    placed = {"GRB1": Placement(1.0, 2.0, 20.0 * ARCSEC)}
    finer = gate_position_moves(_upsert(10.0 * ARCSEC, refined=False), placed)
    assert _source(finer).refined
    remember_positions(placed, finer)
    assert placed["GRB1"].error == pytest.approx(10.0 * ARCSEC)
    # The same error again, or a coarser one, moves nothing.
    for error in (10.0, 15.0):
        again = gate_position_moves(_upsert(error * ARCSEC, refined=False), placed)
        assert not _source(again).refined


def test_a_source_at_counterpart_grade_moves_only_onto_a_better_counterpart() -> None:
    placed = {"GRB1": Placement(1.0, 2.0, 1.0 * ARCSEC)}
    x_ray = gate_position_moves(_upsert(10.0 * ARCSEC, refined=False), placed)
    assert not _source(x_ray).refined
    optical = gate_position_moves(_upsert(0.5 * ARCSEC), placed)
    assert _source(optical).refined


def test_a_source_nothing_is_known_about_moves_only_onto_a_counterpart() -> None:
    """With no memory of where a source sits it may already be on its
    counterpart: an X-ray position, however fine, must not move it."""
    x_ray = gate_position_moves(_upsert(10.0 * ARCSEC, refined=False), {})
    assert not _source(x_ray).refined
    assert not _source(x_ray).exists


def test_a_source_held_with_no_stored_error_never_moves() -> None:
    """An object created without ra_err, by an older run or another pipeline,
    may sit on its counterpart; nothing says a new position is better."""
    for where in (UNKNOWN_PLACEMENT, Placement(1.0, 2.0, None)):
        optical = gate_position_moves(_upsert(0.1 * ARCSEC), {"GRB1": where})
        assert not _source(optical).refined
        assert _source(optical).exists


def test_a_source_skyportal_lacks_is_created_where_its_upsert_says() -> None:
    created = gate_position_moves(_upsert(0.5 * ARCSEC), {}, absent={"GRB1"})
    assert not _source(created).refined  # the POST places it; nothing to PATCH
    assert SkyPortalPoster().post(created) == [
        {
            "method": "POST",
            "path": "/sources",
            "payload": {
                "id": "GRB1",
                "ra": 1.0,
                "dec": 2.0,
                "ra_err": 0.5 * ARCSEC,
                "dec_err": 0.5 * ARCSEC,
            },
        }
    ]


def test_a_held_source_is_upserted_without_a_position_and_moved_with_its_error() -> None:
    """SkyPortal keeps a stored position on upsert but re-indexes its healpix to
    whatever ra/dec is posted, so a held source's upsert sends none."""
    held = {"GRB1": Placement(1.0, 2.0, 1.0 * ARCSEC)}
    moved = gate_position_moves(_upsert(0.5 * ARCSEC, ra=1.0001), held)
    plan = SkyPortalPoster().post(moved)
    assert plan[0]["payload"] == {"id": "GRB1"}
    assert plan[-1] == {
        "method": "PATCH",
        "path": "/sources/GRB1",
        "payload": {"ra": 1.0001, "dec": 2.0, "ra_err": 0.5 * ARCSEC, "dec_err": 0.5 * ARCSEC},
        "optional": True,
    }


def test_the_stored_error_is_read_from_skyportals_record() -> None:
    record = {"id": "GRB1", "ra": 1.0, "dec": 2.0, "ra_err": 0.5 * ARCSEC, "dec_err": 0.4 * ARCSEC}
    assert placement_of(record) == Placement(1.0, 2.0, 0.5 * ARCSEC)
    assert placement_of({"id": "GRB1", "ra": 1.0, "dec": 2.0}).error is None
    assert placement_of({"ra": 1.0, "dec": 2.0, "ra_err": 0.0, "dec_err": 0.0}).error is None


# Two counterpart positions 16 arcsec apart, and a witness at the first one.
_HERE = (13.035258, 24.191925)
_THERE = (13.035258, 24.196422)


def test_a_better_position_far_off_moves_the_source_only_when_nothing_backs_where_it_is() -> None:
    held = {"GRB1": Placement(*_HERE, 0.37 * ARCSEC)}
    alone = gate_position_moves(_upsert(0.2 * ARCSEC, ra=_THERE[0], dec=_THERE[1]), held)
    assert _source(alone).refined
    backed = gate_position_moves(
        _upsert(0.2 * ARCSEC, ra=_THERE[0], dec=_THERE[1], witnesses=((*_HERE, 1.0 * ARCSEC),)),
        held,
    )
    assert not _source(backed).refined
    # A coarse witness that fits both positions takes no side.
    neutral = gate_position_moves(
        _upsert(0.2 * ARCSEC, ra=_THERE[0], dec=_THERE[1], witnesses=((*_HERE, 20.0 * ARCSEC),)),
        held,
    )
    assert _source(neutral).refined


def test_an_unstated_error_never_relocates_a_source() -> None:
    held = {"GRB1": Placement(*_HERE, 1.9 * ARCSEC)}
    guess = gate_position_moves(
        _upsert(1.0 * ARCSEC, ra=_THERE[0], dec=_THERE[1], stated=False), held
    )
    assert not _source(guess).refined
    # Within the errors it still refines the position.
    near = gate_position_moves(
        _upsert(1.0 * ARCSEC, ra=_HERE[0], dec=_HERE[1] + 0.5 * ARCSEC, stated=False), held
    )
    assert _source(near).refined


def test_an_error_at_the_ceiling_bounds_no_better_position() -> None:
    """The stand-in for an unstated, non-counterpart error is a rank: GCN
    39043's minor planet gave GRB 250127A a position 172 arcsec from GCN
    39056's XRT source."""
    held = {"GRB1": Placement(169.67542, 3.35944, MAX_SOURCE_POSITION_ERROR_DEG)}
    xrt = gate_position_moves(_upsert(8.6 * ARCSEC, refined=False, ra=169.6282, dec=3.3518), held)
    assert _source(xrt).refined


EP261122A = {
    46331: _rec(
        46331,
        "EP261122a",
        "EP261122a: Einstein Probe detection of an X-ray transient",
        "We report on the detection of an X-ray transient by the Wide-field X-ray Telescope "
        "(WXT) on board the Einstein Probe (EP) mission, designated EP261122a. The transient "
        "triggered EP-WXT (ID: 01799322834) at 2026-11-22T06:12:37 (UTC). The WXT position of "
        "the source is R.A. = 49.298 deg, DEC = 16.456 deg (J2000) with an uncertainty of 3 "
        "arcmin in radius (90% C.L. statistical and systematic).\n\n"
        "A follow-up observation with the Follow-up X-ray Telescope (FXT) was performed "
        "automatically. Within the WXT error circle, an uncatalogued X-ray source was detected "
        "at R.A. = 49.3112 deg, DEC = 16.4443 deg (J2000) with an uncertainty of 20 arcsec in "
        "radius (90% C.L. statistical and systematic).",
    ),
    46350: _rec(
        46350,
        "EP261122a",
        "EP261122a: Near-infrared upper limits with MDM/MIRAGE",
        "We observed the field of EP261122a (Zheng et al., GCN 46331) in the near-infrared J and "
        "Hs bands with the MDM InfraRed Astronomy inGaas Experiment (MIRAGE) instrument on the "
        "MDM 1.3 m telescope.\n\n"
        "Observations began at 2026-11-22T10:03:48 (+3.86 hours after the EP trigger) in the J "
        "band and 2026-11-22T10:27:16 (+4.24 hours) in the Hs band, lasting 1080 s in J and "
        "1620 s in Hs. We do not detect any new source within the FXT localization error "
        "circle, setting the following 5-sigma upper limits in AB magnitudes: J > 19.93, "
        "Hs > 19.45.",
    ),
    46366: _rec(
        46366,
        "EP261122a",
        "EP261122a: refined analysis of the EP-WXT and EP-FXT observations",
        "The fast X-ray transient EP261122a triggered the Wide-field X-ray Telescope (WXT) on "
        "board the Einstein Probe (EP) mission (Zheng et al., GCN "
        "[46331](https://gcn.nasa.gov/circulars/46331)), and followed by several optical "
        "telescopes (Mo et al., GCN [46350](https://gcn.nasa.gov/circulars/46350)). The "
        "refined analysis of the WXT data shows that the event started at "
        "T0=2026-11-22T06:09:52 (UTC) and lasted for 170 s with a single pulse, before the "
        "observation was interrupted by the autonomous follow-up observation. The average WXT "
        "0.5-4 keV spectrum can be fitted with an absorbed power law with a fixed Galactic "
        "hydrogen column density of 1.11 x 10^21 cm^-2 and a photon index of 1.30 "
        "(-0.45/+0.48). The derived average unabsorbed 0.5-4 keV flux is 3.13 (-0.80/+0.99) x "
        "10^(-10) erg/s/cm^2.\n\n"
        "The autonomous observation by the Follow-up X-ray Telescope (FXT) was performed at "
        "2026-11-22T07:17:14 (UTC, T0+4042 s). The exposure time of this observation is 2215 s. "
        "The on-ground analysis shows that an uncatalogued source was detected at R.A., Dec. = "
        "49.3135, 16.4448 deg (J2000) with an uncertainty of about 10 arcsec (radius, 90% C.L. "
        "statistical and systematic).\n\n"
        "The second follow-up observation by FXT observed the field of EP261122a for 2964 "
        "seconds starting at 2026-11-24T10:21:26 (UTC, T0+52.19 h). No significant X-ray source "
        "is detected within the uncertainty of 3 arcmin in radius (90% C.L. statistical and "
        "systematic) down to a 0.5-10 keV upper limit of 4e-14 erg/cm2/s at the 90% confidence "
        "level.",
    ),
}
FXT_20 = (49.3112, 16.4443)
FXT_10 = (49.3135, 16.4448)


def _ep261122a_stream(
    exists: Callable[[str], bool] | None = None,
) -> tuple[_Recorder, dict[str, Placement]]:
    poster = _Recorder()
    placed: dict[str, Placement] = {}
    for cid in (46331, 46350, 46366, 46350):
        process_circular(
            EP261122A[cid],
            extractor=RegexExtractor(),
            poster=poster,
            fetch=EP261122A.get,
            group_ids=[1],
            default_instrument_id=4,
            seen={},
            known_ids={},
            placed=placed,
            exists=exists,
        )
    return poster, placed


def test_the_refined_fxt_position_moves_the_source_the_run_placed() -> None:
    poster, placed = _ep261122a_stream()
    created = next(
        req["payload"] for plan in poster.plans for req in plan if req["path"] == "/sources"
    )
    assert (created["ra"], created["dec"]) == FXT_20
    assert created["ra_err"] == pytest.approx(20.0 / 3600)
    # 46366 moves it to the 10-arcsec position; 46350 seen again, gathering only
    # the 20-arcsec one, does not move it back.
    assert _moves(poster.plans) == [("/sources/EP261122a", *FXT_10)]
    assert placed == {"EP261122a": Placement(*FXT_10, pytest.approx(10.0 / 3600))}


def test_an_x_ray_position_never_moves_a_source_skyportal_already_had() -> None:
    """A source on SkyPortal before the run was not placed by its upsert, and
    may sit on its counterpart: with nothing to say where, the run must not
    move it at all."""
    poster, placed = _ep261122a_stream(exists=lambda obj_id: True)
    assert _moves(poster.plans) == []
    assert placed == {}
    upserts = [req["payload"] for plan in poster.plans for req in plan if req["path"] == "/sources"]
    assert upserts and all("ra" not in u for u in upserts)


# ---- what SkyPortal keeps: the stored position and its error ----------------


class _SkyPortal(_Recorder):
    """A recording poster that keeps what it writes, as SkyPortal does: an
    upsert of an object it holds changes nothing, a PATCH moves it."""

    def __init__(self) -> None:
        super().__init__()
        self.objs: dict[str, dict[str, Any]] = {}

    def post(self, actions: SkyPortalActions) -> list[dict[str, Any]]:
        plan = super().post(actions)
        for req in plan:
            payload = req["payload"]
            if (req["method"], req["path"]) == ("POST", "/sources"):
                if payload["id"] not in self.objs:
                    assert "ra" in payload, "a new object needs its position"
                    self.objs[payload["id"]] = dict(payload)
            elif req["method"] == "PATCH" and "ra" in payload:
                self.objs[req["path"].split("/")[2]].update(payload)
        return plan

    def stored(self, obj_id: str) -> dict[str, Any] | None:
        return self.objs.get(obj_id)


def _consume(sky: _SkyPortal, db: dict[int, dict[str, Any]], *batches: tuple[int, ...]) -> None:
    """Each batch is one consumer session: a restart comes between them."""
    for batch in batches:
        run(
            iter(db[c] for c in batch),
            extractor=RegexExtractor(),
            poster=sky,
            fetch=db.get,
            group_ids=[1],
            default_instrument_id=4,
            stored=sky.stored,
        )


GRB251013C = {
    42223: _rec(
        42223,
        "GRB 251013C",
        "GRB 251013C: SVOM/VT optical observation",
        "After the trigger by SVOM/ECLAIRs at 2025-10-13T17:39:42 UTC (T0), SVOM performed an "
        "automatic slew on the burst location (Rakotondrainibe et al., GCN 42222).\n\n"
        "VT_ID 117:\n"
        "  This bright candidate was flagged as a catalogued source but significantly brighter "
        "than its catalogued magnitude.\n"
        "  The position of this candidate is R.A., Dec. 345.8356, -0.2103 degrees, corresponding "
        "to:\n"
        "  R.A. (J2000) = 23h03m20.6s\n"
        "  Dec. (J2000) = -0d12m37.1s\n"
        "  with an uncertainty of 0.5 arcsec.\n"
        "  \n"
        "  | date-obs (UTC)       | mid-time   | exposure | band | mag(AB)      |\n"
        "  | 2025-10-13T17:44:04 | 6.85 min   | 6*50 sec | VT_B | 15.38 ± 0.01 |\n"
        "  | 2025-10-13T17:44:04 | 6.85 min   | 6*50 sec | VT_R | 14.76 ± 0.01 |\n",
    ),
    42243: _rec(
        42243,
        "GRB 251013C",
        "GRB 251013C: ALMA detection",
        "We observed GRB 251013C (Fermi GBM team, GCN 42221; Rakotondrainibe et al., GCN 42222) "
        "with the Atacama Large Millimeter/Submillimeter Array (ALMA) at 97.5 GHz beginning on "
        "2025 October 13 at 23:07 UT (5.5 hours after the burst).\n\n"
        "Preliminary analysis reveals a mm source with flux density of ~ 0.3 mJy at position:\n\n"
        "RA (J2000) = 23:03:20.56\n"
        "Dec (J2000) = -00:12:37.21\n\n"
        'with an uncertainty of 0.02" in each coordinate. This is consistent with the X-ray '
        "position (Rakotondrainibe et al., GCN 42222; Evans et al., GCN 42232) and optical "
        "position (Palmerio et al., GCN 42223; Masi et al., GCN 42228).",
    ),
    # The observers' own position, stated with no error, 20 arcsec from both.
    42251: _rec(
        42251,
        "GRB 251013C",
        "GRB 251013C: ABObservatory optical observations",
        "We observed the field of GRB 251013C, which was detected by Fermi GBM team (GCN "
        "42221) with the 30-cm automated telescope at ABObservatory (Rosarno, Italy) in V "
        "filter. \nThe observations began on 2025 october 13 at 20:56:53 UT, approximately "
        "2.38 hours after the trigger.\n\n"
        "From photometry, we detect the optical counterpart in our images at the following "
        "coordinates:\n"
        "R.A (J2000.0)  =  23 03 19.712\n"
        "Dec. (J2000.0) = -00 12 53.17\n\n"
        "From the full photometric sequence, we obtained a mean magnitude of V = 17.244 +/- "
        "0.213 at mean JD 2460962.42529 with SNR 14.98 (AB, calibrated with the GAIA DR3 on "
        "SIMBAD).\n",
    ),
}
ALMA_251013C = (345.835667, -0.210336)


def test_a_restart_never_moves_a_source_off_the_position_skyportal_keeps() -> None:
    """After a restart GCN 42251 moved GRB251013C 21 arcsec off the afterglow:
    the run's memory of how well it had placed the source was gone. SkyPortal
    keeps the error sent with the position, and the upsert of a source it
    holds sends no position at all."""
    sky = _SkyPortal()
    _consume(sky, GRB251013C, (42223, 42243), (42251,))
    assert len(sky.plans) == 3  # 42251 posts its V-band points
    held = sky.objs["GRB251013C"]
    assert _arcsec(held["ra"], held["dec"], *ALMA_251013C) < 0.1
    assert held["ra_err"] == pytest.approx(0.02 / 3600)
    last = sky.plans[-1]
    assert _moves([last]) == []
    assert next(r["payload"] for r in last if r["path"] == "/sources") == {
        "id": "GRB251013C",
        "group_ids": [1],
    }


def test_after_a_restart_a_position_with_no_stated_error_moves_nothing_it_contradicts() -> None:
    """Held at VT's 0.5 arcsec, GRB251013C is not moved by 42251's guess either."""
    sky = _SkyPortal()
    _consume(sky, GRB251013C, (42223,), (42251,))
    assert len(sky.plans) == 2
    held = sky.objs["GRB251013C"]
    assert _arcsec(held["ra"], held["dec"], 345.835833, -0.210306) < 0.5
    assert _moves(sky.plans) == []


def test_each_circular_asks_skyportal_about_a_source_once() -> None:
    calls: list[str] = []
    sky = _SkyPortal()

    def stored(obj_id: str) -> dict[str, Any] | None:
        calls.append(obj_id)
        return sky.stored(obj_id)

    sky.objs["EP251013a"] = {"id": "EP251013a", "ra": 345.835667, "dec": -0.210336}
    db = {**GRB251013C, 42243: {**GRB251013C[42243], "subject": "GRB 251013C / EP251013a: ALMA"}}
    process_circular(
        db[42243],
        extractor=RegexExtractor(),
        poster=sky,
        fetch=db.get,
        group_ids=[1],
        default_instrument_id=4,
        seen={},
        known_ids={},
        placed={},
        stored=stored,
    )
    # Alias resolution finds the event under its EP name; the position gate
    # asks again about that id, and the answer is the one already given.
    assert sorted(calls) == sorted(set(calls))
    assert "EP251013a" in calls
    assert next(r["payload"] for r in sky.plans[-1] if r["path"] == "/sources")["id"] == "EP251013a"


GRB250530A = {
    40577: _rec(
        40577,
        "GRB 250530A",
        "GRB 250530A: SVOM/COLIBRÍ (FM-GFT) optical counterpart candidate",
        "We observed from 2025-05-30 06:40:04 to 06:41:59 UTC (from 489 s after the burst "
        "onset) and obtained 3x30 s of exposure in the i-band in our first stack of images.\n\n"
        "We detect an uncatalogued source (after the image subtraction using Legacy "
        "Survey/PanSTARRS as template and) consistent with the ECLAIRs error circle (Wang et al., "
        "GCN Circ. 40576) at: \n\n"
        "RA(J2000) = 12:26:56.38 = 186.7349 degrees\n"
        "Dec(J2000) = -2:41:56.900 = -2.6991 degrees\n"
        "with an uncertainty of 0.5 arcsec.\n\n"
        "The preliminary magnitude derived for that source is:\n\n"
        "i = 19.49 +/- 0.07 mag\n",
    ),
    # 40578: "the source that we had identified was a known minor planet (2001 VE24)".
    40588: _rec(
        40588,
        "GRB 250530A",
        "GRB 250530A: TNG detection of a NIR source inside the Swift/XRT error circle",
        "Within the refined Swift/XRT error circle (Evans et al., GCN Circ. 40579; see also: "
        "https://www.swift.ac.uk/SVOM/SVOM_FIELD00017/Source1.php) a faint object is detected "
        "in the co-added image at the following coordinates:\n\n"
        "RA (J2000) = 12:26:50.53\n"
        "Dec (J2000) = -02:34:32.0\n"
        '+/- 0.3"\n',
    ),
    40598: _rec(
        40598,
        "GRB 250530A",
        "GRB 250530A: VLT/HAWK-I NIR counterpart fading",
        "We observed the near-infrared source reported by D'Avanzo et al. (GCN 40588), a "
        "candidate afterglow of GRB 250530A detected by SVOM/ECLAIRs (Wang et al., GCN 40576). "
        "We used the ESO VLT UT4 (Yepun) equipped with the HAWK-I near-infrared camera. We "
        "obtained a 20 min exposure in the J band, starting at 23:17:32 UT on 2025-05-31, i.e. "
        "1.7 days after the SVOM trigger.\n\n"
        "The near-infrared source is well detected in our image and we measured J = 21.65 +/- "
        "0.10 mag (Vega), calibrated against the 2MASS catalogue. This confirms the source as "
        "the NIR afterglow of GRB 250530A.",
    ),
}
TNG_250530A = (186.710542, -2.575556)


def test_a_better_position_moves_a_source_off_a_candidate_nothing_backs() -> None:
    """GCN 40577's candidate was a minor planet; the NIR afterglow 7.5 arcmin
    away disagrees with it, and no gathered circular puts the burst there."""
    sky = _SkyPortal()
    _consume(sky, GRB250530A, (40577,), (40598,))
    assert _moves(sky.plans)[-1][0] == "/sources/GRB250530A"
    held = sky.objs["GRB250530A"]
    assert _arcsec(held["ra"], held["dec"], *TNG_250530A) < 0.1
    assert held["ra_err"] == pytest.approx(0.3 / 3600)


GRB250625A = {
    40825: _rec(
        40825,
        "GRB 250625A",
        "GRB 250625A: Swift detection of a burst",
        "The XRT began observing the field at 16:06:56.2 UT, 119.8 seconds after\n"
        "the BAT trigger. Using promptly downlinked data we find an uncatalogued\n"
        "X-ray source with an enhanced position: RA, Dec 261.50871, 22.26763\n"
        "which is equivalent to:\n"
        "   RA(J2000)  = 17h 26m 02.09s\n"
        "   Dec(J2000) = +22d 16' 03.5\"\n"
        "with an uncertainty of 1.9 arcseconds (radius, 90% containment).",
    ),
    40839: _rec(
        40839,
        "GRB 250625A",
        "GRB 250625A: ABObservatory afterglow detection",
        "We observed the field of GRB 250625A, which was detected by Swift-BA (Ferro et al., GCN "
        "40825) and Fermi-GBM (GCN #40824) with the 30-cm automated telescope at ABObservatory "
        "(Rosarno, Italy) in clear filter.\n\n"
        "From photometry, we detect the optical counterpart in our images at the at the "
        "following coordinates:\n"
        "R.A (J2000.0)  =  17:26:01.56\n"
        "Dec. (J2000.0) = +22 16 12.3\n",
    ),
    40827: _rec(
        40827,
        "GRB 250625A",
        "GRB 250625A: Enhanced Swift-XRT position",
        "we find an astrometrically corrected X-ray\nposition (using the XRT-UVOT alignment and "
        "matching UVOT field sources\nto the USNO-B1 catalogue): RA, Dec = 261.50887, +22.26729 "
        "which is equivalent\nto:\n\nRA (J2000): 17h 26m 2.13s\nDec (J2000): +22d 16' 02.3\"\n\n"
        "with an uncertainty of 2.3 arcsec (radius, 90% confidence).\n",
    ),
    40828: _rec(
        40828,
        "GRB 250625A",
        "GRB 250625A: SAO RAS possible optical afterglow",
        "Withtin the enhanced XRT error circle (Beardmore et al., GCN 40827) \nwe detect single "
        "object with the coordinates:\n\nR.A. (J2000.0) =  17:26:02.1\nDec. (J2000.0) = "
        '+22:16:03.6\n +/- 0".3\nand brightness of R = 22.97 +/- 0.17, possible GRB OT.\n',
    ),
    40843: _rec(
        40843,
        "GRB 250625A",
        'GRB 250625A: Osservatorio Astronomico "Nastro Verde" optical observations: detection '
        "of an optical counterpart",
        "We have detected a faint source at the enhanced position reported by Swift Burst Alert "
        "Telescope (BAT) at following position\n\n\nRA (J2000.0)   17 26 02.13\nDec (J2000.0) "
        "+22 16 07.7\n",
    ),
    40848: _rec(
        40848,
        "GRB 250625A",
        "GRB 250625A: AbAO and INASAN Kislovodsk Optical Observations",
        "We observed the field of GRB 250625A (Ferro et al., GCN 40825; Beardmore et al., GCN "
        "40827) using the 0.7-meter AS-32 telescope of Abastumani Observatory (AbAO). We do not "
        "detect the optical afterglow reported/followed by (Moskvitin et al., GCN 40828; Ruocco "
        "et. al, GCN 40843) in the R-band co-add image.\n",
    ),
}


def test_a_position_the_gathered_xrt_one_contradicts_does_not_move_the_source() -> None:
    """GCN 40839 states no error, and its coordinates lie 11 arcsec off the
    1.9-arcsec XRT position the circular gathers."""
    sky = _SkyPortal()
    sky.objs["GRB250625A"] = {
        "id": "GRB250625A",
        "ra": 261.50871,
        "dec": 22.26763,
        "ra_err": 1.9 / 3600,
        "dec_err": 1.9 / 3600,
    }
    _consume(sky, GRB250625A, (40839,))
    held = sky.objs["GRB250625A"]
    assert _arcsec(held["ra"], held["dec"], 261.50871, 22.26763) < 0.1
    assert _moves(sky.plans) == []


def test_of_equally_good_positions_the_one_inside_the_others_wins() -> None:
    """GCN 40843's position, 4 arcsec off both XRT positions and GCN 40828's
    afterglow inside them, won on its subject's cue."""
    actions = _aggregate(40848, GRB250625A)
    assert actions.source is not None
    assert _arcsec(actions.source.ra, actions.source.dec, 261.50875, 22.267667) < 0.5


GRB250402A = {
    40014: _rec(
        40014,
        "GRB 250402A",
        "GRB 250402A: SVOM  detection of a burst",
        "MXT began observing the field at 2025-04-02T23:10:58 UTC, 183 seconds after Tb.\n\n"
        "Using onboard processed data we found an uncatalogued X-ray source located at R.A., "
        "Dec 213.3893, -5.9468 degrees:\n"
        "RA (J2000) = 14h13m33.44s\n"
        "DEC (J2000) = -5d56m48.59s\n"
        "with a 90% C.L. radius of 45 arcseconds(including 25 arcseconds systematic error added "
        "in quadrature).\n",
    ),
    40022: _rec(
        40022,
        "GRB 250402A",
        "GRB 250402A: VLT/FORS2 spectroscopic redshift z = 2.823",
        "We observed the afterglow of the SVOM/ECLAIRs GRB 250402A (Chen et al., GCN 40014; Xin "
        "et al., GCN 40015, Maggi et al., GCN 40019; Pérez-Fournon et al., GCN 40020) using the "
        "ESO/VLT UT1 (Antu) equipped with the FORS2 spectrograph.\n\n"
        "From the detection of multiple absorption features, which we interpret as due to Si II, "
        "O I, C II, Si IV, Si II*, C IV, Fe II, and Al II, we infer a redshift of z = 2.823.",
    ),
    40015: _rec(
        40015,
        "GRB 250402A",
        "GRB 250402A: SVOM/VT optical counterpart",
        "SVOM performed an automatic slew on the burst triggered by SVOM/ECLAIRs (Chen et al., "
        "GCN 40014).\n\n"
        "The coordinates are RA, Dec = 213.40915, -5.93013 which is equivalent to:\n\n"
        "R.A.(J2000) = 14:13:38.20,\n"
        "DEC.(J2000)= -05:55:48.5\n"
        "Error=0.5 arcseconds.\n\n"
        "We proposed that this is the optical counterpart of the burst.",
    ),
}


def test_an_onboard_x_ray_position_gives_way_to_a_counterpart_twice_its_radius_off() -> None:
    """The VT afterglow lies 93 arcsec from the 45-arcsec onboard MXT position,
    where an earlier circular placed GRB250402A."""
    sky = _SkyPortal()
    sky.objs["GRB250402A"] = {
        "id": "GRB250402A",
        "ra": 213.3893,
        "dec": -5.9468,
        "ra_err": 45.0 / 3600,
        "dec_err": 45.0 / 3600,
    }
    _consume(sky, GRB250402A, (40022,))
    held = sky.objs["GRB250402A"]
    assert _arcsec(held["ra"], held["dec"], 213.409167, -5.930139) < 0.5
    assert held["ra_err"] == pytest.approx(0.5 / 3600)


GRB250713A = {
    41078: _rec(
        41078,
        "GRB 250713A",
        " GRB 250713A: SVOM detection of a long burst",
        "SVOM/MXT began observing the field at 2025-07-13T17:08:48 UTC, 142 seconds after T0. "
        "Using onboard processed data we found an uncatalogued X-ray source located at R.A., Dec. "
        "336.9045, 38.7670 degrees:\n"
        "R.A. (J2000) = 22h27m37.09s\n"
        "Dec. (J2000) = 38d46m01.31s\n"
        "with a 90% C.L. radius of 55 arcseconds (including systematic error of 25 arcsec added "
        "in quadrature).\n",
    ),
    41085: _rec(
        41085,
        "GRB 250713A",
        "GRB 250713A: EP-FXT counterpart detection",
        "EP-FXT performed a follow-up observation of the SVOM/ECLAIRs-detected burst GRB 250713A "
        "(SVOM/sb25071320). Five uncatalogued sources are detected within the ECLAIRs error "
        "circle, among which Source 2 is spatially consistent with the candidate counterpart "
        "detected by SVOM/MXT (Maggi et al. GCN #41078). Preliminary analysis on these source "
        "are automatically conducted, and the details are listed as follows. \n\n"
        "Source 1: EPF_J222746.7+384738\n"
        "RA (J2000): 336.9445\n"
        "Dec (J2000): 38.7939\n"
        "Flux: 2.68 x 10^-13 erg/s/cm^2 (observed, 0.5-10 kev)\n\n"
        "Source 2: EPF_J222734.0+384613\n"
        "RA (J2000): 336.8919\n"
        "Dec (J2000): 38.7702\n",
    ),
}


def test_coordinates_listed_under_an_ep_source_name_are_no_counterpart_astrometry() -> None:
    """GCN 41085's source 1, read as an optical position, moved GRB250713A 148
    arcsec off the MXT position onto an unrelated X-ray source."""
    alone = aggregate_event([GRB250713A[41085]], RegexExtractor())
    assert alone.source is not None
    assert alone.source.position_error == pytest.approx(MAX_SOURCE_POSITION_ERROR_DEG)
    assert not alone.source.error_stated
    both = _aggregate(41085, GRB250713A)
    assert both.source is not None
    assert _arcsec(both.source.ra, both.source.dec, 336.904542, 38.767031) < 0.5
    assert both.source.position_error == pytest.approx(55.0 / 3600)
