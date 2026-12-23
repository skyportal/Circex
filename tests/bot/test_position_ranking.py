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
from circex.bot.aggregate import gate_position_moves, remember_positions
from circex.bot.poster import SkyPortalPoster
from circex.bot.skyportal_map import (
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


# ---- the consumer's position memory ----------------------------------------


def _upsert(error: float, refined: bool = True) -> SkyPortalActions:
    return SkyPortalActions(
        source=SourceUpsert(id="GRB1", ra=1.0, dec=2.0, refined=refined, position_error=error),
        photometry=[],
        redshift=None,
        comments=[],
        skipped_rows=0,
    )


def test_a_move_needs_a_strictly_better_position_than_the_one_in_place() -> None:
    placed: dict[str, float] = {}
    first = gate_position_moves(_upsert(0.5 / 3600), placed)
    assert first.source is not None and first.source.refined  # nothing known yet
    remember_positions(placed, first)
    same = gate_position_moves(_upsert(0.5 / 3600), placed)
    assert same.source is not None and not same.source.refined
    better = gate_position_moves(_upsert(0.2 / 3600), placed)
    assert better.source is not None and better.source.refined
    remember_positions(placed, better)
    assert placed == {"GRB1": pytest.approx(0.2 / 3600)}


def test_an_unmoved_upsert_does_not_lower_the_bar() -> None:
    placed = {"GRB1": 29.0 / 3600}
    remember_positions(placed, _upsert(10.0 / 3600, refined=False))
    assert placed == {"GRB1": 29.0 / 3600}


def test_a_finer_x_ray_position_moves_a_source_placed_at_a_coarser_one() -> None:
    """EP261122a sat at the 20-arcsec FXT position of its detection circular
    for good: only a counterpart-grade position was allowed to move it, so the
    10-arcsec refined FXT position never did."""
    placed = {"GRB1": 20.0 / 3600}
    finer = gate_position_moves(_upsert(10.0 / 3600, refined=False), placed)
    assert finer.source is not None and finer.source.refined
    remember_positions(placed, finer)
    assert placed == {"GRB1": pytest.approx(10.0 / 3600)}
    # The same error again, or a coarser one, moves nothing.
    for error in (10.0, 15.0):
        again = gate_position_moves(_upsert(error / 3600, refined=False), placed)
        assert again.source is not None and not again.source.refined


def test_a_source_at_counterpart_grade_moves_only_onto_a_better_counterpart() -> None:
    placed = {"GRB1": 1.0 / 3600}
    x_ray = gate_position_moves(_upsert(10.0 / 3600, refined=False), placed)
    assert x_ray.source is not None and not x_ray.source.refined
    optical = gate_position_moves(_upsert(0.5 / 3600), placed)
    assert optical.source is not None and optical.source.refined


def test_a_source_the_run_never_placed_moves_only_onto_a_counterpart() -> None:
    """With no memory of where a source sits it may already be on its
    counterpart: an X-ray position, however fine, must not move it."""
    x_ray = gate_position_moves(_upsert(10.0 / 3600, refined=False), {})
    assert x_ray.source is not None and not x_ray.source.refined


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
) -> tuple[_Recorder, dict[str, float]]:
    poster = _Recorder()
    placed: dict[str, float] = {}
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
    # 46366 moves it to the 10-arcsec position; 46350 seen again, gathering only
    # the 20-arcsec one, does not move it back.
    assert _moves(poster.plans) == [("/sources/EP261122a", *FXT_10)]
    assert placed == {"EP261122a": pytest.approx(10.0 / 3600)}


def test_an_x_ray_position_never_moves_a_source_skyportal_already_had() -> None:
    """A source on SkyPortal before the run was not placed by its upsert, and
    may sit on its counterpart: the run must not take it to an X-ray position."""
    poster, placed = _ep261122a_stream(exists=lambda obj_id: True)
    assert _moves(poster.plans) == []
    assert placed == {}
