"""A catalogue's magnitudes never reach a transient's light curve.

Replays real GCN circulars (public; excerpts copied verbatim, author lists and
boilerplate trimmed) through the regex extractor, the event aggregate and the
poster's plan. GCN 41112's SDSS magnitudes of a catalogued star went to GRB
250713A as four detections, and GCN 46441's table of Legacy Survey galaxies
was read as its transient's photometry.
"""

from __future__ import annotations

from typing import Any

from circex.bot import aggregate_event, gather_by_xref
from circex.bot.poster import SkyPortalPoster
from circex.extract.regex import RegexExtractor


def _rec(cid: int, subject: str, body: str, event_id: str | None = None) -> dict[str, Any]:
    return {"circularId": cid, "eventId": event_id, "subject": subject, "body": body}


def _posted(records: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    """The requests the seed circular's aggregate plans."""
    by_id = {int(r["circularId"]): r for r in records}
    actions = aggregate_event(
        gather_by_xref(seed, by_id.get, max_hops=1),
        RegexExtractor(),
        instrument_map={},
        default_instrument_id=7,
        group_ids=[3],
    )
    return SkyPortalPoster().post(actions)


def _photometry(plan: list[dict[str, Any]]) -> list[tuple[str, str, float | None, float]]:
    return [
        (r["payload"]["obj_id"], r["payload"]["filter"], r["payload"]["mag"], r["payload"]["mjd"])
        for r in plan
        if (r["method"], r["path"]) == ("POST", "/photometry")
    ]


GCN_41078 = _rec(
    41078,
    "GRB 250713A: SVOM detection of a long burst",
    "At 2025-07-13T17:06:26 UTC (T0), SVOM/ECLAIRs triggered and located the gamma-ray burst "
    "GRB 250713A (SVOM burst-id sb25071320).\n\n"
    "SVOM/MXT began observing the field at 2025-07-13T17:08:48 UTC, 142 seconds after T0. "
    "Using onboard processed data we found an uncatalogued X-ray source located at R.A., Dec. "
    "336.9045, 38.7670 degrees:\nR.A. (J2000) = 22h27m37.09s\nDec. (J2000) = 38d46m01.31s\n"
    "with a 90% C.L. radius of 55 arcseconds (including systematic error of 25 arcsec added in "
    "quadrature).\n",
    "GRB 250713A",
)

# The subject's "270713A" is the circular's typo for GRB 250713A, two years
# after the circular was written.
GCN_41112 = _rec(
    41112,
    "GRB 270713A: Kitab and AbAO Optical Observations",
    "We observed the field of GRB 250713A detected by SVOM/ECLAIRs (Maggi et. al, GCN 41078) "
    "using the RC-36 telescope of the ISON-Kitab Observatory and the AS-32 telescope of the "
    "Abastumani Observatory (AbAO). The observations at Kitab began on 2025-07-13 at 19:29 UT, "
    "i.e. ~0.13 days after the trigger, while AS-32 started observations 2025-07-13 at 19:59 "
    "UT, i.e. ~0.14 days since trigger. We obtained a series of 120x60 sec images in the clear "
    "light with RC-36 and a series of 71x60 sec images in the R-band with AS-32. We have "
    "inspected the co-added images from both telescopes for any new optical sources spatially "
    "consistent with the X-ray candidates found by EP-FXT (Liang et. al, GCN 41085) and "
    "Swift/XRT (Evans et. al, GCN 41086). No new optical sources were found in our "
    "observations. However, our searches revealed one known, but brightened optical source "
    "J222746.80+384743.9 from the SDSS-DR12 catalog found within the localization of "
    "EPF_J222746.7+384738 (90% error radius is 10 arcsec). "
    "The magnitudes of J222746.80+384743.9 in SDSS-DR12 are g = 21.54 +/- 0.06 and r = 20.58 "
    "+/- 0.04, and i = 20.13 +/- 0.04, which can be transformed by Lupton 2005 transformation "
    "into R = 20.31 +/- 0.11. The preliminary photometry of SDSS J222746.80+384743.9 is "
    "provided below:\n\n"
    "Date       UT start      t-T0     Exp.    Filter  OT     Err.      UL     Telescope\n"
    "                     (mid, days)  (n*s)                         (3sigma)\n"
    "2025-07-13 19:29:20    0.13431    101*60    R     n/d    n/d      18.5      Kitab\n"
    "2025-07-13 19:59:02    0.14313    67*60     R     19.28  0.14     19.7      AS-32\n\n"
    "The photometry was calibrated using nearby stars from the SDSS-DR12 catalog (R-mags "
    "obtained with Lupton 2005 transformations) and not corrected for the Galactic "
    "extinction. The optical source reported by NOT (Saccardi et. al, GCN 41091) was not "
    "detected by our telescopes.\n",
    "GRB 270713A",
) | {"createdOn": 1752782669055}

GCN_41085 = _rec(
    41085,
    "GRB 250713A: EP-FXT counterpart detection",
    "EP-FXT performed a follow-up observation of the SVOM/ECLAIRs-detected burst GRB 250713A "
    "(SVOM/sb25071320) at 2025-07-13T18:52:11 (UTC), about 2 hours after the SVOM/ECLAIRs "
    "trigger, with an exposure time of 4919s. Five uncatalogued sources are detected within "
    "the ECLAIRs error circle, among which Source 2 is spatially consistent with the "
    "candidate counterpart detected by SVOM/MXT (Maggi et al. GCN #41078).\n",
    "GRB 250713A",
)

GCN_41086 = _rec(
    41086,
    "GRB 250713A: Swift-XRT observations",
    "Swift-XRT has performed follow-up observations of the SVOM/ECLAIRs-detected source\n"
    "GRB 250713A, collecting 2.0 ks of Photon Counting (PC) mode data between T0+429 s\n"
    "and T0+6.4 ks after the trigger. We have detected 1 source. This has been\n"
    "automatically classified as an uncatalogued X-ray source.\n",
    "GRB 250713A",
)

GCN_41091 = _rec(
    41091,
    "GRB 250713A: NOT optical upper limits",
    "We observed the field of GRB 250713A detected by SVOM/ECLAIRs (Maggi et al., GCN 41078), "
    "using the ALFOSC camera mounted on the Nordic Optical Telescope (NOT) centered at the "
    "X-ray source detected by SVOM/MXT. We obtained 5x200 s exposures in each of the SDSS i "
    "and z bands, starting at 23:46:40 UT on 2025-07-13 (6.67 hr after the SVOM/ECLAIRs "
    "trigger).\n\n"
    "No new optical source is detected at a position consistent with the SVOM/MXT error "
    "region in the stacked images of either band, down to the 5-sigma limiting AB magnitudes "
    "of i > 22.9 and z > 22.5, calibrated against nearby stars from the Pan-STARRS catalog "
    "and not corrected for Galactic extinction.\n",
    "GRB 250713A",
)


def test_41112_a_catalogued_stars_sdss_magnitudes_are_no_detections_of_the_burst() -> None:
    plan = _posted([GCN_41078, GCN_41085, GCN_41086, GCN_41091, GCN_41112], 41112)
    # The event still has its source; none of the catalogue's values is posted to it.
    assert any(r["payload"].get("id") == "GRB250713A" for r in plan if r["path"] == "/sources")
    assert [p for p in _photometry(plan) if p[2] is not None] == []


# GCN 46441's galaxy table, in the circular of a Swift GRB with an XRT position.
GALAXY_TABLE_SWIFT = _rec(
    1,
    "GRB 261026C: optical observations",
    "We observed the field of the Swift GRB 261026C with the 2m telescope starting at "
    "2026-10-26 07:28 UTC. The Swift/XRT enhanced position is RA, Dec = 63.81375, -6.47389 "
    "(J2000) with an uncertainty of 2.5 arcsec (Goad et al., GCN 46400).\n\n"
    "No new source is detected within the XRT error circle down to r > 22.5 mag. Below, we "
    "list the two nearby extended objects in the Legacy Survey DR11:\n\n"
    '| Separation (") | Type | Mag g        | Mag r        | Mag i        | Mag z        '
    "| photo_z       | p_cc   |\n"
    "| -------------- | ---- | ------------ | ------------ | ------------ | ------------ "
    "| ------------- |------------- |\n"
    "| 3.69           | DEV  | 24.21 ± 0.21 | 23.08 ± 0.12 | 21.95 ± 0.06 | 21.28 ± 0.05 "
    "| 0.841 ± 0.208 |0.13|\n"
    "| 4.43           | REX  | 23.38 ± 0.08 | 22.32 ± 0.05 | 21.86 ± 0.04 | 21.74 ± 0.06 "
    "| 0.501 ± 0.134 |0.10|\n\n"
    "Either may be the host galaxy of GRB 261026C.\n",
)


def test_46441_a_galaxy_table_leaves_the_circulars_own_limit_the_only_row() -> None:
    plan = _posted([GALAXY_TABLE_SWIFT], 1)
    payloads = [r["payload"] for r in plan if (r["method"], r["path"]) == ("POST", "/photometry")]
    assert [(p["obj_id"], p["filter"], p["mag"], p["limiting_mag"]) for p in payloads] == [
        ("GRB261026C", "sdssr", None, 22.5)
    ]
