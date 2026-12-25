"""A retraction takes back what it withdraws, and nothing else.

Each test replays real GCN circulars (public; excerpts copied verbatim, author
lists and boilerplate trimmed) through the regex extractor and the event
aggregate, and, where the finding was about a stream, the consumer. The
findings: a circular that only mentions someone else's withdrawal voiding its
whole event, a mistyped citation of a 2009 retraction voiding a 2025 one, and a
counterpart retraction taking the burst, and the counterpart found instead,
down with it.
"""

from __future__ import annotations

from typing import Any

from circex.bot import aggregate_event, gather_by_xref
from circex.bot.poster import SkyPortalPoster
from circex.bot.skyportal_map import SkyPortalActions
from circex.consume import process_circular, run
from circex.extract.regex import RegexExtractor


def _rec(cid: int, event_id: str | None, subject: str, body: str) -> dict[str, Any]:
    return {"circularId": cid, "eventId": event_id, "subject": subject, "body": body}


def _aggregate(db: dict[int, dict[str, Any]], seed: int) -> SkyPortalActions:
    records = gather_by_xref(seed, db.get)
    return aggregate_event(records, RegexExtractor(), default_instrument_id=4, group_ids=[1])


class _Recorder(SkyPortalPoster):
    """A dry-run poster that keeps every bundle it was handed and every plan it made."""

    def __init__(self) -> None:
        super().__init__()
        self.handed: list[SkyPortalActions] = []
        self.plans: list[list[dict[str, Any]]] = []

    def post(self, actions: SkyPortalActions) -> list[dict[str, Any]]:
        self.handed.append(actions)
        plan = super().post(actions)
        self.plans.append(plan)
        return plan


# ---- GRB 260208A: a subject that mentions someone else's withdrawal ----------

GRB260208A = {
    43662: _rec(
        43662,
        "GRB 260208A",
        "GRB 260208A: NOT spectroscopic redshift z = 2.36",
        "We observed the optical counterpart AT2026ciw (Podesta et al., GCN 43640) of the GRB "
        "260208A detected by Fermi (Fermi GBM Team, GCN 43635; Sonawane et al., GCN 43642).\n\n"
        "From the detection of multiple absorption features, which we interpret as due to O I, "
        "C II, Si IV, Si II, C IV, Fe II, Al II, and Al III, we infer a redshift of z = 2.36.",
    ),
    43640: _rec(
        43640,
        "GRB 260208A",
        "GRB 260208A : MASTER bright optical transient inside retracted Fermi error-box",
        "MASTER OT J133855.59+334806.2 discovery\n\n"
        "MASTER-OAFA auto-detection system discovered OT source at (RA, Dec) = 13h 38m 55.59s "
        "+33d 48m 06.2s during Fermi trigger 792220053 inspection (also known as GRB 260208A, "
        "retracted by Fermi team)\n\n"
        "The OT unfiltered magnitude is 15.2m at 05:33:36UT with GRB decay t^-alpha low at "
        "light curve (alpha ~ 1).",
    ),
}


def test_a_transient_inside_a_retracted_error_box_is_no_retraction() -> None:
    """GCN 43662 posted nothing: the MASTER discovery it cites was read as a
    retraction for its subject, and voided the burst, its counterpart and z."""
    actions = _aggregate(GRB260208A, 43662)
    assert not any(e.retraction for e in actions.extractions)
    assert actions.source is not None and actions.source.id == "GRB260208A"
    assert (round(actions.source.ra, 4), round(actions.source.dec, 4)) == (204.7316, 33.8017)
    assert actions.redshift == (2.36, None)
    assert actions.retracted_ids == ()


# ---- EP250321A: "GCN Circ. 9805" for 39805 ---------------------------------

EP250321A = {
    39810: _rec(
        39810,
        "EP250321A",
        "EP250321A: COLIBRÍ Optical Observations",
        "We started observing at 2025-03-21 07:42 UTC (1.54 hours after the trigger). Our "
        "photometry is in the AB system and is not corrected for Galactic extinction.\n\n"
        "At a mid-time T+1.9 h after the trigger, we detect the optical counterpart (Fu et al. "
        "2025, GCN Circ. 39804; Perez-Garcia et al. 2025, GCN Circ. 9805) with AB magnitudes "
        "of:\n\n\tr = 20.69 +/- 0.05\n        i = 19.12 +/- 0.04\n",
    ),
    39804: _rec(
        39804,
        "EP250321a",
        "EP250321a: TRT optical counterpart detection",
        "An uncatalogued and decaying optical source is detected within the error circle at "
        "coordinates\n\nR.A. (J2000) = 11:57:03.02\nDec. (J2000) = +17:21:45.94\n\n"
        "with an uncertainty of ~0.5 arcsec.",
    ),
    9805: _rec(
        9805,
        None,
        "Fermi Gamma-ray Burst Monitor trigger 271934815 is not a GRB",
        'A. von Kienlin (MPE) reports on behalf of the Fermi GBM Team: \n\n"The Fermi '
        "Gamma-ray Burst Monitor (GBM) trigger 271934815 at \n09:26:53.37  UT on 14 August "
        "2009, tentatively classified as a GRB, \nis in fact not due to a GRB. This trigger is "
        'due to a particle event."',
    ),
}


def test_a_retraction_tied_to_nothing_here_withdraws_only_itself() -> None:
    """GCN 9805 names no designation and cites nothing; gathered by a typo, it
    used to withdraw EP250321A's counterpart and photometry."""
    actions = _aggregate(EP250321A, 39810)
    assert [e.circular_id for e in actions.extractions] == [39810, 39804, 9805]
    assert actions.source is not None and actions.source.id == "EP250321a"
    assert [(p.filter, p.mag) for p in actions.photometry] == [("sdssr", 20.69), ("sdssi", 19.12)]
    assert actions.retracted_ids == ()


# ---- GRB 260903A: a minor planet withdrawn, the real counterpart found ------

GRB260903A = {
    45499: _rec(
        45499,
        "GRB 260903A",
        "GRB 260903A: SVOM detection of a soft faint burst ",
        "At 2026-09-03T12:37:20 UTC (T0), SVOM/ECLAIRs triggered and located the gamma-ray "
        "burst GRB 260903A (SVOM burst-id sb26090302).\n\n"
        "The localization of the best alert is R.A., Dec. 25.614, 11.389 degrees:\n"
        "R.A. (J2000) = 1h42m27.28s\nDec. (J2000) = 11d23m21.52s\n with a 90% confidence level "
        "(C.L.) radius of 10.20 arcmin (including systematic error of 2 arcmin added in "
        "quadrature).",
    ),
    45501: _rec(
        45501,
        "GRB 260903A",
        "GRB 260903A: LCO optical counterpart detection",
        "Y.X. Guan(GXU), A. Saccardi (CEA/Irfu), S.J.Yin (GXU) report on behalf of the SVOM "
        "mission team:\n\n"
        "We observed the field of the SVOM/ECLAIRs GRB 260903A (Brunet et al., GCN 45499) with "
        "the LCO 1m telescope at Siding Spring Observatory equipped with the Sinistro "
        "instrument.\n\n"
        "An uncatalogued optical source compared to DESI DR10  catalogue is clearly detected in "
        "our images within the  ECLAIRs  localization error circle (Brunet et al., GCN 45499).  "
        "Its position is  R.A., Dec. 25.77241, 11.43678  degrees:\nR.A. (J2000) = 01h43m05.37"
        "     \nDec. (J2000) = +11d26m12.4\nwith an uncertainty of ~0.5 arcsec.\n\n"
        "r = 17.91 +/- 0.02 AB (mid-time  38.66 min after the trigger);",
    ),
    45503: _rec(
        45503,
        "GRB 260903A",
        "GRB 260903A: Retraction of optical counterpart of GCN 45501",
        "Y.X. Guan(GXU), A. Saccardi (CEA/Irfu), S.J.Yin (GXU) report on behalf of the SVOM "
        "mission team:\n\n"
        "We obtained further imaging of the optical counterpart to GRB 260903A (Brunet et al., "
        "GCN 45499) reported in GCN 45501. The source exhibited a positional drift of ~7 "
        "arcseconds within ~2 hr. We find that the optical detection is consistent with a "
        "known MP object 2000 OQ52.",
    ),
    45504: _rec(
        45504,
        "GRB 260903A",
        "GRB 260903A: SVOM/VT optical candidate",
        "An uncatalogued optical source compared to the Legacy Survey catalogue was identified "
        "in our images within the ECLAIRs localization error circle (Brunet et al., GCN "
        "45499). Its position is R.A., Dec. = 25.662357, 11.370481 degrees:\n"
        "  R.A. (J2000) = +01:42:38.96   \n  Dec. (J2000) = +11:22:13.73\n"
        "with a positional uncertainty of ~0.5 arcsec.",
    ),
    45505: _rec(
        45505,
        "GRB 260903A",
        "GRB 260903A: LCO optical observations",
        "Following the report of an optical counterpart (Li et al., GCN 45504) of the SVOM GRB "
        "260903A (Brunet et al., GCN 45499), we inspected again our images taken at the Siding "
        "Spring Observatory with the LCO telescope (Guan et al., GCN 45501; Guan et al., GCN "
        "45503).",
    ),
}


def test_a_counterpart_retraction_withdraws_the_report_it_names() -> None:
    """GCN 45503 withdraws GCN 45501's minor planet: no source at it, none of its
    points, and the points already posted to the burst are flagged."""
    actions = _aggregate(GRB260903A, 45503)
    assert actions.source is None
    assert actions.photometry == []
    assert actions.retracted_ids == ("GRB260903A",)
    assert "GCN 45503 withdraws a counterpart (as reported in GCN 45501)." in actions.comments


def test_the_counterpart_reported_after_the_retraction_stands() -> None:
    """GCN 45505 gathers the retraction with the real counterpart (GCN 45504);
    a counterpart retraction used to void the burst and that counterpart too."""
    actions = _aggregate(GRB260903A, 45505)
    assert actions.source is not None and actions.source.id == "GRB260903A"
    assert (actions.source.ra, actions.source.dec) == (25.662357, 11.370481)
    assert all(p.mag != 17.91 for p in actions.photometry)
    # Points posted to the burst since the retraction are the real counterpart's.
    assert actions.retracted_ids == ()


# ---- EP250903a: one candidate withdrawn, another announced -----------------

EP250903A = {
    41680: _rec(
        41680,
        "EP250903a",
        "EP250903a: LCO candidate counterpart discovery",
        "A. J. Levan (Radboud and Warwick), J. A. Quirola-Vasquez (Radboud), D. B. Malesani "
        "(DAWN/NBI and Radboud) report on behalf of a larger collaboration:\n\n"
        "Within the WXT and FXT error circles we locate a new source  in our stacked r-band "
        "image with r~21 mag (AB) calibrated against nearby SkyMapper stars and not corrected "
        "by Galactic extinction, at a location of\n\nRA(J2000): 22:36:27.75\n"
        "DEC(J2000): -49:51:25.6\n\nThe error is about 0.5” in each coordinate. We note the "
        "transient is offset ~1” from a Legacy survey object with magnitude r= 21.49 mag "
        "which has a photometric redshift of 0.24 +/- 0.11.",
    ),
    41696: _rec(
        41696,
        "EP250903a",
        "EP250903a: retraction of the LCO candidate, and discovery of the likely counterpart",
        "A. J. Levan (Radboud and Warwick), J. A. Quirola-Vasquez (Radboud), D. B. Malesani "
        "(DAWN/NBI and Radboud) report on behalf of a larger collaboration:\n\n"
        "The candidate afterglow proposed by Levan et al. (GCN 41680) is outside both the XRT "
        "and FXT error circles. Given the low S/N of the original detection, the most likely "
        "explanation is that there was no flux excess, and we hereby retract this afterglow "
        "candidate.\n\n"
        "Inspection of the second (deeper) LCO epoch and Gemini images reveals however an "
        "object not visible in the Legacy survey, at a position consistent with both the "
        "Swift/XRT and EP/FXT X-ray localization, at coordinates:\n\n"
        'RA(J2000) = 22:36:27.02\nDec(J2000) = -49:51:14.1\n\nThe estimated error is 0.5". '
        "This object is seen to fade between the two observations. We conclude that this is "
        "the actual optical afterglow of EP250903a.",
    ),
}
_NEW_COUNTERPART = (339.11258, -49.85392)


def test_a_partial_retraction_keeps_the_counterpart_it_announces() -> None:
    """GCN 41696 withdraws its team's candidate of GCN 41680 and reports the real
    afterglow; the branch posted nothing for it."""
    actions = _aggregate(EP250903A, 41696)
    assert actions.source is not None
    assert (round(actions.source.ra, 5), round(actions.source.dec, 5)) == _NEW_COUNTERPART
    # 41680's photometric redshift is the galaxy beside the withdrawn candidate.
    assert actions.redshift is None
    assert actions.retracted_ids == ("EP250903a",)


def test_the_stream_moves_the_source_off_the_withdrawn_candidate() -> None:
    """The source placed at GCN 41680's candidate moves to the afterglow GCN
    41696 reports to the same accuracy, which no equal-error position may do."""
    poster = _Recorder()
    run(
        iter([EP250903A[41680], EP250903A[41696]]),
        extractor=RegexExtractor(),
        poster=poster,
        fetch=EP250903A.get,
        group_ids=[1],
        default_instrument_id=4,
    )
    moves = [
        (round(r["payload"]["ra"], 5), round(r["payload"]["dec"], 5))
        for plan in poster.plans
        for r in plan
        if r["method"] == "PATCH" and "ra" in r["payload"]
    ]
    assert moves[-1] == _NEW_COUNTERPART
    assert poster.handed[-1].retracted_ids == ("EP250903a",)


# ---- GRB 250704A: the team's own report, not the burst it cites --------------

GRB250704A = {
    40934: _rec(
        40934,
        "GRB 250704A",
        "GRB 250704A: SVOM detection of a burst",
        "J.X Cao (GXU), Y.H Cheng (SWIFAR, YNU), W.J Xie (NAOC) report on behalf of the SVOM "
        "mission team:\n\n"
        "At 2025-07-04T03:38:49 UTC (T0), SVOM/ECLAIRs triggered and located the gamma-ray "
        "burst GRB 250704A (SVOM burst-id sb25070402).",
    ),
    40938: _rec(
        40938,
        "GRB 250704A",
        "GRB 250704A: REM detection of the optical afterglow",
        "R. Brivio, M. Ferro (INAF-OAB), S. D. Vergani (LUX-Paris Obs.) report on behalf of "
        "the REM team:\n\n"
        "From preliminary inspection, we detect the optical afterglow within the SVOM/MXT "
        "error region at the coordinates (J2000):\nRA = 01:08:46.5\nDec = -17:19:28.0\n",
    ),
    40944: _rec(
        40944,
        "GRB 250704A",
        "GRB 250704A: REM retraction of optical afterglow detection and updated limit",
        "R. Brivio, M. Ferro (INAF-OAB), A. Rossi (INAF-OAS) report on behalf of the REM "
        "team:\n\n"
        "Further analysis of the optical data obtained with REM (Brivio et al. GCN Circ. "
        "40938) reveals that the source identified as the optical afterglow of GRB 250704A "
        "(Cao et al., GCN Circ. 40934) is spurious, likely resulting from a cosmic ray.",
    ),
}


def test_a_counterpart_retraction_withdraws_its_own_teams_report() -> None:
    """GCN 40944 cites two circulars and names neither in its subject; the one
    by its own authors is the report it withdraws."""
    actions = _aggregate(GRB250704A, 40944)
    assert "GCN 40944 withdraws a counterpart (as reported in GCN 40938)." in actions.comments
    assert actions.source is None
    assert actions.retracted_ids == ("GRB250704A",)


# ---- the consumer -----------------------------------------------------------


def test_a_retraction_with_nothing_to_write_still_reaches_the_poster() -> None:
    """The points GCN 45501 posted to GRB260903A can only be flagged by a
    consumer that hears of the withdrawal; the retraction writes nothing."""
    poster = _Recorder()
    result = process_circular(
        GRB260903A[45503],
        extractor=RegexExtractor(),
        poster=poster,
        fetch=GRB260903A.get,
        group_ids=[1],
        default_instrument_id=4,
    )
    assert result.status == "retracted"
    assert [a.retracted_ids for a in poster.handed] == [("GRB260903A",)]
    assert poster.plans == [[]]
