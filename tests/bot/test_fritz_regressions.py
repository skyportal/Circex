"""End-to-end regressions from the Fritz cross-check of Circex's SkyPortal uploads.

Each test replays real GCN circulars (public; excerpts copied verbatim, author
lists and boilerplate trimmed) through the regex extractor, the event aggregate,
the poster's plan and, where the finding was about a stream, the consumer. The
findings: one event split across several source ids, a retraction still making
a source, cited circulars about other events pulling their data in, and
counterpart candidates merged into the trigger.
"""

from __future__ import annotations

import re
from typing import Any

import pytest

from circex.bot import aggregate_event, gather_by_xref, remember_aliases
from circex.bot.aggregate import _record_to_circular, held_in
from circex.bot.poster import SkyPortalPoster
from circex.bot.skyportal_map import SkyPortalActions
from circex.consume import process_circular, run
from circex.consume.routing import held_lookup, lookup_ids, route_actions
from circex.extract.protocol import Circular
from circex.extract.regex import RegexExtractor
from circex.schema import CircularExtraction


def _rec(cid: int, event_id: str | None, subject: str, body: str) -> dict[str, Any]:
    return {"circularId": cid, "eventId": event_id, "subject": subject, "body": body}


def _plan(actions: SkyPortalActions) -> list[tuple[str, str, dict[str, Any]]]:
    return [(r["method"], r["path"], r["payload"]) for r in SkyPortalPoster().post(actions)]


def _source_ids(plan: list[tuple[str, str, dict[str, Any]]]) -> list[str]:
    return [p["id"] for m, path, p in plan if (m, path) == ("POST", "/sources")]


def _photometry_ids(plan: list[tuple[str, str, dict[str, Any]]]) -> set[str]:
    return {p["obj_id"] for m, path, p in plan if (m, path) == ("POST", "/photometry")}


class _StatedError:
    """The regex extractor, plus the error radius a circular states in degrees.

    Another change teaches the extractor to read "with a statistical uncertainty
    of 15.4 degrees"; until then these tests supply it, so that they test the
    aggregate's handling of a stated region and not the parser.
    """

    extractor_id = "regex+stated-error"

    def __init__(self) -> None:
        self._inner = RegexExtractor()

    def extract(self, circular: Circular) -> CircularExtraction:
        extraction = self._inner.extract(circular)
        stated = re.search(r"uncertainty of ([\d.]+) degrees", circular.body)
        loc = extraction.localization
        if stated and loc is not None and loc.ra_dec_error is None:
            loc.ra_dec_error = float(stated.group(1))
        return extraction


class _Recorder(SkyPortalPoster):
    """A dry-run poster that keeps every plan it made."""

    def __init__(self) -> None:
        super().__init__()
        self.plans: list[list[dict[str, Any]]] = []

    def post(self, actions: SkyPortalActions) -> list[dict[str, Any]]:
        plan = super().post(actions)
        self.plans.append(plan)
        return plan


# ---- EP261221a: one transient, three ids on Fritz --------------------------

EP261221 = {
    46546: _rec(
        46546,
        "EP261221a",
        "EP261221a: Einstein Probe detection of an X-ray transient",
        "We report on the detection of an X-ray transient by the Wide-field X-ray Telescope "
        "(WXT) on board the Einstein Probe (EP) mission, designated EP261221a. The transient "
        "triggered EP-WXT (ID: 01709323409) at 2026-12-21T11:14:22 (UTC). The WXT position of "
        "the source is R.A. = 33.939 deg, DEC = 17.759 deg (J2000) with an uncertainty of 3 "
        "arcmin in radius (90% C.L. statistical and systematic).\n\n"
        "No autonomous follow-up observation with the Follow-up X-ray Telescope (FXT) was "
        "performed after the WXT onboard trigger. A Target-of-Opportunity observation with the "
        "FXT was scheduled and carried out. Within the WXT error circle, an uncatalogued X-ray "
        "source was detected at R.A. = 33.9493 deg, DEC = 17.7637 deg (J2000) with an "
        "uncertainty of 20 arcsec in radius (90% C.L. statistical and systematic).",
    ),
    # No eventId, and a subject naming only the trigger number: the name comes
    # from the extractor, which upper-cases it to "EP261221A".
    46547: _rec(
        46547,
        None,
        "EP-WXT trigger 01709323409:Xinglong  optical observations upper limits",
        "Xinglong optical non-detection within the FXT error circleEinstein Probe/WXT discovered "
        "the X-ray transient EP261221a (Ni et al., GCN Circ. 46546). FXT follow-up found an "
        "uncatalogued X-ray source within the WXT error circle, a possible counterpart with a "
        "20-arcsec error radius at 90% confidence (Ni et al., GCN Circ. 46546).\n\n"
        "Xinglong imaging detected no optical counterpart within the FXT error circle down to "
        "the achieved g-band limiting magnitude.",
    ),
    46548: _rec(
        46548,
        "EP261221a",
        "EP261221a: J-band infrared counterpart candidate by the SYSU 80cm infrared telescope",
        "We observed the field of EP261221a, detected by Einstein Probe (EP; K. R. Ni et al., "
        "GCN 46546), using the Sun Yat-sen University (SYSU) 80 cm infrared telescope in the J "
        "band. Our observations were carried out on 2026-12-21 from 13:17:57 to 13:27:51 UT "
        "(from ~123.6 to ~133.5 minutes after the EP-WXT trigger) under cloudy conditions, using "
        "stacked images in the J band (27 x 20 s, 540 s total exposure).\n\n"
        "In the stacked image, we detect a point-like near-infrared source at the following "
        "coordinates (J2000):\nRA = 02:15:48.5 (33.9522 deg) \nDec = +17:45:48.5 (+17.7635 deg) "
        "\n\nThe source is located approximately 10 arcsec from the reported EP-FXT position "
        "(RA = 33.9493 deg, Dec = +17.7637 deg; K. R. Ni et al., GCN 46546), within the quoted "
        "20 arcsec error radius (90% confidence), and we measure the following magnitude using "
        "PSF photometry:\nJ = 17.08 +/- 0.13 mag (Vega).",
    ),
    46552: _rec(
        46552,
        "GRB 261221A",
        "GRB 261221A / EP261221a : Fermi-GBM Sub-Threshold Detection",
        "Fermi-GBM had full spatial and temporal coverage of the transient EP261221a detected by "
        "EP (Ni et al., GCN 46546). There was no Fermi-GBM onboard trigger around the EP trigger "
        "time (T0 = 2026-12-21T11:14:22 UTC).",
    ),
    46553: _rec(
        46553,
        "EP261221a",
        "EP261221a: TNG NIR afterglow detection",
        "We observed the field of GRB EP261221a, detected by EP/WXT (Ni et al., GCN 46546) with "
        "the Italian 3.6m TNG telescope equipped with the near-infrared camera NICS.\n"
        "The observations were carried out in the J band, started on 2026-12-21 at 19:11:27 UT "
        "(i.e. 8.0 hr after the burst) and lasted for about 1.2 hr.\n\n"
        "From preliminary photometry, we detect the NIR counterpart (Zhou et al., GCN 46548) "
        "with the following magnitude:\n\n"
        "J = 19.0 +/- 0.1 (Vega; calibrated against the 2MASS catalogue),\n"
        " at a mid-time of 8.6 hr after the trigger.",
    ),
    # Cites the GBM circular, so its aggregate knows the GRB name too.
    46557: _rec(
        46557,
        "EP261221a",
        "EP261221a: Gemini GMOS-S z-band detection",
        "We observed the counterpart of EP261221a (Ni et al., GCN 46546, Zhou et al., GCN 46548, "
        "Brivio et al., GCN 46553), also known as GRB 261221A (Ravasio et al., GCN 46552), with "
        "GMOS on Gemini-S. Observations began at 22-12-2026 00:51:03 UT (13.6 hours post "
        "trigger) and consisted of 16 short (60 s) exposures to avoid saturating the detector "
        "given the bright Moon. At the location of the infrared counterpart reported by Zhou et "
        "al. (GCN 46548) we clearly detect a source with a magnitude of z~20.9 (AB).",
    ),
}


def _fetch_from(db: dict[int, dict[str, Any]]):
    return lambda cid: db.get(cid)


def test_the_ep261221_circulars_name_one_source() -> None:
    """GCN 46547's body writes the name the regex upper-cases, and 46552 adds a GRB name;
    Fritz got EP261221a, EP261221A and GRB261221A. The stream must write only one."""
    poster = _Recorder()
    results = run(
        iter(EP261221[cid] for cid in sorted(EP261221)),
        extractor=RegexExtractor(),
        poster=poster,
        fetch=_fetch_from(EP261221),
        group_ids=[1],
        default_instrument_id=4,
    )
    posted = [r for r in results if r.status == "posted"]
    assert posted, "the trio must post something"
    assert {r.obj_id for r in posted} == {"EP261221a"}
    ids = {
        req["payload"]["id"] for plan in poster.plans for req in plan if req["path"] == "/sources"
    }
    assert ids == {"EP261221a"}
    points = {
        req["payload"]["obj_id"]
        for plan in poster.plans
        for req in plan
        if req["path"] == "/photometry"
    }
    assert points == {"EP261221a"}


def test_an_upper_cased_name_is_spelled_as_the_event() -> None:
    """Seeded by GCN 46547 the event used to be named "EP261221A", a second source."""
    actions = aggregate_event(
        [EP261221[46547], EP261221[46546]], RegexExtractor(), default_instrument_id=4
    )
    assert actions.source_aliases == ("EP261221a",)
    # 46546 places the source at its FXT position (20 arcsec), not at the WXT
    # centre (3 arcmin), and under the one spelling.
    assert actions.source is not None
    assert actions.source.id == "EP261221a"
    assert (actions.source.ra, actions.source.dec) == pytest.approx((33.9493, 17.7637))
    assert all(p.obj_id == "EP261221a" for p in actions.photometry)


def test_a_circular_naming_both_designations_knows_both_aliases() -> None:
    actions = aggregate_event(
        [EP261221[46552], EP261221[46546]], RegexExtractor(), default_instrument_id=4
    )
    assert actions.source_aliases == ("GRB261221A", "EP261221a")


def test_the_gemini_circular_lands_on_the_source_skyportal_already_has() -> None:
    """GCN 46557's aggregate is canonically GRB261221A (it gathers 46552); SkyPortal
    already has EP261221a, so that is where its writes go."""
    poster = _Recorder()
    result = process_circular(
        EP261221[46557],
        extractor=RegexExtractor(),
        poster=poster,
        fetch=_fetch_from(EP261221),
        group_ids=[1],
        default_instrument_id=4,
        exists=lambda obj_id: obj_id == "EP261221a",
    )
    assert result.status == "posted"
    assert result.obj_id == "EP261221a"
    assert {req["payload"]["id"] for req in poster.plans[0] if req["path"] == "/sources"} == {
        "EP261221a"
    }


def test_without_an_existing_alias_the_canonical_grb_name_is_used() -> None:
    result = process_circular(
        EP261221[46557],
        extractor=RegexExtractor(),
        poster=SkyPortalPoster(),
        fetch=_fetch_from(EP261221),
        group_ids=[1],
        default_instrument_id=4,
        exists=lambda obj_id: False,
    )
    assert result.obj_id == "GRB261221A"


# ---- sb26121801: a retraction must not make a source ------------------------

SB26121801 = {
    46491: _rec(
        46491,
        "sb26121801",
        "SVOM trigger sb26121801 is not a GRB",
        "At 2026-12-18T11:36:02 SVOM issued an alert with burst-id: sb26121801 (GCN #46486).\n\n"
        "After dedicated analysis of ECLAIRs shadowgram, we discovered this event is not a "
        "transient event but caused by coding noise from Cyg X-2 visible in the field of view.",
    ),
    46486: _rec(
        46486,
        "GRB 261218C",
        "GRB 261218C: SVOM detection of a possible burst",
        "At 2026-12-18T11:36:02 UTC (T0), SVOM/ECLAIRs triggered and located the gamma-ray "
        "burst GRB 261218C (SVOM burst-id sb26121801).\n\n"
        "The localization of the best alert is R.A., Dec. 64.3993, 81.1646 degrees:\n"
        "R.A. (J2000) = 4h17m35.84s\nDec. (J2000) = 81d09m52.57s\n with a 90% confidence level "
        "(C.L.) radius of 9.21 arcmin (including systematic error of 2 arcmin added in "
        "quadrature).",
    ),
}


def test_the_svom_retraction_creates_no_source() -> None:
    """GCN 46491 withdraws sb26121801; Fritz still got a source at 46486's position."""
    records = gather_by_xref(46491, _fetch_from(SB26121801))
    actions = aggregate_event(records, RegexExtractor(), default_instrument_id=4, group_ids=[1])
    assert actions.source is None
    assert actions.candidate_sources == ()
    assert actions.photometry == []
    assert any("withdraws" in c for c in actions.comments)
    assert _plan(actions) == []


def test_the_svom_retraction_withdraws_the_grb_its_burst_id_names() -> None:
    """GCN 46486 names its trigger "GRB 261218C (SVOM burst-id sb26121801)"; the
    retraction used to leave it out as a circular about another object."""
    records = gather_by_xref(46491, _fetch_from(SB26121801))
    actions = aggregate_event(records, RegexExtractor(), default_instrument_id=4, group_ids=[1])
    assert actions.source_aliases == ("GRB261218C", "sb26121801")
    assert [e.circular_id for e in actions.extractions] == [46491, 46486]
    assert not any("left out" in c for c in actions.comments)


def test_a_grb_circular_citing_another_burst_id_takes_neither() -> None:
    body = (
        SB26121801[46486]["body"]
        + "\n\nUnlike the noise trigger sb26121702 (GCN 46480), the light curve is smooth."
    )
    record = _rec(46486, "GRB 261218C", SB26121801[46486]["subject"], body)
    actions = aggregate_event([record], RegexExtractor(), default_instrument_id=4)
    assert actions.source_aliases == ("GRB261218C",)


# GRB 261218D is another SVOM burst of the same day (sb26121802), 3.5 h after the
# false trigger sb26121801, about 4 deg away. 46496 and 46487 are real (trimmed);
# 46610 is a follow-up that mentions the false trigger in passing.
GRB261218D = {
    46496: _rec(
        46496,
        "GRB 261218D",
        "GRB 261218D: SVOM detection of a burst",
        "At 2026-12-18T15:09:34 UTC (T0), SVOM/ECLAIRs triggered and located the gamma-ray "
        "burst GRB 261218D (SVOM burst-id sb26121802).\n\n"
        "The localization of the best alert is R.A., Dec. 313.0186, 76.9605 degrees (J2000) "
        "with a 90% confidence level (C.L.) radius of 5.42 arcmin (including systematic error "
        "of 2 arcmin added in quadrature).",
    ),
    46487: _rec(
        46487,
        "GRB 261218C",
        "GRB 261218C: SVOM/COLIBRÍ  (FM-GFT) optical upper limit",
        "We imaged the field of the SVOM GRB 261218C (Liang et al., GCN Circ. 46486) using the "
        "DDRAGO wide-field imager on the SVOM/COLIBRÍ (FM-GFT) telescope. We observed from "
        "2026-12-18T11:44:01.495 to 2026-12-18T12:03:18.975 UTC (from 499 to 1657 seconds "
        "after the trigger) and obtained 960 seconds of exposure in the r filter.\n\n"
        "In the stacked image, we do not detect any new source at the ECLAIRs source position "
        "(Liang et al., GCN Circ. 46486) down to the following 3/5-sigma limit:\n\n"
        "r > 23.60 (3σ), 23.04 (5σ)",
    ),
    **SB26121801,
}
_AFTERGLOW_46610 = (
    "The optical afterglow is detected at RA = 20:51:43.94, Dec = +76:59:19.1 (J2000) with an "
    "uncertainty of 0.5 arcsec.\n"
    "Starting at 2026-12-18T16:00:00 UT we measure r = 18.50 +/- 0.10 mag (AB).\n"
)


def _grb261218d_follow_up(mention: str) -> dict[str, Any]:
    return _rec(
        46610,
        "GRB 261218D",
        "GRB 261218D: 1m optical afterglow detection",
        "We observed the field of GRB 261218D (Pillas et al., GCN 46496) with the 1m telescope"
        + mention
        + "\n"
        + _AFTERGLOW_46610,
    )


def test_a_cited_svom_trigger_is_not_the_circulars_own_burst_id() -> None:
    """A follow-up citing "the earlier SVOM trigger sb26121801 (GCN 46491)" cites
    the false trigger; the id used to become GRB 261218D's burst id, so the
    gathered retraction of sb26121801 withdrew GRB 261218D's real afterglow."""
    db = {
        **GRB261218D,
        46610: _grb261218d_follow_up(
            ". Unlike the earlier SVOM trigger sb26121801 (Liang et al., GCN 46491), this "
            "burst shows a bright optical afterglow."
        ),
    }
    records = gather_by_xref(46610, _fetch_from(db))
    assert [r["circularId"] for r in records] == [46610, 46496, 46491]
    actions = aggregate_event(records, RegexExtractor(), default_instrument_id=4, group_ids=[1])
    assert actions.source_aliases == ("GRB261218D", "sb26121802")
    assert actions.source is not None and actions.source.id == "GRB261218D"
    assert [p.mag for p in actions.photometry] == [18.5]
    assert not any("withdraws" in c for c in actions.comments)
    assert any("GCN 46491 (sb26121801)" in c for c in actions.comments)


def test_a_burst_id_given_for_another_grb_is_not_the_circulars_own() -> None:
    """In "after the false trigger of GRB 261218C (sb26121801)" the id is the
    other burst's; the run used to remember sb26121801 as GRB261218D and then post
    GRB 261218C's limits (46487, 46489) to it."""
    db = {
        **GRB261218D,
        46489: _rec(
            46489,
            "GRB 261218C",
            "GRB 261218C: SVOM/C-GFT optical upper limit",
            "We observed the field of GRB 261218C (SVOM burst-id sb26121801) detected by SVOM/ "
            "ECLAIRs (Liang et al., GCN 46486) with LATIOS on SVOM/C-GFT. Observations started "
            "at 2026-12-18T11:38:30  UTC, ~ 148 s after the trigger.\n\n"
            "i > 19.0 AB (5-sigma, mid-time 562 s after the trigger).",
        ),
        46610: _grb261218d_follow_up(
            ", about 4.5 h after the false trigger of GRB 261218C (sb26121801)."
        ),
    }
    actions = aggregate_event([db[46610]], RegexExtractor(), default_instrument_id=4)
    assert actions.source_aliases == ("GRB261218D",)

    poster = _Recorder()
    known: dict[str, str] = {}
    for cid in (46496, 46610, 46487, 46489):
        process_circular(
            db[cid],
            extractor=RegexExtractor(),
            poster=poster,
            fetch=_fetch_from(db),
            group_ids=[1],
            default_instrument_id=4,
            seen={},
            known_ids=known,
            placed={},
        )
    assert "sb26121801" not in known
    limits = [
        req["payload"]
        for plan in poster.plans
        for req in plan
        if req["path"] == "/photometry" and req["payload"].get("mag") is None
    ]
    assert limits == []  # GRB 261218C has no source: its only position is a 9-arcmin box


def test_a_burst_id_dated_another_day_is_not_the_grbs_own() -> None:
    """GCN 44190 gives GRB 260402A the id of GRB 260321A's trigger. Taken as the
    burst's own, it wrote the circular to GRB260321A's source and moved that 44
    degrees, onto GRB 260402A's FXT position."""
    record = _rec(
        44190,
        "GRB 260402A",
        "GRB 260402A / EP260402a: SVOM/VT optical upper limits",
        "SVOM/VT performed observations with automatic slew to the field of GRB 260402A "
        "triggered by SVOM/ECLAIRs (sb26032123, Tan et al., GCN 44181), SVOM/GRM (Tan et al., "
        "GCN 44181) and Einstein Probe (EP260402a, Zhao et al., GCN 44186). The observation "
        "started at 2026-04-02T10:44:07 UTC, approximately 13.8 minutes post trigger in the "
        "VT_B (400-650 nm) and VT_R (650-1000 nm) channels simultaneously.",
    )
    actions = aggregate_event([record], RegexExtractor(), default_instrument_id=4)
    assert actions.source_aliases == ("GRB260402A", "EP260402a")
    # The same sentence dated right is the burst's own id.
    dated = {**record, "body": record["body"].replace("sb26032123", "sb26040223")}
    actions = aggregate_event([dated], RegexExtractor(), default_instrument_id=4)
    assert "sb26040223" in actions.source_aliases


def test_a_gathered_circular_giving_the_event_a_second_burst_id_is_left_out() -> None:
    """A subject naming GRB 261218D with sb26121801 contradicts 46496's
    sb26121802; nothing in it can be told to be GRB 261218D's."""
    odd = _rec(
        46611,
        "GRB 261218D",
        "GRB 261218D / sb26121801: optical afterglow",
        "We observed the field of GRB 261218D (Pillas et al., GCN 46496).\n" + _AFTERGLOW_46610,
    )
    actions = aggregate_event(
        [GRB261218D[46496], odd, GRB261218D[46491]], RegexExtractor(), default_instrument_id=4
    )
    assert actions.source_aliases == ("GRB261218D", "sb26121802")
    assert [e.circular_id for e in actions.extractions] == [46496]
    assert actions.photometry == []
    assert any("GCN 46611 (GRB261218D, sb26121801)" in c for c in actions.comments)


# ---- cross-references to other events --------------------------------------

GRB251222A = {
    43203: _rec(
        43203,
        "GRB 251222A",
        "GRB 251222A / EP251222b: SVOM/VT optical rebrightening",
        "SVOM/VT performed an automatic slew on the burst GRB 251222A (SVOM trigger "
        "reference:sb25122206) triggered by SVOM/ECLAIRs (Yang et al., GCN 43188). The "
        "observation began at 2025-12-22T17:09:44 UTC, i.e. 238 seconds after T0, in the VT_B "
        "(400nm-650nm) and VT_R (650nm-1000nm) channels simultaneously.\n\n"
        "With the data received, the optical counterpart (Palmerio et al., GCN 43819; An et al., "
        "GCN 43194) was rising at early time to the peak of VT_R~17.37+/-0.02 mag at 389 sec. "
        "The measurements are derived in AB magnitude as follows: \n\n\n"
        " mid-time   |  exposure time   | band | mag (AB)\n"
        "------------|----------------- |-------------------\n"
        "  263 sec   |  50 sec          | VT_B |  18.27+/-0.03\n"
        "  263 sec   |  50 sec          | VT_R |  17.57+/-0.02\n",
    ),
    # Cited by 43203 through a typo (the real citation is GCN 43189): another
    # event entirely, whose limits Fritz shows on GRB251222A.
    43819: _rec(
        43819,
        "sb26021801",
        "sb26021801: SVOM/C-GFT upper limit",
        "We observed the field of sb26021801 detected by SVOM/ECLAIRs (Tan et al., GCN 43778) "
        "with LATIOS on SVOM/C-GFT. Observations started at 2026-02-18T16:23:38 UTC, ~11.14 hr "
        "after the trigger. \n\n"
        "| Mid_t - T0 (hr)| Exposure Time (s) | Band | Upper Limit (AB) |\n"
        "|----------------|-------------------|------|------------------|\n"
        "| 11.67          | 20×90              | i    |  20.7           |\n"
        "| 11.95          | 20×90              | g    |  20.7           |\n"
        "| 12.23          | 20×90              | r    |  20.9           |\n",
    ),
}


def test_a_mistyped_citation_does_not_bring_another_events_limits() -> None:
    records = gather_by_xref(43203, _fetch_from(GRB251222A))
    assert [r["circularId"] for r in records] == [43203, 43819]
    actions = aggregate_event(records, RegexExtractor(), default_instrument_id=4)
    # The body's "SVOM trigger reference:sb25122206" is the burst's own SVOM id;
    # the cited sb26021801 is another trigger and stays out.
    assert actions.source_aliases == ("GRB251222A", "EP251222b", "sb25122206")
    assert {p.altdata["circex_circular_id"] for p in actions.photometry} == {43203}
    assert [e.circular_id for e in actions.extractions] == [43203]
    assert any("GCN 43819 (sb26021801)" in c for c in actions.comments)


def test_a_comparison_citation_of_another_burst_is_left_out() -> None:
    """A comparison ("fainter than GRB 221009A (GCN 32632)") is a citation, not
    the same event: GRB 221009A's position, light curve and redshift stay off."""
    db = {
        46900: _rec(
            46900,
            "GRB 261230A",
            "GRB 261230A: optical afterglow",
            "We detect the optical afterglow of GRB 261230A at RA = 150.1234, Dec = +20.4321 "
            "(J2000). Observed on 2026-12-30 03:00 UTC, r = 19.5 +/- 0.05, much fainter than "
            "GRB 221009A at a similar epoch (GCN 32632).",
        ),
        # A stand-in for the cited circular: its own name, position, photometry
        # and redshift, all of which must stay with GRB 221009A.
        32632: _rec(
            32632,
            "GRB 221009A",
            "GRB 221009A: optical afterglow and redshift",
            "The optical afterglow of GRB 221009A is at RA = 288.26452, Dec = +19.77350 (J2000). "
            "Observed on 2022-10-10 03:00 UTC, r = 16.6 +/- 0.05. Absorption lines give a "
            "redshift z = 0.151.",
        ),
    }
    actions = aggregate_event(
        gather_by_xref(46900, _fetch_from(db)), RegexExtractor(), default_instrument_id=4
    )
    assert actions.source is not None
    assert actions.source.id == "GRB261230A"
    assert abs(actions.source.ra - 150.1234) < 1e-6
    assert {p.altdata["circex_circular_id"] for p in actions.photometry} == {46900}
    assert actions.redshift is None
    assert any("GCN 32632 (GRB221009A)" in c for c in actions.comments)


EP261216 = {
    46465: _rec(
        46465,
        "EP261216a",
        "EP261216a: Global MASTER-Net observations report",
        "MASTER-Tunka robotic telescope located in Russia (Applied Physics Institute, Irkutsk "
        "State University) was pointed to the EP261216a ( EP Team at NAOC/CAS et al., GCN "
        "46462) errorbox  89 sec after notice time and 2480 sec after trigger time at "
        "2026-12-16 12:54:31 UT, with upper limit up to  15.7 mag.",
    ),
    46462: _rec(
        46462,
        "EP261216a",
        "EP261216a/GRB 261216B: Einstein Probe detection of an X-ray transient",
        "We report on the detection of an X-ray transient by the Wide-field X-ray Telescope "
        "(WXT) on board the Einstein Probe (EP) mission, designated EP261216a. We note that "
        "EP261216a is spatially consistent with GRB 261216B previously reported by Zhao et al., "
        "GCN 46456.",
    ),
}


def test_designations_that_share_a_subject_are_one_event() -> None:
    """ "EP261216a/GRB 261216B" ties the EP name to the GRB name, which wins."""
    actions = aggregate_event(
        gather_by_xref(46465, _fetch_from(EP261216)), RegexExtractor(), default_instrument_id=4
    )
    assert actions.source_aliases == ("GRB261216B", "EP261216a")


# ---- event names a circular mistypes, or gives only as a trigger number -----
# createdOn is GCN's issue time (ms since the epoch); a typo's date is judged
# against it.

GRB250713A = {
    41112: {
        **_rec(
            41112,
            "GRB 270713A",
            "GRB 270713A: Kitab and AbAO Optical Observations",
            "We observed the field of GRB 250713A detected by SVOM/ECLAIRs (Maggi et. al, GCN "
            "41078) using the RC-36 telescope of the ISON-Kitab Observatory and the AS-32 "
            "telescope of the Abastumani Observatory (AbAO).",
        ),
        "createdOn": 1752782669055,  # 2025-07-17
    },
    41078: _rec(
        41078,
        "GRB 250713A",
        "GRB 250713A: SVOM detection of a long burst",
        "At 2025-07-13T17:06:26 UTC (T0), SVOM/ECLAIRs triggered and located the gamma-ray "
        "burst GRB 250713A (SVOM burst-id sb25071320).",
    ),
}


def test_a_mistyped_event_name_is_read_as_the_one_its_gather_backs() -> None:
    """GCN 41112's subject and eventId say "GRB 270713A", a date after it was
    issued, while its body observes GRB 250713A; taken as written, it was
    another event, and every GRB 250713A circular it cites was left out."""
    actions = aggregate_event(
        gather_by_xref(41112, _fetch_from(GRB250713A)), RegexExtractor(), default_instrument_id=4
    )
    assert actions.source_aliases == ("GRB250713A", "sb25071320")
    assert [e.circular_id for e in actions.extractions] == [41112, 41078]
    assert not any("left out" in c for c in actions.comments)


def test_a_burst_a_day_after_the_one_it_cites_keeps_its_own_name() -> None:
    """One digit off is also the next day's burst: a first circular on GRB
    250714A, issued that day, that names only GRB 250713A in its body is still
    about GRB 250714A."""
    db = {
        **GRB250713A,
        41120: {
            **_rec(
                41120,
                "GRB 250714A",
                "GRB 250714A: optical upper limits",
                "Unlike GRB 250713A (Maggi et al., GCN 41078), no optical source is detected.",
            ),
            "createdOn": 1752501600000,  # 2025-07-14
        },
    }
    actions = aggregate_event(
        gather_by_xref(41120, _fetch_from(db)), RegexExtractor(), default_instrument_id=4
    )
    assert actions.source_aliases == ("GRB250714A",)
    assert any("GCN 41078 (GRB250713A, sb25071320)" in c for c in actions.comments)


def test_an_event_id_the_gather_contradicts_gives_way_to_the_subject() -> None:
    """GCN 44732: eventId EP260626a (a later, real EP event), subject and body
    EP260526a. Its VT limits went nowhere, and every EP260526a circular it
    cites was left out as about other objects."""
    db = {
        44732: {
            **_rec(
                44732,
                "EP260626a",
                "EP260526a: SVOM/VT optical upper limits",
                "SVOM/VT performed ToO observations to the field of EP260526a triggered by "
                "Einstein Probe (Yang et al., GCN 44712). The observation started at "
                "2026-05-27T05:44:54 UTC, 20.022 hours post trigger.\n\n"
                "Mid time | Band | Exposure Time | 3 sigma upper limit\n"
                "21.53 h    VT_B       57*50 s        > 23.5 mag\n"
                "21.53 h    VT_R       57*50 s        > 23.3 mag\n",
            ),
            "createdOn": 1780023128846,  # 2026-05-29
        },
        44712: _rec(
            44712,
            "EP260526a",
            "EP260526a: Einstein Probe detection of a fast X-ray transient",
            "We report on the detection of a fast X-ray transient by the Wide-field X-ray "
            "Telescope (WXT) on board the Einstein Probe (EP) mission, designated EP260526a.",
        ),
    }
    actions = aggregate_event(
        gather_by_xref(44732, _fetch_from(db)), RegexExtractor(), default_instrument_id=4
    )
    assert actions.source_aliases == ("EP260526a",)
    assert [e.circular_id for e in actions.extractions] == [44732, 44712]
    assert {p.obj_id for p in actions.photometry} == {"EP260526a"}


def test_the_other_missions_prefix_on_the_bursts_date_is_the_burst() -> None:
    """GCN 39759, "EP 250317B: Fading optical counterpart detection by LCO",
    observes GRB 250317B; its r = 19.48 never reached the burst."""
    db = {
        39759: _rec(
            39759,
            "EP250317B",
            "EP 250317B: Fading optical counterpart detection by LCO",
            "We observed the field of the GRB 250317B triggered by SVOM/ECLAIRs (Zhao et al., GCN "
            "circ. 39752) in r filter of the 0.4-m SCICAM QHY600 at the Las Cumbres "
            "Observatory.\n\n"
            "|Date|\t\t|UTstart|\t|t-T0 (hours)|\t|Exp (sec)|\t|Filter|\t|Magnitude|\n"
            "2025-03-17\t08:39:27.93\t6.46\t\t2 x 300 \tr\t\tr = 19.48 +/- 0.11\n",
        ),
        39752: _rec(
            39752,
            "GRB 250317B",
            "GRB 250317B: SVOM detection of a burst",
            "At 2025-03-17T02:12:08 UTC (Tb) SVOM/ECLAIRs triggered on the gamma-ray burst GRB "
            "250317B (SVOM burst-id sb25031701).",
        ),
    }
    actions = aggregate_event(
        gather_by_xref(39759, _fetch_from(db)), RegexExtractor(), default_instrument_id=4
    )
    assert actions.source_aliases == ("GRB250317B", "sb25031701")
    assert [(p.obj_id, p.mag) for p in actions.photometry] == [("GRB250317B", 19.48)]


def test_a_century_written_into_a_grb_name_is_the_same_burst() -> None:
    """GCN 39969: subject "GRB20250327B", eventId cut to "GRB 202503"; the
    redshift went to a source GRB202503."""
    db = {
        39969: _rec(
            39969,
            "GRB 202503",
            "GRB20250327B: 45th Parallel Observatory upper limit ",
            "We imaged the field of GRB 250327B detected by SVOM (burst-id sb25032706, GCN "
            "Circular 39888).",
        ),
        39888: _rec(
            39888,
            "GRB 250327B",
            "GRB 250327B: SVOM detection of a burst",
            "SVOM/ECLAIRs triggered on the gamma-ray burst GRB 250327B (SVOM burst-id sb25032706) "
            "starting at 2025-03-27T21:11:27 UTC (Tb).",
        ),
    }
    actions = aggregate_event(
        gather_by_xref(39969, _fetch_from(db)), RegexExtractor(), default_instrument_id=4
    )
    assert actions.source_aliases == ("GRB250327B", "sb25032706")
    assert [e.circular_id for e in actions.extractions] == [39969, 39888]


def test_the_short_and_tns_forms_of_an_frb_name_are_one_burst() -> None:
    """ "FRB 250316A" (GCN 39853) and "FRB 20250316A" (GCN 39839) made two
    sources at one position, and each left the other's circulars out."""
    db = {
        39853: _rec(
            39853,
            None,
            "FRB 250316A: DDOTI Continued Optical Observations (Third Epoch)",
            "We observed the field of FRB 250316A (ID=439373176) detected by CHIME/FRB (Mason, "
            "ATel #17081). This non-detection is consistent with Aryan et al. 2025, Circ. GCN "
            "39839.",
        ),
        39839: _rec(
            39839,
            "FRB 20250316A",
            "FRB 20250316A: Kinder optical upper limits of the Einstein Probe candidate X-ray "
            "source  EP J120944.2+585060 ",
            "We observed the field of the fast radio burst 20250316A (Ng et al., ATel#17081).",
        ),
    }
    actions = aggregate_event(
        gather_by_xref(39853, _fetch_from(db)), RegexExtractor(), default_instrument_id=4
    )
    assert actions.source_aliases == ("FRB20250316A",)
    assert [e.circular_id for e in actions.extractions] == [39853, 39839]


EP251102A = {
    42546: _rec(
        42546,
        "EP251102a",
        "EP251102a (WXT 11900459650): LCO observations confirm COLIBRÍ candidate",
        "We observed the field of the new transient event EP251102a (Trigger ID: 11900459650) "
        "detected by the Einstein Probe Wide-field X-ray Telescope (EP-WXT). The candidate "
        "counterpart identified by Schneider et al. (GCN 42544) is faintly detected in our "
        "subtraction.",
    ),
    42544: _rec(
        42544,
        None,
        "EP251102.890: COLIBRÍ optical counterpart candidate",
        "We imaged the field of the EP251102.890 (ID=11900459650) using the DDRAGO two-channel "
        "wide-field imager on the COLIBRÍ telescope. We observed from 2025-11-03T08:25:56 to "
        "08:45:03 UTC.\n\n"
        "We detect an uncatalogued source consistent with the WXT 2.46 arcmin error circle at:\n\n"
        "RA(J2000) = 7:32:39.05 = 113.1627 degrees\n"
        "Dec(J2000) = +7:19:21.3 = +7.3226 degrees\n"
        "with an uncertainty of 0.5 arcsec.\n\n"
        "The preliminary magnitudes for this source are:\n\n"
        "r = 20.03 +/- 0.07\n"
        "z = 19.80 +/- 0.12\n",
    ),
}


def test_a_trigger_number_ties_a_circular_naming_no_ep_letter_to_its_event() -> None:
    """GCN 42544 names "EP251102.890 (ID=11900459650)", the number 42546 gives
    EP251102a; read as a letterless "EP251102", it was left out of every
    EP251102a gather and its detection and position went to a source of its own."""
    actions = aggregate_event(
        gather_by_xref(42546, _fetch_from(EP251102A)), RegexExtractor(), default_instrument_id=4
    )
    assert actions.source_aliases == ("EP251102a",)
    assert [e.circular_id for e in actions.extractions] == [42546, 42544]
    assert actions.source is not None and actions.source.id == "EP251102a"
    assert (actions.source.ra, actions.source.dec) == pytest.approx((113.16271, 7.32258), abs=1e-4)
    assert {p.obj_id for p in actions.photometry} == {"EP251102a"}


def test_a_letterless_ep_name_alone_makes_no_source() -> None:
    """Seeded alone, GCN 42544 made a source "EP251102" that stayed a duplicate
    of EP251102a once the circulars citing it gave the detection to EP251102a."""
    actions = aggregate_event([EP251102A[42544]], RegexExtractor(), default_instrument_id=4)
    assert actions.source is None
    assert _source_ids(_plan(actions)) == []


def test_without_the_number_a_letterless_ep_name_takes_its_gathers_letter() -> None:
    db = {
        **EP251102A,
        42597: _rec(
            42597,
            "EP251102a",
            "EP251102a: Xinglong 2.16-m clear-band observations of the optical counterpart",
            "We observed the field of the X-ray transient EP251102a, detected by EP/WXT. This "
            "position is consistent with the candidate counterpart identified by Schneider et "
            "al. (GCN 42544).",
        ),
    }
    db[42544] = {**db[42544], "body": db[42544]["body"].replace(" (ID=11900459650)", "")}
    actions = aggregate_event(
        gather_by_xref(42597, _fetch_from(db)), RegexExtractor(), default_instrument_id=4
    )
    assert [e.circular_id for e in actions.extractions] == [42597, 42544]
    assert {p.obj_id for p in actions.photometry} == {"EP251102a"}


EP260329B = {
    44142: _rec(
        44142,
        "EP260329b",
        "EP260329b: Einstein Probe detection of an X-ray transient",
        "We report on the detection of an X-ray transient by the Wide-field X-ray Telescope "
        "(WXT) on board the Einstein Probe (EP) mission, designated EP260329b. The transient "
        "triggered EP-WXT (ID: 01709259209) at 2026-03-29T10:36:00 (UTC). The FXT position is "
        "consistent with the optical counterpart reported by Zhu et al. (GCN 44140).",
    ),
    44140: _rec(
        44140,
        None,
        "EP-WXT trigger 01709259209: TRT optical counterpart detection",
        "We observed the field of EP260329a detected by the Einstein Probe (EP) (Trigger ID: "
        "01709259209 ), using the 0.7-m telescope of the Thai Robotic Telescope network (TRT).\n\n"
        "The uncatalogued source is located at:\n\n"
        "R.A. (J2000) = 12:05:14.95 \n"
        "Dec.( J2000) = +4:21:05.8\n\n"
        "with an uncertainty of ~ 0.8 arcsec.\n\n"
        "The optical counterpart is clearly detected in the stacked image with the measured "
        "brightness of R = 18.4 +/- 0.1 at a mid-time of 10:47:20 UTC on 2026-03-29.",
    ),
}


def test_a_trigger_number_outranks_a_mistaken_ep_name_in_the_body() -> None:
    """GCN 44140 observed "EP260329a ... (Trigger ID: 01709259209)", the trigger
    GCN 44142 designates EP260329b: its R = 18.4 went to EP260329a, which has no
    source, and 44142 left it out."""
    actions = aggregate_event(
        gather_by_xref(44142, _fetch_from(EP260329B)), RegexExtractor(), default_instrument_id=4
    )
    assert actions.source_aliases == ("EP260329b",)
    assert [e.circular_id for e in actions.extractions] == [44142, 44140]
    assert [(p.obj_id, p.mag) for p in actions.photometry] == [("EP260329b", 18.4)]


def test_a_circular_naming_only_the_trigger_number_is_the_events() -> None:
    """GCN 42387, "EP/WXT 01709247295: GOTO optical afterglow candidate", names
    no event; GCN 42388 designates trigger 01709247295 EP251023a. GOTO25ixt
    stays a candidate of its own, now of EP251023a."""
    db = {
        42388: _rec(
            42388,
            "EP251023a",
            "EP251023a: Einstein Probe detection of an X-ray transient",
            "We report on the detection of an X-ray transient by the Wide-field X-ray Telescope "
            "(WXT) on board the Einstein Probe (EP) mission, designated EP251023a. The transient "
            "triggered EP-WXT (ID: 01709247295) at 2025-10-23T02:31:09 (UTC). The source is "
            "spatially consistent with the counterpart reported in optical bands (Wortley et al. "
            "GCN 42387).",
        ),
        42387: _rec(
            42387,
            None,
            "EP/WXT 01709247295: GOTO optical afterglow candidate.",
            "We report on optical observations with the Gravitational-wave Optical Transient "
            "Observer (GOTO) in response to Einstein Probe alert 01709247295.\n\n"
            "A new optical source, GOTO25ixt, is identified within the WXT 90% localisation "
            "region with coordinates:\n\n"
            "RA,DEC (J2000) =127.134217, 20.86431 | 08:28:32.21, +20:51:51.51\n\n"
            "The source was initially detected with magnitude L = 18.57 ± 0.06 AB mag (+2.9h) "
            "at 2025-10-23 05:25:22.\n",
        ),
    }
    actions = aggregate_event(
        gather_by_xref(42388, _fetch_from(db)), RegexExtractor(), default_instrument_id=4
    )
    assert actions.source_aliases == ("EP251023a",)
    assert [e.circular_id for e in actions.extractions] == [42388, 42387]
    assert [c.id for c in actions.candidate_sources] == ["GOTO25ixt"]
    assert not any("left out" in c for c in actions.comments)


def test_a_second_svom_id_for_the_events_grb_is_another_of_its_names() -> None:
    """SVOM numbers its ECLAIRs and GRM triggers apart: GCN 42534 gives "GRB
    251103A (SVOM burst-id sb25110301)", GCN 42552 "GRB 251103A (SVOM trigger
    reference: sb25110302)", and 42552 was left out as about another object."""
    eclairs = _rec(
        42534,
        "GRB 251103A",
        "GRB 251103A: SVOM detection of a bright burst",
        "At 2025-11-03T04:46:21 UTC (T0), SVOM/ECLAIRs triggered and located the gamma-ray "
        "burst GRB 251103A (SVOM burst-id sb25110301).",
    )
    grm = _rec(
        42552,
        "GRB 251103A",
        "GRB 251103A: SVOM/GRM observation",
        "SVOM/GRM was triggered in-flight by a burst GRB 251103A (SVOM trigger reference: "
        "sb25110302) at 2025-11-03T04:46:28.000 UTC (T0), which is also detected by "
        "SVOM/ECLAIRs (Hu et al., GCN#42534).",
    )
    for records in ([eclairs, grm], [grm, eclairs]):
        actions = aggregate_event(records, RegexExtractor(), default_instrument_id=4)
        assert actions.source_aliases == ("GRB251103A", "sb25110301", "sb25110302")
        assert len(actions.extractions) == 2
        assert not any("left out" in c for c in actions.comments)


# ---- GRB 261201A: two candidates in a 15-degree GBM box --------------------

GRB261201A = {
    46395: _rec(
        46395,
        "GRB 261201A",
        "GRB 261201A: Fermi GBM Final Real-time Localization",
        "At 03:00:07 UT on 1 Dec 2026, the Fermi Gamma-ray Burst Monitor (GBM) triggered and "
        "located GRB 261201A (trigger 817786812.027794 / 261201125).\n\n"
        "The on-ground calculated location, using the Fermi GBM trigger data, is RA = 352.3, "
        "Dec = -45.4 (J2000 degrees, equivalent to J2000 23h 29m, -45d 23'), with a statistical "
        "uncertainty of 15.4 degrees.",
    ),
    46404: _rec(
        46404,
        "GRB 261201A",
        "GRB 261201A: GOTO detects two fading optical sources within the Fermi localisation "
        "of a short GRB",
        "We report on optical observations with the Gravitational-wave Optical Transient "
        "Observer (GOTO; Steeghs et al. 2022, Dyer et al. 2024) in response to the Fermi/GBM "
        "alert GRB 261201A (Fermi GBM Team, GCN #46395), a short GRB.\n\n"
        "Observations covering the localisation area began at 2026-12-01 09:56:47 UT, (+6.94h "
        "post trigger) and continued through to 2026-12-03 11:56:27 UT (+56.94h post trigger)."
        "\n\nWithin the GRB localisation, we identify 2 fading transients with constraining "
        "pre-trigger limits.\n\n"
        "GOTO26ncg/AT2026alij (RA,Dec = 2.762596, -51.05367) is located within the 49% credible "
        "region and was detected at L=19.58±0.08 AB mag at 2026-12-01 10:28:34 UT (t0 +7.47h). "
        "Two further detections were made: L=19.44 ± 0.06 AB mag (t0 +8.59h) and L=19.54 ± 0.09 "
        "(+9.71h). In pre-trigger stacked ATLAS data (forced photometry service, Shingles et al. "
        "(2021)) taken between 2026-11-30 19:37:18 UT and 2026-11-30 20:07:04 UT (t0 -7.38h) we "
        "do not detect a transient with a 5-sigma limit m_o > 20.3 mag.\n"
        "The source is 2.3” offset from B=18.75 mag galaxy with photo_z=0.04±0.01 (Legacy "
        "Survey, DR11).\n\n"
        "GOTO26nca/AT2026alhu (RA,Dec = 14.297061, -36.5905) is located within the 75% credible "
        "region and was detected at L=19.71±0.11 AB mag at 2026-12-01 10:08:48 UT (t0 + 7.14h). "
        "Two further detections were made with L= 19.64 ± 0.07 (+7.71h) and L=20.06 ± 0.18 "
        "(+55.18h). The transient is not detected in images taken at 2026-11-30 10:11:52 UT "
        "(-16.8h) with 5-sigma limit L>20.44 AB mag.\n"
        "It is 5.7” offset from the B=15.59 mag galaxy ESO 351-G 024 with spec_z=0.0567±0.0005 "
        "(1998MNRAS.300..417R ) implying a distance of ~260 Mpc.\n\n"
        "We stress that given the current dataset, we cannot rule out unrelated SN phenomena.",
    ),
    46408: _rec(
        46408,
        "GRB 261201A",
        "GRB 261201A: LCO optical observations of AT 2026alij",
        "We observed the transient AT 2026alij (O'Neill et al., GCN 46404), identified by GOTO as "
        "a potential candidate counterpart to the short GRB 261201A (Fermi GBM team, GCN 46395). "
        "We used the 1-m telescopes located at Sutherland Observatory (South Africa) equipped "
        "with the SINISTRO instrument. Observations consisted of 6 x 300 s exposures in the SDSS "
        "r band, though only the first 3 images were usable. Observations started at 21:02:55 "
        "UT on 2026 December 4.\n\n"
        "After performing image subtraction of our data against Dark Energy Survey archival "
        "images, we detect AT 2026alij with an AB magnitude:\n\n"
        "r  = 21.0 +/- 0.04 (mid-time 3.76 d post trigger)",
    ),
    46409: _rec(
        46409,
        "GRB 261201A",
        "GRB 261201A: ENGRAVE VLT/X-shooter classification of the type-Ib SN 2026alij (likely "
        "Ca-rich)",
        "We observed AT 2026alij, the fast fading transient discovered by O’Neill et al. (GCN "
        "46404; see also Sanchez-Sierras et al., GCN 46408), contained in the sky localisation "
        "region of the short GRB 261201A (Fermi GBM team, GCN 46395). Our data were secured "
        "using the X-shooter spectrograph, covering the wavelength range 3000-21000 AA, and our "
        "observations began on 2026 December 5 at 01:21:25 UT (3.93 days after the Fermi "
        "trigger).\n\n\n"
        "In our acquisition image, we measure a magnitude r = 20.65 +/- 0.10 (AB), though we "
        "caution that this value is likely affected by the underlying host galaxy contribution."
        "\n\nDetection of a number of narrow emission lines allows us to securely measure the "
        "redshift of the host (so far not catalogued) to be z = 0.0505 +/- 0.0001.\n\n\n"
        "The transient spectrum is a good match to the Ca-rich SN 2016hgs (De et al. 2018, "
        "doi:10.3847/1538-4357/aadf8e) at -4 to -5 days before peak.",
    ),
    46425: _rec(
        46425,
        "GRB 261201A",
        "GRB 261201A: T80S Optical Follow up of AT 2026alhu",
        "We obtained optical imaging of AT 2026alhu (GOTO26nca; O'Neill et al., GCN 46404), one "
        "of two fading transients reported in the Fermi GBM localization of the short GRB "
        "261201A (Fermi GBM Team, GCN 46395), with the T80S 0.8-m robotic telescope and T80S-Cam "
        "imager (1.4x1.4 deg) at Cerro Tololo.\n\n"
        "We detect AT 2026alhu in both difference images at the GOTO position (RA, Dec = "
        "00:57:11.29, -36:35:25.8; J2000). PSF photometry on the subtracted frames gives:\n\n"
        "MJD | Filter | Mag | Uncertainty \n"
        "61380.06586 | r | 20.4 | 0.1 \n"
        "61380.08585 | i | 20.2 | 0.1\n\n"
        "The source is consistent with being in ESO 351-G 024 (z = 0.0567; O'Neill et al., GCN "
        "46404).",
    ),
}

# The seed: a late circular citing the whole flurry, about one of the candidates.
GRB261201A_SEED = _rec(
    46558,
    "GRB 261201A",
    "GRB 261201A / SN 2026alij: WS1000 R,V SN optical observations",
    "We observed the SN 2026alij (GOTO26ncg/AT2026alij) initially detected in gamma-rays as GRB "
    "261201A by Fermi/GBM, GCN 46395) and discovered in optic (O'Neill et al. GCN 46404) with "
    "the 1-m WS1000 telescope of the Obstech observatory in Chile.\n\n"
    "With the exception of the observations from 2026 December 6, for which only an upper limit "
    "was obtained, we detected a transient at the location reported by (O'Neill et al. GCN "
    "46404): RA, Dec (J2000) = 2.762596, -51.05367), later  observed by (Sanchez-Sierras et "
    "al., GCN 46408; Santos et al., GCN 46425).\n\n"
    "At the redshift of z = 0.0505 (Cheng et al., GCN 46409), the Rc = 19.47 at 16.1 days in our "
    "observations corresponds to an absolute magnitude of SN about M_R = -17.4.",
)


def _grb261201a_actions() -> SkyPortalActions:
    records = [GRB261201A_SEED, *GRB261201A.values()]
    return aggregate_event(records, _StatedError(), default_instrument_id=4, group_ids=[1])


def test_the_gbm_centroid_is_not_a_source() -> None:
    actions = _grb261201a_actions()
    assert actions.source is None
    assert actions.source_aliases == ("GRB261201A",)
    assert any("error region (15.400 deg)" in c for c in actions.comments)
    plan = _plan(actions)
    assert "GRB261201A" not in _source_ids(plan)
    assert not [path for m, path, _ in plan if path.startswith("/sources/GRB261201A")]


def test_each_candidate_becomes_its_own_source() -> None:
    actions = _grb261201a_actions()
    candidates = {c.id: (round(c.ra, 4), round(c.dec, 4)) for c in actions.candidate_sources}
    # AT2026alhu is where GCN 46404 places it after its name, which T80S restates
    # to the same 0.3 arcsec (GCN 46425); the earlier statement holds the tie.
    assert candidates == {"AT2026alij": (2.7626, -51.0537), "AT2026alhu": (14.2971, -36.5905)}


def test_each_candidate_carries_its_own_photometry() -> None:
    actions = _grb261201a_actions()
    by_object: dict[str, set[tuple[int, float | None]]] = {}
    for point in actions.photometry:
        by_object.setdefault(point.obj_id, set()).add(
            (point.altdata["circex_circular_id"], point.mag)
        )
    assert set(by_object) == {"AT2026alij", "AT2026alhu"}
    # GOTO's discovery points split by the paragraph naming each candidate.
    assert {(46404, 19.58), (46404, 19.44), (46404, 19.54)} <= by_object["AT2026alij"]
    assert {(46404, 19.71), (46404, 19.64), (46404, 20.06)} <= by_object["AT2026alhu"]
    # Follow-ups about one candidate go to it, never to the other or to the GRB.
    assert (46408, 21.0) in by_object["AT2026alij"]
    assert (46409, 20.65) in by_object["AT2026alij"]
    assert not {c for c, _ in by_object["AT2026alhu"]} & {46408, 46409}
    plan = _plan(actions)
    assert _photometry_ids(plan) == {"AT2026alij", "AT2026alhu"}


def test_the_spectroscopic_redshift_goes_to_its_candidate() -> None:
    actions = _grb261201a_actions()
    z = {cid: value for cid, value, _ in actions.candidate_redshifts}
    assert z["AT2026alij"] == 0.0505
    assert z["AT2026alhu"] == 0.0567
    plan = _plan(actions)
    assert ("PATCH", "/sources/AT2026alij") in [(m, p) for m, p, _ in plan]
    patch = next(pl for m, p, pl in plan if (m, p) == ("PATCH", "/sources/AT2026alij"))
    assert patch["redshift"] == 0.0505


def test_a_multi_candidate_report_seeded_alone_still_splits_by_paragraph() -> None:
    """GCN 46404 is the first circular naming the candidates; the stream sees it
    with only the GBM circular behind it.

    The extractor reads one position from it, in AT2026alij's paragraph; the
    other, "GOTO26nca/AT2026alhu (RA,Dec = 14.297061, -36.5905)", places
    AT2026alhu by its name. Each candidate is created with its own points, and
    none land on the GRB.
    """
    actions = aggregate_event(
        [GRB261201A[46404], GRB261201A[46395]], _StatedError(), default_instrument_id=4
    )
    assert actions.source is None
    assert [(c.id, c.ra) for c in actions.candidate_sources] == [
        ("AT2026alij", 2.762596),
        ("AT2026alhu", 14.297061),
    ]
    assert {p.obj_id for p in actions.photometry} == {"AT2026alij", "AT2026alhu"}
    assert _photometry_ids(_plan(actions)) == {"AT2026alij", "AT2026alhu"}


# ---- IceCube-261123A: the candidate's point is not the neutrino's -------------

ICECUBE261123A = {
    46345: _rec(
        46345,
        "IceCube-261123A",
        "IceCube-261123A - IceCube observation of a high-energy neutrino candidate track-like "
        "event",
        "On 26-11-23 at 06:54:16.99 UT IceCube detected a track-like event with a moderate "
        "probability of being of astrophysical origin. \n\n"
        "Date: 26-11-23\nTime: 06:54:16.99 UT\nRA: 320.45 (+1.59/-1.35 deg 90% PSF containment) "
        "J2000\nDec: 24.58 (+1.68/-1.56 deg 90% PSF containment) J2000",
    ),
    46370: _rec(
        46370,
        "IceCube-261123A",
        "IceCube-261123A: One candidate from the Zwicky Transient Facility",
        "As part of the ZTF neutrino follow up program (Stein et al. 2023), we observed the "
        "localization region of the neutrino event IceCube-261123A (Zegarelli et. al, GCN 46345) "
        "with the Palomar 48-inch telescope, equipped with the 47 square degree ZTF camera "
        "(Bellm et al. 2019, Graham et al. 2019). We started observations in the g- and r-band "
        "beginning at 2026-11-24 01:35 UTC, approximately 18.7 hours after event time.\n\n"
        "+---------------------------------------------------------------------------------+\n"
        "| ZTF Name     | IAU Name   | RA (deg)    | DEC (deg)   | Filter | Mag   | MagErr |\n"
        "+---------------------------------------------------------------------------------+\n"
        "| ZTF26accqpcr | AT2026ahvn | 320.8718982 | +25.3739940 | r      | 19.29 | 0.05   |\n"
        "+---------------------------------------------------------------------------------+\n",
    ),
    46386: _rec(
        46386,
        "IceCube-261123A",
        "Classification of AT 2026ahvn in the errorbox of IceCube-261123A",
        "We report the classification of AT2026ahvn (Sollerman et al., TNSTR4416), transient "
        "candidate within the error area of the IceCube-261123A high-energy neutrino track-like "
        "event (Zegarelli, GCN 46345) identified by Eranhalodi et al., GCN 46370.\n\n"
        "The spectrum is consistent with a type I SN about 15-20 days after peak. The redshift is "
        "uncertain and no secure host association is available, as the transient appears "
        "hostless. We derive good matches at z = 0.075 with a SN Ia and at z = 0.1 with a SN "
        "Ic-BL.",
    ),
    46398: _rec(
        46398,
        "IceCube-261123A",
        "IceCube-261123A: Classification of SN 2026ahvn as a Type Ia supernova",
        "We observed ZTF26accqpcr/SN 2026ahvn, reported as a possible counterpart (Eranhalodi et "
        "al., GCN 46370) to IceCube-261123A (Zegarelli et al., GCN 46345).\n\n"
        "The spectrum matches well to templates of a Type Ia supernova, and the transient is "
        "therefore unrelated to the neutrino.",
    ),
    46429: _rec(
        46429,
        "IceCube-261123A",
        "IceCube-261123A: BOOTES-4/MET optical upper limit at the position of SN 2026ahvn",
        "We observed the position of SN 2026ahvn (ZTF26accqpcr, originally AT 2026ahvn) with the "
        "BOOTES-4/MET robotic telescope at Lijiang Observatory, China. ZTF reported the transient "
        "at RA = 320.871898 deg, Dec = +25.373994 deg within the 90% localization region of "
        "IceCube-261123A (Eranhalodi et al., GCN 46370; Zegarelli et al., GCN 46345).\n"
        "Observations began on 2026 December 5 at 13:05:39 UT. We obtained 20 unfiltered "
        "exposures of 60 s each. In the coadded image, we find no significant source at the "
        "reported position of the supernova, to a 5-sigma limiting magnitude of 19.57.",
    ),
}


def test_a_placeholder_in_the_iau_name_column_is_no_source_id() -> None:
    """GCN 46370's table with a second candidate not yet on TNS, its IAU-name cell
    "-": the plan POSTed /sources {id: "-"}, an object every such row would share."""
    second = "| ZTF26accxyzq | -          | 321.4012345 | +24.9876543 | g      | 20.11 | 0.12   |\n"
    first = "| ZTF26accqpcr | AT2026ahvn | 320.8718982 | +25.3739940 | r      | 19.29 | 0.05   |\n"
    record = dict(ICECUBE261123A[46370])
    record["body"] = record["body"].replace(first, first + second)
    actions = aggregate_event(
        [record, ICECUBE261123A[46345]], RegexExtractor(), default_instrument_id=4, group_ids=[1]
    )
    assert sorted(c.id for c in actions.candidate_sources) == ["AT2026ahvn", "ZTF26accxyzq"]
    plan = _plan(actions)
    assert "-" not in _source_ids(plan)
    assert _photometry_ids(plan) == {"AT2026ahvn", "ZTF26accxyzq"}


def test_the_ztf_candidates_photometry_is_not_the_neutrinos() -> None:
    records = [ICECUBE261123A[46429], *(ICECUBE261123A[c] for c in (46370, 46345, 46398, 46386))]
    actions = aggregate_event(records, RegexExtractor(), default_instrument_id=4, group_ids=[1])
    assert actions.source_aliases == ("IceCube-261123A",)
    assert {p.obj_id for p in actions.photometry} == {"AT2026ahvn"}
    assert [c.id for c in actions.candidate_sources] == ["AT2026ahvn"]
    candidate = actions.candidate_sources[0]
    assert (round(candidate.ra, 4), round(candidate.dec, 4)) == (320.8719, 25.374)
    # The ZTF position is the candidate's, never the neutrino's.
    assert actions.source is None or abs(actions.source.ra - 320.8719) > 0.1
    assert {cid for cid, _, _ in actions.candidate_redshifts} <= {"AT2026ahvn"}
    plan = _plan(actions)
    assert _photometry_ids(plan) == {"AT2026ahvn"}
    assert "IceCube-261123A" not in _photometry_ids(plan)


_ZTF_TABLE_HEAD = (
    "+--------------------------------------------------------------------------------+\n"
    "| ZTF Name     | IAU Name  | RA (deg)    | DEC (deg)   | Filter | Mag   | MagErr |\n"
    "+--------------------------------------------------------------------------------+\n"
)
_ZTF_TABLE_FOOT = (
    "+--------------------------------------------------------------------------------+\n\n"
)

ICECUBE_NO_CANDIDATES = {
    40421: _rec(
        40421,
        "IceCube-250506A",
        "IceCube-250506A: No Transient Candidates from the Zwicky Transient Facility",
        "We started observations in the g- and r-band beginning at 2025-05-08 04:24 UTC, "
        "approximately 38.2 hours after event time. We are left with the following "
        "high-significance candidate, lying within the 90.0% localization of the skymap.\n\n"
        + _ZTF_TABLE_HEAD
        + "| ZTF23aabbszx | AT2023fyh | 116.1542766 | +35.3663416 | r      | 19.29 | 0.17   |\n"
        + _ZTF_TABLE_FOOT
        + "ZTF23aabbszx is a nuclear source, and was first detected on 2023-01-25. It has a "
        "spectrum in DESI, with a redshift of z=0.3860 and clear AGN signatures. It similarly "
        "has AGN-like WISE colours of W1-W2=0.76. Based on this, we conclude that ZTF23aabbszx "
        "is an AGN.",
    ),
    41055: _rec(
        41055,
        "IceCube-250708A",
        "IceCube-250708A: No Candidate Transients from the Zwicky Transient Facility",
        "We started observations in the g- and r-band beginning at 2025-07-08 05:00 UTC.\n\n"
        + _ZTF_TABLE_HEAD
        + "| ZTF25abanmjp |  -------  | 222.4281885 | +26.5431350 | r      | 20.63 | 0.13   |\n"
        + _ZTF_TABLE_FOOT
        + "ZTF25abanmjp was first detected on 2025-06-10. It is nuclear, with a WISE-detected "
        "host (W1-W2=0.58). With these colours, this galaxy is a likely AGN. We conclude that "
        "ZTF25abanmjp likely arises from AGN variability.",
    ),
}


def test_a_candidate_a_no_candidates_circular_calls_an_agn_lends_the_neutrino_nothing() -> None:
    """GCN 40421's only coordinates are the table row of AT2023fyh, an AGN it rules
    out: they made IceCube-250506A a source there, with the AGN's 2023 row and its
    DESI redshift. Nor does the AGN become a source of its own."""
    actions = aggregate_event(
        [ICECUBE_NO_CANDIDATES[40421]], RegexExtractor(), default_instrument_id=4, group_ids=[1]
    )
    assert actions.source is None
    assert actions.candidate_sources == ()
    assert actions.photometry == []
    assert actions.redshift is None and actions.candidate_redshifts == ()
    assert actions.source_aliases == ("IceCube-250506A",)
    assert _plan(actions) == []


def test_a_candidate_the_body_calls_an_agn_is_dropped_whatever_the_subject() -> None:
    """GCN 41055's verdict ("likely arises from AGN variability") disowns ZTF25abanmjp
    on its own; here the subject announcing no candidates is taken away."""
    for record in (
        ICECUBE_NO_CANDIDATES[41055],
        {**ICECUBE_NO_CANDIDATES[41055], "subject": "IceCube-250708A: ZTF observations"},
    ):
        actions = aggregate_event([record], RegexExtractor(), default_instrument_id=4)
        assert actions.candidate_sources == ()
        assert actions.photometry == []


ICECUBE260315A = {
    44023: _rec(
        44023,
        "IceCube-260315A",
        "IceCube Alert-260315A/AT2026fpm Automatic MASTER optical blue counterpart  candidate",
        "MASTER OT J114437.99-023613.5/AT 2026fpm discovery\n\n"
        "MASTER-OAFA auto-detection system [4]\ndiscovered OT source at (RA, Dec) = 11h 44m "
        "37.99s -02d 36m 13.5s on 2026-03-15.10943 UT very close to center of neutrino "
        "errorbox (GCN Circular #44017).\n\n"
        "The OT magnitude in 'CLEAR' filter is 19.2m\n(mlim = 20.0).",
    ),
    44026: _rec(
        44026,
        "IceCube-260315A",
        "IceCube-260315A: COLIBRÍ optical observations",
        "We imaged the field of IceCube 260315A (The IceCube Collaboration, GCN Circ. 44017) "
        "using the DDRAGO two-channel wide-field imager on the COLIBRÍ telescope. We observed "
        "from 2026-03-16 06:23:48 to 09:13:24 UTC (from 28 to 30.9 hours after the trigger) and "
        "obtained 63 minutes of exposure in the g, r filters, and 126 minutes in the z "
        "filter.\n\n"
        "We detected the optical counterpart candidate AT 2026fpm reported by Segura et al., GCN "
        "Circ. 44023, at a preliminary magnitude of:\n\n"
        "g = 19.94 +/- 0.01\nr = 19.69 +/- 0.01\nz = 19.66 +/- 0.01\n\n"
        "This would indicate that AT 2026 fpm is a known variable source.",
    ),
}


def test_a_neutrino_circulars_rows_of_its_one_candidate_reach_the_candidate() -> None:
    """GCN 44026's g/r/z of AT 2026fpm went to IceCube-260315A, which has only a
    neutrino region, and were dropped; AT2026fpm has GCN 44023's position."""
    poster = _Recorder()
    result = process_circular(
        ICECUBE260315A[44026],
        extractor=RegexExtractor(),
        poster=poster,
        fetch=ICECUBE260315A.get,
        group_ids=[1],
        default_instrument_id=4,
        exists=set().__contains__,
    )
    assert result.status == "posted" and result.obj_id == "AT2026fpm"
    plan = [(r["method"], r["path"], r["payload"]) for r in poster.plans[0]]
    assert _source_ids(plan) == ["AT2026fpm"]
    mags = sorted(p["mag"] for m, path, p in plan if path == "/photometry")
    assert mags == [19.66, 19.69, 19.94]
    assert _photometry_ids(plan) == {"AT2026fpm"}


def test_a_neutrino_alert_gets_no_source_at_its_candidates_position() -> None:
    actions = aggregate_event(
        [ICECUBE260315A[44023], ICECUBE260315A[44026]], RegexExtractor(), default_instrument_id=4
    )
    assert actions.source is None
    assert any("neutrino alert" in c for c in actions.comments)
    assert [c.id for c in actions.candidate_sources] == ["AT2026fpm"]


# ---- GW candidates: localized by a sky map, never by a circular's coordinates --

S250818K = {
    41414: _rec(
        41414,
        "LIGO/Virgo/KAGRA S250818k",
        "LIGO/Virgo/KAGRA S250818k: Candidates from the Zwicky Transient Facility",
        "We observed the localization region of the LVK trigger S250818k with the Palomar "
        "48-inch telescope, equipped with the 47 square degree ZTF camera.\n\n"
        "We highlight one of these candidates, ZTF25abjmnps/AT2025ulz.\n\n"
        "+--------------------------------------------------------------------------------+\n"
        "| ZTF Name     | IAU Name  | RA (deg)    | DEC (deg)   | Filter | Mag   | MagErr |\n"
        "+--------------------------------------------------------------------------------+\n"
        "| ZTF25abjmnps | AT2025ulz | 237.9757129 | +30.9023146 | r      | 21.29 | 0.13   |\n"
        "+--------------------------------------------------------------------------------+\n",
    ),
    41443: _rec(
        41443,
        "LIGO/Virgo/KAGRA S250818k",
        "LIGO/Virgo/KAGRA S250818k: AstroSat CZTI non-detection and upper limits",
        "We have carried a search [1] for X-ray candidates in Astrosat CZTI data in a 100 sec "
        "window around the trigger time of the event S250818k (UTC 2025-08-18 01:20:06; LVK "
        "Collaboration, GCN Circ. 41437).\n\n"
        "CZTI is a coded aperture mask instrument that has considerable effective area for "
        "about 29% of the entire sky, but is also sensitive to brighter transients from the "
        "entire sky. At the time of the merger, Astrosat's nominal pointing is RA,DEC = "
        "00:46:53.8, 42:11:36.4 (11.7242,42.1934), which is ~88 deg away from the maximum "
        "probability location, which severely reduces the effective area of CZTI.\n\n"
        "We note that the source AT 2025ulz (Stein et al., GCN Circ. 41414) was occulted behind "
        "Earth for AstroSat at the time of the merger event.",
    ),
    41468: _rec(
        41468,
        "LIGO/Virgo/KAGRA S250818k",
        "LIGO/Virgo/KAGRA S250818k: GOTO counterpart search and upper limits",
        "We report on observations with the Gravitational-wave Optical Transient Observer "
        "(GOTO) in response to the LIGO/Virgo/KAGRA low-significance event S250818k (The "
        "LIGO-Virgo-KAGRA Collaboration, GCN 41437).\n\n"
        "As part of our strategy for LVK O4 follow-up, targeted observations of the event "
        "between 2025-08-18 01:22:29 UT (2.4 minutes post-trigger) and 2025-08-21 05:29:32 UT "
        "(76.2 hours post trigger) with GOTO-North.\n\n"
        "No significant counterpart sources that can be associated with S250818k have been "
        "identified. We do not detect emission of the candidate counterpart AT "
        "2025ulz/ZTF25abjmnps (Stein et al. GCN 41414; Hall et al. GCN 41433; Karambelkar et "
        "al. GCN 41436; O’Connor et al. GCN 41452) down to a 3-sigma limiting magnitude of L = "
        "20.3 AB at 2025-08-18 20:53:41 UTC (~19.6 hours post-trigger).\n\n"
        "Magnitudes were calibrated using ATLAS-REFCAT2 (Tonry et al. 2018) and not corrected "
        "for Galactic extinction.",
    ),
}


def test_a_gw_candidate_gets_no_source_at_a_satellites_pointing() -> None:
    """GCN 41443 created S250818k at AstroSat's pointing, 88 degrees from the sky map's
    peak; the candidate it mentions is a source under its own name."""
    actions = aggregate_event(
        [S250818K[41443], S250818K[41414]], RegexExtractor(), default_instrument_id=4, group_ids=[1]
    )
    assert actions.source is None
    assert any("gravitational-wave candidate" in c for c in actions.comments)
    assert [(c.id, round(c.ra, 4), round(c.dec, 4)) for c in actions.candidate_sources] == [
        ("AT2025ulz", 237.9757, 30.9023)
    ]
    assert _source_ids(_plan(actions)) == ["AT2025ulz"]


def test_a_gw_circulars_limit_goes_to_the_candidate_its_paragraph_names() -> None:
    """GCN 41468 gives its limit on AT 2025ulz; with no S250818k source to hold it, the
    paragraph naming the candidate decides."""
    actions = aggregate_event(
        [S250818K[41468], S250818K[41414]], RegexExtractor(), default_instrument_id=4, group_ids=[1]
    )
    assert actions.source is None
    limits = [p for p in actions.photometry if p.mag is None]
    assert [(p.obj_id, p.limiting_mag) for p in limits] == [("AT2025ulz", 20.3)]
    assert _photometry_ids(_plan(actions)) == {"AT2025ulz"}


def test_a_gw_circulars_table_goes_to_the_candidate_the_paragraph_before_names() -> None:
    """GCN 41837 names AT2025ulz in the paragraph ending "reported below:" and sets
    its r' detection out in a table of its own, which names no one."""
    record = _rec(
        41837,
        "LIGO/Virgo/KAGRA S250818k",
        "LIGO/Virgo/KAGRA S250818k: HCT optical follow-up",
        "We observed the optical transient AT2025ulz (Stein et. al, GCN #41414) in the "
        "localization region of a candidate binary neutron star merger S250818k (LVK, GCN "
        "#41437) using the 2.0m Himalayan Chandra Telescope (HCT) of the Indian Astronomical "
        "Observatory (IAO). We obtained single exposure in the SDSS r' filter starting at "
        "2025-09-11T16:04:33.16 UT (~24.61 days post trigger). Image subtraction was performed "
        "using a reference frame from CFHT/MegaCam, and the transient was detected in the "
        "resulting difference image. The derived photometry is reported below:\n\n"
        "| JD (mid)       | Filter | Exposure (s) | Mag (AB)     | Limiting Mag (AB) |\n"
        "| -------------- | ------ | ------------ | ------------ | ----------------- |\n"
        "| 2460930.169828 | r'     | 600          | 20.82 ± 0.11 | 21.9              |\n\n"
        "The magnitudes are calibrated against PanSTARRS DR1 (Chambers et al., 2016) and not "
        "corrected for Galactic extinction.",
    )
    actions = aggregate_event(
        [record, S250818K[41414]], RegexExtractor(), default_instrument_id=4, group_ids=[1]
    )
    rows = [
        (p.obj_id, p.mag) for p in actions.photometry if p.altdata["circex_circular_id"] == 41837
    ]
    assert rows == [("AT2025ulz", 20.82)]


S250206DM = {
    39198: _rec(
        39198,
        "LIGO/Virgo/KAGRA S250206dm",
        "LIGO/Virgo/KAGRA S250206dm: DDOTI Upper Limit for the Neutrino IceCube Candidate",
        "As part of the optical follow-up campaign for LIGO/Virgo/KAGRA S250206dm (LVKC, GCN "
        "39175), the DDOTI/OAN wide-field imager at the Observatorio Astronómico Nacional on "
        "Sierra San Pedro Mártir (http://ddoti.astroscu.unam.mx) observed the position RA, Dec "
        "= 149.16, -17.94, reported by the IceCube Collaboration as a track-like event "
        "spatially and temporally coincident with the gravitational-wave candidate S250206dm "
        "(IceCube Collaboration, GCN 39176).\n\n"
        "DDOTI covered the complete error region reported for this candidate beginning at "
        "2025-02-07 07:07 UTC (T+9.7 hours after the event). A total exposure of 18 minutes was "
        "obtained in the w filter, reaching a 10-sigma limiting magnitude of w = 19.4.",
    ),
    39214: _rec(
        39214,
        "EP250207a",
        "EP-WXT trigger 01709131361 / LIGO/Virgo/KAGRA S250206dm: FTW optical and NIR observations",
        "We observed the 90% localization of EP-WXT trigger 01709131361, which lies inside of "
        "the 70% localization of S250206dm (LIGO Scientific Collaboration, GCN 39184) with the "
        "Three Channel Imager (3KK) at the Fraunhofer-Telescope Wendelstein (FTW) in the r, i "
        "and J band simultaneously for 17 x 180 s under suboptimal sky conditions. The "
        "observations started at 2025-02-07T17:52:05 UT (2.0 h after the EP-WXT trigger and "
        "20.4 h after the NSBH/BNS merger).\n\n"
        "We performed difference imaging in the r band with templates from the DESI Legacy "
        "Surveys and do not identify any variable optical sources to a 3-sigma depth of r>20.9 "
        "AB mag calibrated to the PS1 catalog.\n\n"
        "UPDATE: We do see the flaring star mentioned by Levan et al. (GCN 39218) but initially "
        "rejected it.",
    ),
    39218: _rec(
        39218,
        "EP250207a",
        "EP trigger 01709131361 (possible EP250207a): NOT optical observations and flaring star",
        "We obtained observations of the field of the EP WXT transient (EP250207.660, trigger "
        "ID: 01709131361) with the Nordic Optical Telescope. Observations in the r-band began "
        "on 2025 Feb 7.8487 UT (4.5 hr after the EP trigger).\n\n"
        "Comparison to legacy survey observations does not reveal any plausible extragalactic "
        "counterparts to the source, consistent with earlier optical observations (Busman et "
        "al. GCN 39214), although we do note a bright galaxy at (RA=23:47:37.96, "
        "DEC=27:00:59.7) with a Legacy Survey photometric redshift of z = 0.07 +/- 0.01 (Zhou "
        "et al. 2021, MNRAS, 501, 3309) within the error box.\n\n"
        "We also note a bright flare from a high-proper motion M9 dwarf within the error box. "
        "The source is currently located at\n\nRA(J2000) = 23:47:37.44\nDEC(J2000) = "
        "27:02:06.9\n\nIt has brightened from an archival magnitude of r = 19.8+/-0.1 "
        "(Pan-STARRS) to r = 16.9+/-0.1.",
    ),
}


def _source_writes(poster: _Recorder) -> list[tuple[str, str, float, float]]:
    return [
        (
            req["method"],
            req["payload"].get("id") or req["path"].split("/")[2],
            req["payload"]["ra"],
            req["payload"]["dec"],
        )
        for plan in poster.plans
        for req in plan
        if "ra" in req["payload"]
    ]


@pytest.mark.parametrize("order", [(39198, 39214, 39218), (39214, 39218, 39198)])
def test_a_trigger_inside_a_gw_sky_map_is_not_the_gw_candidate(order: tuple[int, ...]) -> None:
    """In one session S250206dm was created at the IceCube track's position (GCN 39198),
    then EP250207a, named beside it in GCN 39214's subject, was written under it, moving it
    550257 arcsec onto a galaxy. The EP transient is the flaring M9 dwarf; the GW candidate
    has no source, and its circulars write nothing to the EP transient's."""
    poster = _Recorder()
    results = run(
        iter(S250206DM[cid] for cid in order),
        extractor=RegexExtractor(),
        poster=poster,
        fetch=_fetch_from(S250206DM),
        group_ids=[1],
        default_instrument_id=4,
    )
    by_id = {r.circular_id: r for r in results}
    assert by_id[39198].status == "nothing-postable"
    writes = _source_writes(poster)
    assert {sid for _, sid, _, _ in writes} == {"EP250207a"}
    assert {(round(ra, 4), round(dec, 4)) for _, _, ra, dec in writes} == {(356.906, 27.0353)}
    circulars = {
        req["payload"]["altdata"].get("circex_circular_id")
        for plan in poster.plans
        for req in plan
        if req["path"] == "/photometry"
    }
    assert 39198 not in circulars


# ---- GRB 250818B: rows keyed to the afterglow's survey name ------------------

GRB250818B = {
    41405: _rec(
        41405,
        "GRB 250818B",
        "GRB 250818B: SVOM detection of a short burst",
        "At 2025-08-18T03:29:09 UTC (T0), SVOM/ECLAIRs triggered and located the gamma-ray burst "
        "GRB 250818B (SVOM burst-id sb25081801).\n\n"
        "The localization of the best alert is R.A., Dec. 46.0666, -3.1784 degrees:\n"
        "R.A. (J2000) = 3h04m15.99s\nDec. (J2000) = -3d10m42.10s\n"
        " with a 90% confidence level (C.L.) radius of 7.44 arcmin (including systematic error "
        "of 2 arcmin added in quadrature).",
    ),
    41406: _rec(
        41406,
        "GRB 250818B",
        "GRB 250818B: GOTO optical counterpart candidate",
        "We report on observations with the Gravitational-wave Optical Transient Observer (GOTO; "
        "Steeghs et al. 2022, Dyer et al. 2024) in response to SVOM/ECLAIRs GRB 250818B "
        "(sb25081801, Wang et al. GCN 41405). Targeted observations were performed at 2025-08-18 "
        "from 04:01:34 UT to 05:09:40 UT (from +0.54 to 1.67 h post-trigger, respectively).\n\n"
        "We identify GOTO25fzq/AT 2025ukm as a new candidate optical counterpart within the "
        "SVOM/ECLAIRs 90% localisation region. The source shows a clear decay and is a strong "
        "candidate optical counterpart to GRB 250818B.\n\n"
        "Name       | RA(J2000)   | Dec(J2000)   |  T-T0 (h) |  Filter | Mag (AB) \n"
        "GOTO25fzq  | 03:04:13.52 | -03:07:30.82 |    0.54   |  L      | 18.71 ± 0.14\n"
        "                                        |    1.67   |  L      | 19.49 ± 0.18\n",
    ),
    41426: _rec(
        41426,
        "GRB 250818B",
        "GRB 250818B: NOT optical observations",
        "We observed the optical counterpart (Kumar et al., GCN 41406; Yao et al., GCN 41409; "
        "Zheng et al., GCN 41417; Fong et al., GCN 41419) of the short SVOM GRB 250818B (Wang et "
        "al., GCN 41405) using the Nordic Optical Telescope (NOT) equipped with the ALFOSC "
        "camera.\n\n"
        "The optical afterglow is clearly detected in our images. Its coordinates, calibrated "
        "against the Gaia catalog, are:\n\n"
        'RA(J2000) = 03:04:13.483\nDec(J2000) = -03:07:30.74\n\nwith an error of 0.1".\n\n'
        "At a mean epoch 2025 Aug 19.128 UT (23.60 hr after the trigger), we measure r = 21.15 "
        "+- 0.04 (AB), calibrated against nearby Pan-STARRS objects, and not corrected for "
        "Galactic extinction.",
    ),
}

GRB250818B_XRT = _rec(
    41407,
    "GRB 250818B",
    "GRB 250818B: Swift-XRT afterglow detection",
    "Swift-XRT has performed follow-up observations of GRB 250818B.\n\n"
    "An uncatalogued X-ray source is detected and is above the RASS 3-sigma upper limit at "
    "this position, and is therefore likely the GRB afterglow.  The position of this source "
    "is RA, Dec=46.0552, -3.1251 which is equivalent to:\n\n"
    "RA (J2000): 03h 04m 13.24s\nDec(J2000): -03d 07' 30.24\"\n\n"
    "with an uncertainty of 3.6 arcsec (radius, 90% confidence). The position is also "
    "consistent with the fading optical counterpart candidate GOTO25fzq/AT 2025ukm reported "
    "by GOTO (GCN Circ. 41406).",
)

# The seed: its subject and its first sentence name the afterglow GOTO25fzq,
# which GOTO's table places 4 arcsec from the X-ray position.
GRB250818B_SEED = _rec(
    41431,
    "GRB 250818B",
    "GRB 250818B: optical afterglow detection with Lesedi (GOTO25fzq)",
    "We observed the optical afterglow GOTO25fzq (Kumar et al. GCN 41406) associated with GRB "
    "250818B (Wang et al., GCN 41405), also reported by Bendtsen et al. (GCN 41426). The "
    "observations are conducted using the 1-m Lesedi telescope at the South African "
    "Astronomical Observatory (SAAO), Sutherland, South Africa, between 2025-08-19 00:51:24 UT "
    "and 2025-08-19 04:05:00 UT (between 21.37 and 24.60 hours post-trigger) in g’, r’, i’, and "
    "z’ bands.\n\n"
    "OT was clearly detected in the stacked g’- and r’-band images. Preliminary aperture "
    "photometry yields the following magnitudes in the g’ and r’ bands:\n\n"
    "DATE-OBS (Start_time)     T-T0 (hrs)      Filter       Exp (s)          Magnitude (AB)\n"
    "-------------------------------------------------------------------------------------\n"
    "2025-08-19 00:51:24 UT      21.37           g’         6x450s           21.39 ± 0.09\n"
    "2025-08-19 01:36:43 UT      22.13           r’         6x400s           21.58 ± 0.47\n",
)


def test_the_afterglows_rows_go_to_the_event_not_to_a_name_with_no_source() -> None:
    """GCN 41431's g' and r' points went to GOTO25fzq, a name with no source of
    its own; the circulars call it the burst's afterglow, so they are the burst's."""
    actions = aggregate_event(
        [GRB250818B_SEED, *GRB250818B.values()], RegexExtractor(), default_instrument_id=4
    )
    assert actions.source is not None and actions.source.id == "GRB250818B"
    assert actions.candidate_sources == ()
    mags = {(p.obj_id, p.altdata["circex_circular_id"], p.mag) for p in actions.photometry}
    assert {("GRB250818B", 41431, 21.39), ("GRB250818B", 41431, 21.58)} <= mags
    # GOTO's own discovery points go with them, its second epoch included.
    assert {("GRB250818B", 41406, 18.71), ("GRB250818B", 41406, 19.49)} <= mags
    assert "GOTO25fzq" in actions.source_aliases
    assert _photometry_ids(_plan(actions)) == {"GRB250818B"}


def test_an_afterglow_placed_off_the_x_ray_position_is_still_the_event() -> None:
    """GOTO's table places GOTO25fzq 4 arcsec from the XRT position (GCN 41407),
    too far for the same-position fold. Called the afterglow outright (GCN
    41431), it stayed a source of its own that took the burst's light curve;
    its position is the event's, and the better one."""
    actions = aggregate_event(
        [GRB250818B_SEED, GRB250818B[41405], GRB250818B[41406], GRB250818B_XRT],
        RegexExtractor(),
        default_instrument_id=4,
    )
    assert actions.candidate_sources == ()
    assert actions.source is not None and actions.source.id == "GRB250818B"
    assert (round(actions.source.ra, 5), round(actions.source.dec, 5)) == (46.05633, -3.12523)
    assert {p.obj_id for p in actions.photometry} == {"GRB250818B"}


def test_a_candidate_counterpart_alone_stays_a_candidate() -> None:
    """GOTO's own circular calls GOTO25fzq a candidate; seeded alone, nothing ties
    its points to the burst, and its table places it as a source of its own."""
    actions = aggregate_event(
        [GRB250818B[41406], GRB250818B[41405]], RegexExtractor(), default_instrument_id=4
    )
    assert actions.source is None
    assert [(c.id, round(c.ra, 5), round(c.dec, 5)) for c in actions.candidate_sources] == [
        ("GOTO25fzq", 46.05633, -3.12523)
    ]
    assert sorted((p.obj_id, p.mag) for p in actions.photometry) == [
        ("GOTO25fzq", 18.71),
        ("GOTO25fzq", 19.49),
    ]
    assert actions.event_counterparts == ()
    assert "GOTO25fzq" not in actions.source_aliases


# ---- GRB 260607A: a candidate placed only by its table -----------------------

GRB260607A = {
    44855: _rec(
        44855,
        "GRB 260607A",
        "GRB 260607A: Fermi GBM Final Real-time Localization",
        "At 12:49:18 UT on 7 Jun 2026, the Fermi Gamma-ray Burst Monitor (GBM) triggered and "
        "located GRB 260607A (trigger 802529363.702736 / 260607534).\n\n"
        "The on-ground calculated location, using the Fermi GBM trigger data, is RA = 304.2, "
        "Dec = 36.5 (J2000 degrees, equivalent to J2000 20h 16m, 36d 30'), with a statistical "
        "uncertainty of 7.3 degrees.",
    ),
    44864: _rec(
        44864,
        "GRB 260607A",
        "GRB 260607A: GOTO tentative optical counterpart candidate GOTO26fqf / AT2026ong",
        "Targeted observations from GOTO-N covering the localisation area began at 2026-06-07 "
        "23:38:04 UT, (+10.81h post trigger) and continued through to 2026-06-08 03:49:33 UT "
        "(+15.0h post trigger).\n\n"
        "We identify one candidate optical counterpart contained within the 90% probability "
        "contour:\n\n\n"
        "+--------------------------------------------------------------------------+\n\n"
        "|  Internal name |  IAU name  | RA (J2000) |  dec (J2000) |       AB mag      |\n\n"
        "+--------------------------------------------------------------------------+\n\n\n"
        "|    GOTO26fqf   |  AT2026ong | 314.468601 |  34.277287  | 19.54 ± 0.10 |\n\n\n"
        "+--------------------------------------------------------------------------+\n\n\n"
        "GOTO26fqf / AT2026ong was detected in 3 epochs with magnitudes of L = 19.54 ± 0.10 "
        "(t0 + 12.1h), L = 19.83 ± 0.14 (t0 + 13.4h) and L = 19.84 ± 0.14 (t0 + 14.7h).",
    ),
}


def test_a_candidate_placed_only_by_its_table_gets_its_own_source() -> None:
    """GCN 44864's table names no band, so AT2026ong's light curve is read from
    the prose and its position only from the table, which nothing carried. Its
    points and its host redshift (GCN 44876) waited on a source that never came."""
    actions = aggregate_event(
        [GRB260607A[44864], GRB260607A[44855]], _StatedError(), default_instrument_id=4
    )
    assert actions.source is None
    assert [(c.id, c.ra, c.dec) for c in actions.candidate_sources] == [
        ("AT2026ong", 314.468601, 34.277287)
    ]
    assert _photometry_ids(_plan(actions)) == {"AT2026ong"}


# ---- GRB 260310A: a counterpart's rows after a restart ------------------------

GRB260310A = {
    43951: _rec(
        43951,
        "GRB 260310A",
        "GRB 260310A: Fermi GBM Final Real-time Localization",
        "At 04:57:10 UT on 10 Mar 2026, the Fermi Gamma-ray Burst Monitor (GBM) triggered and "
        "located GRB 260310A (trigger 794811435.80987 / 260310206).\n\n"
        "The on-ground calculated location, using the Fermi GBM trigger data, is RA = 213.6, "
        "Dec = 78.7 (J2000 degrees, equivalent to J2000 14h 14m, 78d 42'), with a statistical "
        "uncertainty of 4.3 degrees.",
    ),
    43979: _rec(
        43979,
        "GRB 260310A",
        "GRB 260310A / AT2026fgk: CAHA 1.23m telescope optical observations",
        "We observed the optical counterpart candidate (Konno et al., GCN 43974; Lipunov et al. "
        "GCN 43978, discovered by GOTO; O'Neill et al. 2026, TNS Discovery Report 294132) of GRB "
        "260310A (Fermi GBM Team, GCN 43951; Salunke et al. 2026, GCN 43958) using the CAHA "
        "1.23m telescope equipped with the DLR-MkIII CCD camera. A series of 3 x 150s exposures "
        "were taken in the BVR bands starting at 2026-03-12T22:57:09 (~2.75 days after the Fermi "
        "trigger).\n\n"
        "The candidate is well detected in the individual images with a preliminary AB magnitude "
        "of R = 18.2 +/- 0.1.",
    ),
}

GRB260310A_SEED = _rec(
    44000,
    "GRB 260310A",
    "GRB 260310A / AT2026fgk: further CAHA 1.23m telescope optical observations suggest shallow "
    "decay",
    "We observed the position of AT2026fgk, the likely counterpart to GRB 260310A (Fermi GBM "
    "team, GCN 43951; Martin-Carrillo et al., GCN 43979; discovered by GOTO; O'Neill et al. "
    "2026, TNS Discovery Report 294132) using the CAHA 1.23m telescope equipped with the "
    "DLR-MkIII CCD camera. A series of 3 x 150s exposures were taken in the BVRI bands starting "
    "at 2026-03-13T23:59:00 (~3.793 days after the Fermi trigger).\n\n"
    "The candidate is still well detected in the individual images with a preliminary AB "
    "magnitude of R = 18.3 +/- 0.1.",
)


def _grb260310a_post(exists: set[str]) -> tuple[Any, _Recorder]:
    poster = _Recorder()
    records = {GRB260310A_SEED["circularId"]: GRB260310A_SEED, **GRB260310A}
    result = process_circular(
        GRB260310A_SEED,
        extractor=_StatedError(),
        poster=poster,
        fetch=records.get,
        group_ids=[1],
        default_instrument_id=4,
        exists=exists.__contains__,
    )
    return result, poster


def test_after_a_restart_the_counterparts_rows_reach_the_events_source() -> None:
    """GCN 44000 gathers no position for GRB 260310A or AT2026fgk. GRB260310A was
    placed by an earlier circular, but with the run's memory of the earlier fold
    gone, AT2026fgk's points went nowhere."""
    result, poster = _grb260310a_post({"GRB260310A"})
    assert result.status == "posted" and result.obj_id == "GRB260310A"
    plan = [(r["method"], r["path"], r["payload"]) for r in poster.plans[0]]
    assert _source_ids(plan) == []
    points = {(p["obj_id"], p["mag"]) for m, path, p in plan if path == "/photometry"}
    assert {("GRB260310A", 18.3), ("GRB260310A", 18.2)} <= points
    assert _photometry_ids(plan) == {"GRB260310A"}


def test_a_counterpart_with_a_source_of_its_own_keeps_it() -> None:
    _, poster = _grb260310a_post({"GRB260310A", "AT2026fgk"})
    plan = [(r["method"], r["path"], r["payload"]) for r in poster.plans[0]]
    assert _photometry_ids(plan) == {"AT2026fgk"}


def test_with_no_event_source_anywhere_the_counterparts_rows_wait() -> None:
    result, poster = _grb260310a_post(set())
    assert result.status == "nothing-postable"
    assert poster.plans == []


def _stored_at(**placed: tuple[float, float, float]) -> Any:
    """SkyPortal's record of each source, as GET /sources/{id} returns it."""
    records = {
        obj_id: {"ra": ra, "dec": dec, "ra_err": err, "dec_err": err}
        for obj_id, (ra, dec, err) in placed.items()
    }
    return records.get


GRB260310A_VLA = _rec(
    44045,
    "GRB 260310A",
    "GRB 260310A / AT 2026fgk: radio detection with the VLA",
    "At 10:22:44 UT on 2026 March 14 (T_mid = 4.26 days\npost-burst) the Karl G. Jansky VLA "
    "observed the field of\nGRB 260310A / AT 2026fgk (Fermi GBM team, GCN 43951,\n43975) in "
    "three\nbands, with central frequencies of 6, 10 and 15 GHz.\n\n"
    "From a preliminary analysis, an unresolved radio source\n(Rhodes et al., GCN 44005) is "
    "clearly detected at all\nfrequencies at a position:\n\n"
    "RA: 14:37:16.1424 +- 0.001\nDec: +71:50:30.328 +- 0.01\n\n"
    "consistent with the X-ray and\noptical (Martin-Carrillo et al.,\nGCN 43979) position of "
    "the transient.",
)


def _grb260310a_vla_post(stored: Any) -> list[tuple[str, str, dict[str, Any]]]:
    poster = _Recorder()
    records = {44045: GRB260310A_VLA, **GRB260310A}
    process_circular(
        GRB260310A_VLA,
        extractor=_StatedError(),
        poster=poster,
        fetch=records.get,
        group_ids=[1],
        default_instrument_id=4,
        stored=stored,
    )
    return [(r["method"], r["path"], r["payload"]) for p in poster.plans for r in p]


def test_after_a_restart_a_counterpart_on_the_events_source_is_not_created_beside_it() -> None:
    """K12: GCN 44045's gather places AT2026fgk but only the GBM box for the burst.
    After a restart, with no memory of the earlier fold, AT2026fgk became a second
    source 1.65 arcsec from GRB260310A; SkyPortal's record of GRB260310A shows it
    is the same transient."""
    assert _source_ids(_grb260310a_vla_post(_stored_at())) == ["AT2026fgk"]
    plan = _grb260310a_vla_post(_stored_at(GRB260310A=(219.3158, 71.8417, 10 / 3600)))
    assert _source_ids(plan) == []
    assert _photometry_ids(plan) == {"GRB260310A"}


def test_a_counterpart_skyportal_holds_a_source_for_is_still_written_to_it() -> None:
    held = (219.3158, 71.8417, 10 / 3600)
    plan = _grb260310a_vla_post(_stored_at(GRB260310A=held, AT2026fgk=held))
    assert _source_ids(plan) == ["AT2026fgk"]
    assert _photometry_ids(plan) == {"AT2026fgk"}


# ---- one transient, two sources ---------------------------------------------

GRB251022A = {
    42386: _rec(
        42386,
        "GRB 251022A",
        "GRB 251022A: GOTO optical counterpart detection",
        "We report on observations with the Gravitational-wave Optical Transient Observer (GOTO) "
        "in response to GRB 251022A (Fermi GBM team, GCN 42380; Di Lalla et al. GCN 42384). "
        "Targeted observations were performed beginning at 2025-10-23 00:58:21 UT, (+2.4h post "
        "trigger).\n\n"
        "We detect a new optical source, GOTO25iym, with coordinates:\n"
        "RA,DEC (J2000) = 65.497023, -18.9195 | 04:21:59.29, -18:55:10.19\n\n"
        "The source was initially detected with AB magnitude L = 18.21 ± 0.03 mag (+2.4h), "
        "before fading to L = 18.82 ± 0.06 mag (+4.67h).\n\n"
        "Despite the mild inconsistency with the Fermi/LAT position, the power-law decay seen "
        "across three epochs strongly suggest that GOTO25iym is the afterglow of GRB 251022A.",
    ),
    42417: _rec(
        42417,
        "GRB 251022A",
        "GRB 251022A: Swift-XRT detection of GOTO25iym",
        "Swift-XRT has performed follow-up observations of the\nFermi/LAT-detected burst GRB "
        "251022A in a series of observations tiled\non the sky.\n\n"
        "Source 4 is 2.6 arcsec from the reported optical transient GOTO25iym\n(O'Neill et al., "
        "GCN Circ. 42386) and thus is likely the counterpart to\nthat transient and the GRB "
        "afterglow, though we cannot at present\nconfirm fading in X-rays. The details of this "
        "source are:\n\n"
        "Source 4:\n  RA (J2000.0):  65.4968  =  04h 21m 59.23s\n"
        "  Dec (J2000.0): -18.9188  =  -18d 55' 07.8\"\n"
        "  Error: 4.8 arcsec (radius, 90% conf.)\n"
        "  Count-rate: 0.0110 [+0.0026, -0.0025] ct s^-1\n"
        "  Flux: (2.96 [+0.71, -0.67])e-13 erg cm^-2 s^-1 (observed, 0.3-10 keV)",
    ),
}


def test_an_xrt_source_near_the_afterglow_is_not_a_second_source() -> None:
    """GCN 42417 gave GOTO25iym the coordinates of XRT Source 4 (4.8 arcsec), 2.6
    arcsec from where GCN 42386 had placed GRB 251022A on GOTO25iym itself: one
    transient, two sources."""
    actions = aggregate_event(
        [GRB251022A[42417], GRB251022A[42386]], RegexExtractor(), default_instrument_id=4
    )
    assert actions.source is not None and actions.source.id == "GRB251022A"
    assert (actions.source.ra, actions.source.dec) == (65.497023, -18.9195)
    assert actions.candidate_sources == ()
    assert "GOTO25iym" in actions.source_aliases


def test_an_x_ray_source_block_is_the_bursts_position_not_the_candidates() -> None:
    actions = aggregate_event([GRB251022A[42417]], RegexExtractor(), default_instrument_id=4)
    assert actions.source is not None and actions.source.id == "GRB251022A"
    assert (actions.source.ra, actions.source.dec) == (65.4968, -18.9188)
    assert actions.candidate_sources == ()


EP251023A = {
    42387: _rec(
        42387,
        None,
        "EP/WXT 01709247295: GOTO optical afterglow candidate.",
        "We report on optical observations with the Gravitational-wave Optical Transient "
        "Observer (GOTO) in response to Einstein Probe alert 01709247295.\n"
        "Serendipitous imaging covered the position at 2025-10-23 05:25:22 (+2.9h post "
        "trigger).\n\n"
        "A new optical source, GOTO25ixt, is identified within the WXT 90% localisation region "
        "with coordinates:\n\n"
        "RA,DEC (J2000) =127.134217, 20.86431 | 08:28:32.21, +20:51:51.51\n\n"
        "The source was initially detected with magnitude L = 18.57 ± 0.06 AB mag (+2.9h).",
    ),
    42388: _rec(
        42388,
        "EP251023a",
        "EP251023a: Einstein Probe detection of an X-ray transient",
        "We report on the detection of an X-ray transient by the Wide-field X-ray Telescope "
        "(WXT) on board the Einstein Probe (EP) mission, designated EP251023a. The transient "
        "triggered EP-WXT (ID: 01709247295) at 2025-10-23T02:31:09 (UTC).\n\n"
        "We performed a Target-of-Opportunity observation with the Follow-up X-ray Telescope on "
        "board EP. An uncatalogued X-ray source was detected within the WXT error circle at R.A. "
        "= 127.1368 deg, Dec. = 20.8634 deg (J2000), with a positional uncertainty of 20 arcsec "
        "in radius (90% confidence level, including both statistical and systematic "
        "uncertainties). The source is spatially consistent with the counterpart reported in "
        "optical bands (Wortley et al. GCN 42387).",
    ),
    42398: _rec(
        42398,
        "EP251023a",
        "EP251023a: Keck/LRIS spectroscopic redshift z=2.232",
        "We observed the optical afterglow (Wortley et al., GCN 42387) of the X-ray transient "
        "EP251023a (Wu et al., GCN 42388) using the Low-Resolution Imaging Spectrometer on the "
        "Keck-I telescope at a mean time of 13:26UT on 2025 October 23.\n\n"
        "The highest redshift absorber has many absorption lines present at a common redshift "
        "of z=2.232+/-0.001.",
    ),
}


def test_the_afterglow_a_circular_cites_places_the_event() -> None:
    """GCN 42398's 'optical afterglow (Wortley et al., GCN 42387)' is GOTO25ixt, 9.3
    arcsec from the 20-arcsec EP-FXT position; GCN 42387 names no trigger and was left
    out, so EP251023a took the X-ray position beside its own afterglow."""
    actions = aggregate_event(
        [EP251023A[42398], EP251023A[42387], EP251023A[42388]],
        RegexExtractor(),
        default_instrument_id=4,
    )
    assert not any("left out" in c for c in actions.comments)
    assert actions.source is not None and actions.source.id == "EP251023a"
    assert (actions.source.ra, actions.source.dec) == (127.134217, 20.86431)
    assert actions.candidate_sources == ()
    assert "GOTO25ixt" in actions.source_aliases
    assert actions.redshift is not None and actions.redshift[0] == 2.232


def test_the_cited_afterglow_and_its_event_stay_one_source_in_the_stream() -> None:
    """GCN 42387 posts GOTO25ixt before anything names EP251023a; the event then
    goes on under the id its transient was first posted as."""
    poster = _Recorder()
    run(
        iter([EP251023A[42387], EP251023A[42398]]),
        extractor=RegexExtractor(),
        poster=poster,
        fetch=EP251023A.get,
        group_ids=[1],
        default_instrument_id=4,
    )
    plan = [(r["method"], r["path"], r["payload"]) for p in poster.plans for r in p]
    assert set(_source_ids(plan)) == {"GOTO25ixt"}
    assert ("PATCH", "/sources/GOTO25ixt") in {(m, path) for m, path, _ in plan}


EP260518A = _rec(
    44690,
    "EP260518a",
    "EP260518a: Einstein Probe detection of an sub-threshold X-ray transient with counterpart "
    "AT 2026ndp",
    "We report the detection of a sub-threshold X-ray transient, EP260518a, associated with "
    "the optical transient AT 2026ndp.\n\n"
    "EP260518a was detected by the Wide-field X-ray Telescope (WXT) aboard the Einstein Probe "
    "(EP) mission at R.A. = 299.034 deg, Dec. = -48.618 deg (J2000), with an uncertainty "
    "radius of 3 arcmin, at 2026-05-18 13:44:21 UTC.\n"
    "A candidate optical counterpart, AT 2026ndp, was identified through real-time "
    "cross-matching. The transient was discovered by ATLAS at 2026-05-19 07:44:02.400 UTC, "
    "approximately 17 hours after the WXT detection, with a c-band magnitude of 18.73 +/- "
    "0.10.\n\n"
    "Follow-up observations were performed with the Follow-up X-ray Telescope (FXT) aboard "
    "EP, starting at 2026-05-21 08:23:08 UTC. An uncatalogued X-ray source was detected "
    "within the WXT error region at R.A. = 299.0407 deg, Dec. = -48.6362 deg (J2000), with "
    "an uncertainty of 10 arcsec. The FXT position is offset by 4.7 arcsec from the optical "
    "counterpart.",
)


def test_the_x_ray_transients_fxt_position_is_its_own_not_its_counterparts() -> None:
    """GCN 44690 gave its EP-FXT position to AT 2026ndp, whose circular it was about
    by its subject, and EP260518a got no source."""
    actions = aggregate_event([EP260518A], RegexExtractor(), default_instrument_id=4)
    assert actions.source is not None and actions.source.id == "EP260518a"
    assert (actions.source.ra, actions.source.dec) == (299.0407, -48.6362)
    assert actions.source.position_error == pytest.approx(10 / 3600)
    assert actions.candidate_sources == ()
    assert {p.obj_id for p in actions.photometry} == {"EP260518a"}
    assert "AT2026ndp" in actions.source_aliases


def test_an_x_ray_source_in_a_neutrinos_field_is_not_the_neutrino() -> None:
    """GCN 44042's EP-FXT source sits on the quasar AT2026fpm: neither the
    neutrino's position nor the optical candidate's own."""
    record = _rec(
        44042,
        "IceCube-260315A",
        "IceCube-260315A/AT2026fpm: EP-FXT follow-up observation",
        "The Follow-up X-ray Telescope (FXT) on board the Einstein Probe (EP) performed a "
        "follow-up observation of AT2026fpm (Segura et al., GCN 44023) at UTC "
        "2026-03-16T23:31:53 (T0+45.21h) (The IceCube Collaboration, GCN 44017). An X-ray "
        "source was detected at R.A. = 176.1586 deg, DEC = -2.6035 deg (J2000) with an "
        "uncertainty of 10 arcsec in radius (90% C.L. statistical and systematic) and the flux "
        "of 1.1×10^(-13) erg/s/cm^2 in 0.5-10 keV band. The X-ray position is consistent with "
        "the optical transient AT2026fpm, which is spatially consistent with a QSO at z=1.389.",
    )
    actions = aggregate_event([record], RegexExtractor(), default_instrument_id=4)
    assert actions.source is None
    assert actions.candidate_sources == ()


S251112CM = {
    42677: _rec(
        42677,
        "LIGO/Virgo/KAGRA S251112cm",
        "LIGO/Virgo/KAGRA S251112cm: Candidates from the Zwicky Transient Facility",
        "We observed the localization region of the LVK sub-solar mass candidate S251112cm (GCN "
        "42650) with the Palomar 48-inch telescope, equipped with the 47 square degree ZTF "
        "camera (Bellm et al. 2019, Graham et al. 2019). We started observations in the g- and "
        "r-band beginning at 2025-11-12 09:21 UTC, approximately 18 hours after merger.\n\n"
        "We list the 8 candidates found in the table below: \n\n"
        "| ZTF Name      | RA (deg)   | DEC (deg) | MJD      | Filt | Mag   | MagErr | Redshift"
        "                | Note                                     |\n"
        "| ------------- | ---------- | --------- | -------- | ---- | ----- | ------ | ---------"
        "------------------------------ | ---------------------------------------- |\n"
        "| ZTF25aceekwp  | 181.804049 | 55.653636 | 60992.44 | g    | 21.23 | 0.20   | photo-z>"
        "0.24 (LS)                       | FAR |\n"
        "| ZTF25aceelgz  | 190.811137 | 57.328886 | 60992.47 | g    | 21.15 | 0.13   | spec-z=0"
        ".476 (SDSS)                     | AGN-like; w1-w2=0.97 |\n",
    ),
    42722: _rec(
        42722,
        "LIGO/Virgo/KAGRA S251112cm",
        "LIGO/Virgo/KAGRA S251112cm: WFST follow-up observations and preliminary results",
        "We also checked the aforementioned candidates reported through TNS and GCN Circulars "
        "(GCN 42658, GCN 42666, GCN 42677, GCN 42691, GCN 42707). Ten public sources were "
        "detected in our difference images. Difference photometric results are listed as "
        "follows:\n"
        "| AT Name    | MJD       | RA       | Dec      | Filter | Mag        |\n"
        "|------------|-----------|----------|----------|--------|------------|\n"
        "| AT2025adjd | 60992.96  | 190.8110 | 56.8036  | r      | 21.31 ± 0.04 |\n"
        "| AT2025adhu | 60992.83  | 181.8041 | 55.6536  | g      | 21.4 ± 0.1  |\n",
    ),
}


def _s251112cm_sources(**kwargs: Any) -> tuple[list[str], set[tuple[str, float]]]:
    """The sources a stream of S251112cm's circulars creates, and the points it posts."""
    poster = _Recorder()
    run(
        iter([S251112CM[cid] for cid in kwargs.pop("ids", (42677, 42722))]),
        extractor=RegexExtractor(),
        poster=poster,
        fetch=S251112CM.get,
        group_ids=[1],
        default_instrument_id=4,
        **kwargs,
    )
    plan = [(r["method"], r["path"], r["payload"]) for p in poster.plans for r in p]
    points = {(p["obj_id"], p["mag"]) for m, path, p in plan if path == "/photometry"}
    created = [p["id"] for m, path, p in plan if (m, path) == ("POST", "/sources") and "ra" in p]
    return created, points


def test_a_candidate_two_tables_list_under_two_names_is_one_source() -> None:
    """GCN 42677 lists ZTF25aceekwp; GCN 42722, citing it, lists the same transient
    as AT 2025adhu 0.17 arcsec away, and a second source was made for it."""
    sources, points = _s251112cm_sources()
    assert sources == ["ZTF25aceekwp", "ZTF25aceelgz", "AT2025adjd"]
    assert ("ZTF25aceekwp", 21.4) in points


def test_after_a_restart_the_tns_name_is_written_to_the_survey_names_source() -> None:
    stored = _stored_at(
        ZTF25aceekwp=(181.804049, 55.653636, 1 / 3600),
        ZTF25aceelgz=(190.811137, 57.328886, 1 / 3600),
    )
    sources, points = _s251112cm_sources(ids=(42722,), stored=stored)
    assert "AT2025adhu" not in sources
    assert ("ZTF25aceekwp", 21.4) in points


# ---- a binding that reads SkyPortal once, up front --------------------------

GRB250716A = {
    41103: _rec(
        41103,
        "GRB 250716A",
        "GRB 250716A: GOTO tentative optical counterpart candidate",
        "We report on optical observations with the Gravitational-wave Optical Transient "
        "Observer (GOTO; Steeghs et al. 2022, Dyer et al. 2024) in response to GRB 250716A "
        "(Fermi GBM Team, GCNs 41099, 41102).\n\n"
        "Targeted observations were performed beginning at 2025-07-16 17:07:29 UT, (+15.64h "
        "post trigger) and continued through to 2025-07-16 19:03:17 UT (+17.57h post "
        "trigger).\n\n"
        "A new optical source GOTO25eyp (AT 2025rhc) is identified within the GBM 90% "
        "localisation region, lying on the 16% probability contour. The source was initially "
        "detected with magnitude L = 18.20 ± 0.04 AB mag at +16.33h post trigger, before fading "
        "to L = 18.26 ± 0.04 AB mag at +17.46h post trigger.\n\n"
        "Due to the absence of pre-trigger detections, possible power-law decay, and the "
        "presence of a candidate host galaxy, we propose GOTO25eyp / AT 2025rhc as a candidate "
        "optical counterpart for GRB 250716A.",
    ),
}


def _writes(plan: list[tuple[str, str, dict[str, Any]]]) -> tuple[Any, ...]:
    """The sources a plan creates, its points by source, and its redshifts."""
    return (
        sorted(p["id"] for m, path, p in plan if (m, path) == ("POST", "/sources") and "ra" in p),
        sorted((p["obj_id"], p.get("mag")) for m, path, p in plan if path == "/photometry"),
        sorted((path, p["redshift"]) for m, path, p in plan if "redshift" in p),
    )


def _read_once(
    seed: int, records: dict[int, dict[str, Any]], stored: Any, extractor: Any
) -> tuple[set[str], list[tuple[str, str, dict[str, Any]]]]:
    """What the SkyPortal plugin writes: it cannot ask SkyPortal while circex
    aggregates and routes, so it aggregates once, reads lookup_ids in one query,
    then aggregates again with what it read and routes on that alone."""
    gathered = gather_by_xref(seed, records.get, max_hops=1)
    first = aggregate_event(gathered, extractor, default_instrument_id=4, group_ids=[1])
    ids = lookup_ids(first)
    read = {obj_id: record for obj_id in ids if (record := stored(obj_id)) is not None}
    actions = aggregate_event(
        gathered,
        extractor,
        default_instrument_id=4,
        group_ids=[1],
        held=held_lookup(stored=read.get),
    )
    return ids, _plan(route_actions(actions, seed, stored=read.get))


def _consumed(
    seed: int, records: dict[int, dict[str, Any]], stored: Any, extractor: Any
) -> list[tuple[str, str, dict[str, Any]]]:
    poster = _Recorder()
    process_circular(
        records[seed],
        extractor=extractor,
        poster=poster,
        fetch=records.get,
        group_ids=[1],
        default_instrument_id=4,
        stored=stored,
    )
    return [(r["method"], r["path"], r["payload"]) for p in poster.plans for r in p]


@pytest.mark.parametrize(
    ("seed", "records", "stored", "looked_up", "expected"),
    [
        # GCN 42722's AT 2025adhu is GCN 42677's ZTF25aceekwp, held: reading only
        # the AT name, the plugin created it a second time.
        (
            42722,
            S251112CM,
            _stored_at(ZTF25aceekwp=(181.804049, 55.653636, 1 / 3600)),
            "ZTF25aceekwp",
            ("ZTF25aceekwp", 21.4),
        ),
        # GCN 41103 names AT 2025rhc alone, held but placed by no gathered
        # circular; GRB 250716A has no source. Its rows were dropped.
        (
            41103,
            GRB250716A,
            _stored_at(AT2025rhc=(0.0, 0.0, 1 / 3600)),
            "AT2025rhc",
            ("AT2025rhc", 18.2),
        ),
        # GCN 44026's g/r/z go to AT2026fpm, created in the same gather, with
        # nothing held: the plugin skipped routing when it read nothing.
        (44026, ICECUBE260315A, _stored_at(), "AT2026fpm", ("AT2026fpm", 19.69)),
        # GCN 44045 places AT2026fgk on the source GRB260310A has: aggregated
        # without what SkyPortal holds, AT2026fgk became a second source there.
        (
            44045,
            {44045: GRB260310A_VLA, **GRB260310A},
            _stored_at(GRB260310A=(219.3158, 71.8417, 10 / 3600)),
            "GRB260310A",
            ("GRB260310A", 18.2),
        ),
    ],
)
def test_a_binding_reading_skyportal_once_writes_what_the_consumer_writes(
    seed: int,
    records: dict[int, dict[str, Any]],
    stored: Any,
    looked_up: str,
    expected: tuple[str, float],
) -> None:
    ids, plan = _read_once(seed, records, stored, _StatedError())
    assert looked_up in ids
    assert _writes(plan) == _writes(_consumed(seed, records, stored, _StatedError()))
    assert expected in _writes(plan)[1]


GRB260310A_REDSHIFTS = {
    43975: _rec(
        43975,
        "GRB 260310A",
        "GRB 260310A: Fermi GBM Observation",
        "At 04:57:10 UT on 10 Mar 2026, the Fermi Gamma-ray Burst Monitor (GBM) triggered and "
        "located GRB 260310A.\n\n"
        "This GRB is reported to have a potential optical counterpart, AT2026fgk, which was "
        "discovered by GOTO (O'Neill et al. 2026, TNS Discovery Report 294132) and LAST (Konno "
        "et al. 2026, GCN 43974). AT2026fgk has a photometric redshift measurement of z = 0.11 "
        "(Hinds et al. 2026, AstroNote 2026-65). The angle from the Fermi LAT boresight is 124 "
        "degrees.",
    ),
    43984: _rec(
        43984,
        "GRB 260310A",
        "GRB 260310A / AT2026fgk: OSIRIS+/GTC spectroscopy confirms redshift z = 0.153",
        "These features include [O II], [O III], H-beta, H-alpha, [N II] and [SII] at a "
        "redshift of z = 0.153, confirming, and consolidating, the measurement by Hinds et al. "
        "(GCN 43977).",
    ),
}


def test_a_redshift_whose_sentence_names_the_candidate_is_the_candidates() -> None:
    """GCN 43975, about GRB 260310A, gives AT2026fgk's photometric redshift; it went to
    the burst and outranked nothing there, so GTC's 0.153, filed under AT2026fgk, never
    reached it."""
    alone = aggregate_event([GRB260310A_REDSHIFTS[43975]], RegexExtractor())
    assert alone.redshift is None
    assert alone.candidate_redshifts == (("AT2026fgk", 0.11, None),)
    both = aggregate_event(list(GRB260310A_REDSHIFTS.values()), RegexExtractor())
    assert both.redshift is None
    assert both.candidate_redshifts == (("AT2026fgk", 0.153, None),)
    assert both.event_counterparts == ("AT2026fgk",)


def test_the_counterparts_best_redshift_reaches_the_events_source() -> None:
    """GCN 44124 gathers both; GRB260310A, placed before, got the photometric 0.11."""
    seed = _rec(
        44124,
        "GRB 260310A",
        "GRB 260310A: OSIRIS+/GTC spectroscopic detection of the associated BL-Ic, SN 2026fgk",
        "We observed the optical counterpart (AT2026fgk, a.k.a. GOTO26buh, O’Neill et al. "
        "2026, TNS Discovery Report 294132; Hinds et al., AstroNote 2026-65) of GRB 260310A "
        "(Hamburg & Meegan, GCN 43975; Salunke et al., GCN 43958) using the Gran Telescopio "
        "Canarias (GTC) equipped with the OSIRIS+ instrument.\n\n"
        "The spectrum has evolved from the power-law continuum reported in de Ugarte Postigo et "
        "al. (GCN 43984) and now shows undulations expected in a SN spectrum.",
    )
    poster = _Recorder()
    process_circular(
        seed,
        extractor=RegexExtractor(),
        poster=poster,
        fetch={44124: seed, **GRB260310A_REDSHIFTS}.get,
        group_ids=[1],
        exists={"GRB260310A"}.__contains__,
    )
    patches = [
        (r["path"], r["payload"]["redshift"])
        for plan in poster.plans
        for r in plan
        if "redshift" in r["payload"]
    ]
    assert patches == [("/sources/GRB260310A", 0.153)]


# ---- EP250827b: an X-ray flare's only fine position is its candidate's --------

EP250827B = {
    41635: _rec(
        41635,
        "EP250827b",
        "EP250827b: Contemporaneous detection of EP X-ray flare EP250827b and ZTF transient "
        "ZTF25abmpngy/AT2025wkm",
        "We report the contemporaneous detection of the X-ray flare EP250827b associated with "
        "the optical transient ZTF25abmpngy/AT 2025wkm (RA = 02:26:20.64, Dec = +37:29:59.90)."
        "\n\n"
        "EP250827b was first detected by the Wide-field X-ray Telescope (WXT) on board the "
        "Einstein Probe (EP) mission at RA.= 36.581, DEC.= 37.499, with an uncertainty of 2.4 "
        "arcmin in radius (90% C.L. statistical and systematic).",
    ),
    41655: _rec(
        41655,
        "EP250827b",
        "EP250827b: Liverpool Telescope observations",
        "We observed the position of EP250827b/AT 2025wkm (Schroeder et al., GCN 41635) with "
        "the 2m Liverpool Telescope using the IO:O instrument. We obtained a series of exposures "
        "in the SDSS u’g’r’i’z’ filters starting at 2025-09-02 02:47:47 UT, approximately "
        "139.5 hours after the X-ray detection.\n\n"
        "We performed image subtraction on the stacked  g’r’i’z’ images using reference images "
        "from Pan-STARRS. We clearly detect a source consistent with AT 2025wkm in all our "
        "subtractions and measure r’ = 19.97 +/- 0.04.",
    ),
}


def _ep250827b_post(exists: set[str]) -> tuple[Any, _Recorder]:
    poster = _Recorder()
    result = process_circular(
        EP250827B[41655],
        extractor=RegexExtractor(),
        poster=poster,
        fetch=EP250827B.get,
        group_ids=[1],
        default_instrument_id=4,
        exists=exists.__contains__,
    )
    return result, poster


def test_an_event_circulars_rows_go_to_the_one_candidate_when_only_it_has_a_source() -> None:
    """GCN 41655 detects "a source consistent with AT 2025wkm"; its r' went to
    EP250827b, which has only a 2.4-arcmin WXT region, and was never posted."""
    actions = aggregate_event(
        [EP250827B[41655], EP250827B[41635]], RegexExtractor(), default_instrument_id=4
    )
    assert actions.source is None
    assert [c.id for c in actions.candidate_sources] == ["AT2025wkm"]
    assert actions.sole_candidates == ((41655, "AT2025wkm"),)
    result, poster = _ep250827b_post(set())
    assert result.status == "posted" and result.obj_id == "AT2025wkm"
    plan = [(r["method"], r["path"], r["payload"]) for r in poster.plans[0]]
    points = [(p["obj_id"], p["mag"]) for m, path, p in plan if path == "/photometry"]
    assert points == [("AT2025wkm", 19.97)]


def test_an_event_skyportal_holds_keeps_its_circulars_rows() -> None:
    _, poster = _ep250827b_post({"EP250827b"})
    plan = [(r["method"], r["path"], r["payload"]) for r in poster.plans[0]]
    assert _photometry_ids(plan) == {"EP250827b"}


DDOTI_40211 = _rec(
    40211,
    "IceCube-250421A",
    "IceCube-250421A: DDOTI Detection of the LAST Candidate",
    "We observe the field of the IceCube-250421A (bronze) event with the DDOTI/OAN "
    "wide-field imager on the night of 2025-04-22 UTC. DDOTI observed from 04:50 UTC to "
    "11:47 UTC (from T+ 11.74 h to T+ 18.69 h after the trigger).\n\n"
    "Comparing our observations to the USNO-B1 and PanSTARRS PS1 DR2 catalogues, we detect "
    "the candidate reported by SN 2025cbj at w=18.53+/0.04, consistent with the "
    "observations from the Large Array Survey Telescope (Garrappa et al., GCN Circ. "
    "40208). \n\n"
    "No other uncatalogued sources within the observed field to an average 10-sigma "
    "limiting AB magnitude of:\n\n w > 20.7\n\n"
    "This value is not corrected for the Galactic extinction.",
)


def test_a_field_limit_under_an_introduction_naming_no_one_stays_the_events() -> None:
    """GCN 40211 detects SN 2025cbj, then sets out the depth to which it found "No other
    uncatalogued sources": a limit on the field, not on the candidate. The same
    text about a burst keeps it the burst's."""
    burst = {
        **DDOTI_40211,
        "eventId": "GRB 250421A",
        "subject": "GRB 250421A: DDOTI Detection of the LAST Candidate",
        "body": DDOTI_40211["body"].replace("IceCube-250421A (bronze) event", "GRB 250421A"),
    }
    actions = aggregate_event([burst], RegexExtractor(), default_instrument_id=4)
    assert [(p.obj_id, p.limiting_mag) for p in actions.photometry] == [("GRB250421A", 20.7)]
    assert actions.sole_candidates == ()


def test_a_neutrino_alerts_field_limit_is_posted_to_no_one() -> None:
    """A neutrino alert takes no measurement, so GCN 40211's field depth went to
    the IceCube-250421A source an earlier run had made; it is tied to no candidate
    either."""
    actions = aggregate_event([DDOTI_40211], RegexExtractor(), default_instrument_id=4)
    assert actions.photometry == []
    assert actions.sole_candidates == ()
    assert any("neutrino alert IceCube-250421A" in c for c in actions.comments)


# ---- GRB 260125A: the candidate's coordinates in a circular about the burst ----

GRB260125A = {
    43514: _rec(
        43514,
        "GRB 260125A",
        "GRB 260125A: GOTO candidate optical counterpart",
        "We report on optical observations with the Gravitational-wave Optical Transient "
        "Observer (GOTO; Steeghs et al. 2022, Dyer et al. 2024) in response to the GRB 260125A "
        "(Fermi GBM Team, GCN 43510).\n\n"
        "Within the 90% probability region, we identify a new transient, GOTO26acv (AT "
        "2026bjf), lying on the 20th percentile contour of the GBM localisation map at "
        "coordinates:\n\n"
        "RA = 10:06:16.71, Dec = -06:34:33.55 (J2000), equivalent to RA = 151.56962, Dec = "
        "-6.57599 degrees.\n\n"
        "GOTO26acv / AT 2026bjf was discovered with an AB magnitude of L = 20.17 ± 0.16 in an "
        "epoch taken at 12:29:25 UT, i.e. 4.87h post-trigger.",
    ),
    43518: _rec(
        43518,
        "GRB 260125A",
        "GRB 260125A: NOT optical observations on GOTO26acv / AT 2026bjf",
        "We observed the optical candidate GOTO26acv / AT 2026bjf (Gompertz et al., GCN 43514) "
        "of the Fermi GRB 260125A (Fermi GBM team, GCN 43510) using the Nordic Optical "
        "Telescope (NOT) equipped with the ALFOSC camera. Observations were carried out using "
        "the SDSS griz filters, and started on 2026 Jan 25.995 UT (16.27 hr after the "
        "Fermi/GBM trigger).\n\n"
        "Image subtraction against the Legacy survey archival images yields an upper limit r > "
        "22.75 (AB) at a mean time of 16.47 hr after trigger (5x150 s exposure time).",
    ),
}


def test_coordinates_given_for_the_one_candidate_named_are_the_candidates_too() -> None:
    """GCN 43514's coordinates placed GRB 260125A only, so GCN 43518's limit on
    GOTO26acv / AT 2026bjf found no source for AT2026bjf and was dropped."""
    actions = aggregate_event(
        [GRB260125A[43518], GRB260125A[43514]], RegexExtractor(), default_instrument_id=4
    )
    assert actions.source is not None and actions.source.id == "GRB260125A"
    assert actions.candidate_sources == ()
    assert "AT2026bjf" in actions.source_aliases
    limits = [(p.obj_id, p.limiting_mag) for p in actions.photometry if p.mag is None]
    assert limits == [("GRB260125A", 22.75)]


# ---- GRB 251026B: a candidate classified as an unrelated SN Ia ----------------

GRB251026B = {
    42470: _rec(
        42470,
        "GRB 251026B",
        "GRB 251026B: Tentative GOTO optical counterpart candidate ",
        "We report on observations with the Gravitational-wave Optical Transient Observer "
        "(GOTO; Steeghs et al. 2022, Dyer et al. 2024) in response to the short GRB 251026B "
        "(Fermi GBM team, GCN 42455).\n\n"
        "We detect a new optical source, GOTO25jgl/AT2025absf, with coordinates:\nRA,DEC "
        "(J2000) = 133.2284, -6.25815 | 08:52:54.8, -06:15:29.4 \n\n"
        "This position lies on the 38% probability contour of the Fermi/GBM localisation. The "
        "source is coincident with the galaxy LEDA 1034956 with a redshift of z=0.055 (247.26 "
        "± 17.34 Mpc).",
    ),
    42519: _rec(
        42519,
        "GRB 251026B",
        "GRB 251026B: SOAR Classification of GOTO25jgl/SN2025absf as a Type Ia supernova",
        "We observed the source SN 2025absf reported by Belkin et al. (GCN 42470), a possible "
        "counterpart to short GRB 251026B (GCN 42455), with the Goodman High Throughput "
        "Spectrograph (GHTS; Clemens 2004) on the Southern Astrophysical Telescope (SOAR).\n\n"
        "Using SNID (Blondin et al. 2011) and NGSF (AstroNote 2022-191), we find good template "
        "matches to a Ia-norm SN at z ~ 0.044. Thus, we classify SN 2025absf as a type Ia "
        "supernova. We therefore conclude that SN 2025absf is not the optical counterpart to "
        "GRB 251026B.",
    ),
}


def test_a_candidate_declared_not_the_counterpart_is_not_folded_into_the_event() -> None:
    """GCN 42470's coordinates are GOTO25jgl/AT2025absf's, the burst's only fine
    position; once GCN 42519 finds it a SN Ia unrelated to GRB 251026B, its redshift
    is its own, not the burst's."""
    alone = aggregate_event([GRB251026B[42470]], RegexExtractor())
    assert "AT2025absf" in alone.source_aliases
    actions = aggregate_event([GRB251026B[42519], GRB251026B[42470]], RegexExtractor())
    assert "AT2025absf" not in actions.source_aliases
    assert [c.id for c in actions.candidate_sources] == ["AT2025absf"]
    assert actions.candidate_redshifts == (("AT2025absf", 0.044, None),)
    assert actions.redshift != (0.044, None)


# ---- GRB 260223A: DDOTI's only detection, posted without a time ------------

GRB260223A_DDOTI = _rec(
    43811,
    "GRB 260223A",
    "GRB 260223A: DDOTI Optical Candidate",
    "We observe the field of GRB 260223A (Fermi Team, GCN Circ. 43808) with the DDOTI/OAN "
    "wide-field imager at the Observatorio Astronómico Nacional on Sierra San Pedro Mártir "
    "(http://ddoti.astroscu.unam.mx) on the night of 2026-02-23 UTC. DDOTI observed from "
    "04:26 UTC to 04:36 UTC (T+14.9 minutes to T+25.3 minutes after the trigger), with a "
    "total exposure time of 8 minutes.\n\n"
    "Comparing our observations with the USNO-B1 and Pan-STARRS PS1 DR2 catalogues, we "
    "detect an uncatalogued fading source at:\n\n"
    "RA = 07:24:21.20 (111.0883 deg)\nDEC = -29:25:04.4 (-29.4179 deg)\n\n"
    "at a preliminary AB magnitude of:\n\nw = 18.30 +/- 0.13\n\nat T + 14.9 minutes. From "
    "our observations, we estimate a temporal decay of approximately -0.6. We suggest that "
    "this source is the optical counterpart of GRB 260223A and encourage follow-up "
    "observations.",
)


def test_the_ddoti_detection_is_posted_at_its_exposure_start() -> None:
    """GCN 43811: the branch skipped its one row for "no obs_mjd", where main had
    posted it at the date's midnight; it was taken at 04:26 UTC (T0 + 14.9 min)."""
    actions = aggregate_event(
        [GRB260223A_DDOTI], RegexExtractor(), default_instrument_id=4, group_ids=[1]
    )
    assert "no obs_mjd" not in actions.skipped_reasons
    plan = _plan(actions)
    (point,) = [p for m, path, p in plan if (m, path) == ("POST", "/photometry")]
    assert point["obj_id"] == "GRB260223A"
    assert point["mag"] == 18.3
    # 2026-02-23 04:26:00 UTC.
    assert point["mjd"] == pytest.approx(61094.0 + (4 + 26 / 60) / 24, abs=1e-6)


# ---- GRB 250225B: a galaxy in the BAT error box became the redshift ----------

GRB250225B = {
    39473: _rec(
        39473,
        None,
        "GRB 250225B: Swift detection of a burst",
        "At 19:39:13 UT, the Swift Burst Alert Telescope (BAT) triggered and\n"
        "located GRB 250225B (trigger=1291459).\n"
        "The BAT on-board calculated location is \n"
        "RA, Dec 306.145, -41.484 which is \n"
        "   RA(J2000) = 20h 24m 35s\n"
        "   Dec(J2000) = -41d 29' 03\"\n"
        "with an uncertainty of 3 arcmin (radius, 90% containment, including \n"
        "systematic uncertainty).\n\n"
        "We note the presence of the Emission-line Galaxy ESO 340-26\n"
        "in the BAT error box.  This is a bright (B=14.8, R=10.9) extended\n"
        "(1.4 arcmin) galaxy at z ~ 0.018 .\n",
    ),
    39494: _rec(
        39494,
        None,
        "GRB 250225B: VLT/FORS2 candidate optical afterglow",
        "We observed the location of the Swift/BAT GRB 250225B (Williams et al., GCN 39473) "
        "with the FORS2 instrument on the VLT UT1.\n\n"
        "Image subtraction against the z-band template from the Legacy Survey reveals a "
        "transient source at coordinates:\n\n"
        "RA(J2000) = 20:24:33.81\n"
        "DEC(J2000) = -41:28:25.4\n\n"
        "This source is consistent with a faint, extended object visible in the Legacy "
        "Survey (with a reported photometric redshift 1.12 +/- 0.18), and photometry "
        "suggests it has brightened by about 0.6 magnitudes from the time of the Legacy "
        "Survey observations.\n\n"
        "Our subtraction shows no sign of any other transients within the BAT error circle, "
        "including within or close to ESO 340-26. The 5-sigma limiting magnitude for any "
        "such transient corresponds to z > 22.7 (M_z > -12 at redshift z = 0.018).",
    ),
    40024: _rec(
        40024,
        None,
        "GRB 250225B: VLT host galaxy redshift z = 0.950",
        "We observed with the ESO VLT UT3 (Melipal) the object visible in the Legacy Survey "
        "underlying the position of the optical/NIR afterglow (Schneider et al., GCN 39494) "
        "of GRB 250225B (Williams et al., GCN 39473).\n\n"
        "We obtained two spectra of 1000 s each with the X-shooter instrument.\n\n"
        "Emission lines are detected in the visible and near-infrared arms, which we identify "
        "as H-alpha, [O III] 5007 and the [O II] 3726,3729 doublet at a common redshift of z "
        "= 0.950. This value is consistent with the photometric solution z_phot = 1.12 +/- "
        "0.18 from the Legacy Survey (Zhou et al. 2021, doi:10.1093/mnras/staa3764). The "
        "absolute magnitude of the galaxy is M_B ~ -21. Our redshift measurement rules out "
        "an association between the object in the Legacy Survey and ESO 340-26 at z = "
        "0.018. Considering the low chance association probability (Schneider et al., GCN "
        "39494), we consider this to be the likely redshift of GRB 250225B.",
    ),
}


def test_the_host_galaxys_spectrum_outranks_a_galaxy_in_the_bat_error_box() -> None:
    """GCN 40024 posted z = 0.018: GCN 39473's ESO 340-26 read as spectroscopic beat the
    X-shooter value its own "photometric solution z_phot" sentence had made photometric."""
    records = gather_by_xref(40024, GRB250225B.get)
    actions = aggregate_event(records, RegexExtractor(), group_ids=[1])
    assert actions.source is not None and actions.source.id == "GRB250225B"
    assert actions.redshift == (0.95, None)
    assert ("PATCH", "/sources/GRB250225B", {"redshift": 0.95, "redshift_error": None}) in (
        _plan(actions)
    )


def test_before_the_spectrum_the_event_gets_its_hosts_photometric_redshift() -> None:
    records = gather_by_xref(39494, GRB250225B.get)
    actions = aggregate_event(records, RegexExtractor(), group_ids=[1])
    assert actions.redshift == (1.12, None)


def test_a_galaxy_in_the_error_box_gives_the_trigger_no_redshift() -> None:
    actions = aggregate_event([GRB250225B[39473]], RegexExtractor(), group_ids=[1])
    assert actions.redshift is None


# ---- EP261006a: the galaxy in the error circle turned out to be the host ------

EP261006A = {
    45826: _rec(
        45826,
        "EP261006a",
        "EP261006a: Einstein Probe detection of an X-ray transient",
        "The Follow-up X-ray Telescope (FXT) on board EP observed the source autonomously. "
        "The refined on-ground analysis gives an X-ray source position of RA=21.7913 deg, "
        "DEC=12.8907 deg (J2000) , with an uncertainty of about 10 arcsec in radius (90% "
        "C.L. statistical and systematic).\n\n"
        "Within the FXT error circle, there is a galaxy, Gaia DR3 2587044864659595392 "
        "(Hughes et al. 2022) with a photometric redshift of 0.184 (Duncan et al. 2022). If "
        "this transient is located within this galaxy, its estimated 0.5-10 keV luminosity "
        "is 1.12x10^46 erg s^-1.",
    ),
    45831: _rec(
        45831,
        "EP261006a",
        "EP261006a: LT and NOT discovery of an optical counterpart",
        "We observed the field of the fast X-ray transient EP261006a (Lao et al., GCN 45826) "
        "with the Liverpool Telescope (LT) and the Nordic Optical Telescope (NOT).\n\n"
        "In image subtractions using Pan-STARRS templates, we identify a clear residual "
        "spatially consistent with the nucleus of the galaxy Gaia DR3 2587044864659595392. "
        "The location is also consistent with the EP-FXT localisation of the transient (GCN "
        "45826).",
    ),
}


def test_a_galaxy_in_the_error_circle_is_the_host_once_the_counterpart_is_in_it() -> None:
    assert aggregate_event([EP261006A[45826]], RegexExtractor()).redshift is None
    records = gather_by_xref(45831, EP261006A.get)
    actions = aggregate_event(records, RegexExtractor())
    assert actions.redshift == (0.184, None)


# ---- GRB 251013C: a JD per row, read as one epoch, posted two rows of eight ---

GRB251013C_NASTRO_VERDE = _rec(
    42269,
    None,
    'GRB 251013C: Osservatorio Astronomico "Nastro Verde" optical observations: '
    "detection of an bright optical counterpart",
    "Following the circular GCN 42222, in which at 2025-10-13T17:39:42 UTC (T0), "
    "SVOM/ECLAIRs triggered and located the gamma-ray burst GRB 251013C, I started my "
    "observations.\n\n"
    "The observations started at 20:04:39 UT of 2025/10/13, after about 3.30 hours after "
    "the GRB trigger, with clear sky, using the V and Rc photometric filters.\n\n"
    "I have detected  a bright source at the enhanced position reported by GCNs at "
    "following position\n\n"
    "RA (J2000.0)   23 03 20.55\nDec (J2000.0) -00 12 37.0\n\n"
    "with the following photometry:\n\n\n"
    "  (JD)\t \t   Mag     Err       Filter\t\n"
    "2460962.3649074\t 17.259\t  0.101\t      V\n"
    "2460962.3561574\t 16.903\t  0.065\t      V\n"
    "2460962.3639930\t 16.5\t  0.044       Rc\n"
    "2460962.3552430\t 16.43\t  0.039       Rc\n",
)


def test_each_row_of_a_jd_table_is_posted_at_its_own_jd() -> None:
    """GCN 42269: every row was stamped at the 20:04:39 start, and the consumer
    posted only the first per filter, 40 min early."""
    record = GRB251013C_NASTRO_VERDE
    (result,) = run(
        iter([record]),
        extractor=RegexExtractor(),
        poster=SkyPortalPoster(),
        fetch={42269: record}.get,
        group_ids=[1],
        default_instrument_id=4,
    )
    assert (result.photometry_posted, result.photometry_skipped) == (4, 0)
    actions = aggregate_event([record], RegexExtractor(), default_instrument_id=4, group_ids=[1])
    mjds = {p.mag: p.mjd for p in actions.photometry}
    assert mjds[17.259] == pytest.approx(2460962.3649074 - 2400000.5, abs=1e-6)
    assert mjds[16.43] == pytest.approx(2460962.3552430 - 2400000.5, abs=1e-6)


def test_the_consumer_reads_a_date_without_its_year_against_the_circulars_own() -> None:
    """GCN 39992 dated its DECam rows from "the first epoch observations from March
    29th, 2025 (GCN 39934)"; its own epoch is "At 01:46 UTC, March 30th"."""
    record = _rec(
        39992,
        None,
        "LIGO/Virgo/KAGRA S250328ae: DECam DESGW Candidates (Epoch 2)",
        "At 01:46 UTC, March 30th, the Dark Energy Camera (DECam) began the second epoch of "
        "observations. These pointings are identical to the first epoch observations from "
        "March 29th, 2025 (GCN 39934). We measure z = 20.69 +/- 0.10 for the candidate.",
    )
    record["createdOn"] = 1743465600000  # 2025-04-01
    extraction = RegexExtractor().extract(_record_to_circular(record, None))
    (row,) = extraction.photometry
    assert row.obs_time == "2025-03-30T01:46:00Z"


# ---- a neutrino alert takes nothing, whatever SkyPortal already holds -------

ICECUBE250207A_ZTF = _rec(
    39288,
    "IceCube-250207A",
    "IceCube-250207A: One candidate from the Zwicky Transient Facility",
    "As part of the ZTF neutrino follow up program (Stein et al. 2023), we observed the "
    "localization region of the neutrino event IceCube-250207A (Sommani et. al, GCN 39203) "
    "with the Palomar 48-inch telescope, equipped with the 47 square degree ZTF camera "
    "(Bellm et al. 2019, Graham et al. 2019). We started observations in the g- and r-band "
    "beginning at 2025-02-08 06:52 UTC, approximately 28.7 hours after event time.\n\n"
    "We are left with the following high-significance transient candidate by our pipeline, "
    "lying within the 90.0% localization of the skymap.\n\n"
    + _ZTF_TABLE_HEAD
    + "| ZTF25aafgnar |  -------  | 131.6422069 | +19.3306551 | r      | 20.68 | 0.16   |\n"
    + _ZTF_TABLE_FOOT
    + "ZTF25aafgnar was first detected on 2025-01-19. The source is somewhat red, with a g-r "
    "colour of 0.3. Due to the offset of 0.92 arcsec from the nucleus of its host SDSS "
    "J084634.07+191950.9, it appears most likely to be a supernova.",
)


def test_a_candidate_on_a_neutrino_source_skyportal_holds_keeps_its_own() -> None:
    """An earlier run made IceCube-250207A at the supernova ZTF25aafgnar's position.
    Taken for where the neutrino sits, that source folded GCN 39288's candidate into
    it: no ZTF25aafgnar, and its r = 20.68 written to the neutrino."""
    stored = _stored_at(**{"IceCube-250207A": (131.6422069, 19.3306551, 0.0)})
    actions = aggregate_event(
        [ICECUBE250207A_ZTF], RegexExtractor(), default_instrument_id=4, held=held_in(stored)
    )
    assert actions.source_aliases == ("IceCube-250207A",)
    assert [c.id for c in actions.candidate_sources] == ["ZTF25aafgnar"]
    assert {p.obj_id for p in actions.photometry} == {"ZTF25aafgnar"}
    poster = _Recorder()
    process_circular(
        ICECUBE250207A_ZTF,
        extractor=RegexExtractor(),
        poster=poster,
        fetch={39288: ICECUBE250207A_ZTF}.get,
        group_ids=[1],
        default_instrument_id=4,
        stored=stored,
    )
    plan = [(r["method"], r["path"], r["payload"]) for p in poster.plans for r in p]
    assert _source_ids(plan) == ["ZTF25aafgnar"]
    assert _photometry_ids(plan) == {"ZTF25aafgnar"}
    assert not any("IceCube" in path for _, path, _ in plan)


def test_a_candidate_on_a_letterless_ep_source_skyportal_holds_keeps_its_own() -> None:
    """GCN 42544's "EP251102.890" read as "EP251102" made a duplicate source of
    EP251102a; it is no anchor for a candidate on its position either."""
    record = {
        **EP251102A[42544],
        "body": EP251102A[42544]["body"].replace(
            "We detect an uncatalogued source consistent",
            "We detect an uncatalogued source, AT2025aexv, consistent",
        ),
    }
    stored = _stored_at(EP251102=(113.1627, 7.3226, 0.5 / 3600))
    actions = aggregate_event([record], RegexExtractor(), default_instrument_id=4)
    held = aggregate_event(
        [record], RegexExtractor(), default_instrument_id=4, held=held_in(stored)
    )
    assert actions.source_aliases == held.source_aliases == ("EP251102",)
    assert [c.id for c in held.candidate_sources] == [c.id for c in actions.candidate_sources]
    assert [c.id for c in held.candidate_sources] == ["AT2025aexv"]


FERMI_LAT_40242 = _rec(
    40242,
    "IceCube-250421A",
    "Fermi-LAT gamma-ray observations of IceCube-250421A",
    "We report an analysis of observations of the vicinity of the IC250421A high-energy "
    "neutrino event (GCN 40195) with all-sky survey data from the Large Area Telescope "
    "(LAT), on board the Fermi Gamma-ray Space Telescope.\n\n"
    "A possible counterpart for Fermi J1605.3+2959 is the FSRQ CGRaBS J1605+3001 (a.k.a. BZQ "
    "J1605+3001, Stephen E. & Healey et al 2007, ApJS, 171, 61) with a redshift of 2.41 "
    "(Sloan Digital Sky Survey 2017, ApJS, 233, 25), located at 0.03 deg from the Fermi "
    "J1605.3+2959 best-fit position, within the 68% localization error.\n\n"
    "In addition, in a preliminary analysis of the LAT data over 1-month timescale, we test "
    "the presence of an additional point source at the position of the optical transient "
    "SN2025cbj, a ~60-days old SN of Type-IIn which was reported in spatial coincidence with "
    "IC250421A in GCN#40208. No significant gamma-ray emission was detected.",
)


def test_a_neutrino_alert_takes_no_redshift_of_an_object_in_its_track() -> None:
    """GCN 40242's z = 2.41 is the FSRQ CGRaBS J1605+3001's; it was PATCHed onto the
    IceCube-250421A source an earlier run had made."""
    actions = aggregate_event([FERMI_LAT_40242], RegexExtractor(), default_instrument_id=4)
    assert actions.redshift is None
    assert actions.candidate_redshifts == ()
    poster = _Recorder()
    result = process_circular(
        FERMI_LAT_40242,
        extractor=RegexExtractor(),
        poster=poster,
        fetch={40242: FERMI_LAT_40242}.get,
        group_ids=[1],
        default_instrument_id=4,
        exists={"IceCube-250421A"}.__contains__,
    )
    assert result.status == "nothing-postable"
    assert poster.plans == []


# ---- a candidate the text places away from the coordinates ------------------

GRB260101A_ELSEWHERE = {
    50002: {
        **_rec(
            50002,
            "GRB 260101A",
            "GRB 260101A: ZTF candidate AT2026abc",
            "ZTF reports the optical transient AT2026abc at RA = 10.12545, Dec = -20.12445 "
            "(J2000) with r = 20.10 +/- 0.08 mag in the field of GRB 260101A.",
        ),
        "createdOn": 1767312000000,
    },
    50003: {
        **_rec(
            50003,
            "GRB 260101A",
            "GRB 260101A: 2-m telescope optical afterglow detection",
            "We observed the field of GRB 260101A (Smith et al., GCN 50001) with the 2-m "
            "telescope starting at 2026-01-02 01:00:00 UT. We detect a new fading source, the "
            "optical afterglow, at RA = 10.12345, Dec = -20.12345 (J2000), with r = 19.50 +/- "
            "0.05 mag. It lies 8 arcsec from the candidate AT2026abc (Jones et al., GCN 50002), "
            "which we do not detect in our images.",
        ),
        "createdOn": 1767315600000,
    },
}


@pytest.mark.parametrize(
    "tail",
    [
        "It lies 8 arcsec from the candidate AT2026abc (Jones et al., GCN 50002), which we "
        "do not detect in our images.",
        "AT2026abc (Jones et al., GCN 50002) is not related to GRB 260101A.",
    ],
)
def test_a_candidate_named_after_the_afterglows_coordinates_is_not_placed_there(
    tail: str,
) -> None:
    """The afterglow's coordinates went to AT2026abc, the one candidate its
    paragraph names, which then folded into GRB 260101A 8 arcsec from its own
    position, and the run remembered it as the burst's."""
    seed = {**GRB260101A_ELSEWHERE[50003]}
    seed["body"] = seed["body"].replace(
        "It lies 8 arcsec from the candidate AT2026abc (Jones et al., GCN 50002), which we do "
        "not detect in our images.",
        tail,
    )
    for records in ([seed], [seed, GRB260101A_ELSEWHERE[50002]]):
        actions = aggregate_event(records, RegexExtractor(), default_instrument_id=4)
        assert actions.source_aliases == ("GRB260101A",)
        known: dict[str, str] = {}
        remember_aliases(known, actions)
        assert "AT2026abc" not in known or known["AT2026abc"] == "AT2026abc"
    candidates = [(c.id, c.ra, c.dec) for c in actions.candidate_sources]
    assert candidates == [("AT2026abc", 10.12545, -20.12445)]


def test_coordinates_given_away_from_a_candidate_named_before_them_are_not_its() -> None:
    seed = {**GRB260101A_ELSEWHERE[50003]}
    seed["body"] = (
        "We observed the field of GRB 260101A (Smith et al., GCN 50001) with the 2-m telescope "
        "starting at 2026-01-02 01:00:00 UT. We detect a new fading source 8 arcsec from the "
        "candidate AT2026abc (Jones et al., GCN 50002) at RA = 10.12345, Dec = -20.12345 "
        "(J2000), with r = 19.50 +/- 0.05 mag."
    )
    actions = aggregate_event(
        [seed, GRB260101A_ELSEWHERE[50002]], RegexExtractor(), default_instrument_id=4
    )
    assert actions.source_aliases == ("GRB260101A",)
    assert [c.id for c in actions.candidate_sources] == ["AT2026abc"]


def test_a_position_lent_by_an_event_circular_never_outranks_the_candidates_own() -> None:
    """Credited with the event circular's coordinates and placed 8 arcsec away by its
    own report, the candidate keeps its own position and its own source."""
    seed = {**GRB260101A_ELSEWHERE[50003]}
    seed["body"] = (
        "We observed the field of GRB 260101A (Smith et al., GCN 50001) with the 2-m telescope "
        "starting at 2026-01-02 01:00:00 UT. We detect the transient AT2026abc (Jones et al., "
        "GCN 50002) at RA = 10.12345, Dec = -20.12345 (J2000), with r = 19.50 +/- 0.05 mag."
    )
    alone = aggregate_event([seed], RegexExtractor(), default_instrument_id=4)
    assert "AT2026abc" in alone.source_aliases
    actions = aggregate_event(
        [seed, GRB260101A_ELSEWHERE[50002]], RegexExtractor(), default_instrument_id=4
    )
    assert "AT2026abc" not in actions.source_aliases
    candidates = [(c.id, c.ra, c.dec) for c in actions.candidate_sources]
    assert candidates == [("AT2026abc", 10.12545, -20.12445)]


# ---- an event circular's detection and a candidate it does not tie it to -----

EP260101A_UNRELATED = {
    **_rec(
        50003,
        "EP260101a",
        "EP260101a: 2-m telescope optical observations",
        "We observed the field of the fast X-ray transient EP260101a (Smith et al., GCN 50001) "
        "with the 2-m telescope starting at 2026-01-02 01:00:00 UT.\n\n"
        "We detect the optical counterpart reported by Jones et al. (GCN 50002) with r = 20.50 "
        "+/- 0.10 mag (AB).\n\n"
        "The optical transient AT2026abc reported by ZTF lies outside the EP/FXT error circle "
        "and is not related to EP260101a.",
    ),
    "createdOn": 1767315600000,
}


@pytest.mark.parametrize(
    "last",
    [
        "The optical transient AT2026abc reported by ZTF lies outside the EP/FXT error circle "
        "and is not related to EP260101a.",
        "The optical transient AT2026abc reported by ZTF also lies in our field.",
    ],
)
def test_an_event_detection_is_not_sent_to_a_candidate_only_mentioned(last: str) -> None:
    """The afterglow's r = 20.50 went to AT2026abc, the one candidate the circular
    names, though it names it only elsewhere, or to call it unrelated."""
    record = {
        **EP260101A_UNRELATED,
        "body": EP260101A_UNRELATED["body"].replace(
            "The optical transient AT2026abc reported by ZTF lies outside the EP/FXT error "
            "circle and is not related to EP260101a.",
            last,
        ),
    }
    actions = aggregate_event([record], RegexExtractor(), default_instrument_id=4)
    assert actions.sole_candidates == ()
    poster = _Recorder()
    process_circular(
        record,
        extractor=RegexExtractor(),
        poster=poster,
        fetch={50003: record}.get,
        group_ids=[1],
        default_instrument_id=4,
        stored=_stored_at(AT2026abc=(150.0, 2.0, 1 / 3600)),
    )
    plan = [(r["method"], r["path"], r["payload"]) for p in poster.plans for r in p]
    assert "AT2026abc" not in _photometry_ids(plan)


# ---- a hedged AGN verdict disowns nothing ------------------------------------

GRB260705A_SOAR = _rec(
    45105,
    "GRB 260705A",
    "GRB 260705A: Candidate Optical Counterpart AT2026xyz from SOAR and Gemini-South",
    "We observed the field of GRB 260705A (SVOM burst-id sb26070502) detected by SVOM "
    "(Saccardi et al., GCN 45079) and Fermi (Hamburg et al., GCN 45080) using the SOAR and "
    "Gemini-South telescopes. We obtained 8 x 300 s of i-band imaging with SOAR at a mid-time "
    "of 2026-07-07 10:19 UT, corresponding to ~45 hrs after the trigger.\n\n"
    "We detect a candidate optical counterpart, AT2026xyz, at:\n\n"
    "R.A. (J2000) = 03:53:12.49 (58.30204 d) +/- 0.5’’\n"
    "Dec. (J2000) =  -31:39:08.61 (-31.65239 d) +/- 0.5’’\n\n"
    "with AB magnitudes, calibrated with SkyMapper DR4 (Onken et al., 2024), of:\n\n"
    "r = 21.48 +/- 0.08\n"
    "i = 21.44 +/- 0.04\n\n"
    "This candidate optical counterpart is embedded in a catalogued source, WISEA "
    "J035312.50-313908. WISEA J035312.50-313908.7 has a photometric redshift of z =  0.178 "
    "+/- 0.009 from Legacy Survey DR10 (Duncan et al. 2022). The candidate optical "
    "counterpart is consistent with a nuclear origin with an offset of ~0.4” from the host "
    "center. We disfavor this counterpart as an AGN given the WISE color of W1-W2  = -0.05 "
    "(Cutri et al. 2013) and the absence of an AGN match in the Milliquas catalog (Flesch et "
    "al. 2023).",
)


@pytest.mark.parametrize(
    ("verdict", "disowned"),
    [
        ("We disfavor this counterpart as an AGN", False),
        ("We disfavor AT2026xyz as an AGN", False),
        ("AT2026xyz is unlikely to be an AGN", False),
        ("AT2026xyz may be an AGN", False),
        ("It is unlikely that AT2026xyz is an AGN", False),
        ("We cannot exclude that AT2026xyz is an AGN", False),
        ("We conclude that AT2026xyz is an AGN", True),
        ("AT2026xyz is very likely to be an AGN", True),
    ],
)
def test_only_an_agn_verdict_stated_as_one_disowns_the_candidate(
    verdict: str, disowned: bool
) -> None:
    """GCN 45105 disfavours its counterpart as an AGN (the candidate named here).
    Read as a verdict, "as an AGN" and "unlikely to be an AGN" disowned it: no
    source, both rows skipped and no redshift."""
    record = {
        **GRB260705A_SOAR,
        "body": GRB260705A_SOAR["body"].replace("We disfavor this counterpart as an AGN", verdict),
    }
    actions = aggregate_event([record], RegexExtractor(), default_instrument_id=4)
    if disowned:
        assert actions.candidate_sources == ()
        assert actions.photometry == []
        return
    assert [c.id for c in actions.candidate_sources] == ["AT2026xyz"]
    assert sorted((p.obj_id, p.mag) for p in actions.photometry) == [
        ("AT2026xyz", 21.44),
        ("AT2026xyz", 21.48),
    ]
    assert actions.candidate_redshifts == (("AT2026xyz", 0.178, None),)


def test_a_redshift_whose_sentence_refers_back_to_the_candidate_is_its() -> None:
    """GCN 30005: "This transient" is ZTF21abaytuk, the sentence before names it;
    its host's photometric redshift, once its "may be an AGN" no longer disowns it,
    is not GRB 210510A's."""
    record = _rec(
        30005,
        None,
        "GRB210510A: Optical afterglow candidate from the Zwicky Transient Facility",
        "We observed the localization region of the short GRB210510A (trigger 642367205) "
        "detected by the Gamma-Ray Burst Monitor (GBM) on the Fermi satellite with the Palomar "
        "48 inch telescope.\n\n"
        "ZTF21abaytuk has a decay rate of 0.36 mag/day in the r-band from ZTF IPAC Forced "
        "photometry (Masci et al. 2018), and a color of g-r~0.5 mag, consistent with the "
        "expected red colors of an afterglow. This transient was discovered in a galaxy host "
        "with an SDSS photometric redshift of 0.221 +/- 0.0742, whose WISE colors indicate that "
        "it may be an AGN. ZTF21abaytuk was found to be significantly variable by the ZTF "
        "Realtime Search and Triggering (ZTFReST) pipeline (Andreoni & Coughlin et al. 2021).",
    )
    actions = aggregate_event([record], RegexExtractor(), default_instrument_id=4)
    assert actions.redshift is None
    assert [(cid, z) for cid, z, _ in actions.candidate_redshifts] == [("ZTF21abaytuk", 0.221)]


# ---- the sentence a redshift is read from -------------------------------------


def test_a_band_letter_ends_a_sentence_and_et_al_does_not() -> None:
    """The redshift after "in filter r." is the burst's, not the transient's in the
    sentence before; GCN 44866's "Gompertz et. al., GCN 44864) has a redshift of z ~
    0.126" is AT2026ong's host's."""
    burst = _rec(
        50003,
        "GRB 260101A",
        "GRB 260101A: 2-m optical afterglow and redshift",
        "We observed GRB 260101A (Smith et al., GCN 50001) with the 2-m telescope and detect "
        "its optical afterglow at RA = 10.12345, Dec = -20.12345 (J2000) with r = 19.50 +/- "
        "0.05 mag.\n\n"
        "We also imaged the nearby transient AT2026abc, unrelated to the burst, in filter r. "
        "Our spectrum of the afterglow of GRB 260101A shows absorption lines at a redshift of "
        "z = 1.234.",
    )
    actions = aggregate_event([burst], RegexExtractor(), default_instrument_id=4)
    assert actions.redshift == (1.234, None)
    assert actions.candidate_redshifts == ()
    trt = _rec(
        44866,
        "GRB 260607A",
        "GRB 260607A: TRT optical observations",
        "We observed the optical counterpart candidate, AT2026ong, (Gompertz et. al., GCN "
        "44864) of GRB 260607A detected by Fermi GBM (Fermi GBM Team, GCN 44855).\n\n"
        "The previously reported potential host galaxy of AT2026ong (Gompertz et. al., GCN "
        "44864) has a redshift of z ~ 0.126 from the [REGALADE](https://vizier.cds.unistra.fr/"
        "viz-bin/VizieR-3?-source=J/A%2bA/706/A284/regalade&-out.add=.) catalog (Tranin et "
        "al., 2026).",
    )
    actions = aggregate_event([trt], RegexExtractor(), default_instrument_id=4)
    assert actions.redshift is None
    assert [(cid, z) for cid, z, _ in actions.candidate_redshifts] == [("AT2026ong", 0.126)]


# ---- a candidate disowned after the run folded it into the event --------------


def test_the_run_never_writes_a_candidate_disowned_later_as_the_event() -> None:
    """GCN 42470 folds GOTO25jgl/AT2025absf into GRB 251026B; GCN 42519 finds it a
    Type Ia "not the optical counterpart". With the run remembering AT2025absf as
    the burst's, the SN's z ~ 0.044 was PATCHed onto GRB251026B (42470's galaxy
    sentence left out, so the burst has no redshift of its own). A restart, with
    no such memory, creates AT2025absf and gives it its redshift; so does the run."""
    db = {**GRB251026B}
    db[42470] = {
        **db[42470],
        "body": db[42470]["body"].replace(
            " The source is coincident with the galaxy LEDA 1034956 with a redshift of z=0.055 "
            "(247.26 ± 17.34 Mpc).",
            " Forced photometry on the difference images indicates excess flux corresponding to "
            "L = 19.06 ± 0.28 AB mag at 2025-10-23 18:09:10 (−2.55 d). Earlier coverage at "
            "2025-10-23 04:48:34 (−3.10 d) yields a 3-sigma upper limit of L > 20.50 AB.",
        ),
    }
    store: dict[str, dict[str, Any]] = {}

    class _Store(_Recorder):
        def post(self, actions: SkyPortalActions) -> list[dict[str, Any]]:
            plan = super().post(actions)
            for r in plan:
                if (r["method"], r["path"]) == ("POST", "/sources") and "ra" in r["payload"]:
                    store.setdefault(r["payload"]["id"], r["payload"])
            return plan

    poster = _Store()
    list(
        run(
            iter([db[42470], db[42519]]),
            extractor=RegexExtractor(),
            poster=poster,
            fetch=db.get,
            group_ids=[1],
            default_instrument_id=4,
            stored=store.get,
        )
    )
    patches = [
        (r["path"], r["payload"]["redshift"])
        for plan in poster.plans
        for r in plan
        if "redshift" in r["payload"]
    ]
    assert patches == [("/sources/AT2025absf", 0.044)]
    assert "AT2025absf" in store
    # The first circular did fold it: the run remembered it as the burst's.
    first = poster.plans[0]
    assert _photometry_ids([(r["method"], r["path"], r["payload"]) for r in first]) == {
        "GRB251026B"
    }
