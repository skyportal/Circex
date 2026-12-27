"""Tests for the event aggregate's identity and candidate rules (circex/bot/aggregate.py).

Each rule is exercised with a stub extractor so the test states exactly what
the extraction says; tests/bot/test_fritz_regressions.py replays the real
circulars these rules were written for.
"""

from __future__ import annotations

from typing import Any

from circex.bot import aggregate_event
from circex.bot.aggregate import Placement
from circex.extract.protocol import Circular
from circex.schema import (
    CircularExtraction,
    Event,
    ExtractionMeta,
    Localization,
    PhotometryExt,
    Redshift,
    Span,
)


def _rec(cid: int, subject: str, event_id: str | None = None, body: str = "") -> dict[str, Any]:
    return {"circularId": cid, "eventId": event_id, "subject": subject, "body": body}


def _row(mag: float, mjd: float = 61380.0, **extra: Any) -> PhotometryExt:
    return PhotometryExt(filter="r", bandpass="sdssr", mag=mag, mag_error=0.1, obs_mjd=mjd, **extra)


class _Stub:
    """Returns the extraction given for each circular id (empty otherwise)."""

    extractor_id = "stub"

    def __init__(self, **by_id: dict[str, Any]) -> None:
        self._by_id = {int(k.lstrip("c")): v for k, v in by_id.items()}

    def extract(self, circular: Circular) -> CircularExtraction:
        fields = self._by_id.get(circular.circular_id, {})
        return CircularExtraction(
            circular_id=circular.circular_id,
            extraction_meta=ExtractionMeta(extractor="stub"),
            **fields,
        )


def _loc(ra: float, dec: float, error: float | None = None) -> Localization:
    return Localization(ra=ra, dec=dec, ra_dec_error=error)


# ---- B2: one identity, whichever name a circular uses -----------------------


def test_aliases_grow_through_circulars_naming_two_designations() -> None:
    records = [
        _rec(1, "EP261216a: MASTER observations", "EP261216a"),
        _rec(2, "EP261216a/GRB 261216B: Einstein Probe detection", "EP261216a"),
        _rec(3, "GRB 261216B / sb26121605: SVOM/VT", "GRB 261216B"),
    ]
    actions = aggregate_event(records, _Stub(c1={"localization": _loc(10.0, 20.0)}))
    assert actions.source_aliases == ("GRB261216B", "EP261216a", "sb26121605")
    assert actions.source is not None and actions.source.id == "GRB261216B"


def test_the_canonical_id_does_not_depend_on_the_seed() -> None:
    ep_first = [_rec(1, "EP261216a/GRB 261216B: X"), _rec(2, "GRB 261216B: Y")]
    grb_first = [_rec(2, "GRB 261216B: Y"), _rec(1, "EP261216a/GRB 261216B: X")]
    stub = _Stub()
    assert aggregate_event(ep_first, stub).source_aliases[0] == "GRB261216B"
    assert aggregate_event(grb_first, stub).source_aliases[0] == "GRB261216B"


def test_extractor_names_count_only_when_eventid_and_subject_name_nothing() -> None:
    stub = _Stub(
        c1={"event": Event(event_name=["EP261221A", "GRB 221009A"])},
        c2={"event": Event(event_name="GRB 999999Z")},
    )
    # Circular 1 states nothing itself: the extractor's first trigger is its event,
    # and a later name in its list (a citation) is not.
    actions = aggregate_event([_rec(1, "EP-WXT trigger 01709323409: Xinglong")], stub)
    assert actions.source_aliases == ("EP261221a",)
    # Circular 2's subject names its event; the extractor's opinion is not needed.
    actions = aggregate_event([_rec(2, "EP261220a: NOT optical upper limits")], stub)
    assert actions.source_aliases == ("EP261220a",)


def test_at_21h_in_a_subject_is_not_a_designation() -> None:
    stub = _Stub(c1={"event": Event(event_name="EP261221a")})
    actions = aggregate_event([_rec(1, "Optical observations at 21h UT")], stub)
    assert actions.source_aliases == ("EP261221a",)


def test_an_optical_transient_without_a_trigger_is_its_own_event() -> None:
    stub = _Stub(c1={"localization": _loc(150.0, 20.0)})
    actions = aggregate_event([_rec(1, "SN 2026acxa: ATCA radio upper limit", "SN 2026acxa")], stub)
    assert actions.source is not None
    assert actions.source.id == "AT2026acxa"
    assert actions.candidate_sources == ()


def test_an_explicit_event_name_still_wins() -> None:
    stub = _Stub(c1={"localization": _loc(150.0, 20.0)})
    actions = aggregate_event(
        [_rec(1, "GRB 261216B: X", "GRB 261216B")], stub, event_name="EP261216a"
    )
    assert actions.source is not None and actions.source.id == "EP261216a"
    assert actions.source_aliases[0] == "EP261216a"


def test_extractions_keep_their_own_event_names() -> None:
    """The aggregate used to overwrite every extraction's event with one name."""
    stub = _Stub(c2={"event": Event(event_name=["GRB 261201A", "AT2026alij"])})
    actions = aggregate_event(
        [_rec(1, "GRB 261201A: GBM", "GRB 261201A"), _rec(2, "GRB 261201A: LCO", "GRB 261201A")],
        stub,
    )
    second = next(e for e in actions.extractions if e.circular_id == 2)
    assert second.event is not None
    assert second.event.event_name == ["GRB 261201A", "AT2026alij"]


# ---- B3: gathered circulars about other events ------------------------------


def test_a_circular_about_another_event_is_left_out() -> None:
    stub = _Stub(
        c1={"localization": _loc(10.0, 20.0), "photometry": [_row(19.0)]},
        c2={"localization": _loc(288.26, 19.77), "photometry": [_row(16.6)]},
        c3={"photometry": [_row(19.5, mjd=61381.0)]},
    )
    records = [
        _rec(1, "GRB 261230A: afterglow", "GRB 261230A"),
        _rec(2, "GRB 221009A: afterglow", "GRB 221009A"),
        _rec(3, "Optical observations", None),  # names nothing: kept
    ]
    actions = aggregate_event(records, stub, default_instrument_id=1)
    assert [e.circular_id for e in actions.extractions] == [1, 3]
    assert actions.source is not None and actions.source.ra == 10.0
    assert {p.altdata["circex_circular_id"] for p in actions.photometry} == {1, 3}
    assert any("GCN 2 (GRB221009A)" in c for c in actions.comments)


def test_a_counterpart_only_circular_needs_a_tie_to_the_event() -> None:
    stub = _Stub(
        c3={"localization": _loc(1.0, 2.0), "photometry": [_row(18.0)]},
        c4={"localization": _loc(3.0, 4.0), "photometry": [_row(17.0)]},
    )
    records = [
        _rec(1, "GRB 261201A: GBM", "GRB 261201A"),
        _rec(2, "GRB 261201A: LCO observations of AT 2026alij", "GRB 261201A"),
        _rec(3, "AT 2026alij: Keck spectroscopy", None),  # tied by circular 2
        _rec(4, "SN 2016hgs: late-time photometry", None),  # tied to nothing here
    ]
    actions = aggregate_event(records, stub, default_instrument_id=1)
    assert [e.circular_id for e in actions.extractions] == [1, 2, 3]
    assert [c.id for c in actions.candidate_sources] == ["AT2026alij"]


# ---- B4: a retraction ------------------------------------------------------


def test_a_retraction_makes_no_source_and_no_candidates() -> None:
    stub = _Stub(
        c2={"retraction": True},
        c1={
            "localization": _loc(64.4, 81.2),
            "photometry": [_row(19.0, object_name="AT 2026xyz", ra=64.41, dec=81.21)],
        },
    )
    records = [
        _rec(2, "SVOM trigger sb26121801 is not a GRB", "sb26121801"),
        _rec(1, "sb26121801: VT candidate", "sb26121801"),
    ]
    actions = aggregate_event(records, stub, default_instrument_id=1)
    assert actions.source is None
    assert actions.candidate_sources == ()
    assert actions.photometry == []
    assert actions.redshift is None and actions.candidate_redshifts == ()
    assert any("withdraws" in c for c in actions.comments)
    # Its photometry, posted from GCN 1 already, is the trigger's to flag.
    assert actions.retracted_ids == ("sb26121801",)


def test_a_trigger_retraction_withdraws_what_was_written_after_it_too() -> None:
    """GCN 42983 reports Swift-XRT observations of sb25120304 after GCN 42981
    found the trigger a stellar flare; its position founds no GRB source."""
    stub = _Stub(
        c42981={"retraction": True},
        c42983={"localization": _loc(150.1, 20.2, 0.0007), "photometry": [_row(18.0)]},
    )
    records = [
        _rec(42983, "GRB 251203B: Swift-XRT observations", "GRB 251203B"),
        _rec(42981, "GRB 251203B : SVOM trigger sb25120304 is not a GRB", "GRB 251203B"),
    ]
    actions = aggregate_event(records, stub, default_instrument_id=1)
    assert actions.source is None
    assert actions.photometry == []
    assert actions.retracted_ids == ("GRB251203B",)


def test_a_redshift_retraction_withdraws_only_the_redshift() -> None:
    """ "GRB 121011A: NOT redshift retraction" leaves the afterglow standing."""
    stub = _Stub(
        c1={
            "localization": _loc(260.2, 41.1),
            "photometry": [_row(20.5)],
            "redshift": Redshift(redshift=0.07, redshift_measure="spectroscopic"),
        },
        c2={"retraction": True, "redshift": Redshift(redshift=0.07)},
    )
    records = [
        _rec(2, "GRB 121011A: NOT redshift retraction", "GRB 121011A"),
        _rec(1, "GRB 121011A: NOT afterglow and redshift", "GRB 121011A"),
    ]
    actions = aggregate_event(records, stub, default_instrument_id=1)
    assert actions.source is not None and actions.source.ra == 260.2
    assert [p.mag for p in actions.photometry] == [20.5]
    assert actions.redshift is None
    assert actions.retracted_ids == ()


# ---- B5: candidates are their own sources ----------------------------------


def test_a_circular_about_one_candidate_gives_it_rows_position_and_redshift() -> None:
    stub = _Stub(
        c1={"localization": _loc(352.3, -45.4, 15.4)},
        c2={
            "localization": _loc(2.7626, -51.0537),
            "photometry": [_row(21.0)],
            "redshift": Redshift(redshift=0.0505, redshift_measure="spectroscopic"),
        },
    )
    records = [
        _rec(1, "GRB 261201A: Fermi GBM Final Real-time Localization", "GRB 261201A"),
        _rec(2, "GRB 261201A: X-shooter classification of SN 2026alij", "GRB 261201A"),
    ]
    actions = aggregate_event(records, stub, default_instrument_id=1)
    assert actions.source is None  # the GBM box is a region
    assert [(c.id, c.ra) for c in actions.candidate_sources] == [("AT2026alij", 2.7626)]
    assert {p.obj_id for p in actions.photometry} == {"AT2026alij"}
    assert actions.candidate_redshifts == (("AT2026alij", 0.0505, None),)
    assert actions.redshift is None


def test_at_and_sn_names_of_one_object_are_one_candidate() -> None:
    stub = _Stub(
        c2={"localization": _loc(2.7626, -51.0537), "photometry": [_row(21.0)]},
        c3={"photometry": [_row(20.3, mjd=61381.0)]},
    )
    records = [
        _rec(1, "GRB 261201A: GBM", "GRB 261201A"),
        _rec(2, "GRB 261201A: LCO optical observations of AT 2026alij", "GRB 261201A"),
        _rec(3, "GRB 261201A: optical rebrightening of SN 2026alij", "GRB 261201A"),
    ]
    actions = aggregate_event(records, stub, default_instrument_id=1)
    assert [c.id for c in actions.candidate_sources] == ["AT2026alij"]
    assert [p.obj_id for p in actions.photometry] == ["AT2026alij", "AT2026alij"]


def test_a_survey_name_beside_a_tns_name_is_one_candidate() -> None:
    """The ZTF candidate table names the object twice (GCN 46370)."""
    stub = _Stub(
        c2={
            "event": Event(event_name=["IceCube-261123A", "AT2026ahvn", "ZTF26accqpcr"]),
            "localization": _loc(320.8719, 25.374),
            "photometry": [
                _row(19.29, object_name="ZTF26accqpcr", object_aliases=["AT2026ahvn"]),
            ],
        },
        c3={"photometry": [_row(19.6, mjd=61381.0)]},
    )
    records = [
        _rec(1, "IceCube-261123A - IceCube observation", "IceCube-261123A"),
        _rec(
            2,
            "IceCube-261123A: One candidate from the Zwicky Transient Facility",
            "IceCube-261123A",
        ),
        _rec(3, "IceCube-261123A: limit at the position of ZTF26accqpcr", "IceCube-261123A"),
    ]
    actions = aggregate_event(records, stub, default_instrument_id=1)
    assert [c.id for c in actions.candidate_sources] == ["AT2026ahvn"]
    assert {p.obj_id for p in actions.photometry} == {"AT2026ahvn"}
    assert actions.source is None


def test_a_multi_candidate_report_lends_nothing_to_the_event() -> None:
    body = (
        "We find two transients.\n\n"
        "AT2026aaa (RA,Dec = 10.0, -5.0) was detected at L=19.5.\n\n"
        "AT2026bbb (RA,Dec = 12.0, -6.0) was detected at L=19.8.\n\n"
        "A third source has B=18.0."
    )
    first, second, third = body.index("L=19.5"), body.index("L=19.8"), body.index("B=18.0")
    stub = _Stub(
        c1={
            "localization": _loc(10.0, -5.0),
            "photometry": [_row(19.5), _row(19.8), _row(18.0)],
            "provenance": {
                "localization": Span(start=body.index("(RA"), end=body.index(") was"), snippet=""),
                "photometry[0]": Span(start=first, end=first + 6, snippet="L=19.5"),
                "photometry[1]": Span(start=second, end=second + 6, snippet="L=19.8"),
                "photometry[2]": Span(start=third, end=third + 6, snippet="B=18.0"),
            },
        },
        c2={"localization": _loc(150.0, 20.0)},
    )
    records = [
        _rec(1, "GRB 261201A: two fading sources", "GRB 261201A", body),
        _rec(2, "GRB 261201A: XRT afterglow position", "GRB 261201A"),
    ]
    actions = aggregate_event(records, stub, default_instrument_id=1)
    # The event's position comes from the other circular, not the report. Each
    # candidate is placed by the coordinates after its own name (GCN 46404).
    assert actions.source is not None and actions.source.ra == 150.0
    assert [(c.id, c.ra) for c in actions.candidate_sources] == [
        ("AT2026aaa", 10.0),
        ("AT2026bbb", 12.0),
    ]
    by_object = {p.obj_id: p.mag for p in actions.photometry}
    assert by_object == {"AT2026aaa": 19.5, "AT2026bbb": 19.8}
    assert any("naming none of them were not posted" in c for c in actions.comments)


def test_a_comparison_supernova_from_another_decade_is_no_candidate() -> None:
    body = "The spectrum resembles SN 1998bw and SN 2006aj near peak."
    stub = _Stub(c1={"localization": _loc(150.0, 20.0), "photometry": [_row(20.0)]})
    actions = aggregate_event(
        [_rec(1, "GRB 261201A: GTC spectroscopy", "GRB 261201A", body)],
        stub,
        default_instrument_id=1,
    )
    assert actions.source is not None and actions.source.id == "GRB261201A"
    assert actions.candidate_sources == ()
    assert actions.photometry and {p.obj_id for p in actions.photometry} == {"GRB261201A"}


def test_a_precise_position_beats_an_earlier_region() -> None:
    stub = _Stub(
        c1={"localization": _loc(12.34, 56.78, 0.5)},
        c2={"localization": _loc(12.40, 56.70)},
    )
    records = [_rec(1, "GRB 261216B: IPN triangulation"), _rec(2, "GRB 261216B: VT position")]
    actions = aggregate_event(records, stub)
    assert actions.source is not None
    assert (actions.source.ra, actions.source.dec) == (12.40, 56.70)


def test_a_region_alone_still_makes_no_source() -> None:
    stub = _Stub(c1={"localization": _loc(12.34, 56.78, 0.5)})
    actions = aggregate_event([_rec(1, "GRB 261216B: IPN triangulation")], stub)
    assert actions.source is None
    assert any("error region" in c for c in actions.comments)


# ---- refined positions ------------------------------------------------------


def test_a_stated_small_error_marks_the_position_refined() -> None:
    stub = _Stub(c1={"localization": _loc(12.4, 56.7, 0.0003)})
    actions = aggregate_event([_rec(1, "GRB 261216B: VT position")], stub)
    assert actions.source is not None and actions.source.refined


def test_a_counterparts_own_coordinates_are_refined_and_an_x_ray_error_is_not() -> None:
    """Coordinates of the counterpart with no stated error count as optical
    astrometry; a stated X-ray error does not, however the circular reads.
    (A restated region centre is covered in tests/bot/test_position_ranking.py;
    the consumer keeps two equally good positions from trading places.)"""
    cued = aggregate_event(
        [_rec(1, "GRB 261216B: optical afterglow", body="the optical afterglow at")],
        _Stub(c1={"localization": _loc(12.4, 56.7)}),
    )
    assert cued.source is not None and cued.source.refined
    uncued = aggregate_event(
        [_rec(1, "GRB 261216B: observations", body="we observed the field")],
        _Stub(c1={"localization": _loc(12.4, 56.7)}),
    )
    assert uncued.source is not None and not uncued.source.refined
    stated = aggregate_event(
        [_rec(1, "GRB 261216B: optical afterglow", body="the optical afterglow at")],
        _Stub(c1={"localization": _loc(12.4, 56.7, 0.5 / 3600)}),
    )
    assert stated.source is not None and stated.source.refined
    x_ray = aggregate_event(
        [_rec(1, "GRB 261216B: optical afterglow", body="the optical afterglow at")],
        _Stub(c1={"localization": _loc(12.4, 56.7, 10 / 3600)}),
    )
    assert x_ray.source is not None and not x_ray.source.refined


# ---- a candidate on the event's own position is the event ------------------


def test_a_counterpart_after_the_colon_is_still_a_candidate() -> None:
    stub = _Stub(c2={"localization": _loc(2.7626, -51.0537), "photometry": [_row(20.1)]})
    actions = aggregate_event(
        [
            _rec(1, "GRB 261201A: Fermi GBM Final Real-time Localization", "GRB 261201A"),
            _rec(2, "GRB 261201A: LCO optical observations of AT 2026alij", "GRB 261201A"),
        ],
        stub,
    )
    assert [c.id for c in actions.candidate_sources] == ["AT2026alij"]


def test_a_candidate_on_the_events_own_position_is_folded_into_the_event() -> None:
    """An afterglow position from one circular and the same transient under a TNS
    name from another, 0.5 arcsec apart, are one source."""
    stub = _Stub(
        c1={"localization": _loc(303.73743, 81.77884, 0.5 / 3600)},
        c2={
            "localization": _loc(303.73743 + 0.5 / 3600 / 0.143, 81.77884),
            "photometry": [_row(19.2)],
            "redshift": Redshift(redshift=1.1, redshift_measure="spectroscopic"),
        },
    )
    actions = aggregate_event(
        [
            _rec(1, "GRB 261216B: SVOM/VT optical detection", "GRB 261216B"),
            _rec(2, "GRB 261216B: GTC spectroscopy of AT 2026xyz", "GRB 261216B"),
        ],
        stub,
        default_instrument_id=4,
    )
    assert actions.source is not None and actions.source.id == "GRB261216B"
    assert actions.candidate_sources == ()
    assert {p.obj_id for p in actions.photometry} == {"GRB261216B"}
    assert actions.redshift == (1.1, None)
    assert "AT2026xyz" in actions.source_aliases


def test_a_candidate_named_with_the_event_and_no_position_of_its_own_is_the_event() -> None:
    """'EP261015a/SN 2026ahoa:' announces the event's counterpart (GCN 46131); its
    redshift went to a candidate with no position and was lost."""
    stub = _Stub(
        c1={"localization": _loc(44.332625, -13.354806), "photometry": [_row(22.74)]},
        c2={"redshift": Redshift(redshift=0.31, redshift_measure="spectroscopic")},
    )
    actions = aggregate_event(
        [
            _rec(2, "EP261015a/SN 2026ahoa: VLT/FORS2 discovery", "EP261015a", "GCN 1"),
            _rec(1, "EP261015a: Possible optical counterpart from NOT", "EP261015a"),
        ],
        stub,
        default_instrument_id=1,
    )
    assert actions.source is not None and actions.source.id == "EP261015a"
    assert actions.candidate_sources == ()
    assert actions.redshift == (0.31, None)
    assert actions.candidate_redshifts == ()
    assert "AT2026ahoa" in actions.source_aliases


def _afterglow_named(body: str, subject: str = "GRB 250818B: Lesedi observations") -> Any:
    """The event placed by one circular; a positionless candidate's row in another."""
    stub = _Stub(
        c1={"localization": _loc(46.05618, -3.12521, 0.1 / 3600)},
        c2={"photometry": [_row(21.39, object_name="GOTO25fzq")]},
    )
    return aggregate_event(
        [
            _rec(2, subject, "GRB 250818B", body),
            _rec(1, "GRB 250818B: NOT optical observations", "GRB 250818B"),
        ],
        stub,
        default_instrument_id=1,
    )


def test_a_candidate_the_circulars_call_the_afterglow_is_the_event() -> None:
    """'We observed the optical afterglow GOTO25fzq' (GCN 41431): its rows went to a
    candidate with no position, and were lost."""
    actions = _afterglow_named(
        "We observed the optical afterglow GOTO25fzq (Kumar et al. GCN 41406) associated "
        "with GRB 250818B (Wang et al., GCN 41405)."
    )
    assert actions.source is not None and actions.source.id == "GRB250818B"
    assert actions.candidate_sources == ()
    assert [p.obj_id for p in actions.photometry] == ["GRB250818B"]
    assert actions.source_aliases == ("GRB250818B", "GOTO25fzq")


def test_each_way_of_naming_the_counterpart_ties_it() -> None:
    for body, subject in [
        # GCN 41409
        (
            "With X-band data availible, the optical counterpart (GOTO25fzq, Kumar et al., "
            "GCN 41406) at the position consistent with the locations of Swift/XRT, was "
            "clearly detected in VT_B.",
            "GRB 250818B: SVOM/VT optical observation",
        ),
        # GCN 44000 and GCN 39643
        ("We observed the position of GOTO25fzq, the likely counterpart to GRB 250818B.", None),
        ("This supports that GOTO25fzq is the likely optical afterglow of GRB 250818B.", None),
        # GCN 41431's subject
        ("", "GRB 250818B: optical afterglow detection with Lesedi (GOTO25fzq)"),
    ]:
        actions = _afterglow_named(body, subject) if subject is not None else _afterglow_named(body)
        assert [p.obj_id for p in actions.photometry] == ["GRB250818B"], (body, subject)


def test_a_candidate_counterpart_is_still_a_candidate() -> None:
    for body, subject in [
        # GCN 41406
        (
            "We identify GOTO25fzq/AT 2025ukm as a new candidate optical counterpart within "
            "the SVOM/ECLAIRs 90% localisation region.",
            "GRB 250818B: GOTO optical counterpart candidate",
        ),
        # GCN 46422, of a candidate still disputed
        (
            "An optical counterpart (GOTO25fzq) was identified by GOTO and observed by others.",
            "GRB 250818B: Fermi GBM Observation",
        ),
        ("We observed GOTO25fzq, a possible counterpart to GRB 250818B.", "GRB 250818B: LT"),
        ("The X-ray counterpart of GOTO25fzq is detected.", "GRB 250818B: XRT"),
        # GCN 43641's subject
        ("", "GRB 250818B: GOTO detection of a potential optical counterpart (GOTO25fzq)"),
        # GCN 42519: classified, and ruled out
        ("We conclude that GOTO25fzq is not the optical counterpart to GRB 250818B.", "x: y"),
    ]:
        actions = _afterglow_named(body, subject)
        assert [p.obj_id for p in actions.photometry] == ["GOTO25fzq"], (body, subject)
        assert "GOTO25fzq" not in actions.source_aliases


def test_the_counterpart_of_another_event_is_not_this_events() -> None:
    actions = _afterglow_named("GOTO25fzq, the optical counterpart of GRB 250101A, was bright.")
    assert [p.obj_id for p in actions.photometry] == ["GOTO25fzq"]


def test_two_objects_each_called_the_counterpart_tie_neither() -> None:
    stub = _Stub(
        c1={"localization": _loc(46.05618, -3.12521, 0.1 / 3600)},
        c2={"photometry": [_row(21.39, object_name="GOTO25fzq")]},
        c3={"photometry": [_row(21.0, mjd=61381.0, object_name="ZTF25aaaaaaa")]},
    )
    actions = aggregate_event(
        [
            _rec(2, "GRB 250818B: Lesedi", "GRB 250818B", "the optical afterglow GOTO25fzq"),
            _rec(3, "GRB 250818B: ZTF", "GRB 250818B", "the optical afterglow ZTF25aaaaaaa"),
            _rec(1, "GRB 250818B: NOT optical observations", "GRB 250818B"),
        ],
        stub,
        default_instrument_id=1,
    )
    assert {p.obj_id for p in actions.photometry} == {"GOTO25fzq", "ZTF25aaaaaaa"}


def test_with_no_event_source_here_a_tied_candidate_is_left_to_the_consumer() -> None:
    """Neither the GRB nor its counterpart has a position here: the rows keep the
    counterpart's id, and the consumer decides where they go."""
    stub = _Stub(
        c1={"localization": _loc(213.6, 78.7, 4.3)},
        c2={"photometry": [_row(18.3)]},
    )
    actions = aggregate_event(
        [
            _rec(2, "GRB 260310A / AT2026fgk: further CAHA observations", "GRB 260310A"),
            _rec(1, "GRB 260310A: Fermi GBM Final Real-time Localization", "GRB 260310A"),
        ],
        stub,
        default_instrument_id=1,
    )
    assert actions.source is None
    assert [p.obj_id for p in actions.photometry] == ["AT2026fgk"]
    assert actions.event_counterparts == ("AT2026fgk",)
    assert actions.source_aliases == ("GRB260310A",)


def test_a_subject_pair_never_folds_a_candidate_into_an_event_with_no_source() -> None:
    stub = _Stub(c2={"redshift": Redshift(redshift=0.0505, redshift_measure="spectroscopic")})
    actions = aggregate_event(
        [
            _rec(2, "GRB 261201A / SN 2026alij: spectroscopy", "GRB 261201A"),
            _rec(1, "GRB 261201A: Fermi GBM", "GRB 261201A"),
        ],
        stub,
    )
    assert actions.source is None
    assert actions.candidate_redshifts == (("AT2026alij", 0.0505, None),)
    assert "AT2026alij" not in actions.source_aliases


def test_a_row_naming_the_event_by_another_name_is_no_candidate() -> None:
    """A row carrying its own position and the EP name of 'GRB 261221A / EP261221a'
    became a second source beside GRB261221A."""
    stub = _Stub(
        c1={
            "localization": _loc(33.95, 17.76, 0.0028),
            "photometry": [_row(19.5, object_name="EP261221a", ra=33.95208, dec=17.76347)],
        }
    )
    actions = aggregate_event(
        [_rec(1, "GRB 261221A / EP261221a: optical afterglow", "GRB 261221A")],
        stub,
        default_instrument_id=1,
    )
    assert actions.source is not None and actions.source.id == "GRB261221A"
    assert actions.candidate_sources == ()
    assert [p.obj_id for p in actions.photometry] == ["GRB261221A"]
    # The row's own position is the counterpart's, and beats the 10" box.
    assert (actions.source.ra, actions.source.dec) == (33.95208, 17.76347)


def test_a_candidate_rows_coordinates_are_not_the_events_localization() -> None:
    """An extractor reading a candidate table may take the row's coordinates as the
    circular's localization (GCN 40421's ZTF table); they stay the candidate's."""
    stub = _Stub(
        c1={
            "localization": _loc(116.1542766, 35.3663416),
            "photometry": [_row(19.29, object_name="AT2026xyz", ra=116.1542766, dec=35.3663416)],
        }
    )
    actions = aggregate_event(
        [_rec(1, "GRB 261201A: candidates from ZTF", "GRB 261201A")], stub, default_instrument_id=1
    )
    assert actions.source is None
    assert [c.id for c in actions.candidate_sources] == ["AT2026xyz"]
    assert "AT2026xyz" not in actions.source_aliases
    assert [p.obj_id for p in actions.photometry] == ["AT2026xyz"]


def test_two_triggers_of_one_family_in_a_gathered_subject_are_two_events() -> None:
    stub = _Stub(c2={"localization": _loc(100.0, 20.0), "photometry": [_row(19.0)]})
    actions = aggregate_event(
        [
            _rec(2, "GRB 261219F: optical afterglow detection", "GRB 261219F", "IPN (GCN 1)"),
            _rec(1, "IPN triangulation of GRB 261219E and GRB 261219F", "GRB 261219E"),
        ],
        stub,
        default_instrument_id=1,
    )
    assert actions.source_aliases == ("GRB261219F",)
    assert actions.source is not None and actions.source.id == "GRB261219F"
    assert {p.obj_id for p in actions.photometry} == {"GRB261219F"}


def test_a_second_name_in_a_family_the_event_already_has_is_not_an_alias() -> None:
    actions = aggregate_event(
        [
            _rec(1, "GRB 261221A / EP261221a: X", "GRB 261221A"),
            _rec(2, "GRB 261221B / EP261221a: a typo in the GRB letter", "GRB 261221B"),
        ],
        _Stub(),
    )
    assert actions.source_aliases == ("GRB261221A", "EP261221a")


def test_a_trigger_number_names_the_ep_event_another_circular_pairs_it_with() -> None:
    # Circular 3's body names the wrong EP event beside the right trigger number
    # (GCN 44140); only a circular that states the EP name pairs the number.
    stub = _Stub(c3={"event": Event(event_name="EP261219b")})
    pairing = _rec(
        1,
        "EP261220a: Einstein Probe detection",
        "EP261220a",
        "designated EP261220a. The transient triggered EP-WXT (ID: 01709323380).",
    )
    numbered = _rec(
        3,
        "EP-WXT trigger 01709323380: NOT upper limits",
        None,
        "We observed the field of EP261219b (Trigger ID: 01709323380).",
    )
    actions = aggregate_event([pairing, numbered], stub)
    assert actions.source_aliases == ("EP261220a",)
    assert [e.circular_id for e in actions.extractions] == [1, 3]

    # A guess pairs nothing: GCN 44706's "EP01709266106 (EP260526a?)" was wrong,
    # GCN 44709 found that trigger no real source.
    guess = _rec(
        1,
        "EP-WXT trigger 01709323380 (EP261220a?): LCO upper limits",
        "EP261220a",
        "We observed the field of EP-WXT trigger 01709323380 (EP261220a?).",
    )
    actions = aggregate_event([guess, numbered], stub)
    assert [e.circular_id for e in actions.extractions] == [1]
    assert any("GCN 3 (EP261219b)" in c for c in actions.comments)


def test_a_seed_naming_two_bursts_is_about_the_one_its_event_id_names() -> None:
    actions = aggregate_event(
        [_rec(1, "IPN triangulation of GRB 261219E and GRB 261219F", "GRB 261219F")], _Stub()
    )
    assert actions.source_aliases == ("GRB261219F",)


def test_an_extractors_list_of_names_never_pairs_two_candidates() -> None:
    """A two-candidate ZTF table, one candidate on TNS: the extractor's list of every
    name in the body made the other one the same object."""
    stub = _Stub(
        c1={
            "event": Event(
                event_name=["IceCube-261123A", "AT2026ahvn", "ZTF26accqpcr", "ZTF26accxyzq"]
            ),
            "photometry": [
                _row(
                    19.29,
                    object_name="AT2026ahvn",
                    object_aliases=["ZTF26accqpcr"],
                    ra=320.8718982,
                    dec=25.373994,
                ),
                _row(20.11, object_name="ZTF26accxyzq", ra=321.4012345, dec=24.9876543),
            ],
        }
    )
    actions = aggregate_event(
        [_rec(1, "IceCube-261123A: Two candidates from the Zwicky Transient Facility", None)],
        stub,
        default_instrument_id=1,
    )
    assert [c.id for c in actions.candidate_sources] == ["AT2026ahvn", "ZTF26accxyzq"]
    assert sorted((p.obj_id, p.mag) for p in actions.photometry) == [
        ("AT2026ahvn", 19.29),
        ("ZTF26accxyzq", 20.11),
    ]


def test_a_subject_pair_whose_rows_sit_apart_is_two_objects() -> None:
    stub = _Stub(
        c1={
            "photometry": [
                _row(19.0, object_name="AT2026aaa", ra=10.0, dec=-5.0),
                _row(20.0, object_name="ZTF26aaaaaaa", ra=10.5, dec=-5.0),
            ],
        }
    )
    actions = aggregate_event(
        [_rec(1, "GRB 261201A / AT 2026aaa / ZTF26aaaaaaa: two sources", "GRB 261201A")],
        stub,
        default_instrument_id=1,
    )
    assert sorted(c.id for c in actions.candidate_sources) == ["AT2026aaa", "ZTF26aaaaaaa"]


def test_a_candidate_a_few_arcsec_away_stays_its_own_source() -> None:
    stub = _Stub(
        c1={"localization": _loc(303.73743, 81.77884, 0.5 / 3600)},
        c2={"localization": _loc(303.73743, 81.77884 + 10 / 3600), "photometry": [_row(19.2)]},
    )
    actions = aggregate_event(
        [
            _rec(1, "GRB 261216B: SVOM/VT optical detection", "GRB 261216B"),
            _rec(2, "GRB 261216B: GOTO observations of AT 2026xyz", "GRB 261216B"),
        ],
        stub,
    )
    assert [c.id for c in actions.candidate_sources] == ["AT2026xyz"]


def _fxt_and_candidate(offset_arcsec: float, body: str, subject: str | None = None) -> Any:
    """EP251023a's 20-arcsec EP-FXT position, the afterglow GOTO25ixt's own position
    `offset_arcsec` north of it, and a third circular saying `body`."""
    stub = _Stub(
        c1={"localization": _loc(127.1368, 20.8634, 20 / 3600)},
        c2={
            "localization": _loc(127.1368, 20.8634 + offset_arcsec / 3600),
            "photometry": [_row(18.57)],
        },
    )
    return aggregate_event(
        [
            _rec(3, "EP251023a: Keck/LRIS spectroscopic redshift", "EP251023a", body),
            _rec(1, "EP251023a: Einstein Probe detection of an X-ray transient", "EP251023a"),
            _rec(2, subject or "EP251023a: GOTO observations of GOTO25ixt", "EP251023a"),
        ],
        stub,
        default_instrument_id=1,
    )


def test_a_named_counterpart_within_both_errors_places_the_event() -> None:
    """The optical afterglow 9.3 arcsec from a 20-arcsec EP-FXT position stayed a
    source of its own beside the event (GCN 42398)."""
    actions = _fxt_and_candidate(
        9.3, "We observed the optical afterglow GOTO25ixt of the X-ray transient EP251023a."
    )
    assert actions.source is not None and actions.source.id == "EP251023a"
    assert (actions.source.ra, actions.source.dec) == (127.1368, 20.8634 + 9.3 / 3600)
    assert actions.candidate_sources == ()
    assert [p.obj_id for p in actions.photometry] == ["EP251023a"]
    assert "GOTO25ixt" in actions.source_aliases


def test_a_named_counterpart_outside_both_errors_still_places_the_event() -> None:
    """Called the afterglow outright, the candidate is the event wherever the X-ray
    circle put it: those understate the offset (GCN 39754's fading counterpart lies
    83 arcsec from GCN 39752's 25-arcsec SVOM/MXT position)."""
    actions = _fxt_and_candidate(
        30.0, "We observed the optical afterglow GOTO25ixt of the X-ray transient EP251023a."
    )
    assert actions.candidate_sources == ()
    assert actions.source is not None and actions.source.dec == 20.8634 + 30.0 / 3600


def test_an_unnamed_candidate_inside_the_x_ray_error_stays_its_own_source() -> None:
    actions = _fxt_and_candidate(9.3, "We observed GOTO25ixt with Keck.")
    assert [c.id for c in actions.candidate_sources] == ["GOTO25ixt"]
    assert [p.obj_id for p in actions.photometry] == ["GOTO25ixt"]


def test_a_counterpart_cited_by_its_circular_is_named() -> None:
    """'the optical afterglow (Wortley et al., GCN 42387) of the X-ray transient
    EP251023a' (GCN 42398) names GOTO25ixt through the circular reporting it, which
    names no trigger and was left out."""
    actions = _fxt_and_candidate(
        9.3,
        "We observed the optical afterglow (Wortley et al., GCN 2) of the X-ray transient "
        "EP251023a (Wu et al., GCN 1).",
        subject="EP/WXT 01709247295: GOTO optical afterglow candidate GOTO25ixt.",
    )
    assert not any("left out" in c for c in actions.comments)
    assert actions.source is not None and actions.source.dec == 20.8634 + 9.3 / 3600
    assert actions.candidate_sources == ()
    assert "GOTO25ixt" in actions.source_aliases


def test_a_citation_of_two_candidates_names_neither() -> None:
    stub = _Stub(
        c1={"localization": _loc(127.1368, 20.8634, 20 / 3600)},
        c2={"localization": _loc(127.1368, 20.8634 + 9.3 / 3600), "photometry": [_row(18.57)]},
        c4={"localization": _loc(127.1368, 20.8634 - 9.3 / 3600), "photometry": [_row(19.0)]},
    )
    actions = aggregate_event(
        [
            _rec(
                3,
                "EP251023a: Keck/LRIS spectroscopy",
                "EP251023a",
                "We observed the optical afterglow (GCN 2; GCN 4) of EP251023a.",
            ),
            _rec(1, "EP251023a: Einstein Probe detection", "EP251023a"),
            _rec(2, "EP251023a: GOTO observations of GOTO25ixt", "EP251023a"),
            _rec(4, "EP251023a: ZTF observations of ZTF25aaaaaaa", "EP251023a"),
        ],
        stub,
        default_instrument_id=1,
    )
    assert sorted(c.id for c in actions.candidate_sources) == ["GOTO25ixt", "ZTF25aaaaaaa"]


def test_a_candidate_reported_at_the_events_position_folds_within_both_errors() -> None:
    """GCN 42386 places GRB 251022A at GOTO25iym; a 4.8-arcsec position for
    GOTO25iym 2.6 arcsec off is the same object, not a second source."""
    body = (
        "We detect a new optical source, GOTO25iym, with coordinates:\n"
        "RA,DEC (J2000) = 65.497023, -18.9195"
    )
    start = body.index("65.497023")

    def gathered(first_body: str) -> Any:
        stub = _Stub(
            c1={
                "localization": _loc(65.497023, -18.9195),
                "provenance": {"localization": Span(start=start, end=len(body), snippet="")},
            },
            c2={"localization": _loc(65.4968, -18.9188, 4.8 / 3600)},
        )
        return aggregate_event(
            [
                _rec(1, "GRB 251022A: GOTO optical observations", "GRB 251022A", first_body),
                _rec(2, "GRB 251022A: Swift-XRT observations of GOTO25iym", "GRB 251022A"),
            ],
            stub,
        )

    actions = gathered(body)
    assert actions.candidate_sources == ()
    assert actions.source is not None and actions.source.ra == 65.497023
    assert "GOTO25iym" in actions.source_aliases
    # Coordinates whose paragraph names no candidate place only the event.
    other = gathered(body.replace("GOTO25iym", "a source"))
    assert [c.id for c in other.candidate_sources] == ["GOTO25iym"]


def test_one_transient_listed_under_a_survey_and_a_tns_name_is_one_candidate() -> None:
    """GCN 42677 lists ZTF25aceekwp, GCN 42722 the same transient as AT 2025adhu,
    0.17 arcsec away; both became sources."""
    stub = _Stub(
        c1={"photometry": [_row(21.23, object_name="ZTF25aceekwp", ra=181.804049, dec=55.653636)]},
        c2={
            "photometry": [
                _row(21.4, mjd=61381.0, object_name="AT2025adhu", ra=181.8041, dec=55.6536),
                _row(21.7, mjd=61381.0, object_name="AT2025adie", ra=185.3958, dec=56.5862),
            ]
        },
    )
    actions = aggregate_event(
        [
            _rec(2, "LIGO/Virgo/KAGRA S251112cm: WFST follow-up", "S251112cm"),
            _rec(1, "LIGO/Virgo/KAGRA S251112cm: Candidates from ZTF", "S251112cm"),
        ],
        stub,
        default_instrument_id=1,
    )
    assert sorted(c.id for c in actions.candidate_sources) == ["AT2025adhu", "AT2025adie"]
    assert actions.candidate_aliases == (("ZTF25aceekwp", "AT2025adhu"),)
    assert sorted((p.obj_id, p.mag) for p in actions.photometry) == [
        ("AT2025adhu", 21.23),
        ("AT2025adhu", 21.4),
        ("AT2025adie", 21.7),
    ]


def _restart_gather(held: dict[str, Placement]) -> Any:
    """GRB 260310A's GBM box and AT2026fgk's VLA position: after a restart GCN
    44160's gather places the counterpart but not the burst."""
    stub = _Stub(
        c1={"localization": _loc(213.6, 78.7, 4.3)},
        c2={
            "localization": _loc(219.31726, 71.84176),
            "photometry": [_row(18.3)],
            "redshift": Redshift(redshift=0.153, redshift_measure="spectroscopic"),
        },
    )
    return aggregate_event(
        [
            _rec(2, "GRB 260310A / AT 2026fgk: radio detection with the VLA", "GRB 260310A"),
            _rec(1, "GRB 260310A: Fermi GBM Final Real-time Localization", "GRB 260310A"),
        ],
        stub,
        default_instrument_id=1,
        held=held.get,
    )


def test_a_candidate_on_the_source_skyportal_holds_for_the_event_is_the_event() -> None:
    actions = _restart_gather({"GRB260310A": Placement(219.3158, 71.8417, 10 / 3600)})
    assert actions.source is None
    assert actions.candidate_sources == ()
    assert [p.obj_id for p in actions.photometry] == ["GRB260310A"]
    assert actions.redshift == (0.153, None)
    assert "AT2026fgk" in actions.source_aliases


def test_a_candidate_with_a_source_of_its_own_is_not_folded_into_the_held_event() -> None:
    held = Placement(219.3158, 71.8417, 10 / 3600)
    actions = _restart_gather({"GRB260310A": held, "AT2026fgk": held})
    assert [c.id for c in actions.candidate_sources] == ["AT2026fgk"]


def test_a_candidate_away_from_the_held_event_stays_its_own_source() -> None:
    actions = _restart_gather({"GRB260310A": Placement(219.3158, 71.85, 10 / 3600)})
    assert [c.id for c in actions.candidate_sources] == ["AT2026fgk"]


# ---- which redshift the event gets ------------------------------------------


def test_a_redshift_a_gathered_circular_rules_out_is_not_used() -> None:
    """GCN 40024's spectrum "rules out an association ... ESO 340-26 at z = 0.018",
    however an earlier circular's extraction ranked that value."""
    stub = _Stub(
        c1={"redshift": Redshift(redshift=0.018, redshift_measure="spectroscopic")},
        c2={"redshift": Redshift(redshift=0.95, redshift_measure="photometric")},
    )
    actions = aggregate_event(
        [
            _rec(
                2,
                "GRB 250225B: VLT host galaxy observations",
                "GRB 250225B",
                "Our redshift measurement rules out an association between the object in "
                "the Legacy Survey and ESO 340-26 at z = 0.018.",
            ),
            _rec(1, "GRB 250225B: Swift detection of a burst", "GRB 250225B"),
        ],
        stub,
    )
    assert actions.redshift == (0.95, None)


def test_a_correction_announced_in_its_subject_beats_the_value_it_corrects() -> None:
    """GCN 41787 names no line beside its z = 1.88; GCN 40084 announced z ~ 2.627 from
    an absorption system. Of two announced spectroscopic values the newer one wins."""
    stub = _Stub(
        c40084={
            "redshift": Redshift(
                redshift=2.627, redshift_measure="spectroscopic", redshift_type="absorption"
            )
        },
        c41787={"redshift": Redshift(redshift=1.88, redshift_measure="spectroscopic")},
    )
    actions = aggregate_event(
        [
            _rec(41800, "GRB 250404A / EP250404a: optical observations", "GRB 250404A"),
            _rec(
                41787,
                "GRB 250404A / EP250404a: spectroscopic redshift at z = 1.88 "
                "(correction to GCN 40084)",
                "GRB 250404A",
            ),
            _rec(
                40084,
                "GRB 250404A / EP250404a: GMG spectroscopic redshift at z ~ 2.627",
                "GRB 250404A",
            ),
        ],
        stub,
    )
    assert actions.redshift == (1.88, None)


def test_a_photometric_redshift_in_a_subject_does_not_beat_a_spectrum() -> None:
    """GCN 42855 announces a COLIBRÍ photo-z; GCN 42871 a tentative spectroscopic one."""
    stub = _Stub(
        c42855={"redshift": Redshift(redshift=3.52, redshift_measure="photometric")},
        c42871={"redshift": Redshift(redshift=3.6, redshift_measure="spectroscopic")},
    )
    actions = aggregate_event(
        [
            _rec(42900, "GRB 251126A: optical observations", "GRB 251126A"),
            _rec(
                42871,
                "GRB 251126A: OHP/T193 optical observations and tentative spectroscopic redshift",
                "GRB 251126A",
            ),
            _rec(42855, "GRB 251126A: COLIBRÍ photometric redshift z = 3.5", "GRB 251126A"),
        ],
        stub,
    )
    assert actions.redshift == (3.6, None)


def test_a_later_rounding_of_the_same_redshift_does_not_replace_it() -> None:
    """GCN 39073 confirms GCN 39071's z = 2.151 as "z = 2.15"."""
    lines = {"redshift_measure": "spectroscopic", "redshift_type": "absorption"}
    stub = _Stub(
        c39071={"redshift": Redshift(redshift=2.151, **lines)},
        c39073={"redshift": Redshift(redshift=2.15, **lines)},
    )
    actions = aggregate_event(
        [
            _rec(39074, "GRB 250129A: LCO optical observations", "GRB 250129A"),
            _rec(39071, "GRB 250129A: VLT/X-shooter redshift of z = 2.151", "GRB 250129A"),
            _rec(
                39073,
                "GRB 250129A: NOT optical observations and redshift confirmation",
                "GRB 250129A",
            ),
        ],
        stub,
    )
    assert actions.redshift == (2.151, None)
