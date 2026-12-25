"""The consumer's memory of what it posted, across the circulars of a stream.

Regressions from the review of the Fritz cross-check fixes. Excerpts of the
real GCN circulars are copied verbatim, author lists and boilerplate trimmed;
GCN 46600 is a made-up follow-up, as the reviewer wrote it.
"""

from __future__ import annotations

from typing import Any

from circex.bot import remember_aliases, resolve_aliases
from circex.bot.poster import SkyPortalPoster
from circex.bot.skyportal_map import PhotometryPoint, SkyPortalActions, SourceUpsert
from circex.consume import process_circular, run
from circex.extract.protocol import Circular
from circex.extract.regex import RegexExtractor
from circex.schema import CircularExtraction, ExtractionMeta, Localization, PhotometryExt


def _rec(cid: int, event_id: str | None, subject: str, body: str) -> dict[str, Any]:
    return {"circularId": cid, "eventId": event_id, "subject": subject, "body": body}


class _Recorder(SkyPortalPoster):
    def __init__(self) -> None:
        super().__init__()
        self.plans: list[list[dict[str, Any]]] = []

    def post(self, actions: SkyPortalActions) -> list[dict[str, Any]]:
        plan = super().post(actions)
        self.plans.append(plan)
        return plan


def _requests(plan: list[dict[str, Any]]) -> list[tuple[str, str, str | None]]:
    """(method, path, the id a request writes to), position moves left out."""
    out = []
    for req in plan:
        payload = req["payload"]
        if req.get("optional"):
            continue
        # A POST names its object in the payload, a PATCH in its path.
        written = payload.get("id") or payload.get("obj_id") or req["path"].split("/")[2]
        out.append((req["method"], req["path"], written))
    return out


def _redshifts(plans: list[list[dict[str, Any]]]) -> list[tuple[str, float]]:
    return [
        (req["path"], req["payload"]["redshift"])
        for plan in plans
        for req in plan
        if req["method"] == "PATCH" and "redshift" in req["payload"]
    ]


# ---- EP261015a / SN 2026ahoa -----------------------------------------------

EP261015A = {
    45955: _rec(
        45955,
        "EP261015a",
        "EP261015a (WXT 11900947714): Possible optical counterpart from NOT and LCO",
        "We observed the field of the Einstein Probe fast X-ray transient EP261015a (WXT trigger "
        "11900947714) using the ALFOSC camera on the Nordic Optical Telescope (NOT). "
        "Observations consisted of a sequence of 3 x 300 s exposures in the SDSS r-band, and "
        "started on 2026-10-16 at 02:58:58 UT (13.72 hr after the EP/WXT trigger).\n\n"
        "After performing image subtraction against Dark Energy Survey stacked images, we "
        "identify a potential counterpart at coordinates (J2000):\n\n"
        "RA: 02:57:19.83\nDec: -13:21:17.3\n\n"
        "We measure a difference magnitude of r = 22.74 +/- 0.21 (AB) at a midtime of "
        "2026-10-16 03:06:55 UT (13.86 hr after the EP/WXT trigger), calibrated using nearby "
        "stars in the Pan-STARRS catalog and not corrected for Galactic extinction.",
    ),
    # The subject joins the SN to the event; no position of the SN's own.
    46131: _rec(
        46131,
        "EP261015a",
        "EP261015a/SN 2026ahoa: VLT/FORS2 discovery of a pre-peak type Ic-BL supernova at a "
        "tentative spectroscopic redshift z=0.31",
        "We observed the likely optical counterpart (Corcoran et al., GCN 45955) of EP261015a "
        "using the ESO VLT UT1 (Antu) equipped with the FORS2 instrument.\n\n"
        "A preliminary reduction of the spectrum reveals several very low signal-to-noise "
        "emission lines ([O II] doublet, [O III] doublet, Hbeta and Halpha) consistent with a "
        "redshift solution of z = 0.31.\n\n"
        "At this redshift, SN 2026ahoa has an absolute magnitude of M_r ~ -19.3, consistent "
        "with that seen in the GRB/FXT-SN population. These observations suggest that the "
        "identified optical counterpart is likely the afterglow of EP261015a.",
    ),
    46347: _rec(
        46347,
        "EP261015a",
        "EP261015a / SN 2026ahoa: ATCA radio upper limit",
        "We observed the field of the Einstein Probe fast X-ray transient EP261015a (associated "
        "with SN 2026ahoa, Martin-Carrillo et al., GCN 46131) with the Australia Telescope "
        "Compact Array (ATCA) starting on 2026-11-17 at 14:53 UT (~33.1 days post-trigger) at a "
        "central frequency of 8.5 GHz.\n\n"
        "No radio source is detected at the position of the optical counterpart (RA = "
        "02:57:19.83, Dec = -13:21:17.3, J2000; Corcoran et al., GCN 45955).",
    ),
    46600: _rec(
        46600,
        "EP261015a",
        "EP261015a / SN 2026ahoa: late-time NOT photometry",
        "We observed SN 2026ahoa, the counterpart of EP261015a (Corcoran et al., GCN 46131), at "
        "RA = 02:57:19.83, Dec = -13:21:17.3 with NOT/ALFOSC on 2026-12-01 03:00:00 UT. We "
        "measure r = 21.50 +/- 0.08 mag (AB).\n",
    ),
}


def test_an_event_slash_sn_subject_gives_the_sns_redshift_to_the_event() -> None:
    """GCN 46131's z = 0.31 went to AT2026ahoa, which had no position, and was lost."""
    poster = _Recorder()
    result = process_circular(
        EP261015A[46131],
        extractor=RegexExtractor(),
        poster=poster,
        fetch=EP261015A.get,
        group_ids=[1],
        default_instrument_id=4,
        seen={},
        known_ids={},
    )
    assert result.status == "posted"
    assert result.obj_id == "EP261015a"
    assert _redshifts(poster.plans) == [("/sources/EP261015a", 0.31)]
    assert {i for _, _, i in _requests(poster.plans[0])} == {"EP261015a"}


def test_a_candidate_folded_into_the_event_is_never_posted_on_its_own() -> None:
    """46347 folds AT2026ahoa into EP261015a by position; 46600's gather lacks the
    event's position, and the SN was posted again as a second object."""
    poster = _Recorder()
    results = run(
        iter([EP261015A[46347], EP261015A[46600]]),
        extractor=RegexExtractor(),
        poster=poster,
        fetch=EP261015A.get,
        group_ids=[1],
        default_instrument_id=4,
    )
    assert [r.obj_id for r in results] == ["EP261015a", "EP261015a"]
    follow_up = _requests(poster.plans[1])
    assert ("POST", "/sources", "AT2026ahoa") not in follow_up
    assert ("POST", "/photometry", "EP261015a") in follow_up
    assert {i for _, _, i in follow_up} == {"EP261015a"}


# ---- GRB 261205A: a redshift for a source an earlier circular placed --------

GRB261205A = {
    46412: _rec(
        46412,
        "GRB 261205A",
        "GRB 261205A: Fermi-LAT detection",
        "On December 5, 2026 Fermi-LAT detected high-energy emission from GRB 261205A, which was "
        "also detected by Fermi-GBM (trigger 818189848 / 261205790).\n\n"
        "The best LAT on-ground location is found to be\n\n"
        "RA, Dec = 98.59, -29.37 (degrees, J2000)\n\n"
        "with an error radius of 0.26 deg (90% containment, statistical error only).",
    ),
    46414: _rec(
        46414,
        "GRB 261205A",
        "GRB 261205A : Potential candidate from GRANDMA/LCO-CTIO 1m ",
        "We observed the field of GRB 261205A detected by FERM/GBM and FERMI/LAT (Gupta et. al, "
        "GCN 46412). The observations started with LCOGT node at Cerro Tololo Inter-American "
        "Observatory 1m telescope at 2026-12-06 06:33:33 UTC  about 11.6h post FERMI/GBM T0.\n\n"
        "We detect the optical counterpart of potential candiate (R.A.: 98.60707, Dec.: "
        "-29.54531) within a region centered on FERMI/LAT localization error box with LCO-CTIO "
        "1m telescope in sdssr and sdssg filters 19.8 and 21.55 respectively.",
    ),
    46415: _rec(
        46415,
        "GRB 261205A",
        "GRB 261205A : GRANDMA/LCO 1m optical afterglow identification",
        "We re-observed the field of GRB 261205A detected by FERMI/GBM and FERMI/LAT (Gupta et. "
        "al, GCN 46412). The observations started with LCOGT node at Siding Spring Observatory "
        "1m telescope at 2026-12-06 16:53:03 UTC  about 21.0 hour post FERMI/GBM T0.\n\n"
        "We detect the optical counterpart reported by GRANDMA/LCO (Simon et al., GCN 46414) and "
        "confirm its fast fading behavior with r = 20.85 +- 0.08 (about 1 magnitude drop "
        "compared to our first epoch) and red color g-r ~ 2 mag.",
    ),
    # Cites only the LAT circular (and 46414/46415 without "GCN"): its own
    # gather holds no position for a source.
    46419: _rec(
        46419,
        "GRB 261205A",
        "GRB 261205A: 10.4m GTC spectroscopic redshift (z = 4.322)",
        "We observed the optical afterglow of GRB 261205A detected by both Fermi (Gupta et al., "
        "GCN 46412) with the OSIRIS+ spectrograph on the 10.4m Gran Telescopio Canarias (La "
        "Palma, Spain), with the slit centred on the optical counterpart (Simon et al. 46414, "
        "46415).\n\n"
        "A preliminary analysis by means of a blind search of the combined 1-D spectrum gives "
        "z = 4.32 ± 0.01, from a cross-correlation of ultraviolet metal absorption lines (Si "
        "II, O I, C II, Si IV, C IV) at z = 4.322.",
    ),
}


def test_a_redshift_reaches_a_source_posted_earlier_in_the_run() -> None:
    """GCN 46419 was nothing-postable although GRB261205A was posted at 46415."""
    poster = _Recorder()
    results = run(
        iter(GRB261205A[c] for c in sorted(GRB261205A)),
        extractor=RegexExtractor(),
        poster=poster,
        fetch=GRB261205A.get,
        group_ids=[1],
        default_instrument_id=4,
    )
    by_id = {r.circular_id: r for r in results}
    assert by_id[46415].obj_id == "GRB261205A"
    assert by_id[46419].status == "posted"
    assert by_id[46419].obj_id == "GRB261205A"
    last = poster.plans[-1]
    assert ("POST", "/sources", "GRB261205A") not in _requests(last)  # nothing to place
    # The value the subject announces, "(z = 4.322)", not the body's first "z = 4.32".
    assert _redshifts([last]) == [("/sources/GRB261205A", 4.322)]


def test_a_redshift_reaches_a_source_skyportal_already_has() -> None:
    poster = _Recorder()
    result = process_circular(
        GRB261205A[46419],
        extractor=RegexExtractor(),
        poster=poster,
        fetch=GRB261205A.get,
        group_ids=[1],
        default_instrument_id=4,
        exists=lambda obj_id: obj_id == "GRB261205A",
    )
    assert result.status == "posted"
    assert _redshifts(poster.plans) == [("/sources/GRB261205A", 4.322)]


def test_without_a_source_anywhere_a_redshift_is_still_not_postable() -> None:
    result = process_circular(
        GRB261205A[46419],
        extractor=RegexExtractor(),
        poster=SkyPortalPoster(),
        fetch=GRB261205A.get,
        group_ids=[1],
        default_instrument_id=4,
        exists=lambda obj_id: False,
    )
    assert result.status == "nothing-postable"


# ---- EP261221a: the first id posted stays the id ----------------------------


def _event(aliases: tuple[str, ...]) -> SkyPortalActions:
    point = PhotometryPoint(
        obj_id=aliases[0],
        mjd=61395.8,
        filter="2massj",
        magsys="vega",
        instrument_id=1,
        mag=19.0,
        magerr=0.1,
        limiting_mag=19.0,
    )
    return SkyPortalActions(
        source=SourceUpsert(id=aliases[0], ra=33.95, dec=17.76),
        photometry=[point],
        redshift=None,
        comments=[],
        skipped_rows=0,
        source_aliases=aliases,
    )


def test_an_id_posted_earlier_in_the_run_beats_an_old_duplicate_on_skyportal() -> None:
    """Fritz holds GRB261221A, EP261221a and EP261221A. Circulars seeded on the EP
    name posted EP261221a; one gathering the GBM circular then asked SkyPortal,
    found GRB261221A first and split the event."""
    asked: list[str] = []

    def exists(obj_id: str) -> bool:
        asked.append(obj_id)
        return obj_id in {"GRB261221A", "EP261221a", "EP261221A"}

    known: dict[str, str] = {}
    remember_aliases(known, _event(("EP261221a",)))
    actions = resolve_aliases(_event(("GRB261221A", "EP261221a")), known=known, exists=exists)
    assert actions.source is not None and actions.source.id == "EP261221a"
    assert asked == []


def test_the_id_first_posted_wins_among_two_the_run_posted() -> None:
    known: dict[str, str] = {}
    remember_aliases(known, _event(("EP261221a",)))
    remember_aliases(known, _event(("GRB261221A",)))
    actions = resolve_aliases(_event(("GRB261221A", "EP261221a")), known=known)
    assert actions.source is not None and actions.source.id == "EP261221a"


# ---- stub-built streams ----------------------------------------------------


class _Stub:
    extractor_id = "stub"

    def __init__(self, by_id: dict[int, dict[str, Any]]) -> None:
        self._by_id = by_id

    def extract(self, circular: Circular) -> CircularExtraction:
        return CircularExtraction(
            circular_id=circular.circular_id,
            extraction_meta=ExtractionMeta(extractor="stub"),
            **self._by_id.get(circular.circular_id, {}),
        )


def _row(mag: float, mjd: float = 61380.0, **extra: Any) -> PhotometryExt:
    return PhotometryExt(filter="r", bandpass="sdssr", mag=mag, mag_error=0.1, obs_mjd=mjd, **extra)


def test_a_joint_note_on_two_bursts_never_merges_them_for_the_rest_of_the_run() -> None:
    """A cited "IPN triangulation of GRB 261219E and GRB 261219F" made the two one
    event; every later GRB 261219F circular was posted as GRB261219E."""
    records = {
        1: _rec(1, "GRB 261219E", "IPN triangulation of GRB 261219E and GRB 261219F", ""),
        2: _rec(2, "GRB 261219F", "GRB 261219F: optical afterglow detection", "IPN (GCN 1)"),
        3: _rec(3, "GRB 261219F", "GRB 261219F: NOT optical follow-up", "no citations"),
    }
    stub = _Stub(
        {
            2: {"localization": Localization(ra=100.0, dec=20.0), "photometry": [_row(19.0)]},
            3: {
                "localization": Localization(ra=100.0, dec=20.0),
                "photometry": [_row(20.0, mjd=61381.0)],
            },
        }
    )
    poster = _Recorder()
    results = run(
        iter([records[2], records[3]]),
        extractor=stub,
        poster=poster,
        fetch=records.get,
        group_ids=[1],
        default_instrument_id=1,
    )
    assert [r.obj_id for r in results] == ["GRB261219F", "GRB261219F"]
    ids = {i for plan in poster.plans for _, _, i in _requests(plan)}
    assert ids == {"GRB261219F"}


def test_a_row_naming_the_event_by_its_other_name_is_the_events() -> None:
    """'GRB 261221A / EP261221a', a row naming EP261221A: the point went to an id
    nothing created, and the whole circular was nothing-postable."""
    records = {1: _rec(1, "GRB 261221A", "GRB 261221A / EP261221a: optical afterglow", "")}
    stub = _Stub(
        {
            1: {
                "localization": Localization(ra=33.95208, dec=17.76347),
                "photometry": [_row(19.5, object_name="EP261221A")],
            }
        }
    )
    poster = _Recorder()
    result = process_circular(
        records[1],
        extractor=stub,
        poster=poster,
        fetch=records.get,
        group_ids=[1],
        default_instrument_id=1,
        seen={},
        known_ids={},
    )
    assert result.status == "posted"
    assert _requests(poster.plans[0]) == [
        ("POST", "/sources", "GRB261221A"),
        ("POST", "/photometry", "GRB261221A"),
    ]
