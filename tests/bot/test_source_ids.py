"""Tests for source ids, refined positions and re-keying (circex/bot/skyportal_map.py)."""

from __future__ import annotations

from circex.bot.skyportal_map import (
    PhotometryPoint,
    SkyPortalActions,
    SourceUpsert,
    rekey_actions,
    to_actions,
)
from circex.schema import (
    CircularExtraction,
    Event,
    ExtractionMeta,
    Localization,
    PhotometryExt,
)


def _meta() -> ExtractionMeta:
    return ExtractionMeta(extractor="test")


def test_a_row_led_by_its_survey_name_is_keyed_on_its_tns_name() -> None:
    extraction = CircularExtraction(
        circular_id=1,
        photometry=[
            PhotometryExt(
                object_name="GOTO26jjg",
                object_aliases=["AT 2026abfp"],
                ra=261.68,
                dec=2.05,
                filter="r",
                bandpass="sdssr",
                mag=20.5,
                mag_error=0.2,
                obs_mjd=61380.0,
            )
        ],
        extraction_meta=_meta(),
    )
    actions = to_actions(extraction, default_instrument_id=1)
    assert [c.id for c in actions.candidate_sources] == ["AT2026abfp"]
    assert [p.obj_id for p in actions.photometry] == ["AT2026abfp"]


def test_an_upper_cased_event_name_becomes_one_spelling() -> None:
    extraction = CircularExtraction(
        circular_id=46547,
        event=Event(event_name="EP261221A"),
        localization=Localization(ra=33.95, dec=17.76),
        extraction_meta=_meta(),
    )
    source = to_actions(extraction).source
    assert source is not None and source.id == "EP261221a"


def test_a_stated_counterpart_error_marks_the_source_refined() -> None:
    precise = CircularExtraction(
        circular_id=1,
        event=Event(event_name="GRB 230307A"),
        localization=Localization(ra=45.12, dec=-75.38, ra_dec_error=0.0003),
        extraction_meta=_meta(),
    )
    unstated = precise.model_copy(update={"localization": Localization(ra=45.12, dec=-75.38)})
    first = to_actions(precise).source
    second = to_actions(unstated).source
    assert first is not None and first.refined
    assert second is not None and not second.refined
    # The flag never reaches SkyPortal's payload.
    assert "refined" not in first.to_payload()


def test_rekeying_moves_the_event_and_its_points_but_not_candidates() -> None:
    def point(obj_id: str) -> PhotometryPoint:
        return PhotometryPoint(
            obj_id=obj_id,
            mjd=61395.8,
            filter="2massj",
            magsys="vega",
            instrument_id=1,
            mag=19.0,
            magerr=0.1,
            limiting_mag=19.0,
        )

    actions = SkyPortalActions(
        source=SourceUpsert(id="GRB261221A", ra=33.95, dec=17.76),
        photometry=[point("GRB261221A"), point("AT2026zzz")],
        redshift=(1.0, None),
        comments=["note"],
        skipped_rows=0,
        candidate_sources=(SourceUpsert(id="AT2026zzz", ra=1.0, dec=2.0),),
        source_aliases=("GRB261221A", "EP261221a"),
    )
    moved = rekey_actions(actions, "EP261221a")
    assert moved.source is not None and moved.source.id == "EP261221a"
    assert [p.obj_id for p in moved.photometry] == ["EP261221a", "AT2026zzz"]
    assert moved.source_aliases == ("EP261221a", "GRB261221A")
    assert moved.candidate_sources == actions.candidate_sources
    assert moved.redshift == actions.redshift and moved.comments == actions.comments
    assert rekey_actions(actions, "GRB261221A") is actions


def _row(**fields: object) -> PhotometryExt:
    base: dict[str, object] = {
        "filter": "g",
        "bandpass": "sdssg",
        "mag": 20.11,
        "mag_error": 0.12,
        "obs_mjd": 61380.0,
    }
    base.update(fields)
    return PhotometryExt.model_validate(base)


def test_a_placeholder_name_falls_back_to_the_rows_other_name() -> None:
    """GCN 46370's table, a second candidate with "-" in its IAU-name column."""
    extraction = CircularExtraction(
        circular_id=46370,
        photometry=[
            _row(object_name="-", object_aliases=["ZTF26accxyzq"], ra=321.4012, dec=24.9877)
        ],
        extraction_meta=_meta(),
    )
    actions = to_actions(extraction, default_instrument_id=1)
    assert [c.id for c in actions.candidate_sources] == ["ZTF26accxyzq"]
    assert [p.obj_id for p in actions.photometry] == ["ZTF26accxyzq"]


def test_a_placeholder_alone_makes_no_source() -> None:
    for name in ("-", "--", "N/A", "none"):
        extraction = CircularExtraction(
            circular_id=1,
            photometry=[_row(object_name=name, ra=321.4012, dec=24.9877)],
            extraction_meta=_meta(),
        )
        assert to_actions(extraction, default_instrument_id=1).candidate_sources == ()


def test_a_name_in_no_known_family_makes_no_source() -> None:
    """ "Source 1" of one circular's X-ray table is not an object every other
    circular's "Source 1" should land on."""
    extraction = CircularExtraction(
        circular_id=46166,
        photometry=[_row(object_name="Source 1", ra=6.2972, dec=-54.4603)],
        extraction_meta=_meta(),
    )
    assert to_actions(extraction, default_instrument_id=1).candidate_sources == ()
