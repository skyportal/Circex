"""Map a CircularExtraction to SkyPortal API writes.

Pure functions, no network. `to_actions()` returns a SkyPortalActions bundle —
a source upsert, photometry points, an optional redshift patch, and comments —
shaped as the dicts SkyPortal's REST API expects. The poster turns these into
HTTP calls (or prints them in dry-run). See docs/design_skyportal_bot.md.

Everything the ICARE work added feeds in here: obs_mjd -> mjd, bandpass ->
filter, telescope_canonical -> instrument_id, is_detection, redshift bounds ->
comment, provenance -> altdata.note.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Final

import structlog

from circex.bot.designations import (
    canonical_designation,
    designations_of_names,
    is_designation,
    is_gw_superevent,
    is_known_designation,
    is_neutrino,
    is_survey_name,
    is_tns,
)
from circex.extract.regex.mag_table import (
    infer_bandpass,
    infer_mag_system,
    normalize_filter,
)
from circex.extract.regex.radio import bandpass_for_frequency, to_ujy
from circex.schema import CircularExtraction, PhotometryExt

# mag_system (our enum) -> SkyPortal magsys (lowercase). STMag has no direct
# SkyPortal equivalent; map to the closest and flag it in a comment upstream.
log = structlog.get_logger(__name__)

_MAGSYS = {"AB": "ab", "Vega": "vega", "STMag": "ab"}


# A position whose stated uncertainty is coarser than this describes a region,
# not a transient. An IPN error-box centre is somewhere to put a localization,
# never somewhere to put a source.
MAX_SOURCE_POSITION_ERROR_DEG = 0.02

# A position at least this good is a counterpart's own astrometry. Optical and
# near-infrared positions are good to an arcsecond or better; the best X-ray
# positions (Swift/XRT, EP-FXT, SVOM/MXT) are several arcseconds to an
# arcminute. A source sitting at a position this good is on its counterpart and
# is moved only onto a better one of the same object; one placed at a coarser
# X-ray position sits on no counterpart (see aggregate.gate_position_moves).
OPTICAL_GRADE_ERROR_DEG = 2.0 / 3600

# A decimal number as written, not part of a sexagesimal "12:34:56.7" value.
_DECIMAL_NUMBER: Final = re.compile(r"(?<![\d.:])[-+]?(\d+)\.(\d+)(?![\d.:])")


def position_error_deg(extraction: CircularExtraction) -> float | None:
    """Stated semi-major uncertainty on the position [deg], if the circular gives one."""
    loc = extraction.localization
    error = loc.ra_dec_error if loc is not None else None
    if isinstance(error, list):
        error = next((e for e in error if isinstance(e, int | float)), None)
    return float(error) if isinstance(error, int | float) and error > 0 else None


def coordinate_quantum_deg(ra: float, dec: float, snippet: str | None) -> float:
    """How far a position can be off from the decimals it is written with [deg].

    "RA = 3.97 deg, Dec = -38.83 deg" places a source no better than half a unit
    of the last decimal, 0.005 deg or 18 arcsec, whatever error is quoted beside
    it. Only a coordinate written in decimal degrees in `snippet` counts: one
    converted from sexagesimal carries the precision of its seconds, and
    without the text there is no telling how many decimals were written.
    """
    if not snippet:
        return 0.0

    def quantum(value: float) -> float | None:
        for match in _DECIMAL_NUMBER.finditer(snippet):
            written = float(f"{match.group(1)}.{match.group(2)}")
            if abs(written - abs(value)) < 1e-9:
                return 0.5 * 10.0 ** -len(match.group(2))
        return None

    out = 0.0
    if (ra_quantum := quantum(ra)) is not None:
        # A step in right ascension is shorter on the sky away from the equator.
        out = max(out, ra_quantum * math.cos(math.radians(dec)))
    if (dec_quantum := quantum(dec)) is not None:
        out = max(out, dec_quantum)
    return out


def effective_position_error_deg(extraction: CircularExtraction) -> float | None:
    """The stated error, or the rounding of the written coordinates if that is coarser.

    None when the circular states no error: what an unstated error means
    depends on what the position is of, which only the aggregate can judge.
    """
    loc = extraction.localization
    stated = position_error_deg(extraction)
    if loc is None or loc.ra is None or loc.dec is None or stated is None:
        return None
    span = extraction.provenance.get("localization")
    return max(stated, coordinate_quantum_deg(loc.ra, loc.dec, span.snippet if span else None))


def _obj_name(extraction: CircularExtraction) -> str | None:
    """The event name the source is keyed on, as the extraction states it.

    Prefers an AT/optical designation over a bare GRB/GW trigger when the
    extraction carries a list (the optical name is what SkyPortal keys on).
    """
    if extraction.event is None or extraction.event.event_name is None:
        return None
    name = extraction.event.event_name
    names = [n for n in (name if isinstance(name, list) else [name]) if is_designation(n)]
    optical = [n for n in names if re.match(r"(?i)^(AT|SN)\s?\d", n)]
    return optical[0] if optical else (names[0] if names else None)


def _obj_id(extraction: CircularExtraction) -> str | None:
    """SkyPortal source id from the event name. None if unnamed."""
    return _as_source_id(_obj_name(extraction))


def _names_gw_superevent(name: str | None) -> bool:
    """Whether a stated event name ("LIGO/Virgo/KAGRA S250818k") is a GW candidate's."""
    found = designations_of_names([name]) if name else []
    return bool(found) and all(is_gw_superevent(d) for d in found)


def _names_neutrino(name: str | None) -> bool:
    """Whether a stated event name ("IceCube-250506A") is a neutrino alert's."""
    found = designations_of_names([name]) if name else []
    return bool(found) and all(is_neutrino(d) for d in found)


def _as_source_id(name: str | None) -> str | None:
    """A designation as SkyPortal keys it: "AT 2026abfp" -> "AT2026abfp".

    SkyPortal matches ids case-sensitively, so the spelling is canonical too:
    "EP261221A" -> "EP261221a", "SN 2026alij" -> "AT2026alij". Otherwise one
    transient becomes as many objects as there are spellings of its name.
    """
    if not name or not is_designation(name):
        # "-", "N/A", "none": a placeholder for a missing name, not a name.
        return None
    return canonical_designation(name) or None


def _row_obj_id(row: PhotometryExt) -> str | None:
    """The object a photometry row names, preferring its IAU name to a survey's.

    A candidate table may lead with the survey name ("GOTO26jjg") and give the
    TNS one as an alias; the TNS name is the one the rest of the event's
    circulars use, so it is the one the row's measurement belongs under. When
    the name cell holds a placeholder ("-" for a candidate not yet on TNS), the
    row's other name is the object's.
    """
    own = _as_source_id(row.object_name)
    if own is not None and not is_survey_name(own):
        return own
    aliases = [d for a in row.object_aliases if (d := _as_source_id(a)) is not None]
    tns = {d for d in aliases if is_tns(d)}
    if len(tns) == 1:
        return tns.pop()
    if own is not None:
        return own
    known = [d for d in aliases if is_known_designation(d)]
    fallback = known or aliases
    return fallback[0] if fallback else None


@dataclass(frozen=True)
class SourceUpsert:
    """`POST /api/sources` payload."""

    id: str
    ra: float | None
    dec: float | None
    group_ids: list[int] = field(default_factory=list)
    # Move an existing source here, since an upsert never changes a stored
    # position. Set for a counterpart's own astrometry, good to within
    # OPTICAL_GRADE_ERROR_DEG. The consumer sets or clears it by where the
    # source already sits (see aggregate.gate_position_moves): only a strictly
    # better position that agrees with the one in place moves it.
    refined: bool = False
    # How far off the position may be [deg]: the stated error, or the rounding
    # of the written coordinates if coarser, or a stand-in for an unstated one.
    # None when unknown. Sent as SkyPortal's ra_err/dec_err with the position,
    # so a later run, or one after a restart, knows how good the stored one is.
    position_error: float | None = None
    # Whether a circular stated that error, rather than it standing in for one.
    error_stated: bool = False
    # SkyPortal already holds the source. Its upsert then sends no position:
    # SkyPortal keeps the stored one but re-indexes the object's healpix to
    # whatever ra/dec is posted, so a different one would misfile it. A move
    # goes by the PATCH `refined` asks for.
    exists: bool = False
    # (ra, dec, error [deg]) of each position the other gathered circulars give
    # for the object, so the consumer can tell whether they side with where it
    # already sits when this position disagrees with it. Never sent.
    witnesses: tuple[tuple[float, float, float], ...] = ()

    def position_payload(self) -> dict[str, Any]:
        """The position fields, with the error as SkyPortal's ra_err/dec_err [deg]."""
        out: dict[str, Any] = {}
        if self.ra is not None:
            out["ra"] = self.ra
        if self.dec is not None:
            out["dec"] = self.dec
        if self.position_error is not None and out:
            out["ra_err"] = self.position_error
            out["dec_err"] = self.position_error
        return out

    def to_payload(self) -> dict[str, Any]:
        out: dict[str, Any] = {"id": self.id}
        if not self.exists:
            out.update(self.position_payload())
        if self.group_ids:
            out["group_ids"] = self.group_ids
        return out


@dataclass(frozen=True)
class PhotometryPoint:
    """`POST /api/photometry` payload for one row."""

    obj_id: str
    mjd: float
    filter: str
    magsys: str
    instrument_id: int | None
    mag: float | None
    magerr: float | None
    limiting_mag: float | None
    altdata: dict[str, Any] = field(default_factory=dict)
    # Flux space, for radio rows. `flux` is null for a non-detection, where
    # SkyPortal derives the limiting magnitude from fluxerr and the sigma level.
    flux: float | None = None
    fluxerr: float | None = None
    zp: float | None = None

    @property
    def is_flux_space(self) -> bool:
        return self.zp is not None

    def to_payload(self) -> dict[str, Any]:
        if self.is_flux_space:
            out: dict[str, Any] = {
                "obj_id": self.obj_id,
                "mjd": self.mjd,
                "filter": self.filter,
                "magsys": self.magsys,
                "flux": self.flux,
                "fluxerr": self.fluxerr,
                "zp": self.zp,
            }
            if self.instrument_id is not None:
                out["instrument_id"] = self.instrument_id
            if self.altdata:
                out["altdata"] = self.altdata
            return out
        out = {
            "obj_id": self.obj_id,
            "mjd": self.mjd,
            "filter": self.filter,
            "magsys": self.magsys,
            "mag": self.mag,
            "magerr": self.magerr,
            "limiting_mag": self.limiting_mag,
        }
        if self.instrument_id is not None:
            out["instrument_id"] = self.instrument_id
        if self.altdata:
            out["altdata"] = self.altdata
        return out


@dataclass(frozen=True)
class SkyPortalActions:
    """Everything to post for one circular."""

    source: SourceUpsert | None
    photometry: list[PhotometryPoint]
    redshift: tuple[float, float | None] | None  # (z, z_err)
    comments: list[str]
    skipped_rows: int  # photometry rows we could not post (no mjd/filter)
    # Why each was dropped, so a reader can tell a thin light curve from lost data.
    skipped_reasons: tuple[str, ...] = ()
    # A circular announcing several counterpart candidates gives each its own
    # designation and position, so each becomes a source in its own right rather
    # than collapsing onto the event's.
    candidate_sources: tuple[SourceUpsert, ...] = ()
    # Every id the event goes by (canonical first, then in alias_priority order),
    # e.g. ("GRB261221A", "EP261221a"). The consumer posts to whichever already
    # exists so that one event never ends up as two sources.
    source_aliases: tuple[str, ...] = ()
    # (name, candidate id): another name of a candidate written as that id, for
    # a transient two circulars list under different names at one position
    # (GCN 42677's ZTF25aceekwp, GCN 42722's AT 2025adhu). The consumer writes
    # the candidate under the name SkyPortal already holds it by.
    candidate_aliases: tuple[tuple[str, str], ...] = ()
    # (candidate id, z, z_err): a redshift measured for a counterpart candidate
    # belongs to that candidate, not to the trigger it may or may not be.
    candidate_redshifts: tuple[tuple[str, float, float | None], ...] = ()
    # Ids known to exist on SkyPortal already (posted earlier in the run, or
    # found there) that photometry and redshifts may be written to although
    # these actions create no source for them: a follow-up redshift needs no
    # position, and its source was placed by an earlier circular.
    existing_targets: tuple[str, ...] = ()
    # Candidates with no position here that the circulars tie to the event as
    # its counterpart (named with it in a subject, or called its afterglow),
    # when there is no event source here to fold them into. Their points and
    # redshift stay under their own ids; the consumer writes them to the
    # event's source if SkyPortal has it and has no source of theirs.
    event_counterparts: tuple[str, ...] = ()
    # (circular id, candidate id): circulars about the event whose body names
    # one candidate only, when there is no event source here. The consumer
    # writes their event points to that candidate when the event has no source
    # on SkyPortal either and the candidate does.
    sole_candidates: tuple[tuple[int, str], ...] = ()
    # The extractions these actions were built from. Callers that need fields with
    # no place in the SkyPortal write bundle (event designations, classification)
    # would otherwise have to run the extractor a second time.
    extractions: tuple[CircularExtraction, ...] = ()
    # Ids whose photometry, posted from earlier circulars, a retraction among
    # these circulars withdraws: the event's when its trigger or counterpart is
    # withdrawn, a candidate's when that candidate is. Set whether or not any
    # source is written here, so a consumer can flag those points.
    retracted_ids: tuple[str, ...] = ()
    # Candidates a circular among these declares not the event's counterpart
    # or disowns (an AGN, a "no candidates" list). The consumer never writes
    # them, their points or their redshift under the event's id, whatever an
    # earlier circular folded into the event: GCN 42470 folds GOTO25jgl/
    # AT2025absf into GRB 251026B, and GCN 42519 finds it a Type Ia supernova
    # "not the optical counterpart", whose z ~ 0.044 is not the burst's.
    unrelated_candidates: tuple[str, ...] = ()


def _provenance_note(extraction: CircularExtraction, path: str) -> str | None:
    span = extraction.provenance.get(path)
    return f'{path}: "{span.snippet}"' if span is not None else None


def to_actions(
    extraction: CircularExtraction,
    *,
    instrument_map: dict[str, int] | None = None,
    bandpass_instrument_map: dict[str, int] | None = None,
    default_instrument_id: int | None = None,
    group_ids: list[int] | None = None,
) -> SkyPortalActions:
    """Build the SkyPortal write bundle for one extraction.

    `bandpass_instrument_map` maps a bandpass -> SkyPortal instrument_id and
    is tried first: a bandpass names one instrument exactly, where a telescope
    may carry several (EP has both WXT and FXT), and the radio and X-ray rows
    carry a bandpass but no telescope.
    `instrument_map` maps `telescope_canonical` -> SkyPortal instrument_id
    (ICARE's table). `default_instrument_id` is the generic GCN instrument used
    when a telescope isn't in the map (matching ICARE's fall-back). SkyPortal's
    photometry endpoint REQUIRES an instrument_id, so a row that resolves to
    neither a mapped nor a default id cannot be posted — it becomes a comment.
    """
    group_ids = group_ids or []
    obj_id = _obj_id(extraction)
    part = record_actions(
        extraction,
        obj_id,
        instrument_map=instrument_map,
        bandpass_instrument_map=bandpass_instrument_map,
        default_instrument_id=default_instrument_id,
        group_ids=group_ids,
    )
    loc = extraction.localization
    ra = loc.ra if loc is not None else None
    dec = loc.dec if loc is not None else None

    # A NEW SkyPortal source requires ra/dec. A follow-up circular usually has no
    # position (it lives in the discovery circular), so guard against emitting a
    # positionless source-create that SkyPortal would reject with a 400.
    source: SourceUpsert | None = None
    comments: list[str] = []
    error_deg = position_error_deg(extraction)
    if extraction.retraction:
        comments.append(
            "This circular withdraws the trigger; no source created and no photometry posted."
        )
    elif error_deg is not None and error_deg > MAX_SOURCE_POSITION_ERROR_DEG:
        # A region, not a counterpart; it still localizes the event.
        comments.append(
            f"Position is an error region ({error_deg:.3f} deg), not a counterpart; "
            f"no source created."
        )
    elif obj_id is not None and _names_gw_superevent(_obj_name(extraction)):
        # Coordinates in a GW circular are a pointing, a field or a candidate,
        # never the sky map's event itself (see aggregate_event).
        comments.append(
            f"{obj_id} is a gravitational-wave candidate, localized by a sky map; "
            f"no source created at this circular's coordinates."
        )
    elif obj_id is not None and _names_neutrino(_obj_name(extraction)):
        # Nor is a neutrino alert's region a point (see aggregate_event).
        comments.append(
            f"{obj_id} is a neutrino alert, localized to a region; "
            f"no source created at this circular's coordinates."
        )
    elif obj_id is not None and ra is not None and dec is not None:
        # Only a counterpart-grade position may move an existing source; a
        # stated 10-arcsec X-ray error would otherwise pull it off its optical
        # counterpart.
        effective = effective_position_error_deg(extraction)
        source = SourceUpsert(
            id=obj_id,
            ra=ra,
            dec=dec,
            group_ids=group_ids,
            refined=effective is not None and effective <= OPTICAL_GRADE_ERROR_DEG,
            position_error=effective,
            error_stated=effective is not None,
        )
    elif obj_id is not None:
        comments.append(
            f"Source {obj_id} not created: no RA/Dec in this circular "
            f"(position comes from the discovery circular)."
        )
    return replace(part, source=source, comments=comments + part.comments)


def record_actions(
    extraction: CircularExtraction,
    obj_id: str | None,
    *,
    instrument_map: dict[str, int] | None = None,
    bandpass_instrument_map: dict[str, int] | None = None,
    default_instrument_id: int | None = None,
    group_ids: list[int] | None = None,
) -> SkyPortalActions:
    """Everything one circular contributes except the event's own source.

    Rows that name no object are posted under `obj_id`; rows that do name one
    go under that object, and those carrying a position also make it a
    candidate source. The event aggregate calls this per circular with the
    object the circular is about, which is not always the event itself.
    """
    instrument_map = instrument_map or {}
    bandpass_instrument_map = bandpass_instrument_map or {}
    group_ids = group_ids or []

    photometry: list[PhotometryPoint] = []
    comments: list[str] = []
    dropped: list[str] = ["retraction"] if extraction.retraction else []
    rows = [] if extraction.retraction else extraction.photometry

    # One source per candidate the circular tabulates, keyed on its designation.
    # Only a row carrying its own position can become a source: without one
    # SkyPortal has nothing to create. Only a name in a known designation family
    # makes one: "Source 1" or "S1" from one circular's table would otherwise
    # become an object that every other circular's "Source 1" lands on.
    candidates: dict[str, SourceUpsert] = {}
    for row in rows:
        cid = _row_obj_id(row)
        if cid is None or not is_known_designation(cid):
            continue
        if row.ra is None or row.dec is None or cid in candidates:
            continue
        candidates[cid] = SourceUpsert(id=cid, ra=row.ra, dec=row.dec, group_ids=group_ids)

    for idx, row in enumerate(rows):
        point = _row_to_point(
            extraction,
            _row_obj_id(row) or obj_id,
            idx,
            row,
            instrument_map,
            bandpass_instrument_map,
            default_instrument_id,
            dropped,
        )
        if point is not None:
            photometry.append(point)

    # Redshift: scalar only. Bounds (in notes) become a comment, not a value.
    redshift: tuple[float, float | None] | None = None
    if extraction.redshift is not None and extraction.redshift.redshift is not None:
        err = extraction.redshift.redshift_error
        z_err = err if isinstance(err, float) else None
        redshift = (extraction.redshift.redshift, z_err)
        if (note := _provenance_note(extraction, "redshift")) is not None:
            comments.append(f"Redshift z={extraction.redshift.redshift} from {note}")

    # Bound redshifts and other extractor notes -> comment.
    for note in extraction.extraction_meta.notes:
        comments.append(f"Note (not posted as a value): {note}")

    if dropped:
        detail = ", ".join(f"{n}x {reason}" for reason, n in sorted(Counter(dropped).items()))
        comments.append(
            f"{len(dropped)} photometry row(s) could not be posted ({detail}); "
            f"kept in the extraction only."
        )

    return SkyPortalActions(
        source=None,
        candidate_sources=tuple(candidates.values()),
        photometry=photometry,
        redshift=redshift,
        comments=comments,
        skipped_rows=len(dropped),
        skipped_reasons=tuple(dropped),
        extractions=(extraction,),
    )


def rekey_actions(actions: SkyPortalActions, new_id: str) -> SkyPortalActions:
    """The same actions written under another of the event's ids.

    Moves the event source, every point posted under its old id, the event's
    place among the retracted ids and, through the source, the redshift patch
    and the comments. Candidates keep their own.
    """
    old_id = actions.source.id if actions.source is not None else None
    if old_id is None and actions.source_aliases:
        old_id = actions.source_aliases[0]
    if old_id is None or old_id == new_id:
        return actions
    return replace(
        actions,
        source=replace(actions.source, id=new_id) if actions.source is not None else None,
        photometry=[
            replace(point, obj_id=new_id) if point.obj_id == old_id else point
            for point in actions.photometry
        ],
        source_aliases=(new_id, *(a for a in actions.source_aliases if a != new_id)),
        retracted_ids=remap_ids(actions.retracted_ids, {old_id: new_id}),
    )


def remap_ids(ids: tuple[str, ...], remap: Mapping[str, str]) -> tuple[str, ...]:
    """`ids` with each remapped id replaced, once each, in order."""
    out: list[str] = []
    for obj_id in ids:
        target = remap.get(obj_id, obj_id)
        if target not in out:
            out.append(target)
    return tuple(out)


# A wide filter only means something alongside its telescope: GOTO's L has a
# SkyPortal bandpass of its own, and the same letter from anywhere else does
# not, so the pair is what maps rather than the filter alone.
# A bare letter means different things at different telescopes, so these are
# keyed by both. Left out deliberately: lower-case c is ATLAS cyan but turns up
# mostly in Swift circulars meaning something else, DDOTI's w is its own clear
# filter rather than Pan-STARRS's, and MeerLICHT's q has no curve in sncosmo.
_TELESCOPE_BANDPASS: Final[dict[tuple[str, str], tuple[str, str]]] = {
    ("goto", "L"): ("gotol", "ab"),
    ("atlas", "o"): ("atlaso", "ab"),
    ("atlas", "c"): ("atlasc", "ab"),
    ("pan-starrs", "w"): ("ps1::w", "ab"),
    ("panstarrs", "w"): ("ps1::w", "ab"),
    ("pan-starrs1", "w"): ("ps1::w", "ab"),
    # UVOT's optical bands are its own, not Bessell's or Sloan's: without this
    # its u would be read as sdssu, a different curve and a different system.
    ("uvot", "v"): ("uvot::v", "vega"),
    ("uvot", "b"): ("uvot::b", "vega"),
    ("uvot", "u"): ("uvot::u", "vega"),
}


def _effective_band(row: PhotometryExt) -> tuple[str | None, str]:
    """Canonical (bandpass, magsys) for a row.

    The deterministic filter crosswalk is authoritative for the band of a
    recognized filter and OVERRIDES the extractor's — an LLM may mislabel it
    (e.g. Mistral tagging Cousins "Rc" as sdssr when it is bessellr). The system
    is the row's, which `apply_text_guards` has held to the circular's text.
    """
    if row.energy_band_kev is not None:
        return row.bandpass, "ab"
    if row.frequency_ghz is not None:
        return (row.bandpass or bandpass_for_frequency(row.frequency_ghz)), "ab"
    base = normalize_filter(row.filter) if row.filter else None
    telescope = (row.telescope_canonical or row.telescope or "").strip().lower()
    # The instrument is the sharper key where a row names one: Swift/UVOT
    # canonicalizes to "Swift", which is too broad to hang a band on.
    instrument = (row.instrument_canonical or row.instrument or "").strip().lower()
    if base:
        for source in (instrument, telescope):
            if source and (pair := _TELESCOPE_BANDPASS.get((source, base))) is not None:
                return pair
    band = infer_bandpass(base) if base else None
    if band is not None:
        system = row.mag_system or (infer_mag_system(base) if base else None)
        return band, _MAGSYS.get(system or "", "ab")
    return row.bandpass, _MAGSYS.get(row.mag_system or "", "ab")


def _flag_epoch_uncertainty(altdata: dict[str, Any], row: PhotometryExt) -> None:
    """Carry a stated uncertainty on the epoch, so a date-only point says so.

    SkyPortal's photometry has no field for it, and without one a point put at
    midday of a date reads as an observation timed to the second.
    """
    if row.obs_mjd_error is not None:
        altdata["obs_mjd_error_days"] = row.obs_mjd_error


def _row_to_point(
    extraction: CircularExtraction,
    obj_id: str | None,
    idx: int,
    row: PhotometryExt,
    instrument_map: dict[str, int],
    bandpass_instrument_map: dict[str, int],
    default_instrument_id: int | None,
    dropped: list[str],
) -> PhotometryPoint | None:
    """One photometry row -> a SkyPortal point, or None if unpostable.

    A row needs an obj_id, an obs_mjd, a resolvable bandpass, AND an
    instrument_id (mapped, or the generic default) — SkyPortal requires all of
    these. Otherwise it cannot be posted.
    """
    band, magsys = _effective_band(row)
    # A bandpass names one instrument exactly; a telescope may carry several.
    mapped = bandpass_instrument_map.get(band) if band else None
    if mapped is None and row.telescope_canonical:
        mapped = instrument_map.get(row.telescope_canonical)
    instrument_id = mapped if mapped is not None else default_instrument_id
    if row.energy_band_kev is not None:
        return _xray_row_to_point(
            extraction, obj_id, idx, row, band, instrument_id, mapped is None, dropped
        )
    if row.frequency_ghz is not None:
        return _radio_row_to_point(
            extraction, obj_id, idx, row, band, instrument_id, mapped is None, dropped
        )
    if obj_id is None or row.obs_mjd is None or band is None or instrument_id is None:
        # Name the reason: a filter with no bandpass is a crosswalk gap and the
        # row is lost silently otherwise, which reads as a thin light curve
        # rather than as missing data.
        reason = (
            "no bandpass"
            if band is None
            else "no obs_mjd"
            if row.obs_mjd is None
            else "no obj_id"
            if obj_id is None
            else "no instrument_id"
        )
        log.info(
            "photometry_row_dropped",
            circular_id=extraction.circular_id,
            reason=reason,
            filter=row.filter,
            telescope=row.telescope,
        )
        dropped.append(reason)
        return None

    if row.mag is not None and row.mag_error is None:
        # SkyPortal rejects a magnitude without its error, and the circular with it.
        log.info(
            "photometry_row_dropped",
            circular_id=extraction.circular_id,
            reason="no mag error",
            filter=row.filter,
            telescope=row.telescope,
        )
        dropped.append("no mag error")
        return None

    # SkyPortal's photometry endpoint REQUIRES a non-null limiting_mag for
    # mag-space points. Circulars often report a detection with no explicit
    # per-point limit, so fall back to the detection mag itself — a conservative,
    # truthful depth floor (the field was seen at least this faint) — and flag it.
    limiting_mag = row.limiting_mag
    limit_assumed = False
    if limiting_mag is None:
        if row.mag is None:
            # Neither a detection nor a stated limit — nothing to post.
            log.info(
                "photometry_row_dropped",
                circular_id=extraction.circular_id,
                reason="no mag or limit",
                filter=row.filter,
                telescope=row.telescope,
            )
            dropped.append("no mag or limit")
            return None
        limiting_mag = row.mag
        limit_assumed = True

    altdata: dict[str, Any] = {}
    if (note := _provenance_note(extraction, f"photometry[{idx}]")) is not None:
        altdata["note"] = note
    altdata["circex_circular_id"] = extraction.circular_id
    if mapped is None:
        # Fell back to the generic instrument; record what we actually saw.
        altdata["instrument_fallback"] = True
        if row.telescope:
            altdata["telescope_as_written"] = row.telescope
    if limit_assumed:
        altdata["limiting_mag_assumed"] = True
    _flag_epoch_uncertainty(altdata, row)
    return PhotometryPoint(
        obj_id=obj_id,
        mjd=row.obs_mjd,
        filter=band,
        magsys=magsys,
        instrument_id=instrument_id,
        mag=row.mag,
        magerr=row.mag_error,
        limiting_mag=limiting_mag,
        altdata=altdata,
    )


# AB zeropoint for a flux density in microjanskys: m = -2.5 log10(f_uJy) + 23.9.
_UJY_AB_ZP = 23.9

# Roughly half of radio detections quote no uncertainty, and in the archive every
# one of those is written as "~0.4 mJy" — an approximate quick-look value. Rather
# than drop them, assume this fraction of the flux, which is the right order for
# cm-wave absolute flux calibration. Rows carrying it are flagged in altdata so a
# consumer can tell an assumed error from a reported one.
ASSUMED_FLUX_ERROR_FRACTION = 0.2


def _radio_row_to_point(
    extraction: CircularExtraction,
    obj_id: str | None,
    idx: int,
    row: PhotometryExt,
    band: str | None,
    instrument_id: int | None,
    instrument_fallback: bool,
    dropped: list[str],
) -> PhotometryPoint | None:
    """A radio row as a flux-space point, or None if unpostable.

    SkyPortal requires a non-null fluxerr, so a detection quoted without an
    uncertainty cannot be posted; inventing one would be worse than dropping it.
    """

    def drop(reason: str) -> PhotometryPoint | None:
        log.info(
            "photometry_row_dropped",
            circular_id=extraction.circular_id,
            reason=reason,
            frequency_ghz=row.frequency_ghz,
            telescope=row.telescope,
        )
        dropped.append(reason)
        return None

    unit = row.flux_density_unit
    if obj_id is None:
        return drop("no obj_id")
    if row.obs_mjd is None:
        return drop("no obs_mjd")
    if band is None:
        return drop("no bandpass")
    if instrument_id is None:
        return drop("no instrument_id")
    if unit is None:
        return drop("no flux unit")

    flux: float | None = None
    error_assumed = False
    if row.flux_density is not None:
        flux = to_ujy(row.flux_density, unit)
        if row.flux_density_error is not None:
            fluxerr = to_ujy(row.flux_density_error, unit)
        else:
            fluxerr = abs(flux) * ASSUMED_FLUX_ERROR_FRACTION
            error_assumed = True
            if fluxerr == 0.0:
                return drop("zero flux with no uncertainty")
    elif row.limiting_flux_density is not None:
        sigma = row.limiting_mag_sigma or 3.0
        fluxerr = to_ujy(row.limiting_flux_density, unit) / sigma
    else:
        return drop("no flux density")

    altdata: dict[str, Any] = {"circex_circular_id": extraction.circular_id}
    if (note := _provenance_note(extraction, f"photometry[{idx}]")) is not None:
        altdata["note"] = note
    altdata["frequency_ghz"] = row.frequency_ghz
    if error_assumed:
        altdata["flux_density_error_assumed"] = True
        altdata["flux_density_error_fraction"] = ASSUMED_FLUX_ERROR_FRACTION
    if row.limiting_flux_density is not None:
        altdata["limiting_flux_density_sigma"] = row.limiting_mag_sigma or 3.0
    if instrument_fallback:
        altdata["instrument_fallback"] = True
        if row.telescope:
            altdata["telescope_as_written"] = row.telescope
    _flag_epoch_uncertainty(altdata, row)
    return PhotometryPoint(
        obj_id=obj_id,
        mjd=row.obs_mjd,
        filter=band,
        magsys="ab",
        instrument_id=instrument_id,
        mag=None,
        magerr=None,
        limiting_mag=None,
        flux=flux,
        fluxerr=fluxerr,
        zp=_UJY_AB_ZP,
        altdata=altdata,
    )


# Planck's constant in keV s, for converting an energy band to a frequency width.
_PLANCK_KEV_S = 4.135667696e-18
# 1 microjansky in erg cm^-2 s^-1 Hz^-1.
_UJY_CGS = 1.0e-29


def energy_flux_to_ujy(flux: float, band_kev: list[float]) -> float | None:
    """Band-integrated energy flux to a band-averaged flux density in microjansky.

    Dividing by the width of the band in frequency assumes the spectrum is flat
    across it, which is the usual convention for placing an X-ray point on a
    broadband SED and is what makes the value comparable with the optical and
    radio rows beside it.
    """
    if len(band_kev) != 2:
        return None
    lo, hi = band_kev
    if not hi > lo > 0:
        return None
    delta_nu = (hi - lo) / _PLANCK_KEV_S
    return flux / delta_nu / _UJY_CGS


def _xray_row_to_point(
    extraction: CircularExtraction,
    obj_id: str | None,
    idx: int,
    row: PhotometryExt,
    band: str | None,
    instrument_id: int | None,
    instrument_fallback: bool,
    dropped: list[str],
) -> PhotometryPoint | None:
    """An X-ray row as a flux-space point, or None if unpostable."""

    def drop(reason: str) -> PhotometryPoint | None:
        log.info(
            "photometry_row_dropped",
            circular_id=extraction.circular_id,
            reason=reason,
            energy_band_kev=row.energy_band_kev,
            telescope=row.telescope,
        )
        dropped.append(reason)
        return None

    if obj_id is None:
        return drop("no obj_id")
    if row.obs_mjd is None:
        return drop("no obs_mjd")
    if band is None:
        return drop("no bandpass")
    if instrument_id is None:
        return drop("no instrument_id")
    band_kev = row.energy_band_kev or []

    flux: float | None = None
    error_assumed = False
    if row.energy_flux is not None:
        flux = energy_flux_to_ujy(row.energy_flux, band_kev)
        if flux is None:
            return drop("unusable energy band")
        if row.energy_flux_error is not None:
            fluxerr = energy_flux_to_ujy(row.energy_flux_error, band_kev) or 0.0
        else:
            fluxerr = abs(flux) * ASSUMED_FLUX_ERROR_FRACTION
            error_assumed = True
    elif row.limiting_energy_flux is not None:
        limit = energy_flux_to_ujy(row.limiting_energy_flux, band_kev)
        if limit is None:
            return drop("unusable energy band")
        fluxerr = limit / (row.limiting_mag_sigma or 3.0)
    else:
        return drop("no energy flux")
    if fluxerr <= 0:
        return drop("no flux uncertainty")

    altdata: dict[str, Any] = {"circex_circular_id": extraction.circular_id}
    if (note := _provenance_note(extraction, f"photometry[{idx}]")) is not None:
        altdata["note"] = note
    altdata["energy_band_kev"] = band_kev
    altdata["energy_flux_cgs"] = row.energy_flux or row.limiting_energy_flux
    if row.limiting_energy_flux is not None:
        altdata["limiting_energy_flux_sigma"] = row.limiting_mag_sigma or 3.0
    if error_assumed:
        altdata["flux_density_error_assumed"] = True
        altdata["flux_density_error_fraction"] = ASSUMED_FLUX_ERROR_FRACTION
    if instrument_fallback:
        altdata["instrument_fallback"] = True
        if row.telescope:
            altdata["telescope_as_written"] = row.telescope
    _flag_epoch_uncertainty(altdata, row)
    return PhotometryPoint(
        obj_id=obj_id,
        mjd=row.obs_mjd,
        filter=band,
        magsys="ab",
        instrument_id=instrument_id,
        mag=None,
        magerr=None,
        limiting_mag=None,
        flux=flux,
        fluxerr=fluxerr,
        zp=_UJY_AB_ZP,
        altdata=altdata,
    )
