"""Hold an extraction to what the circular's text can support.

A language model answers in the schema whether or not the text holds the
answer. On Fritz that put an ATCA 95 GHz detection of 4.8 uJy on GRB 261205A,
read off GCN 46412: a Fermi-LAT circular with no radio content at all, whose
photon flux "(4.8 +/- 1.2) E-6**ph/cm2/s" became a flux density. It put
r = 24.18 on NuSTAR 261130 from GCN 46400, a magnitude measured for a field
source the circular calls unrelated. And it gave GRB 261201A a host galaxy's
photometric redshift with no measure attached, so nothing ranked the
spectroscopic one from a later circular above it.

`apply_text_guards` checks each of those against the body: it drops the rows
and the redshift the text cannot support, takes the redshift the subject line
announces, and names the measure of a redshift from the words around it. It is
pure and idempotent, so it is safe to run on any extraction, however many
times.

A value the circular writes but did not measure is no row of its own either: the
limits GCN 46087 quotes from NOT and SVOM/VT "(Zhu et al., GCN 45882)", the
Legacy Survey magnitude of the archival source under GCN 42751's candidate,
the flux density GCN 41061 says "would be ~4 mJy" (see
`circex.extract.regex.attribution`), or a magnitude in GCN 46441's table of
the Legacy Survey galaxies near its transient (see
`circex.extract.regex.mag_table.catalogue_table_spans`).
"""

from __future__ import annotations

import re
from typing import Final

import structlog

from circex.extract.regex.attribution import (
    ForeignKind,
    ForeignSpan,
    foreign_kind_at,
    foreign_value_spans,
)
from circex.extract.regex.context import in_spans, unrelated_spans
from circex.extract.regex.mag_table import catalogue_table_spans, settle_mag_systems
from circex.extract.regex.redshift import (
    disclaimed_at,
    headline_reading,
    measure_at,
    redshift_statements,
    same_redshift,
    states_the_redshift,
    subject_measure,
)
from circex.schema import CircularExtraction, PhotometryExt, RedshiftMeasure, Span

log = structlog.get_logger(__name__)

# Every spelling of a flux-density unit a radio circular writes. A radio row
# from a circular that never writes one was not read from radio content. The
# prefix comes spelled out ("microJy", "micro-Jansky"), in TeX ("\muJy",
# "$\mu$Jy"), transliterated ("muJy", "mu Jy") or as a symbol ("uJy", "µJy");
# a per-beam suffix ("mJy/beam", "uJy beam^-1") follows the "Jy" and needs no
# spelling of its own.
_FLUX_DENSITY_UNIT_RE: Final = re.compile(
    r"(?<![A-Za-z])(?:\\?(?:micro|milli|nano|mu)[\s-]?|[unmµμ])?(?:Jy|Jansky)s?(?![A-Za-z])",
    re.IGNORECASE,
)

# A photon flux or an energy flux / fluence: ph cm^-2 s^-1, ph/cm2/s,
# photons cm-2 s-1, ph/s/cm^2, erg cm^-2 s^-1, erg/cm^2, erg/s/cm^2.
_PHOTON_OR_ENERGY_UNIT_RE: Final = re.compile(
    r"\b(?:ph(?:otons?)?|erg)\s*(?:/\s*|\s+)"
    r"(?:s(?:ec)?\s*(?:\^?\s*[-−]\s*1)?\s*(?:/\s*|\s+))?cm",
    re.IGNORECASE,
)

# How far past a number its unit may sit: "(4.8 +/- 1.2) E-6**ph/cm2/s".
_UNIT_REACH = 48
# Where the expression a number belongs to ends.
_CLAUSE_END_RE: Final = re.compile(r"(?<!\d)[.;](?!\d)|\n|,\s")

_PHOTOMETRY_KEY_RE: Final = re.compile(r"^photometry\[(\d+)\](.*)$", re.DOTALL)


def _number_pattern(value: float) -> re.Pattern[str]:
    """The ways a circular writes `value`, trailing zeros included.

    24.18 matches "24.18" and "24.180" but not "24.185"; 25.0 matches "25",
    "25.0" and "25.00".
    """
    text = repr(float(abs(value)))
    if "e" in text or "E" in text:
        text = f"{abs(value):.12f}"
    whole, _, frac = text.partition(".")
    frac = frac.rstrip("0")
    tail = rf"\.{frac}0*" if frac else r"(?:\.0*)?"
    lead = r"0?" if whole == "0" and frac else re.escape(whole)
    return re.compile(rf"(?<![\d.]){lead}{tail}(?![\d])")


def _mentions(body: str, value: float) -> list[re.Match[str]]:
    return list(_number_pattern(value).finditer(body))


def _is_radio(row: PhotometryExt) -> bool:
    return (
        row.frequency_ghz is not None
        or row.flux_density is not None
        or row.limiting_flux_density is not None
    )


def _is_optical(row: PhotometryExt) -> bool:
    return row.mag is not None or row.limiting_mag is not None


def _stated_as_photon_or_energy_flux(body: str, end: int) -> bool:
    """Whether the number ending at `end` carries a photon or energy-flux unit."""
    tail = body[end : end + _UNIT_REACH]
    stop = _CLAUSE_END_RE.search(tail)
    if stop is not None:
        tail = tail[: stop.start()]
    photon = _PHOTON_OR_ENERGY_UNIT_RE.search(tail)
    if photon is None:
        return False
    jansky = _FLUX_DENSITY_UNIT_RE.search(tail)
    return jansky is None or photon.start() < jansky.start()


_FOREIGN_REASONS: Final[dict[ForeignKind, str]] = {
    "quoted": "quoted from another circular",
    "archival": "an archival, catalogued or host value",
    "predicted": "a prediction",
}


def _foreign_reason(
    noun: str, mentions: list[re.Match[str]], foreign: list[ForeignSpan]
) -> str | None:
    """Why a value written only where it is not the circular's measurement is dropped.

    A value the body never writes may have been converted; the text cannot
    speak against it, so it stays.
    """
    if not mentions:
        return None
    kinds = [foreign_kind_at(m.start(), foreign) for m in mentions]
    if not all(kinds):
        return None
    first = next(kind for kind in kinds if kind is not None)
    return f"{noun} stated only as {_FOREIGN_REASONS[first]}"


def _radio_drop_reason(row: PhotometryExt, body: str, foreign: list[ForeignSpan]) -> str | None:
    if not _FLUX_DENSITY_UNIT_RE.search(body):
        return "radio row from a circular that states no flux density"
    value = row.flux_density if row.flux_density is not None else row.limiting_flux_density
    if value is None:
        return None
    mentions = _mentions(body, value)
    if mentions and all(_stated_as_photon_or_energy_flux(body, m.end()) for m in mentions):
        return "radio value stated only as a photon or energy flux"
    return _foreign_reason("radio value", mentions, foreign)


def _optical_drop_reason(
    row: PhotometryExt,
    body: str,
    unrelated: list[tuple[int, int]],
    foreign: list[ForeignSpan],
) -> str | None:
    value = row.mag if row.mag is not None else row.limiting_mag
    if value is None:
        return None
    mentions = _mentions(body, value)
    if not mentions:
        return None
    if unrelated and all(in_spans(m.start(), unrelated) for m in mentions):
        return "magnitude stated only for a source the circular calls unrelated"
    # A value split between the two, unrelated in one place and quoted in the
    # other, is the circular's in neither.
    elsewhere = [m for m in mentions if not in_spans(m.start(), unrelated)]
    return _foreign_reason("magnitude", elsewhere, foreign)


def _drop_reason(
    row: PhotometryExt,
    body: str,
    unrelated: list[tuple[int, int]],
    foreign: list[ForeignSpan],
) -> str | None:
    if _is_radio(row) and (reason := _radio_drop_reason(row, body, foreign)) is not None:
        return reason
    if _is_optical(row):
        return _optical_drop_reason(row, body, unrelated, foreign)
    return None


def _reindex_provenance(provenance: dict[str, Span], kept: list[int]) -> dict[str, Span]:
    """Provenance with photometry keys renumbered to the surviving rows."""
    new_index = {old: new for new, old in enumerate(kept)}
    out: dict[str, Span] = {}
    for key, span in provenance.items():
        match = _PHOTOMETRY_KEY_RE.match(key)
        if match is None:
            out[key] = span
            continue
        old = int(match.group(1))
        if old in new_index:
            out[f"photometry[{new_index[old]}]{match.group(2)}"] = span
    return out


def infer_redshift_measure(body: str, value: float) -> RedshiftMeasure | None:
    """Spectroscopic or photometric, from the cue nearest a statement of `value`.

    Only a number that is the value a redshift word is set to lends its
    context, so "0.04" in "0.04 mag" lends none to z = 0.04, and in "a
    photometric redshift = 0.10 +/- 0.07" (GCN 18118) the 0.07 is not the
    spectroscopic z = 0.07 stated earlier. A cue that describes another
    redshift counts for that one (see `owns_cue`).
    """
    statements = redshift_statements(body)
    best: tuple[int, RedshiftMeasure] | None = None
    for mention in _mentions(body, value):
        if not states_the_redshift(body, mention.start()):
            continue
        found = measure_at(body, (mention.start(), mention.end(), value), statements)
        if found is not None and (best is None or found[0] < best[0]):
            best = found
    return best[1] if best is not None else None


def disclaimed_redshift(body: str, value: float, subject: str = "") -> str | None:
    """The cue, if every statement of `value` in `body` is disclaimed.

    A field galaxy's redshift (GCN 39473's ESO 340-26 "in the BAT error box"),
    one the circular rules out, or a nearby object's it doubts is not the
    transient's, whichever extractor read it. A value the body never states as
    a redshift may have been converted, so the text cannot speak against it.
    """
    mentions = [m for m in _mentions(body, value) if states_the_redshift(body, m.start())]
    if not mentions:
        return None
    cues = [disclaimed_at(body, m.start(), m.end(), subject) for m in mentions]
    return cues[0] if all(cues) else None


def apply_text_guards(
    extraction: CircularExtraction, body: str, subject: str = ""
) -> CircularExtraction:
    """`extraction` without the photometry its circular's text cannot support.

    Drops a radio row from a circular with no flux-density unit, or whose value
    the circular writes only as a photon or energy flux; drops a magnitude the
    circular writes only inside a passage about a source it calls unrelated;
    drops a magnitude or flux density it writes only as another circular's, an
    archival or catalogued object's, or a prediction;
    takes each magnitude's system from the text, or else from its filter;
    takes the redshift the subject announces, where the body states it, over
    any other; drops a redshift the circular states only for a field galaxy,
    an object it doubts or an association it rules out; and names a redshift's
    measure from the words around it when none was given. Provenance keys
    follow their rows to the new indices. The input is not modified.
    """
    out = extraction.model_copy(deep=True)
    unrelated = unrelated_spans(body)
    # A table of catalogued objects is the catalogue's values, whoever read it:
    # GCN 46441's Legacy Survey galaxies beside its TESS transient.
    foreign: list[ForeignSpan] = foreign_value_spans(body) + [
        (start, end, "archival") for start, end in catalogue_table_spans(body)
    ]

    kept: list[int] = []
    for index, row in enumerate(out.photometry):
        reason = _drop_reason(row, body, unrelated, foreign)
        if reason is None:
            kept.append(index)
            continue
        log.info(
            "text_guard_dropped_row",
            reason=reason,
            circular_id=extraction.circular_id,
            row=index,
        )
    if len(kept) != len(out.photometry):
        out.photometry = [out.photometry[i] for i in kept]
        out.provenance = _reindex_provenance(out.provenance, kept)
    settle_mag_systems(out.photometry, body)

    redshift = out.redshift
    headline = headline_reading(body, subject) if subject else None
    if headline is not None:
        stated, span = headline
        if (
            redshift is None
            or redshift.redshift is None
            or not same_redshift(redshift.redshift, stated.redshift or 0.0)
        ):
            log.info(
                "text_guard_took_headline_redshift",
                reason=f"the subject announces z = {stated.redshift:g}",
                circular_id=extraction.circular_id,
            )
            out.redshift = redshift = stated
            out.provenance["redshift"] = span
        elif (measure := subject_measure(subject)) is not None:
            redshift.redshift_measure = measure
    elif (
        redshift is not None
        and redshift.redshift is not None
        and (cue := disclaimed_redshift(body, redshift.redshift, subject)) is not None
    ):
        log.info(
            "text_guard_dropped_redshift",
            reason=f"z = {redshift.redshift:g} stated only where disclaimed ({cue!r})",
            circular_id=extraction.circular_id,
        )
        out.redshift = redshift = None
        out.provenance.pop("redshift", None)
    if redshift is not None and redshift.redshift is not None and redshift.redshift_measure is None:
        measure = infer_redshift_measure(body, redshift.redshift)
        if measure is not None:
            redshift.redshift_measure = measure
            log.info(
                "text_guard_inferred_redshift_measure",
                reason=f"{measure} cue beside z = {redshift.redshift:g}",
                circular_id=extraction.circular_id,
            )
    return out
