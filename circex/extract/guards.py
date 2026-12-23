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
the text cannot support and names the measure of a redshift from the words
around it. It is pure and idempotent, so it is safe to run on any extraction,
however many times.
"""

from __future__ import annotations

import re
from typing import Final

import structlog

from circex.extract.regex.context import in_spans, unrelated_spans
from circex.extract.regex.redshift import (
    _ABSORPTION_RE,
    _EMISSION_RE,
    context_around,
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

# The words that say how a redshift was measured. A photometric one is named as
# such; a spectroscopic one by its method or by the lines it was read from.
_PHOTOMETRIC_RE: Final = re.compile(
    r"photometric(?:ally)?\s+(?:\w+\s+)?redshifts?|photo[-_\s]?zs?\b|\bz[-_]?phot\b"
    r"|\bphot[-_]?z\b",
    re.IGNORECASE,
)
_SPECTROSCOPIC_RE: Final = re.compile(
    r"spectroscop\w*|\bspectr(?:um|a)\b|\bspec[-_]?z\b|\bz[-_]?spec\b",
    re.IGNORECASE,
)
# A gamma-ray circular fits a spectrum too: "using the redshift of z=0.0505 and
# the power law function with an exponential high-energy cutoff spectrum" (GCN
# 46422) says nothing about how that redshift was measured.
_HIGH_ENERGY_SPECTRUM_RE: Final = re.compile(
    r"\b(?:keV|MeV|GeV|power[-\s]law|photon\s+index|Band\s+function|cutoff|time-averaged"
    r"|X-ray|gamma-ray|fluence)\b",
    re.IGNORECASE,
)
_SPECTRUM_CONTEXT = 60
# A number counts as a statement of the redshift only where it is the value the
# word for it is set to, so "0.04" in "0.04 mag" does not lend its context to
# z = 0.04. Nor does the error of another redshift: in "a photometric redshift
# = 0.10 +/- 0.07" (GCN 18118) the 0.07 is not a redshift, and the word
# "photometric" beside it says nothing about the spectroscopic z = 0.07 the
# same circular reads from SN features.
_REDSHIFT_WORD_RE: Final = re.compile(
    r"(?:\bz\b|redshifts?|z[-_]?(?:phot|spec)|(?:photo|phot|spec)[-_\s]?z)(?![A-Za-z])",
    re.IGNORECASE,
)
# What may stand between that word and the value: "z = ", "redshift of ",
# "at a redshift of approximately ", "redshift of the host (so far not
# catalogued) to be z = ". It ends in a connective or is empty ("redshift 0.3").
_REDSHIFT_LEAD_RE: Final = re.compile(
    r"(?:[\s\S]*?(?:=|~|≈|∼|≃|:|\bof|\bat|\bis|\bbe|\bapprox(?:imately|\.)?|\babout|\baround))?"
    r"\s*$",
    re.IGNORECASE,
)
# Another quantity between the word and the value makes the value part of it.
_OTHER_QUANTITY_RE: Final = re.compile(r"\d\.\d|±|\+/-|\+/−|\+-|\+−|[<>≤≥]")
_PARAGRAPH_BREAK_RE: Final = re.compile(r"\n[ \t\r\f\v]*\n")
_REDSHIFT_LEAD_REACH = 40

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


def _radio_drop_reason(row: PhotometryExt, body: str) -> str | None:
    if not _FLUX_DENSITY_UNIT_RE.search(body):
        return "radio row from a circular that states no flux density"
    value = row.flux_density if row.flux_density is not None else row.limiting_flux_density
    if value is None:
        return None
    mentions = _mentions(body, value)
    if mentions and all(_stated_as_photon_or_energy_flux(body, m.end()) for m in mentions):
        return "radio value stated only as a photon or energy flux"
    return None


def _optical_drop_reason(
    row: PhotometryExt, body: str, unrelated: list[tuple[int, int]]
) -> str | None:
    if not unrelated:
        return None
    value = row.mag if row.mag is not None else row.limiting_mag
    if value is None:
        return None
    # A value the body never writes may have been converted; the text cannot
    # speak against it, so it stays.
    mentions = _mentions(body, value)
    if mentions and all(in_spans(m.start(), unrelated) for m in mentions):
        return "magnitude stated only for a source the circular calls unrelated"
    return None


def _drop_reason(row: PhotometryExt, body: str, unrelated: list[tuple[int, int]]) -> str | None:
    if _is_radio(row) and (reason := _radio_drop_reason(row, body)) is not None:
        return reason
    if _is_optical(row):
        return _optical_drop_reason(row, body, unrelated)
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


def _states_the_redshift(body: str, mention: re.Match[str]) -> bool:
    """Whether `mention` is the value a redshift word just before it is set to."""
    lo = max(0, mention.start() - _REDSHIFT_LEAD_REACH)
    lead = body[lo : mention.start()]
    words = list(_REDSHIFT_WORD_RE.finditer(lead))
    if not words:
        return False
    between = lead[words[-1].end() :]
    if _PARAGRAPH_BREAK_RE.search(between) or _OTHER_QUANTITY_RE.search(between):
        return False
    return _REDSHIFT_LEAD_RE.fullmatch(between) is not None


def infer_redshift_measure(body: str, value: float) -> RedshiftMeasure | None:
    """Spectroscopic or photometric, from the cue nearest a statement of `value`."""
    best: tuple[int, RedshiftMeasure] | None = None
    for mention in _mentions(body, value):
        if not _states_the_redshift(body, mention):
            continue
        offset = max(0, mention.start() - 200)
        window = context_around(body, mention.start(), mention.end())
        at = mention.start() - offset
        cues: list[tuple[re.Pattern[str], RedshiftMeasure]] = [
            (_PHOTOMETRIC_RE, "photometric"),
            (_SPECTROSCOPIC_RE, "spectroscopic"),
            (_EMISSION_RE, "spectroscopic"),
            (_ABSORPTION_RE, "spectroscopic"),
        ]
        for pattern, measure in cues:
            for cue in pattern.finditer(window):
                if cue.group(0).lower().startswith("spectr") and _HIGH_ENERGY_SPECTRUM_RE.search(
                    window,
                    max(0, cue.start() - _SPECTRUM_CONTEXT),
                    cue.end() + _SPECTRUM_CONTEXT,
                ):
                    continue
                distance = min(abs(cue.start() - at), abs(cue.end() - at))
                if best is None or distance < best[0]:
                    best = (distance, measure)
    return best[1] if best is not None else None


def apply_text_guards(extraction: CircularExtraction, body: str) -> CircularExtraction:
    """`extraction` without the photometry its circular's text cannot support.

    Drops a radio row from a circular with no flux-density unit, or whose value
    the circular writes only as a photon or energy flux; drops a magnitude the
    circular writes only inside a passage about a source it calls unrelated; and
    names a redshift's measure from the words around it when none was given.
    Provenance keys follow their rows to the new indices. The input is not
    modified.
    """
    out = extraction.model_copy(deep=True)
    unrelated = unrelated_spans(body)

    kept: list[int] = []
    for index, row in enumerate(out.photometry):
        reason = _drop_reason(row, body, unrelated)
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

    redshift = out.redshift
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
