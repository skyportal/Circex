"""Transient and event designations: find them, spell them one way, sort them.

SkyPortal matches source ids by exact, case-sensitive equality, so "EP261221a"
and "EP261221A" are two objects there even though they are one transient. Every
id the bot writes goes through `canonical_designation` so that the spelling a
circular happens to use (or the upper-casing the event-name regex applies) never
decides which object a measurement lands on.

Designations come in two kinds. An *event* designation names a trigger: a GRB,
an Einstein Probe or SVOM alert, a neutrino, a gravitational-wave candidate. An
*optical* designation names a counterpart: a TNS AT/SN name or a survey's own
name for the transient. A trigger can have several candidate counterparts, so
the two kinds are never merged into one identity.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from datetime import date
from typing import Final, Literal

Kind = Literal["event", "optical"]
Slip = Literal["digit", "letter", "prefix"]

# Names whose letters are not part of the designation proper: SkyPortal keys on
# the compact form ("AT 2026abfp" -> "AT2026abfp").
_NOT_ID_CHARS: Final = re.compile(r"[^A-Za-z0-9_;:+.-]")


def _two_digit_year(yy: str) -> int:
    """A designation's two-digit year as a full year (no GRB predates 1967)."""
    value = int(yy)
    return 2000 + value if value < 67 else 1900 + value


def _tns(match: re.Match[str]) -> str:
    prefix, year, letters = match.group(1).upper(), match.group(2), match.group(3)
    # TNS gives every report since 2016 an AT name and keeps it when the object is
    # classified, so "SN 2026alij" and "AT 2026alij" are the same object under
    # the AT id that the bot already keys on.
    if int(year) >= 2016:
        prefix = "AT"
    suffix = letters.upper() if len(letters) == 1 else letters.lower()
    return f"{prefix}{year}{suffix}"


def _frb(match: re.Match[str]) -> str:
    # TNS names an FRB by its full date ("FRB 20250316A"); circulars also write
    # it YYMMDD ("FRB 250316A", GCN 39853), which is the same burst.
    digits = match.group(1)
    if len(digits) == 6:
        digits = f"{_two_digit_year(digits[:2])}{digits[2:]}"
    return f"FRB{digits}{match.group(2).upper()}"


# (pattern over the compact name, canonical spelling, family). Families order
# the choice of one canonical id among aliases; see FAMILY_PRIORITY.
_RULES: Final[tuple[tuple[re.Pattern[str], Callable[[re.Match[str]], str], str], ...]] = (
    # A GRB or EP name dates its trigger YYMMDD; a circular that writes the
    # century too ("GRB20250327B", GCN 39969; "EP20250416a", GCN 40163) names
    # the same trigger.
    (
        re.compile(r"^GRB(?:19|20)?(\d{6})([A-Z]?)$", re.I),
        lambda m: f"GRB{m.group(1)}{m.group(2).upper()}",
        "GRB",
    ),
    (
        re.compile(r"^EP(?:20)?(\d{6})([A-Z]{1,3})$", re.I),
        lambda m: f"EP{m.group(1)}{m.group(2).lower()}",
        "EP",
    ),
    (re.compile(r"^SB(\d{8})$", re.I), lambda m: f"sb{m.group(1)}", "sb"),
    (
        re.compile(r"^ICECUBE-?CASCADE-?(\d{6})([A-Z])$", re.I),
        lambda m: f"IceCube-Cascade{m.group(1)}{m.group(2).upper()}",
        "IceCube",
    ),
    (
        re.compile(r"^ICECUBE-?(\d{6})([A-Z])$", re.I),
        lambda m: f"IceCube-{m.group(1)}{m.group(2).upper()}",
        "IceCube",
    ),
    (
        re.compile(r"^S(\d{6})([A-Z]{1,3})$", re.I),
        lambda m: f"S{m.group(1)}{m.group(2).lower()}",
        "S",
    ),
    (
        re.compile(r"^GW(\d{6})(_\d{6})?$", re.I),
        lambda m: f"GW{m.group(1)}{m.group(2) or ''}",
        "GW",
    ),
    (re.compile(r"^FRB(\d{8}|\d{6})([A-Z]{0,3})$", re.I), _frb, "FRB"),
    (re.compile(r"^(AT|SN)(\d{4})([A-Z]+)$", re.I), _tns, "AT"),
    (
        re.compile(r"^ZTF(\d{2})([A-Z]{7})$", re.I),
        lambda m: f"ZTF{m.group(1)}{m.group(2).lower()}",
        "ZTF",
    ),
    (
        re.compile(r"^ATLAS-?(\d{2})([A-Z]+)$", re.I),
        lambda m: f"ATLAS{m.group(1)}{m.group(2).lower()}",
        "ATLAS",
    ),
    (
        re.compile(r"^GOTO(\d{2})([A-Z]+)$", re.I),
        lambda m: f"GOTO{m.group(1)}{m.group(2).lower()}",
        "GOTO",
    ),
    (
        re.compile(r"^PS(\d{2})([A-Z]+)$", re.I),
        lambda m: f"PS{m.group(1)}{m.group(2).lower()}",
        "PS",
    ),
    (
        re.compile(r"^ASASSN-?(\d{2})([A-Z]+)$", re.I),
        lambda m: f"ASASSN-{m.group(1)}{m.group(2).lower()}",
        "ASASSN",
    ),
)

# A survey's own name for a transient, as opposed to the IAU (TNS) one.
_SURVEY_FAMILIES: Final = frozenset({"ZTF", "ATLAS", "GOTO", "PS", "ASASSN"})

# Which alias names an event's source. A GRB name is the one the community and
# SkyPortal users search for, then the Einstein Probe and SVOM alert names, then
# the rest; ties go to the alphabetically first so the choice never depends on
# which circular arrived first.
FAMILY_PRIORITY: Final[dict[str, int]] = {
    "GRB": 0,
    "EP": 1,
    "sb": 2,
    "IceCube": 3,
    "S": 4,
    "GW": 5,
    "other": 6,
    "AT": 7,
}
_SURVEY_PRIORITY: Final = 8


def compact(name: str) -> str:
    """A designation with the characters SkyPortal ids cannot carry removed."""
    return _NOT_ID_CHARS.sub("", name)


def canonical_designation(name: str) -> str:
    """One spelling per designation: "EP261221A" -> "EP261221a", "SN 2026alij" -> "AT2026alij".

    Unrecognised names come back compacted but otherwise unchanged.
    """
    text = compact(name)
    for pattern, spell, _ in _RULES:
        if (match := pattern.match(text)) is not None:
            return spell(match)
    return text


def is_designation(name: str | None) -> bool:
    """Whether a name can identify an object at all: letters and digits both.

    A table cell holding "-", "--", "N/A" or "none" says there is no name; as a
    SkyPortal id it would become one junk object that every such row lands on.
    """
    text = compact(name or "")
    return any(c.isalpha() for c in text) and any(c.isdigit() for c in text)


def is_known_designation(name: str | None) -> bool:
    """A designation in one of the families above (GRB, EP, TNS, ZTF, ...)."""
    return is_designation(name) and family(name or "") != "other"


def family(designation: str) -> str:
    """The designation family ("GRB", "EP", "AT", "ZTF", ...), or "other"."""
    text = compact(designation)
    for pattern, _, name in _RULES:
        if pattern.match(text):
            return name
    return "other"


def kind(designation: str) -> Kind:
    """Whether a designation names a trigger or a counterpart.

    An unrecognised name is an event: the bot only ever sees one as the eventId
    or the event name an extractor states, and both name the trigger.
    """
    name = family(designation)
    return "optical" if name == "AT" or name in _SURVEY_FAMILIES else "event"


def is_tns(designation: str) -> bool:
    """An IAU (TNS) AT/SN name."""
    return family(designation) == "AT"


def is_survey_name(designation: str) -> bool:
    """A survey's internal name for a transient (ZTF26..., GOTO26..., ...)."""
    return family(designation) in _SURVEY_FAMILIES


def is_gw_superevent(designation: str) -> bool:
    """A gravitational-wave candidate ("S250818k") or catalogued event ("GW170817").

    Its localization is a sky map of tens to thousands of square degrees, never
    a point: whatever coordinates its circulars quote belong to something else.
    """
    return family(designation) in {"S", "GW"}


def is_neutrino(designation: str) -> bool:
    """A neutrino alert ("IceCube-250506A", "IceCube-Cascade260115A").

    Its localization is a region a degree or more across, never a point: the
    coordinates its circulars quote are a catalogued source or a candidate
    inside it.
    """
    return family(designation) == "IceCube"


def alias_priority(designation: str) -> tuple[int, str]:
    """Sort key putting the alias that should name a source first."""
    name = family(designation)
    if name in FAMILY_PRIORITY:
        rank = FAMILY_PRIORITY[name]
    elif name in _SURVEY_FAMILIES:
        rank = _SURVEY_PRIORITY
    else:
        # FRB and anything unrecognised.
        rank = FAMILY_PRIORITY["other"]
    return rank, designation


def designation_year(designation: str) -> int | None:
    """The year a designation encodes, if its family encodes one."""
    text = canonical_designation(designation)
    name = family(text)
    digits = re.search(r"\d+", text)
    if digits is None or name == "other":
        return None
    value = digits.group(0)
    if name in {"AT", "FRB"}:
        return int(value[:4])
    return _two_digit_year(value[:2])


# A GRB or EP name as mission prefix, YYMMDD date and letters. The letters may
# be missing: "EP251102" (GCN 42544) is EP251102a without its letter.
_DATED_TRIGGER: Final = re.compile(r"^(GRB|EP)(\d{6})([A-Za-z]*)$")


def slip(written: str, meant: str) -> Slip | None:
    """How a GRB or EP name could be a slip of the pen for another one, if it could.

    "digit": one digit of the date differs ("GRB 270713A" for GRB 250713A, GCN
    41112); "letter": the trailing letter is missing ("EP251102" for EP251102a,
    GCN 42544); "prefix": the other mission's prefix on the same date and letter
    ("EP 250317B" for GRB 250317B, GCN 39759). Whether it is one is for the
    caller to judge: two bursts a day apart also differ by one digit.
    """
    w = _DATED_TRIGGER.match(canonical_designation(written))
    m = _DATED_TRIGGER.match(canonical_designation(meant))
    if w is None or m is None or not m.group(3) or w.group(0) == m.group(0):
        return None
    (w_prefix, w_date, w_letters), (m_prefix, m_date, m_letters) = w.groups(), m.groups()
    if w_prefix == m_prefix:
        if w_letters == m_letters and sum(a != b for a, b in zip(w_date, m_date, strict=True)) == 1:
            return "digit"
        if w_date == m_date and not w_letters:
            return "letter"
    elif w_date == m_date and w_letters.upper() == m_letters.upper():
        return "prefix"
    return None


def lacks_letter(designation: str) -> bool:
    """An EP name without the letter EP designates every transient with."""
    match = _DATED_TRIGGER.match(canonical_designation(designation))
    return match is not None and match.group(1) == "EP" and not match.group(3)


def trigger_date(designation: str) -> date | None:
    """The date a GRB or EP name encodes (YYMMDD), or None if it is no date at all."""
    match = _DATED_TRIGGER.match(canonical_designation(designation))
    if match is None:
        return None
    digits = match.group(2)
    try:
        return date(_two_digit_year(digits[:2]), int(digits[2:4]), int(digits[4:6]))
    except ValueError:
        # "GRB 202503" (GCN 39969's eventId, cut from "GRB20250327B").
        return None


# Designations as they appear in running text. Case matters for the prefixes:
# "at 21h" in a sentence is not a TNS name, so AT/SN must be upper case and be
# followed by a four-digit year and a TNS-style suffix. A GRB name followed by a
# decimal ("GRB261113.60") is a provisional SVOM/MASTER label, not GRB 261113A.
_FIND_RE: Final = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"GRB\s?(?:19|20)?\d{6}[A-Za-z]?(?![\d.])"
    r"|EP\s?(?:20)?\d{6}[A-Za-z]{1,2}"
    r"|sb\d{8}"
    r"|(?i:IceCube)[-\s]?(?:(?i:Cascade)[-\s]?)?\d{6}[A-Za-z]"
    r"|S\d{6}[a-z]{1,3}"
    r"|GW\s?\d{6}(?:_\d{6})?"
    r"|FRB\s?(?:\d{8}|\d{6})[A-Z]{0,3}"
    r"|(?:AT|SN)\s?(?:19|20)\d{2}(?:[a-z]{2,4}|[A-Z])"
    r"|ZTF\d{2}[a-z]{7}"
    r"|ATLAS-?\d{2}[a-z]{2,5}"
    r"|GOTO\d{2}[a-z]{2,5}"
    r"|PS\d{2}[a-z]{2,5}"
    r"|ASASSN-?\d{2}[a-z]{2,5}"
    r")(?![A-Za-z0-9])"
)


def find_designations(text: str | None) -> list[str]:
    """Canonical designations in running text, deduplicated, in order of appearance."""
    out: list[str] = []
    for match in _FIND_RE.finditer(text or ""):
        name = canonical_designation(match.group(0))
        if name not in out:
            out.append(name)
    return out


def find_designation_spans(text: str | None) -> list[tuple[int, int, str]]:
    """(start, end, canonical designation) for every designation in running text, in order."""
    return [
        (match.start(), match.end(), canonical_designation(match.group(0)))
        for match in _FIND_RE.finditer(text or "")
    ]


def designations_of_names(names: Iterable[str]) -> list[str]:
    """Canonical designations for names an extractor or a GCN eventId states.

    A stated name that holds no recognisable designation is still a name the
    source states for the event ("GRB 261218.48"), so it is kept, compacted;
    a placeholder ("-", "N/A") names nothing and is dropped.
    """
    out: list[str] = []
    for name in names:
        whole = compact(name)
        # A whole name in a known family is canonicalised directly: the event-name
        # regex upper-cases what it finds ("AT2026ALIJ"), which running-text
        # matching rightly refuses.
        if family(whole) != "other":
            found = [canonical_designation(whole)]
        else:
            found = find_designations(name) or ([whole] if is_designation(whole) else [])
        for designation in found:
            if designation not in out:
                out.append(designation)
    return out
