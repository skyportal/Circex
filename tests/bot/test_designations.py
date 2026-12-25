"""Tests for designation canonicalisation and classification (circex/bot/designations.py)."""

from __future__ import annotations

from datetime import date

import pytest

from circex.bot.designations import (
    alias_priority,
    canonical_designation,
    designation_year,
    designations_of_names,
    find_designations,
    is_designation,
    is_gw_superevent,
    is_neutrino,
    kind,
    lacks_letter,
    slip,
    trigger_date,
)
from circex.bot.skyportal_map import _as_source_id


@pytest.mark.parametrize(
    ("written", "canonical"),
    [
        # Einstein Probe: lower-case letters (GCN 46547's name, upper-cased by the regex).
        ("EP261221A", "EP261221a"),
        ("EP 261221a", "EP261221a"),
        # GRB: upper-case letter.
        ("GRB 261221a", "GRB261221A"),
        ("grb261221A", "GRB261221A"),
        ("GRB 970228", "GRB970228"),
        # The century written in (GCN 39969, GCN 40163) names the same trigger.
        ("GRB20250327B", "GRB250327B"),
        ("GRB 201221A", "GRB201221A"),
        ("EP20250416a", "EP250416a"),
        # SVOM burst ids.
        ("SB26121801", "sb26121801"),
        # TNS: one letter upper, several lower, and SN -> AT from 2016 on.
        ("SN 2026alij", "AT2026alij"),
        ("AT 2026ALIJ", "AT2026alij"),
        ("AT2026alhu", "AT2026alhu"),
        ("SN 1987A", "SN1987A"),
        ("sn1998bw", "SN1998bw"),
        # Survey names.
        ("ZTF26ACCQPCR", "ZTF26accqpcr"),
        ("GOTO26NCG", "GOTO26ncg"),
        ("ASASSN 19abc", "ASASSN-19abc"),
        # LVK superevents, neutrinos, GW, FRB.
        ("S250818K", "S250818k"),
        ("ICECUBE-261123a", "IceCube-261123A"),
        ("IceCube 261123A", "IceCube-261123A"),
        ("GW170817", "GW170817"),
        ("FRB 20190520b", "FRB20190520B"),
        # TNS names an FRB by its full date; "FRB 250316A" (GCN 39853) is FRB 20250316A.
        ("FRB 250316A", "FRB20250316A"),
        # Anything else is only compacted.
        ("GRB 261218.48", "GRB261218.48"),
        ("Swift J1644+57", "SwiftJ1644+57"),
    ],
)
def test_canonical_spelling(written: str, canonical: str) -> None:
    assert canonical_designation(written) == canonical


def test_the_source_id_helper_uses_the_canonical_spelling() -> None:
    """SkyPortal matches ids case-sensitively; one spelling means one object."""
    assert _as_source_id("EP261221A") == _as_source_id("EP261221a") == "EP261221a"
    assert _as_source_id("SN 2026alij") == _as_source_id("AT 2026alij") == "AT2026alij"
    assert _as_source_id("AT 2026abfp") == "AT2026abfp"
    assert _as_source_id(None) is None
    assert _as_source_id("") is None


def test_running_text_needs_a_real_designation() -> None:
    """The case-insensitive event regex reads "at 21h" as an old-style AT name."""
    assert find_designations("observed at 21h UT, at 2026 December 5") == []
    assert find_designations("SVOM GRB261113.60: Global MASTER-Net OT detection") == []
    assert find_designations("GRB 261221A / EP261221a : Fermi-GBM Sub-Threshold Detection") == [
        "GRB261221A",
        "EP261221a",
    ]
    assert find_designations("ZTF26accqpcr/SN 2026ahvn, like SN 2016hgs") == [
        "ZTF26accqpcr",
        "AT2026ahvn",
        "AT2016hgs",
    ]
    assert find_designations("SVOM trigger sb26121801 is not a GRB") == ["sb26121801"]
    assert find_designations("GRB20250327B: 45th Parallel Observatory upper limit") == [
        "GRB250327B"
    ]
    assert find_designations("EP20250416a: Swift/XRT counterpart detection") == ["EP250416a"]
    assert find_designations("FRB 250316A and FRB 20250316A") == ["FRB20250316A"]


def test_kinds() -> None:
    for event in ("GRB261221A", "EP261221a", "sb26121801", "IceCube-261123A", "S250818k"):
        assert kind(event) == "event"
    for optical in ("AT2026alij", "SN1987A", "ZTF26accqpcr", "GOTO26ncg"):
        assert kind(optical) == "optical"
    # An eventId the patterns do not know still names the trigger.
    assert kind("GRB261218.48") == "event"


def test_alias_priority_orders_families() -> None:
    aliases = [
        "GW170817",
        "FRB20190520B",
        "S250818k",
        "IceCube-261123A",
        "sb26121801",
        "EP261221a",
        "GRB261221A",
    ]
    assert sorted(aliases, key=alias_priority) == [
        "GRB261221A",
        "EP261221a",
        "sb26121801",
        "IceCube-261123A",
        "S250818k",
        "GW170817",
        "FRB20190520B",
    ]
    # Ties within a family go alphabetically, never by arrival order.
    assert sorted(["GRB261221B", "GRB261221A"], key=alias_priority)[0] == "GRB261221A"


def test_designation_year() -> None:
    assert designation_year("GRB261221A") == 2026
    assert designation_year("sb26121801") == 2026
    assert designation_year("AT2016hgs") == 2016
    assert designation_year("SN1998bw") == 1998
    assert designation_year("GRB970228") == 1997
    assert designation_year("ZTF26accqpcr") == 2026
    assert designation_year("FRB20190520B") == 2019
    assert designation_year("GRB261218.48") is None


def test_stated_names_keep_what_the_patterns_do_not_know() -> None:
    assert designations_of_names(["GRB 261218.48", "AT2026ALIJ", "EP261221A"]) == [
        "GRB261218.48",
        "AT2026alij",
        "EP261221a",
    ]


@pytest.mark.parametrize("placeholder", ["-", "--", "N/A", "none", "TBD", "", "  "])
def test_a_placeholder_is_no_designation(placeholder: str) -> None:
    assert not is_designation(placeholder)
    assert _as_source_id(placeholder) is None
    assert designations_of_names([placeholder]) == []


def test_a_name_needs_letters_and_digits() -> None:
    assert is_designation("ZTF26accxyzq")
    assert is_designation("GRB 261218.48")
    assert is_designation("Source 1")  # a name, if not one in a known family


@pytest.mark.parametrize(
    ("designation", "gw"),
    [("S250818k", True), ("GW170817", True), ("GRB250814A", False), ("EP250207a", False)]
    + [("FRB20250206A", False), ("AT2025ulz", False)],
)
def test_gw_superevents_are_told_from_other_triggers(designation: str, gw: bool) -> None:
    assert is_gw_superevent(designation) is gw


@pytest.mark.parametrize(
    ("written", "meant", "how"),
    [
        ("GRB 270713A", "GRB 250713A", "digit"),  # GCN 41112
        ("EP260626a", "EP260526a", "digit"),  # GCN 44732's eventId
        ("EP251102", "EP251102a", "letter"),  # GCN 42544
        ("EP 250317B", "GRB 250317B", "prefix"),  # GCN 39759
        # Not slips: another burst of the day, another counter, no date at all.
        ("GRB 261221B", "GRB 261221A", None),
        ("sb25110302", "sb25110301", None),
        ("GRB 202503", "GRB 250327B", None),
        ("GRB250713A", "GRB250713A", None),
    ],
)
def test_slips_of_the_pen(written: str, meant: str, how: str | None) -> None:
    assert slip(written, meant) == how


def test_trigger_date() -> None:
    assert trigger_date("GRB 250713A") == date(2025, 7, 13)
    assert trigger_date("EP251102") == date(2025, 11, 2)
    assert trigger_date("GRB 202503") is None  # no month 25
    assert trigger_date("AT2026alij") is None


def test_an_ep_name_needs_its_letter() -> None:
    assert lacks_letter("EP251102")  # GCN 42544's "EP251102.890", cut short
    assert not lacks_letter("EP251102a")
    assert not lacks_letter("GRB 970228")  # a GRB needed no letter before 2010


@pytest.mark.parametrize(
    ("designation", "neutrino"),
    [("IceCube-250506A", True), ("IceCube-Cascade260115A", True), ("S250818k", False)]
    + [("GRB250814A", False), ("AT2023fyh", False)],
)
def test_neutrino_alerts_are_told_from_other_triggers(designation: str, neutrino: bool) -> None:
    assert is_neutrino(designation) is neutrino
