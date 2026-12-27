"""Retraction detection from the subject line, and what a retraction withdraws."""

from __future__ import annotations

import pytest

from circex.extract.regex.retraction import is_retraction, retraction_scope


@pytest.mark.parametrize(
    "subject",
    [
        "BAT trigger 778435 is not a GRB.",
        "Swift Trigger 781740 is not a burst",
        "Swift trigger 779171 is probably a noise fluctuation",
        "Swift Trigger 1232755: likely consistent with noise and not astrophysical",
        "Swift Triggers 1192480, 1192481 and 1192482 are not astrophysical events",
        "Retraction of high energy neutrino candidate IceCube-171028A",
        "Fermi GBM trigger 743243582/240721356 (GRB 240721A) is not a GRB",
        # GCN 39025, 39399, 45709, 16341 and 5987: phrasings the rule once missed.
        "The EP-WXT trigger 01709130758 is a false trigger",
        "SVOM trigger sb25022102 is not an astrophysical event",
        "Trigger_21914: Swift ToO observations (retracted)",
        "GRB 140408A: Withdrawal of afterglow candidate",
        "Retractions of previous Swift-BAT triggers",
    ],
)
def test_retraction_subjects(subject: str) -> None:
    assert is_retraction(subject)


@pytest.mark.parametrize(
    "subject",
    [
        "GRB 240603B: Swift-XRT afterglow detection",
        # "false alarm rate" is standard alert boilerplate, not a withdrawal.
        "IceCube-220907A - IceCube observation of a high-energy neutrino candidate",
        "GRB 221009A: Fermi GBM detection of an extraordinarily bright burst",
        "EP260901a: Einstein Probe FXT follow-up",
        # GCN 43640 reports an optical transient; the withdrawal it mentions is
        # the Fermi team's, of a trigger it then reinstated (GCN 43642).
        "GRB 260208A : MASTER bright optical transient inside retracted Fermi error-box",
        "GRB 260208A: NOT spectroscopic redshift z = 2.36",
        "GRB 260208A: Fermi GBM Classification Correction",
        "GRB 050603: INTEGRAL shows it is not a short GRB",
        None,
        "",
    ],
)
def test_ordinary_subjects_are_not_retractions(subject: str | None) -> None:
    assert not is_retraction(subject)


@pytest.mark.parametrize(
    ("subject", "scope"),
    [
        ("SVOM trigger sb26121801 is not a GRB", "trigger"),
        # The event label before the colon is not what the clause withdraws.
        ("GRB 250211A: SVOM trigger sb25021103 is not a GRB", "trigger"),
        ("EP260707a is not a real source", "trigger"),
        ("The EP-WXT trigger 01709131153 is not a real source", "trigger"),
        ("Swift Trigger 1513439: consistent with noise and not astrophysical", "trigger"),
        ("LIGO/Virgo/KAGRA S250202ad: Retraction of GW compact binary merger candidate", "trigger"),
        (" IceCube alert 141029_8144692 retraction", "trigger"),
        ("Retraction of GCN 43965: GRB is actually solar flare", "trigger"),
        ("GRB 260903A: Retraction of optical counterpart of GCN 45501", "counterpart"),
        ("GRB 260705A: Retraction of optical counterpart", "counterpart"),
        (
            "EP250903a: retraction of the LCO candidate, and discovery of the likely counterpart",
            "counterpart",
        ),
        ("GRB261010A: Retraction of Keck/MOSFIRE near-IR source", "counterpart"),
        (
            "GRB 250704A: REM retraction of optical afterglow detection and updated limit",
            "counterpart",
        ),
        (
            "GRB 241104A: The SVOM/VT candidate in GCN circular 38086 is not an astrophysical "
            "source",
            "counterpart",
        ),
        ("GRB 240824A: Retraction of GCN 37255", "counterpart"),
        ("Radio Detection of SGR 0501+4516: Retraction", "counterpart"),
        ("GRB 121011A: NOT redshift retraction", "redshift"),
        ("GRB 050408:  Retraction of Proposed Host Galaxy", "redshift"),
        ("GRB 080330: Swift-XRT refined position retraction", "position"),
    ],
)
def test_what_a_retraction_withdraws(subject: str, scope: str) -> None:
    assert retraction_scope(subject) == scope
