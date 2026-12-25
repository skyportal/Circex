"""SkyPortal poster bot — maps CircularExtraction to SkyPortal API writes.

See docs/design_skyportal_bot.md. The mapping (skyportal_map) is pure and
offline-testable; the poster (poster) defaults to dry-run and only hits a live
SkyPortal with an explicit token + flag.
"""

from circex.bot.aggregate import (
    aggregate_event,
    gather_by_xref,
    remember_aliases,
    resolve_aliases,
)
from circex.bot.designations import canonical_designation
from circex.bot.skyportal_map import (
    PhotometryPoint,
    SkyPortalActions,
    SourceUpsert,
    rekey_actions,
    to_actions,
)

__all__ = [
    "PhotometryPoint",
    "SkyPortalActions",
    "SourceUpsert",
    "aggregate_event",
    "canonical_designation",
    "gather_by_xref",
    "rekey_actions",
    "remember_aliases",
    "resolve_aliases",
    "to_actions",
]
