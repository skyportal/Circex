"""Turn SkyPortalActions into HTTP writes — or, by default, print them (dry-run).

Live posting requires BOTH an explicit `live=True` and a `token`; otherwise the
poster only renders the payloads it would send. This guards an outward-facing,
hard-to-reverse action (writing to a shared SkyPortal instance).
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from typing import Any

import structlog

from circex.bot.skyportal_map import SkyPortalActions, SourceUpsert

log = structlog.get_logger(__name__)


@dataclass
class SkyPortalPoster:
    """Posts (or dry-runs) SkyPortalActions against a SkyPortal instance."""

    base_url: str = "https://skyportal.example/api"
    token: str | None = None
    live: bool = False
    timeout: float = 30.0
    continue_on_error: bool = False  # log + continue instead of raising (unattended use)

    def post(self, actions: SkyPortalActions) -> list[dict[str, Any]]:
        """Apply the actions. Returns the list of {method, path, payload} planned.

        In dry-run (default) nothing is sent. With `live=True` and a token, each
        planned request is executed in order: source upserts (the event's, then
        each candidate's), photometry, redshift patches, comments, then position
        patches for sources whose position is a refined one.
        """
        plan = self._plan(actions)
        if not (self.live and self.token):
            for req in plan:
                log.info(
                    "skyportal_dryrun",
                    method=req["method"],
                    path=req["path"],
                    payload=req["payload"],
                )
            return plan
        self._execute(plan)
        return plan

    def _plan(self, actions: SkyPortalActions) -> list[dict[str, Any]]:
        plan: list[dict[str, Any]] = []
        sources: dict[str, SourceUpsert] = {}
        for upsert in (actions.source, *actions.candidate_sources):
            if upsert is not None and upsert.id not in sources:
                sources[upsert.id] = upsert
        for upsert in sources.values():
            plan.append({"method": "POST", "path": "/sources", "payload": upsert.to_payload()})

        # A point can only be posted to a source that exists: one created here,
        # or one the caller knows is already there. One written under an id
        # nothing creates is refused by SkyPortal, so say so here instead.
        targets = set(sources) | set(actions.existing_targets)
        orphaned: Counter[str] = Counter()
        for point in actions.photometry:
            if point.obj_id in targets:
                plan.append(
                    {"method": "POST", "path": "/photometry", "payload": point.to_payload()}
                )
            else:
                orphaned[point.obj_id] += 1
        if orphaned:
            log.info("photometry_not_planned", reason="no source planned", obj_ids=dict(orphaned))

        # The event's redshift goes to its source, or, with none created here,
        # to the event's id when that source already exists.
        event_id = actions.source.id if actions.source is not None else None
        if event_id is None and actions.source_aliases:
            event_id = actions.source_aliases[0]
        redshifts: list[tuple[str, float, float | None]] = []
        if actions.redshift is not None and event_id is not None:
            redshifts.append((event_id, *actions.redshift))
        redshifts.extend(actions.candidate_redshifts)
        for obj_id, z, z_err in redshifts:
            if obj_id not in targets:
                log.info("redshift_not_planned", reason="no source planned", obj_id=obj_id)
                continue
            plan.append(
                {
                    "method": "PATCH",
                    "path": f"/sources/{obj_id}",
                    "payload": {"redshift": z, "redshift_error": z_err},
                }
            )

        if actions.source is not None:
            for text in actions.comments:
                plan.append(
                    {
                        "method": "POST",
                        "path": f"/sources/{actions.source.id}/comments",
                        "payload": {"text": text},
                    }
                )

        # An upsert never moves a source that already exists, so a source first
        # created from a coarse position would keep it for good. Move it once a
        # refined position is in, with the new position's error, so SkyPortal
        # always holds how good its position is. SkyPortal refuses to move an
        # object that has candidates or alerts, error included; that is
        # expected, so the request is optional and its failure never stops the
        # rest.
        for upsert in sources.values():
            if upsert.refined and upsert.ra is not None and upsert.dec is not None:
                plan.append(
                    {
                        "method": "PATCH",
                        "path": f"/sources/{upsert.id}",
                        "payload": upsert.position_payload(),
                        "optional": True,
                    }
                )
        return plan

    def _execute(self, plan: list[dict[str, Any]]) -> None:
        import requests  # local import: only needed for live posting

        headers = {"Authorization": f"token {self.token}", "Content-Type": "application/json"}
        for req in plan:
            url = self.base_url.rstrip("/") + req["path"]
            try:
                resp = requests.request(
                    req["method"],
                    url,
                    headers=headers,
                    data=json.dumps(req["payload"]),
                    timeout=self.timeout,
                )
                resp.raise_for_status()
                # SkyPortal also signals failure as HTTP 200 with status="error".
                body = resp.json()
                if isinstance(body, dict) and body.get("status") == "error":
                    raise RuntimeError(str(body.get("message", "skyportal error"))[:200])
            except Exception as exc:
                if req.get("optional"):
                    log.warning(
                        "skyportal_optional_request_failed",
                        method=req["method"],
                        path=req["path"],
                        error=str(exc)[:200],
                    )
                    continue
                if not self.continue_on_error:
                    raise
                # Unattended: one bad request (e.g. a filter the instrument lacks)
                # must not kill the stream.
                log.warning(
                    "skyportal_post_failed",
                    method=req["method"],
                    path=req["path"],
                    error=str(exc)[:200],
                )
                continue
            log.info(
                "skyportal_posted",
                method=req["method"],
                path=req["path"],
                status=resp.status_code,
            )


def render_plan(plan: list[dict[str, Any]]) -> str:
    """Human-readable dump of a planned request list (for CLI dry-run output)."""
    lines: list[str] = []
    for req in plan:
        optional = "  (optional)" if req.get("optional") else ""
        lines.append(f"{req['method']} {req['path']}{optional}")
        lines.append("  " + json.dumps(req["payload"], ensure_ascii=False))
    return "\n".join(lines)
