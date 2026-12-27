"""Tests for the CLI's SkyPortal lookups (circex/cli.py `_skyportal_stored` and `exists`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import requests
from typer.testing import CliRunner

from circex.cli import _skyportal_exists, _skyportal_stored, app


class _Resp:
    def __init__(self, status: int, body: Any) -> None:
        self.status_code = status
        self._body = body

    def json(self) -> Any:
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


def _with_response(monkeypatch: pytest.MonkeyPatch, response: _Resp | Exception) -> list[str]:
    urls: list[str] = []

    def fake_get(url: str, **_: Any) -> _Resp:
        urls.append(url)
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(requests, "get", fake_get)
    return urls


def test_a_source_that_answers_success_exists(monkeypatch: pytest.MonkeyPatch) -> None:
    urls = _with_response(monkeypatch, _Resp(200, {"status": "success", "data": {}}))
    assert _skyportal_exists("https://fritz.example/api/", "t")("EP261221a")
    assert urls == ["https://fritz.example/api/sources/EP261221a"]


@pytest.mark.parametrize(
    "response",
    [
        _Resp(404, {"status": "error"}),
        _Resp(200, {"status": "error", "message": "Invalid source ID"}),
        _Resp(200, ValueError("not JSON")),
        requests.ConnectionError("down"),
    ],
)
def test_anything_short_of_success_does_not(
    monkeypatch: pytest.MonkeyPatch, response: _Resp | Exception
) -> None:
    _with_response(monkeypatch, response)
    assert not _skyportal_exists("https://fritz.example/api", "t")("GRB261221A")


def test_the_id_is_quoted_into_the_path(monkeypatch: pytest.MonkeyPatch) -> None:
    urls = _with_response(monkeypatch, _Resp(404, {}))
    _skyportal_exists("https://fritz.example/api", "t")("Swift J1644+57")
    assert urls == ["https://fritz.example/api/sources/Swift%20J1644%2B57"]


_RECORD = {
    "id": "GRB251013C",
    "ra": 345.835667,
    "dec": -0.210336,
    "ra_err": 0.02 / 3600,
    "dec_err": 0.02 / 3600,
}


def test_the_stored_record_is_skyportals_data(monkeypatch: pytest.MonkeyPatch) -> None:
    urls = _with_response(monkeypatch, _Resp(200, {"status": "success", "data": _RECORD}))
    assert _skyportal_stored("https://fritz.example/api", "t")("GRB251013C") == _RECORD
    assert urls == ["https://fritz.example/api/sources/GRB251013C"]


@pytest.mark.parametrize(
    "response",
    [
        _Resp(404, {"status": "error"}),
        _Resp(200, {"status": "error", "message": "Invalid source ID"}),
        _Resp(200, ValueError("not JSON")),
        requests.ConnectionError("down"),
    ],
)
def test_no_record_short_of_success(
    monkeypatch: pytest.MonkeyPatch, response: _Resp | Exception
) -> None:
    _with_response(monkeypatch, response)
    assert _skyportal_stored("https://fritz.example/api", "t")("GRB251013C") is None


def test_consume_asks_skyportal_for_the_stored_record(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """One GET per source answers both whether it exists and where it sits."""
    import circex.consume

    seen: dict[str, Any] = {}

    def fake_run(records: Any, **kwargs: Any) -> list[Any]:
        seen.update(kwargs)
        return []

    monkeypatch.setattr(circex.consume, "run", fake_run)
    _with_response(monkeypatch, _Resp(200, {"status": "success", "data": _RECORD}))
    result = CliRunner().invoke(
        app,
        [
            "consume",
            "--from-dir",
            str(tmp_path),
            "--live",
            "--url",
            "https://f/api",
            "--token",
            "t",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "exists" not in seen
    assert seen["stored"]("GRB251013C") == _RECORD
