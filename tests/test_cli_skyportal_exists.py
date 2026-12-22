"""Tests for the CLI's SkyPortal existence check (circex/cli.py `_skyportal_exists`)."""

from __future__ import annotations

from typing import Any

import pytest
import requests

from circex.cli import _skyportal_exists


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
