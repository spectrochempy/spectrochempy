"""Check stable identities for manual starts and reruns."""

import io
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / ".github/workflows/scripts")
)
import check_fork_preview_actor as actors  # noqa: E402


def response(login, actor_id):
    return io.BytesIO(json.dumps({"login": login, "id": actor_id}).encode())


@pytest.mark.parametrize(
    ("initial", "login", "trigger_id"),
    [
        ("2428474", "fernandezc", 2428474),
        ("2428474", "new-name", 2428474),
        ("2428474", "atravert", 10098314),
        ("10098314", "fernandezc", 2428474),
    ],
)
def test_authorized_starts_and_reruns(monkeypatch, initial, login, trigger_id):
    calls = []

    def request(url, token):
        calls.append((url, token))
        return response(login.upper(), trigger_id)

    monkeypatch.setattr(actors, "request", request)
    actors.authorize(initial, login, "token")
    assert calls == [(f"https://api.github.com/users/{login}", "token")]


def test_former_login_reassigned_to_another_account(monkeypatch):
    monkeypatch.setattr(actors, "request", lambda *_: response("fernandezc", 999))
    with pytest.raises(ValueError, match="Triggering actor"):
        actors.authorize("2428474", "fernandezc", "token")


def test_untrusted_original_actor_is_rejected_before_api(monkeypatch):
    monkeypatch.setattr(
        actors, "request", lambda *_: pytest.fail("unexpected API call")
    )
    with pytest.raises(ValueError, match="Initial actor"):
        actors.authorize("999", "fernandezc", "token")


@pytest.mark.parametrize(
    "login", ["", "../admin", "a/b", "a?x=1", "a@host", "-x", "x-"]
)
def test_invalid_login_does_not_make_an_api_request(monkeypatch, login):
    monkeypatch.setattr(
        actors, "request", lambda *_: pytest.fail("unexpected API call")
    )
    with pytest.raises(ValueError, match="Invalid triggering"):
        actors.authorize("2428474", login, "token")


@pytest.mark.parametrize(
    "payload",
    [{"login": "other", "id": 2428474}, {"login": "atravert", "id": True}, {}],
)
def test_invalid_api_response_fails_closed(monkeypatch, payload):
    monkeypatch.setattr(
        actors, "request", lambda *_: io.BytesIO(json.dumps(payload).encode())
    )
    with pytest.raises(ValueError, match="Triggering actor"):
        actors.authorize("2428474", "atravert", "token")


def test_api_failure_fails_closed(monkeypatch):
    def failure(*_):
        raise OSError("API unavailable")

    monkeypatch.setattr(actors, "request", failure)
    with pytest.raises(OSError, match="unavailable"):
        actors.authorize("2428474", "atravert", "token")
