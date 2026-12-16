import http.client
import json
import urllib.error

import pytest

import pull


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr(pull.time, "sleep", lambda seconds: None)


def test_funding_asks_again_after_a_rate_limit_and_stops_at_the_end_time(monkeypatch, quick):
    asked = []

    def info(body):
        asked.append(body)
        if len(asked) == 1:
            raise urllib.error.HTTPError(pull.INFO, 429, "Too Many Requests", {}, None)
        return [{"time": 1000, "fundingRate": "0.0001"}]

    monkeypatch.setattr(pull, "info", info)
    assert pull.hl_funding("BTC", 0, until=5000) == [{"time": 1000, "fundingRate": "0.0001"}]
    assert len(asked) == 2 and asked[-1]["endTime"] == 5000


def test_the_batch_skips_coins_already_pulled_writes_whole_files_and_reports_failures(tmp_path, monkeypatch, quick):
    answers = {"kPEPE": [{"time": 1000, "fundingRate": "0.0001"}], "TON": []}

    def info(body):
        if body["coin"] == "BAD":
            raise urllib.error.HTTPError(pull.INFO, 500, "Internal Server Error", {}, None)
        return answers[body["coin"]]

    monkeypatch.setattr(pull, "info", info)
    (tmp_path / "BTC.json").write_text("[1]")
    failed = pull.hl_funding_batch(["BTC", "kPEPE", "TON", "BAD"], 0, 5000, tmp_path)
    assert json.loads((tmp_path / "BTC.json").read_text()) == [1]
    assert json.loads((tmp_path / "kPEPE.json").read_text()) == answers["kPEPE"]
    assert json.loads((tmp_path / "TON.json").read_text()) == []
    assert list(failed) == ["BAD"]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["BTC.json", "TON.json", "kPEPE.json"]


def test_the_batch_command_takes_a_start_an_optional_end_and_the_coins():
    assert pull.batch_args(["2024-01-31", "--until", "2026-11-01", "kPEPE", "BTC"]) == (
        pull.ms("2024-01-31"), pull.ms("2026-11-01"), ["kPEPE", "BTC"])
    assert pull.batch_args(["2024-01-31", "BTC"]) == (pull.ms("2024-01-31"), None, ["BTC"])
    with pytest.raises(SystemExit):
        pull.batch_args(["2024-01-31", "--until", "2026-11-01"])
    with pytest.raises(SystemExit):
        pull.batch_args([])


def answers(monkeypatch, *outcomes):
    """info() answering with each outcome in turn (an exception is raised), and the bodies it was asked."""
    asked, left = [], list(outcomes)

    def info(body):
        asked.append(body)
        outcome = left.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(pull, "info", info)
    return asked


def test_funding_asks_again_on_a_gateway_error_or_a_dropped_connection_but_not_on_a_500(monkeypatch, quick):
    row = {"time": 1000, "fundingRate": "0.0001"}
    asked = answers(monkeypatch, urllib.error.HTTPError(pull.INFO, 503, "Unavailable", {}, None),
                    http.client.RemoteDisconnected("closed"), urllib.error.URLError(ConnectionResetError()), [row])
    assert pull.hl_funding("BTC", 0) == [row] and len(asked) == 4
    asked = answers(monkeypatch, urllib.error.HTTPError(pull.INFO, 500, "Internal Server Error", {}, None), [row])
    with pytest.raises(urllib.error.HTTPError):
        pull.hl_funding("BAD", 0)
    assert len(asked) == 1


def test_the_pull_stops_at_its_inclusive_end_and_on_a_full_page_that_brings_nothing_new(monkeypatch, quick):
    page = [{"time": t, "fundingRate": "0.0"} for t in range(500)]
    asked = answers(monkeypatch, page)
    assert len(pull.hl_funding("BTC", 0, until=499)) == 500 and len(asked) == 1
    asked = answers(monkeypatch, page, page)
    assert len(pull.hl_funding("BTC", 0)) == 500 and len(asked) == 2


def test_the_batch_finishes_the_other_coins_after_a_dropped_connection_or_a_garbled_answer(tmp_path, monkeypatch,
                                                                                           quick):
    row = {"time": 1000, "fundingRate": "0.0001"}
    answers(monkeypatch, *[ConnectionResetError()] * 6, json.JSONDecodeError("garbled", "", 0),
            http.client.IncompleteRead(b""), [row])
    failed = pull.hl_funding_batch(["RESET", "GARBLED", "CUT", "FINE"], 0, 5000, tmp_path)
    assert sorted(failed) == ["CUT", "GARBLED", "RESET"]
    assert json.loads((tmp_path / "FINE.json").read_text()) == [row]
