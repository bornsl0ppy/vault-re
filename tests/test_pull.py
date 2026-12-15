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
