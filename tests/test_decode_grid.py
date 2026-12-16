import json

import pytest

from decode_grid import long_fills, trades


def fill(kind, side, start, size, px, time, pnl=0.0):
    return {"coin": "IP", "dir": kind, "side": side, "startPosition": str(start), "sz": str(size), "px": str(px),
            "time": time, "closedPnl": str(pnl), "oid": time}


def saved(tmp_path, monkeypatch, fills):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "grid").mkdir(parents=True)
    (tmp_path / "data" / "grid" / "fills_ordered.json").write_text(json.dumps(fills))
    return "grid"


def test_an_entry_closed_by_a_settlement_is_one_closed_losing_deal(tmp_path, monkeypatch):
    name = saved(tmp_path, monkeypatch, [fill("Open Long", "B", 0, 100, 1.0, 1),
                                         fill("Settlement", "A", 100, 100, 0.3, 2, pnl=-70.0)])
    done, still_open = trades(long_fills(name))
    assert len(done) == 1 and still_open == []
    assert done[0]["end"] == 2
    assert sum(p for _, _, p in done[0]["sells"]) == -70.0


def test_a_fill_of_an_unknown_kind_raises(tmp_path, monkeypatch):
    name = saved(tmp_path, monkeypatch, [fill("Open Long", "B", 0, 100, 1.0, 1),
                                         fill("Liquidated Cross Long", "A", 100, 100, 0.5, 2)])
    with pytest.raises(ValueError, match="Liquidated Cross Long"):
        long_fills(name)
