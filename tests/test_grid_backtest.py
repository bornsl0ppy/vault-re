import pickle

import numpy as np
import pytest

import grid_backtest
from grid_backtest import (CAP, DAY, DEPTHS, ENTRY, FIRST_RUNG, HOLDOUT, MINUTE, TAKE_PROFIT, UNWIND_HOURS, Costs,
                           binance_symbol, deal, hl_coin, ms, pnl_lines, report)

FREE = Costs(taker=0.0, maker=0.0)
MIDNIGHT = 1_700_006_400_000


def bars(*rows):
    """Minute bars from (high, low, close), the first opening at MIDNIGHT."""
    return [(MIDNIGHT + i * MINUTE, high, low, close) for i, (high, low, close) in enumerate(rows)]


def first_rung_average():
    quantity = ENTRY / 100 + ENTRY * FIRST_RUNG / (100 * (1 - DEPTHS[0]))
    return ENTRY * (1 + FIRST_RUNG) / quantity, quantity


def test_take_profit_fills_only_once_a_minute_trades_above_it():
    target = 100 * (1 + TAKE_PROFIT)
    out = deal(bars((target - 1e-6, 99.9, 100.2), (target + 0.01, 100.1, 101.2)), MIDNIGHT - MINUTE, 100.0, 1.0, "hold", FREE)
    assert out["exit"] == "take-profit"
    assert out["end"] == MIDNIGHT + 2 * MINUTE
    assert out["rungs"] == 0
    assert out["equity"] == pytest.approx(1 + ENTRY * TAKE_PROFIT)


def test_a_rung_fills_below_its_price_and_the_take_profit_follows_the_new_average():
    rung = 100 * (1 - DEPTHS[0])
    average, quantity = first_rung_average()
    target = average * (1 + TAKE_PROFIT)
    out = deal(bars((100.0, rung - 0.01, rung + 0.1), (target + 0.01, rung, target)), MIDNIGHT - MINUTE, 100.0, 1.0, "hold", FREE)
    assert out["exit"] == "take-profit"
    assert out["rungs"] == 1
    assert out["equity"] == pytest.approx(1 + quantity * target - ENTRY * (1 + FIRST_RUNG))


def test_a_minute_that_reaches_a_rung_and_the_take_profit_fills_only_the_rung():
    out = deal(bars((102.0, 97.3, 100.0), (100.5, 99.5, 100.0)), MIDNIGHT - MINUTE, 100.0, 1.0, "hold", FREE)
    assert out["rungs"] == 1
    assert out["end"] == MIDNIGHT + 2 * MINUTE


def test_the_ladder_stops_where_the_position_costs_the_cap():
    out = deal(bars((100.0, 80.0, 80.5)), MIDNIGHT - MINUTE, 100.0, 1.0, "hold", FREE)
    assert out["peak"] == pytest.approx(CAP)
    assert out["rungs"] == 6
    assert out["exit"] == "delisted"


def test_unwind_sells_a_72nd_of_the_capped_position_at_each_hourly_close_under_the_average():
    path = [(MIDNIGHT, 100.0, 80.0, 86.0)] + [(MIDNIGHT + k * MINUTE, 86.5, 85.5, 86.0) for k in range(1, 120)]
    capped = deal(path[:1], MIDNIGHT - MINUTE, 100.0, 1.0, "hold", FREE, until=MIDNIGHT + MINUTE)["quantity"]
    out = deal(path, MIDNIGHT - MINUTE, 100.0, 1.0, "unwind", FREE, until=MIDNIGHT + 120 * MINUTE)
    assert out["exit"] == "open"
    assert out["quantity"] == pytest.approx(capped * (1 - 2 / UNWIND_HOURS))


def test_the_stop_sells_everything_at_the_first_close_under_its_line_once_capped():
    out = deal(bars((100.0, 80.0, 86.0), (86.0, 70.0, 75.0)), MIDNIGHT - MINUTE, 100.0, 1.0, "stop", FREE)
    assert out["exit"] == "stop"
    assert out["end"] == MIDNIGHT + 2 * MINUTE
    assert out["quantity"] == 0


def test_a_long_pays_positive_funding_on_its_position_at_each_print():
    out = deal(bars((100.5, 99.5, 100.0)), MIDNIGHT - MINUTE, 100.0, 1.0, "hold", FREE,
               prints=[(MIDNIGHT, 0.001)], until=MIDNIGHT + MINUTE)
    assert out["funding"] == pytest.approx(0.001 * ENTRY)
    assert out["equity"] == pytest.approx(1 - 0.001 * ENTRY)


def test_entries_and_forced_sales_pay_taker_while_rungs_and_take_profits_pay_maker():
    costs = Costs(taker=0.001, maker=0.0002)
    target = 100 * (1 + TAKE_PROFIT)
    out = deal(bars((target + 0.01, 99.9, 101.0)), MIDNIGHT - MINUTE, 100.0, 1.0, "hold", costs)
    assert out["fees"] == pytest.approx(ENTRY * 0.001 + ENTRY / 100 * target * 0.0002)
    gone = deal(bars((100.5, 99.5, 99.0)), MIDNIGHT - MINUTE, 100.0, 1.0, "hold", costs)
    assert gone["fees"] == pytest.approx(ENTRY * 0.001 + ENTRY / 100 * 99.0 * 0.001)


def test_equity_at_or_below_zero_is_ruin():
    out = deal(bars((100.0, 80.0, 86.0), (86.0, 1.0, 1.0)), MIDNIGHT - MINUTE, 100.0, 1.0, "hold", FREE)
    assert out["exit"] == "ruin"


def test_equity_is_marked_at_each_utc_midnight():
    path = [(MIDNIGHT - MINUTE, 100.5, 99.5, 99.0), (MIDNIGHT, 100.5, 99.5, 100.0)]
    out = deal(path, MIDNIGHT - 2 * MINUTE, 100.0, 1.0, "hold", FREE, until=MIDNIGHT + MINUTE)
    assert out["marks"] == [(MIDNIGHT, pytest.approx(1 - ENTRY * 0.01))]


@pytest.mark.parametrize("coin, symbol", [("kDOGS", "DOGSUSDT"), ("kNEIRO", "NEIROUSDT"), ("JELLY", "JELLYJELLYUSDT"),
                                          ("kPEPE", "1000PEPEUSDT"), ("ETH", "ETHUSDT")])
def test_hyperliquid_names_and_binance_symbols_map_both_ways(coin, symbol):
    assert binance_symbol(coin) == symbol
    assert hl_coin(symbol) == coin


def finished(start, end, before, equity, exit, marks=()):
    """A deal as run() returns it, made up."""
    return {"exit": exit, "end": end, "equity": equity, "rungs": 0, "peak": ENTRY, "fees": 0.0, "funding": 0.0,
            "lowest": min(before, equity), "marks": list(marks), "quantity": 0.0, "coin": "LUNAUSDT", "start": start,
            "before": before, "entry": 1.0}


def ruined_runs():
    start = HOLDOUT[0]
    centre = [finished(start, start + DAY, 1.0, 1.01, "take-profit"),
              finished(start + 2 * DAY, start + 4 * DAY, 1.01, -0.05, "ruin", marks=[(start + 3 * DAY, 0.6)])]
    return {"centre": centre, "hold": [finished(start, ms("2022-05-11"), 1.0, -0.2, "ruin")],
            "stop": [finished(start, start + DAY, 1.0, 0.9, "stop")]}, centre


@pytest.fixture
def no_market(monkeypatch):
    """No market data, and no alpha references wanted: both runs that use this were ruined."""
    monkeypatch.setattr(grid_backtest, "references", lambda days: pytest.fail("references read for a ruined run"))
    monkeypatch.setattr(grid_backtest, "market", lambda: {"names": [], "first": [], "last": []})


def test_a_run_ruined_on_its_second_deal_reports_ruined_where_nothing_is_left_to_measure(no_market):
    text = report(*ruined_runs(), *HOLDOUT)
    assert "nan" not in text
    assert "Sharpe ruined, vol ruined" in text and "G1 alpha over B and A, its DSR and luck bar: ruined" in text
    assert "G5 FAIL" in text and "G3 FAIL" in text
    assert "2020H1 -100%, 2020H2 ruined" in text
    assert "by year: 2020 -100%, 2021 ruined" in text
    assert "0.5 deals a day" in text and "in a deal 75% of the time" in text
    assert "FTX: ruined" in text.split("crash weeks, hold:")[1]


def test_the_report_mode_reprints_the_saved_holdout_beside_the_read(tmp_path, monkeypatch, no_market):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "cold_process").mkdir(parents=True)
    pickle.dump(ruined_runs(), open(tmp_path / "data" / "cold_process" / "grid_holdout_deals.pkl", "wb"))
    grid_backtest.reprint()
    assert "ruined" in (tmp_path / "data" / "cold_process" / "grid_holdout_report2.out").read_text()
    assert not (tmp_path / "data" / "cold_process" / "grid_holdout.out").exists()


def test_the_check_prints_the_deals_p_and_l_summed_and_compounded():
    summed, compounded = pnl_lines([0.1, 0.1], [0.1, -0.5])
    assert summed.endswith("vault +20.0% (realized, before fees), engine -40.0%")
    assert compounded.endswith("vault +21.0%, engine -45.0%")
