import re
from pathlib import Path

import numpy as np
import pytest

import repick_hl_read
from backtest import FAMILY, ms
from repick_hl_read import (FEE, GATED, GUARD, REPORTED, RETURNS, SLOTS, basket, distance, holders, max_leverages,
                            preflight, publish, report, split, stale, stopped, trade_limited, venue_funding)
from repick_read import trade
from rule import DAY


def test_with_no_limit_and_no_liquidation_it_trades_as_repick_read():
    rng = np.random.default_rng(5)
    aim, moves, funding = rng.normal(0, 2, 400), rng.normal(0, 0.05, 400), rng.normal(0, 3e-4, 400)
    member = np.repeat(rng.random(40) < 0.6, 10)
    ours, our_leverage, bound, liquidated = trade_limited(aim, moves, funding, 0.0005, member)
    theirs, their_leverage = trade(aim, moves, funding, 0.0005, member)
    assert ours.tolist() == theirs.tolist() and our_leverage.tolist() == their_leverage.tolist()
    assert not bound.any() and not liquidated.any()


def three_times(side, maximum, move):
    """A 3x position (aim 5, limit 3) whose first night moves `move` against it inside the day and closes 5% against
    it, then a quiet night."""
    against = np.array([-0.05, 0.0]) * side
    hurt = np.array([-move, 0.0])
    return trade_limited(np.array([5.0, 5.0]) * side, against, np.zeros(2), 0.001, np.ones(2, bool), limit=3.0,
                         liquidate=True, fall=np.minimum(hurt, 0) if side > 0 else np.zeros(2),
                         rise=-np.minimum(hurt, 0) if side < 0 else np.zeros(2), margin=1 / (2 * maximum))


@pytest.mark.parametrize("side", [1, -1])
def test_a_3x_position_moved_30_percent_against_inside_the_day_is_liquidated_at_10x_and_survives_at_20x(side):
    assert distance(3.0, 0.05, True) == pytest.approx(0.2982, abs=1e-4)
    assert distance(3.0, 0.025, True) == pytest.approx(0.3162, abs=1e-4)
    returns, leverage, _, liquidated = three_times(side, 10, 0.30)
    assert returns[0] == -1.0 and liquidated.tolist() == [True, False]
    assert leverage[1] == 3.0 * side and returns[1] == pytest.approx(-0.001 * 3.0)      # back in from flat
    returns, _, _, liquidated = three_times(side, 20, 0.30)
    assert not liquidated.any()
    assert returns[0] == pytest.approx(-0.05 * 3.0 - 0.001 * 3.0)


def test_a_winding_down_position_that_drifted_past_the_limit_is_cut_back_to_it():
    returns, leverage, bound, _ = trade_limited(np.array([5.0, 5.0]), np.array([-0.1, 0.0]), np.zeros(2), 0.0,
                                                np.array([True, False]), limit=3.0)
    assert 3.0 * 0.9 / (1 + returns[0]) > 3.0                    # drifted to 3.86x by the close
    assert leverage.tolist() == [3.0, 3.0] and bound.tolist() == [True, True]


def test_a_day_past_minus_100_percent_ruins_the_basket_at_minus_1():
    daily = np.r_[0.01, np.full(11, -1.0).sum() / SLOTS, 0.02, -0.01]
    assert stopped(daily).tolist() == [0.01, -1.0, 0.0, 0.0]


def test_a_day_that_liquidates_11_or_more_open_slots_ruins_the_basket_and_fails_k2():
    markets, c, members, maxima = made_up_read()
    members["2024-06"] = {f"C{i}USDT" for i in range(12)}
    day = ms("2024-06-10")
    for market in markets.values():
        market.trend[(market.days >= ms("2024-06-01")) & (market.days <= day)] = 2.0
        market.worst_fall[market.days == day] = -0.99
    days, daily, coins = basket(markets, c, members, maxima, REPORTED[1])
    assert sum(r["liquidated"][r["days"] == day].sum() for r in coins.values()) >= 11
    k = np.flatnonzero(days == day)[0]
    assert daily[k] == -1.0 and not daily[k + 1:].any()
    text = "\n".join(report(markets, c, members, maxima)[0])
    assert "FAIL  K2" in text and "ruined on 2024-06-10" in text
    assert not re.search(r"\bnan\b|\binf\b", text)


def test_a_night_falls_back_to_binance_funding_unless_it_has_exactly_24_prints_whatever_their_rate():
    market = Market(0)
    market.funding_count["hl"][:4] = [24, 0, 23, 25]
    market.funding["hl"][:4] = [0.0, 0.0, 0.002, 0.003]
    funding, short = venue_funding(market, np.arange(len(market.days)) < 4, np.ones(4, bool))
    assert funding.tolist() == [0.0, *market.funding["binance"][1:4]]
    assert short.tolist() == [False, True, True, True]


def test_the_maximum_leverage_is_found_through_the_symbol_map():
    universe = [{"name": "kPEPE", "maxLeverage": 10}, {"name": "kNEIRO", "maxLeverage": 5}, {"name": "ETH", "maxLeverage": 25}]
    assert max_leverages(universe, ["1000PEPEUSDT", "NEIROUSDT", "ETHUSDT", "YFIUSDT"]) == {
        "1000PEPEUSDT": 10, "NEIROUSDT": 5, "ETHUSDT": 25}


class Market:
    """A made-up CoinMarket: one night a day from 2020-12-01 to `last` with what basket() reads."""

    def __init__(self, seed, last="2026-10-31"):
        rng = np.random.default_rng(seed)
        self.days = np.arange(ms("2020-12-01"), ms(last) + DAY, DAY)
        n = len(self.days)
        self.day_return = rng.normal(0, 0.05, n)
        self.trend = rng.normal(0, 1, n)
        self.funding = {"binance": rng.normal(1e-4, 2e-4, n), "hl": rng.normal(1e-4, 2e-4, n)}
        self.funding_count = {"hl": np.where(rng.random(n) < 0.01, 20, 24)}
        self.worst_fall = np.minimum(self.day_return, 0) - rng.exponential(0.05, n)
        self.worst_rise = np.maximum(self.day_return, 0) + rng.exponential(0.05, n)
        self.family_trend = {}

    def between(self, first, last):
        return (self.days >= ms(first)) & (self.days <= ms(last))

    def x(self, volume, fast=48, slow=480):
        return self.family_trend.get((fast, slow), self.trend) * fast / 48


def made_up_read():
    symbols = [f"C{i}USDT" for i in range(13)]
    months = [f"{y}-{m:02d}" for y in range(2021, 2027) for m in range(1, 13) if f"{y}-{m:02d}" <= "2026-10"]
    members = {m: {symbols[(i + k) % 12] for k in range(10)} for i, m in enumerate(months)}
    markets = {s: Market(i) for i, s in enumerate(symbols)}
    c = {("perp", f): 3.0 for f in FAMILY}
    return markets, c, members, {s: (10 if i % 2 else 20) for i, s in enumerate(symbols)}


def test_the_read_reports_every_registered_line_on_made_up_markets():
    lines, (days, returns) = report(*made_up_read())
    text = "\n".join(lines)
    assert not re.search(r"\bnan\b|\binf\b", text)
    assert days[0] == ms("2021-01-01") and days[-1] == ms(REPORTED[1]) and len(returns) == len(days)
    assert "2024-1 (151 nights)" in text and "2024-2 (184 nights)" in text and "2025-1 (181 nights)" in text
    assert "2025-2 (54 nights)" in text
    assert re.search(r"liquidations: [1-9]", text) and "ruined on" not in text
    for label in ("K1 profitable", "K2 worst drawdown", "without the 5 best days", "P&L", "funding paid",
                  "the limit bound", "liquidations", "gross exposure", "skew", "limit min(2x, max/2)", "no limit",
                  "family at base costs", "on Binance funding", "reported 2025-08-24 to 2026-10-30",
                  "reported 2025-08-24 to 2026-10-30: the limit bound", "== gates K1-K2"):
        assert label in text, label


def test_the_p_and_l_split_adds_up_to_the_basket():
    days, daily, coins = basket(*made_up_read(), REPORTED[1])
    parts = split(coins, *GATED)
    assert set(parts) == {"price", "funding", "fees", "liquidations"}
    assert sum(parts.values()) == pytest.approx(daily[(days >= ms(GATED[0])) & (days <= ms(GATED[1]))].sum())


def test_the_coins_holding_a_position_from_the_switch_include_one_winding_down():
    markets, c, members, maxima = made_up_read()
    markets["C0USDT"].trend[:] = 1.0
    dropped = {m: (s | {"C0USDT"} if m < "2024-02" else s - {"C0USDT"}) for m, s in members.items()}
    _, _, coins = basket(markets, c, dropped, maxima, REPORTED[1], ceiling=None, liquidate=False, hl=False)
    assert "C0USDT" in holders(coins) and "C12USDT" not in holders(coins)


def test_only_held_coins_need_hourly_ranges_and_a_held_coin_without_them_stops_the_book():
    markets, c, members, maxima = made_up_read()
    members = {m: s - {"C9USDT"} if m >= "2023-01" else s for m, s in members.items()}
    markets["C9USDT"].worst_fall = markets["C9USDT"].worst_rise = None
    _, _, coins = basket(markets, c, members, maxima, REPORTED[1])
    assert "C9USDT" not in holders(coins)                  # flat from the switch: no ranges needed
    markets["C3USDT"].worst_fall = markets["C3USDT"].worst_rise = None
    with pytest.raises(ValueError, match="hourly lows and highs"):
        basket(markets, c, members, maxima, REPORTED[1])


def test_a_liquidation_check_without_hourly_lows_and_highs_raises():
    with pytest.raises(ValueError, match="hourly lows and highs"):
        trade_limited(np.ones(2), np.zeros(2), np.zeros(2), 0.0, np.ones(2, bool), liquidate=True)
    returns, _, _, _ = trade_limited(np.zeros(2), np.zeros(2), np.zeros(2), 0.0, np.zeros(2, bool), liquidate=True)
    assert returns.tolist() == [0.0, 0.0]


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    """A made-up read whose inputs are ready: the listing on the fixed map and every held coin's funding pulled."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(repick_hl_read, "hl_listings", lambda: {"DOGSUSDT": (0, 1), "NEIROUSDT": (0, 1)})
    (tmp_path / "data" / "hl_funding").mkdir(parents=True)
    for i in range(13):
        (tmp_path / "data" / "hl_funding" / f"C{i}.json").write_text("[]")
    return made_up_read()


def test_the_read_refuses_to_start_on_a_listing_still_keyed_by_the_old_symbol_map(prepared, monkeypatch):
    assert stale({"1000NEIROUSDT": (0, 1), "ETHUSDT": (0, 1)}) == ["1000NEIROUSDT"]
    monkeypatch.setattr(repick_hl_read, "hl_listings", lambda: {"1000NEIROUSDT": (0, 1), "ETHUSDT": (0, 1)})
    with pytest.raises(SystemExit, match=r"1000NEIROUSDT -> NEIROUSDT") as refusal:
        preflight(*prepared)
    assert "DOGS" not in str(refusal.value)


def test_the_read_refuses_to_start_when_a_held_coin_has_no_funding_file_but_takes_an_empty_one(prepared):
    preflight(*prepared)
    (Path("data/hl_funding") / "C3.json").unlink()
    with pytest.raises(SystemExit, match=r"no Hyperliquid funding pulled for C3\b"):
        preflight(*prepared)


def test_the_read_refuses_to_start_when_a_coin_held_from_the_switch_has_no_maximum_leverage(prepared):
    markets, c, members, maxima = prepared
    del maxima["C3USDT"]
    with pytest.raises(SystemExit, match="C3USDT"):
        preflight(markets, c, members, maxima)


def test_the_held_coins_are_those_of_every_family_member(prepared):
    markets, c, members, maxima = prepared
    members = {m: s | {"C0USDT"} if m <= "2023-11" else s - {"C0USDT"} for m, s in members.items()}
    coin = markets["C0USDT"]
    coin.trend = np.where(coin.days < ms("2023-12-05"), 1.0, -1.0)           # winds down, then closes on a flip
    coin.family_trend[36, 480] = np.ones(len(coin.days))                     # winds down for good
    alone = holders(basket(markets, c, members, maxima, REPORTED[1], fee=FEE, ceiling=None, liquidate=False,
                           hl=False)[2])
    assert "C0USDT" not in alone and "C0USDT" in preflight(markets, c, members, maxima)
    del maxima["C0USDT"]
    with pytest.raises(SystemExit, match="C0USDT"):
        preflight(markets, c, members, maxima)


def crashed(markets, day):
    """Every coin long and moving 99% against itself on `day`: a ruin."""
    for market in markets.values():
        market.trend[(market.days >= ms(day) - 20 * DAY) & (market.days <= ms(day))] = 2.0
        market.day_return[market.days == ms(day)] = -0.99
        market.worst_fall[market.days == ms(day)] = -0.995


@pytest.mark.parametrize("day", ["2023-06-10", "2024-02-01"])
def test_a_book_ruined_before_the_gated_nights_or_on_the_first_reports_the_ruin_and_nothing_it_cannot_measure(day):
    markets, c, members, maxima = made_up_read()
    members = {m: {f"C{i}USDT" for i in range(12)} for m in members}
    crashed(markets, day)
    text = "\n".join(report(markets, c, members, maxima)[0])
    assert f"ruined on {day}" in text and "FAIL  K1" in text and "FAIL  K2" in text
    assert "family at base costs: 48/480h ruined" in text
    assert not re.search(r"\bnan\b|\binf\b", text)


def test_a_coin_whose_only_gated_night_closed_its_wind_down_is_still_listed():
    markets, c, members, maxima = made_up_read()
    members = {m: s | {"C0USDT"} if m <= "2024-01" else s - {"C0USDT"} for m, s in members.items()}
    coin = markets["C0USDT"]
    coin.trend = np.where(coin.days < ms(GATED[0]), 1.0, -1.0)
    lines = report(markets, c, members, maxima)[0]
    assert any(line.startswith("  C0 (C0USDT): ") and "over 0 held nights" in line for line in lines)


def test_the_read_saves_its_returns_and_output_before_showing_anything(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    publish(["== a read", "K1 PASS"], (np.array([1, 2]), np.array([0.01, -0.02])))
    assert GUARD.read_text() == "== a read\nK1 PASS\n" and capsys.readouterr().out == "== a read\nK1 PASS\n"
    assert np.load(RETURNS)["returns"].tolist() == [0.01, -0.02]
