import json
import types

import numpy as np
import pytest

from coins_read import CoinMarket, by_day, holding, mixed

DAY, HOUR = 86_400_000, 3_600_000
T0 = 1_700_006_400_000                              # 2023-11-15 00:00 UTC


def archive(tmp_path, monkeypatch, hours=240, start=T0):
    """A made-up Binance archive for FOOUSDT under tmp_path, the working folder: hourly bars from `start` and funding
    every 8 hours. Returns the bars' open times."""
    monkeypatch.chdir(tmp_path)
    opens = start + np.arange(hours) * HOUR
    root = tmp_path / "data" / "binance_um"
    (root / "1h").mkdir(parents=True)
    np.savez(root / "1h" / "FOOUSDT.npz", open_time=opens, close=100 + np.arange(hours) / 10,
             quote_volume=np.full(hours, 1e6))
    (root / "funding").mkdir()
    np.savez(root / "funding" / "FOOUSDT.npz", time=opens[::8], rate=np.full(len(opens[::8]), 1e-4))
    return opens


def ranges(tmp_path, times, high, low):
    (tmp_path / "data" / "binance_um" / "1h_range").mkdir()
    np.savez(tmp_path / "data" / "binance_um" / "1h_range" / "FOOUSDT.npz", open_time=times, high=high, low=low)


def hl_prints(tmp_path, times, rates):
    (tmp_path / "data" / "hl_funding").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "hl_funding" / "FOO.json").write_text(json.dumps(
        [{"coin": "FOO", "fundingRate": str(r), "premium": "0.0", "time": int(t)} for t, r in zip(times, rates)]))


def test_holding_btc_earns_each_day_from_one_midnight_close_to_the_next():
    prices = np.array([100.0, 110.0, 99.0])
    btc = types.SimpleNamespace(first_open=0, close=np.repeat(prices, 24))
    days = np.arange(1, 4) * DAY
    assert holding({"BTCUSDT": btc}, days) == pytest.approx([0.1, -0.1])


def test_by_day_averages_the_coins_present_each_day():
    days, values = by_day([{1: 0.1, 2: 0.3}, {2: 0.1, 3: -0.2}])
    assert days.tolist() == [1, 2, 3]
    assert values == pytest.approx([0.1, 0.2, -0.2])


def test_a_mix_with_an_uncorrelated_equal_sharpe_series_lifts_the_sharpe():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0.001, 0.01, 5000), rng.normal(0.002, 0.02, 5000)
    sharpe = lambda r: r.mean() / r.std() * np.sqrt(365)
    assert mixed(b, a) > sharpe(a)


def test_hourly_hyperliquid_funding_sums_into_the_holding_day(tmp_path, monkeypatch):
    opens = archive(tmp_path, monkeypatch)
    rates = (np.arange(len(opens)) + 1) * 1e-6
    hl_prints(tmp_path, opens + 49, rates)
    m = CoinMarket("FOOUSDT")
    held = [(opens >= d + 2 * HOUR) & (opens < d + 26 * HOUR) for d in m.days]      # from one 02:00 fill to the next
    assert m.funding["hl"] == pytest.approx([rates[h].sum() for h in held])
    assert m.funding_count["hl"].tolist() == [24] * len(m.days)


def test_a_night_is_missing_or_partial_by_its_count_of_prints_not_by_a_zero_sum(tmp_path, monkeypatch):
    opens = archive(tmp_path, monkeypatch)
    night = lambda k: (opens >= T0 + k * DAY + 2 * HOUR) & (opens < T0 + k * DAY + 26 * HOUR)
    keep = ~night(1)
    keep[np.flatnonzero(night(2))[5]] = False
    rates = np.where(night(0), 0.0, 1e-5)
    hl_prints(tmp_path, opens[keep] + 49, rates[keep])
    m = CoinMarket("FOOUSDT")
    assert m.funding["hl"][:2].tolist() == [0.0, 0.0]
    assert m.funding_count["hl"][:4].tolist() == [24, 0, 23, 24]


def test_a_coin_without_pulled_hyperliquid_funding_has_no_prints_on_any_night(tmp_path, monkeypatch):
    archive(tmp_path, monkeypatch)
    m = CoinMarket("FOOUSDT")
    assert np.all(m.funding_count["hl"] == 0) and np.all(m.funding["hl"] == 0.0)


def test_a_print_stamped_before_its_hour_is_refused(tmp_path, monkeypatch):
    opens = archive(tmp_path, monkeypatch)
    hl_prints(tmp_path, np.r_[opens[:50] + 49, opens[50] - 1], np.full(51, 1e-5))
    with pytest.raises(ValueError, match="before their hour"):
        CoinMarket("FOOUSDT")


def test_a_nights_extremes_come_from_the_24_bars_after_its_fill_and_no_others(tmp_path, monkeypatch):
    opens = archive(tmp_path, monkeypatch)
    times = np.arange(opens[0] - 5 * HOUR, opens[-1] + 48 * HOUR + 1, HOUR)          # starts before, ends after
    close = 100 + (times - opens[0]) / HOUR / 10
    high, low = close + 0.05, close - 0.05
    at = lambda t: np.flatnonzero(times == t)[0]
    fill = T0 + 2 * DAY + HOUR                          # night 2's fill bar, opening at 01:00
    low[at(fill)] = 50.0                                # it ends night 1
    low[at(fill + 24 * HOUR)] = 60.0                    # the last bar of night 2
    high[at(fill + HOUR)] = 200.0                       # the first
    high[at(fill + 25 * HOUR)] = 300.0                  # the first of night 3
    low[times > opens[-1]] = 1.0
    ranges(tmp_path, times, high, low)
    m = CoinMarket("FOOUSDT")
    assert m.worst_fall is None and m.worst_rise is None
    m.load_ranges()
    k = np.flatnonzero(m.days == T0 + 2 * DAY)[0]
    entry = m.close[m.fill]
    assert m.worst_fall[k] == pytest.approx(60.0 / entry[k] - 1)
    assert m.worst_rise[k] == pytest.approx(200.0 / entry[k] - 1)
    assert m.worst_fall[k - 1] == pytest.approx(50.0 / entry[k - 1] - 1)
    assert m.worst_rise[k + 1] == pytest.approx(300.0 / entry[k + 1] - 1)
    assert np.all(m.worst_fall > -0.6)


def test_hourly_highs_and_lows_are_read_to_the_end_of_a_given_day_by_default_2026_11_25_or_without_a_cutoff(
        tmp_path, monkeypatch):
    start = 1_795_132_800_000                           # 2026-11-20 00:00 UTC
    opens = archive(tmp_path, monkeypatch, start=start)
    low = 100 + np.arange(len(opens)) / 10 - 0.05
    night = start + 5 * DAY                             # 2026-11-25: its bars run to 01:00 on the 26th
    low[opens == night - 2 * HOUR] = 90.0
    low[opens == night + 23 * HOUR] = 80.0
    low[opens == night + 24 * HOUR] = 50.0
    ranges(tmp_path, opens, low + 0.1, low)
    m = CoinMarket("FOOUSDT")
    k = np.flatnonzero(m.days == night)[0]
    entry = m.close[m.fill]
    m.load_ranges()
    assert m.worst_fall[k] == pytest.approx(80.0 / entry[k] - 1)
    m.load_ranges(None)
    assert m.worst_fall[k] == pytest.approx(50.0 / entry[k] - 1)
    m.load_ranges("2026-11-24")
    assert m.worst_fall[k] == pytest.approx(m.close[m.fill[k] + 1] / entry[k] - 1)      # no bar read: the closes
    assert m.worst_fall[k - 1] == pytest.approx(90.0 / entry[k - 1] - 1)
