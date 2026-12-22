import numpy as np
import pytest

from stats import log_drawdown_ok, spanning_allocation


def synthetic_pair(sr_c, sr_v, rho, vol_c=0.17, vol_v=0.40, n=1696, seed=42):
    """Exact-moment synthetic daily returns matching target annualized SR, vol, and correlation."""
    rng = np.random.default_rng(seed)
    z1, z2 = rng.standard_normal(n), rng.standard_normal(n)
    z1 = (z1 - z1.mean()) / z1.std(ddof=1)
    z2 = z2 - z2.mean()
    z2 = z2 - z1 * (z1 @ z2) / (z1 @ z1)
    z2 = z2 / z2.std(ddof=1)
    v_unit = z1
    c_unit = rho * z1 + np.sqrt(1.0 - rho ** 2) * z2
    v = sr_v * vol_v / 365.0 + (vol_v / np.sqrt(365.0)) * v_unit
    c = sr_c * vol_c / 365.0 + (vol_c / np.sqrt(365.0)) * c_unit
    return c, v


def test_log_drawdown_catches_compounded_loss_and_hard_stop():
    # A 35% drawdown at ~25-30% vol would pass old linear 2.5*vol (75%!), but fails v2's 30% hard stop
    r = np.zeros(365)
    r[10] = -0.35
    r[11:] = np.where(np.arange(354) % 2 == 0, 0.015, -0.015 / 1.015)
    res = log_drawdown_ok(r)
    assert not res["passed"] and res["drawdown"] == pytest.approx(0.35, abs=1e-4) and not res["ruined"]


def test_log_drawdown_caps_horizon_at_three_years():
    rng = np.random.default_rng(1)
    short = rng.normal(0.0, 0.005, 365 * 3)
    long = np.concatenate([short, rng.normal(0.0, 0.005, 365 * 5)])
    assert log_drawdown_ok(long, vol_log=0.15)["limit"] == pytest.approx(
        log_drawdown_ok(short, vol_log=0.15)["limit"], rel=1e-12
    )
    assert log_drawdown_ok(long, vol_log=0.15)["effective_years"] == pytest.approx(3.0)


def test_log_drawdown_frozen_vol_blocks_crash_vol_inflation():
    # A 20% crash on a normally 10% vol strategy inflates realized vol so realized check passes,
    # while frozen 10% backtest vol catches it (-ln(0.80) = 0.223 > 2.0 * 0.10 * 1.0 = 0.20)
    r = np.full(365, 0.0005)
    r[100] = -0.20
    realized = log_drawdown_ok(r)
    frozen = log_drawdown_ok(r, vol_log=0.10)
    assert realized["passed"] and not frozen["passed"]


def test_log_drawdown_handles_ruin_and_flat_series():
    ruined = log_drawdown_ok(np.array([0.01, -1.0, 0.0]))
    assert not ruined["passed"] and ruined["ruined"] and ruined["drawdown"] == 1.0
    flat = log_drawdown_ok(np.zeros(100))
    assert flat["passed"] and flat["drawdown"] == 0.0


def test_spanning_allocation_matches_repick_and_blocks_btc_convexity():
    repick, vote = synthetic_pair(sr_c=0.67, sr_v=1.25, rho=0.24, vol_c=0.17, vol_v=0.40)
    res = spanning_allocation(repick, vote)
    assert res["w_risk"] == pytest.approx(0.2536, abs=1e-3)
    assert res["w_dollars"] == pytest.approx(0.444, abs=1e-2)
    assert not res["flat_incumbent"]

    btc_hl, vote_hl = synthetic_pair(sr_c=0.35, sr_v=1.41, rho=0.51, vol_c=0.25, vol_v=0.40)
    res_btc = spanning_allocation(btc_hl, vote_hl)
    assert res_btc["w_risk"] == 0.0 and res_btc["w_dollars"] == 0.0


def test_spanning_allocation_rejects_negative_candidate_even_when_incumbent_is_negative():
    bad_c, bad_v = synthetic_pair(sr_c=-0.10, sr_v=-1.0, rho=0.5)
    res = spanning_allocation(bad_c, bad_v)
    assert res["w_risk"] == 0.0 and res["w_dollars"] == 0.0


def test_spanning_allocation_flat_incumbent_fallback():
    c, _ = synthetic_pair(sr_c=1.2, sr_v=0.0, rho=0.0, vol_c=0.20, vol_v=0.20)
    res = spanning_allocation(c, np.zeros_like(c))
    assert res["flat_incumbent"] and res["beta"] == 0.0 and res["w_risk"] == 1.0 and res["t_hac"] > 1.65


def test_spanning_allocation_exact_copy_of_incumbent_gets_zero_weight_and_zero_t_hac():
    for seed in range(50):
        rng = np.random.default_rng(seed)
        incumbent = rng.normal(0.001, 0.015, 570)
        res = spanning_allocation(incumbent, incumbent)
        assert res["w_risk"] == 0.0 and res["w_dollars"] == 0.0 and res["t_hac"] == 0.0


def test_log_drawdown_flat_series_is_positive_zero():
    res = log_drawdown_ok(np.zeros(100))
    assert f"{res['log_drawdown']:.3f}" == "0.000" and f"{res['drawdown']:.3f}" == "0.000"


def test_log_drawdown_rejects_nan_returns():
    with pytest.raises(ValueError, match="NaN"):
        log_drawdown_ok(np.array([0.01, np.nan, 0.0]), vol_log=0.20)
