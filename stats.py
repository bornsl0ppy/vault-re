"""Alpha and deflated Sharpe ratio of daily returns: alpha is what is left after least-squares exposure to reference
returns; the deflated Sharpe ratio (Bailey and Lopez de Prado 2014) uses an AR(1)-prewhitened Newey-West effective
sample. Sharpe ratios are per day inside, annualized with 365 days on the way out."""
import numpy as np
from scipy.stats import norm

EULER_GAMMA = 0.5772


def alpha(returns, references):
    """Returns minus their least-squares exposure to the references; the intercept stays in."""
    reference = np.column_stack(references)
    exposures = np.linalg.lstsq(reference - reference.mean(0), returns, rcond=None)[0]
    return returns - reference @ exposures, exposures


def deflated_sharpe(series, trials):
    """Annual Sharpe, effective sample, annual luck bar and DSR of a daily series after `trials` tries."""
    n = len(series)
    centered = series - series.mean()
    squares = centered @ centered
    effective = squares / long_run_variance(centered)
    sharpe = series.mean() / np.sqrt(squares / (n - 1))
    standardized = centered / np.sqrt(squares / n)
    skewness, kurtosis = (standardized ** 3).mean(), (standardized ** 4).mean()
    error = np.sqrt((1 - skewness * sharpe + (kurtosis - 1) / 4 * sharpe ** 2) / (effective - 1))
    luck = 0.0 if trials == 1 else ((1 - EULER_GAMMA) * norm.isf(1 / trials) +
                                    EULER_GAMMA * norm.isf(1 / (trials * np.e))) / np.sqrt(effective)
    return dict(sharpe=sharpe * np.sqrt(365), effective=effective, luck=luck * np.sqrt(365),
                dsr=norm.cdf((sharpe - luck) / error))


def long_run_variance(centered):
    """AR(1)-prewhitened Newey-West variance (Andrews and Monahan 1992, persistence capped at 0.97)."""
    denom = centered[:-1] @ centered[:-1]
    if denom == 0:
        return 0.0
    persistence = np.clip(centered[1:] @ centered[:-1] / denom, -0.97, 0.97)
    residuals = centered[1:] - persistence * centered[:-1]
    lags = int(np.floor(4 * (len(centered) / 100) ** (2 / 9)))
    total = residuals @ residuals
    for lag in range(1, lags + 1):
        total += 2 * (1 - lag / (lags + 1)) * (residuals[lag:] @ residuals[:-lag])
    return max(0.0, total / len(residuals) / (1 - persistence) ** 2)


def log_drawdown_ok(returns, *, vol_log=None, k=2.0, max_horizon_years=3.0, hard_stop=0.30):
    """Testing Bar v2 scale-invariant log-drawdown gate:
        -ln(1 - DD) <= k * vol_log * sqrt(min(T, max_horizon_years))
    plus a hard capital stop (DD <= hard_stop) and zero ruin.
    Pass `vol_log` (frozen pre-registered annualized log-return vol) for live/forward tripwires."""
    r = np.asarray(returns, dtype=float)
    if np.isnan(r).any():
        raise ValueError("returns contain NaN")
    horizon_years = len(r) / 365.0
    if len(r) == 0:
        return dict(passed=True, drawdown=0.0, log_drawdown=0.0, limit=0.0,
                    vol_log=0.0 if vol_log is None else float(vol_log),
                    horizon_years=0.0, effective_years=0.0, ruined=False)
    ruined = bool(np.any(r <= -1.0))
    if ruined:
        eff = min(horizon_years, max_horizon_years)
        v = np.nan if vol_log is None else float(vol_log)
        return dict(passed=False, drawdown=1.0, log_drawdown=np.inf,
                    limit=(k * v * np.sqrt(eff)) if np.isfinite(v) else np.nan,
                    vol_log=v, horizon_years=horizon_years, effective_years=eff, ruined=True)
    equity = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(np.concatenate([[1.0], equity]))[1:]
    drawdown = float(max(0.0, -(equity / peak - 1.0).min()))
    drawdown = 0.0 if drawdown == 0 else drawdown
    log_dd = (0.0 if drawdown == 0 else float(-np.log(1.0 - drawdown))) if drawdown < 1.0 else np.inf
    if vol_log is None:
        log_r = np.log1p(r)
        v = float(log_r.std(ddof=1) * np.sqrt(365)) if len(log_r) > 1 else 0.0
    else:
        v = float(vol_log)
    eff = min(horizon_years, max_horizon_years)
    limit = float(k * v * np.sqrt(eff))
    passed = (drawdown <= hard_stop + 1e-12) and (log_dd <= limit + 1e-12)
    return dict(passed=bool(passed), drawdown=drawdown, log_drawdown=log_dd, limit=limit,
                vol_log=v, horizon_years=horizon_years, effective_years=eff, ruined=False)


def hac_t_stat(series):
    """One-sided HAC t-statistic of the sample mean using `long_run_variance`."""
    x = np.asarray(series, dtype=float)
    if len(x) < 2:
        return 0.0
    lrv = long_run_variance(x - x.mean())
    if lrv <= 0:
        return 0.0
    return float(x.mean() / np.sqrt(lrv / len(x)))


def spanning_allocation(candidate, incumbent, *, flat_vol_floor=0.01):
    """Testing Bar v2 Markowitz / Huberman-Kandel portfolio slice alongside `incumbent`.
    Requires positive standalone candidate Sharpe (SR_c > 0) and computes equal-risk weight `w_risk`,
    volatility-adjusted capital weight `w_dollars`, spanning residual `residual`, and its HAC t-stat.
    When `incumbent` annualized volatility is below `flat_vol_floor` (e.g. 100% USDC), sets beta = 0
    and evaluates `candidate` standalone."""
    c = np.asarray(candidate, dtype=float)
    v = np.asarray(incumbent, dtype=float)
    if len(c) != len(v):
        raise ValueError("candidate and incumbent must have the same length")
    vol_c = float(c.std(ddof=1) * np.sqrt(365)) if len(c) > 1 else 0.0
    vol_v = float(v.std(ddof=1) * np.sqrt(365)) if len(v) > 1 else 0.0
    sr_c = float(c.mean() * 365 / vol_c) if vol_c > 0 else 0.0
    if vol_c == 0:
        return dict(w_risk=0.0, w_dollars=0.0, sr_c=0.0, sr_v=0.0 if vol_v < flat_vol_floor else float(v.mean() * 365 / vol_v),
                    rho=0.0, beta=0.0, t_hac=0.0, residual=c.copy(), flat_incumbent=vol_v < flat_vol_floor)
    if vol_v < flat_vol_floor:
        w = 1.0 if sr_c > 0 else 0.0
        return dict(w_risk=w, w_dollars=w, sr_c=sr_c, sr_v=0.0, rho=0.0, beta=0.0,
                    t_hac=hac_t_stat(c), residual=c.copy(), flat_incumbent=True)
    sr_v = float(v.mean() * 365 / vol_v)
    rho = float(np.clip(np.corrcoef(c, v)[0, 1], -1.0, 1.0))
    tol = 1e-12
    scale = max(1.0, abs(sr_c), abs(sr_v))
    raw_c = sr_c - rho * sr_v
    raw_v = sr_v - rho * sr_c
    s_c = raw_c if (sr_c > 0 and raw_c > tol * scale) else 0.0
    s_v = raw_v if (sr_v > 0 and raw_v > tol * scale) else 0.0
    w_risk = float(s_c / (s_c + s_v)) if (s_c + s_v) > 0 else 0.0
    a_c, a_v = s_c / vol_c, s_v / vol_v
    w_dollars = float(a_c / (a_c + a_v)) if (a_c + a_v) > 0 else 0.0
    residual, exposures = alpha(c, [v])
    if residual.std() <= tol * c.std():
        residual = np.zeros_like(c)
        t_hac = 0.0
    else:
        t_hac = hac_t_stat(residual)
    return dict(w_risk=w_risk, w_dollars=w_dollars, sr_c=sr_c, sr_v=sr_v, rho=rho,
                beta=float(exposures[0]), t_hac=t_hac, residual=residual,
                flat_incumbent=False)
