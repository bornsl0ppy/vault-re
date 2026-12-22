"""+convexity's frozen rule on the monthly re-picked list, on Hyperliquid's terms from 2024-02-01: its hourly funding,
4.5 bps a side (10 bps as the stress), a leverage limit per coin, and liquidations on Binance's hourly lows and highs.
Before that the book is repick_read.py's, on Binance funding at 5 bps from 2021-01-01, so the switch finds the
positions the rule held. Pre-registered and read once, and it can only kill: K1, profitable at 4.5 and at 10 bps a
side; K2, scale-invariant log-drawdown (<= 30% hard stop), never ruined. Read-only.

    python repick_hl_read.py check     # the coins to pull, the trading path against repick_read's, BTC on HL funding
    python pull.py hl-funding-batch 2024-01-31 --until 2026-11-01 COIN...      # the coins check names
    python repick_hl_read.py read      # the one read; refuses a rerun
"""
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

import backtest
from backtest import STEP, compounded, line, ms, periods, run, summary
from coins_read import HL_FUNDING, CoinMarket
from grid_backtest import binance_symbol, hl_coin, hl_listings
from repick_read import FEE, SLOTS, lists, month
from repick_read import basket as repick_basket
from rule import DAY
from stats import log_drawdown_ok

FIRST, SWITCH = "2021-01-01", "2024-02-01"
GATED = ("2024-02-01", "2025-08-23")
REPORTED = ("2025-08-24", "2026-10-30")
HL_FEE, STRESS = 0.00045, 0.0010
CEILING = 3.0                                  # the limit: the lower of this and half the coin's maximum leverage
RANGES_END = "2026-10-31"                      # the reported period's last night ends on this day; no later bar is read
OLD_KEYS = ("1000DOGSUSDT", "1000NEIROUSDT")    # kDOGS and kNEIRO's listings as the old symbol map keyed them
GUARD = Path("data/coins/repick_hl.out")
RETURNS = Path("data/coins/repick_hl_returns.npz")


def limit_for(maximum, ceiling=CEILING):
    """The most leverage a slot may carry on a coin with Hyperliquid's `maximum`: the lower of the ceiling and half
    the maximum. No ceiling, no limit."""
    return np.inf if ceiling is None else min(ceiling, maximum / 2)


def distance(leverage, margin, long):
    """How far the price may move against a position at `leverage`, from its fill, before Hyperliquid liquidates it
    at maintenance margin `margin`."""
    return (1 / leverage - margin) / (1 - margin if long else 1 + margin)


def trade_limited(aim, day_return, funding, fee, member, limit=None, liquidate=False, fall=None, rise=None, margin=0.0,
                  step=STEP):
    """repick_read.trade with a leverage limit and liquidations; fee, limit and liquidate take one value or one per
    night. The target is clipped to the limit after the wind-down step, so a position that drifted past it is cut
    back. A long whose night fell, or a short whose night rose, its liquidation distance from the fill loses the slot
    (-1) and starts flat the next night. With neither it is repick_read.trade. Returns the daily returns, the leverage
    held, and the nights the limit bound and the slot was liquidated."""
    nights = len(aim)
    fee = np.broadcast_to(fee, nights)
    limit = np.broadcast_to(np.inf if limit is None else limit, nights)
    liquidate = np.broadcast_to(liquidate, nights)
    held, returns, leverage = 0.0, np.zeros(nights), np.zeros(nights)
    bound, liquidated = np.zeros(nights, bool), np.zeros(nights, bool)
    for n in range(nights):
        if member[n]:
            target = held + step * (aim[n] - held)
        elif held == 0:
            continue
        elif aim[n] * held > 0:
            target = held + step * (aim[n] - held) if abs(aim[n]) < abs(held) else held
        else:
            target = 0.0
        if abs(target) > limit[n]:
            target, bound[n] = np.sign(target) * limit[n], True
        gain = target * (day_return[n] - funding[n]) - fee[n] * abs(target - held)
        if liquidate[n] and target != 0:
            if fall is None or rise is None:
                raise ValueError("a liquidation check needs the night's hourly lows and highs (CoinMarket.load_ranges)")
            against = -fall[n] if target > 0 else rise[n]
            liquidated[n] = gain <= -1 or against >= distance(abs(target), margin, target > 0)
        if liquidated[n]:
            returns[n], leverage[n], held = -1.0, target, 0.0
            continue
        if gain <= -1:
            returns[n] = -1.0
            break
        returns[n], leverage[n] = gain, target
        held = target * (1 + day_return[n]) / (1 + gain)
    return returns, leverage, bound, liquidated


def venue_funding(market, mask, venue):
    """Each night's funding: Hyperliquid's on the `venue` nights with exactly 24 hourly prints, Binance's otherwise
    (none, a partial night, or a doubled print); and the venue nights that fell back."""
    short = venue & (market.funding_count["hl"][mask] != 24)
    return np.where(venue & ~short, market.funding["hl"][mask], market.funding["binance"][mask]), short


def terms(maximum, venue, ceiling, liquidate):
    """A coin's limit and liquidation switch per night, and its maintenance margin (half the initial margin at
    Hyperliquid's maximum leverage): off before the switch, and off for a coin Hyperliquid doesn't list."""
    if maximum is None:
        return np.inf, False, 0.0
    return np.where(venue, limit_for(maximum, ceiling), np.inf), venue & liquidate, 1 / (2 * maximum)


def max_leverages(universe, symbols):
    """Hyperliquid's maximum leverage for each Binance symbol it lists (rows of its meta universe), through the
    symbol map."""
    listed = {row["name"]: row["maxLeverage"] for row in universe}
    return {s: listed[hl_coin(s)] for s in symbols if hl_coin(s) in listed}


def stopped(daily):
    """The basket's daily returns, a day past -100% cut to -1 and nothing after it: the book is ruined."""
    out = np.maximum(daily, -1.0)
    gone = np.flatnonzero(out <= -1.0)
    if len(gone):
        out[gone[0] + 1:] = 0.0
    return out


def basket(markets, c, members, maxima, last, fee=HL_FEE, ceiling=CEILING, liquidate=True, hl=True, family=(48, 480)):
    """One continuous book from FIRST to `last`: repick_read's, on Binance funding at 5 bps, until SWITCH; from it the
    venue's fee, the leverage limit, liquidations, and Hyperliquid's funding (Binance's if not `hl`). Returns the
    calendar nights, the basket's daily returns (a tenth of the sum over coins, stopped at a ruin) and each coin's
    record."""
    coins = {}
    for symbol, market in markets.items():
        mask = market.between(FIRST, last) & np.isfinite(market.x("perp", *family)) & np.isfinite(market.day_return)
        days = market.days[mask]
        member = np.array([symbol in members.get(month(d), ()) for d in days])
        if not member.any():
            continue
        venue = days >= ms(SWITCH)
        funding, short = venue_funding(market, mask, venue & hl)
        limit, liquidating, margin = terms(maxima.get(symbol), venue, ceiling, liquidate)
        fall, rise = (None, None) if market.worst_fall is None else (market.worst_fall[mask], market.worst_rise[mask])
        returns, leverage, bound, liquidated = trade_limited(
            c["perp", family] * market.x("perp", *family)[mask], market.day_return[mask], funding,
            np.where(venue, fee, FEE), member, limit, liquidating, fall, rise, margin)
        if symbol not in maxima and (ceiling is not None or liquidate) and np.any(leverage[venue] != 0):
            raise SystemExit(f"{symbol} holds a position from {SWITCH}, but Hyperliquid lists no maximum leverage "
                             f"for it")
        coins[symbol] = dict(days=days, returns=returns, leverage=leverage, bound=bound, liquidated=liquidated,
                             short=short & (leverage != 0), count=market.funding_count["hl"][mask], funding=funding,
                             binance=market.funding["binance"][mask], day_return=market.day_return[mask], fall=fall,
                             rise=rise, margin=margin)
    days = np.arange(ms(FIRST), ms(last) + 1, DAY)
    total = np.zeros(len(days))
    for record in coins.values():
        total[(record["days"] - days[0]) // DAY] += record["returns"]
    return days, stopped(total / SLOTS), coins


def holders(coins, since=SWITCH):
    """The coins holding a slot or a wind-down position on any night from `since`, or wiped out on one (a book
    without liquidations stops there)."""
    return {s for s, r in coins.items()
            if np.any(((r["leverage"] != 0) | (r["returns"] <= -1))[r["days"] >= ms(since)])}


def held_from_switch(markets, c, members, maxima):
    """The coins that hold a position from SWITCH in any family member's book with Hyperliquid's terms off. With them
    on, a coin can only hold fewer nights: the limit changes no position's sign, and a liquidated slot starts flat."""
    return set().union(*(holders(basket(markets, c, members, maxima, REPORTED[1], fee=FEE, ceiling=None,
                                        liquidate=False, hl=False, family=f)[2]) for f in backtest.FAMILY))


def stale(listed):
    """The keys of a Hyperliquid listing still under the old symbol map."""
    return sorted(set(OLD_KEYS) & set(listed))


def without_funding(held):
    """The held coins' Hyperliquid names with no funding file pulled; an empty file counts as pulled."""
    return sorted(hl_coin(s) for s in held if not (HL_FUNDING / f"{hl_coin(s)}.json").exists())


def within(days, first, last):
    return (days >= ms(first)) & (days <= ms(last))


def date(t):
    return dt.datetime.fromtimestamp(t / 1000, dt.timezone.utc).strftime("%Y-%m-%d")


def split(coins, first, last):
    """The nights' P&L from first to last, summed daily as a share of the basket: price, funding, fees and
    liquidations."""
    parts = dict.fromkeys(("price", "funding", "fees", "liquidations"), 0.0)
    for r in coins.values():
        nights = within(r["days"], first, last)
        kept, gone = nights & ~r["liquidated"], nights & r["liquidated"]
        price, paid = r["leverage"] * r["day_return"], r["leverage"] * r["funding"]
        parts["price"] += price[kept].sum() / SLOTS
        parts["funding"] -= paid[kept].sum() / SLOTS
        parts["fees"] += (r["returns"] - price + paid)[kept].sum() / SLOTS
        parts["liquidations"] -= gone.sum() / SLOTS
    return parts


def described(label, days, returns, mask):
    """line() of the nights in `mask`, or the night the book was ruined if it was by their end."""
    gone = np.flatnonzero(returns[:np.flatnonzero(mask)[-1] + 1] <= -1)
    return f"{label:34} ruined on {date(days[gone[0]])}" if len(gone) else line(label, summary(returns[mask]))


def shape(days, b):
    """The gated nights without their best days and month, by half-year, and their tails."""
    months, halves = periods(days, "month"), periods(days, "half")
    month_total = {m: compounded(b[months == m]) for m in np.unique(months)}
    best = max(month_total, key=month_total.get)
    z = (b - b.mean()) / b.std() if b.std() > 0 else None
    tails = "" if z is None else f"skew {np.mean(z ** 3):+.2f}, kurtosis {np.mean(z ** 4):.1f}, "
    worst = np.sort(b)[:int(np.ceil(0.05 * len(b)))]
    return [f"without the 5 best days {compounded(np.sort(b)[:-5]) * 100:+.1f}%, without the best month ({best}) "
            f"{compounded(b[months != best]) * 100:+.1f}%",
            "half-years: " + ", ".join(f"{h} ({(halves == h).sum()} nights) {compounded(b[halves == h]) * 100:+.1f}%"
                                       for h in np.unique(halves)),
            f"{tails}mean of the worst 5% of days ({len(worst)}) {worst.mean() * 100:+.2f}%"]


def costs(coins, end, nights):
    """What the gated nights to `end` cost: the P&L split, the funding paid against Binance's on the same positions,
    and the held nights charged Binance's funding for want of Hyperliquid's prints."""
    parts = split(coins, GATED[0], end)
    paid = {key: sum((r["leverage"] * r[key])[within(r["days"], GATED[0], end) & ~r["liquidated"]].sum()
                     for r in coins.values()) / SLOTS / nights * 365 for key in ("funding", "binance")}
    short = []
    for s, r in coins.items():
        fell_back = within(r["days"], GATED[0], end) & r["short"]
        short += [(s, d, n) for d, n in zip(r["days"][fell_back], r["count"][fell_back])]
    return ["P&L, summed daily returns as a share of the basket: " +
            ", ".join(f"{k} {v * 100:+.1f}%" for k, v in parts.items()) + f" (total {sum(parts.values()) * 100:+.1f}%)",
            f"funding paid on the same positions, % of the basket a year: as charged {paid['funding'] * 100:+.2f}%, "
            f"Binance's {paid['binance'] * 100:+.2f}%",
            f"held nights charged Binance's funding for want of exactly 24 Hyperliquid prints: "
            f"{sum(n == 0 for _, _, n in short)} with none, {sum(n > 0 for _, _, n in short)} with another count" +
            "".join(f"; {hl_coin(s)} {date(d)} {n} prints" for s, d, n in short if n > 0)]


def limits(coins, end, days):
    """How often the limit bound, every liquidation, and the gross exposure, over the gated `days` to `end`."""
    held = bound = 0
    gross, coins_open = np.zeros(len(days)), np.zeros(len(days))
    events = []
    for s, r in coins.items():
        nights = within(r["days"], GATED[0], end)
        held += (nights & (r["leverage"] != 0)).sum()
        bound += (nights & r["bound"]).sum()
        at = (r["days"][nights] - days[0]) // DAY
        gross[at] += np.abs(r["leverage"][nights]) / SLOTS
        coins_open[at] += r["leverage"][nights] != 0
        for n in np.flatnonzero(nights & r["liquidated"]):
            lev = r["leverage"][n]
            move = r["fall"][n] if lev > 0 else r["rise"][n]
            events.append((r["days"][n], f"{hl_coin(s)} {date(r['days'][n])} at {lev:+.2f}x, the hourly "
                                         f"{'low' if lev > 0 else 'high'} {move * 100:+.1f}% from the fill against a "
                                         f"distance of {distance(abs(lev), r['margin'], lev > 0) * 100:.1f}%"))
    return [f"the limit bound on {bound} of {held} held coin-nights ({bound / max(held, 1):.1%})",
            f"liquidations: {len(events)}" + "".join(f"; {text}" for _, text in sorted(events)),
            f"gross exposure, x the basket: median {np.median(gross):.2f}, p99 {np.percentile(gross, 99):.2f}, max "
            f"{gross.max():.2f}; coins open up to {coins_open.max():.0f}, more than {SLOTS} on "
            f"{np.mean(coins_open > SLOTS):.1%} of nights"]


def events(coins, first, last):
    """How often from first to last the limit bound, a slot was liquidated, and a held night fell back to Binance's
    funding."""
    held = bound = gone = short = 0
    for r in coins.values():
        nights = within(r["days"], first, last)
        held += (nights & (r["leverage"] != 0)).sum()
        bound += (nights & r["bound"]).sum()
        gone += (nights & r["liquidated"]).sum()
        short += (nights & r["short"]).sum()
    return (f"the limit bound on {bound} of {held} held coin-nights, {gone} liquidations, {short} held nights on "
            f"Binance's funding for want of exactly 24 Hyperliquid prints")


def by_coin(coins, end):
    """A line per coin that held a position, or closed one, on the gated nights to `end`, worst first."""
    rows = []
    for s, r in coins.items():
        nights = within(r["days"], GATED[0], end)
        held = nights & (r["leverage"] != 0)
        if (held | (nights & (r["returns"] != 0))).any():
            share = r["returns"][nights].sum() / SLOTS
            rows.append((share, f"  {hl_coin(s)} ({s}): {share * 100:+.1f}% over {held.sum()} held nights; limit bound "
                                f"{(nights & r['bound']).sum()}, liquidated {(nights & r['liquidated']).sum()}, on "
                                f"Binance's funding {(nights & r['short']).sum()}"))
    return ["each coin, summed daily returns as a share of the basket:"] + [text for _, text in sorted(rows)]


def report(markets, c, members, maxima):
    """The read: K1 and K2 on the gated nights, then what it reports without gating. Returns the lines, and the base
    book's calendar nights and daily returns from FIRST."""
    days, base, coins = basket(markets, c, members, maxima, REPORTED[1])
    stress = basket(markets, c, members, maxima, REPORTED[1], fee=STRESS)[1]
    gated = within(days, *GATED)
    ruined = np.any(base[days <= ms(GATED[1])] <= -1)
    end = date(days[np.argmax(base <= -1)]) if ruined else GATED[1]
    dd_check = log_drawdown_ok(base[gated]) if not ruined else dict(passed=False, drawdown=1.0, log_drawdown=np.inf,
                                                                    limit=0.0, vol_log=0.0, ruined=True)
    gates = {"K1 profitable at 4.5 and at 10 bps a side": compounded(base[gated]) > 0 and compounded(stress[gated]) > 0,
             "K2 worst drawdown within log-DD limit (<= 30% hard stop), and never ruined": dd_check["passed"]}
    lines = [f"== +convexity's rule on the monthly re-picked list, on Hyperliquid's terms from {SWITCH} (leverage "
             f"limit min(3x, half the coin's maximum)) in one book from {FIRST}; gated {GATED[0]} to {GATED[1]} "
             f"({gated.sum()} nights)",
             described("basket, 4.5 bps a side", days, base, gated),
             described("basket, 10 bps a side", days, stress, gated)]
    if not ruined:
        lines.append(f"log-DD {dd_check['log_drawdown']:.3f} against limit {dd_check['limit']:.3f} "
                     f"(vol_log {dd_check['vol_log'] * 100:.1f}%, hard stop 30.0%)")
    lines += [f"  {'PASS' if ok else 'FAIL'}  {gate}" for gate, ok in gates.items()]
    lines.append("\n== reported, not gated" + (f", to the ruin on {end}" if ruined else ""))
    alive = within(days, GATED[0], end)
    if alive.any():
        lines += shape(days[alive], base[alive]) + costs(coins, end, alive.sum()) + limits(coins, end, days[alive])
    else:
        lines.append(f"nothing to report on the gated nights: the book was ruined on {end}, before them")
    for label, ceiling in (("limit min(2x, max/2)", 2.0), ("no limit", None)):
        lines.append(described(f"basket, {label}", days,
                               basket(markets, c, members, maxima, REPORTED[1], ceiling=ceiling)[1], gated))
    family = {f: basket(markets, c, members, maxima, REPORTED[1], family=f)[1] for f in backtest.FAMILY}
    lines.append("family at base costs: " + ", ".join(
        f"{f}/{w}h " + ("ruined" if np.any(r[days <= ms(GATED[1])] <= -1) else f"{compounded(r[gated]) * 100:+.0f}%")
        for (f, w), r in family.items()))
    lines.append(described("basket on Binance funding", days,
                           basket(markets, c, members, maxima, REPORTED[1], hl=False)[1], gated))
    lines += by_coin(coins, end)
    lines.append(described(f"reported {REPORTED[0]} to {REPORTED[1]}", days, base, within(days, *REPORTED)))
    stop = date(days[np.argmax(base <= -1)]) if np.any(base <= -1) else REPORTED[1]
    if stop >= REPORTED[0]:
        lines.append(f"reported {REPORTED[0]} to {REPORTED[1]}: " + events(coins, REPORTED[0], stop))
    failed = [g for g, ok in gates.items() if not ok]
    lines.append("\n== gates K1-K2: " + ("both pass" if not failed else "failed: " + "; ".join(failed)))
    return lines, (days, base)


def setup():
    """c, the monthly lists through the reported period, every coin ever on them and Hyperliquid's maximum leverage
    for each."""
    c = backtest.scales(backtest.Market())
    members = lists(until=REPORTED[1])
    symbols = sorted(set().union(*members.values()))
    maxima = max_leverages(json.load(open("data/hl_meta_universe.json")), symbols)
    return c, members, {s: CoinMarket(s) for s in symbols}, maxima


def check():
    """Before the read: the trading path with Hyperliquid's terms switched off against repick_read's basket on the
    gated nights, the coins holding a position from SWITCH (the ones to pull funding for) and what they lack, and BTC
    through Hyperliquid's funding against backtest.py's check line."""
    c, members, markets, maxima = setup()
    days, plain, _ = basket(markets, c, members, maxima, REPORTED[1], fee=FEE, ceiling=None, liquidate=False, hl=False)
    reference_days, reference, _ = repick_basket(markets, c, members, FIRST, GATED[1], FEE)
    print(f"terms off against repick_read's basket, {within(days, *GATED).sum()} gated nights: largest daily "
          f"difference {np.abs(plain[within(days, *GATED)] - reference[within(reference_days, *GATED)]).max():.2e}")
    old = stale(hl_listings())
    if old:
        print("data/binance_um/hl_listings.json is still on the old symbol map, so the lists below are too; rename " +
              ", ".join(f"{k} -> {binance_symbol(hl_coin(k))}" for k in old))
    held = sorted(held_from_switch(markets, c, members, maxima), key=hl_coin)
    silent = [hl_coin(s) for s in held if (HL_FUNDING / f"{hl_coin(s)}.json").exists() and
              not markets[s].funding_count["hl"][markets[s].between(SWITCH, REPORTED[1])].any()]
    print(f"{len(held)} coins hold a position from {SWITCH} to {REPORTED[1]} in some family member's book: "
          f"{' '.join(hl_coin(s) for s in held)}")
    print(f"  without a maximum leverage on Hyperliquid: {', '.join(s for s in held if s not in maxima) or 'none'}; "
          f"without Hyperliquid funding pulled: {', '.join(without_funding(held)) or 'none'}; pulled, but no prints "
          f"from {SWITCH} to {REPORTED[1]}: {', '.join(silent) or 'none'}")
    btc, coin = backtest.Market(), CoinMarket("BTCUSDT")
    if coin.funding_count["hl"].max() == 0:
        print("BTC through Hyperliquid's funding: no data/hl_funding/BTC.json yet (copy data/btc/hl_funding.json)")
        return
    mask = coin.between(*GATED) & np.isfinite(coin.x("perp")) & np.isfinite(coin.day_return)
    funding, short = venue_funding(coin, mask, np.ones(mask.sum(), bool))
    ours = trade_limited(c["perp", (48, 480)] * coin.x("perp")[mask], coin.day_return[mask], funding, HL_FEE,
                         np.ones(mask.sum(), bool))[0]
    theirs, _ = run(btc, c, btc.between(*GATED), "perp", "hl", HL_FEE)
    common, i, j = np.intersect1d(btc.days[btc.between(*GATED)], coin.days[mask], return_indices=True)
    print(line("BTC, backtest.py's check line", summary(theirs[i])))
    print(line("BTC through this path", summary(ours[j])))
    print(f"  {len(common)} common nights, daily correlation {np.corrcoef(theirs[i], ours[j])[0, 1]:.3f}; nights on "
          f"Binance's funding for want of prints {short.sum()}")


def preflight(markets, c, members, maxima):
    """Refuse to start the read on inputs it can't use: a listing still keyed by the old symbol map, or a coin held
    from SWITCH with no maximum leverage on Hyperliquid or no funding pulled. Returns the held coins, the ones that
    need hourly lows and highs."""
    old = stale(hl_listings())
    if old:
        raise SystemExit("data/binance_um/hl_listings.json is still on the old symbol map; rename " +
                         ", ".join(f"{k} -> {binance_symbol(hl_coin(k))}" for k in old))
    held = held_from_switch(markets, c, members, maxima)
    unlisted, unpulled = sorted(held - set(maxima)), without_funding(held)
    if unlisted or unpulled:
        raise SystemExit(f"held from {SWITCH}: no maximum leverage on Hyperliquid for {', '.join(unlisted) or 'none'}; "
                         f"no Hyperliquid funding pulled for {', '.join(unpulled) or 'none'}")
    return held


def read():
    if GUARD.exists():
        raise SystemExit(f"{GUARD} exists: the read was done. A rerun needs a bug fix logged with the results.")
    c, members, markets, maxima = setup()
    for symbol in preflight(markets, c, members, maxima):
        markets[symbol].load_ranges(RANGES_END)
    publish(*report(markets, c, members, maxima))


def publish(lines, saved):
    """The read's daily returns and its output, which is the guard against a second read, written before anything is
    shown: nothing is seen before the guard exists, and a read that fails before this point can run again."""
    days, returns = saved
    GUARD.parent.mkdir(parents=True, exist_ok=True)
    np.savez(RETURNS, days=days, returns=returns)
    GUARD.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    {"check": check, "read": read}[sys.argv[1]]()
