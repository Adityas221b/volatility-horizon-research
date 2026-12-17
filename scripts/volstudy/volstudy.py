#!/usr/bin/env python3
"""
Which volatility model makes the market maker the most money per hour?

NOT "which forecasts variance most accurately" -- your own p* research already
showed p=2 wins on MAE/RMSE/QLIKE, and that did not translate into profit. The
metric here is the only one that matters: simulated MM return per hour.

MECHANISM (Avellaneda-Stoikov 2008, as restated in arXiv 2606.01477):
    reservation price  r = S - gamma*sigma^2*q*(T-t)
    half-spread        = (gamma*sigma^2/2)*(T-t) + (1/gamma)*ln(1 + gamma/kappa)
The half-spread has a sigma^2 term (inventory-risk compensation) and a
sigma-independent liquidity term. The inventory skew scales with gamma*sigma^2*q.
So a vol model's job is to drive those two numbers -- currently hardcoded at
8bp and 14bp in mm.py.

MODELS: realized vol, EWMA(.94), GARCH, GJR, EGARCH, APARCH (free power delta
-- the parametric version of your p* study), HAR-RV, and your own p* power
dispersion using the fitted horizon law.

Each sigma_t is a genuine 1-step-ahead forecast: parameters are estimated only
on the first TRAIN bars (arch's last_obs), and the conditional-variance
recursion then runs forward using only data through t-1.

FILL MODEL: a bar fills your bid if its low touches it, your ask if its high
does. This IGNORES QUEUE POSITION, so absolute PnL is optimistic -- in a dark
book you are not always at the front. The RANKING across models is the output
to trust, not the dollar figures. QUEUE_FACTOR scales fill probability to test
sensitivity.

Run:  python volstudy.py [BTC|ETH]
"""
from __future__ import annotations
import sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent

TRAIN        = 2000      # bars used to estimate parameters (out-of-sample after this)
MAKER_FEE_BP = 0.5
HORIZON      = 60        # (T-t) in bars, the MM's planning horizon
MAX_INV_USD  = 150_000
CLIP_USD     = 30_000
QUEUE_FACTOR = 1.0       # 1.0 = always front of queue (optimistic); try 0.3
FLATTEN_AT   = 0.45      # past this fraction of cap, quote only the reducing side
REQUOTE_DRIFT_BP = 3.0   # quotes REST until filled or the mid drifts this far (as mm.py does)
MIN_FILLS    = 40        # fewer fills than this is abstention, not market making


# ---------------------------------------------------------------- vol models
def m_realized(r, w=60):
    s = pd.Series(r).rolling(w).std().shift(1)
    return s.bfill().values

def m_ewma(r, lam=0.94):
    v = np.empty(len(r)); v[0] = np.var(r[:100])
    for i in range(1, len(r)):
        v[i] = lam * v[i-1] + (1 - lam) * r[i-1] ** 2
    return np.sqrt(v)

def m_har(r, w=(5, 60, 1440)):
    rv = pd.Series(r ** 2)
    X = pd.DataFrame({f"h{k}": rv.rolling(k).mean().shift(1) for k in w}).fillna(rv.mean())
    y = rv.values
    n = min(TRAIN, len(y))
    A = np.column_stack([np.ones(n), X.values[:n]])
    beta, *_ = np.linalg.lstsq(A, y[:n], rcond=None)
    pred = np.column_stack([np.ones(len(y)), X.values]) @ beta
    return np.sqrt(np.clip(pred, 1e-12, None))

def m_pstar(r, h=60, w=60):
    """Your power-dispersion M_t(p) with p from the fitted BTC horizon law."""
    p = 0.960 * (h ** -0.136)
    s = pd.Series(np.abs(r)).rolling(w).apply(lambda x: (np.mean(x ** p)) ** (1 / p), raw=True)
    return s.shift(1).bfill().values

def m_arch(r, kind):
    from arch import arch_model
    y = pd.Series(r * 100.0)        # percent units: arch is happier numerically
    kw = dict(mean="Zero", dist="t")
    if kind == "garch":   am = arch_model(y, vol="GARCH",  p=1, q=1, **kw)
    elif kind == "gjr":   am = arch_model(y, vol="GARCH",  p=1, o=1, q=1, **kw)
    elif kind == "egarch":am = arch_model(y, vol="EGARCH", p=1, q=1, **kw)
    elif kind == "aparch":am = arch_model(y, vol="APARCH", p=1, o=1, q=1, **kw)
    else: raise ValueError(kind)
    res = am.fit(last_obs=TRAIN, disp="off", show_warning=False)
    sig = np.asarray(res.conditional_volatility, dtype=float) / 100.0
    extra = ""
    if kind == "aparch":
        for k, v in res.params.items():
            if "power" in k.lower() or k == "delta":
                extra = f" (fitted power delta={v:.3f})"
    return np.nan_to_num(sig, nan=np.nanmedian(sig)), extra


# ------------------------------------------------------------------ MM sim
def simulate(px_o, px_h, px_l, sigma, liq_bp, c_risk, rng):
    """
    A-S structure, reparameterised into units that actually work.

    A-S:  half = (gamma*sigma^2/2)(T-t) + (1/gamma)ln(1+gamma/kappa)
          skew =  gamma*sigma^2*q*(T-t)          [ = 2x the risk term, per phi=gamma*sigma^2/2 ]

    gamma and kappa carry units (1/wealth, 1/price); dimensionless values blow the
    liquidity term up to thousands of bp. So we keep the SHAPE -- a sigma^2*(T-t)
    risk term plus a sigma-independent liquidity floor -- and parameterise directly:

          half_bp = liq_bp + c_risk * sigma_bp^2 * HORIZON
          skew_bp = 2 * c_risk * sigma_bp^2 * HORIZON * q_norm

    c_risk = 0 is the control: a constant spread that ignores the vol model entirely.
    """
    n = len(sigma)
    inv_usd = 0.0; cash = 0.0; fills = 0; vol_usd = 0.0; spread_pnl = 0.0
    eq = np.empty(n)
    bid = ask = None; bid_edge = ask_edge = 0.0; quote_mid = None
    for t in range(TRAIN, n):
        sig_bp = sigma[t] * 1e4
        risk_bp = c_risk * sig_bp * sig_bp * HORIZON
        half = min(max((liq_bp + risk_bp) / 1e4, 0.5e-4), 200e-4)
        qn = inv_usd / MAX_INV_USD
        skew = (2.0 * risk_bp * qn) / 1e4
        mid = px_o[t]

        can_buy  = (inv_usd + CLIP_USD) <=  MAX_INV_USD and inv_usd <  FLATTEN_AT * MAX_INV_USD
        can_sell = (inv_usd - CLIP_USD) >= -MAX_INV_USD and inv_usd > -FLATTEN_AT * MAX_INV_USD

        # quotes REST until filled or the mid drifts -- mm.py does not discard
        # unfilled orders every 60s, and neither should the simulator
        drifted = quote_mid is None or abs(mid - quote_mid) / quote_mid * 1e4 >= REQUOTE_DRIFT_BP
        if drifted:
            quote_mid = mid
            b, a = half + skew, half - skew
            bid, bid_edge = (mid * (1 - b), b) if (can_buy and b > 0) else (None, 0.0)
            ask, ask_edge = (mid * (1 + a), a) if (can_sell and a > 0) else (None, 0.0)
            if bid is not None and ask is not None and bid >= ask:
                bid = ask = None
        else:
            if not can_buy:  bid = None
            if not can_sell: ask = None

        if bid is not None and px_l[t] <= bid and rng.random() < QUEUE_FACTOR:
            q = CLIP_USD
            cash -= q * (1 + MAKER_FEE_BP / 1e4); inv_usd += q
            fills += 1; vol_usd += q
            spread_pnl += q * bid_edge - q * MAKER_FEE_BP / 1e4
            bid = None
        if ask is not None and px_h[t] >= ask and rng.random() < QUEUE_FACTOR:
            q = CLIP_USD
            cash += q * (1 - MAKER_FEE_BP / 1e4); inv_usd -= q
            fills += 1; vol_usd += q
            spread_pnl += q * ask_edge - q * MAKER_FEE_BP / 1e4
            ask = None

        if t + 1 < n and inv_usd:
            inv_usd *= px_o[t + 1] / px_o[t]
        eq[t] = cash + inv_usd
    return eq, fills, vol_usd, inv_usd, spread_pnl


def main() -> int:
    asset = (sys.argv[1] if len(sys.argv) > 1 else "BTC").upper()
    f = HERE / f"{asset}_1m.csv"
    if not f.exists():
        print(f"missing {f.name} -- run:  python getdata.py 7", file=sys.stderr); return 1
    df = pd.read_csv(f)
    c = df["close"].values.astype(float)
    r = np.diff(np.log(c), prepend=np.log(c[0]))
    o, h, l = df["open"].values.astype(float), df["high"].values.astype(float), df["low"].values.astype(float)
    hours = (len(c) - TRAIN) / 60.0
    print(f"{asset}: {len(c):,} 1m bars ({len(c)/1440:.1f} days), "
          f"out-of-sample {hours:.0f}h after {TRAIN}-bar training\n")

    models = {}
    for name, fn in (("realized_60", lambda: (m_realized(r), "")),
                     ("ewma_0.94",   lambda: (m_ewma(r), "")),
                     ("har_rv",      lambda: (m_har(r), "")),
                     ("pstar_power", lambda: (m_pstar(r), "")),
                     ("garch",       lambda: m_arch(r, "garch")),
                     ("gjr_garch",   lambda: m_arch(r, "gjr")),
                     ("egarch",      lambda: m_arch(r, "egarch")),
                     ("aparch",      lambda: m_arch(r, "aparch"))):
        try:
            sig, extra = fn()
            models[name] = sig
            print(f"  fitted {name}{extra}  median sigma {np.nanmedian(sig)*1e4:.2f} bp/bar")
        except Exception as e:
            print(f"  SKIP {name}: {type(e).__name__}: {e}")

    grid = [(lq, cr) for lq in (0.5, 1.0, 2.0, 4.0, 8.0)
                     for cr in (0.0, 0.0005, 0.002, 0.005, 0.015)]
    print(f"\nsweeping {len(grid)} (liq_bp, c_risk) settings per model, "
          f"clip ${CLIP_USD:,}, fee {MAKER_FEE_BP}bp, queue factor {QUEUE_FACTOR}")
    print("  c_risk=0 is the CONTROL: constant spread, vol model ignored\n")
    print(f"{'model':14}{'liq_bp':>8}{'c_risk':>8}{'$/hour':>10}{'spread$/h':>11}"
          f"{'dirn$/h':>10}{'fills/h':>9}{'end inv $':>11}")
    print("-" * 75)
    out = []
    for name, sig in models.items():
        best = None
        for g, k in grid:
            rng = np.random.default_rng(0)
            eq, fills, vol, inv, spr = simulate(o, h, l, sig, g, k, rng)
            pnl = eq[-1] - eq[TRAIN]
            per_h = pnl / hours
            d = np.diff(eq[TRAIN:])
            sharpe = (d.mean() / d.std() * np.sqrt(60 * 24 * 365)) if d.std() > 0 else 0.0
            bps = pnl / vol * 1e4 if vol else 0.0
            if fills < MIN_FILLS:
                continue                       # abstention is not a strategy
            cand = (per_h, g, k, fills / hours, bps, sharpe, inv, spr / hours,
                    (per_h - spr / hours))
            if best is None or cand[7] > best[7]:   # rank on SPREAD pnl, not total
                best = cand
        if best is None:
            print(f"{name:14}  no config reached {MIN_FILLS} fills -- excluded")
            continue
        per_h, g, k, fph, bps, sharpe, inv, spr_h, dir_h = best
        out.append((name, per_h, g, k, fph, bps, sharpe, inv, spr_h, dir_h))
        print(f"{name:14}{g:>8.1f}{k:>8.3f}{per_h:>10.2f}{spr_h:>11.2f}"
              f"{dir_h:>10.2f}{fph:>9.1f}{inv:>11,.0f}")

    print("\nRANKED BY SPREAD $/HOUR (the maker edge -- directional PnL is luck)")
    for i, row in enumerate(sorted(out, key=lambda x: -x[8]), 1):
        print(f"  {i}. {row[0]:14} spread ${row[8]:>7.2f}/h | directional ${row[9]:>8.2f}/h "
              f"| total ${row[1]:>8.2f}/h")
    dirs = [abs(r[9]) for r in out]; sprs = [abs(r[8]) for r in out]
    if sum(sprs) and sum(dirs)/max(sum(sprs),1e-9) > 2:
        print("\n  !! directional PnL dominates spread PnL by >2x -- these results are")
        print("     mostly luck on the price path, NOT evidence about the vol models.")
    print("\nCAVEAT: fills assume front-of-queue on touch. Absolute $ is optimistic;")
    print("        trust the RANKING. Re-run with QUEUE_FACTOR=0.3 for a pessimistic read.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
