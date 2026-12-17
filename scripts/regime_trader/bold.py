#!/usr/bin/env python3
"""
bold.py -- one large leveraged BTC position with a take-profit at a target equity.

Why this shape
--------------
On this venue the average trade loses (4bp taker fee + the touch). When the only goal
is to reach a fixed target in a short window, the way to maximise the probability of
getting there is a few large bets, not many small ones (Dubins & Savage, "bold play").
Leaderboard places 2-5 made 86-296 trades each; the 20k+-trade churners are negative.
Volume does not rank -- Total PnL does.

What it does
------------
1. Reads account, BTC position, instrument info and the Pyth oracle (the venue marks to it).
2. Sets BTC leverage, then buys/sells in IOC clips with limit = oracle +/- max slip, so a
   thin book can never fill you at a silly price. Any unfilled remainder just cancels.
3. Works out the take-profit PRICE at which equity reaches --target-equity (net of the
   entry fee and an allowance for exit cost) and saves everything to bold_state.json.
4. Watches the mark every few seconds (REST only). At the take-profit -- or an optional
   floor / deadline -- it exits in reduce-only IOC clips, falling back to close_all.

No stop-loss by default: liquidation is the floor. No re-entry after the take-profit.

Usage (DRY RUN unless --live):
  python bold.py --side long --lev 15 --target-equity 1200000          # plan only
  python bold.py --side long --lev 15 --target-equity 1200000 --live   # do it
  python bold.py --status                                              # where am I
  python bold.py --exit-now --live                                     # close it all now
Re-running with --live after a crash/Ctrl-C resumes monitoring from bold_state.json;
it never re-enters an open bet.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
for _p in ("gdx-examples", "gdx-examples/examples", "gdx-examples/sdk"):
    sys.path.insert(0, str(_ROOT / _p))
sys.path.insert(0, str(_HERE))

from dotenv import get_first, load_dotenv, print_order_error  # type: ignore
from godark import Environment, GodarkClient, PlaceOrderOptions  # type: ignore
from godark.rest_client import GodarkRestClient  # type: ignore
from feed import fetch_instruments, hyperliquid_prices, pyth_prices

SYMBOL = "BTC-USDC-PERP"
SYMBOL_ID = 1
STATE = _HERE / "bold_state.json"
TAKER_BP = 4.0
MAINT_BP = 485.0           # maintenance margin backed out of the venue's liq price (~4.85% of notional
                           # at 10x isolated) -- used ONLY for the liquidation estimate
FALLBACK_DP = (1, 4)       # (price decimals, qty decimals) if the instruments call fails
STOP_ENTRY_WORDS = ("MARGIN", "COLLATERAL", "BALANCE", "LEVERAGE", "RISK", "INSUFFICIENT")


# ----------------------------------------------------------------------------- helpers
def now() -> str:
    return datetime.now(timezone.utc).strftime("%m-%d %H:%M:%S")


def floor_to(x: float, dp: int) -> float:
    f = 10 ** dp
    return math.floor(x * f + 1e-9) / f


def oracle() -> float:
    for fn in (pyth_prices, hyperliquid_prices):
        try:
            px = fn(["BTC"]).get("BTC")
            if px:
                return float(px)
        except Exception:
            pass
    raise RuntimeError("no reference price (Pyth and Hyperliquid both failed)")


def pos_sign(row) -> int:
    s = str(row.side).upper()
    return 1 if (s.endswith("BUY") or s.endswith("LONG")) else -1


def tp_price(start_eq: float, target_eq: float, sign: int, entry: float, size: float,
             exit_cost_bp: float) -> float:
    """Price at which start equity + position PnL - entry fee - exit cost = target."""
    notional = entry * size
    need = (target_eq - start_eq) + notional * (TAKER_BP + exit_cost_bp) / 1e4
    return entry + sign * need / size


def liq_estimate(start_eq: float, sign: int, entry: float, size: float) -> float:
    """Rough: price where equity falls to maintenance margin. The venue's number rules."""
    notional = entry * size
    return entry - sign * (start_eq - notional * (TAKER_BP + MAINT_BP) / 1e4) / size


def norm_deadline(s: str | None) -> str | None:
    """'2026-09-25T17:00' / '...Z' / '...+05:30' -> tz-aware ISO string (naive = UTC)."""
    if not s:
        return None
    s = s.strip()
    if s.endswith("Z"):
        s = s[:-1]
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.isoformat()


def load_state() -> dict | None:
    try:
        return json.loads(STATE.read_text())
    except Exception:
        return None


def save_state(st: dict) -> None:
    STATE.write_text(json.dumps(st, indent=2))


class Account:
    """REST snapshots over one long-lived client, reopened on any error."""

    def __init__(self, creds: dict) -> None:
        self.creds = creds
        self.rc = None

    async def close(self) -> None:
        if self.rc is not None:
            try:
                await self.rc.__aexit__(None, None, None)
            except Exception:
                pass
            self.rc = None

    async def snapshot(self):
        """-> (total_collateral, free_collateral, btc_row | None, other_rows)"""
        attempts = 6
        for attempt in range(attempts):
            try:
                if self.rc is None:
                    self.rc = GodarkRestClient(**self.creds)
                    await self.rc.__aenter__()
                acct = await self.rc.get_account()
                ps = await self.rc.get_positions()
                break
            except Exception as e:
                is_429 = "429" in str(e) or "Too Many Requests" in str(e)
                await self.close()
                if attempt == attempts - 1:
                    raise
                await asyncio.sleep(3.0 * (attempt + 1) if is_429 else 1.0)
        s = getattr(acct, "account", None)
        tc = float(getattr(s, "total_collateral", 0) or 0)
        fc = float(getattr(s, "free_collateral", 0) or 0)
        btc, other = None, []
        for r in getattr(ps, "rows", []):
            if float(r.size or 0) == 0:
                continue
            if r.symbol_id == SYMBOL_ID:
                btc = r
            else:
                other.append(r)
        return tc, fc, btc, other


async def place_order_retry(acct: "Account", symbol: str, side: str, qty: float, limit: float):
    """place_order with 429 backoff -- the venue rate-limits the account/positions/order
    triad hit every round; a bare 429 used to crash the whole exit loop mid-unwind."""
    attempts = 5
    for attempt in range(attempts):
        try:
            return await acct.rc.place_order(symbol, side, quantity=qty, type="LIMIT",
                                              price=limit, time_in_force="IOC")
        except Exception as e:
            is_429 = "429" in str(e) or "Too Many Requests" in str(e)
            if not is_429 or attempt == attempts - 1:
                raise
            await asyncio.sleep(3.0 * (attempt + 1))


def ws(creds: dict):
    return GodarkClient(environment=Environment.TESTNET, **creds)


# ----------------------------------------------------------------------------- entry
async def enter(client, acct: Account, args, px_dp: int, qty_dp: int, start_eq: float) -> None:
    sign = 1 if args.side == "long" else -1
    side = "BUY" if sign > 0 else "SELL"
    target_notional = start_eq * args.lev * args.use
    print(f"\n=== ENTRY: {side} up to ${target_notional:,.0f} notional in "
          f"${args.slice_usd:,.0f} IOC clips, limit oracle {'+' if sign > 0 else '-'}"
          f"{args.max_slip_bp:g}bp ===")
    prev_abs, zero, pauses = None, 0, 0
    while True:
        _, fc, row, _ = await acct.snapshot()
        if row is not None and pos_sign(row) != sign:
            print("!! an OPPOSITE BTC position appeared -- stopping entry")
            return
        held = 0.0 if row is None else float(row.size)
        if prev_abs is not None:
            zero = zero + 1 if held - prev_abs <= 1e-9 else 0
        prev_abs = held
        px = oracle()
        have = held * px
        remaining = target_notional - have
        print(f"  [{now()}] holding {held:.4f} BTC (${have:,.0f})  free collateral "
              f"${fc:,.0f}  remaining ${max(remaining, 0):,.0f}")
        if remaining < max(1_000.0, 0.01 * target_notional):
            print("  entry complete")
            return
        if zero >= 3:
            pauses += 1
            if pauses > args.max_pauses:
                print(f"  book will not give more size at this limit -- keeping ${have:,.0f}")
                return
            print(f"  3 clips in a row filled nothing; waiting 20s for liquidity "
                  f"({pauses}/{args.max_pauses})")
            await asyncio.sleep(20)
            zero = 0
            continue
        qty = floor_to(min(args.slice_usd, remaining) / px, qty_dp)
        if qty <= 0:
            return
        limit = round(px * (1 + sign * args.max_slip_bp / 1e4), px_dp)
        try:
            # REST, not the WebSocket: the WS session kept dropping mid-entry and never
            # recovered in time. acct.rc is (re)opened by snapshot() above.
            ack = await place_order_retry(acct, SYMBOL, side, qty, limit)
            if not ack.success:
                raise RuntimeError(f"{ack.error_code} {ack.error}")
        except Exception as e:
            print_order_error("entry clip", e)
            blob = f"{getattr(e, 'error_code', '')} {e}".upper()
            if any(w in blob for w in STOP_ENTRY_WORDS):
                print("  margin/leverage limit reached -- keeping what is filled")
                return
        await asyncio.sleep(args.clip_pause)


# ----------------------------------------------------------------------------- exit
async def exit_all(client, acct: Account, args, px_dp: int, qty_dp: int, reason: str) -> bool:
    print(f"\n=== EXIT ({reason}) ===")
    try:
        await client.cancel_all_orders(SYMBOL)
    except Exception:
        pass
    prev, zero = None, 0
    for rnd in range(1, args.max_exit_rounds + 1):
        tc, _, row, _ = await acct.snapshot()
        if row is None:
            print(f"  FLAT.  collateral ${tc:,.2f}")
            return True
        sign, size = pos_sign(row), float(row.size)
        if prev is not None:
            zero = zero + 1 if size >= prev - 1e-9 else 0
        prev = size
        if zero >= 3:
            print("  clips are not filling -- trying close_all")
            try:
                await client.close_all(SYMBOL)
            except Exception as e:
                print_order_error("close_all", e)
            zero = 0
            await asyncio.sleep(3)
            continue
        px = oracle()
        clip = floor_to(args.slice_usd / px, qty_dp)
        qty = size if clip >= size else clip
        side = "SELL" if sign > 0 else "BUY"
        limit = round(px * (1 - sign * args.exit_slip_bp / 1e4), px_dp)
        print(f"  [{now()}] round {rnd}: {size:.4f} BTC left -> {side} {qty:.4f} IOC @ {limit:,.{px_dp}f}")
        try:
            # REST first (the WS session is unreliable). REST has no reduce_only, but qty is
            # capped at the live position size read just above, so it cannot flip the position.
            ack = await place_order_retry(acct, SYMBOL, side, qty, limit)
            if not ack.success:
                raise RuntimeError(f"{ack.error_code} {ack.error}")
        except Exception as e:
            print_order_error("exit clip", e)
        await asyncio.sleep(args.clip_pause)
    print("!! still not flat after max rounds -- run flatten_loop.py")
    return False


async def run_exit(creds: dict, acct: Account, args, px_dp: int, qty_dp: int, reason: str) -> bool:
    """exit_all with the WS client if it connects (for cancel_all / close_all), else REST only."""
    try:
        async with ws(creds) as client:
            await client.subscribe(["orders", "positions"])
            await asyncio.sleep(0.4)
            return await exit_all(client, acct, args, px_dp, qty_dp, reason)
    except Exception as e:
        print(f"  WS unavailable ({type(e).__name__}: {e}) -- exiting over REST only")
        return await exit_all(None, acct, args, px_dp, qty_dp, reason)


# ----------------------------------------------------------------------------- monitor
async def monitor(acct: Account, args, st: dict) -> str:
    """Returns 'tp', 'floor', 'deadline' or 'gone'. Read-only."""
    sign = st["sign"]
    deadline = datetime.fromisoformat(st["deadline"]) if st.get("deadline") else None
    last_print = 0.0
    loop = asyncio.get_running_loop()
    print(f"\n=== MONITOR every {args.poll_sec:g}s (Ctrl-C stops watching; the position stays open) ===")
    while True:
        try:
            tc, _, row, _ = await acct.snapshot()
        except Exception as e:
            print(f"  [{now()}] snapshot failed ({type(e).__name__}) -- retrying")
            await asyncio.sleep(5)
            continue
        if row is None:
            print(f"\n[{now()}] BTC position is gone (closed elsewhere or liquidated). "
                  f"collateral ${tc:,.2f}")
            return "gone"
        size, entry = float(row.size), float(row.entry_price)
        try:
            mark = float(row.mark_price) if row.mark_price else oracle()
        except Exception:
            mark = entry
        upnl = sign * size * (mark - entry)
        fee_in = entry * size * TAKER_BP / 1e4
        est_eq = st["start_equity"] - fee_in + upnl
        tp = tp_price(st["start_equity"], st["target_equity"], sign, entry, size, args.exit_cost_bp)
        liq = liq_estimate(st["start_equity"], sign, entry, size)
        if sign * (mark - tp) >= 0:
            print(f"\n[{now()}] TAKE-PROFIT: mark {mark:,.1f} crossed {tp:,.1f}  est equity ${est_eq:,.0f}")
            return "tp"
        if args.floor_equity and est_eq <= args.floor_equity:
            print(f"\n[{now()}] FLOOR: est equity ${est_eq:,.0f} <= ${args.floor_equity:,.0f}")
            return "floor"
        if deadline and datetime.now(timezone.utc) >= deadline:
            print(f"\n[{now()}] DEADLINE reached  est equity ${est_eq:,.0f}")
            return "deadline"
        t = loop.time()
        if t - last_print >= args.print_sec:
            last_print = t
            print(f"  [{now()}] mark {mark:,.1f}  {'LONG' if sign > 0 else 'SHORT'} {size:.4f} "
                  f"(${size * mark / 1e6:,.2f}M)  upnl {upnl:+,.0f}  est equity ${est_eq:,.0f}  "
                  f"| TP {tp:,.1f} ({sign * (tp - mark) / mark * 1e4:+.0f}bp)  "
                  f"liq~{liq:,.0f} ({sign * (mark - liq) / mark * 1e4:.0f}bp away)  "
                  f"[venue: collateral ${tc:,.0f}, upnl {float(row.unrealized_pnl or 0):+,.0f}]")
        await asyncio.sleep(args.poll_sec)


# ----------------------------------------------------------------------------- main
def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--side", choices=["long", "short"])
    p.add_argument("--lev", type=int, help="leverage to set on BTC (e.g. 10, 15, 20)")
    p.add_argument("--target-equity", type=float, help="take profit when equity reaches this (USD)")
    p.add_argument("--start-equity", type=float, default=None,
                   help="equity before the bet; default = total_collateral now (must be flat)")
    p.add_argument("--use", type=float, default=0.95, help="fraction of lev x equity to deploy")
    p.add_argument("--slice-usd", type=float, default=300_000)
    p.add_argument("--max-slip-bp", type=float, default=15.0, help="entry IOC limit vs oracle")
    p.add_argument("--exit-slip-bp", type=float, default=25.0, help="exit IOC limit vs oracle")
    p.add_argument("--exit-cost-bp", type=float, default=12.0, help="TP allowance: exit fee+slippage")
    p.add_argument("--floor-equity", type=float, default=0.0, help="optional: exit below this equity")
    p.add_argument("--deadline", default=None, help="optional UTC time to close, e.g. 2026-09-25T17:00:00")
    p.add_argument("--max-pauses", type=int, default=6)
    p.add_argument("--max-exit-rounds", type=int, default=600)
    p.add_argument("--clip-pause", type=float, default=1.2)
    p.add_argument("--poll-sec", type=float, default=3.0)
    p.add_argument("--print-sec", type=float, default=30.0)
    p.add_argument("--status", action="store_true")
    p.add_argument("--exit-now", action="store_true")
    p.add_argument("--live", action="store_true", help="actually send orders")
    return p.parse_args(argv)


async def run(args) -> int:
    load_dotenv()
    creds = {"api_key_id": get_first("GODARK_API_KEY_ID", "GDX_API_KEY_ID"),
             "api_secret": get_first("GODARK_API_SECRET", "GDX_API_SECRET"),
             "passphrase": get_first("GODARK_PASSPHRASE", "GDX_PASSPHRASE")}
    if not all(creds.values()):
        print("Missing credentials in .env", file=sys.stderr)
        return 1
    print(f"Mode: {'*** LIVE (paper account) ***' if args.live else 'DRY RUN -- nothing will be sent'}")

    px_dp, qty_dp = FALLBACK_DP
    try:
        row = fetch_instruments().get(SYMBOL, {})
        px_dp = int(row.get("price_decimals", px_dp))
        qty_dp = int(row.get("quantity_decimals", qty_dp))
        info = {k: v for k, v in row.items()
                if any(w in k.lower() for w in ("lev", "margin", "notional", "decimal", "tick", "lot", "min", "max"))}
        print(f"  instrument {SYMBOL}: {info}")
    except Exception as e:
        print(f"  instruments call failed ({type(e).__name__}); using decimals {FALLBACK_DP}")

    acct = Account(creds)
    try:
        tc, fc, row, other = await acct.snapshot()
        px = oracle()
        st = load_state()
        print(f"  collateral ${tc:,.2f}   free ${fc:,.2f}   BTC oracle {px:,.2f}")
        if row is not None:
            print(f"  BTC position: {'LONG' if pos_sign(row) > 0 else 'SHORT'} {float(row.size):.4f} "
                  f"@ {float(row.entry_price):,.1f}  lev {row.leverage}  upnl {float(row.unrealized_pnl or 0):+,.2f}")
        for r in other:
            print(f"  !! other position: symbol {r.symbol_id} {r.side} {r.size} -- it shares your margin")
        if st:
            print(f"  state file: {st.get('status')} {st.get('side')} {st.get('lev')}x  "
                  f"start ${st.get('start_equity', 0):,.0f} -> target ${st.get('target_equity', 0):,.0f}")

        if args.status:
            if st and row is not None:
                sign, size, entry = st["sign"], float(row.size), float(row.entry_price)
                tp = tp_price(st["start_equity"], st["target_equity"], sign, entry, size, args.exit_cost_bp)
                print(f"  TP {tp:,.1f} ({sign * (tp - px) / px * 1e4:+.0f}bp from oracle)   "
                      f"liq~{liq_estimate(st['start_equity'], sign, entry, size):,.0f}")
            return 0

        if args.exit_now:
            if row is None:
                print("  no BTC position to close")
                return 0
            if not args.live:
                print("  DRY RUN: would close the BTC position in reduce-only IOC clips. Add --live.")
                return 0
            await run_exit(creds, acct, args, px_dp, qty_dp, "manual --exit-now")
            if st:
                st["status"] = "done"
                save_state(st)
            return 0

        resuming = bool(st and st.get("status") in ("entering", "open") and row is not None)
        if resuming:
            print("\n  resuming the open bet from bold_state.json (will NOT add to it)")
            if st["status"] == "entering":
                st["status"] = "open"
            if args.deadline:
                st["deadline"] = norm_deadline(args.deadline)
            save_state(st)
        else:
            if not (args.side and args.lev and args.target_equity):
                print("\nNeed --side, --lev and --target-equity for a new bet.")
                return 1
            if row is not None and args.start_equity is None:
                print("\n!! You already hold BTC. Flatten first (flatten_loop.py) or pass --start-equity "
                      "(your equity before this position) to adopt it.")
                return 1
            start_eq = args.start_equity or tc
            if args.target_equity <= start_eq:
                print("\n--target-equity must be above your current equity.")
                return 1
            sign = 1 if args.side == "long" else -1
            notional = start_eq * args.lev * args.use
            size = notional / px
            tp = tp_price(start_eq, args.target_equity, sign, px, size, args.exit_cost_bp)
            liq = liq_estimate(start_eq, sign, px, size)
            gain = args.target_equity - start_eq
            print(f"\n=== PLAN ({args.side.upper()} {args.lev}x) ===")
            print(f"  start equity        ${start_eq:,.0f}")
            print(f"  target equity       ${args.target_equity:,.0f}   (+${gain:,.0f}, {gain / start_eq * 100:+.1f}%)")
            print(f"  notional            ${notional:,.0f}  = {size:.3f} BTC  in ~{math.ceil(notional / args.slice_usd)} clips of ${args.slice_usd:,.0f}")
            print(f"  entry fee (taker)   ~${notional * TAKER_BP / 1e4:,.0f}")
            print(f"  every 1% BTC move   ${notional / 100:,.0f}")
            print(f"  take-profit price   {tp:,.1f}   ({sign * (tp - px) / px * 100:+.2f}% from {px:,.1f}, net of costs)")
            print(f"  liquidation (est.)  {liq:,.0f}   ({-sign * (liq - px) / px * 100:.2f}% against you)")
            if args.floor_equity:
                print(f"  floor               exit if equity < ${args.floor_equity:,.0f}")
            if args.deadline:
                print(f"  deadline            close at {args.deadline} UTC")
            if not args.live:
                print("\nDRY RUN -- nothing sent. Re-run with --live to place the bet.")
                return 0

            st = {"status": "entering", "side": args.side, "sign": sign, "lev": args.lev,
                  "start_equity": start_eq, "target_equity": args.target_equity,
                  "deadline": norm_deadline(args.deadline),
                  "created": datetime.now(timezone.utc).isoformat()}
            save_state(st)
            # Entry runs entirely over REST (acct.rc): the WebSocket session was unreliable.
            await acct.snapshot()
            try:
                ack = await acct.rc.update_leverage(SYMBOL, args.lev)
                if not ack.success:
                    raise RuntimeError(f"{ack.error_code} {ack.error}")
                print(f"  leverage set: {ack}")
            except Exception as e:
                print_order_error("update_leverage", e)
                print("!! leverage was not accepted -- try a lower --lev. Nothing was traded.")
                st["status"] = "failed"
                save_state(st)
                return 1
            await enter(None, acct, args, px_dp, qty_dp, start_eq)
            tc, fc, row, _ = await acct.snapshot()
            if row is None:
                print("!! nothing filled. No position. (Book empty at this limit? try a wider --max-slip-bp)")
                st["status"] = "failed"
                save_state(st)
                return 1
            st.update(status="open", entry=float(row.entry_price), size=float(row.size))
            save_state(st)
            print(f"  IN: {float(row.size):.4f} BTC @ {float(row.entry_price):,.1f}  "
                  f"(${float(row.size) * px:,.0f})   collateral now ${tc:,.0f}")

        reason = await monitor(acct, args, st)
        if reason == "gone":
            st["status"] = "gone"
            save_state(st)
            return 0
        if not args.live:
            print("DRY RUN: exit condition hit but --live not set, so nothing was sent. "
                  "Run:  python bold.py --exit-now --live")
            return 0
        ok = await run_exit(creds, acct, args, px_dp, qty_dp, reason)
        tc, _, _, _ = await acct.snapshot()
        st.update(status="done" if ok else "exiting", final_collateral=tc)
        save_state(st)
        print(f"\nFinal collateral ${tc:,.2f}  (start ${st['start_equity']:,.0f}). "
              f"{'Target reached -- stop trading now.' if reason == 'tp' else ''}")
        return 0
    finally:
        await acct.close()


def main(argv=None) -> int:
    args = parse(argv)
    try:
        return asyncio.run(run(args))
    except KeyboardInterrupt:
        print("\nStopped watching. Any open position is still open -- "
              "re-run with --live to resume, or --exit-now --live to close.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
