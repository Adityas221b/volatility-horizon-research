#!/usr/bin/env python3
"""
Find where GoDark's hidden book actually is, without trading.

A post-only order that would cross is REJECTED (error 2018), not executed. So we
can binary-search for the touch at zero execution risk: walk the price until it
flips between "rests" and "rejected". The flip point is the opposing best quote.

Why this matters: our maker was quoting +/-8bp around the Binance/Hyperliquid
mid. SOL rejected with 2018, which means GoDark's ask sits BELOW that external
mid -- the venue has a basis against the reference feeds. Quoting around the
wrong centre means one side crosses (rejected) and the other rests nowhere near
the real book, which fills never.
"""
from __future__ import annotations
import asyncio, sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parent.parent.parent
for p in ("gdx-examples", "gdx-examples/examples", "gdx-examples/sdk"):
    sys.path.insert(0, str(_ROOT / p))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dotenv import get_first, load_dotenv  # type: ignore
from godark import (Environment, GodarkClient, OrderType, PlaceOrderOptions,  # type: ignore
                    Side, TimeInForce)
from godark.errors import OrderError  # type: ignore
from feed import ReferenceBook, fetch_instruments

MARKETS = {"BTC": "BTC-USDC-PERP", "ETH": "ETH-USDC-PERP", "SOL": "SOL-USDC-PERP"}
PROBE_START_NOTIONAL = 250.0   # auto-doubles until the venue accepts the size
PROBE_MAX_NOTIONAL   = 8_000.0
ITERS = 9                  # 9 halvings of a +/-40bp window ~= 0.16bp resolution


async def rests(client, symbol, side, price, qty):
    """True = rested. False = would cross (2018). None = some other error.

    Conflating 'other error' with 'crossed' is what made the first run
    meaningless: every probe was BELOW_MIN_NOTIONAL and read as a cross.
    """
    try:
        ack = await client.place_order(
            symbol, side, OrderType.LIMIT, qty, price=price,
            time_in_force=TimeInForce.GTC,
            options=PlaceOrderOptions(post_only=True), confirmation="ack",
        )
    except OrderError as e:
        code = e.error_code
        if str(code) in ("2018", "POST_ONLY_WOULD_CROSS"):
            return False
        return ("err", code, str(e))
    except Exception as e:
        return ("err", type(e).__name__, str(e))
    try:
        await client.cancel_order(ack.order_id, symbol)
    except Exception:
        pass
    return True


async def calibrate_size(client, symbol, mid, px_dp, qty_dp) -> tuple[float, float] | None:
    """Double the probe size until the venue stops saying BELOW_MIN_NOTIONAL.
    Returns (qty, notional) -- also tells us the venue's minimum order size."""
    notional = PROBE_START_NOTIONAL
    far = round(mid * 0.95, px_dp)          # 5% below: cannot cross, only size errors
    while notional <= PROBE_MAX_NOTIONAL:
        qty = round(notional / mid, qty_dp)
        if qty <= 0:
            notional *= 2; continue
        r = await rests(client, symbol, Side.BUY, far, qty)
        if r is True:
            return qty, notional
        if isinstance(r, tuple) and str(r[1]) in ("2013", "BELOW_MIN_NOTIONAL"):
            notional *= 2; continue
        print(f"      calibration stopped: {r}")
        return None
    return None


async def find_touch(client, symbol, side, mid, px_dp, qty) -> float | None:
    """
    BUY: highest price that still rests -> just under best ask.
    SELL: lowest price that still rests -> just above best bid.
    """
    lo, hi = mid * 0.99, mid * 1.01          # +/-100bp bracket
    if side == Side.BUY:
        if await rests(client, symbol, side, round(hi, px_dp), qty) is True:
            return None                       # rests even 100bp high -> no ask within band
        if await rests(client, symbol, side, round(lo, px_dp), qty) is not True:
            return None                       # crosses even 100bp low -> book far below
        for _ in range(ITERS):
            m = round((lo + hi) / 2, px_dp)
            if await rests(client, symbol, side, m, qty) is True:
                lo = m
            else:
                hi = m
        return lo
    else:
        if await rests(client, symbol, side, round(lo, px_dp), qty) is True:
            return None
        if await rests(client, symbol, side, round(hi, px_dp), qty) is not True:
            return None
        for _ in range(ITERS):
            m = round((lo + hi) / 2, px_dp)
            if await rests(client, symbol, side, m, qty) is True:
                hi = m
            else:
                lo = m
        return hi


async def main() -> int:
    load_dotenv()
    creds = {"api_key_id": get_first("GODARK_API_KEY_ID"),
             "api_secret": get_first("GODARK_API_SECRET"),
             "passphrase": get_first("GODARK_PASSPHRASE")}

    refs = ReferenceBook(list(MARKETS)); refs.probe()
    snap = refs.read_all()
    try:
        instruments = fetch_instruments()
    except Exception:
        instruments = {}

    async with GodarkClient(environment=Environment.TESTNET, **creds) as client:
        await client.subscribe(["orders"])
        await asyncio.sleep(0.4)
        print(f"connected {client.user_uuid}\n")
        print(f"{'sym':4}{'ref mid':>12}{'gdx bid':>12}{'gdx ask':>12}"
              f"{'gdx mid':>12}{'spread':>9}{'basis vs ref':>14}")
        print("-" * 75)

        for asset, symbol in MARKETS.items():
            if asset not in snap:
                continue
            mid = snap[asset][0]
            row = instruments.get(symbol, {})
            px_dp = int(row.get("price_decimals", 2))
            qty_dp = int(row.get("quantity_decimals", 3))
            cal = await calibrate_size(client, symbol, mid, px_dp, qty_dp)
            if cal is None:
                print(f"{asset:4}{mid:>12,.2f}   could not find an acceptable probe size")
                continue
            qty, notional = cal
            print(f"  {asset}: probe size {qty} (~${notional:,.0f}) accepted "
                  f"-> venue min notional is between ${notional/2:,.0f} and ${notional:,.0f}")

            ask = await find_touch(client, symbol, Side.BUY, mid, px_dp, qty)
            bid = await find_touch(client, symbol, Side.SELL, mid, px_dp, qty)

            if bid and ask:
                gmid = (bid + ask) / 2
                sp = (ask - bid) / gmid * 1e4
                basis = (gmid - mid) / mid * 1e4
                print(f"{asset:4}{mid:>12,.2f}{bid:>12,.2f}{ask:>12,.2f}"
                      f"{gmid:>12,.2f}{sp:>8.1f}b{basis:>+13.1f}b")
            else:
                print(f"{asset:4}{mid:>12,.2f}{'?' if not bid else f'{bid:,.2f}':>12}"
                      f"{'?' if not ask else f'{ask:,.2f}':>12}"
                      f"{'—':>12}{'—':>9}{'  (no touch in +/-40bp)':>14}")

        for symbol in MARKETS.values():
            try:
                await client.cancel_all_orders(symbol)
            except Exception:
                pass
        print("\ncleaned up all probe orders")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
