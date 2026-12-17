#!/usr/bin/env python3
"""Ground truth: can we place a resting order at all, and what is on the book?"""
from __future__ import annotations
import asyncio, sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parent.parent.parent
for p in ("gdx-examples", "gdx-examples/examples", "gdx-examples/sdk"):
    sys.path.insert(0, str(_ROOT / p))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dotenv import get_first, load_dotenv  # type: ignore
from godark import Environment, GodarkClient, OrderType, PlaceOrderOptions, Side, TimeInForce  # type: ignore
from godark.rest_client import GodarkRestClient  # type: ignore
from feed import ReferenceBook

SYMBOL = "BTC-USDC-PERP"


async def main() -> int:
    load_dotenv()
    creds = {"api_key_id": get_first("GODARK_API_KEY_ID"),
             "api_secret": get_first("GODARK_API_SECRET"),
             "passphrase": get_first("GODARK_PASSPHRASE")}

    refs = ReferenceBook(["BTC"]); refs.probe()
    mid = refs.read_all()["BTC"][0]
    print(f"reference mid = {mid:,.1f}")

    # 1. what is already resting from the last 70 minutes?
    async with GodarkRestClient(**creds) as rc:
        snap = await rc.get_open_orders()
        rows = list(getattr(snap, "rows", []))
        print(f"\nOPEN ORDERS ON BOOK: {len(rows)}")
        for r in rows[:15]:
            print(f"  id={r.order_id} sym={r.symbol_id} {r.side} {r.quantity}@{r.price} "
                  f"status={r.order_status} filled={r.filled_qty} post_only={getattr(r,'post_only',None)}")
        if len(rows) > 15:
            print(f"  ... and {len(rows)-15} more")

    # 2. place ONE post-only bid well below market and report the ack verbatim
    async with GodarkClient(environment=Environment.TESTNET, **creds) as client:
        await client.subscribe(["orders"])
        await asyncio.sleep(0.5)
        px = round(mid * 0.995, 1)          # 50bp below -- must not cross
        print(f"\nplacing post-only BUY 0.001 @ {px:,.1f} (50bp below mid)")
        try:
            ack = await client.place_order(
                SYMBOL, Side.BUY, OrderType.LIMIT, 0.001, price=px,
                time_in_force=TimeInForce.GTC,
                options=PlaceOrderOptions(post_only=True),
            )
            print(f"  ACK order_id={ack.order_id}")
        except Exception as e:
            print(f"  REJECTED: {type(e).__name__}: {e}")
            return 1

        await asyncio.sleep(2)

        # 3. is it actually resting?
        async with GodarkRestClient(**creds) as rc:
            snap = await rc.get_open_orders()
            rows = [r for r in getattr(snap, "rows", [])]
            mine = [r for r in rows if str(r.order_id) == str(ack.order_id)]
            print(f"  on book after 2s: {'YES' if mine else 'NO'} (total open now {len(rows)})")

        # 4. now test a mass_quote round trip and print every leg result
        print(f"\nmass_quote 2 legs post_only around mid")
        legs = [{"side": "BUY",  "price": round(mid*0.9992, 1), "quantity": 0.001, "time_in_force": "GTC"},
                {"side": "SELL", "price": round(mid*1.0008, 1), "quantity": 0.001, "time_in_force": "GTC"}]
        try:
            mq = await client.mass_quote(SYMBOL, legs, post_only=True)
            print(f"  success={mq.success} seq={mq.sequence}")
            for r in mq.results:
                print(f"   leg{r.leg_index}: status={r.status} new_id={r.new_order_id} "
                      f"cancelled={r.cancelled_order_id} err={r.error_code} fills={r.fill_count}")
        except Exception as e:
            print(f"  mass_quote raised {type(e).__name__}: {e}")

        await asyncio.sleep(1)
        print("\ncleaning up: cancel_all")
        try:
            c = await client.cancel_all_orders(SYMBOL)
            print(f"  cancelled {c.count} orders")
        except Exception as e:
            print(f"  cancel_all failed: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
