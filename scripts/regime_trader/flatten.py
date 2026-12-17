#!/usr/bin/env python3
"""Cancel every order and close every position. Run this when things get away."""
from __future__ import annotations
import asyncio, sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parent.parent.parent
for p in ("gdx-examples", "gdx-examples/examples", "gdx-examples/sdk"):
    sys.path.insert(0, str(_ROOT / p))

from dotenv import get_first, load_dotenv  # type: ignore
from godark import Environment, GodarkClient  # type: ignore
from godark.rest_client import GodarkRestClient  # type: ignore

MARKETS = ["BTC-USDC-PERP", "ETH-USDC-PERP", "SOL-USDC-PERP"]
SID = {1: "BTC", 2: "ETH", 5: "SOL"}


async def show(creds, label):
    async with GodarkRestClient(**creds) as rc:
        acct = await rc.get_account()
        s = getattr(acct, "account", None)
        print(f"  {label}: total_collateral {getattr(s,'total_collateral','?')}")
        ps = await rc.get_positions()
        rows = list(getattr(ps, "rows", []))
        if not rows:
            print("    positions: FLAT")
        for r in rows:
            print(f"    {SID.get(r.symbol_id, r.symbol_id)} {r.side} size={r.size} "
                  f"mark={r.mark_price} upnl={r.unrealized_pnl}")
        return rows


async def main() -> int:
    load_dotenv()
    creds = {"api_key_id": get_first("GODARK_API_KEY_ID"),
             "api_secret": get_first("GODARK_API_SECRET"),
             "passphrase": get_first("GODARK_PASSPHRASE")}
    print("BEFORE")
    await show(creds, "account")

    async with GodarkClient(environment=Environment.TESTNET, **creds) as client:
        await client.subscribe(["orders", "positions"]); await asyncio.sleep(0.4)
        for sym in MARKETS:
            try:
                c = await client.cancel_all_orders(sym)
                print(f"  cancelled {getattr(c,'count',0)} order(s) on {sym}")
            except Exception as e:
                print(f"  cancel {sym}: {type(e).__name__}: {e}")
        for sym in MARKETS:
            try:
                c = await client.close_all(sym)
                print(f"  closed {getattr(c,'count',0)} position(s) on {sym}")
            except Exception as e:
                print(f"  close {sym}: {type(e).__name__}: {e}")
        await asyncio.sleep(2.0)

    print("AFTER")
    rows = await show(creds, "account")
    print("\nFLAT" if not rows else "\n!! still holding -- run again or close in the UI")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
