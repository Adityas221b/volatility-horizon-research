#!/usr/bin/env python3
"""
Repeatedly close until flat. close_all only takes a few units per call against a
thin book (ETH open interest venue-wide is ~$2.9M, your position was ~5% of it),
so one call is nowhere near enough.

Usage:  python flatten_loop.py [max_rounds]
Stops early if a round closes nothing, so it cannot spin forever.
"""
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


async def snapshot(creds):
    async with GodarkRestClient(**creds) as rc:
        acct = await rc.get_account()
        s = getattr(acct, "account", None)
        coll = float(getattr(s, "total_collateral", 0) or 0)
        ps = await rc.get_positions()
        rows = [(SID.get(r.symbol_id, r.symbol_id), str(r.side), float(r.size),
                 float(r.unrealized_pnl or 0)) for r in getattr(ps, "rows", [])]
        return coll, rows


async def main() -> int:
    load_dotenv()
    creds = {"api_key_id": get_first("GODARK_API_KEY_ID"),
             "api_secret": get_first("GODARK_API_SECRET"),
             "passphrase": get_first("GODARK_PASSPHRASE")}
    max_rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 40

    coll0, rows0 = await snapshot(creds)
    print(f"start collateral {coll0:,.2f}")
    for a, sd, sz, up in rows0:
        print(f"  {a} {sd} {sz} upnl {up:+,.2f}")
    if not rows0:
        print("already flat"); return 0

    async with GodarkClient(environment=Environment.TESTNET, **creds) as client:
        await client.subscribe(["orders", "positions"]); await asyncio.sleep(0.4)
        for sym in MARKETS:
            try: await client.cancel_all_orders(sym)
            except Exception: pass

        prev = sum(abs(r[2]) for r in rows0)
        for rnd in range(1, max_rounds + 1):
            for sym in MARKETS:
                try: await client.close_all(sym)
                except Exception: pass
            await asyncio.sleep(1.5)
            coll, rows = await snapshot(creds)
            total = sum(abs(r[2]) for r in rows)
            desc = "  ".join(f"{a} {sd} {sz:g}" for a, sd, sz, _ in rows) or "FLAT"
            print(f"  round {rnd:2}: {desc}  | collateral {coll:,.2f}  (closed {prev-total:+.4f})")
            if not rows:
                print("\nFLAT"); break
            if prev - total <= 1e-9:
                print("\n!! a round closed nothing -- no liquidity right now.")
                print("   Wait a few minutes and rerun, or close manually in the UI.")
                break
            prev = total

    coll1, rows1 = await snapshot(creds)
    print(f"\nend collateral {coll1:,.2f}   realized this run {coll1-coll0:+,.2f}")
    for a, sd, sz, up in rows1:
        print(f"  still open: {a} {sd} {sz} upnl {up:+,.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
