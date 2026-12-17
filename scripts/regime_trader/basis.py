#!/usr/bin/env python3
"""
Measure GoDark's basis vs the reference feeds, properly, and log a time series.

METHOD
  One mass_quote carries up to 20 post-only legs. Ladder them across a price
  range in a SINGLE batch: legs that would cross are rejected (2018), legs that
  would rest come back 'open'. The boundary between them is the opposing touch.
  Because it is one batch, all legs are priced at the same instant -- which the
  previous sequential binary search was not (that is why ETH came back with a
  bid above its ask, an impossible book).

  Post-only means nothing can take liquidity. Resting legs are cancelled at once.

WHY
  If GoDark's mid sits at a persistent, mean-reverting offset to Pyth/Binance/HL,
  that is a tradeable signal: buy the venue when it is cheap against the outside
  world, unwind on convergence. This script produces the data to decide whether
  that basis is real and whether it clears the ~1bp round-trip cost.
"""
from __future__ import annotations
import asyncio, csv, sys, time
from datetime import datetime, timezone
from pathlib import Path
_ROOT = Path(__file__).resolve().parent.parent.parent
for p in ("gdx-examples", "gdx-examples/examples", "gdx-examples/sdk"):
    sys.path.insert(0, str(_ROOT / p))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dotenv import get_first, load_dotenv  # type: ignore
from godark import Environment, GodarkClient  # type: ignore
from feed import ReferenceBook, fetch_instruments

MARKETS = {"BTC": "BTC-USDC-PERP", "ETH": "ETH-USDC-PERP", "SOL": "SOL-USDC-PERP"}
LEG_NOTIONAL = 260.0      # just above the measured $125-250 min notional
N_LEGS       = 10         # per side, per batch (20 max total)
SPAN_BPS     = 12.0       # ladder spans mid +/- SPAN_BPS
SAMPLE_SEC   = 30
OUT = Path(__file__).resolve().parent / "basis_log.csv"


async def ladder(client, symbol, side, mid, px_dp, qty):
    """One batch of post-only legs across the span. Returns the touch price."""
    if side == "BUY":
        # ascending: the lowest REJECTED price is the ask
        prices = [round(mid * (1 + (-SPAN_BPS + i * (2*SPAN_BPS/(N_LEGS-1)))/1e4), px_dp)
                  for i in range(N_LEGS)]
    else:
        prices = [round(mid * (1 + (-SPAN_BPS + i * (2*SPAN_BPS/(N_LEGS-1)))/1e4), px_dp)
                  for i in range(N_LEGS)]
    legs = [{"side": side, "price": p, "quantity": qty, "time_in_force": "GTC"} for p in prices]
    try:
        ack = await client.mass_quote(symbol, legs, post_only=True)
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"

    rested, crossed, ids = [], [], []
    for p, r in zip(prices, ack.results):
        if r.status in ("open", "filled"):
            rested.append(p)
            if r.new_order_id:
                ids.append(r.new_order_id)
        else:
            crossed.append(p)
    if ids:
        try:
            await client.batch_cancel(symbol, [int(i) for i in ids])
        except Exception:
            try:
                await client.cancel_all_orders(symbol)
            except Exception:
                pass
    if not crossed or not rested:
        return None, ("all rested" if not crossed else "all crossed")
    # BUY: lowest crossed price == the ask.  SELL: highest crossed == the bid.
    return (min(crossed) if side == "BUY" else max(crossed)), None


async def main() -> int:
    load_dotenv()
    creds = {"api_key_id": get_first("GODARK_API_KEY_ID"),
             "api_secret": get_first("GODARK_API_SECRET"),
             "passphrase": get_first("GODARK_PASSPHRASE")}
    minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0

    refs = ReferenceBook(list(MARKETS)); refs.probe()
    try:
        instruments = fetch_instruments()
    except Exception:
        instruments = {}

    new = not OUT.exists()
    fh = open(OUT, "a", newline="")
    w = csv.writer(fh)
    if new:
        w.writerow(["ts","asset","ref_mid","gdx_bid","gdx_ask","gdx_mid",
                    "spread_bp","basis_bp","note"])

    async with GodarkClient(environment=Environment.TESTNET, **creds) as client:
        await client.subscribe(["orders"]); await asyncio.sleep(0.4)
        print(f"connected. sampling every {SAMPLE_SEC}s for {minutes:.0f} min -> {OUT.name}")
        print(f"{'time':9}{'sym':5}{'ref mid':>11}{'gdx bid':>11}{'gdx ask':>11}"
              f"{'spr':>7}{'basis':>8}  note")
        deadline = time.time() + minutes * 60
        while time.time() < deadline:
            snap = refs.read_all()
            for asset, symbol in MARKETS.items():
                if asset not in snap:
                    continue
                mid = snap[asset][0]
                row = instruments.get(symbol, {})
                px_dp = int(row.get("price_decimals", 2))
                qty_dp = int(row.get("quantity_decimals", 3))
                qty = round(max(LEG_NOTIONAL / mid, 10 ** -qty_dp), qty_dp)

                ask, e1 = await ladder(client, symbol, "BUY",  mid, px_dp, qty)
                bid, e2 = await ladder(client, symbol, "SELL", mid, px_dp, qty)
                ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
                if bid and ask:
                    gmid = (bid + ask) / 2
                    spr = (ask - bid) / gmid * 1e4
                    bas = (gmid - mid) / mid * 1e4
                    w.writerow([ts, asset, f"{mid:.4f}", f"{bid:.4f}", f"{ask:.4f}",
                                f"{gmid:.4f}", f"{spr:.2f}", f"{bas:.2f}", ""])
                    print(f"{time.strftime('%H:%M:%S'):9}{asset:5}{mid:>11,.2f}{bid:>11,.2f}"
                          f"{ask:>11,.2f}{spr:>6.1f}b{bas:>+7.1f}b")
                else:
                    note = e1 or e2 or "no touch"
                    w.writerow([ts, asset, f"{mid:.4f}","","","","","", note])
                    print(f"{time.strftime('%H:%M:%S'):9}{asset:5}{mid:>11,.2f}"
                          f"{'-':>11}{'-':>11}{'-':>7}{'-':>8}  {note}")
                fh.flush()
            await asyncio.sleep(SAMPLE_SEC)

        for s in MARKETS.values():
            try:
                await client.cancel_all_orders(s)
            except Exception:
                pass
    fh.close()
    print(f"\ndone -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
