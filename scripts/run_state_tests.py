from __future__ import annotations

import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def run_phase(name: str, script: str):
    print(f"\n{'='*70}")
    print(f"  RUNNING: {name}")
    print(f"{'='*70}")
    t0 = time.time()
    ret = __import__("subprocess").run(
        [sys.executable, f"scripts/{script}"],
        cwd=str(Path(__file__).resolve().parent.parent),
    )
    elapsed = time.time() - t0
    status = "OK" if ret.returncode == 0 else "FAILED"
    print(f"\n  {name}: {status} ({elapsed:.0f}s)")
    return ret.returncode == 0


def main():
    print("=" * 70)
    print("MASTER ORCHESTRATOR: Is p* a Genuine Latent Market State?")
    print("=" * 70)

    phases = [
        ("Phase 1A: Mechanical Overlap", "test_mechanical_overlap.py"),
        ("Phase 1B-1D: Null Models", "test_null_models.py"),
        ("Phase 7: DGP Comparison", "test_dgp_comparison.py"),
        ("Phase 2: State Durations", "test_state_durations.py"),
        ("Phase 3: Lead-Lag Analysis", "test_lead_lag.py"),
        ("Phase 5-6: HMM", "test_hmm.py"),
        ("Phase 4: Information Content", "test_information_content.py"),
        ("Phase 8: Visualization", "plot_state_analysis.py"),
    ]

    results = {}
    for name, script in phases:
        results[name] = run_phase(name, script)

    print("\n\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    for name, success in results.items():
        status = "PASS" if success else "FAIL"
        print(f"  [{status}] {name}")
    print("=" * 70)


if __name__ == "__main__":
    main()
