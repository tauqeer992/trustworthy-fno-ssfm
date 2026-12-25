"""Final same-session timing rerun for the FNO-SSFM manuscript (v6).

Why: deployment-SSFM timing differed between sessions (9.25 vs 12.32 ms/sample),
so the speedup numbers need one careful, interleaved rerun. This script changes
no results, thresholds or claims by itself; it only measures timing again and
reports medians with spread, so the manuscript numbers can be confirmed or
corrected from one session.

Run from the canonical folder (the one containing data\\ and results\\):
    python scripts\\timing_rerun_24dec.py

Conditions: laptop plugged in, awake, heavy apps closed, nothing else running.
Writes results\\timing_rerun.json. Does NOT overwrite evaluation.json.
Quick check (smoke only, numbers are not results):
    python scripts\\timing_rerun_24dec.py --rounds 1
"""
import argparse, json, os, platform, statistics, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.model import EnhancedFNO
from src.ssfm import propagate

# Manuscript v6 numbers, for side-by-side comparison only.
V6 = {
    "deployment_ssfm100_ms_per_sample": 12.32,
    "batch1_ensemble_ms_per_sample": 14.34,
    "batch32_ensemble_ms_per_sample": 1.91,
    "test_id_batch1_speedup": 0.86,
    "test_id_batch32_speedup": 6.45,
    "pooled_batch32_speedup": 3.85,
}
# Fallback rates from the 23 Dec evaluation, used only if evaluation.json
# is not beside the checkpoint; the source actually used is recorded.
FALLBACK_DEFAULTS = {"test_id": 0.0, "pooled_f_le_0.25": 0.1048}


def summarise(values):
    v = sorted(values)
    q = lambda p: v[min(len(v) - 1, max(0, int(round(p * (len(v) - 1)))))]
    return {"median": float(statistics.median(v)), "min": float(v[0]),
            "max": float(v[-1]), "q1": float(q(0.25)), "q3": float(q(0.75)),
            "rounds": [float(x) for x in values]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=5,
                    help="interleaved timing rounds (default 5; 1 = smoke only)")
    args = ap.parse_args()
    if args.rounds < 1:
        raise SystemExit("--rounds must be at least 1")

    root = Path.cwd()
    for needed in ("results/ensemble.pt", "data/test_id.npz",
                   "src/model.py", "src/ssfm.py"):
        if not (root / needed).exists():
            raise SystemExit(
                f"Missing {needed} under {root}. Run from the canonical "
                "fno-ssfm-clean folder (the one containing data and results).")

    fallback = dict(FALLBACK_DEFAULTS)
    fallback_source = "manuscript v6 defaults (evaluation.json not found)"
    ev_path = root / "results" / "evaluation.json"
    if ev_path.exists():
        try:
            regimes = json.loads(ev_path.read_text())["regimes"]
            fallback = {k: float(regimes[k]["fallback_rate"]) for k in fallback}
            fallback_source = "results/evaluation.json regimes"
        except Exception as exc:  # keep defaults, but say so in the output
            fallback_source = f"manuscript v6 defaults (evaluation.json unreadable: {exc})"

    ck = torch.load("results/ensemble.pt", weights_only=False)
    models = []
    for s in ck["members"]:
        if s is None:
            raise SystemExit("checkpoint has an empty member - do not time")
        m = EnhancedFNO(width=ck["width"]); m.load_state_dict(s); m.eval()
        models.append(m)
    pm, ps = ck["p_mean"], ck["p_std"]

    d = np.load("data/test_id.npz"); X, P = d["inputs"], d["params"]
    if len(X) < 32:
        raise SystemExit(f"data/test_id.npz has only {len(X)} cases; need 32")
    x1 = torch.tensor(np.stack([X[:1].real, X[:1].imag], 1), dtype=torch.float32)
    p1 = (torch.tensor(P[:1], dtype=torch.float32) - pm) / ps
    x32 = torch.tensor(np.stack([X[:32].real, X[:32].imag], 1), dtype=torch.float32)
    p32 = (torch.tensor(P[:32], dtype=torch.float32) - pm) / ps

    print(f"folder: {root}")
    print(f"width={ck['width']} members={len(models)} rounds={args.rounds} "
          f"torch={torch.__version__} threads={torch.get_num_threads()} "
          f"numpy={np.__version__}")
    print(f"fallback rates {fallback} from {fallback_source}")
    if args.rounds == 1:
        print("SMOKE MODE: 1 round, numbers are not results.")

    def time_ensemble(xx, pp, reps):
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(reps):
                for m in models:
                    m(xx, pp)
        return (time.perf_counter() - t0) / reps / len(xx) * 1000.0

    def time_ssfm():
        t0 = time.perf_counter()
        for i in range(32):
            propagate(X[i], P[i, 3], P[i, 4], steps=100)
        return (time.perf_counter() - t0) / 32 * 1000.0

    # Warm-up (not timed): same shapes as the timed paths.
    with torch.no_grad():
        for m in models:
            m(x1, p1); m(x32, p32)
    propagate(X[0], P[0, 3], P[0, 4], steps=100)

    # Interleaved rounds, rotating order, so slow drift (heat, background
    # load) hits every method instead of only the one timed last.
    raw = {"batch1": [], "batch32": [], "ssfm100": []}
    jobs = [("batch1", lambda: time_ensemble(x1, p1, 20)),
            ("batch32", lambda: time_ensemble(x32, p32, 10)),
            ("ssfm100", time_ssfm)]
    for r in range(args.rounds):
        order = jobs[r % 3:] + jobs[:r % 3]
        for name, fn in order:
            raw[name].append(fn())
        print(f"round {r + 1}/{args.rounds}: " +
              "  ".join(f"{k}={raw[k][-1]:.2f} ms/sample" for k in raw),
              flush=True)

    # Speedups paired within each round (same-session by construction).
    speedups = {}
    for label, fb in fallback.items():
        for batch in ("batch1", "batch32"):
            vals = [s / (e + fb * s) for e, s in zip(raw[batch], raw["ssfm100"])]
            speedups[f"{label}_{batch}_speedup_vs_deployment"] = summarise(vals)

    out = {
        "purpose": "final same-session timing rerun for manuscript v6; "
                   "no thresholds, results or claims changed by this script",
        "smoke_only": args.rounds == 1,
        "rounds": args.rounds,
        "width": ck["width"], "members": len(models),
        "platform": platform.platform(), "processor": platform.processor(),
        "cpu_count": os.cpu_count(), "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(), "numpy": np.__version__,
        "fallback_rates": fallback, "fallback_source": fallback_source,
        "ms_per_sample": {
            "batch1_ensemble": summarise(raw["batch1"]),
            "batch32_ensemble": summarise(raw["batch32"]),
            "deployment_ssfm100": summarise(raw["ssfm100"]),
        },
        "speedups_paired_by_round": speedups,
        "manuscript_v6_for_comparison": V6,
    }
    Path("results").mkdir(exist_ok=True)
    with open("results/timing_rerun.json", "w") as f:
        json.dump(out, f, indent=2)

    print("\nMedian ms/sample (IQR in brackets), v6 in last column:")
    rows = [("deployment SSFM 100-step", out["ms_per_sample"]["deployment_ssfm100"],
             V6["deployment_ssfm100_ms_per_sample"]),
            ("ensemble batch 1", out["ms_per_sample"]["batch1_ensemble"],
             V6["batch1_ensemble_ms_per_sample"]),
            ("ensemble batch 32", out["ms_per_sample"]["batch32_ensemble"],
             V6["batch32_ensemble_ms_per_sample"])]
    for name, s, v6 in rows:
        print(f"  {name:26s} {s['median']:6.2f}  [{s['q1']:.2f}, {s['q3']:.2f}]"
              f"   v6 {v6:.2f}")
    print("Median speedup vs deployment SSFM (paired by round):")
    for key, v6 in [("test_id_batch1_speedup_vs_deployment", V6["test_id_batch1_speedup"]),
                    ("test_id_batch32_speedup_vs_deployment", V6["test_id_batch32_speedup"]),
                    ("pooled_f_le_0.25_batch32_speedup_vs_deployment", V6["pooled_batch32_speedup"])]:
        s = speedups[key]
        print(f"  {key:48s} {s['median']:5.2f}x  [{s['q1']:.2f}, {s['q3']:.2f}]"
              f"   v6 {v6:.2f}x")
    print("\nwrote results/timing_rerun.json - send that file plus this console output.")


if __name__ == "__main__":
    main()
