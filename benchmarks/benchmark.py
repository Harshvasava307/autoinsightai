"""Performance benchmarking script for AutoInsight AI pipelines."""

from __future__ import annotations

from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.memory_optimizer import optimize_dataframe
from core.workflow_engine import run_automated_workflow


def generate_benchmark_df(n_rows: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=365, freq="D")
    states = ["CA", "NY", "TX", "FL", "IL", "WA", "GA", "OH"]
    categories = ["SUV", "Sedan", "Coupe", "Electric", "Luxury"]
    products = [f"Model {i}" for i in range(1, 21)]
    qty = rng.integers(1, 6, size=n_rows)
    price = rng.normal(58000, 14000, size=n_rows).clip(15000, 220000).round(2)
    return pd.DataFrame(
        {
            "Order ID": np.arange(1, n_rows + 1),
            "Order Date": rng.choice(dates, size=n_rows).astype(str),
            "State": rng.choice(states, size=n_rows),
            "Category": rng.choice(categories, size=n_rows),
            "Product": rng.choice(products, size=n_rows),
            "Quantity": qty,
            "Price": price,
            "Sales": (price * qty).round(2),
        }
    )


def run_benchmarks(sizes: tuple[int, ...] = (1_000, 10_000, 50_000)) -> list[dict]:
    results = []
    for n in sizes:
        df = generate_benchmark_df(n)
        t0 = time.perf_counter()
        opt_df, mem = optimize_dataframe(df, convert_categories=True)
        mem_time = time.perf_counter() - t0

        wf = run_automated_workflow(df, dataset_name=f"Benchmark_{n}", run_ml=False)
        results.append(
            {
                "rows": n,
                "raw_mb": mem.before_mb,
                "opt_mb": mem.after_mb,
                "saved_pct": mem.saved_pct,
                "mem_opt_s": round(mem_time, 3),
                "schema_s": wf.timings_sec.get("schema_detection", 0.0),
                "stats_s": wf.timings_sec.get("statistical_analysis", 0.0),
                "insights_s": wf.timings_sec.get("insights", 0.0),
                "total_s": wf.total_sec,
            }
        )
    return results


def main():
    print("AutoInsight AI — Performance Benchmark")
    print("=" * 84)
    print(f"{'Rows':>8} | {'Raw MB':>7} | {'Opt MB':>7} | {'Saved%':>6} | {'Schema':>7} | {'Stats':>7} | {'Insight':>7} | {'Total':>7}")
    print("-" * 84)
    for r in run_benchmarks():
        print(
            f"{r['rows']:>8,} | {r['raw_mb']:>7.2f} | {r['opt_mb']:>7.2f} | {r['saved_pct']:>5.1f}% | "
            f"{r['schema_s']:>6.3f}s | {r['stats_s']:>6.3f}s | {r['insights_s']:>6.3f}s | {r['total_s']:>6.3f}s"
        )


if __name__ == "__main__":
    main()
