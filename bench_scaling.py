#!/usr/bin/env python3
"""Multi-core saturation & Amdahl scaling auditor using WormEnvironment.evaluate_life()."""
import argparse
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

from models.organism import OrganismBlueprint
from models.environment import EnvironmentBlueprint
from core.curriculum import Curriculum
from systems.simulator import WormEnvironment


def run_triathlon(dna, blueprint, curriculum, tier_id):
    """Executes a 3-life amortized evaluate_life() triathlon matching headless.py."""
    active_tier = curriculum.get_tier(tier_id)
    starting_yolk = getattr(active_tier, "starting_yolk", 500.0)
    env_bp = EnvironmentBlueprint(
        width=900.0, height=800.0, num_foods=25, num_birds=active_tier.num_birds
    )
    env = WormEnvironment(dna, blueprint, curriculum, starting_yolk, env_bp, tier_id)
    scores = []
    for k in range(3):
        env.reset(dna=dna, starting_yolk=starting_yolk, curriculum_tier=tier_id, life_seed=1000 + k)
        scores.append(env.evaluate_life())
    return int(statistics.median(scores))


def audit_scaling():
    parser = argparse.ArgumentParser(description="Multi-Core Saturation & Amdahl Scaling Auditor")
    parser.add_argument("--tier", type=int, default=6, help="Curriculum Tier to test (0-6).")
    parser.add_argument("--species", type=str, default="species_org_v11.json", help="Path to species JSON.")
    parser.add_argument("--evals", type=int, default=16, help="Number of candidate genomes per worker test.")
    args = parser.parse_args()

    print("=" * 75)
    print("🚀 HEADLESS MULTI-CORE SCALING & SATURATION AUDIT (v11)")
    print("=" * 75)

    blueprint = OrganismBlueprint(json_path=args.species)
    curriculum = Curriculum(blueprint=blueprint)
    cpu_count = os.cpu_count() or 4
    print(f"Hardware Detected : {cpu_count} Logical CPU Cores")
    print(f"Curriculum Tier   : Tier {args.tier} ({curriculum.get_tier(args.tier).name})")
    print(f"Candidates Tested : {args.evals} genomes per thread tier")

    test_dnas = []
    for _ in range(args.evals):
        d = np.random.uniform(-0.5, 0.5, blueprint.dna_length).astype(np.float64)
        d[blueprint.synapse_count:] = blueprint.physio_start.copy()
        test_dnas.append(d)

    print("\n⚙️ Warming up Numba assembly pathways...")
    _ = run_triathlon(test_dnas[0], blueprint, curriculum, args.tier)
    print("✅ JIT warm-up complete.\n")

    worker_tiers = [1]
    w = 2
    while w <= cpu_count:
        worker_tiers.append(w)
        w *= 2
    if cpu_count not in worker_tiers:
        worker_tiers.append(cpu_count)
    worker_tiers.sort()

    baseline_time = None
    results = []

    print("-" * 75)
    print(f"{'Workers':<10}{'Batch Time':<15}{'Throughput':<20}{'Speedup':<15}{'Efficiency':<12}")
    print("-" * 75)

    for workers in worker_tiers:
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(run_triathlon, dna, blueprint, curriculum, args.tier)
                for dna in test_dnas
            ]
            _ = [f.result() for f in futures]
        elapsed = time.perf_counter() - t0
        throughput = args.evals / elapsed

        if baseline_time is None:
            baseline_time = elapsed
            speedup = 1.0
            efficiency = 100.0
        else:
            speedup = baseline_time / elapsed
            efficiency = (speedup / workers) * 100.0

        results.append((workers, elapsed, throughput, speedup, efficiency))
        print(f"{workers:<10}{elapsed:>8.2f} s       {throughput:>7.2f} org/s       {speedup:>6.2f}x        {efficiency:>6.1f}%")

    print("-" * 75)
    max_workers, _, _, max_speedup, max_eff = results[-1]
    print(f"  {max_workers} threads achieved {max_speedup:.2f}x speedup ({max_eff:.1f}% efficiency).")
    print("=" * 75)


if __name__ == "__main__":
    audit_scaling()
