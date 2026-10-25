import os
import time
import statistics
import argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np

from models.organism import OrganismBlueprint
from models.environment import EnvironmentBlueprint
from core.curriculum import Curriculum
from systems.simulator import WormEnvironment


def run_triathlon(dna, blueprint, curriculum, tier_id):
    """Executes the exact zero-allocation 3-life triathlon from headless.py."""
    active_tier = curriculum.get_tier(tier_id)
    starting_yolk = getattr(active_tier, 'starting_yolk', 500.0)
    scores = []

    for _ in range(3):
        local_env_blueprint = EnvironmentBlueprint(
            width=900.0,
            height=800.0,
            num_foods=25,
            num_birds=active_tier.num_birds
        )
        env = WormEnvironment(
            dna,
            blueprint,
            curriculum,
            starting_yolk,
            local_env_blueprint,
            tier_id
        )

        spawn_x = env.worm_x[0]
        spawn_y = env.worm_y[0]
        max_x, min_x = spawn_x, spawn_x
        max_y, min_y = spawn_y, spawn_y

        food_eaten_count = 0
        bird_attack_count = 0

        while not env.is_dead:
            is_dead, _, meal_triggered, bird_attacking = env.step(fast_mode=True)
            if meal_triggered:
                food_eaten_count += 1
            if bird_attacking:
                bird_attack_count += 1

            wx = env.worm_x[0]
            wy = env.worm_y[0]
            if wx > max_x: max_x = wx
            elif wx < min_x: min_x = wx
            if wy > max_y: max_y = wy
            elif wy < min_y: min_y = wy

        food_bonus = 0
        for i in range(1, food_eaten_count + 1):
            food_bonus += int(5000 / i)

        dx = max(abs(max_x - spawn_x), abs(min_x - spawn_x))
        dy = max(abs(max_y - spawn_y), abs(min_y - spawn_y))
        safe_dist = dx if dx > dy else dy
        if env.spawn_radius is not None:
            safe_dist = min(float(env.spawn_radius), safe_dist)

        life_score = int((env.frames_lived // 10) + safe_dist + food_bonus - (bird_attack_count * 1000))
        scores.append(max(1, life_score))

    return int(statistics.median(scores))


def audit_scaling():
    parser = argparse.ArgumentParser(description="Multi-Core Saturation & Amdahl Scaling Auditor")
    parser.add_argument('--tier', type=int, default=0, help="Curriculum Tier to test (0-5).")
    parser.add_argument('--species', type=str, default="species_org_v7.json", help="Path to species JSON.")
    parser.add_argument('--evals', type=int, default=32, help="Number of candidate genomes per worker test.")
    args = parser.parse_args()

    print("=" * 75)
    print("🚀 MILESTONE 2: HEADLESS MULTI-CORE SCALING & SATURATION AUDIT")
    print("=" * 75)

    blueprint = OrganismBlueprint(json_path=args.species)
    curriculum = Curriculum(blueprint=blueprint)
    cpu_count = os.cpu_count() or 4
    print(f"Hardware Detected : {cpu_count} Logical CPU Cores")
    print(f"Curriculum Tier   : Tier {args.tier} ({curriculum.get_tier(args.tier).name})")
    print(f"Candidates Tested : {args.evals} genomes per thread tier")

    # Generate test genomes
    test_dnas = [
        np.random.uniform(-0.5, 0.5, blueprint.dna_length).astype(np.float64)
        for _ in range(args.evals)
    ]

    # Warm up JIT compilers once
    print("\n⚙️ Warming up Numba assembly pathways...")
    _ = run_triathlon(test_dnas[0], blueprint, curriculum, args.tier)
    print("✅ JIT warm-up complete.\n")

    # Determine worker tiers to test: 1, 2, 4, 8, 16, up to cpu_count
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
        t1 = time.perf_counter()

        elapsed = t1 - t0
        throughput = args.evals / elapsed  # Triathlons per second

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

    # Scaling Diagnosis
    max_workers, _, max_throughput, max_speedup, max_eff = results[-1]
    print("\n📊 AUDIT VERDICT:")
    if max_eff >= 75.0:
        print(f"  ✅ PRISTINE SCALING: {max_workers} threads achieved {max_speedup:.2f}x speedup ({max_eff:.1f}% efficiency).")
        print("     Zero GIL lock contention detected. Ready for full curriculum deployment.")
    elif max_eff >= 50.0:
        print(f"  ⚠️ ACCEPTABLE SCALING: {max_workers} threads achieved {max_speedup:.2f}x speedup ({max_eff:.1f}% efficiency).")
        print("     Memory bus saturation or CPU thermal throttling may be introducing mild drag.")
    else:
        print(f"  ❌ SUB-OPTIMAL SCALING: {max_workers} threads achieved only {max_speedup:.2f}x speedup ({max_eff:.1f}% efficiency).")
        print("     Check batch sizing or process lock contention in UniversalEvolutionEngine.")
    print("=" * 75)


if __name__ == "__main__":
    audit_scaling()
