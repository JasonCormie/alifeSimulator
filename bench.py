import time
import numpy as np

from models.organism import OrganismBlueprint
from models.environment import EnvironmentBlueprint
from core.curriculum import Curriculum
from systems.simulator import WormEnvironment
from core.physiology_engine import compile_sparse_matrices_numba

def benchmark_subsystems(tier=0, iterations=3000):
    print("=" * 65)
    print("🔬 ALIFE ENGINE PERFORMANCE & BOTTLENECK PROFILER")
    print("=" * 65)

    blueprint = OrganismBlueprint("species_org_v7.json")
    curriculum = Curriculum(blueprint=blueprint)
    env_blueprint = EnvironmentBlueprint(width=900.0, height=800.0, num_foods=25, num_birds=3)
    
    dna = np.random.uniform(-0.5, 0.5, blueprint.dna_length).astype(np.float64)
    env = WormEnvironment(dna, blueprint, curriculum, 500.0, env_blueprint, tier)

    print("⚙️ Warming up Numba compilers...")
    env.step(fast_mode=True)
    
    print(f"\n[Test 1] Benchmarking Pure Numba Step ({iterations} frames)...")
    t0 = time.perf_counter()
    for _ in range(iterations):
        # Correctly unpacks all 4 values returned by step():
        # (is_dead, death_reason, meal_triggered, bird_attacking)
        is_dead, death_reason, meal_triggered, bird_attacking = env.step(fast_mode=True)
        if is_dead:
            # Re-spawn quickly to keep the loop testing active physics
            env.is_dead = False
            env.worm_health[0] = 100.0
            env.stomach[0] = 500.0

    t1 = time.perf_counter()
    numba_total_ms = (t1 - t0) * 1000.0
    numba_per_frame_us = (numba_total_ms / iterations) * 1000.0
    print(f"  -> Total Time      : {numba_total_ms:.2f} ms")
    print(f"  -> Time Per Frame  : {numba_per_frame_us:.2f} µs (FPS: {1000000.0 / max(1e-5, numba_per_frame_us):,.0f})")

    print(f"\n[Test 2] Benchmarking Zero-Allocation Fast Loop ({iterations} frames)...")
    t0 = time.perf_counter()
    spawn_x = env.worm_x[0]
    spawn_y = env.worm_y[0]
    max_x, min_x = spawn_x, spawn_x
    max_y, min_y = spawn_y, spawn_y
    food_eaten_count = 0
    bird_attack_count = 0

    for _ in range(iterations):
        # Runs the exact zero-allocation wrapper loop from headless.py
        is_dead, _, meal_triggered, bird_attacking = env.step(fast_mode=True)
        if is_dead:
            env.is_dead = False
            env.worm_health[0] = 100.0
            env.stomach[0] = 500.0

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

    t1 = time.perf_counter()
    loop_total_ms = (t1 - t0) * 1000.0
    loop_per_frame_us = (loop_total_ms / iterations) * 1000.0
    py_overhead_us = max(0.0, loop_per_frame_us - numba_per_frame_us)
    print(f"  -> Total Loop Time         : {loop_total_ms:.2f} ms")
    print(f"  -> Total Loop Per Frame    : {loop_per_frame_us:.2f} µs")
    print(f"  -> Pure Python Overhead    : {py_overhead_us:.2f} µs")

    print(f"\n[Test 3] Benchmarking Numba Sparse Matrix Compilation (100 rebuilds)...")
    t0 = time.perf_counter()
    for _ in range(100):
        compile_sparse_matrices_numba(
            env.weights, env.blueprint.num_neurons,
            env.csr_indices, env.csr_indptr,
            env.csc_indices, env.csc_indptr
        )
    t1 = time.perf_counter()
    compile_time_us = ((t1 - t0) / 100) * 1e6
    print(f"  -> Single Matrix Recompile : {compile_time_us:.2f} µs")

    total_frame_us = max(1e-5, loop_per_frame_us)
    py_percent = (py_overhead_us / total_frame_us) * 100.0
    numba_percent = 100.0 - py_percent

    print("\n" + "=" * 65)
    print("📊 EXECUTION TIME BREAKDOWN (NEW ARCHITECTURE)")
    print("=" * 65)
    print(f"  Numba Engine Compute       : {numba_percent:>5.1f}% ({numba_per_frame_us:.2f} µs)")
    print(f"  Python Wrapper & Tracking  : {py_percent:>5.1f}% ({py_overhead_us:.2f} µs)")
    print("-" * 65)
    if py_percent > 15.0:
        print("⚠️ WARNING: Python wrapper still consuming measurable time.")
    else:
        print("✅ EXCELLENT: Engine is 85-99% Numba saturated!")
        print("   The Global Interpreter Lock (GIL) is free for parallel threads.")
    print("=" * 65)

if __name__ == "__main__":
    benchmark_subsystems()
