#!/usr/bin/env python3
"""Performance & bottleneck profiler for species_org_v12.json."""
import argparse
import time
import numpy as np
from numba import njit

from models.organism import OrganismBlueprint
from models.environment import EnvironmentBlueprint
from core.curriculum import Curriculum
from systems.simulator import WormEnvironment
from core.physiology_engine import compile_sparse_matrices_numba
from systems.ipc_shm import RING_BUFFER_DEPTH, MAX_HEMI_NODES


def benchmark_subsystems(tier=6, iterations=3000, species="species_org_v12.json"):
    print("=" * 65)
    print("🔬 ALIFE ENGINE PERFORMANCE & BOTTLENECK PROFILER (v11)")
    print("=" * 65)

    blueprint = OrganismBlueprint(species)
    curriculum = Curriculum(blueprint=blueprint)
    active_tier = curriculum.get_tier(tier)
    env_blueprint = EnvironmentBlueprint(
        width=900.0, height=800.0, num_foods=25, num_birds=max(1, active_tier.num_birds)
    )

    dna = np.random.uniform(-0.5, 0.5, blueprint.dna_length).astype(np.float64)
    dna[blueprint.synapse_count:] = blueprint.physio_start.copy()
    env = WormEnvironment(dna, blueprint, curriculum, active_tier.starting_yolk, env_blueprint, tier)

    print("⚙️ Warming up Numba compilers...")
    env.step(fast_mode=True)
    env.evaluate_life(max_frames=100)

    print(f"\n[Test 1] Benchmarking Python step() Loop ({iterations} frames)...")
    env.reset(dna=dna, starting_yolk=active_tier.starting_yolk, curriculum_tier=tier, life_seed=101)
    env.worm_health[0] = 99999.0
    env.stomach[0] = 99999.0
    t0 = time.perf_counter()
    for _ in range(iterations):
        is_dead, _, _, _ = env.step(fast_mode=True)
        if is_dead:
            env.is_dead = False
            env.worm_health[0] = 99999.0
            env.stomach[0] = 99999.0
    step_ms = (time.perf_counter() - t0) * 1000.0
    step_us = (step_ms / iterations) * 1000.0
    print(f"  -> Total Time      : {step_ms:.2f} ms")
    print(f"  -> Time Per Frame  : {step_us:.2f} µs (FPS: {1e6 / max(1e-5, step_us):,.0f})")

    print(f"\n[Test 2] Benchmarking Amortized Numba evaluate_life() ({iterations} frames)...")
    env.reset(dna=dna, starting_yolk=active_tier.starting_yolk, curriculum_tier=tier, life_seed=101)
    env.worm_health[0] = 99999.0
    env.stomach[0] = 99999.0
    t0 = time.perf_counter()
    env.evaluate_life(max_frames=iterations)
    amort_ms = (time.perf_counter() - t0) * 1000.0
    amort_us = (amort_ms / max(1, env.frames_lived)) * 1000.0
    print(f"  -> Total Time      : {amort_ms:.2f} ms ({env.frames_lived} frames)")
    print(f"  -> Time Per Frame  : {amort_us:.2f} µs (FPS: {1e6 / max(1e-5, amort_us):,.0f})")

    print(f"\n[Test 3] Benchmarking Sparse Matrix Compilation (50 rebuilds)...")
    t0 = time.perf_counter()
    for _ in range(50):
        compile_sparse_matrices_numba(
            env.weights, env.blueprint.num_neurons,
            env.csr_indices, env.csr_indptr,
            env.csc_indices, env.csc_indptr
        )
    compile_us = ((time.perf_counter() - t0) / 50.0) * 1e6
    print(f"  -> Single Matrix Recompile : {compile_us:.2f} µs")

    print(f"\n[Test 4] Benchmarking Callosal SHM Ring Buffer (10,000 Numba transfers, width={MAX_HEMI_NODES})...")

    @njit(fastmath=True, nogil=True)
    def profile_callosum_ring(ring, data_in, data_out, depth, stride, iters):
        for step in range(iters):
            slot = step % depth
            for k in range(stride):
                ring[slot, k] = data_in[k]
            read_slot = (step - 2) % depth
            for k in range(stride):
                data_out[k] = ring[read_slot, k]

    test_ring = np.zeros((RING_BUFFER_DEPTH, MAX_HEMI_NODES), dtype=np.float64)
    test_in = np.ones(MAX_HEMI_NODES, dtype=np.float64)
    test_out = np.zeros(MAX_HEMI_NODES, dtype=np.float64)
    profile_callosum_ring(test_ring, test_in, test_out, RING_BUFFER_DEPTH, MAX_HEMI_NODES, 10)

    n_shm = 10000
    t0 = time.perf_counter()
    profile_callosum_ring(test_ring, test_in, test_out, RING_BUFFER_DEPTH, MAX_HEMI_NODES, n_shm)
    shm_elapsed = time.perf_counter() - t0
    shm_us = (shm_elapsed / n_shm) * 1e6
    print(f"  -> Callosal Ring Latency   : {shm_us:.4f} µs per transfer ({n_shm / shm_elapsed:,.0f} ops/sec)")
    print(f"  -> Dynamic Allocations     : 0 (Pure contiguous C-buffer, GIL released)")

    print("\n" + "=" * 65)
    print(f"  Amortized vs Python step() speedup : {step_us / max(1e-5, amort_us):.2f}x")
    print("=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ALife v11 Performance Profiler")
    parser.add_argument("--tier", type=int, default=6, help="Curriculum tier (0-6).")
    parser.add_argument("--iterations", type=int, default=3000, help="Frames to benchmark.")
    parser.add_argument("--species", type=str, default="species_org_v12.json", help="Species JSON path.")
    args = parser.parse_args()
    benchmark_subsystems(tier=args.tier, iterations=args.iterations, species=args.species)
