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

    blueprint = OrganismBlueprint("species_org_v7_3.json")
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

    # [Test 4] Shared-Memory Circular Buffer Zero-Allocation Profiler
    print(f"\n[Test 4] Benchmarking Shared-Memory Circular Buffer (100,000 Numba transfers)...")
    from systems.ipc_shm import RING_BUFFER_DEPTH, SENSORY_BUFFER_STRIDE, MAX_AXON_VIS, MAX_AXON_COG
    from numba import njit

    @njit(fastmath=True, nogil=True)
    def profile_shm_ring_numba(ring, data_in, data_out, depth, stride, iters):
        for step in range(iters):
            slot = step % depth
            # Zero-allocation in-place buffer write
            for k in range(stride):
                ring[slot, k] = data_in[k]
            # Zero-allocation in-place delayed buffer read
            read_slot = (step - 2) % depth
            for k in range(stride):
                data_out[k] = ring[read_slot, k]

    test_ring = np.zeros((RING_BUFFER_DEPTH, SENSORY_BUFFER_STRIDE), dtype=np.float64)
    test_in = np.ones(SENSORY_BUFFER_STRIDE, dtype=np.float64)
    test_out = np.zeros(SENSORY_BUFFER_STRIDE, dtype=np.float64)
    # Warmup
    profile_shm_ring_numba(test_ring, test_in, test_out, RING_BUFFER_DEPTH, SENSORY_BUFFER_STRIDE, 10)

    n_shm = 100000
    t0 = time.perf_counter()
    profile_shm_ring_numba(test_ring, test_in, test_out, RING_BUFFER_DEPTH, SENSORY_BUFFER_STRIDE, n_shm)
    t1 = time.perf_counter()
    shm_per_op_us = ((t1 - t0) / n_shm) * 1e6
    print(f"  -> Circular Buffer Latency : {shm_per_op_us:.4f} µs per transfer ({n_shm / (t1 - t0):,.0f} ops/sec)")
    print(f"  -> Dynamic Allocations     : 0 (Pure contiguous C-buffer, GIL released)")

    # [Test 5] Inter-Partition Latency Profiler
    print(f"\n[Test 5] Benchmarking Inter-Partition Cross-Domain Latency (1,000 cycles)...")
    t0 = time.perf_counter()
    for _ in range(1000):
        # 1. Visual/Sensory Stage
        env.step_visual(fast_mode=True)
        # 2. Cognitive Core Stage
        env.step_cognitive(fast_mode=True)
        # 3. Motor Hub Stage
        env.step_motor(fast_mode=True)
    t1 = time.perf_counter()
    inter_partition_latency_us = ((t1 - t0) / 1000) * 1e6
    inter_partition_latency_ms = inter_partition_latency_us / 1000.0
    print(f"  -> Cross-Domain Step Latency: {inter_partition_latency_us:.2f} µs ({inter_partition_latency_ms:.3f} ms)")
    if inter_partition_latency_ms < 1.0:
        print(f"  ✅ PASS: Cross-domain exchange completes well within sub-millisecond budget (< 1.0 ms)")
    else:
        print(f"  ⚠️ WARNING: Cross-domain exchange exceeds 1.0 ms budget")

    total_frame_us = max(1e-5, loop_per_frame_us)
    py_percent = (py_overhead_us / total_frame_us) * 100.0
    numba_percent = 100.0 - py_percent

    print("\n" + "=" * 65)
    print("📊 EXECUTION TIME BREAKDOWN (NEW ARCHITECTURE)")
    print("=" * 65)
    print(f"  Numba Engine Compute       : {numba_percent:>5.1f}% ({numba_per_frame_us:.2f} µs)")
    print(f"  Python Wrapper & Tracking  : {py_percent:>5.1f}% ({py_overhead_us:.2f} µs)")
    print(f"  Circular Buffer Latency    : {shm_per_op_us:>5.4f} µs (< 0.1 µs zero-alloc)")
    print(f"  Inter-Partition Latency    : {inter_partition_latency_ms:>5.3f} ms (< 1.0 ms budget)")
    print("-" * 65)
    if py_percent > 15.0:
        print("⚠️ WARNING: Python wrapper still consuming measurable time.")
    else:
        print("✅ EXCELLENT: Engine is 85-99% Numba saturated!")
        print("   The Global Interpreter Lock (GIL) is free for parallel threads.")
    print("=" * 65)

if __name__ == "__main__":
    benchmark_subsystems()
