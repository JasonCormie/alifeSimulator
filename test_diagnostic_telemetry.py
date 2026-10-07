# test_diagnostic_telemetry.py
"""
Diagnostic Telemetry, Tooling & Benchmarks Test Suite
Verifies:
1. Domain-specific E/I ratios & excitotoxicity warning detection.
2. Synaptic weight delta gradients (ΔW), exploding weights, and NaN/Inf detection.
3. Localized ATP depletion per node (Astrocyte Capitalism metabolic burn).
4. In-process sequential runner pipeline: step_visual(), step_cognitive(), step_motor(), step_sequential().
5. Three-panel anatomical display rendering execution in headless dummy video mode.
"""

import os
import sys
import numpy as np

# Ensure root directory is in sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from systems.telemetry import TelemetryLogger
from systems.simulator import WormEnvironment
from models.organism import OrganismBlueprint
from core.curriculum import Curriculum
from models.environment import EnvironmentBlueprint
from core.genetics import generate_dna
from systems.ipc_shm import OrganismSharedMemory, RING_BUFFER_DEPTH

def test_domain_ei_ratios_and_excitotoxicity():
    print("🔬 [Test 1] Testing Domain E/I Ratios & Excitotoxicity Alerting...")
    bp = OrganismBlueprint("species_org_v7_3.json")
    curriculum = Curriculum(blueprint=bp)
    env_bp = EnvironmentBlueprint(width=900.0, height=1000.0)
    dna = generate_dna(bp, curriculum, 0)
    env = WormEnvironment(dna=dna, blueprint=bp, curriculum=curriculum, env_blueprint=env_bp)
    
    logger = TelemetryLogger(csv_path="scratch_telemetry.csv")
    
    # 1. Baseline state
    env.activations[:] = 0.05
    env.calcium[:] = 0.1
    ei_ratios, max_calc = logger.compute_domain_ei_ratios(env, bp)
    assert len(ei_ratios) == bp.num_domains
    print(f"   Baseline max [Ca2+]: {max_calc:.4f}, Domains monitored: {len(ei_ratios)}")
    assert max_calc < 0.5, "Expected low baseline calcium"

    # 2. Induce high calcium in domain 0 (Visual)
    dom0_nodes = bp.astrocyte_domains[0] if bp.astrocyte_domains else [0, 1, 2]
    env.calcium[dom0_nodes] = 3.5  # Well above 2.0 excitotoxicity alert threshold
    ei_ratios, max_calc = logger.compute_domain_ei_ratios(env, bp)
    print(f"   Excitotoxic stimulus max [Ca2+]: {max_calc:.4f}")
    assert max_calc >= 3.5, "Expected calcium detection in domain 0"

    # Check alert trigger in log_diagnostic_frame
    res = logger.log_diagnostic_frame(env, bp, frame=10)
    assert res["excitotoxicity_alert"] is True, "Expected excitotoxicity alert on high calcium transient!"
    print("   ✅ Excitotoxicity alert triggered correctly on [Ca2+] > 2.0 transient.")

def test_weight_delta_gradients_and_corruption():
    print("🔬 [Test 2] Testing Weight Delta Gradients (ΔW) & NaN/Exploding Detection...")
    bp = OrganismBlueprint("species_org_v7_3.json")
    curriculum = Curriculum(blueprint=bp)
    env_bp = EnvironmentBlueprint(width=900.0, height=1000.0)
    dna = generate_dna(bp, curriculum, 0)
    env = WormEnvironment(dna=dna, blueprint=bp, curriculum=curriculum, env_blueprint=env_bp)
    logger = TelemetryLogger(csv_path="scratch_telemetry.csv")

    # 1. Initialize snapshot
    logger.weights_snapshot = np.copy(env.weights)

    # 2. Apply small plausible weight shift
    env.weights += 0.01
    grad_stats = logger.compute_weight_gradients(env.weights)
    print(f"   Small shift: Mean ΔW = {grad_stats['mean_delta']:.5f}, Max ΔW = {grad_stats['max_delta']:.5f}")
    assert abs(grad_stats["mean_delta"] - 0.01) < 1e-4
    assert grad_stats["exploding_weights"] is False
    assert grad_stats["nan_inf_found"] is False

    # 3. Inject exploding weight spike
    env.weights[42] += 0.85
    grad_stats = logger.compute_weight_gradients(env.weights)
    print(f"   Exploding spike: Max ΔW = {grad_stats['max_delta']:.5f}, Exploding Flag = {grad_stats['exploding_weights']}")
    assert grad_stats["exploding_weights"] is True, "Expected exploding weight flag on ΔW > 0.5"

    # 4. Inject NaN corruption
    env.weights[100] = np.nan
    grad_stats = logger.compute_weight_gradients(env.weights)
    print(f"   Corrupted NaN: Flag = {grad_stats['nan_inf_found']}")
    assert grad_stats["nan_inf_found"] is True, "Expected NaN/Inf detection flag on corrupted matrix"
    print("   ✅ Synaptic gradient monitoring & corruption detection validated.")

def test_localized_atp_burn_and_astrocyte_capitalism():
    print("🔬 [Test 3] Testing Localized ATP Depletion & Astrocyte Capitalism...")
    bp = OrganismBlueprint("species_org_v7_3.json")
    curriculum = Curriculum(blueprint=bp)
    env_bp = EnvironmentBlueprint(width=900.0, height=1000.0)
    dna = generate_dna(bp, curriculum, 0)
    env = WormEnvironment(dna=dna, blueprint=bp, curriculum=curriculum, env_blueprint=env_bp)
    logger = TelemetryLogger(csv_path="scratch_telemetry.csv")

    atp_stats = logger.compute_localized_atp_burn(env, bp)
    print(f"   Nodes Monitored : {atp_stats['total_nodes']}")
    print(f"   Total ATP Burn  : {atp_stats['total_atp_burn']:.4f}")
    print(f"   Mean ATP Burn   : {atp_stats['mean_atp_burn']:.6f}")
    print(f"   Max Node Burn   : {atp_stats['max_atp_burn']:.6f} at Node #{atp_stats['max_node_idx']}")

    assert atp_stats["total_nodes"] == bp.num_neurons
    assert atp_stats["total_atp_burn"] >= 0.0
    assert atp_stats["max_atp_burn"] >= 0.0
    print("   ✅ Localized node ATP depletion metric verified.")

def test_sequential_in_process_runner():
    print("🔬 [Test 4] Testing Sequential In-Process Runner Pipeline...")
    bp = OrganismBlueprint("species_org_v7_3.json")
    curriculum = Curriculum(blueprint=bp)
    env_bp = EnvironmentBlueprint(width=900.0, height=1000.0)
    dna = generate_dna(bp, curriculum, 0)
    env = WormEnvironment(dna=dna, blueprint=bp, curriculum=curriculum, env_blueprint=env_bp)

    # 1. Test step_visual()
    env.step_visual()
    print("   ✅ step_visual() executed successfully.")

    # 2. Test step_cognitive()
    env.step_cognitive()
    print("   ✅ step_cognitive() executed successfully.")

    # 3. Test step_motor()
    is_dead, reason, meal, bird = env.step_motor()
    print(f"   ✅ step_motor() executed successfully (Dead: {is_dead}, Reason: {reason}).")

    # 4. Test step_sequential()
    for _ in range(10):
        is_dead, reason, meal, bird = env.step_sequential(fast_mode=True)
    print(f"   ✅ step_sequential() completed 10 iterations sequentially in-process.")

def test_three_panel_display_rendering():
    print("🔬 [Test 5] Testing Three-Panel Anatomical Display Rendering...")
    import pygame
    from runners.headed import draw_three_panel_anatomical_display

    bp = OrganismBlueprint("species_org_v7_3.json")
    curriculum = Curriculum(blueprint=bp)
    env_bp = EnvironmentBlueprint(width=900.0, height=1000.0)
    dna = generate_dna(bp, curriculum, 0)
    env = WormEnvironment(dna=dna, blueprint=bp, curriculum=curriculum, env_blueprint=env_bp)

    pygame.init()
    dash_surface = pygame.Surface((int(env_bp.width), int(env_bp.height)))
    cpg_history = [0.0] * 60

    # 1. Render in-process mode
    draw_three_panel_anatomical_display(
        dash_surface, env=env, blueprint=bp,
        width=int(env_bp.width), height=int(env_bp.height),
        cpg_history=cpg_history
    )
    print("   ✅ In-process Three-Panel display rendered with 0 errors.")

    # 2. Render SHM mode with zero-copy buffer
    test_client_id = 9999
    shm_ctx = OrganismSharedMemory(client_id=test_client_id, create=True)
    try:
        shm_ctx.sensory_ring[0, 0] = 42.0     # tick
        shm_ctx.sensory_ring[0, 5] = 4500.0   # stomach
        shm_ctx.sensory_ring[0, 6] = 95.0     # health
        shm_ctx.axon_vis_ring[0, :32] = 0.8   # SAC ACh
        shm_ctx.axon_vis_ring[0, 32:64] = 0.4 # SAC GABA
        shm_ctx.axon_cog_ring[0, 0:3] = 1.0   # DG spikes (3 units)
        shm_ctx.egress_ring[0, 2] = 5         # 5 motors
        shm_ctx.egress_ring[0, 3] = 0.7       # Thrust L
        shm_ctx.egress_ring[0, 4] = 0.6       # Thrust R
        shm_ctx.egress_ring[0, 5] = 0.15      # Bite > 0.08

        draw_three_panel_anatomical_display(
            dash_surface, env=None, blueprint=bp,
            width=int(env_bp.width), height=int(env_bp.height),
            shm_ctx=shm_ctx, shm_slot=0,
            cpg_history=cpg_history
        )
        print("   ✅ Zero-copy SHM monitor Three-Panel display rendered with 0 errors.")
    finally:
        shm_ctx.close()
        shm_ctx.unlink()

    pygame.quit()

if __name__ == "__main__":
    print("=================================================================")
    print("🧪 RUNNING PHASE 4 DIAGNOSTIC TELEMETRY & RUNNER TEST SUITE")
    print("=================================================================")
    test_domain_ei_ratios_and_excitotoxicity()
    test_weight_delta_gradients_and_corruption()
    test_localized_atp_burn_and_astrocyte_capitalism()
    test_sequential_in_process_runner()
    test_three_panel_display_rendering()
    
    # Clean up scratch csv if created
    if os.path.exists("scratch_telemetry.csv"):
        os.remove("scratch_telemetry.csv")

    print("\n=================================================================")
    print("🏆 ALL PHASE 4 TELEMETRY & RUNNER TESTS PASSED PERFECTLY!")
    print("=================================================================")
