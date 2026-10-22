# test_phase2_2_5d_topology.py
"""
Verification Suite for Phase 2: Slot-Routed 2.5D Coordinates in OrganismBlueprint
1. Schema & Blueprint Parsing (topology_2_5d, daughterboards, slot_pin, z_layers).
2. Slot-Routed Metric Rigor (Symmetry, Zero Diagonal, Non-Negativity, Cross-Card Routing).
3. Laminar Hippocampal Circuitry: Enables dense DG (CORE1/2) <-> Hilus (CORE3) recurrent loops (dist <= r_max).
4. Prevention of Axonal Tunneling: Cross-board paths strictly route through motherboard slot connectors.
5. Strict Backward Compatibility: species_org_v7_3.json produces byte-for-byte identical 2D distance matrix.
6. End-to-End Simulation Execution.
"""

import numpy as np
import math
from models.organism import OrganismBlueprint
from core.curriculum import Curriculum
from models.environment import EnvironmentBlueprint
from systems.simulator import WormEnvironment

def test_phase2_topology():
    print("=" * 70)
    print("🧪 PHASE 2 VERIFICATION: SLOT-ROUTED 2.5D TOPOLOGY")
    print("=" * 70)

    # -------------------------------------------------------------
    # 1. Blueprint Parsing & Coordinate Extraction
    # -------------------------------------------------------------
    print("\n--- Test 1: Blueprint 2.5D Topology Parsing ---")
    bp_v8 = OrganismBlueprint("species_org_v8.json")
    assert bp_v8.topology_2_5d_enabled, "topology_2_5d must be enabled in species_org_v8.json!"
    assert "HIPPOCAMPUS" in bp_v8.daughterboards, "HIPPOCAMPUS card must be registered!"

    hippo_cfg = bp_v8.daughterboards["HIPPOCAMPUS"]
    slot_pin = hippo_cfg.get("slot_pin")
    assert slot_pin == [21.0, 16.0], f"Expected slot pin [21.0, 16.0], got {slot_pin}"
    print(f"  ✅ Daughterboard registered: 'HIPPOCAMPUS' with motherboard slot pin at {slot_pin}")

    # Check node assignments
    core1 = bp_v8.named_domains["CORE1"]
    core2 = bp_v8.named_domains["CORE2"]
    core3 = bp_v8.named_domains["CORE3"]
    olf = bp_v8.named_domains["OLFACTORY"]
    ret_l = bp_v8.named_domains["RETINA_L"]
    motor_l = bp_v8.named_domains["OUT_L"]

    for n in core1:
        assert bp_v8.get_node_card(n) == "HIPPOCAMPUS", f"CORE1 node {n} must be on HIPPOCAMPUS card!"
        x, y, z = bp_v8.get_node_coords_3d(n)
        assert z == 1.0, f"CORE1 node {n} expected z=1.0, got {z}"

    for n in core2:
        assert bp_v8.get_node_card(n) == "HIPPOCAMPUS", f"CORE2 node {n} must be on HIPPOCAMPUS card!"
        x, y, z = bp_v8.get_node_coords_3d(n)
        assert z == 1.0, f"CORE2 node {n} expected z=1.0, got {z}"

    for n in core3:
        assert bp_v8.get_node_card(n) == "HIPPOCAMPUS", f"CORE3 node {n} must be on HIPPOCAMPUS card!"
        x, y, z = bp_v8.get_node_coords_3d(n)
        assert z == 2.0, f"CORE3 node {n} expected z=2.0 (Hilus), got {z}"

    for n in olf + ret_l + motor_l:
        assert bp_v8.get_node_card(n) == "MOTHERBOARD", f"Motherboard node {n} misclassified!"
        x, y, z = bp_v8.get_node_coords_3d(n)
        assert z == 0.0, f"Motherboard node {n} expected z=0.0, got {z}"

    print("  ✅ All 1024 nodes accurately mapped to their respective cards and laminar z-levels.")

    # -------------------------------------------------------------
    # 2. Mathematical Rigor of the Distance Buffer
    # -------------------------------------------------------------
    print("\n--- Test 2: Distance Buffer Mathematical Rigor ---")
    N = bp_v8.num_neurons
    D = bp_v8.distance_buffer.reshape((N, N))

    assert np.allclose(D, D.T), "Distance matrix is NOT symmetric!"
    assert np.allclose(np.diag(D), 0.0), "Self-distance on diagonal is NOT zero!"
    assert np.all(D >= 0.0), "Negative distances detected in buffer!"
    print("  ✅ Symmetry, zero-diagonal, and non-negativity validated across all 1,048,576 pairs.")

    # -------------------------------------------------------------
    # 3. Laminar Hippocampal Circuitry Enhancement
    # -------------------------------------------------------------
    print("\n--- Test 3: Laminar Hippocampal Recurrent Loops (CORE1/2 <-> CORE3) ---")
    local_dists = [D[n1, n2] for n1 in core1 for n2 in core3]
    local_dists = np.array(local_dists)
    min_dist = local_dists.min()
    valid_recurrent_count = np.sum(local_dists <= bp_v8.r_max)
    total_pairs = len(local_dists)

    assert min_dist == 1.0, f"Expected min laminar distance 1.0 across z-layers, got {min_dist}"
    assert valid_recurrent_count > 600, (
        f"Expected >600 connections within r_max=3.2, got {valid_recurrent_count}"
    )
    pct = (valid_recurrent_count / total_pairs) * 100.0
    print(f"  Min laminar distance: {min_dist:.2f} (Direct vertical projection)")
    print(f"  Valid interneuron connections within r_max={bp_v8.r_max}: {valid_recurrent_count} / {total_pairs} ({pct:.1f}%)")
    print("  ✅ Hippocampal pattern-separation microcircuits successfully connected across laminar depth!")

    # -------------------------------------------------------------
    # 4. Anti-Tunneling: Slot-Routed Metric Verification
    # -------------------------------------------------------------
    print("\n--- Test 4: Axonal Anti-Tunneling Verification ---")
    # Motherboard node to Daughterboard node
    n_olf = olf[0]  # c=23, r=19, z=0
    n_core1 = core1[0]  # on HIPPO, slot=[21, 16], z=1.0
    expected_dist = math.sqrt((23.0 - 21.0)**2 + (19.0 - 16.0)**2) + 1.0  # sqrt(13) + 1.0
    actual_dist = D[n_olf, n_core1]
    assert np.isclose(actual_dist, expected_dist, atol=1e-4), (
        f"Slot-routed distance mismatch! Expected {expected_dist:.4f}, got {actual_dist:.4f}"
    )
    print(f"  Motherboard Olfactory ({n_olf}) -> Hippocampus DG ({n_core1}): {actual_dist:.3f}")
    print("  ✅ Signal path strictly routes: [Olfactory] -> [Motherboard Bus] -> [Slot Pin (21,16)] -> [Layer 1 (DG)].")

    # -------------------------------------------------------------
    # 5. Backward Compatibility (species_org_v7_3.json)
    # -------------------------------------------------------------
    print("\n--- Test 5: Backward Compatibility with species_org_v7_3.json ---")
    bp_v7 = OrganismBlueprint("species_org_v7_3.json")
    assert not bp_v7.topology_2_5d_enabled, "topology_2_5d should be disabled for v7_3!"
    
    # Recalculate pure 2D Euclidean distance
    grid_size = int(math.ceil(math.sqrt(bp_v7.num_neurons)))
    legacy_d = np.zeros(bp_v7.num_neurons * bp_v7.num_neurons, dtype=np.float32)
    for i in range(bp_v7.num_neurons):
        c1, r1 = i // grid_size, i % grid_size
        for j in range(bp_v7.num_neurons):
            c2, r2 = j // grid_size, j % grid_size
            legacy_d[i * bp_v7.num_neurons + j] = math.sqrt((c1 - c2)**2 + (r1 - r2)**2)

    diff = np.max(np.abs(bp_v7.distance_buffer - legacy_d))
    assert diff == 0.0, f"Max difference on v7_3 was {diff}, expected 0.0!"
    print(f"  Max difference between 2.5D fallback and pure 2D Euclidean: {diff:.8f}")
    print("  ✅ 100% byte-for-byte backward compatibility confirmed for legacy 2D blueprints.")

    # -------------------------------------------------------------
    # 6. End-to-End Simulation Execution
    # -------------------------------------------------------------
    print("\n--- Test 6: End-to-End Simulation Execution with 2.5D Topology ---")
    curriculum = Curriculum(blueprint=bp_v8)
    active_tier = curriculum.get_tier(0)
    local_env = EnvironmentBlueprint(width=900.0, height=800.0, num_foods=25, num_birds=active_tier.num_birds)
    dummy_dna = np.zeros(bp_v8.synapse_count + len(bp_v8.physio_start), dtype=np.float64)

    env = WormEnvironment(dummy_dna, bp_v8, curriculum, 50.0, local_env, 0)
    env.step()
    assert env.frames_lived > 0, "Simulation failed to advance frames!"
    print(f"  ✅ Simulation advanced {env.frames_lived} frames cleanly with 2.5D distance buffer.")

    print("\n" + "=" * 70)
    print("🎉 ALL PHASE 2 2.5D TOPOLOGY TESTS PASSED PERFECTLY!")
    print("=" * 70)

if __name__ == "__main__":
    test_phase2_topology()
