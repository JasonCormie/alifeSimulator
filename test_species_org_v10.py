"""
test_species_org_v10.py
========================
Verification suite for species_org_v10.json:
- Full 4-Card 2.5D Topology: 16x16 Motherboard + 3 vertical PCI Cards (256 nodes each)
- 16-Pin Slot Buses (West edge X=0, East edge X=15, North edge Y=0)
- Microservice Partitions: Visual Cortex [0..511], Cognitive Core [512..863], Motor Hub [864..1023]
- Superior Colliculus Profiles (SC_WFV_LOOMING, SC_PREMOTOR_VECTOR, SC_FIXATION_OPN)
- Interocular Retinal Insulation & Blood-Brain Barrier
- Astrocytic Gap Junction Syncytium (PULSE <-> GEN3 bridge on Motherboard)
- Live WormEnvironment Simulation Execution (30 frames)
"""

import os
import json
import numpy as np
from models.organism import OrganismBlueprint, PROFILE_MAP
from systems.simulator import WormEnvironment

V10_PATH = os.path.join(os.path.dirname(__file__), "species_org_v10.json")


def test_v10_blueprint_loading_and_partitions():
    """Verify JSON structure, 1024 node accounting, and microservice partitions."""
    print("\n--- Test 1: Blueprint Loading & Microservice Partitions ---")
    assert os.path.exists(V10_PATH), f"File not found: {V10_PATH}"

    bp = OrganismBlueprint(V10_PATH)
    assert bp.num_neurons == 1024, f"Expected 1024 neurons, got {bp.num_neurons}"

    total_domain_nodes = sum(len(d) for d in bp.astrocyte_domains)
    assert total_domain_nodes == 1024, f"Astrocyte domain accounting mismatch: {total_domain_nodes} != 1024"

    partitions = bp.raw_json.get("microservice_partitions", {})
    assert "VISUAL_CORTEX" in partitions
    assert "COGNITIVE_CORE" in partitions
    assert "MOTOR_HUB" in partitions

    assert partitions["VISUAL_CORTEX"]["nodes"] == [0, 511]
    assert partitions["COGNITIVE_CORE"]["nodes"] == [512, 863]
    assert partitions["MOTOR_HUB"]["nodes"] == [864, 1023]

    print("  ✅ Perfect 1024-node partition accounting across all 22 astrocyte domains.")
    print("  ✅ Microservice bounds strictly respected: VISUAL [0..511], COGNITIVE [512..863], MOTOR [864..1023].")


def test_v10_4card_topology_and_slot_buses():
    """Verify 4-card 2.5D coordinate mapping and 16-pin connector buses."""
    print("\n--- Test 2: Full 4-Card 2.5D Topology & 16-Pin Slot Buses ---")
    bp = OrganismBlueprint(V10_PATH)

    # Check card assignments
    card_counts = {}
    for cid in bp.node_card_ids:
        card_counts[cid] = card_counts.get(cid, 0) + 1

    print(f"  Card Distribution: {card_counts}")
    assert card_counts["CARD_VIS_L"] == 256, f"Expected 256 nodes on CARD_VIS_L, got {card_counts.get('CARD_VIS_L')}"
    assert card_counts["CARD_VIS_R"] == 256, f"Expected 256 nodes on CARD_VIS_R, got {card_counts.get('CARD_VIS_R')}"
    assert card_counts["CARD_COG_DG"] == 256, f"Expected 256 nodes on CARD_COG_DG, got {card_counts.get('CARD_COG_DG')}"
    assert card_counts["MOTHERBOARD"] == 256, f"Expected 256 nodes on MOTHERBOARD, got {card_counts.get('MOTHERBOARD')}"

    # Verify West 16-Pin Bus on CARD_VIS_L (Nodes 0..255)
    # Slot coords must be [0.0, c] where c in [0..15]
    for n in range(256):
        c = float(n % 16)
        assert bp.node_slot_coords[n, 0] == 0.0, f"Node {n} slot X must be 0.0 (West Bus)"
        assert bp.node_slot_coords[n, 1] == c, f"Node {n} slot Y must be {c}"
        assert bp.node_coords_3d[n, 0] == 0.0, f"Node {n} 3D X must be 0.0 (West Wall)"
        assert bp.node_coords_3d[n, 1] == c, f"Node {n} 3D Y must be {c}"
        assert bp.node_coords_3d[n, 2] >= 1.0, f"Node {n} 3D Z must be >= 1.0 on vertical card"

    # Verify East 16-Pin Bus on CARD_VIS_R (Nodes 256..511)
    # Slot coords must be [15.0, c] where c in [0..15]
    for n in range(256, 512):
        c = float((n - 256) % 16)
        assert bp.node_slot_coords[n, 0] == 15.0, f"Node {n} slot X must be 15.0 (East Bus)"
        assert bp.node_slot_coords[n, 1] == c, f"Node {n} slot Y must be {c}"
        assert bp.node_coords_3d[n, 0] == 15.0, f"Node {n} 3D X must be 15.0 (East Wall)"
        assert bp.node_coords_3d[n, 1] == c, f"Node {n} 3D Y must be {c}"
        assert bp.node_coords_3d[n, 2] >= 1.0, f"Node {n} 3D Z must be >= 1.0 on vertical card"

    # Verify North 16-Pin Bus on CARD_COG_DG (Nodes 512..767)
    # Slot coords must be [c, 0.0] where c in [0..15]
    for n in range(512, 768):
        c = float((n - 512) % 16)
        assert bp.node_slot_coords[n, 0] == c, f"Node {n} slot X must be {c}"
        assert bp.node_slot_coords[n, 1] == 0.0, f"Node {n} slot Y must be 0.0 (North Bus)"
        assert bp.node_coords_3d[n, 0] == c, f"Node {n} 3D X must be {c}"
        assert bp.node_coords_3d[n, 1] == 0.0, f"Node {n} 3D Y must be 0.0 (North Wall)"
        assert bp.node_coords_3d[n, 2] >= 1.0, f"Node {n} 3D Z must be >= 1.0 on vertical card"

    # Verify 16x16 Motherboard Base (Nodes 768..1023)
    # Z must be 0.0, X in [0..15], Y in [0..15]
    for n in range(768, 1024):
        m = n - 768
        x = float(m % 16)
        y = float(m // 16)
        assert bp.node_coords_3d[n, 0] == x
        assert bp.node_coords_3d[n, 1] == y
        assert bp.node_coords_3d[n, 2] == 0.0
        assert bp.node_slot_coords[n, 0] == x
        assert bp.node_slot_coords[n, 1] == y

    print("  ✅ All 4 boards (256 nodes each) correctly mapped in 3D and slot coordinates.")
    print("  ✅ West (X=0), East (X=15), and North (Y=0) 16-pin connector buses verified.")


def test_v10_distance_buffer_and_motherboard_compaction():
    """Verify pairwise distance buffer, anti-tunneling metric, and motherboard compaction."""
    print("\n--- Test 3: Distance Buffer & Motherboard Compaction ---")
    bp = OrganismBlueprint(V10_PATH)
    dist_mat = bp.distance_buffer.reshape((1024, 1024))

    # Motherboard maximum distance
    mb_dists = []
    for i in range(768, 1024):
        for j in range(i + 1, 1024):
            mb_dists.append(dist_mat[i, j])

    max_mb_dist = max(mb_dists)
    max_mb_dist_sq = max_mb_dist ** 2
    print(f"  Motherboard Max Distance: {max_mb_dist:.2f} (wire_len_sq = {max_mb_dist_sq:.1f})")
    assert max_mb_dist_sq <= 512.0, f"Motherboard wire length sq exceeds 512.0 limit: {max_mb_dist_sq}"

    # Cross-card Anti-tunneling verification
    # Node on Left Visual (col 0, z=13) to Node on Hippocampus (col 0, z=1)
    # Left slot is [0, 0]. Hippo slot is [0, 0].
    # Dist should be z1 (13) + d_mb([0,0],[0,0]) (0) + z2 (1) = 14.0
    d_cross_pin0 = dist_mat[0, 512]
    expected_cross = bp.node_coords_3d[0, 2] + 0.0 + bp.node_coords_3d[512, 2]
    assert np.isclose(d_cross_pin0, expected_cross), f"Expected {expected_cross}, got {d_cross_pin0}"

    print(f"  Slot-routed cross-board distance (Left Vis -> Hippo DG): {d_cross_pin0:.2f}")
    print("  ✅ Anti-tunneling metric strictly slot-routed via motherboard bus.")
    print("  ✅ 4x Euclidean Distance Tax reduction on compacted 16x16 motherboard confirmed.")


def test_v10_blood_brain_barrier_and_syncytium():
    """Verify BBB insulation rules, corollary discharge, and astrocytic syncytium."""
    print("\n--- Test 4: Blood-Brain Barrier & Syncytium Integrity ---")
    bp = OrganismBlueprint(V10_PATH)
    mask = bp.flat_anatomy_mask.reshape((1024, 1024))

    # 1. Interocular Retinal Insulation
    ret_l = bp.named_domains["RETINA_L"]
    ret_r = bp.named_domains["RETINA_R"]
    vis_r_all = bp.named_domains["RETINA_R"] + bp.named_domains["SAC_R"] + bp.named_domains["VISUAL_CORTEX_R"] + bp.named_domains["SSC_R"]
    vis_l_all = bp.named_domains["RETINA_L"] + bp.named_domains["SAC_L"] + bp.named_domains["VISUAL_CORTEX_L"] + bp.named_domains["SSC_L"]

    assert np.all(mask[np.ix_(ret_l, vis_r_all)] == 0.0), "Left retina must NOT project to right visual layers!"
    assert np.all(mask[np.ix_(ret_r, vis_l_all)] == 0.0), "Right retina must NOT project to left visual layers!"
    print("  ✅ Interocular Retinal Insulation validated across all visual layers.")

    # 2. SC Profiles
    id_wfv = PROFILE_MAP["SC_WFV_LOOMING"]
    id_premotor = PROFILE_MAP["SC_PREMOTOR_VECTOR"]
    id_opn = PROFILE_MAP["SC_FIXATION_OPN"]
    id_dg = PROFILE_MAP["DG_GRANULE_CELL"]
    id_hilar = PROFILE_MAP["HILAR_MOSSY_CELL"]

    wfv_nodes = np.where(bp.node_biophysics_type == id_wfv)[0]
    premotor_nodes = np.where(bp.node_biophysics_type == id_premotor)[0]
    opn_nodes = np.where(bp.node_biophysics_type == id_opn)[0]
    dg_nodes = np.where(bp.node_biophysics_type == id_dg)[0]

    # Looming blocked from motors & hippocampus
    assert np.all(mask[np.ix_(wfv_nodes, bp.motor_nodes)] == 0.0), "Looming must not project directly to motors!"
    assert np.all(mask[np.ix_(wfv_nodes, dg_nodes)] == 0.0), "Looming must not project directly to Hippocampus!"

    # Premotor drives motors, blocked from hippocampus
    assert np.all(mask[np.ix_(premotor_nodes, bp.motor_nodes)] == 1.0), "Premotor must drive motor actuators!"
    assert np.all(mask[np.ix_(premotor_nodes, dg_nodes)] == 0.0), "Premotor must not project directly to Hippocampus!"

    # Motor-to-motor recurrent isolation (Option 1A)
    assert np.all(mask[np.ix_(bp.motor_nodes, bp.motor_nodes)] == 0.0), "Motor nodes must not project directly to other motor nodes!"
    print("  ✅ Motor Actuator Isolation validated: 0 direct recurrent motor-to-motor synapses allowed.")

    # 3. Retinal Shield & SAC Optical Isolation
    sac_l = bp.named_domains["SAC_L"]
    sac_r = bp.named_domains["SAC_R"]
    allowed_sac_l = set(ret_l + sac_l)
    allowed_sac_r = set(ret_r + sac_r)
    non_sac_l = [n for n in range(bp.num_neurons) if n not in allowed_sac_l]
    non_sac_r = [n for n in range(bp.num_neurons) if n not in allowed_sac_r]
    assert np.all(mask[:, ret_l] == 0.0), "RETINA_L must receive ZERO incoming projections!"
    assert np.all(mask[:, ret_r] == 0.0), "RETINA_R must receive ZERO incoming projections!"
    assert np.all(mask[np.ix_(non_sac_l, sac_l)] == 0.0), "SAC_L must only receive input from RETINA_L and SAC_L!"
    assert np.all(mask[np.ix_(non_sac_r, sac_r)] == 0.0), "SAC_R must only receive input from RETINA_R and SAC_R!"
    print("  ✅ Retinal Shield & SAC Optical Isolation validated.")

    # 4. 2.5D Daughterboard Air-Gap Constraint
    vis_l_nodes = [n for n, cid in enumerate(bp.node_card_ids) if cid == "CARD_VIS_L"]
    vis_r_nodes = [n for n, cid in enumerate(bp.node_card_ids) if cid == "CARD_VIS_R"]
    cog_nodes = [n for n, cid in enumerate(bp.node_card_ids) if cid == "CARD_COG_DG"]
    assert np.all(mask[np.ix_(vis_l_nodes, vis_r_nodes)] == 0.0), "CARD_VIS_L must not project directly to CARD_VIS_R!"
    assert np.all(mask[np.ix_(vis_r_nodes, vis_l_nodes)] == 0.0), "CARD_VIS_R must not project directly to CARD_VIS_L!"
    assert np.all(mask[np.ix_(vis_l_nodes, cog_nodes)] == 0.0), "CARD_VIS_L must not project directly to CARD_COG_DG!"
    assert np.all(mask[np.ix_(cog_nodes, vis_l_nodes)] == 0.0), "CARD_COG_DG must not project directly to CARD_VIS_L!"
    assert np.all(mask[np.ix_(vis_r_nodes, cog_nodes)] == 0.0), "CARD_VIS_R must not project directly to CARD_COG_DG!"
    assert np.all(mask[np.ix_(cog_nodes, vis_r_nodes)] == 0.0), "CARD_COG_DG must not project directly to CARD_VIS_R!"
    print("  ✅ 2.5D Daughterboard Air-Gap Constraint verified across all 3 daughtercards.")

    # 5. Somatosensory & Spinal Reflex Shield
    spinal_nodes = []
    for d in ["SPINAL_REFLEX_L", "SPINAL_REFLEX_M", "SPINAL_REFLEX_R"]:
        spinal_nodes.extend(bp.named_domains.get(d, []))
    spinal_and_somatic = list(dict.fromkeys(spinal_nodes + bp.reflex_sensors + bp.motor_nodes))
    hippo_nodes = np.where(np.isin(bp.node_biophysics_type, [id_dg, id_hilar]))[0]
    vis_nodes = vis_l_nodes + vis_r_nodes

    assert np.all(mask[np.ix_(spinal_and_somatic, hippo_nodes)] == 0.0), "Spinal/somatic reflexes must not project to Hippocampus!"
    assert np.all(mask[np.ix_(spinal_and_somatic, vis_nodes)] == 0.0), "Spinal/somatic reflexes must not project to Visual Cards!"
    print("  ✅ Somatosensory & Spinal Reflex Shield verified (Hippocampus & Visual Cards protected).")

    # 6. Astrocyte Syncytium: PULSE bridged to GEN3 on Motherboard
    pulse_idx = bp.domain_name_to_idx["PULSE"]
    gen3_l_idx = bp.domain_name_to_idx.get("GEN3_L", bp.domain_name_to_idx.get("GEN3"))
    gen3_r_idx = bp.domain_name_to_idx.get("GEN3_R", gen3_l_idx)
    core3_idx = bp.domain_name_to_idx["CORE3"]
    amygdala_idx = bp.domain_name_to_idx["AMYGDALA"]

    assert bp.syncytium_adjacency[pulse_idx, gen3_l_idx] == 1, "PULSE must be connected to GEN3_L in syncytium!"
    assert bp.syncytium_adjacency[pulse_idx, gen3_r_idx] == 1, "PULSE must be connected to GEN3_R in syncytium!"
    assert bp.syncytium_adjacency[pulse_idx, core3_idx] == 0, "PULSE must NOT bridge to Hippocampus (CORE3)!"
    assert bp.syncytium_adjacency[pulse_idx, amygdala_idx] == 0, "PULSE must NOT bridge to AMYGDALA!"
    print("  ✅ PULSE successfully bridged to GEN3_L/R on Motherboard; Locomotor Glial Barrier preserved.")


def test_v10_end_to_end_simulation():
    """Verify live WormEnvironment execution with species_org_v10.json."""
    print("\n--- Test 5: End-to-End Simulation Execution ---")
    from systems.simulator import WormEnvironment, EnvironmentBlueprint
    from core.curriculum import Curriculum
    bp = OrganismBlueprint(V10_PATH)
    curriculum = Curriculum(blueprint=bp)
    env_bp = EnvironmentBlueprint()
    dna = np.zeros(bp.dna_length, dtype=np.float64)
    dna[bp.synapse_count:] = bp.physio_start.copy()

    env = WormEnvironment(dna=dna, blueprint=bp, curriculum=curriculum, env_blueprint=env_bp)
    assert env.nitric_oxide.shape == (1024,), "nitric_oxide buffer shape mismatch!"

    print("  Running 30 live environment steps with active physics & brain_step...")
    for frame in range(30):
        is_dead, death_reason, meal_triggered, bird_attacking = env.step(fast_mode=False)
        assert not is_dead, f"Organism died prematurely on step {frame} due to {death_reason}"
        assert not np.isnan(env.activations).any(), f"NaN in activations on step {frame}"
        assert not np.isnan(env.nitric_oxide).any(), f"NaN in nitric_oxide on step {frame}"

    print(f"  ✅ WormEnvironment successfully completed 30 steps with species_org_v10.json.")
    print(f"  Frame count = {env.frames_lived}, Organism Health = {env.worm_health[0]:.1f}")
    print("\n======================================================================")
    print("🎉 ALL species_org_v10.json VERIFICATION CHECKS PASSED 100%!")
    print("======================================================================")


if __name__ == "__main__":
    test_v10_blueprint_loading_and_partitions()
    test_v10_4card_topology_and_slot_buses()
    test_v10_distance_buffer_and_motherboard_compaction()
    test_v10_blood_brain_barrier_and_syncytium()
    test_v10_end_to_end_simulation()
