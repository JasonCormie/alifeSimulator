# test_phase1_v8_verification.py
"""
Phase 1 Foundation Verification Suite for species_org_v8.json:
1. Complete Node Accounting & Microservice Partition Hygiene (1024 neurons, 20 domains).
2. Reflex Sensors & Actuators (all 6 sensors including TOUCH_R, 5 actuators).
3. Fear Gating Disentanglement: AMYGDALA protected from ambient GABA.
4. Astrocyte Syncytium Locomotor Barrier: PULSE bridged to MOTOR_HUB (GEN3).
5. Dynamic Threat Physiological Simulation: ambient GABA elevated only in cognitive core.
6. End-to-end WormEnvironment Lifecycle Execution.
"""

import numpy as np
import math
from models.organism import OrganismBlueprint
from core.curriculum import Curriculum
from core.physiology_engine import brain_step
from models.environment import EnvironmentBlueprint
from systems.simulator import WormEnvironment

def test_phase1_v8():
    print("=" * 70)
    print("🧪 PHASE 1 FOUNDATION VERIFICATION: species_org_v8.json")
    print("=" * 70)

    bp = OrganismBlueprint("species_org_v8.json")

    # -------------------------------------------------------------
    # 1. Blueprint Structure & Partitions
    # -------------------------------------------------------------
    print("\n--- Test 1: Node Accounting & Microservice Partitions ---")
    assert bp.num_neurons == 1024, f"Expected 1024 neurons, got {bp.num_neurons}"
    assert bp.num_domains == 20, f"Expected 20 active domains, got {bp.num_domains}"

    all_nodes = []
    for d, nodes in enumerate(bp.astrocyte_domains):
        all_nodes.extend(nodes)
    assert len(all_nodes) == 1024, f"Expected 1024 domain nodes, got {len(all_nodes)}"
    assert len(set(all_nodes)) == 1024, f"Domain node overlap detected! Unique = {len(set(all_nodes))}"
    print(f"  ✅ Perfect 1024-node partition accounting across all 20 astrocyte domains.")

    partitions = bp.raw_json.get("microservice_partitions", {})
    for d_name, nodes in bp.named_domains.items():
        min_n, max_n = min(nodes), max(nodes)
        matched = False
        for p_name, p_info in partitions.items():
            p_min, p_max = p_info["nodes"]
            if p_min <= min_n and max_n <= p_max:
                matched = True
                break
        assert matched, f"Domain {d_name} crosses microservice partition boundaries ({min_n}..{max_n})!"
    print("  ✅ All 20 domains strictly respect microservice partition bounds (VISUAL, COGNITIVE, MOTOR).")

    # -------------------------------------------------------------
    # 2. Reflex Sensors & Actuators
    # -------------------------------------------------------------
    print("\n--- Test 2: Reflex Sensors & Motor Actuators ---")
    expected_reflex = {"TOUCH_L", "TOUCH_M_L", "TOUCH_M_R", "TOUCH_R", "PAIN_L", "PAIN_R"}
    anatomy_sensory = bp.raw_json.get("anatomy", {}).get("sensory", {})
    actual_reflex_names = {k for k, v in anatomy_sensory.items() if v in bp.reflex_sensors}
    assert actual_reflex_names == expected_reflex, (
        f"Missing reflex sensors! Expected {expected_reflex}, got {actual_reflex_names}"
    )
    assert bp.idx_touch_r in bp.reflex_sensors, "TOUCH_R must be present in reflex_sensors!"
    print(f"  ✅ All 6 reflex sensors registered in spinal reflex bypass: {sorted(list(actual_reflex_names))}")

    assert len(bp.motor_nodes) == 5, f"Expected 5 actuators, got {len(bp.motor_nodes)}"
    assert bp.bite_motor_idx == 2, f"Expected bite motor index 2, got {bp.bite_motor_idx}"
    print(f"  ✅ Actuators configured: Left={list(bp.motor_l)}, Right={list(bp.motor_r)}, Bite={bp.bite_motor_idx}")

    # -------------------------------------------------------------
    # 3. Fear Gating: Amygdala Protection
    # -------------------------------------------------------------
    print("\n--- Test 3: Fear Gating Mask & Amygdala Protection ---")
    amygdala_idx = bp.domain_name_to_idx["AMYGDALA"]
    assert not bp.fear_domains_mask[amygdala_idx], "AMYGDALA domain must NOT be in fear_domains_mask!"
    
    # Sensory & Retinal Protection
    for s_name in ["OLFACTORY", "THERMAL", "RETINA_L", "RETINA_R", "VISUAL_CORTEX_L", "VISUAL_CORTEX_R"]:
        idx = bp.domain_name_to_idx[s_name]
        assert not bp.fear_domains_mask[idx], f"{s_name} must NOT be in fear_domains_mask!"

    # Motor Hub Protection
    for m_name in ["OUT_L", "OUT_M", "OUT_R", "SPINAL_REFLEX", "PULSE", "GEN3", "SOMA1"]:
        idx = bp.domain_name_to_idx[m_name]
        assert not bp.fear_domains_mask[idx], f"{m_name} must NOT be in fear_domains_mask!"

    # Cognitive Interneurons MUST be suppressed
    for c_name in ["INTERO", "GEN1", "CORE1", "GEN2", "CORE2", "CORE3"]:
        idx = bp.domain_name_to_idx[c_name]
        assert bp.fear_domains_mask[idx], f"{c_name} must be in fear_domains_mask!"

    fear_domains = [bp.domain_labels[d] for d, val in enumerate(bp.fear_domains_mask) if val]
    print(f"  ✅ Active fear GABA domains: {fear_domains}")
    print("  ✅ AMYGDALA, Retinal, Sensory, and Motor domains are strictly protected from fear GABA.")

    # -------------------------------------------------------------
    # 4. Astrocyte Syncytium: PULSE Bridge to MOTOR_HUB
    # -------------------------------------------------------------
    print("\n--- Test 4: Syncytium Locomotor Barrier & PULSE Bridge ---")
    pulse_idx = bp.domain_name_to_idx["PULSE"]
    gen3_idx = bp.domain_name_to_idx["GEN3"]
    assert bp.syncytium_adjacency[pulse_idx, gen3_idx] == 1, (
        "PULSE must be connected to GEN3 in syncytium_adjacency!"
    )

    # PULSE must NOT bridge to non-motor domains (e.g. CORE3 or AMYGDALA)
    core3_idx = bp.domain_name_to_idx["CORE3"]
    assert bp.syncytium_adjacency[pulse_idx, core3_idx] == 0, "PULSE must NOT bridge to CORE3!"
    assert bp.syncytium_adjacency[pulse_idx, amygdala_idx] == 0, "PULSE must NOT bridge to AMYGDALA!"
    print("  ✅ PULSE successfully bridged to MOTOR_HUB (GEN3) via astrocytic gap junctions.")
    print("  ✅ Locomotor Glial Barrier preserves complete isolation from Cognitive/Hippocampal core.")

    # -------------------------------------------------------------
    # 5. Physiological Simulation: Amygdala Fear GABA Pulse
    # -------------------------------------------------------------
    print("\n--- Test 5: Physiological Simulation (Acute Threat Response) ---")
    num_neurons = bp.num_neurons
    num_domains = bp.num_domains

    activations = np.zeros(num_neurons, dtype=np.float64)
    weights = np.zeros(num_neurons * num_neurons, dtype=np.float64)
    inputs = np.zeros(num_neurons, dtype=np.float64)
    neuron_health = np.ones(num_neurons, dtype=np.float64)
    calcium = np.zeros(num_neurons, dtype=np.float64)
    vesicles = np.full(num_neurons, bp.max_vesicle_pool, dtype=np.float64)
    traces = np.zeros(num_neurons, dtype=np.float64)
    node_traces = np.zeros(num_neurons, dtype=np.float64)
    astrocyte_gaba = np.full(num_domains, bp.max_astrocyte_gaba, dtype=np.float64)
    ambient_gaba = np.zeros(num_domains, dtype=np.float64)
    dopamine = np.zeros(num_domains, dtype=np.float64)
    serotonin = np.zeros(num_domains, dtype=np.float64)
    norepinephrine = np.full(num_domains, 0.5, dtype=np.float64)
    acetylcholine = np.full(num_domains, 0.5, dtype=np.float64)
    melatonin = np.zeros(1, dtype=np.float64)
    stomach = np.array([5000.0], dtype=np.float64)
    max_stomach = bp.max_stomach
    allowed_node_mask = np.ones(num_neurons, dtype=np.bool_)
    resurrected_nodes = np.zeros(num_neurons, dtype=np.bool_)
    resurrected_domains = np.zeros(num_domains, dtype=np.int32)
    coma_counter = np.zeros(1, dtype=np.int32)
    refractory_timers = np.zeros(num_neurons, dtype=np.float64)
    node_to_domain = np.zeros(num_neurons, dtype=np.int32)
    for d, d_nodes in enumerate(bp.astrocyte_domains):
        for n in d_nodes:
            if n < num_neurons:
                node_to_domain[n] = d
    signals = np.zeros(num_neurons, dtype=np.float64)
    adenosine_pool = np.zeros(num_domains, dtype=np.float64)
    metabolic_waste = np.zeros(num_neurons, dtype=np.float64)
    neuron_fatigue = np.zeros(num_neurons, dtype=np.float64)
    synaptic_tags = np.zeros(num_neurons * num_neurons, dtype=np.float64)
    csr_indices = np.zeros(1, dtype=np.int32)
    csr_indptr = np.zeros(num_neurons + 1, dtype=np.int32)
    csc_indices = np.zeros(1, dtype=np.int32)
    csc_indptr = np.zeros(num_neurons + 1, dtype=np.int32)
    vesicular_zinc = np.ones(num_neurons, dtype=np.float64)
    sac_ach = np.zeros(num_neurons, dtype=np.float64)
    sac_gaba = np.zeros(num_neurons, dtype=np.float64)
    neurogenesis_events = np.zeros(1, dtype=np.int64)
    physio_dna = np.full(30, 0.5, dtype=np.float64)
    physio_dna[10] = 0.40 # p_act_thresh
    physio_dna[16] = 0.50 # fear_threshold
    physio_dna[17] = 0.30 # hunger_veto_strength
    physio_dna[18] = 150.0
    physio_dna[19] = 150.0
    vlpo_state = np.zeros(1, dtype=np.int32)
    circadian_phase = np.zeros(1, dtype=np.float64)
    flat_tier_mask = np.ones(num_neurons * num_neurons, dtype=np.float64)

    # Inject acute threat into CeA
    inputs[bp.idx_amygdala_cea] = 1.0

    _ = brain_step(
        False, 200,
        activations, weights, inputs, neuron_health,
        calcium, vesicles, traces, node_traces,
        astrocyte_gaba, ambient_gaba, dopamine, serotonin, norepinephrine, acetylcholine, melatonin,
        stomach, max_stomach,
        allowed_node_mask, resurrected_nodes, resurrected_domains, coma_counter,
        refractory_timers, node_to_domain,
        signals, bp.node_signs,
        adenosine_pool, metabolic_waste,
        neuron_fatigue, synaptic_tags,
        csr_indices, csr_indptr, csc_indices, csc_indptr,
        bp.neuron_type, bp.distance_buffer, bp.r_max,
        bp.node_biophysics_type,
        vesicular_zinc, sac_ach, sac_gaba,
        neurogenesis_events,
        num_neurons, bp.max_astrocyte_gaba, bp.gaba_recovery_rate,
        bp.gaba_atp_tax, bp.calcium_spike, bp.calcium_decay,
        bp.vesicle_depletion_rate, bp.vesicle_recovery_rate,
        num_domains, bp.trace_decay, bp.decay_rate,
        bp.flat_domains, bp.domain_offsets, bp.max_vesicle_pool,
        physio_dna,
        bp.flat_anatomy_mask, flat_tier_mask,
        bp.protected_nodes_mask, bp.neuro_domains_mask,
        bp.idx_hunger_hypothalamus, bp.idx_amygdala_bla, bp.idx_amygdala_cea, bp.idx_sated,
        bp.idx_eye_l, bp.idx_eye_r,
        vlpo_state, bp.idx_pain_l, bp.idx_pain_r, bp.idx_pain_int,
        bp.motor_domain_mask,
        bp.coma_threshold, bp.seizure_threshold, bp.toxic_threshold, bp.sleep_threshold,
        circadian_phase, bp.idx_scn, bp.hot_sensor_indices, bp.cold_sensor_indices,
        None, None, None, None, None,
        bp.fear_domains_mask
    )

    # Verify that AMYGDALA ambient GABA is 0.0 (Protected)
    assert ambient_gaba[amygdala_idx] == 0.0, (
        f"AMYGDALA received ambient GABA! Expected 0.0, got {ambient_gaba[amygdala_idx]}"
    )
    print(f"  🧠 AMYGDALA ambient GABA = {ambient_gaba[amygdala_idx]:.2f} (Protected & Active)")

    # Verify that Cognitive interneurons received fear GABA (>= 0.50)
    for c_name in ["INTERO", "GEN1", "CORE1", "GEN2", "CORE2", "CORE3"]:
        d = bp.domain_name_to_idx[c_name]
        assert ambient_gaba[d] >= 0.50, f"{c_name} should have received fear GABA! Got {ambient_gaba[d]}"
    print("  🧠 Cognitive Core domains properly suppressed by fear ambient GABA pulses.")

    # Verify Motor domains remain 0.0
    for m_name in ["OUT_L", "OUT_M", "OUT_R", "SPINAL_REFLEX", "PULSE"]:
        d = bp.domain_name_to_idx[m_name]
        assert ambient_gaba[d] == 0.0, f"{m_name} must remain 0.0 during fear! Got {ambient_gaba[d]}"
    print("  🦾 Motor actuators & CPG remain completely uninhibited for escape kinematics.")

    # -------------------------------------------------------------
    # 6. End-to-End Simulation Run
    # -------------------------------------------------------------
    print("\n--- Test 6: End-to-End WormEnvironment Simulation ---")
    curriculum = Curriculum(blueprint=bp)
    active_tier = curriculum.get_tier(0)
    local_env = EnvironmentBlueprint(width=900.0, height=800.0, num_foods=25, num_birds=active_tier.num_birds)
    dummy_dna = np.zeros(bp.synapse_count + len(bp.physio_start), dtype=np.float64)

    env = WormEnvironment(dummy_dna, bp, curriculum, 50.0, local_env, 0)
    env.step()
    assert env.frames_lived > 0, "Simulation failed to advance frames!"
    print(f"  ✅ Simulation advanced {env.frames_lived} frames successfully. Health = {env.worm_health[0]:.1f}")

    print("\n" + "=" * 70)
    print("🎉 ALL PHASE 1 FOUNDATION TESTS PASSED PERFECTLY!")
    print("=" * 70)

if __name__ == "__main__":
    test_phase1_v8()
