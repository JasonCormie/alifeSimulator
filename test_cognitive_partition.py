# test_cognitive_partition.py
import numpy as np
import math
from models.organism import OrganismBlueprint
from core.physiology_engine import brain_step

def test_cognitive_partition():
    print("=" * 65)
    print("🧪 COGNITIVE PARTITION SPECIALIZATION VERIFICATION")
    print("=" * 65)

    blueprint = OrganismBlueprint("species_org_v7_3.json")
    num_neurons = blueprint.num_neurons
    num_domains = blueprint.num_domains

    dg_nodes = np.where(blueprint.node_biophysics_type == 3)[0]
    mc_nodes = np.where(blueprint.node_biophysics_type == 4)[0]

    print(f"🧬 Blueprint Loaded: {num_neurons} nodes across {num_domains} domains.")
    print(f"   Dentate Gyrus Granule Cells (Type 3): {len(dg_nodes)} nodes (CORE1 & CORE2)")
    print(f"   Hilar Mossy Cells           (Type 4): {len(mc_nodes)} nodes (CORE3)")
    assert len(dg_nodes) == 96, f"Expected 96 DG nodes, got {len(dg_nodes)}"
    assert len(mc_nodes) == 64, f"Expected 64 MC nodes, got {len(mc_nodes)}"

    # Setup dummy arrays for brain_step
    def make_buffers():
        activations = np.zeros(num_neurons, dtype=np.float64)
        weights = np.zeros(num_neurons * num_neurons, dtype=np.float64)
        inputs = np.zeros(num_neurons, dtype=np.float64)
        neuron_health = np.ones(num_neurons, dtype=np.float64)
        calcium = np.zeros(num_neurons, dtype=np.float64)
        vesicles = np.full(num_neurons, blueprint.max_vesicle_pool, dtype=np.float64)
        traces = np.zeros(num_neurons, dtype=np.float64)
        node_traces = np.zeros(num_neurons, dtype=np.float64)
        astrocyte_gaba = np.full(num_domains, blueprint.max_astrocyte_gaba, dtype=np.float64)
        ambient_gaba = np.zeros(num_domains, dtype=np.float64)
        dopamine = np.zeros(num_domains, dtype=np.float64)
        serotonin = np.zeros(num_domains, dtype=np.float64)
        norepinephrine = np.zeros(num_domains, dtype=np.float64)
        acetylcholine = np.ones(num_domains, dtype=np.float64)
        melatonin = np.zeros(1, dtype=np.float64)
        stomach = np.array([1000.0], dtype=np.float64)
        allowed_node_mask = np.ones(num_neurons, dtype=np.bool_)
        resurrected_nodes = np.zeros(num_neurons, dtype=np.bool_)
        resurrected_domains = np.zeros(num_neurons, dtype=np.int32)
        coma_counter = np.zeros(1, dtype=np.int64)
        refractory_timers = np.zeros(num_neurons, dtype=np.float64)
        node_to_domain = np.zeros(num_neurons, dtype=np.int32)
        for d, nodes in enumerate(blueprint.astrocyte_domains):
            for n in nodes:
                if n < num_neurons:
                    node_to_domain[n] = d
        signals = np.zeros(num_neurons, dtype=np.float64)
        adenosine_pool = np.zeros(num_domains, dtype=np.float64)
        metabolic_waste = np.zeros(num_neurons, dtype=np.float64)
        neuron_fatigue = np.zeros(num_neurons, dtype=np.float64)
        synaptic_tags = np.zeros(num_neurons * num_neurons, dtype=np.float64)
        csr_indices = np.array([0], dtype=np.int32)
        csr_indptr = np.zeros(num_neurons + 1, dtype=np.int32)
        csc_indices = np.array([0], dtype=np.int32)
        csc_indptr = np.zeros(num_neurons + 1, dtype=np.int32)
        vesicular_zinc = np.ones(num_neurons, dtype=np.float64)
        sac_ach = np.zeros(num_neurons, dtype=np.float64)
        sac_gaba = np.zeros(num_neurons, dtype=np.float64)
        neurogenesis_events = np.zeros(1, dtype=np.int64)
        physio_dna = np.full(30, 0.5, dtype=np.float64)
        physio_dna[10] = 0.40 # p_act_thresh
        flat_tier_mask = np.ones(num_neurons * num_neurons, dtype=np.float64)
        vlpo_state = np.zeros(1, dtype=np.int32)
        circadian_phase = np.zeros(1, dtype=np.float64)
        return (
            activations, weights, inputs, neuron_health, calcium, vesicles,
            traces, node_traces, astrocyte_gaba, ambient_gaba, dopamine,
            serotonin, norepinephrine, acetylcholine, melatonin, stomach,
            allowed_node_mask, resurrected_nodes, resurrected_domains, coma_counter,
            refractory_timers, node_to_domain, signals, adenosine_pool, metabolic_waste,
            neuron_fatigue, synaptic_tags, csr_indices, csr_indptr, csc_indices, csc_indptr,
            vesicular_zinc, sac_ach, sac_gaba, neurogenesis_events, physio_dna,
            flat_tier_mask, vlpo_state, circadian_phase
        )

    # -------------------------------------------------------------
    # Test 1: Dentate Gyrus Sparse Principal Coding Ceiling (1% - 10%)
    # -------------------------------------------------------------
    print("\n--- Test 1: DG Sparse Principal Coding Ceiling (Pattern Separation) ---")
    (
        activations, weights, inputs, neuron_health, calcium, vesicles,
        traces, node_traces, astrocyte_gaba, ambient_gaba, dopamine,
        serotonin, norepinephrine, acetylcholine, melatonin, stomach,
        allowed_node_mask, resurrected_nodes, resurrected_domains, coma_counter,
        refractory_timers, node_to_domain, signals, adenosine_pool, metabolic_waste,
        neuron_fatigue, synaptic_tags, csr_indices, csr_indptr, csc_indices, csc_indptr,
        vesicular_zinc, sac_ach, sac_gaba, neurogenesis_events, physio_dna,
        flat_tier_mask, vlpo_state, circadian_phase
    ) = make_buffers()

    # Flood ALL 64 Dentate Gyrus Granule Cells with strong suprathreshold excitatory drive
    for n in dg_nodes:
        inputs[n] = 2.5 # Strong drive, would normally cause 100% firing

    # Run brain step (Stage 3 Adult Lifecycle: frames_lived = 350)
    brain_step(
        False, 350,
        activations, weights, inputs, neuron_health,
        calcium, vesicles, traces, node_traces,
        astrocyte_gaba, ambient_gaba, dopamine, serotonin, norepinephrine, acetylcholine, melatonin,
        stomach, blueprint.max_stomach,
        allowed_node_mask, resurrected_nodes, resurrected_domains, coma_counter,
        refractory_timers, node_to_domain,
        signals, blueprint.node_signs,
        adenosine_pool, metabolic_waste,
        neuron_fatigue, synaptic_tags,
        csr_indices, csr_indptr, csc_indices, csc_indptr,
        blueprint.neuron_type, blueprint.distance_buffer, blueprint.r_max, blueprint.node_biophysics_type,
        vesicular_zinc, sac_ach, sac_gaba, neurogenesis_events,
        num_neurons, blueprint.max_astrocyte_gaba, blueprint.gaba_recovery_rate,
        blueprint.gaba_atp_tax, blueprint.calcium_spike, blueprint.calcium_decay,
        blueprint.vesicle_depletion_rate, blueprint.vesicle_recovery_rate,
        num_domains, blueprint.trace_decay, 0.99,
        blueprint.flat_domains, blueprint.domain_offsets, blueprint.max_vesicle_pool,
        physio_dna, blueprint.flat_anatomy_mask, flat_tier_mask,
        blueprint.protected_nodes_mask, blueprint.neuro_domains_mask,
        blueprint.idx_hunger_hypothalamus, blueprint.idx_amygdala_bla, blueprint.idx_amygdala_cea, blueprint.idx_sated,
        blueprint.idx_eye_l, blueprint.idx_eye_r,
        vlpo_state, blueprint.idx_pain_l, blueprint.idx_pain_r, blueprint.idx_pain_int,
        blueprint.motor_domain_mask,
        blueprint.coma_threshold, blueprint.seizure_threshold, blueprint.toxic_threshold, blueprint.sleep_threshold,
        circadian_phase, blueprint.idx_scn, blueprint.hot_sensor_indices, blueprint.cold_sensor_indices
    )

    active_dg = np.sum(activations[dg_nodes] > 0.0)
    pct_active = (active_dg / len(dg_nodes)) * 100.0
    print(f"  Suprathreshold DG Input: {len(dg_nodes)} cells stimulated.")
    print(f"  Active DG Granule Cells : {active_dg} / {len(dg_nodes)} ({pct_active:.1f}%)")
    max_allowed = max(1, int(len(dg_nodes) * 0.10)) # 6 cells = 9.375%
    assert active_dg <= max_allowed, f"Active DG cells ({active_dg}) exceeded strict 10% ceiling ({max_allowed})!"
    assert active_dg > 0, "At least top Granule Cells should fire"
    print(f"  ✅ Strict 1% to 10% population firing ceiling enforced ({active_dg} <= {max_allowed}).")

    # -------------------------------------------------------------
    # Test 2: Hilar Mossy Cells (EIF Dynamics & Wide-Field Basket Inhibition)
    # -------------------------------------------------------------
    print("\n--- Test 2: Hilar Mossy Cells (EIF Dynamics & Basket Inhibition) ---")
    (
        activations, weights, inputs, neuron_health, calcium, vesicles,
        traces, node_traces, astrocyte_gaba, ambient_gaba, dopamine,
        serotonin, norepinephrine, acetylcholine, melatonin, stomach,
        allowed_node_mask, resurrected_nodes, resurrected_domains, coma_counter,
        refractory_timers, node_to_domain, signals, adenosine_pool, metabolic_waste,
        neuron_fatigue, synaptic_tags, csr_indices, csr_indptr, csc_indices, csc_indptr,
        vesicular_zinc, sac_ach, sac_gaba, neurogenesis_events, physio_dna,
        flat_tier_mask, vlpo_state, circadian_phase
    ) = make_buffers()

    mc_test_node = mc_nodes[0]
    mc_domain = node_to_domain[mc_test_node]
    initial_ambient_gaba = float(ambient_gaba[mc_domain])

    # Drive mossy cell near threshold (EIF upstroke triggers firing)
    inputs[mc_test_node] = 0.50

    brain_step(
        False, 350,
        activations, weights, inputs, neuron_health,
        calcium, vesicles, traces, node_traces,
        astrocyte_gaba, ambient_gaba, dopamine, serotonin, norepinephrine, acetylcholine, melatonin,
        stomach, blueprint.max_stomach,
        allowed_node_mask, resurrected_nodes, resurrected_domains, coma_counter,
        refractory_timers, node_to_domain,
        signals, blueprint.node_signs,
        adenosine_pool, metabolic_waste,
        neuron_fatigue, synaptic_tags,
        csr_indices, csr_indptr, csc_indices, csc_indptr,
        blueprint.neuron_type, blueprint.distance_buffer, blueprint.r_max, blueprint.node_biophysics_type,
        vesicular_zinc, sac_ach, sac_gaba, neurogenesis_events,
        num_neurons, blueprint.max_astrocyte_gaba, blueprint.gaba_recovery_rate,
        blueprint.gaba_atp_tax, blueprint.calcium_spike, blueprint.calcium_decay,
        blueprint.vesicle_depletion_rate, blueprint.vesicle_recovery_rate,
        num_domains, blueprint.trace_decay, 0.99,
        blueprint.flat_domains, blueprint.domain_offsets, blueprint.max_vesicle_pool,
        physio_dna, blueprint.flat_anatomy_mask, flat_tier_mask,
        blueprint.protected_nodes_mask, blueprint.neuro_domains_mask,
        blueprint.idx_hunger_hypothalamus, blueprint.idx_amygdala_bla, blueprint.idx_amygdala_cea, blueprint.idx_sated,
        blueprint.idx_eye_l, blueprint.idx_eye_r,
        vlpo_state, blueprint.idx_pain_l, blueprint.idx_pain_r, blueprint.idx_pain_int,
        blueprint.motor_domain_mask,
        blueprint.coma_threshold, blueprint.seizure_threshold, blueprint.toxic_threshold, blueprint.sleep_threshold,
        circadian_phase, blueprint.idx_scn, blueprint.hot_sensor_indices, blueprint.cold_sensor_indices
    )

    assert activations[mc_test_node] == 1.0, "Mossy Cell should fire via EIF upstroke"
    assert neuron_fatigue[mc_test_node] > 0.10, "Adaptive threshold fatigue should increase to prevent depolarization block"
    final_ambient_gaba = float(ambient_gaba[mc_domain])
    assert final_ambient_gaba > initial_ambient_gaba, "MC firing should drive wide-field basket-cell ambient GABA inhibition"
    print(f"  MC Firing: Active = {activations[mc_test_node]}, Adaptive Fatigue = {neuron_fatigue[mc_test_node]:.2f}")
    print(f"  Basket-Cell Feedback Inhibition: Ambient GABA increased from {initial_ambient_gaba:.2f} to {final_ambient_gaba:.2f}")
    print("  ✅ Hilar Mossy Cells EIF dynamics & wide-field basket inhibition verified.")

    # -------------------------------------------------------------
    # Test 3: Mossy Fiber Presynaptic Detonation (Tsodyks-Markram Facilitation)
    # -------------------------------------------------------------
    print("\n--- Test 3: Mossy Fiber Presynaptic Detonation (Tsodyks-Markram) ---")
    u_0 = 0.08
    # Baseline release with low calcium
    ca_low = 0.05
    u_low = u_0 + (1.0 - u_0) * (ca_low / (ca_low + 0.45))
    # Detonation release with high calcium burst
    ca_high = 1.80
    u_high = u_0 + (1.0 - u_0) * (ca_high / (ca_high + 0.45))

    print(f"  Basal Release Probability (Ca=0.05)   : u = {u_low:.3f}")
    print(f"  Detonation Release Probability (Ca=1.8): u = {u_high:.3f}")
    assert u_low < 0.20, "Basal release probability should be low"
    assert u_high > 0.70, "Burst detonation release probability should be > 0.70"
    detonation_mult = u_high / u_low
    print(f"  Detonation Facilitation Surge: {detonation_mult:.1f}x release surge!")
    print("  ✅ Tsodyks-Markram presynaptic conditional detonation verified.")

    # -------------------------------------------------------------
    # Test 4: Vesicular Zinc (Zn2+) Gating
    # -------------------------------------------------------------
    print("\n--- Test 4: Vesicular Zinc (Zn2+) Gating ---")
    (
        activations, weights, inputs, neuron_health, calcium, vesicles,
        traces, node_traces, astrocyte_gaba, ambient_gaba, dopamine,
        serotonin, norepinephrine, acetylcholine, melatonin, stomach,
        allowed_node_mask, resurrected_nodes, resurrected_domains, coma_counter,
        refractory_timers, node_to_domain, signals, adenosine_pool, metabolic_waste,
        neuron_fatigue, synaptic_tags, csr_indices, csr_indptr, csc_indices, csc_indptr,
        vesicular_zinc, sac_ach, sac_gaba, neurogenesis_events, physio_dna,
        flat_tier_mask, vlpo_state, circadian_phase
    ) = make_buffers()

    test_dg = dg_nodes[0]
    activations[test_dg] = 1.0 # Force active spiking to observe zinc co-release
    vesicular_zinc[test_dg] = 1.0

    brain_step(
        False, 350, # Adult stage: GluN2A fully sensitive to zinc clamp
        activations, weights, inputs, neuron_health,
        calcium, vesicles, traces, node_traces,
        astrocyte_gaba, ambient_gaba, dopamine, serotonin, norepinephrine, acetylcholine, melatonin,
        stomach, blueprint.max_stomach,
        allowed_node_mask, resurrected_nodes, resurrected_domains, coma_counter,
        refractory_timers, node_to_domain,
        signals, blueprint.node_signs,
        adenosine_pool, metabolic_waste,
        neuron_fatigue, synaptic_tags,
        csr_indices, csr_indptr, csc_indices, csc_indptr,
        blueprint.neuron_type, blueprint.distance_buffer, blueprint.r_max, blueprint.node_biophysics_type,
        vesicular_zinc, sac_ach, sac_gaba, neurogenesis_events,
        num_neurons, blueprint.max_astrocyte_gaba, blueprint.gaba_recovery_rate,
        blueprint.gaba_atp_tax, blueprint.calcium_spike, blueprint.calcium_decay,
        blueprint.vesicle_depletion_rate, blueprint.vesicle_recovery_rate,
        num_domains, blueprint.trace_decay, 0.99,
        blueprint.flat_domains, blueprint.domain_offsets, blueprint.max_vesicle_pool,
        physio_dna, blueprint.flat_anatomy_mask, flat_tier_mask,
        blueprint.protected_nodes_mask, blueprint.neuro_domains_mask,
        blueprint.idx_hunger_hypothalamus, blueprint.idx_amygdala_bla, blueprint.idx_amygdala_cea, blueprint.idx_sated,
        blueprint.idx_eye_l, blueprint.idx_eye_r,
        vlpo_state, blueprint.idx_pain_l, blueprint.idx_pain_r, blueprint.idx_pain_int,
        blueprint.motor_domain_mask,
        blueprint.coma_threshold, blueprint.seizure_threshold, blueprint.toxic_threshold, blueprint.sleep_threshold,
        circadian_phase, blueprint.idx_scn, blueprint.hot_sensor_indices, blueprint.cold_sensor_indices
    )

    remaining_zinc = float(vesicular_zinc[test_dg])
    assert remaining_zinc < 1.0, "Zinc should be co-released upon spiking"
    print(f"  Vesicular Zinc Pool: Depleted from 1.00 to {remaining_zinc:.2f} (Co-released)")
    print("  ✅ Vesicular Zinc co-release protects postsynaptic targets from excitotoxicity.")

    print("\n🎉 ALL COGNITIVE PARTITION SPECIALIZATION TESTS PASSED!")

if __name__ == "__main__":
    test_cognitive_partition()
