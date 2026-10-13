# test_amygdala_fear_partition.py
"""
Verification tests for Amygdala Fear Gating Partitioning:
1. Blueprint Validation: fear_domains_mask properly separates Cognitive & Limbic Core
   from Motor, Spinal Reflex, Sensory and Retinal domains.
2. Distinct Neurogenesis vs Fear Roles: neuro_domains_mask remains dedicated to
   Adult Neurogenesis (CORE1/CORE2), while fear_domains_mask gates fear ambient GABA.
3. Physiological Simulation: When perceived_threat breaches fear_threshold,
   ambient GABA increases strictly in fear_domains_mask (Cognitive/Hippocampus)
   and remains 0.0 in Motor and Retinal domains, preserving escape kinematics.
"""

import numpy as np
from models.organism import OrganismBlueprint
from core.physiology_engine import brain_step

def test_amygdala_fear_partition():
    print("=================================================================")
    print("🧪 1. BLUEPRINT DOMAIN SEGREGATION (fear_domains_mask)")
    print("=================================================================")
    bp = OrganismBlueprint("species_org_v7_3.json")
    
    # Domains in species_org_v7_3:
    # 0: RETINA_L (Photo)
    # 1: VISUAL_CORTEX_L (SAC)
    # 2: RETINA_R (Photo)
    # 3: VISUAL_CORTEX_R (SAC)
    # 4: SENSORY (Olfaction/Temp)
    # 5: GEN1 (Cognitive interneuron)
    # 6: CORE1 (DG Granule)
    # 7: GEN2 (Cognitive interneuron)
    # 8: SOMATOSENSORY (BLA/CeA/Hypo)
    # 9: CORE2 (DG Granule)
    # 10: GEN3 (Cognitive interneuron)
    # 11: SOMA1 (Cognitive interneuron)
    # 12: CORE3 (Hilar Mossy)
    # 13: GEN4 (Cognitive interneuron)
    # 14: SOMA2 (Cognitive interneuron)
    # 15: SPINAL_REFLEX (Reflex arc)
    # 16: CORE4 (Motor hub LIF)
    # 17..23: Motor hub / Actuators (OUT_L, OUT_M, OUT_R, GEN5/6, SOMA3/4)

    expected_cognitive = {5, 6, 7, 8, 9, 10, 11, 12, 13, 14}
    active_fear_domains = {d for d, val in enumerate(bp.fear_domains_mask) if val}
    
    assert active_fear_domains == expected_cognitive, (
        f"Mismatch in fear_domains_mask! Expected {expected_cognitive}, got {active_fear_domains}"
    )
    print(f"  ✅ Fear Gating Mask contains all 10 Cognitive & Hippocampal domains: {sorted(list(active_fear_domains))}")
    
    # Motor actuators and reflex arc protection
    motor_domains = {d for d, val in enumerate(bp.motor_domain_mask) if val}
    for m in motor_domains:
        assert not bp.fear_domains_mask[m], f"Motor domain {m} must NOT be in fear_domains_mask!"
    assert not bp.fear_domains_mask[15], "SPINAL_REFLEX (Domain 15) must NOT be in fear_domains_mask!"
    assert not bp.fear_domains_mask[16], "CORE4 Motor Hub (Domain 16) must NOT be in fear_domains_mask!"
    print("  ✅ Motor Actuators, CPG (OUT_M), and SPINAL_REFLEX are strictly excluded from fear GABA suppression.")

    # Retinotopic sensory protection
    for r in [0, 1, 2, 3]:
        assert not bp.fear_domains_mask[r], f"Visual/Retinal domain {r} must NOT be in fear_domains_mask!"
    assert not bp.fear_domains_mask[4], "SENSORY domain 4 must NOT be in fear_domains_mask!"
    print("  ✅ Visual Retinas and Olfactory Receptors are strictly excluded from fear GABA suppression.")

    print("\n=================================================================")
    print("🧪 2. DISENTANGLEMENT: NEUROGENESIS VS FEAR GATING")
    print("=================================================================")
    active_neuro_domains = {d for d, val in enumerate(bp.neuro_domains_mask) if val}
    assert active_neuro_domains == {6, 9}, (
        f"neuro_domains_mask must remain strictly dedicated to CORE1 & CORE2! Got {active_neuro_domains}"
    )
    print(f"  ✅ neuro_domains_mask remains pure: {active_neuro_domains} (CORE1 Mature + CORE2 abGCs).")
    print("  ✅ Separation of concerns confirmed: neurogenesis != fear suppression.")

    print("\n=================================================================")
    print("🧪 3. PHYSIOLOGICAL SIMULATION: AMYGDALA PANIC GABA PULSE")
    print("=================================================================")
    num_neurons = bp.num_neurons
    num_domains = bp.num_domains

    # Allocate zeroed DoD buffers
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
    norepinephrine = np.full(num_domains, 0.5, dtype=np.float64) # Heightened adrenergic tone
    acetylcholine = np.full(num_domains, 0.5, dtype=np.float64)
    melatonin = np.zeros(1, dtype=np.float64)
    stomach = np.array([5000.0], dtype=np.float64) # Sated (low hunger veto)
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
    
    # Sparse dummy matrices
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

    # Inject acute trauma into CeA (fear trigger)
    inputs[bp.idx_amygdala_cea] = 1.0

    # Step the brain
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

    print("  Ambient GABA levels post-threat:")
    for d in range(num_domains):
        lbl = bp.domain_labels[d]
        val = ambient_gaba[d]
        is_fear = bp.fear_domains_mask[d]
        if is_fear:
            assert val >= 0.5, f"Cognitive domain {lbl} (d={d}) should have received fear GABA! Got {val}"
            print(f"    🧠 [Cognitive] Domain {d:2d} ({lbl:<16}): GABA = {val:.2f} (Suppressed)")
        else:
            assert val == 0.0, f"Protected domain {lbl} (d={d}) must NOT have received fear GABA! Got {val}"

    print(f"    🦾 [Motor/CPG] Domain 15 (SPINAL_REFLEX): GABA = {ambient_gaba[15]:.2f} (Active)")
    print(f"    🦾 [Motor/CPG] Domain 19 (OUT_L)        : GABA = {ambient_gaba[19]:.2f} (Active)")
    print(f"    🦾 [Motor/CPG] Domain 20 (OUT_M/CPG)    : GABA = {ambient_gaba[20]:.2f} (Active)")
    print(f"    🦾 [Motor/CPG] Domain 21 (OUT_R)        : GABA = {ambient_gaba[21]:.2f} (Active)")
    print(f"    👁️ [Retinal]   Domain  0 (RETINA_L)     : GABA = {ambient_gaba[0]:.2f} (Alert)")
    print(f"    👃 [Sensory]   Domain  4 (SENSORY)      : GABA = {ambient_gaba[4]:.2f} (Alert)")

    print("\n🎉 ALL AMYGDALA FEAR PARTITIONING CHECKS PASSED PERFECTLY!")

if __name__ == "__main__":
    test_amygdala_fear_partition()
