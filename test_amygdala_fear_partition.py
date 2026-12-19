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
        200,
        activations, weights, inputs, neuron_health,
        calcium, vesicles, node_traces,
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
        num_neurons, bp.max_astrocyte_gaba, bp.gaba_recovery_rate,
        bp.gaba_atp_tax, bp.calcium_spike, bp.calcium_decay,
        bp.vesicle_depletion_rate, bp.vesicle_recovery_rate,
        num_domains, bp.trace_decay, bp.decay_rate,
        bp.flat_domains, bp.domain_offsets, bp.max_vesicle_pool,
        physio_dna,
        bp.flat_anatomy_mask, flat_tier_mask,
        bp.protected_nodes_mask, bp.neuro_domains_mask,
        bp.idx_hunger_hypothalamus, bp.idx_amygdala_cea, bp.idx_sated,
        bp.idx_eye_l, bp.idx_eye_r,
        vlpo_state, bp.idx_pain_l, bp.idx_pain_r, bp.idx_pain_int,
        bp.motor_domain_mask,
        bp.coma_threshold, bp.toxic_threshold, bp.sleep_threshold,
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


def test_v11_amygdala_bbb_serial_gating_bilateral_cea_and_bla_gaba():
    import os
    print("\n=================================================================")
    print("🧪 4. V11 BLA->CeA SERIAL GATING, BILATERAL CEA SPIKES & BLA GABA")
    print("=================================================================")
    bp = OrganismBlueprint("species_org_v11.json", seed=256087)
    N = bp.num_neurons
    mask = bp.flat_anatomy_mask.reshape((N, N))

    # 1. Topology/Dale compatibility against live V5 checkpoint (if present)
    if os.path.exists("champions/tier_5_best.npz"):
        with np.load("champions/tier_5_best.npz") as d:
            w_ckpt = d["weights"][: N * N].reshape((N, N))
        assert np.sum(w_ckpt[bp.node_signs > 0] < -1e-9) == 0
        assert np.sum(w_ckpt[bp.node_signs < 0] > 1e-9) == 0

    # 2. BLA convergent open; CeA strictly serial from ipsi BLA/AMY/HAB/HYP/IPN; PVN restricted
    bla_l, bla_r = bp.idx_amygdala_bla_l, bp.idx_amygdala_bla_r
    cea_l, cea_r = bp.idx_amygdala_cea_l, bp.idx_amygdala_cea_r
    pvn = bp.idx_oxytocin_pvn
    assert mask[bp.idx_smell_bird_l_1, bla_l] == 1.0 and mask[bp.idx_smell_bird_r_1, bla_r] == 1.0
    assert mask[bp.msc_nodes[0], bla_l] == 1.0
    assert mask[bp.named_domains["SSC_R"][0], bla_l] == 0.0, "Contralateral mSC must not hit BLA_L"
    assert mask[bla_l, cea_l] == 1.0 and mask[bla_r, cea_r] == 1.0
    assert mask[cea_l, bla_l] == 0.0 and mask[cea_r, bla_r] == 0.0, "Reverse CeA->BLA loop must be blocked"
    assert mask[bp.idx_smell_bird_l_1, cea_l] == 0.0, "Direct SMELL_BIRD->CeA bypass must be blocked"
    assert mask[bp.motor_nodes[0], bla_l] == 0.0 and mask[cea_l, bp.motor_nodes[0]] == 0.0
    assert mask[0, bla_l] == 0.0 and mask[0, cea_l] == 0.0 and mask[0, pvn] == 0.0, "Direct retina bypass blocked"
    assert mask[bp.idx_smell_bots_l, pvn] == 1.0 and mask[bp.idx_smell_bots_r, pvn] == 1.0

    # 3. Bilateral CEA_L & CEA_R spike symmetrically & transient inputs clear post-step;
    #    ambient_gaba suppresses BLA_L firing (Oxytocin social buffering)
    num_domains = bp.num_domains
    activations = np.zeros(N, dtype=np.float64)
    weights = np.zeros(N * N, dtype=np.float64)
    inputs = np.zeros(N, dtype=np.float64)
    neuron_health = np.ones(N, dtype=np.float64)
    calcium = np.zeros(N, dtype=np.float64)
    vesicles = np.full(N, bp.max_vesicle_pool, dtype=np.float64)
    node_traces = np.zeros(N, dtype=np.float64)
    astrocyte_gaba = np.full(num_domains, bp.max_astrocyte_gaba, dtype=np.float64)
    ambient_gaba = np.zeros(num_domains, dtype=np.float64)
    dopamine = np.zeros(num_domains, dtype=np.float64)
    serotonin = np.zeros(num_domains, dtype=np.float64)
    norepinephrine = np.zeros(num_domains, dtype=np.float64)
    acetylcholine = np.ones(num_domains, dtype=np.float64)
    melatonin = np.zeros(1, dtype=np.float64)
    stomach = np.array([1000.0], dtype=np.float64)
    allowed_node_mask = np.ones(N, dtype=np.bool_)
    resurrected_nodes = np.zeros(N, dtype=np.bool_)
    resurrected_domains = np.zeros(N, dtype=np.int32)
    coma_counter = np.zeros(1, dtype=np.int64)
    refractory_timers = np.zeros(N, dtype=np.float64)
    node_to_domain = np.zeros(N, dtype=np.int32)
    for d, d_nodes in enumerate(bp.astrocyte_domains):
        for n in d_nodes:
            node_to_domain[n] = d
    signals = np.zeros(N, dtype=np.float64)
    adenosine_pool = np.zeros(num_domains, dtype=np.float64)
    metabolic_waste = np.zeros(N, dtype=np.float64)
    neuron_fatigue = np.zeros(N, dtype=np.float64)
    synaptic_tags = np.zeros(N * N, dtype=np.float64)
    csr_indices = np.zeros(1, dtype=np.int32)
    csr_indptr = np.zeros(N + 1, dtype=np.int32)
    csc_indices = np.zeros(1, dtype=np.int32)
    csc_indptr = np.zeros(N + 1, dtype=np.int32)
    vesicular_zinc = np.ones(N, dtype=np.float64)
    sac_ach = np.zeros(N, dtype=np.float64)
    sac_gaba = np.zeros(N, dtype=np.float64)
    physio_dna = bp.physio_start.copy()
    flat_tier_mask = np.ones(N * N, dtype=np.float64)
    vlpo_state = np.zeros(5, dtype=np.int32)
    circadian_phase = np.zeros(1, dtype=np.float64)

    inputs[cea_l] = 0.80
    inputs[cea_r] = 0.80
    brain_step(
        2400, activations, weights, inputs, neuron_health, calcium, vesicles, node_traces,
        astrocyte_gaba, ambient_gaba, dopamine, serotonin, norepinephrine, acetylcholine, melatonin,
        stomach, bp.max_stomach, allowed_node_mask, resurrected_nodes, resurrected_domains, coma_counter,
        refractory_timers, node_to_domain, signals, bp.node_signs, adenosine_pool, metabolic_waste,
        neuron_fatigue, synaptic_tags, csr_indices, csr_indptr, csc_indices, csc_indptr,
        bp.neuron_type, bp.distance_buffer, bp.r_max, bp.node_biophysics_type, vesicular_zinc,
        sac_ach, sac_gaba, N, bp.max_astrocyte_gaba, bp.gaba_recovery_rate, bp.gaba_atp_tax,
        bp.calcium_spike, bp.calcium_decay, bp.vesicle_depletion_rate, bp.vesicle_recovery_rate,
        num_domains, bp.trace_decay, bp.decay_rate, bp.flat_domains, bp.domain_offsets,
        bp.max_vesicle_pool, physio_dna, bp.flat_anatomy_mask, flat_tier_mask,
        bp.protected_nodes_mask, bp.neuro_domains_mask, bp.idx_hunger_hypothalamus,
        bp.idx_amygdala_cea, bp.idx_sated, bp.idx_eye_l, bp.idx_eye_r, vlpo_state,
        bp.idx_pain_l, bp.idx_pain_r, bp.idx_pain_int, bp.motor_domain_mask,
        bp.coma_threshold, bp.toxic_threshold, bp.sleep_threshold, circadian_phase, bp.idx_scn,
        bp.hot_sensor_indices, bp.cold_sensor_indices, None, None, None, None, None,
        bp.fear_domains_mask, idx_amygdala_bla=bla_l,
        idx_amygdala_bla_r=bla_r, idx_amygdala_cea_r=cea_r,
    )
    assert activations[cea_l] == 1.0 and activations[cea_r] == 1.0, (
        f"Both bilateral CEA_L and CEA_R must spike symmetrically, got L={activations[cea_l]}, R={activations[cea_r]}"
    )
    assert inputs[cea_l] == 0.0 and inputs[cea_r] == 0.0, "Transient CeA inputs must clear post-step"

    # BLA local GABA check (0.25 excitatory drive should fire without GABA, and be silenced under 0.30 ambient GABA)
    activations.fill(0.0); refractory_timers.fill(0.0); ambient_gaba.fill(0.0); inputs.fill(0.0)
    inputs[bla_l] = 0.25
    brain_step(
        2401, activations, weights, inputs, neuron_health, calcium, vesicles, node_traces,
        astrocyte_gaba, ambient_gaba, dopamine, serotonin, norepinephrine, acetylcholine, melatonin,
        stomach, bp.max_stomach, allowed_node_mask, resurrected_nodes, resurrected_domains, coma_counter,
        refractory_timers, node_to_domain, signals, bp.node_signs, adenosine_pool, metabolic_waste,
        neuron_fatigue, synaptic_tags, csr_indices, csr_indptr, csc_indices, csc_indptr,
        bp.neuron_type, bp.distance_buffer, bp.r_max, bp.node_biophysics_type, vesicular_zinc,
        sac_ach, sac_gaba, N, bp.max_astrocyte_gaba, bp.gaba_recovery_rate, bp.gaba_atp_tax,
        bp.calcium_spike, bp.calcium_decay, bp.vesicle_depletion_rate, bp.vesicle_recovery_rate,
        num_domains, bp.trace_decay, bp.decay_rate, bp.flat_domains, bp.domain_offsets,
        bp.max_vesicle_pool, physio_dna, bp.flat_anatomy_mask, flat_tier_mask,
        bp.protected_nodes_mask, bp.neuro_domains_mask, bp.idx_hunger_hypothalamus,
        bp.idx_amygdala_cea, bp.idx_sated, bp.idx_eye_l, bp.idx_eye_r, vlpo_state,
        bp.idx_pain_l, bp.idx_pain_r, bp.idx_pain_int, bp.motor_domain_mask,
        bp.coma_threshold, bp.toxic_threshold, bp.sleep_threshold, circadian_phase, bp.idx_scn,
        bp.hot_sensor_indices, bp.cold_sensor_indices, None, None, None, None, None,
        bp.fear_domains_mask, idx_amygdala_bla=bla_l,
        idx_amygdala_bla_r=bla_r, idx_amygdala_cea_r=cea_r,
    )
    assert activations[bla_l] == 1.0, "BLA_L must fire on 0.25 input without GABA"
    activations.fill(0.0); refractory_timers.fill(0.0); ambient_gaba.fill(0.0); inputs.fill(0.0)
    ambient_gaba[node_to_domain[bla_l]] = 0.30
    inputs[bla_l] = 0.25
    brain_step(
        2402, activations, weights, inputs, neuron_health, calcium, vesicles, node_traces,
        astrocyte_gaba, ambient_gaba, dopamine, serotonin, norepinephrine, acetylcholine, melatonin,
        stomach, bp.max_stomach, allowed_node_mask, resurrected_nodes, resurrected_domains, coma_counter,
        refractory_timers, node_to_domain, signals, bp.node_signs, adenosine_pool, metabolic_waste,
        neuron_fatigue, synaptic_tags, csr_indices, csr_indptr, csc_indices, csc_indptr,
        bp.neuron_type, bp.distance_buffer, bp.r_max, bp.node_biophysics_type, vesicular_zinc,
        sac_ach, sac_gaba, N, bp.max_astrocyte_gaba, bp.gaba_recovery_rate, bp.gaba_atp_tax,
        bp.calcium_spike, bp.calcium_decay, bp.vesicle_depletion_rate, bp.vesicle_recovery_rate,
        num_domains, bp.trace_decay, bp.decay_rate, bp.flat_domains, bp.domain_offsets,
        bp.max_vesicle_pool, physio_dna, bp.flat_anatomy_mask, flat_tier_mask,
        bp.protected_nodes_mask, bp.neuro_domains_mask, bp.idx_hunger_hypothalamus,
        bp.idx_amygdala_cea, bp.idx_sated, bp.idx_eye_l, bp.idx_eye_r, vlpo_state,
        bp.idx_pain_l, bp.idx_pain_r, bp.idx_pain_int, bp.motor_domain_mask,
        bp.coma_threshold, bp.toxic_threshold, bp.sleep_threshold, circadian_phase, bp.idx_scn,
        bp.hot_sensor_indices, bp.cold_sensor_indices, None, None, None, None, None,
        bp.fear_domains_mask, idx_amygdala_bla=bla_l,
        idx_amygdala_bla_r=bla_r, idx_amygdala_cea_r=cea_r,
    )
    assert activations[bla_l] == 0.0, "Local ambient_gaba must inhibit BLA_L"
    # Verify GEN3_L/R (Type 7 SC_PREMOTOR_VECTOR) and SOMA1 (Type 8 SC_FIXATION_OPN) are excluded from fear_domains_mask
    # while CORE1..3_L/R and HYPOTHALAMUS remain included.
    for d_idx, lbl in enumerate(bp.domain_labels):
        if lbl in ("GEN3_L", "GEN3_R", "SOMA1"):
            assert not bp.fear_domains_mask[d_idx], f"{lbl} (d={d_idx}) must NOT be in v11 fear_domains_mask!"
        if lbl in ("CORE1_L", "CORE1_R", "CORE2_L", "CORE2_R", "CORE3_L", "CORE3_R", "HYPOTHALAMUS"):
            assert bp.fear_domains_mask[d_idx], f"{lbl} (d={d_idx}) MUST remain in v11 fear_domains_mask!"
    print("  ✅ v11 BLA->CeA serial gating, bilateral CEA_L/R spikes, BLA ambient_gaba inhibition & GEN3/SOMA1 exclusion verified.")


if __name__ == "__main__":
    test_amygdala_fear_partition()
    test_v11_amygdala_bbb_serial_gating_bilateral_cea_and_bla_gaba()
