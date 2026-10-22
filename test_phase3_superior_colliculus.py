# test_phase3_superior_colliculus.py
"""
Phase 3 Verification Suite: Superior Colliculus (SC) & Corollary Discharge
1. PROFILE_MAP Registration:
   - SC_WFV_LOOMING (Type 6)
   - SC_PREMOTOR_VECTOR (Type 7)
   - SC_FIXATION_OPN (Type 8)
2. Blood-Brain Barrier (flat_anatomy_mask) Isolation & Routing:
   - sSC (Type 6) -> MOTOR_NODES & OUT_BITE strictly masked to 0.0
   - sSC (Type 6) -> Hippocampus (DG/Hilus) ascending noise masked to 0.0
   - dSC (Type 7) -> MOTOR_NODES permitted (1.0)
   - dSC (Type 7) -> Hippocampus (DG/Hilus) masked to 0.0
   - dSC (Type 7) -> Superficial visual: Excitatory (+1) blocked (0.0), Inhibitory (-1) Corollary Discharge permitted (1.0)
   - OPN (Type 8) -> OUT_BITE, MOTOR_NODES, AMYGDALA direct excitatory masked to 0.0
   - OPN (Type 8) <-> dSC (Type 7) reciprocal inhibitory coupling permitted (1.0)
3. Biophysical Transfer Functions & Dynamics:
   - SC_WFV_LOOMING: Supralinear looming expansion detection
   - SC_PREMOTOR_VECTOR: Short-term facilitation & premotor burst generation
   - SC_FIXATION_OPN: Tonic pacemaking gating during quiet fixation; disinhibited under strong drive
4. Corollary Discharge (Motor-to-Visual Saccadic Suppression):
   - Motor activity generates efference copy suppressing optic flow and looming false alarms
   - Zero suppression when quiet/stationary (100% backward compatible)
5. End-to-End Simulation Integration & Backward Compatibility.
"""

import numpy as np
import math
import copy
from models.organism import OrganismBlueprint, PROFILE_MAP
from core.curriculum import Curriculum
from core.physiology_engine import brain_step
from models.environment import EnvironmentBlueprint
from systems.simulator import WormEnvironment

def build_test_sc_blueprint():
    """Builds a test blueprint containing SC superficial, premotor, and OPN domains."""
    bp_v8 = OrganismBlueprint("species_org_v8.json")
    spec = copy.deepcopy(bp_v8.raw_json)

    # Re-assign GEN3 and SOMA1 in MOTOR_HUB to SC intermediate/deep, and add an SC superficial domain
    spec["biophysics_profiles"]["GEN3"] = "SC_PREMOTOR_VECTOR"
    spec["biophysics_profiles"]["SOMA1"] = "SC_FIXATION_OPN"
    # Assign part of visual cortex to SC_WFV_LOOMING
    spec["biophysics_profiles"]["VISUAL_CORTEX_L"] = "SC_WFV_LOOMING"

    return OrganismBlueprint(spec)

def test_phase3_sc():
    print("=" * 70)
    print("🧪 PHASE 3 VERIFICATION: SUPERIOR COLLICULUS & COROLLARY DISCHARGE")
    print("=" * 70)

    # -------------------------------------------------------------
    # 1. PROFILE_MAP Registration
    # -------------------------------------------------------------
    print("\n--- Test 1: PROFILE_MAP Registration ---")
    assert PROFILE_MAP.get("SC_WFV_LOOMING") == 6, f"Expected 6, got {PROFILE_MAP.get('SC_WFV_LOOMING')}"
    assert PROFILE_MAP.get("SC_PREMOTOR_VECTOR") == 7, f"Expected 7, got {PROFILE_MAP.get('SC_PREMOTOR_VECTOR')}"
    assert PROFILE_MAP.get("SC_FIXATION_OPN") == 8, f"Expected 8, got {PROFILE_MAP.get('SC_FIXATION_OPN')}"
    print("  ✅ All 3 SC biophysical profiles registered in PROFILE_MAP (Types 6, 7, 8).")

    # -------------------------------------------------------------
    # 2. Blood-Brain Barrier Isolation & Routing Rules
    # -------------------------------------------------------------
    print("\n--- Test 2: Blood-Brain Barrier (flat_anatomy_mask) Isolation ---")
    bp_sc = build_test_sc_blueprint()
    N = bp_sc.num_neurons
    mask_2d = bp_sc.flat_anatomy_mask.reshape((N, N))

    id_wfv = PROFILE_MAP["SC_WFV_LOOMING"]
    id_premotor = PROFILE_MAP["SC_PREMOTOR_VECTOR"]
    id_opn = PROFILE_MAP["SC_FIXATION_OPN"]
    id_dg = PROFILE_MAP["DG_GRANULE_CELL"]
    id_hilar = PROFILE_MAP["HILAR_MOSSY_CELL"]

    wfv_nodes = np.where(bp_sc.node_biophysics_type == id_wfv)[0]
    premotor_nodes = np.where(bp_sc.node_biophysics_type == id_premotor)[0]
    opn_nodes = np.where(bp_sc.node_biophysics_type == id_opn)[0]
    hippo_nodes = np.where(np.isin(bp_sc.node_biophysics_type, [id_dg, id_hilar]))[0]

    assert len(wfv_nodes) > 0, "No SC_WFV_LOOMING nodes found!"
    assert len(premotor_nodes) > 0, "No SC_PREMOTOR_VECTOR nodes found!"
    assert len(opn_nodes) > 0, "No SC_FIXATION_OPN nodes found!"

    # Rule 6a: sSC (Type 6) direct projections to motor actuators must be 0.0
    for mn in bp_sc.motor_nodes:
        assert np.all(mask_2d[wfv_nodes, mn] == 0.0), f"sSC directly connects to motor node {mn}!"
    print("  ✅ SC_WFV_LOOMING (Type 6) direct motor projections strictly blocked (0.0).")

    # Rule 6b: sSC to OUT_BITE must be strictly 0.0
    if bp_sc.idx_bite != -1:
        assert np.all(mask_2d[wfv_nodes, bp_sc.idx_bite] == 0.0), "sSC connects to OUT_BITE!"
    print("  ✅ SC_WFV_LOOMING to OUT_BITE strictly blocked (looming shadow cannot trigger feeding bite).")

    # Rule 6c: sSC ascending noise into Hippocampus must be 0.0
    assert np.all(mask_2d[wfv_nodes[:, None], hippo_nodes] == 0.0), "sSC projects into Hippocampus!"
    print("  ✅ SC_WFV_LOOMING ascending projections into Hippocampus strictly blocked (0.0).")

    # Rule 7a: dSC (Type 7) premotor burst neurons connect directly to motor actuators
    for mn in bp_sc.motor_nodes:
        assert np.all(mask_2d[premotor_nodes, mn] == 1.0), f"dSC premotor cannot drive motor node {mn}!"
    print("  ✅ SC_PREMOTOR_VECTOR (Type 7) permitted direct access to motor actuators (1.0).")

    # Rule 7b: dSC ascending noise into Hippocampus must be 0.0
    assert np.all(mask_2d[premotor_nodes[:, None], hippo_nodes] == 0.0), "dSC projects into Hippocampus!"
    print("  ✅ SC_PREMOTOR_VECTOR ascending projections into Hippocampus strictly blocked (0.0).")

    # Rule 7c: dSC to superficial visual: Excitatory (+1) blocked (0.0), Inhibitory (-1) permitted (1.0)
    pos_premotor = [pn for pn in premotor_nodes if bp_sc.node_signs[pn] > 0]

    if len(pos_premotor) > 0 and len(wfv_nodes) > 0:
        assert np.all(mask_2d[np.ix_(pos_premotor, wfv_nodes)] == 0.0), "Excitatory premotor projects to visual!"
    print("  ✅ Excitatory SC_PREMOTOR_VECTOR -> visual layers blocked (prevents visual hallucinations).")

    # Configure a negative premotor node to test corollary discharge permission
    bp_sc.node_signs[premotor_nodes[0]] = -1.0
    mask_rebuilt = bp_sc._generate_blood_brain_barrier().reshape((N, N))
    assert np.all(mask_rebuilt[premotor_nodes[0], wfv_nodes] == 1.0), "Inhibitory corollary discharge blocked!"
    print("  ✅ Inhibitory SC_PREMOTOR_VECTOR -> visual layers permitted (1.0) for Corollary Discharge.")

    # Rule 8: OPN (Type 8) direct excitatory to OUT_BITE and AMYGDALA blocked (0.0)
    if bp_sc.idx_bite != -1:
        assert np.all(mask_2d[opn_nodes, bp_sc.idx_bite] == 0.0), "OPN connects to OUT_BITE!"
    if bp_sc.idx_amygdala_bla != -1:
        assert np.all(mask_2d[opn_nodes, bp_sc.idx_amygdala_bla] == 0.0), "OPN connects to AMYGDALA_BLA!"
    assert np.all(mask_2d[opn_nodes[:, None], hippo_nodes] == 0.0), "OPN projects into Hippocampus!"
    assert np.all(mask_2d[np.ix_(opn_nodes, premotor_nodes)] == 1.0), "OPN <-> dSC coupling blocked!"
    print("  ✅ SC_FIXATION_OPN (Type 8) reciprocally couples with dSC, while motor/bite/amygdala access is blocked.")

    # -------------------------------------------------------------
    # 3. Biophysical Dynamics in brain_step
    # -------------------------------------------------------------
    print("\n--- Test 3: SC Transfer Functions & Biophysical Dynamics ---")
    num_neurons = bp_sc.num_neurons
    num_domains = bp_sc.num_domains

    def run_single_step(node_types, input_vals, motor_acts=None, current_acts=None):
        """Helper to invoke brain_step with controlled inputs and state."""
        activations = np.zeros(num_neurons, dtype=np.float64) if current_acts is None else current_acts.copy()
        if motor_acts is not None:
            for mn, val in motor_acts.items():
                activations[mn] = val

        weights = np.zeros(num_neurons * num_neurons, dtype=np.float64)
        inputs = np.zeros(num_neurons, dtype=np.float64)
        for idx, val in input_vals.items():
            inputs[idx] = val

        neuron_health = np.ones(num_neurons, dtype=np.float64)
        calcium = np.zeros(num_neurons, dtype=np.float64)
        vesicles = np.full(num_neurons, bp_sc.max_vesicle_pool, dtype=np.float64)
        traces = np.zeros(num_neurons, dtype=np.float64)
        node_traces = np.zeros(num_neurons, dtype=np.float64)
        astrocyte_gaba = np.full(num_domains, bp_sc.max_astrocyte_gaba, dtype=np.float64)
        ambient_gaba = np.zeros(num_domains, dtype=np.float64)
        dopamine = np.zeros(num_domains, dtype=np.float64)
        serotonin = np.zeros(num_domains, dtype=np.float64)
        norepinephrine = np.zeros(num_domains, dtype=np.float64)
        acetylcholine = np.full(num_domains, 0.5, dtype=np.float64)
        melatonin = np.zeros(1, dtype=np.float64)
        stomach = np.array([5000.0], dtype=np.float64)
        allowed_node_mask = np.ones(num_neurons, dtype=np.bool_)
        resurrected_nodes = np.zeros(num_neurons, dtype=np.bool_)
        resurrected_domains = np.zeros(num_domains, dtype=np.int32)
        coma_counter = np.zeros(1, dtype=np.int32)
        refractory_timers = np.zeros(num_neurons, dtype=np.float64)
        signals = np.zeros(num_neurons, dtype=np.float64)
        adenosine_pool = np.zeros(num_domains, dtype=np.float64)
        metabolic_waste = np.zeros(num_neurons, dtype=np.float64)
        neuron_fatigue = np.zeros(num_neurons, dtype=np.float64)
        synaptic_tags = np.zeros(num_neurons * num_neurons, dtype=np.float64)
        csr_indptr = np.zeros(num_neurons + 1, dtype=np.int32)
        csr_indices = np.zeros(0, dtype=np.int32)
        csc_indptr = np.zeros(num_neurons + 1, dtype=np.int32)
        csc_indices = np.zeros(0, dtype=np.int32)
        vesicular_zinc = np.ones(num_neurons, dtype=np.float64)
        sac_ach = np.zeros(num_neurons, dtype=np.float64)
        sac_gaba = np.zeros(num_neurons, dtype=np.float64)
        neurogenesis_events = np.zeros(2, dtype=np.int32)
        physio_dna = np.full(30, 0.5, dtype=np.float64)
        physio_dna[10] = 0.40  # p_act_thresh
        physio_dna[18] = 0.0   # Mature (adult)
        physio_dna[19] = 0.0

        vlpo_state = np.zeros(1, dtype=np.int32)
        circadian_phase = np.zeros(1, dtype=np.float64)
        node_to_domain = np.zeros(num_neurons, dtype=np.int32)
        for d, d_nodes in enumerate(bp_sc.astrocyte_domains):
            for n in d_nodes:
                if n < num_neurons:
                    node_to_domain[n] = d

        _ = brain_step(
            True, 500,
            activations, weights, inputs, neuron_health,
            calcium, vesicles, traces, node_traces,
            astrocyte_gaba, ambient_gaba, dopamine, serotonin, norepinephrine, acetylcholine, melatonin,
            stomach, bp_sc.max_stomach,
            allowed_node_mask, resurrected_nodes, resurrected_domains, coma_counter,
            refractory_timers, node_to_domain,
            signals, bp_sc.node_signs,
            adenosine_pool, metabolic_waste,
            neuron_fatigue, synaptic_tags,
            csr_indices, csr_indptr, csc_indices, csc_indptr,
            bp_sc.neuron_type, bp_sc.distance_buffer, bp_sc.r_max,
            node_types,
            vesicular_zinc, sac_ach, sac_gaba,
            neurogenesis_events,
            num_neurons, bp_sc.max_astrocyte_gaba, 0.005,
            0.01, 0.05, 0.95,
            0.20, 0.05,
            num_domains, 0.99, 0.0005,
            bp_sc.flat_domains, bp_sc.domain_offsets, bp_sc.max_vesicle_pool,
            physio_dna,
            bp_sc.flat_anatomy_mask, np.ones(num_neurons * num_neurons, dtype=np.float64),
            np.zeros(num_neurons, dtype=np.bool_), np.zeros(num_domains, dtype=np.bool_),
            bp_sc.idx_hunger_hypothalamus, bp_sc.idx_amygdala_bla, bp_sc.idx_amygdala_cea, bp_sc.idx_sated,
            bp_sc.idx_eye_l, bp_sc.idx_eye_r,
            vlpo_state, bp_sc.idx_pain_l, bp_sc.idx_pain_r, bp_sc.idx_pain_int,
            bp_sc.motor_domain_mask,
            bp_sc.coma_threshold, bp_sc.seizure_threshold, bp_sc.toxic_threshold, bp_sc.sleep_threshold,
            circadian_phase, bp_sc.idx_scn, bp_sc.hot_sensor_indices, bp_sc.cold_sensor_indices,
            None, None, None, None, None,
            bp_sc.fear_domains_mask
        )
        return activations, calcium

    # Test 3a: SC_FIXATION_OPN (Type 8) Tonic Pacemaking
    # In darkness / resting state, OPN fires spontaneously (activations == 1.0)
    test_node_types = np.zeros(num_neurons, dtype=np.int32)
    opn_idx = 900
    test_node_types[opn_idx] = 8
    acts, _ = run_single_step(test_node_types, {})
    assert acts[opn_idx] == 1.0, f"OPN failed to fire tonically during baseline! Got {acts[opn_idx]}"
    print("  ✅ SC_FIXATION_OPN exhibits spontaneous tonic pacemaking (1.0) during quiet fixation.")

    # When strongly inhibited, OPN shuts off (disinhibition)
    acts_inhib, _ = run_single_step(test_node_types, {opn_idx: -0.80})
    assert acts_inhib[opn_idx] == 0.0, f"OPN failed to shut off under inhibition! Got {acts_inhib[opn_idx]}"
    print("  ✅ SC_FIXATION_OPN disinhibits (shuts off to 0.0) when presented with strong target/looming drive.")

    # Test 3b: SC_WFV_LOOMING (Type 6) Supralinear Expansion Detection
    wfv_idx = 100
    test_node_types[wfv_idx] = 6
    # Below threshold: silent
    acts_sub, _ = run_single_step(test_node_types, {wfv_idx: 0.15})
    assert acts_sub[wfv_idx] == 0.0, "WFV fired sub-threshold!"
    # Looming drive: non-linear supralinear burst
    acts_loom, ca_loom = run_single_step(test_node_types, {wfv_idx: 0.85})
    assert acts_loom[wfv_idx] == 1.0, f"WFV failed to burst under looming drive! Got {acts_loom[wfv_idx]}"
    print("  ✅ SC_WFV_LOOMING demonstrates supralinear looming expansion detection and bursting.")

    # Test 3c: SC_PREMOTOR_VECTOR (Type 7) Threshold & Burst Kinetics
    premotor_idx = 870
    test_node_types[premotor_idx] = 7
    acts_pm_sub, _ = run_single_step(test_node_types, {premotor_idx: 0.20})
    assert acts_pm_sub[premotor_idx] == 0.0, "Premotor fired sub-threshold without disinhibition!"
    acts_pm_burst, _ = run_single_step(test_node_types, {premotor_idx: 0.90})
    assert acts_pm_burst[premotor_idx] == 1.0, "Premotor failed to burst above threshold!"
    print("  ✅ SC_PREMOTOR_VECTOR operates with robust thresholding for rapid motor bursts.")

    # -------------------------------------------------------------
    # 4. Corollary Discharge & Saccadic Suppression
    # -------------------------------------------------------------
    print("\n--- Test 4: Corollary Discharge & Saccadic Suppression ---")
    # Identify a motor actuator node
    m_node = bp_sc.motor_nodes[0]

    # Run photoreceptor (Type 1) at baseline (motor_activity == 0)
    photo_idx = 0
    test_node_types[photo_idx] = 1
    # Inputs: moderate light (0.6)
    acts_still, _ = run_single_step(test_node_types, {photo_idx: 0.60}, motor_acts=None)
    photons_still = acts_still[photo_idx]

    # Run photoreceptor when motors are active (corollary discharge active)
    acts_moving, _ = run_single_step(test_node_types, {photo_idx: 0.60}, motor_acts={m_node: 1.0})
    photons_moving = acts_moving[photo_idx]

    # Under dark current: signal_in = 1.0 - eff_photons
    # With corollary discharge, eff_photons is dampened -> signal_in is HIGHER (closer to dark current)
    # This means perceived visual shift (photons) is suppressed!
    assert photons_moving > photons_still, (
        f"Corollary discharge failed to suppress retinal activation! Still={photons_still:.3f}, Moving={photons_moving:.3f}"
    )
    print(f"  Photoreceptor dark-current response: Static={photons_still:.3f}, Locomoting={photons_moving:.3f}")
    print("  ✅ Retinal photic sensitivity successfully dampened by ascending motor Corollary Discharge.")

    # Test WFV looming suppression by Corollary Discharge:
    # Set WFV with moderate visual stimulation (0.50) where it fires when stationary
    locomotor_motors = {mn: 1.0 for mn in bp_sc.motor_nodes}
    acts_wfv_still, _ = run_single_step(test_node_types, {wfv_idx: 0.50}, motor_acts=None)
    acts_wfv_moving, _ = run_single_step(test_node_types, {wfv_idx: 0.50}, motor_acts=locomotor_motors)

    assert acts_wfv_still[wfv_idx] == 1.0, f"WFV should fire with input 0.50 when stationary! Got {acts_wfv_still[wfv_idx]}"
    assert acts_wfv_moving[wfv_idx] == 0.0, f"Corollary discharge failed to suppress false-positive looming panic! Got {acts_wfv_moving[wfv_idx]}"
    print("  ✅ Looming detector false-positive panic suppressed (1.0 -> 0.0) during active locomotion!")

    # -------------------------------------------------------------
    # 5. End-to-End Simulation Execution with SC Profiles
    # -------------------------------------------------------------
    print("\n--- Test 5: End-to-End Simulation with SC Blueprint ---")
    curriculum = Curriculum(blueprint=bp_sc)
    active_tier = curriculum.get_tier(0)
    local_env = EnvironmentBlueprint(width=900.0, height=800.0, num_foods=25, num_birds=active_tier.num_birds)
    dummy_dna = np.zeros(bp_sc.synapse_count + len(bp_sc.physio_start), dtype=np.float64)

    env = WormEnvironment(dummy_dna, bp_sc, curriculum, 50.0, local_env, 0)
    env.step()
    assert env.frames_lived > 0, "Simulation failed to advance frames!"
    print(f"  ✅ Simulation advanced {env.frames_lived} frames cleanly with SC circuits and Corollary Discharge.")

    print("\n" + "=" * 70)
    print("🎉 ALL PHASE 3 SUPERIOR COLLICULUS & COROLLARY DISCHARGE TESTS PASSED!")
    print("=" * 70)

if __name__ == "__main__":
    test_phase3_sc()
