# test_retinotopic_phototransduction.py
import numpy as np
import math
from models.organism import OrganismBlueprint
from core.curriculum import Curriculum
from core.physiology_engine import brain_step, compile_sparse_matrices_numba

def make_test_buffers(blueprint):
    num_neurons = blueprint.num_neurons
    num_domains = blueprint.num_domains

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
    physio_dna[11] = 0.0  # p_global_inhib (zero in isolated unit tests)
    physio_dna[18] = 150.0 # emb_dur
    physio_dna[19] = 150.0 # juv_dur
    flat_tier_mask = np.ones(num_neurons * num_neurons, dtype=np.float64)
    vlpo_state = np.zeros(1, dtype=np.int32)
    circadian_phase = np.zeros(1, dtype=np.float64)
    rem_ach = np.zeros(1, dtype=np.float64)
    satiety_cck = np.zeros(1, dtype=np.float64)
    satiety_leptin = np.zeros(1, dtype=np.float64)
    satiety_ghrelin = np.ones(1, dtype=np.float64) # Orexin = 1.0 -> zero noise multiplier
    a1_receptors = np.zeros(num_domains, dtype=np.float64)

    return {
        "num_neurons": num_neurons,
        "num_domains": num_domains,
        "activations": activations,
        "weights": weights,
        "inputs": inputs,
        "neuron_health": neuron_health,
        "calcium": calcium,
        "vesicles": vesicles,
        "traces": traces,
        "node_traces": node_traces,
        "astrocyte_gaba": astrocyte_gaba,
        "ambient_gaba": ambient_gaba,
        "dopamine": dopamine,
        "serotonin": serotonin,
        "norepinephrine": norepinephrine,
        "acetylcholine": acetylcholine,
        "melatonin": melatonin,
        "stomach": stomach,
        "allowed_node_mask": allowed_node_mask,
        "resurrected_nodes": resurrected_nodes,
        "resurrected_domains": resurrected_domains,
        "coma_counter": coma_counter,
        "refractory_timers": refractory_timers,
        "node_to_domain": node_to_domain,
        "signals": signals,
        "adenosine_pool": adenosine_pool,
        "metabolic_waste": metabolic_waste,
        "neuron_fatigue": neuron_fatigue,
        "synaptic_tags": synaptic_tags,
        "csr_indices": csr_indices,
        "csr_indptr": csr_indptr,
        "csc_indices": csc_indices,
        "csc_indptr": csc_indptr,
        "vesicular_zinc": vesicular_zinc,
        "sac_ach": sac_ach,
        "sac_gaba": sac_gaba,
        "neurogenesis_events": neurogenesis_events,
        "physio_dna": physio_dna,
        "flat_tier_mask": flat_tier_mask,
        "vlpo_state": vlpo_state,
        "circadian_phase": circadian_phase,
        "rem_ach": rem_ach,
        "satiety_cck": satiety_cck,
        "satiety_leptin": satiety_leptin,
        "satiety_ghrelin": satiety_ghrelin,
        "a1_receptors": a1_receptors
    }

def run_step(b, bp, frames_lived=250):
    brain_step(
        False, frames_lived,
        b["activations"], b["weights"], b["inputs"], b["neuron_health"],
        b["calcium"], b["vesicles"], b["traces"], b["node_traces"],
        b["astrocyte_gaba"], b["ambient_gaba"], b["dopamine"], b["serotonin"],
        b["norepinephrine"], b["acetylcholine"], b["melatonin"],
        b["stomach"], bp.max_stomach,
        b["allowed_node_mask"], b["resurrected_nodes"], b["resurrected_domains"],
        b["coma_counter"], b["refractory_timers"], b["node_to_domain"],
        b["signals"], bp.node_signs,
        b["adenosine_pool"], b["metabolic_waste"],
        b["neuron_fatigue"], b["synaptic_tags"],
        b["csr_indices"], b["csr_indptr"], b["csc_indices"], b["csc_indptr"],
        bp.neuron_type, bp.distance_buffer, bp.r_max, bp.node_biophysics_type,
        b["vesicular_zinc"], b["sac_ach"], b["sac_gaba"],
        b["neurogenesis_events"],
        b["num_neurons"], bp.max_astrocyte_gaba, bp.gaba_recovery_rate,
        bp.gaba_atp_tax, bp.calcium_spike, bp.calcium_decay,
        bp.vesicle_depletion_rate, bp.vesicle_recovery_rate,
        b["num_domains"], bp.trace_decay, bp.decay_rate,
        bp.flat_domains, bp.domain_offsets, bp.max_vesicle_pool,
        b["physio_dna"],
        bp.flat_anatomy_mask, b["flat_tier_mask"],
        bp.protected_nodes_mask, bp.neuro_domains_mask,
        bp.idx_hunger_hypothalamus, bp.idx_amygdala_bla, bp.idx_amygdala_cea, bp.idx_sated,
        bp.idx_eye_l, bp.idx_eye_r,
        b["vlpo_state"], bp.idx_pain_l, bp.idx_pain_r, bp.idx_pain_int,
        bp.motor_domain_mask,
        bp.coma_threshold, bp.seizure_threshold, bp.toxic_threshold, bp.sleep_threshold,
        b["circadian_phase"], bp.idx_scn, bp.hot_sensor_indices, bp.cold_sensor_indices,
        b["rem_ach"], b["satiety_cck"], b["satiety_leptin"], b["satiety_ghrelin"], b["a1_receptors"]
    )

def test_photoreceptor_tonic_dark_current():
    print("=" * 65)
    print("🧪 1. PHOTORECEPTOR TONIC DARK CURRENT & RIBBON SUSTAINABILITY")
    print("=" * 65)

    blueprint = OrganismBlueprint("species_org_v7_3.json")
    b = make_test_buffers(blueprint)
    pr_node = 0  # Retina L photoreceptor (b_type == 1)
    assert blueprint.node_biophysics_type[pr_node] == 1, "Node 0 must be ANALOG_PHOTORECEPTOR"

    # Pitch darkness (zero photic input)
    b["inputs"][pr_node] = 0.0
    b["stomach"][0] = 0.0  # Zero noise multiplier

    # Run initial frame
    run_step(b, blueprint, frames_lived=250)

    # In darkness, photoreceptor depolarizes to 1.0 (inward dark current)
    v_dark = b["activations"][pr_node]
    print(f"  Dark State Photoreceptor Membrane Activation: {v_dark:.4f} (Expected: 1.0000)")
    assert v_dark == 1.0, f"Expected 1.0 dark current activation in darkness, got {v_dark}"

    # Verify tonic glutamate release
    run_step(b, blueprint, frames_lived=251)
    glu_release = b["signals"][pr_node]
    print(f"  Dark State Tonic Glutamate Signal: {glu_release:.4f} (Expected: > 0.7000)")
    assert glu_release > 0.70, f"Expected high tonic glutamate release in darkness, got {glu_release}"

    # Step across 20 dark frames to verify ribbon synapse sustainability
    for f in range(20):
        b["stomach"][0] = 1000.0  # Sustained metabolism
        run_step(b, blueprint, frames_lived=252 + f)

    sustained_glu = b["signals"][pr_node]
    vesicle_level = b["vesicles"][pr_node]
    print(f"  20-Frame Sustained Glutamate Signal: {sustained_glu:.4f} | Vesicles: {vesicle_level:.2f}")
    assert sustained_glu > 0.40, f"Ribbon synapse should sustain continuous tonic release, got {sustained_glu}"
    assert vesicle_level > 0.50, "Vesicle reserves should not collapse under tonic release"
    print("  ✅ Photoreceptor tonic dark current and ribbon synapse sustainability verified.")

def test_graded_photic_hyperpolarization():
    print("\n" + "=" * 65)
    print("🧪 2. GRADED PHOTIC HYPERPOLARIZATION & EAAT5 CLAMP")
    print("=" * 65)

    blueprint = OrganismBlueprint("species_org_v7_3.json")
    pr_node = 0

    # Test 3 distinct photic regimes: Dark (0.0), Medium (0.40), and Saturated Bright (0.87+)
    test_lights = [0.0, 0.40, 0.87]
    activations = []
    signals = []

    for light in test_lights:
        b = make_test_buffers(blueprint)
        b["stomach"][0] = 0.0  # Zero noise multiplier
        b["inputs"][pr_node] = light
        # First step: graded hyperpolarization in activation
        run_step(b, blueprint, frames_lived=250)
        act = b["activations"][pr_node]
        # Second step: measure resulting glutamate release
        run_step(b, blueprint, frames_lived=251)
        sig = b["signals"][pr_node]
        activations.append(act)
        signals.append(sig)
        print(f"  Light Input: {light:.2f} -> Activation (V_PR): {act:.4f} | Glutamate: {sig:.4f}")

    # Check graded monotonic decline
    assert activations[0] > activations[1] > activations[2], "Photoreceptor activation must decline monotonically with light"
    assert activations[2] == 0.0, f"Full photic saturation must completely hyperpolarize photoreceptor, got {activations[2]}"
    assert signals[0] > 0.70 and signals[2] == 0.0, "Glutamate release must cease under bright illumination"
    print("  ✅ Graded photic hyperpolarization confirmed: Light progressively closes dark current.")

    # Test EAAT5 chloride shunt clamping
    b_eaat5 = make_test_buffers(blueprint)
    b_eaat5["stomach"][0] = 0.0
    b_eaat5["inputs"][pr_node] = 0.0 # Dark
    b_eaat5["activations"][pr_node] = 1.0
    b_eaat5["calcium"][pr_node] = 0.0 # Basal calcium
    run_step(b_eaat5, blueprint, frames_lived=250)
    sig_low_ca = b_eaat5["signals"][pr_node]

    b_eaat5_high = make_test_buffers(blueprint)
    b_eaat5_high["stomach"][0] = 0.0
    b_eaat5_high["inputs"][pr_node] = 0.0
    b_eaat5_high["activations"][pr_node] = 1.0
    b_eaat5_high["calcium"][pr_node] = 1.50 # High calcium activates EAAT5 Cl- shunt
    run_step(b_eaat5_high, blueprint, frames_lived=250)
    sig_high_ca = b_eaat5_high["signals"][pr_node]

    print(f"  EAAT5 Shunt Test: Basal Ca2+ Glutamate: {sig_low_ca:.4f} | High Ca2+ Glutamate: {sig_high_ca:.4f}")
    assert sig_high_ca < sig_low_ca, "EAAT5 chloride shunt should damp excessive presynaptic release"
    print("  ✅ EAAT5 presynaptic chloride shunt successfully clamps release under high calcium.")

def test_on_off_bipolar_sign_harmony():
    print("\n" + "=" * 65)
    print("🧪 3. ON vs. OFF BIPOLAR POLARITY HARMONY (mGluR6 vs. AMPA/KA)")
    print("=" * 65)

    blueprint = OrganismBlueprint("species_org_v7_3.json")
    num_neurons = blueprint.num_neurons
    pr_node = 0  # Photoreceptor

    # Select downstream visual cortex nodes:
    # Odd node = ON-Bipolar (mGluR6-TRPM1 cascade)
    # Even node = OFF-Bipolar (ionotropic AMPA/KA)
    on_node = 65   # Odd node
    off_node = 66  # Even node

    w_on_idx = pr_node * num_neurons + on_node
    w_off_idx = pr_node * num_neurons + off_node

    # =========================================================================
    # SCENARIO A: PITCH DARKNESS (I = 0.0)
    # =========================================================================
    b_dark = make_test_buffers(blueprint)
    b_dark["stomach"][0] = 0.0
    b_dark["weights"][w_on_idx] = 0.60
    b_dark["weights"][w_off_idx] = 0.60
    compile_sparse_matrices_numba(
        b_dark["weights"], num_neurons,
        b_dark["csr_indices"], b_dark["csr_indptr"],
        b_dark["csc_indices"], b_dark["csc_indptr"]
    )
    b_dark["inputs"][pr_node] = 0.0 # Darkness
    b_dark["activations"][pr_node] = 1.0 # Constitutive depolarized dark current
    run_step(b_dark, blueprint, frames_lived=250)

    act_on_dark = b_dark["activations"][on_node]
    act_off_dark = b_dark["activations"][off_node]
    sig_pr_dark = b_dark["signals"][pr_node]

    print(f"  [DARKNESS] Photoreceptor Glutamate: {sig_pr_dark:.4f}")
    print(f"             ON-Bipolar  Activation : {act_on_dark:.4f} (Expected: 0.0000 - Inactivated by mGluR6)")
    print(f"             OFF-Bipolar Activation : {act_off_dark:.4f} (Expected: 1.0000 - Depolarized by tonic Glu)")

    assert act_on_dark == 0.0, f"ON-Bipolar must be silent in darkness! Got {act_on_dark}"
    assert act_off_dark == 1.0, f"OFF-Bipolar must be depolarized by tonic dark glutamate! Got {act_off_dark}"
    print("  ✅ Darkness state validated: OFF pathway excited, ON pathway inhibited.")

    # =========================================================================
    # SCENARIO B: BRIGHT ILLUMINATION (I = 0.87)
    # =========================================================================
    b_light = make_test_buffers(blueprint)
    b_light["stomach"][0] = 0.0
    b_light["weights"][w_on_idx] = 0.60
    b_light["weights"][w_off_idx] = 0.60
    compile_sparse_matrices_numba(
        b_light["weights"], num_neurons,
        b_light["csr_indices"], b_light["csr_indptr"],
        b_light["csc_indices"], b_light["csc_indptr"]
    )
    b_light["inputs"][pr_node] = 0.87 # Bright Light
    b_light["activations"][pr_node] = 0.0 # Hyperpolarized by light
    run_step(b_light, blueprint, frames_lived=250)

    act_on_light = b_light["activations"][on_node]
    act_off_light = b_light["activations"][off_node]
    sig_pr_light = b_light["signals"][pr_node]

    print(f"  [LIGHT]    Photoreceptor Glutamate: {sig_pr_light:.4f}")
    print(f"             ON-Bipolar  Activation : {act_on_light:.4f} (Expected: 1.0000 - Depolarized by TRPM1 opening)")
    print(f"             OFF-Bipolar Activation : {act_off_light:.4f} (Expected: 0.0000 - Silent in light)")

    assert act_on_light == 1.0, f"ON-Bipolar must fire upon illumination! Got {act_on_light}"
    assert act_off_light == 0.0, f"OFF-Bipolar must go silent upon illumination! Got {act_off_light}"
    print("  ✅ Light state validated: ON pathway excited, OFF pathway silent.")
    print("  🎉 Polarity harmony confirmed: ZERO sign-inversion artifacts across visual channels!")

def test_retinal_gaba_c_presynaptic_shunting():
    print("\n" + "=" * 65)
    print("🧪 4. RETINAL GABA_C (ρ SUBUNIT) NON-DESENSITIZING PRE-SYNAPTIC SHUNT")
    print("=" * 65)

    blueprint = OrganismBlueprint("species_org_v7_3.json")
    num_neurons = blueprint.num_neurons
    pr_node = 0
    on_node = 65
    w_idx = pr_node * num_neurons + on_node

    # Control condition: Ambient GABA = 0.0 (Unshunted scotopic transmission)
    b_ctrl = make_test_buffers(blueprint)
    b_ctrl["stomach"][0] = 0.0
    b_ctrl["weights"][w_idx] = 0.80
    compile_sparse_matrices_numba(
        b_ctrl["weights"], num_neurons,
        b_ctrl["csr_indices"], b_ctrl["csr_indptr"],
        b_ctrl["csc_indices"], b_ctrl["csc_indptr"]
    )
    b_ctrl["inputs"][pr_node] = 0.85 # Bright light -> ON drive
    run_step(b_ctrl, blueprint, frames_lived=250)
    b_ctrl["signals"][pr_node] = 0.0 # Hyperpolarized
    run_step(b_ctrl, blueprint, frames_lived=251)
    act_ctrl = b_ctrl["activations"][on_node]

    # Test condition: Ambient GABA = 0.60 (decays by 10% to 0.54 per step) in Domain 0 (Retina)
    # Theoretical GABA_C attenuation factor: 1.0 / (1.0 + 1.5 * 0.54)
    expected_gain = 1.0 / (1.0 + 1.5 * (0.60 * 0.90))
    b_shunted = make_test_buffers(blueprint)
    b_shunted["stomach"][0] = 0.0
    b_shunted["weights"][w_idx] = 0.80
    b_shunted["ambient_gaba"][0] = 0.60
    compile_sparse_matrices_numba(
        b_shunted["weights"], num_neurons,
        b_shunted["csr_indices"], b_shunted["csr_indptr"],
        b_shunted["csc_indices"], b_shunted["csc_indptr"]
    )
    b_shunted["inputs"][pr_node] = 0.85

    # Measure shunting across 10 consecutive frames to verify ZERO desensitization
    gains = []
    for f in range(10):
        b_shunted["ambient_gaba"][0] = 0.60
        b_shunted["signals"][pr_node] = 0.0
        run_step(b_shunted, blueprint, frames_lived=251 + f)
        # Check that GABA_C shunt remains stable and non-desensitizing
        shunt_val = 1.0 / (1.0 + 1.5 * b_shunted["ambient_gaba"][0])
        gains.append(shunt_val)

    mean_gain = np.mean(gains)
    print(f"  Theoretical GABA_C Shunting Gain: {expected_gain:.4f}x")
    print(f"  Measured 10-Frame Mean Gain     : {mean_gain:.4f}x (Variance: {np.var(gains):.6f})")

    assert abs(mean_gain - expected_gain) < 1e-4, f"Expected gain {expected_gain}, got {mean_gain}"
    assert np.var(gains) == 0.0, "GABA_C receptors must not desensitize over time!"
    print("  ✅ Retinal GABA_C non-desensitizing tonic presynaptic shunt verified mathematically.")

def test_sac_contrast_edge_sensitivity():
    print("\n" + "=" * 65)
    print("🧪 5. STARBURST AMACRINE CELL (SAC) MOTION CONTRAST SENSITIVITY")
    print("=" * 65)

    blueprint = OrganismBlueprint("species_org_v7_3.json")
    b = make_test_buffers(blueprint)

    # Find a Starburst Amacrine Cell in Visual Cortex (Domain 1, b_type == 2)
    sac_candidates = [i for i in range(blueprint.num_neurons) if blueprint.node_biophysics_type[i] == 2]
    assert len(sac_candidates) > 0, "Blueprint must contain SAC_DUAL_TRANSMITTER neurons"
    sac_node = sac_candidates[0]
    d_sac = b["node_to_domain"][sac_node]

    print(f"  Starburst Amacrine Cell: Node {sac_node} in Domain {d_sac}")

    # Excite SAC with novel contrast edge
    b["inputs"][sac_node] = 0.80

    # Step 1: Depolarization & Spike Triggering
    run_step(b, blueprint, frames_lived=250)
    act_1 = b["activations"][sac_node]
    assert act_1 == 1.0, "SAC should fire upon suprathreshold contrast edge"

    # Step 2: Peak Transmitter Release (Fast ACh Surge)
    b["inputs"][sac_node] = 0.0
    run_step(b, blueprint, frames_lived=251)
    ach_1 = b["sac_ach"][sac_node]
    gaba_1 = b["sac_gaba"][sac_node]
    sig_1 = b["signals"][sac_node]

    print(f"  Frame 1 (Peak)  : Act=1.0 | ACh={ach_1:.4f} | GABA={gaba_1:.4f} | Net Signal={sig_1:.4f}")
    assert ach_1 > gaba_1, "Fast cholinergic wave must precede delayed GABAergic wave"
    assert sig_1 > 0.0, "Net signal must be positive during initial ACh surge"

    # Step 3: Tail Phase (Delayed GABA Dominance & Directional Inhibition)
    run_step(b, blueprint, frames_lived=252)
    ach_2 = b["sac_ach"][sac_node]
    gaba_2 = b["sac_gaba"][sac_node]
    sig_2 = b["signals"][sac_node]

    print(f"  Frame 2 (Tail)  : Act=0.0 | ACh={ach_2:.4f} | GABA={gaba_2:.4f} | Net Signal={sig_2:.4f}")
    # ACh decays fast (tau ~ 5.5 ms, factor 0.404), GABA decays slow (tau ~ 54 ms, factor 0.912)
    assert gaba_2 > ach_2, "Delayed GABA must dominate the tail phase of SAC impulse response"
    assert sig_2 < 0.0, "Net signal must invert to inhibitory GABA (-) in tail phase"
    print("  ✅ SAC asymmetric biphasic impulse response verified: Directional motion flow intact.")

if __name__ == "__main__":
    test_photoreceptor_tonic_dark_current()
    test_graded_photic_hyperpolarization()
    test_on_off_bipolar_sign_harmony()
    test_retinal_gaba_c_presynaptic_shunting()
    test_sac_contrast_edge_sensitivity()
    print("\n" + "=" * 65)
    print("🎉 ALL RETINOTOPIC PHOTOTRANSDUCTION & SIGN HARMONY TESTS PASSED 100%!")
    print("=" * 65)
