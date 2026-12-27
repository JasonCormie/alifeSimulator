import numpy as np
from models.organism import OrganismBlueprint
from core.curriculum import Curriculum
from models.environment import EnvironmentBlueprint
from systems.simulator import WormEnvironment
from core.physiology_engine import brain_step


def _make_env(species_file="species_org_v11.json", tier_idx=5):
    bp = OrganismBlueprint(species_file)
    cm = Curriculum(blueprint=bp)
    env_bp = EnvironmentBlueprint()
    dna = np.concatenate([
        np.random.uniform(0.1, 0.5, bp.synapse_count),
        bp.physio_start.copy()
    ])
    worm = WormEnvironment(dna, bp, cm, 1000.0, env_bp, curriculum_tier=tier_idx)
    return bp, cm, worm


def _call_brain_step(worm, frames_lived=2000):
    bp = worm.blueprint
    return brain_step(
        frames_lived,
        worm.activations, worm.weights, worm.inputs, worm.neuron_health,
        worm.calcium, worm.vesicles, worm.node_traces,
        worm.astrocyte_gaba, worm.ambient_gaba, worm.dopamine, worm.serotonin,
        worm.norepinephrine, worm.acetylcholine, worm.melatonin,
        worm.stomach, worm.max_stomach,
        worm.allowed_node_mask, worm.resurrected_nodes, worm.resurrected_domains, worm.coma_counter,
        worm.refractory_timers, worm.node_to_domain,
        worm.signals, bp.node_signs,
        worm.adenosine_pool, worm.metabolic_waste,
        worm.neuron_fatigue, worm.synaptic_tags,
        worm.csr_indices, worm.csr_indptr, worm.csc_indices, worm.csc_indptr,
        bp.neuron_type, bp.distance_buffer, bp.r_max,
        bp.node_biophysics_type,
        worm.vesicular_zinc,
        worm.sac_ach, worm.sac_gaba,
        bp.num_neurons, worm.max_astrocyte_gaba, bp.gaba_recovery_rate,
        bp.gaba_atp_tax, bp.calcium_spike, bp.calcium_decay,
        bp.vesicle_depletion_rate, bp.vesicle_recovery_rate,
        worm.num_domains, bp.trace_decay, bp.decay_rate,
        bp.flat_domains, bp.domain_offsets, worm.max_vesicle_pool,
        worm.physio_dna,
        bp.flat_anatomy_mask, worm.flat_tier_mask,
        bp.protected_nodes_mask, bp.neuro_domains_mask,
        bp.idx_hunger_hypothalamus, bp.idx_amygdala_cea, bp.idx_sated,
        bp.idx_eye_l, bp.idx_eye_r,
        worm.vlpo_state, bp.idx_pain_l, bp.idx_pain_r, bp.idx_pain_int,
        bp.motor_domain_mask,
        bp.coma_threshold, bp.toxic_threshold, bp.sleep_threshold,
        worm.circadian_phase, bp.idx_scn, bp.hot_sensor_indices, bp.cold_sensor_indices,
        worm.rem_ach, worm.satiety_cck, worm.satiety_leptin, worm.satiety_ghrelin, worm.a1_receptors,
        bp.fear_domains_mask,
        worm.nitric_oxide,
        bp.idx_stomach_cramp,
        bp.visual_domains_mask,
        bp.abgc_domains_mask,
        bp.dg_domains_mask,
        worm.idx_bite,
        worm.ecb_2ag,
        worm.domain_ip3,
        worm.domain_lactate,
        bp.idx_lhb_lateral,
        bp.idx_lhb_medial,
        worm.lhb_state,
        worm.domain_potassium
    )


def test_1_anatomy_bbb_curriculum_and_genes():
    print("=================================================================")
    print("🧪 1. ANATOMY, TYPE 9 BIOPHYSICS, BBB ISOLATION & CURRICULUM TIERS")
    print("=================================================================")
    for sp_file in ["species_org_v11.json", "species_org_v11.json", "species_org_v11.json", "species_org_v11.json"]:
        bp = OrganismBlueprint(sp_file)
        assert bp.idx_lhb_lateral >= 0, f"{sp_file} missing LHB_LATERAL"
        assert bp.idx_lhb_medial >= 0, f"{sp_file} missing LHB_MEDIAL"
        assert bp.idx_lhb_lateral != bp.idx_lhb_medial
        assert bp.node_biophysics_type[bp.idx_lhb_lateral] == 9, f"{sp_file} LHB_LATERAL not Type 9"
        assert bp.node_biophysics_type[bp.idx_lhb_medial] == 9, f"{sp_file} LHB_MEDIAL not Type 9"
        assert bp.node_signs[bp.idx_lhb_lateral] == 1.0, "LHB_LATERAL must be VGLUT2+ excitatory (+1.0)"
        assert bp.node_signs[bp.idx_lhb_medial] == 1.0, "LHB_MEDIAL must be VGLUT2+ excitatory (+1.0)"
        assert bp.neuron_type[bp.idx_lhb_lateral] == 1, "LHB_LATERAL must be long-range white matter (1)"
        assert bp.neuron_type[bp.idx_lhb_medial] == 1, "LHB_MEDIAL must be long-range white matter (1)"

        # Rule 12 BBB checks: unidirectional LHbM -> LHbL, motor isolation, visual isolation
        anat_2d = bp.flat_anatomy_mask.reshape(bp.num_neurons, bp.num_neurons)
        assert anat_2d[bp.idx_lhb_medial, bp.idx_lhb_lateral] == 1.0, "LHbM -> LHbL must be allowed"
        assert anat_2d[bp.idx_lhb_lateral, bp.idx_lhb_medial] == 0.0, "LHbL -> LHbM reverse projection must be blocked"
        for m in bp.motor_nodes:
            assert anat_2d[bp.idx_lhb_lateral, m] == 0.0
            assert anat_2d[bp.idx_lhb_medial, m] == 0.0
            assert anat_2d[m, bp.idx_lhb_lateral] == 0.0
            assert anat_2d[m, bp.idx_lhb_medial] == 0.0

    bp10 = OrganismBlueprint("species_org_v11.json")
    assert len(bp10.physio_start) >= 24, f"Expected >= 24 physio genes, got {len(bp10.physio_start)}"
    assert np.isclose(bp10.physio_start[22], 0.75), "Gene 22 (LHb Omission Gain) start should be 0.75"
    assert np.isclose(bp10.physio_start[23], 1.00), "Gene 23 (RMTg GABA Brake) start should be 1.00"
    labels = bp10.get_physio_labels()
    assert len(labels) == len(bp10.physio_start)
    assert "LHb Omission Gain" in labels[22]
    assert "RMTg GABA Brake" in labels[23]

    cm = Curriculum(blueprint=bp10)
    unlocked_t3 = set(cm.get_all_unlocked_nodes_up_to(3))
    unlocked_t4 = set(cm.get_all_unlocked_nodes_up_to(4))
    unlocked_t5 = set(cm.get_all_unlocked_nodes_up_to(5))
    assert (bp10.idx_lhb_lateral not in unlocked_t3) and (bp10.idx_lhb_medial not in unlocked_t3), "LHb should be locked in Tier 3"
    assert (bp10.idx_lhb_lateral in unlocked_t4) and (bp10.idx_lhb_medial not in unlocked_t4), "Tier 4 should unlock LHB_LATERAL only"
    assert (bp10.idx_lhb_lateral in unlocked_t5) and (bp10.idx_lhb_medial in unlocked_t5), "Tier 5 should unlock both LHB_LATERAL and LHB_MEDIAL"
    print("  [PASS] All species blueprints, BBB Rule 12, Genes 22-23, and Curriculum Tiers 4-5 verified.")


def test_2_tvscc_rebound_bursting_and_kir41_potassium_coupling():
    print("\n=================================================================")
    print("🧪 2. TYPE 9 T-VSCC + NMDAR REBOUND BURSTING & KIR4.1 [K+]o COUPLING")
    print("=================================================================")
    bp, cm, worm = _make_env("species_org_v11.json", tier_idx=5)
    lat = bp.idx_lhb_lateral
    d_lat = worm.node_to_domain[lat]

    # Set dark circadian phase so retinohabenular light suppression does not interfere
    worm.circadian_phase[0] = np.pi * 1.5  # midnight (current_light = 0.0)

    # A. Normal [K+]o = 4.0 mM and low h_T priming (0.10): subthreshold input (0.12) does not fire
    worm.domain_potassium[d_lat] = 4.0
    worm.lhb_state[4] = 0.10
    worm.activations.fill(0.0)
    worm.inputs.fill(0.0)
    worm.inputs[lat] = 0.12
    _call_brain_step(worm, frames_lived=2000)
    act_unprimed = worm.activations[lat]

    # B. Hyperpolarize via astrocytic Kir4.1 [K+]o drop (2.8 mM) + inhibitory input for 5 frames to de-inactivate T-VSCC
    worm.domain_potassium[d_lat] = 2.8
    for f in range(5):
        worm.inputs.fill(0.0)
        worm.inputs[lat] = -0.50
        _call_brain_step(worm, frames_lived=2001 + f)

    primed_ht = worm.lhb_state[4]
    assert primed_ht > 0.55, f"Expected T-VSCC h_T priming > 0.55 after hyperpolarization, got {primed_ht:.3f}"

    # Release inhibition with the exact same modest input (0.12) -> rebound T-VSCC + NMDAR burst!
    worm.refractory_timers[lat] = 0
    worm.inputs.fill(0.0)
    worm.inputs[lat] = 0.12
    _call_brain_step(worm, frames_lived=2010)
    act_rebound = worm.activations[lat]

    # Step once more to verify Section 2 calcium & VGLUT2+ facilitated signal release
    _call_brain_step(worm, frames_lived=2011)
    assert act_unprimed == 0.0 and act_rebound == 1.0, (
        f"Expected unprimed=0.0 and rebound=1.0, got unprimed={act_unprimed}, rebound={act_rebound}"
    )
    assert worm.calcium[lat] > 0.50, f"Expected elevated rebound burst calcium > 0.50, got {worm.calcium[lat]:.3f}"

    # Verify immunity to local INTERO ambient_gaba (LHb lacks local GABAergic interneurons)
    worm.ambient_gaba[d_lat] = 5.0
    worm.refractory_timers[lat] = 0
    worm.inputs.fill(0.0)
    worm.inputs[lat] = 0.35
    _call_brain_step(worm, frames_lived=2015)
    assert worm.activations[lat] == 1.0, "LHb must not be silenced by local domain ambient_gaba"
    print(f"  [PASS] T-VSCC h_T primed to {primed_ht:.3f}, rebound burst fired (Ca2+={worm.calcium[lat]:.3f}), local GABA immunity verified.")


def test_3_omission_learning_rmtg_dopamine_pause_and_ecb_ltd():
    print("\n=================================================================")
    print("🧪 3. ACTIVE OMISSION RPE -> RMTg DOPAMINE PAUSE -> SECTION 4 eCB-LTD")
    print("=================================================================")
    bp, cm, worm = _make_env("species_org_v11.json", tier_idx=5)
    lat = bp.idx_lhb_lateral

    # Set up a tagged active synapse (i -> j) with elevated 2-AG and high initial dopamine (0.65)
    pre_i, post_j = 10, 11
    worm.allowed_node_mask[pre_i] = True
    worm.allowed_node_mask[post_j] = True
    w_idx = pre_i * bp.num_neurons + post_j
    worm.weights[w_idx] = 0.80
    worm.compile_sparse_matrices()
    worm.synaptic_tags[w_idx] = 0.85
    worm.node_traces[pre_i] = 0.90
    worm.ecb_2ag[post_j] = 0.65
    worm.dopamine.fill(0.65)

    # Set high reward expectation (v_expect = 0.85) and active jaw bite attempt WITHOUT meal reward
    worm.lhb_state[0] = 0.85
    worm.lhb_state[4] = 0.80
    worm.satiety_cck[0] = 0.0
    worm.activations.fill(0.0)
    worm.inputs.fill(0.0)
    worm.activations[worm.idx_bite] = 1.0
    worm.physio_dna[22] = 1.50  # High Gene 22: LHb Omission Gain
    worm.physio_dna[23] = 1.80  # High Gene 23: RMTg GABA Brake

    w_before = worm.weights[w_idx]
    da_before = worm.dopamine[worm.node_to_domain[post_j]]

    _call_brain_step(worm, frames_lived=2500)

    da_after = worm.dopamine[worm.node_to_domain[post_j]]
    w_after = worm.weights[w_idx]

    assert worm.inputs[lat] > 0.80, f"Expected strong omission drive onto LHB_LATERAL, got {worm.inputs[lat]:.3f}"
    assert da_after < 0.15, f"Expected RMTg brake to pause dopamine below 0.20 (from {da_before:.2f}), got {da_after:.3f}"
    assert w_after < w_before, f"Expected Section 4 eCB-LTD weight depression when RMTg paused dopamine, {w_before:.4f} -> {w_after:.4f}"
    print(f"  [PASS] Omission burst={worm.inputs[lat]:.3f} paused DA ({da_before:.2f} -> {da_after:.3f}) and triggered eCB-LTD ({w_before:.4f} -> {w_after:.4f}).")


def test_4_vta_reward_suppression_and_avoidance_relief():
    print("\n=================================================================")
    print("🧪 4. VTA -> LHb REWARD SUPPRESSION & ACTIVE AVOIDANCE RELIEF PULSE")
    print("=================================================================")
    bp, cm, worm = _make_env("species_org_v11.json", tier_idx=5)
    lat = bp.idx_lhb_lateral
    med = bp.idx_lhb_medial

    # A. VTA -> LHb Reward Suppression when CCK / SATED is elevated
    worm.satiety_cck[0] = 0.60
    worm.lhb_state[0] = 0.80
    worm.activations[lat] = 1.0
    worm.activations[med] = 1.0
    worm.inputs[lat] = 0.50
    worm.inputs[med] = 0.50
    _call_brain_step(worm, frames_lived=2600)

    assert worm.inputs[lat] < 0.0 and worm.inputs[med] < 0.0, "Reward must hyperpolarize LHbL and LHbM"
    assert worm.lhb_state[0] < 0.35, "Reward fulfillment must clear v_expect"

    # B. Active Avoidance Relief Signal when high threat expectation (t_expect = 0.70) is evaded with high agency
    worm.satiety_cck[0] = 0.0
    worm.dopamine.fill(0.20)
    worm.lhb_state[1] = 0.70  # High threat expectation
    worm.lhb_state[2] = 0.80  # High motor agency
    worm.inputs.fill(0.0)     # Zero pain / zero CeA input (successful evasion!)
    da_pre_relief = float(np.mean(worm.dopamine))

    _call_brain_step(worm, frames_lived=2610)
    da_post_relief = float(np.mean(worm.dopamine))

    assert worm.inputs[lat] <= -0.45, f"Expected avoidance relief to inhibit LHbL <= -0.45, got {worm.inputs[lat]:.3f}"
    assert da_post_relief > da_pre_relief + 0.10, (
        f"Expected positive safety relief dopamine pulse, got {da_pre_relief:.3f} -> {da_post_relief:.3f}"
    )
    print(f"  [PASS] VTA reward inhibition and Active Avoidance safety DA pulse ({da_pre_relief:.3f} -> {da_post_relief:.3f}) verified.")


def test_5_stressor_controllability_drn_serotonin_and_chronic_clamp():
    print("\n=================================================================")
    print("🧪 5. STRESSOR CONTROLLABILITY (LHbM -> DRN 5-HT) & CHRONIC CLAMP")
    print("=================================================================")
    # Compare Controllable/Escapable Stress (agency = 0.95) vs Inescapable Stress (agency = 0.0)
    _, _, worm_ctrl = _make_env("species_org_v11.json", tier_idx=5)
    _, _, worm_inesc = _make_env("species_org_v11.json", tier_idx=5)

    med = worm_ctrl.blueprint.idx_lhb_medial
    d_med = worm_ctrl.node_to_domain[med]

    worm_ctrl.lhb_state[2] = 0.95   # High agency (escapable)
    worm_inesc.lhb_state[2] = 0.00  # Zero agency (inescapable)

    for step_i in range(25):
        worm_ctrl.inputs.fill(0.0)
        worm_inesc.inputs.fill(0.0)
        worm_ctrl.inputs[med] = 1.2
        worm_inesc.inputs[med] = 1.2
        _call_brain_step(worm_ctrl, frames_lived=3000 + step_i)
        _call_brain_step(worm_inesc, frames_lived=3000 + step_i)

    ser_ctrl = float(np.mean(worm_ctrl.serotonin))
    ser_inesc = float(np.mean(worm_inesc.serotonin))
    load_ctrl = worm_ctrl.lhb_state[3]
    load_inesc = worm_inesc.lhb_state[3]
    k_ctrl = worm_ctrl.domain_potassium[d_med]
    k_inesc = worm_inesc.domain_potassium[d_med]

    assert ser_inesc > ser_ctrl * 1.25, (
        f"Inescapable stress should drive larger DRN 5-HT surge than controllable stress ({ser_inesc:.3f} vs {ser_ctrl:.3f})"
    )
    assert load_inesc > load_ctrl * 2.0, (
        f"Inescapable stress should accumulate higher chronic LHb burst load ({load_inesc:.3f} vs {load_ctrl:.3f})"
    )
    assert k_inesc < k_ctrl, (
        f"Inescapable stress should trigger astrocytic Kir4.1 [K+]o drop ({k_inesc:.3f} mM vs {k_ctrl:.3f} mM)"
    )
    print(f"  [PASS] Controllable vs Inescapable: 5-HT ({ser_ctrl:.2f} vs {ser_inesc:.2f}), Chronic Load ({load_ctrl:.2f} vs {load_inesc:.2f}), [K+]o ({k_ctrl:.2f} vs {k_inesc:.2f} mM).")


def test_6_retinohabenular_light_suppression_and_full_simulation():
    print("\n=================================================================")
    print("🧪 6. RETINOHABENULAR PHOTIC RESILIENCE & FULL SIMULATOR INTEGRATION")
    print("=================================================================")
    bp, cm, worm = _make_env("species_org_v11.json", tier_idx=5)
    worm.lhb_state[3] = 1.0  # Start with high chronic LHb load

    # Bright daylight (circadian_phase = pi/2 -> current_light = 1.0)
    worm.circadian_phase[0] = np.pi * 0.5
    worm.inputs.fill(0.0)
    _call_brain_step(worm, frames_lived=3500)
    load_after_light = worm.lhb_state[3]
    assert load_after_light < 1.0, f"Bright daylight should accelerate recovery of chronic LHb load, got {load_after_light:.4f}"

    # Run full WormEnvironment step() and step_amortized()
    for _ in range(15):
        is_dead, _, _, _ = worm.step(fast_mode=True)
        if is_dead:
            break
    worm.reset()
    res = worm.evaluate_life(max_frames=30)
    assert res is not None
    worm.lhb_state[0] = 0.85
    worm.reset()
    assert worm.lhb_state[0] == 0.0 and np.isclose(worm.lhb_state[4], 0.25), "reset() must restore lhb_state"
    print(f"  [PASS] Retinohabenular daylight recovery, reset(), and full WormEnvironment step/evaluate_life verified.")


def test_7_no_post_meal_or_relief_rebound_and_bilateral_v11_parity():
    print("\n=================================================================")
    print("🧪 7. NO POST-MEAL/RELIEF REBOUND BURST & BILATERAL V11 PARITY")
    print("=================================================================")
    bp, cm, worm = _make_env("species_org_v11.json", tier_idx=5)
    lat_l = bp.idx_lhb_lateral
    lat_r = bp.idx_lhb_lateral_r
    med_l = bp.idx_lhb_medial
    med_r = bp.idx_lhb_medial_r
    assert lat_r >= 0 and med_r >= 0 and lat_r != lat_l and med_r != med_l

    def _call_v11(w, frame_idx):
        return brain_step(
            frame_idx,
            w.activations, w.weights, w.inputs, w.neuron_health,
            w.calcium, w.vesicles, w.node_traces,
            w.astrocyte_gaba, w.ambient_gaba, w.dopamine, w.serotonin,
            w.norepinephrine, w.acetylcholine, w.melatonin,
            w.stomach, w.max_stomach,
            w.allowed_node_mask, w.resurrected_nodes, w.resurrected_domains, w.coma_counter,
            w.refractory_timers, w.node_to_domain,
            w.signals, bp.node_signs,
            w.adenosine_pool, w.metabolic_waste,
            w.neuron_fatigue, w.synaptic_tags,
            w.csr_indices, w.csr_indptr, w.csc_indices, w.csc_indptr,
            bp.neuron_type, bp.distance_buffer, bp.r_max,
            bp.node_biophysics_type,
            w.vesicular_zinc,
            w.sac_ach, w.sac_gaba,
            bp.num_neurons, w.max_astrocyte_gaba, bp.gaba_recovery_rate,
            bp.gaba_atp_tax, bp.calcium_spike, bp.calcium_decay,
            bp.vesicle_depletion_rate, bp.vesicle_recovery_rate,
            w.num_domains, bp.trace_decay, bp.decay_rate,
            bp.flat_domains, bp.domain_offsets, w.max_vesicle_pool,
            w.physio_dna,
            bp.flat_anatomy_mask, w.flat_tier_mask,
            bp.protected_nodes_mask, bp.neuro_domains_mask,
            bp.idx_hunger_hypothalamus, bp.idx_amygdala_cea, bp.idx_sated,
            bp.idx_eye_l, bp.idx_eye_r,
            w.vlpo_state, bp.idx_pain_l, bp.idx_pain_r, bp.idx_pain_int,
            bp.motor_domain_mask,
            bp.coma_threshold, bp.toxic_threshold, bp.sleep_threshold,
            w.circadian_phase, bp.idx_scn, bp.hot_sensor_indices, bp.cold_sensor_indices,
            w.rem_ach, w.satiety_cck, w.satiety_leptin, w.satiety_ghrelin, w.a1_receptors,
            bp.fear_domains_mask,
            w.nitric_oxide,
            bp.idx_stomach_cramp,
            bp.visual_domains_mask,
            bp.abgc_domains_mask,
            bp.dg_domains_mask,
            w.idx_bite,
            w.ecb_2ag,
            w.domain_ip3,
            w.domain_lactate,
            bp.idx_lhb_lateral,
            bp.idx_lhb_medial,
            w.lhb_state,
            w.domain_potassium,
            bp.idx_amygdala_bla,
            w.domain_d_serine,
            w.domain_glycine,
            w.cb_state,
            bp.idx_io_climbing_l,
            bp.idx_io_climbing_r,
            bp.idx_vestib_proprio_l,
            bp.idx_vestib_proprio_r,
            bp.aldoc_domains_mask,
            bp.cerebellar_domains_mask,
            w.oxytocin,
            w.oxt_metabolite,
            bp.idx_oxytocin_pvn,
            bp.idx_smell_bots_l,
            bp.idx_smell_bots_r,
            bp.idx_touch_l,
            bp.idx_touch_r,
            w.iprgc_melanopsin,
            0.5,
            w.lc_state,
            w.cx43_state,
            w.dopegal,
            bp.node_hemisphere,
            bp.domain_hemisphere,
            w.signal_history,
            bp.splenial_seam_mask,
            bp.tau_callosum,
            bp.tau_callosum_fast,
            w.gaba_b_clamp,
            bp.idx_amygdala_bla_r,
            bp.idx_amygdala_cea_r,
            bp.idx_lhb_lateral_r,
            bp.idx_lhb_medial_r,
            bp.spinal_domain_mask,
            w.rng_state
        )

    # A. Post-meal CCK reward suppression must NOT charge h_T or crash dopamine on release
    worm.weights.fill(0.0)
    worm.circadian_phase[0] = np.pi * 1.5
    worm.domain_potassium[:] = 4.0
    worm.dopamine.fill(0.45)
    worm.satiety_cck[0] = 0.65
    worm.lhb_state[4] = 0.25
    for f in range(8):
        worm.inputs.fill(0.0)
        worm.dopamine.fill(0.45)
        _call_v11(worm, 2000 + f)
        assert worm.inputs[lat_l] <= -0.60 and worm.inputs[lat_r] <= -0.60, "Both L/R LHbL must receive reward suppression"
        assert worm.inputs[med_l] <= -0.45 and worm.inputs[med_r] <= -0.45, "Both L/R LHbM must receive reward suppression"

    assert worm.lhb_state[4] <= 0.30, f"Post-meal VTA inhibition must NOT prime rebound h_T, got {worm.lhb_state[4]:.3f}"
    worm.satiety_cck[0] = 0.0
    worm.inputs.fill(0.0)
    worm.dopamine.fill(0.45)
    for f in range(10):
        _call_v11(worm, 2010 + f)
    assert float(np.mean(worm.dopamine)) > 0.25, (
        f"Post-meal release must NOT rebound-crash dopamine (got mean DA={float(np.mean(worm.dopamine)):.4f})"
    )

    # B. Active avoidance relief must also relax h_T symmetrically across L/R
    worm.reset()
    worm.weights.fill(0.0)
    worm.lhb_state[1] = 0.75
    worm.lhb_state[2] = 0.85
    worm.lhb_state[4] = 0.25
    worm.dopamine.fill(0.30)
    worm.inputs.fill(0.0)
    _call_v11(worm, 2100)
    assert worm.inputs[lat_l] <= -0.45 and worm.inputs[lat_r] <= -0.45
    assert worm.lhb_state[4] <= 0.30, f"Avoidance relief must NOT prime rebound h_T, got {worm.lhb_state[4]:.3f}"

    # C. Right-hemisphere LHB_LATERAL_R omission + RMTg DA pause parity
    worm.reset()
    worm.weights.fill(0.0)
    worm.allowed_node_mask[lat_l] = False
    worm.allowed_node_mask[lat_r] = True
    worm.lhb_state[0] = 0.85
    worm.activations[bp.idx_bite] = 1.0
    worm.dopamine.fill(0.65)
    worm.physio_dna[22] = 1.50
    worm.physio_dna[23] = 1.50
    worm.inputs.fill(0.0)
    _call_v11(worm, 2200)
    assert worm.inputs[lat_r] > 0.80, f"Right LHB_LATERAL_R must receive omission drive, got {worm.inputs[lat_r]:.3f}"
    assert float(np.mean(worm.dopamine)) < 0.20, f"Right LHB_LATERAL_R must trigger RMTg DA pause, got {float(np.mean(worm.dopamine)):.3f}"
    print("  [PASS] Zero post-meal/relief rebound DA wipeout & full bilateral v11 L/R LHb parity verified.")


def test_8_avoidance_relief_requires_threat_subsidence():
    from core.genetics import generate_dna
    print("\n=================================================================")
    print("🧪 8. AVOIDANCE RELIEF SUBSIDENCE GATE (lhb_state[6] threat cue)")
    print("=================================================================")
    bp = OrganismBlueprint("species_org_v11.json", seed=256087)
    cur = Curriculum(bp, seed=256087)
    dna = generate_dna(bp, cur, target_tier=5, seed=7)
    worm = WormEnvironment(dna, bp, cur, starting_yolk=1500.0, curriculum_tier=5)
    worm.reset(dna=dna, starting_yolk=1500.0, curriculum_tier=5, life_seed=77)
    worm.weights.fill(0.0)
    worm.compile_sparse_matrices()

    lat_l = bp.idx_lhb_lateral_l
    # Case 1: Active proximal predator cue present (lhb_state[6] = 0.40 >= 0.15) -> NO spurious relief DA!
    worm.lhb_state[:] = [0.0, 0.70, 0.85, 0.0, 0.25, 0.25, 0.40]
    worm.dopamine.fill(0.30)
    worm.inputs.fill(0.0)
    worm.physio_dna[1] = 0.0
    worm.physio_dna[23] = 0.10
    _b_step = worm.lhb_state
    brain_step(
        2100, worm.activations, worm.weights, worm.inputs, worm.neuron_health,
        worm.calcium, worm.vesicles, worm.node_traces, worm.astrocyte_gaba, worm.ambient_gaba,
        worm.dopamine, worm.serotonin, worm.norepinephrine, worm.acetylcholine, worm.melatonin,
        worm.stomach, bp.max_stomach, worm.allowed_node_mask, worm.resurrected_nodes,
        worm.resurrected_domains, worm.coma_counter, worm.refractory_timers, worm.node_to_domain,
        worm.signals, bp.node_signs, worm.adenosine_pool, worm.metabolic_waste, worm.neuron_fatigue,
        worm.synaptic_tags, worm.csr_indices, worm.csr_indptr, worm.csc_indices, worm.csc_indptr,
        bp.neuron_type, bp.distance_buffer, bp.r_max, bp.node_biophysics_type, worm.vesicular_zinc,
        worm.sac_ach, worm.sac_gaba, bp.num_neurons, worm.max_astrocyte_gaba, bp.gaba_recovery_rate,
        bp.gaba_atp_tax, bp.calcium_spike, bp.calcium_decay, bp.vesicle_depletion_rate,
        bp.vesicle_recovery_rate, worm.num_domains, bp.trace_decay, bp.decay_rate,
        bp.flat_domains, bp.domain_offsets, worm.max_vesicle_pool, worm.physio_dna,
        bp.flat_anatomy_mask, worm.flat_tier_mask, bp.protected_nodes_mask, bp.neuro_domains_mask,
        bp.idx_hunger_hypothalamus, bp.idx_amygdala_cea, bp.idx_sated, bp.idx_eye_l, bp.idx_eye_r,
        worm.vlpo_state, bp.idx_pain_l, bp.idx_pain_r, bp.idx_pain_int, bp.motor_domain_mask,
        bp.coma_threshold, bp.toxic_threshold, bp.sleep_threshold, worm.circadian_phase, bp.idx_scn,
        bp.hot_sensor_indices, bp.cold_sensor_indices, worm.rem_ach, worm.satiety_cck,
        worm.satiety_leptin, worm.satiety_ghrelin, worm.a1_receptors, bp.fear_domains_mask,
        worm.nitric_oxide, bp.idx_stomach_cramp, bp.visual_domains_mask, bp.abgc_domains_mask,
        bp.dg_domains_mask, worm.idx_bite, worm.ecb_2ag, worm.domain_ip3, worm.domain_lactate,
        bp.idx_lhb_lateral, bp.idx_lhb_medial, worm.lhb_state, worm.domain_potassium,
        bp.idx_amygdala_bla, worm.domain_d_serine, worm.domain_glycine, worm.cb_state,
        bp.idx_io_climbing_l, bp.idx_io_climbing_r, bp.idx_vestib_proprio_l, bp.idx_vestib_proprio_r,
        bp.aldoc_domains_mask, bp.cerebellar_domains_mask, worm.oxytocin, worm.oxt_metabolite,
        bp.idx_oxytocin_pvn, bp.idx_smell_bots_l, bp.idx_smell_bots_r, bp.idx_touch_l, bp.idx_touch_r,
        worm.iprgc_melanopsin, 0.5, worm.lc_state, worm.cx43_state, worm.dopegal, bp.node_hemisphere,
        bp.domain_hemisphere, worm.signal_history, bp.splenial_seam_mask, bp.tau_callosum,
        bp.tau_callosum_fast, worm.gaba_b_clamp, bp.idx_amygdala_bla_r, bp.idx_amygdala_cea_r,
        bp.idx_lhb_lateral_r, bp.idx_lhb_medial_r, bp.spinal_domain_mask, worm.rng_state
    )
    assert worm.inputs[lat_l] > -0.45, f"Relief must NOT fire while active_threat_cue=0.40, got inputs[lat_l]={worm.inputs[lat_l]}"

    # Case 2: Threat subsides (lhb_state[6] = 0.05 < 0.15) -> relief DA fires!
    worm.lhb_state[:] = [0.0, 0.70, 0.85, 0.0, 0.25, 0.25, 0.05]
    worm.dopamine.fill(0.30)
    worm.inputs.fill(0.0)
    brain_step(
        2101, worm.activations, worm.weights, worm.inputs, worm.neuron_health,
        worm.calcium, worm.vesicles, worm.node_traces, worm.astrocyte_gaba, worm.ambient_gaba,
        worm.dopamine, worm.serotonin, worm.norepinephrine, worm.acetylcholine, worm.melatonin,
        worm.stomach, bp.max_stomach, worm.allowed_node_mask, worm.resurrected_nodes,
        worm.resurrected_domains, worm.coma_counter, worm.refractory_timers, worm.node_to_domain,
        worm.signals, bp.node_signs, worm.adenosine_pool, worm.metabolic_waste, worm.neuron_fatigue,
        worm.synaptic_tags, worm.csr_indices, worm.csr_indptr, worm.csc_indices, worm.csc_indptr,
        bp.neuron_type, bp.distance_buffer, bp.r_max, bp.node_biophysics_type, worm.vesicular_zinc,
        worm.sac_ach, worm.sac_gaba, bp.num_neurons, worm.max_astrocyte_gaba, bp.gaba_recovery_rate,
        bp.gaba_atp_tax, bp.calcium_spike, bp.calcium_decay, bp.vesicle_depletion_rate,
        bp.vesicle_recovery_rate, worm.num_domains, bp.trace_decay, bp.decay_rate,
        bp.flat_domains, bp.domain_offsets, worm.max_vesicle_pool, worm.physio_dna,
        bp.flat_anatomy_mask, worm.flat_tier_mask, bp.protected_nodes_mask, bp.neuro_domains_mask,
        bp.idx_hunger_hypothalamus, bp.idx_amygdala_cea, bp.idx_sated, bp.idx_eye_l, bp.idx_eye_r,
        worm.vlpo_state, bp.idx_pain_l, bp.idx_pain_r, bp.idx_pain_int, bp.motor_domain_mask,
        bp.coma_threshold, bp.toxic_threshold, bp.sleep_threshold, worm.circadian_phase, bp.idx_scn,
        bp.hot_sensor_indices, bp.cold_sensor_indices, worm.rem_ach, worm.satiety_cck,
        worm.satiety_leptin, worm.satiety_ghrelin, worm.a1_receptors, bp.fear_domains_mask,
        worm.nitric_oxide, bp.idx_stomach_cramp, bp.visual_domains_mask, bp.abgc_domains_mask,
        bp.dg_domains_mask, worm.idx_bite, worm.ecb_2ag, worm.domain_ip3, worm.domain_lactate,
        bp.idx_lhb_lateral, bp.idx_lhb_medial, worm.lhb_state, worm.domain_potassium,
        bp.idx_amygdala_bla, worm.domain_d_serine, worm.domain_glycine, worm.cb_state,
        bp.idx_io_climbing_l, bp.idx_io_climbing_r, bp.idx_vestib_proprio_l, bp.idx_vestib_proprio_r,
        bp.aldoc_domains_mask, bp.cerebellar_domains_mask, worm.oxytocin, worm.oxt_metabolite,
        bp.idx_oxytocin_pvn, bp.idx_smell_bots_l, bp.idx_smell_bots_r, bp.idx_touch_l, bp.idx_touch_r,
        worm.iprgc_melanopsin, 0.5, worm.lc_state, worm.cx43_state, worm.dopegal, bp.node_hemisphere,
        bp.domain_hemisphere, worm.signal_history, bp.splenial_seam_mask, bp.tau_callosum,
        bp.tau_callosum_fast, worm.gaba_b_clamp, bp.idx_amygdala_bla_r, bp.idx_amygdala_cea_r,
        bp.idx_lhb_lateral_r, bp.idx_lhb_medial_r, bp.spinal_domain_mask, worm.rng_state
    )
    assert worm.inputs[lat_l] <= -0.45 and float(np.mean(worm.dopamine)) > 0.30, "Relief DA must fire once threat subsides"
    print("  [PASS] Avoidance relief gated strictly on threat subsidence (blocked during active predator cue, fires on subsidence).")


if __name__ == "__main__":
    test_1_anatomy_bbb_curriculum_and_genes()
    test_2_tvscc_rebound_bursting_and_kir41_potassium_coupling()
    test_3_omission_learning_rmtg_dopamine_pause_and_ecb_ltd()
    test_4_vta_reward_suppression_and_avoidance_relief()
    test_5_stressor_controllability_drn_serotonin_and_chronic_clamp()
    test_6_retinohabenular_light_suppression_and_full_simulation()
    test_7_no_post_meal_or_relief_rebound_and_bilateral_v11_parity()
    test_8_avoidance_relief_requires_threat_subsidence()
    print("\n🎉 ALL LATERAL HABENULA (LHbL / LHbM) ANTI-REWARD CIRCUIT TESTS PASSED!")