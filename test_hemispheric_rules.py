"""
test_hemispheric_rules.py
=========================
Verification suite for the Six Hemispheric Split Biophysical Bottleneck Rules:
- Phase 1: Hemispheric identity masks, bilateral genetic mirroring (Rule 3),
  allometric commissural detour (Rule 1), and deterministic tau_callosum axonal
  conduction delay ring buffer inside brain_step() (Rule 2).
"""
import copy
import json
import os
import tempfile
import numpy as np

from models.organism import OrganismBlueprint
from models.environment import EnvironmentBlueprint
from core.curriculum import Curriculum
from core.physiology_engine import brain_step
from systems.simulator import WormEnvironment

V10_PATH = os.path.join(os.path.dirname(__file__), "species_org_v11.json")


def _make_hemispheric_blueprint(overrides=None):
    with open(V10_PATH, "r") as f:
        data = json.load(f)
    data["bilateral_mirror"] = True
    data["hemispheric_split_rules"] = True
    data["tau_callosum"] = 2
    data["tau_callosum_fast"] = 1
    if overrides:
        data.update(overrides)
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
    try:
        json.dump(data, tmp)
        tmp.close()
        return OrganismBlueprint(tmp.name)
    finally:
        os.unlink(tmp.name)


def test_phase1_hemispheric_masks_and_bilateral_mirroring():
    """Verify node/domain hemisphere assignment and 100% L<->R mirrored WM & E/I symmetry."""
    bp = _make_hemispheric_blueprint()

    assert bp.tau_callosum == 2 and bp.tau_callosum_fast == 1
    assert bp.bilateral_mirror is True and bp.hemispheric_split_rules is True

    # Check hemisphere tags on lateral vs midline domains
    for dl, dr in (
        ("RETINA_L", "RETINA_R"),
        ("SAC_L", "SAC_R"),
        ("VISUAL_CORTEX_L", "VISUAL_CORTEX_R"),
        ("SSC_L", "SSC_R"),
        ("OLFACTORY_L", "OLFACTORY_R"),
        ("THERMAL_L", "THERMAL_R"),
        ("GEN3_L", "GEN3_R"),
        ("OUT_L", "OUT_R"),
    ):
        assert bp.domain_hemisphere[bp.domain_name_to_idx[dl]] == -1
        assert bp.domain_hemisphere[bp.domain_name_to_idx[dr]] == 1
        nl, nr = bp.named_domains[dl], bp.named_domains[dr]
        assert sum(bp.neuron_type[n] == 1 for n in nl) == sum(bp.neuron_type[n] == 1 for n in nr), (
            f"WM asymmetry between {dl} and {dr} despite bilateral_mirror=True!"
        )
        assert sum(bp.node_signs[n] < 0 for n in nl) == sum(bp.node_signs[n] < 0 for n in nr), (
            f"Inhibitory count asymmetry between {dl} and {dr} despite bilateral_mirror=True!"
        )

    for mid_dom in ("HYPOTHALAMUS", "NEUROENDOCRINE", "SOMA1", "PULSE", "OUT_M"):
        assert bp.domain_hemisphere[bp.domain_name_to_idx[mid_dom]] == 0

    # Verify splenial vertical-meridian seam covers ONLY px in {6,7} on L and {0,1} on R
    for dom_name, expected_cols in (
        ("VISUAL_CORTEX_L", {6, 7}),
        ("SSC_L", {6, 7}),
        ("VISUAL_CORTEX_R", {0, 1}),
        ("SSC_R", {0, 1}),
    ):
        nodes = bp.named_domains[dom_name]
        seam_cols = {k % 8 for k, n in enumerate(nodes) if bp.splenial_seam_mask[n]}
        assert seam_cols == expected_cols, f"{dom_name} seam cols={seam_cols}, expected {expected_cols}"


def test_phase1_allometric_commissural_detour():
    """Verify Rule 1 virtual commissural detour (+4.0 general L<->R, +1.0 splenial seam)."""
    bp_no_hemi = _make_hemispheric_blueprint({"hemispheric_split_rules": False})
    bp_hemi = _make_hemispheric_blueprint({"hemispheric_split_rules": True})

    d10 = bp_no_hemi.distance_buffer.reshape((bp_no_hemi.num_neurons, bp_no_hemi.num_neurons))
    dh = bp_hemi.distance_buffer.reshape((bp_hemi.num_neurons, bp_hemi.num_neurons))

    # General cross-midline pair: OLFACTORY_L <-> OLFACTORY_R
    ol = bp_hemi.named_domains["OLFACTORY_L"][0]
    orr = bp_hemi.named_domains["OLFACTORY_R"][0]
    assert np.isclose(dh[ol, orr] - d10[ol, orr], 4.0, atol=1e-4), (
        f"Expected +4.0 general commissural detour, got {dh[ol, orr] - d10[ol, orr]}"
    )

    # Fast splenial vertical-meridian pair: V1_L px=7 <-> V1_R px=0
    v1l_med = bp_hemi.named_domains["VISUAL_CORTEX_L"][7]
    v1r_med = bp_hemi.named_domains["VISUAL_CORTEX_R"][0]
    assert np.isclose(dh[v1l_med, v1r_med] - d10[v1l_med, v1r_med], 1.0, atol=1e-4), (
        f"Expected +1.0 splenial seam detour, got {dh[v1l_med, v1r_med] - d10[v1l_med, v1r_med]}"
    )

    # Intrahemispheric distance must be unchanged
    ol2 = bp_hemi.named_domains["OLFACTORY_L"][1]
    assert np.isclose(dh[ol, ol2], d10[ol, ol2], atol=1e-4)


def test_phase1_tau_callosum_deterministic_ring_buffer():
    """
    Verify Rule 2 exact axonal arrival latency inside brain_step():
    - Intrahemispheric (L -> L) arrives in 1 tick (frame 0)
    - Midline hub relay (L -> Midline) arrives in 1 tick (frame 0)
    - Fast myelinated commissure (GEN3_L -> GEN3_R / splenial seam, tau_fast=1) arrives in 2 ticks (frame 1)
    - General cross-hemisphere WM (OLF_L -> OLF_R, tau_callosum=2) arrives in 3 ticks (frame 2)
    """
    bp = _make_hemispheric_blueprint()
    curr = Curriculum(blueprint=bp)
    env_bp = EnvironmentBlueprint()
    dna = np.zeros(bp.dna_length, dtype=np.float64)
    dna[bp.synapse_count:] = bp.physio_start.copy()
    env = WormEnvironment(dna=dna, blueprint=bp, curriculum=curr, env_blueprint=env_bp, curriculum_tier=4)

    src_olf_l = [n for n in bp.named_domains["OLFACTORY_L"] if bp.node_signs[n] > 0 and not bp.protected_nodes_mask[n]][0]
    tgt_olf_l = [n for n in bp.named_domains["OLFACTORY_L"] if n != src_olf_l and not bp.protected_nodes_mask[n]][0]
    tgt_mid = [n for n in bp.named_domains["HYPOTHALAMUS"] if not bp.protected_nodes_mask[n]][0]
    # Legal anterior-commissure cross-midline target (inhibitory neuron, respected by Robo3.2 exc<->exc ratchet)
    tgt_olf_r = [n for n in bp.named_domains["OLFACTORY_R"] if bp.node_signs[n] < 0 and not bp.protected_nodes_mask[n]][0]

    src_gen3_l = [n for n in bp.named_domains["GEN3_L"] if bp.node_signs[n] > 0][0]
    tgt_gen3_r = [n for n in bp.named_domains["GEN3_R"] if bp.node_signs[n] > 0][0]

    env.allowed_node_mask[:] = True
    env.neuron_health[:] = 1.0
    env.refractory_timers[:] = 0.0
    env.neuron_fatigue[:] = 0.0
    env.ambient_gaba[:] = 0.0
    env.signal_history[:] = 0.0
    env.stomach[0] = 0.0
    env.satiety_ghrelin[0] = 1.0
    env.satiety_leptin[0] = 0.0  # noise_multiplier -> 0.0 for deterministic firing

    env.weights[:] = 0.0
    N = bp.num_neurons
    for s, t in (
        (src_olf_l, tgt_olf_l),
        (src_olf_l, tgt_mid),
        (src_olf_l, tgt_olf_r),
        (src_gen3_l, tgt_gen3_r),
    ):
        env.weights[s * N + t] = 1.4
    env.compile_sparse_matrices()

    # Single-frame presynaptic pulse at t=0
    env.activations[:] = 0.0
    env.activations[src_olf_l] = 1.0
    env.activations[src_gen3_l] = 1.0
    env.calcium[src_gen3_l] = 0.8

    def step_frame(f_idx):
        env.inputs[:] = 0.0
        brain_step(
            f_idx,
            env.activations, env.weights, env.inputs, env.neuron_health,
            env.calcium, env.vesicles, env.node_traces,
            env.astrocyte_gaba, env.ambient_gaba, env.dopamine, env.serotonin,
            env.norepinephrine, env.acetylcholine, env.melatonin,
            env.stomach, bp.max_stomach,
            env.allowed_node_mask, env.resurrected_nodes, env.resurrected_domains, env.coma_counter,
            env.refractory_timers, env.node_to_domain,
            env.signals, bp.node_signs,
            env.adenosine_pool, env.metabolic_waste,
            env.neuron_fatigue, env.synaptic_tags,
            env.csr_indices, env.csr_indptr, env.csc_indices, env.csc_indptr,
            bp.neuron_type, bp.distance_buffer, bp.r_max, bp.node_biophysics_type,
            env.vesicular_zinc, env.sac_ach, env.sac_gaba,
            bp.num_neurons, bp.max_astrocyte_gaba, bp.gaba_recovery_rate,
            bp.gaba_atp_tax, bp.calcium_spike, bp.calcium_decay,
            bp.vesicle_depletion_rate, bp.vesicle_recovery_rate,
            bp.num_domains, bp.trace_decay, bp.decay_rate,
            bp.flat_domains, bp.domain_offsets, bp.max_vesicle_pool,
            env.physio_dna, bp.flat_anatomy_mask, env.flat_tier_mask,
            bp.protected_nodes_mask, bp.neuro_domains_mask,
            bp.idx_hunger_hypothalamus, bp.idx_amygdala_cea, bp.idx_sated,
            bp.idx_eye_l, bp.idx_eye_r,
            env.vlpo_state, bp.idx_pain_l, bp.idx_pain_r, bp.idx_pain_int,
            bp.motor_domain_mask,
            bp.coma_threshold, bp.toxic_threshold, bp.sleep_threshold,
            env.circadian_phase, bp.idx_scn, bp.hot_sensor_indices, bp.cold_sensor_indices,
            rem_ach=env.rem_ach, satiety_cck=env.satiety_cck, satiety_leptin=env.satiety_leptin,
            satiety_ghrelin=env.satiety_ghrelin, a1_receptors=env.a1_receptors,
            fear_domains_mask=bp.fear_domains_mask, nitric_oxide=env.nitric_oxide,
            idx_stomach_cramp=bp.idx_stomach_cramp, visual_domains_mask=bp.visual_domains_mask,
            abgc_domains_mask=bp.abgc_domains_mask, dg_domains_mask=bp.dg_domains_mask,
            idx_bite=bp.idx_bite, ecb_2ag=env.ecb_2ag, domain_ip3=env.domain_ip3,
            domain_lactate=env.domain_lactate, idx_lhb_lateral=bp.idx_lhb_lateral,
            idx_lhb_medial=bp.idx_lhb_medial, lhb_state=env.lhb_state,
            domain_potassium=env.domain_potassium, idx_amygdala_bla=bp.idx_amygdala_bla,
            domain_d_serine=env.domain_d_serine, domain_glycine=env.domain_glycine,
            cb_state=env.cb_state,
            node_hemisphere=bp.node_hemisphere,
            domain_hemisphere=bp.domain_hemisphere,
            signal_history=env.signal_history,
            splenial_seam_mask=bp.splenial_seam_mask,
            tau_callosum=bp.tau_callosum,
            tau_callosum_fast=bp.tau_callosum_fast,
            gaba_b_clamp=env.gaba_b_clamp,
        )

    # Frame 0: Ipsilateral + Midline fire immediately; Cross-midline fast & standard stay silent
    step_frame(0)
    assert env.activations[tgt_olf_l] == 1.0, "Ipsilateral L->L must arrive in 1 tick!"
    assert env.activations[tgt_mid] == 1.0, "L->Midline hub must arrive in 1 tick!"
    assert env.activations[tgt_gen3_r] == 0.0, "Fast commissure (tau_fast=1) must NOT arrive on tick 0!"
    assert env.activations[tgt_olf_r] == 0.0, "General callosum (tau_callosum=2) must NOT arrive on tick 0!"

    # Clear sources so only delayed ring-buffer pulses can trigger contralateral targets
    env.activations[src_olf_l] = 0.0
    env.activations[src_gen3_l] = 0.0

    # Frame 1: Fast commissure (tau_fast=1) arrives; general callosum (tau_callosum=2) still in transit
    step_frame(1)
    assert env.activations[tgt_gen3_r] == 1.0, "Fast commissure (tau_fast=1) must arrive on tick 1!"
    assert env.activations[tgt_olf_r] == 0.0, "General callosum (tau_callosum=2) must NOT arrive on tick 1!"

    # Frame 2: General callosum (tau_callosum=2) arrives!
    step_frame(2)
    assert env.activations[tgt_olf_r] == 1.0, "General callosum (tau_callosum=2) must arrive on tick 2!"


def test_phase2_sc_ecological_crossing_rule():
    """Verify Rule 4 SC crossing: uncrossed mSC defense (no bite) vs crossed lSC predorsal prey orienting."""
    bp = _make_hemispheric_blueprint()
    N = bp.num_neurons
    mask = bp.flat_anatomy_mask.reshape((N, N))

    ssc_l, ssc_r = bp.named_domains["SSC_L"], bp.named_domains["SSC_R"]
    gen3_l, gen3_r = bp.named_domains["GEN3_L"], bp.named_domains["GEN3_R"]
    msc_l, lsc_l = ssc_l[:32], ssc_l[32:]
    msc_r, lsc_r = ssc_r[:32], ssc_r[32:]
    msc_pm_l, lsc_pm_l = gen3_l[:18], gen3_l[18:]
    msc_pm_r, lsc_pm_r = gen3_r[:18], gen3_r[18:]

    # mSC: strictly uncrossed ipsilateral defense
    assert np.all(mask[np.ix_(msc_l, gen3_r)] == 0.0)
    assert np.all(mask[np.ix_(msc_l, lsc_pm_l)] == 0.0)
    assert np.all(mask[np.ix_(msc_l, msc_pm_l)] == 1.0)
    assert np.all(mask[np.ix_(msc_r, gen3_l)] == 0.0)
    assert np.all(mask[np.ix_(msc_r, msc_pm_r)] == 1.0)

    # mSC_pm: ipsilateral escape thruster only, NEVER triggers OUT_BITE
    assert np.all(mask[np.ix_(msc_pm_l, bp.motor_l)] == 1.0)
    assert np.all(mask[np.ix_(msc_pm_l, bp.motor_r)] == 0.0)
    assert np.all(mask[msc_pm_l, bp.idx_bite] == 0.0)
    assert np.all(mask[np.ix_(msc_pm_r, bp.motor_r)] == 1.0)
    assert np.all(mask[np.ix_(msc_pm_r, bp.motor_l)] == 0.0)
    assert np.all(mask[msc_pm_r, bp.idx_bite] == 0.0)

    # lSC: strictly crossed predorsal bundle to contralateral lSC_pm -> contralateral orienting thruster + OUT_BITE
    assert np.all(mask[np.ix_(lsc_l, gen3_l)] == 0.0)
    assert np.all(mask[np.ix_(lsc_l, msc_pm_r)] == 0.0)
    assert np.all(mask[np.ix_(lsc_l, lsc_pm_r)] == 1.0)
    assert np.all(mask[np.ix_(lsc_r, gen3_r)] == 0.0)
    assert np.all(mask[np.ix_(lsc_r, lsc_pm_l)] == 1.0)
    assert np.all(mask[np.ix_(lsc_pm_r, bp.motor_r)] == 1.0)
    assert np.all(mask[np.ix_(lsc_pm_r, bp.motor_l)] == 0.0)
    assert np.all(mask[lsc_pm_r, bp.idx_bite] == 1.0)


def test_phase2_splenial_seam_and_robo3_ratchet():
    """Verify Rule 3 vertical-meridian splenial seam and Rule 4 Robo3.2 olfactory anti-recross ratchet."""
    bp = _make_hemispheric_blueprint()
    N = bp.num_neurons
    mask = bp.flat_anatomy_mask.reshape((N, N))

    # RETINA and SAC stay 100% acallosal across hemispheres
    for d_l, d_r in (("RETINA_L", "RETINA_R"), ("SAC_L", "SAC_R")):
        assert np.all(mask[np.ix_(bp.named_domains[d_l], bp.named_domains[d_r])] == 0.0)
        assert np.all(mask[np.ix_(bp.named_domains[d_r], bp.named_domains[d_l])] == 0.0)

    # V1 and SSC open ONLY across medial binocular columns (px in {6,7} L <-> px in {0,1} R, |dpy| <= 1)
    for d_l, d_r in (("VISUAL_CORTEX_L", "VISUAL_CORTEX_R"), ("SSC_L", "SSC_R")):
        nl, nr = bp.named_domains[d_l], bp.named_domains[d_r]
        periph_l = [nl[k] for k in range(64) if (k % 8) < 6]
        periph_r = [nr[k] for k in range(64) if (k % 8) > 1]
        assert np.all(mask[np.ix_(periph_l, nr)] == 0.0), f"Peripheral {d_l} must stay acallosal!"
        assert np.all(mask[np.ix_(nl, periph_r)] == 0.0), f"Peripheral {d_r} must stay acallosal!"
        # Medial row-matched seam link must be open
        assert mask[nl[7], nr[0]] == 1.0 and mask[nr[0], nl[7]] == 1.0
        # Distant elevation row (py=0 vs py=7) stays closed even on medial column
        assert mask[nl[7], nr[7 * 8 + 0]] == 0.0

    # Innermost V1 vertical-meridian column is myelinated (neuron_type == 1) on every row
    assert all(bp.neuron_type[bp.named_domains["VISUAL_CORTEX_L"][py * 8 + 7]] == 1 for py in range(8))
    assert all(bp.neuron_type[bp.named_domains["VISUAL_CORTEX_R"][py * 8 + 0]] == 1 for py in range(8))

    # Olfactory Robo3.2 ratchet: receptors ipsilateral only, no exc<->exc ping-pong across midline
    olf_l, olf_r = bp.named_domains["OLFACTORY_L"], bp.named_domains["OLFACTORY_R"]
    olf_l_sens = [n for n in olf_l if bp.protected_nodes_mask[n]]
    olf_l_exc = [n for n in olf_l if bp.node_signs[n] > 0]
    olf_r_exc = [n for n in olf_r if bp.node_signs[n] > 0]
    assert np.all(mask[np.ix_(olf_l_sens, olf_r)] == 0.0)
    assert np.all(mask[np.ix_(olf_l_exc, olf_r_exc)] == 0.0)
    assert np.all(mask[np.ix_(olf_r_exc, olf_l_exc)] == 0.0)


def test_phase2_transcallosal_gaba_b_ihi_clamps_mirror_burst():
    """Verify Rule 5: cross-midline CC-Parv / premotor IHI recruits slow GABA-B clamp suppressing mirror bursts."""
    bp = _make_hemispheric_blueprint()
    curr = Curriculum(blueprint=bp)
    env_bp = EnvironmentBlueprint()
    dna = np.zeros(bp.dna_length, dtype=np.float64)
    dna[bp.synapse_count:] = bp.physio_start.copy()

    src_gen3_l_inh = [n for n in bp.named_domains["GEN3_L"] if bp.node_signs[n] < 0][0]
    tgt_gen3_r = [n for n in bp.named_domains["GEN3_R"] if bp.node_signs[n] > 0][0]
    N = bp.num_neurons

    def run_probe(with_contra_ihi):
        env = WormEnvironment(dna=dna, blueprint=bp, curriculum=curr, env_blueprint=env_bp, curriculum_tier=4)
        env.allowed_node_mask[:] = True
        env.neuron_health[:] = 1.0
        env.refractory_timers[:] = 0.0
        env.neuron_fatigue[:] = 0.0
        env.ambient_gaba[:] = 0.0
        env.signal_history[:] = 0.0
        env.gaba_b_clamp[:] = 0.0
        env.stomach[0] = 0.0
        env.satiety_ghrelin[0] = 1.0
        env.satiety_leptin[0] = 0.0
        env.weights[:] = 0.0
        if with_contra_ihi:
            env.weights[src_gen3_l_inh * N + tgt_gen3_r] = 0.90
        env.compile_sparse_matrices()

        # Tick 0: Contralateral CC-Parv inhibitory neuron fires in Left GEN3
        env.activations[:] = 0.0
        if with_contra_ihi:
            env.activations[src_gen3_l_inh] = 1.0
            env.calcium[src_gen3_l_inh] = 0.8

        def step_one(f_idx, ext_drive_r=0.0):
            env.inputs[:] = 0.0
            env.inputs[tgt_gen3_r] = ext_drive_r
            brain_step(
                f_idx,
                env.activations, env.weights, env.inputs, env.neuron_health,
                env.calcium, env.vesicles, env.node_traces,
                env.astrocyte_gaba, env.ambient_gaba, env.dopamine, env.serotonin,
                env.norepinephrine, env.acetylcholine, env.melatonin,
                env.stomach, bp.max_stomach,
                env.allowed_node_mask, env.resurrected_nodes, env.resurrected_domains, env.coma_counter,
                env.refractory_timers, env.node_to_domain,
                env.signals, bp.node_signs,
                env.adenosine_pool, env.metabolic_waste,
                env.neuron_fatigue, env.synaptic_tags,
                env.csr_indices, env.csr_indptr, env.csc_indices, env.csc_indptr,
                bp.neuron_type, bp.distance_buffer, bp.r_max, bp.node_biophysics_type,
                env.vesicular_zinc, env.sac_ach, env.sac_gaba,
                bp.num_neurons, bp.max_astrocyte_gaba, bp.gaba_recovery_rate,
                bp.gaba_atp_tax, bp.calcium_spike, bp.calcium_decay,
                bp.vesicle_depletion_rate, bp.vesicle_recovery_rate,
                bp.num_domains, bp.trace_decay, bp.decay_rate,
                bp.flat_domains, bp.domain_offsets, bp.max_vesicle_pool,
                env.physio_dna, bp.flat_anatomy_mask, env.flat_tier_mask,
                bp.protected_nodes_mask, bp.neuro_domains_mask,
                bp.idx_hunger_hypothalamus, bp.idx_amygdala_cea, bp.idx_sated,
                bp.idx_eye_l, bp.idx_eye_r,
                env.vlpo_state, bp.idx_pain_l, bp.idx_pain_r, bp.idx_pain_int,
                bp.motor_domain_mask,
                bp.coma_threshold, bp.toxic_threshold, bp.sleep_threshold,
                env.circadian_phase, bp.idx_scn, bp.hot_sensor_indices, bp.cold_sensor_indices,
                rem_ach=env.rem_ach, satiety_cck=env.satiety_cck, satiety_leptin=env.satiety_leptin,
                satiety_ghrelin=env.satiety_ghrelin, a1_receptors=env.a1_receptors,
                fear_domains_mask=bp.fear_domains_mask, nitric_oxide=env.nitric_oxide,
                idx_stomach_cramp=bp.idx_stomach_cramp, visual_domains_mask=bp.visual_domains_mask,
                abgc_domains_mask=bp.abgc_domains_mask, dg_domains_mask=bp.dg_domains_mask,
                idx_bite=bp.idx_bite, ecb_2ag=env.ecb_2ag, domain_ip3=env.domain_ip3,
                domain_lactate=env.domain_lactate, idx_lhb_lateral=bp.idx_lhb_lateral,
                idx_lhb_medial=bp.idx_lhb_medial, lhb_state=env.lhb_state,
                domain_potassium=env.domain_potassium, idx_amygdala_bla=bp.idx_amygdala_bla,
                domain_d_serine=env.domain_d_serine, domain_glycine=env.domain_glycine,
                cb_state=env.cb_state,
                node_hemisphere=bp.node_hemisphere,
                domain_hemisphere=bp.domain_hemisphere,
                signal_history=env.signal_history,
                splenial_seam_mask=bp.splenial_seam_mask,
                tau_callosum=bp.tau_callosum,
                tau_callosum_fast=bp.tau_callosum_fast,
                gaba_b_clamp=env.gaba_b_clamp,
            )

        step_one(0, ext_drive_r=0.0)
        env.activations[src_gen3_l_inh] = 0.0
        # Tick 1: CC-Parv spike arrives across fast commissure (tau_fast=1), charging GABA-B clamp
        step_one(1, ext_drive_r=0.0)
        clamp_after_t1 = float(env.gaba_b_clamp[tgt_gen3_r])
        # Tick 2: Source is silent, fast mIPSC is gone, but slow metabotropic GABA-B clamp persists!
        # Probe with moderate suprathreshold drive (0.85 > 0.625 premotor threshold)
        step_one(2, ext_drive_r=0.85)
        return clamp_after_t1, float(env.gaba_b_clamp[tgt_gen3_r]), float(env.activations[tgt_gen3_r])

    clamp0_t1, clamp0_t2, act_no_ihi = run_probe(with_contra_ihi=False)
    clamp1_t1, clamp1_t2, act_with_ihi = run_probe(with_contra_ihi=True)

    assert clamp0_t1 == 0.0 and act_no_ihi == 1.0, f"Control premotor burst must fire without IHI (got {act_no_ihi})"
    assert clamp1_t1 > 0.40 and clamp1_t2 > 0.30, f"Slow GABA-B clamp must persist across ticks (t1={clamp1_t1:.3f}, t2={clamp1_t2:.3f})"
    assert act_with_ihi == 0.0, f"Persistent GABA-B clamp must suppress mirror burst on tick 2 (got {act_with_ihi})"
