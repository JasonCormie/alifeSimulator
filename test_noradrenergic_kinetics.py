#!/usr/bin/env python3
"""
Verification Suite: Biophysical Locus Coeruleus Noradrenergic Kinetics, Tectal Relays,
OFC/ACC Utility Control, Dual NET/OCT3 Clearance, MAO-A DOPEGAL, REM Silence, & Biphasic Cx43.
"""

import numpy as np
from models.organism import OrganismBlueprint
from models.environment import EnvironmentBlueprint
from core.curriculum import Curriculum
from core.physiology_engine import brain_step, syncytium_step
from systems.simulator import WormEnvironment


def _make_env(species_file="species_org_v12.json", tier_idx=5):
    bp = OrganismBlueprint(species_file)
    cm = Curriculum(blueprint=bp)
    env_bp = EnvironmentBlueprint()
    dna = np.concatenate([np.zeros(bp.synapse_count), bp.physio_start.copy()])
    worm = WormEnvironment(dna, bp, cm, 1000.0, env_bp, curriculum_tier=tier_idx)
    return bp, cm, worm


def _call_brain_step(worm, frames_lived=2000, physio_override=None):
    bp = worm.blueprint
    p_dna = physio_override if physio_override is not None else worm.physio_dna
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
        p_dna,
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
        worm.domain_potassium,
        bp.idx_amygdala_bla,
        worm.domain_d_serine,
        worm.domain_glycine,
        worm.cb_state,
        getattr(bp, 'idx_io_climbing_l', -1),
        getattr(bp, 'idx_io_climbing_r', -1),
        getattr(bp, 'idx_vestib_proprio_l', -1),
        getattr(bp, 'idx_vestib_proprio_r', -1),
        getattr(bp, 'aldoc_domains_mask', None),
        getattr(bp, 'cerebellar_domains_mask', None),
        worm.oxytocin,
        worm.oxt_metabolite,
        getattr(bp, 'idx_oxytocin_pvn', -1),
        getattr(bp, 'idx_smell_bots_l', -1),
        getattr(bp, 'idx_smell_bots_r', -1),
        getattr(bp, 'idx_touch_l', -1),
        getattr(bp, 'idx_touch_r', -1),
        worm.iprgc_melanopsin,
        1.0,
        worm.lc_state,
        worm.cx43_state,
        worm.dopegal
    )


def _find_msc_node(worm):
    bp = worm.blueprint
    wfv_nodes = [int(i) for i in range(bp.num_neurons) if bp.node_biophysics_type[i] == 6 and worm.allowed_node_mask[i]]
    assert len(wfv_nodes) > 0, "Expected unlocked SC_WFV_LOOMING (type 6) neurons"
    for n in wfv_nodes:
        d = int(worm.node_to_domain[n])
        dom_nodes = bp.astrocyte_domains[d]
        if n in dom_nodes[:max(1, len(dom_nodes) // 2)]:
            return n, d
    raise AssertionError("No medial dmSC WFV node found")


def test_1_tectal_stf_failure_and_lc_sensitization():
    print("\n--- Test 1: dmSC -> dPAG -> PGi Basal Failure, STF & LC^TH+ Sensitization ---")
    bp, cm, worm = _make_env(tier_idx=4)
    msc_node, d_msc = _find_msc_node(worm)

    # 1a. Basal transmission failure ~20.3% on single-trial looming pulses + STF growth across train
    hits = 0
    trials = 150
    for f in range(trials):
        worm.reset()
        worm.weights.fill(0.0)
        worm.refractory_timers.fill(0.0)
        worm.neuron_fatigue.fill(0.0)
        worm.cb_state[7] = 0.0  # Stationary (no self-motion cancellation)
        worm.norepinephrine.fill(0.10)
        worm.serotonin.fill(0.05)  # Low 5-HT1A so p_fail stays near 0.203
        worm.inputs[msc_node] = 0.60  # Reliably exceeds wfv_thresh while max(1, int(wfv_drive)) == 1
        _call_brain_step(worm, frames_lived=2000 + f)
        if worm.lc_state[5] > 0.20:
            hits += 1

    fail_rate = 1.0 - (hits / float(trials))
    print(f"  dmSC->dPAG empirical failure rate (N={trials}): {fail_rate*100:.1f}% (expected ~20.3%)")
    assert 0.10 <= fail_rate <= 0.34, f"Expected basal ~20.3% tectal failure, got {fail_rate:.3f}"

    # 1b. Repeated looming train facilitates u_stf toward 1.0 & drives PGi->LC burst
    worm.reset()
    worm.weights.fill(0.0)
    worm.norepinephrine.fill(0.10)
    u_peak = 0.0
    for f in range(8):
        worm.activations.fill(0.0)
        worm.refractory_timers.fill(0.0)
        worm.neuron_fatigue.fill(0.0)
        worm.inputs.fill(0.0)
        worm.inputs[msc_node] = 2.0
        _call_brain_step(worm, frames_lived=2000 + f)
        u_peak = max(u_peak, float(worm.lc_state[5]))
    assert u_peak > 0.45, f"Expected STF u_stf facilitation > 0.45 under looming train, got {u_peak:.3f}"

    # 1c. Reciprocal LC^TH+ -> dmSC sensitization lowers detection threshold
    worm_low_ne, worm_hi_ne = _make_env(tier_idx=4)[2], _make_env(tier_idx=4)[2]
    test_p_dna = bp.physio_start.copy()
    test_p_dna[10] = 0.50
    fired_low, fired_hi = 0, 0
    for s in range(200):
        worm_low_ne.reset()
        worm_low_ne.weights.fill(0.0)
        worm_low_ne.refractory_timers.fill(0.0)
        worm_low_ne.serotonin.fill(1.20)  # Moderate 5-HT1A reduces stochastic background noise variance
        worm_low_ne.cb_state[7] = 0.0
        worm_low_ne.norepinephrine.fill(0.0)
        worm_low_ne.inputs[msc_node] = 0.39  # Near-threshold looming input separated by sc_lc_sens
        _call_brain_step(worm_low_ne, frames_lived=2000 + s, physio_override=test_p_dna)
        fired_low += int(worm_low_ne.activations[msc_node] > 0.0)

        worm_hi_ne.reset()
        worm_hi_ne.weights.fill(0.0)
        worm_hi_ne.refractory_timers.fill(0.0)
        worm_hi_ne.serotonin.fill(1.20)
        worm_hi_ne.cb_state[7] = 0.0
        worm_hi_ne.norepinephrine.fill(1.0)
        worm_hi_ne.inputs[msc_node] = 0.39
        _call_brain_step(worm_hi_ne, frames_lived=2000 + s, physio_override=test_p_dna)
        fired_hi += int(worm_hi_ne.activations[msc_node] > 0.0)

    print(f"  Subthreshold looming hit rate (N=200): NE=0.0 -> {fired_low}/200, NE=1.0 -> {fired_hi}/200")
    assert fired_hi >= fired_low + 20, f"Reciprocal LC->dmSC sensitization must boost looming detection: hi={fired_hi}, low={fired_low}"


def test_2_alpha2a_girk_pause_net_decay_and_non_desensitization():
    print("\n--- Test 2: Alpha2A-GIRK Quiescent Pause, NET Saturation Prolongation & Non-Desensitization ---")
    _, _, worm = _make_env(tier_idx=4)
    worm.weights.fill(0.0)

    # Burst / elevated NE drives [Ca]soma + GIRK -> post-burst pause (12-30 frames)
    for f in range(8):
        worm.norepinephrine.fill(0.85)
        worm.inputs[worm.blueprint.idx_pain_int] = 0.8
        _call_brain_step(worm, frames_lived=2000 + f)
    worm.inputs[worm.blueprint.idx_pain_int] = 0.0

    pause_frames = 0
    for f in range(40):
        _call_brain_step(worm, frames_lived=2010 + f)
        if worm.lc_state[0] < 0.25:
            pause_frames += 1

    print(f"  Post-surge alpha2A-GIRK suppressed pause frames: {pause_frames} frames ({pause_frames*16.67:.0f} ms)")
    assert pause_frames >= 12, f"Expected >= 12 frames (~200 ms) of alpha2A-GIRK pause, got {pause_frames}"

    # Compare recovery tau_decay under Low NET saturation (NE=0.10) vs High NET saturation (NE=0.90)
    _, _, w_low = _make_env(tier_idx=4)
    _, _, w_high = _make_env(tier_idx=4)
    for w in (w_low, w_high):
        w.weights.fill(0.0)
        w.lc_state[2] = 0.90
        w.lc_state[3] = 0.90
        w.lc_state[1] = 1.60  # > [Ca]_high = 1.3 uM
    for f in range(15):
        w_low.norepinephrine.fill(0.08)
        w_high.norepinephrine.fill(1.20)
        _call_brain_step(w_low, frames_lived=2000 + f)
        _call_brain_step(w_high, frames_lived=2000 + f)
        # Keep external NE clamped during decay window to isolate GIRK tau_decay dependence on NET saturation
    # Hold high NET vs low NET decay from identical peak g=0.90
    g_low_vals, g_high_vals = [], []
    w_low.lc_state[3] = 0.90
    w_high.lc_state[3] = 0.90
    w_low.lc_state[2] = 0.10
    w_high.lc_state[2] = 0.45
    # Equalize instantaneous drive so tau_decay alone differs via net_sat + ca_soma:
    w_low.lc_state[1] = 0.20
    w_high.lc_state[1] = 2.00
    for f in range(15):
        w_low.norepinephrine.fill(0.05)
        w_high.norepinephrine.fill(0.80)
        _call_brain_step(w_low, frames_lived=2100 + f)
        _call_brain_step(w_high, frames_lived=2100 + f)
        g_low_vals.append(float(w_low.lc_state[3]))
        g_high_vals.append(float(w_high.lc_state[3]))

    print(f"  GIRK conductance after 15f decay: Low-NET={g_low_vals[-1]:.3f}, High-NET={g_high_vals[-1]:.3f}")
    assert g_high_vals[-1] > g_low_vals[-1] + 0.15, "NET saturation + [Ca]_high must prolong alpha2A-GIRK decay!"

    # Non-desensitization check: second late pulse still produces robust GIRK suppression
    for f in range(80):
        w_low.norepinephrine.fill(0.05)
        _call_brain_step(w_low, frames_lived=2200 + f)
    for f in range(15):
        w_low.norepinephrine.fill(1.0)
        _call_brain_step(w_low, frames_lived=2300 + f)
    assert w_low.lc_state[3] > 0.55 and w_low.lc_state[0] < 0.20, (
        f"Non-desensitizing alpha2A-GIRK failed on repeat pulse: g={w_low.lc_state[3]:.3f}, r={w_low.lc_state[0]:.3f}"
    )
    print(f"  ✅ Repeat agonist challenge maintained full non-desensitizing GIRK clamp (g={w_low.lc_state[3]:.3f})")


def test_3_ofc_acc_utility_hunger_and_escape_safeguards():
    print("\n--- Test 3: OFC/ACC Utility Arbiter, Hunger Safeguard & Sensor/Escape Exemption ---")
    _, _, w_ofc = _make_env(tier_idx=4)
    _, _, w_acc = _make_env(tier_idx=4)
    w_ofc.weights.fill(0.0)
    w_acc.weights.fill(0.0)

    for f in range(15):
        # Rewarded exploitation (OFC dominant)
        w_ofc.dopamine.fill(1.0)
        w_ofc.inputs[w_ofc.blueprint.idx_pain_int] = 0.0
        _call_brain_step(w_ofc, frames_lived=2000 + f)

        # Conflict / Omission / Pain (ACC dominant)
        w_acc.dopamine.fill(0.02)
        w_acc.lhb_state[3] = 1.2
        w_acc.inputs[w_acc.blueprint.idx_pain_int] = 0.9
        _call_brain_step(w_acc, frames_lived=2000 + f)

    print(f"  OFC mode: P_phasic={w_ofc.lc_state[4]:.3f}, gain_g={w_ofc.lc_state[8]:.3f}")
    print(f"  ACC mode: P_phasic={w_acc.lc_state[4]:.3f}, gain_g={w_acc.lc_state[8]:.3f}")
    assert w_ofc.lc_state[4] > 0.70 and w_ofc.lc_state[8] > 1.8, "OFC reward must drive Phasic mode & high gain g"
    assert w_acc.lc_state[4] < 0.30 and w_acc.lc_state[8] < 1.2, "ACC conflict must shift toward Tonic exploration & lower gain g"

    # Hunger-approach safeguard: hunger + visible/active reward keeps higher P_phasic than unrewarded hunger
    _, _, w_h_rew = _make_env(tier_idx=4)
    _, _, w_h_bare = _make_env(tier_idx=4)
    for w, da_v in ((w_h_rew, 0.85), (w_h_bare, 0.0)):
        w.weights.fill(0.0)
        w.satiety_ghrelin[0] = 0.90
        w.satiety_leptin[0] = 0.05
        for f in range(15):
            if w.blueprint.idx_hunger_hypothalamus >= 0:
                w.calcium[w.blueprint.idx_hunger_hypothalamus] = 0.85
            w.dopamine.fill(da_v)
            _call_brain_step(w, frames_lived=2000 + f)
    print(f"  Hunger+Reward P_phasic={w_h_rew.lc_state[4]:.3f} vs Unrewarded Starvation P_phasic={w_h_bare.lc_state[4]:.3f}")
    assert w_h_rew.lc_state[4] > w_h_bare.lc_state[4] + 0.25 and w_h_rew.lc_state[4] > 0.65

    # Motor / CPG / sensory / escape exemption from low gain g
    msc_node, _ = _find_msc_node(w_acc)
    w_acc.activations.fill(0.0)
    w_acc.refractory_timers.fill(0.0)
    w_acc.neuron_fatigue.fill(0.0)
    w_acc.inputs.fill(0.0)
    w_acc.inputs[msc_node] = 2.0
    _call_brain_step(w_acc, frames_lived=2030)
    assert w_acc.activations[msc_node] == 1.0, "Low tonic gain g must NOT suppress urgent dmSC predator escape!"


def test_4_dual_net_oct3_cort_and_dopegal_toxicity():
    print("\n--- Test 4: Dual NET/OCT3 CORT-Gated Clearance & MAO-A DOPEGAL Toxicity + NREM Wash ---")
    bp, _, worm = _make_env(tier_idx=4)
    worm.weights.fill(0.0)

    d_amyg = int(worm.node_to_domain[bp.idx_amygdala_cea])
    other_doms = [
        d for d in range(worm.num_domains)
        if d != d_amyg and d != int(worm.node_to_domain[bp.idx_amygdala_bla])
        and not bp.visual_domains_mask[d] and not bp.motor_domain_mask[d]
    ]
    assert len(other_doms) > 0, "Expected non-amygdala domains"
    d_other = other_doms[0]

    # High stress pain/depression elevates I_CORT (stronger 1.25x in Amygdala -> OCT3 blockade -> slower NE clearance!)
    worm.norepinephrine.fill(0.60)
    for f in range(5):
        worm.inputs[bp.idx_pain_int] = 1.0
        worm.lhb_state[3] = 1.2
        _call_brain_step(worm, frames_lived=2000 + f)
    print(f"  Stress NE retention: Amygdala={worm.norepinephrine[d_amyg]:.4f} vs Non-Amyg={worm.norepinephrine[d_other]:.4f}")
    assert worm.norepinephrine[d_amyg] > worm.norepinephrine[d_other] + 0.03, (
        "CORT blockade of OCT3 in amygdala must retain more extracellular NE than non-CORT domains!"
    )

    # Sustained hyper-adrenergic load accumulates toxic mitochondrial MAO-A DOPEGAL (> 6.0 uM), injuring neurons
    worm.reset()
    worm.weights.fill(0.0)
    d0 = d_amyg
    start_idx = int(bp.domain_offsets[d0])
    end_idx = int(bp.domain_offsets[d0 + 1]) if d0 + 1 < len(bp.domain_offsets) else bp.num_neurons
    sample_n = bp.flat_domains[start_idx]
    waste_before = float(worm.metabolic_waste[sample_n])

    for f in range(45):
        worm.norepinephrine.fill(1.60)
        _call_brain_step(worm, frames_lived=2000 + f)

    dop_peak = float(worm.dopegal[d0])
    waste_after = float(worm.metabolic_waste[sample_n])
    print(f"  Chronic hyper-NE MAO-A DOPEGAL={dop_peak:.2f} uM (tox>6.0), waste={waste_before:.3f}->{waste_after:.3f}")
    assert dop_peak > 6.0, f"Expected chronic hyper-NE DOPEGAL > 6.0 uM toxicity, got {dop_peak:.2f}"
    assert waste_after > waste_before, "Toxic DOPEGAL (>6 uM) must inflict mitochondrial oxidative waste injury!"

    # NREM glymphatic flush clears elevated DOPEGAL back toward 1.4 uM basal
    worm.vlpo_state[0] = 1
    worm.rem_ach[0] = 0.0
    worm.adenosine_pool[:] = 90.0
    worm.norepinephrine.fill(0.10)
    for f in range(25):
        worm.vlpo_state[0] = 1
        worm.rem_ach[0] = 0.0
        _call_brain_step(worm, frames_lived=2060 + f)
    print(f"  Post-NREM glymphatic DOPEGAL={worm.dopegal[d0]:.2f} uM (washed from {dop_peak:.2f} uM)")
    assert worm.dopegal[d0] < dop_peak - 2.0, "NREM glymphatic wash must clear toxic DOPEGAL!"


def test_5_rem_lc_silence_and_hobson_mccarley_cycle():
    print("\n--- Test 5: Strict 0.0 Hz LC Quiescence During REM & Hobson-McCarley Cycle ---")
    bp, _, worm = _make_env(tier_idx=4)
    worm.weights.fill(0.0)
    worm.vlpo_state[:3] = [1, 1, 1]
    worm.adenosine_pool[:] = 90.0
    worm.rem_ach[0] = 0.72
    worm.serotonin.fill(0.08)
    worm.norepinephrine.fill(0.28)
    worm.melatonin[0] = 0.8

    rem_frames = 0
    max_lc_in_rem = 0.0
    ne_history_rem = []
    returned_to_nrem = False

    for f in range(90):
        _call_brain_step(worm, frames_lived=2000 + f)
        if worm.vlpo_state[0] == 2:
            rem_frames += 1
            max_lc_in_rem = max(max_lc_in_rem, float(worm.lc_state[0]))
            ne_history_rem.append(float(np.mean(worm.norepinephrine)))
        elif rem_frames > 0 and worm.vlpo_state[0] == 1:
            returned_to_nrem = True
            break

    print(f"  REM duration={rem_frames}f, max LC firing in REM={max_lc_in_rem:.4f} Hz, "
          f"NE {ne_history_rem[0]:.3f}->{ne_history_rem[-1]:.3f}, returned_to_NREM={returned_to_nrem}")
    assert rem_frames >= 5, f"Expected sustained REM bout >= 5 frames, got {rem_frames}"
    assert max_lc_in_rem == 0.0, f"LC MUST be strictly 0.0 Hz in REM, got {max_lc_in_rem}"
    assert ne_history_rem[-1] < ne_history_rem[0], "NE must decay monotonically (no artificial REM bump) during REM!"
    assert returned_to_nrem, "Hobson-McCarley switch must still terminate REM back to NREM via DRN 5-HT + REM-off recovery!"


def test_6_beta2_lactate_consolidation_and_biphasic_cx43_switch():
    print("\n--- Test 6: Beta2-AR L-Lactate LTP Consolidation & Biphasic Cx43 Ser365/Ser368 Switch ---")
    bp, _, w_calm = _make_env(tier_idx=4)
    w_calm.weights.fill(0.0)
    lac_0 = float(w_calm.domain_lactate[0])
    w_calm.norepinephrine.fill(0.65)
    for f in range(12):
        _call_brain_step(w_calm, frames_lived=2000 + f)
    lac_after = float(w_calm.domain_lactate[0])
    print(f"  Acute NE beta2-AR glycogenolysis: L-lactate {lac_0:.3f} -> {lac_after:.3f}")
    assert lac_after > lac_0 + 0.05, "Acute NE must mobilize astrocytic beta2-AR L-lactate glycogenolysis!"
    assert w_calm.cx43_state[0, 0] > 0.70 and w_calm.cx43_state[0, 1] < 0.05, (
        "Acute healthy NE must keep Cx43 Ser365 phosphorylated/open!"
    )

    # Sustained adrenergic + CORT + metabolic stress dephosphorylates Ser365 -> Ser368/Tyr247 Firedoor + hemichannel leak
    _, _, w_overload = _make_env(tier_idx=4)
    w_overload.weights.fill(0.0)
    d_stress = int(w_overload.node_to_domain[bp.idx_amygdala_cea])
    for f in range(260):
        w_overload.norepinephrine.fill(1.60)
        w_overload.stomach[0] = 50.0  # Hypoglycemic challenge (<15%)
        w_overload.inputs[bp.idx_pain_int] = 1.0
        _call_brain_step(w_overload, frames_lived=2000 + f)

    s365 = float(w_overload.cx43_state[d_stress, 0])
    s368 = float(w_overload.cx43_state[d_stress, 1])
    hemi = float(w_overload.cx43_state[d_stress, 3])
    print(f"  Chronic overload Cx43[{d_stress}]: Ser365={s365:.3f}, Ser368={s368:.3f}, HemiLeak={hemi:.3f}")
    assert s365 < 0.25, f"Sustained stress must dephosphorylate Ser365 (<0.25), got {s365:.3f}"
    assert s368 > 0.30, f"Unmasked PKC must phosphorylate Ser368 (>0.30), got {s368:.3f}"
    assert hemi > 0.10, f"Firedoor closure must open leaky unopposed hemichannels (>0.10), got {hemi:.3f}"

    # Verify syncytium_step blocks K+ across that firedoor edge now
    adj = np.zeros((2, 2), dtype=np.int32)
    adj[0, 1] = adj[1, 0] = 1
    k_pair = np.array([8.0, 4.0], dtype=np.float64)
    cx_pair = np.array([w_overload.cx43_state[d_stress], [0.9, 0.0, 0.0, 0.0]], dtype=np.float64)
    syncytium_step(
        2, adj,
        np.zeros(2), np.zeros(2), np.array([1.6, 0.0]), np.zeros(2), np.zeros(2),
        np.array([1000.0]), 1000.0, np.array([0], dtype=np.int32), 1,
        np.array([0.1, 0.1]), 1.5, k_pair, np.array([4.0, 1.0]), np.array([2.0, 0.0]),
        None, cx_pair
    )
    assert k_pair[1] == 4.0, "Closed Ser368 Firedoor must quarantine K+ in syncytium_step!"

    # Verify beta2-AR L-lactate surge amplifies tagged late-phase LTP consolidation
    _, _, w_lac_lo = _make_env(tier_idx=4)
    _, _, w_lac_hi = _make_env(tier_idx=4)
    cog_dom = bp.domain_name_to_idx["VISUAL_CORTEX_L"]
    dom_nodes = [
        int(n) for n in bp.astrocyte_domains[cog_dom]
        if bp.node_biophysics_type[n] == 0
        and not bp.protected_nodes_mask[n]
        and bp.node_signs[n] > 0
        and w_lac_lo.allowed_node_mask[n]
        and w_lac_hi.allowed_node_mask[n]
    ]
    src_n = dst_n = -1
    for s in dom_nodes:
        for d_n in dom_nodes:
            if s != d_n and bp.flat_anatomy_mask[s * bp.num_neurons + d_n] > 0.0 and (
                bp.neuron_type[s] == 1 or bp.distance_buffer[s * bp.num_neurons + d_n] <= bp.r_max
            ):
                src_n, dst_n = s, d_n
                break
        if src_n >= 0:
            break
    assert src_n >= 0 and dst_n >= 0, "Could not find valid excitatory synapse in VISUAL_CORTEX_L"
    w_idx = src_n * bp.num_neurons + dst_n
    for w_env, lac_val in ((w_lac_lo, 1.50), (w_lac_hi, 3.20)):
        w_env.neuron_health[src_n] = 1.0
        w_env.neuron_health[dst_n] = 1.0
        w_env.weights.fill(0.0)
        w_env.weights[w_idx] = 0.25
        w_env.compile_sparse_matrices()
        w_env.synaptic_tags[w_idx] = 0.90
        w_env.domain_lactate[cog_dom] = lac_val
        w_env.dopamine.fill(0.80)
        w_env.acetylcholine.fill(0.80)
        _call_brain_step(w_env, frames_lived=2000)
    print(f"  Tagged LTP weight: basal Lac={w_lac_lo.weights[w_idx]:.6f} vs high beta2-Lac={w_lac_hi.weights[w_idx]:.6f}")
    assert w_lac_hi.weights[w_idx] > w_lac_lo.weights[w_idx], "Elevated L-lactate must boost tagged LTP consolidation!"


def test_7_34_gene_bounds_and_checkpoint_upgrade():
    print("\n--- Test 7: 42-Gene Genome Bounds (Genes 30-41) & Champion Checkpoint Compatibility ---")
    import os
    from systems.state_manager import _upgrade_physio_tail_if_compatible
    bp = OrganismBlueprint("species_org_v12.json")
    labels = bp.get_physio_labels()
    assert len(bp.physio_start) == 42, f"Expected 42 physio genes, got {len(bp.physio_start)}"
    assert len(bp.physio_min) == 42 and len(bp.physio_max) == 42
    assert len(labels) == 42, f"Expected 42 labels, got {len(labels)}"
    for g in range(30, 34):
        assert np.isclose(bp.physio_start[g], 1.00), f"Gene {g} default must be 1.00"
    assert np.isclose(bp.physio_start[34], 0.25), "Gene 34 (iSTDP rho_0) default must be 0.25"
    assert np.isclose(bp.physio_start[35], 1.00), "Gene 35 (Renshaw Feedback Gain) default must be 1.00"
    assert np.isclose(bp.physio_start[36], 2275.0), "Gene 36 (Homeostatic tau_i) default must be 2275.0"
    assert np.isclose(bp.physio_start[37], 0.12), "Gene 37 (Circadian Amp) default must be 0.12"
    for g in range(38, 42):
        assert np.isclose(bp.physio_start[g], 1.00), f"Gene {g} default must be 1.00"

    # Synthetic 30/34/36/38-gene -> 42-gene upgrade checks
    dna_30 = np.concatenate([np.zeros(bp.synapse_count), bp.physio_start[:30].copy()])
    upgraded_30 = _upgrade_physio_tail_if_compatible(dna_30, bp, bp.dna_length)
    assert len(upgraded_30) == bp.dna_length
    assert np.allclose(upgraded_30[-12:-8], 1.00)
    assert np.allclose(upgraded_30[-8:-4], [0.25, 1.00, 2275.0, 0.12])
    assert np.allclose(upgraded_30[-4:], 1.00)

    dna_34 = np.concatenate([np.zeros(bp.synapse_count), bp.physio_start[:34].copy()])
    upgraded_34 = _upgrade_physio_tail_if_compatible(dna_34, bp, bp.dna_length)
    assert len(upgraded_34) == bp.dna_length
    assert np.allclose(upgraded_34[-8:], [0.25, 1.00, 2275.0, 0.12, 1.00, 1.00, 1.00, 1.00])

    dna_36 = np.concatenate([np.zeros(bp.synapse_count), bp.physio_start[:36].copy()])
    upgraded_36 = _upgrade_physio_tail_if_compatible(dna_36, bp, bp.dna_length)
    assert len(upgraded_36) == bp.dna_length
    assert np.allclose(upgraded_36[-6:], [2275.0, 0.12, 1.00, 1.00, 1.00, 1.00])

    dna_38 = np.concatenate([np.zeros(bp.synapse_count), bp.physio_start[:38].copy()])
    upgraded_38 = _upgrade_physio_tail_if_compatible(dna_38, bp, bp.dna_length)
    assert len(upgraded_38) == bp.dna_length
    assert np.allclose(upgraded_38[-4:], [1.00, 1.00, 1.00, 1.00])

    bp_v12 = OrganismBlueprint("species_org_v12.json")
    for ckpt in [
        "champions/tier_0_best.npz",
        "champions/tier_1_best.npz",
        "champions/tier_2_best.npz",
        "champions/tier_3_best.npz",
        "champions/tier_4_best.npz",
        "champions/tier_5_best.npz",
    ]:
        if os.path.exists(ckpt):
            with np.load(ckpt, allow_pickle=False) as d:
                raw_dna = d["weights"] if "weights" in d else d["dna"]
            if len(raw_dna) < bp_v12.synapse_count:
                print(f"  [INFO] skipping pre-v12 topology checkpoint {ckpt} (len={len(raw_dna)} < {bp_v12.synapse_count})")
                continue
            up = _upgrade_physio_tail_if_compatible(raw_dna, bp_v12, bp_v12.dna_length)
            assert len(up) == bp_v12.dna_length, f"{ckpt} upgrade failed: {len(up)} != {bp_v12.dna_length}"
            phys = up[bp_v12.synapse_count:]
            assert np.all((phys >= bp_v12.physio_min) & (phys <= bp_v12.physio_max)), f"{ckpt} physio genes out of bounds"
            print(f"  ✅ {ckpt} ({len(raw_dna)}) validated as v12 genome ({len(up)})")


if __name__ == "__main__":
    test_1_tectal_stf_failure_and_lc_sensitization()
    test_2_alpha2a_girk_pause_net_decay_and_non_desensitization()
    test_3_ofc_acc_utility_hunger_and_escape_safeguards()
    test_4_dual_net_oct3_cort_and_dopegal_toxicity()
    test_5_rem_lc_silence_and_hobson_mccarley_cycle()
    test_6_beta2_lactate_consolidation_and_biphasic_cx43_switch()
    test_7_34_gene_bounds_and_checkpoint_upgrade()
    print("\n🎉 ALL 34-GENE NORADRENERGIC KINETICS & BIPHASIC CX43 TESTS PASSED!")

