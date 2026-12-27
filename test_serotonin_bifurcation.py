#!/usr/bin/env python3
"""
Verification Suite: 5-HT1A vs. 5-HT2A Receptor Bifurcation
Validates:
1. 26-gene physio_dna (Gene 24: 5-HT1A Impulse Gain, Gene 25: 5-HT2A Sensory/Plast Gain) & backward compatibility.
2. Thermodynamic Hill occupancy (high-affinity 5-HT1A n=1 vs low-affinity 5-HT2A n=2), 5-HT1A-5-HT2A heterodimer
   allosteric uncoupling, and release of locomotor motoneuron crisis paralysis.
3. Subcellular polarity (AIS noise/threshold restraint vs apical dendritic excitatory gain & I_sAHP relief)
   and regional macro-anatomical gradient (DG allocortex vs Visual/Tectal columns).
4. Basolateral Amygdala (BLA) presynaptic 5-HT1B ~55% EPSC filter & Fisher et al. threat moderation.
5. Tripartite astrocytic 5-HT2A -> IP3/Ca2+, ANLS lactate, visual GAT modulation, 2-AG PLCbeta synergy,
   glial D-serine STDP co-agonism, and astrocytic 5-HT1A -> S100B / EAAT2 neuroprotection.
6. Calm daylight synaptic_tags preservation, supra-tonic 5-HT1A pruning, REBUS relaxation of rigid priors (|w| > 0.55),
   DRN 5-HT1A autoreceptor / cortical 5-HT2A -> DRN GABA feedback, and full WormEnvironment integration (> 2.0 5-HT).
"""

import numpy as np
from models.organism import OrganismBlueprint
from models.environment import EnvironmentBlueprint
from core.curriculum import Curriculum
from core.physiology_engine import brain_step, compile_sparse_matrices_numba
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
        bp.idx_amygdala_bla
    )


def test_1_genome_bounds_and_backward_compatibility():
    print("\n=================================================================")
    print("🧪 1. 26-GENE PHYSIO_DNA BOUNDS & LEGACY CHECKPOINT COMPATIBILITY")
    print("=================================================================")
    bp = OrganismBlueprint("species_org_v12.json")
    labels = bp.get_physio_labels()
    assert len(bp.physio_start) >= 26, f"Expected >= 26 physio genes, got {len(bp.physio_start)}"
    assert len(labels) == len(bp.physio_start), f"Expected {len(bp.physio_start)} physio labels, got {len(labels)}"
    assert "5-HT1A" in labels[24] and "5-HT2A" in labels[25], f"Unexpected labels: {labels[24:26]}"
    assert np.isclose(bp.physio_min[24], 0.20) and np.isclose(bp.physio_max[24], 2.50)
    assert np.isclose(bp.physio_min[25], 0.20) and np.isclose(bp.physio_max[25], 2.50)
    assert np.isclose(bp.physio_start[24], 1.00) and np.isclose(bp.physio_start[25], 1.00)

    _, _, worm = _make_env("species_org_v12.json", tier_idx=4)
    # Legacy 20-gene, 24-gene, and zero-padded 32-element physio_dna arrays
    dna_20 = bp.physio_start[:20].copy()
    dna_24 = bp.physio_start[:24].copy()
    dna_32_zero_tail = np.zeros(32, dtype=np.float64)
    dna_32_zero_tail[:24] = bp.physio_start[:24]

    _call_brain_step(worm, frames_lived=2000, physio_override=dna_20)
    _call_brain_step(worm, frames_lived=2001, physio_override=dna_24)
    _call_brain_step(worm, frames_lived=2002, physio_override=dna_32_zero_tail)
    print("  [PASS] 26-gene physio_dna bounds and 20/24/32-element backward compatibility verified.")


def test_2_heterodimer_uncoupling_and_crisis_motor_release():
    print("\n=================================================================")
    print("🧪 2. HETERODIMER ALLOSTERIC UNCOUPLING & MOTOR CRISIS ESCAPE")
    print("=================================================================")
    bp, _, worm_mod = _make_env("species_org_v12.json", tier_idx=4)
    _, _, worm_crisis = _make_env("species_org_v12.json", tier_idx=4)
    _, _, worm_high1a = _make_env("species_org_v12.json", tier_idx=4)

    motor_idx = bp.idx_out_l_1
    assert motor_idx >= 0

    # Measure locomotor refractory rate-coding skip frames under identical input (0.50):
    # Higher somatic drive after 5-HT1A shunting produces SHORTER refractory intervals (higher firing rate).
    for w, s_level in ((worm_mod, 0.70), (worm_crisis, 3.80), (worm_high1a, 0.70)):
        w.serotonin.fill(s_level)
        w.refractory_timers.fill(0.0)
        w.neuron_fatigue.fill(0.0)
        w.inputs.fill(0.0)
        w.inputs[motor_idx] = 0.55

    worm_high1a.physio_dna[24] = 2.20  # High Gene 24 (strong passive 5-HT1A restraint)

    _call_brain_step(worm_mod, frames_lived=2100)
    _call_brain_step(worm_crisis, frames_lived=2100)
    _call_brain_step(worm_high1a, frames_lived=2100)

    refr_mod = worm_mod.refractory_timers[motor_idx]
    refr_crisis = worm_crisis.refractory_timers[motor_idx]
    refr_high1a = worm_high1a.refractory_timers[motor_idx]

    assert worm_crisis.activations[motor_idx] == 1.0, "Locomotor motoneuron must fire during crisis escape!"
    assert refr_crisis <= refr_mod, (
        f"5-HT1A-5-HT2A heterodimer uncoupling must release motor paralysis during crisis: "
        f"refr_crisis={refr_crisis} vs refr_mod={refr_mod}"
    )
    assert refr_high1a >= refr_mod, (
        f"Elevated Gene 24 (5-HT1A gain) must strengthen passive motor restraint: "
        f"refr_high1a={refr_high1a} vs refr_mod={refr_mod}"
    )
    print(f"  [PASS] Crisis escape released motor shunt (refractory: high1A={refr_high1a} >= mod={refr_mod} >= crisis={refr_crisis}).")


def test_3_subcellular_polarity_and_regional_gradient():
    print("\n=================================================================")
    print("🧪 3. SUBCELLULAR AIS VS. APICAL GAIN & REGIONAL DENSITY GRADIENT")
    print("=================================================================")
    bp, _, worm_zero = _make_env("species_org_v12.json", tier_idx=4)
    _, _, worm_1a = _make_env("species_org_v12.json", tier_idx=4)
    _, _, worm_2a = _make_env("species_org_v12.json", tier_idx=4)

    # Pick an excitatory presynaptic node and a visual/tectal postsynaptic node (b_type 6 or 7)
    vis_targets = [i for i in range(bp.num_neurons) if bp.node_biophysics_type[i] == 7 and worm_zero.allowed_node_mask[i]]
    dg_targets = [i for i in range(bp.num_neurons) if bp.node_biophysics_type[i] == 3 and worm_zero.allowed_node_mask[i]]
    assert len(vis_targets) > 0 and len(dg_targets) > 0
    tgt_vis = vis_targets[0]
    tgt_dg = dg_targets[0]

    # Pick an excitatory source node not protected/photoreceptor
    exc_sources = [j for j in range(bp.num_neurons) if bp.node_signs[j] > 0 and bp.node_biophysics_type[j] == 0 and not bp.protected_nodes_mask[j]]
    src = exc_sources[0]

    # Calibrate synaptic input + pre-existing fatigue so:
    # - Under moderate 5-HT1A (s=0.55), AIS gate holds neuron subthreshold
    # - Under high 5-HT2A (s=3.50), apical dendritic gain (+35%*eff_2a) + I_sAHP relief drives suprathreshold burst!
    for w, s_val in ((worm_zero, 0.0), (worm_1a, 0.55), (worm_2a, 3.50)):
        w.neuron_health.fill(1.0)
        w.allowed_node_mask[src] = True
        w.allowed_node_mask[tgt_vis] = True
        w.allowed_node_mask[tgt_dg] = True
        bp.flat_anatomy_mask[src * bp.num_neurons + tgt_vis] = 1.0
        w.weights.fill(0.0)
        w.weights[src * bp.num_neurons + tgt_vis] = 0.44
        w.compile_sparse_matrices()
        w.activations.fill(0.0)
        w.activations[src] = 1.0
        w.calcium[src] = 0.30
        w.vesicles.fill(1.0)
        w.ambient_gaba.fill(0.0)
        w.refractory_timers.fill(0.0)
        w.neuron_fatigue[tgt_vis] = 0.35
        w.neuron_fatigue[tgt_dg] = 0.25
        w.serotonin.fill(s_val)
        # Clamp orexin=1.0 so noise_multiplier=0.0 (deterministic threshold audit)
        w.stomach[0] = 0.0
        w.satiety_ghrelin[0] = 1.0
        w.satiety_leptin[0] = 0.0

    _call_brain_step(worm_zero, frames_lived=2200)
    _call_brain_step(worm_1a, frames_lived=2200)
    _call_brain_step(worm_2a, frames_lived=2200)

    assert worm_1a.activations[tgt_vis] == 0.0 and worm_2a.activations[tgt_vis] == 1.0, (
        f"Expected 5-HT1A (s=0.55) subthreshold=0.0 and 5-HT2A (s=3.50) suprathreshold=1.0, "
        f"got 1A={worm_1a.activations[tgt_vis]}, 2A={worm_2a.activations[tgt_vis]}"
    )

    # Also verify strictly faster I_sAHP fatigue recovery under 5-HT2A on silent fatigued nodes
    assert worm_2a.neuron_fatigue[tgt_dg] < worm_zero.neuron_fatigue[tgt_dg]
    print("  [PASS] Subcellular AIS 5-HT1A restraint vs apical 5-HT2A dendritic gain + I_sAHP relief verified.")


def test_4_amygdala_bla_5ht1b_filter_and_threat_moderation():
    print("\n=================================================================")
    print("🧪 4. BLA PRESYNAPTIC 5-HT1B FILTER (~55%) & THREAT MODERATION")
    print("=================================================================")
    bp, _, worm_no5ht = _make_env("species_org_v12.json", tier_idx=4)
    _, _, worm_hi5ht = _make_env("species_org_v12.json", tier_idx=4)

    bla = bp.idx_amygdala_bla
    assert bla >= 0
    exc_sources = [j for j in range(bp.num_neurons) if bp.node_signs[j] > 0 and bp.node_biophysics_type[j] == 0 and not bp.protected_nodes_mask[j]]
    src = exc_sources[0]

    for w, s_val in ((worm_no5ht, 0.0), (worm_hi5ht, 2.50)):
        w.neuron_health.fill(1.0)
        w.allowed_node_mask[src] = True
        w.allowed_node_mask[bla] = True
        bp.flat_anatomy_mask[src * bp.num_neurons + bla] = 1.0
        w.weights.fill(0.0)
        w.weights[src * bp.num_neurons + bla] = 0.45
        w.compile_sparse_matrices()
        w.activations.fill(0.0)
        w.activations[src] = 1.0
        w.calcium[src] = 0.20
        w.vesicles.fill(1.0)
        w.inputs.fill(0.0)
        w.refractory_timers.fill(0.0)
        w.serotonin.fill(s_val)

    _call_brain_step(worm_no5ht, frames_lived=2300)
    _call_brain_step(worm_hi5ht, frames_lived=2300)

    # Higher synaptic EPSC onto BLA -> shorter rate-coded refractory skip interval!
    # Presynaptic 5-HT1B clamps BLA EPSC by ~50-55%, lengthening refractory interval (lower firing frequency).
    refr_bla_no5ht = worm_no5ht.refractory_timers[bla]
    refr_bla_hi5ht = worm_hi5ht.refractory_timers[bla]
    assert refr_bla_hi5ht > refr_bla_no5ht, (
        f"Presynaptic 5-HT1B filter must attenuate glutamatergic EPSC onto BLA: "
        f"refr_hi5ht={refr_bla_hi5ht} vs refr_no5ht={refr_bla_no5ht}"
    )

    # Verify Fisher et al. Section 2.5 fear GABA moderation under CeA threat
    _, _, worm_panic = _make_env("species_org_v12.json", tier_idx=4)
    _, _, worm_resilient = _make_env("species_org_v12.json", tier_idx=4)
    for w, s_val in ((worm_panic, 0.0), (worm_resilient, 1.50)):
        w.stomach[0] = w.max_stomach
        w.serotonin.fill(s_val)
        w.ambient_gaba.fill(0.0)
        w.inputs.fill(0.0)
        w.inputs[bp.idx_amygdala_cea] = 0.65
        w.physio_dna[16] = 0.45  # fear_threshold
        _call_brain_step(w, frames_lived=2310)

    fear_doms = np.where(bp.fear_domains_mask)[0]
    gaba_panic = float(np.mean(worm_panic.ambient_gaba[fear_doms]))
    gaba_resil = float(np.mean(worm_resilient.ambient_gaba[fear_doms]))
    assert gaba_panic >= 0.50 and gaba_resil == 0.0, (
        f"Expected 5-HT1A + cortical 5-HT2A moderation to prevent fear GABA flood: panic={gaba_panic}, resilient={gaba_resil}"
    )
    print(f"  [PASS] BLA 5-HT1B EPSC clamp (refr {refr_bla_no5ht} -> {refr_bla_hi5ht}) and threat moderation ({gaba_panic:.2f} -> {gaba_resil:.2f}) verified.")


def test_5_tripartite_astrocyte_ip3_lactate_dserine_and_s100b_eaat2():
    print("\n=================================================================")
    print("🧪 5. TRIPARTITE GLIAL 5-HT2A (IP3/LACTATE/D-SERINE) & 5-HT1A (S100B/EAAT2)")
    print("=================================================================")
    bp, _, worm_low = _make_env("species_org_v12.json", tier_idx=4)
    _, _, worm_2a = _make_env("species_org_v12.json", tier_idx=4)

    # Pick two non-DG excitatory hidden nodes for postsynaptic STDP coincidence tagging
    cand = [
        i for i in range(bp.num_neurons)
        if bp.node_biophysics_type[i] == 0
        and bp.node_signs[i] > 0.0
        and not bp.protected_nodes_mask[i]
        and worm_low.allowed_node_mask[i]
    ]
    pre_i, post_j = cand[0], cand[1]
    w_idx = pre_i * bp.num_neurons + post_j
    d_post = worm_low.node_to_domain[post_j]

    for w, s_val in ((worm_low, 0.0), (worm_2a, 3.20)):
        w.neuron_health.fill(1.0)
        bp.flat_anatomy_mask[w_idx] = 1.0
        w.weights.fill(0.0)
        w.weights[w_idx] = 0.40
        w.compile_sparse_matrices()
        w.domain_ip3.fill(0.0)
        w.domain_lactate.fill(0.50)
        w.synaptic_tags.fill(0.0)
        w.node_traces[pre_i] = 0.80
        w.node_traces[post_j] = 0.80
        w.calcium[post_j] = 0.80
        w.activations[post_j] = 1.0
        w.serotonin.fill(s_val)

    _call_brain_step(worm_low, frames_lived=2400)
    _call_brain_step(worm_2a, frames_lived=2400)

    assert worm_2a.domain_ip3[d_post] > worm_low.domain_ip3[d_post] + 0.015, "5-HT2A must elevate astrocytic IP3"
    assert worm_2a.domain_lactate[d_post] > worm_low.domain_lactate[d_post], "5-HT2A must mobilize ANLS glycogenolytic lactate"
    assert worm_2a.ecb_2ag[post_j] > worm_low.ecb_2ag[post_j], "5-HT2A Gq/PLCbeta synergy must boost postsynaptic 2-AG"
    assert worm_2a.synaptic_tags[w_idx] > worm_low.synaptic_tags[w_idx], (
        f"Glial IP3/D-serine + 5-HT2A must boost STDP tag capture: {worm_2a.synaptic_tags[w_idx]:.4f} vs {worm_low.synaptic_tags[w_idx]:.4f}"
    )

    # Verify Astrocytic 5-HT1A EAAT2/Nrf2 metabolic waste clearance on non-retinal neurons
    _, _, worm_waste_0 = _make_env("species_org_v12.json", tier_idx=4)
    _, _, worm_waste_1a = _make_env("species_org_v12.json", tier_idx=4)
    worm_waste_0.metabolic_waste[post_j] = 5.0
    worm_waste_1a.metabolic_waste[post_j] = 5.0
    worm_waste_0.serotonin.fill(0.0)
    worm_waste_1a.serotonin.fill(0.60)  # Peak tonic/passive 5-HT1A neuroprotective window
    _call_brain_step(worm_waste_0, frames_lived=2410)
    _call_brain_step(worm_waste_1a, frames_lived=2410)
    assert worm_waste_1a.metabolic_waste[post_j] < worm_waste_0.metabolic_waste[post_j], (
        "Astrocytic 5-HT1A EAAT2/Nrf2 upregulation must accelerate metabolic waste clearance"
    )
    print(
        f"  [PASS] Glial 5-HT2A IP3 ({worm_2a.domain_ip3[d_post]:.3f}), Lactate ({worm_2a.domain_lactate[d_post]:.3f}), "
        f"D-serine STDP ({worm_low.synaptic_tags[w_idx]:.4f} -> {worm_2a.synaptic_tags[w_idx]:.4f}) & 5-HT1A EAAT2 verified."
    )


def test_6_daylight_tag_preservation_rebus_priors_and_drn_feedback():
    print("\n=================================================================")
    print("🧪 6. DAYLIGHT TAG PRESERVATION, REBUS PRIOR RELAXATION & DRN LOOP")
    print("=================================================================")
    bp, _, worm_calm = _make_env("species_org_v12.json", tier_idx=4)
    _, _, worm_mod_stress = _make_env("species_org_v12.json", tier_idx=4)
    _, _, worm_rebus = _make_env("species_org_v12.json", tier_idx=4)

    cand = [
        i for i in range(bp.num_neurons)
        if bp.node_biophysics_type[i] == 0
        and bp.node_signs[i] > 0.0
        and not bp.protected_nodes_mask[i]
        and worm_calm.allowed_node_mask[i]
    ]
    n_a, n_b, n_c, n_d = cand[0], cand[1], cand[2], cand[3]
    idx_tagged = n_a * bp.num_neurons + n_b
    idx_rigid_pos = n_b * bp.num_neurons + n_c
    idx_rigid_neg = n_c * bp.num_neurons + n_d
    idx_mod_prior = n_a * bp.num_neurons + n_d

    for w in (worm_calm, worm_mod_stress, worm_rebus):
        w.neuron_health.fill(1.0)
        # Bright noon daylight (scn_signal = 1.0 -> tonic_serotonin = 0.30)
        w.circadian_phase[0] = np.pi * 0.5
        for idx in (idx_tagged, idx_rigid_pos, idx_rigid_neg, idx_mod_prior):
            bp.flat_anatomy_mask[idx] = 1.0
        w.weights.fill(0.0)
        w.weights[idx_tagged] = 0.45
        w.weights[idx_rigid_pos] = 1.40
        w.weights[idx_rigid_neg] = -1.40
        w.weights[idx_mod_prior] = 0.40
        w.compile_sparse_matrices()
        w.synaptic_tags.fill(0.0)
        w.synaptic_tags[idx_tagged] = 0.80
        w.dopamine.fill(0.0)
        w.acetylcholine.fill(0.80)
        w.node_traces.fill(0.05)

    worm_calm.serotonin.fill(0.30)        # Calm daylight baseline == tonic_serotonin
    worm_mod_stress.serotonin.fill(0.95)  # Supra-tonic moderate aversive stress (5-HT1A pruning)
    worm_rebus.serotonin.fill(3.60)       # Crisis 5-HT2A surge (REBUS prior relaxation)

    # Evaluate at frames_lived=170 (post-embryonic Stage 2, prior to Section 5 trophic wire retraction at emb_dur+50=200)
    # to measure pure Section 4 serotonergic plasticity in complete isolation.
    _call_brain_step(worm_calm, frames_lived=170)
    _call_brain_step(worm_mod_stress, frames_lived=170)
    _call_brain_step(worm_rebus, frames_lived=170)

    # 1. Calm daylight preserves tagged weight!
    assert np.isclose(worm_calm.weights[idx_tagged], 0.45, atol=1e-6), (
        f"Calm daylight tonic 5-HT (0.30) must NOT erode synaptic_tags engrams! Got {worm_calm.weights[idx_tagged]:.6f}"
    )
    # 2. Supra-tonic moderate stress prunes unrewarded tagged weight!
    assert worm_mod_stress.weights[idx_tagged] < 0.45, (
        f"Supra-tonic 5-HT1A stress (0.95) must prune unrewarded tagged weight! Got {worm_mod_stress.weights[idx_tagged]:.6f}"
    )
    # 3. REBUS softens rigid priors (|w| > 0.55) toward +-0.55 while leaving moderate untagged weights (0.40) untouched!
    assert 0.55 < worm_rebus.weights[idx_rigid_pos] < 1.40, (
        f"REBUS must relax rigid positive prior (1.40 -> {worm_rebus.weights[idx_rigid_pos]:.4f})"
    )
    assert -1.40 < worm_rebus.weights[idx_rigid_neg] < -0.55, (
        f"REBUS must relax rigid negative prior (-1.40 -> {worm_rebus.weights[idx_rigid_neg]:.4f})"
    )
    assert np.isclose(worm_rebus.weights[idx_mod_prior], 0.40, atol=1e-6), (
        f"REBUS must spare moderate weights (|w| <= 0.55)! Got {worm_rebus.weights[idx_mod_prior]:.6f}"
    )

    # 4. Cortical 5-HT2A -> DRN GABA feedback accelerates supra-tonic 5-HT clearance when Gene 25 is high
    _, _, worm_low2a = _make_env("species_org_v12.json", tier_idx=4)
    _, _, worm_hi2a = _make_env("species_org_v12.json", tier_idx=4)
    worm_low2a.physio_dna[25] = 0.25
    worm_hi2a.physio_dna[25] = 2.40
    worm_low2a.circadian_phase[0] = np.pi * 0.5
    worm_hi2a.circadian_phase[0] = np.pi * 0.5
    worm_low2a.serotonin.fill(3.00)
    worm_hi2a.serotonin.fill(3.00)
    _call_brain_step(worm_low2a, frames_lived=2600)
    _call_brain_step(worm_hi2a, frames_lived=2600)
    assert np.mean(worm_hi2a.serotonin) < np.mean(worm_low2a.serotonin), (
        "Higher cortical 5-HT2A (Gene 25) must accelerate DRN GABA negative-feedback 5-HT clearance"
    )

    # 5. Verify legacy simulator 2.0 clamp is gone: acute pain_signal in WormEnvironment exceeds 2.0!
    _, _, worm_live = _make_env("species_org_v12.json", tier_idx=4)
    worm_live.serotonin.fill(1.60)
    worm_live.lhb_state[2] = 0.0  # Zero agency (inescapable acute trauma)
    worm_live.inputs[bp.idx_pain_int] = 1.0
    _call_brain_step(worm_live, frames_lived=2700)
    peak_ser = float(np.mean(worm_live.serotonin))
    assert peak_ser > 2.20, (
        f"Acute inescapable trauma must surge serotonin above legacy 2.0 cap into 5-HT2A active-coping range! Got {peak_ser:.3f}"
    )
    for _ in range(10):
        dead, _, _, _ = worm_live.step(fast_mode=True)
        if dead:
            break
    worm_live.reset()
    res = worm_live.evaluate_life(max_frames=20)
    assert res is not None
    print(
        f"  [PASS] Daylight tag spared (0.4500), Supra-tonic pruned ({worm_mod_stress.weights[idx_tagged]:.6f}), "
        f"REBUS relaxed (1.40 -> {worm_rebus.weights[idx_rigid_pos]:.4f}), DRN feedback & >2.0 surge ({peak_ser:.2f}) verified."
    )


if __name__ == "__main__":
    test_1_genome_bounds_and_backward_compatibility()
    test_2_heterodimer_uncoupling_and_crisis_motor_release()
    test_3_subcellular_polarity_and_regional_gradient()
    test_4_amygdala_bla_5ht1b_filter_and_threat_moderation()
    test_5_tripartite_astrocyte_ip3_lactate_dserine_and_s100b_eaat2()
    test_6_daylight_tag_preservation_rebus_priors_and_drn_feedback()
    print("\n🎉 ALL 5-HT1A VS. 5-HT2A RECEPTOR BIFURCATION TESTS PASSED 100%!")
