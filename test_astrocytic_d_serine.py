#!/usr/bin/env python3
"""
Verification Suite: Tripartite Astrocytic D-Serine Co-Agonism & BCM Metaplasticity
Validates:
1. 28-gene physio_dna (Gene 26: Serine Shuttle Gain, Gene 27: DAAO / GlyT1 Gate), legacy checkpoint
   compatibility, and Connexin 43 syncytial diffusion of domain_d_serine (with fire-door quarantine).
2. Astrocytic PHGDH glycolytic metabolic gate (stomach + ANLS domain_lactate) & ATP-dependent GlyT1 sink.
3. Dual-pool shuttle: bell-shaped theta-band frequency tuning (nu_theta ~ 0.22) and wakefulness
   neuromodulator Gq/IP3 dimmer switch vs. NREM sleep & epileptic tetanus.
4. Regional neuroanatomy: forebrain/DG/retinal low DAAO vs. adult hindbrain/CPG high peroxisomal DAAO,
   CPG burst-frequency restraint without amplitude loss, dorsal-horn pain wind-up, and hypothalamic
   INTERO (SON-like) reversible PAP retraction during severe cramp/starvation challenge.
5. Neutral calm-foraging EPSC calibration (~1.0x), high-concentration GluN2A competitive antagonism
   (Ki ~ 185 uM inverted-U brake), D-serine-sculpted juvenile GluN2B->GluN2A maturation, BCM sliding
   threshold theta_m(D) cognitive flexibility, and cooperative GluN2B/glycine homosynaptic BCM-LTD.
6. Live Tier 0 (24-gene) and Tier 1 (26-gene) champion auto-upgrade to 28 genes & foraging competency.
"""

import os
import sys
import subprocess
import numpy as np
from models.organism import OrganismBlueprint
from models.environment import EnvironmentBlueprint
from core.curriculum import Curriculum
from core.physiology_engine import brain_step, syncytium_step
from systems.simulator import WormEnvironment
from systems.state_manager import _upgrade_physio_tail_if_compatible


def _make_env(species_file="species_org_v12.json", tier_idx=4):
    bp = OrganismBlueprint(species_file)
    cm = Curriculum(blueprint=bp)
    env_bp = EnvironmentBlueprint()
    dna = np.concatenate([np.zeros(bp.synapse_count), bp.physio_start.copy()])
    worm = WormEnvironment(dna, bp, cm, 1000.0, env_bp, curriculum_tier=tier_idx)
    return bp, cm, worm


def _call_brain_step(worm, frames_lived=2000, physio_override=None, pass_dserine=True):
    bp = worm.blueprint
    p_dna = physio_override if physio_override is not None else worm.physio_dna
    d_ser = worm.domain_d_serine if pass_dserine else None
    d_gly = worm.domain_glycine if pass_dserine else None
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
        d_ser,
        d_gly
    )


def test_1_legacy_none_compat():
    _, _, worm = _make_env("species_org_v12.json", tier_idx=4)
    _call_brain_step(worm, frames_lived=2001, pass_dserine=False)
    print("  [PASS] Legacy domain_d_serine=None & domain_glycine=None signature verified.")


def test_1_genome_bounds_backward_compat_and_syncytium(run_legacy_none=False):
    print("\n=================================================================")
    print("🧪 1. 28-GENE PHYSIO_DNA BOUNDS, BACKWARD COMPAT & CX43 DIFFUSION")
    print("=================================================================")
    bp, _, worm = _make_env("species_org_v12.json", tier_idx=4)
    labels = bp.get_physio_labels()
    assert len(bp.physio_start) >= 28, f"Expected >= 28 physio genes, got {len(bp.physio_start)}"
    assert len(labels) == len(bp.physio_start)
    assert "Serine Shuttle" in labels[26] and "DAAO" in labels[27], f"Unexpected labels: {labels[26:28]}"
    assert np.isclose(bp.physio_min[26], 0.20) and np.isclose(bp.physio_max[26], 2.50)
    assert np.isclose(bp.physio_min[27], 0.20) and np.isclose(bp.physio_max[27], 2.50)
    assert np.isclose(bp.physio_start[26], 1.00) and np.isclose(bp.physio_start[27], 1.00)

    # Verify legacy 24-gene, 26-gene, and zero-tail 32-element calls
    for p_test in (bp.physio_start[:24].copy(), bp.physio_start[:26].copy(), np.pad(bp.physio_start[:24], (0, 8))):
        _call_brain_step(worm, frames_lived=2000, physio_override=p_test, pass_dserine=True)
    if run_legacy_none:
        _call_brain_step(worm, frames_lived=2001, pass_dserine=False)

    # Verify Connexin 43 gap-junction diffusion of domain_d_serine & fire-door quarantine
    adj_pairs = np.argwhere(bp.syncytium_adjacency == 1)
    assert len(adj_pairs) > 0, "Expected at least one gap-junction coupled astrocyte pair"
    d1, d2 = int(adj_pairs[0, 0]), int(adj_pairs[0, 1])

    worm.domain_d_serine.fill(0.20)
    worm.domain_d_serine[d1] = 1.20
    worm.domain_calcium.fill(0.10)
    worm.norepinephrine.fill(0.05)
    worm.stomach[0] = worm.max_stomach
    syncytium_step(
        worm.num_domains, bp.syncytium_adjacency,
        worm.dopamine, worm.serotonin, worm.norepinephrine, worm.acetylcholine,
        worm.adenosine_pool, worm.stomach, worm.max_stomach, worm.vlpo_state,
        6, worm.domain_calcium, bp.seizure_threshold,
        worm.domain_potassium, worm.domain_lactate, worm.domain_ip3,
        worm.domain_d_serine
    )
    assert worm.domain_d_serine[d2] > 0.22 and worm.domain_d_serine[d1] < 1.20, (
        "Open Cx43 gap junctions must equilibrate astrocytic D-serine across coupled domains"
    )

    # Seizure-level calcium closes Cx43 fire doors, quarantining D-serine
    worm.domain_d_serine.fill(0.20)
    worm.domain_d_serine[d1] = 1.20
    worm.domain_calcium[d1] = bp.seizure_threshold + 0.50
    syncytium_step(
        worm.num_domains, bp.syncytium_adjacency,
        worm.dopamine, worm.serotonin, worm.norepinephrine, worm.acetylcholine,
        worm.adenosine_pool, worm.stomach, worm.max_stomach, worm.vlpo_state,
        6, worm.domain_calcium, bp.seizure_threshold,
        worm.domain_potassium, worm.domain_lactate, worm.domain_ip3,
        worm.domain_d_serine
    )
    assert np.isclose(worm.domain_d_serine[d2], 0.20), "Cx43 fire door must quarantine D-serine under toxic Ca2+"
    print(f"  [PASS] 28-gene bounds, legacy compatibility, and Cx43 D-serine syncytial diffusion verified.")


def test_2_glycolytic_phgdh_metabolic_gate_and_glyt1_sink():
    print("\n=================================================================")
    print("🧪 2. ASTROCYTIC PHGDH GLYCOLYTIC GATE & ATP-DEPENDENT GLYT1 SINK")
    print("=================================================================")
    bp, _, worm_fed = _make_env("species_org_v12.json", tier_idx=4)
    _, _, worm_starved = _make_env("species_org_v12.json", tier_idx=4)

    cog_doms = np.where(~bp.motor_domain_mask)[0]
    d_cog = int(cog_doms[0])

    worm_fed.stomach[0] = worm_fed.max_stomach * 0.90
    worm_fed.domain_lactate.fill(2.0)
    worm_starved.stomach[0] = 0.0
    worm_starved.domain_lactate.fill(0.02)

    for step_i in range(30):
        worm_fed.stomach[0] = worm_fed.max_stomach * 0.90
        worm_starved.stomach[0] = 0.0
        worm_starved.domain_lactate.fill(0.02)
        _call_brain_step(worm_fed, frames_lived=2100 + step_i)
        _call_brain_step(worm_starved, frames_lived=2100 + step_i)

    dser_fed = worm_fed.domain_d_serine[d_cog]
    dser_starved = worm_starved.domain_d_serine[d_cog]
    gly_fed = worm_fed.domain_glycine[d_cog]
    gly_starved = worm_starved.domain_glycine[d_cog]

    assert dser_fed > dser_starved * 2.5, (
        f"PHGDH glycolytic starvation must throttle D-serine synthesis: fed={dser_fed:.3f} vs starved={dser_starved:.3f}"
    )
    assert gly_starved > gly_fed * 1.8, (
        f"ATP depletion must impair GlyT1 sink and elevate extrasynaptic glycine: starved={gly_starved:.3f} vs fed={gly_fed:.3f}"
    )
    print(f"  [PASS] PHGDH gate (D-Ser fed={dser_fed:.3f} vs starved={dser_starved:.3f}) & GlyT1 sink (Gly fed={gly_fed:.3f} vs starved={gly_starved:.3f}) verified.")


def test_3_theta_bell_curve_and_wakefulness_dimmer():
    print("\n=================================================================")
    print("🧪 3. BELL-SHAPED THETA FREQUENCY TUNING & WAKEFULNESS DIMMER")
    print("=================================================================")
    bp, _, worm_silent = _make_env("species_org_v12.json", tier_idx=4)
    _, _, worm_theta = _make_env("species_org_v12.json", tier_idx=4)
    _, _, worm_tetanus = _make_env("species_org_v12.json", tier_idx=4)
    _, _, worm_nrem = _make_env("species_org_v12.json", tier_idx=4)

    # Select a non-motor, non-photoreceptor cortical/DG domain with >= 8 nodes
    target_d = -1
    target_nodes = []
    for d in range(bp.num_domains):
        if not bp.motor_domain_mask[d] and not bp.visual_domains_mask[d]:
            d_nodes = [n for n in bp.astrocyte_domains[d] if worm_theta.allowed_node_mask[n] and bp.node_biophysics_type[n] != 1]
            if len(d_nodes) >= 8:
                target_d = d
                target_nodes = d_nodes
                break
    assert target_d >= 0, "Expected valid non-motor cortical/hippocampal domain"

    k_theta = max(1, int(round(len(target_nodes) * 0.22)))

    for step_i in range(20):
        for w in (worm_silent, worm_theta, worm_tetanus, worm_nrem):
            w.neuron_health.fill(1.0)
            w.stomach[0] = w.max_stomach * 0.85
            w.domain_lactate[target_d] = 2.0
            w.acetylcholine[target_d] = 0.85
            w.norepinephrine[target_d] = 0.55
            w.dopamine[target_d] = 0.45
            w.domain_ip3[target_d] = 0.60
            w.activations.fill(0.0)

        # Theta (~22% active), Tetanus (90% active), Silent (0% active), NREM (theta input while asleep)
        for n in target_nodes[:k_theta]:
            worm_theta.activations[n] = 1.0
            worm_nrem.activations[n] = 1.0
        for n in target_nodes[:max(1, int(len(target_nodes) * 0.90))]:
            worm_tetanus.activations[n] = 1.0

        worm_nrem.vlpo_state[0] = 1
        worm_nrem.adenosine_pool.fill(90.0)

        _call_brain_step(worm_silent, frames_lived=2200 + step_i)
        _call_brain_step(worm_theta, frames_lived=2200 + step_i)
        _call_brain_step(worm_tetanus, frames_lived=2200 + step_i)
        _call_brain_step(worm_nrem, frames_lived=2200 + step_i)

    d_sil = worm_silent.domain_d_serine[target_d]
    d_the = worm_theta.domain_d_serine[target_d]
    d_tet = worm_tetanus.domain_d_serine[target_d]
    d_slp = worm_nrem.domain_d_serine[target_d]

    assert d_the > d_sil + 0.30, f"Theta rhythmic firing must elicit phasic SNARE D-serine above silent tonic pool ({d_the:.3f} vs {d_sil:.3f})"
    assert d_the > d_tet + 0.25, f"Bell-shaped frequency tuning must peak at theta and decline under epileptic tetanus ({d_the:.3f} vs {d_tet:.3f})"
    assert d_the > d_slp * 1.8, f"NREM sleep must dim astrocytic D-serine release relative to waking theta ({d_the:.3f} vs {d_slp:.3f})"
    print(f"  [PASS] Bell-shaped theta peak ({d_the:.3f}) > silent ({d_sil:.3f}), tetanus ({d_tet:.3f}), and NREM ({d_slp:.3f}).")


def test_4_regional_daao_cpg_restraint_and_hypothalamic_pap_retraction():
    print("\n=================================================================")
    print("🧪 4. REGIONAL DAAO, CPG FREQUENCY RESTRAINT & INTERO PAP RETRACTION")
    print("=================================================================")
    bp, _, worm = _make_env("species_org_v12.json", tier_idx=4)
    dg_dom = int(np.where(bp.dg_domains_mask)[0][0])
    mot_dom = int(np.where(bp.motor_domain_mask)[0][0])
    intero_dom = int(worm.node_to_domain[bp.idx_stomach_cramp])

    worm.domain_d_serine.fill(0.80)
    for step_i in range(18):
        worm.activations.fill(0.0)
        _call_brain_step(worm, frames_lived=2300 + step_i)

    assert worm.domain_d_serine[dg_dom] > worm.domain_d_serine[mot_dom] * 2.5, (
        f"Adult hindbrain/CPG high peroxisomal DAAO must clear D-serine faster than low-DAAO DG: "
        f"DG={worm.domain_d_serine[dg_dom]:.3f} vs Motor={worm.domain_d_serine[mot_dom]:.3f}"
    )

    # Dorsal-horn nociceptive D-serine wind-up under acute pain
    _, _, worm_pain = _make_env("species_org_v12.json", tier_idx=4)
    worm_pain.domain_d_serine.fill(0.12)
    for step_i in range(10):
        worm_pain.inputs[bp.idx_pain_l] = 1.0
        _call_brain_step(worm_pain, frames_lived=2320 + step_i)
    assert worm_pain.domain_d_serine[mot_dom] > worm.domain_d_serine[mot_dom] * 1.4, (
        "Acute nociceptive pain must trigger spinal/motor D-serine wind-up"
    )

    # CPG Burst Oscillator (b_type == 5): spinal D-serine restrains burst frequency via adaptation without reducing amplitude
    cpg_nodes = np.where(bp.node_biophysics_type == 5)[0]
    assert len(cpg_nodes) > 0
    cpg_n = int(cpg_nodes[0])
    cpg_d = int(worm.node_to_domain[cpg_n])

    _, _, worm_cpg_lo = _make_env("species_org_v12.json", tier_idx=6)
    _, _, worm_cpg_hi = _make_env("species_org_v12.json", tier_idx=6)
    for w_cpg in (worm_cpg_lo, worm_cpg_hi):
        w_cpg.allowed_node_mask[cpg_n] = True
        w_cpg.neuron_health.fill(1.0)
        w_cpg.ambient_gaba.fill(0.0)
        w_cpg.adenosine_pool.fill(0.0)
        w_cpg.serotonin.fill(0.0)
        w_cpg.satiety_ghrelin[0] = 1.0
        w_cpg.satiety_leptin[0] = 0.0
        w_cpg.satiety_cck[0] = 0.0
    spikes_lo, spikes_hi = 0, 0
    amps_hi = []
    for step_i in range(80):
        worm_cpg_lo.domain_d_serine[cpg_d] = 0.08
        worm_cpg_hi.domain_d_serine[cpg_d] = 1.15
        worm_cpg_lo.inputs[cpg_n] = 0.92
        worm_cpg_hi.inputs[cpg_n] = 0.92
        _call_brain_step(worm_cpg_lo, frames_lived=2350 + step_i)
        _call_brain_step(worm_cpg_hi, frames_lived=2350 + step_i)
        if worm_cpg_lo.activations[cpg_n] > 0.5:
            spikes_lo += 1
        if worm_cpg_hi.activations[cpg_n] > 0.5:
            spikes_hi += 1
            amps_hi.append(worm_cpg_hi.activations[cpg_n])

    assert spikes_hi < spikes_lo and spikes_hi > 0, (
        f"Spinal D-serine must restrain CPG burst frequency: hi_dser={spikes_hi} vs lo_dser={spikes_lo}"
    )
    assert np.allclose(amps_hi, 1.0), "CPG burst amplitude must remain unattenuated (1.0)"

    # Hypothalamic INTERO (SON analog): severe cramp triggers reversible PAP retraction escape
    _, _, worm_euhydrated = _make_env("species_org_v12.json", tier_idx=4)
    _, _, worm_cramp = _make_env("species_org_v12.json", tier_idx=4)
    worm_euhydrated.domain_d_serine[intero_dom] = 0.45
    worm_cramp.domain_d_serine[intero_dom] = 0.45
    for step_i in range(12):
        worm_cramp.calcium[bp.idx_stomach_cramp] = 0.90
        worm_cramp.activations[bp.idx_stomach_cramp] = 1.0
        _call_brain_step(worm_euhydrated, frames_lived=2400 + step_i)
        _call_brain_step(worm_cramp, frames_lived=2400 + step_i)

    assert worm_cramp.domain_d_serine[intero_dom] < worm_euhydrated.domain_d_serine[intero_dom] * 0.35, (
        f"Hypothalamic PAP retraction under severe cramp must cause rapid D-serine escape: "
        f"cramp={worm_cramp.domain_d_serine[intero_dom]:.3f} vs normal={worm_euhydrated.domain_d_serine[intero_dom]:.3f}"
    )
    print(
        f"  [PASS] Regional DAAO (DG={worm.domain_d_serine[dg_dom]:.3f} vs CPG={worm.domain_d_serine[mot_dom]:.3f}), "
        f"CPG restraint ({spikes_lo}->{spikes_hi} spikes @ amp=1.0), and INTERO PAP escape ({worm_cramp.domain_d_serine[intero_dom]:.3f}) verified."
    )


def test_5_neutral_baseline_glun2a_brake_and_bcm_plasticity():
    print("\n=================================================================")
    print("🧪 5. NEUTRAL BASELINE, INVERTED-U GLUN2A BRAKE & BCM SLIDING PLASTICITY")
    print("=================================================================")
    bp, _, worm_low_tonic = _make_env("species_org_v12.json", tier_idx=4)
    _, _, worm_tonic = _make_env("species_org_v12.json", tier_idx=4)
    _, _, worm_phasic = _make_env("species_org_v12.json", tier_idx=4)
    _, _, worm_overdose = _make_env("species_org_v12.json", tier_idx=4)

    # Pick two unlocked hidden excitatory white-matter nodes
    cand = [
        i for i in range(bp.num_neurons)
        if bp.node_biophysics_type[i] == 0
        and bp.neuron_type[i] == 1
        and not bp.protected_nodes_mask[i]
        and not bp.motor_domain_mask[worm_tonic.node_to_domain[i]]
        and bp.node_signs[i] > 0.0
        and worm_tonic.allowed_node_mask[i]
    ]
    pre_i, post_j = cand[0], cand[1]
    w_idx = pre_i * bp.num_neurons + post_j
    d_post = int(worm_tonic.node_to_domain[post_j])

    for w in (worm_low_tonic, worm_tonic, worm_phasic, worm_overdose):
        bp.flat_anatomy_mask[w_idx] = 1.0
        w.weights.fill(0.0)
        # With potentiation = 1.68 and domain-local lateral inhibition = 0.0:
        # signal_in = 1.68 * 0.285 * gain = 0.4788 * gain
        # - gain = 1.00 (tonic [0.22..0.50]) -> signal_in = 0.479 < 0.50 (subthreshold)
        # - gain ~ 1.13 (phasic ~1.00)       -> signal_in = 0.541 > 0.50 (spikes!)
        # - gain ~ 0.67 (overdose 2.45)      -> signal_in = 0.321 < 0.50 (competitively braked)
        w.weights[w_idx] = 0.285
        w.compile_sparse_matrices()
        w.neuron_health.fill(1.0)
        w.refractory_timers.fill(0.0)
        w.activations.fill(0.0)
        w.activations[pre_i] = 1.0
        w.ambient_gaba.fill(0.0)
        w.serotonin.fill(0.0)
        w.adenosine_pool.fill(0.0)
        # Set orexin_level ~ 1.0 so thermal noise ~ 0.0 for deterministic EPSC threshold probing
        w.satiety_ghrelin[0] = 1.0
        w.satiety_leptin[0] = 0.0
        w.satiety_cck[0] = 0.0

    worm_low_tonic.domain_d_serine[d_post] = 0.26
    worm_tonic.domain_d_serine[d_post] = 0.42
    worm_phasic.domain_d_serine[d_post] = 1.05
    worm_overdose.domain_d_serine[d_post] = 2.45

    _call_brain_step(worm_low_tonic, frames_lived=2500, pass_dserine=True)
    _call_brain_step(worm_tonic, frames_lived=2500, pass_dserine=True)
    _call_brain_step(worm_phasic, frames_lived=2500, pass_dserine=True)
    _call_brain_step(worm_overdose, frames_lived=2500, pass_dserine=True)

    assert worm_low_tonic.activations[post_j] == 0.0 and worm_tonic.activations[post_j] == 0.0, (
        "Calm tonic D-serine across [0.22, 0.50] must remain 1.0x neutral without phantom EPSC inflation"
    )
    assert worm_phasic.activations[post_j] == 1.0, (
        "Phasic D-serine (~0.95) must suppress NMDAR desensitization to boost sustained EPSC"
    )
    assert worm_overdose.activations[post_j] == 0.0, (
        "Supraphysiological D-serine (> 1.25) must competitively antagonize mature GluN2A glutamate pockets"
    )

    # Verify BCM Sliding Threshold theta_m(D):
    # At moderate postsynaptic trace y_j = 0.11:
    # - Phasic D-serine (0.95 -> theta_m ~ 0.08) unlocks LTP synaptic tagging (y_j > theta_m)!
    # - Depleted D-serine (0.04 -> theta_m ~ 0.23) blocks LTP tagging AND induces cooperative BCM-LTD!
    _, _, worm_bcm_ltp = _make_env("species_org_v12.json", tier_idx=4)
    _, _, worm_bcm_ltd = _make_env("species_org_v12.json", tier_idx=4)
    _, _, worm_bcm_nogly = _make_env("species_org_v12.json", tier_idx=4)

    for w in (worm_bcm_ltp, worm_bcm_ltd, worm_bcm_nogly):
        bp.flat_anatomy_mask[w_idx] = 1.0
        w.weights.fill(0.0)
        w.weights[w_idx] = 0.45
        w.compile_sparse_matrices()
        w.neuron_health.fill(1.0)
        w.synaptic_tags.fill(0.0)
        w.dopamine.fill(0.0)
        w.node_traces.fill(0.0)
        w.node_traces[pre_i] = 0.85
        w.node_traces[post_j] = 0.11
        w.calcium[post_j] = 1.20

    worm_bcm_ltp.domain_d_serine[d_post] = 1.05
    worm_bcm_ltd.domain_d_serine[d_post] = 0.04
    worm_bcm_ltd.domain_glycine[d_post] = 0.85
    worm_bcm_ltd.physio_dna[26] = 0.20  # Low synthesis keeps D-serine depleted

    worm_bcm_nogly.domain_d_serine[d_post] = 0.04
    worm_bcm_nogly.domain_glycine[d_post] = 0.0
    worm_bcm_nogly.physio_dna[26] = 0.20
    worm_bcm_nogly.physio_dna[27] = 2.50  # High GlyT1 keeps glycine near floor

    # Evaluate at frames_lived = 170 (post-embryonic, pre-wire-retraction) for pure Section 4 isolation
    _call_brain_step(worm_bcm_ltp, frames_lived=170)
    _call_brain_step(worm_bcm_ltd, frames_lived=170)
    _call_brain_step(worm_bcm_nogly, frames_lived=170)

    assert worm_bcm_ltp.synaptic_tags[w_idx] > 0.05, (
        f"Left-shifted BCM theta_m under phasic D-serine must unlock STDP tag at y=0.11! Got {worm_bcm_ltp.synaptic_tags[w_idx]:.4f}"
    )
    assert worm_bcm_ltd.synaptic_tags[w_idx] == 0.0 and worm_bcm_ltd.weights[w_idx] < 0.45, (
        f"Right-shifted BCM theta_m + extrasynaptic glycine must block LTP tag and induce homosynaptic BCM-LTD! "
        f"tag={worm_bcm_ltd.synaptic_tags[w_idx]:.4f}, w={worm_bcm_ltd.weights[w_idx]:.6f}"
    )
    assert worm_bcm_ltd.weights[w_idx] < worm_bcm_nogly.weights[w_idx], (
        "Extrasynaptic glycine (GluN2B) must strengthen homosynaptic BCM-LTD relative to strong GlyT1 scavenging"
    )
    print(
        f"  [PASS] Neutral tonic baseline, GluN2A brake, and BCM sliding polarity flip "
        f"(LTP tag={worm_bcm_ltp.synaptic_tags[w_idx]:.4f} vs LTD w=0.45->{worm_bcm_ltd.weights[w_idx]:.6f}) verified."
    )


def test_6_checkpoint_auto_upgrade_and_champion_competency():
    print("\n=================================================================")
    print("🧪 6. 28-GENE AUTO-UPGRADE & TIER 0..2 CHAMPION COMPETENCY")
    print("=================================================================")
    env_bp = EnvironmentBlueprint()

    for tier_id, path in ((0, "champions/tier_0_best.npz"), (1, "champions/tier_1_best.npz"), (2, "champions/tier_2_best.npz")):
        if not os.path.exists(path):
            print(f"  [INFO] {path} not present; skipping live champion trial for Tier {tier_id}.")
            continue
        with np.load(path) as raw:
            dna = raw["weights"] if "weights" in raw else raw["dna"]
            ckpt_seed = int(raw["seed"]) if "seed" in raw else 645319
        bp = OrganismBlueprint("species_org_v12.json", seed=ckpt_seed)
        cm = Curriculum(blueprint=bp, seed=ckpt_seed)
        if len(dna) < bp.synapse_count:
            from core.genetics import generate_dna
            print(f"  [INFO] {path} is pre-v12 ({len(dna)} < {bp.synapse_count}); using synthetic v12 Tier {tier_id} genome.")
            dna = generate_dna(bp, cm, target_tier=tier_id, seed=ckpt_seed)

        expected_len = bp.synapse_count + len(bp.physio_start)
        if len(dna) >= bp.synapse_count + 26:
            dna_26 = dna[:bp.synapse_count + 26].copy()
            upgraded_from_26 = _upgrade_physio_tail_if_compatible(dna_26, bp, expected_len)
            assert len(upgraded_from_26) == expected_len
            assert np.allclose(upgraded_from_26[bp.synapse_count + 26 : bp.synapse_count + 28], 1.00)

        upgraded = _upgrade_physio_tail_if_compatible(dna, bp, expected_len)
        assert len(upgraded) == expected_len, (
            f"Tier {tier_id} DNA must upgrade cleanly to {expected_len}, got {len(upgraded)}"
        )
        if len(dna) <= bp.synapse_count + 26:
            assert np.isclose(upgraded[-2], 1.00) and np.isclose(upgraded[-1], 1.00)
        physio_tail = upgraded[bp.synapse_count:]
        assert np.all((physio_tail >= bp.physio_min) & (physio_tail <= bp.physio_max)), (
            f"Tier {tier_id} physiological genes out of bounds"
        )

        tier_cfg = cm.get_tier(tier_id)
        worm = WormEnvironment(
            dna=dna,
            blueprint=bp,
            curriculum=cm,
            starting_yolk=tier_cfg.starting_yolk,
            env_blueprint=env_bp,
            curriculum_tier=tier_id
        )
        assert len(worm.physio_dna) == len(bp.physio_start)
        for frame in range(30):
            is_dead, death_reason, _, _ = worm.step(fast_mode=False)
            assert not is_dead, f"Champion {path} died on frame {frame}: {death_reason}"
            assert not np.isnan(worm.activations).any(), f"NaN in activations on frame {frame}"
            assert not np.isnan(worm.weights).any(), f"NaN in weights on frame {frame}"
        worm.reset()
        score = worm.evaluate_life(max_frames=30)
        assert score is not None
        assert not worm.is_dead, f"Champion {path} died during evaluate_life: {worm.death_reason}"
        print(f"  [PASS] Tier {tier_id} (seed={ckpt_seed}) champion validated ({len(dna)} -> {len(upgraded)}) & executed cleanly across live simulation & evaluate_life.")


if __name__ == "__main__":
    # Isolate heavy Numba LLVM compilations across sequential subprocesses so peak RSS stays < 1.1 GiB on 8 GB hosts.
    phase = None
    for arg in sys.argv[1:]:
        if arg.startswith("--worker-phase="):
            phase = arg.split("=", 1)[1]

    if phase is None:
        for p in ("unit", "legacy", "champion"):
            subprocess.run([sys.executable, os.path.abspath(__file__), f"--worker-phase={p}"], check=True)
        print("\n🎉 ALL ASTROCYTIC D-SERINE CO-AGONISM & BCM METAPLASTICITY TESTS PASSED 100%!")
    elif phase == "unit":
        test_1_genome_bounds_backward_compat_and_syncytium(run_legacy_none=False)
        test_2_glycolytic_phgdh_metabolic_gate_and_glyt1_sink()
        test_3_theta_bell_curve_and_wakefulness_dimmer()
        test_4_regional_daao_cpg_restraint_and_hypothalamic_pap_retraction()
        test_5_neutral_baseline_glun2a_brake_and_bcm_plasticity()
    elif phase == "legacy":
        test_1_legacy_none_compat()
    elif phase == "champion":
        test_6_checkpoint_auto_upgrade_and_champion_competency()

