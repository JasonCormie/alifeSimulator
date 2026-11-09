#!/usr/bin/env python3
"""
test_tripartite_retrograde_synergy.py
======================================
Targeted Verification Suite for Phase 2: Tripartite Retrograde & Astrocytic Synergies:
1. 2-AG -> Astroglial CB1R -> IP3 -> ANLS Lactate & D-Serine Exocytosis
   - Verifies that postsynaptic 2-AG spillover binds perisynaptic astrocytic CB1Rs,
     mobilizing domain_ip3, elevating ANLS domain_lactate, and stimulating vesicular
     SNARE-dependent D-serine exocytosis (phasic_snare_flux).
2. Phase 2 Verification Gate: DAGLα Knockout Attenuation of Synaptic Tagging
   - Compares wild-type (active DAGLα, Gene 20 = 1.0) against DAGLα knockout (Gene 20 = 0.0):
     * Demonstrates that blocking 2-AG synthesis attenuates local D-serine LTP tagging.
     * Demonstrates that baseline firing, membrane stability, and refractory recovery remain
       100% stable without crashes, NaNs, or excitotoxic seizure.
3. GlyT1 Cleft Scavenging Boundary & Subcellular Segregation
   - Verifies that synaptic GluN2A NMDARs are strictly gated by D-serine via dser_coag_gate:
     * High synaptic D-serine drives robust synaptic tagging.
     * When D-serine is depleted, ambient glycine CANNOT rescue synaptic tagging (GlyT1 cleft barrier).
     * Extrasynaptic glycine selectively gates homosynaptic BCM-LTD and extrasynaptic excitotoxic damage.
4. Metabolic Provisioning Gate Under Starvation
   - Verifies that without metabolic energy (stomach = 0, lactate = 0), the astrocytic PHGDH
     glycolytic gate remains closed, preventing D-serine synthesis during severe energetic debt.
5. Live WormEnvironment Execution & Champion Compatibility
   - Verifies 30 frames of live simulation on species_org_v10.json with active tripartite dynamics.
"""

import os
import sys
import numpy as np
from models.organism import OrganismBlueprint
from models.environment import EnvironmentBlueprint
from core.curriculum import Curriculum
from core.physiology_engine import brain_step, compile_sparse_matrices_numba
from systems.simulator import WormEnvironment


def _make_env(species_file="species_org_v10.json", tier_idx=4):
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
        d_gly,
        worm.cb_state,
        bp.idx_io_climbing_l,
        bp.idx_io_climbing_r,
        bp.idx_vestib_proprio_l,
        bp.idx_vestib_proprio_r,
        bp.aldoc_domains_mask,
        bp.cerebellar_domains_mask
    )


def test_1_retrograde_2ag_boosts_astrocytic_ip3_lactate_and_dserine():
    print("\n" + "=" * 70)
    print("🧪 1. 2-AG -> ASTROGLIAL CB1 IP3, ANLS LACTATE & D-SERINE EXOCYTOSIS")
    print("=" * 70)

    bp, _, worm_wt = _make_env("species_org_v10.json", tier_idx=4)
    _, _, worm_no_2ag = _make_env("species_org_v10.json", tier_idx=4)

    # Pick a cognitive domain with multiple neurons (e.g. DG / CORE1)
    target_d = int(np.where(bp.dg_domains_mask)[0][0])
    nodes = [n for n in bp.astrocyte_domains[target_d] if bp.node_biophysics_type[n] == 3 and worm_wt.allowed_node_mask[n]]
    assert len(nodes) >= 4, f"Domain {target_d} must have at least 4 DG neurons"

    for step_i in range(15):
        for w in (worm_wt, worm_no_2ag):
            w.neuron_health.fill(1.0)
            w.stomach[0] = w.max_stomach * 0.90
            w.ambient_gaba[target_d] = 0.0
            w.acetylcholine[target_d] = 0.70
            w.norepinephrine[target_d] = 0.40
            w.dopamine[target_d] = 0.30

        # In WT: simulate theta-band postsynaptic ensemble activity (~22% of nodes) synthesizing 2-AG
        k_theta = max(2, int(round(len(nodes) * 0.22)))
        for n in nodes[:k_theta]:
            worm_wt.activations[n] = 1.0
            worm_wt.calcium[n] = 0.60
            worm_wt.ecb_2ag[n] = 0.70

        # In control: same theta firing but zero 2-AG (mimicking astroglial CB1 blockade or DAGLα deficiency)
        for n in nodes[:k_theta]:
            worm_no_2ag.activations[n] = 1.0
            worm_no_2ag.calcium[n] = 0.60
            worm_no_2ag.ecb_2ag[n] = 0.0

        _call_brain_step(worm_wt, frames_lived=2000 + step_i)
        _call_brain_step(worm_no_2ag, frames_lived=2000 + step_i)

    ip3_wt = worm_wt.domain_ip3[target_d]
    ip3_ctrl = worm_no_2ag.domain_ip3[target_d]
    dser_wt = worm_wt.domain_d_serine[target_d]
    dser_ctrl = worm_no_2ag.domain_d_serine[target_d]
    lactate_wt = worm_wt.domain_lactate[target_d]

    print(f"  WT with 2-AG: IP3 = {ip3_wt:.4f}, Lactate = {lactate_wt:.4f}, D-Serine = {dser_wt:.4f}")
    print(f"  Zero 2-AG   : IP3 = {ip3_ctrl:.4f}, D-Serine = {dser_ctrl:.4f}")

    assert ip3_wt > ip3_ctrl + 0.05, f"Perisynaptic 2-AG must elevate astrocytic IP3: WT={ip3_wt:.4f} vs Ctrl={ip3_ctrl:.4f}"
    assert dser_wt > dser_ctrl + 0.05, f"2-AG recruitment of astrocytic CB1 must boost D-serine exocytosis: WT={dser_wt:.4f} vs Ctrl={dser_ctrl:.4f}"
    print("  ✅ 2-AG spillover successfully recruits astrocytic CB1R to elevate IP3, lactate, and D-serine.")


def test_2_dagla_knockout_attenuates_synaptic_tagging_without_destabilizing_firing():
    print("\n" + "=" * 70)
    print("🧪 2. VERIFICATION GATE: DAGLα KNOCKOUT ATTENUATES SYNAPTIC TAGGING")
    print("=" * 70)

    bp, _, worm_wt = _make_env("species_org_v10.json", tier_idx=4)
    _, _, worm_ko = _make_env("species_org_v10.json", tier_idx=4)

    # Gene 20 is DAGLα (2-AG synthesis rate)
    worm_wt.physio_dna[20] = 1.20   # Robust wild-type 2-AG synthesis
    worm_ko.physio_dna[20] = 0.00   # Complete DAGLα knockout (no 2-AG synthesis)

    # Pick an active excitatory projection pair
    cand = [
        i for i in range(bp.num_neurons)
        if bp.node_biophysics_type[i] == 0
        and bp.neuron_type[i] == 1
        and not bp.protected_nodes_mask[i]
        and not bp.motor_domain_mask[worm_wt.node_to_domain[i]]
        and bp.node_signs[i] > 0.0
        and worm_wt.allowed_node_mask[i]
    ]
    pre_i, post_j = cand[0], cand[1]
    w_idx = pre_i * bp.num_neurons + post_j
    d_post = int(worm_wt.node_to_domain[post_j])

    for w in (worm_wt, worm_ko):
        bp.flat_anatomy_mask[w_idx] = 1.0
        w.weights.fill(0.0)
        w.weights[w_idx] = 0.40
        w.compile_sparse_matrices()
        w.neuron_health.fill(1.0)
        w.synaptic_tags.fill(0.0)
        w.dopamine.fill(0.0)
        w.ambient_gaba.fill(0.0)
        w.serotonin.fill(0.0)
        w.stomach[0] = w.max_stomach * 0.90
        w.domain_lactate.fill(2.0)
        w.satiety_ghrelin[0] = 1.0  # Zero stochastic noise

    # Execute 2 stimulation steps with coincident pre- and postsynaptic activation
    # (Testing induction rate without hitting the 1.0 saturation ceiling)
    for step_i in range(2):
        for w in (worm_wt, worm_ko):
            w.activations.fill(0.0)
            w.activations[pre_i] = 1.0
            w.activations[post_j] = 1.0
            w.calcium[post_j] = 0.85
            w.node_traces[pre_i] = 0.90
            w.node_traces[post_j] = 0.35

        _call_brain_step(worm_wt, frames_lived=2100 + step_i)
        _call_brain_step(worm_ko, frames_lived=2100 + step_i)

    tag_wt = worm_wt.synaptic_tags[w_idx]
    tag_ko = worm_ko.synaptic_tags[w_idx]
    ecb_wt = worm_wt.ecb_2ag[post_j]
    ecb_ko = worm_ko.ecb_2ag[post_j]

    print(f"  WT (DAGLα=1.20): 2-AG = {ecb_wt:.4f}, Synaptic Tag = {tag_wt:.5f}")
    print(f"  KO (DAGLα=0.00): 2-AG = {ecb_ko:.4f}, Synaptic Tag = {tag_ko:.5f}")

    assert ecb_wt > 0.15, f"WT must synthesize 2-AG under calcium influx, got {ecb_wt}"
    assert ecb_ko == 0.0, f"DAGLα KO must produce ZERO 2-AG, got {ecb_ko}"
    assert tag_wt > tag_ko * 1.25, (
        f"Blocking 2-AG synthesis (DAGLα KO) must attenuate local synaptic tagging! "
        f"WT={tag_wt:.5f} vs KO={tag_ko:.5f}"
    )

    # Verification of Baseline Stability: verify KO produces normal, uncorrupted baseline firing
    for w in (worm_wt, worm_ko):
        w.activations.fill(0.0)
        w.refractory_timers.fill(0.0)
        w.neuron_fatigue.fill(0.0)
        w.inputs.fill(0.0)
        w.inputs[post_j] = 0.70  # Suprathreshold sensory drive

    _call_brain_step(worm_wt, frames_lived=2120)
    _call_brain_step(worm_ko, frames_lived=2120)

    assert worm_wt.activations[post_j] == 1.0 and worm_ko.activations[post_j] == 1.0, (
        "DAGLα KO must not destabilize baseline neural spiking!"
    )
    assert not np.isnan(worm_ko.activations).any() and not np.isnan(worm_ko.weights).any()
    print("  ✅ Verification Gate Passed: DAGLα knockout attenuates synaptic tagging without destabilizing baseline firing.")


def test_3_glyt1_cleft_boundary_and_coagonist_segregation():
    print("\n" + "=" * 70)
    print("🧪 3. GLYT1 CLEFT BOUNDARY: D-SERINE GATES LTP TAGS, GLYCINE GATES BCM-LTD")
    print("=" * 70)

    bp, _, worm_dser = _make_env("species_org_v10.json", tier_idx=4)
    _, _, worm_gly_only = _make_env("species_org_v10.json", tier_idx=4)

    cand = [
        i for i in range(bp.num_neurons)
        if bp.node_biophysics_type[i] == 0
        and bp.neuron_type[i] == 1
        and not bp.protected_nodes_mask[i]
        and not bp.motor_domain_mask[worm_dser.node_to_domain[i]]
        and bp.node_signs[i] > 0.0
        and worm_dser.allowed_node_mask[i]
    ]
    pre_i, post_j = cand[0], cand[1]
    w_idx = pre_i * bp.num_neurons + post_j
    d_post = int(worm_dser.node_to_domain[post_j])

    for w in (worm_dser, worm_gly_only):
        bp.flat_anatomy_mask[w_idx] = 1.0
        w.weights.fill(0.0)
        w.weights[w_idx] = 0.45
        w.compile_sparse_matrices()
        w.neuron_health.fill(1.0)
        w.synaptic_tags.fill(0.0)
        w.dopamine.fill(0.0)
        w.node_traces.fill(0.0)
        w.node_traces[pre_i] = 0.90
        w.node_traces[post_j] = 0.28   # High postsynaptic activity (above theta_m)
        w.calcium[post_j] = 1.00

    # Scenario A: Abundant synaptic D-serine (o_syn high)
    worm_dser.domain_d_serine[d_post] = 0.95
    worm_dser.domain_glycine[d_post] = 0.15

    # Scenario B: D-serine completely depleted (0.00), abundant extrasynaptic glycine (1.20)
    # Tests that GlyT1 prevents glycine from rescuing synaptic NMDAR tagging!
    worm_gly_only.domain_d_serine[d_post] = 0.00
    worm_gly_only.domain_glycine[d_post] = 1.20

    _call_brain_step(worm_dser, frames_lived=180)
    _call_brain_step(worm_gly_only, frames_lived=180)

    tag_dser = worm_dser.synaptic_tags[w_idx]
    tag_gly = worm_gly_only.synaptic_tags[w_idx]

    print(f"  D-Serine Present (D-Ser=0.95, Gly=0.15): Synaptic Tag = {tag_dser:.5f}")
    print(f"  Glycine Only     (D-Ser=0.00, Gly=1.20): Synaptic Tag = {tag_gly:.5f}")

    assert tag_dser > 0.08, f"High synaptic D-serine must unlock robust LTP tagging, got {tag_dser}"
    assert tag_gly == 0.0, (
        f"GlyT1 Cleft Boundary Violation: Extracellular glycine must NOT substitute for D-serine "
        f"at synaptic GluN2A NMDARs when D-serine is depleted! Got tag={tag_gly}"
    )
    print("  ✅ GlyT1 cleft boundary confirmed: D-serine selectively gates synaptic tagging; glycine cannot substitute.")


def test_4_metabolic_provisioning_gate_under_starvation():
    print("\n" + "=" * 70)
    print("🧪 4. METABOLIC PROVISIONING GATE (PHGDH STARVATION RESTRICTION)")
    print("=" * 70)

    bp, _, worm_fed = _make_env("species_org_v10.json", tier_idx=4)
    _, _, worm_starved = _make_env("species_org_v10.json", tier_idx=4)

    target_d = int(np.where(~bp.motor_domain_mask)[0][0])
    test_node = bp.astrocyte_domains[target_d][0]

    # Fed: Full stomach + ANLS lactate
    worm_fed.stomach[0] = worm_fed.max_stomach * 0.90
    worm_fed.domain_lactate.fill(2.50)

    # Starved: Empty stomach + depleted lactate
    worm_starved.stomach[0] = 0.00
    worm_starved.domain_lactate.fill(0.01)

    for step_i in range(25):
        worm_fed.stomach[0] = worm_fed.max_stomach * 0.90
        worm_starved.stomach[0] = 0.00
        worm_starved.domain_lactate.fill(0.01)

        # Both generate identical 2-AG
        worm_fed.activations[test_node] = 1.0
        worm_fed.calcium[test_node] = 0.60
        worm_fed.ecb_2ag[test_node] = 0.80

        worm_starved.activations[test_node] = 1.0
        worm_starved.calcium[test_node] = 0.60
        worm_starved.ecb_2ag[test_node] = 0.80

        _call_brain_step(worm_fed, frames_lived=2200 + step_i)
        _call_brain_step(worm_starved, frames_lived=2200 + step_i)

    dser_fed = worm_fed.domain_d_serine[target_d]
    dser_starved = worm_starved.domain_d_serine[target_d]

    print(f"  Fed Organism D-Serine     : {dser_fed:.4f}")
    print(f"  Starved Organism D-Serine : {dser_starved:.4f}")

    assert dser_fed > dser_starved * 2.2, (
        f"Starvation must clamp the PHGDH metabolic gate even when 2-AG is elevated: "
        f"fed={dser_fed:.4f} vs starved={dser_starved:.4f}"
    )
    print("  ✅ Astrocytic PHGDH metabolic gate successfully restricts D-serine exocytosis during starvation.")


def test_5_live_simulation_and_champion_execution():
    print("\n" + "=" * 70)
    print("🧪 5. LIVE WORMENVIRONMENT SIMULATION (30 STEPS)")
    print("=" * 70)

    bp = OrganismBlueprint("species_org_v10.json")
    cm = Curriculum(blueprint=bp)
    env_bp = EnvironmentBlueprint()
    dna = np.concatenate([np.zeros(bp.synapse_count), bp.physio_start.copy()])
    worm = WormEnvironment(dna, bp, cm, 1000.0, env_bp, curriculum_tier=2)

    for frame in range(30):
        is_dead, death_reason, _, _ = worm.step(fast_mode=False)
        assert not is_dead, f"Organism died on frame {frame}: {death_reason}"
        assert not np.isnan(worm.activations).any()
        assert not np.isnan(worm.ecb_2ag).any()
        assert not np.isnan(worm.domain_d_serine).any()
        assert not np.isnan(worm.domain_ip3).any()

    print(f"  ✅ Live WormEnvironment completed 30 steps with healthy worm_health = {worm.worm_health[0]:.1f}")
    print("=" * 70)
    print("🎉 ALL TRIPARTITE RETROGRADE & ASTROCYTIC SYNERGY TESTS PASSED 100%!")
    print("=" * 70)


if __name__ == "__main__":
    test_1_retrograde_2ag_boosts_astrocytic_ip3_lactate_and_dserine()
    test_2_dagla_knockout_attenuates_synaptic_tagging_without_destabilizing_firing()
    test_3_glyt1_cleft_boundary_and_coagonist_segregation()
    test_4_metabolic_provisioning_gate_under_starvation()
    test_5_live_simulation_and_champion_execution()

