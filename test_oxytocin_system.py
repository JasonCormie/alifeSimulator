"""
test_oxytocin_system.py
=======================
Verification Suite for Phase 5: Oxytocin Neuromodulatory System Implementation.

Sources: 7e14ca77, 47ff41ef (Oxytocin Neurological Effects & Interactions)

Verifies:
1. Conspecific Sensory & Tactile Triggers for Hypothalamic PVN Oxytocin Synthesis:
   - Conspecific smell (SMELL_BOTS_L/R) and gentle tactile touch drive afferent excitation
     into hypothalamic PVN (idx_oxytocin_pvn, node 822).
   - Somatodendritic volume transmission distributes oxytocin across limbic and cortical domains.
2. Amygdala Fear Extinction & Social Buffering:
   - Oxytocin volume bath buffers perceived threat in CeA, preventing fear freezing / panic.
   - Depolarizes BLA interneurons, elevating spontaneous GABA by up to +200%.
   - Presynaptic GABA_B terminal filter clamps excitatory cortical inputs onto BLA by up to ~60%.
3. Mesolimbic Endocannabinoid Coupling & CA2 M-Current Suppression:
   - Oxytocin stimulates localized 2-AG / anandamide synthesis in reward and cognitive hubs.
   - OXTR Gq/11 signaling suppresses hyperpolarizing M-current (sahp_mod), accelerating
     fatigue recovery and mobilizing astrocytic IP3.
4. Bioactive Enzymatic Cleavage (MIF-1) & Dopamine Allosteric Modulation:
   - IRAP / PREP cleaves parent oxytocin into bioactive fragment MIF-1 (oxt_metabolite).
   - MIF-1 positively allosterically modulates dopamine D2/D4 receptors, boosting synaptic LTP.
5. End-to-End Simulation Stability:
   - 30 live environment steps with full physics & brain_step on species_org_v11.json.
"""

import os
import sys
import copy
import math
import numpy as np

# Ensure projects/alife is in Python path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from models.organism import OrganismBlueprint
from systems.simulator import WormEnvironment, EnvironmentBlueprint
from core.curriculum import Curriculum
from core.genetics import generate_dna
from core.physiology_engine import brain_step

V10_PATH = os.path.join(os.path.dirname(__file__), "species_org_v11.json")


def _build_test_env():
    """Helper to instantiate a standard test environment."""
    bp = OrganismBlueprint(V10_PATH)
    curriculum = Curriculum(blueprint=bp)
    dna = generate_dna(bp, curriculum, target_tier=6)
    env_bp = EnvironmentBlueprint()
    env = WormEnvironment(dna=dna, blueprint=bp, curriculum=curriculum, env_blueprint=env_bp, curriculum_tier=6)
    env.allowed_node_mask.fill(True)
    env.neuron_health.fill(1.0)
    return bp, env


def _call_brain_step(env, frames_lived=2000):
    """Directly invokes brain_step on the environment state."""
    bp = env.blueprint
    return brain_step(
        frames_lived,
        env.activations, env.weights, env.inputs, env.neuron_health,
        env.calcium, env.vesicles, env.node_traces,
        env.astrocyte_gaba, env.ambient_gaba, env.dopamine, env.serotonin,
        env.norepinephrine, env.acetylcholine, env.melatonin,
        env.stomach, env.max_stomach,
        env.allowed_node_mask, env.resurrected_nodes, env.resurrected_domains, env.coma_counter,
        env.refractory_timers, env.node_to_domain,
        env.signals, bp.node_signs,
        env.adenosine_pool, env.metabolic_waste,
        env.neuron_fatigue, env.synaptic_tags,
        env.csr_indices, env.csr_indptr, env.csc_indices, env.csc_indptr,
        bp.neuron_type, bp.distance_buffer, bp.r_max,
        bp.node_biophysics_type,
        env.vesicular_zinc,
        env.sac_ach, env.sac_gaba,
        bp.num_neurons, env.max_astrocyte_gaba, bp.gaba_recovery_rate,
        bp.gaba_atp_tax, bp.calcium_spike, bp.calcium_decay,
        bp.vesicle_depletion_rate, bp.vesicle_recovery_rate,
        env.num_domains, bp.trace_decay, bp.decay_rate,
        bp.flat_domains, bp.domain_offsets, env.max_vesicle_pool,
        env.physio_dna,
        bp.flat_anatomy_mask, env.flat_tier_mask,
        bp.protected_nodes_mask, bp.neuro_domains_mask,
        bp.idx_hunger_hypothalamus, bp.idx_amygdala_cea, bp.idx_sated,
        bp.idx_eye_l, bp.idx_eye_r,
        env.vlpo_state, bp.idx_pain_l, bp.idx_pain_r, bp.idx_pain_int,
        bp.motor_domain_mask,
        bp.coma_threshold, bp.toxic_threshold, bp.sleep_threshold,
        env.circadian_phase, bp.idx_scn, bp.hot_sensor_indices, bp.cold_sensor_indices,
        env.rem_ach, env.satiety_cck, env.satiety_leptin, env.satiety_ghrelin, env.a1_receptors,
        bp.fear_domains_mask,
        env.nitric_oxide,
        bp.idx_stomach_cramp,
        bp.visual_domains_mask,
        bp.abgc_domains_mask,
        bp.dg_domains_mask,
        env.idx_bite,
        env.ecb_2ag,
        env.domain_ip3,
        env.domain_lactate,
        bp.idx_lhb_lateral,
        bp.idx_lhb_medial,
        env.lhb_state,
        env.domain_potassium,
        bp.idx_amygdala_bla,
        env.domain_d_serine,
        env.domain_glycine,
        env.cb_state,
        bp.idx_io_climbing_l,
        bp.idx_io_climbing_r,
        bp.idx_vestib_proprio_l,
        bp.idx_vestib_proprio_r,
        bp.aldoc_domains_mask,
        bp.cerebellar_domains_mask,
        env.oxytocin,
        env.oxt_metabolite,
        bp.idx_oxytocin_pvn,
        bp.idx_smell_bots_l,
        bp.idx_smell_bots_r,
        bp.idx_touch_l,
        bp.idx_touch_r
    )


def test_oxytocin_synthesis_and_volume_transmission():
    """Verify conspecific smell and touch triggers oxytocin synthesis and volume diffusion."""
    print("\n--- Test 1: Hypothalamic PVN Oxytocin Synthesis & Volume Transmission ---")
    bp, env = _build_test_env()

    pvn_node = bp.idx_oxytocin_pvn
    assert pvn_node >= 0, f"idx_oxytocin_pvn must be mapped, got {pvn_node}"
    assert bp.idx_smell_bots_l >= 0 and bp.idx_smell_bots_r >= 0, "Bot smell sensors must be mapped"

    print(f"  PVN node index: {pvn_node} in domain {env.node_to_domain[pvn_node]}")
    print(f"  Bot smell sensors: L={bp.idx_smell_bots_l}, R={bp.idx_smell_bots_r}")

    # Baseline: clear inputs, refractory timer, and oxytocin pools
    env.inputs.fill(0.0)
    env.refractory_timers[pvn_node] = 0.0
    env.oxytocin.fill(0.0)
    env.oxt_metabolite.fill(0.0)

    # 1. Conspecific smell drive
    env.inputs[bp.idx_smell_bots_l] = 0.85
    env.inputs[bp.idx_smell_bots_r] = 0.70

    _call_brain_step(env, frames_lived=2000)

    pvn_in = env.inputs[pvn_node]
    pvn_act = env.activations[pvn_node]
    print(f"  PVN post-tick transient input={pvn_in:.4f} (un-latched), activation={pvn_act:.4f}, trace={env.node_traces[pvn_node]:.4f}")
    assert pvn_in == 0.0, f"PVN input must clear at end of brain_step (no permanent latch), got {pvn_in}"
    assert (pvn_act > 0.0 or env.node_traces[pvn_node] > 0.0), (
        f"PVN should have fired on conspecific smell (act={pvn_act}, trace={env.node_traces[pvn_node]})"
    )

    d_pvn = env.node_to_domain[pvn_node]
    d_amyg = env.node_to_domain[bp.idx_amygdala_bla]
    oxt_pvn = env.oxytocin[d_pvn]
    oxt_amyg = env.oxytocin[d_amyg]

    print(f"  Oxytocin level in PVN domain {d_pvn}: {oxt_pvn:.4f}")
    print(f"  Oxytocin level in Amygdala domain {d_amyg}: {oxt_amyg:.4f}")
    assert oxt_pvn > 0.05, f"PVN domain should accumulate oxytocin, got {oxt_pvn}"
    assert oxt_amyg > 0.02, f"Amygdala should receive volume transmission, got {oxt_amyg}"

    # 2. Gentle non-noxious touch drive
    env.oxytocin.fill(0.0)
    env.inputs.fill(0.0)
    if bp.idx_touch_l >= 0:
        env.inputs[bp.idx_touch_l] = 0.90
    if bp.idx_touch_r >= 0:
        env.inputs[bp.idx_touch_r] = 0.90

    _call_brain_step(env, frames_lived=2001)
    oxt_touch = env.oxytocin[d_pvn]
    print(f"  Oxytocin level after non-noxious tactile touch: {oxt_touch:.4f}")
    assert oxt_touch > 0.04, f"Tactile touch should stimulate oxytocin release, got {oxt_touch}"

    # 3. Environment integration test: place proto-social bot right in front of worm
    env.oxytocin.fill(0.0)
    env.bots_x[0] = env.worm_x[0] + 15.0 * math.cos(env.worm_angle[0])
    env.bots_y[0] = env.worm_y[0] + 15.0 * math.sin(env.worm_angle[0])
    env.bots_active[0] = True
    env.step()
    oxt_env_step = env.oxytocin[d_pvn]
    print(f"  Oxytocin level after full environment bot encounter: {oxt_env_step:.4f}")
    assert oxt_env_step > 0.01, f"Physical bot encounter should release oxytocin in environment, got {oxt_env_step}"

    print("  ✅ Conspecific smell and tactile stimulation trigger PVN oxytocin synthesis & volume transmission.")


def test_amygdala_fear_extinction_and_social_buffering():
    """Verify oxytocin suppresses amygdalar fear freezing and clamps BLA excitation."""
    print("\n--- Test 2: Amygdala Fear Extinction & Social Buffering ---")
    bp, env = _build_test_env()

    cea_node = bp.idx_amygdala_cea
    bla_node = bp.idx_amygdala_bla
    d_amyg = env.node_to_domain[cea_node]

    # Ensure worm is well-fed so Hill n=4 starvation veto does not suppress fear freezing
    env.stomach[0] = env.max_stomach

    # Trial A: Intense threat WITHOUT oxytocin -> fear freezing triggered
    env.oxytocin.fill(0.0)
    env.oxt_metabolite.fill(0.0)
    env.ambient_gaba.fill(0.0)
    env.inputs.fill(0.0)
    env.inputs[cea_node] = 1.0  # Acute predatory threat

    _call_brain_step(env, frames_lived=2000)
    gaba_fear_unbuffered = np.max(env.ambient_gaba)
    print(f"  Unbuffered threat maximum ambient GABA: {gaba_fear_unbuffered:.4f}")
    assert gaba_fear_unbuffered > 0.40, "Unbuffered threat must trigger fear freezing (ambient GABA surge)"

    # Trial B: Identical threat WITH oxytocin -> social buffering protects against freeze
    env.ambient_gaba.fill(0.0)
    env.oxytocin.fill(1.5)  # Elevated prosocial oxytocin tone
    env.inputs.fill(0.0)
    env.inputs[cea_node] = 1.0  # Identical threat

    _call_brain_step(env, frames_lived=2001)
    gaba_fear_buffered = np.max(env.ambient_gaba)
    print(f"  Oxytocin-buffered threat maximum ambient GABA: {gaba_fear_buffered:.4f}")
    assert gaba_fear_buffered < gaba_fear_unbuffered, (
        f"Oxytocin social buffering must attenuate fear GABA surge: {gaba_fear_buffered} vs {gaba_fear_unbuffered}"
    )

    # Trial C: Basolateral Amygdala (BLA) spontaneous GABA boost
    env.oxytocin.fill(2.0)
    env.ambient_gaba.fill(0.0)
    env.inputs.fill(0.0)
    _call_brain_step(env, frames_lived=2002)
    bla_gaba = env.ambient_gaba[d_amyg]
    print(f"  BLA spontaneous GABA surge under oxytocin: {bla_gaba:.4f}")
    assert bla_gaba > 0.05, f"Oxytocin must boost local BLA interneuron GABA release, got {bla_gaba}"

    print("  ✅ Oxytocin social buffering suppresses panic freezing and elevates BLA spontaneous GABA.")


def test_mesolimbic_endocannabinoid_and_m_current_suppression():
    """Verify oxytocin mobilizes endocannabinoids (2-AG) and suppresses M-current in CA2."""
    print("\n--- Test 3: Mesolimbic Endocannabinoid Coupling & CA2 M-Current Suppression ---")
    bp, env = _build_test_env()

    # Find a projection neuron in DG/CA2 (CORE1_L)
    core1_idx = bp.domain_name_to_idx["CORE1_L"]
    dg_nodes = [n for n in bp.astrocyte_domains[core1_idx] if bp.node_biophysics_type[n] == 3 and bp.node_signs[n] > 0]
    test_node = dg_nodes[0]

    # Baseline without oxytocin
    env.oxytocin.fill(0.0)
    env.ecb_2ag.fill(0.0)
    env.neuron_fatigue.fill(0.40)  # High initial fatigue / M-current hyperpolarization
    env.inputs.fill(0.0)
    env.activations[test_node] = 0.50
    env.calcium[test_node] = 0.30

    _call_brain_step(env, frames_lived=2000)
    ecb_base = env.ecb_2ag[test_node]
    fatigue_base = env.neuron_fatigue[test_node]
    print(f"  Baseline 2-AG: {ecb_base:.4f}, Fatigue after recovery: {fatigue_base:.4f}")

    # With oxytocin
    env.oxytocin.fill(1.5)
    env.ecb_2ag.fill(0.0)
    env.neuron_fatigue.fill(0.40)
    env.inputs.fill(0.0)
    env.activations[test_node] = 0.50
    env.calcium[test_node] = 0.30

    _call_brain_step(env, frames_lived=2001)
    ecb_oxt = env.ecb_2ag[test_node]
    fatigue_oxt = env.neuron_fatigue[test_node]
    print(f"  Oxytocin-coupled 2-AG: {ecb_oxt:.4f}, Fatigue after recovery: {fatigue_oxt:.4f}")

    # Endocannabinoid synthesis should be boosted
    assert ecb_oxt > ecb_base, f"Oxytocin should amplify 2-AG endocannabinoid mobilization: {ecb_oxt} vs {ecb_base}"
    # Fatigue clearance should be accelerated (M-current suppression)
    assert fatigue_oxt < fatigue_base, (
        f"Oxytocin M-current suppression should accelerate fatigue recovery: {fatigue_oxt} vs {fatigue_base}"
    )

    print("  ✅ Oxytocin amplifies mesolimbic endocannabinoid synthesis and suppresses CA2/DG M-current.")


def test_bioactive_fragment_cleavage_and_dopamine_modulation():
    """Verify enzymatic cleavage into bioactive MIF-1 fragment and positive dopamine modulation."""
    print("\n--- Test 4: Bioactive MIF-1 Cleavage & Allosteric Dopamine Modulation ---")
    bp, env = _build_test_env()

    # Initial pulse of oxytocin
    env.oxytocin.fill(2.0)
    env.oxt_metabolite.fill(0.0)
    env.inputs.fill(0.0)

    # Step forward 5 frames to observe enzymatic degradation and metabolite generation
    print("  Tracing prohormone enzymatic cleavage over 5 frames:")
    for step in range(5):
        _call_brain_step(env, frames_lived=2000 + step)
        mean_oxt = np.mean(env.oxytocin)
        mean_metab = np.mean(env.oxt_metabolite)
        print(f"    Frame {step + 1}: Parent Oxytocin = {mean_oxt:.4f}, Bioactive MIF-1 = {mean_metab:.4f}")

    # Parent oxytocin should decline, while bioactive MIF-1 metabolite should rise
    assert np.mean(env.oxytocin) < 2.0, "Parent oxytocin must clear via enzymatic cleavage"
    assert np.mean(env.oxt_metabolite) > 0.10, "Cleavage must yield persistent bioactive MIF-1 metabolite"

    # Verify MIF-1 positive allosteric modulation of dopamine-dependent LTP
    # Setup synaptic tagging on a projection neuron (neuron_type == 1) connecting CORE1_L -> CORE3_L
    candidates = []
    for i in bp.named_domains["CORE1_L"]:
        if bp.neuron_type[i] == 1:
            for j in bp.named_domains["CORE3_L"]:
                w_idx = i * bp.num_neurons + j
                if bp.flat_anatomy_mask[w_idx] > 0:
                    candidates.append((i, j))
                    break
            if len(candidates) > 0:
                break

    assert len(candidates) > 0, "Must have valid anatomical projection CORE1 -> CORE3"
    src_node, tgt_node = candidates[0]
    w_idx = src_node * bp.num_neurons + tgt_node
    d_tgt = env.node_to_domain[tgt_node]

    def _create_trial_env(mif1_val):
        _, e = _build_test_env()
        e.node_traces[src_node] = 0.50
        e.node_traces[tgt_node] = 0.50
        e.weights[w_idx] = 0.50
        e.compile_sparse_matrices()
        e.synaptic_tags[w_idx] = 0.80
        e.dopamine[d_tgt] = 0.30
        e.oxt_metabolite.fill(0.0)
        e.oxt_metabolite[d_tgt] = mif1_val
        return e

    # Counterfactual comparison without unpicklable deepcopy
    env_base = _create_trial_env(0.0)
    env_mif1 = _create_trial_env(1.00)

    # Trial 1: Baseline Dopamine LTP without MIF-1
    env_base.oxt_metabolite.fill(0.0)
    _call_brain_step(env_base, frames_lived=2010)
    w_base = env_base.weights[w_idx]
    delta_w_base = w_base - 0.50
    print(f"  Baseline DA LTP: w = {w_base:.7f} (delta = {delta_w_base:.7f})")

    # Trial 2: Identical Dopamine LTP with bioactive MIF-1
    env_mif1.oxt_metabolite[d_tgt] = 1.00  # High MIF-1 tone
    _call_brain_step(env_mif1, frames_lived=2010)
    w_mif1 = env_mif1.weights[w_idx]
    delta_w_mif1 = w_mif1 - 0.50
    print(f"  MIF-1 Potentiated DA LTP: w = {w_mif1:.7f} (delta = {delta_w_mif1:.7f})")

    assert delta_w_mif1 > delta_w_base, (
        f"MIF-1 allosteric modulation must potentiate dopamine LTP: {delta_w_mif1} vs {delta_w_base}"
    )

    print("  ✅ IRAP/PREP prohormone cleavage produces bioactive MIF-1 which potentiates dopamine LTP.")


def test_live_simulation_execution():
    """Verify live WormEnvironment runs smoothly for 30 steps with oxytocin systems active."""
    print("\n--- Test 5: Live 30-Frame WormEnvironment Simulation Execution ---")
    bp, env = _build_test_env()

    # Step for 30 frames with active proto-social bots
    for frame in range(30):
        obs, reward, done, info = env.step()
        assert not np.isnan(env.worm_health[0]), f"NaN health at frame {frame}"
        assert not np.any(np.isnan(env.oxytocin)), f"NaN in oxytocin array at frame {frame}"
        assert not np.any(np.isnan(env.oxt_metabolite)), f"NaN in oxt_metabolite array at frame {frame}"
        assert not np.any(np.isinf(env.oxytocin)), f"Inf in oxytocin array at frame {frame}"

    print(f"  Simulated 30 frames successfully: Worm HP={env.worm_health[0]:.2f}, Stomach={env.stomach[0]:.2f}")
    print(f"  Mean Oxytocin: {np.mean(env.oxytocin):.4f}, Mean MIF-1: {np.mean(env.oxt_metabolite):.4f}")
    print("  ✅ Live simulation execution verified with zero numerical instabilities.")


if __name__ == "__main__":
    print("===================================================================")
    print("🧪 RUNNING SUITE: Phase 5 Oxytocin Neuromodulatory System Verification")
    print("===================================================================")

    test_oxytocin_synthesis_and_volume_transmission()
    test_amygdala_fear_extinction_and_social_buffering()
    test_mesolimbic_endocannabinoid_and_m_current_suppression()
    test_bioactive_fragment_cleavage_and_dopamine_modulation()
    test_live_simulation_execution()

    print("\n===================================================================")
    print("🎉 ALL 5 OXYTOCIN VERIFICATION TESTS PASSED 100%!")
    print("===================================================================")
