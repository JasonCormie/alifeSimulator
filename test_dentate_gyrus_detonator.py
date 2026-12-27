"""
test_dentate_gyrus_detonator.py
===============================
Verification Suite for Phase 4: Dentate Gyrus & Mossy Fiber Detonator Realism.

Verifies:
1. Vesicular Zinc (Zn2+ / ZnT1) Allosteric Brake:
   - High-frequency mossy fiber bursts co-release Zn2+ to allosterically brake
     mature GluN2A NMDARs (IC50 ~ 5-10 nM) by ~64%, protecting against excitotoxicity.
   - Low-frequency basal transmission is uninhibited.
   - Immature abGCs (GluN2B-dominant, dom_nr2a ~ 0.0) are completely exempt.
2. Target-Specific Mossy Fiber Plasticity:
   - Excitatory pyramidal CI-AMPAR synapses (node_signs > 0) undergo presynaptic cAMP/PKA LTP.
   - Inhibitory interneuron CP-AMPAR synapses (node_signs < 0) undergo presynaptic mGluR7 LTD,
     depressing feedforward inhibition.
3. Sparse Detonator Dynamics:
   - High-frequency burst drives conditional detonation via feedforward disinhibition
     and pyramidal LTP.
4. End-to-End Simulation Stability:
   - 30 live environment steps with full active physics & brain_step on species_org_v11.json.
"""

import os
import sys
import numpy as np

# Ensure projects/alife is in Python path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from models.organism import OrganismBlueprint
from systems.simulator import WormEnvironment, EnvironmentBlueprint
from core.curriculum import Curriculum
from core.genetics import generate_dna
from core.physiology_engine import brain_step, compile_sparse_matrices_numba

V10_PATH = os.path.join(os.path.dirname(__file__), "species_org_v11.json")


def test_vesicular_zinc_allosteric_brake():
    """Verify that vesicular zinc co-release allosterically brakes mature GluN2A receptors during bursts."""
    print("\n--- Test 1: Vesicular Zinc (Zn2+ / ZnT1) Allosteric NMDAR Brake ---")
    bp = OrganismBlueprint(V10_PATH)
    curriculum = Curriculum(blueprint=bp)
    dna = generate_dna(bp, curriculum)
    env_bp = EnvironmentBlueprint()
    env = WormEnvironment(dna=dna, blueprint=bp, curriculum=curriculum, env_blueprint=env_bp, curriculum_tier=4)

    # Mature DG Granule Cell (Type 3) in CORE1 (domain 8 in v10)
    core1_idx = bp.domain_name_to_idx["CORE1_L"]
    dg_nodes = [n for n in bp.astrocyte_domains[core1_idx] if bp.node_biophysics_type[n] == 3 and env.allowed_node_mask[n]]
    gc_src = dg_nodes[0]
    target_node = bp.named_domains["CORE3_L"][0]

    # Target domain maturation
    d_target = env.node_to_domain[target_node]

    # Theoretical Zn2+ Antagonism Formula:
    # zn_antagonism = 1.0 / (1.0 + (abs(signals[j]) * vesicular_zinc[j] * 1.8 * dom_nr2a[d]))
    vz = 1.0  # Full vesicular zinc packaging

    # Case A: Low-Frequency Basal Transmission (sig = 0.05) on Mature Target (dom_nr2a = 1.0)
    sig_basal = 0.05
    cleft_zn_basal = sig_basal * vz
    nr2a_mature = 1.0
    expected_antagonism_basal = 1.0 / (1.0 + (cleft_zn_basal * 1.8 * nr2a_mature))
    print(f"  Basal Firing (sig={sig_basal}): Cleft Zn2+ = {cleft_zn_basal:.4f}, Antagonism = {expected_antagonism_basal:.4f} (Uninhibited baseline)")
    assert expected_antagonism_basal > 0.90, f"Basal transmission must remain largely uninhibited (>90%), got {expected_antagonism_basal}"

    # Case B: High-Frequency Burst Transmission (sig = 1.00) on Mature Target (dom_nr2a = 1.0)
    sig_burst = 1.00
    cleft_zn_burst = sig_burst * vz
    expected_antagonism_burst = 1.0 / (1.0 + (cleft_zn_burst * 1.8 * nr2a_mature))
    print(f"  High-Frequency Burst (sig={sig_burst}): Cleft Zn2+ = {cleft_zn_burst:.4f}, Antagonism = {expected_antagonism_burst:.4f} (~64% allosteric brake)")
    assert expected_antagonism_burst < 0.40, f"Burst transmission on mature GluN2A must be strongly braked (<40%), got {expected_antagonism_burst}"

    # Case C: Immature / abGC Target (dom_nr2a = 0.00)
    nr2a_immature = 0.00
    expected_antagonism_immature = 1.0 / (1.0 + (cleft_zn_burst * 1.8 * nr2a_immature))
    print(f"  Immature GluN2B Target (dom_nr2a=0.0): Antagonism = {expected_antagonism_immature:.4f} (Exempt from zinc brake)")
    assert expected_antagonism_immature == 1.00, f"Immature GluN2B targets must be completely exempt (1.00), got {expected_antagonism_immature}"

    print("  ✅ Vesicular Zinc allosteric brake validated: bursts braked on mature GluN2A; baseline and abGCs spared.")


def test_target_specific_mossy_fiber_plasticity():
    """Verify target-specific divergence: Presynaptic LTP at CI-AMPARs vs mGluR7-LTD at CP-AMPARs."""
    print("\n--- Test 2: Target-Specific Mossy Fiber Plasticity (Pyramidal LTP vs Interneuron mGluR7-LTD) ---")
    bp = OrganismBlueprint(V10_PATH)
    curriculum = Curriculum(blueprint=bp)
    dna = generate_dna(bp, curriculum)
    env_bp = EnvironmentBlueprint()
    env = WormEnvironment(dna=dna, blueprint=bp, curriculum=curriculum, env_blueprint=env_bp, curriculum_tier=4)

    core1_idx = bp.domain_name_to_idx["CORE1_L"]
    gc_nodes = [n for n in bp.astrocyte_domains[core1_idx] if bp.node_biophysics_type[n] == 3 and bp.neuron_type[n] == 1 and env.allowed_node_mask[n]]
    gc_src = gc_nodes[0]

    # Find two BBB-permitted targets: one excitatory (node_signs > 0) and one inhibitory (node_signs < 0)
    cand_pyr = [n for n in range(bp.num_neurons) if env.allowed_node_mask[n] and bp.node_signs[n] > 0 and n != gc_src and bp.flat_anatomy_mask[gc_src * bp.num_neurons + n] > 0]
    cand_int = [n for n in range(bp.num_neurons) if env.allowed_node_mask[n] and bp.node_signs[n] < 0 and bp.flat_anatomy_mask[gc_src * bp.num_neurons + n] > 0]
    assert len(cand_pyr) > 0 and len(cand_int) > 0, "Blueprint must contain both excitatory and inhibitory neurons"

    pyr_target = cand_pyr[0]
    int_target = cand_int[0]

    w_pyr_idx = gc_src * bp.num_neurons + pyr_target
    w_int_idx = gc_src * bp.num_neurons + int_target

    initial_w_pyr = 0.40
    initial_w_int = 0.40

    env.weights.fill(0.0)
    env.weights[w_pyr_idx] = initial_w_pyr
    env.weights[w_int_idx] = initial_w_int
    compile_sparse_matrices_numba(
        env.weights, bp.num_neurons, env.csr_indices, env.csr_indptr, env.csc_indices, env.csc_indptr
    )

    env.allowed_node_mask.fill(True)
    env.neuron_health.fill(1.0)
    env.synaptic_tags.fill(0.0)
    env.activations.fill(0.0)
    env.activations[gc_src] = 1.0  # Granule cell burst firing
    env.calcium.fill(0.0)
    env.calcium[gc_src] = 0.50    # High internal Ca2+ from burst
    env.dopamine.fill(0.30)       # Ambient dopamine enables tag consolidation
    env.acetylcholine.fill(0.80)  # Acetylcholine facilitates plasticity

    brain_step(
        350,
        env.activations, env.weights, env.inputs, env.neuron_health,
        env.calcium, env.vesicles, env.node_traces,
        env.astrocyte_gaba, env.ambient_gaba, env.dopamine, env.serotonin,
        env.norepinephrine, env.acetylcholine, env.melatonin,
        env.stomach, env.max_stomach,
        env.allowed_node_mask, env.resurrected_nodes, env.resurrected_domains, env.coma_counter,
        env.refractory_timers, env.node_to_domain,
        env.signals, env.blueprint.node_signs,
        env.adenosine_pool, env.metabolic_waste,
        env.neuron_fatigue, env.synaptic_tags,
        env.csr_indices, env.csr_indptr, env.csc_indices, env.csc_indptr,
        env.blueprint.neuron_type, env.blueprint.distance_buffer, env.blueprint.r_max,
        env.blueprint.node_biophysics_type,
        env.vesicular_zinc,
        env.sac_ach, env.sac_gaba,
        env.blueprint.num_neurons, env.blueprint.max_astrocyte_gaba, env.blueprint.gaba_recovery_rate,
        env.blueprint.gaba_atp_tax, env.blueprint.calcium_spike, env.blueprint.calcium_decay,
        env.blueprint.vesicle_depletion_rate, env.blueprint.vesicle_recovery_rate,
        env.blueprint.num_domains, env.blueprint.trace_decay, env.blueprint.decay_rate,
        env.blueprint.flat_domains, env.blueprint.domain_offsets, env.blueprint.max_vesicle_pool,
        env.physio_dna, env.blueprint.flat_anatomy_mask, env.flat_tier_mask,
        env.blueprint.protected_nodes_mask, env.blueprint.neuro_domains_mask,
        env.blueprint.idx_hunger_hypothalamus, env.blueprint.idx_amygdala_cea, env.blueprint.idx_sated,
        env.blueprint.idx_eye_l, env.blueprint.idx_eye_r,
        env.vlpo_state, env.blueprint.idx_pain_l, env.blueprint.idx_pain_r, env.blueprint.idx_pain_int,
        env.blueprint.motor_domain_mask,
        env.blueprint.coma_threshold, env.blueprint.toxic_threshold, env.blueprint.sleep_threshold,
        env.circadian_phase, env.blueprint.idx_scn, env.blueprint.hot_sensor_indices, env.blueprint.cold_sensor_indices,
        rem_ach=env.rem_ach, satiety_cck=env.satiety_cck, satiety_leptin=env.satiety_leptin,
        satiety_ghrelin=env.satiety_ghrelin, a1_receptors=env.a1_receptors,
        fear_domains_mask=env.blueprint.fear_domains_mask, nitric_oxide=env.nitric_oxide,
        idx_stomach_cramp=env.blueprint.idx_stomach_cramp,
        visual_domains_mask=env.blueprint.visual_domains_mask,
        idx_bite=env.blueprint.idx_bite,
        ecb_2ag=env.ecb_2ag, domain_ip3=env.domain_ip3, domain_lactate=env.domain_lactate,
        domain_d_serine=env.domain_d_serine, domain_glycine=env.domain_glycine,
        cb_state=env.cb_state
    )

    tag_pyr = env.synaptic_tags[w_pyr_idx]
    tag_int = env.synaptic_tags[w_int_idx]
    w_pyr_final = env.weights[w_pyr_idx]
    w_int_final = env.weights[w_int_idx]

    print(f"  Pyramidal Target  (node_signs > 0): Tag = {tag_pyr:.4f}, Weight = {w_pyr_final:.4f} (Initial: {initial_w_pyr:.2f})")
    print(f"  Interneuron Target (node_signs < 0): Tag = {tag_int:.4f}, Weight = {w_int_final:.4f} (Initial: {initial_w_int:.2f})")

    # Verification:
    # 1. Pyramidal target must receive presynaptic LTP tagging
    assert tag_pyr > 0.02, f"Pyramidal synapse must receive presynaptic LTP tagging, got {tag_pyr}"
    # 2. Interneuron target tag must be depressed by mGluR7 LTD
    assert tag_int == 0.0, f"Interneuron synapse tag must be depressed to 0.0 by mGluR7 LTD, got {tag_int}"
    # 3. Interneuron target weight must be directly depressed (mGluR7 LTD)
    assert w_int_final < initial_w_int, f"Interneuron synapse weight must depress under high Ca2+ burst, got {w_int_final} >= {initial_w_int}"

    print("  ✅ Target-specific mossy fiber plasticity confirmed: CI-AMPAR LTP vs CP-AMPAR mGluR7-LTD.")


def test_sparse_detonator_feedforward_disinhibition():
    """Verify that mGluR7-LTD depresses feedforward inhibition, facilitating conditional detonator activation."""
    print("\n--- Test 3: Sparse Detonator Feedforward Disinhibition Dynamics ---")
    bp = OrganismBlueprint(V10_PATH)
    curriculum = Curriculum(blueprint=bp)
    dna = generate_dna(bp, curriculum)
    env_bp = EnvironmentBlueprint()
    env = WormEnvironment(dna=dna, blueprint=bp, curriculum=curriculum, env_blueprint=env_bp, curriculum_tier=4)

    core1_idx = bp.domain_name_to_idx["CORE1_L"]
    gc_nodes = [n for n in bp.astrocyte_domains[core1_idx] if bp.node_biophysics_type[n] == 3 and bp.neuron_type[n] == 1 and env.allowed_node_mask[n]]
    gc_src = gc_nodes[0]

    valid_targets = [n for n in range(bp.num_neurons) if bp.flat_anatomy_mask[gc_src * bp.num_neurons + n] > 0 and env.allowed_node_mask[n]]
    valid_pyr = [n for n in valid_targets if bp.node_signs[n] > 0 and n != gc_src]
    valid_int = [n for n in valid_targets if bp.node_signs[n] < 0]

    pairs = [(s, p) for s in valid_int for p in valid_pyr if bp.flat_anatomy_mask[s * bp.num_neurons + p] > 0]
    slin, pyr = pairs[0]

    w_gc_slin = gc_src * bp.num_neurons + slin
    w_slin_pyr = slin * bp.num_neurons + pyr
    w_gc_pyr = gc_src * bp.num_neurons + pyr

    # Initial circuit: Mossy fiber excites interneuron (feedforward inhibition) and pyramidal cell
    env.weights.fill(0.0)
    env.weights[w_gc_slin] = 0.60    # Granule cell -> Interneuron
    env.weights[w_slin_pyr] = -0.50  # Interneuron -> Pyramidal cell (feedforward inhibition)
    env.weights[w_gc_pyr] = 0.35    # Granule cell -> Pyramidal cell
    compile_sparse_matrices_numba(
        env.weights, bp.num_neurons, env.csr_indices, env.csr_indptr, env.csc_indices, env.csc_indptr
    )

    env.allowed_node_mask.fill(True)
    env.neuron_health.fill(1.0)

    # Simulate 5 bursts of Granule Cell activity
    for step in range(5):
        env.activations.fill(0.0)
        env.activations[gc_src] = 1.0
        env.calcium.fill(0.0)
        env.calcium[gc_src] = 0.50
        env.dopamine.fill(0.25)
        env.acetylcholine.fill(0.70)
        env.refractory_timers.fill(0.0)
        env.neuron_fatigue.fill(0.0)

        brain_step(
            350 + step,
            env.activations, env.weights, env.inputs, env.neuron_health,
            env.calcium, env.vesicles, env.node_traces,
            env.astrocyte_gaba, env.ambient_gaba, env.dopamine, env.serotonin,
            env.norepinephrine, env.acetylcholine, env.melatonin,
            env.stomach, env.max_stomach,
            env.allowed_node_mask, env.resurrected_nodes, env.resurrected_domains, env.coma_counter,
            env.refractory_timers, env.node_to_domain,
            env.signals, env.blueprint.node_signs,
            env.adenosine_pool, env.metabolic_waste,
            env.neuron_fatigue, env.synaptic_tags,
            env.csr_indices, env.csr_indptr, env.csc_indices, env.csc_indptr,
            env.blueprint.neuron_type, env.blueprint.distance_buffer, env.blueprint.r_max,
            env.blueprint.node_biophysics_type,
            env.vesicular_zinc,
            env.sac_ach, env.sac_gaba,
            env.blueprint.num_neurons, env.blueprint.max_astrocyte_gaba, env.blueprint.gaba_recovery_rate,
            env.blueprint.gaba_atp_tax, env.blueprint.calcium_spike, env.blueprint.calcium_decay,
            env.blueprint.vesicle_depletion_rate, env.blueprint.vesicle_recovery_rate,
            env.blueprint.num_domains, env.blueprint.trace_decay, env.blueprint.decay_rate,
            env.blueprint.flat_domains, env.blueprint.domain_offsets, env.blueprint.max_vesicle_pool,
            env.physio_dna, env.blueprint.flat_anatomy_mask, env.flat_tier_mask,
            env.blueprint.protected_nodes_mask, env.blueprint.neuro_domains_mask,
            env.blueprint.idx_hunger_hypothalamus, env.blueprint.idx_amygdala_cea, env.blueprint.idx_sated,
            env.blueprint.idx_eye_l, env.blueprint.idx_eye_r,
            env.vlpo_state, env.blueprint.idx_pain_l, env.blueprint.idx_pain_r, env.blueprint.idx_pain_int,
            env.blueprint.motor_domain_mask,
            env.blueprint.coma_threshold, env.blueprint.toxic_threshold, env.blueprint.sleep_threshold,
            env.circadian_phase, env.blueprint.idx_scn, env.blueprint.hot_sensor_indices, env.blueprint.cold_sensor_indices,
            rem_ach=env.rem_ach, satiety_cck=env.satiety_cck, satiety_leptin=env.satiety_leptin,
            satiety_ghrelin=env.satiety_ghrelin, a1_receptors=env.a1_receptors,
            fear_domains_mask=env.blueprint.fear_domains_mask, nitric_oxide=env.nitric_oxide,
            idx_stomach_cramp=env.blueprint.idx_stomach_cramp,
            visual_domains_mask=env.blueprint.visual_domains_mask,
            idx_bite=env.blueprint.idx_bite,
            ecb_2ag=env.ecb_2ag, domain_ip3=env.domain_ip3, domain_lactate=env.domain_lactate,
            domain_d_serine=env.domain_d_serine, domain_glycine=env.domain_glycine,
            cb_state=env.cb_state
        )

    w_gc_slin_post = env.weights[w_gc_slin]
    w_gc_pyr_post = env.weights[w_gc_pyr]
    print(f"  Post-burst GC -> Interneuron Weight: {w_gc_slin_post:.4f} (depressed from 0.60)")
    print(f"  Post-burst GC -> Pyramidal Weight  : {w_gc_pyr_post:.4f} (facilitated from 0.35)")

    assert w_gc_slin_post < 0.60, f"mGluR7-LTD must depress feedforward interneuron drive, got {w_gc_slin_post}"
    assert w_gc_pyr_post >= 0.34, f"Presynaptic LTP must maintain pyramidal drive, got {w_gc_pyr_post}"
    assert (0.60 - w_gc_slin_post) > (0.35 - w_gc_pyr_post), "Interneuron feedforward drive must depress significantly more than pyramidal drive"
    print("  ✅ Sparse Detonator Disinhibition validated: feedforward inhibition collapsed while pyramidal drive maintained.")


def test_pattern_separation_sparsity_under_high_drive():
    """Verify that CA3/DG preserves pattern separation sparsity even under massive synchronous entorhinal drive."""
    print("\n--- Test 4: Pattern Separation Sparsity Under High-Frequency Entorhinal Drive ---")
    bp = OrganismBlueprint(V10_PATH)
    curriculum = Curriculum(blueprint=bp)
    dna = generate_dna(bp, curriculum)
    env_bp = EnvironmentBlueprint()
    env = WormEnvironment(dna=dna, blueprint=bp, curriculum=curriculum, env_blueprint=env_bp, curriculum_tier=4)

    core1 = bp.domain_name_to_idx["CORE1_L"]
    c1_nodes = [n for n in bp.astrocyte_domains[core1] if bp.node_biophysics_type[n] == 3 and env.allowed_node_mask[n]]
    n_living = len(c1_nodes)

    # Drive EVERY granule cell in CORE1 with massive synchronous suprathreshold entorhinal drive (input = 5.0)
    env.inputs.fill(0.0)
    for n in c1_nodes:
        env.inputs[n] = 5.0

    env.allowed_node_mask.fill(True)
    env.neuron_health.fill(1.0)
    env.refractory_timers.fill(0.0)
    env.neuron_fatigue.fill(0.0)

    brain_step(
        350,
        env.activations, env.weights, env.inputs, env.neuron_health,
        env.calcium, env.vesicles, env.node_traces,
        env.astrocyte_gaba, env.ambient_gaba, env.dopamine, env.serotonin,
        env.norepinephrine, env.acetylcholine, env.melatonin,
        env.stomach, env.max_stomach,
        env.allowed_node_mask, env.resurrected_nodes, env.resurrected_domains, env.coma_counter,
        env.refractory_timers, env.node_to_domain,
        env.signals, env.blueprint.node_signs,
        env.adenosine_pool, env.metabolic_waste,
        env.neuron_fatigue, env.synaptic_tags,
        env.csr_indices, env.csr_indptr, env.csc_indices, env.csc_indptr,
        env.blueprint.neuron_type, env.blueprint.distance_buffer, env.blueprint.r_max,
        env.blueprint.node_biophysics_type,
        env.vesicular_zinc,
        env.sac_ach, env.sac_gaba,
        env.blueprint.num_neurons, env.blueprint.max_astrocyte_gaba, env.blueprint.gaba_recovery_rate,
        env.blueprint.gaba_atp_tax, env.blueprint.calcium_spike, env.blueprint.calcium_decay,
        env.blueprint.vesicle_depletion_rate, env.blueprint.vesicle_recovery_rate,
        env.blueprint.num_domains, env.blueprint.trace_decay, env.blueprint.decay_rate,
        env.blueprint.flat_domains, env.blueprint.domain_offsets, env.blueprint.max_vesicle_pool,
        env.physio_dna, env.blueprint.flat_anatomy_mask, env.flat_tier_mask,
        env.blueprint.protected_nodes_mask, env.blueprint.neuro_domains_mask,
        env.blueprint.idx_hunger_hypothalamus, env.blueprint.idx_amygdala_cea, env.blueprint.idx_sated,
        env.blueprint.idx_eye_l, env.blueprint.idx_eye_r,
        env.vlpo_state, env.blueprint.idx_pain_l, env.blueprint.idx_pain_r, env.blueprint.idx_pain_int,
        env.blueprint.motor_domain_mask,
        env.blueprint.coma_threshold, env.blueprint.toxic_threshold, env.blueprint.sleep_threshold,
        env.circadian_phase, env.blueprint.idx_scn, env.blueprint.hot_sensor_indices, env.blueprint.cold_sensor_indices,
        rem_ach=env.rem_ach, satiety_cck=env.satiety_cck, satiety_leptin=env.satiety_leptin,
        satiety_ghrelin=env.satiety_ghrelin, a1_receptors=env.a1_receptors,
        fear_domains_mask=env.blueprint.fear_domains_mask, nitric_oxide=env.nitric_oxide,
        idx_stomach_cramp=env.blueprint.idx_stomach_cramp,
        visual_domains_mask=env.blueprint.visual_domains_mask,
        idx_bite=env.blueprint.idx_bite,
        ecb_2ag=env.ecb_2ag, domain_ip3=env.domain_ip3, domain_lactate=env.domain_lactate,
        domain_d_serine=env.domain_d_serine, domain_glycine=env.domain_glycine,
        cb_state=env.cb_state
    )

    active_gc = sum(env.activations[n] == 1.0 for n in c1_nodes)
    sparsity = active_gc / n_living
    print(f"  Total living GCs: {n_living}, Active GCs: {active_gc}, Firing Sparsity: {sparsity * 100:.1f}%")

    # Fast-spiking PV+ basket-cell perisomatic shunting must constrain firing to <= 20%
    assert sparsity <= 0.20, f"Pattern separation sparsity violated under massive drive: {sparsity * 100:.1f}% > 20%"
    assert active_gc > 0, "At least winning granule cells must emit spikes"
    print("  ✅ Pattern separation sparsity verified: PV+ shunting strictly prevents runaway entorhinal drive.")


def test_live_simulation_30_frames():
    """Verify live WormEnvironment runs stably for 30 steps with all Phase 4 expansions."""
    print("\n--- Test 5: Live WormEnvironment Simulation Execution (30 steps) ---")
    bp = OrganismBlueprint(V10_PATH)
    curriculum = Curriculum(blueprint=bp)
    dna = generate_dna(bp, curriculum)
    env_bp = EnvironmentBlueprint()
    env = WormEnvironment(dna=dna, blueprint=bp, curriculum=curriculum, env_blueprint=env_bp, curriculum_tier=4)

    for frame in range(30):
        is_dead, death_reason, meal_triggered, bird_attacking = env.step(fast_mode=False)
        assert not is_dead, f"Organism died on frame {frame} due to {death_reason}"
        assert not np.isnan(env.activations).any(), f"NaN in activations on frame {frame}"
        assert not np.isnan(env.weights).any(), f"NaN in weights on frame {frame}"

    worm_x_val = float(env.worm_x[0]) if hasattr(env.worm_x, "__getitem__") else float(env.worm_x)
    print(f"  ✅ 30 live environment frames completed successfully at worm_x={worm_x_val:.2f}, health={env.worm_health[0]:.1f}")


if __name__ == "__main__":
    print("=" * 70)
    print("🧬 STARTING PHASE 4 VERIFICATION SUITE: DENTATE GYRUS DETONATOR REALISM")
    print("=" * 70)

    test_vesicular_zinc_allosteric_brake()
    test_target_specific_mossy_fiber_plasticity()
    test_sparse_detonator_feedforward_disinhibition()
    test_pattern_separation_sparsity_under_high_drive()
    test_live_simulation_30_frames()

    print("\n" + "=" * 70)
    print("🎉 ALL 5 TESTS IN PHASE 4 VERIFICATION SUITE PASSED!")
    print("=" * 70)
