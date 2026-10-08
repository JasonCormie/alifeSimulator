# test_cognitive_sparsity_curriculum.py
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
    flat_tier_mask = np.ones(num_neurons * num_neurons, dtype=np.float64)
    vlpo_state = np.zeros(1, dtype=np.int32)
    circadian_phase = np.zeros(1, dtype=np.float64)
    rem_ach = np.zeros(1, dtype=np.float64)
    satiety_cck = np.zeros(1, dtype=np.float64)
    satiety_leptin = np.full(1, 0.5, dtype=np.float64)
    satiety_ghrelin = np.zeros(1, dtype=np.float64)
    a1_receptors = np.zeros(num_domains, dtype=np.float64)

    return {
        "activations": activations, "weights": weights, "inputs": inputs,
        "neuron_health": neuron_health, "calcium": calcium, "vesicles": vesicles,
        "traces": traces, "node_traces": node_traces, "astrocyte_gaba": astrocyte_gaba,
        "ambient_gaba": ambient_gaba, "dopamine": dopamine, "serotonin": serotonin,
        "norepinephrine": norepinephrine, "acetylcholine": acetylcholine, "melatonin": melatonin,
        "stomach": stomach, "allowed_node_mask": allowed_node_mask,
        "resurrected_nodes": resurrected_nodes, "resurrected_domains": resurrected_domains,
        "coma_counter": coma_counter, "refractory_timers": refractory_timers,
        "node_to_domain": node_to_domain, "signals": signals, "adenosine_pool": adenosine_pool,
        "metabolic_waste": metabolic_waste, "neuron_fatigue": neuron_fatigue,
        "synaptic_tags": synaptic_tags, "csr_indices": csr_indices, "csr_indptr": csr_indptr,
        "csc_indices": csc_indices, "csc_indptr": csc_indptr, "vesicular_zinc": vesicular_zinc,
        "sac_ach": sac_ach, "sac_gaba": sac_gaba, "neurogenesis_events": neurogenesis_events,
        "physio_dna": physio_dna, "flat_tier_mask": flat_tier_mask, "vlpo_state": vlpo_state,
        "circadian_phase": circadian_phase, "rem_ach": rem_ach, "satiety_cck": satiety_cck,
        "satiety_leptin": satiety_leptin, "satiety_ghrelin": satiety_ghrelin,
        "a1_receptors": a1_receptors
    }

def run_step(b, blueprint, frames_lived=350):
    brain_step(
        False, frames_lived,
        b["activations"], b["weights"], b["inputs"], b["neuron_health"],
        b["calcium"], b["vesicles"], b["traces"], b["node_traces"],
        b["astrocyte_gaba"], b["ambient_gaba"], b["dopamine"], b["serotonin"],
        b["norepinephrine"], b["acetylcholine"], b["melatonin"],
        b["stomach"], blueprint.max_stomach,
        b["allowed_node_mask"], b["resurrected_nodes"], b["resurrected_domains"], b["coma_counter"],
        b["refractory_timers"], b["node_to_domain"],
        b["signals"], blueprint.node_signs,
        b["adenosine_pool"], b["metabolic_waste"],
        b["neuron_fatigue"], b["synaptic_tags"],
        b["csr_indices"], b["csr_indptr"], b["csc_indices"], b["csc_indptr"],
        blueprint.neuron_type, blueprint.distance_buffer, blueprint.r_max, blueprint.node_biophysics_type,
        b["vesicular_zinc"], b["sac_ach"], b["sac_gaba"], b["neurogenesis_events"],
        blueprint.num_neurons, blueprint.max_astrocyte_gaba, blueprint.gaba_recovery_rate,
        blueprint.gaba_atp_tax, blueprint.calcium_spike, blueprint.calcium_decay,
        blueprint.vesicle_depletion_rate, blueprint.vesicle_recovery_rate,
        blueprint.num_domains, blueprint.trace_decay, 0.99,
        blueprint.flat_domains, blueprint.domain_offsets, blueprint.max_vesicle_pool,
        b["physio_dna"], blueprint.flat_anatomy_mask, b["flat_tier_mask"],
        blueprint.protected_nodes_mask, blueprint.neuro_domains_mask,
        blueprint.idx_hunger_hypothalamus, blueprint.idx_amygdala_bla, blueprint.idx_amygdala_cea, blueprint.idx_sated,
        blueprint.idx_eye_l, blueprint.idx_eye_r,
        b["vlpo_state"], blueprint.idx_pain_l, blueprint.idx_pain_r, blueprint.idx_pain_int,
        blueprint.motor_domain_mask,
        blueprint.coma_threshold, blueprint.seizure_threshold, blueprint.toxic_threshold, blueprint.sleep_threshold,
        b["circadian_phase"], blueprint.idx_scn, blueprint.hot_sensor_indices, blueprint.cold_sensor_indices,
        b["rem_ach"], b["satiety_cck"], b["satiety_leptin"], b["satiety_ghrelin"], b["a1_receptors"]
    )

def test_tier0_sparse_unlocked_cohort():
    print("=" * 65)
    print("🧪 1. TIER 0 SPARSE CURRICULUM SCALING (No Artificial Throttling)")
    print("=" * 65)
    blueprint = OrganismBlueprint("species_org_v7_3.json")
    curriculum = Curriculum(blueprint=blueprint)

    b = make_test_buffers(blueprint)

    # Set up Tier 0 unlocked mask
    unlocked_tier0 = curriculum.get_all_unlocked_nodes_up_to(0)
    b["allowed_node_mask"].fill(False)
    b["allowed_node_mask"][unlocked_tier0] = True

    # Identify Tier 0 DG Granule Cells
    dg_nodes = np.where(blueprint.node_biophysics_type == 3)[0]
    unlocked_dg = [n for n in dg_nodes if b["allowed_node_mask"][n]]

    print(f"  Total Blueprint DG Nodes: {len(dg_nodes)}")
    print(f"  Tier 0 Unlocked DG Nodes: {len(unlocked_dg)} (Cohort: {unlocked_dg})")
    assert len(unlocked_dg) > 0, "Tier 0 should have unlocked DG nodes"
    assert len(unlocked_dg) <= 12, "Tier 0 should be structurally sparse"

    # Stimulate all unlocked Tier 0 DG nodes
    for n in unlocked_dg:
        b["inputs"][n] = 2.5 # Suprathreshold drive

    run_step(b, blueprint, frames_lived=350)

    active_tier0_dg = np.sum(b["activations"][unlocked_dg] > 0.0)
    print(f"  Active Tier 0 DG Nodes  : {active_tier0_dg} / {len(unlocked_dg)}")
    
    # Crucial architectural assertion:
    # At Tier 0, the sparse cohort must NOT be throttled to 1 node or extinguished!
    # All or most stimulated unlocked nodes must fire to transmit independent sensory features.
    assert active_tier0_dg >= min(3, len(unlocked_dg)), (
        f"Tier 0 DG nodes were artificially strangled! Active: {active_tier0_dg}, Expected >= {min(3, len(unlocked_dg))}"
    )
    print("  ✅ Tier 0 sparse unlocked cohort preserved without artificial 1-node throttling.")

def test_tier_scaling_sparsity_convergence():
    print("\n" + "=" * 65)
    print("🧪 2. CURRICULUM SCALING SPARSITY CONVERGENCE (Tier 0 -> Tier 5)")
    print("=" * 65)
    blueprint = OrganismBlueprint("species_org_v7_3.json")
    curriculum = Curriculum(blueprint=blueprint)
    dg_nodes = np.where(blueprint.node_biophysics_type == 3)[0]

    for tier in [0, 1, 2, 3, 5]:
        b = make_test_buffers(blueprint)
        unlocked = curriculum.get_all_unlocked_nodes_up_to(tier)
        b["allowed_node_mask"].fill(False)
        b["allowed_node_mask"][unlocked] = True

        unlocked_dg = [n for n in dg_nodes if b["allowed_node_mask"][n]]
        if len(unlocked_dg) == 0:
            continue

        for n in unlocked_dg:
            b["inputs"][n] = 2.5 # Flood with suprathreshold stimulus

        run_step(b, blueprint, frames_lived=350)
        active_dg = np.sum(b["activations"][unlocked_dg] > 0.0)
        pct = (active_dg / len(unlocked_dg)) * 100.0
        print(f"  Tier {tier}: Unlocked DG = {len(unlocked_dg):2d} | Active = {active_dg:2d} ({pct:5.1f}%)")

        if tier == 5:
            # Mature Tier 5 network must strictly enforce <= 10% ceiling
            max_allowed = max(1, int(len(unlocked_dg) * 0.10))
            assert active_dg <= max_allowed, (
                f"Tier 5 active DG ({active_dg}) exceeded 10% ceiling ({max_allowed})"
            )
            print(f"     -> Verified Tier 5 strict <= 10% ceiling ({active_dg} <= {max_allowed})")
        else:
            # Lower tiers must preserve transmission capacity (at least 3 nodes active)
            assert active_dg >= min(3, len(unlocked_dg)), (
                f"Tier {tier} active DG ({active_dg}) was artificially suppressed below {min(3, len(unlocked_dg))}"
            )

    print("  ✅ Graceful curriculum transition from Tier 0 structural sparsity to Tier 5 functional sparsity verified.")

def test_dg_and_mc_feedback_ambient_gaba():
    print("\n" + "=" * 65)
    print("🧪 3. DENTATE GYRUS & MOSSY CELL FEEDBACK AMBIENT GABA")
    print("=" * 65)
    blueprint = OrganismBlueprint("species_org_v7_3.json")
    b = make_test_buffers(blueprint)
    dg_nodes = np.where(blueprint.node_biophysics_type == 3)[0]
    mc_nodes = np.where(blueprint.node_biophysics_type == 4)[0]

    dg_test = dg_nodes[0]
    dg_dom = b["node_to_domain"][dg_test]
    initial_dg_gaba = float(b["ambient_gaba"][dg_dom])

    b["inputs"][dg_test] = 2.0
    run_step(b, blueprint, frames_lived=350)
    final_dg_gaba = float(b["ambient_gaba"][dg_dom])

    print(f"  DG Spiking: Domain {dg_dom} Ambient GABA: {initial_dg_gaba:.3f} -> {final_dg_gaba:.3f}")
    assert final_dg_gaba > initial_dg_gaba, "DG firing should drive local basket-cell ambient GABA feedback"
    print("  ✅ DG Granule Cell firing elevates local basket-cell GABA tone.")

    # Test Mossy Cell wide-field projection to DG domains
    b2 = make_test_buffers(blueprint)
    mc_test = mc_nodes[0]
    mc_dom = b2["node_to_domain"][mc_test]
    init_mc_gaba = float(b2["ambient_gaba"][mc_dom])
    init_d6_gaba = float(b2["ambient_gaba"][6])
    init_d9_gaba = float(b2["ambient_gaba"][9])

    b2["inputs"][mc_test] = 1.0 # Robust suprathreshold drive for EIF upstroke
    run_step(b2, blueprint, frames_lived=350)

    final_mc_gaba = float(b2["ambient_gaba"][mc_dom])
    final_d6_gaba = float(b2["ambient_gaba"][6])
    final_d9_gaba = float(b2["ambient_gaba"][9])

    print(f"  MC Spiking: MC Domain {mc_dom} GABA: {init_mc_gaba:.3f} -> {final_mc_gaba:.3f}")
    print(f"              DG Domain 6 GABA     : {init_d6_gaba:.3f} -> {final_d6_gaba:.3f}")
    print(f"              DG Domain 9 GABA     : {init_d9_gaba:.3f} -> {final_d9_gaba:.3f}")

    assert final_mc_gaba > init_mc_gaba, "MC firing should elevate its own hilus GABA"
    assert final_d6_gaba > init_d6_gaba, "MC firing should drive wide-field feedback to DG Domain 6"
    assert final_d9_gaba > init_d9_gaba, "MC firing should drive wide-field feedback to DG Domain 9"
    print("  ✅ Hilar Mossy Cell drives wide-field commissural/associational basket-cell feedback across DG domains.")

def test_vesicular_zinc_postsynaptic_antagonism():
    print("\n" + "=" * 65)
    print("🧪 4. POSTSYNAPTIC VESICULAR ZINC (Zn2+) ANTAGONISM")
    print("=" * 65)
    blueprint = OrganismBlueprint("species_org_v7_3.json")
    b = make_test_buffers(blueprint)
    dg_nodes = np.where(blueprint.node_biophysics_type == 3)[0]
    dg_src = dg_nodes[0]
    target_node = 800 # Downstream interneuron / core node

    num_neurons = blueprint.num_neurons
    w_idx = dg_src * num_neurons + target_node
    b["weights"][w_idx] = 0.80

    compile_sparse_matrices_numba(
        b["weights"], num_neurons,
        b["csr_indices"], b["csr_indptr"], b["csc_indices"], b["csc_indptr"]
    )

    # Condition 1: High vesicular zinc (loaded boutons)
    b["activations"][dg_src] = 1.0 # Active DG spiking
    b["vesicular_zinc"][dg_src] = 1.0 # High zinc
    run_step(b, blueprint, frames_lived=350)
    act_with_zinc = float(b["activations"][target_node])

    # Condition 2: Depleted vesicular zinc (cleared boutons)
    b2 = make_test_buffers(blueprint)
    b2["weights"][w_idx] = 0.80
    compile_sparse_matrices_numba(
        b2["weights"], num_neurons,
        b2["csr_indices"], b2["csr_indptr"], b2["csc_indices"], b2["csc_indptr"]
    )
    b2["activations"][dg_src] = 1.0 # Active DG spiking
    b2["vesicular_zinc"][dg_src] = 0.0 # Zero zinc (no antagonism)
    run_step(b2, blueprint, frames_lived=350)
    act_without_zinc = float(b2["activations"][target_node])

    print(f"  Postsynaptic Activation with Zn2+ (1.0) : {act_with_zinc:.1f}")
    print(f"  Postsynaptic Activation without Zn2+ (0.0): {act_without_zinc:.1f}")
    assert act_without_zinc >= act_with_zinc, (
        f"Zinc should antagonize excitatory drive: {act_without_zinc} vs {act_with_zinc}"
    )
    print("  ✅ Vesicular zinc non-competitively antagonizes postsynaptic excitation.")

if __name__ == "__main__":
    test_tier0_sparse_unlocked_cohort()
    test_tier_scaling_sparsity_convergence()
    test_dg_and_mc_feedback_ambient_gaba()
    test_vesicular_zinc_postsynaptic_antagonism()
    print("\n🎉 ALL COGNITIVE SPARSITY & CURRICULUM INTEGRATION TESTS PASSED!")
