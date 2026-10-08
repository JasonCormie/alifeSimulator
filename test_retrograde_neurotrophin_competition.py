# test_retrograde_neurotrophin_competition.py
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
    physio_dna[18] = 150.0 # emb_dur
    physio_dna[19] = 150.0 # juv_dur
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

def test_target_deprivation_and_axon_retraction():
    print("=" * 65)
    print("🧪 1. TARGET DEPRIVATION & ACTIVE AXONAL RETRACTION")
    print("=" * 65)
    blueprint = OrganismBlueprint("species_org_v7_3.json")
    b = make_test_buffers(blueprint)
    num_neurons = blueprint.num_neurons

    # Unprotected White Matter node 70 (Type 1) connects to Target 85 (distance 15.0)
    src = 70
    target = 85
    w_idx = src * num_neurons + target
    initial_w = 0.50
    b["weights"][w_idx] = initial_w

    compile_sparse_matrices_numba(
        b["weights"], num_neurons,
        b["csr_indices"], b["csr_indptr"], b["csc_indices"], b["csc_indptr"]
    )

    # Condition: Target is dead/dormant (no neurotrophin support)
    b["neuron_health"][target] = 0.0 # Apoptotic target

    # Run for 20 frames in adult stage (frames_lived = 350)
    for _ in range(20):
        run_step(b, blueprint, frames_lived=350)

    final_w = b["weights"][w_idx]
    print(f"  Target Deprived Axon Weight: {initial_w:.4f} -> {final_w:.4f}")
    assert final_w < initial_w, "Axon to dead/dormant target must undergo retrograde retraction"
    print("  ✅ Target-deprived axon successfully underwent active retrograde retraction.")

def test_target_functional_rescue():
    print("\n" + "=" * 65)
    print("🧪 2. TARGET FUNCTIONAL RESCUE (CORRELATED RETROGRADE SURVIVAL)")
    print("=" * 65)
    blueprint = OrganismBlueprint("species_org_v7_3.json")
    b = make_test_buffers(blueprint)
    num_neurons = blueprint.num_neurons

    src = 70
    target = 85
    w_idx = src * num_neurons + target
    initial_w = 0.50
    b["weights"][w_idx] = initial_w

    compile_sparse_matrices_numba(
        b["weights"], num_neurons,
        b["csr_indices"], b["csr_indptr"], b["csc_indices"], b["csc_indptr"]
    )

    # Condition: Target is healthy, highly active, and calcium-rich
    b["neuron_health"][target] = 1.0
    b["node_traces"][target] = 1.0
    b["calcium"][target] = 0.8
    b["node_traces"][src] = 1.0 # Source is actively correlating

    # Run 20 frames
    for _ in range(20):
        # Keep source and target active
        b["node_traces"][src] = 1.0
        b["node_traces"][target] = 1.0
        b["calcium"][target] = 0.8
        run_step(b, blueprint, frames_lived=350)

    final_w = b["weights"][w_idx]
    print(f"  Target Rescued Axon Weight: {initial_w:.4f} -> {final_w:.4f}")
    assert final_w >= initial_w * 0.98, "Correlated axon supported by target NT must resist retraction"
    print("  ✅ Target-derived neurotrophic support successfully protected functional axon.")

def test_multi_afferent_convergence_competition():
    print("\n" + "=" * 65)
    print("🧪 3. MULTI-AFFERENT CONVERGENCE COMPETITION")
    print("=" * 65)
    blueprint = OrganismBlueprint("species_org_v7_3.json")
    b = make_test_buffers(blueprint)
    num_neurons = blueprint.num_neurons

    target = 85
    src_winner = 70 # Active White Matter node, high weight
    src_loser = 74  # Inactive White Matter node, weak weight

    w_winner_idx = src_winner * num_neurons + target
    w_loser_idx = src_loser * num_neurons + target

    b["weights"][w_winner_idx] = 0.80
    b["weights"][w_loser_idx] = 0.15

    compile_sparse_matrices_numba(
        b["weights"], num_neurons,
        b["csr_indices"], b["csr_indptr"], b["csc_indices"], b["csc_indptr"]
    )

    b["neuron_health"][target] = 1.0
    b["node_traces"][target] = 0.5

    # Run 30 frames where winner is active and loser is dormant
    for _ in range(30):
        b["node_traces"][src_winner] = 0.8
        b["node_traces"][src_loser] = 0.01
        b["node_traces"][target] = 0.5
        run_step(b, blueprint, frames_lived=350)

    w_winner_final = b["weights"][w_winner_idx]
    w_loser_final = b["weights"][w_loser_idx]

    print(f"  Dominant Driver (Winner) Axon: 0.8000 -> {w_winner_final:.4f}")
    print(f"  Dormant Bystander (Loser) Axon: 0.1500 -> {w_loser_final:.4f}")

    winner_retention = w_winner_final / 0.80
    loser_retention = w_loser_final / 0.15
    print(f"  Winner Retention: {winner_retention:.1%} | Loser Retention: {loser_retention:.1%}")

    assert loser_retention < winner_retention, "Loser must suffer greater retrograde starvation than winner"
    assert w_loser_final < 0.15, "Dormant competitor must undergo axonal retraction"
    print("  ✅ Multi-afferent competition: Dominant driver captures target NT while dormant competitor is culled.")

def test_somatic_retrograde_apoptosis_vs_survival():
    print("\n" + "=" * 65)
    print("🧪 4. SOMATIC RETROGRADE APOPTOSIS VS. SURVIVAL")
    print("=" * 65)
    blueprint = OrganismBlueprint("species_org_v7_3.json")
    b = make_test_buffers(blueprint)
    num_neurons = blueprint.num_neurons

    # Neuron 70 has healthy target; Neuron 74 has dead target
    n_supported = 70
    n_starved = 74
    target_good = 85
    target_dead = 86

    w_good_idx = n_supported * num_neurons + target_good
    w_dead_idx = n_starved * num_neurons + target_dead

    b["weights"][w_good_idx] = 0.70
    b["weights"][w_dead_idx] = 0.70

    compile_sparse_matrices_numba(
        b["weights"], num_neurons,
        b["csr_indices"], b["csr_indptr"], b["csc_indices"], b["csc_indptr"]
    )

    b["neuron_health"][target_good] = 1.0
    b["neuron_health"][target_dead] = 0.0 # Target dead

    # Start both somas at 0.80 health
    b["neuron_health"][n_supported] = 0.80
    b["neuron_health"][n_starved] = 0.80

    for _ in range(50):
        b["node_traces"][n_supported] = 1.0
        b["node_traces"][target_good] = 1.0
        b["node_traces"][n_starved] = 0.05
        run_step(b, blueprint, frames_lived=350)

    health_supported = b["neuron_health"][n_supported]
    health_starved = b["neuron_health"][n_starved]

    print(f"  Supported Parent Soma Health: 0.8000 -> {health_supported:.4f}")
    print(f"  Starved Parent Soma Health  : 0.8000 -> {health_starved:.4f}")

    assert health_supported > 0.80, "Supported soma should heal via retrograde Trk signaling"
    assert health_starved < 0.80, "Starved soma should decay towards retrograde apoptosis"
    print("  ✅ Somatic retrograde apoptosis: Target deprivation starves parent soma, while target feedback rescues it.")

def test_embryonic_grace_period():
    print("\n" + "=" * 65)
    print("🧪 5. EMBRYONIC GRACE PERIOD & IMMUNITY")
    print("=" * 65)
    blueprint = OrganismBlueprint("species_org_v7_3.json")
    b = make_test_buffers(blueprint)
    num_neurons = blueprint.num_neurons

    src = 70
    target = 85
    w_idx = src * num_neurons + target
    initial_w = 0.50
    b["weights"][w_idx] = initial_w

    compile_sparse_matrices_numba(
        b["weights"], num_neurons,
        b["csr_indices"], b["csr_indptr"], b["csc_indices"], b["csc_indptr"]
    )

    # Frame 50 (Stage 1 Embryonic development: emb_dur = 150)
    # Target is inactive
    b["neuron_health"][target] = 1.0
    b["node_traces"][target] = 0.0
    b["node_traces"][src] = 0.05

    initial_health = b["neuron_health"][src]
    for _ in range(10):
        run_step(b, blueprint, frames_lived=50) # Embryonic

    final_health = b["neuron_health"][src]
    print(f"  Embryonic Frame 50 Soma Health: {initial_health:.4f} -> {final_health:.4f}")
    assert final_health == initial_health, "Embryonic neurons must not suffer retrograde apoptotic decay during synaptogenesis"
    print("  ✅ Embryonic grace period verified: Nascent circuits protected during initial synaptogenesis.")

if __name__ == "__main__":
    test_target_deprivation_and_axon_retraction()
    test_target_functional_rescue()
    test_multi_afferent_convergence_competition()
    test_somatic_retrograde_apoptosis_vs_survival()
    test_embryonic_grace_period()
    print("\n🎉 ALL RETROGRADE NEUROTROPHIN COMPETITION TESTS PASSED 100%!")
