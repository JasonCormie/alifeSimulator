import numpy as np
import os
import json
from models.organism import OrganismBlueprint
from core.physiology_engine import brain_step, compile_sparse_matrices_numba
from numba.typed import List

def make_test_buffers(blueprint):
    num_neurons = blueprint.num_neurons
    num_domains = blueprint.num_domains

    activations = np.zeros(num_neurons, dtype=np.float64)
    weights = np.zeros(num_neurons * num_neurons, dtype=np.float64)
    inputs = np.zeros(num_neurons, dtype=np.float64)
    neuron_health = np.ones(num_neurons, dtype=np.float64)
    calcium = np.zeros(num_neurons, dtype=np.float64)
    vesicles = np.full(num_neurons, blueprint.max_vesicle_pool, dtype=np.float64)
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

    csr_indices = np.zeros(num_neurons * num_neurons, dtype=np.int32)
    csr_indptr = np.zeros(num_neurons + 1, dtype=np.int32)
    csc_indices = np.zeros(num_neurons * num_neurons, dtype=np.int32)
    csc_indptr = np.zeros(num_neurons + 1, dtype=np.int32)

    vesicular_zinc = np.ones(num_neurons, dtype=np.float64)
    sac_ach = np.zeros(num_neurons, dtype=np.float64)
    sac_gaba = np.zeros(num_neurons, dtype=np.float64)

    circadian_phase = np.zeros(1, dtype=np.float64)
    vlpo_state = np.zeros(1, dtype=np.int32)
    rem_ach = np.zeros(1, dtype=np.float64)
    satiety_cck = np.zeros(1, dtype=np.float64)
    satiety_leptin = np.zeros(1, dtype=np.float64)
    satiety_ghrelin = np.ones(1, dtype=np.float64)
    a1_receptors = np.zeros(num_domains, dtype=np.float64)

    return {
        "num_neurons": num_neurons,
        "num_domains": num_domains,
        "activations": activations,
        "weights": weights,
        "inputs": inputs,
        "neuron_health": neuron_health,
        "calcium": calcium,
        "vesicles": vesicles,
        "node_traces": node_traces,
        "astrocyte_gaba": astrocyte_gaba,
        "ambient_gaba": ambient_gaba,
        "dopamine": dopamine,
        "serotonin": serotonin,
        "norepinephrine": norepinephrine,
        "acetylcholine": acetylcholine,
        "melatonin": melatonin,
        "stomach": stomach,
        "allowed_node_mask": allowed_node_mask,
        "resurrected_nodes": resurrected_nodes,
        "resurrected_domains": resurrected_domains,
        "coma_counter": coma_counter,
        "refractory_timers": refractory_timers,
        "node_to_domain": node_to_domain,
        "signals": signals,
        "adenosine_pool": adenosine_pool,
        "metabolic_waste": metabolic_waste,
        "neuron_fatigue": neuron_fatigue,
        "synaptic_tags": synaptic_tags,
        "csr_indices": csr_indices,
        "csr_indptr": csr_indptr,
        "csc_indices": csc_indices,
        "csc_indptr": csc_indptr,
        "vesicular_zinc": vesicular_zinc,
        "sac_ach": sac_ach,
        "sac_gaba": sac_gaba,
        "circadian_phase": circadian_phase,
        "vlpo_state": vlpo_state,
        "rem_ach": rem_ach,
        "satiety_cck": satiety_cck,
        "satiety_leptin": satiety_leptin,
        "satiety_ghrelin": satiety_ghrelin,
        "a1_receptors": a1_receptors
    }

def get_physio_dna(blueprint):
    for ckpt in ("champions/tier_2_best.npz", "champions/tier_1_best.npz", "champions/tier_0_best.npz"):
        if os.path.exists(ckpt):
            with np.load(ckpt) as data:
                dna = data['weights'] if 'weights' in data else data['dna']
            if blueprint.synapse_count < len(dna) <= blueprint.synapse_count + 64:
                physio = dna[blueprint.synapse_count:].copy()
                if len(physio) > 19:
                    physio[18] = 150.0
                    physio[19] = 150.0
                return physio
    physio = blueprint.physio_start.copy() if hasattr(blueprint, "physio_start") else np.full(30, 0.5, dtype=np.float64)
    physio[10] = 0.40
    physio[18] = 150.0
    physio[19] = 150.0
    return physio

def run_step(b, bp, frames_lived, physio_dna):
    brain_step(
        frames_lived,
        b["activations"], b["weights"], b["inputs"], b["neuron_health"],
        b["calcium"], b["vesicles"], b["node_traces"],
        b["astrocyte_gaba"], b["ambient_gaba"], b["dopamine"], b["serotonin"],
        b["norepinephrine"], b["acetylcholine"], b["melatonin"],
        b["stomach"], bp.max_stomach,
        b["allowed_node_mask"], b["resurrected_nodes"], b["resurrected_domains"],
        b["coma_counter"], b["refractory_timers"], b["node_to_domain"],
        b["signals"], bp.node_signs,
        b["adenosine_pool"], b["metabolic_waste"],
        b["neuron_fatigue"], b["synaptic_tags"],
        b["csr_indices"], b["csr_indptr"], b["csc_indices"], b["csc_indptr"],
        bp.neuron_type, bp.distance_buffer, bp.r_max, bp.node_biophysics_type,
        b["vesicular_zinc"], b["sac_ach"], b["sac_gaba"],
        b["num_neurons"], bp.max_astrocyte_gaba, bp.gaba_recovery_rate,
        bp.gaba_atp_tax, bp.calcium_spike, bp.calcium_decay,
        bp.vesicle_depletion_rate, bp.vesicle_recovery_rate,
        b["num_domains"], bp.trace_decay, bp.decay_rate,
        bp.flat_domains, bp.domain_offsets, bp.max_vesicle_pool,
        physio_dna,
        bp.flat_anatomy_mask, np.ones(b["num_neurons"] * b["num_neurons"], dtype=np.float64),
        bp.protected_nodes_mask, bp.neuro_domains_mask,
        bp.idx_hunger_hypothalamus, bp.idx_amygdala_cea, bp.idx_sated,
        bp.idx_eye_l, bp.idx_eye_r,
        b["vlpo_state"], bp.idx_pain_l, bp.idx_pain_r, bp.idx_pain_int,
        bp.motor_domain_mask,
        bp.coma_threshold, bp.toxic_threshold, bp.sleep_threshold,
        b["circadian_phase"], bp.idx_scn, bp.hot_sensor_indices, bp.cold_sensor_indices,
        b["rem_ach"], b["satiety_cck"], b["satiety_leptin"], b["satiety_ghrelin"], b["a1_receptors"]
    )

def test_abgc_hyper_excitability():
    print("=" * 65)
    print("🧪 1. IMMATURE abGC HYPER-EXCITABILITY & NOVEL PATTERN ENCODING")
    print("=" * 65)

    bp = OrganismBlueprint("species_org_v12.json")
    physio_dna = get_physio_dna(bp)
    p_act_thresh = physio_dna[10]

    b = make_test_buffers(bp)

    # Identify Mature DG cell (CORE1_L, Type 3) and Juvenile abGC (CORE2_L, Type 3)
    d_core1 = bp.domain_name_to_idx["CORE1_L"]
    d_core2 = bp.domain_name_to_idx["CORE2_L"]
    mature_candidates = [i for i in range(bp.num_neurons) if bp.node_biophysics_type[i] == 3 and b["node_to_domain"][i] == d_core1]
    abgc_candidates = [i for i in range(bp.num_neurons) if bp.node_biophysics_type[i] == 3 and b["node_to_domain"][i] == d_core2]

    assert len(mature_candidates) > 0, "No mature DG candidates in CORE1"
    assert len(abgc_candidates) > 0, "No abGC candidates in CORE2"

    mature_node = mature_candidates[0]
    abgc_node = abgc_candidates[0]

    print(f"  Mature DG Node: {mature_node} (Domain {d_core1}: CORE1, Type 3)")
    print(f"  abGC DG Node  : {abgc_node} (Domain {d_core2}: CORE2, Type 3)")

    # At Frame 150 (Stage 2 Critical Period start):
    # abGC threshold is 0.85 * p_act_thresh
    # Mature GC threshold is 1.00 * p_act_thresh
    expected_abgc_thresh = p_act_thresh * 0.85
    expected_mature_thresh = p_act_thresh * 1.00

    print(f"  Basal Act Thresh : {p_act_thresh:.4f}")
    print(f"  abGC Thresh (0.85x): {expected_abgc_thresh:.4f}")
    print(f"  Mature Thresh (1.00x): {expected_mature_thresh:.4f}")

    # Inject intermediate sensory signal: above abGC threshold, below mature threshold
    test_signal = p_act_thresh * 0.92
    b["inputs"][mature_node] = test_signal
    b["inputs"][abgc_node] = test_signal

    run_step(b, bp, 150, physio_dna)

    abgc_act = b["activations"][abgc_node]
    mature_act = b["activations"][mature_node]

    print(f"  Stimulus: {test_signal:.4f}")
    print(f"  abGC Activation  : {abgc_act:.1f} (Expected: 1.0 - Spiked)")
    print(f"  Mature Activation: {mature_act:.1f} (Expected: 0.0 - Silent)")

    assert abgc_act == 1.0, f"Expected immature abGC to fire on novel stimulus, got {abgc_act}"
    assert mature_act == 0.0, f"Expected mature DG GC to remain silent, got {mature_act}"
    print("  ✅ Immature abGC hyper-excitability validated: fires on novel stimuli while mature GCs remain silent.")

def test_plasticity_and_catastrophic_forgetting_protection():
    print("\n" + "=" * 65)
    print("🧪 2. 2.2x ENHANCED PLASTICITY & CATASTROPHIC FORGETTING PROTECTION")
    print("=" * 65)

    bp = OrganismBlueprint("species_org_v12.json")
    physio_dna = get_physio_dna(bp)
    physio_dna[0] = 0.05 # Standard Hebbian learning rate to exercise STC plasticity
    num_neurons = bp.num_neurons

    b = make_test_buffers(bp)

    d_core1 = bp.domain_name_to_idx["CORE1_L"]
    d_core2 = bp.domain_name_to_idx["CORE2_L"]
    mature_candidates = [i for i in range(num_neurons) if bp.node_biophysics_type[i] == 3 and b["node_to_domain"][i] == d_core1]
    abgc_candidates = [i for i in range(num_neurons) if bp.node_biophysics_type[i] == 3 and b["node_to_domain"][i] == d_core2]

    mature_node = mature_candidates[0]
    abgc_node = abgc_candidates[0]

    # Pick upstream BBB-permitted white-matter excitatory afferents into CORE1 and CORE2
    valid_srcs = [
        i for i in range(num_neurons)
        if bp.flat_anatomy_mask[i * num_neurons + mature_node] > 0
        and bp.flat_anatomy_mask[i * num_neurons + abgc_node] > 0
        and bp.neuron_type[i] == 1
        and bp.node_signs[i] > 0
        and bp.node_biophysics_type[i] == 0
    ]
    src_mature, src_abgc = valid_srcs[0], valid_srcs[1]

    w_mature_idx = src_mature * num_neurons + mature_node
    w_abgc_idx = src_abgc * num_neurons + abgc_node

    initial_weight = 0.50
    b["weights"][w_mature_idx] = initial_weight
    b["weights"][w_abgc_idx] = initial_weight

    compile_sparse_matrices_numba(
        b["weights"], num_neurons,
        b["csr_indices"], b["csr_indptr"], b["csc_indices"], b["csc_indptr"]
    )

    # Establish identical pre-existing synaptic tags and co-activity
    b["synaptic_tags"][w_mature_idx] = 0.20
    b["synaptic_tags"][w_abgc_idx] = 0.20

    # Flood both domains with dopamine for STC consolidation
    d_mature = b["node_to_domain"][mature_node]
    d_abgc = b["node_to_domain"][abgc_node]
    b["dopamine"][d_mature] = 1.0
    b["dopamine"][d_abgc] = 1.0
    b["acetylcholine"][d_mature] = 1.0
    b["acetylcholine"][d_abgc] = 1.0

    run_step(b, bp, 150, physio_dna)

    delta_mature = b["weights"][w_mature_idx] - initial_weight
    delta_abgc = b["weights"][w_abgc_idx] - initial_weight
    ratio = delta_abgc / delta_mature if delta_mature > 0 else 0.0

    print(f"  Mature GC Synaptic ΔW : +{delta_mature:.6f}")
    print(f"  abGC Synaptic ΔW      : +{delta_abgc:.6f}")
    print(f"  Plasticity Gain Ratio : {ratio:.2f}x (Expected: ~2.20x)")

    assert abs(ratio - 2.20) < 0.05, f"Expected ~2.20x plasticity boost for abGC, got {ratio:.2f}x"
    print("  ✅ 2.2x enhanced synaptic plasticity boost confirmed for immature abGC connections.")

    # Now verify catastrophic forgetting protection under intermediate novel input:
    # Mature DG retains initial weight while abGC updates to novel input
    p_act_thresh = physio_dna[10]
    b2 = make_test_buffers(bp)
    b2["weights"][w_mature_idx] = initial_weight
    b2["weights"][w_abgc_idx] = initial_weight
    compile_sparse_matrices_numba(
        b2["weights"], num_neurons,
        b2["csr_indices"], b2["csr_indptr"], b2["csc_indices"], b2["csc_indptr"]
    )
    # Feed novel intermediate stimulus
    b2["inputs"][mature_node] = p_act_thresh * 1.10
    b2["inputs"][abgc_node] = p_act_thresh * 1.10
    b2["dopamine"][d_mature] = 0.5
    b2["dopamine"][d_abgc] = 0.5

    run_step(b2, bp, 150, physio_dna)

    mature_final_w = b2["weights"][w_mature_idx]
    print(f"  Protected Mature Weight after Novel Input: {mature_final_w:.4f} (Original: {initial_weight:.4f})")
    assert mature_final_w == initial_weight, f"Mature weight corrupted! Expected {initial_weight}, got {mature_final_w}"
    print("  ✅ Catastrophic forgetting prevented: Mature GC circuit preserved intact.")

def test_developmental_maturation_trajectory():
    print("\n" + "=" * 65)
    print("🧪 3. DEVELOPMENTAL MATURATION TRAJECTORY (150 -> 300 FRAMES)")
    print("=" * 65)

    bp = OrganismBlueprint("species_org_v12.json")
    physio_dna = get_physio_dna(bp)
    p_act_thresh = physio_dna[10]

    b = make_test_buffers(bp)
    d_core2 = bp.domain_name_to_idx["CORE2_L"]
    abgc_node = [i for i in range(bp.num_neurons) if bp.node_biophysics_type[i] == 3 and b["node_to_domain"][i] == d_core2][0]

    test_frames = [150, 187, 225, 262, 300, 350]
    for frame in test_frames:
        nr2a_mat = (frame - 150.0) / 150.0 if frame < 300 else 1.0
        expected_scale = 0.85 + (0.95 * nr2a_mat) if frame < 300 else 1.80
        expected_thresh = p_act_thresh * expected_scale

        # Test with signal just below expected threshold (should NOT fire)
        b_sub = make_test_buffers(bp)
        b_sub["satiety_ghrelin"][0] = 1.0 # Zero noise multiplier for deterministic threshold probe
        b_sub["satiety_leptin"][0] = 0.0
        b_sub["inputs"][abgc_node] = expected_thresh - 0.02
        run_step(b_sub, bp, frame, physio_dna)
        act_sub = b_sub["activations"][abgc_node]

        # Test with signal just above expected threshold (should FIRE)
        b_supra = make_test_buffers(bp)
        b_supra["satiety_ghrelin"][0] = 1.0 # Zero noise multiplier for deterministic threshold probe
        b_supra["satiety_leptin"][0] = 0.0
        b_supra["inputs"][abgc_node] = expected_thresh + 0.02
        run_step(b_supra, bp, frame, physio_dna)
        act_supra = b_supra["activations"][abgc_node]

        print(f"  Frame {frame:3d} | NR2A Mat: {nr2a_mat:4.2f} | Thresh Scale: {expected_scale:4.2f}x | Sub: {act_sub:.0f} | Supra: {act_supra:.0f}")
        assert act_sub == 0.0, f"Frame {frame}: Expected subthreshold input to remain silent"
        assert act_supra == 1.0, f"Frame {frame}: Expected suprathreshold input to fire"

    print("  ✅ Developmental maturation trajectory verified: 0.85x smoothly scales to 1.80x adult baseline.")

def test_dynamic_adult_neurogenesis_resurrection():
    print("\n" + "=" * 65)
    print("🧪 4. DYNAMIC ADULT NEUROGENESIS & DG CELL RESURRECTION")
    print("=" * 65)

    bp = OrganismBlueprint("species_org_v12.json")
    physio_dna = get_physio_dna(bp)
    p_act_thresh = physio_dna[10]

    # Verify neurogenesis domains configured in blueprint
    d_core1 = bp.domain_name_to_idx["CORE1_L"]
    d_core2 = bp.domain_name_to_idx["CORE2_L"]
    assert bp.neuro_domains_mask[d_core1] == True, "CORE1_L must have neurogenesis enabled"
    assert bp.neuro_domains_mask[d_core2] == True, "CORE2_L must have neurogenesis enabled"
    assert bp.neuro_domains_mask[bp.domain_name_to_idx["CORE1_R"]] == True, "CORE1_R must have neurogenesis enabled"
    assert bp.neuro_domains_mask[bp.domain_name_to_idx["CORE2_R"]] == True, "CORE2_R must have neurogenesis enabled"
    print(f"  Neurogenesis Enabled Domains: CORE1 (Domain {d_core1}) & CORE2 (Domain {d_core2})")

    b = make_test_buffers(bp)

    # In adult stage (frames >= 300), pick a DG node in CORE1 and kill it (apoptosis)
    dg_node = [i for i in range(bp.num_neurons) if bp.node_biophysics_type[i] == 3 and b["node_to_domain"][i] == d_core1][0]
    d_dg = b["node_to_domain"][dg_node]

    b["neuron_health"][dg_node] = 0.0 # Apoptotic cell
    b["node_traces"][dg_node] = 0.0   # Dead cell has zero trace
    assert b["neuron_health"][dg_node] == 0.0

    # Set up high satiety and metabolic demand in domain
    b["stomach"][0] = bp.max_stomach * 0.95 # Well sated (> 0.8 * max_stomach)
    # Force high domain demand by having high node traces on surviving nodes
    for n in bp.astrocyte_domains[d_dg]:
        if n != dg_node:
            b["node_traces"][n] = 0.50

    # Ensure 100% neurogenesis trigger probability for testing
    physio_dna[14] = 1.00 # p_neuro_prob
    physio_dna[15] = 0.10 # p_neuro_demand

    run_step(b, bp, 350, physio_dna)

    resurrected = b["resurrected_nodes"][dg_node]
    health = b["neuron_health"][dg_node]

    print(f"  Apoptotic DG Node {dg_node} Status:")
    print(f"    • Neuron Health      : {health:.2f} (Expected: 1.00)")
    print(f"    • Resurrected Flag   : {resurrected} (Expected: True)")
    print(f"    • Resurrected Domain : {b['resurrected_domains'][dg_node]} (Expected: {d_dg})")

    assert health == 1.0, f"Expected cell to be resurrected, got health {health}"
    assert resurrected == True, "Expected resurrected_nodes flag to be set"

    # Now verify the resurrected adult-born GC behaves as an immature hyper-excitable abGC
    # Its threshold must be 0.85x p_act_thresh, even though frames_lived is 350 (adult)!
    b_test = make_test_buffers(bp)
    b_test["satiety_ghrelin"][0] = 1.0 # Zero noise for deterministic probe
    b_test["satiety_leptin"][0] = 0.0
    b_test["resurrected_nodes"][dg_node] = True
    test_sub_signal = p_act_thresh * 1.10 # > 0.85x, but < 1.80x
    b_test["inputs"][dg_node] = test_sub_signal

    run_step(b_test, bp, 350, physio_dna)
    act = b_test["activations"][dg_node]

    print(f"  Resurrected Cell Adult Activation on 1.10x Input: {act:.1f} (Expected: 1.0 - Hyper-excitable)")
    assert act == 1.0, f"Expected resurrected abGC to fire with 0.85x immature threshold, got {act}"

    print("  ✅ Adult neurogenesis dynamically resurrects DG cells as hyper-excitable immature abGCs.")

def test_live_champions_tier0_to_tier2_abgc():
    print("\n" + "=" * 65)
    print("🧪 5. LIVE CHAMPION CHECKPOINTS (TIER 0 .. TIER 2)")
    print("=" * 65)
    from core.curriculum import Curriculum
    from models.environment import EnvironmentBlueprint
    from systems.simulator import WormEnvironment
    from systems.state_manager import _upgrade_physio_tail_if_compatible

    env_bp = EnvironmentBlueprint()
    for tier_id, path in ((0, "champions/tier_0_best.npz"), (1, "champions/tier_1_best.npz"), (2, "champions/tier_2_best.npz")):
        if not os.path.exists(path):
            print(f"  [INFO] {path} not present; skipping Tier {tier_id} live abGC check.")
            continue
        with np.load(path) as data:
            dna = data['weights'] if 'weights' in data else data['dna']
            ckpt_seed = int(data['seed']) if 'seed' in data else 42
        species_path = "species_org_v12.json"
        bp = OrganismBlueprint(species_path, seed=ckpt_seed)
        cm = Curriculum(blueprint=bp, seed=ckpt_seed)
        if len(dna) < bp.synapse_count:
            from core.genetics import generate_dna
            print(f"  [INFO] {path} is pre-v12 ({len(dna)} < {bp.synapse_count}); using synthetic v12 Tier {tier_id} genome.")
            dna = generate_dna(bp, cm, target_tier=tier_id, seed=ckpt_seed)
        dna = _upgrade_physio_tail_if_compatible(dna, bp, bp.dna_length)
        assert len(dna) == bp.dna_length, f"{path} length mismatch: {len(dna)} != {bp.dna_length}"
        env = WormEnvironment(dna, bp, cm, 1000.0, env_bp, curriculum_tier=tier_id)
        core1_key = "CORE1_L" if "CORE1_L" in bp.domain_name_to_idx else "CORE1"
        core2_key = "CORE2_L" if "CORE2_L" in bp.domain_name_to_idx else "CORE2"
        d_core1 = bp.domain_name_to_idx[core1_key]
        d_core2 = bp.domain_name_to_idx[core2_key]
        assert bp.abgc_domains_mask[d_core2] == True
        assert bp.neuro_domains_mask[d_core1] == True and bp.neuro_domains_mask[d_core2] == True
        assert len(env.physio_dna) == len(bp.physio_start)
        print(f"  ✅ Tier {tier_id} ({species_path}, seed={ckpt_seed}, N={bp.num_neurons}, genes={len(env.physio_dna)}) abGC masks & WormEnvironment verified.")

if __name__ == "__main__":
    test_abgc_hyper_excitability()
    test_plasticity_and_catastrophic_forgetting_protection()
    test_developmental_maturation_trajectory()
    test_dynamic_adult_neurogenesis_resurrection()
    test_live_champions_tier0_to_tier2_abgc()
    print("\n" + "=" * 65)
    print("🎉 ALL ADULT-BORN GRANULE CELL (abGC) INTEGRATION TESTS PASSED 100%!")
    print("=" * 65)
