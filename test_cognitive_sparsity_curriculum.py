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
    print("🧪 1. TIER 1 INITIAL DG COHORT SCALING (No Artificial Throttling)")
    print("=" * 65)
    blueprint = OrganismBlueprint("species_org_v7_3.json")
    curriculum = Curriculum(blueprint=blueprint)

    b = make_test_buffers(blueprint)

    # In Curriculum Level 2, DG nodes are unlocked in Tier 1
    unlocked_tier1 = curriculum.get_all_unlocked_nodes_up_to(1)
    b["allowed_node_mask"].fill(False)
    b["allowed_node_mask"][unlocked_tier1] = True

    # Identify Tier 1 DG Granule Cells
    dg_nodes = np.where(blueprint.node_biophysics_type == 3)[0]
    unlocked_dg = [n for n in dg_nodes if b["allowed_node_mask"][n]]

    print(f"  Total Blueprint DG Nodes: {len(dg_nodes)}")
    print(f"  Tier 1 Unlocked DG Nodes: {len(unlocked_dg)} (Cohort: {unlocked_dg})")
    assert len(unlocked_dg) > 0, "Tier 1 should have unlocked DG nodes"

    # Stimulate all unlocked Tier 1 DG nodes
    for n in unlocked_dg:
        b["inputs"][n] = 2.5 # Suprathreshold drive

    run_step(b, blueprint, frames_lived=350)

    active_tier1_dg = np.sum(b["activations"][unlocked_dg] > 0.0)
    print(f"  Active Tier 1 DG Nodes  : {active_tier1_dg} / {len(unlocked_dg)}")
    
    # Crucial architectural assertion:
    # At early tiers, the sparse cohort must NOT be throttled to 1 node or extinguished!
    # Minimal functional basis (up to 6 cells) must be preserved.
    assert active_tier1_dg >= min(3, len(unlocked_dg)), (
        f"Tier 1 DG nodes were artificially strangled! Active: {active_tier1_dg}, Expected >= {min(3, len(unlocked_dg))}"
    )
    print("  ✅ Tier 1 initial DG unlocked cohort preserved without artificial 1-node throttling.")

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

def test_domain_local_pv_basket_shunting_invariants():
    print("\n" + "=" * 65)
    print("🧪 5. DOMAIN-LOCAL PV+ BASKET SHUNTING & ZERO PHANTOM GABA LEAK")
    print("=" * 65)
    blueprint = OrganismBlueprint("species_org_v7_3.json")
    b = make_test_buffers(blueprint)
    b["satiety_ghrelin"][0] = 1.0
    b["satiety_leptin"][0] = 0.0  # orexin_level = 1.0 -> zero background uniform noise

    p_act_thresh = b["physio_dna"][10]  # 0.40
    dg_doms = np.where(blueprint.dg_domains_mask)[0]
    core1_dom, core2_dom = int(dg_doms[0]), int(dg_doms[1])

    core1_dg = [n for n in blueprint.astrocyte_domains[core1_dom] if blueprint.node_biophysics_type[n] == 3]
    core2_dg = [n for n in blueprint.astrocyte_domains[core2_dom] if blueprint.node_biophysics_type[n] == 3]

    # Pre-load high pre-existing fatigue (0.58, near 0.60 cap) on a low-drive CORE1 cell
    # and on an unstimulated CORE2 control cell to verify shunting never corrupts fatigue
    shunted_c1 = core1_dg[-1]
    control_c2 = core2_dg[-1]
    b["neuron_fatigue"][shunted_c1] = 0.58
    b["neuron_fatigue"][control_c2] = 0.58

    # Flood all 32 CORE1 mature GCs (2.5 for first 31 cells, 1.9 for shunted_c1 so it crosses
    # threshold 0.72 + fatigue but loses local PV+ competition)
    for n in core1_dg[:-1]:
        b["inputs"][n] = 2.50
    b["inputs"][shunted_c1] = 1.90

    # Simultaneously stimulate a SINGLE resurrected novel abGC in CORE2 with a weak
    # novel cue (0.45 > 0.85 * 0.40 = 0.34, far below CORE1's 2.50 drive)
    novel_abgc_c2 = core2_dg[0]
    b["resurrected_nodes"][novel_abgc_c2] = True
    b["inputs"][novel_abgc_c2] = p_act_thresh * 1.12  # 0.448

    run_step(b, blueprint, frames_lived=350)

    active_c1 = int(np.sum(b["activations"][core1_dg] > 0.0))
    active_c2 = int(np.sum(b["activations"][core2_dg] > 0.0))

    print(f"  CORE1 Active (flooded 32 GCs) : {active_c1} / {len(core1_dg)} (<= 3 expected)")
    print(f"  CORE2 Novel abGC Activation   : {b['activations'][novel_abgc_c2]:.1f} (1.0 expected)")
    print(f"  CORE1 Post-Step Ambient GABA  : {b['ambient_gaba'][core1_dom]:.4f} (expected {active_c1 * 0.08:.4f})")
    print(f"  CORE1 Shunted Cell Fatigue    : {b['neuron_fatigue'][shunted_c1]:.4f} vs Control {b['neuron_fatigue'][control_c2]:.4f}")

    # 1. Cross-domain independence: CORE1 flood must NOT silence CORE2's novel abGC
    assert 0 < active_c1 <= int(len(core1_dg) * 0.10), f"CORE1 exceeded local 10% ceiling: {active_c1}"
    assert b["activations"][novel_abgc_c2] == 1.0 and active_c2 == 1, (
        "Cross-domain leak! CORE1 flood silenced CORE2's weak novel abGC cue!"
    )

    # 2. Zero phantom neurotransmitter leak: GABA & adenosine match strictly surviving spikes
    assert abs(b["ambient_gaba"][core1_dom] - (active_c1 * 0.08)) < 1e-9, (
        f"Phantom GABA leak detected: got {b['ambient_gaba'][core1_dom]:.4f}, expected {active_c1 * 0.08:.4f}"
    )

    # 3. Zero pre-existing fatigue corruption on shunted cells
    assert b["activations"][shunted_c1] == 0.0, "Expected weaker CORE1 cell to be shunted"
    assert abs(b["neuron_fatigue"][shunted_c1] - b["neuron_fatigue"][control_c2]) < 1e-9, (
        f"Shunted cell fatigue corrupted: {b['neuron_fatigue'][shunted_c1]} != {b['neuron_fatigue'][control_c2]}"
    )

    # 4. Intra-domain suprathreshold excess priority (signal_in - dg_threshold):
    # Inside CORE1, 10 mature GCs (thresh=0.72) get input=1.15 (excess=0.43), while 1 local
    # resurrected abGC (thresh=0.34) gets lower raw input=1.00 (higher excess=0.66).
    b2 = make_test_buffers(blueprint)
    b2["satiety_ghrelin"][0] = 1.0
    b2["satiety_leptin"][0] = 0.0
    local_abgc_c1 = core1_dg[0]
    b2["resurrected_nodes"][local_abgc_c1] = True
    b2["inputs"][local_abgc_c1] = 1.00  # raw=1.00, thresh=0.34 -> excess=0.66
    for n in core1_dg[1:11]:
        b2["inputs"][n] = 1.15          # raw=1.15, thresh=0.72 -> excess=0.43

    run_step(b2, blueprint, frames_lived=350)
    print(f"  Intra-CORE1 abGC (raw=1.00, excess=0.66 vs mature raw=1.15, excess=0.43): act={b2['activations'][local_abgc_c1]:.1f}")
    assert b2["activations"][local_abgc_c1] == 1.0, (
        "Hyper-excitable abGC with higher suprathreshold excess should win local PV+ competition!"
    )
    print("  ✅ Domain-local PV+ shunting, abGC novelty preservation, and zero phantom GABA leak verified.")

def test_adult_neurogenesis_biophysics_and_sparse_rebuild():
    print("\n" + "=" * 65)
    print("🧪 6. ADULT NEUROGENESIS: DALE'S PRINCIPLE, R_MAX & SPARSE REBUILD")
    print("=" * 65)
    from systems.simulator import WormEnvironment

    blueprint = OrganismBlueprint("species_org_v7_3.json")
    N = blueprint.num_neurons
    b = make_test_buffers(blueprint)
    # Allocate full-capacity CSR/CSC buffers to verify in-kernel sparse matrix rebuild
    b["csr_indices"] = np.zeros(N * N, dtype=np.int32)
    b["csc_indices"] = np.zeros(N * N, dtype=np.int32)

    dg_doms = np.where(blueprint.dg_domains_mask)[0]
    core1_dom = int(dg_doms[0])
    core1_nodes = blueprint.astrocyte_domains[core1_dom]

    # Pick one Grey-Matter (neuron_type == 0) and one White-Matter (neuron_type == 1) DG cell
    gm_candidates = [n for n in core1_nodes if blueprint.node_biophysics_type[n] == 3 and blueprint.neuron_type[n] == 0]
    wm_candidates = [n for n in core1_nodes if blueprint.node_biophysics_type[n] == 3 and blueprint.neuron_type[n] == 1]
    assert len(gm_candidates) > 0 and len(wm_candidates) > 0
    gm_node = gm_candidates[0]
    wm_node = wm_candidates[0]

    # Pick a valid local partner and kill it to verify newborn spines never wire to dead cells
    dist_mat = blueprint.distance_buffer.reshape(N, N)
    anat_mat = blueprint.flat_anatomy_mask.reshape(N, N)
    valid_in_partners = [j for j in range(N) if j != gm_node and anat_mat[j, gm_node] > 0 and (blueprint.neuron_type[j] == 1 or dist_mat[j, gm_node] <= blueprint.r_max)]
    dead_partner = valid_in_partners[0]
    locked_partner = valid_in_partners[1]
    b["neuron_health"][dead_partner] = 0.0
    b["allowed_node_mask"][locked_partner] = False
    b["flat_tier_mask"][locked_partner * N : (locked_partner + 1) * N] = 0.0
    b["flat_tier_mask"][locked_partner :: N] = 0.0

    # Kill gm_node with severe pre-death excitotoxic waste, calcium, fatigue, and stale tags
    b["neuron_health"][gm_node] = 0.0
    b["metabolic_waste"][gm_node] = 25.0  # > toxic_threshold (10.0)
    b["calcium"][gm_node] = 1.4
    b["neuron_fatigue"][gm_node] = 0.55
    b["synaptic_tags"][gm_node * N : (gm_node + 1) * N] = 0.9

    compile_sparse_matrices_numba(
        b["weights"], N, b["csr_indices"], b["csr_indptr"], b["csc_indices"], b["csc_indptr"]
    )
    assert b["csr_indptr"][gm_node + 1] == b["csr_indptr"][gm_node]
    assert b["csc_indptr"][gm_node + 1] == b["csc_indptr"][gm_node]

    # Trigger deterministic Adult Neurogenesis in CORE1
    b["stomach"][0] = blueprint.max_stomach * 0.95
    for n in core1_nodes:
        if n != gm_node and b["neuron_health"][n] > 0.0:
            b["node_traces"][n] = 0.60
    b["physio_dna"][14] = 1.0  # p_neuro_prob = 100%
    b["physio_dna"][15] = 0.1  # p_neuro_demand

    run_step(b, blueprint, frames_lived=350)

    assert b["resurrected_nodes"][gm_node], "Expected Grey-Matter DG node to be resurrected"
    assert b["neuron_health"][gm_node] == 1.0, (
        f"Stale metabolic_waste re-damaged newborn cell! health={b['neuron_health'][gm_node]}"
    )
    assert b["metabolic_waste"][gm_node] < 0.1, f"Stale metabolic_waste not cleared: {b['metabolic_waste'][gm_node]}"

    w_2d = b["weights"].reshape(N, N)
    out_w = w_2d[gm_node, :]
    in_w = w_2d[:, gm_node]
    nz_out = np.where(out_w != 0.0)[0]
    nz_in = np.where(in_w != 0.0)[0]

    print(f"  Resurrected GM Node {gm_node}: {len(nz_out)} nascent efferents, {len(nz_in)} nascent afferents")

    # 1. Dale's Principle & Nascent Exploratory Conductance Bounds [0.02, 0.12]
    assert len(nz_out) > 0 and len(nz_in) > 0, "Newborn GM DG cell must sprout valid local nascent spines"
    assert np.all(out_w >= 0.0) and np.all(in_w >= 0.0), "Negative weights sprouted! Violates unsigned Dale conductance!"
    assert np.all((out_w[nz_out] >= 0.02) & (out_w[nz_out] <= 0.12)), f"Out weights outside [0.02, 0.12]: {out_w[nz_out]}"
    assert np.all((in_w[nz_in] >= 0.02) & (in_w[nz_in] <= 0.12)), f"In weights outside [0.02, 0.12]: {in_w[nz_in]}"

    # 2. Strict Grey-Matter Spatial Cutoff (distance_buffer <= r_max)
    assert np.all(dist_mat[gm_node, nz_out] <= blueprint.r_max + 1e-6), (
        f"GM efferent violated r_max ({blueprint.r_max}): max dist = {np.max(dist_mat[gm_node, nz_out])}"
    )
    gm_in_sources = [j for j in nz_in if blueprint.neuron_type[j] == 0]
    if len(gm_in_sources) > 0:
        assert np.all(dist_mat[gm_in_sources, gm_node] <= blueprint.r_max + 1e-6), (
            f"GM afferent violated r_max ({blueprint.r_max}): max dist = {np.max(dist_mat[gm_in_sources, gm_node])}"
        )

    # 3. Zero Wiring to Dead or Locked Partners & Cleared Stale Tags
    assert w_2d[dead_partner, gm_node] == 0.0 and w_2d[gm_node, dead_partner] == 0.0, "Wired to dead partner!"
    assert w_2d[locked_partner, gm_node] == 0.0 and w_2d[gm_node, locked_partner] == 0.0, "Wired to locked partner!"
    assert np.all(b["synaptic_tags"][gm_node * N : (gm_node + 1) * N] == 0.0), "Stale synaptic tags not cleared!"

    # 4. In-Kernel CSR/CSC Sparse Adjacency Rebuild (Zero Ghost Synapses)
    csr_deg = int(b["csr_indptr"][gm_node + 1] - b["csr_indptr"][gm_node])
    csc_deg = int(b["csc_indptr"][gm_node + 1] - b["csc_indptr"][gm_node])
    print(f"  In-Kernel Rebuilt Sparse Adjacency: CSR out-deg={csr_deg}, CSC in-deg={csc_deg}")
    assert csr_deg == len(nz_out) and csc_deg == len(nz_in), (
        f"Ghost synapses! CSR/CSC ({csr_deg}/{csc_deg}) != weights ({len(nz_out)}/{len(nz_in)})"
    )

    # 5. White-Matter Distance-Guided Sparsity & Headed WormEnvironment Event Tuple Verification (v10)
    bp10 = OrganismBlueprint("species_org_v10.json")
    cur10 = Curriculum(blueprint=bp10)
    dna10 = np.concatenate([np.full(bp10.synapse_count, 0.05), bp10.physio_start.copy()])
    env10 = WormEnvironment(dna10, bp10, cur10, curriculum_tier=5)
    c1_v10 = int(np.where(bp10.dg_domains_mask)[0][0])
    wm_v10 = [n for n in bp10.astrocyte_domains[c1_v10] if bp10.neuron_type[n] == 1][0]

    env10.frames_lived = 1000
    env10.neuron_health[wm_v10] = 0.0
    env10.weights[wm_v10 * bp10.num_neurons : (wm_v10 + 1) * bp10.num_neurons] = 0.0
    env10.weights[wm_v10 :: bp10.num_neurons] = 0.0
    env10.compile_sparse_matrices()
    env10.stomach[0] = env10.max_stomach * 0.98
    for n in bp10.astrocyte_domains[c1_v10]:
        if n != wm_v10:
            env10.node_traces[n] = 0.80
    env10.physio_dna[14] = 1.0  # 100% neurogenesis probability
    env10.physio_dna[15] = 0.1

    env10.step(fast_mode=False)
    assert env10.resurrected_nodes[wm_v10], "Expected v10 WM DG node resurrection in WormEnvironment.step"
    assert len(env10.neurogenesis_events) == 1, f"Expected 1 neurogenesis event on birth frame, got {len(env10.neurogenesis_events)}"
    wm_out_nz = int(np.sum(env10.weights[wm_v10 * bp10.num_neurons : (wm_v10 + 1) * bp10.num_neurons] > 0.0))
    wm_permitted = int(np.sum(bp10.flat_anatomy_mask[wm_v10 * bp10.num_neurons : (wm_v10 + 1) * bp10.num_neurons] > 0.0))
    print(f"  v10 WM Node {wm_v10} Distance-Guided Sprouting: {wm_out_nz} / {wm_permitted} permitted targets, GUI event={list(env10.neurogenesis_events)}")
    assert 0 < wm_out_nz < int(wm_permitted * 0.50), f"WM sprouting should be sparse distance-guided, got {wm_out_nz}/{wm_permitted}"

    # Next frame with no new deaths must emit 0 duplicate events
    env10.physio_dna[14] = 0.0
    env10.step(fast_mode=False)
    assert len(env10.neurogenesis_events) == 0, f"Duplicate neurogenesis events emitted on subsequent frame: {len(env10.neurogenesis_events)}"
    print("  ✅ Dale's Principle, r_max cutoff, sparse nascent sprouting, and in-kernel CSR/CSC rebuild verified.")

if __name__ == "__main__":
    test_tier0_sparse_unlocked_cohort()
    test_tier_scaling_sparsity_convergence()
    test_dg_and_mc_feedback_ambient_gaba()
    test_vesicular_zinc_postsynaptic_antagonism()
    test_domain_local_pv_basket_shunting_invariants()
    test_adult_neurogenesis_biophysics_and_sparse_rebuild()
    print("\n🎉 ALL COGNITIVE SPARSITY & CURRICULUM INTEGRATION TESTS PASSED!")
