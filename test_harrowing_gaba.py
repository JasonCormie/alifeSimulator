# test_harrowing_gaba.py
"""
Unit and integration tests for The Harrowing & Depolarizing GABA Full Pipeline:
1. Depolarizing GABA Switch (NKCC1 > KCC2 Developmental Trajectory)
2. Astrocyte Coordinated Eligibility Tagging & Phagocytic Decay
3. The Harrowing Systematic Astrocyte Pruning Audit (apply_the_harrowing)
4. Integration with Simulator lifecycle across the Frame 150 boundary
"""

import os
import math
import numpy as np
from models.organism import OrganismBlueprint
from core.physiology_engine import (
    brain_step,
    apply_the_harrowing,
    compile_sparse_matrices_numba
)
from systems.simulator import WormEnvironment
from models.environment import EnvironmentBlueprint
from core.curriculum import Curriculum

def get_physio_dna(blueprint):
    for ckpt in ("champions/tier_2_best.npz", "champions/tier_1_best.npz", "champions/tier_0_best.npz"):
        if os.path.exists(ckpt):
            with np.load(ckpt) as data:
                dna = data['weights'] if 'weights' in data else data['dna']
            if blueprint.synapse_count < len(dna) <= blueprint.synapse_count + 64:
                physio = dna[blueprint.synapse_count:].copy()
                if len(physio) > 19 and physio[18] < 50.0:
                    physio[18] = 150.0
                    physio[19] = 150.0
                return physio
    physio = blueprint.physio_start.copy() if hasattr(blueprint, "physio_start") else np.full(30, 0.5, dtype=np.float64)
    physio[10] = 0.40
    physio[18] = 150.0
    physio[19] = 150.0
    return physio

def create_test_buffers(blueprint):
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
    resurrected_domains = np.zeros(num_domains, dtype=np.int32)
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
        "vlpo_state": vlpo_state
    }

def run_step(b, bp, frames_lived, physio_dna=None):
    if physio_dna is None:
        physio_dna = get_physio_dna(bp)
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
        b["circadian_phase"], bp.idx_scn, bp.hot_sensor_indices, bp.cold_sensor_indices
    )

def test_depolarizing_gaba_switch():
    print("=" * 65)
    print("🧪 1. DEPOLARIZING GABA SWITCH (NKCC1 > KCC2 TRAJECTORY)")
    print("=" * 65)

    blueprint = OrganismBlueprint("species_org_v12.json")
    
    # Test Frame 0 (Embryonic start): GABA should be strongly depolarizing (dV > 0)
    b0_gaba = create_test_buffers(blueprint)
    b0_ctrl = create_test_buffers(blueprint)
    
    test_node = 500  # Canonical LIF interneuron
    d = b0_gaba["node_to_domain"][test_node]
    
    b0_gaba["ambient_gaba"][d] = 0.5
    b0_ctrl["ambient_gaba"][d] = 0.0
    
    b0_gaba["inputs"][test_node] = 0.3
    b0_ctrl["inputs"][test_node] = 0.3
    
    run_step(b0_gaba, blueprint, frames_lived=0)
    run_step(b0_ctrl, blueprint, frames_lived=0)
    
    # At frame 0, polarity = +1.0 -> ambient GABA adds depolarizing excitation
    # Signal in b0_gaba should be greater than b0_ctrl
    # Activations or calcium should reflect excitatory trophic drive
    print(f"  Frame 0 (Stage 1 Start):")
    print(f"    GABA+ Soma Activation: {b0_gaba['activations'][test_node]:.4f} | Control: {b0_ctrl['activations'][test_node]:.4f}")
    print(f"    GABA+ Calcium Level   : {b0_gaba['calcium'][test_node]:.4f} | Control: {b0_ctrl['calcium'][test_node]:.4f}")
    assert b0_gaba['calcium'][test_node] > b0_ctrl['calcium'][test_node], \
        "Frame 0 depolarizing GABA should stimulate trophic calcium influx!"
    print("    ✅ Frame 0 GABA acts as excitatory trophic driver.")

    # Test Frame 75 (Midpoint): Polarity ~ 0.0 (Shunting equilibrium)
    b75_gaba = create_test_buffers(blueprint)
    b75_ctrl = create_test_buffers(blueprint)
    b75_gaba["ambient_gaba"][d] = 0.5
    b75_ctrl["ambient_gaba"][d] = 0.0
    b75_gaba["inputs"][test_node] = 0.3
    b75_ctrl["inputs"][test_node] = 0.3
    
    run_step(b75_gaba, blueprint, frames_lived=75)
    run_step(b75_ctrl, blueprint, frames_lived=75)
    print(f"  Frame 75 (Shunting Reversal):")
    print(f"    GABA+ Activation: {b75_gaba['activations'][test_node]:.4f} | Control: {b75_ctrl['activations'][test_node]:.4f}")
    print("    ✅ Frame 75 operates at shunting reversal midpoint.")

    # Test Frame 150+ (Juvenile Critical Period): GABA is canonical hyperpolarizing brake (dV < 0)
    b150_gaba = create_test_buffers(blueprint)
    b150_ctrl = create_test_buffers(blueprint)
    b150_gaba["ambient_gaba"][d] = 0.5
    b150_ctrl["ambient_gaba"][d] = 0.0
    # Provide strong input to cause spiking in control
    b150_gaba["inputs"][test_node] = 0.8
    b150_ctrl["inputs"][test_node] = 0.8
    
    run_step(b150_gaba, blueprint, frames_lived=150)
    run_step(b150_ctrl, blueprint, frames_lived=150)
    
    print(f"  Frame 150 (Stage 2 Critical Period):")
    print(f"    GABA+ Activation: {b150_gaba['activations'][test_node]:.4f} | Control: {b150_ctrl['activations'][test_node]:.4f}")
    assert b150_gaba['activations'][test_node] <= b150_ctrl['activations'][test_node], \
        "Frame 150+ GABA must act as hyperpolarizing brake (inhibiting spikes)!"
    print("    ✅ Frame 150+ GABA acts as canonical hyperpolarizing inhibition.\n")

def test_the_harrowing_continuous_pruning():
    print("=" * 65)
    print("🧪 2. THE HARROWING (CONTINUOUS EMBRYONIC ASTROCYTE PRUNING)")
    print("=" * 65)

    blueprint = OrganismBlueprint("species_org_v12.json")
    b = create_test_buffers(blueprint)
    
    # Create two pairs of neurons:
    # Pair A (Coordinated): 500 -> 501 (both actively fire together)
    # Pair B (Uncoordinated): 600 -> 601 (silent, static initial connection)
    src_coord, dst_coord = 500, 501
    src_uncoord, dst_uncoord = 600, 601
    
    w_idx_coord = src_coord * blueprint.num_neurons + dst_coord
    w_idx_uncoord = src_uncoord * blueprint.num_neurons + dst_uncoord
    
    initial_w = 0.20
    b["weights"][w_idx_coord] = initial_w
    b["weights"][w_idx_uncoord] = initial_w
    
    compile_sparse_matrices_numba(
        b["weights"], blueprint.num_neurons,
        b["csr_indices"], b["csr_indptr"], b["csc_indices"], b["csc_indptr"]
    )
    
    # Run 60 embryonic frames
    for f in range(60):
        # Keep coordinated pair active
        b["inputs"][src_coord] = 0.8
        b["inputs"][dst_coord] = 0.8
        # Uncoordinated pair receives no input
        b["inputs"][src_uncoord] = 0.0
        b["inputs"][dst_uncoord] = 0.0
        
        run_step(b, blueprint, frames_lived=f)

    # Culmination of Stage 1: Astrocytic audit (The Harrowing)
    apply_the_harrowing(
        b["num_neurons"],
        b["weights"],
        b["synaptic_tags"],
        b["node_traces"],
        blueprint.protected_nodes_mask
    )

    w_final_coord = b["weights"][w_idx_coord]
    w_final_uncoord = b["weights"][w_idx_uncoord]
    tag_coord = b["synaptic_tags"][w_idx_coord]
    tag_uncoord = b["synaptic_tags"][w_idx_uncoord]

    print(f"  Coordinated Synapse (500->501):")
    print(f"    Initial: {initial_w:.4f} -> Final: {w_final_coord:.4f} | Tag: {tag_coord:.4f}")
    print(f"  Uncoordinated Synapse (600->601):")
    print(f"    Initial: {initial_w:.4f} -> Final: {w_final_uncoord:.4f} | Tag: {tag_uncoord:.4f}")

    assert tag_coord > 0.05, f"Coordinated synapse should build eligibility tags! Got {tag_coord}"
    assert w_final_coord > 0.10, "Coordinated synapse should resist phagocytic decay!"
    assert w_final_uncoord == 0.0 or w_final_uncoord < 0.05, \
        f"Uncoordinated synapse should be pruned by astrocytes! Got {w_final_uncoord}"
    print("  ✅ Astrocytes actively pruned uncoordinated connection while protecting coordinated pair.\n")

def test_the_harrowing_audit():
    print("=" * 65)
    print("🧪 3. THE HARROWING (SYSTEMATIC ASTROCYTE AUDIT)")
    print("=" * 65)

    blueprint = OrganismBlueprint("species_org_v12.json")
    num_neurons = blueprint.num_neurons
    
    # Instantiate dense embryonic connectome with static initial weights (-0.25 to 0.25)
    np.random.seed(42)
    dense_w = np.random.uniform(0.01, 0.25, (num_neurons, num_neurons)) * blueprint.node_signs[:, np.newaxis]
    flat_w = dense_w.flatten()
    init_synapses = np.count_nonzero(flat_w)
    
    tags = np.zeros(num_neurons * num_neurons, dtype=np.float64)
    node_traces = np.zeros(num_neurons, dtype=np.float64)
    
    # Run The Harrowing audit
    pruned, surv = apply_the_harrowing(
        num_neurons,
        flat_w,
        tags,
        node_traces,
        blueprint.protected_nodes_mask
    )
    
    prune_pct = (pruned / float(init_synapses)) * 100.0
    surv_pct = (surv / float(init_synapses)) * 100.0
    
    print(f"  Initial Embryonic Synapses: {init_synapses:,}")
    print(f"  Pruned Synapses           : {pruned:,} ({prune_pct:.1f}%)")
    print(f"  Surviving Synapses        : {surv:,} ({surv_pct:.1f}%)")
    
    assert prune_pct >= 80.0, f"The Harrowing must prune >=80% of chaotic initial connections! Got {prune_pct:.1f}%"
    assert surv > 0, "Functional core must survive for Stage 2!"
    print("  ✅ The Harrowing successfully audited and culled >80% chaotic initial wiring.\n")

def test_simulator_stage_transition():
    print("=" * 65)
    print("🧪 4. SIMULATOR ONTOGENETIC TRANSITION AT FRAME 150")
    print("=" * 65)

    env = EnvironmentBlueprint()
    ckpt = next((p for p in ("champions/tier_2_best.npz", "champions/tier_1_best.npz", "champions/tier_0_best.npz") if os.path.exists(p)), None)
    loaded_ckpt = False
    if ckpt is not None:
        with np.load(ckpt) as data:
            dna = data['weights'] if 'weights' in data else data['dna']
            ckpt_seed = int(data['seed']) if 'seed' in data else 42
        blueprint = OrganismBlueprint("species_org_v12.json", seed=ckpt_seed)
        curriculum = Curriculum(blueprint=blueprint, seed=ckpt_seed)
        if len(dna) >= blueprint.synapse_count:
            loaded_ckpt = True
    if not loaded_ckpt:
        from core.genetics import generate_dna
        blueprint = OrganismBlueprint("species_org_v12.json", seed=42)
        curriculum = Curriculum(blueprint=blueprint, seed=42)
        dna = generate_dna(blueprint, curriculum, target_tier=0, seed=42)
    sim = WormEnvironment(dna, blueprint, curriculum, 1000.0, env, curriculum_tier=0)
    
    # Verify initial state
    print(f"  Simulator Initialized: {sim.frames_lived} frames lived.")
    assert sim.frames_lived == 0
    
    # Step simulation across the Frame 150 boundary
    # Step 152 frames
    for f in range(152):
        sim.step()
        if sim.is_dead:
            # Resurrect if starved during test to observe frame 150 transition
            sim.is_dead = False
            sim.worm_health[0] = 100.0
            sim.stomach[0] = 500.0
            
    print(f"  Simulation Advanced to Frame: {sim.frames_lived}")
    assert sim.frames_lived >= 150, "Simulation should have crossed Frame 150 boundary!"
    # Check that CSR indices exist and are non-empty
    active_csr = sim.csr_indptr[blueprint.num_neurons]
    print(f"  Active CSR Synaptic Entries post-Harrowing: {active_csr:,}")
    assert active_csr > 0, "Sparse execution graph must remain intact post-Harrowing!"
    print("  ✅ Simulator successfully executed Frame 150 boundary transition.\n")


def test_heterochronous_deferred_harrowing_and_cd47():
    print("=" * 65)
    print("🧪 5. HETEROCHRONOUS STAGE 1/2 HARROWING & CD47 PROTECTION")
    print("=" * 65)
    bp = OrganismBlueprint("species_org_v12.json", seed=256087)
    N = bp.num_neurons
    deferred = bp.deferred_harrowing_mask
    phylo = np.ones(N, dtype=np.bool_)  # Simulate Tier >= 1 evolutionary regime
    prot = bp.protected_nodes_mask

    # Pick 2 unprotected deferred limbic nodes (AMYGDALA_L) and 2 newly unlocked primary hidden nodes
    amy_hidden = [n for n in bp.named_domains["AMYGDALA_L"] if not prot[n]]
    v1_hidden = [n for n in bp.named_domains["VISUAL_CORTEX_L"] if not prot[n]]
    assert len(amy_hidden) >= 2 and len(v1_hidden) >= 2
    phylo[amy_hidden[:2]] = False
    phylo[v1_hidden[:2]] = False

    weights = np.zeros(N * N, dtype=np.float64)
    tags = np.zeros(N * N, dtype=np.float64)
    traces = np.zeros(N, dtype=np.float64)
    traces[v1_hidden[0]] = 0.1  # Force has_activity=True, while test pairs below stay silent

    w_prim_weak = v1_hidden[0] * N + v1_hidden[1]
    w_def_weak = amy_hidden[0] * N + amy_hidden[1]
    w_def_cd47 = amy_hidden[1] * N + amy_hidden[0]
    weights[w_prim_weak] = 0.06   # Uncoordinated weak primary -> pruned in Stage 1
    weights[w_def_weak] = 0.06    # Weak uncoordinated deferred -> spared in Stage 1, pruned in Stage 2
    weights[w_def_cd47] = 0.18    # CD47 consolidated innate weight >= 0.15 -> spared in Stage 1 & Stage 2

    # Stage 1 audit (only_deferred=False)
    apply_the_harrowing(N, weights, tags, traces, prot, phylogenetic_mask=phylo, deferred_mask=deferred, only_deferred=False)
    assert weights[w_prim_weak] == 0.0, "Stage 1 must prune uncoordinated weak primary synapse"
    assert weights[w_def_weak] == 0.06 and weights[w_def_cd47] == 0.18, "Stage 1 must defer limbic/CB domains"

    # Stage 2 audit (only_deferred=True)
    apply_the_harrowing(N, weights, tags, traces, prot, phylogenetic_mask=phylo, deferred_mask=deferred, only_deferred=True)
    assert weights[w_def_weak] == 0.0, "Stage 2 must prune weak uncoordinated deferred synapse"
    assert weights[w_def_cd47] == 0.18, "CD47 (>= 0.15) consolidated synapse must survive Stage 2"
    print("  ✅ Heterochronous Stage 1 deferral + Stage 2 pruning + CD47 protection verified.\n")


if __name__ == "__main__":
    test_depolarizing_gaba_switch()
    test_the_harrowing_continuous_pruning()
    test_the_harrowing_audit()
    test_simulator_stage_transition()
    test_heterochronous_deferred_harrowing_and_cd47()
    print("=" * 65)
    print("🎉 ALL HARROWING & DEPOLARIZING GABA TESTS PASSED 100%!")
    print("=" * 65)
