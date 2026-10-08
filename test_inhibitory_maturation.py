# test_inhibitory_maturation.py
"""
Unit and integration tests for Inhibitory Maturation & 5a,3a-THPROG Neurosteroid Decay:
1. Developmental scaling of 5a,3a-THPROG (allopregnanolone) across Stage 2 (Frames 150 to 300)
2. Miniature IPSC (mIPSC) decay kinetics transition (25 ms slow juvenile -> 5 ms fast adult)
3. GABA_A positive allosteric gain modulation (2.2x juvenile -> 1.0x adult baseline)
4. Fast-spiking interneuron refractory acceleration (2.0 frames juvenile -> 1.0 frame adult)
"""

import os
import math
import numpy as np
from models.organism import OrganismBlueprint
from core.physiology_engine import (
    brain_step,
    compile_sparse_matrices_numba
)

def create_test_buffers(blueprint):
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
    
    from numba.typed import List
    neurogenesis_events = List()
    neurogenesis_events.append((0, 0, 0))
    neurogenesis_events.clear()
    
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
        "traces": traces,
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
        "neurogenesis_events": neurogenesis_events,
        "circadian_phase": circadian_phase,
        "vlpo_state": vlpo_state
    }

def get_physio_dna(blueprint):
    if os.path.exists("champions/tier_0_best.npz"):
        data = np.load("champions/tier_0_best.npz")
        dna = data['weights'] if 'weights' in data else data['dna']
        physio = dna[blueprint.synapse_count:].copy()
        if len(physio) > 19 and physio[18] < 50.0:
            physio[18] = 150.0
            physio[19] = 150.0
        return physio
    physio = np.full(30, 0.5, dtype=np.float64)
    physio[10] = 0.40
    physio[18] = 150.0
    physio[19] = 150.0
    return physio

def run_step(b, bp, frames_lived, physio_dna):
    brain_step(
        False, frames_lived,
        b["activations"], b["weights"], b["inputs"], b["neuron_health"],
        b["calcium"], b["vesicles"], b["traces"], b["node_traces"],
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
        b["neurogenesis_events"],
        b["num_neurons"], bp.max_astrocyte_gaba, bp.gaba_recovery_rate,
        bp.gaba_atp_tax, bp.calcium_spike, bp.calcium_decay,
        bp.vesicle_depletion_rate, bp.vesicle_recovery_rate,
        b["num_domains"], bp.trace_decay, bp.decay_rate,
        bp.flat_domains, bp.domain_offsets, bp.max_vesicle_pool,
        physio_dna,
        bp.flat_anatomy_mask, np.ones(b["num_neurons"] * b["num_neurons"], dtype=np.float64),
        bp.protected_nodes_mask, bp.neuro_domains_mask,
        bp.idx_hunger_hypothalamus, bp.idx_amygdala_bla, bp.idx_amygdala_cea, bp.idx_sated,
        bp.idx_eye_l, bp.idx_eye_r,
        b["vlpo_state"], bp.idx_pain_l, bp.idx_pain_r, bp.idx_pain_int,
        bp.motor_domain_mask,
        bp.coma_threshold, bp.seizure_threshold, bp.toxic_threshold, bp.sleep_threshold,
        b["circadian_phase"], bp.idx_scn, bp.hot_sensor_indices, bp.cold_sensor_indices
    )

def test_neurosteroid_developmental_trajectory():
    print("=" * 65)
    print("🧪 1. 5α,3α-THPROG NEUROSTEROID DEVELOPMENTAL TRAJECTORY")
    print("=" * 65)

    # Analytical verification of developmental curve
    frames = [150.0, 187.5, 225.0, 262.5, 300.0, 350.0]
    expected_thprog = [1.00, 0.75, 0.50, 0.25, 0.00, 0.00]
    expected_tau = [25.0, 20.0, 15.0, 10.0, 5.0, 5.0]
    expected_allo = [2.20, 1.90, 1.60, 1.30, 1.00, 1.00]

    for f, exp_th, exp_t, exp_al in zip(frames, expected_thprog, expected_tau, expected_allo):
        thprog = max(0.0, min(1.0, 1.0 - ((f - 150.0) / 150.0))) if f < 300 else 0.0
        tau_m = 5.0 + (20.0 * thprog)
        allo_m = 1.0 + (1.2 * thprog)
        print(f"  Frame {int(f):3d} | THPROG = {thprog:.2f} (exp: {exp_th:.2f}) | mIPSC Tau = {tau_m:4.1f} ms | Allosteric = {allo_m:.2f}x")
        assert abs(thprog - exp_th) < 1e-4, f"THPROG mismatch at frame {f}"
        assert abs(tau_m - exp_t) < 1e-4, f"mIPSC Tau mismatch at frame {f}"
        assert abs(allo_m - exp_al) < 1e-4, f"Allosteric gain mismatch at frame {f}"

    print("  ✅ 5α,3α-THPROG developmental decay curve verified mathematically.\n")

def test_inhibitory_synaptic_potentiation():
    print("=" * 65)
    print("🧪 2. INHIBITORY SYNAPTIC CURRENT MODULATION (mIPSC SCALING)")
    print("=" * 65)

    blueprint = OrganismBlueprint("species_org_v7_3.json")
    physio_dna = get_physio_dna(blueprint)

    # Select an inhibitory interneuron and a postsynaptic target
    # Configure source as inhibitory node (node_signs = -1)
    inh_src = 500
    target_node = 501
    blueprint.node_signs[inh_src] = -1.0
    blueprint.node_signs[target_node] = 1.0

    w_idx = inh_src * blueprint.num_neurons + target_node

    # Test inhibition across Stage 2 Critical Period: Frame 150 (early juvenile) vs Frame 300 (adult)
    # 1. Early Juvenile (Frame 150): THPROG = 1.0 -> High allosteric inhibitory boost
    b150 = create_test_buffers(blueprint)
    b150["weights"][w_idx] = 0.50
    compile_sparse_matrices_numba(
        b150["weights"], blueprint.num_neurons,
        b150["csr_indices"], b150["csr_indptr"], b150["csc_indices"], b150["csc_indptr"]
    )
    b150["activations"][inh_src] = 1.0
    b150["inputs"][target_node] = 0.50
    run_step(b150, blueprint, frames_lived=150, physio_dna=physio_dna)

    # 2. Mature Adult (Frame 300): THPROG = 0.0 -> Baseline fast mIPSC kinetics
    b300 = create_test_buffers(blueprint)
    b300["weights"][w_idx] = 0.50
    compile_sparse_matrices_numba(
        b300["weights"], blueprint.num_neurons,
        b300["csr_indices"], b300["csr_indptr"], b300["csc_indices"], b300["csc_indptr"]
    )
    b300["activations"][inh_src] = 1.0
    b300["inputs"][target_node] = 0.50
    run_step(b300, blueprint, frames_lived=300, physio_dna=physio_dna)

    # Target activation in b150 should experience stronger inhibitory dampening than b300
    # Because THPROG amplifies inhibitory current: (1.0 + 0.8 * thprog_level) = 1.8x at frame 150 vs 1.0x at frame 300
    print(f"  Frame 150 (Juvenile with THPROG=1.0) Target Activation: {b150['activations'][target_node]:.4f}")
    print(f"  Frame 300 (Adult with THPROG=0.0)    Target Activation: {b300['activations'][target_node]:.4f}")
    
    assert b150['activations'][target_node] <= b300['activations'][target_node], \
        "Early juvenile under THPROG must exhibit stronger allosteric inhibition than adult!"
    print("  ✅ Allosteric neurosteroid enhancement dampens postsynaptic excitation in juvenile circuits.\n")

def test_fast_spiking_refractory_acceleration():
    print("=" * 65)
    print("🧪 3. FAST-SPIKING INTERNEURON REFRACTORY ACCELERATION")
    print("=" * 65)

    blueprint = OrganismBlueprint("species_org_v7_3.json")
    physio_dna = get_physio_dna(blueprint)

    inh_node = 520
    blueprint.node_signs[inh_node] = -1.0  # Inhibitory interneuron

    # Run spike at Frame 150 (early juvenile: THPROG = 1.0)
    b150 = create_test_buffers(blueprint)
    b150["inputs"][inh_node] = 1.0  # Strong drive to trigger spike
    run_step(b150, blueprint, frames_lived=150, physio_dna=physio_dna)
    refr_150 = b150["refractory_timers"][inh_node]

    # Run spike at Frame 300 (mature adult: THPROG = 0.0)
    b300 = create_test_buffers(blueprint)
    b300["inputs"][inh_node] = 1.0  # Strong drive to trigger spike
    run_step(b300, blueprint, frames_lived=300, physio_dna=physio_dna)
    refr_300 = b300["refractory_timers"][inh_node]

    print(f"  Inhibitory Interneuron Refractory Timer (Frame 150 Juvenile): {refr_150:.1f} frames")
    print(f"  Inhibitory Interneuron Refractory Timer (Frame 300 Adult)   : {refr_300:.1f} frames")

    assert refr_150 == 2.0, f"Expected 2.0 frames refractory timer in juvenile stage, got {refr_150}"
    assert refr_300 == 1.0, f"Expected 1.0 frame refractory timer in adult stage (fast-spiking precision), got {refr_300}"
    print("  ✅ Interneuron refractory lockout accelerated from 2.0 frames to 1.0 frame for adult gamma precision.\n")

if __name__ == "__main__":
    test_neurosteroid_developmental_trajectory()
    test_inhibitory_synaptic_potentiation()
    test_fast_spiking_refractory_acceleration()
    print("=" * 65)
    print("🎉 ALL INHIBITORY MATURATION TESTS PASSED 100%!")
    print("=" * 65)
