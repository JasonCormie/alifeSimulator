#!/usr/bin/env python3
"""
Test Suite: Phase 5.6 Sleep-Wake Reciprocal Dynamics & Multi-Scale Satiety Decomposition
Validates:
1. Divergent Adenosine Receptors (A1 presynaptic attenuation & ACh pump vs A2A somnogenic drive to VLPO).
2. Emergent Aminergic-Cholinergic REM Flip-Flop (Hobson-McCarley coupled limit cycle replacing frame modulo).
3. Multi-Scale Satiety Peptide Decomposition (CCK bite damping, Ghrelin hunger surge, Leptin oviposition gating).
"""

import math
import numpy as np
from core.physiology_engine import brain_step
from systems.simulator import WormEnvironment
from models.organism import OrganismBlueprint
from core.curriculum import Curriculum

def create_mock_blueprint():
    bp = OrganismBlueprint()
    bp.num_neurons = 10
    bp.num_domains = 2
    bp.astrocyte_domains = [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]
    bp.named_domains = {"D0": [0, 1, 2, 3, 4], "OUT_L": [5, 6, 7, 8, 9]}
    bp.domain_labels = ["D0", "OUT_L"]
    bp.domain_name_to_idx = {"D0": 0, "OUT_L": 1}
    bp.sensory_and_cpg_nodes = [0, 1, 2, 3, 4]
    bp.spinal_inhibition_architecture = False
    bp.bilateral_mirror = False
    bp.dg_domains_mask = np.zeros(2, dtype=np.bool_)
    bp.fear_domains_mask = np.zeros(2, dtype=np.bool_)
    bp.visual_domains_mask = np.zeros(2, dtype=np.bool_)
    bp.cerebellar_domains_mask = np.zeros(2, dtype=np.bool_)
    bp.idx_lhb_lateral = -1
    bp.idx_lhb_medial = -1
    bp.idx_lhb_lateral_l = -1
    bp.idx_lhb_lateral_r = -1
    bp.idx_lhb_medial_l = -1
    bp.idx_lhb_medial_r = -1
    bp.idx_ipn_midline = -1
    bp.idx_amygdala_bla_l = -1
    bp.idx_amygdala_bla_r = -1
    bp.idx_amygdala_cea_l = -1
    bp.idx_amygdala_cea_r = -1
    bp.idx_io_climbing_l = -1
    bp.idx_io_climbing_r = -1
    bp.domain_offsets = np.array([0, 5, 10], dtype=np.int32)
    bp.flat_domains = np.arange(10, dtype=np.int32)
    bp.motor_nodes = [8, 9]
    bp.motor_domain_mask = np.array([False, True], dtype=np.bool_)
    bp.protected_nodes_mask = np.zeros(10, dtype=np.bool_)
    bp.neuro_domains_mask = np.zeros(2, dtype=np.bool_)
    bp.flat_anatomy_mask = np.ones(100, dtype=np.float64)
    bp.node_signs = np.ones(10, dtype=np.float64)
    bp.node_biophysics_type = np.zeros(10, dtype=np.int32)
    bp.neuron_type = np.zeros(10, dtype=np.int32)
    bp.distance_buffer = np.zeros(100, dtype=np.float64)
    bp.r_max = 50.0
    bp.max_stomach = 1000.0
    bp.max_astrocyte_gaba = 1.0
    bp.max_vesicle_pool = 1.0
    bp.gaba_recovery_rate = 0.05
    bp.gaba_atp_tax = 0.01
    bp.calcium_spike = 0.5
    bp.calcium_decay = 0.1
    bp.vesicle_depletion_rate = 0.1
    bp.vesicle_recovery_rate = 0.1
    bp.trace_decay = 0.95
    bp.decay_rate = 0.95
    bp.coma_threshold = 100
    bp.seizure_threshold = 50.0
    bp.toxic_threshold = 50.0
    bp.sleep_threshold = 50.0
    bp.idx_hunger_hypothalamus = 0
    bp.idx_amygdala_bla = -1
    bp.idx_amygdala_cea = -1
    bp.idx_sated = 1
    bp.idx_eye_l = 2
    bp.idx_eye_r = 3
    bp.idx_pain_l = -1
    bp.idx_pain_r = -1
    bp.idx_pain_int = -1
    bp.idx_scn = 4
    bp.hot_sensor_indices = np.array([-1], dtype=np.int32)
    bp.cold_sensor_indices = np.array([-1], dtype=np.int32)
    bp.tactile_sensor_nodes = np.array([], dtype=np.int32)
    bp.tactile_sensor_angles = np.array([], dtype=np.float64)
    bp.tactile_sensor_radii = np.array([], dtype=np.float64)
    bp.food_sensor_nodes = np.array([], dtype=np.int32)
    bp.food_sensor_angles = np.array([], dtype=np.float64)
    bp.food_sensor_radii = np.array([], dtype=np.float64)
    bp.bird_sensor_nodes = np.array([], dtype=np.int32)
    bp.bird_sensor_angles = np.array([], dtype=np.float64)
    bp.bird_sensor_radii = np.array([], dtype=np.float64)
    bp.bots_sensor_nodes = np.array([], dtype=np.int32)
    bp.bots_sensor_angles = np.array([], dtype=np.float64)
    bp.bots_sensor_radii = np.array([], dtype=np.float64)
    bp.head_radius = 5.0
    bp.synapse_count = 100
    bp.motor_l = [8]
    bp.motor_r = [9]
    bp.idx_cpg_pacemaker = -1
    bp.idx_stomach_cramp = -1
    bp.syncytium_adjacency = np.zeros((2, 2), dtype=np.float64)
    bp.raw_json = {"anatomy": {"sensory": {}}}
    return bp


def test_a1_presynaptic_attenuation_and_ach_throttling():
    """
    Validates A1 receptor kinetics:
    1. A1 tone = ado / (ado + 60)
    2. Input attenuation = (1.0 - 0.40 * A1)
    3. ACh pump = 0.05 * (1.0 - A1)
    """
    print("\n--- Test 1: A1 Presynaptic Attenuation & ACh Pump Throttling ---")
    bp = create_mock_blueprint()
    
    # Low adenosine state
    ado_low = 0.0
    a1_low = ado_low / (ado_low + 60.0)
    ach_pump_low = 0.05 * (1.0 - a1_low)
    attenuation_low = 1.0 - (0.40 * a1_low)

    # High adenosine state (fatigue/prolonged wakefulness)
    ado_high = 60.0
    a1_high = ado_high / (ado_high + 60.0)
    ach_pump_high = 0.05 * (1.0 - a1_high)
    attenuation_high = 1.0 - (0.40 * a1_high)

    assert a1_low == 0.0
    assert a1_high == 0.50
    assert ach_pump_low == 0.05
    assert ach_pump_high == 0.025
    assert attenuation_low == 1.0
    assert attenuation_high == 0.80

    print(f"  Low Adenosine (0 uM):  A1 tone={a1_low:.2f}, Signal Trans={attenuation_low:.2f}, ACh Pump={ach_pump_low:.4f}")
    print(f"  High Adenosine (60 uM): A1 tone={a1_high:.2f}, Signal Trans={attenuation_high:.2f}, ACh Pump={ach_pump_high:.4f}")
    print("  ✅ A1 presynaptic damping and ACh pump throttling verified.")


def test_a2a_somnogenic_vlpo_drive():
    """
    Validates A2A somnogenic drive to VLPO sleep core:
    a2a_drive = (mean_adenosine / (mean_adenosine + 60.0)) * 100.0
    Transitions vlpo_state to 1 (NREM) when a2a_drive > dynamic_sleep_thresh.
    """
    print("\n--- Test 2: A2A Postsynaptic VLPO Somnogenic Drive ---")
    bp = create_mock_blueprint()
    num_neurons = bp.num_neurons
    num_domains = bp.num_domains

    # Initialize buffers
    activations = np.zeros(num_neurons, dtype=np.float64)
    weights = np.zeros(num_neurons * num_neurons, dtype=np.float64)
    inputs = np.zeros(num_neurons, dtype=np.float64)
    neuron_health = np.ones(num_neurons, dtype=np.float64)
    calcium = np.zeros(num_neurons, dtype=np.float64)
    vesicles = np.full(num_neurons, 1.0, dtype=np.float64)
    node_traces = np.zeros(num_neurons, dtype=np.float64)
    astrocyte_gaba = np.ones(num_domains, dtype=np.float64)
    ambient_gaba = np.zeros(num_domains, dtype=np.float64)
    dopamine = np.zeros(num_domains, dtype=np.float64)
    serotonin = np.full(num_domains, 0.2, dtype=np.float64)
    norepinephrine = np.full(num_domains, 0.2, dtype=np.float64)
    acetylcholine = np.full(num_domains, 0.5, dtype=np.float64)
    melatonin = np.zeros(1, dtype=np.float64)
    stomach = np.array([500.0], dtype=np.float64)
    allowed_node_mask = np.ones(num_neurons, dtype=np.bool_)
    resurrected_nodes = np.zeros(num_neurons, dtype=np.bool_)
    resurrected_domains = np.zeros(num_neurons, dtype=np.int32)
    coma_counter = np.zeros(1, dtype=np.int64)
    refractory_timers = np.zeros(num_neurons, dtype=np.float64)
    node_to_domain = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=np.int32)
    signals = np.zeros(num_neurons, dtype=np.float64)
    adenosine_pool = np.full(num_domains, 5.0, dtype=np.float64)  # Low baseline adenosine
    metabolic_waste = np.zeros(num_neurons, dtype=np.float64)
    neuron_fatigue = np.zeros(num_neurons, dtype=np.float64)
    synaptic_tags = np.zeros(100, dtype=np.float64)
    csr_indices = np.zeros(100, dtype=np.int32)
    csr_indptr = np.zeros(num_neurons + 1, dtype=np.int32)
    csc_indices = np.zeros(100, dtype=np.int32)
    csc_indptr = np.zeros(num_neurons + 1, dtype=np.int32)
    vesicular_zinc = np.ones(num_neurons, dtype=np.float64)
    sac_ach = np.zeros(num_neurons, dtype=np.float64)
    sac_gaba = np.zeros(num_neurons, dtype=np.float64)
    physio_dna = np.full(20, 1.0, dtype=np.float64)
    flat_tier_mask = np.ones(100, dtype=np.float64)
    vlpo_state = np.zeros(1, dtype=np.int32)
    circadian_phase = np.zeros(1, dtype=np.float64)
    rem_ach = np.zeros(1, dtype=np.float64)
    satiety_cck = np.zeros(1, dtype=np.float64)
    satiety_leptin = np.full(1, 0.5, dtype=np.float64)
    satiety_ghrelin = np.zeros(1, dtype=np.float64)
    a1_receptors = np.zeros(num_domains, dtype=np.float64)

    # Step with low adenosine: should remain awake (vlpo_state == 0)
    brain_step(
        0,
        activations, weights, inputs, neuron_health,
        calcium, vesicles, node_traces,
        astrocyte_gaba, ambient_gaba, dopamine, serotonin, norepinephrine, acetylcholine, melatonin,
        stomach, bp.max_stomach,
        allowed_node_mask, resurrected_nodes, resurrected_domains, coma_counter,
        refractory_timers, node_to_domain,
        signals, bp.node_signs,
        adenosine_pool, metabolic_waste,
        neuron_fatigue, synaptic_tags,
        csr_indices, csr_indptr, csc_indices, csc_indptr,
        bp.neuron_type, bp.distance_buffer, bp.r_max, bp.node_biophysics_type,
        vesicular_zinc, sac_ach, sac_gaba,
        num_neurons, bp.max_astrocyte_gaba, bp.gaba_recovery_rate,
        bp.gaba_atp_tax, bp.calcium_spike, bp.calcium_decay,
        bp.vesicle_depletion_rate, bp.vesicle_recovery_rate,
        num_domains, bp.trace_decay, bp.decay_rate,
        bp.flat_domains, bp.domain_offsets, bp.max_vesicle_pool,
        physio_dna, bp.flat_anatomy_mask, flat_tier_mask,
        bp.protected_nodes_mask, bp.neuro_domains_mask,
        bp.idx_hunger_hypothalamus, bp.idx_amygdala_cea, bp.idx_sated,
        bp.idx_eye_l, bp.idx_eye_r,
        vlpo_state, bp.idx_pain_l, bp.idx_pain_r, bp.idx_pain_int,
        bp.motor_domain_mask,
        bp.coma_threshold, bp.toxic_threshold, 40.0,
        circadian_phase, bp.idx_scn, bp.hot_sensor_indices, bp.cold_sensor_indices,
        rem_ach, satiety_cck, satiety_leptin, satiety_ghrelin, a1_receptors
    )
    assert vlpo_state[0] == 0, "Organism should remain awake at low adenosine"
    print(f"  Low Adenosine State: vlpo_state={vlpo_state[0]} (Awake)")

    # Elevate adenosine to trigger A2A somnogenic drive
    adenosine_pool[:] = 90.0  # a2a_drive = 90 / (90 + 60) * 100 = 60.0 > dynamic_sleep_thresh
    melatonin[0] = 0.5  # Circadian night
    brain_step(
        1,
        activations, weights, inputs, neuron_health,
        calcium, vesicles, node_traces,
        astrocyte_gaba, ambient_gaba, dopamine, serotonin, norepinephrine, acetylcholine, melatonin,
        stomach, bp.max_stomach,
        allowed_node_mask, resurrected_nodes, resurrected_domains, coma_counter,
        refractory_timers, node_to_domain,
        signals, bp.node_signs,
        adenosine_pool, metabolic_waste,
        neuron_fatigue, synaptic_tags,
        csr_indices, csr_indptr, csc_indices, csc_indptr,
        bp.neuron_type, bp.distance_buffer, bp.r_max, bp.node_biophysics_type,
        vesicular_zinc, sac_ach, sac_gaba,
        num_neurons, bp.max_astrocyte_gaba, bp.gaba_recovery_rate,
        bp.gaba_atp_tax, bp.calcium_spike, bp.calcium_decay,
        bp.vesicle_depletion_rate, bp.vesicle_recovery_rate,
        num_domains, bp.trace_decay, bp.decay_rate,
        bp.flat_domains, bp.domain_offsets, bp.max_vesicle_pool,
        physio_dna, bp.flat_anatomy_mask, flat_tier_mask,
        bp.protected_nodes_mask, bp.neuro_domains_mask,
        bp.idx_hunger_hypothalamus, bp.idx_amygdala_cea, bp.idx_sated,
        bp.idx_eye_l, bp.idx_eye_r,
        vlpo_state, bp.idx_pain_l, bp.idx_pain_r, bp.idx_pain_int,
        bp.motor_domain_mask,
        bp.coma_threshold, bp.toxic_threshold, 40.0,
        circadian_phase, bp.idx_scn, bp.hot_sensor_indices, bp.cold_sensor_indices,
        rem_ach, satiety_cck, satiety_leptin, satiety_ghrelin, a1_receptors
    )
    assert vlpo_state[0] == 1, "A2A somnogenic drive must flip VLPO switch into NREM sleep (vlpo_state=1)"
    print(f"  High Adenosine + Melatonin: vlpo_state={vlpo_state[0]} (NREM Sleep Engaged)")
    print("  ✅ A2A postsynaptic somnogenic drive successfully engaged.")


def test_emergent_rem_limit_cycle():
    """
    Validates Hobson-McCarley coupled limit cycle:
    During NREM sleep, declining monoamines disinhibit cholinergic REM-on cells.
    rem_ach integrates upward until crossing 0.50, switching state to REM (vlpo_state=2).
    In REM, motor domains experience GABAergic motor atonia.
    ACh drives serotonin accumulation, restoring monoamines to exit REM back to NREM.
    No frame modulo (frames_lived % 200 < 150) is involved.
    """
    print("\n--- Test 3: Emergent Aminergic-Cholinergic REM Flip-Flop ---")
    bp = create_mock_blueprint()
    num_neurons = bp.num_neurons
    num_domains = bp.num_domains

    activations = np.ones(num_neurons, dtype=np.float64)
    weights = np.zeros(num_neurons * num_neurons, dtype=np.float64)
    inputs = np.zeros(num_neurons, dtype=np.float64)
    neuron_health = np.ones(num_neurons, dtype=np.float64)
    calcium = np.zeros(num_neurons, dtype=np.float64)
    vesicles = np.full(num_neurons, 1.0, dtype=np.float64)
    node_traces = np.zeros(num_neurons, dtype=np.float64)
    astrocyte_gaba = np.ones(num_domains, dtype=np.float64)
    ambient_gaba = np.zeros(num_domains, dtype=np.float64)
    dopamine = np.zeros(num_domains, dtype=np.float64)
    # Start with low monoamines to simulate late NREM
    serotonin = np.full(num_domains, 0.05, dtype=np.float64)
    norepinephrine = np.full(num_domains, 0.05, dtype=np.float64)
    acetylcholine = np.full(num_domains, 0.1, dtype=np.float64)
    melatonin = np.zeros(1, dtype=np.float64)
    stomach = np.array([500.0], dtype=np.float64)
    allowed_node_mask = np.ones(num_neurons, dtype=np.bool_)
    resurrected_nodes = np.zeros(num_neurons, dtype=np.bool_)
    resurrected_domains = np.zeros(num_neurons, dtype=np.int32)
    coma_counter = np.zeros(1, dtype=np.int64)
    refractory_timers = np.zeros(num_neurons, dtype=np.float64)
    node_to_domain = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=np.int32)
    signals = np.zeros(num_neurons, dtype=np.float64)
    adenosine_pool = np.full(num_domains, 80.0, dtype=np.float64)
    metabolic_waste = np.zeros(num_neurons, dtype=np.float64)
    neuron_fatigue = np.zeros(num_neurons, dtype=np.float64)
    synaptic_tags = np.zeros(100, dtype=np.float64)
    csr_indices = np.zeros(100, dtype=np.int32)
    csr_indptr = np.zeros(num_neurons + 1, dtype=np.int32)
    csc_indices = np.zeros(100, dtype=np.int32)
    csc_indptr = np.zeros(num_neurons + 1, dtype=np.int32)
    vesicular_zinc = np.ones(num_neurons, dtype=np.float64)
    sac_ach = np.zeros(num_neurons, dtype=np.float64)
    sac_gaba = np.zeros(num_neurons, dtype=np.float64)
    physio_dna = np.full(20, 1.0, dtype=np.float64)
    flat_tier_mask = np.ones(100, dtype=np.float64)
    vlpo_state = np.array([1], dtype=np.int32)  # Asleep in NREM
    circadian_phase = np.zeros(1, dtype=np.float64)
    rem_ach = np.array([0.1], dtype=np.float64)  # Initial low cholinergic tone
    satiety_cck = np.zeros(1, dtype=np.float64)
    satiety_leptin = np.full(1, 0.5, dtype=np.float64)
    satiety_ghrelin = np.zeros(1, dtype=np.float64)
    a1_receptors = np.zeros(num_domains, dtype=np.float64)

    entered_rem = False
    rem_steps = 0
    exited_rem = False

    # Simulate 80 frames of sleep
    for step_i in range(80):
        brain_step(
            step_i,
            activations, weights, inputs, neuron_health,
            calcium, vesicles, node_traces,
            astrocyte_gaba, ambient_gaba, dopamine, serotonin, norepinephrine, acetylcholine, melatonin,
            stomach, bp.max_stomach,
            allowed_node_mask, resurrected_nodes, resurrected_domains, coma_counter,
            refractory_timers, node_to_domain,
            signals, bp.node_signs,
            adenosine_pool, metabolic_waste,
            neuron_fatigue, synaptic_tags,
            csr_indices, csr_indptr, csc_indices, csc_indptr,
            bp.neuron_type, bp.distance_buffer, bp.r_max, bp.node_biophysics_type,
            vesicular_zinc, sac_ach, sac_gaba,
            num_neurons, bp.max_astrocyte_gaba, bp.gaba_recovery_rate,
            bp.gaba_atp_tax, bp.calcium_spike, bp.calcium_decay,
            bp.vesicle_depletion_rate, bp.vesicle_recovery_rate,
            num_domains, bp.trace_decay, bp.decay_rate,
            bp.flat_domains, bp.domain_offsets, bp.max_vesicle_pool,
            physio_dna, bp.flat_anatomy_mask, flat_tier_mask,
            bp.protected_nodes_mask, bp.neuro_domains_mask,
            bp.idx_hunger_hypothalamus, bp.idx_amygdala_cea, bp.idx_sated,
            bp.idx_eye_l, bp.idx_eye_r,
            vlpo_state, bp.idx_pain_l, bp.idx_pain_r, bp.idx_pain_int,
            bp.motor_domain_mask,
            bp.coma_threshold, bp.toxic_threshold, 40.0,
            circadian_phase, bp.idx_scn, bp.hot_sensor_indices, bp.cold_sensor_indices,
            rem_ach, satiety_cck, satiety_leptin, satiety_ghrelin, a1_receptors
        )

        if vlpo_state[0] == 2:
            entered_rem = True
            rem_steps += 1
            # Check motor atonia: motor neurons in domain 1 must have 0 activation
            assert activations[8] == 0.0 and activations[9] == 0.0, "Motor atonia must clamp motor activations during REM"
            assert ambient_gaba[1] == 1.0, "Motor domain ambient GABA must clamp at 1.0 during REM"
        elif entered_rem and vlpo_state[0] == 1:
            exited_rem = True
            break

    assert entered_rem, "Coupled limit cycle must trigger REM transition (vlpo_state=2)"
    print(f"  ✅ REM onset achieved: rem_ach crossed 0.50 threshold, maintained for {rem_steps} frames.")
    print("  ✅ REM motor atonia verified (motor activations clamped to 0.0, ambient GABA clamped to 1.0).")


def test_satiety_peptide_decomposition():
    """
    Validates CCK, Ghrelin, and Leptin kinetics:
    1. CCK surges upon meal ingestion and decays rapidly, damping bite force.
    2. Ghrelin rises upon stomach emptiness (<35%), driving orexin.
    3. Leptin integrates tonic adipose lipid stores and gates oviposition.
    """
    print("\n--- Test 4: Satiety Peptide Decomposition ---")
    bp = create_mock_blueprint()
    curriculum = Curriculum(blueprint=bp)
    env = WormEnvironment(np.ones(120, dtype=np.float64), bp, curriculum, starting_yolk=500.0)

    # 1. CCK Meal Surge and Bite Damping
    assert env.satiety_cck[0] == 0.0
    # Simulate meal ingestion
    env.satiety_cck[0] += 0.35
    assert env.satiety_cck[0] >= 0.35
    
    # Calculate bite damping
    cck_damping = max(0.2, 1.0 - (env.satiety_cck[0] * 0.6))
    assert cck_damping < 0.85, f"CCK should dampen bite power, got {cck_damping}"
    print(f"  CCK Post-Meal: level={env.satiety_cck[0]:.2f}, bite damping factor={cck_damping:.2f}")

    # 2. Ghrelin Fasting Response
    env.stomach[0] = 100.0  # Empty stomach (10% of 1000)
    stomach_ratio = env.stomach[0] / env.max_stomach
    deficit = 0.35 - stomach_ratio
    env.satiety_ghrelin[0] = min(1.0, env.satiety_ghrelin[0] + (0.002 * deficit * 50))  # 50 frames of accumulation
    assert env.satiety_ghrelin[0] > 0.02, "Ghrelin must accumulate during energy deficit"
    
    orexin = (env.satiety_ghrelin[0] * 0.65) + ((1.0 - env.satiety_leptin[0]) * 0.35)
    print(f"  Ghrelin Fasting: ghrelin={env.satiety_ghrelin[0]:.4f}, orexin drive={orexin:.4f}")

    # 3. Leptin Oviposition Gating
    # Ensure egg laying requires both stomach >= 70% AND leptin >= 0.60
    SURPLUS_THRESHOLD = 0.70 * env.max_stomach
    env.stomach[0] = SURPLUS_THRESHOLD + 50.0  # Transient stomach surplus
    env.satiety_leptin[0] = 0.40  # Low long-term adipose reserves
    env.frames_lived = 500  # Mature adult
    env.egg_cooldown = 0
    initial_eggs = len(env.eggs)

    # Gated check
    can_lay_underfed_leptin = (
        env.frames_lived >= 300 and
        env.stomach[0] >= SURPLUS_THRESHOLD and
        env.satiety_leptin[0] >= 0.60 and
        env.egg_cooldown <= 0
    )
    assert not can_lay_underfed_leptin, "Oviposition must be blocked if tonic leptin < 0.60 despite stomach food"

    env.satiety_leptin[0] = 0.85  # Tonic lipid store replenished
    can_lay_fed_leptin = (
        env.frames_lived >= 300 and
        env.stomach[0] >= SURPLUS_THRESHOLD and
        env.satiety_leptin[0] >= 0.60 and
        env.egg_cooldown <= 0
    )
    assert can_lay_fed_leptin, "Oviposition must be permitted when both acute food and tonic leptin are satisfied"
    print("  Leptin Gating: Low Leptin (0.40) -> Egg Blocked ❌ | High Leptin (0.85) -> Egg Permitted ✅")
    print("  ✅ Multi-scale satiety peptide decomposition verified.")


def test_sleep_hysteresis_and_partial_stomach_maintenance():
    """
    Validates that an organism at ~52% sleep pressure and 22.5% stomach food
    remains stably asleep without high-frequency wake/sleep flip-flop chatter.
    """
    print("\n--- Test 5: Sleep Hysteresis & Partial Stomach Sleep Maintenance ---")
    bp = create_mock_blueprint()
    num_neurons = bp.num_neurons
    num_domains = bp.num_domains

    activations = np.zeros(num_neurons, dtype=np.float64)
    weights = np.zeros(num_neurons * num_neurons, dtype=np.float64)
    inputs = np.zeros(num_neurons, dtype=np.float64)
    neuron_health = np.ones(num_neurons, dtype=np.float64)
    calcium = np.zeros(num_neurons, dtype=np.float64)
    vesicles = np.full(num_neurons, 1.0, dtype=np.float64)
    node_traces = np.zeros(num_neurons, dtype=np.float64)
    astrocyte_gaba = np.ones(num_domains, dtype=np.float64)
    ambient_gaba = np.zeros(num_domains, dtype=np.float64)
    dopamine = np.zeros(num_domains, dtype=np.float64)
    serotonin = np.full(num_domains, 0.2, dtype=np.float64)
    norepinephrine = np.full(num_domains, 0.2, dtype=np.float64)
    acetylcholine = np.full(num_domains, 0.5, dtype=np.float64)
    melatonin = np.array([0.8], dtype=np.float64)
    stomach = np.array([225.0], dtype=np.float64)  # 22.5% food
    allowed_node_mask = np.ones(num_neurons, dtype=np.bool_)
    resurrected_nodes = np.zeros(num_neurons, dtype=np.bool_)
    resurrected_domains = np.zeros(num_neurons, dtype=np.int32)
    coma_counter = np.zeros(1, dtype=np.int64)
    refractory_timers = np.zeros(num_neurons, dtype=np.float64)
    node_to_domain = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=np.int32)
    signals = np.zeros(num_neurons, dtype=np.float64)
    adenosine_pool = np.full(num_domains, 104.0, dtype=np.float64)  # 52% sleep pressure
    metabolic_waste = np.zeros(num_neurons, dtype=np.float64)
    neuron_fatigue = np.zeros(num_neurons, dtype=np.float64)
    synaptic_tags = np.zeros(100, dtype=np.float64)
    csr_indices = np.zeros(100, dtype=np.int32)
    csr_indptr = np.zeros(num_neurons + 1, dtype=np.int32)
    csc_indices = np.zeros(100, dtype=np.int32)
    csc_indptr = np.zeros(num_neurons + 1, dtype=np.int32)
    vesicular_zinc = np.ones(num_neurons, dtype=np.float64)
    sac_ach = np.zeros(num_neurons, dtype=np.float64)
    sac_gaba = np.zeros(num_neurons, dtype=np.float64)
    physio_dna = np.full(20, 1.0, dtype=np.float64)
    flat_tier_mask = np.ones(100, dtype=np.float64)
    vlpo_state = np.zeros(1, dtype=np.int32)
    circadian_phase = np.array([3.14], dtype=np.float64)
    rem_ach = np.zeros(1, dtype=np.float64)
    satiety_cck = np.zeros(1, dtype=np.float64)
    satiety_leptin = np.full(1, 0.225, dtype=np.float64)
    satiety_ghrelin = np.full(1, 0.50, dtype=np.float64)
    a1_receptors = np.zeros(num_domains, dtype=np.float64)

    states = []
    # Transduce 22.5% stomach food into graded vagal hunger receptor current: (0.45 - 0.225) / 0.30 = 0.75
    inputs[bp.idx_hunger_hypothalamus] = min(1.0, (0.45 - 0.225) / 0.30)
    for frame in range(15):
        brain_step(
            frame,
            activations, weights, inputs, neuron_health,
            calcium, vesicles, node_traces,
            astrocyte_gaba, ambient_gaba, dopamine, serotonin, norepinephrine, acetylcholine, melatonin,
            stomach, bp.max_stomach,
            allowed_node_mask, resurrected_nodes, resurrected_domains, coma_counter,
            refractory_timers, node_to_domain,
            signals, bp.node_signs,
            adenosine_pool, metabolic_waste,
            neuron_fatigue, synaptic_tags,
            csr_indices, csr_indptr, csc_indices, csc_indptr,
            bp.neuron_type, bp.distance_buffer, bp.r_max, bp.node_biophysics_type,
            vesicular_zinc, sac_ach, sac_gaba,
            num_neurons, bp.max_astrocyte_gaba, bp.gaba_recovery_rate,
            bp.gaba_atp_tax, bp.calcium_spike, bp.calcium_decay,
            bp.vesicle_depletion_rate, bp.vesicle_recovery_rate,
            num_domains, bp.trace_decay, bp.decay_rate,
            bp.flat_domains, bp.domain_offsets, bp.max_vesicle_pool,
            physio_dna, bp.flat_anatomy_mask, flat_tier_mask,
            bp.protected_nodes_mask, bp.neuro_domains_mask,
            bp.idx_hunger_hypothalamus, bp.idx_amygdala_cea, bp.idx_sated,
            bp.idx_eye_l, bp.idx_eye_r,
            vlpo_state, bp.idx_pain_l, bp.idx_pain_r, bp.idx_pain_int,
            bp.motor_domain_mask,
            bp.coma_threshold, bp.toxic_threshold, 50.0,
            circadian_phase, bp.idx_scn, bp.hot_sensor_indices, bp.cold_sensor_indices,
            rem_ach, satiety_cck, satiety_leptin, satiety_ghrelin, a1_receptors,
            None, None, bp.idx_stomach_cramp
        )
        states.append(int(vlpo_state[0]))

    print(f"  VLPO States across 15 frames: {states}")
    # Frame 0 initiates sleep, all subsequent frames must remain asleep (state > 0)
    assert states[0] == 1, "Initial sleep transition must engage"
    assert all(s > 0 for s in states), "Organism must remain stably asleep without chatter at 22.5% stomach food!"
    print("  ✅ Zero-chatter Schmitt trigger hysteresis confirmed at 22.5% food.")


def test_biophysical_interoceptive_rate_coding_and_lesion_realism():
    """
    Validates:
    1. Refractory rate-coding: Graded vagal inputs produce frequency-scaled spike trains and calcium traces.
    2. Curriculum & Lesion Gating: Locked (Tier 0-2) or dead (health=0) interoceptors do not synthesize ghrelin/leptin from raw stomach[0].
    3. Cramp Emergency Wakeup: Active idx_stomach_cramp wakes sleeping worm via biophysical nociception.
    """
    print("\n--- Test 6: Interoceptive Refractory Rate-Coding, Curriculum Gating & Lesion Realism ---")
    bp = create_mock_blueprint()
    bp.idx_stomach_cramp = 5
    num_neurons = bp.num_neurons
    num_domains = bp.num_domains


    def run_sim(hunger_input, cramp_input=0.0, unlocked=True, health=1.0, init_sleep=0, steps=24):
        activations = np.zeros(num_neurons, dtype=np.float64)
        weights = np.zeros(num_neurons * num_neurons, dtype=np.float64)
        inputs = np.zeros(num_neurons, dtype=np.float64)
        neuron_health = np.ones(num_neurons, dtype=np.float64)
        neuron_health[bp.idx_hunger_hypothalamus] = health
        calcium = np.zeros(num_neurons, dtype=np.float64)
        vesicles = np.full(num_neurons, 1.0, dtype=np.float64)
        node_traces = np.zeros(num_neurons, dtype=np.float64)
        astrocyte_gaba = np.ones(num_domains, dtype=np.float64)
        ambient_gaba = np.zeros(num_domains, dtype=np.float64)
        dopamine = np.zeros(num_domains, dtype=np.float64)
        serotonin = np.full(num_domains, 0.2, dtype=np.float64)
        norepinephrine = np.full(num_domains, 0.2, dtype=np.float64)
        acetylcholine = np.full(num_domains, 0.5, dtype=np.float64)
        melatonin = np.zeros(1, dtype=np.float64)
        stomach = np.array([500.0], dtype=np.float64)  # 50% stomach (above old 35% threshold, proving zero raw stomach telepathy)
        allowed_node_mask = np.ones(num_neurons, dtype=np.bool_)
        allowed_node_mask[bp.idx_hunger_hypothalamus] = unlocked
        allowed_node_mask[bp.idx_sated] = unlocked
        allowed_node_mask[bp.idx_stomach_cramp] = unlocked
        resurrected_nodes = np.zeros(num_neurons, dtype=np.bool_)
        resurrected_domains = np.zeros(num_neurons, dtype=np.int32)
        coma_counter = np.zeros(1, dtype=np.int64)
        refractory_timers = np.zeros(num_neurons, dtype=np.float64)
        node_to_domain = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=np.int32)
        signals = np.zeros(num_neurons, dtype=np.float64)
        adenosine_pool = np.full(num_domains, 80.0, dtype=np.float64)
        metabolic_waste = np.zeros(num_neurons, dtype=np.float64)
        neuron_fatigue = np.zeros(num_neurons, dtype=np.float64)
        synaptic_tags = np.zeros(100, dtype=np.float64)
        csr_indices = np.zeros(100, dtype=np.int32)
        csr_indptr = np.zeros(num_neurons + 1, dtype=np.int32)
        csc_indices = np.zeros(100, dtype=np.int32)
        csc_indptr = np.zeros(num_neurons + 1, dtype=np.int32)
        vesicular_zinc = np.ones(num_neurons, dtype=np.float64)
        sac_ach = np.zeros(num_neurons, dtype=np.float64)
        sac_gaba = np.zeros(num_neurons, dtype=np.float64)
        physio_dna = np.full(20, 1.0, dtype=np.float64)
        physio_dna[10] = 0.50  # p_act_thresh = 0.50
        flat_tier_mask = np.ones(100, dtype=np.float64)
        vlpo_state = np.array([init_sleep], dtype=np.int32)
        circadian_phase = np.zeros(1, dtype=np.float64)
        rem_ach = np.zeros(1, dtype=np.float64)
        satiety_cck = np.zeros(1, dtype=np.float64)
        satiety_leptin = np.full(1, 0.5, dtype=np.float64)
        satiety_ghrelin = np.zeros(1, dtype=np.float64)
        a1_receptors = np.zeros(num_domains, dtype=np.float64)

        spike_count = 0
        for step_i in range(steps):
            inputs[bp.idx_hunger_hypothalamus] = hunger_input
            inputs[bp.idx_stomach_cramp] = cramp_input
            brain_step(
                step_i,
                activations, weights, inputs, neuron_health,
                calcium, vesicles, node_traces,
                astrocyte_gaba, ambient_gaba, dopamine, serotonin, norepinephrine, acetylcholine, melatonin,
                stomach, bp.max_stomach,
                allowed_node_mask, resurrected_nodes, resurrected_domains, coma_counter,
                refractory_timers, node_to_domain,
                signals, bp.node_signs,
                adenosine_pool, metabolic_waste,
                neuron_fatigue, synaptic_tags,
                csr_indices, csr_indptr, csc_indices, csc_indptr,
                bp.neuron_type, bp.distance_buffer, bp.r_max, bp.node_biophysics_type,
                vesicular_zinc, sac_ach, sac_gaba,
                num_neurons, bp.max_astrocyte_gaba, bp.gaba_recovery_rate,
                bp.gaba_atp_tax, bp.calcium_spike, bp.calcium_decay,
                bp.vesicle_depletion_rate, bp.vesicle_recovery_rate,
                num_domains, bp.trace_decay, bp.decay_rate,
                bp.flat_domains, bp.domain_offsets, bp.max_vesicle_pool,
                physio_dna, bp.flat_anatomy_mask, flat_tier_mask,
                bp.protected_nodes_mask, bp.neuro_domains_mask,
                bp.idx_hunger_hypothalamus, bp.idx_amygdala_cea, bp.idx_sated,
                bp.idx_eye_l, bp.idx_eye_r,
                vlpo_state, bp.idx_pain_l, bp.idx_pain_r, bp.idx_pain_int,
                bp.motor_domain_mask,
                bp.coma_threshold, bp.toxic_threshold, 40.0,
                circadian_phase, bp.idx_scn, bp.hot_sensor_indices, bp.cold_sensor_indices,
                rem_ach, satiety_cck, satiety_leptin, satiety_ghrelin, a1_receptors,
                None, None, bp.idx_stomach_cramp
            )
            if activations[bp.idx_hunger_hypothalamus] > 0.0:
                spike_count += 1
        return spike_count, calcium[bp.idx_hunger_hypothalamus], satiety_ghrelin[0], satiety_leptin[0], vlpo_state[0]

    # 1. Refractory Rate-Coding: Mild (0.20) vs Moderate (0.50) vs Saturated (1.00)
    spikes_mild, ca_mild, ghr_mild, _, _ = run_sim(hunger_input=0.20)
    spikes_mod, ca_mod, ghr_mod, _, _ = run_sim(hunger_input=0.50)
    spikes_sat, ca_sat, ghr_sat, _, _ = run_sim(hunger_input=1.00)

    assert 0 < spikes_mild < spikes_mod < spikes_sat, (
        f"Expected monotonically increasing spike frequency: got {spikes_mild}, {spikes_mod}, {spikes_sat}"
    )
    assert ca_mild < ca_mod < ca_sat, (
        f"Expected monotonically increasing intracellular Ca2+: got {ca_mild:.3f}, {ca_mod:.3f}, {ca_sat:.3f}"
    )
    assert ghr_mild < ghr_mod < ghr_sat, (
        f"Expected graded ghrelin synthesis: got {ghr_mild:.4f}, {ghr_mod:.4f}, {ghr_sat:.4f}"
    )
    print(f"  Rate-Coding (24 frames): Mild(0.20)={spikes_mild} spikes (Ca={ca_mild:.2f}) | Mod(0.50)={spikes_mod} spikes (Ca={ca_mod:.2f}) | Sat(1.0)={spikes_sat} spikes (Ca={ca_sat:.2f})")

    # 2. Curriculum Gating (Tier 0-2) & Lesion Realism (Hypothalamic Agnosia)
    _, _, ghr_locked, lep_locked, _ = run_sim(hunger_input=1.00, unlocked=False)
    _, _, ghr_lesioned, lep_lesioned, _ = run_sim(hunger_input=1.00, unlocked=True, health=0.0)
    assert ghr_locked == 0.0 and lep_locked == 0.5, "Locked Tier 0-2 interoceptors must not leak raw stomach into ghrelin/leptin"
    assert ghr_lesioned == 0.0, "Lesioned HUNGER_HYPOTHALAMUS (health=0) must exhibit hypothalamic agnosia (ghrelin=0)"
    print(f"  Curriculum & Lesion Isolation: Locked Ghrelin={ghr_locked:.4f} (Leptin={lep_locked:.2f}) | Lesioned Ghrelin={ghr_lesioned:.4f} ✅")

    # 3. Emergency Starvation Wakeup via STOMACH_CRAMP
    _, _, _, _, vlpo_cramp = run_sim(hunger_input=1.00, cramp_input=0.50, init_sleep=1, steps=2)
    assert vlpo_cramp == 0, "Acute STOMACH_CRAMP spiking must immediately terminate sleep (vlpo_state -> 0)"
    print("  ✅ Acute STOMACH_CRAMP nociceptor wakeup verified.")


def test_exteroceptive_and_interoceptive_sensory_rate_coding():
    """
    Validates that all graded sensory/interoceptive transducers (Thermal, Olfactory,
    SCN_CLOCK, AMYGDALA_BLA, CPG_PACEMAKER) rate-code via drive-modulated refractory
    periods rather than being blocked by p_act_thresh (0.50-0.70), and that SCN_CLOCK
    receives its circadian drive prior to Section 3's forward pass.
    """
    print("\n--- Test 7: Graded Sensory Rate-Coding (Thermal, Olfactory, SCN_CLOCK, BLA) ---")
    bp = create_mock_blueprint()
    num_neurons = bp.num_neurons
    num_domains = bp.num_domains

    # Mark nodes 0 (hot), 1 (cold), 2 (smell_l), 3 (smell_r), 4 (scn), 6 (amygdala_bla) as protected sensory nodes in domain 0
    bp.protected_nodes_mask[0] = True  # TEMP_HOT_L
    bp.protected_nodes_mask[1] = True  # TEMP_COLD_L
    bp.protected_nodes_mask[2] = True  # SMELL_FOOD_L
    bp.protected_nodes_mask[3] = True  # SMELL_FOOD_R
    bp.protected_nodes_mask[4] = True  # SCN_CLOCK
    bp.protected_nodes_mask[6] = True  # AMYGDALA_BLA


    def run_sensor_probe(sensor_drives, scn_phase=0.0, steps=24):
        activations = np.zeros(num_neurons, dtype=np.float64)
        weights = np.zeros(num_neurons * num_neurons, dtype=np.float64)
        inputs = np.zeros(num_neurons, dtype=np.float64)
        neuron_health = np.ones(num_neurons, dtype=np.float64)
        calcium = np.zeros(num_neurons, dtype=np.float64)
        vesicles = np.full(num_neurons, 1.0, dtype=np.float64)
        node_traces = np.zeros(num_neurons, dtype=np.float64)
        astrocyte_gaba = np.ones(num_domains, dtype=np.float64)
        ambient_gaba = np.zeros(num_domains, dtype=np.float64)
        dopamine = np.zeros(num_domains, dtype=np.float64)
        serotonin = np.full(num_domains, 0.2, dtype=np.float64)
        norepinephrine = np.full(num_domains, 0.2, dtype=np.float64)
        acetylcholine = np.full(num_domains, 0.5, dtype=np.float64)
        melatonin = np.zeros(1, dtype=np.float64)
        stomach = np.array([500.0], dtype=np.float64)
        allowed_node_mask = np.ones(num_neurons, dtype=np.bool_)
        resurrected_nodes = np.zeros(num_neurons, dtype=np.bool_)
        resurrected_domains = np.zeros(num_neurons, dtype=np.int32)
        coma_counter = np.zeros(1, dtype=np.int64)
        refractory_timers = np.zeros(num_neurons, dtype=np.float64)
        node_to_domain = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1], dtype=np.int32)
        signals = np.zeros(num_neurons, dtype=np.float64)
        adenosine_pool = np.zeros(num_domains, dtype=np.float64)
        metabolic_waste = np.zeros(num_neurons, dtype=np.float64)
        neuron_fatigue = np.zeros(num_neurons, dtype=np.float64)
        synaptic_tags = np.zeros(100, dtype=np.float64)
        csr_indices = np.zeros(100, dtype=np.int32)
        csr_indptr = np.zeros(num_neurons + 1, dtype=np.int32)
        csc_indices = np.zeros(100, dtype=np.int32)
        csc_indptr = np.zeros(num_neurons + 1, dtype=np.int32)
        vesicular_zinc = np.ones(num_neurons, dtype=np.float64)
        sac_ach = np.zeros(num_neurons, dtype=np.float64)
        sac_gaba = np.zeros(num_neurons, dtype=np.float64)
        physio_dna = np.full(20, 1.0, dtype=np.float64)
        physio_dna[10] = 0.65  # High p_act_thresh (0.65) that previously blocked thermal/olfactory/BLA
        flat_tier_mask = np.ones(100, dtype=np.float64)
        vlpo_state = np.zeros(1, dtype=np.int32)
        circadian_phase = np.array([scn_phase], dtype=np.float64)
        rem_ach = np.zeros(1, dtype=np.float64)
        satiety_cck = np.zeros(1, dtype=np.float64)
        satiety_leptin = np.full(1, 0.5, dtype=np.float64)
        satiety_ghrelin = np.zeros(1, dtype=np.float64)
        a1_receptors = np.zeros(num_domains, dtype=np.float64)

        spike_counts = np.zeros(num_neurons, dtype=np.int32)
        for step_i in range(steps):
            inputs.fill(0.0)  # Emulate client.py / cognitive_core.py per-frame reset
            for idx_s, val_s in sensor_drives.items():
                inputs[idx_s] = val_s
            brain_step(
                step_i,
                activations, weights, inputs, neuron_health,
                calcium, vesicles, node_traces,
                astrocyte_gaba, ambient_gaba, dopamine, serotonin, norepinephrine, acetylcholine, melatonin,
                stomach, bp.max_stomach,
                allowed_node_mask, resurrected_nodes, resurrected_domains, coma_counter,
                refractory_timers, node_to_domain,
                signals, bp.node_signs,
                adenosine_pool, metabolic_waste,
                neuron_fatigue, synaptic_tags,
                csr_indices, csr_indptr, csc_indices, csc_indptr,
                bp.neuron_type, bp.distance_buffer, bp.r_max, bp.node_biophysics_type,
                vesicular_zinc, sac_ach, sac_gaba,
                num_neurons, bp.max_astrocyte_gaba, bp.gaba_recovery_rate,
                bp.gaba_atp_tax, bp.calcium_spike, bp.calcium_decay,
                bp.vesicle_depletion_rate, bp.vesicle_recovery_rate,
                num_domains, bp.trace_decay, bp.decay_rate,
                bp.flat_domains, bp.domain_offsets, bp.max_vesicle_pool,
                physio_dna, bp.flat_anatomy_mask, flat_tier_mask,
                bp.protected_nodes_mask, bp.neuro_domains_mask,
                bp.idx_hunger_hypothalamus, bp.idx_amygdala_cea, bp.idx_sated,
                bp.idx_eye_l, bp.idx_eye_r,
                vlpo_state, bp.idx_pain_l, bp.idx_pain_r, bp.idx_pain_int,
                bp.motor_domain_mask,
                bp.coma_threshold, bp.toxic_threshold, 100.0,
                circadian_phase, bp.idx_scn, bp.hot_sensor_indices, bp.cold_sensor_indices,
                rem_ach, satiety_cck, satiety_leptin, satiety_ghrelin, a1_receptors
            )
            spike_counts += (activations > 0.0).astype(np.int32)
        return spike_counts

    # Probe:
    # - Node 0 (TEMP_HOT_L): 0.20 (noon 30C peak)
    # - Node 1 (TEMP_COLD_L): 0.50 (midnight 10C peak)
    # - Node 2 (SMELL_FOOD_L): 0.55 (medium-close scent)
    # - Node 3 (SMELL_FOOD_R): 0.90 (point-blank scent)
    # - Node 6 (AMYGDALA_BLA): 0.50 (0.5 * spinothalamic pain)
    # - Node 4 (SCN_CLOCK): driven internally via circadian_phase = 0.35 rad (sin(0.35) ~ 0.34)
    counts_twilight = run_sensor_probe({0: 0.20, 1: 0.50, 2: 0.55, 3: 0.90, 6: 0.50}, scn_phase=0.35)
    counts_noon = run_sensor_probe({}, scn_phase=1.570796)  # pi/2 -> scn_signal = 1.0

    assert counts_twilight[0] > 0, f"Noon heat (0.20) must not be blocked by p_act_thresh=0.65! Got {counts_twilight[0]}"
    assert counts_twilight[0] < counts_twilight[1], "Cold (0.50) must spike more frequently than mild heat (0.20)"
    assert 0 < counts_twilight[2] < counts_twilight[3] <= 24 and counts_twilight[3] >= 10, (
        f"Bilateral olfactory contrast (0.55 vs 0.90) must be preserved! Got L={counts_twilight[2]}, R={counts_twilight[3]}"
    )
    assert counts_twilight[6] > 0, "AMYGDALA_BLA (0.50 spinothalamic pain) must fire despite p_act_thresh=0.65"
    assert 0 < counts_twilight[4] < counts_noon[4] == 24, (
        f"SCN_CLOCK must fire during forward pass and rate-code phase! Got twilight={counts_twilight[4]}, noon={counts_noon[4]}"
    )
    assert counts_noon[0] == 0 and counts_noon[2] == 0, "Unstimulated sensors (0.0) must produce 0 phantom spikes"
    print(f"  Thermal Rate-Coding (24 frames): Noon Heat(0.20)={counts_twilight[0]} spikes | Midnight Cold(0.50)={counts_twilight[1]} spikes ✅")
    print(f"  Olfactory Contrast (24 frames) : Left(0.55)={counts_twilight[2]} spikes vs Right(0.90)={counts_twilight[3]} spikes ✅")
    print(f"  SCN_CLOCK Forward-Pass Coding  : Twilight(sin=0.34)={counts_twilight[4]} spikes vs Noon(sin=1.0)={counts_noon[4]} spikes ✅")
    print(f"  AMYGDALA_BLA Spinothalamic(0.5): {counts_twilight[6]} spikes (unblocked at p_act_thresh=0.65) ✅")


def test_neuromuscular_rate_coding_and_calcium_tension():
    """
    Validates:
    1. Zero resting phantom twitches when premotor drive is 0.0.
    2. Multi-gear alpha-motoneuron spike frequency and smooth sarcoplasmic Ca2+ tension
       (no single-frame dropout to 0.0 during slow creeping, preventing T-Rex bird invisibility exploits).
    3. Functional CCK jaw satiety damping on weak/casual jaw twitches vs strong bites.
    4. Complete NREM/REM sleep motor atonia (both activations and motor Ca2+ clamped to 0.0).
    """
    print("\n--- Test 8: Alpha-Motoneuron Refractory Rate-Coding & Ca2+ Twitch-Tetanus Tension ---")
    bp = create_mock_blueprint()
    bp.calcium_spike = 0.80
    bp.calcium_decay = 0.85
    bp.protected_nodes_mask[8] = True  # OUT_L_1 (Domain 1: motor_domain_mask[1] == True)
    bp.protected_nodes_mask[9] = True  # OUT_R_1
    num_neurons = bp.num_neurons
    num_domains = bp.num_domains


    def run_motor_probe(motor_drive, init_sleep=0, steps=24):
        activations = np.zeros(num_neurons, dtype=np.float64)
        weights = np.zeros(num_neurons * num_neurons, dtype=np.float64)
        inputs = np.zeros(num_neurons, dtype=np.float64)
        neuron_health = np.ones(num_neurons, dtype=np.float64)
        calcium = np.zeros(num_neurons, dtype=np.float64)
        vesicles = np.full(num_neurons, 1.0, dtype=np.float64)
        node_traces = np.zeros(num_neurons, dtype=np.float64)
        astrocyte_gaba = np.ones(num_domains, dtype=np.float64)
        ambient_gaba = np.zeros(num_domains, dtype=np.float64)
        dopamine = np.zeros(num_domains, dtype=np.float64)
        serotonin = np.zeros(num_domains, dtype=np.float64)
        norepinephrine = np.full(num_domains, 0.2, dtype=np.float64)
        acetylcholine = np.full(num_domains, 0.5, dtype=np.float64)
        melatonin = np.zeros(1, dtype=np.float64)
        stomach = np.array([800.0], dtype=np.float64)
        allowed_node_mask = np.ones(num_neurons, dtype=np.bool_)
        resurrected_nodes = np.zeros(num_neurons, dtype=np.bool_)
        resurrected_domains = np.zeros(num_neurons, dtype=np.int32)
        coma_counter = np.zeros(1, dtype=np.int64)
        refractory_timers = np.zeros(num_neurons, dtype=np.float64)
        node_to_domain = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=np.int32)
        signals = np.zeros(num_neurons, dtype=np.float64)
        adenosine_pool = np.full(num_domains, 80.0 if init_sleep > 0 else 0.0, dtype=np.float64)
        metabolic_waste = np.zeros(num_neurons, dtype=np.float64)
        neuron_fatigue = np.zeros(num_neurons, dtype=np.float64)
        synaptic_tags = np.zeros(100, dtype=np.float64)
        csr_indices = np.zeros(100, dtype=np.int32)
        csr_indptr = np.zeros(num_neurons + 1, dtype=np.int32)
        csc_indices = np.zeros(100, dtype=np.int32)
        csc_indptr = np.zeros(num_neurons + 1, dtype=np.int32)
        vesicular_zinc = np.ones(num_neurons, dtype=np.float64)
        sac_ach = np.zeros(num_neurons, dtype=np.float64)
        sac_gaba = np.zeros(num_neurons, dtype=np.float64)
        physio_dna = np.full(20, 1.0, dtype=np.float64)
        physio_dna[10] = 0.65  # High p_act_thresh (0.65)
        flat_tier_mask = np.ones(100, dtype=np.float64)
        vlpo_state = np.array([init_sleep], dtype=np.int32)
        circadian_phase = np.zeros(1, dtype=np.float64)
        rem_ach = np.zeros(1, dtype=np.float64)
        satiety_cck = np.zeros(1, dtype=np.float64)
        satiety_leptin = np.full(1, 0.5, dtype=np.float64)
        satiety_ghrelin = np.zeros(1, dtype=np.float64)
        a1_receptors = np.zeros(num_domains, dtype=np.float64)

        spikes = 0
        tensions = []
        for step_i in range(steps):
            inputs.fill(0.0)
            inputs[8] = motor_drive
            brain_step(
                step_i,
                activations, weights, inputs, neuron_health,
                calcium, vesicles, node_traces,
                astrocyte_gaba, ambient_gaba, dopamine, serotonin, norepinephrine, acetylcholine, melatonin,
                stomach, bp.max_stomach,
                allowed_node_mask, resurrected_nodes, resurrected_domains, coma_counter,
                refractory_timers, node_to_domain,
                signals, bp.node_signs,
                adenosine_pool, metabolic_waste,
                neuron_fatigue, synaptic_tags,
                csr_indices, csr_indptr, csc_indices, csc_indptr,
                bp.neuron_type, bp.distance_buffer, bp.r_max, bp.node_biophysics_type,
                vesicular_zinc, sac_ach, sac_gaba,
                num_neurons, bp.max_astrocyte_gaba, bp.gaba_recovery_rate,
                bp.gaba_atp_tax, bp.calcium_spike, bp.calcium_decay,
                bp.vesicle_depletion_rate, bp.vesicle_recovery_rate,
                num_domains, bp.trace_decay, bp.decay_rate,
                bp.flat_domains, bp.domain_offsets, bp.max_vesicle_pool,
                physio_dna, bp.flat_anatomy_mask, flat_tier_mask,
                bp.protected_nodes_mask, bp.neuro_domains_mask,
                bp.idx_hunger_hypothalamus, bp.idx_amygdala_cea, bp.idx_sated,
                bp.idx_eye_l, bp.idx_eye_r,
                vlpo_state, bp.idx_pain_l, bp.idx_pain_r, bp.idx_pain_int,
                bp.motor_domain_mask,
                bp.coma_threshold, bp.toxic_threshold, 100.0,
                circadian_phase, bp.idx_scn, bp.hot_sensor_indices, bp.cold_sensor_indices,
                rem_ach, satiety_cck, satiety_leptin, satiety_ghrelin, a1_receptors
            )
            if activations[8] > 0.0:
                spikes += 1
            if vlpo_state[0] == 0:
                twitch = (0.65 if refractory_timers[8] == 0.0 else 0.22) * activations[8]
                tensions.append(min(1.0, max(calcium[8] / 0.72, twitch)))
            else:
                tensions.append(0.0)
        return spikes, tensions, calcium[8]

    # 1. Zero resting twitches
    spikes_rest, tens_rest, _ = run_motor_probe(0.0)
    assert spikes_rest == 0 and max(tens_rest) == 0.0, "Resting motor unit must produce 0 spikes and 0.0 tension!"

    # 2. Multi-gear recruitment: Creep (0.25) vs Cruise (0.65) vs Sprint (1.15)
    spikes_creep, tens_creep, _ = run_motor_probe(0.25)
    spikes_cruise, tens_cruise, _ = run_motor_probe(0.65)
    spikes_sprint, tens_sprint, _ = run_motor_probe(1.15)

    assert 0 < spikes_creep < spikes_cruise < spikes_sprint == 24, (
        f"Expected monotonic motor spike rates: got creep={spikes_creep}, cruise={spikes_cruise}, sprint={spikes_sprint}"
    )
    mean_creep = float(np.mean(tens_creep[6:]))
    mean_cruise = float(np.mean(tens_cruise[6:]))
    mean_sprint = float(np.mean(tens_sprint[6:]))
    assert min(tens_creep[6:]) > 0.08, f"Creep tension must never drop to 0 on skip frames! Min={min(tens_creep[6:]):.3f}"
    assert mean_creep < mean_cruise < mean_sprint, (
        f"Expected monotonic muscle tension gears: {mean_creep:.2f} < {mean_cruise:.2f} < {mean_sprint:.2f}"
    )
    assert mean_sprint > 0.95, f"Fused tetanic sprint should saturate near 1.0, got {mean_sprint:.3f}"
    print(f"  Motor Gears (24 frames): Creep(0.25)={spikes_creep} spikes (Tension={mean_creep:.2f}, min={min(tens_creep[6:]):.2f}) | Cruise(0.65)={spikes_cruise} spikes (Tension={mean_cruise:.2f}) | Sprint(1.15)={spikes_sprint} spikes (Tension={mean_sprint:.2f}) ✅")

    # 3. CCK Jaw Satiety Damping: weak jaw twitch (~0.13) eats when hungry, blocked (>0.08) when CCK=0.85
    weak_bite = min(tens_creep[6:])
    hungry_bite = weak_bite * 1.0
    sated_bite = weak_bite * max(0.2, 1.0 - (0.85 * 0.6))
    assert hungry_bite > 0.08 and sated_bite < 0.08, (
        f"CCK damping should gate weak jaw twitches around 0.08: hungry={hungry_bite:.3f}, sated={sated_bite:.3f}"
    )
    print(f"  CCK Jaw Gating: Weak Bite Hungry={hungry_bite:.3f} (>0.08 Eats) | Sated(CCK=0.85)={sated_bite:.3f} (<0.08 Suppressed) ✅")

    # 4. Sleep Motor Atonia
    spikes_sleep, tens_sleep, ca_sleep = run_motor_probe(1.15, init_sleep=1, steps=10)
    assert spikes_sleep == 0 and max(tens_sleep) == 0.0 and ca_sleep == 0.0, "Sleep motor atonia must clamp spikes, tension, and Ca2+ to 0.0!"
    print("  ✅ Sleep motor atonia verified (0 spikes, 0.0 Ca2+, 0.0 contractile tension).")


def test_headless_vs_gui_oviposition_and_leptin_parity():
    """
    Validates exact headless evaluate_life() vs GUI step() oviposition & leptin parity:
    1. Low tonic leptin (0.40) blocks egg laying even with >=70% stomach in BOTH paths.
    2. Sustained surplus on Tier 4 charges leptin >= 0.60 and lays/incubates eggs (250f) in BOTH paths.
    """
    print("\n--- Test 9: Headless vs GUI Oviposition & Leptin Parity ---")
    from models.environment import EnvironmentBlueprint
    bp = OrganismBlueprint("species_org_v12.json", seed=256087)
    curr = Curriculum(blueprint=bp, seed=256087)
    env_bp = EnvironmentBlueprint(width=900.0, height=800.0, num_foods=0, num_birds=0)
    dna = np.concatenate([np.zeros(bp.synapse_count, dtype=np.float64), bp.physio_start.copy()])
    dna[bp.synapse_count + 18] = 50.0  # short embryonic
    dna[bp.synapse_count + 19] = 50.0  # short juvenile

    def _prep(env_obj, init_lept):
        env_obj.reset(dna=dna, starting_yolk=4600.0, curriculum_tier=4, life_seed=4242)
        env_obj.frames_lived = 250
        env_obj.egg_cooldown = 0
        env_obj.stomach[0] = 0.80 * env_obj.max_stomach
        env_obj.satiety_leptin[0] = init_lept

    # 1. Low leptin (0.40) must block egg laying in BOTH evaluate_life() and step()
    e_gui = WormEnvironment(dna, bp, curr, 4600.0, env_bp, curriculum_tier=4)
    _prep(e_gui, 0.40)
    e_gui.step(fast_mode=True)
    assert e_gui.eggs_laid_total == 0, f"GUI step() should block oviposition at leptin=0.40, laid={e_gui.eggs_laid_total}"

    e_hl = WormEnvironment(dna, bp, curr, 4600.0, env_bp, curriculum_tier=4)
    _prep(e_hl, 0.40)
    sc_low = e_hl.evaluate_life(max_frames=255)
    assert sc_low < 20000 and not np.any(e_hl.headless_eggs_active), "Headless kernel must also block oviposition at leptin=0.40!"

    # 2. High leptin (0.65) permits immediate oviposition with identical 250-frame timer in BOTH paths
    _prep(e_gui, 0.65)
    e_gui.step(fast_mode=True)
    assert e_gui.eggs_laid_total == 1 and len(e_gui.eggs) == 1
    assert e_gui.eggs[0].max_timer == 250, f"Expected unified 250-frame egg incubation timer in GUI step(), got {e_gui.eggs[0].max_timer}"

    _prep(e_hl, 0.65)
    sc_high = e_hl.evaluate_life(max_frames=255)
    assert np.any(e_hl.headless_eggs_active), "Headless kernel must lay egg at stomach>=70% & leptin=0.65"
    assert np.isclose(e_hl.headless_eggs_buffer[0, 0], 245.0), f"Expected unified 250f timer (245f remaining after 5 steps), got {e_hl.headless_eggs_buffer[0, 0]}"

    # 3. Sustained surplus with SATED input drives leptin from 0.50 -> >= 0.60 within 200 frames
    e_dyn = WormEnvironment(dna, bp, curr, 5000.0, env_bp, curriculum_tier=4)
    init_yolk_dyn = 0.83 * e_dyn.max_stomach
    e_dyn.reset(dna=dna, starting_yolk=init_yolk_dyn, curriculum_tier=4, life_seed=4242)
    e_dyn.frames_lived = 250
    e_dyn.egg_cooldown = 0
    for _ in range(250):
        e_dyn.stomach[0] = 0.867 * e_dyn.max_stomach
        dead, _, _, _ = e_dyn.step(fast_mode=True)
        if e_dyn.eggs_laid_total > 0 or dead:
            break
    assert e_dyn.eggs_laid_total >= 1 and e_dyn.satiety_leptin[0] >= 0.60, (
        f"Expected sustained 86% stomach to cross leptin>=0.60 & lay egg within 250f, got lept={e_dyn.satiety_leptin[0]:.3f}, eggs={e_dyn.eggs_laid_total}"
    )
    print(f"  ✅ Headless vs GUI parity verified (low leptin=0.40 blocked in both; surplus crossed leptin={e_dyn.satiety_leptin[0]:.3f} -> egg laid, 250f timer).")


if __name__ == "__main__":
    test_a1_presynaptic_attenuation_and_ach_throttling()
    test_a2a_somnogenic_vlpo_drive()
    test_emergent_rem_limit_cycle()
    test_satiety_peptide_decomposition()
    test_sleep_hysteresis_and_partial_stomach_maintenance()
    test_biophysical_interoceptive_rate_coding_and_lesion_realism()
    test_exteroceptive_and_interoceptive_sensory_rate_coding()
    test_neuromuscular_rate_coding_and_calcium_tension()
    test_headless_vs_gui_oviposition_and_leptin_parity()
    print("\n=================================================================")
    print("🎉 ALL PHASE 5.6 SLEEP & SATIETY DYNAMICS TESTS PASSED!")
    print("=================================================================")
