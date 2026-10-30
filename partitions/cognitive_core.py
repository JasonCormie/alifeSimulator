# partitions/cognitive_core.py
import argparse
import time
import sys
import math
import numpy as np
from numba.typed import List

from models.organism import OrganismBlueprint
from core.curriculum import Curriculum
from core.genetics import generate_dna
from core.physiology_engine import (
    brain_step, 
    syncytium_step, 
    compile_sparse_matrices_numba,
    apply_pcdh_culling,
    apply_the_harrowing
)
from core.physics_engine import calculate_olfactory_signals, calculate_thermal_sensors
from systems.ipc_shm import (
    OrganismSharedMemory,
    RING_BUFFER_DEPTH,
    MAX_FOODS,
    MAX_BIRDS,
    MAX_OTHER_WORMS,
    MAX_AXON_VIS,
    MAX_AXON_COG
)

def attach_to_gateway(client_id: int, timeout: float = 10.0) -> OrganismSharedMemory:
    start = time.time()
    print(f"🧠 Cognitive Core awaiting Gateway SHM for Organism #{client_id}...", end="", flush=True)
    while time.time() - start < timeout:
        try:
            shm = OrganismSharedMemory(client_id=client_id, create=False)
            print(" Connected!")
            return shm
        except FileNotFoundError:
            print(".", end="", flush=True)
            time.sleep(0.5)
    print("\n❌ Timed out waiting for Master Gateway.")
    sys.exit(1)

def run_cognitive_core():
    parser = argparse.ArgumentParser(description="Cognitive Core Microservice")
    parser.add_argument('--id', type=int, default=1, help="Client organism ID.")
    parser.add_argument('--schema', type=str, default="species_org_v7_2.json", help="Blueprint JSON path.")
    parser.add_argument('--dna', type=str, default="", help="Optional champion DNA .npz file.")
    parser.add_argument('--tier', type=int, default=0, help="Curriculum Tier.")
    parser.add_argument('--axon-delay', type=int, default=2, help="Conduction delay frames from retina.")
    args = parser.parse_args()

    shm_ctx = attach_to_gateway(client_id=args.id, timeout=10.0)

    # 1. Load Blueprint and Curriculum
    print(f"📖 Loading OrganismBlueprint from {args.schema}...")
    blueprint = OrganismBlueprint(args.schema)
    curriculum = Curriculum(blueprint=blueprint)

    num_neurons = blueprint.num_neurons
    num_domains = blueprint.num_domains
    num_motors = len(blueprint.motor_nodes)

    # 2. DNA Initialization
    if args.dna:
        try:
            dna_data = np.load(args.dna)
            current_dna = dna_data['weights'] if 'weights' in dna_data else dna_data['dna']
            print(f"📄 Loaded champion DNA from {args.dna}")
        except Exception as e:
            print(f"⚠️ Failed to load {args.dna} ({e}). Generating fresh DNA.")
            current_dna = generate_dna(blueprint, curriculum, args.tier)
    else:
        current_dna = generate_dna(blueprint, curriculum, args.tier)
        print("🌱 Generated fresh DNA.")

    weights = np.abs(current_dna[:blueprint.synapse_count]).copy()
    physio_dna = current_dna[blueprint.synapse_count:].copy()
    worm_cpg = max(1, int(physio_dna[2]))
    p_decay_rate = physio_dna[1]

    # 3. Pre-allocate Static Biological Memory Buffers
    activations = np.zeros(num_neurons, dtype=np.float64)
    inputs = np.zeros(num_neurons, dtype=np.float64)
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
    domain_calcium = np.zeros(num_domains, dtype=np.float64)
    domain_potassium = np.full(num_domains, 4.0, dtype=np.float64)
    domain_lactate = np.full(num_domains, 1.5, dtype=np.float64)
    domain_ip3 = np.zeros(num_domains, dtype=np.float64)
    melatonin = np.zeros(1, dtype=np.float64)
    coma_counter = np.zeros(1, dtype=np.int64)
    refractory_timers = np.zeros(num_neurons, dtype=np.float64)
    signals = np.zeros(num_neurons, dtype=np.float64)
    adenosine_pool = np.zeros(num_domains, dtype=np.float64)
    metabolic_waste = np.zeros(num_neurons, dtype=np.float64)
    vlpo_state = np.zeros(1, dtype=np.int32)
    stomach = np.array([1000.0], dtype=np.float64)
    neuron_health = np.ones(num_neurons, dtype=np.float64)
    neuron_fatigue = np.zeros(num_neurons, dtype=np.float64)
    synaptic_tags = np.zeros(blueprint.synapse_count, dtype=np.float64)
    vesicular_zinc = np.ones(num_neurons, dtype=np.float64)
    sac_ach = np.zeros(num_neurons, dtype=np.float64)
    sac_gaba = np.zeros(num_neurons, dtype=np.float64)
    nitric_oxide = np.zeros(num_neurons, dtype=np.float64)
    circadian_phase = np.zeros(1, dtype=np.float64)
    # Phase 5.6 Sleep-Wake Reciprocal Dynamics & Multi-Scale Satiety Arrays
    rem_ach = np.zeros(1, dtype=np.float64)
    satiety_cck = np.zeros(1, dtype=np.float64)
    satiety_leptin = np.full(1, 0.5, dtype=np.float64)
    satiety_ghrelin = np.zeros(1, dtype=np.float64)
    a1_receptors = np.zeros(num_domains, dtype=np.float64)

    resurrected_nodes = np.zeros(num_neurons, dtype=np.bool_)
    resurrected_domains = np.zeros(num_neurons, dtype=np.int32)
    allowed_node_mask = np.zeros(num_neurons, dtype=np.bool_)
    allowed_nodes = curriculum.get_all_unlocked_nodes_up_to(args.tier)
    allowed_node_mask[allowed_nodes] = True
    tier_mask_2d = np.outer(allowed_node_mask, allowed_node_mask)
    flat_tier_mask = tier_mask_2d.flatten().astype(np.float64)

    phylogenetic_mask = np.zeros(num_neurons, dtype=np.bool_)
    if args.tier > 0:
        ancestor_nodes = curriculum.get_all_unlocked_nodes_up_to(args.tier - 1)
        phylogenetic_mask[ancestor_nodes] = True
    neuron_health[~allowed_node_mask] = 0.0

    # Map node indices to astrocyte domain
    node_to_domain = np.zeros(num_neurons, dtype=np.int32)
    for domain_idx, nodes in enumerate(blueprint.astrocyte_domains):
        for node in nodes:
            node_to_domain[node] = domain_idx

    neurogenesis_events = List()
    neurogenesis_events.append((0, 0, 0))
    neurogenesis_events.clear()

    # Compile Sparse CSR/CSC Matrices natively
    csr_indices = np.zeros(blueprint.synapse_count, dtype=np.int32)
    csr_indptr = np.zeros(num_neurons + 1, dtype=np.int32)
    csc_indices = np.zeros(blueprint.synapse_count, dtype=np.int32)
    csc_indptr = np.zeros(num_neurons + 1, dtype=np.int32)
    culled_count = apply_pcdh_culling(
        num_neurons,
        weights,
        neuron_health,
        blueprint.distance_buffer,
        blueprint.protected_nodes_mask,
        blueprint.node_biophysics_type,
        r_crowd=3.5,
        crowd_capacity=6,
        survival_coeff=0.08,
        phylogenetic_mask=phylogenetic_mask
    )

    if culled_count > 0:
        print(f"✂️ Stage 1 Pcdhγ Culling: Pruned {culled_count} overcrowded/uninnervated nodes.")

    compile_sparse_matrices_numba(weights, num_neurons, csr_indices, csr_indptr, csc_indices, csc_indptr)
    print(f"✅ Sparse matrices compiled using physiology_engine.py for {num_neurons} nodes.")

    local_axon_cog = np.zeros(MAX_AXON_COG, dtype=np.float64)
    accumulated_intents = np.zeros(num_motors, dtype=np.float64)

    last_processed_tick = -1
    frames_lived = 0
    previous_stomach = 1000.0

    print("⚡ Cognitive Core operational. Sub-frame temporal loop ready.")

    try:
        while True:
            for slot in range(RING_BUFFER_DEPTH):
                sensory_slot = shm_ctx.sensory_ring[slot]
                current_tick = int(sensory_slot[0])

                if current_tick > last_processed_tick:
                    last_processed_tick = current_tick
                    # 0. Retrieve Axonal Visual Buffer with Conduction Delay (t - τ) % K
                    delayed_slot = (current_tick - args.axon_delay) % RING_BUFFER_DEPTH
                    axon_vis_delayed = shm_ctx.axon_vis_ring[delayed_slot]
                    
                    # 1. Unpack Spatial Coordinates and Sensory Scalars
                    w_x = sensory_slot[2]
                    w_y = sensory_slot[3]
                    w_angle = sensory_slot[4]
                    stomach[0] = sensory_slot[5]
                    sun_intensity = sensory_slot[7]
                    sun_x = sensory_slot[8]
                    sun_y = sensory_slot[9]
                    ambient_temp = sensory_slot[10]
                    touch_l_b = sensory_slot[11] > 0.5
                    touch_r_b = sensory_slot[12] > 0.5
                    pain_l_b = sensory_slot[13] > 0.5
                    pain_r_b = sensory_slot[14] > 0.5
                    bird_attacking_b = sensory_slot[15] > 0.5
                    meal_triggered_b = sensory_slot[16] > 0.5

                    num_foods = int(sensory_slot[17])
                    num_birds = int(sensory_slot[18])
                    num_other_worms = int(sensory_slot[19])

                    # Unpack Foods Array
                    foods_x = np.zeros(num_foods, dtype=np.float64)
                    foods_y = np.zeros(num_foods, dtype=np.float64)
                    offset = 20
                    for f in range(num_foods):
                        foods_x[f] = sensory_slot[offset + (f * 2)]
                        foods_y[f] = sensory_slot[offset + (f * 2) + 1]

                    # Unpack Birds Array
                    birds_x = np.zeros(num_birds, dtype=np.float64)
                    birds_y = np.zeros(num_birds, dtype=np.float64)
                    offset = 20 + (MAX_FOODS * 2)
                    for b in range(num_birds):
                        birds_x[b] = sensory_slot[offset + (b * 2)]
                        birds_y[b] = sensory_slot[offset + (b * 2) + 1]

                    # Unpack Other Worms Array
                    other_worms_x = np.zeros(num_other_worms, dtype=np.float64)
                    other_worms_y = np.zeros(num_other_worms, dtype=np.float64)
                    offset = 20 + (MAX_FOODS * 2) + (MAX_BIRDS * 2)
                    for ow in range(num_other_worms):
                        other_worms_x[ow] = sensory_slot[offset + (ow * 2)]
                        other_worms_y[ow] = sensory_slot[offset + (ow * 2) + 1]

                    # 2. Reset and Recompute Sensory Inputs (physics_engine.py)
                    inputs.fill(0.0)
                    # Inject 64-channel retinotopic stream from Visual Partition
                    for v_i in range(min(MAX_AXON_VIS, num_neurons)):
                        inputs[v_i] += axon_vis_delayed[v_i]
                    
                    # Food Olfactory
                    if len(blueprint.food_sensor_nodes) > 0 and num_foods > 0:
                        calculate_olfactory_signals(
                            w_x, w_y, w_angle, blueprint.head_radius,
                            foods_x, foods_y, np.ones(num_foods, dtype=np.bool_),
                            blueprint.food_sensor_nodes, blueprint.food_sensor_angles, blueprint.food_sensor_radii,
                            300.0, inputs
                        )

                    # Bird Olfactory
                    if len(blueprint.bird_sensor_nodes) > 0 and num_birds > 0:
                        calculate_olfactory_signals(
                            w_x, w_y, w_angle, blueprint.head_radius,
                            birds_x, birds_y, np.ones(num_birds, dtype=np.bool_),
                            blueprint.bird_sensor_nodes, blueprint.bird_sensor_angles, blueprint.bird_sensor_radii,
                            300.0, inputs
                        )

                    # Conspecifics Olfactory
                    if hasattr(blueprint, 'bots_sensor_nodes') and len(blueprint.bots_sensor_nodes) > 0 and num_other_worms > 0:
                        calculate_olfactory_signals(
                            w_x, w_y, w_angle, blueprint.head_radius,
                            other_worms_x, other_worms_y, np.ones(num_other_worms, dtype=np.bool_),
                            blueprint.bots_sensor_nodes, blueprint.bots_sensor_angles, blueprint.bots_sensor_radii,
                            300.0, inputs
                        )

                    # Thermal Receptors
                    calculate_thermal_sensors(
                        ambient_temp, inputs,
                        blueprint.hot_sensor_indices, blueprint.cold_sensor_indices
                    )
                    # Inject 64-channel retinotopic stream from Visual Partition
                    for v_i in range(min(MAX_AXON_VIS, num_neurons)):
                        inputs[v_i] += axon_vis_delayed[v_i]
                    
                    # Photoreceptor Vector
                    dx = sun_x - w_x
                    dy = sun_y - w_y
                    dist_to_sun = math.sqrt(dx * dx + dy * dy)
                    light_power = max(0.0, 1.0 - (dist_to_sun / 600.0)) * sun_intensity
                    if light_power > 0.0:
                        ang_to_sun = math.atan2(dy, dx)
                        rel_ang = (ang_to_sun - w_angle + math.pi) % (2.0 * math.pi) - math.pi
                        if blueprint.idx_eye_l >= 0:
                            inputs[blueprint.idx_eye_l] = light_power * max(0.0, math.cos(rel_ang - (math.pi / 4.0)))
                        if blueprint.idx_eye_r >= 0:
                            inputs[blueprint.idx_eye_r] = light_power * max(0.0, math.cos(rel_ang + (math.pi / 4.0)))

                    # Tactile and Nociceptive Afferents
                    if blueprint.idx_touch_l >= 0: inputs[blueprint.idx_touch_l] = 1.0 if touch_l_b else 0.0
                    if blueprint.idx_touch_r >= 0: inputs[blueprint.idx_touch_r] = 1.0 if touch_r_b else 0.0
                    if blueprint.idx_pain_l >= 0: inputs[blueprint.idx_pain_l] = 1.0 if pain_l_b else 0.0
                    if blueprint.idx_pain_r >= 0: inputs[blueprint.idx_pain_r] = 1.0 if pain_r_b else 0.0
                    if blueprint.idx_pain_int >= 0: inputs[blueprint.idx_pain_int] = 1.0 if bird_attacking_b else 0.0

                    # Ascending Spinothalamic Tract (Bifurcated Nociceptive Routing Branch 2: Amygdala Trauma Encoding)
                    spinothalamic_pain = max(
                        inputs[blueprint.idx_pain_int] if blueprint.idx_pain_int >= 0 else 0.0,
                        inputs[blueprint.idx_pain_l] if blueprint.idx_pain_l >= 0 else 0.0,
                        inputs[blueprint.idx_pain_r] if blueprint.idx_pain_r >= 0 else 0.0
                    )
                    if spinothalamic_pain > 0.0:
                        if blueprint.idx_amygdala_cea >= 0:
                            inputs[blueprint.idx_amygdala_cea] = max(inputs[blueprint.idx_amygdala_cea], spinothalamic_pain)
                        if blueprint.idx_amygdala_bla >= 0:
                            inputs[blueprint.idx_amygdala_bla] = min(1.0, inputs[blueprint.idx_amygdala_bla] + 0.5 * spinothalamic_pain)

                    # Interoception
                    stomach_ratio = max(0.0, min(1.0, stomach[0] / blueprint.max_stomach))
                    if blueprint.idx_hunger_hypothalamus >= 0:
                        if stomach_ratio < 0.45:
                            inputs[blueprint.idx_hunger_hypothalamus] = min(1.0, (0.45 - stomach_ratio) / 0.30)
                        else:
                            inputs[blueprint.idx_hunger_hypothalamus] = 0.0
                    if blueprint.idx_sated >= 0:
                        if stomach_ratio > 0.50:
                            inputs[blueprint.idx_sated] = min(1.0, (stomach_ratio - 0.50) / 0.35)
                        else:
                            inputs[blueprint.idx_sated] = 0.0
                    if hasattr(blueprint, 'idx_stomach_cramp') and blueprint.idx_stomach_cramp >= 0:
                        if stomach_ratio < 0.10:
                            inputs[blueprint.idx_stomach_cramp] = min(1.0, (0.10 - stomach_ratio) / 0.08)
                        else:
                            inputs[blueprint.idx_stomach_cramp] = 0.0

                    # Dopamine surge upon feeding
                    if meal_triggered_b or (stomach[0] > previous_stomach):
                        if satiety_cck is not None:
                            satiety_cck[0] = min(1.0, satiety_cck[0] + 0.35)
                        orexin_level = max(0.0, min(1.0, (satiety_ghrelin[0] * 0.65) + ((1.0 - satiety_leptin[0]) * 0.35)))
                        desperation_mult = 1.0 + (orexin_level * 2.0)
                        dopamine[:] += ((3.0 / num_domains) * desperation_mult)
                    previous_stomach = stomach[0]

                    # 3. ROUTER A: 6 Sub-frame Fast Integration Steps (brain_step)
                    accumulated_intents.fill(0.0)

                    for _ in range(6):
                        frames_lived += 1

                        if worm_cpg > 0 and hasattr(blueprint, 'idx_cpg_pacemaker') and blueprint.idx_cpg_pacemaker >= 0:
                            inputs[blueprint.idx_cpg_pacemaker] = math.sin(frames_lived * (2.0 * math.pi / float(worm_cpg)))

                        brain_step(
                            False, frames_lived,
                            activations, weights, inputs, neuron_health,
                            calcium, vesicles, traces, node_traces,
                            astrocyte_gaba, ambient_gaba, dopamine, serotonin, norepinephrine, acetylcholine, melatonin,
                            stomach, blueprint.max_stomach,
                            allowed_node_mask, resurrected_nodes, resurrected_domains, coma_counter,
                            refractory_timers, node_to_domain,
                            signals, blueprint.node_signs,
                            adenosine_pool, metabolic_waste,
                            neuron_fatigue, synaptic_tags,
                            csr_indices, csr_indptr, csc_indices, csc_indptr,
                            blueprint.neuron_type, blueprint.distance_buffer, blueprint.r_max, blueprint.node_biophysics_type,
                            vesicular_zinc,
                            sac_ach, sac_gaba,
                            neurogenesis_events,
                            num_neurons, blueprint.max_astrocyte_gaba, blueprint.gaba_recovery_rate,
                            blueprint.gaba_atp_tax, blueprint.calcium_spike, blueprint.calcium_decay,
                            blueprint.vesicle_depletion_rate, blueprint.vesicle_recovery_rate,
                            num_domains, blueprint.trace_decay, p_decay_rate,
                            blueprint.flat_domains, blueprint.domain_offsets, blueprint.max_vesicle_pool,
                            physio_dna,
                            blueprint.flat_anatomy_mask, flat_tier_mask,
                            blueprint.protected_nodes_mask, blueprint.neuro_domains_mask,
                            blueprint.idx_hunger_hypothalamus, blueprint.idx_amygdala_bla, blueprint.idx_amygdala_cea, blueprint.idx_sated,
                            blueprint.idx_eye_l, blueprint.idx_eye_r,
                            vlpo_state, blueprint.idx_pain_l, blueprint.idx_pain_r, blueprint.idx_pain_int,
                            blueprint.motor_domain_mask,
                            blueprint.coma_threshold, blueprint.seizure_threshold, blueprint.toxic_threshold, blueprint.sleep_threshold,
                            circadian_phase, blueprint.idx_scn, blueprint.hot_sensor_indices, blueprint.cold_sensor_indices,
                            rem_ach, satiety_cck, satiety_leptin, satiety_ghrelin, a1_receptors, blueprint.fear_domains_mask,
                            nitric_oxide,
                            getattr(blueprint, 'idx_stomach_cramp', -1),
                            getattr(blueprint, 'visual_domains_mask', None),
                            getattr(blueprint, 'abgc_domains_mask', None),
                            getattr(blueprint, 'dg_domains_mask', None)
                        )

                        # Accumulate neuromuscular Ca2+ twitch-tetanus contractile tension across sub-steps with serotonin motor damping
                        for m_i, node_id in enumerate(blueprint.motor_nodes):
                            if vlpo_state[0] == 0 and allowed_node_mask[node_id] and neuron_health[node_id] > 0.0:
                                twitch_onset = (0.65 if refractory_timers[node_id] == 0.0 else 0.22) * activations[node_id]
                                m_tension = min(1.0, max(calcium[node_id] / 0.90, twitch_onset))
                            else:
                                m_tension = 0.0
                            damping = max(0.0, 1.0 - (serotonin[node_to_domain[node_id]] * 0.5))
                            accumulated_intents[m_i] += m_tension * damping

                    # 3B. CULMINATION OF STAGE 1: THE HARROWING (ASTROCYTE SYNAPTIC PRUNING AUDIT)
                    if frames_lived >= 150 and not getattr(args, '_harrowed', False):
                        args._harrowed = True
                        harrow_pruned, harrow_surv = apply_the_harrowing(
                            num_neurons, weights, synaptic_tags, node_traces, blueprint.protected_nodes_mask
                        )
                        if harrow_pruned > 0:
                            compile_sparse_matrices_numba(weights, num_neurons, csr_indices, csr_indptr, csc_indices, csc_indptr)
                            print(f"✂️ The Harrowing (Frame {frames_lived}): Pruned {harrow_pruned} uncoordinated synapses ({harrow_surv} surviving).")

                    # 4. ROUTER B: Astrocytic Metabolic Diffusion (syncytium_step)
                    for d in range(num_domains):
                        d_nodes = blueprint.astrocyte_domains[d] if d < len(blueprint.astrocyte_domains) else []
                        if len(d_nodes) > 0:
                            domain_calcium[d] = float(np.mean(calcium[d_nodes]))

                    syncytium_step(
                        num_domains, blueprint.syncytium_adjacency,
                        dopamine, serotonin, norepinephrine, acetylcholine,
                        ambient_gaba, adenosine_pool,
                        stomach, blueprint.max_stomach, vlpo_state,
                        6,
                        domain_calcium, blueprint.seizure_threshold,
                        domain_potassium, domain_lactate, domain_ip3
                    )

                    # 5. Export Activations & Interoception to Axon Ring Buffer
                    local_axon_cog.fill(0.0)

                    # Channels 0-31: Hidden neuron activations
                    for i in range(min(32, num_neurons)):
                        local_axon_cog[i] = activations[i]

                    # Channels 32-47: Averaged motor activations across the 6 sub-frames
                    for m_i in range(num_motors):
                        if 32 + m_i < MAX_AXON_COG:
                            local_axon_cog[32 + m_i] = accumulated_intents[m_i] / 6.0

                    # Channels 48-55: Interoception & Sleep telemetry
                    local_axon_cog[48] = float(vlpo_state[0])
                    local_axon_cog[49] = np.mean(dopamine)
                    local_axon_cog[50] = np.mean(serotonin)
                    local_axon_cog[51] = np.mean(calcium)

                    # Zero-copy write to Cognitive Axonal Ring Buffer
                    shm_ctx.axon_cog_ring[slot][:] = local_axon_cog[:]

                    if current_tick % 25 == 0:
                        active_count = np.count_nonzero(activations > 0.05)
                        avg_ca = np.mean(calcium)
                        avg_ves = np.mean(vesicles)
                        m_activations = [f"{local_axon_cog[32 + m]:.2f}" for m in range(min(num_motors, 5))]
                        print(
                            f"   [Cognitive #{args.id}] Tick {current_tick:04d} | "
                            f"Active Nodes: {active_count:02d}/{num_neurons} | "
                            f"Ca2+: {avg_ca:.3f} | Vesicles: {avg_ves:.2f} | "
                            f"Motors: [{', '.join(m_activations)}] | "
                            f"DA: {np.mean(dopamine):.3f} | 5HT: {np.mean(serotonin):.3f}"
                        )

            time.sleep(0.002)

    except KeyboardInterrupt:
        print("\n🛑 Cognitive Core shutting down...")
    finally:
        shm_ctx.close()

if __name__ == "__main__":
    run_cognitive_core()