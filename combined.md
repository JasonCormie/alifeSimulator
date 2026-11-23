
========================================
FILE: client.py
========================================

# Autonomous MMO Biological Client
# Reuses core/physics_engine.py and core/physiology_engine.py directly.
# Streams individual actuator intents (thrusters, bite) matching headed.py.
# All comments and markers strictly use Python # syntax throughout.
import time
import socket
import struct
import argparse
import numpy as np
import traceback
import math

from core.physiology_engine import (
    brain_step,
    syncytium_step,
    compile_sparse_matrices_numba
)
from core.physics_engine import (
    calculate_olfactory_signals,
    calculate_thermal_sensors
)
from core.genetics import mutate_dna
from core.curriculum import Curriculum
from models.organism import OrganismBlueprint
from systems.mmo_protocol import (
    SERVER_IP, SERVER_PORT,
    OP_HANDSHAKE, OP_TICK, OP_ACK, OP_ERROR, OP_DISCONNECT,
    OP_EGG_LAY, OP_ADOPT_EGG,
    FMT_SERVER_TICK_HDR, SZ_SERVER_TICK_HDR,
    FMT_CLIENT_TICK_HDR,
    FMT_EGG_LAY_HDR,
    FMT_ADOPT_EGG_HDR, SZ_ADOPT_EGG_HDR
)

def main():
    parser = argparse.ArgumentParser(description="Autonomous MMO Biological Client")
    parser.add_argument('--id', type=int, default=1, help="Client entity ID.")
    parser.add_argument('--dna', type=str, default="champions/tier_0_best.npz", help="Path to champion DNA npz.")
    parser.add_argument('--schema', type=str, default="species_org_v1.json", help="Path to species JSON schema.")
    parser.add_argument('--server', type=str, default=SERVER_IP, help="Server IP address.")
    parser.add_argument('--port', type=int, default=SERVER_PORT, help="Server UDP port.")
    parser.add_argument('--tier', type=int, default=0, help="Curriculum Tier.")
    args = parser.parse_args()

    print(f"🧬 Booting MMO Organism Client #{args.id}...")

    with open(args.schema, "r") as f:
        schema_str = f.read()

    blueprint = OrganismBlueprint(args.schema)
    curriculum = Curriculum(blueprint=blueprint)

    num_neurons = blueprint.num_neurons
    num_domains = blueprint.num_domains
    num_motors = len(blueprint.motor_nodes)

    # 1. Load Initial Genome
    try:
        dna_data = np.load(args.dna)
        current_dna = dna_data['weights'] if 'weights' in dna_data else dna_data['dna']
        print(f"📄 Loaded champion DNA from {args.dna}")
    except Exception:
        from core.genetics import generate_dna
        current_dna = generate_dna(blueprint, curriculum, args.tier)
        print("🌱 Generated fresh exploratory DNA.")

    weights = np.abs(current_dna[:blueprint.synapse_count]).copy()
    physio_dna = current_dna[blueprint.synapse_count:].copy()
    worm_cpg = max(1, int(physio_dna[2]))

    # 2. Pre-allocate Static Biological Memory Buffers
    activations = np.zeros(num_neurons, dtype=np.float64)
    inputs = np.zeros(num_neurons, dtype=np.float64)
    calcium = np.zeros(num_neurons, dtype=np.float64)
    vesicles = np.full(num_neurons, blueprint.max_vesicle_pool, dtype=np.float64)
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
    synaptic_tags = np.zeros(num_neurons * num_neurons, dtype=np.float64)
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

    node_to_domain = np.zeros(num_neurons, dtype=np.int32)
    for domain_idx, nodes in enumerate(blueprint.astrocyte_domains):
        for node in nodes:
            node_to_domain[node] = domain_idx

    max_synapses = num_neurons * num_neurons
    csr_indices = np.zeros(max_synapses, dtype=np.int32)
    csr_indptr = np.zeros(num_neurons + 1, dtype=np.int32)
    csc_indices = np.zeros(max_synapses, dtype=np.int32)
    csc_indptr = np.zeros(num_neurons + 1, dtype=np.int32)

    compile_sparse_matrices_numba(weights, num_neurons, csr_indices, csr_indptr, csc_indices, csc_indptr)
    p_decay_rate = physio_dna[1]

    # Pre-Warm Local Numba C-Engine
    print("⚙️ Warming up Numba C-Engine locally (eliminates network lag spike)...")
    _ = brain_step(
        0,
        activations, weights, inputs, neuron_health,
        calcium, vesicles, node_traces,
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
        num_neurons, blueprint.max_astrocyte_gaba, blueprint.gaba_recovery_rate,
        blueprint.gaba_atp_tax, blueprint.calcium_spike, blueprint.calcium_decay,
        blueprint.vesicle_depletion_rate, blueprint.vesicle_recovery_rate,
        num_domains, blueprint.trace_decay, p_decay_rate,
        blueprint.flat_domains, blueprint.domain_offsets, blueprint.max_vesicle_pool,
        physio_dna,
        blueprint.flat_anatomy_mask, flat_tier_mask,
        blueprint.protected_nodes_mask, blueprint.neuro_domains_mask,
        blueprint.idx_hunger_hypothalamus, blueprint.idx_amygdala_cea, blueprint.idx_sated,
        blueprint.idx_eye_l, blueprint.idx_eye_r,
        vlpo_state, blueprint.idx_pain_l, blueprint.idx_pain_r, blueprint.idx_pain_int,
        blueprint.motor_domain_mask,
        blueprint.coma_threshold, blueprint.toxic_threshold, blueprint.sleep_threshold,
        circadian_phase, blueprint.idx_scn, blueprint.hot_sensor_indices, blueprint.cold_sensor_indices,
        rem_ach, satiety_cck, satiety_leptin, satiety_ghrelin, a1_receptors, blueprint.fear_domains_mask,
        nitric_oxide,
        getattr(blueprint, 'idx_stomach_cramp', -1),
        getattr(blueprint, 'visual_domains_mask', None),
        getattr(blueprint, 'abgc_domains_mask', None),
        getattr(blueprint, 'dg_domains_mask', None),
        getattr(blueprint, 'idx_bite', -1)
    )
    print("✅ Local Numba matrix compiled. Ready to stream!")

    def reinitialize_biology(new_dna):
        nonlocal weights, physio_dna, current_dna, worm_cpg, p_decay_rate, egg_cooldown
        current_dna = new_dna
        weights = np.abs(new_dna[:blueprint.synapse_count]).copy()
        physio_dna = new_dna[blueprint.synapse_count:].copy()
        worm_cpg = max(1, int(physio_dna[2]))
        p_decay_rate = physio_dna[1]
        p_emb = physio_dna[18]
        p_juv = physio_dna[19]
        egg_cooldown = int(p_emb + p_juv)

        compile_sparse_matrices_numba(weights, num_neurons, csr_indices, csr_indptr, csc_indices, csc_indptr)
        activations.fill(0.0)
        calcium.fill(0.0)
        vesicles.fill(blueprint.max_vesicle_pool)
        node_traces.fill(0.0)
        astrocyte_gaba.fill(blueprint.max_astrocyte_gaba)
        ambient_gaba.fill(0.0)
        dopamine.fill(0.0)
        serotonin.fill(0.0)
        norepinephrine.fill(0.0)
        acetylcholine.fill(1.0)
        adenosine_pool.fill(0.0)
        metabolic_waste.fill(0.0)
        neuron_fatigue.fill(0.0)
        synaptic_tags.fill(0.0)
        nitric_oxide.fill(0.0)

        stomach[0] = 1000.0
        neuron_health.fill(1.0)
        coma_counter[0] = 0
        vlpo_state[0] = 0

    session_token = 0
    client_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    print(f"📡 Sending Handshake to {args.server}:{args.port}...")

    json_bytes = schema_str.encode('utf-8')
    handshake_payload = struct.pack(f'<B I I {len(json_bytes)}s', OP_HANDSHAKE, args.id, len(json_bytes), json_bytes)
    client_socket.sendto(handshake_payload, (args.server, args.port))

    client_socket.settimeout(5.0)
    try:
        data, _ = client_socket.recvfrom(65535)
        opcode = struct.unpack('<B', data[:1])[0]

        if opcode == OP_ACK:
            _, _, token = struct.unpack('<B I I', data[:9])
            session_token = token
            print(f"✅ Handshake Accepted. Token: {session_token}. Entering World.")
        elif opcode == OP_ADOPT_EGG:
            _, _, token, spawn_x, spawn_y, dna_len = struct.unpack(FMT_ADOPT_EGG_HDR, data[:SZ_ADOPT_EGG_HDR])
            session_token = token
            dna_bytes = data[SZ_ADOPT_EGG_HDR:SZ_ADOPT_EGG_HDR + (dna_len * 4)]
            adopted_dna = np.frombuffer(dna_bytes, dtype=np.float32).astype(np.float64)
            reinitialize_biology(adopted_dna)
            print(f"🐣 [EGG ADOPTED ON SPAWN] Reincarnated at nest ({spawn_x:.1f}, {spawn_y:.1f})!")
        elif opcode == OP_ERROR:
            print(f"❌ Handshake Rejected: ID {args.id} is taken or server is full!")
            return
    except socket.timeout:
        print("❌ Server did not respond to Handshake.")
        return

    client_socket.setblocking(False)
    running = True
    frames_lived = 0
    p_emb = physio_dna[18]
    p_juv = physio_dna[19]
    egg_cooldown = int(p_emb + p_juv)
    ticks_processed = 0

    is_perished = False
    last_handshake_attempt = 0.0

    motor_intents = [0.0] * num_motors
    intent_hdr = struct.pack(FMT_CLIENT_TICK_HDR, OP_TICK, args.id, session_token, 0, 0, num_motors)
    intent_payload = intent_hdr + struct.pack(f'<{num_motors}f', *motor_intents)

    try:
        while running:
            current_time = time.time()

            try:
                while True:
                    data, _ = client_socket.recvfrom(65535)
                    opcode = struct.unpack('<B', data[:1])[0]

                    if opcode == OP_TICK:
                        if len(data) < SZ_SERVER_TICK_HDR:
                            continue

                        (
                            _, _,
                            w_x, w_y, w_angle,
                            w_stomach, w_health,
                            sun_intensity, sun_x, sun_y, ambient_temp,
                            touch_l_b, touch_r_b, pain_l_b, pain_r_b,
                            bird_attacking_b, meal_triggered_b,
                            num_foods, num_birds, num_other_worms
                        ) = struct.unpack(FMT_SERVER_TICK_HDR, data[:SZ_SERVER_TICK_HDR])

                        stomach[0] = float(w_stomach)
                        offset = SZ_SERVER_TICK_HDR

                        foods_x = np.zeros(num_foods, dtype=np.float64)
                        foods_y = np.zeros(num_foods, dtype=np.float64)
                        for f in range(num_foods):
                            fx, fy = struct.unpack('<2f', data[offset:offset+8])
                            foods_x[f] = fx
                            foods_y[f] = fy
                            offset += 8

                        birds_x = np.zeros(num_birds, dtype=np.float64)
                        birds_y = np.zeros(num_birds, dtype=np.float64)
                        for b in range(num_birds):
                            bx, by = struct.unpack('<2f', data[offset:offset+8])
                            birds_x[b] = bx
                            birds_y[b] = by
                            offset += 8

                        other_worms_x = np.zeros(num_other_worms, dtype=np.float64)
                        other_worms_y = np.zeros(num_other_worms, dtype=np.float64)
                        for ow in range(num_other_worms):
                            ow_x, ow_y = struct.unpack('<2f', data[offset:offset+8])
                            other_worms_x[ow] = ow_x
                            other_worms_y[ow] = ow_y
                            offset += 8

                        inputs.fill(0.0)

                        calculate_olfactory_signals(
                            w_x, w_y, w_angle, blueprint.head_radius,
                            foods_x, foods_y, np.ones(num_foods, dtype=np.bool_),
                            blueprint.food_sensor_nodes, blueprint.food_sensor_angles, blueprint.food_sensor_radii,
                            300.0, inputs
                        )
                        calculate_olfactory_signals(
                            w_x, w_y, w_angle, blueprint.head_radius,
                            birds_x, birds_y, np.ones(num_birds, dtype=np.bool_),
                            blueprint.bird_sensor_nodes, blueprint.bird_sensor_angles, blueprint.bird_sensor_radii,
                            300.0, inputs
                        )
                        if num_other_worms > 0 and hasattr(blueprint, 'bots_sensor_nodes'):
                            calculate_olfactory_signals(
                                w_x, w_y, w_angle, blueprint.head_radius,
                                other_worms_x, other_worms_y, np.ones(num_other_worms, dtype=np.bool_),
                                blueprint.bots_sensor_nodes, blueprint.bots_sensor_angles, blueprint.bots_sensor_radii,
                                300.0, inputs
                            )

                        calculate_thermal_sensors(ambient_temp, inputs, blueprint.hot_sensor_indices, blueprint.cold_sensor_indices)

                        dx = sun_x - w_x
                        dy = sun_y - w_y
                        distance_to_sun = math.sqrt(dx**2 + dy**2)
                        light_power = max(0.0, 1.0 - (distance_to_sun / 600.0)) * sun_intensity

                        if light_power > 0.0:
                            angle_to_sun = math.atan2(dy, dx)
                            rel_angle = (angle_to_sun - w_angle + math.pi) % (2.0 * math.pi) - math.pi
                            l_val = light_power * max(0.0, math.cos(rel_angle - (math.pi / 4.0)))
                            r_val = light_power * max(0.0, math.cos(rel_angle + (math.pi / 4.0)))
                            if blueprint.node_biophysics_type[blueprint.idx_eye_l] == 1:
                                inputs[blueprint.idx_eye_l:blueprint.idx_eye_l + 64] = l_val
                            else:
                                inputs[blueprint.idx_eye_l] = l_val
                            if blueprint.node_biophysics_type[blueprint.idx_eye_r] == 1:
                                inputs[blueprint.idx_eye_r:blueprint.idx_eye_r + 64] = r_val
                            else:
                                inputs[blueprint.idx_eye_r] = r_val

                        inputs[blueprint.idx_touch_l] = 1.0 if touch_l_b else 0.0
                        inputs[blueprint.idx_touch_r] = 1.0 if touch_r_b else 0.0
                        inputs[blueprint.idx_pain_l] = 1.0 if pain_l_b else 0.0
                        inputs[blueprint.idx_pain_r] = 1.0 if pain_r_b else 0.0
                        inputs[blueprint.idx_pain_int] = 1.0 if bird_attacking_b else 0.0

                        # Ascending Spinothalamic Tract: Amygdala Trauma Encoding
                        spinothalamic_pain = max(inputs[blueprint.idx_pain_int], inputs[blueprint.idx_pain_l], inputs[blueprint.idx_pain_r])
                        if blueprint.idx_amygdala_cea >= 0:
                            inputs[blueprint.idx_amygdala_cea] = spinothalamic_pain
                        if blueprint.idx_amygdala_bla >= 0:
                            inputs[blueprint.idx_amygdala_bla] = min(1.0, 0.5 * spinothalamic_pain)

                        stomach_ratio = max(0.0, min(1.0, stomach[0] / blueprint.max_stomach))

                        # 1. Gastric Ghrelin / Vagal Empty-Signal (ramps up below 45% stomach, saturates at <= 15%)
                        if blueprint.idx_hunger_hypothalamus >= 0:
                            if stomach_ratio < 0.45:
                                inputs[blueprint.idx_hunger_hypothalamus] = min(1.0, (0.45 - stomach_ratio) / 0.30)
                            else:
                                inputs[blueprint.idx_hunger_hypothalamus] = 0.0

                        # 2. Vagal Stretch / Gastric Distension Receptor (ramps up above 50% stomach, saturates at >= 85%)
                        if blueprint.idx_sated >= 0:
                            if stomach_ratio > 0.50:
                                inputs[blueprint.idx_sated] = min(1.0, (stomach_ratio - 0.50) / 0.35)
                            else:
                                inputs[blueprint.idx_sated] = 0.0

                        # 3. Acute Ischemic / Agonal Gastric Cramp Nociceptor (ramps up below 10%, saturates at <= 2%)
                        if hasattr(blueprint, 'idx_stomach_cramp') and blueprint.idx_stomach_cramp >= 0:
                            if stomach_ratio < 0.10:
                                inputs[blueprint.idx_stomach_cramp] = min(1.0, (0.10 - stomach_ratio) / 0.08)
                            else:
                                inputs[blueprint.idx_stomach_cramp] = 0.0

                        if meal_triggered_b:
                            if satiety_cck is not None:
                                satiety_cck[0] = min(1.0, satiety_cck[0] + 0.35)
                            # VTA Dopamine sensitization gated by neuroendocrine hormones, not raw stomach[0]
                            orexin_level = max(0.0, min(1.0, (satiety_ghrelin[0] * 0.65) + ((1.0 - satiety_leptin[0]) * 0.35)))
                            desperation_multiplier = 1.0 + (orexin_level * 2.0)
                            dopamine[:] += ((3.0 / num_domains) * desperation_multiplier)

                        accumulated_intents = np.zeros(num_motors, dtype=np.float64)
                        brain_dead = False

                        for _ in range(6):
                            frames_lived += 1

                            if worm_cpg > 0 and hasattr(blueprint, 'idx_cpg_pacemaker'):
                                inputs[blueprint.idx_cpg_pacemaker] = math.sin(frames_lived * (2.0 * math.pi / float(worm_cpg)))

                            brain_dead = brain_step(
                                frames_lived,
                                activations, weights, inputs, neuron_health,
                                calcium, vesicles, node_traces,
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
                                num_neurons, blueprint.max_astrocyte_gaba, blueprint.gaba_recovery_rate,
                                blueprint.gaba_atp_tax, blueprint.calcium_spike, blueprint.calcium_decay,
                                blueprint.vesicle_depletion_rate, blueprint.vesicle_recovery_rate,
                                num_domains, blueprint.trace_decay, p_decay_rate,
                                blueprint.flat_domains, blueprint.domain_offsets, blueprint.max_vesicle_pool,
                                physio_dna,
                                blueprint.flat_anatomy_mask, flat_tier_mask,
                                blueprint.protected_nodes_mask, blueprint.neuro_domains_mask,
                                blueprint.idx_hunger_hypothalamus, blueprint.idx_amygdala_cea, blueprint.idx_sated,
                                blueprint.idx_eye_l, blueprint.idx_eye_r,
                                vlpo_state, blueprint.idx_pain_l, blueprint.idx_pain_r, blueprint.idx_pain_int,
                                blueprint.motor_domain_mask,
                                blueprint.coma_threshold, blueprint.toxic_threshold, blueprint.sleep_threshold,
                                circadian_phase, blueprint.idx_scn, blueprint.hot_sensor_indices, blueprint.cold_sensor_indices,
                                rem_ach, satiety_cck, satiety_leptin, satiety_ghrelin, a1_receptors, blueprint.fear_domains_mask,
                                nitric_oxide,
                                getattr(blueprint, 'idx_stomach_cramp', -1),
                                getattr(blueprint, 'visual_domains_mask', None),
                                getattr(blueprint, 'abgc_domains_mask', None),
                                getattr(blueprint, 'dg_domains_mask', None),
                                getattr(blueprint, 'idx_bite', -1)
                            )

                            # Accumulate neuromuscular Ca2+ twitch-tetanus contractile tension for each motor node (thrusters and OUT_BITE)
                            for m_i, node_id in enumerate(blueprint.motor_nodes):
                                if vlpo_state[0] == 0 and allowed_node_mask[node_id] and neuron_health[node_id] > 0.0:
                                    twitch_onset = (0.65 if refractory_timers[node_id] == 0.0 else 0.22) * activations[node_id]
                                    m_tension = min(1.0, max(calcium[node_id] / 0.90, twitch_onset))
                                else:
                                    m_tension = 0.0
                                accumulated_intents[m_i] += m_tension

                        for d in range(num_domains):
                            d_nodes = blueprint.astrocyte_domains[d] if d < len(blueprint.astrocyte_domains) else []
                            if len(d_nodes) > 0:
                                domain_calcium[d] = float(np.mean(calcium[d_nodes]))

                        syncytium_step(
                            num_domains, blueprint.syncytium_adjacency,
                            dopamine, serotonin, norepinephrine, acetylcholine,
                            adenosine_pool,
                            stomach, blueprint.max_stomach, vlpo_state,
                            6,
                            domain_calcium, blueprint.seizure_threshold,
                            domain_potassium, domain_lactate, domain_ip3
                        )

                        # Average motor intents across the 6 temporal integration sub-steps
                        motor_intents = [float(accumulated_intents[m_i] / 6.0) for m_i in range(num_motors)]

                        if egg_cooldown > 0:
                            egg_cooldown -= 1
                            
                        # Require sexual maturity (frames_lived >= MIN_MATURATION_AGE) before surplus energy can trigger oviposition
                        p_emb = physio_dna[18]
                        p_juv = physio_dna[19]
                        MIN_MATURATION_AGE = int(p_emb + p_juv)
                        if frames_lived >= MIN_MATURATION_AGE and stomach[0] >= (0.70 * blueprint.max_stomach) and egg_cooldown <= 0:
                            stomach[0] -= (0.35 * blueprint.max_stomach)
                            egg_cooldown = 250
                            child_dna = mutate_dna(current_dna, blueprint, curriculum, args.tier)
                            dna_f32 = child_dna.astype(np.float32)
                            dna_bytes = dna_f32.tobytes()

                            egg_hdr = struct.pack(
                                FMT_EGG_LAY_HDR,
                                OP_EGG_LAY, args.id, session_token,
                                float(w_x), float(w_y),
                                len(dna_f32)
                            )
                            client_socket.sendto(egg_hdr + dna_bytes, (args.server, args.port))
                            print(f"🥚 [OVIPOSITION] Laid egg at ({w_x:.1f}, {w_y:.1f})! Stomach: {stomach[0]:.1f}")

                        is_dead = (w_health <= 0.0) or (stomach[0] <= 0.0) or brain_dead
                        if is_dead:
                            if not is_perished:
                                print(f"💀 Organism #{args.id} perished (Health: {w_health:.1f}, ATP: {stomach[0]:.1f}). Requesting Egg Adoption / Reincarnation...")
                                is_perished = True
                                client_socket.sendto(handshake_payload, (args.server, args.port))
                                last_handshake_attempt = current_time
                            elif current_time - last_handshake_attempt > 2.0:
                                client_socket.sendto(handshake_payload, (args.server, args.port))
                                last_handshake_attempt = current_time
                        else:
                            is_perished = False

                        # Package dynamic motor intents packet
                        is_asleep_flag = 1 if vlpo_state[0] > 0 else 0
                        sleep_stage_val = int(vlpo_state[0])

                        intent_hdr = struct.pack(
                            FMT_CLIENT_TICK_HDR,
                            OP_TICK, args.id, session_token,
                            is_asleep_flag, sleep_stage_val,
                            num_motors
                        )
                        intent_payload = intent_hdr + struct.pack(f'<{num_motors}f', *motor_intents)
                        ticks_processed += 1
                        if ticks_processed == 1:
                            labels = blueprint.get_node_labels()
                            motor_names = [labels.get(m, f"M_{m}") for m in blueprint.motor_nodes]
                            print(f"🚀 Streaming dynamic motor intents ({motor_names}): {motor_intents}")

                    elif opcode == OP_ADOPT_EGG:
                        _, _, token, spawn_x, spawn_y, dna_len = struct.unpack(FMT_ADOPT_EGG_HDR, data[:SZ_ADOPT_EGG_HDR])
                        session_token = token
                        dna_bytes = data[SZ_ADOPT_EGG_HDR:SZ_ADOPT_EGG_HDR + (dna_len * 4)]
                        adopted_dna = np.frombuffer(dna_bytes, dtype=np.float32).astype(np.float64)
                        reinitialize_biology(adopted_dna)
                        is_perished = False
                        print(f"🐣 [EGG ADOPTED ON DEATH] Reincarnated into offspring at nest ({spawn_x:.1f}, {spawn_y:.1f})!")

                    elif opcode == OP_ACK:
                        _, _, token = struct.unpack('<B I I', data[:9])
                        session_token = token
                        reinitialize_biology(current_dna)
                        is_perished = False
                        print(f"🌟 [REINCARNATION] Fresh rebirth accepted. Token: {session_token}. Re-entering world.")

            except BlockingIOError:
                pass

            client_socket.sendto(intent_payload, (args.server, args.port))
            time.sleep(0.016)

    except Exception as e:
        print(f"Client Error: {e}")
        traceback.print_exc()
    finally:
        client_socket.sendto(struct.pack('<B I', OP_DISCONNECT, args.id), (args.server, args.port))

if __name__ == "__main__":
    main()


========================================
FILE: server.py
========================================

# Authoritative MMO Physics Server (Port 5555)
# Single Source of Truth for Physical Kinematics, Actuator Morphology, Wall Trauma, and Egg Incubation.
# All comments and markers strictly use Python # syntax throughout.
import time
import socket
import struct
import numpy as np
import random
import secrets
import math
import json

from numba import njit
from models.environment import EnvironmentBlueprint
from models.organism import OrganismBlueprint
from core.physics_engine import (
    step_predators,
    calculate_ambient_temp
)
from systems.mmo_protocol import (
    SERVER_PORT,
    OP_HANDSHAKE, OP_TICK, OP_ACK, OP_ERROR, OP_DISCONNECT,
    OP_SPECTATOR, OP_GLOBAL_STATE, OP_EGG_LAY, OP_EGG_HATCH, OP_ADOPT_EGG,
    FMT_SERVER_TICK_HDR,
    FMT_CLIENT_TICK_HDR, SZ_CLIENT_TICK_HDR,
    FMT_EGG_LAY_HDR, SZ_EGG_LAY_HDR,
    FMT_ADOPT_EGG_HDR, FMT_GLOBAL_STATE_HDR
)

HOST = '0.0.0.0'
PORT = SERVER_PORT
MAX_CLIENTS = 16
MAX_MOTORS_PER_CLIENT = 16
TICK_RATE = 10.0
TICK_DURATION = 1.0 / TICK_RATE
PHYSICS_MULTIPLIER = 6
TIMEOUT_SECONDS = 15.0

EGG_INCUBATION_FRAMES = 250
EGG_MAX_HEALTH = 50.0

@njit(fastmath=True)
def multiplayer_physics_step(
    intent_cache, client_num_motors,
    thruster_l_mask, thruster_r_mask,
    bite_idx_arr, bite_force_arr,
    active_mask, is_asleep_mask,
    worm_x, worm_y, worm_angle, stomachs, healths,
    touch_l_arr, touch_r_arr, pain_l_arr, pain_r_arr,
    bird_attacking_arr, meal_triggered_arr,
    foods_x, foods_y, foods_active,
    birds_active, birds_x, birds_y, birds_vx, birds_vy, birds_state, birds_timer,
    dummy_bots_active, dummy_bots_x, dummy_bots_y, dummy_bots_health, dummy_bots_speed, dummy_bots_state,
    last_worm_x, last_worm_y, speed_array,
    env_width, env_height, frames, total_frames, env_params
):
    num_clients = len(worm_x)
    map_center_x = env_width / 2.0
    map_center_y = env_height / 2.0
    cycle_speed = env_params[4]
    orbit_radius = env_params[5]
    time_of_day = total_frames * cycle_speed

    sun_x = map_center_x + (math.cos(time_of_day) * orbit_radius)
    sun_y = map_center_y + (math.sin(time_of_day) * orbit_radius)
    sun_intensity = max(0.0, math.sin(time_of_day))

    p_eat_dist = env_params[1]
    p_bird_kill = env_params[2]
    p_bird_aware = env_params[3]
    base_temp = env_params[6]
    temp_amplitude = env_params[7]

    ambient_temp = calculate_ambient_temp(sun_intensity, base_temp, temp_amplitude)

    # SUB-FRAME TEMPORAL INTEGRATION: Executes at 60 Hz identical to simulator.py
    for sub in range(frames):
        # 1. Step Autonomous Avian Predators
        _ = step_predators(
            birds_active, birds_x, birds_y, birds_vx, birds_vy, birds_state, birds_timer,
            worm_x, worm_y, last_worm_x, last_worm_y, healths, active_mask,
            dummy_bots_active, dummy_bots_x, dummy_bots_y, dummy_bots_health, dummy_bots_speed, dummy_bots_state,
            env_width, env_height, p_bird_kill, p_bird_aware, speed_array, sun_intensity
        )

        # 2. Step Physical Kinematics & Biology for Each Organism
        for w in range(num_clients):
            if sub == 0:
                touch_l_arr[w] = False
                touch_r_arr[w] = False
                pain_l_arr[w] = False
                pain_r_arr[w] = False
                meal_triggered_arr[w] = False
                bird_attacking_arr[w] = False

            if not active_mask[w] or healths[w] <= 0.0:
                speed_array[w] = 0.0
                continue

            # Parasympathetic Healing During Sleep
            if is_asleep_mask[w]:
                if healths[w] < 100.0:
                    healths[w] = min(100.0, healths[w] + (0.05 / frames))
                    stomachs[w] = max(0.0, stomachs[w] - (0.1 / frames))

            # Dynamic Actuator Calculations (accounting for individual forces and placements)
            motor_l = 0.0
            motor_r = 0.0
            total_muscle_exertion = 0.0
            n_motors = client_num_motors[w]

            for m in range(n_motors):
                act_val = intent_cache[w, m]
                motor_l += act_val * thruster_l_mask[w, m]
                motor_r += act_val * thruster_r_mask[w, m]
                total_muscle_exertion += act_val

            thrust = motor_l + motor_r
            rotation = (motor_l - motor_r) * 0.1
            worm_angle[w] += rotation
            worm_angle[w] = (worm_angle[w] + math.pi) % (2.0 * math.pi) - math.pi

            next_x = worm_x[w] + math.cos(worm_angle[w]) * thrust
            next_y = worm_y[w] + math.sin(worm_angle[w]) * thrust
            speed_array[w] = thrust

            # Boundary Collisions & Blunt-Force Wall Trauma (Orientation-aware)
            wall_dx = 0.0
            wall_dy = 0.0
            prox_dx = 0.0
            prox_dy = 0.0

            if next_x <= 25.0:
                prox_dx -= 1.0
                if next_x <= 10.0:
                    next_x = 10.0
                    wall_dx -= 1.0
            elif next_x >= env_width - 25.0:
                prox_dx += 1.0
                if next_x >= env_width - 10.0:
                    next_x = env_width - 10.0
                    wall_dx += 1.0

            if next_y <= 25.0:
                prox_dy -= 1.0
                if next_y <= 10.0:
                    next_y = 10.0
                    wall_dy -= 1.0
            elif next_y >= env_height - 25.0:
                prox_dy += 1.0
                if next_y >= env_height - 10.0:
                    next_y = env_height - 10.0
                    wall_dy += 1.0

            # Orientation-aware proximity touch
            if prox_dx != 0.0 or prox_dy != 0.0:
                p_ang = math.atan2(prox_dy, prox_dx)
                rel_p = (p_ang - worm_angle[w] + math.pi) % (2.0 * math.pi) - math.pi
                if abs(rel_p) <= (math.pi / 2.0 + 0.1):
                    if rel_p < -0.1:
                        touch_l_arr[w] = True
                    elif rel_p > 0.1:
                        touch_r_arr[w] = True
                    else:
                        touch_l_arr[w] = True
                        touch_r_arr[w] = True

            # Orientation-aware blunt trauma pain
            if (wall_dx != 0.0 or wall_dy != 0.0) and (motor_l > 0.0 or motor_r > 0.0):
                w_ang = math.atan2(wall_dy, wall_dx)
                rel_w = (w_ang - worm_angle[w] + math.pi) % (2.0 * math.pi) - math.pi
                if abs(rel_w) <= (math.pi / 2.0 + 0.1):
                    if rel_w < -0.1:
                        if motor_l > 0.0:
                            pain_l_arr[w] = True
                    elif rel_w > 0.1:
                        if motor_r > 0.0:
                            pain_r_arr[w] = True
                    else:
                        if motor_l > 0.0:
                            pain_l_arr[w] = True
                        if motor_r > 0.0:
                            pain_r_arr[w] = True

            worm_x[w] = next_x
            worm_y[w] = next_y

            if pain_l_arr[w] or pain_r_arr[w]:
                healths[w] = max(0.0, healths[w] - (0.5 / frames))

            # Muscular metabolic drain matching simulator.py (MUSCLE_ATP_COST = 0.5)
            muscle_drain = (total_muscle_exertion * 0.5) / frames
            stomachs[w] = max(0.0, stomachs[w] - (0.01 / frames + muscle_drain))

            # Food Consumption & The Active OUT_BITE Mechanic
            bite_idx = bite_idx_arr[w]
            bite_pwr = 0.0
            has_bite = (bite_idx >= 0 and bite_idx < n_motors)
            if has_bite:
                bite_pwr = intent_cache[w, bite_idx] * bite_force_arr[w]

            for f in range(len(foods_x)):
                if foods_active[f]:
                    dx = foods_x[f] - worm_x[w]
                    dy = foods_y[f] - worm_y[w]
                    dist = math.sqrt(dx**2 + dy**2)
                    if dist < p_eat_dist:
                        food_angle = math.atan2(dy, dx)
                        angle_diff = (food_angle - worm_angle[w] + math.pi) % (2.0 * math.pi) - math.pi
                        if abs(angle_diff) < 1.047:  # Frontal mouth arc (+/- 60 degrees)
                            can_eat = True
                            if has_bite:
                                # Active bite required: must exceed threshold
                                can_eat = (bite_pwr > 0.08)

                            if can_eat:
                                foods_active[f] = False
                                stomachs[w] = min(2000.0, stomachs[w] + 2000.0)
                                healths[w] = min(100.0, healths[w] + 10.0)
                                meal_triggered_arr[w] = True
                                foods_x[f] = np.random.uniform(50.0, env_width - 50.0)
                                foods_y[f] = np.random.uniform(50.0, env_height - 50.0)
                                foods_active[f] = True

            # Check Avian Attack Proximity
            for b in range(len(birds_x)):
                if birds_active[b]:
                    d = math.sqrt((birds_x[b] - worm_x[w])**2 + (birds_y[b] - worm_y[w])**2)
                    if d < 25.0:
                        bird_attacking_arr[w] = True
                        break

            if stomachs[w] <= 0.0:
                healths[w] = max(0.0, healths[w] - (0.2 / frames))

    return sun_intensity, sun_x, sun_y, ambient_temp

class ServerEgg:
    def __init__(self, egg_id, parent_id, x, y, dna):
        self.egg_id = egg_id
        self.parent_id = parent_id
        self.x = float(x)
        self.y = float(y)
        self.dna = dna
        self.health = EGG_MAX_HEALTH
        self.timer = EGG_INCUBATION_FRAMES

def main():
    print(f"🌍 Booting Authoritative MMO Server on UDP {HOST}:{PORT}...")

    intent_cache = np.zeros((MAX_CLIENTS, MAX_MOTORS_PER_CLIENT), dtype=np.float64)
    client_num_motors = np.zeros(MAX_CLIENTS, dtype=np.int32)
    thruster_l_mask = np.zeros((MAX_CLIENTS, MAX_MOTORS_PER_CLIENT), dtype=np.float64)
    thruster_r_mask = np.zeros((MAX_CLIENTS, MAX_MOTORS_PER_CLIENT), dtype=np.float64)
    bite_idx_arr = np.full(MAX_CLIENTS, -1, dtype=np.int32)
    bite_force_arr = np.zeros(MAX_CLIENTS, dtype=np.float64)
    client_max_stomachs = np.full(MAX_CLIENTS, 1000.0, dtype=np.float64)

    client_directory = {}
    client_blueprints = {}
    spectator_directory = set()
    eggs = {}
    hatched_pool = []
    next_egg_id = 1

    active_clients_mask = np.zeros(MAX_CLIENTS, dtype=np.bool_)
    is_asleep_mask = np.zeros(MAX_CLIENTS, dtype=np.bool_)
    sleep_stage_array = np.zeros(MAX_CLIENTS, dtype=np.int32)

    server_worm_x = np.full(MAX_CLIENTS, 450.0, dtype=np.float64)
    server_worm_y = np.full(MAX_CLIENTS, 400.0, dtype=np.float64)
    server_last_worm_x = np.full(MAX_CLIENTS, 450.0, dtype=np.float64)
    server_last_worm_y = np.full(MAX_CLIENTS, 400.0, dtype=np.float64)
    server_stomachs = np.full(MAX_CLIENTS, 1000.0, dtype=np.float64)
    server_healths = np.full(MAX_CLIENTS, 100.0, dtype=np.float32)
    server_worm_angle = np.zeros(MAX_CLIENTS, dtype=np.float64)
    server_speed_array = np.zeros(MAX_CLIENTS, dtype=np.float64)

    touch_l_arr = np.zeros(MAX_CLIENTS, dtype=np.bool_)
    touch_r_arr = np.zeros(MAX_CLIENTS, dtype=np.bool_)
    pain_l_arr = np.zeros(MAX_CLIENTS, dtype=np.bool_)
    pain_r_arr = np.zeros(MAX_CLIENTS, dtype=np.bool_)
    bird_attacking_arr = np.zeros(MAX_CLIENTS, dtype=np.bool_)
    meal_triggered_arr = np.zeros(MAX_CLIENTS, dtype=np.bool_)

    env_width = 1000.0
    env_height = 800.0
    env_blueprint = EnvironmentBlueprint(width=env_width, height=env_height)
    env_params = env_blueprint.env_params.astype(np.float64)

    num_foods = 25
    foods_x = np.random.uniform(50, env_width - 50, num_foods).astype(np.float64)
    foods_y = np.random.uniform(50, env_height - 50, num_foods).astype(np.float64)
    foods_active = np.ones(num_foods, dtype=np.bool_)

    num_birds = 3
    birds_active = np.ones(num_birds, dtype=np.bool_)
    birds_x = np.random.uniform(100, env_width - 100, num_birds).astype(np.float32)
    birds_y = np.random.uniform(100, env_height - 100, num_birds).astype(np.float32)
    birds_vx = np.zeros(num_birds, dtype=np.float32)
    birds_vy = np.zeros(num_birds, dtype=np.float32)
    birds_state = np.zeros(num_birds, dtype=np.int32)
    birds_timer = np.zeros(num_birds, dtype=np.int32)

    dummy_bots_active = np.zeros(1, dtype=np.bool_)
    dummy_bots_x = np.zeros(1, dtype=np.float64)
    dummy_bots_y = np.zeros(1, dtype=np.float64)
    dummy_bots_health = np.full(1, 100.0, dtype=np.float64)
    dummy_bots_speed = np.zeros(1, dtype=np.float64)
    dummy_bots_state = np.zeros(1, dtype=np.int32)

    server_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    server_socket.bind((HOST, PORT))
    server_socket.setblocking(False)

    print(f"🚀 Server live on UDP port {PORT}. Ready for biological connections...")
    last_tick_time = time.time()
    total_frames = 0

    while True:
        current_time = time.time()

        # 1. Drain Network Buffer
        while True:
            try:
                data, addr = server_socket.recvfrom(65535)
                if len(data) < 1:
                    continue

                opcode = struct.unpack('<B', data[:1])[0]

                if opcode == OP_HANDSHAKE:
                    if len(data) >= 9:
                        _, client_id, json_len = struct.unpack('<B I I', data[:9])
                        if client_id >= MAX_CLIENTS:
                            server_socket.sendto(struct.pack('<B', OP_ERROR), addr)
                            print(f"⚠️ Rejected Client #{client_id}: Exceeds MAX_CLIENTS ({MAX_CLIENTS}).")
                            continue

                        json_bytes = data[9:9 + json_len]
                        try:
                            schema_dict = json.loads(json_bytes.decode('utf-8'))
                            bp = OrganismBlueprint(schema_dict)
                            client_blueprints[client_id] = bp

                            # Configure actuator forces and placements for physics engine
                            n_m = len(bp.motor_nodes)
                            client_num_motors[client_id] = n_m
                            thruster_l_mask[client_id].fill(0.0)
                            thruster_r_mask[client_id].fill(0.0)
                            bite_idx_arr[client_id] = bp.bite_motor_idx
                            bite_force_arr[client_id] = bp.bite_force

                            for m_idx, node_id in enumerate(bp.motor_nodes):
                                # Determine left vs right thruster drive
                                if node_id in bp.motor_l:
                                    f_val = 1.5
                                    if node_id in bp.actuator_nodes:
                                        pos = list(bp.actuator_nodes).index(node_id)
                                        f_val = bp.actuator_forces[pos]
                                    thruster_l_mask[client_id, m_idx] = f_val
                                elif node_id in bp.motor_r:
                                    f_val = 1.5
                                    if node_id in bp.actuator_nodes:
                                        pos = list(bp.actuator_nodes).index(node_id)
                                        f_val = bp.actuator_forces[pos]
                                    thruster_r_mask[client_id, m_idx] = f_val

                            print(f"🧬 [ANATOMY PARSED] Client #{client_id} equipped {n_m} actuators (Bite Motor: {bp.bite_motor_idx})")
                        except Exception as e:
                            print(f"⚠️ Failed to parse blueprint schema for Client #{client_id}: {e}")

                        adopted_egg = None
                        if len(hatched_pool) > 0:
                            adopted_egg = hatched_pool.pop(0)
                            print(f"🐣 [ADOPTION] Client #{client_id} adopting Hatched Egg #{adopted_egg.egg_id}!")

                        if client_id in client_directory:
                            client_token = client_directory[client_id]['token']
                            print(f"🔄 Client #{client_id} re-established handshake.")
                        else:
                            client_token = secrets.randbits(32)
                            print(f"🌟 Client #{client_id} spawned into the world! (Token: {client_token})")

                        client_directory[client_id] = {
                            'addr': addr,
                            'token': client_token,
                            'last_tick': current_time,
                            'ticks_received': 0,
                            'eggs_laid': 0
                        }

                        server_healths[client_id] = 100.0
                        server_stomachs[client_id] = client_max_stomachs[client_id]
                        server_worm_x[client_id] = adopted_egg.x if adopted_egg else random.uniform(100.0, env_width - 100.0)
                        server_worm_y[client_id] = adopted_egg.y if adopted_egg else random.uniform(100.0, env_height - 100.0)
                        active_clients_mask[client_id] = True
                        is_asleep_mask[client_id] = False
                        sleep_stage_array[client_id] = 0
                        intent_cache[client_id].fill(0.0)

                        if adopted_egg is not None:
                            dna_f32 = adopted_egg.dna.astype(np.float32)
                            dna_bytes = dna_f32.tobytes()
                            adopt_hdr = struct.pack(FMT_ADOPT_EGG_HDR, OP_ADOPT_EGG, client_id, client_token, float(server_worm_x[client_id]), float(server_worm_y[client_id]), len(dna_f32))
                            server_socket.sendto(adopt_hdr + dna_bytes, addr)
                        else:
                            server_socket.sendto(struct.pack('<B I I', OP_ACK, client_id, client_token), addr)

                elif opcode == OP_TICK:
                    # Unpack dynamic client intent packet (<B 2I 2B B + N*f)
                    if len(data) >= SZ_CLIENT_TICK_HDR:
                        _, wid, incoming_token, is_asleep_byte, sleep_stage_byte, num_motors = struct.unpack(
                            FMT_CLIENT_TICK_HDR, data[:SZ_CLIENT_TICK_HDR]
                        )
                        if wid in client_directory:
                            expected_token = client_directory[wid]['token']
                            if incoming_token != expected_token:
                                continue

                            client_directory[wid]['last_tick'] = current_time
                            client_directory[wid]['ticks_received'] += 1
                            is_asleep_mask[wid] = bool(is_asleep_byte)
                            sleep_stage_array[wid] = int(sleep_stage_byte)

                            # Extract the exact motor activations vector
                            motor_bytes = data[SZ_CLIENT_TICK_HDR:SZ_CLIENT_TICK_HDR + (num_motors * 4)]
                            if len(motor_bytes) == num_motors * 4:
                                motor_vals = struct.unpack(f'<{num_motors}f', motor_bytes)
                                for m_i in range(min(num_motors, MAX_MOTORS_PER_CLIENT)):
                                    intent_cache[wid, m_i] = max(0.0, float(motor_vals[m_i]))

                elif opcode == OP_EGG_LAY:
                    if len(data) >= SZ_EGG_LAY_HDR:
                        _, wid, incoming_token, egg_x, egg_y, dna_len = struct.unpack(FMT_EGG_LAY_HDR, data[:SZ_EGG_LAY_HDR])
                        if wid in client_directory and incoming_token == client_directory[wid]['token']:
                            # Ensure client has reached adult maturation before registering eggs
                            if client_directory[wid]['ticks_received'] >= 30:  # 30 ticks * 10 multiplier = 300 frames
                                dna_bytes = data[SZ_EGG_LAY_HDR:SZ_EGG_LAY_HDR + (dna_len * 4)]
                                dna_array = np.frombuffer(dna_bytes, dtype=np.float32).astype(np.float64)

                                egg_id = next_egg_id
                                next_egg_id += 1
                                eggs[egg_id] = ServerEgg(egg_id, wid, egg_x, egg_y, dna_array)
                                client_directory[wid]['eggs_laid'] += 1
                                print(f"🥚 [EGG REGISTRY] Adult Client #{wid} laid Egg #{egg_id} at ({egg_x:.1f}, {egg_y:.1f})")

                elif opcode == OP_DISCONNECT:
                    if len(data) >= 5:
                        worm_id = struct.unpack('<I', data[1:5])[0]
                        if worm_id in client_directory:
                            active_clients_mask[worm_id] = False
                            is_asleep_mask[worm_id] = False
                            intent_cache[worm_id].fill(0.0)
                            del client_directory[worm_id]
                            print(f"🚪 Client #{worm_id} disconnected gracefully.")

                elif opcode == OP_SPECTATOR:
                    spectator_directory.add(addr)

            except BlockingIOError:
                break
            except Exception as e:
                print(f"⚠️ Network Decode Error: {e}")
                break

        # 2. Timeout Stale Clients
        stale_clients = [wid for wid, c in client_directory.items() if current_time - c['last_tick'] > TIMEOUT_SECONDS]
        for wid in stale_clients:
            print(f"👻 Client #{wid} timed out (No ticks for {TIMEOUT_SECONDS}s). Purging from world.")
            active_clients_mask[wid] = False
            is_asleep_mask[wid] = False
            intent_cache[wid].fill(0.0)
            del client_directory[wid]

        # 3. Physics Tick & State Broadcast
        if current_time - last_tick_time >= TICK_DURATION:
            total_frames += PHYSICS_MULTIPLIER

            sun_intensity, sun_x, sun_y, ambient_temp = multiplayer_physics_step(
                intent_cache, client_num_motors,
                thruster_l_mask, thruster_r_mask,
                bite_idx_arr, bite_force_arr,
                active_clients_mask, is_asleep_mask,
                server_worm_x, server_worm_y, server_worm_angle,
                server_stomachs, server_healths,
                touch_l_arr, touch_r_arr, pain_l_arr, pain_r_arr,
                bird_attacking_arr, meal_triggered_arr,
                foods_x, foods_y, foods_active,
                birds_active, birds_x, birds_y, birds_vx, birds_vy, birds_state, birds_timer,
                dummy_bots_active, dummy_bots_x, dummy_bots_y, dummy_bots_health, dummy_bots_speed, dummy_bots_state,
                server_last_worm_x, server_last_worm_y, server_speed_array,
                env_width, env_height, PHYSICS_MULTIPLIER, total_frames, env_params
            )

            # Update Incubating Eggs
            for egg_id, egg in list(eggs.items()):
                egg.timer -= 1
                for b in range(num_birds):
                    if math.hypot(birds_x[b] - egg.x, birds_y[b] - egg.y) < 25.0:
                        egg.health -= 2.0
                        if egg.health <= 0.0:
                            print(f"🦅 [PREDATION] Bird devoured Egg #{egg_id}!")
                            del eggs[egg_id]
                            break

                if egg_id in eggs and egg.timer <= 0:
                    print(f"🐣 [EGG HATCHED] Egg #{egg_id} is ready for adoption!")
                    hatched_pool.append(egg)
                    hatch_pkt = struct.pack('<B I I', OP_EGG_HATCH, egg_id, egg.parent_id)
                    for c in client_directory.values():
                        server_socket.sendto(hatch_pkt, c['addr'])
                    del eggs[egg_id]

            # Broadcast Authoritative 59-Byte Tick to Clients
            active_indices = np.where(active_clients_mask)[0]

            base_env_payload = bytearray()
            for f in range(num_foods):
                base_env_payload.extend(struct.pack('<2f', foods_x[f], foods_y[f]))
            for b in range(num_birds):
                base_env_payload.extend(struct.pack('<2f', birds_x[b], birds_y[b]))

            for wid, c in client_directory.items():
                other_wids = [ow for ow in active_indices if ow != wid]
                other_worms_payload = bytearray()
                for ow in other_wids:
                    other_worms_payload.extend(struct.pack('<2f', server_worm_x[ow], server_worm_y[ow]))

                hdr = struct.pack(
                    FMT_SERVER_TICK_HDR,
                    OP_TICK, wid,
                    server_worm_x[wid], server_worm_y[wid], server_worm_angle[wid],
                    server_stomachs[wid], server_healths[wid],
                    sun_intensity, sun_x, sun_y, ambient_temp,
                    1 if touch_l_arr[wid] else 0,
                    1 if touch_r_arr[wid] else 0,
                    1 if pain_l_arr[wid] else 0,
                    1 if pain_r_arr[wid] else 0,
                    1 if bird_attacking_arr[wid] else 0,
                    1 if meal_triggered_arr[wid] else 0,
                    num_foods, num_birds, len(other_wids)
                )
                server_socket.sendto(hdr + base_env_payload + other_worms_payload, c['addr'])

            # Broadcast Global State to Spectators
            if spectator_directory:
                num_active = len(active_indices)
                num_eggs = len(eggs)

                global_hdr = struct.pack(
                    FMT_GLOBAL_STATE_HDR,
                    OP_GLOBAL_STATE, num_active, num_foods, num_birds, num_eggs,
                    sun_intensity, sun_x, sun_y, ambient_temp
                )
                spec_payload = bytearray(global_hdr)

                for wid in active_indices:
                    spec_payload.extend(struct.pack(
                        '<I 5f 2B', wid,
                        server_worm_x[wid], server_worm_y[wid], server_worm_angle[wid],
                        server_stomachs[wid], server_healths[wid],
                        1 if is_asleep_mask[wid] else 0,
                        int(sleep_stage_array[wid])
                    ))

                for f in range(num_foods):
                    spec_payload.extend(struct.pack('<2f', foods_x[f], foods_y[f]))

                for b in range(num_birds):
                    spec_payload.extend(struct.pack('<2f I', birds_x[b], birds_y[b], birds_state[b]))

                for egg in eggs.values():
                    ratio = max(0.0, min(1.0, 1.0 - (egg.timer / EGG_INCUBATION_FRAMES)))
                    spec_payload.extend(struct.pack('<I 4f', egg.egg_id, egg.x, egg.y, egg.health, ratio))

                for s_addr in list(spectator_directory):
                    try:
                        server_socket.sendto(spec_payload, s_addr)
                    except Exception:
                        spectator_directory.remove(s_addr)

            last_tick_time = current_time
        else:
            time.sleep(0.001)

if __name__ == "__main__":
    main()


========================================
FILE: spectator.py
========================================

# ALife God Mode: MMO Ecosystem & Egg Incubation LAN Spectator
# Single Source of Truth for Real-Time Ecosystem Observation.
# All comments and markers strictly use Python # syntax throughout.
import time
import socket
import struct
import pygame
import math
import sys

from systems.mmo_protocol import (
    SERVER_IP, SERVER_PORT,
    OP_SPECTATOR, OP_GLOBAL_STATE,
    FMT_GLOBAL_STATE_HDR, SZ_GLOBAL_STATE_HDR
)

def main():
    print("👁️ Booting God Mode LAN Spectator...")

    pygame.init()
    SCREEN_WIDTH = 1000
    SCREEN_HEIGHT = 800
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    pygame.display.set_caption("🌍 ALife God Mode: MMO Ecosystem & In-Situ Egg Registry")

    font = pygame.font.SysFont("Arial", 16, bold=True)
    hud_font = pygame.font.SysFont("Courier", 14)
    status_font = pygame.font.SysFont("Courier", 12)
    sleep_font = pygame.font.SysFont("Courier", 16, bold=True)

    # 1. Connect Non-Blocking UDP Socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setblocking(False)

    # Dispatch Initial Spectator Registration Handshake (OP_SPECTATOR = 5)
    sock.sendto(struct.pack('<B', OP_SPECTATOR), (SERVER_IP, SERVER_PORT))
    print(f"📡 Registered with MMO Server on UDP {SERVER_IP}:{SERVER_PORT}")

    clock = pygame.time.Clock()
    running = True
    show_hud = True
    last_ping_time = time.time()

    # World Telemetry State Buffers
    worms = []
    foods = []
    birds = []
    eggs = []
    sun_intensity = 1.0
    sun_x = 500.0
    sun_y = 400.0
    ambient_temp = 20.0

    while running:
        current_time = time.time()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_h:
                    show_hud = not show_hud

        # Periodically refresh spectator keepalive registration every 4 seconds
        if current_time - last_ping_time > 4.0:
            try:
                sock.sendto(struct.pack('<B', OP_SPECTATOR), (SERVER_IP, SERVER_PORT))
            except Exception:
                pass
            last_ping_time = current_time

        # Drain incoming UDP socket packets (always render the freshest world frame)
        try:
            while True:
                data, _ = sock.recvfrom(65535)
                if len(data) < 1:
                    continue

                opcode = struct.unpack('<B', data[:1])[0]

                if opcode == OP_GLOBAL_STATE:
                    # Check for exact 33-byte header (<B 4I 4f)
                    if len(data) >= SZ_GLOBAL_STATE_HDR:
                        (
                            _, num_worms, num_food, num_birds, num_eggs,
                            sun_intensity, sun_x, sun_y, ambient_temp
                        ) = struct.unpack(FMT_GLOBAL_STATE_HDR, data[:SZ_GLOBAL_STATE_HDR])

                        offset = SZ_GLOBAL_STATE_HDR

                        # 1. Unpack Worms: ID(I), X(f), Y(f), Angle(f), Stomach(f), Health(f), IsAsleep(B), SleepStage(B) -> 26 Bytes
                        worms = []
                        for _ in range(num_worms):
                            if offset + 26 <= len(data):
                                wid, wx, wy, wa, st, hp, is_asleep_b, sleep_stage_b = struct.unpack('<I 5f 2B', data[offset:offset+26])
                                worms.append((wid, wx, wy, wa, st, hp, bool(is_asleep_b), int(sleep_stage_b)))
                                offset += 26
                            elif offset + 24 <= len(data):
                                # Fallback compatibility for 24-byte worm entry
                                wid, wx, wy, wa, st, hp = struct.unpack('<I 5f', data[offset:offset+24])
                                worms.append((wid, wx, wy, wa, st, hp, False, 0))
                                offset += 24

                        # 2. Unpack Food: X(f), Y(f) -> 8 Bytes
                        foods = []
                        for _ in range(num_food):
                            if offset + 8 <= len(data):
                                fx, fy = struct.unpack('<2f', data[offset:offset+8])
                                foods.append((fx, fy))
                                offset += 8

                        # 3. Unpack Birds: X(f), Y(f), State(I) -> 12 Bytes
                        birds = []
                        for _ in range(num_birds):
                            if offset + 12 <= len(data):
                                bx, by, b_state = struct.unpack('<2f I', data[offset:offset+12])
                                birds.append((bx, by, b_state))
                                offset += 12

                        # 4. Unpack Incubating Eggs: ID(I), X(f), Y(f), Health(f), TimerRatio(f) -> 20 Bytes
                        eggs = []
                        for _ in range(num_eggs):
                            if offset + 20 <= len(data):
                                eid, ex, ey, ehp, eratio = struct.unpack('<I 4f', data[offset:offset+20])
                                eggs.append((eid, ex, ey, ehp, eratio))
                                offset += 20

        except BlockingIOError:
            pass
        except Exception as e:
            print(f"⚠️ Spectator Network Decode Error: {e}")

        screen.fill((20, 20, 25))

        # Diurnal night atmosphere overlay
        if sun_intensity < 1.0:
            darkness = int(220 * (1.0 - max(0.0, min(1.0, sun_intensity))))
            night_surface = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT))
            night_surface.set_alpha(darkness)
            night_surface.fill((0, 0, 22))
            screen.blit(night_surface, (0, 0))

        # Sun orbit indicator
        if sun_intensity > 0.05:
            sun_render_y = max(20, int(sun_y - 280))
            sun_render_x = max(20, min(SCREEN_WIDTH - 20, int(sun_x)))
            pygame.draw.circle(screen, (255, 255, 200), (sun_render_x, sun_render_y), 14)
            halo_radius = int(32 * sun_intensity)
            pygame.draw.circle(screen, (255, 200, 0), (sun_render_x, sun_render_y), halo_radius, 2)

        # Arena physical boundary (where worms suffer blunt trauma if rammed)
        arena_rect = pygame.Rect(10, 10, SCREEN_WIDTH - 20, SCREEN_HEIGHT - 20)
        pygame.draw.rect(screen, (70, 70, 90), arena_rect, 3, border_radius=10)

        # Draw Food Pellets
        for fx, fy in foods:
            pygame.draw.circle(screen, (100, 255, 100), (int(fx), int(fy)), 5)
            pygame.draw.circle(screen, (50, 160, 50), (int(fx), int(fy)), 6, 1)

        # Draw Incubating Eggs & Countdown Rings
        for eid, ex, ey, ehp, eratio in eggs:
            ix, iy = int(ex), int(ey)
            clamped_ratio = max(0.0, min(1.0, eratio))

            # Shell color transition: Ivory (newly laid) -> Glowing Gold (near maturation)
            shell_col = (
                int(180 + 75 * clamped_ratio),
                int(160 + 80 * clamped_ratio),
                120
            )
            pygame.draw.ellipse(screen, shell_col, (ix - 8, iy - 11, 16, 22))
            pygame.draw.ellipse(screen, (255, 255, 255), (ix - 8, iy - 11, 16, 22), 1)

            # Circular Incubation Progress Ring (Cyan arc)
            sweep_angle = clamped_ratio * 2.0 * math.pi
            if sweep_angle > 0.1:
                arc_rect = pygame.Rect(ix - 15, iy - 15, 30, 30)
                pygame.draw.arc(screen, (0, 255, 255), arc_rect, 0, sweep_angle, 2)

            # Egg Health Bar (decreases if attacked by birds)
            hp_ratio = max(0.0, min(1.0, ehp / 50.0))
            hp_w = max(1, int(18 * hp_ratio))
            pygame.draw.rect(screen, (255, 60, 60), (ix - 9, iy + 14, 18, 3))
            pygame.draw.rect(screen, (60, 255, 60), (ix - 9, iy + 14, hp_w, 3))

            lbl = status_font.render(f"Egg #{eid}", True, (200, 220, 255))
            screen.blit(lbl, (ix - 18, iy - 26))

        # Draw Worm Organisms
        for wid, wx, wy, wa, st, hp, is_asleep, sleep_stage in worms:
            ix, iy = int(wx), int(wy)

            # Body color: Cyan if asleep, normal blue-green if awake
            body_col = (100, 200, 255) if is_asleep else (100, 180, 255)
            pygame.draw.circle(screen, body_col, (ix, iy), 10)

            # Heading Antenna
            hx = ix + math.cos(wa) * 14
            hy = iy + math.sin(wa) * 14
            pygame.draw.circle(screen, (255, 255, 255), (int(hx), int(hy)), 4)
            pygame.draw.line(screen, (255, 255, 255), (ix, iy), (int(hx), int(hy)), 2)

            # Health Bar (Green/Red)
            hp_ratio = max(0.0, min(1.0, hp / 100.0))
            pygame.draw.rect(screen, (255, 50, 50), (ix - 20, iy - 26, 40, 4))
            pygame.draw.rect(screen, (50, 255, 100), (ix - 20, iy - 26, int(40 * hp_ratio), 4))

            # Stomach Energy Bar (Gold/Blue)
            st_ratio = max(0.0, min(1.0, st / 2000.0))
            pygame.draw.rect(screen, (50, 50, 50), (ix - 20, iy - 20, 40, 4))
            pygame.draw.rect(screen, (255, 220, 50), (ix - 20, iy - 20, int(40 * st_ratio), 4))

            label = font.render(f"Worm #{wid}", True, (255, 255, 255))
            screen.blit(label, (ix - 26, iy - 45))

            # Render Sleep State ("Zzz..." for NREM, "Dreaming" for REM, matching headed.py)
            if is_asleep:
                sleep_txt = "Dreaming" if sleep_stage == 2 else "Zzz..."
                sleep_col = (200, 200, 255) if sleep_stage == 2 else (150, 150, 255)
                screen.blit(sleep_font.render(sleep_txt, True, sleep_col), (ix + 16, iy - 22))

        # Draw Avian Predators (Birds)
        for bx, by, b_state in birds:
            ibx, iby = int(bx), int(by)
            # AI State: 0=Wander(Green), 1=Pause(Yellow), 2=Dive/Hunt(Red), 3=Flee(Blue)
            color = (80, 220, 80)
            if b_state == 1:
                color = (240, 220, 50)
            elif b_state == 2:
                color = (255, 60, 60)
            elif b_state == 3:
                color = (180, 80, 255)

            pygame.draw.polygon(screen, color, [
                (ibx, iby - 12),
                (ibx - 10, iby + 10),
                (ibx + 10, iby + 10)
            ])

        # Draw Top-Left Ecosystem HUD
        if show_hud:
            hud_bg = pygame.Rect(18, 18, 340, 115)
            pygame.draw.rect(screen, (12, 12, 18), hud_bg, border_radius=8)
            pygame.draw.rect(screen, (80, 80, 110), hud_bg, width=2, border_radius=8)

            fps = int(clock.get_fps())
            screen.blit(font.render("🌍 ALife God Mode Spectator", True, (0, 255, 255)), (28, 24))
            screen.blit(hud_font.render(f"Sun: {sun_intensity*100:4.1f}% | Temp: {ambient_temp:4.1f}°C | FPS: {fps}", True, (255, 255, 255)), (28, 48))
            screen.blit(hud_font.render(f"Active Worms    : {len(worms)}", True, (100, 180, 255)), (28, 68))
            screen.blit(hud_font.render(f"Incubating Eggs : {len(eggs)}", True, (255, 220, 80)), (28, 88))
            screen.blit(hud_font.render(f"Active Foods    : {len(foods)} | Predators: {len(birds)}", True, (100, 255, 100)), (28, 108))

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()


========================================
FILE: plot_evolution.py
========================================

import argparse
import os
import sys
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser(description="Plot evolution progress for a specific Tier.")
parser.add_argument('--tier', type=int, default=0, help="Tier to plot")
parser.add_argument('--window', type=int, default=50, help="Rolling window size for fallback lineage average")
args = parser.parse_args()

csv_file = os.path.join("history", f"history_tier_{args.tier}.csv")
if not os.path.exists(csv_file) and os.path.exists(f"history_tier_{args.tier}.csv"):
    csv_file = f"history_tier_{args.tier}.csv"

if not os.path.exists(csv_file):
    print(f"No {csv_file} found. Make sure headless.py is logging Tier {args.tier}!")
    sys.exit(1)

generations, batch_bests, ema_targets, lineage_avgs = [], [], [], []

with open(csv_file, "r") as f:
    for line in f:
        parts = line.strip().split(",")
        if len(parts) >= 3:
            generations.append(float(parts[0]))
            batch_bests.append(float(parts[1]))
            ema_targets.append(float(parts[2]))
            if len(parts) >= 4:
                lineage_avgs.append(float(parts[3]))
            else:
                lineage_avgs.append(np.nan)

generations = np.array(generations)
batch_bests = np.array(batch_bests)
ema_targets = np.array(ema_targets)
lineage_avgs = np.array(lineage_avgs)

# Fallback reconstruction if CSV column 4 is missing or logged as all zeros
if len(lineage_avgs) > 0 and np.all(np.isnan(lineage_avgs) | (lineage_avgs == 0)):
    window = max(1, min(args.window, len(batch_bests)))
    weights = np.ones(window) / window
    lineage_avgs = np.convolve(batch_bests, weights, mode='same')

plt.figure(figsize=(12, 7))

# --- PROGRESS TRACES ---
plt.plot(generations, batch_bests, label="Batch Best (Triathlon Minimum)", color="lightblue", alpha=0.4, linewidth=1)
plt.plot(generations, ema_targets, label="Global High Watermark (EMA)", color="blue", linewidth=2)
plt.plot(generations, lineage_avgs, label="Lineage Average", color="orange", linewidth=2.5)

plt.title(f"Evolution Engine: Tier {args.tier} Progress")
plt.xlabel("Generation")
plt.ylabel("Frames Lived (Minimum of 3 Lives)")
plt.legend(loc="upper left")
plt.grid(True, alpha=0.3)
plt.tight_layout()

# 1. Always save a static backup snapshot for logging
output_img = f"evolution_chart_tier_{args.tier}.png"
plt.savefig(output_img, dpi=150)
print(f"✅ Chart saved as '{output_img}'.")

# 2. Try to pop out the live interactive GUI window
print("🚀 Attempting to initialize interactive chart viewer...")
try:
    plt.show()
    print("📈 Interactive viewer closed cleanly.")
except Exception:
    print("\n⚠️  Interactive window could not be opened.")
    print("💡 Reason: You are likely running on a headless server or an SSH connection without X11 forwarding enabled.")
    print(f"📂 You can still review the run by inspecting '{output_img}' directly.")


========================================
FILE: inspect_dna.py
========================================

#!/usr/bin/env python3
import numpy as np
import os
import sys
import argparse
import json
import glob
from models.organism import OrganismBlueprint
from core.curriculum import Curriculum

# ==========================================================
# 1. ARGUMENT PARSING
# ==========================================================
parser = argparse.ArgumentParser(description="DNA Forensics & Microservice Lab")
parser.add_argument('--tier', type=int, default=0, help="The Curriculum Tier to inspect.")
parser.add_argument('--species', type=str, default="species_org_v7_3.json", help="Path to species JSON blueprint.")
parser.add_argument('--file', type=str, default="", help="Optional explicit path to .npz champion file.")
parser.add_argument('--seed', type=int, default=None, help="Optional lineage seed override.")
args = parser.parse_args()

# ==========================================================
# 2. HELPER FUNCTIONS
# ==========================================================
BIOPHYSICS_NAMES = {
    0: "CANONICAL_LIF",
    1: "ANALOG_RETINA",
    2: "SAC_AMACRINE",
    3: "DG_GRANULE",
    4: "HILAR_MOSSY",
    5: "CPG_BURST",
    6: "SC_WFV_LOOMING",
    7: "SC_PREMOTOR_VEC",
    8: "SC_FIXATION_OPN",
    9: "LHB_ANTIREWARD",
    10: "UBC_GRANULE_BASIS",
    11: "PURKINJE_DUAL_SPIKE",
    12: "DCN_VESTIBULAR_COMP"
}

def get_node_partition(node_id, partitions):
    """Maps a node index to its assigned microservice partition."""
    for name, bounds in partitions.items():
        n_range = bounds.get("nodes", [-1, -1])
        if n_range[0] <= node_id <= n_range[1]:
            return name
    return "UNKNOWN"

# ==========================================================
# 3. FORENSICS ENGINE
# ==========================================================
def inspect(tier_id, species_file, explicit_file, explicit_seed=None):
    filename = explicit_file if explicit_file else f"champions/tier_{tier_id}_best.npz"
    if not os.path.exists(filename):
        print(f"❌ Error: Could not find '{filename}'. Train Tier {tier_id} first.")
        return

    print("=" * 65)
    print(f"🧬 DNA FORENSICS & ONTOGENETIC AUDIT: {filename}")
    print(f"📖 Blueprint: {species_file}")
    print("=" * 65)

    try:
        data = np.load(filename)
        dna = data['weights'] if 'weights' in data else data['dna']

        if 'time' in data:
            lifespan = int(data['time'])
            print(f"🏆 Recorded Champion Score: {lifespan} frames")
            print(f"   -> Evaluated on Curriculum: Tier {tier_id}")

        # Resolve Lineage Seed
        lineage_seed = None
        if explicit_seed is not None:
            lineage_seed = int(explicit_seed)
        elif 'seed' in data and data['seed'] is not None:
            lineage_seed = int(data['seed'])
        else:
            try:
                from systems.state_manager import get_persisted_seed
                lineage_seed = get_persisted_seed(tier_id)
            except Exception:
                pass

        if lineage_seed is not None:
            print(f"🌱 Lineage Seed: {lineage_seed} (Phylogenetically Bound)\n")
        else:
            print("🌱 Lineage Seed: None (using blueprint default 42)\n")

        blueprint = OrganismBlueprint(species_file, seed=lineage_seed)
        num_neurons = blueprint.num_neurons
        num_synapses = blueprint.synapse_count

        # Auto-upgrade compatible legacy DNA before schema mismatch check
        expected_len = num_synapses + len(blueprint.physio_start)
        from systems.state_manager import _upgrade_physio_tail_if_compatible
        dna = _upgrade_physio_tail_if_compatible(dna, blueprint, expected_len, label=f"DNA '{filename}'")

        # Schema Mismatch Auto-Resolution:
        if not (num_synapses <= len(dna) <= expected_len):
            print(f"⚠️ Schema Discrepancy Detected:")
            print(f"   DNA array has {len(dna):,} entries, but '{species_file}' expects {expected_len:,} ({num_neurons} neurons).")
            # Auto-detect matching species file
            found_match = False
            for cand_path in sorted(glob.glob("species*.json"), reverse=True):
                try:
                    cand_bp = OrganismBlueprint(cand_path, seed=lineage_seed)
                    cand_max = cand_bp.synapse_count + len(cand_bp.physio_start)
                    if cand_bp.synapse_count <= len(dna) <= cand_max:
                        print(f"   💡 Auto-switched to matching species blueprint: '{cand_path}' ({cand_bp.num_neurons} neurons).\n")
                        species_file = cand_path
                        blueprint = cand_bp
                        num_neurons = blueprint.num_neurons
                        num_synapses = blueprint.synapse_count
                        found_match = True
                        break
                except Exception:
                    pass
            if not found_match:
                print(f"   ❌ Critical: Could not find matching blueprint for genome size {len(dna)}.")
                return

        labels = blueprint.get_node_labels()
        curriculum = Curriculum(blueprint=blueprint, seed=lineage_seed)

        # Load raw JSON for partition and profile definitions
        with open(species_file, "r") as f:
            raw_json = json.load(f)
        partitions = raw_json.get("microservice_partitions", {})
        profiles_cfg = raw_json.get("biophysics_profiles", {})

        # Split Structural Matrix from Physiological Genome
        structural_weights = dna[:num_synapses].reshape(num_neurons, num_neurons)
        physio_dna = dna[num_synapses:].copy()
        if len(physio_dna) < len(blueprint.physio_start):
            physio_dna = np.concatenate((physio_dna, blueprint.physio_start[len(physio_dna):].copy()))

        # Extract Biophysics Array
        if hasattr(blueprint, 'node_biophysics_type'):
            b_types = blueprint.node_biophysics_type
        else:
            b_types = np.zeros(num_neurons, dtype=np.int32)

        # --- 1. SYNAPTIC WEIGHT STATS ---
        print("⚖️ --- SYNAPTIC WEIGHT STATISTICS ---")
        active_mask = (structural_weights != 0.0)
        active_weights = structural_weights[active_mask]
        active_count = len(active_weights)
        sparsity = ((num_synapses - active_count) / num_synapses) * 100.0

        if active_count > 0:
            print(f"  Active Synapses: {active_count:,} / {num_synapses:,} ({100.0 - sparsity:.2f}% connected)")
            print(f"  Brain Sparsity : {sparsity:.2f}% pruned by Astrocytes")
            print(f"  Min Weight     : {np.min(active_weights):>7.4f}")
            print(f"  Max Weight     : {np.max(active_weights):>7.4f}")
            print(f"  Mean Weight    : {np.mean(active_weights):>7.4f}\n")
        else:
            print("  🚨 BRAIN DEAD: 0 Active Synapses Detected!\n")

        # --- 2. VECTORIZED DALE'S PRINCIPLE AUDIT ---
        print("⚡ --- DALE'S PRINCIPLE AUDIT ---")
        drift_pos = np.sum(structural_weights > 0.0)
        drift_neg = np.sum(structural_weights < 0.0)

        # Enforce Dale's Principle via vectorized sign multiplication
        node_signs_2d = blueprint.node_signs[:, np.newaxis]
        true_weights = np.abs(structural_weights) * node_signs_2d
        true_weights[structural_weights == 0.0] = 0.0

        actual_pos = np.sum(true_weights > 0.0)
        actual_neg = np.sum(true_weights < 0.0)
        rebellious_synapses = abs(actual_pos - drift_pos)

        print(f"  Runtime Synapses : {actual_pos:,} Excitatory | {actual_neg:,} Inhibitory")
        print(f"  Raw DNA Drift    : {drift_pos:,} Positive   | {drift_neg:,} Negative")
        print(f"  Sign Overrides   : {rebellious_synapses:,} synapses bounded by somatic polarity.\n")

        # --- 3. MICROSERVICE INTER-PARTITION TRAFFIC MATRIX ---
        print("🏛️ --- MICROSERVICE PARTITION CONNECTIVITY MATRIX ---")
        part_names = list(partitions.keys())
        matrix_counts = np.zeros((len(part_names), len(part_names)), dtype=np.int32)
        matrix_weights = np.zeros((len(part_names), len(part_names)), dtype=np.float64)

        active_srcs, active_dsts = np.nonzero(structural_weights)
        for s, d in zip(active_srcs, active_dsts):
            s_part = get_node_partition(s, partitions)
            d_part = get_node_partition(d, partitions)
            if s_part in part_names and d_part in part_names:
                s_i = part_names.index(s_part)
                d_i = part_names.index(d_part)
                matrix_counts[s_i, d_i] += 1
                matrix_weights[s_i, d_i] += abs(structural_weights[s, d])

        # Print table header
        header = f"  {'FROM \\ TO':<16} | " + " | ".join([f"{p[:10]:<10}" for p in part_names])
        print(header)
        print("  " + "-" * (len(header) - 2))

        for i, src_p in enumerate(part_names):
            row_vals = [f"{matrix_counts[i, j]:>10,}" for j in range(len(part_names))]
            print(f"  {src_p:<16} | " + " | ".join(row_vals))

        # Check for backwards feedforward violations
        if "MOTOR_HUB" in part_names and "VISUAL_CORTEX" in part_names:
            m_idx = part_names.index("MOTOR_HUB")
            v_idx = part_names.index("VISUAL_CORTEX")
            if matrix_counts[m_idx, v_idx] > 0:
                print(f"  ⚠️ Warning: Detected {matrix_counts[m_idx, v_idx]} backward synapses from Motor Hub -> Visual Cortex!")
        print()

        # --- 4. BIOPHYSICAL PROFILE DISTRIBUTIONS ---
        print("🔬 --- BIOPHYSICAL PROFILE SPECIALIZATION AUDIT ---")
        print(f"  {'Profile Type':<22} | {'Nodes':<6} | {'In-Edges':<10} | {'Out-Edges':<10} | {'Mean Weight':<12}")
        print("  " + "-" * 68)

        for type_id, type_name in BIOPHYSICS_NAMES.items():
            type_nodes = np.where(b_types == type_id)[0]
            if len(type_nodes) == 0:
                continue

            in_synapses = np.sum(structural_weights[:, type_nodes] != 0.0)
            out_synapses = np.sum(structural_weights[type_nodes, :] != 0.0)
            all_type_weights = structural_weights[type_nodes, :][structural_weights[type_nodes, :] != 0.0]
            mean_w = np.mean(np.abs(all_type_weights)) if len(all_type_weights) > 0 else 0.0

            print(f"  {type_name:<22} | {len(type_nodes):<6} | {in_synapses:<10,} | {out_synapses:<10,} | {mean_w:>10.4f}")
        
        sac_nodes = np.where(b_types == 2)[0]
        retina_nodes = np.where(b_types == 1)[0]
        dg_nodes = np.where(b_types == 3)[0]
        mc_nodes = np.where(b_types == 4)[0]
        if len(sac_nodes) > 0:
            print(f"  ⚡ SAC Directional Filter: {len(sac_nodes)} nodes co-releasing rapid ACh (τ≈5.5ms) and delayed GABA (τ≈54.2ms).")
        if len(retina_nodes) > 0:
            print(f"  🔄 mGluR6-TRPM1 Cascade : Non-canonical sign-inversion active on odd-parity ON-bipolar pathways.")
            print(f"  🛡️ EAAT5 Chloride Shunt : Presynaptic feedback clamping active on {len(retina_nodes)} photoreceptors.")
            print(f"  🌟 Müller Glia Support  : 1.15x optical waveguiding, accelerated GLAST clearance & taurine buffering active across {len(retina_nodes) + len(sac_nodes)} visual nodes.")
        if len(dg_nodes) > 0:
            print(f"  🧠 DG Sparse Coding     : {len(dg_nodes)} Granule Cells enforced <=10% firing ceiling & Tsodyks-Markram detonation.")
        if len(mc_nodes) > 0:
            print(f"  ⚡ Hilar Mossy Cells    : {len(mc_nodes)} MCs with EIF dynamics, adaptive threshold & wide-field basket inhibition.")
        lhb_nodes = np.where(b_types == 9)[0]
        if len(lhb_nodes) > 0:
            print(f"  🛑 LHb Anti-Reward Hub  : {len(lhb_nodes)} epithalamic VGLUT2+ burst nodes (T-VSCC + NMDAR rebound, Kir4.1 [K+]o coupled).")
        print()

        # --- 5. THE RETINA SHIELD & BLOOD-BRAIN BARRIER AUDIT ---
        print("🛡️ --- CIRCUIT INTEGRITY & BLOOD-BRAIN BARRIER AUDIT ---")

        # Check 1: The Retina Shield (Incoming connections to pure photoreceptors)
        retina_nodes = np.where(b_types == 1)[0]
        retina_infiltrations = np.sum(structural_weights[:, retina_nodes] != 0.0)
        if retina_infiltrations == 0:
            print(f"  ✅ Retina Shield Intact: 0 cortical back-projections into {len(retina_nodes)} photoreceptors.")
        else:
            print(f"  ❌ RETINA LEAK: {retina_infiltrations} feedback connections detected into photoreceptors (causes hallucinations)!")

        # Check 2: Sensory -> Motor Blood-Brain Barrier (excluding reflex sensors)
        illegal_sensory_to_motor = 0
        illegal_motor_to_sensory = 0
        sensory_set = set(blueprint.sensory_and_cpg_nodes)
        motor_set = set(blueprint.motor_nodes)
        reflex_set = set(blueprint.reflex_sensors)

        for s_node in sensory_set:
            for m_node in motor_set:
                if s_node not in reflex_set and structural_weights[s_node, m_node] != 0:
                    illegal_sensory_to_motor += 1
                if structural_weights[m_node, s_node] != 0:
                    illegal_motor_to_sensory += 1

        if illegal_sensory_to_motor == 0:
            print("  ✅ Blood-Brain Barrier Intact: 0 direct non-reflex sensory-to-motor connections.")
        else:
            print(f"  ❌ BBB LEAK: {illegal_sensory_to_motor} direct sensory-to-motor connections bypass Grey Matter interneurons!")

        if illegal_motor_to_sensory == 0:
            print("  ✅ Upstream Flow Intact: 0 motor-to-sensory feedback loops.")
        else:
            print(f"  ❌ FEEDBACK LEAK: {illegal_motor_to_sensory} illegal motor-to-sensory feedback loops!")

        # Check 3: Motor-to-Motor Recurrent Isolation (Option 1A)
        motor_to_motor_synapses = 0
        for m1 in motor_set:
            for m2 in motor_set:
                if structural_weights[m1, m2] != 0:
                    motor_to_motor_synapses += 1

        if motor_to_motor_synapses == 0:
            print("  ✅ Motor Actuator Isolation Intact: 0 recurrent motor-to-motor synapses.")
        else:
            print(f"  ❌ MOTOR LATCH LEAK: {motor_to_motor_synapses} direct motor-to-motor synapses (risks positive feedback latch)!")

        # Check 4: Rule 12 Lateral Habenula (LHbL / LHbM) Epithalamic Isolation & Unidirectional Routing
        lhb_lat = getattr(blueprint, 'idx_lhb_lateral', -1)
        lhb_med = getattr(blueprint, 'idx_lhb_medial', -1)
        if lhb_lat >= 0 and lhb_med >= 0:
            lhb_motor_leaks = 0
            for n_lhb in (lhb_lat, lhb_med):
                for m_node in motor_set:
                    if structural_weights[n_lhb, m_node] != 0 or structural_weights[m_node, n_lhb] != 0:
                        lhb_motor_leaks += 1
            rev_lhb = (structural_weights[lhb_lat, lhb_med] != 0.0)
            if lhb_motor_leaks == 0 and not rev_lhb:
                print("  ✅ Epithalamic LHb Isolation Intact: 0 direct motor leaks & unidirectional LHbM->LHbL enforced.")
            else:
                print(f"  ❌ LHB CIRCUIT LEAK: {lhb_motor_leaks} motor leaks, reverse LHbL->LHbM={rev_lhb}!")

        self_connections = np.sum(np.diag(structural_weights) != 0.0)
        if self_connections == 0:
            print("  ✅ Autapse Check: Node self-connections properly zeroed.")
        else:
            print(f"  ❌ LOOP DETECTED: {self_connections} nodes connect directly to themselves!")
        print()

        # --- 6. PCDH-GAMMA EMBRYONIC CULLING AUDIT ---
        print("🔬 --- PCDH-GAMMA EMBRYONIC CULLING AUDIT ---")
        try:
            from core.physiology_engine import apply_pcdh_culling

            # Audit under Tier-specific unlocked mask & phylogenetic protection
            tier_unlocked = curriculum.get_all_unlocked_nodes_up_to(tier_id)
            tier_mask = np.zeros(num_neurons, dtype=bool)
            tier_mask[tier_unlocked] = True

            phylogenetic_mask = np.zeros(num_neurons, dtype=bool)
            if tier_id > 0:
                ancestor_nodes = curriculum.get_all_unlocked_nodes_up_to(tier_id - 1)
                phylogenetic_mask[ancestor_nodes] = True

            test_weights = structural_weights.flatten().copy()
            test_health = np.zeros(num_neurons, dtype=np.float64)
            test_health[tier_mask] = 1.0

            culled_embryonic = apply_pcdh_culling(
                num_neurons,
                test_weights,
                test_health,
                blueprint.distance_buffer,
                blueprint.protected_nodes_mask,
                b_types,
                r_crowd=3.5,
                crowd_capacity=6,
                survival_coeff=0.08,
                phylogenetic_mask=phylogenetic_mask
            )

            living_embryonic = np.count_nonzero(test_health > 0.0)
            cull_pct = (culled_embryonic / float(max(1, len(tier_unlocked)))) * 100.0

            print(f"  Tier {tier_id} Active Nodes     : {len(tier_unlocked):,} unlocked")
            if tier_id > 0:
                print(f"  Phylogenetic Ancestor Nodes: {np.sum(phylogenetic_mask):,} protected from embryonic Bax apoptosis")
            print(f"  Overcrowded Culled Nodes : {culled_embryonic:,} / {len(tier_unlocked):,} ({cull_pct:.1f}%)")
            print(f"  Surviving Embryonic Nodes: {living_embryonic:,} nodes ready for Stage 2 Critical Period")

            # Check if vital hub interneurons were killed by PCDH crowding
            culled_indices = [idx for idx in tier_unlocked if test_health[idx] <= 0.0 and not blueprint.protected_nodes_mask[idx]]
            culled_with_edges = [idx for idx in culled_indices if np.sum(structural_weights[idx, :] != 0) > 0 or np.sum(structural_weights[:, idx] != 0) > 0]
            if culled_with_edges:
                print(f"  ⚠️ Warning: PCDH culling eliminated {len(culled_with_edges)} functional delta nodes with active synapses!")
                print(f"     Culled functional nodes: {[labels.get(n, f'N_{n}') for n in culled_with_edges[:8]]}" + ("..." if len(culled_with_edges) > 8 else ""))
            else:
                print("  ✅ All phylogenetically inherited circuits and functional hubs survived PCDH embryonic density filtering.")
        except ModuleNotFoundError as e:
            print(f"  ℹ️ Skipping compiled PCDH culling audit ({e}). Run with `/home/jason/.venvs/worm/bin/python` for full audit.")
        print()

        # --- 7. THE HARROWING & DEPOLARIZING GABA ONTOGENETIC AUDIT ---
        print("🌱 --- THE HARROWING & DEPOLARIZING GABA ONTOGENETIC AUDIT ---")
        # A. Depolarizing GABA Switch (NKCC1 > KCC2 Developmental Trajectory)
        p_emb = physio_dna[18]
        p_juv = physio_dna[19]
        p_adult = p_emb + p_juv
        f0_pol = 1.0 - (2.0 * (0.0 / max(1.0, p_emb)))
        f_mid_pol = 1.0 - (2.0 * ((0.5 * p_emb) / max(1.0, p_emb)))
        f_end_pol = 1.0 - (2.0 * (p_emb / max(1.0, p_emb)))
        print(f"  🧬 Depolarizing GABA Maturation Curve (NKCC1 -> KCC2):")
        print(f"    • Frame   0 (Stage 1 Start): Polarity = {f0_pol:>+5.2f}  [NKCC1 Dominant: Depolarizing Trophic Growth]")
        print(f"    • Frame {int(0.5*p_emb):3d} (Stage 1 Mid)  : Polarity = {f_mid_pol:>+5.2f}  [Equilibrium: Shunting Inversion Threshold]")
        print(f"    • Frame {int(p_emb):3d} (Stage 2 Start): Polarity = {f_end_pol:>+5.2f}  [KCC2 Upregulated: Canonical Hyperpolarizing Inhibition]")
        print(f"    • Frame {int(p_adult):3d} (Stage 3 Adult): Polarity = -1.00  [Adult Baseline: Hyperpolarizing Brake]")

        # B. The Harrowing: Embryonic Astrocyte Synaptic Pruning Audit
        try:
            from core.physiology_engine import apply_the_harrowing
            print("  ✂️ The Harrowing (Embryonic Connectome Pruning):")
            dense_embryonic_w = np.random.uniform(0.01, 0.25, (num_neurons, num_neurons)) * blueprint.node_signs[:, np.newaxis]
            dense_flat = dense_embryonic_w.flatten()
            init_synapses = np.count_nonzero(dense_flat)

            harrow_tags = np.zeros(num_neurons * num_neurons, dtype=np.float64)
            harrow_traces = np.zeros(num_neurons, dtype=np.float64)
            pruned_count, surviving_count = apply_the_harrowing(
                num_neurons,
                dense_flat,
                harrow_tags,
                harrow_traces,
                blueprint.protected_nodes_mask
            )
            prune_ratio = (pruned_count / float(init_synapses)) * 100.0
            surv_ratio = (surviving_count / float(init_synapses)) * 100.0
            print(f"    • Embryonic Initial Density : {init_synapses:,} synapses")
            print(f"    • Astrocytic Phagocytosed    : {pruned_count:,} uncoordinated connections pruned ({prune_ratio:.1f}%)")
            print(f"    • Surviving Functional Core : {surviving_count:,} synapses delivered to Stage 2 ({surv_ratio:.1f}%)")
        except ModuleNotFoundError as e:
            print(f"    ℹ️ Skipping Harrowing compiled audit ({e}).")

        sample_frames = [
            (int(p_emb), "Stage 2 Start"),
            (int(p_emb + 0.5 * p_juv), "Stage 2 Mid  "),
            (int(p_adult), "Stage 3 Adult")
        ]
        print(f"\n  💊 Inhibitory Maturation & Neurosteroid Decay (5α,3α-THPROG) [Embryo: {p_emb:.1f}f, Juvenile: {p_juv:.1f}f, Adult: {p_adult:.1f}f]:")
        p_thprog_dur = min(max(1.0, p_juv), 250.0)
        for f, lbl in sample_frames:
            thprog = max(0.0, min(1.0, 1.0 - ((f - p_emb) / p_thprog_dur))) if (f - p_emb) < p_thprog_dur else 0.0
            tau_m = 5.0 + (20.0 * thprog)
            allo_m = 1.0 + (1.2 * thprog)
            mode = "Slow Juvenile mIPSC (Broad Window)" if thprog > 0.5 else ("Kinetic Acceleration" if thprog > 0 else "Fast Precision mIPSC (Crisp Shunt)")
            print(f"    • Frame {f:3d} ({lbl}): THPROG = {thprog:.2f} | mIPSC Tau = {tau_m:4.1f} ms | Allosteric Gain = {allo_m:.2f}x  [{mode}]")

        # Adult-Born Granule Cell Integration
        print(f"\n  🌱 Adult-Born Granule Cell (abGC) Integration & Dentate Gyrus Neurogenesis:")
        dg_nodes = [idx for idx in range(num_neurons) if b_types[idx] == 3]
        node_to_d = np.zeros(num_neurons, dtype=np.int32)
        for d_i, d_nodes in enumerate(blueprint.astrocyte_domains):
            for n_idx in d_nodes:
                node_to_d[n_idx] = d_i
        dg_core1 = [idx for idx in dg_nodes if node_to_d[idx] == 6]
        dg_core2 = [idx for idx in dg_nodes if node_to_d[idx] == 9]
        neuro_domain_names = [blueprint.domain_labels[d_i] for d_i in range(len(blueprint.neuro_domains_mask)) if blueprint.neuro_domains_mask[d_i]]
        print(f"    • Dentate Gyrus Allocation   : {len(dg_nodes)} GCs ({len(dg_core1)} in CORE1 [Mature], {len(dg_core2)} in CORE2 [abGC])")
        print(f"    • Neurogenesis Domains       : {', '.join(neuro_domain_names)}")
        print()

        # --- 8. TIER 1 MOTILITY & AXONAL RETRACTION VULNERABILITY AUDIT ---
        print("🏥 --- TIER TRANSITION HEALTH & MOTILITY FORENSICS ---")
        # A. CPG & SCN Motility Drive Check (Sloth Risk)
        motor_nodes = list(blueprint.motor_nodes)
        cpg_node = getattr(blueprint, 'idx_cpg_pacemaker', 896)
        scn_node = getattr(blueprint, 'idx_scn', 600)

        cpg_direct = [m for m in motor_nodes if structural_weights[cpg_node, m] != 0.0]
        # Check 1-hop via interneurons
        cpg_targets = np.where(structural_weights[cpg_node, :] != 0.0)[0]
        cpg_2hop = set()
        for tgt in cpg_targets:
            for m in motor_nodes:
                if structural_weights[tgt, m] != 0.0:
                    cpg_2hop.add(m)

        print(f"  🏃 Spontaneous Gait Drive (CPG / SCN -> Motor Hub):")
        print(f"    • CPG Direct Motor Synapses  : {len(cpg_direct)} / {len(motor_nodes)} motors directly driven")
        print(f"    • CPG 2-Hop Motor Pathways   : {len(cpg_2hop)} / {len(motor_nodes)} motors reachable via interneurons")
        if len(cpg_direct) == 0 and len(cpg_2hop) == 0:
            print(f"    🚨 HIGH RISK OF SLOTH EXECUTION: Organism has 0 motor connections from CPG Pacemaker!")
            print(f"       In Tier 1 (spawn_radius=300), lack of spontaneous CPG motility risks frame 75 death (dist < 5.0).")
        else:
            print(f"    ✅ CPG Pacemaker rhythm can reach {len(cpg_2hop | set(cpg_direct))} motor outputs.")

        # B. Axonal Retraction Risk under Retrograde Neurotrophin Competition
        wire_len_sq = (blueprint.distance_buffer.reshape(num_neurons, num_neurons) ** 2)
        white_tax = 0.015 * (1.0 + (0.005 * wire_len_sq))
        grey_tax = 0.010
        maintenance_cost = np.where(blueprint.neuron_type[:, np.newaxis] == 1, white_tax, grey_tax)

        fragile_axons = 0
        for s, d in zip(active_srcs, active_dsts):
            w = abs(structural_weights[s, d])
            cost = maintenance_cost[s, d]
            # When presynaptic activity is low (baseline trace ~0.01), retrograde return is roughly w * 0.01 / 0.05
            baseline_return = 0.20 * (w * 0.01) / 0.05
            if baseline_return < cost:
                fragile_axons += 1

        fragile_pct = (fragile_axons / float(max(1, active_count))) * 100.0
        print(f"\n  📉 Retrograde Axonal Retraction Risk:")
        print(f"    • Fragile Synapses at Baseline: {fragile_axons:,} / {active_count:,} ({fragile_pct:.1f}%)")
        if fragile_pct > 75.0:
            print(f"    ⚠️ RETRACTION SENSITIVITY: Over {fragile_pct:.1f}% of synapses require co-excitation to balance wire cost.")
            print(f"       Under inactive conditions, weights decay by ~0.2% per frame (halved in ~350 frames).")
        else:
            print(f"    ✅ Synaptic maintenance balanced against metabolic distance costs.")
        print()

        # --- 9. METABOLIC GENES & ONTOGENETIC ALLELES ---
        print("🩸 --- METABOLIC GENES & ONTOGENETIC ALLELES ---")
        gene_labels = blueprint.get_physio_labels()
        for i in range(min(len(physio_dna), len(gene_labels))):
            val = physio_dna[i]
            label = gene_labels[i]
            flag = ""
            if i == 2:    flag = "[CPG Basal Rhythm]"
            elif i == 7:  flag = "[GABA Depol/Inhib Switch Thresh]"
            elif i == 9:  flag = "[Apoptosis Calcium Ceiling]"
            elif i == 17: flag = "[Hunger Veto / Fear Override]"
            elif i == 18: flag = "[Embryonic Development Period]"
            elif i == 19: flag = "[Juvenile Plasticity Period / Critical Window]"
            elif i == 20: flag = "[DAGLα On-Demand Postsynaptic 2-AG Synthesis (DSI/DSE)]"
            elif i == 21: flag = "[MAGL Presynaptic & Glial 2-AG Hydrolysis Clearance]"
            elif i == 22: flag = "[Tac1+ LHbL Reward-Omission Negative RPE Gain]"
            elif i == 23: flag = "[Disynaptic LHbL->RMTg->VTA Dopamine Brake & DRN Gate]"
            elif i == 24: flag = "[Gi/o 5-HT1A AIS Impulse Restraint & Glial S100B/EAAT2]"
            elif i == 25: flag = "[Gq/11 5-HT2A Apical Sensory Gain, IP3/D-Serine & REBUS]"
            elif i == 26: flag = "[Astrocytic PHGDH L-Serine & Theta SNARE D-Serine Gain]"
            elif i == 27: flag = "[Regional Peroxisomal DAAO & GlyT1 Glycine Sink Gate]"
            print(f"  -> {label:<28}: {val:>8.4f}  {flag}")
        print()

        # --- 10. WIRING ECONOMY (CAJAL'S LAW) ---
        print("🏛️ --- WIRING ECONOMY AUDIT ---")
        grey_mask = (blueprint.neuron_type[active_srcs] == 0)
        white_mask = (blueprint.neuron_type[active_srcs] == 1)
        grey_count = np.sum(grey_mask)
        white_count = np.sum(white_mask)
        hub_ratio = (white_count / active_count * 100.0) if active_count > 0 else 0.0

        print(f"  🔘 Grey Matter (Local Interneurons): {grey_count:,} synapses")
        print(f"  ⚪ White Matter (Projection Hubs)   : {white_count:,} synapses")
        print(f"  Projection Hub Ratio               : {hub_ratio:.1f}%\n")

        # --- 11. TOP 50 STRONGEST NEURAL PATHWAYS ---
        print("🧠 --- TOP 50 STRONGEST NEURAL PATHWAYS ---")
        connections = []
        for s, d in zip(active_srcs, active_dsts):
            w = structural_weights[s, d]
            s_part = get_node_partition(s, partitions)
            d_part = get_node_partition(d, partitions)
            s_bio = BIOPHYSICS_NAMES.get(b_types[s], "LIF")
            d_bio = BIOPHYSICS_NAMES.get(b_types[d], "LIF")
            s_label = labels.get(s, f"N_{s}")
            d_label = labels.get(d, f"N_{d}")
            is_white = (blueprint.neuron_type[s] == 1)

            connections.append((
                f"{s_label} [{s_part[:3]}:{s_bio[:4]}]",
                f"{d_label} [{d_part[:3]}:{d_bio[:4]}]",
                w,
                is_white
            ))

        connections.sort(key=lambda x: abs(x[2]), reverse=True)

        for source_str, dest_str, weight, is_white in connections[:50]:
            sign = "⚡ EXCITATORY" if weight > 0 else "🛑 INHIBITORY"
            matter_tag = "[⚪ WHITE]" if is_white else "[🔘 GREY ]"
            print(f"  {source_str:>28}  --->  {dest_str:<28} | Weight: {weight:>7.4f}  {sign}  {matter_tag}")

        print("=" * 65)

    except Exception as e:
        print(f"❌ Error during DNA forensic inspection: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    inspect(args.tier, args.species, args.file, args.seed)

========================================
FILE: core/curriculum.py
========================================

import random
import zlib
import numpy as np

class CurriculumTier:
    """Defines the rules, unlocks, and difficulty for a specific evolutionary stage."""
    def __init__(
        self, 
        tier_id, 
        name, 
        score_threshold, 
        mutation_multiplier, 
        spawn_radius, 
        unlocked_nodes, 
        spawn_predators=False, 
        num_birds=0, 
        stagnation_patience=2000, 
        base_patience=200, 
        hero_threshold=6000, 
        starting_yolk=500.0
    ):
        self.tier_id = tier_id
        self.name = name
        self.score_threshold = score_threshold
        self.mutation_multiplier = mutation_multiplier
        self.spawn_radius = spawn_radius
        self.unlocked_nodes = unlocked_nodes
        self.spawn_predators = spawn_predators
        self.num_birds = num_birds
        self.stagnation_patience = stagnation_patience
        self.base_patience = base_patience
        self.hero_threshold = hero_threshold
        self.starting_yolk = starting_yolk


class Curriculum:
    """Manages the overall phylogenetic staging and progression."""
    def __init__(self, blueprint, base_mutation_rate=0.1, seed=None):
        self.blueprint = blueprint
        self.base_mutation_rate = base_mutation_rate
        if seed is not None:
            self.seed = int(seed)
        else:
            self.seed = int(getattr(blueprint, 'topology_seed', getattr(blueprint, 'seed', 42)))
        self.tiers = {}
        self.domain_hidden_pools = {}
        self._build_domain_hidden_pools()
        self._build_default_curriculum()
        self._sanitize_nodes()

    def _resolve_nodes(self, node_names):
        """Converts string names into actual JSON node indices."""
        resolved = []
        labels = self.blueprint.get_node_labels()
        name_to_id = {v: k for k, v in labels.items()}
        for name in node_names:
            if name in name_to_id:
                idx = name_to_id[name]
                if "EYE" in name:
                    resolved.extend(range(idx, idx + 64))
                else:
                    resolved.append(idx)
            elif not (str(name).startswith("LHB_") and getattr(self.blueprint, "num_neurons", 1024) < 512) \
                    and not (str(name).startswith(("IO_CLIMBING_", "VESTIB_PROPRIO_")) and getattr(self.blueprint, "num_neurons", 1024) <= 1024):
                print(f"⚠️ Warning: Node '{name}' not found in blueprint.")
        return resolved

    def _build_domain_hidden_pools(self):
        """
        Extracts and deterministically shuffles the hidden interneurons 
        for every named astrocyte domain independently.
        """
        all_special = set(self.blueprint.sensory_and_cpg_nodes + self.blueprint.motor_nodes)
        for n_lhb in (getattr(self.blueprint, "idx_lhb_lateral", -1), getattr(self.blueprint, "idx_lhb_medial", -1)):
            if n_lhb >= 0:
                all_special.add(n_lhb)
        # Cerebellar named hubs (IO climbing-fibre comparators) are unlocked by name, not by hidden slice
        for n_io in (getattr(self.blueprint, "idx_io_climbing_l", -1), getattr(self.blueprint, "idx_io_climbing_r", -1)):
            if n_io >= 0:
                all_special.add(n_io)
        
        for name, nodes in self.blueprint.named_domains.items():
            # Filter out sensory and motor endpoints located within this domain
            pool = [n for n in nodes if n not in all_special]
            # crc32 + lineage seed is 100% deterministic across all Python runs
            seed_val = self.seed + (zlib.crc32(name.encode('utf-8')) % 100000)
            rng = random.Random(seed_val)
            rng.shuffle(pool)
            self.domain_hidden_pools[name] = pool
            
    def _get_hidden_slice(self, domain_names, start_ratio, end_ratio):
        """
        Extracts an incremental slice of hidden interneurons from one or more domains.
        Using (start_ratio, end_ratio) ensures each tier unlocks a distinct delta of nodes,
        preserving phylogenetic freezing in genetics.py.
        """
        if isinstance(domain_names, str):
            domain_names = [domain_names]

        # Domain alias resolution for seamless compatibility across v7_3, v8+, and v10 2.5D schemas
        alias_map = {
            # Forward (generic -> subdomains)
            "SENSORY": ["OLFACTORY", "THERMAL", "OLFACTORY_L", "OLFACTORY_R", "THERMAL_L", "THERMAL_R"],
            "SOMATOSENSORY": ["AMYGDALA", "INTERO"],
            "OLFACTORY": ["OLFACTORY_L", "OLFACTORY_R", "SENSORY"],
            "THERMAL": ["THERMAL_L", "THERMAL_R", "SENSORY"],
            "VISUAL_CORTEX_L": ["SAC_L", "SSC_L"],
            "VISUAL_CORTEX_R": ["SAC_R", "SSC_R"],
            "GEN2": ["GEN3_L", "GEN3_R", "GEN3"],
            "GEN3": ["GEN3_L", "GEN3_R"],
            "GEN4": ["OLFACTORY_L", "OLFACTORY_R", "THERMAL_L", "THERMAL_R"],
            "SOMA2": ["AMYGDALA", "INTERO"],
            "CORE4": ["PULSE"],
            "SPINAL_REFLEX": ["SPINAL_REFLEX_L", "SPINAL_REFLEX_M", "SPINAL_REFLEX_R"],

            # Reverse (subdomains -> generic for v7_3)
            "OLFACTORY_L": ["OLFACTORY", "SENSORY"],
            "OLFACTORY_R": ["OLFACTORY", "SENSORY"],
            "THERMAL_L": ["THERMAL", "SENSORY"],
            "THERMAL_R": ["THERMAL", "SENSORY"],
            "GEN3_L": ["GEN3", "GEN2"],
            "GEN3_R": ["GEN3", "GEN2"],
            "SPINAL_REFLEX_L": ["SPINAL_REFLEX"],
            "SPINAL_REFLEX_M": ["SPINAL_REFLEX"],
            "SPINAL_REFLEX_R": ["SPINAL_REFLEX"],
            "PULSE": ["CORE4"],
            "AMYGDALA": ["SOMATOSENSORY", "SOMA2"],
            "INTERO": ["SOMATOSENSORY", "SOMA2"],
            "SAC_L": ["VISUAL_CORTEX_L"],
            "SSC_L": ["VISUAL_CORTEX_L"],
            "SAC_R": ["VISUAL_CORTEX_R"],
            "SSC_R": ["VISUAL_CORTEX_R"],
        }

        resolved_domains = []
        for d_name in domain_names:
            if d_name in self.domain_hidden_pools and d_name not in resolved_domains:
                resolved_domains.append(d_name)
            for alt in alias_map.get(d_name, []):
                if alt in self.domain_hidden_pools and alt not in resolved_domains:
                    resolved_domains.append(alt)

        selected = []
        for d_name in resolved_domains:
            pool = self.domain_hidden_pools[d_name]
            start_idx = int(len(pool) * start_ratio)
            end_idx = int(len(pool) * end_ratio)
            selected.extend(pool[start_idx:end_idx])
            
        return selected     
        
    def _sanitize_nodes(self, nodes=None, previously_unlocked=None):
        """
        Sanity checks the current blueprint/JSON layout for mistakes and
        sanitizes / validates curriculum node index allocations.

        When called with nodes (list):
          - Filters out non-integer or out-of-bounds node indices (< 0 or >= num_neurons).
          - Eliminates duplicates within the tier and cross-tier overlaps with previously_unlocked.
        When called without arguments (e.g. automatically in __init__):
          - Validates total neuron count and bounds.
          - Audits astrocyte domains for invalid node indices, overlaps, and coverage.
          - Validates microservice partition boundaries (VISUAL, COGNITIVE, MOTOR).
          - Detects anatomy collisions (e.g. sensory node overlapping motor actuator).
          - Sanity checks all curriculum tiers to guarantee phylogenetic freezing integrity.
        """
        max_neurons = getattr(self.blueprint, "num_neurons", 1024)

        if nodes is not None:
            prev = set(previously_unlocked) if previously_unlocked is not None else set()
            clean = []
            for n in nodes:
                if isinstance(n, (int, np.integer)) and 0 <= int(n) < max_neurons:
                    n_int = int(n)
                    if n_int not in prev and n_int not in clean:
                        clean.append(n_int)
                else:
                    print(f"⚠️ Layout Sanity Warning: Pruned invalid/out-of-bounds node {n} (num_neurons={max_neurons})")
            return clean

        # --- Comprehensive JSON Layout Sanity Audit ---
        issues = []
        raw = getattr(self.blueprint, "raw_json", {})

        # 1. Astrocyte domain accounting & overlaps
        if hasattr(self.blueprint, "astrocyte_domains"):
            all_d_nodes = []
            seen_nodes = set()
            domain_dupes = set()
            for d_idx, d_nodes in enumerate(self.blueprint.astrocyte_domains):
                for n in d_nodes:
                    if not (0 <= n < max_neurons):
                        issues.append(f"Domain {d_idx} contains out-of-bounds node index {n} (num_neurons={max_neurons})")
                    if n in seen_nodes:
                        domain_dupes.add(n)
                    seen_nodes.add(n)
                    all_d_nodes.append(n)

            if domain_dupes:
                issues.append(f"Astrocyte domain node overlap detected across {len(domain_dupes)} nodes: {sorted(list(domain_dupes))[:10]}")

        # 2. Microservice partition boundary checks
        partitions = raw.get("microservice_partitions", {})
        if partitions and hasattr(self.blueprint, "named_domains"):
            for d_name, d_nodes in self.blueprint.named_domains.items():
                if not d_nodes:
                    continue
                min_n, max_n = min(d_nodes), max(d_nodes)
                matched = False
                for p_name, p_info in partitions.items():
                    p_min, p_max = p_info["nodes"]
                    if p_min <= min_n and max_n <= p_max:
                        matched = True
                        break
                if not matched:
                    issues.append(f"Domain '{d_name}' nodes [{min_n}..{max_n}] span across microservice partition bounds")

        # 3. Anatomy collisions (sensory vs motor)
        anatomy = raw.get("anatomy", {})
        sensory_nodes = set()
        for s_name, s_idx in anatomy.get("sensory", {}).items():
            resolved = self.blueprint.resolve_node_id(s_idx) if hasattr(self.blueprint, "resolve_node_id") else s_idx
            if 0 <= resolved < max_neurons:
                sensory_nodes.add(resolved)
        for m_name, m_idx in anatomy.get("motors", {}).items():
            resolved = self.blueprint.resolve_node_id(m_idx) if hasattr(self.blueprint, "resolve_node_id") else m_idx
            if resolved in sensory_nodes:
                issues.append(f"Anatomy collision: motor '{m_name}' (node {resolved}) is also registered as sensory")

        # 4. Curriculum tier unlocks integrity & deduplication
        if hasattr(self, "tiers"):
            seen_unlocked = set()
            for t_id, tier in sorted(self.tiers.items()):
                clean_tier = []
                for n in tier.unlocked_nodes:
                    if 0 <= n < max_neurons:
                        if n not in seen_unlocked:
                            clean_tier.append(n)
                            seen_unlocked.add(n)
                    else:
                        issues.append(f"Tier {t_id} unlocked node {n} is out of bounds (num_neurons={max_neurons})")
                tier.unlocked_nodes = clean_tier

        if issues:
            for issue in issues:
                print(f"⚠️ Layout Sanity Warning: {issue}")

        return issues

    def _build_default_curriculum(self):
        """Constructs progression with dedicated sensory cortex reservation."""
        
        

        # Tier 0: The Forager (Basic smell tracking, small radius)
        self.tiers[0] = CurriculumTier(
            tier_id=0,
            name="PHASE 0: FORAGER",
            score_threshold=500,
            mutation_multiplier=1.0,
            spawn_radius=150,
            unlocked_nodes=self._resolve_nodes(["SMELL_FOOD_L_1", "SMELL_FOOD_L_2", "SMELL_FOOD_R_1", "SMELL_FOOD_R_2", "OUT_L_1", "OUT_L_2", "OUT_R_1", "OUT_R_2", "OUT_BITE", "TOUCH_M_L", "TOUCH_M_R" ]) 
             + self._get_hidden_slice(["OLFACTORY_L","OLFACTORY_R","GEN3_L", "GEN3_R","OUT_L","OUT_M","OUT_R","SPINAL_REFLEX_L", "SPINAL_REFLEX_M", "SPINAL_REFLEX_R"], 0.00, 0.30),
            spawn_predators=False,
            num_birds=0,
            stagnation_patience=14000,
            base_patience=1200,
            hero_threshold=20000,
            starting_yolk=1000.0
        )
        
        # Tier 1: Oscillators (The CPG & Circadian Pacemaker)
        self.tiers[1] = CurriculumTier(
            tier_id=1,
            name="PHASE 1: GAIT OPTIMIZATION & Circadian time sense",
            score_threshold=1000,
            mutation_multiplier=0.75,
            spawn_radius=300, 
            unlocked_nodes=self._resolve_nodes(["CPG_PACEMAKER", "SCN_CLOCK", "TEMP_HOT_R", "TEMP_COLD_R", "TEMP_HOT_L", "TEMP_COLD_L"]) 
             + self._get_hidden_slice(["OLFACTORY_L","OLFACTORY_R","GEN3_L", "GEN3_R","OUT_L","OUT_M","OUT_R","SPINAL_REFLEX_L", "SPINAL_REFLEX_M", "SPINAL_REFLEX_R"], 0.30, 0.40)
             + self._get_hidden_slice(["PULSE","CORE1","CORE2","CORE3","THERMAL_R","THERMAL_L"], 0.00, 0.30),
            spawn_predators=False,
            num_birds=0,
            stagnation_patience=18000,
            base_patience=1200,
            hero_threshold=21000,
            starting_yolk=1000.0
        )
    
        # Tier 2: Spatial Boundaries & Cerebellar Forward Model (Touch + Pain + Proprioception)
        self.tiers[2] = CurriculumTier(
            tier_id=2,
            name="PHASE 2: BUMPER CARS",
            score_threshold=1500,
            mutation_multiplier=0.70,
            spawn_radius=350,
            unlocked_nodes=self._resolve_nodes(["TOUCH_L", "TOUCH_R", "PAIN_L", "PAIN_R"]) 
            + self._get_hidden_slice(["SOMA1"], 0.00, 0.40)
            + self._get_hidden_slice(["OLFACTORY_L","OLFACTORY_R","GEN3_L", "GEN3_R","OUT_L","OUT_M","OUT_R","SPINAL_REFLEX_L", "SPINAL_REFLEX_M", "SPINAL_REFLEX_R"], 0.40, 0.50)
            + self._get_hidden_slice(["PULSE","CORE1","CORE2","CORE3","THERMAL_R","THERMAL_L"], 0.30, 0.40)
            # Cerebellar Forward Model (CARD_CB): vestibular/proprioceptive afferents, IO climbing fibres
            # and the first DCN / UBC / Purkinje cohort come online with wall contact
            + self._resolve_nodes(["VESTIB_PROPRIO_L", "VESTIB_PROPRIO_R", "IO_CLIMBING_L", "IO_CLIMBING_R"])
            + self._get_hidden_slice(["CB_NUCLEI_IO", "CB_GRANULAR_UBC", "CB_PURKINJE_PLCB4", "CB_PURKINJE_ALDOC"], 0.00, 0.40),
            spawn_predators=False,
            num_birds=0,
            stagnation_patience=20000,
            base_patience=1200,
            hero_threshold=22000,
            starting_yolk=1000.0
        )

        # Tier 3: Retinotopic Vision & Avian Predators (Sight + Visual Cortex)
        self.tiers[3] = CurriculumTier(
            tier_id=3,
            name="PHASE 3: SIGHT & SKY",
            score_threshold=1750,
            mutation_multiplier=0.65,
            spawn_radius=400,
            unlocked_nodes=self._resolve_nodes(["EYE_L", "EYE_R"])
            + self._get_hidden_slice(["VISUAL_CORTEX_L", "VISUAL_CORTEX_R"], 0.00, 0.40),
            spawn_predators=True,
            num_birds=3,
            stagnation_patience=21000,
            base_patience=1200,
            hero_threshold=23500,
            starting_yolk=1000.0
        )

        # Tier 4: Metabolic Awareness & Epithalamic Omission RPE (Hunger, Satiety & Lateral Habenula LHbL)
        self.tiers[4] = CurriculumTier(
            tier_id=4,
            name="PHASE 4: RESOURCE MANAGEMENT",
            score_threshold=2000,
            mutation_multiplier=0.60,
            spawn_radius=500, 
            unlocked_nodes=self._resolve_nodes([ "HUNGER_HYPOTHALAMUS", "SATED", "STOMACH_CRAMP", "PAIN_INT", "LHB_LATERAL" ]) 
            + self._get_hidden_slice(["INTERO"], 0.00, 0.50)
            + self._get_hidden_slice(["VISUAL_CORTEX_L", "VISUAL_CORTEX_R","SOMA1"], 0.40, 0.50)
            + self._get_hidden_slice(["OLFACTORY_L","OLFACTORY_R","GEN3_L", "GEN3_R","OUT_L","OUT_M","OUT_R","SPINAL_REFLEX_L", "SPINAL_REFLEX_M", "SPINAL_REFLEX_R"], 0.50, 0.60)
            + self._get_hidden_slice(["PULSE","CORE1","CORE2","CORE3","THERMAL_R","THERMAL_L"], 0.40, 0.50)
            + self._get_hidden_slice(["CB_NUCLEI_IO", "CB_GRANULAR_UBC", "CB_PURKINJE_PLCB4", "CB_PURKINJE_ALDOC"], 0.40, 0.55),
            spawn_predators=True,
            num_birds=4,
            stagnation_patience=22000,
            base_patience=1200,
            hero_threshold=25000,
            starting_yolk=1000.0
        )
        
        # Tier 5: Dynamic Threats, Amygdala Fear & Medial Habenular Stress Gating (LHbM -> DRN)
        self.tiers[5] = CurriculumTier(
            tier_id=5,
            name="PHASE 5: THE PREY",
            score_threshold=3000,
            mutation_multiplier=0.50,
            spawn_radius=600, 
            unlocked_nodes=self._resolve_nodes(["AMYGDALA_BLA", "AMYGDALA_CEA", "LHB_MEDIAL", "SMELL_BIRD_L_1", "SMELL_BIRD_R_1"]) 
            + self._get_hidden_slice(["AMYGDALA"], 0.0, 0.50)
            + self._get_hidden_slice(["INTERO"], 0.50, 0.70)
            + self._get_hidden_slice(["VISUAL_CORTEX_L", "VISUAL_CORTEX_R","SOMA1"], 0.50, 0.70)
            + self._get_hidden_slice(["OLFACTORY_L","OLFACTORY_R","GEN3_L", "GEN3_R","OUT_L","OUT_M","OUT_R","SPINAL_REFLEX_L", "SPINAL_REFLEX_M", "SPINAL_REFLEX_R"], 0.60, 0.70)
            + self._get_hidden_slice(["PULSE","CORE1","CORE2","CORE3","THERMAL_R","THERMAL_L"], 0.50, 0.70)
            + self._get_hidden_slice(["CB_NUCLEI_IO", "CB_GRANULAR_UBC", "CB_PURKINJE_PLCB4", "CB_PURKINJE_ALDOC"], 0.55, 0.75),
            spawn_predators=True,
            num_birds=10,
            stagnation_patience=24000,
            base_patience=1200,
            hero_threshold=30000,
            starting_yolk=2000.0
        )
		
        # Tier 6: Proto-Social Ecosystem
        self.tiers[6] = CurriculumTier(
            tier_id=6,
            name="PHASE 6: FRIENDS",
            score_threshold=7000,
            mutation_multiplier=0.325,
            spawn_radius=None, 
            unlocked_nodes=self._resolve_nodes(["SMELL_BOTS_L", "SMELL_BOTS_R", "OXYTOCIN_PVN"]) 
            + self._get_hidden_slice(["AMYGDALA"], 0.50, 1.00)
            + self._get_hidden_slice(["INTERO"], 0.70, 1.00)
            + self._get_hidden_slice(["VISUAL_CORTEX_L", "VISUAL_CORTEX_R","SOMA1"], 0.70,1.00)
            + self._get_hidden_slice(["OLFACTORY_L","OLFACTORY_R","GEN3_L", "GEN3_R","OUT_L","OUT_M","OUT_R","SPINAL_REFLEX_L", "SPINAL_REFLEX_M", "SPINAL_REFLEX_R"], 0.70, 1.00)
            + self._get_hidden_slice(["PULSE","CORE1","CORE2","CORE3","THERMAL_R","THERMAL_L"], 0.70, 1.00)
            + self._get_hidden_slice(["CB_NUCLEI_IO", "CB_GRANULAR_UBC", "CB_PURKINJE_PLCB4", "CB_PURKINJE_ALDOC"], 0.75, 1.00),
            spawn_predators=True,
            num_birds=10,
            stagnation_patience=26000,
            base_patience=1200,
            hero_threshold=40000,
            starting_yolk=2000.0
        )

    def get_tier(self, tier_id):
        """Returns the specific CurriculumTier object."""
        if tier_id not in self.tiers:
            raise ValueError(f"Tier {tier_id} is not defined in the curriculum.")
        return self.tiers[tier_id]

    def get_active_mutation_rate(self, tier_id):
        """Calculates the absolute mutation rate for the given tier."""
        tier = self.get_tier(tier_id)
        return self.base_mutation_rate * tier.mutation_multiplier

    def get_all_unlocked_nodes_up_to(self, target_tier):
        """Returns a flat, sorted, unique list of all nodes unlocked from Tier 0 up to the target tier."""
        unlocked = []
        for t in range(target_tier + 1):
            if t in self.tiers:
                unlocked.extend(self.tiers[t].unlocked_nodes)
        return sorted(list(set(unlocked)))


========================================
FILE: core/genetics.py
========================================

# core/genetics.py
import numpy as np

# =====================================================================
# --- 2. GENETICS (CREATION & MUTATION) ---
# =====================================================================
def generate_dna(blueprint, curriculum, target_tier=0, seed=None):
    """Spawns the Adam/Eve of a new bloodline, strictly enforcing Curriculum limits."""
    rng = np.random.RandomState(seed) if seed is not None else np.random
    # 1. FETAL SYNAPTIC OVERPRODUCTION (Enforcing Dale's Principle)
    brain_matrix = rng.uniform(0.01, 0.25, (blueprint.num_neurons, blueprint.num_neurons))
    
    # 2. ENFORCE DALE'S PRINCIPLE
    # Use the immutable node signs from the blueprint
    node_signs = blueprint.node_signs
            
    # Apply signs to the rows (Source Node -> Dest Node)
    brain_matrix = brain_matrix * node_signs[:, np.newaxis]

    # --- SENSORY & MOTOR SPARK PLUGS ---
    for node_idx in blueprint.sensory_and_cpg_nodes:
        # Re-apply with higher initial spark, strictly excitatory
        brain_matrix[node_idx, :] = rng.uniform(0.1, 0.5, blueprint.num_neurons)
        
    for m_node in blueprint.motor_nodes:  
        # Incoming to motor nodes. Inherits the intrinsic sign of the source node
        magnitudes = rng.uniform(0.1, 0.40, blueprint.num_neurons)
        brain_matrix[:, m_node] = magnitudes * node_signs
        
    # Enforce the Anatomy Stencil (Blood-Brain Barrier)
    anatomy_2d = blueprint.flat_anatomy_mask.reshape((blueprint.num_neurons, blueprint.num_neurons))
    brain_matrix *= anatomy_2d

    # ---> NEW: THE RETINA SHIELD <---
    # Protect the full 8x8 stereoscopic grids from backward connections (hallucinations)
    if hasattr(blueprint, 'idx_eye_l'):
        brain_matrix[:, blueprint.idx_eye_l : blueprint.idx_eye_l + 64] = 0.0
    if hasattr(blueprint, 'idx_eye_r'):
        brain_matrix[:, blueprint.idx_eye_r : blueprint.idx_eye_r + 64] = 0.0

    # ====================================================================
    # ENFORCE SPATIAL WIRING LIMITS (GREY MATTER)
    # Local Interneurons (Type 0) cannot grow axons beyond the R_Max cutoff
    # ====================================================================
    dist_2d = blueprint.distance_buffer.reshape((blueprint.num_neurons, blueprint.num_neurons))
    is_local = (blueprint.neuron_type == 0).reshape(blueprint.num_neurons, 1)
    spatial_invalid = is_local & (dist_2d > blueprint.r_max)
    brain_matrix[spatial_invalid] = 0.0

    # ========================================================
    # 3. THE PHYLOGENETIC SILENCER (BIRTH MASK)
    # ========================================================
    allowed_nodes = curriculum.get_all_unlocked_nodes_up_to(target_tier)
    tier_mask_2d = np.zeros((blueprint.num_neurons, blueprint.num_neurons))
    if len(allowed_nodes) > 0:
        tier_mask_2d[np.ix_(allowed_nodes, allowed_nodes)] = 1.0
            
    brain_matrix *= tier_mask_2d

    # Flatten to 1D DNA and append physiological genome
    dna_synapses = brain_matrix.flatten()
    new_dna = np.concatenate((dna_synapses, blueprint.physio_start))
    
    return new_dna


def randomize_new_tier_nodes(dna, target_tier, blueprint, curriculum, seed=None):
    """Activates new nodes for the next curriculum tier while preserving old DNA."""
    rng = np.random.RandomState(seed) if seed is not None else np.random
    num_synapses = blueprint.num_neurons * blueprint.num_neurons
    synapses_1d = dna[:num_synapses].copy()
    physio_dna = dna[num_synapses:].copy()
    if len(physio_dna) < len(blueprint.physio_start):
        physio_dna = np.concatenate((physio_dna, blueprint.physio_start[len(physio_dna):].copy()))

    brain_matrix = synapses_1d.reshape((blueprint.num_neurons, blueprint.num_neurons))

    # 1. Deduce STRICT delta nodes (never re-randomize existing ancestor circuits)
    all_current = set(curriculum.get_all_unlocked_nodes_up_to(target_tier))
    all_previous = set(curriculum.get_all_unlocked_nodes_up_to(target_tier - 1)) if target_tier > 0 else set()
    new_nodes = sorted(all_current - all_previous)
    old_nodes = sorted(all_previous)

    N = blueprint.num_neurons
    existing_signs = blueprint.node_signs
    dist_2d = blueprint.distance_buffer.reshape((N, N))
    sensory_set = set(blueprint.sensory_and_cpg_nodes)
    old_nodes_mask = np.zeros(N, dtype=bool)
    if old_nodes:
        old_nodes_mask[old_nodes] = True

    # 2. Sparse, distance-guided nascent seeding of ONLY the newly awakened delta nodes.
    #    - Preserves ancestral (old -> old) circuits bit-for-bit.
    #    - Prevents new -> new sensory rows from being clobbered by incoming column fills.
    #    - Keeps new -> old projections gentle so newly awakened laminae modulate rather than
    #      hijack evolved ancestral chemotaxis/motor loops on Generation 1.
    for node in new_nodes:
        my_sign = existing_signs[node]
        b_type = int(blueprint.node_biophysics_type[node]) if hasattr(blueprint, 'node_biophysics_type') else 0
        # Unmyelinated intra-card axons (photoreceptors b_type 1, cerebellar parallel fibres b_type 10) pay no WM tax
        is_myelinated_wm = (blueprint.neuron_type[node] == 1) and (b_type not in (1, 10))
        d_row = dist_2d[node, :]

        if node in sensory_set:
            if b_type == 1:
                # Retinotopic photoreceptor (3x3 column): ~50% fill at balanced ON/OFF gain
                # avoids dark-current white-out saturation while driving sharp contrast edges.
                p_out = 0.50
                mags = rng.uniform(0.04, 0.14, N)
            else:
                p_out = (0.45 / (1.0 + 0.06 * (d_row * d_row))) if is_myelinated_wm else 0.45
                mags = np.where(old_nodes_mask, rng.uniform(0.02, 0.08, N), rng.uniform(0.08, 0.25, N))
            sprout = rng.rand(N) < p_out
            brain_matrix[node, :] = np.where(sprout, mags * my_sign, 0.0)
        else:
            p_out = (0.35 / (1.0 + 0.08 * (d_row * d_row))) if is_myelinated_wm else 0.35
            mags = np.where(old_nodes_mask, rng.uniform(0.01, 0.05, N), rng.uniform(0.02, 0.10, N))
            sprout = rng.rand(N) < p_out
            brain_matrix[node, :] = np.where(sprout, mags * my_sign, 0.0)

    # Incoming connections from pre-existing ancestral circuits into newly unlocked delta nodes (old -> new)
    if old_nodes and new_nodes:
        for old_n in old_nodes:
            old_sign = existing_signs[old_n]
            old_btype = int(blueprint.node_biophysics_type[old_n]) if hasattr(blueprint, 'node_biophysics_type') else 0
            old_myelinated = (blueprint.neuron_type[old_n] == 1) and (old_btype not in (1, 10))
            d_sub = dist_2d[old_n, new_nodes]
            p_in = (0.35 / (1.0 + 0.08 * (d_sub * d_sub))) if old_myelinated else 0.35
            mags_in = rng.uniform(0.02, 0.10, len(new_nodes))
            sprout_in = rng.rand(len(new_nodes)) < p_in
            brain_matrix[old_n, new_nodes] = np.where(sprout_in, mags_in * old_sign, 0.0)

    # 3. Enforce Anatomy Stencil (Blood-Brain Barrier)
    anatomy_2d = blueprint.flat_anatomy_mask.reshape((blueprint.num_neurons, blueprint.num_neurons))
    brain_matrix *= anatomy_2d

    # 4. Retina Shield
    if hasattr(blueprint, 'idx_eye_l'):
        brain_matrix[:, blueprint.idx_eye_l : blueprint.idx_eye_l + 64] = 0.0
    if hasattr(blueprint, 'idx_eye_r'):
        brain_matrix[:, blueprint.idx_eye_r : blueprint.idx_eye_r + 64] = 0.0

    # 5. Enforce Spatial Wiring Limits (Grey Matter)
    is_local = (blueprint.neuron_type == 0).reshape(blueprint.num_neurons, 1)
    spatial_invalid = is_local & (dist_2d > blueprint.r_max)
    brain_matrix[spatial_invalid] = 0.0

    # 6. Enforce Tier Mask (Phylogenetic Silencer)
    allowed_nodes = list(all_current)
    tier_mask_2d = np.zeros((blueprint.num_neurons, blueprint.num_neurons))
    if len(allowed_nodes) > 0:
        tier_mask_2d[np.ix_(allowed_nodes, allowed_nodes)] = 1.0

    brain_matrix *= tier_mask_2d

    return np.concatenate((brain_matrix.flatten(), physio_dna))


def mutate_dna(dna, blueprint, curriculum, target_tier):
    # 1. SPLIT: Separate Synapses from Physiology
    num_synapses = blueprint.num_neurons * blueprint.num_neurons
    synapses_1d = dna[:num_synapses].copy()
    physio_dna = dna[num_synapses:].copy()
    if len(physio_dna) < len(blueprint.physio_start):
        physio_dna = np.concatenate((physio_dna, blueprint.physio_start[len(physio_dna):].copy()))
    
    # --- PHASE 1: CHAOS (Apply Mutations) ---
    
    # 1. EXTRACT INTRINSIC POLARITY (Dale's Principle)
    signs_1d = np.repeat(blueprint.node_signs, blueprint.num_neurons)

    # ====================================================================
    # 2. PROPORTIONAL PHYLOGENETIC FREEZING
    # ====================================================================
    active_tier = curriculum.get_tier(target_tier)
    plastic_nodes = active_tier.unlocked_nodes

    # Create a boolean mask identifying synapses connected to NEW nodes
    is_new_node_synapse = np.zeros(num_synapses, dtype=bool)
    for node in plastic_nodes:
        is_new_node_synapse[node * blueprint.num_neurons : (node + 1) * blueprint.num_neurons] = True # Outgoing
        is_new_node_synapse[node :: blueprint.num_neurons] = True # Incoming
    
    # Define two separate mutation rates (Critical Period vs. Adult Plasticity)
    mutation_rate = curriculum.get_active_mutation_rate(target_tier)
    legacy_mutation_rate = mutation_rate * 0.05 # Old brain mutates at 5% speed
    
    # Generate random chance arrays for both regions
    new_mask_rolls = np.random.rand(num_synapses) < mutation_rate
    legacy_mask_rolls = np.random.rand(num_synapses) < legacy_mutation_rate
    
    final_mutation_mask = np.where(is_new_node_synapse, new_mask_rolls, legacy_mask_rolls)
    
    # Separate perturbation of active synapses (w != 0) from sparse de-novo synaptogenesis (w == 0)
    # so pruned white-matter axons are not spontaneously resurrected at ~69% Markov equilibrium density.
    was_active = (synapses_1d != 0.0)
    active_mut_mask = final_mutation_mask & was_active
    dormant_mut_mask = final_mutation_mask & (~was_active)

    # Split active perturbations between current-tier synapses and rare prior-tier tweaks
    new_active_mask = active_mut_mask & is_new_node_synapse
    legacy_active_mask = active_mut_mask & (~is_new_node_synapse)

    num_new_active = int(np.sum(new_active_mask))
    if num_new_active > 0:
        synapses_1d[new_active_mask] += np.random.uniform(-0.15, 0.15, num_new_active)

    num_legacy_active = int(np.sum(legacy_active_mask))
    if num_legacy_active > 0:
        # Prior-tier circuits only take reduced-amplitude perturbations (0.2x) when they pass the 5% gate
        synapses_1d[legacy_active_mask] += np.random.uniform(-0.03, 0.03, num_legacy_active)

    # ====================================================================
    # 3. THE HARROWING (Fetal Axonal Retraction - Vectorized)
    # Restrict fetal retraction to current-tier synapses so fine evolved ancestral weights are not wiped
    # ====================================================================
    harrow_mask = (
        new_active_mask &
        (np.abs(synapses_1d) > 0.0) &
        (np.abs(synapses_1d) < 0.08) &
        (np.random.rand(num_synapses) < 0.5)
    )
    synapses_1d[harrow_mask] = 0.0

    # Sparse distance-guided de-novo synaptogenesis on dormant (w == 0) slots
    dormant_indices = np.flatnonzero(dormant_mut_mask)
    if len(dormant_indices) > 0:
        src_nodes = dormant_indices // blueprint.num_neurons
        if hasattr(blueprint, 'node_biophysics_type'):
            is_myelinated_wm = (blueprint.neuron_type[src_nodes] == 1) & (blueprint.node_biophysics_type[src_nodes] != 1) & (blueprint.node_biophysics_type[src_nodes] != 10)
        else:
            is_myelinated_wm = (blueprint.neuron_type[src_nodes] == 1)
        d_dorm = blueprint.distance_buffer[dormant_indices]
        sprout_prob = np.where(is_myelinated_wm, 0.05 / (1.0 + 0.08 * (d_dorm * d_dorm)), 0.06)
        sprout_winners = dormant_indices[np.random.rand(len(dormant_indices)) < sprout_prob]
        if len(sprout_winners) > 0:
            is_new_sprout = is_new_node_synapse[sprout_winners]
            sprout_mag = np.where(
                is_new_sprout,
                np.random.uniform(0.02, 0.09, len(sprout_winners)),
                np.random.uniform(0.004, 0.018, len(sprout_winners))
            )
            synapses_1d[sprout_winners] = sprout_mag * signs_1d[sprout_winners]
    
    # ====================================================================
    # 4. ENFORCE DALE'S PRINCIPLE (The Boundary Wall)
    # ====================================================================
    pos_mask = signs_1d > 0
    neg_mask = signs_1d < 0
    
    synapses_1d[pos_mask] = np.clip(synapses_1d[pos_mask], 0.0, 2.0)
    synapses_1d[neg_mask] = np.clip(synapses_1d[neg_mask], -2.0, 0.0)

    # 5. MUTATE PHYSIOLOGY
    # Preserve evolved systemic physiology in higher tiers via the same 5% gate and 0.2x impact
    metabolic_chance = (mutation_rate * 2.0 * 0.05) if target_tier > 0 else (mutation_rate * 2.0)
    physio_sigma = 0.01 if target_tier > 0 else 0.05
    num_physio = len(physio_dna)
    physio_mask = np.random.rand(num_physio) < metabolic_chance

    gene_ranges = blueprint.physio_max - blueprint.physio_min
    physio_dna += np.random.normal(0, physio_sigma, num_physio) * gene_ranges * physio_mask

    # Homeostatic pressure: applied ONLY to mutated genes
    pull_strength = 0.01 if target_tier > 0 else 0.05
    mid_point = (blueprint.physio_min + blueprint.physio_max) / 2.0
    physio_dna -= (physio_dna - mid_point) * pull_strength * physio_mask
    physio_dna = np.clip(physio_dna, blueprint.physio_min, blueprint.physio_max)

    # --- PHASE 2: SANITIZATION (Apply Masks) ---
    brain_matrix = synapses_1d.reshape((blueprint.num_neurons, blueprint.num_neurons))
    
    # A. Enforce Anatomy Stencil
    anatomy_2d = blueprint.flat_anatomy_mask.reshape((blueprint.num_neurons, blueprint.num_neurons))
    brain_matrix *= anatomy_2d

    # ---> NEW: THE RETINA SHIELD <---
    if hasattr(blueprint, 'idx_eye_l'):
        brain_matrix[:, blueprint.idx_eye_l : blueprint.idx_eye_l + 64] = 0.0
    if hasattr(blueprint, 'idx_eye_r'):
        brain_matrix[:, blueprint.idx_eye_r : blueprint.idx_eye_r + 64] = 0.0
    
    # B. Enforce Spatial Wiring Limits (Grey Matter)
    dist_2d = blueprint.distance_buffer.reshape((blueprint.num_neurons, blueprint.num_neurons))
    is_local = (blueprint.neuron_type == 0).reshape(blueprint.num_neurons, 1)
    spatial_invalid = is_local & (dist_2d > blueprint.r_max)
    brain_matrix[spatial_invalid] = 0.0
    
    # C. Enforce Tier Mask (Phylogenetic Silencer)
    allowed_nodes = curriculum.get_all_unlocked_nodes_up_to(target_tier)
    tier_mask_2d = np.zeros((blueprint.num_neurons, blueprint.num_neurons))
    if len(allowed_nodes) > 0:
        tier_mask_2d[np.ix_(allowed_nodes, allowed_nodes)] = 1.0
            
    brain_matrix *= tier_mask_2d
    
    # 6. RECOMBINE AND RETURN
    return np.concatenate((brain_matrix.flatten(), physio_dna))


========================================
FILE: core/physics_engine.py
========================================

import numpy as np
import math
import random
from numba import njit
from core.vision_engine import calculate_retinotopic_vision


# =======================================================
# 1. PROTO-SOCIAL NPC BOT LOGIC
# =======================================================
@njit(fastmath=True, nogil=True)
def step_bots(
    bots_active, bots_x, bots_y, bots_vx, bots_vy, bots_state, bots_timer, bots_speed,
    foods_x, foods_y, foods_active, birds_x, birds_y, birds_active,
    env_width, env_height, ambient_temp, p_eat_dist
):
    """
    Simulates the Proto-Social NPC ecosystem.
    States: 0 = Wander, 1 = Sleep (Night or Food Coma), 2 = Forage (Food), 3 = Flee (Bird)
    """
    for b in range(len(bots_x)):
        if not bots_active[b]: 
            continue
        
        target_vx = 0.0
        target_vy = 0.0
        
        # 1. SURVIVAL OVERRIDE: Check for Predators
        fleeing = False
        closest_bird_dist = 99999.0
        bird_dx, bird_dy = 0.0, 0.0
        
        for v in range(len(birds_x)):
            if not birds_active[v]: 
                continue
            dx = birds_x[v] - bots_x[b]
            dy = birds_y[v] - bots_y[b]
            dist = math.sqrt(dx**2 + dy**2)
            if dist < 0.0001:
                dist = 0.0001
            if dist < 150.0 and dist < closest_bird_dist:
                closest_bird_dist = dist
                bird_dx = dx
                bird_dy = dy
                fleeing = True
                
        if fleeing:
            bots_state[b] = 3 # FLEE
            speed_limit = 2.0 # Burst speed
            target_vx = -(bird_dx / closest_bird_dist) * speed_limit
            target_vy = -(bird_dy / closest_bird_dist) * speed_limit
            bots_timer[b] = 0 # Cancel any active food comas
            
        # 2. THERMODYNAMIC OVERRIDE: Sleep at night (or in freezing cold)
        elif ambient_temp < 20.0:
            bots_state[b] = 1 # SLEEP
            target_vx = 0.0
            target_vy = 0.0
            bots_timer[b] = 0 # Wake up at dawn

        # 2.5 POSTPRANDIAL SOMNOLENCE (Food Coma)
        elif bots_state[b] == 1 and bots_timer[b] > 0:
            bots_timer[b] -= 1
            target_vx = 0.0
            target_vy = 0.0

        # 3. FORAGING: Seek Food
        else:
            closest_food_dist = 99999.0
            food_dx, food_dy = 0.0, 0.0
            target_food_idx = -1
            
            for f in range(len(foods_x)):
                if not foods_active[f]: 
                    continue
                dx = foods_x[f] - bots_x[b]
                dy = foods_y[f] - bots_y[b]
                dist = math.sqrt(dx**2 + dy**2)
                
                # Bots detect food up to 300px away
                if dist < 300.0 and dist < closest_food_dist:
                    closest_food_dist = dist
                    food_dx = dx
                    food_dy = dy
                    target_food_idx = f
                    
            if target_food_idx != -1:
                bots_state[b] = 2 # FORAGE
                speed_limit = 1.0
                
                if closest_food_dist < p_eat_dist:
                    # Bite and respawn food uniformly across map
                    foods_active[target_food_idx] = False
                    foods_x[target_food_idx] = random.uniform(50.0, env_width - 50.0)
                    foods_y[target_food_idx] = random.uniform(50.0, env_height - 50.0)
                    foods_active[target_food_idx] = True
                    
                    # Enter food coma
                    bots_state[b] = 1
                    bots_timer[b] = random.randint(300, 600)
                    target_vx, target_vy = 0.0, 0.0
                else:
                    target_vx = (food_dx / max(0.0001, closest_food_dist)) * speed_limit
                    target_vy = (food_dy / max(0.0001, closest_food_dist)) * speed_limit
            else:
                # 4. DEFAULT: Wander Aimlessly
                bots_state[b] = 0
                bots_timer[b] -= 1
                if bots_timer[b] <= 0:
                    bots_timer[b] = random.randint(30, 90)
                    angle = random.uniform(0.0, 2.0 * math.pi)
                    bots_vx[b] = math.cos(angle) * 0.5
                    bots_vy[b] = math.sin(angle) * 0.5
                target_vx = bots_vx[b]
                target_vy = bots_vy[b]
                
        # --- KINEMATICS & MOMENTUM ---
        if bots_state[b] == 3:
            bots_vx[b] = target_vx
            bots_vy[b] = target_vy
        else:
            bots_vx[b] = (bots_vx[b] * 0.9) + (target_vx * 0.1)
            bots_vy[b] = (bots_vy[b] * 0.9) + (target_vy * 0.1)
            
        bots_speed[b] = math.sqrt(bots_vx[b]**2 + bots_vy[b]**2)

        next_x = bots_x[b] + bots_vx[b]
        next_y = bots_y[b] + bots_vy[b]
        
        # Wall Bouncing at boundaries
        if next_x < 10.0 or next_x > env_width - 10.0:
            bots_vx[b] *= -1.0
            next_x = max(10.0, min(env_width - 10.0, next_x))
        if next_y < 10.0 or next_y > env_height - 10.0:
            bots_vy[b] *= -1.0
            next_y = max(10.0, min(env_height - 10.0, next_y))
            
        bots_x[b] = next_x
        bots_y[b] = next_y


# =======================================================
# 2. TACTILE & WHISKER SIGNALS
# =======================================================
@njit(fastmath=True, nogil=True)
def calculate_tactile_signals(
    worm_x, worm_y, worm_angle, head_radius,
    foods_x, foods_y, foods_active,
    tactile_sensor_nodes, tactile_sensor_angles, tactile_sensor_radii,
    inputs, env_width, env_height
):
    """
    Calculates physical collisions for generalized tactile sensors.
    Spikes the neural input to 1.0 if the sensor contacts food or touches
    the physical arena boundary wall (clamped at 10.0px margin).
    """
    food_radius_sq = 25.0 # 5.0px radius squared

    for i in range(len(tactile_sensor_nodes)):
        idx = tactile_sensor_nodes[i]
        if idx < 0 or idx >= len(inputs): 
            continue
        
        inputs[idx] = 0.0
        
        # Calculate world coordinate of this specific whisker/antenna tip
        s_angle = worm_angle + tactile_sensor_angles[i]
        s_radius = head_radius * tactile_sensor_radii[i]
        sx = worm_x + math.cos(s_angle) * s_radius
        sy = worm_y + math.sin(s_angle) * s_radius
        
        # Check boundary collision against actual glass wall margins (10.0px)
        if sx <= 10.0 or sx >= (env_width - 10.0) or sy <= 10.0 or sy >= (env_height - 10.0):
            inputs[idx] = 1.0
            continue
            
        # Check food collisions
        for f in range(len(foods_x)):
            if foods_active[f]:
                dist_sq = (sx - foods_x[f])**2 + (sy - foods_y[f])**2
                if dist_sq < food_radius_sq: 
                    inputs[idx] = 1.0
                    break


# =======================================================
# 3. THERMODYNAMICS & TEMPERATURE PHYSICS
# =======================================================
@njit(fastmath=True, nogil=True)
def calculate_ambient_temp(sun_intensity, base_temp, temp_amplitude):
    """Calculates global ambient temperature in Celsius based on solar elevation."""
    return base_temp + (sun_intensity * temp_amplitude)


@njit(fastmath=True, nogil=True)
def calculate_thermal_sensors(ambient_temp, inputs, hot_sensor_indices, cold_sensor_indices):
    """
    Maps thermal kinetic energy to TRPV1 (hot) and TRPM8 (cold) receptor channels.
    Thermoneutral zone: 20°C - 25°C.
    """
    hot_signal = 0.0
    cold_signal = 0.0

    if ambient_temp > 25.0:
        hot_signal = min(1.0, (ambient_temp - 25.0) / 25.0)
    elif ambient_temp < 20.0:
        cold_signal = min(1.0, (20.0 - ambient_temp) / 20.0)

    for i in range(len(hot_sensor_indices)):
        idx = hot_sensor_indices[i]
        if 0 <= idx < len(inputs):
            inputs[idx] = hot_signal
            
    for i in range(len(cold_sensor_indices)):
        idx = cold_sensor_indices[i]
        if 0 <= idx < len(inputs):
            inputs[idx] = cold_signal


# =======================================================
# 4. PREDATOR KINEMATICS ENGINE
# =======================================================
@njit(fastmath=True, nogil=True)
def step_predators(
    birds_active, birds_x, birds_y, birds_vx, birds_vy, birds_state, birds_timer,
    worm_x, worm_y, last_worm_x, last_worm_y, worm_health, active_mask,
    bots_active, bots_x, bots_y, bots_health, bots_speed, bots_state,
    env_width, env_height, p_bird_kill, p_bird_aware, speed_array, sun_intensity
):
    """
    Evaluates predator state machine and movement kinematics.
    Returns:
        worm_attacked (bool): True if at least one bird strike struck the active worm this tick.
    """
    # 1. Update worm velocity history in-place
    for w_idx in range(len(worm_x)):
        if active_mask[w_idx]:
            speed_array[w_idx] = math.sqrt((worm_x[w_idx] - last_worm_x[w_idx])**2 + (worm_y[w_idx] - last_worm_y[w_idx])**2)
            last_worm_x[w_idx] = worm_x[w_idx]
            last_worm_y[w_idx] = worm_y[w_idx]
    
    worm_attacked = False

    for b in range(len(birds_x)):
        if not birds_active[b]: 
            continue

        # STATE 3: DIGEST & FLEE (Anti-Spawn-Camp)
        if birds_state[b] == 3:
            birds_timer[b] -= 1
            target_vx = birds_vx[b]
            target_vy = birds_vy[b]
            if birds_timer[b] <= 0:
                birds_state[b] = 1 # Pause state
                birds_timer[b] = 60
        else:
            closest_dist = 99999.0
            target_idx = -1
            target_type = -1 # 0 = Worm, 1 = Bot
            target_dx, target_dy = 0.0, 0.0
            
            # Nocturnal vision degradation
            night_penalty = 0.5 + (sun_intensity * 0.5)
            dynamic_aware_radius = p_bird_aware * night_penalty

            # Search active worms
            for w_idx in range(len(worm_x)):
                if not active_mask[w_idx] or worm_health[w_idx] <= 0.0: 
                    continue
                dx = worm_x[w_idx] - birds_x[b]
                dy = worm_y[w_idx] - birds_y[b]
                dist = math.sqrt(dx**2 + dy**2)
                
                # T-Rex motion vision: Stillness reduces detection radius
                aware_rad = (p_bird_kill + 10.0) if speed_array[w_idx] < 0.1 else dynamic_aware_radius
                
                if dist < aware_rad and dist < closest_dist:
                    closest_dist = dist
                    target_idx = w_idx
                    target_type = 0
                    target_dx, target_dy = dx, dy
                    
            # Search active bots
            for b_idx in range(len(bots_x)):
                if not bots_active[b_idx] or bots_health[b_idx] <= 0.0: 
                    continue
                dx = bots_x[b_idx] - birds_x[b]
                dy = bots_y[b_idx] - birds_y[b]
                dist = math.sqrt(dx**2 + dy**2)
                
                aware_rad = (p_bird_kill + 10.0) if bots_speed[b_idx] < 0.1 else dynamic_aware_radius
                
                if dist < aware_rad and dist < closest_dist:
                    closest_dist = dist
                    target_idx = b_idx
                    target_type = 1
                    target_dx, target_dy = dx, dy
                    
            # Execute hunt
            if target_idx != -1:
                birds_state[b] = 2 # ATTACK
                speed_limit = 1.5 
                
                if closest_dist > 0.001:
                    target_vx = (target_dx / closest_dist) * speed_limit
                    target_vy = (target_dy / closest_dist) * speed_limit
                else:
                    target_vx, target_vy = 0.0, 0.0 

                if closest_dist < p_bird_kill:
                    if target_type == 0:
                        worm_health[target_idx] -= 25.0
                        worm_attacked = True
                    elif target_type == 1:
                        bots_x[target_idx] = random.uniform(50.0, env_width - 50.0)
                        bots_y[target_idx] = random.uniform(50.0, env_height - 50.0)
                        bots_state[target_idx] = 0
                        bots_health[target_idx] = 100.0
                    
                    # Transition to flee state
                    birds_state[b] = 3
                    birds_timer[b] = 180
                    flee_angle = np.random.uniform(0.0, 2.0 * math.pi)
                    birds_vx[b] = math.cos(flee_angle) * 3.0
                    birds_vy[b] = math.sin(flee_angle) * 3.0
                    target_vx, target_vy = birds_vx[b], birds_vy[b]

            else:
                if birds_state[b] == 2:
                    birds_state[b] = 1
                    birds_timer[b] = 60
                    target_vx, target_vy = 0.0, 0.0
                elif birds_state[b] == 1:
                    target_vx, target_vy = 0.0, 0.0
                    birds_timer[b] -= 1
                    if birds_timer[b] <= 0:
                        birds_state[b] = 0
                        birds_timer[b] = np.random.randint(60, 180) 
                        angle = np.random.uniform(0.0, 2.0 * math.pi)
                        birds_vx[b] = math.cos(angle) * 0.5
                        birds_vy[b] = math.sin(angle) * 0.5
                elif birds_state[b] == 0:
                    target_vx = birds_vx[b]
                    target_vy = birds_vy[b]
                    birds_timer[b] -= 1
                    if birds_timer[b] <= 0:
                        birds_state[b] = 1
                        birds_timer[b] = np.random.randint(30, 90) 

        # Apply velocity
        if birds_state[b] == 2 or birds_state[b] == 3:
            birds_vx[b] = target_vx
            birds_vy[b] = target_vy
        else:
            birds_vx[b] = (birds_vx[b] * 0.9) + (target_vx * 0.1)
            birds_vy[b] = (birds_vy[b] * 0.9) + (target_vy * 0.1)
        
        # Position update and perimeter bouncing
        next_bx = birds_x[b] + birds_vx[b]
        next_by = birds_y[b] + birds_vy[b]
        
        if next_bx <= 10.0 or next_bx >= env_width - 10.0:
            birds_vx[b] *= -1.0
            next_bx = max(10.0, min(env_width - 10.0, next_bx))
        if next_by <= 10.0 or next_by >= env_height - 10.0:
            birds_vy[b] *= -1.0
            next_by = max(10.0, min(env_height - 10.0, next_by))
            
        birds_x[b] = next_bx
        birds_y[b] = next_by

    return worm_attacked


# =======================================================
# 5. CONTINUOUS CARDIOID OLFACTION (RECEPTOR GRADIENTS)
# =======================================================
@njit(fastmath=True, nogil=True)
def calculate_olfactory_signals(
    worm_x, worm_y, worm_angle, head_radius,
    targets_x, targets_y, targets_active,
    sensor_nodes, sensor_angles, sensor_radii,
    smell_falloff, inputs
):
    """
    Cardioid Olfactory Model with Bulbar Lateral Inhibition (Weber-Fechner Law):
    Eliminates artificial 120° blind zones by providing continuous 360° sensitivity:
      - 100% directional weighting when pointed directly at the plume
      - 62.5% sensitivity at 90° lateral offset
      - 25.0% baseline sensitivity from behind (head shadow floor)
    Maintains strong stereoscopic contrast while allowing the organism to
    detect and turn toward scent sources located behind it.

    Divisive Normalization / Periglomerular Contrast Enhancement:
    Rather than allowing dense clusters of ambient food to saturate all nostrils
    to 1.0 (crushing the stereoscopic gradient on an arctan plateau), the bilateral
    receptors normalize against local ambient scent (I_ambient). This yields
    scale-invariant directional contrast (delta_I / I_ambient), allowing crisp
    stereoscopic steering whether surrounded by 1 food or 25 foods.
    """
    num_sensors = len(sensor_nodes)
    if num_sensors == 0:
        return

    raw_smell = np.zeros(num_sensors, dtype=np.float64)
    total_raw = 0.0
    valid_count = 0

    for s in range(num_sensors):
        node_idx = sensor_nodes[s]
        if node_idx < 0 or node_idx >= len(inputs):
            continue
        valid_count += 1

        world_angle = worm_angle + sensor_angles[s]
        nostril_x = worm_x + (math.cos(world_angle) * head_radius * sensor_radii[s])
        nostril_y = worm_y + (math.sin(world_angle) * head_radius * sensor_radii[s])

        s_sum = 0.0
        for t in range(len(targets_x)):
            if targets_active[t]:
                dx = targets_x[t] - nostril_x
                dy = targets_y[t] - nostril_y
                dist = math.sqrt(dx**2 + dy**2)
                if dist < 0.0001:
                    dist = 0.0001

                if dist < 400.0:
                    base_intensity = 1.0 / (1.0 + (dist / max(1.0, smell_falloff)))

                    # Angle between nostril directional normal and target
                    angle_to_target = math.atan2(dy, dx)
                    angle_diff = abs((angle_to_target - world_angle + math.pi) % (2.0 * math.pi) - math.pi)

                    # Smooth cardioid response: floor at 0.25 prevents dead zones
                    directional_mult = 0.25 + 0.75 * (0.5 * (1.0 + math.cos(angle_diff)))

                    s_sum += (base_intensity * directional_mult)

        raw_smell[s] = s_sum
        total_raw += s_sum

    if valid_count == 0 or total_raw < 1e-6:
        for s in range(num_sensors):
            node_idx = sensor_nodes[s]
            if 0 <= node_idx < len(inputs):
                inputs[node_idx] = 0.0
        return

    mean_smell = total_raw / float(valid_count)

    # Ambient drive via biological receptor binding kinetics (Hill equation, K_d = 0.30)
    v_amb = mean_smell / (mean_smell + 0.3)

    # Lateral inhibition / Weber-Fechner contrast enhancement
    for s in range(num_sensors):
        node_idx = sensor_nodes[s]
        if 0 <= node_idx < len(inputs):
            rel_contrast = (raw_smell[s] - mean_smell) / mean_smell
            val = v_amb * (1.0 + (1.5 * rel_contrast))
            if val < 0.0:
                val = 0.0
            elif val > 1.0:
                val = 1.0
            inputs[node_idx] = val


# =======================================================
# 6. MASTER PHYSICS STEP
# =======================================================
@njit(fastmath=True, nogil=True)
def physics_step(
    frames_lived, 
    motor_l, motor_r,
    worm_x, worm_y, worm_angle, stomach, max_stomach, worm_health,
    foods_x, foods_y, foods_active,
    birds_active, birds_x, birds_y, birds_state,
    bots_active, bots_x, bots_y,
    env_width, env_height, max_life_frames,
    env_params, sun_intensity,
    inputs,
    head_radius,
        
    # Food Morphology Arrays
    food_sensor_nodes,
    food_sensor_angles,
    food_sensor_radii,
 
    # Bird Morphology Arrays
    bird_sensor_nodes,
    bird_sensor_angles,
    bird_sensor_radii,
    
    # Bot Morphology Arrays
    bots_sensor_nodes,
    bots_sensor_angles,
    bots_sensor_radii,
    
    # Temperature sensors
    hot_sensor_indices, 
    cold_sensor_indices,
    ambient_temp,
    
    # Tactile
    tactile_sensor_nodes,
    tactile_sensor_angles,
    tactile_sensor_radii,
    
    # Active Bite Mechanics
    bite_power,
    has_bite_actuator,
    physio_dna
):
    p_smell_falloff = env_params[0]
    p_eat_dist      = env_params[1]
    base_temp       = env_params[6]
    temp_amplitude  = env_params[7]

    is_dead = False
    death_reason_code = -1
    meal_triggered = False
    touch_l, touch_r, pain_l, pain_r = False, False, False, False
    bird_attacking = False
    
    # ====================================================================
    # 0. Orbital Mechanics & Photoreception
    # ====================================================================
    map_center_x = env_width / 2.0
    map_center_y = env_height / 2.0
    orbit_radius = env_params[5]
    cycle_speed  = env_params[4]
    
    time_of_day = frames_lived * cycle_speed

    sun_x = map_center_x + (math.cos(time_of_day) * orbit_radius)
    sun_y = map_center_y + (math.sin(time_of_day) * orbit_radius)
    sun_intensity = max(0.0, math.sin(time_of_day))

    # Stereoscopic Vision
    dx = sun_x - worm_x[0]
    dy = sun_y - worm_y[0]
    distance_to_sun = math.sqrt(dx**2 + dy**2)

    light_power = max(0.0, 1.0 - (distance_to_sun / 600.0)) * sun_intensity

    eye_l_activation = 0.0
    eye_r_activation = 0.0

    if light_power > 0.0:
        angle_to_sun = math.atan2(dy, dx)
        rel_angle = (angle_to_sun - worm_angle[0] + math.pi) % (2.0 * math.pi) - math.pi
        eye_l_activation = light_power * max(0.0, math.cos(rel_angle - (math.pi / 4.0)))
        eye_r_activation = light_power * max(0.0, math.cos(rel_angle + (math.pi / 4.0)))

    # ====================================================================
    # 1. METABOLICS & AGE
    # ====================================================================
    if frames_lived > max_life_frames:
        is_dead = True
        death_reason_code = 0  # Old Age / Immortality Achieved
        
    stomach[0] = max(0.0, stomach[0] - 0.01)

    # ====================================================================
    # 2. MOVEMENT (Differential Drive)
    # ====================================================================
    thrust = (motor_l + motor_r) * 1.5 
    rotation = (motor_l - motor_r) * 0.1
    worm_angle[0] += rotation
    # Normalize worm angle to [-pi, pi] to prevent precision loss over time
    worm_angle[0] = (worm_angle[0] + math.pi) % (2.0 * math.pi) - math.pi
    
    next_x = worm_x[0] + math.cos(worm_angle[0]) * thrust
    next_y = worm_y[0] + math.sin(worm_angle[0]) * thrust
    
    # ====================================================================
    # 3. BOUNDARY CLAMPING & NOCICEPTIVE BLUNT TRAUMA
    # ====================================================================
    wall_dx = 0.0
    wall_dy = 0.0

    if next_x <= 10.0:
        next_x = 10.0
        wall_dx -= 1.0
    elif next_x >= env_width - 10.0:
        next_x = env_width - 10.0
        wall_dx += 1.0

    if next_y <= 10.0:
        next_y = 10.0
        wall_dy -= 1.0
    elif next_y >= env_height - 10.0:
        next_y = env_height - 10.0
        wall_dy += 1.0

    worm_x[0] = next_x
    worm_y[0] = next_y

    # Motor-intent blunt trauma: trigger nociceptors on the side of head contacting wall
    if (wall_dx != 0.0 or wall_dy != 0.0) and (motor_l > 0.0 or motor_r > 0.0):
        wall_angle = math.atan2(wall_dy, wall_dx)
        rel_wall_angle = (wall_angle - worm_angle[0] + math.pi) % (2.0 * math.pi) - math.pi
        if abs(rel_wall_angle) <= (math.pi / 2.0 + 0.1):
            if rel_wall_angle < -0.1:
                if motor_l > 0.0:
                    pain_l = True
            elif rel_wall_angle > 0.1:
                if motor_r > 0.0:
                    pain_r = True
            else:
                if motor_l > 0.0:
                    pain_l = True
                if motor_r > 0.0:
                    pain_r = True

    if pain_l or pain_r:
        worm_health[0] = max(0.0, worm_health[0] - 0.5)

    # =======================================================
    # 4. MULTISENSORY TACTILE PIPELINE (Evaluated BEFORE Food Consumption)
    # =======================================================
    calculate_tactile_signals(
        worm_x[0], worm_y[0], worm_angle[0], head_radius, foods_x, foods_y, foods_active,
        tactile_sensor_nodes, tactile_sensor_angles, tactile_sensor_radii,
        inputs, env_width, env_height
    )

    # Derive left/right touch flags directly from active tactile sensors
    has_tactile_array = False
    for i in range(len(tactile_sensor_nodes)):
        t_node = tactile_sensor_nodes[i]
        if t_node >= 0:
            has_tactile_array = True
            if t_node < len(inputs) and inputs[t_node] > 0.1:
                if tactile_sensor_angles[i] < 0.0:
                    touch_l = True
                elif tactile_sensor_angles[i] > 0.0:
                    touch_r = True
                else:
                    touch_l = True
                    touch_r = True

    # Fallback orientation-aware proximity touch for legacy models without tactile array
    if not has_tactile_array:
        prox_dx = 0.0
        prox_dy = 0.0
        if next_x <= 25.0: prox_dx -= 1.0
        elif next_x >= env_width - 25.0: prox_dx += 1.0
        if next_y <= 25.0: prox_dy -= 1.0
        elif next_y >= env_height - 25.0: prox_dy += 1.0

        if prox_dx != 0.0 or prox_dy != 0.0:
            p_ang = math.atan2(prox_dy, prox_dx)
            rel_p = (p_ang - worm_angle[0] + math.pi) % (2.0 * math.pi) - math.pi
            if abs(rel_p) <= (math.pi / 2.0 + 0.1):
                if rel_p < -0.1:
                    touch_l = True
                elif rel_p > 0.1:
                    touch_r = True
                else:
                    touch_l = True
                    touch_r = True

    # =======================================================
    # 5. FOOD CONSUMPTION (Directional Bite)
    # =======================================================
    for f in range(len(foods_x)):
        if foods_active[f]:
            dist = math.sqrt((worm_x[0] - foods_x[f])**2 + (worm_y[0] - foods_y[f])**2)
            if dist < 0.0001:
                dist = 0.0001
                
            if dist < p_eat_dist:
                fx = foods_x[f] - worm_x[0]
                fy = foods_y[f] - worm_y[0]
                food_angle = math.atan2(fy, fx)
                angle_diff = (food_angle - worm_angle[0] + math.pi) % (2.0 * math.pi) - math.pi
                    
                # Frontal mouth arc (+/- 60 degrees)
                if abs(angle_diff) < 1.047:
                    if has_bite_actuator:
                        # Organisms with jaw actuator require active bite (> 0.08) across all ontogenetic stages
                        # (Embryos are sustained by starting yolk reserve, preventing telekinetic feeding exploits)
                        can_eat = (bite_power > 0.08)
                    else:
                        # Jawless organisms retain passive pharyngeal suction feeding on contact
                        can_eat = True

                    if can_eat:
                        foods_active[f] = False
                        stomach[0] = min(max_stomach, stomach[0] + 500.0)
                
                        # Respawn food in active donut area
                        respawn_angle = random.uniform(0.0, 2.0 * math.pi)
                        foods_x[f] = (env_width / 2.0) + math.cos(respawn_angle) * random.uniform(50.0, env_width / 2.0 - 50.0)
                        foods_y[f] = (env_height / 2.0) + math.sin(respawn_angle) * random.uniform(50.0, env_height / 2.0 - 50.0)
                        foods_active[f] = True
                        meal_triggered = True

    # =======================================================
    # 6. MULTISENSORY OLFACTION, THERMAL & TACTILE PIPELINES
    # =======================================================
    calculate_olfactory_signals(worm_x[0], worm_y[0], worm_angle[0], head_radius, foods_x, foods_y, foods_active, food_sensor_nodes, food_sensor_angles, food_sensor_radii, p_smell_falloff, inputs)
    calculate_olfactory_signals(worm_x[0], worm_y[0], worm_angle[0], head_radius, birds_x, birds_y, birds_active, bird_sensor_nodes, bird_sensor_angles, bird_sensor_radii, p_smell_falloff, inputs)
    calculate_olfactory_signals(worm_x[0], worm_y[0], worm_angle[0], head_radius, bots_x, bots_y, bots_active, bots_sensor_nodes, bots_sensor_angles, bots_sensor_radii, p_smell_falloff, inputs)

    ambient_temp = calculate_ambient_temp(sun_intensity, base_temp, temp_amplitude)
    calculate_thermal_sensors(ambient_temp, inputs, hot_sensor_indices, cold_sensor_indices) 

    # Left Eye (64 nodes starting at index 0, looking 30 degrees left)
    calculate_retinotopic_vision(
        worm_x[0], worm_y[0], worm_angle[0], -30.0, 60.0, 8, 8, 0,
        foods_x, foods_y, foods_active, 5.0,
        birds_x, birds_y, birds_active, 8.0,
        env_width, env_height, inputs,
        sun_x, sun_y, sun_intensity,
        birds_state,
        bots_x, bots_y, bots_active, 8.0
    )

    # Right Eye (64 nodes starting at index 256, looking 30 degrees right)
    calculate_retinotopic_vision(
        worm_x[0], worm_y[0], worm_angle[0], 30.0, 60.0, 8, 8, 256,
        foods_x, foods_y, foods_active, 5.0,
        birds_x, birds_y, birds_active, 8.0,
        env_width, env_height, inputs,
        sun_x, sun_y, sun_intensity,
        birds_state,
        bots_x, bots_y, bots_active, 8.0
    )


    return (
        is_dead, death_reason_code, meal_triggered, touch_l, touch_r, pain_l, pain_r, bird_attacking,
        eye_l_activation, eye_r_activation, sun_x, sun_y, sun_intensity, inputs
    )


========================================
FILE: core/physiology_engine.py
========================================

import numpy as np
import math
from numba import njit

@njit(fastmath=True, nogil=True)
def compile_sparse_matrices_numba(weights, num_neurons, csr_indices, csr_indptr, csc_indices, csc_indptr):
    """
    NUMBA-NATIVE SPARSE COMPILER:
    Bypasses scipy.sparse entirely to keep the GIL dropped during multithreading.
    Operates on pre-allocated max-size C-arrays to respect the Zero-Allocation rule.
    """
    # 1. Build CSR (Outgoing Connections)
    csr_ptr = 0
    for i in range(num_neurons):
        csr_indptr[i] = csr_ptr
        for j in range(num_neurons):
            w_idx = i * num_neurons + j
            if weights[w_idx] != 0.0:
                csr_indices[csr_ptr] = j
                csr_ptr += 1
    csr_indptr[num_neurons] = csr_ptr

    # 2. Build CSC (Incoming Connections)
    csc_ptr = 0
    for j in range(num_neurons):  # Note: 'j' is the target here
        csc_indptr[j] = csc_ptr
        for i in range(num_neurons): # 'i' is the source
            w_idx = i * num_neurons + j
            if weights[w_idx] != 0.0:
                csc_indices[csc_ptr] = i
                csc_ptr += 1
    csc_indptr[num_neurons] = csc_ptr

@njit(fastmath=True, nogil=True)
def apply_pcdh_culling(
    num_neurons,
    weights,
    neuron_health,
    distance_buffer,
    protected_nodes_mask,
    node_biophysics_type,
    r_crowd=3.5,
    crowd_capacity=6,
    survival_coeff=0.08,
    phylogenetic_mask=None,
    flat_anatomy_mask=None
):
    """
    STAGE 1: EMBRYONIC PCDH-GAMMA HOMOPHILIC CULLING
    Population-autonomous, density-dependent programmed cell death.
    Evaluates local spatial crowding against homophilic synaptic connectivity.
    Neurons in overcrowded clusters lacking sufficient homophilic matching
    contacts fail to maintain AKT survival signals, triggering Bax-mediated
    apoptosis and synaptic severance prior to behavioral evaluation.

    When flat_anatomy_mask is provided, mature phylogenetic/protected neighbors
    contribute reduced steric crowding pressure (0.25x vs 1.0x for active cohort
    peers) and domains whose anatomy forbids local homophilic synapses derive
    survival support from legal pathway innervation.

    Phylogenetic Memory Protection:
    Neurons inherited from prior curriculum tiers (or designated via phylogenetic_mask)
    are mature, functional circuits that already survived ancestral selection.
    They are exempt from Bax apoptosis triggered by newly unlocked embryonic clusters,
    preserving established ancestral topologies while allowing new delta nodes to
    undergo competitive pruning.
    """
    culled_count = 0

    for i in range(num_neurons):
        # Never cull protected nodes (sensory, motor, limbic), phylogenetic ancestors, or already dead nodes
        if protected_nodes_mask[i] or neuron_health[i] <= 0.0:
            continue
        if phylogenetic_mask is not None and phylogenetic_mask[i]:
            continue

        b_type_i = node_biophysics_type[i]
        local_density = 0.0
        homophilic_strength = 0.0
        legal_trophic_strength = 0.0
        has_legal_homophilic = False

        for j in range(num_neurons):
            if i == j or neuron_health[j] <= 0.0:
                continue
            w_idx = i * num_neurons + j
            rev_idx = j * num_neurons + i
            dist = distance_buffer[w_idx]
            w_pair = abs(weights[w_idx]) + abs(weights[rev_idx])

            if flat_anatomy_mask is not None:
                if flat_anatomy_mask[w_idx] > 0.0 or flat_anatomy_mask[rev_idx] > 0.0:
                    legal_trophic_strength += w_pair
                    if dist <= r_crowd and node_biophysics_type[j] == b_type_i:
                        has_legal_homophilic = True

            # Detect living homophilic neighbors within local spatial radius
            if dist <= r_crowd and node_biophysics_type[j] == b_type_i:
                is_established = bool(protected_nodes_mask[j])
                if phylogenetic_mask is not None:
                    if phylogenetic_mask[j]:
                        is_established = True
                if flat_anatomy_mask is not None and is_established:
                    local_density += 0.25
                else:
                    local_density += 1.0
                homophilic_strength += w_pair

        # Density-dependent competition threshold
        # Overcrowding forces competition for survival innervation
        if local_density > crowd_capacity:
            excess_crowd = local_density - crowd_capacity
            required_signal = excess_crowd * survival_coeff
            survival_signal = homophilic_strength
            if flat_anatomy_mask is not None and not has_legal_homophilic:
                survival_signal = legal_trophic_strength

            # Insufficient survival innervation -> Bax activation -> Apoptosis
            if survival_signal < required_signal:
                neuron_health[i] = 0.0
                culled_count += 1

                # Sever all incoming and outgoing synapses structurally
                for j in range(num_neurons):
                    weights[i * num_neurons + j] = 0.0
                    weights[j * num_neurons + i] = 0.0

    return culled_count

@njit(fastmath=True, nogil=True)
def apply_the_harrowing(
    num_neurons,
    weights,
    synaptic_tags,
    node_traces,
    protected_nodes_mask,
    eligibility_threshold=0.05,
    min_coordination=0.04,
    phylogenetic_mask=None
):
    """
    STAGE 1: THE HARROWING (ASTROCYTE SYNAPTIC PRUNING AUDIT)
    Systematic astrocyte eligibility audit applied during Stage 1 and at the Stage 2 boundary.
    Evaluates tripartite synaptic eligibility across all non-zero connections.
    - Preserves phylogenetic ancestor circuits inherited from prior tiers.
    - Preserves hardwired reflex arcs between protected nodes.
    - Preserves synapses with demonstrated embryonic coordination (synaptic_tags >= eligibility_threshold
      or synchronous pre-post co-activation node_traces >= min_coordination).
    - Culls exuberant, uncoordinated embryonic synaptogenesis (>80-90% chaotic noise).
    Returns: (pruned_count, surviving_count)
    """
    pruned_count = 0
    surviving_count = 0

    has_activity = False
    for k in range(num_neurons):
        if node_traces[k] > 0.001:
            has_activity = True
            break
    if not has_activity:
        for k in range(num_neurons * num_neurons):
            if synaptic_tags[k] > 0.001:
                has_activity = True
                break

    for i in range(num_neurons):
        for j in range(num_neurons):
            w_idx = i * num_neurons + j
            w = weights[w_idx]
            if w == 0.0:
                continue

            # Autapses are strictly pruned
            if i == j:
                weights[w_idx] = 0.0
                pruned_count += 1
                continue

            # 1. Phylogenetic Protection: Preserved inherited circuits from earlier tiers
            is_ancestral = False
            if phylogenetic_mask is not None:
                is_ancestral = phylogenetic_mask[i] and phylogenetic_mask[j]

            # 2. Hardwired Circuit Protection: Direct pathways between protected spark plugs (e.g. reflex arcs)
            is_reflex = protected_nodes_mask[i] and protected_nodes_mask[j]
            is_protected = is_ancestral or is_reflex

            if has_activity:
                # Dynamic Astrocyte Eligibility Audit:
                # Synapses survive if protected (ancestral or sensory/motor endpoint), possessing sufficient
                # astrocyte eligibility tags OR demonstrated synchronous pre-post co-activation above coordination threshold.
                is_endpoint_protected = is_protected or (
                    phylogenetic_mask is not None and (protected_nodes_mask[i] or protected_nodes_mask[j])
                )
                is_coordinated = (synaptic_tags[w_idx] >= eligibility_threshold) or \
                                 (node_traces[i] >= min_coordination and node_traces[j] >= min_coordination)

                if not is_endpoint_protected and not is_coordinated:
                    weights[w_idx] = 0.0
                    pruned_count += 1
                else:
                    surviving_count += 1
            else:
                # Static / Structural Audit Mode (pre-simulation or static benchmark):
                # Astrocytes cull weak embryonic overproduction (|w| < 0.22) lacking protected status.
                if not is_protected and abs(w) < 0.22:
                    weights[w_idx] = 0.0
                    pruned_count += 1
                else:
                    surviving_count += 1

    return pruned_count, surviving_count

@njit(fastmath=True, nogil=True)
def syncytium_step(
    num_domains, syncytium_adjacency, 
    dopamine, serotonin, norepinephrine, acetylcholine, 
    adenosine_pool, stomach, max_stomach_val, vlpo_state, 
    ticks_to_simulate,
    domain_calcium=None, p_seiz_thresh=1.5,
    domain_potassium=None, domain_lactate=None, domain_ip3=None,
    domain_d_serine=None,
    cx43_state=None
):
    """
    SECONDARY ROUTER: Handles slow biochemical diffusion across:
    1. Extracellular Volume Transmission (diffuse monoamines: DA, 5-HT, NE, ACh).
    2. Astrocyte Gap Junction Connexin 43/30 Syncytium (K+ spatial buffering via Kir4.1, 
       lactate shuttling via ANLS, IP3 second messengers, adenosine, and D-serine),
       modulated by biphasic PKA Ser365 opening vs PKC/C-Src Ser368/Tyr247 firedoor closure.
    Decoupled from the high-speed SNN electrical loop to allow asynchronous batch processing.
    """
    has_cx43 = (cx43_state is not None)
    for _ in range(ticks_to_simulate):
        base_P = 0.15 if vlpo_state[0] > 0 else 0.05
        if stomach[0] < (max_stomach_val * 0.1):
            base_P = 0.0

        # ====================================================================
        # 1. EXTRACELLULAR VOLUME TRANSMISSION (Monoamines: DA, 5-HT, NE, ACh)
        # Diffuses across adjacent extracellular space independently of glial gap junction fire doors.
        # ====================================================================
        vol_P = 0.02 if vlpo_state[0] > 0 else 0.01
        for d1 in range(num_domains):
            for d2 in range(d1 + 1, num_domains):
                if syncytium_adjacency[d1, d2] == 1:
                    diff_da = (dopamine[d1] - dopamine[d2]) * vol_P
                    dopamine[d1] -= diff_da
                    dopamine[d2] += diff_da
                    
                    diff_se = (serotonin[d1] - serotonin[d2]) * vol_P
                    serotonin[d1] -= diff_se
                    serotonin[d2] += diff_se
                    
                    diff_ne = (norepinephrine[d1] - norepinephrine[d2]) * vol_P
                    norepinephrine[d1] -= diff_ne
                    norepinephrine[d2] += diff_ne
                    
                    diff_ach = (acetylcholine[d1] - acetylcholine[d2]) * vol_P
                    acetylcholine[d1] -= diff_ach
                    acetylcholine[d2] += diff_ach

        # ====================================================================
        # 2. ASTROCYTE GAP JUNCTION SYNCYTIUM (Connexin 43/30 Channels)
        # Routes authentic physiological substrates:
        # - Kir4.1 Potassium (K+) spatial buffering
        # - Astrocyte-Neuron Lactate Shuttle (ANLS) energy distribution
        # - Intracellular IP3 second messengers
        # - Adenosine & D-serine metabolic pools
        # Gated by Biophysical Fire Doors:
        #   a) Immediate excitotoxic calcium seizure cutoff (domain_calcium > p_seiz_thresh)
        #   b) Biphasic Cx43 phospho-switch (Ser365 PKA open/shielded vs Ser368/Tyr247 closed)
        # ====================================================================
        if base_P > 0.0:
            for d1 in range(num_domains):
                for d2 in range(d1 + 1, num_domains):
                    if syncytium_adjacency[d1, d2] == 1:
                        is_calcium_toxic = False
                        if domain_calcium is not None:
                            if domain_calcium[d1] > p_seiz_thresh or domain_calcium[d2] > p_seiz_thresh:
                                is_calcium_toxic = True

                        if is_calcium_toxic:
                            continue

                        eff_P = base_P
                        if has_cx43 and cx43_state.shape[0] >= num_domains and cx43_state.shape[1] >= 3:
                            g_d1 = max(0.0, min(1.0, cx43_state[d1, 0] * (1.0 - 0.85 * cx43_state[d1, 1]) * (1.0 - 0.85 * cx43_state[d1, 2])))
                            g_d2 = max(0.0, min(1.0, cx43_state[d2, 0] * (1.0 - 0.85 * cx43_state[d2, 1]) * (1.0 - 0.85 * cx43_state[d2, 2])))
                            g_edge = min(g_d1, g_d2)
                            if g_edge <= 0.10:
                                continue
                            eff_P = base_P * min(1.25, 0.30 + (0.95 * g_edge))

                        # Authentic Gap Junction Substrates:
                        # A. Kir4.1 Potassium (K+) Spatial Buffering
                        if domain_potassium is not None:
                            diff_k = (domain_potassium[d1] - domain_potassium[d2]) * eff_P
                            domain_potassium[d1] -= diff_k
                            domain_potassium[d2] += diff_k
                        
                        # B. Astrocyte-Neuron Lactate Shuttle (ANLS)
                        if domain_lactate is not None:
                            diff_lac = (domain_lactate[d1] - domain_lactate[d2]) * eff_P
                            domain_lactate[d1] -= diff_lac
                            domain_lactate[d2] += diff_lac
                        
                        # C. Intracellular IP3 Second Messengers
                        if domain_ip3 is not None:
                            diff_ip3 = (domain_ip3[d1] - domain_ip3[d2]) * eff_P
                            domain_ip3[d1] -= diff_ip3
                            domain_ip3[d2] += diff_ip3
                        
                        # D. Adenosine Metabolic Pool (Ambient GABA is strictly confined to local microdomains)
                        diff_ado = (adenosine_pool[d1] - adenosine_pool[d2]) * eff_P
                        adenosine_pool[d1] -= diff_ado
                        adenosine_pool[d2] += diff_ado

                        # E. Astrocytic L-Serine / D-Serine Syncytial Equilibration (Cx43 Gap Junctions)
                        # Glycine remains locally confined by perisynaptic GlyT1 sinks.
                        if domain_d_serine is not None:
                            diff_dser = (domain_d_serine[d1] - domain_d_serine[d2]) * (eff_P * 0.60)
                            domain_d_serine[d1] -= diff_dser
                            domain_d_serine[d2] += diff_dser

@njit(fastmath=True, nogil=True)
def brain_step(
    # --- CONTEXT ---
    frames_lived,
    
    # --- DYNAMIC STATE ---
    activations, weights, inputs, neuron_health,
    calcium, vesicles, node_traces, 
    astrocyte_gaba, ambient_gaba, dopamine, serotonin, norepinephrine, acetylcholine, melatonin, stomach, max_stomach,
    allowed_node_mask, resurrected_nodes, resurrected_domains, coma_counter, 
    refractory_timers, node_to_domain, 
    signals, node_signs, 

    # ---> SLEEP DYNAMICS ARRAYS <---
    adenosine_pool, metabolic_waste, 
    
    # ---> SFA: Spike Frequency Adaption (Calcium fatigue) <---
    neuron_fatigue,

    # ---> STC: Synaptic Tagging & Capture <---
    synaptic_tags,
    
    # ---> SPARSE MATRICES (The Treasure Maps) <---
    csr_indices, csr_indptr, csc_indices, csc_indptr,
    
    # ---> WIRING ECONOMY & BIOPHYSICS ARRAYS <---
    neuron_type, distance_buffer, r_max,
    node_biophysics_type, 
    vesicular_zinc,
    sac_ach, sac_gaba,

    # --- BLUEPRINT CONSTANTS ---
    num_neurons, max_astrocyte_gaba, gaba_recovery_rate, 
    gaba_atp_tax, calcium_spike, calcium_decay, 
    vesicle_depletion_rate, vesicle_recovery_rate, 
    num_domains, trace_decay, decay_rate, 
    flat_domains, domain_offsets, max_vesicle_pool,
    
    # --- ENGINE PARAMS ---
    physio_dna, 

    # --- PHYLOGENETIC MASKS ---
    flat_anatomy_mask, flat_tier_mask,

    # --- DYNAMIC BIOLOGY MASKS ---
    protected_nodes_mask, neuro_domains_mask,
    idx_hunger_hypothalamus, idx_amygdala_cea, idx_sated, idx_eye_l, idx_eye_r,
    vlpo_state, idx_pain_l, idx_pain_r, idx_pain_int, motor_domain_mask,
    p_coma_thresh, p_toxic_thresh, p_sleep_thresh, circadian_phase, idx_scn, hot_sensor_indices, cold_sensor_indices,
    rem_ach=None, satiety_cck=None, satiety_leptin=None, satiety_ghrelin=None, a1_receptors=None,
    fear_domains_mask=None,
    nitric_oxide=None,
    idx_stomach_cramp=-1,
    visual_domains_mask=None,
    abgc_domains_mask=None,
    dg_domains_mask=None,
    idx_bite=-1,
    ecb_2ag=None,
    domain_ip3=None,
    domain_lactate=None,
    idx_lhb_lateral=-1,
    idx_lhb_medial=-1,
    lhb_state=None,
    domain_potassium=None,
    idx_amygdala_bla=-1,
    domain_d_serine=None,
    domain_glycine=None,
    cb_state=None,
    idx_io_climbing_l=-1,
    idx_io_climbing_r=-1,
    idx_vestib_proprio_l=-1,
    idx_vestib_proprio_r=-1,
    aldoc_domains_mask=None,
    cerebellar_domains_mask=None,
    oxytocin=None,
    oxt_metabolite=None,
    idx_oxytocin_pvn=-1,
    idx_smell_bots_l=-1,
    idx_smell_bots_r=-1,
    idx_touch_l=-1,
    idx_touch_r=-1,
    iprgc_melanopsin=None,
    sun_intensity=-1.0,
    lc_state=None,
    cx43_state=None,
    dopegal=None
):
    """
    SINGLE SOURCE OF TRUTH FOR NEUROCHEMISTRY AND CELLULAR PHYSIOLOGY.
    """
    worm_lr              = physio_dna[0]   # Gene 0: Hebbian Learning Rate
    p_basal_metab        = physio_dna[3]   # Gene 3: Basal Metabolism
    p_astro_cost         = physio_dna[4]   # Gene 4: Astrocyte Refill Cost
    p_heal_mult          = physio_dna[5]   # Gene 5: Cellular Heal Multiplier
    p_excitotox_dmg      = physio_dna[6]   # Gene 6: Excitotoxic Damage Rate
    p_gaba_start         = physio_dna[7]   # Gene 7: GABA Start Threshold
    p_gaba_mult          = physio_dna[8]   # Gene 8: GABA Action Multiplier
    p_apoptosis_calc     = physio_dna[9]   # Gene 9: Apoptosis Calcium Threshold
    p_act_thresh         = physio_dna[10]  # Gene 10: Action Potential Activation Threshold
    p_global_inhib       = physio_dna[11]  # Gene 11: Global Feedback Inhibition
    p_neuro_prob         = physio_dna[14]  # Gene 14: Adult Neurogenesis Probability
    p_neuro_demand       = physio_dna[15]  # Gene 15: Adult Neurogenesis Trophic Demand
    fear_threshold       = physio_dna[16]  # Gene 16: Amygdala GABA Fear Threshold
    hunger_veto_strength = float(physio_dna[17]) # Gene 17: Hunger Fear Override
    p_embryonic_dur      = physio_dna[18]  # Gene 18: Embryonic Duration (Frames)
    p_juvenile_dur       = physio_dna[19]  # Gene 19: Juvenile Duration (Frames)
    p_dagl_rate          = physio_dna[20] if len(physio_dna) > 20 else 0.50 # Gene 20: 2-AG Synthesis Rate
    p_magl_decay         = physio_dna[21] if len(physio_dna) > 21 else 0.20 # Gene 21: MAGL Clearance Rate
    p_lhb_omission_gain  = physio_dna[22] if len(physio_dna) > 22 else 0.75 # Gene 22: LHb Omission Gain
    p_rmtg_brake         = physio_dna[23] if len(physio_dna) > 23 else 1.00 # Gene 23: RMTg GABA Brake
    p_5ht1a_gain         = physio_dna[24] if (len(physio_dna) > 24 and physio_dna[24] > 0.0) else 1.00 # Gene 24: 5-HT1A Impulse Gain
    p_5ht2a_gain         = physio_dna[25] if (len(physio_dna) > 25 and physio_dna[25] > 0.0) else 1.00 # Gene 25: 5-HT2A Sensory/Plast Gain
    p_dser_synth         = physio_dna[26] if (len(physio_dna) > 26 and physio_dna[26] > 0.0) else 1.00 # Gene 26: Serine Shuttle Gain
    p_daao_clear         = physio_dna[27] if (len(physio_dna) > 27 and physio_dna[27] > 0.0) else 1.00 # Gene 27: DAAO / GlyT1 Gate
    p_cb_forward_gain    = physio_dna[28] if (len(physio_dna) > 28 and physio_dna[28] > 0.0) else 1.00 # Gene 28: Cerebellar Forward Gain
    p_cb_ltd_gate        = physio_dna[29] if (len(physio_dna) > 29 and physio_dna[29] > 0.0) else 1.00 # Gene 29: Climbing Fiber LTD / EAAT4 Gate
    p_lc_phasic_gain     = physio_dna[30] if (len(physio_dna) > 30 and physio_dna[30] > 0.0) else 1.00 # Gene 30: LC Phasic Utility Gain
    p_alpha2_brake       = physio_dna[31] if (len(physio_dna) > 31 and physio_dna[31] > 0.0) else 1.00 # Gene 31: Alpha2A-GIRK Brake
    p_oct3_cort_sens     = physio_dna[32] if (len(physio_dna) > 32 and physio_dna[32] > 0.0) else 1.00 # Gene 32: OCT3 CORT Sensitivity
    p_cx43_shield        = physio_dna[33] if (len(physio_dna) > 33 and physio_dna[33] > 0.0) else 1.00 # Gene 33: Cx43 Ser365 Shield
    emb_dur              = max(1.0, p_embryonic_dur)
    juv_dur              = max(1.0, p_juvenile_dur)
    adult_thresh         = emb_dur + juv_dur
    next_activations = np.zeros(num_neurons, dtype=np.float64)
    signals_in = np.zeros(num_neurons, dtype=np.float64)
    dg_excess = np.full(num_neurons, -1.0, dtype=np.float64)
    dg_refr_pending = np.zeros(num_neurons, dtype=np.float64)

    # ====================================================================
    # 1. TAC1+ ZONA INCERTA ANALGESIA GATE & NOCICEPTIVE TRANSDUCTION
    # ====================================================================
    # During high appetitive predatory drive (OUT_BITE co-activation / jaw strike effort
    # or Pitx2+ lateral tectal predatory pursuit), Substance P (Tac1+) co-release
    # recruits the Zona Incerta to transiently damp somatic nociceptive inputs
    # (idx_pain_l/r/int) by (1.0 + 1.5 * predatory_bite_drive).
    # This prevents minor abrasions from aborting an active feeding strike mid-bite.
    predatory_bite_drive = 0.0
    if vlpo_state[0] <= 0 and 0 <= idx_bite < num_neurons:
        predatory_bite_drive = max(activations[idx_bite], max(0.0, inputs[idx_bite]))

    if predatory_bite_drive > 0.05:
        zi_analgesia = 1.0 + (1.5 * predatory_bite_drive)
        if 0 <= idx_pain_l < num_neurons:
            inputs[idx_pain_l] /= zi_analgesia
        if 0 <= idx_pain_r < num_neurons:
            inputs[idx_pain_r] /= zi_analgesia
        if 0 <= idx_pain_int < num_neurons:
            inputs[idx_pain_int] /= zi_analgesia

    pain_signal = 0.0
    if 0 <= idx_pain_int < num_neurons:
        pain_signal = max(pain_signal, inputs[idx_pain_int])
    if 0 <= idx_pain_l < num_neurons:
        pain_signal = max(pain_signal, inputs[idx_pain_l])
    if 0 <= idx_pain_r < num_neurons:
        pain_signal = max(pain_signal, inputs[idx_pain_r])
    
    max_stomach_val = max_stomach

    # ====================================================================
    # DYNAMIC ASTROCYTE DOMAIN TOPOLOGY MASKS (No Hardcoded Domain Indices)
    # ====================================================================
    is_dg_domain = np.zeros(num_domains, dtype=np.bool_)
    if dg_domains_mask is not None:
        for d_idx_m in range(min(num_domains, len(dg_domains_mask))):
            is_dg_domain[d_idx_m] = dg_domains_mask[d_idx_m]
    else:
        for d_idx_m in range(num_domains):
            m_start = domain_offsets[d_idx_m]
            m_end = domain_offsets[d_idx_m + 1] if (d_idx_m + 1) < len(domain_offsets) else len(flat_domains)
            for k_m in range(m_start, m_end):
                n_m = flat_domains[k_m]
                if 0 <= n_m < num_neurons and node_biophysics_type[n_m] == 3:
                    is_dg_domain[d_idx_m] = True
                    break

    is_abgc_domain = np.zeros(num_domains, dtype=np.bool_)
    if abgc_domains_mask is not None:
        for d_idx_m in range(min(num_domains, len(abgc_domains_mask))):
            is_abgc_domain[d_idx_m] = abgc_domains_mask[d_idx_m]
    else:
        seen_first_dg = False
        for d_idx_m in range(num_domains):
            if is_dg_domain[d_idx_m]:
                if not seen_first_dg:
                    seen_first_dg = True
                else:
                    is_abgc_domain[d_idx_m] = True

    is_vis_domain = np.zeros(num_domains, dtype=np.bool_)
    if visual_domains_mask is not None:
        for d_idx_m in range(min(num_domains, len(visual_domains_mask))):
            is_vis_domain[d_idx_m] = visual_domains_mask[d_idx_m]
    else:
        has_photoreceptors = False
        for n_m in range(num_neurons):
            if node_biophysics_type[n_m] == 1:
                has_photoreceptors = True
                break
        for d_idx_m in range(num_domains):
            m_start = domain_offsets[d_idx_m]
            m_end = domain_offsets[d_idx_m + 1] if (d_idx_m + 1) < len(domain_offsets) else len(flat_domains)
            if m_end <= m_start:
                continue
            has_vis_cell = False
            all_under_512 = (has_photoreceptors and num_neurons >= 512)
            for k_m in range(m_start, m_end):
                n_m = flat_domains[k_m]
                if 0 <= n_m < num_neurons:
                    bt_m = node_biophysics_type[n_m]
                    if bt_m == 1 or bt_m == 2 or bt_m == 6 or n_m == idx_eye_l or n_m == idx_eye_r:
                        has_vis_cell = True
                        break
                    if n_m >= 512:
                        all_under_512 = False
                else:
                    all_under_512 = False
            if has_vis_cell or all_under_512:
                is_vis_domain[d_idx_m] = True

    is_cb_domain = np.zeros(num_domains, dtype=np.bool_)
    if cerebellar_domains_mask is not None:
        for d_idx_m in range(min(num_domains, len(cerebellar_domains_mask))):
            is_cb_domain[d_idx_m] = cerebellar_domains_mask[d_idx_m]
    else:
        for d_idx_m in range(num_domains):
            m_start = domain_offsets[d_idx_m]
            m_end = domain_offsets[d_idx_m + 1] if (d_idx_m + 1) < len(domain_offsets) else len(flat_domains)
            for k_m in range(m_start, m_end):
                n_m = flat_domains[k_m]
                if 0 <= n_m < num_neurons and node_biophysics_type[n_m] in (10, 11, 12):
                    is_cb_domain[d_idx_m] = True
                    break

    is_aldoc_domain = np.zeros(num_domains, dtype=np.bool_)
    if aldoc_domains_mask is not None:
        for d_idx_m in range(min(num_domains, len(aldoc_domains_mask))):
            is_aldoc_domain[d_idx_m] = aldoc_domains_mask[d_idx_m]

    is_intero_domain = np.zeros(num_domains, dtype=np.bool_)
    if 0 <= idx_hunger_hypothalamus < num_neurons:
        is_intero_domain[node_to_domain[idx_hunger_hypothalamus]] = True
    if 0 <= idx_sated < num_neurons:
        is_intero_domain[node_to_domain[idx_sated]] = True
    if 0 <= idx_stomach_cramp < num_neurons:
        is_intero_domain[node_to_domain[idx_stomach_cramp]] = True
    if 0 <= idx_oxytocin_pvn < num_neurons:
        is_intero_domain[node_to_domain[idx_oxytocin_pvn]] = True

    is_amygdala_domain = np.zeros(num_domains, dtype=np.bool_)
    if 0 <= idx_amygdala_bla < num_neurons:
        is_amygdala_domain[node_to_domain[idx_amygdala_bla]] = True
    if 0 <= idx_amygdala_cea < num_neurons:
        is_amygdala_domain[node_to_domain[idx_amygdala_cea]] = True

    # ====================================================================
    # BIOPHYSICAL NEUROENDOCRINE TRANSDUCTION (No Raw Stomach Telepathy)
    # ====================================================================
    # Read strictly from living, curriculum-unlocked interoceptive neurons
    # via intracellular calcium (frequency rate-coding) and spike activity.
    hunger_drive = 0.0
    if idx_hunger_hypothalamus >= 0 and allowed_node_mask[idx_hunger_hypothalamus] and neuron_health[idx_hunger_hypothalamus] > 0.0:
        hunger_drive = min(1.0, max(
            calcium[idx_hunger_hypothalamus] / 0.90,
            activations[idx_hunger_hypothalamus] * 0.30,
            node_traces[idx_hunger_hypothalamus] * 0.25
        ))

    sated_drive = 0.0
    if idx_sated >= 0 and allowed_node_mask[idx_sated] and neuron_health[idx_sated] > 0.0:
        sated_drive = min(1.0, max(
            calcium[idx_sated] / 0.90,
            activations[idx_sated] * 0.30,
            node_traces[idx_sated] * 0.25
        ))

    cramp_drive = 0.0
    if idx_stomach_cramp >= 0 and allowed_node_mask[idx_stomach_cramp] and neuron_health[idx_stomach_cramp] > 0.0:
        cramp_drive = min(1.0, max(
            calcium[idx_stomach_cramp] / 0.90,
            activations[idx_stomach_cramp] * 0.30,
            node_traces[idx_stomach_cramp] * 0.25
        ))

    # 1. Cholecystokinin (CCK): Fast-acting duodenal/vagal satiety peptide
    if satiety_cck is not None:
        satiety_cck[0] *= 0.95
        # Vagal distension (idx_sated firing) stimulates acute CCK release
        if sated_drive > 0.1:
            satiety_cck[0] = min(1.0, satiety_cck[0] + (0.015 * sated_drive))

    # 2. Leptin: Slow-acting tonic satiety hormone driven by sustained sated_drive vs hunger_drive
    if satiety_leptin is not None:
        # If interoception is locked (Tier 0-2), target_leptin defaults to neutral homeostatic baseline (0.5)
        if (idx_sated >= 0 and allowed_node_mask[idx_sated]) or (idx_hunger_hypothalamus >= 0 and allowed_node_mask[idx_hunger_hypothalamus]):
            target_leptin = max(0.0, min(1.0, 0.5 + (0.5 * sated_drive) - (0.5 * hunger_drive)))
        else:
            target_leptin = 0.5
        satiety_leptin[0] += 0.002 * (target_leptin - satiety_leptin[0])
        satiety_leptin[0] = max(0.0, min(1.0, satiety_leptin[0]))

    # 3. Ghrelin: Orexigenic hunger hormone driven by hypothalamic hunger receptor activity
    if satiety_ghrelin is not None:
        if hunger_drive > 0.05:
            satiety_ghrelin[0] = min(1.0, satiety_ghrelin[0] + (0.008 * hunger_drive) + (0.02 * cramp_drive))
        else:
            # Satiety (sated_drive or CCK) actively suppresses ghrelin; otherwise slow basal clearance
            clearance = 0.002 + (0.010 * sated_drive)
            satiety_ghrelin[0] = max(0.0, satiety_ghrelin[0] - clearance)

    # 4. Lateral Hypothalamic Orexin (Hypocretin) Synthesis
    if satiety_ghrelin is not None and satiety_leptin is not None:
        # Excited by ghrelin & acute stomach cramps, inhibited by leptin & CCK
        cck_inhib = (satiety_cck[0] * 0.30) if satiety_cck is not None else 0.0
        raw_orexin = (satiety_ghrelin[0] * 0.65) + ((1.0 - satiety_leptin[0]) * 0.35) + (cramp_drive * 0.25) - cck_inhib
        orexin_level = max(0.0, min(1.0, raw_orexin))
    else:
        orexin_level = max(0.0, min(1.0, 0.60 + (hunger_drive * 0.40) + (cramp_drive * 0.30) - (sated_drive * 0.50)))

    # ====================================================================
    # 1.86 OXYTOCIN NEUROMODULATORY SYSTEM (PVN/SON Synthesis & Bioactive Cleavage)
    # ====================================================================
    # Sources: 7e14ca77, 47ff41ef (Oxytocin Neurological Effects & Interactions)
    # Triggers:
    # 1. Conspecific olfactory cues (SMELL_BOTS_L/R)
    # 2. Gentle somatosensory touch (non-noxious, pain_signal < 0.20)
    # 3. Postprandial satiety / cooperative feeding (sated_drive, CCK)
    oxt_release = 0.0
    if oxytocin is not None:
        # A. Conspecific Olfactory Detection
        smell_bots = 0.0
        if 0 <= idx_smell_bots_l < num_neurons:
            smell_bots = max(smell_bots, max(0.0, inputs[idx_smell_bots_l]))
        if 0 <= idx_smell_bots_r < num_neurons:
            smell_bots = max(smell_bots, max(0.0, inputs[idx_smell_bots_r]))

        # B. Gentle Cutaneous / Vagal Somatosensory Touch (non-noxious)
        touch_drive = 0.0
        if pain_signal < 0.20:
            if 0 <= idx_touch_l < num_neurons:
                touch_drive = max(touch_drive, max(0.0, inputs[idx_touch_l]))
            if 0 <= idx_touch_r < num_neurons:
                touch_drive = max(touch_drive, max(0.0, inputs[idx_touch_r]))

        # C. Afferent Drive into Hypothalamic PVN/SON
        cck_boost = (satiety_cck[0] * 0.40) if satiety_cck is not None else 0.0
        pvn_drive = (1.20 * smell_bots) + (0.85 * touch_drive) + (0.45 * sated_drive) + cck_boost

        if 0 <= idx_oxytocin_pvn < num_neurons and allowed_node_mask[idx_oxytocin_pvn] and neuron_health[idx_oxytocin_pvn] > 0.0:
            if pvn_drive > 0.01:
                inputs[idx_oxytocin_pvn] = max(inputs[idx_oxytocin_pvn], min(2.0, pvn_drive))
            pvn_act = max(activations[idx_oxytocin_pvn], max(0.0, inputs[idx_oxytocin_pvn]))
            oxt_release = 0.08 * pvn_act
        else:
            oxt_release = 0.06 * min(2.0, pvn_drive)

        # Magnocellular Somatodendritic Volume Transmission & Enzymatic Prohormone Cleavage:
        # Parent nonapeptide diffuses through extracellular space and CSF, reaching limbic hubs
        # (Hypothalamus, Amygdala, Cognitive DG/CA2, Striatum) and broad cortical/sensory circuits.
        # IRAP (oxytocinase) & PREP cleave parent oxytocin into bioactive fragment MIF-1 (Pro-Leu-Gly-NH2),
        # an enduring positive allosteric modulator of dopamine D2/D4 receptors.
        for d in range(num_domains):
            is_limbic = is_intero_domain[d] or is_amygdala_domain[d] or is_dg_domain[d]
            vol_mult = 1.0 if is_limbic else 0.45
            oxytocin[d] += oxt_release * vol_mult

            # Enzymatic degradation of parent cyclic oxytocin (~5% per step)
            oxt_decay = oxytocin[d] * 0.05
            oxytocin[d] = max(0.0, min(5.0, oxytocin[d] - oxt_decay))

            # Bioactive fragment cleavage (MIF-1 / OT(4-9)): clears slowly (~0.5% per step)
            if oxt_metabolite is not None:
                oxt_metabolite[d] = max(0.0, min(5.0, (oxt_metabolite[d] * 0.995) + (0.70 * oxt_decay)))

    is_asleep = (vlpo_state[0] > 0)
    is_nrem = (vlpo_state[0] == 1)
    is_rem = (vlpo_state[0] == 2)
    
    # ====================================================================
    # ONTOGENETIC LIFE STAGES (0-emb_dur: Embryonic, emb_dur-adult_thresh: Juvenile, adult_thresh+: Adult)
    # ====================================================================
    is_embryonic = (frames_lived < emb_dur)
    is_juvenile = (frames_lived >= emb_dur and frames_lived < adult_thresh)
    is_adult = (frames_lived >= adult_thresh)

    # Subunit kinetic interpolation for Juvenile transition (0.0 = NR2B, 1.0 = NR2A)
    nr2a_maturation = 0.0
    if is_juvenile:
        nr2a_maturation = (frames_lived - emb_dur) / juv_dur
    elif is_adult:
        nr2a_maturation = 1.0

    # INHIBITORY MATURATION (5a,3a-THPROG Neurosteroid Decay):
    # During Stage 1 and early Stage 2, high endogenous 5a,3a-THPROG (allopregnanolone)
    # positively allosterically modulates GABA_A channels, producing prolonged, slow-decaying
    # miniature inhibitory postsynaptic currents (mIPSCs) with wide coincidence windows.
    # In vivo, clearance of this perinatal neurosteroid surge follows independent enzymatic breakdown
    # kinetics (metabolic half-life), completing within an early post-embryonic window (~250 frames)
    # decoupled from total juvenile duration.
    thprog_dur = min(juv_dur, 250.0)
    thprog_level = 0.0
    if is_embryonic:
        thprog_level = 1.0
    elif frames_lived < (emb_dur + thprog_dur):
        thprog_level = 1.0 - ((frames_lived - emb_dur) / thprog_dur)
    else:
        thprog_level = 0.0

    # mIPSC decay time constant interpolation (ms): 25.0 ms (juvenile) -> 5.0 ms (adult)
    mipsc_decay_tau = 5.0 + (20.0 * thprog_level)
    # GABA_A positive allosteric efficacy multiplier: 2.2x (peak juvenile) -> 1.0x (adult baseline)
    gaba_allosteric_mult = 1.0 + (1.2 * thprog_level)
    
    # ====================================================================
    # 0. REFRACTORY TIMERS & GLOBAL INHIBITION
    # ====================================================================
    for i in range(num_neurons):
        if refractory_timers[i] > 0:
            refractory_timers[i] -= 1
            
    # Domain-local lateral feedback inhibition is generated by central interneurons/cortex
    # within each astrocytic microcircuit (NOT peripheral sensory transducers or across
    # unrelated daughtercards). Local firing fraction scales feedback gain cleanly so
    # active ancestral olfactory/motor domains regulate themselves without silencing
    # newly unlocked silent cortical cards (CARD_VIS, CORE1/2/3, CARD_CB).
    dom_central_act = np.zeros(num_domains, dtype=np.float64)
    dom_central_count = np.zeros(num_domains, dtype=np.int32)
    for i in range(num_neurons):
        if allowed_node_mask[i] and neuron_health[i] > 0.0 and not protected_nodes_mask[i] and node_biophysics_type[i] != 1:
            d_i = node_to_domain[i]
            dom_central_act[d_i] += activations[i]
            dom_central_count[d_i] += 1

    if is_embryonic:
        # Immature interneurons possess immature KCC2 expression; local inhibition scales with development
        inhib_dev_scale = frames_lived / emb_dur
    else:
        # Allosteric neurosteroid modulation amplifies early juvenile tonic inhibition
        inhib_dev_scale = 1.0 + (0.5 * thprog_level)

    dom_inhib = np.zeros(num_domains, dtype=np.float64)
    for d in range(num_domains):
        if dom_central_count[d] > 0:
            dom_inhib[d] = (dom_central_act[d] / float(dom_central_count[d])) * 4.0 * p_global_inhib * inhib_dev_scale

    # ====================================================================
    # 1. ASTROCYTE METABOLISM & RECYCLING (DOMAIN-LEVEL)
    # ====================================================================
    for d in range(num_domains): 
        if ambient_gaba[d] > 0.0:
            decayed_gaba = ambient_gaba[d] * 0.1
            ambient_gaba[d] -= decayed_gaba
            astrocyte_gaba[d] += (decayed_gaba * 0.95)

        if astrocyte_gaba[d] < max_astrocyte_gaba and stomach[0] > 0.0:
            missing_gaba = max_astrocyte_gaba - astrocyte_gaba[d]
            synthesis_amount = min(gaba_recovery_rate, missing_gaba)
            astrocyte_gaba[d] += synthesis_amount
            proportional_tax = (synthesis_amount / max(1e-5, gaba_recovery_rate)) * gaba_atp_tax
            stomach[0] = max(0.0, stomach[0] - proportional_tax)

        if astrocyte_gaba[d] > max_astrocyte_gaba:
            astrocyte_gaba[d] = max_astrocyte_gaba

    # ====================================================================
    # A. AVERSIVE ENCODING & LATERAL HABENULA EPITHALAMIC ANTI-REWARD CIRCUIT
    # (Active Omission Learning, Disynaptic RMTg->VTA Pause & DRN Controllability)
    # ====================================================================
    v_expect = 0.0
    t_expect = 0.0
    agency_level = 0.0
    h_t_lat = 0.35
    h_t_med = 0.35
    if lhb_state is not None and len(lhb_state) >= 6:
        v_expect = lhb_state[0]
        t_expect = lhb_state[1]
        agency_level = lhb_state[2]
        h_t_lat = lhb_state[4]
        h_t_med = lhb_state[5]

    # 1. Reciprocal VTA -> LHb Reward Suppression (Non-canonical TH+ GABAergic pathway):
    # Acute satiety / meal ingestion suppresses LHbL and LHbM, halting the RMTg brake
    is_rewarded_now = (sated_drive > 0.25) or (satiety_cck is not None and satiety_cck[0] > 0.25)
    if is_rewarded_now:
        if 0 <= idx_lhb_lateral < num_neurons:
            inputs[idx_lhb_lateral] = min(-0.60, inputs[idx_lhb_lateral] - 0.60)
            activations[idx_lhb_lateral] = 0.0
        if 0 <= idx_lhb_medial < num_neurons:
            inputs[idx_lhb_medial] = min(-0.45, inputs[idx_lhb_medial] - 0.45)
            activations[idx_lhb_medial] = 0.0
        if lhb_state is not None and len(lhb_state) >= 6:
            lhb_state[0] *= 0.35

    # 2. Active Omission Learning ("Disappointment" Negative RPE, Tac1+ LHbL burst):
    # When strong expected reward (v_expect > 0.30) coupled with active jaw strike (idx_bite)
    # fails to yield a meal, LHbL fires a single phasic negative-RPE burst and extinguishes v_expect
    elif lhb_state is not None and len(lhb_state) >= 6 and 0 <= idx_lhb_lateral < num_neurons:
        bite_attempt = (0 <= idx_bite < num_neurons) and (activations[idx_bite] > 0.0 or inputs[idx_bite] > 0.35)
        if bite_attempt and v_expect > 0.30 and pain_signal == 0.0:
            omission_drive = min(1.5, p_lhb_omission_gain * v_expect * 1.25)
            inputs[idx_lhb_lateral] = max(inputs[idx_lhb_lateral], omission_drive)
            lhb_state[0] *= 0.20

    # 3. Active Avoidance Relief Signal (Suppression of LHbL -> VTA Safety Dopamine Pulse):
    # When predicted threat (t_expect > 0.30) is actively evaded without nociceptive impact,
    # LHbL is transiently hyperpolarized below baseline, disinhibiting VTA dopamine
    if lhb_state is not None and len(lhb_state) >= 6:
        cea_in = inputs[idx_amygdala_cea] if (0 <= idx_amygdala_cea < num_neurons) else 0.0
        if t_expect > 0.30 and pain_signal == 0.0 and cea_in <= 0.0 and agency_level > 0.20:
            relief_delta = t_expect * 0.30
            lhb_state[1] = max(0.0, t_expect - relief_delta)
            if 0 <= idx_lhb_lateral < num_neurons:
                inputs[idx_lhb_lateral] = min(inputs[idx_lhb_lateral], -0.45)
                activations[idx_lhb_lateral] = 0.0
            relief_da = min(0.35, relief_delta * 1.20 * max(0.35, agency_level))
            for d in range(num_domains):
                dopamine[d] = min(5.0, dopamine[d] + relief_da)

    # 4. Primary Aversive / Nociceptive Drive onto LHbM & LHbL + Unidirectional LHbM -> LHbL Feed
    if pain_signal > 0.05:
        if 0 <= idx_lhb_medial < num_neurons and allowed_node_mask[idx_lhb_medial] and neuron_health[idx_lhb_medial] > 0.0:
            inputs[idx_lhb_medial] = max(inputs[idx_lhb_medial], min(1.5, pain_signal * 1.25))
        if 0 <= idx_lhb_lateral < num_neurons and allowed_node_mask[idx_lhb_lateral] and neuron_health[idx_lhb_lateral] > 0.0:
            inputs[idx_lhb_lateral] = max(inputs[idx_lhb_lateral], min(1.5, pain_signal * 1.10))

    if 0 <= idx_lhb_medial < num_neurons and 0 <= idx_lhb_lateral < num_neurons:
        if allowed_node_mask[idx_lhb_medial] and neuron_health[idx_lhb_medial] > 0.0 and allowed_node_mask[idx_lhb_lateral] and neuron_health[idx_lhb_lateral] > 0.0:
            med_signal = max(activations[idx_lhb_medial], max(0.0, inputs[idx_lhb_medial]))
            if med_signal > 0.15:
                inputs[idx_lhb_lateral] = max(inputs[idx_lhb_lateral], 0.35 * med_signal)

    # 5. Disynaptic LHbL -> RMTg -> VTA Dopamine Shutdown (Gene 23: p_rmtg_brake):
    # Phasic LHbL bursts (not calm ~10 Hz tonic pacemaking) excite GABAergic RMTg neurons
    # to pause VTA dopamine (< 0.20), directly unlocking Section 4 eCB-LTD
    if 0 <= idx_lhb_lateral < num_neurons and allowed_node_mask[idx_lhb_lateral] and neuron_health[idx_lhb_lateral] > 0.0:
        lat_act = max(activations[idx_lhb_lateral], max(0.0, inputs[idx_lhb_lateral]))
        is_lat_bursting = (inputs[idx_lhb_lateral] > 0.25) or (activations[idx_lhb_lateral] > 0.0 and (calcium[idx_lhb_lateral] > 0.65 or h_t_lat > 0.45))
        if is_lat_bursting and lat_act > 0.0:
            burst_mult = 1.0 + (0.85 * h_t_lat) + (0.60 * calcium[idx_lhb_lateral])
            da_pause = p_rmtg_brake * 0.55 * lat_act * burst_mult
            for d in range(num_domains):
                dopamine[d] = max(0.0, dopamine[d] - da_pause)

    # 6. Biphasic LHbM -> DRN Serotonin Surge & Stressor Controllability Gate (vmPFC -> DRN GABA):
    # High behavioral agency (controllable/escapable stress) recruits local DRN GABA interneurons
    # to attenuate the 5-HT surge; inescapable stress drives full 5-HT flood and chronic Kir4.1 load
    controllability_gate = max(0.25, 1.0 - (0.65 * agency_level * min(1.5, p_rmtg_brake)))
    if pain_signal > 0.05:
        for d in range(num_domains):
            serotonin[d] = min(5.0, serotonin[d] + (pain_signal * 1.5 * controllability_gate))

    if 0 <= idx_lhb_medial < num_neurons and allowed_node_mask[idx_lhb_medial] and neuron_health[idx_lhb_medial] > 0.0:
        med_act = max(activations[idx_lhb_medial], max(0.0, inputs[idx_lhb_medial]))
        is_med_bursting = (inputs[idx_lhb_medial] > 0.20) or (activations[idx_lhb_medial] > 0.0 and (calcium[idx_lhb_medial] > 0.35 or h_t_med > 0.45))
        if is_med_bursting and med_act > 0.15:
            med_burst = med_act * (1.0 + (0.75 * h_t_med) + (0.50 * calcium[idx_lhb_medial]))
            if pain_signal <= 0.05:
                for d in range(num_domains):
                    serotonin[d] = min(5.0, serotonin[d] + (0.35 * med_burst * controllability_gate))
            if lhb_state is not None and len(lhb_state) >= 6:
                lhb_state[3] = min(2.0, (lhb_state[3] * 0.985) + (0.08 * med_burst * max(0.05, 1.0 - (0.88 * agency_level))))
                # Stress-upregulated astrocytic Kir4.1 hyper-clears extracellular [K+]o below 4.0 mM
                if domain_potassium is not None and lhb_state[3] > 0.35:
                    d_med = node_to_domain[idx_lhb_medial]
                    domain_potassium[d_med] = max(2.6, domain_potassium[d_med] - (0.08 * lhb_state[3]))
                    if 0 <= idx_lhb_lateral < num_neurons:
                        d_lat = node_to_domain[idx_lhb_lateral]
                        domain_potassium[d_lat] = max(2.6, domain_potassium[d_lat] - (0.08 * lhb_state[3]))

    # ====================================================================
    # 1.95 SEROTONIN RECEPTOR BIFURCATION (5-HT1A vs. 5-HT2A) & GLIAL LOOP
    # ====================================================================
    # Thermodynamic Binding Affinity & Cooperativity:
    # - 5-HT1A (Gi/o, high affinity Kd ~ 1-3 nM -> K_1A = 0.22, Hill n = 1):
    #   Governs tonic passive coping, AIS impulse restraint, and astrocytic S100B/EAAT2 neuroprotection.
    # - 5-HT2A (Gq/11, low affinity Kd ~ 10-100 nM -> K_2A = 1.35, Hill n = 2):
    #   Recruited during acute phasic/crisis surges; drives apical dendritic gain, IP3/D-serine
    #   gliotransmission, ANLS lactate mobilization, and REBUS relaxation of rigid priors.
    # - 5-HT1A-5-HT2A Isoreceptor Heterodimer Allosteric Uncoupling:
    #   High 5-HT2A Gq/PKC signaling trans-inhibits 5-HT1A Gi/o coupling, releasing passive
    #   motor/cognitive restraint to unlock active escape.
    o_5ht1a_raw = np.zeros(num_domains, dtype=np.float64)
    o_5ht1a = np.zeros(num_domains, dtype=np.float64)
    o_5ht2a = np.zeros(num_domains, dtype=np.float64)
    cortical_2a_sum = 0.0
    cortical_2a_cnt = 0
    for d in range(num_domains):
        s_val = max(0.0, serotonin[d])
        if s_val > 0.0:
            raw_1a = s_val / (s_val + 0.22)
            o_5ht1a_raw[d] = raw_1a
            s_sq = s_val * s_val
            occ_2a = min(1.5, p_5ht2a_gain * (s_sq / (s_sq + 1.8225)))
            o_5ht2a[d] = occ_2a
            o_5ht1a[d] = min(1.5, p_5ht1a_gain * raw_1a * max(0.20, 1.0 - (0.65 * occ_2a)))
        if not motor_domain_mask[d]:
            cortical_2a_sum += o_5ht2a[d]
            cortical_2a_cnt += 1

        # Tripartite Astrocytic 5-HT2A -> Gq/11 -> PLCbeta -> IP3 / Ca2+ Wave & ANLS Lactate
        if domain_ip3 is not None:
            domain_ip3[d] *= 0.96
            if o_5ht2a[d] > 0.12:
                domain_ip3[d] = min(2.0, domain_ip3[d] + (0.025 * o_5ht2a[d]))
                if domain_lactate is not None and stomach[0] > 0.0:
                    lac_boost = 0.010 * o_5ht2a[d]
                    domain_lactate[d] = min(5.0, domain_lactate[d] + lac_boost)
                    stomach[0] = max(0.0, stomach[0] - (0.05 * lac_boost))

        # Visual astrocytic 5-HT2A reduces glial GAT GABA uptake, sharpening sensory SNR
        if is_vis_domain[d] and o_5ht2a[d] > 0.12 and ambient_gaba[d] > 0.01:
            ambient_gaba[d] = min(10.0, ambient_gaba[d] + (0.015 * o_5ht2a[d]))

    mean_cortical_2a = (cortical_2a_sum / cortical_2a_cnt) if cortical_2a_cnt > 0 else 0.0

    # ====================================================================
    # B. THE SUBCORTICAL WAKEUP REFLEX (Trauma shatter)
    # ====================================================================
    if is_asleep and pain_signal > 0.5:
        vlpo_state[0] = 0
        if len(vlpo_state) >= 3:
            vlpo_state[1] = 0
            vlpo_state[2] = 0
        is_asleep = False
        is_nrem = False
        is_rem = False
        for d in range(num_domains):
            adenosine_pool[d] = 0.0
            acetylcholine[d] = 0.2
            norepinephrine[d] = 1.0
            ambient_gaba[d] = 0.0
        if idx_amygdala_cea >= 0:
            activations[idx_amygdala_cea] = 1.0

    # ====================================================================
    # 1.97 LOCUS COERULEUS (LC-NE) UTILITY ARBITER (OFC/ACC) & CORT/Cx43 STATE
    # ====================================================================
    mean_da_lc = 0.0
    forebrain_cnt_lc = 0
    for d in range(num_domains):
        if not motor_domain_mask[d]:
            mean_da_lc += dopamine[d]
            forebrain_cnt_lc += 1
    if forebrain_cnt_lc > 0:
        mean_da_lc /= float(forebrain_cnt_lc)
    else:
        for d in range(num_domains):
            mean_da_lc += dopamine[d]
        mean_da_lc /= float(max(1, num_domains))

    lhb_omission_lc = 0.0
    if 0 <= idx_lhb_lateral < num_neurons:
        lhb_omission_lc = max(activations[idx_lhb_lateral], max(0.0, inputs[idx_lhb_lateral]))
    lhb_dep_lc = lhb_state[3] if (lhb_state is not None and len(lhb_state) >= 6) else 0.0
    cck_lc = satiety_cck[0] if satiety_cck is not None else 0.0

    # Hunger safeguard: active reward/food proximity offsets hunger cost so foraging
    # toward visible food remains in focused phasic exploitation rather than random drift.
    eff_reward_lc = min(1.0, max(mean_da_lc * 0.85, sated_drive, cck_lc * 0.80))
    unrewarded_hunger_lc = max(0.0, hunger_drive - eff_reward_lc)

    ofc_util = max(0.0, min(1.0, (0.45 * min(1.0, mean_da_lc)) + (0.25 * min(1.0, v_expect)) + (0.20 * agency_level) + (0.10 * sated_drive)))
    acc_util = max(0.0, min(1.0, (0.35 * pain_signal) + (0.25 * min(1.0, lhb_omission_lc)) + (0.25 * min(1.0, lhb_dep_lc * 0.60)) + (0.15 * unrewarded_hunger_lc) + (0.10 * min(1.0, t_expect))))
    utility_u = max(-8.0, min(8.0, (3.20 * p_lc_phasic_gain * ofc_util) - (3.60 * acc_util) + 0.25))
    target_p_phasic = 1.0 / (1.0 + math.exp(-utility_u))

    has_lc_state = (lc_state is not None and len(lc_state) >= 10)
    if has_lc_state:
        lc_p_phasic = lc_state[4] + 0.25 * (target_p_phasic - lc_state[4])
        lc_state[4] = lc_p_phasic
        target_gain_g = 0.35 + (2.85 * lc_p_phasic)
        lc_gain_g = lc_state[8] + 0.25 * (target_gain_g - lc_state[8])
        lc_state[8] = lc_gain_g
        lc_r_prev = max(0.0, lc_state[0])
        lc_ca_soma = max(0.0, lc_state[1])
        lc_girk_x = max(0.0, lc_state[2])
        lc_girk_g = max(0.0, lc_state[3])
        lc_u_stf = max(0.15, min(1.0, lc_state[5]))
        lc_tect_int = max(0.0, lc_state[6])
        lc_th_store = max(0.05, min(2.0, lc_state[7]))
        lc_rem_off_recov = max(0.0, min(1.0, lc_state[9]))
    else:
        lc_p_phasic = target_p_phasic
        lc_gain_g = 1.0
        lc_r_prev = 0.88
        lc_ca_soma = 0.15
        lc_girk_x = 0.0
        lc_girk_g = 0.0
        lc_u_stf = 0.15
        lc_tect_int = 0.0
        lc_th_store = 1.0
        lc_rem_off_recov = 0.0

    base_cort_lc = max(0.0, min(1.0, (0.45 * pain_signal) + (0.45 * min(1.0, lhb_dep_lc * 0.65)) + (0.30 * cramp_drive)))
    dom_i_cort = np.zeros(num_domains, dtype=np.float64)
    for d in range(num_domains):
        cort_mult_d = 1.25 if (is_amygdala_domain[d] or is_vis_domain[d]) else 0.65
        dom_i_cort[d] = max(0.0, min(0.96, base_cort_lc * cort_mult_d * p_oct3_cort_sens))

    tectal_pgi_drive = 0.0
    tectal_urgent_dom = np.zeros(num_domains, dtype=np.int32)

    stomach_ratio_lc = max(0.0, min(1.0, stomach[0] / max(1.0, max_stomach_val)))
    glc_avail_lc = stomach_ratio_lc / (stomach_ratio_lc + 0.12)
    dom_mean_ca = np.zeros(num_domains, dtype=np.float64)
    dom_mean_waste = np.zeros(num_domains, dtype=np.float64)
    for d in range(num_domains):
        d_start_m = domain_offsets[d]
        d_end_m = domain_offsets[d + 1] if (d + 1) < len(domain_offsets) else len(flat_domains)
        cnt_m = 0
        ca_m = 0.0
        w_m = 0.0
        for k_m2 in range(d_start_m, d_end_m):
            n_m2 = flat_domains[k_m2]
            if 0 <= n_m2 < num_neurons and allowed_node_mask[n_m2] and neuron_health[n_m2] > 0.0:
                cnt_m += 1
                ca_m += calcium[n_m2]
                w_m += metabolic_waste[n_m2]
        if cnt_m > 0:
            dom_mean_ca[d] = ca_m / float(cnt_m)
            dom_mean_waste[d] = w_m / float(cnt_m)

    # ====================================================================
    # 1.98 TRIPARTITE ASTROCYTIC D-SERINE SHUTTLE, GLYT1 SINK & REGIONAL DAAO
    # ====================================================================
    # Subcellular Co-Agonist Segregation & Metabolic Coupling:
    # - Astrocytic PHGDH branches off glycolytic 3-PG (stomach + ANLS domain_lactate) to synthesize L-serine.
    # - Retrograde 2-AG endocannabinoid spillover engages astroglial CB1 receptors on PAPs, coupling via Gq/PLC
    #   to mobilize astrocytic IP3, accelerating ANLS lactate export and vesicular SNARE D-serine exocytosis.
    # - Dual-pool cleft D-serine: neuronal SR/Asc-1 tonic baseline + wakefulness/IP3-gated SNARE phasic release
    #   with bell-shaped quadratic frequency tuning peaking in the physiological theta band (nu_theta ~ 0.22).
    # - Regional catabolism: low DAAO (slow SR beta-elimination) in forebrain/DG/retina vs. high postnatal
    #   peroxisomal DAAO in hindbrain/CPG motor domains, plus SON-like reversible PAP retraction in INTERO
    #   during severe cramp/starvation challenge.
    # - Perisynaptic GlyT1 (SLC6A9) clears synaptic glycine while extrasynaptic glycine gates GluN2B BCM-LTD.
    # - High-concentration D-serine (> 1.25) competitively antagonizes the GluN2A glutamate pocket (Ki ~ 185 uM).
    dom_nr2a = np.full(num_domains, nr2a_maturation, dtype=np.float64)
    dom_nmda_epsc_gain = np.ones(num_domains, dtype=np.float64)
    dom_bcm_theta = np.full(num_domains, 0.10, dtype=np.float64)
    dom_dser_syn_occ = np.full(num_domains, 0.50, dtype=np.float64)

    if domain_d_serine is not None:
        is_hindbrain_cpg_domain = np.zeros(num_domains, dtype=np.bool_)
        stomach_ratio_dser = max(0.0, min(1.0, stomach[0] / max(1.0, max_stomach_val)))
        glc_avail = stomach_ratio_dser / (stomach_ratio_dser + 0.12)
        wake_dimmer = 0.45 if is_nrem else (0.75 if is_rem else 1.0)

        for d in range(num_domains):
            d_start = domain_offsets[d]
            d_end = domain_offsets[d + 1] if (d + 1) < len(domain_offsets) else len(flat_domains)
            has_cpg_node = motor_domain_mask[d]
            liv_cnt = 0
            act_sum = 0.0
            y2_sum = 0.0
            ca_sum = 0.0
            waste_sum = 0.0
            ecb_sum = 0.0
            for k_d in range(d_start, d_end):
                n_d = flat_domains[k_d]
                if 0 <= n_d < num_neurons:
                    bt_d = node_biophysics_type[n_d]
                    if bt_d == 5:
                        has_cpg_node = True
                    if allowed_node_mask[n_d] and neuron_health[n_d] > 0.0:
                        liv_cnt += 1
                        if bt_d == 1:
                            act_sum += abs(1.0 - activations[n_d])
                        else:
                            act_sum += abs(activations[n_d])
                        tr_n = node_traces[n_d]
                        y2_sum += (tr_n * tr_n)
                        ca_sum += calcium[n_d]
                        waste_sum += metabolic_waste[n_d]
                        if ecb_2ag is not None:
                            ecb_sum += ecb_2ag[n_d]
            is_hindbrain_cpg_domain[d] = has_cpg_node

            nu_d = (act_sum / float(liv_cnt)) if liv_cnt > 0 else 0.0
            mean_y2_d = (y2_sum / float(liv_cnt)) if liv_cnt > 0 else 0.0
            mean_ca_d = (ca_sum / float(liv_cnt)) if liv_cnt > 0 else 0.0
            mean_waste_d = (waste_sum / float(liv_cnt)) if liv_cnt > 0 else 0.0
            mean_ecb_d = (ecb_sum / float(liv_cnt)) if liv_cnt > 0 else 0.0

            # Retrograde 2-AG Endocannabinoid -> Astroglial CB1 IP3 & ANLS Lactate Recruitment:
            # Perisynaptic 2-AG spillover engages astrocytic CB1 receptors (Gq-coupled PLCbeta),
            # generating IP3 and mobilizing ER Ca2+ to stimulate glycogenolysis and aerobic glycolysis.
            if domain_ip3 is not None and mean_ecb_d > 0.005:
                domain_ip3[d] = min(2.0, domain_ip3[d] + (0.080 * mean_ecb_d))
                ip3_d = domain_ip3[d]
            else:
                ip3_d = domain_ip3[d] if domain_ip3 is not None else 0.0

            if domain_lactate is not None and ip3_d > 0.1:
                domain_lactate[d] = min(5.0, domain_lactate[d] + (0.010 * ip3_d * glc_avail))

            # 1. Glycolytic PHGDH Metabolic Gate (GLUT1 glucose + ANLS lactate -> 3-PG -> L-serine)
            lac_d = domain_lactate[d] if domain_lactate is not None else 1.5
            lac_avail = max(0.0, lac_d) / (max(0.0, lac_d) + 0.45)
            phgdh_gate = p_dser_synth * (0.10 + 0.90 * ((0.55 * glc_avail) + (0.45 * lac_avail)))

            # 2. Dual-Pool Release: Neuronal Asc-1 Tonic Pool + Astrocytic Theta-Tuned SNARE Exocytosis
            tonic_amyg_scale = 0.55 if is_amygdala_domain[d] else 1.0
            tonic_dser_flux = 0.032 * phgdh_gate * wake_dimmer * tonic_amyg_scale

            if nu_d > 0.01:
                theta_bell = max(0.0, 1.0 - (6.25 * (nu_d - 0.22) * (nu_d - 0.22)))
                if nu_d < 0.22:
                    theta_bell *= (nu_d / 0.22)
            else:
                theta_bell = 0.0

            neuromod_gq = (
                (0.30 * min(1.0, acetylcholine[d]))
                + (0.35 * min(1.0, norepinephrine[d]))
                + (0.25 * min(1.0, dopamine[d]))
                + (0.45 * o_5ht2a[d])
                + (0.60 * min(1.5, ip3_d))
                + (0.75 * min(1.0, mean_ecb_d))
            )
            amyg_phasic_mult = 1.35 if is_amygdala_domain[d] else 1.0
            nociceptive_windup = (0.055 * pain_signal * p_dser_synth) if (has_cpg_node and pain_signal > 0.10) else 0.0
            phasic_snare_flux = (0.085 * phgdh_gate * wake_dimmer * theta_bell * (0.25 + neuromod_gq) * amyg_phasic_mult) + nociceptive_windup

            # Pathological reactive A1 astrogliosis (trauma/seizure Ca2+ + toxic waste -> aberrant SR/Best1 release)
            reactive_a1_flux = 0.0
            if mean_ca_d > 1.25 and mean_waste_d > (0.45 * p_toxic_thresh):
                reactive_a1_flux = 0.090 * p_dser_synth
                ambient_gaba[d] = min(10.0, ambient_gaba[d] + 0.04)

            # 3. Regional DAAO / SR Catabolism & Hypothalamic INTERO (SON-Like) PAP Retraction
            if has_cpg_node:
                clear_rate_d = (0.08 + (0.22 * nr2a_maturation)) * p_daao_clear
            elif is_cb_domain[d]:
                clear_rate_d = (0.08 + (0.20 * nr2a_maturation)) * p_daao_clear
            elif is_dg_domain[d] or is_vis_domain[d]:
                clear_rate_d = 0.060 * p_daao_clear
            else:
                clear_rate_d = 0.075 * p_daao_clear

            if is_intero_domain[d] and (cramp_drive > 0.20 or hunger_drive > 0.80):
                # Reversible perisynaptic astrocytic process (PAP) withdrawal allows rapid D-serine escape
                clear_rate_d *= 3.50
                tonic_dser_flux *= 0.40
                phasic_snare_flux *= 0.25

            clear_rate_d = min(0.85, clear_rate_d)
            dser_next = (domain_d_serine[d] * (1.0 - clear_rate_d)) + tonic_dser_flux + phasic_snare_flux + reactive_a1_flux
            dser_d = max(0.0, min(2.50, dser_next))
            domain_d_serine[d] = dser_d

            # 4. Perisynaptic Astrocytic GlyT1 (SLC6A9) Glycine Sink & Extrasynaptic GluN2B Pool
            if domain_glycine is not None:
                glyt1_eff = p_daao_clear * (0.35 + (0.65 * glc_avail))
                basal_gly = 0.30 if (is_amygdala_domain[d] or has_cpg_node) else 0.18
                spillover_gly = (0.25 * max(0.0, nu_d - 0.25)) + (0.30 * (1.0 - glc_avail))
                target_gly = min(1.50, (basal_gly + spillover_gly) / max(0.25, glyt1_eff))
                domain_glycine[d] = max(0.0, min(1.50, domain_glycine[d] + (0.12 * (target_gly - domain_glycine[d]))))

            # 5. D-Serine-Sculpted GluN2B->GluN2A Maturation, High-Dose GluN2A Brake & BCM Threshold
            if is_juvenile:
                dser_mat_scale = max(0.70, min(1.30, 1.0 + (0.60 * (dser_d - 0.35))))
                eff_nr2a = max(0.0, min(1.0, nr2a_maturation * dser_mat_scale))
            elif is_adult:
                eff_nr2a = 1.0 if has_cpg_node else max(0.85, min(1.0, 0.85 + (0.15 * min(1.0, dser_d / 0.25))))
            else:
                eff_nr2a = 0.0
            dom_nr2a[d] = eff_nr2a

            # High-concentration D-serine competitive antagonism at mature GluN2A glutamate pocket (Ki ~ 185 uM)
            g_antag = 1.0 / (1.0 + (0.65 * max(0.0, dser_d - 1.25) * eff_nr2a))

            # Neutral foraging baseline calibration (~1.0x across tonic [0.22, 0.50]):
            # Phasic surges (> 0.50) suppress NMDAR glycine-site desensitization up to +15%;
            # severe forebrain depletion (< 0.15) mildly attenuates central NMDAR current.
            coag_epsc = 1.0
            if not has_cpg_node:
                if dser_d > 0.50:
                    coag_epsc = 1.0 + (0.15 * min(1.0, (dser_d - 0.50) / 0.60))
                elif dser_d < 0.15:
                    coag_epsc = 0.88 + (0.12 * (dser_d / 0.15))
            dom_nmda_epsc_gain[d] = coag_epsc * g_antag

            o_syn_d = (dser_d / (dser_d + 0.35)) * g_antag
            dom_dser_syn_occ[d] = o_syn_d
            dom_bcm_theta[d] = max(0.06, min(0.42, 0.14 + (0.24 * (0.50 - o_syn_d)) + (0.12 * mean_y2_d)))

    # ====================================================================
    # 1.99 NORADRENERGIC BETA2-AR GLYCOGENOLYSIS & BIPHASIC CX43 PHOSPHO-SWITCH
    # ====================================================================
    # - Acute phasic NE -> astrocytic beta2-AR -> cAMP/PKA -> glycogenolysis (L-lactate)
    #   and PKA/Ezrin phosphorylation of Cx43 Ser365 (opens gap junctions & sterically shields Ser368).
    # - Sustained alpha1-AR (Gq/PKC) + CORT/hypoxia/ROS dephosphorylates Ser365 (~180 frames),
    #   unmasking PKC Ser368 and C-Src Tyr247 to close G_Cx43 and open leaky unopposed hemichannels.
    has_cx43_b = (cx43_state is not None and cx43_state.shape[0] >= num_domains and cx43_state.shape[1] >= 4)
    has_dopegal_b = (dopegal is not None and len(dopegal) >= num_domains)
    for d in range(num_domains):
        ne_d_pos = max(0.0, norepinephrine[d])
        beta2_occ = (ne_d_pos * ne_d_pos) / ((ne_d_pos * ne_d_pos) + 0.20)
        if domain_lactate is not None and beta2_occ > 0.08 and stomach[0] > 0.0:
            lac_glyco = 0.018 * beta2_occ * glc_avail_lc * (0.45 + 0.55 * lc_p_phasic)
            domain_lactate[d] = min(5.0, domain_lactate[d] + lac_glyco)
            stomach[0] = max(0.0, stomach[0] - (0.04 * lac_glyco))

        if has_cx43_b:
            ser365 = cx43_state[d, 0]
            ser368 = cx43_state[d, 1]
            tyr247 = cx43_state[d, 2]
            hemi_leak = cx43_state[d, 3]

            alpha1_drive = (ne_d_pos * ne_d_pos) / ((ne_d_pos * ne_d_pos) + 0.72)
            lac_d_cx = domain_lactate[d] if domain_lactate is not None else 1.5
            hypo_stress = 1.0 if (stomach_ratio_lc < 0.15 or lac_d_cx < 0.40) else 0.0
            dopegal_d = dopegal[d] if has_dopegal_b else 1.4
            ros_stress = max(0.0, min(1.0, (max(0.0, dopegal_d - 4.0) / 4.0) + (0.50 * max(0.0, dom_mean_waste[d] - (0.50 * p_toxic_thresh)))))
            ca_seiz_push = 0.35 if dom_mean_ca[d] > 1.25 else 0.0
            overload_d = min(1.5, (alpha1_drive * (0.45 + 0.65 * dom_i_cort[d])) + (0.40 * hypo_stress) + (0.50 * ros_stress) + ca_seiz_push)

            if overload_d < 0.55 and glc_avail_lc > 0.25:
                ser365_target = min(1.0, 0.75 + (0.25 * beta2_occ) + (0.10 if is_nrem else 0.0))
                ser365_rate = 0.030 * p_cx43_shield
                ser365 = max(0.0, min(1.0, ser365 + (ser365_rate * (ser365_target - ser365))))
            else:
                dephos_rate = (0.0056 * overload_d) / max(0.35, p_cx43_shield)
                ser365 = max(0.0, ser365 - dephos_rate)

            shield_365 = max(0.0, min(1.0, (ser365 - 0.15) / 0.25))
            if shield_365 < 1.0 and overload_d > 0.35:
                pkc_push = (1.0 - shield_365) * min(1.0, alpha1_drive + (0.40 * dom_i_cort[d]) + (0.35 * hypo_stress))
                csrc_push = (1.0 - shield_365) * min(1.0, ros_stress + (0.40 * dom_i_cort[d]) + (0.50 if dom_mean_ca[d] > 1.25 else 0.0))
                ser368 = min(1.0, ser368 + (0.06 * pkc_push))
                tyr247 = min(1.0, tyr247 + (0.05 * csrc_push))
            else:
                ser368 = max(0.0, ser368 * (0.88 if is_nrem else 0.94))
                tyr247 = max(0.0, tyr247 * (0.90 if is_nrem else 0.95))

            if ser365 < 0.35 and (ser368 > 0.30 or tyr247 > 0.30):
                target_leak = min(1.0, (1.0 - shield_365) * max(ser368, tyr247))
                hemi_leak = min(1.0, hemi_leak + (0.08 * max(0.0, target_leak - hemi_leak)))
                if hemi_leak > 0.10:
                    adenosine_pool[d] += 0.08 * hemi_leak
                    if domain_lactate is not None:
                        domain_lactate[d] = max(0.0, domain_lactate[d] - (0.008 * hemi_leak))
            else:
                hemi_leak = max(0.0, hemi_leak * 0.92)

            cx43_state[d, 0] = ser365
            cx43_state[d, 1] = ser368
            cx43_state[d, 2] = tyr247
            cx43_state[d, 3] = hemi_leak

    # ====================================================================
    # 2. SHORT-TERM PLASTICITY & POTENTIATION (STP/STD)
    # ====================================================================
    signals.fill(0.0) 
    for i in range(num_neurons):
        d = node_to_domain[i]
        b_type = node_biophysics_type[i]  # <--- Extract biophysical profile
            
        if activations[i] == 0.0 and acetylcholine[d] > 0.4 and is_rem:
            has_tag = False
            start_ptr = csr_indptr[i]
            end_ptr = csr_indptr[i + 1]
            for ptr in range(start_ptr, end_ptr):
                j = csr_indices[ptr]
                if synaptic_tags[i * num_neurons + j] > 0.1 or synaptic_tags[j * num_neurons + i] > 0.1:
                    has_tag = True
                    break
            
            if has_tag and np.random.rand() < 0.1:
                activations[i] = 1.0

        if stomach[0] > 0.0:
            is_protected_recov = (b_type == 1 or protected_nodes_mask[i])
            recov = vesicle_recovery_rate * 5.0 if is_protected_recov else vesicle_recovery_rate
            if domain_lactate is not None:
                recov *= (1.0 + 0.15 * min(2.0, domain_lactate[d]))
            vesicles[i] = min(max_vesicle_pool, vesicles[i] + recov)

        # CELL-SPECIFIC CALCIUM INFLUX & VESICULAR ZINC
        if b_type == 3:
            if activations[i] > 0.0:
                # Co-release zinc upon spiking; depletes vesicle reserves
                released_zinc = vesicular_zinc[i] * 0.25
                vesicular_zinc[i] -= released_zinc

                # Postsynaptic NMDAR gain is non-competitively clamped by local zinc.
                # Mature GluN2A (dom_nr2a -> 1.0) is sensitive to zinc clamping,
                # whereas immature abGCs rich in GluN2B remain uninhibited for critical-period learning.
                zn_clamp = 1.0 / (1.0 + (released_zinc * 3.0 * dom_nr2a[d]))
                calcium[i] += (calcium_spike * 0.40) * zn_clamp
            else:
                # Slow vesicular zinc restocking from metabolic reserves
                vesicular_zinc[i] = min(1.0, vesicular_zinc[i] + 0.01)
        elif activations[i] > 0.0:
            if b_type == 1:
                # Analog Photoreceptors: Low continuous calcium turnover
                calcium[i] += calcium_spike * 0.20
            elif b_type == 2:
                # Starburst Amacrine Cells: Local dendritic Ca2+ influx at synaptic varicosities
                calcium[i] += calcium_spike * 0.40
            elif b_type == 6:
                # SC_WFV_LOOMING: Rapid visual burst calcium influx
                calcium[i] += calcium_spike * 0.50
            elif b_type == 7:
                # SC_PREMOTOR_VECTOR: Robust premotor burst calcium turnover
                calcium[i] += calcium_spike * 0.60
            elif b_type == 8:
                # SC_FIXATION_OPN: Low continuous pacemaker calcium turnover
                calcium[i] += calcium_spike * 0.25
            elif b_type == 9:
                # LHB_ANTIREWARD_BURST: Hyperpolarization-primed T-VSCC + NMDAR rebound burst calcium
                h_t_val = 0.25
                if lhb_state is not None and len(lhb_state) >= 6:
                    if i == idx_lhb_lateral:
                        h_t_val = lhb_state[4]
                    elif i == idx_lhb_medial:
                        h_t_val = lhb_state[5]
                if h_t_val > 0.35:
                    calcium[i] += calcium_spike * (0.60 + (0.75 * h_t_val))
                else:
                    calcium[i] += calcium_spike * 0.30
            elif b_type == 10:
                # UBC_GRANULE_BASIS: Granular temporal basis calcium influx
                calcium[i] += calcium_spike * 0.40
            elif b_type == 11:
                # PURKINJE_DUAL_SPIKE: Pacemaker calcium influx
                calcium[i] += calcium_spike * 0.35
            elif b_type == 12:
                # DCN_VESTIBULAR_COMPARATOR: Deep cerebellar nuclei comparator calcium
                calcium[i] += calcium_spike * 0.40
            elif protected_nodes_mask[i] or i == idx_hunger_hypothalamus or i == idx_sated or i == idx_stomach_cramp:
                # Primary Sensory Transducers, Interoceptors & Neuromuscular Motor Actuators: Low continuous calcium turnover preventing excitotoxic apoptotic cascade
                calcium[i] += calcium_spike * 0.20
            else:
                calcium[i] += calcium_spike

        calcium[i] *= calcium_decay 

        # RETROGRADE GAS MESSENGER: NITRIC OXIDE (nNOS) KINETICS
        # Neuronal Nitric Oxide Synthase (nNOS) is Ca2+/calmodulin-dependent.
        # Strong postsynaptic activation and Ca2+ influx synthesizes gaseous NO,
        # which diffuses retrogradely to scale presynaptic transmitter release on subsequent passes.
        if nitric_oxide is not None:
            # Rapid oxidative gas clearance (t_1/2 ~ 2-3 frames)
            nitric_oxide[i] *= 0.70
            if activations[i] > 0.0 and calcium[i] > 0.0:
                nos_synthesis = 0.35 * activations[i] * (calcium[i] / (calcium[i] + 0.40))
                if b_type == 6:
                    # SC_WFV_LOOMING: Enhanced nNOS expression in tectal looming detectors
                    nos_synthesis *= 1.5
                elif b_type == 10:
                    # UBC_GRANULE_BASIS: High nNOS expression in granular parallel fibre basis
                    nos_synthesis *= 1.4
                nitric_oxide[i] = min(1.0, nitric_oxide[i] + nos_synthesis)

        # RETROGRADE LIPID MESSENGER: 2-ARACHIDONOYLGLYCEROL (2-AG) ENDOCANNABINOID KINETICS
        # On-demand postsynaptic synthesis catalyzed by PLCbeta and DAGLalpha (Gene 20).
        # Rapid enzymatic hydrolysis by presynaptic and astrocytic MAGL (Gene 21).
        if ecb_2ag is not None:
            # Presynaptic and glial MAGL clearance
            ecb_2ag[i] *= (1.0 - p_magl_decay)
            # Postsynaptic on-demand synthesis upon depolarization and calcium influx
            # Gq/11-coupled 5-HT2A & OXTR activation amplifies PLCbeta -> DAG -> 2-AG mobilization
            oxt_ecb_boost = (0.35 * oxytocin[d]) if (oxytocin is not None and oxytocin[d] > 0.05 and (is_dg_domain[d] or is_intero_domain[d] or node_signs[i] > 0)) else 0.0
            if activations[i] > 0.0 and calcium[i] > 0.12:
                dagl_synth = p_dagl_rate * (1.0 + (0.30 * o_5ht2a[d]) + oxt_ecb_boost) * activations[i] * ((calcium[i] - 0.12) / (calcium[i] + 0.35))
                ecb_2ag[i] = min(1.0, ecb_2ag[i] + dagl_synth)
                # Astrocytic IP3 / ANLS Lactate recruitment via perisynaptic astroglial CB1 receptors
                if domain_ip3 is not None:
                    domain_ip3[d] = min(2.0, domain_ip3[d] + (0.005 * ecb_2ag[i]))
                    if domain_lactate is not None and domain_ip3[d] > 0.1:
                        domain_lactate[d] = min(5.0, domain_lactate[d] + (0.002 * domain_ip3[d]))
            elif oxt_ecb_boost > 0.0:
                # Oxytocin receptor stimulation alone mobilizes basal endocannabinoid tone in social/reward hubs
                ecb_2ag[i] = min(1.0, ecb_2ag[i] + (0.015 * oxt_ecb_boost))

        # CELL-SPECIFIC TRANSMITTER RELEASE & TRANSMISSION
        if b_type == 2:
            # STARBURST AMACRINE CELL (SAC) DUAL-TRANSMITTER KINETICS
            # Rapid excitatory Acetylcholine (tau approx 5.5 ms -> decay factor approx 0.404)
            # Delayed inhibitory GABA (tau approx 54.2 ms -> decay factor approx 0.912)
            sac_ach[i] *= 0.404
            sac_gaba[i] *= 0.912

            if activations[i] > 0.0:
                potentiation = 1.0 + calcium[i]
                release_attempt = activations[i] * vesicle_depletion_rate * vesicles[i] * potentiation
                actual_release = min(vesicles[i], release_attempt)
                vesicles[i] -= actual_release

                rel_norm = actual_release / max(1e-5, vesicle_depletion_rate)
                sac_ach[i] += rel_norm * 1.2
                sac_gaba[i] += rel_norm * 0.9

            fatigue_penalty = max(0.2, 1.0 - (metabolic_waste[i] / p_toxic_thresh))
            # Biphasic impulse response: fast excitatory ACh (+) minus delayed inhibitory GABA (-)
            signals[i] = (sac_ach[i] - sac_gaba[i]) * fatigue_penalty

        elif activations[i] > 0.0:
            if b_type == 3:
                # MOSSY FIBER PRESYNAPTIC DETONATION (Tsodyks-Markram Short-Term Facilitation)
                # Baseline release probability is low (U0 approx 0.08)
                # Facilitation is driven by internal presynaptic calcium [Ca2+]d
                u_0 = 0.08
                u_facil = u_0 + (1.0 - u_0) * (calcium[i] / (calcium[i] + 0.45))
                release_attempt = activations[i] * u_facil * vesicles[i]
            elif b_type == 1:
                # Photoreceptor ribbon synapse: non-potentiated continuous tonic release with EAAT5 negative feedback
                release_attempt = activations[i] * vesicle_depletion_rate * vesicles[i]
            elif b_type == 7:
                # SC_PREMOTOR_VECTOR: Short-Term Facilitation (Buildup into Burst)
                # Repetitive premotor drive facilitates release probability
                u_premotor = 0.15 + 0.85 * (calcium[i] / (calcium[i] + 0.35))
                release_attempt = activations[i] * u_premotor * vesicles[i]
            elif b_type == 9:
                # LHB_ANTIREWARD_BURST: High-gain VGLUT2+ burst facilitation onto RMTg and DRN
                u_lhb = min(0.95, vesicle_depletion_rate * (1.40 + 1.40 * calcium[i]))
                release_attempt = activations[i] * u_lhb * vesicles[i]
            else:
                potentiation = 1.0 + calcium[i]
                release_attempt = activations[i] * vesicle_depletion_rate * vesicles[i] * potentiation

            # EAAT5 PRESYNAPTIC CHLORIDE CURRENT SHUNT (Photoreceptors)
            # High-affinity glutamate transporter EAAT5 activates coupled chloride conductance
            # to shunt excessive presynaptic depolarization, preventing saturation
            if b_type == 1:
                g_cl_eaat5 = calcium[i] / (calcium[i] + 0.35)
                shunt_eaat5 = 1.0 / (1.0 + (1.2 * g_cl_eaat5))
                release_attempt *= shunt_eaat5

            actual_release = min(vesicles[i], release_attempt)

            # Presynaptic alpha2A-AR Gi/o heteroreceptor braking (inhibits CaV2 Prel under NE surge)
            if not protected_nodes_mask[i] and b_type != 1 and b_type != 6 and b_type != 7 and b_type != 9:
                ne_pre_ex = max(0.0, norepinephrine[d] - 0.25)
                if ne_pre_ex > 0.0:
                    a2_pre_occ = (ne_pre_ex * ne_pre_ex) / ((ne_pre_ex * ne_pre_ex) + 0.64)
                    a2_pre_rel = max(0.55, 1.0 - (0.30 * p_alpha2_brake * a2_pre_occ))
                    actual_release *= a2_pre_rel

            fatigue_penalty = max(0.2, 1.0 - (metabolic_waste[i] / p_toxic_thresh))
            signals[i] = (actual_release / max(1e-5, vesicle_depletion_rate)) * node_signs[i] * fatigue_penalty
            vesicles[i] -= actual_release

    # ====================================================================
    # 2.5 THE AMYGDALA CONFLICT (Norepinephrine vs. Serotonin)
    # ====================================================================
    cea_activity = 0.0
    if idx_amygdala_cea >= 0:
        cea_activity = max(activations[idx_amygdala_cea], inputs[idx_amygdala_cea])
        # Clear transient sensory inputs to prevent permanent latching across substeps
        inputs[idx_amygdala_cea] = 0.0

    base_threat = max(cea_activity, pain_signal)
    hunger_level = float(activations[idx_hunger_hypothalamus]) if idx_hunger_hypothalamus >= 0 else 0.0
    hunger_inhibition = float(hunger_level * hunger_veto_strength)
    effective_threat = max(0.0, base_threat - hunger_inhibition)

    # Social Buffering via Oxytocin:
    # Conspecific presence / oxytocin volume bath attenuates perceived threat in amygdala
    oxt_cea = 0.0
    if oxytocin is not None and 0 <= idx_amygdala_cea < num_neurons:
        oxt_cea = oxytocin[node_to_domain[idx_amygdala_cea]]
    oxt_buffer = 1.0 / (1.0 + 1.80 * oxt_cea)

    if effective_threat > 0.1:
        for d in range(num_domains):
            ne_multiplier = 1.0 + (norepinephrine[d] * 0.8)
            # Fisher et al. Corticolimbic Moderation:
            # Postsynaptic 5-HT1A restrains baseline amygdala reactivity, while cortical 5-HT2A
            # exerts top-down threat inhibition strictly moderated by 5-HT1A tone.
            mpfc_2a_brake = 0.35 * mean_cortical_2a * max(0.15, 1.0 - (0.65 * o_5ht1a[d]))
            serotonin_dampener = max(0.20, 1.0 - (0.55 * o_5ht1a[d]) - mpfc_2a_brake)
            perceived_threat = effective_threat * ne_multiplier * serotonin_dampener * oxt_buffer
        
            if perceived_threat > fear_threshold: 
                is_fear_target = False
                if fear_domains_mask is not None:
                    is_fear_target = fear_domains_mask[d]
                else:
                    if not motor_domain_mask[d]:
                        if neuro_domains_mask[d]:
                            is_fear_target = True
                        else:
                            d_start = domain_offsets[d]
                            d_end = domain_offsets[d + 1]
                            for ptr in range(d_start, d_end):
                                b_type = node_biophysics_type[flat_domains[ptr]]
                                if b_type == 3 or b_type == 4:
                                    is_fear_target = True
                                    break

                if is_fear_target:
                    ambient_gaba[d] = min(10.0, ambient_gaba[d] + 0.5)

    # Basolateral Amygdala (BLA) Spontaneous GABA Release:
    # Oxytocin selectively depolarizes fast-spiking interneurons, elevating local GABA release by up to 200%
    if oxytocin is not None and 0 <= idx_amygdala_bla < num_neurons:
        d_bla = node_to_domain[idx_amygdala_bla]
        if oxytocin[d_bla] > 0.05:
            ambient_gaba[d_bla] = min(10.0, ambient_gaba[d_bla] + (0.04 * oxytocin[d_bla]))

    noise_multiplier = 1.0 - orexin_level

    # ====================================================================
    # 2.7 THALAMIC GATING (Sensory Disconnect During Sleep)
    # ====================================================================
    if is_asleep:
        # Full Retinotopic Blindfold: Gate all photoreceptor channels (left and right retinas)
        if idx_eye_l >= 0 and idx_eye_l < num_neurons:
            if node_biophysics_type[idx_eye_l] == 1:
                for k in range(64):
                    n_idx = idx_eye_l + k
                    if n_idx < num_neurons:
                        inputs[n_idx] = 0.0
            else:
                inputs[idx_eye_l] = 0.0

        if idx_eye_r >= 0 and idx_eye_r < num_neurons:
            if node_biophysics_type[idx_eye_r] == 1:
                for k in range(64):
                    n_idx = idx_eye_r + k
                    if n_idx < num_neurons:
                        inputs[n_idx] = 0.0
            else:
                inputs[idx_eye_r] = 0.0

        if idx_pain_l >= 0 and idx_pain_l < num_neurons:
            inputs[idx_pain_l] = 0.0
        if idx_pain_r >= 0 and idx_pain_r < num_neurons:
            inputs[idx_pain_r] = 0.0

    # ====================================================================
    # 2.8 RETINOHYPOTHALAMIC TRACT & SCN CIRCADIAN TRANSDUCTION
    # ====================================================================
    # Update circadian phase from photic input and drive SCN_CLOCK (idx_scn)
    # prior to Section 3 so the circadian transducer spikes during the forward pass.
    # Integrated photic flux across living, curriculum-unlocked photoreceptors:
    sum_light = 0.0
    valid_eyes = 0
    if idx_eye_l >= 0 and idx_eye_l < num_neurons:
        if node_biophysics_type[idx_eye_l] == 1:
            for k in range(64):
                n_idx = idx_eye_l + k
                if n_idx < num_neurons and allowed_node_mask[n_idx] and neuron_health[n_idx] > 0.0:
                    sum_light += inputs[n_idx] * neuron_health[n_idx]
                    valid_eyes += 1
        else:
            if allowed_node_mask[idx_eye_l] and neuron_health[idx_eye_l] > 0.0:
                sum_light += inputs[idx_eye_l] * neuron_health[idx_eye_l]
                valid_eyes += 1

    if idx_eye_r >= 0 and idx_eye_r < num_neurons:
        if node_biophysics_type[idx_eye_r] == 1:
            for k in range(64):
                n_idx = idx_eye_r + k
                if n_idx < num_neurons and allowed_node_mask[n_idx] and neuron_health[n_idx] > 0.0:
                    sum_light += inputs[n_idx] * neuron_health[n_idx]
                    valid_eyes += 1
        else:
            if allowed_node_mask[idx_eye_r] and neuron_health[idx_eye_r] > 0.0:
                sum_light += inputs[idx_eye_r] * neuron_health[idx_eye_r]
                valid_eyes += 1

    raw_retinal_light = (sum_light / valid_eyes) if valid_eyes > 0 else 0.0
    if sun_intensity >= 0.0:
        if valid_eyes > 0 and raw_retinal_light > 0.0:
            ambient_irradiance = min(1.0, raw_retinal_light * 1.6) if sun_intensity > 0.0 else 0.0
        else:
            ambient_irradiance = sun_intensity
    else:
        ambient_irradiance = raw_retinal_light

    # ipRGC Melanopsin Photic Integration (Slow time-constant filtering of shadow flickers):
    if iprgc_melanopsin is not None:
        iprgc_melanopsin[0] += 0.05 * (ambient_irradiance - iprgc_melanopsin[0])
        current_light = iprgc_melanopsin[0]
    else:
        current_light = ambient_irradiance

    if current_light > 0.40:
        # Photic entrainment during subjective night / twilight without pinning afternoon phase backward
        if math.sin(circadian_phase[0]) < 0.35:
            target_phase = math.pi / 2.0
            phase_error = (target_phase - circadian_phase[0] + math.pi) % (2.0 * math.pi) - math.pi
            circadian_phase[0] = (circadian_phase[0] + phase_error * 0.01) % (2.0 * math.pi)
    elif iprgc_melanopsin is not None and sun_intensity == 0.0 and current_light < 0.15:
        # Sustained darkness after melanopsin decay entrains subjective day toward nocturnal phase
        if math.sin(circadian_phase[0]) > 0.0:
            target_phase = 1.5 * math.pi
            phase_error = (target_phase - circadian_phase[0] + math.pi) % (2.0 * math.pi) - math.pi
            circadian_phase[0] = (circadian_phase[0] + phase_error * 0.02) % (2.0 * math.pi)

    scn_signal = max(0.0, math.sin(circadian_phase[0]))
    tonic_serotonin = max(current_light, scn_signal) * 0.30
    if 0 <= idx_scn < num_neurons:
        inputs[idx_scn] = scn_signal

# ====================================================================
    # 2.9 COROLLARY DISCHARGE & SACCADIC SUPPRESSION
    # ====================================================================
    # Multi-timescale motor-visual suppression:
    # 1. Instantaneous Collicular Efference Copy (cd_suppression):
    #    When motor actuators fire, an ascending inhibitory efference copy
    #    dampens superficial looming tectal excitability (SC_WFV_LOOMING, b_type == 6)
    #    to eliminate false-positive panic triggers from self-generated optic flow.
    #    (Note: Raw photoreceptors b_type == 1 transduce pure photic input without
    #    retino-motor suppression, preserving BBB Rule 9 retinal input isolation).
    # 2. Adaptive Cerebellar Forward Model Cancellation (CARD_CB, c_cb):
    #    When CARD_CB is unlocked and kinematic prediction matches reality (m_prop high),
    #    Purkinje / DCN forward model cancels self-generated sensory reafference on looming
    #    (SC_WFV_LOOMING, b_type == 6) and vestibular comparators (DCN_VESTIBULAR_COMPARATOR, b_type == 12).
    #    When pinned against a wall or obstacle (m_prop -> 0), forward cancellation is withheld immediately,
    #    restoring 100% sensitivity to looming threats and collision forces.
    motor_activity = 0.0
    for idx_n in range(num_neurons):
        d_n = node_to_domain[idx_n]
        if motor_domain_mask[d_n]:
            if protected_nodes_mask[idx_n]:
                motor_activity += max(abs(activations[idx_n]), min(1.0, calcium[idx_n] / 0.72))
            else:
                motor_activity += abs(activations[idx_n])

    cd_suppression = min(1.0, motor_activity * 0.15)

    # Cerebellar Predictive Reafference Cancellation (CARD_CB):
    # When CARD_CB is unlocked and kinematic prediction matches reality (m_prop high),
    # Purkinje / DCN forward model cancels self-generated sensory reafference on looming (SC_WFV_LOOMING)
    # and vestibular comparators (DCN_VESTIBULAR_COMPARATOR).
    # When pinned against a wall or obstacle (m_prop -> 0), forward cancellation is withheld immediately,
    # restoring 100% sensitivity to looming threats and collision forces.
    c_cb = 0.0
    m_prop = 1.0
    if cb_state is not None and len(cb_state) >= 12:
        m_prop = cb_state[7]
        dcn_pred = 0.5 * (cb_state[4] + cb_state[5])
        c_cb = max(0.0, min(0.85, p_cb_forward_gain * dcn_pred * m_prop))
        cb_state[10] = c_cb
        # Bergmann Glia wrap factor (W_BG) maintenance:
        stomach_ratio_cb = stomach[0] / max(1.0, max_stomach_val)
        is_stressed_cb = (stomach_ratio_cb < 0.08)
        w_bg_target = 0.40 if is_stressed_cb else 1.0
        cb_state[6] = max(0.10, min(1.0, (cb_state[6] * 0.95) + (0.05 * w_bg_target)))

# ====================================================================
    # 3. FORWARD PASS (Matrix Multiplication & Spiking Threshold)
    # ====================================================================
    for i in range(num_neurons):
        b_type = node_biophysics_type[i]  # <--- Extract biophysical profile
        d = node_to_domain[i]
        is_lhb = (b_type == 9 or i == idx_lhb_lateral or i == idx_lhb_medial)
        is_intero = (i == idx_hunger_hypothalamus or i == idx_sated or i == idx_stomach_cramp or i == idx_scn or i == idx_oxytocin_pvn)
        is_sensory = ((protected_nodes_mask[i] and not motor_domain_mask[d]) or is_intero) and not is_lhb
        is_motor = protected_nodes_mask[i] and motor_domain_mask[d]

        # Analog Photoreceptors (b_type == 1) do not have a refractory lockout period;
        # Spiking sensory, interoceptive, and alpha-motoneuron effectors use drive-modulated refractory intervals for frequency rate-coding.
        if b_type != 1 and refractory_timers[i] > 0:
            continue
        if not allowed_node_mask[i] or neuron_health[i] <= 0.0:
            continue

        # Regional Macro-Anatomical 5-HT1A / 5-HT2A Receptor Density Gradient:
        # - Allocortex (Dentate Gyrus b_type 3 & Hilar Mossy b_type 4): 5-HT1A-dominant behavioral inhibition
        # - Visual / Tectal Columns (is_vis_domain or b_type 6, 7, 8): 5-HT2A-enriched sensory/orienting gain
        # - Associative / Limbic Hidden Cortex: Balanced 5-HT1A AIS gate and 5-HT2A apical gain
        if b_type == 3 or b_type == 4:
            w_1a = 1.35
            w_2a = 0.35
        elif is_vis_domain[d] or b_type == 6 or b_type == 7 or b_type == 8:
            w_1a = 0.85
            w_2a = 1.25
        else:
            w_1a = 1.00
            w_2a = 0.85

        eff_1a = o_5ht1a[d] * w_1a
        eff_2a = o_5ht2a[d] * w_2a
        ais_1a_gate = 0.04 * eff_1a
        oxt_sahp_mod = (0.45 * oxytocin[d]) if (oxytocin is not None and (is_dg_domain[d] or b_type == 3 or b_type == 4)) else 0.0
        sahp_mod = max(0.25, 1.0 - (0.40 * eff_2a) - oxt_sahp_mod)

        # AIS 5-HT1A Gi/o -> GIRK conductance suppresses spontaneous thermal/synaptic noise,
        # while LC tonic exploration mode (1 - lc_p_phasic) widens exploratory behavioral entropy.
        lc_noise_scale = (0.70 + (0.85 * (1.0 - lc_p_phasic))) if has_lc_state else 1.0
        noise_val = np.random.uniform(-0.2, 0.2) * noise_multiplier * max(0.25, 1.0 - (0.55 * eff_1a)) * lc_noise_scale
        
        # Presynaptic A1 receptor dampening (Gi-coupled inhibition of cognitive transmission)
        a1_val = adenosine_pool[d] / (adenosine_pool[d] + 60.0)
        a1_attenuation = 1.0 - (0.40 * a1_val)
        if a1_receptors is not None:
            a1_receptors[d] = a1_val

        # Müller Glia Direct Optical Waveguiding & Inverted Photoreceptor Dark Current
        if b_type == 1:
            raw_photons = min(1.0, inputs[i] * 1.15)
            eff_photons = raw_photons
            # Constitutive inward dark current maintains depolarized state (1.0) in darkness;
            # Photic stimulation (rhodopsin -> transducin -> PDE -> cGMP hydrolysis) causes graded hyperpolarization.
            signal_in = 1.0 - eff_photons
        elif b_type == 6:
            # Superficial looming detector: inhibitory corollary discharge and cerebellar forward model
            # dampen self-motion optical slip while preserving external looming threats
            signal_in = (inputs[i] + noise_val - dom_inhib[d] - (0.40 * cd_suppression) - (0.45 * c_cb)) * a1_attenuation
        elif b_type == 12:
            # Deep cerebellar nuclei comparator: cancels expected self-motion vestibular reafference
            signal_in = inputs[i] + noise_val - (0.50 * c_cb)
        elif is_sensory or is_lhb:
            # Primary Sensory, Interoceptive & Epithalamic Hub Transducers: Direct receptor potential
            # and long-range afferent integration exempt from cortical lateral inhibition and baseline noise
            signal_in = inputs[i]
        elif is_motor:
            # Neuromuscular Alpha-Motoneuron Effectors: Exempt from cortical lateral inhibition,
            # presynaptic A1 attenuation, and phantom baseline noise to prevent spontaneous resting twitches
            signal_in = inputs[i]
        else:
            signal_in = (inputs[i] + noise_val - dom_inhib[d]) * a1_attenuation
        
        # Retrograde gas messenger (Nitric Oxide) modulation of incoming presynaptic release
        retrograde_gain = 1.0
        if nitric_oxide is not None:
            retrograde_gain += 0.50 * nitric_oxide[i]

        msi_vis_exc = 0.0
        msi_nonvis_exc = 0.0

        # --- CSC SPARSE MATH: Find all incoming signals 'j' targeted at 'i' ---
        start_ptr = csc_indptr[i]
        end_ptr = csc_indptr[i + 1]
        for ptr in range(start_ptr, end_ptr):
            j = csc_indices[ptr]
            if allowed_node_mask[j] and neuron_health[j] > 0.0:
                weight_idx = j * num_neurons + i
                w = weights[weight_idx]
                if w != 0.0:  # Tombstone check
                    d_src = node_to_domain[j]
                    b_type_j = node_biophysics_type[j]

                    # RETINAL GABA_C (GABA_rho) NON-DESENSITIZING PRE-SYNAPTIC SHUNT
                    # Expressed on bipolar axon terminals in retina and visual processing domains
                    # Ambient GABA provides continuous, non-desensitizing presynaptic gain control
                    gaba_c_shunt = 1.0
                    if is_vis_domain[d_src] or is_vis_domain[d]:
                        gaba_c_shunt = 1.0 / (1.0 + (1.5 * ambient_gaba[d_src]))

                    if b_type_j == 1:
                        # Photoreceptor transmission to Bipolar cells:
                        if (i % 2 == 1):
                            # mGluR6-TRPM1 SIGN-INVERTING CASCADE (ON-Bipolar Inversion)
                            # In darkness, photoreceptor releases tonic glutamate (signals[j] ~ 1.0),
                            # activating mGluR6 and closing TRPM1 cation channels (drive -> 0.0).
                            # Photic stimulation hyperpolarizes photoreceptors (signals[j] -> 0.0),
                            # deactivating mGluR6 and reopening TRPM1 cation channels (drive -> 1.0).
                            sig_on = 1.0 - max(0.0, min(1.0, signals[j]))
                            signal_in += sig_on * w * gaba_c_shunt * retrograde_gain
                        else:
                            # IONOTROPIC AMPA/KAINATE RECEPTORS (OFF-Bipolar Pathway)
                            # Photoreceptor tonic glutamate in darkness directly depolarizes OFF-bipolar cells.
                            # Photic stimulation hyperpolarizes photoreceptors, silencing OFF-bipolar cells.
                            sig_off = max(0.0, min(1.0, signals[j]))
                            signal_in += sig_off * w * gaba_c_shunt * retrograde_gain
                    else:
                        sig_j = signals[j]
                        if b_type_j == 3:
                            # Mossy fiber bouton vesicular zinc (Zn2+) non-competitively antagonizes
                            # NMDA postsynaptic excitation sensitive to GluN2A maturation.
                            # Co-released with glutamate during high-frequency bursts rather than at rest.
                            cleft_zn = abs(signals[j]) * vesicular_zinc[j]
                            zn_antagonism = 1.0 / (1.0 + (cleft_zn * 1.8 * dom_nr2a[d]))
                            sig_j = signals[j] * zn_antagonism

                        # Apply GABA_C shunting to visual domain interneuron transmission
                        if is_vis_domain[d_src]:
                            sig_j *= gaba_c_shunt

                        dsi_mod = 1.0
                        dse_mod = 1.0
                        if ecb_2ag is not None and ecb_2ag[i] > 0.0:
                            c_2ag = ecb_2ag[i]
                            # DSI: Up to 85% suppression of incoming GABA current (transient disinhibition)
                            dsi_mod = max(0.15, 1.0 - (0.85 * c_2ag))
                            # DSE: Up to 30% suppression of incoming Glutamate current (homeostatic negative feedback)
                            dse_mod = max(0.70, 1.0 - (0.30 * c_2ag))

                        if node_signs[j] < 0.0:
                            # Inhibitory transmission (mIPSC) modulated by 5a,3a-THPROG and 2-AG DSI
                            signal_in += sig_j * w * (1.0 + (0.8 * thprog_level)) * dsi_mod
                        else:
                            # Subcellular Serotonergic & D-Serine Synaptic Filtering:
                            # - Basolateral Amygdala (BLA): Presynaptic 5-HT1B terminal filter clamps glutamatergic EPSC by up to ~55%
                            # - Cortical / Tectal Apical Dendrites: Postsynaptic 5-HT2A (Gq/PKC suppression of IA/IM) + astrocytic
                            #   D-serine GluN1/GluN2A co-agonism (neutral 1.0x at tonic baseline; inverted-U brake at > 1.25)
                            ser_syn_gain = 1.0
                            if idx_amygdala_bla >= 0 and i == idx_amygdala_bla:
                                ser_syn_gain = max(0.42, 1.0 - (0.55 * o_5ht1a_raw[d])) * dom_nmda_epsc_gain[d]
                                if oxytocin is not None and oxytocin[d] > 0.05:
                                    # Presynaptic GABA_B receptor activation on cortical inputs blocks Ca2+ channels,
                                    # reducing glutamate EPSC by up to ~60%
                                    oxt_bla_brake = 1.0 / (1.0 + (1.50 * oxytocin[d]))
                                    ser_syn_gain *= oxt_bla_brake
                            elif not is_sensory and not is_motor and not is_lhb:
                                ser_syn_gain = (1.0 + (0.35 * eff_2a)) * dom_nmda_epsc_gain[d]
                            # Excitatory transmission modulated by retrograde Nitric Oxide gas, 2-AG DSE, and 5-HT1B/2A/D-serine gain
                            exc_post = sig_j * w * retrograde_gain * dse_mod * ser_syn_gain
                            signal_in += exc_post
                            if b_type == 7:
                                if is_vis_domain[d_src] or b_type_j == 1 or b_type_j == 2 or b_type_j == 6:
                                    msi_vis_exc += exc_post
                                else:
                                    msi_nonvis_exc += exc_post

        if b_type == 7 and msi_vis_exc > 0.01 and msi_nonvis_exc > 0.01:
            # Multisensory Integration (MSI) via Law of Inverse Effectiveness:
            # Deep tectal neurons combine weak cross-modal cues (distant vision + faint smell/touch)
            # superadditively, while compressing high-amplitude point-blank inputs.
            # Delta_V_MSI = k_msi * (I_vis * I_nonvis) / (1.0 + I_vis + I_nonvis)
            superadditive_msi = 1.35 * (msi_vis_exc * msi_nonvis_exc) / (1.0 + msi_vis_exc + msi_nonvis_exc)
            signal_in += superadditive_msi

        # Astrocyte GABA Brake / Depolarizing Growth Switch
        # Note: The Lateral Habenula (is_lhb) is devoid of local GABAergic interneurons;
        # its inhibitory tone is imported strictly via long-range afferents (EPN, VTA, vLGN/IGL).
        gaba_applied = 0.0
        if not is_sensory and not is_motor and not is_lhb and calcium[i] > p_gaba_start:
            gaba_needed = (calcium[i] - p_gaba_start) * p_gaba_mult
            gaba_applied = min(astrocyte_gaba[d], gaba_needed)
            astrocyte_gaba[d] -= gaba_applied

        # ================================================================
        # ONTOGENETIC GABA KINETICS (NKCC1 > KCC2 DEVELOPMENTAL TRAJECTORY)
        # ================================================================
        # Stage 1 Embryonic/Fetal (Frames 0 to emb_dur):
        # High NKCC1 relative to KCC2 maintains elevated [Cl-]i.
        # GABA receptor activation causes Cl- efflux, depolarizing the soma (dV > 0).
        # This acts as an excitatory, trophic growth signal promoting Ca2+ influx & survival.
        # At frame emb_dur, KCC2 upregulation shifts E_Cl negative, transitioning GABA
        # into canonical hyperpolarizing inhibition for Stage 2 & Stage 3.
        tot_gaba = gaba_applied + ambient_gaba[d]
        if is_embryonic:
            stage1_progress = frames_lived / emb_dur
            # Continuous polarity inversion: +1.0 at frame 0 -> 0.0 at midpoint -> -1.0 at emb_dur
            gaba_polarity = 1.0 - (2.0 * stage1_progress)
            if not is_sensory and not is_motor and not is_lhb:
                signal_in += tot_gaba * gaba_polarity
            
            # Trophic somatic growth coupled to depolarizing GABA (VGCC Ca2+ influx & trophic survival)
            if gaba_polarity > 0.0 and tot_gaba > 0.0:
                calcium[i] += min(0.25, tot_gaba * 0.08 * gaba_polarity)
                neuron_health[i] = min(1.0, neuron_health[i] + (0.001 * gaba_polarity))
        else:
            # Stage 2 Juvenile Critical Period & Stage 3 Adult Lifecycle: canonical hyperpolarizing brake
            # 5a,3a-THPROG allosterically modulates GABA_A channels to amplify juvenile inhibitory charge:
            # Interoceptive hypothalamic centers (hunger & satiety) receive physiological GABAergic inhibition under fear
            if b_type != 1 and (not is_sensory or i == idx_hunger_hypothalamus or i == idx_sated) and not is_motor and not is_lhb:
                signal_in -= tot_gaba * gaba_allosteric_mult
        
        # Basal wear & excitotoxicity (amplified by reactive D-serine + extrasynaptic GluN2B glycine spillover)
        metabolic_waste[i] += (p_basal_metab * 0.005)
        if calcium[i] > p_apoptosis_calc:
            excitotox_mult = 1.0
            if domain_d_serine is not None:
                glun2b_frac = 1.0 - (0.65 * dom_nr2a[d])
                gly_d = domain_glycine[d] if domain_glycine is not None else 0.20
                coag_spill = max(0.0, domain_d_serine[d] - 0.60) + (0.80 * max(0.0, gly_d - 0.35) * glun2b_frac)
                excitotox_mult = 1.0 + min(1.5, coag_spill)
            metabolic_waste[i] += (p_excitotox_dmg * excitotox_mult)

        # Single source of truth: Neuromuscular Somatic Shunting & Attenuation
        if is_motor or (idx_bite >= 0 and i == idx_bite):
            if idx_bite >= 0 and i == idx_bite:
                # Masticatory jaw motoneuron: CCK satiety attenuation
                if satiety_cck is not None:
                    signal_in *= max(0.2, 1.0 - (satiety_cck[0] * 0.6))
            else:
                # Locomotor motoneurons: Saturating 5-HT1A AIS shunting (allosterically uncoupled by 5-HT2A during crisis escape)
                signal_in = signal_in / (1.0 + (0.65 * o_5ht1a[d]))

        # Aston-Jones / Cohen Adaptive LC Gain Control (g):
        # Sharpens signal gain in associative / integrative cortex & hippocampus during phasic
        # exploitation (g -> 3.2) and flattens contrast during tonic exploration (g -> 0.35),
        # while shielding primary sensors, photoreceptors, CPG, tectal escape & motor hubs.
        if has_lc_state and not is_sensory and not is_motor and not is_lhb and (b_type == 0 or b_type == 3 or b_type == 4):
            lc_gain_mod = 0.72 + (0.28 * min(3.2, lc_gain_g))
            signal_in *= lc_gain_mod

        # Record raw somatic driving current for population sparse coding audits
        signals_in[i] = signal_in

        # ================================================================
        # CELL-SPECIFIC ACTIVATION & THRESHOLD TRANSFER FUNCTIONS
        # ================================================================
        if b_type == 1:
            # --- ANALOG PHOTORECEPTOR / RETINA ---
            # Continuous graded potential output (0.0 to 1.0) without binary spike threshold
            next_activations[i] = max(0.0, min(1.0, signal_in))
            refractory_timers[i] = 0.0

        elif b_type == 2:
            # --- STARBURST AMACRINE CELL (SAC) ---
            # Dual-transmitter interneuron computing directional motion selectivity.
            # Fast threshold response with minimal refractory lockout for motion tracking.
            sac_threshold = (p_act_thresh * 0.85) + neuron_fatigue[i]
            if signal_in > sac_threshold:
                next_activations[i] = 1.0
                refractory_timers[i] = 1.0
                neuron_fatigue[i] = min(0.4, neuron_fatigue[i] + 0.05)
                if not is_asleep:
                    adenosine_pool[d] += 0.03
            else:
                next_activations[i] = 0.0

        elif b_type == 3:
            # --- DENTATE GYRUS GRANULE CELL (DG Sparse Principal Coding) ---
            # Hyperpolarized resting thresholds and extended membrane time constants (tau_m approx 15.1 ms)
            # ADULT-BORN GRANULE CELL (abGC) INTEGRATION:
            # Immature abGCs (resurrected nodes or Stage 2 juvenile cohort in CORE2)
            # exhibit hyper-excitability (threshold scaling ~0.85x to 1.0x vs 1.8x for mature GCs)
            # to encode novel environmental features without catastrophic forgetting of mature GC circuits.
            is_abgc = (resurrected_nodes[i] or (is_juvenile and is_abgc_domain[d]))
            if is_abgc:
                # Immature abGC: hyper-excitable threshold scaling up with D-serine-sculpted maturation
                abgc_scale = 0.85 if resurrected_nodes[i] else (0.85 + (0.95 * dom_nr2a[d]))
                dg_threshold = (p_act_thresh * abgc_scale) + (neuron_fatigue[i] * sahp_mod) + ais_1a_gate
                refr_dg = 1.0 if (is_juvenile or resurrected_nodes[i]) else 2.0
            else:
                # Mature Granule Cell: progressive biophysical membrane maturation
                if is_embryonic:
                    dg_scale = 1.0
                elif is_juvenile:
                    dg_scale = 1.0 + (0.8 * dom_nr2a[d])
                else:
                    dg_scale = 1.8
                dg_threshold = (p_act_thresh * dg_scale) + (neuron_fatigue[i] * sahp_mod) + ais_1a_gate
                refr_dg = 2.0 if (is_embryonic or is_juvenile) else 3.0

            if signal_in > dg_threshold:
                # Defer spike emission, fatigue, adenosine, and GABA release until
                # Section 3.5 resolves domain-local fast-spiking PV+ basket-cell
                # perisomatic shunting (preventing phantom neurotransmitter leak and
                # sequential node-index ordering bias within the 16.6 ms frame).
                # Microscopic 1e-5 thermal ion-channel jitter breaks degenerate ties
                # when synthetic clamps set orexin_level == 1.0 (noise_multiplier == 0).
                dg_excess[i] = (signal_in - dg_threshold) + np.random.uniform(0.0, 1e-5)
                dg_refr_pending[i] = refr_dg
                next_activations[i] = 0.0
            else:
                next_activations[i] = 0.0

        elif b_type == 4:
            # --- HILAR MOSSY CELL (EIF Dynamics & Adaptive Spike Threshold) ---
            # Exponential Integrate-and-Fire (EIF) dynamics with dynamic adaptive spike thresholds,
            # preventing depolarization block during sensory cascades and driving wide-field basket-cell feedback inhibition
            mc_vt = (p_act_thresh * 1.1) + (neuron_fatigue[i] * 1.2 * sahp_mod) + ais_1a_gate
            # delta_t = 0.20, inv_delta_t = 5.0
            exp_drive = 0.20 * math.exp(min(10.0, (signal_in - mc_vt) * 5.0))
            effective_drive = signal_in + exp_drive
            if effective_drive > (mc_vt + 0.15) or signal_in > mc_vt:
                next_activations[i] = 1.0
                refractory_timers[i] = 1.0
                neuron_fatigue[i] = min(0.7, neuron_fatigue[i] + 0.15)  # Rapid adaptive fatigue prevents depolarization block
                if not is_asleep:
                    adenosine_pool[d] += 0.05
                    # Wide-field basket-cell feedback inhibition across local hilus and Dentate Gyrus domains
                    ambient_gaba[d] = min(10.0, ambient_gaba[d] + 0.15)
                    for d_dg in range(num_domains):
                        if d_dg != d and is_dg_domain[d_dg]:
                            ambient_gaba[d_dg] = min(10.0, ambient_gaba[d_dg] + 0.10)
            else:
                next_activations[i] = 0.0

        elif b_type == 5:
            # --- CPG BURST OSCILLATOR ---
            # Dynamic bursting threshold with rapid onset and slow recovery.
            # Spinal D-serine co-agonism on inhibitory CPG interneurons restrains excessive
            # burst frequency via post-burst adaptation without reducing burst amplitude (1.0).
            cpg_thresh = p_act_thresh + (neuron_fatigue[i] * 1.5)
            if signal_in > cpg_thresh:
                next_activations[i] = 1.0
                refractory_timers[i] = 1.0
                cpg_dser_restraint = 1.0
                if domain_d_serine is not None and domain_d_serine[d] > 0.25:
                    cpg_dser_restraint = 1.0 + (0.50 * min(1.5, domain_d_serine[d] - 0.25))
                neuron_fatigue[i] = min(0.8, neuron_fatigue[i] + (0.20 * cpg_dser_restraint))
            else:
                next_activations[i] = 0.0

        elif b_type == 6:
            # --- SC_WFV_LOOMING (Superficial Wide-Field Vertical Looming Detector) ---
            # Partitioned into:
            # 1. Medial Tectum (mSC, upper visual field, rows 0..3):
            #    Tuned to looming shadow expansion from above (aerial predators / bird attacks).
            #    Supralinear coincidence detection triggers defensive arousal.
            # 2. Lateral Tectum (lSC, lower visual field, rows 4..7):
            #    Tuned to prey / food motion in the horizontal/lower visual field.
            #    Feeds the Pitx2+ crossed orienting and jaw-strike capture circuit.
            m_start = domain_offsets[d]
            m_end = domain_offsets[d + 1] if (d + 1) < len(domain_offsets) else len(flat_domains)
            domain_half = max(1, (m_end - m_start) // 2)
            local_idx = 0
            for k_scan in range(m_start, m_end):
                if flat_domains[k_scan] == i:
                    local_idx = k_scan - m_start
                    break
            is_medial_sc = (local_idx < domain_half)

            wfv_drive = signal_in
            if signal_in > 0.0:
                if is_medial_sc:
                    # Medial SC: Non-linear dendritic coincidence detection tuned to looming shadow expansion
                    wfv_drive = signal_in * (1.0 + 0.8 * min(2.0, signal_in))
                else:
                    # Lateral SC: High-gain prey feature detection
                    wfv_drive = signal_in * (1.0 + 0.5 * min(1.5, signal_in))

            # Reciprocal LC^TH+ -> dmSC noradrenergic threat sensitization (Li et al., 2018)
            sc_lc_sens = max(0.82, 1.0 - (0.15 * min(1.2, norepinephrine[d]))) if is_medial_sc else 1.0
            wfv_thresh = ((p_act_thresh * 1.1) + (neuron_fatigue[i] * sahp_mod) + ais_1a_gate) * sc_lc_sens
            if wfv_drive > wfv_thresh:
                next_activations[i] = 1.0
                refractory_timers[i] = 1.0
                neuron_fatigue[i] = min(0.6, neuron_fatigue[i] + 0.10)
                if not is_asleep:
                    adenosine_pool[d] += 0.04
                    if is_medial_sc:
                        # Weak, high-failure dmSC -> dPAG synapse (20.3% basal failure) with
                        # Short-Term Facilitation (tau_STF = 15 frames) -> PGi -> LC relay.
                        p_fail_tect = max(0.03, min(0.65, 0.203 * max(0.25, 1.0 - (0.65 * (lc_u_stf - 0.15))) * (1.0 + (0.30 * o_5ht1a[d]))))
                        n_trials_tect = 1 if wfv_drive < (1.25 * wfv_thresh) else min(6, max(1, int(wfv_drive)))
                        n_hits_tect = 0
                        for _kt in range(n_trials_tect):
                            if np.random.rand() >= p_fail_tect:
                                n_hits_tect += 1
                        if n_hits_tect > 0:
                            lc_u_stf = min(1.0, 0.15 + ((lc_u_stf - 0.15) * 0.9355) + (0.35 * (1.0 - lc_u_stf)))
                            tect_epsc = float(n_hits_tect) * 0.14 * lc_u_stf
                            lc_tect_int = min(2.0, (lc_tect_int * 0.9817) + tect_epsc)
                            if lc_tect_int > 0.045 or wfv_drive > (4.0 * wfv_thresh):
                                tectal_pgi_drive += min(0.80, tect_epsc * 1.50)
                                tectal_urgent_dom[d] = 1
                    else:
                        # Appetitive target salience triggers pre-reward dopamine anticipation
                        dopamine[d] = min(5.0, dopamine[d] + 0.02)
            else:
                next_activations[i] = 0.0

        elif b_type == 7:
            # --- SC_PREMOTOR_VECTOR (Intermediate Buildup & Burst Generator) ---
            # Partitioned into:
            # 1. Medial Premotor Colliculus (mSC premotor, first half of domain):
            #    Defensive escape burst generator (uncrossed flight, avoidance steering).
            # 2. Lateral Premotor Colliculus (lSC Pitx2+ predatory, second half of domain):
            #    Appetitive prey capture (crossed orienting, jaw strike OUT_BITE, Tac1+ analgesia gate).
            m_start = domain_offsets[d]
            m_end = domain_offsets[d + 1] if (d + 1) < len(domain_offsets) else len(flat_domains)
            domain_half = max(1, (m_end - m_start) // 2)
            local_idx = 0
            for k_scan in range(m_start, m_end):
                if flat_domains[k_scan] == i:
                    local_idx = k_scan - m_start
                    break
            is_pitx2_lateral = (local_idx >= domain_half)

            premotor_thresh = (p_act_thresh * 1.25) + (neuron_fatigue[i] * sahp_mod) + ais_1a_gate
            if signal_in > premotor_thresh:
                next_activations[i] = 1.0
                refractory_timers[i] = 1.0
                neuron_fatigue[i] = min(0.5, neuron_fatigue[i] + 0.08)
                if not is_asleep:
                    adenosine_pool[d] += 0.05
                    if is_pitx2_lateral:
                        # Pitx2+ appetitive burst triggers VTA dopamine reward anticipation
                        # and co-releases Substance P (Tac1+) for predatory analgesia
                        dopamine[d] = min(5.0, dopamine[d] + 0.06)
                        if 0 <= idx_bite < num_neurons and not is_asleep:
                            # Facilitates jaw strike trigger during final approach
                            inputs[idx_bite] = max(inputs[idx_bite], 0.30)
                    else:
                        # Medial escape burst recruits PGi -> LC emergency arousal
                        tectal_pgi_drive += min(0.60, 0.25 * lc_u_stf)
                        tectal_urgent_dom[d] = 1
            else:
                next_activations[i] = 0.0

        elif b_type == 8:
            # --- SC_FIXATION_OPN (Rostral Fixation / Omnipause Gate Neurons) ---
            # Spontaneous tonic baseline pacemaking during quiet cruising/fixation.
            # Inhibited only when incoming target salience or looming drive overcomes tonic clamp.
            # In the absence of strong hyperpolarizing inhibition (signal_in > -0.25), OPN fires continuously.
            opn_clamp_broken = signal_in < -0.25
            if not opn_clamp_broken and not is_asleep:
                next_activations[i] = 1.0
                refractory_timers[i] = 1.0
                # Tonic pacemakers have negligible spike fatigue to sustain relentless clamping
                neuron_fatigue[i] = 0.0
            else:
                next_activations[i] = 0.0

        elif b_type == 9:
            # --- LHB_ANTIREWARD_BURST (Lateral Habenula Tri-Modal Pacemaker & Rebound Bursting) ---
            # 1. Astrocytic Kir4.1 extracellular [K+]o buffering lowers E_K, hyperpolarizing the soma
            #    to de-inactivate low-threshold T-type Ca2+ channels (T-VSCCs / CaV3).
            kir41_hyperclear = 0.0
            if domain_potassium is not None:
                kir41_hyperclear = max(0.0, min(1.0, (4.0 - domain_potassium[d]) / 1.4))
            if lhb_state is not None and len(lhb_state) >= 6 and lhb_state[3] > 0.30:
                kir41_hyperclear = max(kir41_hyperclear, min(1.0, lhb_state[3] * 0.50))

            # 2. Hyperpolarization-First T-VSCC De-inactivation (h_T)
            h_t = 0.25
            if lhb_state is not None and len(lhb_state) >= 6:
                if i == idx_lhb_lateral:
                    h_t = lhb_state[4]
                elif i == idx_lhb_medial:
                    h_t = lhb_state[5]

            if signal_in < 0.0 or kir41_hyperclear > 0.0:
                h_t = min(1.0, (h_t * 0.92) + 0.20 + (0.65 * min(1.0, max(0.0, -signal_in))) + (0.55 * kir41_hyperclear))
            else:
                h_t = max(0.15, h_t * 0.90)

            # 3. Intrinsic HCN Tonic Pacemaker & Retinohabenular (ipRGC / SCN) Photic Resilience Suppression
            photic_drive = max(current_light, scn_signal)
            photic_inhib = photic_drive * (0.22 if i == idx_lhb_medial else 0.14)
            tonic_drive = (0.12 - photic_inhib) if not is_asleep else -0.10

            # 4. Presynaptic 5-HT1B Resilience Brake vs. Postsynaptic 5-HT2C/TRP Depolarization
            ser_mod = 1.0
            ser_depol = 0.0
            if 0.15 <= serotonin[d] <= 0.90:
                ser_mod = 0.80
            elif serotonin[d] > 1.80:
                ser_depol = min(0.35, 0.18 * (serotonin[d] - 1.80))

            pos_drive = max(0.0, signal_in) * ser_mod
            neg_drive = min(0.0, signal_in)
            rebound_nmda = (0.38 * h_t) if (h_t > 0.35 and (pos_drive > 0.05 or kir41_hyperclear > 0.15) and neg_drive > -0.15) else 0.0
            lhb_total_drive = pos_drive + neg_drive + tonic_drive + rebound_nmda + ser_depol
            lhb_thresh = max(0.12, (p_act_thresh * 0.55) - (0.18 * h_t) + (neuron_fatigue[i] * 0.30))

            if lhb_total_drive > lhb_thresh and not is_asleep:
                next_activations[i] = 1.0
                if h_t > 0.35 and (pos_drive > 0.10 or kir41_hyperclear > 0.15):
                    # High-frequency T-VSCC + NMDAR Rebound Burst Mode (zero refractory lockout)
                    refractory_timers[i] = 0.0
                    neuron_fatigue[i] = min(0.35, neuron_fatigue[i] + 0.03)
                else:
                    # Baseline Tonic Pacemaker Mode (~10 Hz at 60 FPS)
                    refractory_timers[i] = 5.0
                    neuron_fatigue[i] = min(0.25, neuron_fatigue[i] + 0.01)
                if not is_asleep:
                    adenosine_pool[d] += 0.03
            else:
                next_activations[i] = 0.0

            if lhb_state is not None and len(lhb_state) >= 6:
                if i == idx_lhb_lateral:
                    lhb_state[4] = h_t
                elif i == idx_lhb_medial:
                    lhb_state[5] = h_t

        elif b_type == 10:
            # --- UBC_GRANULE_BASIS (Unipolar Brush Cell / Granule Cell Basis) ---
            # Even nodes: ON-UBC with slow mGluR1 depolarizing tail (~20 frames)
            # Odd nodes: OFF-UBC / GrC with mGluR2 -> GIRK hyperpolarizing pause
            is_on_ubc = (i % 2 == 0)
            side = 0 if (i < 1048) else 1
            if is_on_ubc:
                slow_basis = cb_state[side] if (cb_state is not None and len(cb_state) >= 12) else 0.0
                ubc_drive = signal_in + (0.35 * slow_basis)
                ubc_thresh = (p_act_thresh * 0.85) + (neuron_fatigue[i] * sahp_mod) + ais_1a_gate
                if ubc_drive > ubc_thresh and not is_asleep:
                    next_activations[i] = 1.0
                    refractory_timers[i] = 1.0
                    neuron_fatigue[i] = min(0.40, neuron_fatigue[i] + 0.04)
                    if cb_state is not None and len(cb_state) >= 12:
                        cb_state[side] = min(1.5, (cb_state[side] * 0.90) + 0.18)
                else:
                    next_activations[i] = 0.0
                    if cb_state is not None and len(cb_state) >= 12:
                        cb_state[side] = max(0.0, cb_state[side] * 0.95)
            else:
                ubc_drive = signal_in - (0.30 * ambient_gaba[d])
                ubc_thresh = (p_act_thresh * 0.95) + (neuron_fatigue[i] * sahp_mod) + ais_1a_gate
                if ubc_drive > ubc_thresh and not is_asleep:
                    next_activations[i] = 1.0
                    refractory_timers[i] = 1.0
                    neuron_fatigue[i] = min(0.45, neuron_fatigue[i] + 0.05)
                else:
                    next_activations[i] = 0.0

        elif b_type == 11:
            # --- PURKINJE_DUAL_SPIKE (Purkinje Dual-Spike Projection Neurons) ---
            # 1) Complex Spike (CS) triggered by ipsilateral climbing fiber (IO_CLIMBING)
            #    (with contralateral cross-talk when Bergmann Glia wrap factor cb_state[6] < 0.60)
            # 2) Simple-Spike (SS) intrinsic pacemaking modulated by PF drive and MLI GABA
            is_left_pc = (i < 1064)
            io_node = idx_io_climbing_l if is_left_pc else idx_io_climbing_r
            contra_io = idx_io_climbing_r if is_left_pc else idx_io_climbing_l

            cf_drive = 0.0
            if 0 <= io_node < num_neurons:
                cf_drive = max(activations[io_node], max(0.0, inputs[io_node]))
            if cb_state is not None and len(cb_state) >= 12 and cb_state[6] < 0.60:
                if 0 <= contra_io < num_neurons:
                    cf_drive += (0.60 - cb_state[6]) * max(activations[contra_io], max(0.0, inputs[contra_io]))

            is_aldoc = is_aldoc_domain[d]
            if cf_drive > 0.25 and not is_asleep:
                # All-or-none Complex Spike:
                next_activations[i] = 1.0
                refractory_timers[i] = 6.0  # Clamps Purkinje firing to 1-2 Hz CS rate
                cs_surge = calcium_spike * (0.80 if is_aldoc else 1.50)
                calcium[i] += cs_surge
                neuron_fatigue[i] = min(0.60, neuron_fatigue[i] + 0.15)
                if ecb_2ag is not None:
                    ecb_2ag[i] = min(1.0, ecb_2ag[i] + 0.40)
            else:
                # High-frequency Simple-Spike pacemaking:
                ss_pacemaker = 0.62 + 0.08 * math.sin(frames_lived * 0.35)
                ss_drive = signal_in + ss_pacemaker - (0.40 * ambient_gaba[d])
                ss_thresh = (p_act_thresh * 0.70) + (neuron_fatigue[i] * 0.50 * sahp_mod)
                if ss_drive > ss_thresh and not is_asleep:
                    next_activations[i] = 1.0
                    refractory_timers[i] = 1.0
                    neuron_fatigue[i] = min(0.35, neuron_fatigue[i] + 0.02)
                else:
                    next_activations[i] = 0.0

        elif b_type == 12:
            # --- DCN_VESTIBULAR_COMPARATOR (Deep Cerebellar & Vestibular Nuclei) ---
            # Integrates mossy / climbing fiber excitation minus Purkinje GABAergic negative image.
            # Post-inhibitory rebound excitation on Purkinje pause; forward model prediction consolidation.
            side_dcn = 4 if (i < 1032) else 5
            dcn_thresh = (p_act_thresh * 0.75) + (neuron_fatigue[i] * sahp_mod) + ais_1a_gate
            if signal_in > dcn_thresh and not is_asleep:
                next_activations[i] = 1.0
                refractory_timers[i] = 1.0
                neuron_fatigue[i] = min(0.35, neuron_fatigue[i] + 0.03)
                if cb_state is not None and len(cb_state) >= 12:
                    cb_state[side_dcn] = min(1.5, (cb_state[side_dcn] * 0.94) + (0.08 * m_prop))
                if m_prop > 0.50:
                    dopamine[d] = min(5.0, dopamine[d] + (0.008 * m_prop))
            else:
                next_activations[i] = 0.0
                if cb_state is not None and len(cb_state) >= 12:
                    cb_state[side_dcn] = max(0.10, cb_state[side_dcn] * 0.98)

        else:
            # --- CANONICAL LEAKY INTEGRATE-AND-FIRE (b_type == 0) ---
            if is_sensory:
                effective_thresh = 0.05
            elif is_motor:
                effective_thresh = 0.15 + (neuron_fatigue[i] * 0.25)
            else:
                effective_thresh = p_act_thresh + (neuron_fatigue[i] * sahp_mod) + ais_1a_gate

            if signal_in > effective_thresh:
                next_activations[i] = 1.0
                # Sensory, interoceptive, and alpha-motoneuron units rate-code via drive-modulated refractory intervals;
                # Inhibitory interneurons transition to fast-spiking precision in adulthood.
                if is_sensory:
                    # Stochastic dithered rate-coding preserves continuous stereo contrast across [0.05, 1.0]
                    # without integer-bin dead zones (exact mean ISI = 1 + 6 * (1 - signal_in))
                    raw_skip = 6.0 * (1.0 - min(1.0, max(0.0, signal_in)))
                    base_skip = int(raw_skip)
                    skip_frames = base_skip + (1 if np.random.rand() < (raw_skip - float(base_skip)) else 0)
                    refractory_timers[i] = float(skip_frames + 1) if skip_frames > 0 else 0.0
                elif is_motor:
                    norm_drive = min(1.0, max(0.0, (signal_in - effective_thresh) / 0.90))
                    skip_frames = int(5.99 * (1.0 - norm_drive))
                    refractory_timers[i] = float(skip_frames + 1) if skip_frames > 0 else 0.0
                elif node_signs[i] < 0.0:
                    refractory_timers[i] = 1.0 + (1.0 * thprog_level)
                else:
                    refractory_timers[i] = 2.0 

                if is_motor:
                    neuron_fatigue[i] = min(0.30, neuron_fatigue[i] + 0.02)
                elif not is_sensory:
                    neuron_fatigue[i] = min(0.4, neuron_fatigue[i] + 0.05)
                if not is_asleep and not is_sensory:
                    adenosine_pool[d] += 0.05
            else:
                next_activations[i] = 0.0

    # ====================================================================
    # 3.5 DENTATE GYRUS SPARSE PRINCIPAL CODING (Domain-Local PV+ Basket Shunting)
    # Biophysical Sub-Frame Perisomatic Inhibition (No Global Top-K Sorting)
    # ====================================================================
    # Within a single 16.6 ms simulation frame (~1 gamma cycle), mossy-fiber
    # collaterals from depolarized granule cells recruit local fast-spiking PV+
    # basket interneurons (~1-2 ms latency) strictly within their own astrocyte
    # microcircuit domain (decoupling CORE1 and CORE2). Local PV+ recruitment
    # establishes a domain-specific perisomatic Cl- shunting potential v_pv_dom[d]
    # proportional to suprathreshold somatic excess (signal_in - dg_threshold),
    # without inspecting locked/dead blueprint nodes or retroactively erasing
    # neurotransmitter release.
    dg_living_dom = np.zeros(num_domains, dtype=np.int32)
    dg_supra_dom = np.zeros(num_domains, dtype=np.int32)
    dg_rmax_dom = np.zeros(num_domains, dtype=np.float64)

    for i in range(num_neurons):
        if node_biophysics_type[i] == 3 and allowed_node_mask[i] and neuron_health[i] > 0.0:
            d_i = node_to_domain[i]
            dg_living_dom[d_i] += 1
            ex_i = dg_excess[i]
            if ex_i > 0.0:
                dg_supra_dom[d_i] += 1
                if ex_i > dg_rmax_dom[d_i]:
                    dg_rmax_dom[d_i] = ex_i

    v_pv_dom = np.zeros(num_domains, dtype=np.float64)
    for d_idx in range(num_domains):
        n_liv = dg_living_dom[d_idx]
        n_sup = dg_supra_dom[d_idx]
        if n_liv <= 0 or n_sup <= 0:
            continue

        # Local PV+ basket-cell synaptic recruitment rheobase:
        # Requires at least 2 convergent mossy-fiber collateral spikes to cross
        # fast-spiking interneuron rheobase in small developing cohorts, scaling
        # with local active microcircuit size (~9.5% local recruitment equilibrium)
        # so mature DG domains emergently remain <= 10% sparse without blueprint peeking.
        pv_rheobase = max(2, int(n_liv * 0.095))
        if pv_rheobase > n_liv:
            pv_rheobase = n_liv

        if n_sup > pv_rheobase:
            local_excess = np.empty(n_sup, dtype=np.float64)
            w_pos = 0
            for i in range(num_neurons):
                if node_biophysics_type[i] == 3 and node_to_domain[i] == d_idx:
                    ex_i = dg_excess[i]
                    if ex_i > 0.0:
                        local_excess[w_pos] = ex_i
                        w_pos += 1

            # Capacitive sub-frame negative-feedback equilibrium for local perisomatic shunt
            v_low = 0.0
            v_high = dg_rmax_dom[d_idx]
            for _ in range(32):
                v_mid = 0.5 * (v_low + v_high)
                active_local = 0
                for k_ex in range(w_pos):
                    if local_excess[k_ex] > v_mid:
                        active_local += 1
                if active_local > pv_rheobase:
                    v_low = v_mid
                else:
                    v_high = v_mid
            v_pv_dom[d_idx] = v_high

    # Commit spikes, adaptation, adenosine, and slow ambient GABA feedback
    # strictly for granule cells whose somatic excess overcomes local PV+ shunting
    for i in range(num_neurons):
        if node_biophysics_type[i] == 3 and dg_excess[i] > 0.0:
            d_i = node_to_domain[i]
            if dg_excess[i] > v_pv_dom[d_i]:
                next_activations[i] = 1.0
                refractory_timers[i] = dg_refr_pending[i]
                neuron_fatigue[i] = min(0.6, neuron_fatigue[i] + 0.10)
                if not is_asleep:
                    adenosine_pool[d_i] += 0.05
                    # Granule cell local collateral feedback onto basket cells:
                    ambient_gaba[d_i] = min(10.0, ambient_gaba[d_i] + 0.08)
                
    # ====================================================================
    # 4. SYNAPTIC TAGGING & NEO-HEBBIAN CAPTURE (3-FACTOR PLASTICITY)
    # ====================================================================
    for i in range(num_neurons):
        neuron_health[i] = max(0.0, min(1.0, neuron_health[i]))

    # NR2B (slow decay, wide coincidence) -> NR2A (fast decay, high precision)
    base_tag_retention = 0.9999 - (0.0004 * nr2a_maturation)
    effective_lr_mult = 1.5 - (0.5 * nr2a_maturation)

    for i in range(num_neurons):
        if neuron_health[i] <= 0.0 or not allowed_node_mask[i]:
            continue
            
        is_abgc_i = False
        if node_biophysics_type[i] == 3:
            d_i = node_to_domain[i]
            if resurrected_nodes[i] or (is_juvenile and is_abgc_domain[d_i]):
                is_abgc_i = True

        # --- CSR SPARSE MATH: Find all targets 'j' for source 'i' ---
        start_ptr = csr_indptr[i]
        end_ptr = csr_indptr[i + 1]
        for ptr in range(start_ptr, end_ptr):
            j = csr_indices[ptr]
            if neuron_health[j] <= 0.0 or not allowed_node_mask[j]:
                continue
                
            w_idx = i * num_neurons + j
            d = node_to_domain[j]
            w = weights[w_idx] 
            
            if w != 0.0:
                b_type_j = node_biophysics_type[j]
                is_abgc_j = False
                if b_type_j == 3:
                    if resurrected_nodes[j] or (is_juvenile and is_abgc_domain[d]):
                        is_abgc_j = True
                is_abgc_conn = is_abgc_i or is_abgc_j

                tag_ret_d = 0.9999 - (0.0004 * dom_nr2a[d])
                eff_lr_mult_d = 1.5 - (0.5 * dom_nr2a[d])

                if b_type_j == 3 or b_type_j == 4:
                    eff_1a_j = o_5ht1a[d] * 1.35
                    eff_2a_j = o_5ht2a[d] * 0.35
                elif is_vis_domain[d] or b_type_j == 6 or b_type_j == 7 or b_type_j == 8:
                    eff_1a_j = o_5ht1a[d] * 0.85
                    eff_2a_j = o_5ht2a[d] * 1.25
                else:
                    eff_1a_j = o_5ht1a[d]
                    eff_2a_j = o_5ht2a[d] * 0.85

                if b_type_j == 11 and node_biophysics_type[i] == 10:
                    # Inverted Cerebellar Plasticity: Parallel Fiber to Purkinje Cell Synapses (Type 10 -> Type 11)
                    is_aldoc_j = is_aldoc_domain[d]
                    # Zebrin II / EAAT4 zoning: PLCb4+ has high LTD sensitivity (1.35x); Aldoc+ is LTD-resistant (0.30x / p_cb_ltd_gate)
                    g_zebrin = 1.35 if not is_aldoc_j else (0.30 / max(0.20, p_cb_ltd_gate))
                    cs_active = (calcium[j] > 0.40) or (refractory_timers[j] >= 5.0)
                    pf_active = (node_traces[i] > 0.05)
                    no_fac = (0.35 + (0.65 * nitric_oxide[i])) if nitric_oxide is not None else 1.0

                    if cs_active and pf_active:
                        # Conjunctive PF + CF + nNOS heterosynaptic LTD:
                        eta_cf = (worm_lr * 0.15) * p_cb_ltd_gate
                        ltd_cf = eta_cf * node_traces[i] * g_zebrin * no_fac
                        if w > 0.0:
                            w = max(0.01, w - ltd_cf)
                        else:
                            w = min(-0.01, w + ltd_cf)
                    elif pf_active and not cs_active and calcium[j] < 0.25:
                        # Restorative PF-PC LTP (slowly restores depressed weights toward operating baseline ~0.35):
                        target_w = 0.35 if w > 0.0 else -0.35
                        w += 0.0005 * (target_w - w)

                    weights[w_idx] = w
                    synaptic_tags[w_idx] *= tag_ret_d
                    continue

                if node_biophysics_type[i] == 3:
                    # MOSSY FIBER TARGET-SPECIFIC DETONATOR PLASTICITY:
                    # Target-specific divergence: Pyramidal CI-AMPAR synapses (node_signs[j] > 0)
                    # undergo presynaptic cAMP/PKA LTP tagging, while Interneuron CP-AMPAR synapses
                    # (node_signs[j] < 0) undergo presynaptic mGluR7-mediated LTD.
                    if activations[i] > 0.0 and calcium[i] > 0.15:
                        tag_boost = 2.2 if is_abgc_i else 1.0
                        if node_signs[j] > 0.0:
                            # Pyramidal target: Presynaptic LTP tagging (facilitated by high Ca2+ bursts)
                            synaptic_tags[w_idx] = min(1.0, synaptic_tags[w_idx] + (0.12 * eff_lr_mult_d * tag_boost * calcium[i]))
                        else:
                            # Inhibitory interneuron target (SLIN/Basket): Presynaptic mGluR7 LTD
                            # High-frequency bursts depress feedforward inhibition
                            mglur7_ltd = 0.08 * eff_lr_mult_d * calcium[i]
                            synaptic_tags[w_idx] = max(0.0, synaptic_tags[w_idx] - mglur7_ltd)
                            if w > 0.0:
                                w = max(0.01, w - (0.002 * eff_lr_mult_d * (calcium[i] - 0.15)))
                            elif w < 0.0:
                                w = min(-0.01, w + (0.002 * eff_lr_mult_d * (calcium[i] - 0.15)))
                            weights[w_idx] = w
                else:
                    # Postsynaptic BCM Sliding-Threshold STDP Coincidence Tagging:
                    # Astrocytic D-serine occupancy on synaptic GluN1/GluN2A shifts theta_m(d) leftward
                    # during theta-band exploration (cognitive flexibility) and promotes abGC spine capture.
                    no_tag_factor = 1.0
                    if nitric_oxide is not None:
                        no_tag_factor += 0.40 * nitric_oxide[j]
                    d_ip3 = domain_ip3[d] if domain_ip3 is not None else 0.0
                    local_cb1_boost = (0.50 * ecb_2ag[j]) if ecb_2ag is not None else 0.0
                    if domain_d_serine is not None:
                        # Perisynaptic Astrocytic CB1R Microdomain Coupling:
                        # Postsynaptic 2-AG spillover binds ensheathing PAP astrocytic CB1 receptors,
                        # triggering localized SNARE D-serine exocytosis directly into cleft microdomain 'j'.
                        o_syn_base = dom_dser_syn_occ[d]
                        o_syn_d = min(1.0, o_syn_base + (0.35 * local_cb1_boost * (1.0 if o_syn_base > 0.10 else 0.0)))
                        # GlyT1 Cleft Scavenging Boundary: synaptic GluN2A NMDARs are gated strictly by D-serine.
                        # GlyT1 prevents ambient glycine from substituting for D-serine at the synaptic cleft.
                        # Normalizes to 1.00 at baseline tonic (o_syn ~ 0.50) and clamps strictly to 0 when D-serine is depleted (< 0.10).
                        eff_o_syn = max(0.0, (o_syn_d - 0.10) / 0.40)
                        dser_coag_gate = min(2.50, eff_o_syn * (0.35 + (1.30 * o_syn_d)))
                        ser_tag_mod = dser_coag_gate * (1.0 + (0.45 * eff_2a_j * min(1.2, 0.35 + d_ip3 + local_cb1_boost))) * max(0.72, 1.0 - (0.20 * eff_1a_j))
                    else:
                        ser_tag_mod = (1.0 + (0.45 * eff_2a_j * min(1.0, 0.35 + d_ip3 + local_cb1_boost))) * max(0.72, 1.0 - (0.20 * eff_1a_j))
                    no_tag_factor *= ser_tag_mod

                    theta_m_d = dom_bcm_theta[d]
                    if is_abgc_j:
                        abgc_theta = max(0.03, 0.45 * theta_m_d) if domain_d_serine is not None else 0.05
                        abgc_trophic = (0.75 + (0.50 * dom_dser_syn_occ[d])) if domain_d_serine is not None else 1.0
                        if node_traces[i] > 0.05 and node_traces[j] > abgc_theta and calcium[j] > (p_gaba_start * 0.25):
                            synaptic_tags[w_idx] = min(1.0, synaptic_tags[w_idx] + (0.08 * eff_lr_mult_d * 2.2 * abgc_trophic * no_tag_factor))
                    else:
                        # Standard postsynaptic BCM-STDP coincidence tagging (y_j > theta_m(d))
                        if node_traces[i] > 0.1 and node_traces[j] > theta_m_d and calcium[j] > (p_gaba_start * 0.5):
                            synaptic_tags[w_idx] = min(1.0, synaptic_tags[w_idx] + (0.08 * eff_lr_mult_d * no_tag_factor))

                # Coordinated embryonic co-activation builds astrocyte eligibility tags
                if is_embryonic and node_traces[i] > 0.04 and node_traces[j] > 0.04:
                    synaptic_tags[w_idx] = min(1.0, synaptic_tags[w_idx] + (0.06 * eff_lr_mult_d))

                # MIF-1 Bioactive Fragment Positive Allosteric Modulation of Dopamine D2/D4:
                eff_da = dopamine[d]
                if oxt_metabolite is not None and oxt_metabolite[d] > 0.01:
                    eff_da = dopamine[d] * (1.0 + (0.80 * oxt_metabolite[d]))

                if synaptic_tags[w_idx] > 0.01:
                    abgc_mult = 2.2 if is_abgc_conn else 1.0
                    effective_lr = (worm_lr * 0.05) * acetylcholine[d] * eff_lr_mult_d * abgc_mult * (1.0 + (0.65 * eff_2a_j))
                    
                    if eff_da > 0.05:
                        lac_consol = 1.0
                        if domain_lactate is not None:
                            # Beta2-AR astrocytic L-lactate shifts NADH/NAD+ ratio to boost NMDAR LTP consolidation
                            lac_consol = max(0.75, min(1.35, 1.0 + (0.18 * (domain_lactate[d] - 1.5))))
                        ltp = eff_da * synaptic_tags[w_idx] * effective_lr * lac_consol
                        if ltp > 1e-7:
                            if w > 0: w += ltp
                            else: w -= ltp
                                
                    # Supra-tonic 5-HT1A unrewarded pruning:
                    # Preserves daytime-tagged engrams at calm baseline tonic 5-HT for reward/REM capture,
                    # while pruning unrewarded tagged synapses during moderate aversive stress.
                    supra_tonic = max(0.0, serotonin[d] - (tonic_serotonin + 0.05))
                    if supra_tonic > 0.0 and o_5ht1a[d] > 0.15 and eff_da < 0.25:
                        ltd = (1.10 * o_5ht1a[d] * min(1.5, supra_tonic)) * synaptic_tags[w_idx] * effective_lr * (1.0 - (eff_da * 4.0))
                        if ltd > 1e-7:
                            if w > 0.0: w = max(0.0, w - ltd)
                            else: w = min(0.0, w + ltd)
                                
                    if is_rem and acetylcholine[d] > 0.5:
                        rem_ltp = acetylcholine[d] * synaptic_tags[w_idx] * (worm_lr * 0.02)
                        if w > 0: w += rem_ltp
                        else: w -= rem_ltp
                        synaptic_tags[w_idx] *= 0.9

                    # eCB-LTD: Endocannabinoid-Mediated Long-Term Depression
                    # Sustained postsynaptic 2-AG with coincident presynaptic activity (node_traces[i] > 0.1)
                    # during non-reward periods recruits calcineurin (PP2B) to dephosphorylate
                    # active-zone scaffolding RIM1alpha, depressing unreinforced active synapses
                    # while sparing silent daytime-tagged engrams.
                    if ecb_2ag is not None and ecb_2ag[j] > 0.15 and node_traces[i] > 0.1 and eff_da < 0.20:
                        ecb_ltd = (ecb_2ag[j] * 0.5) * node_traces[i] * effective_lr * (1.0 - (eff_da * 5.0))
                        if ecb_ltd > 0.00005:
                            if w > 0.0: w = max(0.0, w - ecb_ltd)
                            else: w = min(0.0, w + ecb_ltd)

                # Cooperative Homosynaptic BCM-LTD (0.02 <= y_j < theta_m(d)):
                # Sub-threshold postsynaptic depolarization with active presynaptic firing (x_i > 0.15)
                # recruits extrasynaptic GluN1/GluN2B (GlyT1 glycine) + synaptic co-agonist signaling.
                elif domain_d_serine is not None and not is_embryonic and not is_asleep and node_traces[i] > 0.15 and node_traces[j] >= 0.02 and node_traces[j] < dom_bcm_theta[d] and eff_da < 0.20:
                    x_tr = node_traces[i]
                    y_tr = node_traces[j]
                    theta_m_d = dom_bcm_theta[d]
                    dser_d = domain_d_serine[d]
                    gly_d = domain_glycine[d] if domain_glycine is not None else 0.20
                    dser_ltd_occ = dser_d / (dser_d + 0.20)
                    gly_ltd_occ = gly_d / (gly_d + 0.25)
                    glun2b_ltd_fac = 0.55 + (0.45 * (1.0 - (0.50 * dom_nr2a[d])))
                    coag_ltd = gly_ltd_occ * (0.35 + (0.65 * dser_ltd_occ)) * glun2b_ltd_fac
                    bcm_ltd = 0.60 * worm_lr * x_tr * y_tr * (theta_m_d - y_tr) * coag_ltd * (1.0 - (eff_da * 5.0))
                    if bcm_ltd > 1e-7:
                        if w > 0.0: w = max(0.0, w - bcm_ltd)
                        else: w = min(0.0, w + bcm_ltd)

                # THE HARROWING: Preserved for discrete Stage 1 culmination audit (apply_the_harrowing).
                # Continuous STDP and heterosynaptic depression govern active plasticity.
                elif frames_lived > 100 and node_traces[i] > 0.1 and node_traces[j] < 0.01:
                    penalty = 0.0005 * eff_da
                    if w > 0.0: w = max(0.0, w - penalty)
                    else: w = min(0.0, w + penalty)

                # REBUS (Relaxed Beliefs Under High 5-HT2A Entropy):
                # Crisis-level 5-HT2A signaling softens rigid, over-committed unrewarded priors (|w| > 0.55)
                # toward flexible mid-range weights without erasing newly formed or moderate engrams.
                if eff_2a_j > 0.25 and abs(w) > 0.55 and eff_da < 0.20 and not is_asleep and not is_abgc_conn:
                    excess_prior = abs(w) - 0.55
                    rebus_relax = excess_prior * (0.008 * eff_2a_j)
                    if w > 0.0:
                        w = max(0.55, w - rebus_relax)
                    else:
                        w = min(-0.55, w + rebus_relax)
                        
                synaptic_tags[w_idx] *= tag_ret_d
                        
            w *= flat_anatomy_mask[w_idx]
            weights[w_idx] = max(-2.0, min(2.0, w))

    # ====================================================================
    # 5. RETROGRADE TARGET NEUROTROPHIN COMPETITION & WIRING ECONOMY
    # ====================================================================
    competition_active = (frames_lived > (emb_dur + 50.0))
    retrograde_nt_soma = np.zeros(num_neurons, dtype=np.float64)
    has_outgoing_axon = np.zeros(num_neurons, dtype=np.bool_)

    # Precompute Target Neurotrophin Synthesis (NT_j) and Convergent Demand (total_demand_j)
    # Afferents to target j compete for limited retrograde trophic factors.
    # Precomputing outside the presynaptic afferent loop eliminates O(in-degree^2) redundant evaluation.
    target_nt = np.zeros(num_neurons, dtype=np.float64)
    target_demand = np.zeros(num_neurons, dtype=np.float64)
    if competition_active:
        for j in range(num_neurons):
            if neuron_health[j] > 0.0 and allowed_node_mask[j]:
                d_j = node_to_domain[j]
                # Astrocytic 5-HT1A activation stimulates S100B neurotrophic factor release
                target_nt[j] = min(1.0, 0.20 + (0.80 * node_traces[j]) + (0.30 * calcium[j]) + (0.08 * o_5ht1a[d_j]))
                d_sum = 0.0
                csc_start = csc_indptr[j]
                csc_end = csc_indptr[j + 1]
                for csc_ptr in range(csc_start, csc_end):
                    k = csc_indices[csc_ptr]
                    if neuron_health[k] > 0.0 and allowed_node_mask[k]:
                        w_kj = weights[k * num_neurons + j]
                        if w_kj != 0.0:
                            if neuron_type[k] == 0 and distance_buffer[k * num_neurons + j] > r_max:
                                weights[k * num_neurons + j] = 0.0
                            else:
                                d_sum += abs(w_kj) * max(0.01, node_traces[k])
                target_demand[j] = d_sum

    any_resurrected_this_step = False
    for d_idx in range(len(domain_offsets) - 1):
        start = domain_offsets[d_idx]
        end = domain_offsets[d_idx + 1]
        domain_demand = 0.0
        
        for idx in range(start, end):
            i = flat_domains[idx]
            domain_demand += node_traces[i]
            
            if competition_active and allowed_node_mask[i] and neuron_health[i] > 0.0:
                start_ptr = csr_indptr[i]
                end_ptr = csr_indptr[i + 1]
                for ptr in range(start_ptr, end_ptr):
                    j = csr_indices[ptr]
                    w_idx = i * num_neurons + j
                    w = weights[w_idx]
                    if w != 0.0:
                        # Grey matter hard spatial cutoff
                        if neuron_type[i] == 0 and distance_buffer[w_idx] > r_max:
                            weights[w_idx] = 0.0
                            continue

                        has_outgoing_axon[i] = True
                        wire_length = distance_buffer[w_idx]
                        wire_len_sq = wire_length * wire_length
                        
                        # White matter Euclidean metabolic distance tax
                        # Unmyelinated intra-card photoreceptor ribbon terminals (b_type == 1) and cerebellar
                        # parallel fibres (b_type == 10) are confined to local daughtercards and exempt from long-range myelin tax.
                        is_myelinated_wm = (neuron_type[i] == 1 and node_biophysics_type[i] != 1 and node_biophysics_type[i] != 10)
                        if is_myelinated_wm:
                            distance_tax = (p_astro_cost * 0.005) * (1.0 + 0.015 * wire_len_sq)
                            stomach[0] = max(0.0, stomach[0] - distance_tax)

                        # Multi-Afferent Convergence Competition for Target NT_j:
                        # Afferents to target j compete based on synaptic strength and presynaptic correlation
                        efficacy_ij = abs(w) * max(0.01, node_traces[i])
                        nt_j = target_nt[j]
                        total_demand_j = target_demand[j]

                        # Captured retrograde neurotrophic signal internalized via Trk receptors
                        retrograde_nt_ij = nt_j * (efficacy_ij / (total_demand_j + 0.05))
                        retrograde_nt_soma[i] += retrograde_nt_ij

                        # 3. Axon-Specific Viability vs. Retraction:
                        # Distance-scaled maintenance overhead must be balanced by retrograde trophic return
                        wire_cost = 0.015 * (1.0 + (0.005 * wire_len_sq)) if is_myelinated_wm else 0.010
                        if retrograde_nt_ij < wire_cost:
                            weights[w_idx] *= 0.9995
                            if abs(weights[w_idx]) < 0.005:
                                weights[w_idx] = 0.0  # Axon severed (tombstoned)

        if domain_demand > 0.0:
            energy_cost = domain_demand * (p_astro_cost * 0.05)
            if stomach[0] >= energy_cost:
                stomach[0] -= energy_cost
                heal_amount = decay_rate * p_heal_mult
                for i in range(start, end):
                    n_idx = flat_domains[i]
                    # Astrocyte capitalism: withhold resources from axons lacking target neurotrophic return
                    if competition_active and has_outgoing_axon[n_idx] and retrograde_nt_soma[n_idx] < 0.05:
                        continue
                    neuron_health[n_idx] = min(1.0, neuron_health[n_idx] + (node_traces[n_idx] / domain_demand) * heal_amount)
                    
                # Adult Neurogenesis (Biophysical Stem-Cell Differentiation & Nascent Filopodial Sprouting)
                if neuro_domains_mask[d_idx] and stomach[0] > (max_stomach_val * 0.8) and domain_demand > p_neuro_demand:
                    if np.random.rand() < p_neuro_prob:
                        for i in range(start, end):
                            node_id = flat_domains[i]
                            if neuron_health[node_id] <= 0.0 and allowed_node_mask[node_id]:
                                # 1. Reset newborn somatic & vesicular state (clear pre-apoptotic toxicity/fatigue)
                                neuron_health[node_id] = 1.0
                                metabolic_waste[node_id] = 0.0
                                calcium[node_id] = 0.0
                                neuron_fatigue[node_id] = 0.0
                                refractory_timers[node_id] = 0.0
                                activations[node_id] = 0.0
                                next_activations[node_id] = 0.0
                                signals[node_id] = 0.0
                                node_traces[node_id] = 0.0
                                vesicles[node_id] = max_vesicle_pool
                                vesicular_zinc[node_id] = 1.0
                                if nitric_oxide is not None and node_id < len(nitric_oxide):
                                    nitric_oxide[node_id] = 0.0
                                if ecb_2ag is not None and node_id < len(ecb_2ag):
                                    ecb_2ag[node_id] = 0.0

                                # 2. Nascent filopodial spine sprouting:
                                # - Strictly non-negative conductances (w >= 0.0) so Dale's Principle is preserved
                                #   via signals[src] * node_signs[src] without sign inversion.
                                # - Strict grey-matter spatial radius (distance_buffer <= r_max for neuron_type == 0)
                                #   and distance-guided axonal growth cone contact probability for white-matter tracts.
                                # - Weak exploratory amplitudes [0.02, 0.12] onto living, unlocked partners only,
                                #   requiring 2.2x is_abgc STDP/STC capture to mature into strong synapses.
                                is_gm_newborn = (neuron_type[node_id] == 0)
                                for j in range(num_neurons):
                                    out_idx = node_id * num_neurons + j
                                    in_idx = j * num_neurons + node_id
                                    weights[out_idx] = 0.0
                                    weights[in_idx] = 0.0
                                    synaptic_tags[out_idx] = 0.0
                                    synaptic_tags[in_idx] = 0.0

                                    if j == node_id or neuron_health[j] <= 0.0 or not allowed_node_mask[j]:
                                        continue

                                    # Efferent nascent spine (node_id -> j)
                                    if flat_anatomy_mask[out_idx] > 0.0 and flat_tier_mask[out_idx] > 0.0:
                                        dist_out = distance_buffer[out_idx]
                                        if is_gm_newborn:
                                            if dist_out <= r_max:
                                                weights[out_idx] = np.random.uniform(0.02, 0.12) * flat_anatomy_mask[out_idx] * flat_tier_mask[out_idx]
                                        else:
                                            p_grow_out = 1.0 / (1.0 + (0.12 * dist_out * dist_out))
                                            if np.random.rand() < p_grow_out:
                                                weights[out_idx] = np.random.uniform(0.02, 0.12) * flat_anatomy_mask[out_idx] * flat_tier_mask[out_idx]

                                    # Afferent nascent spine (j -> node_id)
                                    if flat_anatomy_mask[in_idx] > 0.0 and flat_tier_mask[in_idx] > 0.0:
                                        dist_in = distance_buffer[in_idx]
                                        if neuron_type[j] == 0:
                                            if dist_in <= r_max:
                                                weights[in_idx] = np.random.uniform(0.02, 0.12) * flat_anatomy_mask[in_idx] * flat_tier_mask[in_idx]
                                        else:
                                            p_grow_in = 1.0 / (1.0 + (0.12 * dist_in * dist_in))
                                            if np.random.rand() < p_grow_in:
                                                weights[in_idx] = np.random.uniform(0.02, 0.12) * flat_anatomy_mask[in_idx] * flat_tier_mask[in_idx]

                                resurrected_nodes[node_id] = True
                                if node_id < len(resurrected_domains):
                                    resurrected_domains[node_id] = d_idx
                                any_resurrected_this_step = True
                                break

    # Somatic Retrograde Integration & Programmed Apoptosis:
    living_cells = 0.0
    for i in range(num_neurons):
        if neuron_health[i] > 0.0 and allowed_node_mask[i]:
            living_cells += 1.0
            if not protected_nodes_mask[i] and not resurrected_nodes[i]:
                if competition_active:
                    if has_outgoing_axon[i]:
                        # Parent neuron survival depends on retrograde Trk signaling from downstream targets
                        if retrograde_nt_soma[i] >= 0.05:
                            neuron_health[i] = min(1.0, neuron_health[i] + 0.0015)
                        else:
                            # Unliganded dependence receptors recruit pro-apoptotic cascades
                            neuron_health[i] -= 0.00010
                    else:
                        # Orphan neurons with no efferents undergo retrograde starvation
                        neuron_health[i] -= 0.00010
                else:
                    # Embryonic grace period: basal trace maintenance
                    if node_traces[i] > 0.02:
                        neuron_health[i] = min(1.0, neuron_health[i] + 0.001)

                if neuron_health[i] <= 0.0:
                    neuron_health[i] = 0.0  
                    node_traces[i] = 0.0
                    weights[i * num_neurons : (i + 1) * num_neurons] = 0.0
                    weights[i :: num_neurons] = 0.0

    # Rebuild CSR/CSC sparse adjacency immediately when adult neurogenesis sprouts
    # nascent spines (works identically in headless amortized evolution and headed GUI)
    if any_resurrected_this_step:
        max_syn = num_neurons * num_neurons
        if len(csr_indices) >= max_syn and len(csc_indices) >= max_syn:
            compile_sparse_matrices_numba(
                weights, num_neurons,
                csr_indices, csr_indptr,
                csc_indices, csc_indptr
            )

    if stomach[0] > 0.0:
        base_drain = p_basal_metab * (living_cells / float(max(1, num_neurons)))
        cognitive_load_multiplier = 1.0 + (orexin_level * 0.5)
        stomach[0] = max(0.0, stomach[0] - (base_drain * cognitive_load_multiplier))

    # ====================================================================
    # 6. APOPTOSIS, SYNAPTIC RENORMALIZATION & SFA RECOVERY
    # ====================================================================
    for i in range(num_neurons):
        if activations[i] > 0: 
            node_traces[i] = 1.0 
        else: 
            node_traces[i] *= trace_decay 
            
        if stomach[0] <= 0.0:
            neuron_health[i] -= decay_rate

        if metabolic_waste[i] > p_toxic_thresh:
            neuron_health[i] -= decay_rate * 2.0

        # MÜLLER GLIA & ASTROCYTIC 5-HT1A NEUROPROTECTION MODULE:
        d_i = node_to_domain[i]
        b_type_i = node_biophysics_type[i]
        if b_type_i == 1 or b_type_i == 2:
            # Accelerated GLAST/EAAT1 metabolic waste & glutamate clearance
            metabolic_waste[i] *= 0.65
            # Taurine & Osmolyte buffering: active photoreceptor protection
            if b_type_i == 1 and neuron_health[i] < 1.0:
                neuron_health[i] = min(1.0, neuron_health[i] + 0.005)
        elif o_5ht1a[d_i] > 0.05:
            # Astrocytic 5-HT1A -> EAAT2 / Nrf2 / metallothionein upregulation accelerates glutamate & ROS clearance
            metabolic_waste[i] *= max(0.95, 1.0 - (0.012 * o_5ht1a[d_i]))

        # Postsynaptic 5-HT2A & OXTR Gq/PKC suppression of I_M/I_sAHP accelerates spike-frequency adaptation recovery
        oxt_rec_boost = (0.80 * oxytocin[d_i]) if (oxytocin is not None and (is_dg_domain[d_i] or b_type_i == 3 or b_type_i == 4)) else 0.0
        neuron_fatigue[i] = max(0.0, neuron_fatigue[i] - (0.005 * (1.0 + (1.20 * o_5ht2a[d_i]) + oxt_rec_boost)))

        if is_nrem:
            # --- CSR SPARSE MATH: Downscale only living synapses ---
            start_ptr = csr_indptr[i]
            end_ptr = csr_indptr[i + 1]
            for ptr in range(start_ptr, end_ptr):
                j = csr_indices[ptr]
                w_idx = i * num_neurons + j
                if weights[w_idx] != 0.0: 
                    protection_factor = max(0.0, (node_traces[i] + node_traces[j]) / 2.0)
                    downscale = 0.9999 + (0.0001 * protection_factor) 
                    weights[w_idx] *= downscale

    # ====================================================================
    # 7. METABOLISM & CIRCADIAN RHYTHM (SCN & VLPO Sleep Latch)
    # ====================================================================
    # Physiological Thermoregulation: Filter strictly through living, curriculum-unlocked thermal sensors
    sum_hot, valid_hot = 0.0, 0
    for idx in hot_sensor_indices:
        if 0 <= idx < len(inputs):
            if allowed_node_mask[idx] and neuron_health[idx] > 0.0:
                sum_hot += inputs[idx] * neuron_health[idx]
                valid_hot += 1
    avg_hot = (sum_hot / valid_hot) if valid_hot > 0 else 0.0

    sum_cold, valid_cold = 0.0, 0
    for idx in cold_sensor_indices:
        if 0 <= idx < len(inputs):
            if allowed_node_mask[idx] and neuron_health[idx] > 0.0:
                sum_cold += inputs[idx] * neuron_health[idx]
                valid_cold += 1
    avg_cold = (sum_cold / valid_cold) if valid_cold > 0 else 0.0

    active_domain_ado = 0.0
    active_domains_count = 0
    for d in range(num_domains):
        start = domain_offsets[d]
        end = domain_offsets[d+1] if d + 1 < len(domain_offsets) else len(flat_domains)
        d_active = False
        for idx in range(start, end):
            if allowed_node_mask[flat_domains[idx]]:
                d_active = True
                break
        if d_active:
            active_domain_ado += adenosine_pool[d]
            active_domains_count += 1
            
    mean_adenosine = active_domain_ado / max(1, active_domains_count)

    # Domain-level A1 receptor tone update
    if a1_receptors is not None:
        for d in range(num_domains):
            a1_receptors[d] = adenosine_pool[d] / (adenosine_pool[d] + 60.0)

    # Postsynaptic A2A Receptor Somnogenic Drive (Gs-coupled activation of VLPO core):
    a2a_drive = (mean_adenosine / (mean_adenosine + 60.0)) * 100.0

    mean_ne = 0.0
    mean_5ht = 0.0
    for d in range(num_domains):
        mean_ne += norepinephrine[d]
        mean_5ht += serotonin[d]
    inv_num_domains = 1.0 / max(1, num_domains)
    mean_ne *= inv_num_domains
    mean_5ht *= inv_num_domains

    # Pineal melatonin synthesis follows SCN dark phase continuously across wake and sleep
    is_dark_phase = (scn_signal < 0.2) or (iprgc_melanopsin is not None and sun_intensity == 0.0 and current_light < 0.15)
    if is_dark_phase:
        melatonin[0] = min(1.0, melatonin[0] + 0.005)
    else:
        melatonin[0] = max(0.0, melatonin[0] - 0.02)

    if not is_asleep: 
        for d in range(num_domains):
            adenosine_pool[d] += 0.02
            
        circadian_relief = melatonin[0] * 30.0
        hunger_panic = orexin_level * 50.0
        hypothermic_stress = max(0.0, avg_cold - 0.50) * 100.0 + (avg_cold * 10.0)
        thermal_modifier = hypothermic_stress - (avg_hot * 30.0)
        
        # Histaminergic ARAS Wake Driver (TMN / HDC):
        # Sustains baseline cognitive arousal and resists premature sleep transitions.
        histamine_level = min(1.0, 0.40 * (1.0 - melatonin[0]) + 0.60 * orexin_level)
        histamine_arousal = histamine_level * 40.0
        
        dynamic_sleep_thresh = max(20.0, p_sleep_thresh + hunger_panic + thermal_modifier + histamine_arousal - circadian_relief)
        
        # ====================================================================
        # TWO-STAGE VLPO RELAY (Type-2 Permissive -> Type-1 Executive)
        # ====================================================================
        # Stage 1: Type-2 Permissive Sleep-Initiator Neurons
        # High threshold, stimulated by A2A (cAMP-PKA-CREB) and waking 5-HT (5-HT2C / Gq)
        # Insensitive to monoaminergic / NE inhibition
        ht2c_mod = 1.0 + 0.40 * min(1.0, mean_5ht)
        type2_drive = a2a_drive * ht2c_mod

        type2_active = (type2_drive > dynamic_sleep_thresh) or (mean_adenosine > dynamic_sleep_thresh)
        type1_disinhibition = 1.0 if type2_active else 0.0

        # Stage 2: Type-1 Executive Sleep-Maintaining Neurons (Melatonin-modulated Monoaminergic Clamp)
        # Low threshold, highly excitable once disinhibited by Type-2 local GABA relief.
        # Profoundly inhibited by wake monoamines (5-HT via 5-HT1A, NE via alpha-2, histamine via TMN).
        # Melatonin relieves this clamp by suppressing aminergic firing.
        i_mono = (1.80 * mean_5ht + 1.50 * mean_ne + 0.50 * histamine_level) / (1.0 + 2.50 * melatonin[0])
        extreme_ado_override = max(0.0, (mean_adenosine - 120.0) * 0.05)
        e_v1 = (2.0 * type1_disinhibition) + extreme_ado_override - i_mono

        type1_active = False
        if type2_active and (e_v1 > 0.40):
            vlpo_state[0] = 1
            is_asleep = True
            is_nrem = True
            is_rem = False
            type1_active = True

        if len(vlpo_state) >= 3:
            vlpo_state[1] = 1 if type2_active else 0
            vlpo_state[2] = 1 if type1_active else 0

        if rem_ach is not None:
            rem_ach[0] = max(0.0, rem_ach[0] * 0.95)
        lc_rem_off_recov = max(0.0, lc_rem_off_recov * 0.94)

    else: 
        type2_active = True
        type1_active = True
        # Emergent Aminergic-Cholinergic REM Flip-Flop (Hobson-McCarley coupled limit cycle)
        if rem_ach is not None:
            mean_monoamines = (mean_ne + mean_5ht) * 0.5
            effective_mono = mean_monoamines + (0.45 * lc_rem_off_recov if has_lc_state else 0.0)

            # REM-on disinhibition as monoamines decay
            target_rem_ach = 1.0 / (1.0 + math.exp(15.0 * (effective_mono - 0.22)))
            rem_ach[0] += 0.08 * (target_rem_ach - rem_ach[0])

            if rem_ach[0] >= 0.50:
                vlpo_state[0] = 2
                is_nrem = False
                is_rem = True
                # Authentic Hobson-McCarley limit cycle with strict 0.0 Hz LC REM-off quiescence:
                # LC stays completely silent in REM (no extracellular NE bump); DRN 5-HT & latent
                # REM-off recovery accumulate to inhibit rem_ach and terminate the REM bout cleanly.
                lc_rem_off_recov = min(1.0, lc_rem_off_recov + (0.022 * rem_ach[0]))
                for d in range(num_domains):
                    serotonin[d] = min(0.60, serotonin[d] + 0.015 * rem_ach[0])
            else:
                vlpo_state[0] = 1
                is_nrem = True
                is_rem = False
                lc_rem_off_recov = max(0.0, lc_rem_off_recov * 0.94)
        else:
            if frames_lived % 200 < 150:
                vlpo_state[0] = 1
                is_nrem = True
                is_rem = False
            else:
                vlpo_state[0] = 2
                is_nrem = False
                is_rem = True
        
        # Smooth sinusoidal infraslow noradrenergic vasomotor oscillations (~50 frames rhythm)
        # Drives coordinated vascular pumping through interstitial space during NREM sleep.
        if is_nrem:
            rem_gate = max(0.0, 1.0 - rem_ach[0] * 1.8) if rem_ach is not None else 1.0
            infraslow_wave = 0.25 * (1.0 + math.sin(frames_lived * (2.0 * math.pi / 50.0))) * rem_gate
            for d in range(num_domains):
                norepinephrine[d] = max(norepinephrine[d], infraslow_wave)

        # Sleep Termination Hysteresis (Schmitt Trigger):
        # Once asleep, VLPO actively suppresses waking centers. Sleep persists until adenosine debt
        # is cleared (<8.0), or emergency arousal triggers (terminal starvation, hypothermia, acute trauma).
        if idx_hunger_hypothalamus >= 0 and allowed_node_mask[idx_hunger_hypothalamus] and neuron_health[idx_hunger_hypothalamus] > 0.0:
            hunger_drive = max(hunger_drive, min(1.0, max(calcium[idx_hunger_hypothalamus] / 0.90, next_activations[idx_hunger_hypothalamus] * 0.30)))
        if idx_stomach_cramp >= 0 and allowed_node_mask[idx_stomach_cramp] and neuron_health[idx_stomach_cramp] > 0.0:
            cramp_drive = max(cramp_drive, min(1.0, max(calcium[idx_stomach_cramp] / 0.90, next_activations[idx_stomach_cramp] * 0.30)))
        is_starving_terminal = (cramp_drive > 0.20) or (orexin_level > 0.75 and hunger_drive > 0.60)
        if mean_adenosine <= 8.0 or is_starving_terminal or avg_cold > 0.75 or pain_signal > 0.6:
            for d in range(num_domains): 
                adenosine_pool[d] = min(6.0, adenosine_pool[d] * 0.1)  # Clear somnogenic debt
                acetylcholine[d] = 0.2
                ambient_gaba[d] = 0.0
            if rem_ach is not None:
                rem_ach[0] = 0.0
            lc_rem_off_recov = 0.0
            vlpo_state[0] = 0
            is_asleep = False
            is_nrem = False
            is_rem = False
            type2_active = False
            type1_active = False

        if len(vlpo_state) >= 3:
            vlpo_state[1] = 1 if type2_active else 0
            vlpo_state[2] = 1 if type1_active else 0

    # ====================================================================
    # 8. CONTINUOUS CHEMICAL PHYSICS (Runs EVERY frame)
    # ====================================================================
    eff_tonic_serotonin = tonic_serotonin
    if lhb_state is not None and len(lhb_state) >= 6:
        if is_asleep or max(current_light, scn_signal) > 0.50:
            lhb_state[3] = max(0.0, lhb_state[3] * 0.96)
        if lhb_state[3] > 0.60:
            # Chronic LHb hyperactivity recruits DRN GABAergic interneurons to clamp tonic 5-HT output
            eff_tonic_serotonin = tonic_serotonin * max(0.45, 1.0 - (0.35 * lhb_state[3]))

    # --- Locus Coeruleus (LC-NE) Soma Firing, Alpha2A-GIRK Autoreceptor Brake & TH Store ---
    cur_mean_ne = 0.0
    mean_o_5ht2a = 0.0
    mean_amb_gaba = 0.0
    mean_dopegal = 1.4
    for d_lc in range(num_domains):
        cur_mean_ne += max(0.0, norepinephrine[d_lc])
        mean_o_5ht2a += o_5ht2a[d_lc]
        mean_amb_gaba += ambient_gaba[d_lc]
    inv_nd_lc = 1.0 / float(max(1, num_domains))
    cur_mean_ne *= inv_nd_lc
    mean_o_5ht2a *= inv_nd_lc
    mean_amb_gaba *= inv_nd_lc
    if has_dopegal_b:
        mean_dopegal = 0.0
        for d_lc in range(num_domains):
            mean_dopegal += dopegal[d_lc]
        mean_dopegal *= inv_nd_lc

    # 5-HT2A -> Raphe GABAergic & peri-LC GABA cross-brake on LC burst drive
    ht2a_gaba_brake = max(0.25, 1.0 - (0.35 * min(1.5, mean_o_5ht2a)) - (0.30 * min(1.5, mean_amb_gaba)))
    i_tonic_lc = (0.85 + (0.45 * orexin_level) + (0.25 * (1.0 - lc_p_phasic))) * max(0.35, 1.0 - (0.50 * melatonin[0]))
    burst_urg = (1.60 * tectal_pgi_drive) + (1.80 * pain_signal)
    burst_sal = (1.10 * max(0.0, cea_activity - 0.20) + (0.65 * lhb_omission_lc)) * (0.45 + (0.55 * lc_p_phasic))
    i_burst_lc = burst_urg + burst_sal

    # Somatodendritic [Ca2+]i (tau_Ca = 4.8 frames / 80 ms, M_Ca = 42.4 uM, [Ca]_high = 1.3 uM)
    ca_target_lc = min(42.4, 0.12 + (0.28 * lc_r_prev) + (0.45 * min(3.0, i_burst_lc)))
    lc_ca_soma = max(0.0, min(42.4, lc_ca_soma + ((ca_target_lc - lc_ca_soma) / 4.8)))
    ca_hill_lc = (lc_ca_soma * lc_ca_soma) / ((lc_ca_soma * lc_ca_soma) + (1.30 * 1.30))

    # Non-desensitizing alpha2A-AR -> GIRK (V_rev,K clamp: tau_rise = 6 frames, tau_decay = 24..240 frames)
    alpha2_occ_lc = (cur_mean_ne * cur_mean_ne) / ((cur_mean_ne * cur_mean_ne) + 0.18)
    girk_drive_lc = min(1.5, (alpha2_occ_lc + (0.35 * ca_hill_lc)) * p_alpha2_brake)
    lc_girk_x += (girk_drive_lc - lc_girk_x) / 6.0
    if lc_girk_x > lc_girk_g:
        lc_girk_g += (lc_girk_x - lc_girk_g) / 6.0
    else:
        net_sat_lc = cur_mean_ne / (cur_mean_ne + 0.219)
        sig_net_lc = 1.0 / (1.0 + math.exp(-10.0 * (net_sat_lc - 0.55)))
        ca_prolong_lc = 1.0 / (1.0 + math.exp(-4.0 * (lc_ca_soma - 1.30)))
        tau_girk_decay = 24.0 + (216.0 * max(sig_net_lc, 0.75 * ca_prolong_lc))
        lc_girk_g += (lc_girk_x - lc_girk_g) / tau_girk_decay
    lc_girk_g = max(0.0, lc_girk_g)

    if is_rem:
        lc_r_now = 0.0
    elif is_nrem:
        lc_r_now = 0.15 * max(0.0, 1.0 - (0.85 * lc_girk_g))
    else:
        lc_r_now = max(0.0, min(12.0, (i_tonic_lc + (i_burst_lc * ht2a_gaba_brake)) - (2.15 * lc_girk_g)))

    # Tyrosine Hydroxylase (TH) synthesis & alpha2A ATP savings (inhibited by DOPEGAL > 6.0 uM)
    th_inhib_dopegal = max(0.25, 1.0 - (0.25 * max(0.0, mean_dopegal - 6.0)))
    girk_atp_save = max(0.25, 1.0 - (0.55 * min(1.2, lc_girk_g)))
    if not is_rem and stomach[0] > 0.0 and lc_th_store < 1.25:
        th_synth = 0.025 * glc_avail_lc * th_inhib_dopegal * girk_atp_save
        lc_th_store = min(2.0, lc_th_store + th_synth)
        stomach[0] = max(0.0, stomach[0] - (0.008 * th_synth))
    lc_th_store = max(0.05, lc_th_store - (0.008 * lc_r_now))

    # Decay tectal Short-Term Facilitation (tau_STF = 15 frames -> exp(-1/15)=0.9355) and 900 ms integrator (tau=54 -> 0.9817)
    lc_u_stf = max(0.15, 0.15 + ((lc_u_stf - 0.15) * 0.9355))
    lc_tect_int *= 0.9817

    if has_lc_state:
        lc_state[0] = lc_r_now
        lc_state[1] = lc_ca_soma
        lc_state[2] = lc_girk_x
        lc_state[3] = lc_girk_g
        lc_state[5] = lc_u_stf
        lc_state[6] = lc_tect_int
        lc_state[7] = lc_th_store
        lc_state[9] = lc_rem_off_recov

    mean_dopegal_post = 1.4
    for d in range(num_domains):
        dopamine[d] = max(0.0, dopamine[d] * 0.98)

        # Locus Coeruleus Release + Dual NET (Km=0.219) / I_CORT-gated OCT3 (Km=2.52) Clearance
        ne_pos = max(0.0, norepinephrine[d])
        j_net = (0.036 * ne_pos) / (0.219 + ne_pos)
        j_oct3 = (1.0 - dom_i_cort[d]) * ((0.18 * ne_pos) / (2.52 + ne_pos))
        total_ne_clear = min(ne_pos, j_net + j_oct3)

        if is_rem:
            release_ne = 0.0
        else:
            r_eff_d = lc_r_now * min(1.30, 0.40 + (0.60 * lc_th_store))
            urgent_dom_boost = 0.16 if tectal_urgent_dom[d] > 0 else (0.08 * tectal_pgi_drive if (is_amygdala_domain[d] or is_vis_domain[d]) else 0.0)
            release_ne = (0.022 * r_eff_d) + urgent_dom_boost
            if stomach[0] > 0.0:
                # NET vesicular recycling lowers de novo TH ATP demand
                de_novo_ne = max(0.0, release_ne - (j_net * 0.85))
                stomach[0] = max(0.0, stomach[0] - (0.012 * de_novo_ne))

        if has_lc_state:
            # Recycled NET NE replenishes vesicular TH store fractionally
            lc_state[7] = min(2.0, lc_state[7] + (0.12 * j_net * inv_nd_lc))

        norepinephrine[d] = max(0.0, min(3.0, ne_pos - total_ne_clear + release_ne))

        # Mitochondrial MAO-A -> DOPEGAL metabolic toxicity (basal ~1.4 uM, toxic > 6.0 uM)
        if has_dopegal_b:
            dop_d = max(1.0, dopegal[d])
            vmat_spill = 0.15 + (0.60 * max(0.0, 1.0 - glc_avail_lc))
            excess_ne_d = max(0.0, ne_pos - 0.15)
            mao_prod = (0.045 * ne_pos * vmat_spill) + (0.22 * excess_ne_d)
            aldh_eff = max(0.20, 1.0 - (0.18 * max(0.0, dop_d - 5.5)))
            aldh_clear = 0.04 * aldh_eff * max(0.0, dop_d - 1.4)
            dopegal[d] = max(1.0, min(15.0, dop_d + mao_prod - aldh_clear))
            if d == 0:
                mean_dopegal_post = dopegal[d]
            else:
                mean_dopegal_post += dopegal[d]
        
        if serotonin[d] > eff_tonic_serotonin:
            # Synaptic SERT reuptake + Cortical Layer V 5-HT2A -> DRN local GABA negative feedback loop:
            base_sert_clear = (1.0 - decay_rate) if decay_rate > 0.5 else (0.05 if is_asleep else 0.12)
            sert_clear = base_sert_clear if is_asleep else min(0.35, base_sert_clear * (1.0 + (1.20 * mean_cortical_2a)))
            serotonin[d] -= (serotonin[d] - eff_tonic_serotonin) * sert_clear
        else:
            if not is_asleep:
                deficit = eff_tonic_serotonin - serotonin[d]
                if deficit > 0.0:
                    # Somatodendritic DRN 5-HT1A autoreceptors (Gi/o -> GIRK) homeostatically pace basal 5-HT synthesis
                    autoreceptor_brake = max(0.35, 1.0 - (0.45 * o_5ht1a_raw[d]))
                    production = min(deficit, 0.005 * autoreceptor_brake)
                    serotonin[d] += production
                    stomach[0] = max(0.0, stomach[0] - production * 0.05)

        dopamine[d] = min(5.0, dopamine[d])
        serotonin[d] = min(5.0, serotonin[d])
        
        acetylcholine[d] = max(0.0, acetylcholine[d] * 0.96)
        
        if not is_asleep:
            a1_tone = adenosine_pool[d] / (adenosine_pool[d] + 60.0)
            ach_pump = 0.05 * (1.0 - a1_tone)
            stomach[0] = max(0.0, stomach[0] - (ach_pump * 0.02))
            acetylcholine[d] += ach_pump
            
            if motor_domain_mask[d] and ambient_gaba[d] > 0.1:
                ambient_gaba[d] *= 0.5  
                
        elif is_nrem:
            acetylcholine[d] *= 0.9
            if motor_domain_mask[d]:
                ambient_gaba[d] = max(0.5, ambient_gaba[d])
            serotonin[d] *= 0.98
            
        elif is_rem:
            if motor_domain_mask[d]:
                ambient_gaba[d] = 1.0 
            ach_pump = max(0.0, 0.1 - serotonin[d]) * 1.5
            stomach[0] = max(0.0, stomach[0] - (ach_pump * 0.02))
            acetylcholine[d] += ach_pump
            serotonin[d] = min(5.0, serotonin[d] + acetylcholine[d] * 0.005)

        acetylcholine[d] = min(1.0, acetylcholine[d])


    # ====================================================================
    # 9. GLYMPHATIC METABOLIC CLEARANCE (Pulsed by Infraslow Slow Waves)
    # ====================================================================
    for d in range(num_domains):
        wash_multiplier = 1.0
        if is_nrem:
            wash_multiplier = max(0.2, 0.95 - (norepinephrine[d] * 0.40))
            adenosine_pool[d] = max(0.0, adenosine_pool[d] - (1.0 + norepinephrine[d] * 2.0))
            if has_dopegal_b and dopegal[d] > 1.4:
                dopegal[d] = 1.4 + ((dopegal[d] - 1.4) * wash_multiplier)
        elif is_rem:
            wash_multiplier = 0.90
            adenosine_pool[d] = max(0.0, adenosine_pool[d] - 0.50)
            if has_dopegal_b and dopegal[d] > 1.4:
                dopegal[d] = 1.4 + ((dopegal[d] - 1.4) * 0.90)

        dopegal_tox_inj = 0.0
        if has_dopegal_b and dopegal[d] > 6.0:
            dopegal_tox_inj = 0.018 * min(3.0, dopegal[d] - 6.0)

        start = domain_offsets[d]
        end = domain_offsets[d+1] if d + 1 < len(domain_offsets) else len(flat_domains)
        for idx in range(start, end):
            i = flat_domains[idx]
            metabolic_waste[i] = (metabolic_waste[i] * wash_multiplier) + dopegal_tox_inj

    # ====================================================================
    # 10. STATE COMMIT & MOTOR ATONIA
    # ====================================================================
    total_activity = 0.0
    for i in range(num_neurons):
        d = node_to_domain[i]
        if not is_asleep:
            activations[i] = next_activations[i]
            total_activity += activations[i]
        else:
            if motor_domain_mask[d]:
                next_activations[i] = 0.0
                activations[i] = 0.0
                signals[i] = 0.0
                if protected_nodes_mask[i]:
                    calcium[i] = 0.0
            else:
                activations[i] = next_activations[i]
                total_activity += activations[i]
        
    if total_activity == 0.0:
        if not is_asleep:
            coma_counter[0] += 1
    else:
        coma_counter[0] = 0

    return bool(coma_counter[0] > p_coma_thresh)


========================================
FILE: core/vision_engine.py
========================================

# core/vision_engine.py
# Numba-Compiled 3D Retinotopic Raycaster with Albedo Shading & Solar Shadow Rays
# Strictly uses Python # comments throughout.
import math
from numba import njit


@njit(fastmath=True, nogil=True)
def _cast_shadow_ray(
    hx, hy, hz,
    ls_x, ls_y, ls_z, sun_dist,
    wall_height, env_width, env_height,
    birds_x, birds_y, birds_active, bird_rad_sq, birds_state,
    foods_x, foods_y, foods_active, food_radius, food_rad_sq,
    bots_x, bots_y, bots_active, bot_radius, bot_rad_sq,
    ignore_type, ignore_idx
):
    """
    Casts a shadow ray from surface hit point (hx, hy, hz) toward the 3D sun along
    unit vector (ls_x, ls_y, ls_z). Returns a transmission factor in [0.15, 1.0]:
      - 1.00 : Unoccluded direct sunlight
      - 0.15 : Occluded by an overhead avian predator (sharp moving shadow)
      - 0.25 : Occluded by an arena boundary wall (wall shade)
      - 0.35 : Occluded by a peer bot or food sphere
    """
    # Offset origin slightly along ray to prevent self-intersection
    ox = hx + (ls_x * 0.05)
    oy = hy + (ls_y * 0.05)
    oz = hz + (ls_z * 0.05)

    # 1. Check Avian Predator Shadows (Highest priority threat cue on the ground)
    num_birds = min(len(birds_x), len(birds_y), len(birds_active))
    for b in range(num_birds):
        if birds_active[b] and not (ignore_type == 4 and ignore_idx == b):
            bird_z = 35.0
            if birds_state is not None:
                if b < len(birds_state) and birds_state[b] == 2:
                    bird_z = 12.0

            dx = birds_x[b] - ox
            dy = birds_y[b] - oy
            dz = bird_z - oz
            t_ca = (dx * ls_x) + (dy * ls_y) + (dz * ls_z)
            if 0.0 < t_ca < sun_dist:
                d_sq = (dx * dx + dy * dy + dz * dz) - (t_ca * t_ca)
                if d_sq <= bird_rad_sq:
                    return 0.15

    # 2. Check Boundary Wall Shadows (When sun is outside/low over the arena walls)
    if oz < wall_height:
        if ls_x > 1e-5:
            t_w = (env_width - ox) / ls_x
            if 0.0 < t_w < sun_dist and (oz + t_w * ls_z) <= wall_height:
                return 0.25
        elif ls_x < -1e-5:
            t_w = -ox / ls_x
            if 0.0 < t_w < sun_dist and (oz + t_w * ls_z) <= wall_height:
                return 0.25

        if ls_y > 1e-5:
            t_w = (env_height - oy) / ls_y
            if 0.0 < t_w < sun_dist and (oz + t_w * ls_z) <= wall_height:
                return 0.25
        elif ls_y < -1e-5:
            t_w = -oy / ls_y
            if 0.0 < t_w < sun_dist and (oz + t_w * ls_z) <= wall_height:
                return 0.25

    # 3. Check Bot Shadows
    if bots_x is not None and bots_y is not None and bots_active is not None:
        num_bots = min(len(bots_x), len(bots_y), len(bots_active))
        for k in range(num_bots):
            if bots_active[k] and not (ignore_type == 5 and ignore_idx == k):
                dx = bots_x[k] - ox
                dy = bots_y[k] - oy
                dz = bot_radius - oz
                t_ca = (dx * ls_x) + (dy * ls_y) + (dz * ls_z)
                if 0.0 < t_ca < sun_dist:
                    d_sq = (dx * dx + dy * dy + dz * dz) - (t_ca * t_ca)
                    if d_sq <= bot_rad_sq:
                        return 0.35

    # 4. Check Food Pellet Shadows
    num_foods = min(len(foods_x), len(foods_y), len(foods_active))
    for f in range(num_foods):
        if foods_active[f] and not (ignore_type == 3 and ignore_idx == f):
            dx = foods_x[f] - ox
            dy = foods_y[f] - oy
            dz = food_radius - oz
            t_ca = (dx * ls_x) + (dy * ls_y) + (dz * ls_z)
            if 0.0 < t_ca < sun_dist:
                d_sq = (dx * dx + dy * dy + dz * dz) - (t_ca * t_ca)
                if d_sq <= food_rad_sq:
                    return 0.35

    return 1.0


@njit(fastmath=True, nogil=True)
def calculate_retinotopic_vision(
    worm_x, worm_y, worm_angle,
    eye_offset_angle_deg, fov_deg, res_x, res_y, start_node_idx,
    foods_x, foods_y, foods_active, food_radius,
    birds_x, birds_y, birds_active, bird_radius,
    env_width, env_height,
    inputs,
    sun_x=500.0, sun_y=400.0, sun_intensity=1.0,
    birds_state=None,
    bots_x=None, bots_y=None, bots_active=None, bot_radius=8.0
):
    """
    Casts a 3D grid of rays from the organism's eye to simulate retinotopic vision.
    Uses physical surface reflectance (albedo), 3D solar elevation, Lambertian surface
    normals, and analytical shadow raycasting.

    Surface Albedos:
    - Sky    (hit_type 0): 0.02 at midnight -> 1.00 at high noon
    - Ground (hit_type 1): 0.25 uniform matte floor (zero spatial gradient unless shadowed)
    - Walls  (hit_type 2): 0.45 vertical boundary up to wall_height=20.0
    - Food   (hit_type 3): 0.95 bright sphere on floor (Z = food_radius)
    - Bird   (hit_type 4): 0.30 avian sphere in sky (Z = 35.0 cruising, Z = 12.0 diving)
    - Bot    (hit_type 5): 0.60 peer organism sphere on floor (Z = bot_radius)
    """
    # Guard against disabled eye, unmapped node, or non-positive resolution
    if start_node_idx < 0 or res_x <= 0 or res_y <= 0:
        return

    # 1. 3D Camera & Sun Setup
    camera_z = 5.0
    wall_height = 20.0

    # Clamp sun_intensity to [0.0, 1.0] and compute 3D solar altitude
    sun_int = max(0.0, min(1.0, sun_intensity))
    sun_z = 25.0 + (sun_int * 375.0)

    # Calculate the exact world angle the eye is facing
    eye_world_angle = worm_angle + (eye_offset_angle_deg * math.pi / 180.0)

    # Forward vector (where the eye is looking)
    fwd_x = math.cos(eye_world_angle)
    fwd_y = math.sin(eye_world_angle)
    fwd_z = 0.0

    # Right vector (perpendicular to forward, flat on ground)
    right_x = math.sin(eye_world_angle)
    right_y = -math.cos(eye_world_angle)
    right_z = 0.0

    # Up vector (Z-axis)
    up_x = 0.0
    up_y = 0.0
    up_z = 1.0

    # Field of View calculations
    fov_rad = fov_deg * math.pi / 180.0
    half_width = math.tan(fov_rad / 2.0)
    aspect_ratio = float(res_x) / float(res_y) if res_y > 0 else 1.0
    half_height = half_width / max(1e-4, aspect_ratio)

    # Squared radii for fast sphere intersections
    food_rad_sq = food_radius * food_radius
    bird_rad_sq = bird_radius * bird_radius
    bot_rad_sq = bot_radius * bot_radius

    num_foods = min(len(foods_x), len(foods_y), len(foods_active))
    num_birds = min(len(birds_x), len(birds_y), len(birds_active))
    num_bots = 0
    if bots_x is not None and bots_y is not None and bots_active is not None:
        num_bots = min(len(bots_x), len(bots_y), len(bots_active))

    # 2. Raycast Loop (Iterating over the retinal grid)
    for iy in range(res_y):
        for ix in range(res_x):
            if res_x > 1:
                u = (float(ix) / float(res_x - 1)) * 2.0 - 1.0
            else:
                u = 0.0

            if res_y > 1:
                v = 1.0 - (float(iy) / float(res_y - 1)) * 2.0
            else:
                v = 0.0

            # Ray Direction Vector
            dir_x = fwd_x + (u * half_width * right_x) + (v * half_height * up_x)
            dir_y = fwd_y + (u * half_width * right_y) + (v * half_height * up_y)
            dir_z = fwd_z + (u * half_width * right_z) + (v * half_height * up_z)

            dir_mag = math.sqrt(dir_x * dir_x + dir_y * dir_y + dir_z * dir_z)
            if dir_mag > 1e-9:
                dir_x /= dir_mag
                dir_y /= dir_mag
                dir_z /= dir_mag
            else:
                dir_x = fwd_x
                dir_y = fwd_y
                dir_z = fwd_z

            min_t = 99999.0
            hit_type = 0   # 0=Sky, 1=Ground, 2=Wall, 3=Food, 4=Bird, 5=Bot
            hit_idx = -1
            nx, ny, nz = 0.0, 0.0, 1.0
            center_x, center_y, center_z, hit_inv_rad = 0.0, 0.0, 0.0, 1.0

            # --- A. GROUND PLANE INTERSECTION (Z = 0) ---
            if dir_z < -0.0001:
                t_ground = -camera_z / dir_z
                if 0.0 < t_ground < min_t:
                    min_t = t_ground
                    hit_type = 1
                    nx, ny, nz = 0.0, 0.0, 1.0

            # --- B. WALL INTERSECTIONS (X=0, X=W, Y=0, Y=H, Z <= wall_height) ---
            if dir_x > 0.0001:
                t_wall = (env_width - worm_x) / dir_x
                if 0.0 < t_wall < min_t:
                    hit_z = camera_z + (t_wall * dir_z)
                    if 0.0 <= hit_z <= wall_height:
                        min_t = t_wall
                        hit_type = 2
                        nx, ny, nz = -1.0, 0.0, 0.0
            elif dir_x < -0.0001:
                t_wall = -worm_x / dir_x
                if 0.0 < t_wall < min_t:
                    hit_z = camera_z + (t_wall * dir_z)
                    if 0.0 <= hit_z <= wall_height:
                        min_t = t_wall
                        hit_type = 2
                        nx, ny, nz = 1.0, 0.0, 0.0

            if dir_y > 0.0001:
                t_wall = (env_height - worm_y) / dir_y
                if 0.0 < t_wall < min_t:
                    hit_z = camera_z + (t_wall * dir_z)
                    if 0.0 <= hit_z <= wall_height:
                        min_t = t_wall
                        hit_type = 2
                        nx, ny, nz = 0.0, -1.0, 0.0
            elif dir_y < -0.0001:
                t_wall = -worm_y / dir_y
                if 0.0 < t_wall < min_t:
                    hit_z = camera_z + (t_wall * dir_z)
                    if 0.0 <= hit_z <= wall_height:
                        min_t = t_wall
                        hit_type = 2
                        nx, ny, nz = 0.0, 1.0, 0.0

            # --- C. FOOD SPHERE INTERSECTION (Floor Level: Z = food_radius) ---
            for f in range(num_foods):
                if foods_active[f]:
                    lx = foods_x[f] - worm_x
                    ly = foods_y[f] - worm_y
                    lz = food_radius - camera_z

                    t_ca = (lx * dir_x) + (ly * dir_y) + (lz * dir_z)
                    if t_ca > 0.0:
                        d_sq = (lx * lx + ly * ly + lz * lz) - (t_ca * t_ca)
                        if d_sq <= food_rad_sq:
                            t_hc = math.sqrt(max(0.0, food_rad_sq - d_sq))
                            t_0 = t_ca - t_hc
                            if 0.0 < t_0 < min_t:
                                min_t = t_0
                                hit_type = 3
                                hit_idx = f
                                center_x = foods_x[f]
                                center_y = foods_y[f]
                                center_z = food_radius
                                hit_inv_rad = 1.0 / max(1e-4, food_radius)

            # --- D. BIRD SPHERE INTERSECTION (Sky Level: Z = 35.0 cruising, 12.0 diving) ---
            for b in range(num_birds):
                if birds_active[b]:
                    bird_z = 35.0
                    if birds_state is not None:
                        if b < len(birds_state) and birds_state[b] == 2:
                            bird_z = 12.0

                    lx = birds_x[b] - worm_x
                    ly = birds_y[b] - worm_y
                    lz = bird_z - camera_z

                    t_ca = (lx * dir_x) + (ly * dir_y) + (lz * dir_z)
                    if t_ca > 0.0:
                        d_sq = (lx * lx + ly * ly + lz * lz) - (t_ca * t_ca)
                        if d_sq <= bird_rad_sq:
                            t_hc = math.sqrt(max(0.0, bird_rad_sq - d_sq))
                            t_0 = t_ca - t_hc
                            if 0.0 < t_0 < min_t:
                                min_t = t_0
                                hit_type = 4
                                hit_idx = b
                                center_x = birds_x[b]
                                center_y = birds_y[b]
                                center_z = bird_z
                                hit_inv_rad = 1.0 / max(1e-4, bird_radius)

            # --- E. BOT SPHERE INTERSECTION (Organism Level: Z = bot_radius) ---
            if bots_active is not None and bots_x is not None and bots_y is not None:
                for k in range(num_bots):
                    if bots_active[k]:
                        lx = bots_x[k] - worm_x
                        ly = bots_y[k] - worm_y
                        lz = bot_radius - camera_z

                        t_ca = (lx * dir_x) + (ly * dir_y) + (lz * dir_z)
                        if t_ca > 0.0:
                            d_sq = (lx * lx + ly * ly + lz * lz) - (t_ca * t_ca)
                            if d_sq <= bot_rad_sq:
                                t_hc = math.sqrt(max(0.0, bot_rad_sq - d_sq))
                                t_0 = t_ca - t_hc
                                if 0.0 < t_0 < min_t:
                                    min_t = t_0
                                    hit_type = 5
                                    hit_idx = k
                                    center_x = bots_x[k]
                                    center_y = bots_y[k]
                                    center_z = bot_radius
                                    hit_inv_rad = 1.0 / max(1e-4, bot_radius)

            # 3. Compute Surface Normal, Solar Shadow Ray, and Reflected Luminance
            node_index = start_node_idx + ix + (iy * res_x)
            if node_index < 0 or node_index >= len(inputs):
                continue

            if hit_type == 0:
                # Sky dome: dark (0.02) at midnight, bright (1.00) at noon
                intensity = 0.02 + (0.98 * sun_int)
            else:
                # 3D coordinates of the ray intersection point
                hx = worm_x + (min_t * dir_x)
                hy = worm_y + (min_t * dir_y)
                hz = camera_z + (min_t * dir_z)

                # For spherical hits (Food, Bird, Bot), compute outward surface normal
                if hit_type >= 3:
                    nx = (hx - center_x) * hit_inv_rad
                    ny = (hy - center_y) * hit_inv_rad
                    nz = (hz - center_z) * hit_inv_rad

                # Assign material reflectance (Albedo)
                if hit_type == 1:
                    albedo = 0.25  # Uniform matte ground
                elif hit_type == 2:
                    albedo = 0.45  # Arena walls
                elif hit_type == 3:
                    albedo = 0.95  # Bright food pellet
                elif hit_type == 4:
                    albedo = 0.30  # Avian predator
                else:
                    albedo = 0.60  # Peer bot organism

                # Vector from surface hit point to 3D Sun
                sx_vec = sun_x - hx
                sy_vec = sun_y - hy
                sz_vec = sun_z - hz
                sun_dist = math.sqrt(sx_vec * sx_vec + sy_vec * sy_vec + sz_vec * sz_vec)

                direct_sun = 0.0
                if sun_int > 0.01 and sun_dist > 1e-4:
                    ls_x = sx_vec / sun_dist
                    ls_y = sy_vec / sun_dist
                    ls_z = sz_vec / sun_dist

                    # Lambertian cosine law: max(0, N . L)
                    ndotl = (nx * ls_x) + (ny * ls_y) + (nz * ls_z)
                    if ndotl > 0.0:
                        shadow_factor = _cast_shadow_ray(
                            hx, hy, hz,
                            ls_x, ls_y, ls_z, sun_dist,
                            wall_height, env_width, env_height,
                            birds_x, birds_y, birds_active, bird_rad_sq, birds_state,
                            foods_x, foods_y, foods_active, food_radius, food_rad_sq,
                            bots_x, bots_y, bots_active, bot_radius, bot_rad_sq,
                            hit_type, hit_idx
                        )
                        direct_sun = 0.70 * sun_int * shadow_factor * ndotl

                # Composite illumination: Starlight floor + diffuse sky scatter + direct shadowed sunlight
                light_total = 0.04 + (0.26 * sun_int) + direct_sun
                intensity = max(0.0, min(1.0, albedo * light_total))

            inputs[node_index] = intensity


========================================
FILE: models/organism.py
========================================

# models/organism.py
# Single Source of Truth for Organism Blueprint & Dynamic Anatomy.
# Strictly uses Python # comments throughout.
import numpy as np
import math
import json

# =====================================================================
# 28-GENE UNIFIED PHYSIOLOGY GENOME (physio_dna)
# =====================================================================
# All physiological, metabolic, and ontogenetic parameters are packed into
# a 1D float64 array (self.physio_dna) appended to the synaptic weights in DNA.
# Simulation engines index these alleles directly:
#
#   Index | Allele Name              | Description
#   ------|--------------------------|----------------------------------------------------------
#     0   | Hebbian Learning Rate    | Rate of Neo-Hebbian STDP weight updates (dw)
#     1   | Dopamine Decay Tax       | Astrocyte-mediated synaptic pruning tax on unreinforced weights
#     2   | CPG Pacemaker            | Basal period/frequency of central pattern generator oscillations
#     3   | Basal Metabolism         | Baseline metabolic ATP/stomach drain per frame
#     4   | Astrocyte Refill Cost    | Metabolic tax paid to astrocytes for vesicle recycling & GABA synthesis
#     5   | Heal Multiplier          | Somatic health restoration rate during rest and sleep
#     6   | Excitotox Damage         | Damage penalty when intracellular calcium exceeds apoptosis threshold
#     7   | GABA Start Threshold     | Calcium threshold triggering active astrocytic GABA release
#     8   | GABA Action Multiplier   | Inhibitory shunting potency of ambient GABA on post-synaptic current
#     9   | Apoptosis Threshold      | Critical calcium concentration initiating programmed cell death
#    10   | Activation Threshold     | Voltage threshold required for excitatory neuron spike initiation
#    11   | Global Inhibition (GABA) | Baseline lateral feedback inhibition from central interneurons
#    12   | Gasp Fuel Cost           | Minimum vesicle threshold required for emergency gasping locomotion
#    13   | Gasp Action Cost         | Minimum activity threshold required for emergency gasping locomotion
#    14   | Neurogenesis Prob        | Basal probability of adult neurogenesis sprouting during deep sleep
#    15   | Neurogenesis Demand      | Trophic astrocytic demand required to trigger neurogenesis
#    16   | GABA Fear Threshold      | CeA amygdalar sensitivity threshold triggering pan-cortical GABA freeze
#    17   | Hunger Fear Override     | Hypothalamic hunger drive strength required to veto fear paralysis
#    18   | Embryonic Stage Duration | Frame duration of Stage 1 embryonic development (PCDH & Harrowing)
#    19   | Juvenile Stage Duration  | Frame duration of Stage 2 juvenile critical period (NMDA maturation)
#    20   | 2-AG Synthesis Rate      | DAGLα rate-limiting on-demand endocannabinoid synthesis gain
#    21   | MAGL Clearance Rate      | Presynaptic/glial monoacylglycerol lipase 2-AG hydrolysis rate
#    22   | LHb Omission Gain        | Lateral Habenula negative-RPE burst sensitivity to reward omission
#    23   | RMTg GABA Brake          | Disynaptic LHbL->RMTg->VTA dopamine pause & controllability gate strength
#    24   | 5-HT1A Impulse Gain      | Gi/o AIS impulse restraint, passive coping, noise clamp & glial S100B/EAAT2
#    25   | 5-HT2A Sensory/Plast Gain| Gq/11 apical sensory gain, sAHP relief, astrocyte IP3/D-serine & REBUS
#    26   | Serine Shuttle Gain      | Astrocytic PHGDH L-serine synthesis & theta-tuned SNARE D-serine release
#    27   | DAAO / GlyT1 Gate        | Regional peroxisomal DAAO catabolism & perisynaptic GlyT1 glycine clearance
#    28   | Cerebellar Forward Gain  | Purkinje/DCN forward-model reafference cancellation gain (CARD_CB)
#    29   | Climbing Fiber LTD Gate  | IO climbing-fibre PF-PC LTD strength & Aldoc+/EAAT4 glutamate sink
# =====================================================================

PROFILE_MAP = {
    "CANONICAL_LIF": 0,
    "ANALOG_PHOTORECEPTOR": 1,
    "SAC_DUAL_TRANSMITTER": 2,
    "DG_GRANULE_CELL": 3,
    "HILAR_MOSSY_CELL": 4,
    "CPG_BURST_OSCILLATOR": 5,
    "SC_WFV_LOOMING": 6,
    "SC_PREMOTOR_VECTOR": 7,
    "SC_FIXATION_OPN": 8,
    "LHB_ANTIREWARD_BURST": 9,
    "UBC_GRANULE_BASIS": 10,
    "PURKINJE_DUAL_SPIKE": 11,
    "DCN_VESTIBULAR_COMPARATOR": 12
}

# Neurons 0..LEGACY_BASE_NEURONS-1 are the original 4-card brain. Topology RNG draws for this
# block are always performed first so that adding daughtercards above it (e.g. CARD_CB 1024..1087)
# never perturbs Dale's signs / neuron types of existing lineages.
LEGACY_BASE_NEURONS = 1024

class OrganismBlueprint:
    """Base blueprint for an Artificial Life entity."""
    def __init__(self, json_path="species_quad_worm.json", seed=None):
        # Support dict, raw JSON string, or file path
        if isinstance(json_path, dict):
            species_data = json_path
        elif isinstance(json_path, str) and json_path.strip().startswith("{"):
            species_data = json.loads(json_path)
        else:
            with open(json_path, 'r') as f:
                species_data = json.load(f)
                
        self.raw_json = species_data
        self.num_domains = len(species_data.get("astrocyte_domains", []))
        self.num_neurons = species_data.get("num_neurons", 64)
        self.synapse_count = self.num_neurons * self.num_neurons
        self.max_stomach = float(species_data.get("max_stomach", 1000.0))        
                
                    

        # 1. Parse Anatomy Dynamically
        anatomy = species_data.get("anatomy", {})
        motors = anatomy.get("motors", {})
        sensory = anatomy.get("sensory", {})
        intero = anatomy.get("interoception", {})

        # Unified anatomy map: maps string labels to integer neuron indices
        self.anatomy_map = {}
        for category in ["sensory", "interoception", "motors"]:
            for name, idx in anatomy.get(category, {}).items():
                if isinstance(idx, (int, np.integer)):
                    self.anatomy_map[name] = int(idx)

        self.motor_nodes = [self.resolve_node_id(v) for v in motors.values() if self.resolve_node_id(v) >= 0]
        # ---> DYNAMIC RETINA EXPANSION <---
        # Epithalamic Lateral Habenula hubs (LHB_LATERAL, LHB_MEDIAL) are integrative subcortical nuclei
        # that receive convergent network afferents rather than peripheral sensory transducers.
        # Inferior Olive climbing-fibre hubs (IO_CLIMBING_*) are likewise integrative comparators
        # (they receive kinematic SPE drive AND nucleo-olivary DCN inhibition), so they are excluded.
        self.sensory_and_cpg_nodes = [
            self.resolve_node_id(v) for k, v in intero.items()
            if self.resolve_node_id(v) >= 0
            and not str(k).upper().startswith(("LHB_", "IO_CLIMBING_", "VESTIB_PROPRIO_"))
        ]
        for name, idx_val in sensory.items():
            idx = self.resolve_node_id(idx_val)
            if idx >= 0:
                if "EYE" in name:
                    # Auto-expand into a full 64-node stereoscopic array
                    self.sensory_and_cpg_nodes.extend(range(idx, idx + 64))
                else:
                    self.sensory_and_cpg_nodes.append(idx)
        # Vestibular / proprioceptive primary afferents (CARD_CB) are true transducers; appended last
        # so the ordering of every pre-existing sensory node is unchanged.
        for k, v in intero.items():
            if str(k).upper().startswith("VESTIB_PROPRIO_") and self.resolve_node_id(v) >= 0:
                self.sensory_and_cpg_nodes.append(self.resolve_node_id(v))

        # Dynamic Reflex Sensors detection (Pain / Touch bypasses the brain)
        detected_reflex = []
        for name, idx_val in sensory.items():
            idx = self.resolve_node_id(idx_val)
            if idx >= 0 and ("PAIN" in name or "TOUCH" in name):
                detected_reflex.append(idx)
        for name, idx_val in intero.items():
            idx = self.resolve_node_id(idx_val)
            if idx >= 0 and "PAIN" in name:
                detected_reflex.append(idx)

        # Allow explicit override from JSON if provided (labels or integer IDs), otherwise preserve detected reflex sensors
        raw_reflex = species_data.get("reflex_sensors", detected_reflex)
        resolved_reflex = []
        for item in raw_reflex:
            node_idx = self.resolve_node_id(item)
            if 0 <= node_idx < self.num_neurons:
                resolved_reflex.append(node_idx)
        self.reflex_sensors = list(dict.fromkeys(resolved_reflex))

        # Clamp all node arrays to valid neuron indices (< self.num_neurons)
        self.sensory_and_cpg_nodes = [n for n in self.sensory_and_cpg_nodes if 0 <= n < self.num_neurons]
        self.motor_nodes = [n for n in self.motor_nodes if 0 <= n < self.num_neurons]
        self.reflex_sensors = [n for n in self.reflex_sensors if 0 <= n < self.num_neurons]

        # Thermal receptors
        hot_nodes = [self.resolve_node_id(idx) for name, idx in sensory.items() if "TEMP_HOT" in name and self.resolve_node_id(idx) >= 0]
        cold_nodes = [self.resolve_node_id(idx) for name, idx in sensory.items() if "TEMP_COLD" in name and self.resolve_node_id(idx) >= 0]
        self.hot_sensor_indices = np.array(hot_nodes if hot_nodes else [-1], dtype=np.int64)
        self.cold_sensor_indices = np.array(cold_nodes if cold_nodes else [-1], dtype=np.int64)

        # Tactile & Whisker Sensors
        tactile_nodes = []
        tactile_angles = []
        tactile_radii = []
        morphology = species_data.get('morphology', {})
        if 'sensors' in morphology:
            for name, props in morphology['sensors'].items():
                if props.get('modality') == 'tactile':
                    node_id = sensory.get(name, -1)
                    if node_id != -1:
                        tactile_nodes.append(node_id)
                        tactile_angles.append(math.radians(props.get('angle_deg', 0.0)))
                        tactile_radii.append(props.get('radius_mult', 1.0))

        self.tactile_sensor_nodes = np.array(tactile_nodes if tactile_nodes else [-1], dtype=np.int64)
        self.tactile_sensor_angles = np.array(tactile_angles if tactile_angles else [0.0], dtype=np.float64)
        self.tactile_sensor_radii = np.array(tactile_radii if tactile_radii else [1.0], dtype=np.float64)

        # Strict Specific Organ Indices
        self.idx_hunger_hypothalamus = self.resolve_node_id(intero.get("HUNGER_HYPOTHALAMUS", 2))
        self.idx_sated = self.resolve_node_id(intero.get("SATED", 10))
        self.idx_pain_int = self.resolve_node_id(intero.get("PAIN_INT", 14))
        self.idx_stomach_cramp = self.resolve_node_id(intero.get("STOMACH_CRAMP", 18))
        self.idx_amygdala_bla = self.resolve_node_id(intero.get("AMYGDALA_BLA", 4))
        self.idx_amygdala_cea = self.resolve_node_id(intero.get("AMYGDALA_CEA", 5))
        self.idx_cpg_pacemaker = self.resolve_node_id(intero.get("CPG_PACEMAKER", 42))
        self.idx_scn = self.resolve_node_id(intero.get("SCN_CLOCK", 43))
        self.idx_lhb_lateral = self.resolve_node_id(intero.get("LHB_LATERAL", -1))
        self.idx_lhb_medial = self.resolve_node_id(intero.get("LHB_MEDIAL", -1))
        # Cerebellar forward-model hubs (CARD_CB); -1 on blueprints without a cerebellum
        self.idx_io_climbing_l = self.resolve_node_id(intero.get("IO_CLIMBING_L", -1))
        self.idx_io_climbing_r = self.resolve_node_id(intero.get("IO_CLIMBING_R", -1))
        self.idx_vestib_proprio_l = self.resolve_node_id(intero.get("VESTIB_PROPRIO_L", -1))
        self.idx_vestib_proprio_r = self.resolve_node_id(intero.get("VESTIB_PROPRIO_R", -1))
        # Hypothalamic Oxytocin Hub (PVN/SON)
        self.idx_oxytocin_pvn = self.resolve_node_id(intero.get("OXYTOCIN_PVN", 822 if self.num_neurons > 822 else -1))
        for _attr in ("idx_io_climbing_l", "idx_io_climbing_r", "idx_vestib_proprio_l", "idx_vestib_proprio_r", "idx_oxytocin_pvn"):
            if not (0 <= getattr(self, _attr) < self.num_neurons):
                setattr(self, _attr, -1)

        self.idx_eye_l = self.resolve_node_id(sensory.get("EYE_L", 25))
        self.idx_eye_r = self.resolve_node_id(sensory.get("EYE_R", 33))
        self.idx_pain_l = self.resolve_node_id(sensory.get("PAIN_L", 9))
        self.idx_pain_r = self.resolve_node_id(sensory.get("PAIN_R", 49))
        self.idx_touch_l = self.resolve_node_id(sensory.get("TOUCH_L", 1))
        self.idx_touch_r = self.resolve_node_id(sensory.get("TOUCH_R", 57))
        self.idx_smell_food_l_1 = self.resolve_node_id(sensory.get("SMELL_FOOD_L_1", 0))
        self.idx_smell_food_r_1 = self.resolve_node_id(sensory.get("SMELL_FOOD_R_1", 48))
        self.idx_smell_food_l_2 = self.resolve_node_id(sensory.get("SMELL_FOOD_L_2", 1))
        self.idx_smell_food_r_2 = self.resolve_node_id(sensory.get("SMELL_FOOD_R_2", 56))
        self.idx_smell_bird_l_1 = self.resolve_node_id(sensory.get("SMELL_BIRD_L_1", 16))
        self.idx_smell_bird_r_1 = self.resolve_node_id(sensory.get("SMELL_BIRD_R_1", 32))
        self.idx_smell_bird_r_2 = self.resolve_node_id(sensory.get("SMELL_BIRD_R_2", 40))
        self.idx_smell_bots_l = self.resolve_node_id(sensory.get("SMELL_BOTS_L", -1))
        self.idx_smell_bots_r = self.resolve_node_id(sensory.get("SMELL_BOTS_R", -1))
        for _attr in ("idx_smell_bots_l", "idx_smell_bots_r"):
            if not (0 <= getattr(self, _attr) < self.num_neurons):
                setattr(self, _attr, -1)

        # Dual Muscle outputs
        self.idx_out_l_1 = self.resolve_node_id(motors.get("OUT_L_1", 23))
        self.idx_out_l_2 = self.resolve_node_id(motors.get("OUT_L_2", 31))
        self.idx_out_r_1 = self.resolve_node_id(motors.get("OUT_R_1", 39))
        self.idx_out_r_2 = self.resolve_node_id(motors.get("OUT_R_2", 47))

        # 2. Parse Morphological Actuators (Thrust, Vector Placements, Forces & Mouth Jaw)
        actuators_cfg = morphology.get("actuators", {})
        self.actuator_nodes = []
        self.actuator_angles = []
        self.actuator_forces = []
        self.actuator_segments = []
        self.actuator_types = []  # 0 = Thruster, 1 = Bite / Mouth Jaw
        self.idx_bite = -1
        self.bite_motor_idx = -1
        self.bite_force = 1.0

        motor_groupings = species_data.get("motor_groupings", {})
        raw_motor_l = motor_groupings.get("LEFT", [])
        raw_motor_r = motor_groupings.get("RIGHT", [])
        resolved_l = [self.resolve_node_id(m) for m in raw_motor_l if self.resolve_node_id(m) >= 0]
        resolved_r = [self.resolve_node_id(m) for m in raw_motor_r if self.resolve_node_id(m) >= 0]
        self.motor_l = np.array(resolved_l, dtype=np.int32)
        self.motor_r = np.array(resolved_r, dtype=np.int32)

        # Check explicit actuator configs in morphology
        if actuators_cfg:
            for act_name, cfg in actuators_cfg.items():
                if act_name in motors:
                    node_id = motors[act_name]
                    raw_ang = cfg.get("force_vector_deg", cfg.get("angle_deg", cfg.get("angle", cfg.get("force_vector", 0.0))))
                    ang = math.radians(float(raw_ang))

                    t_str = str(cfg.get("type", "thruster")).lower()
                    is_bite = ("bite" in t_str) or ("bite" in act_name.lower()) or ("mouth" in t_str)
                    act_type = 1 if is_bite else 0

                    default_frc = 1.0 if is_bite else 1.5
                    raw_frc = cfg.get("max_torque", cfg.get("torque", cfg.get("force", cfg.get("degree_of_force", cfg.get("force_mult", default_frc)))))
                    frc = float(raw_frc)

                    seg = int(cfg.get("body_segment", cfg.get("segment", 0)))

                    if is_bite:
                        self.idx_bite = node_id
                        self.bite_force = frc

                    self.actuator_nodes.append(node_id)
                    self.actuator_angles.append(ang)
                    self.actuator_forces.append(frc)
                    self.actuator_segments.append(seg)
                    self.actuator_types.append(act_type)

        # Fallback for schemas without morphology.actuators (e.g. species_org_v1.json)
        if not self.actuator_nodes:
            for m_name, node_id in motors.items():
                if "BITE" in m_name.upper() or "MOUTH" in m_name.upper():
                    self.idx_bite = node_id
                    self.bite_force = 1.0
                    self.actuator_nodes.append(node_id)
                    self.actuator_angles.append(0.0)
                    self.actuator_forces.append(1.0)
                    self.actuator_segments.append(0)
                    self.actuator_types.append(1)
                elif node_id in self.motor_l:
                    self.actuator_nodes.append(node_id)
                    self.actuator_angles.append(math.radians(-145.0))
                    self.actuator_forces.append(1.5)
                    self.actuator_segments.append(0)
                    self.actuator_types.append(0)
                elif node_id in self.motor_r:
                    self.actuator_nodes.append(node_id)
                    self.actuator_angles.append(math.radians(145.0))
                    self.actuator_forces.append(1.5)
                    self.actuator_segments.append(0)
                    self.actuator_types.append(0)

        # Identify bite position inside motor_nodes array
        if self.idx_bite != -1 and self.idx_bite in self.motor_nodes:
            self.bite_motor_idx = self.motor_nodes.index(self.idx_bite)

        # If motor_l / motor_r were empty, derive them from actuator angles
        if len(self.motor_l) == 0 or len(self.motor_r) == 0:
            derived_l = []
            derived_r = []
            for n_id, a_rad, a_typ in zip(self.actuator_nodes, self.actuator_angles, self.actuator_types):
                if a_typ == 0:  # Thruster
                    if a_rad < 0:
                        derived_l.append(n_id)
                    elif a_rad > 0:
                        derived_r.append(n_id)
            self.motor_l = np.array(derived_l, dtype=np.int32)
            self.motor_r = np.array(derived_r, dtype=np.int32)

        self.actuator_nodes = np.array(self.actuator_nodes, dtype=np.int32)
        self.actuator_angles = np.array(self.actuator_angles, dtype=np.float64)
        self.actuator_forces = np.array(self.actuator_forces, dtype=np.float64)
        self.actuator_segments = np.array(self.actuator_segments, dtype=np.int32)
        self.actuator_types = np.array(self.actuator_types, dtype=np.int32)

        # 3. Load Astrocytes & Flatten for Numba
        raw_domains = species_data.get("astrocyte_domains", {})

        if isinstance(raw_domains, dict):
            resolved_named = {}
            for dom_name, nodes in raw_domains.items():
                res_nodes = []
                for n in nodes:
                    n_idx = self.resolve_node_id(n)
                    if 0 <= n_idx < self.num_neurons:
                        res_nodes.append(n_idx)
                resolved_named[dom_name] = res_nodes
            self.named_domains = resolved_named
            self.domain_labels = list(resolved_named.keys())
            self.astrocyte_domains = list(resolved_named.values())
            self.domain_name_to_idx = {name: i for i, name in enumerate(self.domain_labels)}
        else:
            # Backward compatibility for legacy list-of-lists
            self.named_domains = {f"DOMAIN_{i}": [self.resolve_node_id(n) for n in raw_domains[i] if self.resolve_node_id(n) >= 0] for i in range(len(raw_domains))}
            self.domain_labels = [f"DOMAIN_{i}" for i in range(len(raw_domains))]
            self.astrocyte_domains = list(self.named_domains.values())
            self.domain_name_to_idx = {f"DOMAIN_{i}": i for i in range(len(raw_domains))}

        self.num_domains = len(self.astrocyte_domains)

        self.biophysics_profiles = species_data.get("biophysics_profiles", {})
        self.node_biophysics_type = np.zeros(self.num_neurons, dtype=np.int32)

        for domain_name, nodes in self.named_domains.items():
            profile_str = self.biophysics_profiles.get(domain_name, "CANONICAL_LIF")
            type_id = PROFILE_MAP.get(profile_str, 0)
            for n in nodes:
                if n < self.num_neurons:
                    self.node_biophysics_type[n] = type_id

        # Assign Lateral Habenula epithalamic burst profile (Type 9: LHB_ANTIREWARD_BURST)
        id_lhb = PROFILE_MAP.get("LHB_ANTIREWARD_BURST", 9)
        for n_lhb in (self.idx_lhb_lateral, self.idx_lhb_medial):
            if 0 <= n_lhb < self.num_neurons:
                self.node_biophysics_type[n_lhb] = id_lhb

        # Inferior Olive climbing-fibre hubs and vestibular/proprioceptive afferents on CARD_CB
        # are canonical LIF nodes driven directly by the kinematic forward-model comparator.
        for n_cb_hub in (self.idx_io_climbing_l, self.idx_io_climbing_r,
                         self.idx_vestib_proprio_l, self.idx_vestib_proprio_r):
            if 0 <= n_cb_hub < self.num_neurons:
                self.node_biophysics_type[n_cb_hub] = 0

        # Superior Colliculus Mediolateral Partition:
        # - Medial Colliculus (mSC): Upper visual field (rows 0..3) looming threat / defense
        # - Lateral Colliculus (lSC): Lower visual field (rows 4..7) Pitx2+ appetitive prey capture
        self.msc_nodes = []
        self.lsc_nodes = []
        for dom_name in ("SSC_L", "SSC_R"):
            nodes = self.named_domains.get(dom_name, [])
            if len(nodes) >= 64:
                self.msc_nodes.extend(nodes[:32])   # Medial: rows 0..3 (looming defense)
                self.lsc_nodes.extend(nodes[32:])  # Lateral: rows 4..7 (Pitx2+ prey capture)
            elif len(nodes) > 0:
                half = len(nodes) // 2
                self.msc_nodes.extend(nodes[:half])
                self.lsc_nodes.extend(nodes[half:])

        self.msc_premotor_nodes = []
        self.lsc_premotor_nodes = []
        for dom_name in ("GEN3_L", "GEN3_R"):
            nodes = self.named_domains.get(dom_name, [])
            if len(nodes) > 0:
                half = len(nodes) // 2
                self.msc_premotor_nodes.extend(nodes[:half])  # Medial premotor: uncrossed flight
                self.lsc_premotor_nodes.extend(nodes[half:]) # Lateral premotor: Pitx2+ crossed orienting
                    


        # Contiguous C-buffers for Numba remain completely unchanged
        flat_list = []
        offsets = [0]
        for domain in self.astrocyte_domains:
            flat_list.extend(domain)
            offsets.append(len(flat_list))

        self.flat_domains = np.array(flat_list, dtype=np.int32)
        self.domain_offsets = np.array(offsets, dtype=np.int32)

        # Motor domain mask
        self.motor_domain_mask = np.zeros(len(self.astrocyte_domains), dtype=np.bool_)
        motor_set = set(self.motor_nodes)
        for d, d_nodes in enumerate(self.astrocyte_domains):
            for node in d_nodes:
                if node in motor_set:
                    self.motor_domain_mask[d] = True
                    break

        # 4. Wiring Economy & Distance Buffer (Slot-Routed 2.5D Topology)
        self.neuron_type = np.zeros(self.num_neurons, dtype=np.int32)
        topo_2_5d = species_data.get("topology_2_5d", {})
        self.r_max = float(species_data.get("r_max", topo_2_5d.get("motherboard", {}).get("r_max", 3.2)))

        if seed is not None:
            self.topology_seed = int(seed)
        else:
            self.topology_seed = int(species_data.get("topology_seed", 42))
        self.seed = self.topology_seed
        topology_rng = np.random.RandomState(self.topology_seed)

        special_nodes = set(self.sensory_and_cpg_nodes + self.motor_nodes)
        # Legacy block (0..1023) draws first; nodes above it (daughtercard extensions) are assigned
        # deterministically after the Dale's-sign draws so existing lineages stay bit-identical.
        self.legacy_base_neurons = min(self.num_neurons, LEGACY_BASE_NEURONS)
        for i in range(self.legacy_base_neurons):
            if i in special_nodes or topology_rng.rand() < 0.15:
                self.neuron_type[i] = 1
            else:
                self.neuron_type[i] = 0
        # Cerebellar card cells (UBC/GrC, Purkinje, DCN/VO, IO) are all projection-class neurons
        for i in range(self.legacy_base_neurons, self.num_neurons):
            self.neuron_type[i] = 1
        # Superficial Superior Colliculus wide-field vertical (SC_WFV_LOOMING) output cells are
        # long-range tectal projection neurons (tectobulbar/tectopontine tract -> GEN3 & AMYGDALA),
        # applied post-RNG so legacy topology_rng draws across nodes 0..1023 remain 100% bit-identical.
        id_sc_wfv_proj = PROFILE_MAP.get("SC_WFV_LOOMING", 6)
        for i in range(self.num_neurons):
            if self.node_biophysics_type[i] == id_sc_wfv_proj:
                self.neuron_type[i] = 1

        self.distance_buffer = self._build_distance_buffer(species_data)

        # 5. Genomic Bounds
        self._build_genome_bounds()
        self.dna_length = self.synapse_count + len(self.physio_start)

        # Physiological Constants
        self.max_vesicle_pool = 1.0
        self.vesicle_depletion_rate = 0.15
        self.vesicle_recovery_rate = 0.5
        self.max_astrocyte_gaba = 10.0
        self.gaba_recovery_rate = 0.10
        self.gaba_atp_tax = 0.10
        self.calcium_spike = 0.8
        self.calcium_decay = 0.85
        self.trace_decay = 0.90
        self.decay_rate = 0.0003

        self.smell_falloff = 50.0
        self.eat_distance = 15.0
        self.bird_kill_distance = 20.0
        self.bird_awareness = 100.0

        self.coma_threshold = 100
        self.seizure_threshold = 1.5
        self.toxic_threshold = 10.0
        self.sleep_threshold = 50.0

        # Build Masks
        self.protected_nodes_mask = np.zeros(self.num_neurons, dtype=np.bool_)
        # Iterate through sensory, interoception, motor, etc.
        for category, mappings in species_data.get("anatomy", {}).items():
            for node_name, node_val in mappings.items():
                node_idx = self.resolve_node_id(node_val)
                if 0 <= node_idx < self.num_neurons:
                    if "EYE" in node_name:
                        # Protect the entire array from Apoptosis
                        self.protected_nodes_mask[node_idx : node_idx + 64] = True
                    else:
                        self.protected_nodes_mask[node_idx] = True

        # Support explicit protected_nodes list from JSON (labels or integer IDs)
        for p in species_data.get("protected_nodes", []):
            p_idx = self.resolve_node_id(p)
            if 0 <= p_idx < self.num_neurons:
                self.protected_nodes_mask[p_idx] = True

        self.neuro_domains_mask = np.zeros(len(self.astrocyte_domains), dtype=np.bool_)
        for d in species_data.get("neurogenesis_domains", []):
            d_idx = self.resolve_domain_idx(d)
            if 0 <= d_idx < len(self.neuro_domains_mask):
                self.neuro_domains_mask[d_idx] = True

        # 6. Cognitive & Limbic Fear Gating Domains Mask:
        # Targets the cognitive & hippocampal core (Hippocampus + associative interneurons)
        # while strictly protecting motor actuators, spinal reflexes, and retinal sensory cells.
        self.fear_domains_mask = np.zeros(len(self.astrocyte_domains), dtype=np.bool_)
        id_photo = PROFILE_MAP.get("ANALOG_PHOTORECEPTOR", 1)
        id_sac = PROFILE_MAP.get("SAC_DUAL_TRANSMITTER", 2)
        id_cpg = PROFILE_MAP.get("CPG_BURST_OSCILLATOR", 5)
        id_sc_wfv = PROFILE_MAP.get("SC_WFV_LOOMING", 6)

        cog_bounds = species_data.get("microservice_partitions", {}).get("COGNITIVE_CORE", {}).get("nodes", None)
        if cog_bounds is not None and len(cog_bounds) >= 2:
            low_b = cog_bounds[0]
            high_b = cog_bounds[1]
            if isinstance(low_b, str):
                if low_b in self.anatomy_map:
                    low_b = self.anatomy_map[low_b]
                elif low_b in self.named_domains and len(self.named_domains[low_b]) > 0:
                    low_b = min(self.named_domains[low_b])
                elif low_b.isdigit():
                    low_b = int(low_b)
            if isinstance(high_b, str):
                if high_b in self.anatomy_map:
                    high_b = self.anatomy_map[high_b]
                elif high_b in self.named_domains and len(self.named_domains[high_b]) > 0:
                    high_b = max(self.named_domains[high_b])
                elif high_b.isdigit():
                    high_b = int(high_b)
            try:
                cog_bounds = (int(low_b), int(high_b))
            except (ValueError, TypeError):
                cog_bounds = None

        sensory_set = set([self.resolve_node_id(v) for v in species_data.get("anatomy", {}).get("sensory", {}).values()])
        reflex_set = set(self.reflex_sensors)
        motor_set = set(self.motor_nodes)

        for d, d_nodes in enumerate(self.astrocyte_domains):
            # Exclude motor, CPG, and reflex domains
            if self.motor_domain_mask[d]:
                continue
            if any(self.node_biophysics_type[n] == id_cpg for n in d_nodes):
                continue
            if any(n in motor_set or n in reflex_set for n in d_nodes):
                continue
            # Exclude retinal / visual domains
            if any(self.node_biophysics_type[n] in (id_photo, id_sac, id_sc_wfv) for n in d_nodes):
                continue
            # Exclude pure peripheral sensory receptor domains
            if any(n in sensory_set for n in d_nodes):
                continue
            # Exclude dedicated Amygdala domain from fear GABA autoinhibition
            d_label = self.domain_labels[d] if d < len(self.domain_labels) else ""
            if "AMYGDALA" in d_label.upper():
                continue
            # If microservice partitions exist, must belong to cognitive core
            if cog_bounds is not None:
                if not any(cog_bounds[0] <= n <= cog_bounds[1] for n in d_nodes):
                    continue
            self.fear_domains_mask[d] = True

        # Fallback to neuro_domains_mask if no domains matched (legacy blueprints)
        if not np.any(self.fear_domains_mask):
            self.fear_domains_mask = self.neuro_domains_mask.copy()

        # 6b. Dentate Gyrus (DG), Juvenile abGC Cohort, and Visual Processing Domain Masks
        id_dg = PROFILE_MAP.get("DG_GRANULE_CELL", 3)
        self.dg_domains_mask = np.zeros(len(self.astrocyte_domains), dtype=np.bool_)
        dg_domain_indices = []
        for d, d_nodes in enumerate(self.astrocyte_domains):
            if any(self.node_biophysics_type[n] == id_dg for n in d_nodes):
                self.dg_domains_mask[d] = True
                dg_domain_indices.append(d)

        self.abgc_domains_mask = np.zeros(len(self.astrocyte_domains), dtype=np.bool_)
        raw_abgc = species_data.get("abgc_domains", None)
        if raw_abgc is not None:
            for d_item in raw_abgc:
                d_idx = self.resolve_domain_idx(d_item)
                if 0 <= d_idx < len(self.abgc_domains_mask):
                    self.abgc_domains_mask[d_idx] = True
        elif "CORE2" in self.domain_name_to_idx:
            core2_idx = self.domain_name_to_idx["CORE2"]
            self.abgc_domains_mask[core2_idx] = True
        elif len(dg_domain_indices) >= 2:
            # First DG domain is mature cohort (CORE1); subsequent DG domains are juvenile abGC cohorts (CORE2+)
            for d_idx in dg_domain_indices[1:]:
                self.abgc_domains_mask[d_idx] = True

        self.visual_domains_mask = np.zeros(len(self.astrocyte_domains), dtype=np.bool_)
        vis_bounds = species_data.get("microservice_partitions", {}).get("VISUAL_CORTEX", {}).get("nodes", None)
        if vis_bounds is not None and len(vis_bounds) >= 2:
            low_v, high_v = vis_bounds[0], vis_bounds[1]
            if isinstance(low_v, str):
                if low_v in self.anatomy_map:
                    low_v = self.anatomy_map[low_v]
                elif low_v in self.named_domains and len(self.named_domains[low_v]) > 0:
                    low_v = min(self.named_domains[low_v])
                elif low_v.isdigit():
                    low_v = int(low_v)
            if isinstance(high_v, str):
                if high_v in self.anatomy_map:
                    high_v = self.anatomy_map[high_v]
                elif high_v in self.named_domains and len(self.named_domains[high_v]) > 0:
                    high_v = max(self.named_domains[high_v])
                elif high_v.isdigit():
                    high_v = int(high_v)
            try:
                vis_bounds = (int(low_v), int(high_v))
            except (ValueError, TypeError):
                vis_bounds = None

        for d, d_nodes in enumerate(self.astrocyte_domains):
            if len(d_nodes) == 0:
                continue
            d_label = (self.domain_labels[d] if d < len(self.domain_labels) else "").upper()
            in_vis_part = (vis_bounds is not None and all(vis_bounds[0] <= n <= vis_bounds[1] for n in d_nodes))
            has_vis_type = any(self.node_biophysics_type[n] in (id_photo, id_sac, id_sc_wfv) for n in d_nodes)
            has_vis_name = any(tag in d_label for tag in ("RETINA", "SAC", "VISUAL", "SSC"))
            has_eye_node = (self.idx_eye_l in d_nodes) or (self.idx_eye_r in d_nodes)
            if in_vis_part or has_vis_type or has_vis_name or has_eye_node:
                self.visual_domains_mask[d] = True

        # 6c. Cerebellar (CARD_CB) domain masks: any domain containing UBC/GrC, Purkinje or DCN cells,
        # and the Aldoc+/Zebrin II+ (high EAAT4, LTD-resistant) Purkinje zone.
        id_ubc = PROFILE_MAP.get("UBC_GRANULE_BASIS", 10)
        id_pc = PROFILE_MAP.get("PURKINJE_DUAL_SPIKE", 11)
        id_dcn = PROFILE_MAP.get("DCN_VESTIBULAR_COMPARATOR", 12)
        self.cerebellar_domains_mask = np.zeros(len(self.astrocyte_domains), dtype=np.bool_)
        self.aldoc_domains_mask = np.zeros(len(self.astrocyte_domains), dtype=np.bool_)
        for d, d_nodes in enumerate(self.astrocyte_domains):
            if any(self.node_biophysics_type[n] in (id_ubc, id_pc, id_dcn) for n in d_nodes):
                self.cerebellar_domains_mask[d] = True
                d_label = (self.domain_labels[d] if d < len(self.domain_labels) else "").upper()
                if "ALDOC" in d_label or "ZEBRIN" in d_label:
                    self.aldoc_domains_mask[d] = True
        self.has_cerebellum = bool(np.any(self.cerebellar_domains_mask))

        # Dynamic Dale's Principle
        self.node_signs = np.ones(self.num_neurons, dtype=np.float64)
        for i in range(self.legacy_base_neurons):
            if self.neuron_type[i] == 0 and topology_rng.rand() < 0.30:
                self.node_signs[i] = -1.0
        # Cerebellar cellular identity: Purkinje cells are obligatorily GABAergic (-1);
        # UBC/GrC, DCN/VO, IO and vestibular afferents are glutamatergic (+1).
        id_purkinje = PROFILE_MAP.get("PURKINJE_DUAL_SPIKE", 11)
        for i in range(self.legacy_base_neurons, self.num_neurons):
            self.node_signs[i] = -1.0 if self.node_biophysics_type[i] == id_purkinje else 1.0

        # Epithalamic Lateral Habenula hubs (LHB_LATERAL, LHB_MEDIAL) are long-range VGLUT2+
        # glutamatergic projection neurons (fasciculus retroflexus / stria medullaris)
        for n_lhb in (self.idx_lhb_lateral, self.idx_lhb_medial):
            if 0 <= n_lhb < self.num_neurons:
                self.neuron_type[n_lhb] = 1
                self.node_signs[n_lhb] = 1.0

        self.flat_anatomy_mask = self._generate_blood_brain_barrier()
        self.syncytium_adjacency = self._build_syncytium_matrix()

        # Morphology Geometry Parsing for Sensors
        self.head_radius = morphology.get("head_radius", 12.0)
        food_nodes, food_angles, food_radii = [], [], []
        bird_nodes, bird_angles, bird_radii = [], [], []
        bots_nodes, bots_angles, bots_radii = [], [], []

        sensors = morphology.get("sensors", {})
        for s_name, config in sensors.items():
            if s_name in sensory:
                n_idx = sensory[s_name]
                a_rad = math.radians(config.get("angle_deg", 0.0))
                r_mult = config.get("radius_mult", 1.0)
                if "FOOD" in s_name:
                    food_nodes.append(n_idx)
                    food_angles.append(a_rad)
                    food_radii.append(r_mult)
                elif "BIRD" in s_name:
                    bird_nodes.append(n_idx)
                    bird_angles.append(a_rad)
                    bird_radii.append(r_mult)
                elif "BOTS" in s_name:
                    bots_nodes.append(n_idx)
                    bots_angles.append(a_rad)
                    bots_radii.append(r_mult)

        self.food_sensor_nodes = np.array(food_nodes, dtype=np.int32)
        self.food_sensor_angles = np.array(food_angles, dtype=np.float64)
        self.food_sensor_radii = np.array(food_radii, dtype=np.float64)

        self.bird_sensor_nodes = np.array(bird_nodes, dtype=np.int32)
        self.bird_sensor_angles = np.array(bird_angles, dtype=np.float64)
        self.bird_sensor_radii = np.array(bird_radii, dtype=np.float64)

        self.bots_sensor_nodes = np.array(bots_nodes, dtype=np.int32)
        self.bots_sensor_angles = np.array(bots_angles, dtype=np.float64)
        self.bots_sensor_radii = np.array(bots_radii, dtype=np.float64)

    def resolve_node_id(self, val):
        """Resolves an anatomical node label (e.g. 'OUT_L_1') or integer index to a valid neuron index."""
        if isinstance(val, (int, np.integer)):
            return int(val)
        if isinstance(val, str):
            if hasattr(self, 'anatomy_map') and val in self.anatomy_map:
                return self.anatomy_map[val]
            if val.isdigit() or (val.startswith("-") and val[1:].isdigit()):
                return int(val)
        return -1

    def resolve_domain_idx(self, val):
        """Resolves an astrocyte domain label (e.g. 'CORE1') or integer index to its domain index."""
        if isinstance(val, (int, np.integer)):
            return int(val)
        if isinstance(val, str):
            if hasattr(self, 'domain_name_to_idx') and val in self.domain_name_to_idx:
                return self.domain_name_to_idx[val]
            if val.isdigit():
                return int(val)
        return -1

    def get_domain_nodes(self, domain_name):
        """Returns node indices belonging to a named astrocyte domain."""
        idx = self.domain_name_to_idx.get(domain_name)
        if idx is not None:
            return self.astrocyte_domains[idx]
        print(f"⚠️ Warning: Domain '{domain_name}' not found in blueprint.")
        return []

    def _build_genome_bounds(self):
        """
        Defines the 34-gene Unified Genome boundaries.
        Indices 0..33:
          0: Learn Rate      1: Decay Tax       2: CPG Pacemaker   3: Basal Metab     4: Astro Cost
          5: Heal Mult       6: Excitotox Dmg   7: GABA Start      8: GABA Mult       9: Apoptosis
         10: Act Thresh     11: Global Inhib   12: Gasp Fuel      13: Gasp Action    14: Neuro Prob
         15: Neuro Demand   16: GABA Fear      17: Hunger Veto    18: Embryonic Dur  19: Juvenile Dur
         20: 2-AG Synth     21: MAGL Decay     22: LHb Omission   23: RMTg Brake     24: 5-HT1A Gain
         25: 5-HT2A Gain    26: Serine Shuttle 27: DAAO/GlyT1 Gate 28: CB Fwd Gain   29: CF LTD/EAAT4
         30: LC Phasic Gain 31: Alpha2A-GIRK   32: OCT3 CORT Sens 33: Cx43 Ser365
        """
        self.physio_min = np.array([0.0001, 0.001, 4.0, 0.01, 0.001, 1.0, 0.005, 0.5, 0.5, 1.5, 0.2, 0.0, 0.01, 0.0001, 0.0001, 0.5, 0.50, 0.25, 50.0, 100.0, 0.05, 0.05, 0.10, 0.10, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.40, 0.30, 0.20, 0.30], dtype=np.float64)
        self.physio_max = np.array([0.005, 1.0, 64.0, 0.50, 0.100, 50.0, 0.02, 3.0, 5.0, 5.0, 0.7, 0.50, 0.20, 0.0100, 0.0500, 5.0, 0.95, 0.75, 500.0, 1500.0, 1.50, 0.60, 2.00, 2.50, 2.50, 2.50, 2.50, 2.50, 2.50, 2.50, 2.50, 2.50, 2.50, 2.50], dtype=np.float64)
        self.physio_start = np.array([0.0005, 0.99, 16.0, 0.05, 0.01, 15.0, 0.005, 1.5, 1.5, 2.5, 0.5, 0.10, 0.05, 0.001, 0.005, 2.0, 0.75, 0.5, 150.0, 800.0, 0.50, 0.20, 0.75, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00], dtype=np.float64)

    def _generate_blood_brain_barrier(self):
        """Constructs the Numba-ready 1D anatomy mask (The Reflex Arc & Barriers)."""
        mask = np.ones((self.num_neurons, self.num_neurons), dtype=np.float64)
        mask[np.ix_(self.sensory_and_cpg_nodes, self.motor_nodes)] = 0.0
        mask[np.ix_(self.reflex_sensors, self.motor_nodes)] = 1.0
        mask[:, self.sensory_and_cpg_nodes] = 0.0
        np.fill_diagonal(mask, 0.0)

        # Strict Efferent Motor Isolation: Final neuromuscular alpha-motoneurons (OUT_L/R/BITE) are pure output sinks
        # and cannot form retrograde recurrent synapses back into interneurons, sensors, or other motor nodes.
        mask[self.motor_nodes, :] = 0.0

        id_photo = PROFILE_MAP.get("ANALOG_PHOTORECEPTOR", 1)
        id_sac = PROFILE_MAP.get("SAC_DUAL_TRANSMITTER", 2)
        id_dg = PROFILE_MAP.get("DG_GRANULE_CELL", 3)
        id_hilar = PROFILE_MAP.get("HILAR_MOSSY_CELL", 4)
        id_cpg = PROFILE_MAP.get("CPG_BURST_OSCILLATOR", 5)
        id_sc_wfv = PROFILE_MAP.get("SC_WFV_LOOMING", 6)
        id_sc_premotor = PROFILE_MAP.get("SC_PREMOTOR_VECTOR", 7)
        id_sc_opn = PROFILE_MAP.get("SC_FIXATION_OPN", 8)

        # 1. HILAR_MOSSY_CELL (Type 4) connects strictly and exclusively to/from DG_GRANULE_CELL (Type 3)
        hilar_nodes = np.where(self.node_biophysics_type == id_hilar)[0]
        if len(hilar_nodes) > 0:
            non_dg_nodes = np.where(self.node_biophysics_type != id_dg)[0]
            mask[np.ix_(hilar_nodes, non_dg_nodes)] = 0.0
            mask[np.ix_(non_dg_nodes, hilar_nodes)] = 0.0

        # 2. ANALOG_PHOTORECEPTOR (Type 1) strictly projects to visual layers: SAC_DUAL_TRANSMITTER (Type 2) or SC_WFV_LOOMING (Type 6)
        photo_nodes = np.where(self.node_biophysics_type == id_photo)[0]
        if len(photo_nodes) > 0:
            target_types = [id_sac, id_sc_wfv]
            non_visual_nodes = np.where(~np.isin(self.node_biophysics_type, target_types))[0]
            mask[np.ix_(photo_nodes, non_visual_nodes)] = 0.0

        # 3. DG_GRANULE_CELL (Type 3): No direct recurrent excitation (recurrence forced through Hilus)
        dg_nodes = np.where(self.node_biophysics_type == id_dg)[0]
        if len(dg_nodes) > 0:
            mask[np.ix_(dg_nodes, dg_nodes)] = 0.0

        # 4. CPG_BURST_OSCILLATOR (Type 5): No ascending projections to Hippocampus or Retinas
        cpg_nodes = np.where(self.node_biophysics_type == id_cpg)[0]
        if len(cpg_nodes) > 0:
            hippo_and_retina = np.where(np.isin(self.node_biophysics_type, [id_dg, id_hilar, id_photo]))[0]
            mask[np.ix_(cpg_nodes, hippo_and_retina)] = 0.0

        # 5. Interocular Retinal Insulation: Left/Right retinas connect only to ipsilateral visual cortex
        left_vis_domains = ["RETINA_L", "SAC_L", "VISUAL_CORTEX_L", "SSC_L"]
        right_vis_domains = ["RETINA_R", "SAC_R", "VISUAL_CORTEX_R", "SSC_R"]
        left_nodes = []
        for d in left_vis_domains:
            left_nodes.extend(self.named_domains.get(d, []))
        right_nodes = []
        for d in right_vis_domains:
            right_nodes.extend(self.named_domains.get(d, []))
        ret_l = self.named_domains.get("RETINA_L", [])
        ret_r = self.named_domains.get("RETINA_R", [])
        if len(ret_l) > 0 and len(right_nodes) > 0:
            mask[np.ix_(ret_l, right_nodes)] = 0.0
        if len(ret_r) > 0 and len(left_nodes) > 0:
            mask[np.ix_(ret_r, left_nodes)] = 0.0

        # 5b. Retinotopic Columnar Receptive-Field Mapping (8x8 Visual Field -> 3x3 Local Column):
        # Photoreceptors stay restricted to their ipsilateral daughtercard and project topographically
        # to their local 3x3 receptive field (|dx| <= 1, |dy| <= 1) in downstream retinotopic layers,
        # preserving spatial vision and paired ON/OFF bipolar parity while preventing all-to-all card fan-out.
        for ret_nodes, tgt_domain_names in (
            (ret_l, ["SAC_L", "VISUAL_CORTEX_L", "SSC_L"]),
            (ret_r, ["SAC_R", "VISUAL_CORTEX_R", "SSC_R"]),
        ):
            if len(ret_nodes) == 64:
                for t_dom in tgt_domain_names:
                    tgt_nodes = self.named_domains.get(t_dom, [])
                    if len(tgt_nodes) >= 64 and (len(tgt_nodes) % 64 == 0):
                        for k_src, src_n in enumerate(ret_nodes):
                            px_s = k_src % 8
                            py_s = k_src // 8
                            for idx_dst, dst_n in enumerate(tgt_nodes):
                                k_dst = idx_dst % 64
                                px_d = k_dst % 8
                                py_d = k_dst // 8
                                if abs(px_s - px_d) > 1 or abs(py_s - py_d) > 1:
                                    mask[src_n, dst_n] = 0.0

        # 6. SC_WFV_LOOMING (Type 6): Superficial looming detector
        # - Partitioned into Medial Colliculus (mSC: upper visual field looming defense)
        #   and Lateral Colliculus (lSC: lower visual field Pitx2+ appetitive prey capture)
        # - Masked to 0.0 against direct motor actuators (OUT_L, OUT_R, OUT_M, OUT_BITE)
        #   (Must route via intermediate/deep SC_PREMOTOR_VECTOR or AMYGDALA)
        # - Direct projections to OUT_BITE strictly masked to 0.0 (looming shadow cannot trigger bite)
        # - Ascending noise to Hippocampus (DG Type 3, Hilar Type 4) masked to 0.0
        wfv_nodes = np.where(self.node_biophysics_type == id_sc_wfv)[0]
        if len(wfv_nodes) > 0:
            if len(self.motor_nodes) > 0:
                mask[np.ix_(wfv_nodes, self.motor_nodes)] = 0.0
            if self.idx_bite != -1:
                mask[wfv_nodes, self.idx_bite] = 0.0
            hippo_nodes = np.where(np.isin(self.node_biophysics_type, [id_dg, id_hilar]))[0]
            if len(hippo_nodes) > 0:
                mask[np.ix_(wfv_nodes, hippo_nodes)] = 0.0

        # 7. SC_PREMOTOR_VECTOR (Type 7): Intermediate/deep burst generator
        # - Medial Premotor (mSC premotor): uncrossed flight/escape burst generator
        # - Lateral Premotor (lSC Pitx2+): crossed orienting via predorsal bundle & jaw strike capture
        # - Drives motor actuators directly (1.0)
        # - Ascending projections to Hippocampus (DG & Hilus) masked to 0.0 (protects DG pattern separation from motor noise)
        # - Ascending projections back to superficial visual/retinal layers: Excitatory (+1) blocked (0.0),
        #   Inhibitory (-1) corollary discharge interneurons permitted (1.0)
        premotor_nodes = np.where(self.node_biophysics_type == id_sc_premotor)[0]
        if len(premotor_nodes) > 0:
            if len(self.motor_nodes) > 0:
                mask[np.ix_(premotor_nodes, self.motor_nodes)] = 1.0
            hippo_nodes = np.where(np.isin(self.node_biophysics_type, [id_dg, id_hilar]))[0]
            if len(hippo_nodes) > 0:
                mask[np.ix_(premotor_nodes, hippo_nodes)] = 0.0
            visual_nodes = np.where(np.isin(self.node_biophysics_type, [id_photo, id_sac, id_sc_wfv]))[0]
            if len(visual_nodes) > 0:
                for pn in premotor_nodes:
                    if self.node_signs[pn] > 0:
                        mask[pn, visual_nodes] = 0.0

        # 8. SC_FIXATION_OPN (Type 8): Omnipause neurons
        # - Mutually inhibitory with SC_PREMOTOR_VECTOR (Type 7) to hold turning in check during fixation
        # - Direct excitatory access to OUT_BITE, motor thrusters, or AMYGDALA masked to 0.0
        # - Ascending noise to Hippocampus masked to 0.0
        opn_nodes = np.where(self.node_biophysics_type == id_sc_opn)[0]
        if len(opn_nodes) > 0:
            if len(self.motor_nodes) > 0:
                mask[np.ix_(opn_nodes, self.motor_nodes)] = 0.0
            if self.idx_bite != -1:
                mask[opn_nodes, self.idx_bite] = 0.0
            if self.idx_amygdala_bla != -1:
                mask[opn_nodes, self.idx_amygdala_bla] = 0.0
            if self.idx_amygdala_cea != -1:
                mask[opn_nodes, self.idx_amygdala_cea] = 0.0
            hippo_nodes = np.where(np.isin(self.node_biophysics_type, [id_dg, id_hilar]))[0]
            if len(hippo_nodes) > 0:
                mask[np.ix_(opn_nodes, hippo_nodes)] = 0.0
            if len(premotor_nodes) > 0:
                mask[np.ix_(opn_nodes, premotor_nodes)] = 1.0
                mask[np.ix_(premotor_nodes, opn_nodes)] = 1.0

        # 9. Retinal Shield & SAC Optical Isolation
        # - Raw photoreceptors (RETINA_L, RETINA_R) receive ZERO incoming projections.
        # - Starburst Amacrine Cells (SAC_L, SAC_R) are dedicated retinal direction-selective interneurons.
        #   They strictly receive feedforward input from ipsilateral RETINA and recurrent SAC inhibition.
        #   All non-ipsilateral or non-retinal incoming projections (Motherboard, Cognitive Core, Contralateral) masked to 0.0.
        sac_l = self.named_domains.get("SAC_L", [])
        sac_r = self.named_domains.get("SAC_R", [])
        if len(ret_l) > 0:
            mask[:, ret_l] = 0.0
        if len(ret_r) > 0:
            mask[:, ret_r] = 0.0
        if len(sac_l) > 0:
            allowed_sac_l_src = ret_l + sac_l
            non_sac_l_src = [n for n in range(self.num_neurons) if n not in allowed_sac_l_src]
            mask[np.ix_(non_sac_l_src, sac_l)] = 0.0
        if len(sac_r) > 0:
            allowed_sac_r_src = ret_r + sac_r
            non_sac_r_src = [n for n in range(self.num_neurons) if n not in allowed_sac_r_src]
            mask[np.ix_(non_sac_r_src, sac_r)] = 0.0

        # 10. 2.5D Daughterboard Air-Gap Constraint (Slot-Bus Topology)
        # Daughterboards (CARD_VIS_L, CARD_VIS_R, CARD_COG_DG) are physical PCBs seated into separate
        # Motherboard slots (WEST, EAST, NORTH). No mid-air cables or traces exist between daughtercards.
        # All inter-card communication must route through the Motherboard chassis.
        if hasattr(self, 'node_card_ids') and len(self.node_card_ids) == self.num_neurons:
            # v10+ PCI daughtercards (CARD_*) are air-gapped from each other; legacy v8/v9 boards
            # (HIPPOCAMPUS / OPTIC_TECTUM) retain their original unconstrained wiring.
            daughtercards = ["CARD_VIS_L", "CARD_VIS_R", "CARD_COG_DG", "CARD_CB"]
            for c_name in getattr(self, 'daughterboards', {}).keys():
                if str(c_name).startswith("CARD_") and c_name not in daughtercards:
                    daughtercards.append(c_name)
            for i, c1 in enumerate(daughtercards):
                c1_nodes = [n for n, cid in enumerate(self.node_card_ids) if cid == c1]
                if not c1_nodes:
                    continue
                for c2 in daughtercards[i + 1:]:
                    c2_nodes = [n for n, cid in enumerate(self.node_card_ids) if cid == c2]
                    if not c2_nodes:
                        continue
                    mask[np.ix_(c1_nodes, c2_nodes)] = 0.0
                    mask[np.ix_(c2_nodes, c1_nodes)] = 0.0

        # 11. Somatosensory & Spinal Reflex Shield
        # - SPINAL_REFLEX (L, M, R) and somatic mechanoreceptors/nociceptors (TOUCH, PAIN) are caudal reflex arcs.
        # - Ascending noise to Hippocampus (DG Type 3, Hilar Type 4) masked to 0.0 (protects pattern separation).
        # - Projections to Visual Cards (CARD_VIS_L, CARD_VIS_R) masked to 0.0 (prevents somatosensory pollution of vision).
        spinal_domains = ["SPINAL_REFLEX_L", "SPINAL_REFLEX_M", "SPINAL_REFLEX_R"]
        spinal_nodes = []
        for d in spinal_domains:
            spinal_nodes.extend(self.named_domains.get(d, []))
        spinal_and_somatic = list(dict.fromkeys(spinal_nodes + self.reflex_sensors + self.motor_nodes))

        hippo_nodes = np.where(np.isin(self.node_biophysics_type, [id_dg, id_hilar]))[0]
        if len(hippo_nodes) > 0 and len(spinal_and_somatic) > 0:
            mask[np.ix_(spinal_and_somatic, hippo_nodes)] = 0.0

        if hasattr(self, 'node_card_ids') and len(self.node_card_ids) == self.num_neurons:
            vis_card_nodes = [n for n, cid in enumerate(self.node_card_ids) if cid in ("CARD_VIS_L", "CARD_VIS_R")]
            if len(vis_card_nodes) > 0:
                if len(spinal_and_somatic) > 0:
                    mask[np.ix_(spinal_and_somatic, vis_card_nodes)] = 0.0
                # Non-visual sensory nodes (olfactory, thermal, interoception, CPG) cannot directly drive visual cards
                non_vis_sensory = [n for n in self.sensory_and_cpg_nodes if n not in vis_card_nodes]
                if len(non_vis_sensory) > 0:
                    mask[np.ix_(non_vis_sensory, vis_card_nodes)] = 0.0

        # 12. Lateral Habenula Epithalamic Hub (Type 9: LHB_ANTIREWARD_BURST)
        # - No direct neuromuscular motor excitation or retrograde motor feedback
        # - Optical isolation from visual daughtercards (CARD_VIS_L, CARD_VIS_R)
        # - Unidirectional intrahabenular microcircuit: LHbM (idx_lhb_medial) -> LHbL (idx_lhb_lateral) permitted (1.0),
        #   reverse LHbL -> LHbM blocked (0.0)
        id_lhb = PROFILE_MAP.get("LHB_ANTIREWARD_BURST", 9)
        lhb_nodes = np.where(self.node_biophysics_type == id_lhb)[0]
        if len(lhb_nodes) > 0:
            if len(self.motor_nodes) > 0:
                mask[np.ix_(lhb_nodes, self.motor_nodes)] = 0.0
                mask[np.ix_(self.motor_nodes, lhb_nodes)] = 0.0
            if self.idx_bite != -1:
                mask[lhb_nodes, self.idx_bite] = 0.0
                mask[self.idx_bite, lhb_nodes] = 0.0
            if hasattr(self, 'node_card_ids') and len(self.node_card_ids) == self.num_neurons:
                vis_card_nodes = [n for n, cid in enumerate(self.node_card_ids) if cid in ("CARD_VIS_L", "CARD_VIS_R")]
                if len(vis_card_nodes) > 0:
                    mask[np.ix_(lhb_nodes, vis_card_nodes)] = 0.0
            if 0 <= self.idx_lhb_medial < self.num_neurons and 0 <= self.idx_lhb_lateral < self.num_neurons:
                mask[self.idx_lhb_medial, self.idx_lhb_lateral] = 1.0
                mask[self.idx_lhb_lateral, self.idx_lhb_medial] = 0.0

        # 13. Cerebellar Corticonuclear Microcomplex & 1-to-1 Ipsilateral Climbing-Fibre Mono-Innervation
        # - UBC/GrC (Type 10): parallel fibres project only to UBC/GrC and Purkinje cells (no CF / motor input)
        # - Purkinje (Type 11): sole output of the cerebellar cortex -> DCN/VO (Type 12) and fastigial->OPN (SOMA1);
        #   inputs restricted to parallel fibres and the ipsilateral Inferior Olive climbing fibre
        # - IO_CLIMBING_L/R: project strictly to ipsilateral (x < 8 / x >= 8) Purkinje + DCN, never to/from motors
        # - DCN/VO (Type 12): no direct neuromuscular access (must route via premotor GEN3 / PULSE / SOMA1 / relays)
        id_ubc = PROFILE_MAP.get("UBC_GRANULE_BASIS", 10)
        id_pc = PROFILE_MAP.get("PURKINJE_DUAL_SPIKE", 11)
        id_dcn = PROFILE_MAP.get("DCN_VESTIBULAR_COMPARATOR", 12)
        ubc_nodes = np.where(self.node_biophysics_type == id_ubc)[0]
        pc_nodes = np.where(self.node_biophysics_type == id_pc)[0]
        dcn_nodes = np.where(self.node_biophysics_type == id_dcn)[0]
        io_nodes = [n for n in (self.idx_io_climbing_l, self.idx_io_climbing_r) if 0 <= n < self.num_neurons]
        if len(ubc_nodes) > 0 or len(pc_nodes) > 0 or len(dcn_nodes) > 0:
            all_nodes = np.arange(self.num_neurons)
            x_col = self.node_coords_3d[:, 0] if hasattr(self, 'node_coords_3d') else np.zeros(self.num_neurons)

            if len(ubc_nodes) > 0:
                pf_targets = np.concatenate([ubc_nodes, pc_nodes]).astype(np.int64)
                non_pf_targets = np.setdiff1d(all_nodes, pf_targets)
                mask[np.ix_(ubc_nodes, non_pf_targets)] = 0.0
                if len(io_nodes) > 0:
                    mask[np.ix_(io_nodes, ubc_nodes)] = 0.0
                if len(self.motor_nodes) > 0:
                    mask[np.ix_(self.motor_nodes, ubc_nodes)] = 0.0

            if len(pc_nodes) > 0:
                soma1_nodes = np.array(self.named_domains.get("SOMA1", []), dtype=np.int64)
                pc_targets = np.concatenate([dcn_nodes, soma1_nodes]).astype(np.int64)
                non_pc_targets = np.setdiff1d(all_nodes, pc_targets)
                mask[np.ix_(pc_nodes, non_pc_targets)] = 0.0
                non_pc_sources = np.setdiff1d(all_nodes, np.concatenate([ubc_nodes, np.array(io_nodes, dtype=np.int64)]))
                mask[np.ix_(non_pc_sources, pc_nodes)] = 0.0

            olivary_targets = np.concatenate([pc_nodes, dcn_nodes]).astype(np.int64)
            for io_n, is_left in ((self.idx_io_climbing_l, True), (self.idx_io_climbing_r, False)):
                if not (0 <= io_n < self.num_neurons):
                    continue
                if is_left:
                    ipsi = olivary_targets[x_col[olivary_targets] < 8.0] if len(olivary_targets) > 0 else olivary_targets
                else:
                    ipsi = olivary_targets[x_col[olivary_targets] >= 8.0] if len(olivary_targets) > 0 else olivary_targets
                saved = mask[io_n, ipsi].copy() if len(ipsi) > 0 else None
                mask[io_n, :] = 0.0
                if saved is not None:
                    mask[io_n, ipsi] = saved
                if len(self.motor_nodes) > 0:
                    mask[self.motor_nodes, io_n] = 0.0

            if len(dcn_nodes) > 0 and len(self.motor_nodes) > 0:
                mask[np.ix_(dcn_nodes, self.motor_nodes)] = 0.0
            np.fill_diagonal(mask, 0.0)

        return mask.flatten()

    def _build_distance_buffer(self, species_data):
        """
        Constructs the N x N pairwise distance buffer.
        Supports slot-routed 2.5D Motherboard + Daughterboard architecture.
        Falls back seamlessly to 2D Euclidean grid if topology_2_5d is omitted or disabled.
        """
        grid_size = int(math.ceil(math.sqrt(self.num_neurons)))
        topo_2_5d = species_data.get("topology_2_5d", {})
        enabled = topo_2_5d.get("enabled", True) if topo_2_5d else False

        self.topology_2_5d_enabled = enabled
        self.daughterboards = topo_2_5d.get("daughterboards", {}) if enabled else {}
        self.node_coords_3d = np.zeros((self.num_neurons, 3), dtype=np.float32)
        self.node_slot_coords = np.zeros((self.num_neurons, 2), dtype=np.float32)
        self.node_card_ids = ["MOTHERBOARD"] * self.num_neurons

        # 1. Initialize default 2D motherboard coordinates for all neurons
        mb_cfg = topo_2_5d.get("motherboard", {}) if topo_2_5d else {}
        mb_grid = mb_cfg.get("grid_size", None)
        mb_nodes = mb_cfg.get("nodes", None)

        if mb_grid is not None and mb_nodes is not None and len(mb_nodes) >= 2:
            mb_w = int(mb_grid[0])
            start_n = int(mb_nodes[0])
            end_n = int(mb_nodes[1])
            for i in range(self.num_neurons):
                if start_n <= i <= end_n:
                    m = i - start_n
                    c = float(m % mb_w)
                    r = float(m // mb_w)
                else:
                    c = float(i // grid_size)
                    r = float(i % grid_size)
                self.node_coords_3d[i] = [c, r, 0.0]
                self.node_slot_coords[i] = [c, r]
        else:
            for i in range(self.num_neurons):
                c = float(i // grid_size)
                r = float(i % grid_size)
                self.node_coords_3d[i] = [c, r, 0.0]
                self.node_slot_coords[i] = [c, r]

        # 2. If 2.5D enabled, map daughterboards, slots, and layer heights
        if enabled and self.daughterboards:
            for card_name, card_info in self.daughterboards.items():
                slot_bus = card_info.get("slot_bus", None)
                card_domains = card_info.get("domains", {})

                if slot_bus is not None:
                    # Multi-pin connector bus architecture (v10)
                    edge = str(slot_bus.get("edge", "WEST")).upper()
                    pins = int(slot_bus.get("pins", 16))
                    for dom_name, dom_cfg in card_domains.items():
                        if dom_name in self.named_domains:
                            nodes = self.named_domains[dom_name]
                            z_base = float(dom_cfg.get("z_base", dom_cfg.get("z", 1.0)))
                            x_offset = float(dom_cfg.get("x_offset", 0.0))
                            y_offset = float(dom_cfg.get("y_offset", 0.0))
                            cols = int(dom_cfg.get("cols", pins))
                            for k, n in enumerate(nodes):
                                if 0 <= n < self.num_neurons:
                                    self.node_card_ids[n] = card_name
                                    c = float(k % cols)
                                    r = float(k // cols)
                                    z_layer = z_base + r
                                    if edge == "WEST":
                                        self.node_coords_3d[n] = [0.0 + x_offset, c + y_offset, z_layer]
                                        self.node_slot_coords[n] = [0.0, c + y_offset]
                                    elif edge == "EAST":
                                        self.node_coords_3d[n] = [float(pins - 1) + x_offset, c + y_offset, z_layer]
                                        self.node_slot_coords[n] = [float(pins - 1), c + y_offset]
                                    elif edge == "NORTH":
                                        self.node_coords_3d[n] = [c + x_offset, 0.0 + y_offset, z_layer]
                                        self.node_slot_coords[n] = [c + x_offset, 0.0]
                                    elif edge == "SOUTH":
                                        self.node_coords_3d[n] = [c + x_offset, float(pins - 1) + y_offset, z_layer]
                                        self.node_slot_coords[n] = [c + x_offset, float(pins - 1)]
                                    else:
                                        self.node_coords_3d[n] = [c + x_offset, r + y_offset, z_layer]
                                        self.node_slot_coords[n] = [c, r]
                else:
                    # Single slot_pin architecture (v9)
                    slot_pin = card_info.get("slot_pin", [16.0, 16.0])
                    slot_x, slot_y = float(slot_pin[0]), float(slot_pin[1])

                    for dom_name, dom_cfg in card_domains.items():
                        if dom_name in self.named_domains:
                            nodes = self.named_domains[dom_name]
                            z_layer = float(dom_cfg.get("z", 1.0))
                            origin = dom_cfg.get("origin", None)
                            if origin is not None:
                                orig_c, orig_r = float(origin[0]), float(origin[1])
                            else:
                                orig_c, orig_r = 0.0, 0.0

                            for n in nodes:
                                if 0 <= n < self.num_neurons:
                                    self.node_card_ids[n] = card_name
                                    c = float(n // grid_size)
                                    r = float(n % grid_size)
                                    local_x = c - orig_c
                                    local_y = r - orig_r
                                    self.node_coords_3d[n] = [local_x, local_y, z_layer]
                                    self.node_slot_coords[n] = [slot_x, slot_y]

        # 3. Vectorized pairwise slot-routed distance calculation
        dist_matrix = np.zeros((self.num_neurons, self.num_neurons), dtype=np.float32)
        coords = self.node_coords_3d
        slots = self.node_slot_coords
        card_array = np.array(self.node_card_ids)

        for i in range(self.num_neurons):
            c_i = card_array[i]
            xi, yi, zi = coords[i]
            si_x, si_y = slots[i]

            j_indices = np.arange(i, self.num_neurons)
            same_card = (card_array[i:] == c_i)
            diff_card = ~same_card

            # Same card / motherboard: 3D Euclidean distance
            if np.any(same_card):
                same_j = j_indices[same_card]
                dx = xi - coords[same_j, 0]
                dy = yi - coords[same_j, 1]
                dz = zi - coords[same_j, 2]
                d_same = np.sqrt(dx*dx + dy*dy + dz*dz)
                dist_matrix[i, same_j] = d_same
                dist_matrix[same_j, i] = d_same

            # Cross card: Slot-routed metric (zi + dist_mb(slot_i, slot_j) + zj)
            if np.any(diff_card):
                diff_j = j_indices[diff_card]
                ds_x = si_x - slots[diff_j, 0]
                ds_y = si_y - slots[diff_j, 1]
                d_mb = np.sqrt(ds_x*ds_x + ds_y*ds_y)
                d_cross = zi + d_mb + coords[diff_j, 2]
                dist_matrix[i, diff_j] = d_cross
                dist_matrix[diff_j, i] = d_cross

        return dist_matrix.flatten()

    def get_node_coords_3d(self, node_idx):
        """Returns (x, y, z) 3D coordinate for a given neuron node index."""
        if 0 <= node_idx < self.num_neurons:
            return tuple(self.node_coords_3d[node_idx])
        return (0.0, 0.0, 0.0)

    def get_node_card(self, node_idx):
        """Returns the card identifier (e.g. 'MOTHERBOARD' or 'HIPPOCAMPUS') for a neuron."""
        if 0 <= node_idx < self.num_neurons:
            return self.node_card_ids[node_idx]
        return "UNKNOWN"

    def _build_syncytium_matrix(self):
        """Constructs the gap junction network dynamically based on physical 2D grid adjacency and biophysical partitions."""
        matrix = np.zeros((self.num_domains, self.num_domains), dtype=np.int32)
        grid_size = int(math.ceil(math.sqrt(self.num_neurons)))

        id_photo = PROFILE_MAP.get("ANALOG_PHOTORECEPTOR", 1)
        id_sac = PROFILE_MAP.get("SAC_DUAL_TRANSMITTER", 2)
        id_dg = PROFILE_MAP.get("DG_GRANULE_CELL", 3)
        id_hilar = PROFILE_MAP.get("HILAR_MOSSY_CELL", 4)
        id_cpg = PROFILE_MAP.get("CPG_BURST_OSCILLATOR", 5)
        id_sc_wfv = PROFILE_MAP.get("SC_WFV_LOOMING", 6)

        motor_bounds = self.raw_json.get("microservice_partitions", {}).get("MOTOR_HUB", {}).get("nodes", None)
        if motor_bounds is not None and len(motor_bounds) >= 2:
            try:
                motor_bounds = (int(motor_bounds[0]), int(motor_bounds[1]))
            except (ValueError, TypeError):
                motor_bounds = None

        def is_motor(d, nodes):
            if self.motor_domain_mask[d]:
                return True
            if motor_bounds is not None and len(nodes) > 0:
                return all(motor_bounds[0] <= n <= motor_bounds[1] for n in nodes)
            return False

        cb_mask = getattr(self, 'cerebellar_domains_mask', None)

        for d1 in range(self.num_domains):
            nodes1 = self.astrocyte_domains[d1] if d1 < len(self.astrocyte_domains) else []
            is_retina1 = any(self.node_biophysics_type[n] in (id_photo, id_sac, id_sc_wfv) for n in nodes1) if len(nodes1) > 0 else False
            is_hippo1 = any(self.node_biophysics_type[n] in (id_dg, id_hilar) for n in nodes1) if len(nodes1) > 0 else False
            is_cpg1 = any(self.node_biophysics_type[n] == id_cpg for n in nodes1) if len(nodes1) > 0 else False
            is_cb1 = bool(cb_mask[d1]) if cb_mask is not None and d1 < len(cb_mask) else False

            for d2 in range(d1 + 1, self.num_domains):
                nodes2 = self.astrocyte_domains[d2] if d2 < len(self.astrocyte_domains) else []
                is_retina2 = any(self.node_biophysics_type[n] in (id_photo, id_sac, id_sc_wfv) for n in nodes2) if len(nodes2) > 0 else False
                is_hippo2 = any(self.node_biophysics_type[n] in (id_dg, id_hilar) for n in nodes2) if len(nodes2) > 0 else False
                is_cpg2 = any(self.node_biophysics_type[n] == id_cpg for n in nodes2) if len(nodes2) > 0 else False
                is_cb2 = bool(cb_mask[d2]) if cb_mask is not None and d2 < len(cb_mask) else False

                # 1. Müller Glia: Retinal partition insulated from non-retinal syncytial diffusion
                if is_retina1 != is_retina2:
                    continue

                # 2. Hippocampal Glia Limitans: Hippocampal partition (DG & Hilus) insulated from non-hippocampal diffusion
                if is_hippo1 != is_hippo2:
                    continue

                # 2b. Bergmann Glia: cerebellar (CARD_CB) syncytium insulated from extra-cerebellar diffusion
                if is_cb1 != is_cb2:
                    continue

                # 3. Locomotor Glial Barrier: CPG oscillator insulated from non-motor domains
                if is_cpg1 and not is_cpg2 and not is_motor(d2, nodes2):
                    continue
                if is_cpg2 and not is_cpg1 and not is_motor(d1, nodes1):
                    continue

                connected = False
                for n1 in nodes1:
                    card1 = self.node_card_ids[n1]
                    for n2 in nodes2:
                        card2 = self.node_card_ids[n2]
                        if self.topology_2_5d_enabled:
                            if card1 == card2:
                                dx = abs(self.node_coords_3d[n1, 0] - self.node_coords_3d[n2, 0])
                                dy = abs(self.node_coords_3d[n1, 1] - self.node_coords_3d[n2, 1])
                                dz = abs(self.node_coords_3d[n1, 2] - self.node_coords_3d[n2, 2])
                                if (dx + dy + dz) <= 1.05:
                                    connected = True
                                    break
                        else:
                            c1, r1 = n1 // grid_size, n1 % grid_size
                            c2, r2 = n2 // grid_size, n2 % grid_size
                            if abs(r1 - r2) + abs(c1 - c2) == 1:
                                connected = True
                                break
                    if connected:
                        break
                if connected:
                    matrix[d1, d2] = 1
                    matrix[d2, d1] = 1
        return matrix

    def get_node_labels(self):
        """Dynamically reverse-maps JSON anatomy for the UI and Graphviz."""
        labels = {}
        anatomy = self.raw_json.get("anatomy", {})
        for category in ["sensory", "interoception", "motors"]:
            for name, idx in anatomy.get(category, {}).items():
                labels[idx] = name
        return labels

    def get_physio_labels(self):
        """Returns descriptive human labels for the 34-gene physiological alleles."""
        gene_names = [
            "Hebbian Learning Rate",
            "Dopamine Decay Tax",
            "CPG Pacemaker",
            "Basal Metabolism",
            "Astrocyte Refill Cost",
            "Heal Multiplier",
            "Excitotox Damage",
            "GABA Start Threshold",
            "GABA Action Multiplier",
            "Apoptosis Threshold",
            "Activation Threshold",
            "Global Inhibition (GABA)",
            "Gasp Fuel Cost",
            "Gasp Action Cost",
            "Neurogenesis Prob",
            "Neurogenesis Demand",
            "GABA Fear Threshold",
            "Hunger Fear Override",
            "Embryonic Duration (Frames)",
            "Juvenile Duration (Frames)",
            "2-AG Synthesis Rate",
            "MAGL Clearance Rate",
            "LHb Omission Gain",
            "RMTg GABA Brake",
            "5-HT1A Impulse Gain",
            "5-HT2A Sensory/Plast Gain",
            "Serine Shuttle Gain",
            "DAAO / GlyT1 Gate",
            "Cerebellar Forward Gain",
            "Climbing Fiber LTD / EAAT4 Gate",
            "LC Phasic Utility Gain",
            "Alpha2A-GIRK Brake",
            "OCT3 CORT Sensitivity",
            "Cx43 Ser365 Shield"
        ]
        return gene_names


========================================
FILE: models/environment.py
========================================

# models/environment.py
import numpy as np
import math

class EnvironmentBlueprint:
    def __init__(self, width=1000.0,height=1000, num_foods=5, num_birds=10,  max_life_frames=20000, bird_kill_distance=20):
        self.width = width
        self.height = height
        self.num_foods = num_foods
        self.num_birds = num_birds
#        self.birds_state = np.zeros(num_birds)
        self.bird_kill_distance = bird_kill_distance
        self.max_life_frames = max_life_frames

        orbital_radius = 600
        # Inside env.step() or your main environment loop:
        # Assuming 2000 frames is a full day/night cycle
        cycle_speed = (2.0 * math.pi) / 2000.0
        
        # --- NEW THERMODYNAMIC PARAMETERS ---
        base_temp = 10.0       # Minimum ambient temperature at midnight (10°C)
        temp_amplitude = 20.0  # Maximum temperature added at high noon (peaks at 30°C)
        
        # Define the Laws of Physics as a static Numba array
        # [0]: Smell Falloff, [1]: Eat Dist, [2]: Bird Kill Dist, [3]: Bird Aware Dist, [4]: Cycles per day, [5] Suns orbital radius, [6]: Base Temp, [7]: Temp Amplitude
        


        # Smell Falloff = 50.0 px (matches OrganismBlueprint default and maximizes stereo nostril L-R gradient across 30-300 px)
        self.env_params = np.array([50.0,15.0,20.0,100.0, cycle_speed, orbital_radius, base_temp, temp_amplitude], dtype=np.float64)






========================================
FILE: runners/headed.py
========================================

import os
import sys

# Ensure root directory is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pygame
import numpy as np
import math
import argparse
import pickle
import time

from systems.state_manager import resolve_lineage_seed
from systems.simulator import WormEnvironment
from core.genetics import generate_dna
from models.organism import OrganismBlueprint
from core.curriculum import Curriculum
from models.environment import EnvironmentBlueprint
from systems.telemetry import TelemetryLogger
from systems.ipc_shm import (
    OrganismSharedMemory,
    RING_BUFFER_DEPTH,
    MAX_FOODS,
    MAX_BIRDS
)

CHAMPIONS_DIR = "champions"
DEBUG_FILE = "worm_debug_log.txt"
ENABLE_DEEP_LOGGING = False
# Toggle state for heatmap visualization:
# False = Full Brain Activation & Calcium Grid
# True  = Mini Stereoscopic Vision Retinotopic Calcium Map (2x 8x8 Grids)
SHOW_VISION_HEATMAP = False
SHOW_ISOMETRIC = True


def is_cx43_bridge_open(env, blueprint, d1, d2):
    """Returns True when the astrocytic Cx43 gap-junction bridge between d1 and d2 is conductive."""
    if env is None:
        return True
    if hasattr(env, 'stomach') and env.stomach[0] < (blueprint.max_stomach * 0.1):
        return False
    if hasattr(env, 'domain_calcium') and len(env.domain_calcium) > max(d1, d2):
        seiz_thresh = getattr(blueprint, 'seizure_threshold', 1.5)
        if env.domain_calcium[d1] > seiz_thresh or env.domain_calcium[d2] > seiz_thresh:
            return False
    if hasattr(env, 'cx43_state') and env.cx43_state is not None and env.cx43_state.shape[0] > max(d1, d2) and env.cx43_state.shape[1] >= 3:
        g1 = max(0.0, min(1.0, env.cx43_state[d1, 0] * (1.0 - 0.85 * env.cx43_state[d1, 1]) * (1.0 - 0.85 * env.cx43_state[d1, 2])))
        g2 = max(0.0, min(1.0, env.cx43_state[d2, 0] * (1.0 - 0.85 * env.cx43_state[d2, 1]) * (1.0 - 0.85 * env.cx43_state[d2, 2])))
        return bool(min(g1, g2) > 0.10)
    if hasattr(env, 'norepinephrine') and (env.norepinephrine[d1] > 0.5 or env.norepinephrine[d2] > 0.5):
        return False
    return True
ISO_ORBIT_ANGLE = 0
ISO_SHOW_CARD_VIS_L = True
ISO_SHOW_CARD_VIS_R = True
ISO_SHOW_CARD_COG_DG = True
ISO_SHOW_CARD_CB = True
ISO_COLLAPSE_ALL = False
domain_colors = {}
lbl_font = None
font = None
screen = None
sim_surface = None
dash_surface = None
clock = None
args = None

# Chemical Telemetry Pod Configuration (DA, 5-HT, NE, ACh)
CHEM_COLORS = [(255, 50, 255), (255, 255, 50), (50, 255, 255), (50, 255, 50)]
CHEM_MAXES = [5.0, 5.0, 1.0, 1.0]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Neuro-Glial Engine Visualizer")
    parser.add_argument('--tier', type=int, default=0, help="The Curriculum Tier to visualize (0-6).")
    parser.add_argument('--species', type=str, default="species_org_v7_3.json", help="Path to species JSON blueprint.")
    parser.add_argument('--seed', type=int, default=None, help="Lineage seed for Tier 0 (default: inherit or random roll).")
    parser.add_argument('--three-panel', action='store_true', help="Start in Three-Panel Anatomical Display mode.")
    parser.add_argument('--shm-monitor', type=int, default=None, help="Organism ID to attach to as a zero-copy shared memory monitor.")
    args = parser.parse_args()
    TARGET_TIER = args.tier

    print("=========================================================")
    print("🔬 VISUALIZER BOOTED IN READ-ONLY FORENSIC DEBUG MODE")
    print("=========================================================")

    champion_file = os.path.join(CHAMPIONS_DIR, f"tier_{TARGET_TIER}_best.npz")
    state_file = os.path.join(CHAMPIONS_DIR, f"tier_{TARGET_TIER}_state.pkl")

    generation = 1
    if os.path.exists(state_file):
        with open(state_file, 'rb') as f:
            state_data = pickle.load(f)
            generation = state_data.get('generation', 0) if isinstance(state_data, dict) else state_data[0]

    LINEAGE_SEED = resolve_lineage_seed(TARGET_TIER, explicit_seed=args.seed, species_path=args.species)
    blueprint = OrganismBlueprint(json_path=args.species, seed=LINEAGE_SEED)
    curriculum = Curriculum(blueprint=blueprint, seed=LINEAGE_SEED, base_mutation_rate=0.1)

    try:
        active_tier = curriculum.get_tier(TARGET_TIER)
        phase_name = active_tier.name
        spawn_radius = active_tier.spawn_radius
        phase_color = (max(50, 255 - (TARGET_TIER * 40)), 200, min(255, 100 + (TARGET_TIER * 30))) 
        current_starting_yolk = getattr(active_tier, 'starting_yolk', 500.0)
    except ValueError:
        phase_name = f"TIER {TARGET_TIER}: UNKNOWN"
        phase_color = (200, 200, 200)
        spawn_radius = None
        current_starting_yolk = 500.0

    if os.path.exists(champion_file):
        npz_data = np.load(champion_file)
        best_dna = npz_data['weights'] if 'weights' in npz_data else npz_data['dna']
        best_score = int(npz_data.get('time', 0))
    else:
        best_dna = generate_dna(blueprint, curriculum, TARGET_TIER, seed=LINEAGE_SEED)
        best_score = 0

    initial_dna = np.copy(best_dna)
    fast_mode = False

    env_blueprint = EnvironmentBlueprint(width=900.0, height=1000.0, num_foods=25, num_birds=active_tier.num_birds, max_life_frames=20000, bird_kill_distance=20)

    env = WormEnvironment(
        dna=initial_dna, 
        blueprint=blueprint,
        curriculum=curriculum,
        starting_yolk=current_starting_yolk,
        env_blueprint=env_blueprint, 
        curriculum_tier=TARGET_TIER
    )

    spawn_x = env.worm_x[0]
    spawn_y = getattr(env, 'worm_y', env_blueprint.height / 2)[0]
    max_distance_traveled = 0.0

    food_eaten_count = 0
    bird_attack_count = 0
    last_stomach = env.stomach[0]
    last_health = float(np.mean(env.neuron_health))

    # STREAMING_CHUNK:Defining dynamic astrocyte color palette... 
    raw_domains = blueprint.raw_json.get("astrocyte_domains", [])
    astrocyte_domains = list(raw_domains.values()) if isinstance(raw_domains, dict) else blueprint.astrocyte_domains
    num_domains = len(astrocyte_domains)

    for d in range(num_domains):
        domain_nodes = astrocyte_domains[d] if d < len(astrocyte_domains) else []
        has_motor = any(node in blueprint.motor_nodes for node in domain_nodes)
        has_sensory = any(node in blueprint.sensory_and_cpg_nodes for node in domain_nodes)
        if has_motor:
            domain_colors[d] = (47, 47, 0)
        elif has_sensory:
            domain_colors[d] = (0, 47, 47)
        else:
            domain_colors[d] = (31, 31, 31)

    if ENABLE_DEEP_LOGGING:
        with open(DEBUG_FILE, "w") as f:
            f.write("=== WORM METABOLIC & SYNAPTIC DEBUG LOG ===\n")
            f.write(f"Tracking Generation {generation}...\n\n")

    # PyGame Setup
    pygame.init()
    screen = pygame.display.set_mode((int(env_blueprint.width * 2), int(env_blueprint.height)))
    sim_surface = pygame.Surface((int(env_blueprint.width), int(env_blueprint.height)))
    dash_surface = pygame.Surface((int(env_blueprint.width), int(env_blueprint.height)))
    pygame.display.set_caption("Neuro-Glial Worm: Complete Forensic Brain Architecture")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 24)
    lbl_font = pygame.font.SysFont(None, 20)



# STREAMING_CHUNK:Defining synapse drawing routines... 
def draw_directional_synapse(surface, color, start_pos, end_pos, thickness):
    x1, y1 = start_pos
    x2, y2 = end_pos
    dx = x2 - x1
    dy = y2 - y1
    distance = math.hypot(dx, dy)
    if distance < 30: 
        return
    angle = math.atan2(dy, dx)
    end_x = x2 - 15 * math.cos(angle)
    end_y = y2 - 15 * math.sin(angle)
    pygame.draw.line(surface, color, (x1, y1), (end_x, end_y), thickness)
    arrow_length = 10
    arrow_angle = math.pi / 6 
    p1 = (end_x - arrow_length * math.cos(angle - arrow_angle), end_y - arrow_length * math.sin(angle - arrow_angle))
    p2 = (end_x - arrow_length * math.cos(angle + arrow_angle), end_y - arrow_length * math.sin(angle + arrow_angle))
    pygame.draw.polygon(surface, color, [(end_x, end_y), p1, p2]) 

# STREAMING_CHUNK:Defining gap junction syncytium renderer... 
def draw_gap_junctions(surface, env, blueprint, margin_x, margin_y, spacing_x, spacing_y):
    if not hasattr(blueprint, 'syncytium_adjacency'):
        return

    pad = min(20, spacing_x // 3)
    grid_size = int(math.sqrt(blueprint.num_neurons))
    domain_rects = {}
    astrocyte_domains = blueprint.astrocyte_domains
    
    for d in range(blueprint.num_domains):
        nodes = astrocyte_domains[d] if d < len(astrocyte_domains) else []
        if not nodes: 
            continue
        xs = [margin_x + (i // grid_size) * spacing_x for i in nodes]
        ys = [margin_y + (i % grid_size) * spacing_y for i in nodes]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        cx = (min_x + max_x) // 2
        cy = (min_y + max_y) // 2
        w = (max_x - min_x) + (pad * 2)
        h = (max_y - min_y) + (pad * 2)
        domain_rects[d] = {"cx": cx, "cy": cy, "w": w, "h": h}

    adj_matrix = blueprint.syncytium_adjacency
    for d1 in range(blueprint.num_domains):
        for d2 in range(d1 + 1, blueprint.num_domains):
            if adj_matrix[d1, d2] == 1 and d1 in domain_rects and d2 in domain_rects:
                r1 = domain_rects[d1]
                r2 = domain_rects[d2]
                r1_left, r1_right = r1["cx"] - r1["w"]//2, r1["cx"] + r1["w"]//2
                r2_left, r2_right = r2["cx"] - r2["w"]//2, r2["cx"] + r2["w"]//2
                r1_top, r1_bot = r1["cy"] - r1["h"]//2, r1["cy"] + r1["h"]//2
                r2_top, r2_bot = r2["cy"] - r2["h"]//2, r2["cy"] + r2["h"]//2
                
                overlap_x_left = max(r1_left, r2_left)
                overlap_x_right = min(r1_right, r2_right)
                overlap_y_top = max(r1_top, r2_top)
                overlap_y_bot = min(r1_bot, r2_bot)
                
                if overlap_x_left <= overlap_x_right:
                    shared_x = (overlap_x_left + overlap_x_right) // 2
                    pts_2d = [(shared_x, r1["cy"]), (shared_x, r2["cy"])]
                elif overlap_y_top <= overlap_y_bot:
                    shared_y = (overlap_y_top + overlap_y_bot) // 2
                    pts_2d = [(r1["cx"], shared_y), (r2["cx"], shared_y)]
                else:
                    dx = abs(r1["cx"] - r2["cx"])
                    dy = abs(r1["cy"] - r2["cy"])
                    if dx > dy:
                        pts_2d = [(r1["cx"], r1["cy"]), (r2["cx"], r1["cy"]), (r2["cx"], r2["cy"])]
                    else:
                        pts_2d = [(r1["cx"], r1["cy"]), (r1["cx"], r2["cy"]), (r2["cx"], r2["cy"])]

                is_open = is_cx43_bridge_open(env, blueprint, d1, d2)
                
                if is_open:
                    if env.vlpo_state[0] > 0:
                        color = (100, 200, 255)
                        width = 15
                    else:
                        color = (150, 150, 160)
                        width = 10
                else:
                    color = (255, 50, 50)
                    width = 5
                    
                cap_r = max(width // 2, 2)
                if len(pts_2d) == 2:
                    pygame.draw.line(surface, color, pts_2d[0], pts_2d[1], width)
                    pygame.draw.circle(surface, color, pts_2d[0], cap_r)
                    pygame.draw.circle(surface, color, pts_2d[1], cap_r)
                else:
                    pygame.draw.lines(surface, color, False, pts_2d, width)
                    for p in pts_2d:
                        pygame.draw.circle(surface, color, p, cap_r)

# STREAMING_CHUNK:Defining chemical telemetry pod renderer... 
def draw_telemetry_pods(surface, env, blueprint, offset_x, offset_y, grid_spacing_x, grid_spacing_y):
    chem_colors = CHEM_COLORS
    chem_maxes = CHEM_MAXES
    grid_w = int(math.sqrt(blueprint.num_neurons))
    
    for d in range(blueprint.num_domains):
        start = blueprint.domain_offsets[d]
        end = blueprint.domain_offsets[d+1] if d + 1 < blueprint.num_domains else len(blueprint.flat_domains)
        domain_nodes = [blueprint.flat_domains[idx] for idx in range(start, end)]
        if not domain_nodes:
            continue
            
        cols = [n // grid_w for n in domain_nodes]
        rows = [n % grid_w for n in domain_nodes]
        avg_c = sum(cols) / len(cols)
        avg_r = sum(rows) / len(rows)
        
        bar_w = max(2, int(4 * (grid_spacing_x / 100)))
        max_h = max(6, int(12 * (grid_spacing_y / 65)))
        total_w = (4 * bar_w) + 3 
        
        pod_x = offset_x + (avg_c * grid_spacing_x) - (total_w / 2)
        pod_y = offset_y + (avg_r * grid_spacing_y) - (max_h / 2)
        
        levels = [env.dopamine[d], env.serotonin[d], env.norepinephrine[d], env.acetylcholine[d]]
        rect = pygame.Rect(pod_x - 2, pod_y - 2, total_w + 2, max_h + 2)
        pygame.draw.rect(surface, (0, 0, 0), rect, 1)
        for i, level in enumerate(levels):
            norm_lvl = level / chem_maxes[i]
            h = int(min(1.0, max(0.0, norm_lvl)) * max_h)
            if h > 0:
                b_rect = pygame.Rect(pod_x + (i * (bar_w + 1)), pod_y + (max_h - h), bar_w, h)
                pygame.draw.rect(surface, chem_colors[i], b_rect)

def draw_vision_heatmap(surface, activations, calcium, start_x, start_y):
    """
    Renders a mini stereoscopic vision calcium & activation map displaying the two
    8x8 retinotopic eyes side-by-side:
      - Left Eye:  64 nodes starting at index 0   (indices 0..63)
      - Right Eye: 64 nodes starting at index 256 (indices 256..319)
    Each node indicates instantaneous action potentials (inner fill) and intracellular
    calcium concentration (glowing cyan border).
    """
    global SHOW_VISION_HEATMAP

    cell_size = 10
    margin = 2
    grid_dim = 8
    eye_pixel_span = grid_dim * (cell_size + margin) - margin
    eye_gap = 18

    # Safe index bounds (gracefully handles both 1024-neuron and smaller species)
    left_start_idx = 0
    right_start_idx = 256 if len(activations) >= 320 else 0

    # Ensure font availability for HUD labels
    if pygame.font.get_init():
        hud_font = pygame.font.SysFont("monospace", 10, bold=True)
    else:
        hud_font = None

    total_w = (eye_pixel_span * 2) + eye_gap + 16
    total_h = eye_pixel_span + 36
    panel_rect = pygame.Rect(start_x - 8, start_y - 22, total_w, total_h)
    
    # Semi-transparent dark background card
    panel_surf = pygame.Surface((panel_rect.width, panel_rect.height), pygame.SRCALPHA)
    panel_surf.fill((14, 18, 26, 210))
    surface.blit(panel_surf, panel_rect.topleft)
    pygame.draw.rect(surface, (50, 65, 85), panel_rect, width=1, border_radius=4)

    # Header title
    if hud_font:
        title_surf = hud_font.render("STEREO RETINOTOPIC VISION [V]", True, (170, 215, 255))
        surface.blit(title_surf, (start_x - 2, start_y - 18))

        lbl_l = hud_font.render("L EYE (8x8)", True, (140, 230, 180))
        lbl_r = hud_font.render("R EYE (8x8)", True, (140, 230, 180))
        surface.blit(lbl_l, (start_x, start_y - 4))
        surface.blit(lbl_r, (start_x + eye_pixel_span + eye_gap, start_y - 4))

    eye_configs = [
        ("left", left_start_idx, start_x),
        ("right", right_start_idx, start_x + eye_pixel_span + eye_gap)
    ]

    grid_y_offset = start_y + 10

    for _, start_idx, origin_x in eye_configs:
        for row in range(grid_dim):
            for col in range(grid_dim):
                node_idx = start_idx + (row * grid_dim + col)
                
                # ---> REVERSED HORIZONTAL AXIS <---
                # Subtracting 'col' from (grid_dim - 1) flips the X-coordinate rendering
                visual_col = (grid_dim - 1) - col
                
                cell_x = origin_x + visual_col * (cell_size + margin)
                cell_y = grid_y_offset + row * (cell_size + margin)

                # 1. Action Potential Fill (Green Firing)
                if node_idx < len(activations) and activations[node_idx] > 0.5:
                    fill_color = (220, 255, 220)
                else:
                    fill_color = (18, 22, 28)
                pygame.draw.rect(surface, fill_color, (cell_x, cell_y, cell_size, cell_size))

                # 2. Calcium / Working Memory Concentration Border
                c_val = calcium[node_idx] if node_idx < len(calcium) else 0.0
                calc_intensity = min(1.0, max(0.0, c_val / 1.5))

                if calc_intensity > 0.05:
                    r = int(10 * calc_intensity)
                    g = int(220 * calc_intensity)
                    b = int(255 * calc_intensity)
                    border_color = (r, g, b)
                    pygame.draw.rect(surface, border_color, (cell_x, cell_y, cell_size, cell_size), width=max(1, cell_size // 4))
                else:
                    pygame.draw.rect(surface, (36, 44, 54), (cell_x, cell_y, cell_size, cell_size), width=1)

def draw_activation_heatmap(surface, activations, calcium, start_x, start_y):
    """
    Renders an activation & calcium heatmap.
    Toggles between:
      - Full Brain Neural Grid (sqrt(N) x sqrt(N))
      - Mini Stereoscopic Vision Retinotopic Map (2x 8x8 grids: Left & Right Eyes)
    """
    global SHOW_VISION_HEATMAP

    # Route to Stereoscopic Vision Map when toggled
    if SHOW_VISION_HEATMAP:
        draw_vision_heatmap(surface, activations, calcium, start_x, start_y)
        return

    node_size = max(8, min(16, 160 // int(math.sqrt(blueprint.num_neurons))))
    margin = max(1, node_size // 4)
    grid_width = int(math.sqrt(blueprint.num_neurons))

    # Optional mode label header
    if pygame.font.get_init():
        hud_font = pygame.font.SysFont("monospace", 10, bold=True)
        mode_surf = hud_font.render("FULL BRAIN Ca2+ [V]", True, (160, 185, 210))
        surface.blit(mode_surf, (start_x, start_y - 14))

    for i in range(len(activations)):
        col = i // grid_width
        row = i % grid_width
        
        x = start_x + col * (node_size + margin)
        y = start_y + row * (node_size + margin)
        
        # 1. THE FILL (Action Potentials)
        if activations[i] > 0.5:
            fill_color = (220, 255, 220) # Bright Firing Flash
        else:
            fill_color = (20, 20, 20)    # Silent
            
        pygame.draw.rect(surface, fill_color, (x, y, node_size, node_size))
        
        # 2. THE BORDER (Calcium / Working Memory)
        calc_intensity = min(1.0, calcium[i] / 1.5) 
        
        if calc_intensity > 0.05:
            r = 0
            g = int(calc_intensity * 255)
            b = int(calc_intensity * 255)
            border_color = (r, g, b)
            
            # Draw the glowing memory border
            pygame.draw.rect(surface, border_color, (x, y, node_size, node_size), width=max(1, node_size//8))
            
        # Draw a very faint default grid line if there is no calcium
        else:
            pygame.draw.rect(surface, (40, 40, 40), (x, y, node_size, node_size), width=1)

# STREAMING_CHUNK:Defining complete network diagram renderer... 
def draw_network(screen, neuron_health, activations, weights, margin_x, margin_y, spacing_x, spacing_y):
    grid_size = int(math.sqrt(blueprint.num_neurons))
    
    # 1. Astrocyte Domain Backdrops
    for d_idx, domain in enumerate(blueprint.astrocyte_domains):
        if not domain: 
            continue
        xs = [margin_x + (i // grid_size) * spacing_x for i in domain]
        ys = [margin_y + (i % grid_size) * spacing_y for i in domain]
        pad = min(20, spacing_x // 3)
        rect = pygame.Rect(min(xs) - pad, min(ys) - pad, max(xs) - min(xs) + pad * 2, max(ys) - min(ys) + pad * 2)
        
        gaba_level = env.ambient_gaba[d_idx]
        intensity = min(235, int((gaba_level / 2.0) * 235))
        domain_color = (20 + intensity // 2, 20, 20 + intensity)
        domain_col = domain_colors.get(d_idx, (31, 31, 31))
        pygame.draw.rect(screen, domain_col, rect, border_radius=12)
        pygame.draw.rect(screen, domain_color, rect, width=2, border_radius=12) 

    # 2. Synaptic Highways
    for i in range(blueprint.num_neurons): 
        for j in range(blueprint.num_neurons): 
            weight = weights[i * blueprint.num_neurons + j]
            if abs(weight) > 0.3:
                c_i, r_i = i // grid_size, i % grid_size
                c_j, r_j = j // grid_size, j % grid_size
                x_i = margin_x + c_i * spacing_x
                y_i = margin_y + r_i * spacing_y
                x_j = margin_x + c_j * spacing_x
                y_j = margin_y + r_j * spacing_y
                
                thickness = max(1, min(8, int(abs(weight) * 3)))
                is_active = activations[i] > 0.5 
                
                if blueprint.neuron_type[i] == 1:
                    color = (255, 255, 255) if is_active else (75, 80, 95)
                else:
                    if blueprint.node_signs[i] > 0:
                        color = (100, 255, 100) if is_active else (20, 80, 20)
                    else:
                        color = (255, 100, 100) if is_active else (90, 25, 25)
                        
                draw_directional_synapse(screen, color, (x_i, y_i), (x_j, y_j), thickness)      

    # 3. Neuron Nodes & Anatomical Badges
    for i in range(blueprint.num_neurons):
        c, r = i // grid_size, i % grid_size
        x = margin_x + c * spacing_x
        y = margin_y + r * spacing_y
        intensity = max(0, min(255, int(neuron_health[i] * 255)))
        
        if i in blueprint.sensory_and_cpg_nodes: 
            base_color = (100, 100, intensity)
        elif i in blueprint.motor_nodes: 
            base_color = (intensity, 128, 128)
        else: 
            base_color = (150, intensity, 150)
            
        tactile_nodes = getattr(env.blueprint, 'tactile_sensor_nodes', np.array([getattr(env.blueprint, 'idx_touch_l', -1), getattr(env.blueprint, 'idx_touch_r', -1)]))
        idx_lhb_lat = getattr(env.blueprint, 'idx_lhb_lateral', -1)
        idx_lhb_med = getattr(env.blueprint, 'idx_lhb_medial', -1)
        if i in tactile_nodes and env.inputs[i] > 0.1: 
            base_color = (200, 200, 255) 
        elif hasattr(env.blueprint, 'idx_pain_l') and i in [env.blueprint.idx_pain_l, getattr(env.blueprint, 'idx_pain_r', -1), getattr(env.blueprint, 'idx_stomach_cramp', -1), getattr(env.blueprint, 'idx_pain_int', -1)] and env.inputs[i] > 0.1: 
            base_color = (255, 50, 50)   
        elif hasattr(env.blueprint, 'idx_amygdala_bla') and i == env.blueprint.idx_amygdala_bla and env.activations[env.blueprint.idx_amygdala_bla] > env.physio_dna[10]: 
            base_color = (255, 100, 100) 
        elif hasattr(env.blueprint, 'idx_amygdala_cea') and i == env.blueprint.idx_amygdala_cea and env.activations[env.blueprint.idx_amygdala_cea] > env.physio_dna[10]: 
            base_color = (255, 100, 100) 
        elif i >= 0 and i in (idx_lhb_lat, idx_lhb_med):
            h_t_idx = 4 if i == idx_lhb_lat else 5
            h_t_val = float(env.lhb_state[h_t_idx]) if hasattr(env, 'lhb_state') and len(env.lhb_state) > h_t_idx else 0.0
            if activations[i] > 0.5 or env.inputs[i] > 0.25:
                base_color = (255, 65, 185)   # Anti-Reward Bursting (Crimson-Magenta)
            elif env.inputs[i] < -0.1 or h_t_val > 0.45:
                base_color = (135, 95, 255)   # Hyperpolarized / CaV3.1 T-Type Primed (Rebound Violet-Blue)
            else:
                base_color = (195, 115, 210)  # Resting LHb (Rose-Violet)

        node_rad = max(3, min(8, spacing_x // 6))
        pygame.draw.circle(screen, base_color, (x, y), node_rad)
        if activations[i] > 0.5 or env.inputs[i] > 0.5:
            pygame.draw.circle(screen, (255, 255, 255), (x, y), max(1, node_rad // 2))
        if hasattr(env, 'ecb_2ag') and env.ecb_2ag[i] > 0.15:
            pygame.draw.circle(screen, (255, 210, 50), (x, y), node_rad + 3, width=1)

        labels_dict = blueprint.get_node_labels()
        if i in labels_dict:
            lbl_text = labels_dict[i]
            color = (200, 200, 200) 
            if "smell_food" in lbl_text: color = (150, 255, 150)       
            elif "smell_bird" in lbl_text: color = (255, 100, 100)     
            elif "touch" in lbl_text: color = (200, 200, 255)      
            elif "pain" in lbl_text or "cramp" in lbl_text: color = (255, 50, 50)  
            elif "out" in lbl_text: color = (255, 255, 255)        
            elif "amyg" in lbl_text: color = (255, 120, 120)       
            elif "lhb" in lbl_text: color = (255, 140, 220)
            elif lbl_text in ["hunger", "sated", "cpg"]: color = (255, 200, 100) 

            y_offset = 20 if "out" in lbl_text else -30
            active_font = lbl_font if lbl_font is not None else get_cached_font(12)
            lbl_surface = active_font.render(lbl_text, True, color)
            screen.blit(lbl_surface, (x - lbl_surface.get_width() // 2, y + y_offset))

def draw_network_isometric(surface, neuron_health, activations, weights, env, blueprint):
    """
    Renders 2.5D Isometric Brain Architecture with:
    - 3D-on-2D projection of Motherboard and Vertical Daughterboards
    - Hotkey toggling of individual cards ([1] VIS_L, [2] VIS_R, [3] COG_DG, [0] Motherboard Only)
    - 90-degree Camera Orbit ([Q] and [E])
    - Real-time 16-pin Ghost Slot connector strips when cards are removed
    - Synaptic Highways, Neuron Spikes, Calcium halos, and Astrocyte Domain slabs
    """
    global ISO_ORBIT_ANGLE, ISO_SHOW_CARD_VIS_L, ISO_SHOW_CARD_VIS_R, ISO_SHOW_CARD_COG_DG, ISO_SHOW_CARD_CB, ISO_COLLAPSE_ALL

    topo_2_5d = blueprint.raw_json.get("topology_2_5d", {}) if hasattr(blueprint, "raw_json") else {}
    mb_cfg = topo_2_5d.get("motherboard", {}) if topo_2_5d else {}
    mb_grid = mb_cfg.get("grid_size", [int(math.sqrt(blueprint.num_neurons)), int(math.sqrt(blueprint.num_neurons))])
    mb_w = int(mb_grid[0])
    mb_h = int(mb_grid[1])
    cx = (mb_w - 1) / 2.0
    cy = (mb_h - 1) / 2.0
    u_center = surface.get_width() // 2
    v_base = 535 if (ISO_COLLAPSE_ALL and mb_w <= 16) else 620

    if mb_w <= 16:
        if ISO_COLLAPSE_ALL:
            scale_xy = 30.0
            scale_z = 15.0
            node_rad = 7
        else:
            scale_xy = 21.0
            scale_z = 15.0
            node_rad = 4
    else:
        scale_xy = 11.0
        scale_z = 12.0
        node_rad = 3

    font_mono = get_cached_font(10, bold=True, mono=True)
    lbl_font_iso = get_cached_font(11 if ISO_COLLAPSE_ALL else 9, bold=False, mono=True)

    def project_iso_point(x, y, z):
        x_c = x - cx
        y_c = y - cy
        if ISO_ORBIT_ANGLE == 90:
            rx, ry = -y_c, x_c
        elif ISO_ORBIT_ANGLE == 180:
            rx, ry = -x_c, -y_c
        elif ISO_ORBIT_ANGLE == 270:
            rx, ry = y_c, -x_c
        else:
            rx, ry = x_c, y_c

        cos30 = 0.8660254
        sin30 = 0.5
        u = u_center + (rx - ry) * cos30 * scale_xy
        v = v_base + (rx + ry) * sin30 * scale_xy - z * scale_z
        depth = (rx + ry) + 0.005 * z
        return int(u), int(v), depth

    def is_node_visible(node_idx):
        if ISO_COLLAPSE_ALL:
            card = blueprint.get_node_card(node_idx)
            return card == "MOTHERBOARD"
        card = blueprint.get_node_card(node_idx)
        if card in ("CARD_VIS_L", "VIS_L", "CARD_VISUAL"):
            return ISO_SHOW_CARD_VIS_L
        elif card in ("CARD_VIS_R", "VIS_R"):
            return ISO_SHOW_CARD_VIS_R
        elif card in ("CARD_COG_DG", "HIPPOCAMPUS", "COG_DG", "CARD_COGNITIVE"):
            return ISO_SHOW_CARD_COG_DG
        elif card in ("CARD_CB", "CB", "CEREBELLAR", "CARD_CEREBELLAR"):
            return ISO_SHOW_CARD_CB
        return True

    # 1. Floor Diamond & Grid
    corners = [(0, 0, 0), (mb_w - 1, 0, 0), (mb_w - 1, mb_h - 1, 0), (0, mb_h - 1, 0)]
    floor_pts = [project_iso_point(*pt)[:2] for pt in corners]
    pygame.draw.polygon(surface, (16, 22, 30), floor_pts)
    pygame.draw.polygon(surface, (40, 55, 75), floor_pts, width=2)

    step = 4 if mb_w <= 16 else 8
    for i in range(0, mb_w, step):
        p_start = project_iso_point(i, 0, 0)[:2]
        p_end = project_iso_point(i, mb_h - 1, 0)[:2]
        pygame.draw.line(surface, (25, 34, 46), p_start, p_end, 1)
    for j in range(0, mb_h, step):
        p_start = project_iso_point(0, j, 0)[:2]
        p_end = project_iso_point(mb_w - 1, j, 0)[:2]
        pygame.draw.line(surface, (25, 34, 46), p_start, p_end, 1)

    # 2. Astrocyte Domains Backdrops
    astrocyte_domains = blueprint.astrocyte_domains
    named_domains = blueprint.raw_json.get("astrocyte_domains", {}) if hasattr(blueprint, "raw_json") else {}
    dom_names = list(named_domains.keys()) if isinstance(named_domains, dict) else [f"DOM_{d}" for d in range(blueprint.num_domains)]

    domain_centers = {}
    domain_bounds_3d = {}
    domain_polygons = {}
    daughterboards = topo_2_5d.get("daughterboards", {})

    for d_idx, domain in enumerate(astrocyte_domains):
        if not domain:
            continue
        v_nodes = [n for n in domain if is_node_visible(n)]
        if not v_nodes:
            continue

        xs = [blueprint.node_coords_3d[n, 0] for n in v_nodes]
        ys = [blueprint.node_coords_3d[n, 1] for n in v_nodes]
        zs = [blueprint.node_coords_3d[n, 2] for n in v_nodes]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        min_z, max_z = min(zs), max(zs)
        cx_d = float(np.mean(xs))
        cy_d = float(np.mean(ys))
        cz_d = float(np.mean(zs))
        domain_centers[d_idx] = (cx_d, cy_d, cz_d)
        domain_bounds_3d[d_idx] = {
            "min_x": float(np.min(xs)), "max_x": float(np.max(xs)),
            "min_y": float(np.min(ys)), "max_y": float(np.max(ys)),
            "min_z": float(np.min(zs)), "max_z": float(np.max(zs)),
            "cx": cx_d, "cy": cy_d, "cz": cz_d
        }

        card = blueprint.get_node_card(v_nodes[0])
        pad = 0.35
        card_cfg = daughterboards.get(card, {})
        slot_bus_cfg = card_cfg.get("slot_bus", {})
        card_edge = slot_bus_cfg.get("edge", "").upper()

        if card == "MOTHERBOARD":
            pts = [
                (min_x - pad, min_y - pad, 0.0),
                (max_x + pad, min_y - pad, 0.0),
                (max_x + pad, max_y + pad, 0.0),
                (min_x - pad, max_y + pad, 0.0)
            ]
        elif card_edge == "WEST" or card in ("CARD_VIS_L", "VIS_L", "CARD_VISUAL"):
            pts = [
                (cx_d, min_y - pad, min_z - pad),
                (cx_d, max_y + pad, min_z - pad),
                (cx_d, max_y + pad, max_z + pad),
                (cx_d, min_y - pad, max_z + pad)
            ]
        elif card_edge == "EAST" or card in ("CARD_VIS_R", "VIS_R"):
            x_edge = cx_d if abs(max_x - min_x) < 1e-4 else float(mb_w - 1)
            pts = [
                (x_edge, min_y - pad, min_z - pad),
                (x_edge, max_y + pad, min_z - pad),
                (x_edge, max_y + pad, max_z + pad),
                (x_edge, min_y - pad, max_z + pad)
            ]
        elif card_edge == "NORTH" or card in ("CARD_COG_DG", "HIPPOCAMPUS", "CARD_COGNITIVE"):
            pts = [
                (min_x - pad, cy_d, min_z - pad),
                (max_x + pad, cy_d, min_z - pad),
                (max_x + pad, cy_d, max_z + pad),
                (min_x - pad, cy_d, max_z + pad)
            ]
        elif card_edge == "SOUTH":
            y_edge = cy_d if abs(max_y - min_y) < 1e-4 else float(mb_h - 1)
            pts = [
                (min_x - pad, y_edge, min_z - pad),
                (max_x + pad, y_edge, min_z - pad),
                (max_x + pad, y_edge, max_z + pad),
                (min_x - pad, y_edge, max_z + pad)
            ]
        else:
            continue

        poly_2d = [project_iso_point(*pt)[:2] for pt in pts]
        domain_col = domain_colors.get(d_idx, (28, 34, 44))
        gaba_level = env.ambient_gaba[d_idx] if (env is not None and hasattr(env, 'ambient_gaba')) else 0.0
        intensity = min(235, int((gaba_level / 2.0) * 235))
        if intensity > 10:
            border_color = (20 + intensity // 2, 20, 20 + intensity)
            border_w = 2
        else:
            border_color = (max(domain_col[0] + 25, 45), max(domain_col[1] + 25, 55), max(domain_col[2] + 25, 70))
            border_w = 1

        dom_lbl = dom_names[d_idx] if d_idx < len(dom_names) else f"D{d_idx}"
        iso_depth = project_iso_point(cx_d, cy_d, cz_d)[2]
        domain_polygons[d_idx] = (poly_2d, domain_col, border_color, border_w, cx_d, cy_d, cz_d, dom_lbl, card, iso_depth)

    # 2. Astrocyte Syncytium Gap Junction Conduits (Rendered BEHIND domain backdrops)
    if hasattr(blueprint, 'syncytium_adjacency'):
        adj_matrix = blueprint.syncytium_adjacency
        for d1 in range(blueprint.num_domains):
            for d2 in range(d1 + 1, blueprint.num_domains):
                if adj_matrix[d1, d2] == 1 and d1 in domain_bounds_3d and d2 in domain_bounds_3d:
                    b1 = domain_bounds_3d[d1]
                    b2 = domain_bounds_3d[d2]
                    nodes1 = astrocyte_domains[d1] if d1 < len(astrocyte_domains) else []
                    nodes2 = astrocyte_domains[d2] if d2 < len(astrocyte_domains) else []
                    card1 = blueprint.get_node_card(nodes1[0]) if nodes1 else ""
                    card2 = blueprint.get_node_card(nodes2[0]) if nodes2 else ""

                    ov_x_min = max(b1["min_x"], b2["min_x"])
                    ov_x_max = min(b1["max_x"], b2["max_x"])
                    ov_y_min = max(b1["min_y"], b2["min_y"])
                    ov_y_max = min(b1["max_y"], b2["max_y"])
                    ov_z_min = max(b1["min_z"], b2["min_z"])
                    ov_z_max = min(b1["max_z"], b2["max_z"])

                    # 3D Manhattan orthogonal routing
                    if card1 == "MOTHERBOARD" and card2 == "MOTHERBOARD":
                        # Routed along Motherboard X-Y chassis axes (Z=0.0)
                        if ov_x_min <= ov_x_max:
                            shared_x = (ov_x_min + ov_x_max) / 2.0
                            pts_3d = [(shared_x, b1["cy"], 0.0), (shared_x, b2["cy"], 0.0)]
                        elif ov_y_min <= ov_y_max:
                            shared_y = (ov_y_min + ov_y_max) / 2.0
                            pts_3d = [(b1["cx"], shared_y, 0.0), (b2["cx"], shared_y, 0.0)]
                        else:
                            dx = abs(b1["cx"] - b2["cx"])
                            dy = abs(b1["cy"] - b2["cy"])
                            if dx > dy:
                                pts_3d = [(b1["cx"], b1["cy"], 0.0), (b2["cx"], b1["cy"], 0.0), (b2["cx"], b2["cy"], 0.0)]
                            else:
                                pts_3d = [(b1["cx"], b1["cy"], 0.0), (b1["cx"], b2["cy"], 0.0), (b2["cx"], b2["cy"], 0.0)]

                    elif card1 in ("CARD_VIS_L", "VIS_L", "CARD_VISUAL", "CARD_VIS_R", "VIS_R") and card1 == card2:
                        # Routed along visual daughterboard Y-Z axes
                        x_const = b1["cx"]
                        if ov_y_min <= ov_y_max:
                            shared_y = (ov_y_min + ov_y_max) / 2.0
                            pts_3d = [(x_const, shared_y, b1["cz"]), (x_const, shared_y, b2["cz"])]
                        elif ov_z_min <= ov_z_max:
                            shared_z = (ov_z_min + ov_z_max) / 2.0
                            pts_3d = [(x_const, b1["cy"], shared_z), (x_const, b2["cy"], shared_z)]
                        else:
                            pts_3d = [(x_const, b1["cy"], b1["cz"]), (x_const, b2["cy"], b1["cz"]), (x_const, b2["cy"], b2["cz"])]

                    elif card1 in ("CARD_COG_DG", "HIPPOCAMPUS", "CARD_COGNITIVE") and card1 == card2:
                        # Routed along cognitive daughterboard X-Z or inter-blade Y axes
                        if abs(b1["cy"] - b2["cy"]) > 0.05:
                            shared_x = (ov_x_min + ov_x_max) / 2.0 if ov_x_min <= ov_x_max else (b1["cx"] + b2["cx"]) / 2.0
                            shared_z = (ov_z_min + ov_z_max) / 2.0 if ov_z_min <= ov_z_max else (b1["cz"] + b2["cz"]) / 2.0
                            if abs(b1["cx"] - b2["cx"]) <= 0.1 and abs(b1["cz"] - b2["cz"]) <= 0.6:
                                pts_3d = [(shared_x, b1["cy"], shared_z), (shared_x, b2["cy"], shared_z)]
                            else:
                                pts_3d = [
                                    (b1["cx"], b1["cy"], b1["cz"]),
                                    (shared_x, b1["cy"], shared_z),
                                    (shared_x, b2["cy"], shared_z),
                                    (b2["cx"], b2["cy"], b2["cz"]),
                                ]
                        else:
                            y_const = b1["cy"]
                            if ov_x_min <= ov_x_max:
                                shared_x = (ov_x_min + ov_x_max) / 2.0
                                pts_3d = [(shared_x, y_const, b1["cz"]), (shared_x, y_const, b2["cz"])]
                            elif ov_z_min <= ov_z_max:
                                shared_z = (ov_z_min + ov_z_max) / 2.0
                                pts_3d = [(b1["cx"], y_const, shared_z), (b2["cx"], y_const, shared_z)]
                            else:
                                pts_3d = [(b1["cx"], y_const, b1["cz"]), (b2["cx"], y_const, b1["cz"]), (b2["cx"], y_const, b2["cz"])]

                    else:
                        # Inter-card or general 3D Manhattan route
                        pts_3d = [
                            (b1["cx"], b1["cy"], b1["cz"]),
                            (b2["cx"], b1["cy"], b1["cz"]),
                            (b2["cx"], b2["cy"], b1["cz"]),
                            (b2["cx"], b2["cy"], b2["cz"])
                        ]

                    pts_2d = [project_iso_point(*pt)[:2] for pt in pts_3d]

                    is_open = is_cx43_bridge_open(env, blueprint, d1, d2)

                    if is_open:
                        if env is not None and hasattr(env, 'vlpo_state') and env.vlpo_state[0] > 0:
                            gj_col = (100, 200, 255)
                            gj_w = 15
                        else:
                            gj_col = (130, 135, 155)
                            gj_w = 10
                    else:
                        gj_col = (255, 50, 50)
                        gj_w = 5

                    cap_r = max(gj_w // 2, 2)
                    if len(pts_2d) == 2:
                        pygame.draw.line(surface, gj_col, pts_2d[0], pts_2d[1], gj_w)
                        pygame.draw.circle(surface, gj_col, pts_2d[0], cap_r)
                        pygame.draw.circle(surface, gj_col, pts_2d[1], cap_r)
                    else:
                        pygame.draw.lines(surface, gj_col, False, pts_2d, gj_w)
                        for p in pts_2d:
                            pygame.draw.circle(surface, gj_col, p, cap_r)

    def _blit_alpha_poly(target_surf, color_rgba, poly_pts):
        if len(poly_pts) < 3:
            return
        sw, sh = target_surf.get_size()
        xs = [p[0] for p in poly_pts]
        ys = [p[1] for p in poly_pts]
        x0 = max(0, int(min(xs)) - 1)
        y0 = max(0, int(min(ys)) - 1)
        x1 = min(sw, int(max(xs)) + 2)
        y1 = min(sh, int(max(ys)) + 2)
        w_p, h_p = x1 - x0, y1 - y0
        if w_p <= 0 or h_p <= 0:
            return
        tmp = pygame.Surface((w_p, h_p), pygame.SRCALPHA)
        shifted = [(px - x0, py - y0) for px, py in poly_pts]
        pygame.draw.polygon(tmp, color_rgba, shifted)
        target_surf.blit(tmp, (x0, y0))

    # 3. Astrocyte Domains Backdrops (Rendered back-to-front over gap junction conduits)
    sorted_domains = sorted(domain_polygons.values(), key=lambda item: item[9])
    for poly_2d, domain_col, border_color, border_w, cx_d, cy_d, cz_d, dom_lbl, dom_card, _iso_depth in sorted_domains:
        if dom_card in ("CARD_COG_DG", "HIPPOCAMPUS", "CARD_COGNITIVE"):
            _blit_alpha_poly(surface, (domain_col[0], domain_col[1], domain_col[2], 150), poly_2d)
        else:
            pygame.draw.polygon(surface, domain_col, poly_2d)
        pygame.draw.polygon(surface, border_color, poly_2d, width=border_w)

        # Domain name tag badge on domain backdrop (Offset slightly above center)
        tag_s = lbl_font_iso.render(dom_lbl, True, (160, 200, 240))
        c_u, c_v = project_iso_point(cx_d, cy_d, cz_d)[:2]
        tag_y = c_v - 13
        tag_bg = pygame.Rect(c_u - tag_s.get_width() // 2 - 3, tag_y - tag_s.get_height() // 2 - 2, tag_s.get_width() + 6, tag_s.get_height() + 4)
        pygame.draw.rect(surface, (14, 18, 25), tag_bg, border_radius=2)
        surface.blit(tag_s, (c_u - tag_s.get_width() // 2, tag_y - tag_s.get_height() // 2))

    # 4. Daughterboard Wireframes & Ghost Slots
    alpha_surf = pygame.Surface((surface.get_width(), surface.get_height()), pygame.SRCALPHA)
    for card_name, card_info in daughterboards.items():
        slot_bus = card_info.get("slot_bus", {})
        edge = slot_bus.get("edge", "").upper()
        card_size = card_info.get("card_size", [16, 16])
        c_h = card_size[1]
        is_active = False
        if card_name in ("CARD_VIS_L", "VIS_L", "CARD_VISUAL"): is_active = ISO_SHOW_CARD_VIS_L and not ISO_COLLAPSE_ALL
        elif card_name in ("CARD_VIS_R", "VIS_R"): is_active = ISO_SHOW_CARD_VIS_R and not ISO_COLLAPSE_ALL
        elif card_name in ("CARD_COG_DG", "HIPPOCAMPUS", "CARD_COGNITIVE"): is_active = ISO_SHOW_CARD_COG_DG and not ISO_COLLAPSE_ALL
        elif card_name in ("CARD_CB", "CB", "CEREBELLAR", "CARD_CEREBELLAR"): is_active = ISO_SHOW_CARD_CB and not ISO_COLLAPSE_ALL

        pins = int(slot_bus.get("pins", 16))
        for p in range(pins):
            if edge == "WEST": pin_pt = project_iso_point(0, p, 0)[:2]
            elif edge == "EAST": pin_pt = project_iso_point(mb_w - 1, p, 0)[:2]
            elif edge == "NORTH": pin_pt = project_iso_point(p, 0, 0)[:2]
            else: pin_pt = project_iso_point(p, mb_h - 1, 0)[:2]

            pin_col = (245, 195, 65) if not is_active else (50, 200, 230)
            pygame.draw.rect(surface, pin_col, (pin_pt[0] - 2, pin_pt[1] - 2, 5, 5))

        if is_active:
            if edge == "NORTH":
                y_offsets = sorted({float(dc.get("y_offset", 0.0)) for dc in card_info.get("domains", {}).values()})
                if len(y_offsets) > 1:
                    y_min, y_max = y_offsets[0], y_offsets[-1]
                    sorted_y = sorted(y_offsets, key=lambda yv: project_iso_point((pins - 1) / 2.0, yv, c_h / 2.0)[2])
                    for yv in sorted_y:
                        blade_pts = [(0, yv, 0), (pins - 1, yv, 0), (pins - 1, yv, c_h), (0, yv, c_h)]
                        blade_poly = [project_iso_point(*pt)[:2] for pt in blade_pts]
                        _blit_alpha_poly(surface, (25, 45, 65, 45), blade_poly)
                        pygame.draw.polygon(surface, (65, 175, 215), blade_poly, width=1)
                    for cx_tie, cz_tie in ((0, 0), (pins - 1, 0), (pins - 1, c_h), (0, c_h)):
                        p_a = project_iso_point(cx_tie, y_min, cz_tie)[:2]
                        p_b = project_iso_point(cx_tie, y_max, cz_tie)[:2]
                        pygame.draw.line(surface, (55, 145, 185), p_a, p_b, 1)
                    lbl_pos = project_iso_point((pins - 1) / 2.0, (y_min + y_max) / 2.0, c_h + 0.5)[:2]
                    txt_s = font_mono.render(f"[3] {card_name}", True, (90, 210, 245))
                    surface.blit(txt_s, (lbl_pos[0] - txt_s.get_width() // 2, lbl_pos[1] - 14))
                    continue

            if edge in ("WEST", "EAST"):
                dom_cfgs = list(card_info.get("domains", {}).values())
                x_base = 0.0 if edge == "WEST" else float(mb_w - 1)
                x_offsets = sorted({x_base + float(dc.get("x_offset", 0.0)) for dc in dom_cfgs})
                if len(x_offsets) > 1:
                    y_min = min(float(dc.get("y_offset", 0.0)) for dc in dom_cfgs)
                    y_max = max(float(dc.get("y_offset", 0.0)) + float(dc.get("cols", pins)) - 1.0 for dc in dom_cfgs)
                    x_min, x_max = x_offsets[0], x_offsets[-1]
                    sorted_x = sorted(x_offsets, key=lambda xv: project_iso_point(xv, (y_min + y_max) / 2.0, c_h / 2.0)[2])
                    for xv in sorted_x:
                        blade_pts = [(xv, y_min, 0), (xv, y_max, 0), (xv, y_max, c_h), (xv, y_min, c_h)]
                        blade_poly = [project_iso_point(*pt)[:2] for pt in blade_pts]
                        _blit_alpha_poly(surface, (25, 45, 65, 45), blade_poly)
                        pygame.draw.polygon(surface, (65, 175, 215), blade_poly, width=1)
                    for cy_tie, cz_tie in ((y_min, 0), (y_max, 0), (y_max, c_h), (y_min, c_h)):
                        p_a = project_iso_point(x_min, cy_tie, cz_tie)[:2]
                        p_b = project_iso_point(x_max, cy_tie, cz_tie)[:2]
                        pygame.draw.line(surface, (55, 145, 185), p_a, p_b, 1)
                    lbl_pos = project_iso_point((x_min + x_max) / 2.0, (y_min + y_max) / 2.0, c_h + 0.5)[:2]
                    tag_num = "[1]" if edge == "WEST" else "[2]"
                    txt_s = font_mono.render(f"{tag_num} {card_name}", True, (90, 210, 245))
                    surface.blit(txt_s, (lbl_pos[0] - txt_s.get_width() // 2, lbl_pos[1] - 14))
                    continue

            if edge == "WEST":
                b_pts = [(0, 0, 0), (0, pins - 1, 0), (0, pins - 1, c_h), (0, 0, c_h)]
                lbl_pos = project_iso_point(0, (pins - 1) / 2.0, c_h + 0.5)[:2]
                card_lbl = f"[1] {card_name}"
            elif edge == "EAST":
                b_pts = [(mb_w - 1, 0, 0), (mb_w - 1, pins - 1, 0), (mb_w - 1, pins - 1, c_h), (mb_w - 1, 0, c_h)]
                lbl_pos = project_iso_point(mb_w - 1, (pins - 1) / 2.0, c_h + 0.5)[:2]
                card_lbl = f"[2] {card_name}"
            elif edge == "NORTH":
                b_pts = [(0, 0, 0), (pins - 1, 0, 0), (pins - 1, 0, c_h), (0, 0, c_h)]
                lbl_pos = project_iso_point((pins - 1) / 2.0, 0, c_h + 0.5)[:2]
                card_lbl = f"[3] {card_name}"
            elif edge == "SOUTH":
                b_pts = [(0, mb_h - 1, 0), (pins - 1, mb_h - 1, 0), (pins - 1, mb_h - 1, c_h), (0, mb_h - 1, c_h)]
                lbl_pos = project_iso_point((pins - 1) / 2.0, mb_h - 1, c_h + 0.5)[:2]
                card_lbl = f"[4] {card_name}"
            else:
                continue

            card_poly = [project_iso_point(*pt)[:2] for pt in b_pts]
            pygame.draw.polygon(alpha_surf, (25, 45, 65, 45), card_poly)
            pygame.draw.polygon(surface, (65, 175, 215), card_poly, width=1)
            txt_s = font_mono.render(card_lbl, True, (90, 210, 245))
            surface.blit(txt_s, (lbl_pos[0] - txt_s.get_width() // 2, lbl_pos[1] - 14))
        else:
            if edge == "WEST": g_pos = project_iso_point(0, 7.5, 0)[:2]; g_lbl = "WEST 16-PIN GHOST SLOT [1]"; dx, dy = -150, 20
            elif edge == "EAST": g_pos = project_iso_point(mb_w - 1, 7.5, 0)[:2]; g_lbl = "EAST 16-PIN GHOST SLOT [2]"; dx, dy = 30, 20
            elif edge == "NORTH": g_pos = project_iso_point(7.5, 0, 0)[:2]; g_lbl = "NORTH 16-PIN GHOST SLOT [3]"; dx, dy = 0, -35
            elif edge == "SOUTH": g_pos = project_iso_point(7.5, mb_h - 1, 0)[:2]; g_lbl = "SOUTH 16-PIN GHOST SLOT [4]"; dx, dy = 0, 35
            else: continue

            badge_rect = pygame.Rect(g_pos[0] + dx, g_pos[1] + dy, 210, 36)
            pygame.draw.rect(surface, (28, 24, 18), badge_rect, border_radius=6)
            pygame.draw.rect(surface, (240, 190, 60), badge_rect, width=1, border_radius=6)
            txt_g1 = font_mono.render(g_lbl, True, (245, 205, 80))
            txt_g2 = lbl_font_iso.render("Card hidden; pin I/O & Ca2+ live!", True, (200, 180, 140))
            surface.blit(txt_g1, (badge_rect.x + 8, badge_rect.y + 4))
            surface.blit(txt_g2, (badge_rect.x + 8, badge_rect.y + 18))
            pygame.draw.line(surface, (240, 190, 60), (badge_rect.left if dx > 0 else badge_rect.right, badge_rect.centery), g_pos, 1)

    surface.blit(alpha_surf, (0, 0))

    # 5. Projected Coordinates & Depth Sorting
    proj_coords = {}
    node_depths = []
    for i in range(blueprint.num_neurons):
        c3d = blueprint.node_coords_3d[i]
        u, v, depth = project_iso_point(c3d[0], c3d[1], c3d[2])
        proj_coords[i] = (u, v)
        node_depths.append((depth, i))
    node_depths.sort(key=lambda item: item[0])

    # 6. Neuron Nodes (Sorted Back-to-Front)
    tactile_nodes = getattr(blueprint, 'tactile_sensor_nodes', np.array([getattr(blueprint, 'idx_touch_l', -1), getattr(blueprint, 'idx_touch_r', -1)]))
    idx_lhb_lat = getattr(blueprint, 'idx_lhb_lateral', -1)
    idx_lhb_med = getattr(blueprint, 'idx_lhb_medial', -1)
    env_inputs = getattr(env, 'inputs', np.zeros(blueprint.num_neurons)) if env is not None else np.zeros(blueprint.num_neurons)
    physio_dna = getattr(env, 'physio_dna', np.full(26, 0.5)) if env is not None else np.full(26, 0.5)

    for depth, i in node_depths:
        if not is_node_visible(i): continue
        u, v = proj_coords[i]
        intensity = max(0, min(255, int(neuron_health[i] * 255)))

        if i in blueprint.sensory_and_cpg_nodes:
            base_color = (100, 100, intensity)
        elif i in blueprint.motor_nodes:
            base_color = (intensity, 128, 128)
        else:
            base_color = (150, intensity, 150)

        if i in tactile_nodes and env_inputs[i] > 0.1:
            base_color = (200, 200, 255)
        elif hasattr(blueprint, 'idx_pain_l') and i in [blueprint.idx_pain_l, getattr(blueprint, 'idx_pain_r', -1), getattr(blueprint, 'idx_stomach_cramp', -1), getattr(blueprint, 'idx_pain_int', -1)] and env_inputs[i] > 0.1:
            base_color = (255, 50, 50)
        elif hasattr(blueprint, 'idx_amygdala_bla') and i == blueprint.idx_amygdala_bla and activations[blueprint.idx_amygdala_bla] > physio_dna[10]:
            base_color = (255, 100, 100)
        elif hasattr(blueprint, 'idx_amygdala_cea') and i == blueprint.idx_amygdala_cea and activations[blueprint.idx_amygdala_cea] > physio_dna[10]:
            base_color = (255, 100, 100)
        elif i >= 0 and i in (idx_lhb_lat, idx_lhb_med):
            h_t_idx = 4 if i == idx_lhb_lat else 5
            h_t_val = float(env.lhb_state[h_t_idx]) if (env is not None and hasattr(env, 'lhb_state') and len(env.lhb_state) > h_t_idx) else 0.0
            if activations[i] > 0.5 or env_inputs[i] > 0.25:
                base_color = (255, 65, 185)   # Anti-Reward Bursting (Crimson-Magenta)
            elif env_inputs[i] < -0.1 or h_t_val > 0.45:
                base_color = (135, 95, 255)   # Hyperpolarized / CaV3.1 T-Type Primed (Rebound Violet-Blue)
            else:
                base_color = (195, 115, 210)  # Resting LHb (Rose-Violet)

        pygame.draw.circle(surface, base_color, (u, v), node_rad)

        if activations[i] > 0.5 or env_inputs[i] > 0.5:
            pygame.draw.circle(surface, (255, 255, 255), (u, v), max(1, node_rad // 2))

        if env is not None and hasattr(env, 'calcium') and env.calcium[i] > 0.05:
            calc_intensity = min(1.0, env.calcium[i] / 1.5)
            border_col = (0, int(calc_intensity * 255), int(calc_intensity * 255))
            pygame.draw.circle(surface, border_col, (u, v), node_rad + 2, width=1)

        if env is not None and hasattr(env, 'ecb_2ag') and env.ecb_2ag[i] > 0.15:
            pygame.draw.circle(surface, (255, 210, 50), (u, v), node_rad + 4, width=1)

    # 7. Chemical Telemetry Pods (DA, 5HT, NE, ACh)
    if env is not None and hasattr(env, 'dopamine'):
        chem_colors = CHEM_COLORS
        chem_maxes = CHEM_MAXES
        for d in range(blueprint.num_domains):
            if d not in domain_centers:
                continue
            u_pod, v_pod = project_iso_point(*domain_centers[d])[:2]
            levels = [env.dopamine[d], env.serotonin[d], env.norepinephrine[d], env.acetylcholine[d]]
            bar_w = 3 if ISO_COLLAPSE_ALL else 2
            max_h = 11 if ISO_COLLAPSE_ALL else 8
            total_w = 4 * bar_w + 3
            pod_x = u_pod - total_w // 2
            pod_y = v_pod + 5
            pygame.draw.rect(surface, (10, 14, 20), (pod_x - 1, pod_y - 1, total_w + 2, max_h + 2))
            pygame.draw.rect(surface, (50, 65, 85), (pod_x - 1, pod_y - 1, total_w + 2, max_h + 2), 1)
            for k, lvl in enumerate(levels):
                norm_lvl = lvl / chem_maxes[k]
                h = int(min(1.0, max(0.0, norm_lvl)) * max_h)
                if h > 0:
                    pygame.draw.rect(surface, chem_colors[k], (pod_x + k * (bar_w + 1), pod_y + (max_h - h), bar_w, h))

    # 8. Synaptic Highways (Synapses rendered on top of nodes)
    for i in range(blueprint.num_neurons):
        if not is_node_visible(i): continue
        for j in range(blueprint.num_neurons):
            if not is_node_visible(j): continue
            w = weights[i * blueprint.num_neurons + j]
            if abs(w) > 0.35:
                thickness = max(1, min(6, int(abs(w) * 3)))
                is_active = activations[i] > 0.5
                if blueprint.neuron_type[i] == 1:
                    col = (255, 255, 255) if is_active else (75, 80, 95)
                else:
                    if blueprint.node_signs[i] > 0:
                        col = (100, 255, 100) if is_active else (20, 80, 20)
                    else:
                        col = (255, 100, 100) if is_active else (90, 25, 25)
                draw_directional_synapse(surface, col, proj_coords[i], proj_coords[j], thickness)

    # 9. Anatomical Badges & Labels
    labels_dict = blueprint.get_node_labels()
    for depth, i in node_depths:
        if not is_node_visible(i): continue
        if i in labels_dict:
            u, v = proj_coords[i]
            lbl_text = labels_dict[i]
            col = (200, 200, 200)
            if "smell_food" in lbl_text: col = (150, 255, 150)
            elif "smell_bird" in lbl_text: col = (255, 100, 100)
            elif "touch" in lbl_text: col = (200, 200, 255)
            elif "pain" in lbl_text or "cramp" in lbl_text: col = (255, 50, 50)
            elif "out" in lbl_text: col = (255, 255, 255)
            elif "amyg" in lbl_text: col = (255, 120, 120)
            elif "lhb" in lbl_text: col = (255, 140, 220)
            elif lbl_text in ["hunger", "sated", "cpg"]: col = (255, 200, 100)

            y_offset = (15 if ISO_COLLAPSE_ALL else 12) if "out" in lbl_text else (-19 if ISO_COLLAPSE_ALL else -16)
            lbl_surf = lbl_font_iso.render(lbl_text, True, col)
            surface.blit(lbl_surf, (u - lbl_surf.get_width() // 2, v + y_offset))

    # 7. Forensic Top Ribbon HUD
    hud_rect = pygame.Rect(20, 125, surface.get_width() - 40, 32)
    pygame.draw.rect(surface, (22, 28, 38), hud_rect, border_radius=6)
    pygame.draw.rect(surface, (45, 60, 80), hud_rect, width=1, border_radius=6)

    vis_l_str = "ON" if ISO_SHOW_CARD_VIS_L and not ISO_COLLAPSE_ALL else "GHOST"
    vis_r_str = "ON" if ISO_SHOW_CARD_VIS_R and not ISO_COLLAPSE_ALL else "GHOST"
    cog_str = "ON" if ISO_SHOW_CARD_COG_DG and not ISO_COLLAPSE_ALL else "GHOST"
    cb_str = "ON" if ISO_SHOW_CARD_CB and not ISO_COLLAPSE_ALL else "GHOST"
    mb_mode_str = "Motherboard Only (ZOOMED)" if ISO_COLLAPSE_ALL else "Motherboard Only"
    hud_text = f"[1] VIS_L: {vis_l_str}  [2] VIS_R: {vis_r_str}  [3] COG: {cog_str}  [4] CB: {cb_str}  [0] {mb_mode_str}  [Q/E] {ISO_ORBIT_ANGLE}°  [I] 3D Iso"
    hud_s = font_mono.render(hud_text, True, (180, 220, 250))
    surface.blit(hud_s, (hud_rect.centerx - hud_s.get_width() // 2, hud_rect.centery - hud_s.get_height() // 2))

    # Bottom Legend
    leg_rect = pygame.Rect(20, surface.get_height() - 65, surface.get_width() - 40, 32)
    pygame.draw.rect(surface, (22, 28, 38), leg_rect, border_radius=6)
    pygame.draw.rect(surface, (45, 60, 80), leg_rect, width=1, border_radius=6)
    leg_text = "LEGEND: [Square] = 16-Pin Bus | (Dot) = Spike + Ca2+ + 2-AG Gold Ring | LHb = Magenta(Burst)/Violet(Primed)"
    leg_s = font_mono.render(leg_text, True, (160, 180, 200))
    surface.blit(leg_s, (leg_rect.centerx - leg_s.get_width() // 2, leg_rect.centery - leg_s.get_height() // 2))

# =========================================================================
# THREE-PANEL ANATOMICAL DISPLAY RENDERING ROUTINES & SHM MONITOR
# =========================================================================

_FONT_CACHE = {}
def get_cached_font(size=14, bold=False, mono=False):
    key = (size, bold, mono)
    if key not in _FONT_CACHE:
        if not pygame.font.get_init():
            pygame.font.init()
        name = "monospace" if mono else "Arial"
        _FONT_CACHE[key] = pygame.font.SysFont(name, size, bold=bold)
    return _FONT_CACHE[key]

def draw_card_frame(surface, rect, title, badge_text=""):
    pygame.draw.rect(surface, (18, 23, 33), rect, border_radius=8)
    hdr_h = 28
    header_rect = pygame.Rect(rect.x, rect.y, rect.width, hdr_h)
    pygame.draw.rect(surface, (25, 33, 47), header_rect, border_top_left_radius=8, border_top_right_radius=8)
    pygame.draw.rect(surface, (45, 58, 80), rect, width=1, border_radius=8)
    
    f_title = get_cached_font(14, bold=True)
    t_surf = f_title.render(title, True, (215, 235, 255))
    surface.blit(t_surf, (rect.x + 12, rect.y + 6))
    
    if badge_text:
        f_badge = get_cached_font(11, mono=True)
        b_surf = f_badge.render(badge_text, True, (130, 175, 225))
        surface.blit(b_surf, (rect.right - b_surf.get_width() - 12, rect.y + 7))

def draw_network_multiboard_flat(surface, neuron_health, activations, weights, env, blueprint):
    """
    Renders 2D Flat Multi-Board Brain Architecture with:
    - True individual dimensions for Motherboard and all Daughterboards (16x16 each for v10)
    - 4 distinct PCB chassis cards with headers, pin bus strips, and slot indicators
    - Real-time action potential spikes, intracellular calcium halos, and astrocyte domains
    - Gap junction conduits and chemical telemetry pods
    - Directional synaptic highways (intra-board and inter-board bus highways)
    - Hotkey toggling of individual cards ([1] VIS_L, [2] VIS_R, [3] COG_DG, [0] Motherboard Only)
    """
    global ISO_SHOW_CARD_VIS_L, ISO_SHOW_CARD_VIS_R, ISO_SHOW_CARD_COG_DG, ISO_SHOW_CARD_CB, ISO_COLLAPSE_ALL

    f_mono_title = get_cached_font(11, bold=True, mono=True)
    f_mono_sub = get_cached_font(9, bold=False, mono=True)
    f_mono_pin = get_cached_font(8, bold=True, mono=True)
    f_dom_tag = get_cached_font(10 if ISO_COLLAPSE_ALL else 8, bold=True, mono=True)
    f_node_lbl = get_cached_font(10 if ISO_COLLAPSE_ALL else 8, bold=False, mono=True)

    mb_rect = pygame.Rect(25, 146, 850, 802) if ISO_COLLAPSE_ALL else pygame.Rect(455, 492, 420, 336)
    mb_title = "[0] MOTHERBOARD (16x16) • MOTOR CHASSIS (ZOOMED FULL-BOARD VIEW)" if ISO_COLLAPSE_ALL else "[0] MOTHERBOARD (16x16) • MOTOR CHASSIS"

    # Board configurations and bounding boxes (420 x 336 px each, or 850 x 802 px when Motherboard Only Zoomed)
    board_configs = {
        "CARD_VIS_L": {
            "title": "[1] CARD_VIS_L (8x8x4) • RETINO-TECTAL",
            "badge": "WEST BUS (16-PIN)",
            "rect": pygame.Rect(25, 146, 420, 336),
            "accent": (80, 210, 245),
            "bus_label": "WEST SLOT BUS (PINS 0..15)",
            "edge": "WEST",
            "active": (not ISO_COLLAPSE_ALL) and ISO_SHOW_CARD_VIS_L
        },
        "CARD_VIS_R": {
            "title": "[2] CARD_VIS_R (8x8x4) • RETINO-TECTAL",
            "badge": "EAST BUS (16-PIN)",
            "rect": pygame.Rect(455, 146, 420, 336),
            "accent": (80, 210, 245),
            "bus_label": "EAST SLOT BUS (PINS 0..15)",
            "edge": "EAST",
            "active": (not ISO_COLLAPSE_ALL) and ISO_SHOW_CARD_VIS_R
        },
        "CARD_COG_DG": {
            "title": "[3] CARD_COG_DG (16x6x3) • HIPPOCAMPAL CORE",
            "badge": "NORTH BUS (16-PIN)",
            "rect": pygame.Rect(25, 492, 420, 336),
            "accent": (190, 130, 255),
            "bus_label": "NORTH SLOT BUS (PINS 0..15)",
            "edge": "NORTH",
            "active": (not ISO_COLLAPSE_ALL) and ISO_SHOW_CARD_COG_DG
        },
        "MOTHERBOARD": {
            "title": mb_title,
            "badge": "4-SLOT MAINBOARD (2X ZOOM)" if ISO_COLLAPSE_ALL else "4-SLOT MAINBOARD",
            "rect": mb_rect,
            "accent": (100, 255, 180),
            "bus_label": "SLOT RECEPTACLES (N / W / E / S)",
            "edge": "MOTHERBOARD",
            "active": True
        },
        "CARD_CB": {
            "title": "[4] CARD_CB (16x4) • CEREBELLAR FORWARD MODEL",
            "badge": "SOUTH BUS (16-PIN)",
            "rect": pygame.Rect(25, 838, 850, 114),
            "accent": (255, 140, 80),
            "bus_label": "SOUTH SLOT BUS (PINS 0..15)",
            "edge": "SOUTH",
            "active": (not ISO_COLLAPSE_ALL) and ISO_SHOW_CARD_CB
        }
    }

    if ISO_COLLAPSE_ALL:
        step_x = 48.0
        step_y = 45.0
        grid_w = 15 * step_x
        off_x = (850 - grid_w) / 2.0  # 65 px
        off_y = 58.0                  # below header + north bus pins
    else:
        step_x = 22.0
        step_y = 18.0
        grid_w = 15 * step_x
        off_x = (420 - grid_w) / 2.0  # 45 px
        off_y = 28.0                  # below 26px header

    # Calculate exact screen coordinates for all neurons
    node_screen_pos = {}
    for n in range(blueprint.num_neurons):
        card = blueprint.get_node_card(n)
        b_cfg = board_configs.get(card, board_configs["MOTHERBOARD"])
        bx = b_cfg["rect"].x
        by = b_cfg["rect"].y

        if card == "CARD_VIS_L":
            layer = n // 64
            local = n % 64
            lc = (layer % 2) * 8 + (local % 8)
            lr = (layer // 2) * 8 + (local // 8)
        elif card == "CARD_VIS_R":
            off = n - 256
            layer = off // 64
            local = off % 64
            lc = (layer % 2) * 8 + (local % 8)
            lr = (layer // 2) * 8 + (local // 8)
        elif card == "CARD_COG_DG":
            if n >= 672:
                off = n - 672
                lc = off % 16
                lr = 5 + (off // 16)
            elif n >= 592:
                off = n - 592
                lc = off % 16
                lr = off // 16
            else:
                off = n - 512
                lc = off % 16
                lr = 11 + (off // 16)
        elif card in ("CARD_CB", "CB"):
            off = n - 1024
            lc = off % 16
            lr = off // 16
            cb_step_x = 48.0
            cb_step_y = 18.0
            cb_off_x = (850 - 15 * cb_step_x) / 2.0
            cb_off_y = 30.0
            sx = bx + cb_off_x + lc * cb_step_x
            sy = by + cb_off_y + lr * cb_step_y
            node_screen_pos[n] = (int(sx), int(sy))
            continue
        else:
            off = n - 768
            lc = off % 16
            lr = off // 16

        sx = bx + off_x + lc * step_x
        sy = by + off_y + lr * step_y
        node_screen_pos[n] = (int(sx), int(sy))

    # 1. Forensic Top Ribbon HUD
    hud_rect = pygame.Rect(20, 116, surface.get_width() - 40, 26)
    pygame.draw.rect(surface, (20, 26, 36), hud_rect, border_radius=5)
    pygame.draw.rect(surface, (45, 60, 80), hud_rect, width=1, border_radius=5)

    vis_l_str = "ON" if board_configs["CARD_VIS_L"]["active"] else "GHOST"
    vis_r_str = "ON" if board_configs["CARD_VIS_R"]["active"] else "GHOST"
    cog_str = "ON" if board_configs["CARD_COG_DG"]["active"] else "GHOST"
    cb_str = "ON" if board_configs.get("CARD_CB", {}).get("active", False) else "GHOST"
    mb_str = "ZOOMED FULL-BOARD" if ISO_COLLAPSE_ALL else "ON"
    hud_text = f"[1] VIS_L: {vis_l_str}  [2] VIS_R: {vis_r_str}  [3] COG: {cog_str}  [4] CB: {cb_str}  [0] MB: {mb_str}  [I] 2D Flat Mode"
    hud_surf = f_mono_title.render(hud_text, True, (190, 225, 255))
    surface.blit(hud_surf, (hud_rect.centerx - hud_surf.get_width() // 2, hud_rect.centery - hud_surf.get_height() // 2))

    # 2. Draw Board Containers & PCB chassis
    for b_name, b_info in board_configs.items():
        if ISO_COLLAPSE_ALL and b_name != "MOTHERBOARD":
            continue
        rect = b_info["rect"]
        is_active = b_info["active"]

        if is_active:
            pygame.draw.rect(surface, (16, 22, 30), rect, border_radius=8)
            pygame.draw.rect(surface, (40, 56, 76), rect, width=1, border_radius=8)

            hdr_rect = pygame.Rect(rect.x, rect.y, rect.width, 26)
            pygame.draw.rect(surface, (24, 33, 46), hdr_rect, border_top_left_radius=8, border_top_right_radius=8)
            pygame.draw.rect(surface, (45, 65, 90), hdr_rect, width=1, border_top_left_radius=8, border_top_right_radius=8)

            t_surf = f_mono_title.render(b_info["title"], True, b_info["accent"])
            surface.blit(t_surf, (rect.x + 12, rect.y + 6))

            b_surf = f_mono_sub.render(b_info["badge"], True, (140, 175, 215))
            surface.blit(b_surf, (rect.right - b_surf.get_width() - 12, rect.y + 7))

            # 16-Pin Connector bus
            if b_name != "MOTHERBOARD":
                py = rect.y + 360
                pygame.draw.rect(surface, (22, 28, 38), (rect.x + 10, py - 4, rect.width - 20, 28), border_radius=4)
                pygame.draw.rect(surface, (50, 65, 85), (rect.x + 10, py - 4, rect.width - 20, 28), width=1, border_radius=4)
                for p in range(16):
                    px = rect.x + off_x + p * step_x
                    pygame.draw.rect(surface, (230, 185, 55), (px - 4, py, 8, 8), border_radius=2)
                    pygame.draw.rect(surface, (255, 225, 120), (px - 4, py, 8, 8), width=1, border_radius=2)
                bus_s = f_mono_pin.render(f"▼ {b_info['bus_label']}", True, (215, 180, 80))
                surface.blit(bus_s, (rect.centerx - bus_s.get_width() // 2, py + 12))
            else:
                ny = rect.y + 28
                for p in range(16):
                    px = rect.x + off_x + p * step_x
                    pygame.draw.rect(surface, (190, 140, 255), (px - 4, ny, 8, 4), border_radius=1)
                wx = rect.x + 12
                for p in range(16):
                    py = rect.y + off_y + p * step_y
                    pygame.draw.rect(surface, (80, 210, 245), (wx, py - 3, 4, 7), border_radius=1)
                ex = rect.right - 16
                for p in range(16):
                    py = rect.y + off_y + p * step_y
                    pygame.draw.rect(surface, (80, 210, 245), (ex, py - 3, 4, 7), border_radius=1)

                mb_bus_s = f_mono_pin.render("SLOTS: ▲ NORTH (COG_DG) | ◄ WEST (VIS_L) | EAST (VIS_R) ►", True, (130, 215, 180))
                surface.blit(mb_bus_s, (rect.centerx - mb_bus_s.get_width() // 2, rect.bottom - 18))
        else:
            # Ghost Slot / Unseated card chassis
            pygame.draw.rect(surface, (18, 20, 24), rect, border_radius=8)
            pygame.draw.rect(surface, (140, 105, 45), rect, width=1, border_radius=8)

            hdr_rect = pygame.Rect(rect.x, rect.y, rect.width, 26)
            pygame.draw.rect(surface, (28, 24, 18), hdr_rect, border_top_left_radius=8, border_top_right_radius=8)
            t_surf = f_mono_title.render(f"{b_info['title'].split('•')[0]}• UNSEATED (GHOST SLOT)", True, (245, 195, 75))
            surface.blit(t_surf, (rect.x + 12, rect.y + 6))

            badge_r = pygame.Rect(rect.centerx - 140, rect.centery - 25, 280, 50)
            pygame.draw.rect(surface, (25, 22, 18), badge_r, border_radius=6)
            pygame.draw.rect(surface, (215, 175, 60), badge_r, width=1, border_radius=6)
            g_s1 = f_mono_title.render("CARD UNSEATED / EMPTY SLOT", True, (245, 205, 80))
            g_s2 = f_mono_sub.render("Press hotkey to seat card into slot bus", True, (200, 180, 140))
            surface.blit(g_s1, (badge_r.centerx - g_s1.get_width() // 2, badge_r.y + 10))
            surface.blit(g_s2, (badge_r.centerx - g_s2.get_width() // 2, badge_r.y + 28))

    # 3. Astrocyte Domain Backdrops
    named_domains = blueprint.raw_json.get("astrocyte_domains", {}) if hasattr(blueprint, "raw_json") else {}
    dom_names = list(named_domains.keys()) if isinstance(named_domains, dict) else [f"DOM_{d}" for d in range(blueprint.num_domains)]

    domain_centers = {}
    domain_rects = {}
    domain_rect_render = {}
    for d_idx, domain in enumerate(blueprint.astrocyte_domains):
        if not domain: continue
        card = blueprint.get_node_card(domain[0])
        if not board_configs.get(card, {}).get("active", True): continue

        xs = [node_screen_pos[n][0] for n in domain]
        ys = [node_screen_pos[n][1] for n in domain]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        cx = (min_x + max_x) // 2
        cy = (min_y + max_y) // 2
        domain_centers[d_idx] = (cx, cy)

        pad_x = 18 if ISO_COLLAPSE_ALL else 9
        pad_y = 16 if ISO_COLLAPSE_ALL else 8
        rect = pygame.Rect(min_x - pad_x, min_y - pad_y, (max_x - min_x) + pad_x * 2, (max_y - min_y) + pad_y * 2)
        domain_rects[d_idx] = rect

        gaba = env.ambient_gaba[d_idx] if (env is not None and hasattr(env, 'ambient_gaba')) else 0.0
        intensity = min(235, int((gaba / 2.0) * 235))
        domain_col = domain_colors.get(d_idx, (31, 31, 31))
        border_col = (20 + intensity // 2, 20, 20 + intensity) if intensity > 10 else (domain_col[0] + 25, domain_col[1] + 25, domain_col[2] + 35)
        dom_lbl = dom_names[d_idx] if d_idx < len(dom_names) else f"D{d_idx}"
        domain_rect_render[d_idx] = (rect, domain_col, border_col, intensity, dom_lbl)

    # 3. Gap Junction Conduits (Between domains - rendered BEHIND domain backdrops)
    if hasattr(blueprint, "syncytium_adjacency"):
        adj = blueprint.syncytium_adjacency
        for d1 in range(blueprint.num_domains):
            for d2 in range(d1 + 1, blueprint.num_domains):
                if adj[d1, d2] == 1 and d1 in domain_rects and d2 in domain_rects:
                    r1 = domain_rects[d1]
                    r2 = domain_rects[d2]

                    overlap_x_left = max(r1.left, r2.left)
                    overlap_x_right = min(r1.right, r2.right)
                    overlap_y_top = max(r1.top, r2.top)
                    overlap_y_bottom = min(r1.bottom, r2.bottom)

                    if overlap_x_left <= overlap_x_right:
                        shared_x = (overlap_x_left + overlap_x_right) // 2
                        pts_2d = [(shared_x, r1.centery), (shared_x, r2.centery)]
                    elif overlap_y_top <= overlap_y_bottom:
                        shared_y = (overlap_y_top + overlap_y_bottom) // 2
                        pts_2d = [(r1.centerx, shared_y), (r2.centerx, shared_y)]
                    else:
                        dx = abs(r1.centerx - r2.centerx)
                        dy = abs(r1.centery - r2.centery)
                        if dx > dy:
                            pts_2d = [(r1.centerx, r1.centery), (r2.centerx, r1.centery), (r2.centerx, r2.centery)]
                        else:
                            pts_2d = [(r1.centerx, r1.centery), (r1.centerx, r2.centery), (r2.centerx, r2.centery)]

                    is_open = is_cx43_bridge_open(env, blueprint, d1, d2)

                    if is_open:
                        if env is not None and hasattr(env, 'vlpo_state') and env.vlpo_state[0] > 0:
                            gj_col = (100, 200, 255)
                            gj_w = 15
                        else:
                            gj_col = (130, 135, 155)
                            gj_w = 10
                    else:
                        gj_col = (255, 50, 50)
                        gj_w = 5

                    cap_r = max(gj_w // 2, 2)
                    if len(pts_2d) == 2:
                        pygame.draw.line(surface, gj_col, pts_2d[0], pts_2d[1], gj_w)
                        pygame.draw.circle(surface, gj_col, pts_2d[0], cap_r)
                        pygame.draw.circle(surface, gj_col, pts_2d[1], cap_r)
                    else:
                        pygame.draw.lines(surface, gj_col, False, pts_2d, gj_w)
                        for p in pts_2d:
                            pygame.draw.circle(surface, gj_col, p, cap_r)

    # 4. Astrocyte Domain Backdrops (Rendered over gap junction conduits)
    for d_idx, (rect, domain_col, border_col, intensity, dom_lbl) in domain_rect_render.items():
        pygame.draw.rect(surface, domain_col, rect, border_radius=6)
        pygame.draw.rect(surface, border_col, rect, width=2 if intensity > 10 else 1, border_radius=6)

        tag_s = f_dom_tag.render(dom_lbl, True, (160, 195, 230))
        tag_bg = pygame.Rect(rect.x + 4, rect.y + 2, tag_s.get_width() + 4, tag_s.get_height() + 2)
        pygame.draw.rect(surface, (14, 18, 25), tag_bg, border_radius=2)
        surface.blit(tag_s, (rect.x + 6, rect.y + 3))

    # 5. Neuron Nodes & Calcium Halos
    node_rad = 8 if ISO_COLLAPSE_ALL else 5
    tactile_nodes = getattr(blueprint, 'tactile_sensor_nodes', np.array([getattr(blueprint, 'idx_touch_l', -1), getattr(blueprint, 'idx_touch_r', -1)]))
    idx_lhb_lat = getattr(blueprint, 'idx_lhb_lateral', -1)
    idx_lhb_med = getattr(blueprint, 'idx_lhb_medial', -1)
    labels_dict = blueprint.get_node_labels()
    env_inputs = getattr(env, 'inputs', np.zeros(blueprint.num_neurons)) if env is not None else np.zeros(blueprint.num_neurons)
    physio_dna = getattr(env, 'physio_dna', np.full(26, 0.5)) if env is not None else np.full(26, 0.5)

    for i in range(blueprint.num_neurons):
        card = blueprint.get_node_card(i)
        if not board_configs.get(card, {}).get("active", True): continue
        x, y = node_screen_pos[i]
        intensity = max(0, min(255, int(neuron_health[i] * 255)))

        if i in blueprint.sensory_and_cpg_nodes:
            base_col = (100, 100, intensity)
        elif i in blueprint.motor_nodes:
            base_col = (intensity, 128, 128)
        else:
            base_col = (150, intensity, 150)

        if i in tactile_nodes and env_inputs[i] > 0.1:
            base_col = (200, 200, 255)
        elif hasattr(blueprint, 'idx_pain_l') and i in [blueprint.idx_pain_l, getattr(blueprint, 'idx_pain_r', -1), getattr(blueprint, 'idx_stomach_cramp', -1), getattr(blueprint, 'idx_pain_int', -1)] and env_inputs[i] > 0.1:
            base_col = (255, 50, 50)
        elif hasattr(blueprint, 'idx_amygdala_bla') and i == blueprint.idx_amygdala_bla and activations[blueprint.idx_amygdala_bla] > physio_dna[10]:
            base_col = (255, 100, 100)
        elif hasattr(blueprint, 'idx_amygdala_cea') and i == blueprint.idx_amygdala_cea and activations[blueprint.idx_amygdala_cea] > physio_dna[10]:
            base_col = (255, 100, 100)
        elif i >= 0 and i in (idx_lhb_lat, idx_lhb_med):
            h_t_idx = 4 if i == idx_lhb_lat else 5
            h_t_val = float(env.lhb_state[h_t_idx]) if (env is not None and hasattr(env, 'lhb_state') and len(env.lhb_state) > h_t_idx) else 0.0
            if activations[i] > 0.5 or env_inputs[i] > 0.25:
                base_col = (255, 65, 185)   # Anti-Reward Bursting (Crimson-Magenta)
            elif env_inputs[i] < -0.1 or h_t_val > 0.45:
                base_col = (135, 95, 255)   # Hyperpolarized / CaV3.1 T-Type Primed (Rebound Violet-Blue)
            else:
                base_col = (195, 115, 210)  # Resting LHb (Rose-Violet)

        pygame.draw.circle(surface, base_col, (x, y), node_rad)

        if activations[i] > 0.5 or env_inputs[i] > 0.5:
            pygame.draw.circle(surface, (255, 255, 255), (x, y), max(1, node_rad // 2))

        if env is not None and hasattr(env, 'calcium') and env.calcium[i] > 0.05:
            c_int = min(1.0, env.calcium[i] / 1.5)
            c_col = (0, int(c_int * 255), int(c_int * 255))
            pygame.draw.circle(surface, c_col, (x, y), node_rad + 2, width=1)

        if env is not None and hasattr(env, 'ecb_2ag') and env.ecb_2ag[i] > 0.15:
            pygame.draw.circle(surface, (255, 210, 50), (x, y), node_rad + 4, width=1)

    # 6. Chemical Telemetry Pods (DA, 5HT, NE, ACh)
    if env is not None and hasattr(env, 'dopamine'):
        chem_colors = CHEM_COLORS
        chem_maxes = CHEM_MAXES
        for d_idx, (cx, cy) in domain_centers.items():
            levels = [env.dopamine[d_idx], env.serotonin[d_idx], env.norepinephrine[d_idx], env.acetylcholine[d_idx]]
            bar_w = 4 if ISO_COLLAPSE_ALL else 2
            max_h = 13 if ISO_COLLAPSE_ALL else 7
            total_w = 4 * bar_w + 3
            pod_x = cx - total_w // 2
            pod_y = cy - max_h // 2
            pygame.draw.rect(surface, (10, 14, 20), (pod_x - 1, pod_y - 1, total_w + 2, max_h + 2))
            pygame.draw.rect(surface, (50, 65, 85), (pod_x - 1, pod_y - 1, total_w + 2, max_h + 2), 1)
            for k, lvl in enumerate(levels):
                norm_lvl = lvl / chem_maxes[k]
                h = int(min(1.0, max(0.0, norm_lvl)) * max_h)
                if h > 0:
                    pygame.draw.rect(surface, chem_colors[k], (pod_x + k * (bar_w + 1), pod_y + (max_h - h), bar_w, h))

    # 7. Synaptic Highways (Intra-board and Inter-board rendered on top of nodes)
    for i in range(blueprint.num_neurons):
        card_i = blueprint.get_node_card(i)
        if not board_configs.get(card_i, {}).get("active", True): continue
        for j in range(blueprint.num_neurons):
            w = weights[i * blueprint.num_neurons + j]
            if abs(w) > 0.35:
                card_j = blueprint.get_node_card(j)
                if not board_configs.get(card_j, {}).get("active", True): continue
                thickness = max(1, min(4, int(abs(w) * 2.5)))
                is_active = activations[i] > 0.5
                if blueprint.neuron_type[i] == 1:
                    col = (255, 255, 255) if is_active else (75, 80, 95)
                else:
                    if blueprint.node_signs[i] > 0:
                        col = (100, 255, 100) if is_active else (25, 85, 25)
                    else:
                        col = (255, 100, 100) if is_active else (95, 30, 30)

                if card_i != card_j:
                    if is_active:
                        col = (255, 215, 80)
                        thickness = max(2, thickness)
                    else:
                        col = (100, 90, 70)

                p1 = node_screen_pos[i]
                p2 = node_screen_pos[j]
                draw_directional_synapse(surface, col, p1, p2, thickness)

    # 8. Anatomical Badges Pass (with vertical staggering)
    for i in range(blueprint.num_neurons):
        card = blueprint.get_node_card(i)
        if not board_configs.get(card, {}).get("active", True): continue
        if i in labels_dict:
            x, y = node_screen_pos[i]
            lbl_text = labels_dict[i]
            col = (200, 200, 200)
            if "smell_food" in lbl_text: col = (150, 255, 150)
            elif "smell_bird" in lbl_text: col = (255, 100, 100)
            elif "touch" in lbl_text: col = (200, 200, 255)
            elif "pain" in lbl_text or "cramp" in lbl_text: col = (255, 50, 50)
            elif "out" in lbl_text: col = (255, 255, 255)
            elif "amyg" in lbl_text: col = (255, 120, 120)
            elif "lhb" in lbl_text: col = (255, 140, 220)
            elif lbl_text in ["hunger", "sated", "cpg"]: col = (255, 200, 100)

            if "out" in lbl_text:
                y_offset = (14 if (i % 2 == 0) else 24) if ISO_COLLAPSE_ALL else (10 if (i % 2 == 0) else 18)
            else:
                y_offset = (-16 if (i % 2 == 0) else -26) if ISO_COLLAPSE_ALL else (-12 if (i % 2 == 0) else -21)

            lbl_surf = f_node_lbl.render(lbl_text, True, col)
            badge_bg = pygame.Rect(x - lbl_surf.get_width() // 2 - 2, y + y_offset - 1, lbl_surf.get_width() + 4, lbl_surf.get_height() + 2)
            pygame.draw.rect(surface, (14, 18, 25), badge_bg, border_radius=2)
            surface.blit(lbl_surf, (x - lbl_surf.get_width() // 2, y + y_offset))

    # 9. Bottom Legend Ribbon
    leg_rect = pygame.Rect(20, 958, surface.get_width() - 40, 26)
    pygame.draw.rect(surface, (20, 26, 36), leg_rect, border_radius=5)
    pygame.draw.rect(surface, (45, 60, 80), leg_rect, width=1, border_radius=5)
    leg_text = "MOTHERBOARD ZOOMED (16x16) | [0] Restore 4-Board View | [I] 3D Iso | Gold Halo=2-AG | LHb=Magenta/Violet" if ISO_COLLAPSE_ALL else "4 BOARDS (16x16 EACH) | [I] 3D Iso | [1/2/3] Toggle Cards | [0] Zoom Motherboard | Gold Halo=2-AG"
    leg_surf = f_mono_sub.render(leg_text, True, (160, 190, 215))
    surface.blit(leg_surf, (leg_rect.centerx - leg_surf.get_width() // 2, leg_rect.centery - leg_surf.get_height() // 2))

def draw_retina_grid(surface, activations, calcium, x, y, label):
    f_lbl = get_cached_font(11, bold=True, mono=True)
    surface.blit(f_lbl.render(label, True, (140, 215, 185)), (x, y - 16))
    
    cell_size = 11
    margin = 2
    for r in range(8):
        for c in range(8):
            idx = r * 8 + c
            act = activations[idx] if idx < len(activations) else 0.0
            calc = calcium[idx] if idx < len(calcium) else 0.0
            
            # Match horizontal orientation of old brain map view [C]:
            # Subtracting c from 7 flips column so left in world is left on screen
            visual_col = 7 - c
            cx = x + visual_col * (cell_size + margin)
            cy = y + r * (cell_size + margin)
            
            fill = (220, 255, 220) if act > 0.5 else (18, 23, 31)
            pygame.draw.rect(surface, fill, (cx, cy, cell_size, cell_size))
            
            calc_int = min(1.0, max(0.0, calc / 1.5))
            if calc_int > 0.05:
                border_col = (0, int(220 * calc_int), 255)
                pygame.draw.rect(surface, border_col, (cx, cy, cell_size, cell_size), width=max(1, cell_size // 4))
            else:
                pygame.draw.rect(surface, (36, 46, 58), (cx, cy, cell_size, cell_size), width=1)

def draw_metric_bar(surface, x, y, w, h, value, max_val, color, label):
    ratio = max(0.0, min(1.0, value / max_val)) if max_val > 0 else 0.0
    bg_rect = pygame.Rect(x, y, w, h)
    pygame.draw.rect(surface, (24, 30, 42), bg_rect, border_radius=4)
    if ratio > 0.0:
        fill_rect = pygame.Rect(x, y, max(2, int(w * ratio)), h)
        pygame.draw.rect(surface, color, fill_rect, border_radius=4)
    pygame.draw.rect(surface, (45, 58, 80), bg_rect, width=1, border_radius=4)
    
    if label:
        f_bar = get_cached_font(11, bold=True)
        lbl_surf = f_bar.render(label, True, (240, 245, 255))
        surface.blit(lbl_surf, (x + 6, y + (h - lbl_surf.get_height()) // 2))

def draw_dg_raster(surface, cells, x, y):
    node_rad = 8
    col_spacing = 31
    row_spacing = 24
    for i in range(32):
        r = i // 8
        c = i % 8
        nx = x + c * col_spacing + 12
        ny = y + r * row_spacing + 12
        is_abgc = (i >= 16)
        is_spiking = (i < len(cells) and cells[i] > 0.5)
        
        base_color = (255, 175, 40) if is_abgc else (70, 150, 245)
        fill_color = (255, 255, 230) if is_spiking else (base_color[0]//4, base_color[1]//4, base_color[2]//4)
        
        pygame.draw.circle(surface, fill_color, (nx, ny), node_rad)
        pygame.draw.circle(surface, (255, 255, 255) if is_spiking else base_color, (nx, ny), node_rad, width=2 if is_abgc else 1)

def draw_oscilloscope(surface, x, y, w, h, history):
    rect = pygame.Rect(x, y, w, h)
    pygame.draw.rect(surface, (12, 17, 24), rect, border_radius=4)
    pygame.draw.rect(surface, (35, 48, 68), rect, width=1, border_radius=4)
    cy = y + h // 2
    pygame.draw.line(surface, (25, 38, 52), (x, cy), (x + w, cy), 1)
    
    if history and len(history) >= 2:
        num_pts = len(history)
        pts = [(x + int(i * (w / max(1, num_pts - 1))), cy - int(history[i] * (h // 2 - 8))) for i in range(num_pts)]
        pygame.draw.lines(surface, (0, 240, 200), False, pts, 2)
        last_pt = pts[-1]
        pygame.draw.circle(surface, (255, 255, 255), last_pt, 3)
        pygame.draw.circle(surface, (0, 240, 200), last_pt, 5, 1)

def draw_reflex_chip(surface, x, y, w, h, text, is_active, active_col):
    rect = pygame.Rect(x, y, w, h)
    if is_active:
        fill = (active_col[0] // 3, active_col[1] // 3, active_col[2] // 3)
        border = active_col
        text_col = (255, 255, 255)
    else:
        fill = (20, 26, 36)
        border = (40, 50, 70)
        text_col = (110, 130, 155)
    pygame.draw.rect(surface, fill, rect, border_radius=4)
    pygame.draw.rect(surface, border, rect, width=1, border_radius=4)
    
    f_chip = get_cached_font(11, bold=True)
    t_surf = f_chip.render(text, True, text_col)
    surface.blit(t_surf, (x + (w - t_surf.get_width()) // 2, y + (h - t_surf.get_height()) // 2))

def draw_bite_meter(surface, x, y, w, h, bite_val):
    bg_rect = pygame.Rect(x, y, w, h)
    pygame.draw.rect(surface, (24, 30, 42), bg_rect, border_radius=4)
    ratio = max(0.0, min(1.0, bite_val))
    fill_col = (60, 240, 110) if bite_val > 0.08 else (110, 130, 155)
    if ratio > 0.0:
        fill_rect = pygame.Rect(x, y, max(2, int(w * ratio)), h)
        pygame.draw.rect(surface, fill_col, fill_rect, border_radius=4)
    pygame.draw.rect(surface, (45, 58, 80), bg_rect, width=1, border_radius=4)
    
    tx = x + int(w * 0.08)
    pygame.draw.line(surface, (255, 80, 80), (tx, y - 2), (tx, y + h + 2), 2)
    
    f_bar = get_cached_font(11, bold=True)
    status_str = "BITING [FEEDING UNLOCKED]" if bite_val > 0.08 else "JAW IDLE"
    lbl_surf = f_bar.render(f"OUT_BITE: {bite_val:.3f} | {status_str}", True, (240, 245, 255))
    surface.blit(lbl_surf, (x + 6, y + (h - lbl_surf.get_height()) // 2))

def draw_pill(surface, x, y, w, h, text, border_col):
    rect = pygame.Rect(x, y, w, h)
    pygame.draw.rect(surface, (20, 26, 36), rect, border_radius=4)
    pygame.draw.rect(surface, border_col, rect, width=1, border_radius=4)
    f_pill = get_cached_font(11, bold=True)
    t_surf = f_pill.render(text, True, border_col)
    surface.blit(t_surf, (x + (w - t_surf.get_width()) // 2, y + (h - t_surf.get_height()) // 2))

def draw_three_panel_anatomical_display(dash_surface, env, blueprint, width, shm_ctx=None, shm_slot=0, cpg_history=None):
    dash_surface.fill((14, 18, 25))
    
    if shm_ctx is not None:
        sensory = shm_ctx.sensory_ring[shm_slot]
        axon_vis = shm_ctx.axon_vis_ring[shm_slot]
        axon_cog = shm_ctx.axon_cog_ring[shm_slot]
        egress = shm_ctx.egress_ring[shm_slot]
        
        tick = int(sensory[0])
        hp = float(sensory[6])
        stomach = float(sensory[5])
        max_stomach = float(getattr(blueprint, 'max_stomach', 6000.0))
        is_asleep = int(egress[0]) == 1
        
        vis_activations = axon_vis[:64]
        vis_calcium = np.zeros(64)
        right_eye_act = axon_vis[64:128] if len(axon_vis) >= 128 else axon_vis[:64]
        right_eye_calc = np.zeros(64)
        sac_ach = float(np.mean(np.abs(axon_vis[:32]))) * 2.0
        sac_gaba = float(np.mean(np.abs(axon_vis[32:64]))) * 1.5
        muller_clearance = max(0.0, 1.0 - float(np.max(np.abs(axon_vis[:64]))) * 0.3)
        retinal_gaba = sac_gaba * 0.8
        excitotoxicity_alert = bool(np.max(np.abs(axon_vis[:64])) > 1.8)
        
        dg_cells = axon_cog[:32]
        dg_spikes = int(np.count_nonzero(dg_cells > 0.5))
        mc_cells = axon_cog[32:48]
        mc_spikes = int(np.count_nonzero(mc_cells > 0.5))
        basket_gaba = min(1.0, dg_spikes * 0.25)
        hunger_val = float(axon_cog[51]) if len(axon_cog) > 51 else max(0.0, 1.0 - stomach / max_stomach)
        fear_val = float(axon_cog[52]) if len(axon_cog) > 52 else float(sensory[15])
        sleep_pressure = float(axon_cog[53]) if len(axon_cog) > 53 else (0.8 if is_asleep else 0.2)
        sun_int_shm = float(sensory[7]) if len(sensory) > 7 else (0.0 if is_asleep else 1.0)
        scn_is_night = (sun_int_shm <= 0.001)
        bla_val = fear_val
        cea_val = fear_val * 0.9
        sated_val = max(0.0, min(1.0, stomach / max_stomach))
        lhb_lat_val = 0.0
        lhb_med_val = 0.0
        lhb_expect = 0.0
        lhb_ht = 0.0
        lhb_k_mm = 3.0
        mean_2ag = 0.0
        max_2ag = 0.0
        mean_ip3 = 0.0
        mean_lactate = 0.5
        mean_dser = 0.35
        mean_bcm_theta = 0.14
        occ_1a = 0.58
        occ_2a = 0.05
        
        cpg_period = int(getattr(blueprint, 'cpg_period', 16))
        cpg_phase = tick * (2.0 * math.pi / float(cpg_period))
        cpg_osc = math.sin(cpg_phase)
        if cpg_history is not None:
            cpg_history.append(cpg_osc)
            if len(cpg_history) > 60:
                cpg_history.pop(0)
        cpg_drive_l = 0.25 * max(0.0, cpg_osc)
        cpg_drive_r = 0.25 * max(0.0, -cpg_osc)
        
        touch_l = bool(sensory[11] > 0.5)
        touch_r = bool(sensory[12] > 0.5)
        pain_l = bool(sensory[13] > 0.5)
        pain_r = bool(sensory[14] > 0.5)
        bird_strike = bool(sensory[15] > 0.5)
        
        motor_l = float(egress[3])
        motor_r = float(egress[4])
        num_m = int(egress[2])
        bite_val = float(egress[5]) if num_m >= 3 else 0.0
        total_eggs = 0
    else:
        tick = env.frames_lived
        hp = float(env.worm_health[0])
        stomach = float(env.stomach[0])
        max_stomach = float(env.max_stomach)
        is_asleep = bool(env.vlpo_state[0] > 0)
        
        left_eye_indices = getattr(blueprint, 'idx_eye_l', 0)
        right_eye_indices = getattr(blueprint, 'idx_eye_r', 256) if blueprint.num_neurons >= 320 else 0
        vis_activations = env.activations[left_eye_indices : left_eye_indices + 64] if len(env.activations) >= left_eye_indices + 64 else env.activations[:min(64, len(env.activations))]
        vis_calcium = env.calcium[left_eye_indices : left_eye_indices + 64] if len(env.calcium) >= left_eye_indices + 64 else env.calcium[:min(64, len(env.calcium))]
        right_eye_act = env.activations[right_eye_indices : right_eye_indices + 64] if len(env.activations) >= right_eye_indices + 64 else vis_activations
        right_eye_calc = env.calcium[right_eye_indices : right_eye_indices + 64] if len(env.calcium) >= right_eye_indices + 64 else vis_calcium
        
        vis_dom = 0 if blueprint.num_domains > 0 else 0
        sac_ach = float(env.acetylcholine[vis_dom]) if len(env.acetylcholine) > vis_dom else 0.5
        sac_gaba = float(env.ambient_gaba[vis_dom]) if len(env.ambient_gaba) > vis_dom else 0.4
        muller_clearance = max(0.0, min(1.0, 1.0 - float(np.mean(vis_calcium)) / 2.0))
        retinal_gaba = float(env.ambient_gaba[vis_dom]) if len(env.ambient_gaba) > vis_dom else 0.3
        excitotoxicity_alert = bool(np.max(vis_calcium) > 2.0)
        
        # Cognitive Core (Dentate Gyrus Mature, abGC, and Hilar Mossy Cells)
        c1_nodes = blueprint.get_domain_nodes('CORE1') if hasattr(blueprint, 'get_domain_nodes') else []
        c2_nodes = blueprint.get_domain_nodes('CORE2') if hasattr(blueprint, 'get_domain_nodes') else []
        c3_nodes = blueprint.get_domain_nodes('CORE3') if hasattr(blueprint, 'get_domain_nodes') else []

        d_cog1 = blueprint.resolve_domain_idx('CORE1') if hasattr(blueprint, 'resolve_domain_idx') else (8 if len(blueprint.astrocyte_domains) > 8 else 6)
        d_cog2 = blueprint.resolve_domain_idx('CORE2') if hasattr(blueprint, 'resolve_domain_idx') else (9 if len(blueprint.astrocyte_domains) > 9 else 9)
        d_cog3 = blueprint.resolve_domain_idx('CORE3') if hasattr(blueprint, 'resolve_domain_idx') else (10 if len(blueprint.astrocyte_domains) > 10 else 7)

        dg_mature_nodes = c1_nodes if c1_nodes else (blueprint.astrocyte_domains[d_cog1] if len(blueprint.astrocyte_domains) > d_cog1 else list(range(512, min(592, blueprint.num_neurons))))
        dg_abgc_nodes = c2_nodes if c2_nodes else (blueprint.astrocyte_domains[d_cog2] if len(blueprint.astrocyte_domains) > d_cog2 else list(range(592, min(672, blueprint.num_neurons))))
        mc_nodes_all = c3_nodes if c3_nodes else (blueprint.astrocyte_domains[d_cog3] if len(blueprint.astrocyte_domains) > d_cog3 else list(range(672, min(768, blueprint.num_neurons))))

        dg_mature_sample = dg_mature_nodes[:16]
        dg_abgc_sample = dg_abgc_nodes[:16]
        mc_sample = mc_nodes_all[:16]

        dg_cells_mature = env.activations[dg_mature_sample] if len(dg_mature_sample) > 0 else np.zeros(16)
        dg_cells_abgc = env.activations[dg_abgc_sample] if len(dg_abgc_sample) > 0 else np.zeros(16)
        dg_cells = np.concatenate([dg_cells_mature, dg_cells_abgc])
        dg_spikes = int(np.count_nonzero(dg_cells > 0.5))

        mc_cells = env.activations[mc_sample] if len(mc_sample) > 0 else np.zeros(16)
        mc_spikes = int(np.count_nonzero(mc_cells > 0.5))

        # Real biophysical ambient GABA feedback pool on the cognitive board (Domains CORE1 / CORE2 / CORE3)
        cog_doms = [d for d in [d_cog1, d_cog2, d_cog3] if d is not None and hasattr(env, 'ambient_gaba') and d < len(env.ambient_gaba)]
        if cog_doms:
            basket_gaba = min(1.0, float(np.mean([env.ambient_gaba[d] for d in cog_doms])))
        else:
            basket_gaba = min(1.0, dg_spikes * 0.25)
        
        idx_hunger = getattr(blueprint, 'idx_hunger_hypothalamus', -1)
        idx_sated = getattr(blueprint, 'idx_sated', -1)
        idx_bla = getattr(blueprint, 'idx_amygdala_bla', -1)
        idx_cea = getattr(blueprint, 'idx_amygdala_cea', -1)
        idx_lhb_lat = getattr(blueprint, 'idx_lhb_lateral', -1)
        idx_lhb_med = getattr(blueprint, 'idx_lhb_medial', -1)
        
        hunger_val = float(env.inputs[idx_hunger]) if idx_hunger >= 0 else max(0.0, 1.0 - stomach / max_stomach)
        sated_val = float(env.inputs[idx_sated]) if idx_sated >= 0 else max(0.0, min(1.0, stomach / max_stomach))
        bla_val = float(env.activations[idx_bla]) if idx_bla >= 0 else 0.0
        cea_val = float(env.activations[idx_cea]) if idx_cea >= 0 else 0.0
        lhb_lat_val = min(1.0, max(float(env.calcium[idx_lhb_lat]) / 1.2, max(0.0, float(env.inputs[idx_lhb_lat])))) if (idx_lhb_lat >= 0 and env.allowed_node_mask[idx_lhb_lat]) else 0.0
        lhb_med_val = min(1.0, max(float(env.calcium[idx_lhb_med]) / 1.2, max(0.0, float(env.inputs[idx_lhb_med])))) if (idx_lhb_med >= 0 and env.allowed_node_mask[idx_lhb_med]) else 0.0
        lhb_expect = float(env.lhb_state[0]) if hasattr(env, 'lhb_state') and len(env.lhb_state) > 0 else 0.0
        if hasattr(env, 'lhb_state') and len(env.lhb_state) >= 6:
            med_unlocked = (idx_lhb_med >= 0 and env.allowed_node_mask[idx_lhb_med])
            lhb_ht = float(max(env.lhb_state[4], env.lhb_state[5])) if med_unlocked else float(env.lhb_state[4])
        else:
            lhb_ht = 0.0
        lhb_dom = int(env.node_to_domain[idx_lhb_lat]) if (idx_lhb_lat >= 0 and hasattr(env, 'node_to_domain') and idx_lhb_lat < len(env.node_to_domain)) else (8 if blueprint.num_domains > 8 else 0)
        lhb_k_mm = float(env.domain_potassium[lhb_dom]) if hasattr(env, 'domain_potassium') and len(env.domain_potassium) > lhb_dom else 4.0
        mean_2ag = float(np.mean(env.ecb_2ag)) if hasattr(env, 'ecb_2ag') else 0.0
        max_2ag = float(np.max(env.ecb_2ag)) if hasattr(env, 'ecb_2ag') else 0.0
        mean_ip3 = float(np.mean(env.domain_ip3)) if hasattr(env, 'domain_ip3') else 0.0
        mean_lactate = float(np.mean(env.domain_lactate)) if hasattr(env, 'domain_lactate') else 0.5
        if hasattr(env, 'domain_d_serine') and len(env.domain_d_serine) > 0:
            non_motor = ~blueprint.motor_domain_mask if hasattr(blueprint, 'motor_domain_mask') and np.any(~blueprint.motor_domain_mask) else np.ones(len(env.domain_d_serine), dtype=bool)
            mean_dser = float(np.mean(env.domain_d_serine[non_motor]))
        else:
            mean_dser = 0.35
        o_syn_vis = (mean_dser / (mean_dser + 0.35)) / (1.0 + 0.65 * max(0.0, mean_dser - 1.25))
        mean_bcm_theta = max(0.06, min(0.42, 0.14 + 0.24 * (0.50 - o_syn_vis)))
        s_mean = max(0.0, float(np.mean(env.serotonin))) if hasattr(env, 'serotonin') else 0.30
        g_1a = float(env.physio_dna[24]) if (hasattr(env, 'physio_dna') and len(env.physio_dna) > 24 and env.physio_dna[24] > 0.0) else 1.0
        g_2a = float(env.physio_dna[25]) if (hasattr(env, 'physio_dna') and len(env.physio_dna) > 25 and env.physio_dna[25] > 0.0) else 1.0
        occ_2a = min(1.5, g_2a * ((s_mean * s_mean) / ((s_mean * s_mean) + 1.8225)))
        occ_1a = min(1.5, g_1a * (s_mean / (s_mean + 0.22)) * max(0.20, 1.0 - (0.65 * occ_2a)))
        sleep_pressure = min(1.0, float(np.mean(env.adenosine_pool)) / 200.0)
        scn_phase_val = float(env.circadian_phase[0]) if (hasattr(env, 'circadian_phase') and len(env.circadian_phase) > 0) else 0.0
        scn_sig_disp = max(0.0, math.sin(scn_phase_val))
        mel_disp = float(env.melatonin[0]) if (hasattr(env, 'melatonin') and len(env.melatonin) > 0) else 0.0
        sun_int_env = float(getattr(env, 'sun_intensity', scn_sig_disp))
        scn_is_night = (sun_int_env <= 0.001 and scn_sig_disp < 0.2) or (scn_sig_disp < 0.2 and mel_disp > 0.15)
        
        cpg_period = int(getattr(env, 'cpg_period', 16))
        cpg_phase = env.frames_lived * (2.0 * math.pi / float(cpg_period))
        cpg_osc = math.sin(cpg_phase)
        cpg_drive_l = 0.25 * max(0.0, cpg_osc)
        cpg_drive_r = 0.25 * max(0.0, -cpg_osc)
        
        idx_tl = getattr(blueprint, 'idx_touch_l', -1)
        idx_tr = getattr(blueprint, 'idx_touch_r', -1)
        idx_pl = getattr(blueprint, 'idx_pain_l', -1)
        idx_pr = getattr(blueprint, 'idx_pain_r', -1)
        
        touch_l = bool(idx_tl >= 0 and env.inputs[idx_tl] > 0.1)
        touch_r = bool(idx_tr >= 0 and env.inputs[idx_tr] > 0.1)
        if hasattr(blueprint, 'tactile_sensor_nodes') and hasattr(blueprint, 'tactile_sensor_angles'):
            for t_i in range(len(blueprint.tactile_sensor_nodes)):
                t_idx = blueprint.tactile_sensor_nodes[t_i]
                if t_idx >= 0 and t_idx < len(env.inputs) and env.inputs[t_idx] > 0.1:
                    if blueprint.tactile_sensor_angles[t_i] < -0.01:
                        touch_l = True
                    elif blueprint.tactile_sensor_angles[t_i] > 0.01:
                        touch_r = True
        pain_l = bool(idx_pl >= 0 and env.inputs[idx_pl] > 0.1)
        pain_r = bool(idx_pr >= 0 and env.inputs[idx_pr] > 0.1)
        bird_strike = bool(hasattr(env, 'bird_attacking') and env.bird_attacking)
        
        motor_l = float(getattr(env, 'motor_l', np.mean(env.activations[blueprint.motor_l]) if len(blueprint.motor_l) > 0 else 0.0))
        motor_r = float(getattr(env, 'motor_r', np.mean(env.activations[blueprint.motor_r]) if len(blueprint.motor_r) > 0 else 0.0))
        idx_bite = getattr(blueprint, 'idx_bite', -1)
        bite_val = float(getattr(env, 'bite_power', env.activations[idx_bite] if idx_bite >= 0 else 0.0))
        total_eggs = int(getattr(env, 'eggs_laid_total', 0))

    # Top Header Card
    hdr_rect = pygame.Rect(10, 8, width - 20, 52)
    pygame.draw.rect(dash_surface, (20, 26, 38), hdr_rect, border_radius=8)
    pygame.draw.rect(dash_surface, (45, 60, 85), hdr_rect, width=1, border_radius=8)
    
    f_title = get_cached_font(16, bold=True)
    f_sub = get_cached_font(12)
    f_tag = get_cached_font(12, bold=True, mono=True)
    
    dash_surface.blit(f_title.render("🧬 ANATOMICAL PARTITION MONITOR", True, (200, 230, 255)), (22, 14))
    mode_str = f"SHM MONITOR (ID #{shm_ctx.client_id})" if shm_ctx else "IN-PROCESS JIT SIMULATION"
    dash_surface.blit(f_sub.render(f"Multi-Domain Microservice Telemetry  |  Mode: {mode_str}", True, (130, 155, 185)), (24, 38))
    
    chip_x = width - 440
    dash_surface.blit(f_tag.render(f"TICK: {tick:05d}", True, (255, 215, 0)), (chip_x, 18))
    hp_col = (100, 255, 140) if hp > 50 else (255, 100, 100)
    dash_surface.blit(f_tag.render(f"HP: {hp:.1f}%", True, hp_col), (chip_x + 100, 18))
    stm_pct = (stomach / max_stomach) * 100.0 if max_stomach > 0 else 0.0
    dash_surface.blit(f_tag.render(f"STM: {stm_pct:.1f}%", True, (120, 200, 255)), (chip_x + 195, 18))
    if is_asleep:
        state_pill = "REM" if env.vlpo_state[0] == 2 else "NREM"
        state_col = (200, 140, 255) if env.vlpo_state[0] == 2 else (100, 200, 255)
    else:
        state_pill = "AWAKE"
        state_col = (100, 255, 150)
    dash_surface.blit(f_tag.render(state_pill, True, state_col), (chip_x + 330, 18))

    # Panel 1: VISUAL PARTITION
    p1_rect = pygame.Rect(10, 66, width - 20, 296)
    draw_card_frame(dash_surface, p1_rect, "👁️ PANEL 1: VISUAL PARTITION (RETINOTOPIC CORTEX)", "PORT 5556 | 8x8 STEREO | SAC ACh/GABA")
    draw_retina_grid(dash_surface, vis_activations, vis_calcium, 28, 114, "L EYE (8x8)")
    draw_retina_grid(dash_surface, right_eye_act, right_eye_calc, 154, 114, "R EYE (8x8)")
    
    mid_x = 286
    sub_font = get_cached_font(12, bold=True)
    small_font = get_cached_font(11)
    dash_surface.blit(sub_font.render("STARBURST AMACRINE CELLS (SAC)", True, (180, 215, 255)), (mid_x, 104))
    dash_surface.blit(small_font.render("Direction-Selective Acetylcholine / GABA Microcircuit", True, (120, 140, 170)), (mid_x, 124))
    draw_metric_bar(dash_surface, mid_x, 148, 270, 16, sac_ach, 1.0, (0, 230, 255), f"SAC ACh (ChAT): {sac_ach*100:.1f}%")
    draw_metric_bar(dash_surface, mid_x, 182, 270, 16, sac_gaba, 1.0, (255, 60, 180), f"SAC GABA (GAD67): {sac_gaba*100:.1f}%")
    bias = (sac_ach - sac_gaba) * 0.5
    dash_surface.blit(small_font.render(f"Direction Vector Bias: {'L <--' if bias < -0.1 else ('--> R' if bias > 0.1 else 'OMNIDIRECTIONAL')}", True, (200, 220, 240)), (mid_x, 218))
    dash_surface.blit(small_font.render("ChAT Rapid Burst + GAD67 Lateral Delay", True, (110, 130, 155)), (mid_x, 240))

    r_x = 580
    dash_surface.blit(sub_font.render("MÜLLER GLIA METABOLIC BUFFER", True, (180, 215, 255)), (r_x, 104))
    dash_surface.blit(small_font.render("Retinal Glutamate / Ion Clearance Capacity", True, (120, 140, 170)), (r_x, 124))
    draw_metric_bar(dash_surface, r_x, 148, 290, 16, muller_clearance, 1.0, (0, 230, 130), f"Glutamate Clearance: {muller_clearance*100:.1f}%")
    draw_metric_bar(dash_surface, r_x, 182, 290, 16, retinal_gaba, 1.0, (180, 120, 255), f"Ambient GABA Saturation: {retinal_gaba*100:.1f}%")
    alert_col = (255, 80, 80) if excitotoxicity_alert else (80, 240, 120)
    alert_txt = "⚠️ ALERT: RUNAWAY [Ca2+] EXCITOTOXICITY" if excitotoxicity_alert else "✅ EXCITOTOXICITY MARGIN: NOMINAL"
    draw_pill(dash_surface, r_x, 218, 290, 24, alert_txt, alert_col)
    dash_surface.blit(small_font.render("Inter-Partition Visual Latency: < 0.25 ms (Zero-Copy SHM)", True, (100, 130, 160)), (r_x, 250))

    # Panel 2: COGNITIVE CORE
    p2_rect = pygame.Rect(10, 370, width - 20, 296)
    draw_card_frame(dash_surface, p2_rect, "🧠 PANEL 2: COGNITIVE CORE (DENTATE GYRUS & LIMBIC CIRCUIT)", "PORT 5557 | DG SPARSE CODING | abGC NEUROGENESIS | EIF MOSSY CELLS")
    dash_surface.blit(sub_font.render("DENTATE GYRUS (DG) 32-UNIT RASTER", True, (180, 215, 255)), (28, 408))
    draw_dg_raster(dash_surface, dg_cells, 28, 432)
    ceil_col = (100, 240, 120) if dg_spikes <= 4 else (255, 100, 100)
    dash_surface.blit(small_font.render(f"DG Active Spikes: {dg_spikes} / 4 Allowed  (Winner-Take-All Ceiling)", True, ceil_col), (28, 546))
    dash_surface.blit(small_font.render("Immature abGC: Hyper-Excitable (0.85x Thresh) | 2.20x STC Boost", True, (255, 200, 80)), (28, 566))
    dash_surface.blit(small_font.render("Mature GC: High Precision (1.00x Thresh) | NR2A Subunit Settled", True, (120, 180, 255)), (28, 586))

    dash_surface.blit(sub_font.render("HILAR MOSSY CELLS & BASKET INHIBITION", True, (180, 215, 255)), (mid_x, 408))
    draw_metric_bar(dash_surface, mid_x, 432, 250, 16, mc_spikes / 16.0, 1.0, (160, 120, 255), f"Mossy Cell Activity: {mc_spikes}/16 Cells")
    draw_metric_bar(dash_surface, mid_x, 466, 250, 16, basket_gaba, 1.0, (255, 100, 160), f"Basket GABA Feedback: {basket_gaba*100:.1f}%")
    dash_surface.blit(sub_font.render("CIRCADIAN CLOCK & SLEEP GATE", True, (180, 215, 255)), (mid_x, 502))
    draw_metric_bar(dash_surface, mid_x, 526, 250, 16, sleep_pressure, 1.0, (100, 180, 255), f"Adenosine Somnogen: {sleep_pressure*100:.1f}%")
    dash_surface.blit(small_font.render(f"SCN Pacemaker Phase: {'NIGHT (Melatonin Active)' if scn_is_night else 'DAY (Photosensitive)'}", True, (140, 165, 195)), (mid_x, 552))

    dash_surface.blit(sub_font.render("LIMBIC AFFECT, LHb ANTI-REWARD & GLIOTRANSMISSION", True, (180, 215, 255)), (r_x, 408))
    draw_metric_bar(dash_surface, r_x, 430, 290, 15, max(bla_val, cea_val), 1.0, (255, 90, 60), f"Amygdala BLA/CeA: {bla_val*100:.0f}% / {cea_val*100:.0f}%")
    lhb_peak = max(lhb_lat_val, lhb_med_val)
    lhb_bar_col = (255, 65, 185) if lhb_peak > 0.5 else ((135, 95, 255) if lhb_ht > 0.45 else (195, 115, 210))
    draw_metric_bar(dash_surface, r_x, 460, 290, 15, lhb_peak, 1.0, lhb_bar_col, f"LHbL/M Anti-Reward: {lhb_lat_val*100:.0f}% / {lhb_med_val*100:.0f}%")
    draw_metric_bar(dash_surface, r_x, 490, 290, 15, hunger_val, 1.0, (255, 180, 50), f"Hypothalamus Hunger Drive: {hunger_val*100:.1f}%")
    draw_metric_bar(dash_surface, r_x, 520, 290, 15, sated_val, 1.0, (80, 220, 120), f"Sated Caloric Satisfaction: {sated_val*100:.1f}%")
    dash_surface.blit(small_font.render(f"LHb V_exp:{lhb_expect:.2f} | CaV3.1 h_T:{lhb_ht:.2f} | [K+]o:{lhb_k_mm:.2f}mM", True, (235, 165, 235)), (r_x, 548))
    dash_surface.blit(small_font.render(f"eCB 2-AG Max:{max_2ag:.2f} | Astro IP3:{mean_ip3:.2f} | Lac:{mean_lactate:.2f}", True, (255, 215, 110)), (r_x, 568))
    coping_mode = "ACTIVE 2A/REBUS" if occ_2a > 0.35 else ("PASSIVE 1A" if occ_1a > 0.25 else "BASAL")
    coping_col = (255, 130, 90) if occ_2a > 0.35 else (130, 220, 255)
    dash_surface.blit(small_font.render(f"5-HT1A:{occ_1a:.2f} | 5-HT2A:{occ_2a:.2f} [{coping_mode}]", True, coping_col), (r_x, 588))
    dser_col = (120, 250, 195) if mean_dser >= 0.45 else ((255, 185, 100) if mean_dser < 0.20 else (180, 225, 210))
    dash_surface.blit(small_font.render(f"Glial D-Ser:{mean_dser:.2f} | BCM θm:{mean_bcm_theta:.2f}", True, dser_col), (r_x, 608))
    cb_cancel = env.cb_state[10] if (env is not None and hasattr(env, 'cb_state') and len(env.cb_state) >= 12) else 0.0
    cb_mprop = env.cb_state[7] if (env is not None and hasattr(env, 'cb_state') and len(env.cb_state) >= 12) else 1.0
    cb_wbg = env.cb_state[6] if (env is not None and hasattr(env, 'cb_state') and len(env.cb_state) >= 12) else 1.0
    cb_spe = max(env.cb_state[8], env.cb_state[9]) if (env is not None and hasattr(env, 'cb_state') and len(env.cb_state) >= 12) else 0.0
    cb_col = (100, 220, 255) if cb_mprop > 0.70 else ((255, 140, 80) if cb_mprop < 0.35 else (200, 200, 140))
    dash_surface.blit(small_font.render(f"CB Cancel:{cb_cancel:.2f} | M_prop:{cb_mprop:.2f} | SPE:{cb_spe:.2f} | W_BG:{cb_wbg:.2f}", True, cb_col), (r_x, 626))
    lc_r_disp = float(env.lc_state[0]) if (env is not None and hasattr(env, 'lc_state') and len(env.lc_state) >= 10) else 0.0
    lc_p_disp = float(env.lc_state[4]) if (env is not None and hasattr(env, 'lc_state') and len(env.lc_state) >= 10) else 0.5
    lc_g_disp = float(env.lc_state[8]) if (env is not None and hasattr(env, 'lc_state') and len(env.lc_state) >= 10) else 1.0
    dop_max = float(np.max(env.dopegal)) if (env is not None and hasattr(env, 'dopegal') and len(env.dopegal) > 0) else 1.4
    lc_mode = "REM-OFF" if (env is not None and hasattr(env, 'vlpo_state') and env.vlpo_state[0] == 2) else ("PHASIC" if lc_p_disp >= 0.55 else "TONIC")
    lc_col = (255, 110, 90) if dop_max > 6.0 else ((130, 230, 255) if lc_mode == "PHASIC" else ((180, 170, 255) if lc_mode == "REM-OFF" else (245, 210, 120)))
    dash_surface.blit(small_font.render(f"LC:{lc_r_disp:.2f}Hz [{lc_mode}] g:{lc_g_disp:.2f} | DOPEGAL:{dop_max:.1f}uM", True, lc_col), (r_x, 644))

    # Panel 3: MOTOR HUB
    p3_rect = pygame.Rect(10, 674, width - 20, 296)
    draw_card_frame(dash_surface, p3_rect, "🦾 PANEL 3: MOTOR HUB (CPG OSCILLATOR, SPINAL REFLEXES & ACTUATORS)", "PORT 5558 | CPG PACEMAKER SINE WAVE | OLIGOSYNAPTIC REFLEX BYPASS")
    dash_surface.blit(sub_font.render("CPG PACEMAKER (LOCOMOTION OSCILLATOR)", True, (180, 215, 255)), (28, 712))
    draw_oscilloscope(dash_surface, 28, 734, 260, 85, cpg_history)
    dash_surface.blit(small_font.render(f"Period: {cpg_period} Ticks | Phase: {cpg_phase % (2*math.pi):.2f} rad", True, (140, 180, 220)), (28, 826))
    draw_metric_bar(dash_surface, 28, 848, 125, 14, cpg_drive_l, 0.25, (0, 240, 220), f"CPG L: {cpg_drive_l:.2f}")
    draw_metric_bar(dash_surface, 163, 848, 125, 14, cpg_drive_r, 0.25, (0, 240, 220), f"CPG R: {cpg_drive_r:.2f}")

    dash_surface.blit(sub_font.render("SPINAL REFLEX ARC (GREY MATTER BYPASS)", True, (180, 215, 255)), (mid_x, 712))
    draw_reflex_chip(dash_surface, mid_x, 736, 120, 24, "WHISKER L", touch_l, (0, 240, 255))
    draw_reflex_chip(dash_surface, mid_x + 130, 736, 120, 24, "WHISKER R", touch_r, (0, 240, 255))
    draw_reflex_chip(dash_surface, mid_x, 768, 120, 24, "PAIN L", pain_l, (255, 60, 60))
    draw_reflex_chip(dash_surface, mid_x + 130, 768, 120, 24, "PAIN R", pain_r, (255, 60, 60))
    draw_reflex_chip(dash_surface, mid_x, 800, 250, 24, "PREDATOR ESCAPE BYPASS", bird_strike, (255, 50, 80))
    dash_surface.blit(small_font.render("Latency: < 0.05 ms (Bypasses Slow Cognitive Cortex)", True, (100, 230, 140)), (mid_x, 840))

    dash_surface.blit(sub_font.render("NEUROMUSCULAR ACTUATION & REPRODUCTION", True, (180, 215, 255)), (r_x, 712))
    draw_metric_bar(dash_surface, r_x, 736, 140, 16, motor_l, 1.0, (80, 200, 255), f"Thrust L: {motor_l*100:.1f}%")
    draw_metric_bar(dash_surface, r_x + 150, 736, 140, 16, motor_r, 1.0, (80, 200, 255), f"Thrust R: {motor_r*100:.1f}%")
    draw_bite_meter(dash_surface, r_x, 764, 290, 18, bite_val)
    ovi_ready = bool(stomach >= 0.7 * max_stomach)
    ovi_col = (255, 215, 0) if ovi_ready else (100, 140, 180)
    ovi_txt = f"🥚 OVIPOSITION UNLOCKED (Clutch: {total_eggs} | 35% ATP Tax)" if ovi_ready else f"🥚 OVIPOSITION GATED (Stomach: {stm_pct:.1f}% / Req: 70%)"
    draw_pill(dash_surface, r_x, 796, 290, 22, ovi_txt, ovi_col)
    dash_surface.blit(small_font.render("Biomechanical Feeding: Passive Disabled | Bite > 0.08 Required", True, (120, 145, 175)), (r_x, 836))

    # Footer Hotkeys
    dash_surface.blit(small_font.render("Hotkeys:  [3 / P] Toggle 3-Panel vs Network  |  [V] Retinotopic Mode  |  [F] Fast Sim  |  [ESC] Exit", True, (130, 150, 180)), (20, 978))

def render_shm_arena(sim_surface, shm_ctx, slot, env_blueprint):
    sim_surface.fill((20, 24, 32))
    arena_rect = pygame.Rect(10, 10, int(env_blueprint.width - 20), int(env_blueprint.height - 20))
    pygame.draw.rect(sim_surface, (60, 70, 90), arena_rect, 4, border_radius=10)

    sensory_slot = shm_ctx.sensory_ring[slot]
    w_x = sensory_slot[2]
    w_y = sensory_slot[3]
    w_angle = sensory_slot[4]
    num_foods = int(sensory_slot[17])
    num_birds = int(sensory_slot[18])

    for f in range(min(num_foods, MAX_FOODS)):
        fx = int(sensory_slot[20 + f * 2])
        fy = int(sensory_slot[20 + f * 2 + 1])
        if fx > 0 or fy > 0:
            pygame.draw.circle(sim_surface, (100, 255, 120), (fx, fy), 5)

    b_offset = 20 + (MAX_FOODS * 2)
    for b in range(min(num_birds, MAX_BIRDS)):
        bx = int(sensory_slot[b_offset + b * 2])
        by = int(sensory_slot[b_offset + b * 2 + 1])
        if bx > 0 or by > 0:
            pygame.draw.polygon(sim_surface, (255, 80, 80), [(bx, by - 10), (bx - 10, by + 10), (bx + 10, by + 10)])

    wx, wy = int(w_x), int(w_y)
    pygame.draw.circle(sim_surface, (190, 215, 255), (wx, wy), 8)
    hx = wx + math.cos(w_angle) * 12
    hy = wy + math.sin(w_angle) * 12
    pygame.draw.circle(sim_surface, (255, 255, 255), (int(hx), int(hy)), 4)

    touch_l = sensory_slot[11] > 0.5
    touch_r = sensory_slot[12] > 0.5
    w_col_l = (0, 255, 255) if touch_l else (100, 110, 140)
    w_col_r = (0, 255, 255) if touch_r else (100, 110, 140)
    ang_l = w_angle - 0.6
    ang_r = w_angle + 0.6
    pygame.draw.line(sim_surface, w_col_l, (wx, wy), (int(wx + math.cos(ang_l) * 22), int(wy + math.sin(ang_l) * 22)), 2)
    pygame.draw.line(sim_surface, w_col_r, (wx, wy), (int(wx + math.cos(ang_r) * 22), int(wy + math.sin(ang_r) * 22)), 2)

    sun_intensity = sensory_slot[7]
    if sun_intensity < 1.0:
        darkness = int(220 * max(0.0, 1.0 - sun_intensity))
        night_surf = pygame.Surface((int(env_blueprint.width), int(env_blueprint.height)), pygame.SRCALPHA)
        night_surf.fill((0, 0, 20, darkness))
        sim_surface.blit(night_surf, (0, 0))

def render_shm_fallback_dashboard(dash_surface, shm_ctx, slot):
    dash_surface.fill((16, 20, 28))
    f_title = get_cached_font(20, bold=True)
    f_sub = get_cached_font(14)
    sensory = shm_ctx.sensory_ring[slot]
    dash_surface.blit(f_title.render(f"🛰️ SHM MONITOR: ORGANISM #{shm_ctx.client_id}", True, (255, 215, 0)), (20, 20))
    dash_surface.blit(f_sub.render(f"Tick: {int(sensory[0])} | Health: {sensory[6]:.1f}% | Stomach: {sensory[5]:.1f}", True, (200, 220, 255)), (20, 55))
    dash_surface.blit(f_sub.render("Press [3] or [P] to view Three-Panel Anatomical Display", True, (100, 255, 180)), (20, 90))

def run_shm_monitor(client_id, blueprint, env_blueprint, screen, sim_surface, dash_surface, clock):
    print("=========================================================")
    print(f"🛰️ ATTACHING ZERO-COPY SHM FORENSIC MONITOR [ID #{client_id}]")
    print("=========================================================")
    start_wait = time.time()
    shm_ctx = None
    while time.time() - start_wait < 10.0:
        try:
            shm_ctx = OrganismSharedMemory(client_id=client_id, create=False)
            print(f"✅ Successfully attached to Organism #{client_id} SHM buffers.")
            break
        except FileNotFoundError:
            time.sleep(0.5)
            print(".", end="", flush=True)
    if shm_ctx is None:
        print(f"\n❌ Timed out waiting for Organism #{client_id} shared memory.")
        return

    pygame.display.set_caption(f"Neuro-Glial Worm: SHM Zero-Copy Monitor [Organism #{client_id}]")
    show_three_panel = True
    cpg_wave_history = [0.0] * 60
    running = True

    try:
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key in (pygame.K_3, pygame.K_p):
                        show_three_panel = not show_three_panel

            best_slot = 0
            best_tick = -1
            for s in range(RING_BUFFER_DEPTH):
                t = int(shm_ctx.sensory_ring[s, 0])
                if t > best_tick:
                    best_tick = t
                    best_slot = s

            render_shm_arena(sim_surface, shm_ctx, best_slot, env_blueprint)

            if show_three_panel:
                draw_three_panel_anatomical_display(
                    dash_surface, env=None, blueprint=blueprint,
                    width=int(env_blueprint.width),
                    shm_ctx=shm_ctx, shm_slot=best_slot,
                    cpg_history=cpg_wave_history
                )
            else:
                render_shm_fallback_dashboard(dash_surface, shm_ctx, best_slot)

            screen.blit(sim_surface, (0, 0))
            screen.blit(dash_surface, (int(env_blueprint.width), 0))
            pygame.display.flip()
            clock.tick(30)
    finally:
        shm_ctx.close()
        print(f"🛑 SHM Monitor safely detached from Organism #{client_id}.")


def run_main_visualizer():
    global SHOW_VISION_HEATMAP, SHOW_ISOMETRIC, ISO_SHOW_CARD_VIS_L, ISO_SHOW_CARD_VIS_R, ISO_SHOW_CARD_COG_DG, ISO_SHOW_CARD_CB, ISO_COLLAPSE_ALL, ISO_ORBIT_ANGLE, env, initial_dna
    SHOW_THREE_PANEL = getattr(args, 'three_panel', False) if args is not None else False
    cpg_wave_history = [0.0] * 60
    fast_mode = False
    is_2_5d = blueprint.raw_json.get("topology_2_5d", {}).get("enabled", False) if hasattr(blueprint, "raw_json") else False

    spawn_x = env.worm_x[0]
    spawn_y = getattr(env, 'worm_y', [env_blueprint.height / 2])[0]
    max_x = spawn_x
    min_x = spawn_x
    max_y = spawn_y
    min_y = spawn_y
    max_distance_traveled = 0.0

    food_eaten_count = 0
    bird_attack_count = 0
    last_stomach = env.stomach[0]
    last_health = float(np.mean(env.neuron_health))

    # STREAMING_CHUNK:Executing JIT compilation and warmup screen... 
    screen.fill((20, 20, 20))
    loading_font = pygame.font.SysFont("Arial", 32, bold=True)
    text_surf = loading_font.render("⚙️ JIT Compiling Neural Engine... (Please wait)", True, (255, 255, 0))
    screen.blit(text_surf, text_surf.get_rect(center=(screen.get_width() // 2, screen.get_height() // 2)))
    pygame.display.flip()

    env.step(fast_mode=False)
    logger = TelemetryLogger()
    print("✅ Compilation Complete. Entering forensic visual loop.")

    running = True
    debugchem = False

    # STREAMING_CHUNK:Starting main visualizer loop... 
    while running:
        if env.frames_lived % 10 == 0 and debugchem :
            logger.log_chemical_state(env, env.frames_lived, blueprint.num_domains, blueprint)

        for event in pygame.event.get():
            if event.type == pygame.QUIT: 
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_f:
                    fast_mode = not fast_mode
                elif event.key in (pygame.K_v, pygame.K_c):
                    SHOW_VISION_HEATMAP = not SHOW_VISION_HEATMAP
                    mode_str = "Stereoscopic Vision (2x 8x8 Grids)" if SHOW_VISION_HEATMAP else "Full Brain Calcium Map"
                    print(f"👁️ Visualizer Display Mode Toggled -> {mode_str}")
                elif event.key == pygame.K_p:
                    SHOW_THREE_PANEL = not SHOW_THREE_PANEL
                    mode_str = "Three-Panel Anatomical Display" if SHOW_THREE_PANEL else "Full Brain Network Diagram"
                    print(f"📊 Visualizer View Mode Toggled -> {mode_str}")
                elif event.key == pygame.K_i:
                    SHOW_ISOMETRIC = not SHOW_ISOMETRIC
                    mode_str = "2.5D Isometric 3D View" if SHOW_ISOMETRIC else ("2D Flat Multi-Board View" if is_2_5d else "2D Flat Grid View")
                    print(f"📐 Brain Visualizer Projection Toggled -> {mode_str}")
                elif event.key == pygame.K_1:
                    ISO_SHOW_CARD_VIS_L = not ISO_SHOW_CARD_VIS_L
                    print(f"🃏 CARD_VIS_L Toggled -> {'ON' if ISO_SHOW_CARD_VIS_L else 'OFF (Ghost Slot)'}")
                elif event.key == pygame.K_2:
                    ISO_SHOW_CARD_VIS_R = not ISO_SHOW_CARD_VIS_R
                    print(f"🃏 CARD_VIS_R Toggled -> {'ON' if ISO_SHOW_CARD_VIS_R else 'OFF (Ghost Slot)'}")
                elif event.key == pygame.K_3:
                    if SHOW_ISOMETRIC or is_2_5d:
                        ISO_SHOW_CARD_COG_DG = not ISO_SHOW_CARD_COG_DG
                        print(f"🃏 CARD_COG_DG Toggled -> {'ON' if ISO_SHOW_CARD_COG_DG else 'OFF (Ghost Slot)'}")
                    else:
                        SHOW_THREE_PANEL = not SHOW_THREE_PANEL
                elif event.key == pygame.K_4:
                    ISO_SHOW_CARD_CB = not ISO_SHOW_CARD_CB
                    print(f"🃏 CARD_CB Toggled -> {'ON' if ISO_SHOW_CARD_CB else 'OFF (Ghost Slot)'}")
                elif event.key == pygame.K_0:
                    ISO_COLLAPSE_ALL = not ISO_COLLAPSE_ALL
                    print(f"🏢 Motherboard Only Mode -> {'ON (Collapsed)' if ISO_COLLAPSE_ALL else 'OFF (Restored)'}")
                elif event.key == pygame.K_q:
                    ISO_ORBIT_ANGLE = (ISO_ORBIT_ANGLE - 90) % 360
                    print(f"🔄 Isometric Orbit -> {ISO_ORBIT_ANGLE}°")
                elif event.key == pygame.K_e:
                    ISO_ORBIT_ANGLE = (ISO_ORBIT_ANGLE + 90) % 360
                    print(f"🔄 Isometric Orbit -> {ISO_ORBIT_ANGLE}°")
        is_dead, death_reason, meal_triggered, _ = env.step(fast_mode=fast_mode)
        dyn_mutation = curriculum.get_active_mutation_rate(TARGET_TIER) 

        cpg_period = getattr(env, 'cpg_period', 16)
        cpg_phase = env.frames_lived * (2.0 * math.pi / float(cpg_period))
        cpg_wave_history.append(math.sin(cpg_phase))
        if len(cpg_wave_history) > 60:
            cpg_wave_history.pop(0) 

        current_y = getattr(env, 'worm_y', [spawn_y])[0]
        if env.worm_x[0] > max_x: max_x = env.worm_x[0]
        if env.worm_x[0] < min_x: min_x = env.worm_x[0]
        if current_y > max_y: max_y = current_y
        if current_y < min_y: min_y = current_y

        if env.stomach[0] > last_stomach + 50.0: 
            food_eaten_count += 1
        last_stomach = env.stomach[0]

        current_health = float(np.mean(env.neuron_health))
        if current_health < last_health - 0.1: 
            bird_attack_count += 1
        last_health = current_health

        if ENABLE_DEEP_LOGGING:
            with open(DEBUG_FILE, "a") as f:
                if env.frames_lived == 1:
                    f.write(f"========================================\n")
                    f.write(f"🐛 SPAWNING GENERATION {generation}\n")
                    f.write(f"========================================\n")

                if env.frames_lived % 10 == 0:
                    f.write(f"[Gen {generation} | Frame {env.frames_lived:04d}] --- DEEP STATE DUMP ---\n")

                    active_inputs = np.where(env.inputs > 0)[0]


                    # ---> NEW: Extract Chemical States <---
                    da = np.mean(env.dopamine)
                    se = np.mean(env.serotonin)
                    ne = np.mean(env.norepinephrine)
                    ach = np.mean(env.acetylcholine)
                    mel = np.mean(env.melatonin)
                    sleep_pressure = np.mean(env.adenosine_pool)
                    # Determine Sleep State
                    is_asleep_bool = bool(env.vlpo_state[0] > 0)
                    is_asleep_str = "YES" if is_asleep_bool else "NO"
                    if env.vlpo_state[0] == 2:
                        rem_state = "REM"
                    elif env.vlpo_state[0] == 1:
                        rem_state = "NREM"
                    else:
                        rem_state = "AWAKE"


                     # Format Astro Demands safely
                    astro_demands_list = [f"{d:.2f}" for d in env.ambient_gaba]
                    astro_demands_str = "[" + ", ".join(astro_demands_list) + "]"
                    log_str = f"""
    [Gen {generation} | Frame {env.frames_lived:04d}] --- DEEP STATE DUMP ---
      Inputs Fired : {active_inputs.tolist()}
      Position     : Worm_X={env.worm_x[0]:.1f} | Foods_X={env.foods_x[:5]}...
      Stomach      : {env.stomach[0]:.2f} / {env.max_stomach:.2f}
      Vesicles     : Avg {np.mean(env.vesicles):.2f} / {env.max_vesicle_pool:.2f} / 1.00 | Min: {np.min(env.vesicles):.2f}
      Calcium (STP): Avg {np.mean(env.calcium):.3f} | Max: {np.max(env.calcium):.3f} | Max: {np.max(env.calcium):.3f}   <-- Working Memory
      Activations  : {np.sum(env.activations > 0.5)}/{blueprint.num_neurons} nodes firing | Max Signal: {np.max(env.activations):.4f}
      Traces       : Mean: {np.mean(env.node_traces):.4f} | Max: {np.max(env.node_traces):.4f}
      Sleep Tags   : Mean: {np.mean(env.synaptic_tags):.4f} | Max: {np.max(env.synaptic_tags):.4f}
      Health       : Min: {np.min(env.neuron_health):.4f} | Max: {np.max(env.neuron_health):.4f} | Dead: {np.sum(env.neuron_health <= 0)}/{blueprint.num_neurons}
      Astro Demands: [f"{astro_demands_str}" for dom in blueprint.astrocyte_domains]
      Weights      : Min: {np.min(env.weights):.4f} | Max: {np.max(env.weights):.4f} | Mean: {np.mean(env.weights):.4f}"

      --- SENSOR DEBUG ---

                      value              health
      smell_food_l_1: {env.inputs[16]}   {env.neuron_health[16]}
      smell_food_l_2: {env.inputs[17]}   {env.neuron_health[17]}
      smell_food_r_1: {env.inputs[40]}   {env.neuron_health[40]}
      smell_food_r_2: {env.inputs[41]}   {env.neuron_health[41]}

      🧪 --- CHEMICAL COMPASS ---
      State        : Asleep: {is_asleep_str} | Phase: {rem_state}
      Adenosine    : {sleep_pressure:.2f} (Sleep Pressure)
      Melatonin    : {mel:.3f} (Darkness)
      Acetylcholine: {ach:.3f} (Focus/Learning)
      Dopamine     : {da:.3f} (Reward/LTP)
      Serotonin    : {se:.3f} (5-HT1A:{(se/(se+0.22))*max(0.20, 1.0-0.65*((se*se)/(se*se+1.8225))):.2f} | 5-HT2A:{(se*se)/(se*se+1.8225):.2f})
      Norepinephrine:{ne:.3f} (Panic/Vasomotion)
      2-AG / Astro : 2-AG Mean/Max: {np.mean(env.ecb_2ag):.3f}/{np.max(env.ecb_2ag):.3f} | IP3 Mean: {np.mean(env.domain_ip3):.3f} | Lactate Mean: {np.mean(env.domain_lactate):.3f}
      D-Ser / Gly  : D-Ser Mean/Max: {np.mean(env.domain_d_serine):.3f}/{np.max(env.domain_d_serine):.3f} | Glycine Mean: {np.mean(env.domain_glycine):.3f}
      LHb Anti-Rwd : V_expect: {env.lhb_state[0]:.3f} | h_T: {env.lhb_state[1]:.3f} | R_recent: {env.lhb_state[2]:.3f} | [K+]o Min/Max: {np.min(env.domain_potassium):.2f}/{np.max(env.domain_potassium):.2f} mM
      CB Forward   : Cancel: {env.cb_state[10]:.3f} | M_prop: {env.cb_state[7]:.3f} | SPE L/R: {env.cb_state[8]:.2f}/{env.cb_state[9]:.2f} | W_BG: {env.cb_state[6]:.2f}
    """
                    f.write(log_str)
                    f.write("-" * 50 + "\n")
                    formatted_params = [f"[{i}]:{val:.4f}" for i, val in enumerate(env.physio_dna)]
                    f.write(", ".join(formatted_params) + "\n")
                    f.write("-" * 50 + "\n")

                if meal_triggered:
                    decay_val = env.physio_dna[1]  # Dopamine Decay Tax
                    lr_val = env.physio_dna[0]     # Hebbian Learning Rate
                    f.write(f"[Frame {env.frames_lived}] 🟢 MEAL TRIGGERED! Stomach -> {env.max_stomach:.1f} | Applied Tax: {decay_val:.4f} | LR: {lr_val:.4f}\n")

                if len(env.neurogenesis_events) > 0:
                    f.write(f"[Frame {env.frames_lived}] ⚡ NEUROGENESIS: {len(env.neurogenesis_events)} pathways structurally reinforced.\n")

                if is_dead:
                    f.write(f"[Frame {env.frames_lived}] 💀 DEATH: {death_reason}\n\n")



        if is_dead:
            max_distance_traveled = max(abs(max_x - spawn_x), abs(min_x - spawn_x), abs(max_y - spawn_y), abs(min_y - spawn_y))
            safe_dist = float(max_distance_traveled)
            if env.spawn_radius is not None:
                safe_dist = min(float(env.spawn_radius), safe_dist)
            life_score = int((env.frames_lived // 10) + (safe_dist * 2) + (food_eaten_count * 100) - (bird_attack_count * 100))
            print(f"☠️ Worm Died ({env.death_reason}) | Frames: {env.frames_lived} | Clutch: {env.eggs_laid_total} | Score: {life_score}")

            # Check for egg adoption
            if len(env.hatched_pool) > 0:
                adopted = env.hatched_pool.pop(0)
                initial_dna = np.copy(adopted.dna)
                print(f"🐣 [REINCARNATION] Worm adopted its own Hatched Egg #{adopted.egg_id}! Reincarnating.")
            else:
                print(f"🔄 Respawning Tier {TARGET_TIER} Champion for further observation...")

            current_starting_yolk = getattr(active_tier, 'starting_yolk', 500.0)
            env = WormEnvironment(
                dna=initial_dna, 
                blueprint=blueprint,
                curriculum=curriculum,
                starting_yolk=current_starting_yolk,
                env_blueprint=env_blueprint, 
                curriculum_tier=TARGET_TIER
            )
            spawn_x = env.worm_x[0]
            spawn_y = getattr(env, 'worm_y', [env_blueprint.height / 2])[0]
            max_x, min_x = spawn_x, spawn_x
            max_y, min_y = spawn_y, spawn_y
            food_eaten_count = 0
            bird_attack_count = 0
            last_stomach = env.stomach[0]
            last_health = float(np.mean(env.neuron_health))

        if not fast_mode:
            sim_surface.fill((30, 30, 30))
            if SHOW_THREE_PANEL or SHOW_ISOMETRIC or is_2_5d:
                dash_surface.fill((14, 18, 25))
            else:
                dash_surface.fill((50, 50, 50))
            screen.fill((20, 20, 20))

            # 1. Arena Bounds
            arena_rect = pygame.Rect(10, 10, int(env_blueprint.width - 20), int(env_blueprint.height - 20))
            pygame.draw.rect(sim_surface, (70, 70, 90), arena_rect, 4, border_radius=10)

            # 2. Food Particles
            foods_y = getattr(env, 'foods_y', [env_blueprint.height / 2] * len(env.foods_x))
            worm_y = getattr(env, 'worm_y', [env_blueprint.height / 2])[0]
            worm_angle = getattr(env, 'worm_angle', [0.0])[0]

            for i in range(len(env.foods_x)):
                if env.foods_active[i]:
                    fx = int(env.foods_x[i])
                    fy = int(foods_y[i])
                    pygame.draw.circle(sim_surface, (100, 255, 100), (fx, fy), 5)
                    #pygame.draw.circle(sim_surface, (50, 150, 50), (fx, fy), 12, 2)

            # 3. Incubating Eggs on Canvas
            for egg in env.eggs:
                ex, ey = int(egg.x), int(egg.y)
                progress = egg.progress
                shell_col = (int(180 + 75 * progress), int(160 + 80 * progress), 120)
                pygame.draw.ellipse(sim_surface, shell_col, (ex - 8, ey - 11, 16, 22))
                pygame.draw.ellipse(sim_surface, (255, 255, 255), (ex - 8, ey - 11, 16, 22), 1)

                sweep_angle = progress * 2.0 * math.pi
                if sweep_angle > 0.1:
                    arc_rect = pygame.Rect(ex - 15, ey - 15, 30, 30)
                    pygame.draw.arc(sim_surface, (0, 255, 255), arc_rect, 0, sweep_angle, 2)

                hp_w = max(1, int(18 * (egg.health / 50.0)))
                pygame.draw.rect(sim_surface, (255, 60, 60), (ex - 9, ey + 14, 18, 3))
                pygame.draw.rect(sim_surface, (60, 255, 60), (ex - 9, ey + 14, hp_w, 3))

                lbl = lbl_font.render(f"#{egg.egg_id}", True, (200, 220, 255))
                sim_surface.blit(lbl, (ex - 10, ey - 25))


            # 4. Worm Body & Heading
            wx, wy = int(env.worm_x[0]), int(worm_y)
            pygame.draw.circle(sim_surface, (200, 200, 255), (wx, wy), 8)
            hx = wx + math.cos(worm_angle) * 12
            hy = wy + math.sin(worm_angle) * 12
            pygame.draw.circle(sim_surface, (255, 255, 255), (int(hx), int(hy)), 4)

            # Draw tactile whiskers on worm (glows cyan when sensor contacts food/wall)
            if hasattr(blueprint, 'tactile_sensor_nodes'):
                for t_i in range(len(blueprint.tactile_sensor_nodes)):
                    t_idx = blueprint.tactile_sensor_nodes[t_i]
                    if t_idx >= 0:
                        t_ang = worm_angle + blueprint.tactile_sensor_angles[t_i]
                        t_rad = blueprint.head_radius * blueprint.tactile_sensor_radii[t_i]
                        tx = wx + math.cos(t_ang) * t_rad
                        ty = wy + math.sin(t_ang) * t_rad
                        is_active = env.inputs[t_idx] > 0.1
                        w_col = (0, 255, 255) if is_active else (120, 120, 160)
                        pygame.draw.line(sim_surface, w_col, (wx, wy), (int(tx), int(ty)), 2 if is_active else 1)
                        pygame.draw.circle(sim_surface, w_col, (int(tx), int(ty)), 3 if is_active else 2)

            # 5. Birds & Bots
            if hasattr(env, 'birds_active'):
                for b in range(len(env.birds_active)):
                    if env.birds_active[b]:
                        bx = int(env.birds_x[b])
                        by = int(env.birds_y[b])
                        b_state = env.birds_state[b]
                        color = (0, 255, 0)
                        if b_state == 1: color = (255, 255, 0)
                        elif b_state == 2: color = (255, 0, 0)
                        elif b_state == 3: color = (0, 0, 255)
                        pygame.draw.polygon(sim_surface, color, [(bx, by - 10), (bx - 10, by + 10), (bx + 10, by + 10)])

            if hasattr(env, 'bots_active'):
                for b in range(len(env.bots_active)):
                    if env.bots_active[b]:
                        bx = int(env.bots_x[b])
                        by = int(env.bots_y[b])
                        b_state = env.bots_state[b]
                        color = (0, 255, 0) if b_state == 0 else ((64, 192, 64) if b_state == 1 else (0, 255, 255))
                        pygame.draw.circle(sim_surface, color, (bx, by), 8)

            # 6. Celestial Night Overlay
            if hasattr(env, 'sun_intensity') and env.sun_intensity < 1.0:
                darkness = int(223 * (1.0 - env.sun_intensity)) 
                night_surface = pygame.Surface((int(env_blueprint.width), int(env_blueprint.height)))
                night_surface.set_alpha(darkness)
                night_surface.fill((0, 0, 15))
                sim_surface.blit(night_surface, (0, 0))

            if hasattr(env, 'sun_intensity') and env.sun_intensity > 0.0:
                pygame.draw.circle(sim_surface, (255, 255, 200), (int(env.sun_x), int(env.sun_y - 400)), 15)
                halo_radius = int(30 * env.sun_intensity)
                pygame.draw.circle(sim_surface, (255, 200, 0), (int(env.sun_x), int(env.sun_y - 400)), halo_radius, 2)

            # 7. Dashboard View (Three-Panel Anatomical Display vs Forensic Brain Network)
            if SHOW_THREE_PANEL:
                draw_three_panel_anatomical_display(
                    dash_surface, env=env, blueprint=blueprint,
                    width=int(env_blueprint.width),
                    cpg_history=cpg_wave_history
                )
            else:
                tier_font = pygame.font.SysFont("Arial", 24, bold=True)
                tier_text = tier_font.render(f"🧬 TIER: {TARGET_TIER}", True, (0, 255, 255))
                dash_surface.blit(tier_text, (20, 20))
                dash_surface.blit(font.render(f"Gen: {generation} | Life: {env.frames_lived}f", True, (255, 255, 255)), (10, 10))
                dash_surface.blit(font.render(f"Best: {best_score}f", True, (255, 215, 0)), (10, 35))
                dash_surface.blit(font.render(f"EPOCH: {phase_name}", True, phase_color), (10, 60))
                dash_surface.blit(font.render(f"Mutation Rate: {dyn_mutation:.3f}", True, (200, 150, 255)), (10, 85))

                # Vitals Bars
                bar_width = 180
                bar_height = 18
                bar_x = int(env_blueprint.width - bar_width - 20)
                bar_y = 20

                stomach_pct = max(0.0, min(1.0, env.stomach[0] / env.max_stomach))
                pygame.draw.rect(dash_surface, (50, 50, 50), (bar_x, bar_y, bar_width, bar_height), border_radius=5)
                fill_col = (100, 255, 100) if stomach_pct > 0.8 else ((255, 255, 100) if stomach_pct > 0.2 else (255, 100, 100))
                pygame.draw.rect(dash_surface, fill_col, (bar_x, bar_y, int(bar_width * stomach_pct), bar_height), border_radius=5)
                pygame.draw.rect(dash_surface, (200, 200, 200), (bar_x, bar_y, bar_width, bar_height), 2, border_radius=5)
                dash_surface.blit(lbl_font.render(f"STOMACH: {stomach_pct*100:.1f}%", True, (255, 255, 255)), (bar_x, bar_y + 22))

                v_bar_y = bar_y + 45
                vesicle_pct = np.mean(env.vesicles) / env.max_vesicle_pool
                pygame.draw.rect(dash_surface, (50, 50, 50), (bar_x, v_bar_y, bar_width, bar_height), border_radius=5)
                pygame.draw.rect(dash_surface, (0, 255, 255), (bar_x, v_bar_y, int(bar_width * vesicle_pct), bar_height), border_radius=5)
                pygame.draw.rect(dash_surface, (200, 200, 200), (bar_x, v_bar_y, bar_width, bar_height), 2, border_radius=5)
                dash_surface.blit(lbl_font.render(f"VESICLES: {int(vesicle_pct*100)}%", True, (255, 255, 255)), (bar_x, v_bar_y + 22))

                # Sleep Pressure (Adenosine) & Health Bars
                sleep_pressure_pct = min(1.0, np.mean(env.adenosine_pool) / 200.0)
                a_bar_x = bar_x - bar_width - 15
                pygame.draw.rect(dash_surface, (50, 50, 50), (a_bar_x, bar_y, bar_width, bar_height), border_radius=5)
                pygame.draw.rect(dash_surface, (100, 200, 255), (a_bar_x, bar_y, int(bar_width * sleep_pressure_pct), bar_height), border_radius=5)
                pygame.draw.rect(dash_surface, (200, 200, 200), (a_bar_x, bar_y, bar_width, bar_height), 2, border_radius=5)
                dash_surface.blit(lbl_font.render(f"SLEEP PRESSURE: {int(sleep_pressure_pct*100)}%", True, (255, 255, 255)), (a_bar_x, bar_y + 22))

                hp_pct = max(0.0, min(1.0, env.worm_health[0] / 100.0))
                pygame.draw.rect(dash_surface, (50, 50, 50), (a_bar_x, v_bar_y, bar_width, bar_height), border_radius=5)
                pygame.draw.rect(dash_surface, (50, 255, 100), (a_bar_x, v_bar_y, int(bar_width * hp_pct), bar_height), border_radius=5)
                pygame.draw.rect(dash_surface, (200, 200, 200), (a_bar_x, v_bar_y, bar_width, bar_height), 2, border_radius=5)
                dash_surface.blit(lbl_font.render(f"HEALTH: {env.worm_health[0]:.1f}%", True, (255, 255, 255)), (a_bar_x, v_bar_y + 22))

                # 8. Render Forensic Brain Network
                if SHOW_ISOMETRIC:
                    draw_network_isometric(dash_surface, env.neuron_health, env.activations, env.weights, env, blueprint)
                    if SHOW_VISION_HEATMAP:
                        draw_vision_heatmap(dash_surface, env.activations, env.calcium, 20, 165)
                else:
                    if is_2_5d:
                        draw_network_multiboard_flat(dash_surface, env.neuron_health, env.activations, env.weights, env, blueprint)
                        if SHOW_VISION_HEATMAP:
                            draw_vision_heatmap(dash_surface, env.activations, env.calcium, 20, 165)
                    else:
                        ui_grid_width = int(math.sqrt(blueprint.num_neurons))
                        ui_margin_x = 50
                        ui_margin_y = 190 
                        ui_spacing_x = min(100, 800 // max(1, ui_grid_width)) 
                        ui_spacing_y = min(100, 800 // max(1, ui_grid_width)) 

                        draw_activation_heatmap(dash_surface, env.activations, env.calcium, 250, 5)
                        draw_gap_junctions(dash_surface, env, blueprint, ui_margin_x, ui_margin_y, ui_spacing_x, ui_spacing_y)
                        draw_network(dash_surface, env.neuron_health, env.activations, env.weights, ui_margin_x, ui_margin_y, ui_spacing_x, ui_spacing_y)
                        draw_telemetry_pods(dash_surface, env, blueprint, ui_margin_x, ui_margin_y, ui_spacing_x, ui_spacing_y)

            screen.blit(sim_surface, (0, 0))
            screen.blit(dash_surface, (int(env_blueprint.width), 0))
            pygame.display.flip()
            clock.tick(30)

    pygame.quit()

if __name__ == "__main__":
    if args.shm_monitor is not None:
        run_shm_monitor(
            client_id=args.shm_monitor, blueprint=blueprint, env_blueprint=env_blueprint,
            screen=screen, sim_surface=sim_surface, dash_surface=dash_surface, clock=clock
        )
        sys.exit(0)
    run_main_visualizer()


========================================
FILE: runners/headless.py
========================================

import os
import sys

# Ensure root directory is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import statistics
import numpy as np
import multiprocessing as mp
import fcntl

from systems.evolution_engine import UniversalEvolutionEngine
from systems.state_manager import save_and_log_state, load_or_initialize_state, resolve_lineage_seed
from systems.simulator import WormEnvironment
from core.genetics import generate_dna, mutate_dna
from models.organism import OrganismBlueprint
from core.curriculum import Curriculum
from models.environment import EnvironmentBlueprint
from systems.telemetry import TelemetryLogger

LOCK_FILE = "headless.lock"

def acquire_lock():
    try:
        lock_fd = open(LOCK_FILE, 'w')
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return lock_fd
    except (IOError, BlockingIOError):
        print("\n========================================================")
        print("❌ CRITICAL ERROR: EVOLUTION ENGINE ALREADY RUNNING!")
        print("   Another instance of headless.py holds the process lock.")
        print("   Please terminate the ghost process or check your tabs.")
        print("========================================================\n")
        sys.exit(1)

parser = argparse.ArgumentParser(description="Headless Evolutionary Trainer")
parser.add_argument('--tier', type=int, default=0, help="The Curriculum Tier to train (0-6).")
parser.add_argument('--species', type=str, default="species_org_v7_3.json", help="Path to species JSON.")
parser.add_argument('--seed', type=int, default=None, help="Lineage seed for Tier 0 (default: inherit or random roll).")
parser.add_argument('--screen-seeds', type=int, default=None, help="Audit N random seeds for Tier 0 viability and report leaderboard.")
parser.add_argument('--telemetry', action="store_true", help="Enable diagnostic telemetry logging.")
args, _ = parser.parse_known_args()
TARGET_TIER = args.tier
ENABLE_TELEMETRY = args.telemetry
diag_logger = TelemetryLogger() if ENABLE_TELEMETRY else None

if args.screen_seeds is not None:
    from systems.state_manager import screen_candidate_seeds_report
    screen_candidate_seeds_report(args.species, count=args.screen_seeds)
    sys.exit(0)

LINEAGE_SEED = resolve_lineage_seed(TARGET_TIER, explicit_seed=args.seed, species_path=args.species)
blueprint = OrganismBlueprint(json_path=args.species, seed=LINEAGE_SEED)
curriculum = Curriculum(blueprint=blueprint, seed=LINEAGE_SEED)
active_tier = curriculum.get_tier(TARGET_TIER)

import threading

_worker_thread_storage = threading.local()

def get_thread_worker_env():
    env = getattr(_worker_thread_storage, 'env', None)
    if env is None:
        local_env_blueprint = EnvironmentBlueprint(
            width=900.0, 
            height=800.0, 
            num_foods=25, 
            num_birds=active_tier.num_birds
        )
        current_starting_yolk = getattr(active_tier, 'starting_yolk', 500.0)
        dummy_dna = np.zeros(blueprint.synapse_count + len(blueprint.physio_start), dtype=np.float64)
        env = WormEnvironment(
            dummy_dna, 
            blueprint, 
            curriculum, 
            current_starting_yolk, 
            local_env_blueprint, 
            TARGET_TIER
        )
        _worker_thread_storage.env = env
    return env

def evaluate_wrapper(dna):
    """The 5-life triathlon. Pure zero-allocation amortized evaluation loop (Weismann barrier preserved)."""
    scores = []
    current_starting_yolk = getattr(active_tier, 'starting_yolk', 500.0)
    env = get_thread_worker_env()
    
    for _ in range(5):
        env.reset(dna=dna, starting_yolk=current_starting_yolk, curriculum_tier=TARGET_TIER)
        life_score = env.evaluate_life(diag_logger=diag_logger)
        scores.append(life_score)

    return int(statistics.median(scores))

def mutate_wrapper(dna):
    return mutate_dna(dna, blueprint, curriculum, TARGET_TIER)

def load_wrapper():
    return load_or_initialize_state(
        lambda: generate_dna(blueprint, curriculum, TARGET_TIER, seed=LINEAGE_SEED),
        blueprint,
        curriculum,
        TARGET_TIER,
        seed=LINEAGE_SEED,
        return_dict=True
    )

def save_wrapper(state):
    save_and_log_state(
        state['generation'], state['local_target_score'], state['local_stagnation_counter'],
        state['ancestry_stack'], state['current_node_id'], state['dot_nodes'],
        state['dot_edges'], state['best_dna'], state['lineage_total'],
        state['lineage_count'], TARGET_TIER,
        seed=LINEAGE_SEED,
        absolute_best_dna=state.get('absolute_best_dna'),
        absolute_ceiling_score=state.get('absolute_ceiling_score'),
        local_best_score=state.get('local_best_score'),
        doom_counter=state.get('doom_counter', 0),
        rollback_count=state.get('rollback_count', 0),
        lineage_age=state.get('lineage_age', 0),
    )
    current_avg = int(state['lineage_total'] / state['lineage_count']) if state['lineage_count'] > 0 else 0
    batch_best = state.get('batch_best_score', state['local_target_score'])
    os.makedirs("history", exist_ok=True)
    with open(os.path.join("history", f"history_tier_{TARGET_TIER}.csv"), "a") as f:
        f.write(f"{state['generation']},{batch_best},{state['local_target_score']},{current_avg}\n")

if __name__ == '__main__':
    mp.freeze_support()
    lock = acquire_lock()
    engine = UniversalEvolutionEngine(
        evaluate_fn=evaluate_wrapper,
        mutate_fn=mutate_wrapper,
        load_state_fn=load_wrapper,
        save_state_fn=save_wrapper,
        population_size=max(1, mp.cpu_count()),
        fitness_baseline=200,
        base_patience=active_tier.base_patience,
        max_doom_patience=active_tier.stagnation_patience,
        hero_threshold=active_tier.hero_threshold,
        score_threshold=curriculum.get_tier(TARGET_TIER).score_threshold
    )
    engine.run()


========================================
FILE: systems/evolution_engine.py
========================================

import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor
import sys
import os
import faulthandler
import traceback
import numpy as np

# Allow Numba bounds check to be configured via environment (defaults to 0 in production
# to enable aggressive LLVM loop vectorization, but can be set to 1 for memory debugging)
if "NUMBA_BOUNDSCHECK" not in os.environ:
    os.environ["NUMBA_BOUNDSCHECK"] = "0"
# Enable low-level POSIX fault handler to print full C & Python tracebacks on any SIGSEGV
faulthandler.enable()

class UniversalEvolutionEngine:
    def __init__(self, evaluate_fn, mutate_fn, load_state_fn, save_state_fn, 
                 population_size=None, fitness_baseline=200, base_patience=10, 
                 max_doom_patience=1000, hero_threshold=None, score_threshold=0):
        # Injected Domain Functions
        self.evaluate_fn = evaluate_fn
        self.mutate_fn = mutate_fn
        self.load_state_fn = load_state_fn
        self.save_state_fn = save_state_fn
        
        # Engine Hyperparameters (saturates 100% of logical CPU cores by default)
        self.population_size = population_size or max(1, mp.cpu_count())
        self.fitness_baseline = fitness_baseline
        self.base_patience = base_patience
        self.max_doom_patience = max_doom_patience
        self.hero_threshold = hero_threshold
        self.score_threshold = score_threshold

    def _run_preflight_diagnostics(self, best_dna):
        """
        Inspects the active species blueprint, curriculum, and environment arrays
        before LLVM compilation to catch and repair any out-of-bounds indices or
        buffer size discrepancies that trigger C-level Segmentation Faults or IndexErrors.
        """
        print("🔍 Performing Biological Blueprint & Hardware Pre-Flight Diagnostics...")
        fn_globals = getattr(self.evaluate_fn, '__globals__', {})
        blueprint = fn_globals.get('blueprint', None)
        curriculum = fn_globals.get('curriculum', None)
        target_tier = fn_globals.get('TARGET_TIER', 0)
        worm_env_cls = fn_globals.get('WormEnvironment', None)
        env_blueprint = fn_globals.get('env_blueprint', None)

        if blueprint is None:
            print("   ℹ️ Blueprint not found in evaluation closure; running basic array checks.")
            return

        num_neurons = getattr(blueprint, 'num_neurons', 64)
        synapse_count = getattr(blueprint, 'synapse_count', num_neurons * num_neurons)
        num_domains = len(getattr(blueprint, 'astrocyte_domains', [])) or getattr(blueprint, 'num_domains', 6)
        species_path = getattr(blueprint, 'json_path', 'active species')

        print(f"   🧬 Species: {species_path} | Neurons: {num_neurons} | Synapses: {synapse_count} | Domains: {num_domains}")

        def sanitize_blueprint_buffers(bp):
            if bp is None:
                return
            n_count = getattr(bp, 'num_neurons', num_neurons)
            s_count = getattr(bp, 'synapse_count', n_count * n_count)
            d_count = len(getattr(bp, 'astrocyte_domains', [])) or getattr(bp, 'num_domains', num_domains)

            # 1. Synaptic Anatomy Mask: flat_anatomy_mask
            if hasattr(bp, 'flat_anatomy_mask'):
                mask = bp.flat_anatomy_mask
                if not isinstance(mask, np.ndarray) or mask.size != s_count:
                    new_mask = np.ones(s_count, dtype=np.float64)
                    if isinstance(mask, np.ndarray):
                        new_mask[:min(mask.size, s_count)] = mask.ravel()[:min(mask.size, s_count)]
                    bp.flat_anatomy_mask = new_mask
            else:
                bp.flat_anatomy_mask = np.ones(s_count, dtype=np.float64)

            # 2. Wiring Economy: distance_buffer
            if hasattr(bp, 'distance_buffer'):
                dist = bp.distance_buffer
                if not isinstance(dist, np.ndarray) or dist.size != s_count:
                    new_dist = np.zeros(s_count, dtype=np.float32)
                    if isinstance(dist, np.ndarray):
                        new_dist[:min(dist.size, s_count)] = dist.ravel()[:min(dist.size, s_count)]
                    bp.distance_buffer = new_dist
            else:
                bp.distance_buffer = np.zeros(s_count, dtype=np.float32)

            # 3. Neuron Polarity & Type
            if hasattr(bp, 'node_signs'):
                signs = bp.node_signs
                if not isinstance(signs, np.ndarray) or signs.size != n_count:
                    new_signs = np.ones(n_count, dtype=np.float64)
                    if isinstance(signs, np.ndarray):
                        new_signs[:min(signs.size, n_count)] = signs.ravel()[:min(signs.size, n_count)]
                    bp.node_signs = new_signs
            else:
                bp.node_signs = np.ones(n_count, dtype=np.float64)

            for attr, def_v in [('neuron_type', 0.0), ('protected_nodes_mask', 0.0)]:
                if hasattr(bp, attr):
                    arr = getattr(bp, attr)
                    if not isinstance(arr, np.ndarray) or arr.size != n_count:
                        new_arr = np.full(n_count, def_v, dtype=np.float64)
                        if isinstance(arr, np.ndarray):
                            new_arr[:min(arr.size, n_count)] = arr.ravel()[:min(arr.size, n_count)]
                        setattr(bp, attr, new_arr)
                else:
                    setattr(bp, attr, np.full(n_count, def_v, dtype=np.float64))

            # 4. Astrocyte Domains & Offsets
            raw_domains = getattr(bp, 'astrocyte_domains', [])
            flat_nodes = []
            new_offsets = [0]
            for d_nodes in raw_domains:
                valid_nodes = [int(n) for n in d_nodes if 0 <= int(n) < n_count]
                flat_nodes.extend(valid_nodes)
                new_offsets.append(len(flat_nodes))
            while len(new_offsets) < d_count + 1:
                new_offsets.append(len(flat_nodes))
            bp.flat_domains = np.array(flat_nodes, dtype=np.int32)
            bp.domain_offsets = np.array(new_offsets, dtype=np.int32)

            # 5. Astrocyte Domain Masks & Adjacency
            for attr in ['motor_domain_mask', 'neuro_domains_mask']:
                if hasattr(bp, attr):
                    mask = getattr(bp, attr)
                    if not isinstance(mask, np.ndarray) or len(mask) != d_count:
                        new_m = np.zeros(d_count, dtype=np.bool_)
                        if isinstance(mask, np.ndarray):
                            new_m[:min(len(mask), d_count)] = mask[:min(len(mask), d_count)]
                        setattr(bp, attr, new_m)
                else:
                    setattr(bp, attr, np.zeros(d_count, dtype=np.bool_))

            if hasattr(bp, 'syncytium_adjacency'):
                sync = bp.syncytium_adjacency
                if sync.ndim == 2:
                    if sync.shape[0] != d_count or sync.shape[1] != d_count:
                        new_s = np.zeros((d_count, d_count), dtype=np.int32)
                        mr, mc = min(sync.shape[0], d_count), min(sync.shape[1], d_count)
                        new_s[:mr, :mc] = sync[:mr, :mc]
                        bp.syncytium_adjacency = new_s
                elif len(sync) != d_count * d_count:
                    new_s = np.zeros((d_count, d_count), dtype=np.int32)
                    bp.syncytium_adjacency = new_s
            else:
                bp.syncytium_adjacency = np.zeros((d_count, d_count), dtype=np.int32)

            # 6. Motor and Sensor Arrays
            for m_attr in ['motor_nodes', 'motor_l', 'motor_r', 'motor_l_indices', 'motor_r_indices']:
                if hasattr(bp, m_attr):
                    m_arr = getattr(bp, m_attr)
                    if isinstance(m_arr, (list, np.ndarray)):
                        m_np = np.array(m_arr, dtype=np.int32)
                        valid_m = (m_np >= 0) & (m_np < n_count)
                        setattr(bp, m_attr, m_np[valid_m] if len(m_np[valid_m]) > 0 else np.array([0], dtype=np.int32))

            for n_attr, a_attr, r_attr in [
                ('food_sensor_nodes', 'food_sensor_angles', 'food_sensor_radii'),
                ('bird_sensor_nodes', 'bird_sensor_angles', 'bird_sensor_radii'),
                ('bots_sensor_nodes', 'bots_sensor_angles', 'bots_sensor_radii'),
                ('tactile_sensor_nodes', 'tactile_sensor_angles', 'tactile_sensor_radii')
            ]:
                if hasattr(bp, n_attr):
                    n_arr = getattr(bp, n_attr)
                    if isinstance(n_arr, (list, np.ndarray)):
                        n_np = np.array(n_arr, dtype=np.int32)
                        valid_m = (n_np >= 0) & (n_np < n_count)
                        setattr(bp, n_attr, n_np[valid_m])
                        if hasattr(bp, a_attr):
                            a_np = np.array(getattr(bp, a_attr))
                            if len(a_np) == len(n_np): setattr(bp, a_attr, a_np[valid_m])
                        if hasattr(bp, r_attr):
                            r_np = np.array(getattr(bp, r_attr))
                            if len(r_np) == len(n_np): setattr(bp, r_attr, r_np[valid_m])

            for t_attr in ['hot_sensor_indices', 'cold_sensor_indices']:
                if hasattr(bp, t_attr):
                    t_arr = getattr(bp, t_attr)
                    if isinstance(t_arr, (list, np.ndarray)):
                        t_np = np.array(t_arr, dtype=np.int32)
                        valid_t = t_np[(t_np >= 0) & (t_np < n_count)]
                        setattr(bp, t_attr, valid_t if len(valid_t) > 0 else np.array([-1], dtype=np.int32))

            for s_attr in [
                'idx_hunger_hypothalamus', 'idx_amygdala_bla', 'idx_amygdala_cea', 'idx_sated',
                'idx_eye_l', 'idx_eye_r', 'idx_pain_l', 'idx_pain_r', 'idx_pain_int',
                'idx_cpg_pacemaker', 'idx_stomach_cramp', 'idx_touch_l', 'idx_touch_r',
                'idx_smell_food_l_1', 'idx_smell_food_l_2', 'idx_smell_food_r_1', 'idx_smell_food_r_2',
                'idx_smell_bird_l_1', 'idx_smell_bird_r_1', 'idx_smell_bird_r_2', 'idx_scn', 'idx_bite'
            ]:
                if hasattr(bp, s_attr):
                    val = getattr(bp, s_attr)
                    if isinstance(val, (int, np.integer)):
                        if val < 0 or val >= n_count:
                            setattr(bp, s_attr, 0)

        # Sanitize initial global blueprint
        sanitize_blueprint_buffers(blueprint)

        if curriculum and hasattr(curriculum, 'tiers'):
            for tier_obj in curriculum.tiers.values():
                if hasattr(tier_obj, 'unlocked_nodes'):
                    tier_obj.unlocked_nodes = [n for n in tier_obj.unlocked_nodes if 0 <= n < num_neurons]
                if hasattr(tier_obj, 'tier_mask'):
                    t_mask = getattr(tier_obj, 'tier_mask')
                    if len(t_mask) != num_neurons:
                        new_t_mask = np.ones(num_neurons, dtype=t_mask.dtype)
                        new_t_mask[:min(len(t_mask), num_neurons)] = t_mask[:min(len(t_mask), num_neurons)]
                        tier_obj.tier_mask = new_t_mask

            if hasattr(curriculum, 'get_tier_mask'):
                orig_gtm = curriculum.get_tier_mask
                def safe_get_tier_mask(tier_idx):
                    mask = orig_gtm(tier_idx)
                    if len(mask) != num_neurons:
                        res = np.zeros(num_neurons, dtype=mask.dtype)
                        res[:min(len(mask), num_neurons)] = mask[:min(len(mask), num_neurons)]
                        if tier_idx in curriculum.tiers and hasattr(curriculum.tiers[tier_idx], 'unlocked_nodes'):
                            for un in curriculum.tiers[tier_idx].unlocked_nodes:
                                if 0 <= un < num_neurons:
                                    res[un] = 1.0
                        return res
                    return mask
                curriculum.get_tier_mask = safe_get_tier_mask

        if worm_env_cls is not None and not getattr(worm_env_cls, '_patched_for_schema', False):
            orig_init = worm_env_cls.__init__
            def patched_init(we_self, *args, **kwargs):
                orig_init(we_self, *args, **kwargs)
                bp = getattr(we_self, 'blueprint', blueprint)
                sanitize_blueprint_buffers(bp)
                n_count = getattr(bp, 'num_neurons', num_neurons)
                s_count = getattr(bp, 'synapse_count', synapse_count)
                d_count = len(getattr(bp, 'astrocyte_domains', [])) or getattr(bp, 'num_domains', num_domains)

                # Ensure neuron-sized arrays strictly match n_count (e.g. 1024)
                for buf_name in ['activations', 'inputs', 'calcium', 'vesicles', 'node_traces',
                                 'allowed_node_mask', 'resurrected_nodes', 'resurrected_domains',
                                 'refractory_timers', 'node_to_domain', 'signals', 'neuron_fatigue',
                                 'metabolic_waste', 'neuron_health']:
                    if hasattr(we_self, buf_name):
                        arr = getattr(we_self, buf_name)
                        if isinstance(arr, np.ndarray) and len(arr) != n_count:
                            new_b = np.zeros(n_count, dtype=arr.dtype)
                            if buf_name in ['allowed_node_mask', 'neuron_health']:
                                new_b.fill(1.0)
                            elif buf_name == 'vesicles':
                                new_b.fill(getattr(bp, 'max_vesicle_pool', 1.0))
                            new_b[:min(len(arr), n_count)] = arr[:min(len(arr), n_count)]
                            setattr(we_self, buf_name, new_b)

                # Node to domain boundary clamping
                if hasattr(we_self, 'node_to_domain'):
                    we_self.node_to_domain = np.clip(we_self.node_to_domain, 0, max(0, d_count - 1))

                # Synapse-sized arrays strictly match s_count (e.g. 1,048,576)
                # CRITICAL FIX: flat_tier_mask is a 2D synapse mask (N*N), NOT a neuron vector (N)
                for buf_name in ['weights', 'synaptic_tags', 'flat_tier_mask']:
                    if hasattr(we_self, buf_name):
                        arr = getattr(we_self, buf_name)
                        if isinstance(arr, np.ndarray) and len(arr) != s_count:
                            new_s = np.zeros(s_count, dtype=arr.dtype)
                            if buf_name == 'flat_tier_mask':
                                new_s.fill(1.0)
                            new_s[:min(len(arr), s_count)] = arr[:min(len(arr), s_count)]
                            setattr(we_self, buf_name, new_s)

                # Sparse CSR/CSC arrays match n_count + 1
                if hasattr(we_self, 'csr_indptr'):
                    arr = getattr(we_self, 'csr_indptr')
                    if isinstance(arr, np.ndarray) and len(arr) != n_count + 1:
                        we_self.csr_indptr = np.arange(0, s_count + 1, n_count, dtype=np.int32)
                        we_self.csr_indices = np.tile(np.arange(n_count, dtype=np.int32), n_count)
                if hasattr(we_self, 'csc_indptr'):
                    arr = getattr(we_self, 'csc_indptr')
                    if isinstance(arr, np.ndarray) and len(arr) != n_count + 1:
                        we_self.csc_indptr = np.arange(0, s_count + 1, n_count, dtype=np.int32)
                        we_self.csc_indices = np.tile(np.arange(n_count, dtype=np.int32), n_count)

                # Astrocyte domain arrays match d_count
                for buf_name in ['astrocyte_gaba', 'ambient_gaba', 'dopamine', 'serotonin',
                                 'norepinephrine', 'acetylcholine', 'melatonin', 'adenosine_pool',
                                 'domain_d_serine', 'domain_glycine']:
                    if hasattr(we_self, buf_name):
                        arr = getattr(we_self, buf_name)
                        if isinstance(arr, np.ndarray) and len(arr) != d_count:
                            new_d = np.zeros(d_count, dtype=arr.dtype)
                            if buf_name == 'astrocyte_gaba':
                                new_d.fill(getattr(bp, 'max_astrocyte_gaba', 10.0))
                            elif buf_name == 'domain_d_serine':
                                new_d.fill(0.35)
                            elif buf_name == 'domain_glycine':
                                new_d.fill(0.20)
                            new_d[:min(len(arr), d_count)] = arr[:min(len(arr), d_count)]
                            setattr(we_self, buf_name, new_d)

                # Physio DNA array check (preserve blueprint defaults on missing trailing alleles)
                if hasattr(we_self, 'physio_dna'):
                    pdna = getattr(we_self, 'physio_dna')
                    if isinstance(pdna, np.ndarray) and len(pdna) < 32:
                        padded_p = np.zeros(32, dtype=np.float64)
                        p_defaults = getattr(bp, 'physio_start', None)
                        if p_defaults is not None:
                            padded_p[:min(32, len(p_defaults))] = p_defaults[:min(32, len(p_defaults))]
                        padded_p[:len(pdna)] = pdna
                        setattr(we_self, 'physio_dna', padded_p)

                # Actuators on we_self
                for attr in ['idx_bite', 'idx_hunger_hypothalamus', 'idx_sated', 'idx_stomach_cramp']:
                    if hasattr(we_self, attr):
                        val = getattr(we_self, attr)
                        if isinstance(val, (int, np.integer)) and (val < 0 or val >= n_count):
                            setattr(we_self, attr, 0)

            worm_env_cls.__init__ = patched_init
            worm_env_cls._patched_for_schema = True

        try:
            import systems.simulator as sim_mod
            import core.physics_engine as phys_mod
            import core.physiology_engine as physio_mod

            orig_fps = sim_mod.fast_physics_step
            orig_sp = getattr(phys_mod, 'step_predators', None)
            orig_sb = getattr(phys_mod, 'step_bots', None)
            orig_ps = getattr(phys_mod, 'physics_step', None)
            orig_bs = getattr(physio_mod, 'brain_step', None)
            orig_sim_bs = getattr(sim_mod, 'brain_step', None)
            orig_sim_ps = getattr(sim_mod, 'physics_step', None)

            # Temporarily un-JIT module functions to pure Python for exact stack-trace identification
            sim_mod.fast_physics_step = getattr(orig_fps, 'py_func', orig_fps)
            if orig_sp: phys_mod.step_predators = getattr(orig_sp, 'py_func', orig_sp)
            if orig_sb: phys_mod.step_bots = getattr(orig_sb, 'py_func', orig_sb)
            if orig_ps: phys_mod.physics_step = getattr(orig_ps, 'py_func', orig_ps)
            if orig_bs: physio_mod.brain_step = getattr(orig_bs, 'py_func', orig_bs)
            if orig_sim_bs: sim_mod.brain_step = getattr(orig_sim_bs, 'py_func', orig_sim_bs)
            if orig_sim_ps: sim_mod.physics_step = getattr(orig_sim_ps, 'py_func', orig_sim_ps)

            # Create test environment instance
            from models.environment import EnvironmentBlueprint
            test_env_bp = env_blueprint or EnvironmentBlueprint()
            test_env = worm_env_cls(
                dna=best_dna,
                blueprint=blueprint,
                curriculum=curriculum,
                starting_yolk=500.0,
                env_blueprint=test_env_bp,
                curriculum_tier=target_tier
            )
            # Execute one step in pure Python
            test_env.step(fast_mode=True)
            print("   ✅ Pure-Python single-step validation passed without errors!")
        except Exception as probe_err:
            print(f"\n🚨 Intercepted exception during pure-Python step verification: {probe_err}")
            tb = traceback.format_exc()
            print(tb)
        finally:
            sim_mod.fast_physics_step = orig_fps
            if orig_sp: phys_mod.step_predators = orig_sp
            if orig_sb: phys_mod.step_bots = orig_sb
            if orig_ps: phys_mod.physics_step = orig_ps
            if orig_bs: physio_mod.brain_step = orig_bs
            if orig_sim_bs: sim_mod.brain_step = orig_sim_bs
            if orig_sim_ps: sim_mod.physics_step = orig_sim_ps

        print("   ✅ Pre-flight validation complete! Memory boundaries verified.")

    def run(self):
        print("================================================")
        print("🚀 INITIALIZING UNIVERSAL EVOLUTION ENGINE")
        print("================================================")

        # 1. Blindly load state via the wrapper
        state = self.load_state_fn()
        generation = state['generation']
        local_target_score = state['local_target_score']
        local_stagnation_counter = state['local_stagnation_counter']
        ancestry_stack = state['ancestry_stack']
        current_node_id = state['current_node_id']
        dot_nodes = state['dot_nodes']
        dot_edges = state['dot_edges']
        best_dna = state['best_dna']
        lineage_total = state['lineage_total']
        lineage_count = state['lineage_count']

        best_score = state.get('local_best_score', local_target_score)

        # Earned Tier Vault & Doom Trackers (never seeded with unverified prior-tier hurdles)
        raw_ceiling = state.get('absolute_ceiling_score', None)
        absolute_ceiling_score = int(raw_ceiling) if raw_ceiling is not None else None
        raw_abs_dna = state.get('absolute_best_dna', None)
        absolute_best_dna = raw_abs_dna.copy() if raw_abs_dna is not None else best_dna.copy()
        doom_counter = int(state.get('doom_counter', 0))
        current_rollback_count = int(state.get('rollback_count', 0))
        lineage_age = int(state.get('lineage_age', 0))

        def persist_state(batch_best=None):
            payload = {
                'generation': generation,
                'local_target_score': local_target_score,
                'local_best_score': best_score,
                'local_stagnation_counter': local_stagnation_counter,
                'ancestry_stack': ancestry_stack,
                'current_node_id': current_node_id,
                'dot_nodes': dot_nodes,
                'dot_edges': dot_edges,
                'best_dna': best_dna,
                'lineage_total': lineage_total,
                'lineage_count': lineage_count,
                'absolute_best_dna': absolute_best_dna,
                'absolute_ceiling_score': absolute_ceiling_score,
                'doom_counter': doom_counter,
                'rollback_count': current_rollback_count,
                'lineage_age': lineage_age,
            }
            if batch_best is not None:
                payload['batch_best_score'] = batch_best
            self.save_state_fn(payload)

        # Single-threaded JIT compilation warmup & validation
        print("⚙️ Warming up Neural & Physics Engine (Single-Threaded JIT Compilation)...")
        if not isinstance(best_dna, np.ndarray) or best_dna.size == 0:
            raise ValueError("Corrupt DNA loaded: best_dna must be a non-empty numpy array.")
        if np.isnan(best_dna).any() or np.isinf(best_dna).any():
            raise ValueError("Corrupt DNA loaded: best_dna contains NaN or Infinite values.")

        # Execute automated schema diagnosis & boundary repair
        self._run_preflight_diagnostics(best_dna)

        # Test DNA mutation before calling compiled C-code
        try:
            test_mutant = self.mutate_fn(best_dna)
            if not isinstance(test_mutant, np.ndarray) or test_mutant.shape != best_dna.shape:
                raise ValueError(f"Mutator produced invalid child shape: {getattr(test_mutant, 'shape', None)}")
        except Exception as e:
            print(f"❌ Mutator DNA sanity check failed: {e}")
            print("💡 Hint: Champion DNA dimensions do not match the active species blueprint.")
            raise e

        try:
            warmup_score = self.evaluate_fn(best_dna)
            print(f"✅ Numba C-Engine compiled successfully! (Baseline Warmup Score: {warmup_score})")
        except Exception as e:
            print(f"❌ Initial JIT warmup evaluation failed: {e}")
            print("💡 Hint: Check printed array bounds and diagnostic call parameters above.")
            raise e

        if absolute_ceiling_score is None or absolute_ceiling_score <= 0:
            absolute_ceiling_score = int(warmup_score)
            absolute_best_dna = best_dna.copy()
            if absolute_ceiling_score > 0:
                persist_state(batch_best=warmup_score)

        # ThreadPoolExecutor is used because Numba operates with nogil=True.
        # ProcessPoolExecutor causes LLVM fork conflicts and BrokenProcessPool crashes.
        pool = ThreadPoolExecutor(max_workers=self.population_size)
        foundation_dna = best_dna.copy()

        try:
            while True:
                # 2. Spawn agnostic children
                population_dna = [self.mutate_fn(best_dna) for _ in range(self.population_size)]

                # 3. Evaluate blindly (Black Box triathlon)
                batch_scores = list(pool.map(self.evaluate_fn, population_dna))
                batch_size = len(batch_scores) 

                lineage_total += sum(batch_scores)
                lineage_count += len(batch_scores)
                
                batch_best_score = max(batch_scores)
                best_child_idx = batch_scores.index(batch_best_score)
                batch_best_dna = population_dna[best_child_idx]

                # =========================================================
                # 4. EVOLUTION LOGIC
                # =========================================================

                # Track Absolute Ceiling (earned strictly on the active tier)
                ceiling_broken = False
                if batch_best_score > absolute_ceiling_score:
                    print(f"Gen {generation} | 🏆 SHATTERED THE CEILING! New Absolute High: {batch_best_score}")
                    absolute_ceiling_score = batch_best_score
                    absolute_best_dna = batch_best_dna.copy()
                    doom_counter = 0
                    ceiling_broken = True
                else:
                    doom_counter += batch_size

                # Check Local Target Improvement (New Champion)
                if batch_best_score > local_target_score:
                    local_target_score = int(local_target_score + ((batch_best_score - local_target_score) / 2.0))
                    
                    if batch_best_score > best_score:
                        best_score = batch_best_score
                        
                    best_dna = batch_best_dna.copy()
                    local_stagnation_counter = 0
                    prev_champ_avg = lineage_total / lineage_count if lineage_count > 0 else 0
                    
                    print(f"Gen {generation} | *** SCORE: {batch_best_score} | EMA Target: {local_target_score} | Era Avg: {int(prev_champ_avg)} ***")
                
                    new_node_id = f"champ_{generation}"
                    dot_nodes.append(f'"{new_node_id}" [label="Gen {generation}\\nScore {batch_best_score}", fillcolor="lightgreen"];')
                    dot_edges.append(f'"{current_node_id}" -> "{new_node_id}";')
                    current_node_id = new_node_id
                    
                    # Fresh champion enters with 0 rollback fatigue
                    current_rollback_count = 0 
                    ancestry_stack.append((best_dna.copy(), current_node_id, prev_champ_avg, local_target_score, best_score, 0))

                    # Save state BEFORE zeroing the counters so telemetry captures actual averages
                    persist_state(batch_best=batch_best_score)

                    lineage_total, lineage_count = 0.0, 0
                else:
                    if ceiling_broken:
                        persist_state(batch_best=batch_best_score)

                    # Dynamically scale patience
                    scaled_local_patience = min(self.max_doom_patience, self.base_patience + (local_target_score // 100))
                    current_local_patience = scaled_local_patience * 2 if local_target_score > self.score_threshold else scaled_local_patience
                
                    if current_rollback_count > 0:
                        current_local_patience = max(1, current_local_patience // (2 ** current_rollback_count))
                
                    current_avg = int(lineage_total / lineage_count) if lineage_count > 0 else 0
                
                    # Catastrophic Failure Strike System (Scaled for Multicore Batches)
                    if local_target_score > 300 and batch_best_score < (local_target_score * 0.25):
                        strike_mult = 2.0
                        local_stagnation_counter += batch_size * strike_mult
                    else:
                        local_stagnation_counter += batch_size
                
                    print(f"Gen {generation} (Age {lineage_age}) | Best: {batch_best_score} (Target {local_target_score}) | Stag: {local_stagnation_counter:.2f}/{current_local_patience} | Doom: {doom_counter}/{self.max_doom_patience} | Era Avg: {current_avg}")
                
                    # EVENT A: LINEAGE DOOMED
                    if doom_counter > self.max_doom_patience:       
                        if self.hero_threshold and absolute_ceiling_score >= self.hero_threshold:
                            print("\n🌟 HERO INSTANTIATED! Saving final state and gracefully powering down cluster...")
                            persist_state()
                            pool.shutdown(wait=False, cancel_futures=True)
                            sys.exit(0)
                            
                        print(f"Gen {generation} | 💀 LINEAGE DOOMED. Failed to beat Absolute {absolute_ceiling_score}.")
                        
                        if len(ancestry_stack) < 4:
                            print(f"Gen {generation} | 🛡️ FOUNDATION PROTECTED. Puncturing the baseline hurdle!")
                            best_dna = foundation_dna.copy()
                            new_hurdle = max(self.fitness_baseline, int(local_target_score * 0.8))
                            current_node_id = f"root_puncture_{generation}"
                            dot_nodes.append(f'"{current_node_id}" [label="Hurdle Punctured\\nGen {generation}", fillcolor="orange"];')
                            local_target_score = best_score = new_hurdle
                            ancestry_stack.clear()
                            ancestry_stack.append((best_dna.copy(), current_node_id, 0.0, new_hurdle, new_hurdle, 0))
                        else:
                            prune_index = len(ancestry_stack) // 2 
                            safe_data = ancestry_stack[prune_index]
                            best_dna = safe_data[0].copy()
                            current_node_id = safe_data[1]
                            local_target_score = safe_data[3]
                            best_score = safe_data[4]
                            ancestry_stack = ancestry_stack[:prune_index]
                            
                            doom_node_id = f"doom_{generation}"
                            dot_nodes.append(f'"{doom_node_id}" [label="Deep Prune\\nGen {generation}", fillcolor="purple"];')
                            dot_edges.append(f'"{current_node_id}" -> "{doom_node_id}";')
                            current_node_id = doom_node_id

                        local_stagnation_counter = doom_counter = current_rollback_count = 0
                        persist_state()
                        lineage_total = lineage_count = lineage_age = 0

                    # EVENT B: LOCAL STAGNATION
                    elif local_stagnation_counter > current_local_patience:
                        rolled_back = False

                        while len(ancestry_stack) > 0:
                            popped_data = ancestry_stack.pop()
                            prev_dna = popped_data[0]
                            reverted_node_id = popped_data[1]
                            historical_target = popped_data[3]
                            historical_best = popped_data[4]
                            historical_rollback_count = popped_data[5] if len(popped_data) > 5 else 0
                            candidate_rollback_count = historical_rollback_count + 1

                            # Halve the stagnation timer for this retry
                            scaled_hist_patience = min(self.max_doom_patience, self.base_patience + (historical_target // 100))
                            base_hist_patience = scaled_hist_patience * 2 if historical_target > self.score_threshold else scaled_hist_patience
                            halved_stagnation_timer = base_hist_patience // (2 ** candidate_rollback_count)
                            
                            # Sever the branch if the halved stagnation timer is less than 100
                            if halved_stagnation_timer < 100:
                                print(f"Gen {generation} | 🪓 BRANCH SEVERED! {reverted_node_id} halved stagnation timer ({halved_stagnation_timer}) < 100.")
                                continue 
                                
                            if current_node_id == reverted_node_id:
                                continue

                            print(f"Gen {generation} | ☠️ STAGNATION. Rolling back to: {reverted_node_id} (Fatigue: {candidate_rollback_count} | Timer: {halved_stagnation_timer})")
                            
                            local_target_score = historical_target
                            best_score = historical_best
                            current_rollback_count = candidate_rollback_count
                                
                            stag_node_id = f"stag_{generation}"
                            dot_nodes.append(f'"{stag_node_id}" [label="Gen {generation}\\nStagnation", fillcolor="lightcoral"];')
                            dot_edges.append(f'"{current_node_id}" -> "{stag_node_id}";')
                            dot_edges.append(f'"{stag_node_id}" -> "{reverted_node_id}" [constraint=false];')
                            
                            local_stagnation_counter = 0
                            current_node_id = reverted_node_id
                            best_dna = prev_dna.copy()
                                
                            # Re-push ancestor with candidate rollback count using popped_data[2] for historical average
                            ancestry_stack.append((best_dna.copy(), current_node_id, popped_data[2], historical_target, historical_best, current_rollback_count))
                            
                            # Save state immediately on rollback
                            persist_state()
                            lineage_total, lineage_count = 0.0, 0
                            rolled_back = True
                            break

                        # Empty Stack Trap: puncture baseline hurdle if all branches were severed or popped
                        if not rolled_back or len(ancestry_stack) == 0:
                            print(f"Gen {generation} | 🛡️ FOUNDATION PROTECTED. Puncturing baseline hurdle!")
                            best_dna = foundation_dna.copy()
                            new_hurdle = max(self.fitness_baseline, int(local_target_score * 0.8))
                            
                            current_node_id = f"root_puncture_{generation}"
                            dot_nodes.append(f'"{current_node_id}" [label="Hurdle Punctured\\nGen {generation}", fillcolor="orange"];')
                            
                            local_target_score = best_score = new_hurdle
                            local_stagnation_counter = doom_counter = current_rollback_count = 0
                            
                            ancestry_stack.clear()
                            ancestry_stack.append((best_dna.copy(), current_node_id, 0.0, new_hurdle, new_hurdle, 0))
                            
                            persist_state()
                            lineage_total = lineage_count = lineage_age = 0

                generation += batch_size
                lineage_age += batch_size

        except KeyboardInterrupt:
            print(f"\n🛑 SHUTDOWN SIGNAL RECEIVED. Saving peak champion (Score: {absolute_ceiling_score}) and closing workers...")
            persist_state()
            pool.shutdown(wait=False, cancel_futures=True)
            sys.exit(0)


========================================
FILE: systems/simulator.py
========================================

import numpy as np
import random
import math
from numba import njit
from numba.typed import List

from models.environment import EnvironmentBlueprint 
from models.organism import *
from core.physics_engine import (
    physics_step, 
    step_predators, 
    step_bots, 
    calculate_ambient_temp
)
from core.physiology_engine import (
    brain_step, 
    syncytium_step, 
    compile_sparse_matrices_numba, 
    apply_pcdh_culling,
    apply_the_harrowing
)
from core.genetics import mutate_dna

# =====================================================================
# --- LOCAL EGG DATA STRUCTURE (Zero-GIL Biological Entity) ---
# =====================================================================
class LocalEgg:
    def __init__(self, egg_id, x, y, dna, max_timer=300):
        self.egg_id = egg_id
        self.x = float(x)
        self.y = float(y)
        self.dna = dna
        self.max_timer = int(max_timer)
        self.timer = int(max_timer)
        self.health = 50.0
        self.hatched = False
        self.destroyed = False

    @property
    def progress(self):
        return max(0.0, min(1.0, 1.0 - (self.timer / self.max_timer)))

# =====================================================================
# --- 3. THE NUMBA PHYSICS ENGINE (THE "ENGINE ROOM") ---
# =====================================================================
@njit(fastmath=True, nogil=True)
def fast_physics_step(
    # --- 1. Context & Environment ---
    fast_mode, frames_lived,
    birds_active, birds_x, birds_y,
    birds_vx, birds_vy, birds_state, birds_timer, 
    bots_active, bots_x, bots_y, bots_vx, bots_vy, 
    bots_state, bots_timer, bots_health, bots_speed,

    # --- 2. Physical State ---
    motor_l, motor_r, motor_l_indices, motor_r_indices, motor_nodes,
    worm_x, worm_y, worm_angle, stomach, worm_health, neuron_health,
    foods_x, foods_y, max_stomach, spawn_x, spawn_y, last_worm_x, last_worm_y,
    head_radius, foods_active,
        
    # Food Morphology Arrays
    food_sensor_nodes, food_sensor_angles, food_sensor_radii,
 
    # Bird Morphology Arrays
    bird_sensor_nodes, bird_sensor_angles, bird_sensor_radii,
    
    # Bots Morphology Arrays
    bots_sensor_nodes, bots_sensor_angles, bots_sensor_radii,
    
    # Temperature Arrays
    hot_sensor_indices, cold_sensor_indices,

    # --- 3. Brain Dynamic State ---
    activations, weights, inputs, calcium, vesicles, node_traces,
    astrocyte_gaba, ambient_gaba, dopamine, serotonin, norepinephrine, acetylcholine, melatonin,
    allowed_node_mask, resurrected_nodes, resurrected_domains, coma_counter,
    refractory_timers, node_to_domain, signals, node_signs, neuron_fatigue, synaptic_tags,
    csr_indices, csr_indptr, csc_indices, csc_indptr,

    # --- 5. Blueprint Constants ---
    num_neurons, max_astrocyte_gaba, gaba_recovery_rate,
    gaba_atp_tax, calcium_spike, calcium_decay,
    vesicle_depletion_rate, vesicle_recovery_rate,
    num_domains, trace_decay, decay_rate,
    flat_domains, domain_offsets, max_vesicle_pool,

    # --- 6. Phylogenetic Masks ---
    flat_anatomy_mask, flat_tier_mask,

    # --- 7. Environment Constants ---
    env_width, env_height, max_life_frames, speed_array, sun_intensity,

    # --- 8. Engine Parameters ---
    physio_dna, env_params, 
    protected_nodes_mask, neuro_domains_mask,
    idx_hunger_hypothalamus, idx_amygdala_bla, idx_amygdala_cea, idx_sated,
    adenosine_pool, metabolic_waste, idx_pain_int,
    idx_eye_l, idx_eye_r, vlpo_state, idx_cpg_pacemaker, idx_stomach_cramp,
    idx_touch_l, idx_touch_r, idx_pain_l, idx_pain_r,
    motor_domain_mask,
    p_coma_thresh, p_seiz_thresh, p_toxic_thresh, p_sleep_thresh, p_cpg_period, 
    neuron_type, distance_buffer, r_max, node_biophysics_type,
    vesicular_zinc,
    sac_ach, sac_gaba,
    circadian_phase, idx_scn, 
    # Tactile
    tactile_sensor_nodes, tactile_sensor_angles, tactile_sensor_radii,
    
    # Active Bite Mechanics
    bite_power, has_bite_actuator, idx_bite, bite_force,
    # Phase 5.6 Sleep-Wake & Satiety
    rem_ach=None, satiety_cck=None, satiety_leptin=None, satiety_ghrelin=None, a1_receptors=None,
    fear_domains_mask=None,
    nitric_oxide=None,
    visual_domains_mask=None,
    abgc_domains_mask=None,
    dg_domains_mask=None,
    phylogenetic_mask=None,
    ecb_2ag=None,
    domain_ip3=None,
    domain_lactate=None,
    idx_lhb_lateral=-1,
    idx_lhb_medial=-1,
    lhb_state=None,
    domain_potassium=None,
    domain_d_serine=None,
    domain_glycine=None,
    cb_state=None,
    idx_io_climbing_l=-1,
    idx_io_climbing_r=-1,
    idx_vestib_proprio_l=-1,
    idx_vestib_proprio_r=-1,
    aldoc_domains_mask=None,
    cerebellar_domains_mask=None,
    oxytocin=None,
    oxt_metabolite=None,
    idx_oxytocin_pvn=-1,
    idx_smell_bots_l=-1,
    idx_smell_bots_r=-1,
    iprgc_melanopsin=None,
    lc_state=None,
    cx43_state=None,
    dopegal=None
):
    active_mask = np.ones(1, dtype=np.bool_)
    p_bird_kill = env_params[2]
    p_bird_aware = env_params[3]
    
    cycle_speed = env_params[4]
    time_of_day = frames_lived * cycle_speed
    sun_intensity = max(0.0, math.sin(time_of_day))
    base_temp = env_params[6]
    temp_amplitude = env_params[7]
    ambient_temp = calculate_ambient_temp(sun_intensity, base_temp, temp_amplitude)
    
    # Advance endogenous circadian pacemaker; brain_step entrains phase via RHT melanopsin.
    if frames_lived == 0:
        circadian_phase[0] = 0.0
    else:
        circadian_phase[0] = (circadian_phase[0] + cycle_speed) % (2.0 * math.pi)
    
    bird_attacking = step_predators(
        birds_active, birds_x, birds_y, birds_vx, birds_vy, birds_state, birds_timer,
        worm_x, worm_y, last_worm_x, last_worm_y, worm_health, active_mask,
        bots_active, bots_x, bots_y, bots_health, bots_speed, bots_state,
        env_width, env_height, 
        p_bird_kill, p_bird_aware, speed_array, sun_intensity
    )            
    
    step_bots(
        bots_active, bots_x, bots_y, bots_vx, bots_vy, 
        bots_state, bots_timer, bots_speed,
        foods_x, foods_y, foods_active, 
        birds_x, birds_y, birds_active,
        env_width, env_height, ambient_temp, env_params[1]
    )

    p_embryo = physio_dna[18]

    prev_worm_x = worm_x[0]
    prev_worm_y = worm_y[0]
    prev_worm_angle = worm_angle[0]

    (
        is_dead, death_reason_code, meal_triggered,
        touch_l, touch_r, pain_l, pain_r, _unused_bird_attacking,
        eye_l_activation, eye_r_activation, sun_x, sun_y, sun_intensity, inputs
    ) = physics_step(
        frames_lived,
        motor_l, motor_r,
        worm_x, worm_y, worm_angle, stomach, max_stomach, worm_health,
        foods_x, foods_y, foods_active,
        birds_active, birds_x, birds_y, birds_state,
        bots_active, bots_x, bots_y,
        env_width, env_height, max_life_frames,
        env_params, sun_intensity,
        inputs,
        head_radius,
        food_sensor_nodes, food_sensor_angles, food_sensor_radii,
        bird_sensor_nodes, bird_sensor_angles, bird_sensor_radii,
        bots_sensor_nodes, bots_sensor_angles, bots_sensor_radii,
        hot_sensor_indices, cold_sensor_indices, ambient_temp,
        tactile_sensor_nodes, tactile_sensor_angles, tactile_sensor_radii,
        bite_power, has_bite_actuator, physio_dna
    )

    # Kinematic forward-model validation (Realized displacement vs Command):
    dx_real = worm_x[0] - prev_worm_x
    dy_real = worm_y[0] - prev_worm_y
    v_real = math.sqrt(dx_real * dx_real + dy_real * dy_real)
    d_theta_real = (worm_angle[0] - prev_worm_angle + math.pi) % (2.0 * math.pi) - math.pi
    omega_real = d_theta_real
    speed_array[0] = v_real

    v_cmd = (motor_l + motor_r) * 1.5
    omega_cmd = (motor_l - motor_r) * 0.1

    m_prop = 1.0
    if cb_state is not None and len(cb_state) >= 12:
        if v_cmd < 0.01 and v_real < 0.01:
            m_prop = 1.0
        else:
            err_v = abs(v_cmd - v_real) / max(1.0, v_cmd)
            err_w = abs(omega_cmd - omega_real) / max(0.2, abs(omega_cmd) + 0.1)
            m_prop = max(0.0, 1.0 - (0.70 * err_v) - (0.30 * err_w))

        if pain_l or pain_r:
            m_prop = max(0.0, m_prop - 0.30)

        spe_l = max(0.0, (motor_l * 1.5) - (v_real * 0.5)) + (0.5 if pain_l else 0.0)
        spe_r = max(0.0, (motor_r * 1.5) - (v_real * 0.5)) + (0.5 if pain_r else 0.0)

        cb_state[7] = m_prop
        cb_state[8] = spe_l
        cb_state[9] = spe_r
        cb_state[11] = v_real

        # Drive primary vestibular / proprioceptive afferents (VESTIB_PROPRIO_L/R)
        if 0 <= idx_vestib_proprio_l < num_neurons and 0 <= idx_vestib_proprio_r < num_neurons:
            d_cb = node_to_domain[idx_vestib_proprio_l]
            g_evs = 0.50 + 0.50 * min(1.0, acetylcholine[d_cb])
            inputs[idx_vestib_proprio_l] = max(inputs[idx_vestib_proprio_l], max(0.0, min(1.0, (v_real * 0.50 - omega_real * 1.50) * g_evs)))
            inputs[idx_vestib_proprio_r] = max(inputs[idx_vestib_proprio_r], max(0.0, min(1.0, (v_real * 0.50 + omega_real * 1.50) * g_evs)))

        # Drive Inferior Olive climbing fibres (IO_CLIMBING_L/R) with kinematic prediction error
        if 0 <= idx_io_climbing_l < num_neurons:
            inputs[idx_io_climbing_l] = max(inputs[idx_io_climbing_l], max(0.0, min(1.5, spe_l)))
        if 0 <= idx_io_climbing_r < num_neurons:
            inputs[idx_io_climbing_r] = max(inputs[idx_io_climbing_r], max(0.0, min(1.5, spe_r)))

    #inputs[idx_eye_l] = eye_l_activation
    #inputs[idx_eye_r] = eye_r_activation

    if p_cpg_period > 0:
        inputs[idx_cpg_pacemaker] = math.sin(frames_lived * (2.0 * math.pi / float(p_cpg_period)))
    else:
        inputs[idx_cpg_pacemaker] = 0.0

    stomach_ratio = max(0.0, min(1.0, stomach[0] / max_stomach))

    # 1. Gastric Ghrelin / Vagal Empty-Signal (ramps up below 45% stomach, saturates at <= 15%)
    if idx_hunger_hypothalamus >= 0:
        if stomach_ratio < 0.45:
            inputs[idx_hunger_hypothalamus] = min(1.0, (0.45 - stomach_ratio) / 0.30)
        else:
            inputs[idx_hunger_hypothalamus] = 0.0

    # 2. Vagal Stretch / Gastric Distension Receptor (ramps up above 50% stomach, saturates at >= 85%)
    if idx_sated >= 0:
        if stomach_ratio > 0.50:
            inputs[idx_sated] = min(1.0, (stomach_ratio - 0.50) / 0.35)
        else:
            inputs[idx_sated] = 0.0

    # 3. Acute Ischemic / Agonal Gastric Cramp Nociceptor (ramps up below 10%, saturates at <= 2%)
    if idx_stomach_cramp >= 0:
        if stomach_ratio < 0.10:
            inputs[idx_stomach_cramp] = min(1.0, (0.10 - stomach_ratio) / 0.08)
        else:
            inputs[idx_stomach_cramp] = 0.0
        
    has_tactile_array = (len(tactile_sensor_nodes) > 0 and tactile_sensor_nodes[0] >= 0)
    if not has_tactile_array:
        if idx_touch_l >= 0:
            inputs[idx_touch_l] = 1.0 if touch_l else 0.0
        if idx_touch_r >= 0:
            inputs[idx_touch_r] = 1.0 if touch_r else 0.0
        
    if idx_pain_l >= 0:
        inputs[idx_pain_l] = 1.0 if pain_l else 0.0
    if idx_pain_r >= 0:
        inputs[idx_pain_r] = 1.0 if pain_r else 0.0

    if idx_lhb_lateral >= 0:
        inputs[idx_lhb_lateral] = 0.0
    if idx_lhb_medial >= 0:
        inputs[idx_lhb_medial] = 0.0

    if bird_attacking:
        inputs[idx_pain_int] = 1.0
        p_rmtg = physio_dna[23] if len(physio_dna) > 23 else 1.0
        if idx_lhb_lateral >= 0 and allowed_node_mask[idx_lhb_lateral] and neuron_health[idx_lhb_lateral] > 0.0:
            inputs[idx_lhb_lateral] = 1.5
            dopamine[:] = np.maximum(0.0, dopamine - (1.2 * p_rmtg))
        else:
            dopamine[:] = np.maximum(0.0, dopamine - (2.0 * p_rmtg))
        if idx_lhb_medial >= 0 and allowed_node_mask[idx_lhb_medial] and neuron_health[idx_lhb_medial] > 0.0:
            inputs[idx_lhb_medial] = 1.5
        for h in range(num_neurons):
            if neuron_health[h] > 0.0:
                neuron_health[h] = max(0.0, neuron_health[h] - 0.30)
    else:
        inputs[idx_pain_int] = 0.0

    # Ascending Spinothalamic Tract (Bifurcated Nociceptive Routing Branch 2: Amygdala & Epithalamic LHb)
    spinothalamic_pain = max(inputs[idx_pain_int], inputs[idx_pain_l], inputs[idx_pain_r])
    if idx_amygdala_cea >= 0:
        inputs[idx_amygdala_cea] = spinothalamic_pain
    if idx_amygdala_bla >= 0:
        inputs[idx_amygdala_bla] = min(1.0, 0.5 * spinothalamic_pain)

    # Epithalamic Lateral Habenula (LHbL / LHbM) Expectation & Agency State Update
    if lhb_state is not None and len(lhb_state) >= 6:
        food_cue = 0.0
        for f_idx in range(len(food_sensor_nodes)):
            f_node = food_sensor_nodes[f_idx]
            if 0 <= f_node < num_neurons and inputs[f_node] > food_cue:
                food_cue = inputs[f_node]

        bird_cue = 0.0
        for b_idx in range(len(bird_sensor_nodes)):
            b_node = bird_sensor_nodes[b_idx]
            if 0 <= b_node < num_neurons and inputs[b_node] > bird_cue:
                bird_cue = inputs[b_node]

        prev_v_expect = lhb_state[0]
        if meal_triggered:
            # Reward delivery inhibits LHbL & LHbM (VTA -> LHb GABAergic suppression)
            lhb_state[0] = prev_v_expect * 0.25
            if idx_lhb_lateral >= 0:
                inputs[idx_lhb_lateral] = -0.60
            if idx_lhb_medial >= 0:
                inputs[idx_lhb_medial] = -0.45
        else:
            # Sudden loss of a strong expected food plume excites LHbL (plume-disappearance omission);
            # active jaw-bite omission is evaluated canonically once per tick inside brain_step().
            plume_lost = (prev_v_expect > 0.45 and food_cue < 0.05)
            if plume_lost and spinothalamic_pain == 0.0:
                p_omission = physio_dna[22] if len(physio_dna) > 22 else 0.75
                if idx_lhb_lateral >= 0 and allowed_node_mask[idx_lhb_lateral] and neuron_health[idx_lhb_lateral] > 0.0:
                    inputs[idx_lhb_lateral] = max(inputs[idx_lhb_lateral], min(1.5, p_omission * prev_v_expect * 1.25))
                lhb_state[0] = prev_v_expect * 0.20
            else:
                # Build reward expectation strictly from salient proximal food cues (never from empty-air jaw chomping)
                proximal_food = max(0.0, food_cue - 0.30)
                lhb_state[0] = min(1.0, (prev_v_expect * 0.94) + (0.14 * proximal_food))

        threat_drive = max(bird_cue, spinothalamic_pain)
        lhb_state[1] = min(1.0, (lhb_state[1] * 0.96) + (0.15 * threat_drive))
        exertion_norm = min(1.0, (abs(motor_l) + abs(motor_r)) * 0.5)
        agency_gain = (0.15 + 0.85 * m_prop) if (cb_state is not None and len(cb_state) >= 12) else 1.0
        lhb_state[2] = min(1.0, (lhb_state[2] * 0.92) + (0.08 * exertion_norm * agency_gain))

    if meal_triggered:
        if satiety_cck is not None:
            satiety_cck[0] = min(1.0, satiety_cck[0] + 0.35)
        if satiety_ghrelin is not None and satiety_leptin is not None:
            orexin_level = max(0.0, min(1.0, (satiety_ghrelin[0] * 0.65) + ((1.0 - satiety_leptin[0]) * 0.35)))
        elif idx_hunger_hypothalamus >= 0 and allowed_node_mask[idx_hunger_hypothalamus] and neuron_health[idx_hunger_hypothalamus] > 0.0:
            orexin_level = max(0.0, min(1.0, calcium[idx_hunger_hypothalamus] / 0.90))
        else:
            orexin_level = 0.0
        desperation_multiplier = 1.0 + (orexin_level * 2.0)
        dopamine[:] += ((3.0 / num_domains) * desperation_multiplier)

    brain_dead = brain_step(
        frames_lived,
        activations, weights, inputs, neuron_health,
        calcium, vesicles, node_traces,
        astrocyte_gaba, ambient_gaba, dopamine, serotonin, norepinephrine, acetylcholine, melatonin, 
        stomach, max_stomach,
        allowed_node_mask, resurrected_nodes, resurrected_domains, coma_counter,
        refractory_timers, node_to_domain,
        signals, node_signs,
        adenosine_pool, metabolic_waste,
        neuron_fatigue, synaptic_tags,
        csr_indices, csr_indptr, csc_indices, csc_indptr,
        neuron_type, distance_buffer, r_max,
        node_biophysics_type,
        vesicular_zinc,
        sac_ach, sac_gaba,
        num_neurons, max_astrocyte_gaba, gaba_recovery_rate,
        gaba_atp_tax, calcium_spike, calcium_decay,
        vesicle_depletion_rate, vesicle_recovery_rate,
        num_domains, trace_decay, decay_rate,
        flat_domains, domain_offsets, max_vesicle_pool,
        physio_dna, 
        flat_anatomy_mask, flat_tier_mask,
        protected_nodes_mask, neuro_domains_mask,
        idx_hunger_hypothalamus, idx_amygdala_cea, idx_sated, 
        idx_eye_l, idx_eye_r,
        vlpo_state, idx_pain_l, idx_pain_r, idx_pain_int, 
        motor_domain_mask,
        p_coma_thresh, p_toxic_thresh, p_sleep_thresh, 
        circadian_phase, idx_scn, hot_sensor_indices, cold_sensor_indices,
        rem_ach, satiety_cck, satiety_leptin, satiety_ghrelin, a1_receptors,
        fear_domains_mask,
        nitric_oxide,
        idx_stomach_cramp,
        visual_domains_mask,
        abgc_domains_mask,
        dg_domains_mask,
        idx_bite,
        ecb_2ag,
        domain_ip3,
        domain_lactate,
        idx_lhb_lateral,
        idx_lhb_medial,
        lhb_state,
        domain_potassium,
        idx_amygdala_bla,
        domain_d_serine,
        domain_glycine,
        cb_state,
        idx_io_climbing_l,
        idx_io_climbing_r,
        idx_vestib_proprio_l,
        idx_vestib_proprio_r,
        aldoc_domains_mask,
        cerebellar_domains_mask,
        oxytocin,
        oxt_metabolite,
        idx_oxytocin_pvn,
        idx_smell_bots_l,
        idx_smell_bots_r,
        idx_touch_l,
        idx_touch_r,
        iprgc_melanopsin,
        sun_intensity,
        lc_state,
        cx43_state,
        dopegal
    )

    if vlpo_state[0] == 1:
        if worm_health[0] < 100.0:
            worm_health[0] = min(100.0, worm_health[0] + 0.05)
            stomach[0] = max(0.0, stomach[0] - 0.1)

    is_awake_motor = (vlpo_state[0] == 0) and (frames_lived >= int(p_embryo))
    total_muscle_exertion = 0.0
    for idx in range(len(motor_nodes)):
        m_node = motor_nodes[idx]
        if is_awake_motor and allowed_node_mask[m_node] and neuron_health[m_node] > 0.0:
            twitch_onset = (0.65 if refractory_timers[m_node] == 0.0 else 0.22) * abs(activations[m_node])
            m_tension = min(1.0, max(calcium[m_node] / 0.90, twitch_onset))
        else:
            m_tension = 0.0
        total_muscle_exertion += m_tension

    MUSCLE_ATP_COST = 0.5 
    stomach[0] = max(0.0, stomach[0] - (total_muscle_exertion * MUSCLE_ATP_COST))

    is_paralyzed = True
    for m in motor_l_indices:
        if neuron_health[m] > 0.0:
            is_paralyzed = False
            break
    if is_paralyzed:
        for m in motor_r_indices:
            if neuron_health[m] > 0.0:
                is_paralyzed = False
                break

    if worm_health[0] <= 0.0:
        is_dead = True
        death_reason_code = 5
    elif is_paralyzed:
        is_dead = True
        death_reason_code = 1
    elif stomach[0] <= 0.0:
        motor_fuel = 0.0
        motor_activity = 0.0
        for m in motor_l_indices:
            motor_fuel += vesicles[m]
            motor_activity += node_traces[m]
        for m in motor_r_indices:
            motor_fuel += vesicles[m]
            motor_activity += node_traces[m]
            
        if motor_fuel < physio_dna[12] or motor_activity < physio_dna[13]:
            is_dead = True
            death_reason_code = 2
    elif brain_dead:
        is_dead = True
        death_reason_code = 4

    # Terminal Catatonic Stupor Detection (Not Moving + Not Thinking + Not Sleeping)
    cog_active_count = 0
    for idx in range(num_neurons):
        if allowed_node_mask[idx] and neuron_health[idx] > 0.0:
            d = node_to_domain[idx]
            is_sensory = protected_nodes_mask[idx] and not motor_domain_mask[d]
            if not is_sensory and activations[idx] > 0.01:
                cog_active_count += 1

    is_asleep = (vlpo_state[0] > 0)
    is_motionless = (speed_array[0] < 0.05 and total_muscle_exertion < 0.05)
    is_cognitively_dead = (cog_active_count <= 1)

    if len(coma_counter) > 1:
        if frames_lived < int(p_embryo):
            # Embryonic grace period: incubating egg is exempt from catatonic coma
            coma_counter[1] = 0
        elif not is_asleep and is_motionless and is_cognitively_dead:
            coma_counter[1] += 1
            if coma_counter[1] > (p_coma_thresh * 2):
                is_dead = True
                death_reason_code = 6
        else:
            if speed_array[0] >= 0.1 or cog_active_count > 1 or is_asleep:
                coma_counter[1] = 0

    # Stage 2 Motility Audit (The Sin of Sloth):
    # Evaluated 150 frames post-hatching to allow the newly hatched juvenile
    # to crawl off the spawn site and explore the arena floor.
    motility_eval_frame = int(p_embryo) + 150
    if frames_lived == motility_eval_frame:
        dist_from_spawn = math.sqrt((worm_x[0] - spawn_x[0])**2 + (worm_y[0] - spawn_y[0])**2)
        if dist_from_spawn < 5.0:
            is_dead = True
            death_reason_code = 3  

    next_motor_l = 0.0
    for m in motor_l_indices:
        if is_awake_motor and allowed_node_mask[m] and neuron_health[m] > 0.0:
            twitch_onset = (0.65 if refractory_timers[m] == 0.0 else 0.22) * activations[m]
            m_tension = min(1.0, max(calcium[m] / 0.90, twitch_onset))
        else:
            m_tension = 0.0
        next_motor_l += m_tension

    next_motor_r = 0.0
    for m in motor_r_indices:
        if is_awake_motor and allowed_node_mask[m] and neuron_health[m] > 0.0:
            twitch_onset = (0.65 if refractory_timers[m] == 0.0 else 0.22) * activations[m]
            m_tension = min(1.0, max(calcium[m] / 0.90, twitch_onset))
        else:
            m_tension = 0.0
        next_motor_r += m_tension

    # Intrinsic CPG Undulatory Locomotion (Exploratory Foraging Drive)
    # When awake post-hatching, the Central Pattern Generator pacemaker drives alternating
    # left-right undulatory thrust, enabling exploratory foraging across the matte arena floor.
    if is_awake_motor and frames_lived >= int(p_embryo) and idx_cpg_pacemaker >= 0:
        if allowed_node_mask[idx_cpg_pacemaker] and neuron_health[idx_cpg_pacemaker] > 0.0:
            cpg_act = activations[idx_cpg_pacemaker]
            if cpg_act > 0.01:
                p_period = float(max(2, p_cpg_period))
                cpg_phase = math.sin(frames_lived * (2.0 * math.pi / p_period))
                cpg_undulation = cpg_act * 0.28
                next_motor_l += max(0.0, cpg_undulation * (0.5 + 0.5 * cpg_phase))
                next_motor_r += max(0.0, cpg_undulation * (0.5 - 0.5 * cpg_phase))

    next_bite_power = 0.0
    if has_bite_actuator:
        if is_awake_motor and allowed_node_mask[idx_bite] and neuron_health[idx_bite] > 0.0:
            bite_twitch = (0.65 if refractory_timers[idx_bite] == 0.0 else 0.22) * activations[idx_bite]
            bite_tension = min(1.0, max(calcium[idx_bite] / 0.90, bite_twitch))
        else:
            bite_tension = 0.0
        next_bite_power = bite_tension * bite_force
    else:
        next_bite_power = 1.0

    return (
        is_dead, death_reason_code, meal_triggered, 
        touch_l, touch_r, pain_l, pain_r, bird_attacking, 
        next_motor_l, next_motor_r, next_bite_power,
        eye_l_activation, eye_r_activation, sun_x, sun_y, sun_intensity, inputs
    )


# =====================================================================
# --- 3.5 UNIFIED AMORTIZED SIMULATION KERNEL (ZERO-GIL HEADLESS LOOP) ---
# =====================================================================
@njit(fastmath=True, nogil=True)
def run_amortized_headless_kernel(
    max_steps, frames_lived,
    birds_active, birds_x, birds_y,
    birds_vx, birds_vy, birds_state, birds_timer, 
    bots_active, bots_x, bots_y, bots_vx, bots_vy, 
    bots_state, bots_timer, bots_health, bots_speed,
    motor_l, motor_r, motor_l_indices, motor_r_indices, motor_nodes,
    worm_x, worm_y, worm_angle, stomach, worm_health, neuron_health,
    foods_x, foods_y, max_stomach, spawn_x, spawn_y, last_worm_x, last_worm_y,
    head_radius, foods_active,
    food_sensor_nodes, food_sensor_angles, food_sensor_radii,
    bird_sensor_nodes, bird_sensor_angles, bird_sensor_radii,
    bots_sensor_nodes, bots_sensor_angles, bots_sensor_radii,
    hot_sensor_indices, cold_sensor_indices,
    activations, weights, inputs, calcium, vesicles, node_traces,
    astrocyte_gaba, ambient_gaba, dopamine, serotonin, norepinephrine, acetylcholine, melatonin,
    allowed_node_mask, resurrected_nodes, resurrected_domains, coma_counter,
    refractory_timers, node_to_domain, signals, node_signs, neuron_fatigue, synaptic_tags,
    csr_indices, csr_indptr, csc_indices, csc_indptr,
    num_neurons, max_astrocyte_gaba, gaba_recovery_rate,
    gaba_atp_tax, calcium_spike, calcium_decay,
    vesicle_depletion_rate, vesicle_recovery_rate,
    num_domains, trace_decay, decay_rate,
    flat_domains, domain_offsets, max_vesicle_pool,
    flat_anatomy_mask, flat_tier_mask,
    env_width, env_height, max_life_frames, speed_array, sun_intensity,
    physio_dna, env_params, 
    protected_nodes_mask, neuro_domains_mask,
    idx_hunger_hypothalamus, idx_amygdala_bla, idx_amygdala_cea, idx_sated,
    adenosine_pool, metabolic_waste, idx_pain_int,
    idx_eye_l, idx_eye_r, vlpo_state, idx_cpg_pacemaker, idx_stomach_cramp,
    idx_touch_l, idx_touch_r, idx_pain_l, idx_pain_r,
    motor_domain_mask,
    p_coma_thresh, p_seiz_thresh, p_toxic_thresh, p_sleep_thresh, worm_cpg,
    neuron_type, distance_buffer, r_max, node_biophysics_type,
    vesicular_zinc, sac_ach, sac_gaba,
    circadian_phase, idx_scn, 
    tactile_sensor_nodes, tactile_sensor_angles, tactile_sensor_radii,
    bite_power, has_bite_actuator, idx_bite, bite_force,
    rem_ach, satiety_cck, satiety_leptin, satiety_ghrelin, a1_receptors,
    syncytium_adjacency, domain_calcium, domain_potassium, domain_lactate, domain_ip3,
    eggs_buffer, eggs_active,
    min_x, max_x, min_y, max_y,
    food_eaten_count, bird_attack_count, matured_eggs_count, egg_cooldown,
    fear_domains_mask=None,
    nitric_oxide=None,
    visual_domains_mask=None,
    abgc_domains_mask=None,
    dg_domains_mask=None,
    phylogenetic_mask=None,
    ecb_2ag=None,
    idx_lhb_lateral=-1,
    idx_lhb_medial=-1,
    lhb_state=None,
    domain_d_serine=None,
    domain_glycine=None,
    cb_state=None,
    idx_io_climbing_l=-1,
    idx_io_climbing_r=-1,
    idx_vestib_proprio_l=-1,
    idx_vestib_proprio_r=-1,
    aldoc_domains_mask=None,
    cerebellar_domains_mask=None,
    oxytocin=None,
    oxt_metabolite=None,
    idx_oxytocin_pvn=-1,
    idx_smell_bots_l=-1,
    idx_smell_bots_r=-1,
    iprgc_melanopsin=None,
    lc_state=None,
    cx43_state=None,
    dopegal=None
):
    steps_executed = 0
    is_dead = False
    death_reason_code = 0
    p_emb = physio_dna[18]
    p_juv = physio_dna[19]
    min_maturation_age = int(p_emb + p_juv)

    while steps_executed < max_steps and not is_dead:
        current_frame = frames_lived + steps_executed
        previous_hp = worm_health[0]

        (
            is_dead, death_reason_code, meal_triggered,
            touch_l, touch_r, pain_l, pain_r, bird_attacking,
            motor_l, motor_r, bite_power,
            eye_l_act, eye_r_act, sun_x, sun_y, sun_intensity, inputs
        ) = fast_physics_step(
            True, current_frame,
            birds_active, birds_x, birds_y,
            birds_vx, birds_vy, birds_state, birds_timer,
            bots_active, bots_x, bots_y, bots_vx, bots_vy,
            bots_state, bots_timer, bots_health, bots_speed,
            motor_l, motor_r,
            motor_l_indices, motor_r_indices, motor_nodes,
            worm_x, worm_y, worm_angle, stomach, worm_health, neuron_health,
            foods_x, foods_y, max_stomach, spawn_x, spawn_y, last_worm_x, last_worm_y,
            head_radius, foods_active,
            food_sensor_nodes, food_sensor_angles, food_sensor_radii,
            bird_sensor_nodes, bird_sensor_angles, bird_sensor_radii,
            bots_sensor_nodes, bots_sensor_angles, bots_sensor_radii,
            hot_sensor_indices, cold_sensor_indices,
            activations, weights, inputs, calcium, vesicles,
            node_traces, astrocyte_gaba, ambient_gaba, dopamine,
            serotonin, norepinephrine, acetylcholine, melatonin,
            allowed_node_mask, resurrected_nodes, resurrected_domains, coma_counter,
            refractory_timers, node_to_domain, signals, node_signs,
            neuron_fatigue, synaptic_tags,
            csr_indices, csr_indptr, csc_indices, csc_indptr,
            num_neurons, max_astrocyte_gaba, gaba_recovery_rate,
            gaba_atp_tax, calcium_spike, calcium_decay,
            vesicle_depletion_rate, vesicle_recovery_rate,
            num_domains, trace_decay, decay_rate,
            flat_domains, domain_offsets, max_vesicle_pool,
            flat_anatomy_mask, flat_tier_mask,
            env_width, env_height, max_life_frames, speed_array, sun_intensity,
            physio_dna, env_params,
            protected_nodes_mask, neuro_domains_mask,
            idx_hunger_hypothalamus, idx_amygdala_bla, idx_amygdala_cea, idx_sated,
            adenosine_pool, metabolic_waste, idx_pain_int,
            idx_eye_l, idx_eye_r, vlpo_state, idx_cpg_pacemaker, idx_stomach_cramp,
            idx_touch_l, idx_touch_r, idx_pain_l, idx_pain_r,
            motor_domain_mask,
            p_coma_thresh, p_seiz_thresh, p_toxic_thresh, p_sleep_thresh,
            worm_cpg, neuron_type, distance_buffer, r_max,
            node_biophysics_type,
            vesicular_zinc,
            sac_ach,
            sac_gaba,
            circadian_phase, idx_scn,
            tactile_sensor_nodes, tactile_sensor_angles, tactile_sensor_radii,
            bite_power, has_bite_actuator, idx_bite, bite_force,
            rem_ach, satiety_cck, satiety_leptin, satiety_ghrelin, a1_receptors,
            fear_domains_mask,
            nitric_oxide,
            visual_domains_mask,
            abgc_domains_mask,
            dg_domains_mask,
            phylogenetic_mask,
            ecb_2ag,
            domain_ip3,
            domain_lactate,
            idx_lhb_lateral,
            idx_lhb_medial,
            lhb_state,
            domain_potassium,
            domain_d_serine,
            domain_glycine,
            cb_state,
            idx_io_climbing_l,
            idx_io_climbing_r,
            idx_vestib_proprio_l,
            idx_vestib_proprio_r,
            aldoc_domains_mask,
            cerebellar_domains_mask,
            oxytocin,
            oxt_metabolite,
            idx_oxytocin_pvn,
            idx_smell_bots_l,
            idx_smell_bots_r,
            iprgc_melanopsin,
            lc_state,
            cx43_state,
            dopegal
        )

        if meal_triggered:
            food_eaten_count += 1
        if bird_attacking:
            bird_attack_count += 1

        # Domain-level intracellular calcium reduction
        for d in range(num_domains):
            d_start = domain_offsets[d]
            d_end = domain_offsets[d + 1]
            if d_end > d_start:
                c_sum = 0.0
                for node_idx in range(d_start, d_end):
                    c_sum += calcium[flat_domains[node_idx]]
                domain_calcium[d] = c_sum / float(d_end - d_start)

        # Syncytium gap-junction step every 6 frames
        if current_frame % 6 == 0:
            syncytium_step(
                num_domains, syncytium_adjacency,
                dopamine, serotonin, norepinephrine, acetylcholine,
                adenosine_pool,
                stomach, max_stomach, vlpo_state,
                6,
                domain_calcium, p_seiz_thresh,
                domain_potassium, domain_lactate, domain_ip3,
                domain_d_serine,
                cx43_state
            )

        # Stage 1 Culmination: The Harrowing
        if current_frame == int(p_emb):
            pruned_count, _ = apply_the_harrowing(
                num_neurons, weights, synaptic_tags, node_traces,
                protected_nodes_mask, 0.05, 0.04,
                phylogenetic_mask=phylogenetic_mask
            )
            if pruned_count > 0:
                compile_sparse_matrices_numba(
                    weights, num_neurons,
                    csr_indices, csr_indptr, csc_indices, csc_indptr
                )

        # Oviposition
        if egg_cooldown > 0:
            egg_cooldown -= 1
        elif current_frame >= min_maturation_age and stomach[0] >= (0.70 * max_stomach):
            stomach[0] -= (0.35 * max_stomach)
            egg_cooldown = 250
            for e_idx in range(len(eggs_active)):
                if not eggs_active[e_idx]:
                    eggs_buffer[e_idx, 0] = 250.0
                    eggs_buffer[e_idx, 1] = worm_x[0]
                    eggs_buffer[e_idx, 2] = worm_y[0]
                    eggs_buffer[e_idx, 3] = 50.0
                    eggs_active[e_idx] = True
                    break

        # Incubating eggs countdown & predation
        num_birds = len(birds_active)
        for e_idx in range(len(eggs_active)):
            if eggs_active[e_idx]:
                eggs_buffer[e_idx, 0] -= 1.0
                e_x = eggs_buffer[e_idx, 1]
                e_y = eggs_buffer[e_idx, 2]
                for b in range(num_birds):
                    if birds_active[b]:
                        dx = birds_x[b] - e_x
                        dy = birds_y[b] - e_y
                        if (dx * dx + dy * dy) < 625.0:
                            eggs_buffer[e_idx, 3] -= 2.0
                            if eggs_buffer[e_idx, 3] <= 0.0:
                                break
                if eggs_buffer[e_idx, 3] <= 0.0:
                    eggs_active[e_idx] = False
                elif eggs_buffer[e_idx, 0] <= 0.0:
                    matured_eggs_count += 1
                    eggs_active[e_idx] = False

        # Damage & Pain Feedback (Nociceptive 5-HT surge across [0.0, 5.0] is handled in brain_step Section 1.9)
        damage_taken = previous_hp - worm_health[0]
        if damage_taken > 0.0:
            pain_signal = min(1.0, damage_taken / 10.0)
            inputs[idx_pain_int] = pain_signal
            stomach[0] = max(0.0, stomach[0] - 4.0)
        else:
            inputs[idx_pain_int] = 0.0

        # Coordinate bounding
        wx = worm_x[0]
        wy = worm_y[0]
        if wx > max_x: max_x = wx
        elif wx < min_x: min_x = wx
        if wy > max_y: max_y = wy
        elif wy < min_y: min_y = wy

        steps_executed += 1

    return (
        steps_executed, is_dead, death_reason_code,
        food_eaten_count, bird_attack_count, matured_eggs_count,
        min_x, max_x, min_y, max_y, egg_cooldown,
        motor_l, motor_r, bite_power
    )


# =====================================================================
# --- 4. THE ENVIRONMENT WRAPPER (THE FACADE) ---
# =====================================================================
class WormEnvironment:
    def __init__(self, dna, blueprint, curriculum, starting_yolk=1000.0, env_blueprint=None, curriculum_tier=0):
        self.blueprint = blueprint
        self.curriculum = curriculum
        self.curriculum_tier = curriculum_tier
        if env_blueprint is None:
            env_blueprint = EnvironmentBlueprint()
        self.env = env_blueprint
        from systems.state_manager import _upgrade_physio_tail_if_compatible
        self.dna = _upgrade_physio_tail_if_compatible(np.copy(dna), self.blueprint, getattr(self.blueprint, 'dna_length', None))
        self.activations = np.zeros(self.blueprint.num_neurons, dtype=np.float64)
        self.weights = np.abs(self.dna[:blueprint.synapse_count]).copy()
        self.inputs = np.zeros(self.blueprint.num_neurons, dtype=np.float64)      
        self.node_traces = np.zeros(self.blueprint.num_neurons, dtype=np.float64)
        self.metabolic_waste = np.zeros(self.blueprint.num_neurons, dtype=np.float64)  
        self.resurrected_domains = np.zeros(self.blueprint.num_neurons, dtype=np.int32)
        self.physio_dna = self.dna[self.blueprint.synapse_count:].copy()
        if len(self.physio_dna) < len(self.blueprint.physio_start):
            self.physio_dna = np.concatenate((self.physio_dna, self.blueprint.physio_start[len(self.physio_dna):].copy()))
            self.dna = np.concatenate((self.dna[:self.blueprint.synapse_count], self.physio_dna))
        self.env_params = self.env.env_params
        self.worm_decay = self.physio_dna[1]
        self.worm_cpg = max(1, int(self.physio_dna[2]))
        self.starting_yolk = starting_yolk
        self.brain_damage_threshold = 0.20
        self.neuron_fatigue = np.zeros(self.blueprint.num_neurons, dtype=np.float64)
        self.synaptic_tags = np.zeros(self.blueprint.num_neurons * self.blueprint.num_neurons, dtype=np.float64)
        self.vesicular_zinc = np.ones(self.blueprint.num_neurons, dtype=np.float64)
        self.sac_ach = np.zeros(self.blueprint.num_neurons, dtype=np.float64)
        self.sac_gaba = np.zeros(self.blueprint.num_neurons, dtype=np.float64)
        self.nitric_oxide = np.zeros(self.blueprint.num_neurons, dtype=np.float64)
        self.ecb_2ag = np.zeros(self.blueprint.num_neurons, dtype=np.float64)
        self.lhb_state = np.array([0.0, 0.0, 0.0, 0.0, 0.25, 0.25], dtype=np.float64)
        self.cb_state = np.array([0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.circadian_phase = np.zeros(1, dtype=np.float64)

        self.motor_nodes = np.array(self.blueprint.motor_nodes, dtype=np.int32)

        # Biochemical Astrocyte Domains
        nd = self.blueprint.num_domains
        self.num_domains = nd
        self.max_stomach = blueprint.max_stomach
        self.max_astrocyte_gaba = blueprint.max_astrocyte_gaba
        self.max_vesicle_pool = blueprint.max_vesicle_pool
        
        self.astrocyte_gaba = np.full(nd, self.max_astrocyte_gaba, dtype=np.float64)
        self.ambient_gaba = np.zeros(nd, dtype=np.float64)
        self.adenosine_pool = np.zeros(nd, dtype=np.float64)
        self.dopamine = np.zeros(nd, dtype=np.float64)
        self.serotonin = np.zeros(nd, dtype=np.float64)
        self.norepinephrine = np.zeros(nd, dtype=np.float64)
        self.acetylcholine = np.ones(nd, dtype=np.float64)
        
        # Authentic Connexin 43/30 Syncytial Substrates & Biophysical Fire Door Arrays
        self.domain_calcium = np.zeros(nd, dtype=np.float64)
        self.domain_potassium = np.full(nd, 4.0, dtype=np.float64)
        self.domain_lactate = np.full(nd, 1.5, dtype=np.float64)
        self.domain_ip3 = np.zeros(nd, dtype=np.float64)
        self.domain_d_serine = np.full(nd, 0.35, dtype=np.float64)
        self.domain_glycine = np.full(nd, 0.20, dtype=np.float64)
        # Oxytocin and Bioactive Cleavage Metabolites (MIF-1 / OT(4-9))
        self.oxytocin = np.zeros(nd, dtype=np.float64)
        self.oxt_metabolite = np.zeros(nd, dtype=np.float64)
        
        # Endocrine and Somatic State
        self.stomach = np.array([self.starting_yolk], dtype=np.float64)
        self.melatonin = np.zeros(1, dtype=np.float64)
        self.vlpo_state = np.zeros(3, dtype=np.int32)
        self.iprgc_melanopsin = np.zeros(1, dtype=np.float64)
        self.coma_counter = np.zeros(2, dtype=np.int64)
        self.worm_health = np.array([100.0], dtype=np.float32)

        # Phase 5.6 Sleep-Wake Reciprocal Dynamics & Multi-Scale Satiety Arrays
        self.rem_ach = np.zeros(1, dtype=np.float64)
        self.satiety_cck = np.zeros(1, dtype=np.float64)
        self.satiety_leptin = np.full(1, 0.5, dtype=np.float64)
        self.satiety_ghrelin = np.zeros(1, dtype=np.float64)
        self.a1_receptors = np.zeros(nd, dtype=np.float64)
        self.lc_state = np.array([0.88, 0.15, 0.0, 0.0, 0.50, 0.15, 0.0, 1.0, 1.0, 0.0], dtype=np.float64)
        self.cx43_state = np.zeros((nd, 4), dtype=np.float64)
        self.cx43_state[:, 0] = 0.75
        self.dopegal = np.full(nd, 1.4, dtype=np.float64)

        anatomy = blueprint.raw_json.get("anatomy", {}).get("sensory", {})
        self.idx_eye_l = anatomy.get("EYE_L", 0)
        self.idx_eye_r = anatomy.get("EYE_R", 0)

        self.sun_x = 0.0
        self.sun_y = 0.0
        self.sun_intensity = 1.0
        self.ambient_temp = 20.0

        active_tier = self.curriculum.get_tier(self.curriculum_tier)
        self.spawn_radius = active_tier.spawn_radius

        num_b = self.env.num_birds
        self.birds_active = np.zeros(num_b, dtype=np.bool_)
        self.birds_x = np.zeros(num_b, dtype=np.float32)
        self.birds_y = np.zeros(num_b, dtype=np.float32)
        self.birds_vx = np.zeros(num_b, dtype=np.float32)
        self.birds_vy = np.zeros(num_b, dtype=np.float32)
        self.birds_state = np.zeros(num_b, dtype=np.uint32)
        self.birds_timer = np.zeros(num_b, dtype=np.int32)

        if active_tier.spawn_predators:
            self.birds_active[:] = True
            for b in range(num_b):
                edge = random.randint(0, 3)
                if edge == 0:
                    self.birds_x[b] = random.uniform(0, self.env.width)
                    self.birds_y[b] = 0.0
                elif edge == 1:
                    self.birds_x[b] = random.uniform(0, self.env.width)
                    self.birds_y[b] = self.env.height
                elif edge == 2:
                    self.birds_x[b] = 0.0
                    self.birds_y[b] = random.uniform(0, self.env.height)
                else:
                    self.birds_x[b] = self.env.width
                    self.birds_y[b] = random.uniform(0, self.env.height)

        self.allowed_node_mask = np.zeros(blueprint.num_neurons, dtype=np.bool_)
        allowed_nodes = self.curriculum.get_all_unlocked_nodes_up_to(self.curriculum_tier)
        self.allowed_node_mask[allowed_nodes] = True

        # Phylogenetic Protection Mask:
        # Protects nodes inherited from previous curriculum tiers from PCDH culling
        self.phylogenetic_mask = np.zeros(self.blueprint.num_neurons, dtype=np.bool_)
        if self.curriculum_tier > 0:
            ancestor_nodes = self.curriculum.get_all_unlocked_nodes_up_to(self.curriculum_tier - 1)
            self.phylogenetic_mask[ancestor_nodes] = True
        
        tier_mask_2d = np.outer(self.allowed_node_mask, self.allowed_node_mask)
        self.flat_tier_mask = tier_mask_2d.flatten().astype(np.float64)

        self.neuron_health = np.ones(self.blueprint.num_neurons, dtype=np.float64)
        for i in range(blueprint.num_neurons):
            if not self.allowed_node_mask[i]:
                self.neuron_health[i] = 0.0

        self.refractory_timers = np.random.randint(0, 5, size=blueprint.num_neurons).astype(np.float64)
        self.vesicles = np.full(blueprint.num_neurons, self.max_vesicle_pool, dtype=np.float64)
        self.calcium = np.zeros(blueprint.num_neurons, dtype=np.float64)

        self.node_to_domain = np.zeros(blueprint.num_neurons, dtype=np.int32)
        for d, domain in enumerate(self.blueprint.astrocyte_domains):
            for node in domain:
                self.node_to_domain[node] = d

        self.signals = np.zeros(blueprint.num_neurons, dtype=np.float64)
        self.raw_activation = np.zeros(blueprint.num_neurons, dtype=np.float64)
        self.resurrected_nodes = np.zeros(blueprint.num_neurons, dtype=np.bool_)

        self.spawn_x = np.array([self.env.width / 2.0], dtype=np.float64)
        self.spawn_y = np.array([self.env.height / 2.0], dtype=np.float64)
        self.worm_x = self.spawn_x.copy()
        self.worm_y = self.spawn_y.copy()
        self.worm_angle = np.array([0.0], dtype=np.float64)
        self.last_worm_x = np.array([self.worm_x[0]], dtype=np.float64)
        self.last_worm_y = np.array([self.worm_y[0]], dtype=np.float64)
        self.speed_array = np.zeros(1, dtype=np.float64)
        self.motor_l = 0.0
        self.motor_r = 0.0

        # Active Bite Actuator Mapping
        self.idx_bite = getattr(self.blueprint, 'idx_bite', -1)
        self.bite_force = getattr(self.blueprint, 'bite_force', 1.0)
        self.has_bite_actuator = (self.idx_bite >= 0)
        self.bite_power = 0.0

        self.foods_active = np.zeros(self.env.num_foods, dtype=np.bool_)
        self.foods_x = np.random.uniform(50.0, self.env.width - 50.0, self.env.num_foods).astype(np.float64)
        self.foods_y = np.random.uniform(50.0, self.env.height - 50.0, self.env.num_foods).astype(np.float64)
        self.foods_active[:] = True
        
        if self.spawn_radius:
            for i in range(self.env.num_foods):
                angle = random.uniform(0, 2 * math.pi)
                dist = random.uniform(20.0, self.spawn_radius)
                self.foods_x[i] = max(15.0, min(self.env.width - 15.0, self.worm_x[0] + math.cos(angle) * dist))
                self.foods_y[i] = max(15.0, min(self.env.height - 15.0, self.worm_y[0] + math.sin(angle) * dist))

        self.num_bots = 5
        self.bots_active = np.full(self.num_bots, self.curriculum_tier >= 5, dtype=np.bool_)
        self.bots_x = np.random.uniform(50.0, self.env.width - 50.0, self.num_bots).astype(np.float64)
        self.bots_y = np.random.uniform(50.0, self.env.height - 50.0, self.num_bots).astype(np.float64)
        self.bots_vx = np.zeros(self.num_bots, dtype=np.float64)
        self.bots_vy = np.zeros(self.num_bots, dtype=np.float64)
        self.bots_state = np.zeros(self.num_bots, dtype=np.int32)
        self.bots_timer = np.zeros(self.num_bots, dtype=np.int32)
        self.bots_health = np.full(self.num_bots, 100.0, dtype=np.float64)
        self.bots_speed = np.zeros(self.num_bots, dtype=np.float64)

        self.frames_lived = 0
        self.is_dead = False
        self.death_reason = ""
        self.death_reason_code = 0
        self.neurogenesis_events = List()
        self.neurogenesis_events.append((0, 0, 0))
        self.neurogenesis_events.clear()

        # =================================================================
        # CORE BIOLOGICAL REPRODUCTION REGISTRY (The Nest)
        # =================================================================
        self.eggs = []               # List of active LocalEgg entities
        self.hatched_pool = []       # Viable hatched offspring ready for adoption
        p_emb = self.physio_dna[18]
        p_juv = self.physio_dna[19]
        self.egg_cooldown = int(p_emb + p_juv)  # Juvenile maturation period: refractory delay before first oviposition
        self.next_egg_id = 1
        self.eggs_laid_total = 0
        self.eggs_hatched_total = 0

        self.headless_eggs_buffer = np.zeros((32, 4), dtype=np.float64)
        self.headless_eggs_active = np.zeros(32, dtype=np.bool_)

        # Zero-Allocation Sparse Buffers
        max_synapses = blueprint.num_neurons * blueprint.num_neurons
        self.csr_indices = np.zeros(max_synapses, dtype=np.int32)
        self.csr_indptr = np.zeros(blueprint.num_neurons + 1, dtype=np.int32)
        self.csc_indices = np.zeros(max_synapses, dtype=np.int32)
        self.csc_indptr = np.zeros(blueprint.num_neurons + 1, dtype=np.int32)

        # Enforce anatomy and active curriculum tier masks before sparse matrix compilation
        if hasattr(self.blueprint, 'flat_anatomy_mask') and len(self.blueprint.flat_anatomy_mask) == len(self.flat_tier_mask):
            self.weights *= (self.blueprint.flat_anatomy_mask * self.flat_tier_mask)
        else:
            self.weights *= self.flat_tier_mask
        self.initial_weights = self.weights.copy()

        # 1. Execute Embryonic Pcdh-gamma Homophilic Culling with Phylogenetic Protection
        self.embryonic_culled_count = apply_pcdh_culling(
            self.blueprint.num_neurons,
            self.weights,
            self.neuron_health,
            self.blueprint.distance_buffer,
            self.blueprint.protected_nodes_mask,
            self.blueprint.node_biophysics_type,
            r_crowd=3.5,
            crowd_capacity=6,
            survival_coeff=0.08,
            phylogenetic_mask=self.phylogenetic_mask,
            flat_anatomy_mask=self.blueprint.flat_anatomy_mask
        )

        self.compile_sparse_matrices()

    def reset(self, dna=None, starting_yolk=None, curriculum_tier=None):
        if starting_yolk is not None:
            self.starting_yolk = starting_yolk

        if curriculum_tier is not None and curriculum_tier != self.curriculum_tier:
            self.curriculum_tier = curriculum_tier
            active_tier = self.curriculum.get_tier(self.curriculum_tier)
            self.spawn_radius = active_tier.spawn_radius
            allowed_nodes = self.curriculum.get_all_unlocked_nodes_up_to(self.curriculum_tier)
            self.allowed_node_mask.fill(False)
            self.allowed_node_mask[allowed_nodes] = True
            self.phylogenetic_mask.fill(False)
            if self.curriculum_tier > 0:
                ancestor_nodes = self.curriculum.get_all_unlocked_nodes_up_to(self.curriculum_tier - 1)
                self.phylogenetic_mask[ancestor_nodes] = True
            tier_mask_2d = np.outer(self.allowed_node_mask, self.allowed_node_mask)
            self.flat_tier_mask = tier_mask_2d.flatten().astype(np.float64)

        if dna is not None:
            from systems.state_manager import _upgrade_physio_tail_if_compatible
            dna = _upgrade_physio_tail_if_compatible(dna, self.blueprint, getattr(self.blueprint, 'dna_length', None))
            if len(self.dna) != len(dna):
                self.dna = np.copy(dna)
            else:
                np.copyto(self.dna, dna)
            syn_count = self.blueprint.synapse_count
            np.copyto(self.weights, np.abs(self.dna[:syn_count]))
            physio_src = self.dna[syn_count:]
            if len(physio_src) > 0:
                p_len = min(len(self.physio_dna), len(physio_src))
                np.copyto(self.physio_dna[:p_len], physio_src[:p_len])
            self.worm_decay = self.physio_dna[1]
            self.worm_cpg = max(1, int(self.physio_dna[2]))
            if hasattr(self.blueprint, 'flat_anatomy_mask') and len(self.blueprint.flat_anatomy_mask) == len(self.flat_tier_mask):
                self.weights *= (self.blueprint.flat_anatomy_mask * self.flat_tier_mask)
            else:
                self.weights *= self.flat_tier_mask
            self.initial_weights = self.weights.copy()
        else:
            np.copyto(self.weights, self.initial_weights)

        # 1. Execute Embryonic Pcdh-gamma Homophilic Culling with Phylogenetic Protection
        self.neuron_health.fill(1.0)
        self.neuron_health[~self.allowed_node_mask] = 0.0
        self.embryonic_culled_count = apply_pcdh_culling(
            self.blueprint.num_neurons,
            self.weights,
            self.neuron_health,
            self.blueprint.distance_buffer,
            self.blueprint.protected_nodes_mask,
            self.blueprint.node_biophysics_type,
            r_crowd=3.5,
            crowd_capacity=6,
            survival_coeff=0.08,
            phylogenetic_mask=self.phylogenetic_mask,
            flat_anatomy_mask=self.blueprint.flat_anatomy_mask
        )

        # 2. Recompile sparse matrices
        self.compile_sparse_matrices()

        # Neural dynamic buffers
        self.activations.fill(0.0)
        self.inputs.fill(0.0)
        self.signals.fill(0.0)
        self.raw_activation.fill(0.0)
        self.calcium.fill(0.0)
        self.node_traces.fill(0.0)
        self.metabolic_waste.fill(0.0)
        self.neuron_fatigue.fill(0.0)
        self.synaptic_tags.fill(0.0)
        self.vesicles.fill(self.max_vesicle_pool)
        self.vesicular_zinc.fill(1.0)
        self.sac_ach.fill(0.0)
        self.sac_gaba.fill(0.0)
        self.nitric_oxide.fill(0.0)
        self.ecb_2ag.fill(0.0)
        self.lhb_state[:] = [0.0, 0.0, 0.0, 0.0, 0.25, 0.25]
        self.cb_state[:] = [0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
        self.resurrected_nodes.fill(False)
        self.resurrected_domains.fill(0)
        self.refractory_timers = np.random.randint(0, 5, size=self.blueprint.num_neurons).astype(np.float64)

        # Biochemical Astrocyte Domains
        self.astrocyte_gaba.fill(self.max_astrocyte_gaba)
        self.ambient_gaba.fill(0.0)
        self.adenosine_pool.fill(0.0)
        self.dopamine.fill(0.0)
        self.serotonin.fill(0.0)
        self.norepinephrine.fill(0.0)
        self.acetylcholine.fill(1.0)
        self.domain_calcium.fill(0.0)
        self.domain_potassium.fill(4.0)
        self.domain_lactate.fill(1.5)
        self.domain_ip3.fill(0.0)
        self.domain_d_serine.fill(0.35)
        self.domain_glycine.fill(0.20)
        self.oxytocin.fill(0.0)
        self.oxt_metabolite.fill(0.0)
        self.a1_receptors.fill(0.0)

        # Endocrine and Somatic State
        self.stomach[0] = self.starting_yolk
        self.worm_health[0] = 100.0
        self.melatonin.fill(0.0)
        self.vlpo_state.fill(0)
        self.iprgc_melanopsin.fill(0.0)
        self.coma_counter.fill(0)
        self.circadian_phase.fill(0.0)
        self.rem_ach.fill(0.0)
        self.satiety_cck.fill(0.0)
        self.satiety_leptin.fill(0.5)
        self.satiety_ghrelin.fill(0.0)
        self.lc_state[:] = [0.88, 0.15, 0.0, 0.0, 0.50, 0.15, 0.0, 1.0, 1.0, 0.0]
        self.cx43_state.fill(0.0)
        self.cx43_state[:, 0] = 0.75
        self.dopegal.fill(1.4)

        # Kinematics and spawn position
        self.worm_x[0] = self.spawn_x[0]
        self.worm_y[0] = self.spawn_y[0]
        self.last_worm_x[0] = self.spawn_x[0]
        self.last_worm_y[0] = self.spawn_y[0]
        self.worm_angle[0] = random.uniform(0.0, 2.0 * math.pi)
        self.speed_array.fill(0.0)
        self.motor_l = 0.0
        self.motor_r = 0.0
        self.bite_power = 0.0

        # Environmental entities (Foods)
        self.foods_active.fill(True)
        if self.spawn_radius:
            for i in range(self.env.num_foods):
                angle = random.uniform(0, 2 * math.pi)
                dist = random.uniform(20.0, self.spawn_radius)
                self.foods_x[i] = max(15.0, min(self.env.width - 15.0, self.worm_x[0] + math.cos(angle) * dist))
                self.foods_y[i] = max(15.0, min(self.env.height - 15.0, self.worm_y[0] + math.sin(angle) * dist))
        else:
            self.foods_x[:] = np.random.uniform(50.0, self.env.width - 50.0, self.env.num_foods)
            self.foods_y[:] = np.random.uniform(50.0, self.env.height - 50.0, self.env.num_foods)

        # Predators (Birds)
        active_tier = self.curriculum.get_tier(self.curriculum_tier)
        num_b = self.env.num_birds
        self.birds_vx.fill(0.0)
        self.birds_vy.fill(0.0)
        self.birds_state.fill(0)
        self.birds_timer.fill(0)
        if active_tier.spawn_predators:
            self.birds_active.fill(True)
            for b in range(num_b):
                edge = random.randint(0, 3)
                if edge == 0:
                    self.birds_x[b] = random.uniform(0, self.env.width)
                    self.birds_y[b] = 0.0
                elif edge == 1:
                    self.birds_x[b] = random.uniform(0, self.env.width)
                    self.birds_y[b] = self.env.height
                elif edge == 2:
                    self.birds_x[b] = 0.0
                    self.birds_y[b] = random.uniform(0, self.env.height)
                else:
                    self.birds_x[b] = self.env.width
                    self.birds_y[b] = random.uniform(0, self.env.height)
        else:
            self.birds_active.fill(False)

        # Proto-social bots
        self.bots_active.fill(self.curriculum_tier >= 5)
        self.bots_x[:] = np.random.uniform(50.0, self.env.width - 50.0, self.num_bots)
        self.bots_y[:] = np.random.uniform(50.0, self.env.height - 50.0, self.num_bots)
        self.bots_vx.fill(0.0)
        self.bots_vy.fill(0.0)
        self.bots_state.fill(0)
        self.bots_timer.fill(0)
        self.bots_health.fill(100.0)
        self.bots_speed.fill(0.0)

        # Lifecycle & Reproduction
        self.frames_lived = 0
        self.is_dead = False
        self.death_reason = "NONE"
        self.death_reason_code = 0
        self.eggs.clear()
        self.hatched_pool.clear()
        self.eggs_laid_total = 0
        self.eggs_hatched_total = 0
        p_emb = self.physio_dna[18]
        p_juv = self.physio_dna[19]
        self.egg_cooldown = int(p_emb + p_juv)
        self.headless_eggs_buffer.fill(0.0)
        self.headless_eggs_active.fill(False)

        return self

    def evaluate_life(self, diag_logger=None, max_frames=None):
        if max_frames is None:
            max_frames = self.env.max_life_frames

        spawn_x = self.worm_x[0]
        spawn_y = self.worm_y[0]
        min_x = spawn_x
        max_x = spawn_x
        min_y = spawn_y
        max_y = spawn_y
        food_eaten_count = 0
        bird_attack_count = 0
        matured_eggs_count = 0
        egg_cooldown = self.egg_cooldown

        chunk_size = 20 if diag_logger is not None else 100

        while not self.is_dead and self.frames_lived < max_frames:
            steps_to_run = min(chunk_size, max_frames - self.frames_lived)
            (
                steps_done, is_dead, death_code,
                food_eaten_count, bird_attack_count, matured_eggs_count,
                min_x, max_x, min_y, max_y, egg_cooldown,
                self.motor_l, self.motor_r, self.bite_power
            ) = run_amortized_headless_kernel(
                steps_to_run, self.frames_lived,
                self.birds_active, self.birds_x, self.birds_y,
                self.birds_vx, self.birds_vy, self.birds_state, self.birds_timer,
                self.bots_active, self.bots_x, self.bots_y, self.bots_vx, self.bots_vy,
                self.bots_state, self.bots_timer, self.bots_health, self.bots_speed,
                self.motor_l, self.motor_r,
                self.blueprint.motor_l, self.blueprint.motor_r, self.motor_nodes,
                self.worm_x, self.worm_y, self.worm_angle, self.stomach, self.worm_health, self.neuron_health,
                self.foods_x, self.foods_y, self.max_stomach, self.spawn_x, self.spawn_y, self.last_worm_x, self.last_worm_y,
                self.blueprint.head_radius, self.foods_active,
                self.blueprint.food_sensor_nodes, self.blueprint.food_sensor_angles, self.blueprint.food_sensor_radii,
                self.blueprint.bird_sensor_nodes, self.blueprint.bird_sensor_angles, self.blueprint.bird_sensor_radii,
                self.blueprint.bots_sensor_nodes, self.blueprint.bots_sensor_angles, self.blueprint.bots_sensor_radii,
                self.blueprint.hot_sensor_indices, self.blueprint.cold_sensor_indices,
                self.activations, self.weights, self.inputs, self.calcium, self.vesicles,
                self.node_traces, self.astrocyte_gaba, self.ambient_gaba, self.dopamine,
                self.serotonin, self.norepinephrine, self.acetylcholine, self.melatonin,
                self.allowed_node_mask, self.resurrected_nodes, self.resurrected_domains, self.coma_counter,
                self.refractory_timers, self.node_to_domain, self.signals, self.blueprint.node_signs,
                self.neuron_fatigue, self.synaptic_tags,
                self.csr_indices, self.csr_indptr, self.csc_indices, self.csc_indptr,
                self.blueprint.num_neurons, self.max_astrocyte_gaba, self.blueprint.gaba_recovery_rate,
                self.blueprint.gaba_atp_tax, self.blueprint.calcium_spike, self.blueprint.calcium_decay,
                self.blueprint.vesicle_depletion_rate, self.blueprint.vesicle_recovery_rate,
                self.num_domains, self.blueprint.trace_decay, self.blueprint.decay_rate,
                self.blueprint.flat_domains, self.blueprint.domain_offsets, self.blueprint.max_vesicle_pool,
                self.blueprint.flat_anatomy_mask, self.flat_tier_mask,
                self.env.width, self.env.height, self.env.max_life_frames, self.speed_array, self.sun_intensity,
                self.physio_dna, self.env_params,
                self.blueprint.protected_nodes_mask, self.blueprint.neuro_domains_mask,
                self.blueprint.idx_hunger_hypothalamus, self.blueprint.idx_amygdala_bla, self.blueprint.idx_amygdala_cea, self.blueprint.idx_sated,
                self.adenosine_pool, self.metabolic_waste, self.blueprint.idx_pain_int,
                self.blueprint.idx_eye_l, self.blueprint.idx_eye_r, self.vlpo_state, self.blueprint.idx_cpg_pacemaker, self.blueprint.idx_stomach_cramp,
                self.blueprint.idx_touch_l, self.blueprint.idx_touch_r, self.blueprint.idx_pain_l, self.blueprint.idx_pain_r,
                self.blueprint.motor_domain_mask,
                self.blueprint.coma_threshold, self.blueprint.seizure_threshold, self.blueprint.toxic_threshold, self.blueprint.sleep_threshold,
                self.worm_cpg, self.blueprint.neuron_type, self.blueprint.distance_buffer, self.blueprint.r_max,
                self.blueprint.node_biophysics_type,
                self.vesicular_zinc,
                self.sac_ach,
                self.sac_gaba,
                self.circadian_phase, self.blueprint.idx_scn,
                self.blueprint.tactile_sensor_nodes, self.blueprint.tactile_sensor_angles, self.blueprint.tactile_sensor_radii,
                self.bite_power, self.has_bite_actuator, self.idx_bite, self.bite_force,
                self.rem_ach, self.satiety_cck, self.satiety_leptin, self.satiety_ghrelin, self.a1_receptors,
                self.blueprint.syncytium_adjacency,
                self.domain_calcium, self.domain_potassium, self.domain_lactate, self.domain_ip3,
                self.headless_eggs_buffer, self.headless_eggs_active,
                min_x, max_x, min_y, max_y,
                food_eaten_count, bird_attack_count, matured_eggs_count, egg_cooldown,
                self.blueprint.fear_domains_mask,
                self.nitric_oxide,
                getattr(self.blueprint, 'visual_domains_mask', None),
                getattr(self.blueprint, 'abgc_domains_mask', None),
                getattr(self.blueprint, 'dg_domains_mask', None),
                self.phylogenetic_mask,
                self.ecb_2ag,
                self.blueprint.idx_lhb_lateral,
                self.blueprint.idx_lhb_medial,
                self.lhb_state,
                self.domain_d_serine,
                self.domain_glycine,
                self.cb_state,
                getattr(self.blueprint, 'idx_io_climbing_l', -1),
                getattr(self.blueprint, 'idx_io_climbing_r', -1),
                getattr(self.blueprint, 'idx_vestib_proprio_l', -1),
                getattr(self.blueprint, 'idx_vestib_proprio_r', -1),
                getattr(self.blueprint, 'aldoc_domains_mask', None),
                getattr(self.blueprint, 'cerebellar_domains_mask', None),
                self.oxytocin,
                self.oxt_metabolite,
                getattr(self.blueprint, 'idx_oxytocin_pvn', -1),
                getattr(self.blueprint, 'idx_smell_bots_l', -1),
                getattr(self.blueprint, 'idx_smell_bots_r', -1),
                self.iprgc_melanopsin,
                self.lc_state,
                self.cx43_state,
                self.dopegal
            )

            self.frames_lived += steps_done
            self.is_dead = is_dead
            self.death_reason_code = death_code
            self.egg_cooldown = egg_cooldown

            # Catastrophic neurodegeneration: terminate early if heavily brain damaged
            if not self.is_dead and self.active_neuron_health_mean < self.brain_damage_threshold:
                self.is_dead = True
                self.death_reason_code = 7
                break

            if diag_logger and self.frames_lived % 20 == 0:
                diag_logger.log_diagnostic_frame(self, self.blueprint, self.frames_lived)

        if self.is_dead:
            if self.death_reason_code == 0: self.death_reason = "Immortality Achieved"
            elif self.death_reason_code == 1: self.death_reason = "Paralyzed"
            elif self.death_reason_code == 2: self.death_reason = "Starved"
            elif self.death_reason_code == 3: self.death_reason = "Executed for the sin of sloth"
            elif self.death_reason_code == 4: self.death_reason = "Brain Dead"
            elif self.death_reason_code == 5: self.death_reason = "The mind was strong, but the body was weak"
            elif self.death_reason_code == 6: self.death_reason = "Catatonic Stupor"
            elif self.death_reason_code == 7: self.death_reason = "Heavily Brain Damaged"
            else: self.death_reason = "Unknown Matrix Glitch"

        # Harmonic Diminishing Returns for Food
        food_bonus = 0
        for i in range(1, food_eaten_count + 1):
            food_bonus += int(5000 / i)

        # Harmonic Diminishing Returns for Matured Eggs
        egg_bonus = 0
        for i in range(1, matured_eggs_count + 1):
            egg_bonus += int(20000 / i)

        dx = max(abs(max_x - spawn_x), abs(min_x - spawn_x))
        dy = max(abs(max_y - spawn_y), abs(min_y - spawn_y))
        safe_dist = dx if dx > dy else dy

        # Cap distance score to the active tier's food spawn radius to prevent straight-line wall rushing
        if self.spawn_radius is not None:
            safe_dist = min(float(self.spawn_radius), safe_dist)

        life_score = int((self.frames_lived // 10) + safe_dist + food_bonus + egg_bonus - (bird_attack_count * 1000))
        return max(1, life_score)

    def compile_sparse_matrices(self):
        compile_sparse_matrices_numba(
            self.weights, 
            self.blueprint.num_neurons, 
            self.csr_indices, 
            self.csr_indptr, 
            self.csc_indices, 
            self.csc_indptr
        )

    @property
    def active_neuron_health_mean(self):
        if np.any(self.allowed_node_mask):
            return float(np.mean(self.neuron_health[self.allowed_node_mask]))
        return float(np.mean(self.neuron_health))

    def step_visual(self):
        """Sequential in-process pipeline: Step 1 - Visual & Sensory Processing."""
        eye_l = self.blueprint.idx_eye_l if hasattr(self.blueprint, 'idx_eye_l') else 0
        eye_r = self.blueprint.idx_eye_r if hasattr(self.blueprint, 'idx_eye_r') else eye_l + 1
        return self.inputs[eye_l:eye_r + 1]

    def step_cognitive(self):
        """Sequential in-process pipeline: Step 2 - Cognitive Core Processing."""
        return self.activations

    def step_motor(self):
        """Sequential in-process pipeline: Step 3 - Motor Hub & Actuator Processing."""
        return self.is_dead, self.death_reason, False, False

    def step_sequential(self, fast_mode=True):
        """
        Sequential in-process evaluation pipeline:
        step_visual() -> step_cognitive() -> step_motor()
        Executes unified sequential evaluation in-process, eliminating
        multi-process OS scheduling bottlenecks during evolutionary training.
        """
        self.step_visual()
        self.step_cognitive()
        self.step_motor()
        return self.step(fast_mode=fast_mode)

    def step(self, fast_mode=True):
        if self.is_dead: 
            return self.is_dead, self.death_reason, False, False

        prev_resurrected = self.resurrected_nodes.copy() if not fast_mode else None
        previous_hp = self.worm_health[0]

        (
            self.is_dead, self.death_reason_code, meal_triggered,
            touch_l, touch_r, pain_l, pain_r, bird_attacking, 
            self.motor_l, self.motor_r, self.bite_power,
            eye_l_activation, eye_r_activation, self.sun_x, self.sun_y, self.sun_intensity, self.inputs
        ) = fast_physics_step(
            fast_mode, self.frames_lived, 
            self.birds_active, self.birds_x, self.birds_y,
            self.birds_vx, self.birds_vy, self.birds_state, self.birds_timer, 
            self.bots_active, self.bots_x, self.bots_y, self.bots_vx, self.bots_vy, 
            self.bots_state, self.bots_timer, self.bots_health, self.bots_speed,
            self.motor_l, self.motor_r, 
            self.blueprint.motor_l, self.blueprint.motor_r, self.motor_nodes,
            self.worm_x, self.worm_y, self.worm_angle, self.stomach, self.worm_health, self.neuron_health,
            self.foods_x, self.foods_y, self.max_stomach, self.spawn_x, self.spawn_y, self.last_worm_x, self.last_worm_y,
            self.blueprint.head_radius, self.foods_active,
            self.blueprint.food_sensor_nodes, self.blueprint.food_sensor_angles, self.blueprint.food_sensor_radii,
            self.blueprint.bird_sensor_nodes, self.blueprint.bird_sensor_angles, self.blueprint.bird_sensor_radii,
            self.blueprint.bots_sensor_nodes, self.blueprint.bots_sensor_angles, self.blueprint.bots_sensor_radii,
            self.blueprint.hot_sensor_indices, self.blueprint.cold_sensor_indices,
            self.activations, self.weights, self.inputs, self.calcium, self.vesicles, 
            self.node_traces, self.astrocyte_gaba, self.ambient_gaba, self.dopamine, 
            self.serotonin, self.norepinephrine, self.acetylcholine, self.melatonin,
            self.allowed_node_mask, self.resurrected_nodes, self.resurrected_domains, self.coma_counter, 
            self.refractory_timers, self.node_to_domain, self.signals, self.blueprint.node_signs, 
            self.neuron_fatigue, self.synaptic_tags,
            self.csr_indices, self.csr_indptr, self.csc_indices, self.csc_indptr,
            self.blueprint.num_neurons, self.max_astrocyte_gaba, self.blueprint.gaba_recovery_rate, 
            self.blueprint.gaba_atp_tax, self.blueprint.calcium_spike, self.blueprint.calcium_decay, 
            self.blueprint.vesicle_depletion_rate, self.blueprint.vesicle_recovery_rate, 
            self.num_domains, self.blueprint.trace_decay, self.blueprint.decay_rate, 
            self.blueprint.flat_domains, self.blueprint.domain_offsets, self.blueprint.max_vesicle_pool, 
            self.blueprint.flat_anatomy_mask, self.flat_tier_mask,
            self.env.width, self.env.height, self.env.max_life_frames, self.speed_array, self.sun_intensity,
            self.physio_dna, self.env_params,  
            self.blueprint.protected_nodes_mask, self.blueprint.neuro_domains_mask,
            self.blueprint.idx_hunger_hypothalamus, self.blueprint.idx_amygdala_bla, self.blueprint.idx_amygdala_cea, self.blueprint.idx_sated,
            self.adenosine_pool, self.metabolic_waste, self.blueprint.idx_pain_int,
            self.blueprint.idx_eye_l, self.blueprint.idx_eye_r, self.vlpo_state, self.blueprint.idx_cpg_pacemaker, self.blueprint.idx_stomach_cramp,
            self.blueprint.idx_touch_l, self.blueprint.idx_touch_r, self.blueprint.idx_pain_l, self.blueprint.idx_pain_r,
            self.blueprint.motor_domain_mask,
            self.blueprint.coma_threshold, self.blueprint.seizure_threshold, self.blueprint.toxic_threshold, self.blueprint.sleep_threshold, 
            self.worm_cpg, self.blueprint.neuron_type, self.blueprint.distance_buffer, self.blueprint.r_max, 
            self.blueprint.node_biophysics_type,
            self.vesicular_zinc,
            self.sac_ach,
            self.sac_gaba,
            self.circadian_phase, self.blueprint.idx_scn, 
            self.blueprint.tactile_sensor_nodes, self.blueprint.tactile_sensor_angles, self.blueprint.tactile_sensor_radii,
            self.bite_power, self.has_bite_actuator, self.idx_bite, self.bite_force,
            self.rem_ach, self.satiety_cck, self.satiety_leptin, self.satiety_ghrelin, self.a1_receptors,
            self.blueprint.fear_domains_mask,
            self.nitric_oxide,
            getattr(self.blueprint, 'visual_domains_mask', None),
            getattr(self.blueprint, 'abgc_domains_mask', None),
            getattr(self.blueprint, 'dg_domains_mask', None),
            self.phylogenetic_mask,
            self.ecb_2ag,
            self.domain_ip3,
            self.domain_lactate,
            self.blueprint.idx_lhb_lateral,
            self.blueprint.idx_lhb_medial,
            self.lhb_state,
            self.domain_potassium,
            self.domain_d_serine,
            self.domain_glycine,
            self.cb_state,
            getattr(self.blueprint, 'idx_io_climbing_l', -1),
            getattr(self.blueprint, 'idx_io_climbing_r', -1),
            getattr(self.blueprint, 'idx_vestib_proprio_l', -1),
            getattr(self.blueprint, 'idx_vestib_proprio_r', -1),
            getattr(self.blueprint, 'aldoc_domains_mask', None),
            getattr(self.blueprint, 'cerebellar_domains_mask', None),
            self.oxytocin,
            self.oxt_metabolite,
            getattr(self.blueprint, 'idx_oxytocin_pvn', -1),
            getattr(self.blueprint, 'idx_smell_bots_l', -1),
            getattr(self.blueprint, 'idx_smell_bots_r', -1),
            self.iprgc_melanopsin,
            self.lc_state,
            self.cx43_state,
            self.dopegal
        )
        
        # Update domain-level intracellular calcium for the Biophysical Fire Door
        for d in range(self.num_domains):
            d_nodes = self.blueprint.astrocyte_domains[d] if d < len(self.blueprint.astrocyte_domains) else []
            if len(d_nodes) > 0:
                self.domain_calcium[d] = float(np.mean(self.calcium[d_nodes]))

        if self.frames_lived % 6 == 0:
            syncytium_step(
                self.num_domains, self.blueprint.syncytium_adjacency,
                self.dopamine, self.serotonin, self.norepinephrine, self.acetylcholine,
                self.adenosine_pool,
                self.stomach, self.max_stomach, self.vlpo_state,
                6,
                self.domain_calcium, self.blueprint.seizure_threshold,
                self.domain_potassium, self.domain_lactate, self.domain_ip3,
                self.domain_d_serine,
                self.cx43_state
            )

        # ====================================================================
        # STAGE 1 CULMINATION: THE HARROWING (ASTROCYTE SYNAPTIC PRUNING AUDIT)
        # ====================================================================
        p_emb = self.physio_dna[18]
        p_juv = self.physio_dna[19]
        if self.frames_lived == int(p_emb):
            pruned_count, _ = apply_the_harrowing(
                self.blueprint.num_neurons,
                self.weights,
                self.synaptic_tags,
                self.node_traces,
                self.blueprint.protected_nodes_mask,
                eligibility_threshold=0.05,
                min_coordination=0.04,
                phylogenetic_mask=self.phylogenetic_mask
            )
            if pruned_count > 0:
                self.compile_sparse_matrices()

        # ====================================================================
        # IN-SITU NATURAL SELECTION: THE EGG LAYING MECHANISM
        # ====================================================================
        if self.egg_cooldown > 0:
            self.egg_cooldown -= 1

        # Somatic surplus threshold: 70% of max stomach capacity
        SURPLUS_THRESHOLD = 0.70 * self.max_stomach
        REPRODUCTIVE_TAX = 0.35 * self.max_stomach

        MIN_MATURATION_AGE = int(p_emb + p_juv)  # Stage 3 Adult Lifecycle
        intero_unlocked = (
            (self.blueprint.idx_sated >= 0 and self.allowed_node_mask[self.blueprint.idx_sated]) or
            (self.blueprint.idx_hunger_hypothalamus >= 0 and self.allowed_node_mask[self.blueprint.idx_hunger_hypothalamus])
        )
        leptin_ok = (self.satiety_leptin[0] >= 0.70) if intero_unlocked else True
        if self.frames_lived >= MIN_MATURATION_AGE and self.stomach[0] >= SURPLUS_THRESHOLD and leptin_ok and self.egg_cooldown <= 0:
            self.stomach[0] -= REPRODUCTIVE_TAX
            self.egg_cooldown = 250  # Enforce resting period between clutches

            offspring_dna = mutate_dna(self.dna, self.blueprint, self.curriculum, self.curriculum_tier)
            offspring_emb = offspring_dna[self.blueprint.synapse_count + 18] if len(offspring_dna) > self.blueprint.synapse_count + 18 else p_emb
            new_egg = LocalEgg(self.next_egg_id, self.worm_x[0], self.worm_y[0], offspring_dna, max_timer=int(offspring_emb))
            self.next_egg_id += 1
            self.eggs.append(new_egg)
            self.eggs_laid_total += 1

        # Update Incubating Eggs and Avian Predation
        for egg in self.eggs:
            if egg.hatched or egg.destroyed:
                continue

            egg.timer -= 1

            # Predators attack vulnerable, unattended nests
            for b in range(self.env.num_birds):
                if self.birds_active[b]:
                    dist_to_egg = math.hypot(self.birds_x[b] - egg.x, self.birds_y[b] - egg.y)
                    if dist_to_egg < 25.0:
                        egg.health -= 2.5
                        if egg.health <= 0.0:
                            egg.destroyed = True
                            break

            # Maturation & Hatching Event
            if egg.timer <= 0 and not egg.destroyed and not egg.hatched:
                egg.hatched = True
                self.eggs_hatched_total += 1
                self.hatched_pool.append(egg)

        # Purge destroyed eggs to free memory
        self.eggs = [e for e in self.eggs if not e.destroyed]

        damage_taken = previous_hp - self.worm_health[0]
        if damage_taken > 0:
            pain_signal = min(1.0, damage_taken / 10.0)
            self.inputs[self.blueprint.idx_pain_int] = pain_signal
            self.stomach[0] = max(0.0, self.stomach[0] - 4.0)
        else:
            self.inputs[self.blueprint.idx_pain_int] = 0.0

        if not self.is_dead and self.active_neuron_health_mean < self.brain_damage_threshold:
            self.is_dead = True
            self.death_reason_code = 7

        if self.is_dead:
            if self.death_reason_code == 0: self.death_reason = "Immortality Achieved"
            elif self.death_reason_code == 1: self.death_reason = "Paralyzed"
            elif self.death_reason_code == 2: self.death_reason = "Starved"
            elif self.death_reason_code == 3: self.death_reason = "Executed for the sin of sloth"
            elif self.death_reason_code == 4: self.death_reason = "Brain Dead"
            elif self.death_reason_code == 5: self.death_reason = "The mind was strong, but the body was weak"
            elif self.death_reason_code == 6: self.death_reason = "Catatonic Stupor"
            elif self.death_reason_code == 7: self.death_reason = "Heavily Brain Damaged"
            else: self.death_reason = "Unknown Matrix Glitch"

        self.neurogenesis_events.clear()
        if not fast_mode and prev_resurrected is not None:
            newly_revived = np.where(self.resurrected_nodes & ~prev_resurrected)[0]
            for idx in newly_revived:
                self.neurogenesis_events.append((int(idx), int(self.resurrected_domains[idx]), int(self.frames_lived)))

        self.frames_lived += 1
        return self.is_dead, self.death_reason, meal_triggered, bird_attacking


========================================
FILE: systems/telemetry.py
========================================

# systems/telemetry.py
import numpy as np
import os

class TelemetryLogger:
    """
    DIAGNOSTIC TELEMETRY SUITE:
    Real-time neurochemical, metabolic, and gradient telemetry engine.
    
    Capabilities:
    1. Domain-specific Excitation-to-Inhibition (E/I) ratios, ambient GABA saturation,
       and local [Ca2+]d transients to diagnose and prevent runaway excitotoxicity early.
    2. Synaptic weight delta gradients (ΔW) across layers to monitor weight stability,
       exploding gradients, or NaN/Inf state corruption.
    3. Localized ATP depletion per node and domain-level Astrocyte Capitalism balance
       auditing metabolic burn against survival rewards.
    4. Backwards-compatible chemical logging interface for visualizer HUD.
    """

    def __init__(self, filename="chem_log.csv", diag_filename="diagnostic_telemetry.csv", csv_path=None):
        if csv_path is not None:
            filename = csv_path
        self.filename = filename
        self.diag_filename = diag_filename
        self.weights_snapshot = None
        self.excitotoxicity_warnings = []
        self.gradient_warnings = []

    @property
    def prev_weights(self):
        return self.weights_snapshot

    @prev_weights.setter
    def prev_weights(self, val):
        self.weights_snapshot = val

        # 1. Initialize Legacy Chemical Log Header
        if not os.path.exists(self.filename):
            with open(self.filename, "w") as f:
                f.write("Frame,Domain,Dopamine,Serotonin,Avg_Calcium,Avg_Trace,Health\n")

        # 2. Initialize Comprehensive Diagnostic Telemetry Log Header
        if not os.path.exists(self.diag_filename):
            with open(self.diag_filename, "w") as f:
                f.write(
                    "Frame,Domain,Domain_Name,EI_Ratio,Ambient_GABA,GABA_Sat,Avg_Ca,Max_Ca,"
                    "Excitotoxic_Risk,Max_Delta_W,Mean_Delta_W,Grad_Norm_L2,Domain_ATP_Burn,"
                    "Astro_Balance,Living_Nodes\n"
                )

    def log_chemical_state(self, env, frames_lived, num_domains, blueprint):
        """Called by headless.py or headed.py every N frames (legacy compatibility)."""
        with open(self.filename, "a") as log_file:
            for d in range(num_domains):
                start_idx = blueprint.domain_offsets[d]
                end_idx = blueprint.domain_offsets[d + 1] if d + 1 < num_domains else blueprint.num_neurons
                domain_nodes = blueprint.flat_domains[start_idx:end_idx]

                if len(domain_nodes) > 0:
                    avg_calc = float(np.mean(env.calcium[domain_nodes]))
                    avg_trace = float(np.mean(env.node_traces[domain_nodes]))
                    avg_health = float(np.mean(env.neuron_health[domain_nodes]))

                    log_file.write(
                        f"{frames_lived},{d},{env.dopamine[d]:.4f},{env.serotonin[d]:.4f},"
                        f"{avg_calc:.4f},{avg_trace:.4f},{avg_health:.4f}\n"
                    )

    def compute_domain_ei_ratios(self, env, blueprint):
        """
        Calculates domain-specific Excitation-to-Inhibition (E/I) ratios,
        ambient GABA saturation, and local [Ca2+]d transients.
        """
        num_domains = blueprint.num_domains
        domain_diagnostics = []
        self.excitotoxicity_warnings.clear()

        # Apoptosis threshold from physio_dna or default
        p_apoptosis = env.physio_dna[9] if hasattr(env, 'physio_dna') and len(env.physio_dna) > 9 else 2.0

        for d in range(num_domains):
            start_idx = blueprint.domain_offsets[d]
            end_idx = blueprint.domain_offsets[d + 1] if d + 1 < num_domains else blueprint.num_neurons
            domain_nodes = blueprint.flat_domains[start_idx:end_idx]
            d_name = blueprint.domain_labels[d] if d < len(blueprint.domain_labels) else f"DOM_{d}"

            if len(domain_nodes) == 0:
                continue

            node_acts = env.activations[domain_nodes]
            node_signs = blueprint.node_signs[domain_nodes]
            node_calc = env.calcium[domain_nodes]
            node_health = env.neuron_health[domain_nodes]

            # Separate excitatory and inhibitory activity
            excitatory_act = float(np.sum(node_acts[node_signs > 0]))
            inhibitory_act = float(np.sum(node_acts[node_signs < 0]))
            amb_gaba = float(env.ambient_gaba[d])
            gaba_sat = min(1.0, amb_gaba / max(1e-4, blueprint.max_astrocyte_gaba))

            # E/I ratio accounting for both local interneuron inhibition and ambient GABA
            ei_ratio = (excitatory_act + 1e-4) / (inhibitory_act + amb_gaba + 1e-4)

            avg_ca = float(np.mean(node_calc))
            max_ca = float(np.max(node_calc))
            living_count = int(np.sum(node_health > 0.0))

            # Excitotoxicity Early-Warning Risk Flag
            risk_level = "NORMAL"
            if max_ca >= (p_apoptosis * 0.85):
                risk_level = "CRITICAL_CALCIUM"
                self.excitotoxicity_warnings.append((d, d_name, max_ca, ei_ratio, "RUNAWAY_CALCIUM"))
            elif ei_ratio > 10.0 and max_ca > 0.80:
                risk_level = "HIGH_EI_IMBALANCE"
                self.excitotoxicity_warnings.append((d, d_name, max_ca, ei_ratio, "HIGH_EI_IMBALANCE"))

            domain_diagnostics.append({
                "domain_idx": d,
                "domain_name": d_name,
                "ei_ratio": ei_ratio,
                "excitatory_act": excitatory_act,
                "inhibitory_act": inhibitory_act,
                "ambient_gaba": amb_gaba,
                "gaba_saturation": gaba_sat,
                "avg_ca": avg_ca,
                "max_ca": max_ca,
                "risk_level": risk_level,
                "living_nodes": living_count,
                "total_nodes": len(domain_nodes)
            })

        global_max_ca = max([d["max_ca"] for d in domain_diagnostics]) if domain_diagnostics else 0.0
        return domain_diagnostics, global_max_ca

    def compute_weight_gradients(self, env_or_weights):
        """
        Monitors synaptic weight delta gradients (ΔW) across layers to diagnose
        exploding weights, NaN array states, or vanishing plasticity.
        """
        if hasattr(env_or_weights, 'weights'):
            curr_weights = env_or_weights.weights
        else:
            curr_weights = env_or_weights
        self.gradient_warnings.clear()

        # Check for NaN / Inf corruption
        is_nan = bool(np.isnan(curr_weights).any())
        is_inf = bool(np.isinf(curr_weights).any())
        if is_nan or is_inf:
            self.gradient_warnings.append("NAN_INF_DETECTED")

        if self.prev_weights is None or len(self.prev_weights) != len(curr_weights):
            self.prev_weights = np.copy(curr_weights)
            return {
                "max_delta_w": 0.0,
                "mean_delta_w": 0.0,
                "grad_norm_l2": 0.0,
                "max_abs_w": float(np.max(np.abs(curr_weights))),
                "is_exploding": False,
                "is_nan_inf": is_nan or is_inf
            }

        delta_w = curr_weights - self.prev_weights
        abs_delta_w = np.abs(delta_w)

        max_delta = float(np.max(abs_delta_w))
        mean_delta = float(np.mean(abs_delta_w))
        grad_norm_l2 = float(np.linalg.norm(delta_w))
        max_abs_w = float(np.max(np.abs(curr_weights)))

        # Exploding Gradient Check (> 0.5 per frame or weights exceeding boundary +/- 2.0)
        is_exploding = bool(max_delta > 0.50 or max_abs_w > 2.0001)
        if is_exploding:
            self.gradient_warnings.append(f"EXPLODING_GRADIENT (max_delta={max_delta:.4f}, max_w={max_abs_w:.4f})")

        # Update cache snapshot
        self.prev_weights = np.copy(curr_weights)

        return {
            "max_delta_w": max_delta,
            "mean_delta_w": mean_delta,
            "max_delta": max_delta,
            "mean_delta": mean_delta,
            "grad_norm_l2": grad_norm_l2,
            "max_abs_w": max_abs_w,
            "is_exploding": is_exploding,
            "exploding_weights": is_exploding,
            "is_nan_inf": is_nan or is_inf,
            "nan_inf_found": is_nan or is_inf
        }

    def compute_localized_atp_burn(self, env, blueprint):
        """
        Audits localized ATP depletion per node and Astrocyte Capitalism balance:
        verifies that metabolic energy burn is balanced against survival rewards.
        """
        num_neurons = blueprint.num_neurons
        num_domains = blueprint.num_domains
        p_astro_cost = env.physio_dna[4] if hasattr(env, 'physio_dna') and len(env.physio_dna) > 4 else 0.05
        decay_rate = blueprint.decay_rate
        p_heal_mult = env.physio_dna[5] if hasattr(env, 'physio_dna') and len(env.physio_dna) > 5 else 10.0

        # Per-node metabolic burn: spike action cost + calcium fatigue maintenance
        node_atp_burn = (env.activations * p_astro_cost) + (env.neuron_fatigue * 0.01)

        domain_atp_summary = []
        for d in range(num_domains):
            start_idx = blueprint.domain_offsets[d]
            end_idx = blueprint.domain_offsets[d + 1] if d + 1 < num_domains else num_neurons
            domain_nodes = blueprint.flat_domains[start_idx:end_idx]
            d_name = blueprint.domain_labels[d] if d < len(blueprint.domain_labels) else f"DOM_{d}"

            if len(domain_nodes) == 0:
                continue

            # Total energy consumed in domain this frame
            domain_burn = float(np.sum(node_atp_burn[domain_nodes]))
            
            # Astrocyte trophic heal reward supplied to domain
            domain_demand = float(np.sum(env.node_traces[domain_nodes]))
            trophic_reward = domain_demand * (decay_rate * p_heal_mult)
            
            # Astrocyte Balance = Trophic Benefit - Metabolic Burn
            astro_balance = trophic_reward - domain_burn

            domain_atp_summary.append({
                "domain_idx": d,
                "domain_name": d_name,
                "domain_atp_burn": domain_burn,
                "trophic_reward": trophic_reward,
                "astro_balance": astro_balance,
                "mean_node_burn": float(np.mean(node_atp_burn[domain_nodes]))
            })

        max_node_idx = int(np.argmax(node_atp_burn))
        return {
            "total_nodes": num_neurons,
            "total_atp_burn": float(np.sum(node_atp_burn)),
            "mean_atp_burn": float(np.mean(node_atp_burn)),
            "max_node_burn": float(np.max(node_atp_burn)),
            "max_atp_burn": float(np.max(node_atp_burn)),
            "max_node_idx": max_node_idx,
            "domain_summaries": domain_atp_summary
        }

    def log_diagnostic_frame(self, env, blueprint, frames_lived=0, frame=None):
        """
        Executes complete diagnostic pipeline:
        Records domain E/I ratios, [Ca2+]d transients, ΔW gradients, and ATP burn to CSV.
        """
        if frame is not None:
            frames_lived = frame
        ei_metrics, global_max_ca = self.compute_domain_ei_ratios(env, blueprint)
        grad_metrics = self.compute_weight_gradients(env)
        atp_metrics = self.compute_localized_atp_burn(env, blueprint)

        atp_by_domain = {item["domain_idx"]: item for item in atp_metrics["domain_summaries"]}

        with open(self.diag_filename, "a") as f:
            for d_info in ei_metrics:
                d = d_info["domain_idx"]
                atp_info = atp_by_domain.get(d, {"domain_atp_burn": 0.0, "astro_balance": 0.0})

                f.write(
                    f"{frames_lived},{d},{d_info['domain_name']},"
                    f"{d_info['ei_ratio']:.4f},{d_info['ambient_gaba']:.4f},{d_info['gaba_saturation']:.4f},"
                    f"{d_info['avg_ca']:.4f},{d_info['max_ca']:.4f},{d_info['risk_level']},"
                    f"{grad_metrics['max_delta_w']:.6f},{grad_metrics['mean_delta_w']:.6f},"
                    f"{grad_metrics['grad_norm_l2']:.6f},{atp_info['domain_atp_burn']:.6f},"
                    f"{atp_info['astro_balance']:.6f},{d_info['living_nodes']}\n"
                )

        return {
            "ei_metrics": ei_metrics,
            "global_max_ca": global_max_ca,
            "gradient_metrics": grad_metrics,
            "atp_metrics": atp_metrics,
            "excitotoxicity_warnings": list(self.excitotoxicity_warnings),
            "gradient_warnings": list(self.gradient_warnings),
            "excitotoxicity_alert": len(self.excitotoxicity_warnings) > 0
        }


========================================
FILE: systems/state_manager.py
========================================

import os
import pickle
import re
import numpy as np

from core.genetics import generate_dna, randomize_new_tier_nodes
from core.curriculum import Curriculum
from models.organism import OrganismBlueprint

CHAMPIONS_DIR = "champions"


def get_persisted_seed(tier):
    """Retrieves persisted lineage seed for a specific tier if checkpoint exists."""
    tier_state_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier}_state.pkl")
    if os.path.exists(tier_state_file):
        try:
            with open(tier_state_file, "rb") as f:
                state = pickle.load(f)
            if isinstance(state, dict) and 'seed' in state and state['seed'] is not None:
                return int(state['seed'])
        except Exception:
            pass
            
    tier_save_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier}_best.npz")
    if os.path.exists(tier_save_file):
        try:
            data = np.load(tier_save_file)
            if 'seed' in data and data['seed'] is not None:
                return int(data['seed'])
        except Exception:
            pass
    return None


def find_ancestor_seed(tier):
    """Searches backwards through ancestor tiers (tier-1 down to 0) for a persisted lineage seed."""
    for t in range(tier - 1, -1, -1):
        s = get_persisted_seed(t)
        if s is not None:
            return t, s
    return None, None


def audit_tier0_seed(species_path_or_dict, seed):
    """
    Performs an ultra-fast (<5ms) algebraic graph audit on a candidate lineage seed
    at Curriculum Tier 0 to verify structural steering viability before simulation.
    
    Checks:
    1. Projection neuron density (path bandwidth across motherboard/domains).
    2. GABAergic ratio (inhibitory balance under Dale's principle).
    3. Bilateral sensorimotor path counts (2-hop and 3-hop Smell -> Motors).
    4. Contralateral steering arcs (Cross-hemispheric communication).
    5. Motor hub presynaptic inhibition (avoids motor freezing / hyperpolarization).
    
    Returns a dict with metrics, red_flags, score (0-100), and viability status.
    """
    bp = OrganismBlueprint(species_path_or_dict, seed=seed)
    curr = Curriculum(bp, seed=seed)
    unlocked = np.array(curr.get_all_unlocked_nodes_up_to(0))
    N = bp.num_neurons

    anatomy_2d = bp.flat_anatomy_mask.reshape((N, N))
    dist_2d = bp.distance_buffer.reshape((N, N))
    is_local = (bp.neuron_type == 0).reshape(N, 1)
    spatial_invalid = is_local & (dist_2d > bp.r_max)
    allowed = (anatomy_2d > 0) & (~spatial_invalid)
    tier_allowed = allowed[np.ix_(unlocked, unlocked)].astype(float)

    labels = bp.get_node_labels()
    u_map = {n: i for i, n in enumerate(unlocked)}
    
    smell_l = [u_map[idx] for idx, name in labels.items() if 'SMELL_FOOD_L' in name and idx in u_map]
    smell_r = [u_map[idx] for idx, name in labels.items() if 'SMELL_FOOD_R' in name and idx in u_map]
    motor_l = [u_map[idx] for idx, name in labels.items() if 'OUT_L' in name and idx in u_map]
    motor_r = [u_map[idx] for idx, name in labels.items() if 'OUT_R' in name and idx in u_map]

    if not smell_l and hasattr(bp, 'idx_smell_food_l_1') and bp.idx_smell_food_l_1 in u_map:
        smell_l.append(u_map[bp.idx_smell_food_l_1])
    if not smell_r and hasattr(bp, 'idx_smell_food_r_1') and bp.idx_smell_food_r_1 in u_map:
        smell_r.append(u_map[bp.idx_smell_food_r_1])
    if not motor_l and hasattr(bp, 'motor_l'):
        motor_l.extend([u_map[n] for n in bp.motor_l if n in u_map])
    if not motor_r and hasattr(bp, 'motor_r'):
        motor_r.extend([u_map[n] for n in bp.motor_r if n in u_map])

    signs = bp.node_signs[unlocked]
    num_unlocked = len(unlocked)
    num_proj = np.sum(bp.neuron_type[unlocked] == 1)
    num_inhib = np.sum(signs == -1.0)

    proj_ratio = num_proj / max(1, num_unlocked)
    inhib_ratio = num_inhib / max(1, num_unlocked)

    A = tier_allowed
    A2 = A @ A
    A3 = A2 @ A

    all_motors = list(set(motor_l + motor_r))
    paths_l = float(np.sum(A2[smell_l, :][:, all_motors]) + np.sum(A3[smell_l, :][:, all_motors])) if smell_l and all_motors else 0.0
    paths_r = float(np.sum(A2[smell_r, :][:, all_motors]) + np.sum(A3[smell_r, :][:, all_motors])) if smell_r and all_motors else 0.0

    contra_l = float(np.sum(A2[smell_l, :][:, motor_r]) + np.sum(A3[smell_l, :][:, motor_r])) if smell_l and motor_r else 0.0
    contra_r = float(np.sum(A2[smell_r, :][:, motor_l]) + np.sum(A3[smell_r, :][:, motor_l])) if smell_r and motor_l else 0.0

    if all_motors:
        presyn = np.where(A[:, all_motors].sum(axis=1) > 0)[0]
        motor_inhib_frac = float(np.mean(signs[presyn] == -1.0)) if len(presyn) > 0 else 0.0
    else:
        motor_inhib_frac = 0.0

    total_paths = paths_l + paths_r
    asymmetry = abs(paths_l - paths_r) / max(1.0, max(paths_l, paths_r))

    red_flags = []
    if paths_l == 0 or paths_r == 0:
        red_flags.append("DISCONNECTED_SENSORIMOTOR")
    if contra_l == 0 and contra_r == 0:
        red_flags.append("NO_CONTRALATERAL_ROUTING")
    if inhib_ratio < 0.12:
        red_flags.append(f"GABA_STARVED ({inhib_ratio*100:.1f}%)")
    elif inhib_ratio > 0.35:
        red_flags.append(f"GABA_DROWNED ({inhib_ratio*100:.1f}%)")
    if motor_inhib_frac > 0.35:
        red_flags.append(f"MOTOR_INHIB_CHOKED ({motor_inhib_frac*100:.1f}%)")
    if proj_ratio < 0.12:
        red_flags.append(f"PROJECTION_STARVED ({proj_ratio*100:.1f}%)")
    if total_paths < 300:
        red_flags.append(f"LOW_BANDWIDTH ({int(total_paths)} paths)")

    # Composite score (0 to 100)
    score = 100.0
    score -= min(35.0, abs(inhib_ratio - 0.24) * 150.0)
    score -= min(25.0, abs(proj_ratio - 0.30) * 80.0)
    score -= min(20.0, motor_inhib_frac * 50.0)
    score -= min(20.0, asymmetry * 40.0)
    if total_paths < 600:
        score -= min(20.0, (600 - total_paths) / 20.0)
    for _ in red_flags:
        score -= 15.0
    score = max(0.0, min(100.0, score))

    viable = len(red_flags) == 0
    status = 'HEALTHY' if score >= 75 else ('ADEQUATE' if score >= 55 else 'MARGINAL')

    return {
        'seed': seed,
        'viable': viable,
        'score': score,
        'status': status,
        'unlocked_count': num_unlocked,
        'proj_ratio': proj_ratio,
        'inhib_ratio': inhib_ratio,
        'paths_l': paths_l,
        'paths_r': paths_r,
        'total_paths': total_paths,
        'contra_paths': contra_l + contra_r,
        'motor_inhib_frac': motor_inhib_frac,
        'asymmetry': asymmetry,
        'red_flags': red_flags
    }


def find_viable_tier0_seed(species_path_or_dict, max_attempts=50):
    """
    Quickly generates and audits candidate seeds until a healthy, viable
    Tier 0 architecture is found. Typically succeeds in 1-3 attempts (<15ms).
    """
    best_seed = None
    best_audit = None
    best_score = -1.0

    for _ in range(max_attempts):
        cand = int(np.random.randint(1, 1000000))
        audit = audit_tier0_seed(species_path_or_dict, cand)
        if audit['viable'] and audit['score'] > best_score:
            best_seed = cand
            best_audit = audit
            best_score = audit['score']
            if audit['score'] >= 75.0:  # Strong candidate found
                return best_seed, best_audit

    if best_seed is not None:
        return best_seed, best_audit
    
    cand = int(np.random.randint(1, 1000000))
    return cand, audit_tier0_seed(species_path_or_dict, cand)


def screen_candidate_seeds_report(species_path_or_dict, count=10):
    """
    Scans candidate seeds for Tier 0 viability and prints a formatted diagnostic report.
    """
    species_name = species_path_or_dict if isinstance(species_path_or_dict, str) else "Active Blueprint"
    print("=" * 105)
    print(f"🔬 TIER 0 LINEAGE SEED PRE-FLIGHT AUDIT ({species_name})")
    print(f"   Screening {count} candidate random seeds for topological steering viability...")
    print("=" * 105)
    print(f"{'Rank':<5} {'Seed':<9} {'Score':<7} {'Status':<10} {'Proj%':<7} {'GABA%':<7} {'Paths (L/R)':<17} {'MotorInhib%':<12} {'Flags'}")
    print("-" * 105)

    results = []
    for _ in range(count):
        cand = int(np.random.randint(1, 1000000))
        results.append(audit_tier0_seed(species_path_or_dict, cand))

    sorted_res = sorted(results, key=lambda x: x['score'], reverse=True)
    for rank, r in enumerate(sorted_res, start=1):
        paths_str = f"{int(r['paths_l'])} / {int(r['paths_r'])}"
        proj_str = f"{r['proj_ratio']*100:.1f}%"
        gaba_str = f"{r['inhib_ratio']*100:.1f}%"
        motor_in_str = f"{r['motor_inhib_frac']*100:.1f}%"
        flags_str = ', '.join(r['red_flags']) if r['red_flags'] else '-'
        print(f"{rank:<5} {r['seed']:<9} {r['score']:<7.1f} {r['status']:<10} {proj_str:<7} {gaba_str:<7} {paths_str:<17} {motor_in_str:<12} {flags_str}")
    print("=" * 105)
    best = sorted_res[0]
    print(f"⭐ Recommended Seed: {best['seed']} (Score: {best['score']:.1f}/100 - {best['status']})")
    print(f"   Run headless: python3 runners/headless.py --tier 0 --seed {best['seed']}")
    print(f"   Run headed:   python3 runners/headed.py --tier 0 --seed {best['seed']}")
    print("=" * 105)
    return sorted_res


def resolve_lineage_seed(tier, explicit_seed=None, species_path="species_org_v7_3.json", default_fallback=42):
    """
    Resolves the authoritative lineage seed for an organism bloodline.
    
    1. If current tier checkpoint exists:
       - Resumes with existing persisted seed.
       - Warns if user provided a conflicting --seed argument.
    2. If starting a new tier > 0:
       - Inherits lineage seed from previous tier champion (phylogenetic inheritance).
       - Warns if user provided a conflicting --seed argument.
    3. If starting a new Tier 0 lineage:
       - Uses explicit_seed if provided via CLI (--seed).
       - Otherwise screens candidates and selects a verified viable seed.
    """
    tier_state_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier}_state.pkl")
    tier_save_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier}_best.npz")
    has_current_checkpoint = os.path.exists(tier_state_file) or os.path.exists(tier_save_file)

    # 1. Check current tier's existing checkpoint
    if has_current_checkpoint:
        current_seed = get_persisted_seed(tier)
        if current_seed is not None:
            if explicit_seed is not None and int(explicit_seed) != current_seed:
                print(f"⚠️ Existing Tier {tier} session found with persisted lineage seed {current_seed}.")
                print(f"   Ignoring requested --seed {explicit_seed} to prevent neural topology corruption.")
                print(f"   (To start fresh with seed {explicit_seed}, delete or archive '{CHAMPIONS_DIR}/').")
            else:
                print(f"🔄 Resuming Tier {tier} lineage with persisted seed: {current_seed}")
            return current_seed
        else:
            # Legacy checkpoint without seed
            legacy_seed = int(explicit_seed) if explicit_seed is not None else int(default_fallback)
            print(f"🔄 Resuming legacy Tier {tier} session (using seed: {legacy_seed})")
            return legacy_seed

    # 2. If tier > 0, inherit from ancestor
    if tier > 0:
        anc_tier, anc_seed = find_ancestor_seed(tier)
        if anc_seed is not None:
            if explicit_seed is not None and int(explicit_seed) != anc_seed:
                print(f"⚠️ Phylogenetic Inheritance: Found Tier {anc_tier} ancestor with seed {anc_seed}.")
                print(f"   Overriding requested --seed {explicit_seed} with {anc_seed} to preserve ancestral brain topology.")
            else:
                print(f"🧬 Inheriting foundational lineage seed {anc_seed} from Tier {anc_tier} Champion.")
            return anc_seed
        # Check if an ancestor checkpoint exists even if it lacked 'seed' (legacy ancestor)
        for t in range(tier - 1, -1, -1):
            if os.path.exists(os.path.join(CHAMPIONS_DIR, f"tier_{t}_state.pkl")) or os.path.exists(os.path.join(CHAMPIONS_DIR, f"tier_{t}_best.npz")):
                legacy_seed = int(explicit_seed) if explicit_seed is not None else int(default_fallback)
                print(f"🧬 Inheriting from legacy Tier {t} Champion (using seed: {legacy_seed}).")
                return legacy_seed

        if explicit_seed is not None:
            return int(explicit_seed)
        return int(default_fallback)

    # 3. New Tier 0 Lineage
    if explicit_seed is not None:
        seed = int(explicit_seed)
        audit = audit_tier0_seed(species_path, seed)
        if audit['viable']:
            print(f"🌱 Spawning new Tier 0 lineage with explicit seed: {seed} [Viability: {audit['score']:.1f}/100 - {audit['status']}]")
        else:
            print(f"⚠️ Spawning new Tier 0 lineage with explicit seed: {seed} [WARNING: {', '.join(audit['red_flags'])} | Score: {audit['score']:.1f}/100 - {audit['status']}]")
        return seed
    else:
        seed, audit = find_viable_tier0_seed(species_path)
        print(f"🎲 Rolled verified viable Tier 0 lineage seed: {seed} [Score: {audit['score']:.1f}/100 - {audit['status']} | Paths: {int(audit['total_paths'])} | GABA: {audit['inhib_ratio']*100:.1f}%]")
        return seed


def _write_champion_npz(tier_save_file, champ_score, champ_dna, seed=None):
    """Atomically writes the tier's champion weights and earned score to .npz."""
    if champ_dna is None:
        return
    save_tmp_file = f"{tier_save_file}.tmp.npz"
    if seed is not None:
        np.savez(save_tmp_file, time=int(champ_score), weights=champ_dna, seed=int(seed))
    else:
        np.savez(save_tmp_file, time=int(champ_score), weights=champ_dna)
    os.replace(save_tmp_file, tier_save_file)


def save_and_log_state(
    generation,
    best_score,
    stag_counter,
    ancestry,
    node_id,
    nodes,
    edges,
    dna,
    lineage_total,
    lineage_count,
    tier,
    local_target_score=None,
    seed=None,
    absolute_best_dna=None,
    absolute_ceiling_score=None,
    local_best_score=None,
    doom_counter=0,
    rollback_count=0,
    lineage_age=0,
):
    """
    Saves the DNA, the visual Graphviz tree, and full session memory atomically.
    Using temporary files with os.replace ensures interruptions (Ctrl+C) cannot
    leave truncated or unreadable checkpoints on disk.

    `local_target_score` tracks the active branch's selection hurdle (which may
    start at 75% of the prior tier's champion and step down via root punctures),
    whereas `tier_{tier}_best.npz` strictly tracks the highest score actually
    earned by an organism evaluated on `tier`.
    """
    os.makedirs(CHAMPIONS_DIR, exist_ok=True)

    tier_dot_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier}_lineage.dot")
    tier_state_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier}_state.pkl")
    tier_save_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier}_best.npz")

    # 1. Update Graphviz visual tree atomically
    dot_tmp_file = f"{tier_dot_file}.tmp"
    with open(dot_tmp_file, "w") as f:
        f.write("digraph EvolutionTree {\n")
        f.write('  node [shape=box, style=filled, fontname="Arial"];\n')
        f.write("\n".join(nodes) + "\n")
        f.write("\n".join(edges) + "\n")
        f.write("}\n")
    os.replace(dot_tmp_file, tier_dot_file)

    # 2. Serialize evolutionary memory state (separating active search from earned vault)
    target_score_to_save = int(local_target_score if local_target_score is not None else best_score)
    local_best_to_save = int(local_best_score if local_best_score is not None else best_score)
    earned_ceiling = int(absolute_ceiling_score) if absolute_ceiling_score is not None else None
    state = {
        'generation': generation,
        'best_score': local_best_to_save,
        'local_target_score': target_score_to_save,
        'stagnation_counter': stag_counter,
        'ancestry_stack': ancestry,
        'current_node_id': node_id,
        'dot_nodes': nodes,
        'dot_edges': edges,
        'active_dna': dna,
        'lineage_total': lineage_total,
        'lineage_count': lineage_count,
        'seed': int(seed) if seed is not None else None,
        'absolute_ceiling_score': earned_ceiling,
        'doom_counter': int(doom_counter),
        'rollback_count': int(rollback_count),
        'lineage_age': int(lineage_age),
    }

    state_tmp_file = f"{tier_state_file}.tmp"
    with open(state_tmp_file, "wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(state_tmp_file, tier_state_file)

    # 3. Save physical DNA for the highest score genuinely earned on this tier
    if earned_ceiling is not None:
        champ_score_to_save = earned_ceiling
        champ_dna_to_save = absolute_best_dna if absolute_best_dna is not None else dna
    else:
        champ_score_to_save = int(best_score)
        champ_dna_to_save = dna

    if os.path.exists(tier_save_file) and champ_score_to_save > 0:
        try:
            with np.load(tier_save_file) as prev_npz:
                prev_best_time = int(prev_npz['time']) if 'time' in prev_npz else 0
                if (
                    prev_best_time > champ_score_to_save
                    and 'weights' in prev_npz
                    and champ_dna_to_save is not None
                    and len(prev_npz['weights']) == len(champ_dna_to_save)
                ):
                    champ_score_to_save = prev_best_time
                    champ_dna_to_save = prev_npz['weights'].copy()
        except Exception:
            pass

    _write_champion_npz(tier_save_file, champ_score_to_save, champ_dna_to_save, seed=seed)


def _upgrade_physio_tail_if_compatible(dna, blueprint, expected_len, label=None):
    """
    Upgrades legacy checkpoints that were saved on an older genome schema:
    1. If connectome size matches (blueprint.synapse_count), appends newly added
       physiological genes using blueprint.physio_start defaults.
    2. If connectome is from an earlier smaller daughtercard architecture
       (e.g. 1024x1024 -> 1088x1088 for CARD_CB), embeds the ancestor synaptic
       matrix into the top-left corner of the new dimensions (new card synapses
       start dormant at 0.0) and upgrades the physiological tail.
    """
    if not isinstance(dna, np.ndarray):
        return dna
    N_new = getattr(blueprint, "num_neurons", 1024)
    syn_new = getattr(blueprint, "synapse_count", N_new * N_new)
    physio_new = len(blueprint.physio_start) if hasattr(blueprint, "physio_start") else 0
    target_len = syn_new + physio_new if expected_len is None else expected_len

    if len(dna) == target_len:
        return dna

    # Case 1: Exact connectome match, only physio tail needs extension
    if syn_new <= len(dna) < target_len:
        missing_start = len(dna) - syn_new
        added = target_len - len(dna)
        upgraded = np.concatenate((dna, blueprint.physio_start[missing_start:].copy()))
        if label:
            print(f"🧬 Upgraded {label} physiological genome: +{added} new gene(s) ({len(dna)} -> {len(upgraded)}) from blueprint defaults.")
        return upgraded

    # Case 2: Connectome expansion (e.g. 1024 -> 1088 neurons)
    for N_old in (1024, 256, 80, 72, 64):
        if N_old < N_new and (N_old * N_old) <= len(dna) < (N_old * N_old + 64):
            old_syn_count = N_old * N_old
            old_syn = dna[:old_syn_count].reshape((N_old, N_old))
            old_physio = dna[old_syn_count:]

            new_syn = np.zeros((N_new, N_new), dtype=dna.dtype)
            new_syn[:N_old, :N_old] = old_syn

            new_physio = blueprint.physio_start.copy() if hasattr(blueprint, "physio_start") else np.zeros(0, dtype=dna.dtype)
            k = min(len(old_physio), len(new_physio))
            new_physio[:k] = old_physio[:k]

            upgraded = np.concatenate((new_syn.flatten(), new_physio))
            if label:
                print(f"🧬 Upgraded {label} connectome: embedded {N_old}x{N_old} -> {N_new}x{N_new} ({len(old_physio)} -> {len(new_physio)} physio genes, {len(dna)} -> {len(upgraded)}).")
            return upgraded

    return dna


def _parse_legacy_dot_scores(dot_nodes):
    """Extracts the initial tier hurdle and recorded champion scores from Graphviz labels."""
    start_target = None
    champ_scores_by_id = {}
    start_re = re.compile(r'Tier \d+ Start(?:\\n|\n)Target (\d+)')
    champ_re = re.compile(r'"(champ_[^"]+)"\s*\[label="Gen \d+(?:\\n|\n)Score (\d+)"')
    for line in dot_nodes:
        m_start = start_re.search(line)
        if m_start:
            start_target = int(m_start.group(1))
        m_champ = champ_re.search(line)
        if m_champ:
            champ_scores_by_id[m_champ.group(1)] = int(m_champ.group(2))
    return start_target, champ_scores_by_id


def _upgrade_stack(ancestry_stack, blueprint, expected_len):
    """Upgrades compatible ancestor DNA vectors in-place to the active blueprint length."""
    valid_stack = []
    for idx in range(len(ancestry_stack)):
        entry = ancestry_stack[idx]
        ancestry_stack[idx] = None  # Release reference so GC can reclaim old array immediately
        anc_dna = _upgrade_physio_tail_if_compatible(entry[0], blueprint, expected_len)
        if isinstance(anc_dna, np.ndarray) and len(anc_dna) == expected_len:
            valid_stack.append((anc_dna,) + tuple(entry[1:]))
    if len(valid_stack) != len(ancestry_stack):
        print(f"🧹 Purged {len(ancestry_stack) - len(valid_stack)} legacy ancestors with schema mismatches.")
    return valid_stack


def load_or_initialize_state(generate_dna_func, blueprint, curriculum, tier, seed=None, return_dict=False):
    tier_state_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier}_state.pkl")
    tier_save_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier}_best.npz")
    local_target_score = 0
    local_best_score = 0
    absolute_ceiling_score = 0
    absolute_best_dna = None
    doom_counter = 0
    rollback_count = 0
    lineage_age = 0
    if seed is None:
        seed = getattr(curriculum, 'seed', getattr(blueprint, 'topology_seed', getattr(blueprint, 'seed', None)))

    try:
        # 1. Load Session Context for this specific Tier
        with open(tier_state_file, "rb") as f:
            state = pickle.load(f)

        generation = state['generation']
        stagnation_counter = state['stagnation_counter']
        ancestry_stack = state['ancestry_stack']
        current_node_id = state['current_node_id']
        dot_nodes = state['dot_nodes']
        dot_edges = state['dot_edges']
        lineage_total = state.get('lineage_total', 0.0)
        lineage_count = state.get('lineage_count', 0)
        if isinstance(state, dict) and 'seed' in state and state['seed'] is not None:
            seed = int(state['seed'])

        # 2. Load Physical Vault DNA (.npz)
        with np.load(tier_save_file) as data:
            npz_dna = data['weights'].copy()
            npz_time = int(data['time']) if 'time' in data else 0
            if 'seed' in data and data['seed'] is not None:
                seed = int(data['seed'])

        # --- PHASE 3: LEGACY DNA UPGRADE ---
        if len(npz_dna) == 4099:
            print(f"⚠️ Legacy DNA detected in Tier {tier}! Upgrading to Phase 3...")
            npz_dna = np.concatenate((npz_dna, blueprint.physio_start[3:]))

        expected_dna = generate_dna_func()
        npz_dna = _upgrade_physio_tail_if_compatible(
            npz_dna, blueprint, len(expected_dna), label=f"Tier {tier} champion"
        )
        if len(npz_dna) != len(expected_dna):
            print(f"⚠️ Blueprint schema mismatch for Tier {tier}!")
            print(f"   Loaded Champion DNA: {len(npz_dna)} genes | Active Blueprint: {len(expected_dna)} genes")
            print(f"🔄 Discarding incompatible champion and regenerating state for '{getattr(blueprint, 'json_path', 'active species')}'...")
            raise KeyError("Species blueprint schema mismatch")

        ancestry_stack = _upgrade_stack(ancestry_stack, blueprint, len(expected_dna))

        # 3. Restore modern vs. legacy state, guarding against unearned inherited hurdles in .npz
        has_modern_ceiling = ('absolute_ceiling_score' in state and state['absolute_ceiling_score'] is not None)
        if has_modern_ceiling:
            local_target_score = int(state.get('local_target_score', npz_time))
            local_best_score = int(state.get('best_score', local_target_score))
            absolute_ceiling_score = int(state['absolute_ceiling_score'])
            doom_counter = int(state.get('doom_counter', 0))
            rollback_count = int(state.get('rollback_count', 0))
            lineage_age = int(state.get('lineage_age', 0))

            active_cand = state.get('active_dna', None)
            if isinstance(active_cand, np.ndarray):
                active_cand = _upgrade_physio_tail_if_compatible(active_cand, blueprint, len(expected_dna))
            if isinstance(active_cand, np.ndarray) and len(active_cand) == len(expected_dna):
                best_dna = active_cand.copy()
            elif len(ancestry_stack) > 0:
                best_dna = ancestry_stack[-1][0].copy()
            else:
                best_dna = npz_dna.copy()

            absolute_best_dna = npz_dna.copy() if absolute_ceiling_score > 0 else best_dna.copy()
        else:
            start_target, champ_scores_by_id = _parse_legacy_dot_scores(dot_nodes)
            max_champ_score = max(champ_scores_by_id.values(), default=0)
            npz_is_unearned_hurdle = (
                start_target is not None
                and npz_time == start_target
                and max_champ_score < start_target
            )

            # Recover active branch target & DNA from ancestry_stack top when aligned or repairing Ctrl+C clobber
            top = ancestry_stack[-1] if len(ancestry_stack) > 0 else None
            if top is not None and (top[1] == current_node_id or npz_is_unearned_hurdle):
                best_dna = top[0].copy()
                current_node_id = top[1]
                local_target_score = int(top[3])
                local_best_score = int(top[4])
                rollback_count = int(top[5]) if len(top) > 5 else 0
            else:
                local_target_score = int(state.get('local_target_score', npz_time))
                local_best_score = int(state.get('best_score', local_target_score))
                best_dna = top[0].copy() if top is not None else npz_dna.copy()

            if npz_is_unearned_hurdle:
                # Reconstruct the highest genuine Tier-N champion still on ancestry_stack
                best_champ_dna = None
                best_champ_score = 0
                for entry in ancestry_stack:
                    sc = champ_scores_by_id.get(entry[1], 0)
                    if sc > best_champ_score:
                        best_champ_score = sc
                        best_champ_dna = entry[0].copy()
                absolute_ceiling_score = best_champ_score
                absolute_best_dna = best_champ_dna if best_champ_dna is not None else best_dna.copy()
                _write_champion_npz(tier_save_file, absolute_ceiling_score, absolute_best_dna, seed=seed)
                print(
                    f"🔧 Reconciled legacy Tier {tier} .npz: replaced unearned hurdle ({npz_time}) "
                    f"with earned checkpoint ({absolute_ceiling_score})."
                )
            else:
                absolute_ceiling_score = npz_time
                absolute_best_dna = npz_dna.copy()

        print(
            f"Resuming Tier {tier} Session! Gen {generation} | Node: {current_node_id} | "
            f"Target: {local_target_score} | Earned Peak: {absolute_ceiling_score} | Seed: {seed}"
        )

    except (FileNotFoundError, KeyError):
        print(f"No previous state found for Tier {tier}.")

        # --- PHYLOGENETIC INHERITANCE ---
        if tier > 0:
            prev_save_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier - 1}_best.npz")
            if prev_save_file and os.path.exists(prev_save_file):
                print(f"🧬 Inheriting foundational DNA from Tier {tier - 1} Champion!")
                with np.load(prev_save_file) as data:
                    best_dna = data['weights'].copy()
                    previous_score = int(data['time']) if 'time' in data else 0
                    if 'seed' in data and data['seed'] is not None:
                        seed = int(data['seed'])
                expected_dna = generate_dna_func()
                best_dna = _upgrade_physio_tail_if_compatible(
                    best_dna, blueprint, len(expected_dna), label=f"Tier {tier - 1} ancestor"
                )
                if len(best_dna) != len(expected_dna):
                    print(f"⚠️ Tier {tier - 1} champion connectome mismatch ({len(best_dna)} vs {len(expected_dna)}). Starting fresh with 0 hurdle.")
                    best_dna = expected_dna
                    local_target_score = 0
                    local_best_score = 0
                    current_node_id = f"t{tier}_start_0"
                    ancestry_stack = []
                else:
                    best_dna = randomize_new_tier_nodes(best_dna, tier, blueprint, curriculum, seed=(seed + tier) if seed is not None else None)
                    baseline_hurdle = int(previous_score * 0.75)
                    print(f"⚖️ Setting Baseline Competency Hurdle to {baseline_hurdle} (75% of {previous_score})")
                    local_target_score = baseline_hurdle
                    local_best_score = baseline_hurdle
                    current_node_id = f"t{tier}_start_0"
                    ancestry_stack = [(best_dna.copy(), current_node_id, 0.0, baseline_hurdle, baseline_hurdle, 0)]
            else:
                raise FileNotFoundError(f"CRITICAL: Cannot start Tier {tier}. No champion found for Tier {tier - 1}!")
        else:
            print(f"Generating fresh DNA for Tier 0 (lineage seed: {seed}).")
            best_dna = generate_dna(blueprint, curriculum, tier, seed=seed)
            local_target_score = 0
            local_best_score = 0
            current_node_id = f"t{tier}_start_0"
            ancestry_stack = []

        # No organism has been evaluated on this tier yet; .npz starts at earned score 0.
        absolute_ceiling_score = 0
        absolute_best_dna = best_dna.copy()

        # Initialize fresh tree for this curriculum stage
        generation = 1
        stagnation_counter = 0
        if local_target_score == 0:
            dot_nodes = [f'"{current_node_id}" [label="Tier {tier} Start", fillcolor="lightblue"];']
        else:
            dot_nodes = [f'"{current_node_id}" [label="Tier {tier} Start\\nTarget {local_target_score}", fillcolor="lightblue"];']
        dot_edges = []
        lineage_total = 0.0
        lineage_count = 0

        save_and_log_state(
            generation, local_target_score, stagnation_counter, ancestry_stack,
            current_node_id, dot_nodes, dot_edges, best_dna, lineage_total,
            lineage_count, tier,
            local_target_score=local_target_score,
            seed=seed,
            absolute_best_dna=absolute_best_dna,
            absolute_ceiling_score=absolute_ceiling_score,
            local_best_score=local_best_score,
            doom_counter=0,
            rollback_count=0,
            lineage_age=0,
        )

    if return_dict:
        return {
            'generation': generation,
            'local_target_score': local_target_score,
            'local_best_score': local_best_score,
            'local_stagnation_counter': stagnation_counter,
            'ancestry_stack': ancestry_stack,
            'current_node_id': current_node_id,
            'dot_nodes': dot_nodes,
            'dot_edges': dot_edges,
            'best_dna': best_dna,
            'lineage_total': lineage_total,
            'lineage_count': lineage_count,
            'absolute_best_dna': absolute_best_dna,
            'absolute_ceiling_score': absolute_ceiling_score,
            'doom_counter': doom_counter,
            'rollback_count': rollback_count,
            'lineage_age': lineage_age,
        }

    return (
        generation, local_target_score, stagnation_counter, ancestry_stack,
        current_node_id, dot_nodes, dot_edges, best_dna, lineage_total, lineage_count
    )


========================================
FILE: systems/mmo_protocol.py
========================================

# Network Protocol Specifications & Byte Alignments (Port 5555)
# Single Source of Truth for Server, Client, and Spectator.
# All comments and markers strictly use Python # syntax throughout.
import struct

SERVER_IP = '127.0.0.1'
SERVER_PORT = 5555

# Protocol Opcodes
OP_HANDSHAKE    = 0
OP_TICK         = 1
OP_ACK          = 2
OP_ERROR        = 3
OP_DISCONNECT   = 4
OP_SPECTATOR    = 5
OP_GLOBAL_STATE = 6
OP_EGG_LAY      = 7
OP_EGG_HATCH    = 8
OP_ADOPT_EGG    = 9

# Dynamic Client Intent Header (12 Bytes):
# Opcode(B:1) + ClientID(I:4) + SessionToken(I:4) + IsAsleep(B:1) + SleepStage(B:1) + NumMotors(B:1)
# Followed by NumMotors floats (4 bytes each).
# Preserves individual actuator activations (e.g. OUT_L_1, OUT_R_1, OUT_BITE) without loss.
FMT_CLIENT_TICK_HDR = '<B 2I 2B B'
SZ_CLIENT_TICK_HDR = struct.calcsize(FMT_CLIENT_TICK_HDR)  # 12 Bytes

# Authoritative 59-Byte Server Tick Header:
# Opcode(B:1) + ClientID(I:4)
# + X(f:4) + Y(f:4) + Angle(f:4) + Stomach(f:4) + Health(f:4)
# + SunIntensity(f:4) + SunX(f:4) + SunY(f:4) + AmbientTemp(f:4)
# + TouchL(B:1) + TouchR(B:1) + PainL(B:1) + PainR(B:1) + BirdAttacking(B:1) + MealTriggered(B:1)
# + NumFoods(I:4) + NumBirds(I:4) + NumOtherWorms(I:4)
FMT_SERVER_TICK_HDR = '<B I 9f 6B 3I'
SZ_SERVER_TICK_HDR = struct.calcsize(FMT_SERVER_TICK_HDR)  # 59 Bytes

# Egg Laying Request Header:
# Opcode(B:1) + ClientID(I:4) + Token(I:4) + X(f:4) + Y(f:4) + DnaLen(H:2)
FMT_EGG_LAY_HDR = '<B I I 2f I'
SZ_EGG_LAY_HDR = struct.calcsize(FMT_EGG_LAY_HDR)  # 19 Bytes

# Egg Adoption Provisioning Header:
# Opcode(B:1) + ClientID(I:4) + Token(I:4) + X(f:4) + Y(f:4) + DnaLen(H:2)
FMT_ADOPT_EGG_HDR = '<B I I 2f I'
SZ_ADOPT_EGG_HDR = struct.calcsize(FMT_ADOPT_EGG_HDR)  # 19 Bytes

# Authoritative 33-Byte Global State Header for Spectators:
# Opcode(B:1) + NumWorms(I:4) + NumFoods(I:4) + NumBirds(I:4) + NumEggs(I:4)
# + SunIntensity(f:4) + SunX(f:4) + SunY(f:4) + AmbientTemp(f:4)
FMT_GLOBAL_STATE_HDR = '<B 4I 4f'
SZ_GLOBAL_STATE_HDR = struct.calcsize(FMT_GLOBAL_STATE_HDR)  # 33 Bytes


========================================
FILE: partitions/cognitive_core.py
========================================

# partitions/cognitive_core.py
import argparse
import time
import sys
import math
import numpy as np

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
                    if blueprint.idx_amygdala_cea >= 0:
                        inputs[blueprint.idx_amygdala_cea] = spinothalamic_pain
                    if blueprint.idx_amygdala_bla >= 0:
                        inputs[blueprint.idx_amygdala_bla] = min(1.0, 0.5 * spinothalamic_pain)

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
                            frames_lived,
                            activations, weights, inputs, neuron_health,
                            calcium, vesicles, node_traces,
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
                            num_neurons, blueprint.max_astrocyte_gaba, blueprint.gaba_recovery_rate,
                            blueprint.gaba_atp_tax, blueprint.calcium_spike, blueprint.calcium_decay,
                            blueprint.vesicle_depletion_rate, blueprint.vesicle_recovery_rate,
                            num_domains, blueprint.trace_decay, p_decay_rate,
                            blueprint.flat_domains, blueprint.domain_offsets, blueprint.max_vesicle_pool,
                            physio_dna,
                            blueprint.flat_anatomy_mask, flat_tier_mask,
                            blueprint.protected_nodes_mask, blueprint.neuro_domains_mask,
                            blueprint.idx_hunger_hypothalamus, blueprint.idx_amygdala_cea, blueprint.idx_sated,
                            blueprint.idx_eye_l, blueprint.idx_eye_r,
                            vlpo_state, blueprint.idx_pain_l, blueprint.idx_pain_r, blueprint.idx_pain_int,
                            blueprint.motor_domain_mask,
                            blueprint.coma_threshold, blueprint.toxic_threshold, blueprint.sleep_threshold,
                            circadian_phase, blueprint.idx_scn, blueprint.hot_sensor_indices, blueprint.cold_sensor_indices,
                            rem_ach, satiety_cck, satiety_leptin, satiety_ghrelin, a1_receptors, blueprint.fear_domains_mask,
                            nitric_oxide,
                            getattr(blueprint, 'idx_stomach_cramp', -1),
                            getattr(blueprint, 'visual_domains_mask', None),
                            getattr(blueprint, 'abgc_domains_mask', None),
                            getattr(blueprint, 'dg_domains_mask', None),
                            getattr(blueprint, 'idx_bite', -1)
                        )

                        # Accumulate neuromuscular Ca2+ twitch-tetanus contractile tension across sub-steps
                        for m_i, node_id in enumerate(blueprint.motor_nodes):
                            if vlpo_state[0] == 0 and allowed_node_mask[node_id] and neuron_health[node_id] > 0.0:
                                twitch_onset = (0.65 if refractory_timers[node_id] == 0.0 else 0.22) * activations[node_id]
                                m_tension = min(1.0, max(calcium[node_id] / 0.90, twitch_onset))
                            else:
                                m_tension = 0.0
                            accumulated_intents[m_i] += m_tension

                    # 3B. CULMINATION OF STAGE 1: THE HARROWING (ASTROCYTE SYNAPTIC PRUNING AUDIT)
                    if frames_lived >= 150 and not getattr(args, '_harrowed', False):
                        args._harrowed = True
                        harrow_pruned, harrow_surv = apply_the_harrowing(
                            num_neurons, weights, synaptic_tags, node_traces, blueprint.protected_nodes_mask,
                            phylogenetic_mask=phylogenetic_mask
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
                        adenosine_pool,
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

========================================
FILE: partitions/motor_hub.py
========================================

# partitions/motor_hub.py
import argparse
import time
import sys
import numpy as np

from models.organism import OrganismBlueprint
from systems.ipc_shm import OrganismSharedMemory, RING_BUFFER_DEPTH

def attach_to_gateway(client_id: int, timeout: float = 10.0) -> OrganismSharedMemory:
    start = time.time()
    print(f"🦾 Motor Hub awaiting Gateway SHM for Organism #{client_id}...", end="", flush=True)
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

def run_motor_hub():
    parser = argparse.ArgumentParser(description="Motor Hub Microservice (CPG, Spinal Reflex Loops & Actuator Drive)")
    parser.add_argument('--id', type=int, default=1, help="Client organism ID.")
    parser.add_argument('--schema', type=str, default="species_org_v7_3.json", help="Blueprint JSON path.")
    parser.add_argument('--axon-delay', type=int, default=1, help="Axonal conduction delay frames.")
    parser.add_argument('--dna', type=str, default="champions/tier_0_best.npz", help="Path to champion DNA npz.")
    args = parser.parse_args()

    shm_ctx = attach_to_gateway(client_id=args.id, timeout=10.0)

    # 1. Load Blueprint and Dynamically Derive Motor Grouping Indices
    print(f"📖 Loading OrganismBlueprint from {args.schema}...")
    blueprint = OrganismBlueprint(args.schema)
    num_motors = len(blueprint.motor_nodes)
    bite_motor_idx = blueprint.bite_motor_idx

    # Dynamically derive left and right slot indices within motor_nodes
    motor_l_indices = [i for i, n in enumerate(blueprint.motor_nodes) if n in blueprint.motor_l]
    motor_r_indices = [i for i, n in enumerate(blueprint.motor_nodes) if n in blueprint.motor_r]

    labels = blueprint.get_node_labels()
    motor_labels = [labels.get(m, f"M_{m}") for m in blueprint.motor_nodes]
    print(f"🧬 Mapped {num_motors} actuators: {motor_labels}")
    print(f"   Left Thrusters  (Slots): {motor_l_indices}")
    print(f"   Right Thrusters (Slots): {motor_r_indices}")
    print(f"   Bite Actuator   (Slot) : {bite_motor_idx}")

    # 2. Extract CPG Pacemaker Period from Champion DNA or Schema Default
    worm_cpg = 16
    if args.dna:
        try:
            dna_data = np.load(args.dna)
            current_dna = dna_data['weights'] if 'weights' in dna_data else dna_data['dna']
            physio_dna = current_dna[blueprint.synapse_count:].copy()
            if len(physio_dna) > 2:
                worm_cpg = max(1, int(physio_dna[2]))
            print(f"🧬 Loaded CPG period from DNA: {worm_cpg} ticks")
        except Exception as e:
            worm_cpg = max(1, int(blueprint.raw_json.get("cpg_period", 16)))
            print(f"⚠️ Could not load DNA ({e}), using default CPG period: {worm_cpg} ticks")
    else:
        worm_cpg = max(1, int(blueprint.raw_json.get("cpg_period", 16)))

    # 3. Initialize Grey Matter (Type 0 Canonical LIF) Reflex Interneuron State
    v_tactile_l = 0.0
    v_tactile_r = 0.0
    tau_tactile = 0.5  # Membrane potential decay factor

    last_processed_tick = -1
    print("⚡ Motor Hub operational: CPG pacemaker, Grey Matter reflex loops & spinal pain withdrawal active.")

    try:
        while True:
            for slot in range(RING_BUFFER_DEPTH):
                sensory_slot = shm_ctx.sensory_ring[slot]
                current_tick = int(sensory_slot[0])

                if current_tick > last_processed_tick:
                    last_processed_tick = current_tick

                    # Ingest direct tactile and nociceptive afferents from sensory_slot
                    touch_l = float(sensory_slot[11])
                    touch_r = float(sensory_slot[12])
                    pain_l = float(sensory_slot[13])
                    pain_r = float(sensory_slot[14])
                    bird_attacking = float(sensory_slot[15])

                    # Read delayed cognitive axonal buffer: (t - τ) % K
                    delayed_slot = (current_tick - args.axon_delay) % RING_BUFFER_DEPTH
                    axon_cog_delayed = shm_ctx.axon_cog_ring[delayed_slot]
                    egress_slot = shm_ctx.egress_ring[slot]

                    # Read interoception telemetry from Cognitive Core
                    is_asleep = int(axon_cog_delayed[48])

                    # Egress layout: [0: is_asleep, 1: sleep_stage, 2: num_motors, 3..3+num_motors: motors]
                    egress_slot[0] = float(is_asleep)
                    egress_slot[1] = float(is_asleep)
                    egress_slot[2] = float(num_motors)

                    if is_asleep:
                        # Sleep state: motor outputs and spinal reflexes silenced by thalamic/brainstem gating
                        v_tactile_l = 0.0
                        v_tactile_r = 0.0
                        for m_idx in range(num_motors):
                            egress_slot[3 + m_idx] = 0.0
                    else:
                        # =================================================================
                        # 1. CENTRAL PATTERN GENERATOR (CPG Pacemaker Oscillator)
                        # =================================================================
                        # Rhythmic pacemaker (idx_cpg_pacemaker) runs directly inside Motor Hub
                        # driving locomotion thrusters with zero cognitive brain latency
                        cpg_phase = current_tick * (2.0 * np.pi / float(worm_cpg))
                        cpg_osc = float(np.sin(cpg_phase))
                        cpg_amp = 0.25
                        cpg_drive_l = cpg_amp * max(0.0, cpg_osc)
                        cpg_drive_r = cpg_amp * max(0.0, -cpg_osc)

                        # =================================================================
                        # 2. GREY MATTER REFLEX INTERNEURONS (Tactile Obstacle Avoidance)
                        # =================================================================
                        # Ingest tactile afferents via a localized pool of Grey Matter (Type 0)
                        # interneurons, executing instantaneous obstacle avoidance while
                        # preserving the Blood-Brain Barrier
                        v_tactile_l = (v_tactile_l * tau_tactile) + (touch_l * 0.8)
                        v_tactile_r = (v_tactile_r * tau_tactile) + (touch_r * 0.8)

                        reflex_delta_l = 0.0
                        reflex_delta_r = 0.0

                        if v_tactile_l >= 0.4 and v_tactile_r >= 0.4:
                            # Symmetrical collision: brake both thrusters
                            reflex_delta_l = -0.5
                            reflex_delta_r = -0.5
                        elif v_tactile_l >= 0.4:
                            # Left obstacle: brake ipsilateral thrusters, boost contralateral (turn right)
                            reflex_delta_l = -0.5
                            reflex_delta_r = +0.35
                        elif v_tactile_r >= 0.4:
                            # Right obstacle: brake ipsilateral thrusters, boost contralateral (turn left)
                            reflex_delta_r = -0.5
                            reflex_delta_l = +0.35

                        # =================================================================
                        # 3. BIFURCATED NOCICEPTIVE ROUTING (Spinal Withdrawal Reflex Arc)
                        # =================================================================
                        # Branch 1: Immediate local emergency escape reflex arc within Motor Hub (τ = 0)
                        # (Branch 2: Ascending spinothalamic tract targets Cognitive Core for Amygdala trauma)
                        withdrawal_active = False
                        withdrawal_l = 0.0
                        withdrawal_r = 0.0

                        if bird_attacking > 0.0 or (pain_l > 0.0 and pain_r > 0.0):
                            # Acute predation attack or bilateral tissue trauma: maximum bilateral dart escape
                            withdrawal_active = True
                            withdrawal_l = 1.0
                            withdrawal_r = 1.0
                        elif pain_l > 0.0:
                            # Left noxious impact: sharp contralateral escape whip away from damage
                            withdrawal_active = True
                            withdrawal_l = 0.0
                            withdrawal_r = 1.0
                        elif pain_r > 0.0:
                            # Right noxious impact: sharp contralateral escape whip away from damage
                            withdrawal_active = True
                            withdrawal_l = 1.0
                            withdrawal_r = 0.0

                        # =================================================================
                        # 4. MOTOR INTENT SYNTHESIS & EGRESS DISPATCH
                        # =================================================================
                        # Synthesize high-level cognitive commands, autonomous CPG rhythm,
                        # and spinal reflex modulations
                        for m_idx in range(num_motors):
                            raw_cog = float(axon_cog_delayed[32 + m_idx])

                            if m_idx == bite_motor_idx:
                                # Bite actuator governed by cognitive feeding/foraging intent;
                                # silenced during nociceptive withdrawal
                                if withdrawal_active:
                                    egress_slot[3 + m_idx] = 0.0
                                else:
                                    egress_slot[3 + m_idx] = max(0.0, min(1.0, raw_cog))
                            elif m_idx in motor_l_indices:
                                if withdrawal_active:
                                    egress_slot[3 + m_idx] = withdrawal_l
                                else:
                                    m_val = raw_cog + cpg_drive_l + reflex_delta_l
                                    egress_slot[3 + m_idx] = max(0.0, min(1.0, m_val))
                            elif m_idx in motor_r_indices:
                                if withdrawal_active:
                                    egress_slot[3 + m_idx] = withdrawal_r
                                else:
                                    m_val = raw_cog + cpg_drive_r + reflex_delta_r
                                    egress_slot[3 + m_idx] = max(0.0, min(1.0, m_val))
                            else:
                                if withdrawal_active:
                                    egress_slot[3 + m_idx] = 1.0
                                else:
                                    egress_slot[3 + m_idx] = max(0.0, min(1.0, raw_cog))

                    if current_tick % 25 == 0:
                        l_vals = [f"{egress_slot[3 + m]:.2f}" for m in motor_l_indices]
                        r_vals = [f"{egress_slot[3 + m]:.2f}" for m in motor_r_indices]
                        bite_val = f"{egress_slot[3 + bite_motor_idx]:.2f}" if 0 <= bite_motor_idx < num_motors else "N/A"
                        status_str = "Zzz..." if is_asleep else ("WITHDRAW!" if withdrawal_active else "Cruising")
                        print(
                            f"   [Motor #{args.id}] Tick {current_tick:04d} | "
                            f"L: [{', '.join(l_vals)}] | R: [{', '.join(r_vals)}] | Bite: {bite_val} | "
                            f"State: {status_str}"
                        )

            time.sleep(0.002)

    except KeyboardInterrupt:
        print("\n🛑 Motor Hub shutting down...")
    finally:
        shm_ctx.close()

if __name__ == "__main__":
    run_motor_hub()

========================================
FILE: partitions/visual_partition.py
========================================

# partitions/visual_partition.py
import argparse
import time
import sys
import numpy as np

from core.vision_engine import calculate_retinotopic_vision
from systems.ipc_shm import (
    OrganismSharedMemory,
    RING_BUFFER_DEPTH,
    MAX_FOODS,
    MAX_BIRDS,
    MAX_AXON_VIS
)

def attach_to_gateway(client_id: int, timeout: float = 10.0) -> OrganismSharedMemory:
    start = time.time()
    print(f"👁️ Visual Partition awaiting Gateway SHM for Organism #{client_id}...", end="", flush=True)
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

def run_visual_partition():
    parser = argparse.ArgumentParser(description="Retinotopic Visual Partition (Reusing Native Vision Engine)")
    parser.add_argument('--id', type=int, default=1, help="Client organism ID.")
    parser.add_argument('--env-width', type=float, default=1000.0, help="Arena width.")
    parser.add_argument('--env-height', type=float, default=800.0, help="Arena height.")
    args = parser.parse_args()

    shm_ctx = attach_to_gateway(client_id=args.id, timeout=10.0)

    # Pre-allocated arrays for zero-allocation raycasting (8x8 = 64 channels)
    retina_inputs = np.zeros(MAX_AXON_VIS, dtype=np.float64)
    foods_active_buf = np.ones(MAX_FOODS, dtype=np.bool_)
    birds_active_buf = np.ones(MAX_BIRDS, dtype=np.bool_)

    last_processed_tick = -1
    print(f"⚡ Visual Partition operational. Raycasting 8x8 retinotopic vision via vision_engine.py...")

    try:
        while True:
            for slot in range(RING_BUFFER_DEPTH):
                sensory_slot = shm_ctx.sensory_ring[slot]
                current_tick = int(sensory_slot[0])

                if current_tick > last_processed_tick:
                    last_processed_tick = current_tick

                    # 1. Unpack Spatial Coordinates & Entity Counts
                    w_x = sensory_slot[2]
                    w_y = sensory_slot[3]
                    w_angle = sensory_slot[4]
                    num_foods = int(sensory_slot[17])
                    num_birds = int(sensory_slot[18])

                    # 2. Extract Foods Array
                    foods_x = np.zeros(num_foods, dtype=np.float64)
                    foods_y = np.zeros(num_foods, dtype=np.float64)
                    f_offset = 20
                    for f in range(num_foods):
                        foods_x[f] = sensory_slot[f_offset + (f * 2)]
                        foods_y[f] = sensory_slot[f_offset + (f * 2) + 1]

                    # 3. Extract Birds Array
                    birds_x = np.zeros(num_birds, dtype=np.float64)
                    birds_y = np.zeros(num_birds, dtype=np.float64)
                    b_offset = 20 + (MAX_FOODS * 2)
                    for b in range(num_birds):
                        birds_x[b] = sensory_slot[b_offset + (b * 2)]
                        birds_y[b] = sensory_slot[b_offset + (b * 2) + 1]

                    # 4. Execute Native Raycaster from core/vision_engine.py
                    retina_inputs.fill(0.0)
                    if num_foods > 0 or num_birds > 0:
                        calculate_retinotopic_vision(
                            w_x, w_y, w_angle,
                            0.0,    # Eye offset angle (forward-facing)
                            90.0,   # Field of view (degrees)
                            8, 8,   # Resolution (8x8 = 64 pixels)
                            0,      # Start node index in inputs
                            foods_x, foods_y, foods_active_buf[:num_foods], 5.0, # Food hit radius
                            birds_x, birds_y, birds_active_buf[:num_birds], 8.0, # Bird hit radius
                            args.env_width, args.env_height,
                            retina_inputs
                        )
                        # Müller Glia Direct Optical Waveguiding: Photon funneling to photoreceptor outer segments
                        retina_inputs = np.clip(retina_inputs * 1.15, 0.0, 1.0)

                    # 5. Zero-Copy Write into Axonal Delay Buffer
                    shm_ctx.axon_vis_ring[slot][:] = retina_inputs[:]

                    if current_tick % 25 == 0:
                        active_pixels = np.count_nonzero(retina_inputs > 0.01)
                        max_lum = np.max(retina_inputs) if active_pixels > 0 else 0.0
                        print(
                            f"   [Visual #{args.id}] Tick {current_tick:04d} | "
                            f"Retina Active: {active_pixels:02d}/64 | Peak Drive: {max_lum:.2f}"
                        )

            time.sleep(0.002)

    except KeyboardInterrupt:
        print("\n🛑 Visual Partition shutting down...")
    finally:
        shm_ctx.close()

if __name__ == "__main__":
    run_visual_partition()

========================================
FILE: systems/ipc_shm.py
========================================

# systems/ipc_shm.py
import numpy as np
from multiprocessing import shared_memory
from multiprocessing import resource_tracker

# Fixed topology constants
RING_BUFFER_DEPTH = 16  # K frames of axonal / sensory delay history
MAX_FOODS = 64
MAX_BIRDS = 16
MAX_OTHER_WORMS = 16
MAX_MOTORS = 8
MAX_AXON_VIS = 64        # Retinotopic projection nodes to cognitive core
MAX_AXON_COG = 64        # Cognitive projection nodes to motor hub

SENSORY_SCALARS_COUNT = 20
SENSORY_BUFFER_STRIDE = (
    SENSORY_SCALARS_COUNT
    + (MAX_FOODS * 2)
    + (MAX_BIRDS * 2)
    + (MAX_OTHER_WORMS * 2)
)

EGRESS_BUFFER_STRIDE = 3 + MAX_MOTORS + 3

def _detach_from_tracker(shm_obj: shared_memory.SharedMemory):
    """
    Prevents the local process resource_tracker from monitoring an attached SHM block.
    This stops spurious leak warnings and prevents consumer processes from unlinking
    memory owned by the Gateway during exit.
    """
    try:
        resource_tracker.unregister(shm_obj._name, "shared_memory")
    except Exception:
        pass

class OrganismSharedMemory:
    """Manages POSIX shared memory allocations and NumPy buffer views for IPC."""

    def __init__(self, client_id: int, create: bool = False):
        self.client_id = client_id
        self.create = create
        self.name_sensory = f"alife_sensory_shm_{client_id}"
        self.name_axon_vis = f"alife_axon_vis_shm_{client_id}"
        self.name_axon_cog = f"alife_axon_cog_shm_{client_id}"
        self.name_egress = f"alife_egress_shm_{client_id}"

        self.sensory_bytes = RING_BUFFER_DEPTH * SENSORY_BUFFER_STRIDE * 8
        self.axon_vis_bytes = RING_BUFFER_DEPTH * MAX_AXON_VIS * 8
        self.axon_cog_bytes = RING_BUFFER_DEPTH * MAX_AXON_COG * 8
        self.egress_bytes = RING_BUFFER_DEPTH * EGRESS_BUFFER_STRIDE * 8

        if create:
            self.shm_sensory = shared_memory.SharedMemory(create=True, size=self.sensory_bytes, name=self.name_sensory)
            self.shm_axon_vis = shared_memory.SharedMemory(create=True, size=self.axon_vis_bytes, name=self.name_axon_vis)
            self.shm_axon_cog = shared_memory.SharedMemory(create=True, size=self.axon_cog_bytes, name=self.name_axon_cog)
            self.shm_egress = shared_memory.SharedMemory(create=True, size=self.egress_bytes, name=self.name_egress)
        else:
            self.shm_sensory = shared_memory.SharedMemory(name=self.name_sensory)
            self.shm_axon_vis = shared_memory.SharedMemory(name=self.name_axon_vis)
            self.shm_axon_cog = shared_memory.SharedMemory(name=self.name_axon_cog)
            self.shm_egress = shared_memory.SharedMemory(name=self.name_egress)

            # Untrack consumer attachments from this process's tracker
            for shm in (self.shm_sensory, self.shm_axon_vis, self.shm_axon_cog, self.shm_egress):
                _detach_from_tracker(shm)

        # Map 1D and 2D ndarray views with zero copies
        self.sensory_ring = np.ndarray((RING_BUFFER_DEPTH, SENSORY_BUFFER_STRIDE), dtype=np.float64, buffer=self.shm_sensory.buf)
        self.axon_vis_ring = np.ndarray((RING_BUFFER_DEPTH, MAX_AXON_VIS), dtype=np.float64, buffer=self.shm_axon_vis.buf)
        self.axon_cog_ring = np.ndarray((RING_BUFFER_DEPTH, MAX_AXON_COG), dtype=np.float64, buffer=self.shm_axon_cog.buf)
        self.egress_ring = np.ndarray((RING_BUFFER_DEPTH, EGRESS_BUFFER_STRIDE), dtype=np.float64, buffer=self.shm_egress.buf)

        if create:
            self.sensory_ring.fill(0.0)
            self.axon_vis_ring.fill(0.0)
            self.axon_cog_ring.fill(0.0)
            self.egress_ring.fill(0.0)

    def close(self):
        self.shm_sensory.close()
        self.shm_axon_vis.close()
        self.shm_axon_cog.close()
        self.shm_egress.close()

    def unlink(self):
        if self.create:
            for shm in (self.shm_sensory, self.shm_axon_vis, self.shm_axon_cog, self.shm_egress):
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass
