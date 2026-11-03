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
