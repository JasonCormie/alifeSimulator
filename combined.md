
========================================
FILE: client.py
========================================

import time
import socket
import struct
import argparse
import numpy as np
import json
import secrets
import traceback
import math
from numba import njit
from numba.typed import List
from core.physiology_engine import brain_step
from core.physics_engine import calculate_olfactory_signals
from models.organism import OrganismBlueprint, IDX_LEARN_RATE

# --- NETWORK PROTOCOL DEFS ---
SERVER_IP = '127.0.0.1' 
SERVER_PORT = 5555

OP_HANDSHAKE = 0
OP_TICK = 1
OP_ACK = 2
OP_ERROR = 3
OP_DISCONNECT = 4

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--id', type=int, default=1)
    parser.add_argument('--dna', type=str, default="champions/tier_0_best.npz")
    parser.add_argument('--schema', type=str, default="species_quad_worm.json")
    args = parser.parse_args()

    # 1. Load Blueprint and Schema
    with open(args.schema, "r") as f:
        schema_str = f.read()
        
    print("🧬 Loading Biological Blueprint...")
    blueprint = OrganismBlueprint(args.schema)
    
    num_neurons = blueprint.num_neurons
    num_domains = len(blueprint.astrocyte_domains)

    # 2. Load DNA (Dynamically using Argparse!)
    print(f"🧬 Loading DNA: {args.dna}")
    dna_data = np.load(args.dna)
    dna = dna_data['weights'] if 'weights' in dna_data else dna_data['dna']
    
    # 3. Split the DNA perfectly (1D Native)
    weights = dna[:blueprint.synapse_count].copy()
    physio_dna = dna[blueprint.synapse_count:].copy()
    # 4. Allocate dynamic memory arrays (Exactly ONCE)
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
    acetylcholine = np.zeros(num_domains, dtype=np.float64)
    melatonin = np.zeros(num_domains, dtype=np.float64)
    coma_counter = np.zeros(1, dtype=np.int64)
    refractory_timers = np.zeros(num_neurons, dtype=np.float64)
    signals = np.zeros(num_neurons, dtype=np.float64)
    adenosine_pool = np.zeros(1, dtype=np.float64)
    metabolic_waste = np.zeros(num_neurons, dtype=np.float64)
    vlpo_state = np.zeros(1, dtype=np.int32)
    stomach = np.zeros(1, dtype=np.float64)
    max_stomach = np.array([blueprint.max_stomach], dtype=np.float64)
    neuron_health = np.ones(blueprint.num_neurons, dtype=np.float32)
    worm_health = 100.0 # Just a tracker for the UI 

    coma_counter = np.zeros(1,dtype=np.int32)

    resurrected_nodes = np.zeros(num_neurons, dtype=np.bool_)
    resurrected_domains = np.zeros(num_neurons, dtype=np.int32)
    allowed_node_mask = np.ones(num_neurons, dtype=np.float64)
    flat_tier_mask = np.ones(num_neurons, dtype=np.float64) 
     
    # Build the fast Numba lookup array for Astrocytes
    node_to_domain = np.zeros(num_neurons, dtype=np.int32)
    for domain_idx, nodes in enumerate(blueprint.astrocyte_domains):
        for node in nodes:
            node_to_domain[node] = domain_idx
            
    neurogenesis_events = List()
    neurogenesis_events.append((0, 0, 0))
    neurogenesis_events.clear() 
    # =================================================================
    # --- NUMBA JIT COMPILER WARMUP ---
    # =================================================================
    print("⚙️ Warming up Neural Engine (Compiling C-Machine Code...)")
    p_decay_rate =  physio_dna[1]
    p_basal_metab = physio_dna[3]
    p_astro_cost = physio_dna[4]
            
    # --- NEW: ENGINE THRESHOLDS ---
    p_coma_thresh = 100.0
    p_seiz_thresh = 1.5
    p_toxic_thresh = 10.0
    # Fire the brain once locally to absorb the lag spike BEFORE connecting
    brain_dead = brain_step(
                    # --- CONTEXT ---
                    False, 0,
                    
                    # --- DYNAMIC STATE ---
                    activations, weights, inputs, neuron_health,
                    calcium, vesicles, traces, node_traces,
                    astrocyte_gaba, ambient_gaba, dopamine, serotonin, norepinephrine, acetylcholine, melatonin, stomach, max_stomach,
                    allowed_node_mask, resurrected_nodes, resurrected_domains, coma_counter,
                    refractory_timers, node_to_domain,
                    signals, blueprint.node_signs,
                    
                    # ---> SLEEP DYNAMICS ARRAYS <---
                    adenosine_pool, metabolic_waste,
                    
                    # --- LOGGING ---
                    neurogenesis_events,
                    
                    # --- BLUEPRINT CONSTANTS ---
                    num_neurons, blueprint.max_astrocyte_gaba, blueprint.gaba_recovery_rate,
                    blueprint.gaba_atp_tax, blueprint.calcium_spike, blueprint.calcium_decay,
                    blueprint.vesicle_depletion_rate, blueprint.vesicle_recovery_rate,
                    num_domains, blueprint.trace_decay, p_decay_rate,
                    blueprint.flat_domains, blueprint.domain_offsets, blueprint.max_vesicle_pool,
                    
                    # --- ENGINE PARAMS ---
                    physio_dna,
                    
                    # --- PHYLOGENETIC MASKS ---
                    blueprint.flat_anatomy_mask, flat_tier_mask,
                    
                    # --- DYNAMIC BIOLOGY MASKS ---
                    blueprint.protected_nodes_mask, blueprint.neuro_domains_mask,
                    blueprint.idx_hunger_hypothalamus, blueprint.idx_amygdala_bla, blueprint.idx_amygdala_cea, blueprint.idx_sated, blueprint.idx_eye_l, blueprint.idx_eye_r,
                    vlpo_state, blueprint.idx_pain_l, blueprint.idx_pain_r, blueprint.idx_pain_int, blueprint.syncytium_adjacency, blueprint.motor_domain_mask,
                    p_coma_thresh, p_seiz_thresh, p_toxic_thresh, blueprint.sleep_threshold
                )
    print("✅ Brain Compiled! Ready for Network connection.")
    # --- HANDSHAKE ---
    session_token = 0
    client_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    print(f"📡 Sending Handshake to Universe ({SERVER_IP}:{SERVER_PORT})...")
    json_bytes = schema_str.encode('utf-8')
    handshake_payload = struct.pack(f'<B I I {len(json_bytes)}s', OP_HANDSHAKE, args.id, len(json_bytes), json_bytes)
    client_socket.sendto(handshake_payload, (SERVER_IP, SERVER_PORT))

    client_socket.settimeout(5.0) 
    try:
        data, _ = client_socket.recvfrom(1024)
        opcode = struct.unpack('<B', data[:1])[0]
        
        if opcode == OP_ACK:

            print("✅ Handshake Accepted. Entering Neural Loop.")
            _, recv_id, token = struct.unpack('<B I I', data) # Unpack the token!
            session_token = token
            client_socket.setblocking(False)
             
            # --- FIX 1: THE KICKSTART PAYLOAD ---
            motor_intents = [0.0 for _ in blueprint.motor_nodes]
            intent_payload = struct.pack(f'<B I I {len(blueprint.motor_nodes)}f', OP_TICK, args.id, session_token, *motor_intents)

        elif opcode == OP_ERROR:
            print(f"❌ Handshake Rejected: ID {args.id} is taken or invalid!")
            return
        else:
            print("unknown opcode")
    except socket.timeout:
        print("❌ Server did not respond.")
        return

    # --- PREPARE FOR NON-BLOCKING MAIN LOOP ---
    client_socket.setblocking(False) # Never hang Pygame again!
    last_server_packet_time = time.time()
    running = True
    frames_lived =0
    
    # --- FIX 1: THE KICKSTART PAYLOAD ---
    # Create a default payload of 0.0 motor movement to jumpstart the server
    motor_intents = [0.0 for _ in blueprint.motor_nodes]
    intent_payload = struct.pack(f'<B I I {len(blueprint.motor_nodes)}f', OP_TICK, args.id, session_token, *motor_intents)

    try:
        while running:
            current_time = time.time()
                
            # ---> THE SHIELD: Instantly refresh the heartbeat the moment ANY packet arrives <---
            # Do this BEFORE any unpacking or opcode checks!
            last_server_packet_time = current_time 
                
            # 2. HEARTBEAT MONITOR & RECONNECT SEQUENCE
            if current_time - last_server_packet_time > 5.0:
                print("\n⚠️ Connection lost! Attempting to reconnect...")
                
                # Temporarily set blocking with a timeout to make handshake parsing easier
                client_socket.settimeout(2.0)
                reconnected = False
                
                for attempt in range(1, 4): # Try exactly 3 times
                    print(f"🔄 Reconnection attempt {attempt}/3...")
                    client_socket.sendto(handshake_payload, (SERVER_IP, SERVER_PORT))
                    
                    try:
                        ack_data, _ = client_socket.recvfrom(1024)
                        ack_opcode = struct.unpack('<B', ack_data[:1])[0]
                        
                        if ack_opcode == OP_ACK:
                            print("✅ Reconnected successfully!")
                            # --- FIX: EXTRACT AND EQUIP THE NEW TOKEN ---
                            _, _, new_token = struct.unpack('<B I I', ack_data)
                            session_token = new_token

                            # Rebuild the heartbeat payload with the new security clearance
                            motor_intents = [float(activations[idx]) for idx in blueprint.motor_nodes]
                            intent_payload = struct.pack(f'<B I I {len(blueprint.motor_nodes)}f', OP_TICK, args.id, session_token, *motor_intents)
                            reconnected = True
                            break
                        elif ack_opcode == OP_ERROR:
                            print("⏳ Server still holds ghost ID. Waiting 2s for server timeout...")
                            time.sleep(2.0) # Give the server time to purge the ghost
                    except socket.timeout:
                        time.sleep(1.0)
                        pass # Loop and try again
                        
                if not reconnected:
                    print("💀 Reconnection failed. Killing client gracefully.")
                    running = False
                    continue # Break out of loop to trigger the 'finally' disconnect block
                
                # If we succeeded, restore non-blocking mode and reset heartbeat
                client_socket.setblocking(False)
                last_server_packet_time = time.time()
                continue 

            # 3. DRAIN NETWORK BUFFER & THINK
            try:
                # Loop to process ALL pending packets in the OS buffer
                while True: 

                    data, _ = client_socket.recvfrom(4096)
                    opcode = struct.unpack('<B', data[:1])[0]
                    # ---> THE SHIELD: Instantly refresh the heartbeat the moment ANY packet arrives <---
                    # Do this BEFORE any unpacking or opcode checks!
                    last_server_packet_time = current_time
                    if opcode == OP_TICK:
                        # Refresh the legacy server heartbeat clock to avoid false watchdog timeouts
                        last_server_packet_time = current_time 
                    
                        # 1. Unpack Expanded Header (33 bytes)
                        _, wid, w_x, w_y, w_angle, w_stomach, w_health, num_foods, num_birds = struct.unpack('<B I 5f I I', data[:33])
                        
                        # 2. Extract Foods
                        offset = 33
                        foods_x = np.zeros(num_foods, dtype=np.float64)
                        foods_y = np.zeros(num_foods, dtype=np.float64)
                        for f in range(num_foods):
                            fx, fy = struct.unpack('<2f', data[offset:offset+8])
                            foods_x[f] = fx
                            foods_y[f] = fy
                            offset += 8
                            
                        # 3. Extract Birds
                        birds_x = np.zeros(num_birds, dtype=np.float64)
                        birds_y = np.zeros(num_birds, dtype=np.float64)
                        for b in range(num_birds):
                            bx, by = struct.unpack('<2f', data[offset:offset+8])
                            birds_x[b] = bx
                            birds_y[b] = by
                            offset += 8

                        # 4. RECONSTRUCT SENSORY INPUTS
                        inputs.fill(0.0)
                        HEAD_RADIUS = 12.0 
                        SMELL_FALLOFF = 300.0 # Match environment.py!
                        
                        # Food Smell
                        calculate_olfactory_signals(
                            w_x, w_y, w_angle, HEAD_RADIUS,
                            foods_x, foods_y, np.ones(num_foods, dtype=np.bool_),
                            blueprint.food_sensor_nodes, blueprint.food_sensor_angles, blueprint.food_sensor_radii,
                            SMELL_FALLOFF, inputs
                        )
                        
                        # Predator Smell
                        calculate_olfactory_signals(
                            w_x, w_y, w_angle, HEAD_RADIUS,
                            birds_x, birds_y, np.ones(num_birds, dtype=np.bool_),
                            blueprint.bird_sensor_nodes, blueprint.bird_sensor_angles, blueprint.bird_sensor_radii,
                            SMELL_FALLOFF, inputs
                        )
                        

                        # =======================================================
                        # 2. FIRE THE BIOLOGICAL MATRIX
                        # =======================================================
                        

                        motor_intents = [float(activations[idx]) for idx in blueprint.motor_nodes]
                        # =======================================================
                        # THE TEMPORAL INTEGRATION FIX
                        # =======================================================
                        # The Server stepped physics 6 times per network tick.
                        # The Brain MUST calculate 6 biological frames to match, 
                        # otherwise spiking voltages decay before reaching the motors!
                        for _ in range(6):
                            frames_lived += 1

                            #physio_dna = np.array([
                            #    0.48132403, 0.53716461, 29.4780356, 0.22266809,
                            #    0.03907037, 26.3693423, 0.01306518, 1.77210961,
                            #    2.47249261, 3.20197705, 0.45446782, 0.20807655,
                            #    0.12595403, 0.00532035, 0.02841002, 2.78521711,
                            #    0.71866292, 0.56139861
                            #], dtype=np.float64)
                        
                            brain_dead = brain_step(
                                # --- CONTEXT ---
                                False, frames_lived,
                    
                                # --- DYNAMIC STATE ---
                                activations, weights, inputs, neuron_health,
                                calcium, vesicles, traces, node_traces,
                                astrocyte_gaba, ambient_gaba, dopamine, serotonin, norepinephrine, acetylcholine, melatonin, stomach, max_stomach,
                                allowed_node_mask, resurrected_nodes, resurrected_domains, coma_counter,
                                refractory_timers, node_to_domain,
                                signals, blueprint.node_signs,
                    
                                # ---> SLEEP DYNAMICS ARRAYS <---
                                adenosine_pool, metabolic_waste,
                    
                                # --- LOGGING ---
                                neurogenesis_events,
                    
                                # --- BLUEPRINT CONSTANTS ---
                                num_neurons, blueprint.max_astrocyte_gaba, blueprint.gaba_recovery_rate,
                                blueprint.gaba_atp_tax, blueprint.calcium_spike, blueprint.calcium_decay,
                                blueprint.vesicle_depletion_rate, blueprint.vesicle_recovery_rate,
                                num_domains, blueprint.trace_decay, p_decay_rate,
                                blueprint.flat_domains, blueprint.domain_offsets, blueprint.max_vesicle_pool,
                    
                                # --- ENGINE PARAMS ---
                                physio_dna,
                    
                                # --- PHYLOGENETIC MASKS ---
                                blueprint.flat_anatomy_mask, flat_tier_mask,
                    
                                # --- DYNAMIC BIOLOGY MASKS ---
                                blueprint.protected_nodes_mask, blueprint.neuro_domains_mask,
                                blueprint.idx_hunger_hypothalamus, blueprint.idx_amygdala_bla, blueprint.idx_amygdala_cea, blueprint.idx_sated, blueprint.idx_eye_l, blueprint.idx_eye_r,
                                vlpo_state, blueprint.idx_pain_l, blueprint.idx_pain_r, blueprint.idx_pain_int, blueprint.syncytium_adjacency, blueprint.motor_domain_mask,
                                p_coma_thresh, p_seiz_thresh, p_toxic_thresh, blueprint.sleep_threshold
                            )


                        # =======================================================
                        # 3. EVALUATE BIOLOGICAL DEATH
                        # =======================================================
                        

                            is_dead = False
                        
                            # Cause of Death A: Total Motor Paralysis (Checks all dynamic motor nodes)

                            #if all(health[m] <= 0 for m in blueprint.motor_nodes) or healthbar <= 0.0:
                            if all(neuron_health[m] <= 0 for m in blueprint.motor_nodes):
                                is_dead = True

                            # Cause of Death B: Starvation & Exhaustion (Sums all dynamic motor nodes)
                            elif stomach_array[0] <= 0.0:
                                motor_fuel = sum(vesicles[m] for m in blueprint.motor_nodes)
                                motor_activity = sum(node_traces[m] for m in blueprint.motor_nodes)
                                if motor_fuel < physio_dna[12] or motor_activity < physio_dna[13]:
                                    is_dead = True
                        
                            # Cause of Death C: Permanent Coma
                                elif brain_dead:
                                    is_dead = True
                            
                            if is_dead:
                                print("💀 Systemic Biological Failure Detected (Paralysis, Starvation, or Coma).")
                                client_socket.sendto(struct.pack('<B I', OP_DISCONNECT, args.id), (SERVER_IP, SERVER_PORT))
                                running = False
                                break # Break out of the packet loop to let the script terminate!
                        # =======================================================
                        # 4. TRANSLATE CONSCIOUSNESS TO MOTOR INTENT
                        # =======================================================
                        # Extract the physical muscle contractions from the resulting brain state
                        
                            

                       #     print("---activations------------------")
                       #     print(f"sensors {float(activations[0]):.2f}"f" {float(activations[8]):.2f}"f" {float(activations[48]):.2f}"f" {float(activations[56]):.2f}")
                       #     print(f"hidden {float(activations[20]):.2f}"f" {float(activations[28]):.2f}"f" {float(activations[36]):.2f}"f" {float(activations[44]):.2f}")
                       #     print(f"hidden {float(activations[21]):.2f}"f" {float(activations[29]):.2f}"f" {float(activations[37]):.2f}"f" {float(activations[45]):.2f}")
#
#                            print(f"motors {float(activations[23]):.2f}"f" {float(activations[31]):.2f}"f" {float(activations[39]):.2f}"f" {float(activations[47]):.2f}")


#                            print("---inputs------------------")
#                            print(f"sensors {float(inputs[0]):.2f}"f" {float(inputs[8]):.2f}"f" {float(inputs[48]):.2f}"f" {float(inputs[56]):.2f}")
#                            print(f"hidden {float(inputs[20]):.2f}"f" {float(inputs[28]):.2f}"f" {float(inputs[36]):.2f}"f" {float(inputs[44]):.2f}")
#                            print(f"hidden {float(inputs[21]):.2f}"f" {float(inputs[29]):.2f}"f" {float(inputs[37]):.2f}"f" {float(inputs[45]):.2f}")
#
#                            print(f"motors {float(inputs[23]):.2f}"f" {float(inputs[31]):.2f}"f" {float(inputs[39]):.2f}"f" {float(inputs[47]):.2f}")
#
#                            print("--------------------------")

                            # ---> THE FIX: Catch every spike across all 6 frames! <---
                            for i, m_idx in enumerate(blueprint.motor_nodes):
                                motor_intents[i] += float(activations[m_idx])
                        
                        # Average the accumulated spikes to create a smooth analog current
                        # so the server doesn't apply 6x the intended physical force!
                            motor_intents = [val / 6.0 for val in motor_intents]
                        # --- CHECKPOINT 1 ---
                            print(f"📦 [CLIENT] Firing Motor Intents Vector: {motor_intents}")
                        # Pack: Opcode(1) + ID(4) + Token(4) + MotorData...
                            intent_payload = struct.pack(f'<B I I {len(blueprint.motor_nodes)}f', OP_TICK, args.id, session_token, *motor_intents)
            except BlockingIOError:
                pass # Network buffer is empty, move on to next frame

            # --- FIX 2: CONSTANT HEARTBEAT ---
            # ALWAYS send our latest motor intents, even if the server is lagging
            # This prevents the UDP Deadlock and keeps the server connection alive!
            client_socket.sendto(intent_payload, (SERVER_IP, SERVER_PORT))


            # Cap local loop to 60 FPS to prevent melting the CPU between network packets
            time.sleep(0.016)

    except Exception as e:
        print(f"Network/Brain Error: {e}")
        traceback.print_exc()
        
    finally:
        print(f"🚪 Disconnecting from server...")
        # Fire and forget a disconnect packet
        try:

            client_socket.sendto(struct.pack('<B I', OP_DISCONNECT, args.id), (SERVER_IP, SERVER_PORT))
        except:
            pass

if __name__ == "__main__":
    main()


========================================
FILE: server.py
========================================

import time
import socket
import struct
import json
import numpy as np
import random
import secrets
from numba import njit
import math
from models.environment import EnvironmentBlueprint
from core.physics_engine import step_predators,calculate_olfactory_signals

# --- SERVER HYPERPARAMETERS ---
HOST = '0.0.0.0'
PORT = 5555
MAX_CLIENTS = 10
TICK_RATE = 10.0
TICK_DURATION = 1.0 / TICK_RATE
PHYSICS_MULTIPLIER = 6
TIMEOUT_SECONDS = 5.0

MAX_MOTORS_PER_CLIENT = 4

# PROTOCOL OPCODES
OP_HANDSHAKE = 0
OP_TICK = 1
OP_ACK = 2
OP_ERROR = 3
OP_DISCONNECT = 4
OP_SPECTATOR = 5      # <--- NEW
OP_GLOBAL_STATE = 6   # <--- NEW

# =================================================================
# --- THE NUMBA MMO PHYSICS ENGINE (V16) ---
# =================================================================
@njit(fastmath=True)
def multiplayer_physics_step(
    intent_cache, active_mask, worm_x, worm_y, worm_angle, stomachs, healths, 
    foods_x, foods_y,
    birds_active, birds_x, birds_y, birds_vx, birds_vy, birds_state, birds_timer,
    last_worm_x, last_worm_y, speed_array,
    env_width, env_height, frames, env_params
):
    num_clients = len(worm_x)
    world_state = np.zeros((num_clients, 68), dtype=np.float32)
    
    # 0. Orbital Mechanics & The Sun (V16)
    map_center_x = env_width / 2.0
    map_center_y = env_height / 2.0
    orbit_radius = env_params[5]
    cycle_speed = env_params[4]
    time_of_day = frames * cycle_speed

    sun_x = map_center_x + (math.cos(time_of_day) * orbit_radius)
    sun_y = map_center_y + (math.sin(time_of_day) * orbit_radius)
    sun_intensity = max(0.0, math.sin(time_of_day))

    p_smell_falloff = env_params[0]
    p_eat_dist = env_params[1]
   
    # Extract the laws of physics from the environment parameters
    p_bird_kill = env_params[2]  # Adjust based on your env_params map!
    p_bird_aware = env_params[3] 

    for _ in range(frames):
        # ---> THE RESURRECTION PATCH: WAKE UP THE BIRDS <---
        # Update predator kinematics BEFORE the worms move
        step_predators(
            birds_active, birds_x, birds_y, birds_vx, birds_vy, birds_state, birds_timer,
            worm_x, worm_y,last_worm_x,last_worm_y, healths, active_mask,
            env_width, env_height, p_bird_kill, p_bird_aware, speed_array, sun_intensity
        )

    for w in range(num_clients):
        if not active_mask[w] or healths[w] <= 0: continue

        if w == 2:
            print("⚡ [NUMBA ENTRY] Client 2 Cached Rows:", intent_cache[w, 0], intent_cache[w, 1], intent_cache[w, 2], intent_cache[w, 3])

        # 1. Apply Motor Intents (Same as before)
        worm_angle[w] += (intent_cache[w, 1] - intent_cache[w, 0]) * 0.1
        speed = (intent_cache[w, 2] + intent_cache[w, 3]) * 2.0
        worm_x[w] += math.cos(worm_angle[w]) * speed
        worm_y[w] += math.sin(worm_angle[w]) * speed
        
        # Clamp to bounds
        worm_x[w] = max(0.0, min(env_width, worm_x[w]))
        worm_y[w] = max(0.0, min(env_height, worm_y[w]))
        
        if w == 2:
                print("🚗 [NUMBA KINEMATICS] Client 2 Speed Calc:", speed, "Calculated Angle:", worm_angle[w])

        # Drain stomach for movement
        stomachs[w] -= (0.1 + (speed * 0.05))

        # 2. Food / Smell Physics (Same as before)
        chem_a_l, chem_a_r = 0.0, 0.0
        for f in range(len(foods_x)):
            dx = foods_x[f] - worm_x[w]
            dy = foods_y[f] - worm_y[w]
            dist = math.sqrt(dx**2 + dy**2)
            
            if dist < p_eat_dist:
                stomachs[w] += 300.0
                healths[w] = min(1.0, healths[w] + 0.1)
                foods_x[f] = random.uniform(50, env_width - 50)
                foods_y[f] = random.uniform(50, env_height - 50)
                world_state[w, 4 + 10] = 1.0 # SATED Node
            elif dist < 400.0:
                intensity = min(1.0, 1.0 / (1.0 + (dist / p_smell_falloff)))
                angle_to_food = math.atan2(dy, dx)
                relative_angle = (angle_to_food - worm_angle[w]) % (2 * math.pi)
                if relative_angle > math.pi: relative_angle -= 2 * math.pi
                if relative_angle < 0: chem_a_l += intensity
                else:                  chem_a_r += intensity

        world_state[w, 4 + 0] = min(1.0, chem_a_l)
        world_state[w, 4 + 48] = min(1.0, chem_a_r)

        # 3. Bird / Fear Physics (Same as before)
        chem_b_l, chem_b_r = 0.0, 0.0
        for b in range(len(birds_x)):
            if birds_active[b]:
                dx = birds_x[b] - worm_x[w]
                dy = birds_y[b] - worm_y[w]
                dist = math.sqrt(dx**2 + dy**2)
                
                if dist < 400.0:
                    intensity = min(1.0, 1.0 / (1.0 + (dist / p_smell_falloff)))
                    angle_to_bird = math.atan2(dy, dx)
                    relative_angle = (angle_to_bird - worm_angle[w]) % (2 * math.pi)
                    if relative_angle > math.pi: relative_angle -= 2 * math.pi
                    
                    if relative_angle < 0: chem_b_l += intensity
                    else:                  chem_b_r += intensity                

        world_state[w, 4 + 16] = min(1.0, chem_b_l)
        world_state[w, 4 + 24] = min(1.0, chem_b_r)
        
        # 4. Stereoscopic Vision (V16)
        dx = sun_x - worm_x[w]
        dy = sun_y - worm_y[w]
        distance_to_sun = math.sqrt(dx**2 + dy**2)
        light_power = max(0.0, 1.0 - (distance_to_sun / 600.0)) * sun_intensity

        if light_power > 0:
            angle_to_sun = math.atan2(dy, dx)
            rel_angle = angle_to_sun - worm_angle[w]
            rel_angle = (rel_angle + math.pi) % (2.0 * math.pi) - math.pi
            world_state[w, 4 + 25] = light_power * max(0.0, math.cos(rel_angle - (math.pi / 4.0))) # EYE_L
            world_state[w, 4 + 33] = light_power * max(0.0, math.cos(rel_angle + (math.pi / 4.0))) # EYE_R

        # 5. Internals & Starvation
        world_state[w, 4 + 2] = max(0.0, 1.0 - (stomachs[w] / 1500.0)) # OREXIN
        if stomachs[w] <= 0: healths[w] -= 0.005

    return world_state, sun_intensity, sun_x, sun_y # RETURN SUN DATA


def main():
    print("🌍 Booting Bulletproof LAN Server...")
    
    intent_cache = np.zeros((MAX_CLIENTS, MAX_MOTORS_PER_CLIENT), dtype=np.float64) 
    
    client_directory = {}   
    client_schemas = {}     
    client_last_seen = {}   
    client_tokens = {}
    spectator_directory = set() # <--- NEW: Track who is watching
    
    # --- MULTIPLAYER WORLD STATE ---
    active_clients_mask = np.zeros(MAX_CLIENTS, dtype=np.bool_) # bool_ for Numba compatibility
    server_worm_x = np.full(MAX_CLIENTS, 400.0, dtype=np.float64)
    server_worm_y = np.full(MAX_CLIENTS, 300.0, dtype=np.float64)
    server_last_worm_x = np.full(MAX_CLIENTS, 400.0, dtype=np.float64)
    server_last_worm_y = np.full(MAX_CLIENTS, 300.0, dtype=np.float64)
    server_stomachs = np.full(MAX_CLIENTS, 100.0, dtype=np.float64)
    server_healths = np.full(MAX_CLIENTS, 100.0, dtype=np.float64)
    server_worm_angle = np.zeros(MAX_CLIENTS, dtype=np.float64)
    env_width = 800.0
    env_height = 600.0
    foods_x = np.random.uniform(50, env_width-50, 5) 
    foods_y = np.random.uniform(50, env_height-50, 5) # <--- NEW
    # ---> THE NEW DYNAMIC IMPORT <---
    # Load the blueprint and cast the physics constants to 32-bit floats
    env_blueprint = EnvironmentBlueprint(width=env_width, height=env_height)
    env_params = env_blueprint.env_params.astype(np.float32)
    server_speed_array = np.zeros(1, dtype=np.float64)

    # ---> NEW: BIRD MMO ARRAYS <---
    num_birds = 3
    birds_active = np.ones(num_birds, dtype=np.bool_)  # Always active in the MMO
    birds_x = np.random.uniform(100, 900, num_birds).astype(np.float32)
    birds_y = np.random.uniform(100, 700, num_birds).astype(np.float32)
    birds_vx = np.zeros(num_birds, dtype=np.float32)
    birds_vy = np.zeros(num_birds, dtype=np.float32)
    birds_state = np.zeros(num_birds, dtype=np.int32)
    birds_timer = np.zeros(num_birds, dtype=np.int32)
    #=================================================================
    # --- NUMBA JIT COMPILER WARMUP ---
    # =================================================================
    print("⚙️ Warming up Numba Engine (Compiling C-Machine Code...)")
    # Create tiny 1-element dummy arrays just to trigger the compiler
    _intent = np.zeros((1, MAX_MOTORS_PER_CLIENT), dtype=np.float32)
    _active = np.zeros(1, dtype=np.bool_)
    _1d_f = np.zeros(1, dtype=np.float32)
    _1d_b = np.zeros(1, dtype=np.bool_)
    _1d_i = np.zeros(1, dtype=np.int32)
    
    _birds_state = np.zeros(3, dtype=np.uint32)
    _birds_timer = np.zeros(3, dtype=np.int32)
    
    # ---> NEW: Dummy variables for compiling <---
    _last_x = np.zeros(MAX_CLIENTS, dtype=np.float64)
    _last_y = np.zeros(MAX_CLIENTS, dtype=np.float64)
    _speed = np.zeros(MAX_CLIENTS, dtype=np.float64)
    
    # Fire the engine once to absorb the 3-5 second lag spike
    multiplayer_physics_step(
        _intent, _active, _1d_f, _1d_f, _1d_f, _1d_f, _1d_f, 
        _1d_f, _1d_f, 
        _1d_b, _1d_f, _1d_f, _1d_f, _1d_f, _1d_i, _1d_i,
        _last_x, _last_y, _speed,
        1000.0, 800.0, 1, env_params
    ) 
    print("✅ Engine Compiled! Matrix is online.")
    # =================================================================  

    server_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    server_socket.bind((HOST, PORT))
    server_socket.setblocking(False) 
    
    print(f"🚀 Server live on port {PORT}. Waiting for clients...")

    last_tick_time = time.time()
    
    while True:
        current_time = time.time()
        
        # --- 1. DRAIN NETWORK BUFFER ---
        while True:
            try:
                data, addr = server_socket.recvfrom(2048)
                if len(data) < 1: continue # Ignore empty phantom packets
                
                opcode = struct.unpack('<B', data[:1])[0]
                # ==========================================
                # 1. HANDLE NEW CONNECTIONS (SPAWNING)
                # ==========================================
                if opcode == OP_HANDSHAKE:

                    if len(data) >= 5:
                        _, client_id = struct.unpack('<B I', data[:5])
                    
                        # =======================================================
                        # FIX: UDP Handshake Race Condition
                        # =======================================================
                        # If the client rapid-fires handshakes because of latency,
                        # do NOT generate a new token. Resend the active one!
                        #if client_id in client_directory and (current_time - client_directory[client_id]['last_tick'] < TIMEOUT_SECONDS):
                        if client_id in client_directory:

                            client_token = client_directory[client_id]['token']
                            #client_directory[client_id]['addr'] = addr  # Update port if the client restarted
                            #client_directory[client_id]['last_tick'] = current_time
                            print(f"🔄 Client {wid} re-established handshake.")
                        else:
                            # Genuinely new connection
                            client_token = secrets.randbits(32)
                            #client_directory[client_id] = {'addr': addr, 'last_tick': current_time, 'token': client_token}
                            #active_clients_mask[client_id] = True

                            print(f"🌟 Client {client_id} spawned into the world! ")


                    
                        #print(f"🌟 with token {client_token}")
                    else:
                        print("wrong length")

                    # Add to network directory with default zeroed motors
                    client_directory[client_id] = {
                        'addr': addr,
                        'token': client_token,
                        'last_tick': time.time(),
                        'motors': [0.0] * MAX_MOTORS_PER_CLIENT
                    }
                    
                    # ---> THE FIX: Physically spawn the worm! <---
                    server_healths[client_id] = 100.0
                    server_stomachs[client_id] = 1500.0  # Full gas tank
                    server_worm_x[client_id] = 450.0     # Center of map
                    server_worm_y[client_id] = 400.0
                    active_clients_mask[client_id] = True
                    
                    # Send ACK back to client
                    server_socket.sendto(struct.pack('<B I I', OP_ACK, client_id, client_token), addr)
                    print(f"🌟 Client {client_id} spawned into the world!")


                # ==========================================
                # 2. HANDLE MOTOR INTENTS
                # ==========================================
                elif opcode == OP_TICK:
                    # Unpack the header (Opcode, ID, Token)
                    if len(data) >= 9:
                        _, wid, incoming_token = struct.unpack('<B I I', data[:9])
                    
                        if wid in client_directory:
                            # Verify the security token
                            if incoming_token != client_directory[wid]['token']:
                                print(f"⚠️ SECURITY: Client {wid} sent invalid token! Expected {client_directory[wid]['token']}, got {incoming_token}.")
                                continue
                            
                            client_directory[wid]['last_tick'] = current_time
                            # Now unpack the rest of the payload (the motor intents)
                            # We skip the first 9 bytes and read the floats
                            motor_bytes = data[9:]
                            num_motors = len(motor_bytes) // 4
                        
                            if num_motors <= MAX_MOTORS_PER_CLIENT:
                                motor_data = struct.unpack(f'<{num_motors}f', motor_bytes)
                            
                                # Safely map the motors
                                # Ensure we don't try to write more motors than the client sent or we have capacity for
                                max_writes = min(num_motors, 4) # Assuming 2 motors for intent_cache right now
                                print(f"📥 [SERVER] Unpacked from Client {client_id}: {motor_data}")
                                for m_idx in range(max_writes):
                                    intent_cache[wid, m_idx] = max(0.0, motor_data[m_idx])
                            else:
                                print("stuff")
                elif opcode == OP_DISCONNECT:
                    # --- DISCONNECT ---
                    if len(data) < 5: continue
                    worm_id = struct.unpack('<I', data[1:5])[0]
                    if worm_id in client_directory:
                        active_clients_mask[worm_id] = False # Erase from Numba
                        intent_cache[worm_id].fill(0.0)
                        del client_directory[worm_id]
                        print(f"🚪 Client {worm_id} disconnected gracefully.")
                elif opcode == OP_SPECTATOR:
                    # --- SPECTATOR JOIN ---
                    spectator_directory.add(addr)
                    print(f"👁️  God Mode Spectator connected from {addr}")

            except BlockingIOError:
                break 
            except Exception as e:
                print(f"⚠️ Network Decode Error: {e}")
                break
        # --- 2. TIMEOUTS (GHOST PURGE) ---
        stale_clients = [wid for wid, c_data in client_directory.items() if current_time - c_data['last_tick'] > TIMEOUT_SECONDS]
        for wid in stale_clients:
            print(f"👻 Client {wid} timed out. Removing from world.")
            active_clients_mask[wid] = False # Erase from Numba
            intent_cache[wid].fill(0.0) 
            del client_directory[wid]

            del client_schemas[wid]
            del client_tokens[wid]
            del client_last_tick[wid]

        active_indices = np.where(active_clients_mask)[0]
        num_active = len(active_indices)
        # --- 3. PHYSICS TICK & BROADCAST ---
        if current_time - last_tick_time >= TICK_DURATION:
            
       

            

            # 1. PROCESS MULTIPLAYER PHYSICS (Numba C-Engine)
            if num_active > 0:
                multiplayer_physics_step(
                    intent_cache, active_clients_mask, server_worm_x, server_worm_y, server_worm_angle, server_stomachs, server_healths, 
                    foods_x, foods_y,
                    birds_active, birds_x, birds_y, birds_vx, birds_vy, birds_state, birds_timer,
                    server_last_worm_x, server_last_worm_y, server_speed_array, 
                    env_blueprint.width, env_blueprint.height, PHYSICS_MULTIPLIER, env_params
                )

            # =======================================================
            # 2. BROADCAST PHYSICS STATE TO CLIENTS (OP_TICK)
            # =======================================================
            # 2A. Extract counts safely once
            current_num_food = len(foods_x)
            current_num_birds = len(birds_x)
            
            # 2B. Pre-pack the environment payload ONCE (Massive Optimization)
            env_payload = bytearray()
            for f in range(current_num_food):
                env_payload.extend(struct.pack('<2f', foods_x[f], foods_y[f]))
            for b in range(current_num_birds):
                env_payload.extend(struct.pack('<2f', birds_x[b], birds_y[b]))

            # 2C. Iterate over the explicit clients currently tracked
            for wid, c_data in client_directory.items():
                if server_healths[wid] <= 0:
                    continue
                
                # Construct the 33-byte header EXACTLY as client.py expects:
                # Format: Opcode(B), ClientID(I), WormX(f), WormY(f), WormAngle(f), Stomach(f), Health(f), NumFood(I), NumBirds(I)
                header = struct.pack('<B I 5f I I', 
                                     OP_TICK, wid, 
                                     server_worm_x[wid], server_worm_y[wid], server_worm_angle[wid], 
                                     server_stomachs[wid], server_healths[wid], 
                                     current_num_food, current_num_birds)
                
                # Combine header and environment payload
                full_packet = header + env_payload
                
                # Dispatch data frame over the UDP socket straight to the client
                server_socket.sendto(full_packet, c_data['addr'])        
                
            last_tick_time = current_time

            # =======================================================
            # 3. BROADCAST GLOBAL STATE TO SPECTATORS (NEW CODE)
            # =======================================================
            if spectator_directory:
                active_indices = np.where(active_clients_mask)[0]
                num_active = len(active_indices)
                num_food = len(foods_x)
                num_birds = len(birds_x)

                payload = bytearray(struct.pack('<B I I I f f f', OP_GLOBAL_STATE, num_active, num_food,num_birds,sun_intensity, sun_x,sun_y))

                # Pack worms: Added 'Angle' -> now 5 floats (24 bytes total)
                for wid in active_indices:
                    payload.extend(struct.pack('<I 5f', wid, server_worm_x[wid], server_worm_y[wid], server_worm_angle[wid], server_stomachs[wid], server_healths[wid]))

                # Pack food: Added 'Y' -> now 2 floats (8 bytes total)
                for f in range(num_food):
                    payload.extend(struct.pack('<2f', foods_x[f], foods_y[f]))


                # ---> ADD THIS: Pack birds (X, Y, State) <---
                for b in range(num_birds):
                    payload.extend(struct.pack('<2f I', birds_x[b], birds_y[b], birds_state[b]))

                for s_addr in spectator_directory:
                    server_socket.sendto(payload, s_addr)
            last_tick_time = current_time
        else:
            time.sleep(0.001)

if __name__ == "__main__":
    main()


========================================
FILE: spectator.py
========================================

import socket
import struct
import pygame
import math

# --- NETWORK DEFS ---
SERVER_IP = '127.0.0.1' 
SERVER_PORT = 5555
OP_SPECTATOR = 5
OP_GLOBAL_STATE = 6

def main():
    print("👁️ Booting God Mode Spectator...")
    
    pygame.init()
    screen = pygame.display.set_mode((800, 600))
    pygame.display.set_caption("🌍 ALife God Mode (LAN Spectator)")
    font = pygame.font.SysFont(None, 24)

    # 1. Connect to Server
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.sendto(struct.pack('<B', OP_SPECTATOR), (SERVER_IP, SERVER_PORT))
    sock.setblocking(False)

    clock = pygame.time.Clock()
    
    # 2. The Render Loop
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        try:
            while True: # Drain buffer
                data, _ = sock.recvfrom(4096)
                opcode = struct.unpack('<B', data[:1])[0]
                
                if opcode == OP_GLOBAL_STATE:
                    _, num_worms, num_food, num_birds, sun_intensity, sun_x, sun_y = struct.unpack('<B I I I f f f', data[:25])
                    offset = 25 
                    
                    worms = []
                    for _ in range(num_worms):
                        wid, wx, wy, wa, st, hp = struct.unpack('<I 5f', data[offset:offset+24])
                        worms.append((wid, wx, wy, wa, st, hp))
                        offset += 24
                        
                    foods = []
                    for _ in range(num_food):
                        fx, fy = struct.unpack('<2f', data[offset:offset+8])
                        foods.append((fx, fy))
                        offset += 8
                        
                    birds = []
                    for _ in range(num_birds):
                        # The server packs birds with <2f I (X, Y, State) -> 12 bytes
                        bx, by, b_state = struct.unpack('<2f I', data[offset:offset+12])
                        birds.append((bx, by, b_state))
                        offset += 12

                    # --- DRAW THE UNIVERSE ---
                   # 1. Base Map
                    screen.fill((20, 20, 20))
                    
                    # 2. Draw Night Overlay
                    if sun_intensity < 1.0:
                        darkness = int(223 * (1.0 - sun_intensity))
                        night_surface = pygame.Surface((800, 600))
                        night_surface.set_alpha(darkness)
                        night_surface.fill((0, 0, 15)) 
                        screen.blit(night_surface, (0, 0))

                    # 3. Draw the Sun
                    if sun_intensity > 0.0:
                        pygame.draw.circle(screen, (255, 255, 200), (int(sun_x), int(sun_y - 400)), 15)
                        halo_radius = int(30 * sun_intensity)
                        pygame.draw.circle(screen, (255, 200, 0), (int(sun_x), int(sun_y - 400)), halo_radius, 2)

                    # DRAW THE ARENA WALLS
                    arena_rect = pygame.Rect(10, 10, 780, 580)
                    pygame.draw.rect(screen, (70, 70, 90), arena_rect, 4, border_radius=10)
                    
                    # Draw Food Particles
                    for fx, fy in foods:
                        pygame.draw.circle(screen, (255, 200, 0), (int(fx), int(fy)), 6)

                    # Draw Worms
                    for wid, wx, wy, wa, st, hp in worms:
                        # Draw Body
                        pygame.draw.circle(screen, (100, 255, 100), (int(wx), int(wy)), 12)
                        
                        # DRAW HEADING INDICATOR (The "Face")
                        hx = wx + math.cos(wa) * 12
                        hy = wy + math.sin(wa) * 12
                        pygame.draw.circle(screen, (255, 255, 255), (int(hx), int(hy)), 4)
                        


                        # Draw Vitals & ID
                        pygame.draw.rect(screen, (255, 0, 0), (wx - 20, wy - 30, 40, 5))
                        pygame.draw.rect(screen, (0, 255, 0), (wx - 20, wy - 30, 40 * (max(0, hp) / 100.0), 5))
                        pygame.draw.rect(screen, (50, 50, 50), (wx - 20, wy - 23, 40, 5))
                        pygame.draw.rect(screen, (50, 150, 255), (wx - 20, wy - 23, 40 * (max(0, st) / 100.0), 5))
                        label = font.render(f"Worm {wid}", True, (255, 255, 255))
                        screen.blit(label, (wx - 20, wy - 50))

                    # Draw Birds
                    for bx, by, b_state in birds:
                        color = (0, 255, 0) # Wander (Green)
                        if b_state == 1: color = (255, 255, 0) # Pause (Yellow)
                        if b_state == 2: color = (255, 0, 0)   # Hunt (Red)
                        if b_state == 3: color = (255, 0, 255) # Flee (Magenta)
                        
                        # Draw bird as a triangle
                        pygame.draw.circle(screen, color, (int(bx), int(by)), 8)
                        

                    pygame.display.flip()
                    
        except BlockingIOError:
            pass
            
        clock.tick(60)

    pygame.quit()

if __name__ == "__main__":
    main()


========================================
FILE: plot_evolution.py
========================================

import matplotlib.pyplot as plt
import numpy as np
import os
import sys
from config import *

import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--tier', type=int, default=0, help="Tier to plot")
args = parser.parse_args()

csv_file = f"history_tier_{args.tier}.csv"

if not os.path.exists(csv_file):
    print(f"No {csv_file} found. Make sure headless.py is logging Tier {args.tier}!")
    exit()

PHASE_0_THRESHOLD = 200
PHASE_0_5_THRESHOLD = 300
PHASE_1_THRESHOLD = 2000
PHASE_2_THRESHOLD = 3200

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





plt.figure(figsize=(12, 7))

# --- THE TRIATHLON UPDATE ---
plt.plot(generations, batch_bests, label="Batch Best (Triathlon Minimum)", color="lightblue", alpha=0.4, linewidth=1)
plt.plot(generations, ema_targets, label="Global High Watermark (EMA)", color="blue", linewidth=2)
plt.plot(generations, lineage_avgs, label="Lineage Average", color="orange", linewidth=2.5)

# --- V8 14-PHASE CURRICULUM LINES ---
plt.axhline(y=PHASE_0_THRESHOLD, color='gray', linestyle='--', alpha=0.5, label="Phase 0.5 (Toddler)")
plt.axhline(y=PHASE_0_5_THRESHOLD, color='green', linestyle='--', alpha=0.5, label="Phase 1 (Teenager)")
plt.axhline(y=PHASE_1_THRESHOLD, color='purple', linestyle='--', alpha=0.5, label="Phase 1.5 (Hunter)")
plt.axhline(y=PHASE_2_THRESHOLD, color='red', linestyle='--', alpha=0.5, label="Phase 2 (Survival)")

plt.title(f"Evolution Engine: Tier {args.tier} Progress")
plt.xlabel("Generation")
plt.ylabel("Frames Lived (Minimum of 3 Lives)")
plt.legend(loc="upper left")
plt.grid(True, alpha=0.3)
plt.tight_layout()

# 1. Always save a static backup snapshot for logging
plt.savefig(f"evolution_chart_tier_{args.tier}.png", dpi=150)
print(f"✅ Chart saved as 'evolution_chart_tier_{args.tier}.png'.")

# 2. Try to pop out the live interactive GUI window
print("🚀 Attempting to initialize interactive chart viewer...")
try:
    # This invokes the system's interactive window manager (TkAgg, Qt5Agg, etc.)
    plt.show()
    print("📈 Interactive viewer closed cleanly.")
except Exception as e:
    print("\n⚠️  Interactive window could not be opened.")
    print("💡 Reason: You are likely running on a headless server or an SSH connection without X11 forwarding enabled.")
    print("📂 You can still review the run by inspecting the generated 'evolution_chart.png' image file directly.")


========================================
FILE: inspect_dna.py
========================================

import numpy as np
import sys
import os
import argparse
import json
from models.organism import OrganismBlueprint

# ==========================================================
# 1. ARGUMENT PARSING
# ==========================================================
parser = argparse.ArgumentParser(description="DNA Forensics Lab")
parser.add_argument('--tier', type=int, default=0, help="The Curriculum Tier to inspect.")
parser.add_argument('--species', type=str, default="species_org_v1.json", help="Path to the species JSON blueprint.")
args = parser.parse_args()

# ==========================================================
# 2. DYNAMIC LABEL EXTRACTION (JSON Driven)
# ==========================================================
def load_species_labels(filepath):
    """Dynamically maps Node Indices to their string names directly from the JSON."""
    dynamic_labels = {}
    if not os.path.exists(filepath):
        print(f"⚠️ WARNING: Species file '{filepath}' not found. Using raw node indices.")
        return dynamic_labels
        
    with open(filepath, 'r') as f:
        data = json.load(f)
        anatomy = data.get("anatomy", {})
        
        # Loop through sensory, interoception, and motor dictionaries
        for region, nodes in anatomy.items():
            for node_name, node_idx in nodes.items():
                dynamic_labels[node_idx] = node_name
                
    return dynamic_labels

# Build the ground-truth dictionary from the JSON
labels = load_species_labels(args.species)

# ==========================================================
# 3. LOAD BIOLOGICAL BLUEPRINT GLOBALS
# ==========================================================
# (If your OrganismBlueprint class has been updated to accept a filepath, 
#  you can pass args.species here. Otherwise, leave it as is.)
blueprint = OrganismBlueprint(args.species)
NUM_NEURONS = blueprint.num_neurons
SENSORY_AND_CPG_NODES = blueprint.sensory_and_cpg_nodes
MOTOR_NODES = blueprint.motor_nodes
NODE_SIGNS = blueprint.node_signs
REFLEX_SENSORS = blueprint.reflex_sensors

# ==========================================================
# 4. FORENSICS ENGINE
# ==========================================================


def inspect(tier_id):
    filename = f"champions/tier_{tier_id}_best.npz"
    if not os.path.exists(filename):
        print(f"❌ Error: Could not find '{filename}'. Train Tier {tier_id} first.")
        return

    print("=" * 50)
    print(f"🧬 DNA FORENSICS: {filename}")
    print("=" * 50)

    try:
        data = np.load(filename)
        dna = data['weights']
        
        if 'time' in data:
            lifespan = int(data['time'])
            print(f"🏆 Recorded Champion Score: {lifespan}")
            print(f"   -> Evaluated on Curriculum: Tier {tier_id}")
            
        blueprint = OrganismBlueprint(json_path=args.species)
        labels = load_species_labels(args.species)

        # Split Structural DNA from Metabolic DNA
        num_synapses = blueprint.num_neurons ** 2
        structural_weights = dna[:num_synapses].reshape(blueprint.num_neurons, blueprint.num_neurons)
        physio_dna = dna[num_synapses:]

        

        # --- WEIGHTS STATS ---
        print("⚖️ --- SYNAPTIC WEIGHTS ---")
        active_mask = structural_weights != 0.0
        active_weights = structural_weights[active_mask]
    
        if len(active_weights) > 0:
            print(f"  Absolute Min: {np.min(active_weights):>7.4f}")
            print(f"  Absolute Max: {np.max(active_weights):>7.4f}")
            print(f"  Mean Weight:  {np.mean(active_weights):>7.4f}\n")
        else:
            print("  BRAIN DEAD (0 Active Synapses)\n")
        

        # --- DALE'S PRINCIPLE AUDIT ---
        print("⚡ --- DALE'S PRINCIPLE AUDIT ---")
        
        # 1. How the DNA mutated (Shows Genetic Drift)
        drift_pos = np.sum(structural_weights > 0.0)
        drift_neg = np.sum(structural_weights < 0.0)
        
        # 2. How the Physics Engine actually runs it (Dale's Principle Enforced)
        true_weights = np.zeros_like(structural_weights)
        for i in range(blueprint.num_neurons):
            for j in range(blueprint.num_neurons):
                if structural_weights[i, j] != 0.0: # Only count active synapses
                    w = abs(structural_weights[i, j])
                    true_weights[i, j] = w if blueprint.node_signs[i] > 0 else -w
                
        actual_pos = np.sum(true_weights > 0)
        actual_neg = np.sum(true_weights < 0)
        
        # Find how many synapses mutated across the 0 boundary
        rebellious_synapses = abs(actual_pos - drift_pos)
        
        print("  [Physics Engine Runtime]")
        print(f"  -> Excitatory Synapses : {actual_pos}")
        print(f"  -> Inhibitory Synapses : {actual_neg}")
        print("\n  [Genetic Integrity]")
        print(f"  -> Raw DNA Positive    : {drift_pos}")
        print(f"  -> Raw DNA Negative    : {drift_neg}")
        print(f"  -> Sign Overrides      : {rebellious_synapses} (Synapses mutated against their node type)")


        anatomy_2d = blueprint.flat_anatomy_mask.reshape((blueprint.num_neurons, blueprint.num_neurons))
    # 4. Enforce the Anatomy Mask
        print("\n🛡️ --- ANATOMY MASK AUDIT ---")
        illegal_sensory_to_motor = 0
        illegal_motor_to_sensory = 0
        
        for s_node in SENSORY_AND_CPG_NODES:
            for m_node in MOTOR_NODES:
                # Rule A: Check Sensory -> Motor (Source: s_node, Dest: m_node)
                if s_node not in REFLEX_SENSORS:
                    if structural_weights[s_node, m_node] != 0:
                        illegal_sensory_to_motor += 1
                
                # Rule B: Check Motor -> Sensory (Source: m_node, Dest: s_node)
                if structural_weights[m_node, s_node] != 0:
                    illegal_motor_to_sensory += 1

        self_connections = np.sum(np.diag(structural_weights) != 0)

        if illegal_sensory_to_motor == 0:
            print("  ✅ Blood-Brain Barrier Intact (0 direct sensory-to-motor links).")
        else:
            print(f"  ❌ LEAK DETECTED: {illegal_sensory_to_motor} illegal sensory-to-motor links!")

        if illegal_motor_to_sensory == 0:
            print("  ✅ Upstream Flow Intact (0 motor-to-sensory feedback loops).")
        else:
            print(f"  ❌ LEAK DETECTED: {illegal_motor_to_sensory} illegal motor-to-sensory links!")

        if self_connections == 0:
            print("  ✅ Node Self-Connections properly zeroed.")
        else:
            print(f"  ❌ LOOP DETECTED: {self_connections} nodes are connected to themselves!")
            
            # --- ASTROCYTE PRUNING AUDIT ---
        print("✂️ --- ASTROCYTE PRUNING AUDIT ---")
        total_possible = num_synapses
        active_count = len(active_weights)
        sparsity = ((total_possible - active_count) / total_possible) * 100
        print(f"  Active Synapses: {active_count} / {total_possible}")
        print(f"  Brain Sparsity:  {sparsity:.1f}% pruned by Astrocytes\n")    
            

        
        # 5. Metabolic Genes
        print("\n🩸 --- METABOLIC GENES ---")
        print(f"  Found {len(physio_dna)} extended alleles:")
        
        # ---> DYNAMIC FIX: Ask the Blueprint for the actual names! <---
        # We assume your OrganismBlueprint has a method or attribute that stores the names.
        # If not, we will just print them dynamically by index.
        try:
            # If you have a method like get_physio_labels() in models/organism.py
            gene_labels = blueprint.get_physio_labels()
            for i, val in enumerate(physio_dna):
                label = gene_labels[i] if i < len(gene_labels) else f"Unknown_Gene_{i}"
                print(f"  -> {label:<26}: {val:.4f}")
        except AttributeError:
            # Fallback if get_physio_labels doesn't exist yet
            for i, val in enumerate(physio_dna):
                print(f"  -> Gene_Index_{i:<13}: {val:.4f}")
                
        print(f"  -> Raw array: {physio_dna}")


        
        # Grab the dictionary we built earlier that maps IDs to human names
        #labels = blueprint.get_node_labels()
        
        # Find the exact coordinates of every active (non-zero) synapse
        #, active_dests = np.nonzero(structural_weights)
        







        # --- TOP 100 PATHWAYS & WIRING ECONOMY ---
        # the exact coordinates of every active (non-zero) synapse
        active_sources, active_dests = np.nonzero(structural_weights)
        
        grey_exc = 0; grey_inh = 0
        white_exc = 0; white_inh = 0
        
        connections = []
        for s, d in zip(active_sources, active_dests):
            weight = structural_weights[s, d]
            
            # If the node has a JSON name, use it. Otherwise, call it a Hidden Node.
            source_name = labels.get(s, f"Hidden[{s}]")
            dest_name = labels.get(d, f"Hidden[{d}]")
            
            # Identify if the source neuron is a White Matter Projection Hub (Type 1)
            is_white = blueprint.neuron_type[s] == 1
            
            if is_white:
                if weight > 0: white_exc += 1
                else: white_inh += 1
            else:
                if weight > 0: grey_exc += 1
                else: grey_inh += 1
            
            connections.append((source_name, dest_name, weight, is_white))
            
        # Sort the connections by absolute power (strongest links first)
        connections.sort(key=lambda x: abs(x[2]), reverse=True)
        
        # Print Wiring Economy Stats
        print("\n🏛️ --- WIRING ECONOMY AUDIT ---")
        print(f"  🔘 Grey Matter (Local) : {grey_exc + grey_inh} synapses ({grey_exc} Exc / {grey_inh} Inh)")
        print(f"  ⚪ White Matter (Hubs) : {white_exc + white_inh} synapses ({white_exc} Exc / {white_inh} Inh)")
        print(f"  Hub Ratio              : {((white_exc + white_inh) / active_count) * 100:.1f}% Projection Wiring\n")
        
        
        # --- TOPOLOGICAL BREAKDOWN ---
        print("\n🧠 --- ACTIVE NEURAL PATHWAYS ---")
        print(f"Displaying top 100 strongest synapses (out of {len(connections)} active):")
        for source, dest, weight, is_white in connections[:100]:
            # Add a nice visual indicator for Excitatory vs Inhibitory
            sign = "⚡ EXCITATORY" if weight > 0 else "🛑 INHIBITORY"
            matter_tag = "[⚪ WHITE]" if is_white else "[🔘 GREY ]"
            print(f"  {source:>20}  --->  {dest:<20} | Weight: {weight:>7.4f}  {sign}  {matter_tag}")












        # Keep the core stats!
        print("\n📊 --- WEIGHTS STATS ---")
        print(f"  Mean Weight:  {np.mean(dna):.4f}")
        print(f"  Std Dev:      {np.std(dna):.4f}")
        print(f"  Sparsity:     {np.count_nonzero(dna == 0)/dna.size:.2%} of brain is pruned.")
        print("=" * 50)
    except Exception as e:
        print(f"Error reading DNA: {e}")

if __name__ == "__main__":
    inspect(args.tier)


========================================
FILE: core/curriculum.py
========================================

# core/curriculum.py

class CurriculumTier:
    """Defines the rules, unlocks, and difficulty for a specific evolutionary stage."""
    def __init__(self, tier_id, name, score_threshold, mutation_multiplier, spawn_radius, unlocked_nodes, spawn_predators=False,num_birds=0,stagnation_patience=2000,base_patience=200,hero_threshold=6000,starting_yolk=500.0):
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
    def __init__(self, blueprint,base_mutation_rate=0.1):
        self.blueprint = blueprint
        self.base_mutation_rate = base_mutation_rate
        self.tiers = {}
        self._build_default_curriculum()
        
    def _resolve_nodes(self, node_names):
        """Converts a list of string names into their actual JSON node indices."""
        resolved = []
        labels = self.blueprint.get_node_labels()
        name_to_id = {v: k for k, v in labels.items()}
        for name in node_names:
            if name in name_to_id:
                resolved.append(name_to_id[name])
            else:
                print(f"⚠️ Warning: Curriculum requested node '{name}', but it doesn't exist.")
        return resolved       
        

    def _build_default_curriculum(self):
        """Constructs the standard Neuro-Glial progression."""
        
        # Tier 0: The Forager (Basic smell tracking, small radius)
        self.tiers[0] = CurriculumTier(
            tier_id=0,
            name="PHASE 0: FORAGER",
            score_threshold=500,
            mutation_multiplier=1.0,
            spawn_radius=150,
            # Core hardware: Food Sensors + Motors + Hidden Layers
            unlocked_nodes=self._resolve_nodes(["SMELL_FOOD_L_1","SMELL_FOOD_L_2","SMELL_FOOD_R_1","SMELL_FOOD_R_2","OUT_L_1","OUT_L_2","OUT_R_1","OUT_R_2","OUT_BITE","TOUCH_M_L","TOUCH_M_R"]) + [128,80,160,66,178,69,70,181,182,62,43,206,219,95,175,35,211,124,140,103,106,151,154], 
            spawn_predators=False,
            num_birds=0,
            stagnation_patience=14000,
            base_patience=400,
            hero_threshold=10000,
            starting_yolk=1000.0

        )
        
        # Tier 1: Oscillators (The CPG)
        self.tiers[1] = CurriculumTier(
            tier_id=1,
            name="PHASE 1: GAIT OPTIMIZATION",
            score_threshold=1000,
            mutation_multiplier=0.75,
            spawn_radius=300, 
            # Unlock hardware: CPG Pacemaker (42)
            unlocked_nodes=self._resolve_nodes(["CPG_PACEMAKER","SCN_CLOCK","TEMP_HOT_R","TEMP_COLD_R","TEMP_HOT_L","TEMP_COLD_L"]) + [113,129,83,163,36,212,87,167,21,22,229,230,105,153,126,142,109,157],
            spawn_predators=False,
            num_birds=0,
            stagnation_patience=18000,
            base_patience=400,
            hero_threshold=10000,starting_yolk=2000.0
        )

        # ---> YOUR NEW TIER 2: THE BUMPER CAR <---
        # Tier 2: Spatial Boundaries (Touch + Pain)
        self.tiers[2] = CurriculumTier(
            tier_id=2,
            name="PHASE 2: BUMPER CARS",
            score_threshold=1500,
            mutation_multiplier=0.70,
            spawn_radius=400, # Push them closer to the walls!
            # Unlock hardware: Touch (1, 57) + Pain (9, 49)
            unlocked_nodes=self._resolve_nodes(["TOUCH_L","TOUCH_R","PAIN_L","PAIN_R"]) + [7,10,24,25,27,29,78,190,247,250,232,233,235,237,3,243], 
            spawn_predators=False, # Safe sandbox, let them learn to bounce
            num_birds=0,
            stagnation_patience=20000,
            base_patience=400,
            hero_threshold=10000,
            starting_yolk=4000.0
        )

        # Tier 3: Metabolic Awareness (Hunger & Satiety)
        self.tiers[3] = CurriculumTier(
            tier_id=3,
            name="PHASE 3: RESOURCE MANAGEMENT",
            score_threshold=2000,
            mutation_multiplier=0.60,
            spawn_radius=None, 
            # Unlock hardware: Hunger (2), Satiety (10), Internal Pain/Cramp (14, 18)
            unlocked_nodes=self._resolve_nodes(["HUNGER_HYPOTHALAMUS","SATED","STOMACH_CRAMP","PAIN_INT"]) + [31,239,12,252,127,143,96,144,115,132,117,134,49,193,226,18,99,100,101,89,169,147,148,149], 
            spawn_predators=False,
            num_birds=0,
            stagnation_patience=22000,
            base_patience=400,
            hero_threshold=10000,
            starting_yolk=6000.0
        )
        
        # ---> THE NEW TIER 4: THE PREY <---
        # Tier 4 Dynamic Threats (Bird Smell + Amygdala)
        self.tiers[4] = CurriculumTier(
            tier_id=4,
            name="PHASE 4: THE PREY",
            score_threshold=3000,
            mutation_multiplier=0.5,
            spawn_radius=600, 
            # Unlock hardware: Amygdala (4, 5) + Bird Smell (16, 24)
            unlocked_nodes=self._resolve_nodes(["AMYGDALA_BLA","AMYGDALA_CEA","SMELL_BIRD_L_1","SMELL_BIRD_R_1"]) + [118,119,121,134,135,137,138,97,145,65,177,32,208,2,242,19,227,214,38,86,198,60,204,123,125,139,141,111,159,73,56,58,185,200,202], 
            spawn_predators=True, # Predators Unleashed!
            num_birds=10,
            stagnation_patience=24000,
            base_patience=400,
            hero_threshold=10000,
            starting_yolk=4000.0
        )

        # Tier 5: 
        self.tiers[5] = CurriculumTier(
            tier_id=5,
            name="PHASE 5: FRIENDS",
            score_threshold=7000,
            mutation_multiplier=0.325,
            spawn_radius=None, 
            # Unlock hardware: CPG Pacemaker (42)
            unlocked_nodes=(["SMELL_BOTS_L","SMELL_BOTS_R"]) + [12,16,23,48,55,60], 
            spawn_predators=True,
            num_birds=10,
            stagnation_patience=26000,
            base_patience=400,
            hero_threshold=10000,
            starting_yolk=4000.0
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
        """Returns a flat list of all nodes unlocked from Tier 0 up to the target tier."""
        unlocked = []
        for t in range(target_tier + 1):
            if t in self.tiers:
                unlocked.extend(self.tiers[t].unlocked_nodes)
        return unlocked


========================================
FILE: core/genetics.py
========================================

# core/genetics.py
import numpy as np
import random

# =====================================================================
# --- 2. GENETICS (CREATION & MUTATION) ---
# =====================================================================
def generate_dna(blueprint, curriculum, target_tier=0):
    """Spawns the Adam/Eve of a new bloodline, strictly enforcing Curriculum limits."""
    # 1. FETAL SYNAPTIC OVERPRODUCTION (Enforcing Dale's Principle)
    # Start with absolute magnitudes instead of random signs
    brain_matrix = np.random.uniform(0.01, 0.25, (blueprint.num_neurons, blueprint.num_neurons))
    
    # 2. ENFORCE DALE'S PRINCIPLE
    node_signs = np.zeros(blueprint.num_neurons, dtype=np.float64)
    for i in range(blueprint.num_neurons):
        if i in blueprint.sensory_and_cpg_nodes:
            node_signs[i] = 1.0  # Sensory/CPG are Excitatory
        elif blueprint.neuron_type[i] == 1:
            node_signs[i] = 1.0  # White Matter Projection Hubs are strictly Excitatory
        else:
            # Grey Matter Local Interneurons (75% Inhibitory, 25% Excitatory)
            node_signs[i] = np.random.choice([-1.0, 1.0], p=[0.75, 0.25])
            
    # Apply signs to the rows (Source Node -> Dest Node)
    brain_matrix = brain_matrix * node_signs[:, np.newaxis]

    # --- SENSORY & MOTOR SPARK PLUGS ---
    for node_idx in blueprint.sensory_and_cpg_nodes:
        # Re-apply with higher initial spark, strictly excitatory
        brain_matrix[node_idx, :] = np.random.uniform(0.1, 0.5, blueprint.num_neurons)
        
    for m_node in blueprint.motor_nodes:  
        # Incoming to motor nodes. Inherits the intrinsic sign of the source node!
        magnitudes = np.random.uniform(0.1, 0.40, blueprint.num_neurons)
        brain_matrix[:, m_node] = magnitudes * node_signs
        
    # Enforce the Anatomy Stencil (Blood-Brain Barrier)
    anatomy_2d = blueprint.flat_anatomy_mask.reshape((blueprint.num_neurons, blueprint.num_neurons))
    brain_matrix *= anatomy_2d

    # ====================================================================
    # ---> NEW: ENFORCE SPATIAL WIRING LIMITS (GREY MATTER) <---
    # Local Interneurons (Type 0) cannot grow axons beyond the R_Max cutoff
    # ====================================================================
    dist_2d = blueprint.distance_buffer.reshape((blueprint.num_neurons, blueprint.num_neurons))
    # Create a boolean column vector for Type 0 nodes
    is_local = (blueprint.neuron_type == 0).reshape(blueprint.num_neurons, 1)
    
    # Vectorized masking: If source is Local AND distance > R_Max, zero it!
    spatial_invalid = is_local & (dist_2d > blueprint.r_max)
    brain_matrix[spatial_invalid] = 0.0

    # ========================================================
    # 3. THE PHYLOGENETIC SILENCER (BIRTH MASK)
    # ========================================================
    # Fetch exactly what is allowed right now from the curriculum
    allowed_nodes = curriculum.get_all_unlocked_nodes_up_to(target_tier)
    
    # Build a 2D bounding-box that only permits connections between unlocked nodes
    tier_mask_2d = np.zeros((blueprint.num_neurons, blueprint.num_neurons))
    for src in allowed_nodes:
        for dst in allowed_nodes:
            tier_mask_2d[src, dst] = 1.0
            
    # Sever the cables to the future
    brain_matrix *= tier_mask_2d

    # Flatten to 1D DNA
    dna_synapses = brain_matrix.flatten()
    
    # Append the default physiological genome
    new_dna = np.concatenate((dna_synapses, blueprint.physio_start))
    
    return new_dna


def randomize_new_tier_nodes(dna, target_tier, blueprint, curriculum):
    """Activates new nodes for the next curriculum tier while preserving old DNA."""

    # 1. SPLIT SYNAPSES AND PARAMS
    num_synapses = blueprint.num_neurons * blueprint.num_neurons
    synapses_1d = dna[:num_synapses].copy()
    physio_dna = dna[num_synapses:].copy()

    brain_matrix = synapses_1d.reshape((blueprint.num_neurons, blueprint.num_neurons))

    # 2. RANDOMIZE ONLY THE NEWLY UNLOCKED NODES
    current_tier_obj = curriculum.get_tier(target_tier)
    new_nodes = current_tier_obj.unlocked_nodes

    # Deduce the signs of the existing network to maintain Dale's principle for incoming connections
    existing_signs = np.sign(np.sum(brain_matrix, axis=1))
    for i in range(blueprint.num_neurons):
        if existing_signs[i] == 0: # Fallback if node was perfectly dead
            if i in blueprint.sensory_and_cpg_nodes or blueprint.neuron_type[i] == 1:
                existing_signs[i] = 1.0
            else:
                existing_signs[i] = -1.0 # Safe fallback for grey matter

    for node in new_nodes:
        # Determine sign for the newly awakened node
        if node in blueprint.sensory_and_cpg_nodes or blueprint.neuron_type[node] == 1:
            my_sign = 1.0
        else:
            my_sign = np.random.choice([-1.0, 1.0], p=[0.75, 0.25])
            
        # Outgoing connections (Node -> Others)
        brain_matrix[node, :] = np.random.uniform(0.01, 0.25, blueprint.num_neurons) * my_sign
        
        # Incoming connections (Others -> Node) - Must respect the sender's sign!
        brain_matrix[:, node] = np.random.uniform(0.01, 0.25, blueprint.num_neurons) * existing_signs


    # 3. ENFORCE ANATOMY STENCIL (Blood-Brain Barrier)
    anatomy_2d = blueprint.flat_anatomy_mask.reshape((blueprint.num_neurons, blueprint.num_neurons))
    brain_matrix *= anatomy_2d

    # 4. ENFORCE TIER MASK (Phylogenetic Silencer)
    allowed_nodes = curriculum.get_all_unlocked_nodes_up_to(target_tier)
    tier_mask_2d = np.zeros((blueprint.num_neurons, blueprint.num_neurons))
    for src in allowed_nodes:
        for dst in allowed_nodes:
            tier_mask_2d[src, dst] = 1.0

    brain_matrix *= tier_mask_2d

    # 5. RECOMBINE AND RETURN
    return np.concatenate((brain_matrix.flatten(), physio_dna))

def mutate_dna(dna, blueprint, curriculum, target_tier):
    # 1. SPLIT: Separate Synapses from Physiology
    num_synapses = blueprint.num_neurons * blueprint.num_neurons
    synapses_1d = dna[:num_synapses].copy() # Copy to avoid side effects
    physio_dna = dna[num_synapses:].copy()
    
    # --- PHASE 1: CHAOS (Apply Mutations) ---
    
    # 1. EXTRACT INTRINSIC POLARITY (Dale's Principle)
    # We must determine if a node is Excitatory or Inhibitory before we mutate.
    brain_matrix_pre = synapses_1d.reshape((blueprint.num_neurons, blueprint.num_neurons))
    row_signs = np.zeros(blueprint.num_neurons)
    
    for i in range(blueprint.num_neurons):
        row = brain_matrix_pre[i]
        # Find the strongest synapse to determine true genetic polarity
        max_idx = np.argmax(np.abs(row))
        strongest_synapse = row[max_idx]
        
        if strongest_synapse != 0.0:
            row_signs[i] = np.sign(strongest_synapse)
        else:
            # Self-healing for dead nodes: Use the blueprint to safely revive them!
            if i in blueprint.sensory_and_cpg_nodes or blueprint.neuron_type[i] == 1:
                row_signs[i] = 1.0  # Hubs/Sensors MUST be Excitatory
            else:
                row_signs[i] = -1.0 # Grey matter safely defaults to Inhibitory
                
    signs_1d = np.repeat(row_signs, blueprint.num_neurons)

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
    
    # Vectorized condition: If it's a new node, use the fast rate. Otherwise, use the slow rate.
    final_mutation_mask = np.where(is_new_node_synapse, new_mask_rolls, legacy_mask_rolls)
    
    # Apply the chaotic permutations
    synapses_1d[final_mutation_mask] += np.random.uniform(-0.15, 0.15, np.sum(final_mutation_mask))
    
    # ====================================================================
    # 3. THE HARROWING (Fetal Axonal Retraction - Vectorized)
    # ====================================================================
    # Identify weak connections (-0.1 to 0.1) and apply a 50% probability cull
    harrow_mask = (np.abs(synapses_1d) > 0.0) & (np.abs(synapses_1d) < 0.1) & (np.random.rand(num_synapses) < 0.5)
    synapses_1d[harrow_mask] = 0.0
    
    # ====================================================================
    # 4. ENFORCE DALE'S PRINCIPLE (The Boundary Wall)
    # ====================================================================
    # If a mutation pushed a synapse past 0 into the wrong polarity, it gets crushed to 0.0!
    pos_mask = signs_1d > 0
    neg_mask = signs_1d < 0
    
    synapses_1d[pos_mask] = np.clip(synapses_1d[pos_mask], 0.0, 2.0)
    synapses_1d[neg_mask] = np.clip(synapses_1d[neg_mask], -2.0, 0.0)

    # 5. MUTATE PHYSIOLOGY
    metabolic_chance = mutation_rate * 2.0 
    num_physio = len(physio_dna)
    physio_mask = np.random.rand(num_physio) < metabolic_chance

    gene_ranges = blueprint.physio_max - blueprint.physio_min
    physio_dna += np.random.normal(0, 0.05, num_physio) * gene_ranges * physio_mask
    
    # Homeostatic pressure: After applying noise, pull the value back toward the center
    pull_strength = 0.05 
    mid_point = (blueprint.physio_min + blueprint.physio_max) / 2.0
    physio_dna -= (physio_dna - mid_point) * pull_strength
    physio_dna = np.clip(physio_dna, blueprint.physio_min, blueprint.physio_max)

    # --- PHASE 2: SANITIZATION (Apply Masks) ---
    brain_matrix = synapses_1d.reshape((blueprint.num_neurons, blueprint.num_neurons))
    
    # A. Enforce Anatomy Stencil
    anatomy_2d = blueprint.flat_anatomy_mask.reshape((blueprint.num_neurons, blueprint.num_neurons))
    brain_matrix *= anatomy_2d
    
    # B. ENFORCE SPATIAL WIRING LIMITS (GREY MATTER)
    dist_2d = blueprint.distance_buffer.reshape((blueprint.num_neurons, blueprint.num_neurons))
    is_local = (blueprint.neuron_type == 0).reshape(blueprint.num_neurons, 1)
    spatial_invalid = is_local & (dist_2d > blueprint.r_max)
    brain_matrix[spatial_invalid] = 0.0
    
    # C. Enforce Tier Mask (Phylogenetic Silencer)
    allowed_nodes = curriculum.get_all_unlocked_nodes_up_to(target_tier)
    tier_mask_2d = np.zeros((blueprint.num_neurons, blueprint.num_neurons))
    for src in allowed_nodes:
        for dst in allowed_nodes:
            tier_mask_2d[src, dst] = 1.0
            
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


# ---> NEW FUNCTION: PROTO-SOCIAL NPC BOT LOGIC <---
@njit(fastmath=True, nogil=True)
def step_bots(
    bots_active, bots_x, bots_y, bots_vx, bots_vy, bots_state, bots_timer, bots_health, bots_speed,
    foods_x, foods_y, foods_active, birds_x, birds_y, birds_active,
    env_width, env_height, ambient_temp, p_eat_dist
):
    """
    Simulates the Proto-Social NPC ecosystem.
    States: 0 = Wander, 1 = Sleep (Night or Food Coma), 2 = Forage (Food), 3 = Flee (Bird)
    """
    for b in range(len(bots_x)):
        if not bots_active[b]: continue
        
        target_vx = 0.0
        target_vy = 0.0
        
        # 1. SURVIVAL OVERRIDE: Check for Predators
        fleeing = False
        closest_bird_dist = 99999.0
        bird_dx, bird_dy = 0.0, 0.0
        
        for v in range(len(birds_x)):
            if not birds_active[v]: continue
            dx = birds_x[v] - bots_x[b]
            dy = birds_y[v] - bots_y[b]
            dist = math.sqrt(dx**2 + dy**2)
            # ---> ADD THIS EPSILON PROTECTION <---
            if dist == 0.0:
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
            bots_timer[b] = 0 # Cancel any active food comas!
            
        # 2. THERMODYNAMIC OVERRIDE: Sleep at night (or in freezing cold)
        elif ambient_temp < 20.0:
            bots_state[b] = 1 # SLEEP
            target_vx = 0.0
            target_vy = 0.0
            bots_timer[b] = 0 # Clear timers so they wake up exactly at dawn

        # ---> NEW: 2.5 POSTPRANDIAL SOMNOLENCE (Food Coma) <---
        elif bots_state[b] == 1 and bots_timer[b] > 0:
            bots_timer[b] -= 1
            target_vx = 0.0
            target_vy = 0.0
            # They stay asleep. If timer hits 0, they naturally fall to the Forage block!

        # 3. FORAGING: Seek Food
        else:
            closest_food_dist = 99999.0
            food_dx, food_dy = 0.0, 0.0
            target_food_idx = -1
            
            for f in range(len(foods_x)):
                if not foods_active[f]: continue
                dx = foods_x[f] - bots_x[b]
                dy = foods_y[f] - bots_y[b]
                dist = math.sqrt(dx**2 + dy**2)
                
                # Bots can smell food up to 300px away
                if dist < 300.0 and dist < closest_food_dist:
                    closest_food_dist = dist
                    food_dx = dx
                    food_dy = dy
                    target_food_idx = f
                    
            if target_food_idx != -1:
                bots_state[b] = 2 # FORAGE
                speed_limit = 1.0 # Normal cruising speed
                
                if closest_food_dist < p_eat_dist:
                    # BITE THE FOOD
                    foods_active[target_food_idx] = False
                    
                    # Bots instantly respawn the food so the map doesn't deplete
                    angle = random.uniform(0.0, 2.0 * math.pi)
                    foods_x[target_food_idx] = random.uniform(50.0, env_width - 50.0)
                    foods_y[target_food_idx] = random.uniform(50.0, env_height - 50.0)
                    foods_active[target_food_idx] = True
                    
                    # ---> NEW: TRIGGER THE FOOD COMA <---
                    bots_state[b] = 1 # Force into Sleep State
                    bots_timer[b] = random.randint(300, 600) # Pass out for 300 to 600 frames!
                    target_vx, target_vy = 0.0, 0.0
                    
                else:
                    target_vx = (food_dx / closest_food_dist) * speed_limit
                    target_vy = (food_dy / closest_food_dist) * speed_limit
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
            bots_vx[b] = target_vx # Snap instantly to sprint when fleeing
            bots_vy[b] = target_vy
        else:
            bots_vx[b] = (bots_vx[b] * 0.9) + (target_vx * 0.1) # Smooth turning
            bots_vy[b] = (bots_vy[b] * 0.9) + (target_vy * 0.1)
            
        bots_speed[b] = math.sqrt(bots_vx[b]**2 + bots_vy[b]**2)

        next_x = bots_x[b] + bots_vx[b]
        next_y = bots_y[b] + bots_vy[b]
        
        # Wall Bouncing
        if next_x < 10.0 or next_x > env_width - 10.0:
            bots_vx[b] *= -1.0
            next_x = max(10.0, min(env_width - 10.0, next_x))
        if next_y < 10.0 or next_y > env_height - 10.0:
            bots_vy[b] *= -1.0
            next_y = max(10.0, min(env_height - 10.0, next_y))
            
        bots_x[b] = next_x
        bots_y[b] = next_y



@njit(fastmath=True, nogil=True)
def calculate_tactile_signals(
    worm_x, worm_y, worm_angle, head_radius,
    foods_x, foods_y, foods_active,
    tactile_sensor_nodes, tactile_sensor_angles, tactile_sensor_radii,
    inputs, env_width, env_height
):
    """
    Calculates physical collisions for generalized tactile sensors.
    Spikes the neural input to 1.0 if the sensor overlaps with Food or a Map Boundary (Wall).
    """
    food_radius = 5.0 # Approximate collision size of a food morsel

    for i in range(len(tactile_sensor_nodes)):
        idx = tactile_sensor_nodes[i]
        if idx == -1: continue
        
        # Start silent
        inputs[idx] = 0.0
        
        # 1. Calculate the exact global (X,Y) of this specific sensor on the worm's body
        s_angle = worm_angle + tactile_sensor_angles[i]
        s_radius = head_radius * tactile_sensor_radii[i]
        sx = worm_x + math.cos(s_angle) * s_radius
        sy = worm_y + math.sin(s_angle) * s_radius
        
        # 2. Check Map Boundary Collisions (Pain/Wall Avoidance)
        if sx < 0.0 or sx > env_width or sy < 0.0 or sy > env_height:
            inputs[idx] = 1.0
            continue # Already spiked, no need to check food
            
        # 3. Check Food Collisions (Mouth/Tactile Detection)
        for f in range(len(foods_x)):
            if foods_active[f]:
                # Fast Euclidean distance squared (avoids math.sqrt for speed)
                dist_sq = (sx - foods_x[f])**2 + (sy - foods_y[f])**2
                if dist_sq < (food_radius**2): 
                    inputs[idx] = 1.0
                    break

# =======================================================
# THERMODYNAMICS & TEMPERATURE PHYSICS
# =======================================================
@njit(fastmath=True, nogil=True)
def calculate_ambient_temp(sun_intensity, base_temp, temp_amplitude):
    """
    Calculates the global ambient temperature of the arena in Celsius.
    Currently perfectly bound to sun intensity. 
    (e.g., Night = 15C, High Noon = 40C)
    """
    return base_temp + (sun_intensity * temp_amplitude)

@njit(fastmath=True, nogil=True)
def calculate_thermal_sensors(ambient_temp, inputs, hot_sensor_indices, cold_sensor_indices):
    """
    Splits thermal kinetic energy into two distinct sensory channels.
    Accepts 1D arrays of sensor indices to support 0 to N sensors dynamically.
    Assumes a Thermoneutral Zone (TNZ) of 20C to 25C.
    """
    hot_signal = 0.0
    cold_signal = 0.0

    # TRPV1 (Heat) Activation: Fires above 25C, maxes out at 50C
    if ambient_temp > 25.0:
        hot_signal = min(1.0, (ambient_temp - 25.0) / 25.0)
        
    # TRPM8 (Cold) Activation: Fires below 20C, maxes out at -5C
    elif ambient_temp < 20.0:
        cold_signal = min(1.0, (20.0 - ambient_temp) / 20.0)

    # Broadcast to all dynamically mapped Hot sensors
    for i in range(len(hot_sensor_indices)):
        idx = hot_sensor_indices[i]
        if idx >= 0:
            inputs[idx] = hot_signal
            
    # Broadcast to all dynamically mapped Cold sensors
    for i in range(len(cold_sensor_indices)):
        idx = cold_sensor_indices[i]
        if idx >= 0:
            inputs[idx] = cold_signal


@njit(fastmath=True, nogil=True)
def step_predators(
    birds_active, birds_x, birds_y, birds_vx, birds_vy, birds_state, birds_timer,
    worm_x, worm_y, last_worm_x, last_worm_y, worm_health, active_mask,
    bots_active, bots_x, bots_y, bots_health, bots_speed, bots_state,
    env_width, env_height, p_bird_kill, p_bird_aware, speed_array, sun_intensity
):
	# =======================================================
    # 1. WORM KINEMATICS (Calculate speeds & update history)
    # =======================================================
    for w_idx in range(len(worm_x)):
        if active_mask[w_idx]:
            speed_array[w_idx] = math.sqrt((worm_x[w_idx] - last_worm_x[w_idx])**2 + (worm_y[w_idx] - last_worm_y[w_idx])**2)
            last_worm_x[w_idx] = worm_x[w_idx]
            last_worm_y[w_idx] = worm_y[w_idx]
	
    """The Universal 4-State Predator Kinematics Engine (Used by Headless & Server)"""
    for b in range(len(birds_x)):
        if not birds_active[b]: continue

        # STATE 3: DIGEST & FLEE (Anti-Spawn-Camp)
        if birds_state[b] == 3:
            birds_timer[b] -= 1
            target_vx = birds_vx[b]
            target_vy = birds_vy[b]
            if birds_timer[b] <= 0:
                birds_state[b] = 1  # Drop back to Pause
                birds_timer[b] = 60
        else:
            closest_dist = 99999.0
            target_idx = -1
            target_type = -1 # 0 = Worm, 1 = Bot
            target_dx, target_dy = 0.0, 0.0
            
            # --- VISION MATH ---
            night_penalty = 0.5 + (sun_intensity * 0.5)
            dynamic_aware_radius = p_bird_aware * night_penalty

            # --- SEARCH FOR WORMS ---
            for w_idx in range(len(worm_x)):
                if not active_mask[w_idx] or worm_health[w_idx] <= 0.0: continue
                dx = worm_x[w_idx] - birds_x[b]
                dy = worm_y[w_idx] - birds_y[b]
                dist = math.sqrt(dx**2 + dy**2)
                
                # Factor in T-rex vision and night penalty
                aware_rad = p_bird_kill + 10.0 if speed_array[w_idx] < 0.1 else dynamic_aware_radius
                
                if dist < aware_rad and dist < closest_dist:
                    closest_dist = dist
                    target_idx = w_idx
                    target_type = 0
                    target_dx, target_dy = dx, dy
                    
            # --- SEARCH FOR BOTS ---
            for b_idx in range(len(bots_x)):
                if not bots_active[b_idx] or bots_health[b_idx] <= 0.0: continue
                dx = bots_x[b_idx] - birds_x[b]
                dy = bots_y[b_idx] - birds_y[b]
                dist = math.sqrt(dx**2 + dy**2)
                
                aware_rad = p_bird_kill + 10.0 if bots_speed[b_idx] < 0.1 else dynamic_aware_radius
                
                if dist < aware_rad and dist < closest_dist:
                    closest_dist = dist
                    target_idx = b_idx
                    target_type = 1
                    target_dx, target_dy = dx, dy
                    
            # --- EXECUTE HUNT ---
            if target_idx != -1:
                birds_state[b] = 2  # ATTACK
                speed_limit = 1.5 
                
                if closest_dist > 0.001:
                    target_vx = (target_dx / closest_dist) * speed_limit
                    target_vy = (target_dy / closest_dist) * speed_limit
                else:
                    target_vx, target_vy = 0.0, 0.0 

                if closest_dist < p_bird_kill:
                    if target_type == 0:
                        worm_health[target_idx] -= 25.0
                    elif target_type == 1:
                        # CHOMP THE BOT! (Instantly respawn it to keep ecosystem alive)
                        bots_x[target_idx] = random.uniform(50.0, env_width - 50.0)
                        bots_y[target_idx] = random.uniform(50.0, env_height - 50.0)
                        bots_state[target_idx] = 0
                        bots_health[target_idx] = 100.0
                    
                    # ENTER STATE 3 (FLEE!)
                    birds_state[b] = 3
                    birds_timer[b] = 180
                    flee_angle = np.random.uniform(0.0, 2.0 * math.pi)
                    birds_vx[b] = math.cos(flee_angle) * 3.0
                    birds_vy[b] = math.sin(flee_angle) * 3.0
                    target_vx, target_vy = birds_vx[b], birds_vy[b]

            else:
                if birds_state[b] == 2:
                    birds_state[b] = 1 # Lost target, Pause
                    birds_timer[b] = 60
                    target_vx, target_vy = 0.0, 0.0
                elif birds_state[b] == 1:
                    target_vx, target_vy = 0.0, 0.0
                    birds_timer[b] -= 1
                    if birds_timer[b] <= 0:
                        birds_state[b] = 0 # Wander
                        birds_timer[b] = np.random.randint(60, 180) 
                        angle = np.random.uniform(0.0, 2.0 * math.pi)
                        birds_vx[b] = math.cos(angle) * 0.5
                        birds_vy[b] = math.sin(angle) * 0.5
                elif birds_state[b] == 0:
                    target_vx = birds_vx[b]
                    target_vy = birds_vy[b]
                    birds_timer[b] -= 1
                    if birds_timer[b] <= 0:
                        birds_state[b] = 1 # Pause
                        birds_timer[b] = np.random.randint(30, 90) 

        # Apply velocity
        if birds_state[b] == 2 or birds_state[b] == 3:
            birds_vx[b] = target_vx # Snap to hunt/flee instantly
            birds_vy[b] = target_vy
        else:
            birds_vx[b] = (birds_vx[b] * 0.9) + (target_vx * 0.1)
            birds_vy[b] = (birds_vy[b] * 0.9) + (target_vy * 0.1)
        
        # Position Update & Wall Bouncing (Crucial for Fleeing!)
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

# ---> ADD THIS NEW SHARED FUNCTION <---
@njit(fastmath=True, nogil=True)
def calculate_olfactory_signals(
    worm_x, worm_y, worm_angle, head_radius,
    targets_x, targets_y, targets_active,
    sensor_nodes, sensor_angles, sensor_radii,
    smell_falloff, inputs
):
    """Universal scent calculator. Used by the physics step AND the remote MMO client!"""
    for s in range(len(sensor_nodes)):
        node_idx = sensor_nodes[s]
        world_angle = worm_angle + sensor_angles[s]
        nostril_x = worm_x + (math.cos(world_angle) * head_radius * sensor_radii[s])
        nostril_y = worm_y + (math.sin(world_angle) * head_radius * sensor_radii[s])

        total_smell = 0.0
        for t in range(len(targets_x)):
            if targets_active[t]:
                dx = targets_x[t] - nostril_x
                dy = targets_y[t] - nostril_y
                dist = math.sqrt(dx**2 + dy**2)

                if dist < 400.0: 
                    base_intensity = 1.0 / (1.0 + (dist / smell_falloff)) 
                    
                    # Directional Scent Shadowing
                    angle_to_target = math.atan2(dy, dx)
                    angle_diff = abs((angle_to_target - world_angle + math.pi) % (2 * math.pi) - math.pi)
                    directional_mult = 0.01 + 0.99 * max(0.0, math.cos(angle_diff))
                    
                    total_smell += (base_intensity * directional_mult)
                    
        # The 100x Amplifier & Arctan Compression
        inputs[node_idx] = math.atan(total_smell * 10.0) / (math.pi / 2.0)


@njit(fastmath=True, nogil=True)
def physics_step(
    fast_mode, frames_lived, 
    motor_l, motor_r,
    worm_x, worm_y, worm_angle, stomach, max_stomach, worm_health,
    foods_x, foods_y, foods_active,
    birds_active, birds_x, birds_y,
    birds_vx, birds_vy, birds_state, birds_timer,
    bots_active, bots_x, bots_y,
    env_width, env_height, max_life_frames,
    env_params, speed_array, sun_intensity,
    inputs,               # Pass inputs array so physics can write to it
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
    
    #Temp sensors
    hot_sensor_indices, 
    cold_sensor_indices,
    ambient_temp,
    
    # Tactile
    tactile_sensor_nodes,
    tactile_sensor_angles,
    tactile_sensor_radii
    
):
    p_smell_falloff = env_params[0]
    p_eat_dist      = env_params[1]
    p_bird_kill     = env_params[2]
    p_bird_aware    = env_params[3]
    base_temp       = env_params[6]
    temp_amplitude  = env_params[7]
    """
    SINGLE SOURCE OF TRUTH FOR THE PHYSICAL UNIVERSE.
    Used by headless.py, headed.py, and server.py.
    """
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
    orbit_radius = env_params[5]  # How far the sun swings

    cycle_speed = env_params[4]
    
    # FIX: Use 'frames_lived' and 'worm_x[0]' directly (No 'self.' in Numba!)
    time_of_day = frames_lived * cycle_speed

    # 1. Calculate Sun Position (Arcs across the sky)
    sun_x = map_center_x + (math.cos(time_of_day) * orbit_radius)
    sun_y = map_center_y + (math.sin(time_of_day) * orbit_radius)

    # 2. Calculate Global Intensity (Altitude)
    sun_intensity = max(0.0, math.sin(time_of_day))

    # 3. Stereoscopic Vision (The Eye Activation Math)
    dx = sun_x - worm_x[0]
    dy = sun_y - worm_y[0]
    distance_to_sun = math.sqrt(dx**2 + dy**2)

    # Light reaches a maximum of 600 pixels before fading to 0
    light_power = max(0.0, 1.0 - (distance_to_sun / 600.0)) * sun_intensity

    eye_l_activation = 0.0
    eye_r_activation = 0.0

    if light_power > 0:
        angle_to_sun = math.atan2(dy, dx)
        rel_angle = angle_to_sun - worm_angle[0]
        # Normalize the angle between -pi and +pi
        rel_angle = (rel_angle + math.pi) % (2.0 * math.pi) - math.pi
        
        # Calculate Receptive Fields
        eye_l_activation = light_power * max(0.0, math.cos(rel_angle - (math.pi / 4.0)))
        eye_r_activation = light_power * max(0.0, math.cos(rel_angle + (math.pi / 4.0)))
    


    # ====================================================================
    # 1. METABOLICS & AGE
    # ====================================================================
    if frames_lived > max_life_frames:
        is_dead = True
        death_reason_code = 0  # Old Age / Immortality Achieved
        
    #This is the metabolic cost of the rest of the "body"
    stomach[0] -= 0.01

    # ====================================================================
    # 2. MOVEMENT (Differential Drive)
    # ====================================================================
    thrust = (motor_l + motor_r) * 1.5 
    rotation = (motor_l - motor_r) * 0.1
    worm_angle[0] += rotation
    
    next_x = worm_x[0] + math.cos(worm_angle[0]) * thrust
    next_y = worm_y[0] + math.sin(worm_angle[0]) * thrust
    
    # ====================================================================
    # 3. BOUNDARY COLLISIONS (Whiskers & Motor-Intent Pain)
    # ====================================================================
    # X-Axis (Left / Right)
    if next_x <= 25.0: 
        touch_l = True
        if next_x <= 10.0 and motor_l > 0.0:  # Actively pushing left motor against wall
            pain_l = True
        if next_x <= 10.0:
            next_x = 10.0
            
    elif next_x >= env_width - 25.0: 
        touch_r = True
        if next_x >= env_width - 10.0 and motor_r > 0.0: # Actively pushing right motor
            pain_r = True
        if next_x >= env_width - 10.0:
            next_x = env_width - 10.0
            
    # Y-Axis (Top / Bottom) - Mapped to L/R touches for 2D spatial awareness
    if next_y <= 25.0:
        touch_l = True
        if next_y <= 10.0 and (motor_l > 0.0 or motor_r > 0.0):
            pain_l = True
        if next_y <= 10.0:
            next_y = 10.0
            
    elif next_y >= env_height - 25.0:
        touch_r = True
        if next_y >= env_height - 10.0 and (motor_l > 0.0 or motor_r > 0.0):
            pain_r = True
        if next_y >= env_height - 10.0:
            next_y = env_height - 10.0

    worm_x[0] = next_x
    worm_y[0] = next_y
    # ---> THE NEW WALL DAMAGE MECHANIC <---
    # If the worm is actively trying to thrust through the glass, cause blunt force trauma.
    if pain_l or pain_r:
        worm_health[0] -= 0.5

    # =======================================================
    # 4. FOOD CONSUMPTION (THE BITE)
    # =======================================================
    p_eat_dist = env_params[1]
        
    for f in range(len(foods_x)):
        if foods_active[f]:
            dist = math.sqrt((worm_x[0] - foods_x[f])**2 + (worm_y[0] - foods_y[f])**2)
            # ---> ADD THIS EPSILON PROTECTION <---
            if dist == 0.0:
                dist = 0.0001
                
            # If food is within eating range...
            if dist < p_eat_dist:
                # ---> NEW: DIRECTIONAL BITE CHECK <---
                # Calculate the angle from the worm to the food
                fx = foods_x[f] - worm_x[0]
                fy = foods_y[f] - worm_y[0]
                food_angle = math.atan2(fy, fx)
                    
                # Calculate the difference between where the worm is facing and the food
                angle_diff = (food_angle - worm_angle[0])
                    
                # Normalize the angle to [-PI, PI] to handle wrapping
                angle_diff = (angle_diff + math.pi) % (2 * math.pi) - math.pi
                    
                # If the food is within +/- 60 degrees of the front (1.047 radians)
                # It successfully bites the food!
                if abs(angle_diff) < 1.047:
                    foods_active[f] = False
                    stomach[0] = min(max_stomach, stomach[0] + 2000.0)
            
                    # Respawn food in a new random location
                    angle = random.uniform(0, 2 * math.pi)
                    foods_x[f] = (env_width / 2.0) + math.cos(angle) * random.uniform(50, env_width/2 - 50)
                    foods_y[f] = (env_height / 2.0) + math.sin(angle) * random.uniform(50, env_height/2 - 50)
                    meal_triggered = True
           

    # ====================================================================
    # 5. HAZARDS (The 2D One-Bite Mechanic)
    # ====================================================================
    # Ensure constants are extracted from env_params
    p_bird_kill = env_params[2]
    p_bird_aware = env_params[3]
    bird_attacking = False

    # Create a dummy active mask because Headless Trainer only simulates 1 living worm
    active_mask = np.ones(len(worm_x), dtype=np.bool_)
    
    #step_predators(
    #    birds_active, birds_x, birds_y, birds_vx, birds_vy, birds_state, birds_timer,
    #    worm_x, worm_y, worm_health, active_mask, 
    #    env_width, env_height, p_bird_kill, p_bird_aware, speed_array, sun_intensity
    #)
    
    # =======================================================
    # 6. GEOMETRIC FOOD OLFACTION (Chemical A)
    # =======================================================
    # (Requires: inputs, food_sensor_nodes, food_sensor_angles, food_sensor_radii, head_radius passed to physics_step)
    
    #p_smell_falloff=12
    p_smell_threshold=400
	
    calculate_olfactory_signals(worm_x[0], worm_y[0], worm_angle[0], head_radius, foods_x,foods_y,foods_active, food_sensor_nodes, food_sensor_angles, food_sensor_radii, p_smell_falloff, inputs)
    calculate_olfactory_signals(worm_x[0], worm_y[0], worm_angle[0], head_radius, birds_x,birds_y,birds_active, bird_sensor_nodes, bird_sensor_angles, bird_sensor_radii, p_smell_falloff, inputs)
    calculate_olfactory_signals(worm_x[0], worm_y[0], worm_angle[0], head_radius, bots_x,bots_y,bots_active, bots_sensor_nodes, bots_sensor_angles, bots_sensor_radii, p_smell_falloff, inputs)
    
    #Calculate temperature currently just ambient
    ambient_temp = calculate_ambient_temp(sun_intensity, base_temp, temp_amplitude)
    
    calculate_thermal_sensors(ambient_temp, inputs, hot_sensor_indices, cold_sensor_indices) 

        # =======================================================
        # X. TACTILE & MOUTH SENSORS
        # =======================================================
        # Place this right after your olfaction/thermal calls!
    calculate_tactile_signals(worm_x[0], worm_y[0], worm_angle[0], head_radius,foods_x, foods_y, foods_active,tactile_sensor_nodes, tactile_sensor_angles, tactile_sensor_radii,
            inputs, env_width, env_height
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
from numba.typed import List

@njit(fastmath=True, nogil=True)
def brain_step(
    # --- CONTEXT ---
    fast_mode, frames_lived,
    
    # --- DYNAMIC STATE ---
    activations, weights, inputs, neuron_health,
    calcium, vesicles, traces, node_traces, 
    astrocyte_gaba, ambient_gaba, dopamine, serotonin, norepinephrine, acetylcholine, melatonin, stomach, max_stomach,
    allowed_node_mask, resurrected_nodes, resurrected_domains, coma_counter, 
    refractory_timers, node_to_domain, 
    signals, node_signs, 

    # ---> NEW: SLEEP DYNAMICS ARRAYS <---
    adenosine_pool, metabolic_waste, 
    
    # ---> SFA: Spike Frequency Adaption (Calcium fatigue) <---
    neuron_fatigue,

    # ---> STC: Synaptic Tagging & Capture
    synaptic_tags,
    # ---> NEW: WIRING ECONOMY ARRAYS <---
    neuron_type, distance_buffer, r_max,
    # --- LOGGING ---
    neurogenesis_events,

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

    # --- DYNAME BIOLOGY MASKS ---
    protected_nodes_mask, neuro_domains_mask,
    idx_hunger_hypothalamus, idx_amygdala_bla, idx_amygdala_cea, idx_sated, idx_eye_l, idx_eye_r,
    vlpo_state, idx_pain_l, idx_pain_r, idx_pain_int, syncytium_adjacency, motor_domain_mask,
    p_coma_thresh, p_seiz_thresh, p_toxic_thresh, p_sleep_thresh, circadian_phase, idx_scn, hot_sensor_indices, cold_sensor_indices
):
    """
    SINGLE SOURCE OF TRUTH FOR NEUROCHEMISTRY.
    """
    # Unpack the Worm's Unique Physiology Genome
    worm_lr         = physio_dna[0]  
    p_basal_metab   = physio_dna[3]
    p_astro_cost    = physio_dna[4]
    p_heal_mult     = physio_dna[5]
    p_excitotox_dmg = physio_dna[6]
    p_gaba_start    = physio_dna[7]
    p_gaba_mult     = physio_dna[8]
    p_apoptosis_calc= physio_dna[9]
    p_act_thresh    = physio_dna[10]
    p_global_inhib  = physio_dna[11]
    p_neuro_prob    = physio_dna[14]
    p_neuro_demand  = physio_dna[15]
    fear_threshold  = physio_dna[16]
    #JDC
    hunger_veto_strength = float(physio_dna[17])
     
    next_activations = np.zeros(num_neurons, dtype=np.float64)

    pain_signal = max(inputs[idx_pain_int], inputs[idx_pain_l], inputs[idx_pain_r])
    orexin_level = max(0.0, 1.0 - (stomach[0] / max_stomach))
    
    # ====================================================================
    # 0. REFRACTORY TIMERS & GLOBAL INHIBITION
    # ====================================================================
    for i in range(num_neurons):
        if refractory_timers[i] > 0:
            refractory_timers[i] -= 1
            
    inhibition = np.sum(activations) * p_global_inhib

    # ====================================================================
    # 1. ASTROCYTE METABOLISM & RECYCLING (DOMAIN-LEVEL)
    # ====================================================================
    for d in range(num_domains): 
        # A. Vacuum and Recycle Ambient GABA (95% efficient)
        if ambient_gaba[d] > 0.0:
            decayed_gaba = ambient_gaba[d] * 0.1  # 10% synaptic clearance per frame
            ambient_gaba[d] -= decayed_gaba
            
            # 95% is recycled directly back into the Astrocyte reserve!
            astrocyte_gaba[d] += (decayed_gaba * 0.95)

        # B. Synthesize missing GABA from Stomach ATP
        if astrocyte_gaba[d] < max_astrocyte_gaba and stomach[0] > 0.0:
            missing_gaba = max_astrocyte_gaba - astrocyte_gaba[d]
            
            # Only synthesize what we need, capped by recovery rate
            synthesis_amount = min(gaba_recovery_rate, missing_gaba)
            astrocyte_gaba[d] += synthesis_amount
            
            # Calculate a proportional ATP tax based on how much was ACTUALLY synthesized
            proportional_tax = (synthesis_amount / gaba_recovery_rate) * gaba_atp_tax
            stomach[0] -= proportional_tax

        # C. Safety Cap
        if astrocyte_gaba[d] > max_astrocyte_gaba:
            astrocyte_gaba[d] = max_astrocyte_gaba

    # ====================================================================
    # Primordial eyes
    # ====================================================================
    # 1. Environmental & Homeostatic Sensors
    # Dynamically reads whatever nodes the JSON assigned to the eyes!
    current_light = (inputs[idx_eye_l] + inputs[idx_eye_r]) / 2.0 

    
    # ====================================================================
    # A. AVERSIVE ENCODING (SEROTONIN PUNISHMENT)
    # Happens EVERY time pain is felt, awake or asleep!
    # ====================================================================
    if pain_signal > 0.05:  # Low threshold so even minor bumps teach a lesson
        for d in range(num_domains):
            # Proportional punishment: Harder hits = bigger Serotonin spikes
            serotonin[d] += (pain_signal * 1.5) 
                
            # Enforce biological ceiling (if you raised the hard cap to 200, use that instead!)
            if serotonin[d] > 10.0:
                serotonin[d] = 10.0

    # ====================================================================
    # B. THE SUBCORTICAL WAKEUP REFLEX
    # Only triggers if the worm is actively asleep AND the pain is severe
    # ====================================================================
    if vlpo_state[0] > 0 and pain_signal > 0.5:
        # 1. Shatter the Sleep Latch
        vlpo_state[0] = 0       
                
        for d in range(num_domains):
            # 2. Purge Sleep Pressure (Prevents instantly falling back asleep)
            adenosine_pool[d] = 0.0
                
            # 3. Chemical Shock
            acetylcholine[d] = 0.2  # Wakes up groggy
            norepinephrine[d] = 1.0 # Instant panic/adrenaline spike!
            # NOTE: Serotonin is no longer spiked here, because Block A already handled it!

            # 4. Clear Motor Inhibition        
            ambient_gaba[d] = 0.0
                
        # 5. Flood the Amygdala
        inputs[idx_amygdala_cea] = 1.0 
    
    


    # ====================================================================
    # 2. SHORT-TERM PLASTICITY & POTENTIATION (STP/STD)
    # ====================================================================
    signals.fill(0.0) 
    for i in range(num_neurons):
        d = node_to_domain[i]
            
        # ====================================================================
        # ---> UPGRADED: THE TARGETED DREAM GENERATOR (REM ONLY) <---
        # During REM sleep, ACh no longer triggers random, chaotic spikes.
        # It selectively harvests and replays only nodes involved in 'Tagged' synapses!
        # ====================================================================

        # If the neuron is currently quiet, but we are in REM sleep (High ACh)...
        # Using > 0.5 safely bypasses floating-point decay errors!
        if activations[i] == 0.0 and acetylcholine[d] > 0.4 and vlpo_state[0] == 2:
            has_tag = False
            for j in range(num_neurons):
                # Search for strong biochemical tags attached to this node
                if synaptic_tags[i * num_neurons + j] > 0.1 or synaptic_tags[j * num_neurons + i] > 0.1:
                    has_tag = True
                    break
            
            if has_tag and np.random.rand() < 0.1:
                activations[i] = 1.0 # Targeted, offline replay spike!

        # ASTROCYTE VESICLE RECOVERY (GUT-GATED)
        if stomach[0] > 0.0:
            vesicles[i] += vesicle_recovery_rate
            if vesicles[i] > max_vesicle_pool:
                vesicles[i] = max_vesicle_pool

        # --- CALCIUM SPIKE & DECAY ---
        if activations[i] > 0.0:
            calcium[i] += calcium_spike
        calcium[i] *= calcium_decay 


        
        # --- VESICLE DEPLETION & SIGNAL RELEASE ---
        if activations[i] > 0.0:
            potentiation = 1.0 + calcium[i]
            release_attempt = activations[i] * vesicle_depletion_rate * vesicles[i] * potentiation
            
            actual_release = release_attempt
            if actual_release > vesicles[i]: actual_release = vesicles[i]
            
            # Mechanic III (Part A): Grogginess Dampener
            fatigue_penalty = max(0.2, 1.0 - (metabolic_waste[i] / p_toxic_thresh))
            
            signals[i] = (actual_release / vesicle_depletion_rate) * node_signs[i] * fatigue_penalty
            vesicles[i] -= actual_release
            



    # ====================================================================
    # 2.5 THE AMYGDALA CONFLICT (Norepinephrine vs. Serotonin)
    # ====================================================================
    # 1. Base Threat Level (Read from external sensors and internal trauma)
    base_threat = max(inputs[idx_amygdala_cea], pain_signal)

    # 2. The Local Neural Veto (Hypothalamus/Hunger still applies a baseline suppression)
    hunger_level = float(activations[idx_hunger_hypothalamus])
    hunger_inhibition = float(hunger_level * hunger_veto_strength)
    
    effective_threat = max(0.0, base_threat - hunger_inhibition)

    if effective_threat > 0.1:
        for d in range(num_domains):
            # 3. Norepinephrine (NE) acts as a panic multiplier.
            # ---> NEW: We now use the lingering global array instead of raw sensory input!
            ne_multiplier = 1.0 + (norepinephrine[d] * 0.8)
        
            # 4. Serotonin (5-HT) acts as a resilience dampener.
            # If Serotonin is high (from recent LTD learning), the Amygdala is suppressed.
            serotonin_dampener = 1.0 - (serotonin[d] * 0.7) # Up to 70% suppression
        
            # 5. The Final Modulated Fear Signal
            perceived_threat = effective_threat * ne_multiplier * serotonin_dampener
        
        	# 6. The "Freeze" Reflex
        	# Only trigger the crippling GABA freeze if the modulated threat exceeds the threshold.
            if perceived_threat > fear_threshold: 
                if neuro_domains_mask[d]:
                    ambient_gaba[d] += 0.5
                    if ambient_gaba[d] > 10.0: ambient_gaba[d] = 10.0

        # Suppress the Hypothalamus (Panic overrides digestion)
        inputs[idx_hunger_hypothalamus] -= 1.0
        inputs[idx_sated] -= 1.0


    # ====================================================================
    # OREXIN & FOCUS MODULATION (Hoisted outside loops for Numba performance)
    # ====================================================================
    # Stomach empty (0) -> Orexin is 1.0 (Hyper-focused)
    # Stomach full (max) -> Orexin is 0.0 (Lax / Food Coma)

    # Invert it for noise: High Orexin (1.0) means 0.0 noise multiplier (Pure Instinct)
    noise_multiplier = 1.0 - orexin_level
    
    # ====================================================================
    # 8.5 THALAMIC GATING (The Sensory Disconnect)
    # ====================================================================
    # If the organism is asleep, the Thalamus actively blocks sensory 
    # data from the external world from entering the neural grid.
    if vlpo_state[0] > 0:
        for i in range(num_neurons):
            # Assuming Domain 0 represents your environmental sensors.
            # This mathematically "unplugs" the eyes and nose while sleeping,
            # ensuring dreams are driven ONLY by internal memory traces.
            #FIX THIS HARDCODING
            if node_to_domain[i] < 8:
                inputs[i] = 0.0


    # ====================================================================
    # 3. FORWARD PASS (Matrix Multiplication & The Spiking Threshold)
    # ====================================================================
    for i in range(num_neurons):
        if allowed_node_mask[i] == 0.0 or refractory_timers[i] > 0 or neuron_health[i] <= 0.0:
            continue
        d = node_to_domain[i]
        # Compute noise values using our hoisted multiplier
        noise_val = np.random.uniform(-0.2, 0.2) * noise_multiplier        
        signal_in = inputs[i] + noise_val - inhibition
        
        # Synaptic accumulation pass
        for j in range(num_neurons):
            if allowed_node_mask[j] > 0.0 and neuron_health[j] > 0.0:
                weight_idx = j * num_neurons + i
                if weights[weight_idx] != 0.0:
                    signal_in += signals[j] * weights[weight_idx]

        # --- TIER 1 & 2: ASTROCYTE GABA BRAKE & EXCITOTOXICITY ---
        if calcium[i] > p_gaba_start:
            gaba_needed = (calcium[i] - p_gaba_start) * p_gaba_mult
            gaba_available = astrocyte_gaba[d]
            
            if gaba_available >= gaba_needed:
                gaba_applied = gaba_needed
            else:
                gaba_applied = gaba_available  
                
            astrocyte_gaba[d] -= gaba_applied
            signal_in -= gaba_applied
            
        # APPLY THE SYSTEMIC FEAR INHIBITION HERE:
        signal_in -= ambient_gaba[d]
        
        # Mechanic III (Part A): Basal Protein Turnover (Constant wear and tear)
        metabolic_waste[i] += (p_basal_metab * 0.005)
        
        if calcium[i] > p_apoptosis_calc:
            # Mechanic III (Part B): Excitotoxicity becomes Waste
            metabolic_waste[i] += p_excitotox_dmg 

        # ====================================================================
        # ---> NEW: INTRINSIC PLASTICITY (SFA FIRING CHECK) <---
        # The neuron's genetic activation threshold is dynamically shifted 
        # higher by its current accumulated fatigue!
        # ====================================================================
        if signal_in > (p_act_thresh + neuron_fatigue[i]):
            next_activations[i] = 1.0
            refractory_timers[i] = 2.0 
            
            # ---> THE K+ PENALTY <---
            # Firing an action potential instantly adds fatigue to the neuron
            neuron_fatigue[i] += 0.05


            # Adenosine Accumulation (Sleep Pressure)
            # this was 0.2 changed to 0.5
            #sleep_pressure = max(0.0, (0.2 / num_neurons) - ((serotonin[d] * 0.5) / num_neurons))           
            sleep_pressure = max(0.0, 0.2  - ((serotonin[d] * 0.5) / num_neurons)) 
            # 1. Action potentials always cost ATP (even in dreams!)
            stomach[0] -= sleep_pressure
            # 2. ONLY accumulate Sleep Pressure (Adenosine) if the worm is physically awake
            if vlpo_state[0] == 0:
                adenosine_pool[d] += sleep_pressure            
        else:
            next_activations[i] = 0.0
    if stomach[0] < 0.0: stomach[0] = 0.0
    # ====================================================================
    # 4. SYNAPTIC TAGGING & NEO-HEBBIAN CAPTURE (3-FACTOR PLASTICITY)
    # ====================================================================
    for i in range(num_neurons):
        if neuron_health[i] < 0.0: neuron_health[i] = 0.0
        elif neuron_health[i] > 1.0: neuron_health[i] = 1.0

    
    for i in range(num_neurons):
        if neuron_health[i] <= 0.0:
            continue

        for j in range(num_neurons):
            if neuron_health[j] <= 0.0:
                continue
            w_idx = i * num_neurons + j
            d = node_to_domain[j]
            # Extract the current weight
            w = weights[w_idx] 
            
            if w != 0.0:

                            
                # ---> UPGRADED: STEP 1: SETTING THE TAG (Early-Phase LTP) <---
                # Biochemical tags are only set if both neurons were active AND the receiving 
                # neuron experienced a high-calcium burst. This filters out random noise!
                if node_traces[i] > 0.1 and node_traces[j] > 0.1 and calcium[i] > (p_gaba_start * 0.5):
                    synaptic_tags[w_idx] += 0.05
                    if synaptic_tags[w_idx] > 1.0: synaptic_tags[w_idx] = 1.0

                # ---> UPGRADED: STEP 2: PROTEIN CAPTURE (Late-Phase LTP/LTD) <---
                # Dopamine and Serotonin can ONLY structurally consolidate synapses that have a tag!
                if synaptic_tags[w_idx] > 0.01:
            
                    # DOPAMINE: REWARD (Long-Term Potentiation)
                    if dopamine[d] > 0.05:
                        effective_lr = (worm_lr * 0.05) * acetylcholine[d]
                        # CRITICAL: We now multiply by the TAG, not the raw, noisy traces!
                        ltp = dopamine[d] * synaptic_tags[w_idx] * effective_lr
                        
                        if ltp > 0.0001:
                            if w > 0: w += ltp
                            else: w -= ltp
                                
                    # SEROTONIN: PUNISHMENT (Long-Term Depression)
                    if serotonin[d] > 0.05:
                        effective_lr = (worm_lr * 0.05) * acetylcholine[d]
                        ltd = serotonin[d] * synaptic_tags[w_idx] * effective_lr
                        
                        if ltd > 0.0001:
                            if w > 0.0:
                                w -= ltd
                                if w < 0.0: w = 0.0
                            else:
                                w += ltd
                                if w > 0.0: w = 0.0
                                
                    # ---> UPGRADED: STEP 3: REM SLEEP OFFLINE CONSOLIDATION <---
                    # During REM sleep, high ACh acts as an internal reward signal to systematically
                    # lock in the tagged survival memories from the day.
                    if vlpo_state[0] == 2 and acetylcholine[d] > 0.5:
                        rem_ltp = acetylcholine[d] * synaptic_tags[w_idx] * (worm_lr * 0.02)
                        if w > 0: w += rem_ltp
                        else: w -= rem_ltp
                        # The tag is physically consumed as it structurally solidifies
                        synaptic_tags[w_idx] *= 0.9

                # TRACE-PENALTY STDP (The Lazy Bystander Tax)
                # This explicitly targets untagged, noisy bystanders to keep the brain sparse.
                elif frames_lived > 100 and node_traces[i] > 0.1 and node_traces[j] < 0.01:
                    penalty = 0.0005 * dopamine[d]
                    if w > 0.0:
                        w -= penalty
                        if w < 0.0: w = 0.0
                    else:
                        w += penalty
                        if w > 0.0: w = 0.0
                        
                # Tags fade naturally over time (~200 frames) if not captured by Dopamine/REM
                synaptic_tags[w_idx] *= 0.9999 
                        
            w *= flat_anatomy_mask[w_idx]
       
            if w < -2.0: w = -2.0
            elif w > 2.0: w = 2.0
            
            weights[w_idx] = w               
    # ====================================================================
    # 5. TROPHIC STARVATION (ASTROCYTE CAPITALISM) & DIGESTION
    # ====================================================================
    living_cells = 0.0
    for i in range(num_neurons):
        if neuron_health[i] > 0.0:
            living_cells += 1.0
            
            if not protected_nodes_mask[i]:
                if node_traces[i] > 0.02:
                    if neuron_health[i] < 1.0:
                        neuron_health[i] += 0.001
                        if neuron_health[i] > 1.0: neuron_health[i] = 1.0
                else:
                    if frames_lived > 200:
                        neuron_health[i] -= 0.00005
                    
                        if neuron_health[i] <= 0.0:
                            neuron_health[i] = 0.0  
                            node_traces[i] = 0.0
                            for j in range(num_neurons):
                                weights[i * num_neurons + j] = 0.0  
                                weights[j * num_neurons + i] = 0.0  

    if stomach[0] > 0.0:
        # 1. Calculate the base structural cost (How many cells are alive?)
        base_drain = p_basal_metab * (living_cells / float(num_neurons))
        
        # 2. The Orexin Tax: High focus (orexin = 1.0) costs 50% more ATP to maintain
        cognitive_load_multiplier = 1.0 + (orexin_level * 0.5)
        
        # 3. Apply the final dynamic drain
        stomach[0] -= base_drain * cognitive_load_multiplier

    # ====================================================================
    # ---> UPGRADED: HYBRID WIRING ECONOMY & ASTROCYTE CAPITALISM <---
    # ====================================================================
    # We must explicitly pass neuron_type, distance_buffer, and r_max into 
    # the brain_step() function arguments to use them here!
    
    for d_idx in range(len(domain_offsets) - 1):
        start = domain_offsets[d_idx]
        end = domain_offsets[d_idx + 1]
        
        domain_demand = 0.0
        
        # 1. Calculate Local Demand and Enforce Spatial Physics
        for idx in range(start, end):
            i = flat_domains[idx]
            domain_demand += node_traces[i]
            
            # ---> THE WIRING AUDIT (Runs on every outgoing synapse from this node) <---
            if frames_lived > 200: # Only prune after the perinatal grace period
                for j in range(num_neurons):
                    w_idx = i * num_neurons + j
                    if weights[w_idx] != 0.0:
                        
                        # Rule A: The Grey Matter Cutoff (Type 0)
                        if neuron_type[i] == 0 and distance_buffer[w_idx] > r_max:
                            weights[w_idx] = 0.0 # Instant amputation!
                            
                        # Rule B: The White Matter Distance Tax (Type 1)
                        elif neuron_type[i] == 1:
                            # Calculate the length of the specific axon
                            wire_length = distance_buffer[w_idx]
                            
                            # The metabolic cost scales linearly with distance (lambda = 0.5)
                            # E.g., A wire 10 pixels long costs 5x more ATP to maintain!
                            distance_tax_multiplier = 1.0 + (0.5 * wire_length)
                            
                            # Bill the stomach for the specific wire!
                            stomach[0] -= (p_astro_cost * 0.01 * distance_tax_multiplier)
                            
                            # If the synapse is lazy (trace is low), the Astrocytes damage it
                            if node_traces[i] < 0.05 and node_traces[j] < 0.05:
                                weights[w_idx] *= 0.999 # Slow decay for expensive, unused highways

            
        # ---> THE FIX: PREVENT PHANTOM BILLING <---
        # If the domain is completely silent or dead, it costs 0 ATP to maintain.
        # If it is active, it costs a minimum baseline of 1.0.
        if domain_demand < 1e-10:
            domain_demand = 0.0
        else:
            domain_demand = max(domain_demand, 1.0)

        if domain_demand > 0.0:
            energy_cost = domain_demand * p_astro_cost
            
            if stomach[0] >= energy_cost:
                stomach[0] -= energy_cost
                
                heal_amount = decay_rate * p_heal_mult
                for i in range(start, end):
                    n_idx = flat_domains[i]
                    neuron_health[n_idx] += (node_traces[n_idx] / domain_demand) * heal_amount
                    
                if neuro_domains_mask[d_idx] and stomach[0] > (max_stomach * 0.8) and domain_demand > p_neuro_demand:
                    if np.random.rand() < p_neuro_prob:
                        
                        num_dead = 0
                        for i in range(start, end):
                            node_id = flat_domains[i]
                            if neuron_health[node_id] <= 0 and allowed_node_mask[node_id]:
                                num_dead += 1

                        if num_dead > 0:
                            pick = np.random.randint(0, num_dead)
                            dead_count = 0
                            revive_idx = -1
                            for i in range(start, end):
                                node_id = flat_domains[i]
                                if neuron_health[node_id] <= 0 and allowed_node_mask[node_id]:
                                    if dead_count == pick:
                                        revive_idx = node_id
                                        break
                                    dead_count += 1
                            
                            if revive_idx != -1:
                                neuron_health[revive_idx] = 1.0
                                
                                for j in range(num_neurons):
                                    out_idx = revive_idx * num_neurons + j
                                    in_idx = j * num_neurons + revive_idx
                                    weights[out_idx] = np.random.uniform(-0.5, 0.5) * flat_anatomy_mask[out_idx] * flat_tier_mask[out_idx]
                                    weights[in_idx] = np.random.uniform(-0.5, 0.5) * flat_anatomy_mask[in_idx] * flat_tier_mask[in_idx] 
                                    
                                if not fast_mode:
                                    resurrected_nodes[revive_idx] = True
                                    resurrected_domains[revive_idx] = d_idx   

    # ====================================================================
    # 6. APOPTOSIS, SYNAPTIC RENORMALIZATION & SFA RECOVERY
    # ====================================================================
    is_nrem = (vlpo_state[0] == 1)
    
    for i in range(num_neurons):
        if activations[i] > 0: 
            node_traces[i] = 1.0 
        else: 
            node_traces[i] *= trace_decay 
            
        if stomach[0] <= 0.0:
            neuron_health[i] -= decay_rate

        # Mechanic III (Part C): Stage 2 Toxicity Damage
        if metabolic_waste[i] > p_toxic_thresh:
            neuron_health[i] -= decay_rate * 2.0

        # ====================================================================
        # ---> NEW: SFA RECOVERY (Intrinsic Plasticity) <---
        # Even if a neuron is seizing, it slowly recovers its baseline threshold.
        # ====================================================================
        neuron_fatigue[i] -= 0.005 
      
        # Enforce the strict biological limits to prevent "Phantom Panics" and Lobotomies
        if neuron_fatigue[i] < 0.0: 
            neuron_fatigue[i] = 0.0
        elif neuron_fatigue[i] > 0.4: 
            neuron_fatigue[i] = 0.4


        # ====================================================================
        # Mechanic II: Synaptic Renormalization (The SHY Hypothesis)
        # ====================================================================
        if is_nrem:
            # We are already inside the outer `for i in range(num_neurons):` loop
            for j in range(num_neurons):
                w_idx = i * num_neurons + j
                
                # Target ALL active weights (both Excitatory and Inhibitory)
                if weights[w_idx] != 0.0: 
                    
                    # Protect the synapse if BOTH the sender and receiver were recently active
                    protection_factor = max(0.0, (node_traces[i] + node_traces[j]) / 2.0)
                    
                    # 0.9999 Base = Gentle 0.01% decay per frame. 
                    # If fully protected (trace=1.0), multiplier becomes 1.0 (No decay)
                    downscale = 0.9999 + (0.0001 * protection_factor) 
                    
                    weights[w_idx] *= downscale

    # ====================================================================
    # 7. METABOLISM & CIRCADIAN RHYTHM (The SCN & Pineal Gland)
    # ====================================================================
    # ---> CRITICAL ARCHITECTURE FIX: Use VLPO as the absolute state latch!
    #   is_asleep = (vlpo_state[0] == 1)

    # 1. The Free-Running Clock (Advances slightly every frame)
    # Assuming a full "day" is 2000 frames. 2*PI / 2000 = 0.00314
    current_light = (inputs[idx_eye_l] + inputs[idx_eye_r]) / 2.0 
    tonic_serotonin = current_light * 0.3
    
    phase_step = 0.00314 
    circadian_phase[0] = (circadian_phase[0] + phase_step) % (2.0 * math.pi)
    
    # 2. Process Thermal Skin Sensors for the Hypothalamus
    valid_hot = 0
    sum_hot = 0.0
    for i in range(len(hot_sensor_indices)):
        idx = hot_sensor_indices[i]
        if idx >= 0:
            sum_hot += inputs[idx]
            valid_hot += 1
    avg_hot = sum_hot / valid_hot if valid_hot > 0 else 0.0

    valid_cold = 0
    sum_cold = 0.0
    for i in range(len(cold_sensor_indices)):
        idx = cold_sensor_indices[i]
        if idx >= 0:
            sum_cold += inputs[idx]
            valid_cold += 1
    avg_cold = sum_cold / valid_cold if valid_cold > 0 else 0.0
    
    
    # 2. Photopic Entrainment (The Zeitgeber)
    # If the sun is shining (current_light > 0.5), it gently pulls the internal
    # clock toward "High Noon" (PI / 2).
    if current_light > 0.5:
        # Calculate the shortest angular distance to PI/2
        target_phase = math.pi / 2.0
        phase_error = target_phase - circadian_phase[0]
        
        # Normalize error to [-PI, PI] to handle wrapping
        phase_error = (phase_error + math.pi) % (2 * math.pi) - math.pi
        
        # Gently pull the phase (1% adjustment per frame)
        circadian_phase[0] += phase_error * 0.01
        
    # 3. SCN Neural Output
    # The SCN fires heavily during its internal "Day" (sine > 0)
    scn_signal = max(0.0, math.sin(circadian_phase[0]))
    inputs[idx_scn] = scn_signal
    
    # 4. The Pineal Gland Handoff
    # Melatonin is NO LONGER directly controlled by the sun. 
    # It is blocked by SCN firing.
    if vlpo_state[0] == 0: # WAKE STATE
        if scn_signal < 0.2: # The SCN is quiet -> It is "Night" -> Synthesize Melatonin
            melatonin[0] += 0.005
        else:                # The SCN is firing -> It is "Day" -> Destroy Melatonin
            melatonin[0] -= 0.02
            
        if melatonin[0] > 1.0: melatonin[0] = 1.0
        if melatonin[0] < 0.0: melatonin[0] = 0.0
        

        circadian_relief = melatonin[0] * 30.0   # Melatonin lowers the threshold (makes sleep easier)
        hunger_panic = orexin_level * 100.0      # Orexin raises the threshold (fights sleep to forage)
        thermal_modifier = (avg_cold * 200.0) - (avg_hot * 50.0) # Cold prevents sleep, heat promotes it
        
        # Calculate the absolute threshold for this specific frame
        dynamic_sleep_thresh = p_sleep_thresh + hunger_panic + thermal_modifier - circadian_relief
        # ---> THE SLEEP TRIGGER (Defaults into NREM Phase 1) <---
        if np.mean(adenosine_pool) > dynamic_sleep_thresh:
            vlpo_state[0] = 1


    else:
        # ---> THE WORM IS ASLEEP <---
        # ---> THE ULTRADIAN RHYTHM (NREM vs REM Cycle) <---
        # For a 200-frame sleep cycle: 150 frames of NREM cleaning, 50 frames of REM learning
        if frames_lived % 200 < 150:
            vlpo_state[0] = 1 # Shift to NREM Phase
        else:
            vlpo_state[0] = 2 # Shift to REM Phase
        
        # Melatonin is consumed during sleep to maintain the cycle
        melatonin[0] -= 0.01
        if melatonin[0] < 0.0: melatonin[0] = 0.0
        
        if frames_lived % 50 == 0:
            for d in range(num_domains):        
                # The Aminergic Sleep Surge (Catalyzed by Melatonin)
                #serotonin[d] = 1.0 
                norepinephrine[d] = 0.5 
        

        # ---> THE WAKE-UP REFLEX (VLPO Latch OFF) <---
        # If all adenosine is gone or starving or freezing
        if np.mean(adenosine_pool) <= 0.0 or orexin_level > 0.8 or avg_cold > 0.5:
            for d in range(num_domains): 
                if adenosine_pool[d] < 0.0: adenosine_pool[d] = 0.0
                acetylcholine[d] = 0.2   # Sleep inertia (groggy upon waking)
                ambient_gaba[d] = 0.0    # Flush the ambient GABA so it can move immediately
            vlpo_state[0] = 0        # LATCH OFF: Wake up!

     # ====================================================================
    # 8. CONTINUOUS CHEMICAL PHYSICS (Runs EVERY frame, awake or asleep!)
    # ====================================================================
    for d in range(num_domains):
        ### 1. Vacuum Transporters (Monoamines decay cleanly via Reuptake/MAO)
        ##dopamine[d] -= dopamine[d] * (1.0 - decay_rate)
        # 1. Vacuum Transporters (Decays slowly to create the "Wanting" wave!)
        dopamine[d] -= dopamine[d] * 0.02  # Only loses 2% per frame
        
        
        norepinephrine[d] -= norepinephrine[d] * 0.01
        
        # ---> UPGRADED: Dual-State Serotonin Physics <---
        if serotonin[d] > tonic_serotonin:
            serotonin[d] -= (serotonin[d] - tonic_serotonin) * (1.0 - decay_rate)
        else:
            if vlpo_state[0] == 0:
                deficit = tonic_serotonin - serotonin[d]
                if deficit > 0.0:
                    production = min(deficit, 0.005)
                    serotonin[d] += production
                    # REUPTAKE DISCOUNT: Only costs 10% because 80%+ is recycled!
                    stomach[0] -= (production * 0.05) 
        
        # 2. Hard Ceilings
        if dopamine[d] > 5.0: dopamine[d] = 5.0
        if serotonin[d] > 5.0: serotonin[d] = 5.0
        if norepinephrine[d] > 1.0: norepinephrine[d] = 1.0
        
        # 3. Acetylcholinesterase (AChE) rapidly destroys ambient ACh
        acetylcholine[d] -= acetylcholine[d] * 0.04
        
        # 4. The Thermodynamic Acetylcholine Lifecycle
        if vlpo_state[0] == 0:
            # WAKE STATE: The Basal Forebrain tries to pump ACh into the cortex.
            ach_brake = adenosine_pool[d] / 200.0
            if ach_brake > 0.9: ach_brake = 0.9 # Max 90% suppression
            
            # Synthesis
            ach_pump_rate = 0.05 * (1.0 - ach_brake)
            # CHOLINE RECYCLING DISCOUNT: Sliced down to 0.02
            stomach[0] -= (ach_pump_rate * 0.02) 
            acetylcholine[d] += ach_pump_rate
            # ---> NEW: LIFT PARALYSIS <---
            # FIX THIS HARDCODED DOMAIN
            if d >= num_domains - 4 and ambient_gaba[d] > 0.1:
                ambient_gaba[d] *= 0.5 
        elif vlpo_state[0] == 1:
            # NREM (Deep Sleep Housekeeping)   
            # Active ACh suppression to keep the brain electrically quiet for cleaning
            acetylcholine[d] -= acetylcholine[d] * 0.1   


            # Partial Motor Cortex suppression
            if d >= num_domains - 4:
                ambient_gaba[d] = max(0.5, ambient_gaba[d])
            
            serotonin[d] -= serotonin[d] * 0.02
        
        # ---> STATE 2: REM (Dreaming & Memory Consolidation) <---
        elif vlpo_state[0] == 2:
            # TRUE REM ATONIA (Total Sleep Paralysis)
            #FIX THIS HARDCODING
            if d >= num_domains - 4:
                ambient_gaba[d] = 1.0
             
            # Flood the brain with ACh to drive dreams and plasticity
            ach_pump_rate = max(0.0, 0.1 - serotonin[d]) * 1.5
            stomach[0] -= (ach_pump_rate * 0.02) 
            acetylcholine[d] += ach_pump_rate            
            
            # Aminergic Recovery
            se_pump_rate = acetylcholine[d] * 0.005
            stomach[0] -= (se_pump_rate * 0.05) # Discounted
            serotonin[d] += se_pump_rate
            
            serotonin[d] -= serotonin[d] * 0.02 
            
                     
        # Clamp ACh to prevent infinite buildup
        if acetylcholine[d] > 1.0: acetylcholine[d] = 1.0
        
        # NOTE: GABA Clearance, GABA Synthesis, and Metabolic Waste Conversion 
        # loops were DELETED from here because they are handled accurately in Step 2!




    # ====================================================================
    # 10. The Mechanical Pump: Waste is ONLY cleared when the NE wave peaks!
    # ====================================================================
    for d in range(num_domains):
        wash_multiplier = 1.0
        
        # ---> UNIFIED SLEEP CLEARANCE (Pulses with the NE wave!) <---
        if vlpo_state[0] == 1:
            # Biology: Channels OPEN when NE is LOW!
            # If NE is 0.0, multiplier is 0.95 (5% wash per frame).
            # If NE is 1.0 (Panic), multiplier is 1.0 (Channels locked, 0% wash).
            wash_multiplier = min(1.0, 0.95 + (norepinephrine[d] * 0.05))
            
            adenosine_pool[d] -= (0.5 + (norepinephrine[d] * 4.0))
            if adenosine_pool[d] < 0.0:
                adenosine_pool[d] = 0.0
        
        # Fetch the precise slice of neurons that belong exclusively to Domain d
        start = domain_offsets[d]
        end = domain_offsets[d+1] if d + 1 < num_domains else num_neurons
        
        for idx in range(start, end):
            # i is the actual global neuron index (0 to 63)
            i = flat_domains[idx]
            metabolic_waste[i] *= wash_multiplier  

 
                



    # ====================================================================
    # 11. STATE COMMIT incorporating True REM Atonia The Glycinergic Spinal Block
    # We allow the motor cortex to fire internally so the worm can "dream" 
    # and consolidate memories via STDP, but we physically sever the connection 
    # to the muscles before the frame ends if the organism is asleep.
    # ====================================================================
    total_activity = 0.0
    
    for i in range(num_neurons):
        d = node_to_domain[i]
		
        if vlpo_state[0] == 0:
        	activations[i] = next_activations[i]
        	total_activity += activations[i]
        else:
            if motor_domain_mask[d] or i >= (num_neurons - 4 ):
                next_activations[i] = 0.0
                activations[i] = 0.0
                signals[i] = 0.0
            else:
                activations[i] = next_activations[i]
                total_activity += activations[i]
		
    #If no brain activity, but awake, you're possibly braindead
    
    if total_activity == 0.0:
        if vlpo_state[0] == 0:
            coma_counter[0] += 1
    else:
        coma_counter[0] = 0
      
			

    # ==========================================================
    # 12. ASTROCYTE GAP JUNCTION SYNCYTIUM (Diffusion & Gating)
    # ==========================================================
    # First, calculate average calcium per domain to detect localized excitotoxicity
    domain_calcium = np.zeros(num_domains, dtype=np.float32)
    domain_size = np.zeros(num_domains, dtype=np.int32)
    
    for i in range(num_neurons):
        d = node_to_domain[i]
        domain_calcium[d] += calcium[i]
        domain_size[d] += 1
        
    for d in range(num_domains):
        if domain_size[d] > 0:
            domain_calcium[d] /= domain_size[d]

    # --- THE GATING RULES ---
    # Rule 1: Sleep Sync (Wider junctions during sleep to sync brain waves)
    base_P = 0.15 if vlpo_state[0] > 0 else 0.05
    
    # Rule 3: Selfish Astrocyte (Starvation causes hoarding)
    if stomach[0] < (max_stomach * 0.1):
        base_P = 0.0
        
    # Execute matrix diffusion
    if base_P > 0.0:
        for d1 in range(num_domains):
            for d2 in range(d1 + 1, num_domains):
                if syncytium_adjacency[d1, d2] == 1:
					
					#Neuromodulators flow freely
					
                    diff_da = (dopamine[d1] - dopamine[d2]) * base_P
                    dopamine[d1] -= diff_da
                    dopamine[d2] += diff_da
                    
                    diff_se = (serotonin[d1] - serotonin[d2]) * base_P
                    serotonin[d1] -= diff_se
                    serotonin[d2] += diff_se
                    
                    diff_ne = (norepinephrine[d1] - norepinephrine[d2]) * base_P
                    norepinephrine[d1] -= diff_ne
                    norepinephrine[d2] += diff_ne
                    
                    diff_ach = (acetylcholine[d1] - acetylcholine[d2]) * base_P
                    acetylcholine[d1] -= diff_ach
                    acetylcholine[d2] += diff_ach
								
                    
                    # Rule 2: Adrenaline Lock (Local panic snaps junctions shut)
                    if norepinephrine[d1] > 0.5 or norepinephrine[d2] > 0.5:
                        continue 
                        
                    # Rule 4: Fire Door Protocol (Seizure/Toxicity quarantine)
                    if domain_calcium[d1] > p_seiz_thresh or domain_calcium[d2] > p_seiz_thresh:
                        continue 
                    
                    # ==========================================================
                    # 3. SYNCYTIAL DIFFUSION (Only if doors are open!)
                    # ==========================================================
                    # Astrocytes share local inhibitory/metabolic loads
                    
                    # Diffusion Math: Flow from High to Low Concentration
                    diff_gaba = (ambient_gaba[d1] - ambient_gaba[d2]) * base_P
                    ambient_gaba[d1] -= diff_gaba
                    ambient_gaba[d2] += diff_gaba
                    
                    diff_ado = (adenosine_pool[d1] - adenosine_pool[d2]) * base_P
                    adenosine_pool[d1] -= diff_ado
                    adenosine_pool[d2] += diff_ado
                    


    if coma_counter[0] > p_coma_thresh:
        return True
    else:
        return False


========================================
FILE: models/organism.py
========================================

# models/organism.py
import numpy as np
import math
import json

#Gene Indices Mapping
IDX_LEARN_RATE = 0
IDX_DECAY      = 1
IDX_CPG        = 2
IDX_BASAL_METAB= 3
IDX_ASTRO_COST = 4
IDX_HEAL_MULT  = 5
IDX_EXCITOTOX  = 6
IDX_GABA_START = 7
IDX_GABA_MULTI = 8
IDX_APOPTOSIS  = 9
IDX_ACT_THRESH = 10
IDX_GLBL_INHIB = 11
IDX_LAST_GASP1 = 12
IDX_LAST_GASP2 = 13
IDX_NEURO_PROB = 14
IDX_NEURO_DEMD = 15
IDX_FEAR_GABA  = 16
IDX_HUNGERVETO = 17




#    p_basal_metab   = engine_params[4]
#    p_astro_cost    = engine_params[5]
#    p_heal_mult     = engine_params[6]
#    p_excitotox_dmg = engine_params[7]
#    p_gaba_start    = engine_params[8]
#    p_gaba_mult     = engine_params[9
#    p_apoptosis_calc= engine_params[10]
#    p_act_thresh    = engine_params[11]
#    p_global_inhib  = engine_params[12]
#    # (Indices 14 and 15 are Last Gasp params, used externally in the Orchestrator)
#    p_neuro_prob    = engine_params[15]
#    p_neuro_demand  = engine_params[16]
#    fear_threshold  = engine_params[17]
#    hunger_veto_strength = engine_params[18]






class OrganismBlueprint:
    """Base blueprint for an Artificial Life entity."""
    def __init__(self, json_path="species_quad_worm.json"):
        # 1. Load the Data
        with open(json_path, 'r') as f:
            species_data = json.load(f)
            
        self.num_domains = len(species_data.get("astrocyte_domains", []))
  

        self.num_neurons = species_data.get("num_neurons", 64)
        self.synapse_count = self.num_neurons * self.num_neurons
        self.max_stomach = species_data.get("max_stomach", 1000.0)

        # 2. Parse Anatomy Dynamically
        anatomy = species_data.get("anatomy", {})
        motors = anatomy.get("motors", {})
        sensory = anatomy.get("sensory", {})
        intero = anatomy.get("interoception", {})

        # Build standard lists
        self.motor_nodes = list(motors.values())
        self.sensory_and_cpg_nodes = list(sensory.values()) + list(intero.values())

        # ---> ADD THIS: The Spinal Reflex List
        # We look for nodes named "PAIN" or "TOUCH" and group them to bypass the brain
        self.reflex_sensors = []
        for name, idx in sensory.items():
            if "PAIN" in name or "TOUCH" in name:
                self.reflex_sensors.append(idx)
        for name, idx in intero.items():
            if "PAIN" in name:
                self.reflex_sensors.append(idx)
                
        hot_nodes = []
        for name, idx in sensory.items():
            if "TEMP_HOT" in name:
                hot_nodes.append(idx)
        self.hot_sensor_indices = np.array(hot_nodes if hot_nodes else [-1], dtype=np.int64)
                
        
        cold_nodes = []
        for name, idx in sensory.items():
            if "TEMP_COLD" in name:
                cold_nodes.append(idx) 
        self.cold_sensor_indices = np.array(cold_nodes if cold_nodes else [-1], dtype=np.int64)                      
                
        # --- PARSE TACTILE (TOUCH/MOUTH) SENSORS ---
        tactile_nodes = []
        tactile_angles = []
        tactile_radii = []

        if 'sensors' in species_data.get('morphology', {}):
            for name, props in species_data['morphology']['sensors'].items():
                if props['modality'] == 'tactile':
                    node_id = species_data['anatomy']['sensory'].get(name, -1)
                    if node_id != -1:
                        tactile_nodes.append(node_id)
                        # Convert degrees to radians for Numba trig functions
                        tactile_angles.append(math.radians(props['angle_deg']))
                        tactile_radii.append(props['radius_mult'])

        # Flatten into Numba-safe 1D arrays (with a fallback [-1] to prevent typing errors)
        self.tactile_sensor_nodes = np.array(tactile_nodes if tactile_nodes else [-1], dtype=np.int64)
        self.tactile_sensor_angles = np.array(tactile_angles if tactile_angles else [0.0], dtype=np.float64)
        self.tactile_sensor_radii = np.array(tactile_radii if tactile_radii else [1.0], dtype=np.float64)



          

        # 3. Expose STRICT specific organ indices for engine math
        self.idx_hunger_hypothalamus = intero.get("HUNGER_HYPOTHALAMUS", 2)
        self.idx_sated = intero.get("SATED", 10)
        self.idx_pain_int = intero.get("PAIN_INT", 14)
        self.idx_stomach_cramp = intero.get("STOMACH_CRAMP", 18)
        self.idx_amygdala_bla = intero.get("AMYGDALA_BLA", 4)  # Replaces idx_threat
        self.idx_amygdala_cea = intero.get("AMYGDALA_CEA", 5)  # Replaces idx_fear
        self.idx_cpg_pacemaker = intero.get("CPG_PACEMAKER", 42)
        self.idx_scn = intero.get("SCN_CLOCK", 43)
        self.idx_eye_l = sensory.get("EYE_L", 25) 
        self.idx_eye_r = sensory.get("EYE_R", 33)
        self.idx_pain_l = sensory.get("PAIN_L", 9)
        self.idx_pain_r = sensory.get("PAIN_R", 49)
        self.idx_touch_l = sensory.get("TOUCH_L", 1)
        self.idx_touch_r = sensory.get("TOUCH_R", 57)
        self.idx_smell_food_l_1 = sensory.get("SMELL_FOOD_L_1", 0)
        self.idx_smell_food_r_1 = sensory.get("SMELL_FOOD_R_1", 48)
        self.idx_smell_food_l_2 = sensory.get("SMELL_FOOD_L_2", 1)
        self.idx_smell_food_r_2 = sensory.get("SMELL_FOOD_R_2", 56)
        self.idx_smell_bird_l_1 = sensory.get("SMELL_BIRD_L_1", 16)
#        self.idx_smell_bird_l_2 = sensory.get("SMELL_BIRD_L_2", 24)
#        self.idx_smell_bird_r_1 = sensory.get("SMELL_BIRD_R_1", 32)
        self.idx_smell_bird_r_2 = sensory.get("SMELL_BIRD_R_2", 40)
  
        
        # Dual Muscle outputs
        self.idx_out_l_1 = motors.get("OUT_L_1", 23)
        self.idx_out_l_2 = motors.get("OUT_L_2", 31)
        self.idx_out_r_1 = motors.get("OUT_R_1", 39)
        self.idx_out_r_2 = motors.get("OUT_R_2", 47)

        # 4. Load Astrocytes & Flatten for Numba
        self.astrocyte_domains = species_data.get("astrocyte_domains", []) 

        flat_list = []
        offsets = [0]
        for domain in self.astrocyte_domains:
            flat_list.extend(domain)
            offsets.append(len(flat_list))

        self.flat_domains = np.array(flat_list, dtype=np.int32)
        self.domain_offsets = np.array(offsets, dtype=np.int32)

        # ====================================================================
        # ---> NEW: STATIC MOTOR DOMAIN MASK <---
        # Pre-compute which astrocyte domains govern motor outputs so the 
        # engine doesn't have to calculate it on the fly during sleep paralysis.
        # ====================================================================
        self.motor_domain_mask = np.zeros(len(self.astrocyte_domains), dtype=np.bool_)
        
        # Convert to a set for lightning-fast lookups
        motor_set = set(self.motor_nodes) 
        
        for d, d_nodes in enumerate(self.astrocyte_domains):
            for node in d_nodes:
                if node in motor_set:
                    self.motor_domain_mask[d] = True
                    break  # Once we find one motor node, the whole domain is a motor domain


  




        # ====================================================================
        # ---> NEW: THE HYBRID WIRING ECONOMY (Spatial Constraints) <---
        # ====================================================================
        self.neuron_type = np.zeros(self.num_neurons, dtype=np.int32)
        self.distance_buffer = np.zeros(self.num_neurons * self.num_neurons, dtype=np.float32)
        grid_size = self.num_neurons // int(math.sqrt(self.num_neurons))
        self.r_max = 2.5 * (grid_size / 8.0) # Maximum reach for Grey Matter (Local Interneurons)
        
        

        # We use a localized RandomState with a fixed seed so the structural 
        # blueprint remains completely identical across all worker threads!
        # Grab the seed from the JSON, default to 42 if missing
        seed = species_data.get("topology_seed", 42)
        topology_rng = np.random.RandomState(seed)
        
        # 1. Assign Cell Types
        # Sensors and Motors are explicitly White Matter Projection Hubs (Type 1)
        special_nodes = set(self.sensory_and_cpg_nodes + self.motor_nodes)
        
        for i in range(self.num_neurons):
            if i in special_nodes:
                self.neuron_type[i] = 1 
            else:
                # 15% chance to be a Projection Hub, 85% Local Interneuron
                if topology_rng.rand() < 0.15:
                    self.neuron_type[i] = 1
                else:
                    self.neuron_type[i] = 0
                    
        # 2. Calculate Distance Buffer
        for i in range(self.num_neurons):
            c1, r1 = i // grid_size, i % grid_size
            for j in range(self.num_neurons):
                c2, r2 = j // grid_size, j % grid_size
                dist = math.sqrt((c1 - c2)**2 + (r1 - r2)**2)
                self.distance_buffer[i * self.num_neurons + j] = dist



        # 4. Genomic Architecture
        self._build_genome_bounds()
        self.dna_length = self.synapse_count + len(self.physio_start)

        # 5. Astrocytes Constants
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

        # --- UNIVERSAL PHYSICS CONSTANTS ---
        self.smell_falloff = 50
        self.eat_distance = 15.0
        self.bird_kill_distance = 20.0
        self.bird_awareness = 100.0
        

        # Inside OrganismBlueprint __init__
        self.coma_threshold = 100       # How many frames at 0 ATP before death
        self.seizure_threshold = 1.5    # Calcium level that triggers quarantine
        self.toxic_threshold = 10.0     # Waste level for sleep override
        self.sleep_threshold = 50.0     # Base Sleep threshold
        
        # Save raw JSON for the labels dict
        self.raw_json = species_data

        # Parse Groupings
        self.motor_l = np.array(species_data.get("motor_groupings", {}).get("LEFT", []), dtype=np.int32)
        self.motor_r = np.array(species_data.get("motor_groupings", {}).get("RIGHT", []), dtype=np.int32)

        # ✅ Extract the Reflex Sensors!
        self.reflex_sensors = species_data.get("reflex_sensors", [])

        # Build Masks
        self.protected_nodes_mask = np.zeros(self.num_neurons, dtype=np.bool_)
        # Iterate through sensory, interoception, motor, etc.
        for category, mappings in species_data.get("anatomy", {}).items():
            for node_name, node_val in mappings.items():
                # Ensure we only grab direct integer indices
                if isinstance(node_val, int): 
                    self.protected_nodes_mask[node_val] = True

        self.neuro_domains_mask = np.zeros(len(self.astrocyte_domains), dtype=np.bool_)
        for d in species_data.get("neurogenesis_domains", []):
            self.neuro_domains_mask[d] = True

        # ---> NEW: DYNAMIC DALE'S PRINCIPLE (Node Signs) <---
        # Replaces the hardcoded JSON list.
        # Sensors, Motors, and Projection Hubs (Type 1) are strictly Excitatory (+1.0).
        # Local Interneurons (Type 0) have a 30% chance to be Inhibitory (-1.0).
        self.node_signs = np.ones(self.num_neurons, dtype=np.float64)
        for i in range(self.num_neurons):
            if self.neuron_type[i] == 0:
                # Using the same fixed topology RNG to maintain thread integrity
                if topology_rng.rand() < 0.30:
                    self.node_signs[i] = -1.0

        # ✅ Generate the Barrier as the VERY LAST STEP!
        self.flat_anatomy_mask = self._generate_blood_brain_barrier()

        # Build the Syncytium Matrix dynamically
        self.syncytium_adjacency = self._build_syncytium_matrix()
        
        # ========================================================
        # ---> NEW: MORPHOLOGICAL GEOMETRY PARSING <---
        # ========================================================
        morphology = self.raw_json.get("morphology", {})
        self.head_radius = morphology.get("head_radius", 12.0)
        
        food_nodes, food_angles, food_radii = [], [], []
        bird_nodes, bird_angles, bird_radii = [], [], []
        bots_nodes, bots_angles, bots_radii = [], [], []
        
        sensors = morphology.get("sensors", {})
        anatomy_sensory = self.raw_json.get("anatomy", {}).get("sensory", {})
        
        for sensor_name, config in sensors.items():
            if sensor_name in anatomy_sensory:
                node_idx = anatomy_sensory[sensor_name]
                # Convert Degrees to Radians for Numba Trig functions!
                angle_rad = math.radians(config.get("angle_deg", 0.0))
                radius_mult = config.get("radius_mult", 1.0)
                
                # Sort sensors into their respective Numba arrays
                if "FOOD" in sensor_name:
                    food_nodes.append(node_idx)
                    food_angles.append(angle_rad)
                    food_radii.append(radius_mult)
                elif "BIRD" in sensor_name:
                    bird_nodes.append(node_idx)
                    bird_angles.append(angle_rad)
                    bird_radii.append(radius_mult)
                elif "BOTS" in sensor_name:
                    bots_nodes.append(node_idx)
                    bots_angles.append(angle_rad)
                    bots_radii.append(radius_mult)
                    
        # Compile into Numba-safe contiguous 1D Arrays
        self.food_sensor_nodes = np.array(food_nodes, dtype=np.int32)
        self.food_sensor_angles = np.array(food_angles, dtype=np.float64)
        self.food_sensor_radii = np.array(food_radii, dtype=np.float64)
        
        self.bird_sensor_nodes = np.array(bird_nodes, dtype=np.int32)
        self.bird_sensor_angles = np.array(bird_angles, dtype=np.float64)
        self.bird_sensor_radii = np.array(bird_radii, dtype=np.float64)        
        
        self.bots_sensor_nodes = np.array(bots_nodes, dtype=np.int32)
        self.bots_sensor_angles = np.array(bots_angles, dtype=np.float64)
        self.bots_sensor_radii = np.array(bots_radii, dtype=np.float64)
        
    def _build_genome_bounds(self):
        """Defines the 18-gene Unified Genome boundaries."""
        #                           0       1       2       3           4           5           6           7           8           9           10          11              12          13          14          15              16          17
        # Order:                     LR,    Decay,  CPG,    BasalMetab, AstroCost,  HealMult,   Excitotox,  GABA_Start, GABA_Mult,  Apoptosis,  ActThresh,  GlobalInhib,    GaspFuel,   GaspAct,    NeuroProb,  NeuroDemand,    feargaba,   hungerfear
        self.physio_min = np.array([0.0001,    0.001,  0.01,    0.01,       0.001,      1.0,        0.005,       0.5,        0.5,        1.5,        0.2,        0.0,            0.01,       0.0001,     0.0001,     0.5,            0.50,       0.25], dtype=np.float64)
        self.physio_max = np.array([0.005,    1.0,    0.1,   0.50,       0.100,      50.0,       0.02,       3.0,        5.0,        5.0,        0.7,        0.50,           0.20,       0.0100,     0.0500,     5.0,            0.95,       0.75], dtype=np.float64)
        self.physio_start = np.array([0.0005, 0.99,   0.05,   0.05,       0.01,       15.0,       0.005,       1.5,        1.5,        2.5,        0.5,        0.10,           0.05,       0.001,      0.005,      2.0,            0.75,       0.5], dtype=np.float64)



    def _generate_blood_brain_barrier(self):
        """Constructs the Numba-ready 1D anatomy mask (The Reflex Arc & Barriers)."""
        # Matrix format: mask[SOURCE, DESTINATION]
        mask = np.ones((self.num_neurons, self.num_neurons), dtype=np.float64)
        
        # Rule A: Block Sensory -> Motor (Force deep thinking through hidden nodes)
        mask[np.ix_(self.sensory_and_cpg_nodes, self.motor_nodes)] = 0.0
        
        # Rule A Exception: The Spinal Reflex Arc (Pain bypasses the brain directly to motor)
        mask[np.ix_(self.reflex_sensors, self.motor_nodes)] = 1.0
        
        # Rule B: Block Motor -> Sensory (No downstream feedback loops)
        mask[np.ix_(self.motor_nodes, self.sensory_and_cpg_nodes)] = 0.0

        # Rule B: Block ALL internal nodes from talking to Sensory Organs (No Hallucinations)
        # Using ':' means ALL source nodes are blocked from writing to sensory destinations
        mask[:, self.sensory_and_cpg_nodes] = 0.0
        
        # Rule C: Block Self-loops
        np.fill_diagonal(mask, 0.0)
        
        return mask.flatten()

    def get_node_labels(self):
        """Dynamically reverse-maps JSON anatomy for the UI and Graphviz."""
        labels = {}
        # Assume species_data is saved as self.raw_json during __init__
        anatomy = self.raw_json.get("anatomy", {})
        
        for category in ["sensory", "interoception", "motors"]:
            for name, idx in anatomy.get(category, {}).items():
                labels[idx] = name
        return labels

    def get_physio_labels(self):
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
            "Hunger Fear Override"
        ]

		
        return gene_names
		
    def _build_syncytium_matrix(self):
        """Constructs the gap junction network dynamically based on physical 2D grid adjacency."""
        matrix = np.zeros((self.num_domains, self.num_domains), dtype=np.int32)
        astrocyte_domains = self.raw_json.get("astrocyte_domains", [])
        
        # Calculate the dimensions of the neural grid (e.g., 64 neurons = 8x8 grid)
        grid_size = int(np.ceil(np.sqrt(self.num_neurons)))
        
        for d1 in range(self.num_domains):
            nodes1 = astrocyte_domains[d1] if d1 < len(astrocyte_domains) else []
            
            for d2 in range(d1 + 1, self.num_domains):
                nodes2 = astrocyte_domains[d2] if d2 < len(astrocyte_domains) else []
                
                # Check if ANY node in Domain 1 touches ANY node in Domain 2
                connected = False
                for n1 in nodes1:
                    # ---> ROTATED: Column-Major <---
                    c1, r1 = n1 // grid_size, n1 % grid_size
                    
                    for n2 in nodes2:
                        # ---> ROTATED: Column-Major <---
                        c2, r2 = n2 // grid_size, n2 % grid_size
                        
                        # Orthogonal adjacency (Manhattan distance of exactly 1)
                        # This means they share a physical border (Up, Down, Left, or Right)
                        if abs(r1 - r2) + abs(c1 - c2) == 1:
                            connected = True
                            break # Found a connecting point, stop checking nodes for d2
                            
                    if connected:
                        break # Stop checking nodes for d1
                        
                if connected:
                    matrix[d1, d2] = 1
                    matrix[d2, d1] = 1 # Gap junctions are bidirectional!
                    
        return matrix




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
        


        # CHANGED: Smell Falloff from 50.0 -> 300.0 so the gradient reaches across the map!
        #We SHOULD really calculate Smell Falloff based on nostril spacing, reset to 12
        self.env_params = np.array([12.0,15.0,20.0,100.0, cycle_speed, orbital_radius, base_temp, temp_amplitude], dtype=np.float64)






========================================
FILE: runners/headed.py
========================================

import pygame
import numpy as np
import math
import argparse
import os
import sys
import colorsys
import pickle

from systems.state_manager import save_and_log_state, load_or_initialize_state
from systems.simulator import WormEnvironment
from core.genetics import generate_dna, mutate_dna
from models.organism import *
from core.curriculum import Curriculum
from models.environment import EnvironmentBlueprint
from systems.telemetry import TelemetryLogger

CHAMPIONS_DIR = "champions"
DEBUG_FILE = "worm_debug_log.txt"
ENABLE_DEEP_LOGGING = True

#--- PHYLOGENETIC TIER SELECTOR ---
parser = argparse.ArgumentParser(description="Neuro-Glial Engine Visualizer")
parser.add_argument('--tier', type=int, default=0, help="The Curriculum Tier to visualize (0-5).")
parser.add_argument('--species', type=str, default="species_org_v1.json", help="Path to the species JSON blueprint.")
args = parser.parse_args()
TARGET_TIER = args.tier

print("=========================================================")
print("🔬 VISUALIZER BOOTED IN READ-ONLY FORENSIC DEBUG MODE")
print("   (DNA Mutations and High Scores will NOT be saved)")
print("=========================================================")

champion_file = os.path.join(CHAMPIONS_DIR, f"tier_{TARGET_TIER}_best.npz")
state_file = os.path.join(CHAMPIONS_DIR, f"tier_{TARGET_TIER}_state.pkl")

if not os.path.exists(champion_file) or not os.path.exists(state_file):
    print(f"❌ CRITICAL: No champion or state found for Tier {TARGET_TIER}.")
    print(f"   Please run `python headless.py --tier {TARGET_TIER}` first to train an organism.")
    sys.exit()

npz_data = np.load(champion_file)
best_dna = npz_data['weights'] if 'weights' in npz_data else npz_data['dna']
best_score = int(npz_data.get('time', 0))

with open(state_file, 'rb') as f:
    state_data = pickle.load(f)
    generation = state_data.get('generation', 0) if isinstance(state_data, dict) else state_data[0]

blueprint = OrganismBlueprint(json_path=args.species)
curriculum = Curriculum(blueprint=blueprint,base_mutation_rate=0.1)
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
initial_dna = np.copy(best_dna)
fast_mode = False





# Update Env dimensions for 2D
env_blueprint = EnvironmentBlueprint(width=900.0, height=1000.0, num_foods=25, num_birds=active_tier.num_birds,  max_life_frames=20000, bird_kill_distance=20)

# ---> THE FIX: Explicitly name every single parameter! <---
env = WormEnvironment(
    dna=initial_dna, 
    blueprint=blueprint,
    curriculum=curriculum,
    starting_yolk=current_starting_yolk,
    env_blueprint=env_blueprint, 
    curriculum_tier=TARGET_TIER
)

# --- HEADLESS SCORING TELEMETRY (2D UPDATED) ---
spawn_x = env.worm_x
# Safely grab Y (Fallback to center if 1D engine)
spawn_y = getattr(env, 'worm_y', env_blueprint.height / 2) 
max_distance_traveled = 0.0

food_eaten_count = 0
bird_attack_count = 0
last_stomach = env.stomach
last_health = float(np.mean(env.neuron_health))

# =================================================================
# ---> DYNAMIC ASTROCYTE COLOR PALETTE (Functional Grouping)
# =================================================================
# Groups domain colors based on their anatomical function (Input, Hidden, Output)
domain_colors = {}
astrocyte_domains = blueprint.raw_json.get("astrocyte_domains", [])
num_domains = len(astrocyte_domains)

for d in range(num_domains):
    # Retrieve the list of node indices for this specific domain
    domain_nodes = astrocyte_domains[d] if d < len(astrocyte_domains) else []
    
    # Cross-reference the nodes against the blueprint's functional categories
    has_motor = any(node in blueprint.motor_nodes for node in domain_nodes)
    has_sensory = any(node in blueprint.sensory_and_cpg_nodes for node in domain_nodes)
    
    if has_motor:
        # Motor Domains: muddy yellow
        domain_colors[d] = (47,47,0)
    elif has_sensory:
        # Sensory & Interoceptive Domains: Cyan
        domain_colors[d] = (0,47,47)
    else:
        # Hidden / Cognitive Domains: Grey
        domain_colors[d] = (31,31,31)



if ENABLE_DEEP_LOGGING:
    with open(DEBUG_FILE, "w") as f:
        f.write("=== WORM METABOLIC & SYNAPTIC DEBUG LOG ===\n")
        f.write(f"Tracking Generation {generation}...\n\n")

# --- PYGAME SETUP ---
pygame.init()
screen = pygame.display.set_mode((env_blueprint.width * 2, env_blueprint.height))
sim_surface = pygame.Surface((env_blueprint.width, env_blueprint.height))
dash_surface = pygame.Surface((env_blueprint.width, env_blueprint.height))
pygame.display.set_caption("Neuro-Glial Worm: Multi-Node 2D Engine")
clock = pygame.time.Clock()
font = pygame.font.SysFont(None, 24)
lbl_font = pygame.font.SysFont(None, 20)

def draw_directional_synapse(surface, color, start_pos, end_pos, thickness):
    x1, y1 = start_pos; x2, y2 = end_pos
    dx = x2 - x1; dy = y2 - y1
    distance = math.hypot(dx, dy)
    if distance < 30: return
    angle = math.atan2(dy, dx)
    end_x = x2 - 15 * math.cos(angle); end_y = y2 - 15 * math.sin(angle)
    pygame.draw.line(surface, color, (x1, y1), (end_x, end_y), thickness)
    arrow_length = 10; arrow_angle = math.pi / 6 
    p1 = (end_x - arrow_length * math.cos(angle - arrow_angle), end_y - arrow_length * math.sin(angle - arrow_angle))
    p2 = (end_x - arrow_length * math.cos(angle + arrow_angle), end_y - arrow_length * math.sin(angle + arrow_angle))
    pygame.draw.polygon(surface, color, [(end_x, end_y), p1, p2]) 

def draw_gap_junctions(surface, env, blueprint, margin_x, margin_y, spacing_x, spacing_y):
    """Draws the dynamic astrocytic syncytium web perfectly scaled for the Network Diagram."""
    if not hasattr(blueprint, 'syncytium_adjacency'):
        return

    pad = min(20, spacing_x // 3)
    grid_size = int(math.sqrt(blueprint.num_neurons))

    # 1. Calculate the bounding boxes and centers of each Astrocyte Domain
    domain_rects = {}
    astrocyte_domains = blueprint.raw_json.get("astrocyte_domains", [])
    
    for d in range(blueprint.num_domains):
        nodes = astrocyte_domains[d] if d < len(astrocyte_domains) else []
        if not nodes: continue
        
        # Determine exact screen coordinates for every node in this domain
        xs = [margin_x + (i // grid_size) * spacing_x for i in nodes]
        ys = [margin_y + (i % grid_size) * spacing_y for i in nodes]
        
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        
        # Calculate center point and dimensions including the visual pad
        cx = (min_x + max_x) // 2
        cy = (min_y + max_y) // 2
        w = (max_x - min_x) + (pad * 2)
        h = (max_y - min_y) + (pad * 2)
        
        domain_rects[d] = {"cx": cx, "cy": cy, "w": w, "h": h}

    # 2. Draw the connections based on the Adjacency Matrix
    adj_matrix = blueprint.syncytium_adjacency
    for d1 in range(blueprint.num_domains):
        for d2 in range(d1 + 1, blueprint.num_domains):
            if adj_matrix[d1, d2] == 1:
                if d1 in domain_rects and d2 in domain_rects:
                    
                    r1 = domain_rects[d1]
                    r2 = domain_rects[d2]
                    
                    # --- SMARTER ORTHOGONAL ROUTING ---
                    # Calculate bounding box edges
                    r1_left, r1_right = r1["cx"] - r1["w"]//2, r1["cx"] + r1["w"]//2
                    r2_left, r2_right = r2["cx"] - r2["w"]//2, r2["cx"] + r2["w"]//2
                    
                    r1_top, r1_bot = r1["cy"] - r1["h"]//2, r1["cy"] + r1["h"]//2
                    r2_top, r2_bot = r2["cy"] - r2["h"]//2, r2["cy"] + r2["h"]//2
                    
                    # Check for overlap on the axes to determine connection direction
                    overlap_x_left = max(r1_left, r2_left)
                    overlap_x_right = min(r1_right, r2_right)
                    
                    overlap_y_top = max(r1_top, r2_top)
                    overlap_y_bot = min(r1_bot, r2_bot)
                    
                    if overlap_x_left < overlap_x_right:
                        # They align vertically! Draw a vertical line down their shared X space
                        shared_x = (overlap_x_left + overlap_x_right) // 2
                        start_pt = (shared_x, r1["cy"])
                        end_pt = (shared_x, r2["cy"])
                    elif overlap_y_top < overlap_y_bot:
                        # They align horizontally! Draw a horizontal line across their shared Y space
                        shared_y = (overlap_y_top + overlap_y_bot) // 2
                        start_pt = (r1["cx"], shared_y)
                        end_pt = (r2["cx"], shared_y)
                    else:
                        # Fallback for diagonal adjacency (use the old dx/dy math)
                        dx = abs(r1["cx"] - r2["cx"])
                        dy = abs(r1["cy"] - r2["cy"])
                        if dx > dy:
                            shared_y = r1["cy"] if r1["h"] <= r2["h"] else r2["cy"]
                            start_pt = (r1["cx"], shared_y)
                            end_pt = (r2["cx"], shared_y)
                        else:
                            shared_x = r1["cx"] if r1["w"] <= r2["w"] else r2["cx"]
                            start_pt = (shared_x, r1["cy"])
                            end_pt = (shared_x, r2["cy"])
                    
                    # --- DYNAMIC GATING VISUALIZATION ---
                    is_open = True
                    
                    # Selfish Astrocyte (Starvation Quarantine)
                    if env.stomach[0] < (blueprint.max_stomach * 0.1):
                        is_open = False
                        
                    # Adrenaline Lock (Panic Quarantine)
                    if env.norepinephrine[d1] > 0.5 or env.norepinephrine[d2] > 0.5:
                        is_open = False
                        
                    # Determine styling based on state
                    if is_open:
                        if env.vlpo_state[0] == 1:
                            # Sleep Sync: Wide open, highly permeable
                            color = (100, 200, 255) # Bright Cyan
                            width = 15
                        else:
                            # Standard Waking: Base permeability
                            color = (150, 150, 160) # Brightened Gray
                            width = max(3, int(10 * (100 / spacing_x))) # Scale width based on spacing
                    else:
                        # Quarantined / Fire Door Closed
                        color = (255, 50, 50) # Bright Red
                        width = max(1, int(5 * (100 / spacing_x)))
                        
                    pygame.draw.line(surface, color, start_pt, end_pt, width)

def draw_telemetry_pods(surface, env, blueprint, offset_x, offset_y, grid_spacing_x, grid_spacing_y):
    """Draws a tiny 4-bar chemical equalizer in the middle of each domain."""
    # Colors: DA (Magenta), 5HT (Yellow), NE (Cyan), ACh (Green)
    chem_colors = [(255, 50, 255), (255, 255, 50), (50, 255, 255), (50, 255, 50)]
    
    grid_w = int(math.sqrt(blueprint.num_neurons))
    
    for d in range(blueprint.num_domains):
        start = blueprint.domain_offsets[d]
        
        # ---> FIX: Cap the index to len(flat_domains) to prevent crashes if JSON is missing nodes
        end = blueprint.domain_offsets[d+1] if d + 1 < blueprint.num_domains else len(blueprint.flat_domains)
        domain_nodes = [blueprint.flat_domains[idx] for idx in range(start, end)]
        
        if not domain_nodes:
            continue
            
        # 1. Calculate the visual Center of Mass for this domain
        cols = [n // grid_w for n in domain_nodes]
        rows = [n % grid_w for n in domain_nodes]
        
        avg_c = sum(cols) / len(cols)
        avg_r = sum(rows) / len(rows)
        
        # Scale pods based on density
        bar_w = max(2, int(4 * (grid_spacing_x / 100)))
        max_h = max(6, int(12 * (grid_spacing_y / 65)))
        total_w = (4 * bar_w) + 3 
        
        # 2. Position the pod exactly in the middle of the domain
        pod_x = offset_x + (avg_c * grid_spacing_x) - (total_w / 2)
        pod_y = offset_y + (avg_r * grid_spacing_y) - (max_h / 2)
        
        # 3. Gather the chemical levels for this specific domain
        levels = [
            env.dopamine[d],
            env.serotonin[d],
            env.norepinephrine[d],
            env.acetylcholine[d]
        ]
        
        # 4. Draw the tiny bar chart
        rect = pygame.Rect(pod_x - 2 , pod_y -2 , total_w + 2, max_h+2)
        pygame.draw.rect(surface, (0,0,0), rect,1)
        for i, level in enumerate(levels):
            h = int(min(1.0, max(0.0, level)) * max_h)
            if h > 0:
                rect = pygame.Rect(pod_x + (i * (bar_w + 1)), pod_y + (max_h - h), bar_w, h)
                pygame.draw.rect(surface, chem_colors[i], rect)

def draw_activation_heatmap(surface, activations, calcium, start_x, start_y):
    """
    Renders an 8x8 grid where:
    - INNER FILL: Represents immediate Action Potentials (Binary Firing).
    - OUTER BORDER: Represents Calcium concentration (Working Memory / STP).
    """
    node_size = max(8, min(16, 160 // int(math.sqrt(blueprint.num_neurons))))
    margin = max(1, node_size // 4)
    grid_width = int(math.sqrt(blueprint.num_neurons))
    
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


def draw_network(screen, neuron_health, activations, weights, margin_x, margin_y, spacing_x, spacing_y):
    grid_size = int(math.sqrt(blueprint.num_neurons))
    
    for d_idx, domain in enumerate(blueprint.astrocyte_domains):
        if not domain: continue # Guard against missing domains
        xs = [margin_x + (i // grid_size) * spacing_x for i in domain]
        ys = [margin_y + (i % grid_size) * spacing_y for i in domain]
        pad = min(20, spacing_x // 3)
        rect = pygame.Rect(min(xs)-pad, min(ys)-pad, max(xs)-min(xs)+pad*2, max(ys)-min(ys)+pad*2)
        # 3. Calculate color intensity based on GABA
        gaba_level = env.ambient_gaba[d_idx]
        # Adjust the 2.0 divisor based on what your max_astrocyte_gaba is
        intensity = min(235, int((gaba_level / 2.0) * 235))
        # A dark purple/blue background that glows brighter as GABA accumulates
        domain_color = (20 + intensity // 2, 20, 20 + intensity)
        
        domain_col = domain_colors.get(d_idx, (31,31,31))
        pygame.draw.rect(screen, domain_col, rect, border_radius=12)
        pygame.draw.rect(screen, domain_color, rect, width=2, border_radius=12) 

    for i in range(blueprint.num_neurons): 
        for j in range(blueprint.num_neurons): 
            weight = weights[i * blueprint.num_neurons + j]
            if abs(weight) > 0.3:
                c_i, r_i = i // grid_size, i % grid_size
                c_j, r_j = j // grid_size, j % grid_size
                x_i = margin_x + c_i * spacing_x; y_i = margin_y + r_i * spacing_y
                x_j = margin_x + c_j * spacing_x; y_j = margin_y + r_j * spacing_y
                
                thickness = max(1, min(8, int(abs(weight) * 3)))
                is_active = activations[i] > 0.5  # Axon lights up when SENDER fires!
                
                # --- COLOR LOGIC BASED ON SENDER (i) ---
                if blueprint.neuron_type[i] == 1:
                    # ⚪ WHITE MATTER (Projection Hubs) -> White / Bright Silver when active, Muted Slate when resting
                    color = (255, 255, 255) if is_active else (75, 80, 95)
                else:
                    # 🔘 GREY MATTER (Local Interneurons) -> Polarized Colors
                    if blueprint.node_signs[i] > 0:
                        color = (100, 255, 100) if is_active else (20, 80, 20)
                    else:           # Inhibitory
                        color = (255, 100, 100) if is_active else (90, 25, 25)
                        
                draw_directional_synapse(screen, color, (x_i, y_i), (x_j, y_j), thickness)      
      
                
    for i in range(blueprint.num_neurons):
        c, r = i // grid_size, i % grid_size
        x = margin_x + c * spacing_x
        y = margin_y + r * spacing_y
        intensity = max(0, min(255, int(neuron_health[i] * 255)))
        
        if i in blueprint.sensory_and_cpg_nodes: base_color = (100, 100, intensity)
        elif i in blueprint.motor_nodes: base_color = (intensity, 128, 128)
        else: base_color = (150, intensity, 150)
            
        if hasattr(env.blueprint, 'idx_touch_l') and i in [env.blueprint.idx_touch_l, getattr(env.blueprint, 'idx_touch_r', -1)] and env.inputs[i] > 0.1: base_color = (200, 200, 255) 
        elif hasattr(env.blueprint, 'idx_pain_l') and i in [env.blueprint.idx_pain_l, getattr(env.blueprint, 'idx_pain_r', -1), getattr(env.blueprint, 'idx_stomach_cramp', -1), getattr(env.blueprint, 'idx_pain_int', -1)] and env.inputs[i] > 0.1: base_color = (255, 50, 50)   
        elif hasattr(env.blueprint, 'idx_amygdala_bla') and i == env.blueprint.idx_amygdala_bla and env.activations[env.blueprint.idx_amygdala_bla] > env.physio_dna[IDX_ACT_THRESH]: base_color = (255, 100, 100) 
        elif hasattr(env.blueprint, 'idx_amygdala_cea') and i == env.blueprint.idx_amygdala_cea and env.activations[env.blueprint.idx_amygdala_cea] > env.physio_dna[IDX_ACT_THRESH]: base_color = (255, 100, 100) 

        node_rad = max(3, min(8, spacing_x // 6))
        pygame.draw.circle(screen, base_color, (x, y), node_rad)
        if activations[i] > 0.5 or env.inputs[i] > 0.5:
            pygame.draw.circle(screen, (255, 255, 255), (x, y), max(1, node_rad // 2))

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
            elif lbl_text in ["hunger", "sated", "cpg"]: color = (255, 200, 100) 

            y_offset = 20 if "out" in lbl_text else -30
            lbl_surface = lbl_font.render(lbl_text, True, color)
            screen.blit(lbl_surface, (x - lbl_surface.get_width() // 2, y + y_offset))


max_x = spawn_x
min_x = spawn_x
max_y = spawn_y
min_y = spawn_y


# =================================================================
# --- COMPILER WARMUP SCREEN ---
# =================================================================
# 1. Paint a loading screen
screen.fill((20, 20, 20))
loading_font = pygame.font.SysFont("Arial", 32, bold=True)
text_surf = loading_font.render("⚙️ JIT Compiling Neural Engine... (Please wait 3-5 seconds)", True, (255, 255, 0))
text_rect = text_surf.get_rect(center=(screen.get_width()//2, screen.get_height()//2))
screen.blit(text_surf, text_rect)
    
# 2. Force Pygame to draw the screen BEFORE the thread locks up!
pygame.display.flip()
    
# 3. Trigger the Numba compilation
# By running step() once here, the compiler absorbs the delay behind the loading screen
env.step(fast_mode=False)
logger = TelemetryLogger()    
print("✅ Compilation Complete. Entering visual loop.")
# =================================================================
# --- MAIN LOOP ---

running = True
debugchem = False
while running:
    
    if env.frames_lived % 10 == 0 and debugchem :
        logger.log_chemical_state(env, env.frames_lived, blueprint.num_domains, blueprint)
    
    for event in pygame.event.get():
        if event.type == pygame.QUIT: running = False
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_f:
            fast_mode = not fast_mode

    is_dead, death_reason, meal_triggered = env.step( fast_mode=fast_mode)
    dyn_mutation = curriculum.get_active_mutation_rate(TARGET_TIER) 
    
    # --- 2D FORENSIC SCORING UPDATES ---

    current_y = getattr(env, 'worm_y', spawn_y)
    if env.worm_x > max_x: max_x = env.worm_x
    if env.worm_x < min_x: min_x = env.worm_x
    if current_y > max_y: max_y = env.worm_y
    if current_y < min_y: min_y = env.worm_y

    if env.stomach > last_stomach + 50.0: food_eaten_count += 1
    last_stomach = env.stomach
            
    current_health = float(np.mean(env.neuron_health))
    if current_health < last_health - 0.1: bird_attack_count += 1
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
                foods_str = ", ".join([f"{fx:.1f}" for fx in env.foods_x])
                
                
                # ---> NEW: Extract Chemical States <---
                da = np.mean(env.dopamine)
                se = np.mean(env.serotonin)
                ne = np.mean(env.norepinephrine)
                ach = np.mean(env.acetylcholine)
                mel = getattr(env, 'melatonin', [0.0])[0] if hasattr(env, 'melatonin') else 0.0
                sleep_pressure = np.mean(env.adenosine_pool)
                # Determine Sleep State
                is_asleep_bool = env.vlpo_state[0] == 1
                is_asleep_str = "YES" if is_asleep_bool else "NO"
        
                if is_asleep_bool:
                 # ---> FIX: Read the ACh Latch to accurately determine REM state!
                    rem_state = "REM" if ach > 0.5 else "NREM"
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
  Traces       : Mean: {np.mean(env.traces):.4f} | Max: {np.max(env.traces):.4f}
  Sleep Tags   : Mean: {np.mean(env.synaptic_tags):.4f} | Max: {np.max(env.synaptic_tags):.4f}
  Health       : Min: {np.min(env.neuron_health):.4f} | Max: {np.max(env.neuron_health):.4f} | Dead: {np.sum(env.neuron_health <= 0)}/{blueprint.num_neurons}
  Astro Demands: [f"{astro_demands_str}" for dom in blueprint.astrocyte_domains]
  Weights      : Min: {np.min(env.weights):.4f} | Max: {np.max(env.weights):.4f} | Mean: {np.mean(env.weights):.4f}"

  --- SENSOR DEBUG ---

  🧪 --- CHEMICAL COMPASS ---
  State        : Asleep: {is_asleep_str} | Phase: {rem_state}
  Adenosine    : {sleep_pressure:.2f} (Sleep Pressure)
  Melatonin    : {mel:.3f} (Darkness)
  Acetylcholine: {ach:.3f} (Focus/Learning)
  Dopamine     : {da:.3f} (Reward/LTP)
  Serotonin    : {se:.3f} (Patience/LTD)
  Norepinephrine:{ne:.3f} (Panic/Vasomotion)
"""
                f.write(log_str)
                f.write("-" * 50 + "\n")
                formatted_params = [f"[{i}]:{val:.4f}" for i, val in enumerate(env.physio_dna)]
                f.write(", ".join(formatted_params) + "\n")
                f.write("-" * 50 + "\n")

            if meal_triggered:
                decay_val = env.physio_dna[IDX_DECAY]
                lr_val = env.physio_dna[IDX_LEARN_RATE]
                f.write(f"[Frame {env.frames_lived}] 🟢 MEAL TRIGGERED! Stomach -> {env.max_stomach:.1f} | Applied Tax: {decay_val:.4f} | LR: {lr_val:.4f}\n")

            if hasattr(env, 'neurogenesis_events') and len(env.neurogenesis_events) > 0:
                f.write(f"[Frame {env.frames_lived}] ⚡ NEUROGENESIS: {len(env.neurogenesis_events)} pathways structurally reinforced.\n")

            if is_dead:
                f.write(f"[Frame {env.frames_lived}] 💀 DEATH: {death_reason}\n\n")

    if is_dead:
        max_distance_traveled = max(abs(max_x - spawn_x), abs(min_x - spawn_x), abs(max_y - spawn_y), abs(min_y - spawn_y))
        safe_dist = float(np.sum(max_distance_traveled))
        life_score = int((env.frames_lived // 10) + (safe_dist * 2) + (food_eaten_count * 100) - (bird_attack_count * 100))
        print(f"☠️ Worm Died ({env.death_reason}) | Frames: {env.frames_lived} | Evaluated Score: {life_score}")
        print(f"🔄 Respawning Tier {TARGET_TIER} Champion for further observation...")
        
        # Fetch the explicit yolk size from the active tier
        current_starting_yolk = getattr(active_tier, 'starting_yolk', 500.0)

        # ---> THE FIX: Explicitly name every single parameter! <---
        env = WormEnvironment(
            dna=initial_dna, 
            blueprint=blueprint,
            curriculum=curriculum,
            starting_yolk=current_starting_yolk,
            env_blueprint=env_blueprint, 
            curriculum_tier=TARGET_TIER
        )
        
        spawn_x = env.worm_x[0]
        spawn_y = getattr(env, 'worm_y', env_blueprint.height / 2) 
        max_distance_traveled = 0.0
        food_eaten_count = 0
        bird_attack_count = 0
        last_stomach = env.stomach
        last_health = float(np.mean(env.neuron_health))
        
    if not fast_mode:
        sim_surface.fill((30,30,30))
        screen.fill((20, 20, 20))
        
        # ====================================================
        # 1. NEW 2D ARENA RENDERING
        # ====================================================
        # Draw Arena Bounds
        arena_rect = pygame.Rect(10, 10, env_blueprint.width - 20, env_blueprint.height - 20)
        pygame.draw.rect(sim_surface, (70, 70, 90), arena_rect, 4, border_radius=10)

        # Get 2D Arrays (With safety fallbacks for 1D engines)
        foods_y = getattr(env, 'foods_y', [env_blueprint.height / 2] * len(env.foods_x))
        worm_y = getattr(env, 'worm_y', env_blueprint.height / 2)
        worm_angle = getattr(env, 'worm_angle', 0.0)

        # Draw Food Particles
        for i in range(len(env.foods_x)):
            fx = int(env.foods_x[i])
            fy = int(foods_y[i])
            pygame.draw.circle(sim_surface, (100, 255, 100), (fx, fy), 10)
            pygame.draw.circle(sim_surface, (50, 150, 50), (fx, fy), 12, 2)

        # Draw Worm & Heading Indicator
        wx, wy = int(env.worm_x[0]), int(worm_y[0])
        pygame.draw.circle(sim_surface, (200, 200, 255), (wx, wy), 8)
        hx = wx + math.cos(worm_angle[0]) * 12
        hy = wy + math.sin(worm_angle[0]) * 12
        pygame.draw.circle(sim_surface, (255, 255, 255), (int(hx), int(hy)), 4)

        # --- CLEAN UNIFIED HUD ---
        dash_surface.fill((50, 50, 50))

        tier_font = pygame.font.SysFont("Arial", 24, bold=True)
        tier_text = tier_font.render(f"🧬 TIER: {TARGET_TIER}", True, (0, 255, 255))
        dash_surface.blit(tier_text, (20, 20))
        

        
        dash_surface.blit(font.render(f"Gen: {generation} | Life: {env.frames_lived}f", True, (255, 255, 255)), (10, 10))
        dash_surface.blit(font.render(f"Best: {best_score}f", True, (255, 215, 0)), (10, 35))
        
        dash_surface.blit(font.render(f"EPOCH: {phase_name}", True, phase_color), (10, 60))
        dash_surface.blit(font.render(f"Mutation Rate: {dyn_mutation:.3f}", True, (200, 150, 255)), (10, 85))
        
        y_offset = 110
        if spawn_radius:
            dash_surface.blit(font.render(f"Training Wheels: {spawn_radius}px", True, (150, 150, 150)), (10, y_offset))
            y_offset += 25

        if hasattr(env, 'birds_active') and best_score > curriculum.get_tier(2).score_threshold and env.birds_active.any():
            dash_surface.blit(font.render("BIRD ACTIVE!", True, (255, 50, 50)), (env_blueprint.width//2 - 50, 20))
            
        if hasattr(env.blueprint, 'idx_amygdala_cea') and env.activations[env.blueprint.idx_amygdala_cea] > env.physio_dna[IDX_ACT_THRESH]: 
            panic_text = font.render("AMYGDALA PANIC!", True, (255, 100, 100))
            dash_surface.blit(panic_text, (env_blueprint.width//2 - 65, 50))            

        if fast_mode: 
            screen.blit(font.render("FAST MODE: Press F to watch", True, (0, 255, 255)), (10, y_offset))
        
        # --- METABOLIC HUD ---
        bar_width = 200
        bar_height = 20
        bar_x = env_blueprint.width - bar_width - 20
        
        bar_y = 20
        stomach_pct = env.stomach[0] / env.max_stomach
        pygame.draw.rect(dash_surface, (50, 50, 50), (bar_x, bar_y, bar_width, bar_height), border_radius=5)
        if stomach_pct > 0.8: fill_color = (100, 255, 100)  
        elif stomach_pct > 0.2: fill_color = (255, 255, 100) 
        else: fill_color = (255, 100, 100) 
        pygame.draw.rect(dash_surface, fill_color, (bar_x, bar_y, int(bar_width * stomach_pct), bar_height), border_radius=5)
        pygame.draw.rect(dash_surface, (200, 200, 200), (bar_x, bar_y, bar_width, bar_height), 2, border_radius=5)
        stomach_text = font.render(f"STOMACH: {stomach_pct:.2f}%", True, (255, 255, 255))
        dash_surface.blit(stomach_text, (bar_x, bar_y + 25))

        vesicle_pct = np.mean(env.vesicles) / env.max_vesicle_pool
        v_bar_y = bar_y + 50
        pygame.draw.rect(dash_surface, (50, 50, 50), (bar_x, v_bar_y, bar_width, bar_height), border_radius=5)
        if vesicle_pct > 0.6: v_fill_color = (0, 255, 255)      
        elif vesicle_pct > 0.3: v_fill_color = (200, 100, 255)  
        else: v_fill_color = (255, 50, 50)                      
        pygame.draw.rect(dash_surface, v_fill_color, (bar_x, v_bar_y, int(bar_width * vesicle_pct), bar_height), border_radius=5)
        pygame.draw.rect(dash_surface, (200, 200, 200), (bar_x, v_bar_y, bar_width, bar_height), 2, border_radius=5)
        vesicle_text = font.render(f"VESICLES: {int(vesicle_pct * 100)}%", True, (255, 255, 255))
        dash_surface.blit(vesicle_text, (bar_x, v_bar_y + 25))

        d_bar_y = v_bar_y + 50
        # =================================================================
        # DRAW SLEEP PRESSURE (Adenosine) BAR
        # =================================================================
        # We assume 200.0 is roughly the visual cap/threshold for sleep
        sleep_pressure_pct = min(1.0, np.mean(env.adenosine_pool) / 200.0) 
        
        # Position it 50 pixels below the Dopamine bar
        a_bar_y = d_bar_y + 50  
        
        # Draw background track
        pygame.draw.rect(dash_surface, (50, 50, 50), (bar_x - bar_width, d_bar_y, bar_width, bar_height), border_radius=5)
        
        # Draw the filling Cyan bar
        pygame.draw.rect(dash_surface, (100, 200, 255), (bar_x - bar_width, d_bar_y, int(bar_width * sleep_pressure_pct), bar_height), border_radius=5)
        
        # Draw the outline border
        pygame.draw.rect(dash_surface, (200, 200, 200), (bar_x - bar_width , d_bar_y, bar_width, bar_height), 2, border_radius=5)
        
        # Add the Text Label
        adenosine_text = font.render(f"SLEEP PRESSURE: {int(sleep_pressure_pct * 100)}%", True, (255, 255, 255))
        dash_surface.blit(adenosine_text, (bar_x - bar_width, d_bar_y + 25))

        # =================================================================
        # DRAW Health BAR
        # =================================================================
        
        # Draw background track
        pygame.draw.rect(dash_surface, (50, 50, 50), (bar_x - bar_width, v_bar_y, bar_width, bar_height), border_radius=5)
        
        # Draw the filling Cyan bar
        pygame.draw.rect(dash_surface, (100, 200, 255), (bar_x - bar_width, v_bar_y, int(bar_width*(env.worm_health[0]/100)), bar_height), border_radius=5)
        
        # Draw the outline border
        pygame.draw.rect(dash_surface, (200, 200, 200), (bar_x - bar_width , v_bar_y, bar_width, bar_height), 2, border_radius=5)
        
        # Add the Text Label
        physio_health_text = font.render(f"Health: {env.worm_health[0]}%", True, (255, 255, 255))
        dash_surface.blit(physio_health_text, (bar_x - bar_width, v_bar_y + 25))

        # =================================================================
        # DRAW SLEEP/PANIC INDICATORS
        # =================================================================
        indicator_font = pygame.font.SysFont("Courier", 24, bold=True)      
        
        if env.vlpo_state[0] == 2:    
            # REM SLEEP
            status_text = font.render("Dreaming", True, (200, 200, 255))
        elif env.vlpo_state[0] == 1:
            # NREM SLEEP
            status_text = font.render("Zzz...", True, (150, 150, 255))
        else:
            status_text=""


        if np.mean(env.ambient_gaba) > 0.5 and not env.vlpo_state[0]:
           # Catatonic Panic Attack!
            status_text = font.render("❄️ FREEZE!", True, (255, 50, 50))
            
        if not status_text == "":
            sim_surface.blit(status_text, (int(env.worm_x[0]) + 15, int(env.worm_y[0]) - 25))
        
        # =================================================================
        # DRAW BIRDS (PREDATORS)
        # =================================================================
        if hasattr(env, 'birds_active'):
            for b in range(len(env.birds_active)):
                if env.birds_active[b]:
                    bx = int(env.birds_x[b])
                    by = int(env.birds_y[b])
                    b_state = env.birds_state[b]
                    
                    color = (0, 255, 0) # Wander (Green)
                    if b_state == 1: color = (255, 255, 0) # Pause (Yellow)
                    if b_state == 2: color = (255, 0, 0)   # Attack (Red)
                    if b_state == 3: color = (0, 0, 255)   # Digest/Flee (Blue)
                    

                    pygame.draw.polygon(sim_surface, color, [
                        (bx, by - 10),
                        (bx - 10, by + 10),
                        (bx + 10, by + 10)
                    ])

        # =================================================================
        # DRAW BOTS (KIN)
        # =================================================================
        if hasattr(env, 'bots_active'):
            for b in range(len(env.bots_active)):
                if env.bots_active[b]:
                    bx = int(env.bots_x[b])
                    by = int(env.bots_y[b])
                    b_state = env.bots_state[b]
                    
                    color = (0, 255, 0) # Wander (Green)
                    if b_state == 1: color = (64, 192, 64) # Pause (dark green)
                    if b_state == 2: color = (0, 255, 255)   # Forage (Cyan)
                    if b_state == 3: color = (0, 0, 255)   # Flee (Blue)
                    
                    pygame.draw.circle(sim_surface, color, (bx, by),8)
                    if env.bots_state[b] == 1:
                        sleep_txt = indicator_font.render("z", True, (150, 150, 200))
                        sim_surface.blit(sleep_txt, (int(env.bots_x[b]) + 10, int(env.bots_y[b]) - 15))

        # =================================================================
        # DRAW DAY/NIGHT CYCLE & THE SUN
        # =================================================================
        if hasattr(env, 'sun_intensity') and env.sun_intensity < 1.0:
            darkness = int(223 * (1.0 - env.sun_intensity) ) 
            night_surface = pygame.Surface((env_blueprint.width, env_blueprint.height))
            night_surface.set_alpha(darkness)
            night_surface.fill((0, 0, 15))
            sim_surface.blit(night_surface, (0, 0))

        if hasattr(env, 'sun_intensity') and env.sun_intensity > 0.0:
            pygame.draw.circle(sim_surface, (255, 255, 200), (int(env.sun_x), int(env.sun_y-400)), 15)
            halo_radius = int(30 * env.sun_intensity)
            pygame.draw.circle(sim_surface, (255, 200, 0), (int(env.sun_x), int(env.sun_y-400)), halo_radius, 2)

        # -------------------------------------------------------------
        # UI DYNAMIC SCALING (To accommodate 256-node brains)
        # -------------------------------------------------------------
        # 16 columns of 100px will draw completely off a 900px screen. We dynamically 
        # compress the spacing and margins so any brain geometry fits perfectly!
        ui_grid_width = int(math.sqrt(blueprint.num_neurons))
        ui_margin_x = 50
        ui_margin_y = 200 
        ui_spacing_x = min(100, 800 // max(1, ui_grid_width)) 
        ui_spacing_y = min(100, 800 // max(1, ui_grid_width)) 

        draw_activation_heatmap(dash_surface, env.activations, env.calcium, 250, 5)
        draw_gap_junctions(dash_surface, env, blueprint, ui_margin_x, ui_margin_y, ui_spacing_x, ui_spacing_y)
        draw_network(dash_surface, env.neuron_health, env.activations, env.weights, ui_margin_x, ui_margin_y, ui_spacing_x, ui_spacing_y)
        draw_telemetry_pods(dash_surface, env, blueprint, ui_margin_x, ui_margin_y, ui_spacing_x, ui_spacing_y)
        
        screen.blit(sim_surface, (0,0))
        screen.blit(dash_surface, (900,0))
        pygame.display.flip()
        clock.tick(30)
    
pygame.quit()


========================================
FILE: runners/headless.py
========================================

import argparse
import statistics
import numpy as np
import multiprocessing as mp

from systems.evolution_engine import UniversalEvolutionEngine
from systems.state_manager import save_and_log_state, load_or_initialize_state
from systems.simulator import WormEnvironment
from core.genetics import generate_dna, mutate_dna
from models.organism import OrganismBlueprint
from core.curriculum import Curriculum
from models.environment import EnvironmentBlueprint
import fcntl #  Import the file control library

# --- DEFINE THE LOCK FILE ---
LOCK_FILE = "headless.lock"

def acquire_lock():
    """Attempts to acquire an OS-level exclusive lock. Exits if already locked."""
    try:
        lock_fd = open(LOCK_FILE, 'w')
        # LOCK_EX = Exclusive Lock, LOCK_NB = Non-Blocking (Don't wait, fail instantly)
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return lock_fd
    except (IOError, BlockingIOError):
        print("\n========================================================")
        print("❌ CRITICAL ERROR: EVOLUTION ENGINE ALREADY RUNNING!")
        print("   Another instance of headless.py holds the process lock.")
        print("   Please terminate the ghost process or check your tabs.")
        print("========================================================\n")
        sys.exit(1)


# 1. Domain Configuration
parser = argparse.ArgumentParser(description="Domain Configurator")
parser.add_argument('--tier', type=int, default=0, help="The Curriculum Tier to train (0-5).")
parser.add_argument('--species', type=str, default="species_org_v1.json", help="Path to species JSON.")
args = parser.parse_args()
TARGET_TIER = args.tier

blueprint = OrganismBlueprint(json_path=args.species)
curriculum = Curriculum(blueprint=blueprint, base_mutation_rate=0.1)
active_tier = curriculum.get_tier(TARGET_TIER)

# 2. Define the Wrappers (Injecting Domain Context)
def evaluate_wrapper(dna):
    """The 3-life triathlon. Returns a single fitness integer."""
    scores = []
    current_starting_yolk = getattr(active_tier, 'starting_yolk', 500.0)
    for _ in range(3):
        local_env_blueprint = EnvironmentBlueprint(width=900.0, height=800, num_foods=25, num_birds=active_tier.num_birds)
        env = WormEnvironment(dna, blueprint, curriculum, current_starting_yolk, local_env_blueprint, TARGET_TIER)
        
        spawn_x, spawn_y = float(env.worm_x[0]), float(env.worm_y[0])
        max_x, min_x = spawn_x, spawn_x
        max_y, min_y = spawn_y, spawn_y
        food_eaten_count, bird_attack_count = 0, 0
        last_stomach, last_health = float(env.stomach[0]), float(np.mean(env.neuron_health))

        while not env.is_dead:
            env.step(fast_mode=True)
            current_x, current_y = float(env.worm_x[0]), float(env.worm_y[0])
            if current_x > max_x: max_x = current_x
            if current_x < min_x: min_x = current_x
            if current_y > max_y: max_y = current_y
            if current_y < min_y: min_y = current_y
            
            current_stomach = float(env.stomach[0])
            if current_stomach > last_stomach + 50.0: food_eaten_count += 1
            current_health = float(np.mean(env.neuron_health))
            if current_health < last_health - 0.10: bird_attack_count += 1
            last_stomach, last_health = current_stomach, current_health

        # ---> NEW: Harmonic Diminishing Returns for Food <---
        food_bonus = 0
        for i in range(1, food_eaten_count + 1):
            food_bonus += int(5000 / i)

        safe_dist = float(np.sum(max(abs(max_x - spawn_x), abs(min_x - spawn_x), abs(max_y - spawn_y), abs(min_y - spawn_y))))
        life_score = int((env.frames_lived // 10) + safe_dist + food_bonus - (bird_attack_count * 1000))
        scores.append(max(1, life_score))
    return int(statistics.median(scores))

def mutate_wrapper(dna):
    return mutate_dna(dna, blueprint, curriculum, TARGET_TIER)

def load_wrapper():
    """Maps your specific state_manager to the engine's generic dict format."""
    gen, tar, stag, stack, node, nodes, edges, dna, tot, count = load_or_initialize_state(
        lambda: generate_dna(blueprint, curriculum, TARGET_TIER), blueprint, curriculum, TARGET_TIER
    )
    return {
        'generation': gen, 'local_target_score': tar, 'local_stagnation_counter': stag,
        'ancestry_stack': stack, 'current_node_id': node, 'dot_nodes': nodes, 'dot_edges': edges,
        'best_dna': dna, 'lineage_total': tot, 'lineage_count': count
    }

def save_wrapper(state):
    """Maps the engine's dict output back to your specific state_manager."""
    save_and_log_state(
        state['generation'], state['local_target_score'], state['local_stagnation_counter'], 
        state['ancestry_stack'], state['current_node_id'], state['dot_nodes'], state['dot_edges'], 
        state['best_dna'], state['lineage_total'], state['lineage_count'], TARGET_TIER
    )
    # Generic CSV logging
    current_avg = int(state['lineage_total'] / state['lineage_count']) if state['lineage_count'] > 0 else 0
    with open(f"history_tier_{TARGET_TIER}.csv", "a") as f:
        f.write(f"{state['generation']},{state['local_target_score']},{state['local_target_score']},{current_avg}\n")

# 3. Boot the Engine
if __name__ == '__main__':
    mp.freeze_support()
    engine = UniversalEvolutionEngine(
        evaluate_fn=evaluate_wrapper,
        mutate_fn=mutate_wrapper,
        load_state_fn=load_wrapper,
        save_state_fn=save_wrapper,
        fitness_baseline=200,
        base_patience=active_tier.base_patience,
        max_doom_patience=active_tier.stagnation_patience,
        hero_threshold=active_tier.hero_threshold,
        score_threshold=curriculum.get_tier(2).score_threshold
    )
    engine.run()


========================================
FILE: systems/evolution_engine.py
========================================

import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor
import sys

class UniversalEvolutionEngine:
    def __init__(self, 
                 evaluate_fn, 
                 mutate_fn, 
                 load_state_fn, 
                 save_state_fn,
                 population_size=None,
                 fitness_baseline=200,
                 base_patience=10,
                 max_doom_patience=1000,
                 hero_threshold=None,
                 score_threshold=0):
        
        # Injected Domain Functions
        self.evaluate_fn = evaluate_fn
        self.mutate_fn = mutate_fn
        self.load_state_fn = load_state_fn
        self.save_state_fn = save_state_fn
        
        # Engine Hyperparameters
        self.population_size = population_size or max(1, mp.cpu_count() - 1)
        self.fitness_baseline = fitness_baseline
        self.base_patience = base_patience
        self.max_doom_patience = max_doom_patience
        self.hero_threshold = hero_threshold
        self.score_threshold = score_threshold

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

        best_score = local_target_score
        
        # Initialize Absolute Vault & Doom Trackers
        absolute_ceiling_score = local_target_score
        absolute_best_dna = best_dna.copy()
        doom_counter = 0
        current_rollback_count = 0
        lineage_age = 0

        pool = ThreadPoolExecutor(max_workers=self.population_size)
        foundation_dna = best_dna.copy()

        try:
            while True:
                # 2. Spawn agnostic children
                population_dna = [self.mutate_fn(best_dna) for _ in range(self.population_size)]

                # 3. Evaluate blindly (Black Box triathlon)
                batch_scores = list(pool.map(self.evaluate_fn, population_dna))
                
                lineage_total += sum(batch_scores)
                lineage_count += len(batch_scores)
                
                batch_best_score = max(batch_scores)
                best_child_idx = batch_scores.index(batch_best_score)
                batch_best_dna = population_dna[best_child_idx]

                # =========================================================
                # 4. EVOLUTION LOGIC (Agnostic Patience System)
                # =========================================================

                # Track Absolute Ceiling
                if batch_best_score > absolute_ceiling_score:
                    print(f"Gen {generation} | 🏆 SHATTERED THE CEILING! New Absolute High: {batch_best_score}")
                    absolute_ceiling_score = batch_best_score
                    absolute_best_dna = batch_best_dna.copy()
                    doom_counter = 0
                else:
                    doom_counter += 1

                # Check Local Target Improvement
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
                    
                    current_rollback_count = 0 
                    ancestry_stack.append((best_dna.copy(), current_node_id, prev_champ_avg, local_target_score, best_score, 0))

                    lineage_total, lineage_count = 0.0, 0
                    
                    self.save_state_fn({
                        'generation': generation, 'local_target_score': local_target_score, 
                        'local_stagnation_counter': local_stagnation_counter, 'ancestry_stack': ancestry_stack, 
                        'current_node_id': current_node_id, 'dot_nodes': dot_nodes, 'dot_edges': dot_edges, 
                        'best_dna': best_dna, 'lineage_total': lineage_total, 'lineage_count': lineage_count
                    })
       
                else:
                    # Dynamically scale patience
                    scaled_local_patience = min(self.max_doom_patience, self.base_patience + (local_target_score // 100))
                    current_local_patience = scaled_local_patience * 2 if local_target_score > self.score_threshold else scaled_local_patience
                    
                    if current_rollback_count > 0:
                        current_local_patience = max(1, current_local_patience // (1.5 ** current_rollback_count))
                    
                    current_avg = int(lineage_total / lineage_count) if lineage_count > 0 else 0
                    
                    # Catastrophic Failure Strike System
                    if local_target_score > 300 and batch_best_score < (local_target_score * 0.25):
                        local_stagnation_counter += max(2, current_local_patience / 100)
                    else:
                        local_stagnation_counter += 1
                    
                    print(f"Gen {generation} (Age {lineage_age}) | Best: {batch_best_score} (Target {local_target_score}) | Stag: {local_stagnation_counter:.2f}/{current_local_patience} | Doom: {doom_counter}/{self.max_doom_patience} | Era Avg: {current_avg}")
                    
                    # EVENT A: LINEAGE DOOMED
                    if doom_counter > self.max_doom_patience:
                        if self.hero_threshold and absolute_ceiling_score >= self.hero_threshold:
                            print("\n🌟 HERO INSTANTIATED! Saving final state and gracefully powering down cluster...")
                            self.save_state_fn({
                                'generation': generation, 'local_target_score': local_target_score, 
                                'local_stagnation_counter': local_stagnation_counter, 'ancestry_stack': ancestry_stack, 
                                'current_node_id': current_node_id, 'dot_nodes': dot_nodes, 'dot_edges': dot_edges, 
                                'best_dna': absolute_best_dna, 'lineage_total': lineage_total, 'lineage_count': lineage_count
                            })
                            pool.shutdown(wait=False, cancel_futures=True)
                            sys.exit(0)
                            
                        print(f"Gen {generation} | 💀 LINEAGE DOOMED. Failed to beat Absolute {absolute_ceiling_score}.")
                        
                        if len(ancestry_stack) < 4:
                            print(f"Gen {generation} | 🛡️ FOUNDATION PROTECTED. Puncturing the baseline hurdle!")
                            best_dna = foundation_dna.copy()
                            new_hurdle = max(self.fitness_baseline, int(absolute_ceiling_score * 0.8))
                            current_node_id = f"root_puncture_{generation}"
                            dot_nodes.append(f'"{current_node_id}" [label="Hurdle Punctured\\nGen {generation}", fillcolor="orange"];')
                            absolute_ceiling_score = local_target_score = best_score = new_hurdle
                            local_stagnation_counter = doom_counter = current_rollback_count = 0
                            ancestry_stack.clear()
                            ancestry_stack.append((best_dna.copy(), current_node_id, 0.0, new_hurdle, new_hurdle, 0))
                        else:
                            prune_index = len(ancestry_stack) // 2 
                            safe_data = ancestry_stack[prune_index]
                            best_dna = safe_data[0].copy()
                            current_node_id = safe_data[1]
                            ancestry_stack = ancestry_stack[:prune_index]
                            
                            doom_node_id = f"doom_{generation}"
                            dot_nodes.append(f'"{doom_node_id}" [label="Deep Prune\\nGen {generation}", fillcolor="purple"];')
                            dot_edges.append(f'"{current_node_id}" -> "{doom_node_id}";')
                            current_node_id = doom_node_id

                        absolute_ceiling_score = local_target_score = best_score = local_stagnation_counter = doom_counter = current_rollback_count = 0
                        lineage_total = lineage_count = 0
                        self.save_state_fn({
                            'generation': generation, 
                            'local_target_score': local_target_score, 
                            'local_stagnation_counter': local_stagnation_counter, 
                            'ancestry_stack': ancestry_stack, 
                            'current_node_id': current_node_id, 
                            'dot_nodes': dot_nodes, 
                            'dot_edges': dot_edges, 
                            'best_dna': best_dna, 
                            'lineage_total': lineage_total, 
                            'lineage_count': lineage_count
                        })

                    # EVENT B: LOCAL STAGNATION
                    elif local_stagnation_counter > current_local_patience:
                        while len(ancestry_stack) > 0:
                            popped_data = ancestry_stack.pop()
                            prev_dna = popped_data[0]
                            reverted_node_id = popped_data[1]
                            historical_target = popped_data[3]
                            historical_best = popped_data[4]
                            historical_rollback_count = popped_data[5] if len(popped_data) > 5 else 0
                            current_rollback_count = historical_rollback_count + 1
                                
                            if current_local_patience / current_rollback_count <= 2:
                                print(f"Gen {generation} | 🪓 BRANCH SEVERED! {reverted_node_id} exhausted all fatigue.")
                                continue 
                                    
                            if current_node_id == reverted_node_id:
                                continue
                            print(f"Gen {generation} | ☠️ STAGNATION. Rolling back to: {reverted_node_id} (Fatigue: {current_rollback_count})")
                                
                            local_target_score = historical_target
                            best_score = historical_best
                                
                            stag_node_id = f"stag_{generation}"
                            dot_nodes.append(f'"{stag_node_id}" [label="Gen {generation}\\nStagnation", fillcolor="lightcoral"];')
                            dot_edges.append(f'"{current_node_id}" -> "{stag_node_id}";')
                            dot_edges.append(f'"{stag_node_id}" -> "{reverted_node_id}" [constraint=false];')
                            local_stagnation_counter = 0
                            current_node_id = reverted_node_id
                            best_dna = prev_dna.copy()
                                
                            ancestry_stack.append((best_dna.copy(), current_node_id, popped_data[2], historical_target, historical_best, current_rollback_count))
                            lineage_total, lineage_count = 0.0, 0
                            break
                        # ---> NEW FIX: Catch the Empty Stack Trap! <---
                        if len(ancestry_stack) == 0:
                            print(f"Gen {generation} | 🛡️ FOUNDATION PROTECTED. Puncturing the baseline hurdle to allow adaptation!")
                            best_dna = foundation_dna.copy()
                            
                            # Safely drop the inherited target score by 20% so the lineage can breathe
                            new_hurdle = max(self.fitness_baseline, int(local_target_score * 0.8))
                            
                            current_node_id = f"root_puncture_{generation}"
                            dot_nodes.append(f'"{current_node_id}" [label="Hurdle Punctured\\nGen {generation}", fillcolor="orange"];')
                            
                            absolute_ceiling_score = local_target_score = best_score = new_hurdle
                            local_stagnation_counter = doom_counter = current_rollback_count = 0
                            
                            ancestry_stack.clear()
                            ancestry_stack.append((best_dna.copy(), current_node_id, 0.0, new_hurdle, new_hurdle, 0))
                            lineage_total = lineage_count = lineage_age = 0

                generation += 1
                lineage_age += 1

        except KeyboardInterrupt:
            print("\n🛑 SHUTDOWN SIGNAL RECEIVED. Gracefully closing threads...")
            pool.shutdown(wait=False, cancel_futures=True)
            sys.exit(0)


========================================
FILE: systems/simulator.py
========================================

import numpy as np
import random
import math
import os
from numba import njit
from numba.typed import List
from models.environment import EnvironmentBlueprint 

from models.organism import *
from core.physics_engine import physics_step, step_predators,step_bots, calculate_ambient_temp, calculate_thermal_sensors
from core.physiology_engine import brain_step

 


    
# =====================================================================
# --- 3. THE NUMBA PHYSICS ENGINE (THE "ENGINE ROOM") ---
# =====================================================================
# By using @njit(fastmath=True), this function is compiled into raw machine code 
# the first time it runs. It strips out all Python interpreter overhead.
@njit(fastmath=True, nogil=True)
def fast_physics_step(
    # --- 1. Context & Environment ---
    fast_mode, frames_lived,
    birds_active, birds_x, birds_y,
    birds_vx, birds_vy, birds_state, birds_timer, 
    bots_active, bots_x, bots_y, bots_vx, bots_vy, 
    bots_state, bots_timer, bots_health, bots_speed,
    

    # --- 2. Physical State ---
    motor_l, motor_r, motor_l_indices, motor_r_indices,
    worm_x, worm_y, worm_angle, stomach, worm_health, neuron_health,
    foods_x, foods_y, max_stomach,spawn_x, spawn_y, last_worm_x, last_worm_y,
    head_radius, foods_active,
        
    # Food Morphology Arrays
    food_sensor_nodes,
    food_sensor_angles,
    food_sensor_radii,
 
    # Bird Morphology Arrays
    bird_sensor_nodes,
    bird_sensor_angles,
    bird_sensor_radii,
    
    # Bots Morphology Arrays
    bots_sensor_nodes,
    bots_sensor_angles,
    bots_sensor_radii,
    
    #Temperature Arrays
    hot_sensor_indices, 
    cold_sensor_indices,

    # --- 3. Brain Dynamic State ---
    activations, weights, inputs, calcium, vesicles, traces, node_traces,
    astrocyte_gaba, ambient_gaba, dopamine, serotonin, norepinephrine, acetylcholine, melatonin,
    allowed_node_mask, resurrected_nodes, resurrected_domains, coma_counter,
    refractory_timers, node_to_domain, signals, node_signs, neuron_fatigue, synaptic_tags,

    # --- 4. Logging ---
    neurogenesis_events,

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
    idx_eye_l, idx_eye_r, vlpo_state, idx_cpg_pacemaker,idx_stomach_cramp,
    idx_touch_l,idx_touch_r,idx_pain_l,idx_pain_r,
    idx_smell_food_l_1,idx_smell_food_l_2,idx_smell_food_r_1,idx_smell_food_r_2,
    idx_smell_bird_l_1,idx_smell_bird_r_2, syncytium_adjacency,motor_domain_mask,
    p_coma_thresh,p_seiz_thresh,p_toxic_thresh,p_sleep_thresh,p_cpg_period,neuron_type, distance_buffer, r_max,
    circadian_phase, idx_scn, 
    # Tactile
    tactile_sensor_nodes,
    tactile_sensor_angles,
    tactile_sensor_radii,
    total_muscle_exertion
):
    # Brain flush
    #inputs.fill(0.0)
    
    # =======================================================
    # 0. PREDATOR & BOT KINEMATICS (Fully inside Numba!)
    # =======================================================
    active_mask = np.ones(1, dtype=np.bool_)
    p_bird_kill = env_params[2]
    p_bird_aware = env_params[3]
    
    # Calculate the sun and temperature early so the bots know when to sleep
    cycle_speed = env_params[4]
    time_of_day = frames_lived * cycle_speed
    sun_intensity = max(0.0, math.sin(time_of_day))
    base_temp = env_params[6]
    temp_amplitude = env_params[7]
    ambient_temp = calculate_ambient_temp(sun_intensity, base_temp, temp_amplitude)
    
    step_predators(
        birds_active, birds_x, birds_y, birds_vx, birds_vy, birds_state, birds_timer,
        worm_x, worm_y, last_worm_x, last_worm_y, worm_health, active_mask,
        bots_active, bots_x, bots_y, bots_health, bots_speed, bots_state, # <--- Fixed arguments
        env_width, env_height, 
        p_bird_kill, p_bird_aware, speed_array, sun_intensity
    )            
    
    step_bots(
        bots_active, bots_x, bots_y, bots_vx, bots_vy, 
        bots_state, bots_timer, bots_health, bots_speed,
        foods_x, foods_y, foods_active, 
        birds_x, birds_y, birds_active,
        env_width, env_height, ambient_temp, env_params[1]
    )
    # ====================================================================
    # 2. RUN THE UNIVERSE
    # ====================================================================
    (
        is_dead, death_reason_code, meal_triggered,
        touch_l, touch_r, pain_l, pain_r, bird_attacking,
        eye_l_activation, eye_r_activation, sun_x, sun_y, sun_intensity, inputs
    ) = physics_step(
        fast_mode, frames_lived,
        motor_l, motor_r,
        worm_x, worm_y, worm_angle, stomach, max_stomach, worm_health,
        foods_x, foods_y, foods_active,
        birds_active, birds_x, birds_y,
        birds_vx, birds_vy, birds_state, birds_timer,
        bots_active, bots_x, bots_y,
        env_width, env_height, max_life_frames,
        env_params, speed_array, sun_intensity,
        inputs,               # Pass inputs array so physics can write to it
        head_radius,
        
        # Food Morphology Arrays
        food_sensor_nodes,
        food_sensor_angles,
        food_sensor_radii,
 
        # Bird Morphology Arrays
        bird_sensor_nodes,
        bird_sensor_angles,
        bird_sensor_radii,
        
        # Bots Morphology Arrays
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
        tactile_sensor_radii
    )
    # ====================================================================
    # 3. TRANSLATE REALITY INTO NEUROLOGICAL INPUTS & HORMONES
    # ====================================================================

    #FIX THIS its hardcoded and we need to handle 0,1 or many
    inputs[idx_cpg_pacemaker] = math.sin(frames_lived * p_cpg_period)
    if (stomach[0]/max_stomach * 100) < 20.0: 
        inputs[idx_hunger_hypothalamus] = 1.0
    else:
        inputs[idx_hunger_hypothalamus] = 0.0
        
    if (stomach[0]/max_stomach *100)  > 80.0:
        inputs[idx_sated] = 1.0
    else:
        inputs[idx_sated] = 0.0
        
    if stomach[0]/max_stomach * 100  < 5:
        inputs[idx_stomach_cramp] = 1.0  # Starvation Cramps
    else:    
        inputs[idx_stomach_cramp] = 0.0  # Starvation Cramps
        
    if touch_l: 
        inputs[idx_touch_l] = 1.0
    else:
        inputs[idx_touch_l] = 0.0
        
    if touch_r: 
        inputs[idx_touch_r] = 1.0
    else:
        inputs[idx_touch_r] = 0.0
        
    if pain_l: 
        inputs[idx_pain_l] = 1.0
    else:
        inputs[idx_pain_l] = 0.0
        
    if pain_r: 
        inputs[idx_pain_r] = 1.0
    else:
        inputs[idx_pain_r] = 0.0

 #   inputs[idx_smell_food_l_1] = smell_food_l
  #  inputs[idx_smell_food_l_2] = smell_food_l
 #   inputs[idx_smell_food_r_1] = smell_food_r
 #   inputs[idx_smell_food_r_2] = smell_food_r
#    inputs[idx_smell_bird_l_1] = smell_bird_l
#    inputs[idx_smell_bird_r_2] = smell_bird_r

    if bird_attacking:
        inputs[idx_pain_int] = 1.0
        dopamine[0] -= 50.0
        for h in range(num_neurons):
            neuron_health[h] -= 0.30
    else:
        inputs[idx_pain_int] = 0.0

    if meal_triggered:
        # =======================================================
        # STARVATION-DRIVEN LEARNING (Orexin-VTA Modulation)
        # =======================================================
        # 1. Calculate how desperate the worm is (0.0 = Sated, 1.0 = Starving)
        orexin_level = 1.0 - (stomach[0] / max_stomach)

        # 2. Scale the dopamine reward.
        # Sated worm gets base 50.0. Starving worm gets up to 150.0!
        desperation_multiplier = 1.0 + (orexin_level * 2.0)
        #for d = range(num_domains):
        dopamine[:] += ((3.0 / num_domains) * desperation_multiplier )
        
  
        
        
        

    # ====================================================================
    # 4. RUN THE CONSCIOUSNESS
    # ====================================================================
    brain_dead = brain_step(
        fast_mode, frames_lived,
        activations, weights, inputs, neuron_health,
        calcium, vesicles, traces, node_traces,
        astrocyte_gaba, ambient_gaba, dopamine, serotonin, norepinephrine, acetylcholine, melatonin, stomach, max_stomach,
        allowed_node_mask, resurrected_nodes, resurrected_domains, coma_counter,
        refractory_timers, node_to_domain,
        signals, node_signs,
        adenosine_pool, metabolic_waste,
        neuron_fatigue, synaptic_tags,
        neuron_type, distance_buffer, r_max,
        neurogenesis_events,
        num_neurons, max_astrocyte_gaba, gaba_recovery_rate,
        gaba_atp_tax, calcium_spike, calcium_decay,
        vesicle_depletion_rate, vesicle_recovery_rate,
        num_domains, trace_decay, decay_rate,
        flat_domains, domain_offsets, max_vesicle_pool,
        physio_dna, 
        flat_anatomy_mask, flat_tier_mask,
        protected_nodes_mask, neuro_domains_mask,
        idx_hunger_hypothalamus, idx_amygdala_bla, idx_amygdala_cea, idx_sated, idx_eye_l, idx_eye_r,
        vlpo_state, idx_pain_l,idx_pain_r, idx_pain_int, syncytium_adjacency, motor_domain_mask,
        p_coma_thresh,p_seiz_thresh,p_toxic_thresh,p_sleep_thresh, circadian_phase, idx_scn, hot_sensor_indices, cold_sensor_indices
    )
    # =======================================================
    # PARASYMPATHETIC HEALING (Rest & Digest)
    # =======================================================
    # Check if the VLPO Sleep Switch is flipped ON
    if vlpo_state[0] == 1.0: 
        # Only heal if damaged
        if worm_health[0] < 100.0:
            # Slowly regenerate tissue (e.g., 0.05 HP per frame = 3 HP per second)
            worm_health[0] += 0.05 
                
            # Cap health at the maximum
            if worm_health[0] > 100.0:
                worm_health[0] = 100.0
                
            # Thermodynamic Realism: Cellular repair requires ATP!
            # Deduct a tiny fraction from the stomach to prevent "free" infinite healing.
            stomach[0] -= 0.1
            
    # ====================================================================
    # MUSCULAR THERMODYNAMIC TAX
    # ====================================================================
    # You can tune this constant. 0.5 means a fully firing muscle 
    # drains 0.5 ATP per frame.
    MUSCLE_ATP_COST = 0.5 
    
    # Directly drain the stomach based on total mechanical effort
    stomach[0] -= (total_muscle_exertion * MUSCLE_ATP_COST)
    
    # Make sure the stomach doesn't drop below 0 to avoid math bugs later
    if stomach[0] < 0.0:
        stomach[0] = 0.0
    # ====================================================================
    # 5. SYSTEMIC DEATH CHECKS
    # ====================================================================
    is_paralyzed = True
    for m in motor_l_indices:
        if neuron_health[m] > 0: is_paralyzed = False
    for m in motor_r_indices:
        if neuron_health[m] > 0: is_paralyzed = False

    if worm_health[0] <= 0:
        is_dead = True
        death_reason_code = 5


    if is_paralyzed:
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
            
        if motor_fuel < physio_dna[IDX_LAST_GASP1] or motor_activity < physio_dna[IDX_LAST_GASP2]:
            is_dead = True
            death_reason_code = 2
    elif brain_dead:
        is_dead = True
        death_reason_code = 4
    
     # ---> THE ANTI-POTATO MECHANIC (Failure to Thrive) <---
    # Give the worm 150 frames (~2.5 seconds) to figure out how to crawl.
    # If it hasn't moved at least 20 pixels from where it was born, kill it.
    if frames_lived == 150 :
        dist_from_spawn = math.sqrt((worm_x[0] - spawn_x[0])**2 + (worm_y[0] - spawn_y[0])**2)
        if dist_from_spawn < 5.0:
            is_dead = True
            death_reason_code = 4  # New Code: Failure to Thrive


    # ====================================================================
    # 6. SPINAL CORD ARC (Translating Mind back to Matter)
    # ====================================================================
    
    # EXTRACT MOTOR OUTPUTS (Dampened by Serotonin for "Patience/Inhibition")
    next_motor_l = 0.0
    for m in motor_l_indices:
        next_motor_l += activations[m] * (1.0 - (serotonin[node_to_domain[m]] * 0.5))

    next_motor_r = 0.0
    for m in motor_r_indices:
        next_motor_r += activations[m] * (1.0 - (serotonin[node_to_domain[m]] * 0.5)) 

    return (
        is_dead, death_reason_code, meal_triggered, 
        touch_l, touch_r, pain_l, pain_r, bird_attacking, 
        next_motor_l, next_motor_r,  # <--- Added to the return payload
        eye_l_activation, eye_r_activation, sun_x, sun_y, sun_intensity,inputs

    )
    #return is_dead, death_reason_code, meal_triggered


# =====================================================================
# --- 4. THE ENVIRONMENT WRAPPER (THE FACADE) ---
# =====================================================================
# Numba cannot understand Python classes. This class simply holds the 
# Numpy arrays and passes them down into the C-level function above.
class WormEnvironment:
    def __init__(self, dna, blueprint, curriculum, starting_yolk, env_blueprint, curriculum_tier=0):
        self.blueprint = blueprint
        self.curriculum = curriculum
        self.curriculum_tier = curriculum_tier
        self.env = env_blueprint
        self.dna = np.copy(dna)
        self.activations = np.zeros(self.blueprint.num_neurons, dtype=np.float64)
        #self.weights = np.zeros((self.blueprint.num_neurons, self.blueprint.num_neurons), dtype=np.float64)
        self.weights = np.abs(self.dna[:blueprint.synapse_count]).copy()
        self.inputs = np.zeros(self.blueprint.num_neurons, dtype=np.float64)      
        self.node_traces = np.zeros(self.blueprint.num_neurons, dtype=np.float64)
        self.metabolic_waste = np.zeros(self.blueprint.num_neurons, dtype=np.float64)  
        self.resurrected_domains = np.zeros(self.blueprint.num_neurons, dtype=np.int64)
        self.physio_dna = self.dna[self.blueprint.synapse_count:].copy()
        self.env_params = self.env.env_params
        self.worm_decay = self.physio_dna[IDX_DECAY]
        self.worm_cpg = max(1, int(self.physio_dna[IDX_CPG]))
        self.starting_yolk = starting_yolk
        self.neuron_fatigue = np.zeros(self.blueprint.num_neurons, dtype=np.float64)
        self.synaptic_tags = np.zeros(self.blueprint.num_neurons * self.blueprint.num_neurons, dtype=np.float64)
        self.circadian_phase = np.zeros(1, dtype=np.float64)
        # =================================================================
        # 3. BIOCHEMICAL STATE ARRAYS (Now Localized to Astrocyte Domains!)
        # =================================================================
        nd = self.blueprint.num_domains
        self.max_stomach = blueprint.max_stomach
        
        self.max_astrocyte_gaba = blueprint.max_astrocyte_gaba
        
        self.astrocyte_gaba = np.full(nd, self.max_astrocyte_gaba, dtype=np.float64)# 3. Initialize GABA tanks full
        self.ambient_gaba = np.zeros(nd, dtype=np.float64)# : The "Ambient Fluid" for the Amygdala panic state (Starts EMPTY)
        
        # ---> THE GREAT SPLIT: Neuromodulators are now Domain-Specific

        self.adenosine_pool = np.zeros(nd, dtype=np.float64)
        self.dopamine = np.zeros(nd, dtype=np.float64) # --- TASK 4.2: THE DOPAMINE GLAND ---
        self.serotonin = np.zeros(nd, dtype=np.float64)# --- TASK 4.2: THE SEROTONIN (Raphe Nuclei) GLAND ---
        self.norepinephrine = np.zeros(nd, dtype=np.float64) #  The Norepinephrine (Locus Coeruleu)
        self.acetylcholine = np.ones(nd, dtype=np.float64) # Acetylcholine defaults to 1.0 (Fully awake/learning)
        
        # Endocrine system (Blood/Gut Hormones) remains Global
        self.stomach = np.array([self.starting_yolk], dtype=np.float64)
        self.melatonin = np.zeros(1, dtype=np.float64)
        self.vlpo_state = np.zeros(1, dtype=np.int32)
        self.coma_counter = np.zeros(1, dtype=np.int64)
        
        # ---> NEW: DYNAMIC ANATOMY MASKS FOR NUMBA
        # 1. Dynamically find the Eye Indices from the JSON
        anatomy = blueprint.raw_json.get("anatomy", {}).get("sensory", {})
        self.idx_eye_l = anatomy.get("EYE_L", 0) # Fallback to 0 if not found
        self.idx_eye_r = anatomy.get("EYE_R", 0)

        # 2. Build a binary mask of which domains contain Motor neurons
        #self.motor_domain_mask = np.zeros(nd, dtype=np.int32)
        astro_domains = blueprint.raw_json.get("astrocyte_domains", [])
        
        #for d in range(nd):
        #    domain_nodes = astro_domains[d] if d < len(astro_domains) else []
        #    # If any node in this domain is a motor node, flag the domain as a Motor Domain (1)
        #    if any(node in blueprint.motor_nodes for node in domain_nodes):
        #        self.motor_domain_mask[d] = 1
       
        



        self.worm_health = np.array([100.0], dtype=np.float32)

        # Initialize Celestial Mechanics to prevent AttributeError on spawn/reset
        self.sun_x = 0.0
        self.sun_y = 0.0
        self.sun_intensity = 1.0
        
        self.ambient_temp = 20

        # --- DYNAMIC SPAWN RADIUS ---
        # The Environment now automatically looks up the radius for its own tier
        active_tier = self.curriculum.get_tier(self.curriculum_tier)
        self.spawn_radius = active_tier.spawn_radius
        # =======================================================
        # PREPARE PREDATOR MEMORY ARRAYS
        # =======================================================
        num_b = self.env.num_birds
        self.birds_active = np.zeros(num_b, dtype=np.bool_)
        self.birds_x = np.zeros(num_b, dtype=np.float32)
        self.birds_y = np.zeros(num_b, dtype=np.float32)
        self.birds_vx = np.zeros(num_b, dtype=np.float32)
        self.birds_vy = np.zeros(num_b, dtype=np.float32)
        self.birds_state = np.zeros(num_b, dtype=np.uint32)
        self.birds_timer = np.zeros(num_b, dtype=np.int32)

        # Wake up the birds if the curriculum demands it
        tier = curriculum.get_tier(curriculum_tier)
        if tier.spawn_predators:

            self.birds_active[:] = True
            # Drop them exclusively on the perimeter of the map to prevent spawn-camping
            for b in range(num_b):
                edge = random.randint(0, 3) # 0:Top, 1:Bottom, 2:Left, 3:Right
                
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

        # 1. Unpack Domain constants
        self.num_domains = len(blueprint.astrocyte_domains)
        self.max_vesicle_pool = blueprint.max_vesicle_pool

        
        # 2. Re-initialize chemical tanks using the unpacked local variables
        self.vesicles = np.full(blueprint.num_neurons, self.max_vesicle_pool, dtype=np.float64)

        # --- PHYLOGENETIC NEUROGENESIS MASK ---
        # The curriculum object now handles the logic formerly in TIER_NODES
        allowed_nodes = self.curriculum.get_all_unlocked_nodes_up_to(self.curriculum_tier)
                
        tier_mask_2d = np.zeros((blueprint.num_neurons, blueprint.num_neurons), dtype=np.float64)
        
        # A resurrected node can only form synapses TO and FROM unlocked nodes
        for row in allowed_nodes:
            for col in allowed_nodes:
                tier_mask_2d[row, col] = 1.0
                
        self.flat_tier_mask = tier_mask_2d.flatten()


        self.metabolic_waste = np.zeros(blueprint.num_neurons, dtype=np.float64)
        # Unpack Genetics using the Blueprint instead of BRAIN_GENES
        # We use blueprint.synapse_count because the DNA includes physiological genes at the tail

        # Initialize Biological Arrays (Explicitly typed for Numba stability)
        self.traces = np.zeros(blueprint.num_neurons, dtype=np.float64)
        
        self.neuron_health = np.ones(self.blueprint.num_neurons, dtype=np.float64) 
        self.refractory_timers = np.random.randint(0,5,size=blueprint.num_neurons).astype(np.float64)


        # NEW: Initialize the chemical tanks for every neuron
        self.vesicles = np.full(blueprint.num_neurons, blueprint.max_vesicle_pool, dtype=np.float64)
        
        
   



        # --- NEW: ASTROCYTE DOMAIN MAPPING ---
        self.node_to_domain = np.zeros(blueprint.num_neurons, dtype=np.int32)
        for d, domain in enumerate(self.blueprint.astrocyte_domains):
            for node in domain:
                self.node_to_domain[node] = d

        self.calcium = np.zeros(blueprint.num_neurons, dtype=np.float64)


  


        # Spawn Multiple Entities

        # ⚡ OPTIMIZATION: Instantly kill phylogenetically locked nodes 
        # so the C-compiled engine skips their math from Frame 1.
        allowed_nodes = set(self.curriculum.get_all_unlocked_nodes_up_to(self.curriculum_tier))
            
        for i in range(blueprint.num_neurons):
            if i not in allowed_nodes:
                self.neuron_health[i] = 0.0  # Dead on arrival!

        # --- PHYLOGENETIC NEUROGENESIS MASK ---
        # Create an array of 'False' values
        self.allowed_node_mask = np.zeros(blueprint.num_neurons, dtype=np.bool_)
        
        # Get all allowed nodes from the curriculum object
        allowed_nodes = self.curriculum.get_all_unlocked_nodes_up_to(self.curriculum_tier)
        
        # Set the allowed nodes to 'True' (Vectorized assignment is much faster!)
        self.allowed_node_mask[allowed_nodes] = True

        # ========================================================
        # ---> ADD THIS NEW BLOCK <---
        # Build the dynamic Tier Mask (1.0 if both nodes are unlocked, else 0.0)
        # ========================================================
        tier_mask_2d = np.outer(self.allowed_node_mask, self.allowed_node_mask)
        self.flat_tier_mask = tier_mask_2d.flatten().astype(np.float64)

        # --- PRE-ALLOCATED C-BUFFERS (Zero-Allocation Numba Optimization) ---
        self.signals = np.zeros(blueprint.num_neurons, dtype=np.float64)
        self.raw_activation = np.zeros(blueprint.num_neurons, dtype=np.float64)
        self.resurrected_nodes = np.zeros(blueprint.num_neurons, dtype=np.bool_)
        self.resurrected_domains = np.zeros(blueprint.num_neurons, dtype=np.int32)





        # --- SPATIAL ARRAYS (Upgraded to 2D) ---
        self.spawn_x = np.array([self.env.width / 2.0], dtype=np.float64)
        self.spawn_y = np.array([self.env.height / 2.0], dtype=np.float64)  # <--- NEW
        self.worm_x = self.spawn_x.copy()
        self.worm_y = self.spawn_y.copy()
        self.worm_angle = np.array([0.0], dtype=np.float64)                # <--- NEW
        
        self.last_worm_x = np.array([self.worm_x[0]], dtype=np.float64)
        self.last_worm_y = np.array([self.worm_y[0]], dtype=np.float64)
        self.speed_array = np.zeros(1, dtype=np.float64)

        # ---> THE FIX: Add the resting motor state here <---
        self.motor_l = 0.0
        self.motor_r = 0.0

        # Make sure BOTH foods_x and foods_y are initialized here!
        self.foods_active = np.zeros(self.env.num_foods, dtype=np.bool_)
        self.foods_x = np.random.uniform(50.0, self.env.width - 50.0, self.env.num_foods).astype(np.float64)
        self.foods_y = np.random.uniform(50.0, self.env.height - 50.0, self.env.num_foods).astype(np.float64) # <--- NEW# --- SPATIAL ARRAYS (Upgraded to 2D) ---
        self.foods_active[:] = True
        
        # --- CURRICULUM SPAWN (2D Training Wheels) ---
        if self.spawn_radius:
            for i in range(self.env.num_foods):
                # Pick a random 360-degree angle and a distance within the curriculum radius
                angle = random.uniform(0, 2 * math.pi)
                dist = random.uniform(20.0, self.spawn_radius)
                
                # Spawn food in a circle around the worm's starting position
                self.foods_x[i] = self.worm_x[0] + math.cos(angle) * dist
                self.foods_y[i] = self.worm_y[0] + math.sin(angle) * dist
                
                # Enforce Arena Boundaries
                self.foods_x[i] = max(15.0, min(self.env.width - 15.0, self.foods_x[i]))
                self.foods_y[i] = max(15.0, min(self.env.height - 15.0, self.foods_y[i]))

        # --- HAZARD ARRAYS (Upgraded to 2D) ---
        #self.birds_x = np.array([self.env.width / 2.0] * self.env.num_birds, dtype=np.float64)
        #self.birds_y = np.array([self.env.height / 2.0] * self.env.num_birds, dtype=np.float64) # <-- Add this
        #self.birds_active = np.zeros(self.env.num_birds, dtype=np.bool_)

        # ---> ADD THESE 4 ARRAYS FOR THE FSM <---
        self.birds_vx = np.zeros(self.env.num_birds, dtype=np.float64)
        self.birds_vy = np.zeros(self.env.num_birds, dtype=np.float64)
        self.birds_state = np.zeros(self.env.num_birds, dtype=np.int32)
        self.birds_timer = np.zeros(self.env.num_birds, dtype=np.int32)
        
        # =======================================================
        # ---> PROTO-SOCIAL ECOSYSTEM (NPC BOTS) <---
        # =======================================================
        self.num_bots = 5
        self.bots_active = np.ones(self.num_bots, dtype=np.bool_)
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
        self.neurogenesis_events = List()
        self.neurogenesis_events.append((0, 0, 0)) # Add a dummy tuple to lock the type
        self.neurogenesis_events.clear()           # Empty it out for the simulation

    def step(self, fast_mode=True):
        
     
        previous_hp = self.worm_health[0]
        if self.is_dead: 
            return self.is_dead, self.death_reason, False
            
 
            
        # ====================================================================
        # GENERIC MUSCLE EXERTION CALCULATOR
        # Slices the activations array using all motor node indices from the JSON
        # ====================================================================
        # self.blueprint.motor_nodes contains all the integer IDs of your actuators
        total_muscle_exertion = np.sum(np.abs(self.activations[self.blueprint.motor_nodes]))    
        
        # ====================================================================
        # RUN THE NUMBA ORCHESTRATOR
        # ====================================================================
        (
            self.is_dead, self.death_reason_code, meal_triggered,
            touch_l, touch_r, pain_l, pain_r, bird_attacking, 
            self.motor_l, self.motor_r,
            eye_l_activation, eye_r_activation, self.sun_x, self.sun_y, self.sun_intensity,self.inputs
        ) = fast_physics_step(
            # --- 1. Context & Environment ---
            fast_mode, self.frames_lived, 
            self.birds_active, self.birds_x, self.birds_y,
            self.birds_vx, self.birds_vy, self.birds_state, self.birds_timer, 
            self.bots_active, self.bots_x, self.bots_y, self.bots_vx, self.bots_vy, 
            self.bots_state, self.bots_timer, self.bots_health, self.bots_speed,
            # --- 2. Physical State ---
            self.motor_l, self.motor_r, 
            self.blueprint.motor_l, self.blueprint.motor_r,
            self.worm_x, self.worm_y, self.worm_angle, self.stomach, self.worm_health, self.neuron_health,
            self.foods_x, self.foods_y, self.max_stomach, self.spawn_x, self.spawn_y, self.last_worm_x, self.last_worm_y,
            self.blueprint.head_radius, self.foods_active,
        
            # Food Morphology Arrays
            self.blueprint.food_sensor_nodes,
            self.blueprint.food_sensor_angles,
            self.blueprint.food_sensor_radii,
        
            # Bird Morphology Arrays
            self.blueprint.bird_sensor_nodes,
            self.blueprint.bird_sensor_angles,
            self.blueprint.bird_sensor_radii,
            
            # Bird Morphology Arrays
            self.blueprint.bots_sensor_nodes,
            self.blueprint.bots_sensor_angles,
            self.blueprint.bots_sensor_radii,
            
            # Temperature Sensors 
            self.blueprint.hot_sensor_indices, 
            self.blueprint.cold_sensor_indices,
            
            # --- 3. Brain Dynamic State ---
            self.activations, self.weights, self.inputs, self.calcium, self.vesicles, 
            self.traces, self.node_traces, self.astrocyte_gaba, self.ambient_gaba, self.dopamine, self.serotonin, self.norepinephrine, self.acetylcholine, self.melatonin,
            self.allowed_node_mask, self.resurrected_nodes, self.resurrected_domains, self.coma_counter, 
            self.refractory_timers, self.node_to_domain, self.signals, self.blueprint.node_signs, self.neuron_fatigue, self.synaptic_tags,
            self.neurogenesis_events,
            
            # --- 5. Blueprint Constants ---
            self.blueprint.num_neurons, self.max_astrocyte_gaba, self.blueprint.gaba_recovery_rate, 
            self.blueprint.gaba_atp_tax, self.blueprint.calcium_spike, self.blueprint.calcium_decay, 
            self.blueprint.vesicle_depletion_rate, self.blueprint.vesicle_recovery_rate, 
            self.num_domains, self.blueprint.trace_decay, self.blueprint.decay_rate, 
            self.blueprint.flat_domains, self.blueprint.domain_offsets, self.blueprint.max_vesicle_pool, 
            
            # --- 6. Phylogenetic Masks ---
            self.blueprint.flat_anatomy_mask, self.flat_tier_mask,
            
            # --- 7. Environment Constants ---
            self.env.width, self.env.height, self.env.max_life_frames, self.speed_array, self.sun_intensity,
            
            # --- 8. Engine Parameters ---
            self.physio_dna, self.env_params,  
            # --- NEW: DYNAMIC BIOLOGY MASKS ---
            self.blueprint.protected_nodes_mask, self.blueprint.neuro_domains_mask,
            self.blueprint.idx_hunger_hypothalamus, self.blueprint.idx_amygdala_bla, self.blueprint.idx_amygdala_cea, self.blueprint.idx_sated,
            self.adenosine_pool, self.metabolic_waste, self.blueprint.idx_pain_int,
            self.blueprint.idx_eye_l, self.blueprint.idx_eye_r, self.vlpo_state, self.blueprint.idx_cpg_pacemaker, self.blueprint.idx_stomach_cramp,
            self.blueprint.idx_touch_l,self.blueprint.idx_touch_r,self.blueprint.idx_pain_l,self.blueprint.idx_pain_r,

            self.blueprint.idx_smell_food_l_1,self.blueprint.idx_smell_food_l_2,self.blueprint.idx_smell_food_r_1,self.blueprint.idx_smell_food_r_2,
            self.blueprint.idx_smell_bird_l_1,self.blueprint.idx_smell_bird_r_2,self.blueprint.syncytium_adjacency, self.blueprint.motor_domain_mask,
            
            self.blueprint.coma_threshold,self.blueprint.seizure_threshold,self.blueprint.toxic_threshold,self.blueprint.sleep_threshold, self.worm_cpg, self.blueprint.neuron_type, self.blueprint.distance_buffer, self.blueprint.r_max, 
            self.circadian_phase, self.blueprint.idx_scn, self.blueprint.tactile_sensor_nodes, self.blueprint.tactile_sensor_angles, self.blueprint.tactile_sensor_radii, total_muscle_exertion



        )
        
        # 2. CALCULATE PHYSICAL TRAUMA (The Delta)
        damage_taken = previous_hp - self.worm_health[0]
        # 3. MAP TRAUMA TO THE NERVOUS SYSTEM
        if damage_taken > 0:
            # Scale the pain. A wall scrape (0.5 dmg) is a tiny sting.
            # A bird strike (50.0 dmg) maxes out the receptor at 1.0V!
            pain_signal = min(1.0, damage_taken / 10.0)

            # Map this directly to your central pain/trauma node
            self.inputs[self.blueprint.idx_pain_int] = pain_signal

            # ---> NEW: The Raphe Nuclei Broadcasts a Negative Prediction Error
            self.serotonin[:] += pain_signal
            
            # ---> NEW: The Locus Coeruleus violently floods the brain with Adrenaline
            self.norepinephrine[:] += pain_signal * 2.0  # Spikes twice as hard as Serotonin
            
            # Synthesizing emergency Adrenaline and Serotonin is exhausting!
            self.stomach[0] -= 4.0             
            
        else:
            self.inputs[self.blueprint.idx_pain_int] = 0.0
			# Decay the chemicals. Notice NE decays MUCH slower than Serotonin!
            # The deer stays terrified for a long time after the wolf misses its bite.
            #self.serotonin[0] = max(tonic_serotonin, self.serotonin[0] * 0.95)
            #self.norepinephrine[0] *= 0.99  # Slow decay (lingering paranoia)



        # Feed the dynamically calculated Stereoscopic Vision into the brain!
        # (This is allowed here because simulator.py is standard Python, not Numba C-code)
        self.inputs[self.blueprint.idx_eye_l] = eye_l_activation
        self.inputs[self.blueprint.idx_eye_r] = eye_r_activation
        
        
        
        # Translate the C-Level Death Code back into human-readable strings
        if self.is_dead:
            if self.death_reason_code == 0: self.death_reason = "Immortality Achieved"
            elif self.death_reason_code == 1: self.death_reason = "Paralyzed"
            elif self.death_reason_code == 2: self.death_reason = "Starved"
            elif self.death_reason_code == 3: self.death_reason = "Executed for the sin of sloth"
            elif self.death_reason_code == 4: self.death_reason = "Brain Dead"
            elif self.death_reason_code == 5: self.death_reason = "The mind was strong, but the body was weak"
            else: self.death_reason = "Unknown Matrix Glitch"


        # Reconstruct the neurogenesis event list for the Pygame visualizer
        self.neurogenesis_events.clear()
        if not fast_mode:
            revived = np.where(self.resurrected_nodes)[0]
            for idx in revived:
                self.neurogenesis_events.append((int(idx), int(self.resurrected_domains[idx])))

        # ========================================================
        # ---> THE FIX: LET TIME MOVE FORWARD <---
        # ========================================================
        self.frames_lived += 1

        return self.is_dead, self.death_reason, meal_triggered


========================================
FILE: systems/telemetry.py
========================================

# systems/telemetry.py
import numpy as np
import os

class TelemetryLogger:
    def __init__(self, filename="chem_log.csv"):
        self.filename = filename
        # Initialize file headers if it doesn't exist
        if not os.path.exists(self.filename):
            with open(self.filename, "w") as f:
                f.write("Frame,Domain,Dopamine,Serotonin,Avg_Calcium,Avg_Trace,Health\n")

    def log_chemical_state(self, env, frames_lived, num_domains, blueprint):
        """Called by headless.py or headed.py every N frames, NOT by the simulator"""
        with open(self.filename, "a") as log_file:
            for d in range(num_domains):
                start_idx = blueprint.domain_offsets[d]
                end_idx = blueprint.domain_offsets[d+1] if d+1 < num_domains else blueprint.num_neurons
                domain_nodes = blueprint.flat_domains[start_idx:end_idx]
                
                if len(domain_nodes) > 0:
                    avg_calc = float(np.mean(env.calcium[domain_nodes]))
                    avg_trace = float(np.mean(env.traces[domain_nodes]))
                    avg_health = float(np.mean(env.neuron_health[domain_nodes]))
                    
                    log_file.write(f"{frames_lived},{d},{env.dopamine[d]:.4f},{env.serotonin[d]:.4f},{avg_calc:.4f},{avg_trace:.4f},{avg_health:.4f}\n")


========================================
FILE: systems/state_manager.py
========================================

import pickle
import numpy as np
import os

from core.genetics import generate_dna,randomize_new_tier_nodes
from core.curriculum import Curriculum

CHAMPIONS_DIR = "champions"

def save_and_log_state( generation, best_score, stag_counter, ancestry, node_id, nodes, edges, dna, lineage_total, lineage_count, tier):
    """Saves the DNA, the visual tree, and the full session memory."""
    os.makedirs(CHAMPIONS_DIR, exist_ok=True)
    
    tier_dot_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier}_lineage.dot")
    tier_state_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier}_state.pkl")
    tier_save_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier}_best.npz")
    
    # 1. Update the Graphviz visual tree
    with open(tier_dot_file, "w") as f:
        f.write("digraph EvolutionTree {\n")
        f.write('  node [shape=box, style=filled, fontname="Arial"];\n')
        f.write("\n".join(nodes) + "\n")
        f.write("\n".join(edges) + "\n")
        f.write("}\n")
        
    # 2. Serialize the Memory State (The Context)
    state = {
        'generation': generation,
        'stagnation_counter': stag_counter,
        'ancestry_stack': ancestry,
        'current_node_id': node_id,
        'dot_nodes': nodes,
        'dot_edges': edges,
        'lineage_total': lineage_total, 
        'lineage_count': lineage_count  
    }
    with open(tier_state_file, "wb") as f:
        pickle.dump(state, f)
        
    # 3. Save the DNA (The Physical Brain)
    if dna is not None:
        np.savez(tier_save_file, time=best_score, weights=dna)


def load_or_initialize_state(generate_dna_func, blueprint, curriculum, tier):
    tier_state_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier}_state.pkl")
    tier_save_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier}_best.npz")
    best_score = 0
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
        
        # 2. Load Physical DNA
        data = np.load(tier_save_file)
        best_dna = data['weights']
        
        # --- PHASE 3: LEGACY DNA UPGRADE ---
        if len(best_dna) == 4099:
            print(f"⚠️ Legacy DNA detected in Tier {tier}! Upgrading to Phase 3...")
            best_dna = np.concatenate((best_dna, blueprint.physio_start[3:])) 
        best_score = int(data['time'])
        print(f"Resuming Tier {tier} Session! Gen {generation} | Node: {current_node_id} | Score: {best_score}")
        
    except (FileNotFoundError, KeyError):
        print(f"No previous state found for Tier {tier}.")
        
        # --- PHYLOGENETIC INHERITANCE ---
        if tier > 0:
            prev_save_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier - 1}_best.npz")
            if prev_save_file and os.path.exists(prev_save_file):
                print(f"🧬 Inheriting foundational DNA from Tier {tier - 1} Champion!")
                data = np.load(prev_save_file)
                best_dna = data['weights']
                # Fulfill User Request: Randomize the newly unlocked DNA so it isn't dead
                best_dna = randomize_new_tier_nodes(best_dna, tier, blueprint,curriculum)
                # ---> THE 90% COMPETENCY HURDLE <---
                previous_score = int(data['time'])
                baseline_hurdle = int(previous_score * 0.75)
                print(f"⚖️ Setting Baseline Competency Hurdle to {baseline_hurdle} (90% of {previous_score})")
                best_score = baseline_hurdle
                current_node_id = f"t{tier}_start_0"
                # ---> CRITICAL: SEED THE ANCESTRY STACK <---
                # Pack exactly as the engine expects: (DNA, NodeID, Prev_Avg, Target_Score, Best_Score, Fatigue)
                ancestry_stack = [(best_dna.copy(), current_node_id, 0.0, baseline_hurdle, baseline_hurdle, 0)]
            else:
                raise FileNotFoundError(f"CRITICAL: Cannot start Tier {tier}. No champion found for Tier {tier - 1}!")
        else:
            print("Generating fresh DNA for Tier 0.")
            best_dna = generate_dna(blueprint, curriculum, tier)
            current_node_id = f"t{tier}_start_0"
            ancestry_stack = []
            #best_dna = randomize_new_tier_nodes(best_dna, tier, blueprint, curriculum)

        # Initialize fresh tree for this curriculum stage
        #best_score = 0
        generation = 1
        stagnation_counter = 0
        if best_score == 0:
            dot_nodes = [f'"{current_node_id}" [label="Tier {tier} Start", fillcolor="lightblue"];']
        else:
            dot_nodes = [f'"{current_node_id}" [label="Tier {tier} Start\\nTarget {best_score}", fillcolor="lightblue"];']
        dot_edges = []
        lineage_total = 0.0
        lineage_count = 0
        
        save_and_log_state(generation, best_score, stagnation_counter, ancestry_stack, current_node_id, dot_nodes, dot_edges, best_dna, lineage_total, lineage_count, tier)
        
    return generation, best_score, stagnation_counter, ancestry_stack, current_node_id, dot_nodes, dot_edges, best_dna, lineage_total, lineage_count

