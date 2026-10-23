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
import os
import inspect
import json

from numba import njit
from models.environment import EnvironmentBlueprint
from models.organism import OrganismBlueprint
from core.physics_engine import (
    step_predators,
    calculate_ambient_temp
)
from systems.mmo_protocol import (
    SERVER_IP, SERVER_PORT,
    OP_HANDSHAKE, OP_TICK, OP_ACK, OP_ERROR, OP_DISCONNECT,
    OP_SPECTATOR, OP_GLOBAL_STATE, OP_EGG_LAY, OP_EGG_HATCH, OP_ADOPT_EGG,
    FMT_SERVER_TICK_HDR, SZ_SERVER_TICK_HDR,
    FMT_CLIENT_TICK_HDR, SZ_CLIENT_TICK_HDR,
    FMT_EGG_LAY_HDR, SZ_EGG_LAY_HDR,
    FMT_ADOPT_EGG_HDR, FMT_GLOBAL_STATE_HDR, SZ_GLOBAL_STATE_HDR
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

_step_pred_fn = getattr(step_predators, 'py_func', step_predators)
_PRED_ARG_COUNT = len(inspect.signature(_step_pred_fn).parameters)

if _PRED_ARG_COUNT >= 25:
    @njit(fastmath=True)
    def call_step_predators(
        birds_active, birds_x, birds_y, birds_vx, birds_vy, birds_state, birds_timer,
        worm_x, worm_y, last_worm_x, last_worm_y, healths, active_mask,
        bots_active, bots_x, bots_y, bots_health, bots_speed, bots_state,
        env_width, env_height, p_bird_kill, p_bird_aware, speed_array, sun_intensity
    ):
        return step_predators(
            birds_active, birds_x, birds_y, birds_vx, birds_vy, birds_state, birds_timer,
            worm_x, worm_y, last_worm_x, last_worm_y, healths, active_mask,
            bots_active, bots_x, bots_y, bots_health, bots_speed, bots_state,
            env_width, env_height, p_bird_kill, p_bird_aware, speed_array, sun_intensity
        )
else:
    @njit(fastmath=True)
    def call_step_predators(
        birds_active, birds_x, birds_y, birds_vx, birds_vy, birds_state, birds_timer,
        worm_x, worm_y, last_worm_x, last_worm_y, healths, active_mask,
        bots_active, bots_x, bots_y, bots_health, bots_speed, bots_state,
        env_width, env_height, p_bird_kill, p_bird_aware, speed_array, sun_intensity
    ):
        return step_predators(
            birds_active, birds_x, birds_y, birds_vx, birds_vy, birds_state, birds_timer,
            worm_x, worm_y, last_worm_x, last_worm_y, healths, active_mask,
            env_width, env_height, p_bird_kill, p_bird_aware, speed_array, sun_intensity
        )

@njit(fastmath=True)
def multiplayer_physics_step(
    intent_cache, client_num_motors,
    thruster_l_mask, thruster_r_mask,
    bite_idx_arr, bite_force_arr,
    active_mask, is_asleep_mask, sleep_stage_array,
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

    p_smell_falloff = env_params[0]
    p_eat_dist = env_params[1]
    p_bird_kill = env_params[2]
    p_bird_aware = env_params[3]
    base_temp = env_params[6]
    temp_amplitude = env_params[7]

    ambient_temp = calculate_ambient_temp(sun_intensity, base_temp, temp_amplitude)

    # SUB-FRAME TEMPORAL INTEGRATION: Executes at 60 Hz identical to simulator.py
    for sub in range(frames):
        # 1. Step Autonomous Avian Predators
        _ = call_step_predators(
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
                active_clients_mask, is_asleep_mask, sleep_stage_array,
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
