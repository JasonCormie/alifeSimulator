# server.py
# Authoritative Dual-Channel MMO Physics & Evolution Server (UDP + TCP Port 5555)
# Single Source of Truth for Kinematics, Priority 4 Ecology, Oestrous Cycle,
# Spermathecal Storage, In-Situ Sexual Reproduction, and Egg Incubation.
# All comments strictly use Python # syntax throughout.
import argparse
import errno
import json
import math
import random
import secrets
import select
import socket
import struct
import time
import numpy as np

from numba import njit
from models.environment import EnvironmentBlueprint
from models.organism import OrganismBlueprint
from core.curriculum import Curriculum
from core.genetics import (
    apply_turrigiano_homeostasis,
    crossover_dna,
    mutate_dna,
)
from core.physics_engine import (
    _is_in_burrow,
    _xorshift64_uniform,
    calculate_ambient_temp,
    local_temperature_at,
    step_predators,
)
from systems.mmo_protocol import (
    SERVER_PORT,
    OP_HANDSHAKE, OP_TICK, OP_ACK, OP_ERROR, OP_DISCONNECT,
    OP_SPECTATOR, OP_GLOBAL_STATE, OP_EGG_LAY, OP_EGG_HATCH,
    OP_ADOPT_EGG, OP_REBIRTH, OP_EGG_ACK,
    OESTRUS_DIOESTRUS, OESTRUS_PROESTRUS, OESTRUS_OESTRUS, OESTRUS_METOESTRUS,
    METOESTRUS_ENTRY_PHASE,
    initial_oestrous_phase, compute_oestrous_stage, advance_oestrous_phase,
    TcpFrameBuffer, send_tcp_frame,
    unpack_handshake_tcp, pack_ack_tcp, pack_adopt_egg_tcp,
    CFLAG_ASLEEP, CFLAG_FROZEN, CFLAG_RECEPTIVE, CFLAG_DROP_PEBBLE,
    SFLAG_TOUCH_L, SFLAG_TOUCH_R, SFLAG_PAIN_L, SFLAG_PAIN_R,
    SFLAG_BIRD_ATTACK, SFLAG_MEAL, SFLAG_MATED, SFLAG_TOXIN_CRAMP,
    SFLAG_IN_BURROW, SFLAG_SPERMATHECA,
    PFLAG_ASLEEP, PFLAG_RECEPTIVE, PFLAG_FROZEN, PFLAG_IN_BURROW,
    EGG_ACK_ACCEPTED, EGG_ACK_SEXUAL, EGG_ACK_USED_SPERMATHECA,
    FMT_CLIENT_TICK_HDR, SZ_CLIENT_TICK_HDR,
    FMT_SERVER_TICK_HDR,
    FMT_TICK_FOOD, FMT_TICK_BIRD, FMT_TICK_PEBBLE, FMT_TICK_PEER,
    FMT_EGG_LAY_HDR, SZ_EGG_LAY_HDR,
    FMT_EGG_ACK, FMT_EGG_HATCH,
    FMT_GLOBAL_STATE_HDR, FMT_SPEC_WORM, FMT_SPEC_EGG, FMT_SPEC_OBJ, FMT_SPEC_ARC,
    FMT_REBIRTH_TCP, SZ_REBIRTH_TCP,
    OBJ_THERMAL, OBJ_ROCK, OBJ_PATCH, OBJ_BURROW, OBJ_PEBBLE,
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
SPERMATHECA_DURATION_FRAMES = 1800
MATING_PROXIMITY_PX = 45.0
COURTSHIP_HUDDLE_PX = 32.0
COURTSHIP_MIN_TICKS = 3
WHITTEN_SYNC_PX = 90.0
SIRE_COOLDOWN_TICKS = 10
MATING_ARC_TICKS = 15
MUSCLE_ATP_COST = 0.35


@njit(fastmath=True, nogil=True, cache=True)
def multiplayer_physics_step(
    intent_cache, client_num_motors,
    thruster_l_mask, thruster_r_mask,
    bite_idx_arr, bite_force_arr,
    active_mask, is_asleep_mask, drop_pebble_mask,
    client_brain_atp, client_carried_pebble, pebble_holder,
    client_toxin_timers, client_toxin_active,
    worm_x, worm_y, worm_angle, stomachs, max_stomachs, healths,
    body_temp_arr, v_real_arr, omega_real_arr,
    touch_l_arr, touch_r_arr, pain_l_arr, pain_r_arr,
    bird_attacking_arr, meal_triggered_arr, toxin_cramp_arr, in_burrow_arr,
    foods_x, foods_y, foods_active, foods_meta,
    birds_active, birds_x, birds_y, birds_vx, birds_vy, birds_state, birds_timer,
    dummy_bots_active, dummy_bots_x, dummy_bots_y, dummy_bots_health, dummy_bots_speed, dummy_bots_state,
    last_worm_x, last_worm_y, speed_array,
    env_width, env_height, frames, total_frames, env_params,
    env_objects, rng_state, food_yield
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

    # Track per-client start pose for realized kinematics (cerebellar SPE / PoS_HD / MEC_GRID)
    for w in range(num_clients):
        touch_l_arr[w] = False
        touch_r_arr[w] = False
        pain_l_arr[w] = False
        pain_r_arr[w] = False
        meal_triggered_arr[w] = False
        bird_attacking_arr[w] = False
        toxin_cramp_arr[w] = False
        v_real_arr[w] = 0.0
        omega_real_arr[w] = 0.0
        if active_mask[w] and healths[w] > 0.0:
            # Deduct clamped neural/astrocyte/WM ATP burned inside client brain_step()
            b_atp = client_brain_atp[w]
            if b_atp > 0.0:
                if b_atp > 50.0:
                    b_atp = 50.0
                stomachs[w] = max(0.0, stomachs[w] - b_atp)
            client_brain_atp[w] = 0.0
        else:
            client_brain_atp[w] = 0.0
            # Release pebble held by dead or inactive client
            cp = client_carried_pebble[w]
            if 0 <= cp < 6:
                pebble_holder[cp] = -1
                client_carried_pebble[w] = -1

    # Check if any Priority 4 spatial thermal feature exists
    has_spatial_thermal = False
    for z_i in range(6):
        if env_objects[z_i, 4] > 0.5:
            has_spatial_thermal = True
            break
    if not has_spatial_thermal:
        for r_i in range(6):
            if env_objects[6 + r_i, 4] > 0.5:
                has_spatial_thermal = True
                break
    if not has_spatial_thermal:
        for b_i in range(3):
            if env_objects[16 + b_i, 4] > 0.5:
                has_spatial_thermal = True
                break

    # SUB-FRAME TEMPORAL INTEGRATION: 6 sub-frames at 60 Hz identical to simulator.py
    for sub in range(frames):
        # 1. Step Autonomous Avian Predators (with burrow immunity)
        _ = step_predators(
            birds_active, birds_x, birds_y, birds_vx, birds_vy, birds_state, birds_timer,
            worm_x, worm_y, last_worm_x, last_worm_y, healths, active_mask,
            dummy_bots_active, dummy_bots_x, dummy_bots_y, dummy_bots_health, dummy_bots_speed, dummy_bots_state,
            env_width, env_height, p_bird_kill, p_bird_aware, speed_array, sun_intensity,
            rng_state, env_objects
        )

        # 2. Regenerate depleted patch foods
        for f in range(len(foods_x)):
            if (not foods_active[f]) and foods_meta[f, 2] > 0.0:
                foods_meta[f, 2] -= 1.0
                if foods_meta[f, 2] <= 0.0:
                    p_i = int(foods_meta[f, 4])
                    if 0 <= p_i < 4 and env_objects[12 + p_i, 4] > 0.5:
                        px_c = env_objects[12 + p_i, 0]
                        py_c = env_objects[12 + p_i, 1]
                        pr_c = max(15.0, env_objects[12 + p_i, 2])
                        ang_p = _xorshift64_uniform(rng_state) * (2.0 * math.pi)
                        rad_p = _xorshift64_uniform(rng_state) * pr_c
                        foods_x[f] = max(20.0, min(env_width - 20.0, px_c + math.cos(ang_p) * rad_p))
                        foods_y[f] = max(20.0, min(env_height - 20.0, py_c + math.sin(ang_p) * rad_p))
                    foods_meta[f, 2] = 0.0
                    foods_active[f] = True

        # 3. Step Physical Kinematics & Priority 4 Ecology for Each Organism
        for w in range(num_clients):
            if not active_mask[w] or healths[w] <= 0.0:
                speed_array[w] = 0.0
                in_burrow_arr[w] = False
                continue

            prev_x = worm_x[w]
            prev_y = worm_y[w]
            prev_ang = worm_angle[w]

            # Parasympathetic Healing During Sleep
            if is_asleep_mask[w]:
                if healths[w] < 100.0:
                    healths[w] = min(100.0, healths[w] + (0.05 / frames))
                    stomachs[w] = max(0.0, stomachs[w] - (0.1 / frames))

            # Delayed Enterotoxin Queue (Toxic Mimic Berries -> 15 s delayed visceral CTA)
            for tx_i in range(4):
                if client_toxin_timers[w, tx_i] > 0.0:
                    client_toxin_timers[w, tx_i] -= 1.0
                    if client_toxin_timers[w, tx_i] <= 0.0:
                        client_toxin_timers[w, tx_i] = 0.0
                        client_toxin_active[w] = 45.0
            if client_toxin_active[w] > 0.0:
                client_toxin_active[w] -= 1.0
                toxin_cramp_arr[w] = True
                stomachs[w] = max(0.0, stomachs[w] - ((0.85 * food_yield) / 45.0))
                healths[w] = max(0.0, healths[w] - (12.0 / 45.0))

            # Dynamic Actuator Calculations
            motor_l = 0.0
            motor_r = 0.0
            total_muscle_exertion = 0.0
            n_motors = client_num_motors[w]
            for m in range(n_motors):
                act_val = intent_cache[w, m]
                motor_l += act_val * thruster_l_mask[w, m]
                motor_r += act_val * thruster_r_mask[w, m]
                total_muscle_exertion += act_val

            bite_idx = bite_idx_arr[w]
            bite_pwr = 0.0
            has_bite = (bite_idx >= 0 and bite_idx < n_motors)
            if has_bite:
                bite_pwr = intent_cache[w, bite_idx] * bite_force_arr[w]

            # Pebble Drop Check
            carried_peb = client_carried_pebble[w]
            if 0 <= carried_peb < 6:
                if drop_pebble_mask[w] or is_asleep_mask[w] or (has_bite and bite_pwr < 0.04):
                    env_objects[19 + carried_peb, 0] = max(14.0, min(env_width - 14.0, worm_x[w] + math.cos(worm_angle[w]) * 14.0))
                    env_objects[19 + carried_peb, 1] = max(14.0, min(env_height - 14.0, worm_y[w] + math.sin(worm_angle[w]) * 14.0))
                    pebble_holder[carried_peb] = -1
                    client_carried_pebble[w] = -1
                    carried_peb = -1

            thrust = (motor_l + motor_r) * 1.5
            if carried_peb >= 0:
                thrust *= 0.90  # 10% inertial drag while carrying a stone pebble
            rotation = (motor_l - motor_r) * 0.1
            worm_angle[w] += rotation
            worm_angle[w] = (worm_angle[w] + math.pi) % (2.0 * math.pi) - math.pi

            next_x = worm_x[w] + math.cos(worm_angle[w]) * thrust
            next_y = worm_y[w] + math.sin(worm_angle[w]) * thrust
            speed_array[w] = thrust

            # Boundary Collisions & Blunt-Force Wall Trauma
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

            # Rock Obstacle Sliding Collisions & Head-On Ramming Pain
            rock_hit_pain = False
            for r_i in range(6):
                if env_objects[6 + r_i, 4] > 0.5:
                    rx = env_objects[6 + r_i, 0]
                    ry = env_objects[6 + r_i, 1]
                    obs_r = env_objects[6 + r_i, 2]
                    min_d = obs_r + 8.0
                    dx_r = next_x - rx
                    dy_r = next_y - ry
                    d2_r = (dx_r * dx_r) + (dy_r * dy_r)
                    if d2_r < (min_d * min_d):
                        d_r = math.sqrt(max(1e-6, d2_r))
                        nx_r = dx_r / d_r
                        ny_r = dy_r / d_r
                        next_x = rx + nx_r * min_d
                        next_y = ry + ny_r * min_d
                        if thrust > 1.2:
                            align = -(math.cos(worm_angle[w]) * nx_r + math.sin(worm_angle[w]) * ny_r)
                            if align > 0.55:
                                rock_hit_pain = True
                                if (nx_r * -math.sin(worm_angle[w]) + ny_r * math.cos(worm_angle[w])) >= 0.0:
                                    pain_l_arr[w] = True
                                else:
                                    pain_r_arr[w] = True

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

            # Orientation-aware blunt wall trauma
            wall_hit = False
            if (wall_dx != 0.0 or wall_dy != 0.0) and (motor_l > 0.0 or motor_r > 0.0):
                w_ang = math.atan2(wall_dy, wall_dx)
                rel_w = (w_ang - worm_angle[w] + math.pi) % (2.0 * math.pi) - math.pi
                if abs(rel_w) <= (math.pi / 2.0 + 0.1):
                    if rel_w < -0.1 and motor_l > 0.0:
                        pain_l_arr[w] = True
                        wall_hit = True
                    elif rel_w > 0.1 and motor_r > 0.0:
                        pain_r_arr[w] = True
                        wall_hit = True
                    else:
                        if motor_l > 0.0:
                            pain_l_arr[w] = True
                            wall_hit = True
                        if motor_r > 0.0:
                            pain_r_arr[w] = True
                            wall_hit = True

            worm_x[w] = next_x
            worm_y[w] = next_y

            # Update carried pebble pose & burrow shelter occupancy
            if 0 <= carried_peb < 6:
                env_objects[19 + carried_peb, 0] = worm_x[w] + math.cos(worm_angle[w]) * 12.0
                env_objects[19 + carried_peb, 1] = worm_y[w] + math.sin(worm_angle[w]) * 12.0
            in_b = _is_in_burrow(worm_x[w], worm_y[w], env_objects)
            in_burrow_arr[w] = in_b

            # Realized kinematics accumulation for client cerebellar SPE / PoS_HD / MEC_GRID
            dx_real = worm_x[w] - prev_x
            dy_real = worm_y[w] - prev_y
            d_ang = (worm_angle[w] - prev_ang + math.pi) % (2.0 * math.pi) - math.pi
            v_real_arr[w] += math.sqrt((dx_real * dx_real) + (dy_real * dy_real))
            omega_real_arr[w] += d_ang

            if wall_hit:
                healths[w] = max(0.0, healths[w] - (0.5 / frames))
            elif rock_hit_pain:
                healths[w] = max(0.0, healths[w] - (0.25 / frames))

            # Muscular metabolic drain matching simulator.py (MUSCLE_ATP_COST = 0.35)
            muscle_drain = (total_muscle_exertion * 0.35) / frames
            stomachs[w] = max(0.0, stomachs[w] - (0.01 / frames + muscle_drain))

            # Pebble Tool Use: Nut Cracking or Pickup
            if 0 <= carried_peb < 6:
                px_car = env_objects[19 + carried_peb, 0]
                py_car = env_objects[19 + carried_peb, 1]
                for f in range(len(foods_x)):
                    if foods_active[f] and foods_meta[f, 0] > 1.5:
                        ndx = foods_x[f] - px_car
                        ndy = foods_y[f] - py_car
                        if (ndx * ndx + ndy * ndy) <= 324.0:
                            foods_meta[f, 0] = 0.0
                            foods_meta[f, 3] = 1.75
                            env_objects[25, 5] += 1.0
            elif bite_pwr > 0.12 and (not is_asleep_mask[w]):
                for p_i in range(6):
                    if pebble_holder[p_i] == -1 and env_objects[19 + p_i, 4] > 0.5:
                        pdx = env_objects[19 + p_i, 0] - worm_x[w]
                        pdy = env_objects[19 + p_i, 1] - worm_y[w]
                        p_dist = math.sqrt((pdx * pdx) + (pdy * pdy))
                        if p_dist < p_eat_dist:
                            p_ang = math.atan2(pdy, pdx)
                            p_diff = (p_ang - worm_angle[w] + math.pi) % (2.0 * math.pi) - math.pi
                            if abs(p_diff) < 1.047:
                                pebble_holder[p_i] = w
                                client_carried_pebble[w] = p_i
                                carried_peb = p_i
                                break

            # Food Consumption (Berries, Hard-Shelled Nuts + Rock Anvil, Toxic Mimics)
            for f in range(len(foods_x)):
                if foods_active[f]:
                    dx = foods_x[f] - worm_x[w]
                    dy = foods_y[f] - worm_y[w]
                    dist = math.sqrt((dx * dx) + (dy * dy))
                    if dist < p_eat_dist:
                        food_angle = math.atan2(dy, dx)
                        angle_diff = (food_angle - worm_angle[w] + math.pi) % (2.0 * math.pi) - math.pi
                        if abs(angle_diff) < 1.047:
                            can_eat = (bite_pwr > 0.08) if has_bite else True
                            if can_eat:
                                f_kind = foods_meta[f, 0]
                                f_mult = foods_meta[f, 3]
                                if f_mult <= 0.0:
                                    f_mult = 1.0
                                f_patch = int(foods_meta[f, 4])

                                if f_kind > 1.5:
                                    cracked_anvil = False
                                    foods_x[f] = max(18.0, min(env_width - 18.0, foods_x[f] + math.cos(worm_angle[w]) * 5.0))
                                    foods_y[f] = max(18.0, min(env_height - 18.0, foods_y[f] + math.sin(worm_angle[w]) * 5.0))
                                    for r_i in range(6):
                                        if env_objects[6 + r_i, 4] > 0.5:
                                            anv_r = env_objects[6 + r_i, 2] + 16.0
                                            adx = foods_x[f] - env_objects[6 + r_i, 0]
                                            ady = foods_y[f] - env_objects[6 + r_i, 1]
                                            if (adx * adx + ady * ady) <= (anv_r * anv_r):
                                                foods_meta[f, 0] = 0.0
                                                foods_meta[f, 3] = 1.75
                                                env_objects[25, 5] += 1.0
                                                cracked_anvil = True
                                                break
                                    if not cracked_anvil:
                                        continue
                                    f_kind = 0.0
                                    f_mult = 1.75

                                foods_active[f] = False
                                if 0.5 < f_kind < 1.5:
                                    # Toxic mimic berry: small yield, NO meal/DA burst, delayed cramp queue
                                    stomachs[w] = min(max_stomachs[w], stomachs[w] + (0.15 * food_yield))
                                    for tx_i in range(4):
                                        if client_toxin_timers[w, tx_i] <= 0.0:
                                            client_toxin_timers[w, tx_i] = 900.0
                                            break
                                else:
                                    stomachs[w] = min(max_stomachs[w], stomachs[w] + (food_yield * f_mult))
                                    healths[w] = min(100.0, healths[w] + 10.0)
                                    meal_triggered_arr[w] = True

                                if f_patch >= 0:
                                    regen_f = env_objects[30, 5]
                                    foods_meta[f, 2] = regen_f if regen_f > 0.0 else 750.0
                                else:
                                    foods_x[f] = 50.0 + (_xorshift64_uniform(rng_state) * (env_width - 100.0))
                                    foods_y[f] = 50.0 + (_xorshift64_uniform(rng_state) * (env_height - 100.0))
                                    foods_active[f] = True

            # Local Temperature + Multi-Worm Nocturnal Social Huddling (<= 60 px)
            if has_spatial_thermal:
                b_temp = local_temperature_at(worm_x[w], worm_y[w], ambient_temp, sun_intensity, sun_x, sun_y, env_objects)
            else:
                b_temp = ambient_temp
            if b_temp < 20.0:
                huddle_score = 0.0
                for ow in range(num_clients):
                    if ow != w and active_mask[ow] and healths[ow] > 0.0:
                        hdx = worm_x[w] - worm_x[ow]
                        hdy = worm_y[w] - worm_y[ow]
                        hd2 = (hdx * hdx) + (hdy * hdy)
                        if hd2 < 3600.0:
                            huddle_score += (1.0 - (math.sqrt(hd2) / 60.0))
                if huddle_score > 0.0:
                    b_temp += (20.0 - b_temp) * min(0.85, 0.55 * huddle_score)
            body_temp_arr[w] = b_temp

            if b_temp < 16.0:
                stomachs[w] = max(0.0, stomachs[w] - ((0.12 * (16.0 - b_temp)) / frames))
                if b_temp < 4.0:
                    healths[w] = max(0.0, healths[w] - ((0.15 * (4.0 - b_temp)) / frames))
            elif b_temp > 33.0:
                stomachs[w] = max(0.0, stomachs[w] - ((0.12 * (b_temp - 33.0)) / frames))
                if b_temp > 38.0:
                    healths[w] = max(0.0, healths[w] - ((0.20 * (b_temp - 38.0)) / frames))

            # Avian Attack Proximity (suppressed inside burrows)
            if not in_b:
                for b in range(len(birds_x)):
                    if birds_active[b]:
                        bdx = birds_x[b] - worm_x[w]
                        bdy = birds_y[b] - worm_y[w]
                        if (bdx * bdx + bdy * bdy) < 625.0:
                            bird_attacking_arr[w] = True
                            break

            if stomachs[w] <= 0.0:
                healths[w] = max(0.0, healths[w] - (0.2 / frames))

    # Normalize realized kinematics back to per-frame rates
    inv_f = 1.0 / float(max(1, frames))
    for w in range(num_clients):
        v_real_arr[w] *= inv_f
        omega_real_arr[w] *= inv_f

    return sun_intensity, sun_x, sun_y, ambient_temp


class ServerEgg:
    def __init__(self, egg_id, parent_id, sire_id, is_sexual, generation, x, y, dna):
        self.egg_id = int(egg_id)
        self.parent_id = int(parent_id)
        self.sire_id = int(sire_id)
        self.is_sexual = bool(is_sexual)
        self.generation = int(generation)
        self.x = float(x)
        self.y = float(y)
        self.dna = dna
        self.health = EGG_MAX_HEALTH
        self.timer = EGG_INCUBATION_FRAMES


class MMOServer:
    """
    Importable authoritative dual-channel (UDP + TCP same port) MMO server.
    Supports live Priority 4 ecology, infradian oestrous cycling, spermathecal
    gamete storage, and v12 in-situ sexual reproduction.
    """
    def __init__(
        self,
        host: str = HOST,
        port: int = PORT,
        tier: int = 6,
        seed: int = 839149,
        sex_mode: str = "facultative",
        schema_path: str = "species_org_v12.json",
        env_width: float = 1000.0,
        env_height: float = 800.0,
    ):
        self.host = host
        self.tier = int(tier)
        self.seed = int(seed)
        self.sex_mode = str(sex_mode).lower()
        self.env_width = float(env_width)
        self.env_height = float(env_height)

        self.rng = random.Random(self.seed)
        self.rng_state = np.array([int(self.seed) | 1, (int(self.seed) * 6364136223846793005 + 1) & 0x7FFFFFFFFFFFFFFF | 1], dtype=np.uint64)

        self.default_bp = OrganismBlueprint(schema_path, seed=self.seed)
        self.curriculum = Curriculum(blueprint=self.default_bp, seed=self.seed)
        self.active_tier = self.curriculum.get_tier(self.tier)

        self.max_stomach = float(self.active_tier.max_stomach if getattr(self.active_tier, 'max_stomach', None) is not None else self.default_bp.max_stomach)
        self.food_yield = float(self.active_tier.food_yield if getattr(self.active_tier, 'food_yield', None) is not None else 500.0)
        self.egg_cost = float(self.active_tier.egg_cost if getattr(self.active_tier, 'egg_cost', None) is not None else (0.35 * self.max_stomach))
        self.connectome_ratio_u = float(getattr(self.active_tier, 'connectome_ratio_u', 1.0))
        self.radius_ratio_r = float(getattr(self.active_tier, 'radius_ratio_r', 1.0))

        self.wind_strength = float(getattr(self.active_tier, 'wind_strength', 0.0))
        w_ang = self.rng.uniform(0.0, 2.0 * math.pi)
        self.wind_x = math.cos(w_ang) * self.wind_strength
        self.wind_y = math.sin(w_ang) * self.wind_strength

        # Pre-allocated physics buffers
        self.intent_cache = np.zeros((MAX_CLIENTS, MAX_MOTORS_PER_CLIENT), dtype=np.float64)
        self.client_num_motors = np.zeros(MAX_CLIENTS, dtype=np.int32)
        self.thruster_l_mask = np.zeros((MAX_CLIENTS, MAX_MOTORS_PER_CLIENT), dtype=np.float64)
        self.thruster_r_mask = np.zeros((MAX_CLIENTS, MAX_MOTORS_PER_CLIENT), dtype=np.float64)
        self.bite_idx_arr = np.full(MAX_CLIENTS, -1, dtype=np.int32)
        self.bite_force_arr = np.zeros(MAX_CLIENTS, dtype=np.float64)
        self.client_max_stomachs = np.full(MAX_CLIENTS, self.max_stomach, dtype=np.float64)

        self.active_clients_mask = np.zeros(MAX_CLIENTS, dtype=np.bool_)
        self.is_asleep_mask = np.zeros(MAX_CLIENTS, dtype=np.bool_)
        self.is_frozen_mask = np.zeros(MAX_CLIENTS, dtype=np.bool_)
        self.is_receptive_mask = np.zeros(MAX_CLIENTS, dtype=np.bool_)
        self.drop_pebble_mask = np.zeros(MAX_CLIENTS, dtype=np.bool_)
        self.sleep_stage_array = np.zeros(MAX_CLIENTS, dtype=np.int32)

        self.client_brain_atp = np.zeros(MAX_CLIENTS, dtype=np.float64)
        self.client_carried_pebble = np.full(MAX_CLIENTS, -1, dtype=np.int32)
        self.pebble_holder = np.full(6, -1, dtype=np.int32)
        self.client_toxin_timers = np.zeros((MAX_CLIENTS, 4), dtype=np.float64)
        self.client_toxin_active = np.zeros(MAX_CLIENTS, dtype=np.float64)

        self.server_worm_x = np.full(MAX_CLIENTS, env_width * 0.5, dtype=np.float64)
        self.server_worm_y = np.full(MAX_CLIENTS, env_height * 0.5, dtype=np.float64)
        self.server_last_worm_x = self.server_worm_x.copy()
        self.server_last_worm_y = self.server_worm_y.copy()
        self.server_stomachs = np.full(MAX_CLIENTS, self.max_stomach, dtype=np.float64)
        self.server_healths = np.full(MAX_CLIENTS, 100.0, dtype=np.float32)
        self.server_worm_angle = np.zeros(MAX_CLIENTS, dtype=np.float64)
        self.server_speed_array = np.zeros(MAX_CLIENTS, dtype=np.float64)
        self.body_temp_arr = np.full(MAX_CLIENTS, 20.0, dtype=np.float64)
        self.v_real_arr = np.zeros(MAX_CLIENTS, dtype=np.float64)
        self.omega_real_arr = np.zeros(MAX_CLIENTS, dtype=np.float64)

        self.touch_l_arr = np.zeros(MAX_CLIENTS, dtype=np.bool_)
        self.touch_r_arr = np.zeros(MAX_CLIENTS, dtype=np.bool_)
        self.pain_l_arr = np.zeros(MAX_CLIENTS, dtype=np.bool_)
        self.pain_r_arr = np.zeros(MAX_CLIENTS, dtype=np.bool_)
        self.bird_attacking_arr = np.zeros(MAX_CLIENTS, dtype=np.bool_)
        self.meal_triggered_arr = np.zeros(MAX_CLIENTS, dtype=np.bool_)
        self.toxin_cramp_arr = np.zeros(MAX_CLIENTS, dtype=np.bool_)
        self.in_burrow_arr = np.zeros(MAX_CLIENTS, dtype=np.bool_)
        self.mated_event_arr = np.zeros(MAX_CLIENTS, dtype=np.bool_)

        # Neuroendocrine oestrous cycle & reproduction registries
        self.oestrous_phase = np.array([initial_oestrous_phase(i) for i in range(MAX_CLIENTS)], dtype=np.float64)
        self.oestrous_stage = np.array([compute_oestrous_stage(p) for p in self.oestrous_phase], dtype=np.int32)
        self.client_germline = {}
        self.client_blueprints = {}
        self.client_directory = {}
        self.spermatheca = {}
        self.sire_cooldown = np.zeros(MAX_CLIENTS, dtype=np.int32)
        self.egg_cooldown_frames = np.zeros(MAX_CLIENTS, dtype=np.int32)
        self.huddle_ticks = np.zeros((MAX_CLIENTS, MAX_CLIENTS), dtype=np.int32)
        self.last_clutch_seq = np.zeros(MAX_CLIENTS, dtype=np.int32)
        self.mating_arcs = []  # list of [x1, y1, x2, y2, ttl_ticks]

        self.spectator_directory = set()
        self.eggs = {}
        self.hatched_pool = []
        self.next_egg_id = 1
        self.sexual_eggs_created = 0
        self.clonal_eggs_created = 0

        # Environment & Priority 4 Enriched Arena
        self.env_blueprint = EnvironmentBlueprint(width=self.env_width, height=self.env_height)
        self.env_params = self.env_blueprint.env_params.astype(np.float64)
        self.num_foods = 25
        self.foods_x = np.array([self.rng.uniform(50.0, self.env_width - 50.0) for _ in range(self.num_foods)], dtype=np.float64)
        self.foods_y = np.array([self.rng.uniform(50.0, self.env_height - 50.0) for _ in range(self.num_foods)], dtype=np.float64)
        self.foods_active = np.ones(self.num_foods, dtype=np.bool_)
        self.foods_meta = np.zeros((self.num_foods, 5), dtype=np.float64)
        self.env_objects = np.zeros((32, 6), dtype=np.float64)
        self._init_enriched_arena()

        self.num_birds = max(0, int(getattr(self.active_tier, 'num_birds', 3)))
        n_b_alloc = max(1, self.num_birds)
        self.birds_active = np.zeros(n_b_alloc, dtype=np.bool_)
        if self.num_birds > 0 and getattr(self.active_tier, 'spawn_predators', True):
            self.birds_active[:self.num_birds] = True
        self.birds_x = np.array([self.rng.uniform(100.0, self.env_width - 100.0) for _ in range(n_b_alloc)], dtype=np.float32)
        self.birds_y = np.array([self.rng.uniform(100.0, self.env_height - 100.0) for _ in range(n_b_alloc)], dtype=np.float32)
        self.birds_vx = np.zeros(n_b_alloc, dtype=np.float32)
        self.birds_vy = np.zeros(n_b_alloc, dtype=np.float32)
        self.birds_state = np.zeros(n_b_alloc, dtype=np.uint32)
        self.birds_timer = np.zeros(n_b_alloc, dtype=np.int32)

        self.dummy_bots_active = np.zeros(1, dtype=np.bool_)
        self.dummy_bots_x = np.zeros(1, dtype=np.float64)
        self.dummy_bots_y = np.zeros(1, dtype=np.float64)
        self.dummy_bots_health = np.full(1, 100.0, dtype=np.float64)
        self.dummy_bots_speed = np.zeros(1, dtype=np.float64)
        self.dummy_bots_state = np.zeros(1, dtype=np.int32)

        # World telemetry
        self.sun_intensity = 1.0
        self.sun_x = self.env_width * 0.5
        self.sun_y = self.env_height * 0.5
        self.ambient_temp = 20.0
        self.total_frames = 0
        self.tick_count = 0

        # TCP Connection Tracking
        self.tcp_conns = {}  # sock -> {'buf': TcpFrameBuffer, 'client_id': int|None}

        # Bind Dual UDP + TCP on the exact same port
        self.udp_sock, self.tcp_sock, self.port = self._bind_dual_sockets(host, int(port))

    def _bind_dual_sockets(self, host, port):
        attempts = 10 if port == 0 else 1
        last_err = None
        for _ in range(attempts):
            udp_s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            tcp_s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                udp_s.bind((host, port))
                assigned_port = udp_s.getsockname()[1]
                tcp_s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                tcp_s.bind((host, assigned_port))
                tcp_s.listen(32)
                udp_s.setblocking(False)
                tcp_s.setblocking(False)
                return udp_s, tcp_s, assigned_port
            except OSError as e:
                last_err = e
                udp_s.close()
                tcp_s.close()
                if e.errno != errno.EADDRINUSE or port != 0:
                    raise
        raise last_err

    def _init_enriched_arena(self):
        """Deterministically populates Priority 4 arena matching WormEnvironment._init_enriched_arena."""
        eo = self.env_objects
        fm = self.foods_meta
        eo.fill(0.0)
        eo[25, 0] = -1.0
        eo[25, 3] = 20.0
        eo[30, 5] = 750.0
        fm.fill(0.0)
        fm[:, 3] = 1.0
        fm[:, 4] = -1.0

        t = self.active_tier
        n_therm = min(6, int(getattr(t, "num_thermal_zones", 0)))
        n_rocks = min(6, int(getattr(t, "num_rocks", 0)))
        n_patches = min(4, int(getattr(t, "num_food_patches", 0)))
        n_burrows = min(3, int(getattr(t, "num_burrows", 0)))
        n_pebbles = min(6, int(getattr(t, "num_pebbles", 0)))
        tox_frac = float(getattr(t, "toxic_food_fraction", 0.0))
        nut_frac = float(getattr(t, "hard_nut_fraction", 0.0))

        eo[30, 0] = float(n_therm)
        eo[30, 1] = float(n_rocks)
        eo[30, 2] = float(n_patches)
        eo[30, 3] = float(n_burrows)
        eo[30, 4] = float(n_pebbles)

        w, h = self.env_width, self.env_height
        sx, sy = w * 0.5, h * 0.5
        rad_bound = min(w, h) * 0.44

        def _u(lo, hi):
            return self.rng.uniform(lo, hi)

        def _sample_pt(min_spawn=75.0, min_wall=55.0, avoid=None, min_sep=65.0):
            best_pt = None
            best_clear = -1e9
            for _ in range(60):
                ang = _u(0.0, 2.0 * math.pi)
                r = _u(min_spawn, max(min_spawn + 10.0, rad_bound))
                px = max(min_wall, min(w - min_wall, sx + math.cos(ang) * r))
                py = max(min_wall, min(h - min_wall, sy + math.sin(ang) * r))
                if math.hypot(px - sx, py - sy) < min_spawn:
                    continue
                if not avoid:
                    return px, py
                min_c = min(math.hypot(px - ax, py - ay) - (sep + min_sep) for ax, ay, sep in avoid)
                if min_c >= 0.0:
                    return px, py
                if min_c > best_clear:
                    best_clear = min_c
                    best_pt = (px, py)
            return best_pt if best_pt is not None else (max(min_wall, min(w - min_wall, sx + min_spawn + 10.0)), sy)

        # 1. Strictly non-overlapping thermal zones (rows 0..5)
        placed_thermals = []
        for z_i in range(n_therm):
            zr = _u(95.0, 125.0)
            if z_i == 2 and n_therm >= 3:
                delta_c = 18.0
            elif z_i % 2 == 0:
                delta_c = 14.0
            else:
                delta_c = -14.0
            therm_wall = max(70.0, zr + 12.0)
            therm_sep = 16.0
            zx = zy = None
            for _ in range(120):
                ang = _u(0.0, 2.0 * math.pi)
                r_try = _u(80.0, max(90.0, rad_bound))
                px = max(therm_wall, min(w - therm_wall, sx + math.cos(ang) * r_try))
                py = max(therm_wall, min(h - therm_wall, sy + math.sin(ang) * r_try))
                if math.hypot(px - sx, py - sy) < 80.0:
                    continue
                if all(math.hypot(px - ax, py - ay) >= (zr + ar + therm_sep) for ax, ay, ar in placed_thermals):
                    zx, zy = px, py
                    break
            if zx is None:
                best_cand = None
                best_clear = -1e9
                x_lo = min(therm_wall, w * 0.5)
                x_hi = max(x_lo, w - therm_wall)
                y_lo = min(therm_wall, h * 0.5)
                y_hi = max(y_lo, h - therm_wall)
                for _ in range(160):
                    px = _u(x_lo, x_hi) if x_hi > x_lo else x_lo
                    py = _u(y_lo, y_hi) if y_hi > y_lo else y_lo
                    if not placed_thermals:
                        zx, zy = px, py
                        break
                    mc = min(math.hypot(px - ax, py - ay) - (zr + ar) for ax, ay, ar in placed_thermals)
                    if mc >= therm_sep:
                        zx, zy = px, py
                        break
                    if mc > best_clear:
                        best_clear = mc
                        best_cand = (px, py)
                if zx is None and best_cand is not None:
                    zx, zy = best_cand
                    zr = min(zr, max(20.0, min(math.hypot(zx - ax, zy - ay) - ar - 4.0 for ax, ay, ar in placed_thermals)))
                elif zx is None:
                    zx, zy = x_lo, y_lo
            eo[z_i] = (zx, zy, zr, delta_c, 1.0, 0.0)
            placed_thermals.append((zx, zy, zr))

        placed_rocks = []
        for r_i in range(n_rocks):
            rx, ry = _sample_pt(min_spawn=75.0, min_wall=55.0, avoid=placed_rocks, min_sep=55.0)
            rr = _u(18.0, 26.0)
            eo[6 + r_i] = (rx, ry, rr, rr * 0.90, 1.0, 0.0)
            placed_rocks.append((rx, ry, rr))

        placed_patches = []
        for p_i in range(n_patches):
            px, py = _sample_pt(min_spawn=65.0, min_wall=75.0, avoid=placed_rocks, min_sep=45.0)
            pr = _u(52.0, 65.0)
            eo[12 + p_i] = (px, py, pr, 0.0, 1.0, 0.0)
            placed_patches.append((px, py, pr))

        burrow_avoid = placed_rocks + placed_patches
        for b_i in range(n_burrows):
            bx, by = _sample_pt(min_spawn=70.0, min_wall=65.0, avoid=burrow_avoid, min_sep=45.0)
            eo[16 + b_i] = (bx, by, 28.0, 0.0, 1.0, 0.0)

        for peb_i in range(n_pebbles):
            px, py = _sample_pt(min_spawn=45.0, min_wall=45.0, avoid=placed_rocks, min_sep=22.0)
            eo[19 + peb_i] = (px, py, 4.5, 0.0, 1.0, 0.0)

        if n_patches > 0:
            for f in range(self.num_foods):
                p_idx = f % n_patches
                px_c, py_c, pr_c = placed_patches[p_idx]
                ang = _u(0.0, 2.0 * math.pi)
                rr_f = _u(8.0, pr_c)
                self.foods_x[f] = max(20.0, min(w - 20.0, px_c + math.cos(ang) * rr_f))
                self.foods_y[f] = max(20.0, min(h - 20.0, py_c + math.sin(ang) * rr_f))
                fm[f, 4] = float(p_idx)

        if tox_frac > 0.0:
            tox_morph = 1 if self.rng.randint(0, 1) == 0 else 2
            safe_morph = 2 if tox_morph == 1 else 1
            eo[25, 1] = float(tox_morph)
            n_tox = max(1, int(round(self.num_foods * tox_frac)))
            n_nut = int(round(self.num_foods * nut_frac)) if nut_frac > 0.0 else 0
            for f in range(self.num_foods):
                if f < n_tox:
                    fm[f, 0] = 1.0
                    fm[f, 1] = float(tox_morph)
                    fm[f, 3] = 0.15
                elif f < (n_tox + n_nut):
                    fm[f, 0] = 2.0
                    fm[f, 1] = float(safe_morph)
                    fm[f, 3] = 1.75
                else:
                    fm[f, 0] = 0.0
                    fm[f, 1] = float(safe_morph)
                    fm[f, 3] = 1.0
        elif nut_frac > 0.0:
            n_nut = max(1, int(round(self.num_foods * nut_frac)))
            for f in range(n_nut):
                fm[f, 0] = 2.0
                fm[f, 3] = 1.75

    def _get_maturation_age(self, wid: int) -> int:
        bp = self.client_blueprints.get(wid, self.default_bp)
        dna = self.client_germline.get(wid)
        if dna is not None and len(dna) >= bp.synapse_count + 20:
            return int(dna[bp.synapse_count + 18] + dna[bp.synapse_count + 19])
        return int(bp.physio_start[18] + bp.physio_start[19])

    def _configure_client_motors(self, client_id: int, bp: OrganismBlueprint):
        n_m = len(bp.motor_nodes)
        self.client_num_motors[client_id] = n_m
        self.thruster_l_mask[client_id].fill(0.0)
        self.thruster_r_mask[client_id].fill(0.0)
        self.bite_idx_arr[client_id] = bp.bite_motor_idx
        self.bite_force_arr[client_id] = bp.bite_force
        act_list = list(bp.actuator_nodes)
        for m_idx, node_id in enumerate(bp.motor_nodes):
            f_val = bp.actuator_forces[act_list.index(node_id)] if node_id in act_list else 1.5
            if node_id in bp.motor_l:
                self.thruster_l_mask[client_id, m_idx] = f_val
            elif node_id in bp.motor_r:
                self.thruster_r_mask[client_id, m_idx] = f_val

    def _reset_client_vitals(self, wid: int, x: float, y: float, phase: float, generation: int = 0):
        self.server_healths[wid] = 100.0
        self.server_stomachs[wid] = self.client_max_stomachs[wid]
        self.server_worm_x[wid] = float(x)
        self.server_worm_y[wid] = float(y)
        self.server_last_worm_x[wid] = float(x)
        self.server_last_worm_y[wid] = float(y)
        self.server_speed_array[wid] = 0.0
        self.active_clients_mask[wid] = True
        self.is_asleep_mask[wid] = False
        self.is_frozen_mask[wid] = False
        self.is_receptive_mask[wid] = False
        self.drop_pebble_mask[wid] = False
        self.sleep_stage_array[wid] = 0
        self.intent_cache[wid].fill(0.0)
        self.client_brain_atp[wid] = 0.0
        self.client_toxin_timers[wid].fill(0.0)
        self.client_toxin_active[wid] = 0.0
        cp = self.client_carried_pebble[wid]
        if 0 <= cp < 6:
            self.pebble_holder[cp] = -1
        self.client_carried_pebble[wid] = -1
        self.oestrous_phase[wid] = float(phase) % (2.0 * math.pi)
        self.oestrous_stage[wid] = compute_oestrous_stage(self.oestrous_phase[wid])
        self.spermatheca.pop(wid, None)
        self.sire_cooldown[wid] = 0
        self.egg_cooldown_frames[wid] = 0
        self.huddle_ticks[wid, :] = 0
        self.huddle_ticks[:, wid] = 0
        if wid in self.client_directory:
            self.client_directory[wid]['frames_lived'] = 0
            self.client_directory[wid]['generation'] = int(generation)

    def _handle_tcp_handshake(self, conn: socket.socket, payload: bytes, now: float):
        client_id, _client_tier, schema_str, germline_dna = unpack_handshake_tcp(payload)
        if client_id < 0 or client_id >= MAX_CLIENTS:
            send_tcp_frame(conn, OP_ERROR, struct.pack('<B', 1))
            return

        schema_dict = json.loads(schema_str)
        bp = OrganismBlueprint(schema_dict, seed=self.seed)
        self.client_blueprints[client_id] = bp
        self._configure_client_motors(client_id, bp)

        expected_len = bp.dna_length
        if len(germline_dna) < expected_len and len(germline_dna) >= bp.synapse_count:
            pad_start = len(germline_dna) - bp.synapse_count
            germline_dna = np.concatenate((germline_dna, bp.physio_start[pad_start:].copy()))
        self.client_germline[client_id] = np.asarray(germline_dna, dtype=np.float64).copy()

        token = self.client_directory[client_id]['token'] if client_id in self.client_directory else secrets.randbits(32)
        self.client_directory[client_id] = {
            'udp_addr': None,
            'tcp_conn': conn,
            'token': token,
            'last_tick': now,
            'ticks_received': 0,
            'frames_lived': 0,
            'eggs_laid': 0,
            'generation': 0,
        }
        self.tcp_conns[conn]['client_id'] = client_id

        adopted = self.hatched_pool.pop(0) if self.hatched_pool else None
        if adopted is not None:
            self.client_germline[client_id] = adopted.dna.copy()
            init_ph = initial_oestrous_phase(client_id, jitter=self.rng.uniform(0.0, 0.5))
            self._reset_client_vitals(client_id, adopted.x, adopted.y, init_ph, generation=adopted.generation)
            pkt = pack_adopt_egg_tcp(
                client_id, token, adopted.x, adopted.y,
                adopted.egg_id, adopted.parent_id, adopted.sire_id, adopted.is_sexual,
                self.env_width, self.env_height, self.max_stomach, self.food_yield, self.egg_cost,
                self.connectome_ratio_u, self.radius_ratio_r, init_ph, self.env_objects, adopted.dna
            )
            send_tcp_frame(conn, OP_ADOPT_EGG, pkt)
        else:
            sx = self.rng.uniform(100.0, self.env_width - 100.0)
            sy = self.rng.uniform(100.0, self.env_height - 100.0)
            init_ph = initial_oestrous_phase(client_id)
            self._reset_client_vitals(client_id, sx, sy, init_ph, generation=0)
            pkt = pack_ack_tcp(
                client_id, token,
                self.env_width, self.env_height, self.max_stomach, self.food_yield, self.egg_cost,
                self.connectome_ratio_u, self.radius_ratio_r, sx, sy, init_ph, self.env_objects
            )
            send_tcp_frame(conn, OP_ACK, pkt)

    def _handle_tcp_rebirth(self, conn: socket.socket, payload: bytes):
        if len(payload) < SZ_REBIRTH_TCP:
            return
        wid, incoming_token = struct.unpack(FMT_REBIRTH_TCP, payload[:SZ_REBIRTH_TCP])
        info = self.client_directory.get(wid)
        if info is None or info['token'] != incoming_token:
            send_tcp_frame(conn, OP_ERROR, struct.pack('<B', 2))
            return

        adopted = self.hatched_pool.pop(0) if self.hatched_pool else None
        if adopted is not None:
            self.client_germline[wid] = adopted.dna.copy()
            init_ph = initial_oestrous_phase(wid, jitter=self.rng.uniform(0.0, 0.5))
            self._reset_client_vitals(wid, adopted.x, adopted.y, init_ph, generation=adopted.generation)
            pkt = pack_adopt_egg_tcp(
                wid, incoming_token, adopted.x, adopted.y,
                adopted.egg_id, adopted.parent_id, adopted.sire_id, adopted.is_sexual,
                self.env_width, self.env_height, self.max_stomach, self.food_yield, self.egg_cost,
                self.connectome_ratio_u, self.radius_ratio_r, init_ph, self.env_objects, adopted.dna
            )
            send_tcp_frame(conn, OP_ADOPT_EGG, pkt)
        else:
            sx = self.rng.uniform(100.0, self.env_width - 100.0)
            sy = self.rng.uniform(100.0, self.env_height - 100.0)
            init_ph = initial_oestrous_phase(wid)
            self._reset_client_vitals(wid, sx, sy, init_ph, generation=0)
            pkt = pack_ack_tcp(
                wid, incoming_token,
                self.env_width, self.env_height, self.max_stomach, self.food_yield, self.egg_cost,
                self.connectome_ratio_u, self.radius_ratio_r, sx, sy, init_ph, self.env_objects
            )
            send_tcp_frame(conn, OP_ACK, pkt)

    def _is_adult(self, wid: int) -> bool:
        info = self.client_directory.get(wid)
        if info is None:
            return False
        return info['frames_lived'] >= self._get_maturation_age(wid)

    def _handle_egg_lay_udp(self, wid: int, incoming_token: int, clutch_seq: int, egg_x: float, egg_y: float, addr):
        info = self.client_directory.get(wid)
        if info is None or info['token'] != incoming_token:
            return
        if clutch_seq <= self.last_clutch_seq[wid]:
            return

        def _reply(accepted: bool, egg_id: int = 0, sire_id: int = -1, is_sexual: bool = False, used_sperm: bool = False):
            flags = 0
            if accepted:
                flags |= EGG_ACK_ACCEPTED
            if is_sexual:
                flags |= EGG_ACK_SEXUAL
            if used_sperm:
                flags |= EGG_ACK_USED_SPERMATHECA
            self.udp_sock.sendto(
                struct.pack(FMT_EGG_ACK, OP_EGG_ACK, wid, clutch_seq, egg_id, sire_id, flags),
                addr
            )

        # Gate 1: Alive, adult, awake, cooldown expired, fertile OESTRUS stage, sufficient ATP
        if (
            (not self.active_clients_mask[wid])
            or self.server_healths[wid] <= 0.0
            or self.is_asleep_mask[wid]
            or (not self._is_adult(wid))
            or self.egg_cooldown_frames[wid] > 0
            or self.oestrous_stage[wid] != OESTRUS_OESTRUS
            or self.server_stomachs[wid] < self.egg_cost
        ):
            _reply(False)
            return

        # Gate 2: Determine fertilization partner (1: proximity live sire, 2: spermatheca, 3: solo facultative)
        sire_id = -1
        sire_dna = None
        is_sexual = False
        used_sperm = False
        best_score = (99, 1e9)  # (priority: 0=oestrus+receptive, 1=oestrus, 2=proestrus, dist)

        mx, my = float(self.server_worm_x[wid]), float(self.server_worm_y[wid])
        living_active = [ow for ow in self.client_directory if ow != wid and self.active_clients_mask[ow] and self.server_healths[ow] > 0.0]

        for ow in living_active:
            if self.is_asleep_mask[ow] or (not self._is_adult(ow)) or self.sire_cooldown[ow] > 0:
                continue
            ost = self.oestrous_stage[ow]
            if ost not in (OESTRUS_PROESTRUS, OESTRUS_OESTRUS):
                continue
            dist = math.hypot(self.server_worm_x[ow] - mx, self.server_worm_y[ow] - my)
            if dist <= MATING_PROXIMITY_PX:
                if ost == OESTRUS_OESTRUS and self.is_receptive_mask[ow]:
                    prio = 0
                elif ost == OESTRUS_OESTRUS:
                    prio = 1
                else:
                    prio = 2
                cand_score = (prio, dist)
                if cand_score < best_score:
                    best_score = cand_score
                    sire_id = ow

        if sire_id >= 0:
            is_sexual = True
            sire_dna = self.client_germline[sire_id]
        else:
            sperm = self.spermatheca.get(wid)
            if sperm is not None and sperm['expires_frame'] >= self.total_frames:
                is_sexual = True
                used_sperm = True
                sire_id = sperm['sire_id']
                sire_dna = sperm['dna']
            elif self.sex_mode == "facultative" and len(living_active) == 0:
                is_sexual = False
            else:
                # Reject unfertilized clutch in multi-organism or obligate worlds
                _reply(False)
                return

        # Recombine immutable germlines (Weismann Barrier)
        bp = self.client_blueprints.get(wid, self.default_bp)
        mother_dna = self.client_germline[wid]
        if is_sexual:
            zygote = crossover_dna(
                mother_dna, sire_dna, bp, self.curriculum, self.tier,
                mode="domain_block", polygenic_blend=0.10
            )
            zygote = apply_turrigiano_homeostasis(zygote, bp, self.curriculum, self.tier)
            zygote = mutate_dna(zygote, bp, self.curriculum, self.tier, scale="standard")
            self.sexual_eggs_created += 1
            self.mated_event_arr[wid] = True
            if not used_sperm and sire_id in self.client_directory:
                sire_cost = 0.10 * self.egg_cost
                if self.server_stomachs[sire_id] > 0.25 * self.client_max_stomachs[sire_id]:
                    self.server_stomachs[sire_id] = max(0.0, self.server_stomachs[sire_id] - sire_cost)
                self.sire_cooldown[sire_id] = SIRE_COOLDOWN_TICKS
                self.mated_event_arr[sire_id] = True
                self.mating_arcs.append([mx, my, float(self.server_worm_x[sire_id]), float(self.server_worm_y[sire_id]), MATING_ARC_TICKS])
            else:
                self.spermatheca.pop(wid, None)
        else:
            zygote = mutate_dna(mother_dna, bp, self.curriculum, self.tier, scale="standard")
            self.clonal_eggs_created += 1

        # Deduct maternal ATP, engage post-ovulatory METOESTRUS luteal refractory
        self.server_stomachs[wid] = max(0.0, self.server_stomachs[wid] - self.egg_cost)
        self.egg_cooldown_frames[wid] = 250
        self.oestrous_phase[wid] = METOESTRUS_ENTRY_PHASE
        self.oestrous_stage[wid] = OESTRUS_METOESTRUS
        self.is_receptive_mask[wid] = False
        self.last_clutch_seq[wid] = clutch_seq

        egg_id = self.next_egg_id
        self.next_egg_id += 1
        spawn_ex = max(12.0, min(self.env_width - 12.0, float(mx)))
        spawn_ey = max(12.0, min(self.env_height - 12.0, float(my)))
        self.eggs[egg_id] = ServerEgg(
            egg_id, wid, sire_id, is_sexual, info['generation'] + 1, spawn_ex, spawn_ey, zygote
        )
        info['eggs_laid'] += 1
        _reply(True, egg_id=egg_id, sire_id=sire_id, is_sexual=is_sexual, used_sperm=used_sperm)

    def _cleanup_client(self, wid: int):
        info = self.client_directory.pop(wid, None)
        if info is not None and info.get('tcp_conn') in self.tcp_conns:
            conn = info['tcp_conn']
            self.tcp_conns.pop(conn, None)
            try:
                conn.close()
            except OSError:
                pass
        self.active_clients_mask[wid] = False
        self.is_asleep_mask[wid] = False
        self.is_frozen_mask[wid] = False
        self.is_receptive_mask[wid] = False
        self.intent_cache[wid].fill(0.0)
        cp = self.client_carried_pebble[wid]
        if 0 <= cp < 6:
            self.pebble_holder[cp] = -1
            self.client_carried_pebble[wid] = -1
        self.spermatheca.pop(wid, None)

    def poll_network(self, now: float):
        # 1. Accept pending TCP connections
        while True:
            try:
                conn, _ = self.tcp_sock.accept()
                conn.setblocking(False)
                self.tcp_conns[conn] = {'buf': TcpFrameBuffer(), 'client_id': None}
            except BlockingIOError:
                break
            except OSError:
                break

        # 2. Drain non-blocking TCP sockets (loop until EAGAIN so 200+ KB handshakes finish in 1 pass)
        for conn in list(self.tcp_conns.keys()):
            try:
                while conn in self.tcp_conns:
                    data = conn.recv(65536)
                    if not data:
                        cid = self.tcp_conns[conn]['client_id']
                        if cid is not None:
                            self._cleanup_client(cid)
                        else:
                            self.tcp_conns.pop(conn, None)
                            conn.close()
                        break
                    frames = self.tcp_conns[conn]['buf'].feed(data)
                    for op, payload in frames:
                        if op == OP_HANDSHAKE:
                            self._handle_tcp_handshake(conn, payload, now)
                        elif op == OP_REBIRTH:
                            self._handle_tcp_rebirth(conn, payload)
                        elif op == OP_DISCONNECT and len(payload) >= 4:
                            wid = struct.unpack('<I', payload[:4])[0]
                            self._cleanup_client(wid)
                            break
            except BlockingIOError:
                continue
            except Exception as e:
                print(f"⚠️ TCP Client Error: {e}")
                cid = self.tcp_conns.get(conn, {}).get('client_id')
                if cid is not None:
                    self._cleanup_client(cid)
                else:
                    self.tcp_conns.pop(conn, None)
                    try:
                        conn.close()
                    except OSError:
                        pass

        # 3. Drain UDP datagrams
        while True:
            try:
                data, addr = self.udp_sock.recvfrom(65535)
                if not data:
                    continue
                opcode = data[0]

                if opcode == OP_TICK and len(data) >= SZ_CLIENT_TICK_HDR:
                    (
                        _, wid, token, cflags, sleep_stage_b, _cli_oes_stage, num_motors, _cli_oes_phase, brain_atp
                    ) = struct.unpack(FMT_CLIENT_TICK_HDR, data[:SZ_CLIENT_TICK_HDR])
                    info = self.client_directory.get(wid)
                    if info is None or info['token'] != token:
                        continue
                    info['udp_addr'] = addr
                    info['last_tick'] = now
                    info['ticks_received'] += 1
                    self.is_asleep_mask[wid] = bool(cflags & CFLAG_ASLEEP)
                    self.is_frozen_mask[wid] = bool(cflags & CFLAG_FROZEN)
                    self.is_receptive_mask[wid] = bool(cflags & CFLAG_RECEPTIVE)
                    self.drop_pebble_mask[wid] = bool(cflags & CFLAG_DROP_PEBBLE)
                    self.sleep_stage_array[wid] = int(sleep_stage_b)
                    if math.isfinite(brain_atp) and brain_atp > 0.0:
                        self.client_brain_atp[wid] = min(50.0, self.client_brain_atp[wid] + float(brain_atp))
                    m_bytes = data[SZ_CLIENT_TICK_HDR:SZ_CLIENT_TICK_HDR + (num_motors * 4)]
                    if len(m_bytes) == num_motors * 4:
                        m_vals = struct.unpack(f'<{num_motors}f', m_bytes)
                        for m_i in range(min(num_motors, MAX_MOTORS_PER_CLIENT)):
                            v = float(m_vals[m_i])
                            self.intent_cache[wid, m_i] = max(0.0, min(1.5, v)) if math.isfinite(v) else 0.0

                elif opcode == OP_EGG_LAY and len(data) >= SZ_EGG_LAY_HDR:
                    _, wid, token, clutch_seq, ex, ey = struct.unpack(FMT_EGG_LAY_HDR, data[:SZ_EGG_LAY_HDR])
                    self._handle_egg_lay_udp(wid, token, clutch_seq, ex, ey, addr)

                elif opcode == OP_DISCONNECT and len(data) >= 5:
                    wid = struct.unpack('<I', data[1:5])[0]
                    self._cleanup_client(wid)

                elif opcode == OP_SPECTATOR:
                    self.spectator_directory.add(addr)

            except BlockingIOError:
                break
            except Exception as e:
                print(f"⚠️ UDP Decode Error: {e}")
                break

        # 4. Timeout stale clients
        stale = [wid for wid, c in self.client_directory.items() if now - c['last_tick'] > TIMEOUT_SECONDS]
        for wid in stale:
            self._cleanup_client(wid)

    def step_world_tick(self, broadcast: bool = True):
        """Advances authoritative physics by 1 tick (6 frames), oestrous cycles, spermatheca, and eggs."""
        self.total_frames += PHYSICS_MULTIPLIER
        self.tick_count += 1
        self.mated_event_arr.fill(False)

        # Update mating arcs TTL
        if self.mating_arcs:
            self.mating_arcs = [[a[0], a[1], a[2], a[3], a[4] - 1] for a in self.mating_arcs if a[4] > 1]

        # Physics & Priority 4 Ecology
        sun_i, sun_x, sun_y, amb_t = multiplayer_physics_step(
            self.intent_cache, self.client_num_motors,
            self.thruster_l_mask, self.thruster_r_mask,
            self.bite_idx_arr, self.bite_force_arr,
            self.active_clients_mask, self.is_asleep_mask, self.drop_pebble_mask,
            self.client_brain_atp, self.client_carried_pebble, self.pebble_holder,
            self.client_toxin_timers, self.client_toxin_active,
            self.server_worm_x, self.server_worm_y, self.server_worm_angle,
            self.server_stomachs, self.client_max_stomachs, self.server_healths,
            self.body_temp_arr, self.v_real_arr, self.omega_real_arr,
            self.touch_l_arr, self.touch_r_arr, self.pain_l_arr, self.pain_r_arr,
            self.bird_attacking_arr, self.meal_triggered_arr, self.toxin_cramp_arr, self.in_burrow_arr,
            self.foods_x, self.foods_y, self.foods_active, self.foods_meta,
            self.birds_active, self.birds_x, self.birds_y, self.birds_vx, self.birds_vy, self.birds_state, self.birds_timer,
            self.dummy_bots_active, self.dummy_bots_x, self.dummy_bots_y, self.dummy_bots_health, self.dummy_bots_speed, self.dummy_bots_state,
            self.server_last_worm_x, self.server_last_worm_y, self.server_speed_array,
            self.env_width, self.env_height, PHYSICS_MULTIPLIER, self.total_frames, self.env_params,
            self.env_objects, self.rng_state, self.food_yield
        )
        self.sun_intensity = float(sun_i)
        self.sun_x = float(sun_x)
        self.sun_y = float(sun_y)
        self.ambient_temp = float(amb_t)

        # Advance client age, cooldowns, oestrous cycle (with Whitten synchrony), and spermathecal transfer
        active_ids = [wid for wid in self.client_directory if self.active_clients_mask[wid] and self.server_healths[wid] > 0.0]
        for wid in active_ids:
            self.client_directory[wid]['frames_lived'] += PHYSICS_MULTIPLIER
            if self.sire_cooldown[wid] > 0:
                self.sire_cooldown[wid] -= 1
            if self.egg_cooldown_frames[wid] > 0:
                self.egg_cooldown_frames[wid] = max(0, self.egg_cooldown_frames[wid] - PHYSICS_MULTIPLIER)
            sperm = self.spermatheca.get(wid)
            if sperm is not None and sperm['expires_frame'] < self.total_frames:
                self.spermatheca.pop(wid, None)

        old_phases = {wid: float(self.oestrous_phase[wid]) for wid in active_ids}
        for wid in active_ids:
            nearby_phases = []
            wx, wy = float(self.server_worm_x[wid]), float(self.server_worm_y[wid])
            for ow in active_ids:
                if ow != wid and (not self.is_asleep_mask[ow]) and self._is_adult(ow):
                    if math.hypot(self.server_worm_x[ow] - wx, self.server_worm_y[ow] - wy) <= WHITTEN_SYNC_PX:
                        nearby_phases.append(old_phases[ow])
            st_ratio = float(self.server_stomachs[wid]) / max(1.0, float(self.client_max_stomachs[wid]))
            trauma = bool(self.bird_attacking_arr[wid] or self.pain_l_arr[wid] or self.pain_r_arr[wid] or self.toxin_cramp_arr[wid])
            new_ph, new_st = advance_oestrous_phase(
                old_phases[wid], PHYSICS_MULTIPLIER, self._is_adult(wid),
                st_ratio, leptin=min(1.0, st_ratio + 0.15), under_trauma=trauma,
                nearby_adult_phases=nearby_phases
            )
            self.oestrous_phase[wid] = new_ph
            self.oestrous_stage[wid] = new_st

        # Courtship huddle -> Spermathecal gamete storage
        for i_a in range(len(active_ids)):
            w1 = active_ids[i_a]
            for i_b in range(i_a + 1, len(active_ids)):
                w2 = active_ids[i_b]
                if self.is_asleep_mask[w1] or self.is_asleep_mask[w2] or (not self._is_adult(w1)) or (not self._is_adult(w2)):
                    self.huddle_ticks[w1, w2] = 0
                    self.huddle_ticks[w2, w1] = 0
                    continue
                d = math.hypot(self.server_worm_x[w1] - self.server_worm_x[w2], self.server_worm_y[w1] - self.server_worm_y[w2])
                if d <= COURTSHIP_HUDDLE_PX:
                    self.huddle_ticks[w1, w2] += 1
                    self.huddle_ticks[w2, w1] = self.huddle_ticks[w1, w2]
                    if self.huddle_ticks[w1, w2] >= COURTSHIP_MIN_TICKS:
                        transferred = False
                        if self.oestrous_stage[w1] == OESTRUS_OESTRUS and self.oestrous_stage[w2] in (OESTRUS_PROESTRUS, OESTRUS_OESTRUS) and self.sire_cooldown[w2] <= 0:
                            self.spermatheca[w1] = {'sire_id': w2, 'dna': self.client_germline[w2].copy(), 'expires_frame': self.total_frames + SPERMATHECA_DURATION_FRAMES}
                            transferred = True
                        if self.oestrous_stage[w2] == OESTRUS_OESTRUS and self.oestrous_stage[w1] in (OESTRUS_PROESTRUS, OESTRUS_OESTRUS) and self.sire_cooldown[w1] <= 0:
                            self.spermatheca[w2] = {'sire_id': w1, 'dna': self.client_germline[w1].copy(), 'expires_frame': self.total_frames + SPERMATHECA_DURATION_FRAMES}
                            transferred = True
                        if transferred:
                            self.mated_event_arr[w1] = True
                            self.mated_event_arr[w2] = True
                            self.mating_arcs.append([
                                float(self.server_worm_x[w1]), float(self.server_worm_y[w1]),
                                float(self.server_worm_x[w2]), float(self.server_worm_y[w2]),
                                MATING_ARC_TICKS
                            ])
                            self.huddle_ticks[w1, w2] = 0
                            self.huddle_ticks[w2, w1] = 0
                else:
                    self.huddle_ticks[w1, w2] = 0
                    self.huddle_ticks[w2, w1] = 0

        # Update Incubating Eggs (Burrow immunity + Free-pebble cairn armor)
        for egg_id, egg in list(self.eggs.items()):
            egg.timer -= PHYSICS_MULTIPLIER
            in_b_egg = _is_in_burrow(egg.x, egg.y, self.env_objects)
            if not in_b_egg and self.num_birds > 0:
                near_pebs = 0
                for p_i in range(6):
                    if self.pebble_holder[p_i] == -1 and self.env_objects[19 + p_i, 4] > 0.5:
                        if math.hypot(self.env_objects[19 + p_i, 0] - egg.x, self.env_objects[19 + p_i, 1] - egg.y) <= 32.0:
                            near_pebs += 1
                peb_mult = 0.15 if near_pebs >= 2 else (0.50 if near_pebs == 1 else 1.0)
                for b in range(self.num_birds):
                    if self.birds_active[b] and math.hypot(self.birds_x[b] - egg.x, self.birds_y[b] - egg.y) < 25.0:
                        egg.health -= (2.0 * PHYSICS_MULTIPLIER * peb_mult)
                        if egg.health <= 0.0:
                            del self.eggs[egg_id]
                            break

            if egg_id in self.eggs and egg.timer <= 0:
                self.hatched_pool.append(egg)
                hatch_pkt = struct.pack(FMT_EGG_HATCH, OP_EGG_HATCH, egg.egg_id, egg.parent_id, egg.sire_id, 1 if egg.is_sexual else 0)
                if broadcast:
                    for c in self.client_directory.values():
                        if c['udp_addr'] is not None:
                            self.udp_sock.sendto(hatch_pkt, c['udp_addr'])
                del self.eggs[egg_id]

        if broadcast:
            self._broadcast_tick(active_ids)

    def _build_tick_packet(self, wid: int, active_ids) -> bytes:
        sflags = 0
        if self.touch_l_arr[wid]: sflags |= SFLAG_TOUCH_L
        if self.touch_r_arr[wid]: sflags |= SFLAG_TOUCH_R
        if self.pain_l_arr[wid]: sflags |= SFLAG_PAIN_L
        if self.pain_r_arr[wid]: sflags |= SFLAG_PAIN_R
        if self.bird_attacking_arr[wid]: sflags |= SFLAG_BIRD_ATTACK
        if self.meal_triggered_arr[wid]: sflags |= SFLAG_MEAL
        if self.mated_event_arr[wid]: sflags |= SFLAG_MATED
        if self.toxin_cramp_arr[wid]: sflags |= SFLAG_TOXIN_CRAMP
        if self.in_burrow_arr[wid]: sflags |= SFLAG_IN_BURROW
        if wid in self.spermatheca: sflags |= SFLAG_SPERMATHECA

        other_wids = [ow for ow in active_ids if ow != wid]
        n_pebs = int(self.env_objects[30, 4])
        hdr = struct.pack(
            FMT_SERVER_TICK_HDR,
            OP_TICK, wid,
            float(self.server_worm_x[wid]), float(self.server_worm_y[wid]), float(self.server_worm_angle[wid]),
            float(self.v_real_arr[wid]), float(self.omega_real_arr[wid]),
            float(self.server_stomachs[wid]), float(self.client_max_stomachs[wid]), float(self.server_healths[wid]),
            float(self.body_temp_arr[wid]),
            float(self.sun_intensity), float(self.sun_x), float(self.sun_y), float(self.ambient_temp),
            float(self.wind_x), float(self.wind_y),
            sflags, int(self.client_carried_pebble[wid]), int(self.oestrous_stage[wid]),
            self.num_foods, self.num_birds, n_pebs, len(other_wids)
        )
        buf = bytearray(hdr)
        for f in range(self.num_foods):
            k_byte = int(self.foods_meta[f, 0]) if self.foods_active[f] else 255
            m_byte = int(self.foods_meta[f, 1])
            buf.extend(struct.pack(FMT_TICK_FOOD, float(self.foods_x[f]), float(self.foods_y[f]), k_byte, m_byte))
        for b in range(self.num_birds):
            buf.extend(struct.pack(FMT_TICK_BIRD, float(self.birds_x[b]), float(self.birds_y[b]), int(self.birds_state[b])))
        for p_i in range(n_pebs):
            buf.extend(struct.pack(FMT_TICK_PEBBLE, float(self.env_objects[19 + p_i, 0]), float(self.env_objects[19 + p_i, 1]), int(self.pebble_holder[p_i])))
        for ow in other_wids:
            pf = 0
            if self.is_asleep_mask[ow]: pf |= PFLAG_ASLEEP
            if self.is_receptive_mask[ow]: pf |= PFLAG_RECEPTIVE
            if self.is_frozen_mask[ow]: pf |= PFLAG_FROZEN
            if self.in_burrow_arr[ow]: pf |= PFLAG_IN_BURROW
            buf.extend(struct.pack(FMT_TICK_PEER, ow, float(self.server_worm_x[ow]), float(self.server_worm_y[ow]), float(self.server_worm_angle[ow]), int(self.oestrous_stage[ow]), pf))
        return bytes(buf)

    def _build_global_state_packet(self, active_ids) -> bytes:
        objs = []
        for z_i in range(6):
            if self.env_objects[z_i, 4] > 0.5:
                objs.append((OBJ_THERMAL, self.env_objects[z_i, 0], self.env_objects[z_i, 1], self.env_objects[z_i, 2], self.env_objects[z_i, 3], -1))
        for r_i in range(6):
            if self.env_objects[6 + r_i, 4] > 0.5:
                objs.append((OBJ_ROCK, self.env_objects[6 + r_i, 0], self.env_objects[6 + r_i, 1], self.env_objects[6 + r_i, 2], self.env_objects[6 + r_i, 3], -1))
        for p_i in range(4):
            if self.env_objects[12 + p_i, 4] > 0.5:
                objs.append((OBJ_PATCH, self.env_objects[12 + p_i, 0], self.env_objects[12 + p_i, 1], self.env_objects[12 + p_i, 2], 0.0, -1))
        for b_i in range(3):
            if self.env_objects[16 + b_i, 4] > 0.5:
                objs.append((OBJ_BURROW, self.env_objects[16 + b_i, 0], self.env_objects[16 + b_i, 1], self.env_objects[16 + b_i, 2], 0.0, -1))
        for peb_i in range(6):
            if self.env_objects[19 + peb_i, 4] > 0.5:
                objs.append((OBJ_PEBBLE, self.env_objects[19 + peb_i, 0], self.env_objects[19 + peb_i, 1], self.env_objects[19 + peb_i, 2], 0.0, int(self.pebble_holder[peb_i])))

        hdr = struct.pack(
            FMT_GLOBAL_STATE_HDR,
            OP_GLOBAL_STATE, len(active_ids), self.num_foods, self.num_birds,
            len(self.eggs), len(objs), len(self.mating_arcs),
            float(self.sun_intensity), float(self.sun_x), float(self.sun_y),
            float(self.ambient_temp), float(self.wind_x), float(self.wind_y)
        )
        buf = bytearray(hdr)
        for wid in active_ids:
            cf = 0
            if self.is_asleep_mask[wid]: cf |= CFLAG_ASLEEP
            if self.is_frozen_mask[wid]: cf |= CFLAG_FROZEN
            if self.is_receptive_mask[wid]: cf |= CFLAG_RECEPTIVE
            buf.extend(struct.pack(
                FMT_SPEC_WORM, wid,
                float(self.server_worm_x[wid]), float(self.server_worm_y[wid]), float(self.server_worm_angle[wid]),
                float(self.server_stomachs[wid]), float(self.client_max_stomachs[wid]), float(self.server_healths[wid]),
                cf, int(self.sleep_stage_array[wid]), int(self.oestrous_stage[wid]),
                1 if self.in_burrow_arr[wid] else 0, int(self.client_carried_pebble[wid])
            ))
        for f in range(self.num_foods):
            k_byte = int(self.foods_meta[f, 0]) if self.foods_active[f] else 255
            buf.extend(struct.pack(FMT_TICK_FOOD, float(self.foods_x[f]), float(self.foods_y[f]), k_byte, int(self.foods_meta[f, 1])))
        for b in range(self.num_birds):
            buf.extend(struct.pack(FMT_TICK_BIRD, float(self.birds_x[b]), float(self.birds_y[b]), int(self.birds_state[b])))
        for egg in self.eggs.values():
            ratio = max(0.0, min(1.0, 1.0 - (egg.timer / float(EGG_INCUBATION_FRAMES))))
            buf.extend(struct.pack(FMT_SPEC_EGG, egg.egg_id, egg.parent_id, egg.sire_id, 1 if egg.is_sexual else 0, egg.x, egg.y, egg.health, ratio))
        for ot, ox, oy, orad, odel, ohold in objs:
            buf.extend(struct.pack(FMT_SPEC_OBJ, ot, float(ox), float(oy), float(orad), float(odel), int(ohold)))
        for ax1, ay1, ax2, ay2, _ttl in self.mating_arcs:
            buf.extend(struct.pack(FMT_SPEC_ARC, float(ax1), float(ay1), float(ax2), float(ay2)))
        return bytes(buf)

    def _broadcast_tick(self, active_ids):
        for wid, c in self.client_directory.items():
            if c['udp_addr'] is not None:
                try:
                    self.udp_sock.sendto(self._build_tick_packet(wid, active_ids), c['udp_addr'])
                except OSError:
                    pass
        if self.spectator_directory:
            spec_pkt = self._build_global_state_packet(active_ids)
            for s_addr in list(self.spectator_directory):
                try:
                    self.udp_sock.sendto(spec_pkt, s_addr)
                except OSError:
                    self.spectator_directory.discard(s_addr)

    def close(self):
        for conn in list(self.tcp_conns.keys()):
            try:
                conn.close()
            except OSError:
                pass
        self.tcp_conns.clear()
        for s in (self.udp_sock, self.tcp_sock):
            try:
                s.close()
            except OSError:
                pass

    def serve_forever(self, max_ticks: int = 0):
        print(f"🌍 Authoritative MMO Server live on UDP+TCP {self.host}:{self.port} | Tier {self.tier} | Sex Mode: {self.sex_mode}")
        last_tick_time = time.time()
        try:
            while max_ticks <= 0 or self.tick_count < max_ticks:
                now = time.time()
                self.poll_network(now)
                if now - last_tick_time >= TICK_DURATION:
                    self.step_world_tick(broadcast=True)
                    last_tick_time = now
                else:
                    time.sleep(0.002)
        except KeyboardInterrupt:
            print("\n🛑 MMO Server shutting down...")
        finally:
            self.close()


def main():
    parser = argparse.ArgumentParser(description="Authoritative Dual-Channel MMO Server (UDP+TCP Port 5555)")
    parser.add_argument('--host', type=str, default=HOST)
    parser.add_argument('--port', type=int, default=PORT)
    parser.add_argument('--tier', type=int, default=6)
    parser.add_argument('--seed', type=int, default=839149)
    parser.add_argument('--sex-mode', type=str, default='facultative', choices=['facultative', 'obligate'])
    parser.add_argument('--schema', type=str, default='species_org_v12.json')
    parser.add_argument('--max-ticks', type=int, default=0)
    args = parser.parse_args()

    srv = MMOServer(
        host=args.host, port=args.port, tier=args.tier, seed=args.seed,
        sex_mode=args.sex_mode, schema_path=args.schema
    )
    srv.serve_forever(max_ticks=args.max_ticks)


if __name__ == "__main__":
    main()
