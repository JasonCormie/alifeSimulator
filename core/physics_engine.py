import numpy as np
import math
import random
from numba import njit
from core.vision_engine import calculate_retinotopic_vision


# =======================================================
# 0. THREAD-SAFE ZERO-ALLOCATION DETERMINISTIC PRNG (CRN)
# =======================================================
@njit(fastmath=True, nogil=True, cache=True)
def _xorshift64_uniform(rng_state):
    """Advances a per-environment uint64[1] xorshift64* PRNG state and returns [0.0, 1.0)."""
    s = rng_state[0]
    if s == np.uint64(0):
        s = np.uint64(0x9E3779B97F4A7C15)
    s ^= s >> np.uint64(12)
    s ^= s << np.uint64(25)
    s ^= s >> np.uint64(27)
    rng_state[0] = s
    val = (s * np.uint64(2685821657736338717)) >> np.uint64(11)
    return float(val) * (1.0 / 9007199254740992.0)


@njit(fastmath=True, nogil=True, cache=True)
def _xorshift64_randint(rng_state, low, high):
    """Deterministic inclusive integer in [low, high] using per-environment uint64[1] state."""
    span = (high - low) + 1
    if span <= 1:
        return low
    r = low + int(_xorshift64_uniform(rng_state) * float(span))
    if r > high:
        r = high
    return r


@njit(fastmath=True, nogil=True, cache=True)
def _is_in_burrow(px, py, env_objects):
    """Returns True if (px, py) lies inside any active safe burrow (rows 16..18)."""
    if env_objects is None:
        return False
    for b_i in range(3):
        if env_objects[16 + b_i, 4] > 0.5:
            br = env_objects[16 + b_i, 2]
            dx = px - env_objects[16 + b_i, 0]
            dy = py - env_objects[16 + b_i, 1]
            if (dx * dx + dy * dy) <= (br * br):
                return True
    return False


@njit(fastmath=True, nogil=True, cache=True)
def _seg_occluded_by_rock(ax, ay, bx, by, env_objects):
    """Returns True if 2D segment A->B intersects any active rock obstacle (rows 6..11)."""
    if env_objects is None:
        return False
    abx = bx - ax
    aby = by - ay
    ab_len_sq = abx * abx + aby * aby
    if ab_len_sq < 1e-6:
        return False
    for r_i in range(6):
        if env_objects[6 + r_i, 4] > 0.5:
            rx = env_objects[6 + r_i, 0]
            ry = env_objects[6 + r_i, 1]
            rad = env_objects[6 + r_i, 2]
            t = ((rx - ax) * abx + (ry - ay) * aby) / ab_len_sq
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
            cx = ax + (t * abx) - rx
            cy = ay + (t * aby) - ry
            if (cx * cx + cy * cy) < (rad * rad):
                return True
    return False


@njit(fastmath=True, nogil=True, cache=True)
def local_temperature_at(px, py, base_ambient, sun_intensity, sun_x, sun_y, env_objects):
    """Computes local ambient temperature with thermal zones, boulder shade, and burrow buffering."""
    temp = base_ambient
    if env_objects is None:
        return temp
    # 1. Smooth C1 raised-polynomial microclimate zones (rows 0..5)
    for z_i in range(6):
        if env_objects[z_i, 4] > 0.5:
            zr = env_objects[z_i, 2]
            if zr > 0.0:
                dx = px - env_objects[z_i, 0]
                dy = py - env_objects[z_i, 1]
                d_sq = dx * dx + dy * dy
                if d_sq < (zr * zr):
                    u = 1.0 - (math.sqrt(d_sq) / zr)
                    temp += env_objects[z_i, 3] * (u * u * (3.0 - 2.0 * u))
    # 2. Cool midday boulder shadow wake (rows 6..11)
    if sun_intensity > 0.15:
        sx = px - sun_x
        sy = py - sun_y
        s_mag = math.sqrt(sx * sx + sy * sy)
        if s_mag > 1e-4:
            ux = sx / s_mag
            uy = sy / s_mag
            for r_i in range(6):
                if env_objects[6 + r_i, 4] > 0.5:
                    rx = env_objects[6 + r_i, 0]
                    ry = env_objects[6 + r_i, 1]
                    rr = env_objects[6 + r_i, 2]
                    # Project point relative to rock onto anti-sun shadow ray
                    ox = px - rx
                    oy = py - ry
                    proj = (ox * ux) + (oy * uy)
                    if 0.0 <= proj <= (rr * 3.5):
                        perp_sq = (ox * ox + oy * oy) - (proj * proj)
                        if perp_sq <= (rr * rr):
                            temp -= 5.5 * sun_intensity
                            break
    # 3. Safe burrow thermal buffering toward 22.5 C (rows 16..18)
    if _is_in_burrow(px, py, env_objects):
        temp = (0.35 * temp) + (0.65 * 22.5)
    return temp


# =======================================================
# 1. PROTO-SOCIAL NPC BOT LOGIC
# =======================================================
@njit(fastmath=True, nogil=True, cache=True)
def step_bots(
    bots_active, bots_x, bots_y, bots_vx, bots_vy, bots_state, bots_timer, bots_speed,
    foods_x, foods_y, foods_active, birds_x, birds_y, birds_active,
    env_width, env_height, ambient_temp, p_eat_dist, rng_state=None,
    env_objects=None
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
                
                # Bots detect food up to 165px away (fair conspecific competition)
                if dist < 165.0 and dist < closest_food_dist:
                    closest_food_dist = dist
                    food_dx = dx
                    food_dy = dy
                    target_food_idx = f
                    
            if target_food_idx != -1:
                bots_state[b] = 2 # FORAGE
                speed_limit = 0.85
                
                if closest_food_dist < p_eat_dist:
                    # Bite and respawn food uniformly across map
                    foods_active[target_food_idx] = False
                    if rng_state is not None:
                        foods_x[target_food_idx] = 50.0 + (_xorshift64_uniform(rng_state) * (env_width - 100.0))
                        foods_y[target_food_idx] = 50.0 + (_xorshift64_uniform(rng_state) * (env_height - 100.0))
                        bots_timer[b] = _xorshift64_randint(rng_state, 550, 950)
                    else:
                        foods_x[target_food_idx] = random.uniform(50.0, env_width - 50.0)
                        foods_y[target_food_idx] = random.uniform(50.0, env_height - 50.0)
                        bots_timer[b] = random.randint(550, 950)
                    foods_active[target_food_idx] = True
                    
                    # Enter food coma
                    bots_state[b] = 1
                    target_vx, target_vy = 0.0, 0.0
                else:
                    target_vx = (food_dx / max(0.0001, closest_food_dist)) * speed_limit
                    target_vy = (food_dy / max(0.0001, closest_food_dist)) * speed_limit
            else:
                # 4. DEFAULT: Wander Aimlessly
                bots_state[b] = 0
                bots_timer[b] -= 1
                if bots_timer[b] <= 0:
                    if rng_state is not None:
                        bots_timer[b] = _xorshift64_randint(rng_state, 30, 90)
                        angle = _xorshift64_uniform(rng_state) * (2.0 * math.pi)
                    else:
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

        # Rock obstacle sliding collision for conspecific bots
        if env_objects is not None:
            for r_i in range(6):
                if env_objects[6 + r_i, 4] > 0.5:
                    rx = env_objects[6 + r_i, 0]
                    ry = env_objects[6 + r_i, 1]
                    min_d = env_objects[6 + r_i, 2] + 8.0
                    dx_r = next_x - rx
                    dy_r = next_y - ry
                    d2_r = dx_r * dx_r + dy_r * dy_r
                    if d2_r < (min_d * min_d):
                        d_r = math.sqrt(max(1e-6, d2_r))
                        next_x = rx + (dx_r / d_r) * min_d
                        next_y = ry + (dy_r / d_r) * min_d
        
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
@njit(fastmath=True, nogil=True, cache=True)
def calculate_tactile_signals(
    worm_x, worm_y, worm_angle, head_radius,
    foods_x, foods_y, foods_active,
    tactile_sensor_nodes, tactile_sensor_angles, tactile_sensor_radii,
    inputs, env_width, env_height,
    bots_x=None, bots_y=None, bots_active=None,
    env_objects=None
):
    """
    Calculates physical collisions for generalized tactile sensors.
    Spikes the neural input to 1.0 if the sensor contacts food or touches
    the physical arena boundary wall (clamped at 10.0px margin), and 0.85
    for gentle non-noxious conspecific bot contact (dist < 9.0px).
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

        # Check rock obstacles (1.0) and free stone pebbles (0.70)
        if inputs[idx] == 0.0 and env_objects is not None:
            for r_i in range(6):
                if env_objects[6 + r_i, 4] > 0.5:
                    rdx = sx - env_objects[6 + r_i, 0]
                    rdy = sy - env_objects[6 + r_i, 1]
                    rr = env_objects[6 + r_i, 2]
                    if (rdx * rdx + rdy * rdy) < (rr * rr):
                        inputs[idx] = 1.0
                        break
            if inputs[idx] == 0.0:
                carried_p = int(env_objects[25, 0])
                for p_i in range(6):
                    if p_i != carried_p and env_objects[19 + p_i, 4] > 0.5:
                        pdx = sx - env_objects[19 + p_i, 0]
                        pdy = sy - env_objects[19 + p_i, 1]
                        if (pdx * pdx + pdy * pdy) < 30.25:
                            inputs[idx] = 0.70
                            break

        # Gentle non-noxious conspecific social touch (enables tactile OXYTOCIN_PVN engagement)
        if inputs[idx] == 0.0 and bots_active is not None and bots_x is not None and bots_y is not None:
            for b in range(len(bots_active)):
                if bots_active[b]:
                    bdx = sx - bots_x[b]
                    bdy = sy - bots_y[b]
                    if (bdx * bdx + bdy * bdy) < 81.0:
                        inputs[idx] = 0.85
                        break


# =======================================================
# 3. THERMODYNAMICS & TEMPERATURE PHYSICS
# =======================================================
@njit(fastmath=True, nogil=True, cache=True)
def calculate_ambient_temp(sun_intensity, base_temp, temp_amplitude):
    """Calculates global ambient temperature in Celsius based on solar elevation."""
    return base_temp + (sun_intensity * temp_amplitude)


@njit(fastmath=True, nogil=True, cache=True)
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
@njit(fastmath=True, nogil=True, cache=True)
def step_predators(
    birds_active, birds_x, birds_y, birds_vx, birds_vy, birds_state, birds_timer,
    worm_x, worm_y, last_worm_x, last_worm_y, worm_health, active_mask,
    bots_active, bots_x, bots_y, bots_health, bots_speed, bots_state,
    env_width, env_height, p_bird_kill, p_bird_aware, speed_array, sun_intensity,
    rng_state=None,
    env_objects=None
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
                if env_objects is not None and _is_in_burrow(worm_x[w_idx], worm_y[w_idx], env_objects):
                    continue
                dx = worm_x[w_idx] - birds_x[b]
                dy = worm_y[w_idx] - birds_y[b]
                dist = math.sqrt(dx**2 + dy**2)
                
                # T-Rex motion vision + Hamilton selfish-herd predator-confusion dilution
                if speed_array[w_idx] < 0.1:
                    aware_rad = p_bird_kill + 10.0
                else:
                    herd_peers = 0
                    for hb_i in range(len(bots_x)):
                        if bots_active[hb_i] and bots_health[hb_i] > 0.0:
                            hdx = worm_x[w_idx] - bots_x[hb_i]
                            hdy = worm_y[w_idx] - bots_y[hb_i]
                            if (hdx * hdx + hdy * hdy) < 7225.0:
                                herd_peers += 1
                    if herd_peers > 0:
                        aware_rad = max(p_bird_kill + 10.0, dynamic_aware_radius / (1.0 + (0.28 * float(herd_peers))))
                    else:
                        aware_rad = dynamic_aware_radius
                
                if dist < aware_rad and dist < closest_dist:
                    closest_dist = dist
                    target_idx = w_idx
                    target_type = 0
                    target_dx, target_dy = dx, dy
                    
            # Search active bots
            for b_idx in range(len(bots_x)):
                if not bots_active[b_idx] or bots_health[b_idx] <= 0.0: 
                    continue
                if env_objects is not None and _is_in_burrow(bots_x[b_idx], bots_y[b_idx], env_objects):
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
                        if rng_state is not None:
                            bots_x[target_idx] = 50.0 + (_xorshift64_uniform(rng_state) * (env_width - 100.0))
                            bots_y[target_idx] = 50.0 + (_xorshift64_uniform(rng_state) * (env_height - 100.0))
                        else:
                            bots_x[target_idx] = random.uniform(50.0, env_width - 50.0)
                            bots_y[target_idx] = random.uniform(50.0, env_height - 50.0)
                        bots_state[target_idx] = 0
                        bots_health[target_idx] = 100.0
                    
                    # Transition to flee state
                    birds_state[b] = 3
                    birds_timer[b] = 180
                    if rng_state is not None:
                        flee_angle = _xorshift64_uniform(rng_state) * (2.0 * math.pi)
                    else:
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
                        if rng_state is not None:
                            birds_timer[b] = _xorshift64_randint(rng_state, 60, 180)
                            angle = _xorshift64_uniform(rng_state) * (2.0 * math.pi)
                        else:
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
                        if rng_state is not None:
                            birds_timer[b] = _xorshift64_randint(rng_state, 30, 90)
                        else:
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
@njit(fastmath=True, nogil=True, cache=True)
def calculate_olfactory_signals(
    worm_x, worm_y, worm_angle, head_radius,
    targets_x, targets_y, targets_active,
    sensor_nodes, sensor_angles, sensor_radii,
    smell_falloff, inputs,
    wind_x=0.0, wind_y=0.0, frames_lived=0,
    raw_out=None,
    foods_meta=None,
    sensor_meta=None,
    env_objects=None
):
    """
    Dual-Regime Mammalian Olfactory Model (Boundary-Layer Stereo + Wind-Advected Plumes):
    - Close range (dist <= 110 px): Smooth isotropic molecular diffusion preserves genuine
      mammalian binaral stereo homing (Rajan & Bhalla 2006; Catania 2013).
    - Medium-to-long range (dist > 110 px) when ambient wind is active: wind advection
      carries intermittent scent filaments downwind while shearing away upwind odor,
      making vision the only instantaneous long-range sensor for upwind targets.
    - When wind_x == 0 and wind_y == 0 (Tiers 0-1 or legacy calls), behaves identically to
      the wind-free isotropic cardioid model.
    """
    num_sensors = len(sensor_nodes)
    if num_sensors == 0:
        return

    wind_mag = math.sqrt((wind_x * wind_x) + (wind_y * wind_y))
    has_wind = (wind_mag > 1e-6)
    wx = (wind_x / wind_mag) if has_wind else 0.0
    wy = (wind_y / wind_mag) if has_wind else 0.0
    wind_cap = min(1.0, wind_mag) if has_wind else 0.0

    use_dual_channel = (foods_meta is not None and sensor_meta is not None and num_sensors <= 8)
    has_obs = False
    if env_objects is not None:
        for r_i in range(6):
            if env_objects[6 + r_i, 4] > 0.5:
                has_obs = True
                break
    use_scalar_smell = (num_sensors <= 8)
    rs0 = rs1 = rs2 = rs3 = rs4 = rs5 = rs6 = rs7 = 0.0
    raw_smell = np.empty(0 if use_scalar_smell else num_sensors, dtype=np.float64)
    if raw_out is not None:
        for s in range(len(raw_out)):
            raw_out[s] = 0.0
    total_raw = 0.0
    valid_count = 0
    ch1_sum = 0.0; ch1_cnt = 0
    ch2_sum = 0.0; ch2_cnt = 0

    for s in range(num_sensors):
        node_idx = sensor_nodes[s]
        if node_idx < 0 or node_idx >= len(inputs):
            continue
        valid_count += 1
        s_chan = 1.0
        if use_dual_channel:
            for m_i in range(8):
                if int(sensor_meta[4 + m_i, 0]) == node_idx:
                    s_chan = sensor_meta[4 + m_i, 3]
                    break
            if s_chan > 1.5:
                ch2_cnt += 1
            else:
                ch1_cnt += 1

        world_angle = worm_angle + sensor_angles[s]
        nostril_x = worm_x + (math.cos(world_angle) * head_radius * sensor_radii[s])
        nostril_y = worm_y + (math.sin(world_angle) * head_radius * sensor_radii[s])

        s_sum = 0.0
        for t in range(len(targets_x)):
            if targets_active[t]:
                dx = targets_x[t] - nostril_x
                dy = targets_y[t] - nostril_y
                dist_sq = (dx * dx) + (dy * dy)
                if dist_sq < 160000.0:
                    dist = math.sqrt(dist_sq)
                    if dist < 0.0001:
                        dist = 0.0001
                    base_intensity = 1.0 / (1.0 + (dist / max(1.0, smell_falloff)))

                    if use_dual_channel and t < len(foods_meta):
                        f_morph = foods_meta[t, 1]
                        if f_morph > 0.5 and f_morph < 1.5:
                            # Chemotype A: OR1-rich
                            base_intensity *= 1.0 if s_chan < 1.5 else 0.12
                        elif f_morph >= 1.5:
                            # Chemotype B: OR2-rich
                            base_intensity *= 0.12 if s_chan < 1.5 else 1.0

                    if has_obs and _seg_occluded_by_rock(targets_x[t], targets_y[t], nostril_x, nostril_y, env_objects):
                        base_intensity *= 0.22

                    if has_wind and dist > 110.0:
                        # Unit vector from odor source -> nostril (positive dot with wind = downwind of source)
                        ux = -dx / dist
                        uy = -dy / dist
                        cos_theta = (ux * wx) + (uy * wy)
                        blend = min(1.0, (dist - 110.0) / 80.0) * wind_cap
                        if cos_theta > 0.0:
                            ang_gain = math.exp(-((1.0 - cos_theta) / 0.35))
                            # Deterministic spatiotemporal filament intermittency (zero RNG overhead)
                            whiff = 0.65 + (0.35 * math.sin((0.08 * float(frames_lived)) - (0.06 * dist) + (1.7 * float(t))))
                            adv_mult = (0.08 + (1.15 * ang_gain)) * whiff
                        else:
                            adv_mult = 0.08 * math.exp(3.0 * cos_theta)
                        base_intensity *= ((1.0 - blend) + (blend * adv_mult))

                    # Angle between nostril directional normal and target
                    angle_to_target = math.atan2(dy, dx)
                    angle_diff = abs((angle_to_target - world_angle + math.pi) % (2.0 * math.pi) - math.pi)

                    # Smooth cardioid response: floor at 0.25 prevents dead zones
                    directional_mult = 0.25 + 0.75 * (0.5 * (1.0 + math.cos(angle_diff)))

                    s_sum += (base_intensity * directional_mult)

        if use_scalar_smell:
            if s == 0: rs0 = s_sum
            elif s == 1: rs1 = s_sum
            elif s == 2: rs2 = s_sum
            elif s == 3: rs3 = s_sum
            elif s == 4: rs4 = s_sum
            elif s == 5: rs5 = s_sum
            elif s == 6: rs6 = s_sum
            else: rs7 = s_sum
        else:
            raw_smell[s] = s_sum
        if raw_out is not None and s < len(raw_out):
            raw_out[s] = s_sum
        if use_dual_channel:
            if s_chan > 1.5:
                ch2_sum += s_sum
            else:
                ch1_sum += s_sum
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
    ch1_mean = (ch1_sum / float(ch1_cnt)) if ch1_cnt > 0 else 0.0
    ch2_mean = (ch2_sum / float(ch2_cnt)) if ch2_cnt > 0 else 0.0

    # Lateral inhibition / Weber-Fechner contrast enhancement (per-channel when dual-channel morphs active)
    for s in range(num_sensors):
        node_idx = sensor_nodes[s]
        if 0 <= node_idx < len(inputs):
            if use_scalar_smell:
                if s == 0: rs_val = rs0
                elif s == 1: rs_val = rs1
                elif s == 2: rs_val = rs2
                elif s == 3: rs_val = rs3
                elif s == 4: rs_val = rs4
                elif s == 5: rs_val = rs5
                elif s == 6: rs_val = rs6
                else: rs_val = rs7
            else:
                rs_val = raw_smell[s]
            if use_dual_channel:
                s_chan = 1.0
                for m_i in range(8):
                    if int(sensor_meta[4 + m_i, 0]) == node_idx:
                        s_chan = sensor_meta[4 + m_i, 3]
                        break
                c_mean = ch2_mean if s_chan > 1.5 else ch1_mean
                if c_mean < 1e-6:
                    inputs[node_idx] = 0.0
                    continue
                v_c = c_mean / (c_mean + 0.3)
                rel_contrast = (rs_val - c_mean) / c_mean
                val = v_c * (1.0 + (1.5 * rel_contrast))
            else:
                rel_contrast = (rs_val - mean_smell) / mean_smell
                val = v_amb * (1.0 + (1.5 * rel_contrast))
            if val < 0.0:
                val = 0.0
            elif val > 1.0:
                val = 1.0
            inputs[node_idx] = val


# =======================================================
# 6. MASTER PHYSICS STEP
# =======================================================
@njit(fastmath=True, nogil=True, cache=True)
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
    physio_dna,
    wind_x=0.0,
    wind_y=0.0,
    rng_state=None,
    food_yield=500.0,
    raw_bird_odor=None,
    env_objects=None,
    foods_meta=None,
    sensor_meta=None,
    cb_state=None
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
    # 2. MOVEMENT (Differential Drive) & PEBBLE CARRY DRAG
    # ====================================================================
    carried_peb = -1
    if env_objects is not None:
        carried_peb = int(env_objects[25, 0])
        if carried_peb >= 0 and carried_peb < 6:
            # Release pebble on Zone 3 emergency drop (cb_state[14] <= 0.05) or jaw relaxation
            cb_released = (cb_state is not None and len(cb_state) >= 16 and cb_state[14] <= 0.05)
            if cb_released or bite_power < 0.04:
                env_objects[19 + carried_peb, 0] = max(14.0, min(env_width - 14.0, worm_x[0] + math.cos(worm_angle[0]) * 14.0))
                env_objects[19 + carried_peb, 1] = max(14.0, min(env_height - 14.0, worm_y[0] + math.sin(worm_angle[0]) * 14.0))
                env_objects[25, 0] = -1.0
                carried_peb = -1
                if cb_state is not None and len(cb_state) >= 16:
                    cb_state[14] = 0.0

    thrust = (motor_l + motor_r) * 1.5
    if carried_peb >= 0:
        thrust *= 0.90  # 10% inertial drag while carrying a pebble
    rotation = (motor_l - motor_r) * 0.1
    worm_angle[0] += rotation
    # Normalize worm angle to [-pi, pi] to prevent precision loss over time
    worm_angle[0] = (worm_angle[0] + math.pi) % (2.0 * math.pi) - math.pi
    
    next_x = worm_x[0] + math.cos(worm_angle[0]) * thrust
    next_y = worm_y[0] + math.sin(worm_angle[0]) * thrust
    
    # ====================================================================
    # 3. BOUNDARY CLAMPING, ROCK SLIDING COLLISIONS & BLUNT TRAUMA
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

    rock_hit_pain = False
    if env_objects is not None:
        for r_i in range(6):
            if env_objects[6 + r_i, 4] > 0.5:
                rx = env_objects[6 + r_i, 0]
                ry = env_objects[6 + r_i, 1]
                obs_r = env_objects[6 + r_i, 2]
                min_d = obs_r + 8.0
                dx_r = next_x - rx
                dy_r = next_y - ry
                d2_r = dx_r * dx_r + dy_r * dy_r
                if d2_r < (min_d * min_d):
                    d_r = math.sqrt(max(1e-6, d2_r))
                    nx_r = dx_r / d_r
                    ny_r = dy_r / d_r
                    next_x = rx + nx_r * min_d
                    next_y = ry + ny_r * min_d
                    if thrust > 1.2:
                        # Head-on ramming alignment (worm moving into rock center)
                        align = -(math.cos(worm_angle[0]) * nx_r + math.sin(worm_angle[0]) * ny_r)
                        if align > 0.55:
                            rock_hit_pain = True
                            if (nx_r * -math.sin(worm_angle[0]) + ny_r * math.cos(worm_angle[0])) >= 0.0:
                                pain_l = True
                            else:
                                pain_r = True

    worm_x[0] = next_x
    worm_y[0] = next_y

    # Update carried pebble position & burrow occupancy flag
    if env_objects is not None:
        if carried_peb >= 0 and carried_peb < 6:
            env_objects[19 + carried_peb, 0] = worm_x[0] + math.cos(worm_angle[0]) * 12.0
            env_objects[19 + carried_peb, 1] = worm_y[0] + math.sin(worm_angle[0]) * 12.0
        env_objects[25, 4] = 1.0 if _is_in_burrow(worm_x[0], worm_y[0], env_objects) else 0.0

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
        worm_health[0] = max(0.0, worm_health[0] - (0.25 if rock_hit_pain else 0.5))

    # =======================================================
    # 4. MULTISENSORY TACTILE PIPELINE (Evaluated BEFORE Food Consumption)
    # =======================================================
    calculate_tactile_signals(
        worm_x[0], worm_y[0], worm_angle[0], head_radius, foods_x, foods_y, foods_active,
        tactile_sensor_nodes, tactile_sensor_angles, tactile_sensor_radii,
        inputs, env_width, env_height,
        bots_x, bots_y, bots_active,
        env_objects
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
    # 4.5 PATCH REGENERATION & PEBBLE TOOL USE (PICKUP / NUT CRACKING)
    # =======================================================
    if env_objects is not None and foods_meta is not None:
        # Regenerate depleted patch foods
        for f in range(len(foods_x)):
            if (not foods_active[f]) and f < len(foods_meta) and foods_meta[f, 2] > 0.0:
                foods_meta[f, 2] -= 1.0
                if foods_meta[f, 2] <= 0.0:
                    p_i = int(foods_meta[f, 4])
                    if 0 <= p_i < 4 and env_objects[12 + p_i, 4] > 0.5:
                        px_c = env_objects[12 + p_i, 0]
                        py_c = env_objects[12 + p_i, 1]
                        pr_c = max(15.0, env_objects[12 + p_i, 2])
                        if rng_state is not None:
                            ang_p = _xorshift64_uniform(rng_state) * (2.0 * math.pi)
                            rad_p = _xorshift64_uniform(rng_state) * pr_c
                        else:
                            ang_p = random.uniform(0.0, 2.0 * math.pi)
                            rad_p = random.uniform(0.0, pr_c)
                        foods_x[f] = max(20.0, min(env_width - 20.0, px_c + math.cos(ang_p) * rad_p))
                        foods_y[f] = max(20.0, min(env_height - 20.0, py_c + math.sin(ang_p) * rad_p))
                    foods_meta[f, 2] = 0.0
                    foods_active[f] = True

        # Tool Use 1A: Carrying a pebble near a Hard-Shelled Nut cracks it (1.75x kernel)
        if carried_peb >= 0 and carried_peb < 6:
            px_car = env_objects[19 + carried_peb, 0]
            py_car = env_objects[19 + carried_peb, 1]
            for f in range(len(foods_x)):
                if foods_active[f] and f < len(foods_meta) and foods_meta[f, 0] > 1.5:
                    ndx = foods_x[f] - px_car
                    ndy = foods_y[f] - py_car
                    if (ndx * ndx + ndy * ndy) <= 324.0:
                        foods_meta[f, 0] = 0.0
                        foods_meta[f, 3] = 1.75
                        env_objects[25, 5] += 1.0
        elif bite_power > 0.12:
            # Empty-jawed pebble pickup in frontal mouth arc -> engages MesV grip latch cb_state[14] = 0.55
            for p_i in range(6):
                if env_objects[19 + p_i, 4] > 0.5:
                    pdx = env_objects[19 + p_i, 0] - worm_x[0]
                    pdy = env_objects[19 + p_i, 1] - worm_y[0]
                    p_dist = math.sqrt(pdx * pdx + pdy * pdy)
                    if p_dist < p_eat_dist:
                        p_ang = math.atan2(pdy, pdx)
                        p_diff = (p_ang - worm_angle[0] + math.pi) % (2.0 * math.pi) - math.pi
                        if abs(p_diff) < 1.047:
                            env_objects[25, 0] = float(p_i)
                            carried_peb = p_i
                            if cb_state is not None and len(cb_state) >= 16:
                                cb_state[14] = 0.55
                            break

    # =======================================================
    # 5. FOOD CONSUMPTION (Directional Bite, Mimics & Nut Anvil)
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
                        can_eat = (bite_power > 0.08)
                    else:
                        can_eat = True

                    if can_eat:
                        f_kind = foods_meta[f, 0] if (foods_meta is not None and f < len(foods_meta)) else 0.0
                        f_mult = foods_meta[f, 3] if (foods_meta is not None and f < len(foods_meta)) else 1.0
                        if f_mult <= 0.0:
                            f_mult = 1.0
                        f_patch = int(foods_meta[f, 4]) if (foods_meta is not None and f < len(foods_meta)) else -1

                        # Tool Use 1B: Uncracked Hard-Shelled Nut (kind == 2.0)
                        if f_kind > 1.5:
                            cracked_anvil = False
                            if env_objects is not None:
                                # Nudge nut forward 5 px along heading so worm can push against a rock anvil
                                foods_x[f] = max(18.0, min(env_width - 18.0, foods_x[f] + math.cos(worm_angle[0]) * 5.0))
                                foods_y[f] = max(18.0, min(env_height - 18.0, foods_y[f] + math.sin(worm_angle[0]) * 5.0))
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
                        if f_kind > 0.5 and f_kind < 1.5 and env_objects is not None:
                            # Toxic mimic berry: deceptive small immediate yield, NO DA reward burst,
                            # enqueue 900-frame (15 s) delayed visceral malaise!
                            stomach[0] = min(max_stomach, stomach[0] + (0.15 * food_yield))
                            for tx_i in range(4):
                                if env_objects[26 + tx_i, 2] < 0.5:
                                    env_objects[26 + tx_i, 0] = 900.0
                                    env_objects[26 + tx_i, 1] = 0.92
                                    env_objects[26 + tx_i, 2] = 1.0
                                    break
                        else:
                            stomach[0] = min(max_stomach, stomach[0] + (food_yield * f_mult))
                            meal_triggered = True

                        if foods_meta is not None and f_patch >= 0 and env_objects is not None:
                            regen_f = env_objects[30, 5]
                            foods_meta[f, 2] = regen_f if regen_f > 0.0 else 750.0
                        else:
                            # Respawn food in active donut area
                            if rng_state is not None:
                                respawn_angle = _xorshift64_uniform(rng_state) * (2.0 * math.pi)
                                rx_r = 50.0 + (_xorshift64_uniform(rng_state) * max(1.0, (env_width / 2.0) - 100.0))
                                ry_r = 50.0 + (_xorshift64_uniform(rng_state) * max(1.0, (env_height / 2.0) - 100.0))
                                foods_x[f] = (env_width / 2.0) + math.cos(respawn_angle) * rx_r
                                foods_y[f] = (env_height / 2.0) + math.sin(respawn_angle) * ry_r
                            else:
                                respawn_angle = random.uniform(0.0, 2.0 * math.pi)
                                foods_x[f] = (env_width / 2.0) + math.cos(respawn_angle) * random.uniform(50.0, env_width / 2.0 - 50.0)
                                foods_y[f] = (env_height / 2.0) + math.sin(respawn_angle) * random.uniform(50.0, env_height / 2.0 - 50.0)
                            foods_active[f] = True

    # =======================================================
    # 6. MULTISENSORY OLFACTION, THERMAL & TACTILE PIPELINES
    # =======================================================
    calculate_olfactory_signals(
        worm_x[0], worm_y[0], worm_angle[0], head_radius,
        foods_x, foods_y, foods_active,
        food_sensor_nodes, food_sensor_angles, food_sensor_radii,
        p_smell_falloff, inputs, wind_x, wind_y, frames_lived,
        None, foods_meta, sensor_meta, env_objects
    )
    calculate_olfactory_signals(
        worm_x[0], worm_y[0], worm_angle[0], head_radius,
        birds_x, birds_y, birds_active,
        bird_sensor_nodes, bird_sensor_angles, bird_sensor_radii,
        p_smell_falloff, inputs, wind_x, wind_y, frames_lived,
        raw_bird_odor, None, None, env_objects
    )
    calculate_olfactory_signals(
        worm_x[0], worm_y[0], worm_angle[0], head_radius,
        bots_x, bots_y, bots_active,
        bots_sensor_nodes, bots_sensor_angles, bots_sensor_radii,
        p_smell_falloff, inputs, wind_x, wind_y, frames_lived,
        None, None, None, env_objects
    )

    ambient_temp = calculate_ambient_temp(sun_intensity, base_temp, temp_amplitude)
    has_spatial_thermal = False
    if env_objects is not None:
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

    if has_spatial_thermal and env_objects is not None and sensor_meta is not None:
        body_temp_raw = local_temperature_at(worm_x[0], worm_y[0], ambient_temp, sun_intensity, sun_x, sun_y, env_objects)
        body_temp = body_temp_raw
        huddle_warmth = 0.0
        if body_temp_raw < 20.0:
            huddle_score = 0.0
            for hb_i in range(len(bots_x)):
                if bots_active[hb_i]:
                    hdx = worm_x[0] - bots_x[hb_i]
                    hdy = worm_y[0] - bots_y[hb_i]
                    hdist_sq = (hdx * hdx) + (hdy * hdy)
                    if hdist_sq < 3600.0:
                        huddle_score += (1.0 - (math.sqrt(hdist_sq) / 60.0))
            if huddle_score > 0.0:
                huddle_warmth = (20.0 - body_temp_raw) * min(0.85, 0.55 * huddle_score)
                body_temp = body_temp_raw + huddle_warmth
        env_objects[25, 3] = body_temp

        # Metabolic & tissue thermal stress penalties outside comfort envelope
        if body_temp < 16.0:
            stomach[0] = max(0.0, stomach[0] - (0.12 * (16.0 - body_temp)))
            if body_temp < 4.0:
                worm_health[0] = max(0.0, worm_health[0] - (0.15 * (4.0 - body_temp)))
        elif body_temp > 33.0:
            stomach[0] = max(0.0, stomach[0] - (0.12 * (body_temp - 33.0)))
            if body_temp > 38.0:
                worm_health[0] = max(0.0, worm_health[0] - (0.20 * (body_temp - 38.0)))

        # Bilateral stereo thermoreceptors (TEMP_HOT_L/R, TEMP_COLD_L/R) including conspecific huddle warmth
        n_hot = int(sensor_meta[15, 0])
        n_cold = int(sensor_meta[15, 1])
        for h_i in range(n_hot):
            idx_h = int(sensor_meta[h_i, 0])
            if 0 <= idx_h < len(inputs):
                ang_h = worm_angle[0] + sensor_meta[h_i, 1]
                rad_h = head_radius * sensor_meta[h_i, 2]
                t_s = local_temperature_at(
                    worm_x[0] + math.cos(ang_h) * rad_h,
                    worm_y[0] + math.sin(ang_h) * rad_h,
                    ambient_temp, sun_intensity, sun_x, sun_y, env_objects
                ) + huddle_warmth
                inputs[idx_h] = min(1.0, (t_s - 25.0) / 25.0) if t_s > 25.0 else 0.0
        for c_i in range(n_cold):
            idx_c = int(sensor_meta[2 + c_i, 0])
            if 0 <= idx_c < len(inputs):
                ang_c = worm_angle[0] + sensor_meta[2 + c_i, 1]
                rad_c = head_radius * sensor_meta[2 + c_i, 2]
                t_s = local_temperature_at(
                    worm_x[0] + math.cos(ang_c) * rad_c,
                    worm_y[0] + math.sin(ang_c) * rad_c,
                    ambient_temp, sun_intensity, sun_x, sun_y, env_objects
                ) + huddle_warmth
                inputs[idx_c] = min(1.0, (20.0 - t_s) / 20.0) if t_s < 20.0 else 0.0
    else:
        effective_temp = ambient_temp
        if ambient_temp < 20.0:
            # Nocturnal thermoregulatory social huddling with nearby conspecific bots (<= 60 px)
            huddle_score = 0.0
            for hb_i in range(len(bots_x)):
                if bots_active[hb_i]:
                    hdx = worm_x[0] - bots_x[hb_i]
                    hdy = worm_y[0] - bots_y[hb_i]
                    hdist_sq = (hdx * hdx) + (hdy * hdy)
                    if hdist_sq < 3600.0:
                        huddle_score += (1.0 - (math.sqrt(hdist_sq) / 60.0))
            if huddle_score > 0.0:
                effective_temp = ambient_temp + ((20.0 - ambient_temp) * min(0.85, 0.55 * huddle_score))
        if env_objects is not None:
            env_objects[25, 3] = effective_temp
        calculate_thermal_sensors(effective_temp, inputs, hot_sensor_indices, cold_sensor_indices)

    # Left Eye (64 nodes starting at index 0, looking 30 degrees left)
    calculate_retinotopic_vision(
        worm_x[0], worm_y[0], worm_angle[0], -30.0, 60.0, 8, 8, 0,
        foods_x, foods_y, foods_active, 5.0,
        birds_x, birds_y, birds_active, 8.0,
        env_width, env_height, inputs,
        sun_x, sun_y, sun_intensity,
        birds_state,
        bots_x, bots_y, bots_active, 8.0,
        env_objects, foods_meta
    )

    # Right Eye (64 nodes starting at index 256, looking 30 degrees right)
    calculate_retinotopic_vision(
        worm_x[0], worm_y[0], worm_angle[0], 30.0, 60.0, 8, 8, 256,
        foods_x, foods_y, foods_active, 5.0,
        birds_x, birds_y, birds_active, 8.0,
        env_width, env_height, inputs,
        sun_x, sun_y, sun_intensity,
        birds_state,
        bots_x, bots_y, bots_active, 8.0,
        env_objects, foods_meta
    )


    return (
        is_dead, death_reason_code, meal_triggered, touch_l, touch_r, pain_l, pain_r, bird_attacking,
        eye_l_activation, eye_r_activation, sun_x, sun_y, sun_intensity, inputs
    )
