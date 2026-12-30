# core/vision_engine.py
# Numba-Compiled 3D Retinotopic Raycaster with Albedo Shading & Solar Shadow Rays
# Strictly uses Python # comments throughout.
import math
import numpy as np
from numba import njit


@njit(fastmath=True, nogil=True, cache=True)
def _cast_shadow_ray(
    hx, hy, hz,
    ls_x, ls_y, ls_z, sun_dist,
    wall_height, env_width, env_height,
    birds_x, birds_y, birds_active, bird_rad_sq, birds_state,
    foods_x, foods_y, foods_active, food_radius, food_rad_sq,
    bots_x, bots_y, bots_active, bot_radius, bot_rad_sq,
    ignore_type, ignore_idx,
    bird_radius=8.0,
    active_bird_mask=np.uint64(0),
    active_bot_mask=np.uint64(0),
    active_food_mask=np.uint64(0),
    use_masks=False,
    env_objects=None,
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

    has_lz = (ls_z > 1e-4)
    inv_ls_z = (1.0 / ls_z) if has_lz else 0.0

    # 1. Check Avian Predator Shadows (Highest priority threat cue on the ground)
    num_birds = min(len(birds_x), len(birds_y), len(birds_active))
    if (not use_masks) or active_bird_mask != np.uint64(0) or num_birds > 64:
        max_b_top = 35.0 - oz + bird_radius
        if (not has_lz) or max_b_top >= 0.0:
            max_bird_reach = ((max_b_top * inv_ls_z) + bird_radius + 1e-3) if has_lz else 1e30
            for b in range(num_birds):
                if birds_active[b] and not (ignore_type == 4 and ignore_idx == b):
                    dx = birds_x[b] - ox
                    dy = birds_y[b] - oy
                    if dx <= max_bird_reach and dx >= -max_bird_reach and dy <= max_bird_reach and dy >= -max_bird_reach:
                        bird_z = 35.0
                        if birds_state is not None:
                            if b < len(birds_state) and birds_state[b] == 2:
                                bird_z = 12.0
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
        if (not use_masks) or active_bot_mask != np.uint64(0) or num_bots > 64:
            dz_bot = bot_radius - oz
            max_k_top = dz_bot + bot_radius
            if (not has_lz) or max_k_top >= 0.0:
                max_bot_reach = ((max_k_top * inv_ls_z) + bot_radius + 1e-3) if has_lz else 1e30
                for k in range(num_bots):
                    if bots_active[k] and not (ignore_type == 5 and ignore_idx == k):
                        dx = bots_x[k] - ox
                        dy = bots_y[k] - oy
                        if dx <= max_bot_reach and dx >= -max_bot_reach and dy <= max_bot_reach and dy >= -max_bot_reach:
                            t_ca = (dx * ls_x) + (dy * ls_y) + (dz_bot * ls_z)
                            if 0.0 < t_ca < sun_dist:
                                d_sq = (dx * dx + dy * dy + dz_bot * dz_bot) - (t_ca * t_ca)
                                if d_sq <= bot_rad_sq:
                                    return 0.35

    # 4. Check Food Pellet Shadows
    num_foods = min(len(foods_x), len(foods_y), len(foods_active))
    if (not use_masks) or active_food_mask != np.uint64(0) or num_foods > 64:
        dz_food = food_radius - oz
        max_f_top = dz_food + food_radius
        if (not has_lz) or max_f_top >= 0.0:
            max_food_reach = ((max_f_top * inv_ls_z) + food_radius + 1e-3) if has_lz else 1e30
            for f in range(num_foods):
                if foods_active[f] and not (ignore_type == 3 and ignore_idx == f):
                    dx = foods_x[f] - ox
                    dy = foods_y[f] - oy
                    if dx <= max_food_reach and dx >= -max_food_reach and dy <= max_food_reach and dy >= -max_food_reach:
                        t_ca = (dx * ls_x) + (dy * ls_y) + (dz_food * ls_z)
                        if 0.0 < t_ca < sun_dist:
                            d_sq = (dx * dx + dy * dy + dz_food * dz_food) - (t_ca * t_ca)
                            if d_sq <= food_rad_sq:
                                return 0.35

    # 5. Check Rock Obstacle Shadows (cool boulder shade = 0.25)
    if env_objects is not None:
        for r_i in range(6):
            if env_objects[6 + r_i, 4] > 0.5 and not (ignore_type == 6 and ignore_idx == r_i):
                obs_r = env_objects[6 + r_i, 2]
                obs_cz = 0.45 * obs_r
                dx = env_objects[6 + r_i, 0] - ox
                dy = env_objects[6 + r_i, 1] - oy
                dz = obs_cz - oz
                t_ca = (dx * ls_x) + (dy * ls_y) + (dz * ls_z)
                if 0.0 < t_ca < sun_dist:
                    d_sq = (dx * dx + dy * dy + dz * dz) - (t_ca * t_ca)
                    if d_sq <= (obs_r * obs_r):
                        return 0.25

    return 1.0


@njit(fastmath=True, nogil=True, cache=True)
def calculate_retinotopic_vision(
    worm_x, worm_y, worm_angle,
    eye_offset_angle_deg, fov_deg, res_x, res_y, start_node_idx,
    foods_x, foods_y, foods_active, food_radius,
    birds_x, birds_y, birds_active, bird_radius,
    env_width, env_height,
    inputs,
    sun_x=500.0, sun_y=400.0, sun_intensity=1.0,
    birds_state=None,
    bots_x=None, bots_y=None, bots_active=None, bot_radius=8.0,
    env_objects=None, foods_meta=None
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

    # Analytic photoreceptor receptive-field half-tangent (circumscribed Voronoi cone covering
    # 100% of the 2D visual field including diagonal corners between adjacent pixels, zero blind cracks).
    half_pixel_tan = 1.4142135623730951 * (half_width / float(max(1, res_x - 1)))

    # Squared radii for fast sphere intersections
    food_rad_sq = food_radius * food_radius
    bird_rad_sq = bird_radius * bird_radius
    bot_rad_sq = bot_radius * bot_radius

    num_foods = min(len(foods_x), len(foods_y), len(foods_active))
    num_birds = min(len(birds_x), len(birds_y), len(birds_active))
    num_bots = 0
    if bots_x is not None and bots_y is not None and bots_active is not None:
        num_bots = min(len(bots_x), len(bots_y), len(bots_active))

    # 1B. Eye-Space Frustum Pre-Culling (Zero-Allocation uint64 Bitmasks)
    # Evaluates each entity once per eye instead of res_x * res_y (64x) times per eye.
    hw_norm = math.sqrt(1.0 + (half_width * half_width))
    hh_norm = math.sqrt(1.0 + (half_height * half_height))
    inv_food_rad = 1.0 / max(1e-4, food_radius)
    inv_bird_rad = 1.0 / max(1e-4, bird_radius)
    inv_bot_rad = 1.0 / max(1e-4, bot_radius)

    active_food_mask = np.uint64(0)
    vis_food_mask = np.uint64(0)
    vis_food_min = 64
    vis_food_max = -1
    food_limit = min(num_foods, 64)
    lz_food = food_radius - camera_z
    for f in range(food_limit):
        if foods_active[f]:
            bit = np.uint64(1) << np.uint64(f)
            active_food_mask |= bit
            lx = foods_x[f] - worm_x
            ly = foods_y[f] - worm_y
            ef = (lx * fwd_x) + (ly * fwd_y)
            er = (lx * right_x) + (ly * right_y)
            abs_er = abs(er)
            abs_eu = abs(lz_food)
            if (ef + (half_width * abs_er) + (half_height * abs_eu)) > 0.0:
                dist = math.sqrt((lx * lx) + (ly * ly) + (lz_food * lz_food))
                r_eff = food_radius + (dist * half_pixel_tan) + 1e-4
                if (abs_er - (half_width * ef)) <= (r_eff * hw_norm) and (abs_eu - (half_height * ef)) <= (r_eff * hh_norm):
                    vis_food_mask |= bit
                    if f < vis_food_min:
                        vis_food_min = f
                    vis_food_max = f

    active_bird_mask = np.uint64(0)
    vis_bird_mask = np.uint64(0)
    vis_bird_min = 64
    vis_bird_max = -1
    bird_limit = min(num_birds, 64)
    for b in range(bird_limit):
        if birds_active[b]:
            bit = np.uint64(1) << np.uint64(b)
            active_bird_mask |= bit
            bird_z = 35.0
            if birds_state is not None:
                if b < len(birds_state) and birds_state[b] == 2:
                    bird_z = 12.0
            lx = birds_x[b] - worm_x
            ly = birds_y[b] - worm_y
            lz = bird_z - camera_z
            ef = (lx * fwd_x) + (ly * fwd_y)
            er = (lx * right_x) + (ly * right_y)
            abs_er = abs(er)
            abs_eu = abs(lz)
            if (ef + (half_width * abs_er) + (half_height * abs_eu)) > 0.0:
                dist = math.sqrt((lx * lx) + (ly * ly) + (lz * lz))
                r_eff = bird_radius + (dist * half_pixel_tan) + 1e-4
                if (abs_er - (half_width * ef)) <= (r_eff * hw_norm) and (abs_eu - (half_height * ef)) <= (r_eff * hh_norm):
                    vis_bird_mask |= bit
                    if b < vis_bird_min:
                        vis_bird_min = b
                    vis_bird_max = b

    active_bot_mask = np.uint64(0)
    vis_bot_mask = np.uint64(0)
    vis_bot_min = 64
    vis_bot_max = -1
    if bots_x is not None and bots_y is not None and bots_active is not None:
        bot_limit = min(num_bots, 64)
        lz_bot = bot_radius - camera_z
        for k in range(bot_limit):
            if bots_active[k]:
                bit = np.uint64(1) << np.uint64(k)
                active_bot_mask |= bit
                lx = bots_x[k] - worm_x
                ly = bots_y[k] - worm_y
                ef = (lx * fwd_x) + (ly * fwd_y)
                er = (lx * right_x) + (ly * right_y)
                abs_er = abs(er)
                abs_eu = abs(lz_bot)
                if (ef + (half_width * abs_er) + (half_height * abs_eu)) > 0.0:
                    dist = math.sqrt((lx * lx) + (ly * ly) + (lz_bot * lz_bot))
                    r_eff = bot_radius + (dist * half_pixel_tan) + 1e-4
                    if (abs_er - (half_width * ef)) <= (r_eff * hw_norm) and (abs_eu - (half_height * ef)) <= (r_eff * hh_norm):
                        vis_bot_mask |= bit
                        if k < vis_bot_min:
                            vis_bot_min = k
                        vis_bot_max = k

    has_food_overflow = (num_foods > 64)
    has_bird_overflow = (num_birds > 64)
    has_bot_overflow = (num_bots > 64)
    check_foods = (vis_food_mask != np.uint64(0)) or has_food_overflow
    check_birds = (vis_bird_mask != np.uint64(0)) or has_bird_overflow
    check_bots = (vis_bot_mask != np.uint64(0)) or has_bot_overflow

    # Pre-cull Priority 4 Rock Obstacles (rows 6..11) and Carryable Pebbles (rows 19..24)
    vis_obs_mask = np.uint64(0)
    vis_peb_mask = np.uint64(0)
    has_burrows = False
    carried_peb = -1
    if env_objects is not None:
        carried_peb = int(env_objects[25, 0])
        for r_i in range(6):
            if env_objects[6 + r_i, 4] > 0.5:
                obs_r = env_objects[6 + r_i, 2]
                lz_o = (0.45 * obs_r) - camera_z
                lx = env_objects[6 + r_i, 0] - worm_x
                ly = env_objects[6 + r_i, 1] - worm_y
                ef = (lx * fwd_x) + (ly * fwd_y)
                er = (lx * right_x) + (ly * right_y)
                abs_er = abs(er)
                abs_eu = abs(lz_o)
                if (ef + (half_width * abs_er) + (half_height * abs_eu)) > 0.0:
                    dist = math.sqrt((lx * lx) + (ly * ly) + (lz_o * lz_o))
                    r_eff = obs_r + (dist * half_pixel_tan) + 1e-4
                    if (abs_er - (half_width * ef)) <= (r_eff * hw_norm) and (abs_eu - (half_height * ef)) <= (r_eff * hh_norm):
                        vis_obs_mask |= (np.uint64(1) << np.uint64(r_i))
        for p_i in range(6):
            if p_i != carried_peb and env_objects[19 + p_i, 4] > 0.5:
                peb_r = env_objects[19 + p_i, 2]
                if peb_r <= 0.0:
                    peb_r = 4.5
                lz_p = peb_r - camera_z
                lx = env_objects[19 + p_i, 0] - worm_x
                ly = env_objects[19 + p_i, 1] - worm_y
                ef = (lx * fwd_x) + (ly * fwd_y)
                er = (lx * right_x) + (ly * right_y)
                abs_er = abs(er)
                abs_eu = abs(lz_p)
                if (ef + (half_width * abs_er) + (half_height * abs_eu)) > 0.0:
                    dist = math.sqrt((lx * lx) + (ly * ly) + (lz_p * lz_p))
                    r_eff = peb_r + (dist * half_pixel_tan) + 1e-4
                    if (abs_er - (half_width * ef)) <= (r_eff * hw_norm) and (abs_eu - (half_height * ef)) <= (r_eff * hh_norm):
                        vis_peb_mask |= (np.uint64(1) << np.uint64(p_i))
        for b_i in range(3):
            if env_objects[16 + b_i, 4] > 0.5:
                has_burrows = True
                break
    check_obs = (vis_obs_mask != np.uint64(0))
    check_pebs = (vis_peb_mask != np.uint64(0))

    sky_intensity = 0.02 + (0.98 * sun_int)
    ambient_light = 0.04 + (0.26 * sun_int)

    # 2. Raycast Loop (Iterating over the retinal grid)
    for iy in range(res_y):
        if res_y > 1:
            v = 1.0 - (float(iy) / float(res_y - 1)) * 2.0
        else:
            v = 0.0
        vh = v * half_height

        for ix in range(res_x):
            if res_x > 1:
                u = (float(ix) / float(res_x - 1)) * 2.0 - 1.0
            else:
                u = 0.0
            uw = u * half_width

            # Ray Direction Vector
            dir_x = fwd_x + (uw * right_x) + (vh * up_x)
            dir_y = fwd_y + (uw * right_y) + (vh * up_y)
            dir_z = fwd_z + (uw * right_z) + (vh * up_z)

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
            wall_t = 99999.0
            hit_type = 0   # 0=Sky, 1=Ground, 2=Wall, 3=Food, 4=Bird, 5=Bot
            hit_idx = -1
            nx, ny, nz = 0.0, 0.0, 1.0
            center_x, center_y, center_z, hit_inv_rad = 0.0, 0.0, 0.0, 1.0

            # Track nearest sub-pixel sphere overlapping this photoreceptor's solid-angle cone
            sub_hit_type = 0
            sub_cov = 0.0
            sub_t = 99999.0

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
                if 0.0 < t_wall:
                    hit_z = camera_z + (t_wall * dir_z)
                    if 0.0 <= hit_z <= wall_height:
                        if t_wall < wall_t:
                            wall_t = t_wall
                        if t_wall < min_t:
                            min_t = t_wall
                            hit_type = 2
                            nx, ny, nz = -1.0, 0.0, 0.0
            elif dir_x < -0.0001:
                t_wall = -worm_x / dir_x
                if 0.0 < t_wall:
                    hit_z = camera_z + (t_wall * dir_z)
                    if 0.0 <= hit_z <= wall_height:
                        if t_wall < wall_t:
                            wall_t = t_wall
                        if t_wall < min_t:
                            min_t = t_wall
                            hit_type = 2
                            nx, ny, nz = 1.0, 0.0, 0.0

            if dir_y > 0.0001:
                t_wall = (env_height - worm_y) / dir_y
                if 0.0 < t_wall:
                    hit_z = camera_z + (t_wall * dir_z)
                    if 0.0 <= hit_z <= wall_height:
                        if t_wall < wall_t:
                            wall_t = t_wall
                        if t_wall < min_t:
                            min_t = t_wall
                            hit_type = 2
                            nx, ny, nz = 0.0, -1.0, 0.0
            elif dir_y < -0.0001:
                t_wall = -worm_y / dir_y
                if 0.0 < t_wall:
                    hit_z = camera_z + (t_wall * dir_z)
                    if 0.0 <= hit_z <= wall_height:
                        if t_wall < wall_t:
                            wall_t = t_wall
                        if t_wall < min_t:
                            min_t = t_wall
                            hit_type = 2
                            nx, ny, nz = 0.0, 1.0, 0.0

            # --- C. FOOD SPHERE INTERSECTION (Floor Level: Z = food_radius) ---
            if check_foods:
                if not has_food_overflow:
                    for f in range(vis_food_min, vis_food_max + 1):
                        if ((vis_food_mask >> np.uint64(f)) & np.uint64(1)) == np.uint64(0):
                            continue
                        lx = foods_x[f] - worm_x
                        ly = foods_y[f] - worm_y
                        t_ca = (lx * dir_x) + (ly * dir_y) + (lz_food * dir_z)
                        if t_ca > 0.0:
                            d_sq = (lx * lx + ly * ly + lz_food * lz_food) - (t_ca * t_ca)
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
                                    hit_inv_rad = inv_food_rad
                            elif t_ca < wall_t:
                                r_cone = t_ca * half_pixel_tan
                                r_sum = food_radius + r_cone
                                if d_sq < (r_sum * r_sum):
                                    d_perp = math.sqrt(max(0.0, d_sq))
                                    edge_taper = max(0.0, 1.0 - ((d_perp - food_radius) / max(1e-4, r_cone)))
                                    cov = math.sqrt(min(1.0, (2.0 * food_radius) / max(food_radius, r_cone)) * edge_taper)
                                    if cov > sub_cov or (cov > 0.0 and t_ca < sub_t and cov >= sub_cov * 0.85):
                                        sub_hit_type = 3
                                        sub_cov = cov
                                        sub_t = t_ca
                else:
                    for f in range(num_foods):
                        if f < 64:
                            if ((vis_food_mask >> np.uint64(f)) & np.uint64(1)) == np.uint64(0):
                                continue
                        elif not foods_active[f]:
                            continue
                        lx = foods_x[f] - worm_x
                        ly = foods_y[f] - worm_y
                        t_ca = (lx * dir_x) + (ly * dir_y) + (lz_food * dir_z)
                        if t_ca > 0.0:
                            d_sq = (lx * lx + ly * ly + lz_food * lz_food) - (t_ca * t_ca)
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
                                    hit_inv_rad = inv_food_rad
                            elif t_ca < wall_t:
                                r_cone = t_ca * half_pixel_tan
                                r_sum = food_radius + r_cone
                                if d_sq < (r_sum * r_sum):
                                    d_perp = math.sqrt(max(0.0, d_sq))
                                    edge_taper = max(0.0, 1.0 - ((d_perp - food_radius) / max(1e-4, r_cone)))
                                    cov = math.sqrt(min(1.0, (2.0 * food_radius) / max(food_radius, r_cone)) * edge_taper)
                                    if cov > sub_cov or (cov > 0.0 and t_ca < sub_t and cov >= sub_cov * 0.85):
                                        sub_hit_type = 3
                                        sub_cov = cov
                                        sub_t = t_ca

            # --- D. BIRD SPHERE INTERSECTION (Sky Level: Z = 35.0 cruising, 12.0 diving) ---
            if check_birds:
                if not has_bird_overflow:
                    for b in range(vis_bird_min, vis_bird_max + 1):
                        if ((vis_bird_mask >> np.uint64(b)) & np.uint64(1)) == np.uint64(0):
                            continue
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
                                    hit_inv_rad = inv_bird_rad
                            elif t_ca < wall_t:
                                r_cone = t_ca * half_pixel_tan
                                r_sum = bird_radius + r_cone
                                if d_sq < (r_sum * r_sum):
                                    d_perp = math.sqrt(max(0.0, d_sq))
                                    edge_taper = max(0.0, 1.0 - ((d_perp - bird_radius) / max(1e-4, r_cone)))
                                    cov = math.sqrt(min(1.0, (2.0 * bird_radius) / max(bird_radius, r_cone)) * edge_taper)
                                    if cov > sub_cov or (cov > 0.0 and t_ca < sub_t and cov >= sub_cov * 0.85):
                                        sub_hit_type = 4
                                        sub_cov = cov
                                        sub_t = t_ca
                else:
                    for b in range(num_birds):
                        if b < 64:
                            if ((vis_bird_mask >> np.uint64(b)) & np.uint64(1)) == np.uint64(0):
                                continue
                        elif not birds_active[b]:
                            continue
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
                                    hit_inv_rad = inv_bird_rad
                            elif t_ca < wall_t:
                                r_cone = t_ca * half_pixel_tan
                                r_sum = bird_radius + r_cone
                                if d_sq < (r_sum * r_sum):
                                    d_perp = math.sqrt(max(0.0, d_sq))
                                    edge_taper = max(0.0, 1.0 - ((d_perp - bird_radius) / max(1e-4, r_cone)))
                                    cov = math.sqrt(min(1.0, (2.0 * bird_radius) / max(bird_radius, r_cone)) * edge_taper)
                                    if cov > sub_cov or (cov > 0.0 and t_ca < sub_t and cov >= sub_cov * 0.85):
                                        sub_hit_type = 4
                                        sub_cov = cov
                                        sub_t = t_ca

            # --- E. BOT SPHERE INTERSECTION (Organism Level: Z = bot_radius) ---
            if check_bots and bots_active is not None and bots_x is not None and bots_y is not None:
                if not has_bot_overflow:
                    for k in range(vis_bot_min, vis_bot_max + 1):
                        if ((vis_bot_mask >> np.uint64(k)) & np.uint64(1)) == np.uint64(0):
                            continue
                        lx = bots_x[k] - worm_x
                        ly = bots_y[k] - worm_y
                        t_ca = (lx * dir_x) + (ly * dir_y) + (lz_bot * dir_z)
                        if t_ca > 0.0:
                            d_sq = (lx * lx + ly * ly + lz_bot * lz_bot) - (t_ca * t_ca)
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
                                    hit_inv_rad = inv_bot_rad
                            elif t_ca < wall_t:
                                r_cone = t_ca * half_pixel_tan
                                r_sum = bot_radius + r_cone
                                if d_sq < (r_sum * r_sum):
                                    d_perp = math.sqrt(max(0.0, d_sq))
                                    edge_taper = max(0.0, 1.0 - ((d_perp - bot_radius) / max(1e-4, r_cone)))
                                    cov = math.sqrt(min(1.0, (2.0 * bot_radius) / max(bot_radius, r_cone)) * edge_taper)
                                    if cov > sub_cov or (cov > 0.0 and t_ca < sub_t and cov >= sub_cov * 0.85):
                                        sub_hit_type = 5
                                        sub_cov = cov
                                        sub_t = t_ca
                else:
                    for k in range(num_bots):
                        if k < 64:
                            if ((vis_bot_mask >> np.uint64(k)) & np.uint64(1)) == np.uint64(0):
                                continue
                        elif not bots_active[k]:
                            continue
                        lx = bots_x[k] - worm_x
                        ly = bots_y[k] - worm_y
                        t_ca = (lx * dir_x) + (ly * dir_y) + (lz_bot * dir_z)
                        if t_ca > 0.0:
                            d_sq = (lx * lx + ly * ly + lz_bot * lz_bot) - (t_ca * t_ca)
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
                                    hit_inv_rad = inv_bot_rad
                            elif t_ca < wall_t:
                                r_cone = t_ca * half_pixel_tan
                                r_sum = bot_radius + r_cone
                                if d_sq < (r_sum * r_sum):
                                    d_perp = math.sqrt(max(0.0, d_sq))
                                    edge_taper = max(0.0, 1.0 - ((d_perp - bot_radius) / max(1e-4, r_cone)))
                                    cov = math.sqrt(min(1.0, (2.0 * bot_radius) / max(bot_radius, r_cone)) * edge_taper)
                                    if cov > sub_cov or (cov > 0.0 and t_ca < sub_t and cov >= sub_cov * 0.85):
                                        sub_hit_type = 5
                                        sub_cov = cov
                                        sub_t = t_ca

            # --- F. ROCK OBSTACLE DOMES (hit_type = 6) ---
            if env_objects is not None and check_obs:
                for r_i in range(6):
                    if ((vis_obs_mask >> np.uint64(r_i)) & np.uint64(1)) == np.uint64(0):
                        continue
                    obs_r = env_objects[6 + r_i, 2]
                    obs_cz = 0.45 * obs_r
                    obs_r_sq = obs_r * obs_r
                    lx = env_objects[6 + r_i, 0] - worm_x
                    ly = env_objects[6 + r_i, 1] - worm_y
                    lz_o = obs_cz - camera_z
                    t_ca = (lx * dir_x) + (ly * dir_y) + (lz_o * dir_z)
                    if t_ca > 0.0:
                        d_sq = (lx * lx + ly * ly + lz_o * lz_o) - (t_ca * t_ca)
                        if d_sq <= obs_r_sq:
                            t_hc = math.sqrt(max(0.0, obs_r_sq - d_sq))
                            t_0 = t_ca - t_hc
                            if 0.0 < t_0 < min_t:
                                min_t = t_0
                                hit_type = 6
                                hit_idx = r_i
                                center_x = env_objects[6 + r_i, 0]
                                center_y = env_objects[6 + r_i, 1]
                                center_z = obs_cz
                                hit_inv_rad = 1.0 / max(1e-4, obs_r)

            # --- G. CARRYABLE STONE PEBBLES (hit_type = 7) ---
            if env_objects is not None and check_pebs:
                for p_i in range(6):
                    if ((vis_peb_mask >> np.uint64(p_i)) & np.uint64(1)) == np.uint64(0):
                        continue
                    peb_r = env_objects[19 + p_i, 2]
                    if peb_r <= 0.0:
                        peb_r = 4.5
                    peb_r_sq = peb_r * peb_r
                    lx = env_objects[19 + p_i, 0] - worm_x
                    ly = env_objects[19 + p_i, 1] - worm_y
                    lz_p = peb_r - camera_z
                    t_ca = (lx * dir_x) + (ly * dir_y) + (lz_p * dir_z)
                    if t_ca > 0.0:
                        d_sq = (lx * lx + ly * ly + lz_p * lz_p) - (t_ca * t_ca)
                        if d_sq <= peb_r_sq:
                            t_hc = math.sqrt(max(0.0, peb_r_sq - d_sq))
                            t_0 = t_ca - t_hc
                            if 0.0 < t_0 < min_t:
                                min_t = t_0
                                hit_type = 7
                                hit_idx = p_i
                                center_x = env_objects[19 + p_i, 0]
                                center_y = env_objects[19 + p_i, 1]
                                center_z = peb_r
                                hit_inv_rad = 1.0 / max(1e-4, peb_r)
                        elif t_ca < wall_t and t_ca < min_t:
                            r_cone = t_ca * half_pixel_tan
                            r_sum = peb_r + r_cone
                            if d_sq < (r_sum * r_sum):
                                d_perp = math.sqrt(max(0.0, d_sq))
                                edge_taper = max(0.0, 1.0 - ((d_perp - peb_r) / max(1e-4, r_cone)))
                                cov = math.sqrt(min(1.0, (2.0 * peb_r) / max(peb_r, r_cone)) * edge_taper)
                                if cov > sub_cov or (cov > 0.0 and t_ca < sub_t and cov >= sub_cov * 0.85):
                                    sub_hit_type = 7
                                    sub_cov = cov
                                    sub_t = t_ca

            # 3. Compute Surface Normal, Solar Shadow Ray, and Reflected Luminance
            node_index = start_node_idx + ix + (iy * res_x)
            if node_index < 0 or node_index >= len(inputs):
                continue

            if hit_type == 0:
                # Sky dome: dark (0.02) at midnight, bright (1.00) at noon
                intensity = sky_intensity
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
                    if env_objects is not None and has_burrows:
                        for b_i in range(3):
                            if env_objects[16 + b_i, 4] > 0.5:
                                br = env_objects[16 + b_i, 2]
                                bx_d = hx - env_objects[16 + b_i, 0]
                                by_d = hy - env_objects[16 + b_i, 1]
                                d2_b = (bx_d * bx_d) + (by_d * by_d)
                                if d2_b < (br * br):
                                    rim_r = 0.78 * br
                                    albedo = 0.52 if d2_b >= (rim_r * rim_r) else 0.12
                                    break
                elif hit_type == 2:
                    albedo = 0.45  # Arena walls
                elif hit_type == 3:
                    albedo = 0.95  # Bright food pellet
                    if foods_meta is not None and 0 <= hit_idx < len(foods_meta):
                        if foods_meta[hit_idx, 0] > 1.5:
                            albedo = 0.80  # Hard-shelled nut (amber shell)
                        elif foods_meta[hit_idx, 1] > 1.5:
                            albedo = 0.88  # Chemotype B berry
                elif hit_type == 4:
                    albedo = 0.30  # Avian predator
                elif hit_type == 5:
                    albedo = 0.60  # Peer bot organism
                elif hit_type == 6:
                    albedo = 0.38  # Solid rock obstacle boulder
                else:
                    albedo = 0.72  # Carryable stone pebble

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
                            hit_type, hit_idx,
                            bird_radius,
                            active_bird_mask, active_bot_mask, active_food_mask, True,
                            env_objects
                        )
                        direct_sun = 0.70 * sun_int * shadow_factor * ndotl

                # Composite illumination: Starlight floor + diffuse sky scatter + direct shadowed sunlight
                light_total = ambient_light + direct_sun
                intensity = max(0.0, min(1.0, albedo * light_total))

            # Composite sub-pixel receptive-field sphere overlap over background (Sky/Ground/Wall)
            if hit_type < 3 and sub_hit_type >= 3 and sub_cov > 0.0 and sub_t < wall_t:
                if sub_hit_type == 3:
                    sub_albedo = 0.95
                    sub_direct = 0.55 * sun_int
                elif sub_hit_type == 4:
                    # Overhead bird viewed from below: dark backlit silhouette against sky
                    sub_albedo = 0.30
                    sub_direct = 0.12 * sun_int
                elif sub_hit_type == 7:
                    sub_albedo = 0.72
                    sub_direct = 0.48 * sun_int
                else:
                    sub_albedo = 0.60
                    sub_direct = 0.45 * sun_int
                sub_lum = max(0.0, min(1.0, sub_albedo * (ambient_light + sub_direct)))
                intensity = max(0.0, min(1.0, ((1.0 - sub_cov) * intensity) + (sub_cov * sub_lum)))

            inputs[node_index] = intensity
