import numpy as np
import math
from numba import njit

@njit(fastmath=True, nogil=True)
def calculate_retinotopic_vision(
    worm_x, worm_y, worm_angle,
    eye_offset_angle_deg, fov_deg, res_x, res_y, start_node_idx,
    foods_x, foods_y, foods_active, food_radius,
    birds_x, birds_y, birds_active, bird_radius,
    env_width, env_height,
    inputs
):

    # Guard against disabled eye, unmapped node, or non-positive resolution
    if start_node_idx < 0 or res_x <= 0 or res_y <= 0:
        return

    """
    Casts a 3D grid of rays from the organism's eye to simulate retinotopic vision.
    Writes a flattened 1D array of 64 intensity values directly into the brain's input matrix.
    
    Intensity/Color Mapping for the Neural Network:
    - 0.00 : Sky (Empty Void)
    - 0.10 -> 0.30 : Ground Plane (Distance Gradient)
    - 0.40 -> 0.60 : Glass Walls (Distance Gradient)
    - 0.80 -> 1.00 : Food/Predator Spheres (Distance Gradient)
    """

    # 1. 3D Camera Setup
    camera_z = 5.0  # Height of the worm's eye off the ground
    wall_height = 20.0  # ---> NEW: Uniform physical height of the arena walls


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

    # Field of View calculations (Protected against zero-division)
    fov_rad = fov_deg * math.pi / 180.0
    half_width = math.tan(fov_rad / 2.0)
    aspect_ratio = float(res_x) / float(res_y) if res_y > 0 else 1.0
    half_height = half_width / max(1e-4, aspect_ratio)

    # Squared radii for fast sphere intersection (Algebraic approach)
    food_rad_sq = food_radius * food_radius
    bird_rad_sq = bird_radius * bird_radius

    # 2. Raycast Loop (Iterating over the pixels)
    for iy in range(res_y):
        for ix in range(res_x):
            # Calculate Normalized Device Coordinates (u, v) between -1.0 and 1.0
            # Guard against division by zero when single-dimension resolution is 1
            if res_x > 1:
                u = (float(ix) / float(res_x - 1)) * 2.0 - 1.0
            else:
                u = 0.0

            if res_y > 1:
                v = 1.0 - (float(iy) / float(res_y - 1)) * 2.0
            else:
                v = 0.0
            
            # Calculate Ray Direction Vector
            dir_x = fwd_x + (u * half_width * right_x) + (v * half_height * up_x)
            dir_y = fwd_y + (u * half_width * right_y) + (v * half_height * up_y)
            dir_z = fwd_z + (u * half_width * right_z) + (v * half_height * up_z)
            
            # Normalize Ray Direction safely
            dir_mag = math.sqrt(dir_x**2 + dir_y**2 + dir_z**2)
            if dir_mag > 1e-9:
                dir_x /= dir_mag
                dir_y /= dir_mag
                dir_z /= dir_mag
            else:
                dir_x = fwd_x
                dir_y = fwd_y
                dir_z = fwd_z
            
            min_t = 99999.0
            hit_type = 0 # 0=Sky, 1=Ground, 2=Wall, 3=Food, 4=Bird
            
            # --- A. GROUND PLANE INTERSECTION (Z = 0) ---
            if dir_z < -0.0001:
                t_ground = -camera_z / dir_z
                if t_ground > 0.0 and t_ground < min_t:
                    min_t = t_ground
                    hit_type = 1
                    
            # --- A. GROUND PLANE INTERSECTION (Z = 0) ---
            if dir_z < -0.0001:
                t_ground = -camera_z / dir_z
                if t_ground > 0.0 and t_ground < min_t:
                    min_t = t_ground
                    hit_type = 1
                    
            # --- B. WALL INTERSECTIONS (X=0, X=W, Y=0, Y=H) ---
            if dir_x > 0.0001:
                t_wall = (env_width - worm_x) / dir_x
                if t_wall > 0.0 and t_wall < min_t:
                    hit_z = camera_z + (t_wall * dir_z)
                    if hit_z <= wall_height:  # Only register hit if below the wall's top edge
                        min_t = t_wall
                        hit_type = 2
                        
            elif dir_x < -0.0001:
                t_wall = -worm_x / dir_x
                if t_wall > 0.0 and t_wall < min_t:
                    hit_z = camera_z + (t_wall * dir_z)
                    if hit_z <= wall_height:
                        min_t = t_wall
                        hit_type = 2
                    
            if dir_y > 0.0001:
                t_wall = (env_height - worm_y) / dir_y
                if t_wall > 0.0 and t_wall < min_t:
                    hit_z = camera_z + (t_wall * dir_z)
                    if hit_z <= wall_height:
                        min_t = t_wall
                        hit_type = 2
                        
            elif dir_y < -0.0001:
                t_wall = -worm_y / dir_y
                if t_wall > 0.0 and t_wall < min_t:
                    hit_z = camera_z + (t_wall * dir_z)
                    if hit_z <= wall_height:
                        min_t = t_wall
                        hit_type = 2
                    
            # --- C. FOOD SPHERE INTERSECTION ---
            num_foods = min(len(foods_x), len(foods_y), len(foods_active))
            for f in range(num_foods):
                if foods_active[f]:
                    # Vector from Ray Origin to Sphere Center (Sphere rests on ground)
                    lx = foods_x[f] - worm_x
                    ly = foods_y[f] - worm_y
                    lz = food_radius - camera_z
                    
                    t_ca = (lx * dir_x) + (ly * dir_y) + (lz * dir_z)
                    if t_ca > 0.0:
                        d_sq = (lx**2 + ly**2 + lz**2) - (t_ca**2)
                        if d_sq <= food_rad_sq:
                            t_hc = math.sqrt(max(0.0, food_rad_sq - d_sq))
                            t_0 = t_ca - t_hc
                            if t_0 > 0.0 and t_0 < min_t:
                                min_t = t_0
                                hit_type = 3
                                
            # --- D. BIRD/PREDATOR SPHERE INTERSECTION ---
            num_birds = min(len(birds_x), len(birds_y), len(birds_active))
            for b in range(num_birds):
                if birds_active[b]:
                    lx = birds_x[b] - worm_x
                    ly = birds_y[b] - worm_y
                    lz = bird_radius - camera_z
                    
                    t_ca = (lx * dir_x) + (ly * dir_y) + (lz * dir_z)
                    if t_ca > 0.0:
                        d_sq = (lx**2 + ly**2 + lz**2) - (t_ca**2)
                        if d_sq <= bird_rad_sq:
                            t_hc = math.sqrt(max(0.0, bird_rad_sq - d_sq))
                            t_0 = t_ca - t_hc
                            if t_0 > 0.0 and t_0 < min_t:
                                min_t = t_0
                                hit_type = 4

            # 3. Translate Ray Collision into Neural Input (0.0 to 1.0)
            node_index = start_node_idx + ix + (iy * res_x)
            # Strictly prevent writing to negative or overflow indices
            if node_index < 0 or node_index >= len(inputs):
                continue
                
            intensity = 0.0
            if hit_type == 0:
                # Sky
                intensity = 0.0 
            elif hit_type == 1:
                # Ground (Fades 0.3 down to 0.1 at distance)
                intensity = 0.1 + 0.2 * (1.0 / (1.0 + (min_t / 100.0)))
            elif hit_type == 2:
                # Glass Walls (Fades 0.6 down to 0.4)
                intensity = 0.4 + 0.2 * (1.0 / (1.0 + (min_t / 100.0)))
            elif hit_type == 4:
                # Bird (Danger! Spikes specific frequency 0.6 to 0.8)
                intensity = 0.6 + 0.2 * (1.0 / (1.0 + (min_t / 50.0)))
            elif hit_type == 3:
                # Food (Glows bright 0.8 to 1.0)
                intensity = 0.8 + 0.2 * (1.0 / (1.0 + (min_t / 50.0)))
                
            inputs[node_index] = intensity
