import numpy as np
import math
from core.physics_engine import physics_step

def test_feeding_ontogenetic_stages():
    print("Testing Feeding Mechanics across Ontogenetic Stages...")
    
    # Environment Setup
    env_width = 800.0
    env_height = 800.0
    max_life_frames = 5000
    p_eat_dist = 25.0
    env_params = np.array([
        50.0,   # 0: p_smell_falloff
        p_eat_dist, # 1: p_eat_dist
        10.0,   # 2: p_bird_kill
        300.0,  # 3: p_bird_aware
        0.001,  # 4: cycle_speed
        300.0,  # 5: orbit_radius
        20.0,   # 6: base_temp
        10.0    # 7: temp_amplitude
    ], dtype=np.float64)
    speed_array = np.zeros(2, dtype=np.float64)
    sun_intensity = 0.5
    
    # Empty / Dummy Arrays for morphology and sensors
    food_sensor_nodes = np.zeros(0, dtype=np.int32)
    food_sensor_angles = np.zeros(0, dtype=np.float64)
    food_sensor_radii = np.zeros(0, dtype=np.float64)

    bird_sensor_nodes = np.zeros(0, dtype=np.int32)
    bird_sensor_angles = np.zeros(0, dtype=np.float64)
    bird_sensor_radii = np.zeros(0, dtype=np.float64)

    bots_sensor_nodes = np.zeros(0, dtype=np.int32)
    bots_sensor_angles = np.zeros(0, dtype=np.float64)
    bots_sensor_radii = np.zeros(0, dtype=np.float64)

    hot_sensor_indices = np.zeros(0, dtype=np.int32)
    cold_sensor_indices = np.zeros(0, dtype=np.int32)
    ambient_temp = 20.0

    tactile_sensor_nodes = np.zeros(0, dtype=np.int32)
    tactile_sensor_angles = np.zeros(0, dtype=np.float64)
    tactile_sensor_radii = np.zeros(0, dtype=np.float64)

    birds_active = np.zeros(0, dtype=np.bool_)
    birds_x = np.zeros(0, dtype=np.float64)
    birds_y = np.zeros(0, dtype=np.float64)
    birds_vx = np.zeros(0, dtype=np.float64)
    birds_vy = np.zeros(0, dtype=np.float64)
    birds_state = np.zeros(0, dtype=np.int32)
    birds_timer = np.zeros(0, dtype=np.int32)

    bots_active = np.zeros(0, dtype=np.bool_)
    bots_x = np.zeros(0, dtype=np.float64)
    bots_y = np.zeros(0, dtype=np.float64)

    physio_dna = np.zeros(20, dtype=np.float64)
    physio_dna[18] = 150.0  # Embryonic Duration (Frames)
    physio_dna[19] = 800.0  # Juvenile Duration (Frames)

    head_radius = 8.0

    def run_step(frames_lived, bite_pwr, has_bite, dna=None):
        active_dna = physio_dna if dna is None else dna
        worm_x = np.array([400.0], dtype=np.float64)
        worm_y = np.array([400.0], dtype=np.float64)
        worm_angle = np.array([0.0], dtype=np.float64) # facing East (along +x)
        stomach = np.array([500.0], dtype=np.float64)
        max_stomach = 2000.0
        worm_health = np.array([100.0], dtype=np.float64)
        motor_l = 0.0
        motor_r = 0.0
        
        # Place 1 food directly in front of mouth (dx = 10.0, dy = 0.0, dist = 10.0 < p_eat_dist)
        foods_x = np.array([410.0], dtype=np.float64)
        foods_y = np.array([400.0], dtype=np.float64)
        foods_active = np.array([True], dtype=np.bool_)

        inputs = np.zeros(32, dtype=np.float64)

        (
            is_dead, death_reason_code, meal_triggered,
            touch_l, touch_r, pain_l, pain_r, bird_attacking,
            eye_l_activation, eye_r_activation, sun_x, sun_y, sun_intensity_out, inputs_out
        ) = physics_step(
            True, frames_lived,
            motor_l, motor_r,
            worm_x, worm_y, worm_angle, stomach, max_stomach, worm_health,
            foods_x, foods_y, foods_active,
            birds_active, birds_x, birds_y,
            birds_vx, birds_vy, birds_state, birds_timer,
            bots_active, bots_x, bots_y,
            env_width, env_height, max_life_frames,
            env_params, speed_array, sun_intensity,
            inputs,
            head_radius,
            food_sensor_nodes, food_sensor_angles, food_sensor_radii,
            bird_sensor_nodes, bird_sensor_angles, bird_sensor_radii,
            bots_sensor_nodes, bots_sensor_angles, bots_sensor_radii,
            hot_sensor_indices, cold_sensor_indices, ambient_temp,
            tactile_sensor_nodes, tactile_sensor_angles, tactile_sensor_radii,
            bite_pwr, has_bite, active_dna
        )
        food_respawned = bool(foods_active[0] and (foods_x[0] != 410.0 or foods_y[0] != 400.0))
        food_untouched = bool(foods_active[0] and foods_x[0] == 410.0 and foods_y[0] == 400.0)
        return meal_triggered, food_respawned, food_untouched

    # --- 1. Embryonic Stage (< physio_dna[18]=150 frames) ---
    # With bite actuator present, passive telekinetic absorption is blocked (sustained by starting yolk)
    meal, respawned, untouched = run_step(frames_lived=50, bite_pwr=0.0, has_bite=True)
    assert not meal and untouched, "Embryo with bite actuator must NOT feed passively on contact"
    print("  ✅ Stage 1 Embryo (frame 50, bite=0.00): Telekinetic feeding blocked; requires active bite or yolk reserve.")

    meal, respawned, untouched = run_step(frames_lived=50, bite_pwr=0.15, has_bite=True)
    assert meal and respawned, "Embryo with active bite (>0.08) can consume food pellets and respawn them"
    print("  ✅ Stage 1 Embryo (frame 50, bite=0.15): Active bite consumes and respawns food.")

    meal, respawned, untouched = run_step(frames_lived=50, bite_pwr=0.0, has_bite=False)
    assert meal and respawned, "Jawless embryo feeds passively on contact"
    print("  ✅ Stage 1 Embryo (frame 50, has_bite=False): Jawless passive contact feeding permitted.")

    # --- 2. Juvenile Stage (150 <= frames_lived < 950) ---
    # 2a. Without bite actuation (bite_power = 0.0, has_bite = True) -> CANNOT EAT
    meal, respawned, untouched = run_step(frames_lived=200, bite_pwr=0.0, has_bite=True)
    assert not meal and untouched, "Juvenile must NOT feed passively if has_bite=True"
    print("  ✅ Stage 2 Juvenile (frame 200, bite=0.00): Passive feeding blocked.")

    # 2b. Insufficient bite actuation (bite_power = 0.05 <= 0.08, has_bite = True) -> CANNOT EAT
    meal, respawned, untouched = run_step(frames_lived=200, bite_pwr=0.05, has_bite=True)
    assert not meal and untouched, "Juvenile must exceed bite threshold 0.08"
    print("  ✅ Stage 2 Juvenile (frame 200, bite=0.05): Weak bite blocked (<= 0.08).")

    # 2c. Active bite actuation (bite_power = 0.15 > 0.08, has_bite = True) -> EATS!
    meal, respawned, untouched = run_step(frames_lived=200, bite_pwr=0.15, has_bite=True)
    assert meal and respawned, "Juvenile with bite_power > 0.08 should eat and respawn food"
    print("  ✅ Stage 2 Juvenile (frame 200, bite=0.15): Active bite successfully consumes & respawns food.")

    # 2d. Organism without bite actuator (has_bite = False) -> Graceful passive fallback
    meal, respawned, untouched = run_step(frames_lived=200, bite_pwr=0.0, has_bite=False)
    assert meal and respawned, "Organism without bite actuator should feed without jaw"
    print("  ✅ Stage 2 Juvenile (frame 200, has_bite=False): Fallback feeding allowed.")

    # --- 3. Adult Stage (frames_lived >= 950) ---
    # 3a. Adult without bite -> CANNOT EAT
    meal, respawned, untouched = run_step(frames_lived=1000, bite_pwr=0.0, has_bite=True)
    assert not meal and untouched, "Adult must NOT feed passively"
    print("  ✅ Stage 3 Adult (frame 1000, bite=0.00): Passive feeding blocked.")

    # 3b. Adult with bite -> EATS!
    meal, respawned, untouched = run_step(frames_lived=1000, bite_pwr=0.20, has_bite=True)
    assert meal and respawned, "Adult with bite_power > 0.08 should eat and respawn food"
    print("  ✅ Stage 3 Adult (frame 1000, bite=0.20): Active bite successfully consumes & respawns food.")

    # --- 4. MMO & In-Vita Consistency (Anti-Neoteny Immunity) ---
    # Even with prolonged embryonic gene (Gene 18 = 300.0 frames), organism with bite actuator
    # must actively bite to eat, eliminating divergence between local training and server.py!
    prolonged_dna = physio_dna.copy()
    prolonged_dna[18] = 300.0
    meal, respawned, untouched = run_step(frames_lived=200, bite_pwr=0.0, has_bite=True, dna=prolonged_dna)
    assert not meal and untouched, "Prolonged embryo (p_embryo=300) with jaw must NOT feed passively"
    print("  ✅ Anti-Neoteny Immunity (Gene 18=300, frame 200, bite=0.00): Passive bypass blocked; MMO consistency verified.")

    meal, respawned, untouched = run_step(frames_lived=200, bite_pwr=0.15, has_bite=True, dna=prolonged_dna)
    assert meal and respawned, "Prolonged embryo with active bite (>0.08) feeds and respawns food"
    print("  ✅ Anti-Neoteny Immunity (Gene 18=300, frame 200, bite=0.15): Active bite eats cleanly.")

    print("\n🎉 ALL ONTOGENETIC FEEDING MECHANICS TESTS PASSED!")

if __name__ == "__main__":
    test_feeding_ontogenetic_stages()
