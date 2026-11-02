# test_retinotopic_3d_raycaster.py
# Comprehensive Unit Test for Numba 3D Retinotopic Raycaster with Solar Shadows & Albedo
import numpy as np
import math
from core.vision_engine import calculate_retinotopic_vision, _cast_shadow_ray

def test_sky_dome_circadian():
    print("🔬 [Test 1] Testing Sky Dome Circadian Luminance...")
    inputs_noon = np.zeros(64, dtype=np.float64)
    inputs_midnight = np.zeros(64, dtype=np.float64)

    empty_f_x = np.zeros(0, dtype=np.float64)
    empty_f_y = np.zeros(0, dtype=np.float64)
    empty_f_act = np.zeros(0, dtype=np.bool_)
    empty_b_x = np.zeros(0, dtype=np.float64)
    empty_b_y = np.zeros(0, dtype=np.float64)
    empty_b_act = np.zeros(0, dtype=np.bool_)

    # High noon (sun_intensity = 1.0)
    calculate_retinotopic_vision(
        500.0, 500.0, 0.0, 0.0, 60.0, 8, 8, 0,
        empty_f_x, empty_f_y, empty_f_act, 5.0,
        empty_b_x, empty_b_y, empty_b_act, 8.0,
        1000.0, 1000.0, inputs_noon,
        500.0, 500.0, 1.0
    )
    # Midnight (sun_intensity = 0.0)
    calculate_retinotopic_vision(
        500.0, 500.0, 0.0, 0.0, 60.0, 8, 8, 0,
        empty_f_x, empty_f_y, empty_f_act, 5.0,
        empty_b_x, empty_b_y, empty_b_act, 8.0,
        1000.0, 1000.0, inputs_midnight,
        500.0, 500.0, 0.0
    )

    # Top row (iy = 0) looks upward into sky
    sky_noon = inputs_noon[0]
    sky_midnight = inputs_midnight[0]

    print(f"   Noon Sky Pixel: {sky_noon:.3f} (Expected: 1.000)")
    print(f"   Midnight Sky Pixel: {sky_midnight:.3f} (Expected: 0.020)")
    assert abs(sky_noon - 1.0) < 1e-4, f"Expected 1.0 at noon, got {sky_noon}"
    assert abs(sky_midnight - 0.02) < 1e-4, f"Expected 0.02 at midnight, got {sky_midnight}"
    print("   ✅ Sky dome circadian photic modulation validated.")

def test_ground_albedo_and_shadows():
    print("🔬 [Test 2] Testing Ground Albedo & Avian Predator Shadows...")
    inputs = np.zeros(64, dtype=np.float64)
    birds_x = np.array([520.0], dtype=np.float64)
    birds_y = np.array([500.0], dtype=np.float64)
    birds_active = np.array([True], dtype=np.bool_)
    birds_state = np.array([0], dtype=np.uint32) # Cruising at Z=35.0

    empty_f_x = np.zeros(0, dtype=np.float64)
    empty_f_y = np.zeros(0, dtype=np.float64)
    empty_f_act = np.zeros(0, dtype=np.bool_)

    # Sun at (500, 400, 400), worm at (500, 500), looking forward along +x (angle 0.0)
    calculate_retinotopic_vision(
        500.0, 500.0, 0.0, 0.0, 60.0, 8, 8, 0,
        empty_f_x, empty_f_y, empty_f_act, 5.0,
        birds_x, birds_y, birds_active, 8.0,
        1000.0, 1000.0, inputs,
        500.0, 400.0, 1.0,
        birds_state
    )

    grid = inputs.reshape(8, 8)
    # Bottom row (iy = 7) is unshadowed ground
    ground_unshadowed = grid[7, 0]
    print(f"   Unshadowed Ground Luminance: {ground_unshadowed:.3f}")
    assert 0.20 <= ground_unshadowed <= 0.30, f"Expected ground albedo around 0.25, got {ground_unshadowed}"

    # Row 5 contains the shadow cast by the bird onto the ground
    min_ground = np.min(grid[4:, :])
    print(f"   Shadow Minimum on Ground: {min_ground:.3f}")
    assert min_ground < ground_unshadowed * 0.60, f"Expected shadow to dim ground, min was {min_ground}"
    print("   ✅ Ground matte albedo and analytical shadow raycasting validated.")

def test_bird_silhouette_against_day_sky():
    print("🔬 [Test 3] Testing Avian Silhouette Contrast against Daylight...")
    inputs = np.zeros(64, dtype=np.float64)
    # Bird placed in front of worm in the sky
    birds_x = np.array([530.0], dtype=np.float64)
    birds_y = np.array([500.0], dtype=np.float64)
    birds_active = np.array([True], dtype=np.bool_)
    birds_state = np.array([2], dtype=np.uint32) # Diving at Z=12.0

    empty_f_x = np.zeros(0, dtype=np.float64)
    empty_f_y = np.zeros(0, dtype=np.float64)
    empty_f_act = np.zeros(0, dtype=np.bool_)

    calculate_retinotopic_vision(
        500.0, 500.0, 0.0, 0.0, 60.0, 8, 8, 0,
        empty_f_x, empty_f_y, empty_f_act, 5.0,
        birds_x, birds_y, birds_active, 8.0,
        1000.0, 1000.0, inputs,
        500.0, 400.0, 1.0,
        birds_state
    )

    grid = inputs.reshape(8, 8)
    sky_val = grid[0, 0]
    bird_val = grid[2, 3] # Center-ish of the diving bird

    print(f"   Sky Pixel: {sky_val:.3f} | Bird Silhouette Pixel: {bird_val:.3f}")
    assert sky_val > 0.90, f"Expected bright sky (>0.90), got {sky_val}"
    assert bird_val < 0.20, f"Expected dark silhouette (<0.20), got {bird_val}"
    delta_i = bird_val - sky_val
    print(f"   Negative Contrast (ΔI): {delta_i:.3f} (Strong OFF-Bipolar / Looming Drive)")
    assert delta_i < -0.70, f"Expected strong negative contrast (< -0.70), got {delta_i}"
    print("   ✅ Bird silhouette dark contrast correctly drives OFF-bipolar circuits.")

def test_food_and_peer_bots():
    print("🔬 [Test 4] Testing Food Pellet Positive Spot & Peer Bot Presence...")
    inputs = np.zeros(64, dtype=np.float64)
    foods_x = np.array([525.0], dtype=np.float64)
    foods_y = np.array([495.0], dtype=np.float64)
    foods_active = np.array([True], dtype=np.bool_)

    bots_x = np.array([540.0], dtype=np.float64)
    bots_y = np.array([505.0], dtype=np.float64)
    bots_active = np.array([True], dtype=np.bool_)

    empty_b_x = np.zeros(0, dtype=np.float64)
    empty_b_y = np.zeros(0, dtype=np.float64)
    empty_b_act = np.zeros(0, dtype=np.bool_)

    calculate_retinotopic_vision(
        500.0, 500.0, 0.0, 0.0, 60.0, 8, 8, 0,
        foods_x, foods_y, foods_active, 5.0,
        empty_b_x, empty_b_y, empty_b_act, 8.0,
        1000.0, 1000.0, inputs,
        500.0, 400.0, 1.0,
        None,
        bots_x, bots_y, bots_active, 8.0
    )

    max_val = np.max(inputs)
    print(f"   Peak Food/Bot Reflected Intensity: {max_val:.3f}")
    assert max_val > 0.50, f"Expected bright reflection (>0.50), got {max_val}"
    print("   ✅ Food & bot spherical reflectance verified.")

def test_numba_backward_compatibility():
    print("🔬 [Test 5] Testing Numba Backward Compatibility (18-arg Call)...")
    inputs = np.zeros(64, dtype=np.float64)
    empty_f_x = np.zeros(0, dtype=np.float64)
    empty_f_y = np.zeros(0, dtype=np.float64)
    empty_f_act = np.zeros(0, dtype=np.bool_)
    empty_b_x = np.zeros(0, dtype=np.float64)
    empty_b_y = np.zeros(0, dtype=np.float64)
    empty_b_act = np.zeros(0, dtype=np.bool_)

    # Legacy 18-argument call (as in visual_partition.py)
    calculate_retinotopic_vision(
        500.0, 500.0, 0.0, 0.0, 60.0, 8, 8, 0,
        empty_f_x, empty_f_y, empty_f_act, 5.0,
        empty_b_x, empty_b_y, empty_b_act, 8.0,
        1000.0, 1000.0, inputs
    )
    assert len(inputs) == 64
    print("   ✅ Legacy 18-argument call compiled and executed with 0 errors.")

if __name__ == "__main__":
    print("=" * 65)
    print("🧪 RUNNING 3D RETINOTOPIC RAYCASTER VERIFICATION SUITE")
    print("=" * 65)
    test_sky_dome_circadian()
    test_ground_albedo_and_shadows()
    test_bird_silhouette_against_day_sky()
    test_food_and_peer_bots()
    test_numba_backward_compatibility()
    print("=" * 65)
    print("🏆 ALL 3D RAYCASTER TESTS PASSED PERFECTLY!")
    print("=" * 65)

