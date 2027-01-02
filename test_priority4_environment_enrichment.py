#!/usr/bin/env python3
"""
Verification suite for Priority 4 Environmental Enrichment on species_org_v12.json.
Runs directly via `python3 test_priority4_environment_enrichment.py` (no pytest).
"""

import math
import os
import numpy as np

from core.curriculum import Curriculum
from core.genetics import generate_dna
from core.physics_engine import (
    calculate_olfactory_signals,
    calculate_tactile_signals,
    local_temperature_at,
    step_predators,
)
from core.vision_engine import calculate_retinotopic_vision
from models.environment import EnvironmentBlueprint
from models.organism import OrganismBlueprint
from systems.simulator import WormEnvironment


def _make_env(tier, seed=42, life_seed=1001):
    bp = OrganismBlueprint("species_org_v12.json", seed=seed)
    curr = Curriculum(blueprint=bp, seed=seed)
    dna = generate_dna(bp, curr, target_tier=tier, seed=seed)
    t_cfg = curr.get_tier(tier)
    env_bp = EnvironmentBlueprint(width=900.0, height=800.0, num_foods=25, num_birds=int(t_cfg.num_birds))
    env = WormEnvironment(dna, bp, curr, starting_yolk=t_cfg.starting_yolk, env_blueprint=env_bp, curriculum_tier=tier)
    env.reset(dna=dna, starting_yolk=t_cfg.starting_yolk, curriculum_tier=tier, life_seed=life_seed)
    return bp, curr, env


def test_1_progressive_staging_and_crn_determinism():
    bp0, curr, env0 = _make_env(tier=0, life_seed=111)
    assert np.sum(env0.env_objects[:25, 4]) == 0.0, "Tier 0 must stay completely clean!"
    assert env0.life_toxic_morph == 0

    for t, (z_exp, r_exp, p_exp, b_exp, peb_exp) in {
        1: (2, 0, 0, 0, 0),
        2: (2, 3, 3, 0, 0),
        3: (2, 4, 4, 0, 0),
        4: (2, 4, 4, 2, 0),
        5: (3, 4, 4, 2, 4),
        6: (4, 4, 4, 2, 5),
    }.items():
        _, _, e = _make_env(tier=t, life_seed=222)
        assert int(np.sum(e.env_objects[0:6, 4])) == z_exp, f"T{t} thermal zones mismatch"
        assert int(np.sum(e.env_objects[6:12, 4])) == r_exp, f"T{t} rocks mismatch"
        assert int(np.sum(e.env_objects[12:16, 4])) == p_exp, f"T{t} patches mismatch"
        assert int(np.sum(e.env_objects[16:19, 4])) == b_exp, f"T{t} burrows mismatch"
        assert int(np.sum(e.env_objects[19:25, 4])) == peb_exp, f"T{t} pebbles mismatch"

    # CRN determinism: same life_seed produces exact bit-identical arena layout
    _, _, ea = _make_env(tier=6, life_seed=9999)
    _, _, eb = _make_env(tier=6, life_seed=9999)
    assert np.array_equal(ea.env_objects, eb.env_objects)
    assert np.array_equal(ea.foods_meta, eb.foods_meta)
    assert np.array_equal(ea.foods_x, eb.foods_x)
    print("✅ test_1_progressive_staging_and_crn_determinism passed")


def test_2_thermal_microclimates_shade_burrow_and_stereo():
    bp, _, env = _make_env(tier=6, life_seed=101)
    env.env_objects.fill(0.0)
    env.env_objects[25, 0] = -1.0
    env.foods_active[:] = False
    env.birds_active[:] = False
    env.bots_active[:] = False

    # Warm vent on the left (-90 deg -> smaller y when heading=0)
    env.env_objects[0] = (450.0, 385.0, 80.0, 20.0, 1.0, 0.0)
    # Rock casting shade downward from sun overhead at (450, 100)
    env.env_objects[6] = (200.0, 400.0, 22.0, 20.0, 1.0, 0.0)
    # Burrow buffering toward 22.5 C inside cold zone
    env.env_objects[1] = (700.0, 400.0, 80.0, -25.0, 1.0, 0.0)
    env.env_objects[16] = (700.0, 400.0, 28.0, 0.0, 1.0, 0.0)

    t_vent = local_temperature_at(450.0, 385.0, 20.0, 0.0, 450.0, 100.0, env.env_objects)
    t_shade = local_temperature_at(200.0, 440.0, 30.0, 1.0, 200.0, 100.0, env.env_objects)
    t_burrow = local_temperature_at(700.0, 400.0, 10.0, 0.0, 450.0, 100.0, env.env_objects)
    assert t_vent > 38.0, f"Expected warm vent > 38C, got {t_vent:.2f}"
    assert t_shade < 26.0, f"Expected cool rock shade < 26C, got {t_shade:.2f}"
    assert abs(t_burrow - 22.5) < abs(-15.0 - 22.5), f"Burrow failed to buffer cold temp: {t_burrow:.2f}"

    # Verify stereo TEMP_HOT_L != TEMP_HOT_R
    env.worm_x[0] = 450.0
    env.worm_y[0] = 400.0
    env.worm_angle[0] = 0.0
    env.stomach[0] = env.max_stomach
    env.worm_health[0] = 100.0
    env.step(fast_mode=True)
    sm = bp.sensor_meta
    hl, hr = float(env.inputs[int(sm[0, 0])]), float(env.inputs[int(sm[1, 0])])
    assert abs(hl - hr) > 0.02, f"Expected stereo thermal delta, got L={hl:.4f} R={hr:.4f}"

    # Extreme heat causes stomach & HP stress
    env.worm_x[0] = 450.0
    env.worm_y[0] = 385.0
    env.env_objects[0, 3] = 30.0
    hp_pre = float(env.worm_health[0])
    for _ in range(10):
        env.step(fast_mode=True)
    assert float(env.worm_health[0]) < hp_pre, "Expected extreme heat damage!"
    print(f"✅ test_2_thermal_microclimates_shade_burrow_and_stereo passed (Δhot={abs(hl-hr):.3f}, T_shade={t_shade:.1f}C)")


def test_3_rock_collision_occlusion_odor_shadow_and_patch_regen():
    bp, _, env = _make_env(tier=3, life_seed=202)
    env.env_objects.fill(0.0)
    env.env_objects[25, 0] = -1.0
    env.env_objects[30, 5] = 25.0  # Fast patch regen for unit test
    env.birds_active[:] = False
    env.bots_active[:] = False
    env.foods_active[:] = False

    # Place rock directly ahead of worm at (480, 400) radius 22
    env.env_objects[6] = (480.0, 400.0, 22.0, 20.0, 1.0, 0.0)
    env.worm_x[0] = 455.0
    env.worm_y[0] = 400.0
    env.worm_angle[0] = 0.0
    env.motor_l = 1.0
    env.motor_r = 1.0
    env.frames_lived = 1200
    env.stomach[0] = env.max_stomach
    env.worm_health[0] = 100.0
    env.step(fast_mode=True)
    assert env.worm_x[0] <= 450.5, f"Worm penetrated rock obstacle! x={env.worm_x[0]:.2f}"

    # Tactile whisker detects rock
    calculate_tactile_signals(
        450.0, 400.0, 0.0, bp.head_radius,
        env.foods_x, env.foods_y, env.foods_active,
        bp.tactile_sensor_nodes, bp.tactile_sensor_angles, bp.tactile_sensor_radii,
        env.inputs, env.env.width, env.env.height,
        env.bots_x, env.bots_y, env.bots_active,
        env.env_objects
    )
    assert any(env.inputs[int(n)] >= 0.99 for n in bp.tactile_sensor_nodes if n >= 0), "Whiskers must detect rock!"

    # Visual occlusion: place bright food behind rock at (540, 400), compare retina with & without rock
    env.foods_active[0] = True
    env.foods_x[0] = 540.0
    env.foods_y[0] = 400.0
    env.foods_meta[0] = (0.0, 1.0, 0.0, 1.0, 0.0)
    in_occ = np.zeros(bp.num_neurons, dtype=np.float64)
    in_clr = np.zeros(bp.num_neurons, dtype=np.float64)
    calculate_retinotopic_vision(
        430.0, 400.0, 0.0, 0.0, 60.0, 8, 8, 0,
        env.foods_x, env.foods_y, env.foods_active, 5.0,
        env.birds_x, env.birds_y, env.birds_active, 8.0,
        env.env.width, env.env.height, in_occ, 450.0, 400.0, 1.0,
        env.birds_state, env.bots_x, env.bots_y, env.bots_active, 8.0,
        env.env_objects, env.foods_meta
    )
    calculate_retinotopic_vision(
        430.0, 400.0, 0.0, 0.0, 60.0, 8, 8, 0,
        env.foods_x, env.foods_y, env.foods_active, 5.0,
        env.birds_x, env.birds_y, env.birds_active, 8.0,
        env.env.width, env.env.height, in_clr, 450.0, 400.0, 1.0,
        env.birds_state, env.bots_x, env.bots_y, env.bots_active, 8.0,
        None, None
    )
    # Check ground/horizon band (rows 4..7, indices 32..63) excluding upper sky dome (1.0)
    assert np.max(in_occ[32:64]) < np.max(in_clr[32:64]), (
        f"Rock dome must visually occlude bright food behind it! occ={np.max(in_occ[32:64]):.3f} vs clr={np.max(in_clr[32:64]):.3f}"
    )

    # Olfactory shadow wake behind rock (raw odor comparison)
    raw_occ = np.zeros(4, dtype=np.float64)
    raw_clr = np.zeros(4, dtype=np.float64)
    calculate_olfactory_signals(
        430.0, 400.0, 0.0, bp.head_radius,
        env.foods_x, env.foods_y, env.foods_active,
        bp.food_sensor_nodes, bp.food_sensor_angles, bp.food_sensor_radii,
        50.0, np.zeros(bp.num_neurons), 0.0, 0.0, 0, raw_occ,
        None, None, env.env_objects
    )
    calculate_olfactory_signals(
        430.0, 400.0, 0.0, bp.head_radius,
        env.foods_x, env.foods_y, env.foods_active,
        bp.food_sensor_nodes, bp.food_sensor_angles, bp.food_sensor_radii,
        50.0, np.zeros(bp.num_neurons), 0.0, 0.0, 0, raw_clr,
        None, None, None
    )
    assert float(np.mean(raw_occ)) < 0.30 * float(np.mean(raw_clr)), "Rock must shadow odor (~0.22x)!"

    # Patch regeneration
    env.env_objects[12] = (600.0, 400.0, 40.0, 0.0, 1.0, 0.0)
    env.foods_active[0] = False
    env.foods_meta[0, 2] = 5.0
    env.foods_meta[0, 4] = 0.0
    for _ in range(6):
        env.step(fast_mode=True)
    assert bool(env.foods_active[0]) is True, "Depleted patch food failed to regenerate!"
    print("✅ test_3_rock_collision_occlusion_odor_shadow_and_patch_regen passed")


def test_4_randomized_flavor_morphs_dual_odor_and_delayed_cta():
    # Confirm Tier 4 cleanly defers toxic mimics to Tier 5 (where AMYGDALA & STRIATUM_TS unlock)
    _, _, e_t4 = _make_env(tier=4, life_seed=500)
    assert e_t4.curriculum.get_tier(4).toxic_food_fraction == 0.0
    assert e_t4.curriculum.get_tier(5).toxic_food_fraction == 0.24

    # Confirm per-life morph randomization flips between 1 and 2 across seeds on Tier 5
    morphs = set()
    for s in range(20):
        _, _, e = _make_env(tier=5, life_seed=500 + s)
        morphs.add(e.life_toxic_morph)
    assert morphs == {1, 2}, f"Expected both toxic flavor morphs {1, 2} across seeds, got {morphs}"

    # Verify dual-channel OR1 vs OR2 separation
    bp, _, env = _make_env(tier=5, life_seed=77)
    env.env_objects.fill(0.0)
    env.env_objects[25, 0] = -1.0
    env.foods_active[:] = False
    env.foods_active[0] = True
    env.foods_x[0] = 480.0
    env.foods_y[0] = 400.0
    env.foods_meta[0] = (1.0, 1.0, 0.0, 0.15, -1.0)  # Chemotype A (OR1-rich)
    inp_a = np.zeros(bp.num_neurons, dtype=np.float64)
    calculate_olfactory_signals(
        450.0, 400.0, 0.0, bp.head_radius,
        env.foods_x, env.foods_y, env.foods_active,
        bp.food_sensor_nodes, bp.food_sensor_angles, bp.food_sensor_radii,
        50.0, inp_a, 0.0, 0.0, 0, None, env.foods_meta, bp.sensor_meta, env.env_objects
    )
    or1_a = float(inp_a[bp.idx_smell_food_l_1])
    or2_a = float(inp_a[bp.idx_smell_food_l_2])
    assert or1_a > or2_a * 2.5, f"Expected OR1 >> OR2 for Chemotype A, got OR1={or1_a:.3f} OR2={or2_a:.3f}"

    # Verify ingesting toxic mimic queues 900f delayed cramp & does NOT give false DA burst
    env.worm_x[0] = 450.0
    env.worm_y[0] = 400.0
    env.worm_angle[0] = 0.0
    env.foods_x[0] = 456.0
    env.foods_y[0] = 400.0
    env.bite_power = 0.80
    env.birds_active[:] = False
    env.bots_active[:] = False
    env.stomach[0] = 0.50 * env.max_stomach
    env.dopamine[:] = 0.0
    _, _, meal, _ = env.step(fast_mode=True)
    assert meal is False, "Toxic mimic must NOT trigger meal_triggered DA reward!"
    assert env.env_objects[26, 2] == 1.0 and 898.0 <= env.env_objects[26, 0] <= 900.0, (
        f"900f toxin timer not queued! row26={env.env_objects[26]}"
    )

    # Fast-forward timer to 1 frame left and confirm STOMACH_CRAMP fires
    env.env_objects[26, 0] = 1.0
    env.stomach[0] = 0.80 * env.max_stomach
    hp_pre = float(env.worm_health[0])
    env.step(fast_mode=True)
    assert env.env_objects[25, 2] > 0.0, "Delayed visceral malaise bout failed to activate!"
    assert float(env.worm_health[0]) < hp_pre, "Delayed toxin bout must inflict malaise HP loss!"
    print(f"✅ test_4_randomized_flavor_morphs_dual_odor_and_delayed_cta passed (OR1={or1_a:.3f} vs OR2={or2_a:.3f})")


def test_5_burrow_immunity_pebble_tool_use_and_egg_armor():
    bp, _, env = _make_env(tier=6, life_seed=303)
    env.env_objects.fill(0.0)
    env.env_objects[25, 0] = -1.0
    env.foods_active[:] = False
    env.bots_active[:] = False
    env.birds_active[:] = False

    # 1. Burrow bird-strike immunity
    env.env_objects[16] = (450.0, 400.0, 30.0, 0.0, 1.0, 0.0)
    env.worm_x[0] = 450.0
    env.worm_y[0] = 400.0
    env.birds_active[0] = True
    env.birds_x[0] = 451.0
    env.birds_y[0] = 400.0
    env.worm_health[0] = 100.0
    env.stomach[0] = env.max_stomach
    env.step(fast_mode=True)
    assert env.in_burrow and float(env.worm_health[0]) == 100.0, "Burrow must shield worm from birds!"

    # 2. Pebble pickup -> MesV latch -> nut cracking -> Zone 3 emergency drop
    env.birds_active[:] = False
    env.env_objects[19] = (460.0, 400.0, 4.5, 0.0, 1.0, 0.0)
    env.foods_active[0] = True
    env.foods_x[0] = 472.0
    env.foods_y[0] = 400.0
    env.foods_meta[0] = (2.0, 2.0, 0.0, 1.75, -1.0)
    env.worm_angle[0] = 0.0
    env.motor_l = 0.0
    env.motor_r = 0.0
    env.bite_power = 0.80
    env.step(fast_mode=True)
    assert env.carried_pebble_idx == 0, "Expected worm to pick up pebble 0!"
    assert env.cb_state[14] >= 0.50, f"Expected MesV grip latch >= 0.50, got {env.cb_state[14]}"
    # Next step carries pebble at (worm_x + 12, worm_y) into the nut and cracks it
    env.bite_power = 0.80
    env.step(fast_mode=True)
    assert env.nuts_cracked_count == 1 and env.foods_meta[0, 0] == 0.0, "Carried pebble failed to crack nut!"

    # Zone 3 crisis must drop pebble immediately
    env.inputs[bp.idx_pain_int] = 1.0
    env.lc_state[0] = 4.0
    env.step(fast_mode=True)
    assert env.carried_pebble_idx == -1 and env.cb_state[14] == 0.0, "Zone 3 crisis must drop carried pebble!"

    # 3. Rock anvil nut cracking
    env.env_objects[6] = (500.0, 400.0, 20.0, 18.0, 1.0, 0.0)
    env.foods_active[1] = True
    env.foods_x[1] = 474.0
    env.foods_y[1] = 400.0
    env.foods_meta[1] = (2.0, 2.0, 0.0, 1.75, -1.0)
    env.worm_x[0] = 466.0
    env.worm_y[0] = 400.0
    env.worm_angle[0] = 0.0
    env.bite_power = 0.80
    env.inputs[bp.idx_pain_int] = 0.0
    env.lc_state[0] = 0.90
    env.stomach[0] = 1000.0
    env.step(fast_mode=True)
    assert env.nuts_cracked_count >= 2, "Rock-anvil nut cracking failed!"

    # 4. Stone-cairn egg armor (2 pebbles near egg -> 0.15x bird damage)
    from systems.simulator import LocalEgg
    env.env_objects[16, 4] = 0.0  # disable burrow so we test pure pebble armor
    env.env_objects[19] = (305.0, 300.0, 4.5, 0.0, 1.0, 0.0)
    env.env_objects[20] = (295.0, 300.0, 4.5, 0.0, 1.0, 0.0)
    env.env_objects[25, 0] = -1.0
    env.birds_active[0] = True
    env.birds_x[0] = 300.0
    env.birds_y[0] = 300.0
    egg = LocalEgg(1, 300.0, 300.0, env.dna, max_timer=250)
    env.eggs = [egg]
    env.step(fast_mode=True)
    assert abs(egg.health - 49.7) < 0.05, f"Expected 2-pebble armor damage 0.30 (hp=49.7), got {egg.health:.2f}"
    print("✅ test_5_burrow_immunity_pebble_tool_use_and_egg_armor passed")


def test_6_headed_offscreen_render_smoke():
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import pygame
    pygame.init()
    bp, _, env = _make_env(tier=6, life_seed=404)
    surf = pygame.Surface((900, 800))
    eo = env.env_objects
    fm = env.foods_meta
    for z_i in range(6):
        if eo[z_i, 4] > 0.5:
            zx, zy, zr = int(eo[z_i, 0]), int(eo[z_i, 1]), max(4, int(eo[z_i, 2]))
            halo = pygame.Surface((zr * 2, zr * 2), pygame.SRCALPHA)
            pygame.draw.circle(halo, (255, 110, 50, 28) if eo[z_i, 3] > 0 else (65, 185, 255, 28), (zr, zr), zr)
            surf.blit(halo, (zx - zr, zy - zr))
    for r_i in range(6):
        if eo[6 + r_i, 4] > 0.5:
            pygame.draw.circle(surf, (95, 98, 108), (int(eo[6 + r_i, 0]), int(eo[6 + r_i, 1])), int(eo[6 + r_i, 2]))
    for i in range(len(env.foods_x)):
        col = (220, 155, 55) if fm[i, 0] > 1.5 else ((80, 235, 185) if fm[i, 1] > 1.5 else (100, 255, 100))
        pygame.draw.circle(surf, col, (int(env.foods_x[i]), int(env.foods_y[i])), 5)
    pygame.quit()
    print("✅ test_6_headed_offscreen_render_smoke passed")


def test_7_non_overlapping_thermal_zones():
    """Verify Hot & Cold thermal microclimates never overlap across 150 seeds, Tiers 1..6, and corner spawns."""
    bp = OrganismBlueprint("species_org_v12.json", seed=42)
    curr = Curriculum(blueprint=bp, seed=42)
    dna = generate_dna(bp, curr, target_tier=6, seed=42)
    env_bp = EnvironmentBlueprint(width=900.0, height=800.0, num_foods=25, num_birds=0)
    env = WormEnvironment(dna, bp, curr, starting_yolk=1000.0, env_blueprint=env_bp, curriculum_tier=6)

    checked_pairs = 0
    for seed in range(150):
        tier = 1 + (seed % 6)
        t_cfg = curr.get_tier(tier)
        env.reset(dna=dna, starting_yolk=t_cfg.starting_yolk, curriculum_tier=tier, life_seed=10000 + seed)
        # Also test corner spawn placement on every 5th seed
        if seed % 5 == 0:
            corner_x, corner_y = [(55.0, 55.0), (845.0, 55.0), (55.0, 745.0), (845.0, 745.0)][(seed // 5) % 4]
            rng = np.random.default_rng(20000 + seed)
            env.spawn_x[0] = corner_x
            env.spawn_y[0] = corner_y
            env._init_enriched_arena(rng, t_cfg)

        active_zones = []
        for i in range(6):
            if env.env_objects[i, 4] > 0.5:
                active_zones.append((
                    float(env.env_objects[i, 0]),
                    float(env.env_objects[i, 1]),
                    float(env.env_objects[i, 2]),
                ))
        for i in range(len(active_zones)):
            xi, yi, ri = active_zones[i]
            for j in range(i + 1, len(active_zones)):
                xj, yj, rj = active_zones[j]
                dist = math.hypot(xi - xj, yi - yj)
                assert dist >= ri + rj, (
                    f"Thermal overlap! seed={seed} tier={tier} z{i}=({xi:.1f},{yi:.1f},r={ri:.1f}) "
                    f"z{j}=({xj:.1f},{yj:.1f},r={rj:.1f}) dist={dist:.2f} < {ri + rj:.2f}"
                )
                checked_pairs += 1
    assert checked_pairs > 150, f"Expected >150 thermal zone pairs checked, got {checked_pairs}"
    print(f"✅ test_7_non_overlapping_thermal_zones passed ({checked_pairs} pairs checked, 0 overlaps)")


if __name__ == "__main__":
    test_1_progressive_staging_and_crn_determinism()
    test_2_thermal_microclimates_shade_burrow_and_stereo()
    test_3_rock_collision_occlusion_odor_shadow_and_patch_regen()
    test_4_randomized_flavor_morphs_dual_odor_and_delayed_cta()
    test_5_burrow_immunity_pebble_tool_use_and_egg_armor()
    test_6_headed_offscreen_render_smoke()
    test_7_non_overlapping_thermal_zones()
    print("ALL PRIORITY 4 ENVIRONMENTAL ENRICHMENT TESTS PASSED!")
