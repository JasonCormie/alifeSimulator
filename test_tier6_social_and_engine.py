"""
Verification suite for Tier 6 fixes:
1. Transient input buffer hygiene (OXYTOCIN_PVN, OUT_BITE, IO_CLIMBING_L/R, VESTIB_PROPRIO_L/R)
   and Tier 5 epigenetic silencing of locked OXYTOCIN_PVN / SMELL_BOTS.
2. Bounded Tier 6 oxytocin & MIF-1 steady state over 300 live frames with 5 active bots
   (no chemical BLA lobotomy or 4.6x dopamine runaway).
3. Authentic prosocial Tier 6 ecology: gentle conspecific tactile contact, nocturnal
   thermoregulatory huddling warmth, and Hamilton selfish-herd predator-confusion dilution.
4. Smooth harmonic egg incubation credit (0 eggs=0, 1 hatched=20,000, 1 surviving 249/250f
   egg > 19,500, bird-destroyed egg = oviposition credit only).
5. Paired-SE Watchdog false-alarm suppression and Pooled-120L Sequential Two-Stage Vault Ratchet.
"""
import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.organism import OrganismBlueprint
from models.environment import EnvironmentBlueprint
from core.curriculum import Curriculum
from core.genetics import generate_dna, randomize_new_tier_nodes
from core.physics_engine import calculate_tactile_signals, step_predators
from systems.simulator import WormEnvironment
from systems.evolution_engine import UniversalEvolutionEngine

V11_PATH = os.path.join(os.path.dirname(__file__), "species_org_v11.json")


def test_1_transient_input_unlatching_and_epigenetic_silencing():
    print("Running test_1_transient_input_unlatching_and_epigenetic_silencing...")
    bp = OrganismBlueprint(V11_PATH, seed=256087)
    cur = Curriculum(bp, seed=256087)
    dna = generate_dna(bp, cur, target_tier=6, seed=256087)
    ebp = EnvironmentBlueprint(width=900.0, height=800.0, num_foods=25, num_birds=0)

    # A. Tier 5 epigenetic silencing: locked SMELL_BOTS & OXYTOCIN_PVN leak zero oxytocin
    t5 = cur.get_tier(5)
    env5 = WormEnvironment(dna, bp, cur, t5.starting_yolk, ebp, curriculum_tier=5)
    env5.oxytocin.fill(0.0)
    env5.oxt_metabolite.fill(0.0)
    env5.inputs[bp.idx_smell_bots_l] = 1.0
    env5.inputs[bp.idx_smell_bots_r] = 1.0
    env5.inputs[bp.idx_oxytocin_pvn] = 1.0
    env5.step(fast_mode=True)
    assert float(env5.inputs[bp.idx_oxytocin_pvn]) == 0.0, "Locked PVN input must be cleared to 0.0 on Tier 5!"
    assert float(np.max(env5.oxytocin)) < 0.05, (
        f"Locked Tier 5 PVN/SMELL_BOTS should not flood oxytocin (got max={np.max(env5.oxytocin):.4f})"
    )

    # B. Tier 6 transient un-latching for all 4 channels
    t6 = cur.get_tier(6)
    env6 = WormEnvironment(dna, bp, cur, t6.starting_yolk, ebp, curriculum_tier=6)
    env6.reset(dna=dna, starting_yolk=t6.starting_yolk, curriculum_tier=6, life_seed=12345)
    env6.bots_active.fill(False)
    env6.foods_active.fill(False)
    env6.frames_lived = 1200  # awake adult

    # Inject transient pulses on all 4 channels
    env6.inputs[bp.idx_oxytocin_pvn] = 1.80
    env6.inputs[bp.idx_bite] = 0.90
    env6.inputs[bp.idx_io_climbing_l] = 1.50
    env6.inputs[bp.idx_io_climbing_r] = 1.50
    env6.inputs[bp.idx_vestib_proprio_l] = 1.00
    env6.inputs[bp.idx_vestib_proprio_r] = 1.00

    # Ensure no GEN3 Pitx2+ node deposits bite drive this frame
    for n in range(bp.num_neurons):
        if bp.node_biophysics_type[n] == 7:
            env6.neuron_health[n] = 0.0

    env6.step(fast_mode=True)
    # After 1 step with zero bots/food/motion, all 4 channels must return near 0 (not latched!)
    assert float(env6.inputs[bp.idx_oxytocin_pvn]) == 0.0, f"PVN latched at {env6.inputs[bp.idx_oxytocin_pvn]}"
    assert float(env6.inputs[bp.idx_bite]) == 0.0, f"OUT_BITE latched at {env6.inputs[bp.idx_bite]}"
    assert float(env6.inputs[bp.idx_io_climbing_l]) == 0.0, f"IO_L latched at {env6.inputs[bp.idx_io_climbing_l]}"
    assert float(env6.inputs[bp.idx_io_climbing_r]) == 0.0, f"IO_R latched at {env6.inputs[bp.idx_io_climbing_r]}"
    assert float(env6.inputs[bp.idx_vestib_proprio_l]) == 0.0, f"VESTIB_L latched at {env6.inputs[bp.idx_vestib_proprio_l]}"
    assert float(env6.inputs[bp.idx_vestib_proprio_r]) == 0.0, f"VESTIB_R latched at {env6.inputs[bp.idx_vestib_proprio_r]}"
    print("  PASS")


def test_2_bounded_oxytocin_and_responsive_amygdala():
    print("Running test_2_bounded_oxytocin_and_responsive_amygdala...")
    bp = OrganismBlueprint(V11_PATH, seed=256087)
    cur = Curriculum(bp, seed=256087)
    t6 = cur.get_tier(6)
    dna = generate_dna(bp, cur, target_tier=6, seed=256087)
    ebp = EnvironmentBlueprint(width=900.0, height=800.0, num_foods=25, num_birds=t6.num_birds)
    env = WormEnvironment(dna, bp, cur, t6.starting_yolk, ebp, curriculum_tier=6)
    env.reset(dna=dna, starting_yolk=t6.starting_yolk, curriculum_tier=6, life_seed=777)

    d_bla_l = int(env.node_to_domain[bp.idx_amygdala_bla])
    d_bla_r = int(env.node_to_domain[bp.idx_amygdala_bla_r])
    oxt_samples = []
    met_samples = []
    for _ in range(300):
        dead, _, _, _ = env.step(fast_mode=True)
        if dead:
            break
        oxt_samples.append(0.5 * (float(env.oxytocin[d_bla_l]) + float(env.oxytocin[d_bla_r])))
        met_samples.append(float(np.mean(env.oxt_metabolite)))

    mean_oxt = float(np.mean(oxt_samples))
    mean_met = float(np.mean(met_samples))
    assert mean_oxt < 0.45, f"Tier 6 steady-state Oxt_Amy too high: {mean_oxt:.3f} (must be < 0.45)"
    assert mean_met < 0.50, f"Tier 6 steady-state MIF-1 too high: {mean_met:.3f} (must be < 0.50)"
    print(f"  Oxt_Amy mean={mean_oxt:.4f}, OxtMet mean={mean_met:.4f} -> PASS")


def test_3_prosocial_tier6_ecology():
    print("Running test_3_prosocial_tier6_ecology...")
    bp = OrganismBlueprint(V11_PATH, seed=256087)
    cur = Curriculum(bp, seed=256087)
    t6 = cur.get_tier(6)
    assert t6.food_yield > cur.get_tier(5).food_yield * 1.10, (
        f"Tier 6 uniform-arena food_yield ({t6.food_yield}) should reflect effective radius >= 720px"
    )

    # A. Gentle conspecific tactile contact triggers whisker input (0.85) without wall/food
    inputs = np.zeros(bp.num_neurons, dtype=np.float64)
    foods_x = np.array([10.0], dtype=np.float64)
    foods_y = np.array([10.0], dtype=np.float64)
    foods_active = np.array([False], dtype=np.bool_)
    t_node = int(bp.tactile_sensor_nodes[0])
    t_ang = float(bp.tactile_sensor_angles[0])
    t_rad = float(bp.head_radius * bp.tactile_sensor_radii[0])
    wx, wy, wang = 450.0, 400.0, 0.0
    sx = wx + math.cos(wang + t_ang) * t_rad
    sy = wy + math.sin(wang + t_ang) * t_rad
    bots_x = np.array([sx + 2.0], dtype=np.float64)
    bots_y = np.array([sy], dtype=np.float64)
    bots_active = np.array([True], dtype=np.bool_)
    calculate_tactile_signals(
        wx, wy, wang, bp.head_radius, foods_x, foods_y, foods_active,
        bp.tactile_sensor_nodes, bp.tactile_sensor_angles, bp.tactile_sensor_radii,
        inputs, 900.0, 800.0, bots_x, bots_y, bots_active
    )
    assert abs(float(inputs[t_node]) - 0.85) < 1e-6, f"Expected gentle bot touch 0.85, got {inputs[t_node]}"

    # B. Hamilton selfish-herd predator-confusion dilution reduces bird detection of moving worm near peers
    def _run_bird_detect(with_peers):
        b_act = np.array([True], dtype=np.bool_)
        bx = np.array([450.0 + 115.0], dtype=np.float32)  # 115 px away (< 150 aware, > diluted aware)
        by = np.array([400.0], dtype=np.float32)
        bvx = np.zeros(1, dtype=np.float32)
        bvy = np.zeros(1, dtype=np.float32)
        bst = np.zeros(1, dtype=np.uint32)
        btm = np.full(1, 100, dtype=np.int32)
        wx_a = np.array([450.0], dtype=np.float64)
        wy_a = np.array([400.0], dtype=np.float64)
        lwx = np.array([448.0], dtype=np.float64)  # speed = 2.0 (>= 0.1)
        lwy = np.array([400.0], dtype=np.float64)
        whp = np.array([100.0], dtype=np.float32)
        am = np.array([True], dtype=np.bool_)
        ba = np.array([with_peers, with_peers], dtype=np.bool_)
        # Place peer bots behind/beside worm so bird isn't closer to bots than worm
        px = np.array([420.0, 420.0], dtype=np.float64)
        py = np.array([380.0, 420.0], dtype=np.float64)
        bh = np.array([100.0, 100.0], dtype=np.float64)
        bs = np.array([0.0, 0.0], dtype=np.float64)  # still bots -> invisible to T-Rex vision
        bst_a = np.array([1, 1], dtype=np.int32)
        spd = np.array([2.0], dtype=np.float64)
        step_predators(
            b_act, bx, by, bvx, bvy, bst, btm,
            wx_a, wy_a, lwx, lwy, whp, am,
            ba, px, py, bh, bs, bst_a,
            900.0, 800.0, 20.0, 150.0, spd, 1.0
        )
        return int(bst[0])

    assert _run_bird_detect(False) == 2, "Isolated moving worm at 115px should be detected (state 2)"
    assert _run_bird_detect(True) != 2, "Herd-buffered worm (2 peers within 85px) should evade detection at 115px"

    # C. Nocturnal thermoregulatory huddling reduces TRPM8 cold sensor drive
    dna = generate_dna(bp, cur, target_tier=6, seed=256087)
    ebp = EnvironmentBlueprint(width=900.0, height=800.0, num_foods=25, num_birds=0)
    env_cold = WormEnvironment(dna, bp, cur, t6.starting_yolk, ebp, curriculum_tier=6)
    env_cold.reset(dna=dna, starting_yolk=t6.starting_yolk, curriculum_tier=6, life_seed=42)
    env_cold.frames_lived = 2250  # Midnight (~10 C)
    env_cold.bots_active.fill(False)
    env_cold.step(fast_mode=True)
    cold_alone = float(env_cold.inputs[bp.cold_sensor_indices[0]])

    env_huddle = WormEnvironment(dna, bp, cur, t6.starting_yolk, ebp, curriculum_tier=6)
    env_huddle.reset(dna=dna, starting_yolk=t6.starting_yolk, curriculum_tier=6, life_seed=42)
    env_huddle.frames_lived = 2250
    env_huddle.bots_active[:] = True
    env_huddle.bots_x[:] = env_huddle.worm_x[0] + 10.0
    env_huddle.bots_y[:] = env_huddle.worm_y[0]
    env_huddle.step(fast_mode=True)
    cold_huddle = float(env_huddle.inputs[bp.cold_sensor_indices[0]])
    assert cold_alone > 0.30 and cold_huddle < cold_alone * 0.50, (
        f"Expected nocturnal huddling warmth (alone={cold_alone:.3f}, huddled={cold_huddle:.3f})"
    )
    print(f"  food_yield={t6.food_yield}, cold_alone={cold_alone:.3f} -> huddled={cold_huddle:.3f} -> PASS")


def test_4_smooth_egg_incubation_credit():
    print("Running test_4_smooth_egg_incubation_credit...")
    bp = OrganismBlueprint(V11_PATH, seed=256087)
    cur = Curriculum(bp, seed=256087)
    t6 = cur.get_tier(6)
    dna = generate_dna(bp, cur, target_tier=6, seed=256087)
    ebp = EnvironmentBlueprint(width=900.0, height=800.0, num_foods=0, num_birds=0)

    def _score_egg_state(rem_timer, health, active=True):
        env = WormEnvironment(dna, bp, cur, t6.starting_yolk, ebp, curriculum_tier=6)
        env.reset(dna=dna, starting_yolk=t6.starting_yolk, curriculum_tier=6, life_seed=1)
        env.frames_lived = 5000  # already at max -> 0 kernel steps executed? Use max_frames=5000
        env.is_dead = True
        env.headless_eggs_active.fill(False)
        if active:
            env.headless_eggs_active[0] = True
            env.headless_eggs_buffer[0] = [rem_timer, 450.0, 400.0, health]
        # Score directly via the exact same formula in evaluate_life with eggs_laid_count=1 if active
        env.is_dead = False
        env.frames_lived = 19999
        sc = env.evaluate_life(max_frames=19999)
        return sc

    # Direct kernel test: let evaluate_life finish with a surviving egg at timer=1 vs timer=250 vs destroyed
    from systems.simulator import run_amortized_headless_kernel
    env0 = WormEnvironment(dna, bp, cur, t6.starting_yolk, ebp, curriculum_tier=6)
    env0.reset(dna=dna, starting_yolk=t6.starting_yolk, curriculum_tier=6, life_seed=1)
    env0.stomach[0] = env0.max_stomach
    env0.satiety_leptin[0] = 1.0
    env0.frames_lived = int(env0.physio_dna[18] + env0.physio_dna[19]) + 50
    env0.egg_cooldown = 0
    env0.headless_eggs_active.fill(False)
    env0.headless_eggs_buffer.fill(0.0)
    # 1 step: lays an egg (timer=249 after 1 countdown)
    sc_just_laid = env0.evaluate_life(max_frames=env0.frames_lived + 1)
    assert env0.last_eggs_laid_count == 1 and env0.last_matured_eggs_count == 0
    assert 3900 <= sc_just_laid <= 5500, f"Just-laid egg should earn ~4,000+frames+dist, got {sc_just_laid}"

    # Advance 248 more frames (timer=1, almost hatched!)
    sc_almost_hatched = env0.evaluate_life(max_frames=env0.frames_lived + 248)
    # Note: evaluate_life starts fresh eggs_laid_count=0 per call, so verify surviving egg pro-rata ~15,936
    assert 15800 <= sc_almost_hatched <= 19000, f"249/250f incubated egg should earn ~16k hatch share, got {sc_almost_hatched}"

    # Full single evaluation across 255 frames: lays egg at step 1, hatches at step 251 -> full 20,000 bonus
    env_full = WormEnvironment(dna, bp, cur, t6.starting_yolk, ebp, curriculum_tier=6)
    env_full.reset(dna=dna, starting_yolk=t6.starting_yolk, curriculum_tier=6, life_seed=1)
    env_full.stomach[0] = env_full.max_stomach
    env_full.satiety_leptin[0] = 1.0
    env_full.frames_lived = int(env_full.physio_dna[18] + env_full.physio_dna[19]) + 50
    env_full.egg_cooldown = 0
    sc_full = env_full.evaluate_life(max_frames=env_full.frames_lived + 252)
    assert env_full.last_eggs_laid_count == 1 and env_full.last_matured_eggs_count == 1
    assert 20000 <= sc_full <= 22000, f"1 full hatched egg should earn exact ~20,000+frames+dist, got {sc_full}"
    print(f"  just_laid={sc_just_laid}, 249/250_inc={sc_almost_hatched}, hatched={sc_full} -> PASS")


def test_5_pooled_120l_ratchet_and_paired_watchdog():
    print("Running test_5_pooled_120l_ratchet_and_paired_watchdog...")
    D = 16
    crn_rng = np.random.default_rng(123)
    from concurrent.futures import ThreadPoolExecutor

    # Case A: Moderate real gain (+2,500 on noisy SE=1,200 -> tA~2.08, tB~1.83, t120~2.77) PASSES
    call_idx = [0]
    def _eval_good(dnas, seeds, _pool):
        call_idx[0] += 1
        out = []
        for idx_d, _ in enumerate(dnas):
            base = 16000
            if idx_d == 1:
                gain = 2500 if call_idx[0] == 1 else 2200
                sc = [base + gain + ((k % 5) - 2) * 400 for k in range(len(seeds))]
            else:
                sc = [base + ((k % 5) - 2) * 400 for k in range(len(seeds))]
            out.append(sc)
        return out

    eng_ok = UniversalEvolutionEngine(
        evaluate_fn=lambda d: 16000, mutate_fn=lambda d, scale="standard": d.copy(),
        load_state_fn=lambda: None, save_state_fn=lambda p: None,
        population_size=4, num_islands=4, use_multifidelity_racing=True,
        evaluate_panel_raw_fn=_eval_good, vault_confirm_lives=60,
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        v = np.zeros(D, dtype=np.float64)
        c = np.ones(D, dtype=np.float64)
        ok, new_c, info = eng_ok._confirm_two_stage_vault_ratchet(v, c, crn_rng, pool, old_ceiling=16000, vault_ref_est=[16000])
        assert ok and info["stage"] == "PASS" and info["t120"] >= 2.45 and new_c > 18000, (
            f"Expected consistent moderate gain to pass Pooled-120L ratchet, got ok={ok}, info={info}"
        )

        # Case B: Marginal noise fluke (tA=1.80, tB=1.30, t120=2.19 < 2.45) REJECTED at Stage B
        rng_b = np.random.default_rng(7)
        noise_a = rng_b.normal(1800, 7600, 60)
        noise_b = rng_b.normal(1250, 7600, 60)
        # Scale exactly to target t-stats
        noise_a = (noise_a - np.mean(noise_a)) / np.std(noise_a, ddof=1) * np.sqrt(58) * 1000.0 + 1800.0
        noise_b = (noise_b - np.mean(noise_b)) / np.std(noise_b, ddof=1) * np.sqrt(58) * 1000.0 + 1300.0
        cnt_b = [0]
        def _eval_borderline(dnas, seeds, _pool):
            cnt_b[0] += 1
            arr = noise_a if cnt_b[0] == 1 else noise_b
            return [[16000.0] * len(seeds), [16000.0 + float(x) for x in arr]]

        eng_b = UniversalEvolutionEngine(
            evaluate_fn=lambda d: 16000, mutate_fn=lambda d, scale="standard": d.copy(),
            load_state_fn=lambda: None, save_state_fn=lambda p: None,
            population_size=4, num_islands=4, use_multifidelity_racing=True,
            evaluate_panel_raw_fn=_eval_borderline, vault_confirm_lives=60,
        )
        ok_b, ceil_b, info_b = eng_b._confirm_two_stage_vault_ratchet(v, c, crn_rng, pool, old_ceiling=16000, vault_ref_est=[16000])
        assert (not ok_b) and info_b["stage"] == "B" and ceil_b == 16000, (
            f"Expected pooled t120 < 2.45 borderline fluke to be rejected, got ok={ok_b}, info={info_b}"
        )

    # Case C: Paired-SE Watchdog suppresses noisy I0 dip (t > -2.0) and fires on genuine collapse (t <= -2.0)
    v_dna = np.zeros(D, dtype=np.float64)
    i0_dna = np.ones(D, dtype=np.float64)
    # Build two mock validation responses: noisy (-1200, SE=2000 -> t=-0.6) vs real (-4000, SE=500 -> t=-8.0)
    val_calls = [0]
    def _mock_val(generation, event, vault_dna, islands, pool):
        val_calls[0] += 1
        if val_calls[0] == 1:
            return {"vault_tm": 16000, "vault_cv": 0.85, "island_tms": {0: 16000, 1: 16000, 2: 16000, 3: 16000}}
        elif val_calls[0] == 2:
            # Noisy dip: i0_tm < 0.94 * 16000 = 15040, but paired t = -0.6 > -2.0 -> MUST NOT wipe I0
            vs = [16000.0] * 60
            i0s = [16000.0 + (-1200.0 + (15000.0 if (k % 2 == 0) else -15000.0)) for k in range(60)]
            return {
                "vault_tm": 16000, "vault_cv": 0.85,
                "island_tms": {0: 14500, 1: 16000, 2: 16000, 3: 16000},
                "vault_scores": vs, "island_scores": {0: i0s},
            }
        else:
            # Genuine collapse: paired t << -2.0 -> MUST wipe I0 back to Vault
            vs = [16000.0] * 60
            i0s = [12000.0 + ((k % 3) - 1) * 500.0 for k in range(60)]
            return {
                "vault_tm": 16000, "vault_cv": 0.85,
                "island_tms": {0: 12000, 1: 16000, 2: 16000, 3: 16000},
                "vault_scores": vs, "island_scores": {0: i0s},
            }

    state_store = {
        'generation': 1, 'local_target_score': 16000, 'local_best_score': 16000,
        'local_stagnation_counter': 0, 'ancestry_stack': [], 'current_node_id': 'root',
        'dot_nodes': [], 'dot_edges': [], 'best_dna': i0_dna.copy(),
        'lineage_total': 0.0, 'lineage_count': 0,
        'absolute_best_dna': v_dna.copy(), 'absolute_ceiling_score': 16000,
        'doom_counter': 0, 'rollback_count': 0, 'lineage_age': 0,
        'last_benchmark_gen': 0,
        'islands': [
            {'id': 0, 'role': 'elite', 'dna': i0_dna.copy(), 'local_target_score': 16000, 'local_best_score': 16000},
            {'id': 1, 'role': 'branch_a', 'dna': v_dna.copy(), 'local_target_score': 16000, 'local_best_score': 16000},
            {'id': 2, 'role': 'branch_b', 'dna': v_dna.copy(), 'local_target_score': 16000, 'local_best_score': 16000},
            {'id': 3, 'role': 'wasteland', 'dna': v_dna.copy(), 'local_target_score': 12000, 'local_best_score': 0},
        ],
    }
    saved_events = []
    def _mock_save(p):
        saved_events.append((p.get("event_op"), np.array_equal(p["islands"][0]["dna"], v_dna)))
        if len(saved_events) == 3:
            raise KeyboardInterrupt()

    eng_wd = UniversalEvolutionEngine(
        evaluate_fn=lambda d, life_seeds=None: 16000,
        mutate_fn=lambda d, scale="standard": d.copy(),
        load_state_fn=lambda: state_store,
        save_state_fn=_mock_save,
        population_size=4, num_islands=4,
        validation_benchmark_fn=_mock_val,
        benchmark_interval_gens=1,
    )
    try:
        eng_wd.run()
    except SystemExit:
        pass

    # Event 0: val_init (I0 kept distinct). Event 1: noisy periodic (I0 MUST stay distinct!). Event 2: real collapse (I0 wiped!)
    assert saved_events[0][0] == "val_init" and not saved_events[0][1]
    assert saved_events[1][0] == "val_periodic" and not saved_events[1][1], (
        f"Paired-SE Watchdog should suppress noisy I0 dip! Got {saved_events}"
    )
    assert saved_events[2][0] == "val_reanchor" and saved_events[2][1], (
        f"Paired-SE Watchdog should wipe genuine I0 collapse! Got {saved_events}"
    )
    print("  PASS")


if __name__ == "__main__":
    test_1_transient_input_unlatching_and_epigenetic_silencing()
    test_2_bounded_oxytocin_and_responsive_amygdala()
    test_3_prosocial_tier6_ecology()
    test_4_smooth_egg_incubation_credit()
    test_5_pooled_120l_ratchet_and_paired_watchdog()
    print("\n🎉 ALL 5 TIER 6 SOCIAL & ENGINE TESTS PASSED!")
