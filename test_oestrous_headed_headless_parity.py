# test_oestrous_headed_headless_parity.py
# Verifies infradian neuroendocrine oestrous cycle parity across Headless (evaluate_life),
# Headed (step), and runners/headed.py rendering.
# All comments strictly use Python # syntax throughout.
import math
import numpy as np

from models.organism import OrganismBlueprint
from models.environment import EnvironmentBlueprint
from core.curriculum import Curriculum
from core.genetics import generate_dna
from systems.simulator import WormEnvironment, advance_oestrous_cycle_step
from systems.mmo_protocol import (
    OESTROUS_PERIOD_FRAMES,
    OESTRUS_DIOESTRUS,
    OESTRUS_PROESTRUS,
    OESTRUS_OESTRUS,
    OESTRUS_METOESTRUS,
    OESTRUS_ENTRY_PHASE,
    METOESTRUS_ENTRY_PHASE,
    TWO_PI,
)


def _make_env(tier=4, seed=256087, life_seed=4242):
    bp = OrganismBlueprint("species_org_v12.json", seed=seed)
    curr = Curriculum(blueprint=bp, seed=seed)
    env_bp = EnvironmentBlueprint(width=900.0, height=800.0, num_foods=0, num_birds=0)
    dna = np.concatenate([np.zeros(bp.synapse_count, dtype=np.float64), bp.physio_start.copy()])
    dna[bp.synapse_count + 18] = 40.0
    dna[bp.synapse_count + 19] = 40.0
    env = WormEnvironment(dna, bp, curr, 4600.0, env_bp, curriculum_tier=tier)
    env.reset(dna=dna, starting_yolk=4600.0, curriculum_tier=tier, life_seed=life_seed)
    return env, bp, curr, env_bp, dna


def test_1_juvenile_quiescence_and_pubertal_oestrus():
    env, _, _, _, _ = _make_env(tier=4)
    # Juvenile frames (< 80) stay strictly in DIOESTRUS parked at OESTRUS_ENTRY_PHASE
    env.egg_cooldown = 0
    env.stomach[0] = env.max_stomach
    env.satiety_leptin[0] = 1.0
    for _ in range(10):
        env.step(fast_mode=True)
    assert env.oestrous_stage == OESTRUS_DIOESTRUS
    assert abs(env.oestrous_phase - OESTRUS_ENTRY_PHASE) < 1e-12
    assert env.eggs_laid_total == 0

    # Advancing to adulthood opens first fertile OESTRUS window immediately
    env.frames_lived = 80
    env.stomach[0] = env.max_stomach
    env.satiety_leptin[0] = 1.0
    env.egg_cooldown = 0
    env.step(fast_mode=True)
    assert env.eggs_laid_total == 1, "First fertile pubertal OESTRUS should allow immediate egg lay"
    # Post-ovulatory jump enters METOESTRUS immediately
    assert env.oestrous_stage == OESTRUS_METOESTRUS
    assert abs(env.oestrous_phase - METOESTRUS_ENTRY_PHASE) < 1e-12
    print("  PASS test_1_juvenile_quiescence_and_pubertal_oestrus")


def test_2_metoestrus_refractory_blocks_relay_until_next_oestrus():
    env, _, _, _, _ = _make_env(tier=4)
    env.frames_lived = 200
    env.egg_cooldown = 0
    env.stomach[0] = env.max_stomach
    env.satiety_leptin[0] = 1.0
    env.step(fast_mode=True)
    assert env.eggs_laid_total == 1
    assert env.oestrous_stage == OESTRUS_METOESTRUS

    # Even after clearing egg_cooldown and topping off energy, METOESTRUS/DIOESTRUS/PRO-OESTRUS block re-lay
    env.egg_cooldown = 0
    env.stomach[0] = env.max_stomach
    env.satiety_leptin[0] = 1.0
    for _ in range(400):
        env.stomach[0] = env.max_stomach
        env.satiety_leptin[0] = 1.0
        env.step(fast_mode=True)
    assert env.eggs_laid_total == 1, f"Luteal/quiescent phase must block re-lay, laid={env.eggs_laid_total}"

    # Jump right into late PRO-OESTRUS -> crosses into OESTRUS and lays 2nd clutch
    env.oestrous_state[0] = (0.6795 * TWO_PI)
    env.oestrous_state[1] = float(OESTRUS_PROESTRUS)
    env.egg_cooldown = 0
    env.stomach[0] = env.max_stomach
    env.satiety_leptin[0] = 1.0
    laid_second = False
    for _ in range(20):
        env.stomach[0] = env.max_stomach
        env.satiety_leptin[0] = 1.0
        env.step(fast_mode=True)
        if env.eggs_laid_total >= 2:
            laid_second = True
            break
    assert laid_second, "Re-entering OESTRUS must unlock next clutch"
    assert env.oestrous_stage == OESTRUS_METOESTRUS
    print("  PASS test_2_metoestrus_refractory_blocks_relay_until_next_oestrus")


def test_3_hypothalamic_amenorrhea_stall():
    start_phase = 0.62 * TWO_PI
    st_well = np.array([start_phase, float(OESTRUS_PROESTRUS)], dtype=np.float64)
    st_starve = np.array([start_phase, float(OESTRUS_PROESTRUS)], dtype=np.float64)
    st_lept = np.array([start_phase, float(OESTRUS_PROESTRUS)], dtype=np.float64)
    st_trauma = np.array([start_phase, float(OESTRUS_PROESTRUS)], dtype=np.float64)
    wx = np.array([450.0], dtype=np.float64)
    wy = np.array([400.0], dtype=np.float64)
    b_act = np.zeros(2, dtype=np.bool_)
    b_x = np.zeros(2, dtype=np.float64)
    b_y = np.zeros(2, dtype=np.float64)
    b_ph = np.zeros(2, dtype=np.float64)

    for _ in range(100):
        advance_oestrous_cycle_step(st_well, True, 0.80, 0.70, True, False, wx, wy, b_act, b_x, b_y, b_ph)
        advance_oestrous_cycle_step(st_starve, True, 0.20, 0.70, True, False, wx, wy, b_act, b_x, b_y, b_ph)
        advance_oestrous_cycle_step(st_lept, True, 0.80, 0.25, True, False, wx, wy, b_act, b_x, b_y, b_ph)
        advance_oestrous_cycle_step(st_trauma, True, 0.80, 0.70, True, True, wx, wy, b_act, b_x, b_y, b_ph)

    d_well = st_well[0] - start_phase
    for label, st in (("starvation", st_starve), ("low_leptin", st_lept), ("trauma", st_trauma)):
        ratio = (st[0] - start_phase) / d_well
        assert 0.18 <= ratio <= 0.22, f"{label} amenorrhea ratio expected ~0.20, got {ratio:.3f}"
    print("  PASS test_3_hypothalamic_amenorrhea_stall")


def test_4_whitten_synchrony_and_tier6_neuroendocrine_pulse():
    # Whitten synchrony with nearby active Tier 6 bot (<= 90 px)
    wx = np.array([450.0], dtype=np.float64)
    wy = np.array([400.0], dtype=np.float64)
    b_act = np.array([True], dtype=np.bool_)
    b_x = np.array([490.0], dtype=np.float64)  # 40 px away
    b_y = np.array([400.0], dtype=np.float64)
    st_sync = np.array([0.10 * TWO_PI, float(OESTRUS_DIOESTRUS)], dtype=np.float64)
    b_ph = np.array([0.40 * TWO_PI], dtype=np.float64)
    gap_init = abs((b_ph[0] - st_sync[0] + math.pi) % TWO_PI - math.pi)
    for _ in range(150):
        advance_oestrous_cycle_step(st_sync, True, 0.80, 0.70, True, False, wx, wy, b_act, b_x, b_y, b_ph)
    gap_after = abs((b_ph[0] - st_sync[0] + math.pi) % TWO_PI - math.pi)
    assert gap_after < gap_init * 0.85, f"Whitten synchrony should shrink phase gap ({gap_init:.3f} -> {gap_after:.3f})"

    # Tier 6 OESTRUS raises oxytocin/dopamine; Tier 4 (OXYTOCIN_PVN locked) does not add oestrous pulse
    e6, bp6, _, _, _ = _make_env(tier=6)
    e6.frames_lived = 200
    e6.egg_cooldown = 999
    e6.oestrous_state[:] = [0.75 * TWO_PI, float(OESTRUS_OESTRUS)]
    e6.oxytocin.fill(0.0)
    e6.dopamine.fill(0.0)
    e6.stomach[0] = e6.max_stomach
    e6.satiety_leptin[0] = 0.8
    e6.step(fast_mode=True)
    assert float(np.mean(e6.oxytocin)) > 0.0, "Tier 6 OESTRUS should boost oxytocin"
    assert float(np.mean(e6.dopamine)) > 0.0, "Tier 6 OESTRUS with active bots should boost dopamine"
    print("  PASS test_4_whitten_synchrony_and_tier6_neuroendocrine_pulse")


def test_5_headless_vs_headed_parity_and_crn_determinism():
    e_gui, _, _, _, _ = _make_env(tier=6, life_seed=9091)
    e_hl_1, _, _, _, _ = _make_env(tier=6, life_seed=9091)
    e_hl_2, _, _, _, _ = _make_env(tier=6, life_seed=9091)

    for e in (e_gui, e_hl_1, e_hl_2):
        e.frames_lived = 200
        e.egg_cooldown = 0
        e.stomach[0] = e.max_stomach
        e.satiety_leptin[0] = 0.9

    for _ in range(30):
        e_gui.step(fast_mode=True)
    sc1 = e_hl_1.evaluate_life(max_frames=230)
    sc2 = e_hl_2.evaluate_life(max_frames=230)

    assert sc1 == sc2, f"CRN determinism broken: {sc1} vs {sc2}"
    assert e_gui.oestrous_stage == e_hl_1.oestrous_stage == OESTRUS_METOESTRUS
    assert abs(e_gui.oestrous_phase - e_hl_1.oestrous_phase) < 1e-12, (
        f"Headed vs Headless oestrous phase mismatch: {e_gui.oestrous_phase} vs {e_hl_1.oestrous_phase}"
    )
    assert np.allclose(e_gui.bots_oestrous_phase, e_hl_1.bots_oestrous_phase, atol=1e-12)
    print("  PASS test_5_headless_vs_headed_parity_and_crn_determinism")


def test_6_headed_ui_renders_all_oestrous_stages():
    import pygame
    from runners import headed as headed_mod
    pygame.init()
    env, bp, _, _, _ = _make_env(tier=6)
    surf = pygame.Surface((1200, 1020))
    for st, ph in (
        (OESTRUS_DIOESTRUS, 0.20 * TWO_PI),
        (OESTRUS_PROESTRUS, 0.60 * TWO_PI),
        (OESTRUS_OESTRUS, 0.78 * TWO_PI),
        (OESTRUS_METOESTRUS, 0.92 * TWO_PI),
    ):
        env.oestrous_state[:] = [ph, float(st)]
        headed_mod.draw_three_panel_anatomical_display(surf, env=env, blueprint=bp, width=1000, cpg_history=[0.0])
    assert int(np.sum(pygame.surfarray.array3d(surf))) > 100000
    print("  PASS test_6_headed_ui_renders_all_oestrous_stages")


if __name__ == "__main__":
    test_1_juvenile_quiescence_and_pubertal_oestrus()
    test_2_metoestrus_refractory_blocks_relay_until_next_oestrus()
    test_3_hypothalamic_amenorrhea_stall()
    test_4_whitten_synchrony_and_tier6_neuroendocrine_pulse()
    test_5_headless_vs_headed_parity_and_crn_determinism()
    test_6_headed_ui_renders_all_oestrous_stages()
    print("\nALL 6 OESTROUS HEADED/HEADLESS PARITY TESTS PASSED!")
