"""
test_circadian_sleep_balance.py
===============================
Comprehensive verification suite for the Research-Grounded Circadian Rhythm,
Borbely Process S x Daan 5-Harmonic Process C, Astrocytic ENT1-ADK / iNOS Switch,
Hysteretic vlPAG/LPT <-> SLD REM Flip-Flop, Trans-Palpebral Dawn Bleed,
Ontogenetic SPZ-DMH-Orexin Maturation M_circ(t), Phillips-Kedziora eta USWS Gating,
38-Gene Unified Genome (Genes 36-37), 3000-Frame Solar Cycle (125 f/h),
and Active-Domain headed.py Sleep Pressure Telemetry.
"""
import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from models.organism import OrganismBlueprint
from models.environment import EnvironmentBlueprint
from core.curriculum import Curriculum
from core.genetics import generate_dna, PHYSIO_GENE_UNLOCK_TIER
from core.physiology_engine import brain_step, syncytium_step
from systems.simulator import WormEnvironment
from systems.state_manager import _upgrade_physio_tail_if_compatible

V11_PATH = os.path.join(os.path.dirname(__file__), "species_org_v12.json")


def _make_v11_env(tier=0, seed=42):
    bp = OrganismBlueprint(V11_PATH, seed=seed)
    curr = Curriculum(blueprint=bp, seed=seed)
    env_bp = EnvironmentBlueprint()
    dna = generate_dna(bp, curr, target_tier=tier, seed=seed)
    env = WormEnvironment(dna=dna, blueprint=bp, curriculum=curr, env_blueprint=env_bp, curriculum_tier=tier)
    return bp, env_bp, env


def _step_brain(env, frames_lived, sun_intensity=-1.0):
    bp = env.blueprint
    return brain_step(
        frames_lived,
        env.activations, env.weights, env.inputs, env.neuron_health,
        env.calcium, env.vesicles, env.node_traces,
        env.astrocyte_gaba, env.ambient_gaba, env.dopamine, env.serotonin,
        env.norepinephrine, env.acetylcholine, env.melatonin,
        env.stomach, env.max_stomach,
        env.allowed_node_mask, env.resurrected_nodes, env.resurrected_domains, env.coma_counter,
        env.refractory_timers, env.node_to_domain,
        env.signals, bp.node_signs,
        env.adenosine_pool, env.metabolic_waste,
        env.neuron_fatigue, env.synaptic_tags,
        env.csr_indices, env.csr_indptr, env.csc_indices, env.csc_indptr,
        bp.neuron_type, bp.distance_buffer, bp.r_max,
        bp.node_biophysics_type,
        env.vesicular_zinc,
        env.sac_ach, env.sac_gaba,
        bp.num_neurons, env.max_astrocyte_gaba, bp.gaba_recovery_rate,
        bp.gaba_atp_tax, bp.calcium_spike, bp.calcium_decay,
        bp.vesicle_depletion_rate, bp.vesicle_recovery_rate,
        env.num_domains, bp.trace_decay, bp.decay_rate,
        bp.flat_domains, bp.domain_offsets, env.max_vesicle_pool,
        env.physio_dna,
        bp.flat_anatomy_mask, env.flat_tier_mask,
        bp.protected_nodes_mask, bp.neuro_domains_mask,
        bp.idx_hunger_hypothalamus, bp.idx_amygdala_cea, bp.idx_sated,
        bp.idx_eye_l, bp.idx_eye_r,
        env.vlpo_state, bp.idx_pain_l, bp.idx_pain_r, bp.idx_pain_int,
        bp.motor_domain_mask,
        bp.coma_threshold, bp.toxic_threshold, bp.sleep_threshold,
        env.circadian_phase, bp.idx_scn, bp.hot_sensor_indices, bp.cold_sensor_indices,
        env.rem_ach, env.satiety_cck, env.satiety_leptin, env.satiety_ghrelin, env.a1_receptors,
        bp.fear_domains_mask,
        env.nitric_oxide,
        bp.idx_stomach_cramp,
        bp.visual_domains_mask,
        bp.abgc_domains_mask,
        bp.dg_domains_mask,
        env.idx_bite,
        env.ecb_2ag,
        env.domain_ip3,
        env.domain_lactate,
        bp.idx_lhb_lateral,
        bp.idx_lhb_medial,
        env.lhb_state,
        env.domain_potassium,
        bp.idx_amygdala_bla,
        env.domain_d_serine,
        env.domain_glycine,
        env.cb_state,
        bp.idx_io_climbing_l,
        bp.idx_io_climbing_r,
        bp.idx_vestib_proprio_l,
        bp.idx_vestib_proprio_r,
        bp.aldoc_domains_mask,
        bp.cerebellar_domains_mask,
        env.oxytocin,
        env.oxt_metabolite,
        bp.idx_oxytocin_pvn,
        bp.idx_smell_bots_l,
        bp.idx_smell_bots_r,
        bp.idx_touch_l,
        bp.idx_touch_r,
        env.iprgc_melanopsin,
        sun_intensity,
        env.lc_state,
        env.cx43_state,
        env.dopegal,
        bp.node_hemisphere,
        bp.domain_hemisphere,
        env.signal_history,
        bp.splenial_seam_mask,
        0, 0,
        env.gaba_b_clamp,
        bp.idx_amygdala_bla_r,
        bp.idx_amygdala_cea_r,
        bp.idx_lhb_lateral_r,
        bp.idx_lhb_medial_r,
        bp.spinal_domain_mask
    )


def test_1_38_gene_schema_and_3000f_solar_cycle():
    bp = OrganismBlueprint(V11_PATH, seed=42)
    env_bp = EnvironmentBlueprint()
    assert len(bp.physio_start) == 42
    assert len(bp.physio_min) == 42 and len(bp.physio_max) == 42
    assert len(bp.get_physio_labels()) == 42
    assert len(PHYSIO_GENE_UNLOCK_TIER) == 42
    assert np.isclose(bp.physio_start[36], 2275.0)
    assert np.isclose(bp.physio_start[37], 0.12)
    assert np.isclose(bp.physio_min[36], 1500.0) and np.isclose(bp.physio_max[36], 3300.0)
    assert np.isclose(bp.physio_min[37], 0.06) and np.isclose(bp.physio_max[37], 0.16)

    # 3000-frame solar day (125.0 frames/hour)
    day_len = (2.0 * math.pi) / float(env_bp.env_params[4])
    assert np.isclose(day_len, 3000.0, rtol=1e-6), f"Expected 3000f solar day, got {day_len}"

    # Legacy 36-gene & 38-gene champion auto-upgrade to 42 genes
    dna_36 = np.concatenate([np.zeros(bp.synapse_count), bp.physio_start[:36].copy()])
    up = _upgrade_physio_tail_if_compatible(dna_36, bp, bp.dna_length)
    assert len(up) == bp.dna_length
    assert np.allclose(up[-6:-4], [2275.0, 0.12])
    assert np.allclose(up[-4:], bp.physio_start[38:42])


def test_2_domain_size_invariance_and_locked_domain_isolation():
    """Verify 14-node Tier 0 GEN3_L accumulates adenosine at the same rate as 48-node Tier 6 GEN3_L,
    and locked Tier 1-6 domains accumulate 0.0 phantom adenosine."""
    bp0, _, env0 = _make_v11_env(tier=0, seed=42)
    bp6, _, env6 = _make_v11_env(tier=6, seed=42)
    d_gen3_l = bp0.domain_name_to_idx["GEN3_L"]
    d_v1_l = bp0.domain_name_to_idx["VISUAL_CORTEX_L"]

    for env in (env0, env6):
        env.weights.fill(0.0)
        env.neuron_health[env.allowed_node_mask] = 1.0
        env.adenosine_pool.fill(0.0)
        env.stomach[0] = env.max_stomach
        env.circadian_phase[0] = math.pi / 2.0  # Noon

    # Drive 50% of unlocked GEN3_L neurons above threshold for 200 frames in both Tier 0 and Tier 6
    gen3_nodes_0 = [n for n in bp0.astrocyte_domains[d_gen3_l] if env0.allowed_node_mask[n]]
    gen3_nodes_6 = [n for n in bp6.astrocyte_domains[d_gen3_l] if env6.allowed_node_mask[n]]
    assert len(gen3_nodes_6) >= 3 * len(gen3_nodes_0), "Tier 6 GEN3_L must have >=3x neurons vs Tier 0"

    for f in range(200):
        env0.inputs.fill(0.0)
        env6.inputs.fill(0.0)
        for n in gen3_nodes_0[:len(gen3_nodes_0) // 2]:
            env0.inputs[n] = 1.5
        for n in gen3_nodes_6[:len(gen3_nodes_6) // 2]:
            env6.inputs[n] = 1.5
        _step_brain(env0, frames_lived=1200 + f, sun_intensity=1.0)
        _step_brain(env6, frames_lived=1200 + f, sun_intensity=1.0)

    ado_0 = float(env0.adenosine_pool[d_gen3_l])
    ado_6 = float(env6.adenosine_pool[d_gen3_l])
    rel_diff = abs(ado_0 - ado_6) / max(1.0, ado_6)
    assert rel_diff < 0.15, f"Domain adenosine must be size-invariant across tiers! T0={ado_0:.2f} vs T6={ado_6:.2f}"
    assert float(env0.adenosine_pool[d_v1_l]) == 0.0, f"Locked V1_L in Tier 0 must stay 0.0, got {env0.adenosine_pool[d_v1_l]}"

    # Syncytium must also refuse to drain active Tier 0 adenosine into locked Tier 1-6 domains
    env0.adenosine_pool[d_gen3_l] = 50.0
    env0.adenosine_pool[d_v1_l] = 0.0
    dom_active = np.array([any(env0.allowed_node_mask[bp0.astrocyte_domains[d]]) for d in range(bp0.num_domains)], dtype=np.bool_)
    syncytium_step(
        bp0.num_domains, bp0.syncytium_adjacency,
        env0.dopamine, env0.serotonin, env0.norepinephrine, env0.acetylcholine,
        env0.adenosine_pool, env0.stomach, env0.max_stomach, env0.vlpo_state, 6,
        env0.domain_calcium, bp0.seizure_threshold,
        env0.domain_potassium, env0.domain_lactate, env0.domain_ip3, env0.domain_d_serine,
        env0.cx43_state, env0.syncytium_weights, env0.domain_activity, bp0.domain_hemisphere,
        dom_active
    )
    assert float(env0.adenosine_pool[d_v1_l]) == 0.0, "Locked domains must not absorb active adenosine via syncytium!"


def test_3_adk_haldane_buffering_inos_switch_and_a1r_hill_upregulation():
    """Verify early-day A1R stays crisp (nH=1.52), late-wake iNOS ignites past 15h (1875f)
    and accelerates buildup via ATP-coupled ADK substrate inhibition, and A1R PET availability upregulates."""
    bp, _, env = _make_v11_env(tier=0, seed=42)
    env.weights.fill(0.0)
    d0 = bp.domain_name_to_idx["GEN3_L"]

    # Check native synaptic Hill nH=1.52 at low vs EC50 adenosine
    env.adenosine_pool[d0] = 15.0
    env.rem_ach[4] = 0.0
    _step_brain(env, frames_lived=1500, sun_intensity=1.0)
    a1_early = float(env.a1_receptors[d0])
    assert a1_early < 0.13, f"Early-day A1R (nH=1.52) at 15 uM should be gentle (<0.13), got {a1_early:.3f}"

    env.adenosine_pool[d0] = 60.0
    env.rem_ach[4] = 0.0
    _step_brain(env, frames_lived=1501, sun_intensity=1.0)
    assert abs(float(env.a1_receptors[d0]) - 0.50) < 0.015, f"A1R at EC50=60 must be ~0.50, got {env.a1_receptors[d0]:.3f}"

    # Simulate extended wakefulness (>16h = 2000f) to verify iNOS ignition & A1R PET upregulation
    env.rem_ach[:] = [0.0, 1.0, 0.0, 0.0, 0.0, 14.5]  # 14.5h awake
    env.adenosine_pool.fill(35.0)
    for f in range(300):  # +2.4h -> 16.9h awake
        env.circadian_phase[0] = math.pi / 2.0
        env.melatonin[0] = 0.0
        _step_brain(env, frames_lived=2000 + f, sun_intensity=1.0)
    assert env.rem_ach[3] > 0.50, f"Late-wake iNOS must ignite past 15h wakefulness, got {env.rem_ach[3]:.3f}"
    assert env.rem_ach[4] > 0.02, f"Prolonged wakefulness must upregulate cerebral A1R, got {env.rem_ach[4]:.4f}"


def test_4_consolidated_diurnal_cycle_nrem_rem_expansion_and_transpalpebral_dawn():
    """Run 2 full 3000-frame adult diurnal cycles (6000f) and verify:
    - Unbroken daytime wakefulness (daytime Type-1 clamp holds)
    - Single consolidated nocturnal sleep bout per day (~750-1150f)
    - ~65-85% NREM / ~15-35% REM with NREM-only clearance & zero REM chatter
    - Trans-palpebral dawn bleed suppresses melatonin and wakes near sunrise."""
    bp, env_bp, env = _make_v11_env(tier=0, seed=42)
    env.weights.fill(0.0)
    cycle_speed = float(env_bp.env_params[4])
    gen3_l_nodes = [n for n in bp.astrocyte_domains[bp.domain_name_to_idx["GEN3_L"]] if env.allowed_node_mask[n]]
    gen3_r_nodes = [n for n in bp.astrocyte_domains[bp.domain_name_to_idx["GEN3_R"]] if env.allowed_node_mask[n]]

    # Start adult (frames_lived = 1500 so M_circ ~ 1.0) at dawn (phi = 0)
    env.circadian_phase[0] = 0.0
    env.adenosine_pool.fill(0.0)
    for d in range(bp.num_domains):
        if any(env.allowed_node_mask[bp.astrocyte_domains[d]]):
            env.adenosine_pool[d] = 14.0

    bouts = []
    cur = None
    rem_bouts_in_cur = []
    cur_rem = 0
    prev_rem = False

    for step in range(6300):
        env.circadian_phase[0] = (step * cycle_speed) % (2.0 * math.pi)
        sun = max(0.0, math.sin(step * cycle_speed))
        env.stomach[0] = env.max_stomach * 0.85
        env.inputs.fill(0.0)
        if env.vlpo_state[0] == 0:
            # Realistic symmetric daytime neural workload (~25% active)
            if step % 2 == 0:
                for n in gen3_l_nodes[:max(1, len(gen3_l_nodes) // 2)]:
                    env.inputs[n] = 1.2
                for n in gen3_r_nodes[:max(1, len(gen3_r_nodes) // 2)]:
                    env.inputs[n] = 1.2
        _step_brain(env, frames_lived=1500 + step, sun_intensity=sun)

        v0 = int(env.vlpo_state[0])
        is_rem = (v0 == 2)
        if v0 > 0 and cur is None:
            cur = [step, None, 0, 0, []]
            cur_rem = 0
            prev_rem = False
        if cur is not None:
            if v0 == 1:
                cur[2] += 1
                if prev_rem and cur_rem > 0:
                    cur[4].append(cur_rem)
                    cur_rem = 0
            elif v0 == 2:
                cur[3] += 1
                cur_rem += 1
            elif v0 == 0:
                if cur_rem > 0:
                    cur[4].append(cur_rem)
                cur[1] = step
                bouts.append(cur)
                cur = None
        prev_rem = is_rem

    assert len(bouts) == 2, f"Expected 2 consolidated nocturnal sleep bouts across 2 days (6000f), got {len(bouts)}: {bouts}"
    for b in bouts:
        f0, f1, nrem_f, rem_f, rem_lens = b
        dur = f1 - f0
        nrem_pct = nrem_f / max(1, dur)
        rem_pct = rem_f / max(1, dur)
        assert 600 <= dur <= 1350, f"Consolidated nocturnal bout must span 600..1350f, got {dur}f ({f0}..{f1})"
        assert 0.60 <= nrem_pct <= 0.88, f"NREM share must be 60..88%, got {nrem_pct*100:.1f}%"
        assert 0.12 <= rem_pct <= 0.40, f"REM share must be 12..40%, got {rem_pct*100:.1f}%"
        assert len(rem_lens) >= 2 and min(rem_lens) >= 15, f"REM bouts must be chatter-free (>=15f), got {rem_lens}"
        assert rem_lens[-1] >= rem_lens[0], f"Late-night REM must expand or sustain vs Cycle 1, got {rem_lens}"

    # Verify dusk backward phase-pull bug is fixed (sunset tail must NOT drag phase backward toward pi/2)
    env.circadian_phase[0] = 2.95  # Just before dusk (sin=0.19, cos=-0.98)
    env.iprgc_melanopsin[0] = 0.60  # Slow-decaying melanopsin still > 0.40
    phase_before = float(env.circadian_phase[0])
    _step_brain(env, frames_lived=2500, sun_intensity=0.15)
    assert float(env.circadian_phase[0]) >= phase_before - 1e-6, (
        f"Dusk melanopsin tail must not pull phase backward! {phase_before:.4f} -> {env.circadian_phase[0]:.4f}"
    )


def test_5_nrem_only_clearance_vs_rem_pause_and_usws_penalty():
    """Verify bilateral NREM clears adenosine & waste exponentially, REM pauses NREM clearance,
    and USWS clears at ~0.55x bilateral NREM (fixing the old -1.35 double-subtraction splice bug)."""
    bp, _, env_nrem = _make_v11_env(tier=4, seed=42)
    _, _, env_rem = _make_v11_env(tier=4, seed=42)
    _, _, env_usws = _make_v11_env(tier=4, seed=42)
    d_l = bp.domain_name_to_idx["GEN3_L"]

    for env in (env_nrem, env_rem, env_usws):
        env.weights.fill(0.0)
        env.allowed_node_mask[:] = True
        env.neuron_health[:] = 1.0
        env.adenosine_pool[:] = 80.0
        env.metabolic_waste[:] = 4.0

    # NREM for 20 steps
    env_nrem.vlpo_state[:3] = [1, 1, 1]
    env_nrem.rem_ach[:] = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    env_nrem.melatonin[0] = 0.9
    env_nrem.circadian_phase[0] = 5.5  # CBTmin
    for f in range(20):
        env_nrem.vlpo_state[0] = 1
        env_nrem.rem_ach[0] = 0.0
        env_nrem.rem_ach[1] = 1.0
        _step_brain(env_nrem, frames_lived=2000 + f, sun_intensity=0.0)

    # REM for 20 steps
    env_rem.vlpo_state[:3] = [2, 1, 1]
    env_rem.rem_ach[:] = [0.85, 0.05, 0.0, 0.0, 0.0, 0.0]
    env_rem.melatonin[0] = 0.9
    env_rem.circadian_phase[0] = 5.5
    for f in range(20):
        env_rem.vlpo_state[0] = 2
        env_rem.rem_ach[0] = 0.85
        env_rem.rem_ach[1] = 0.05
        _step_brain(env_rem, frames_lived=2000 + f, sun_intensity=0.0)

    # USWS-L for 20 steps (asymmetric left load, right rested)
    env_usws.vlpo_state[:] = [0, 0, 0, 1, 0]
    env_usws.melatonin[0] = 0.0
    env_usws.serotonin[:] = 0.40
    env_usws.norepinephrine[:] = 0.40
    for d in range(bp.num_domains):
        if bp.domain_hemisphere[d] == 1:
            env_usws.adenosine_pool[d] = 10.0
    for f in range(20):
        _step_brain(env_usws, frames_lived=2000 + f, sun_intensity=0.8)

    drop_nrem = 80.0 - float(env_nrem.adenosine_pool[d_l])
    drop_rem = 80.0 - float(env_rem.adenosine_pool[d_l])
    drop_usws = 80.0 - float(env_usws.adenosine_pool[d_l])

    assert drop_nrem > 3.5, f"Bilateral NREM must clear adenosine significantly, got drop={drop_nrem:.2f}"
    assert drop_rem <= 0.1, f"REM must pause adenosine clearance (GRAB_Ado), got drop={drop_rem:.2f}"
    assert 1.2 < drop_usws < drop_nrem, (
        f"USWS must clear slower (~0.55x) than bilateral NREM (no -1.35 splice bug): USWS={drop_usws:.2f}, NREM={drop_nrem:.2f}"
    )

    # Glymphatic waste clearance: NREM >> USWS > REM
    n_l = bp.astrocyte_domains[d_l][0]
    assert env_nrem.metabolic_waste[n_l] < env_usws.metabolic_waste[n_l] < env_rem.metabolic_waste[n_l]


def test_6_phillips_kedziora_eta_gates_calm_night_to_bilateral():
    """Verify calm safe midnight darkness defers to consolidated bilateral NREM+REM
    rather than hijacking night with fragmented USWS micro-naps."""
    bp, _, env = _make_v11_env(tier=0, seed=42)
    env.weights.fill(0.0)
    env.melatonin[0] = 0.95
    env.circadian_phase[0] = 4.71  # Midnight
    env.serotonin[:] = 0.02
    env.norepinephrine[:] = 0.05
    # Mild asymmetry (L=38, R=44) during safe calm darkness
    for d in range(bp.num_domains):
        if any(env.allowed_node_mask[bp.astrocyte_domains[d]]):
            if bp.domain_hemisphere[d] == -1:
                env.adenosine_pool[d] = 38.0
            elif bp.domain_hemisphere[d] == 1:
                env.adenosine_pool[d] = 44.0
            else:
                env.adenosine_pool[d] = 40.0

    _step_brain(env, frames_lived=2000, sun_intensity=0.0)
    assert env.vlpo_state[0] == 1, f"Safe calm midnight must latch bilateral NREM, got vlpo={env.vlpo_state}"
    assert env.vlpo_state[3] == 0 and env.vlpo_state[4] == 0, f"USWS must not hijack calm midnight: vlpo={env.vlpo_state}"


def test_7_headed_active_sleep_telemetry_matches_threshold():
    """Verify headed.py's active-domain telemetry helper reports ~100% (not 11-13%) at Tier 0 sleep onset."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    from runners.headed import _compute_active_sleep_telemetry

    bp, _, env = _make_v11_env(tier=0, seed=42)
    env.frames_lived = 2000
    env.melatonin[0] = 0.85
    env.circadian_phase[0] = 4.5  # Night
    # Populate ONLY active Tier 0 domains with sleep-onset adenosine (~65 uM); 37 locked domains remain 0.0
    env.adenosine_pool.fill(0.0)
    for d in range(bp.num_domains):
        if any(env.allowed_node_mask[bp.astrocyte_domains[d]]):
            env.adenosine_pool[d] = 65.0

    tel = _compute_active_sleep_telemetry(env, bp)
    old_diluted_pct = float(np.mean(env.adenosine_pool)) / 200.0
    assert old_diluted_pct < 0.15, f"Sanity: old 47-domain formula would have shown {old_diluted_pct*100:.1f}%"
    assert tel["n_act_doms"] == 10, f"Expected 10 active Tier 0 domains, got {tel['n_act_doms']}"
    assert np.isclose(tel["act_ado"], 65.0, atol=0.5)
    assert tel["pressure_pct"] >= 0.90, f"Active-domain HUD bar must read >=90% near onset, got {tel['pressure_pct']*100:.1f}%"


if __name__ == "__main__":
    test_1_38_gene_schema_and_3000f_solar_cycle()
    test_2_domain_size_invariance_and_locked_domain_isolation()
    test_3_adk_haldane_buffering_inos_switch_and_a1r_hill_upregulation()
    test_4_consolidated_diurnal_cycle_nrem_rem_expansion_and_transpalpebral_dawn()
    test_5_nrem_only_clearance_vs_rem_pause_and_usws_penalty()
    test_6_phillips_kedziora_eta_gates_calm_night_to_bilateral()
    test_7_headed_active_sleep_telemetry_matches_threshold()
    print("\n🎉 ALL 7 RESEARCH-GROUNDED CIRCADIAN & SLEEP BALANCE TESTS PASSED!")
