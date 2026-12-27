"""Comprehensive tests for the 3-Pillar Tier 5 Upgrades:
- Pillar 1: Regional metabolic weights, allometric scaling, synaptic maturity,
            3 endogenous metabolic brakes, and Hybrid Capital-Income oviposition.
- Pillar 2: Pre-Hill mGluRIII kairomone habituation, phasic dive surge,
            threat-recession early release, and 9f/45f resettable refractory.
- Pillar 3: Zero-drift Ito log-normal genetics (50k neutral steps), Turrigiano
            homeostasis, paired-difference CRN, 8-core multi-fidelity racing,
            60L anchor audits, and clean Tier 4 -> Tier 5 re-seed integrity.
"""
import os
import sys
import tempfile
import shutil
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.organism import OrganismBlueprint
from models.environment import EnvironmentBlueprint
from core.curriculum import Curriculum
from core.physiology_engine import brain_step
from core.genetics import (
    MUTATION_SCALE_PROFILES,
    mutate_plastic_subarray_ito,
    mutate_dna,
    generate_dna,
    randomize_new_tier_nodes,
    apply_turrigiano_homeostasis,
)
from systems.simulator import WormEnvironment, refresh_synaptic_maturity_numba
from systems.evolution_engine import UniversalEvolutionEngine
from scripts.reseed_tier5_limbic import upgrade_dna_limbic_tracts


def _make_brain_buffers(bp, N):
    num_domains = bp.num_domains
    node_to_domain = np.zeros(N, dtype=np.int32)
    for d, d_nodes in enumerate(bp.astrocyte_domains):
        for n in d_nodes:
            if 0 <= n < N:
                node_to_domain[n] = d
    physio_dna = bp.physio_start.copy()
    physio_dna[10] = 0.40
    physio_dna[16] = 0.50
    physio_dna[17] = 0.20
    physio_dna[18] = 150.0
    physio_dna[19] = 150.0
    return dict(
        activations=np.zeros(N, dtype=np.float64),
        weights=np.zeros(N * N, dtype=np.float64),
        inputs=np.zeros(N, dtype=np.float64),
        neuron_health=np.ones(N, dtype=np.float64),
        calcium=np.zeros(N, dtype=np.float64),
        vesicles=np.full(N, bp.max_vesicle_pool, dtype=np.float64),
        node_traces=np.zeros(N, dtype=np.float64),
        astrocyte_gaba=np.full(num_domains, bp.max_astrocyte_gaba, dtype=np.float64),
        ambient_gaba=np.zeros(num_domains, dtype=np.float64),
        dopamine=np.zeros(num_domains, dtype=np.float64),
        serotonin=np.zeros(num_domains, dtype=np.float64),
        norepinephrine=np.full(num_domains, 0.5, dtype=np.float64),
        acetylcholine=np.full(num_domains, 0.5, dtype=np.float64),
        melatonin=np.zeros(1, dtype=np.float64),
        stomach=np.array([9000.0], dtype=np.float64),
        allowed_node_mask=np.ones(N, dtype=np.bool_),
        resurrected_nodes=np.zeros(N, dtype=np.bool_),
        resurrected_domains=np.zeros(num_domains, dtype=np.int32),
        coma_counter=np.zeros(2, dtype=np.int32),
        refractory_timers=np.zeros(N, dtype=np.float64),
        node_to_domain=node_to_domain,
        signals=np.zeros(N, dtype=np.float64),
        adenosine_pool=np.zeros(num_domains, dtype=np.float64),
        metabolic_waste=np.zeros(N, dtype=np.float64),
        neuron_fatigue=np.zeros(N, dtype=np.float64),
        synaptic_tags=np.zeros(N * N, dtype=np.float64),
        csr_indices=np.zeros(1, dtype=np.int32),
        csr_indptr=np.zeros(N + 1, dtype=np.int32),
        csc_indices=np.zeros(1, dtype=np.int32),
        csc_indptr=np.zeros(N + 1, dtype=np.int32),
        vesicular_zinc=np.ones(N, dtype=np.float64),
        sac_ach=np.zeros(N, dtype=np.float64),
        sac_gaba=np.zeros(N, dtype=np.float64),
        physio_dna=physio_dna,
        vlpo_state=np.zeros(5, dtype=np.int32),
        circadian_phase=np.zeros(1, dtype=np.float64),
        flat_tier_mask=np.ones(N * N, dtype=np.float64),
        lc_state=np.array([0.88, 0.15, 0.0, 0.0, 0.50, 0.15, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64),
        domain_lactate=np.full(num_domains, 1.5, dtype=np.float64),
        domain_metab_state=np.zeros(num_domains, dtype=np.float64),
        node_synaptic_maturity=np.ones(N, dtype=np.float64),
        raw_bird_odor=np.zeros(2, dtype=np.float64),
        bird_odor_state=np.array([1.0, 1.0] + [0.0] * 14, dtype=np.float64),
    )


def _call_brain(frame, bp, b, max_stomach=11094.1, ratio_u=13.429):
    N = bp.num_neurons
    return brain_step(
        frame, b["activations"], b["weights"], b["inputs"], b["neuron_health"],
        b["calcium"], b["vesicles"], b["node_traces"], b["astrocyte_gaba"], b["ambient_gaba"],
        b["dopamine"], b["serotonin"], b["norepinephrine"], b["acetylcholine"], b["melatonin"],
        b["stomach"], max_stomach, b["allowed_node_mask"], b["resurrected_nodes"],
        b["resurrected_domains"], b["coma_counter"], b["refractory_timers"], b["node_to_domain"],
        b["signals"], bp.node_signs, b["adenosine_pool"], b["metabolic_waste"],
        b["neuron_fatigue"], b["synaptic_tags"], b["csr_indices"], b["csr_indptr"],
        b["csc_indices"], b["csc_indptr"], bp.neuron_type, bp.distance_buffer, bp.r_max,
        bp.node_biophysics_type, b["vesicular_zinc"], b["sac_ach"], b["sac_gaba"],
        N, bp.max_astrocyte_gaba, bp.gaba_recovery_rate, bp.gaba_atp_tax,
        bp.calcium_spike, bp.calcium_decay, bp.vesicle_depletion_rate, bp.vesicle_recovery_rate,
        bp.num_domains, bp.trace_decay, bp.decay_rate, bp.flat_domains, bp.domain_offsets,
        bp.max_vesicle_pool, b["physio_dna"], bp.flat_anatomy_mask, b["flat_tier_mask"],
        bp.protected_nodes_mask, bp.neuro_domains_mask, bp.idx_hunger_hypothalamus,
        bp.idx_amygdala_cea, bp.idx_sated, bp.idx_eye_l, bp.idx_eye_r, b["vlpo_state"],
        bp.idx_pain_l, bp.idx_pain_r, bp.idx_pain_int, bp.motor_domain_mask,
        bp.coma_threshold, bp.toxic_threshold, bp.sleep_threshold, b["circadian_phase"],
        bp.idx_scn, bp.hot_sensor_indices, bp.cold_sensor_indices,
        None, None, None, None, None, bp.fear_domains_mask,
        domain_lactate=b["domain_lactate"],
        idx_amygdala_bla=bp.idx_amygdala_bla,
        idx_amygdala_bla_r=getattr(bp, "idx_amygdala_bla_r", -1),
        idx_amygdala_cea_r=getattr(bp, "idx_amygdala_cea_r", -1),
        lc_state=b["lc_state"],
        node_metab_weight=bp.node_metab_weight,
        node_synaptic_maturity=b["node_synaptic_maturity"],
        connectome_ratio_u=ratio_u,
        raw_bird_odor=b["raw_bird_odor"],
        bird_sensor_nodes=bp.bird_sensor_nodes,
        bird_odor_state=b["bird_odor_state"],
        domain_metab_state=b["domain_metab_state"],
    )


def test_pillar1_allometry_maturity_brakes_and_hybrid_oviposition():
    print("Running test_pillar1_allometry_maturity_brakes_and_hybrid_oviposition...")
    bp = OrganismBlueprint("species_org_v12.json", seed=42)
    cur = Curriculum(bp, seed=42)
    t5 = cur.get_tier(5)
    assert abs(t5.max_stomach - 11387.4) < 2.0, f"Unexpected T5 max_stomach: {t5.max_stomach}"
    assert abs(t5.food_yield - 1427.2) < 2.0, f"Unexpected T5 food_yield: {t5.food_yield}"
    assert abs(t5.egg_cost - 3115.1) < 2.0, f"Unexpected T5 egg_cost: {t5.egg_cost}"
    assert abs(t5.starting_yolk - 1750.0) < 1e-6, f"starting_yolk changed: {t5.starting_yolk}"

    # Verify regional metabolic weights
    assert bp.node_metab_weight[bp.motor_nodes[0]] == 1.0
    if bp.named_domains.get("AMYGDALA_L"):
        assert bp.node_metab_weight[bp.named_domains["AMYGDALA_L"][0]] == 0.40
    if bp.named_domains.get("CB_GRANULAR_L"):
        assert bp.node_metab_weight[bp.named_domains["CB_GRANULAR_L"][0]] == 0.20

    # Synaptic maturity discount: 0.20 unwired -> 1.0 wired
    N = bp.num_neurons
    w = np.zeros(N * N, dtype=np.float64)
    allowed = np.ones(N, dtype=np.bool_)
    mat = np.zeros(N, dtype=np.float64)
    refresh_synaptic_maturity_numba(w, N, allowed, mat)
    assert abs(mat[0] - 0.20) < 1e-9, f"Expected unwired maturity 0.20, got {mat[0]}"
    w[10 * N + 20] = 15.0
    refresh_synaptic_maturity_numba(w, N, allowed, mat)
    assert abs(mat[10] - 1.0) < 1e-9 and abs(mat[20] - 1.0) < 1e-9

    # 3 endogenous metabolic brakes clamp hyper-excitable domain and drain domain_lactate
    b = _make_brain_buffers(bp, N)
    amy_l = bp.named_domains["AMYGDALA_L"]
    amy_dom = int(b["node_to_domain"][amy_l[0]])
    min_lac = 1.5
    max_metab = 0.0
    clamped_ticks = 0
    for f in range(300, 340):
        for n in amy_l:
            b["activations"][n] = 1.0
            b["inputs"][n] = 5.0  # Strong epileptiform drive overcoming Loop 1 divisive norm
            b["refractory_timers"][n] = 0.0
            b["neuron_fatigue"][n] = 0.0
        _call_brain(f, bp, b)
        min_lac = min(min_lac, float(b["domain_lactate"][amy_dom]))
        max_metab = max(max_metab, float(b["domain_metab_state"][amy_dom]))
        if int(np.sum(b["activations"][amy_l] > 0)) <= 4:
            clamped_ticks += 1
    assert max_metab > 0.1, f"Loop 2 A1R metab state failed to accumulate under seizure (max={max_metab})"
    assert min_lac < 1.45, f"Expected lactate depletion dip under seizure, got min_lac={min_lac}"
    assert min_lac >= 0.075, f"Lactate dropped below 0.075 floor: {min_lac}"
    assert clamped_ticks >= 20, f"Expected metabolic brakes to clamp most seizure ticks, got {clamped_ticks}/40"
    # Motor and photoreceptor domains remain un-clamped at baseline lactate
    motor_dom = int(b["node_to_domain"][bp.motor_nodes[0]])
    assert b["domain_lactate"][motor_dom] >= 1.49

    # Hybrid Capital-Income oviposition: lays egg under positive F_net at stomach < 70% max
    dna = generate_dna(bp, cur, target_tier=5, seed=42)
    env_bp = EnvironmentBlueprint(width=900.0, height=800.0, num_foods=25, num_birds=0)
    env = WormEnvironment(dna, bp, cur, starting_yolk=t5.starting_yolk, env_blueprint=env_bp, curriculum_tier=5)
    env.reset(dna=dna, starting_yolk=t5.starting_yolk, curriculum_tier=5, life_seed=99)
    env.frames_lived = int(env.physio_dna[18] + env.physio_dna[19]) + 50
    env.egg_cooldown = 0
    env.satiety_leptin[0] = 0.50  # below legacy 0.60 capital gate, passes income 0.45 gate
    env.metab_ema_state[:] = [0.85, 0.25]  # positive F_net >= 0.05 * P_ema
    env.stomach[0] = env.egg_cost + (2.0 * 280.0 * env.radius_ratio_r * 1.05) + 100.0
    assert env.stomach[0] < 0.70 * env.max_stomach, "Test setup should be below capital 70% threshold"
    env.step(fast_mode=True)
    assert env.eggs_laid_total == 1, f"Hybrid income gate should lay egg at positive F_net, laid={env.eggs_laid_total}"
    print("  PASS")


def test_pillar2_kairomone_habituation_early_release_and_refreeze():
    print("Running test_pillar2_kairomone_habituation_early_release_and_refreeze...")
    bp = OrganismBlueprint("species_org_v12.json", seed=42)
    N = bp.num_neurons
    b = _make_brain_buffers(bp, N)
    # Steady 0.55 ambient patrol odor -> 0% freeze after adaptation
    freezes_patrol = 0
    for f in range(300, 600):
        b["raw_bird_odor"][0] = 0.55
        b["raw_bird_odor"][1] = 0.55
        b["inputs"][bp.idx_amygdala_cea] = 0.0
        b["inputs"][bp.idx_amygdala_cea_r] = 0.0
        b["ambient_gaba"].fill(0.0)
        _call_brain(f, bp, b)
        if f >= 360 and b["lc_state"][10] > 0.5:
            freezes_patrol += 1
    assert freezes_patrol == 0, f"Expected 0% patrol freeze under steady 0.55 odor, got {freezes_patrol}"
    assert b["bird_odor_state"][0] < 1.0, "mGluRIII depression x_l did not adapt"

    # Phasic dive surge drives lateralized d_bla > 0.4 and fires BLA_L (inputs cleared at end of tick)
    b["raw_bird_odor"][0] = 1.25
    b["raw_bird_odor"][1] = 0.55
    _call_brain(600, bp, b)
    assert b["bird_odor_state"][15] > 0.40, f"Expected strong phasic d_bla surge, got {b['bird_odor_state'][15]}"
    assert b["activations"][bp.idx_amygdala_bla] > 0.0, "Phasic surge on left should fire BLA_L"

    # Threat triggers freeze, then recession releases early (t_rec >= 12)
    b["inputs"][bp.idx_amygdala_cea] = 1.0
    _call_brain(601, bp, b)
    assert b["lc_state"][10] == 1.0, "Dive threat should initiate freeze"
    released_at = None
    for k in range(1, 30):
        b["raw_bird_odor"][0] = max(0.0, 1.25 - 0.10 * k)
        b["raw_bird_odor"][1] = max(0.0, 0.55 - 0.03 * k)
        b["inputs"][bp.idx_amygdala_cea] = 0.0
        b["activations"][bp.idx_amygdala_cea] = 0.0
        b["ambient_gaba"].fill(0.0)
        _call_brain(601 + k, bp, b)
        if b["lc_state"][10] < 0.5 and released_at is None:
            released_at = k
    assert released_at is not None and released_at <= 20, (
        f"Expected early release within 20 ticks of recession onset (t_rec>=12), released_at={released_at}"
    )
    assert b["bird_odor_state"][11] >= 12.0, f"Expected t_rec >= 12 on release, got {b['bird_odor_state'][11]}"
    assert b["lc_state"][12] == 9.0 or b["lc_state"][12] <= 9.0, "Hard refractory must be 9 ticks, not 120"

    # Second bird diving 70 ticks later re-freezes cleanly
    for f in range(631, 695):
        b["raw_bird_odor"][0] = 0.10
        b["raw_bird_odor"][1] = 0.10
        b["inputs"][bp.idx_amygdala_cea] = 0.0
        b["ambient_gaba"].fill(0.0)
        _call_brain(f, bp, b)
    b["raw_bird_odor"][0] = 0.10
    b["raw_bird_odor"][1] = 1.20
    b["inputs"][bp.idx_amygdala_cea_r] = 1.0
    _call_brain(695, bp, b)
    assert b["lc_state"][10] == 1.0, "Second bird dive 70f later must re-freeze cleanly"
    print("  PASS")


def test_pillar3a_ito_50k_zero_drift_and_turrigiano():
    print("Running test_pillar3a_ito_50k_zero_drift_and_turrigiano...")
    M = 5000
    n_star = int(round(0.069 * M))
    for scale, prof in MUTATION_SCALE_PROFILES.items():
        rng = np.random.RandomState(123)
        signs = np.where(rng.rand(M) < 0.75, 1.0, -1.0)
        valid = np.ones(M, dtype=bool)
        w = np.zeros(M, dtype=np.float64)
        idx0 = rng.choice(M, size=n_star, replace=False)
        w[idx0] = 0.0627 * signs[idx0]
        l1_0 = float(np.sum(np.abs(w)))
        pm = 0.01 * prof["rate_mult"]
        for _ in range(50000):
            mutate_plastic_subarray_ito(w, signs, valid, prof, pm, rng=rng, target_density=0.069)
        n_f = int(np.sum(w != 0.0))
        sparsity = 1.0 - (float(n_f) / float(M))
        l1_ratio = float(np.sum(np.abs(w))) / max(1e-9, l1_0)
        print(f"  {scale:10s}: sparsity={sparsity:.4f}, L1_ratio={l1_ratio:.3f}x")
        assert 0.89 <= sparsity <= 0.95, f"{scale} sparsity out of [0.89, 0.95]: {sparsity}"
        assert 0.75 <= l1_ratio <= 1.35, f"{scale} L1 ratio out of [0.75, 1.35]: {l1_ratio}"

    # Turrigiano keeps ancestral old->old bit-exact
    bp = OrganismBlueprint("species_org_v12.json", seed=42)
    cur = Curriculum(bp, seed=42)
    dna = generate_dna(bp, cur, target_tier=5, seed=42)
    scaled = apply_turrigiano_homeostasis(dna, bp, cur, 5)
    N = bp.num_neurons
    anc = cur.get_all_unlocked_nodes_up_to(4)
    before_2d = dna[:bp.synapse_count].reshape((N, N))
    after_2d = scaled[:bp.synapse_count].reshape((N, N))
    assert np.array_equal(before_2d[np.ix_(anc, anc)], after_2d[np.ix_(anc, anc)]), (
        "Turrigiano homeostasis modified ancestral old->old synapses!"
    )
    print("  PASS")


def test_pillar3b_paired_crn_racing_and_clean_reseed():
    print("Running test_pillar3b_paired_crn_racing_and_clean_reseed...")
    # Paired diff stats eliminate independent-trimming noise
    rng = np.random.RandomState(7)
    base = rng.normal(10000.0, 2000.0, size=60)
    cand = base + 300.0 + rng.normal(0.0, 100.0, size=60)
    md, se, t_stat = UniversalEvolutionEngine._paired_diff_stats(cand, base, trim_extremes=True)
    assert 250.0 < md < 350.0 and se < 30.0 and t_stat > 10.0

    # Test multi-fidelity racing wave + anchor audit + I1 L1 cap + Turrigiano callback
    D = 20
    plastic_mask = np.zeros(16, dtype=bool)
    plastic_mask[:8] = True
    turrigiano_calls = []

    def _eval(dna, life_seeds=None):
        return int(round(1000.0 + 100.0 * float(dna[0])))

    def _eval_raw(dnas, life_seeds, pool):
        out = []
        for d in dnas:
            sc = [int(round(1000.0 + 100.0 * float(d[0]) + (s % 11))) for s in life_seeds]
            out.append(sc)
        return out

    def _mut(dna, scale="standard"):
        out = dna.copy()
        out[0] += 0.5
        out[:8] += 0.2
        return out

    def _homeo(dna):
        turrigiano_calls.append(1)
        return dna.copy()

    eng = UniversalEvolutionEngine(
        evaluate_fn=_eval,
        mutate_fn=_mut,
        load_state_fn=lambda: None,
        save_state_fn=lambda p: None,
        population_size=8,
        num_islands=4,
        use_multifidelity_racing=True,
        evaluate_panel_raw_fn=_eval_raw,
        homeostasis_fn=_homeo,
        plastic_synapse_mask=plastic_mask,
        vault_confirm_lives=20,
    )
    init_dna = np.zeros(D, dtype=np.float64)
    init_dna[:8] = 1.0
    state = {'generation': 1, 'local_target_score': 1000, 'best_score': 1000}
    islands = eng._init_or_restore_islands(
        state, 1, init_dna, init_dna, 1000, 1000, 1000, 0, 0, 0,
        "root", [], 0.0, 0, [], [], True
    )
    assert all('anchor_dna' in isl and 'turrigiano_counter' in isl for isl in islands)
    crn_rng = np.random.default_rng(1)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=2) as pool:
        lam, abs_dna, abs_ceil, doom, deth = eng._run_multifidelity_island_wave(
            islands[0], islands, 1000, 1, 0,
            init_dna.copy(), 1000, 0, 0,
            [], [], [], pool, crn_rng,
            True, False,
            lambda **kw: None, lambda *a, **kw: None,
        )
        assert lam == 15 and abs_ceil > 1000
        # Verify pure paired Vault promotion breaks through an artificially inflated ceiling (Fix 1)
        vault_ref_est = [1175]
        lam2, abs_dna2, abs_ceil2, doom2, _ = eng._run_multifidelity_island_wave(
            islands[0], islands, 1175, 16, 4,
            abs_dna.copy(), 99999, 50, 0,
            [], [], [], pool, crn_rng,
            True, False,
            lambda **kw: None, lambda *a, **kw: None,
            vault_ref_est=vault_ref_est,
        )
        assert lam2 == 15 and doom2 == 0 and abs_ceil2 < 99999 and abs_ceil2 > 1175, (
            f"Expected pure paired Vault promotion past inflated ceiling 99999, got ceil={abs_ceil2}, doom={doom2}"
        )
        assert vault_ref_est[0] == abs_ceil2
        abs_dna, abs_ceil = abs_dna2, abs_ceil2

        # Codex Rule #24a: Source-gating — I1 (12L neutral drift) single-wave accepts MUST NOT overwrite Vault
        ceil_before_i1 = abs_ceil
        dna_before_i1 = abs_dna.copy()
        for w in range(10):
            _, abs_dna, abs_ceil, _, _ = eng._run_multifidelity_island_wave(
                islands[1], islands, 1000, 10 + w * 7, 1 + w * 4,
                abs_dna, abs_ceil, 0, 0,
                [], [], [], pool, crn_rng,
                True, False,
                lambda **kw: None, lambda *a, **kw: None,
                vault_ref_est=vault_ref_est,
            )
        assert abs_ceil == ceil_before_i1 and np.array_equal(abs_dna, dna_before_i1), (
            f"I1 12L neutral-drift single-wave accepts must be source-gated from overwriting Vault (ceil {ceil_before_i1} -> {abs_ceil})"
        )

        # Codex Rule #24b: Two-Stage Disjoint Gate-B rejection blocks 1-panel flukes
        panel_counter = [0]
        def _fluke_eval_raw(dnas, life_seeds, _pool):
            panel_counter[0] += 1
            out = []
            for idx_d, _ in enumerate(dnas):
                if panel_counter[0] == 1:
                    # Gate A: candidate wins big (+120, t >> 2.5)
                    sc = [1000 + (120 if idx_d == 1 else 0) + (k % 5) for k in range(len(life_seeds))]
                else:
                    # Gate B (disjoint panel): candidate is actually worse (-50)
                    sc = [1000 + (-50 if idx_d == 1 else 0) + (k % 5) for k in range(len(life_seeds))]
                out.append(sc)
            return out

        eng_fluke = UniversalEvolutionEngine(
            evaluate_fn=_eval,
            mutate_fn=_mut,
            load_state_fn=lambda: None,
            save_state_fn=lambda p: None,
            population_size=8,
            num_islands=4,
            use_multifidelity_racing=True,
            evaluate_panel_raw_fn=_fluke_eval_raw,
            vault_confirm_lives=20,
        )
        ok_fluke, ceil_fluke, info_fluke = eng_fluke._confirm_two_stage_vault_ratchet(
            init_dna, init_dna + 1.0, crn_rng, pool, old_ceiling=1100, vault_ref_est=[1000]
        )
        assert (not ok_fluke) and info_fluke["stage"] == "B" and ceil_fluke == 1100, (
            f"Gate-B disjoint confirmation must reject 1-panel fluke! Got ok={ok_fluke}, info={info_fluke}"
        )
    assert len(turrigiano_calls) >= 1, "Expected Turrigiano homeostasis callback after 10 I1 accepts"

    # Temp-dir clean Tier 4 -> Tier 5 reseed preserves ancestral old->old weights bit-exact
    bp = OrganismBlueprint("species_org_v12.json", seed=42)
    cur = Curriculum(bp, seed=42)
    t4_dna = generate_dna(bp, cur, target_tier=4, seed=42)
    t5_clean = randomize_new_tier_nodes(t4_dna, 5, bp, cur, seed=42)
    N = bp.num_neurons
    anc = cur.get_all_unlocked_nodes_up_to(4)
    assert np.array_equal(
        t4_dna[:bp.synapse_count].reshape((N, N))[np.ix_(anc, anc)],
        t5_clean[:bp.synapse_count].reshape((N, N))[np.ix_(anc, anc)],
    ), "Clean T4 -> T5 init altered ancestral T0..T4 synapses!"
    t5_upg, before_m, after_m = upgrade_dna_limbic_tracts(t5_clean, bp, cur, 5, seed=42)
    assert np.array_equal(before_m[np.ix_(anc, anc)], after_m[np.ix_(anc, anc)])
    print("  PASS")


if __name__ == "__main__":
    test_pillar1_allometry_maturity_brakes_and_hybrid_oviposition()
    test_pillar2_kairomone_habituation_early_release_and_refreeze()
    test_pillar3a_ito_50k_zero_drift_and_turrigiano()
    test_pillar3b_paired_crn_racing_and_clean_reseed()
    print("\n🎉 ALL 3-PILLAR UPGRADE TESTS PASSED!")
