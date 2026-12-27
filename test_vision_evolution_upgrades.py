# test_vision_evolution_upgrades.py
# Comprehensive unit tests for Phases 1-4:
#   1.1 Ephrin/Wnt topographic pre-wiring & Stage 1 embryonic retinal waves
#   1.2 Linear myelinated visual fascicle sprouting, tax, and retraction economics
#   2.0 Light-gated photoreceptor dark-current ATP metabolism (Okawa et al., 2008)
#   3.0 Thread-safe Common Random Numbers (CRN) & paired parent+(P-1) evolution batches
#   4A  Analytic photoreceptor receptive-field solid-angle cone vision (anti-aliasing)
#   4B  Dual-regime mammalian olfaction (close stereo diffusion + wind-advected plumes) & p_bird_aware=150
import math
from concurrent.futures import ThreadPoolExecutor
import numpy as np

from models.organism import OrganismBlueprint
from models.environment import EnvironmentBlueprint
from core.curriculum import Curriculum
from core.genetics import generate_dna, randomize_new_tier_nodes, mutate_dna, _get_visual_domain_node_sets, _get_limbic_and_intero_node_sets
from core.vision_engine import calculate_retinotopic_vision
from core.physics_engine import calculate_olfactory_signals
from core.physiology_engine import brain_step, compile_sparse_matrices_numba
from systems.simulator import WormEnvironment
from systems.evolution_engine import UniversalEvolutionEngine


def _make_bp_and_curr(seed=256087):
    bp = OrganismBlueprint("species_org_v11.json")
    curr = Curriculum(bp, seed=seed)
    return bp, curr


# =====================================================================
# PHASE 1.1: TOPOGRAPHIC PRE-WIRING & STAGE 1 EMBRYONIC RETINAL WAVES
# =====================================================================
def test_phase1_topographic_prewiring_and_motherboard_preservation():
    print("🔬 [Phase 1.1a] Testing Ephrin/Wnt Topographic Seeding & Ancestral Preservation...")
    bp, curr = _make_bp_and_curr(seed=256087)
    N = bp.num_neurons
    num_syn = N * N
    coords = bp.node_coords_3d
    vsets = _get_visual_domain_node_sets(bp)

    dna_t2 = generate_dna(bp, curr, target_tier=2, seed=101)
    dna_t3 = randomize_new_tier_nodes(dna_t2, target_tier=3, blueprint=bp, curriculum=curr, seed=202)

    mat_t2 = dna_t2[:num_syn].reshape((N, N))
    mat_t3 = dna_t3[:num_syn].reshape((N, N))

    # 1. Ancestral Tier 2 synapses (old -> old) must be preserved bit-for-bit
    t2_nodes = curr.get_all_unlocked_nodes_up_to(2)
    assert np.array_equal(mat_t2[np.ix_(t2_nodes, t2_nodes)], mat_t3[np.ix_(t2_nodes, t2_nodes)]), \
        "Ancestral Tier 2 synapses were mutated during Tier 3 graduation!"

    # 2. SAC -> V1 and V1 -> SSC must be strongly retinotopically localized in (y, z)
    t3_unlocked = set(curr.get_all_unlocked_nodes_up_to(3))
    sac_l = sorted(vsets["sac_l"] & t3_unlocked)
    v1_l = sorted(vsets["v1_l"] & t3_unlocked)
    ssc_l = sorted(vsets["ssc_l"] & t3_unlocked)
    gen3_l = sorted(vsets["gen3_l"] & t3_unlocked)
    gen3_r = sorted(vsets["gen3_r"] & t3_unlocked)

    on_col_vals, off_col_vals = [], []
    for s in sac_l:
        for d in v1_l:
            dr2 = (coords[s, 1] - coords[d, 1]) ** 2 + (coords[s, 2] - coords[d, 2]) ** 2
            w = abs(mat_t3[s, d])
            if dr2 <= 1.0:
                on_col_vals.append(w)
            elif dr2 >= 16.0:
                off_col_vals.append(w)

    mean_on = float(np.mean(on_col_vals))
    mean_off = float(np.mean(off_col_vals))
    print(f"   SAC_L -> V1_L mean |w|: on-column={mean_on:.4f} vs far-column={mean_off:.5f}")
    assert mean_on > 0.05, f"Expected strong on-column seeding, got {mean_on}"
    assert mean_on > (mean_off * 10.0), f"Expected sharp retinotopic localization, got on={mean_on} off={mean_off}"

    # 3. Tectofugal SSC -> GEN3 ipsi & contra footholds must both exist in healthy numbers
    ipsi_cnt = int(np.count_nonzero(mat_t3[np.ix_(ssc_l, gen3_l)]))
    contra_cnt = int(np.count_nonzero(mat_t3[np.ix_(ssc_l, gen3_r)]))
    print(f"   SSC_L -> GEN3_L (mSC ipsi): {ipsi_cnt} | SSC_L -> GEN3_R (lSC contra): {contra_cnt}")
    assert ipsi_cnt >= 25, f"Expected healthy ipsi SSC->GEN3 foothold, got {ipsi_cnt}"
    assert contra_cnt >= 20, f"Expected healthy crossed lSC->GEN3_R foothold, got {contra_cnt}"
    print("   ✅ Topographic seeding & ancestral preservation validated.")


def test_phase1_embryonic_retinal_waves():
    print("🔬 [Phase 1.1b] Testing Stage 1 Embryonic Retinal Waves & Eye-Opening Cutoff...")
    bp, curr = _make_bp_and_curr(seed=256087)
    dna_t3 = generate_dna(bp, curr, target_tier=3, seed=77)
    env_bp = EnvironmentBlueprint(width=900.0, height=800.0, num_foods=15, num_birds=0)
    env = WormEnvironment(dna_t3, bp, curr, 1500.0, env_bp, 3)
    env.reset(dna=dna_t3, starting_yolk=1500.0, curriculum_tier=3, life_seed=42)

    vsets = _get_visual_domain_node_sets(bp)
    ssc_nodes = sorted(vsets["ssc_l"] | vsets["ssc_r"])
    sac_nodes = sorted(vsets["sac_l"] | vsets["sac_r"])
    ret_l = sorted(vsets["ret_l"])

    # Run 80 Stage-1 embryonic frames (nearly two wave sweeps across the 8x8 retina)
    sac_spikes = 0
    ssc_spikes = 0
    ret_var_sum = 0.0
    for _ in range(80):
        env.step(fast_mode=True)
        sac_spikes += int(np.sum(env.activations[sac_nodes] > 0.5))
        ssc_spikes += int(np.sum(env.activations[ssc_nodes] > 0.5))
        ret_var_sum += float(np.std(env.activations[ret_l]))

    print(f"   Stage 1 (80 frames): SAC spikes={sac_spikes}, SSC spikes={ssc_spikes}, mean RET spatial std={ret_var_sum/80:.3f}")
    assert sac_spikes >= 40, f"Expected Stage 1 retinal waves to drive SAC bursts, got {sac_spikes}"
    assert ssc_spikes >= 20, f"Expected Stage 1 retinal waves to propagate to SSC, got {ssc_spikes}"
    assert (ret_var_sum / 80.0) > 0.08, "Expected spatially structured wave patch across 8x8 retina"

    # Verify wave shuts off completely after Stage 1 (frames_lived >= emb_dur)
    p_emb = int(env.physio_dna[18])
    env.frames_lived = p_emb + 20
    env.inputs[ret_l] = 0.0  # Uniform pitch dark
    # Call brain_step directly via env.step isn't isolated from raycaster, so verify directly via brain_step
    from test_retinotopic_phototransduction import make_test_buffers, run_step
    b = make_test_buffers(bp)
    b["inputs"][ret_l] = 0.0
    run_step(b, bp, frames_lived=250)  # > emb_dur=150
    post_std = float(np.std(b["activations"][ret_l]))
    assert post_std < 1e-6, f"Expected retinal wave completely off post-embryonic, got std={post_std}"
    print("   ✅ Embryonic retinal waves drive Stage 1 visual tracts and shut off cleanly at eye opening.")


# =====================================================================
# PHASE 1.2: LINEAR MYELINATED VISUAL FASCICLE ECONOMICS
# =====================================================================
def test_phase1_myelinated_visual_fascicle_sprouting_and_tax():
    print("🔬 [Phase 1.2] Testing Myelinated Visual Fascicle Sprouting & Linear Distance Tax...")
    bp, curr = _make_bp_and_curr(seed=256087)
    N = bp.num_neurons
    vsets = _get_visual_domain_node_sets(bp)
    anat = bp.flat_anatomy_mask.reshape((N, N))
    dist_2d = bp.distance_buffer.reshape((N, N))

    # Measure empirical sprouting rate on crossed lSC_L -> GEN3_R (d ~ 22, d^2 ~ 490)
    t3_unlocked = set(curr.get_all_unlocked_nodes_up_to(3))
    ssc_l = sorted(vsets["ssc_l"] & t3_unlocked)
    gen3_r = sorted(vsets["gen3_r"] & t3_unlocked)
    allowed_pairs = [(s, d) for s in ssc_l for d in gen3_r if anat[s, d] > 0.0]
    assert len(allowed_pairs) > 50

    zero_dna = np.zeros(bp.synapse_count + len(bp.physio_start), dtype=np.float64)
    zero_dna[bp.synapse_count:] = bp.physio_start.copy()

    # Temporarily raise base_mutation_rate to 0.5 and use wasteland scale (higher NESS flux)
    # for fast, high-power statistical sampling across 120 mutations: verify linear visual
    # fascicle sprouting produces >=10 hits and significantly exceeds matched-distance d^2 WM.
    gen3_l_all = sorted(vsets["gen3_l"] & t3_unlocked)
    nonvis_pairs = [
        (s, d)
        for s in gen3_l_all
        if bp.neuron_type[s] == 1
        for d in gen3_r
        if anat[s, d] > 0.0 and abs(float(dist_2d[s, d]) - 22.0) < 6.0
    ]
    orig_rate = curr.base_mutation_rate
    curr.base_mutation_rate = 0.5
    np.random.seed(1234)
    sprout_hits = 0
    nonvis_hits = 0
    try:
        for _ in range(120):
            m = mutate_dna(zero_dna, bp, curr, target_tier=3, scale="wasteland")
            mat = m[:bp.synapse_count].reshape((N, N))
            for s, d in allowed_pairs:
                if mat[s, d] != 0.0:
                    sprout_hits += 1
            for s, d in nonvis_pairs:
                if mat[s, d] != 0.0:
                    nonvis_hits += 1
    finally:
        curr.base_mutation_rate = orig_rate

    vis_rate = sprout_hits / float(max(1, len(allowed_pairs)))
    nonvis_rate = nonvis_hits / float(max(1, len(nonvis_pairs)))
    print(f"   Crossed lSC_L -> GEN3_R sprouts across 120 mutations ({len(allowed_pairs)} active slots): {sprout_hits} (per-slot={vis_rate:.4f})")
    print(f"   Matched-dist non-visual GEN3_L -> GEN3_R ({len(nonvis_pairs)} active slots): {nonvis_hits} (per-slot={nonvis_rate:.4f})")
    assert sprout_hits >= 10, f"Expected linear fascicle sprouting (>=10, vs ~1 under d^2), got {sprout_hits}"
    if len(nonvis_pairs) > 0:
        assert vis_rate > nonvis_rate * 3.0, (
            f"Expected visual fascicle per-slot sprouting >3x non-visual d^2 WM, got {vis_rate:.4f} vs {nonvis_rate:.4f}"
        )

    # Verify linear vs quadratic distance_tax inside brain_step
    from test_retinotopic_phototransduction import make_test_buffers, run_step
    s_vis, d_vis = allowed_pairs[0]
    d_val = float(dist_2d[s_vis, d_vis])
    assert d_val > 15.0

    # Find a comparable non-visual WM pair with similar distance (e.g., GEN3_L -> GEN3_R)
    gen3_l = sorted(vsets["gen3_l"] & set(curr.get_all_unlocked_nodes_up_to(3)))
    non_vis_pair = None
    for s in gen3_l:
        if bp.neuron_type[s] == 1:
            for d in gen3_r:
                if anat[s, d] > 0.0 and abs(float(dist_2d[s, d]) - d_val) < 4.0:
                    non_vis_pair = (s, d)
                    break
        if non_vis_pair is not None:
            break
    assert non_vis_pair is not None

    def _measure_axon_drain(src_i, dst_j):
        b = make_test_buffers(bp)
        b["stomach"][0] = 1000.0
        b["physio_dna"][3] = 0.0   # zero basal metab
        b["physio_dna"][4] = 1.0   # unit astrocyte refill cost
        if src_i is not None and dst_j is not None:
            b["weights"][src_i * N + dst_j] = 0.5
        compile_sparse_matrices_numba(b["weights"], N, b["csr_indices"], b["csr_indptr"], b["csc_indices"], b["csc_indptr"])
        run_step(b, bp, frames_lived=350)  # Adult stage (competition_active=True)
        return 1000.0 - float(b["stomach"][0])

    base_drain = _measure_axon_drain(None, None)
    drain_vis = _measure_axon_drain(s_vis, d_vis) - base_drain
    drain_nonvis = _measure_axon_drain(non_vis_pair[0], non_vis_pair[1]) - base_drain
    print(f"   Single long-range axon ATP tax (net): visual fascicle={drain_vis:.5f} vs non-visual WM={drain_nonvis:.5f}")
    assert drain_vis > 0.0 and drain_nonvis > 0.0
    assert drain_vis < drain_nonvis * 0.40, \
        f"Expected visual fascicle linear tax << non-visual d^2 tax, got {drain_vis} vs {drain_nonvis}"
    print("   ✅ Myelinated visual fascicle sprouting & linear distance economics validated.")


# =====================================================================
# PHASE 2: LIGHT-GATED PHOTORECEPTOR METABOLIC COST
# =====================================================================
def test_phase2_light_gated_photoreceptor_metabolism():
    print("🔬 [Phase 2] Testing Light-Gated Photoreceptor Dark-Current ATP Metabolism...")
    bp, _ = _make_bp_and_curr(seed=256087)
    vsets = _get_visual_domain_node_sets(bp)
    ret_all = sorted(vsets["ret_l"] | vsets["ret_r"])
    from test_retinotopic_phototransduction import make_test_buffers, run_step

    def _measure_retina_burn(light_level):
        b = make_test_buffers(bp)
        b["stomach"][0] = 1000.0
        b["physio_dna"][3] = 0.0   # zero basal metab
        b["physio_dna"][4] = 0.5   # p_astro_cost
        b["inputs"][:] = 0.0
        b["inputs"][ret_all] = light_level
        # Step 1 updates activations; Step 2 pays metabolic demand on updated activations
        run_step(b, bp, frames_lived=250)
        b["stomach"][0] = 1000.0
        b["inputs"][ret_all] = light_level
        run_step(b, bp, frames_lived=251)
        return 1000.0 - float(b["stomach"][0])

    burn_bright = _measure_retina_burn(1.0)
    burn_dark = _measure_retina_burn(0.0)
    old_bug_burn = 128.0 * (0.5 * 0.05)  # 3.20 ATP/frame at p_astro_cost=0.5 if node_traces=1.0

    print(f"   128-Photoreceptor burn/frame: Noon={burn_bright:.4f} | Dark={burn_dark:.4f} | Old bug={old_bug_burn:.4f}")
    assert burn_dark > burn_bright * 3.0, f"Expected dark ATP burn >= 3x daylight (Okawa et al.), got {burn_dark} vs {burn_bright}"
    assert burn_bright < old_bug_burn * 0.10, f"Expected >10x daylight relief vs old bug, got {burn_bright} vs {old_bug_burn}"
    print("   ✅ Photoreceptor daylight ATP relief validated.")


# =====================================================================
# PHASE 3: THREAD-SAFE CRN & PAIRED EVOLUTION BATCHES
# =====================================================================
def test_phase3_thread_safe_crn_and_paired_evolution():
    print("🔬 [Phase 3] Testing Thread-Safe CRN Reset/Physics & Paired Evolution Batches...")
    bp, curr = _make_bp_and_curr(seed=256087)
    dna = generate_dna(bp, curr, target_tier=3, seed=55)
    env_bp = EnvironmentBlueprint(width=900.0, height=800.0, num_foods=25, num_birds=3)

    def _run_seeded_snapshot(seed_val):
        env = WormEnvironment(dna, bp, curr, 1500.0, env_bp, 3)
        env.reset(dna=dna, starting_yolk=1500.0, curriculum_tier=3, life_seed=seed_val)
        return (
            float(env.worm_angle[0]),
            env.foods_x.copy(),
            env.foods_y.copy(),
            env.birds_x.copy(),
            env.birds_y.copy(),
            env.wind_vec.copy(),
            int(env.rng_state[0]),
        )

    # Concurrent threads running identical life_seed must get bit-for-bit identical layouts & wind
    with ThreadPoolExecutor(max_workers=4) as pool:
        snaps_a = list(pool.map(_run_seeded_snapshot, [987654, 987654, 987654, 987654]))
        snap_b = _run_seeded_snapshot(123456)

    for s in snaps_a[1:]:
        assert s[0] == snaps_a[0][0]
        assert np.array_equal(s[1], snaps_a[0][1])
        assert np.array_equal(s[2], snaps_a[0][2])
        assert np.array_equal(s[3], snaps_a[0][3])
        assert np.array_equal(s[4], snaps_a[0][4])
        assert np.array_equal(s[5], snaps_a[0][5])
        assert s[6] == snaps_a[0][6]
    assert not np.array_equal(snap_b[1], snaps_a[0][1]), "Different seeds must produce different maps!"

    # Test UniversalEvolutionEngine paired batch sizing: P=6 -> parent + 5 children = 6 evals/gen
    observed_batches = []
    call_seeds = []

    def mock_eval(genome, life_seeds=None):
        call_seeds.append(life_seeds)
        # Base score from seed difficulty + true genome skill (genome[0])
        seed_offset = (sum(life_seeds) % 1000) if life_seeds is not None else 0
        return int(1000 + seed_offset + genome[0])

    def mock_confirm(genome, life_seeds=None):
        seed_offset = (sum(life_seeds) % 1000) if life_seeds is not None else 0
        return int(1000 + seed_offset + genome[0])

    mut_step = [0]
    def mock_mutate(parent):
        mut_step[0] += 1
        child = parent.copy()
        # Every 5th child is genuinely stronger (+300), others weaker (-100)
        child[0] += 300.0 if (mut_step[0] % 5 == 0) else -100.0
        return child

    saved_states = []
    def mock_load():
        return {
            "generation": 0, "local_target_score": 1200, "local_stagnation_counter": 0,
            "ancestry_stack": [(np.array([0.0]), "root", 0.0, 1200, 1200, 0)],
            "current_node_id": "root", "dot_nodes": [], "dot_edges": [],
            "best_dna": np.array([0.0]), "lineage_total": 0.0, "lineage_count": 0,
            "absolute_best_dna": np.array([0.0]), "absolute_ceiling_score": 1200,
            "local_best_score": 1200, "doom_counter": 0, "rollback_count": 0, "lineage_age": 0,
        }

    def mock_save(st):
        saved_states.append(dict(st))
        if len(saved_states) == 2:
            raise KeyboardInterrupt()

    engine = UniversalEvolutionEngine(
        evaluate_fn=mock_eval,
        mutate_fn=mock_mutate,
        load_state_fn=mock_load,
        save_state_fn=mock_save,
        population_size=6,
        fitness_baseline=200,
        base_patience=50,
        max_doom_patience=500,
        confirm_evaluate_fn=mock_confirm,
        calibrate_initial_hurdle=False,
    )
    try:
        engine.run()
    except SystemExit:
        pass

    # Filter out warmup call (life_seeds=None); first CRN wave must have 6 calls sharing 1 identical seed tuple
    crn_calls = [s for s in call_seeds if s is not None]
    assert len(crn_calls) >= 6, f"Expected at least 1 full paired CRN wave (6 evals), got {len(crn_calls)}"
    assert len(set(crn_calls[:6])) == 1, "All 6 genomes (parent + 5 children) in a wave must share identical batch_seeds!"
    assert saved_states[-1]["best_dna"][0] > 0.0, "CRN paired tournament failed to promote genuinely superior child!"
    # Verify full clone-vs-clone bit-for-bit CRN determinism (physics + brain_step rng_state)
    def _eval_seeded_life(seed_val):
        e = WormEnvironment(dna, bp, curr, 1500.0, env_bp, 3)
        e.reset(dna=dna, starting_yolk=1500.0, curriculum_tier=3, life_seed=seed_val)
        return e.evaluate_life(max_frames=300)

    with ThreadPoolExecutor(max_workers=2) as pool:
        det_scores = list(pool.map(_eval_seeded_life, [424242, 424242]))
    assert det_scores[0] == det_scores[1], f"Expected bit-for-bit clone CRN determinism across threads, got {det_scores}"

    # Verify strict monotonic AND CRN hurdle: beating parent WITHOUT clearing local_target_score
    # MUST be rejected (preserving selection pressure, stagnation, and rollbacks — never noise-walking!)
    strict_events = []
    def mock_eval_strict(genome, life_seeds=None):
        return int(12000 + genome[0])

    def mock_mut_strict(parent):
        c = parent.copy()
        c[0] += 1200.0  # Beats parent (13200 > 12000), but stays below local_target_score=20000
        return c

    def mock_load_strict():
        return {
            "generation": 0, "local_target_score": 20000, "local_stagnation_counter": 0,
            "ancestry_stack": [(np.array([0.0]), "root", 0.0, 20000, 20000, 0)],
            "current_node_id": "root", "dot_nodes": [], "dot_edges": [],
            "best_dna": np.array([0.0]), "lineage_total": 0.0, "lineage_count": 0,
            "absolute_best_dna": np.array([0.0]), "absolute_ceiling_score": 22500,
            "local_best_score": 20000, "doom_counter": 0, "rollback_count": 0, "lineage_age": 0,
        }

    def mock_save_strict(st):
        strict_events.append(dict(st))
        if len(strict_events) == 1:
            raise KeyboardInterrupt()

    eng_s = UniversalEvolutionEngine(
        evaluate_fn=mock_eval_strict,
        mutate_fn=mock_mut_strict,
        load_state_fn=mock_load_strict,
        save_state_fn=mock_save_strict,
        population_size=6,
        fitness_baseline=200,
        base_patience=10,
        max_doom_patience=500,
        confirm_evaluate_fn=mock_eval_strict,
        calibrate_initial_hurdle=False,
    )
    try:
        eng_s.run()
    except SystemExit:
        pass
    # Must NOT have promoted the sub-hurdle child; instead must hit stagnation / root puncture cleanly
    assert len(strict_events) >= 1 and strict_events[0]["best_dna"][0] == 0.0, \
        f"Sub-hurdle child must NOT bypass local_target_score! Got best_dna={strict_events[0]['best_dna']}"
    assert strict_events[0]["current_node_id"].startswith("root_puncture_"), \
        f"Expected stagnation rollback/puncture instead of noise promotion, got {strict_events[0]['current_node_id']}"
    print("   ✅ Full clone-level CRN determinism, paired parent+(P-1) batching, and strict AND hurdle validated.")


# =====================================================================
# PHASE 4A: ANALYTIC PHOTORECEPTOR RECEPTIVE-FIELD CONE VISION
# =====================================================================
def test_phase4a_receptive_field_cone_vision():
    print("🔬 [Phase 4A] Testing Analytic Photoreceptor Receptive-Field Solid-Angle Vision...")
    empty_x = np.zeros(0, dtype=np.float64)
    empty_y = np.zeros(0, dtype=np.float64)
    empty_act = np.zeros(0, dtype=np.bool_)

    # Baseline empty scene
    bg = np.zeros(64, dtype=np.float64)
    calculate_retinotopic_vision(
        500.0, 500.0, 0.0, 0.0, 60.0, 8, 8, 0,
        empty_x, empty_y, empty_act, 5.0,
        empty_x, empty_y, empty_act, 8.0,
        1000.0, 1000.0, bg, 500.0, 400.0, 1.0
    )

    # Food pellet (radius 5 px) placed at 220 px ahead, slightly offset laterally so center rays miss it
    f_in = np.zeros(64, dtype=np.float64)
    fx = np.array([720.0], dtype=np.float64)
    fy = np.array([508.0], dtype=np.float64)
    fa = np.array([True], dtype=np.bool_)
    calculate_retinotopic_vision(
        500.0, 500.0, 0.0, 0.0, 60.0, 8, 8, 0,
        fx, fy, fa, 5.0,
        empty_x, empty_y, empty_act, 8.0,
        1000.0, 1000.0, f_in, 500.0, 400.0, 1.0
    )
    food_delta = float(np.max(f_in - bg))
    print(f"   Food pellet (R=5 px) at 220 px offset between rays: max +ΔI = +{food_delta:.3f}")
    assert food_delta >= 0.12, f"Expected food visible via cone integration at 220 px (ΔI>=0.12), got {food_delta}"

    # Cruising bird (radius 8 px, Z=35) placed at 250 px ahead against bright noon sky
    b_in = np.zeros(64, dtype=np.float64)
    bx = np.array([750.0], dtype=np.float64)
    by = np.array([506.0], dtype=np.float64)
    ba = np.array([True], dtype=np.bool_)
    bs = np.array([0], dtype=np.uint32)
    calculate_retinotopic_vision(
        500.0, 500.0, 0.0, 0.0, 60.0, 8, 8, 0,
        empty_x, empty_y, empty_act, 5.0,
        bx, by, ba, 8.0,
        1000.0, 1000.0, b_in, 500.0, 400.0, 1.0, bs
    )
    bird_delta = float(np.min(b_in - bg))
    print(f"   Cruising bird (R=8 px) at 250 px against noon sky: min ΔI = {bird_delta:.3f}")
    assert bird_delta <= -0.25, f"Expected dark bird silhouette visible at 250 px (ΔI<=-0.25), got {bird_delta}"
    # Verify OPL Horizontal-Cell center-surround amplifies local contrast over uniform illumination
    bp_hc, _ = _make_bp_and_curr(seed=256087)
    N_hc = bp_hc.num_neurons
    from test_retinotopic_phototransduction import make_test_buffers, run_step
    on_target = 65   # Odd SAC node (ON-center)
    pr_center = 9    # Interior pixel (gx=1, gy=1) in 8x8 RETINA_L
    w_hc = pr_center * N_hc + on_target

    # Case A: Uniform bright sky across center + 4 neighbors (contrast == 0)
    b_uni = make_test_buffers(bp_hc)
    b_uni["weights"][w_hc] = 0.14
    compile_sparse_matrices_numba(b_uni["weights"], N_hc, b_uni["csr_indices"], b_uni["csr_indptr"], b_uni["csc_indices"], b_uni["csc_indptr"])
    for p in (pr_center, pr_center - 1, pr_center + 1, pr_center - 8, pr_center + 8):
        b_uni["activations"][p] = 0.0
    run_step(b_uni, bp_hc, frames_lived=250)

    # Case B: Bright center (0.0) surrounded by darker matte floor neighbors (dark current=0.80) -> high ON contrast
    b_spot = make_test_buffers(bp_hc)
    b_spot["weights"][w_hc] = 0.14
    compile_sparse_matrices_numba(b_spot["weights"], N_hc, b_spot["csr_indices"], b_spot["csr_indptr"], b_spot["csc_indices"], b_spot["csc_indptr"])
    for p in (pr_center - 1, pr_center + 1, pr_center - 8, pr_center + 8):
        b_spot["activations"][p] = 0.80
    b_spot["activations"][pr_center] = 0.0
    run_step(b_spot, bp_hc, frames_lived=250)

    print(f"   OPL HC ON-bipolar spike: uniform sky={b_uni['activations'][on_target]:.1f} vs bright food spot={b_spot['activations'][on_target]:.1f}")
    assert b_uni["activations"][on_target] == 0.0, "Uniform empty sky should stay sub-threshold at nascent ribbon weight!"
    assert b_spot["activations"][on_target] == 1.0, "Bright local spot on darker surround must trigger crisp ON-bipolar spike!"
    print("   ✅ Receptive-field cone vision & OPL horizontal-cell center-surround validated.")


# =====================================================================
# PHASE 4B: DUAL-REGIME WIND OLFACTION & BIRD AWARENESS (150 PX)
# =====================================================================
def test_phase4b_dual_regime_wind_olfaction_and_bird_awareness():
    print("🔬 [Phase 4B] Testing Dual-Regime Wind Olfaction & Tier 2+ Wind / 150px Bird Awareness...")
    bp, curr = _make_bp_and_curr(seed=256087)
    env_bp = EnvironmentBlueprint(width=900.0, height=800.0, num_foods=25, num_birds=3)

    # Check p_bird_aware == 150.0 and curriculum wind_strength staging
    assert abs(float(env_bp.env_params[3]) - 150.0) < 1e-6, f"Expected p_bird_aware=150.0, got {env_bp.env_params[3]}"
    assert abs(bp.bird_awareness - 150.0) < 1e-6
    assert curr.get_tier(0).wind_strength == 0.0
    assert curr.get_tier(1).wind_strength == 0.0
    assert curr.get_tier(2).wind_strength > 0.0, "Expected wind enabled in Tier 2!"
    assert curr.get_tier(3).wind_strength == 1.0

    sensor_nodes = np.array([0, 1], dtype=np.int32)
    sensor_angles = np.array([-0.5, 0.5], dtype=np.float64)
    sensor_radii = np.array([1.0, 1.0], dtype=np.float64)

    # 1. Close-range (70 px): clean stereo diffusion preserved EVEN upwind!
    inp_close_nowind = np.zeros(2, dtype=np.float64)
    inp_close_upwind = np.zeros(2, dtype=np.float64)
    fx = np.array([570.0], dtype=np.float64)
    fy = np.array([515.0], dtype=np.float64)
    fa = np.array([True], dtype=np.bool_)
    calculate_olfactory_signals(500.0, 500.0, 0.0, 12.0, fx, fy, fa, sensor_nodes, sensor_angles, sensor_radii, 50.0, inp_close_nowind, 0.0, 0.0, 100)
    # Wind blowing +X (away from worm, so worm at 500 is UPWIND of food at 570)
    calculate_olfactory_signals(500.0, 500.0, 0.0, 12.0, fx, fy, fa, sensor_nodes, sensor_angles, sensor_radii, 50.0, inp_close_upwind, 1.0, 0.0, 100)
    assert np.allclose(inp_close_nowind, inp_close_upwind, atol=1e-6), \
        f"Close-range stereo halo (<=110px) must stay isotropic! got {inp_close_nowind} vs {inp_close_upwind}"

    # 2. Long-range (240 px): downwind plume >> upwind scent
    fx_far = np.array([740.0], dtype=np.float64)
    fy_far = np.array([500.0], dtype=np.float64)
    inp_downwind = np.zeros(2, dtype=np.float64)
    inp_upwind = np.zeros(2, dtype=np.float64)
    # Wind blowing -X (from food at 740 toward worm at 500 => worm is DOWNWIND)
    calculate_olfactory_signals(500.0, 500.0, 0.0, 12.0, fx_far, fy_far, fa, sensor_nodes, sensor_angles, sensor_radii, 50.0, inp_downwind, -1.0, 0.0, 10)
    # Wind blowing +X (from worm at 500 toward food at 740 => worm is UPWIND)
    calculate_olfactory_signals(500.0, 500.0, 0.0, 12.0, fx_far, fy_far, fa, sensor_nodes, sensor_angles, sensor_radii, 50.0, inp_upwind, 1.0, 0.0, 10)
    mean_down = float(np.mean(inp_downwind))
    mean_up = float(np.mean(inp_upwind))
    print(f"   Long-range (240 px) olfaction: downwind={mean_down:.4f} vs upwind={mean_up:.4f} (ratio={mean_down/max(1e-6,mean_up):.1f}x)")
    assert mean_down > (mean_up * 5.0), f"Expected downwind plume >> upwind scent (>5x), got {mean_down} vs {mean_up}"
    print("   ✅ Dual-regime wind olfaction & 150px bird awareness validated.")


def test_limbic_fascicle_2stream_rng_and_tier6_bots_gating():
    print("🔬 [Track 1 & 2] Testing Limbic Fascicle Economics, 2-Stream CRN PRNG, & Tier 6 Bots Gating...")
    bp, curr = _make_bp_and_curr(seed=256087)
    N = bp.num_neurons
    lsets = _get_limbic_and_intero_node_sets(bp)
    anat = bp.flat_anatomy_mask.reshape((N, N))
    dist_2d = bp.distance_buffer.reshape((N, N))

    # 1. Limbic linear fascicle sprouting on SMELL_BIRD -> BLA/AMYGDALA vs non-fascicle baseline
    s_bird = sorted(lsets["smell_bird_l"])[0]
    d_bla = sorted(lsets["bla_l"])[0]
    assert anat[s_bird, d_bla] > 0.0
    zero_dna = np.zeros(bp.synapse_count + len(bp.physio_start), dtype=np.float64)
    zero_dna[bp.synapse_count:] = bp.physio_start.copy()

    # Check linear ATP tax in brain_step on SMELL_BIRD->BLA vs non-visual GEN3_L->GEN3_R
    from test_retinotopic_phototransduction import make_test_buffers, run_step
    d_val = float(dist_2d[s_bird, d_bla])
    vsets = _get_visual_domain_node_sets(bp)
    gen3_l = sorted(vsets["gen3_l"] & set(curr.get_all_unlocked_nodes_up_to(5)))
    gen3_r = sorted(vsets["gen3_r"] & set(curr.get_all_unlocked_nodes_up_to(5)))
    non_lim_pair = None
    for sg in gen3_l:
        if bp.neuron_type[sg] == 1:
            for dg in gen3_r:
                if anat[sg, dg] > 0.0 and float(dist_2d[sg, dg]) >= max(4.0, d_val - 1.0):
                    non_lim_pair = (sg, dg)
                    break
        if non_lim_pair is not None:
            break
    assert non_lim_pair is not None

    def _axon_drain(si, dj):
        b = make_test_buffers(bp)
        b["stomach"][0] = 1000.0
        b["physio_dna"][3] = 0.0
        b["physio_dna"][4] = 1.0
        if si is not None:
            b["weights"][si * N + dj] = 0.5
        compile_sparse_matrices_numba(b["weights"], N, b["csr_indices"], b["csr_indptr"], b["csc_indices"], b["csc_indptr"])
        run_step(b, bp, frames_lived=350)
        return 1000.0 - float(b["stomach"][0])

    base_d = _axon_drain(None, None)
    drain_limbic = _axon_drain(s_bird, d_bla) - base_d
    drain_gen3 = _axon_drain(non_lim_pair[0], non_lim_pair[1]) - base_d
    assert drain_limbic > 0.0 and drain_gen3 > 0.0
    assert drain_limbic < drain_gen3 * 0.65, f"Expected limbic fascicle linear tax < non-fascicle d^2 tax ({drain_limbic:.5f} vs {drain_gen3:.5f})"

    # 2. Tier 5 disables proto-social bots; Tier 6 enables them
    env_bp = EnvironmentBlueprint(width=900.0, height=800.0, num_foods=25, num_birds=3)
    dna_t5 = generate_dna(bp, curr, target_tier=5, seed=99)
    env5 = WormEnvironment(dna_t5, bp, curr, 1500.0, env_bp, 5)
    assert not np.any(env5.bots_active), "Tier 5 must have bots_active=False"
    env5.reset(dna=dna_t5, starting_yolk=1500.0, curriculum_tier=5, life_seed=1234)
    assert not np.any(env5.bots_active), "Tier 5 reset must have bots_active=False"

    dna_t6 = randomize_new_tier_nodes(dna_t5, target_tier=6, blueprint=bp, curriculum=curr, seed=100)
    env6 = WormEnvironment(dna_t6, bp, curr, 1500.0, env_bp, 6)
    assert np.all(env6.bots_active), "Tier 6 must activate proto-social bots"

    # 3. 2-stream rng_state CRN decoupling: brain mutation changing activations must NOT desync rng_state[0] (world physics)!
    dna_mut = dna_t5.copy()
    dna_mut[bp.synapse_count + 10] = 0.25  # Alter p_act_thresh so internal spikes differ
    env_a = WormEnvironment(dna_t5, bp, curr, 1500.0, env_bp, 5)
    env_b = WormEnvironment(dna_mut, bp, curr, 1500.0, env_bp, 5)
    env_a.reset(dna=dna_t5, starting_yolk=1500.0, curriculum_tier=5, life_seed=55555)
    env_b.reset(dna=dna_mut, starting_yolk=1500.0, curriculum_tier=5, life_seed=55555)
    assert len(env_a.rng_state) == 2 and env_a.rng_state[0] == env_b.rng_state[0] and env_a.rng_state[1] == env_b.rng_state[1]
    for _ in range(40):
        env_a.step(fast_mode=True)
        env_b.step(fast_mode=True)
    assert env_a.rng_state[0] == env_b.rng_state[0], "World physics rng_state[0] must not desync on neural threshold change"
    assert np.allclose(env_a.birds_x, env_b.birds_x) and np.allclose(env_a.birds_y, env_b.birds_y), "Bird positions must stay identical under CRN!"
    print("   ✅ Limbic linear fascicle, Tier 6 bots gating, and 2-stream CRN world/brain PRNG decoupling verified.")


if __name__ == "__main__":
    test_phase1_topographic_prewiring_and_motherboard_preservation()
    test_phase1_embryonic_retinal_waves()
    test_phase1_myelinated_visual_fascicle_sprouting_and_tax()
    test_phase2_light_gated_photoreceptor_metabolism()
    test_phase3_thread_safe_crn_and_paired_evolution()
    test_phase4a_receptive_field_cone_vision()
    test_phase4b_dual_regime_wind_olfaction_and_bird_awareness()
    test_limbic_fascicle_2stream_rng_and_tier6_bots_gating()
    print("\n🎉 ALL PHASE 1-4 VISION & EVOLUTION UPGRADE TESTS PASSED!")
