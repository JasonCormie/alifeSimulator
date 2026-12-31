"""Unit tests for Multi-Scale Mutation, Biological Crossover, 4-Island Evolution, and Persistence."""
import os
import sys
import shutil
import subprocess
import tempfile
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.organism import OrganismBlueprint
from core.curriculum import Curriculum
from core.genetics import (
    generate_dna, mutate_dna, crossover_dna, MUTATION_SCALE_PROFILES, PHYSIO_GENE_UNLOCK_TIER
)
from systems.evolution_engine import UniversalEvolutionEngine
import systems.state_manager as state_manager


def _assert_biological_masks(dna, blueprint, curriculum, target_tier, reference_physio_start=None):
    """Verifies Dale's Principle, anatomy mask, tier mask, Retina Shield, r_max, and locked future physio."""
    N = blueprint.num_neurons
    syn_count = blueprint.synapse_count
    w_flat = dna[:syn_count]
    w_2d = w_flat.reshape((N, N))
    physio = dna[syn_count:]

    # 1. No NaN / Inf
    assert np.all(np.isfinite(dna)), "DNA contains NaN or Inf"

    # 2. Dale's Principle
    signs = blueprint.node_signs
    exc_rows = signs > 0
    inh_rows = signs < 0
    assert np.all(w_2d[exc_rows] >= -1e-12), "Dale's Principle violated on excitatory rows"
    assert np.all(w_2d[inh_rows] <= 1e-12), "Dale's Principle violated on inhibitory rows"
    assert np.all(np.abs(w_2d) <= 2.0 + 1e-12), "Synaptic weight exceeded [-2, 2] bounds"

    # 3. Anatomy mask
    forbidden_anat = (blueprint.flat_anatomy_mask == 0.0)
    assert np.all(w_flat[forbidden_anat] == 0.0), "flat_anatomy_mask violated"

    # 4. Tier mask
    allowed_nodes = curriculum.get_all_unlocked_nodes_up_to(target_tier)
    tier_mask_2d = np.zeros((N, N), dtype=np.float64)
    if len(allowed_nodes) > 0:
        tier_mask_2d[np.ix_(allowed_nodes, allowed_nodes)] = 1.0
    assert np.all(w_2d[tier_mask_2d == 0.0] == 0.0), "tier_mask_2d violated"

    # 5. Retina Shield (incoming to left/right photoreceptor blocks)
    if hasattr(blueprint, 'idx_eye_l'):
        assert np.all(w_2d[:, blueprint.idx_eye_l : blueprint.idx_eye_l + 64] == 0.0), "Retina Shield (L) violated"
    if hasattr(blueprint, 'idx_eye_r'):
        assert np.all(w_2d[:, blueprint.idx_eye_r : blueprint.idx_eye_r + 64] == 0.0), "Retina Shield (R) violated"

    # 6. Grey Matter spatial r_max
    dist_2d = blueprint.distance_buffer.reshape((N, N))
    is_local = (blueprint.neuron_type == 0).reshape((N, 1))
    assert np.all(w_2d[is_local & (dist_2d > blueprint.r_max)] == 0.0), "Grey-matter r_max violated"

    # 7. Future-tier physiological genes remain strictly locked
    if reference_physio_start is not None:
        for idx, unlock_t in enumerate(PHYSIO_GENE_UNLOCK_TIER):
            if idx < len(physio) and unlock_t > target_tier:
                assert np.isclose(physio[idx], reference_physio_start[idx]), (
                    f"Future-tier physio gene {idx} (unlock_tier={unlock_t}) mutated on Tier {target_tier}: "
                    f"{physio[idx]} != {reference_physio_start[idx]}"
                )


def test_multiscale_mutation_scaling_and_masks():
    print("Running test_multiscale_mutation_scaling_and_masks...")
    bp = OrganismBlueprint("species_org_v12.json", seed=256087)
    curr = Curriculum(blueprint=bp, seed=256087)
    target_tier = 3

    # Build a rich Tier 3 baseline DNA
    base_dna = generate_dna(bp, curr, target_tier, seed=256087)
    # Give base_dna some active plastic synapses so micro/std/macro/wasteland all have plenty to edit
    for _ in range(3):
        base_dna = mutate_dna(base_dna, bp, curr, target_tier, scale="standard")
    ref_physio = bp.physio_start.copy()

    syn_count = bp.synapse_count
    scale_order = ("micro", "standard", "macro", "wasteland")
    mean_edits = {}
    mean_delta = {}

    for sc in scale_order:
        assert sc in MUTATION_SCALE_PROFILES
        edits_list = []
        deltas_list = []
        for _ in range(10):
            child = mutate_dna(base_dna, bp, curr, target_tier, scale=sc)
            _assert_biological_masks(child, bp, curr, target_tier, reference_physio_start=ref_physio)
            diff = np.abs(child[:syn_count] - base_dna[:syn_count])
            changed = diff > 1e-12
            edits_list.append(int(np.sum(changed)))
            if np.any(changed):
                deltas_list.append(float(np.mean(diff[changed])))
        mean_edits[sc] = float(np.mean(edits_list))
        mean_delta[sc] = float(np.mean(deltas_list))

    print(f"  Mean edited synapses: { {k: round(v, 1) for k, v in mean_edits.items()} }")
    print(f"  Mean edit amplitude:  { {k: round(v, 4) for k, v in mean_delta.items()} }")

    assert mean_edits["micro"] < mean_edits["standard"] < mean_edits["macro"] < mean_edits["wasteland"], (
        f"Expected strictly ascending edited synapse counts: {mean_edits}"
    )
    assert mean_delta["micro"] < mean_delta["standard"] < mean_delta["macro"] < mean_delta["wasteland"], (
        f"Expected strictly ascending edit amplitudes: {mean_delta}"
    )
    print("  PASS")


def test_domain_block_and_wasteland_graft_crossover():
    print("Running test_domain_block_and_wasteland_graft_crossover...")
    bp = OrganismBlueprint("species_org_v12.json", seed=256087)
    curr = Curriculum(blueprint=bp, seed=256087)
    target_tier = 3
    N = bp.num_neurons
    syn_count = bp.synapse_count
    ref_physio = bp.physio_start.copy()

    # Construct two diverged valid Tier 3 parents
    base_dna = generate_dna(bp, curr, target_tier, seed=256087)
    dna_a = base_dna.copy()
    dna_b = base_dna.copy()
    for _ in range(8):
        dna_a = mutate_dna(dna_a, bp, curr, target_tier, scale="macro")
        dna_b = mutate_dna(dna_b, bp, curr, target_tier, scale="wasteland")

    w_a = dna_a[:syn_count].reshape((N, N))
    w_b = dna_b[:syn_count].reshape((N, N))
    p_a = dna_a[syn_count:]
    p_b = dna_b[syn_count:]

    # --- Test 1: domain_block crossover ---
    rng = np.random.default_rng(12345)
    child_db = crossover_dna(dna_a, dna_b, bp, curr, target_tier, mode="domain_block", polygenic_blend=0.25, rng=rng)
    _assert_biological_masks(child_db, bp, curr, target_tier, reference_physio_start=ref_physio)

    w_c = child_db[:syn_count].reshape((N, N))
    domains_from_a = 0
    domains_from_b = 0
    shared_blend_checks = 0

    for d_nodes in bp.astrocyte_domains:
        valid_rows = [int(r) for r in d_nodes if 0 <= int(r) < N]
        if not valid_rows:
            continue
        ra = w_a[valid_rows, :]
        rb = w_b[valid_rows, :]
        rc = w_c[valid_rows, :]

        # Structural sprouting topology (non-zero mask) of each domain must match A or B cleanly
        nz_a = (ra != 0.0)
        nz_b = (rb != 0.0)
        nz_c = (rc != 0.0)
        matches_a_topo = np.array_equal(nz_c, nz_a)
        matches_b_topo = np.array_equal(nz_c, nz_b)
        assert matches_a_topo or matches_b_topo, "Domain sprouting topology scrambled across parents!"

        # Check polygenic blending on synapses active in BOTH parents with different weights:
        # Retained A domains (~75%) stay bit-exact Parent A (0% contraction); swapped B domains (~25%) blend.
        both_diff = nz_a & nz_b & (np.abs(ra - rb) > 1e-6)
        if np.any(both_diff):
            expected_a_exact = ra[both_diff]
            expected_b_prim = 0.75 * rb[both_diff] + 0.25 * ra[both_diff]
            actual = rc[both_diff]
            ok_a = np.allclose(actual, expected_a_exact, atol=1e-6)
            ok_b = np.allclose(actual, expected_b_prim, atol=1e-6)
            assert ok_a or ok_b, "Domain-block inheritance (exact A or blended B) failed!"
            if ok_a and not ok_b:
                domains_from_a += 1
            elif ok_b and not ok_a:
                domains_from_b += 1
            shared_blend_checks += int(np.sum(both_diff))

    assert shared_blend_checks > 0, "Expected shared active synapses with distinct weights"
    assert domains_from_a > 0 and domains_from_b > 0, (
        f"Expected mixed domain inheritance from both parents (A={domains_from_a}, B={domains_from_b})"
    )

    # Check physio_dna unlocked alleles came from A, B, or midpoint
    p_c = child_db[syn_count:]
    for idx, unlock_t in enumerate(PHYSIO_GENE_UNLOCK_TIER):
        if idx < len(p_c) and unlock_t <= target_tier:
            va, vb, vc = p_a[idx], p_b[idx], p_c[idx]
            mid = 0.5 * (va + vb)
            assert (
                np.isclose(vc, va, atol=1e-9)
                or np.isclose(vc, vb, atol=1e-9)
                or np.isclose(vc, mid, atol=1e-9)
            ), f"Unexpected physio allele {idx}: {vc} not in {{{va}, {vb}, {mid}}}"

    # --- Test 2: wasteland_graft crossover ---
    plastic_nodes = set(int(n) for n in curr.get_tier(target_tier).unlocked_nodes)
    plastic_domain_indices = set()
    for d_idx, d_nodes in enumerate(bp.astrocyte_domains):
        if any(int(r) in plastic_nodes for r in d_nodes):
            plastic_domain_indices.add(d_idx)

    for trial in range(5):
        child_wg = crossover_dna(
            dna_a, dna_b, bp, curr, target_tier,
            mode="wasteland_graft", polygenic_blend=0.25,
            rng=np.random.default_rng(700 + trial)
        )
        _assert_biological_masks(child_wg, bp, curr, target_tier, reference_physio_start=ref_physio)
        w_g = child_wg[:syn_count].reshape((N, N))

        changed_domains = []
        for d_idx, d_nodes in enumerate(bp.astrocyte_domains):
            valid_rows = [int(r) for r in d_nodes if 0 <= int(r) < N]
            if not valid_rows:
                continue
            if not np.allclose(w_g[valid_rows, :], w_a[valid_rows, :], atol=1e-12):
                changed_domains.append(d_idx)

        assert 1 <= len(changed_domains) <= 3, (
            f"Expected 1..3 grafted domains, got {len(changed_domains)}: {changed_domains}"
        )
        for cd in changed_domains:
            assert cd in plastic_domain_indices, (
                f"wasteland_graft modified non-plastic domain {cd} (allowed: {plastic_domain_indices})"
            )

    print(f"  Domain inheritance A={domains_from_a}, B={domains_from_b}, shared_blends={shared_blend_checks}")
    print("  PASS")


class _StopTest(Exception):
    pass


def _make_legacy_state(dna, target=10000, ceiling=12000):
    return {
        'generation': 100,
        'local_target_score': target,
        'local_best_score': target,
        'local_stagnation_counter': 0,
        'ancestry_stack': [(dna.copy(), 'champ_50', 8000.0, target, target, 0)],
        'current_node_id': 'champ_50',
        'dot_nodes': ['"champ_50" [label="Gen 50\\nScore 10000", fillcolor="lightgreen"];'],
        'dot_edges': [],
        'best_dna': dna.copy(),
        'lineage_total': 0.0,
        'lineage_count': 0,
        'absolute_best_dna': dna.copy(),
        'absolute_ceiling_score': ceiling,
        'doom_counter': 0,
        'rollback_count': 0,
        'lineage_age': 50,
    }


def test_legacy_state_auto_upgrade_and_stratified_litter():
    print("Running test_legacy_state_auto_upgrade_and_stratified_litter...")
    base_dna = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    seen_scales = []
    seen_xover_modes = []
    saved_payloads = []
    wave_counter = {'n': 0}

    def mutate_fn(dna, scale="standard"):
        seen_scales.append(scale)
        step = {"micro": 0.01, "standard": 0.05, "macro": 0.1, "wasteland": 0.25}[scale]
        out = dna.copy()
        out[0] += step
        return out

    def crossover_fn(dna_a, dna_b, mode="domain_block"):
        seen_xover_modes.append(mode)
        return 0.5 * (dna_a + dna_b)

    def eval_fn(dna, life_seeds=None):
        # Stop after 4 full waves (1 cycle across all 4 islands)
        if life_seeds is not None:
            # First call of wave 5 stops the test
            if len(seen_scales) >= 4 * 7 + 3:  # 1 sanity + 3 initial seeds + 4 waves * 7 children
                pass
        return 8000

    # Track exact waves by wrapping evaluate_fn on distinct life_seeds tuples
    seen_seed_batches = set()

    def tracked_eval(dna, life_seeds=None):
        if life_seeds is not None:
            if life_seeds not in seen_seed_batches:
                if len(seen_seed_batches) >= 4:
                    raise _StopTest()
                seen_seed_batches.add(life_seeds)
                wave_counter['n'] = len(seen_seed_batches)
        return 8000

    def save_fn(payload):
        saved_payloads.append(payload)

    engine = UniversalEvolutionEngine(
        evaluate_fn=tracked_eval,
        mutate_fn=mutate_fn,
        load_state_fn=lambda: _make_legacy_state(base_dna, target=10000, ceiling=12000),
        save_state_fn=save_fn,
        population_size=8,
        fitness_baseline=200,
        base_patience=500,
        max_doom_patience=20000,
        confirm_evaluate_fn=lambda dna, life_seeds=None: 8000,
        calibrate_initial_hurdle=False,
        crossover_fn=crossover_fn,
        num_islands=4,
        migration_interval_waves=1,
    )

    try:
        engine.run()
    except _StopTest:
        pass

    assert wave_counter['n'] == 4, f"Expected 4 waves executed, got {wave_counter['n']}"
    for req_scale in ("micro", "standard", "macro", "wasteland"):
        assert req_scale in seen_scales, f"Scale '{req_scale}' was never invoked! Seen: {set(seen_scales)}"
    assert "domain_block" in seen_xover_modes, f"domain_block crossover not invoked: {seen_xover_modes}"
    assert "wasteland_graft" in seen_xover_modes, f"wasteland_graft crossover not invoked: {seen_xover_modes}"
    print(f"  Scales invoked: {sorted(set(seen_scales))} | Crossover modes: {sorted(set(seen_xover_modes))}")
    print("  PASS")


def test_wasteland_stepping_stones_and_dieoff_repopulation():
    print("Running test_wasteland_stepping_stones_and_dieoff_repopulation...")
    # dna[0] encodes genome fitness directly:
    # Core islands live at dna[0] == 10000.
    # Phase 1: Wasteland wave 1 gets child with score 7500 (> parent 7000, >= 65% of 10000, < 10000 core hurdle)
    #          -> must adopt immediately WITHOUT calling confirm_evaluate_fn!
    # Phase 2: Wasteland waves 2, 3, 4 get children scoring 2000 (< 40% of 10000 = 4000)
    #          -> on wave 4 (3rd strike), Wasteland MUST die off and repopulate from a Core Island!
    core_dna = np.array([10000.0, 0.0], dtype=np.float64)
    confirm_calls = {'n': 0}
    waste_waves = {'n': 0}
    saved = []

    # Build pre-populated 4-island state so we control exact starting scores cleanly
    islands = [
        {
            'id': 0, 'role': 'elite', 'dna': np.array([10000.0, 1.0]),
            'local_target_score': 10000, 'local_best_score': 10000,
            'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0,
            'node_id': 'champ_50', 'lineage_total': 0.0, 'lineage_count': 0,
            'dieoff_strikes': 0, 'ancestry_stack': [(np.array([10000.0, 1.0]), 'champ_50', 0.0, 10000, 10000, 0)],
        },
        {
            'id': 1, 'role': 'branch_a', 'dna': np.array([10000.0, 2.0]),
            'local_target_score': 10000, 'local_best_score': 10000,
            'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0,
            'node_id': 'i1_seed', 'lineage_total': 0.0, 'lineage_count': 0,
            'dieoff_strikes': 0, 'ancestry_stack': [(np.array([10000.0, 2.0]), 'i1_seed', 0.0, 10000, 10000, 0)],
        },
        {
            'id': 2, 'role': 'branch_b', 'dna': np.array([10000.0, 3.0]),
            'local_target_score': 10000, 'local_best_score': 10000,
            'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0,
            'node_id': 'i2_seed', 'lineage_total': 0.0, 'lineage_count': 0,
            'dieoff_strikes': 0, 'ancestry_stack': [(np.array([10000.0, 3.0]), 'i2_seed', 0.0, 10000, 10000, 0)],
        },
        {
            'id': 3, 'role': 'wasteland', 'dna': np.array([7000.0, 99.0]),
            'local_target_score': 7000, 'local_best_score': 7000,
            'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0,
            'node_id': 'i3_seed', 'lineage_total': 0.0, 'lineage_count': 0,
            'dieoff_strikes': 0, 'ancestry_stack': [],
        },
    ]

    state = _make_legacy_state(core_dna, target=10000, ceiling=15000)
    state['islands'] = islands
    state['island_wave_idx'] = 3  # Start directly on Wasteland (Island 3)

    seen_batches = {}
    repop_observed = {'done': False}

    def mutate_fn(dna, scale="standard"):
        out = dna.copy()
        if scale == "wasteland":
            # Distinguish normal wasteland children vs repopulation burst from Core (dna[1] in {1,2,3})
            if dna[1] in (1.0, 2.0, 3.0):
                # Repopulation from a healthy Core Island! Tag with +100 to verify donor origin!
                out[0] = 8500.0
                out[1] = dna[1] + 100.0
            else:
                if waste_waves['n'] == 0:
                    out[0] = 7500.0  # Stepping stone: > 7000 parent, >= 6500 floor, < 10000 core target
                else:
                    out[0] = 2000.0  # Lethal die-off: < 4000 (40% of 10000)
        elif scale == "macro" and dna[1] == 99.0:
            out[0] = 7200.0 if waste_waves['n'] == 0 else 2000.0
        else:
            out[0] = min(out[0], 9000.0)  # Core children don't promote during this test
        return out

    def crossover_fn(dna_a, dna_b, mode="domain_block"):
        out = dna_a.copy()
        if dna_a[1] == 99.0:
            out[0] = 7100.0 if waste_waves['n'] == 0 else 2000.0
        else:
            out[0] = 9000.0
        return out

    def eval_fn(dna, life_seeds=None):
        if life_seeds is not None and life_seeds not in seen_batches:
            seen_batches[life_seeds] = True
            # Detect wasteland waves by parent/child dna[1] == 99.0
            if dna[1] == 99.0:
                waste_waves['n'] += 1
        return int(dna[0])

    def confirm_fn(dna, life_seeds=None):
        confirm_calls['n'] += 1
        return int(dna[0])

    def save_fn(payload):
        saved.append(payload)
        w = payload['islands'][3]
        if w['node_id'].startswith('waste_repop_'):
            repop_observed['done'] = True
            raise _StopTest()

    engine = UniversalEvolutionEngine(
        evaluate_fn=eval_fn,
        mutate_fn=mutate_fn,
        load_state_fn=lambda: state,
        save_state_fn=save_fn,
        population_size=4,
        fitness_baseline=200,
        base_patience=500,
        max_doom_patience=20000,
        confirm_evaluate_fn=confirm_fn,
        calibrate_initial_hurdle=False,
        crossover_fn=crossover_fn,
        num_islands=4,
        migration_interval_waves=1,
    )

    try:
        engine.run()
    except _StopTest:
        pass

    assert repop_observed['done'], "Wasteland die-off & source-sink repopulation did not trigger!"
    assert confirm_calls['n'] == 1, (
        f"Expected confirm_evaluate_fn called ONLY once (warmup), never for wasteland stepping stone; got {confirm_calls['n']}"
    )
    last_state = saved[-1]
    w_isl = last_state['islands'][3]
    # Verify stepping-stone plum node was logged BEFORE repopulation orange node
    plum_nodes = [n for n in last_state['dot_nodes'] if 'fillcolor="plum"' in n and 'waste_' in n]
    repop_nodes = [n for n in last_state['dot_nodes'] if 'Wasteland Repop' in n and 'fillcolor="orange"' in n]
    assert len(plum_nodes) >= 1, f"Missing plum stepping-stone DOT node: {last_state['dot_nodes']}"
    assert len(repop_nodes) == 1, f"Missing orange wasteland repop DOT node: {last_state['dot_nodes']}"
    # Verify repopulated DNA came from Core Island (dna[1] in {101, 102, 103})
    assert w_isl['dna'][1] in (101.0, 102.0, 103.0), f"Wasteland not repopulated from Core Island: {w_isl['dna']}"
    assert w_isl['dieoff_strikes'] == 0
    # Verify Core Islands untouched
    assert last_state['islands'][0]['dna'][1] == 1.0
    assert last_state['islands'][1]['dna'][1] == 2.0
    assert last_state['islands'][2]['dna'][1] == 3.0
    print(f"  Stepping stone adopted (0 confirm calls), die-off repopulated from Core donor tag={w_isl['dna'][1]}")
    print("  PASS")


def test_core_branch_recovery_preserves_siblings_and_stack_cap():
    print("Running test_core_branch_recovery_preserves_siblings_and_stack_cap...")
    # Part 1: Branch A stagnates with empty stack -> recovers via hybrid without touching Elite or Branch B
    base_dna = np.array([1000.0, 1.0], dtype=np.float64)
    islands = [
        {
            'id': 0, 'role': 'elite', 'dna': np.array([1000.0, 10.0]),
            'local_target_score': 1000, 'local_best_score': 1000,
            'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0,
            'node_id': 'elite_0', 'lineage_total': 0.0, 'lineage_count': 0,
            'dieoff_strikes': 0, 'ancestry_stack': [(np.array([1000.0, 10.0]), 'elite_0', 0.0, 1000, 1000, 0)],
        },
        {
            'id': 1, 'role': 'branch_a', 'dna': np.array([900.0, 20.0]),
            'local_target_score': 900, 'local_best_score': 900,
            'stagnation_counter': 15.0, 'rollback_count': 0, 'age': 10,
            'node_id': 'br_a_0', 'lineage_total': 0.0, 'lineage_count': 0,
            'dieoff_strikes': 0, 'ancestry_stack': [(np.array([900.0, 20.0]), 'br_a_0', 0.0, 900, 900, 0)],
        },
        {
            'id': 2, 'role': 'branch_b', 'dna': np.array([950.0, 30.0]),
            'local_target_score': 950, 'local_best_score': 950,
            'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0,
            'node_id': 'br_b_0', 'lineage_total': 0.0, 'lineage_count': 0,
            'dieoff_strikes': 0, 'ancestry_stack': [(np.array([950.0, 30.0]), 'br_b_0', 0.0, 950, 950, 0)],
        },
        {
            'id': 3, 'role': 'wasteland', 'dna': np.array([700.0, 40.0]),
            'local_target_score': 700, 'local_best_score': 700,
            'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0,
            'node_id': 'waste_0', 'lineage_total': 0.0, 'lineage_count': 0,
            'dieoff_strikes': 0, 'ancestry_stack': [],
        },
    ]
    state = _make_legacy_state(base_dna, target=1000, ceiling=1000)
    state['islands'] = islands
    state['island_wave_idx'] = 1  # Start right on Branch A

    reseed_saved = []

    def mutate_fn(dna, scale="standard"):
        out = dna.copy()
        out[0] = 500.0  # Fail to beat target so Branch A triggers stagnation immediately
        return out

    def crossover_fn(dna_a, dna_b, mode="domain_block"):
        out = 0.5 * (dna_a + dna_b)
        out[1] = 777.0  # Tag hybrid
        return out

    def save_fn(payload):
        reseed_saved.append(payload)
        if payload['islands'][1]['node_id'].startswith('branch_reseed_i1_'):
            raise _StopTest()

    engine = UniversalEvolutionEngine(
        evaluate_fn=lambda dna, life_seeds=None: int(dna[0]),
        mutate_fn=mutate_fn,
        load_state_fn=lambda: state,
        save_state_fn=save_fn,
        population_size=4,
        fitness_baseline=200,
        base_patience=5,
        max_doom_patience=5000,
        score_threshold=10000,
        confirm_evaluate_fn=lambda dna, life_seeds=None: int(dna[0]),
        calibrate_initial_hurdle=False,
        crossover_fn=crossover_fn,
        num_islands=4,
        migration_interval_waves=1,
    )

    try:
        engine.run()
    except _StopTest:
        pass

    assert len(reseed_saved) > 0
    final = reseed_saved[-1]
    assert final['islands'][1]['node_id'].startswith('branch_reseed_i1_')
    assert final['islands'][1]['dna'][1] == 777.0, "Branch A did not recover via cross-island hybrid!"
    assert final['islands'][1]['local_target_score'] == int(900 * 0.85)
    # Sibling islands completely intact!
    assert final['islands'][0]['dna'][1] == 10.0 and final['islands'][0]['local_target_score'] == 1000
    assert final['islands'][2]['dna'][1] == 30.0 and final['islands'][2]['local_target_score'] == 950

    # Part 2: Verify per-island ancestry_stack strictly capped at <= 10 after 15 consecutive promotions
    promo_state = _make_legacy_state(np.array([1000.0, 0.0]), target=1000, ceiling=1000)
    promo_count = {'n': 0}
    last_promo = {}

    def climbing_mutate(dna, scale="standard"):
        out = dna.copy()
        out[0] += 500.0
        return out

    def promo_save(payload):
        last_promo['p'] = payload
        promo_count['n'] += 1
        if promo_count['n'] >= 20:
            raise _StopTest()

    engine2 = UniversalEvolutionEngine(
        evaluate_fn=lambda dna, life_seeds=None: int(dna[0]),
        mutate_fn=climbing_mutate,
        load_state_fn=lambda: promo_state,
        save_state_fn=promo_save,
        population_size=4,
        fitness_baseline=200,
        base_patience=500,
        max_doom_patience=50000,
        confirm_evaluate_fn=lambda dna, life_seeds=None: int(dna[0]),
        calibrate_initial_hurdle=False,
        crossover_fn=lambda a, b, mode="domain_block": 0.5 * (a + b),
        num_islands=4,
    )

    try:
        engine2.run()
    except _StopTest:
        pass

    for isl in last_promo['p']['islands']:
        assert len(isl['ancestry_stack']) <= 10, f"Island {isl['id']} stack exceeded 10: {len(isl['ancestry_stack'])}"
    print("  Branch recovery isolated + all per-island ancestry_stacks capped <= 10")
    print("  PASS")


def test_global_doomsday_cross_island_tournament():
    print("Running test_global_doomsday_cross_island_tournament...")
    # Branch B has a superior verified genome (18000) vs Vault (12000), Elite (11000), Branch A (9000), Wasteland (7000)
    vault_dna = np.array([12000.0, 0.0], dtype=np.float64)
    islands = [
        {
            'id': 0, 'role': 'elite', 'dna': np.array([11000.0, 1.0]),
            'local_target_score': 14000, 'local_best_score': 14000,
            'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0,
            'node_id': 'elite_0', 'lineage_total': 0.0, 'lineage_count': 0,
            'dieoff_strikes': 0, 'ancestry_stack': [(np.array([11000.0, 1.0]), 'elite_0', 0.0, 14000, 14000, 0)],
        },
        {
            'id': 1, 'role': 'branch_a', 'dna': np.array([9000.0, 2.0]),
            'local_target_score': 11000, 'local_best_score': 11000,
            'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0,
            'node_id': 'br_a_0', 'lineage_total': 0.0, 'lineage_count': 0,
            'dieoff_strikes': 0, 'ancestry_stack': [(np.array([9000.0, 2.0]), 'br_a_0', 0.0, 11000, 11000, 0)],
        },
        {
            'id': 2, 'role': 'branch_b', 'dna': np.array([18000.0, 3.0]),
            'local_target_score': 13000, 'local_best_score': 13000,
            'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0,
            'node_id': 'br_b_0', 'lineage_total': 0.0, 'lineage_count': 0,
            'dieoff_strikes': 0, 'ancestry_stack': [(np.array([18000.0, 3.0]), 'br_b_0', 0.0, 13000, 13000, 0)],
        },
        {
            'id': 3, 'role': 'wasteland', 'dna': np.array([7000.0, 4.0]),
            'local_target_score': 7000, 'local_best_score': 7000,
            'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0,
            'node_id': 'waste_0', 'lineage_total': 0.0, 'lineage_count': 0,
            'dieoff_strikes': 0, 'ancestry_stack': [],
        },
    ]
    state = _make_legacy_state(vault_dna, target=14000, ceiling=12000)
    state['islands'] = islands
    state['doom_counter'] = 99  # Next non-ceiling wave exceeds max_doom_patience=100

    saved = []
    tourney_seed_lengths = []

    def confirm_fn(dna, life_seeds=None):
        if life_seeds is not None:
            tourney_seed_lengths.append(len(life_seeds))
        return int(dna[0])

    def save_fn(payload):
        saved.append(payload)
        if payload['islands'][0]['node_id'].startswith('doom_'):
            raise _StopTest()

    engine = UniversalEvolutionEngine(
        evaluate_fn=lambda dna, life_seeds=None: int(dna[0]),
        mutate_fn=lambda dna, scale="standard": np.array([5000.0, dna[1]]),  # Children score low to trigger doom
        load_state_fn=lambda: state,
        save_state_fn=save_fn,
        population_size=4,
        fitness_baseline=200,
        base_patience=500,
        max_doom_patience=100,
        confirm_evaluate_fn=confirm_fn,
        calibrate_initial_hurdle=False,
        crossover_fn=lambda a, b, mode="domain_block": np.array([5000.0, 999.0]),
        num_islands=4,
    )

    try:
        engine.run()
    except _StopTest:
        pass

    assert len(saved) > 0
    assert tourney_seed_lengths and all(n == 50 for n in tourney_seed_lengths), (
        f"Expected 50-life Cross-Island Tournament, got seed lengths: {tourney_seed_lengths}"
    )
    res = saved[-1]
    assert res['absolute_ceiling_score'] == 18000, f"Expected Vault updated to Branch B 18000, got {res['absolute_ceiling_score']}"
    assert res['islands'][0]['dna'][1] == 3.0, "Elite not anchored to tournament winner (Branch B)!"
    # Weakest branch (Branch A, 9000) was re-seeded via crossover (tag 999.0)
    assert res['islands'][1]['node_id'].startswith('doom_reseed_i1_')
    assert res['islands'][1]['dna'][1] == 999.0
    # Healthy sibling branch (Branch B) preserved intact!
    assert res['islands'][2]['node_id'] == 'br_b_0'
    assert res['islands'][2]['dna'][1] == 3.0
    assert res['doom_counter'] == 0
    print("  Tournament promoted Branch B -> Vault & Elite, re-seeded weakest Branch A, preserved Branch B")
    print("  PASS")


def test_state_manager_islands_roundtrip():
    print("Running test_state_manager_islands_roundtrip...")
    bp = OrganismBlueprint("species_org_v12.json", seed=256087)
    curr = Curriculum(blueprint=bp, seed=256087)
    target_tier = 3
    dna0 = generate_dna(bp, curr, target_tier, seed=256087)
    dna1 = mutate_dna(dna0, bp, curr, target_tier, scale="standard")
    dna2 = mutate_dna(dna0, bp, curr, target_tier, scale="macro")
    dna3 = mutate_dna(dna0, bp, curr, target_tier, scale="wasteland")

    islands = [
        {
            'id': 0, 'role': 'elite', 'dna': dna0, 'local_target_score': 15000,
            'local_best_score': 16000, 'stagnation_counter': 12.0, 'rollback_count': 0,
            'age': 100, 'node_id': 'champ_100', 'lineage_total': 50000.0, 'lineage_count': 4,
            'dieoff_strikes': 0, 'ancestry_stack': [(dna0.copy(), 'champ_100', 12500.0, 15000, 16000, 0)],
        },
        {
            'id': 1, 'role': 'branch_a', 'dna': dna1, 'local_target_score': 14200,
            'local_best_score': 14500, 'stagnation_counter': 5.0, 'rollback_count': 1,
            'age': 80, 'node_id': 'i1_seed_50', 'lineage_total': 20000.0, 'lineage_count': 2,
            'dieoff_strikes': 0, 'ancestry_stack': [(dna1.copy(), 'i1_seed_50', 10000.0, 14200, 14500, 1)],
        },
        {
            'id': 2, 'role': 'branch_b', 'dna': dna2, 'local_target_score': 13500,
            'local_best_score': 13500, 'stagnation_counter': 0.0, 'rollback_count': 0,
            'age': 60, 'node_id': 'i2_seed_50', 'lineage_total': 0.0, 'lineage_count': 0,
            'dieoff_strikes': 0, 'ancestry_stack': [(dna2.copy(), 'i2_seed_50', 0.0, 13500, 13500, 0)],
        },
        {
            'id': 3, 'role': 'wasteland', 'dna': dna3, 'local_target_score': 10500,
            'local_best_score': 11200, 'stagnation_counter': 21.0, 'rollback_count': 0,
            'age': 40, 'node_id': 'waste_90', 'lineage_total': 0.0, 'lineage_count': 0,
            'dieoff_strikes': 2, 'ancestry_stack': [],
        },
    ]

    orig_dir = state_manager.CHAMPIONS_DIR
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            state_manager.CHAMPIONS_DIR = tmpdir
            state_manager.save_and_log_state(
                generation=500,
                best_score=16000,
                stag_counter=12.0,
                ancestry=islands[0]['ancestry_stack'],
                node_id='champ_100',
                nodes=['"champ_100" [label="Gen 100\\nScore 16000", fillcolor="lightgreen"];'],
                edges=[],
                dna=dna0,
                lineage_total=50000.0,
                lineage_count=4,
                tier=target_tier,
                local_target_score=15000,
                seed=256087,
                absolute_best_dna=dna0,
                absolute_ceiling_score=19000,
                local_best_score=16000,
                doom_counter=42,
                rollback_count=0,
                lineage_age=100,
                islands=islands,
                island_wave_idx=7,
            )

            loaded = state_manager.load_or_initialize_state(
                lambda: generate_dna(bp, curr, target_tier, seed=256087),
                bp, curr, target_tier, seed=256087, return_dict=True
            )
            assert loaded['generation'] == 500
            assert loaded['absolute_ceiling_score'] == 19000
            assert loaded['island_wave_idx'] == 7
            assert isinstance(loaded['islands'], list) and len(loaded['islands']) == 4
            for idx, expected_isl in enumerate(islands):
                got = loaded['islands'][idx]
                assert got['role'] == expected_isl['role']
                assert got['local_target_score'] == expected_isl['local_target_score']
                assert got['dieoff_strikes'] == expected_isl['dieoff_strikes']
                assert np.array_equal(got['dna'], expected_isl['dna'])
    finally:
        state_manager.CHAMPIONS_DIR = orig_dir

    print("  PASS")


def test_lineage_dot_islands_and_sex_rendering():
    print("Running test_lineage_dot_islands_and_sex_rendering...")
    # Build a rich 4-island lineage containing legacy trunk, 4 island swimlanes,
    # asexual mutants, domain_block sex, wasteland_graft, wasteland repop, Vault peak, and Tournament.
    bp = OrganismBlueprint("species_org_v12.json", seed=256087)
    curr = Curriculum(blueprint=bp, seed=256087)
    dna0 = generate_dna(bp, curr, 3, seed=256087)

    dot_nodes = [
        '"t3_start_0" [label="Tier 3 Start\\nTarget 14000", fillcolor="lightblue"];',
        '"champ_489824" [label="Gen 489824\\nScore 15634", fillcolor="lightgreen"];',
        '"i0_seed_491637" [label="I0:ELITE Seed\\nGen 491637\\nTarget 15634", fillcolor="lightgreen"];',
        '"i1_seed_491637" [label="I1:BR_A Seed\\nGen 491637\\nTarget 15634", fillcolor="lightskyblue"];',
        '"i2_seed_491637" [label="I2:BR_B Seed\\nGen 491637\\nTarget 14070", fillcolor="khaki"];',
        '"i3_seed_491637" [label="I3:WASTE Seed\\nGen 491637", fillcolor="plum"];',
        '"champ_i0_491700" [shape=box, label="I0:ELITE (micro)\\nGen 491700\\nScore 16100", fillcolor="lightgreen"];',
        '"champ_i1_491750" [shape=hexagon, label="SEX [I1:BR_A]\\nI1 x I0 (domain_block)\\nGen 491750 | Score 16420", fillcolor="cyan", color="dodgerblue3", penwidth=1.8];',
        '"waste_i3_491800" [shape=hexagon, label="SEX [I3:WASTE]\\nI3 x I2 (domain_block)\\nGen 491800 | Score 14900", fillcolor="plum", color="dodgerblue3", penwidth=1.8];',
        '"champ_i0_491900" [shape=hexagon, label="PEAK GRAFT [I0:ELITE]\\nI0 x I3:WASTE\\nGen 491900 | Score 19850", fillcolor="aquamarine", peripheries=2, color="goldenrod", penwidth=2.5];',
        '"waste_repop_i3_492100" [shape=invhouse, label="Wasteland Repop\\nfrom I1:BR_A\\nGen 492100", fillcolor="orange", color="darkorange3", penwidth=1.8];',
        '"doom_495000" [shape=doubleoctagon, label="Cross-Island Tournament\\nWinner: I0:ELITE\\nGen 495000 | Target 18000", fillcolor="mediumpurple", fontcolor="white", color="indigo", penwidth=2.0];',
        '"doom_winner_i0_495000" [shape=box, label="I0:ELITE Winner\\nfrom I0:ELITE\\nGen 495000 | Target 18000", fillcolor="lightgreen", color="indigo", penwidth=2.0];',
        '"doom_reseed_i2_495000" [shape=hexagon, label="SEX Re-Seed [I2:BR_B]\\nI0:ELITE x I1:BR_A\\nGen 495000 | Target 15300", fillcolor="orange", color="dodgerblue3", penwidth=1.8];',
        '"champ_i0_495100" [shape=box, label="I0:ELITE (micro)\\nGen 495100\\nScore 20200", fillcolor="lightgreen"];',
    ]
    dot_edges = [
        '"t3_start_0" -> "champ_489824";',
        '"champ_489824" -> "i0_seed_491637" [label="seed", style=dashed, color="gray40", fontcolor="gray40"];',
        '"champ_489824" -> "i1_seed_491637" [label="seed", style=dashed, color="gray40", fontcolor="gray40"];',
        '"champ_489824" -> "i2_seed_491637" [label="seed", style=dashed, color="gray40", fontcolor="gray40"];',
        '"champ_489824" -> "i3_seed_491637" [label="seed", style=dashed, color="gray40", fontcolor="gray40"];',
        '"i0_seed_491637" -> "champ_i0_491700";',
        '"i1_seed_491637" -> "champ_i1_491750";',
        '"champ_i0_491700" -> "champ_i1_491750" [label="sex", style=dashed, color="dodgerblue3", fontcolor="dodgerblue3", penwidth=1.8, constraint=false];',
        '"i3_seed_491637" -> "waste_i3_491800";',
        '"i2_seed_491637" -> "waste_i3_491800" [label="sex", style=dashed, color="dodgerblue3", fontcolor="dodgerblue3", penwidth=1.8, constraint=false];',
        '"champ_i0_491700" -> "champ_i0_491900";',
        '"waste_i3_491800" -> "champ_i0_491900" [label="graft", style=dashed, color="darkmagenta", fontcolor="darkmagenta", penwidth=2.0, constraint=false];',
        '"waste_i3_491800" -> "waste_repop_i3_492100" [label="die-off", style=dotted, color="firebrick", fontcolor="firebrick"];',
        '"champ_i1_491750" -> "waste_repop_i3_492100" [label="repop", style=bold, color="darkorange3", fontcolor="darkorange3", penwidth=2.0, constraint=false];',
        '"champ_i0_491900" -> "doom_495000" [label="winner", style=bold, color="indigo", fontcolor="indigo", penwidth=2.2];',
        '"champ_i1_491750" -> "doom_495000" [label="compete", style=dashed, color="mediumpurple3", fontcolor="mediumpurple3", penwidth=1.2];',
        '"i2_seed_491637" -> "doom_495000" [label="compete", style=dashed, color="mediumpurple3", fontcolor="mediumpurple3", penwidth=1.2];',
        '"waste_repop_i3_492100" -> "doom_495000" [label="compete", style=dashed, color="mediumpurple3", fontcolor="mediumpurple3", penwidth=1.2];',
        '"doom_495000" -> "doom_winner_i0_495000" [label="winner -> I0", style=bold, color="indigo", fontcolor="indigo", penwidth=2.2];',
        '"doom_winner_i0_495000" -> "champ_i0_495100";',
        '"i2_seed_491637" -> "doom_reseed_i2_495000" [label="re-seed", style=dotted, color="firebrick", fontcolor="firebrick"];',
        '"doom_495000" -> "doom_reseed_i2_495000" [label="sex", style=dashed, color="dodgerblue3", fontcolor="dodgerblue3", penwidth=1.8];',
    ]

    islands = [
        {'id': 0, 'role': 'elite', 'dna': dna0, 'local_target_score': 18000, 'local_best_score': 20200, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'champ_i0_495100', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': []},
        {'id': 1, 'role': 'branch_a', 'dna': dna0, 'local_target_score': 16420, 'local_best_score': 16420, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'champ_i1_491750', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': []},
        {'id': 2, 'role': 'branch_b', 'dna': dna0, 'local_target_score': 15300, 'local_best_score': 15300, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'doom_reseed_i2_495000', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': []},
        {'id': 3, 'role': 'wasteland', 'dna': dna0, 'local_target_score': 12000, 'local_best_score': 14900, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'waste_repop_i3_492100', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': []},
    ]

    orig_dir = state_manager.CHAMPIONS_DIR
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            state_manager.CHAMPIONS_DIR = tmpdir
            state_manager.save_and_log_state(
                generation=495100, best_score=20200, stag_counter=0.0,
                ancestry=[], node_id='champ_i0_495100', nodes=dot_nodes, edges=dot_edges,
                dna=dna0, lineage_total=0.0, lineage_count=0, tier=3,
                local_target_score=18000, seed=256087,
                absolute_best_dna=dna0, absolute_ceiling_score=20200,
                local_best_score=20200, islands=islands, island_wave_idx=12,
            )
            dot_path = os.path.join(tmpdir, "tier_3_lineage.dot")
            with open(dot_path, "r") as f:
                dot_src = f.read()

            for expected_tok in (
                "newrank=true;",
                "subgraph cluster_legend",
                "subgraph cluster_island_0",
                "subgraph cluster_island_1",
                "subgraph cluster_island_2",
                "subgraph cluster_island_3",
                "subgraph cluster_e1_island_0",
                "subgraph cluster_e1_island_2",
                'Island 0: ELITE (25L MF Polisher)',
                'Island 1: NEUTRAL DRIFT (12L NI Walk)',
                'Island 2: HILL CLIMBER (21L MF Climber)',
                'Island 3: RADIOACTIVE WASTELAND (12L Mutator)',
                'shape=hexagon',
                'label="sex"',
                'label="graft"',
                'label="repop"',
                'label="compete"',
                'label="winner -> I0"',
                'peripheries=2',
                'shape=doubleoctagon',
            ):
                assert expected_tok in dot_src, f"Missing expected DOT token: {expected_tok}"

            dot_bin = shutil.which("dot")
            if dot_bin is not None:
                svg_path = os.path.join(tmpdir, "tier_3_lineage.svg")
                proc = subprocess.run([dot_bin, "-Tsvg", dot_path, "-o", svg_path], capture_output=True, text=True)
                assert proc.returncode == 0, f"Graphviz dot failed: {proc.stderr}"
                assert proc.stderr.strip() == "", f"Graphviz dot emitted warnings: {proc.stderr}"
                assert os.path.getsize(svg_path) > 1000

                # Verify strict top-to-bottom chronological Y ordering via dot -Tplain (higher y = higher on page)
                plain = subprocess.run([dot_bin, "-Tplain", dot_path], capture_output=True, text=True, check=True).stdout
                y_pos = {}
                for pline in plain.splitlines():
                    parts = pline.split()
                    if len(parts) >= 4 and parts[0] == "node":
                        y_pos[parts[1].strip('"')] = float(parts[3])
                # All competitors sit strictly ABOVE the tournament
                for comp in ("champ_i0_491900", "champ_i1_491750", "i2_seed_491637", "waste_repop_i3_492100"):
                    assert y_pos[comp] > y_pos["doom_495000"], (
                        f"Competitor {comp} (y={y_pos[comp]}) not above tournament (y={y_pos['doom_495000']})!"
                    )
                # Tournament sits strictly ABOVE winner anchor, branch re-seed, and post-tournament children
                for post in ("doom_winner_i0_495000", "doom_reseed_i2_495000", "champ_i0_495100"):
                    assert y_pos["doom_495000"] > y_pos[post], (
                        f"Tournament (y={y_pos['doom_495000']}) not above post-tournament node {post} (y={y_pos[post]})!"
                    )
                assert y_pos["doom_winner_i0_495000"] > y_pos["champ_i0_495100"]
                # Monotonic execution order across generations
                assert y_pos["i0_seed_491637"] > y_pos["champ_i0_491700"] > y_pos["champ_i1_491750"] > y_pos["waste_i3_491800"] > y_pos["champ_i0_491900"] > y_pos["waste_repop_i3_492100"]
                print(f"  Graphviz dot -Tsvg & -Tplain chronological Y-ordering validated ({os.path.getsize(svg_path)} bytes SVG, 0 warnings)")

                # Tall-tree regression check: ~350 chronological generations across 4 islands
                # with long-span constraint=false sex, graft, and backward rollback edges.
                tall_nodes = [
                    '"t5_start_0" [label="Tier 5 Start\\nTarget 8650", fillcolor="lightblue"];',
                    '"i0_seed_1" [label="I0:ELITE Seed\\nGen 1", fillcolor="lightgreen"];',
                    '"i1_seed_1" [label="I1:BR_A Seed\\nGen 1", fillcolor="lightskyblue"];',
                    '"i2_seed_1" [label="I2:BR_B Seed\\nGen 1", fillcolor="khaki"];',
                    '"i3_seed_1" [label="I3:WASTE Seed\\nGen 1", fillcolor="plum"];',
                ]
                tall_edges = [
                    '"t5_start_0" -> "i0_seed_1";',
                    '"t5_start_0" -> "i1_seed_1";',
                    '"t5_start_0" -> "i2_seed_1";',
                    '"t5_start_0" -> "i3_seed_1";',
                ]
                prev_ids = ["i0_seed_1", "i1_seed_1", "i2_seed_1", "i3_seed_1"]
                anchor_i1 = "i1_seed_1"
                anchor_i3 = "i3_seed_1"
                for step_idx in range(1, 351):
                    gen = step_idx * 28 + 1
                    isl = step_idx % 4
                    if isl == 3:
                        nid = f"waste_i3_{gen}"
                        tall_nodes.append(f'"{nid}" [shape=box, label="I3:WASTE\\nGen {gen}", fillcolor="plum"];')
                        tall_edges.append(f'"{prev_ids[3]}" -> "{nid}";')
                        prev_ids[3] = nid
                        if step_idx % 40 == 3:
                            anchor_i3 = nid
                    else:
                        nid = f"champ_i{isl}_{gen}"
                        tall_nodes.append(f'"{nid}" [shape=box, label="I{isl}\\nGen {gen}", fillcolor="lightgreen"];')
                        tall_edges.append(f'"{prev_ids[isl]}" -> "{nid}";')
                        if step_idx % 3 == 0:
                            tall_edges.append(
                                f'"{anchor_i1}" -> "{nid}" [label="sex", style=dashed, color="dodgerblue3", fontcolor="dodgerblue3", penwidth=1.8, constraint=false];'
                            )
                        elif step_idx % 5 == 0:
                            tall_edges.append(
                                f'"{anchor_i3}" -> "{nid}" [label="graft", style=dashed, color="darkmagenta", fontcolor="darkmagenta", penwidth=2.0, constraint=false];'
                            )
                        prev_ids[isl] = nid
                        if isl == 1 and step_idx == 25:
                            anchor_i1 = nid
                # Long-span backward rollback edge
                rb_gen = 351 * 28 + 1
                rb_nid = f"stag_i1_{rb_gen}"
                tall_nodes.append(f'"{rb_nid}" [shape=box, label="Rollback\\nGen {rb_gen}", fillcolor="lightcoral"];')
                tall_edges.append(f'"{prev_ids[1]}" -> "{rb_nid}";')
                tall_edges.append(
                    f'"{rb_nid}" -> "{anchor_i1}" [label="rollback", style=dotted, color="firebrick", fontcolor="firebrick", constraint=false];'
                )
                tall_dot_path = os.path.join(tmpdir, "tier_5_tall_regression.dot")
                tall_svg_path = os.path.join(tmpdir, "tier_5_tall_regression.svg")
                state_manager._write_lineage_dot(tall_dot_path, tall_nodes, tall_edges, islands=islands)
                tall_proc = subprocess.run([dot_bin, "-Tsvg", tall_dot_path, "-o", tall_svg_path], capture_output=True, text=True)
                assert tall_proc.returncode == 0, f"Tall-tree Graphviz dot failed (rc={tall_proc.returncode}): {tall_proc.stderr}"
                assert tall_proc.stderr.strip() == "", f"Tall-tree Graphviz dot emitted warnings: {tall_proc.stderr}"
                assert os.path.getsize(tall_svg_path) > 1000
                print(f"  Tall-tree Graphviz regression check passed ({os.path.getsize(tall_svg_path)} bytes SVG, 0 warnings)")
    finally:
        state_manager.CHAMPIONS_DIR = orig_dir

    print("  PASS")


def test_tournament_dethrones_stale_high_ceiling_vault():
    print("Running test_tournament_dethrones_stale_high_ceiling_vault...")
    # Stale Vault holds inflated 15-life peak ceiling=20586, but its real 50-life score is 12400.
    # I2:BR_B beats it head-to-head on the 50-life tournament at 14100 (< 20586, > 12400).
    # Verify BOTH engine state AND tier_3_best.npz on disk are replaced with I2:BR_B at 14100!
    bp = OrganismBlueprint("species_org_v12.json", seed=256087)
    curr = Curriculum(blueprint=bp, seed=256087)
    target_tier = 3

    vault_dna = generate_dna(bp, curr, target_tier, seed=256087)
    i2_dna = mutate_dna(vault_dna, bp, curr, target_tier, scale="macro")
    i0_dna = mutate_dna(vault_dna, bp, curr, target_tier, scale="micro")
    i1_dna = mutate_dna(vault_dna, bp, curr, target_tier, scale="standard")
    i3_dna = mutate_dna(vault_dna, bp, curr, target_tier, scale="wasteland")

    # Tag slot 0 of physio or compare via identity lookup
    def score_dna(dna):
        if np.array_equal(dna, i2_dna):
            return 14100
        if np.array_equal(dna, vault_dna):
            return 12400
        if np.array_equal(dna, i0_dna):
            return 12000
        if np.array_equal(dna, i1_dna):
            return 11500
        if np.array_equal(dna, i3_dna):
            return 11000
        return 5000

    orig_dir = state_manager.CHAMPIONS_DIR
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            state_manager.CHAMPIONS_DIR = tmpdir
            # Seed disk .npz with inflated stale Vault peak=20586
            islands = [
                {'id': 0, 'role': 'elite', 'dna': i0_dna, 'local_target_score': 15000, 'local_best_score': 15000, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'champ_i0_100', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(i0_dna.copy(), 'champ_i0_100', 0.0, 15000, 15000, 0)]},
                {'id': 1, 'role': 'branch_a', 'dna': i1_dna, 'local_target_score': 14500, 'local_best_score': 14500, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'champ_i1_100', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(i1_dna.copy(), 'champ_i1_100', 0.0, 14500, 14500, 0)]},
                {'id': 2, 'role': 'branch_b', 'dna': i2_dna, 'local_target_score': 14000, 'local_best_score': 14000, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'champ_i2_100', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(i2_dna.copy(), 'champ_i2_100', 0.0, 14000, 14000, 0)]},
                {'id': 3, 'role': 'wasteland', 'dna': i3_dna, 'local_target_score': 11000, 'local_best_score': 11000, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'waste_i3_100', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': []},
            ]
            state_manager.save_and_log_state(
                generation=500, best_score=15000, stag_counter=0.0,
                ancestry=islands[0]['ancestry_stack'], node_id='champ_i0_100',
                nodes=['"champ_i0_100" [label="Gen 100\\nScore 15000", fillcolor="lightgreen"];'],
                edges=[], dna=i0_dna, lineage_total=0.0, lineage_count=0, tier=target_tier,
                local_target_score=15000, seed=256087,
                absolute_best_dna=vault_dna, absolute_ceiling_score=20586,
                local_best_score=15000, doom_counter=99, rollback_count=0, lineage_age=0,
                islands=islands, island_wave_idx=0,
            )

            def load_fn():
                return state_manager.load_or_initialize_state(
                    lambda: generate_dna(bp, curr, target_tier, seed=256087),
                    bp, curr, target_tier, seed=256087, return_dict=True
                )

            def save_fn(payload):
                state_manager.save_and_log_state(
                    payload['generation'], payload['local_target_score'], payload['local_stagnation_counter'],
                    payload['ancestry_stack'], payload['current_node_id'], payload['dot_nodes'],
                    payload['dot_edges'], payload['best_dna'], payload['lineage_total'],
                    payload['lineage_count'], target_tier,
                    seed=256087,
                    absolute_best_dna=payload.get('absolute_best_dna'),
                    absolute_ceiling_score=payload.get('absolute_ceiling_score'),
                    local_best_score=payload.get('local_best_score'),
                    doom_counter=payload.get('doom_counter', 0),
                    rollback_count=payload.get('rollback_count', 0),
                    lineage_age=payload.get('lineage_age', 0),
                    islands=payload.get('islands'),
                    island_wave_idx=payload.get('island_wave_idx', 0),
                    force_vault_overwrite=payload.get('force_vault_overwrite', False),
                )
                if payload['islands'][0]['node_id'].startswith('doom_'):
                    raise _StopTest()

            engine = UniversalEvolutionEngine(
                evaluate_fn=lambda d, life_seeds=None: score_dna(d),
                mutate_fn=lambda d, scale="standard": np.zeros_like(d),
                load_state_fn=load_fn,
                save_state_fn=save_fn,
                population_size=4,
                fitness_baseline=200,
                base_patience=500,
                max_doom_patience=100,
                confirm_evaluate_fn=lambda d, life_seeds=None: score_dna(d),
                calibrate_initial_hurdle=False,
                crossover_fn=lambda a, b, mode="domain_block": np.zeros_like(a),
                num_islands=4,
                tournament_lives=50,
            )
            try:
                engine.run()
            except _StopTest:
                pass

            # Verify .npz on disk AND reloaded state both hold I2:BR_B and non-collapsing ceiling (int(round(20586 * 0.97)) == 19968)
            reloaded = load_fn()
            assert reloaded['absolute_ceiling_score'] == 19968, (
                f"Expected non-collapsing Vault ceiling 19968 (0.97 * 20586), got {reloaded['absolute_ceiling_score']}"
            )
            assert np.array_equal(reloaded['absolute_best_dna'], i2_dna), (
                "Reloaded tier_3_best.npz did NOT contain Tournament winner I2:BR_B DNA!"
            )
    finally:
        state_manager.CHAMPIONS_DIR = orig_dir

    print("  Stale 20586 Vault dethroned on disk & in state by 50-life winner I2:BR_B (ceiling 20586 -> 19968, H2H 14100 vs 12400)")
    print("  PASS")


def test_50_life_vault_replacement_confirmation():
    print("Running test_50_life_vault_replacement_confirmation...")
    # Case 1: Child rolls 18000 on 5-life & 15-life (> ceiling 14100), but on the 50-life Vault
    # panel scores 12400 vs Vault 13800 -> MUST reject Vault overwrite while allowing normal local promotion!
    vault_dna = np.array([13800.0, 0.0], dtype=np.float64)
    fluke_dna = np.array([18000.0, 1.0], dtype=np.float64)
    real_dna = np.array([15200.0, 2.0], dtype=np.float64)

    def _make_state():
        st = _make_legacy_state(vault_dna, target=14000, ceiling=14100)
        st['islands'] = [
            {'id': 0, 'role': 'elite', 'dna': vault_dna.copy(), 'local_target_score': 14000, 'local_best_score': 14000, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'elite_0', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(vault_dna.copy(), 'elite_0', 0.0, 14000, 14000, 0)]},
            {'id': 1, 'role': 'branch_a', 'dna': vault_dna.copy(), 'local_target_score': 14000, 'local_best_score': 14000, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'br_a_0', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(vault_dna.copy(), 'br_a_0', 0.0, 14000, 14000, 0)]},
            {'id': 2, 'role': 'branch_b', 'dna': vault_dna.copy(), 'local_target_score': 14000, 'local_best_score': 14000, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'br_b_0', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(vault_dna.copy(), 'br_b_0', 0.0, 14000, 14000, 0)]},
            {'id': 3, 'role': 'wasteland', 'dna': vault_dna.copy(), 'local_target_score': 10000, 'local_best_score': 10000, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'waste_0', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': []},
        ]
        st['island_wave_idx'] = 0
        return st

    seen_lens_1 = []
    saved_1 = []

    def confirm_fluke(dna, life_seeds=None):
        if life_seeds is not None:
            seen_lens_1.append(len(life_seeds))
            if len(life_seeds) == 50:
                return 12400 if dna[1] == 1.0 else 13800
        return int(dna[0])

    def save_1(payload):
        saved_1.append(payload)
        raise _StopTest()

    eng1 = UniversalEvolutionEngine(
        evaluate_fn=lambda d, life_seeds=None: int(d[0]),
        mutate_fn=lambda d, scale="standard": fluke_dna.copy(),
        load_state_fn=_make_state,
        save_state_fn=save_1,
        population_size=4,
        fitness_baseline=200,
        base_patience=500,
        max_doom_patience=50000,
        confirm_evaluate_fn=confirm_fluke,
        calibrate_initial_hurdle=False,
        crossover_fn=lambda a, b, mode="domain_block": fluke_dna.copy(),
        num_islands=4,
        vault_confirm_lives=50,
    )
    try:
        eng1.run()
    except _StopTest:
        pass

    assert 15 in seen_lens_1 and 50 in seen_lens_1, f"Expected both 15-life and 50-life confirm panels: {seen_lens_1}"
    assert saved_1[-1]['absolute_ceiling_score'] == 14100, "Fluke overwrote Vault ceiling!"
    assert np.array_equal(saved_1[-1]['absolute_best_dna'], vault_dna), "Fluke overwrote Vault DNA!"
    assert np.array_equal(saved_1[-1]['islands'][0]['dna'], fluke_dna), "Local promotion should still succeed on 15-life pass"

    # Case 2: Genuine champion rolls 18000 on 5-life & 15-life, and 15200 vs Vault 13800 on 50-life panel
    # -> MUST replace Vault AND record its verified 50-life score (15200), NOT inflated 15-life 18000!
    seen_lens_2 = []
    saved_2 = []

    def confirm_real(dna, life_seeds=None):
        if life_seeds is not None:
            seen_lens_2.append(len(life_seeds))
            if len(life_seeds) == 50:
                return 15200 if dna[1] == 2.0 else 13800
            return 18000 if dna[1] == 2.0 else 13800
        return int(dna[0])

    def save_2(payload):
        saved_2.append(payload)
        raise _StopTest()

    eng2 = UniversalEvolutionEngine(
        evaluate_fn=lambda d, life_seeds=None: 18000 if d[1] == 2.0 else 13800,
        mutate_fn=lambda d, scale="standard": real_dna.copy(),
        load_state_fn=_make_state,
        save_state_fn=save_2,
        population_size=4,
        fitness_baseline=200,
        base_patience=500,
        max_doom_patience=50000,
        confirm_evaluate_fn=confirm_real,
        calibrate_initial_hurdle=False,
        crossover_fn=lambda a, b, mode="domain_block": real_dna.copy(),
        num_islands=4,
        vault_confirm_lives=50,
    )
    try:
        eng2.run()
    except _StopTest:
        pass

    assert 15 in seen_lens_2 and 50 in seen_lens_2, f"Expected both 15-life and 50-life confirm panels: {seen_lens_2}"
    assert saved_2[-1]['absolute_ceiling_score'] == 15200, (
        f"Expected Vault ceiling set to 50-life verified 15200, got {saved_2[-1]['absolute_ceiling_score']}"
    )
    assert np.array_equal(saved_2[-1]['absolute_best_dna'], real_dna), "Real 50-life winner did not replace Vault DNA!"
    print("  2-stage 15-life -> 50-life Vault confirmation verified (fluke rejected, real winner recorded at 50-life score)")
    print("  PASS")


def test_vault_takeover_below_local_target_promotes_and_logs_50l_dot():
    print("Running test_vault_takeover_below_local_target_promotes_and_logs_50l_dot...")
    # Bug fix verification: Core island child beats inflated/old Vault (15L=15050 > old ceiling 14800,
    # 50L=16616) while local_target_score is still higher (15200).
    # Must STILL promote into I0, emit a golden PEAK DOT node displaying 50-life score 16616,
    # and preserve local_target_score without stepping backward!
    bp = OrganismBlueprint("species_org_v12.json", seed=256087)
    curr = Curriculum(blueprint=bp, seed=256087)
    target_tier = 4

    parent_dna = generate_dna(bp, curr, target_tier, seed=256087)
    vault_dna = mutate_dna(parent_dna, bp, curr, target_tier, scale="standard")
    champ_dna = mutate_dna(parent_dna, bp, curr, target_tier, scale="micro")

    def eval_fn(dna, life_seeds=None):
        n_l = len(life_seeds) if life_seeds is not None else 5
        if np.array_equal(dna, champ_dna):
            return 16616 if n_l >= 40 else 15050
        if np.array_equal(dna, vault_dna):
            return 14500 if n_l >= 40 else 14400
        return 14200

    orig_dir = state_manager.CHAMPIONS_DIR
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            state_manager.CHAMPIONS_DIR = tmpdir
            islands = [
                {'id': 0, 'role': 'elite', 'dna': parent_dna.copy(), 'local_target_score': 17000, 'local_best_score': 17000, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'champ_i0_100', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(parent_dna.copy(), 'champ_i0_100', 0.0, 17000, 17000, 0)]},
                {'id': 1, 'role': 'branch_a', 'dna': parent_dna.copy(), 'local_target_score': 15000, 'local_best_score': 15000, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'champ_i1_100', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(parent_dna.copy(), 'champ_i1_100', 0.0, 15000, 15000, 0)]},
                {'id': 2, 'role': 'branch_b', 'dna': parent_dna.copy(), 'local_target_score': 14800, 'local_best_score': 14800, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'champ_i2_100', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(parent_dna.copy(), 'champ_i2_100', 0.0, 14800, 14800, 0)]},
                {'id': 3, 'role': 'wasteland', 'dna': parent_dna.copy(), 'local_target_score': 11000, 'local_best_score': 11000, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'waste_i3_100', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': []},
            ]
            state_manager.save_and_log_state(
                generation=500, best_score=17000, stag_counter=0.0,
                ancestry=islands[0]['ancestry_stack'], node_id='champ_i0_100',
                nodes=['"champ_i0_100" [label="Gen 100\\nScore 17000", fillcolor="lightgreen"];'],
                edges=[], dna=parent_dna, lineage_total=0.0, lineage_count=0, tier=target_tier,
                local_target_score=17000, seed=256087,
                absolute_best_dna=vault_dna, absolute_ceiling_score=14800,
                local_best_score=17000, doom_counter=0, rollback_count=0, lineage_age=0,
                islands=islands, island_wave_idx=0,
            )

            def load_fn():
                return state_manager.load_or_initialize_state(
                    lambda: generate_dna(bp, curr, target_tier, seed=256087),
                    bp, curr, target_tier, seed=256087, return_dict=True
                )

            def save_fn(payload):
                state_manager.save_and_log_state(
                    payload['generation'], payload['local_target_score'], payload['local_stagnation_counter'],
                    payload['ancestry_stack'], payload['current_node_id'], payload['dot_nodes'],
                    payload['dot_edges'], payload['best_dna'], payload['lineage_total'],
                    payload['lineage_count'], target_tier,
                    seed=256087,
                    absolute_best_dna=payload.get('absolute_best_dna'),
                    absolute_ceiling_score=payload.get('absolute_ceiling_score'),
                    local_best_score=payload.get('local_best_score'),
                    doom_counter=payload.get('doom_counter', 0),
                    rollback_count=payload.get('rollback_count', 0),
                    lineage_age=payload.get('lineage_age', 0),
                    islands=payload.get('islands'),
                    island_wave_idx=payload.get('island_wave_idx', 0),
                    force_vault_overwrite=payload.get('force_vault_overwrite', False),
                )
                raise _StopTest()

            eng = UniversalEvolutionEngine(
                evaluate_fn=eval_fn,
                mutate_fn=lambda d, scale="micro": champ_dna.copy(),
                load_state_fn=load_fn,
                save_state_fn=save_fn,
                population_size=4,
                fitness_baseline=200,
                base_patience=500,
                max_doom_patience=50000,
                confirm_evaluate_fn=eval_fn,
                calibrate_initial_hurdle=False,
                crossover_fn=lambda a, b, mode="domain_block": champ_dna.copy(),
                num_islands=4,
                vault_confirm_lives=50,
            )
            try:
                eng.run()
            except _StopTest:
                pass

            reloaded = load_fn()
            assert reloaded['absolute_ceiling_score'] == 16616
            assert np.array_equal(reloaded['islands'][0]['dna'], champ_dna), "Vault takeover child must promote into I0!"
            assert reloaded['islands'][0]['node_id'] == 'champ_i0_500'
            assert reloaded['islands'][0]['local_target_score'] == 17000, "Vault takeover below local_target must NOT step local_target downward!"
            assert reloaded['islands'][0]['local_best_score'] == 17000
            dot_src = open(os.path.join(tmpdir, f"tier_{target_tier}_lineage.dot")).read()
            assert "champ_i0_500" in dot_src and "Score 16616" in dot_src, "PEAK DOT node must exist and show verified 50-life score 16616!"
            assert "Score 15050" not in dot_src, "DOT node must not display raw 15-life score 15050 when 50-life panel verified 16616!"
            dot_bin = shutil.which("dot")
            if dot_bin is not None:
                proc = subprocess.run([dot_bin, "-Tsvg", os.path.join(tmpdir, f"tier_{target_tier}_lineage.dot")], capture_output=True, text=True)
                assert proc.returncode == 0 and proc.stderr.strip() == "", f"Graphviz dot warning/failure: {proc.stderr}"
    finally:
        state_manager.CHAMPIONS_DIR = orig_dir

    print("  Vault takeover below local_target promoted into I0 and logged 50-life PEAK DOT node (16616)")
    print("  PASS")


def test_tournament_vault_win_reanchors_stale_ceiling_and_stage2_crn_dethrones():
    print("Running test_tournament_vault_win_reanchors_stale_ceiling_and_stage2_crn_dethrones...")
    bp = OrganismBlueprint("species_org_v12.json", seed=256087)
    curr = Curriculum(blueprint=bp, seed=256087)
    target_tier = 4

    vault_dna = generate_dna(bp, curr, target_tier, seed=256087)
    other_dna = mutate_dna(vault_dna, bp, curr, target_tier, scale="micro")
    cand_dna = mutate_dna(vault_dna, bp, curr, target_tier, scale="macro")

    # Part A: Vault wins a 50-life Tournament at 14000 when old ceiling was inflated at 16600 -> re-anchor to 15300!
    def tourney_eval(dna, life_seeds=None):
        return 14000 if np.array_equal(dna, vault_dna) else 13500

    orig_dir = state_manager.CHAMPIONS_DIR
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            state_manager.CHAMPIONS_DIR = tmpdir
            islands = [
                {'id': 0, 'role': 'elite', 'dna': other_dna.copy(), 'local_target_score': 15200, 'local_best_score': 15200, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'champ_i0_100', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(other_dna.copy(), 'champ_i0_100', 0.0, 15200, 15200, 0)]},
                {'id': 1, 'role': 'branch_a', 'dna': other_dna.copy(), 'local_target_score': 15000, 'local_best_score': 15000, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'champ_i1_100', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(other_dna.copy(), 'champ_i1_100', 0.0, 15000, 15000, 0)]},
                {'id': 2, 'role': 'branch_b', 'dna': other_dna.copy(), 'local_target_score': 14800, 'local_best_score': 14800, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'champ_i2_100', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(other_dna.copy(), 'champ_i2_100', 0.0, 14800, 14800, 0)]},
                {'id': 3, 'role': 'wasteland', 'dna': other_dna.copy(), 'local_target_score': 11000, 'local_best_score': 11000, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'waste_i3_100', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': []},
            ]
            state_manager.save_and_log_state(
                generation=500, best_score=15200, stag_counter=0.0,
                ancestry=islands[0]['ancestry_stack'], node_id='champ_i0_100',
                nodes=['"champ_i0_100" [label="Gen 100\\nScore 15200", fillcolor="lightgreen"];'],
                edges=[], dna=other_dna, lineage_total=0.0, lineage_count=0, tier=target_tier,
                local_target_score=15200, seed=256087,
                absolute_best_dna=vault_dna, absolute_ceiling_score=16600,
                local_best_score=15200, doom_counter=99, rollback_count=0, lineage_age=0,
                islands=islands, island_wave_idx=0,
            )

            def load_fn():
                return state_manager.load_or_initialize_state(
                    lambda: generate_dna(bp, curr, target_tier, seed=256087),
                    bp, curr, target_tier, seed=256087, return_dict=True
                )

            def save_fn(payload):
                state_manager.save_and_log_state(
                    payload['generation'], payload['local_target_score'], payload['local_stagnation_counter'],
                    payload['ancestry_stack'], payload['current_node_id'], payload['dot_nodes'],
                    payload['dot_edges'], payload['best_dna'], payload['lineage_total'],
                    payload['lineage_count'], target_tier,
                    seed=256087,
                    absolute_best_dna=payload.get('absolute_best_dna'),
                    absolute_ceiling_score=payload.get('absolute_ceiling_score'),
                    local_best_score=payload.get('local_best_score'),
                    doom_counter=payload.get('doom_counter', 0),
                    rollback_count=payload.get('rollback_count', 0),
                    lineage_age=payload.get('lineage_age', 0),
                    islands=payload.get('islands'),
                    island_wave_idx=payload.get('island_wave_idx', 0),
                    force_vault_overwrite=payload.get('force_vault_overwrite', False),
                )
                if payload['islands'][0]['node_id'].startswith('doom_'):
                    raise _StopTest()

            eng = UniversalEvolutionEngine(
                evaluate_fn=tourney_eval,
                mutate_fn=lambda d, scale="micro": other_dna.copy(),
                load_state_fn=load_fn,
                save_state_fn=save_fn,
                population_size=4,
                fitness_baseline=200,
                base_patience=500,
                max_doom_patience=100,
                confirm_evaluate_fn=tourney_eval,
                calibrate_initial_hurdle=False,
                crossover_fn=lambda a, b, mode="domain_block": other_dna.copy(),
                num_islands=4,
                tournament_lives=50,
            )
            try:
                eng.run()
            except _StopTest:
                pass

            reloaded = load_fn()
            assert reloaded['absolute_ceiling_score'] == 16102, (
                f"Expected Vault win to clamp ceiling 16600 -> 16102 (0.97 * 16600), got {reloaded['absolute_ceiling_score']}"
            )
            with np.load(os.path.join(tmpdir, f"tier_{target_tier}_best.npz")) as d:
                assert int(d['time']) == 16102, f".npz time should re-anchor to 16102, got {int(d['time'])}"

            # Part B: Now Stage 2 child rolls 16300 on 5L/15L (>16102) and wins 50L head-to-head by +6.9% (15000 vs Vault 14030),
            # which is below 16102 -> must STILL dethrone inflated Vault on disk and in state!
            def stage2_eval(dna, life_seeds=None):
                n_l = len(life_seeds) if life_seeds is not None else 5
                if np.array_equal(dna, cand_dna):
                    return 15000 if n_l >= 40 else 16300
                if np.array_equal(dna, vault_dna):
                    return 14030 if n_l >= 40 else 14200
                return 14100

            saved_b = []

            def save_b(payload):
                saved_b.append(payload)
                state_manager.save_and_log_state(
                    payload['generation'], payload['local_target_score'], payload['local_stagnation_counter'],
                    payload['ancestry_stack'], payload['current_node_id'], payload['dot_nodes'],
                    payload['dot_edges'], payload['best_dna'], payload['lineage_total'],
                    payload['lineage_count'], target_tier,
                    seed=256087,
                    absolute_best_dna=payload.get('absolute_best_dna'),
                    absolute_ceiling_score=payload.get('absolute_ceiling_score'),
                    local_best_score=payload.get('local_best_score'),
                    doom_counter=payload.get('doom_counter', 0),
                    rollback_count=payload.get('rollback_count', 0),
                    lineage_age=payload.get('lineage_age', 0),
                    islands=payload.get('islands'),
                    island_wave_idx=payload.get('island_wave_idx', 0),
                    force_vault_overwrite=payload.get('force_vault_overwrite', False),
                    dethrone_streak=payload.get('dethrone_streak', 0),
                    last_benchmark_gen=payload.get('last_benchmark_gen', 0),
                )
                raise _StopTest()

            eng_b = UniversalEvolutionEngine(
                evaluate_fn=stage2_eval,
                mutate_fn=lambda d, scale="micro": cand_dna.copy(),
                load_state_fn=load_fn,
                save_state_fn=save_b,
                population_size=4,
                fitness_baseline=200,
                base_patience=500,
                max_doom_patience=50000,
                confirm_evaluate_fn=stage2_eval,
                calibrate_initial_hurdle=False,
                crossover_fn=lambda a, b, mode="domain_block": cand_dna.copy(),
                num_islands=4,
                vault_confirm_lives=50,
                allow_mid_era_dethrone=True,
            )
            try:
                eng_b.run()
            except _StopTest:
                pass

            reloaded_b = load_fn()
            assert reloaded_b['absolute_ceiling_score'] == 16102, (
                f"Expected DETHRONE to keep absolute_ceiling_score intact at 16102, got {reloaded_b['absolute_ceiling_score']}"
            )
            assert np.array_equal(reloaded_b['absolute_best_dna'], cand_dna), "DETHRONE must replace Vault DNA on disk!"
            assert reloaded_b['dethrone_streak'] == 1, f"Expected dethrone_streak=1, got {reloaded_b['dethrone_streak']}"
            assert reloaded_b['doom_counter'] > 0, "DETHRONE must NOT reset doom_counter to 0!"
            dot_src_b = open(os.path.join(tmpdir, f"tier_{target_tier}_lineage.dot")).read()
            assert "DETHRONE " in dot_src_b and 'color="slategray"' in dot_src_b, "Expected slate DETHRONE DOT node!"
            assert "PEAK " not in dot_src_b, "DETHRONE below ceiling must NOT emit a gold PEAK label!"
            dot_bin = shutil.which("dot")
            if dot_bin is not None:
                proc = subprocess.run([dot_bin, "-Tsvg", os.path.join(tmpdir, f"tier_{target_tier}_lineage.dot")], capture_output=True, text=True)
                assert proc.returncode == 0 and proc.stderr.strip() == "", f"Graphviz dot warning/failure: {proc.stderr}"
    finally:
        state_manager.CHAMPIONS_DIR = orig_dir

    print("  Tournament Vault win re-anchored stale ceiling & Stage 2 +6.9% CRN winner DETHRONED Vault without collapsing ceiling")
    print("  PASS")


def test_dethrone_escalating_margin_and_streak_reset():
    print("Running test_dethrone_escalating_margin_and_streak_reset...")
    # Verify escalating +4% -> +6% -> +8% head-to-head dethrone bar across Core & Wasteland,
    # non-reset of doom_counter, preservation of absolute_ceiling_score, slate DETHRONE vs gold PEAK DOT nodes,
    # state persistence of dethrone_streak, and reset on both true upward PEAK and Doomsday Tournament.
    bp = OrganismBlueprint("species_org_v12.json", seed=256087)
    curr = Curriculum(blueprint=bp, seed=256087)
    target_tier = 4

    dna_base = generate_dna(bp, curr, target_tier, seed=256087)
    dna_c1 = mutate_dna(dna_base, bp, curr, target_tier, scale="micro")     # +4.3% (clears 4% bar at streak=0)
    dna_c2 = mutate_dna(dna_base, bp, curr, target_tier, scale="standard")  # +5.0% (fails 6% bar at streak=1)
    dna_w1 = mutate_dna(dna_base, bp, curr, target_tier, scale="wasteland") # +6.4% (clears 6% bar at streak=1 on Wasteland)
    dna_c3 = mutate_dna(dna_base, bp, curr, target_tier, scale="macro")     # +7.1% (fails 8% bar at streak=2)
    dna_pk = mutate_dna(dna_base, bp, curr, target_tier, scale="micro")     # 16200 (> ceiling 15500 -> true PEAK!)

    orig_dir = state_manager.CHAMPIONS_DIR
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            state_manager.CHAMPIONS_DIR = tmpdir

            def _seed_state(vault_dna, ceiling, streak, doom, wave_idx, gen=1000):
                islands = [
                    {'id': 0, 'role': 'elite', 'dna': dna_base.copy(), 'local_target_score': 15200, 'local_best_score': 15200, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'champ_i0_100', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(dna_base.copy(), 'champ_i0_100', 0.0, 15200, 15200, 0)]},
                    {'id': 1, 'role': 'branch_a', 'dna': dna_base.copy(), 'local_target_score': 14800, 'local_best_score': 14800, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'champ_i1_100', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(dna_base.copy(), 'champ_i1_100', 0.0, 14800, 14800, 0)]},
                    {'id': 2, 'role': 'branch_b', 'dna': dna_base.copy(), 'local_target_score': 14600, 'local_best_score': 14600, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'champ_i2_100', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(dna_base.copy(), 'champ_i2_100', 0.0, 14600, 14600, 0)]},
                    {'id': 3, 'role': 'wasteland', 'dna': dna_base.copy(), 'local_target_score': 11000, 'local_best_score': 11000, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'waste_i3_100', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': []},
                ]
                state_manager.save_and_log_state(
                    generation=gen, best_score=15200, stag_counter=0.0,
                    ancestry=islands[0]['ancestry_stack'], node_id='champ_i0_100',
                    nodes=[
                        '"champ_i0_100" [label="I0:ELITE (micro)\\nGen 100\\nScore 15200", fillcolor="lightgreen"];',
                        '"waste_i3_100" [label="I3:WASTE (waste)\\nGen 100\\nScore 11000", fillcolor="plum"];',
                    ],
                    edges=[], dna=dna_base, lineage_total=0.0, lineage_count=0, tier=target_tier,
                    local_target_score=15200, seed=256087,
                    absolute_best_dna=vault_dna, absolute_ceiling_score=ceiling,
                    local_best_score=15200, doom_counter=doom, rollback_count=0, lineage_age=0,
                    islands=islands, island_wave_idx=wave_idx,
                    force_vault_overwrite=True, dethrone_streak=streak, last_benchmark_gen=gen,
                )

            def load_fn():
                return state_manager.load_or_initialize_state(
                    lambda: generate_dna(bp, curr, target_tier, seed=256087),
                    bp, curr, target_tier, seed=256087, return_dict=True
                )

            def _run_one_wave(cand_dna, cand_50_score, vault_50_score=14000, max_doom=50000, stop_on_tourney=False):
                saved_payloads = []

                def eval_w(dna, life_seeds=None):
                    n_l = len(life_seeds) if life_seeds is not None else 5
                    if np.array_equal(dna, cand_dna):
                        return cand_50_score if n_l >= 40 else 16100
                    if n_l >= 40:
                        return vault_50_score
                    return 14000

                def save_w(payload):
                    saved_payloads.append(payload)
                    state_manager.save_and_log_state(
                        payload['generation'], payload['local_target_score'], payload['local_stagnation_counter'],
                        payload['ancestry_stack'], payload['current_node_id'], payload['dot_nodes'],
                        payload['dot_edges'], payload['best_dna'], payload['lineage_total'],
                        payload['lineage_count'], target_tier,
                        seed=256087,
                        absolute_best_dna=payload.get('absolute_best_dna'),
                        absolute_ceiling_score=payload.get('absolute_ceiling_score'),
                        local_best_score=payload.get('local_best_score'),
                        doom_counter=payload.get('doom_counter', 0),
                        rollback_count=payload.get('rollback_count', 0),
                        lineage_age=payload.get('lineage_age', 0),
                        islands=payload.get('islands'),
                        island_wave_idx=payload.get('island_wave_idx', 0),
                        force_vault_overwrite=payload.get('force_vault_overwrite', False),
                        dethrone_streak=payload.get('dethrone_streak', 0),
                        last_benchmark_gen=payload.get('last_benchmark_gen', 0),
                    )
                    if not stop_on_tourney or payload['islands'][0]['node_id'].startswith('doom_'):
                        raise _StopTest()

                eng = UniversalEvolutionEngine(
                    evaluate_fn=eval_w,
                    mutate_fn=lambda d, scale="micro": cand_dna.copy(),
                    load_state_fn=load_fn,
                    save_state_fn=save_w,
                    population_size=4,
                    fitness_baseline=200,
                    base_patience=500,
                    max_doom_patience=max_doom,
                    confirm_evaluate_fn=eval_w,
                    calibrate_initial_hurdle=False,
                    crossover_fn=lambda a, b, mode="domain_block": cand_dna.copy(),
                    num_islands=4,
                    vault_confirm_lives=50,
                    tournament_lives=50,
                    allow_mid_era_dethrone=True,
                )
                try:
                    eng.run()
                except _StopTest:
                    pass
                return load_fn(), saved_payloads

            # 1. Core DETHRONE at streak=0 (bar +4%): 14600 vs 14000 (+4.3%) -> PASSES!
            _seed_state(dna_base, ceiling=15500, streak=0, doom=40, wave_idx=0, gen=1000)
            st1, _ = _run_one_wave(dna_c1, cand_50_score=14600, vault_50_score=14000)
            assert st1['dethrone_streak'] == 1, f"Expected streak 0->1, got {st1['dethrone_streak']}"
            assert st1['absolute_ceiling_score'] == 15500, "DETHRONE must preserve ceiling 15500!"
            assert st1['doom_counter'] == 43, f"Expected doom_counter 40+3=43 (not reset!), got {st1['doom_counter']}"
            assert np.array_equal(st1['absolute_best_dna'], dna_c1), "Vault DNA must update to dna_c1"
            dot1 = open(os.path.join(tmpdir, f"tier_{target_tier}_lineage.dot")).read()
            assert "DETHRONE " in dot1 and "+4.3% vs V" in dot1 and 'color="slategray"' in dot1

            # 2. Core DETHRONE attempt at streak=1 (bar +6%): 14700 vs 14000 (+5.0%) -> REJECTED for Vault (local promotion still allowed)
            st2, _ = _run_one_wave(dna_c2, cand_50_score=14700, vault_50_score=14000)
            assert st2['dethrone_streak'] == 1, f"5% below 6% bar must keep streak=1, got {st2['dethrone_streak']}"
            assert np.array_equal(st2['absolute_best_dna'], dna_c1), "5% below 6% bar must NOT overwrite Vault DNA!"

            # 3. Wasteland DETHRONE at streak=1 (bar +6%): 14900 vs 14000 (+6.4%) -> PASSES!
            _seed_state(dna_c1, ceiling=15500, streak=1, doom=50, wave_idx=3, gen=1020)
            st3, _ = _run_one_wave(dna_w1, cand_50_score=14900, vault_50_score=14000)
            assert st3['dethrone_streak'] == 2, f"Expected Wasteland streak 1->2, got {st3['dethrone_streak']}"
            assert st3['absolute_ceiling_score'] == 15500, "Wasteland DETHRONE must preserve ceiling 15500!"
            assert st3['doom_counter'] == 53, f"Wasteland DETHRONE must NOT reset doom_counter (got {st3['doom_counter']})"
            assert np.array_equal(st3['absolute_best_dna'], dna_w1), "Wasteland DETHRONE must update Vault DNA!"
            dot3 = open(os.path.join(tmpdir, f"tier_{target_tier}_lineage.dot")).read()
            assert "waste_i3_1020" in dot3 and "DETHRONE " in dot3 and "+6.4% vs V" in dot3

            # 4. Core DETHRONE attempt at streak=2 (bar +8%): 15000 vs 14000 (+7.1%) -> REJECTED for Vault
            _seed_state(dna_w1, ceiling=15500, streak=2, doom=60, wave_idx=0, gen=1040)
            st4, _ = _run_one_wave(dna_c3, cand_50_score=15000, vault_50_score=14000)
            assert st4['dethrone_streak'] == 2, f"7.1% below 8% bar must keep streak=2, got {st4['dethrone_streak']}"
            assert np.array_equal(st4['absolute_best_dna'], dna_w1), "7.1% below 8% bar must NOT overwrite Vault DNA!"

            # 5. True upward PEAK at streak=2 (16200 > ceiling 15500): resets streak -> 0 AND doom_counter -> 0!
            _seed_state(dna_w1, ceiling=15500, streak=2, doom=75, wave_idx=0, gen=1060)
            st5, _ = _run_one_wave(dna_pk, cand_50_score=16200, vault_50_score=14000)
            assert st5['absolute_ceiling_score'] == 16200, f"Expected true PEAK ceiling 16200, got {st5['absolute_ceiling_score']}"
            assert st5['dethrone_streak'] == 0, f"True PEAK must reset dethrone_streak to 0, got {st5['dethrone_streak']}"
            assert st5['doom_counter'] == 0, f"True PEAK must reset doom_counter to 0, got {st5['doom_counter']}"
            assert np.array_equal(st5['absolute_best_dna'], dna_pk)
            dot5 = open(os.path.join(tmpdir, f"tier_{target_tier}_lineage.dot")).read()
            assert "PEAK " in dot5 and 'color="goldenrod"' in dot5 and "Score 16200" in dot5

            # 6. Doomsday Tournament resets dethrone_streak=3 -> 0!
            _seed_state(dna_pk, ceiling=16200, streak=3, doom=99, wave_idx=0, gen=1100)
            st6, _ = _run_one_wave(dna_base, cand_50_score=13500, vault_50_score=14000, max_doom=100, stop_on_tourney=True)
            assert st6['dethrone_streak'] == 0, f"Doomsday Tournament must reset dethrone_streak to 0, got {st6['dethrone_streak']}"
            assert st6['doom_counter'] == 0

            dot_bin = shutil.which("dot")
            if dot_bin is not None:
                proc = subprocess.run([dot_bin, "-Tsvg", os.path.join(tmpdir, f"tier_{target_tier}_lineage.dot")], capture_output=True, text=True)
                assert proc.returncode == 0 and proc.stderr.strip() == "", f"Graphviz dot warning/failure: {proc.stderr}"
    finally:
        state_manager.CHAMPIONS_DIR = orig_dir

    print("  Escalating +4% -> +6% -> +8% DETHRONE bar, safeguards, DOT markers, and PEAK/Tournament streak resets verified")
    print("  PASS")


def test_validation_benchmark_triggers_csv_and_plot_overlay():
    print("Running test_validation_benchmark_triggers_csv_and_plot_overlay...")
    import matplotlib
    matplotlib.use("Agg")
    import plot_evolution

    # 1. Deterministic 60-seed generation
    s_a = state_manager.generate_validation_seeds(256087, 4, count=60)
    s_b = state_manager.generate_validation_seeds(256087, 4, count=60)
    s_other_tier = state_manager.generate_validation_seeds(256087, 3, count=60)
    assert s_a == s_b and len(s_a) == 60 and len(set(s_a)) == 60
    assert s_a != s_other_tier and all(x > 0 for x in s_a)

    # 2. Engine benchmark trigger lifecycle: init -> periodic -> tournament (no double trigger on tournament wave)
    bp = OrganismBlueprint("species_org_v12.json", seed=256087)
    curr = Curriculum(blueprint=bp, seed=256087)
    target_tier = 4
    dna0 = generate_dna(bp, curr, target_tier, seed=256087)

    orig_champ = state_manager.CHAMPIONS_DIR
    orig_hist = state_manager.HISTORY_DIR
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            champ_dir = os.path.join(tmpdir, "champions")
            hist_dir = os.path.join(tmpdir, "history")
            state_manager.CHAMPIONS_DIR = champ_dir
            state_manager.HISTORY_DIR = hist_dir

            islands = [
                {'id': 0, 'role': 'elite', 'dna': dna0.copy(), 'local_target_score': 14000, 'local_best_score': 14000, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'champ_i0_100', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(dna0.copy(), 'champ_i0_100', 0.0, 14000, 14000, 0)]},
                {'id': 1, 'role': 'branch_a', 'dna': dna0.copy(), 'local_target_score': 13800, 'local_best_score': 13800, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'champ_i1_100', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(dna0.copy(), 'champ_i1_100', 0.0, 13800, 13800, 0)]},
                {'id': 2, 'role': 'branch_b', 'dna': dna0.copy(), 'local_target_score': 13600, 'local_best_score': 13600, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'champ_i2_100', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(dna0.copy(), 'champ_i2_100', 0.0, 13600, 13600, 0)]},
                {'id': 3, 'role': 'wasteland', 'dna': dna0.copy(), 'local_target_score': 10000, 'local_best_score': 10000, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'waste_i3_100', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': []},
            ]
            state_manager.save_and_log_state(
                generation=100, best_score=14000, stag_counter=0.0,
                ancestry=islands[0]['ancestry_stack'], node_id='champ_i0_100',
                nodes=[
                    '"i0_seed_50" [label="I0:ELITE Seed\\nGen 50\\nTarget 13000", fillcolor="lightgreen"];',
                    '"champ_i0_100" [shape=box, label="PEAK I0:ELITE (micro)\\nGen 100\\nScore 14500", fillcolor="lightgreen", peripheries=2, color="goldenrod", penwidth=2.5];',
                    '"champ_i1_105" [shape=box, label="DETHRONE I1:BR_A (std)\\nGen 105\\nScore 14100 (+4.5% vs V)", fillcolor="lightskyblue", peripheries=2, color="slategray", penwidth=2.2];',
                ],
                edges=['"i0_seed_50" -> "champ_i0_100";'],
                dna=dna0, lineage_total=0.0, lineage_count=0, tier=target_tier,
                local_target_score=14000, seed=256087,
                absolute_best_dna=dna0, absolute_ceiling_score=14500,
                local_best_score=14000, doom_counter=0, rollback_count=0, lineage_age=0,
                islands=islands, island_wave_idx=0, dethrone_streak=0, last_benchmark_gen=0,
            )

            bench_events = []

            def bench_cb(generation, event, vault_dna, islands, pool):
                idx = len(bench_events)
                bench_events.append((generation, event))
                state_manager.append_benchmark_log(
                    tier=target_tier,
                    generation=generation,
                    event=event,
                    vault_val_mean=13100 + idx * 250,
                    vault_val_tm=13200 + idx * 250,
                    vault_val_med=13300 + idx * 200,
                    vault_val_avgf=1650 + idx * 40,
                    vault_val_eggs=4 + idx,
                    best_isl_id=1,
                    best_isl_val_tm=13250 + idx * 260,
                    history_dir=hist_dir,
                )

            def load_fn():
                return state_manager.load_or_initialize_state(
                    lambda: generate_dna(bp, curr, target_tier, seed=256087),
                    bp, curr, target_tier, seed=256087, return_dict=True
                )

            def save_fn(payload):
                state_manager.save_and_log_state(
                    payload['generation'], payload['local_target_score'], payload['local_stagnation_counter'],
                    payload['ancestry_stack'], payload['current_node_id'], payload['dot_nodes'],
                    payload['dot_edges'], payload['best_dna'], payload['lineage_total'],
                    payload['lineage_count'], target_tier,
                    seed=256087,
                    absolute_best_dna=payload.get('absolute_best_dna'),
                    absolute_ceiling_score=payload.get('absolute_ceiling_score'),
                    local_best_score=payload.get('local_best_score'),
                    doom_counter=payload.get('doom_counter', 0),
                    rollback_count=payload.get('rollback_count', 0),
                    lineage_age=payload.get('lineage_age', 0),
                    islands=payload.get('islands'),
                    island_wave_idx=payload.get('island_wave_idx', 0),
                    force_vault_overwrite=payload.get('force_vault_overwrite', False),
                    dethrone_streak=payload.get('dethrone_streak', 0),
                    last_benchmark_gen=payload.get('last_benchmark_gen', 0),
                )
                if payload.get('event_op', '').startswith('tournament:'):
                    raise _StopTest()

            eng = UniversalEvolutionEngine(
                evaluate_fn=lambda d, life_seeds=None: 13000,
                mutate_fn=lambda d, scale="micro": dna0.copy(),
                load_state_fn=load_fn,
                save_state_fn=save_fn,
                population_size=4,
                fitness_baseline=200,
                base_patience=500,
                max_doom_patience=17,
                confirm_evaluate_fn=lambda d, life_seeds=None: 13000,
                calibrate_initial_hurdle=False,
                crossover_fn=lambda a, b, mode="domain_block": dna0.copy(),
                num_islands=4,
                tournament_lives=50,
                validation_benchmark_fn=bench_cb,
                benchmark_interval_gens=9,
            )
            try:
                eng.run()
            except _StopTest:
                pass

            ev_names = [e for _, e in bench_events]
            assert ev_names[0] == "init", f"First benchmark must be 'init', got {bench_events}"
            assert "periodic" in ev_names, f"Expected periodic benchmark trigger, got {bench_events}"
            assert any(e.startswith("tournament:") for e in ev_names), f"Expected tournament benchmark trigger, got {bench_events}"
            # Ensure tournament wave did not double-fire periodic at the exact same gen
            t_gens = [g for g, e in bench_events if e.startswith("tournament:")]
            p_gens = [g for g, e in bench_events if e == "periodic"]
            assert not set(t_gens).intersection(set(p_gens)), f"Double benchmark trigger on tournament gen: {bench_events}"

            # Verify CSV format & plot_evolution parsing + rendering both with and without benchmark overlay
            bench_csv = os.path.join(hist_dir, f"benchmark_tier_{target_tier}.csv")
            bench_rows = plot_evolution._load_benchmark_csv(bench_csv)
            assert len(bench_rows) == len(bench_events) and bench_rows[0]["vault_tm"] == 13200

            dot_path = os.path.join(champ_dir, f"tier_{target_tier}_lineage.dot")
            dot_info = plot_evolution._parse_lineage_dot(dot_path)
            assert len(dot_info["peaks"]) == 1, f"Expected 1 gold PEAK, got {dot_info['peaks']}"
            assert len(dot_info["dethrones"]) == 1, f"Expected 1 slate DETHRONE, got {dot_info['dethrones']}"

            out_with = os.path.join(tmpdir, "chart_with_bench.png")
            out_without = os.path.join(tmpdir, "chart_without_bench.png")
            plot_evolution._plot_multi_island([], dot_info, target_tier, out_with, show_gui=False, bench_rows=bench_rows)
            plot_evolution._plot_multi_island([], dot_info, target_tier, out_without, show_gui=False, bench_rows=None)
            assert os.path.exists(out_with) and os.path.getsize(out_with) > 10000
            assert os.path.exists(out_without) and os.path.getsize(out_without) > 10000
    finally:
        state_manager.CHAMPIONS_DIR = orig_champ
        state_manager.HISTORY_DIR = orig_hist

    print("  Fixed 60-seed validation triggers (init/periodic/tournament), CSV logging, PEAK vs DETHRONE parsing, and plot overlay verified")
    print("  PASS")


def test_flattened_panel_evaluator_all_stages():
    print("Running test_flattened_panel_evaluator_all_stages...")
    # Verify evaluate_panel_fn is invoked across ALL CRN stages: 5L wave, 9L I2 confirm,
    # 15L I0 confirm, 50L Vault Stage 2, and 50L Cross-Island Tournament.
    base_dna = np.array([14000.0, 0.0], dtype=np.float64)
    cand_dna = np.array([15600.0, 1.0], dtype=np.float64)
    panel_calls = []

    def panel_fn(dnas, life_seeds, pool):
        panel_calls.append((len(dnas), len(life_seeds)))
        out = []
        for d in dnas:
            if d[1] == 1.0:
                out.append(16200 if len(life_seeds) >= 40 else 15600)
            else:
                out.append(14000)
        return out

    # Run 1: I0 wave -> 5L wave + 15L Stage 1 + 50L Stage 2 PEAK
    st = _make_legacy_state(base_dna, target=14200, ceiling=15000)
    st['islands'] = [
        {'id': 0, 'role': 'elite', 'dna': base_dna.copy(), 'local_target_score': 14200, 'local_best_score': 14200, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'i0_0', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(base_dna.copy(), 'i0_0', 0.0, 14200, 14200, 0)]},
        {'id': 1, 'role': 'branch_a', 'dna': base_dna.copy(), 'local_target_score': 14000, 'local_best_score': 14000, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'i1_0', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(base_dna.copy(), 'i1_0', 0.0, 14000, 14000, 0)]},
        {'id': 2, 'role': 'branch_b', 'dna': base_dna.copy(), 'local_target_score': 14000, 'local_best_score': 14000, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'i2_0', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(base_dna.copy(), 'i2_0', 0.0, 14000, 14000, 0)]},
        {'id': 3, 'role': 'wasteland', 'dna': base_dna.copy(), 'local_target_score': 11000, 'local_best_score': 11000, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'i3_0', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': []},
    ]
    st['island_wave_idx'] = 0

    def stop_save(payload):
        raise _StopTest()

    eng1 = UniversalEvolutionEngine(
        evaluate_fn=lambda d, life_seeds=None: int(d[0]),
        mutate_fn=lambda d, scale="micro": cand_dna.copy(),
        load_state_fn=lambda: st,
        save_state_fn=stop_save,
        population_size=4,
        fitness_baseline=200,
        base_patience=500,
        max_doom_patience=50000,
        confirm_evaluate_fn=lambda d, life_seeds=None: int(d[0]),
        calibrate_initial_hurdle=False,
        crossover_fn=lambda a, b, mode="domain_block": cand_dna.copy(),
        num_islands=4,
        vault_confirm_lives=50,
        evaluate_panel_fn=panel_fn,
    )
    try:
        eng1.run()
    except _StopTest:
        pass

    lens1 = [l for _, l in panel_calls]
    assert 5 in lens1 and 15 in lens1 and 50 in lens1, f"Expected 5L/15L/50L panel calls, got {panel_calls}"

    # Run 2: I2 wave (non-ceiling climb) -> 5L wave + 9L paired confirm
    panel_calls.clear()
    st2 = _make_legacy_state(base_dna, target=14200, ceiling=18000)
    st2['islands'] = [dict(x) for x in st['islands']]
    st2['island_wave_idx'] = 2
    eng2 = UniversalEvolutionEngine(
        evaluate_fn=lambda d, life_seeds=None: int(d[0]),
        mutate_fn=lambda d, scale="micro": np.array([14500.0, 2.0]),
        load_state_fn=lambda: st2,
        save_state_fn=stop_save,
        population_size=4,
        fitness_baseline=200,
        base_patience=500,
        max_doom_patience=50000,
        confirm_evaluate_fn=lambda d, life_seeds=None: int(d[0]),
        calibrate_initial_hurdle=False,
        crossover_fn=lambda a, b, mode="domain_block": np.array([14500.0, 2.0]),
        num_islands=4,
        branch_b_confirm_lives=9,
        evaluate_panel_fn=lambda dnas, seeds, pool: (panel_calls.append((len(dnas), len(seeds))) or [int(d[0]) for d in dnas]),
    )
    try:
        eng2.run()
    except _StopTest:
        pass

    lens2 = [l for _, l in panel_calls]
    assert 5 in lens2 and 9 in lens2 and 15 not in lens2, f"Expected 5L+9L (not 15L) on I2, got {panel_calls}"

    # Run 3: Global Doomsday Tournament -> 50L Tournament via evaluate_panel_fn
    panel_calls.clear()
    st3 = _make_legacy_state(base_dna, target=14200, ceiling=18000)
    st3['islands'] = [dict(x) for x in st['islands']]
    st3['doom_counter'] = 99
    eng3 = UniversalEvolutionEngine(
        evaluate_fn=lambda d, life_seeds=None: int(d[0]),
        mutate_fn=lambda d, scale="micro": np.array([12000.0, 0.0]),
        load_state_fn=lambda: st3,
        save_state_fn=stop_save,
        population_size=4,
        fitness_baseline=200,
        base_patience=500,
        max_doom_patience=100,
        confirm_evaluate_fn=lambda d, life_seeds=None: int(d[0]),
        calibrate_initial_hurdle=False,
        crossover_fn=lambda a, b, mode="domain_block": np.array([12000.0, 0.0]),
        num_islands=4,
        tournament_lives=50,
        evaluate_panel_fn=lambda dnas, seeds, pool: (panel_calls.append((len(dnas), len(seeds))) or [int(d[0]) for d in dnas]),
    )
    try:
        eng3.run()
    except _StopTest:
        pass

    lens3 = [l for _, l in panel_calls]
    assert 50 in lens3, f"Expected 50L Tournament panel call, got {panel_calls}"
    print("  Flattened evaluate_panel_fn invoked across 5L, 9L, 15L, 50L Vault, and 50L Tournament stages")
    print("  PASS")


def test_branch_a_neutral_drift_multistage_and_bounded_recovery():
    print("Running test_branch_a_neutral_drift_multistage_and_bounded_recovery...")
    # Stage 1: I1 starts at 14000 (core_ref=14500, 85% floor=12325). Mutant A scores 13750 (-1.8% >= 0.98*14000=13720)
    #          -> MUST be adopted in memory on I1 with ZERO 15L confirms and ZERO disk saves!
    # Stage 2: Next I1 wave mutates FROM Mutant A (dna[1]==1.0) -> produces Mutant B scoring 15200 (> local_best 14000)
    #          -> MUST promote Mutant B, emit DOT node, and persist state!
    base_dna = np.array([14000.0, 0.0], dtype=np.float64)
    st = _make_legacy_state(base_dna, target=14500, ceiling=16000)
    st['islands'] = [
        {'id': 0, 'role': 'elite', 'dna': np.array([14500.0, 10.0]), 'local_target_score': 14500, 'local_best_score': 14500, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'i0_0', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(np.array([14500.0, 10.0]), 'i0_0', 0.0, 14500, 14500, 0)]},
        {'id': 1, 'role': 'branch_a', 'dna': np.array([14000.0, 0.0]), 'local_target_score': 14000, 'local_best_score': 14000, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'i1_0', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(np.array([14000.0, 0.0]), 'i1_0', 0.0, 14000, 14000, 0)]},
        {'id': 2, 'role': 'branch_b', 'dna': np.array([14000.0, 20.0]), 'local_target_score': 14000, 'local_best_score': 14000, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'i2_0', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(np.array([14000.0, 20.0]), 'i2_0', 0.0, 14000, 14000, 0)]},
        {'id': 3, 'role': 'wasteland', 'dna': np.array([12000.0, 30.0]), 'local_target_score': 12000, 'local_best_score': 12000, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'i3_0', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': []},
    ]
    st['island_wave_idx'] = 1

    confirm_calls = {'n': 0}
    saved = []
    stage2_unlocked = {'ok': False}

    def mutate_2step(dna, scale="micro"):
        if dna[1] == 0.0:
            # Stage-1 slightly costly scaffolding mutation (-1.8%)
            return np.array([13750.0, 1.0])
        if dna[1] == 1.0:
            # Stage-2 synergy only possible if Stage-1 survived!
            stage2_unlocked['ok'] = True
            return np.array([15200.0, 2.0])
        return np.array([11000.0, dna[1]])  # Keep other islands idle during test

    def confirm_fn(dna, life_seeds=None):
        confirm_calls['n'] += 1
        return int(dna[0])

    def save_fn(payload):
        saved.append(payload)
        if payload['islands'][1]['dna'][1] == 2.0:
            raise _StopTest()

    eng = UniversalEvolutionEngine(
        evaluate_fn=lambda d, life_seeds=None: int(d[0]),
        mutate_fn=mutate_2step,
        load_state_fn=lambda: st,
        save_state_fn=save_fn,
        population_size=4,
        fitness_baseline=200,
        base_patience=500,
        max_doom_patience=50000,
        confirm_evaluate_fn=confirm_fn,
        calibrate_initial_hurdle=False,
        crossover_fn=lambda a, b, mode="domain_block": np.array([11000.0, a[1]]),
        num_islands=4,
    )
    try:
        eng.run()
    except _StopTest:
        pass

    assert stage2_unlocked['ok'], "Stage-1 (-1.8%) neutral mutation did NOT survive on I1 to unlock Stage-2!"
    assert confirm_calls['n'] == 1, f"Expected confirm_fn called ONLY once (warmup), got {confirm_calls['n']}"
    assert len(saved) == 1, f"Expected ZERO disk saves on Stage-1 sideways step and 1 save on Stage-2 breakthrough, got {len(saved)}"
    assert saved[-1]['islands'][1]['local_best_score'] == 15200
    assert saved[-1]['islands'][1]['dna'][1] == 2.0

    # Part B: Die-off recovery when I1 falls below 85% floor (12325) for 3 consecutive waves
    st_die = _make_legacy_state(base_dna, target=14500, ceiling=16000)
    st_die['islands'] = [
        {'id': 0, 'role': 'elite', 'dna': np.array([14500.0, 10.0]), 'local_target_score': 14500, 'local_best_score': 14500, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'i0_0', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(np.array([14500.0, 10.0]), 'i0_0', 0.0, 14500, 14500, 0)]},
        {'id': 1, 'role': 'branch_a', 'dna': np.array([14000.0, 0.0]), 'local_target_score': 14000, 'local_best_score': 14000, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'i1_0', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 2, 'ancestry_stack': [(np.array([14000.0, 0.0]), 'i1_0', 0.0, 14000, 14000, 0)]},
        {'id': 2, 'role': 'branch_b', 'dna': np.array([14000.0, 20.0]), 'local_target_score': 14000, 'local_best_score': 14000, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'i2_0', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(np.array([14000.0, 20.0]), 'i2_0', 0.0, 14000, 14000, 0)]},
        {'id': 3, 'role': 'wasteland', 'dna': np.array([12000.0, 30.0]), 'local_target_score': 12000, 'local_best_score': 12000, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'i3_0', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': []},
    ]
    st_die['island_wave_idx'] = 1
    reseed_obs = []
    eng_die = UniversalEvolutionEngine(
        evaluate_fn=lambda d, life_seeds=None: int(d[0]),
        mutate_fn=lambda d, scale="micro": np.array([10500.0, d[1]]),
        load_state_fn=lambda: st_die,
        save_state_fn=lambda p: (reseed_obs.append(p), (_ for _ in ()).throw(_StopTest()) if p['islands'][1]['node_id'].startswith('branch_reseed_i1_') else None),
        population_size=4,
        fitness_baseline=200,
        base_patience=500,
        max_doom_patience=50000,
        confirm_evaluate_fn=lambda d, life_seeds=None: int(d[0]),
        calibrate_initial_hurdle=False,
        crossover_fn=lambda a, b, mode="domain_block": np.array([10500.0, 888.0]),
        num_islands=4,
    )
    try:
        eng_die.run()
    except _StopTest:
        pass
    assert reseed_obs and reseed_obs[-1]['islands'][1]['node_id'].startswith('branch_reseed_i1_')
    assert reseed_obs[-1]['islands'][1]['dieoff_strikes'] == 0
    assert reseed_obs[-1]['islands'][0]['dna'][1] == 10.0 and reseed_obs[-1]['islands'][2]['dna'][1] == 20.0
    print("  I1 neutral-drift Stage-1 (-1.8%) survived with 0 confirm/disk overhead, unlocked Stage-2, and bounded die-off recovery works")
    print("  PASS")


def test_branch_b_9life_paired_hill_climber_no_ema_lockup():
    print("Running test_branch_b_9life_paired_hill_climber_no_ema_lockup...")
    # I2 has an inflated historical local_best_score=17500 & local_target_score=16500, while live parent scores 14000.
    # Child scores 14400 on 5L and 14350 vs parent 14000 on 9L paired CRN (< 16500, >= 80% floor 11600)
    # -> MUST run 9L confirm (NOT 15L) and promote immediately without EMA lockup!
    base_dna = np.array([14000.0, 0.0], dtype=np.float64)
    child_dna = np.array([14400.0, 5.0], dtype=np.float64)
    st = _make_legacy_state(base_dna, target=14500, ceiling=16000)
    st['islands'] = [
        {'id': 0, 'role': 'elite', 'dna': np.array([14500.0, 10.0]), 'local_target_score': 14500, 'local_best_score': 14500, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'i0_0', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(np.array([14500.0, 10.0]), 'i0_0', 0.0, 14500, 14500, 0)]},
        {'id': 1, 'role': 'branch_a', 'dna': np.array([14000.0, 20.0]), 'local_target_score': 14000, 'local_best_score': 14000, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'i1_0', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(np.array([14000.0, 20.0]), 'i1_0', 0.0, 14000, 14000, 0)]},
        {'id': 2, 'role': 'branch_b', 'dna': base_dna.copy(), 'local_target_score': 16500, 'local_best_score': 17500, 'stagnation_counter': 150.0, 'rollback_count': 0, 'age': 0, 'node_id': 'i2_0', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(base_dna.copy(), 'i2_0', 0.0, 16500, 17500, 0)]},
        {'id': 3, 'role': 'wasteland', 'dna': np.array([12000.0, 30.0]), 'local_target_score': 12000, 'local_best_score': 12000, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'i3_0', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': []},
    ]
    st['island_wave_idx'] = 2

    seen_confirm_lens = []
    observed_i2_dna = []

    def confirm_9(dna, life_seeds=None):
        if life_seeds is not None:
            seen_confirm_lens.append(len(life_seeds))
            return 14350 if dna[1] == 5.0 else 14000
        return int(dna[0])

    # Stop right after I2 completes its wave (on next wave's eval for I3)
    waves_run = {'n': 0}
    def eval_fn(dna, life_seeds=None):
        if dna[1] == 30.0:
            observed_i2_dna.append(st['islands'][2]['dna'].copy())
            raise _StopTest()
        return int(dna[0])

    eng = UniversalEvolutionEngine(
        evaluate_fn=eval_fn,
        mutate_fn=lambda d, scale="micro": child_dna.copy(),
        load_state_fn=lambda: st,
        save_state_fn=lambda p: None,
        population_size=4,
        fitness_baseline=200,
        base_patience=500,
        max_doom_patience=50000,
        confirm_evaluate_fn=confirm_9,
        calibrate_initial_hurdle=False,
        crossover_fn=lambda a, b, mode="domain_block": child_dna.copy(),
        num_islands=4,
        branch_b_confirm_lives=9,
    )
    try:
        eng.run()
    except _StopTest:
        pass

    assert seen_confirm_lens and all(n == 9 for n in seen_confirm_lens), f"Expected 9-life confirm on I2, got {seen_confirm_lens}"
    # Verify via engine's internal island update: re-run stopping on save when child is xover (logged to DOT)
    saved_i2 = []
    st_x = _make_legacy_state(base_dna, target=14500, ceiling=16000)
    st_x['islands'] = [dict(x) for x in st['islands']]
    st_x['island_wave_idx'] = 2
    eng_x = UniversalEvolutionEngine(
        evaluate_fn=lambda d, life_seeds=None: int(d[0]),
        mutate_fn=lambda d, scale="micro": np.array([14450.0, 6.0]) if d[1] == 99.0 else np.array([13000.0, 0.0]),
        load_state_fn=lambda: st_x,
        save_state_fn=lambda p: (saved_i2.append(p), (_ for _ in ()).throw(_StopTest())),
        population_size=6,
        fitness_baseline=200,
        base_patience=500,
        max_doom_patience=50000,
        confirm_evaluate_fn=lambda d, life_seeds=None: 14450 if d[1] == 6.0 else 14000,
        calibrate_initial_hurdle=False,
        crossover_fn=lambda a, b, mode="domain_block": np.array([14450.0, 99.0]),
        num_islands=4,
        branch_b_confirm_lives=9,
        migration_interval_waves=1,
    )
    try:
        eng_x.run()
    except _StopTest:
        pass
    assert saved_i2, "I2 paired 9-life winner did not promote & persist!"
    assert saved_i2[-1]['islands'][2]['dna'][1] == 6.0
    assert saved_i2[-1]['islands'][2]['local_target_score'] == 16170, (
        f"I2 local_target_score should ratchet smoothly (max(0.93*14500, 0.98*16500) = 16170), got {saved_i2[-1]['islands'][2]['local_target_score']}"
    )
    assert saved_i2[-1]['islands'][2]['stagnation_counter'] > 150.0, (
        f"I2 sideways climb below 16500 stack anchor must not reset stagnation (>150.0), got {saved_i2[-1]['islands'][2]['stagnation_counter']}"
    )
    print("  I2 9-life paired CRN hill-climber promoted cleanly past inflated 16500 EMA hurdle")
    print("  PASS")


def test_elite_soft_stagnation_hurdle_decay_and_default_no_dethrone():
    print("Running test_elite_soft_stagnation_hurdle_decay_and_default_no_dethrone...")
    # Part A: I0 starts at inflated target=16500, era_avg=13500 (lineage_count=60), stagnation_counter=198.
    # Crossing 200 stagnant gens must softly decay I0's target by 2% (16500 -> 16170), floored at 1.05 * era_avg.
    base_dna = np.array([13500.0, 0.0], dtype=np.float64)
    st = _make_legacy_state(base_dna, target=16500, ceiling=15300)
    st['islands'] = [
        {'id': 0, 'role': 'elite', 'dna': base_dna.copy(), 'local_target_score': 16500, 'local_best_score': 17000, 'stagnation_counter': 198.0, 'rollback_count': 0, 'age': 200, 'node_id': 'i0_0', 'lineage_total': 13500.0 * 60, 'lineage_count': 60, 'dieoff_strikes': 0, 'ancestry_stack': [(base_dna.copy(), 'i0_0', 13500.0, 16500, 17000, 0)]},
        {'id': 1, 'role': 'branch_a', 'dna': base_dna.copy(), 'local_target_score': 13500, 'local_best_score': 14000, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'i1_0', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(base_dna.copy(), 'i1_0', 0.0, 13500, 14000, 0)]},
        {'id': 2, 'role': 'branch_b', 'dna': base_dna.copy(), 'local_target_score': 13500, 'local_best_score': 14000, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'i2_0', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(base_dna.copy(), 'i2_0', 0.0, 13500, 14000, 0)]},
        {'id': 3, 'role': 'wasteland', 'dna': base_dna.copy(), 'local_target_score': 11000, 'local_best_score': 11000, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'i3_0', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': []},
    ]
    st['island_wave_idx'] = 0

    # Stop via periodic benchmark right after wave 1 completes so we can inspect I0's decayed target cleanly
    captured = []
    eng_decay = UniversalEvolutionEngine(
        evaluate_fn=lambda d, life_seeds=None: 13500,
        mutate_fn=lambda d, scale="micro": base_dna.copy(),
        load_state_fn=lambda: st,
        save_state_fn=lambda p: (captured.append(p), (_ for _ in ()).throw(_StopTest()) if p.get('event_op') == 'val_periodic' else None),
        population_size=4,
        fitness_baseline=200,
        base_patience=500,
        max_doom_patience=50000,
        confirm_evaluate_fn=lambda d, life_seeds=None: 13500,
        calibrate_initial_hurdle=False,
        crossover_fn=lambda a, b, mode="domain_block": base_dna.copy(),
        num_islands=4,
        validation_benchmark_fn=lambda **kw: None,
        benchmark_interval_gens=3,
    )
    st['last_benchmark_gen'] = 100
    try:
        eng_decay.run()
    except _StopTest:
        pass
    assert captured, "Expected periodic save after I0 wave"
    decayed_target = captured[-1]['islands'][0]['local_target_score']
    assert decayed_target == int(round(16500 * 0.98)), f"Expected I0 soft hurdle decay 16500 -> 16170, got {decayed_target}"

    # Part B: Default allow_mid_era_dethrone=False rejects sub-ceiling +6.9% challenger from overwriting Vault!
    vault_dna = np.array([14030.0, 0.0], dtype=np.float64)
    challenger_dna = np.array([15600.0, 9.0], dtype=np.float64)
    st_nodeth = _make_legacy_state(vault_dna, target=14200, ceiling=15300)
    st_nodeth['islands'] = [
        {'id': 0, 'role': 'elite', 'dna': vault_dna.copy(), 'local_target_score': 14200, 'local_best_score': 14200, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'i0_0', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(vault_dna.copy(), 'i0_0', 0.0, 14200, 14200, 0)]},
        {'id': 1, 'role': 'branch_a', 'dna': vault_dna.copy(), 'local_target_score': 14000, 'local_best_score': 14000, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'i1_0', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(vault_dna.copy(), 'i1_0', 0.0, 14000, 14000, 0)]},
        {'id': 2, 'role': 'branch_b', 'dna': vault_dna.copy(), 'local_target_score': 14000, 'local_best_score': 14000, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'i2_0', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(vault_dna.copy(), 'i2_0', 0.0, 14000, 14000, 0)]},
        {'id': 3, 'role': 'wasteland', 'dna': vault_dna.copy(), 'local_target_score': 11000, 'local_best_score': 11000, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'i3_0', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': []},
    ]
    st_nodeth['island_wave_idx'] = 0

    def subceil_eval(dna, life_seeds=None):
        n_l = len(life_seeds) if life_seeds is not None else 5
        if dna[1] == 9.0:
            return 15000 if n_l >= 40 else 15600
        return 14030 if n_l >= 40 else 14100

    saved_nodeth = []
    eng_nodeth = UniversalEvolutionEngine(
        evaluate_fn=subceil_eval,
        mutate_fn=lambda d, scale="micro": challenger_dna.copy(),
        load_state_fn=lambda: st_nodeth,
        save_state_fn=lambda p: (saved_nodeth.append(p), (_ for _ in ()).throw(_StopTest())),
        population_size=4,
        fitness_baseline=200,
        base_patience=500,
        max_doom_patience=50000,
        confirm_evaluate_fn=subceil_eval,
        calibrate_initial_hurdle=False,
        crossover_fn=lambda a, b, mode="domain_block": challenger_dna.copy(),
        num_islands=4,
        vault_confirm_lives=50,
    )
    try:
        eng_nodeth.run()
    except _StopTest:
        pass
    assert saved_nodeth, "Local I0 promotion should still succeed even when sub-ceiling Vault overwrite is rejected"
    assert np.array_equal(saved_nodeth[-1]['absolute_best_dna'], vault_dna), "Default allow_mid_era_dethrone=False must NOT overwrite Vault with sub-ceiling winner!"
    assert saved_nodeth[-1]['absolute_ceiling_score'] == 15300
    assert saved_nodeth[-1]['dethrone_streak'] == 0
    print("  I0 soft stagnation hurdle decay (16500 -> 16170) and default noise-free Vault protection verified")
    print("  PASS")


def test_drift_prevention_margins_fluke_clamp_and_option_a_watchdog():
    print("Running test_drift_prevention_margins_fluke_clamp_and_option_a_watchdog...")
    # 1. Option A CV-adaptive panel sizing formula
    assert UniversalEvolutionEngine._compute_adaptive_branch_b_lives(0.20) == 9
    assert UniversalEvolutionEngine._compute_adaptive_branch_b_lives(0.375) == 15
    assert UniversalEvolutionEngine._compute_adaptive_branch_b_lives(0.60) == 19

    # 2. I0 decay floor anchored at 0.92 * ceiling + +1.0% margin rejects tiny +0.4% tie
    vault_dna = np.array([15000.0, 0.0], dtype=np.float64)
    tiny_cand = np.array([15060.0, 1.0], dtype=np.float64)  # +0.4% < +1.0% margin
    st_i0 = _make_legacy_state(vault_dna, target=13900, ceiling=15000)
    st_i0['islands'] = [
        {'id': 0, 'role': 'elite', 'dna': vault_dna.copy(), 'local_target_score': 13900, 'local_best_score': 15000, 'stagnation_counter': 198.0, 'rollback_count': 0, 'age': 200, 'node_id': 'i0_0', 'lineage_total': 12000.0 * 60, 'lineage_count': 60, 'dieoff_strikes': 0, 'ancestry_stack': [(vault_dna.copy(), 'i0_0', 12000.0, 13900, 15000, 0)]},
        {'id': 1, 'role': 'branch_a', 'dna': vault_dna.copy(), 'local_target_score': 13500, 'local_best_score': 13500, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'i1_0', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(vault_dna.copy(), 'i1_0', 0.0, 13500, 13500, 0)]},
        {'id': 2, 'role': 'branch_b', 'dna': vault_dna.copy(), 'local_target_score': 13500, 'local_best_score': 13500, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'i2_0', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(vault_dna.copy(), 'i2_0', 0.0, 13500, 13500, 0)]},
        {'id': 3, 'role': 'wasteland', 'dna': vault_dna.copy(), 'local_target_score': 11000, 'local_best_score': 11000, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'i3_0', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': []},
    ]
    st_i0['island_wave_idx'] = 0
    cap_i0 = []
    eng_i0 = UniversalEvolutionEngine(
        evaluate_fn=lambda d, life_seeds=None: 15060 if d[1] == 1.0 else 15000,
        mutate_fn=lambda d, scale="micro": tiny_cand.copy(),
        load_state_fn=lambda: st_i0,
        save_state_fn=lambda p: (cap_i0.append(p), (_ for _ in ()).throw(_StopTest()) if p.get('event_op') == 'val_periodic' else None),
        population_size=4, fitness_baseline=200, base_patience=500, max_doom_patience=50000,
        confirm_evaluate_fn=lambda d, life_seeds=None: 15060 if d[1] == 1.0 else 15000,
        calibrate_initial_hurdle=False, crossover_fn=lambda a, b, mode="domain_block": tiny_cand.copy(),
        num_islands=4, validation_benchmark_fn=lambda **kw: {"vault_tm": 15000, "vault_cv": 0.375, "island_tms": {0: 13500}},
        benchmark_interval_gens=3, adaptive_branch_b_lives=True,
    )
    st_i0['last_benchmark_gen'] = 100
    try:
        eng_i0.run()
    except _StopTest:
        pass
    assert cap_i0, "Expected periodic watchdog check"
    assert cap_i0[-1]['islands'][0]['local_target_score'] >= int(round(15000 * 0.92)), "I0 decay floor violated"
    assert cap_i0[-1]['islands'][0]['dna'][1] == 0.0, "Vault watchdog (13500 < 0.94*15000) must re-anchor I0 DNA onto Vault!"
    assert eng_i0.branch_b_confirm_lives == 15, f"Option A must adapt I2 lives to 15 on CV=0.375, got {eng_i0.branch_b_confirm_lives}"

    # 3. I1 fluke decay under stagnation with 0 extra confirm calls
    confirm_cnt = {'n': 0}
    st_i1 = _make_legacy_state(vault_dna, target=14500, ceiling=15000)
    st_i1['islands'] = [
        {'id': 0, 'role': 'elite', 'dna': vault_dna.copy(), 'local_target_score': 14500, 'local_best_score': 14500, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'i0_0', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(vault_dna.copy(), 'i0_0', 0.0, 14500, 14500, 0)]},
        {'id': 1, 'role': 'branch_a', 'dna': vault_dna.copy(), 'local_target_score': 14000, 'local_best_score': 18500, 'stagnation_counter': 199.0, 'rollback_count': 0, 'age': 200, 'node_id': 'i1_0', 'lineage_total': 13000.0 * 60, 'lineage_count': 60, 'dieoff_strikes': 0, 'ancestry_stack': [(vault_dna.copy(), 'i1_0', 13000.0, 14000, 18500, 0)]},
        {'id': 2, 'role': 'branch_b', 'dna': vault_dna.copy(), 'local_target_score': 14000, 'local_best_score': 14000, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'i2_0', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': [(vault_dna.copy(), 'i2_0', 0.0, 14000, 14000, 0)]},
        {'id': 3, 'role': 'wasteland', 'dna': vault_dna.copy(), 'local_target_score': 11000, 'local_best_score': 11000, 'stagnation_counter': 0.0, 'rollback_count': 0, 'age': 0, 'node_id': 'i3_0', 'lineage_total': 0.0, 'lineage_count': 0, 'dieoff_strikes': 0, 'ancestry_stack': []},
    ]
    st_i1['island_wave_idx'] = 1
    st_i1['last_benchmark_gen'] = 100
    cap_i1 = []
    eng_i1 = UniversalEvolutionEngine(
        evaluate_fn=lambda d, life_seeds=None: 13800,
        mutate_fn=lambda d, scale="micro": vault_dna.copy(),
        load_state_fn=lambda: st_i1,
        save_state_fn=lambda p: (cap_i1.append(p), (_ for _ in ()).throw(_StopTest()) if p.get('event_op') == 'val_periodic' else None),
        population_size=4, fitness_baseline=200, base_patience=500, max_doom_patience=50000,
        confirm_evaluate_fn=lambda d, life_seeds=None: (confirm_cnt.__setitem__('n', confirm_cnt['n'] + 1) or 13800),
        calibrate_initial_hurdle=False, crossover_fn=lambda a, b, mode="domain_block": vault_dna.copy(),
        num_islands=4, validation_benchmark_fn=lambda **kw: None, benchmark_interval_gens=3,
    )
    try:
        eng_i1.run()
    except _StopTest:
        pass
    assert confirm_cnt['n'] == 1, f"Expected zero extra confirm calls on I1 decay, got {confirm_cnt['n']}"
    assert cap_i1 and cap_i1[-1]['islands'][1]['local_best_score'] < 18500, "Inflated I1 local_best_score must decay under stagnation"
    print("  I0 drift floor/margin, I1 fluke decay (0 extra confirms), I2 Option A CV-panel, and Watchdog re-anchor verified")
    print("  PASS")


def test_heroic_winner_dot_emission_and_parsing():
    print("Running test_heroic_winner_dot_emission_and_parsing...")
    import plot_evolution

    eng = UniversalEvolutionEngine(
        evaluate_fn=lambda d, life_seeds=None: 0,
        mutate_fn=lambda d, scale="standard": d.copy(),
        load_state_fn=lambda: _make_legacy_state(np.zeros(2)),
        save_state_fn=lambda p: None,
        hero_threshold=20000,
        num_islands=4,
    )
    dot_nodes = [
        '"champ_i1_57220" [label="I1:BR_A\\nGen 57220\\nScore 82824", fillcolor="lightgreen"];'
    ]
    dot_edges = []
    hero_nid = eng._emit_heroic_winner_dot(71224, 82824, "champ_i1_57220", dot_nodes, dot_edges)
    assert hero_nid == "hero_71224"
    assert any("doubleoctagon" in n and "HEROIC WINNER" in n and 'fillcolor="gold"' in n for n in dot_nodes)
    assert any('"champ_i1_57220" -> "hero_71224"' in e and "HEROIC WINNER" in e for e in dot_edges)

    # Idempotency: calling again returns existing hero node without duplicate
    hero_nid2 = eng._emit_heroic_winner_dot(71225, 83000, "champ_i1_57220", dot_nodes, dot_edges)
    assert hero_nid2 == "hero_71224"
    assert sum(1 for n in dot_nodes if '"hero_' in n) == 1

    # Parser verification via plot_evolution._parse_lineage_dot
    with tempfile.NamedTemporaryFile("w", suffix=".dot", delete=False) as tf:
        tf.write("digraph Lineage {\n")
        for n in dot_nodes:
            tf.write(f"  {n}\n")
        for e in dot_edges:
            tf.write(f"  {e}\n")
        tf.write("}\n")
        dot_path = tf.name
    try:
        parsed = plot_evolution._parse_lineage_dot(dot_path)
        assert parsed["hero_winner"] == (71224, 82824), f"Unexpected hero_winner: {parsed['hero_winner']}"
    finally:
        os.unlink(dot_path)
    print("  PASS")


def test_final_tournament_heroic_confirmation_option_b_and_strict():
    """
    Verify Option B + Strict Heroic Confirmation at Global Doomsday:
    1. Undefeated vault with fresh tournament score >= hero_threshold -> HERO exit (code 0) + DOT hero node.
    2. Challenger island beats vault in final tournament (Option B) -> bonus era (no exit, vault replaced, doom reset).
    3. Vault wins but fresh score < hero_threshold (Strict) -> confirmation deferred (no exit, doom reset).
    """
    print("Running test_final_tournament_heroic_confirmation_option_b_and_strict...")
    import copy

    class _StopAfterBonusEra(Exception):
        pass

    def _run_scenario(vault_tourney_score, challenger_tourney_score, max_waves_after_doom=2):
        dna_v = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        dna_c = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
        state = _make_legacy_state(dna_v, target=24000, ceiling=26000)
        state["generation"] = 100
        state["doom_counter"] = 10  # Exceeds max_doom_patience=8 on first wave
        state["islands"] = [
            {
                "id": 0, "role": "elite", "dna": dna_v.copy(),
                "local_target_score": 24000, "local_best_score": 24000,
                "stagnation_counter": 0.0, "rollback_count": 0, "age": 10,
                "node_id": "start_0", "lineage_total": 0.0, "lineage_count": 0,
                "dieoff_strikes": 0, "ancestry_stack": [(dna_v.copy(), "start_0", 0.0, 24000, 24000, 0)],
                "anchor_dna": dna_v.copy(),
            },
            {
                "id": 1, "role": "branch_a", "dna": dna_c.copy(),
                "local_target_score": 22000, "local_best_score": 22000,
                "stagnation_counter": 0.0, "rollback_count": 0, "age": 10,
                "node_id": "start_0", "lineage_total": 0.0, "lineage_count": 0,
                "dieoff_strikes": 0, "ancestry_stack": [(dna_c.copy(), "start_0", 0.0, 22000, 22000, 0)],
                "anchor_dna": dna_c.copy(),
            },
        ]
        saved = []
        tourney_calls = [0]
        eval_calls = [0]

        def eval_fn(dna, life_seeds=None):
            eval_calls[0] += 1
            if tourney_calls[0] > 0 and eval_calls[0] > 20 + max_waves_after_doom * 4:
                raise _StopAfterBonusEra()
            return 10000

        def confirm_fn(dna, life_seeds=None):
            tourney_calls[0] += 1
            is_challenger = bool(dna[1] > 0.5)
            return int(challenger_tourney_score if is_challenger else vault_tourney_score)

        eng = UniversalEvolutionEngine(
            evaluate_fn=eval_fn,
            confirm_evaluate_fn=confirm_fn,
            mutate_fn=lambda d, scale="standard": d.copy(),
            crossover_fn=lambda a, b, mode="domain_block": a.copy(),
            load_state_fn=lambda: state,
            save_state_fn=lambda p: saved.append(copy.deepcopy(p)),
            population_size=4,
            base_patience=100,
            max_doom_patience=8,
            hero_threshold=25000,
            score_threshold=10**9,
            calibrate_initial_hurdle=False,
            num_islands=2,
            tournament_lives=10,
            vault_confirm_lives=10,
            vault_se_margin=0.0,
            use_multifidelity_racing=False,
        )
        exited_code = None
        try:
            eng.run()
        except SystemExit as e:
            exited_code = e.code
        except _StopAfterBonusEra:
            pass
        return exited_code, saved, tourney_calls[0]

    # Case 1: Vault undefeated (26500) >= hero_threshold (25000) -> exits with code 0 after running final tournament
    code1, saved1, t1 = _run_scenario(vault_tourney_score=26500, challenger_tourney_score=22000)
    assert code1 == 0, f"Case 1 should exit with code 0, got {code1}"
    assert t1 >= 2, f"Case 1 must run final tournament before hero exit (got {t1} confirm calls)"
    assert saved1[-1]["event_op"] == "hero_winner"
    assert any('"hero_' in n and "HEROIC WINNER" in n for n in saved1[-1]["dot_nodes"])
    assert any('"doom_' in n for n in saved1[-1]["dot_nodes"])

    # Case 2 (Option B): Challenger beats vault at Gen 100 (29000 vs 26000) -> NO exit at Gen 100,
    # vault replaced & doom reset for a bonus era; then undefeated new vault (29000) confirms hero at Gen 109!
    code2, saved2, t2 = _run_scenario(vault_tourney_score=26000, challenger_tourney_score=29000)
    assert code2 == 0, f"Case 2 (Option B) should confirm new hero after bonus era, got exit {code2}"
    assert t2 >= 3, f"Case 2 must run breakthrough tournament + post-bonus-era confirmation (got {t2})"
    tourney_saves2 = [s for s in saved2 if str(s.get("event_op", "")).startswith("tournament:")]
    assert len(tourney_saves2) >= 1, "Case 2 must persist Gen 100 tournament breakthrough instead of exiting early"
    assert tourney_saves2[0]["doom_counter"] == 0
    assert tourney_saves2[0]["absolute_ceiling_score"] >= 29000
    assert saved2[-1]["event_op"] == "hero_winner"
    assert saved2[-1]["generation"] > tourney_saves2[0]["generation"], "Hero exit must occur only after the bonus era"
    assert saved2[-1]["absolute_ceiling_score"] >= 29000

    # Case 3 (Strict): Vault wins (23000 vs 20000) but < hero_threshold (25000) -> NO exit, deferred, doom reset
    code3, saved3, t3 = _run_scenario(vault_tourney_score=23000, challenger_tourney_score=20000)
    assert code3 is None, f"Case 3 (Strict) must NOT exit when vault fresh score < hero_threshold, got exit {code3}"
    assert t3 >= 2
    tourney_saves3 = [s for s in saved3 if str(s.get("event_op", "")).startswith("tournament:")]
    assert len(tourney_saves3) >= 1
    assert tourney_saves3[0]["doom_counter"] == 0
    assert not any(s.get("event_op") == "hero_winner" for s in saved3)
    print("  PASS")


if __name__ == "__main__":
    test_multiscale_mutation_scaling_and_masks()
    test_domain_block_and_wasteland_graft_crossover()
    test_legacy_state_auto_upgrade_and_stratified_litter()
    test_wasteland_stepping_stones_and_dieoff_repopulation()
    test_core_branch_recovery_preserves_siblings_and_stack_cap()
    test_global_doomsday_cross_island_tournament()
    test_state_manager_islands_roundtrip()
    test_lineage_dot_islands_and_sex_rendering()
    test_tournament_dethrones_stale_high_ceiling_vault()
    test_50_life_vault_replacement_confirmation()
    test_vault_takeover_below_local_target_promotes_and_logs_50l_dot()
    test_tournament_vault_win_reanchors_stale_ceiling_and_stage2_crn_dethrones()
    test_dethrone_escalating_margin_and_streak_reset()
    test_validation_benchmark_triggers_csv_and_plot_overlay()
    test_flattened_panel_evaluator_all_stages()
    test_branch_a_neutral_drift_multistage_and_bounded_recovery()
    test_branch_b_9life_paired_hill_climber_no_ema_lockup()
    test_elite_soft_stagnation_hurdle_decay_and_default_no_dethrone()
    test_drift_prevention_margins_fluke_clamp_and_option_a_watchdog()
    test_heroic_winner_dot_emission_and_parsing()
    test_final_tournament_heroic_confirmation_option_b_and_strict()
    print("\nALL 21 ISLAND EVOLUTION & CROSSOVER TESTS PASSED!")
