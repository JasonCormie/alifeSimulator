"""Tests for Track 1 & 2 upgrades: paired-SE Guard panel, non-collapsing tournament,
HoF archive, epochal migration, one-way Wasteland, non-contracting crossover,
plastic-only wasteland_graft, and working I0/I1/I2 rollbacks."""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.organism import OrganismBlueprint
from core.curriculum import Curriculum
from core.genetics import generate_dna, mutate_dna, crossover_dna
from systems.evolution_engine import UniversalEvolutionEngine
from systems.state_manager import generate_validation_seeds, generate_vault_guard_seeds


def test_guard_seeds_disjoint_from_validation():
    val = set(generate_validation_seeds(256087, 5, count=60))
    grd = set(generate_vault_guard_seeds(256087, 5, count=60))
    assert len(val) == 60 and len(grd) == 60
    assert val.isdisjoint(grd), "VAULT_GUARD_SEEDS must be disjoint from VALIDATION_SEEDS!"
    print("  ✅ Disjoint VAULT_GUARD_SEEDS vs VALIDATION_SEEDS verified.")


def test_non_contracting_domain_block_and_plastic_only_graft():
    bp = OrganismBlueprint("species_org_v11.json", seed=256087)
    cur = Curriculum(bp, seed=256087)
    N = bp.num_neurons
    S = N * N
    t5_set = set(int(x) for x in cur.get_tier(5).unlocked_nodes)
    anc_set = set(int(x) for x in cur.get_all_unlocked_nodes_up_to(4))

    base = generate_dna(bp, cur, 5, seed=256087)
    a = mutate_dna(base, bp, cur, 5, scale="macro")
    b = mutate_dna(base, bp, cur, 5, scale="wasteland")
    ma = a[:S].reshape((N, N))
    mb = b[:S].reshape((N, N))

    # 1. domain_block: retained domains must be BIT-EXACT Parent A (0% contraction)
    rng = np.random.default_rng(7)
    c_db = crossover_dna(a, b, bp, cur, 5, mode="domain_block", polygenic_blend=0.10, rng=rng)
    mc = c_db[:S].reshape((N, N))
    exact_a_doms = 0
    for d_nodes in bp.astrocyte_domains:
        rows = [int(n) for n in d_nodes if 0 <= int(n) < N]
        if rows and np.array_equal(mc[rows, :], ma[rows, :]):
            exact_a_doms += 1
    assert exact_a_doms >= 20, f"Expected ~75% of 47 domains kept bit-exact from Parent A, got {exact_a_doms}"

    # 2. wasteland_graft: 100% of ancestral Tier 0..4 rows MUST stay bit-exact Parent A!
    c_gr = crossover_dna(a, b, bp, cur, 5, mode="wasteland_graft", polygenic_blend=0.10, rng=np.random.default_rng(13))
    mg = c_gr[:S].reshape((N, N))
    anc_rows = sorted(anc_set)
    assert np.array_equal(mg[anc_rows, :], ma[anc_rows, :]), "wasteland_graft must NEVER overwrite ancestral Tier 0..4 rows!"
    t5_rows = sorted(t5_set)
    assert not np.array_equal(mg[t5_rows, :], ma[t5_rows, :]), "wasteland_graft should modify at least one Tier 5 plastic row!"
    print(f"  ✅ domain_block kept {exact_a_doms}/47 domains bit-exact A; wasteland_graft kept 100% ancestral T0..T4 rows bit-exact.")


def test_hof_archive_and_epochal_one_way_migration():
    d0 = np.array([1.0, 0.0, 0.0, 0.0])
    d1 = np.array([0.0, 1.0, 0.0, 0.0])
    d2 = np.array([0.0, 0.0, 1.0, 0.0])
    d3 = np.array([0.0, 0.0, 0.0, 1.0])

    eng = UniversalEvolutionEngine(
        evaluate_fn=lambda d: 100,
        mutate_fn=lambda d, scale="standard": d.copy(),
        crossover_fn=lambda a, b, mode="domain_block": a.copy(),
        load_state_fn=lambda: {},
        save_state_fn=lambda s: None,
        num_islands=4,
        migration_interval_waves=20,
        hof_max_size=3,
    )

    # HoF diversity replacement
    hof = []
    eng._update_hof_archive(hof, d0, "n0", 1000, 10)
    eng._update_hof_archive(hof, d1, "n1", 1100, 20)
    eng._update_hof_archive(hof, d2, "n2", 1200, 30)
    assert len(hof) == 3
    # Better near-clone of d0 replaces d0, preserving d1 and d2
    d0_better = np.array([0.99, 0.05, 0.0, 0.0])
    eng._update_hof_archive(hof, d0_better, "n0b", 1500, 40)
    assert len(hof) == 3 and hof[0]["score"] == 1500 and hof[1]["node_id"] == "n1" and hof[2]["node_id"] == "n2"
    # Worse near-clone of d1 is rejected
    eng._update_hof_archive(hof, np.array([0.0, 0.99, 0.02, 0.0]), "n1w", 900, 50)
    assert hof[1]["score"] == 1100

    # Epochal migration & strictly one-way Wasteland
    islands = [
        {"id": 0, "role": "elite", "dna": d0, "node_id": "i0"},
        {"id": 1, "role": "branch_a", "dna": d1, "node_id": "i1"},
        {"id": 2, "role": "branch_b", "dna": d2, "node_id": "i2"},
        {"id": 3, "role": "wasteland", "dna": d3, "node_id": "i3"},
    ]
    rng = np.random.default_rng(1)
    # Non-migration wave: ZERO xover/graft on core islands
    _, tags_allo, _ = eng._build_island_litter(islands[0], islands, 7, rng, True, True, is_migration_wave=False, hof_archive=hof)
    assert not any(t.startswith(("xover:", "graft:")) for t in tags_allo), f"Unexpected migration tags: {tags_allo}"
    # Migration wave: core gets xover + graft
    _, tags_mig, _ = eng._build_island_litter(islands[0], islands, 7, rng, True, True, is_migration_wave=True, hof_archive=hof)
    assert any(t.startswith("xover:") for t in tags_mig) and any(t.startswith("graft:") for t in tags_mig), f"Missing migration tags: {tags_mig}"
    # Wasteland: NEVER gets xover even on migration wave
    _, tags_w, _ = eng._build_island_litter(islands[3], islands, 7, rng, True, True, is_migration_wave=True, hof_archive=hof)
    assert not any(t.startswith("xover:") for t in tags_w), f"Wasteland must NEVER import core xover: {tags_w}"
    print("  ✅ HoF archive diversity replacement, epochal migration, and one-way Wasteland verified.")


def test_paired_se_guard_blocks_noisy_vault_overwrite_and_clamps_ceiling():
    # Paired SE calculation sanity
    a = [1000, 1200, 800, 1400, 900, 1100]
    b = [1010, 1190, 820, 1390, 910, 1080]
    se = UniversalEvolutionEngine._paired_se(a, b)
    assert se > 0.0
    # Verify noisy challenger (+10 mean vs SE ~ 12) fails 1.0 * SE guard
    assert (np.mean(a) - np.mean(b)) < se
    # Verify clean runner with paired_se margin rejects weak tournament winner & retains Vault
    base_dna = np.array([1.0, 0.0, 0.0, 0.0])
    challenger_dna = np.array([0.0, 1.0, 0.0, 0.0])
    saved = []

    def eval_raw(dnas, seeds, pool):
        out = []
        for d in dnas:
            if np.allclose(d, base_dna):
                # Vault: 10000 +- noisy
                out.append([10000 + (500 if i % 2 == 0 else -500) for i in range(len(seeds))])
            else:
                # Challenger: +10 avg (tiny fluke) with huge paired variance
                out.append([10010 + (-500 if i % 2 == 0 else 500) for i in range(len(seeds))])
        return out

    state = {
        "generation": 1,
        "local_target_score": 10000,
        "local_best_score": 10000,
        "local_stagnation_counter": 0.0,
        "ancestry_stack": [(base_dna.copy(), "n0", 0.0, 10000, 10000, 0)],
        "current_node_id": "n0",
        "dot_nodes": [],
        "dot_edges": [],
        "best_dna": base_dna.copy(),
        "lineage_total": 0.0,
        "lineage_count": 0,
        "absolute_best_dna": base_dna.copy(),
        "absolute_ceiling_score": 10500,
        "doom_counter": 101,
        "rollback_count": 0,
        "lineage_age": 10,
        "islands": [
            {"id": 0, "role": "elite", "dna": challenger_dna.copy(), "local_target_score": 10000, "local_best_score": 10000, "stagnation_counter": 0.0, "rollback_count": 0, "age": 10, "node_id": "i0", "lineage_total": 0.0, "lineage_count": 0, "dieoff_strikes": 0, "ancestry_stack": []},
            {"id": 1, "role": "branch_a", "dna": base_dna.copy(), "local_target_score": 9500, "local_best_score": 9500, "stagnation_counter": 0.0, "rollback_count": 0, "age": 10, "node_id": "i1", "lineage_total": 0.0, "lineage_count": 0, "dieoff_strikes": 0, "ancestry_stack": []},
            {"id": 2, "role": "branch_b", "dna": base_dna.copy(), "local_target_score": 9000, "local_best_score": 9000, "stagnation_counter": 0.0, "rollback_count": 0, "age": 10, "node_id": "i2", "lineage_total": 0.0, "lineage_count": 0, "dieoff_strikes": 0, "ancestry_stack": []},
            {"id": 3, "role": "wasteland", "dna": base_dna.copy(), "local_target_score": 8000, "local_best_score": 0, "stagnation_counter": 0.0, "rollback_count": 0, "age": 10, "node_id": "i3", "lineage_total": 0.0, "lineage_count": 0, "dieoff_strikes": 0, "ancestry_stack": []},
        ],
    }

    def save_stop(payload):
        saved.append(payload)
        if str(payload.get("event_op", "")).startswith("tournament:"):
            raise KeyboardInterrupt()

    def eval_crn(d, life_seeds=None):
        return 10000

    eng = UniversalEvolutionEngine(
        evaluate_fn=eval_crn,
        confirm_evaluate_fn=eval_crn,
        evaluate_panel_raw_fn=eval_raw,
        vault_guard_seeds=tuple(range(1, 21)),
        mutate_fn=lambda d, scale="standard": d.copy(),
        crossover_fn=lambda a, b, mode="domain_block": a.copy(),
        load_state_fn=lambda: state,
        save_state_fn=save_stop,
        population_size=4,
        base_patience=100,
        max_doom_patience=100,
        num_islands=4,
        vault_se_margin=1.0,
    )
    try:
        eng.run()
    except SystemExit:
        pass
    assert saved, "Expected tournament save event"
    t_payload = saved[-1]
    assert np.allclose(t_payload["absolute_best_dna"], base_dna), "Paired-SE guard must reject +10 noisy challenger!"
    assert t_payload["absolute_ceiling_score"] >= int(round(10500 * 0.97)), f"Ceiling must not collapse: {t_payload['absolute_ceiling_score']}"
    print("  ✅ Paired-SE tournament guard rejected +10 noisy fluke and preserved Vault + ceiling!")


def test_synapse_only_cosine_ignores_large_physio_tail():
    g1 = np.array([0.2, 0.0, 0.0, 0.0, 150.0, 150.0, 2000.0], dtype=np.float64)
    g2 = np.array([0.0, 0.2, 0.0, 0.0, 150.0, 150.0, 2000.0], dtype=np.float64)
    eng = UniversalEvolutionEngine(
        evaluate_fn=lambda d: 1000,
        mutate_fn=lambda d, scale="standard": d.copy(),
        load_state_fn=lambda: {},
        save_state_fn=lambda p: None,
        synapse_count=4,
        hof_max_size=12,
    )
    sim = eng._genome_cosine_sim(g1, g2)
    assert sim < 0.05, f"Expected synapse-only cosine < 0.05 despite large physio_dna tail, got {sim:.6f}"
    hof = []
    eng._update_hof_archive(hof, g1, "n1", 1000, 1)
    eng._update_hof_archive(hof, g2, "n2", 1100, 2)
    assert len(hof) == 2, f"Expected distinct synaptic genomes to occupy 2 HoF slots, got {len(hof)}"
    print(f"  ✅ Synapse-only cosine ({sim:.4f}) ignored large physio_dna tail and populated 2 HoF niches!")


def test_fresh_crn_guard_and_periodic_rescue_without_fixed_seeds():
    vault_dna = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    better_i0 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    seen_seed_batches = []
    saved = []

    def eval_raw(dnas, seeds, pool):
        seen_seed_batches.append(tuple(int(s) for s in seeds))
        out = []
        for d in dnas:
            if np.allclose(d, vault_dna):
                out.append([9600 + (50 if i % 2 == 0 else -50) for i in range(len(seeds))])
            else:
                out.append([10800 + (50 if i % 2 == 0 else -50) for i in range(len(seeds))])
        return out

    def val_bench(generation, event, vault_dna, islands, pool):
        return {
            "vault_tm": 9600,
            "vault_cv": 0.1,
            "island_tms": {0: 10800, 1: 9500, 2: 9400, 3: 8000},
        }

    state = {
        "generation": 1000,
        "local_target_score": 10800,
        "local_best_score": 10800,
        "local_stagnation_counter": 0.0,
        "ancestry_stack": [(better_i0.copy(), "i0", 0.0, 10800, 10800, 0)],
        "current_node_id": "i0",
        "dot_nodes": [],
        "dot_edges": [],
        "best_dna": better_i0.copy(),
        "lineage_total": 0.0,
        "lineage_count": 0,
        "absolute_best_dna": vault_dna.copy(),
        "absolute_ceiling_score": 11000,
        "doom_counter": 0,
        "rollback_count": 0,
        "lineage_age": 10,
        "last_benchmark_gen": 0,
        "islands": [
            {"id": 0, "role": "elite", "dna": better_i0.copy(), "local_target_score": 10800, "local_best_score": 10800, "stagnation_counter": 0.0, "rollback_count": 0, "age": 10, "node_id": "i0", "lineage_total": 0.0, "lineage_count": 0, "dieoff_strikes": 0, "ancestry_stack": []},
            {"id": 1, "role": "branch_a", "dna": vault_dna.copy(), "local_target_score": 9500, "local_best_score": 9500, "stagnation_counter": 0.0, "rollback_count": 0, "age": 10, "node_id": "i1", "lineage_total": 0.0, "lineage_count": 0, "dieoff_strikes": 0, "ancestry_stack": []},
            {"id": 2, "role": "branch_b", "dna": vault_dna.copy(), "local_target_score": 9400, "local_best_score": 9400, "stagnation_counter": 0.0, "rollback_count": 0, "age": 10, "node_id": "i2", "lineage_total": 0.0, "lineage_count": 0, "dieoff_strikes": 0, "ancestry_stack": []},
            {"id": 3, "role": "wasteland", "dna": vault_dna.copy(), "local_target_score": 8000, "local_best_score": 0, "stagnation_counter": 0.0, "rollback_count": 0, "age": 10, "node_id": "i3", "lineage_total": 0.0, "lineage_count": 0, "dieoff_strikes": 0, "ancestry_stack": []},
        ],
    }

    def save_stop(payload):
        saved.append(payload)
        if payload.get("event_op") == "val_vault_rescue":
            raise KeyboardInterrupt()

    eng = UniversalEvolutionEngine(
        evaluate_fn=lambda d, life_seeds=None: 9600 if np.allclose(d, vault_dna) else 10800,
        confirm_evaluate_fn=lambda d, life_seeds=None: 9600 if np.allclose(d, vault_dna) else 10800,
        evaluate_panel_raw_fn=eval_raw,
        vault_guard_seeds=None,
        vault_confirm_lives=60,
        validation_benchmark_fn=val_bench,
        benchmark_interval_gens=100,
        mutate_fn=lambda d, scale="standard": d.copy(),
        crossover_fn=lambda a, b, mode="domain_block": a.copy(),
        load_state_fn=lambda: state,
        save_state_fn=save_stop,
        population_size=4,
        base_patience=1000,
        max_doom_patience=50000,
        num_islands=4,
        synapse_count=4,
    )
    fallback_seeds = (11, 22, 33, 44, 55)
    tms, raw = eng._eval_paired_guard([vault_dna, better_i0], fallback_seeds, None, eng.confirm_evaluate_fn, supports_crn=True)
    assert raw is not None and seen_seed_batches[-1] == fallback_seeds, "Expected _eval_paired_guard to use fallback_seeds when vault_guard_seeds=None"
    assert tms[1] > tms[0]

    try:
        eng.run()
    except SystemExit:
        pass
    rescue_saves = [p for p in saved if p.get("event_op") == "val_vault_rescue"]
    assert rescue_saves, "Expected periodic Watchdog Vault Rescue to fire with vault_guard_seeds=None"
    rp = rescue_saves[-1]
    assert np.allclose(rp["absolute_best_dna"], better_i0), "Expected stronger I0 to rescue Vault on fresh CRN panel"
    assert len(seen_seed_batches[-1]) == 60, f"Expected 60 fresh CRN rescue seeds, got {len(seen_seed_batches[-1])}"
    assert rp["force_vault_overwrite"] is True
    assert len(rp.get("hof_archive", [])) == 2, f"Expected HoF backfill + rescue to retain 2 niches, got {len(rp.get('hof_archive', []))}"
    print("  ✅ Fresh CRN paired guard & periodic Watchdog Vault Rescue worked without fixed vault_guard_seeds!")


if __name__ == "__main__":
    test_guard_seeds_disjoint_from_validation()
    test_non_contracting_domain_block_and_plastic_only_graft()
    test_hof_archive_and_epochal_one_way_migration()
    test_paired_se_guard_blocks_noisy_vault_overwrite_and_clamps_ceiling()
    test_synapse_only_cosine_ignores_large_physio_tail()
    test_fresh_crn_guard_and_periodic_rescue_without_fixed_seeds()
    print("\n🎉 ALL TRACK 1 & 2 GUARD, ARCHIVE & DIVERSITY TESTS PASSED!")
