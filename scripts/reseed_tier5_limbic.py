#!/usr/bin/env python3
"""
Safe upgrade script to seed innate predator-detection limbic scaffolds
(SMELL_BIRD/mSC -> BLA -> CeA + local AMYGDALA interneurons) onto an existing Tier 5+
champion while preserving 100% of ancestral Tier 0..4 synapses bit-for-bit and
re-anchoring drifted core islands onto the upgraded Vault.

Usage:
    python3 scripts/reseed_tier5_limbic.py [--tier 5] [--species species_org_v12.json] [--dry-run] [--no-reanchor-islands] [--force]
"""
import argparse
import datetime
import fcntl
import os
import pickle
import shutil
import sys
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from models.organism import OrganismBlueprint
from models.environment import EnvironmentBlueprint
from core.curriculum import Curriculum
from core.genetics import (
    seed_limbic_predator_tracts,
    _get_limbic_and_intero_node_sets,
    mutate_dna,
    randomize_new_tier_nodes,
)
from systems import state_manager
from systems.simulator import WormEnvironment


def _check_headless_lock(force=False):
    lock_path = os.path.join(ROOT_DIR, "headless.lock")
    if not os.path.exists(lock_path):
        return True
    f = open(lock_path, "a+")
    try:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        f.close()
        return True
    except BlockingIOError:
        f.close()
        if force:
            print("⚠️ Warning: headless.lock is currently held, proceeding due to --force.")
            return True
        print("❌ Aborting: headless evolution process currently holds headless.lock.")
        print("   Stop the headless runner first, then re-run scripts/reseed_tier5_limbic.py.")
        return False


def _count_path(mat, src_nodes, dst_nodes):
    if not src_nodes or not dst_nodes:
        return 0
    sub = mat[np.ix_(sorted(src_nodes), sorted(dst_nodes))]
    return int(np.count_nonzero(sub))


def upgrade_dna_limbic_tracts(dna, blueprint, curriculum, target_tier, seed=None):
    """
    Seeds innate SMELL_BIRD/mSC -> BLA -> CeA (+ AMYGDALA) scaffolds strictly into
    empty BBB-allowed Tier 5+ slots on `dna`, preserving 100% of ancestral Tier 0..(tier-1) synapses.
    """
    N = blueprint.num_neurons
    num_syn = N * N
    syn = np.array(dna[:num_syn], dtype=np.float64, copy=True)
    physio = np.array(dna[num_syn:], dtype=np.float64, copy=True)
    if len(physio) < len(blueprint.physio_start):
        physio = np.concatenate((physio, blueprint.physio_start[len(physio):].copy()))

    mat = syn.reshape((N, N))
    before_mat = mat.copy()

    rng = np.random.RandomState(int(seed) + 51515) if seed is not None else np.random.RandomState(51515)
    seed_limbic_predator_tracts(
        mat, blueprint, curriculum, target_tier, rng=rng, only_empty=True
    )

    # Enforce Dale's Principle, BBB anatomy mask, grey-matter r_max, and active tier mask on changed entries
    changed = (mat != before_mat)
    if np.any(changed):
        signs_2d = blueprint.node_signs.reshape((N, 1))
        pos_rows = signs_2d > 0.0
        neg_rows = signs_2d < 0.0
        mat = np.where(pos_rows, np.clip(mat, 0.0, 2.0), np.where(neg_rows, np.clip(mat, -2.0, 0.0), 0.0))

        anatomy_2d = blueprint.flat_anatomy_mask.reshape((N, N))
        mat *= anatomy_2d

        if hasattr(blueprint, 'idx_eye_l'):
            mat[:, blueprint.idx_eye_l : blueprint.idx_eye_l + 64] = 0.0
        if hasattr(blueprint, 'idx_eye_r'):
            mat[:, blueprint.idx_eye_r : blueprint.idx_eye_r + 64] = 0.0

        dist_2d = blueprint.distance_buffer.reshape((N, N))
        is_local = (blueprint.neuron_type == 0).reshape((N, 1))
        mat[is_local & (dist_2d > blueprint.r_max)] = 0.0

        allowed_nodes = curriculum.get_all_unlocked_nodes_up_to(target_tier)
        tier_mask_2d = np.zeros((N, N), dtype=np.float64)
        if allowed_nodes:
            tier_mask_2d[np.ix_(allowed_nodes, allowed_nodes)] = 1.0
        mat *= tier_mask_2d

    # Strict safety invariant: ancestral Tier 0..(target_tier - 1) old->old synapses MUST remain bit-for-bit intact!
    if target_tier > 0:
        anc = curriculum.get_all_unlocked_nodes_up_to(target_tier - 1)
        if anc:
            assert np.array_equal(before_mat[np.ix_(anc, anc)], mat[np.ix_(anc, anc)]), (
                f"CRITICAL: Ancestral Tier 0..{target_tier - 1} (old -> old) synapses were modified!"
            )

    return np.concatenate((mat.flatten(), physio)), before_mat, mat


def main():
    parser = argparse.ArgumentParser(description="Seed innate predator-detection limbic tracts onto Tier 5+ Vault.")
    parser.add_argument("--tier", type=int, default=5, help="Curriculum tier to upgrade (default: 5)")
    parser.add_argument("--species", type=str, default="species_org_v12.json", help="Species blueprint JSON")
    parser.add_argument("--seed", type=int, default=None, help="Lineage seed override (default: from .npz / state_manager)")
    parser.add_argument("--dry-run", action="store_true", help="Inspect synapse deltas without modifying files")
    parser.add_argument("--no-reanchor-islands", action="store_true", help="Keep current island DNAs untouched (only seed Vault)")
    parser.add_argument("--from-backup", type=str, default=None, help="Restore Vault weights/score/seed from a specific backup .npz before reseeding (Option A recovery)")
    parser.add_argument("--diversify-islands", action="store_true", help="Seed I1/I2/I3 with standard/macro/wasteland perturbations instead of identical clones")
    parser.add_argument("--clean-from-prev-tier", action="store_true", help="Cleanly initialize Tier T Gen 1 from champions/tier_{T-1}_best.npz (backups existing Tier T files)")
    parser.add_argument("--force", action="store_true", help="Proceed even if headless.lock is held")
    args = parser.parse_args()

    if not args.dry_run and not _check_headless_lock(force=args.force):
        sys.exit(1)

    champions_dir = os.path.join(ROOT_DIR, "champions")
    history_dir = os.path.join(ROOT_DIR, "history")
    npz_path = os.path.join(champions_dir, f"tier_{args.tier}_best.npz")
    pkl_path = os.path.join(champions_dir, f"tier_{args.tier}_state.pkl")
    dot_path = os.path.join(champions_dir, f"tier_{args.tier}_lineage.dot")

    if args.clean_from_prev_tier:
        if args.tier < 1:
            print("❌ --clean-from-prev-tier requires --tier >= 1")
            sys.exit(1)
        prev_npz = os.path.join(champions_dir, f"tier_{args.tier - 1}_best.npz")
        if not os.path.exists(prev_npz):
            print(f"❌ Previous-tier champion archive not found: {prev_npz}")
            sys.exit(1)
        prev_data = np.load(prev_npz, allow_pickle=True)
        seed = int(args.seed) if args.seed is not None else (
            int(prev_data["seed"]) if "seed" in prev_data.files else state_manager.resolve_lineage_seed(args.tier, species_path=args.species)
        )
        prev_dna = np.array(prev_data["weights"], dtype=np.float64)
        blueprint = OrganismBlueprint(os.path.join(ROOT_DIR, args.species), seed=seed)
        curriculum = Curriculum(blueprint, seed=seed)
        active_tier = curriculum.get_tier(args.tier)
        lsets = _get_limbic_and_intero_node_sets(blueprint)

        clean_dna = randomize_new_tier_nodes(prev_dna, args.tier, blueprint, curriculum, seed=seed)
        N = blueprint.num_neurons
        num_syn = N * N
        before_mat = prev_dna[:num_syn].reshape((N, N))
        after_mat = clean_dna[:num_syn].reshape((N, N))
        anc = curriculum.get_all_unlocked_nodes_up_to(args.tier - 1)
        assert np.array_equal(before_mat[np.ix_(anc, anc)], after_mat[np.ix_(anc, anc)]), (
            f"CRITICAL: Ancestral Tier 0..{args.tier - 1} (old -> old) synapses were modified!"
        )

        # Compute plastic synapse L1
        allowed_nodes = curriculum.get_all_unlocked_nodes_up_to(args.tier)
        allowed_m = np.zeros(N, dtype=bool)
        allowed_m[allowed_nodes] = True
        plastic_m = np.zeros(N, dtype=bool)
        plastic_m[active_tier.unlocked_nodes] = True
        dist_2d = blueprint.distance_buffer.reshape((N, N))
        is_local = (blueprint.neuron_type == 0).reshape((N, 1))
        plastic_2d = (
            np.outer(allowed_m, allowed_m)
            & (blueprint.flat_anatomy_mask.reshape((N, N)) > 0.0)
            & (~(is_local & (dist_2d > blueprint.r_max)))
            & (plastic_m[:, None] | plastic_m[None, :])
        )
        if hasattr(blueprint, "idx_eye_l") and 0 <= blueprint.idx_eye_l < N:
            plastic_2d[:, blueprint.idx_eye_l : blueprint.idx_eye_l + 64] = False
        if hasattr(blueprint, "idx_eye_r") and 0 <= blueprint.idx_eye_r < N:
            plastic_2d[:, blueprint.idx_eye_r : blueprint.idx_eye_r + 64] = False
        plastic_l1 = float(np.sum(np.abs(after_mat[plastic_2d])))

        # Report limbic scaffold counts
        amy_only_l = lsets['amy_l'] - lsets['bla_l'] - lsets['cea_l']
        amy_only_r = lsets['amy_r'] - lsets['bla_r'] - lsets['cea_r']
        paths = [
            ("SMELL_BIRD_L -> BLA_L", lsets['smell_bird_l'], lsets['bla_l']),
            ("SMELL_BIRD_R -> BLA_R", lsets['smell_bird_r'], lsets['bla_r']),
            ("mSC_L -> BLA_L",        lsets['msc_l'],        lsets['bla_l']),
            ("mSC_R -> BLA_R",        lsets['msc_r'],        lsets['bla_r']),
            ("BLA_L -> CEA_L",        lsets['bla_l'],        lsets['cea_l']),
            ("BLA_R -> CEA_R",        lsets['bla_r'],        lsets['cea_r']),
            ("BLA_L -> AMY_L",        lsets['bla_l'],        amy_only_l),
            ("BLA_R -> AMY_R",        lsets['bla_r'],        amy_only_r),
            ("AMY_L -> CEA_L",        amy_only_l,            lsets['cea_l']),
            ("AMY_R -> CEA_R",        amy_only_r,            lsets['cea_r']),
        ]
        print(f"\n🧬 Clean Tier {args.tier} Init from {os.path.basename(prev_npz)} (Seed {seed}):")
        for label, s_set, d_set in paths:
            print(f"   {label:22s}: {_count_path(before_mat, s_set, d_set):4d} -> {_count_path(after_mat, s_set, d_set):4d} nonzero")
        print(f"   Total nonzero synapses : {int(np.count_nonzero(before_mat))} -> {int(np.count_nonzero(after_mat))}")
        print(f"   New plastic L1 norm    : {plastic_l1:.2f}")
        print(f"   Ancestral Tier 0..{args.tier - 1} old->old delta: 0 synapses modified (verified bit-exact)")

        # Evaluate 60-seed CRN baseline score strictly disjoint from unseen VALIDATION_SEEDS
        eval_seeds = state_manager.generate_vault_guard_seeds(seed, args.tier, count=60)
        env_bp = EnvironmentBlueprint(width=900.0, height=800.0, num_foods=25, num_birds=active_tier.num_birds)
        # Warm up Numba JIT single-threaded once before parallel evaluation
        _warm_env = WormEnvironment(clean_dna, blueprint, curriculum, starting_yolk=active_tier.starting_yolk, env_blueprint=env_bp, curriculum_tier=args.tier)
        _warm_env.reset(dna=clean_dna, starting_yolk=active_tier.starting_yolk, curriculum_tier=args.tier, life_seed=int(eval_seeds[0]))
        _warm_first_sc = int(_warm_env.evaluate_life(diag_logger=None))
        _warm_first_egg = int(getattr(_warm_env, "last_matured_eggs_count", 0))

        import threading
        from concurrent.futures import ThreadPoolExecutor
        import multiprocessing as _mp
        _tls = threading.local()

        def _eval_one_guard(s_ev):
            e = getattr(_tls, "env", None)
            if e is None:
                e_bp = EnvironmentBlueprint(width=900.0, height=800.0, num_foods=25, num_birds=active_tier.num_birds)
                e = WormEnvironment(clean_dna, blueprint, curriculum, starting_yolk=active_tier.starting_yolk, env_blueprint=e_bp, curriculum_tier=args.tier)
                _tls.env = e
            e.reset(dna=clean_dna, starting_yolk=active_tier.starting_yolk, curriculum_tier=args.tier, life_seed=int(s_ev))
            return int(e.evaluate_life(diag_logger=None)), int(getattr(e, "last_matured_eggs_count", 0))

        with ThreadPoolExecutor(max_workers=max(1, _mp.cpu_count())) as _pool:
            _rest = list(_pool.map(_eval_one_guard, eval_seeds[1:]))
        base_scores = [_warm_first_sc] + [r[0] for r in _rest]
        base_eggs = sum(1 for e in ([_warm_first_egg] + [r[1] for r in _rest]) if e > 0)
        base_scores_sorted = sorted(base_scores)
        trim_k = 2 if len(base_scores_sorted) >= 40 else 1
        init_score = (
            int(round(float(np.mean(base_scores_sorted[trim_k:-trim_k]))))
            if len(base_scores_sorted) > (2 * trim_k)
            else int(round(float(np.mean(base_scores_sorted))))
        )
        print(f"   Initial 60-seed disjoint Guard CRN baseline: {init_score} (eggs={base_eggs}/60 lives, min={base_scores_sorted[0]}, max={base_scores_sorted[-1]})")

        if args.dry_run:
            print("\n🔍 Dry-run complete; no files were modified.")
            return

        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        for path in (npz_path, pkl_path, dot_path):
            if os.path.exists(path):
                bak = f"{path}.pre_3pillar_{stamp}.bak"
                shutil.copy2(path, bak)
                print(f"💾 Backed up {os.path.basename(path)} -> {os.path.basename(bak)}")
        if os.path.isdir(history_dir):
            for fname in sorted(os.listdir(history_dir)):
                if f"tier_{args.tier}" in fname and fname.endswith(".csv"):
                    src_csv = os.path.join(history_dir, fname)
                    bak_csv = f"{src_csv}.pre_3pillar_{stamp}.bak"
                    shutil.move(src_csv, bak_csv)
                    print(f"💾 Archived {fname} -> {os.path.basename(bak_csv)}")

        tmp_npz = npz_path + ".tmp.npz"
        np.savez(tmp_npz, weights=clean_dna, time=init_score, seed=seed)
        os.replace(tmp_npz, npz_path)
        print(f"✅ Wrote clean {npz_path}")

        # Build 4 fresh Gen 1 islands
        dot_nodes = []
        dot_edges = []
        root_id = f"clean_root_t{args.tier}_g1"
        dot_nodes.append(
            f'"{root_id}" [shape=box, label="CLEAN T{args.tier} SEED (from T{args.tier-1})\\nGen 1 | Score {init_score}", fillcolor="gold", penwidth=2.0];'
        )
        island_specs = [
            (0, "elite", None, 1.00, "lightgreen"),
            (1, "branch_a", "standard", 0.95, "lightskyblue"),
            (2, "branch_b", "macro", 0.90, "khaki"),
            (3, "wasteland", "wasteland", 0.75, "plum"),
        ]
        islands = []
        for idx, role, scale, tgt_mult, fill in island_specs:
            if scale is None or (not args.diversify_islands and role != "wasteland"):
                isl_dna = clean_dna.copy()
            else:
                isl_dna = mutate_dna(clean_dna, blueprint, curriculum, args.tier, scale=scale)
            isl_tgt = max(200, int(round(init_score * tgt_mult)))
            isl_best = isl_tgt if role != "wasteland" else 0
            nid = f"i{idx}_seed_1"
            dot_nodes.append(f'"{nid}" [shape=box, label="I{idx}:{role.upper()} Seed\\nGen 1 | Target {isl_tgt}", fillcolor="{fill}"];')
            dot_edges.append(f'"{root_id}" -> "{nid}" [label="seed", style=dashed, color="gray40"];')
            anc_stack = [] if role == "wasteland" else [(isl_dna.copy(), nid, 0.0, isl_tgt, isl_best, 0)]
            isl_l1 = float(np.sum(np.abs(isl_dna[:num_syn].reshape((N, N))[plastic_2d])))
            islands.append({
                "id": idx,
                "role": role,
                "dna": isl_dna,
                "local_target_score": isl_tgt,
                "local_best_score": isl_best,
                "peak_target_since_rollback": isl_tgt,
                "drift_steps_since_anchor": 0,
                "stagnation_counter": 0.0,
                "rollback_count": 0,
                "age": 0,
                "node_id": nid,
                "lineage_total": 0.0,
                "lineage_count": 0,
                "dieoff_strikes": 0,
                "ancestry_stack": anc_stack,
                "anchor_dna": isl_dna.copy(),
                "accepts_since_anchor": 0,
                "gens_since_anchor": 0,
                "turrigiano_counter": 0,
                "anchor_plastic_l1": isl_l1,
            })

        elite = islands[0]
        state = {
            "generation": 1,
            "local_target_score": int(elite["local_target_score"]),
            "local_best_score": int(elite["local_best_score"]),
            "best_score": int(init_score),
            "absolute_ceiling_score": int(init_score),
            "absolute_best_dna": clean_dna.copy(),
            "active_dna": clean_dna.copy(),
            "doom_counter": 0,
            "dethrone_streak": 0,
            "island_wave_idx": 0,
            "last_benchmark_gen": 0,
            "stagnation_counter": 0.0,
            "rollback_count": 0,
            "lineage_total": 0.0,
            "lineage_count": 0,
            "current_node_id": elite["node_id"],
            "ancestry_stack": list(elite["ancestry_stack"]),
            "dot_nodes": dot_nodes,
            "dot_edges": dot_edges,
            "islands": islands,
            "hof_archive": [{
                "dna": clean_dna.copy(),
                "node_id": elite["node_id"],
                "score": int(init_score),
                "gen": 1,
            }],
        }
        tmp_pkl = pkl_path + ".tmp"
        with open(tmp_pkl, "wb") as f:
            pickle.dump(state, f)
        os.replace(tmp_pkl, pkl_path)
        print(f"✅ Wrote clean {pkl_path}")
        state_manager._write_lineage_dot(dot_path, dot_nodes, dot_edges, islands=islands)
        print(f"✅ Regenerated {dot_path}")
        return
    source_npz_path = args.from_backup if args.from_backup else npz_path
    if not os.path.exists(source_npz_path):
        print(f"❌ Champion archive not found: {source_npz_path}")
        sys.exit(1)

    npz_data = np.load(source_npz_path, allow_pickle=True)
    seed = int(args.seed) if args.seed is not None else (
        int(npz_data["seed"]) if "seed" in npz_data.files else state_manager.resolve_lineage_seed(args.tier, species_path=args.species)
    )
    vault_score = int(npz_data["time"]) if "time" in npz_data.files else 0
    vault_dna = np.array(npz_data["weights"], dtype=np.float64)

    blueprint = OrganismBlueprint(os.path.join(ROOT_DIR, args.species), seed=seed)
    curriculum = Curriculum(blueprint, seed=seed)
    lsets = _get_limbic_and_intero_node_sets(blueprint)

    upgraded_dna, before_mat, after_mat = upgrade_dna_limbic_tracts(
        vault_dna, blueprint, curriculum, args.tier, seed=seed
    )

    amy_only_l = lsets['amy_l'] - lsets['bla_l'] - lsets['cea_l']
    amy_only_r = lsets['amy_r'] - lsets['bla_r'] - lsets['cea_r']
    paths = [
        ("SMELL_BIRD_L -> BLA_L", lsets['smell_bird_l'], lsets['bla_l']),
        ("SMELL_BIRD_R -> BLA_R", lsets['smell_bird_r'], lsets['bla_r']),
        ("mSC_L -> BLA_L",        lsets['msc_l'],        lsets['bla_l']),
        ("mSC_R -> BLA_R",        lsets['msc_r'],        lsets['bla_r']),
        ("BLA_L -> CEA_L",        lsets['bla_l'],        lsets['cea_l']),
        ("BLA_R -> CEA_R",        lsets['bla_r'],        lsets['cea_r']),
        ("BLA_L -> AMY_L",        lsets['bla_l'],        amy_only_l),
        ("BLA_R -> AMY_R",        lsets['bla_r'],        amy_only_r),
        ("AMY_L -> CEA_L",        amy_only_l,            lsets['cea_l']),
        ("AMY_R -> CEA_R",        amy_only_r,            lsets['cea_r']),
    ]
    before_nz = int(np.count_nonzero(before_mat))
    after_nz = int(np.count_nonzero(after_mat))
    print(f"\n🧬 Tier {args.tier} Limbic Predator Scaffold Report (Seed {seed}, Vault Score {vault_score}):")
    for label, s_set, d_set in paths:
        print(f"   {label:22s}: {_count_path(before_mat, s_set, d_set):4d} -> {_count_path(after_mat, s_set, d_set):4d} nonzero")
    print(f"   Total nonzero synapses : {before_nz} -> {after_nz} (+{after_nz - before_nz})")
    print(f"   Ancestral Tier 0..{max(0, args.tier - 1)} old->old delta: 0 synapses modified (verified bit-exact)")

    if args.dry_run:
        print("\n🔍 Dry-run complete; no files were modified.")
        return

    # 1. Timestamped backups before touching disk state
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    bak_tag = "pre_option_a" if args.from_backup else "pre_limbic_reseed"
    for path in (npz_path, pkl_path, dot_path):
        if os.path.exists(path):
            bak = f"{path}.{bak_tag}_{stamp}.bak"
            shutil.copy2(path, bak)
            print(f"💾 Backed up {os.path.basename(path)} -> {os.path.basename(bak)}")

    # 2. Atomic write of upgraded Vault .npz
    tmp_npz = npz_path + ".tmp.npz"
    np.savez(tmp_npz, weights=upgraded_dna, time=vault_score, seed=seed)
    os.replace(tmp_npz, npz_path)
    print(f"✅ Updated {npz_path}")

    # 3. Update multi-island state pickle & regenerate DOT graph
    if os.path.exists(pkl_path):
        with open(pkl_path, "rb") as f:
            state = pickle.load(f)

        gen = int(state.get("generation", 0))
        if args.from_backup:
            vault_ceil = int(vault_score)
            state["absolute_ceiling_score"] = vault_ceil
        else:
            vault_ceil = int(state.get("absolute_ceiling_score", vault_score) or vault_score)
        state["absolute_best_dna"] = upgraded_dna.copy()
        state["active_dna"] = upgraded_dna.copy()
        state["last_benchmark_gen"] = 0  # Trigger immediate val_init & Option A CV calibration on restart

        dot_nodes = list(state.get("dot_nodes", []))
        dot_edges = list(state.get("dot_edges", []))
        islands = state.get("islands")

        if not args.no_reanchor_islands and isinstance(islands, list) and len(islands) > 0:
            state["doom_counter"] = 0
            state["dethrone_streak"] = 0
            state["island_wave_idx"] = 0
            for isl in islands:
                role = isl.get("role", "elite")
                if role == "wasteland":
                    if not (args.from_backup or args.diversify_islands):
                        continue  # Preserve I3 wasteland diversity on non-recovery reseeds
                    isl_dna = mutate_dna(upgraded_dna, blueprint, curriculum, args.tier, scale="wasteland")
                    new_tgt = max(200, int(round(vault_ceil * 0.75)))
                    new_best = 0
                    old_nid = isl.get("node_id", "root")
                    new_nid = f"option_a_i{isl['id']}_{gen}"
                    isl["dna"] = isl_dna
                    isl["local_target_score"] = new_tgt
                    isl["local_best_score"] = new_best
                    isl["peak_target_since_rollback"] = new_tgt
                    isl["drift_steps_since_anchor"] = 0
                    isl["stagnation_counter"] = 0.0
                    isl["rollback_count"] = 0
                    isl["dieoff_strikes"] = 0
                    isl["lineage_total"] = 0.0
                    isl["lineage_count"] = 0
                    isl["age"] = 0
                    isl["node_id"] = new_nid
                    isl["ancestry_stack"] = []
                    dot_nodes.append(
                        f'"{new_nid}" [shape=box, label="OPTION A [I{isl["id"]}:WASTE]\\nGen {gen}\\nTarget {new_tgt}", fillcolor="plum", color="seagreen", penwidth=2.0];'
                    )
                    dot_edges.append(
                        f'"{old_nid}" -> "{new_nid}" [label="reseed", style=dashed, color="seagreen", fontcolor="seagreen"];'
                    )
                    continue
                if role == "elite":
                    isl_dna = upgraded_dna.copy()
                    new_tgt = int(vault_ceil)
                    new_best = int(vault_ceil) if args.from_backup else max(int(isl.get("local_best_score", vault_ceil) or vault_ceil), int(vault_ceil))
                    fill = "lightgreen"
                elif role == "branch_a":
                    isl_dna = mutate_dna(upgraded_dna, blueprint, curriculum, args.tier, scale="standard") if (args.from_backup or args.diversify_islands) else upgraded_dna.copy()
                    new_tgt = max(200, int(round(vault_ceil * 0.95)))
                    new_best = new_tgt
                    fill = "lightskyblue"
                else:
                    isl_dna = mutate_dna(upgraded_dna, blueprint, curriculum, args.tier, scale="macro") if (args.from_backup or args.diversify_islands) else upgraded_dna.copy()
                    new_tgt = max(200, int(round(vault_ceil * 0.90)))
                    new_best = new_tgt
                    fill = "khaki"

                old_nid = isl.get("node_id", "root")
                prefix = "option_a" if args.from_backup else "limbic_reseed"
                tag_lbl = "OPTION A" if args.from_backup else "LIMBIC RESEED"
                new_nid = f"{prefix}_i{isl['id']}_{gen}"
                isl["dna"] = isl_dna
                isl["local_target_score"] = new_tgt
                isl["local_best_score"] = new_best
                isl["peak_target_since_rollback"] = new_tgt
                isl["drift_steps_since_anchor"] = 0
                isl["stagnation_counter"] = 0.0
                isl["rollback_count"] = 0
                isl["dieoff_strikes"] = 0
                isl["lineage_total"] = 0.0
                isl["lineage_count"] = 0
                isl["age"] = 0
                isl["node_id"] = new_nid
                isl["ancestry_stack"] = [(isl_dna.copy(), new_nid, 0.0, new_tgt, new_best, 0)]

                dot_nodes.append(
                    f'"{new_nid}" [shape=box, label="{tag_lbl} [I{isl["id"]}:{role.upper()}]\\nGen {gen}\\nTarget {new_tgt}", fillcolor="{fill}", color="seagreen", penwidth=2.0];'
                )
                dot_edges.append(
                    f'"{old_nid}" -> "{new_nid}" [label="reseed", style=dashed, color="seagreen", fontcolor="seagreen"];'
                )

            elite = islands[0]
            state["hof_archive"] = [{
                "dna": upgraded_dna.copy(),
                "node_id": elite["node_id"],
                "score": int(vault_ceil),
                "gen": int(gen),
            }]
            state["current_node_id"] = elite["node_id"]
            state["local_target_score"] = int(elite["local_target_score"])
            state["local_best_score"] = int(elite["local_best_score"])
            state["best_score"] = int(elite["local_target_score"])
            state["stagnation_counter"] = 0.0
            state["rollback_count"] = 0
            state["lineage_total"] = 0.0
            state["lineage_count"] = 0
            state["ancestry_stack"] = list(elite["ancestry_stack"])

        state["dot_nodes"] = dot_nodes
        state["dot_edges"] = dot_edges

        tmp_pkl = pkl_path + ".tmp"
        with open(tmp_pkl, "wb") as f:
            pickle.dump(state, f)
        os.replace(tmp_pkl, pkl_path)
        print(f"✅ Updated {pkl_path} (last_benchmark_gen=0, core islands re-anchored={not args.no_reanchor_islands})")

        state_manager._write_lineage_dot(dot_path, dot_nodes, dot_edges, islands=islands)
        print(f"✅ Regenerated {dot_path}")


if __name__ == "__main__":
    main()
