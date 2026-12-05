#!/usr/bin/env python3
"""
One-time safe upgrade script to apply Ephrin/Wnt topographic developmental pre-wiring
to an existing Tier 3+ champion's CARD_VIS visual tracts while preserving 100% of
ancestral Motherboard synapses bit-for-bit.

Usage:
    python3 scripts/reseed_visual_tracts.py [--tier 3] [--species species_org_v11.json] [--force]
"""
import argparse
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
from core.curriculum import Curriculum
from core.genetics import seed_visual_topographic_tracts, _get_visual_domain_node_sets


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
        print("   Stop the headless runner first, then re-run scripts/reseed_visual_tracts.py.")
        return False


def _count_path(mat, src_nodes, dst_nodes):
    if not src_nodes or not dst_nodes:
        return 0
    sub = mat[np.ix_(sorted(src_nodes), sorted(dst_nodes))]
    return int(np.count_nonzero(sub))


def upgrade_dna_visual_tracts(dna, blueprint, curriculum, target_tier, seed=None):
    """Re-seeds ONLY CARD_VIS outgoing tracts on `dna`, preserving all non-visual weights bit-for-bit."""
    N = blueprint.num_neurons
    num_syn = N * N
    syn = dna[:num_syn].copy()
    physio = dna[num_syn:].copy()
    mat = syn.reshape((N, N))

    vsets = _get_visual_domain_node_sets(blueprint)
    card_vis_nodes = (
        vsets['ret_l'] | vsets['ret_r'] | vsets['sac_l'] | vsets['sac_r']
        | vsets['v1_l'] | vsets['v1_r'] | vsets['ssc_l'] | vsets['ssc_r']
    )

    rng = np.random.RandomState(int(seed) + 31337) if seed is not None else np.random.RandomState(31337)
    before_mat = mat.copy()

    seed_visual_topographic_tracts(
        mat, blueprint, curriculum, target_tier, rng=rng, nodes_subset=card_vis_nodes
    )

    # Enforce Anatomy, Retina Shield, Spatial r_max, and Tier masks ONLY on re-seeded CARD_VIS rows
    vis_rows = sorted(card_vis_nodes)
    anatomy_2d = blueprint.flat_anatomy_mask.reshape((N, N))
    mat[vis_rows, :] *= anatomy_2d[vis_rows, :]
    if hasattr(blueprint, 'idx_eye_l'):
        mat[vis_rows, blueprint.idx_eye_l : blueprint.idx_eye_l + 64] = 0.0
    if hasattr(blueprint, 'idx_eye_r'):
        mat[vis_rows, blueprint.idx_eye_r : blueprint.idx_eye_r + 64] = 0.0
    dist_2d = blueprint.distance_buffer.reshape((N, N))
    is_local_vis = (blueprint.neuron_type[vis_rows] == 0).reshape(-1, 1)
    vis_sub = mat[vis_rows, :]
    vis_sub[is_local_vis & (dist_2d[vis_rows, :] > blueprint.r_max)] = 0.0

    allowed_nodes = curriculum.get_all_unlocked_nodes_up_to(target_tier)
    allowed_mask = np.zeros(N, dtype=np.float64)
    if allowed_nodes:
        allowed_mask[allowed_nodes] = 1.0
    for r_i, node_id in enumerate(vis_rows):
        if allowed_mask[node_id] == 0.0:
            vis_sub[r_i, :] = 0.0
        else:
            vis_sub[r_i, :] *= allowed_mask
    mat[vis_rows, :] = vis_sub

    # Verify bit-for-bit preservation of all non-CARD_VIS outgoing rows
    non_vis_rows = sorted(set(range(N)) - card_vis_nodes)
    assert np.array_equal(before_mat[non_vis_rows, :], mat[non_vis_rows, :]), \
        "Motherboard/ancestral weights were unexpectedly modified!"

    return np.concatenate((mat.flatten(), physio)), before_mat, mat


def main():
    parser = argparse.ArgumentParser(description="Upgrade existing Tier 3+ champion visual tracts.")
    parser.add_argument("--tier", type=int, default=3, help="Curriculum tier to upgrade (default: 3)")
    parser.add_argument("--species", type=str, default="species_org_v11.json", help="Species blueprint JSON")
    parser.add_argument("--force", action="store_true", help="Proceed even if headless.lock is held")
    args = parser.parse_args()

    if not _check_headless_lock(force=args.force):
        sys.exit(1)

    npz_path = os.path.join(ROOT_DIR, "champions", f"tier_{args.tier}_best.npz")
    pkl_path = os.path.join(ROOT_DIR, "champions", f"tier_{args.tier}_state.pkl")
    if not os.path.exists(npz_path):
        print(f"❌ Champion archive not found: {npz_path}")
        sys.exit(1)

    # 1. Safe one-time backups
    for path in (npz_path, pkl_path):
        if os.path.exists(path):
            bak = path + ".pre_visual_reseed.bak"
            if not os.path.exists(bak):
                shutil.copy2(path, bak)
                print(f"💾 Backed up {os.path.basename(path)} -> {os.path.basename(bak)}")

    # 2. Load vault champion and blueprint
    npz_data = np.load(npz_path, allow_pickle=True)
    seed = int(npz_data["seed"]) if "seed" in npz_data.files else 42
    vault_score = int(npz_data["time"]) if "time" in npz_data.files else 0
    vault_dna = np.array(npz_data["weights"], dtype=np.float64)

    blueprint = OrganismBlueprint(os.path.join(ROOT_DIR, args.species), seed=seed)
    curriculum = Curriculum(blueprint, seed=seed)
    vsets = _get_visual_domain_node_sets(blueprint)

    upgraded_dna, before_mat, after_mat = upgrade_dna_visual_tracts(
        vault_dna, blueprint, curriculum, args.tier, seed=seed
    )

    # 3. Print clear synapse report
    paths = [
        ("RET_L -> SAC_L",  vsets['ret_l'], vsets['sac_l']),
        ("RET_L -> SSC_L",  vsets['ret_l'], vsets['ssc_l']),
        ("SAC_L -> V1_L",   vsets['sac_l'], vsets['v1_l']),
        ("V1_L  -> SSC_L",  vsets['v1_l'],  vsets['ssc_l']),
        ("SSC_L -> GEN3_L", vsets['ssc_l'], vsets['gen3_l']),
        ("SSC_L -> GEN3_R", vsets['ssc_l'], vsets['gen3_r']),
        ("SSC_R -> GEN3_R", vsets['ssc_r'], vsets['gen3_r']),
        ("SSC_R -> GEN3_L", vsets['ssc_r'], vsets['gen3_l']),
    ]
    print(f"\n🧬 Visual Tract Topographic Upgrade Report (Tier {args.tier}, Seed {seed}):")
    for label, s_set, d_set in paths:
        print(f"   {label:16s}: {_count_path(before_mat, s_set, d_set):4d} -> {_count_path(after_mat, s_set, d_set):4d} nonzero synapses")

    # 4. Save upgraded vault champion
    np.savez(npz_path, weights=upgraded_dna, time=vault_score, seed=seed)
    print(f"✅ Updated {npz_path} (ancestral Motherboard weights 100% preserved)")

    # 5. Upgrade active evolution state pickle if present
    if os.path.exists(pkl_path):
        with open(pkl_path, "rb") as f:
            state = pickle.load(f)

        gen = int(state.get("generation", 0))
        node_id = f"vis_upgrade_{gen}"
        # Re-anchor active lineage cleanly onto the upgraded vault champion so it doesn't stay on a degraded branch
        state["active_dna"] = upgraded_dna.copy()
        state["stagnation_counter"] = 0
        state["doom_counter"] = 0
        state["rollback_count"] = 0
        state["lineage_total"] = 0.0
        state["lineage_count"] = 0

        # Open a clean recalibration target (85% of prior vault ceiling) so CRN + vision can climb smoothly
        old_target = int(state.get("local_target_score", vault_score))
        new_target = max(1000, min(old_target, int(vault_score * 0.85))) if vault_score > 0 else old_target
        state["local_target_score"] = new_target
        state["best_score"] = new_target

        prev_node = state.get("current_node_id", "root")
        dot_nodes = list(state.get("dot_nodes", []))
        dot_edges = list(state.get("dot_edges", []))
        dot_nodes.append(
            f'"{node_id}" [label="Visual Tract Upgrade\\nGen {gen}\\nTarget {new_target}", fillcolor="deepskyblue"];'
        )
        dot_edges.append(f'"{prev_node}" -> "{node_id}";')
        state["dot_nodes"] = dot_nodes
        state["dot_edges"] = dot_edges
        state["current_node_id"] = node_id
        state["ancestry_stack"] = [(upgraded_dna.copy(), node_id, 0.0, new_target, new_target, 0)]

        with open(pkl_path, "wb") as f:
            pickle.dump(state, f)
        print(f"✅ Updated {pkl_path} (re-anchored active_dna to upgraded vault | Target: {old_target} -> {new_target})")


if __name__ == "__main__":
    main()
