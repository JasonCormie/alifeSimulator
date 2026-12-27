#!/usr/bin/env python3
"""Read-only evolutionary state analyzer for Tier X checkpoints (4-island aware)."""
import argparse
import os
import pickle
import numpy as np


def analyze_pickle(tier_id):
    state_file = f"champions/tier_{tier_id}_state.pkl"
    npz_file = f"champions/tier_{tier_id}_best.npz"

    if not os.path.exists(state_file):
        print(f"❌ Could not find {state_file}. Is Tier {tier_id} running?")
        return

    print("=" * 65)
    print(f"📊 EVOLUTIONARY STATE ANALYSIS: TIER {tier_id}")
    print("=" * 65)

    try:
        with open(state_file, "rb") as f:
            data = pickle.load(f)

        generation = data.get("generation", 0)
        stagnation_counter = data.get("stagnation_counter", 0)
        local_target = data.get("local_target_score", 0)
        local_best = data.get("best_score", 0)
        ceiling = data.get("absolute_ceiling_score", None)
        seed = data.get("seed", None)
        doom_counter = data.get("doom_counter", 0)
        rollback_count = data.get("rollback_count", 0)
        ancestry_stack = data.get("ancestry_stack", [])
        islands = data.get("islands", None)
        hof_archive = data.get("hof_archive", [])

        npz_score = 0
        if os.path.exists(npz_file):
            with np.load(npz_file) as npz_data:
                npz_score = int(npz_data["time"]) if "time" in npz_data else 0

        print("\n🟢 --- CURRENT VITALS ---")
        print(f"  Generation         : {generation}")
        print(f"  Lineage Seed       : {seed}")
        print(f"  Vault Peak (.npz)  : {npz_score} (state ceiling: {ceiling})")
        print(f"  Local Target / Best: {local_target} / {local_best}")
        print(f"  Stagnation / Doom  : {stagnation_counter} / {doom_counter} (rollbacks: {rollback_count})")
        print(f"  Hall of Fame Size  : {len(hof_archive)}")

        if isinstance(islands, list) and islands:
            print("\n🏝️ --- ISLAND STATUS ---")
            for isl in islands:
                i_id = isl.get("id", "?")
                role = isl.get("role", "unknown")
                i_best = isl.get("local_best_score", isl.get("best_score", 0))
                i_tgt = isl.get("local_target_score", 0)
                i_stag = isl.get("stagnation_counter", 0)
                i_node = isl.get("node_id", isl.get("current_node_id", "?"))
                print(
                    f"  I{i_id} [{role:<10}] | Node: {i_node:<22} | "
                    f"Best: {i_best:>7} | Target: {i_tgt:>7} | Stag: {i_stag}"
                )

        print("\n📈 --- HISTORICAL TRENDS ---")
        print(f"  Ancestry Depth     : {len(ancestry_stack)}")
        print(f"  DOT Nodes / Edges  : {len(data.get('dot_nodes', []))} / {len(data.get('dot_edges', []))}")
        print("=" * 65)

    except Exception as e:
        print(f"Error parsing state: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Read-only analyzer for Tier X evolutionary state.")
    parser.add_argument("--tier", type=int, default=6, help="The Curriculum Tier to analyze.")
    args = parser.parse_args()
    analyze_pickle(args.tier)
