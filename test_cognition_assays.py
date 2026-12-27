#!/usr/bin/env python3
"""
Standalone verification suite for Priority 2 bench_cognition.py assays.
Runs directly via `python3 test_cognition_assays.py` (no pytest).
"""

import math
import numpy as np

from bench_cognition import (
    HIPP_DOMAIN_NAMES,
    _get_domain_nodes,
    _make_severed_blueprint,
    _run_aversion_regime,
    evaluate_life_configurable,
    load_subject_genome,
    make_arena_blueprint,
    run_assay_2_occlusion,
    run_assay_4_threat_recovery,
)
from core.curriculum import Curriculum
from core.genetics import generate_dna
from models.organism import OrganismBlueprint
from systems.simulator import WormEnvironment


def _make_subject():
    bp = OrganismBlueprint("species_org_v11.json", seed=42)
    curr = Curriculum(blueprint=bp, seed=42)
    dna = generate_dna(bp, curr, target_tier=6, seed=42)
    return {
        "dna": dna,
        "bp": bp,
        "curr": curr,
        "tier": 6,
        "lineage_seed": 42,
        "label": "synthetic_t6_seed42",
        "recorded_score": 0,
    }


def test_1_evaluator_bit_parity():
    print("--- Test 1: evaluate_life_configurable Bit-Parity ---")
    sub = _make_subject()
    bp, curr, dna = sub["bp"], sub["curr"], sub["dna"]
    tier = sub["tier"]
    active_tier = curr.get_tier(tier)
    env_bp = make_arena_blueprint(active_tier)

    env1 = WormEnvironment(dna, bp, curr, starting_yolk=active_tier.starting_yolk, env_blueprint=env_bp, curriculum_tier=tier)
    env2 = WormEnvironment(dna, bp, curr, starting_yolk=active_tier.starting_yolk, env_blueprint=env_bp, curriculum_tier=tier)
    env1.reset(dna=dna, starting_yolk=active_tier.starting_yolk, curriculum_tier=tier, life_seed=777)
    env2.reset(dna=dna, starting_yolk=active_tier.starting_yolk, curriculum_tier=tier, life_seed=777)

    s_ref = env1.evaluate_life(max_frames=600)
    s_cfg = evaluate_life_configurable(env2, max_frames=600)
    assert s_ref == s_cfg, f"Score mismatch: ref={s_ref} vs cfg={s_cfg}"
    assert np.array_equal(env1.weights, env2.weights), "Weights diverged!"
    assert np.array_equal(env1.activations, env2.activations), "Activations diverged!"
    print(f"  ✅ Bit-identical parity verified (score={s_cfg}, frames={env2.frames_lived}).")


def test_2_iso_metabolic_lesion_integrity():
    print("--- Test 2: Iso-Metabolic HIPP_OUTPUT_SEVERED Integrity ---")
    sub = _make_subject()
    bp, curr, dna = sub["bp"], sub["curr"], sub["dna"]
    tier = sub["tier"]
    dna_orig = dna.copy()
    hipp_nodes, _ = _get_domain_nodes(bp, HIPP_DOMAIN_NAMES)
    hipp_set = set(hipp_nodes)
    ext_dst = np.asarray([j for j in range(bp.num_neurons) if j not in hipp_set], dtype=np.int32)
    hipp_arr = np.asarray(hipp_nodes, dtype=np.int32)

    bp_cut = _make_severed_blueprint(bp, hipp_nodes, dst_exclude_set=hipp_set)
    active_tier = curr.get_tier(tier)
    env = WormEnvironment(dna, bp_cut, curr, starting_yolk=active_tier.starting_yolk, env_blueprint=make_arena_blueprint(active_tier), curriculum_tier=tier)
    env.reset(dna=dna, starting_yolk=active_tier.starting_yolk, curriculum_tier=tier, life_seed=888)

    w2 = env.weights.reshape((bp.num_neurons, bp.num_neurons))
    assert float(np.sum(np.abs(w2[np.ix_(hipp_arr, ext_dst)]))) == 0.0, "Non-zero Hipp->ext weights at reset!"

    evaluate_life_configurable(env, max_frames=400)
    assert float(np.sum(np.abs(w2[np.ix_(hipp_arr, ext_dst)]))) == 0.0, "Hipp->ext weights leaked during simulation!"
    assert np.array_equal(dna, dna_orig), "Input DNA was mutated!"
    assert int(np.sum(env.allowed_node_mask[hipp_arr])) > 0, "Hippocampal nodes must remain allowed (iso-metabolic)!"
    print(f"  ✅ Iso-metabolic sever verified ({len(hipp_nodes)} CORE1/2/3 nodes live, 0 external efferents).")


def test_3_occlusion_and_threat_recovery():
    print("--- Test 3: Occlusion & Threat-Interruption Assays (NaN-Free & Counterbalanced) ---")
    sub = _make_subject()
    a2 = run_assay_2_occlusion(sub)
    assert a2["n_trials"] == 24
    for cond, hmap in a2["conditions"].items():
        for h in ("40", "80", "120"):
            for k, v in hmap[h].items():
                assert math.isfinite(v), f"Non-finite {cond}@{h}.{k}={v}"

    a4 = run_assay_4_threat_recovery(sub)
    assert a4["n_trials"] == 24
    for cond, vals in a4["conditions"].items():
        for k, v in vals.items():
            assert math.isfinite(v), f"Non-finite {cond}.{k}={v}"
    print(f"  ✅ Assay 2 ({a2['elapsed_s']:.2f}s) & Assay 4 ({a4['elapsed_s']:.2f}s) verified NaN-free.")


def test_4_conditioned_aversion_and_nrem_shy():
    print("--- Test 4: One-Shot Conditioned Aversion Specificity & NREM SHY Engagement ---")
    sub = _make_subject()
    res = _run_aversion_regime(sub, worm_lr_override=0.05)
    assert res["mean_nrem_frames"] > 100.0, f"Expected NREM > 100f during 300f sleep window, got {res['mean_nrem_frames']}"
    assert res["pre_sleep"]["assoc_weight_div_l1"] > 0.0, "Expected non-zero PAIRED vs UNPAIRED associative weight divergence!"
    assert math.isfinite(res["post_sleep"]["engram_retention_pct"])
    assert math.isfinite(res["pre_sleep"]["delta_avoid_deg"])
    assert math.isfinite(res["post_sleep"]["delta_avoid_deg"])
    print(
        f"  ✅ Aversion verified (NREM={res['mean_nrem_frames']:.0f}f, "
        f"||ΔW||1 pre={res['pre_sleep']['assoc_weight_div_l1']:.3f} -> post={res['post_sleep']['assoc_weight_div_l1']:.3f}, "
        f"ret={res['post_sleep']['engram_retention_pct']:.1f}%)."
    )


if __name__ == "__main__":
    test_1_evaluator_bit_parity()
    test_2_iso_metabolic_lesion_integrity()
    test_3_occlusion_and_threat_recovery()
    test_4_conditioned_aversion_and_nrem_shy()
    print("\n🎉 ALL PRIORITY 2 COGNITION ASSAY TESTS PASSED 100%!")
