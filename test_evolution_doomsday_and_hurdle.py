"""Tests for separating earned tier peaks from inherited hurdles and Doomsday resets."""

import os
import pickle
import numpy as np
import pytest

from core.curriculum import Curriculum
from models.organism import OrganismBlueprint
from systems import state_manager
from systems.evolution_engine import UniversalEvolutionEngine


class _StopSimulation(Exception):
    """Test-only sentinel to stop UniversalEvolutionEngine loop deterministically."""


def _make_tiny_blueprint(n=8, n_phys=4):
    """Minimal blueprint duck-type for fast unit testing of state_manager."""
    class _StubBP:
        pass

    bp = _StubBP()
    bp.num_neurons = n
    bp.synapse_count = n * n
    bp.physio_start = np.zeros(n_phys, dtype=np.float64)
    bp.json_path = "stub_species.json"
    bp.topology_seed = 42
    bp.seed = 42
    return bp


def _dna_with_tag(tag_val, length=12):
    arr = np.full(length, float(tag_val), dtype=np.float64)
    return arr


def _make_engine(state_dict, scores_by_call, mutate_fn=None, base_patience=8,
                 max_doom_patience=20, hero_threshold=25000, score_threshold=2000,
                 confirm_evaluate_fn=None, calibrate_initial_hurdle=True):
    """Builds a UniversalEvolutionEngine backed by deterministic scripted scores."""
    saved_history = []
    call_idx = {'i': 0}

    def eval_fn(dna):
        idx = call_idx['i']
        call_idx['i'] += 1
        if callable(scores_by_call):
            return scores_by_call(dna, idx)
        if idx < len(scores_by_call):
            return scores_by_call[idx]
        raise _StopSimulation("Scripted scores exhausted")

    def default_mutate(dna):
        out = dna.copy()
        out[0] += 1.0
        return out

    def save_fn(payload):
        saved_history.append({
            k: (v.copy() if isinstance(v, np.ndarray) else v)
            for k, v in payload.items()
        })

    engine = UniversalEvolutionEngine(
        evaluate_fn=eval_fn,
        mutate_fn=mutate_fn or default_mutate,
        load_state_fn=lambda: state_dict,
        save_state_fn=save_fn,
        population_size=4,
        fitness_baseline=200,
        base_patience=base_patience,
        max_doom_patience=max_doom_patience,
        hero_threshold=hero_threshold,
        score_threshold=score_threshold,
        confirm_evaluate_fn=confirm_evaluate_fn,
        calibrate_initial_hurdle=calibrate_initial_hurdle,
    )
    return engine, saved_history


def test_fresh_tier_hurdle_does_not_seed_absolute_ceiling(tmp_path, monkeypatch):
    """Tier N>0 initialization keeps 75% hurdle in local_target_score while .npz starts at earned score 0."""
    monkeypatch.setattr(state_manager, "CHAMPIONS_DIR", str(tmp_path))

    bp = OrganismBlueprint("species_org_v10.json", seed=101)
    curr = Curriculum(blueprint=bp, seed=101)
    expected_len = bp.synapse_count + len(bp.physio_start)

    # Seed Tier 3 champion with earned score 37116
    t3_dna = np.zeros(expected_len, dtype=np.float64)
    t3_dna[0] = 0.25
    np.savez(os.path.join(tmp_path, "tier_3_best.npz"), time=37116, weights=t3_dna, seed=101)

    state = state_manager.load_or_initialize_state(
        lambda: np.zeros(expected_len, dtype=np.float64),
        bp,
        curr,
        tier=4,
        seed=101,
        return_dict=True,
    )

    assert state["local_target_score"] == int(37116 * 0.75)  # 27837 inherited hurdle
    assert state["absolute_ceiling_score"] == 0  # Nothing earned in Tier 4 yet
    with np.load(os.path.join(tmp_path, "tier_4_best.npz")) as d:
        assert int(d["time"]) == 0, f"Fresh Tier 4 .npz must start at earned 0, got {int(d['time'])}"


def test_doomsday_resets_on_post_puncture_highs_and_blocks_fake_hero_exit(tmp_path, monkeypatch):
    """Beating earned highs after a hurdle puncture resets doom_counter and prevents premature Hero exit."""
    monkeypatch.setattr(state_manager, "CHAMPIONS_DIR", str(tmp_path))
    seed_dna = _dna_with_tag(1.0)
    state_init = {
        "generation": 1,
        "local_target_score": 27837,
        "local_best_score": 27837,
        "local_stagnation_counter": 0,
        "ancestry_stack": [(seed_dna.copy(), "t4_start_0", 0.0, 27837, 27837, 0)],
        "current_node_id": "t4_start_0",
        "dot_nodes": ['"t4_start_0" [label="Tier 4 Start\\nTarget 27837", fillcolor="lightblue"];'],
        "dot_edges": [],
        "best_dna": seed_dna.copy(),
        "lineage_total": 0.0,
        "lineage_count": 0,
        "absolute_best_dna": seed_dna.copy(),
        "absolute_ceiling_score": 0,
        "doom_counter": 0,
        "rollback_count": 0,
        "lineage_age": 0,
    }

    # Note: score 15000 exceeds punctured hurdle (<14252? with base_patience=4, 1 puncture drops 27837 -> 22269,
    # 2nd puncture -> 17815, 3rd -> 14252), then 17254 beats 15000 even though 17254 < 27837!
    gen_counter = {"gen": 0, "eval": 0}
    batch_plan = (
        [6000] * 40   # Warmup + stagnant batches driving 3 punctures (27837 -> 22269 -> 17815 -> 14252)
        + [15000, 14000, 14000, 14000]  # First Tier 4 champ (>14252 & >6000) -> breaks ceiling!
        + [14500] * 12                  # Plateau slightly without breaking 15000 (doom climbs to 12)
        + [17254, 14000, 14000, 14000]  # New Tier 4 best (17254 < initial 27837!) -> MUST reset doom!
        + [14500] * 4                   # Next batch: doom should be 4, NOT 16+!
    )

    def scripted_eval(dna, idx):
        if idx == 0:
            return 6000  # Warmup of Gen-1 seed
        pos = idx - 1
        if pos >= len(batch_plan):
            raise _StopSimulation("Done")
        gen_counter["eval"] = pos
        return batch_plan[pos]

    engine, saved = _make_engine(
        state_init,
        scripted_eval,
        base_patience=4,
        max_doom_patience=12,  # Tight doom patience so it WOULD exit/doom if 27837 stayed stuck
        hero_threshold=25000,  # 27837 >= 25000 would falsely fire HERO EXIT if ceiling wasn't decoupled!
        score_threshold=2000,
        calibrate_initial_hurdle=False,
    )
    # With base_patience=4, scaled patience at 27837 is min(12, 4+278)*2 = 24
    # Wait: make base_patience=2, max_doom_patience=2 so patience=4 -> punctures happen in 1-2 batches!
    engine.base_patience = 2
    engine.max_doom_patience = 2  # Doom triggers at >2 unless reset, wait: use max_doom_patience=20 with base_patience=2 & threshold=1e9 so local=2!
    engine.max_doom_patience = 20
    engine.score_threshold = 10**9  # Keeps current_local_patience == 2 so punctures happen after 1 stagnant batch!

    # Adjust plan cleanly: warmup(1) + 3 batches of 4 @ 6000 (each strike 2x adds +8 > 2 -> 3 punctures -> 14252)
    batch_plan[:] = (
        [6000] * 12
        + [15000, 14000, 14000, 14000]
        + [14100] * 16   # doom reaches 16 (without reset, next batch would hit 20)
        + [17254, 14000, 14000, 14000]  # 17254 beats 15000 -> doom resets to 0!
        + [14100] * 8    # doom climbs to 8 (would have hit 24 > 20 -> HERO EXIT without reset!)
    )

    with pytest.raises(_StopSimulation):
        engine.run()

    # Check the snapshot saved right when 17254 hit
    ceilings = [s["absolute_ceiling_score"] for s in saved]
    assert 6000 in ceilings
    assert 15000 in ceilings
    assert 17254 in ceilings
    snap_17254 = [s for s in saved if s["absolute_ceiling_score"] == 17254][-1]
    assert snap_17254["doom_counter"] == 0, (
        f"doom_counter must reset to 0 on new Tier 4 high 17254, got {snap_17254['doom_counter']}"
    )
    assert snap_17254["local_target_score"] < 27837


def test_hero_exit_requires_earned_score_above_threshold(tmp_path, monkeypatch):
    """HERO INSTANTIATED exit fires only when an evaluated organism on this tier earns >= hero_threshold."""
    monkeypatch.setattr(state_manager, "CHAMPIONS_DIR", str(tmp_path))
    seed_dna = _dna_with_tag(2.0)
    state_init = {
        "generation": 1,
        "local_target_score": 30000,
        "local_best_score": 30000,
        "local_stagnation_counter": 0,
        "ancestry_stack": [(seed_dna.copy(), "t4_start_0", 0.0, 30000, 30000, 0)],
        "current_node_id": "t4_start_0",
        "dot_nodes": ['"t4_start_0" [label="Tier 4 Start\\nTarget 30000", fillcolor="lightblue"];'],
        "dot_edges": [],
        "best_dna": seed_dna.copy(),
        "lineage_total": 0.0,
        "lineage_count": 0,
        "absolute_ceiling_score": 0,
    }

    # Warmup = 26000 (>= hero_threshold 25000), then plateau below 26000 until doom > max_doom_patience (8)
    scores = [26000] + [10000] * 16
    engine, saved = _make_engine(
        state_init,
        scores,
        base_patience=100,
        max_doom_patience=8,
        hero_threshold=25000,
        score_threshold=10**9,
    )
    with pytest.raises(SystemExit) as exc:
        engine.run()
    assert exc.value.code == 0
    assert saved[-1]["absolute_ceiling_score"] == 26000


def test_interrupt_and_resume_preserve_active_branch_and_vault_separately(tmp_path, monkeypatch):
    """KeyboardInterrupt and resume keep local_target_score / active best_dna separate from .npz vault."""
    monkeypatch.setattr(state_manager, "CHAMPIONS_DIR", str(tmp_path))
    bp = _make_tiny_blueprint(n=4, n_phys=4)
    expected_len = bp.synapse_count + len(bp.physio_start)
    curr = Curriculum(blueprint=OrganismBlueprint("species_org_v10.json", seed=42), seed=42)

    dna_start = _dna_with_tag(1.0, expected_len)
    np.savez(os.path.join(tmp_path, "tier_0_best.npz"), time=1000, weights=dna_start, seed=42)

    # Start with active branch rolled back to target=12000 (best_score=15000), vault=18000 (dna tag 9.0)
    dna_active = _dna_with_tag(5.0, expected_len)
    dna_vault = _dna_with_tag(9.0, expected_len)

    state_init = {
        "generation": 100,
        "local_target_score": 12000,
        "local_best_score": 15000,
        "local_stagnation_counter": 4,
        "ancestry_stack": [(dna_active.copy(), "champ_80", 5000.0, 12000, 15000, 1)],
        "current_node_id": "champ_80",
        "dot_nodes": ['"champ_80" [label="Gen 80\\nScore 15000", fillcolor="lightgreen"];'],
        "dot_edges": [],
        "best_dna": dna_active.copy(),
        "lineage_total": 10000.0,
        "lineage_count": 2,
        "absolute_best_dna": dna_vault.copy(),
        "absolute_ceiling_score": 18000,
        "doom_counter": 32,
        "rollback_count": 1,
        "lineage_age": 12,
    }

    def save_to_disk(payload):
        state_manager.save_and_log_state(
            payload["generation"], payload["local_target_score"], payload["local_stagnation_counter"],
            payload["ancestry_stack"], payload["current_node_id"], payload["dot_nodes"],
            payload["dot_edges"], payload["best_dna"], payload["lineage_total"],
            payload["lineage_count"], tier=0,
            seed=42,
            absolute_best_dna=payload["absolute_best_dna"],
            absolute_ceiling_score=payload["absolute_ceiling_score"],
            local_best_score=payload["local_best_score"],
            doom_counter=payload["doom_counter"],
            rollback_count=payload["rollback_count"],
            lineage_age=payload["lineage_age"],
        )

    def interrupt_eval(dna, idx):
        if idx == 0:
            return 14000  # Warmup
        raise KeyboardInterrupt()

    engine, _ = _make_engine(state_init, interrupt_eval)
    engine.save_state_fn = save_to_disk

    with pytest.raises(SystemExit):
        engine.run()

    resumed = state_manager.load_or_initialize_state(
        lambda: _dna_with_tag(0.0, expected_len), bp, curr, tier=0, seed=42, return_dict=True
    )
    assert resumed["local_target_score"] == 12000
    assert resumed["local_best_score"] == 15000
    assert np.array_equal(resumed["best_dna"], dna_active)
    assert resumed["absolute_ceiling_score"] == 18000
    assert np.array_equal(resumed["absolute_best_dna"], dna_vault)
    assert resumed["doom_counter"] == 32
    assert resumed["rollback_count"] == 1


def test_legacy_unearned_hurdle_reconciliation(tmp_path, monkeypatch):
    """Legacy checkpoints whose .npz stores unearned Start Target are repaired from ancestry_stack."""
    monkeypatch.setattr(state_manager, "CHAMPIONS_DIR", str(tmp_path))
    bp = _make_tiny_blueprint(n=4, n_phys=4)
    expected_len = bp.synapse_count + len(bp.physio_start)
    curr = Curriculum(blueprint=OrganismBlueprint("species_org_v10.json", seed=42), seed=42)

    dna_seed = _dna_with_tag(1.0, expected_len)
    dna_c1 = _dna_with_tag(2.0, expected_len)
    dna_c2 = _dna_with_tag(3.0, expected_len)

    # Simulate legacy Tier 4 state:
    # - tier_4_best.npz has unearned 27837 + Gen-1 dna_seed
    # - dot_nodes reached Score 17254 (later popped) while stack retains champ_10381 (15733)
    # - even Ctrl+C-clobbered local_target_score=27837 in .pkl should recover to stack top (15536)
    np.savez(os.path.join(tmp_path, "tier_4_best.npz"), time=27837, weights=dna_seed, seed=42)
    dot_nodes = [
        '"t4_start_0" [label="Tier 4 Start\\nTarget 27837", fillcolor="lightblue"];',
        '"root_puncture_8173" [label="Hurdle Punctured\\nGen 8173", fillcolor="orange"];',
        '"champ_10381" [label="Gen 10381\\nScore 15733", fillcolor="lightgreen"];',
        '"champ_22857" [label="Gen 22857\\nScore 17254", fillcolor="lightgreen"];',
    ]
    legacy_pkl = {
        "generation": 27617,
        "best_score": 27837,
        "local_target_score": 27837,
        "stagnation_counter": 0,
        "ancestry_stack": [
            (dna_c1.copy(), "root_puncture_8173", 0.0, 14252, 14252, 0),
            (dna_c2.copy(), "champ_10381", 5923.0, 15536, 15733, 1),
        ],
        "current_node_id": "champ_10381",
        "dot_nodes": dot_nodes,
        "dot_edges": [],
        "lineage_total": 0.0,
        "lineage_count": 0,
        "seed": 42,
    }
    with open(os.path.join(tmp_path, "tier_4_state.pkl"), "wb") as f:
        pickle.dump(legacy_pkl, f)

    repaired = state_manager.load_or_initialize_state(
        lambda: _dna_with_tag(0.0, expected_len), bp, curr, tier=4, seed=42, return_dict=True
    )

    assert repaired["local_target_score"] == 15536
    assert np.array_equal(repaired["best_dna"], dna_c2)
    assert repaired["absolute_ceiling_score"] == 15733
    assert np.array_equal(repaired["absolute_best_dna"], dna_c2)
    assert repaired["rollback_count"] == 1

    with np.load(os.path.join(tmp_path, "tier_4_best.npz")) as d:
        assert int(d["time"]) == 15733
        assert np.array_equal(d["weights"], dna_c2)


def test_initial_hurdle_calibrates_to_warmup_score():
    """Fresh tier start calibrates inflated inherited hurdle down to warmup * 1.05 immediately."""
    seed_dna = _dna_with_tag(3.0)
    state_init = {
        "generation": 1,
        "local_target_score": 43945,
        "local_best_score": 43945,
        "local_stagnation_counter": 0,
        "ancestry_stack": [(seed_dna.copy(), "t1_start_0", 0.0, 43945, 43945, 0)],
        "current_node_id": "t1_start_0",
        "dot_nodes": ['"t1_start_0" [label="Tier 1 Start\\nTarget 43945", fillcolor="lightblue"];'],
        "dot_edges": [],
        "best_dna": seed_dna.copy(),
        "lineage_total": 0.0,
        "lineage_count": 0,
        "absolute_ceiling_score": 0,
    }

    # Warmup=9500 -> calibrated hurdle=int(9500*1.05)=9975; first child 10500 immediately accepted!
    scores = [9500, 10500, 8000, 8000, 8000]
    engine, saved = _make_engine(
        state_init,
        scores,
        base_patience=20,
        max_doom_patience=100,
        hero_threshold=21000,
        score_threshold=1000,
        calibrate_initial_hurdle=True,
    )
    with pytest.raises(_StopSimulation):
        engine.run()

    # First save is warmup with calibrated hurdle 9975, second save accepts champ_1 (10500)
    assert saved[0]["local_target_score"] == int(9500 * 1.05)
    assert "Target 9975" in saved[0]["dot_nodes"][0]
    assert saved[1]["current_node_id"] == "champ_1"
    assert saved[1]["absolute_ceiling_score"] == 10500


def test_ceiling_confirmation_rejects_fluke_and_accepts_verified_high():
    """Ceiling-breaker confirmation rejects 5-life egg flukes so they cannot poison vault or trigger HERO."""
    seed_dna = _dna_with_tag(4.0)
    state_init = {
        "generation": 1,
        "local_target_score": 15000,
        "local_best_score": 15000,
        "local_stagnation_counter": 0,
        "ancestry_stack": [(seed_dna.copy(), "t1_start_0", 0.0, 15000, 15000, 0)],
        "current_node_id": "t1_start_0",
        "dot_nodes": ['"t1_start_0" [label="Tier 1 Start\\nTarget 15000", fillcolor="lightblue"];'],
        "dot_edges": [],
        "best_dna": seed_dna.copy(),
        "lineage_total": 0.0,
        "lineage_count": 0,
        "absolute_ceiling_score": 0,
    }

    # Warmup uses confirm_fn -> 12000 (calibrates hurdle to 12600).
    # Batch 1: raw fluke 37402 (> 12000 & >= hero 21000) -> confirm returns 11808 (REJECTED!)
    # Batch 2: genuine 25000 -> confirm returns 24200 (ACCEPTED! Ceiling=24200, doom resets to 0)
    # Batch 3-5: plateau 10000 -> doom exceeds 8 -> HERO INSTANTIATED with verified 24200!
    confirm_responses = [12000, 11808, 24200]
    confirm_idx = {"i": 0}

    def confirm_fn(dna):
        val = confirm_responses[confirm_idx["i"]]
        confirm_idx["i"] += 1
        return val

    batch_scores = (
        [37402, 9000, 9000, 9000]  # Batch 1: fluke
        + [25000, 9000, 9000, 9000]  # Batch 2: real breakthrough
        + [10000] * 12               # Batches 3-5: trigger doom > 8 -> HERO exit
    )
    engine, saved = _make_engine(
        state_init,
        batch_scores,
        base_patience=100,
        max_doom_patience=8,
        hero_threshold=21000,
        score_threshold=10**9,
        confirm_evaluate_fn=confirm_fn,
        calibrate_initial_hurdle=True,
    )
    with pytest.raises(SystemExit) as exc:
        engine.run()

    assert exc.value.code == 0
    assert confirm_idx["i"] == 3
    # The 37402 fluke must NEVER appear as a saved ceiling or champion
    assert all(s["absolute_ceiling_score"] != 37402 for s in saved)
    assert saved[-1]["absolute_ceiling_score"] == 24200
    assert any(s["current_node_id"] == "champ_5" and s["absolute_ceiling_score"] == 24200 for s in saved)
