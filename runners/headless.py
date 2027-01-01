import os
import sys

# Ensure root directory is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import statistics
import numpy as np
import multiprocessing as mp
import fcntl

from systems.evolution_engine import UniversalEvolutionEngine
from systems.state_manager import (
    save_and_log_state,
    load_or_initialize_state,
    resolve_lineage_seed,
    generate_validation_seeds,
    append_benchmark_log,
)
from systems.simulator import WormEnvironment
from core.genetics import generate_dna, mutate_dna, crossover_dna, apply_turrigiano_homeostasis
from models.organism import OrganismBlueprint
from core.curriculum import Curriculum
from models.environment import EnvironmentBlueprint
from systems.telemetry import TelemetryLogger

LOCK_FILE = "headless.lock"

def acquire_lock():
    try:
        lock_fd = open(LOCK_FILE, 'w')
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return lock_fd
    except (IOError, BlockingIOError):
        print("\n========================================================")
        print("❌ CRITICAL ERROR: EVOLUTION ENGINE ALREADY RUNNING!")
        print("   Another instance of headless.py holds the process lock.")
        print("   Please terminate the ghost process or check your tabs.")
        print("========================================================\n")
        sys.exit(1)

parser = argparse.ArgumentParser(description="Headless Evolutionary Trainer")
parser.add_argument('--tier', type=int, default=0, help="The Curriculum Tier to train (0-6).")
parser.add_argument('--species', type=str, default="species_org_v12.json", help="Path to species JSON.")
parser.add_argument('--seed', type=int, default=None, help="Lineage seed for Tier 0 (default: inherit or random roll).")
parser.add_argument('--screen-seeds', type=int, default=None, help="Audit N random seeds for Tier 0 viability and report leaderboard.")
parser.add_argument('--telemetry', action="store_true", help="Enable diagnostic telemetry logging.")
parser.add_argument('--islands', type=int, default=4, help="Number of evolutionary islands (default: 4; set 1 for legacy single-lineage mode).")
parser.add_argument('--benchmark-interval', type=int, default=None, help="Generations between periodic unseen validation benchmarks (default: auto stagnation_patience // 4).")
parser.add_argument('--benchmark-lives', type=int, default=60, help="Number of fixed unseen seeds in the validation benchmark panel (default: 60).")
parser.add_argument('--branch-b-lives', type=int, default=None, help="Fixed I2 paired confirmation lives (default: auto-adaptive [9..19] from empirical 60-seed Vault CV).")
args, _ = parser.parse_known_args()
TARGET_TIER = args.tier
ENABLE_TELEMETRY = args.telemetry
diag_logger = TelemetryLogger() if ENABLE_TELEMETRY else None

if args.screen_seeds is not None:
    from systems.state_manager import screen_candidate_seeds_report
    screen_candidate_seeds_report(args.species, count=args.screen_seeds)
    sys.exit(0)

LINEAGE_SEED = resolve_lineage_seed(TARGET_TIER, explicit_seed=args.seed, species_path=args.species)
VALIDATION_SEEDS = generate_validation_seeds(LINEAGE_SEED, TARGET_TIER, count=args.benchmark_lives)
blueprint = OrganismBlueprint(json_path=args.species, seed=LINEAGE_SEED)
curriculum = Curriculum(blueprint=blueprint, seed=LINEAGE_SEED)
active_tier = curriculum.get_tier(TARGET_TIER)

import threading

_worker_thread_storage = threading.local()

def get_thread_worker_env():
    env = getattr(_worker_thread_storage, 'env', None)
    if env is None:
        local_env_blueprint = EnvironmentBlueprint(
            width=900.0, 
            height=800.0, 
            num_foods=25, 
            num_birds=active_tier.num_birds
        )
        current_starting_yolk = getattr(active_tier, 'starting_yolk', 500.0)
        dummy_dna = np.zeros(blueprint.synapse_count + len(blueprint.physio_start), dtype=np.float64)
        env = WormEnvironment(
            dummy_dna, 
            blueprint, 
            curriculum, 
            current_starting_yolk, 
            local_env_blueprint, 
            TARGET_TIER
        )
        _worker_thread_storage.env = env
    return env

def trimmed_mean_score(scores, trim=1):
    """Computes an outlier-resistant trimmed mean, dropping `trim` lowest and `trim` highest lives.

    Unlike a raw median, a trimmed mean still discards single-life flukes (e.g., 1/15 lucky egg or
    1/15 zero-food spawn) while giving smooth gradient credit as rare high-value milestones
    (such as oviposition rate climbing 7% -> 20% -> 40%) become more consistent.
    """
    if not scores:
        return 0
    ordered = sorted(scores)
    if trim > 0 and len(ordered) > (2 * trim):
        core = ordered[trim:-trim]
        return int(round(sum(core) / len(core)))
    return int(statistics.median(ordered))

def evaluate_wrapper(dna, num_lives=5, trim=1, life_seeds=None):
    """The 5-life triathlon (or larger confirmation panel) with optional CRN life_seeds."""
    scores = []
    current_starting_yolk = getattr(active_tier, 'starting_yolk', 500.0)
    env = get_thread_worker_env()
    
    if life_seeds is not None:
        for seed in life_seeds:
            env.reset(dna=dna, starting_yolk=current_starting_yolk, curriculum_tier=TARGET_TIER, life_seed=int(seed))
            life_score = env.evaluate_life(diag_logger=diag_logger)
            scores.append(life_score)
    else:
        for _ in range(num_lives):
            env.reset(dna=dna, starting_yolk=current_starting_yolk, curriculum_tier=TARGET_TIER)
            life_score = env.evaluate_life(diag_logger=diag_logger)
            scores.append(life_score)

    return trimmed_mean_score(scores, trim=trim)

def confirm_evaluate_wrapper(dna, life_seeds=None):
    """High-confidence trimmed-mean confirmation panel (15 lives normally, 50 lives in Cross-Island Tournaments)."""
    if life_seeds is not None:
        trim = 2 if len(life_seeds) >= 40 else 1
        return evaluate_wrapper(dna, num_lives=len(life_seeds), trim=trim, life_seeds=life_seeds)
    return evaluate_wrapper(dna, num_lives=15, trim=1)


def _evaluate_single_life_score(task):
    """Evaluates one CRN life on the thread-local environment and returns (dna_idx, score)."""
    dna_idx, dna, seed = task
    current_starting_yolk = getattr(active_tier, 'starting_yolk', 500.0)
    env = get_thread_worker_env()
    env.reset(dna=dna, starting_yolk=current_starting_yolk, curriculum_tier=TARGET_TIER, life_seed=int(seed))
    return dna_idx, int(env.evaluate_life(diag_logger=diag_logger))


def evaluate_panel_wrapper(dnas, life_seeds, pool):
    """Flattens all (genome, life_seed) pairs across every worker thread for 100% CPU saturation."""
    if not dnas:
        return []
    tasks = [
        (idx, dnas[idx], int(seed))
        for idx in range(len(dnas))
        for seed in life_seeds
    ]
    results = list(pool.map(_evaluate_single_life_score, tasks))
    scores_by_idx = [[] for _ in range(len(dnas))]
    for idx, sc in results:
        scores_by_idx[idx].append(sc)
    trim = 2 if len(life_seeds) >= 40 else 1
    return [trimmed_mean_score(sc_list, trim=trim) for sc_list in scores_by_idx]


def evaluate_panel_raw_wrapper(dnas, life_seeds, pool):
    """Returns per-genome ordered per-life score lists on matched CRN seeds for paired-SE gating."""
    if not dnas:
        return []
    tasks = [
        (idx, seed_pos, dnas[idx], int(seed))
        for idx in range(len(dnas))
        for seed_pos, seed in enumerate(life_seeds)
    ]
    def _eval_indexed(task):
        d_i, s_i, dna, seed = task
        _, sc = _evaluate_single_life_score((d_i, dna, seed))
        return d_i, s_i, sc
    results = list(pool.map(_eval_indexed, tasks))
    scores_by_idx = [[0] * len(life_seeds) for _ in range(len(dnas))]
    for d_i, s_i, sc in results:
        scores_by_idx[d_i][s_i] = int(sc)
    return scores_by_idx


def _evaluate_validation_life(task):
    """Evaluates one fixed unseen validation life and returns (u_idx, score, frames_lived, matured_eggs)."""
    u_idx, dna, seed = task
    current_starting_yolk = getattr(active_tier, 'starting_yolk', 500.0)
    env = get_thread_worker_env()
    env.reset(dna=dna, starting_yolk=current_starting_yolk, curriculum_tier=TARGET_TIER, life_seed=int(seed))
    score = int(env.evaluate_life(diag_logger=None))
    frames = int(env.frames_lived)
    matured_eggs = int(getattr(env, 'last_matured_eggs_count', 0))
    return u_idx, score, frames, matured_eggs


def validation_benchmark_wrapper(generation, event, vault_dna, islands, pool):
    """Evaluates Vault and all unique live islands on the fixed unseen 60-seed panel and logs CSV."""
    candidates = [("vault", -1, vault_dna)]
    for isl in (islands or []):
        candidates.append((f"I{isl['id']}", int(isl['id']), isl['dna']))

    unique_dnas = []
    cand_to_unique = []
    for _, _, cand_dna in candidates:
        match_idx = None
        for u_idx, u_dna in enumerate(unique_dnas):
            if np.array_equal(cand_dna, u_dna):
                match_idx = u_idx
                break
        if match_idx is None:
            match_idx = len(unique_dnas)
            unique_dnas.append(cand_dna)
        cand_to_unique.append(match_idx)

    tasks = [
        (u_idx, unique_dnas[u_idx], seed)
        for u_idx in range(len(unique_dnas))
        for seed in VALIDATION_SEEDS
    ]
    results = list(pool.map(_evaluate_validation_life, tasks))

    scores_by_u = [[] for _ in range(len(unique_dnas))]
    frames_by_u = [[] for _ in range(len(unique_dnas))]
    eggs_by_u = [[] for _ in range(len(unique_dnas))]
    for u_idx, sc, fr, eg in results:
        scores_by_u[u_idx].append(sc)
        frames_by_u[u_idx].append(fr)
        eggs_by_u[u_idx].append(eg)

    trim_val = 2 if len(VALIDATION_SEEDS) >= 40 else 1
    v_u = cand_to_unique[0]
    v_scores = scores_by_u[v_u]
    v_frames = frames_by_u[v_u]
    v_eggs = eggs_by_u[v_u]

    v_mean = int(round(float(np.mean(v_scores)))) if v_scores else 0
    v_std = float(np.std(v_scores)) if v_scores else 0.0
    v_cv = (v_std / float(v_mean)) if v_mean > 0 else 0.0
    v_tm = trimmed_mean_score(v_scores, trim=trim_val)
    v_med = int(round(float(statistics.median(v_scores)))) if v_scores else 0
    v_avgf = int(round(float(np.mean(v_frames)))) if v_frames else 0
    v_egg_lives = sum(1 for e in v_eggs if e > 0)
    v_total_eggs = sum(v_eggs)

    best_isl_id = -1
    best_isl_tm = 0
    isl_parts = []
    island_tms = {}
    for (lbl, cid, _), u_idx in zip(candidates[1:], cand_to_unique[1:]):
        isl_tm = trimmed_mean_score(scores_by_u[u_idx], trim=trim_val)
        island_tms[cid] = isl_tm
        isl_parts.append(f"{lbl}:{isl_tm}")
        if best_isl_id < 0 or isl_tm > best_isl_tm:
            best_isl_id = cid
            best_isl_tm = isl_tm

    append_benchmark_log(
        tier=TARGET_TIER,
        generation=generation,
        event=event,
        vault_val_mean=v_mean,
        vault_val_tm=v_tm,
        vault_val_med=v_med,
        vault_val_avgf=v_avgf,
        vault_val_eggs=v_egg_lives,
        best_isl_id=best_isl_id,
        best_isl_val_tm=best_isl_tm,
    )
    isl_summary = " ".join(isl_parts) if isl_parts else "none"
    print(
        f"Gen {generation} | 📊 [VAL-{len(VALIDATION_SEEDS)}:{event}] "
        f"Vault TM: {v_tm} (Mean: {v_mean}±{int(round(v_std))}, CV: {v_cv:.3f}, Med: {v_med}, AvgF: {v_avgf}, "
        f"Eggs: {v_egg_lives}/{len(VALIDATION_SEEDS)} [{v_total_eggs} tot]) | "
        f"Best Island I{best_isl_id}: TM {best_isl_tm} | All: {isl_summary}"
    )
    return {
        "vault_tm": v_tm,
        "vault_mean": v_mean,
        "vault_std": v_std,
        "vault_cv": v_cv,
        "island_tms": island_tms,
        "vault_scores": list(v_scores),
        "island_scores": {cid: list(scores_by_u[u_idx]) for (_, cid, _), u_idx in zip(candidates[1:], cand_to_unique[1:])},
    }

def mutate_wrapper(dna, scale="standard"):
    return mutate_dna(dna, blueprint, curriculum, TARGET_TIER, scale=scale)

def crossover_wrapper(dna_a, dna_b, mode="domain_block"):
    return crossover_dna(dna_a, dna_b, blueprint, curriculum, TARGET_TIER, mode=mode)

def load_wrapper():
    state_pkl = os.path.join("champions", f"tier_{TARGET_TIER}_state.pkl")
    is_fresh_tier = not os.path.exists(state_pkl)
    loaded = load_or_initialize_state(
        lambda: generate_dna(blueprint, curriculum, TARGET_TIER, seed=LINEAGE_SEED),
        blueprint,
        curriculum,
        TARGET_TIER,
        seed=LINEAGE_SEED,
        return_dict=True
    )
    bench_csv = os.path.join("history", f"benchmark_tier_{TARGET_TIER}.csv")
    hist_csv = os.path.join("history", f"history_tier_{TARGET_TIER}.csv")
    if is_fresh_tier and int(loaded.get("generation", 1)) <= 1:
        for stale_csv in (bench_csv, hist_csv):
            if os.path.exists(stale_csv):
                os.remove(stale_csv)
        loaded['last_benchmark_gen'] = 0
    elif (not os.path.exists(bench_csv)) or os.path.getsize(bench_csv) == 0:
        loaded['last_benchmark_gen'] = 0
    return loaded

def save_wrapper(state):
    save_and_log_state(
        state['generation'], state['local_target_score'], state['local_stagnation_counter'],
        state['ancestry_stack'], state['current_node_id'], state['dot_nodes'],
        state['dot_edges'], state['best_dna'], state['lineage_total'],
        state['lineage_count'], TARGET_TIER,
        seed=LINEAGE_SEED,
        absolute_best_dna=state.get('absolute_best_dna'),
        absolute_ceiling_score=state.get('absolute_ceiling_score'),
        local_best_score=state.get('local_best_score'),
        doom_counter=state.get('doom_counter', 0),
        rollback_count=state.get('rollback_count', 0),
        lineage_age=state.get('lineage_age', 0),
        islands=state.get('islands'),
        island_wave_idx=state.get('island_wave_idx', 0),
        force_vault_overwrite=state.get('force_vault_overwrite', False),
        dethrone_streak=state.get('dethrone_streak', 0),
        last_benchmark_gen=state.get('last_benchmark_gen', 0),
        hof_archive=state.get('hof_archive'),
        vault_node_id=state.get('vault_node_id'),
    )
    if state.get('event_op') in ('val_init', 'val_periodic'):
        return
    os.makedirs("history", exist_ok=True)
    csv_path = os.path.join("history", f"history_tier_{TARGET_TIER}.csv")
    if state.get('islands') is not None:
        ev_isl = state.get('event_island_id', 0)
        ev_target = state.get('event_target_score', state['local_target_score'])
        ev_avg = state.get('event_lineage_avg', 0)
        ev_op = str(state.get('event_op', 'save')).replace(',', ';')
        batch_best = state.get('batch_best_score', ev_target)
        ceiling = state.get('absolute_ceiling_score', 0) or 0
        with open(csv_path, "a") as f:
            f.write(f"{state['generation']},{batch_best},{ev_target},{ev_avg},{ev_isl},{ev_op},{ceiling}\n")
    else:
        current_avg = int(state['lineage_total'] / state['lineage_count']) if state['lineage_count'] > 0 else 0
        batch_best = state.get('batch_best_score', state['local_target_score'])
        with open(csv_path, "a") as f:
            f.write(f"{state['generation']},{batch_best},{state['local_target_score']},{current_avg}\n")

if __name__ == '__main__':
    mp.freeze_support()
    lock = acquire_lock()

    # Build current-tier valid plastic synapse mask for I1 L1 cap & Turrigiano scaling
    _N = blueprint.num_neurons
    _allowed = curriculum.get_all_unlocked_nodes_up_to(TARGET_TIER)
    _allowed_mask = np.zeros(_N, dtype=bool)
    if len(_allowed) > 0:
        _allowed_mask[_allowed] = True
    _plastic_node_mask = np.zeros(_N, dtype=bool)
    if len(active_tier.unlocked_nodes) > 0:
        _plastic_node_mask[active_tier.unlocked_nodes] = True
    _dist_2d = blueprint.distance_buffer.reshape((_N, _N))
    _is_local = (blueprint.neuron_type == 0).reshape((_N, 1))
    _plastic_2d = (
        np.outer(_allowed_mask, _allowed_mask)
        & (blueprint.flat_anatomy_mask.reshape((_N, _N)) > 0.0)
        & (~(_is_local & (_dist_2d > blueprint.r_max)))
        & (_plastic_node_mask[:, None] | _plastic_node_mask[None, :])
    )
    if hasattr(blueprint, 'idx_eye_l') and 0 <= blueprint.idx_eye_l < _N:
        _plastic_2d[:, blueprint.idx_eye_l : blueprint.idx_eye_l + 64] = False
    if hasattr(blueprint, 'idx_eye_r') and 0 <= blueprint.idx_eye_r < _N:
        _plastic_2d[:, blueprint.idx_eye_r : blueprint.idx_eye_r + 64] = False
    plastic_synapse_mask = _plastic_2d.ravel()

    def turrigiano_wrapper(dna):
        return apply_turrigiano_homeostasis(dna, blueprint, curriculum, TARGET_TIER)

    effective_benchmark_interval = (
        int(args.benchmark_interval)
        if args.benchmark_interval is not None
        else max(1000, int(round((active_tier.stagnation_patience / 4.0) / 500.0) * 500))
    )
    engine = UniversalEvolutionEngine(
        evaluate_fn=evaluate_wrapper,
        mutate_fn=mutate_wrapper,
        load_state_fn=load_wrapper,
        save_state_fn=save_wrapper,
        population_size=max(1, mp.cpu_count()),
        fitness_baseline=200,
        base_patience=active_tier.base_patience,
        max_doom_patience=active_tier.stagnation_patience,
        hero_threshold=active_tier.hero_threshold,
        score_threshold=curriculum.get_tier(TARGET_TIER).score_threshold,
        confirm_evaluate_fn=confirm_evaluate_wrapper,
        calibrate_initial_hurdle=True,
        crossover_fn=crossover_wrapper,
        num_islands=args.islands,
        validation_benchmark_fn=validation_benchmark_wrapper,
        benchmark_interval_gens=effective_benchmark_interval,
        evaluate_panel_fn=evaluate_panel_wrapper,
        branch_b_confirm_lives=(int(args.branch_b_lives) if args.branch_b_lives is not None else 9),
        adaptive_branch_b_lives=(args.branch_b_lives is None),
        vault_confirm_lives=60,
        tournament_lives=60,
        vault_se_margin=2.0,
        vault_guard_seeds=None,
        evaluate_panel_raw_fn=evaluate_panel_raw_wrapper,
        migration_interval_waves=20,
        hof_max_size=12,
        synapse_count=blueprint.synapse_count,
        use_multifidelity_racing=True,
        homeostasis_fn=turrigiano_wrapper,
        plastic_synapse_mask=plastic_synapse_mask,
    )
    engine.run()
