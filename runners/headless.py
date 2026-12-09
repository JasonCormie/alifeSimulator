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
from systems.state_manager import save_and_log_state, load_or_initialize_state, resolve_lineage_seed
from systems.simulator import WormEnvironment
from core.genetics import generate_dna, mutate_dna, crossover_dna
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
parser.add_argument('--species', type=str, default="species_org_v11.json", help="Path to species JSON.")
parser.add_argument('--seed', type=int, default=None, help="Lineage seed for Tier 0 (default: inherit or random roll).")
parser.add_argument('--screen-seeds', type=int, default=None, help="Audit N random seeds for Tier 0 viability and report leaderboard.")
parser.add_argument('--telemetry', action="store_true", help="Enable diagnostic telemetry logging.")
parser.add_argument('--islands', type=int, default=4, help="Number of evolutionary islands (default: 4; set 1 for legacy single-lineage mode).")
args, _ = parser.parse_known_args()
TARGET_TIER = args.tier
ENABLE_TELEMETRY = args.telemetry
diag_logger = TelemetryLogger() if ENABLE_TELEMETRY else None

if args.screen_seeds is not None:
    from systems.state_manager import screen_candidate_seeds_report
    screen_candidate_seeds_report(args.species, count=args.screen_seeds)
    sys.exit(0)

LINEAGE_SEED = resolve_lineage_seed(TARGET_TIER, explicit_seed=args.seed, species_path=args.species)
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

def mutate_wrapper(dna, scale="standard"):
    return mutate_dna(dna, blueprint, curriculum, TARGET_TIER, scale=scale)

def crossover_wrapper(dna_a, dna_b, mode="domain_block"):
    return crossover_dna(dna_a, dna_b, blueprint, curriculum, TARGET_TIER, mode=mode)

def load_wrapper():
    return load_or_initialize_state(
        lambda: generate_dna(blueprint, curriculum, TARGET_TIER, seed=LINEAGE_SEED),
        blueprint,
        curriculum,
        TARGET_TIER,
        seed=LINEAGE_SEED,
        return_dict=True
    )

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
    )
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
    )
    engine.run()
