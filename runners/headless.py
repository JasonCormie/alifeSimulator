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
from core.genetics import generate_dna, mutate_dna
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
parser.add_argument('--species', type=str, default="species_org_v7_3.json", help="Path to species JSON.")
parser.add_argument('--seed', type=int, default=None, help="Lineage seed for Tier 0 (default: inherit or random roll).")
parser.add_argument('--screen-seeds', type=int, default=None, help="Audit N random seeds for Tier 0 viability and report leaderboard.")
parser.add_argument('--telemetry', action="store_true", help="Enable diagnostic telemetry logging.")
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

def evaluate_wrapper(dna):
    """The 5-life triathlon. Pure zero-allocation amortized evaluation loop."""
    scores = []
    current_starting_yolk = getattr(active_tier, 'starting_yolk', 500.0)
    env = get_thread_worker_env()
    syn_count = blueprint.synapse_count
    
    for _ in range(5):
        env.reset(dna=dna, starting_yolk=current_starting_yolk, curriculum_tier=TARGET_TIER)
        life_score = env.evaluate_life(diag_logger=diag_logger)
        if env.frames_lived > int(env.physio_dna[18]):
            dna[:syn_count] *= (env.weights != 0.0)
        scores.append(life_score)

    return int(statistics.median(scores))

def mutate_wrapper(dna):
    return mutate_dna(dna, blueprint, curriculum, TARGET_TIER)

def load_wrapper():
    gen, tar, stag, stack, node, nodes, edges, dna, tot, count = load_or_initialize_state(
        lambda: generate_dna(blueprint, curriculum, TARGET_TIER, seed=LINEAGE_SEED), 
        blueprint, 
        curriculum, 
        TARGET_TIER,
        seed=LINEAGE_SEED
    )
    return {
        'generation': gen, 'local_target_score': tar, 'local_stagnation_counter': stag,
        'ancestry_stack': stack, 'current_node_id': node, 'dot_nodes': nodes,
        'dot_edges': edges, 'best_dna': dna, 'lineage_total': tot, 'lineage_count': count
    }

def save_wrapper(state):
    save_and_log_state(
        state['generation'], state['local_target_score'], state['local_stagnation_counter'],
        state['ancestry_stack'], state['current_node_id'], state['dot_nodes'],
        state['dot_edges'], state['best_dna'], state['lineage_total'],
        state['lineage_count'], TARGET_TIER,
        seed=LINEAGE_SEED,
        absolute_best_dna=state.get('absolute_best_dna'),
        absolute_ceiling_score=state.get('absolute_ceiling_score')
    )
    current_avg = int(state['lineage_total'] / state['lineage_count']) if state['lineage_count'] > 0 else 0
    os.makedirs("history", exist_ok=True)
    with open(os.path.join("history", f"history_tier_{TARGET_TIER}.csv"), "a") as f:
        f.write(f"{state['generation']},{state['local_target_score']},{state['local_target_score']},{current_avg}\n")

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
        score_threshold=curriculum.get_tier(TARGET_TIER).score_threshold
    )
    engine.run()
