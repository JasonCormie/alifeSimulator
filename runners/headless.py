import os
import sys

# Ensure root directory is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import statistics
import numpy as np
import multiprocessing as mp
import fcntl
import math

from systems.evolution_engine import UniversalEvolutionEngine
from systems.state_manager import save_and_log_state, load_or_initialize_state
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
parser.add_argument('--tier', type=int, default=0, help="The Curriculum Tier to train (0-5).")
parser.add_argument('--species', type=str, default="species_org_v7_3.json", help="Path to species JSON.")
parser.add_argument('--telemetry', action="store_true", help="Enable diagnostic telemetry logging.")
args, _ = parser.parse_known_args()
TARGET_TIER = args.tier
ENABLE_TELEMETRY = args.telemetry
diag_logger = TelemetryLogger() if ENABLE_TELEMETRY else None

blueprint = OrganismBlueprint(json_path=args.species)
curriculum = Curriculum(blueprint=blueprint)
active_tier = curriculum.get_tier(TARGET_TIER)

def evaluate_wrapper(dna):
    """The 3-life triathlon. Pure zero-allocation evaluation loop."""
    scores = []
    current_starting_yolk = getattr(active_tier, 'starting_yolk', 500.0)
    
    for _ in range(3):
        local_env_blueprint = EnvironmentBlueprint(
            width=900.0, 
            height=800.0, 
            num_foods=25, 
            num_birds=active_tier.num_birds
        )
        env = WormEnvironment(
            dna, 
            blueprint, 
            curriculum, 
            current_starting_yolk, 
            local_env_blueprint, 
            TARGET_TIER
        )

        spawn_x = env.worm_x[0]
        spawn_y = env.worm_y[0]
        max_x, min_x = spawn_x, spawn_x
        max_y, min_y = spawn_y, spawn_y
        
        food_eaten_count = 0
        bird_attack_count = 0
        p_emb = env.physio_dna[18] if len(env.physio_dna) > 18 else 150.0
        p_juv = env.physio_dna[19] if len(env.physio_dna) > 19 else 150.0
        min_maturation_age = int(p_emb + p_juv)
        egg_cooldown = min_maturation_age
        incubating_eggs = []
        matured_eggs_count = 0

        # ZERO-ALLOCATION FAST LOOP:
        # Replaces all np.mean() reductions and float conversions
        while not env.is_dead:
            is_dead, _, meal_triggered, bird_attacking = env.step(fast_mode=True)
            
            if diag_logger and env.frames_lived % 20 == 0:
                diag_logger.log_diagnostic_frame(env, blueprint, env.frames_lived)
            
            if meal_triggered:
                food_eaten_count += 1
                
            if bird_attacking:
                bird_attack_count += 1
                
            MIN_MATURATION_AGE = min_maturation_age  # Unlocked upon reaching Stage 3 Adult Lifecycle
            # Oviposition: Lay egg when mature and somatic energy reaches 70% threshold
            if egg_cooldown > 0:
                egg_cooldown -= 1
            elif env.frames_lived >= MIN_MATURATION_AGE and env.stomach[0] >= (0.70 * env.max_stomach):
                env.stomach[0] -= (0.35 * env.max_stomach)
                egg_cooldown = 250
                # Egg payload: [incubation_timer, x, y, health]
                incubating_eggs.append([250, env.worm_x[0], env.worm_y[0], 50.0])

            # Egg incubation & predator vulnerability
            if incubating_eggs:
                surviving_eggs = []
                for egg in incubating_eggs:
                    egg[0] -= 1  # Countdown incubation frames
                    if hasattr(env, 'birds_active'):
                        for b in range(len(env.birds_active)):
                            if env.birds_active[b]:
                                dx = env.birds_x[b] - egg[1]
                                dy = env.birds_y[b] - egg[2]
                                if (dx * dx + dy * dy) < 625.0:  # 25.0^2 Euclidean radius
                                    egg[3] -= 2.0  # Devoured by predator strike
                                    if egg[3] <= 0.0:
                                        break
                    if egg[3] > 0.0:
                        if egg[0] <= 0:
                            matured_eggs_count += 1
                        else:
                            surviving_eggs.append(egg)
                incubating_eggs = surviving_eggs
            
            wx = env.worm_x[0]
            wy = env.worm_y[0]
            if wx > max_x: max_x = wx
            elif wx < min_x: min_x = wx
            if wy > max_y: max_y = wy
            elif wy < min_y: min_y = wy

        # Harmonic Diminishing Returns for Food
        food_bonus = 0
        for i in range(1, food_eaten_count + 1):
            food_bonus += int(5000 / i)

        # Harmonic Diminishing Returns for Matured Eggs (Large bonus scaled down per subsequent egg)
        egg_bonus = 0
        for i in range(1, matured_eggs_count + 1):
            egg_bonus += int(20000 / i)

        dx = max(abs(max_x - spawn_x), abs(min_x - spawn_x))
        dy = max(abs(max_y - spawn_y), abs(min_y - spawn_y))
        safe_dist = dx if dx > dy else dy

        life_score = int((env.frames_lived // 10) + safe_dist + food_bonus + egg_bonus - (bird_attack_count * 1000))
        scores.append(max(1, life_score))

    return int(statistics.median(scores))

def mutate_wrapper(dna):
    return mutate_dna(dna, blueprint, curriculum, TARGET_TIER)

def load_wrapper():
    gen, tar, stag, stack, node, nodes, edges, dna, tot, count = load_or_initialize_state(
        lambda: generate_dna(blueprint, curriculum, TARGET_TIER), 
        blueprint, 
        curriculum, 
        TARGET_TIER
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
        state['lineage_count'], TARGET_TIER
    )
    current_avg = int(state['lineage_total'] / state['lineage_count']) if state['lineage_count'] > 0 else 0
    with open(f"history_tier_{TARGET_TIER}.csv", "a") as f:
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
