import numpy as np
import string
import sys
from systems.evolution_engine import UniversalEvolutionEngine

# 1. Domain Configuration
TARGET_WORD = "ALIFE"
ALPHABET = list(string.ascii_uppercase)
TARGET_DNA = np.array([ALPHABET.index(c) for c in TARGET_WORD])

# 2. Define the Wrappers (Injecting Wordle Context)
def generate_wordle():
    """Generates a random 5-letter DNA sequence (0-25)."""
    return np.random.randint(0, 26, size=5)

def mutate_wordle(dna):
    """Mutates 1 or 2 letters in the word."""
    child_dna = dna.copy()
    num_mutations = np.random.randint(1, 3)
    for _ in range(num_mutations):
        idx = np.random.randint(0, 5)
        child_dna[idx] = np.random.randint(0, 26)
    return child_dna

def evaluate_wordle(dna):
    """The 'Black Box': 100 pts for Green, 25 pts for Yellow."""
    score = 0
    for i in range(5):
        if dna[i] == TARGET_DNA[i]:
            score += 100  # Green Match
        elif dna[i] in TARGET_DNA:
            score += 25   # Yellow Match
    return int(score)

def load_dummy_state():
    """Instantly boots a fresh lineage without disk I/O."""
    return {
        'generation': 1, 'local_target_score': 0, 'local_stagnation_counter': 0,
        'ancestry_stack': [], 'current_node_id': "wordle_start", 'dot_nodes': [],
        'dot_edges': [], 'best_dna': generate_wordle(), 'lineage_total': 0.0, 'lineage_count': 0
    }

def save_dummy_state(state):
    """Prints the current champion to the terminal instead of saving to disk."""
    best_word = "".join([ALPHABET[i] for i in state['best_dna']])
    print(f"   -> [WORDLE DB] Gen {state['generation']} Saved: {best_word}")

# 3. Boot the Agnostic Engine
if __name__ == '__main__':
    print(f"🎯 TARGET WORD IS: {TARGET_WORD}")
    
    engine = UniversalEvolutionEngine(
        evaluate_fn=evaluate_wordle,
        mutate_fn=mutate_wordle,
        load_state_fn=load_dummy_state,
        save_state_fn=save_dummy_state,
        fitness_baseline=0,
        base_patience=15,          # Patience before rollback
        max_doom_patience=100,     # Max time to solve the word
        hero_threshold=500,        # 5 letters * 100 points = 500 max score
        score_threshold=0
    )
    
    # Run the generic engine
    engine.run()
