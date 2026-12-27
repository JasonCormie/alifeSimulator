#!/usr/bin/env python3
"""
Domain-agnostic demonstration harness for UniversalEvolutionEngine.
Evolves a discrete sequence of uppercase letters toward a target word (default: "ALIFE")
using the modern 4-island topology, multi-scale mutations, and sexual crossover.
"""
import argparse
import string
import numpy as np
from systems.evolution_engine import UniversalEvolutionEngine

ALPHABET = list(string.ascii_uppercase)


def _decode_word(dna):
    return "".join(ALPHABET[int(i) % 26] for i in dna)


def _build_wordle_callbacks(target_word: str):
    target_word = "".join(c for c in target_word.upper() if c in ALPHABET) or "ALIFE"
    word_len = len(target_word)
    target_dna = np.array([ALPHABET.index(c) for c in target_word], dtype=np.int32)
    target_set = set(int(x) for x in target_dna)
    hero_score = 100 * word_len

    def generate_wordle():
        """Generates a random letter sequence (0-25)."""
        return np.random.randint(0, 26, size=word_len, dtype=np.int32)

    def mutate_wordle(dna, scale="standard"):
        """Multi-scale discrete mutation matching the UniversalEvolutionEngine protocol."""
        child_dna = np.asarray(dna, dtype=np.int32).copy()
        if scale == "micro":
            num_mutations = 1
        elif scale == "macro":
            num_mutations = int(np.random.randint(2, max(3, word_len)))
        elif scale == "wasteland":
            num_mutations = int(np.random.randint(max(2, word_len - 2), word_len + 1))
        else:
            num_mutations = int(np.random.randint(1, min(3, word_len + 1)))
        for _ in range(num_mutations):
            idx = int(np.random.randint(0, word_len))
            child_dna[idx] = int(np.random.randint(0, 26))
        return child_dna

    def crossover_wordle(dna_a, dna_b, mode="domain_block"):
        """Sexual recombination across two parent letter sequences."""
        a = np.asarray(dna_a, dtype=np.int32)
        b = np.asarray(dna_b, dtype=np.int32)
        child = a.copy()
        if word_len <= 1:
            return child
        if mode == "uniform":
            mask = np.random.rand(word_len) < 0.5
            child[mask] = b[mask]
        elif mode == "wasteland_graft":
            g_len = max(1, word_len // 3)
            start = int(np.random.randint(0, word_len - g_len + 1))
            child[start:start + g_len] = b[start:start + g_len]
        else:
            # domain_block: contiguous 1-point splice between parents
            cut = int(np.random.randint(1, word_len))
            if np.random.rand() < 0.5:
                child[cut:] = b[cut:]
            else:
                child[:cut] = b[:cut]
        return child

    def evaluate_wordle(dna, life_seeds=None):
        """Black-box fitness: 100 pts per exact match (Green), 25 pts per misplaced letter (Yellow)."""
        score = 0
        for i in range(word_len):
            val = int(dna[i])
            if val == int(target_dna[i]):
                score += 100
            elif val in target_set:
                score += 25
        return int(score)

    def load_dummy_state():
        """Boots a fresh in-memory lineage with zero disk I/O."""
        seed_dna = generate_wordle()
        seed_score = evaluate_wordle(seed_dna)
        return {
            'generation': 1,
            'local_target_score': seed_score,
            'local_best_score': seed_score,
            'local_stagnation_counter': 0,
            'ancestry_stack': [],
            'current_node_id': "wordle_start",
            'dot_nodes': [],
            'dot_edges': [],
            'best_dna': seed_dna,
            'absolute_best_dna': seed_dna.copy(),
            'absolute_ceiling_score': seed_score,
            'lineage_total': 0.0,
            'lineage_count': 0,
            'doom_counter': 0,
            'rollback_count': 0,
            'lineage_age': 0,
            'islands': None,
            'island_wave_idx': 0,
            'hof_archive': [],
        }

    def save_dummy_state(state):
        """Prints Vault & active island champions to the terminal."""
        vault_dna = state.get('absolute_best_dna', state['best_dna'])
        vault_word = _decode_word(vault_dna)
        vault_score = state.get('absolute_ceiling_score', evaluate_wordle(vault_dna))
        islands = state.get('islands')
        if islands:
            isl_str = " | ".join(
                f"I{isl['id']}:{_decode_word(isl['dna'])}({evaluate_wordle(isl['dna'])})"
                for isl in islands
            )
            print(f"   -> [WORDLE DB] Gen {state['generation']} | Vault: {vault_word} ({vault_score}) | {isl_str}")
        else:
            print(f"   -> [WORDLE DB] Gen {state['generation']} | Best: {vault_word} ({vault_score})")

    return target_word, hero_score, evaluate_wordle, mutate_wordle, crossover_wordle, load_dummy_state, save_dummy_state


def main():
    parser = argparse.ArgumentParser(description="Domain-agnostic 4-island Wordle solver demo")
    parser.add_argument("--word", type=str, default="ALIFE", help="Target uppercase word to evolve.")
    parser.add_argument("--islands", type=int, default=4, help="Number of evolutionary islands (default: 4).")
    parser.add_argument("--pop", type=int, default=8, help="Batch population per generation wave.")
    args = parser.parse_args()

    target_word, hero_score, evaluate_fn, mutate_fn, crossover_fn, load_fn, save_fn = _build_wordle_callbacks(args.word)
    print(f"🎯 TARGET WORD IS: {target_word} (Hero Threshold: {hero_score}, Islands: {args.islands})")

    engine = UniversalEvolutionEngine(
        evaluate_fn=evaluate_fn,
        mutate_fn=mutate_fn,
        crossover_fn=crossover_fn,
        load_state_fn=load_fn,
        save_state_fn=save_fn,
        population_size=max(2, int(args.pop)),
        num_islands=max(1, int(args.islands)),
        fitness_baseline=0,
        base_patience=15,
        max_doom_patience=100,
        hero_threshold=hero_score,
        score_threshold=0,
        calibrate_initial_hurdle=False,
        tournament_lives=1,
        vault_confirm_lives=1,
        branch_b_confirm_lives=1,
    )
    engine.run()


if __name__ == '__main__':
    main()
