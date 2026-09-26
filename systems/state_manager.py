import os
import pickle
import numpy as np

from core.genetics import generate_dna, randomize_new_tier_nodes
from core.curriculum import Curriculum

CHAMPIONS_DIR = "champions"


def save_and_log_state(
    generation, 
    best_score, 
    stag_counter, 
    ancestry, 
    node_id, 
    nodes, 
    edges, 
    dna, 
    lineage_total, 
    lineage_count, 
    tier,
    local_target_score=None
):
    """
    Saves the DNA, the visual Graphviz tree, and full session memory atomically.
    Using temporary files with os.replace ensures interruptions (Ctrl+C) cannot
    leave truncated or unreadable checkpoints on disk.
    """
    os.makedirs(CHAMPIONS_DIR, exist_ok=True)
    
    tier_dot_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier}_lineage.dot")
    tier_state_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier}_state.pkl")
    tier_save_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier}_best.npz")
    
    # 1. Update Graphviz visual tree atomically
    dot_tmp_file = f"{tier_dot_file}.tmp"
    with open(dot_tmp_file, "w") as f:
        f.write("digraph EvolutionTree {\n")
        f.write('  node [shape=box, style=filled, fontname="Arial"];\n')
        f.write("\n".join(nodes) + "\n")
        f.write("\n".join(edges) + "\n")
        f.write("}\n")
    os.replace(dot_tmp_file, tier_dot_file)
        
    # 2. Serialize evolutionary memory state
    target_score_to_save = local_target_score if local_target_score is not None else best_score
    state = {
        'generation': generation,
        'best_score': best_score,
        'local_target_score': target_score_to_save,
        'stagnation_counter': stag_counter,
        'ancestry_stack': ancestry,
        'current_node_id': node_id,
        'dot_nodes': nodes,
        'dot_edges': edges,
        'lineage_total': lineage_total, 
        'lineage_count': lineage_count  
    }
    
    state_tmp_file = f"{tier_state_file}.tmp"
    with open(state_tmp_file, "wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(state_tmp_file, tier_state_file)
        
    # 3. Save physical DNA (weights array + champion score)
    if dna is not None:
        save_tmp_file = f"{tier_save_file}.tmp.npz"
        np.savez(save_tmp_file, time=best_score, weights=dna)
        os.replace(save_tmp_file, tier_save_file)


def load_or_initialize_state(generate_dna_func, blueprint, curriculum, tier):
    """
    Loads an ongoing training session or initializes a new tier via phylogenetic
    inheritance from the predecessor tier champion.
    """
    os.makedirs(CHAMPIONS_DIR, exist_ok=True)
    tier_state_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier}_state.pkl")
    tier_save_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier}_best.npz")
    
    try:
        # 1. Load session context dictionary
        with open(tier_state_file, "rb") as f:
            state = pickle.load(f)
            
        generation = state['generation']
        stagnation_counter = state['stagnation_counter']
        ancestry_stack = state['ancestry_stack']
        current_node_id = state['current_node_id']
        dot_nodes = state['dot_nodes']
        dot_edges = state['dot_edges']
        lineage_total = state.get('lineage_total', 0.0) 
        lineage_count = state.get('lineage_count', 0)
        
        # 2. Load physical DNA weights
        data = np.load(tier_save_file)
        best_dna = data['weights'] if 'weights' in data else data['dna']
        
        # Prefer stored local_target_score if available, otherwise read from .npz
        recorded_score = int(data.get('time', data.get('score', 0)))
        target_score = state.get('local_target_score', recorded_score)
        best_score = state.get('best_score', recorded_score)

        # 3. Normalize legacy ancestry stack records to 6-tuples:
        # (dna, node_id, avg, target_score, best_score, fatigue)
        normalized_stack = []
        for item in ancestry_stack:
            if len(item) == 6:
                normalized_stack.append(item)
            elif len(item) == 5:
                normalized_stack.append((item[0], item[1], item[2], item[3], item[4], 0))
            elif len(item) == 3:
                normalized_stack.append((item[0], item[1], item[2], target_score, best_score, 0))
            else:
                normalized_stack.append((item[0], item[1], 0.0, target_score, best_score, 0))
        ancestry_stack = normalized_stack

        print(f"Resuming Tier {tier} Session! Gen {generation} | Node: {current_node_id} | Target: {target_score} | Peak: {best_score}")
        return generation, target_score, stagnation_counter, ancestry_stack, current_node_id, dot_nodes, dot_edges, best_dna, lineage_total, lineage_count
        
    except (FileNotFoundError, KeyError, EOFError, pickle.UnpicklingError, OSError) as e:
        print(f"No valid previous state found for Tier {tier} ({type(e).__name__}). Initializing fresh tier baseline...")
        
        # --- PHYLOGENETIC INHERITANCE ---
        if tier > 0:
            prev_save_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier - 1}_best.npz")
            if prev_save_file and os.path.exists(prev_save_file):
                print(f"🧬 Inheriting foundational DNA from Tier {tier - 1} Champion!")
                data = np.load(prev_save_file)
                best_dna = data['weights'] if 'weights' in data else data['dna']
                best_dna = randomize_new_tier_nodes(best_dna, tier, blueprint, curriculum)
                
                previous_score = int(data.get('time', data.get('score', 0)))
                baseline_hurdle = int(previous_score * 0.90)
                print(f"⚖️ Setting Baseline Competency Hurdle to {baseline_hurdle} (90% of {previous_score})")
                best_score = baseline_hurdle
                current_node_id = f"t{tier}_start_0"
                ancestry_stack = [(best_dna.copy(), current_node_id, 0.0, baseline_hurdle, baseline_hurdle, 0)]
            else:
                raise FileNotFoundError(f"CRITICAL: Cannot start Tier {tier}. No champion found for Tier {tier - 1}!")
        else:
            print("Generating fresh DNA for Tier 0.")
            if callable(generate_dna_func):
                best_dna = generate_dna_func()
            else:
                best_dna = generate_dna(blueprint, curriculum, tier)
            current_node_id = f"t{tier}_start_0"
            best_score = 0
            # Root save point for Tier 0 prevents immediate empty-stack traps
            ancestry_stack = [(best_dna.copy(), current_node_id, 0.0, 0, 0, 0)]

        generation = 1
        stagnation_counter = 0
        lineage_total = 0.0
        lineage_count = 0
        
        if best_score == 0:
            dot_nodes = [f'"{current_node_id}" [label="Tier {tier} Start", fillcolor="lightblue"];']
        else:
            dot_nodes = [f'"{current_node_id}" [label="Tier {tier} Start\\nTarget {best_score}", fillcolor="lightblue"];']
        dot_edges = []
        
        save_and_log_state(
            generation, 
            best_score, 
            stagnation_counter, 
            ancestry_stack, 
            current_node_id, 
            dot_nodes, 
            dot_edges, 
            best_dna, 
            lineage_total, 
            lineage_count, 
            tier,
            local_target_score=best_score
        )
        
        return generation, best_score, stagnation_counter, ancestry_stack, current_node_id, dot_nodes, dot_edges, best_dna, lineage_total, lineage_count
