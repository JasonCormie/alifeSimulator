import os
import pickle
import numpy as np

from core.genetics import generate_dna, randomize_new_tier_nodes
from core.curriculum import Curriculum

CHAMPIONS_DIR = "champions"


def get_persisted_seed(tier):
    """Retrieves persisted lineage seed for a specific tier if checkpoint exists."""
    tier_state_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier}_state.pkl")
    if os.path.exists(tier_state_file):
        try:
            with open(tier_state_file, "rb") as f:
                state = pickle.load(f)
            if isinstance(state, dict) and 'seed' in state and state['seed'] is not None:
                return int(state['seed'])
        except Exception:
            pass
            
    tier_save_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier}_best.npz")
    if os.path.exists(tier_save_file):
        try:
            data = np.load(tier_save_file)
            if 'seed' in data and data['seed'] is not None:
                return int(data['seed'])
        except Exception:
            pass
    return None


def find_ancestor_seed(tier):
    """Searches backwards through ancestor tiers (tier-1 down to 0) for a persisted lineage seed."""
    for t in range(tier - 1, -1, -1):
        s = get_persisted_seed(t)
        if s is not None:
            return t, s
    return None, None


def resolve_lineage_seed(tier, explicit_seed=None, default_fallback=42):
    """
    Resolves the authoritative lineage seed for an organism bloodline.
    
    1. If current tier checkpoint exists:
       - Resumes with existing persisted seed.
       - Warns if user provided a conflicting --seed argument.
    2. If starting a new tier > 0:
       - Inherits lineage seed from previous tier champion (phylogenetic inheritance).
       - Warns if user provided a conflicting --seed argument.
    3. If starting a new Tier 0 lineage:
       - Uses explicit_seed if provided via CLI (--seed).
       - Otherwise randomly rolls a new seed.
    """
    tier_state_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier}_state.pkl")
    tier_save_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier}_best.npz")
    has_current_checkpoint = os.path.exists(tier_state_file) or os.path.exists(tier_save_file)

    # 1. Check current tier's existing checkpoint
    if has_current_checkpoint:
        current_seed = get_persisted_seed(tier)
        if current_seed is not None:
            if explicit_seed is not None and int(explicit_seed) != current_seed:
                print(f"⚠️ Existing Tier {tier} session found with persisted lineage seed {current_seed}.")
                print(f"   Ignoring requested --seed {explicit_seed} to prevent neural topology corruption.")
                print(f"   (To start fresh with seed {explicit_seed}, delete or archive '{CHAMPIONS_DIR}/').")
            else:
                print(f"🔄 Resuming Tier {tier} lineage with persisted seed: {current_seed}")
            return current_seed
        else:
            # Legacy checkpoint without seed
            legacy_seed = int(explicit_seed) if explicit_seed is not None else int(default_fallback)
            print(f"🔄 Resuming legacy Tier {tier} session (using seed: {legacy_seed})")
            return legacy_seed

    # 2. If tier > 0, inherit from ancestor
    if tier > 0:
        anc_tier, anc_seed = find_ancestor_seed(tier)
        if anc_seed is not None:
            if explicit_seed is not None and int(explicit_seed) != anc_seed:
                print(f"⚠️ Phylogenetic Inheritance: Found Tier {anc_tier} ancestor with seed {anc_seed}.")
                print(f"   Overriding requested --seed {explicit_seed} with {anc_seed} to preserve ancestral brain topology.")
            else:
                print(f"🧬 Inheriting foundational lineage seed {anc_seed} from Tier {anc_tier} Champion.")
            return anc_seed
        # Check if an ancestor checkpoint exists even if it lacked 'seed' (legacy ancestor)
        for t in range(tier - 1, -1, -1):
            if os.path.exists(os.path.join(CHAMPIONS_DIR, f"tier_{t}_state.pkl")) or os.path.exists(os.path.join(CHAMPIONS_DIR, f"tier_{t}_best.npz")):
                legacy_seed = int(explicit_seed) if explicit_seed is not None else int(default_fallback)
                print(f"🧬 Inheriting from legacy Tier {t} Champion (using seed: {legacy_seed}).")
                return legacy_seed

        if explicit_seed is not None:
            return int(explicit_seed)
        return int(default_fallback)

    # 3. New Tier 0 Lineage
    if explicit_seed is not None:
        seed = int(explicit_seed)
        print(f"🌱 Spawning new Tier 0 lineage with explicit seed: {seed}")
        return seed
    else:
        seed = int(np.random.randint(1, 1000000))
        print(f"🎲 Spawning new Tier 0 lineage with randomized seed: {seed}")
        return seed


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
    local_target_score=None,
    seed=None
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
        'lineage_count': lineage_count,
        'seed': int(seed) if seed is not None else None
    }
    
    state_tmp_file = f"{tier_state_file}.tmp"
    with open(state_tmp_file, "wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(state_tmp_file, tier_state_file)
        
    # 3. Save physical DNA (weights array + champion score)
    if dna is not None:
        save_tmp_file = f"{tier_save_file}.tmp.npz"
        if seed is not None:
            np.savez(save_tmp_file, time=best_score, weights=dna, seed=int(seed))
        else:
            np.savez(save_tmp_file, time=best_score, weights=dna)
        os.replace(save_tmp_file, tier_save_file)


def load_or_initialize_state(generate_dna_func, blueprint, curriculum, tier, seed=None):
    tier_state_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier}_state.pkl")
    tier_save_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier}_best.npz")
    best_score = 0
    if seed is None:
        seed = getattr(curriculum, 'seed', getattr(blueprint, 'topology_seed', getattr(blueprint, 'seed', None)))

    try:
        # 1. Load Session Context for this specific Tier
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
        if isinstance(state, dict) and 'seed' in state and state['seed'] is not None:
            seed = int(state['seed'])
        
        # 2. Load Physical DNA
        data = np.load(tier_save_file)
        best_dna = data['weights']
        if 'seed' in data and data['seed'] is not None:
            seed = int(data['seed'])
        
        # --- PHASE 3: LEGACY DNA UPGRADE ---
        if len(best_dna) == 4099:
            print(f"⚠️ Legacy DNA detected in Tier {tier}! Upgrading to Phase 3...")
            best_dna = np.concatenate((best_dna, blueprint.physio_start[3:])) 

        # Ensure champion DNA length strictly matches the active species blueprint
        expected_dna = generate_dna_func()
        if len(best_dna) != len(expected_dna):
            print(f"⚠️ Blueprint schema mismatch for Tier {tier}!")
            print(f"   Loaded Champion DNA: {len(best_dna)} genes | Active Blueprint: {len(expected_dna)} genes")
            print(f"🔄 Discarding incompatible champion and regenerating state for '{getattr(blueprint, 'json_path', 'active species')}'...")
            raise KeyError("Species blueprint schema mismatch")

        # Ensure every ancestor on the stack matches current blueprint dimensions
        valid_stack = []
        for entry in ancestry_stack:
            anc_dna = entry[0]
            if isinstance(anc_dna, np.ndarray) and len(anc_dna) == len(expected_dna):
                valid_stack.append(entry)
        if len(valid_stack) != len(ancestry_stack):
            print(f"🧹 Purged {len(ancestry_stack) - len(valid_stack)} legacy ancestors with schema mismatches.")
            ancestry_stack = valid_stack

        best_score = int(data['time'])
        print(f"Resuming Tier {tier} Session! Gen {generation} | Node: {current_node_id} | Score: {best_score} | Seed: {seed}")
        
    except (FileNotFoundError, KeyError):
        print(f"No previous state found for Tier {tier}.")
        
        # --- PHYLOGENETIC INHERITANCE ---
        if tier > 0:
            prev_save_file = os.path.join(CHAMPIONS_DIR, f"tier_{tier - 1}_best.npz")
            if prev_save_file and os.path.exists(prev_save_file):
                print(f"🧬 Inheriting foundational DNA from Tier {tier - 1} Champion!")
                data = np.load(prev_save_file)
                best_dna = data['weights']
                if 'seed' in data and data['seed'] is not None:
                    seed = int(data['seed'])
                expected_dna = generate_dna_func()
                if len(best_dna) != len(expected_dna):
                    print(f"⚠️ Tier {tier - 1} champion schema mismatch ({len(best_dna)} vs {len(expected_dna)}). Starting fresh.")
                    best_dna = expected_dna
                else:
                    best_dna = randomize_new_tier_nodes(best_dna, tier, blueprint, curriculum, seed=(seed + tier) if seed is not None else None)
                previous_score = int(data['time'])
                baseline_hurdle = int(previous_score * 0.75)
                print(f"⚖️ Setting Baseline Competency Hurdle to {baseline_hurdle} (90% of {previous_score})")
                best_score = baseline_hurdle
                current_node_id = f"t{tier}_start_0"
                ancestry_stack = [(best_dna.copy(), current_node_id, 0.0, baseline_hurdle, baseline_hurdle, 0)]
            else:
                raise FileNotFoundError(f"CRITICAL: Cannot start Tier {tier}. No champion found for Tier {tier - 1}!")
        else:
            print(f"Generating fresh DNA for Tier 0 (lineage seed: {seed}).")
            best_dna = generate_dna(blueprint, curriculum, tier, seed=seed)
            current_node_id = f"t{tier}_start_0"
            ancestry_stack = []

        # Initialize fresh tree for this curriculum stage
        generation = 1
        stagnation_counter = 0
        if best_score == 0:
            dot_nodes = [f'"{current_node_id}" [label="Tier {tier} Start", fillcolor="lightblue"];']
        else:
            dot_nodes = [f'"{current_node_id}" [label="Tier {tier} Start\\nTarget {best_score}", fillcolor="lightblue"];']
        dot_edges = []
        lineage_total = 0.0
        lineage_count = 0
        
        save_and_log_state(generation, best_score, stagnation_counter, ancestry_stack, current_node_id, dot_nodes, dot_edges, best_dna, lineage_total, lineage_count, tier, seed=seed)
        
    return generation, best_score, stagnation_counter, ancestry_stack, current_node_id, dot_nodes, dot_edges, best_dna, lineage_total, lineage_count
