import numpy as np
import pickle
import os
from config import *

def perform_deep_surgery():
    print("🔪 Initiating Deep State Surgery...")
    
    if not os.path.exists("evolution_state.pkl") or not os.path.exists("best_worm_64.npz"):
        print("❌ Missing required files! Need both evolution_state.pkl and best_worm_64.npz")
        return

    # 1. Recreate the perfect stencil
    ANATOMY_MASK = np.ones((NUM_NEURONS, NUM_NEURONS))
    ANATOMY_MASK[np.ix_(MOTOR_NODES, SENSORY_AND_CPG_NODES)] = 0.0
    ANATOMY_MASK[np.ix_(SENSORY_AND_CPG_NODES, MOTOR_NODES)] = 0.0
    np.fill_diagonal(ANATOMY_MASK, 0.0)
    FLAT_MASK = ANATOMY_MASK.flatten()
        
    # 2. Load Champion DNA from the .npz file (Since the pickle stores None)
    npz_data = np.load("best_worm_64.npz")
    best_dna = npz_data['weights']
    
    # 3. Load the Metadata & Ancestors from the Pickle
    with open("evolution_state.pkl", 'rb') as f:
        data = pickle.load(f)
        
    if isinstance(data, dict):
        generation = data.get('generation', 0)
        best_score = data.get('best_score', 0)
        stagnation_counter = data.get('stagnation_counter', 0)
        ancestry_stack = data.get('ancestry_stack', [])
        current_node_id = data.get('current_node_id', "")
        dot_nodes = data.get('dot_nodes', [])
        dot_edges = data.get('dot_edges', [])
        # Ignore the dict's best_dna, we already loaded it from the npz!
    else:
        generation, best_score, stagnation_counter, ancestry_stack, current_node_id, dot_nodes, dot_edges, _ = data
        
    print(f"🧬 Patient Loaded: Gen {generation} | Score: {best_score}")
    
    # 4. Sterilize the Champion (Slice only the brain, protect metabolism)
    best_dna[:4096] *= FLAT_MASK
    print("✅ Champion DNA sterilized.")
    
    # 5. Sterilize the Ancestors (The Rollback Stack)
    for i in range(len(ancestry_stack)):
        anc_dna, anc_node = ancestry_stack[i]
        # Make sure the ancestor actually has DNA saved (just in case)
        if anc_dna is not None:
            anc_dna[:4096] *= FLAT_MASK
            ancestry_stack[i] = (anc_dna, anc_node)
    print(f"✅ {len(ancestry_stack)} Ancestors sterilized.")
    
    # 6. RESET SCORE (CRITICAL)
    old_score = best_score
    best_score = 0
    print(f"🔄 Target Score reset from {old_score} -> 0 to allow legal evaluation.")
    
    # 7. Save State Back to Pickle (Preserving the 'None' optimization)
    if isinstance(data, dict):
        new_data = {'generation': generation, 'best_score': best_score, 'stagnation_counter': stagnation_counter, 'ancestry_stack': ancestry_stack, 'current_node_id': current_node_id, 'dot_nodes': dot_nodes, 'dot_edges': dot_edges, 'best_dna': None}
    else:
        new_data = (generation, best_score, stagnation_counter, ancestry_stack, current_node_id, dot_nodes, dot_edges, None)
        
    with open("evolution_state.pkl", 'wb') as f:
        pickle.dump(new_data, f)
        
    # 8. Save the sterilized Champion back to .npz
    np.savez("best_worm_64.npz", weights=best_dna)
    print("✅ best_worm_64.npz sterilized and saved.")
        
    print("🎉 Deep Surgery Complete! You may now resume headless.py safely.")

if __name__ == '__main__':
    perform_deep_surgery()
