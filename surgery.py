import numpy as np
from config import *
# Anatomy Definitions
NUM_NEURONS = 64
SENSORY_AND_CPG_NODES = [0, 8, 16, 24, 32, 40, 48, 56, 42, 2, 10]
MOTOR_NODES = [23, 31, 39, 47]

def perform_surgery(filename="best_worm_64.npz", expected_dna_length=None):
    print(f"Preparing for surgical intervention on {filename}...")
    
    try:
        data = np.load(filename)
        dna = data['weights']
        time = data.get('time', 0)
    except Exception as e:
        print(f"Failed to load patient: {e}")
        return

    # Optional safety check to prevent double-injections if you run the script twice
    if expected_dna_length is not None and len(dna) >= expected_dna_length:
        print(f" -> Patient DNA is already length {len(dna)}. Surgery aborted to prevent duplicate genes.")
        return

    # 1. Split the DNA
    synapse_count = NUM_NEURONS * NUM_NEURONS
    weights_flat = dna[:synapse_count]
    
    # Convert metabolic_genes to a list so we can append to it
    metabolic_genes = list(dna[synapse_count:]) 
    weights = weights_flat.reshape((NUM_NEURONS, NUM_NEURONS))

    # 2. Excise the Infinite Loops (Zero the Diagonal)
    print(" -> Severing self-connections (infinite loops)...")
    np.fill_diagonal(weights, 0.0)

    # 3. Repair the Blood-Brain Barrier (Zero the Leaks)
    print(" -> Excising illegal sensory-to-motor synapses...")
    leaks_fixed = 0
    for s_node in SENSORY_AND_CPG_NODES:
        for m_node in MOTOR_NODES:
            # Cut Sensory -> Motor
            if weights[m_node, s_node] != 0.0:
                weights[m_node, s_node] = 0.0
                leaks_fixed += 1
            
            # Cut Motor -> Sensory (Just to be absolutely safe)
            if weights[s_node, m_node] != 0.0:
                weights[s_node, m_node] = 0.0

    # ==========================================================
    # 4. TASK 4.4 GENE INJECTION (THE AMYGDALA UPGRADE)
    # ==========================================================
    print(" -> Injecting new physiological genes (FEAR_GABA_THRESHOLD, HUNGER_FEAR_INHIBITION)...")
    
    # We provide the default starting parameters. The mutation algorithm will 
    # naturally tweak these in future generations!
    FEAR_GABA_THRESHOLD_DEFAULT = 0.75
    HUNGER_FEAR_INHIBITION_DEFAULT = 0.5
    
    # Append the new traits to the metabolic genome block
    metabolic_genes.append(FEAR_GABA_THRESHOLD_DEFAULT)
    metabolic_genes.append(HUNGER_FEAR_INHIBITION_DEFAULT)

    # 5. Stitch the patient back together
    clean_dna = np.concatenate([weights.flatten(), metabolic_genes])
    
    # 6. Suture and save
    np.savez(filename, weights=clean_dna, time=time)
    print(f" -> Surgery complete! Patient is ready for Task 4.4 engine.")
    print(f" -> {leaks_fixed} Blood-Brain Barrier leaks fixed.")
    print(f" -> DNA sequence expanded from {len(dna)} to {len(clean_dna)} genes.")

if __name__ == "__main__":
    # You can target your tier champions directly to upgrade their genomes
    # Replace '4100' with whatever the final length of your new DNA array should be
    # to protect against accidentally injecting the genes twice.
    # perform_surgery("champions/tier_0_best.npz")
    # perform_surgery("champions/tier_1_best.npz")
    pass
