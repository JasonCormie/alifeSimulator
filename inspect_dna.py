import numpy as np
import sys
import os
import argparse
import json
from models.organism import OrganismBlueprint

# ==========================================================
# 1. ARGUMENT PARSING
# ==========================================================
parser = argparse.ArgumentParser(description="DNA Forensics Lab")
parser.add_argument('--tier', type=int, default=0, help="The Curriculum Tier to inspect.")
parser.add_argument('--species', type=str, default="species_org_v1.json", help="Path to the species JSON blueprint.")
args = parser.parse_args()

# ==========================================================
# 2. DYNAMIC LABEL EXTRACTION (JSON Driven)
# ==========================================================
def load_species_labels(filepath):
    """Dynamically maps Node Indices to their string names directly from the JSON."""
    dynamic_labels = {}
    if not os.path.exists(filepath):
        print(f"⚠️ WARNING: Species file '{filepath}' not found. Using raw node indices.")
        return dynamic_labels
        
    with open(filepath, 'r') as f:
        data = json.load(f)
        anatomy = data.get("anatomy", {})
        
        # Loop through sensory, interoception, and motor dictionaries
        for region, nodes in anatomy.items():
            for node_name, node_idx in nodes.items():
                dynamic_labels[node_idx] = node_name
                
    return dynamic_labels

# Build the ground-truth dictionary from the JSON
labels = load_species_labels(args.species)

# ==========================================================
# 3. LOAD BIOLOGICAL BLUEPRINT GLOBALS
# ==========================================================
# (If your OrganismBlueprint class has been updated to accept a filepath, 
#  you can pass args.species here. Otherwise, leave it as is.)
blueprint = OrganismBlueprint(args.species)
NUM_NEURONS = blueprint.num_neurons
SENSORY_AND_CPG_NODES = blueprint.sensory_and_cpg_nodes
MOTOR_NODES = blueprint.motor_nodes
NODE_SIGNS = blueprint.node_signs
REFLEX_SENSORS = blueprint.reflex_sensors

# ==========================================================
# 4. FORENSICS ENGINE
# ==========================================================


def inspect(tier_id):
    filename = f"champions/tier_{tier_id}_best.npz"
    if not os.path.exists(filename):
        print(f"❌ Error: Could not find '{filename}'. Train Tier {tier_id} first.")
        return

    print("=" * 50)
    print(f"🧬 DNA FORENSICS: {filename}")
    print("=" * 50)

    try:
        data = np.load(filename)
        dna = data['weights']
        
        if 'time' in data:
            lifespan = int(data['time'])
            print(f"🏆 Recorded Champion Score: {lifespan}")
            print(f"   -> Evaluated on Curriculum: Tier {tier_id}")
            
        blueprint = OrganismBlueprint(json_path=args.species)
        labels = load_species_labels(args.species)

        # Split Structural DNA from Metabolic DNA
        num_synapses = blueprint.num_neurons ** 2
        structural_weights = dna[:num_synapses].reshape(blueprint.num_neurons, blueprint.num_neurons)
        physio_dna = dna[num_synapses:]

        

        # --- WEIGHTS STATS ---
        print("⚖️ --- SYNAPTIC WEIGHTS ---")
        active_mask = structural_weights != 0.0
        active_weights = structural_weights[active_mask]
    
        if len(active_weights) > 0:
            print(f"  Absolute Min: {np.min(active_weights):>7.4f}")
            print(f"  Absolute Max: {np.max(active_weights):>7.4f}")
            print(f"  Mean Weight:  {np.mean(active_weights):>7.4f}\n")
        else:
            print("  BRAIN DEAD (0 Active Synapses)\n")
        

        # --- DALE'S PRINCIPLE AUDIT ---
        print("⚡ --- DALE'S PRINCIPLE AUDIT ---")
        
        # 1. How the DNA mutated (Shows Genetic Drift)
        drift_pos = np.sum(structural_weights > 0.0)
        drift_neg = np.sum(structural_weights < 0.0)
        
        # 2. How the Physics Engine actually runs it (Dale's Principle Enforced)
        true_weights = np.zeros_like(structural_weights)
        for i in range(blueprint.num_neurons):
            for j in range(blueprint.num_neurons):
                if structural_weights[i, j] != 0.0: # Only count active synapses
                    w = abs(structural_weights[i, j])
                    true_weights[i, j] = w if blueprint.node_signs[i] > 0 else -w
                
        actual_pos = np.sum(true_weights > 0)
        actual_neg = np.sum(true_weights < 0)
        
        # Find how many synapses mutated across the 0 boundary
        rebellious_synapses = abs(actual_pos - drift_pos)
        
        print("  [Physics Engine Runtime]")
        print(f"  -> Excitatory Synapses : {actual_pos}")
        print(f"  -> Inhibitory Synapses : {actual_neg}")
        print("\n  [Genetic Integrity]")
        print(f"  -> Raw DNA Positive    : {drift_pos}")
        print(f"  -> Raw DNA Negative    : {drift_neg}")
        print(f"  -> Sign Overrides      : {rebellious_synapses} (Synapses mutated against their node type)")


        anatomy_2d = blueprint.flat_anatomy_mask.reshape((blueprint.num_neurons, blueprint.num_neurons))
    # 4. Enforce the Anatomy Mask
        print("\n🛡️ --- ANATOMY MASK AUDIT ---")
        illegal_sensory_to_motor = 0
        illegal_motor_to_sensory = 0
        
        for s_node in SENSORY_AND_CPG_NODES:
            for m_node in MOTOR_NODES:
                # Rule A: Check Sensory -> Motor (Source: s_node, Dest: m_node)
                if s_node not in REFLEX_SENSORS:
                    if structural_weights[s_node, m_node] != 0:
                        illegal_sensory_to_motor += 1
                
                # Rule B: Check Motor -> Sensory (Source: m_node, Dest: s_node)
                if structural_weights[m_node, s_node] != 0:
                    illegal_motor_to_sensory += 1

        self_connections = np.sum(np.diag(structural_weights) != 0)

        if illegal_sensory_to_motor == 0:
            print("  ✅ Blood-Brain Barrier Intact (0 direct sensory-to-motor links).")
        else:
            print(f"  ❌ LEAK DETECTED: {illegal_sensory_to_motor} illegal sensory-to-motor links!")

        if illegal_motor_to_sensory == 0:
            print("  ✅ Upstream Flow Intact (0 motor-to-sensory feedback loops).")
        else:
            print(f"  ❌ LEAK DETECTED: {illegal_motor_to_sensory} illegal motor-to-sensory links!")

        if self_connections == 0:
            print("  ✅ Node Self-Connections properly zeroed.")
        else:
            print(f"  ❌ LOOP DETECTED: {self_connections} nodes are connected to themselves!")
            
            # --- ASTROCYTE PRUNING AUDIT ---
        print("✂️ --- ASTROCYTE PRUNING AUDIT ---")
        total_possible = num_synapses
        active_count = len(active_weights)
        sparsity = ((total_possible - active_count) / total_possible) * 100
        print(f"  Active Synapses: {active_count} / {total_possible}")
        print(f"  Brain Sparsity:  {sparsity:.1f}% pruned by Astrocytes\n")    
            

        
        # 5. Metabolic Genes
        print("\n🩸 --- METABOLIC GENES ---")
        print(f"  Found {len(physio_dna)} extended alleles:")
        
        # ---> DYNAMIC FIX: Ask the Blueprint for the actual names! <---
        # We assume your OrganismBlueprint has a method or attribute that stores the names.
        # If not, we will just print them dynamically by index.
        try:
            # If you have a method like get_physio_labels() in models/organism.py
            gene_labels = blueprint.get_physio_labels()
            for i, val in enumerate(physio_dna):
                label = gene_labels[i] if i < len(gene_labels) else f"Unknown_Gene_{i}"
                print(f"  -> {label:<26}: {val:.4f}")
        except AttributeError:
            # Fallback if get_physio_labels doesn't exist yet
            for i, val in enumerate(physio_dna):
                print(f"  -> Gene_Index_{i:<13}: {val:.4f}")
                
        print(f"  -> Raw array: {physio_dna}")


        
        # Grab the dictionary we built earlier that maps IDs to human names
        #labels = blueprint.get_node_labels()
        
        # Find the exact coordinates of every active (non-zero) synapse
        #, active_dests = np.nonzero(structural_weights)
        







        # --- TOP 100 PATHWAYS & WIRING ECONOMY ---
        # the exact coordinates of every active (non-zero) synapse
        active_sources, active_dests = np.nonzero(structural_weights)
        
        grey_exc = 0; grey_inh = 0
        white_exc = 0; white_inh = 0
        
        connections = []
        for s, d in zip(active_sources, active_dests):
            weight = structural_weights[s, d]
            
            # If the node has a JSON name, use it. Otherwise, call it a Hidden Node.
            source_name = labels.get(s, f"Hidden[{s}]")
            dest_name = labels.get(d, f"Hidden[{d}]")
            
            # Identify if the source neuron is a White Matter Projection Hub (Type 1)
            is_white = blueprint.neuron_type[s] == 1
            
            if is_white:
                if weight > 0: white_exc += 1
                else: white_inh += 1
            else:
                if weight > 0: grey_exc += 1
                else: grey_inh += 1
            
            connections.append((source_name, dest_name, weight, is_white))
            
        # Sort the connections by absolute power (strongest links first)
        connections.sort(key=lambda x: abs(x[2]), reverse=True)
        
        # Print Wiring Economy Stats
        print("\n🏛️ --- WIRING ECONOMY AUDIT ---")
        print(f"  🔘 Grey Matter (Local) : {grey_exc + grey_inh} synapses ({grey_exc} Exc / {grey_inh} Inh)")
        print(f"  ⚪ White Matter (Hubs) : {white_exc + white_inh} synapses ({white_exc} Exc / {white_inh} Inh)")
        print(f"  Hub Ratio              : {((white_exc + white_inh) / active_count) * 100:.1f}% Projection Wiring\n")
        
        
        # --- TOPOLOGICAL BREAKDOWN ---
        print("\n🧠 --- ACTIVE NEURAL PATHWAYS ---")
        print(f"Displaying top 100 strongest synapses (out of {len(connections)} active):")
        for source, dest, weight, is_white in connections[:100]:
            # Add a nice visual indicator for Excitatory vs Inhibitory
            sign = "⚡ EXCITATORY" if weight > 0 else "🛑 INHIBITORY"
            matter_tag = "[⚪ WHITE]" if is_white else "[🔘 GREY ]"
            print(f"  {source:>20}  --->  {dest:<20} | Weight: {weight:>7.4f}  {sign}  {matter_tag}")












        # Keep the core stats!
        print("\n📊 --- WEIGHTS STATS ---")
        print(f"  Mean Weight:  {np.mean(dna):.4f}")
        print(f"  Std Dev:      {np.std(dna):.4f}")
        print(f"  Sparsity:     {np.count_nonzero(dna == 0)/dna.size:.2%} of brain is pruned.")
        print("=" * 50)
    except Exception as e:
        print(f"Error reading DNA: {e}")

if __name__ == "__main__":
    inspect(args.tier)
