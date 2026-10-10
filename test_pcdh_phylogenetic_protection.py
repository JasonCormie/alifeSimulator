# test_pcdh_phylogenetic_protection.py
"""
Unit and regression test suite for Phylogenetic Memory Protection during PCDH Culling.
Verifies:
1. Isolated Numba-compiled apply_pcdh_culling:
   - Ancestral nodes in phylogenetic_mask survive even when local crowding exceeds crowd_capacity.
   - Non-protected newly unlocked nodes in overcrowded clusters undergo Bax apoptosis if homophilic matching is insufficient.
   - Synapses connected to phylogenetic ancestors remain intact.
2. WormEnvironment Integration:
   - Tier 0 initialization creates phylogenetic_mask with 0 protected ancestor nodes.
   - Tier 1 initialization properly identifies and protects all Tier 0 ancestor nodes.
   - reset() re-applies phylogenetic protection and maintains zeroed health for locked nodes.
3. Champion promotion test:
   - Tier 0 champion loaded into Tier 1 retains 100% of its ancestral synaptic wiring through PCDH culling.
"""

import numpy as np
from models.organism import OrganismBlueprint
from core.curriculum import Curriculum
from core.physiology_engine import apply_pcdh_culling
from systems.simulator import WormEnvironment
from models.environment import EnvironmentBlueprint

def test_apply_pcdh_culling_phylogenetic_protection_isolated():
    """Verify that phylogenetic_mask protects overcrowded nodes from Bax apoptosis."""
    num_neurons = 10
    weights = np.zeros(num_neurons * num_neurons, dtype=np.float64)
    neuron_health = np.ones(num_neurons, dtype=np.float64)
    # Distance buffer: all nodes close to each other (dist = 5.0 <= r_crowd=18.0)
    distance_buffer = np.full(num_neurons * num_neurons, 5.0, dtype=np.float64)
    for i in range(num_neurons):
        distance_buffer[i * num_neurons + i] = 0.0

    # All nodes are local interneurons with type 0
    protected_nodes_mask = np.zeros(num_neurons, dtype=np.bool_)
    node_biophysics_type = np.zeros(num_neurons, dtype=np.int32)
    # Give some nodes mismatched biophysics so homophilic strength is low
    node_biophysics_type[0] = 1 # Ancestor node with mismatched type

    # Node 0 has 0 homophilic connections and 9 neighbors (> crowd_capacity=6)
    # Without phylogenetic mask: Node 0 would be culled!
    # Connect Node 0 to Node 2 with a critical synaptic weight
    weights[0 * num_neurons + 2] = 0.75
    weights[2 * num_neurons + 0] = 0.50

    phylogenetic_mask = np.zeros(num_neurons, dtype=np.bool_)
    phylogenetic_mask[0] = True # Protect Node 0 as an ancestor
    phylogenetic_mask[2] = True # Protect Node 2 as an ancestor (target)
    # Node 5 is a newly unlocked node (NOT in phylogenetic_mask, mismatched type, crowded)
    node_biophysics_type[5] = 2

    culled = apply_pcdh_culling(
        num_neurons,
        weights,
        neuron_health,
        distance_buffer,
        protected_nodes_mask,
        node_biophysics_type,
        r_crowd=18.0,
        crowd_capacity=6,
        survival_coeff=0.08,
        phylogenetic_mask=phylogenetic_mask
    )

    # Ancestor nodes MUST survive because they are in phylogenetic_mask
    assert neuron_health[0] == 1.0, "Ancestor node 0 was erroneously culled!"
    assert neuron_health[2] == 1.0, "Ancestor node 2 was erroneously culled!"
    assert weights[0 * num_neurons + 2] == 0.75, "Ancestor synapse (0 -> 2) was severed!"
    assert weights[2 * num_neurons + 0] == 0.50, "Ancestor synapse (2 -> 0) was severed!"
    
    # Non-ancestor overcrowded node with no homophilic support MUST be culled
    assert neuron_health[1] == 0.0, "Overcrowded non-ancestor node 1 should have been culled!"
    assert culled > 0, "Expected at least one non-ancestor node to be culled!"
    print("✅ Isolated apply_pcdh_culling test passed: Ancestor node & synapses preserved.")

def test_worm_environment_tier_phylogenetic_masks():
    """Verify that WormEnvironment constructs and applies phylogenetic_mask correctly across tiers."""
    blueprint = OrganismBlueprint("species_org_v7_3.json")
    curriculum = Curriculum(blueprint=blueprint)
    env_bp = EnvironmentBlueprint(width=900.0, height=800.0)

    # Fake DNA: 1,048,576 synapses + 30 physio
    dna = np.zeros(blueprint.num_neurons * blueprint.num_neurons + 30, dtype=np.float64)

    # Tier 0 environment
    env_t0 = WormEnvironment(dna, blueprint, curriculum, 500.0, env_bp, curriculum_tier=0)
    assert np.sum(env_t0.phylogenetic_mask) == 0, "Tier 0 should have 0 phylogenetic ancestor nodes."
    assert np.sum(env_t0.allowed_node_mask) > 0, "Tier 0 should have unlocked nodes."

    # Tier 1 environment
    t0_nodes = curriculum.get_all_unlocked_nodes_up_to(0)
    env_t1 = WormEnvironment(dna, blueprint, curriculum, 500.0, env_bp, curriculum_tier=1)
    
    # All Tier 0 nodes must be marked in phylogenetic_mask for Tier 1
    for node in t0_nodes:
        assert env_t1.phylogenetic_mask[node], f"Tier 0 node {node} missing from Tier 1 phylogenetic_mask!"

    # Locked nodes (nodes not unlocked in tier 1) must have health 0.0
    locked_nodes = ~env_t1.allowed_node_mask
    assert np.all(env_t1.neuron_health[locked_nodes] == 0.0), "Locked nodes must have neuron_health == 0.0 on init!"

    # Test reset() re-establishes locked node health at 0.0
    env_t1.reset()
    assert np.all(env_t1.neuron_health[locked_nodes] == 0.0), "Locked nodes must have neuron_health == 0.0 after reset()!"
    print("✅ WormEnvironment phylogenetic_mask and locked node health verified.")

def test_champion_tier0_to_tier1_synapse_survival():
    """Verify that when a Tier 0 champion is evaluated in Tier 1, its ancestral synapses survive PCDH culling."""
    blueprint = OrganismBlueprint("species_org_v7_3.json")
    curriculum = Curriculum(blueprint=blueprint)
    env_bp = EnvironmentBlueprint(width=900.0, height=800.0)

    t0_data = np.load("champions/tier_0_best.npz")
    t0_dna = t0_data['weights']

    num_synapses = blueprint.num_neurons * blueprint.num_neurons
    t0_weights_raw = t0_dna[:num_synapses].copy()
    initial_nonzero_synapses = np.count_nonzero(t0_weights_raw)

    env_t1 = WormEnvironment(t0_dna, blueprint, curriculum, 1000.0, env_bp, curriculum_tier=1)

    t0_nodes = curriculum.get_all_unlocked_nodes_up_to(0)
    # Check that every single synapse between Tier 0 nodes in the champion survived PCDH culling
    for src in t0_nodes:
        for dst in t0_nodes:
            orig_w = t0_weights_raw[src * blueprint.num_neurons + dst]
            if orig_w != 0.0:
                curr_w = env_t1.weights[src * blueprint.num_neurons + dst]
                assert curr_w == abs(orig_w), f"Synapse {src} -> {dst} was corrupted or culled! ({abs(orig_w)} vs {curr_w})"

    print(f"✅ Champion synapse preservation verified: all ancestral synapses between {len(t0_nodes)} nodes survived 100%.")

if __name__ == "__main__":
    print("=" * 65)
    print("🧪 PCDH PHYLOGENETIC MEMORY PROTECTION REGRESSION SUITE")
    print("=" * 65)
    test_apply_pcdh_culling_phylogenetic_protection_isolated()
    test_worm_environment_tier_phylogenetic_masks()
    test_champion_tier0_to_tier1_synapse_survival()
    print("🎉 ALL PCDH PHYLOGENETIC PROTECTION TESTS PASSED 100%!")
