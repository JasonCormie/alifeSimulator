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
    """Verify that WormEnvironment constructs and applies phylogenetic_mask correctly across Tiers 0..2 on 1088-neuron v10."""
    blueprint = OrganismBlueprint("species_org_v12.json")
    curriculum = Curriculum(blueprint=blueprint)
    env_bp = EnvironmentBlueprint(width=900.0, height=800.0)

    dna = np.zeros(blueprint.dna_length, dtype=np.float64)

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

    # Tier 2 environment
    t1_nodes = curriculum.get_all_unlocked_nodes_up_to(1)
    env_t2 = WormEnvironment(dna, blueprint, curriculum, 500.0, env_bp, curriculum_tier=2)
    for node in t1_nodes:
        assert env_t2.phylogenetic_mask[node], f"Tier <=1 node {node} missing from Tier 2 phylogenetic_mask!"

    # Locked nodes (nodes not unlocked in tier 2) must have health 0.0
    locked_nodes = ~env_t2.allowed_node_mask
    assert np.all(env_t2.neuron_health[locked_nodes] == 0.0), "Locked nodes must have neuron_health == 0.0 on init!"

    # Test reset() re-establishes locked node health at 0.0
    env_t2.reset()
    assert np.all(env_t2.neuron_health[locked_nodes] == 0.0), "Locked nodes must have neuron_health == 0.0 after reset()!"
    print("✅ WormEnvironment phylogenetic_mask (Tiers 0..2) and locked node health verified.")

def test_champion_tier0_to_tier1_synapse_survival():
    """Verify that Tier 0..2 champions promoted to the next tier retain 100% of ancestral synapses through PCDH culling."""
    from systems.state_manager import _upgrade_physio_tail_if_compatible
    env_bp = EnvironmentBlueprint(width=900.0, height=800.0)
    promotions = (
        (0, 1, "champions/tier_0_best.npz"),
        (1, 2, "champions/tier_1_best.npz"),
        (2, 3, "champions/tier_2_best.npz"),
    )

    tested = 0
    for src_tier, dst_tier, ckpt_path in promotions:
        import os
        if not os.path.exists(ckpt_path):
            print(f"  [INFO] {ckpt_path} not present; skipping Tier {src_tier}->{dst_tier} promotion check.")
            continue

        with np.load(ckpt_path) as t_data:
            t_dna = t_data['weights'] if 'weights' in t_data else t_data['dna']
            ckpt_seed = int(t_data['seed']) if 'seed' in t_data else 42

        species_path = "species_org_v12.json"
        blueprint = OrganismBlueprint(species_path, seed=ckpt_seed)
        curriculum = Curriculum(blueprint=blueprint, seed=ckpt_seed)
        if len(t_dna) < blueprint.synapse_count:
            from core.genetics import generate_dna
            print(f"  [INFO] {ckpt_path} is pre-v12 ({len(t_dna)} < {blueprint.synapse_count}); using synthetic v12 Tier {src_tier} genome.")
            t_dna = generate_dna(blueprint, curriculum, target_tier=src_tier, seed=ckpt_seed)
        t_dna = _upgrade_physio_tail_if_compatible(t_dna, blueprint, blueprint.dna_length)
        assert len(t_dna) == blueprint.dna_length, f"{ckpt_path} DNA length mismatch: {len(t_dna)} != {blueprint.dna_length}"

        t_weights_raw = t_dna[:blueprint.synapse_count].copy()
        env_next = WormEnvironment(t_dna, blueprint, curriculum, 1000.0, env_bp, curriculum_tier=dst_tier)

        anc_nodes = curriculum.get_all_unlocked_nodes_up_to(src_tier)
        preserved = 0
        for src in anc_nodes:
            for dst in anc_nodes:
                orig_w = t_weights_raw[src * blueprint.num_neurons + dst]
                if orig_w != 0.0:
                    curr_w = env_next.weights[src * blueprint.num_neurons + dst]
                    assert curr_w == abs(orig_w), (
                        f"Tier {src_tier}->{dst_tier} synapse {src}->{dst} was corrupted or culled! ({abs(orig_w)} vs {curr_w})"
                    )
                    preserved += 1

        tested += 1
        print(f"✅ Tier {src_tier}->{dst_tier} (seed={ckpt_seed}) synapse preservation verified: all {preserved} ancestral synapses across {len(anc_nodes)} nodes survived 100%.")

    assert tested > 0, "Expected at least one champion checkpoint in champions/."

if __name__ == "__main__":
    print("=" * 65)
    print("🧪 PCDH PHYLOGENETIC MEMORY PROTECTION REGRESSION SUITE")
    print("=" * 65)
    test_apply_pcdh_culling_phylogenetic_protection_isolated()
    test_worm_environment_tier_phylogenetic_masks()
    test_champion_tier0_to_tier1_synapse_survival()
    print("🎉 ALL PCDH PHYLOGENETIC PROTECTION TESTS PASSED 100%!")
