"""
Verification suite for topology-aware dynamic curriculum tier scaling:
1. Mammalian quarter-power germline mutation load scaling across v11 Tiers 0..6
   (exact 1.0 at Tier 0, sublinear 2x-3.5x expected new-synapse mutations by Tier 6).
2. Sublinear log2 scaling of base_patience and stagnation_patience (bounded by cap).
3. Kleiber 3/4 active-brain starting_yolk scaling + spawn_radius reserve,
   yolk_squeeze modulation, and strict <= 45% max_stomach oviposition safety cap.
4. Blueprint portability across v11, v10, v7_3, and minimal synthetic mock blueprints.
5. Explicit manual CurriculumTier overrides preserved untouched.
6. Decoupled physiological gene mutation rate in core/genetics.py at high tiers.
"""

import numpy as np

from models.organism import OrganismBlueprint
from core.curriculum import Curriculum, CurriculumTier
from core.genetics import generate_dna, randomize_new_tier_nodes, mutate_dna, PHYSIO_GENE_UNLOCK_TIER


def test_v11_dynamic_scaling_bounds_and_monotonicity():
    bp = OrganismBlueprint("species_org_v11.json", seed=148047)
    cur = Curriculum(bp, seed=148047)

    t0 = cur.get_tier(0)
    t6 = cur.get_tier(6)

    # Exact Tier 0 continuity anchors
    assert t0.mutation_multiplier == 1.0
    assert t0.base_patience == 1200
    assert t0.stagnation_patience == 14000
    assert t0.starting_yolk == 1000.0

    # Telemetry populated cleanly
    assert t0.active_nodes_count == 63
    assert t6.active_nodes_count == bp.num_neurons
    assert t6.new_plastic_synapses > t0.new_plastic_synapses * 20

    # Mammalian quarter-power germline load: E[muts] grows sublinearly (2.0x - 3.5x)
    # even though new plastic synapses expand >50x.
    e0 = t0.new_plastic_synapses * cur.get_active_mutation_rate(0)
    e6 = t6.new_plastic_synapses * cur.get_active_mutation_rate(6)
    load_ratio = e6 / e0
    assert 2.0 <= load_ratio <= 3.5, f"Expected mammalian 2x-3.5x mutation load ratio, got {load_ratio:.2f}x"
    assert t6.mutation_multiplier < 0.10, f"Tier 6 mut_mult too high: {t6.mutation_multiplier}"

    # Monotonic progression across Tiers 0..6 on v11
    prev_mut = float("inf")
    prev_base_p = 0
    prev_stag_p = 0
    prev_yolk = 0.0
    for t_id in range(7):
        tier = cur.get_tier(t_id)
        assert tier.mutation_multiplier <= prev_mut
        assert tier.base_patience >= prev_base_p
        assert tier.stagnation_patience >= prev_stag_p
        assert tier.stagnation_patience <= cur.max_stagnation_cap
        assert tier.starting_yolk >= prev_yolk
        assert tier.starting_yolk <= bp.max_stomach * 0.45
        prev_mut = tier.mutation_multiplier
        prev_base_p = tier.base_patience
        prev_stag_p = tier.stagnation_patience
        prev_yolk = tier.starting_yolk


def test_blueprint_portability_v10_v7_3_and_synthetic():
    for species_path in ("species_org_v10.json", "species_org_v7_3.json"):
        bp = OrganismBlueprint(species_path, seed=42)
        cur = Curriculum(bp, seed=42)
        for t_id in range(7):
            tier = cur.get_tier(t_id)
            assert 0.03 <= tier.mutation_multiplier <= 1.50
            assert 1200 <= tier.base_patience <= 3500
            assert 14000 <= tier.stagnation_patience <= cur.max_stagnation_cap
            assert 800.0 <= tier.starting_yolk <= bp.max_stomach * 0.45

    # Minimal synthetic mock blueprint without flat_anatomy_mask / distance_buffer
    class _MiniBlueprint:
        num_neurons = 32
        max_stomach = 1000.0
        sensory_and_cpg_nodes = [0, 1]
        motor_nodes = [2, 3]
        named_domains = {"OLFACTORY_L": list(range(4, 18)), "GEN3_L": list(range(18, 32))}
        raw_json = {}

        def get_node_labels(self):
            return {0: "SMELL_FOOD_L_1", 1: "SMELL_FOOD_R_1", 2: "OUT_L_1", 3: "OUT_R_1"}

    mini_bp = _MiniBlueprint()
    mini_cur = Curriculum(mini_bp, seed=7)
    for t_id in range(7):
        tier = mini_cur.get_tier(t_id)
        assert tier.mutation_multiplier is not None and 0.03 <= tier.mutation_multiplier <= 1.50
        # Cap strictly below 45% of max_stomach (450.0) even on small-stomach blueprints
        assert tier.starting_yolk <= mini_bp.max_stomach * 0.45


def test_manual_overrides_and_yolk_squeeze():
    bp = OrganismBlueprint("species_org_v11.json", seed=148047)
    cur_norm = Curriculum(bp, seed=148047, yolk_squeeze=1.0)
    cur_tight = Curriculum(bp, seed=148047, yolk_squeeze=0.75)

    assert cur_tight.get_tier(6).starting_yolk < cur_norm.get_tier(6).starting_yolk
    assert cur_tight.get_tier(3).starting_yolk < cur_norm.get_tier(3).starting_yolk

    # Explicit manual overrides must not be overwritten by _compute_scaled_tier_parameters
    custom_tier = CurriculumTier(
        tier_id=99,
        name="CUSTOM OVERRIDE",
        score_threshold=100,
        mutation_multiplier=0.42,
        spawn_radius=250,
        unlocked_nodes=[],
        base_patience=777,
        stagnation_patience=8888,
        starting_yolk=1337.0,
    )
    cur_norm.tiers[99] = custom_tier
    cur_norm._compute_scaled_tier_parameters()
    assert cur_norm.tiers[99].mutation_multiplier == 0.42
    assert cur_norm.tiers[99].base_patience == 777
    assert cur_norm.tiers[99].stagnation_patience == 8888
    assert cur_norm.tiers[99].starting_yolk == 1337.0


def test_decoupled_physio_gene_mutation_rate_at_high_tiers():
    bp = OrganismBlueprint("species_org_v11.json", seed=42)
    cur = Curriculum(bp, seed=42)
    ns = bp.synapse_count

    dna = generate_dna(bp, cur, target_tier=0, seed=42)
    for t in range(1, 6):
        dna = randomize_new_tier_nodes(dna, target_tier=t, blueprint=bp, curriculum=cur, seed=42 + t)
    p0 = dna[ns:].copy()

    # Tier 5 debut genes (e.g. G16 GABA Fear Threshold, G17 Hunger Fear Override)
    debut_t5 = np.where(PHYSIO_GENE_UNLOCK_TIER == 5)[0]
    assert len(debut_t5) > 0

    np.random.seed(12345)
    hits = 0
    trials = 100
    for _ in range(trials):
        child = mutate_dna(dna, bp, cur, target_tier=5)
        hits += int(np.sum(np.abs(child[ns:][debut_t5] - p0[debut_t5]) > 1e-9))

    observed_rate = hits / float(trials * len(debut_t5))
    # Decoupled base_physio_chance = base_mutation_rate * 2.0 = 0.20 (NOT collapsed to ~0.019!)
    assert 0.10 <= observed_rate <= 0.35, (
        f"Tier 5 debut physio gene mutation rate should stay near ~0.20, got {observed_rate:.4f}"
    )
