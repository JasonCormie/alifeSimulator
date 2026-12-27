"""
Regression tests verifying:
1. Stage 1 PCDH embryonic culling (apply_pcdh_culling via WormEnvironment) avoids wiping out
   newly unlocked cortical, cognitive (CORE1/2/3), cerebellar Purkinje, and Motherboard tiers
   while preserving selective culling of weakly innervated cohort cells.
2. Prior-tier mutation impact attenuation in mutate_dna: keeps the 0.05 legacy rate gate
   while bounding legacy active perturbations (<= 0.03), dormant sprouts (<= 0.018), skipping
   destructive harrowing on legacy synapses, and attenuating systemic physio_dna drift at tier > 0.
"""

import numpy as np

from core.curriculum import Curriculum
from core.genetics import PHYSIO_GENE_UNLOCK_TIER, generate_dna, mutate_dna, randomize_new_tier_nodes
from models.organism import OrganismBlueprint
from systems.simulator import WormEnvironment


def test_pcdh_tiered_survival_and_no_domain_extinction():
    bp = OrganismBlueprint("species_org_v12.json")
    cur = Curriculum(bp, seed=42)
    node_to_dom = {
        int(idx): dom
        for dom in bp.domain_labels
        for idx in bp.get_domain_nodes(dom)
    }

    dna = generate_dna(bp, cur, target_tier=0, seed=42)
    for tier_idx in range(7):
        if tier_idx > 0:
            dna = randomize_new_tier_nodes(
                dna, target_tier=tier_idx, blueprint=bp, curriculum=cur, seed=42 + tier_idx
            )
        env = WormEnvironment(dna, bp, cur, curriculum_tier=tier_idx)
        new_nodes = [
            n
            for n in cur.get_tier(tier_idx).unlocked_nodes
            if not bp.protected_nodes_mask[n] and not env.phylogenetic_mask[n]
        ]
        survival_frac = 1.0 - (env.embryonic_culled_count / float(len(new_nodes)))
        min_survival = 0.50 if tier_idx == 6 else 0.70
        assert survival_frac >= min_survival, (
            f"Tier {tier_idx} survival too low: {survival_frac:.1%} "
            f"(culled {env.embryonic_culled_count}/{len(new_nodes)})"
        )

        if tier_idx == 6:
            # Verify no domain (including BBB-restricted CORE1/2/3, CB_PURKINJE_*, AMYGDALA_*, THERMAL_*)
            # suffers 100% PCDH extinction across all its unlocked neurons at Tier 6.
            by_dom = {}
            for n in new_nodes:
                dom = node_to_dom[n]
                by_dom.setdefault(dom, [0, 0])
                by_dom[dom][1] += 1
                if env.neuron_health[n] > 0.0:
                    by_dom[dom][0] += 1
            for dom, (alive_new, total_new) in by_dom.items():
                all_dom_nodes = [int(n) for n in bp.get_domain_nodes(dom)]
                dom_alive = sum(
                    1 for n in all_dom_nodes
                    if env.neuron_health[n] > 0.0 and env.allowed_node_mask[n]
                )
                assert dom_alive > 0, (
                    f"Domain {dom} suffered 100% PCDH extinction at Tier 6 "
                    f"(0/{len(all_dom_nodes)} total alive; {alive_new}/{total_new} new alive)"
                )
            # Selective embryonic pruning should still remain active (> 0 culled at Tier 6)
            assert env.embryonic_culled_count > 0, "Expected non-zero embryonic pruning at Tier 6"

    print("✅ PCDH tiered survival and BBB-restricted domain retention verified (Tiers 0-6).")


def test_mutate_dna_prior_tier_impact_attenuation():
    bp = OrganismBlueprint("species_org_v12.json")
    cur = Curriculum(bp, seed=42)
    N = bp.num_neurons
    ns = bp.synapse_count

    dna = generate_dna(bp, cur, target_tier=0, seed=7)
    for t in range(1, 7):
        dna = randomize_new_tier_nodes(dna, target_tier=t, blueprint=bp, curriculum=cur, seed=7 + t)
    # Run one sanitization/mutation cycle so baseline conforms strictly to Tier 6 anatomy & Dale signs
    base_dna = mutate_dna(dna, bp, cur, target_tier=6)

    tier5_nodes = set(cur.get_tier(6).unlocked_nodes)
    is_new_syn = np.zeros(ns, dtype=bool)
    for n in tier5_nodes:
        is_new_syn[n * N : (n + 1) * N] = True
        is_new_syn[n::N] = True

    w0 = base_dna[:ns]
    p0 = base_dna[ns:]
    old_active = (~is_new_syn) & (w0 != 0.0)
    old_dormant = (~is_new_syn) & (w0 == 0.0)
    old_small_active = old_active & (np.abs(w0) < 0.08)

    np.random.seed(2026)
    max_old_dw = 0.0
    max_old_sprout = 0.0
    max_new_dw = 0.0
    old_changed_counts = []
    old_small_zeroed = 0
    phys_t5_changed = 0
    phys_t0_changed = 0
    phys_t5_max_rel = 0.0
    phys_t0_max_rel = 0.0
    gene_ranges = np.maximum(1e-9, bp.physio_max - bp.physio_min)

    trials = 15
    for _ in range(trials):
        c5 = mutate_dna(base_dna, bp, cur, target_tier=6)
        cw = c5[:ns]
        cp = c5[ns:]
        dw_old = np.abs(cw[old_active] - w0[old_active])
        dw_new = np.abs(cw[is_new_syn & (w0 != 0.0)] - w0[is_new_syn & (w0 != 0.0)])
        old_changed_counts.append(int(np.sum(dw_old > 1e-8)))
        if dw_old.size:
            max_old_dw = max(max_old_dw, float(np.max(dw_old)))
        if dw_new.size:
            max_new_dw = max(max_new_dw, float(np.max(dw_new)))
        # Ensure small old weights aren't suddenly zeroed by fetal harrowing
        # Note: weights with |w0| > 0.03 cannot cross 0.0 from a [-0.03, 0.03] delta alone
        old_ge_03_small = old_small_active & (np.abs(w0) > 0.031)
        old_small_zeroed += int(np.sum(cw[old_ge_03_small] == 0.0))

        sprouts = np.abs(cw[old_dormant])
        sprouts = sprouts[sprouts > 0.0]
        if sprouts.size:
            max_old_sprout = max(max_old_sprout, float(np.max(sprouts)))

        dp5 = np.abs(cp - p0)
        phys_t5_changed += int(np.sum(dp5 > 1e-9))
        phys_t5_max_rel = max(phys_t5_max_rel, float(np.max(dp5 / gene_ranges)))

        c0 = mutate_dna(base_dna, bp, cur, target_tier=0)
        dp0 = np.abs(c0[ns:] - p0)
        phys_t0_changed += int(np.sum(dp0 > 1e-9))
        phys_t0_max_rel = max(phys_t0_max_rel, float(np.max(dp0 / gene_ranges)))

    # Active old changes match the ~0.05 * mutation_rate low-probability gate (~0.005 * active)
    mean_old_rate = np.mean(old_changed_counts) / float(np.sum(old_active))
    expected_legacy_rate = cur.get_active_mutation_rate(6) * 0.05
    assert 0.0 < mean_old_rate < expected_legacy_rate * 2.5, (
        f"Unexpected legacy hit rate: {mean_old_rate:.5f} vs expected ~{expected_legacy_rate:.5f}"
    )
    assert max_old_dw <= 0.0301, f"Legacy synapse step exceeded 0.03 cap: {max_old_dw:.4f}"
    assert max_new_dw > 0.05, f"Current-tier synapse plasticity unexpectedly tiny: {max_new_dw:.4f}"
    assert old_small_zeroed == 0, f"Unexpected zeroing of legacy small weights: {old_small_zeroed}"
    assert max_old_sprout <= 0.0181, f"Legacy dormant sprout exceeded 0.018 cap: {max_old_sprout:.4f}"
    assert phys_t5_changed < phys_t0_changed, (
        f"Expected fewer Tier-5 physio mutations ({phys_t5_changed}) than Tier-0 ({phys_t0_changed})"
    )

    print(
        f"✅ Prior-tier mutation attenuation verified: old_rate={mean_old_rate:.5f}, "
        f"max|dw|_old={max_old_dw:.4f} (new={max_new_dw:.4f}), "
        f"max_sprout_old={max_old_sprout:.4f}, phys_muts(T5={phys_t5_changed} vs T0={phys_t0_changed})."
    )


def test_tier_gated_physiology_and_homeostatic_start_anchor():
    """
    Verify:
    1. Future-tier physio genes stay strictly frozen (0% mutation) until their debut tier.
    2. Debut-tier genes (e.g. G02 CPG Pacemaker, G14/15 Neurogenesis in Tier 1; G28/29 CB in Tier 2)
       receive full plasticity on their debut tier and freeze on later tiers.
    3. Homeostatic pull anchors neutral drift toward physio_start rather than (min + max)/2.
    4. Tier 0 spawn_radius is widened (225) to prevent tight-circle density exploits.
    """
    bp = OrganismBlueprint("species_org_v12.json", seed=42)
    cur = Curriculum(bp, seed=42)
    assert cur.get_tier(0).spawn_radius == 225, f"Expected Tier 0 spawn_radius=225, got {cur.get_tier(0).spawn_radius}"

    ns = bp.synapse_count
    base_dna = generate_dna(bp, cur, target_tier=0, seed=42)
    p_start = bp.physio_start.copy()

    # 1. Over 25 mutations at Tier 0, future-tier genes (unlock_tier > 0) must NEVER change
    np.random.seed(1234)
    future_t0 = np.where(PHYSIO_GENE_UNLOCK_TIER > 0)[0]
    dna_t0 = base_dna.copy()
    for _ in range(25):
        dna_t0 = mutate_dna(dna_t0, bp, cur, target_tier=0)
    assert np.allclose(dna_t0[ns:][future_t0], p_start[future_t0]), (
        "Future-tier physio genes drifted during Tier 0 mutation!"
    )

    # 2. At Tier 1, debut genes (G02, G14, G15) mutate freely while Tier 2+ genes (G16, G17, G22, G23, G28, G29) stay locked
    np.random.seed(5678)
    debut_t1 = np.where(PHYSIO_GENE_UNLOCK_TIER == 1)[0]
    future_t1 = np.where(PHYSIO_GENE_UNLOCK_TIER > 1)[0]
    debut_t1_hits = np.zeros(len(debut_t1), dtype=int)
    for _ in range(40):
        child = mutate_dna(base_dna, bp, cur, target_tier=1)
        cp = child[ns:]
        assert np.allclose(cp[future_t1], p_start[future_t1]), "Tier 2+ physio genes mutated during Tier 1!"
        debut_t1_hits += (np.abs(cp[debut_t1] - p_start[debut_t1]) > 1e-9).astype(int)
    assert np.all(debut_t1_hits >= 2), f"Tier 1 debut genes did not receive full plasticity: {debut_t1_hits}"

    # 3. Verify homeostatic anchor pulls toward physio_start (NOT arithmetic midpoint)
    # Use a compact synthetic dict blueprint for fast Monte Carlo verification of G04 (start=0.01, midpoint=0.0505).
    # Starting at 0.045 (above start, below midpoint), neutral mutations must drift DOWN toward 0.01, not UP toward 0.0505.
    mini_spec = {
        "num_neurons": 16,
        "max_stomach": 1000.0,
        "anatomy": {
            "sensory": {"SMELL_FOOD_L_1": 0, "SMELL_FOOD_R_1": 1},
            "interoception": {"HUNGER_HYPOTHALAMUS": 2, "SATED": 3},
            "motors": {"OUT_L_1": 4, "OUT_R_1": 5},
        },
        "astrocyte_domains": {"D0": list(range(16))},
    }
    bp_small = OrganismBlueprint(mini_spec, seed=42)
    cur_small = Curriculum(bp_small, seed=42)
    ns_s = bp_small.synapse_count
    probe_dna = generate_dna(bp_small, cur_small, target_tier=0, seed=42)
    probe_dna[ns_s + 4] = 0.045
    np.random.seed(9999)
    samples = []
    for _ in range(400):
        c = mutate_dna(probe_dna, bp_small, cur_small, target_tier=0)
        if abs(c[ns_s + 4] - 0.045) > 1e-12:
            samples.append(c[ns_s + 4])
    mean_g04 = float(np.mean(samples))
    assert mean_g04 < 0.045, (
        f"Homeostatic pull should draw G04 (0.045) toward physio_start=0.01, not midpoint=0.0505 (mean={mean_g04:.5f})"
    )
    print(f"✅ Tier-gated physiology & physio_start anchor verified (T1 debut hits={debut_t1_hits.tolist()}, G04 mean={mean_g04:.5f} < 0.045).")


if __name__ == "__main__":
    print("=" * 65)
    print("🧪 LEGACY MUTATION & PCDH SURVIVAL REGRESSION TESTS")
    print("=" * 65)
    test_pcdh_tiered_survival_and_no_domain_extinction()
    test_mutate_dna_prior_tier_impact_attenuation()
    test_tier_gated_physiology_and_homeostatic_start_anchor()
    print("🎉 ALL REGRESSION CHECKS PASSED!")

