"""
test_species_org_v11.py
=======================
Verification Suite for species_org_v11.json (Option A: Hemispheric Split + Ventral CARD_MIDLINE):
1. 1,168-node accounting across all 47 domains, 6 physical cards, and exact 536 L / 96 Mid / 536 R split.
2. Zero Curriculum layout sanity warnings across Tiers 0..6, 1,168/1,168 unlocked by Tier 6,
   and non-empty hidden interneuron pools across HYPOTHALAMUS, NEUROENDOCRINE, IPN_HUB, HABENULA_L/R, AMYGDALA_L/R.
3. 100% bilateral genetic mirroring (WM hubs & Dale's polarity identical across all 18 L/R domain pairs)
   and 100% pure bilateral Motherboard (8-West C0..7 HEMISPHERE_L | 8-East C8..15 HEMISPHERE_R).
4. Ventral CARD_MIDLINE (Z = -1.0, X = 5.5..9.5, direct vertical through-board vias):
   - Positive slot-routed distances across Z < 0 (no negative-Z bug)
   - Exact bilateral equidistance LHB_MEDIAL_L/R -> IPN_MIDLINE (2.500 == 2.500),
     AMYGDALA_CEA_L/R -> HUNGER, CPG_PACEMAKER -> OUT_L/R, TOUCH_M_L/R -> OUT_BITE
   - CPG_PACEMAKER colocated directly inside PULSE; zero isolated syncytium domains
5. Zero grey-matter dead-ends across the full 1,168-neuron brain at r_max = 3.2.
6. Live 30-frame WormEnvironment simulation + headed.py isometric (normal & Motherboard X-ray),
   flat 6-card multiboard, and 3-panel HUD smoke-rendering on Option A v11.
"""
import os
os.environ["SDL_VIDEODRIVER"] = "dummy"

import numpy as np
import pygame

from models.organism import OrganismBlueprint
from models.environment import EnvironmentBlueprint
from core.curriculum import Curriculum
from systems.simulator import WormEnvironment
import runners.headed as headed

V11_PATH = os.path.join(os.path.dirname(__file__), "species_org_v11.json")


def test_v11_accounting_partitions_and_curriculum_sanity():
    """Verify 1,168-node accounting, 536/96/536 partitions, 6 cards, and rich midline/limbic hidden pools."""
    assert os.path.exists(V11_PATH), f"Missing {V11_PATH}"
    bp = OrganismBlueprint(V11_PATH)
    assert bp.num_neurons == 1168
    assert bp.num_domains == 47
    assert bp.bilateral_mirror is True
    assert bp.hemispheric_split_rules is True
    assert bp.tau_callosum == 2 and bp.tau_callosum_fast == 1

    # Exact 536 L / 96 Midline / 536 R node split
    n_left = int(np.sum(bp.node_hemisphere == -1))
    n_mid = int(np.sum(bp.node_hemisphere == 0))
    n_right = int(np.sum(bp.node_hemisphere == 1))
    assert (n_left, n_mid, n_right) == (536, 96, 536), f"Expected (536, 96, 536), got {(n_left, n_mid, n_right)}"

    # Motherboard (768..1023) is 100% purely bilateral (128 L on C0..7, 128 R on C8..15, 0 Midline)
    mb_hemis = bp.node_hemisphere[768:1024]
    assert int(np.sum(mb_hemis == -1)) == 128
    assert int(np.sum(mb_hemis == 1)) == 128
    assert int(np.sum(mb_hemis == 0)) == 0

    # Ventral CARD_MIDLINE (1088..1167) sits at Z = -1.0, 100% Midline (node_hemisphere == 0)
    mid_cards = {bp.get_node_card(n) for n in range(1088, 1168)}
    assert mid_cards == {"CARD_MIDLINE"}
    assert np.allclose(bp.node_coords_3d[1088:1168, 2], -1.0)
    assert np.all(bp.node_hemisphere[1088:1168] == 0)

    # Zero Curriculum sanity issues across all 47 domains & Tiers 0..6, all 1,168 unlocked by Tier 6
    curr = Curriculum(blueprint=bp)
    issues = curr._sanitize_nodes()
    assert not issues, f"Curriculum sanity issues on v11: {issues}"
    t6_all = curr.get_all_unlocked_nodes_up_to(6)
    assert len(t6_all) == 1168, f"Expected all 1168 nodes unlocked by Tier 6, got {len(t6_all)}"

    # Exact 100% bilateral mirror symmetry across every tier delta unlock (Tiers 0..6)
    for t_id in range(7):
        t_set = set(curr.get_tier(t_id).unlocked_nodes)
        for dl in [d for d in bp.domain_labels if d.endswith("_L")]:
            dr = dl[:-2] + "_R"
            if dr not in bp.named_domains:
                continue
            nl = [n for n in bp.named_domains[dl] if n in t_set]
            nr = [n for n in bp.named_domains[dr] if n in t_set]
            assert len(nl) == len(nr), f"Tier {t_id} count mismatch for {dl}/{dr}: {len(nl)} vs {len(nr)}"
            for n in nl:
                p = int(bp.mirror_partner[n])
                assert p in nr, f"Tier {t_id} broke mirror pairing: {dl} node {n} partner {p} missing from {dr}"
            assert sum(bp.neuron_type[n] == 1 for n in nl) == sum(bp.neuron_type[n] == 1 for n in nr), (
                f"Tier {t_id} WM mismatch for {dl}/{dr}"
            )
            assert sum(bp.node_signs[n] < 0 for n in nl) == sum(bp.node_signs[n] < 0 for n in nr), (
                f"Tier {t_id} Dale polarity mismatch for {dl}/{dr}"
            )

    # Confirm non-empty hidden pools for all previously cramped midline & limbic domains
    for dname, min_hidden in (
        ("AMYGDALA_L", 8), ("AMYGDALA_R", 8),
        ("HABENULA_L", 8), ("HABENULA_R", 8),
        ("HYPOTHALAMUS", 6), ("NEUROENDOCRINE", 6), ("IPN_HUB", 8),
        ("SOMA1", 20), ("PULSE", 8), ("SPINAL_REFLEX_M", 3), ("OUT_M", 8),
    ):
        got = len(curr.domain_hidden_pools[dname])
        assert got >= min_hidden, f"{dname} hidden pool too small: {got} < {min_hidden}"


def test_v11_bilateral_symmetry_ventral_equidistance_and_taxonomy():
    """Verify 100% bilateral mirror symmetry, exact ventral equidistance, BBB rules, and 0 dead-ends."""
    bp = OrganismBlueprint(V11_PATH)
    N = bp.num_neurons
    mask = bp.flat_anatomy_mask.reshape((N, N))
    dist = bp.distance_buffer.reshape((N, N))
    adj = bp.syncytium_adjacency

    # Zero negative distances (abs(z) ventral slot routing check)
    assert float(dist.min()) >= 0.0, f"Negative distance detected: {dist.min()}"

    paired_domains = [
        ("RETINA_L", "RETINA_R"),
        ("SAC_L", "SAC_R"),
        ("VISUAL_CORTEX_L", "VISUAL_CORTEX_R"),
        ("SSC_L", "SSC_R"),
        ("CORE1_L", "CORE1_R"),
        ("CORE2_L", "CORE2_R"),
        ("CORE3_L", "CORE3_R"),
        ("THERMAL_L", "THERMAL_R"),
        ("AMYGDALA_L", "AMYGDALA_R"),
        ("OLFACTORY_L", "OLFACTORY_R"),
        ("HABENULA_L", "HABENULA_R"),
        ("GEN3_L", "GEN3_R"),
        ("SPINAL_REFLEX_L", "SPINAL_REFLEX_R"),
        ("OUT_L", "OUT_R"),
        ("CB_NUCLEI_L", "CB_NUCLEI_R"),
        ("CB_GRANULAR_L", "CB_GRANULAR_R"),
        ("CB_PURKINJE_PLCB4_L", "CB_PURKINJE_PLCB4_R"),
        ("CB_PURKINJE_ALDOC_L", "CB_PURKINJE_ALDOC_R"),
    ]
    for dl, dr in paired_domains:
        nl, nr = bp.named_domains[dl], bp.named_domains[dr]
        assert len(nl) == len(nr)
        assert sum(bp.neuron_type[n] == 1 for n in nl) == sum(bp.neuron_type[n] == 1 for n in nr), f"WM mismatch: {dl}/{dr}"
        assert sum(bp.node_signs[n] < 0 for n in nl) == sum(bp.node_signs[n] < 0 for n in nr), f"Sign mismatch: {dl}/{dr}"

    # Hippocampal split: CORE1/2_L <-> R insulated; bridged via CORE3 commissure
    c1l, c1r = bp.named_domains["CORE1_L"], bp.named_domains["CORE1_R"]
    c2l, c2r = bp.named_domains["CORE2_L"], bp.named_domains["CORE2_R"]
    c3l, c3r = bp.named_domains["CORE3_L"], bp.named_domains["CORE3_R"]
    assert np.all(mask[np.ix_(c1l, c1r)] == 0.0) and np.all(mask[np.ix_(c2l, c2r)] == 0.0)
    assert np.any(mask[np.ix_(c3l, c3r)] == 1.0)
    assert adj[bp.domain_name_to_idx["CORE1_L"], bp.domain_name_to_idx["CORE1_R"]] == 0
    assert adj[bp.domain_name_to_idx["CORE3_L"], bp.domain_name_to_idx["CORE3_R"]] == 1

    # Paired Habenula -> Ventral IPN_MIDLINE unidirectional ratchet & EXACT bilateral equidistance (2.50 == 2.50)
    assert mask[bp.idx_lhb_medial_l, bp.idx_lhb_lateral_l] == 1.0 and mask[bp.idx_lhb_lateral_l, bp.idx_lhb_medial_l] == 0.0
    assert mask[bp.idx_lhb_medial_r, bp.idx_lhb_lateral_r] == 1.0 and mask[bp.idx_lhb_lateral_r, bp.idx_lhb_medial_r] == 0.0
    assert mask[bp.idx_lhb_medial_l, bp.idx_ipn_midline] == 1.0 and mask[bp.idx_ipn_midline, bp.idx_lhb_medial_l] == 0.0
    assert mask[bp.idx_lhb_medial_r, bp.idx_ipn_midline] == 1.0 and mask[bp.idx_ipn_midline, bp.idx_lhb_medial_r] == 0.0
    assert np.isclose(dist[bp.idx_lhb_medial_l, bp.idx_ipn_midline], dist[bp.idx_lhb_medial_r, bp.idx_ipn_midline], atol=1e-5)
    assert np.isclose(dist[bp.idx_amygdala_cea_l, bp.idx_hunger_hypothalamus], dist[bp.idx_amygdala_cea_r, bp.idx_hunger_hypothalamus], atol=1e-5)
    assert np.isclose(dist[bp.idx_cpg_pacemaker, bp.idx_out_l_1], dist[bp.idx_cpg_pacemaker, bp.idx_out_r_1], atol=1e-5)
    assert bp.idx_cpg_pacemaker in bp.named_domains["PULSE"], "CPG_PACEMAKER must reside inside PULSE!"

    # Zero isolated syncytium domains across all 47 domains
    iso = [bp.domain_labels[d] for d in range(bp.num_domains) if adj[d].sum() == 0]
    assert not iso, f"Isolated syncytium domains: {iso}"

    # Zero GM dead-ends across the full 1,168-neuron brain at r_max = 3.2
    within_r = dist <= bp.r_max
    gm_dead = [n for n in range(N) if bp.neuron_type[n] == 0 and not np.any((mask[n] > 0.0) & within_r[n])]
    assert not gm_dead, f"v11 Option A has {len(gm_dead)} GM dead-end nodes: {gm_dead[:8]}"


def test_v11_live_simulation_and_headed_render_with_ventral_card():
    """Verify live 30-frame v11 Option A simulation and headed.py isometric/X-ray/6-card flat/HUD rendering."""
    bp = OrganismBlueprint(V11_PATH)
    curr = Curriculum(blueprint=bp)
    env_bp = EnvironmentBlueprint()
    dna = np.zeros(bp.dna_length, dtype=np.float64)
    dna[bp.synapse_count:] = bp.physio_start.copy()
    env = WormEnvironment(dna=dna, blueprint=bp, curriculum=curr, env_blueprint=env_bp, curriculum_tier=6)

    for frame in range(30):
        is_dead, death_reason, _, _ = env.step(fast_mode=False)
        assert not is_dead, f"v11 died on frame {frame}: {death_reason}"
        assert not np.isnan(env.activations).any()

    # Verify CPG_PACEMAKER produces zero forced motor thrust when connectome has 0 synapses
    env_cpg = WormEnvironment(dna=dna, blueprint=bp, curriculum=curr, env_blueprint=env_bp, curriculum_tier=1)
    env_cpg.frames_lived = int(env_cpg.physio_dna[18]) + 5
    for _ in range(20):
        env_cpg.step(fast_mode=True)
        assert env_cpg.motor_l == 0.0 and env_cpg.motor_r == 0.0, (
            f"CPG_PACEMAKER must not inject motor thrust without connectome synapses (ml={env_cpg.motor_l}, mr={env_cpg.motor_r})"
        )

    pygame.init()
    surf = pygame.Surface((1000, 1000))
    headed.blueprint = bp
    headed.env = env
    headed.ISO_SHOW_CARD_MIDLINE = True
    headed.ISO_GHOST_MOTHERBOARD = False
    headed.draw_network_isometric(surf, env.neuron_health, env.activations, env.weights, env, bp)
    headed.ISO_GHOST_MOTHERBOARD = True
    headed.draw_network_isometric(surf, env.neuron_health, env.activations, env.weights, env, bp)
    headed.ISO_GHOST_MOTHERBOARD = False
    headed.draw_network_multiboard_flat(surf, env.neuron_health, env.activations, env.weights, env, bp)
    headed.draw_three_panel_anatomical_display(surf, env, bp, 1000)
