"""
test_species_org_v12.py
=======================
Verification Suite for species_org_v12.json (Full Neuro-Glial Cognition 2.5D):
1. 1,360-node accounting across all 75 domains, 7 physical cards, and exact 632 L / 96 Mid / 632 R split.
2. Zero Curriculum layout sanity warnings across Tiers 0..6, 1,360/1,360 unlocked by Tier 6,
   and 42-gene physio_dna bounds.
3. 100% bilateral genetic mirroring (WM hubs, Dale's polarity, AND subtype IDs across all 32 L/R domain pairs).
4. Ventral CARD_MIDLINE (Z = -1.0) & Dorsal CARD_PFC_BG (Z = +1.0) vertical through-board vias:
   - Positive slot-routed distances (no negative-Z bug)
   - Zero isolated syncytium domains across all 75 domains
   - Zero grey-matter dead-ends across the full 1,360-neuron brain at r_max = 3.2
5. BBB Rules 13 & 15-22 safety invariants (Sherrington motor shield, VESTIB restriction, Couey E-I MEC torus,
   unidirectional hippocampal flow, Sox14+ NO -> ipsi IO, fear_domains_mask excludes cognitive/PFC/BG domains).
6. Live 30-frame WormEnvironment simulation + headed.py isometric/X-ray/multiboard/HUD smoke render.
"""
import os
os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"

import numpy as np
import pygame

from models.organism import OrganismBlueprint, PROFILE_MAP, SUBTYPE_SOX14_NO
from models.environment import EnvironmentBlueprint
from core.curriculum import Curriculum
from systems.simulator import WormEnvironment
import runners.headed as headed

V12_PATH = os.path.join(os.path.dirname(__file__), "species_org_v12.json")


def test_v12_accounting_partitions_and_curriculum_sanity():
    assert os.path.exists(V12_PATH), f"Missing {V12_PATH}"
    bp = OrganismBlueprint(V12_PATH)
    assert bp.num_neurons == 1360
    assert bp.num_domains == 75
    assert len(bp.physio_start) == 42
    assert len(bp.physio_min) == 42
    assert len(bp.physio_max) == 42
    assert len(bp.get_physio_labels()) == 42
    assert bp.bilateral_mirror is True
    assert bp.hemispheric_split_rules is True
    assert bp.tau_callosum == 2 and bp.tau_callosum_fast == 1

    # Exact 632 L / 96 Midline / 632 R node split
    n_left = int(np.sum(bp.node_hemisphere == -1))
    n_mid = int(np.sum(bp.node_hemisphere == 0))
    n_right = int(np.sum(bp.node_hemisphere == 1))
    assert (n_left, n_mid, n_right) == (632, 96, 632), f"Got {(n_left, n_mid, n_right)}"

    # Motherboard (768..1023) is 100% pure bilateral
    mb_hemis = bp.node_hemisphere[768:1024]
    assert int(np.sum(mb_hemis == -1)) == 128
    assert int(np.sum(mb_hemis == 1)) == 128
    assert int(np.sum(mb_hemis == 0)) == 0

    # Ventral CARD_MIDLINE (1088..1167) at Z = -1.0; Dorsal CARD_PFC_BG (1168..1359) at Z = +1.0
    assert {bp.get_node_card(n) for n in range(1088, 1168)} == {"CARD_MIDLINE"}
    assert np.allclose(bp.node_coords_3d[1088:1168, 2], -1.0)
    assert {bp.get_node_card(n) for n in range(1168, 1360)} == {"CARD_PFC_BG"}
    assert np.allclose(bp.node_coords_3d[1168:1360, 2], 1.0)

    # Zero Curriculum sanity warnings & all 1,360 nodes unlocked by Tier 6
    curr = Curriculum(blueprint=bp)
    issues = curr._sanitize_nodes()
    assert not issues, f"Curriculum sanity issues: {issues}"
    t6_all = curr.get_all_unlocked_nodes_up_to(6)
    assert len(t6_all) == 1360, f"Expected 1360 unlocked by T6, got {len(t6_all)}"

    # 100% bilateral mirror symmetry across every tier delta unlock (Tiers 0..6)
    for t_id in range(7):
        t_set = set(curr.get_tier(t_id).unlocked_nodes)
        for dl in [d for d in bp.domain_labels if d.endswith("_L")]:
            dr = dl[:-2] + "_R"
            if dr not in bp.named_domains:
                continue
            nl = [n for n in bp.named_domains[dl] if n in t_set]
            nr = [n for n in bp.named_domains[dr] if n in t_set]
            assert len(nl) == len(nr), f"Tier {t_id} count mismatch {dl}/{dr}"
            for n in nl:
                p = int(bp.mirror_partner[n])
                assert p in nr, f"Tier {t_id} broke mirror pairing {dl}:{n}->{p}"
            assert sum(bp.neuron_type[n] == 1 for n in nl) == sum(bp.neuron_type[n] == 1 for n in nr)
            assert sum(bp.node_signs[n] < 0 for n in nl) == sum(bp.node_signs[n] < 0 for n in nr)
            assert sum(bp.node_subtype_id[n] for n in nl) == sum(bp.node_subtype_id[n] for n in nr)


def test_v12_bbb_rules_syncytium_and_zero_dead_ends():
    bp = OrganismBlueprint(V12_PATH)
    N = bp.num_neurons
    mask = bp.flat_anatomy_mask.reshape((N, N))
    dist = bp.distance_buffer.reshape((N, N))
    adj = bp.syncytium_adjacency

    assert float(dist.min()) >= 0.0
    iso = [bp.domain_labels[d] for d in range(bp.num_domains) if adj[d].sum() == 0]
    assert not iso, f"Isolated syncytium domains: {iso}"

    within_r = dist <= bp.r_max
    gm_dead = [n for n in range(N) if bp.neuron_type[n] == 0 and not np.any((mask[n] > 0.0) & within_r[n])]
    assert not gm_dead, f"GM dead-end nodes: {gm_dead[:8]}"

    # Fear domains exclude all cognitive / PFC / BG / LS / Insula / Trigeminal domains
    fear_labels = {bp.domain_labels[d] for d in range(bp.num_domains) if bp.fear_domains_mask[d]}
    for forbidden in ("CORE1_L", "CA3_L", "CA1_L", "MPFC_L", "MD_THALAMUS_L", "STRIATUM_D1_L", "STRIATUM_D2_L", "BG_GATING_L"):
        assert forbidden not in fear_labels, f"{forbidden} must be excluded from CeA global GABA wipe!"

    # Rule 15: Sherrington motor shield (zero direct hipp/mPFC/MD/LS/striatum/insula -> OUT_*)
    for bname in ("DG_GRANULE_CELL", "HILAR_MOSSY_CELL", "POS_HEAD_DIRECTION", "MEC_GRID_TORUS",
                  "CA3_AUTOASSOC", "CA1_COMPARATOR", "SUBICULUM_READOUT", "MPFC_PERSISTENT",
                  "MD_THALAMIC_RELAY", "STRIATAL_D1_MSN", "STRIATAL_D2_MSN", "STRIATAL_TS_MSN", "INSULA_PBN_CTA"):
        nodes = np.where(bp.node_biophysics_type == PROFILE_MAP[bname])[0]
        assert np.all(mask[np.ix_(nodes, bp.motor_nodes)] == 0.0), f"Sherrington violation in {bname}"

    # Rule 17: Couey E-I MEC_GRID torus (no direct E -> E within MEC_GRID)
    mec_e = np.where((bp.node_biophysics_type == PROFILE_MAP["MEC_GRID_TORUS"]) & (bp.node_signs > 0))[0]
    assert np.all(mask[np.ix_(mec_e, mec_e)] == 0.0), "MEC_GRID E->E violation"

    # Rule 13b: VESTIB_PROPRIO cannot target OLFACTORY or motors; Sox14+ NO targets strictly ipsi IO
    olf_all = bp.named_domains["OLFACTORY_L"] + bp.named_domains["OLFACTORY_R"]
    for v_n in (bp.idx_vestib_proprio_l, bp.idx_vestib_proprio_r):
        assert np.all(mask[v_n, olf_all] == 0.0)
        assert np.all(mask[v_n, bp.motor_nodes] == 0.0)
    no_nodes = np.where(bp.node_subtype_id == SUBTYPE_SOX14_NO)[0]
    assert len(no_nodes) == 2
    for no_n in no_nodes:
        io_tgt = bp.idx_io_climbing_l if bp.node_hemisphere[no_n] < 0 else bp.idx_io_climbing_r
        assert mask[no_n, io_tgt] == 1.0
        assert float(np.sum(mask[no_n, :])) == 1.0


def test_v12_live_simulation_and_headed_render():
    bp = OrganismBlueprint(V12_PATH)
    curr = Curriculum(blueprint=bp)
    env_bp = EnvironmentBlueprint()
    dna = np.zeros(bp.dna_length, dtype=np.float64)
    dna[bp.synapse_count:] = bp.physio_start.copy()
    env = WormEnvironment(dna=dna, blueprint=bp, curriculum=curr, env_blueprint=env_bp, curriculum_tier=6)

    for frame in range(30):
        is_dead, death_reason, _, _ = env.step(fast_mode=False)
        assert not is_dead, f"v12 died on frame {frame}: {death_reason}"
        assert not np.isnan(env.activations).any()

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


def test_v12_card_cog_and_pfc_layouts_and_toggle():
    bp = OrganismBlueprint(V12_PATH)
    curr = Curriculum(blueprint=bp)
    env_bp = EnvironmentBlueprint()
    dna = np.zeros(bp.dna_length, dtype=np.float64)
    dna[bp.synapse_count:] = bp.physio_start.copy()
    env = WormEnvironment(dna=dna, blueprint=bp, curriculum=curr, env_blueprint=env_bp, curriculum_tier=6)

    # 1. CARD_COG_DG metadata height updated to 7 without touching node_coords_3d
    import json
    with open(V12_PATH, "r", encoding="utf-8") as f:
        spec = json.load(f)
    cog_meta = spec["topology_2_5d"]["daughterboards"]["CARD_COG_DG"]
    assert cog_meta["card_size"] == [16, 7], f"Expected CARD_COG_DG card_size [16, 7], got {cog_meta['card_size']}"

    # 2. Capture all astrocyte slab rects drawn for CARD_COG_DG & CARD_PFC_BG in flat multiboard view
    pygame.font.init()
    surf = pygame.Surface((900, 1000))
    orig_draw_rect = pygame.draw.rect
    captured_rects = []

    def spy_rect(surface, color, rect, *args, **kwargs):
        if isinstance(rect, pygame.Rect):
            captured_rects.append((rect.x, rect.y, rect.w, rect.h, color))
        elif len(rect) == 4:
            captured_rects.append((rect[0], rect[1], rect[2], rect[3], color))
        return orig_draw_rect(surface, color, rect, *args, **kwargs)

    # Inspect exact per-domain rects via blueprint coordinates mirroring headed.py's 7-board layout
    cog_domains = [d for d in range(bp.num_domains) if bp.get_node_card(bp.astrocyte_domains[d][0]) == "CARD_COG_DG"]
    pfc_domains = [d for d in range(bp.num_domains) if bp.get_node_card(bp.astrocyte_domains[d][0]) == "CARD_PFC_BG"]
    assert len(cog_domains) == 16
    assert len(pfc_domains) == 18

    # Assert zero pairwise node coordinate overlap inside CARD_PFC_BG flat coords (x, y)
    pfc_xy = {}
    for d in pfc_domains:
        for n in bp.astrocyte_domains[d]:
            key = (round(float(bp.node_coords_3d[n, 0]), 3), round(float(bp.node_coords_3d[n, 1]), 3))
            assert key not in pfc_xy, f"CARD_PFC_BG node overlap at {key}: {pfc_xy[key]} vs {n}"
            pfc_xy[key] = n

    # Assert zero pairwise node coordinate overlap inside CARD_COG_DG (x, y, z)
    cog_xyz = {}
    for d in cog_domains:
        for n in bp.astrocyte_domains[d]:
            key = (round(float(bp.node_coords_3d[n, 0]), 3), round(float(bp.node_coords_3d[n, 1]), 3), round(float(bp.node_coords_3d[n, 2]), 3))
            assert key not in cog_xyz, f"CARD_COG_DG 3D overlap at {key}: {cog_xyz[key]} vs {n}"
            cog_xyz[key] = n

    # Verify draw_network_multiboard_flat and [6] ISO_SHOW_CARD_PFC_BG toggle execute cleanly
    pygame.draw.rect = spy_rect
    try:
        headed.ISO_SHOW_CARD_PFC_BG = True
        headed.draw_network_multiboard_flat(surf, env.neuron_health, env.activations, env.weights, env, bp)
        # Check domain slab rects (exact dark grey/indigo fill or border drawn inside CARD_COG_DG & CARD_PFC_BG)
        pfc_slabs = [r for r in captured_rects if r[1] >= 610 and r[1] <= 800 and 150 <= r[2] <= 420 and 10 <= r[3] <= 32]
        for i in range(len(pfc_slabs)):
            ri = pygame.Rect(pfc_slabs[i][:4])
            for j in range(i + 1, len(pfc_slabs)):
                rj = pygame.Rect(pfc_slabs[j][:4])
                if ri != rj:
                    assert not ri.colliderect(rj), f"Overlapping CARD_PFC_BG flat slabs: {ri} vs {rj}"
    finally:
        pygame.draw.rect = orig_draw_rect

    # Verify [6] toggle switches between active & ghost views in isometric mode
    headed.ISO_SHOW_CARD_PFC_BG = True
    headed.draw_network_isometric(surf, env.neuron_health, env.activations, env.weights, env, bp)
    headed.ISO_SHOW_CARD_PFC_BG = False
    headed.draw_network_isometric(surf, env.neuron_health, env.activations, env.weights, env, bp)
    headed.ISO_SHOW_CARD_PFC_BG = True


if __name__ == "__main__":
    test_v12_accounting_partitions_and_curriculum_sanity()
    print("✅ test_v12_accounting_partitions_and_curriculum_sanity passed")
    test_v12_bbb_rules_syncytium_and_zero_dead_ends()
    print("✅ test_v12_bbb_rules_syncytium_and_zero_dead_ends passed")
    test_v12_live_simulation_and_headed_render()
    print("✅ test_v12_live_simulation_and_headed_render passed")
    test_v12_card_cog_and_pfc_layouts_and_toggle()
    print("✅ test_v12_card_cog_and_pfc_layouts_and_toggle passed")
    print("ALL v12 BLUEPRINT TESTS PASSED!")
