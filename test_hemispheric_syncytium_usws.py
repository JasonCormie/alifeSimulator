"""
test_hemispheric_syncytium_usws.py
==================================
Phase 3 Gate Verification Suite (Rule 6):
1. Visual cortex syncytium connectivity (zero [ISOLATED] V1/SSC domains; Müller glia preserved).
2. Discrete long-range transcallosal fibrous astrocyte bridges & experience-dependent
   structural remodeling (Cooper et al., Nature 2026) with Fire Door seizure quarantine.
3. Unihemispheric Slow-Wave Sleep (USWS) gated by local glial adenosine:
   - Lateralized cortical ACh suppression in sleeping hemisphere
   - Bilaterally symmetric brainstem monoamines (NE, 5-HT)
   - Local glymphatic adenosine clearance while contralateral hemisphere stays awake
   - Strictly bilateral REM sleep (never enters REM during USWS)
"""
import numpy as np
from core.physiology_engine import syncytium_step, brain_step
from core.curriculum import Curriculum
from models.environment import EnvironmentBlueprint
from systems.simulator import WormEnvironment
from test_hemispheric_rules import _make_hemispheric_blueprint


def test_phase3_visual_syncytium_and_fibrous_bridges():
    """Verify V1/SSC are no longer isolated and transcallosal fibrous bridges initialize at 0.60."""
    bp = _make_hemispheric_blueprint()
    adj = bp.syncytium_adjacency
    init_w = bp.syncytium_init_weights

    # Visual cortex & SSC must no longer be isolated
    for dom in ("VISUAL_CORTEX_L", "VISUAL_CORTEX_R", "SSC_L", "SSC_R"):
        d = bp.domain_name_to_idx[dom]
        assert int(np.sum(adj[d])) > 0, f"{dom} must not be isolated in syncytium!"

    # Müller glia insulation preserved: RETINA_L <-> SAC_L connected, RETINA_L <-> V1_L isolated
    d_ret_l = bp.domain_name_to_idx["RETINA_L"]
    d_sac_l = bp.domain_name_to_idx["SAC_L"]
    d_v1_l = bp.domain_name_to_idx["VISUAL_CORTEX_L"]
    d_v1_r = bp.domain_name_to_idx["VISUAL_CORTEX_R"]
    d_olf_l = bp.domain_name_to_idx["OLFACTORY_L"]
    d_olf_r = bp.domain_name_to_idx["OLFACTORY_R"]
    assert adj[d_ret_l, d_sac_l] == 1
    assert adj[d_ret_l, d_v1_l] == 0

    # Transcallosal fibrous astrocyte bridges exist with initial conductance 0.60
    assert adj[d_v1_l, d_v1_r] == 1 and np.isclose(init_w[d_v1_l, d_v1_r], 0.60)
    assert adj[d_olf_l, d_olf_r] == 1 and np.isclose(init_w[d_olf_l, d_olf_r], 0.60)


def test_phase3_experience_dependent_glial_plasticity_and_firedoor():
    """Verify Cooper et al. (2026) co-activity strengthening vs deprivation shrinkage + Ca2+ Fire Door."""
    bp = _make_hemispheric_blueprint()
    nd = bp.num_domains
    d_v1_l = bp.domain_name_to_idx["VISUAL_CORTEX_L"]
    d_v1_r = bp.domain_name_to_idx["VISUAL_CORTEX_R"]
    d_olf_l = bp.domain_name_to_idx["OLFACTORY_L"]
    d_olf_r = bp.domain_name_to_idx["OLFACTORY_R"]

    sync_w = bp.syncytium_init_weights.copy()
    w_v1_init = float(sync_w[d_v1_l, d_v1_r])
    w_olf_init = float(sync_w[d_olf_l, d_olf_r])

    da = np.zeros(nd); se = np.zeros(nd); ne = np.zeros(nd); ach = np.ones(nd)
    ado = np.zeros(nd); stomach = np.array([3000.0]); vlpo = np.zeros(5, dtype=np.int32)
    dom_ca = np.zeros(nd); dom_k = np.full(nd, 4.0); dom_lac = np.full(nd, 1.5)
    dom_ip3 = np.zeros(nd); dom_dser = np.full(nd, 0.35)
    cx43 = np.zeros((nd, 4)); cx43[:, 0] = 0.75

    # Active co-firing on OLF_L/R; unilateral visual deprivation (V1_L silent, V1_R active)
    dom_act = np.full(nd, 0.015)
    dom_act[d_olf_l] = 0.20
    dom_act[d_olf_r] = 0.20
    dom_act[d_v1_l] = 0.0
    dom_act[d_v1_r] = 0.20

    # Shunt lactate from V1_R (3.0) to V1_L (1.0) across fibrous bridge
    dom_lac[d_v1_r] = 3.0
    dom_lac[d_v1_l] = 1.0

    for _ in range(30):
        syncytium_step(
            nd, bp.syncytium_adjacency, da, se, ne, ach, ado, stomach, bp.max_stomach, vlpo,
            6, dom_ca, bp.seizure_threshold, dom_k, dom_lac, dom_ip3, dom_dser, cx43,
            sync_w, dom_act, bp.domain_hemisphere
        )

    assert sync_w[d_olf_l, d_olf_r] > w_olf_init + 0.08, "Co-active olfactory fibrous bridge must strengthen!"
    assert sync_w[d_v1_l, d_v1_r] < w_v1_init - 0.04, "Deprived visual fibrous bridge must retract!"
    assert dom_lac[d_v1_l] > 1.25, "Fibrous bridge must shunt ANLS lactate to taxed contralateral V1!"

    # Verify Fire Door blocks flux during excitotoxic Ca2+ seizure
    dom_ca[d_olf_l] = 3.0  # > seizure_threshold (1.5)
    dom_k[d_olf_l] = 8.0
    dom_k[d_olf_r] = 4.0
    k_before = float(dom_k[d_olf_r])
    # Zero other edges adjacent to OLF_R to isolate the fibrous edge cleanly
    adj_iso = np.zeros_like(bp.syncytium_adjacency)
    adj_iso[d_olf_l, d_olf_r] = 1
    adj_iso[d_olf_r, d_olf_l] = 1
    syncytium_step(
        nd, adj_iso, da, se, ne, ach, ado, stomach, bp.max_stomach, vlpo,
        6, dom_ca, bp.seizure_threshold, dom_k, dom_lac, dom_ip3, dom_dser, cx43,
        sync_w, dom_act, bp.domain_hemisphere
    )
    assert dom_k[d_olf_r] == k_before, "Excitotoxic Ca2+ Fire Door must completely block K+ spillover!"


def test_phase3_unihemispheric_slow_wave_sleep_and_bilateral_rem():
    """Verify Rule 6 USWS: unilateral left sleep clears left ado & drops left ACh while right stays awake & REM stays bilateral."""
    bp = _make_hemispheric_blueprint()
    curr = Curriculum(blueprint=bp)
    env_bp = EnvironmentBlueprint()
    dna = np.zeros(bp.dna_length, dtype=np.float64)
    dna[bp.synapse_count:] = bp.physio_start.copy()
    env = WormEnvironment(dna=dna, blueprint=bp, curriculum=curr, env_blueprint=env_bp, curriculum_tier=4)

    env.allowed_node_mask[:] = True
    env.neuron_health[:] = 1.0
    env.vlpo_state[:] = 0
    env.acetylcholine[:] = 0.90
    env.norepinephrine[:] = 0.40
    env.serotonin[:] = 0.40
    env.stomach[0] = 3000.0
    env.satiety_ghrelin[0] = 0.0
    env.satiety_leptin[0] = 0.8

    left_doms = [d for d in range(bp.num_domains) if bp.domain_hemisphere[d] == -1]
    right_doms = [d for d in range(bp.num_domains) if bp.domain_hemisphere[d] == 1]

    # Fatigue ONLY Left hemisphere (high local adenosine ~85) while Right stays rested (~5)
    # Keep moderate NE/5-HT so global bilateral VLPO Type-1 stays clamped (simulating vigilance while cruising)
    env.adenosine_pool[:] = 5.0
    for d in left_doms:
        env.adenosine_pool[d] = 85.0

    ado_left_start = float(np.mean(env.adenosine_pool[left_doms]))
    for f in range(25):
        env.step(fast_mode=True)

    assert env.vlpo_state[0] == 0, f"Must remain out of global bilateral sleep/REM during USWS (got {env.vlpo_state[0]})"
    assert env.vlpo_state[3] == 1 and env.vlpo_state[4] == 0, f"Expected Left USWS only, got vlpo_state={env.vlpo_state}"

    mean_ach_l = float(np.mean(env.acetylcholine[left_doms]))
    mean_ach_r = float(np.mean(env.acetylcholine[right_doms]))
    assert mean_ach_l < mean_ach_r - 0.25, (
        f"USWS must lateralize cortical ACh drop to sleeping Left hemisphere (L={mean_ach_l:.3f}, R={mean_ach_r:.3f})"
    )

    ado_left_after = float(np.mean(env.adenosine_pool[left_doms]))
    assert ado_left_after < ado_left_start - 10.0, (
        f"Sleeping Left hemisphere must clear local adenosine during USWS ({ado_left_start:.1f} -> {ado_left_after:.1f})"
    )

    # Monoamines remain bilaterally balanced (no unilateral NE/5-HT silencing)
    mean_ne_l = float(np.mean(env.norepinephrine[left_doms]))
    mean_ne_r = float(np.mean(env.norepinephrine[right_doms]))
    assert abs(mean_ne_l - mean_ne_r) < 0.20, (
        f"Brainstem NE should remain bilaterally symmetric during USWS (L={mean_ne_l:.3f}, R={mean_ne_r:.3f})"
    )
