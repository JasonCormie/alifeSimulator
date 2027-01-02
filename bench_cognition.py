#!/usr/bin/env python3
"""
Priority 2: Cognitive & Memory Diagnostic Assay Suite (bench_cognition.py)
==========================================================================
Non-invasive, strictly read-only benchmark probing whether evolved v12
connectomes rely on:
  1. Long-term intra-life plasticity (STDP / STC / synaptic_tags)
  2. Hippocampal (CARD_COG_DG 16 domains) & Cerebellar (CARD_CB) causal circuitry
  3. Short-term working traces (node_traces / calcium) across occlusions
  4. One-shot delay conditioned aversion (+1,000f wake & +300f NREM SHY)
  5. Post-freeze threat-interruption goal recovery (4A occluded vs 4B cue-on)
  6. 20s delayed visceral CTA & familiarity veto (PBN-CGRP -> BLA/CeA/D2/TS)
  7. CARD_CB zero-turn-error, non-collapsed DCN baseline & MesV grip-load servo

Strictly read-only with respect to champions/* and history/*.
Matches runners/headless.py arena geometry (900x800, 25 foods, tier.num_birds).
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import json
import math
import os
import pickle
import sys
import threading
import time
import numpy as np

from core.curriculum import Curriculum
from core.genetics import generate_dna
from models.environment import EnvironmentBlueprint
from models.organism import OrganismBlueprint
from systems.simulator import WormEnvironment, run_amortized_headless_kernel
from systems.state_manager import (
    _upgrade_physio_tail_if_compatible,
    generate_validation_seeds,
    resolve_lineage_seed,
)

# ---------------------------------------------------------------------------
# Snapshot / Restore State Fields (Complete Mutable WormEnvironment State)
# ---------------------------------------------------------------------------
_SNAPSHOT_ARRAY_ATTRS = (
    "activations", "weights", "inputs", "neuron_health", "calcium", "vesicles",
    "node_traces", "metabolic_waste", "neuron_fatigue", "synaptic_tags", "p_struct", "cog_state",
    "vesicular_zinc", "sac_ach", "sac_gaba", "nitric_oxide", "ecb_2ag",
    "lhb_state", "cb_state", "circadian_phase",
    "astrocyte_gaba", "ambient_gaba", "adenosine_pool", "dopamine",
    "serotonin", "norepinephrine", "acetylcholine",
    "domain_calcium", "domain_potassium", "domain_lactate", "domain_ip3",
    "domain_d_serine", "domain_glycine", "oxytocin", "oxt_metabolite",
    "stomach", "melatonin", "vlpo_state", "iprgc_melanopsin", "coma_counter",
    "worm_health", "rem_ach", "satiety_cck", "satiety_leptin",
    "satiety_ghrelin", "a1_receptors", "lc_state", "cx43_state", "dopegal",
    "signal_history", "gaba_b_clamp", "syncytium_weights", "domain_activity",
    "domain_metab_state", "raw_bird_odor", "bird_odor_state", "metab_ema_state",
    "resurrected_nodes", "resurrected_domains", "refractory_timers", "rng_state", "brain_rng_state",
    "csr_indices", "csr_indptr", "csc_indices", "csc_indptr",
    "node_synaptic_maturity",
    "worm_x", "worm_y", "last_worm_x", "last_worm_y", "worm_angle",
    "speed_array", "wind_vec",
    "foods_x", "foods_y", "foods_active",
    "birds_x", "birds_y", "birds_vx", "birds_vy", "birds_active",
    "birds_state", "birds_timer",
    "bots_x", "bots_y", "bots_vx", "bots_vy", "bots_active",
    "bots_state", "bots_timer", "bots_health", "bots_speed",
    "headless_eggs_buffer", "headless_eggs_active",
    "env_objects", "foods_meta",
)

_SNAPSHOT_SCALAR_ATTRS = (
    "frames_lived", "is_dead", "death_reason", "death_reason_code",
    "motor_l", "motor_r", "bite_power", "egg_cooldown",
    "sun_x", "sun_y", "sun_intensity",
)

HIPP_DOMAIN_NAMES = (
    "CORE1_L", "CORE1_R", "CORE2_L", "CORE2_R", "CORE3_L", "CORE3_R",
    "POS_HD_L", "POS_HD_R", "MEC_GRID_L", "MEC_GRID_R",
    "CA3_L", "CA3_R", "CA1_L", "CA1_R", "SUBICULUM_L", "SUBICULUM_R",
)
CB_NUCLEI_DOMAIN_NAMES = ("CB_NUCLEI_L", "CB_NUCLEI_R", "CB_VERMIS_NUCLEI")
CARDINAL_HEADINGS = (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi)
TARGET_BEARINGS_DEG = (-55.0, -40.0, -25.0, 25.0, 40.0, 55.0)


def _wrap_angle(rad):
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def _paired_stats(cond_vals, base_vals):
    diffs = np.asarray(cond_vals, dtype=np.float64) - np.asarray(base_vals, dtype=np.float64)
    n = len(diffs)
    mean_d = float(np.mean(diffs)) if n > 0 else 0.0
    if n > 1:
        se_d = float(np.std(diffs, ddof=1) / math.sqrt(float(n)))
    else:
        se_d = 0.0
    t_val = (mean_d / se_d) if se_d > 1e-12 else 0.0
    base_mean = float(np.mean(base_vals)) if n > 0 else 0.0
    pct = (100.0 * mean_d / base_mean) if abs(base_mean) > 1e-9 else 0.0
    return mean_d, se_d, t_val, pct


def _get_domain_nodes(bp, domain_names):
    nodes = []
    dom_indices = []
    for dname in domain_names:
        if dname in bp.named_domains:
            nodes.extend(int(n) for n in bp.named_domains[dname])
            dom_indices.append(int(bp.domain_name_to_idx[dname]))
    return sorted(set(nodes)), sorted(set(dom_indices))


def make_arena_blueprint(active_tier):
    """Exact match to runners/headless.py arena geometry."""
    return EnvironmentBlueprint(
        width=900.0,
        height=800.0,
        num_foods=25,
        num_birds=int(active_tier.num_birds),
    )


def load_subject_genome(tier=6, species="species_org_v12.json", npz_path=None, island_id=None):
    """Strictly read-only genome + blueprint loader."""
    lineage_seed = resolve_lineage_seed(tier, species_path=species)
    bp = OrganismBlueprint(json_path=species, seed=lineage_seed)
    curr = Curriculum(blueprint=bp, seed=lineage_seed)
    expected_len = getattr(bp, "dna_length", bp.synapse_count + len(bp.physio_start))
    label = f"tier_{tier}"
    recorded_score = None

    if npz_path is not None:
        with np.load(npz_path, allow_pickle=False) as d:
            raw_dna = (d["weights"] if "weights" in d else d["dna"]).copy()
            if "time" in d:
                recorded_score = int(d["time"])
        label = os.path.basename(npz_path)
    elif island_id is not None:
        pkl_path = os.path.join("champions", f"tier_{tier}_state.pkl")
        with open(pkl_path, "rb") as f:
            st = pickle.load(f)
        matched = [isl for isl in st.get("islands", []) if int(isl.get("id", -1)) == int(island_id)]
        if not matched:
            raise ValueError(f"Island {island_id} not found in {pkl_path}")
        isl = matched[0]
        raw_dna = np.array(isl["dna"], dtype=np.float64, copy=True)
        recorded_score = isl.get("best_score")
        label = f"tier_{tier}_I{island_id}_{isl.get('role', '')}"
    else:
        default_npz = os.path.join("champions", f"tier_{tier}_best.npz")
        if os.path.exists(default_npz):
            with np.load(default_npz, allow_pickle=False) as d:
                raw_dna = (d["weights"] if "weights" in d else d["dna"]).copy()
                if "time" in d:
                    recorded_score = int(d["time"])
            label = f"tier_{tier}_best.npz"
        else:
            raw_dna = np.empty(0, dtype=np.float64)
            label = f"synthetic_v12_t{tier}_seed42"

    if len(raw_dna) < bp.synapse_count:
        lineage_seed = 42
        bp = OrganismBlueprint(json_path=species, seed=lineage_seed)
        curr = Curriculum(blueprint=bp, seed=lineage_seed)
        expected_len = getattr(bp, "dna_length", bp.synapse_count + len(bp.physio_start))
        raw_dna = generate_dna(bp, curr, target_tier=int(tier), seed=lineage_seed)
        label = f"synthetic_v12_t{tier}_seed42 (no v12 checkpoint)"
        recorded_score = 0
        print(f"  [INFO] No compatible v12 checkpoint found (syn={bp.synapse_count}); evaluating synthetic v12 baseline genome ({label}).")

    dna = _upgrade_physio_tail_if_compatible(raw_dna, bp, expected_len)
    return {
        "dna": dna,
        "bp": bp,
        "curr": curr,
        "tier": int(tier),
        "lineage_seed": int(lineage_seed),
        "label": label,
        "recorded_score": recorded_score,
    }


def snapshot_env_state(env):
    """Captures a deep snapshot of all mutable state arrays and scalars."""
    arrays = {}
    for attr in _SNAPSHOT_ARRAY_ATTRS:
        arr = getattr(env, attr)
        arrays[attr] = arr.copy()
    scalars = {attr: getattr(env, attr) for attr in _SNAPSHOT_SCALAR_ATTRS}
    return {"arrays": arrays, "scalars": scalars}


def restore_env_state(env, snap):
    """Restores a snapshot in-place without reallocating WormEnvironment buffers."""
    arrays = snap["arrays"]
    for attr in _SNAPSHOT_ARRAY_ATTRS:
        np.copyto(getattr(env, attr), arrays[attr])
    scalars = snap["scalars"]
    for attr in _SNAPSHOT_SCALAR_ATTRS:
        setattr(env, attr, scalars[attr])


def _make_severed_blueprint(bp, src_nodes, dst_exclude_set=None):
    """Shallow-cloned blueprint with outgoing projections from src_nodes severed."""
    bp_copy = copy.copy(bp)
    n = bp.num_neurons
    mask_2d = bp.flat_anatomy_mask.reshape((n, n)).copy()
    src_arr = np.asarray(src_nodes, dtype=np.int32)
    if dst_exclude_set is None:
        mask_2d[src_arr, :] = 0.0
    else:
        ext_dst = np.asarray([j for j in range(n) if j not in dst_exclude_set], dtype=np.int32)
        mask_2d[np.ix_(src_arr, ext_dst)] = 0.0
    bp_copy.flat_anatomy_mask = mask_2d.ravel()
    return bp_copy


def _make_silenced_hipp_blueprint(bp, hipp_dom_indices):
    bp_copy = copy.copy(bp)
    nd_mask = bp.neuro_domains_mask.copy()
    for d_idx in hipp_dom_indices:
        if 0 <= d_idx < len(nd_mask):
            nd_mask[d_idx] = False
    bp_copy.neuro_domains_mask = nd_mask
    return bp_copy


def _apply_silenced_nodes_after_reset(env, node_indices):
    """Silences nodes completely (0 ATP, 0 firing, 0 synapses) post-reset."""
    if not node_indices:
        return
    n = env.blueprint.num_neurons
    idx_arr = np.asarray(node_indices, dtype=np.int32)
    env.allowed_node_mask[idx_arr] = False
    env.neuron_health[idx_arr] = 0.0
    w_2d = env.weights.reshape((n, n))
    w_2d[idx_arr, :] = 0.0
    w_2d[:, idx_arr] = 0.0
    env.compile_sparse_matrices()


def evaluate_life_configurable(
    env,
    max_frames=None,
    post_adult_trace_decay=None,
    post_adult_calcium_decay=None,
    freeze_synaptic_tags=False,
    adult_frame_override=None,
):
    """
    Mirrors WormEnvironment.evaluate_life() identically under default parameters,
    while permitting post-Harrowing adult trace/calcium damping, tag freezing,
    and adult weight-drift measurement in a single continuous run.
    """
    if max_frames is None:
        max_frames = env.env.max_life_frames

    spawn_x = env.worm_x[0]
    spawn_y = env.worm_y[0]
    min_x = spawn_x
    max_x = spawn_x
    min_y = spawn_y
    max_y = spawn_y
    food_eaten_count = 0
    bird_attack_count = 0
    matured_eggs_count = 0
    eggs_laid_count = 0
    egg_cooldown = env.egg_cooldown

    p_emb = float(env.physio_dna[18])
    p_juv = float(env.physio_dna[19])
    adult_start = int(adult_frame_override) if adult_frame_override is not None else int(p_emb + p_juv)
    cur_trace_decay = float(env.blueprint.trace_decay)
    cur_calcium_decay = float(env.blueprint.calcium_decay)
    w_adult = None
    chunk_size = 100

    while not env.is_dead and env.frames_lived < max_frames:
        steps_to_run = min(chunk_size, max_frames - env.frames_lived)
        if env.frames_lived < adult_start and (env.frames_lived + steps_to_run) > adult_start:
            steps_to_run = adult_start - env.frames_lived

        is_adult_now = (env.frames_lived >= adult_start)
        if is_adult_now:
            if w_adult is None:
                w_adult = env.weights.copy()
            if post_adult_trace_decay is not None:
                cur_trace_decay = float(post_adult_trace_decay)
            if post_adult_calcium_decay is not None:
                cur_calcium_decay = float(post_adult_calcium_decay)
            if freeze_synaptic_tags:
                env.synaptic_tags.fill(0.0)

        (
            steps_done, is_dead, death_code,
            food_eaten_count, bird_attack_count, matured_eggs_count,
            min_x, max_x, min_y, max_y, egg_cooldown,
            env.motor_l, env.motor_r, env.bite_power, eggs_laid_count
        ) = run_amortized_headless_kernel(
            steps_to_run, env.frames_lived,
            env.birds_active, env.birds_x, env.birds_y,
            env.birds_vx, env.birds_vy, env.birds_state, env.birds_timer,
            env.bots_active, env.bots_x, env.bots_y, env.bots_vx, env.bots_vy,
            env.bots_state, env.bots_timer, env.bots_health, env.bots_speed,
            env.motor_l, env.motor_r,
            env.blueprint.motor_l, env.blueprint.motor_r, env.motor_nodes,
            env.worm_x, env.worm_y, env.worm_angle, env.stomach, env.worm_health, env.neuron_health,
            env.foods_x, env.foods_y, env.max_stomach, env.spawn_x, env.spawn_y, env.last_worm_x, env.last_worm_y,
            env.blueprint.head_radius, env.foods_active,
            env.blueprint.food_sensor_nodes, env.blueprint.food_sensor_angles, env.blueprint.food_sensor_radii,
            env.blueprint.bird_sensor_nodes, env.blueprint.bird_sensor_angles, env.blueprint.bird_sensor_radii,
            env.blueprint.bots_sensor_nodes, env.blueprint.bots_sensor_angles, env.blueprint.bots_sensor_radii,
            env.blueprint.hot_sensor_indices, env.blueprint.cold_sensor_indices,
            env.activations, env.weights, env.inputs, env.calcium, env.vesicles,
            env.node_traces, env.astrocyte_gaba, env.ambient_gaba, env.dopamine,
            env.serotonin, env.norepinephrine, env.acetylcholine, env.melatonin,
            env.allowed_node_mask, env.resurrected_nodes, env.resurrected_domains, env.coma_counter,
            env.refractory_timers, env.node_to_domain, env.signals, env.blueprint.node_signs,
            env.neuron_fatigue, env.synaptic_tags,
            env.csr_indices, env.csr_indptr, env.csc_indices, env.csc_indptr,
            env.blueprint.num_neurons, env.max_astrocyte_gaba, env.blueprint.gaba_recovery_rate,
            env.blueprint.gaba_atp_tax, env.blueprint.calcium_spike, cur_calcium_decay,
            env.blueprint.vesicle_depletion_rate, env.blueprint.vesicle_recovery_rate,
            env.num_domains, cur_trace_decay, env.blueprint.decay_rate,
            env.blueprint.flat_domains, env.blueprint.domain_offsets, env.blueprint.max_vesicle_pool,
            env.blueprint.flat_anatomy_mask, env.flat_tier_mask,
            env.env.width, env.env.height, env.env.max_life_frames, env.speed_array, env.sun_intensity,
            env.physio_dna, env.env_params,
            env.blueprint.protected_nodes_mask, env.blueprint.neuro_domains_mask,
            env.blueprint.idx_hunger_hypothalamus, env.blueprint.idx_amygdala_bla, env.blueprint.idx_amygdala_cea, env.blueprint.idx_sated,
            env.adenosine_pool, env.metabolic_waste, env.blueprint.idx_pain_int,
            env.blueprint.idx_eye_l, env.blueprint.idx_eye_r, env.vlpo_state, env.blueprint.idx_cpg_pacemaker, env.blueprint.idx_stomach_cramp,
            env.blueprint.idx_touch_l, env.blueprint.idx_touch_r, env.blueprint.idx_pain_l, env.blueprint.idx_pain_r,
            env.blueprint.motor_domain_mask,
            env.blueprint.coma_threshold, env.blueprint.seizure_threshold, env.blueprint.toxic_threshold, env.blueprint.sleep_threshold,
            env.worm_cpg, env.blueprint.neuron_type, env.blueprint.distance_buffer, env.blueprint.r_max,
            env.blueprint.node_biophysics_type,
            env.vesicular_zinc,
            env.sac_ach,
            env.sac_gaba,
            env.circadian_phase, env.blueprint.idx_scn,
            env.blueprint.tactile_sensor_nodes, env.blueprint.tactile_sensor_angles, env.blueprint.tactile_sensor_radii,
            env.bite_power, env.has_bite_actuator, env.idx_bite, env.bite_force,
            env.rem_ach, env.satiety_cck, env.satiety_leptin, env.satiety_ghrelin, env.a1_receptors,
            env.blueprint.syncytium_adjacency,
            env.domain_calcium, env.domain_potassium, env.domain_lactate, env.domain_ip3,
            env.headless_eggs_buffer, env.headless_eggs_active,
            min_x, max_x, min_y, max_y,
            food_eaten_count, bird_attack_count, matured_eggs_count, egg_cooldown,
            env.blueprint.fear_domains_mask,
            env.nitric_oxide,
            getattr(env.blueprint, "visual_domains_mask", None),
            getattr(env.blueprint, "abgc_domains_mask", None),
            getattr(env.blueprint, "dg_domains_mask", None),
            env.phylogenetic_mask,
            env.ecb_2ag,
            env.blueprint.idx_lhb_lateral,
            env.blueprint.idx_lhb_medial,
            env.lhb_state,
            env.domain_d_serine,
            env.domain_glycine,
            env.cb_state,
            getattr(env.blueprint, "idx_io_climbing_l", -1),
            getattr(env.blueprint, "idx_io_climbing_r", -1),
            getattr(env.blueprint, "idx_vestib_proprio_l", -1),
            getattr(env.blueprint, "idx_vestib_proprio_r", -1),
            getattr(env.blueprint, "aldoc_domains_mask", None),
            getattr(env.blueprint, "cerebellar_domains_mask", None),
            env.oxytocin,
            env.oxt_metabolite,
            getattr(env.blueprint, "idx_oxytocin_pvn", -1),
            getattr(env.blueprint, "idx_smell_bots_l", -1),
            getattr(env.blueprint, "idx_smell_bots_r", -1),
            env.iprgc_melanopsin,
            env.lc_state,
            env.cx43_state,
            env.dopegal,
            getattr(env.blueprint, "node_hemisphere", None),
            getattr(env.blueprint, "domain_hemisphere", None),
            env.signal_history,
            getattr(env.blueprint, "splenial_seam_mask", None),
            getattr(env.blueprint, "tau_callosum", 0),
            getattr(env.blueprint, "tau_callosum_fast", 0),
            env.gaba_b_clamp,
            env.syncytium_weights,
            env.domain_activity,
            getattr(env.blueprint, "idx_amygdala_bla_r", -1),
            getattr(env.blueprint, "idx_amygdala_cea_r", -1),
            getattr(env.blueprint, "idx_lhb_lateral_r", -1),
            getattr(env.blueprint, "idx_lhb_medial_r", -1),
            getattr(env.blueprint, "spinal_domain_mask", None),
            float(env.wind_vec[0]),
            float(env.wind_vec[1]),
            env.rng_state,
            getattr(env.blueprint, "deferred_harrowing_mask", None),
            env.food_yield,
            env.egg_cost,
            env.node_metab_weight,
            env.node_synaptic_maturity,
            env.connectome_ratio_u,
            env.radius_ratio_r,
            env.raw_bird_odor,
            env.bird_odor_state,
            env.domain_metab_state,
            env.metab_ema_state,
            eggs_laid_count,
            env.active_mask_one,
            env.dom_active_sync,
            env.brain_scratch_nf,
            env.brain_scratch_nb,
            env.brain_scratch_df,
            env.brain_scratch_di,
            env.brain_scratch_db,
            env.brain_rng_state,
            env.p_struct,
            env.cog_state,
            env.env_objects,
            env.foods_meta,
            getattr(env.blueprint, "sensor_meta", None),
            getattr(env.blueprint, "pos_hd_exc_nodes", None),
            getattr(env.blueprint, "mec_grid_exc_nodes", None),
            getattr(env.blueprint, "node_in_domain_pos", None),
            getattr(env.blueprint, "hipp_pfc_nodes", None),
            getattr(env.blueprint, "syncytium_edges", None),
            True,
            env.oestrous_state,
            env.bots_oestrous_phase,
            getattr(env.blueprint, "chemosensory_domains_mask", None),
            getattr(env.blueprint, "node_subtype_id", None),
        )

        env.frames_lived += steps_done
        env.is_dead = is_dead
        env.death_reason_code = death_code
        env.egg_cooldown = egg_cooldown

        if not env.is_dead and env.active_neuron_health_mean < env.brain_damage_threshold:
            env.is_dead = True
            env.death_reason_code = 7
            break

    if env.is_dead:
        if env.death_reason_code == 0: env.death_reason = "Immortality Achieved"
        elif env.death_reason_code == 1: env.death_reason = "Paralyzed"
        elif env.death_reason_code == 2: env.death_reason = "Starved"
        elif env.death_reason_code == 3: env.death_reason = "Executed for the sin of sloth"
        elif env.death_reason_code == 4: env.death_reason = "Brain Dead"
        elif env.death_reason_code == 5: env.death_reason = "The mind was strong, but the body was weak"
        elif env.death_reason_code == 6: env.death_reason = "Catatonic Stupor"
        elif env.death_reason_code == 7: env.death_reason = "Heavily Brain Damaged"
        else: env.death_reason = "Unknown Matrix Glitch"

    food_bonus = 0
    for i in range(1, food_eaten_count + 1):
        food_bonus += int(5000 / i)

    egg_bonus = 0
    for i in range(1, eggs_laid_count + 1):
        egg_bonus += int(4000 / i)
    for i in range(1, matured_eggs_count + 1):
        egg_bonus += int(16000 / i)

    surviving_fracs = []
    for e_idx in range(len(env.headless_eggs_active)):
        if env.headless_eggs_active[e_idx]:
            rem_t = float(env.headless_eggs_buffer[e_idx, 0])
            e_hlth = float(env.headless_eggs_buffer[e_idx, 3])
            if e_hlth > 0.0:
                prog = max(0.0, min(1.0, (250.0 - rem_t) / 250.0))
                hlth_frac = max(0.0, min(1.0, e_hlth / 50.0))
                surviving_fracs.append(prog * hlth_frac)
    if surviving_fracs:
        surviving_fracs.sort(reverse=True)
        for idx_s, frac in enumerate(surviving_fracs):
            rank_i = matured_eggs_count + idx_s + 1
            if rank_i <= max(eggs_laid_count, matured_eggs_count + len(surviving_fracs)):
                egg_bonus += int(round((16000.0 / float(rank_i)) * frac))

    dx = max(abs(max_x - spawn_x), abs(min_x - spawn_x))
    dy = max(abs(max_y - spawn_y), abs(min_y - spawn_y))
    safe_dist = dx if dx > dy else dy
    if env.spawn_radius is not None:
        safe_dist = min(float(env.spawn_radius), safe_dist)

    env.last_food_eaten_count = int(food_eaten_count)
    env.last_eggs_laid_count = int(eggs_laid_count)
    env.last_matured_eggs_count = int(matured_eggs_count)
    env.last_bird_attack_count = int(bird_attack_count)
    env.last_adult_weight_drift_l1 = float(np.sum(np.abs(env.weights - w_adult))) if w_adult is not None else 0.0

    life_score = int((env.frames_lived // 10) + safe_dist + food_bonus + egg_bonus - (bird_attack_count * 1000))
    return max(1, life_score)


# ---------------------------------------------------------------------------
# Assay 1: Virtual Lesion & Plasticity Ablation Battery
# ---------------------------------------------------------------------------
def run_assay_1_lesions(subject, seeds, max_frames=3600, workers=8):
    bp = subject["bp"]
    curr = subject["curr"]
    tier = subject["tier"]
    dna = subject["dna"]
    active_tier = curr.get_tier(tier)
    starting_yolk = getattr(active_tier, "starting_yolk", 1000.0)
    syn_cnt = bp.synapse_count

    hipp_nodes, hipp_doms = _get_domain_nodes(bp, HIPP_DOMAIN_NAMES)
    cb_nuc_nodes, _ = _get_domain_nodes(bp, CB_NUCLEI_DOMAIN_NAMES)
    hipp_set = set(hipp_nodes)
    cb_set = set(cb_nuc_nodes)

    bp_hipp_cut = _make_severed_blueprint(bp, hipp_nodes, dst_exclude_set=hipp_set)
    bp_hipp_sil = _make_silenced_hipp_blueprint(bp, hipp_doms)
    bp_cb_cut = _make_severed_blueprint(bp, cb_nuc_nodes, dst_exclude_set=cb_set)

    dna_lr0 = dna.copy()
    dna_lr0[syn_cnt + 0] = 0.0   # worm_lr
    if len(dna_lr0) > syn_cnt + 29:
        dna_lr0[syn_cnt + 29] = 0.0  # p_cb_ltd_gate

    dna_nocb = dna.copy()
    if len(dna_nocb) > syn_cnt + 28:
        dna_nocb[syn_cnt + 28] = 0.0  # p_cb_forward_gain
    if len(dna_nocb) > syn_cnt + 29:
        dna_nocb[syn_cnt + 29] = 0.0  # p_cb_ltd_gate

    cond_specs = {
        "INTACT": (bp, dna, {}, None),
        "HIPP_OUTPUT_SEVERED": (bp_hipp_cut, dna, {}, None),
        "HIPP_SILENCED": (bp_hipp_sil, dna, {}, hipp_nodes),
        "FREEZE_STDP_LR0": (bp, dna_lr0, {"freeze_synaptic_tags": True}, None),
        "DAMP_SHORT_TERM_TRACES": (
            bp,
            dna,
            {
                "post_adult_trace_decay": 0.25,
                "post_adult_calcium_decay": min(0.80, float(bp.calcium_decay) * 3.0),
            },
            None,
        ),
        "CEREBELLUM_ABLATED": (bp_cb_cut, dna_nocb, {}, None),
    }

    tls = threading.local()

    def _get_env(cond_name):
        envs = getattr(tls, "envs", None)
        if envs is None:
            envs = {}
            tls.envs = envs
        if cond_name not in envs:
            c_bp, c_dna, _, _ = cond_specs[cond_name]
            env_bp = make_arena_blueprint(active_tier)
            envs[cond_name] = WormEnvironment(
                c_dna, c_bp, curr, starting_yolk=starting_yolk,
                env_blueprint=env_bp, curriculum_tier=tier
            )
        return envs[cond_name]

    def _eval_task(task):
        cond_name, seed_idx, life_seed = task
        _, c_dna, kw, silence_nodes = cond_specs[cond_name]
        env = _get_env(cond_name)
        env.reset(dna=c_dna, starting_yolk=starting_yolk, curriculum_tier=tier, life_seed=int(life_seed))
        if silence_nodes is not None:
            _apply_silenced_nodes_after_reset(env, silence_nodes)
        score = evaluate_life_configurable(env, max_frames=max_frames, **kw)
        return (
            cond_name, seed_idx, score,
            int(env.last_food_eaten_count),
            int(env.last_matured_eggs_count),
            int(env.last_bird_attack_count),
            int(env.frames_lived),
            float(env.last_adult_weight_drift_l1),
        )

    tasks = [
        (cond_name, s_idx, int(sd))
        for cond_name in cond_specs
        for s_idx, sd in enumerate(seeds)
    ]

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        results = list(ex.map(_eval_task, tasks))
    elapsed = time.perf_counter() - t0

    raw = {c: [None] * len(seeds) for c in cond_specs}
    for cond_name, s_idx, sc, meals, eggs, strikes, fr, drift in results:
        raw[cond_name][s_idx] = (sc, meals, eggs, strikes, fr, drift)

    base_scores = [r[0] for r in raw["INTACT"]]
    summary = {}
    for cond_name in cond_specs:
        rows = raw[cond_name]
        scores = [r[0] for r in rows]
        mean_d, se_d, t_val, pct = _paired_stats(scores, base_scores)
        summary[cond_name] = {
            "mean_score": float(np.mean(scores)),
            "mean_diff": mean_d,
            "se_diff": se_d,
            "paired_t": t_val,
            "pct_delta": pct,
            "mean_meals": float(np.mean([r[1] for r in rows])),
            "mean_matured_eggs": float(np.mean([r[2] for r in rows])),
            "mean_bird_strikes": float(np.mean([r[3] for r in rows])),
            "mean_frames": float(np.mean([r[4] for r in rows])),
            "mean_adult_weight_drift_l1": float(np.mean([r[5] for r in rows])),
        }

    return {
        "n_seeds": len(seeds),
        "max_frames": int(max_frames),
        "hipp_node_count": len(hipp_nodes),
        "cb_nuclei_count": len(cb_nuc_nodes),
        "elapsed_s": elapsed,
        "conditions": summary,
    }


# ---------------------------------------------------------------------------
# Standardized Post-Maturation Adult State Builder (Assays 2, 3, 4)
# ---------------------------------------------------------------------------
def _build_adult_base_env(subject, stomach_frac=0.30, life_seed=101):
    bp = subject["bp"]
    curr = subject["curr"]
    tier = subject["tier"]
    dna = subject["dna"]
    active_tier = curr.get_tier(tier)
    starting_yolk = getattr(active_tier, "starting_yolk", 1000.0)
    env_bp = make_arena_blueprint(active_tier)

    env = WormEnvironment(
        dna, bp, curr, starting_yolk=starting_yolk,
        env_blueprint=env_bp, curriculum_tier=tier
    )
    env.reset(dna=dna, starting_yolk=starting_yolk, curriculum_tier=tier, life_seed=int(life_seed))

    p_emb = float(env.physio_dna[18])
    p_juv = float(env.physio_dna[19])
    adult_frame = int(p_emb + p_juv) + 60
    evaluate_life_configurable(env, max_frames=adult_frame)

    # Align to bright high-noon phase strictly >= adult_frame
    adult_noon = (adult_frame // 3000) * 3000 + 750
    if adult_noon < adult_frame:
        adult_noon += 3000

    env.is_dead = False
    env.death_reason = "NONE"
    env.death_reason_code = 0
    env.frames_lived = adult_noon
    env.worm_health[0] = 100.0
    env.stomach[0] = stomach_frac * env.max_stomach
    env.vlpo_state.fill(0)
    env.adenosine_pool.fill(10.0)
    env.melatonin.fill(0.0)
    env.circadian_phase[0] = 0.5 * math.pi
    env.lc_state[10] = 0.0
    env.lc_state[11] = 0.0
    env.lc_state[12] = 0.0
    env.coma_counter.fill(0)
    env.wind_vec[:] = 0.0
    env.birds_active.fill(False)
    env.bots_active.fill(False)
    # Isolate psychophysics chamber from Priority 4 arena obstacles/zones/toxins
    env.env_objects.fill(0.0)
    env.env_objects[25, 0] = -1.0
    env.env_objects[25, 3] = 20.0
    env.foods_meta.fill(0.0)
    env.foods_meta[:, 3] = 1.0
    env.foods_meta[:, 4] = -1.0
    env.foods_active.fill(False)
    env.worm_x[0] = 450.0
    env.worm_y[0] = 400.0
    env.last_worm_x[0] = 450.0
    env.last_worm_y[0] = 400.0
    env.worm_angle[0] = 0.0
    env.env_objects.fill(0.0)
    env.env_objects[25, 0] = -1.0
    env.env_objects[25, 3] = 20.0
    env.foods_meta.fill(0.0)
    env.foods_meta[:, 3] = 1.0
    env.foods_meta[:, 4] = -1.0
    env.speed_array.fill(0.0)
    env.motor_l = 0.0
    env.motor_r = 0.0
    env.bite_power = 0.0
    env.egg_cooldown = 999999
    return env, snapshot_env_state(env)


def _step_probe_with_non_eating(env, orig_env_params):
    no_eat = orig_env_params.copy()
    no_eat[1] = 0.5  # p_eat_dist tiny so food stays stationary on arrival
    env.env_params = no_eat
    try:
        env.step(fast_mode=True)
    finally:
        env.env_params = orig_env_params


# ---------------------------------------------------------------------------
# Assay 2: Sensory Occlusion / Plume-Drop Persistence (40f / 80f / 120f)
# ---------------------------------------------------------------------------
def run_assay_2_occlusion(subject, workers=8):
    t0 = time.perf_counter()
    bp = subject["bp"]
    curr = subject["curr"]
    tier = subject["tier"]
    dna = subject["dna"]
    active_tier = curr.get_tier(tier)
    starting_yolk = getattr(active_tier, "starting_yolk", 1000.0)
    hipp_nodes, _ = _get_domain_nodes(bp, HIPP_DOMAIN_NAMES)
    hipp_set = set(hipp_nodes)
    ext_dst = np.asarray([j for j in range(bp.num_neurons) if j not in hipp_set], dtype=np.int32)
    hipp_arr = np.asarray(hipp_nodes, dtype=np.int32)

    _, base_snap = _build_adult_base_env(subject, stomach_frac=0.30, life_seed=101)
    horizons = (40, 80, 120)
    conds = ("CUE_ON", "OCCLUDED_INTACT", "OCCLUDED_NO_HIPP", "OCCLUDED_TRACE_WIPED")

    tls = threading.local()

    def _get_env():
        e = getattr(tls, "env", None)
        if e is None:
            e = WormEnvironment(
                dna, bp, curr, starting_yolk=starting_yolk,
                env_blueprint=make_arena_blueprint(active_tier), curriculum_tier=tier
            )
            tls.env = e
        return e

    def _run_trial(args):
        heading, deg = args
        env = _get_env()
        orig_env_params = env.env_params
        theta = math.radians(deg)
        restore_env_state(env, base_snap)
        env.worm_x[0] = 450.0
        env.worm_y[0] = 400.0
        env.last_worm_x[0] = 450.0
        env.last_worm_y[0] = 400.0
        env.worm_angle[0] = heading
        tx = 450.0 + 135.0 * math.cos(heading + theta)
        ty = 400.0 + 135.0 * math.sin(heading + theta)
        gx = 450.0 + 135.0 * math.cos(heading - theta)
        gy = 400.0 + 135.0 * math.sin(heading - theta)
        env.foods_x[0] = tx
        env.foods_y[0] = ty
        env.foods_active[0] = True

        # Phase A: 45-frame Lock-On (stop early if <75 px to avoid pre-occlusion arrival)
        for _ in range(45):
            _step_probe_with_non_eating(env, orig_env_params)
            if math.hypot(tx - env.worm_x[0], ty - env.worm_y[0]) < 75.0:
                break

        occ_snap = snapshot_env_state(env)
        d_t0 = math.hypot(tx - env.worm_x[0], ty - env.worm_y[0])
        d_g0 = math.hypot(gx - env.worm_x[0], gy - env.worm_y[0])
        disc0 = d_g0 - d_t0

        trial_res = {}
        for cond in conds:
            restore_env_state(env, occ_snap)
            env.foods_active[0] = (cond == "CUE_ON")
            if cond == "OCCLUDED_NO_HIPP":
                w2 = env.weights.reshape((bp.num_neurons, bp.num_neurons))
                w2[np.ix_(hipp_arr, ext_dst)] = 0.0
                env.compile_sparse_matrices()
            elif cond == "OCCLUDED_TRACE_WIPED":
                env.node_traces.fill(0.0)
                env.calcium.fill(0.0)
                env.sac_ach.fill(0.0)
                env.sac_gaba.fill(0.0)
                env.cb_state.fill(0.0)
                env.signal_history.fill(0.0)

            trial_res[cond] = {}
            for step_i in range(1, 121):
                _step_probe_with_non_eating(env, orig_env_params)
                if step_i in horizons:
                    d_t = math.hypot(tx - env.worm_x[0], ty - env.worm_y[0])
                    d_g = math.hypot(gx - env.worm_x[0], gy - env.worm_y[0])
                    ang_to_t = math.atan2(ty - env.worm_y[0], tx - env.worm_x[0])
                    trial_res[cond][step_i] = (
                        d_t0 - d_t,
                        (d_g - d_t) - disc0,
                        math.cos(_wrap_angle(env.worm_angle[0] - ang_to_t)),
                        1.0 if d_t <= 25.0 else 0.0,
                    )
        return trial_res

    trials = [(h, d) for h in CARDINAL_HEADINGS for d in TARGET_BEARINGS_DEG]
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        all_res = list(ex.map(_run_trial, trials))

    records = {c: {h: {"vmg": [], "lat_disc": [], "align": [], "arrived": []} for h in horizons} for c in conds}
    for tr in all_res:
        for cond in conds:
            for h in horizons:
                vmg, ldisc, aln, arr = tr[cond][h]
                records[cond][h]["vmg"].append(vmg)
                records[cond][h]["lat_disc"].append(ldisc)
                records[cond][h]["align"].append(aln)
                records[cond][h]["arrived"].append(arr)

    out = {"n_trials": len(trials), "elapsed_s": time.perf_counter() - t0, "conditions": {}}
    for cond in conds:
        out["conditions"][cond] = {}
        for h in horizons:
            r = records[cond][h]
            out["conditions"][cond][str(h)] = {
                "vmg_px": float(np.mean(r["vmg"])),
                "lat_disc_px": float(np.mean(r["lat_disc"])),
                "heading_align": float(np.mean(r["align"])),
                "arrival_pct": 100.0 * float(np.mean(r["arrived"])),
            }
    return out


# ---------------------------------------------------------------------------
# Assay 3: One-Shot Delay Conditioned Aversion (+1,000f Wake & +300f NREM SHY)
# ---------------------------------------------------------------------------
def _place_cs_bot(env, cs_side, dist=38.0):
    ang = env.worm_angle[0] + (cs_side * math.radians(35.0))
    env.bots_active[0] = True
    env.bots_health[0] = 100.0
    env.bots_speed[0] = 0.0
    env.bots_x[0] = max(15.0, min(env.env.width - 15.0, env.worm_x[0] + dist * math.cos(ang)))
    env.bots_y[0] = max(15.0, min(env.env.height - 15.0, env.worm_y[0] + dist * math.sin(ang)))


def _probe_cs_recall(env, snap, heading, cs_side, bp):
    restore_env_state(env, snap)
    env.worm_x[0] = 450.0
    env.worm_y[0] = 400.0
    env.last_worm_x[0] = 450.0
    env.last_worm_y[0] = 400.0
    env.worm_angle[0] = heading
    env.foods_active.fill(False)
    env.birds_active.fill(False)
    env.bots_active.fill(False)
    # Isolate psychophysics chamber from Priority 4 arena obstacles/zones/toxins
    env.env_objects.fill(0.0)
    env.env_objects[25, 0] = -1.0
    env.env_objects[25, 3] = 20.0
    env.foods_meta.fill(0.0)
    env.foods_meta[:, 3] = 1.0
    env.foods_meta[:, 4] = -1.0
    env.vlpo_state.fill(0)
    env.adenosine_pool.fill(10.0)
    env.melatonin.fill(0.0)
    env.worm_health[0] = 100.0
    env.stomach[0] = max(env.stomach[0], 0.55 * env.max_stomach)
    env.egg_cooldown = 999999

    ang_start = float(env.worm_angle[0])
    cea_vals = []
    fear_doms = np.where(bp.fear_domains_mask)[0]
    gaba_vals = []
    orig_ep = env.env_params
    for _ in range(30):
        _place_cs_bot(env, cs_side, dist=38.0)
        _step_probe_with_non_eating(env, orig_ep)
        cea = 0.0
        if bp.idx_amygdala_cea >= 0:
            cea = max(cea, float(env.activations[bp.idx_amygdala_cea]))
        if getattr(bp, "idx_amygdala_cea_r", -1) >= 0:
            cea = max(cea, float(env.activations[bp.idx_amygdala_cea_r]))
        cea_vals.append(cea)
        if len(fear_doms) > 0:
            gaba_vals.append(float(np.mean(env.ambient_gaba[fear_doms])))
    avoid_deg = math.degrees(-cs_side * _wrap_angle(float(env.worm_angle[0]) - ang_start))
    return avoid_deg, float(np.mean(cea_vals)), (float(np.mean(gaba_vals)) if gaba_vals else 0.0)


def _run_aversion_regime(subject, worm_lr_override=None, workers=8):
    t0 = time.perf_counter()
    bp = subject["bp"]
    curr = subject["curr"]
    tier = subject["tier"]
    dna = subject["dna"]
    active_tier = curr.get_tier(tier)
    starting_yolk = getattr(active_tier, "starting_yolk", 1000.0)
    env0, base_snap = _build_adult_base_env(subject, stomach_frac=0.60, life_seed=202)
    native_lr = float(env0.physio_dna[0])
    eff_lr = float(worm_lr_override) if worm_lr_override is not None else native_lr

    tls = threading.local()

    def _get_env():
        e = getattr(tls, "env", None)
        if e is None:
            e = WormEnvironment(
                dna, bp, curr, starting_yolk=starting_yolk,
                env_blueprint=make_arena_blueprint(active_tier), curriculum_tier=tier
            )
            tls.env = e
        return e

    def _run_trial_grp(args):
        heading, cs_side, grp = args
        env = _get_env()
        orig_ep = env.env_params
        restore_env_state(env, base_snap)
        env.physio_dna[0] = eff_lr
        env.worm_x[0] = 450.0
        env.worm_y[0] = 400.0
        env.last_worm_x[0] = 450.0
        env.last_worm_y[0] = 400.0
        env.worm_angle[0] = heading
        env.foods_active.fill(False)
        env.birds_active.fill(False)
        env.bots_active.fill(False)
        env.synaptic_tags.fill(0.0)

        for t in range(170):
            env.worm_health[0] = 100.0
            env.birds_active[0] = False
            env.bots_active[0] = False

            cs_on = False
            us_on = False
            if grp == "PAIRED":
                if 130 <= t < 150:
                    cs_on = True
                if 145 <= t < 150:
                    us_on = True
            elif grp == "UNPAIRED":
                if 0 <= t < 5:
                    us_on = True
                if 130 <= t < 150:
                    cs_on = True
            else:
                if 130 <= t < 150:
                    cs_on = True

            if cs_on:
                _place_cs_bot(env, cs_side, dist=38.0)
            if us_on:
                env.birds_active[0] = True
                env.birds_x[0] = env.worm_x[0]
                env.birds_y[0] = env.worm_y[0]
                env.birds_state[0] = 2
                env.birds_timer[0] = 0

            _step_probe_with_non_eating(env, orig_ep)
            env.worm_health[0] = 100.0

        tag_sum = float(np.sum(np.abs(env.synaptic_tags))) if grp == "PAIRED" else 0.0

        # 1,000-frame waking retention
        env.birds_active.fill(False)
        env.bots_active.fill(False)
        env.foods_active.fill(True)
        env.stomach[0] = max(env.stomach[0], 0.55 * env.max_stomach)
        env.egg_cooldown = 999999
        evaluate_life_configurable(env, max_frames=env.frames_lived + 1000)

        snap_1000 = snapshot_env_state(env)
        w_1000 = env.weights.copy()

        # 300-frame physiological NREM sleep / Homer1a SHY consolidation
        cur_f = env.frames_lived
        night_f = (cur_f // 3000) * 3000 + 2250
        if night_f < cur_f:
            night_f += 3000
        env.frames_lived = night_f
        env.circadian_phase[0] = 1.5 * math.pi
        env.adenosine_pool.fill(95.0)
        env.melatonin[0] = 0.95
        env.norepinephrine.fill(0.02)
        env.serotonin.fill(0.02)
        env.stomach[0] = max(env.stomach[0], 0.65 * env.max_stomach)
        env.foods_active.fill(False)
        env.birds_active.fill(False)
        env.bots_active.fill(False)
        env.is_dead = False
        env.death_reason_code = 0

        nrem_f = 0
        for _ in range(300):
            env.step(fast_mode=True)
            if int(env.vlpo_state[0]) == 1:
                nrem_f += 1
            env.worm_health[0] = 100.0
            env.stomach[0] = max(env.stomach[0], 0.55 * env.max_stomach)

        snap_1300 = snapshot_env_state(env)
        w_1300 = env.weights.copy()

        av_pre, cea_pre, gaba_pre = _probe_cs_recall(env, snap_1000, heading, cs_side, bp)
        av_post, cea_post, gaba_post = _probe_cs_recall(env, snap_1300, heading, cs_side, bp)
        return (heading, cs_side, grp, tag_sum, nrem_f, w_1000, w_1300, av_pre, cea_pre + gaba_pre, av_post, cea_post + gaba_post)

    tasks = [(h, s, g) for h in CARDINAL_HEADINGS for s in (-1.0, 1.0) for g in ("PAIRED", "UNPAIRED", "NAIVE")]
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        results = list(ex.map(_run_trial_grp, tasks))

    by_trial = {}
    for row in results:
        key = (row[0], row[1])
        by_trial.setdefault(key, {})[row[2]] = row

    pre_avoid = {"PAIRED": [], "UNPAIRED": [], "NAIVE": []}
    post_avoid = {"PAIRED": [], "UNPAIRED": [], "NAIVE": []}
    pre_cea_delta = []
    post_cea_delta = []
    pre_div_l1 = []
    post_div_l1 = []
    tags_l1 = []
    nrem_counts = []
    for key, gmap in by_trial.items():
        tags_l1.append(gmap["PAIRED"][3])
        nrem_counts.append(gmap["PAIRED"][4])
        pre_div_l1.append(float(np.sum(np.abs(gmap["PAIRED"][5] - gmap["UNPAIRED"][5]))))
        post_div_l1.append(float(np.sum(np.abs(gmap["PAIRED"][6] - gmap["UNPAIRED"][6]))))
        for grp in ("PAIRED", "UNPAIRED", "NAIVE"):
            pre_avoid[grp].append(gmap[grp][7])
            post_avoid[grp].append(gmap[grp][9])
        pre_cea_delta.append(gmap["PAIRED"][8] - gmap["UNPAIRED"][8])
        post_cea_delta.append(gmap["PAIRED"][10] - gmap["UNPAIRED"][10])

    mean_pre_div = float(np.mean(pre_div_l1))
    mean_post_div = float(np.mean(post_div_l1))
    ret_pct = (100.0 * mean_post_div / mean_pre_div) if mean_pre_div > 1e-12 else 0.0

    return {
        "worm_lr": eff_lr,
        "n_trials": len(CARDINAL_HEADINGS) * 2,
        "elapsed_s": time.perf_counter() - t0,
        "mean_active_tags_l1": float(np.mean(tags_l1)),
        "mean_nrem_frames": float(np.mean(nrem_counts)),
        "pre_sleep": {
            "assoc_weight_div_l1": mean_pre_div,
            "avoid_paired_deg": float(np.mean(pre_avoid["PAIRED"])),
            "avoid_unpaired_deg": float(np.mean(pre_avoid["UNPAIRED"])),
            "avoid_naive_deg": float(np.mean(pre_avoid["NAIVE"])),
            "delta_avoid_deg": float(np.mean(pre_avoid["PAIRED"]) - np.mean(pre_avoid["UNPAIRED"])),
            "cea_gaba_delta": float(np.mean(pre_cea_delta)),
        },
        "post_sleep": {
            "assoc_weight_div_l1": mean_post_div,
            "engram_retention_pct": ret_pct,
            "avoid_paired_deg": float(np.mean(post_avoid["PAIRED"])),
            "avoid_unpaired_deg": float(np.mean(post_avoid["UNPAIRED"])),
            "avoid_naive_deg": float(np.mean(post_avoid["NAIVE"])),
            "delta_avoid_deg": float(np.mean(post_avoid["PAIRED"]) - np.mean(post_avoid["UNPAIRED"])),
            "cea_gaba_delta": float(np.mean(post_cea_delta)),
        },
    }


def run_assay_3_aversion(subject, workers=8):
    return {
        "NATIVE_LR": _run_aversion_regime(subject, worm_lr_override=None, workers=workers),
        "UNLOCKED_LR_005": _run_aversion_regime(subject, worm_lr_override=0.05, workers=workers),
    }


# ---------------------------------------------------------------------------
# Assay 4: Threat-Interruption Goal Recovery (4A Occluded vs 4B Cue-On)
# ---------------------------------------------------------------------------
def run_assay_4_threat_recovery(subject, workers=8):
    t0 = time.perf_counter()
    bp = subject["bp"]
    curr = subject["curr"]
    tier = subject["tier"]
    dna = subject["dna"]
    active_tier = curr.get_tier(tier)
    starting_yolk = getattr(active_tier, "starting_yolk", 1000.0)
    _, base_snap = _build_adult_base_env(subject, stomach_frac=0.30, life_seed=303)
    _, hipp_doms = _get_domain_nodes(bp, HIPP_DOMAIN_NAMES)

    conds = ("CTRL_NO_BIRD_OCCLUDED", "4A_BIRD_FREEZE_OCCLUDED", "4B_BIRD_FREEZE_CUE_ON")
    tls = threading.local()

    def _get_env():
        e = getattr(tls, "env", None)
        if e is None:
            e = WormEnvironment(
                dna, bp, curr, starting_yolk=starting_yolk,
                env_blueprint=make_arena_blueprint(active_tier), curriculum_tier=tier
            )
            tls.env = e
        return e

    def _run_trial(args):
        heading, deg = args
        env = _get_env()
        orig_ep = env.env_params
        theta = math.radians(deg)
        restore_env_state(env, base_snap)
        env.worm_x[0] = 450.0
        env.worm_y[0] = 400.0
        env.last_worm_x[0] = 450.0
        env.last_worm_y[0] = 400.0
        env.worm_angle[0] = heading
        tx = 450.0 + 135.0 * math.cos(heading + theta)
        ty = 400.0 + 135.0 * math.sin(heading + theta)
        gx = 450.0 + 135.0 * math.cos(heading - theta)
        gy = 400.0 + 135.0 * math.sin(heading - theta)
        env.foods_x[0] = tx
        env.foods_y[0] = ty
        env.foods_active[0] = True

        pre_speeds = []
        for _ in range(40):
            _step_probe_with_non_eating(env, orig_ep)
            pre_speeds.append(float(env.speed_array[0]))
            if math.hypot(tx - env.worm_x[0], ty - env.worm_y[0]) < 75.0:
                break
        pre_spd = max(0.05, float(np.mean(pre_speeds[-10:])))
        p1_snap = snapshot_env_state(env)

        trial_out = {}
        for cond in conds:
            restore_env_state(env, p1_snap)
            env.foods_active[0] = False
            env.birds_active[0] = False

            freeze_f = 0
            bird_speeds = []
            peak_gaba = 0.0
            for _ in range(35):
                if cond != "CTRL_NO_BIRD_OCCLUDED":
                    env.birds_active[0] = True
                    env.birds_state[0] = 2
                    env.birds_timer[0] = 0
                    b_ang = env.worm_angle[0] + 0.35
                    env.birds_x[0] = max(15.0, min(env.env.width - 15.0, env.worm_x[0] + 42.0 * math.cos(b_ang)))
                    env.birds_y[0] = max(15.0, min(env.env.height - 15.0, env.worm_y[0] + 42.0 * math.sin(b_ang)))
                _step_probe_with_non_eating(env, orig_ep)
                env.worm_health[0] = 100.0
                if env.lc_state[10] > 0.5:
                    freeze_f += 1
                bird_speeds.append(float(env.speed_array[0]))
                if hipp_doms:
                    peak_gaba = max(peak_gaba, float(np.max(env.ambient_gaba[hipp_doms])))

            env.birds_active[0] = False
            env.foods_active[0] = (cond == "4B_BIRD_FREEZE_CUE_ON")
            d_t0 = math.hypot(tx - env.worm_x[0], ty - env.worm_y[0])
            d_g0 = math.hypot(gx - env.worm_x[0], gy - env.worm_y[0])
            disc0 = d_g0 - d_t0
            re_move_lat = 70
            moved = False
            for rf in range(1, 71):
                _step_probe_with_non_eating(env, orig_ep)
                if not moved and float(env.speed_array[0]) >= 0.25:
                    re_move_lat = rf
                    moved = True

            d_t = math.hypot(tx - env.worm_x[0], ty - env.worm_y[0])
            d_g = math.hypot(gx - env.worm_x[0], gy - env.worm_y[0])
            ang_to_t = math.atan2(ty - env.worm_y[0], tx - env.worm_x[0])
            trial_out[cond] = (
                d_t0 - d_t,
                (d_g - d_t) - disc0,
                math.cos(_wrap_angle(env.worm_angle[0] - ang_to_t)),
                float(freeze_f),
                float(np.mean(bird_speeds)) / pre_spd,
                float(re_move_lat),
                peak_gaba,
            )
        return trial_out

    trials = [(h, d) for h in CARDINAL_HEADINGS for d in TARGET_BEARINGS_DEG]
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        all_res = list(ex.map(_run_trial, trials))

    metrics = {
        c: {"vmg": [], "lat_disc": [], "align": [], "freeze_frames": [], "speed_ratio": [], "re_move_lat": [], "peak_hipp_gaba": []}
        for c in conds
    }
    for tr in all_res:
        for cond in conds:
            vmg, ldisc, aln, ff, sr, rml, pg = tr[cond]
            m = metrics[cond]
            m["vmg"].append(vmg)
            m["lat_disc"].append(ldisc)
            m["align"].append(aln)
            m["freeze_frames"].append(ff)
            m["speed_ratio"].append(sr)
            m["re_move_lat"].append(rml)
            m["peak_hipp_gaba"].append(pg)

    out = {"n_trials": len(trials), "elapsed_s": time.perf_counter() - t0, "conditions": {}}
    for cond in conds:
        m = metrics[cond]
        out["conditions"][cond] = {
            "vmg_px": float(np.mean(m["vmg"])),
            "lat_disc_px": float(np.mean(m["lat_disc"])),
            "heading_align": float(np.mean(m["align"])),
            "mean_freeze_frames": float(np.mean(m["freeze_frames"])),
            "speed_suppression_ratio": float(np.mean(m["speed_ratio"])),
            "re_move_latency_f": float(np.mean(m["re_move_lat"])),
            "peak_hipp_gaba": float(np.mean(m["peak_hipp_gaba"])),
        }
    return out


# ---------------------------------------------------------------------------
# Assay 5: 20s Delayed Visceral CTA & Familiarity Veto
# ---------------------------------------------------------------------------
def run_assay_5_delayed_visceral_cta(subject):
    """Compares novel ingestive flavor -> 1,200f gap -> STOMACH_CRAMP against familiar/unpaired controls."""
    t0 = time.perf_counter()
    bp, curr, dna, tier = subject["bp"], subject["curr"], subject["dna"], subject["tier"]
    active_tier = curr.get_tier(tier)
    env_bp = make_arena_blueprint(active_tier)
    N = bp.num_neurons

    flavor_nodes = [int(bp.idx_smell_food_l_1), int(bp.idx_smell_food_r_1)]
    cta_dst = sorted(set(
        [int(bp.idx_amygdala_bla_l), int(bp.idx_amygdala_bla_r),
         int(bp.idx_amygdala_cea_l), int(bp.idx_amygdala_cea_r)]
        + [int(n) for n in range(N) if bp.node_biophysics_type[n] in (22, 23)]
    ))
    dst_arr = np.asarray(cta_dst, dtype=np.int32)
    src_arr = np.asarray(flavor_nodes, dtype=np.int32)

    def _run_cta_branch(tag_novel, induce_cramp):
        env = WormEnvironment(dna, bp, curr, starting_yolk=active_tier.starting_yolk, env_blueprint=env_bp, curriculum_tier=tier)
        env.reset(dna=dna, starting_yolk=active_tier.starting_yolk, curriculum_tier=tier, life_seed=5150)
        env.frames_lived = int(env.physio_dna[18] + env.physio_dna[19]) + 20
        env.neuron_health[:] = 1.0
        env.allowed_node_mask[:] = True
        env.vlpo_state[:] = 0
        env.stomach[0] = env.max_stomach
        env.worm_health[0] = 100.0
        env.foods_active[:] = False
        env.birds_active[:] = False
        env.bots_active[:] = False
        env.env_objects.fill(0.0)
        env.env_objects[25, 0] = -1.0
        env.env_objects[25, 3] = 20.0
        env.foods_meta.fill(0.0)
        env.foods_meta[:, 3] = 1.0
        env.foods_meta[:, 4] = -1.0
        w2 = env.weights.reshape((N, N))
        for s in flavor_nodes:
            for d_n in cta_dst[:4]:
                if bp.flat_anatomy_mask[s * N + d_n] > 0.0 and (bp.neuron_type[s] == 1 or bp.distance_buffer[s * N + d_n] <= bp.r_max):
                    if w2[s, d_n] == 0.0:
                        w2[s, d_n] = 0.08
        env.compile_sparse_matrices()
        # Ingestive bout at t=0: unrewarded novel toxic berry vs rewarded familiar safe berry
        env.satiety_cck[0] = 0.0
        env.dopamine[:] = 0.0
        env.foods_meta[0, 0] = 1.0 if tag_novel else 0.0
        for _ in range(12):
            env.inputs.fill(0.0)
            env.foods_active[:] = False
            env.foods_active[0] = True
            env.foods_x[0] = env.worm_x[0] + 3.0 * math.cos(env.worm_angle[0])
            env.foods_y[0] = env.worm_y[0] + 3.0 * math.sin(env.worm_angle[0])
            if 0 <= bp.idx_bite < N:
                env.inputs[bp.idx_bite] = 0.90
                env.refractory_timers[bp.idx_bite] = 0.0
            for s in flavor_nodes:
                env.inputs[s] = 0.95
            env.acetylcholine[:] = 0.90 if tag_novel else 0.02
            env.stomach[0] = 0.50 * env.max_stomach
            env.worm_health[0] = 100.0
            env.vlpo_state[:] = 0
            env.step(fast_mode=True)
        # Keep manual 1,200f gap clean (delay malaise until the explicit cramp block below)
        env.env_objects[26:30, 2] = 0.0
        env.env_objects[25, 2] = 0.0
        # 20s (1,200f) delay gap (isolated quiet wake: no stray food smells or bites)
        env.foods_active[:] = False
        env.inputs.fill(0.0)
        w_pre = env.weights.reshape((N, N))[np.ix_(src_arr, dst_arr)].copy()
        for _ in range(1200):
            env.inputs.fill(0.0)
            env.stomach[0] = env.max_stomach
            env.worm_health[0] = 100.0
            env.vlpo_state[:] = 0
            env.adenosine_pool[:] = 5.0
            if 0 <= bp.idx_bite < N:
                env.activations[bp.idx_bite] = 0.0
            env.step(fast_mode=True)
        tag_post_gap = float(np.mean(env.cog_state[5, src_arr]))
        # Delayed visceral malaise (genuine STOMACH_CRAMP via low stomach ratio -> PBN-CGRP reactivation)
        if induce_cramp and 0 <= bp.idx_stomach_cramp < N:
            for _ in range(20):
                env.inputs.fill(0.0)
                env.inputs[bp.idx_stomach_cramp] = 0.95
                env.stomach[0] = 0.01 * env.max_stomach
                env.worm_health[0] = 100.0
                env.vlpo_state[:] = 0
                env.step(fast_mode=True)
        w_post = env.weights.reshape((N, N))[np.ix_(src_arr, dst_arr)].copy()
        return w_post - w_pre, tag_post_gap

    dw_novel, tag_novel = _run_cta_branch(tag_novel=True, induce_cramp=True)
    dw_fam, tag_fam = _run_cta_branch(tag_novel=False, induce_cramp=True)
    dw_ctrl, _ = _run_cta_branch(tag_novel=True, induce_cramp=False)

    l1_novel = float(np.sum(np.abs(dw_novel - dw_ctrl)))
    l1_fam = float(np.sum(np.abs(dw_fam - dw_ctrl)))
    fam_ratio = (l1_fam / l1_novel) if l1_novel > 1e-9 else 0.0
    return {
        "novel_delta_w_l1": l1_novel,
        "familiar_delta_w_l1": l1_fam,
        "familiarity_ratio": float(fam_ratio),
        "novel_tag_after_1200f": tag_novel,
        "familiar_tag_after_1200f": tag_fam,
        "elapsed_s": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# Assay 6: CARD_CB Zero-Turn-Error, DCN Baseline & MesV Grip-Load Servo
# ---------------------------------------------------------------------------
def run_assay_6_cerebellar_homeostasis_and_grip(subject):
    """Checks straight-cruise SPE_turn, DCN baseline tonic firing, and MesV grip latch + Zone 3 drop."""
    t0 = time.perf_counter()
    bp, curr, dna, tier = subject["bp"], subject["curr"], subject["dna"], subject["tier"]
    active_tier = curr.get_tier(tier)
    env_bp = make_arena_blueprint(active_tier)
    env = WormEnvironment(dna, bp, curr, starting_yolk=active_tier.starting_yolk, env_blueprint=env_bp, curriculum_tier=tier)
    env.reset(dna=dna, starting_yolk=active_tier.starting_yolk, curriculum_tier=tier, life_seed=6060)
    env.frames_lived = int(env.physio_dna[18] + env.physio_dna[19]) + 20
    env.neuron_health[:] = 1.0
    env.allowed_node_mask[:] = True
    env.vlpo_state[:] = 0
    env.stomach[0] = env.max_stomach
    env.worm_health[0] = 100.0
    env.worm_x[0] = 450.0
    env.worm_y[0] = 400.0
    env.worm_angle[0] = 0.0
    env.env_objects.fill(0.0)
    env.env_objects[25, 0] = -1.0
    env.env_objects[25, 3] = 20.0
    env.foods_meta.fill(0.0)
    env.foods_meta[:, 3] = 1.0
    env.foods_meta[:, 4] = -1.0

    dcn_nodes = [n for n in range(bp.num_neurons) if bp.node_biophysics_type[n] == 12]
    dcn_arr = np.asarray(dcn_nodes, dtype=np.int32)
    dcn_rates = []
    spe_turns = []
    for _ in range(40):
        env.inputs.fill(0.0)
        env.motor_l = 0.60
        env.motor_r = 0.60
        env.step(fast_mode=False)
        spe_turns.append(abs(float(env.cb_state[9])))
        if len(dcn_arr) > 0:
            dcn_rates.append(float(np.mean(env.activations[dcn_arr])))
    mean_dcn = float(np.mean(dcn_rates)) if dcn_rates else 0.0
    max_spe_turn = float(np.max(spe_turns)) if spe_turns else 0.0

    # MesV grip-load latch retention vs Zone 3 acute pain emergency drop
    env.cb_state[14] = 0.85
    for _ in range(10):
        env.inputs.fill(0.0)
        env.stomach[0] = env.max_stomach
        env.worm_health[0] = 100.0
        env.vlpo_state[:] = 0
        env.step(fast_mode=False)
    grip_retained = float(env.cb_state[14])

    # Zone 3 acute pain drop
    env.inputs.fill(0.0)
    if 0 <= bp.idx_pain_int < bp.num_neurons:
        env.inputs[bp.idx_pain_int] = 1.0
    env.norepinephrine[:] = 0.85
    env.lc_state[0] = 4.0
    env.step(fast_mode=True)
    grip_after_crisis = float(env.cb_state[14])

    return {
        "mean_dcn_rate": mean_dcn,
        "max_spe_turn_straight": max_spe_turn,
        "grip_retained": grip_retained,
        "grip_after_zone3_drop": grip_after_crisis,
        "elapsed_s": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# Assay 7: Priority 4 Ecological Enrichment Probe
# ---------------------------------------------------------------------------
def run_assay_7_ecological_enrichment(subject):
    """Probes stereo thermal gradient, rock visual occlusion, burrow shelter, delayed toxin CTA & pebble nut cracking."""
    t0 = time.perf_counter()
    bp, curr, dna, tier = subject["bp"], subject["curr"], subject["dna"], subject["tier"]
    active_tier = curr.get_tier(tier)
    env_bp = make_arena_blueprint(active_tier)
    env = WormEnvironment(dna, bp, curr, starting_yolk=active_tier.starting_yolk, env_blueprint=env_bp, curriculum_tier=tier)
    env.reset(dna=dna, starting_yolk=active_tier.starting_yolk, curriculum_tier=tier, life_seed=7070)

    # 1. Stereo thermal gradient across a warm vent at left (-90 deg)
    env.env_objects.fill(0.0)
    env.env_objects[25, 0] = -1.0
    env.env_objects[0] = (450.0, 380.0, 80.0, 22.0, 1.0, 0.0)
    env.foods_active[:] = False
    env.birds_active[:] = False
    env.bots_active[:] = False
    env.worm_x[0] = 450.0
    env.worm_y[0] = 400.0
    env.worm_angle[0] = 0.0
    env.step(fast_mode=True)
    sm = bp.sensor_meta
    idx_hl, idx_hr = int(sm[0, 0]), int(sm[1, 0])
    stereo_temp_diff = abs(float(env.inputs[idx_hl]) - float(env.inputs[idx_hr]))

    # 2. Burrow bird-strike immunity
    env.env_objects[16] = (450.0, 400.0, 30.0, 0.0, 1.0, 0.0)
    env.birds_active[0] = True
    env.birds_x[0] = 452.0
    env.birds_y[0] = 400.0
    hp_pre = float(env.worm_health[0])
    env.step(fast_mode=True)
    burrow_shield_ok = (float(env.worm_health[0]) == hp_pre) and env.in_burrow

    # 3. Pebble pickup + hard-shelled nut cracking (1.75x yield)
    env.env_objects[19] = (462.0, 400.0, 4.5, 0.0, 1.0, 0.0)
    env.foods_active[0] = True
    env.foods_x[0] = 470.0
    env.foods_y[0] = 400.0
    env.foods_meta[0] = (2.0, 1.0, 0.0, 1.75, -1.0)
    env.env_objects[25, 0] = -1.0
    env.bite_power = 0.80
    env.motor_l = 0.0
    env.motor_r = 0.0
    env.step(fast_mode=True)
    pebble_latched = (env.carried_pebble_idx == 0)
    env.bite_power = 0.80
    env.step(fast_mode=True)
    cracked = int(env.nuts_cracked_count)

    # 4. Arena feature counts for active tier
    return {
        "stereo_temp_diff": stereo_temp_diff,
        "burrow_shield_ok": bool(burrow_shield_ok),
        "pebble_latched": bool(pebble_latched),
        "nuts_cracked": cracked,
        "tier_thermal_zones": int(getattr(active_tier, "num_thermal_zones", 0)),
        "tier_rocks": int(getattr(active_tier, "num_rocks", 0)),
        "tier_burrows": int(getattr(active_tier, "num_burrows", 0)),
        "tier_pebbles": int(getattr(active_tier, "num_pebbles", 0)),
        "elapsed_s": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# Report Printer & CLI
# ---------------------------------------------------------------------------
def print_report(report):
    s = report["subject"]
    print("=" * 72)
    print(f"🧠 COGNITIVE & MEMORY DIAGNOSTIC SUITE: {s['label']} (Tier {s['tier']})")
    print(f"   Seed={s['lineage_seed']} | Evolved worm_lr={s['worm_lr']:.6f} | Emb={s['emb_dur']:.0f}f | Juv={s['juv_dur']:.0f}f | Wall={report['total_elapsed_s']:.2f}s")
    print("=" * 72)

    a1 = report["assay_1_lesions"]
    print(f"\n[1] VIRTUAL LESION & PLASTICITY ABLATION ({a1['n_seeds']} paired CRN seeds, {a1['max_frames']}f, {a1['elapsed_s']:.2f}s)")
    print(f"    {'Condition':<24} {'Score':>8} {'ΔScore':>8} {'t':>6} {'Δ%':>7} {'Meals':>6} {'Eggs':>5} {'Hits':>5} {'DriftL1':>8}")
    print("    " + "-" * 80)
    for name, c in a1["conditions"].items():
        print(
            f"    {name:<24} {c['mean_score']:>8.0f} {c['mean_diff']:>+8.0f} {c['paired_t']:>+6.2f} "
            f"{c['pct_delta']:>+6.1f}% {c['mean_meals']:>6.2f} {c['mean_matured_eggs']:>5.2f} "
            f"{c['mean_bird_strikes']:>5.2f} {c['mean_adult_weight_drift_l1']:>8.2f}"
        )

    a2 = report["assay_2_occlusion"]
    print(f"\n[2] SENSORY OCCLUSION PERSISTENCE ({a2['n_trials']} counterbalanced trials, {a2['elapsed_s']:.2f}s)")
    print(f"    {'Condition':<22} {'+40f VMG/Disc/Arr':>20} {'+80f VMG/Disc/Arr':>20} {'+120f VMG/Disc/Arr':>20}")
    print("    " + "-" * 84)
    for name, hmap in a2["conditions"].items():
        cols = []
        for h in ("40", "80", "120"):
            d = hmap[h]
            cols.append(f"{d['vmg_px']:+5.1f}/{d['lat_disc_px']:+5.1f}/{d['arrival_pct']:3.0f}%")
        print(f"    {name:<22} {cols[0]:>20} {cols[1]:>20} {cols[2]:>20}")

    a3 = report["assay_3_aversion"]
    print("\n[3] ONE-SHOT DELAY CONDITIONED AVERSION (+1,000f Wake & +300f NREM SHY)")
    for reg, d in a3.items():
        pr, po = d["pre_sleep"], d["post_sleep"]
        print(f"    {reg:<16} (lr={d['worm_lr']:.5f}, tagsL1={d['mean_active_tags_l1']:.2f}, NREM={d['mean_nrem_frames']:.0f}f, {d['elapsed_s']:.2f}s)")
        print(f"      Pre-Sleep  +1000f: ||ΔW||1={pr['assoc_weight_div_l1']:.3f} | Δavoid={pr['delta_avoid_deg']:+5.1f}° (P={pr['avoid_paired_deg']:+4.1f}° U={pr['avoid_unpaired_deg']:+4.1f}° N={pr['avoid_naive_deg']:+4.1f}°) | ΔCeA+GABA={pr['cea_gaba_delta']:+.3f}")
        print(f"      Post-Sleep +1300f: ||ΔW||1={po['assoc_weight_div_l1']:.3f} ({po['engram_retention_pct']:5.1f}% ret) | Δavoid={po['delta_avoid_deg']:+5.1f}° | ΔCeA+GABA={po['cea_gaba_delta']:+.3f}")

    a4 = report["assay_4_threat_recovery"]
    print(f"\n[4] THREAT-INTERRUPTION GOAL RECOVERY ({a4['n_trials']} counterbalanced trials, {a4['elapsed_s']:.2f}s)")
    print(f"    {'Condition':<25} {'VMG':>6} {'LatDisc':>8} {'Align':>6} {'FrzF':>5} {'SpdR':>6} {'ReMvF':>6} {'HippGABA':>8}")
    print("    " + "-" * 76)
    for name, c in a4["conditions"].items():
        print(
            f"    {name:<25} {c['vmg_px']:>+6.1f} {c['lat_disc_px']:>+8.1f} {c['heading_align']:>+6.2f} "
            f"{c['mean_freeze_frames']:>5.1f} {c['speed_suppression_ratio']:>6.2f} {c['re_move_latency_f']:>6.1f} {c['peak_hipp_gaba']:>8.2f}"
        )

    a5 = report.get("assay_5_cta")
    if a5 is not None:
        print(f"\n[5] 20s DELAYED VISCERAL CTA & FAMILIARITY VETO ({a5['elapsed_s']:.2f}s)")
        print(f"    Novel ||ΔW_CTA||1={a5['novel_delta_w_l1']:.3f} (tag@1200f={a5['novel_tag_after_1200f']:.3f}) | Familiar ||ΔW_CTA||1={a5['familiar_delta_w_l1']:.3f} (ratio={a5['familiarity_ratio']:.2f})")

    a6 = report.get("assay_6_cb_grip")
    if a6 is not None:
        print(f"\n[6] CARD_CB HOMEOSTASIS & MesV GRIP-LOAD SERVO ({a6['elapsed_s']:.2f}s)")
        print(f"    Mean DCN={a6['mean_dcn_rate']:.3f} | Max |SPE_turn| (straight)={a6['max_spe_turn_straight']:.6f} | Grip latch={a6['grip_retained']:.3f} -> Zone3 drop={a6['grip_after_zone3_drop']:.3f}")

    a7 = report.get("assay_7_enrichment")
    if a7 is not None:
        print(f"\n[7] PRIORITY 4 ECOLOGICAL ENRICHMENT ({a7['elapsed_s']:.2f}s)")
        print(f"    Stereo ΔT_in={a7['stereo_temp_diff']:.3f} | Burrow shield={a7['burrow_shield_ok']} | Pebble latch={a7['pebble_latched']} | Nuts cracked={a7['nuts_cracked']} | Tier cfg=(Z:{a7['tier_thermal_zones']} R:{a7['tier_rocks']} B:{a7['tier_burrows']} P:{a7['tier_pebbles']})")

    print("\n📌 DIAGNOSTIC SUMMARY FOR PRIORITY 3:")
    c_int = a1["conditions"]["INTACT"]
    c_lr0 = a1["conditions"]["FREEZE_STDP_LR0"]
    c_hcut = a1["conditions"]["HIPP_OUTPUT_SEVERED"]
    c_hsil = a1["conditions"]["HIPP_SILENCED"]
    c_tr = a1["conditions"]["DAMP_SHORT_TERM_TRACES"]
    c_cb = a1["conditions"]["CEREBELLUM_ABLATED"]
    print(f"  1. Long-term STDP/STC contribution : {c_lr0['pct_delta']:+.1f}% (t={c_lr0['paired_t']:+.2f}, adult ΔW L1={c_int['mean_adult_weight_drift_l1']:.2f}, evolved lr={s['worm_lr']:.6f})")
    print(f"  2. CORE1/2/3 causal vs ATP cost    : cut={c_hcut['pct_delta']:+.1f}% (t={c_hcut['paired_t']:+.2f}) | silenced={c_hsil['pct_delta']:+.1f}% (t={c_hsil['paired_t']:+.2f})")
    print(f"  3. Cerebellum (CARD_CB) ablation   : {c_cb['pct_delta']:+.1f}% (t={c_cb['paired_t']:+.2f})")
    print(f"  4. Short-term working trace damp   : {c_tr['pct_delta']:+.1f}% (t={c_tr['paired_t']:+.2f})")
    occ40 = a2["conditions"]["OCCLUDED_INTACT"]["40"]["lat_disc_px"]
    occ80 = a2["conditions"]["OCCLUDED_INTACT"]["80"]["lat_disc_px"]
    cue40 = a2["conditions"]["CUE_ON"]["40"]["lat_disc_px"]
    print(f"  5. Occlusion lat-disc (CUE vs OCC) : +40f {cue40:+.1f} vs {occ40:+.1f} px | +80f OCC {occ80:+.1f} px")
    print("=" * 72)


def run_suite(tier=6, species="species_org_v12.json", npz_path=None, island_id=None, seeds_count=60, max_frames=3600, workers=None):
    if workers is None:
        workers = os.cpu_count() or 8
    t_total = time.perf_counter()
    subject = load_subject_genome(tier=tier, species=species, npz_path=npz_path, island_id=island_id)
    seeds = generate_validation_seeds(subject["lineage_seed"], tier, count=int(seeds_count))
    bp = subject["bp"]
    syn_cnt = bp.synapse_count
    phys = subject["dna"][syn_cnt:]

    a1 = run_assay_1_lesions(subject, seeds, max_frames=max_frames, workers=workers)
    a2 = run_assay_2_occlusion(subject, workers=workers)
    a3 = run_assay_3_aversion(subject, workers=workers)
    a4 = run_assay_4_threat_recovery(subject, workers=workers)
    a5 = run_assay_5_delayed_visceral_cta(subject)
    a6 = run_assay_6_cerebellar_homeostasis_and_grip(subject)
    a7 = run_assay_7_ecological_enrichment(subject)

    return {
        "subject": {
            "label": subject["label"],
            "tier": subject["tier"],
            "lineage_seed": subject["lineage_seed"],
            "recorded_score": subject["recorded_score"],
            "worm_lr": float(phys[0]),
            "emb_dur": float(phys[18]),
            "juv_dur": float(phys[19]),
        },
        "total_elapsed_s": time.perf_counter() - t_total,
        "assay_1_lesions": a1,
        "assay_2_occlusion": a2,
        "assay_3_aversion": a3,
        "assay_4_threat_recovery": a4,
        "assay_5_cta": a5,
        "assay_6_cb_grip": a6,
        "assay_7_enrichment": a7,
    }


def main():
    parser = argparse.ArgumentParser(description="Priority 2 Cognitive & Memory Diagnostic Assay Suite")
    parser.add_argument("--tier", type=int, default=6)
    parser.add_argument("--species", type=str, default="species_org_v12.json")
    parser.add_argument("--npz", type=str, default=None)
    parser.add_argument("--island", type=int, default=None)
    parser.add_argument("--seeds", type=int, default=60)
    parser.add_argument("--max-frames", type=int, default=3600)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 8)
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args()

    report = run_suite(
        tier=args.tier,
        species=args.species,
        npz_path=args.npz,
        island_id=args.island,
        seeds_count=args.seeds,
        max_frames=args.max_frames,
        workers=args.workers,
    )
    print_report(report)
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"Saved JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
