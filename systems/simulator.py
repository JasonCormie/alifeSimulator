import numpy as np
import random
import math
from numba import njit
from numba.typed import List

from models.environment import EnvironmentBlueprint 
from models.organism import *
from core.physics_engine import (
    physics_step, 
    step_predators, 
    step_bots, 
    calculate_ambient_temp
)
from core.physiology_engine import (
    brain_step, 
    syncytium_step, 
    compile_sparse_matrices_numba, 
    apply_pcdh_culling,
    apply_the_harrowing,
    init_p_struct_pnn
)
from core.genetics import mutate_dna
from systems.mmo_protocol import (
    OESTROUS_PERIOD_FRAMES,
    OESTRUS_DIOESTRUS,
    OESTRUS_PROESTRUS,
    OESTRUS_OESTRUS,
    OESTRUS_METOESTRUS,
    OESTRUS_ENTRY_PHASE,
    METOESTRUS_ENTRY_PHASE,
    OESTRUS_STAGE_NAMES,
    TWO_PI,
    initial_oestrous_phase,
)


@njit(fastmath=True, nogil=True, cache=True)
def advance_oestrous_cycle_step(
    oestrous_state,
    is_adult,
    stomach_ratio,
    leptin_val,
    intero_unlocked,
    under_trauma,
    worm_x,
    worm_y,
    bots_active,
    bots_x,
    bots_y,
    bots_oestrous_phase,
):
    """
    Zero-allocation per-frame infradian oestrous oscillator shared by Headless and Headed:
    1. Juvenile quiescence (held in DIOESTRUS prior to Stage 3 maturation).
    2. Hypothalamic amenorrhea (0.20x slowdown in late PRO-OESTRUS [0.58, 0.68) under
       starvation, low leptin, or acute trauma).
    3. Whitten pheromonal synchrony (gentle Kuramoto pull from active bots within 90 px).
    """
    d_base = TWO_PI / OESTROUS_PERIOD_FRAMES
    wx = worm_x[0]
    wy = worm_y[0]
    has_bots = (bots_oestrous_phase is not None) and (bots_active is not None)
    if has_bots:
        for b in range(len(bots_oestrous_phase)):
            if bots_active[b]:
                bots_oestrous_phase[b] = (bots_oestrous_phase[b] + d_base) % TWO_PI

    if not is_adult:
        oestrous_state[1] = 0.0
        return 0

    norm_phase = oestrous_state[0] % TWO_PI
    if norm_phase < 0.0:
        norm_phase += TWO_PI
    frac = norm_phase / TWO_PI
    d_phase = d_base

    # Nutritional / stress LH-surge gate in late PRO-OESTRUS [0.58, 0.68) * 2pi
    if 0.58 <= frac < 0.68:
        low_lept = intero_unlocked and (leptin_val < 0.40)
        if (stomach_ratio < 0.35) or low_lept or under_trauma:
            d_phase *= 0.20

    # Whitten pheromonal synchrony from nearby active conspecific bots (<= 90 px)
    if has_bots:
        sync_pull = 0.0
        for b in range(len(bots_oestrous_phase)):
            if bots_active[b]:
                dx = bots_x[b] - wx
                dy = bots_y[b] - wy
                if (dx * dx + dy * dy) <= 8100.0:
                    sync_pull += 0.0025 * math.sin(bots_oestrous_phase[b] - norm_phase)
        if sync_pull > 0.08:
            sync_pull = 0.08
        elif sync_pull < -0.08:
            sync_pull = -0.08
        d_phase += sync_pull

    new_phase = (norm_phase + d_phase) % TWO_PI
    if new_phase < 0.0:
        new_phase += TWO_PI
    new_frac = new_phase / TWO_PI
    if new_frac < 0.50:
        stage = 0
    elif new_frac < 0.68:
        stage = 1
    elif new_frac < 0.88:
        stage = 2
    else:
        stage = 3

    oestrous_state[0] = new_phase
    oestrous_state[1] = float(stage)
    return stage

# =====================================================================
# --- LOCAL EGG DATA STRUCTURE (Zero-GIL Biological Entity) ---
# =====================================================================
class LocalEgg:
    def __init__(self, egg_id, x, y, dna, max_timer=300):
        self.egg_id = egg_id
        self.x = float(x)
        self.y = float(y)
        self.dna = dna
        self.max_timer = int(max_timer)
        self.timer = int(max_timer)
        self.health = 50.0
        self.hatched = False
        self.destroyed = False

    @property
    def progress(self):
        return max(0.0, min(1.0, 1.0 - (self.timer / self.max_timer)))

@njit(fastmath=True, nogil=True, cache=True)
def _reset_masked_weights_numba(dna_src, dna_dst, combined_mask, weights_dst, syn_count, copy_dna):
    """Single-pass zero-allocation weight mask & DNA copy for WormEnvironment.reset()."""
    if copy_dna:
        for i in range(len(dna_src)):
            dna_dst[i] = dna_src[i]
    for i in range(syn_count):
        weights_dst[i] = abs(dna_src[i]) * combined_mask[i]


@njit(fastmath=True, nogil=True, cache=True)
def refresh_synaptic_maturity_numba(
    weights, num_neurons, allowed_node_mask, out_maturity,
    csr_indices=None, csr_indptr=None
):
    """Computes per-neuron synaptic maturity M_i in [0.20, 1.0] from incident L1 weight sum."""
    for i in range(num_neurons):
        out_maturity[i] = 0.0
    if csr_indices is not None and csr_indptr is not None:
        for i in range(num_neurons):
            if not allowed_node_mask[i]:
                continue
            row_off = i * num_neurons
            st = csr_indptr[i]
            en = csr_indptr[i + 1]
            for ptr in range(st, en):
                j = csr_indices[ptr]
                if allowed_node_mask[j]:
                    w = abs(weights[row_off + j])
                    if w > 0.0:
                        out_maturity[i] += w
                        out_maturity[j] += w
    else:
        for i in range(num_neurons):
            if not allowed_node_mask[i]:
                continue
            row_off = i * num_neurons
            for j in range(num_neurons):
                if allowed_node_mask[j]:
                    w = abs(weights[row_off + j])
                    if w > 0.0:
                        out_maturity[i] += w
                        out_maturity[j] += w
    for i in range(num_neurons):
        s = out_maturity[i]
        if s >= 12.0:
            out_maturity[i] = 1.0
        else:
            out_maturity[i] = 0.20 + (0.80 * (s / 12.0))


# =====================================================================
# --- 3. THE NUMBA PHYSICS ENGINE (THE "ENGINE ROOM") ---
# =====================================================================
@njit(fastmath=True, nogil=True, cache=True)
def fast_physics_step(
    # --- 1. Context & Environment ---
    fast_mode, frames_lived,
    birds_active, birds_x, birds_y,
    birds_vx, birds_vy, birds_state, birds_timer, 
    bots_active, bots_x, bots_y, bots_vx, bots_vy, 
    bots_state, bots_timer, bots_health, bots_speed,

    # --- 2. Physical State ---
    motor_l, motor_r, motor_l_indices, motor_r_indices, motor_nodes,
    worm_x, worm_y, worm_angle, stomach, worm_health, neuron_health,
    foods_x, foods_y, max_stomach, spawn_x, spawn_y, last_worm_x, last_worm_y,
    head_radius, foods_active,
        
    # Food Morphology Arrays
    food_sensor_nodes, food_sensor_angles, food_sensor_radii,
 
    # Bird Morphology Arrays
    bird_sensor_nodes, bird_sensor_angles, bird_sensor_radii,
    
    # Bots Morphology Arrays
    bots_sensor_nodes, bots_sensor_angles, bots_sensor_radii,
    
    # Temperature Arrays
    hot_sensor_indices, cold_sensor_indices,

    # --- 3. Brain Dynamic State ---
    activations, weights, inputs, calcium, vesicles, node_traces,
    astrocyte_gaba, ambient_gaba, dopamine, serotonin, norepinephrine, acetylcholine, melatonin,
    allowed_node_mask, resurrected_nodes, resurrected_domains, coma_counter,
    refractory_timers, node_to_domain, signals, node_signs, neuron_fatigue, synaptic_tags,
    csr_indices, csr_indptr, csc_indices, csc_indptr,

    # --- 5. Blueprint Constants ---
    num_neurons, max_astrocyte_gaba, gaba_recovery_rate,
    gaba_atp_tax, calcium_spike, calcium_decay,
    vesicle_depletion_rate, vesicle_recovery_rate,
    num_domains, trace_decay, decay_rate,
    flat_domains, domain_offsets, max_vesicle_pool,

    # --- 6. Phylogenetic Masks ---
    flat_anatomy_mask, flat_tier_mask,

    # --- 7. Environment Constants ---
    env_width, env_height, max_life_frames, speed_array, sun_intensity,

    # --- 8. Engine Parameters ---
    physio_dna, env_params, 
    protected_nodes_mask, neuro_domains_mask,
    idx_hunger_hypothalamus, idx_amygdala_bla, idx_amygdala_cea, idx_sated,
    adenosine_pool, metabolic_waste, idx_pain_int,
    idx_eye_l, idx_eye_r, vlpo_state, idx_cpg_pacemaker, idx_stomach_cramp,
    idx_touch_l, idx_touch_r, idx_pain_l, idx_pain_r,
    motor_domain_mask,
    p_coma_thresh, p_seiz_thresh, p_toxic_thresh, p_sleep_thresh, p_cpg_period, 
    neuron_type, distance_buffer, r_max, node_biophysics_type,
    vesicular_zinc,
    sac_ach, sac_gaba,
    circadian_phase, idx_scn, 
    # Tactile
    tactile_sensor_nodes, tactile_sensor_angles, tactile_sensor_radii,
    
    # Active Bite Mechanics
    bite_power, has_bite_actuator, idx_bite, bite_force,
    # Phase 5.6 Sleep-Wake & Satiety
    rem_ach=None, satiety_cck=None, satiety_leptin=None, satiety_ghrelin=None, a1_receptors=None,
    fear_domains_mask=None,
    nitric_oxide=None,
    visual_domains_mask=None,
    abgc_domains_mask=None,
    dg_domains_mask=None,
    phylogenetic_mask=None,
    ecb_2ag=None,
    domain_ip3=None,
    domain_lactate=None,
    idx_lhb_lateral=-1,
    idx_lhb_medial=-1,
    lhb_state=None,
    domain_potassium=None,
    domain_d_serine=None,
    domain_glycine=None,
    cb_state=None,
    idx_io_climbing_l=-1,
    idx_io_climbing_r=-1,
    idx_vestib_proprio_l=-1,
    idx_vestib_proprio_r=-1,
    aldoc_domains_mask=None,
    cerebellar_domains_mask=None,
    oxytocin=None,
    oxt_metabolite=None,
    idx_oxytocin_pvn=-1,
    idx_smell_bots_l=-1,
    idx_smell_bots_r=-1,
    iprgc_melanopsin=None,
    lc_state=None,
    cx43_state=None,
    dopegal=None,
    node_hemisphere=None,
    domain_hemisphere=None,
    signal_history=None,
    splenial_seam_mask=None,
    tau_callosum=0,
    tau_callosum_fast=0,
    gaba_b_clamp=None,
    syncytium_weights=None,
    domain_activity=None,
    idx_amygdala_bla_r=-1,
    idx_amygdala_cea_r=-1,
    idx_lhb_lateral_r=-1,
    idx_lhb_medial_r=-1,
    spinal_domain_mask=None,
    wind_x=0.0,
    wind_y=0.0,
    rng_state=None,
    deferred_harrowing_mask=None,
    food_yield=500.0,
    node_metab_weight=None,
    node_synaptic_maturity=None,
    connectome_ratio_u=1.0,
    raw_bird_odor=None,
    bird_odor_state=None,
    domain_metab_state=None,
    active_mask_buf=None,
    scratch_nf=None,
    scratch_nb=None,
    scratch_df=None,
    scratch_di=None,
    scratch_db=None,
    brain_rng_state=None,
    p_struct=None,
    cog_state=None,
    env_objects=None,
    foods_meta=None,
    sensor_meta=None,
    pos_hd_exc_nodes=None,
    mec_grid_exc_nodes=None,
    node_in_domain_pos=None,
    hipp_pfc_nodes=None,
    gm_rmax_enforced=False,
    chemosensory_domains_mask=None,
    node_subtype_id=None
):
    if active_mask_buf is not None:
        active_mask = active_mask_buf
        active_mask[0] = True
    else:
        active_mask = np.ones(1, dtype=np.bool_)
    p_bird_kill = env_params[2]
    p_bird_aware = env_params[3]
    
    cycle_speed = env_params[4]
    time_of_day = frames_lived * cycle_speed
    sun_intensity = max(0.0, math.sin(time_of_day))
    base_temp = env_params[6]
    temp_amplitude = env_params[7]
    ambient_temp = calculate_ambient_temp(sun_intensity, base_temp, temp_amplitude)
    
    # Advance endogenous circadian pacemaker; brain_step entrains phase via RHT melanopsin.
    if frames_lived == 0:
        circadian_phase[0] = 0.0
    else:
        circadian_phase[0] = (circadian_phase[0] + cycle_speed) % (2.0 * math.pi)
    
    bird_attacking = step_predators(
        birds_active, birds_x, birds_y, birds_vx, birds_vy, birds_state, birds_timer,
        worm_x, worm_y, last_worm_x, last_worm_y, worm_health, active_mask,
        bots_active, bots_x, bots_y, bots_health, bots_speed, bots_state,
        env_width, env_height, 
        p_bird_kill, p_bird_aware, speed_array, sun_intensity,
        rng_state,
        env_objects
    )            
    
    step_bots(
        bots_active, bots_x, bots_y, bots_vx, bots_vy, 
        bots_state, bots_timer, bots_speed,
        foods_x, foods_y, foods_active, 
        birds_x, birds_y, birds_active,
        env_width, env_height, ambient_temp, env_params[1],
        rng_state,
        env_objects
    )

    p_embryo = physio_dna[18]

    prev_worm_x = worm_x[0]
    prev_worm_y = worm_y[0]
    prev_worm_angle = worm_angle[0]

    (
        is_dead, death_reason_code, meal_triggered,
        touch_l, touch_r, pain_l, pain_r, _unused_bird_attacking,
        eye_l_activation, eye_r_activation, sun_x, sun_y, sun_intensity, inputs
    ) = physics_step(
        frames_lived,
        motor_l, motor_r,
        worm_x, worm_y, worm_angle, stomach, max_stomach, worm_health,
        foods_x, foods_y, foods_active,
        birds_active, birds_x, birds_y, birds_state,
        bots_active, bots_x, bots_y,
        env_width, env_height, max_life_frames,
        env_params, sun_intensity,
        inputs,
        head_radius,
        food_sensor_nodes, food_sensor_angles, food_sensor_radii,
        bird_sensor_nodes, bird_sensor_angles, bird_sensor_radii,
        bots_sensor_nodes, bots_sensor_angles, bots_sensor_radii,
        hot_sensor_indices, cold_sensor_indices, ambient_temp,
        tactile_sensor_nodes, tactile_sensor_angles, tactile_sensor_radii,
        bite_power, has_bite_actuator, physio_dna,
        wind_x, wind_y, rng_state,
        food_yield, raw_bird_odor,
        env_objects, foods_meta, sensor_meta, cb_state
    )

    # Kinematic forward-model validation (Realized displacement vs Command):
    dx_real = worm_x[0] - prev_worm_x
    dy_real = worm_y[0] - prev_worm_y
    v_real = math.sqrt(dx_real * dx_real + dy_real * dy_real)
    d_theta_real = (worm_angle[0] - prev_worm_angle + math.pi) % (2.0 * math.pi) - math.pi
    omega_real = d_theta_real
    speed_array[0] = v_real

    v_cmd = (motor_l + motor_r) * 1.5
    omega_cmd = (motor_l - motor_r) * 0.1

    m_prop = 1.0
    if cb_state is not None and len(cb_state) >= 12:
        if v_cmd < 0.01 and v_real < 0.01:
            m_prop = 1.0
        else:
            err_v = abs(v_cmd - v_real) / max(1.0, v_cmd)
            err_w = abs(omega_cmd - omega_real) / max(0.2, abs(omega_cmd) + 0.1)
            m_prop = max(0.0, 1.0 - (0.70 * err_v) - (0.30 * err_w))

        if pain_l or pain_r:
            m_prop = max(0.0, m_prop - 0.30)

        err_lin = max(0.0, v_cmd - v_real) * 0.45
        omega_err = omega_cmd - omega_real
        err_yaw_l = max(0.0, omega_err) * 3.5
        err_yaw_r = max(0.0, -omega_err) * 3.5
        no_shunt_l = 0.45 * cb_state[12] if len(cb_state) >= 14 else 0.0
        no_shunt_r = 0.45 * cb_state[13] if len(cb_state) >= 14 else 0.0
        spe_l = max(0.0, err_lin + err_yaw_l - no_shunt_l) + (0.65 if pain_l else 0.0)
        spe_r = max(0.0, err_lin + err_yaw_r - no_shunt_r) + (0.65 if pain_r else 0.0)

        cb_state[7] = m_prop
        cb_state[8] = spe_l
        cb_state[9] = spe_r
        cb_state[11] = v_real

        # Drive primary vestibular / proprioceptive afferents (VESTIB_PROPRIO_L/R)
        # combining realized motion with steering corollary discharge so UBC/GrC/DCN stay active on turns
        if 0 <= idx_vestib_proprio_l < num_neurons and 0 <= idx_vestib_proprio_r < num_neurons:
            d_cb = node_to_domain[idx_vestib_proprio_l]
            g_evs = 0.50 + 0.50 * min(1.0, acetylcholine[d_cb])
            vest_l = max(0.0, min(1.0, (0.28 + (v_real * 0.45) - (omega_real * 1.25) + (0.15 * motor_l)) * g_evs))
            vest_r = max(0.0, min(1.0, (0.28 + (v_real * 0.45) + (omega_real * 1.25) + (0.15 * motor_r)) * g_evs))
            inputs[idx_vestib_proprio_l] = max(inputs[idx_vestib_proprio_l], vest_l)
            inputs[idx_vestib_proprio_r] = max(inputs[idx_vestib_proprio_r], vest_r)

        # Drive Inferior Olive climbing fibres (IO_CLIMBING_L/R) with kinematic prediction error
        if 0 <= idx_io_climbing_l < num_neurons:
            inputs[idx_io_climbing_l] = max(inputs[idx_io_climbing_l], max(0.0, min(1.5, spe_l)))
        if 0 <= idx_io_climbing_r < num_neurons:
            inputs[idx_io_climbing_r] = max(inputs[idx_io_climbing_r], max(0.0, min(1.5, spe_r)))

        # Anchor PoS_HD (14) cosine heading ring & MEC_GRID (15) speed-modulated torus from realized kinematics
        if v_real > 0.01 or abs(omega_real) > 0.005:
            hd_phase = worm_angle[0]
            spd_drive = min(1.0, v_real * 0.28)
            if pos_hd_exc_nodes is not None and mec_grid_exc_nodes is not None:
                for k_h in range(len(pos_hd_exc_nodes)):
                    i_h = pos_hd_exc_nodes[k_h]
                    if allowed_node_mask[i_h]:
                        pref = (float(i_h % 6) / 6.0) * (2.0 * math.pi)
                        c_val = math.cos(hd_phase - pref)
                        if c_val > 0.35:
                            inputs[i_h] = max(inputs[i_h], 0.35 + (0.45 * c_val))
                for k_g in range(len(mec_grid_exc_nodes)):
                    i_h = mec_grid_exc_nodes[k_g]
                    if allowed_node_mask[i_h]:
                        inputs[i_h] = max(inputs[i_h], spd_drive)
            else:
                for i_h in range(num_neurons):
                    bt_h = node_biophysics_type[i_h]
                    if bt_h == 14 and node_signs[i_h] > 0.0 and allowed_node_mask[i_h]:
                        pref = (float(i_h % 6) / 6.0) * (2.0 * math.pi)
                        c_val = math.cos(hd_phase - pref)
                        if c_val > 0.35:
                            inputs[i_h] = max(inputs[i_h], 0.35 + (0.45 * c_val))
                    elif bt_h == 15 and node_signs[i_h] > 0.0 and allowed_node_mask[i_h]:
                        inputs[i_h] = max(inputs[i_h], spd_drive)

    #inputs[idx_eye_l] = eye_l_activation
    #inputs[idx_eye_r] = eye_r_activation

    if idx_cpg_pacemaker >= 0 and idx_cpg_pacemaker < num_neurons:
        if p_cpg_period > 0:
            inputs[idx_cpg_pacemaker] = math.sin(frames_lived * (2.0 * math.pi / float(p_cpg_period)))
        else:
            inputs[idx_cpg_pacemaker] = 0.0

    stomach_ratio = max(0.0, min(1.0, stomach[0] / max_stomach))

    # 1. Gastric Ghrelin / Vagal Empty-Signal (ramps up below 45% stomach, saturates at <= 15%)
    if idx_hunger_hypothalamus >= 0:
        if stomach_ratio < 0.45:
            inputs[idx_hunger_hypothalamus] = min(1.0, (0.45 - stomach_ratio) / 0.30)
        else:
            inputs[idx_hunger_hypothalamus] = 0.0

    # 2. Vagal Stretch / Gastric Distension Receptor (ramps up above 50% stomach, saturates at >= 85%)
    if idx_sated >= 0:
        if stomach_ratio > 0.50:
            inputs[idx_sated] = min(1.0, (stomach_ratio - 0.50) / 0.35)
        else:
            inputs[idx_sated] = 0.0

    # 3. Acute Ischemic / Agonal Gastric Cramp Nociceptor (ramps up below 10%, saturates at <= 2%)
    if idx_stomach_cramp >= 0:
        if stomach_ratio < 0.10:
            inputs[idx_stomach_cramp] = min(1.0, (0.10 - stomach_ratio) / 0.08)
        else:
            inputs[idx_stomach_cramp] = 0.0

    # 3b. Delayed Enterotoxin Queue (Priority 4 Toxic Mimic Berries -> 15 s delayed visceral CTA)
    toxin_cramp_active = False
    if env_objects is not None:
        for tx_i in range(4):
            if env_objects[26 + tx_i, 2] > 0.5:
                env_objects[26 + tx_i, 0] -= 1.0
                if env_objects[26 + tx_i, 0] <= 0.0:
                    env_objects[26 + tx_i, 2] = 0.0
                    env_objects[26 + tx_i, 0] = 0.0
                    env_objects[25, 2] = 45.0
        if env_objects[25, 2] > 0.0:
            env_objects[25, 2] -= 1.0
            toxin_cramp_active = True
            if idx_stomach_cramp >= 0:
                inputs[idx_stomach_cramp] = max(inputs[idx_stomach_cramp], 0.92)
            stomach[0] = max(0.0, stomach[0] - ((0.85 * food_yield) / 45.0))
            worm_health[0] = max(0.0, worm_health[0] - (12.0 / 45.0))
            for d_tx in range(num_domains):
                dopamine[d_tx] *= 0.90
        
    has_tactile_array = (len(tactile_sensor_nodes) > 0 and tactile_sensor_nodes[0] >= 0)
    if not has_tactile_array:
        if idx_touch_l >= 0:
            inputs[idx_touch_l] = 1.0 if touch_l else 0.0
        if idx_touch_r >= 0:
            inputs[idx_touch_r] = 1.0 if touch_r else 0.0
        
    if idx_pain_l >= 0:
        inputs[idx_pain_l] = 1.0 if pain_l else 0.0
    if idx_pain_r >= 0:
        inputs[idx_pain_r] = 1.0 if pain_r else 0.0

    if idx_lhb_lateral >= 0:
        inputs[idx_lhb_lateral] = 0.85 if toxin_cramp_active else 0.0
    if idx_lhb_medial >= 0:
        inputs[idx_lhb_medial] = 0.0
    if idx_lhb_lateral_r >= 0:
        inputs[idx_lhb_lateral_r] = 0.85 if toxin_cramp_active else 0.0
    if idx_lhb_medial_r >= 0:
        inputs[idx_lhb_medial_r] = 0.0

    if bird_attacking:
        inputs[idx_pain_int] = 1.0
        p_rmtg = physio_dna[23] if len(physio_dna) > 23 else 1.0
        lhb_l_on = (idx_lhb_lateral >= 0 and allowed_node_mask[idx_lhb_lateral] and neuron_health[idx_lhb_lateral] > 0.0)
        lhb_r_on = (idx_lhb_lateral_r >= 0 and allowed_node_mask[idx_lhb_lateral_r] and neuron_health[idx_lhb_lateral_r] > 0.0)
        if lhb_l_on:
            inputs[idx_lhb_lateral] = 1.5
        if lhb_r_on:
            inputs[idx_lhb_lateral_r] = 1.5
        if lhb_l_on or lhb_r_on:
            dopamine[:] = np.maximum(0.0, dopamine - (1.2 * p_rmtg))
        else:
            dopamine[:] = np.maximum(0.0, dopamine - (2.0 * p_rmtg))
        if idx_lhb_medial >= 0 and allowed_node_mask[idx_lhb_medial] and neuron_health[idx_lhb_medial] > 0.0:
            inputs[idx_lhb_medial] = 1.5
        if idx_lhb_medial_r >= 0 and allowed_node_mask[idx_lhb_medial_r] and neuron_health[idx_lhb_medial_r] > 0.0:
            inputs[idx_lhb_medial_r] = 1.5
        for h in range(num_neurons):
            if allowed_node_mask[h] and neuron_health[h] > 0.0:
                metabolic_waste[h] += 0.35
                neuron_health[h] *= 0.90
    else:
        inputs[idx_pain_int] = 0.0

    # Ascending Spinothalamic Tract (Bifurcated Nociceptive Routing Branch 2: Amygdala & Epithalamic LHb)
    # On bilateral v11 blueprints, somatic pain routes ipsilaterally (PAIN_L -> AMY_L, PAIN_R -> AMY_R),
    # while visceral/predation trauma (PAIN_INT) recruits both amygdalae symmetrically.
    pain_int_val = inputs[idx_pain_int] if idx_pain_int >= 0 else 0.0
    pain_l_val = inputs[idx_pain_l] if idx_pain_l >= 0 else 0.0
    pain_r_val = inputs[idx_pain_r] if idx_pain_r >= 0 else 0.0
    spinothalamic_pain = max(pain_int_val, pain_l_val, pain_r_val)
    if idx_amygdala_cea_r >= 0 or idx_amygdala_bla_r >= 0:
        pain_left_hem = max(pain_int_val, pain_l_val)
        pain_right_hem = max(pain_int_val, pain_r_val)
        if idx_amygdala_cea >= 0:
            inputs[idx_amygdala_cea] = pain_left_hem
        if idx_amygdala_bla >= 0:
            inputs[idx_amygdala_bla] = min(1.0, 0.5 * pain_left_hem)
        if idx_amygdala_cea_r >= 0:
            inputs[idx_amygdala_cea_r] = pain_right_hem
        if idx_amygdala_bla_r >= 0:
            inputs[idx_amygdala_bla_r] = min(1.0, 0.5 * pain_right_hem)
    else:
        if idx_amygdala_cea >= 0:
            inputs[idx_amygdala_cea] = spinothalamic_pain
        if idx_amygdala_bla >= 0:
            inputs[idx_amygdala_bla] = min(1.0, 0.5 * spinothalamic_pain)

    # Epithalamic Lateral Habenula (LHbL / LHbM) Expectation & Agency State Update
    if lhb_state is not None and len(lhb_state) >= 6:
        food_cue = 0.0
        for f_idx in range(len(food_sensor_nodes)):
            f_node = food_sensor_nodes[f_idx]
            if 0 <= f_node < num_neurons and inputs[f_node] > food_cue:
                food_cue = inputs[f_node]

        bird_cue = 0.0
        for b_idx in range(len(bird_sensor_nodes)):
            b_node = bird_sensor_nodes[b_idx]
            if 0 <= b_node < num_neurons and inputs[b_node] > bird_cue:
                bird_cue = inputs[b_node]

        prev_v_expect = lhb_state[0]
        if meal_triggered:
            # Reward delivery inhibits LHbL & LHbM (VTA -> LHb GABAergic suppression)
            lhb_state[0] = prev_v_expect * 0.25
            if idx_lhb_lateral >= 0:
                inputs[idx_lhb_lateral] = -0.60
            if idx_lhb_medial >= 0:
                inputs[idx_lhb_medial] = -0.45
            if idx_lhb_lateral_r >= 0:
                inputs[idx_lhb_lateral_r] = -0.60
            if idx_lhb_medial_r >= 0:
                inputs[idx_lhb_medial_r] = -0.45
        else:
            # Sudden loss of a strong expected food plume excites LHbL (plume-disappearance omission);
            # active jaw-bite omission is evaluated canonically once per tick inside brain_step().
            plume_lost = (prev_v_expect > 0.45 and food_cue < 0.05)
            if plume_lost and spinothalamic_pain == 0.0:
                p_omission = physio_dna[22] if len(physio_dna) > 22 else 0.75
                om_drive = min(1.5, p_omission * prev_v_expect * 1.25)
                if idx_lhb_lateral >= 0 and allowed_node_mask[idx_lhb_lateral] and neuron_health[idx_lhb_lateral] > 0.0:
                    inputs[idx_lhb_lateral] = max(inputs[idx_lhb_lateral], om_drive)
                if idx_lhb_lateral_r >= 0 and allowed_node_mask[idx_lhb_lateral_r] and neuron_health[idx_lhb_lateral_r] > 0.0:
                    inputs[idx_lhb_lateral_r] = max(inputs[idx_lhb_lateral_r], om_drive)
                lhb_state[0] = prev_v_expect * 0.20
            else:
                # Build reward expectation strictly from salient proximal food cues (never from empty-air jaw chomping)
                proximal_food = max(0.0, food_cue - 0.30)
                lhb_state[0] = min(1.0, (prev_v_expect * 0.94) + (0.14 * proximal_food))

        proximal_bird = max(0.0, bird_cue - 0.35)
        cea_act_prev = 0.0
        if 0 <= idx_amygdala_cea < num_neurons and activations[idx_amygdala_cea] > cea_act_prev:
            cea_act_prev = activations[idx_amygdala_cea]
        if 0 <= idx_amygdala_cea_r < num_neurons and activations[idx_amygdala_cea_r] > cea_act_prev:
            cea_act_prev = activations[idx_amygdala_cea_r]
        threat_drive = max(proximal_bird, max(cea_act_prev, spinothalamic_pain))
        lhb_state[1] = min(1.0, (lhb_state[1] * 0.96) + (0.15 * threat_drive))
        if len(lhb_state) >= 7:
            lhb_state[6] = threat_drive
        exertion_norm = min(1.0, (abs(motor_l) + abs(motor_r)) * 0.5)
        agency_gain = (0.15 + 0.85 * m_prop) if (cb_state is not None and len(cb_state) >= 12) else 1.0
        lhb_state[2] = min(1.0, (lhb_state[2] * 0.92) + (0.08 * exertion_norm * agency_gain))

    if meal_triggered:
        if satiety_cck is not None:
            satiety_cck[0] = min(1.0, satiety_cck[0] + 0.35)
        if satiety_ghrelin is not None and satiety_leptin is not None:
            orexin_level = max(0.0, min(1.0, (satiety_ghrelin[0] * 0.65) + ((1.0 - satiety_leptin[0]) * 0.35)))
        elif idx_hunger_hypothalamus >= 0 and allowed_node_mask[idx_hunger_hypothalamus] and neuron_health[idx_hunger_hypothalamus] > 0.0:
            orexin_level = max(0.0, min(1.0, calcium[idx_hunger_hypothalamus] / 0.90))
        else:
            orexin_level = 0.0
        desperation_multiplier = 1.0 + (orexin_level * 2.0)
        dopamine[:] += ((3.0 / num_domains) * desperation_multiplier)

    eff_brain_rng = rng_state if brain_rng_state is None else brain_rng_state
    brain_dead = brain_step(
        frames_lived,
        activations, weights, inputs, neuron_health,
        calcium, vesicles, node_traces,
        astrocyte_gaba, ambient_gaba, dopamine, serotonin, norepinephrine, acetylcholine, melatonin, 
        stomach, max_stomach,
        allowed_node_mask, resurrected_nodes, resurrected_domains, coma_counter,
        refractory_timers, node_to_domain,
        signals, node_signs,
        adenosine_pool, metabolic_waste,
        neuron_fatigue, synaptic_tags,
        csr_indices, csr_indptr, csc_indices, csc_indptr,
        neuron_type, distance_buffer, r_max,
        node_biophysics_type,
        vesicular_zinc,
        sac_ach, sac_gaba,
        num_neurons, max_astrocyte_gaba, gaba_recovery_rate,
        gaba_atp_tax, calcium_spike, calcium_decay,
        vesicle_depletion_rate, vesicle_recovery_rate,
        num_domains, trace_decay, decay_rate,
        flat_domains, domain_offsets, max_vesicle_pool,
        physio_dna, 
        flat_anatomy_mask, flat_tier_mask,
        protected_nodes_mask, neuro_domains_mask,
        idx_hunger_hypothalamus, idx_amygdala_cea, idx_sated, 
        idx_eye_l, idx_eye_r,
        vlpo_state, idx_pain_l, idx_pain_r, idx_pain_int, 
        motor_domain_mask,
        p_coma_thresh, p_toxic_thresh, p_sleep_thresh, 
        circadian_phase, idx_scn, hot_sensor_indices, cold_sensor_indices,
        rem_ach, satiety_cck, satiety_leptin, satiety_ghrelin, a1_receptors,
        fear_domains_mask,
        nitric_oxide,
        idx_stomach_cramp,
        visual_domains_mask,
        abgc_domains_mask,
        dg_domains_mask,
        idx_bite,
        ecb_2ag,
        domain_ip3,
        domain_lactate,
        idx_lhb_lateral,
        idx_lhb_medial,
        lhb_state,
        domain_potassium,
        idx_amygdala_bla,
        domain_d_serine,
        domain_glycine,
        cb_state,
        idx_io_climbing_l,
        idx_io_climbing_r,
        idx_vestib_proprio_l,
        idx_vestib_proprio_r,
        aldoc_domains_mask,
        cerebellar_domains_mask,
        oxytocin,
        oxt_metabolite,
        idx_oxytocin_pvn,
        idx_smell_bots_l,
        idx_smell_bots_r,
        idx_touch_l,
        idx_touch_r,
        iprgc_melanopsin,
        sun_intensity,
        lc_state,
        cx43_state,
        dopegal,
        node_hemisphere,
        domain_hemisphere,
        signal_history,
        splenial_seam_mask,
        tau_callosum,
        tau_callosum_fast,
        gaba_b_clamp,
        idx_amygdala_bla_r,
        idx_amygdala_cea_r,
        idx_lhb_lateral_r,
        idx_lhb_medial_r,
        spinal_domain_mask,
        eff_brain_rng,
        node_metab_weight,
        node_synaptic_maturity,
        connectome_ratio_u,
        raw_bird_odor,
        bird_sensor_nodes,
        bird_odor_state,
        domain_metab_state,
        scratch_nf,
        scratch_nb,
        scratch_df,
        scratch_di,
        scratch_db,
        p_struct,
        cog_state,
        node_in_domain_pos,
        hipp_pfc_nodes,
        gm_rmax_enforced,
        chemosensory_domains_mask,
        node_subtype_id
    )

    if vlpo_state[0] == 1:
        if worm_health[0] < 100.0:
            worm_health[0] = min(100.0, worm_health[0] + 0.05)
            stomach[0] = max(0.0, stomach[0] - 0.1)

    is_awake_motor = (vlpo_state[0] == 0) and (frames_lived >= int(p_embryo))
    is_lpgi_frozen = (lc_state is not None and len(lc_state) >= 14 and lc_state[10] > 0.5)
    total_muscle_exertion = 0.0
    for idx in range(len(motor_nodes)):
        m_node = motor_nodes[idx]
        if is_awake_motor and allowed_node_mask[m_node] and neuron_health[m_node] > 0.0:
            if is_lpgi_frozen and m_node != idx_bite:
                calcium[m_node] *= 0.45
                twitch_onset = (0.65 if refractory_timers[m_node] == 0.0 else 0.22) * abs(activations[m_node])
                m_tension = min(1.0, max(calcium[m_node] / 0.90, twitch_onset)) * 0.15
            else:
                twitch_onset = (0.65 if refractory_timers[m_node] == 0.0 else 0.22) * abs(activations[m_node])
                m_tension = min(1.0, max(calcium[m_node] / 0.90, twitch_onset))
        else:
            m_tension = 0.0
        total_muscle_exertion += m_tension

    MUSCLE_ATP_COST = 0.35 
    stomach[0] = max(0.0, stomach[0] - (total_muscle_exertion * MUSCLE_ATP_COST))

    is_paralyzed = True
    for m in motor_l_indices:
        if neuron_health[m] > 0.0:
            is_paralyzed = False
            break
    if is_paralyzed:
        for m in motor_r_indices:
            if neuron_health[m] > 0.0:
                is_paralyzed = False
                break

    if worm_health[0] <= 0.0:
        is_dead = True
        death_reason_code = 5
    elif is_paralyzed:
        is_dead = True
        death_reason_code = 1
    elif stomach[0] <= 0.0:
        motor_fuel = 0.0
        motor_activity = 0.0
        for m in motor_l_indices:
            motor_fuel += vesicles[m]
            motor_activity += node_traces[m]
        for m in motor_r_indices:
            motor_fuel += vesicles[m]
            motor_activity += node_traces[m]
            
        if motor_fuel < physio_dna[12] or motor_activity < physio_dna[13]:
            is_dead = True
            death_reason_code = 2
    elif brain_dead:
        is_dead = True
        death_reason_code = 4

    # Terminal Catatonic Stupor Detection (Not Moving + Not Thinking + Not Sleeping)
    is_asleep = (vlpo_state[0] > 0)
    is_motionless = (speed_array[0] < 0.05 and total_muscle_exertion < 0.05)

    if len(coma_counter) > 1:
        if frames_lived < int(p_embryo):
            # Embryonic grace period: incubating egg is exempt from catatonic coma
            coma_counter[1] = 0
        elif is_asleep or is_lpgi_frozen or speed_array[0] >= 0.1:
            coma_counter[1] = 0
        else:
            cog_active_count = 0
            for idx in range(num_neurons):
                if allowed_node_mask[idx] and neuron_health[idx] > 0.0:
                    d = node_to_domain[idx]
                    is_sensory = protected_nodes_mask[idx] and not motor_domain_mask[d]
                    if not is_sensory and activations[idx] > 0.01:
                        cog_active_count += 1
                        if cog_active_count > 1:
                            break
            if is_motionless and cog_active_count <= 1:
                coma_counter[1] += 1
                if coma_counter[1] > (p_coma_thresh * 2):
                    is_dead = True
                    death_reason_code = 6
            elif cog_active_count > 1:
                coma_counter[1] = 0

    # Stage 2 Motility Audit (The Sin of Sloth):
    # Evaluated 150 frames post-hatching to allow the newly hatched juvenile
    # to crawl off the spawn site and explore the arena floor.
    motility_eval_frame = int(p_embryo) + 150
    if frames_lived == motility_eval_frame:
        dist_from_spawn = math.sqrt((worm_x[0] - spawn_x[0])**2 + (worm_y[0] - spawn_y[0])**2)
        if dist_from_spawn < 5.0:
            is_dead = True
            death_reason_code = 3  

    next_motor_l = 0.0
    for m in motor_l_indices:
        if is_awake_motor and allowed_node_mask[m] and neuron_health[m] > 0.0:
            twitch_onset = (0.65 if refractory_timers[m] == 0.0 else 0.22) * activations[m]
            m_tension = min(1.0, max(calcium[m] / 0.90, twitch_onset))
            if is_lpgi_frozen:
                m_tension *= 0.15
        else:
            m_tension = 0.0
        next_motor_l += m_tension

    next_motor_r = 0.0
    for m in motor_r_indices:
        if is_awake_motor and allowed_node_mask[m] and neuron_health[m] > 0.0:
            twitch_onset = (0.65 if refractory_timers[m] == 0.0 else 0.22) * activations[m]
            m_tension = min(1.0, max(calcium[m] / 0.90, twitch_onset))
            if is_lpgi_frozen:
                m_tension *= 0.15
        else:
            m_tension = 0.0
        next_motor_r += m_tension

    # CPG_PACEMAKER oscillates rhythmically via inputs[idx_cpg_pacemaker] and drives
    # locomotion strictly through evolved connectome pathways (PULSE -> SPINAL_REFLEX / OUT / GEN3)
    # rather than bypassing the connectome with forced direct motor injection.

    next_bite_power = 0.0
    if has_bite_actuator:
        if is_awake_motor and allowed_node_mask[idx_bite] and neuron_health[idx_bite] > 0.0:
            bite_twitch = (0.65 if refractory_timers[idx_bite] == 0.0 else 0.22) * activations[idx_bite]
            bite_tension = min(1.0, max(calcium[idx_bite] / 0.90, bite_twitch))
        else:
            bite_tension = 0.0
        next_bite_power = bite_tension * bite_force
    else:
        next_bite_power = 1.0

    return (
        is_dead, death_reason_code, meal_triggered, 
        touch_l, touch_r, pain_l, pain_r, bird_attacking, 
        next_motor_l, next_motor_r, next_bite_power,
        eye_l_activation, eye_r_activation, sun_x, sun_y, sun_intensity, inputs
    )


# =====================================================================
# --- 3.5 UNIFIED AMORTIZED SIMULATION KERNEL (ZERO-GIL HEADLESS LOOP) ---
# =====================================================================
@njit(fastmath=True, nogil=True, cache=True)
def run_amortized_headless_kernel(
    max_steps, frames_lived,
    birds_active, birds_x, birds_y,
    birds_vx, birds_vy, birds_state, birds_timer, 
    bots_active, bots_x, bots_y, bots_vx, bots_vy, 
    bots_state, bots_timer, bots_health, bots_speed,
    motor_l, motor_r, motor_l_indices, motor_r_indices, motor_nodes,
    worm_x, worm_y, worm_angle, stomach, worm_health, neuron_health,
    foods_x, foods_y, max_stomach, spawn_x, spawn_y, last_worm_x, last_worm_y,
    head_radius, foods_active,
    food_sensor_nodes, food_sensor_angles, food_sensor_radii,
    bird_sensor_nodes, bird_sensor_angles, bird_sensor_radii,
    bots_sensor_nodes, bots_sensor_angles, bots_sensor_radii,
    hot_sensor_indices, cold_sensor_indices,
    activations, weights, inputs, calcium, vesicles, node_traces,
    astrocyte_gaba, ambient_gaba, dopamine, serotonin, norepinephrine, acetylcholine, melatonin,
    allowed_node_mask, resurrected_nodes, resurrected_domains, coma_counter,
    refractory_timers, node_to_domain, signals, node_signs, neuron_fatigue, synaptic_tags,
    csr_indices, csr_indptr, csc_indices, csc_indptr,
    num_neurons, max_astrocyte_gaba, gaba_recovery_rate,
    gaba_atp_tax, calcium_spike, calcium_decay,
    vesicle_depletion_rate, vesicle_recovery_rate,
    num_domains, trace_decay, decay_rate,
    flat_domains, domain_offsets, max_vesicle_pool,
    flat_anatomy_mask, flat_tier_mask,
    env_width, env_height, max_life_frames, speed_array, sun_intensity,
    physio_dna, env_params, 
    protected_nodes_mask, neuro_domains_mask,
    idx_hunger_hypothalamus, idx_amygdala_bla, idx_amygdala_cea, idx_sated,
    adenosine_pool, metabolic_waste, idx_pain_int,
    idx_eye_l, idx_eye_r, vlpo_state, idx_cpg_pacemaker, idx_stomach_cramp,
    idx_touch_l, idx_touch_r, idx_pain_l, idx_pain_r,
    motor_domain_mask,
    p_coma_thresh, p_seiz_thresh, p_toxic_thresh, p_sleep_thresh, worm_cpg,
    neuron_type, distance_buffer, r_max, node_biophysics_type,
    vesicular_zinc, sac_ach, sac_gaba,
    circadian_phase, idx_scn, 
    tactile_sensor_nodes, tactile_sensor_angles, tactile_sensor_radii,
    bite_power, has_bite_actuator, idx_bite, bite_force,
    rem_ach, satiety_cck, satiety_leptin, satiety_ghrelin, a1_receptors,
    syncytium_adjacency, domain_calcium, domain_potassium, domain_lactate, domain_ip3,
    eggs_buffer, eggs_active,
    min_x, max_x, min_y, max_y,
    food_eaten_count, bird_attack_count, matured_eggs_count, egg_cooldown,
    fear_domains_mask=None,
    nitric_oxide=None,
    visual_domains_mask=None,
    abgc_domains_mask=None,
    dg_domains_mask=None,
    phylogenetic_mask=None,
    ecb_2ag=None,
    idx_lhb_lateral=-1,
    idx_lhb_medial=-1,
    lhb_state=None,
    domain_d_serine=None,
    domain_glycine=None,
    cb_state=None,
    idx_io_climbing_l=-1,
    idx_io_climbing_r=-1,
    idx_vestib_proprio_l=-1,
    idx_vestib_proprio_r=-1,
    aldoc_domains_mask=None,
    cerebellar_domains_mask=None,
    oxytocin=None,
    oxt_metabolite=None,
    idx_oxytocin_pvn=-1,
    idx_smell_bots_l=-1,
    idx_smell_bots_r=-1,
    iprgc_melanopsin=None,
    lc_state=None,
    cx43_state=None,
    dopegal=None,
    node_hemisphere=None,
    domain_hemisphere=None,
    signal_history=None,
    splenial_seam_mask=None,
    tau_callosum=0,
    tau_callosum_fast=0,
    gaba_b_clamp=None,
    syncytium_weights=None,
    domain_activity=None,
    idx_amygdala_bla_r=-1,
    idx_amygdala_cea_r=-1,
    idx_lhb_lateral_r=-1,
    idx_lhb_medial_r=-1,
    spinal_domain_mask=None,
    wind_x=0.0,
    wind_y=0.0,
    rng_state=None,
    deferred_harrowing_mask=None,
    food_yield=500.0,
    egg_cost=2100.0,
    node_metab_weight=None,
    node_synaptic_maturity=None,
    connectome_ratio_u=1.0,
    radius_ratio_r=1.0,
    raw_bird_odor=None,
    bird_odor_state=None,
    domain_metab_state=None,
    metab_ema_state=None,
    eggs_laid_count=0,
    active_mask_buf=None,
    dom_active_sync_buf=None,
    scratch_nf=None,
    scratch_nb=None,
    scratch_df=None,
    scratch_di=None,
    scratch_db=None,
    brain_rng_state=None,
    p_struct=None,
    cog_state=None,
    env_objects=None,
    foods_meta=None,
    sensor_meta=None,
    pos_hd_exc_nodes=None,
    mec_grid_exc_nodes=None,
    node_in_domain_pos=None,
    hipp_pfc_nodes=None,
    syncytium_edges=None,
    gm_rmax_enforced=False,
    oestrous_state=None,
    bots_oestrous_phase=None,
    chemosensory_domains_mask=None,
    node_subtype_id=None
):
    steps_executed = 0
    is_dead = False
    death_reason_code = 0
    p_emb = physio_dna[18]
    p_juv = physio_dna[19]
    min_maturation_age = int(p_emb + p_juv)

    while steps_executed < max_steps and not is_dead:
        current_frame = frames_lived + steps_executed
        previous_hp = worm_health[0]
        stomach_before = stomach[0]

        if node_synaptic_maturity is not None and current_frame > 0 and (current_frame % 60 == 0):
            refresh_synaptic_maturity_numba(
                weights, num_neurons, allowed_node_mask, node_synaptic_maturity,
                csr_indices, csr_indptr
            )

        (
            is_dead, death_reason_code, meal_triggered,
            touch_l, touch_r, pain_l, pain_r, bird_attacking,
            motor_l, motor_r, bite_power,
            eye_l_act, eye_r_act, sun_x, sun_y, sun_intensity, inputs
        ) = fast_physics_step(
            True, current_frame,
            birds_active, birds_x, birds_y,
            birds_vx, birds_vy, birds_state, birds_timer,
            bots_active, bots_x, bots_y, bots_vx, bots_vy,
            bots_state, bots_timer, bots_health, bots_speed,
            motor_l, motor_r,
            motor_l_indices, motor_r_indices, motor_nodes,
            worm_x, worm_y, worm_angle, stomach, worm_health, neuron_health,
            foods_x, foods_y, max_stomach, spawn_x, spawn_y, last_worm_x, last_worm_y,
            head_radius, foods_active,
            food_sensor_nodes, food_sensor_angles, food_sensor_radii,
            bird_sensor_nodes, bird_sensor_angles, bird_sensor_radii,
            bots_sensor_nodes, bots_sensor_angles, bots_sensor_radii,
            hot_sensor_indices, cold_sensor_indices,
            activations, weights, inputs, calcium, vesicles,
            node_traces, astrocyte_gaba, ambient_gaba, dopamine,
            serotonin, norepinephrine, acetylcholine, melatonin,
            allowed_node_mask, resurrected_nodes, resurrected_domains, coma_counter,
            refractory_timers, node_to_domain, signals, node_signs,
            neuron_fatigue, synaptic_tags,
            csr_indices, csr_indptr, csc_indices, csc_indptr,
            num_neurons, max_astrocyte_gaba, gaba_recovery_rate,
            gaba_atp_tax, calcium_spike, calcium_decay,
            vesicle_depletion_rate, vesicle_recovery_rate,
            num_domains, trace_decay, decay_rate,
            flat_domains, domain_offsets, max_vesicle_pool,
            flat_anatomy_mask, flat_tier_mask,
            env_width, env_height, max_life_frames, speed_array, sun_intensity,
            physio_dna, env_params,
            protected_nodes_mask, neuro_domains_mask,
            idx_hunger_hypothalamus, idx_amygdala_bla, idx_amygdala_cea, idx_sated,
            adenosine_pool, metabolic_waste, idx_pain_int,
            idx_eye_l, idx_eye_r, vlpo_state, idx_cpg_pacemaker, idx_stomach_cramp,
            idx_touch_l, idx_touch_r, idx_pain_l, idx_pain_r,
            motor_domain_mask,
            p_coma_thresh, p_seiz_thresh, p_toxic_thresh, p_sleep_thresh,
            worm_cpg, neuron_type, distance_buffer, r_max,
            node_biophysics_type,
            vesicular_zinc,
            sac_ach,
            sac_gaba,
            circadian_phase, idx_scn,
            tactile_sensor_nodes, tactile_sensor_angles, tactile_sensor_radii,
            bite_power, has_bite_actuator, idx_bite, bite_force,
            rem_ach, satiety_cck, satiety_leptin, satiety_ghrelin, a1_receptors,
            fear_domains_mask,
            nitric_oxide,
            visual_domains_mask,
            abgc_domains_mask,
            dg_domains_mask,
            phylogenetic_mask,
            ecb_2ag,
            domain_ip3,
            domain_lactate,
            idx_lhb_lateral,
            idx_lhb_medial,
            lhb_state,
            domain_potassium,
            domain_d_serine,
            domain_glycine,
            cb_state,
            idx_io_climbing_l,
            idx_io_climbing_r,
            idx_vestib_proprio_l,
            idx_vestib_proprio_r,
            aldoc_domains_mask,
            cerebellar_domains_mask,
            oxytocin,
            oxt_metabolite,
            idx_oxytocin_pvn,
            idx_smell_bots_l,
            idx_smell_bots_r,
            iprgc_melanopsin,
            lc_state,
            cx43_state,
            dopegal,
            node_hemisphere,
            domain_hemisphere,
            signal_history,
            splenial_seam_mask,
            tau_callosum,
            tau_callosum_fast,
            gaba_b_clamp,
            None,
            None,
            idx_amygdala_bla_r,
            idx_amygdala_cea_r,
            idx_lhb_lateral_r,
            idx_lhb_medial_r,
            spinal_domain_mask,
            wind_x,
            wind_y,
            rng_state,
            deferred_harrowing_mask,
            food_yield,
            node_metab_weight,
            node_synaptic_maturity,
            connectome_ratio_u,
            raw_bird_odor,
            bird_odor_state,
            domain_metab_state,
            active_mask_buf,
            scratch_nf,
            scratch_nb,
            scratch_df,
            scratch_di,
            scratch_db,
            brain_rng_state,
            p_struct,
            cog_state,
            env_objects,
            foods_meta,
            sensor_meta,
            pos_hd_exc_nodes,
            mec_grid_exc_nodes,
            node_in_domain_pos,
            hipp_pfc_nodes,
            gm_rmax_enforced,
            chemosensory_domains_mask,
            node_subtype_id
        )

        step_gain = food_yield if meal_triggered else 0.0
        step_burn = max(0.0, stomach_before + step_gain - stomach[0])
        if metab_ema_state is not None and len(metab_ema_state) >= 2:
            metab_ema_state[0] = (0.995 * metab_ema_state[0]) + (0.005 * step_burn)
            metab_ema_state[1] = (0.9978 * metab_ema_state[1]) + (0.0022 * (step_gain - step_burn))

        if meal_triggered:
            food_eaten_count += 1
        if bird_attacking:
            bird_attack_count += 1

        # Domain-level intracellular calcium & activity reduction
        for d in range(num_domains):
            d_start = domain_offsets[d]
            d_end = domain_offsets[d + 1]
            if d_end > d_start:
                c_sum = 0.0
                a_sum = 0.0
                for node_idx in range(d_start, d_end):
                    n_i = flat_domains[node_idx]
                    c_sum += calcium[n_i]
                    a_sum += node_traces[n_i]
                inv_d = 1.0 / float(d_end - d_start)
                domain_calcium[d] = c_sum * inv_d
                if domain_activity is not None:
                    domain_activity[d] = a_sum * inv_d

        # Syncytium gap-junction step every 6 frames (skip locked curriculum domains for adenosine flux)
        if current_frame % 6 == 0:
            if dom_active_sync_buf is not None:
                dom_active_sync = dom_active_sync_buf
            else:
                dom_active_sync = np.zeros(num_domains, dtype=np.bool_)
                for d_a in range(num_domains):
                    st_a = domain_offsets[d_a]
                    en_a = domain_offsets[d_a + 1]
                    for idx_a in range(st_a, en_a):
                        if allowed_node_mask[flat_domains[idx_a]]:
                            dom_active_sync[d_a] = True
                            break
            syncytium_step(
                num_domains, syncytium_adjacency,
                dopamine, serotonin, norepinephrine, acetylcholine,
                adenosine_pool,
                stomach, max_stomach, vlpo_state,
                6,
                domain_calcium, p_seiz_thresh,
                domain_potassium, domain_lactate, domain_ip3,
                domain_d_serine,
                cx43_state,
                syncytium_weights,
                domain_activity,
                domain_hemisphere,
                dom_active_sync,
                syncytium_edges
            )

        # Stage 1 & Heterochronous Stage 2 Culmination: The Harrowing
        if current_frame == int(p_emb):
            pruned_count, _ = apply_the_harrowing(
                num_neurons, weights, synaptic_tags, node_traces,
                protected_nodes_mask, 0.05, 0.04,
                phylogenetic_mask=phylogenetic_mask,
                deferred_mask=deferred_harrowing_mask,
                only_deferred=False
            )
            if pruned_count > 0:
                compile_sparse_matrices_numba(
                    weights, num_neurons,
                    csr_indices, csr_indptr, csc_indices, csc_indptr
                )
        elif deferred_harrowing_mask is not None and current_frame == min_maturation_age:
            pruned_count, _ = apply_the_harrowing(
                num_neurons, weights, synaptic_tags, node_traces,
                protected_nodes_mask, 0.05, 0.04,
                phylogenetic_mask=phylogenetic_mask,
                deferred_mask=deferred_harrowing_mask,
                only_deferred=True
            )
            if pruned_count > 0:
                compile_sparse_matrices_numba(
                    weights, num_neurons,
                    csr_indices, csr_indptr, csc_indices, csc_indptr
                )

        # Infradian Neuroendocrine Oestrous Cycle & Oviposition (Hybrid Capital-Income gate)
        intero_unlocked = (
            (idx_sated >= 0 and allowed_node_mask[idx_sated]) or
            (idx_hunger_hypothalamus >= 0 and allowed_node_mask[idx_hunger_hypothalamus])
        )
        stomach_ratio = (stomach[0] / max_stomach) if max_stomach > 0.0 else 0.0
        leptin_val = satiety_leptin[0] if satiety_leptin is not None else 1.0
        under_trauma = (
            ((previous_hp - worm_health[0]) > 0.0)
            or (worm_health[0] < 40.0)
            or (idx_pain_int >= 0 and inputs[idx_pain_int] > 0.35)
        )
        if oestrous_state is not None:
            oes_stage = advance_oestrous_cycle_step(
                oestrous_state,
                current_frame >= min_maturation_age,
                stomach_ratio,
                leptin_val,
                intero_unlocked,
                under_trauma,
                worm_x,
                worm_y,
                bots_active,
                bots_x,
                bots_y,
                bots_oestrous_phase,
            )
        else:
            oes_stage = 2

        # Tier 6 epigenetically gated oestrous neuroendocrine pulse (60Hz equivalent of client.py 10Hz)
        if (
            oes_stage == 2
            and oxytocin is not None
            and 0 <= idx_oxytocin_pvn < num_neurons
            and allowed_node_mask[idx_oxytocin_pvn]
        ):
            has_active_bots = False
            for b_i in range(len(bots_active)):
                if bots_active[b_i]:
                    has_active_bots = True
                    break
            for d_i in range(num_domains):
                ox_v = oxytocin[d_i] + 0.0025
                oxytocin[d_i] = 5.0 if ox_v > 5.0 else ox_v
                if has_active_bots:
                    da_v = dopamine[d_i] + 0.00167
                    dopamine[d_i] = 5.0 if da_v > 5.0 else da_v

        leptin_ok = (satiety_leptin is None) or (not intero_unlocked) or (satiety_leptin[0] >= 0.60)
        capital_ok = (stomach[0] >= (0.70 * max_stomach)) and leptin_ok
        income_ok = False
        if metab_ema_state is not None and len(metab_ema_state) >= 2:
            p_ema = metab_ema_state[0]
            f_net = metab_ema_state[1]
            dyn_thresh = min(0.75 * max_stomach, egg_cost + (2.0 * 280.0 * radius_ratio_r * p_ema))
            leptin_inc_ok = (satiety_leptin is None) or (not intero_unlocked) or (satiety_leptin[0] >= 0.45)
            income_ok = (stomach[0] >= dyn_thresh) and leptin_inc_ok and (f_net >= (0.05 * p_ema))
        if egg_cooldown > 0:
            egg_cooldown -= 1
        elif (
            current_frame >= min_maturation_age
            and oes_stage == 2
            and (capital_ok or income_ok)
            and stomach[0] >= egg_cost
        ):
            stomach[0] -= egg_cost
            egg_cooldown = 250
            if oestrous_state is not None:
                oestrous_state[0] = METOESTRUS_ENTRY_PHASE
                oestrous_state[1] = 3.0
            for e_idx in range(len(eggs_active)):
                if not eggs_active[e_idx]:
                    eggs_buffer[e_idx, 0] = 250.0
                    eggs_buffer[e_idx, 1] = worm_x[0]
                    eggs_buffer[e_idx, 2] = worm_y[0]
                    eggs_buffer[e_idx, 3] = 50.0
                    eggs_active[e_idx] = True
                    eggs_laid_count += 1
                    break

        # Incubating eggs countdown, burrow shelter & stone-cairn pebble armor against predation
        num_birds = len(birds_active)
        for e_idx in range(len(eggs_active)):
            if eggs_active[e_idx]:
                eggs_buffer[e_idx, 0] -= 1.0
                e_x = eggs_buffer[e_idx, 1]
                e_y = eggs_buffer[e_idx, 2]
                in_b_egg = False
                peb_mult = 1.0
                if env_objects is not None:
                    for b_i in range(3):
                        if env_objects[16 + b_i, 4] > 0.5:
                            br = env_objects[16 + b_i, 2]
                            bdx = e_x - env_objects[16 + b_i, 0]
                            bdy = e_y - env_objects[16 + b_i, 1]
                            if (bdx * bdx + bdy * bdy) <= (br * br):
                                in_b_egg = True
                                break
                    if not in_b_egg:
                        carried_p = int(env_objects[25, 0])
                        near_pebs = 0
                        for p_i in range(6):
                            if p_i != carried_p and env_objects[19 + p_i, 4] > 0.5:
                                pdx = e_x - env_objects[19 + p_i, 0]
                                pdy = e_y - env_objects[19 + p_i, 1]
                                if (pdx * pdx + pdy * pdy) <= 1024.0:
                                    near_pebs += 1
                        if near_pebs == 1:
                            peb_mult = 0.50
                        elif near_pebs >= 2:
                            peb_mult = 0.15
                if not in_b_egg:
                    for b in range(num_birds):
                        if birds_active[b]:
                            dx = birds_x[b] - e_x
                            dy = birds_y[b] - e_y
                            if (dx * dx + dy * dy) < 625.0:
                                eggs_buffer[e_idx, 3] -= (2.0 * peb_mult)
                                if eggs_buffer[e_idx, 3] <= 0.0:
                                    break
                if eggs_buffer[e_idx, 3] <= 0.0:
                    eggs_active[e_idx] = False
                elif eggs_buffer[e_idx, 0] <= 0.0:
                    matured_eggs_count += 1
                    eggs_active[e_idx] = False

        # Damage & Pain Feedback (Nociceptive 5-HT surge across [0.0, 5.0] is handled in brain_step Section 1.9)
        damage_taken = previous_hp - worm_health[0]
        if damage_taken > 0.0:
            pain_signal = min(1.0, damage_taken / 10.0)
            inputs[idx_pain_int] = pain_signal
            stomach[0] = max(0.0, stomach[0] - 4.0)
        else:
            inputs[idx_pain_int] = 0.0

        # Coordinate bounding
        wx = worm_x[0]
        wy = worm_y[0]
        if wx > max_x: max_x = wx
        elif wx < min_x: min_x = wx
        if wy > max_y: max_y = wy
        elif wy < min_y: min_y = wy

        steps_executed += 1

    return (
        steps_executed, is_dead, death_reason_code,
        food_eaten_count, bird_attack_count, matured_eggs_count,
        min_x, max_x, min_y, max_y, egg_cooldown,
        motor_l, motor_r, bite_power, eggs_laid_count
    )


# =====================================================================
# --- 4. THE ENVIRONMENT WRAPPER (THE FACADE) ---
# =====================================================================
class WormEnvironment:
    def __init__(self, dna, blueprint, curriculum, starting_yolk=1000.0, env_blueprint=None, curriculum_tier=0):
        self.blueprint = blueprint
        self.curriculum = curriculum
        self.curriculum_tier = curriculum_tier
        if env_blueprint is None:
            env_blueprint = EnvironmentBlueprint()
        self.env = env_blueprint
        from systems.state_manager import _upgrade_physio_tail_if_compatible
        self.dna = _upgrade_physio_tail_if_compatible(np.copy(dna), self.blueprint, getattr(self.blueprint, 'dna_length', None))
        self.activations = np.zeros(self.blueprint.num_neurons, dtype=np.float64)
        self.weights = np.abs(self.dna[:blueprint.synapse_count]).copy()
        self.inputs = np.zeros(self.blueprint.num_neurons, dtype=np.float64)      
        self.node_traces = np.zeros(self.blueprint.num_neurons, dtype=np.float64)
        self.metabolic_waste = np.zeros(self.blueprint.num_neurons, dtype=np.float64)  
        self.resurrected_domains = np.zeros(self.blueprint.num_neurons, dtype=np.int32)
        self.physio_dna = self.dna[self.blueprint.synapse_count:].copy()
        if len(self.physio_dna) < len(self.blueprint.physio_start):
            self.physio_dna = np.concatenate((self.physio_dna, self.blueprint.physio_start[len(self.physio_dna):].copy()))
            self.dna = np.concatenate((self.dna[:self.blueprint.synapse_count], self.physio_dna))
        self.env_params = self.env.env_params
        self.worm_decay = self.physio_dna[1]
        self.worm_cpg = max(1, int(self.physio_dna[2]))
        self.starting_yolk = starting_yolk
        self.brain_damage_threshold = 0.20
        self.neuron_fatigue = np.zeros(self.blueprint.num_neurons, dtype=np.float64)
        self.synaptic_tags = np.zeros(self.blueprint.num_neurons * self.blueprint.num_neurons, dtype=np.float64)
        self.p_struct = np.zeros(self.blueprint.num_neurons * self.blueprint.num_neurons, dtype=np.float32)
        self.cog_state = np.zeros((6, self.blueprint.num_neurons), dtype=np.float64)
        self.vesicular_zinc = np.ones(self.blueprint.num_neurons, dtype=np.float64)
        self.sac_ach = np.zeros(self.blueprint.num_neurons, dtype=np.float64)
        self.sac_gaba = np.zeros(self.blueprint.num_neurons, dtype=np.float64)
        self.nitric_oxide = np.zeros(self.blueprint.num_neurons, dtype=np.float64)
        self.ecb_2ag = np.zeros(self.blueprint.num_neurons, dtype=np.float64)
        self.lhb_state = np.array([0.0, 0.0, 0.0, 0.0, 0.25, 0.25, 0.0], dtype=np.float64)
        self.cb_state = np.array([0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.circadian_phase = np.zeros(1, dtype=np.float64)

        self.motor_nodes = np.array(self.blueprint.motor_nodes, dtype=np.int32)

        # Biochemical Astrocyte Domains
        nd = self.blueprint.num_domains
        self.num_domains = nd
        active_tier = self.curriculum.get_tier(self.curriculum_tier)
        self.max_stomach = float(
            active_tier.max_stomach
            if getattr(active_tier, 'max_stomach', None) is not None
            else blueprint.max_stomach
        )
        self.food_yield = float(
            active_tier.food_yield
            if getattr(active_tier, 'food_yield', None) is not None
            else 500.0
        )
        self.egg_cost = float(
            active_tier.egg_cost
            if getattr(active_tier, 'egg_cost', None) is not None
            else (0.35 * self.max_stomach)
        )
        self.connectome_ratio_u = float(getattr(active_tier, 'connectome_ratio_u', 1.0))
        self.radius_ratio_r = float(getattr(active_tier, 'radius_ratio_r', 1.0))
        self.max_astrocyte_gaba = blueprint.max_astrocyte_gaba
        self.max_vesicle_pool = blueprint.max_vesicle_pool
        
        self.astrocyte_gaba = np.full(nd, self.max_astrocyte_gaba, dtype=np.float64)
        self.ambient_gaba = np.zeros(nd, dtype=np.float64)
        self.adenosine_pool = np.zeros(nd, dtype=np.float64)
        self.dopamine = np.zeros(nd, dtype=np.float64)
        self.serotonin = np.zeros(nd, dtype=np.float64)
        self.norepinephrine = np.zeros(nd, dtype=np.float64)
        self.acetylcholine = np.ones(nd, dtype=np.float64)
        
        # Authentic Connexin 43/30 Syncytial Substrates & Biophysical Fire Door Arrays
        self.domain_calcium = np.zeros(nd, dtype=np.float64)
        self.domain_potassium = np.full(nd, 4.0, dtype=np.float64)
        self.domain_lactate = np.full(nd, 1.5, dtype=np.float64)
        self.domain_ip3 = np.zeros(nd, dtype=np.float64)
        self.domain_d_serine = np.full(nd, 0.35, dtype=np.float64)
        self.domain_glycine = np.full(nd, 0.20, dtype=np.float64)
        # Oxytocin and Bioactive Cleavage Metabolites (MIF-1 / OT(4-9))
        self.oxytocin = np.zeros(nd, dtype=np.float64)
        self.oxt_metabolite = np.zeros(nd, dtype=np.float64)
        
        # Endocrine and Somatic State
        self.stomach = np.array([self.starting_yolk], dtype=np.float64)
        self.melatonin = np.zeros(1, dtype=np.float64)
        self.vlpo_state = np.zeros(5, dtype=np.int32)
        # [0]: slow-adapting M1 ipRGC melanopsin irradiance, [1]: emergency arousal orexin surge
        self.iprgc_melanopsin = np.zeros(2, dtype=np.float64)
        self.coma_counter = np.zeros(2, dtype=np.int64)
        self.worm_health = np.array([100.0], dtype=np.float32)

        # Phase 5.6 / Process S-C Sleep-Wake Reciprocal Dynamics & Multi-Scale Satiety Arrays:
        # rem_ach[0]=sld_on, [1]=vlpag_off, [2]=rem_fatigue, [3]=inos_state, [4]=a1_upreg, [5]=wake_hours
        self.rem_ach = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.satiety_cck = np.zeros(1, dtype=np.float64)
        self.satiety_leptin = np.full(1, 0.5, dtype=np.float64)
        self.satiety_ghrelin = np.zeros(1, dtype=np.float64)
        self.a1_receptors = np.zeros(nd, dtype=np.float64)
        self.lc_state = np.array([0.88, 0.15, 0.0, 0.0, 0.50, 0.15, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.cx43_state = np.zeros((nd, 4), dtype=np.float64)
        self.cx43_state[:, 0] = 0.75
        self.dopegal = np.full(nd, 1.4, dtype=np.float64)
        self.signal_history = np.zeros((4, self.blueprint.num_neurons), dtype=np.float64)
        self.gaba_b_clamp = np.zeros(self.blueprint.num_neurons, dtype=np.float64)
        self.syncytium_weights = (
            self.blueprint.syncytium_init_weights.copy()
            if hasattr(self.blueprint, "syncytium_init_weights")
            else self.blueprint.syncytium_adjacency.astype(np.float64).copy()
        )
        self.domain_activity = np.zeros(nd, dtype=np.float64)
        self.domain_metab_state = np.zeros(nd, dtype=np.float64)
        self.node_metab_weight = np.asarray(
            getattr(blueprint, 'node_metab_weight', np.full(blueprint.num_neurons, 0.75, dtype=np.float64)),
            dtype=np.float64
        )
        self.node_synaptic_maturity = np.ones(blueprint.num_neurons, dtype=np.float64)
        self.raw_bird_odor = np.zeros(max(2, len(getattr(blueprint, 'bird_sensor_nodes', []))), dtype=np.float64)
        self.bird_odor_state = np.zeros(16, dtype=np.float64)
        self.bird_odor_state[0] = 1.0
        self.bird_odor_state[1] = 1.0
        self.metab_ema_state = np.array([0.85, 0.0], dtype=np.float64)

        anatomy = blueprint.raw_json.get("anatomy", {}).get("sensory", {})
        self.idx_eye_l = anatomy.get("EYE_L", 0)
        self.idx_eye_r = anatomy.get("EYE_R", 0)

        self.sun_x = 0.0
        self.sun_y = 0.0
        self.sun_intensity = 1.0
        self.ambient_temp = 20.0

        active_tier = self.curriculum.get_tier(self.curriculum_tier)
        self.spawn_radius = active_tier.spawn_radius
        self.wind_strength = float(getattr(active_tier, 'wind_strength', 0.0))
        init_wind_angle = random.uniform(0.0, 2.0 * math.pi)
        self.wind_vec = np.array(
            [math.cos(init_wind_angle) * self.wind_strength, math.sin(init_wind_angle) * self.wind_strength],
            dtype=np.float64
        )
        self.rng_state = np.array([random.getrandbits(63) | 1, random.getrandbits(63) | 1], dtype=np.uint64)
        self.brain_rng_state = np.array([random.getrandbits(63) | 1, random.getrandbits(63) | 1], dtype=np.uint64)

        num_b = self.env.num_birds
        self.birds_active = np.zeros(num_b, dtype=np.bool_)
        self.birds_x = np.zeros(num_b, dtype=np.float32)
        self.birds_y = np.zeros(num_b, dtype=np.float32)
        self.birds_vx = np.zeros(num_b, dtype=np.float32)
        self.birds_vy = np.zeros(num_b, dtype=np.float32)
        self.birds_state = np.zeros(num_b, dtype=np.uint32)
        self.birds_timer = np.zeros(num_b, dtype=np.int32)

        if active_tier.spawn_predators:
            self.birds_active[:] = True
            for b in range(num_b):
                edge = random.randint(0, 3)
                if edge == 0:
                    self.birds_x[b] = random.uniform(0, self.env.width)
                    self.birds_y[b] = 0.0
                elif edge == 1:
                    self.birds_x[b] = random.uniform(0, self.env.width)
                    self.birds_y[b] = self.env.height
                elif edge == 2:
                    self.birds_x[b] = 0.0
                    self.birds_y[b] = random.uniform(0, self.env.height)
                else:
                    self.birds_x[b] = self.env.width
                    self.birds_y[b] = random.uniform(0, self.env.height)

        self.allowed_node_mask = np.zeros(blueprint.num_neurons, dtype=np.bool_)
        allowed_nodes = self.curriculum.get_all_unlocked_nodes_up_to(self.curriculum_tier)
        self.allowed_node_mask[allowed_nodes] = True

        # Phylogenetic Protection Mask:
        # Protects nodes inherited from previous curriculum tiers from PCDH culling
        self.phylogenetic_mask = np.zeros(self.blueprint.num_neurons, dtype=np.bool_)
        if self.curriculum_tier > 0:
            ancestor_nodes = self.curriculum.get_all_unlocked_nodes_up_to(self.curriculum_tier - 1)
            self.phylogenetic_mask[ancestor_nodes] = True
        
        tier_mask_2d = np.outer(self.allowed_node_mask, self.allowed_node_mask)
        self.flat_tier_mask = tier_mask_2d.flatten().astype(np.float64)

        self.neuron_health = np.ones(self.blueprint.num_neurons, dtype=np.float64)
        for i in range(blueprint.num_neurons):
            if not self.allowed_node_mask[i]:
                self.neuron_health[i] = 0.0

        self.refractory_timers = np.random.randint(0, 5, size=blueprint.num_neurons).astype(np.float64)
        self.vesicles = np.full(blueprint.num_neurons, self.max_vesicle_pool, dtype=np.float64)
        self.calcium = np.zeros(blueprint.num_neurons, dtype=np.float64)

        self.node_to_domain = np.zeros(blueprint.num_neurons, dtype=np.int32)
        for d, domain in enumerate(self.blueprint.astrocyte_domains):
            for node in domain:
                self.node_to_domain[node] = d

        self.signals = np.zeros(blueprint.num_neurons, dtype=np.float64)
        self.raw_activation = np.zeros(blueprint.num_neurons, dtype=np.float64)
        self.resurrected_nodes = np.zeros(blueprint.num_neurons, dtype=np.bool_)

        self.spawn_x = np.array([self.env.width / 2.0], dtype=np.float64)
        self.spawn_y = np.array([self.env.height / 2.0], dtype=np.float64)
        self.worm_x = self.spawn_x.copy()
        self.worm_y = self.spawn_y.copy()
        self.worm_angle = np.array([0.0], dtype=np.float64)
        self.last_worm_x = np.array([self.worm_x[0]], dtype=np.float64)
        self.last_worm_y = np.array([self.worm_y[0]], dtype=np.float64)
        self.speed_array = np.zeros(1, dtype=np.float64)
        self.motor_l = 0.0
        self.motor_r = 0.0

        # Active Bite Actuator Mapping
        self.idx_bite = getattr(self.blueprint, 'idx_bite', -1)
        self.bite_force = getattr(self.blueprint, 'bite_force', 1.0)
        self.has_bite_actuator = (self.idx_bite >= 0)
        self.bite_power = 0.0

        self.foods_active = np.zeros(self.env.num_foods, dtype=np.bool_)
        self.foods_x = np.random.uniform(50.0, self.env.width - 50.0, self.env.num_foods).astype(np.float64)
        self.foods_y = np.random.uniform(50.0, self.env.height - 50.0, self.env.num_foods).astype(np.float64)
        self.foods_active[:] = True
        
        if self.spawn_radius:
            for i in range(self.env.num_foods):
                angle = random.uniform(0, 2 * math.pi)
                dist = random.uniform(20.0, self.spawn_radius)
                self.foods_x[i] = max(15.0, min(self.env.width - 15.0, self.worm_x[0] + math.cos(angle) * dist))
                self.foods_y[i] = max(15.0, min(self.env.height - 15.0, self.worm_y[0] + math.sin(angle) * dist))

        self.num_bots = 5
        self.bots_active = np.full(self.num_bots, self.curriculum_tier >= 6, dtype=np.bool_)
        self.bots_x = np.random.uniform(50.0, self.env.width - 50.0, self.num_bots).astype(np.float64)
        self.bots_y = np.random.uniform(50.0, self.env.height - 50.0, self.num_bots).astype(np.float64)
        self.bots_vx = np.zeros(self.num_bots, dtype=np.float64)
        self.bots_vy = np.zeros(self.num_bots, dtype=np.float64)
        self.bots_state = np.zeros(self.num_bots, dtype=np.int32)
        self.bots_timer = np.zeros(self.num_bots, dtype=np.int32)
        self.bots_health = np.full(self.num_bots, 100.0, dtype=np.float64)
        self.bots_speed = np.zeros(self.num_bots, dtype=np.float64)
        self.bots_oestrous_phase = np.array(
            [initial_oestrous_phase(b + 1) for b in range(self.num_bots)], dtype=np.float64
        )
        self.oestrous_state = np.array([OESTRUS_ENTRY_PHASE, float(OESTRUS_DIOESTRUS)], dtype=np.float64)

        self.frames_lived = 0
        self.is_dead = False
        self.death_reason = ""
        self.death_reason_code = 0
        self.neurogenesis_events = List()
        self.neurogenesis_events.append((0, 0, 0))
        self.neurogenesis_events.clear()

        # =================================================================
        # CORE BIOLOGICAL REPRODUCTION REGISTRY (The Nest)
        # =================================================================
        self.eggs = []               # List of active LocalEgg entities
        self.hatched_pool = []       # Viable hatched offspring ready for adoption
        p_emb = self.physio_dna[18]
        p_juv = self.physio_dna[19]
        self.egg_cooldown = int(p_emb + p_juv)  # Juvenile maturation period: refractory delay before first oviposition
        self.next_egg_id = 1
        self.eggs_laid_total = 0
        self.eggs_hatched_total = 0

        self.headless_eggs_buffer = np.zeros((32, 4), dtype=np.float64)
        self.headless_eggs_active = np.zeros(32, dtype=np.bool_)

        # Priority 4 Ecological Enrichment pre-allocated tables (zero @njit allocations)
        self.env_objects = np.zeros((32, 6), dtype=np.float64)
        self.env_objects[25, 0] = -1.0  # carried_pebble_idx
        self.env_objects[25, 3] = 20.0  # body_temp_c
        self.env_objects[30, 5] = 750.0 # patch_regen_frames
        self.foods_meta = np.zeros((self.env.num_foods, 5), dtype=np.float64)
        self.foods_meta[:, 3] = 1.0
        self.foods_meta[:, 4] = -1.0
        self._init_enriched_arena(None, active_tier)

        # Zero-Allocation Sparse & brain_step Scratch Buffers
        max_synapses = blueprint.num_neurons * blueprint.num_neurons
        self.csr_indices = np.zeros(max_synapses, dtype=np.int32)
        self.csr_indptr = np.zeros(blueprint.num_neurons + 1, dtype=np.int32)
        self.csc_indices = np.zeros(max_synapses, dtype=np.int32)
        self.csc_indptr = np.zeros(blueprint.num_neurons + 1, dtype=np.int32)
        self.active_mask_one = np.ones(1, dtype=np.bool_)
        self.dom_active_sync = np.zeros(nd, dtype=np.bool_)
        self.combined_tier_anatomy_mask = np.zeros(max_synapses, dtype=np.float64)
        self.brain_scratch_nf = np.zeros((12, blueprint.num_neurons), dtype=np.float64)
        self.brain_scratch_nb = np.zeros((1, blueprint.num_neurons), dtype=np.bool_)
        self.brain_scratch_df = np.zeros((18, nd), dtype=np.float64)
        self.brain_scratch_di = np.zeros((5, nd), dtype=np.int32)
        self.brain_scratch_db = np.zeros((11, nd), dtype=np.bool_)
        self._refresh_tier_masks()

        # Enforce anatomy and active curriculum tier masks in a single fused pass
        _reset_masked_weights_numba(
            self.dna, self.dna, self.combined_tier_anatomy_mask,
            self.weights, self.blueprint.synapse_count, False
        )

        # 1. Execute Embryonic Pcdh-gamma Homophilic Culling with Phylogenetic Protection
        self.embryonic_culled_count = apply_pcdh_culling(
            self.blueprint.num_neurons,
            self.weights,
            self.neuron_health,
            self.blueprint.distance_buffer,
            self.blueprint.protected_nodes_mask,
            self.blueprint.node_biophysics_type,
            r_crowd=3.5,
            crowd_capacity=6,
            survival_coeff=0.08,
            phylogenetic_mask=self.phylogenetic_mask,
            flat_anatomy_mask=self.blueprint.flat_anatomy_mask,
            pcdh_nbr_indices=getattr(self.blueprint, 'pcdh_nbr_indices', None),
            pcdh_nbr_indptr=getattr(self.blueprint, 'pcdh_nbr_indptr', None),
            pcdh_r_crowd=getattr(self.blueprint, 'pcdh_r_crowd', 3.5)
        )

        self.compile_sparse_matrices()
        init_p_struct_pnn(
            self.weights, self.blueprint.node_biophysics_type, self.blueprint.num_neurons, self.p_struct,
            self.csr_indices, self.csr_indptr, getattr(self.blueprint, 'purkinje_nodes', None)
        )
        refresh_synaptic_maturity_numba(
            self.weights, self.blueprint.num_neurons, self.allowed_node_mask,
            self.node_synaptic_maturity, self.csr_indices, self.csr_indptr
        )

    def _refresh_tier_masks(self):
        """Precomputes combined anatomy*tier mask and domain activity flags once per tier."""
        if hasattr(self.blueprint, 'flat_anatomy_mask') and len(self.blueprint.flat_anatomy_mask) == len(self.flat_tier_mask):
            np.multiply(self.blueprint.flat_anatomy_mask, self.flat_tier_mask, out=self.combined_tier_anatomy_mask)
        else:
            np.copyto(self.combined_tier_anatomy_mask, self.flat_tier_mask)
        self.dom_active_sync.fill(False)
        dom_off = self.blueprint.domain_offsets
        flat_d = self.blueprint.flat_domains
        allowed = self.allowed_node_mask
        for d_a in range(self.num_domains):
            st_a = dom_off[d_a]
            en_a = dom_off[d_a + 1]
            for idx_a in range(st_a, en_a):
                if allowed[flat_d[idx_a]]:
                    self.dom_active_sync[d_a] = True
                    break

    def reset(self, dna=None, starting_yolk=None, curriculum_tier=None, life_seed=None):
        if starting_yolk is not None:
            self.starting_yolk = starting_yolk

        if curriculum_tier is not None and curriculum_tier != self.curriculum_tier:
            self.curriculum_tier = curriculum_tier
            active_tier = self.curriculum.get_tier(self.curriculum_tier)
            self.spawn_radius = active_tier.spawn_radius
            self.wind_strength = float(getattr(active_tier, 'wind_strength', 0.0))
            allowed_nodes = self.curriculum.get_all_unlocked_nodes_up_to(self.curriculum_tier)
            self.allowed_node_mask.fill(False)
            self.allowed_node_mask[allowed_nodes] = True
            self.phylogenetic_mask.fill(False)
            if self.curriculum_tier > 0:
                ancestor_nodes = self.curriculum.get_all_unlocked_nodes_up_to(self.curriculum_tier - 1)
                self.phylogenetic_mask[ancestor_nodes] = True
            tier_mask_2d = np.outer(self.allowed_node_mask, self.allowed_node_mask)
            self.flat_tier_mask = tier_mask_2d.flatten().astype(np.float64)
            self._refresh_tier_masks()
            self.max_stomach = float(
                active_tier.max_stomach
                if getattr(active_tier, 'max_stomach', None) is not None
                else self.blueprint.max_stomach
            )
            self.food_yield = float(
                active_tier.food_yield
                if getattr(active_tier, 'food_yield', None) is not None
                else 500.0
            )
            self.egg_cost = float(
                active_tier.egg_cost
                if getattr(active_tier, 'egg_cost', None) is not None
                else (0.35 * self.max_stomach)
            )
            self.connectome_ratio_u = float(getattr(active_tier, 'connectome_ratio_u', 1.0))
            self.radius_ratio_r = float(getattr(active_tier, 'radius_ratio_r', 1.0))

        syn_count = self.blueprint.synapse_count
        if dna is not None:
            expected_len = getattr(self.blueprint, 'dna_length', len(dna))
            if len(dna) != expected_len:
                from systems.state_manager import _upgrade_physio_tail_if_compatible
                dna = _upgrade_physio_tail_if_compatible(dna, self.blueprint, expected_len)
            if len(self.dna) != len(dna):
                self.dna = np.copy(dna)
                _reset_masked_weights_numba(
                    self.dna, self.dna, self.combined_tier_anatomy_mask,
                    self.weights, syn_count, False
                )
            else:
                _reset_masked_weights_numba(
                    dna, self.dna, self.combined_tier_anatomy_mask,
                    self.weights, syn_count, dna is not self.dna
                )
            physio_src = self.dna[syn_count:]
            if len(physio_src) > 0:
                p_len = min(len(self.physio_dna), len(physio_src))
                np.copyto(self.physio_dna[:p_len], physio_src[:p_len])
            self.worm_decay = self.physio_dna[1]
            self.worm_cpg = max(1, int(self.physio_dna[2]))
        else:
            _reset_masked_weights_numba(
                self.dna, self.dna, self.combined_tier_anatomy_mask,
                self.weights, syn_count, False
            )

        # 1. Execute Embryonic Pcdh-gamma Homophilic Culling with Phylogenetic Protection
        self.neuron_health.fill(1.0)
        self.neuron_health[~self.allowed_node_mask] = 0.0
        self.embryonic_culled_count = apply_pcdh_culling(
            self.blueprint.num_neurons,
            self.weights,
            self.neuron_health,
            self.blueprint.distance_buffer,
            self.blueprint.protected_nodes_mask,
            self.blueprint.node_biophysics_type,
            r_crowd=3.5,
            crowd_capacity=6,
            survival_coeff=0.08,
            phylogenetic_mask=self.phylogenetic_mask,
            flat_anatomy_mask=self.blueprint.flat_anatomy_mask,
            pcdh_nbr_indices=getattr(self.blueprint, 'pcdh_nbr_indices', None),
            pcdh_nbr_indptr=getattr(self.blueprint, 'pcdh_nbr_indptr', None),
            pcdh_r_crowd=getattr(self.blueprint, 'pcdh_r_crowd', 3.5)
        )

        # 2. Recompile sparse matrices
        self.compile_sparse_matrices()
        refresh_synaptic_maturity_numba(
            self.weights, self.blueprint.num_neurons, self.allowed_node_mask,
            self.node_synaptic_maturity, self.csr_indices, self.csr_indptr
        )

        # Neural dynamic buffers
        self.activations.fill(0.0)
        self.inputs.fill(0.0)
        self.signals.fill(0.0)
        self.signal_history.fill(0.0)
        self.gaba_b_clamp.fill(0.0)
        if hasattr(self.blueprint, "syncytium_init_weights"):
            np.copyto(self.syncytium_weights, self.blueprint.syncytium_init_weights)
        else:
            np.copyto(self.syncytium_weights, self.blueprint.syncytium_adjacency.astype(np.float64))
        self.domain_activity.fill(0.0)
        self.domain_metab_state.fill(0.0)
        self.raw_bird_odor.fill(0.0)
        self.bird_odor_state.fill(0.0)
        self.bird_odor_state[0] = 1.0
        self.bird_odor_state[1] = 1.0
        self.metab_ema_state[:] = [0.85, 0.0]
        self.raw_activation.fill(0.0)
        self.calcium.fill(0.0)
        self.node_traces.fill(0.0)
        self.metabolic_waste.fill(0.0)
        self.neuron_fatigue.fill(0.0)
        self.synaptic_tags.fill(0.0)
        init_p_struct_pnn(
            self.weights, self.blueprint.node_biophysics_type, self.blueprint.num_neurons, self.p_struct,
            self.csr_indices, self.csr_indptr, getattr(self.blueprint, 'purkinje_nodes', None)
        )
        self.cog_state.fill(0.0)
        self.vesicles.fill(self.max_vesicle_pool)
        self.vesicular_zinc.fill(1.0)
        self.sac_ach.fill(0.0)
        self.sac_gaba.fill(0.0)
        self.nitric_oxide.fill(0.0)
        self.ecb_2ag.fill(0.0)
        self.lhb_state[:] = [0.0, 0.0, 0.0, 0.0, 0.25, 0.25, 0.0]
        self.cb_state[:] = [0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.resurrected_nodes.fill(False)
        self.resurrected_domains.fill(0)
        det_rng = np.random.Generator(np.random.PCG64(int(life_seed))) if life_seed is not None else None
        if det_rng is not None:
            self.refractory_timers[:] = det_rng.integers(0, 5, size=self.blueprint.num_neurons)
            self.rng_state[0] = np.uint64(int(det_rng.integers(1, (1 << 62) - 1)) | 1)
            self.rng_state[1] = np.uint64(int(det_rng.integers(1, (1 << 62) - 1)) | 1)
            self.brain_rng_state[0] = np.uint64(int(det_rng.integers(1, (1 << 62) - 1)) | 1)
            self.brain_rng_state[1] = np.uint64(int(det_rng.integers(1, (1 << 62) - 1)) | 1)
        else:
            self.refractory_timers[:] = np.random.randint(0, 5, size=self.blueprint.num_neurons)
            self.rng_state[0] = np.uint64(random.getrandbits(63) | 1)
            self.rng_state[1] = np.uint64(random.getrandbits(63) | 1)
            self.brain_rng_state[0] = np.uint64(random.getrandbits(63) | 1)
            self.brain_rng_state[1] = np.uint64(random.getrandbits(63) | 1)

        # Biochemical Astrocyte Domains
        self.astrocyte_gaba.fill(self.max_astrocyte_gaba)
        self.ambient_gaba.fill(0.0)
        self.adenosine_pool.fill(0.0)
        self.dopamine.fill(0.0)
        self.serotonin.fill(0.0)
        self.norepinephrine.fill(0.0)
        self.acetylcholine.fill(1.0)
        self.domain_calcium.fill(0.0)
        self.domain_potassium.fill(4.0)
        self.domain_lactate.fill(1.5)
        self.domain_ip3.fill(0.0)
        self.domain_d_serine.fill(0.35)
        self.domain_glycine.fill(0.20)
        self.oxytocin.fill(0.0)
        self.oxt_metabolite.fill(0.0)
        self.a1_receptors.fill(0.0)

        # Endocrine and Somatic State
        self.stomach[0] = self.starting_yolk
        self.worm_health[0] = 100.0
        self.melatonin.fill(0.0)
        self.vlpo_state.fill(0)
        self.iprgc_melanopsin.fill(0.0)
        self.coma_counter.fill(0)
        self.circadian_phase.fill(0.0)
        self.rem_ach[:] = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
        self.satiety_cck.fill(0.0)
        self.satiety_leptin.fill(0.5)
        self.satiety_ghrelin.fill(0.0)
        self.lc_state[:] = [0.88, 0.15, 0.0, 0.0, 0.50, 0.15, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.cx43_state.fill(0.0)
        self.cx43_state[:, 0] = 0.75
        self.dopegal.fill(1.4)

        # Kinematics and spawn position
        self.worm_x[0] = self.spawn_x[0]
        self.worm_y[0] = self.spawn_y[0]
        self.last_worm_x[0] = self.spawn_x[0]
        self.last_worm_y[0] = self.spawn_y[0]
        self.worm_angle[0] = float(det_rng.uniform(0.0, 2.0 * math.pi)) if det_rng is not None else random.uniform(0.0, 2.0 * math.pi)
        self.speed_array.fill(0.0)
        self.motor_l = 0.0
        self.motor_r = 0.0
        self.bite_power = 0.0

        # Ambient Wind Vector (per-life random direction scaled by curriculum tier wind_strength)
        active_tier = self.curriculum.get_tier(self.curriculum_tier)
        self.wind_strength = float(getattr(active_tier, 'wind_strength', 0.0))
        wind_angle = float(det_rng.uniform(0.0, 2.0 * math.pi)) if det_rng is not None else random.uniform(0.0, 2.0 * math.pi)
        self.wind_vec[0] = math.cos(wind_angle) * self.wind_strength
        self.wind_vec[1] = math.sin(wind_angle) * self.wind_strength

        # Environmental entities (Foods)
        self.foods_active.fill(True)
        if self.spawn_radius:
            for i in range(self.env.num_foods):
                if det_rng is not None:
                    angle = float(det_rng.uniform(0.0, 2.0 * math.pi))
                    dist = float(det_rng.uniform(20.0, self.spawn_radius))
                else:
                    angle = random.uniform(0, 2 * math.pi)
                    dist = random.uniform(20.0, self.spawn_radius)
                self.foods_x[i] = max(15.0, min(self.env.width - 15.0, self.worm_x[0] + math.cos(angle) * dist))
                self.foods_y[i] = max(15.0, min(self.env.height - 15.0, self.worm_y[0] + math.sin(angle) * dist))
        else:
            if det_rng is not None:
                self.foods_x[:] = det_rng.uniform(50.0, self.env.width - 50.0, self.env.num_foods)
                self.foods_y[:] = det_rng.uniform(50.0, self.env.height - 50.0, self.env.num_foods)
            else:
                self.foods_x[:] = np.random.uniform(50.0, self.env.width - 50.0, self.env.num_foods)
                self.foods_y[:] = np.random.uniform(50.0, self.env.height - 50.0, self.env.num_foods)

        # Predators (Birds)
        num_b = self.env.num_birds
        self.birds_vx.fill(0.0)
        self.birds_vy.fill(0.0)
        self.birds_state.fill(0)
        self.birds_timer.fill(0)
        if active_tier.spawn_predators:
            self.birds_active.fill(True)
            for b in range(num_b):
                if det_rng is not None:
                    edge = int(det_rng.integers(0, 4))
                    if edge == 0:
                        self.birds_x[b] = float(det_rng.uniform(0.0, self.env.width))
                        self.birds_y[b] = 0.0
                    elif edge == 1:
                        self.birds_x[b] = float(det_rng.uniform(0.0, self.env.width))
                        self.birds_y[b] = self.env.height
                    elif edge == 2:
                        self.birds_x[b] = 0.0
                        self.birds_y[b] = float(det_rng.uniform(0.0, self.env.height))
                    else:
                        self.birds_x[b] = self.env.width
                        self.birds_y[b] = float(det_rng.uniform(0.0, self.env.height))
                else:
                    edge = random.randint(0, 3)
                    if edge == 0:
                        self.birds_x[b] = random.uniform(0, self.env.width)
                        self.birds_y[b] = 0.0
                    elif edge == 1:
                        self.birds_x[b] = random.uniform(0, self.env.width)
                        self.birds_y[b] = self.env.height
                    elif edge == 2:
                        self.birds_x[b] = 0.0
                        self.birds_y[b] = random.uniform(0, self.env.height)
                    else:
                        self.birds_x[b] = self.env.width
                        self.birds_y[b] = random.uniform(0, self.env.height)
        else:
            self.birds_active.fill(False)

        # Proto-social bots (Tier 6+: PHASE 6 FRIENDS)
        self.bots_active.fill(self.curriculum_tier >= 6)
        if det_rng is not None:
            self.bots_x[:] = det_rng.uniform(50.0, self.env.width - 50.0, self.num_bots)
            self.bots_y[:] = det_rng.uniform(50.0, self.env.height - 50.0, self.num_bots)
        else:
            self.bots_x[:] = np.random.uniform(50.0, self.env.width - 50.0, self.num_bots)
            self.bots_y[:] = np.random.uniform(50.0, self.env.height - 50.0, self.num_bots)
        self.bots_vx.fill(0.0)
        self.bots_vy.fill(0.0)
        self.bots_state.fill(0)
        self.bots_timer.fill(0)
        self.bots_health.fill(100.0)
        self.bots_speed.fill(0.0)
        seed_jitter = ((int(life_seed) * 0.6180339887498949) % TWO_PI) if life_seed is not None else 0.0
        for b in range(self.num_bots):
            self.bots_oestrous_phase[b] = initial_oestrous_phase(b + 1, jitter=seed_jitter)
        self.oestrous_state[0] = OESTRUS_ENTRY_PHASE
        self.oestrous_state[1] = float(OESTRUS_DIOESTRUS)

        # Lifecycle & Reproduction
        self.frames_lived = 0
        self.is_dead = False
        self.death_reason = "NONE"
        self.death_reason_code = 0
        self.eggs.clear()
        self.hatched_pool.clear()
        self.eggs_laid_total = 0
        self.eggs_hatched_total = 0
        p_emb = self.physio_dna[18]
        p_juv = self.physio_dna[19]
        self.egg_cooldown = int(p_emb + p_juv)
        self.headless_eggs_buffer.fill(0.0)
        self.headless_eggs_active.fill(False)
        self._init_enriched_arena(det_rng, active_tier)

        return self

    @property
    def oestrous_phase(self):
        return float(self.oestrous_state[0])

    @property
    def oestrous_stage(self):
        return int(self.oestrous_state[1])

    @property
    def oestrous_stage_name(self):
        return OESTRUS_STAGE_NAMES[max(0, min(3, int(self.oestrous_state[1])))]

    @property
    def carried_pebble_idx(self):
        return int(self.env_objects[25, 0])

    @property
    def life_toxic_morph(self):
        return int(self.env_objects[25, 1])

    @property
    def body_temp_c(self):
        return float(self.env_objects[25, 3])

    @property
    def in_burrow(self):
        return bool(self.env_objects[25, 4] > 0.5)

    @property
    def nuts_cracked_count(self):
        return int(self.env_objects[25, 5])

    def _init_enriched_arena(self, det_rng, active_tier):
        """Deterministically populates Priority 4 arena features for the active curriculum tier."""
        eo = self.env_objects
        fm = self.foods_meta
        eo.fill(0.0)
        eo[25, 0] = -1.0
        eo[25, 3] = 20.0
        eo[30, 5] = 750.0
        fm.fill(0.0)
        fm[:, 3] = 1.0
        fm[:, 4] = -1.0

        n_therm = min(6, int(getattr(active_tier, "num_thermal_zones", 0)))
        n_rocks = min(6, int(getattr(active_tier, "num_rocks", 0)))
        n_patches = min(4, int(getattr(active_tier, "num_food_patches", 0)))
        n_burrows = min(3, int(getattr(active_tier, "num_burrows", 0)))
        n_pebbles = min(6, int(getattr(active_tier, "num_pebbles", 0)))
        tox_frac = float(getattr(active_tier, "toxic_food_fraction", 0.0))
        nut_frac = float(getattr(active_tier, "hard_nut_fraction", 0.0))

        eo[30, 0] = float(n_therm)
        eo[30, 1] = float(n_rocks)
        eo[30, 2] = float(n_patches)
        eo[30, 3] = float(n_burrows)
        eo[30, 4] = float(n_pebbles)

        if n_therm == 0 and n_rocks == 0 and n_patches == 0 and n_burrows == 0 and n_pebbles == 0 and tox_frac <= 0.0 and nut_frac <= 0.0:
            return

        w = float(self.env.width)
        h = float(self.env.height)
        sx = float(self.spawn_x[0])
        sy = float(self.spawn_y[0])
        rad_bound = float(self.spawn_radius) if self.spawn_radius else min(w, h) * 0.44

        def _u(lo, hi):
            return float(det_rng.uniform(lo, hi)) if det_rng is not None else random.uniform(lo, hi)

        def _sample_pt(min_spawn=75.0, min_wall=55.0, avoid=None, min_sep=65.0):
            best_pt = None
            best_clear = -1e9
            for _ in range(60):
                ang = _u(0.0, 2.0 * math.pi)
                r = _u(min_spawn, max(min_spawn + 10.0, rad_bound))
                px = max(min_wall, min(w - min_wall, sx + math.cos(ang) * r))
                py = max(min_wall, min(h - min_wall, sy + math.sin(ang) * r))
                if math.hypot(px - sx, py - sy) < min_spawn:
                    continue
                if not avoid:
                    return px, py
                min_c = min(math.hypot(px - ax, py - ay) - (sep + min_sep) for ax, ay, sep in avoid)
                if min_c >= 0.0:
                    return px, py
                if min_c > best_clear:
                    best_clear = min_c
                    best_pt = (px, py)
            if best_pt is not None:
                return best_pt
            return max(min_wall, min(w - min_wall, sx + min_spawn + 10.0)), max(min_wall, min(h - min_wall, sy))

        # 1. Thermal microclimates (rows 0..5): strictly non-overlapping so Hot & Cold areas never overlap
        placed_thermals = []
        for z_i in range(n_therm):
            zr = _u(95.0, 125.0)
            if z_i == 2 and n_therm >= 3:
                # Tier 5+ hydrothermal spring: warm oasis at night, scalding midday hazard
                delta_c = 18.0
            elif z_i % 2 == 0:
                delta_c = 14.0
            else:
                delta_c = -14.0

            therm_wall = max(70.0, zr + 12.0)
            therm_sep = 16.0
            zx = None
            zy = None
            therm_bound = max(rad_bound, 290.0)
            # Phase A: sample around spawn within arena bounds keeping separation
            for _ in range(120):
                ang = _u(0.0, 2.0 * math.pi)
                r_try = _u(80.0, max(90.0, therm_bound))
                px = max(therm_wall, min(w - therm_wall, sx + math.cos(ang) * r_try))
                py = max(therm_wall, min(h - therm_wall, sy + math.sin(ang) * r_try))
                if math.hypot(px - sx, py - sy) < 80.0:
                    continue
                if all(math.hypot(px - ax, py - ay) >= (zr + ar + therm_sep) for ax, ay, ar in placed_thermals):
                    zx, zy = px, py
                    break

            # Phase B: guaranteed non-overlap fallback across full playable arena
            if zx is None:
                best_cand = None
                best_clear = -1e9
                x_lo = min(therm_wall, w * 0.5)
                x_hi = max(x_lo, w - therm_wall)
                y_lo = min(therm_wall, h * 0.5)
                y_hi = max(y_lo, h - therm_wall)
                for try_i in range(160):
                    px = _u(x_lo, x_hi) if x_hi > x_lo else x_lo
                    py = _u(y_lo, y_hi) if y_hi > y_lo else y_lo
                    if try_i < 120 and math.hypot(px - sx, py - sy) < 60.0:
                        continue
                    if not placed_thermals:
                        zx, zy = px, py
                        break
                    min_clear = min(math.hypot(px - ax, py - ay) - (zr + ar) for ax, ay, ar in placed_thermals)
                    if min_clear >= therm_sep:
                        zx, zy = px, py
                        break
                    if min_clear > best_clear:
                        best_clear = min_clear
                        best_cand = (px, py)
                if zx is None and best_cand is not None:
                    zx, zy = best_cand
                    max_allowed_r = max(
                        20.0,
                        min(math.hypot(zx - ax, zy - ay) - ar - 4.0 for ax, ay, ar in placed_thermals),
                    )
                    zr = min(zr, max_allowed_r)
                elif zx is None:
                    zx, zy = x_lo, y_lo

            eo[z_i] = (zx, zy, zr, delta_c, 1.0, 0.0)
            placed_thermals.append((zx, zy, zr))

        placed_rocks = []
        # 2. Solid rock obstacles (rows 6..11)
        for r_i in range(n_rocks):
            rx, ry = _sample_pt(min_spawn=75.0, min_wall=55.0, avoid=placed_rocks, min_sep=55.0)
            rr = _u(18.0, 26.0)
            eo[6 + r_i] = (rx, ry, rr, rr * 0.90, 1.0, 0.0)
            placed_rocks.append((rx, ry, rr))

        placed_patches = []
        # 3. Regenerating food patches (rows 12..15)
        for p_i in range(n_patches):
            px, py = _sample_pt(min_spawn=65.0, min_wall=75.0, avoid=placed_rocks, min_sep=45.0)
            pr = _u(52.0, 65.0)
            eo[12 + p_i] = (px, py, pr, 0.0, 1.0, 0.0)
            placed_patches.append((px, py, pr))

        # 4. Safe burrows (rows 16..18): clear of food patches and rocks
        burrow_avoid = placed_rocks + placed_patches
        placed_burrows = []
        for b_i in range(n_burrows):
            bx, by = _sample_pt(min_spawn=70.0, min_wall=65.0, avoid=burrow_avoid, min_sep=45.0)
            br = 28.0
            eo[16 + b_i] = (bx, by, br, 0.0, 1.0, 0.0)
            placed_burrows.append((bx, by, br))

        # 5. Carryable stone pebbles (rows 19..24)
        for peb_i in range(n_pebbles):
            px, py = _sample_pt(min_spawn=45.0, min_wall=45.0, avoid=placed_rocks, min_sep=22.0)
            eo[19 + peb_i] = (px, py, 4.5, 0.0, 1.0, 0.0)

        # 6. Re-cluster foods into patches & assign randomized per-life toxic flavor morphs + hard nuts
        num_f = len(self.foods_x)
        if n_patches > 0 and num_f > 0:
            for f in range(num_f):
                p_idx = f % n_patches
                px_c, py_c, pr_c = placed_patches[p_idx]
                ang = _u(0.0, 2.0 * math.pi)
                rr_f = _u(8.0, pr_c)
                fx = max(20.0, min(w - 20.0, px_c + math.cos(ang) * rr_f))
                fy = max(20.0, min(h - 20.0, py_c + math.sin(ang) * rr_f))
                self.foods_x[f] = fx
                self.foods_y[f] = fy
                fm[f, 4] = float(p_idx)

        if tox_frac > 0.0 and num_f > 0:
            if det_rng is not None:
                tox_morph = 1 if int(det_rng.integers(0, 2)) == 0 else 2
            else:
                tox_morph = 1 if random.randint(0, 1) == 0 else 2
            safe_morph = 2 if tox_morph == 1 else 1
            eo[25, 1] = float(tox_morph)
            n_tox = max(1, int(round(num_f * tox_frac)))
            n_nut = int(round(num_f * nut_frac)) if nut_frac > 0.0 else 0
            for f in range(num_f):
                if f < n_tox:
                    fm[f, 0] = 1.0  # toxic mimic
                    fm[f, 1] = float(tox_morph)
                    fm[f, 3] = 0.15
                elif f < (n_tox + n_nut):
                    fm[f, 0] = 2.0  # uncracked hard-shelled nut
                    fm[f, 1] = float(safe_morph)
                    fm[f, 3] = 1.75
                else:
                    fm[f, 0] = 0.0  # nutritious berry
                    fm[f, 1] = float(safe_morph)
                    fm[f, 3] = 1.0
        elif nut_frac > 0.0 and num_f > 0:
            n_nut = max(1, int(round(num_f * nut_frac)))
            for f in range(n_nut):
                fm[f, 0] = 2.0
                fm[f, 3] = 1.75

    def evaluate_life(self, diag_logger=None, max_frames=None):
        if max_frames is None:
            max_frames = self.env.max_life_frames

        spawn_x = self.worm_x[0]
        spawn_y = self.worm_y[0]
        min_x = spawn_x
        max_x = spawn_x
        min_y = spawn_y
        max_y = spawn_y
        food_eaten_count = 0
        bird_attack_count = 0
        matured_eggs_count = 0
        eggs_laid_count = 0
        egg_cooldown = self.egg_cooldown

        chunk_size = 20 if diag_logger is not None else 100

        while not self.is_dead and self.frames_lived < max_frames:
            steps_to_run = min(chunk_size, max_frames - self.frames_lived)
            (
                steps_done, is_dead, death_code,
                food_eaten_count, bird_attack_count, matured_eggs_count,
                min_x, max_x, min_y, max_y, egg_cooldown,
                self.motor_l, self.motor_r, self.bite_power, eggs_laid_count
            ) = run_amortized_headless_kernel(
                steps_to_run, self.frames_lived,
                self.birds_active, self.birds_x, self.birds_y,
                self.birds_vx, self.birds_vy, self.birds_state, self.birds_timer,
                self.bots_active, self.bots_x, self.bots_y, self.bots_vx, self.bots_vy,
                self.bots_state, self.bots_timer, self.bots_health, self.bots_speed,
                self.motor_l, self.motor_r,
                self.blueprint.motor_l, self.blueprint.motor_r, self.motor_nodes,
                self.worm_x, self.worm_y, self.worm_angle, self.stomach, self.worm_health, self.neuron_health,
                self.foods_x, self.foods_y, self.max_stomach, self.spawn_x, self.spawn_y, self.last_worm_x, self.last_worm_y,
                self.blueprint.head_radius, self.foods_active,
                self.blueprint.food_sensor_nodes, self.blueprint.food_sensor_angles, self.blueprint.food_sensor_radii,
                self.blueprint.bird_sensor_nodes, self.blueprint.bird_sensor_angles, self.blueprint.bird_sensor_radii,
                self.blueprint.bots_sensor_nodes, self.blueprint.bots_sensor_angles, self.blueprint.bots_sensor_radii,
                self.blueprint.hot_sensor_indices, self.blueprint.cold_sensor_indices,
                self.activations, self.weights, self.inputs, self.calcium, self.vesicles,
                self.node_traces, self.astrocyte_gaba, self.ambient_gaba, self.dopamine,
                self.serotonin, self.norepinephrine, self.acetylcholine, self.melatonin,
                self.allowed_node_mask, self.resurrected_nodes, self.resurrected_domains, self.coma_counter,
                self.refractory_timers, self.node_to_domain, self.signals, self.blueprint.node_signs,
                self.neuron_fatigue, self.synaptic_tags,
                self.csr_indices, self.csr_indptr, self.csc_indices, self.csc_indptr,
                self.blueprint.num_neurons, self.max_astrocyte_gaba, self.blueprint.gaba_recovery_rate,
                self.blueprint.gaba_atp_tax, self.blueprint.calcium_spike, self.blueprint.calcium_decay,
                self.blueprint.vesicle_depletion_rate, self.blueprint.vesicle_recovery_rate,
                self.num_domains, self.blueprint.trace_decay, self.blueprint.decay_rate,
                self.blueprint.flat_domains, self.blueprint.domain_offsets, self.blueprint.max_vesicle_pool,
                self.blueprint.flat_anatomy_mask, self.flat_tier_mask,
                self.env.width, self.env.height, self.env.max_life_frames, self.speed_array, self.sun_intensity,
                self.physio_dna, self.env_params,
                self.blueprint.protected_nodes_mask, self.blueprint.neuro_domains_mask,
                self.blueprint.idx_hunger_hypothalamus, self.blueprint.idx_amygdala_bla, self.blueprint.idx_amygdala_cea, self.blueprint.idx_sated,
                self.adenosine_pool, self.metabolic_waste, self.blueprint.idx_pain_int,
                self.blueprint.idx_eye_l, self.blueprint.idx_eye_r, self.vlpo_state, self.blueprint.idx_cpg_pacemaker, self.blueprint.idx_stomach_cramp,
                self.blueprint.idx_touch_l, self.blueprint.idx_touch_r, self.blueprint.idx_pain_l, self.blueprint.idx_pain_r,
                self.blueprint.motor_domain_mask,
                self.blueprint.coma_threshold, self.blueprint.seizure_threshold, self.blueprint.toxic_threshold, self.blueprint.sleep_threshold,
                self.worm_cpg, self.blueprint.neuron_type, self.blueprint.distance_buffer, self.blueprint.r_max,
                self.blueprint.node_biophysics_type,
                self.vesicular_zinc,
                self.sac_ach,
                self.sac_gaba,
                self.circadian_phase, self.blueprint.idx_scn,
                self.blueprint.tactile_sensor_nodes, self.blueprint.tactile_sensor_angles, self.blueprint.tactile_sensor_radii,
                self.bite_power, self.has_bite_actuator, self.idx_bite, self.bite_force,
                self.rem_ach, self.satiety_cck, self.satiety_leptin, self.satiety_ghrelin, self.a1_receptors,
                self.blueprint.syncytium_adjacency,
                self.domain_calcium, self.domain_potassium, self.domain_lactate, self.domain_ip3,
                self.headless_eggs_buffer, self.headless_eggs_active,
                min_x, max_x, min_y, max_y,
                food_eaten_count, bird_attack_count, matured_eggs_count, egg_cooldown,
                self.blueprint.fear_domains_mask,
                self.nitric_oxide,
                getattr(self.blueprint, 'visual_domains_mask', None),
                getattr(self.blueprint, 'abgc_domains_mask', None),
                getattr(self.blueprint, 'dg_domains_mask', None),
                self.phylogenetic_mask,
                self.ecb_2ag,
                self.blueprint.idx_lhb_lateral,
                self.blueprint.idx_lhb_medial,
                self.lhb_state,
                self.domain_d_serine,
                self.domain_glycine,
                self.cb_state,
                getattr(self.blueprint, 'idx_io_climbing_l', -1),
                getattr(self.blueprint, 'idx_io_climbing_r', -1),
                getattr(self.blueprint, 'idx_vestib_proprio_l', -1),
                getattr(self.blueprint, 'idx_vestib_proprio_r', -1),
                getattr(self.blueprint, 'aldoc_domains_mask', None),
                getattr(self.blueprint, 'cerebellar_domains_mask', None),
                self.oxytocin,
                self.oxt_metabolite,
                getattr(self.blueprint, 'idx_oxytocin_pvn', -1),
                getattr(self.blueprint, 'idx_smell_bots_l', -1),
                getattr(self.blueprint, 'idx_smell_bots_r', -1),
                self.iprgc_melanopsin,
                self.lc_state,
                self.cx43_state,
                self.dopegal,
                getattr(self.blueprint, 'node_hemisphere', None),
                getattr(self.blueprint, 'domain_hemisphere', None),
                self.signal_history,
                getattr(self.blueprint, 'splenial_seam_mask', None),
                getattr(self.blueprint, 'tau_callosum', 0),
                getattr(self.blueprint, 'tau_callosum_fast', 0),
                self.gaba_b_clamp,
                self.syncytium_weights,
                self.domain_activity,
                getattr(self.blueprint, 'idx_amygdala_bla_r', -1),
                getattr(self.blueprint, 'idx_amygdala_cea_r', -1),
                getattr(self.blueprint, 'idx_lhb_lateral_r', -1),
                getattr(self.blueprint, 'idx_lhb_medial_r', -1),
                getattr(self.blueprint, 'spinal_domain_mask', None),
                float(self.wind_vec[0]),
                float(self.wind_vec[1]),
                self.rng_state,
                getattr(self.blueprint, 'deferred_harrowing_mask', None),
                self.food_yield,
                self.egg_cost,
                self.node_metab_weight,
                self.node_synaptic_maturity,
                self.connectome_ratio_u,
                self.radius_ratio_r,
                self.raw_bird_odor,
                self.bird_odor_state,
                self.domain_metab_state,
                self.metab_ema_state,
                eggs_laid_count,
                self.active_mask_one,
                self.dom_active_sync,
                self.brain_scratch_nf,
                self.brain_scratch_nb,
                self.brain_scratch_df,
                self.brain_scratch_di,
                self.brain_scratch_db,
                self.brain_rng_state,
                self.p_struct,
                self.cog_state,
                self.env_objects,
                self.foods_meta,
                getattr(self.blueprint, "sensor_meta", None),
                getattr(self.blueprint, "pos_hd_exc_nodes", None),
                getattr(self.blueprint, "mec_grid_exc_nodes", None),
                getattr(self.blueprint, "node_in_domain_pos", None),
                getattr(self.blueprint, "hipp_pfc_nodes", None),
                getattr(self.blueprint, "syncytium_edges", None),
                True,
                self.oestrous_state,
                self.bots_oestrous_phase,
                getattr(self.blueprint, "chemosensory_domains_mask", None),
                getattr(self.blueprint, "node_subtype_id", None)
            )

            self.frames_lived += steps_done
            self.is_dead = is_dead
            self.death_reason_code = death_code
            self.egg_cooldown = egg_cooldown

            # Catastrophic neurodegeneration: terminate early if heavily brain damaged
            if not self.is_dead and self.active_neuron_health_mean < self.brain_damage_threshold:
                self.is_dead = True
                self.death_reason_code = 7
                break

            if diag_logger and self.frames_lived % 20 == 0:
                diag_logger.log_diagnostic_frame(self, self.blueprint, self.frames_lived)

        if self.is_dead:
            if self.death_reason_code == 0: self.death_reason = "Immortality Achieved"
            elif self.death_reason_code == 1: self.death_reason = "Paralyzed"
            elif self.death_reason_code == 2: self.death_reason = "Starved"
            elif self.death_reason_code == 3: self.death_reason = "Executed for the sin of sloth"
            elif self.death_reason_code == 4: self.death_reason = "Brain Dead"
            elif self.death_reason_code == 5: self.death_reason = "The mind was strong, but the body was weak"
            elif self.death_reason_code == 6: self.death_reason = "Catatonic Stupor"
            elif self.death_reason_code == 7: self.death_reason = "Heavily Brain Damaged"
            else: self.death_reason = "Unknown Matrix Glitch"

        # Harmonic Diminishing Returns for Food
        food_bonus = 0
        for i in range(1, food_eaten_count + 1):
            food_bonus += int(5000 / i)

        # Smooth Harmonic Reproduction & Incubation Credit:
        # - 20% (4,000 / i) on valid adult oviposition (after paying full egg_cost ATP)
        # - 80% (16,000 / i) on full hatching, plus continuous pro-rata incubation * nest-health
        #   credit for surviving still-incubating eggs when the parent's evaluation ends
        #   (eliminating the 2-frame +20,000 death-timing cliff while keeping 0 hatch bonus for bird-destroyed nests).
        egg_bonus = 0
        for i in range(1, eggs_laid_count + 1):
            egg_bonus += int(4000 / i)
        for i in range(1, matured_eggs_count + 1):
            egg_bonus += int(16000 / i)

        surviving_fracs = []
        for e_idx in range(len(self.headless_eggs_active)):
            if self.headless_eggs_active[e_idx]:
                rem_t = float(self.headless_eggs_buffer[e_idx, 0])
                e_hlth = float(self.headless_eggs_buffer[e_idx, 3])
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

        # Cap distance score to the active tier's food spawn radius to prevent straight-line wall rushing
        if self.spawn_radius is not None:
            safe_dist = min(float(self.spawn_radius), safe_dist)

        self.last_food_eaten_count = int(food_eaten_count)
        self.last_eggs_laid_count = int(eggs_laid_count)
        self.last_matured_eggs_count = int(matured_eggs_count)
        self.last_bird_attack_count = int(bird_attack_count)
        life_score = int((self.frames_lived // 10) + safe_dist + food_bonus + egg_bonus - (bird_attack_count * 1000))
        return max(1, life_score)

    def compile_sparse_matrices(self):
        compile_sparse_matrices_numba(
            self.weights, 
            self.blueprint.num_neurons, 
            self.csr_indices, 
            self.csr_indptr, 
            self.csc_indices, 
            self.csc_indptr
        )

    @property
    def active_neuron_health_mean(self):
        if np.any(self.allowed_node_mask):
            return float(np.mean(self.neuron_health[self.allowed_node_mask]))
        return float(np.mean(self.neuron_health))

    def step(self, fast_mode=True):
        if self.is_dead: 
            return self.is_dead, self.death_reason, False, False

        prev_resurrected = self.resurrected_nodes.copy() if not fast_mode else None
        previous_hp = self.worm_health[0]
        stomach_before = self.stomach[0]
        if self.frames_lived > 0 and (self.frames_lived % 60 == 0):
            refresh_synaptic_maturity_numba(
                self.weights, self.blueprint.num_neurons, self.allowed_node_mask,
                self.node_synaptic_maturity, self.csr_indices, self.csr_indptr
            )

        (
            self.is_dead, self.death_reason_code, meal_triggered,
            touch_l, touch_r, pain_l, pain_r, bird_attacking, 
            self.motor_l, self.motor_r, self.bite_power,
            eye_l_activation, eye_r_activation, self.sun_x, self.sun_y, self.sun_intensity, self.inputs
        ) = fast_physics_step(
            fast_mode, self.frames_lived, 
            self.birds_active, self.birds_x, self.birds_y,
            self.birds_vx, self.birds_vy, self.birds_state, self.birds_timer, 
            self.bots_active, self.bots_x, self.bots_y, self.bots_vx, self.bots_vy, 
            self.bots_state, self.bots_timer, self.bots_health, self.bots_speed,
            self.motor_l, self.motor_r, 
            self.blueprint.motor_l, self.blueprint.motor_r, self.motor_nodes,
            self.worm_x, self.worm_y, self.worm_angle, self.stomach, self.worm_health, self.neuron_health,
            self.foods_x, self.foods_y, self.max_stomach, self.spawn_x, self.spawn_y, self.last_worm_x, self.last_worm_y,
            self.blueprint.head_radius, self.foods_active,
            self.blueprint.food_sensor_nodes, self.blueprint.food_sensor_angles, self.blueprint.food_sensor_radii,
            self.blueprint.bird_sensor_nodes, self.blueprint.bird_sensor_angles, self.blueprint.bird_sensor_radii,
            self.blueprint.bots_sensor_nodes, self.blueprint.bots_sensor_angles, self.blueprint.bots_sensor_radii,
            self.blueprint.hot_sensor_indices, self.blueprint.cold_sensor_indices,
            self.activations, self.weights, self.inputs, self.calcium, self.vesicles, 
            self.node_traces, self.astrocyte_gaba, self.ambient_gaba, self.dopamine, 
            self.serotonin, self.norepinephrine, self.acetylcholine, self.melatonin,
            self.allowed_node_mask, self.resurrected_nodes, self.resurrected_domains, self.coma_counter, 
            self.refractory_timers, self.node_to_domain, self.signals, self.blueprint.node_signs, 
            self.neuron_fatigue, self.synaptic_tags,
            self.csr_indices, self.csr_indptr, self.csc_indices, self.csc_indptr,
            self.blueprint.num_neurons, self.max_astrocyte_gaba, self.blueprint.gaba_recovery_rate, 
            self.blueprint.gaba_atp_tax, self.blueprint.calcium_spike, self.blueprint.calcium_decay, 
            self.blueprint.vesicle_depletion_rate, self.blueprint.vesicle_recovery_rate, 
            self.num_domains, self.blueprint.trace_decay, self.blueprint.decay_rate, 
            self.blueprint.flat_domains, self.blueprint.domain_offsets, self.blueprint.max_vesicle_pool, 
            self.blueprint.flat_anatomy_mask, self.flat_tier_mask,
            self.env.width, self.env.height, self.env.max_life_frames, self.speed_array, self.sun_intensity,
            self.physio_dna, self.env_params,  
            self.blueprint.protected_nodes_mask, self.blueprint.neuro_domains_mask,
            self.blueprint.idx_hunger_hypothalamus, self.blueprint.idx_amygdala_bla, self.blueprint.idx_amygdala_cea, self.blueprint.idx_sated,
            self.adenosine_pool, self.metabolic_waste, self.blueprint.idx_pain_int,
            self.blueprint.idx_eye_l, self.blueprint.idx_eye_r, self.vlpo_state, self.blueprint.idx_cpg_pacemaker, self.blueprint.idx_stomach_cramp,
            self.blueprint.idx_touch_l, self.blueprint.idx_touch_r, self.blueprint.idx_pain_l, self.blueprint.idx_pain_r,
            self.blueprint.motor_domain_mask,
            self.blueprint.coma_threshold, self.blueprint.seizure_threshold, self.blueprint.toxic_threshold, self.blueprint.sleep_threshold, 
            self.worm_cpg, self.blueprint.neuron_type, self.blueprint.distance_buffer, self.blueprint.r_max, 
            self.blueprint.node_biophysics_type,
            self.vesicular_zinc,
            self.sac_ach,
            self.sac_gaba,
            self.circadian_phase, self.blueprint.idx_scn, 
            self.blueprint.tactile_sensor_nodes, self.blueprint.tactile_sensor_angles, self.blueprint.tactile_sensor_radii,
            self.bite_power, self.has_bite_actuator, self.idx_bite, self.bite_force,
            self.rem_ach, self.satiety_cck, self.satiety_leptin, self.satiety_ghrelin, self.a1_receptors,
            self.blueprint.fear_domains_mask,
            self.nitric_oxide,
            getattr(self.blueprint, 'visual_domains_mask', None),
            getattr(self.blueprint, 'abgc_domains_mask', None),
            getattr(self.blueprint, 'dg_domains_mask', None),
            self.phylogenetic_mask,
            self.ecb_2ag,
            self.domain_ip3,
            self.domain_lactate,
            self.blueprint.idx_lhb_lateral,
            self.blueprint.idx_lhb_medial,
            self.lhb_state,
            self.domain_potassium,
            self.domain_d_serine,
            self.domain_glycine,
            self.cb_state,
            getattr(self.blueprint, 'idx_io_climbing_l', -1),
            getattr(self.blueprint, 'idx_io_climbing_r', -1),
            getattr(self.blueprint, 'idx_vestib_proprio_l', -1),
            getattr(self.blueprint, 'idx_vestib_proprio_r', -1),
            getattr(self.blueprint, 'aldoc_domains_mask', None),
            getattr(self.blueprint, 'cerebellar_domains_mask', None),
            self.oxytocin,
            self.oxt_metabolite,
            getattr(self.blueprint, 'idx_oxytocin_pvn', -1),
            getattr(self.blueprint, 'idx_smell_bots_l', -1),
            getattr(self.blueprint, 'idx_smell_bots_r', -1),
            self.iprgc_melanopsin,
            self.lc_state,
            self.cx43_state,
            self.dopegal,
            getattr(self.blueprint, 'node_hemisphere', None),
            getattr(self.blueprint, 'domain_hemisphere', None),
            self.signal_history,
            getattr(self.blueprint, 'splenial_seam_mask', None),
            getattr(self.blueprint, 'tau_callosum', 0),
            getattr(self.blueprint, 'tau_callosum_fast', 0),
            self.gaba_b_clamp,
            None,
            None,
            getattr(self.blueprint, 'idx_amygdala_bla_r', -1),
            getattr(self.blueprint, 'idx_amygdala_cea_r', -1),
            getattr(self.blueprint, 'idx_lhb_lateral_r', -1),
            getattr(self.blueprint, 'idx_lhb_medial_r', -1),
            getattr(self.blueprint, 'spinal_domain_mask', None),
            float(self.wind_vec[0]),
            float(self.wind_vec[1]),
            self.rng_state,
            getattr(self.blueprint, 'deferred_harrowing_mask', None),
            self.food_yield,
            self.node_metab_weight,
            self.node_synaptic_maturity,
            self.connectome_ratio_u,
            self.raw_bird_odor,
            self.bird_odor_state,
            self.domain_metab_state,
            self.active_mask_one,
            self.brain_scratch_nf,
            self.brain_scratch_nb,
            self.brain_scratch_df,
            self.brain_scratch_di,
            self.brain_scratch_db,
            self.brain_rng_state,
            self.p_struct,
            self.cog_state,
            self.env_objects,
            self.foods_meta,
            getattr(self.blueprint, "sensor_meta", None),
            getattr(self.blueprint, "pos_hd_exc_nodes", None),
            getattr(self.blueprint, "mec_grid_exc_nodes", None),
            getattr(self.blueprint, "node_in_domain_pos", None),
            getattr(self.blueprint, "hipp_pfc_nodes", None),
            True,
            getattr(self.blueprint, "chemosensory_domains_mask", None),
            getattr(self.blueprint, "node_subtype_id", None)
        )

        step_gain = self.food_yield if meal_triggered else 0.0
        step_burn = max(0.0, stomach_before + step_gain - self.stomach[0])
        self.metab_ema_state[0] = (0.995 * self.metab_ema_state[0]) + (0.005 * step_burn)
        self.metab_ema_state[1] = (0.9978 * self.metab_ema_state[1]) + (0.0022 * (step_gain - step_burn))
        
        # Update domain-level intracellular calcium & activity for the Biophysical Fire Door & Glial Plasticity
        for d in range(self.num_domains):
            d_nodes = self.blueprint.astrocyte_domains[d] if d < len(self.blueprint.astrocyte_domains) else []
            if len(d_nodes) > 0:
                self.domain_calcium[d] = float(np.mean(self.calcium[d_nodes]))
                self.domain_activity[d] = float(np.mean(self.node_traces[d_nodes]))

        if self.frames_lived % 6 == 0:
            syncytium_step(
                self.num_domains, self.blueprint.syncytium_adjacency,
                self.dopamine, self.serotonin, self.norepinephrine, self.acetylcholine,
                self.adenosine_pool,
                self.stomach, self.max_stomach, self.vlpo_state,
                6,
                self.domain_calcium, self.blueprint.seizure_threshold,
                self.domain_potassium, self.domain_lactate, self.domain_ip3,
                self.domain_d_serine,
                self.cx43_state,
                self.syncytium_weights,
                self.domain_activity,
                getattr(self.blueprint, 'domain_hemisphere', None),
                self.dom_active_sync,
                getattr(self.blueprint, 'syncytium_edges', None)
            )

        # ====================================================================
        # STAGE 1 CULMINATION: THE HARROWING (ASTROCYTE SYNAPTIC PRUNING AUDIT)
        # ====================================================================
        p_emb = self.physio_dna[18]
        p_juv = self.physio_dna[19]
        deferred_mask = getattr(self.blueprint, 'deferred_harrowing_mask', None)
        if self.frames_lived == int(p_emb):
            pruned_count, _ = apply_the_harrowing(
                self.blueprint.num_neurons,
                self.weights,
                self.synaptic_tags,
                self.node_traces,
                self.blueprint.protected_nodes_mask,
                eligibility_threshold=0.05,
                min_coordination=0.04,
                phylogenetic_mask=self.phylogenetic_mask,
                deferred_mask=deferred_mask,
                only_deferred=False
            )
            if pruned_count > 0:
                self.compile_sparse_matrices()
        elif deferred_mask is not None and self.frames_lived == int(p_emb + p_juv):
            pruned_count, _ = apply_the_harrowing(
                self.blueprint.num_neurons,
                self.weights,
                self.synaptic_tags,
                self.node_traces,
                self.blueprint.protected_nodes_mask,
                eligibility_threshold=0.05,
                min_coordination=0.04,
                phylogenetic_mask=self.phylogenetic_mask,
                deferred_mask=deferred_mask,
                only_deferred=True
            )
            if pruned_count > 0:
                self.compile_sparse_matrices()

        # ====================================================================
        # INFRADIAN OESTROUS CYCLE & IN-SITU EGG LAYING MECHANISM
        # ====================================================================
        if self.egg_cooldown > 0:
            self.egg_cooldown -= 1

        # Somatic surplus: Hybrid Capital-Income oviposition gate with allometric egg_cost
        SURPLUS_THRESHOLD = 0.70 * self.max_stomach
        REPRODUCTIVE_TAX = self.egg_cost

        MIN_MATURATION_AGE = int(p_emb + p_juv)  # Stage 3 Adult Lifecycle
        intero_unlocked = (
            (self.blueprint.idx_sated >= 0 and self.allowed_node_mask[self.blueprint.idx_sated]) or
            (self.blueprint.idx_hunger_hypothalamus >= 0 and self.allowed_node_mask[self.blueprint.idx_hunger_hypothalamus])
        )
        stomach_ratio = (float(self.stomach[0]) / float(self.max_stomach)) if self.max_stomach > 0.0 else 0.0
        leptin_val = float(self.satiety_leptin[0])
        idx_pain_int = getattr(self.blueprint, 'idx_pain_int', -1)
        under_trauma = (
            ((previous_hp - self.worm_health[0]) > 0.0)
            or (self.worm_health[0] < 40.0)
            or (idx_pain_int >= 0 and self.inputs[idx_pain_int] > 0.35)
        )
        oes_stage = advance_oestrous_cycle_step(
            self.oestrous_state,
            self.frames_lived >= MIN_MATURATION_AGE,
            stomach_ratio,
            leptin_val,
            intero_unlocked,
            under_trauma,
            self.worm_x,
            self.worm_y,
            self.bots_active,
            self.bots_x,
            self.bots_y,
            self.bots_oestrous_phase,
        )

        # Tier 6 epigenetically gated oestrous neuroendocrine pulse (60Hz equivalent of client.py 10Hz)
        idx_oxt_pvn = getattr(self.blueprint, 'idx_oxytocin_pvn', -1)
        if (
            oes_stage == OESTRUS_OESTRUS
            and 0 <= idx_oxt_pvn < self.blueprint.num_neurons
            and self.allowed_node_mask[idx_oxt_pvn]
        ):
            self.oxytocin[:] = np.minimum(5.0, self.oxytocin + 0.0025)
            if np.any(self.bots_active):
                self.dopamine[:] = np.minimum(5.0, self.dopamine + 0.00167)

        leptin_ok = (self.satiety_leptin[0] >= 0.60) if intero_unlocked else True
        capital_ok = (self.stomach[0] >= SURPLUS_THRESHOLD) and leptin_ok
        p_ema = float(self.metab_ema_state[0])
        f_net = float(self.metab_ema_state[1])
        dyn_thresh = min(0.75 * self.max_stomach, REPRODUCTIVE_TAX + (2.0 * 280.0 * self.radius_ratio_r * p_ema))
        leptin_inc_ok = (self.satiety_leptin[0] >= 0.45) if intero_unlocked else True
        income_ok = (self.stomach[0] >= dyn_thresh) and leptin_inc_ok and (f_net >= (0.05 * p_ema))
        if (
            self.frames_lived >= MIN_MATURATION_AGE
            and oes_stage == OESTRUS_OESTRUS
            and (capital_ok or income_ok)
            and self.stomach[0] >= REPRODUCTIVE_TAX
            and self.egg_cooldown <= 0
        ):
            self.stomach[0] -= REPRODUCTIVE_TAX
            self.egg_cooldown = 250  # Enforce resting period between clutches
            self.oestrous_state[0] = METOESTRUS_ENTRY_PHASE
            self.oestrous_state[1] = float(OESTRUS_METOESTRUS)

            offspring_dna = mutate_dna(self.dna, self.blueprint, self.curriculum, self.curriculum_tier)
            new_egg = LocalEgg(self.next_egg_id, self.worm_x[0], self.worm_y[0], offspring_dna, max_timer=250)
            self.next_egg_id += 1
            self.eggs.append(new_egg)
            self.eggs_laid_total += 1

        # Update Incubating Eggs, Burrow Shelter & Stone-Cairn Pebble Armor
        for egg in self.eggs:
            if egg.hatched or egg.destroyed:
                continue

            egg.timer -= 1

            in_b_egg = False
            peb_mult = 1.0
            for b_i in range(3):
                if self.env_objects[16 + b_i, 4] > 0.5:
                    br = self.env_objects[16 + b_i, 2]
                    if math.hypot(egg.x - self.env_objects[16 + b_i, 0], egg.y - self.env_objects[16 + b_i, 1]) <= br:
                        in_b_egg = True
                        break
            if not in_b_egg:
                carried_p = int(self.env_objects[25, 0])
                near_pebs = 0
                for p_i in range(6):
                    if p_i != carried_p and self.env_objects[19 + p_i, 4] > 0.5:
                        if math.hypot(egg.x - self.env_objects[19 + p_i, 0], egg.y - self.env_objects[19 + p_i, 1]) <= 32.0:
                            near_pebs += 1
                if near_pebs == 1:
                    peb_mult = 0.50
                elif near_pebs >= 2:
                    peb_mult = 0.15

            # Predators attack vulnerable, unattended nests
            if not in_b_egg:
                for b in range(self.env.num_birds):
                    if self.birds_active[b]:
                        dist_to_egg = math.hypot(self.birds_x[b] - egg.x, self.birds_y[b] - egg.y)
                        if dist_to_egg < 25.0:
                            egg.health -= (2.0 * peb_mult)
                            if egg.health <= 0.0:
                                egg.destroyed = True
                                break

            # Maturation & Hatching Event
            if egg.timer <= 0 and not egg.destroyed and not egg.hatched:
                egg.hatched = True
                self.eggs_hatched_total += 1
                self.hatched_pool.append(egg)

        # Purge destroyed eggs to free memory
        self.eggs = [e for e in self.eggs if not e.destroyed]

        damage_taken = previous_hp - self.worm_health[0]
        if damage_taken > 0:
            pain_signal = min(1.0, damage_taken / 10.0)
            self.inputs[self.blueprint.idx_pain_int] = pain_signal
            self.stomach[0] = max(0.0, self.stomach[0] - 4.0)
        else:
            self.inputs[self.blueprint.idx_pain_int] = 0.0

        if not self.is_dead and self.active_neuron_health_mean < self.brain_damage_threshold:
            self.is_dead = True
            self.death_reason_code = 7

        if self.is_dead:
            if self.death_reason_code == 0: self.death_reason = "Immortality Achieved"
            elif self.death_reason_code == 1: self.death_reason = "Paralyzed"
            elif self.death_reason_code == 2: self.death_reason = "Starved"
            elif self.death_reason_code == 3: self.death_reason = "Executed for the sin of sloth"
            elif self.death_reason_code == 4: self.death_reason = "Brain Dead"
            elif self.death_reason_code == 5: self.death_reason = "The mind was strong, but the body was weak"
            elif self.death_reason_code == 6: self.death_reason = "Catatonic Stupor"
            elif self.death_reason_code == 7: self.death_reason = "Heavily Brain Damaged"
            else: self.death_reason = "Unknown Matrix Glitch"

        self.neurogenesis_events.clear()
        if not fast_mode and prev_resurrected is not None:
            newly_revived = np.where(self.resurrected_nodes & ~prev_resurrected)[0]
            for idx in newly_revived:
                self.neurogenesis_events.append((int(idx), int(self.resurrected_domains[idx]), int(self.frames_lived)))

        self.frames_lived += 1
        return self.is_dead, self.death_reason, meal_triggered, bird_attacking
