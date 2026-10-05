import numpy as np
import math
from numba import njit
from numba.typed import List

@njit(fastmath=True, nogil=True)
def compile_sparse_matrices_numba(weights, num_neurons, csr_indices, csr_indptr, csc_indices, csc_indptr):
    """
    NUMBA-NATIVE SPARSE COMPILER:
    Bypasses scipy.sparse entirely to keep the GIL dropped during multithreading.
    Operates on pre-allocated max-size C-arrays to respect the Zero-Allocation rule.
    """
    # 1. Build CSR (Outgoing Connections)
    csr_ptr = 0
    for i in range(num_neurons):
        csr_indptr[i] = csr_ptr
        for j in range(num_neurons):
            w_idx = i * num_neurons + j
            if weights[w_idx] != 0.0:
                csr_indices[csr_ptr] = j
                csr_ptr += 1
    csr_indptr[num_neurons] = csr_ptr

    # 2. Build CSC (Incoming Connections)
    csc_ptr = 0
    for j in range(num_neurons):  # Note: 'j' is the target here
        csc_indptr[j] = csc_ptr
        for i in range(num_neurons): # 'i' is the source
            w_idx = i * num_neurons + j
            if weights[w_idx] != 0.0:
                csc_indices[csc_ptr] = i
                csc_ptr += 1
    csc_indptr[num_neurons] = csc_ptr

@njit(fastmath=True, nogil=True)
def apply_pcdh_culling(
    num_neurons,
    weights,
    neuron_health,
    distance_buffer,
    protected_nodes_mask,
    node_biophysics_type,
    r_crowd=18.0,
    crowd_capacity=6,
    survival_coeff=0.08
):
    """
    STAGE 1: EMBRYONIC PCDH-GAMMA HOMOPHILIC CULLING
    Population-autonomous, density-dependent programmed cell death.
    Evaluates local spatial crowding against homophilic synaptic connectivity.
    Neurons in overcrowded clusters lacking sufficient homophilic matching
    contacts fail to maintain AKT survival signals, triggering Bax-mediated
    apoptosis and synaptic severance prior to behavioral evaluation.
    """
    culled_count = 0

    for i in range(num_neurons):
        # Never cull protected nodes (sensory, motor, limbic) or already dead nodes
        if protected_nodes_mask[i] or neuron_health[i] <= 0.0:
            continue

        b_type_i = node_biophysics_type[i]
        local_density = 0
        homophilic_strength = 0.0

        for j in range(num_neurons):
            if i == j:
                continue
            w_idx = i * num_neurons + j
            dist = distance_buffer[w_idx]

            # Detect living neighbors within local spatial radius
            if dist <= r_crowd and neuron_health[j] > 0.0:
                local_density += 1
                # Homophilic matching: same biophysical specialization
                if node_biophysics_type[j] == b_type_i:
                    w_out = abs(weights[w_idx])
                    w_in = abs(weights[j * num_neurons + i])
                    homophilic_strength += (w_out + w_in)

        # Density-dependent competition threshold
        # Overcrowding forces competition for homophilic survival signals
        if local_density > crowd_capacity:
            excess_crowd = local_density - crowd_capacity
            required_signal = excess_crowd * survival_coeff

            # Insufficient homophilic innervation -> Bax activation -> Apoptosis
            if homophilic_strength < required_signal:
                neuron_health[i] = 0.0
                culled_count += 1

                # Sever all incoming and outgoing synapses structurally
                for j in range(num_neurons):
                    weights[i * num_neurons + j] = 0.0
                    weights[j * num_neurons + i] = 0.0

    return culled_count

@njit(fastmath=True, nogil=True)
def syncytium_step(
    num_domains, syncytium_adjacency, 
    dopamine, serotonin, norepinephrine, acetylcholine, 
    ambient_gaba, adenosine_pool, stomach, max_stomach_val, vlpo_state, 
    ticks_to_simulate
):
    """
    SECONDARY ROUTER: Handles all slow biochemical diffusion across the Astrocyte Gap Junction network.
    Decoupled from the high-speed SNN electrical loop to allow asynchronous batch processing.
    """
    for _ in range(ticks_to_simulate):
        base_P = 0.15 if vlpo_state[0] > 0 else 0.05
        if stomach[0] < (max_stomach_val * 0.1):
            base_P = 0.0
            
        if base_P > 0.0:
            for d1 in range(num_domains):
                for d2 in range(d1 + 1, num_domains):
                    if syncytium_adjacency[d1, d2] == 1:
                        diff_da = (dopamine[d1] - dopamine[d2]) * base_P
                        dopamine[d1] -= diff_da
                        dopamine[d2] += diff_da
                        
                        diff_se = (serotonin[d1] - serotonin[d2]) * base_P
                        serotonin[d1] -= diff_se
                        serotonin[d2] += diff_se
                        
                        diff_ne = (norepinephrine[d1] - norepinephrine[d2]) * base_P
                        norepinephrine[d1] -= diff_ne
                        norepinephrine[d2] += diff_ne
                        
                        diff_ach = (acetylcholine[d1] - acetylcholine[d2]) * base_P
                        acetylcholine[d1] -= diff_ach
                        acetylcholine[d2] += diff_ach
                        
                        if norepinephrine[d1] > 0.5 or norepinephrine[d2] > 0.5:
                            continue 
                        
                        diff_gaba = (ambient_gaba[d1] - ambient_gaba[d2]) * base_P
                        ambient_gaba[d1] -= diff_gaba
                        ambient_gaba[d2] += diff_gaba
                        
                        diff_ado = (adenosine_pool[d1] - adenosine_pool[d2]) * base_P
                        adenosine_pool[d1] -= diff_ado
                        adenosine_pool[d2] += diff_ado

@njit(fastmath=True, nogil=True)
def brain_step(
    # --- CONTEXT ---
    fast_mode, frames_lived,
    
    # --- DYNAMIC STATE ---
    activations, weights, inputs, neuron_health,
    calcium, vesicles, traces, node_traces, 
    astrocyte_gaba, ambient_gaba, dopamine, serotonin, norepinephrine, acetylcholine, melatonin, stomach, max_stomach,
    allowed_node_mask, resurrected_nodes, resurrected_domains, coma_counter, 
    refractory_timers, node_to_domain, 
    signals, node_signs, 

    # ---> SLEEP DYNAMICS ARRAYS <---
    adenosine_pool, metabolic_waste, 
    
    # ---> SFA: Spike Frequency Adaption (Calcium fatigue) <---
    neuron_fatigue,

    # ---> STC: Synaptic Tagging & Capture <---
    synaptic_tags,
    
    # ---> SPARSE MATRICES (The Treasure Maps) <---
    csr_indices, csr_indptr, csc_indices, csc_indptr,
    
    # ---> WIRING ECONOMY & BIOPHYSICS ARRAYS <---
    neuron_type, distance_buffer, r_max,
    node_biophysics_type, 
    vesicular_zinc,
    sac_ach, sac_gaba,

    # --- LOGGING ---
    neurogenesis_events,

    # --- BLUEPRINT CONSTANTS ---
    num_neurons, max_astrocyte_gaba, gaba_recovery_rate, 
    gaba_atp_tax, calcium_spike, calcium_decay, 
    vesicle_depletion_rate, vesicle_recovery_rate, 
    num_domains, trace_decay, decay_rate, 
    flat_domains, domain_offsets, max_vesicle_pool,
    
    # --- ENGINE PARAMS ---
    physio_dna, 

    # --- PHYLOGENETIC MASKS ---
    flat_anatomy_mask, flat_tier_mask,

    # --- DYNAMIC BIOLOGY MASKS ---
    protected_nodes_mask, neuro_domains_mask,
    idx_hunger_hypothalamus, idx_amygdala_bla, idx_amygdala_cea, idx_sated, idx_eye_l, idx_eye_r,
    vlpo_state, idx_pain_l, idx_pain_r, idx_pain_int, motor_domain_mask,
    p_coma_thresh, p_seiz_thresh, p_toxic_thresh, p_sleep_thresh, circadian_phase, idx_scn, hot_sensor_indices, cold_sensor_indices
):
    """
    SINGLE SOURCE OF TRUTH FOR NEUROCHEMISTRY AND CELLULAR PHYSIOLOGY.
    """
    worm_lr              = physio_dna[0]  
    p_basal_metab        = physio_dna[3]
    p_astro_cost         = physio_dna[4]
    p_heal_mult          = physio_dna[5]
    p_excitotox_dmg      = physio_dna[6]
    p_gaba_start         = physio_dna[7]
    p_gaba_mult          = physio_dna[8]
    p_apoptosis_calc     = physio_dna[9]
    p_act_thresh         = physio_dna[10]
    p_global_inhib       = physio_dna[11]
    p_neuro_prob         = physio_dna[14]
    p_neuro_demand       = physio_dna[15]
    fear_threshold       = physio_dna[16]
    hunger_veto_strength = float(physio_dna[17])
     
    next_activations = np.zeros(num_neurons, dtype=np.float64)

    pain_signal = max(inputs[idx_pain_int], inputs[idx_pain_l], inputs[idx_pain_r])
    
    max_stomach_val = max_stomach
    orexin_level = max(0.0, min(1.0, 1.0 - (stomach[0] / max_stomach_val)))
    is_asleep = (vlpo_state[0] > 0)
    is_nrem = (vlpo_state[0] == 1)
    is_rem = (vlpo_state[0] == 2)
    
    # ====================================================================
    # ONTOGENETIC LIFE STAGES (0-150: Embryonic, 150-300: Juvenile, 300+: Adult)
    # ====================================================================
    is_embryonic = (frames_lived < 150)
    is_juvenile = (frames_lived >= 150 and frames_lived < 300)
    is_adult = (frames_lived >= 300)

    # Subunit kinetic interpolation for Juvenile transition (0.0 = NR2B, 1.0 = NR2A)
    nr2a_maturation = 0.0
    if is_juvenile:
        nr2a_maturation = (frames_lived - 150.0) / 150.0
    elif is_adult:
        nr2a_maturation = 1.0
    
    # ====================================================================
    # 0. REFRACTORY TIMERS & GLOBAL INHIBITION
    # ====================================================================
    for i in range(num_neurons):
        if refractory_timers[i] > 0:
            refractory_timers[i] -= 1
            
    inhibition = np.sum(activations) * p_global_inhib

    # ====================================================================
    # 1. ASTROCYTE METABOLISM & RECYCLING (DOMAIN-LEVEL)
    # ====================================================================
    for d in range(num_domains): 
        if ambient_gaba[d] > 0.0:
            decayed_gaba = ambient_gaba[d] * 0.1
            ambient_gaba[d] -= decayed_gaba
            astrocyte_gaba[d] += (decayed_gaba * 0.95)

        if astrocyte_gaba[d] < max_astrocyte_gaba and stomach[0] > 0.0:
            missing_gaba = max_astrocyte_gaba - astrocyte_gaba[d]
            synthesis_amount = min(gaba_recovery_rate, missing_gaba)
            astrocyte_gaba[d] += synthesis_amount
            proportional_tax = (synthesis_amount / max(1e-5, gaba_recovery_rate)) * gaba_atp_tax
            stomach[0] = max(0.0, stomach[0] - proportional_tax)

        if astrocyte_gaba[d] > max_astrocyte_gaba:
            astrocyte_gaba[d] = max_astrocyte_gaba

    # ====================================================================
    # A. AVERSIVE ENCODING (SEROTONIN PUNISHMENT)
    # ====================================================================
    if pain_signal > 0.05:
        for d in range(num_domains):
            serotonin[d] = min(5.0, serotonin[d] + (pain_signal * 1.5))

    # ====================================================================
    # B. THE SUBCORTICAL WAKEUP REFLEX (Trauma shatter)
    # ====================================================================
    if is_asleep and pain_signal > 0.5:
        vlpo_state[0] = 0
        is_asleep = False
        is_nrem = False
        is_rem = False
        for d in range(num_domains):
            adenosine_pool[d] = 0.0
            acetylcholine[d] = 0.2
            norepinephrine[d] = 1.0
            ambient_gaba[d] = 0.0
        inputs[idx_amygdala_cea] = 1.0

# ====================================================================
    # 2. SHORT-TERM PLASTICITY & POTENTIATION (STP/STD)
    # ====================================================================
    signals.fill(0.0) 
    for i in range(num_neurons):
        d = node_to_domain[i]
        b_type = node_biophysics_type[i]  # <--- Extract biophysical profile
            
        if activations[i] == 0.0 and acetylcholine[d] > 0.4 and is_rem:
            has_tag = False
            start_ptr = csr_indptr[i]
            end_ptr = csr_indptr[i + 1]
            for ptr in range(start_ptr, end_ptr):
                j = csr_indices[ptr]
                if synaptic_tags[i * num_neurons + j] > 0.1 or synaptic_tags[j * num_neurons + i] > 0.1:
                    has_tag = True
                    break
            
            if has_tag and np.random.rand() < 0.1:
                activations[i] = 1.0

        if stomach[0] > 0.0:
            vesicles[i] = min(max_vesicle_pool, vesicles[i] + vesicle_recovery_rate)

        # CELL-SPECIFIC CALCIUM INFLUX & VESICULAR ZINC
        if b_type == 3:
            if activations[i] > 0.0:
                # Co-release zinc upon spiking; depletes vesicle reserves
                released_zinc = vesicular_zinc[i] * 0.25
                vesicular_zinc[i] -= released_zinc

                # Postsynaptic NMDAR gain is non-competitively clamped by local zinc.
                # Mature GluN2A (nr2a_maturation -> 1.0) is sensitive to zinc clamping,
                # whereas immature abGCs rich in GluN2B remain uninhibited for critical-period learning.
                zn_clamp = 1.0 / (1.0 + (released_zinc * 3.0 * nr2a_maturation))
                calcium[i] += (calcium_spike * 0.40) * zn_clamp
            else:
                # Slow vesicular zinc restocking from metabolic reserves
                vesicular_zinc[i] = min(1.0, vesicular_zinc[i] + 0.01)
        elif activations[i] > 0.0:
            if b_type == 1:
                # Analog Photoreceptors: Low continuous calcium turnover
                calcium[i] += calcium_spike * 0.20
            elif b_type == 2:
                # Starburst Amacrine Cells: Local dendritic Ca2+ influx at synaptic varicosities
                calcium[i] += calcium_spike * 0.40
            else:
                calcium[i] += calcium_spike

        calcium[i] *= calcium_decay 

        # CELL-SPECIFIC TRANSMITTER RELEASE & TRANSMISSION
        if b_type == 2:
            # STARBURST AMACRINE CELL (SAC) DUAL-TRANSMITTER KINETICS
            # Rapid excitatory Acetylcholine (tau approx 5.5 ms -> decay factor approx 0.404)
            # Delayed inhibitory GABA (tau approx 54.2 ms -> decay factor approx 0.912)
            sac_ach[i] *= 0.404
            sac_gaba[i] *= 0.912

            if activations[i] > 0.0:
                potentiation = 1.0 + calcium[i]
                release_attempt = activations[i] * vesicle_depletion_rate * vesicles[i] * potentiation
                actual_release = min(vesicles[i], release_attempt)
                vesicles[i] -= actual_release

                rel_norm = actual_release / max(1e-5, vesicle_depletion_rate)
                sac_ach[i] += rel_norm * 1.2
                sac_gaba[i] += rel_norm * 0.9

            fatigue_penalty = max(0.2, 1.0 - (metabolic_waste[i] / p_toxic_thresh))
            # Biphasic impulse response: fast excitatory ACh (+) minus delayed inhibitory GABA (-)
            signals[i] = (sac_ach[i] - sac_gaba[i]) * fatigue_penalty

        elif activations[i] > 0.0:
            potentiation = 1.0 + calcium[i]
            release_attempt = activations[i] * vesicle_depletion_rate * vesicles[i] * potentiation

            # EAAT5 PRESYNAPTIC CHLORIDE CURRENT SHUNT (Photoreceptors)
            # High-affinity glutamate transporter EAAT5 activates coupled chloride conductance
            # to shunt excessive presynaptic depolarization, preventing saturation
            if b_type == 1:
                g_cl_eaat5 = calcium[i] / (calcium[i] + 0.35)
                shunt_eaat5 = 1.0 / (1.0 + (1.2 * g_cl_eaat5))
                release_attempt *= shunt_eaat5

            actual_release = min(vesicles[i], release_attempt)
            
            fatigue_penalty = max(0.2, 1.0 - (metabolic_waste[i] / p_toxic_thresh))
            signals[i] = (actual_release / max(1e-5, vesicle_depletion_rate)) * node_signs[i] * fatigue_penalty
            vesicles[i] -= actual_release

    # ====================================================================
    # 2.5 THE AMYGDALA CONFLICT (Norepinephrine vs. Serotonin)
    # ====================================================================
    base_threat = max(inputs[idx_amygdala_cea], pain_signal)
    hunger_level = float(activations[idx_hunger_hypothalamus])
    hunger_inhibition = float(hunger_level * hunger_veto_strength)
    effective_threat = max(0.0, base_threat - hunger_inhibition)

    if effective_threat > 0.1:
        for d in range(num_domains):
            ne_multiplier = 1.0 + (norepinephrine[d] * 0.8)
            serotonin_dampener = max(0.2, 1.0 - (serotonin[d] * 0.7))
            perceived_threat = effective_threat * ne_multiplier * serotonin_dampener
        
            if perceived_threat > fear_threshold: 
                if neuro_domains_mask[d]:
                    ambient_gaba[d] = min(10.0, ambient_gaba[d] + 0.5)

        inputs[idx_hunger_hypothalamus] = max(0.0, inputs[idx_hunger_hypothalamus] - 1.0)
        inputs[idx_sated] = max(0.0, inputs[idx_sated] - 1.0)

    noise_multiplier = 1.0 - orexin_level

    # ====================================================================
    # 8.5 THALAMIC GATING (Sensory Disconnect During Sleep)
    # ====================================================================
    if is_asleep:
        inputs[idx_eye_l] = 0.0
        inputs[idx_eye_r] = 0.0
        inputs[idx_pain_l] = 0.0
        inputs[idx_pain_r] = 0.0

# ====================================================================
    # 3. FORWARD PASS (Matrix Multiplication & Spiking Threshold)
    # ====================================================================
    for i in range(num_neurons):
        b_type = node_biophysics_type[i]  # <--- Extract biophysical profile

        # Analog Photoreceptors (b_type == 1) do not have a refractory lockout period
        if b_type != 1 and refractory_timers[i] > 0:
            continue
        if not allowed_node_mask[i] or neuron_health[i] <= 0.0:
            continue

        d = node_to_domain[i]
        
        noise_val = np.random.uniform(-0.2, 0.2) * noise_multiplier        
        
        # Müller Glia Direct Optical Waveguiding: Photon funneling to photoreceptor outer segments
        if b_type == 1:
            signal_in = (inputs[i] * 1.15) + noise_val - inhibition
        else:
            signal_in = inputs[i] + noise_val - inhibition
        
        # --- CSC SPARSE MATH: Find all incoming signals 'j' targeted at 'i' ---
        start_ptr = csc_indptr[i]
        end_ptr = csc_indptr[i + 1]
        for ptr in range(start_ptr, end_ptr):
            j = csc_indices[ptr]
            if allowed_node_mask[j] and neuron_health[j] > 0.0:
                weight_idx = j * num_neurons + i
                w = weights[weight_idx]
                if w != 0.0:  # Tombstone check
                    if node_biophysics_type[j] == 1 and (i % 2 == 1):
                        # mGluR6-TRPM1 SIGN-INVERTING CASCADE (ON-Bipolar Inversion)
                        # Metabotropic mGluR6 deactivation opens TRPM1 non-selective cation channels,
                        # inverting graded hyperpolarization into depolarizing ON drive
                        sig_mglur6 = 1.0 - max(0.0, min(1.0, signals[j]))
                        signal_in += sig_mglur6 * w
                    else:
                        signal_in += signals[j] * w

        # Astrocyte GABA Brake / Depolarizing Growth Switch
        gaba_applied = 0.0
        if calcium[i] > p_gaba_start:
            gaba_needed = (calcium[i] - p_gaba_start) * p_gaba_mult
            gaba_applied = min(astrocyte_gaba[d], gaba_needed)
            astrocyte_gaba[d] -= gaba_applied

        if is_embryonic:
            # NKCC1 > KCC2: GABA acts as a depolarizing trophic growth signal
            signal_in += (gaba_applied * 0.5) + (ambient_gaba[d] * 0.5)
        else:
            # KCC2 Mature: GABA acts as canonical hyperpolarizing inhibition
            signal_in -= gaba_applied
            signal_in -= ambient_gaba[d]
        
        # Basal wear & excitotoxicity
        metabolic_waste[i] += (p_basal_metab * 0.005)
        if calcium[i] > p_apoptosis_calc:
            metabolic_waste[i] += p_excitotox_dmg 

        # ================================================================
        # CELL-SPECIFIC ACTIVATION & THRESHOLD TRANSFER FUNCTIONS
        # ================================================================
        if b_type == 1:
            # --- ANALOG PHOTORECEPTOR / RETINA ---
            # Continuous graded potential output (0.0 to 1.0) without binary spike threshold
            next_activations[i] = max(0.0, min(1.0, signal_in))
            refractory_timers[i] = 0.0

        elif b_type == 2:
            # --- STARBURST AMACRINE CELL (SAC) ---
            # Dual-transmitter interneuron computing directional motion selectivity.
            # Fast threshold response with minimal refractory lockout for motion tracking.
            sac_threshold = (p_act_thresh * 0.85) + neuron_fatigue[i]
            if signal_in > sac_threshold:
                next_activations[i] = 1.0
                refractory_timers[i] = 1.0
                neuron_fatigue[i] = min(0.4, neuron_fatigue[i] + 0.05)
                if not is_asleep:
                    adenosine_pool[d] += 0.03
            else:
                next_activations[i] = 0.0

        elif b_type == 3:
            # --- DENTATE GYRUS GRANULE CELL ---
            # Juvenile/Immature GCs exhibit lower thresholds for critical-period learning
            dg_scale = 1.2 if is_juvenile else (1.0 if is_embryonic else 1.6)
            dg_threshold = (p_act_thresh * dg_scale) + neuron_fatigue[i]
            if signal_in > dg_threshold:
                next_activations[i] = 1.0
                refractory_timers[i] = 2.0 if is_juvenile else 3.0
                neuron_fatigue[i] = min(0.5, neuron_fatigue[i] + 0.08)
                if not is_asleep:
                    adenosine_pool[d] += 0.05
            else:
                next_activations[i] = 0.0

        elif b_type == 4:
            # --- HILAR MOSSY CELL ---
            # Exponential dynamic threshold adapting quickly to input bombardment
            mc_threshold = (p_act_thresh * 1.1) + neuron_fatigue[i]
            if signal_in > mc_threshold:
                next_activations[i] = 1.0
                refractory_timers[i] = 1.0
                neuron_fatigue[i] = min(0.6, neuron_fatigue[i] + 0.12)  # Rapid adaptive fatigue
                if not is_asleep:
                    adenosine_pool[d] += 0.05
            else:
                next_activations[i] = 0.0

        elif b_type == 5:
            # --- CPG BURST OSCILLATOR ---
            # Dynamic bursting threshold with rapid onset and slow recovery
            cpg_thresh = p_act_thresh + (neuron_fatigue[i] * 1.5)
            if signal_in > cpg_thresh:
                next_activations[i] = 1.0
                refractory_timers[i] = 1.0
                neuron_fatigue[i] = min(0.8, neuron_fatigue[i] + 0.20)  # High fatigue accumulation
            else:
                next_activations[i] = 0.0

        else:
            # --- CANONICAL LEAKY INTEGRATE-AND-FIRE (b_type == 0) ---
            if signal_in > (p_act_thresh + neuron_fatigue[i]):
                next_activations[i] = 1.0
                refractory_timers[i] = 2.0 
                neuron_fatigue[i] = min(0.4, neuron_fatigue[i] + 0.05)
                if not is_asleep:
                    adenosine_pool[d] += 0.05
            else:
                next_activations[i] = 0.0
                
    # ====================================================================
    # 4. SYNAPTIC TAGGING & NEO-HEBBIAN CAPTURE (3-FACTOR PLASTICITY)
    # ====================================================================
    for i in range(num_neurons):
        neuron_health[i] = max(0.0, min(1.0, neuron_health[i]))

    # NR2B (slow decay, wide coincidence) -> NR2A (fast decay, high precision)
    base_tag_retention = 0.9999 - (0.0004 * nr2a_maturation)
    effective_lr_mult = 1.5 - (0.5 * nr2a_maturation)

    for i in range(num_neurons):
        if neuron_health[i] <= 0.0 or not allowed_node_mask[i]:
            continue
            
        # --- CSR SPARSE MATH: Find all targets 'j' for source 'i' ---
        start_ptr = csr_indptr[i]
        end_ptr = csr_indptr[i + 1]
        for ptr in range(start_ptr, end_ptr):
            j = csr_indices[ptr]
            if neuron_health[j] <= 0.0 or not allowed_node_mask[j]:
                continue
                
            w_idx = i * num_neurons + j
            d = node_to_domain[j]
            w = weights[w_idx] 
            
            if w != 0.0:
                if node_traces[i] > 0.1 and node_traces[j] > 0.1 and calcium[j] > (p_gaba_start * 0.5):
                    synaptic_tags[w_idx] = min(1.0, synaptic_tags[w_idx] + (0.08 * effective_lr_mult))

                if synaptic_tags[w_idx] > 0.01:
                    effective_lr = (worm_lr * 0.05) * acetylcholine[d] * effective_lr_mult
                    
                    if dopamine[d] > 0.05:
                        ltp = dopamine[d] * synaptic_tags[w_idx] * effective_lr
                        if ltp > 0.0001:
                            if w > 0: w += ltp
                            else: w -= ltp
                                
                    if serotonin[d] > 0.05:
                        ltd = serotonin[d] * synaptic_tags[w_idx] * effective_lr
                        if ltd > 0.0001:
                            if w > 0.0: w = max(0.0, w - ltd)
                            else: w = min(0.0, w + ltd)
                                
                    if is_rem and acetylcholine[d] > 0.5:
                        rem_ltp = acetylcholine[d] * synaptic_tags[w_idx] * (worm_lr * 0.02)
                        if w > 0: w += rem_ltp
                        else: w -= rem_ltp
                        synaptic_tags[w_idx] *= 0.9

                # THE HARROWING: Accelerated embryonic pruning of inactive synapses
                elif is_embryonic and node_traces[i] < 0.02 and node_traces[j] < 0.02:
                    w *= 0.992  # Aggressively strip inactive embryonic connections
                    if abs(w) < 0.005:
                        w = 0.0

                elif frames_lived > 100 and node_traces[i] > 0.1 and node_traces[j] < 0.01:
                    penalty = 0.0005 * dopamine[d]
                    if w > 0.0: w = max(0.0, w - penalty)
                    else: w = min(0.0, w + penalty)
                        
                synaptic_tags[w_idx] *= base_tag_retention
                        
            w *= flat_anatomy_mask[w_idx]
            weights[w_idx] = max(-2.0, min(2.0, w))

    # ====================================================================
    # 5. TROPHIC STARVATION & WIRING ECONOMY
    # ====================================================================
    living_cells = 0.0
    for i in range(num_neurons):
        if neuron_health[i] > 0.0 and allowed_node_mask[i]:
            living_cells += 1.0
            if not protected_nodes_mask[i]:
                if node_traces[i] > 0.02:
                    neuron_health[i] = min(1.0, neuron_health[i] + 0.001)
                else:
                    if frames_lived > 200:
                        neuron_health[i] -= 0.00005
                        if neuron_health[i] <= 0.0:
                            neuron_health[i] = 0.0  
                            node_traces[i] = 0.0
                            # Kill node structurally, keeping it fast for numpy but dead for biology
                            weights[i * num_neurons : (i + 1) * num_neurons] = 0.0
                            weights[i :: num_neurons] = 0.0

    if stomach[0] > 0.0:
        base_drain = p_basal_metab * (living_cells / float(max(1, num_neurons)))
        cognitive_load_multiplier = 1.0 + (orexin_level * 0.5)
        stomach[0] = max(0.0, stomach[0] - (base_drain * cognitive_load_multiplier))

    for d_idx in range(len(domain_offsets) - 1):
        start = domain_offsets[d_idx]
        end = domain_offsets[d_idx + 1]
        domain_demand = 0.0
        
        for idx in range(start, end):
            i = flat_domains[idx]
            domain_demand += node_traces[i]
            
            if frames_lived > 200:
                # --- CSR SPARSE MATH: Evaluate distance tax only on existing outgoing wires ---
                start_ptr = csr_indptr[i]
                end_ptr = csr_indptr[i + 1]
                for ptr in range(start_ptr, end_ptr):
                    j = csr_indices[ptr]
                    w_idx = i * num_neurons + j
                    if weights[w_idx] != 0.0:
                        if neuron_type[i] == 0 and distance_buffer[w_idx] > r_max:
                            weights[w_idx] = 0.0
                        elif neuron_type[i] == 1:
                            wire_length = distance_buffer[w_idx]
                            
                            # Fast multiplication avoiding pow() / ** in compiled Numba
                            wire_len_sq = wire_length * wire_length
                            
                            # Quadratic metabolic drain:
                            # d = 4  -> 1.0 + 0.015 * 16   = 1.24x multiplier
                            # d = 10 -> 1.0 + 0.015 * 100  = 2.50x multiplier
                            # d = 20 -> 1.0 + 0.015 * 400  = 7.00x multiplier
                            # d = 30 -> 1.0 + 0.015 * 900  = 14.50x multiplier
                            # d = 40 -> 1.0 + 0.015 * 1600 = 25.00x multiplier
                            
                            distance_tax = (p_astro_cost * 0.005) * (1.0 + 0.015 * wire_len_sq)
                            stomach[0] = max(0.0, stomach[0] - distance_tax)
                            
                            # Activity requirement scales super-linearly with distance:
                            # Long highways require strong, synchronous co-activation to resist pruning
                            required_demand = 0.02 * (1.0 + 0.005 * wire_len_sq)
                            coactivity = (node_traces[i] + node_traces[j]) / 2.0
                            if coactivity < required_demand:
                                weights[w_idx] *= 0.995
                                if abs(weights[w_idx]) < 0.005:
                                    weights[w_idx] = 0.0 # Tombstone created

        if domain_demand > 0.0:
            energy_cost = domain_demand * (p_astro_cost * 0.05)
            if stomach[0] >= energy_cost:
                stomach[0] -= energy_cost
                heal_amount = decay_rate * p_heal_mult
                for i in range(start, end):
                    n_idx = flat_domains[i]
                    neuron_health[n_idx] = min(1.0, neuron_health[n_idx] + (node_traces[n_idx] / domain_demand) * heal_amount)
                    
                # Adult Neurogenesis
                if neuro_domains_mask[d_idx] and stomach[0] > (max_stomach_val * 0.8) and domain_demand > p_neuro_demand:
                    if np.random.rand() < p_neuro_prob:
                        for i in range(start, end):
                            node_id = flat_domains[i]
                            if neuron_health[node_id] <= 0 and allowed_node_mask[node_id]:
                                neuron_health[node_id] = 1.0
                                for j in range(num_neurons):
                                    out_idx = node_id * num_neurons + j
                                    in_idx = j * num_neurons + node_id
                                    weights[out_idx] = np.random.uniform(-0.5, 0.5) * flat_anatomy_mask[out_idx] * flat_tier_mask[out_idx]
                                    weights[in_idx] = np.random.uniform(-0.5, 0.5) * flat_anatomy_mask[in_idx] * flat_tier_mask[in_idx] 
                                
                                # FIX: Record resurrection regardless of fast_mode so sparse maps rebuild
                                resurrected_nodes[node_id] = True
                                resurrected_domains[node_id] = d_idx
                                break

    # ====================================================================
    # 6. APOPTOSIS, SYNAPTIC RENORMALIZATION & SFA RECOVERY
    # ====================================================================
    for i in range(num_neurons):
        if activations[i] > 0: 
            node_traces[i] = 1.0 
        else: 
            node_traces[i] *= trace_decay 
            
        if stomach[0] <= 0.0:
            neuron_health[i] -= decay_rate

        if metabolic_waste[i] > p_toxic_thresh:
            neuron_health[i] -= decay_rate * 2.0

        # MÜLLER GLIA MODULE: Accelerated retinal glutamate clearance & taurine buffering
        b_type_i = node_biophysics_type[i]
        if b_type_i == 1 or b_type_i == 2:
            # Accelerated GLAST/EAAT1 metabolic waste & glutamate clearance
            metabolic_waste[i] *= 0.65
            # Taurine & Osmolyte buffering: active photoreceptor protection
            if b_type_i == 1 and neuron_health[i] < 1.0:
                neuron_health[i] = min(1.0, neuron_health[i] + 0.005)

        neuron_fatigue[i] = max(0.0, neuron_fatigue[i] - 0.005)

        if is_nrem:
            # --- CSR SPARSE MATH: Downscale only living synapses ---
            start_ptr = csr_indptr[i]
            end_ptr = csr_indptr[i + 1]
            for ptr in range(start_ptr, end_ptr):
                j = csr_indices[ptr]
                w_idx = i * num_neurons + j
                if weights[w_idx] != 0.0: 
                    protection_factor = max(0.0, (node_traces[i] + node_traces[j]) / 2.0)
                    downscale = 0.9999 + (0.0001 * protection_factor) 
                    weights[w_idx] *= downscale

    # ====================================================================
    # 7. METABOLISM & CIRCADIAN RHYTHM (SCN & VLPO Sleep Latch)
    # ====================================================================
    current_light = (inputs[idx_eye_l] + inputs[idx_eye_r]) / 2.0 
    tonic_serotonin = current_light * 0.3
    
    sum_hot, valid_hot = 0.0, 0
    for idx in hot_sensor_indices:
        if 0 <= idx < len(inputs):
            sum_hot += inputs[idx]
            valid_hot += 1
    avg_hot = sum_hot / max(1, valid_hot)

    sum_cold, valid_cold = 0.0, 0
    for idx in cold_sensor_indices:
        if 0 <= idx < len(inputs):
            sum_cold += inputs[idx]
            valid_cold += 1
    avg_cold = sum_cold / max(1, valid_cold)

    if current_light > 0.5:
        target_phase = math.pi / 2.0
        phase_error = (target_phase - circadian_phase[0] + math.pi) % (2.0 * math.pi) - math.pi
        circadian_phase[0] += phase_error * 0.01
        
    scn_signal = max(0.0, math.sin(circadian_phase[0]))
    inputs[idx_scn] = scn_signal

    active_domain_ado = 0.0
    active_domains_count = 0
    for d in range(num_domains):
        start = domain_offsets[d]
        end = domain_offsets[d+1] if d + 1 < len(domain_offsets) else len(flat_domains)
        d_active = False
        for idx in range(start, end):
            if allowed_node_mask[flat_domains[idx]]:
                d_active = True
                break
        if d_active:
            active_domain_ado += adenosine_pool[d]
            active_domains_count += 1
            
    mean_adenosine = active_domain_ado / max(1, active_domains_count)

    if not is_asleep: 
        for d in range(num_domains):
            adenosine_pool[d] += 0.02

        if scn_signal < 0.2:
            melatonin[0] = min(1.0, melatonin[0] + 0.005)
        else:
            melatonin[0] = max(0.0, melatonin[0] - 0.02)
            
        circadian_relief = melatonin[0] * 30.0
        hunger_panic = orexin_level * 50.0
        thermal_modifier = (avg_cold * 100.0) - (avg_hot * 30.0)
        
        dynamic_sleep_thresh = max(20.0, p_sleep_thresh + hunger_panic + thermal_modifier - circadian_relief)
        
        if mean_adenosine > dynamic_sleep_thresh:
            vlpo_state[0] = 1
            is_asleep = True
            is_nrem = True
            is_rem = False

    else: 
        if frames_lived % 200 < 150:
            vlpo_state[0] = 1
            is_nrem = True
            is_rem = False
        else:
            vlpo_state[0] = 2
            is_nrem = False
            is_rem = True
        
        melatonin[0] = max(0.0, melatonin[0] - 0.01)
        
        if frames_lived % 50 == 0:
            for d in range(num_domains):        
                norepinephrine[d] = 0.5 

        if mean_adenosine <= 5.0 or stomach[0] <= 0.0 or orexin_level > 0.95 or avg_cold > 0.7:
            for d in range(num_domains): 
                adenosine_pool[d] = max(0.0, adenosine_pool[d])
                acetylcholine[d] = 0.2
                ambient_gaba[d] = 0.0
            vlpo_state[0] = 0
            is_asleep = False
            is_nrem = False
            is_rem = False

    # ====================================================================
    # 8. CONTINUOUS CHEMICAL PHYSICS (Runs EVERY frame)
    # ====================================================================
    for d in range(num_domains):
        dopamine[d] = max(0.0, dopamine[d] * 0.98)
        norepinephrine[d] = max(0.0, norepinephrine[d] * 0.99)
        
        if serotonin[d] > tonic_serotonin:
            serotonin[d] -= (serotonin[d] - tonic_serotonin) * (1.0 - decay_rate)
        else:
            if not is_asleep:
                deficit = tonic_serotonin - serotonin[d]
                if deficit > 0.0:
                    production = min(deficit, 0.005)
                    serotonin[d] += production
                    stomach[0] = max(0.0, stomach[0] - production * 0.05)

        dopamine[d] = min(5.0, dopamine[d])
        serotonin[d] = min(5.0, serotonin[d])
        norepinephrine[d] = min(1.0, norepinephrine[d])
        
        acetylcholine[d] = max(0.0, acetylcholine[d] * 0.96)
        
        if not is_asleep:
            ach_brake = min(0.9, adenosine_pool[d] / 200.0)
            ach_pump = 0.05 * (1.0 - ach_brake)
            stomach[0] = max(0.0, stomach[0] - (ach_pump * 0.02))
            acetylcholine[d] += ach_pump
            
            if motor_domain_mask[d] and ambient_gaba[d] > 0.1:
                ambient_gaba[d] *= 0.5 
                
        elif is_nrem:
            acetylcholine[d] *= 0.9
            if motor_domain_mask[d]:
                ambient_gaba[d] = max(0.5, ambient_gaba[d])
            serotonin[d] *= 0.98
            
        elif is_rem:
            if motor_domain_mask[d]:
                ambient_gaba[d] = 1.0 
            ach_pump = max(0.0, 0.1 - serotonin[d]) * 1.5
            stomach[0] = max(0.0, stomach[0] - (ach_pump * 0.02))
            acetylcholine[d] += ach_pump
            serotonin[d] = min(5.0, serotonin[d] + acetylcholine[d] * 0.005)

        acetylcholine[d] = min(1.0, acetylcholine[d])


    # ====================================================================
    # 10. GLYMPHATIC METABOLIC CLEARANCE (Pulsed by Slow Waves)
    # ====================================================================
    for d in range(num_domains):
        wash_multiplier = 1.0
        if is_nrem:
            wash_multiplier = min(1.0, 0.95 + (norepinephrine[d] * 0.05))
            adenosine_pool[d] = max(0.0, adenosine_pool[d] - (1.0 + norepinephrine[d] * 2.0))
        
        start = domain_offsets[d]
        end = domain_offsets[d+1] if d + 1 < len(domain_offsets) else len(flat_domains)
        for idx in range(start, end):
            i = flat_domains[idx]
            metabolic_waste[i] *= wash_multiplier 

    # ====================================================================
    # 11. STATE COMMIT & MOTOR ATONIA
    # ====================================================================
    total_activity = 0.0
    for i in range(num_neurons):
        d = node_to_domain[i]
        if not is_asleep:
            activations[i] = next_activations[i]
            total_activity += activations[i]
        else:
            if motor_domain_mask[d]:
                next_activations[i] = 0.0
                activations[i] = 0.0
                signals[i] = 0.0
            else:
                activations[i] = next_activations[i]
                total_activity += activations[i]
        
    if total_activity == 0.0:
        if not is_asleep:
            coma_counter[0] += 1
    else:
        coma_counter[0] = 0

    return bool(coma_counter[0] > p_coma_thresh)
