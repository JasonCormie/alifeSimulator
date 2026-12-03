# core/genetics.py
import numpy as np

# Curriculum tier at which each physiological gene's circuit first becomes active.
# Genes with unlock_tier > target_tier stay locked at physio_start (zero neutral drift);
# genes with unlock_tier == target_tier receive full debut-tier plasticity;
# genes with unlock_tier < target_tier follow phylogenetic freezing (5% rate, 0.2x sigma).
PHYSIO_GENE_UNLOCK_TIER = np.array([
    0,  #  0: Hebbian Learning Rate
    0,  #  1: Dopamine Decay Tax
    1,  #  2: CPG Pacemaker (CPG_PACEMAKER unlocks Tier 1)
    0,  #  3: Basal Metabolism
    0,  #  4: Astrocyte Refill Cost
    0,  #  5: Heal Multiplier
    0,  #  6: Excitotox Damage
    0,  #  7: GABA Start Threshold
    0,  #  8: GABA Action Multiplier
    0,  #  9: Apoptosis Threshold
    0,  # 10: Activation Threshold
    0,  # 11: Global Inhibition (GABA)
    0,  # 12: Gasp Fuel Cost
    0,  # 13: Gasp Action Cost
    1,  # 14: Neurogenesis Prob (CORE1/2 neurogenesis unlocks Tier 1)
    1,  # 15: Neurogenesis Demand (CORE1/2 neurogenesis unlocks Tier 1)
    5,  # 16: GABA Fear Threshold (AMYGDALA_BLA/CEA unlock Tier 5)
    4,  # 17: Hunger Fear Override (HUNGER_HYPOTHALAMUS unlocks Tier 4)
    0,  # 18: Embryonic Stage Duration
    0,  # 19: Juvenile Stage Duration
    0,  # 20: 2-AG Synthesis Rate
    0,  # 21: MAGL Clearance Rate
    4,  # 22: LHb Omission Gain (LHB_LATERAL unlocks Tier 4)
    4,  # 23: RMTg GABA Brake (LHB_LATERAL -> RMTg unlocks Tier 4)
    0,  # 24: 5-HT1A Impulse Gain
    0,  # 25: 5-HT2A Sensory/Plast Gain
    0,  # 26: Serine Shuttle Gain
    0,  # 27: DAAO / GlyT1 Gate
    2,  # 28: Cerebellar Forward Gain (CARD_CB unlocks Tier 2)
    2,  # 29: Climbing Fiber LTD / EAAT4 Gate (CARD_CB unlocks Tier 2)
    0,  # 30: LC Phasic Utility Gain
    0,  # 31: Alpha2A-GIRK Brake
    0,  # 32: OCT3 CORT Sensitivity
    0,  # 33: Cx43 Ser365 Shield
    0,  # 34: iSTDP Target Rate rho_0 (motor/spinal homeostatic E:I active Tier 0)
    0,  # 35: Renshaw Feedback Gain (ipsilateral thruster Renshaw loop active Tier 0)
    0,  # 36: Homeostatic Buildup tau_i (Borbely Process S waking buildup constant active Tier 0)
    0,  # 37: Circadian Process C Amplitude (Daan 5-harmonic alerting amplitude active Tier 0)
], dtype=np.int32)

# =====================================================================
# --- 2. GENETICS (CREATION & MUTATION) ---
# =====================================================================
def generate_dna(blueprint, curriculum, target_tier=0, seed=None):
    """Spawns the Adam/Eve of a new bloodline, strictly enforcing Curriculum limits."""
    rng = np.random.RandomState(seed) if seed is not None else np.random
    # 1. FETAL SYNAPTIC OVERPRODUCTION (Enforcing Dale's Principle)
    brain_matrix = rng.uniform(0.01, 0.25, (blueprint.num_neurons, blueprint.num_neurons))
    
    # 2. ENFORCE DALE'S PRINCIPLE
    # Use the immutable node signs from the blueprint
    node_signs = blueprint.node_signs
            
    # Apply signs to the rows (Source Node -> Dest Node)
    brain_matrix = brain_matrix * node_signs[:, np.newaxis]

    # --- SENSORY & MOTOR SPARK PLUGS ---
    for node_idx in blueprint.sensory_and_cpg_nodes:
        # Re-apply with higher initial spark, strictly excitatory
        brain_matrix[node_idx, :] = rng.uniform(0.1, 0.5, blueprint.num_neurons)
        
    for m_node in blueprint.motor_nodes:  
        # Incoming to motor nodes. Inherits the intrinsic sign of the source node
        magnitudes = rng.uniform(0.1, 0.40, blueprint.num_neurons)
        brain_matrix[:, m_node] = magnitudes * node_signs
        
    # Enforce the Anatomy Stencil (Blood-Brain Barrier)
    anatomy_2d = blueprint.flat_anatomy_mask.reshape((blueprint.num_neurons, blueprint.num_neurons))
    brain_matrix *= anatomy_2d

    # ---> NEW: THE RETINA SHIELD <---
    # Protect the full 8x8 stereoscopic grids from backward connections (hallucinations)
    if hasattr(blueprint, 'idx_eye_l'):
        brain_matrix[:, blueprint.idx_eye_l : blueprint.idx_eye_l + 64] = 0.0
    if hasattr(blueprint, 'idx_eye_r'):
        brain_matrix[:, blueprint.idx_eye_r : blueprint.idx_eye_r + 64] = 0.0

    # ====================================================================
    # ENFORCE SPATIAL WIRING LIMITS (GREY MATTER)
    # Local Interneurons (Type 0) cannot grow axons beyond the R_Max cutoff
    # ====================================================================
    dist_2d = blueprint.distance_buffer.reshape((blueprint.num_neurons, blueprint.num_neurons))
    is_local = (blueprint.neuron_type == 0).reshape(blueprint.num_neurons, 1)
    spatial_invalid = is_local & (dist_2d > blueprint.r_max)
    brain_matrix[spatial_invalid] = 0.0

    # ========================================================
    # 3. THE PHYLOGENETIC SILENCER (BIRTH MASK)
    # ========================================================
    allowed_nodes = curriculum.get_all_unlocked_nodes_up_to(target_tier)
    tier_mask_2d = np.zeros((blueprint.num_neurons, blueprint.num_neurons))
    if len(allowed_nodes) > 0:
        tier_mask_2d[np.ix_(allowed_nodes, allowed_nodes)] = 1.0
            
    brain_matrix *= tier_mask_2d

    # Flatten to 1D DNA and append physiological genome
    dna_synapses = brain_matrix.flatten()
    new_dna = np.concatenate((dna_synapses, blueprint.physio_start))
    
    return new_dna


def randomize_new_tier_nodes(dna, target_tier, blueprint, curriculum, seed=None):
    """Activates new nodes for the next curriculum tier while preserving old DNA."""
    rng = np.random.RandomState(seed) if seed is not None else np.random
    num_synapses = blueprint.num_neurons * blueprint.num_neurons
    synapses_1d = dna[:num_synapses].copy()
    physio_dna = dna[num_synapses:].copy()
    if len(physio_dna) < len(blueprint.physio_start):
        physio_dna = np.concatenate((physio_dna, blueprint.physio_start[len(physio_dna):].copy()))

    brain_matrix = synapses_1d.reshape((blueprint.num_neurons, blueprint.num_neurons))

    # 1. Deduce STRICT delta nodes (never re-randomize existing ancestor circuits)
    all_current = set(curriculum.get_all_unlocked_nodes_up_to(target_tier))
    all_previous = set(curriculum.get_all_unlocked_nodes_up_to(target_tier - 1)) if target_tier > 0 else set()
    new_nodes = sorted(all_current - all_previous)
    old_nodes = sorted(all_previous)

    N = blueprint.num_neurons
    existing_signs = blueprint.node_signs
    dist_2d = blueprint.distance_buffer.reshape((N, N))
    sensory_set = set(blueprint.sensory_and_cpg_nodes)
    old_nodes_mask = np.zeros(N, dtype=bool)
    if old_nodes:
        old_nodes_mask[old_nodes] = True

    # 2. Sparse, distance-guided nascent seeding of ONLY the newly awakened delta nodes.
    #    - Preserves ancestral (old -> old) circuits bit-for-bit.
    #    - Keeps new -> old projections near-zero (0.002-0.010) so newly unlocked laminae
    #      provide evolutionary footholds without hijacking ancestral steering/motors or
    #      triggering Stage 1 embryonic GABA-refill ATP runaway.
    #    - Retains gentle intra-cohort (new -> new) & afferent (old -> new) trophic links so
    #      overcrowded cortical/hippocampal/cerebellar cohorts survive PCDH embryonic culling.
    for node in new_nodes:
        my_sign = existing_signs[node]
        b_type = int(blueprint.node_biophysics_type[node]) if hasattr(blueprint, 'node_biophysics_type') else 0
        # Unmyelinated intra-card axons (photoreceptors b_type 1, cerebellar parallel fibres b_type 10) pay no WM tax
        is_myelinated_wm = (blueprint.neuron_type[node] == 1) and (b_type not in (1, 10))
        d_row = dist_2d[node, :]

        if node in sensory_set:
            if b_type == 1:
                # Retinotopic photoreceptor (3x3 column): ~50% fill at balanced ON/OFF gain
                # avoids dark-current white-out saturation while driving sharp contrast edges.
                p_out = 0.50
                mags = rng.uniform(0.04, 0.14, N)
            else:
                p_out = (0.45 / (1.0 + 0.06 * (d_row * d_row))) if is_myelinated_wm else 0.45
                mags = np.where(old_nodes_mask, rng.uniform(0.002, 0.010, N), rng.uniform(0.05, 0.14, N))
            sprout = rng.rand(N) < p_out
            brain_matrix[node, :] = np.where(sprout, mags * my_sign, 0.0)
        else:
            p_out = (0.35 / (1.0 + 0.08 * (d_row * d_row))) if is_myelinated_wm else 0.35
            mags = np.where(old_nodes_mask, rng.uniform(0.002, 0.010, N), rng.uniform(0.03, 0.10, N))
            sprout = rng.rand(N) < p_out
            brain_matrix[node, :] = np.where(sprout, mags * my_sign, 0.0)

    # Gentle incoming connections from pre-existing ancestral circuits into newly unlocked delta nodes (old -> new)
    if old_nodes and new_nodes:
        for old_n in old_nodes:
            old_sign = existing_signs[old_n]
            old_btype = int(blueprint.node_biophysics_type[old_n]) if hasattr(blueprint, 'node_biophysics_type') else 0
            old_myelinated = (blueprint.neuron_type[old_n] == 1) and (old_btype not in (1, 10))
            d_sub = dist_2d[old_n, new_nodes]
            p_in = (0.35 / (1.0 + 0.08 * (d_sub * d_sub))) if old_myelinated else 0.35
            mags_in = rng.uniform(0.015, 0.05, len(new_nodes))
            sprout_in = rng.rand(len(new_nodes)) < p_in
            brain_matrix[old_n, new_nodes] = np.where(sprout_in, mags_in * old_sign, 0.0)

    # 3. Enforce Anatomy Stencil (Blood-Brain Barrier)
    anatomy_2d = blueprint.flat_anatomy_mask.reshape((blueprint.num_neurons, blueprint.num_neurons))
    brain_matrix *= anatomy_2d

    # 4. Retina Shield
    if hasattr(blueprint, 'idx_eye_l'):
        brain_matrix[:, blueprint.idx_eye_l : blueprint.idx_eye_l + 64] = 0.0
    if hasattr(blueprint, 'idx_eye_r'):
        brain_matrix[:, blueprint.idx_eye_r : blueprint.idx_eye_r + 64] = 0.0

    # 5. Enforce Spatial Wiring Limits (Grey Matter)
    is_local = (blueprint.neuron_type == 0).reshape(blueprint.num_neurons, 1)
    spatial_invalid = is_local & (dist_2d > blueprint.r_max)
    brain_matrix[spatial_invalid] = 0.0

    # 6. Enforce Tier Mask (Phylogenetic Silencer)
    allowed_nodes = list(all_current)
    tier_mask_2d = np.zeros((blueprint.num_neurons, blueprint.num_neurons))
    if len(allowed_nodes) > 0:
        tier_mask_2d[np.ix_(allowed_nodes, allowed_nodes)] = 1.0

    brain_matrix *= tier_mask_2d

    return np.concatenate((brain_matrix.flatten(), physio_dna))


def mutate_dna(dna, blueprint, curriculum, target_tier):
    # 1. SPLIT: Separate Synapses from Physiology
    num_synapses = blueprint.num_neurons * blueprint.num_neurons
    synapses_1d = dna[:num_synapses].copy()
    physio_dna = dna[num_synapses:].copy()
    if len(physio_dna) < len(blueprint.physio_start):
        physio_dna = np.concatenate((physio_dna, blueprint.physio_start[len(physio_dna):].copy()))
    
    # --- PHASE 1: CHAOS (Apply Mutations) ---
    
    # 1. EXTRACT INTRINSIC POLARITY (Dale's Principle)
    signs_1d = np.repeat(blueprint.node_signs, blueprint.num_neurons)

    # ====================================================================
    # 2. PROPORTIONAL PHYLOGENETIC FREEZING
    # ====================================================================
    active_tier = curriculum.get_tier(target_tier)
    plastic_nodes = active_tier.unlocked_nodes

    # Create a boolean mask identifying synapses connected to NEW nodes
    is_new_node_synapse = np.zeros(num_synapses, dtype=bool)
    for node in plastic_nodes:
        is_new_node_synapse[node * blueprint.num_neurons : (node + 1) * blueprint.num_neurons] = True # Outgoing
        is_new_node_synapse[node :: blueprint.num_neurons] = True # Incoming
    
    # Define two separate mutation rates (Critical Period vs. Adult Plasticity)
    mutation_rate = curriculum.get_active_mutation_rate(target_tier)
    legacy_mutation_rate = mutation_rate * 0.05 # Old brain mutates at 5% speed
    
    # Generate random chance arrays for both regions
    new_mask_rolls = np.random.rand(num_synapses) < mutation_rate
    legacy_mask_rolls = np.random.rand(num_synapses) < legacy_mutation_rate
    
    final_mutation_mask = np.where(is_new_node_synapse, new_mask_rolls, legacy_mask_rolls)
    
    # Separate perturbation of active synapses (w != 0) from sparse de-novo synaptogenesis (w == 0)
    # so pruned white-matter axons are not spontaneously resurrected at ~69% Markov equilibrium density.
    was_active = (synapses_1d != 0.0)
    active_mut_mask = final_mutation_mask & was_active
    dormant_mut_mask = final_mutation_mask & (~was_active)

    # Split active perturbations between current-tier synapses and rare prior-tier tweaks
    new_active_mask = active_mut_mask & is_new_node_synapse
    legacy_active_mask = active_mut_mask & (~is_new_node_synapse)

    num_new_active = int(np.sum(new_active_mask))
    if num_new_active > 0:
        synapses_1d[new_active_mask] += np.random.uniform(-0.15, 0.15, num_new_active)

    num_legacy_active = int(np.sum(legacy_active_mask))
    if num_legacy_active > 0:
        # Prior-tier circuits only take reduced-amplitude perturbations (0.2x) when they pass the 5% gate
        synapses_1d[legacy_active_mask] += np.random.uniform(-0.03, 0.03, num_legacy_active)

    # ====================================================================
    # 3. THE HARROWING (Fetal Axonal Retraction - Vectorized)
    # Restrict fetal retraction to current-tier synapses so fine evolved ancestral weights are not wiped
    # ====================================================================
    harrow_mask = (
        new_active_mask &
        (np.abs(synapses_1d) > 0.0) &
        (np.abs(synapses_1d) < 0.08) &
        (np.random.rand(num_synapses) < 0.5)
    )
    synapses_1d[harrow_mask] = 0.0

    # Sparse distance-guided de-novo synaptogenesis on dormant (w == 0) slots
    dormant_indices = np.flatnonzero(dormant_mut_mask)
    if len(dormant_indices) > 0:
        src_nodes = dormant_indices // blueprint.num_neurons
        if hasattr(blueprint, 'node_biophysics_type'):
            is_myelinated_wm = (blueprint.neuron_type[src_nodes] == 1) & (blueprint.node_biophysics_type[src_nodes] != 1) & (blueprint.node_biophysics_type[src_nodes] != 10)
        else:
            is_myelinated_wm = (blueprint.neuron_type[src_nodes] == 1)
        d_dorm = blueprint.distance_buffer[dormant_indices]
        sprout_prob = np.where(is_myelinated_wm, 0.05 / (1.0 + 0.08 * (d_dorm * d_dorm)), 0.06)
        sprout_winners = dormant_indices[np.random.rand(len(dormant_indices)) < sprout_prob]
        if len(sprout_winners) > 0:
            is_new_sprout = is_new_node_synapse[sprout_winners]
            sprout_mag = np.where(
                is_new_sprout,
                np.random.uniform(0.02, 0.09, len(sprout_winners)),
                np.random.uniform(0.004, 0.018, len(sprout_winners))
            )
            synapses_1d[sprout_winners] = sprout_mag * signs_1d[sprout_winners]
    
    # ====================================================================
    # 4. ENFORCE DALE'S PRINCIPLE (The Boundary Wall)
    # ====================================================================
    pos_mask = signs_1d > 0
    neg_mask = signs_1d < 0
    
    synapses_1d[pos_mask] = np.clip(synapses_1d[pos_mask], 0.0, 2.0)
    synapses_1d[neg_mask] = np.clip(synapses_1d[neg_mask], -2.0, 0.0)

    # 5. MUTATE PHYSIOLOGY (Tier-Gated Plasticity & physio_start Homeostatic Anchor)
    # - Future-tier genes (unlock_tier > target_tier): locked at 0% mutation (zero neutral drift)
    # - Debut-tier genes  (unlock_tier == target_tier): full plasticity (2x rate, sigma=0.05)
    # - Prior-tier genes  (unlock_tier < target_tier): phylogenetic freezing (5% rate, sigma=0.01)
    num_physio = len(physio_dna)
    unlock_tiers = np.zeros(num_physio, dtype=np.int32)
    n_mapped = min(num_physio, len(PHYSIO_GENE_UNLOCK_TIER))
    unlock_tiers[:n_mapped] = PHYSIO_GENE_UNLOCK_TIER[:n_mapped]

    is_debut_gene = (unlock_tiers == target_tier)
    is_legacy_gene = (unlock_tiers < target_tier)

    # Decouple physiological gene mutation probability from synaptic mutation_rate:
    # Unlike the direct synaptic matrix (which expands 50x+ across tiers and uses mammalian
    # quarter-power rate scaling to prevent mutational meltdown), physio_dna has a fixed
    # 38-gene length and must keep consistent debut-tier (20%) and legacy-tier (1%) plasticity.
    base_physio_chance = float(getattr(curriculum, 'base_mutation_rate', 0.1)) * 2.0
    gene_chances = np.where(
        is_debut_gene,
        base_physio_chance,
        np.where(is_legacy_gene, base_physio_chance * 0.05, 0.0)
    )
    physio_sigma = np.where(is_debut_gene, 0.05, np.where(is_legacy_gene, 0.01, 0.0))
    pull_strength = np.where(is_debut_gene, 0.05, np.where(is_legacy_gene, 0.01, 0.0))

    physio_mask = np.random.rand(num_physio) < gene_chances
    gene_ranges = blueprint.physio_max[:num_physio] - blueprint.physio_min[:num_physio]
    physio_dna += np.random.normal(0.0, 1.0, num_physio) * physio_sigma * gene_ranges * physio_mask

    # Homeostatic pressure: anchor mutated genes toward biological baseline (physio_start)
    # instead of skewed arithmetic midpoints (physio_min + physio_max) / 2.
    if hasattr(blueprint, 'physio_start') and len(blueprint.physio_start) >= num_physio:
        homeostatic_anchor = blueprint.physio_start[:num_physio]
    else:
        homeostatic_anchor = (blueprint.physio_min[:num_physio] + blueprint.physio_max[:num_physio]) / 2.0
    physio_dna -= (physio_dna - homeostatic_anchor) * pull_strength * physio_mask
    physio_dna = np.clip(physio_dna, blueprint.physio_min[:num_physio], blueprint.physio_max[:num_physio])

    # --- PHASE 2: SANITIZATION (Apply Masks) ---
    brain_matrix = synapses_1d.reshape((blueprint.num_neurons, blueprint.num_neurons))
    
    # A. Enforce Anatomy Stencil
    anatomy_2d = blueprint.flat_anatomy_mask.reshape((blueprint.num_neurons, blueprint.num_neurons))
    brain_matrix *= anatomy_2d

    # ---> NEW: THE RETINA SHIELD <---
    if hasattr(blueprint, 'idx_eye_l'):
        brain_matrix[:, blueprint.idx_eye_l : blueprint.idx_eye_l + 64] = 0.0
    if hasattr(blueprint, 'idx_eye_r'):
        brain_matrix[:, blueprint.idx_eye_r : blueprint.idx_eye_r + 64] = 0.0
    
    # B. Enforce Spatial Wiring Limits (Grey Matter)
    dist_2d = blueprint.distance_buffer.reshape((blueprint.num_neurons, blueprint.num_neurons))
    is_local = (blueprint.neuron_type == 0).reshape(blueprint.num_neurons, 1)
    spatial_invalid = is_local & (dist_2d > blueprint.r_max)
    brain_matrix[spatial_invalid] = 0.0
    
    # C. Enforce Tier Mask (Phylogenetic Silencer)
    allowed_nodes = curriculum.get_all_unlocked_nodes_up_to(target_tier)
    tier_mask_2d = np.zeros((blueprint.num_neurons, blueprint.num_neurons))
    if len(allowed_nodes) > 0:
        tier_mask_2d[np.ix_(allowed_nodes, allowed_nodes)] = 1.0
            
    brain_matrix *= tier_mask_2d
    
    # 6. RECOMBINE AND RETURN
    return np.concatenate((brain_matrix.flatten(), physio_dna))
