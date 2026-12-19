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
def _get_visual_domain_node_sets(blueprint):
    """Returns named visual card & deep collicular node index sets if present in blueprint."""
    nd = getattr(blueprint, 'named_domains', {}) or {}
    return {
        'ret_l': set(nd.get('RETINA_L', ())),
        'ret_r': set(nd.get('RETINA_R', ())),
        'sac_l': set(nd.get('SAC_L', ())),
        'sac_r': set(nd.get('SAC_R', ())),
        'v1_l': set(nd.get('VISUAL_CORTEX_L', ())),
        'v1_r': set(nd.get('VISUAL_CORTEX_R', ())),
        'ssc_l': set(nd.get('SSC_L', ())),
        'ssc_r': set(nd.get('SSC_R', ())),
        'gen3_l': set(nd.get('GEN3_L', ())),
        'gen3_r': set(nd.get('GEN3_R', ())),
    }


def _get_limbic_and_intero_node_sets(blueprint):
    """Returns named limbic, epithalamic, and interoceptive node index sets across v7.3/v10/v11/mock blueprints."""
    nd = getattr(blueprint, 'named_domains', {}) or {}
    N = int(getattr(blueprint, 'num_neurons', 0))

    def _valid(seq):
        return {int(n) for n in seq if 0 <= int(n) < N}

    ssc_l_list = list(nd.get('SSC_L', ()))
    ssc_r_list = list(nd.get('SSC_R', ()))
    msc_l = _valid(ssc_l_list[:32] if len(ssc_l_list) >= 64 else ssc_l_list[: len(ssc_l_list) // 2])
    msc_r = _valid(ssc_r_list[:32] if len(ssc_r_list) >= 64 else ssc_r_list[: len(ssc_r_list) // 2])

    bla_l = _valid([getattr(blueprint, 'idx_amygdala_bla', -1)])
    bla_r = _valid([getattr(blueprint, 'idx_amygdala_bla_r', -1)])
    cea_l = _valid([getattr(blueprint, 'idx_amygdala_cea', -1)])
    cea_r = _valid([getattr(blueprint, 'idx_amygdala_cea_r', -1)])
    amy_l = _valid(nd.get('AMYGDALA_L', ())) | _valid(nd.get('AMYGDALA', ()))
    amy_r = _valid(nd.get('AMYGDALA_R', ()))

    lhb_ipn = (
        _valid([
            getattr(blueprint, 'idx_lhb_lateral', -1),
            getattr(blueprint, 'idx_lhb_medial', -1),
            getattr(blueprint, 'idx_lhb_lateral_r', -1),
            getattr(blueprint, 'idx_lhb_medial_r', -1),
            getattr(blueprint, 'idx_ipn_midline', -1),
        ])
        | _valid(nd.get('HABENULA', ()))
        | _valid(nd.get('HABENULA_L', ()))
        | _valid(nd.get('HABENULA_R', ()))
        | _valid(nd.get('IPN_HUB', ()))
    )

    intero = _valid([
        getattr(blueprint, 'idx_hunger_hypothalamus', -1),
        getattr(blueprint, 'idx_sated', -1),
        getattr(blueprint, 'idx_stomach_cramp', -1),
        getattr(blueprint, 'idx_pain_int', -1),
    ])
    pvn = _valid([getattr(blueprint, 'idx_oxytocin_pvn', -1)])

    smell_bird_l, smell_bird_r = set(), set()
    bird_arr = getattr(blueprint, 'bird_sensor_nodes', ())
    node_hemi = getattr(blueprint, 'node_hemisphere', None)
    labels = blueprint.get_node_labels() if hasattr(blueprint, 'get_node_labels') else {}
    for bn in bird_arr:
        b_i = int(bn)
        if not (0 <= b_i < N):
            continue
        lbl = str(labels.get(b_i, '')).upper()
        if node_hemi is not None and b_i < len(node_hemi) and node_hemi[b_i] != 0:
            if node_hemi[b_i] < 0:
                smell_bird_l.add(b_i)
            else:
                smell_bird_r.add(b_i)
        elif '_R' in lbl:
            smell_bird_r.add(b_i)
        else:
            smell_bird_l.add(b_i)
    for b_attr, tgt in (('idx_smell_bird_l_1', smell_bird_l), ('idx_smell_bird_r_1', smell_bird_r), ('idx_smell_bird_r_2', smell_bird_r)):
        bv = int(getattr(blueprint, b_attr, -1))
        if 0 <= bv < N and bv not in smell_bird_l and bv not in smell_bird_r:
            tgt.add(bv)

    all_limbic = smell_bird_l | smell_bird_r | bla_l | bla_r | cea_l | cea_r | amy_l | amy_r | lhb_ipn | intero | pvn
    return {
        'smell_bird_l': smell_bird_l,
        'smell_bird_r': smell_bird_r,
        'msc_l': msc_l,
        'msc_r': msc_r,
        'bla_l': bla_l,
        'bla_r': bla_r,
        'cea_l': cea_l,
        'cea_r': cea_r,
        'amy_l': amy_l,
        'amy_r': amy_r,
        'lhb_ipn': lhb_ipn,
        'intero': intero,
        'pvn': pvn,
        'all_limbic': all_limbic,
    }


def seed_limbic_predator_tracts(
    brain_matrix,
    blueprint,
    curriculum,
    target_tier,
    rng=None,
    nodes_subset=None,
    only_empty=False,
):
    """
    Innate vertebrate predator-detection developmental scaffold for Tier 5+ organisms:
    Wires SMELL_BIRD/mSC -> BLA -> CeA (+ local AMYGDALA_L/R interneurons) while leaving
    downstream behavioral motor/GEN3 wiring strictly to evolution and plasticity.
    Preserves Dale's Principle, BBB anatomy stencil, spatial limits, and tier mask.
    If `nodes_subset` is provided, only modifies pairs touching `nodes_subset` (0% ancestral shift).
    """
    if rng is None:
        rng = np.random
    lsets = _get_limbic_and_intero_node_sets(blueprint)
    if not (lsets['bla_l'] or lsets['bla_r']) or not (lsets['cea_l'] or lsets['cea_r']):
        return brain_matrix

    N = blueprint.num_neurons
    allowed_set = set(curriculum.get_all_unlocked_nodes_up_to(target_tier))
    subset_set = set(nodes_subset) if nodes_subset is not None else None
    signs = blueprint.node_signs
    anatomy_2d = blueprint.flat_anatomy_mask.reshape((N, N))
    dist_2d = blueprint.distance_buffer.reshape((N, N))

    # Ipsilateral innate predator odor (sub-threshold prime) & looming (driver) pathways -> BLA -> CeA -> AMYGDALA
    side_specs = [
        (lsets['smell_bird_l'], lsets['bla_l'], 1.00, 0.08, 0.14),
        (lsets['smell_bird_r'], lsets['bla_r'], 1.00, 0.08, 0.14),
        (lsets['msc_l'], lsets['bla_l'], 0.35, 0.20, 0.30),
        (lsets['msc_r'], lsets['bla_r'], 0.35, 0.20, 0.30),
        (lsets['bla_l'], lsets['cea_l'], 1.00, 0.24, 0.34),
        (lsets['bla_r'], lsets['cea_r'], 1.00, 0.24, 0.34),
        (lsets['bla_l'], lsets['amy_l'] - lsets['bla_l'] - lsets['cea_l'], 0.45, 0.07, 0.14),
        (lsets['bla_r'], lsets['amy_r'] - lsets['bla_r'] - lsets['cea_r'], 0.45, 0.07, 0.14),
        (lsets['amy_l'] - lsets['bla_l'] - lsets['cea_l'], lsets['cea_l'], 0.45, 0.07, 0.14),
        (lsets['amy_r'] - lsets['bla_r'] - lsets['cea_r'], lsets['cea_r'], 0.45, 0.07, 0.14),
    ]
    # Unpaired v10 fallback: SMELL_BIRD_R -> BLA_L when BLA_R does not exist
    if not lsets['bla_r'] and lsets['smell_bird_r']:
        side_specs.append((lsets['smell_bird_r'], lsets['bla_l'], 1.00, 0.08, 0.14))
    if not lsets['bla_r'] and lsets['msc_r']:
        side_specs.append((lsets['msc_r'], lsets['bla_l'], 0.35, 0.20, 0.30))

    for src_set, dst_set, p_conn, w_min, w_max in side_specs:
        srcs = sorted(s for s in src_set if s in allowed_set)
        dsts = sorted(d for d in dst_set if d in allowed_set)
        if not srcs or not dsts:
            continue
        for s in srcs:
            my_sign = signs[s]
            if my_sign == 0.0:
                continue
            for d in dsts:
                if s == d or anatomy_2d[s, d] <= 0.0:
                    continue
                if blueprint.neuron_type[s] == 0 and dist_2d[s, d] > blueprint.r_max:
                    continue
                if subset_set is not None and (s not in subset_set and d not in subset_set):
                    continue
                if only_empty and brain_matrix[s, d] != 0.0:
                    continue
                if rng.rand() < p_conn:
                    brain_matrix[s, d] = rng.uniform(w_min, w_max) * my_sign

    return brain_matrix


def seed_visual_topographic_tracts(brain_matrix, blueprint, curriculum, target_tier, rng=None, nodes_subset=None):
    """
    Ephrin/Wnt genetically guided retinotopic developmental pre-wiring for CARD_VIS.
    Uses 3D retinotopic (y, z) grid coordinates to establish localized feedforward columns
    (RETINA -> SAC/SSC, SAC -> V1/SSC, V1 -> SSC) and linear-distance tectofugal footholds
    (SSC -> GEN3_ipsi/contra following the anatomy mask's mSC/lSC polarity).
    Strictly preserves Dale's Principle, anatomy stencil, spatial limits, and tier masks.
    Only modifies outgoing synapses from visual nodes present in `nodes_subset` (if given).
    """
    if rng is None:
        rng = np.random
    _rand = rng.random if hasattr(rng, 'random') and not hasattr(rng, 'rand') else rng.rand
    _randint = rng.integers if hasattr(rng, 'integers') else rng.randint
    vsets = _get_visual_domain_node_sets(blueprint)
    card_vis_nodes = (
        vsets['ret_l'] | vsets['ret_r'] | vsets['sac_l'] | vsets['sac_r']
        | vsets['v1_l'] | vsets['v1_r'] | vsets['ssc_l'] | vsets['ssc_r']
    )
    if not card_vis_nodes:
        return brain_matrix

    allowed_set = set(curriculum.get_all_unlocked_nodes_up_to(target_tier))
    target_sources = card_vis_nodes & allowed_set
    if nodes_subset is not None:
        target_sources &= set(nodes_subset)
    if not target_sources:
        return brain_matrix

    N = blueprint.num_neurons
    coords = getattr(blueprint, 'node_coords_3d', None)
    if coords is None or len(coords) < N:
        return brain_matrix

    signs = blueprint.node_signs
    dist_2d = blueprint.distance_buffer.reshape((N, N))
    anatomy_2d = blueprint.flat_anatomy_mask.reshape((N, N))
    gen3_all = (vsets['gen3_l'] | vsets['gen3_r']) & allowed_set

    # Map each visual node to its (hemisphere_tag, layer_role)
    layer_groups = [
        ('L', 'RET', vsets['ret_l']), ('R', 'RET', vsets['ret_r']),
        ('L', 'SAC', vsets['sac_l']), ('R', 'SAC', vsets['sac_r']),
        ('L', 'V1',  vsets['v1_l']),  ('R', 'V1',  vsets['v1_r']),
        ('L', 'SSC', vsets['ssc_l']), ('R', 'SSC', vsets['ssc_r']),
    ]
    node_meta = {}
    for hemi, role, nset in layer_groups:
        for n in nset:
            node_meta[n] = (hemi, role)

    for src in sorted(target_sources):
        hemi, role = node_meta[src]
        my_sign = signs[src]
        y_s = float(coords[src, 1])
        z_s = float(coords[src, 2])

        # Clear prior random seeding for this visual source before applying topographic guidance
        brain_matrix[src, :] = 0.0

        # Identify same-hemisphere visual targets & allowed GEN3 targets
        same_sac = (vsets['sac_l'] if hemi == 'L' else vsets['sac_r']) & allowed_set
        same_v1  = (vsets['v1_l']  if hemi == 'L' else vsets['v1_r'])  & allowed_set
        same_ssc = (vsets['ssc_l'] if hemi == 'L' else vsets['ssc_r']) & allowed_set

        # Candidate target specifications: (dst_set, mode, p_base, sigma_or_decay, w_min, w_max)
        specs = []
        if role == 'RET':
            # Keep nascent photoreceptor weights <= 0.14 & ~50% sparse fill to prevent dark-current saturation
            specs.append((same_sac, 'topo', 0.75, 2.5, 0.06, 0.138))
            specs.append((same_ssc, 'topo', 0.75, 2.5, 0.06, 0.138))
        elif role == 'SAC':
            specs.append((same_v1,  'topo', 0.88, 4.5, 0.12, 0.24))
            specs.append((same_ssc, 'topo', 0.35, 3.5, 0.04, 0.10))
            specs.append((same_sac, 'topo', 0.70, 3.5, 0.05, 0.12))
            specs.append((gen3_all, 'tract', 0.18, 0.04, 0.015, 0.045))
        elif role == 'V1':
            specs.append((same_ssc, 'topo', 0.88, 4.5, 0.12, 0.24))
            specs.append((same_v1,  'topo', 0.75, 3.5, 0.06, 0.14))
            specs.append((gen3_all, 'tract', 0.22, 0.04, 0.020, 0.055))
        elif role == 'SSC':
            specs.append((gen3_all, 'tract', 0.45, 0.03, 0.040, 0.090))
            specs.append((same_v1,  'topo', 0.55, 4.0, 0.05, 0.12))
            specs.append((same_ssc, 'topo', 0.70, 3.5, 0.06, 0.14))

        for dst_set, mode, p_base, param, w_min, w_max in specs:
            if not dst_set:
                continue
            dst_arr = np.array(sorted(dst_set), dtype=np.int32)
            # Restrict strictly to anatomy-allowed destinations
            valid = anatomy_2d[src, dst_arr] > 0.0
            if not np.any(valid):
                continue
            dst_arr = dst_arr[valid]

            if mode == 'topo':
                dy = coords[dst_arr, 1] - y_s
                dz = coords[dst_arr, 2] - z_s
                dr2 = (dy * dy) + (dz * dz)
                probs = p_base * np.exp(-dr2 / param)
                # Center-weighted magnitudes so column core fires cleanly while surround stays gentle
                core_scale = np.where(dr2 <= 1.5, 1.0, 0.55)
                mags = rng.uniform(w_min, w_max, len(dst_arr)) * core_scale
            else:
                # Dedicated myelinated projection tract (linear distance scaling, not d^2)
                d_vals = dist_2d[src, dst_arr]
                probs = p_base / (1.0 + param * d_vals)
                mags = rng.uniform(w_min, w_max, len(dst_arr))

            hits = rng.rand(len(dst_arr)) < probs
            brain_matrix[src, dst_arr] = np.where(hits, mags * my_sign, 0.0)

    return brain_matrix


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

    # Apply Ephrin/Wnt topographic pre-wiring if visual card is unlocked at this tier
    seed_visual_topographic_tracts(brain_matrix, blueprint, curriculum, target_tier, rng=rng)
    # Apply innate predator-detection limbic scaffold (SMELL_BIRD/mSC -> BLA -> CeA) when unlocked
    seed_limbic_predator_tracts(brain_matrix, blueprint, curriculum, target_tier, rng=rng)
    brain_matrix *= anatomy_2d
    if hasattr(blueprint, 'idx_eye_l'):
        brain_matrix[:, blueprint.idx_eye_l : blueprint.idx_eye_l + 64] = 0.0
    if hasattr(blueprint, 'idx_eye_r'):
        brain_matrix[:, blueprint.idx_eye_r : blueprint.idx_eye_r + 64] = 0.0
    brain_matrix[spatial_invalid] = 0.0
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

    # 2b. Apply Ephrin/Wnt topographic guidance for any newly awakened CARD_VIS visual layers
    seed_visual_topographic_tracts(
        brain_matrix, blueprint, curriculum, target_tier, rng=rng, nodes_subset=new_nodes
    )
    # 2c. Apply innate predator-detection limbic scaffold for newly awakened Tier 5+ hubs
    seed_limbic_predator_tracts(
        brain_matrix, blueprint, curriculum, target_tier, rng=rng, nodes_subset=new_nodes
    )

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


# Multi-scale biological mutation profiles:
#   - micro:     fine-tuning point mutations (~3-6 visual synapses) to polish delicate circuits
#   - standard:  calibrated baseline evolutionary step
#   - macro:     broader structural rewiring + elevated GEN3/Motherboard interface co-adaptation
#   - wasteland: radioactive mutator-niche rate/sprouting burst for stepping-stone discovery
MUTATION_SCALE_PROFILES = {
    "micro": {
        "rate_mult": 0.20,
        "legacy_rate_mult": 0.25,
        "new_amp": 0.04,
        "legacy_amp": 0.01,
        "harrow_prob": 0.15,
        "sprout_mult": 0.25,
        "physio_mult": 0.50,
    },
    "standard": {
        "rate_mult": 1.00,
        "legacy_rate_mult": 1.00,
        "new_amp": 0.15,
        "legacy_amp": 0.03,
        "harrow_prob": 0.50,
        "sprout_mult": 1.00,
        "physio_mult": 1.00,
    },
    "macro": {
        "rate_mult": 1.80,
        "legacy_rate_mult": 2.00,
        "new_amp": 0.22,
        "legacy_amp": 0.06,
        "harrow_prob": 0.55,
        "sprout_mult": 2.00,
        "physio_mult": 1.50,
    },
    "wasteland": {
        "rate_mult": 3.00,
        "legacy_rate_mult": 3.00,
        "new_amp": 0.28,
        "legacy_amp": 0.08,
        "harrow_prob": 0.60,
        "sprout_mult": 3.00,
        "physio_mult": 2.00,
    },
}


def mutate_dna(dna, blueprint, curriculum, target_tier, scale="standard"):
    prof = MUTATION_SCALE_PROFILES.get(scale, MUTATION_SCALE_PROFILES["standard"])
    rate_mult = prof["rate_mult"]
    legacy_rate_mult = prof["legacy_rate_mult"]
    new_amp = prof["new_amp"]
    legacy_amp = prof["legacy_amp"]
    harrow_prob = prof["harrow_prob"]
    sprout_mult = prof["sprout_mult"]
    physio_mult = prof["physio_mult"]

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
    base_rate = curriculum.get_active_mutation_rate(target_tier)
    mutation_rate = min(0.95, base_rate * rate_mult)
    legacy_mutation_rate = min(0.50, base_rate * 0.05 * legacy_rate_mult) # Old brain mutates at 5% speed (scaled)
    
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
        synapses_1d[new_active_mask] += np.random.uniform(-new_amp, new_amp, num_new_active)
        # Cajal Wiring-Economy decay: counteracts Dale's 0.0 boundary reflection bias on
        # mutated current-tier plastic synapses (stronger pressure on long white-matter tracts).
        new_act_dist = blueprint.distance_buffer[new_active_mask]
        cajal_decay = np.where(new_act_dist > blueprint.r_max, 0.980, 0.988)
        synapses_1d[new_active_mask] *= cajal_decay

    num_legacy_active = int(np.sum(legacy_active_mask))
    if num_legacy_active > 0:
        # Prior-tier circuits only take reduced-amplitude perturbations when they pass the legacy gate
        synapses_1d[legacy_active_mask] += np.random.uniform(-legacy_amp, legacy_amp, num_legacy_active)

    # ====================================================================
    # 3. THE HARROWING (Fetal Axonal Retraction - Vectorized)
    # Restrict fetal retraction to current-tier synapses so fine evolved ancestral weights are not wiped
    # ====================================================================
    lsets = _get_limbic_and_intero_node_sets(blueprint)
    limbic_node_mask = np.zeros(blueprint.num_neurons, dtype=bool)
    if lsets['all_limbic']:
        limbic_node_mask[list(lsets['all_limbic'])] = True
    touches_limbic = (limbic_node_mask[:, None] | limbic_node_mask[None, :]).ravel()

    harrow_cutoff = np.where(touches_limbic, 0.03, 0.045)
    harrow_mask = (
        new_active_mask &
        (np.abs(synapses_1d) > 0.0) &
        (np.abs(synapses_1d) < harrow_cutoff) &
        (np.random.rand(num_synapses) < harrow_prob)
    )
    synapses_1d[harrow_mask] = 0.0

    # Sparse distance-guided de-novo synaptogenesis on dormant (w == 0) slots
    dormant_indices = np.flatnonzero(dormant_mut_mask)
    if len(dormant_indices) > 0:
        src_nodes = dormant_indices // blueprint.num_neurons
        dst_nodes = dormant_indices % blueprint.num_neurons
        if hasattr(blueprint, 'node_biophysics_type'):
            src_btype = blueprint.node_biophysics_type[src_nodes]
            dst_btype = blueprint.node_biophysics_type[dst_nodes]
            is_myelinated_wm = (blueprint.neuron_type[src_nodes] == 1) & (src_btype != 1) & (src_btype != 10)
            # Dedicated myelinated visual/collicular fascicles (SSC -> GEN3, CARD_VIS -> GEN3)
            # and conserved limbic/olfactory/epithalamic projection tracts scale linearly with tract length
            # rather than suffering quadratic d^2 bus suppression.
            is_vis_src = (src_btype == 6)
            if hasattr(blueprint, 'visual_domains_mask') and hasattr(blueprint, 'astrocyte_domains'):
                vis_dom_mask = blueprint.visual_domains_mask
                node_in_vis = np.zeros(blueprint.num_neurons, dtype=bool)
                for d_i, d_nodes in enumerate(blueprint.astrocyte_domains):
                    if d_i < len(vis_dom_mask) and vis_dom_mask[d_i]:
                        node_in_vis[d_nodes] = True
                is_vis_src = is_vis_src | (node_in_vis[src_nodes] & (dst_btype == 7))
            is_visual_fascicle = is_myelinated_wm & is_vis_src
        else:
            is_myelinated_wm = (blueprint.neuron_type[src_nodes] == 1)
            is_visual_fascicle = np.zeros(len(dormant_indices), dtype=bool)
        is_limbic_fascicle = is_myelinated_wm & (limbic_node_mask[src_nodes] | limbic_node_mask[dst_nodes])
        is_fascicle = is_visual_fascicle | is_limbic_fascicle
        d_dorm = blueprint.distance_buffer[dormant_indices]
        sprout_prob = np.minimum(
            0.95,
            sprout_mult * np.where(
                is_fascicle,
                0.05 / (1.0 + 0.08 * d_dorm),
                np.where(is_myelinated_wm, 0.05 / (1.0 + 0.08 * (d_dorm * d_dorm)), 0.06)
            )
        )
        sprout_winners = dormant_indices[np.random.rand(len(dormant_indices)) < sprout_prob]
        if len(sprout_winners) > 0:
            is_new_sprout = is_new_node_synapse[sprout_winners]
            sprout_mag = np.where(
                is_new_sprout,
                np.random.uniform(0.035, 0.095, len(sprout_winners)),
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
    base_physio_chance = min(0.95, float(getattr(curriculum, 'base_mutation_rate', 0.1)) * 2.0 * physio_mult)
    gene_chances = np.where(
        is_debut_gene,
        base_physio_chance,
        np.where(is_legacy_gene, min(0.50, base_physio_chance * 0.05), 0.0)
    )
    physio_sigma = np.where(is_debut_gene, 0.05 * min(1.8, physio_mult), np.where(is_legacy_gene, 0.01 * min(1.8, physio_mult), 0.0))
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


def crossover_dna(dna_a, dna_b, blueprint, curriculum, target_tier, mode="domain_block", polygenic_blend=0.10, rng=None):
    """
    Biologically grounded sexual recombination between two parental genomes (dna_a, dna_b):
      - mode="domain_block": Regional developmental linkage-block recombination across all
        astrocyte domains (75% retained intact from primary parent A with zero blend to avoid
        global Euclidean contraction / 25% coherent domain swaps from mate B with mild
        `polygenic_blend` only on shared active synapses inside swapped domains).
        Unlocked physiological genes undergo asymmetric Mendelian assortment
        (70% A / 25% B / 5% midpoint) while future-tier genes remain strictly locked.
      - mode="wasteland_graft": Targeted rescue grafting 1-3 plastic current-tier domains
        from wasteland mate `dna_b` onto healthy core parent `dna_a`, masking strictly to
        `active_tier.unlocked_nodes` rows so ancestral Tier 0..(tier-1) weights stay intact.
    Strictly enforces Dale's Principle, anatomy stencil, Retina Shield, r_max, and tier masks.
    """
    if rng is None:
        rng = np.random
    _rand = rng.random if hasattr(rng, 'random') and not hasattr(rng, 'rand') else rng.rand
    _randint = rng.integers if hasattr(rng, 'integers') else rng.randint

    N = blueprint.num_neurons
    num_synapses = N * N
    mat_a = dna_a[:num_synapses].reshape((N, N))
    mat_b = dna_b[:num_synapses].reshape((N, N))
    child_mat = mat_a.copy()

    physio_a = dna_a[num_synapses:].copy()
    physio_b = dna_b[num_synapses:].copy()
    target_p_len = max(len(physio_a), len(physio_b), len(blueprint.physio_start))
    if len(physio_a) < target_p_len:
        physio_a = np.concatenate((physio_a, blueprint.physio_start[len(physio_a):target_p_len].copy()))
    if len(physio_b) < target_p_len:
        physio_b = np.concatenate((physio_b, blueprint.physio_start[len(physio_b):target_p_len].copy()))
    physio_child = physio_a.copy()

    beta = max(0.0, min(0.5, float(polygenic_blend)))
    domains = getattr(blueprint, 'astrocyte_domains', []) or []
    active_tier = curriculum.get_tier(target_tier)
    plastic_set = set(active_tier.unlocked_nodes)

    if mode == "wasteland_graft":
        # Candidate domains containing at least one plastic current-tier neuron
        plastic_domains = [
            d_nodes for d_nodes in domains
            if any(int(n) in plastic_set for n in d_nodes)
        ]
        if not plastic_domains:
            plastic_domains = [d_nodes for d_nodes in domains if len(d_nodes) > 0]
        if plastic_domains:
            k_graft = min(len(plastic_domains), int(_randint(1, 4)))
            chosen_idx = rng.choice(len(plastic_domains), size=k_graft, replace=False)
            for idx_d in chosen_idx:
                # Strictly mask grafted rows to plastic current-tier neurons so ancestral
                # Tier 0..(target_tier - 1) rows inside mixed domains remain bit-for-bit intact.
                rows = [
                    int(n) for n in plastic_domains[int(idx_d)]
                    if int(n) in plastic_set and 0 <= int(n) < N
                ]
                if not rows:
                    continue
                sub_a = mat_a[rows, :]
                sub_b = mat_b[rows, :]
                # Adopt wasteland plastic-neuron sprouting topology; blend shared active synapses mildly
                both_active = (sub_a != 0.0) & (sub_b != 0.0)
                grafted = sub_b.copy()
                if beta > 0.0 and np.any(both_active):
                    grafted[both_active] = ((1.0 - beta) * sub_b[both_active]) + (beta * sub_a[both_active])
                child_mat[rows, :] = grafted
    else:
        # Domain-block regional recombination across every astrocyte domain:
        # Retain ~75% of domains 100% intact from Parent A (zero contraction), swapping ~25% from Mate B.
        for d_nodes in domains:
            rows = [int(n) for n in d_nodes if 0 <= int(n) < N]
            if not rows:
                continue
            use_b_primary = (_rand() < 0.25)
            sub_a = mat_a[rows, :]
            if not use_b_primary:
                child_mat[rows, :] = sub_a.copy()
                continue
            sub_b = mat_b[rows, :]
            block = sub_b.copy()
            if beta > 0.0:
                both_active = (sub_b != 0.0) & (sub_a != 0.0)
                if np.any(both_active):
                    block[both_active] = ((1.0 - beta) * sub_b[both_active]) + (beta * sub_a[both_active])
            child_mat[rows, :] = block

    # Physiological genome recombination (strictly on unlocked genes: unlock_tier <= target_tier)
    num_physio = len(physio_child)
    unlock_tiers = np.zeros(num_physio, dtype=np.int32)
    n_mapped = min(num_physio, len(PHYSIO_GENE_UNLOCK_TIER))
    unlock_tiers[:n_mapped] = PHYSIO_GENE_UNLOCK_TIER[:n_mapped]

    for g in range(num_physio):
        if unlock_tiers[g] <= target_tier:
            r = _rand()
            if mode == "wasteland_graft":
                # Conservative 20% foreign locus import on wasteland grafts
                if r < 0.12:
                    physio_child[g] = physio_b[g]
                elif r < 0.20:
                    physio_child[g] = 0.5 * (physio_a[g] + physio_b[g])
            else:
                # Asymmetric Mendelian locus assortment: 70% A, 25% B, 5% additive midpoint
                if r < 0.70:
                    physio_child[g] = physio_a[g]
                elif r < 0.95:
                    physio_child[g] = physio_b[g]
                else:
                    physio_child[g] = 0.5 * (physio_a[g] + physio_b[g])
        elif hasattr(blueprint, 'physio_start') and g < len(blueprint.physio_start):
            physio_child[g] = blueprint.physio_start[g]

    physio_child = np.clip(physio_child, blueprint.physio_min[:num_physio], blueprint.physio_max[:num_physio])

    # Enforce Dale's Principle, Anatomy Stencil, Retina Shield, Grey Matter r_max, and Tier Mask
    signs_2d = blueprint.node_signs.reshape((N, 1))
    pos_rows = (signs_2d > 0.0)
    neg_rows = (signs_2d < 0.0)
    child_mat = np.where(pos_rows, np.clip(child_mat, 0.0, 2.0), np.where(neg_rows, np.clip(child_mat, -2.0, 0.0), 0.0))

    anatomy_2d = blueprint.flat_anatomy_mask.reshape((N, N))
    child_mat *= anatomy_2d

    if hasattr(blueprint, 'idx_eye_l'):
        child_mat[:, blueprint.idx_eye_l : blueprint.idx_eye_l + 64] = 0.0
    if hasattr(blueprint, 'idx_eye_r'):
        child_mat[:, blueprint.idx_eye_r : blueprint.idx_eye_r + 64] = 0.0

    dist_2d = blueprint.distance_buffer.reshape((N, N))
    is_local = (blueprint.neuron_type == 0).reshape((N, 1))
    child_mat[is_local & (dist_2d > blueprint.r_max)] = 0.0

    allowed_nodes = curriculum.get_all_unlocked_nodes_up_to(target_tier)
    tier_mask_2d = np.zeros((N, N), dtype=np.float64)
    if len(allowed_nodes) > 0:
        tier_mask_2d[np.ix_(allowed_nodes, allowed_nodes)] = 1.0
    child_mat *= tier_mask_2d

    return np.concatenate((child_mat.flatten(), physio_child))
