import numpy as np
import math
from numba import njit


@njit(fastmath=True, nogil=True, cache=True)
def init_p_struct_pnn(
    weights, node_biophysics_type, num_neurons, p_struct,
    csr_indices=None, csr_indptr=None, purkinje_nodes=None
):
    """Initializes PNN/gephyrin structural scaffold (0.35) on adult Purkinje -> DCN synapses."""
    p_struct.fill(np.float32(0.0))
    if purkinje_nodes is not None and csr_indices is not None and csr_indptr is not None:
        for pk in range(len(purkinje_nodes)):
            i = purkinje_nodes[pk]
            row_off = i * num_neurons
            st = csr_indptr[i]
            en = csr_indptr[i + 1]
            for ptr in range(st, en):
                j = csr_indices[ptr]
                if node_biophysics_type[j] == 12 and weights[row_off + j] != 0.0:
                    p_struct[row_off + j] = np.float32(0.35)
        return
    for i in range(num_neurons):
        if node_biophysics_type[i] != 11:
            continue
        row_off = i * num_neurons
        for j in range(num_neurons):
            if node_biophysics_type[j] == 12 and weights[row_off + j] != 0.0:
                p_struct[row_off + j] = np.float32(0.35)


@njit(fastmath=True, nogil=True, cache=True)
def _physio_rand(rng_state):
    """Advances the brain-internal PRNG stream (rng_state[1] if 2-stream, else rng_state[0]) and returns [0.0, 1.0)."""
    idx = 1 if len(rng_state) >= 2 else 0
    s = rng_state[idx]
    if s == np.uint64(0):
        s = np.uint64(0x9E3779B97F4A7C15)
    s ^= s >> np.uint64(12)
    s ^= s << np.uint64(25)
    s ^= s >> np.uint64(27)
    rng_state[idx] = s
    val = (s * np.uint64(2685821657736338717)) >> np.uint64(11)
    return float(val) * (1.0 / 9007199254740992.0)


@njit(fastmath=True, nogil=True, cache=True)
def _physio_uniform(rng_state, low, high):
    """Deterministic uniform draw in [low, high) using per-environment uint64[1] state."""
    return low + (_physio_rand(rng_state) * (high - low))

@njit(fastmath=True, nogil=True, cache=True)
def compile_sparse_matrices_numba(weights, num_neurons, csr_indices, csr_indptr, csc_indices, csc_indptr):
    """
    NUMBA-NATIVE SPARSE COMPILER (Single-Pass Row-Major + In-Place CSR->CSC Transpose):
    Eliminates the 10.9 MB column-major weights scan while keeping GIL dropped
    and producing bit-identical CSR and CSC arrays.
    """
    for j in range(num_neurons + 1):
        csc_indptr[j] = 0

    # 1. Build CSR (Outgoing Connections) in contiguous row-major order & count column degrees
    csr_ptr = 0
    for i in range(num_neurons):
        csr_indptr[i] = csr_ptr
        row_off = i * num_neurons
        for j in range(num_neurons):
            if weights[row_off + j] != 0.0:
                csr_indices[csr_ptr] = j
                csr_ptr += 1
                csc_indptr[j + 1] += 1
    csr_indptr[num_neurons] = csr_ptr

    # 2. Prefix sum to get column start offsets in CSC
    for j in range(1, num_neurons + 1):
        csc_indptr[j] += csc_indptr[j - 1]

    # 3. Scatter CSR entries (~1% density, L1-resident) into CSC in ascending source-row order
    for i in range(num_neurons):
        s_ptr = csr_indptr[i]
        e_ptr = csr_indptr[i + 1]
        for p in range(s_ptr, e_ptr):
            j = csr_indices[p]
            dst = csc_indptr[j]
            csc_indices[dst] = i
            csc_indptr[j] = dst + 1

    # 4. Restore exact csc_indptr offsets by shifting right by 1
    for j in range(num_neurons, 0, -1):
        csc_indptr[j] = csc_indptr[j - 1]
    csc_indptr[0] = 0

@njit(fastmath=True, nogil=True, cache=True)
def apply_pcdh_culling(
    num_neurons,
    weights,
    neuron_health,
    distance_buffer,
    protected_nodes_mask,
    node_biophysics_type,
    r_crowd=3.5,
    crowd_capacity=6,
    survival_coeff=0.08,
    phylogenetic_mask=None,
    flat_anatomy_mask=None,
    pcdh_nbr_indices=None,
    pcdh_nbr_indptr=None,
    pcdh_r_crowd=3.5
):
    """
    STAGE 1: EMBRYONIC PCDH-GAMMA HOMOPHILIC CULLING
    Population-autonomous, density-dependent programmed cell death.
    Evaluates local spatial crowding against homophilic synaptic connectivity.
    Neurons in overcrowded clusters lacking sufficient homophilic matching
    contacts fail to maintain AKT survival signals, triggering Bax-mediated
    apoptosis and synaptic severance prior to behavioral evaluation.

    When flat_anatomy_mask is provided, mature phylogenetic/protected neighbors
    contribute reduced steric crowding pressure (0.25x vs 1.0x for active cohort
    peers) and domains whose anatomy forbids local homophilic synapses derive
    survival support from legal pathway innervation.

    Phylogenetic Memory Protection:
    Neurons inherited from prior curriculum tiers (or designated via phylogenetic_mask)
    are mature, functional circuits that already survived ancestral selection.
    They are exempt from Bax apoptosis triggered by newly unlocked embryonic clusters,
    preserving established ancestral topologies while allowing new delta nodes to
    undergo competitive pruning.
    """
    culled_count = 0
    use_sparse_nbr = (
        pcdh_nbr_indices is not None
        and pcdh_nbr_indptr is not None
        and abs(r_crowd - pcdh_r_crowd) < 1e-9
    )

    for i in range(num_neurons):
        # Never cull protected nodes (sensory, motor, limbic), phylogenetic ancestors, or already dead nodes
        if protected_nodes_mask[i] or neuron_health[i] <= 0.0:
            continue
        if phylogenetic_mask is not None and phylogenetic_mask[i]:
            continue

        b_type_i = node_biophysics_type[i]
        local_density = 0.0
        homophilic_strength = 0.0
        legal_trophic_strength = 0.0
        has_legal_homophilic = False
        row_off_i = i * num_neurons

        if use_sparse_nbr:
            st_p = pcdh_nbr_indptr[i]
            en_p = pcdh_nbr_indptr[i + 1]
            for ptr_p in range(st_p, en_p):
                j = pcdh_nbr_indices[ptr_p]
                if neuron_health[j] <= 0.0:
                    continue
                w_idx = row_off_i + j
                rev_idx = j * num_neurons + i
                w_pair = abs(weights[w_idx]) + abs(weights[rev_idx])
                if flat_anatomy_mask is not None and not has_legal_homophilic:
                    if flat_anatomy_mask[w_idx] > 0.0 or flat_anatomy_mask[rev_idx] > 0.0:
                        has_legal_homophilic = True
                is_established = bool(protected_nodes_mask[j])
                if phylogenetic_mask is not None:
                    if phylogenetic_mask[j]:
                        is_established = True
                if flat_anatomy_mask is not None and is_established:
                    local_density += 0.25
                else:
                    local_density += 1.0
                homophilic_strength += w_pair
        else:
            for j in range(num_neurons):
                if i == j or neuron_health[j] <= 0.0:
                    continue
                w_idx = row_off_i + j
                rev_idx = j * num_neurons + i
                dist = distance_buffer[w_idx]
                w_pair = abs(weights[w_idx]) + abs(weights[rev_idx])

                if flat_anatomy_mask is not None:
                    if flat_anatomy_mask[w_idx] > 0.0 or flat_anatomy_mask[rev_idx] > 0.0:
                        legal_trophic_strength += w_pair
                        if dist <= r_crowd and node_biophysics_type[j] == b_type_i:
                            has_legal_homophilic = True

                # Detect living homophilic neighbors within local spatial radius
                if dist <= r_crowd and node_biophysics_type[j] == b_type_i:
                    is_established = bool(protected_nodes_mask[j])
                    if phylogenetic_mask is not None:
                        if phylogenetic_mask[j]:
                            is_established = True
                    if flat_anatomy_mask is not None and is_established:
                        local_density += 0.25
                    else:
                        local_density += 1.0
                    homophilic_strength += w_pair

        # Density-dependent competition threshold
        # Overcrowding forces competition for survival innervation
        if local_density > crowd_capacity:
            excess_crowd = local_density - crowd_capacity
            required_signal = excess_crowd * survival_coeff
            survival_signal = homophilic_strength
            if flat_anatomy_mask is not None and not has_legal_homophilic:
                if use_sparse_nbr:
                    for j in range(num_neurons):
                        if i == j or neuron_health[j] <= 0.0:
                            continue
                        w_idx = row_off_i + j
                        rev_idx = j * num_neurons + i
                        if flat_anatomy_mask[w_idx] > 0.0 or flat_anatomy_mask[rev_idx] > 0.0:
                            legal_trophic_strength += abs(weights[w_idx]) + abs(weights[rev_idx])
                survival_signal = legal_trophic_strength

            # Insufficient survival innervation -> Bax activation -> Apoptosis
            if survival_signal < required_signal:
                neuron_health[i] = 0.0
                culled_count += 1

                # Sever all incoming and outgoing synapses structurally
                for j in range(num_neurons):
                    weights[row_off_i + j] = 0.0
                    weights[j * num_neurons + i] = 0.0

    return culled_count

@njit(fastmath=True, nogil=True, cache=True)
def apply_the_harrowing(
    num_neurons,
    weights,
    synaptic_tags,
    node_traces,
    protected_nodes_mask,
    eligibility_threshold=0.05,
    min_coordination=0.04,
    phylogenetic_mask=None,
    deferred_mask=None,
    only_deferred=False,
    cd47_threshold=0.15
):
    """
    STAGE 1 & HETEROCHRONOUS STAGE 2: THE HARROWING (ASTROCYTE SYNAPTIC PRUNING AUDIT)
    Systematic astrocyte eligibility audit applied during Stage 1 (p_emb) and, for
    post-hatching experience-dependent limbic/cerebellar domains, deferred until
    Stage 2 maturation (p_emb + p_juv).
    - Preserves phylogenetic ancestor circuits inherited from prior tiers.
    - Preserves hardwired reflex arcs between protected nodes.
    - Preserves mature consolidated pathways carrying CD47 'don't-eat-me' ligands
      (|w| >= cd47_threshold when phylogenetic_mask is active).
    - Preserves synapses with demonstrated coordination (synaptic_tags >= eligibility_threshold
      or synchronous pre-post co-activation node_traces >= min_coordination).
    - Culls exuberant, uncoordinated embryonic/juvenile synaptogenesis.
    Returns: (pruned_count, surviving_count)
    """
    pruned_count = 0
    surviving_count = 0

    has_activity = False
    for k in range(num_neurons):
        if node_traces[k] > 0.001:
            has_activity = True
            break
    if not has_activity:
        for k in range(num_neurons * num_neurons):
            if synaptic_tags[k] > 0.001:
                has_activity = True
                break

    for i in range(num_neurons):
        for j in range(num_neurons):
            w_idx = i * num_neurons + j
            w = weights[w_idx]
            if w == 0.0:
                continue

            # Autapses are strictly pruned
            if i == j:
                weights[w_idx] = 0.0
                pruned_count += 1
                continue

            # Heterochronous Critical-Period Filter:
            # Stage 1 (only_deferred=False) defers limbic/cerebellar synapses until Stage 2 (p_emb + p_juv).
            # Stage 2 (only_deferred=True) audits ONLY those deferred domains after post-hatching experience.
            if deferred_mask is not None:
                touches_deferred = deferred_mask[i] or deferred_mask[j]
                if (not only_deferred) and touches_deferred:
                    surviving_count += 1
                    continue
                if only_deferred and (not touches_deferred):
                    surviving_count += 1
                    continue

            # 1. Phylogenetic Protection: Preserved inherited circuits from earlier tiers
            is_ancestral = False
            if phylogenetic_mask is not None:
                is_ancestral = phylogenetic_mask[i] and phylogenetic_mask[j]

            # 2. Hardwired Circuit Protection: Direct pathways between protected spark plugs (e.g. reflex arcs)
            is_reflex = protected_nodes_mask[i] and protected_nodes_mask[j]
            is_protected = is_ancestral or is_reflex

            if has_activity:
                # Dynamic Astrocyte Eligibility Audit:
                # Synapses survive if protected (ancestral or sensory/motor endpoint), possessing CD47 maturity
                # consolidation (|w| >= cd47_threshold on Tier >= 1), astrocyte eligibility tags, or co-activation.
                is_endpoint_protected = is_protected or (
                    phylogenetic_mask is not None and (protected_nodes_mask[i] or protected_nodes_mask[j])
                )
                is_cd47_mature = (phylogenetic_mask is not None) and (cd47_threshold > 0.0) and (abs(w) >= cd47_threshold)
                is_coordinated = (synaptic_tags[w_idx] >= eligibility_threshold) or \
                                 (node_traces[i] >= min_coordination and node_traces[j] >= min_coordination)

                if not is_endpoint_protected and not is_cd47_mature and not is_coordinated:
                    weights[w_idx] = 0.0
                    pruned_count += 1
                else:
                    surviving_count += 1
            else:
                # Static / Structural Audit Mode (pre-simulation or static benchmark):
                # Astrocytes cull weak embryonic overproduction (|w| < 0.22) lacking protected status.
                if not is_protected and abs(w) < 0.22:
                    weights[w_idx] = 0.0
                    pruned_count += 1
                else:
                    surviving_count += 1

    return pruned_count, surviving_count

@njit(fastmath=True, nogil=True, cache=True)
def syncytium_step(
    num_domains, syncytium_adjacency, 
    dopamine, serotonin, norepinephrine, acetylcholine, 
    adenosine_pool, stomach, max_stomach_val, vlpo_state, 
    ticks_to_simulate,
    domain_calcium=None, p_seiz_thresh=1.5,
    domain_potassium=None, domain_lactate=None, domain_ip3=None,
    domain_d_serine=None,
    cx43_state=None,
    syncytium_weights=None,
    domain_activity=None,
    domain_hemisphere=None,
    domain_active_mask=None,
    syncytium_edges=None
):
    """
    SECONDARY ROUTER: Handles slow biochemical diffusion across:
    1. Extracellular Volume Transmission (diffuse monoamines: DA, 5-HT, NE, ACh).
    2. Astrocyte Gap Junction Connexin 43/30 Syncytium (K+ spatial buffering via Kir4.1, 
       lactate shuttling via ANLS, IP3 second messengers, adenosine, and D-serine),
       modulated by biphasic PKA Ser365 opening vs PKC/C-Src Ser368/Tyr247 firedoor closure.
    Decoupled from the high-speed SNN electrical loop to allow asynchronous batch processing.
    """
    has_cx43 = (cx43_state is not None)
    has_sync_w = (syncytium_weights is not None)
    in_usws_asym = (len(vlpo_state) >= 5 and vlpo_state[0] == 0 and (vlpo_state[3] != vlpo_state[4]))
    use_edge_list = (syncytium_edges is not None)
    n_edges = len(syncytium_edges) if use_edge_list else 0
    for _ in range(ticks_to_simulate):
        base_P = 0.15 if vlpo_state[0] > 0 else 0.05
        if stomach[0] < (max_stomach_val * 0.1):
            base_P = 0.0

        # ====================================================================
        # 1. EXTRACELLULAR VOLUME TRANSMISSION (Monoamines: DA, 5-HT, NE, ACh)
        # Diffuses across adjacent extracellular space independently of glial gap junction fire doors.
        # ====================================================================
        vol_P = 0.02 if vlpo_state[0] > 0 else 0.01
        if use_edge_list:
            for e_idx in range(n_edges):
                d1 = syncytium_edges[e_idx, 0]
                d2 = syncytium_edges[e_idx, 1]
                diff_da = (dopamine[d1] - dopamine[d2]) * vol_P
                dopamine[d1] -= diff_da
                dopamine[d2] += diff_da

                diff_se = (serotonin[d1] - serotonin[d2]) * vol_P
                serotonin[d1] -= diff_se
                serotonin[d2] += diff_se

                diff_ne = (norepinephrine[d1] - norepinephrine[d2]) * vol_P
                norepinephrine[d1] -= diff_ne
                norepinephrine[d2] += diff_ne

                if not (in_usws_asym and domain_hemisphere is not None and (domain_hemisphere[d1] * domain_hemisphere[d2] == -1)):
                    diff_ach = (acetylcholine[d1] - acetylcholine[d2]) * vol_P
                    acetylcholine[d1] -= diff_ach
                    acetylcholine[d2] += diff_ach
        else:
            for d1 in range(num_domains):
                for d2 in range(d1 + 1, num_domains):
                    if syncytium_adjacency[d1, d2] == 1:
                        diff_da = (dopamine[d1] - dopamine[d2]) * vol_P
                        dopamine[d1] -= diff_da
                        dopamine[d2] += diff_da
                        
                        diff_se = (serotonin[d1] - serotonin[d2]) * vol_P
                        serotonin[d1] -= diff_se
                        serotonin[d2] += diff_se
                        
                        diff_ne = (norepinephrine[d1] - norepinephrine[d2]) * vol_P
                        norepinephrine[d1] -= diff_ne
                        norepinephrine[d2] += diff_ne
                        
                        # Preserve lateralized cortical ACh during Unihemispheric Slow-Wave Sleep (USWS)
                        if not (in_usws_asym and domain_hemisphere is not None and (domain_hemisphere[d1] * domain_hemisphere[d2] == -1)):
                            diff_ach = (acetylcholine[d1] - acetylcholine[d2]) * vol_P
                            acetylcholine[d1] -= diff_ach
                            acetylcholine[d2] += diff_ach

        # ====================================================================
        # 2. ASTROCYTE GAP JUNCTION SYNCYTIUM (Connexin 43/30 Channels)
        # ====================================================================
        if base_P > 0.0:
            if use_edge_list:
                for e_idx in range(n_edges):
                    d1 = syncytium_edges[e_idx, 0]
                    d2 = syncytium_edges[e_idx, 1]
                    if domain_calcium is not None:
                        if domain_calcium[d1] > p_seiz_thresh or domain_calcium[d2] > p_seiz_thresh:
                            continue

                    eff_P = base_P
                    if has_sync_w:
                        w_edge = syncytium_weights[d1, d2]
                        if w_edge <= 0.05:
                            continue
                        eff_P *= w_edge
                    if has_cx43 and cx43_state.shape[0] >= num_domains and cx43_state.shape[1] >= 3:
                        g_d1 = max(0.0, min(1.0, cx43_state[d1, 0] * (1.0 - 0.85 * cx43_state[d1, 1]) * (1.0 - 0.85 * cx43_state[d1, 2])))
                        g_d2 = max(0.0, min(1.0, cx43_state[d2, 0] * (1.0 - 0.85 * cx43_state[d2, 1]) * (1.0 - 0.85 * cx43_state[d2, 2])))
                        g_edge = min(g_d1, g_d2)
                        if g_edge <= 0.10:
                            continue
                        eff_P = eff_P * min(1.25, 0.30 + (0.95 * g_edge))

                    if domain_potassium is not None:
                        diff_k = (domain_potassium[d1] - domain_potassium[d2]) * eff_P
                        domain_potassium[d1] -= diff_k
                        domain_potassium[d2] += diff_k

                    if domain_lactate is not None:
                        diff_lac = (domain_lactate[d1] - domain_lactate[d2]) * eff_P
                        domain_lactate[d1] -= diff_lac
                        domain_lactate[d2] += diff_lac

                    if domain_ip3 is not None:
                        diff_ip3 = (domain_ip3[d1] - domain_ip3[d2]) * eff_P
                        domain_ip3[d1] -= diff_ip3
                        domain_ip3[d2] += diff_ip3

                    if domain_active_mask is None or (domain_active_mask[d1] and domain_active_mask[d2]):
                        ado_P = eff_P
                        if in_usws_asym and domain_hemisphere is not None and (domain_hemisphere[d1] * domain_hemisphere[d2] == -1):
                            ado_P *= 0.10
                        diff_ado = (adenosine_pool[d1] - adenosine_pool[d2]) * ado_P
                        adenosine_pool[d1] -= diff_ado
                        adenosine_pool[d2] += diff_ado

                    if domain_d_serine is not None:
                        diff_dser = (domain_d_serine[d1] - domain_d_serine[d2]) * (eff_P * 0.60)
                        domain_d_serine[d1] -= diff_dser
                        domain_d_serine[d2] += diff_dser
            else:
                for d1 in range(num_domains):
                    for d2 in range(d1 + 1, num_domains):
                        if syncytium_adjacency[d1, d2] == 1:
                            is_calcium_toxic = False
                            if domain_calcium is not None:
                                if domain_calcium[d1] > p_seiz_thresh or domain_calcium[d2] > p_seiz_thresh:
                                    is_calcium_toxic = True

                            if is_calcium_toxic:
                                continue

                            eff_P = base_P
                            if has_sync_w:
                                w_edge = syncytium_weights[d1, d2]
                                if w_edge <= 0.05:
                                    continue
                                eff_P *= w_edge
                            if has_cx43 and cx43_state.shape[0] >= num_domains and cx43_state.shape[1] >= 3:
                                g_d1 = max(0.0, min(1.0, cx43_state[d1, 0] * (1.0 - 0.85 * cx43_state[d1, 1]) * (1.0 - 0.85 * cx43_state[d1, 2])))
                                g_d2 = max(0.0, min(1.0, cx43_state[d2, 0] * (1.0 - 0.85 * cx43_state[d2, 1]) * (1.0 - 0.85 * cx43_state[d2, 2])))
                                g_edge = min(g_d1, g_d2)
                                if g_edge <= 0.10:
                                    continue
                                eff_P = eff_P * min(1.25, 0.30 + (0.95 * g_edge))

                            if domain_potassium is not None:
                                diff_k = (domain_potassium[d1] - domain_potassium[d2]) * eff_P
                                domain_potassium[d1] -= diff_k
                                domain_potassium[d2] += diff_k
                            
                            if domain_lactate is not None:
                                diff_lac = (domain_lactate[d1] - domain_lactate[d2]) * eff_P
                                domain_lactate[d1] -= diff_lac
                                domain_lactate[d2] += diff_lac
                            
                            if domain_ip3 is not None:
                                diff_ip3 = (domain_ip3[d1] - domain_ip3[d2]) * eff_P
                                domain_ip3[d1] -= diff_ip3
                                domain_ip3[d2] += diff_ip3
                            
                            if domain_active_mask is None or (domain_active_mask[d1] and domain_active_mask[d2]):
                                ado_P = eff_P
                                if in_usws_asym and domain_hemisphere is not None and (domain_hemisphere[d1] * domain_hemisphere[d2] == -1):
                                    ado_P *= 0.10
                                diff_ado = (adenosine_pool[d1] - adenosine_pool[d2]) * ado_P
                                adenosine_pool[d1] -= diff_ado
                                adenosine_pool[d2] += diff_ado

                            if domain_d_serine is not None:
                                diff_dser = (domain_d_serine[d1] - domain_d_serine[d2]) * (eff_P * 0.60)
                                domain_d_serine[d1] -= diff_dser
                                domain_d_serine[d2] += diff_dser

    # ====================================================================
    # 3. EXPERIENCE-DEPENDENT ASTROCYTE NETWORK PLASTICITY (Cooper et al., Nature 2026)
    # ====================================================================
    if has_sync_w and domain_activity is not None:
        if use_edge_list:
            for e_idx in range(n_edges):
                d1 = syncytium_edges[e_idx, 0]
                d2 = syncytium_edges[e_idx, 1]
                a1 = domain_activity[d1]
                a2 = domain_activity[d2]
                w_cur = syncytium_weights[d1, d2]
                if a1 > 0.03 and a2 > 0.03:
                    w_new = min(1.20, w_cur + 0.004)
                elif a1 < 0.005 or a2 < 0.005:
                    w_new = max(0.15, w_cur - 0.002)
                else:
                    w_new = w_cur
                syncytium_weights[d1, d2] = w_new
                syncytium_weights[d2, d1] = w_new
        else:
            for d1 in range(num_domains):
                for d2 in range(d1 + 1, num_domains):
                    if syncytium_adjacency[d1, d2] == 1:
                        a1 = domain_activity[d1]
                        a2 = domain_activity[d2]
                        w_cur = syncytium_weights[d1, d2]
                        if a1 > 0.03 and a2 > 0.03:
                            w_new = min(1.20, w_cur + 0.004)
                        elif a1 < 0.005 or a2 < 0.005:
                            w_new = max(0.15, w_cur - 0.002)
                        else:
                            w_new = w_cur
                        syncytium_weights[d1, d2] = w_new
                        syncytium_weights[d2, d1] = w_new

@njit(inline='never', fastmath=True, nogil=True, cache=True)
def _compute_ecb_dsi_dse(c_2ag, has_ecb, is_spinal_d, is_motor, ip3_d, a1_val):
    """Region-calibrated CB1R DSI/DSE (30% spinal + astroglial A1R DSE vs 85% hippocampal CCK+)."""
    dsi_mod = 1.0
    dse_mod = 1.0
    if has_ecb and c_2ag > 0.0:
        if is_spinal_d:
            dsi_mod = max(0.70, 1.0 - (0.30 * c_2ag))
            if is_motor:
                ip3_loc = ip3_d + (0.45 * c_2ag)
                a1_dse = min(0.35, 0.35 * (ip3_loc / (ip3_loc + 0.30)) * (0.55 + (0.45 * a1_val)))
                dse_mod = max(0.65, 1.0 - a1_dse)
            else:
                dse_mod = max(0.70, 1.0 - (0.30 * c_2ag))
        else:
            dsi_mod = max(0.15, 1.0 - (0.85 * c_2ag))
            dse_mod = max(0.70, 1.0 - (0.30 * c_2ag))
    elif is_motor and ip3_d > 0.01:
        a1_dse = min(0.35, 0.35 * (ip3_d / (ip3_d + 0.30)) * (0.55 + (0.45 * a1_val)))
        dse_mod = max(0.65, 1.0 - a1_dse)
    return dsi_mod, dse_mod


@njit(inline='never', fastmath=True, nogil=True, cache=True)
def _inhibitory_istdp_step(
    w, syn_tag, x_pre, y_post, ca_post, eff_da_i, ecb_post, no_post,
    is_motor_j, is_spinal_j, is_embryonic, is_asleep, is_rem, is_abgc_conn,
    p_istdp_rho0, worm_lr, eff_lr_mult_d, ach_d, eff_2a_j, tag_ret_d
):
    """Vogels/Froemke symmetric homeostatic iSTDP + divergent DA/2-AG/NO/5-HT neuromodulation."""
    rho_0 = p_istdp_rho0 if is_motor_j else (0.72 * p_istdp_rho0)
    eta_i = (worm_lr * 0.12) * eff_lr_mult_d * (0.35 if is_embryonic else 1.0)

    if x_pre > 0.05 and not is_asleep:
        if y_post > rho_0:
            ca_gate_i = ca_post / (ca_post + 0.35)
            if eff_da_i <= 0.35:
                da_istdp = 1.0 + (0.60 * eff_da_i)
            elif eff_da_i <= 0.50:
                da_istdp = 1.21 - (1.40 * (eff_da_i - 0.35))
            else:
                da_istdp = max(0.15, 1.0 - (1.20 * (eff_da_i - 0.50)))
            dw_iltp = eta_i * x_pre * (y_post - rho_0) * ca_gate_i * da_istdp
            if dw_iltp > 1e-7:
                if w > 0.0:
                    w += dw_iltp
                else:
                    w -= dw_iltp
                syn_tag = min(1.0, syn_tag + (0.05 * eff_lr_mult_d * x_pre * (y_post - rho_0)))
        else:
            dw_iltd = eta_i * x_pre * (rho_0 - y_post)
            if dw_iltd > 1e-7:
                if w > 0.0:
                    w = max(0.005, w - dw_iltd)
                else:
                    w = min(-0.005, w + dw_iltd)

        if ecb_post > 0.15:
            cb1_i_scale = 0.35 if is_spinal_j else 1.0
            dw_ecb_i = 0.0
            if eff_da_i > 0.50:
                dw_ecb_i = 0.25 * eta_i * cb1_i_scale * ecb_post * x_pre * min(1.5, eff_da_i - 0.50)
            elif (not is_spinal_j) and syn_tag > 0.01 and eff_da_i < 0.20:
                dw_ecb_i = 0.20 * eta_i * ecb_post * x_pre * (1.0 - (eff_da_i * 5.0))
            if dw_ecb_i > 1e-7:
                if w > 0.0:
                    w = max(0.005, w - dw_ecb_i)
                else:
                    w = min(-0.005, w + dw_ecb_i)

        if no_post > 0.15:
            snitro_ceil = max(0.0, 1.0 - (abs(w) / 1.40))
            dw_no_i = 0.35 * eta_i * no_post * x_pre * snitro_ceil
            if dw_no_i > 1e-7:
                if w > 0.0:
                    w += dw_no_i
                else:
                    w -= dw_no_i

    if is_rem and ach_d > 0.5 and syn_tag > 0.01:
        rem_iltp = ach_d * syn_tag * (worm_lr * 0.015)
        if w > 0.0:
            w += rem_iltp
        else:
            w -= rem_iltp
        syn_tag *= 0.9

    if (not is_spinal_j) and eff_2a_j > 0.25 and abs(w) > 0.70 and eff_da_i < 0.20 and not is_asleep and not is_abgc_conn:
        rebus_i = (abs(w) - 0.70) * (0.004 * eff_2a_j)
        if w > 0.0:
            w = max(0.70, w - rebus_i)
        else:
            w = min(-0.70, w + rebus_i)

    syn_tag *= tag_ret_d
    return w, syn_tag


@njit(inline='never', fastmath=True, nogil=True, cache=True)
def _dg_sparse_shunt_step(
    num_neurons, num_domains, node_biophysics_type, allowed_node_mask, neuron_health,
    node_to_domain, flat_domains, domain_offsets, is_dg_domain,
    dg_excess, dg_refr_pending, next_activations, refractory_timers,
    neuron_fatigue, adenosine_pool, ambient_gaba, is_asleep, dom_active_n, tau_i_scale,
    dg_living_dom, dg_supra_dom, dg_rmax_dom, v_pv_dom
):
    """Section 3.5: Domain-local PV+ basket shunting for sparse Dentate Gyrus coding (zero-alloc)."""
    dg_living_dom.fill(0)
    dg_supra_dom.fill(0)
    dg_rmax_dom.fill(0.0)
    v_pv_dom.fill(0.0)

    n_off = len(domain_offsets)
    n_fd = len(flat_domains)
    for d_idx in range(num_domains):
        if not is_dg_domain[d_idx]:
            continue
        d_start = domain_offsets[d_idx]
        d_end = domain_offsets[d_idx + 1] if (d_idx + 1) < n_off else n_fd
        n_liv = 0
        n_sup = 0
        rmax_d = 0.0
        for k in range(d_start, d_end):
            i = flat_domains[k]
            if 0 <= i < num_neurons and node_biophysics_type[i] == 3 and allowed_node_mask[i] and neuron_health[i] > 0.0:
                n_liv += 1
                ex_i = dg_excess[i]
                if ex_i > 0.0:
                    n_sup += 1
                    if ex_i > rmax_d:
                        rmax_d = ex_i
        dg_living_dom[d_idx] = n_liv
        dg_supra_dom[d_idx] = n_sup
        dg_rmax_dom[d_idx] = rmax_d

        if n_liv <= 0 or n_sup <= 0:
            continue

        pv_rheobase = max(2, int(n_liv * 0.095))
        if pv_rheobase > n_liv:
            pv_rheobase = n_liv

        v_thr = 0.0
        if n_sup > pv_rheobase:
            v_low = 0.0
            v_high = rmax_d
            for _ in range(32):
                v_mid = 0.5 * (v_low + v_high)
                active_local = 0
                for k in range(d_start, d_end):
                    i = flat_domains[k]
                    if 0 <= i < num_neurons and node_biophysics_type[i] == 3 and dg_excess[i] > v_mid:
                        active_local += 1
                if active_local > pv_rheobase:
                    v_low = v_mid
                else:
                    v_high = v_mid
            v_thr = v_high
            v_pv_dom[d_idx] = v_thr

        inv_dn = 1.0 / float(max(1, dom_active_n[d_idx]))
        for k in range(d_start, d_end):
            i = flat_domains[k]
            if 0 <= i < num_neurons and node_biophysics_type[i] == 3 and dg_excess[i] > v_thr and dg_excess[i] > 0.0:
                next_activations[i] = 1.0
                refractory_timers[i] = dg_refr_pending[i]
                neuron_fatigue[i] = min(0.6, neuron_fatigue[i] + 0.10)
                if not is_asleep:
                    sat_dg = max(0.15, 1.0 - (adenosine_pool[d_idx] / 120.0))
                    adenosine_pool[d_idx] += 0.085 * inv_dn * tau_i_scale * sat_dg
                    ambient_gaba[d_idx] = min(10.0, ambient_gaba[d_idx] + 0.08)


@njit(inline='never', fastmath=True, nogil=True, cache=True)
def _hipp_pfc_fast_substep(
    num_neurons, node_biophysics_type, allowed_node_mask, neuron_health,
    node_signs, csc_indices, csc_indptr, weights, signals,
    ampa_g, gaba_pv_g, v_fast, m_m4, f_ca3_div, lpgi_freeze_active,
    is_zone3_crisis, p_wm_glun2b_gain, cog_state, norepinephrine,
    node_to_domain, hipp_pfc_nodes=None
):
    """
    4x sub-stepped (dt_sub = 4.167 ms) exact-exponential micro-integrator for
    CARD_COG_DG (PoS_HD, MEC_GRID, CA3, CA1, SUBICULUM) and CARD_PFC_BG (MPFC, MD_THALAMUS).
    Uses pre-allocated 1D scratch arrays (zero heap allocations).
    """
    alpha_ampa = 0.3529
    alpha_gaba = 0.5940
    alpha_vm = 0.6592
    ca3_m4_gate = max(0.25, 1.0 - (0.70 * m_m4))
    has_cog = (cog_state is not None and cog_state.shape[0] >= 6)
    n_iter = len(hipp_pfc_nodes) if hipp_pfc_nodes is not None else num_neurons

    for k_hp in range(n_iter):
        i = hipp_pfc_nodes[k_hp] if hipp_pfc_nodes is not None else k_hp
        bt = node_biophysics_type[i]
        if bt < 14 or bt > 20:
            continue
        if not allowed_node_mask[i] or neuron_health[i] <= 0.0:
            ampa_g[i] = 0.0
            gaba_pv_g[i] = 0.0
            v_fast[i] = 0.0
            continue
        d_i = node_to_domain[i]
        g_exc_in = 0.0
        g_inh_in = 0.0
        s_ptr = csc_indptr[i]
        e_ptr = csc_indptr[i + 1]
        for ptr in range(s_ptr, e_ptr):
            j = csc_indices[ptr]
            if not allowed_node_mask[j] or neuron_health[j] <= 0.0:
                continue
            sig_j = signals[j]
            if sig_j == 0.0:
                continue
            w = weights[j * num_neurons + i]
            if w == 0.0:
                continue
            bt_j = node_biophysics_type[j]
            val = sig_j * w
            if node_signs[j] > 0.0:
                if bt == 16 and bt_j == 16:
                    val *= ca3_m4_gate * f_ca3_div
                elif bt == 17 and bt_j == 16:
                    val *= ca3_m4_gate
                elif bt == 20 and lpgi_freeze_active and (not is_zone3_crisis) and bt_j != 19:
                    # Associative D2 No-Go locks distractors out of MD during Zone 2 freeze
                    val *= 0.15
                g_exc_in += val
            else:
                g_inh_in += abs(val)
        if has_cog and (bt == 19 or bt == 20) and (not is_zone3_crisis):
            ne_d = norepinephrine[d_i]
            g_a2a = (1.0 + (0.45 * p_wm_glun2b_gain)) if (0.08 <= ne_d <= 0.52) else 1.0
            g_exc_in += (cog_state[3, i] * g_a2a) + (0.35 * cog_state[4, i])
        ag = ampa_g[i]
        gg = gaba_pv_g[i]
        vf = v_fast[i]
        for _sub in range(4):
            ag = (ag * alpha_ampa) + ((1.0 - alpha_ampa) * g_exc_in)
            gg = (gg * alpha_gaba) + ((1.0 - alpha_gaba) * g_inh_in)
            vf = (vf * alpha_vm) + ((1.0 - alpha_vm) * (ag - (0.65 * gg)))
        ampa_g[i] = ag
        gaba_pv_g[i] = gg
        v_fast[i] = vf


@njit(inline='never', fastmath=True, nogil=True, cache=True)
def _plasticity_capture_step(
    num_neurons, frames_lived, neuron_health, allowed_node_mask, node_biophysics_type,
    node_to_domain, resurrected_nodes, is_abgc_domain, is_vis_domain, is_aldoc_domain,
    is_spinal_domain, protected_nodes_mask, motor_domain_mask, csr_indices, csr_indptr,
    weights, synaptic_tags, node_signs, activations, calcium, node_traces, refractory_timers,
    dom_nr2a, dom_bcm_theta, dom_dser_syn_occ, o_5ht1a, o_5ht2a, dopamine, serotonin,
    acetylcholine, oxt_metabolite, nitric_oxide, domain_ip3, domain_lactate, domain_d_serine,
    domain_glycine, ecb_2ag, flat_anatomy_mask,
    is_embryonic, is_juvenile, is_asleep, is_rem, worm_lr, p_cb_ltd_gate, p_gaba_start,
    p_istdp_rho0, tonic_serotonin,
    p_struct=None, cog_state=None, cb_state=None, norepinephrine=None,
    is_amygdala_domain=None, pain_signal=0.0, lhb_burst_active=False, cramp_active=False,
    p_btsp_m4_gain=1.0, p_aversion_cta_gain=1.0, node_hemisphere=None,
    idx_amygdala_bla=-1, idx_amygdala_bla_r=-1, idx_amygdala_cea=-1, idx_amygdala_cea_r=-1,
    chemosensory_domains_mask=None, node_subtype_id=None,
    elpbn_cgrp_l_active=False, elpbn_cgrp_r_active=False
):
    """Section 4: Synaptic Tagging, Neo-Hebbian Capture, PF-PC LTD, and Vogels Homeostatic iSTDP."""
    for i in range(num_neurons):
        neuron_health[i] = max(0.0, min(1.0, neuron_health[i]))

    for i in range(num_neurons):
        if neuron_health[i] <= 0.0 or not allowed_node_mask[i]:
            continue

        b_type_i = node_biophysics_type[i]
        sign_i = node_signs[i]
        tr_i = node_traces[i]
        act_i = activations[i]
        ca_i = calcium[i]
        row_off_i = i * num_neurons
        is_abgc_i = False
        if b_type_i == 3:
            d_i = node_to_domain[i]
            if resurrected_nodes[i] or (is_juvenile and is_abgc_domain[d_i]):
                is_abgc_i = True

        d_i_cta = node_to_domain[i]
        in_chemo_i = chemosensory_domains_mask[d_i_cta] if chemosensory_domains_mask is not None else ((not motor_domain_mask[d_i_cta]) and (not is_vis_domain[d_i_cta]))
        if node_subtype_id is not None:
            h_i_cta = node_hemisphere[i] if node_hemisphere is not None else 0
            cgrp_teach_i = elpbn_cgrp_l_active if h_i_cta < 0 else (elpbn_cgrp_r_active if h_i_cta > 0 else (elpbn_cgrp_l_active or elpbn_cgrp_r_active))
        else:
            cgrp_teach_i = cramp_active
        has_btsp_i = (not is_asleep) and (cog_state is not None) and (cog_state[0, i] > 0.15)
        has_cta_i = (not is_asleep) and in_chemo_i and cgrp_teach_i and (cog_state is not None) and (cog_state[5, i] > 0.10)
        is_quiet_pre_exc = (
            sign_i > 0.0
            and (b_type_i != 3 or act_i <= 0.0 or ca_i <= 0.15)
            and tr_i <= 0.04
            and (not has_btsp_i)
            and (not has_cta_i)
        )
        is_quiet_pre_inh = (sign_i < 0.0) and (is_asleep or tr_i <= 0.05)

        start_ptr = csr_indptr[i]
        end_ptr = csr_indptr[i + 1]
        for ptr in range(start_ptr, end_ptr):
            j = csr_indices[ptr]
            if neuron_health[j] <= 0.0 or not allowed_node_mask[j]:
                continue

            w_idx = row_off_i + j
            w_orig = weights[w_idx]
            if w_orig == 0.0:
                continue

            if is_quiet_pre_exc:
                if synaptic_tags[w_idx] == 0.0 and (is_asleep or abs(w_orig) <= 0.55):
                    if frames_lived > 0 and abs(w_orig) <= 2.0:
                        continue
            elif is_quiet_pre_inh:
                if synaptic_tags[w_idx] == 0.0 and (is_asleep or abs(w_orig) <= 0.70):
                    if frames_lived > 0 and abs(w_orig) <= 2.0:
                        continue

            d = node_to_domain[j]
            w = w_orig

            if True:
                b_type_j = node_biophysics_type[j]
                is_abgc_j = False
                if b_type_j == 3:
                    if resurrected_nodes[j] or (is_juvenile and is_abgc_domain[d]):
                        is_abgc_j = True
                is_abgc_conn = is_abgc_i or is_abgc_j

                tag_ret_d = 0.9999 - (0.0004 * dom_nr2a[d])
                eff_lr_mult_d = 1.5 - (0.5 * dom_nr2a[d])

                if b_type_j == 3 or b_type_j == 4:
                    eff_1a_j = o_5ht1a[d] * 1.35
                    eff_2a_j = o_5ht2a[d] * 0.35
                elif is_vis_domain[d] or b_type_j == 6 or b_type_j == 7 or b_type_j == 8:
                    eff_1a_j = o_5ht1a[d] * 0.85
                    eff_2a_j = o_5ht2a[d] * 1.25
                else:
                    eff_1a_j = o_5ht1a[d]
                    eff_2a_j = o_5ht2a[d] * 0.85

                if b_type_j == 11 and b_type_i == 10:
                    is_aldoc_j = is_aldoc_domain[d]
                    g_zebrin = 1.35 if not is_aldoc_j else (0.30 / max(0.20, p_cb_ltd_gate))
                    cs_active = (calcium[j] > 0.40) or (refractory_timers[j] >= 5.0)
                    pf_active = (tr_i > 0.05)
                    no_fac = (0.35 + (0.65 * nitric_oxide[i])) if nitric_oxide is not None else 1.0
                    # Juvenile-only Bergmann-glia D-serine -> GluD2 calibration on PF-PC LTD
                    dser_juv = 1.0
                    if domain_d_serine is not None:
                        dser_juv = 1.0 + (0.65 * (1.0 - dom_nr2a[d]) * domain_d_serine[d])

                    is_left_pc_j = (node_hemisphere[j] < 0) if (node_hemisphere is not None and node_hemisphere[j] != 0) else ((j % 2) == 0)
                    has_no_ext = False
                    if cb_state is not None and len(cb_state) >= 14:
                        spe_j = cb_state[8] if is_left_pc_j else cb_state[9]
                        no_j = cb_state[12] if is_left_pc_j else cb_state[13]
                        has_no_ext = (spe_j < 0.02 and no_j > 0.25)

                    if cs_active and pf_active:
                        eta_cf = (worm_lr * 0.15) * p_cb_ltd_gate * dser_juv
                        ltd_cf = eta_cf * tr_i * g_zebrin * no_fac
                        if w > 0.0:
                            w = max(0.01, w - ltd_cf)
                        else:
                            w = min(-0.01, w + ltd_cf)
                    elif pf_active and not cs_active and calcium[j] < 0.25:
                        target_w = 0.35 if w > 0.0 else -0.35
                        rec_rate = 0.0015 if has_no_ext else 0.0005
                        w += rec_rate * (target_w - w)

                    if w != w_orig:
                        weights[w_idx] = w
                    if synaptic_tags[w_idx] != 0.0:
                        synaptic_tags[w_idx] *= 0.9998
                    continue

                if sign_i < 0.0:
                    eff_da_i = dopamine[d]
                    if oxt_metabolite is not None and oxt_metabolite[d] > 0.01:
                        eff_da_i = dopamine[d] * (1.0 + (0.80 * oxt_metabolite[d]))
                    ecb_post_j = ecb_2ag[j] if ecb_2ag is not None else 0.0
                    no_post_j = nitric_oxide[j] if nitric_oxide is not None else 0.0
                    tag_orig = synaptic_tags[w_idx]
                    w, new_tag = _inhibitory_istdp_step(
                        w, tag_orig, tr_i, node_traces[j], calcium[j],
                        eff_da_i, ecb_post_j, no_post_j,
                        protected_nodes_mask[j] and motor_domain_mask[d],
                        motor_domain_mask[d] or is_spinal_domain[d],
                        is_embryonic, is_asleep, is_rem, is_abgc_conn,
                        p_istdp_rho0, worm_lr, eff_lr_mult_d, acetylcholine[d], eff_2a_j, tag_ret_d
                    )
                    if new_tag != tag_orig:
                        synaptic_tags[w_idx] = new_tag
                    if w != w_orig or frames_lived == 0 or abs(w) > 2.0:
                        w_new = max(-2.0, min(2.0, w * flat_anatomy_mask[w_idx]))
                        if w_new != w_orig:
                            weights[w_idx] = w_new
                    continue

                if b_type_i == 3:
                    if act_i > 0.0 and ca_i > 0.15:
                        tag_boost = 2.2 if is_abgc_i else 1.0
                        if node_signs[j] > 0.0:
                            synaptic_tags[w_idx] = min(1.0, synaptic_tags[w_idx] + (0.12 * eff_lr_mult_d * tag_boost * ca_i))
                        else:
                            mglur7_ltd = 0.08 * eff_lr_mult_d * ca_i
                            if synaptic_tags[w_idx] != 0.0 or mglur7_ltd < 0.0:
                                synaptic_tags[w_idx] = max(0.0, synaptic_tags[w_idx] - mglur7_ltd)
                            if w > 0.0:
                                w = max(0.01, w - (0.002 * eff_lr_mult_d * (ca_i - 0.15)))
                            elif w < 0.0:
                                w = min(-0.01, w + (0.002 * eff_lr_mult_d * (ca_i - 0.15)))
                else:
                    theta_m_d = dom_bcm_theta[d]
                    if is_abgc_j:
                        abgc_theta = max(0.03, 0.45 * theta_m_d) if domain_d_serine is not None else 0.05
                        if tr_i > 0.05 and node_traces[j] > abgc_theta and calcium[j] > (p_gaba_start * 0.25):
                            no_tag_factor = 1.0
                            if nitric_oxide is not None:
                                no_tag_factor += 0.40 * nitric_oxide[j]
                            d_ip3 = domain_ip3[d] if domain_ip3 is not None else 0.0
                            local_cb1_boost = (0.50 * ecb_2ag[j]) if ecb_2ag is not None else 0.0
                            if domain_d_serine is not None:
                                o_syn_base = dom_dser_syn_occ[d]
                                o_syn_d = min(1.0, o_syn_base + (0.35 * local_cb1_boost * (1.0 if o_syn_base > 0.10 else 0.0)))
                                eff_o_syn = max(0.0, (o_syn_d - 0.10) / 0.40)
                                dser_coag_gate = min(2.50, eff_o_syn * (0.35 + (1.30 * o_syn_d)))
                                ser_tag_mod = dser_coag_gate * (1.0 + (0.45 * eff_2a_j * min(1.2, 0.35 + d_ip3 + local_cb1_boost))) * max(0.72, 1.0 - (0.20 * eff_1a_j))
                            else:
                                ser_tag_mod = (1.0 + (0.45 * eff_2a_j * min(1.0, 0.35 + d_ip3 + local_cb1_boost))) * max(0.72, 1.0 - (0.20 * eff_1a_j))
                            no_tag_factor *= ser_tag_mod
                            abgc_trophic = (0.75 + (0.50 * dom_dser_syn_occ[d])) if domain_d_serine is not None else 1.0
                            synaptic_tags[w_idx] = min(1.0, synaptic_tags[w_idx] + (0.08 * eff_lr_mult_d * 2.2 * abgc_trophic * no_tag_factor))
                    else:
                        if tr_i > 0.1 and node_traces[j] > theta_m_d and calcium[j] > (p_gaba_start * 0.5):
                            no_tag_factor = 1.0
                            if nitric_oxide is not None:
                                no_tag_factor += 0.40 * nitric_oxide[j]
                            d_ip3 = domain_ip3[d] if domain_ip3 is not None else 0.0
                            local_cb1_boost = (0.50 * ecb_2ag[j]) if ecb_2ag is not None else 0.0
                            if domain_d_serine is not None:
                                o_syn_base = dom_dser_syn_occ[d]
                                o_syn_d = min(1.0, o_syn_base + (0.35 * local_cb1_boost * (1.0 if o_syn_base > 0.10 else 0.0)))
                                eff_o_syn = max(0.0, (o_syn_d - 0.10) / 0.40)
                                dser_coag_gate = min(2.50, eff_o_syn * (0.35 + (1.30 * o_syn_d)))
                                ser_tag_mod = dser_coag_gate * (1.0 + (0.45 * eff_2a_j * min(1.2, 0.35 + d_ip3 + local_cb1_boost))) * max(0.72, 1.0 - (0.20 * eff_1a_j))
                            else:
                                ser_tag_mod = (1.0 + (0.45 * eff_2a_j * min(1.0, 0.35 + d_ip3 + local_cb1_boost))) * max(0.72, 1.0 - (0.20 * eff_1a_j))
                            no_tag_factor *= ser_tag_mod
                            synaptic_tags[w_idx] = min(1.0, synaptic_tags[w_idx] + (0.08 * eff_lr_mult_d * no_tag_factor))

                if is_embryonic and tr_i > 0.04 and node_traces[j] > 0.04:
                    synaptic_tags[w_idx] = min(1.0, synaptic_tags[w_idx] + (0.06 * eff_lr_mult_d))

                eff_da = dopamine[d]
                if oxt_metabolite is not None and oxt_metabolite[d] > 0.01:
                    eff_da = dopamine[d] * (1.0 + (0.80 * oxt_metabolite[d]))

                cur_tag = synaptic_tags[w_idx]
                if cur_tag > 0.01:
                    abgc_mult = 2.2 if is_abgc_conn else 1.0
                    effective_lr = (worm_lr * 0.05) * acetylcholine[d] * eff_lr_mult_d * abgc_mult * (1.0 + (0.65 * eff_2a_j))

                    if eff_da > 0.05:
                        lac_consol = 1.0
                        if domain_lactate is not None:
                            lac_consol = max(0.75, min(1.35, 1.0 + (0.18 * (domain_lactate[d] - 1.5))))
                        ltp = eff_da * cur_tag * effective_lr * lac_consol
                        if ltp > 1e-7:
                            if w > 0: w += ltp
                            else: w -= ltp

                    supra_tonic = max(0.0, serotonin[d] - (tonic_serotonin + 0.05))
                    if supra_tonic > 0.0 and o_5ht1a[d] > 0.15 and eff_da < 0.25:
                        ltd = (1.10 * o_5ht1a[d] * min(1.5, supra_tonic)) * cur_tag * effective_lr * (1.0 - (eff_da * 4.0))
                        if ltd > 1e-7:
                            if w > 0.0: w = max(0.0, w - ltd)
                            else: w = min(0.0, w + ltd)

                    if is_rem:
                        # Zero-NE theta-phase REM depotentiation: strips unanchored BLA over-generalization
                        # and frees CA3 capacity while sparing p_struct >= 0.20 anchored engrams.
                        ne_rem_d = norepinephrine[d] if norepinephrine is not None else 0.0
                        b_ne = max(0.0, 1.0 - (2.5 * ne_rem_d))
                        p_s = float(p_struct[w_idx]) if p_struct is not None else 0.0
                        is_amy_j = (is_amygdala_domain is not None and is_amygdala_domain[d])
                        if is_amy_j and p_s < 0.20 and b_ne > 0.0:
                            w *= max(0.0, 1.0 - (0.0012 * b_ne * (1.0 - p_s)))
                        elif b_type_j == 16 and p_s < 0.20:
                            w *= max(0.0, 1.0 - (0.0004 * (1.0 - (0.30 * cur_tag))))
                        elif p_s < 0.20 and cur_tag < 0.25 and b_ne > 0.0:
                            w *= max(0.0, 1.0 - (0.0002 * b_ne))

                    if ecb_2ag is not None and ecb_2ag[j] > 0.15 and tr_i > 0.1 and eff_da < 0.20:
                        ecb_ltd = (ecb_2ag[j] * 0.5) * tr_i * effective_lr * (1.0 - (eff_da * 5.0))
                        if ecb_ltd > 0.00005:
                            if w > 0.0: w = max(0.0, w - ecb_ltd)
                            else: w = min(0.0, w + ecb_ltd)

                # CA3 symmetric STDP & CA1 BTSP (2.5 s eligibility window)
                if (not is_asleep) and (cog_state is not None) and (b_type_j == 16 or b_type_j == 17) and sign_i > 0.0:
                    btsp_i = cog_state[0, i]
                    if btsp_i > 0.15 and calcium[j] > 0.20:
                        dser_b = (0.5 + 0.5 * domain_d_serine[d]) if domain_d_serine is not None else 1.0
                        eta_btsp = max(0.0015, worm_lr * 0.20) * p_btsp_m4_gain * dser_b
                        w += eta_btsp * btsp_i * min(1.0, calcium[j])
                        synaptic_tags[w_idx] = min(1.0, synaptic_tags[w_idx] + 0.05)

                # One-shot opponent aversive plasticity: Cue -> BLA_RSPO2 / STRIATUM_D2 (A2AR DA-dip LTP) / TS,
                # paired with M4R + 2-AG eCB-LTD onto Cue -> STRIATUM_D1.
                if (not is_asleep) and sign_i > 0.0 and (pain_signal > 0.05 or lhb_burst_active) and tr_i > 0.15:
                    if pain_signal > 0.05 or node_traces[j] > 0.05 or calcium[j] > 0.10:
                        is_bla_r_j = (j == idx_amygdala_bla or j == idx_amygdala_bla_r) or (
                            is_amygdala_domain is not None and is_amygdala_domain[d] and node_signs[j] > 0.0
                        )
                        eta_av = 0.22 * p_aversion_cta_gain * max(0.02, worm_lr * 12.0) * tr_i
                        if is_bla_r_j or b_type_j == 22 or b_type_j == 23:
                            w += eta_av * max(0.0, 1.0 - (abs(w) / 1.25))
                            synaptic_tags[w_idx] = min(1.0, synaptic_tags[w_idx] + 0.25)
                        elif b_type_j == 21 and eff_da < 0.20:
                            w = max(0.01, w - (0.65 * eta_av))

                # Delayed visceral CTA (ipsilateral elPBN CGRP+ reactivation strictly onto chemosensory flavor_tag > 0.10)
                if (not is_asleep) and in_chemo_i and cgrp_teach_i and cog_state is not None and sign_i > 0.0:
                    f_tag = cog_state[5, i]
                    if f_tag > 0.10:
                        sub_j_cta = node_subtype_id[j] if node_subtype_id is not None else 0
                        is_aic_gust_j = (b_type_j == 25 and sub_j_cta != 14 and node_signs[j] > 0.0)
                        is_cta_dst = (
                            j == idx_amygdala_bla or j == idx_amygdala_bla_r
                            or j == idx_amygdala_cea or j == idx_amygdala_cea_r
                            or b_type_j == 22 or b_type_j == 23
                            or is_aic_gust_j
                            or (is_amygdala_domain is not None and is_amygdala_domain[d] and node_signs[j] > 0.0)
                        )
                        if is_cta_dst:
                            w = min(1.25, w + (0.30 * p_aversion_cta_gain * f_tag))
                            synaptic_tags[w_idx] = min(1.0, synaptic_tags[w_idx] + 0.35)
                        elif b_type_j == 21:
                            w = max(0.01, w - (0.20 * p_aversion_cta_gain * f_tag))

                # Global STC tag decay (corrected t_1/2 = 3,465.4f @ 0.9998)
                if is_asleep and cur_tag != 0.0:
                    synaptic_tags[w_idx] = cur_tag * 0.9998

                elif domain_d_serine is not None and not is_embryonic and not is_asleep and tr_i > 0.15 and node_traces[j] >= 0.02 and node_traces[j] < dom_bcm_theta[d] and eff_da < 0.20:
                    y_tr = node_traces[j]
                    theta_m_d = dom_bcm_theta[d]
                    dser_d = domain_d_serine[d]
                    gly_d = domain_glycine[d] if domain_glycine is not None else 0.20
                    dser_ltd_occ = dser_d / (dser_d + 0.20)
                    gly_ltd_occ = gly_d / (gly_d + 0.25)
                    glun2b_ltd_fac = 0.55 + (0.45 * (1.0 - (0.50 * dom_nr2a[d])))
                    coag_ltd = gly_ltd_occ * (0.35 + (0.65 * dser_ltd_occ)) * glun2b_ltd_fac
                    bcm_ltd = 0.60 * worm_lr * tr_i * y_tr * (theta_m_d - y_tr) * coag_ltd * (1.0 - (eff_da * 5.0))
                    if bcm_ltd > 1e-7:
                        if w > 0.0: w = max(0.0, w - bcm_ltd)
                        else: w = min(0.0, w + bcm_ltd)

                elif frames_lived > 100 and tr_i > 0.1 and node_traces[j] < 0.01:
                    penalty = 0.0005 * eff_da
                    if w > 0.0: w = max(0.0, w - penalty)
                    else: w = min(0.0, w + penalty)

                if eff_2a_j > 0.25 and abs(w) > 0.55 and eff_da < 0.20 and not is_asleep and not is_abgc_conn:
                    excess_prior = abs(w) - 0.55
                    rebus_relax = excess_prior * (0.008 * eff_2a_j)
                    if w > 0.0:
                        w = max(0.55, w - rebus_relax)
                    else:
                        w = min(-0.55, w + rebus_relax)

                if (not is_asleep) and cur_tag != 0.0:
                    synaptic_tags[w_idx] = cur_tag * tag_ret_d

            if w != w_orig or frames_lived == 0 or abs(w) > 2.0:
                w_new = max(-2.0, min(2.0, w * flat_anatomy_mask[w_idx]))
                if w_new != w_orig:
                    weights[w_idx] = w_new


@njit(fastmath=True, nogil=True, cache=True)
def brain_step(
    # --- CONTEXT ---
    frames_lived,
    
    # --- DYNAMIC STATE ---
    activations, weights, inputs, neuron_health,
    calcium, vesicles, node_traces, 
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
    idx_hunger_hypothalamus, idx_amygdala_cea, idx_sated, idx_eye_l, idx_eye_r,
    vlpo_state, idx_pain_l, idx_pain_r, idx_pain_int, motor_domain_mask,
    p_coma_thresh, p_toxic_thresh, p_sleep_thresh, circadian_phase, idx_scn, hot_sensor_indices, cold_sensor_indices,
    rem_ach=None, satiety_cck=None, satiety_leptin=None, satiety_ghrelin=None, a1_receptors=None,
    fear_domains_mask=None,
    nitric_oxide=None,
    idx_stomach_cramp=-1,
    visual_domains_mask=None,
    abgc_domains_mask=None,
    dg_domains_mask=None,
    idx_bite=-1,
    ecb_2ag=None,
    domain_ip3=None,
    domain_lactate=None,
    idx_lhb_lateral=-1,
    idx_lhb_medial=-1,
    lhb_state=None,
    domain_potassium=None,
    idx_amygdala_bla=-1,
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
    idx_touch_l=-1,
    idx_touch_r=-1,
    iprgc_melanopsin=None,
    sun_intensity=-1.0,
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
    idx_amygdala_bla_r=-1,
    idx_amygdala_cea_r=-1,
    idx_lhb_lateral_r=-1,
    idx_lhb_medial_r=-1,
    spinal_domain_mask=None,
    rng_state=None,
    node_metab_weight=None,
    node_synaptic_maturity=None,
    connectome_ratio_u=1.0,
    raw_bird_odor=None,
    bird_sensor_nodes=None,
    bird_odor_state=None,
    domain_metab_state=None,
    scratch_nf=None,
    scratch_nb=None,
    scratch_df=None,
    scratch_di=None,
    scratch_db=None,
    p_struct=None,
    cog_state=None,
    node_in_domain_pos=None,
    hipp_pfc_nodes=None,
    gm_rmax_enforced=False,
    chemosensory_domains_mask=None,
    node_subtype_id=None
):
    """
    SINGLE SOURCE OF TRUTH FOR NEUROCHEMISTRY AND CELLULAR PHYSIOLOGY.
    """
    worm_lr              = physio_dna[0]   # Gene 0: Hebbian Learning Rate
    p_basal_metab        = physio_dna[3]   # Gene 3: Basal Metabolism
    p_astro_cost         = physio_dna[4]   # Gene 4: Astrocyte Refill Cost
    p_heal_mult          = physio_dna[5]   # Gene 5: Cellular Heal Multiplier
    p_excitotox_dmg      = physio_dna[6]   # Gene 6: Excitotoxic Damage Rate
    p_gaba_start         = physio_dna[7]   # Gene 7: GABA Start Threshold
    p_gaba_mult          = physio_dna[8]   # Gene 8: GABA Action Multiplier
    p_apoptosis_calc     = physio_dna[9]   # Gene 9: Apoptosis Calcium Threshold
    p_act_thresh         = physio_dna[10]  # Gene 10: Action Potential Activation Threshold
    p_global_inhib       = physio_dna[11]  # Gene 11: Global Feedback Inhibition
    p_neuro_prob         = physio_dna[14]  # Gene 14: Adult Neurogenesis Probability
    p_neuro_demand       = physio_dna[15]  # Gene 15: Adult Neurogenesis Trophic Demand
    fear_threshold       = physio_dna[16]  # Gene 16: Amygdala GABA Fear Threshold
    hunger_veto_strength = float(physio_dna[17]) # Gene 17: Hunger Fear Override
    p_embryonic_dur      = physio_dna[18]  # Gene 18: Embryonic Duration (Frames)
    p_juvenile_dur       = physio_dna[19]  # Gene 19: Juvenile Duration (Frames)
    p_dagl_rate          = physio_dna[20] if len(physio_dna) > 20 else 0.50 # Gene 20: 2-AG Synthesis Rate
    p_magl_decay         = physio_dna[21] if len(physio_dna) > 21 else 0.20 # Gene 21: MAGL Clearance Rate
    p_lhb_omission_gain  = physio_dna[22] if len(physio_dna) > 22 else 0.75 # Gene 22: LHb Omission Gain
    p_rmtg_brake         = physio_dna[23] if len(physio_dna) > 23 else 1.00 # Gene 23: RMTg GABA Brake
    p_5ht1a_gain         = physio_dna[24] if (len(physio_dna) > 24 and physio_dna[24] > 0.0) else 1.00 # Gene 24: 5-HT1A Impulse Gain
    p_5ht2a_gain         = physio_dna[25] if (len(physio_dna) > 25 and physio_dna[25] > 0.0) else 1.00 # Gene 25: 5-HT2A Sensory/Plast Gain
    p_dser_synth         = physio_dna[26] if (len(physio_dna) > 26 and physio_dna[26] > 0.0) else 1.00 # Gene 26: Serine Shuttle Gain
    p_daao_clear         = physio_dna[27] if (len(physio_dna) > 27 and physio_dna[27] > 0.0) else 1.00 # Gene 27: DAAO / GlyT1 Gate
    p_cb_forward_gain    = physio_dna[28] if len(physio_dna) > 28 else 1.00 # Gene 28: Cerebellar Forward Gain
    p_cb_ltd_gate        = physio_dna[29] if len(physio_dna) > 29 else 1.00 # Gene 29: Climbing Fiber LTD / EAAT4 Gate
    p_lc_phasic_gain     = physio_dna[30] if (len(physio_dna) > 30 and physio_dna[30] > 0.0) else 1.00 # Gene 30: LC Phasic Utility Gain
    p_alpha2_brake       = physio_dna[31] if (len(physio_dna) > 31 and physio_dna[31] > 0.0) else 1.00 # Gene 31: Alpha2A-GIRK Brake
    p_oct3_cort_sens     = physio_dna[32] if (len(physio_dna) > 32 and physio_dna[32] > 0.0) else 1.00 # Gene 32: OCT3 CORT Sensitivity
    p_cx43_shield        = physio_dna[33] if (len(physio_dna) > 33 and physio_dna[33] > 0.0) else 1.00 # Gene 33: Cx43 Ser365 Shield
    p_istdp_rho0         = physio_dna[34] if (len(physio_dna) > 34 and physio_dna[34] > 0.0) else 0.25   # Gene 34: iSTDP Target Rate rho_0
    p_renshaw_gain       = physio_dna[35] if (len(physio_dna) > 35 and physio_dna[35] > 0.0) else 1.00   # Gene 35: Renshaw Feedback Gain
    p_tau_i_frames       = physio_dna[36] if (len(physio_dna) > 36 and physio_dna[36] > 0.0) else 2275.0 # Gene 36: Borbely Process S buildup tau_i (1500..3300f @ 125 f/h)
    p_circ_amp           = physio_dna[37] if (len(physio_dna) > 37 and physio_dna[37] > 0.0) else 0.12   # Gene 37: Daan 5-harmonic Process C threshold amplitude (0.06..0.16)
    p_btsp_m4_gain       = physio_dna[38] if len(physio_dna) > 38 else 1.00 # Gene 38: BTSP & M4 Retrieval Gain
    p_swr_consol_gain    = physio_dna[39] if len(physio_dna) > 39 else 1.00 # Gene 39: NREM SWR & p_struct Consolidation Gain
    p_wm_glun2b_gain     = physio_dna[40] if len(physio_dna) > 40 else 1.00 # Gene 40: mPFC-MD GluN2B Working-Memory Gain
    p_aversion_cta_gain  = physio_dna[41] if len(physio_dna) > 41 else 1.00 # Gene 41: Aversive Readout & Visceral CTA Gain
    tau_i_scale          = 2275.0 / max(800.0, p_tau_i_frames)
    emb_dur              = max(1.0, p_embryonic_dur)
    juv_dur              = max(1.0, p_juvenile_dur)
    adult_thresh         = emb_dur + juv_dur
    # Ontogenetic SPZ-DMH-Orexin & astrocytic ADK-S logistic maturation gain M_circ(t) tied to Genes 18-19
    circ_mid             = emb_dur + (0.5 * juv_dur)
    circ_k               = 6.0 / max(100.0, juv_dur)
    m_circ               = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, circ_k * (float(frames_lived) - circ_mid)))))
    # Daan-Beersma-Borbely (1984) 5-harmonic skewed Process C alerting wave:
    # Slow 16.02h rise to evening Wake Maintenance Zone (+1.004 @ ~19:00), steep 7.98h drop to nocturnal CBTmin (-1.004 @ ~03:00)
    psi_c                = circadian_phase[0] + 1.8305
    c_alert              = -(
        0.97 * math.sin(psi_c)
        + 0.22 * math.sin(2.0 * psi_c)
        + 0.07 * math.sin(3.0 * psi_c)
        + 0.03 * math.sin(4.0 * psi_c)
        + 0.001 * math.sin(5.0 * psi_c)
    )
    a1_upreg_cur         = rem_ach[4] if (rem_ach is not None and len(rem_ach) >= 6) else 0.0
    k_a1_eff             = 60.0 / (1.0 + max(0.0, min(0.25, a1_upreg_cur)))
    k_a1_eff_pow         = k_a1_eff ** 1.52
    if scratch_nf is not None:
        next_activations = scratch_nf[0]
        next_activations.fill(0.0)
        signals_in = scratch_nf[1]
        signals_in.fill(0.0)
        dg_excess = scratch_nf[2]
        dg_excess.fill(-1.0)
        dg_refr_pending = scratch_nf[3]
        dg_refr_pending.fill(0.0)
    else:
        next_activations = np.zeros(num_neurons, dtype=np.float64)
        signals_in = np.zeros(num_neurons, dtype=np.float64)
        dg_excess = np.full(num_neurons, -1.0, dtype=np.float64)
        dg_refr_pending = np.zeros(num_neurons, dtype=np.float64)

    # ====================================================================
    # 1. TAC1+ ZONA INCERTA ANALGESIA GATE & NOCICEPTIVE TRANSDUCTION
    # ====================================================================
    # During high appetitive predatory drive (OUT_BITE co-activation / jaw strike effort
    # or Pitx2+ lateral tectal predatory pursuit), Substance P (Tac1+) co-release
    # recruits the Zona Incerta to transiently damp somatic nociceptive inputs
    # (idx_pain_l/r/int) by (1.0 + 1.5 * predatory_bite_drive).
    # This prevents minor abrasions from aborting an active feeding strike mid-bite.
    predatory_bite_drive = 0.0
    if vlpo_state[0] <= 0 and 0 <= idx_bite < num_neurons:
        predatory_bite_drive = max(activations[idx_bite], max(0.0, inputs[idx_bite]))

    if predatory_bite_drive > 0.05:
        zi_analgesia = 1.0 + (1.5 * predatory_bite_drive)
        if 0 <= idx_pain_l < num_neurons:
            inputs[idx_pain_l] /= zi_analgesia
        if 0 <= idx_pain_r < num_neurons:
            inputs[idx_pain_r] /= zi_analgesia
        if 0 <= idx_pain_int < num_neurons:
            inputs[idx_pain_int] /= zi_analgesia

    pain_signal = 0.0
    if 0 <= idx_pain_int < num_neurons:
        pain_signal = max(pain_signal, inputs[idx_pain_int])
    if 0 <= idx_pain_l < num_neurons:
        pain_signal = max(pain_signal, inputs[idx_pain_l])
    if 0 <= idx_pain_r < num_neurons:
        pain_signal = max(pain_signal, inputs[idx_pain_r])
    
    max_stomach_val = max_stomach

    # ====================================================================
    # DYNAMIC ASTROCYTE DOMAIN TOPOLOGY MASKS (No Hardcoded Domain Indices)
    # ====================================================================
    if scratch_db is not None:
        is_dg_domain = scratch_db[0]; is_dg_domain.fill(False)
        is_abgc_domain = scratch_db[1]; is_abgc_domain.fill(False)
        is_vis_domain = scratch_db[2]; is_vis_domain.fill(False)
        is_cb_domain = scratch_db[3]; is_cb_domain.fill(False)
        is_aldoc_domain = scratch_db[4]; is_aldoc_domain.fill(False)
        is_spinal_domain = scratch_db[5]; is_spinal_domain.fill(False)
        is_intero_domain = scratch_db[6]; is_intero_domain.fill(False)
        is_amygdala_domain = scratch_db[7]; is_amygdala_domain.fill(False)
        dom_is_active = scratch_db[8]; dom_is_active.fill(False)
        is_hindbrain_cpg_domain = scratch_db[9]; is_hindbrain_cpg_domain.fill(False)
        is_photo_domain = scratch_db[10]; is_photo_domain.fill(False)
    else:
        is_dg_domain = np.zeros(num_domains, dtype=np.bool_)
        is_abgc_domain = np.zeros(num_domains, dtype=np.bool_)
        is_vis_domain = np.zeros(num_domains, dtype=np.bool_)
        is_cb_domain = np.zeros(num_domains, dtype=np.bool_)
        is_aldoc_domain = np.zeros(num_domains, dtype=np.bool_)
        is_spinal_domain = np.zeros(num_domains, dtype=np.bool_)
        is_intero_domain = np.zeros(num_domains, dtype=np.bool_)
        is_amygdala_domain = np.zeros(num_domains, dtype=np.bool_)
        dom_is_active = np.zeros(num_domains, dtype=np.bool_)
        is_hindbrain_cpg_domain = np.zeros(num_domains, dtype=np.bool_)
        is_photo_domain = np.zeros(num_domains, dtype=np.bool_)

    if scratch_di is not None:
        dom_active_n = scratch_di[0]; dom_active_n.fill(0)
        dom_central_count = scratch_di[1]; dom_central_count.fill(0)
        tectal_urgent_dom = scratch_di[2]; tectal_urgent_dom.fill(0)
        dg_living_dom = scratch_di[3]
        dg_supra_dom = scratch_di[4]
    else:
        dom_active_n = np.zeros(num_domains, dtype=np.int32)
        dom_central_count = np.zeros(num_domains, dtype=np.int32)
        tectal_urgent_dom = np.zeros(num_domains, dtype=np.int32)
        dg_living_dom = np.zeros(num_domains, dtype=np.int32)
        dg_supra_dom = np.zeros(num_domains, dtype=np.int32)

    if scratch_df is not None:
        dom_central_act = scratch_df[0]; dom_central_act.fill(0.0)
        dom_inhib = scratch_df[1]; dom_inhib.fill(0.0)
        o_5ht1a_raw = scratch_df[2]; o_5ht1a_raw.fill(0.0)
        o_5ht1a = scratch_df[3]; o_5ht1a.fill(0.0)
        o_5ht2a = scratch_df[4]; o_5ht2a.fill(0.0)
        dom_i_cort = scratch_df[5]; dom_i_cort.fill(0.0)
        dom_mean_ca = scratch_df[6]; dom_mean_ca.fill(0.0)
        dom_mean_waste = scratch_df[7]; dom_mean_waste.fill(0.0)
        dom_nr2a = scratch_df[8]
        dom_nmda_epsc_gain = scratch_df[9]
        dom_bcm_theta = scratch_df[10]
        dom_dser_syn_occ = scratch_df[11]
        dom_div_norm = scratch_df[12]
        dom_a1_metab_att = scratch_df[13]
        dom_k_atp_shift = scratch_df[14]; dom_k_atp_shift.fill(0.0)
        dom_burn = scratch_df[15]
        dg_rmax_dom = scratch_df[16]
        v_pv_dom = scratch_df[17]
    else:
        dom_central_act = np.zeros(num_domains, dtype=np.float64)
        dom_inhib = np.zeros(num_domains, dtype=np.float64)
        o_5ht1a_raw = np.zeros(num_domains, dtype=np.float64)
        o_5ht1a = np.zeros(num_domains, dtype=np.float64)
        o_5ht2a = np.zeros(num_domains, dtype=np.float64)
        dom_i_cort = np.zeros(num_domains, dtype=np.float64)
        dom_mean_ca = np.zeros(num_domains, dtype=np.float64)
        dom_mean_waste = np.zeros(num_domains, dtype=np.float64)
        dom_nr2a = np.zeros(num_domains, dtype=np.float64)
        dom_nmda_epsc_gain = np.ones(num_domains, dtype=np.float64)
        dom_bcm_theta = np.full(num_domains, 0.10, dtype=np.float64)
        dom_dser_syn_occ = np.full(num_domains, 0.50, dtype=np.float64)
        dom_div_norm = np.ones(num_domains, dtype=np.float64)
        dom_a1_metab_att = np.ones(num_domains, dtype=np.float64)
        dom_k_atp_shift = np.zeros(num_domains, dtype=np.float64)
        dom_burn = np.zeros(num_domains, dtype=np.float64)
        dg_rmax_dom = np.zeros(num_domains, dtype=np.float64)
        v_pv_dom = np.zeros(num_domains, dtype=np.float64)

    if dg_domains_mask is not None:
        for d_idx_m in range(min(num_domains, len(dg_domains_mask))):
            is_dg_domain[d_idx_m] = dg_domains_mask[d_idx_m]
    else:
        for d_idx_m in range(num_domains):
            m_start = domain_offsets[d_idx_m]
            m_end = domain_offsets[d_idx_m + 1] if (d_idx_m + 1) < len(domain_offsets) else len(flat_domains)
            for k_m in range(m_start, m_end):
                n_m = flat_domains[k_m]
                if 0 <= n_m < num_neurons and node_biophysics_type[n_m] == 3:
                    is_dg_domain[d_idx_m] = True
                    break

    if abgc_domains_mask is not None:
        for d_idx_m in range(min(num_domains, len(abgc_domains_mask))):
            is_abgc_domain[d_idx_m] = abgc_domains_mask[d_idx_m]
    else:
        seen_first_dg = False
        for d_idx_m in range(num_domains):
            if is_dg_domain[d_idx_m]:
                if not seen_first_dg:
                    seen_first_dg = True
                else:
                    is_abgc_domain[d_idx_m] = True

    if visual_domains_mask is not None:
        for d_idx_m in range(min(num_domains, len(visual_domains_mask))):
            is_vis_domain[d_idx_m] = visual_domains_mask[d_idx_m]
    else:
        has_photoreceptors = False
        for n_m in range(num_neurons):
            if node_biophysics_type[n_m] == 1:
                has_photoreceptors = True
                break
        for d_idx_m in range(num_domains):
            m_start = domain_offsets[d_idx_m]
            m_end = domain_offsets[d_idx_m + 1] if (d_idx_m + 1) < len(domain_offsets) else len(flat_domains)
            if m_end <= m_start:
                continue
            has_vis_cell = False
            all_under_512 = (has_photoreceptors and num_neurons >= 512)
            for k_m in range(m_start, m_end):
                n_m = flat_domains[k_m]
                if 0 <= n_m < num_neurons:
                    bt_m = node_biophysics_type[n_m]
                    if bt_m == 1 or bt_m == 2 or bt_m == 6 or n_m == idx_eye_l or n_m == idx_eye_r:
                        has_vis_cell = True
                        break
                    if n_m >= 512:
                        all_under_512 = False
                else:
                    all_under_512 = False
            if has_vis_cell or all_under_512:
                is_vis_domain[d_idx_m] = True

    if cerebellar_domains_mask is not None:
        for d_idx_m in range(min(num_domains, len(cerebellar_domains_mask))):
            is_cb_domain[d_idx_m] = cerebellar_domains_mask[d_idx_m]
    else:
        for d_idx_m in range(num_domains):
            m_start = domain_offsets[d_idx_m]
            m_end = domain_offsets[d_idx_m + 1] if (d_idx_m + 1) < len(domain_offsets) else len(flat_domains)
            for k_m in range(m_start, m_end):
                n_m = flat_domains[k_m]
                if 0 <= n_m < num_neurons and node_biophysics_type[n_m] in (10, 11, 12):
                    is_cb_domain[d_idx_m] = True
                    break

    if aldoc_domains_mask is not None:
        for d_idx_m in range(min(num_domains, len(aldoc_domains_mask))):
            is_aldoc_domain[d_idx_m] = aldoc_domains_mask[d_idx_m]

    if spinal_domain_mask is not None:
        for d_idx_m in range(min(num_domains, len(spinal_domain_mask))):
            is_spinal_domain[d_idx_m] = spinal_domain_mask[d_idx_m]
    else:
        for d_idx_m in range(num_domains):
            m_start = domain_offsets[d_idx_m]
            m_end = domain_offsets[d_idx_m + 1] if (d_idx_m + 1) < len(domain_offsets) else len(flat_domains)
            for k_m in range(m_start, m_end):
                n_m = flat_domains[k_m]
                if 0 <= n_m < num_neurons and (node_biophysics_type[n_m] == 5 or node_biophysics_type[n_m] == 13):
                    is_spinal_domain[d_idx_m] = True
                    break

    if 0 <= idx_hunger_hypothalamus < num_neurons:
        is_intero_domain[node_to_domain[idx_hunger_hypothalamus]] = True
    if 0 <= idx_sated < num_neurons:
        is_intero_domain[node_to_domain[idx_sated]] = True
    if 0 <= idx_stomach_cramp < num_neurons:
        is_intero_domain[node_to_domain[idx_stomach_cramp]] = True
    if 0 <= idx_oxytocin_pvn < num_neurons:
        is_intero_domain[node_to_domain[idx_oxytocin_pvn]] = True

    if 0 <= idx_amygdala_bla < num_neurons:
        is_amygdala_domain[node_to_domain[idx_amygdala_bla]] = True
    if 0 <= idx_amygdala_cea < num_neurons:
        is_amygdala_domain[node_to_domain[idx_amygdala_cea]] = True
    if 0 <= idx_amygdala_bla_r < num_neurons:
        is_amygdala_domain[node_to_domain[idx_amygdala_bla_r]] = True
    if 0 <= idx_amygdala_cea_r < num_neurons:
        is_amygdala_domain[node_to_domain[idx_amygdala_cea_r]] = True

    # Active curriculum domain census for intensive (density-normalized) adenosine homeostasis
    for d_act in range(num_domains):
        st_a = domain_offsets[d_act]
        en_a = domain_offsets[d_act + 1] if (d_act + 1) < len(domain_offsets) else len(flat_domains)
        cnt_all = 0
        cnt_ado = 0
        for k_a in range(st_a, en_a):
            n_a = flat_domains[k_a]
            if 0 <= n_a < num_neurons and allowed_node_mask[n_a] and neuron_health[n_a] > 0.0:
                cnt_all += 1
                is_sens_a = protected_nodes_mask[n_a] and (not motor_domain_mask[d_act]) and (node_biophysics_type[n_a] != 9)
                if not is_sens_a:
                    cnt_ado += 1
        if cnt_all > 0:
            dom_is_active[d_act] = True
        dom_active_n[d_act] = cnt_ado if cnt_ado > 0 else max(1, cnt_all)

    # ====================================================================
    # BIOPHYSICAL NEUROENDOCRINE TRANSDUCTION (No Raw Stomach Telepathy)
    # ====================================================================
    # Read strictly from living, curriculum-unlocked interoceptive neurons
    # via intracellular calcium (frequency rate-coding) and spike activity.
    hunger_drive = 0.0
    if idx_hunger_hypothalamus >= 0 and allowed_node_mask[idx_hunger_hypothalamus] and neuron_health[idx_hunger_hypothalamus] > 0.0:
        hunger_drive = min(1.0, max(
            calcium[idx_hunger_hypothalamus] / 0.90,
            activations[idx_hunger_hypothalamus] * 0.30,
            node_traces[idx_hunger_hypothalamus] * 0.25
        ))

    sated_drive = 0.0
    if idx_sated >= 0 and allowed_node_mask[idx_sated] and neuron_health[idx_sated] > 0.0:
        sated_drive = min(1.0, max(
            calcium[idx_sated] / 0.90,
            activations[idx_sated] * 0.30,
            node_traces[idx_sated] * 0.25
        ))

    cramp_drive = 0.0
    if idx_stomach_cramp >= 0 and allowed_node_mask[idx_stomach_cramp] and neuron_health[idx_stomach_cramp] > 0.0:
        cramp_drive = min(1.0, max(
            calcium[idx_stomach_cramp] / 0.90,
            activations[idx_stomach_cramp] * 0.30,
            node_traces[idx_stomach_cramp] * 0.25
        ))

    # 1. Cholecystokinin (CCK): Fast-acting duodenal/vagal satiety peptide
    if satiety_cck is not None:
        satiety_cck[0] *= 0.95
        # Vagal distension (idx_sated firing) stimulates acute CCK release
        if sated_drive > 0.1:
            satiety_cck[0] = min(1.0, satiety_cck[0] + (0.015 * sated_drive))

    # 2. Leptin: Slow-acting tonic satiety hormone driven by sustained sated_drive vs hunger_drive
    if satiety_leptin is not None:
        # If interoception is locked (Tier 0-2), target_leptin defaults to neutral homeostatic baseline (0.5)
        if (idx_sated >= 0 and allowed_node_mask[idx_sated]) or (idx_hunger_hypothalamus >= 0 and allowed_node_mask[idx_hunger_hypothalamus]):
            target_leptin = max(0.0, min(1.0, 0.5 + (0.5 * sated_drive) - (0.5 * hunger_drive)))
        else:
            target_leptin = 0.5
        # Asymmetric adipose kinetics: surplus replenishment builds over ~150-200 frames (0.006/f)
        # while fasting lipid mobilization decays more slowly (0.002/f, ~500f tau)
        lept_rate = 0.006 if target_leptin > satiety_leptin[0] else 0.002
        satiety_leptin[0] += lept_rate * (target_leptin - satiety_leptin[0])
        satiety_leptin[0] = max(0.0, min(1.0, satiety_leptin[0]))

    # 3. Ghrelin: Orexigenic hunger hormone driven by hypothalamic hunger receptor activity
    if satiety_ghrelin is not None:
        if hunger_drive > 0.05:
            satiety_ghrelin[0] = min(1.0, satiety_ghrelin[0] + (0.008 * hunger_drive) + (0.02 * cramp_drive))
        else:
            # Satiety (sated_drive or CCK) actively suppresses ghrelin; otherwise slow basal clearance
            clearance = 0.002 + (0.010 * sated_drive)
            satiety_ghrelin[0] = max(0.0, satiety_ghrelin[0] - clearance)

    # 4. Lateral Hypothalamic Orexin (Hypocretin) Synthesis
    # Integrates BOTH circadian SCN -> SPZ -> DMH active-phase drive (stabilizing the wake side of
    # the flip-flop switch even when well-fed) AND metabolic foraging pressure (ghrelin/leptin/CCK),
    # plus transient emergency arousal surge (iprgc_melanopsin[1]) preventing 1-frame wake relapse.
    emg_orexin_surge = 0.0
    if iprgc_melanopsin is not None and len(iprgc_melanopsin) >= 2:
        iprgc_melanopsin[1] = max(0.0, iprgc_melanopsin[1] * 0.96)
        emg_orexin_surge = iprgc_melanopsin[1]
    mel_pre_orx = melatonin[0] if len(melatonin) > 0 else 0.0
    circ_wake_pos = max(0.0, 0.50 + (0.50 * c_alert))
    circ_orexin = (0.25 + (0.75 * m_circ)) * 0.55 * circ_wake_pos * (1.0 - (0.80 * mel_pre_orx))
    if satiety_ghrelin is not None and satiety_leptin is not None:
        # Excited by circadian DMH active-phase, ghrelin & acute stomach cramps; damped by leptin & CCK
        cck_inhib = (satiety_cck[0] * 0.25) if satiety_cck is not None else 0.0
        metab_orexin = (satiety_ghrelin[0] * 0.65) + ((1.0 - satiety_leptin[0]) * 0.35) + (cramp_drive * 0.25) - cck_inhib
        raw_orexin = max(circ_orexin, (0.35 * circ_orexin) + metab_orexin) + emg_orexin_surge
        orexin_level = max(0.0, min(1.0, raw_orexin))
    else:
        orexin_level = max(0.0, min(1.0, max(circ_orexin, 0.45 + (hunger_drive * 0.40) + (cramp_drive * 0.30) - (sated_drive * 0.35)) + emg_orexin_surge))

    # ====================================================================
    # 1.86 OXYTOCIN NEUROMODULATORY SYSTEM (PVN/SON Synthesis & Bioactive Cleavage)
    # ====================================================================
    # Sources: 7e14ca77, 47ff41ef (Oxytocin Neurological Effects & Interactions)
    # Triggers:
    # 1. Conspecific olfactory cues (SMELL_BOTS_L/R)
    # 2. Gentle somatosensory touch (non-noxious, pain_signal < 0.20)
    # 3. Postprandial satiety / cooperative feeding (sated_drive, CCK)
    oxt_release = 0.0
    if oxytocin is not None:
        # A. Conspecific Olfactory Detection (Epigenetically silenced + cubic Hill proximal cooperativity
        #    so distant 400 px Weber-Fechner background bots do not chronically saturate PVN)
        smell_bots = 0.0
        if 0 <= idx_smell_bots_l < num_neurons and allowed_node_mask[idx_smell_bots_l] and neuron_health[idx_smell_bots_l] > 0.0:
            smell_bots = max(smell_bots, max(0.0, inputs[idx_smell_bots_l]))
        if 0 <= idx_smell_bots_r < num_neurons and allowed_node_mask[idx_smell_bots_r] and neuron_health[idx_smell_bots_r] > 0.0:
            smell_bots = max(smell_bots, max(0.0, inputs[idx_smell_bots_r]))
        s_b3 = smell_bots * smell_bots * smell_bots
        smell_soc = (s_b3 / (0.22 + (0.78 * s_b3))) if smell_bots > 0.0 else 0.0

        # B. Gentle Cutaneous / Vagal Somatosensory Touch (non-noxious)
        touch_drive = 0.0
        if pain_signal < 0.20:
            if 0 <= idx_touch_l < num_neurons:
                touch_drive = max(touch_drive, max(0.0, inputs[idx_touch_l]))
            if 0 <= idx_touch_r < num_neurons:
                touch_drive = max(touch_drive, max(0.0, inputs[idx_touch_r]))

        # C. Afferent Drive into Hypothalamic PVN/SON (transient, un-latched every tick)
        cck_boost = (satiety_cck[0] * 0.25) if satiety_cck is not None else 0.0
        pvn_drive = (1.20 * smell_soc) + (0.85 * touch_drive) + (0.30 * sated_drive) + cck_boost

        if 0 <= idx_oxytocin_pvn < num_neurons:
            if allowed_node_mask[idx_oxytocin_pvn] and neuron_health[idx_oxytocin_pvn] > 0.0:
                inputs[idx_oxytocin_pvn] = min(2.0, pvn_drive) if pvn_drive > 0.01 else 0.0
                pvn_eff = (0.35 * activations[idx_oxytocin_pvn]) + (0.85 * inputs[idx_oxytocin_pvn])
                oxt_release = 0.08 * pvn_eff
            else:
                inputs[idx_oxytocin_pvn] = 0.0
                oxt_release = 0.0
        else:
            oxt_release = 0.05 * min(2.0, pvn_drive)

        # Magnocellular Somatodendritic Volume Transmission & Enzymatic Prohormone Cleavage:
        # Recalibrated clearance (14%/tick parent OXT, 8%/tick MIF-1) keeps live steady-state social
        # tone inside a calming physiological window without lobotomizing BLA threat detection or
        # pegging MIF-1 dopamine amplification at 4.6x.
        for d in range(num_domains):
            is_limbic = is_intero_domain[d] or is_amygdala_domain[d] or is_dg_domain[d]
            vol_mult = 1.0 if is_limbic else 0.45
            oxytocin[d] += oxt_release * vol_mult

            # Enzymatic degradation of parent cyclic oxytocin (~14% per step)
            oxt_decay = oxytocin[d] * 0.14
            oxytocin[d] = max(0.0, min(5.0, oxytocin[d] - oxt_decay))

            # Bioactive fragment cleavage (MIF-1 / OT(4-9)): balanced clearance (~8% per step)
            if oxt_metabolite is not None:
                oxt_metabolite[d] = max(0.0, min(5.0, (oxt_metabolite[d] * 0.92) + (0.35 * oxt_decay)))

    is_asleep = (vlpo_state[0] > 0)
    is_nrem = (vlpo_state[0] == 1)
    is_rem = (vlpo_state[0] == 2)
    usws_left = (len(vlpo_state) >= 5 and vlpo_state[3] > 0 and not is_asleep)
    usws_right = (len(vlpo_state) >= 5 and vlpo_state[4] > 0 and not is_asleep)
    
    # ====================================================================
    # ONTOGENETIC LIFE STAGES (0-emb_dur: Embryonic, emb_dur-adult_thresh: Juvenile, adult_thresh+: Adult)
    # ====================================================================
    is_embryonic = (frames_lived < emb_dur)
    is_juvenile = (frames_lived >= emb_dur and frames_lived < adult_thresh)
    is_adult = (frames_lived >= adult_thresh)

    # Subunit kinetic interpolation for Juvenile transition (0.0 = NR2B, 1.0 = NR2A)
    nr2a_maturation = 0.0
    if is_juvenile:
        nr2a_maturation = (frames_lived - emb_dur) / juv_dur
    elif is_adult:
        nr2a_maturation = 1.0

    # INHIBITORY MATURATION (5a,3a-THPROG Neurosteroid Decay):
    # During Stage 1 and early Stage 2, high endogenous 5a,3a-THPROG (allopregnanolone)
    # positively allosterically modulates GABA_A channels, producing prolonged, slow-decaying
    # miniature inhibitory postsynaptic currents (mIPSCs) with wide coincidence windows.
    # In vivo, clearance of this perinatal neurosteroid surge follows independent enzymatic breakdown
    # kinetics (metabolic half-life), completing within an early post-embryonic window (~250 frames)
    # decoupled from total juvenile duration.
    thprog_dur = min(juv_dur, 250.0)
    thprog_level = 0.0
    if is_embryonic:
        thprog_level = 1.0
    elif frames_lived < (emb_dur + thprog_dur):
        thprog_level = 1.0 - ((frames_lived - emb_dur) / thprog_dur)
    else:
        thprog_level = 0.0

    # mIPSC decay time constant interpolation (ms): 25.0 ms (juvenile) -> 5.0 ms (adult)
    mipsc_decay_tau = 5.0 + (20.0 * thprog_level)
    # GABA_A positive allosteric efficacy multiplier: 2.2x (peak juvenile) -> 1.0x (adult baseline)
    gaba_allosteric_mult = 1.0 + (1.2 * thprog_level)
    
    # ====================================================================
    # 0. REFRACTORY TIMERS & GLOBAL INHIBITION
    # ====================================================================
    for i in range(num_neurons):
        if refractory_timers[i] > 0:
            refractory_timers[i] -= 1
            
    # Domain-local lateral feedback inhibition is generated by central interneurons/cortex
    # within each astrocytic microcircuit (NOT peripheral sensory transducers or across
    # unrelated daughtercards). Local firing fraction scales feedback gain cleanly so
    # active ancestral olfactory/motor domains regulate themselves without silencing
    # newly unlocked silent cortical cards (CARD_VIS, CORE1/2/3, CARD_CB).
    for i in range(num_neurons):
        if allowed_node_mask[i] and neuron_health[i] > 0.0 and not protected_nodes_mask[i] and node_biophysics_type[i] != 1:
            d_i = node_to_domain[i]
            dom_central_act[d_i] += activations[i]
            dom_central_count[d_i] += 1

    if is_embryonic:
        # Immature interneurons possess immature KCC2 expression; local inhibition scales with development
        inhib_dev_scale = frames_lived / emb_dur
    else:
        # Allosteric neurosteroid modulation amplifies early juvenile tonic inhibition
        inhib_dev_scale = 1.0 + (0.5 * thprog_level)

    for d in range(num_domains):
        if dom_central_count[d] > 0:
            dom_inhib[d] = (dom_central_act[d] / float(dom_central_count[d])) * 4.0 * p_global_inhib * inhib_dev_scale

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
    # A. AVERSIVE ENCODING & LATERAL HABENULA EPITHALAMIC ANTI-REWARD CIRCUIT
    # (Active Omission Learning, Disynaptic RMTg->VTA Pause & DRN Controllability)
    # ====================================================================
    v_expect = 0.0
    t_expect = 0.0
    agency_level = 0.0
    h_t_lat = 0.35
    h_t_med = 0.35
    if lhb_state is not None and len(lhb_state) >= 6:
        v_expect = lhb_state[0]
        t_expect = lhb_state[1]
        agency_level = lhb_state[2]
        h_t_lat = lhb_state[4]
        h_t_med = lhb_state[5]

    # 1. Reciprocal VTA -> LHb Reward Suppression (Non-canonical TH+ GABAergic pathway):
    # Acute satiety / meal ingestion suppresses LHbL and LHbM, halting the RMTg brake
    is_rewarded_now = (sated_drive > 0.25) or (satiety_cck is not None and satiety_cck[0] > 0.25)
    is_avoidance_relief = False
    if is_rewarded_now:
        if 0 <= idx_lhb_lateral < num_neurons:
            inputs[idx_lhb_lateral] = min(-0.60, inputs[idx_lhb_lateral] - 0.60)
            activations[idx_lhb_lateral] = 0.0
        if 0 <= idx_lhb_lateral_r < num_neurons:
            inputs[idx_lhb_lateral_r] = min(-0.60, inputs[idx_lhb_lateral_r] - 0.60)
            activations[idx_lhb_lateral_r] = 0.0
        if 0 <= idx_lhb_medial < num_neurons:
            inputs[idx_lhb_medial] = min(-0.45, inputs[idx_lhb_medial] - 0.45)
            activations[idx_lhb_medial] = 0.0
        if 0 <= idx_lhb_medial_r < num_neurons:
            inputs[idx_lhb_medial_r] = min(-0.45, inputs[idx_lhb_medial_r] - 0.45)
            activations[idx_lhb_medial_r] = 0.0
        if lhb_state is not None and len(lhb_state) >= 6:
            lhb_state[0] *= 0.35

    # 2. Active Omission Learning ("Disappointment" Negative RPE, Tac1+ LHbL burst):
    # When strong expected reward (v_expect > 0.30) coupled with active jaw strike (idx_bite)
    # fails to yield a meal, LHbL fires a single phasic negative-RPE burst and extinguishes v_expect
    elif lhb_state is not None and len(lhb_state) >= 6 and (0 <= idx_lhb_lateral < num_neurons or 0 <= idx_lhb_lateral_r < num_neurons):
        bite_attempt = (0 <= idx_bite < num_neurons) and (activations[idx_bite] > 0.0 or inputs[idx_bite] > 0.35)
        if bite_attempt and v_expect > 0.30 and pain_signal == 0.0:
            omission_drive = min(1.5, p_lhb_omission_gain * v_expect * 1.25)
            if 0 <= idx_lhb_lateral < num_neurons and allowed_node_mask[idx_lhb_lateral] and neuron_health[idx_lhb_lateral] > 0.0:
                inputs[idx_lhb_lateral] = max(inputs[idx_lhb_lateral], omission_drive)
            if 0 <= idx_lhb_lateral_r < num_neurons and allowed_node_mask[idx_lhb_lateral_r] and neuron_health[idx_lhb_lateral_r] > 0.0:
                inputs[idx_lhb_lateral_r] = max(inputs[idx_lhb_lateral_r], omission_drive)
            lhb_state[0] *= 0.20

    # 3. Active Avoidance Relief Signal (Suppression of LHbL -> VTA Safety Dopamine Pulse):
    # When predicted threat (t_expect > 0.30) actually subsides without nociceptive impact
    # (no active CeA excitation and acute threat cue < 0.15), LHbL is transiently hyperpolarized, disinhibiting VTA dopamine
    if lhb_state is not None and len(lhb_state) >= 6:
        cea_act_l = max(inputs[idx_amygdala_cea], activations[idx_amygdala_cea]) if (0 <= idx_amygdala_cea < num_neurons) else 0.0
        cea_act_r = max(inputs[idx_amygdala_cea_r], activations[idx_amygdala_cea_r]) if (0 <= idx_amygdala_cea_r < num_neurons) else 0.0
        cea_active = max(cea_act_l, cea_act_r)
        active_threat_cue = lhb_state[6] if len(lhb_state) >= 7 else 0.0
        if t_expect > 0.30 and pain_signal == 0.0 and cea_active <= 0.0 and active_threat_cue < 0.15 and agency_level > 0.20:
            is_avoidance_relief = True
            relief_delta = t_expect * 0.30
            lhb_state[1] = max(0.0, t_expect - relief_delta)
            if 0 <= idx_lhb_lateral < num_neurons:
                inputs[idx_lhb_lateral] = min(inputs[idx_lhb_lateral], -0.45)
                activations[idx_lhb_lateral] = 0.0
            if 0 <= idx_lhb_lateral_r < num_neurons:
                inputs[idx_lhb_lateral_r] = min(inputs[idx_lhb_lateral_r], -0.45)
                activations[idx_lhb_lateral_r] = 0.0
            relief_da = min(0.35, relief_delta * 1.20 * max(0.35, agency_level))
            for d in range(num_domains):
                dopamine[d] = min(5.0, dopamine[d] + relief_da)

    # 4. Primary Aversive / Nociceptive Drive onto LHbM & LHbL + Unidirectional LHbM -> LHbL Feed
    if pain_signal > 0.05:
        if 0 <= idx_lhb_medial < num_neurons and allowed_node_mask[idx_lhb_medial] and neuron_health[idx_lhb_medial] > 0.0:
            inputs[idx_lhb_medial] = max(inputs[idx_lhb_medial], min(1.5, pain_signal * 1.25))
        if 0 <= idx_lhb_medial_r < num_neurons and allowed_node_mask[idx_lhb_medial_r] and neuron_health[idx_lhb_medial_r] > 0.0:
            inputs[idx_lhb_medial_r] = max(inputs[idx_lhb_medial_r], min(1.5, pain_signal * 1.25))
        if 0 <= idx_lhb_lateral < num_neurons and allowed_node_mask[idx_lhb_lateral] and neuron_health[idx_lhb_lateral] > 0.0:
            inputs[idx_lhb_lateral] = max(inputs[idx_lhb_lateral], min(1.5, pain_signal * 1.10))
        if 0 <= idx_lhb_lateral_r < num_neurons and allowed_node_mask[idx_lhb_lateral_r] and neuron_health[idx_lhb_lateral_r] > 0.0:
            inputs[idx_lhb_lateral_r] = max(inputs[idx_lhb_lateral_r], min(1.5, pain_signal * 1.10))

    if 0 <= idx_lhb_medial < num_neurons and 0 <= idx_lhb_lateral < num_neurons:
        if allowed_node_mask[idx_lhb_medial] and neuron_health[idx_lhb_medial] > 0.0 and allowed_node_mask[idx_lhb_lateral] and neuron_health[idx_lhb_lateral] > 0.0:
            med_signal = max(activations[idx_lhb_medial], max(0.0, inputs[idx_lhb_medial]))
            if med_signal > 0.15:
                inputs[idx_lhb_lateral] = max(inputs[idx_lhb_lateral], 0.35 * med_signal)
    if 0 <= idx_lhb_medial_r < num_neurons and 0 <= idx_lhb_lateral_r < num_neurons:
        if allowed_node_mask[idx_lhb_medial_r] and neuron_health[idx_lhb_medial_r] > 0.0 and allowed_node_mask[idx_lhb_lateral_r] and neuron_health[idx_lhb_lateral_r] > 0.0:
            med_signal_r = max(activations[idx_lhb_medial_r], max(0.0, inputs[idx_lhb_medial_r]))
            if med_signal_r > 0.15:
                inputs[idx_lhb_lateral_r] = max(inputs[idx_lhb_lateral_r], 0.35 * med_signal_r)

    # 5. Disynaptic LHbL -> RMTg -> VTA Dopamine Shutdown (Gene 23: p_rmtg_brake):
    # Phasic LHbL bursts (not calm ~10 Hz tonic pacemaking) excite GABAergic RMTg neurons
    # to pause VTA dopamine (< 0.20), directly unlocking Section 4 eCB-LTD.
    # Bilateral L/R hubs use max() so v11 maintains 1x physiological gain parity with unpaired v10.
    lhb_lat_burst_level = 0.0
    lat_ca_burst = 0.0
    if 0 <= idx_lhb_lateral < num_neurons and allowed_node_mask[idx_lhb_lateral] and neuron_health[idx_lhb_lateral] > 0.0:
        lat_act_l = max(activations[idx_lhb_lateral], max(0.0, inputs[idx_lhb_lateral]))
        if (inputs[idx_lhb_lateral] > 0.25) or (activations[idx_lhb_lateral] > 0.0 and (calcium[idx_lhb_lateral] > 0.65 or h_t_lat > 0.45)):
            if lat_act_l > lhb_lat_burst_level:
                lhb_lat_burst_level = lat_act_l
                lat_ca_burst = calcium[idx_lhb_lateral]
    if 0 <= idx_lhb_lateral_r < num_neurons and allowed_node_mask[idx_lhb_lateral_r] and neuron_health[idx_lhb_lateral_r] > 0.0:
        lat_act_r = max(activations[idx_lhb_lateral_r], max(0.0, inputs[idx_lhb_lateral_r]))
        if (inputs[idx_lhb_lateral_r] > 0.25) or (activations[idx_lhb_lateral_r] > 0.0 and (calcium[idx_lhb_lateral_r] > 0.65 or h_t_lat > 0.45)):
            if lat_act_r > lhb_lat_burst_level:
                lhb_lat_burst_level = lat_act_r
                lat_ca_burst = calcium[idx_lhb_lateral_r]
            elif lat_act_r == lhb_lat_burst_level and calcium[idx_lhb_lateral_r] > lat_ca_burst:
                lat_ca_burst = calcium[idx_lhb_lateral_r]
    if lhb_lat_burst_level > 0.0:
        burst_mult = 1.0 + (0.85 * h_t_lat) + (0.60 * lat_ca_burst)
        da_pause = p_rmtg_brake * 0.55 * lhb_lat_burst_level * burst_mult
        for d in range(num_domains):
            dopamine[d] = max(0.0, dopamine[d] - da_pause)

    # 6. Biphasic LHbM -> DRN Serotonin Surge & Stressor Controllability Gate (vmPFC -> DRN GABA):
    # High behavioral agency (controllable/escapable stress) recruits local DRN GABA interneurons
    # to attenuate the 5-HT surge; inescapable stress drives full 5-HT flood and chronic Kir4.1 load
    controllability_gate = max(0.25, 1.0 - (0.65 * agency_level * min(1.5, p_rmtg_brake)))
    if pain_signal > 0.05:
        for d in range(num_domains):
            serotonin[d] = min(5.0, serotonin[d] + (pain_signal * 1.5 * controllability_gate))

    med_burst_max = 0.0
    if 0 <= idx_lhb_medial < num_neurons and allowed_node_mask[idx_lhb_medial] and neuron_health[idx_lhb_medial] > 0.0:
        med_act_l = max(activations[idx_lhb_medial], max(0.0, inputs[idx_lhb_medial]))
        is_med_burst_l = (inputs[idx_lhb_medial] > 0.20) or (activations[idx_lhb_medial] > 0.0 and (calcium[idx_lhb_medial] > 0.35 or h_t_med > 0.45))
        if is_med_burst_l and med_act_l > 0.15:
            med_burst_max = med_act_l * (1.0 + (0.75 * h_t_med) + (0.50 * calcium[idx_lhb_medial]))
    if 0 <= idx_lhb_medial_r < num_neurons and allowed_node_mask[idx_lhb_medial_r] and neuron_health[idx_lhb_medial_r] > 0.0:
        med_act_r = max(activations[idx_lhb_medial_r], max(0.0, inputs[idx_lhb_medial_r]))
        is_med_burst_r = (inputs[idx_lhb_medial_r] > 0.20) or (activations[idx_lhb_medial_r] > 0.0 and (calcium[idx_lhb_medial_r] > 0.35 or h_t_med > 0.45))
        if is_med_burst_r and med_act_r > 0.15:
            med_burst_r = med_act_r * (1.0 + (0.75 * h_t_med) + (0.50 * calcium[idx_lhb_medial_r]))
            if med_burst_r > med_burst_max:
                med_burst_max = med_burst_r

    if med_burst_max > 0.0:
        if pain_signal <= 0.05:
            for d in range(num_domains):
                serotonin[d] = min(5.0, serotonin[d] + (0.35 * med_burst_max * controllability_gate))
        if lhb_state is not None and len(lhb_state) >= 6:
            lhb_state[3] = min(2.0, (lhb_state[3] * 0.985) + (0.08 * med_burst_max * max(0.05, 1.0 - (0.88 * agency_level))))
            # Stress-upregulated astrocytic Kir4.1 hyper-clears extracellular [K+]o below 4.0 mM
            if domain_potassium is not None and lhb_state[3] > 0.35:
                k_drop = 0.08 * lhb_state[3]
                d_med_l = node_to_domain[idx_lhb_medial] if (0 <= idx_lhb_medial < num_neurons) else -1
                d_lat_l = node_to_domain[idx_lhb_lateral] if (0 <= idx_lhb_lateral < num_neurons) else -1
                d_med_r = node_to_domain[idx_lhb_medial_r] if (0 <= idx_lhb_medial_r < num_neurons) else -1
                d_lat_r = node_to_domain[idx_lhb_lateral_r] if (0 <= idx_lhb_lateral_r < num_neurons) else -1
                if d_med_l >= 0:
                    domain_potassium[d_med_l] = max(2.6, domain_potassium[d_med_l] - k_drop)
                if d_lat_l >= 0 and d_lat_l != d_med_l:
                    domain_potassium[d_lat_l] = max(2.6, domain_potassium[d_lat_l] - k_drop)
                if d_med_r >= 0 and d_med_r != d_med_l and d_med_r != d_lat_l:
                    domain_potassium[d_med_r] = max(2.6, domain_potassium[d_med_r] - k_drop)
                if d_lat_r >= 0 and d_lat_r != d_med_l and d_lat_r != d_lat_l and d_lat_r != d_med_r:
                    domain_potassium[d_lat_r] = max(2.6, domain_potassium[d_lat_r] - k_drop)

    # ====================================================================
    # 1.95 SEROTONIN RECEPTOR BIFURCATION (5-HT1A vs. 5-HT2A) & GLIAL LOOP
    # ====================================================================
    # Thermodynamic Binding Affinity & Cooperativity:
    # - 5-HT1A (Gi/o, high affinity Kd ~ 1-3 nM -> K_1A = 0.22, Hill n = 1):
    #   Governs tonic passive coping, AIS impulse restraint, and astrocytic S100B/EAAT2 neuroprotection.
    # - 5-HT2A (Gq/11, low affinity Kd ~ 10-100 nM -> K_2A = 1.35, Hill n = 2):
    #   Recruited during acute phasic/crisis surges; drives apical dendritic gain, IP3/D-serine
    #   gliotransmission, ANLS lactate mobilization, and REBUS relaxation of rigid priors.
    # - 5-HT1A-5-HT2A Isoreceptor Heterodimer Allosteric Uncoupling:
    #   High 5-HT2A Gq/PKC signaling trans-inhibits 5-HT1A Gi/o coupling, releasing passive
    #   motor/cognitive restraint to unlock active escape.
    cortical_2a_sum = 0.0
    cortical_2a_cnt = 0
    for d in range(num_domains):
        s_val = max(0.0, serotonin[d])
        if s_val > 0.0:
            raw_1a = s_val / (s_val + 0.22)
            o_5ht1a_raw[d] = raw_1a
            s_sq = s_val * s_val
            occ_2a = min(1.5, p_5ht2a_gain * (s_sq / (s_sq + 1.8225)))
            o_5ht2a[d] = occ_2a
            o_5ht1a[d] = min(1.5, p_5ht1a_gain * raw_1a * max(0.20, 1.0 - (0.65 * occ_2a)))
        if not motor_domain_mask[d]:
            cortical_2a_sum += o_5ht2a[d]
            cortical_2a_cnt += 1

        # Tripartite Astrocytic 5-HT2A -> Gq/11 -> PLCbeta -> IP3 / Ca2+ Wave & ANLS Lactate
        if domain_ip3 is not None:
            domain_ip3[d] *= 0.96
            if o_5ht2a[d] > 0.12:
                domain_ip3[d] = min(2.0, domain_ip3[d] + (0.025 * o_5ht2a[d]))
                if domain_lactate is not None and stomach[0] > 0.0:
                    lac_boost = 0.010 * o_5ht2a[d]
                    domain_lactate[d] = min(5.0, domain_lactate[d] + lac_boost)
                    stomach[0] = max(0.0, stomach[0] - (0.05 * lac_boost))

        # Visual astrocytic 5-HT2A reduces glial GAT GABA uptake, sharpening sensory SNR
        if is_vis_domain[d] and o_5ht2a[d] > 0.12 and ambient_gaba[d] > 0.01:
            ambient_gaba[d] = min(10.0, ambient_gaba[d] + (0.015 * o_5ht2a[d]))

    mean_cortical_2a = (cortical_2a_sum / cortical_2a_cnt) if cortical_2a_cnt > 0 else 0.0

    # ====================================================================
    # B. THE SUBCORTICAL WAKEUP REFLEX (Trauma shatter)
    # ====================================================================
    if is_asleep and pain_signal > 0.5:
        vlpo_state[0] = 0
        if len(vlpo_state) >= 3:
            vlpo_state[1] = 0
            vlpo_state[2] = 0
        if len(vlpo_state) >= 5:
            vlpo_state[3] = 0
            vlpo_state[4] = 0
        is_asleep = False
        is_nrem = False
        is_rem = False
        if iprgc_melanopsin is not None and len(iprgc_melanopsin) >= 2:
            iprgc_melanopsin[1] = 1.0  # Spike emergency orexin/LC arousal to lift H+ without erasing waste
            orexin_level = 1.0
        if rem_ach is not None:
            rem_ach[0] = 0.0
            if len(rem_ach) >= 6:
                rem_ach[1] = 1.0
                rem_ach[2] = 0.0
        for d in range(num_domains):
            adenosine_pool[d] = min(adenosine_pool[d] * 0.35, 18.0)
            acetylcholine[d] = 0.2
            norepinephrine[d] = 1.0
            ambient_gaba[d] = 0.0
        if idx_amygdala_cea >= 0:
            activations[idx_amygdala_cea] = 1.0

    # ====================================================================
    # 1.97 LOCUS COERULEUS (LC-NE) UTILITY ARBITER (OFC/ACC) & CORT/Cx43 STATE
    # ====================================================================
    mean_da_lc = 0.0
    forebrain_cnt_lc = 0
    for d in range(num_domains):
        if not motor_domain_mask[d]:
            mean_da_lc += dopamine[d]
            forebrain_cnt_lc += 1
    if forebrain_cnt_lc > 0:
        mean_da_lc /= float(forebrain_cnt_lc)
    else:
        for d in range(num_domains):
            mean_da_lc += dopamine[d]
        mean_da_lc /= float(max(1, num_domains))

    lhb_omission_lc = lhb_lat_burst_level
    if 0 <= idx_lhb_lateral < num_neurons and allowed_node_mask[idx_lhb_lateral] and neuron_health[idx_lhb_lateral] > 0.0:
        if inputs[idx_lhb_lateral] > lhb_omission_lc:
            lhb_omission_lc = inputs[idx_lhb_lateral]
    if 0 <= idx_lhb_lateral_r < num_neurons and allowed_node_mask[idx_lhb_lateral_r] and neuron_health[idx_lhb_lateral_r] > 0.0:
        if inputs[idx_lhb_lateral_r] > lhb_omission_lc:
            lhb_omission_lc = inputs[idx_lhb_lateral_r]
    lhb_dep_lc = lhb_state[3] if (lhb_state is not None and len(lhb_state) >= 6) else 0.0
    cck_lc = satiety_cck[0] if satiety_cck is not None else 0.0

    # Hunger safeguard: active reward/food proximity offsets hunger cost so foraging
    # toward visible food remains in focused phasic exploitation rather than random drift.
    eff_reward_lc = min(1.0, max(mean_da_lc * 0.85, sated_drive, cck_lc * 0.80))
    unrewarded_hunger_lc = max(0.0, hunger_drive - eff_reward_lc)

    ofc_util = max(0.0, min(1.0, (0.45 * min(1.0, mean_da_lc)) + (0.25 * min(1.0, v_expect)) + (0.20 * agency_level) + (0.10 * sated_drive)))
    acc_util = max(0.0, min(1.0, (0.35 * pain_signal) + (0.25 * min(1.0, lhb_omission_lc)) + (0.25 * min(1.0, lhb_dep_lc * 0.60)) + (0.15 * unrewarded_hunger_lc) + (0.10 * min(1.0, t_expect))))
    utility_u = max(-8.0, min(8.0, (3.20 * p_lc_phasic_gain * ofc_util) - (3.60 * acc_util) + 0.25))
    target_p_phasic = 1.0 / (1.0 + math.exp(-utility_u))

    has_lc_state = (lc_state is not None and len(lc_state) >= 10)
    has_freeze_state = (lc_state is not None and len(lc_state) >= 14)
    if has_lc_state:
        lc_p_phasic = lc_state[4] + 0.25 * (target_p_phasic - lc_state[4])
        lc_state[4] = lc_p_phasic
        target_gain_g = 0.35 + (2.85 * lc_p_phasic)
        lc_gain_g = lc_state[8] + 0.25 * (target_gain_g - lc_state[8])
        lc_state[8] = lc_gain_g
        lc_r_prev = max(0.0, lc_state[0])
        lc_ca_soma = max(0.0, lc_state[1])
        lc_girk_x = max(0.0, lc_state[2])
        lc_girk_g = max(0.0, lc_state[3])
        lc_u_stf = max(0.15, min(1.0, lc_state[5]))
        lc_tect_int = max(0.0, lc_state[6])
        lc_th_store = max(0.05, min(2.0, lc_state[7]))
        lc_rem_off_recov = max(0.0, min(1.0, lc_state[9]))
    else:
        lc_p_phasic = target_p_phasic
        lc_gain_g = 1.0
        lc_r_prev = 0.88
        lc_ca_soma = 0.15
        lc_girk_x = 0.0
        lc_girk_g = 0.0
        lc_u_stf = 0.15
        lc_tect_int = 0.0
        lc_th_store = 1.0
        lc_rem_off_recov = 0.0

    base_cort_lc = max(0.0, min(1.0, (0.45 * pain_signal) + (0.45 * min(1.0, lhb_dep_lc * 0.65)) + (0.30 * cramp_drive)))
    for d in range(num_domains):
        cort_mult_d = 1.25 if (is_amygdala_domain[d] or is_vis_domain[d]) else 0.65
        dom_i_cort[d] = max(0.0, min(0.96, base_cort_lc * cort_mult_d * p_oct3_cort_sens))

    tectal_pgi_drive = 0.0

    stomach_ratio_lc = max(0.0, min(1.0, stomach[0] / max(1.0, max_stomach_val)))
    glc_avail_lc = stomach_ratio_lc / (stomach_ratio_lc + 0.12)
    for d in range(num_domains):
        d_start_m = domain_offsets[d]
        d_end_m = domain_offsets[d + 1] if (d + 1) < len(domain_offsets) else len(flat_domains)
        cnt_m = 0
        ca_m = 0.0
        w_m = 0.0
        for k_m2 in range(d_start_m, d_end_m):
            n_m2 = flat_domains[k_m2]
            if 0 <= n_m2 < num_neurons and allowed_node_mask[n_m2] and neuron_health[n_m2] > 0.0:
                cnt_m += 1
                ca_m += calcium[n_m2]
                w_m += metabolic_waste[n_m2]
        if cnt_m > 0:
            dom_mean_ca[d] = ca_m / float(cnt_m)
            dom_mean_waste[d] = w_m / float(cnt_m)

    # ====================================================================
    # 1.98 TRIPARTITE ASTROCYTIC D-SERINE SHUTTLE, GLYT1 SINK & REGIONAL DAAO
    # ====================================================================
    # Subcellular Co-Agonist Segregation & Metabolic Coupling:
    # - Astrocytic PHGDH branches off glycolytic 3-PG (stomach + ANLS domain_lactate) to synthesize L-serine.
    # - Retrograde 2-AG endocannabinoid spillover engages astroglial CB1 receptors on PAPs, coupling via Gq/PLC
    #   to mobilize astrocytic IP3, accelerating ANLS lactate export and vesicular SNARE D-serine exocytosis.
    # - Dual-pool cleft D-serine: neuronal SR/Asc-1 tonic baseline + wakefulness/IP3-gated SNARE phasic release
    #   with bell-shaped quadratic frequency tuning peaking in the physiological theta band (nu_theta ~ 0.22).
    # - Regional catabolism: low DAAO (slow SR beta-elimination) in forebrain/DG/retina vs. high postnatal
    #   peroxisomal DAAO in hindbrain/CPG motor domains, plus SON-like reversible PAP retraction in INTERO
    #   during severe cramp/starvation challenge.
    # - Perisynaptic GlyT1 (SLC6A9) clears synaptic glycine while extrasynaptic glycine gates GluN2B BCM-LTD.
    # - High-concentration D-serine (> 1.25) competitively antagonizes the GluN2A glutamate pocket (Ki ~ 185 uM).
    dom_nr2a.fill(nr2a_maturation)
    dom_nmda_epsc_gain.fill(1.0)
    dom_bcm_theta.fill(0.10)
    dom_dser_syn_occ.fill(0.50)

    if domain_d_serine is not None:
        stomach_ratio_dser = max(0.0, min(1.0, stomach[0] / max(1.0, max_stomach_val)))
        glc_avail = stomach_ratio_dser / (stomach_ratio_dser + 0.12)
        wake_dimmer = 0.45 if is_nrem else (0.75 if is_rem else 1.0)

        for d in range(num_domains):
            d_start = domain_offsets[d]
            d_end = domain_offsets[d + 1] if (d + 1) < len(domain_offsets) else len(flat_domains)
            has_cpg_node = motor_domain_mask[d]
            liv_cnt = 0
            act_sum = 0.0
            y2_sum = 0.0
            ca_sum = 0.0
            waste_sum = 0.0
            ecb_sum = 0.0
            for k_d in range(d_start, d_end):
                n_d = flat_domains[k_d]
                if 0 <= n_d < num_neurons:
                    bt_d = node_biophysics_type[n_d]
                    if bt_d == 5:
                        has_cpg_node = True
                    if allowed_node_mask[n_d] and neuron_health[n_d] > 0.0:
                        liv_cnt += 1
                        if bt_d == 1:
                            act_sum += abs(1.0 - activations[n_d])
                        else:
                            act_sum += abs(activations[n_d])
                        tr_n = node_traces[n_d]
                        y2_sum += (tr_n * tr_n)
                        ca_sum += calcium[n_d]
                        waste_sum += metabolic_waste[n_d]
                        if ecb_2ag is not None:
                            ecb_sum += ecb_2ag[n_d]
            is_hindbrain_cpg_domain[d] = has_cpg_node

            nu_d = (act_sum / float(liv_cnt)) if liv_cnt > 0 else 0.0
            mean_y2_d = (y2_sum / float(liv_cnt)) if liv_cnt > 0 else 0.0
            mean_ca_d = (ca_sum / float(liv_cnt)) if liv_cnt > 0 else 0.0
            mean_waste_d = (waste_sum / float(liv_cnt)) if liv_cnt > 0 else 0.0
            mean_ecb_d = (ecb_sum / float(liv_cnt)) if liv_cnt > 0 else 0.0

            # Retrograde 2-AG Endocannabinoid -> Astroglial CB1 IP3 & ANLS Lactate Recruitment:
            # Perisynaptic 2-AG spillover engages astrocytic CB1 receptors (Gq-coupled PLCbeta),
            # generating IP3 and mobilizing ER Ca2+ to stimulate glycogenolysis and aerobic glycolysis.
            if domain_ip3 is not None and mean_ecb_d > 0.005:
                domain_ip3[d] = min(2.0, domain_ip3[d] + (0.080 * mean_ecb_d))
                ip3_d = domain_ip3[d]
            else:
                ip3_d = domain_ip3[d] if domain_ip3 is not None else 0.0

            if domain_lactate is not None and ip3_d > 0.1:
                domain_lactate[d] = min(5.0, domain_lactate[d] + (0.010 * ip3_d * glc_avail))

            # 1. Glycolytic PHGDH Metabolic Gate (GLUT1 glucose + ANLS lactate -> 3-PG -> L-serine)
            lac_d = domain_lactate[d] if domain_lactate is not None else 1.5
            lac_avail = max(0.0, lac_d) / (max(0.0, lac_d) + 0.45)
            phgdh_gate = p_dser_synth * (0.10 + 0.90 * ((0.55 * glc_avail) + (0.45 * lac_avail)))

            # 2. Dual-Pool Release: Neuronal Asc-1 Tonic Pool + Astrocytic Theta-Tuned SNARE Exocytosis
            tonic_amyg_scale = 0.55 if is_amygdala_domain[d] else 1.0
            tonic_dser_flux = 0.032 * phgdh_gate * wake_dimmer * tonic_amyg_scale

            if nu_d > 0.01:
                theta_bell = max(0.0, 1.0 - (6.25 * (nu_d - 0.22) * (nu_d - 0.22)))
                if nu_d < 0.22:
                    theta_bell *= (nu_d / 0.22)
            else:
                theta_bell = 0.0

            neuromod_gq = (
                (0.30 * min(1.0, acetylcholine[d]))
                + (0.35 * min(1.0, norepinephrine[d]))
                + (0.25 * min(1.0, dopamine[d]))
                + (0.45 * o_5ht2a[d])
                + (0.60 * min(1.5, ip3_d))
                + (0.75 * min(1.0, mean_ecb_d))
            )
            amyg_phasic_mult = 1.35 if is_amygdala_domain[d] else 1.0
            nociceptive_windup = (0.055 * pain_signal * p_dser_synth) if (has_cpg_node and pain_signal > 0.10) else 0.0
            phasic_snare_flux = (0.085 * phgdh_gate * wake_dimmer * theta_bell * (0.25 + neuromod_gq) * amyg_phasic_mult) + nociceptive_windup

            # Pathological reactive A1 astrogliosis (trauma/seizure Ca2+ + toxic waste -> aberrant SR/Best1 release)
            reactive_a1_flux = 0.0
            if mean_ca_d > 1.25 and mean_waste_d > (0.45 * p_toxic_thresh):
                reactive_a1_flux = 0.090 * p_dser_synth
                ambient_gaba[d] = min(10.0, ambient_gaba[d] + 0.04)

            # 3. Regional DAAO / SR Catabolism & Hypothalamic INTERO (SON-Like) PAP Retraction
            if has_cpg_node:
                clear_rate_d = (0.08 + (0.22 * nr2a_maturation)) * p_daao_clear
            elif is_cb_domain[d]:
                clear_rate_d = (0.08 + (0.20 * nr2a_maturation)) * p_daao_clear
            elif is_dg_domain[d] or is_vis_domain[d]:
                clear_rate_d = 0.060 * p_daao_clear
            else:
                clear_rate_d = 0.075 * p_daao_clear

            if is_intero_domain[d] and (cramp_drive > 0.20 or hunger_drive > 0.80):
                # Reversible perisynaptic astrocytic process (PAP) withdrawal allows rapid D-serine escape
                clear_rate_d *= 3.50
                tonic_dser_flux *= 0.40
                phasic_snare_flux *= 0.25

            clear_rate_d = min(0.85, clear_rate_d)
            dser_next = (domain_d_serine[d] * (1.0 - clear_rate_d)) + tonic_dser_flux + phasic_snare_flux + reactive_a1_flux
            dser_d = max(0.0, min(2.50, dser_next))
            domain_d_serine[d] = dser_d

            # 4. Perisynaptic Astrocytic GlyT1 (SLC6A9) Glycine Sink & Extrasynaptic GluN2B Pool
            if domain_glycine is not None:
                glyt1_eff = p_daao_clear * (0.35 + (0.65 * glc_avail))
                basal_gly = 0.30 if (is_amygdala_domain[d] or has_cpg_node) else 0.18
                spillover_gly = (0.25 * max(0.0, nu_d - 0.25)) + (0.30 * (1.0 - glc_avail))
                target_gly = min(1.50, (basal_gly + spillover_gly) / max(0.25, glyt1_eff))
                domain_glycine[d] = max(0.0, min(1.50, domain_glycine[d] + (0.12 * (target_gly - domain_glycine[d]))))

            # 5. D-Serine-Sculpted GluN2B->GluN2A Maturation, High-Dose GluN2A Brake & BCM Threshold
            if is_juvenile:
                dser_mat_scale = max(0.70, min(1.30, 1.0 + (0.60 * (dser_d - 0.35))))
                eff_nr2a = max(0.0, min(1.0, nr2a_maturation * dser_mat_scale))
            elif is_adult:
                eff_nr2a = 1.0 if has_cpg_node else max(0.85, min(1.0, 0.85 + (0.15 * min(1.0, dser_d / 0.25))))
            else:
                eff_nr2a = 0.0
            dom_nr2a[d] = eff_nr2a

            # High-concentration D-serine competitive antagonism at mature GluN2A glutamate pocket (Ki ~ 185 uM)
            g_antag = 1.0 / (1.0 + (0.65 * max(0.0, dser_d - 1.25) * eff_nr2a))

            # Neutral foraging baseline calibration (~1.0x across tonic [0.22, 0.50]):
            # Phasic surges (> 0.50) suppress NMDAR glycine-site desensitization up to +15%;
            # severe forebrain depletion (< 0.15) mildly attenuates central NMDAR current.
            coag_epsc = 1.0
            if not has_cpg_node:
                if dser_d > 0.50:
                    coag_epsc = 1.0 + (0.15 * min(1.0, (dser_d - 0.50) / 0.60))
                elif dser_d < 0.15:
                    coag_epsc = 0.88 + (0.12 * (dser_d / 0.15))
            dom_nmda_epsc_gain[d] = coag_epsc * g_antag

            o_syn_d = (dser_d / (dser_d + 0.35)) * g_antag
            dom_dser_syn_occ[d] = o_syn_d
            dom_bcm_theta[d] = max(0.06, min(0.42, 0.14 + (0.24 * (0.50 - o_syn_d)) + (0.12 * mean_y2_d)))

    # ====================================================================
    # 1.99 NORADRENERGIC BETA2-AR GLYCOGENOLYSIS & BIPHASIC CX43 PHOSPHO-SWITCH
    # ====================================================================
    # - Acute phasic NE -> astrocytic beta2-AR -> cAMP/PKA -> glycogenolysis (L-lactate)
    #   and PKA/Ezrin phosphorylation of Cx43 Ser365 (opens gap junctions & sterically shields Ser368).
    # - Sustained alpha1-AR (Gq/PKC) + CORT/hypoxia/ROS dephosphorylates Ser365 (~180 frames),
    #   unmasking PKC Ser368 and C-Src Tyr247 to close G_Cx43 and open leaky unopposed hemichannels.
    has_cx43_b = (cx43_state is not None and cx43_state.shape[0] >= num_domains and cx43_state.shape[1] >= 4)
    has_dopegal_b = (dopegal is not None and len(dopegal) >= num_domains)
    for d in range(num_domains):
        ne_d_pos = max(0.0, norepinephrine[d])
        beta2_occ = (ne_d_pos * ne_d_pos) / ((ne_d_pos * ne_d_pos) + 0.20)
        if domain_lactate is not None and beta2_occ > 0.08 and stomach[0] > 0.0:
            lac_glyco = 0.018 * beta2_occ * glc_avail_lc * (0.45 + 0.55 * lc_p_phasic)
            domain_lactate[d] = min(5.0, domain_lactate[d] + lac_glyco)
            stomach[0] = max(0.0, stomach[0] - (0.04 * lac_glyco))

        if has_cx43_b:
            ser365 = cx43_state[d, 0]
            ser368 = cx43_state[d, 1]
            tyr247 = cx43_state[d, 2]
            hemi_leak = cx43_state[d, 3]

            alpha1_drive = (ne_d_pos * ne_d_pos) / ((ne_d_pos * ne_d_pos) + 0.72)
            lac_d_cx = domain_lactate[d] if domain_lactate is not None else 1.5
            hypo_stress = 1.0 if (stomach_ratio_lc < 0.15 or lac_d_cx < 0.40) else 0.0
            dopegal_d = dopegal[d] if has_dopegal_b else 1.4
            ros_stress = max(0.0, min(1.0, (max(0.0, dopegal_d - 4.0) / 4.0) + (0.50 * max(0.0, dom_mean_waste[d] - (0.50 * p_toxic_thresh)))))
            ca_seiz_push = 0.35 if dom_mean_ca[d] > 1.25 else 0.0
            overload_d = min(1.5, (alpha1_drive * (0.45 + 0.65 * dom_i_cort[d])) + (0.40 * hypo_stress) + (0.50 * ros_stress) + ca_seiz_push)

            if overload_d < 0.55 and glc_avail_lc > 0.25:
                ser365_target = min(1.0, 0.75 + (0.25 * beta2_occ) + (0.10 if is_nrem else 0.0))
                ser365_rate = 0.030 * p_cx43_shield
                ser365 = max(0.0, min(1.0, ser365 + (ser365_rate * (ser365_target - ser365))))
            else:
                dephos_rate = (0.0056 * overload_d) / max(0.35, p_cx43_shield)
                ser365 = max(0.0, ser365 - dephos_rate)

            shield_365 = max(0.0, min(1.0, (ser365 - 0.15) / 0.25))
            if shield_365 < 1.0 and overload_d > 0.35:
                pkc_push = (1.0 - shield_365) * min(1.0, alpha1_drive + (0.40 * dom_i_cort[d]) + (0.35 * hypo_stress))
                csrc_push = (1.0 - shield_365) * min(1.0, ros_stress + (0.40 * dom_i_cort[d]) + (0.50 if dom_mean_ca[d] > 1.25 else 0.0))
                ser368 = min(1.0, ser368 + (0.06 * pkc_push))
                tyr247 = min(1.0, tyr247 + (0.05 * csrc_push))
            else:
                ser368 = max(0.0, ser368 * (0.88 if is_nrem else 0.94))
                tyr247 = max(0.0, tyr247 * (0.90 if is_nrem else 0.95))

            if ser365 < 0.35 and (ser368 > 0.30 or tyr247 > 0.30):
                target_leak = min(1.0, (1.0 - shield_365) * max(ser368, tyr247))
                hemi_leak = min(1.0, hemi_leak + (0.08 * max(0.0, target_leak - hemi_leak)))
                if hemi_leak > 0.10:
                    adenosine_pool[d] += 0.08 * hemi_leak
                    if domain_lactate is not None:
                        domain_lactate[d] = max(0.0, domain_lactate[d] - (0.008 * hemi_leak))
            else:
                hemi_leak = max(0.0, hemi_leak * 0.92)

            cx43_state[d, 0] = ser365
            cx43_state[d, 1] = ser368
            cx43_state[d, 2] = tyr247
            cx43_state[d, 3] = hemi_leak

    # ====================================================================
    # 2. SHORT-TERM PLASTICITY & POTENTIATION (STP/STD)
    # ====================================================================
    signals.fill(0.0) 
    for i in range(num_neurons):
        d = node_to_domain[i]
        b_type = node_biophysics_type[i]  # <--- Extract biophysical profile

        if stomach[0] > 0.0:
            is_protected_recov = (b_type == 1 or protected_nodes_mask[i])
            recov = vesicle_recovery_rate * 5.0 if is_protected_recov else vesicle_recovery_rate
            if domain_lactate is not None:
                recov *= (1.0 + 0.15 * min(2.0, domain_lactate[d]))
            vesicles[i] = min(max_vesicle_pool, vesicles[i] + recov)

        # CELL-SPECIFIC CALCIUM INFLUX & VESICULAR ZINC
        if b_type == 3:
            if activations[i] > 0.0:
                # Co-release zinc upon spiking; depletes vesicle reserves
                released_zinc = vesicular_zinc[i] * 0.25
                vesicular_zinc[i] -= released_zinc

                # Postsynaptic NMDAR gain is non-competitively clamped by local zinc.
                # Mature GluN2A (dom_nr2a -> 1.0) is sensitive to zinc clamping,
                # whereas immature abGCs rich in GluN2B remain uninhibited for critical-period learning.
                zn_clamp = 1.0 / (1.0 + (released_zinc * 3.0 * dom_nr2a[d]))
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
            elif b_type == 6:
                # SC_WFV_LOOMING: Rapid visual burst calcium influx
                calcium[i] += calcium_spike * 0.50
            elif b_type == 7:
                # SC_PREMOTOR_VECTOR: Robust premotor burst calcium turnover
                calcium[i] += calcium_spike * 0.60
            elif b_type == 8:
                # SC_FIXATION_OPN: Low continuous pacemaker calcium turnover
                calcium[i] += calcium_spike * 0.25
            elif b_type == 9:
                # LHB_ANTIREWARD_BURST: Hyperpolarization-primed T-VSCC + NMDAR rebound burst calcium
                h_t_val = 0.25
                if lhb_state is not None and len(lhb_state) >= 6:
                    if i == idx_lhb_lateral or i == idx_lhb_lateral_r:
                        h_t_val = lhb_state[4]
                    elif i == idx_lhb_medial or i == idx_lhb_medial_r:
                        h_t_val = lhb_state[5]
                    else:
                        h_t_val = 0.5 * (lhb_state[4] + lhb_state[5])
                if h_t_val > 0.35:
                    calcium[i] += calcium_spike * (0.60 + (0.75 * h_t_val))
                else:
                    calcium[i] += calcium_spike * 0.30
            elif b_type == 10:
                # UBC_GRANULE_BASIS: Granular temporal basis calcium influx
                calcium[i] += calcium_spike * 0.40
            elif b_type == 11:
                # PURKINJE_DUAL_SPIKE: Pacemaker calcium influx
                calcium[i] += calcium_spike * 0.35
            elif b_type == 12:
                # DCN_VESTIBULAR_COMPARATOR: Deep cerebellar nuclei comparator calcium
                calcium[i] += calcium_spike * 0.40
            elif b_type == 13:
                # RENSHAW_INTERNEURON: Fast-spiking recurrent collateral calcium influx
                calcium[i] += calcium_spike * 0.45
            elif protected_nodes_mask[i] or i == idx_hunger_hypothalamus or i == idx_sated or i == idx_stomach_cramp:
                # Primary Sensory Transducers, Interoceptors & Neuromuscular Motor Actuators: Low continuous calcium turnover preventing excitotoxic apoptotic cascade
                calcium[i] += calcium_spike * 0.20
            else:
                calcium[i] += calcium_spike

        if b_type == 13:
            # Slow 3a:2b nAChR (tau2=124.8ms) / NMDAR spillover envelope on Renshaw interneurons
            calcium[i] *= min(0.95, calcium_decay + 0.06)
        else:
            calcium[i] *= calcium_decay 

        # RETROGRADE GAS MESSENGER: NITRIC OXIDE (nNOS) KINETICS
        # Neuronal Nitric Oxide Synthase (nNOS) is Ca2+/calmodulin-dependent.
        # Strong postsynaptic activation and Ca2+ influx synthesizes gaseous NO,
        # which diffuses retrogradely to scale presynaptic transmitter release on subsequent passes.
        if nitric_oxide is not None:
            # Rapid oxidative gas clearance (t_1/2 ~ 2-3 frames)
            nitric_oxide[i] *= 0.70
            if activations[i] > 0.0 and calcium[i] > 0.0:
                nos_synthesis = 0.35 * activations[i] * (calcium[i] / (calcium[i] + 0.40))
                if b_type == 6:
                    # SC_WFV_LOOMING: Enhanced nNOS expression in tectal looming detectors
                    nos_synthesis *= 1.5
                elif b_type == 10:
                    # UBC_GRANULE_BASIS: High nNOS expression in granular parallel fibre basis
                    nos_synthesis *= 1.4
                nitric_oxide[i] = min(1.0, nitric_oxide[i] + nos_synthesis)

        # RETROGRADE LIPID MESSENGER: 2-ARACHIDONOYLGLYCEROL (2-AG) ENDOCANNABINOID KINETICS
        # On-demand postsynaptic synthesis catalyzed by PLCbeta and DAGLalpha (Gene 20).
        # Rapid enzymatic hydrolysis by presynaptic and astrocytic MAGL (Gene 21).
        # In ventral-horn spinal/motor domains, presynaptic MAGL is sparse (cleared more slowly via
        # astroglial MAGL/ABHD6/FAAH) and motor 2-AG recruits perisynaptic astroglial CB1R -> IP3.
        if ecb_2ag is not None:
            is_spinal_d2 = motor_domain_mask[d] or is_spinal_domain[d]
            eff_magl_decay = (0.40 * p_magl_decay) if is_spinal_d2 else p_magl_decay
            ecb_2ag[i] *= (1.0 - eff_magl_decay)
            # Postsynaptic on-demand synthesis upon depolarization and calcium influx
            # Gq/11-coupled 5-HT2A & OXTR activation amplifies PLCbeta -> DAG -> 2-AG mobilization
            oxt_ecb_boost = (0.35 * oxytocin[d]) if (oxytocin is not None and oxytocin[d] > 0.05 and (is_dg_domain[d] or is_intero_domain[d] or node_signs[i] > 0)) else 0.0
            ca_ecb_thresh = 0.08 if is_spinal_d2 else 0.12
            if activations[i] > 0.0 and calcium[i] > ca_ecb_thresh:
                dagl_synth = p_dagl_rate * (1.0 + (0.30 * o_5ht2a[d]) + oxt_ecb_boost) * activations[i] * ((calcium[i] - ca_ecb_thresh) / (calcium[i] + 0.35))
                if is_spinal_d2:
                    # Basal tonic + Gq (5-HT2A) PLCbeta coincidence tone on spinal motoneurons/CPGs
                    dagl_synth += 0.008 * p_dagl_rate * (1.0 + (0.40 * o_5ht2a[d]))
                ecb_2ag[i] = min(1.0, ecb_2ag[i] + dagl_synth)
                # Astrocytic IP3 / ANLS Lactate recruitment via perisynaptic astroglial CB1 receptors
                # Mammalian ventral-horn astrocytes couple motor 2-AG strongly to IP3 -> ATP/A1R DSE
                if domain_ip3 is not None:
                    ip3_ecb_gain = 0.012 if motor_domain_mask[d] else 0.005
                    domain_ip3[d] = min(2.0, domain_ip3[d] + (ip3_ecb_gain * ecb_2ag[i]))
                    if domain_lactate is not None and domain_ip3[d] > 0.1:
                        domain_lactate[d] = min(5.0, domain_lactate[d] + (0.002 * domain_ip3[d]))
            elif oxt_ecb_boost > 0.0:
                # Oxytocin receptor stimulation alone mobilizes basal endocannabinoid tone in social/reward hubs
                ecb_2ag[i] = min(1.0, ecb_2ag[i] + (0.015 * oxt_ecb_boost))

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
            if b_type == 3:
                # MOSSY FIBER PRESYNAPTIC DETONATION (Tsodyks-Markram Short-Term Facilitation)
                # Baseline release probability is low (U0 approx 0.08)
                # Facilitation is driven by internal presynaptic calcium [Ca2+]d
                u_0 = 0.08
                u_facil = u_0 + (1.0 - u_0) * (calcium[i] / (calcium[i] + 0.45))
                release_attempt = activations[i] * u_facil * vesicles[i]
            elif b_type == 1:
                # Photoreceptor ribbon synapse: non-potentiated continuous tonic release with EAAT5 negative feedback
                release_attempt = activations[i] * vesicle_depletion_rate * vesicles[i]
            elif b_type == 7:
                # SC_PREMOTOR_VECTOR: Short-Term Facilitation (Buildup into Burst)
                # Repetitive premotor drive facilitates release probability
                u_premotor = 0.15 + 0.85 * (calcium[i] / (calcium[i] + 0.35))
                release_attempt = activations[i] * u_premotor * vesicles[i]
            elif b_type == 9:
                # LHB_ANTIREWARD_BURST: High-gain VGLUT2+ burst facilitation onto RMTg and DRN
                u_lhb = min(0.95, vesicle_depletion_rate * (1.40 + 1.40 * calcium[i]))
                release_attempt = activations[i] * u_lhb * vesicles[i]
            elif b_type == 13:
                # RENSHAW_INTERNEURON: Low baseline Pr (U0=0.25) with ~2x Ca2+-driven facilitation
                # scaled by Gene 35 (p_renshaw_gain).
                u_rc = (0.25 + 0.55 * (calcium[i] / (calcium[i] + 0.35))) * p_renshaw_gain
                release_attempt = activations[i] * min(1.0, u_rc) * vesicles[i]
            else:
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

            # Presynaptic alpha2A-AR Gi/o heteroreceptor braking (inhibits CaV2 Prel under NE surge)
            if not protected_nodes_mask[i] and b_type != 1 and b_type != 6 and b_type != 7 and b_type != 9:
                ne_pre_ex = max(0.0, norepinephrine[d] - 0.25)
                if ne_pre_ex > 0.0:
                    a2_pre_occ = (ne_pre_ex * ne_pre_ex) / ((ne_pre_ex * ne_pre_ex) + 0.64)
                    a2_pre_rel = max(0.55, 1.0 - (0.30 * p_alpha2_brake * a2_pre_occ))
                    actual_release *= a2_pre_rel

            fatigue_penalty = max(0.2, 1.0 - (metabolic_waste[i] / p_toxic_thresh))
            signals[i] = (actual_release / max(1e-5, vesicle_depletion_rate)) * node_signs[i] * fatigue_penalty
            vesicles[i] -= actual_release

    # Record current-frame neurotransmitter release into callosal axonal conduction delay ring buffer (Rule 2)
    has_callosal_delay = (signal_history is not None and node_hemisphere is not None and (tau_callosum > 0 or tau_callosum_fast > 0))
    hist_depth = signal_history.shape[0] if signal_history is not None else 1
    if signal_history is not None:
        curr_hist_slot = frames_lived % hist_depth
        for i in range(num_neurons):
            signal_history[curr_hist_slot, i] = signals[i]

    # ====================================================================
    # 2.5 THE AMYGDALA CONFLICT (Norepinephrine vs. Serotonin)
    #     + MODULE A: Pre-Hill Kairomone Habituation & Phasic Coincidence
    #     + MODULE B: Threat-Recession Early Release & Resettable Refractory
    #     + MODULE C: Energy-Urgency Hill (n=4) Veto
    # ====================================================================
    has_bird_odor_state = (bird_odor_state is not None and len(bird_odor_state) >= 16)
    bo_i_surge = 0.0
    bo_novel_side = False
    bo_t_rec = 0.0
    bo_b_bar = 0.0
    if has_bird_odor_state and (not is_asleep):
        bo_x_l = bird_odor_state[0]
        bo_x_r = bird_odor_state[1]
        if bo_x_l <= 0.0:
            bo_x_l = 1.0
        if bo_x_r <= 0.0:
            bo_x_r = 1.0
        bo_cs_l = bird_odor_state[2]
        bo_cs_r = bird_odor_state[3]
        bo_cf_l = bird_odor_state[4]
        bo_cf_r = bird_odor_state[5]
        bo_csa_l = bird_odor_state[6]
        bo_csa_r = bird_odor_state[7]
        bo_prev_raw = bird_odor_state[8]
        bo_b_bar = bird_odor_state[9]
        bo_prev_vis = bird_odor_state[10]
        bo_t_rec = bird_odor_state[11]
        bo_dtheta = bird_odor_state[13]
        bo_last_side = bird_odor_state[14]

        c_l = 0.0
        c_r = 0.0
        if raw_bird_odor is not None and len(raw_bird_odor) >= 2:
            c_l = max(0.0, raw_bird_odor[0])
            c_r = max(0.0, raw_bird_odor[1])
        elif raw_bird_odor is not None and len(raw_bird_odor) == 1:
            c_l = max(0.0, raw_bird_odor[0])
            c_r = c_l

        # mGluRIII presynaptic depression (tau_rec = 2400, k_dep = 0.001, clamped [0.20, 1.0])
        bo_x_l = max(0.20, min(1.0, bo_x_l + ((1.0 - bo_x_l) / 2400.0) - (0.001 * bo_x_l * c_l)))
        bo_x_r = max(0.20, min(1.0, bo_x_r + ((1.0 - bo_x_r) / 2400.0) - (0.001 * bo_x_r * c_r)))

        # Slow raw baseline EMA (alpha_s = 0.0111) & adapted bilateral odor
        alpha_s = 0.0111
        alpha_f = 0.1535
        bo_cs_l += alpha_s * (c_l - bo_cs_l)
        bo_cs_r += alpha_s * (c_r - bo_cs_r)
        c_adap_l = (bo_x_l * c_l) / (0.20 + (0.80 * bo_cs_l))
        c_adap_r = (bo_x_r * c_r) / (0.20 + (0.80 * bo_cs_r))

        if (c_l + c_r) > 1e-9 and bird_sensor_nodes is not None:
            if len(bird_sensor_nodes) >= 1 and 0 <= bird_sensor_nodes[0] < num_neurons:
                inputs[bird_sensor_nodes[0]] = min(1.0, c_adap_l)
            if len(bird_sensor_nodes) >= 2 and 0 <= bird_sensor_nodes[1] < num_neurons:
                inputs[bird_sensor_nodes[1]] = min(1.0, c_adap_r)

        # Dual-EMA band-pass filter on adapted odor
        bo_cf_l += alpha_f * (c_adap_l - bo_cf_l)
        bo_cf_r += alpha_f * (c_adap_r - bo_cf_r)
        bo_csa_l += alpha_s * (c_adap_l - bo_csa_l)
        bo_csa_r += alpha_s * (c_adap_r - bo_csa_r)
        i_o_l = max(0.0, bo_cf_l - bo_csa_l)
        i_o_r = max(0.0, bo_cf_r - bo_csa_r)

        # Unadapted boundary-layer surge bypass
        c_raw_max = max(c_l, c_r)
        d_c_raw = c_raw_max - bo_prev_raw
        if c_raw_max > 0.65 and d_c_raw > 0.02:
            bo_i_surge = min(1.0, ((c_raw_max - 0.65) * 2.5) + (d_c_raw * 6.0))
        elif d_c_raw > 0.06:
            bo_i_surge = min(1.0, d_c_raw * 5.0)

        # Ambient background risk EMA (tau = 1800)
        bo_b_bar += (min(1.0, c_raw_max) - bo_b_bar) / 1800.0

        # Tectal visual looming proxy
        i_vis = min(1.0, lc_tect_int * 2.0) if lc_tect_int > 0.02 else 0.0
        di_vis = i_vis - bo_prev_vis

        c_slow_max = max(bo_cs_l, bo_cs_r)
        surge_l = bo_i_surge if c_l >= c_r else 0.0
        surge_r = bo_i_surge if c_r >= c_l else 0.0
        d_bla_l = max(0.0, i_o_l + surge_l + (0.35 * i_vis) - (0.25 * c_slow_max))
        d_bla_r = max(0.0, i_o_r + surge_r + (0.35 * i_vis) - (0.25 * c_slow_max))
        d_bla = max(d_bla_l, d_bla_r)

        if d_bla_l > 0.02 and 0 <= idx_amygdala_bla < num_neurons:
            v_l = min(1.0, d_bla_l)
            if v_l > inputs[idx_amygdala_bla]:
                inputs[idx_amygdala_bla] = v_l
        if d_bla_r > 0.02 and 0 <= idx_amygdala_bla_r < num_neurons:
            v_r = min(1.0, d_bla_r)
            if v_r > inputs[idx_amygdala_bla_r]:
                inputs[idx_amygdala_bla_r] = v_r

        # Threat recession timer
        if d_c_raw <= 0.0 and di_vis <= 0.0 and bo_i_surge <= 0.0 and d_bla < 0.05:
            bo_t_rec += 1.0
        else:
            bo_t_rec = 0.0

        # Azimuth side-shift detection & relative refractory bump decay (tau = 45 -> *0.9780)
        cur_side = -1.0 if (i_o_l > (i_o_r + 0.02)) else (1.0 if (i_o_r > (i_o_l + 0.02)) else bo_last_side)
        if cur_side != 0.0 and bo_last_side != 0.0 and cur_side != bo_last_side and d_bla > 0.08:
            bo_novel_side = True
        if bo_i_surge > 0.0 or bo_novel_side:
            bo_dtheta = 0.0
        else:
            bo_dtheta *= 0.9780

        bird_odor_state[0] = bo_x_l
        bird_odor_state[1] = bo_x_r
        bird_odor_state[2] = bo_cs_l
        bird_odor_state[3] = bo_cs_r
        bird_odor_state[4] = bo_cf_l
        bird_odor_state[5] = bo_cf_r
        bird_odor_state[6] = bo_csa_l
        bird_odor_state[7] = bo_csa_r
        bird_odor_state[8] = c_raw_max
        bird_odor_state[9] = bo_b_bar
        bird_odor_state[10] = i_vis
        bird_odor_state[11] = bo_t_rec
        bird_odor_state[13] = bo_dtheta
        bird_odor_state[14] = cur_side
        bird_odor_state[15] = d_bla

    cea_activity = 0.0
    if 0 <= idx_amygdala_cea < num_neurons:
        cea_activity = max(activations[idx_amygdala_cea], inputs[idx_amygdala_cea])
    if 0 <= idx_amygdala_cea_r < num_neurons:
        cea_activity = max(cea_activity, max(activations[idx_amygdala_cea_r], inputs[idx_amygdala_cea_r]))

    base_threat = max(cea_activity, pain_signal)
    hunger_level = float(activations[idx_hunger_hypothalamus]) if idx_hunger_hypothalamus >= 0 else 0.0
    stomach_ratio_e = max(0.0, min(1.0, stomach[0] / max(1.0, max_stomach_val)))
    h_urg = 1.0 - stomach_ratio_e
    h4 = h_urg * h_urg * h_urg * h_urg
    v_energy = (h4 / (h4 + 0.26873856)) * 1.26873856
    hunger_inhibition = float(((0.45 * hunger_level) + (0.55 * v_energy)) * hunger_veto_strength)
    effective_threat = max(0.0, base_threat - hunger_inhibition)
    max_bout_ticks = (75.0 * (1.0 - v_energy)) + (12.0 * v_energy)

    # Social Buffering via Oxytocin:
    # Conspecific presence / oxytocin volume bath attenuates perceived threat bilaterally in amygdala
    oxt_cea = 0.0
    if oxytocin is not None:
        if 0 <= idx_amygdala_cea < num_neurons:
            oxt_cea = max(oxt_cea, oxytocin[node_to_domain[idx_amygdala_cea]])
        if 0 <= idx_amygdala_cea_r < num_neurons:
            oxt_cea = max(oxt_cea, oxytocin[node_to_domain[idx_amygdala_cea_r]])
    oxt_buffer = 1.0 / (1.0 + 1.80 * oxt_cea)

    fear_triggered = False
    max_perceived_threat = 0.0
    if effective_threat > 0.1:
        for d in range(num_domains):
            ne_multiplier = 1.0 + (norepinephrine[d] * 0.8)
            # Fisher et al. Corticolimbic Moderation:
            # Postsynaptic 5-HT1A restrains baseline amygdala reactivity, while cortical 5-HT2A
            # exerts top-down threat inhibition strictly moderated by 5-HT1A tone.
            mpfc_2a_brake = 0.35 * mean_cortical_2a * max(0.15, 1.0 - (0.65 * o_5ht1a[d]))
            serotonin_dampener = max(0.20, 1.0 - (0.55 * o_5ht1a[d]) - mpfc_2a_brake)
            perceived_threat = effective_threat * ne_multiplier * serotonin_dampener * oxt_buffer
            if perceived_threat > max_perceived_threat:
                max_perceived_threat = perceived_threat
        
            if perceived_threat > fear_threshold: 
                fear_triggered = True
                is_fear_target = False
                if fear_domains_mask is not None:
                    is_fear_target = fear_domains_mask[d]
                else:
                    if not motor_domain_mask[d]:
                        if neuro_domains_mask[d]:
                            is_fear_target = True
                        else:
                            d_start = domain_offsets[d]
                            d_end = domain_offsets[d + 1]
                            for ptr in range(d_start, d_end):
                                b_type = node_biophysics_type[flat_domains[ptr]]
                                if b_type == 3 or b_type == 4:
                                    is_fear_target = True
                                    break

                if is_fear_target:
                    ambient_gaba[d] = min(10.0, ambient_gaba[d] + 0.5)

    # CeA -> LPGi-GlyT2+ (Crhbp+) Locomotor Arrest vs. Branco dmSC -> dPAG Circa-Strike Flight Veto
    # lc_state[10]: lpgi_freeze_active (0/1)
    # lc_state[11]: lpgi_freeze_bout_timer (0..75f)
    # lc_state[12]: lpgi_freeze_refractory (0..120f)
    # lc_state[13]: lpgi_freeze_last_threat (peak threat at bout start/refractory entry)
    lpgi_freeze_active = False
    if has_freeze_state:
        is_circa_strike = (pain_signal > 0.05) or (lc_tect_int > 0.38)
        was_frozen = (lc_state[10] > 0.5)
        cea_crh_trace = 0.0
        if 0 <= idx_amygdala_cea < num_neurons and node_traces[idx_amygdala_cea] > cea_crh_trace:
            cea_crh_trace = node_traces[idx_amygdala_cea]
        if 0 <= idx_amygdala_cea_r < num_neurons and node_traces[idx_amygdala_cea_r] > cea_crh_trace:
            cea_crh_trace = node_traces[idx_amygdala_cea_r]
        freeze_sustained = fear_triggered or (was_frozen and cea_crh_trace > 0.30)
        bout_t = max(0.0, lc_state[11])
        refrac_t = max(0.0, lc_state[12])
        last_thr = max(0.0, lc_state[13])
        if has_bird_odor_state:
            freeze_init_thresh = min(0.95, fear_threshold + (0.45 * v_energy) + (0.15 * max(0.0, bo_b_bar - 0.50)) + bird_odor_state[13])
            p_trace = max(0.0, bird_odor_state[12])
            if (max_perceived_threat > freeze_init_thresh) and (bo_t_rec < 12.0):
                if max_perceived_threat > p_trace:
                    p_trace = min(1.0, max_perceived_threat)
            if was_frozen and (bo_t_rec < 12.0) and (cea_crh_trace > p_trace):
                p_trace = min(1.0, cea_crh_trace)
            if bo_t_rec >= 12.0:
                p_trace *= 0.65
            else:
                p_trace *= 0.9835
            bo_freeze_init = (max_perceived_threat > freeze_init_thresh)
            bo_freeze_sustained = bo_freeze_init or (was_frozen and p_trace > 0.30 and bo_t_rec < 12.0)

            if is_asleep or frames_lived < int(emb_dur):
                lpgi_freeze_active = False
                bout_t = max(0.0, bout_t - 2.0)
                refrac_t = max(0.0, refrac_t - 1.0)
            else:
                if refrac_t > 0.0:
                    refrac_t = max(0.0, refrac_t - 1.0)
                    if (bo_i_surge > 0.0 or bo_novel_side or (bo_freeze_init and max_perceived_threat >= last_thr + 0.25)) and (not is_circa_strike):
                        refrac_t = 0.0
                if is_circa_strike or (not bo_freeze_sustained):
                    if was_frozen and (bo_t_rec >= 12.0):
                        lpgi_freeze_active = False
                        bout_t = 0.0
                        refrac_t = 9.0
                        bird_odor_state[13] = 0.25
                    else:
                        lpgi_freeze_active = False
                        if bout_t > 0.0:
                            bout_t = max(0.0, bout_t - 2.0)
                elif refrac_t <= 0.0:
                    if bout_t < max_bout_ticks:
                        lpgi_freeze_active = True
                        bout_t += 1.0
                        if max_perceived_threat > last_thr:
                            last_thr = max_perceived_threat
                    else:
                        # Energy-scaled bout cap -> 9f hard refractory + 45f decaying threshold bump
                        lpgi_freeze_active = False
                        bout_t = 0.0
                        refrac_t = 9.0
                        bird_odor_state[13] = 0.25
            bird_odor_state[12] = p_trace
        else:
            if is_asleep or frames_lived < int(emb_dur):
                lpgi_freeze_active = False
                bout_t = max(0.0, bout_t - 2.0)
                refrac_t = max(0.0, refrac_t - 1.0)
            else:
                if refrac_t > 0.0:
                    refrac_t = max(0.0, refrac_t - 1.0)
                    if fear_triggered and (max_perceived_threat >= last_thr + 0.25) and (not is_circa_strike):
                        refrac_t = 0.0
                if is_circa_strike or (not freeze_sustained):
                    lpgi_freeze_active = False
                    if bout_t > 0.0:
                        bout_t = max(0.0, bout_t - 2.0)
                elif refrac_t <= 0.0:
                    if bout_t < 75.0:
                        lpgi_freeze_active = True
                        bout_t += 1.0
                        if max_perceived_threat > last_thr:
                            last_thr = max_perceived_threat
                    else:
                        # 75-frame bout cap -> 120-frame anti-helplessness habituation refractory
                        lpgi_freeze_active = False
                        bout_t = 0.0
                        refrac_t = 120.0
        lc_state[10] = 1.0 if lpgi_freeze_active else 0.0
        lc_state[11] = bout_t
        lc_state[12] = refrac_t
        lc_state[13] = last_thr

    # Basolateral Amygdala (BLA) Spontaneous GABA Release (bilateral):
    # Oxytocin selectively depolarizes fast-spiking interneurons, elevating local GABA release by up to 200%
    if oxytocin is not None:
        d_bla_l = node_to_domain[idx_amygdala_bla] if (0 <= idx_amygdala_bla < num_neurons) else -1
        d_bla_r = node_to_domain[idx_amygdala_bla_r] if (0 <= idx_amygdala_bla_r < num_neurons) else -1
        if d_bla_l >= 0 and oxytocin[d_bla_l] > 0.05:
            ambient_gaba[d_bla_l] = min(10.0, ambient_gaba[d_bla_l] + (0.04 * oxytocin[d_bla_l]))
        if d_bla_r >= 0 and d_bla_r != d_bla_l and oxytocin[d_bla_r] > 0.05:
            ambient_gaba[d_bla_r] = min(10.0, ambient_gaba[d_bla_r] + (0.04 * oxytocin[d_bla_r]))

    noise_multiplier = 1.0 - orexin_level

    # ====================================================================
    # 2.7 & 2.8 RETINOHYPOTHALAMIC TRACT, PRE-VISUAL / TRANS-PALPEBRAL PHOTORECEPTION
    # & THALAMIC IMAGE-FORMING BLINDFOLD
    # ====================================================================
    # Sample non-image-forming irradiance BEFORE thalamic visual blindfolding so closed eyelids
    # still transmit trans-palpebral dawn photons (OD = 2.1 -> ~0.79% raw light onto high-sensitivity
    # M1 ipRGCs) to suppress pineal AANAT/melatonin and phase-advance SCN prior to sunrise awakening,
    # while Section 2.7 zeroes image-forming visual relay ingress into VISUAL_CORTEX_L/R during sleep.
    sum_light = 0.0
    valid_eyes = 0
    if idx_eye_l >= 0 and idx_eye_l < num_neurons:
        if node_biophysics_type[idx_eye_l] == 1:
            for k in range(64):
                n_idx = idx_eye_l + k
                if n_idx < num_neurons and allowed_node_mask[n_idx] and neuron_health[n_idx] > 0.0:
                    sum_light += inputs[n_idx] * neuron_health[n_idx]
                    valid_eyes += 1
        else:
            if allowed_node_mask[idx_eye_l] and neuron_health[idx_eye_l] > 0.0:
                sum_light += inputs[idx_eye_l] * neuron_health[idx_eye_l]
                valid_eyes += 1

    if idx_eye_r >= 0 and idx_eye_r < num_neurons:
        if node_biophysics_type[idx_eye_r] == 1:
            for k in range(64):
                n_idx = idx_eye_r + k
                if n_idx < num_neurons and allowed_node_mask[n_idx] and neuron_health[n_idx] > 0.0:
                    sum_light += inputs[n_idx] * neuron_health[n_idx]
                    valid_eyes += 1
        else:
            if allowed_node_mask[idx_eye_r] and neuron_health[idx_eye_r] > 0.0:
                sum_light += inputs[idx_eye_r] * neuron_health[idx_eye_r]
                valid_eyes += 1

    raw_retinal_light = (sum_light / valid_eyes) if valid_eyes > 0 else 0.0
    if is_asleep:
        # Trans-palpebral eyelid optical bleed (OD = 2.1): permits high-sensitivity M1 ipRGC
        # dawn melatonin suppression without leaking conscious visual imagery into visual cortex.
        eff_sun_sleep = sun_intensity if sun_intensity >= 0.0 else min(1.0, raw_retinal_light * 1.6)
        ambient_irradiance = 0.28 * max(0.0, eff_sun_sleep)
    else:
        if sun_intensity >= 0.0:
            if valid_eyes > 0 and raw_retinal_light > 0.0:
                ambient_irradiance = min(1.0, raw_retinal_light * 1.6) if sun_intensity > 0.0 else 0.0
            elif valid_eyes > 0:
                ambient_irradiance = sun_intensity
            else:
                # Pre-visual extra-ocular dermal/pineal non-visual opsin channel (Tier 0-2)
                ambient_irradiance = 0.65 * sun_intensity
        else:
            ambient_irradiance = raw_retinal_light

    # ipRGC Melanopsin Photic Integration (Slow time-constant filtering of shadow flickers):
    if iprgc_melanopsin is not None:
        iprgc_melanopsin[0] += 0.05 * (ambient_irradiance - iprgc_melanopsin[0])
        current_light = iprgc_melanopsin[0]
    else:
        current_light = ambient_irradiance

    # Biological Phase-Response Curve (PRC):
    # - Dawn / morning / late subjective night (cos >= 0, sin < 0.65): phase-advance toward solar day
    # - Early subjective night (cos < 0, sin < -0.05): phase-delay
    # - Subjective midday & sunset tail: photic DEAD ZONE (eliminates backward dusk pull!)
    rht_gain = 0.50 + (0.50 * m_circ)
    if current_light > 0.40:
        sin_p = math.sin(circadian_phase[0])
        cos_p = math.cos(circadian_phase[0])
        if (cos_p >= 0.0 and sin_p < 0.65) or (cos_p < 0.0 and sin_p < -0.05):
            target_phase = math.pi / 2.0
            phase_error = (target_phase - circadian_phase[0] + math.pi) % (2.0 * math.pi) - math.pi
            circadian_phase[0] = (circadian_phase[0] + phase_error * (0.024 * rht_gain)) % (2.0 * math.pi)
    elif iprgc_melanopsin is not None and sun_intensity == 0.0 and current_light < 0.15:
        # Sustained darkness after melanopsin decay entrains subjective day toward nocturnal phase
        if math.sin(circadian_phase[0]) > 0.0:
            target_phase = 1.5 * math.pi
            phase_error = (target_phase - circadian_phase[0] + math.pi) % (2.0 * math.pi) - math.pi
            circadian_phase[0] = (circadian_phase[0] + phase_error * (0.02 * rht_gain)) % (2.0 * math.pi)

    # Refresh skewed 5-harmonic Process C alerting wave after PRC update
    psi_c = circadian_phase[0] + 1.8305
    c_alert = -(
        0.97 * math.sin(psi_c)
        + 0.22 * math.sin(2.0 * psi_c)
        + 0.07 * math.sin(3.0 * psi_c)
        + 0.03 * math.sin(4.0 * psi_c)
        + 0.001 * math.sin(5.0 * psi_c)
    )
    scn_signal = max(0.0, math.sin(circadian_phase[0]))
    tonic_serotonin = max(current_light, scn_signal) * 0.30
    if 0 <= idx_scn < num_neurons:
        inputs[idx_scn] = scn_signal

    # Section 2.7 Thalamic Sensory Gating (Conscious Image-Forming Visual & Pain Disconnect During Sleep)
    if is_asleep:
        if idx_eye_l >= 0 and idx_eye_l < num_neurons:
            if node_biophysics_type[idx_eye_l] == 1:
                for k in range(64):
                    n_idx = idx_eye_l + k
                    if n_idx < num_neurons:
                        inputs[n_idx] = 0.0
            else:
                inputs[idx_eye_l] = 0.0

        if idx_eye_r >= 0 and idx_eye_r < num_neurons:
            if node_biophysics_type[idx_eye_r] == 1:
                for k in range(64):
                    n_idx = idx_eye_r + k
                    if n_idx < num_neurons:
                        inputs[n_idx] = 0.0
            else:
                inputs[idx_eye_r] = 0.0

        if idx_pain_l >= 0 and idx_pain_l < num_neurons:
            inputs[idx_pain_l] = 0.0
        if idx_pain_r >= 0 and idx_pain_r < num_neurons:
            inputs[idx_pain_r] = 0.0

# ====================================================================
    # 2.9 COROLLARY DISCHARGE & SACCADIC SUPPRESSION
    # ====================================================================
    # Multi-timescale motor-visual suppression:
    # 1. Instantaneous Collicular Efference Copy (cd_suppression):
    #    When motor actuators fire, an ascending inhibitory efference copy
    #    dampens superficial looming tectal excitability (SC_WFV_LOOMING, b_type == 6)
    #    to eliminate false-positive panic triggers from self-generated optic flow.
    #    (Note: Raw photoreceptors b_type == 1 transduce pure photic input without
    #    retino-motor suppression, preserving BBB Rule 9 retinal input isolation).
    # 2. Adaptive Cerebellar Forward Model Cancellation (CARD_CB, c_cb):
    #    When CARD_CB is unlocked and kinematic prediction matches reality (m_prop high),
    #    Purkinje / DCN forward model cancels self-generated sensory reafference on looming
    #    (SC_WFV_LOOMING, b_type == 6) and vestibular comparators (DCN_VESTIBULAR_COMPARATOR, b_type == 12).
    #    When pinned against a wall or obstacle (m_prop -> 0), forward cancellation is withheld immediately,
    #    restoring 100% sensitivity to looming threats and collision forces.
    motor_activity = 0.0
    for d_n in range(num_domains):
        if motor_domain_mask[d_n]:
            m_st = domain_offsets[d_n]
            m_en = domain_offsets[d_n + 1]
            for m_k in range(m_st, m_en):
                idx_n = flat_domains[m_k]
                if protected_nodes_mask[idx_n]:
                    motor_activity += max(abs(activations[idx_n]), min(1.0, calcium[idx_n] / 0.72))
                else:
                    motor_activity += abs(activations[idx_n])

    cd_suppression = min(1.0, motor_activity * 0.15)

    # Cerebellar Predictive Reafference Cancellation (CARD_CB):
    # When CARD_CB is unlocked and kinematic prediction matches reality (m_prop high),
    # Purkinje / DCN forward model cancels self-generated sensory reafference on looming (SC_WFV_LOOMING)
    # and vestibular comparators (DCN_VESTIBULAR_COMPARATOR).
    # When pinned against a wall or obstacle (m_prop -> 0), forward cancellation is withheld immediately,
    # restoring 100% sensitivity to looming threats and collision forces.
    c_cb = 0.0
    m_prop = 1.0
    if cb_state is not None and len(cb_state) >= 12:
        m_prop = cb_state[7]
        dcn_pred = 0.5 * (cb_state[4] + cb_state[5])
        c_cb = max(0.0, min(0.85, p_cb_forward_gain * dcn_pred * m_prop))
        cb_state[10] = c_cb
        # Bergmann Glia wrap factor (W_BG) maintenance:
        stomach_ratio_cb = stomach[0] / max(1.0, max_stomach_val)
        is_stressed_cb = (stomach_ratio_cb < 0.08)
        w_bg_target = 0.40 if is_stressed_cb else 1.0
        cb_state[6] = max(0.10, min(1.0, (cb_state[6] * 0.95) + (0.05 * w_bg_target)))
        # ON-UBC slow mGluR1 depolarizing tail decay (once per hemisphere per tick, tau ~ 19.5 frames)
        cb_state[0] = max(0.0, cb_state[0] * 0.95)
        cb_state[1] = max(0.0, cb_state[1] * 0.95)

# ====================================================================
    # 3. FORWARD PASS (Matrix Multiplication & Spiking Threshold)
    # ====================================================================
    # Stage 1 Embryonic Spontaneous Retinal Waves (Cholinergic SAC bursts pre-eye-opening):
    # Deterministic Lissajous sweep across the 8x8 retinal/SAC grid drives correlated
    # pre-post firing along aligned retinotectal columns (RET -> SAC -> V1 -> SSC -> GEN3)
    # so topographic tracts accumulate STDP tags & retrograde NT_j before Stage 1 Harrowing.
    rw_x_l = 3.5 + (3.2 * math.cos(frames_lived * 0.14))
    rw_y_l = 3.5 + (3.2 * math.sin(frames_lived * 0.14 * 0.73))
    rw_x_r = 3.5 + (3.2 * math.cos((frames_lived * 0.14) + 1.5707963267948966))
    rw_y_r = 3.5 + (3.2 * math.sin(((frames_lived * 0.14) + 1.5707963267948966) * 0.73))

    h_t_lat_start = lhb_state[4] if (lhb_state is not None and len(lhb_state) >= 6) else 0.25
    h_t_med_start = lhb_state[5] if (lhb_state is not None and len(lhb_state) >= 6) else 0.25
    new_ht_lat_sum = 0.0
    new_ht_lat_cnt = 0
    new_ht_med_sum = 0.0
    new_ht_med_cnt = 0

    # Innate NTS / vagal visceral malaise US drive into physical SUBTYPE_ELPBN_CGRP (subtype 14)
    vagal_cramp_us = 0.0
    if 0 <= idx_stomach_cramp < num_neurons and allowed_node_mask[idx_stomach_cramp] and neuron_health[idx_stomach_cramp] > 0.0:
        vagal_cramp_us = max(cramp_drive, max(0.0, min(1.0, inputs[idx_stomach_cramp])))
    elpbn_cgrp_l_now = False
    elpbn_cgrp_r_now = False

    # Precompute 3 Endogenous Domain Metabolic Brakes (Loop 1 Divisive Norm, Loop 2 A1R, Loop 3 K_ATP)
    has_metab_brakes = (domain_metab_state is not None and len(domain_metab_state) >= num_domains)
    dom_div_norm.fill(1.0)
    dom_a1_metab_att.fill(1.0)
    if has_metab_brakes:
        k_atp_base = 1.6 / (1.0 + math.exp((1.0 - 0.55) / 0.08))
        for d_mb in range(num_domains):
            st_mb = domain_offsets[d_mb]
            en_mb = domain_offsets[d_mb + 1] if (d_mb + 1) < len(domain_offsets) else len(flat_domains)
            living_mb = 0
            active_mb = 0
            for k_mb in range(st_mb, en_mb):
                n_mb = flat_domains[k_mb]
                if 0 <= n_mb < num_neurons:
                    if node_biophysics_type[n_mb] == 1:
                        is_photo_domain[d_mb] = True
                    if allowed_node_mask[n_mb] and neuron_health[n_mb] > 0.0:
                        living_mb += 1
                        if activations[n_mb] > 0.0:
                            active_mb += 1
            if (not motor_domain_mask[d_mb]) and (not is_photo_domain[d_mb]):
                # Loop 1: Fast divisive PV+ normalization (p_act > 0.035, gamma=5.5, K=0.06)
                if living_mb > 0:
                    p_act_mb = float(active_mb) / float(living_mb)
                    if p_act_mb > 0.035:
                        exc_mb = p_act_mb - 0.035
                        dom_div_norm[d_mb] = 1.0 + (5.5 * exc_mb / (0.06 + exc_mb))
                # Loop 2: Cooperative Hill (n=2) presynaptic A1R brake (K=0.35)
                a_mb = max(0.0, domain_metab_state[d_mb])
                if a_mb > 0.0:
                    a_sq = a_mb * a_mb
                    dom_a1_metab_att[d_mb] = 1.0 - (a_sq / (a_sq + 0.1225))
                # Loop 3: Astrocyte-lactate K_ATP hyperpolarizing shift (normalized to [0.05, 1.0] vs 1.5 mM baseline)
                if domain_lactate is not None and d_mb < len(domain_lactate):
                    l_norm = min(1.0, max(0.05, domain_lactate[d_mb] / 1.5))
                    k_atp_raw = 1.6 / (1.0 + math.exp((l_norm - 0.55) / 0.08))
                    if k_atp_raw > k_atp_base:
                        dom_k_atp_shift[d_mb] = k_atp_raw - k_atp_base

    # Pre-Section-3 v12 Cognitive Dynamics: M4 encoding/retrieval gate, CA3 divisive norm,
    # Zone 3 crisis flag, and 4x sub-stepped micro-integrator for CARD_COG_DG + CARD_PFC_BG.
    has_cog_v12 = (cog_state is not None and cog_state.shape[0] >= 6)
    is_zone3_crisis = (pain_signal > 0.05) or (lc_tect_int > 0.38)
    if has_lc_state and lc_state[0] > 3.0:
        is_zone3_crisis = True
    mean_ca3_act = 0.0
    ca3_liv_cnt = 0
    cue_food_present = 0.0
    for i_c in range(num_neurons):
        if allowed_node_mask[i_c] and neuron_health[i_c] > 0.0:
            bt_c = node_biophysics_type[i_c]
            if bt_c == 16:
                ca3_liv_cnt += 1
                if activations[i_c] > 0.0:
                    mean_ca3_act += 1.0
            elif bt_c == 6 and activations[i_c] > 0.0:
                cue_food_present = 1.0
            elif protected_nodes_mask[i_c] and inputs[i_c] > 0.12:
                d_ic = node_to_domain[i_c]
                if (not motor_domain_mask[d_ic]) and (not is_vis_domain[d_ic]) and i_c != idx_pain_int and i_c != idx_pain_l and i_c != idx_pain_r:
                    cue_food_present = 1.0
    f_ca3 = (mean_ca3_act / float(ca3_liv_cnt)) if ca3_liv_cnt > 0 else 0.0
    f_ca3_div = 1.0 / (1.0 + (8.4 * f_ca3 * f_ca3))
    m_m4 = min(0.95, 0.85 * p_btsp_m4_gain) if ((not is_asleep) and cue_food_present > 0.5) else 0.0

    # Prepare zero-alloc scratch rows 7..9 for 4x micro-integrator (bit-identical fallback when None)
    if scratch_nf is not None and scratch_nf.shape[0] >= 12:
        ampa_g_fast = scratch_nf[7]; ampa_g_fast.fill(0.0)
        gaba_pv_fast = scratch_nf[8]; gaba_pv_fast.fill(0.0)
        v_fast_buf = scratch_nf[9]; v_fast_buf.fill(0.0)
    else:
        ampa_g_fast = np.zeros(num_neurons, dtype=np.float64)
        gaba_pv_fast = np.zeros(num_neurons, dtype=np.float64)
        v_fast_buf = np.zeros(num_neurons, dtype=np.float64)
    _hipp_pfc_fast_substep(
        num_neurons, node_biophysics_type, allowed_node_mask, neuron_health,
        node_signs, csc_indices, csc_indptr, weights, signals,
        ampa_g_fast, gaba_pv_fast, v_fast_buf, m_m4, f_ca3_div, lpgi_freeze_active,
        is_zone3_crisis, p_wm_glun2b_gain, cog_state, norepinephrine, node_to_domain,
        hipp_pfc_nodes
    )

    # Pre-Section-3: check jaw-grip overload / emergency drop
    if cb_state is not None and len(cb_state) >= 16:
        if cb_state[14] > 0.05 and (is_zone3_crisis or is_asleep):
            cb_state[14] = 0.0

    # Snapshot & clear transient jaw-facilitation input so Pitx2+ writes apply strictly for 1 tick
    bite_input_current = 0.0
    if 0 <= idx_bite < num_neurons:
        bite_input_current = inputs[idx_bite]
        inputs[idx_bite] = 0.0

    for i in range(num_neurons):
        b_type = node_biophysics_type[i]  # <--- Extract biophysical profile
        raw_in_i = bite_input_current if (i == idx_bite) else inputs[i]
        d = node_to_domain[i]
        is_lhb = (
            b_type == 9
            or i == idx_lhb_lateral or i == idx_lhb_medial
            or i == idx_lhb_lateral_r or i == idx_lhb_medial_r
        )
        is_intero = (i == idx_hunger_hypothalamus or i == idx_sated or i == idx_stomach_cramp or i == idx_scn or i == idx_oxytocin_pvn)
        is_sensory = ((protected_nodes_mask[i] and not motor_domain_mask[d]) or is_intero) and not is_lhb
        is_motor = protected_nodes_mask[i] and motor_domain_mask[d]
        is_bla_hub = (
            (idx_amygdala_bla >= 0 and i == idx_amygdala_bla)
            or (idx_amygdala_bla_r >= 0 and i == idx_amygdala_bla_r)
        )
        is_amygdala_hub = (
            is_bla_hub
            or (idx_amygdala_cea >= 0 and i == idx_amygdala_cea)
            or (idx_amygdala_cea_r >= 0 and i == idx_amygdala_cea_r)
        )

        # Analog Photoreceptors (b_type == 1) do not have a refractory lockout period;
        # Spiking sensory, interoceptive, and alpha-motoneuron effectors use drive-modulated refractory intervals for frequency rate-coding.
        if b_type != 1 and refractory_timers[i] > 0:
            continue
        if not allowed_node_mask[i] or neuron_health[i] <= 0.0:
            continue

        # Regional Macro-Anatomical 5-HT1A / 5-HT2A Receptor Density Gradient:
        # - Allocortex (Dentate Gyrus b_type 3 & Hilar Mossy b_type 4): 5-HT1A-dominant behavioral inhibition
        # - Visual / Tectal Columns (is_vis_domain or b_type 6, 7, 8): 5-HT2A-enriched sensory/orienting gain
        # - Associative / Limbic Hidden Cortex: Balanced 5-HT1A AIS gate and 5-HT2A apical gain
        if b_type == 3 or b_type == 4:
            w_1a = 1.35
            w_2a = 0.35
        elif is_vis_domain[d] or b_type == 6 or b_type == 7 or b_type == 8:
            w_1a = 0.85
            w_2a = 1.25
        else:
            w_1a = 1.00
            w_2a = 0.85

        eff_1a = o_5ht1a[d] * w_1a
        eff_2a = o_5ht2a[d] * w_2a
        ais_1a_gate = 0.04 * eff_1a
        oxt_sahp_mod = (0.45 * oxytocin[d]) if (oxytocin is not None and (is_dg_domain[d] or b_type == 3 or b_type == 4)) else 0.0
        sahp_mod = max(0.25, 1.0 - (0.40 * eff_2a) - oxt_sahp_mod)

        # AIS 5-HT1A Gi/o -> GIRK conductance suppresses spontaneous thermal/synaptic noise,
        # while LC tonic exploration mode (1 - lc_p_phasic) widens exploratory behavioral entropy.
        lc_noise_scale = (0.70 + (0.85 * (1.0 - lc_p_phasic))) if has_lc_state else 1.0
        raw_therm = _physio_uniform(rng_state, -0.2, 0.2) if rng_state is not None else np.random.uniform(-0.2, 0.2)
        noise_val = raw_therm * noise_multiplier * max(0.25, 1.0 - (0.55 * eff_1a)) * lc_noise_scale
        
        # Presynaptic A1 receptor dampening (Gi/o-coupled inhibition, native synaptic Hill n_H = 1.52
        # with slow waking PET A1R density upregulation shifting apparent EC50 leftward by up to ~13%)
        ado_d_pos = max(0.0, adenosine_pool[d])
        ado_d_pow = ado_d_pos ** 1.52 if ado_d_pos > 0.0 else 0.0
        a1_val = ado_d_pow / (ado_d_pow + k_a1_eff_pow)
        a1_attenuation = 1.0 - (0.40 * a1_val)
        if a1_receptors is not None:
            a1_receptors[d] = a1_val

        # Müller Glia Direct Optical Waveguiding & Inverted Photoreceptor Dark Current
        if b_type == 1:
            raw_photons = min(1.0, raw_in_i * 1.15)
            eff_photons = raw_photons
            # Constitutive inward dark current maintains depolarized state (1.0) in darkness;
            # Photic stimulation (rhodopsin -> transducin -> PDE -> cGMP hydrolysis) causes graded hyperpolarization.
            signal_in = 1.0 - eff_photons
            if is_embryonic:
                # Spontaneous prenatal retinal wave modulates local 8x8 patch before eye opening
                d_start_rw = domain_offsets[d]
                rel_rw = (i - flat_domains[d_start_rw]) if d_start_rw < len(flat_domains) else (i % 64)
                if rel_rw < 0 or rel_rw >= 64:
                    rel_rw = i % 64
                gx_rw = float(rel_rw % 8)
                gy_rw = float(rel_rw // 8)
                is_right_rw = (node_hemisphere is not None and node_hemisphere[i] > 0) or (idx_eye_r > idx_eye_l and i >= idx_eye_r)
                wx_rw = rw_x_r if is_right_rw else rw_x_l
                wy_rw = rw_y_r if is_right_rw else rw_y_l
                dist2_rw = ((gx_rw - wx_rw) * (gx_rw - wx_rw)) + ((gy_rw - wy_rw) * (gy_rw - wy_rw))
                wave_patch = math.exp(-dist2_rw / 3.2)
                # Localized hyperpolarizing wave crest creates crisp ON/OFF retinotopic contrast
                signal_in = max(0.0, min(1.0, 0.85 - (0.80 * wave_patch)))
        elif b_type == 2 and is_embryonic:
            # Stage II Cholinergic SAC Retinal Wave: correlated local depolarization patch
            d_start_rw = domain_offsets[d]
            rel_rw = (i - flat_domains[d_start_rw]) if d_start_rw < len(flat_domains) else (i % 64)
            if rel_rw < 0 or rel_rw >= 64:
                rel_rw = i % 64
            gx_rw = float(rel_rw % 8)
            gy_rw = float(rel_rw // 8)
            is_right_rw = (node_hemisphere is not None and node_hemisphere[i] > 0) or (idx_eye_r > idx_eye_l and i >= idx_eye_r)
            wx_rw = rw_x_r if is_right_rw else rw_x_l
            wy_rw = rw_y_r if is_right_rw else rw_y_l
            dist2_rw = ((gx_rw - wx_rw) * (gx_rw - wx_rw)) + ((gy_rw - wy_rw) * (gy_rw - wy_rw))
            wave_patch = math.exp(-dist2_rw / 3.2)
            signal_in = ((raw_in_i + noise_val - dom_inhib[d]) * a1_attenuation) + (0.30 * wave_patch)
        elif b_type == 6:
            # Superficial looming/prey detector (sSC): inhibitory corollary discharge and cerebellar
            # forward model dampen self-motion optical slip ONLY in proportion to actual movement
            # (zero suppression at rest or during Stage 1 fetal retinal waves) without blindfolding
            # external food/predator contrast.
            cb_motion_gate = 0.0
            if not is_embryonic and cb_state is not None and len(cb_state) >= 12:
                cb_motion_gate = min(1.0, max(0.0, cb_state[11] / 1.5))
            cd_gate = 0.0 if is_embryonic else cd_suppression
            signal_in = (raw_in_i + noise_val - dom_inhib[d] - (0.18 * cd_gate) - (0.20 * c_cb * cb_motion_gate)) * a1_attenuation
        elif b_type == 12:
            # Deep cerebellar nuclei comparator: cancels expected self-motion vestibular reafference
            signal_in = raw_in_i + noise_val - (0.50 * c_cb)
        elif is_sensory or is_lhb:
            # Primary Sensory, Interoceptive & Epithalamic Hub Transducers: Direct receptor potential
            # and long-range afferent integration exempt from cortical lateral inhibition and baseline noise
            signal_in = raw_in_i
        elif is_motor:
            # Neuromuscular Alpha-Motoneuron Effectors: Exempt from cortical lateral inhibition,
            # presynaptic A1 attenuation, and phantom baseline noise to prevent spontaneous resting twitches
            signal_in = raw_in_i
        elif b_type == 13:
            # Ventral-horn Renshaw interneurons: Exempt from cortical lateral inhibition & phantom
            # baseline noise so resting motor pools are not randomly clamped in the absence of motor drive
            signal_in = raw_in_i
        else:
            signal_in = (raw_in_i + noise_val - dom_inhib[d]) * a1_attenuation
        
        # Retrograde gas messenger (Nitric Oxide) modulation of incoming presynaptic release
        retrograde_gain = 1.0
        if nitric_oxide is not None:
            retrograde_gain += 0.50 * nitric_oxide[i]

        msi_vis_exc = 0.0
        msi_nonvis_exc = 0.0
        transcallosal_ihi = 0.0
        is_spinal_d = motor_domain_mask[d] or is_spinal_domain[d]
        motor_exc_sum = 0.0
        motor_inh_mag = 0.0
        if gaba_b_clamp is not None:
            # Slow metabotropic GABA-B / GIRK decay (tau ~ 6 frames ~ 100 ms; Palmer et al. 2012)
            gaba_b_clamp[i] *= 0.85

        # --- CSC SPARSE MATH: Find all incoming signals 'j' targeted at 'i' ---
        # Hoist postsynaptic invariants once per neuron 'i' and skip silent presynaptic
        # neurons (b_type_j != 1 and sig_j_raw == 0.0) before touching the 10.9 MB weights array.
        has_ecb_i = (ecb_2ag is not None)
        c_2ag_i = ecb_2ag[i] if has_ecb_i else 0.0
        ip3_d_i = domain_ip3[d] if domain_ip3 is not None else 0.0
        dsi_mod_i, dse_mod_i = _compute_ecb_dsi_dse(c_2ag_i, has_ecb_i, is_spinal_d, is_motor, ip3_d_i, a1_val)
        if is_bla_hub:
            ser_syn_gain_i = max(0.42, 1.0 - (0.55 * o_5ht1a_raw[d])) * dom_nmda_epsc_gain[d]
            if oxytocin is not None and oxytocin[d] > 0.05:
                ser_syn_gain_i *= (1.0 / (1.0 + (1.50 * oxytocin[d])))
        elif not is_sensory and not is_motor and not is_lhb:
            ser_syn_gain_i = (1.0 + (0.35 * eff_2a)) * dom_nmda_epsc_gain[d]
        else:
            ser_syn_gain_i = 1.0

        is_vis_i = is_vis_domain[d]
        has_gb_i = (gaba_b_clamp is not None)
        hemi_i = node_hemisphere[i] if has_callosal_delay else 0
        start_ptr = csc_indptr[i]
        end_ptr = csc_indptr[i + 1]
        for ptr in range(start_ptr, end_ptr):
            j = csc_indices[ptr]
            if allowed_node_mask[j] and neuron_health[j] > 0.0:
                b_type_j = node_biophysics_type[j]
                d_src = node_to_domain[j]

                # Rule 2: Deterministic cross-hemispheric axonal conduction delay (tau_callosum)
                sig_j_raw = signals[j]
                is_contra_ji = False
                if has_callosal_delay and (node_hemisphere[j] * hemi_i == -1):
                    is_contra_ji = True
                    is_fast_comm = (b_type == 7 and b_type_j == 7) or (is_spinal_domain[d_src] and is_spinal_d)
                    if not is_fast_comm and splenial_seam_mask is not None:
                        if splenial_seam_mask[i] and splenial_seam_mask[j]:
                            is_fast_comm = True
                    eff_tau = tau_callosum_fast if is_fast_comm else tau_callosum
                    if eff_tau > 0:
                        if frames_lived >= eff_tau:
                            sig_j_raw = signal_history[(frames_lived - eff_tau) % hist_depth, j]
                        else:
                            sig_j_raw = 0.0

                # Fast presynaptic silence skip (analog photoreceptors b_type_j == 1 invert 0.0!)
                if b_type_j != 1 and sig_j_raw == 0.0:
                    continue

                w = weights[j * num_neurons + i]
                if w == 0.0:
                    continue

                # RETINAL GABA_C (GABA_rho) NON-DESENSITIZING PRE-SYNAPTIC SHUNT
                gaba_c_shunt = 1.0
                if is_vis_domain[d_src] or is_vis_i:
                    gaba_c_shunt = 1.0 / (1.0 + (1.5 * ambient_gaba[d_src]))

                if b_type_j == 1:
                    ribbon_gain = 2.4
                    sig_c = max(0.0, min(1.0, sig_j_raw))
                    hc_surround = sig_c
                    if idx_eye_l >= 0 and idx_eye_l <= j < (idx_eye_l + 64):
                        eye_base = idx_eye_l
                    elif idx_eye_r >= 0 and idx_eye_r <= j < (idx_eye_r + 64):
                        eye_base = idx_eye_r
                    else:
                        eye_base = -1
                    if eye_base >= 0:
                        rel_hc = j - eye_base
                        gx_hc = rel_hc % 8
                        gy_hc = rel_hc // 8
                        s_hc = 0.0
                        n_hc = 0
                        if gx_hc > 0:
                            s_hc += max(0.0, min(1.0, signals[j - 1]))
                            n_hc += 1
                        if gx_hc < 7:
                            s_hc += max(0.0, min(1.0, signals[j + 1]))
                            n_hc += 1
                        if gy_hc > 0:
                            s_hc += max(0.0, min(1.0, signals[j - 8]))
                            n_hc += 1
                        if gy_hc < 7:
                            s_hc += max(0.0, min(1.0, signals[j + 8]))
                            n_hc += 1
                        if n_hc > 0:
                            hc_surround = s_hc / float(n_hc)

                    if (i % 2 == 1):
                        dc_on = max(0.0, 1.0 - (sig_c / 0.70))
                        contrast_on = max(0.0, (hc_surround - sig_c) / 0.70)
                        sig_on = (0.35 * dc_on) + (3.50 * contrast_on)
                        signal_in += sig_on * w * ribbon_gain * gaba_c_shunt * retrograde_gain
                    else:
                        contrast_off = max(0.0, (sig_c - hc_surround) / 0.70)
                        sig_off = (0.35 * sig_c) + (3.50 * contrast_off)
                        signal_in += sig_off * w * ribbon_gain * gaba_c_shunt * retrograde_gain
                else:
                    sig_j = sig_j_raw
                    if b_type_j == 3:
                        cleft_zn = abs(sig_j_raw) * vesicular_zinc[j]
                        zn_antagonism = 1.0 / (1.0 + (cleft_zn * 1.8 * dom_nr2a[d]))
                        sig_j = sig_j_raw * zn_antagonism

                    if b_type == 13 and protected_nodes_mask[j] and motor_domain_mask[d_src]:
                        sig_j *= max(0.40, 1.0 - (0.65 * node_traces[j]))

                    if is_vis_domain[d_src]:
                        sig_j *= gaba_c_shunt
                        if b_type_j == 2 and sig_j > 0.0 and node_signs[j] > 0.0:
                            sig_j *= 3.0

                    if node_signs[j] < 0.0:
                        if is_motor:
                            glyr_desens = max(0.80, 1.0 - (0.50 * max(0.0, node_traces[j] - 0.60)))
                            inh_post = sig_j * w * (1.0 + (0.8 * thprog_level)) * dsi_mod_i * glyr_desens
                            motor_inh_mag += abs(inh_post)
                        else:
                            inh_post = sig_j * w * (1.0 + (0.8 * thprog_level)) * dsi_mod_i
                            if b_type == 12 and b_type_j == 11:
                                # Syt7 ultra-fast PC -> DCN depression (2.5 ms premotor vs slower Sox14+ NO)
                                inh_post *= 0.28 if node_signs[i] > 0.0 else 0.55
                            signal_in += inh_post
                        if has_gb_i and is_contra_ji:
                            transcallosal_ihi += abs(inh_post)
                    else:
                        exc_post = sig_j * w * retrograde_gain * dse_mod_i * ser_syn_gain_i
                        if b_type == 16 and b_type_j == 16:
                            exc_post *= max(0.25, 1.0 - (0.70 * m_m4)) * f_ca3_div
                        elif b_type == 17 and b_type_j == 16:
                            exc_post *= max(0.25, 1.0 - (0.70 * m_m4))
                        if is_motor:
                            motor_exc_sum += exc_post
                        else:
                            signal_in += exc_post
                        if has_gb_i and is_contra_ji and b_type == 7 and b_type_j == 7 and exc_post > 0.25:
                            transcallosal_ihi += 0.50 * exc_post
                        if b_type == 7:
                            if is_vis_domain[d_src] or b_type_j == 1 or b_type_j == 2 or b_type_j == 6:
                                msi_vis_exc += exc_post
                            else:
                                msi_nonvis_exc += exc_post

        # Apply Rule 5 Metabotropic Transcallosal GABA-B / GIRK Dendritic Clamp (Palmer et al. 2012)
        if gaba_b_clamp is not None and not is_sensory and not is_motor and not is_lhb:
            if transcallosal_ihi > 0.0:
                gaba_b_clamp[i] = min(1.0, gaba_b_clamp[i] + min(0.70, 0.55 * transcallosal_ihi))
            if gaba_b_clamp[i] > 0.01:
                if signal_in > 0.0:
                    signal_in *= max(0.35, 1.0 - (0.60 * gaba_b_clamp[i]))
                calcium[i] *= max(0.55, 1.0 - (0.35 * gaba_b_clamp[i]))

        # Rule 6: Unihemispheric Slow-Wave Sleep (USWS) cortical delta gating in sleeping hemisphere only
        if domain_hemisphere is not None and (usws_left or usws_right):
            if not is_motor and not is_lhb and b_type != 1 and b_type != 5 and b_type != 8:
                if (usws_left and domain_hemisphere[d] == -1) or (usws_right and domain_hemisphere[d] == 1):
                    signal_in -= 0.35

        if b_type == 7 and msi_vis_exc > 0.01 and msi_nonvis_exc > 0.01:
            # Multisensory Integration (MSI) via Law of Inverse Effectiveness:
            # Deep tectal neurons combine weak cross-modal cues (distant vision + faint smell/touch)
            # superadditively, while compressing high-amplitude point-blank inputs.
            # Delta_V_MSI = k_msi * (I_vis * I_nonvis) / (1.0 + I_vis + I_nonvis)
            superadditive_msi = 1.35 * (msi_vis_exc * msi_nonvis_exc) / (1.0 + msi_vis_exc + msi_nonvis_exc)
            signal_in += superadditive_msi

        # Astrocyte GABA Brake / Depolarizing Growth Switch
        # Note: The Lateral Habenula (is_lhb) is devoid of local GABAergic interneurons;
        # its inhibitory tone is imported strictly via long-range afferents (EPN, VTA, vLGN/IGL).
        gaba_applied = 0.0
        if not is_sensory and not is_motor and not is_lhb and calcium[i] > p_gaba_start:
            gaba_needed = (calcium[i] - p_gaba_start) * p_gaba_mult
            gaba_applied = min(astrocyte_gaba[d], gaba_needed)
            astrocyte_gaba[d] -= gaba_applied

        # ================================================================
        # ONTOGENETIC GABA KINETICS (NKCC1 > KCC2 DEVELOPMENTAL TRAJECTORY)
        # ================================================================
        # Stage 1 Embryonic/Fetal (Frames 0 to emb_dur):
        # High NKCC1 relative to KCC2 maintains elevated [Cl-]i.
        # GABA receptor activation causes Cl- efflux, depolarizing the soma (dV > 0).
        # This acts as an excitatory, trophic growth signal promoting Ca2+ influx & survival.
        # At frame emb_dur, KCC2 upregulation shifts E_Cl negative, transitioning GABA
        # into canonical hyperpolarizing inhibition for Stage 2 & Stage 3.
        tot_gaba = gaba_applied + ambient_gaba[d]
        if is_embryonic:
            stage1_progress = frames_lived / emb_dur
            # Continuous polarity inversion: +1.0 at frame 0 -> 0.0 at midpoint -> -1.0 at emb_dur
            gaba_polarity = 1.0 - (2.0 * stage1_progress)
            if not is_sensory and not is_motor and not is_lhb:
                signal_in += tot_gaba * gaba_polarity
            
            # Trophic somatic growth coupled to depolarizing GABA (VGCC Ca2+ influx & trophic survival)
            if gaba_polarity > 0.0 and tot_gaba > 0.0:
                calcium[i] += min(0.25, tot_gaba * 0.08 * gaba_polarity)
                neuron_health[i] = min(1.0, neuron_health[i] + (0.001 * gaba_polarity))
        else:
            # Stage 2 Juvenile Critical Period & Stage 3 Adult Lifecycle: canonical hyperpolarizing brake
            # 5a,3a-THPROG allosterically modulates GABA_A channels to amplify juvenile inhibitory charge:
            # Interoceptive hypothalamic centers & Basolateral Amygdala (BLA) receive physiological GABAergic inhibition
            if b_type != 1 and (not is_sensory or i == idx_hunger_hypothalamus or i == idx_sated or is_bla_hub) and not is_motor and not is_lhb:
                signal_in -= tot_gaba * gaba_allosteric_mult
        
        # Basal wear & excitotoxicity (amplified by reactive D-serine + extrasynaptic GluN2B glycine spillover)
        metabolic_waste[i] += (p_basal_metab * 0.005)
        if calcium[i] > p_apoptosis_calc:
            excitotox_mult = 1.0
            if domain_d_serine is not None:
                glun2b_frac = 1.0 - (0.65 * dom_nr2a[d])
                gly_d = domain_glycine[d] if domain_glycine is not None else 0.20
                coag_spill = max(0.0, domain_d_serine[d] - 0.60) + (0.80 * max(0.0, gly_d - 0.35) * glun2b_frac)
                excitotox_mult = 1.0 + min(1.5, coag_spill)
            metabolic_waste[i] += (p_excitotox_dmg * excitotox_mult)

        # Single source of truth: Neuromuscular Conductance-Based Perisomatic Shunting & Attenuation
        if is_motor or (idx_bite >= 0 and i == idx_bite):
            # Spinal 5-HT2A phosphorylates KCC2 Ser940 (strengthening inhibitory Cl- driving force),
            # bounded by a strict Cl- load floor (>= 0.70) preventing pathological Cl- inversion.
            cl_load_floor = max(0.70, 1.0 - (0.20 * max(0.0, calcium[i] - 0.80)))
            kcc2_gain = (1.0 + (0.35 * eff_2a)) * cl_load_floor
            inh_eff = motor_inh_mag * kcc2_gain
            g_rem_shunt = 0.80 if is_rem else 0.0
            if idx_bite >= 0 and i == idx_bite:
                # Masticatory jaw motoneuron: perisomatic shunting + CCK satiety attenuation
                signal_in = (signal_in + motor_exc_sum - (0.45 * inh_eff)) / (1.0 + (0.65 * inh_eff) + g_rem_shunt)
                if satiety_cck is not None:
                    signal_in *= max(0.2, 1.0 - (satiety_cck[0] * 0.6))
            else:
                # Locomotor alpha-motoneurons: divisive F-type conductance shunting (-20% to -44% R_in)
                # + saturating 5-HT1A AIS shunting (expands push-pull gain while taming PIC saturation)
                signal_in = (signal_in + motor_exc_sum - (0.45 * inh_eff)) / (1.0 + (0.65 * inh_eff) + (0.65 * o_5ht1a[d]) + g_rem_shunt)

        # Aston-Jones / Cohen Adaptive LC Gain Control (g):
        # Sharpens signal gain in associative / integrative cortex & hippocampus during phasic
        # exploitation (g -> 3.2) and flattens contrast during tonic exploration (g -> 0.35),
        # while shielding primary sensors, photoreceptors, CPG, tectal escape & motor hubs.
        if has_lc_state and not is_sensory and not is_motor and not is_lhb and (b_type == 0 or b_type == 3 or b_type == 4):
            lc_gain_mod = 0.72 + (0.28 * min(3.2, lc_gain_g))
            signal_in *= lc_gain_mod

        # Apply 3 Endogenous Domain Metabolic Brakes (exempt motor & photoreceptor domains)
        if has_metab_brakes and (not is_sensory) and (not is_motor) and (not is_lhb) and (not motor_domain_mask[d]) and (not is_photo_domain[d]):
            if signal_in > 0.0:
                signal_in /= dom_div_norm[d]
            signal_in *= dom_a1_metab_att[d]
            signal_in -= dom_k_atp_shift[d]

        # Record raw somatic driving current for population sparse coding audits
        signals_in[i] = signal_in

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
                    adenosine_pool[d] += (0.055 / float(max(1, dom_active_n[d]))) * tau_i_scale * max(0.15, 1.0 - (adenosine_pool[d] / 120.0))
            else:
                next_activations[i] = 0.0

        elif b_type == 3:
            # --- DENTATE GYRUS GRANULE CELL (DG Sparse Principal Coding) ---
            # Hyperpolarized resting thresholds and extended membrane time constants (tau_m approx 15.1 ms)
            # ADULT-BORN GRANULE CELL (abGC) INTEGRATION:
            # Immature abGCs (resurrected nodes or Stage 2 juvenile cohort in CORE2)
            # exhibit hyper-excitability (threshold scaling ~0.85x to 1.0x vs 1.8x for mature GCs)
            # to encode novel environmental features without catastrophic forgetting of mature GC circuits.
            is_abgc = (resurrected_nodes[i] or (is_juvenile and is_abgc_domain[d]))
            if is_abgc:
                # Immature abGC: hyper-excitable threshold scaling up with D-serine-sculpted maturation
                abgc_scale = 0.85 if resurrected_nodes[i] else (0.85 + (0.95 * dom_nr2a[d]))
                dg_threshold = (p_act_thresh * abgc_scale) + (neuron_fatigue[i] * sahp_mod) + ais_1a_gate
                refr_dg = 1.0 if (is_juvenile or resurrected_nodes[i]) else 2.0
            else:
                # Mature Granule Cell: progressive biophysical membrane maturation
                if is_embryonic:
                    dg_scale = 1.0
                elif is_juvenile:
                    dg_scale = 1.0 + (0.8 * dom_nr2a[d])
                else:
                    dg_scale = 1.8
                dg_threshold = (p_act_thresh * dg_scale) + (neuron_fatigue[i] * sahp_mod) + ais_1a_gate
                refr_dg = 2.0 if (is_embryonic or is_juvenile) else 3.0

            if signal_in > dg_threshold:
                # Defer spike emission, fatigue, adenosine, and GABA release until
                # Section 3.5 resolves domain-local fast-spiking PV+ basket-cell
                # perisomatic shunting (preventing phantom neurotransmitter leak and
                # sequential node-index ordering bias within the 16.6 ms frame).
                # Microscopic 1e-5 thermal ion-channel jitter breaks degenerate ties
                # when synthetic clamps set orexin_level == 1.0 (noise_multiplier == 0).
                dg_jit = _physio_uniform(rng_state, 0.0, 1e-5) if rng_state is not None else np.random.uniform(0.0, 1e-5)
                dg_excess[i] = (signal_in - dg_threshold) + dg_jit
                dg_refr_pending[i] = refr_dg
                next_activations[i] = 0.0
            else:
                next_activations[i] = 0.0

        elif b_type == 4:
            # --- HILAR MOSSY CELL (EIF Dynamics & Adaptive Spike Threshold) ---
            # Exponential Integrate-and-Fire (EIF) dynamics with dynamic adaptive spike thresholds,
            # preventing depolarization block during sensory cascades and driving wide-field basket-cell feedback inhibition
            mc_vt = (p_act_thresh * 1.1) + (neuron_fatigue[i] * 1.2 * sahp_mod) + ais_1a_gate
            # delta_t = 0.20, inv_delta_t = 5.0
            exp_drive = 0.20 * math.exp(min(10.0, (signal_in - mc_vt) * 5.0))
            effective_drive = signal_in + exp_drive
            if effective_drive > (mc_vt + 0.15) or signal_in > mc_vt:
                next_activations[i] = 1.0
                refractory_timers[i] = 1.0
                neuron_fatigue[i] = min(0.7, neuron_fatigue[i] + 0.15)  # Rapid adaptive fatigue prevents depolarization block
                if not is_asleep:
                    adenosine_pool[d] += (0.085 / float(max(1, dom_active_n[d]))) * tau_i_scale * max(0.15, 1.0 - (adenosine_pool[d] / 120.0))
                    # Wide-field basket-cell feedback inhibition across local hilus and Dentate Gyrus domains
                    ambient_gaba[d] = min(10.0, ambient_gaba[d] + 0.15)
                    for d_dg in range(num_domains):
                        if d_dg != d and is_dg_domain[d_dg]:
                            ambient_gaba[d_dg] = min(10.0, ambient_gaba[d_dg] + 0.10)
            else:
                next_activations[i] = 0.0

        elif b_type == 5:
            # --- CPG BURST OSCILLATOR ---
            # Dynamic bursting threshold with rapid onset and slow recovery.
            # Spinal D-serine co-agonism on inhibitory CPG interneurons restrains excessive
            # burst frequency via post-burst adaptation without reducing burst amplitude (1.0).
            # GiA / LPGi-GlyT2+ (Crhbp+) defensive arrest suppresses laminae VII-VIII CPG rhythmogenesis.
            if lpgi_freeze_active:
                next_activations[i] = 0.0
            else:
                cpg_thresh = p_act_thresh + (neuron_fatigue[i] * 1.5)
                if signal_in > cpg_thresh:
                    next_activations[i] = 1.0
                    refractory_timers[i] = 1.0
                    cpg_dser_restraint = 1.0
                    if domain_d_serine is not None and domain_d_serine[d] > 0.25:
                        cpg_dser_restraint = 1.0 + (0.50 * min(1.5, domain_d_serine[d] - 0.25))
                    neuron_fatigue[i] = min(0.8, neuron_fatigue[i] + (0.20 * cpg_dser_restraint))
                else:
                    next_activations[i] = 0.0

        elif b_type == 6:
            # --- SC_WFV_LOOMING (Superficial Wide-Field Vertical Looming Detector) ---
            # Partitioned into:
            # 1. Medial Tectum (mSC, upper visual field, rows 0..3):
            #    Tuned to looming shadow expansion from above (aerial predators / bird attacks).
            #    Supralinear coincidence detection triggers defensive arousal.
            # 2. Lateral Tectum (lSC, lower visual field, rows 4..7):
            #    Tuned to prey / food motion in the horizontal/lower visual field.
            #    Feeds the Pitx2+ crossed orienting and jaw-strike capture circuit.
            m_start = domain_offsets[d]
            m_end = domain_offsets[d + 1] if (d + 1) < len(domain_offsets) else len(flat_domains)
            domain_half = max(1, (m_end - m_start) // 2)
            if node_in_domain_pos is not None:
                local_idx = node_in_domain_pos[i]
            else:
                local_idx = 0
                for k_scan in range(m_start, m_end):
                    if flat_domains[k_scan] == i:
                        local_idx = k_scan - m_start
                        break
            is_medial_sc = (local_idx < domain_half)

            wfv_drive = signal_in
            if signal_in > 0.0:
                if is_medial_sc:
                    # Medial SC: Non-linear dendritic coincidence detection tuned to looming shadow expansion
                    wfv_drive = signal_in * (1.0 + 0.8 * min(2.0, signal_in))
                else:
                    # Lateral SC: High-gain prey feature detection
                    wfv_drive = signal_in * (1.0 + 0.5 * min(1.5, signal_in))

            # Reciprocal LC^TH+ -> dmSC noradrenergic threat sensitization (Li et al., 2018)
            sc_lc_sens = max(0.82, 1.0 - (0.15 * min(1.2, norepinephrine[d]))) if is_medial_sc else 1.0
            wfv_thresh = ((p_act_thresh * 1.1) + (neuron_fatigue[i] * sahp_mod) + ais_1a_gate) * sc_lc_sens
            if wfv_drive > wfv_thresh:
                next_activations[i] = 1.0
                refractory_timers[i] = 1.0
                neuron_fatigue[i] = min(0.6, neuron_fatigue[i] + 0.10)
                if not is_asleep:
                    adenosine_pool[d] += (0.070 / float(max(1, dom_active_n[d]))) * tau_i_scale * max(0.15, 1.0 - (adenosine_pool[d] / 120.0))
                    if is_medial_sc:
                        # Weak, high-failure dmSC -> dPAG synapse (20.3% basal failure) with
                        # Short-Term Facilitation (tau_STF = 15 frames) -> PGi -> LC relay.
                        p_fail_tect = max(0.03, min(0.65, 0.203 * max(0.25, 1.0 - (0.65 * (lc_u_stf - 0.15))) * (1.0 + (0.30 * o_5ht1a[d]))))
                        n_trials_tect = 1 if wfv_drive < (1.25 * wfv_thresh) else min(6, max(1, int(wfv_drive)))
                        n_hits_tect = 0
                        for _kt in range(n_trials_tect):
                            r_tect = _physio_rand(rng_state) if rng_state is not None else np.random.rand()
                            if r_tect >= p_fail_tect:
                                n_hits_tect += 1
                        if n_hits_tect > 0:
                            lc_u_stf = min(1.0, 0.15 + ((lc_u_stf - 0.15) * 0.9355) + (0.35 * (1.0 - lc_u_stf)))
                            tect_epsc = float(n_hits_tect) * 0.14 * lc_u_stf
                            if wfv_drive >= (2.2 * wfv_thresh):
                                lc_tect_int = min(2.0, lc_tect_int + (tect_epsc / float(max(1, domain_half))))
                            if lc_tect_int > 0.045 or wfv_drive > (4.0 * wfv_thresh):
                                tectal_pgi_drive += min(0.80, tect_epsc * 1.50)
                                tectal_urgent_dom[d] = 1
                                # Instantaneous Branco dmSC -> dPAG -| LPGi-Crhbp+ circa-strike flight release
                                if has_freeze_state and (lc_tect_int > 0.38 or wfv_drive > (4.0 * wfv_thresh)):
                                    lpgi_freeze_active = False
                                    lc_state[10] = 0.0
                    else:
                        # Appetitive target salience triggers pre-reward dopamine anticipation
                        dopamine[d] = min(5.0, dopamine[d] + 0.02)
            else:
                next_activations[i] = 0.0

        elif b_type == 7:
            # --- SC_PREMOTOR_VECTOR (Intermediate Buildup & Burst Generator) ---
            # Partitioned into:
            # 1. Medial Premotor Colliculus (mSC premotor, first half of domain):
            #    Defensive escape burst generator (uncrossed flight, avoidance steering).
            # 2. Lateral Premotor Colliculus (lSC Pitx2+ predatory, second half of domain):
            #    Appetitive prey capture (crossed orienting, jaw strike OUT_BITE, Tac1+ analgesia gate).
            m_start = domain_offsets[d]
            m_end = domain_offsets[d + 1] if (d + 1) < len(domain_offsets) else len(flat_domains)
            domain_half = max(1, (m_end - m_start) // 2)
            if node_in_domain_pos is not None:
                local_idx = node_in_domain_pos[i]
            else:
                local_idx = 0
                for k_scan in range(m_start, m_end):
                    if flat_domains[k_scan] == i:
                        local_idx = k_scan - m_start
                        break
            is_pitx2_lateral = (local_idx >= domain_half)

            premotor_thresh = (p_act_thresh * 1.25) + (neuron_fatigue[i] * sahp_mod) + ais_1a_gate
            # Selective fear gating: suppress lSC Pitx2+ prey capture / hunting during acute threat
            # while leaving mSC (SC_MEDIAL_DEFENSE) escape vectors 100% uninhibited.
            if fear_triggered and is_pitx2_lateral:
                premotor_thresh += 0.65
            if signal_in > premotor_thresh:
                next_activations[i] = 1.0
                refractory_timers[i] = 1.0
                neuron_fatigue[i] = min(0.5, neuron_fatigue[i] + 0.08)
                if not is_asleep:
                    adenosine_pool[d] += (0.085 / float(max(1, dom_active_n[d]))) * tau_i_scale * max(0.15, 1.0 - (adenosine_pool[d] / 120.0))
                    if is_pitx2_lateral:
                        # Pitx2+ appetitive burst triggers VTA dopamine reward anticipation
                        # and co-releases Substance P (Tac1+) for predatory analgesia
                        dopamine[d] = min(5.0, dopamine[d] + 0.06)
                        if 0 <= idx_bite < num_neurons and not is_asleep:
                            # Facilitates jaw strike trigger during final approach
                            inputs[idx_bite] = max(inputs[idx_bite], 0.30)
                    else:
                        # Medial escape burst recruits PGi -> LC emergency arousal
                        tectal_pgi_drive += min(0.60, 0.25 * lc_u_stf)
                        tectal_urgent_dom[d] = 1
            else:
                next_activations[i] = 0.0

        elif b_type == 8:
            # --- SC_FIXATION_OPN (Rostral Fixation / Omnipause Gate Neurons) ---
            # Spontaneous tonic baseline pacemaking during quiet cruising/fixation.
            # Inhibited only when incoming target salience or looming drive overcomes tonic clamp.
            # In the absence of strong hyperpolarizing inhibition (signal_in > -0.25), OPN fires continuously.
            opn_clamp_broken = signal_in < -0.25
            if not opn_clamp_broken and not is_asleep:
                next_activations[i] = 1.0
                refractory_timers[i] = 1.0
                # Tonic pacemakers have negligible spike fatigue to sustain relentless clamping
                neuron_fatigue[i] = 0.0
            else:
                next_activations[i] = 0.0

        elif b_type == 9:
            # --- LHB_ANTIREWARD_BURST (Lateral Habenula Tri-Modal Pacemaker & Rebound Bursting) ---
            # 1. Astrocytic Kir4.1 extracellular [K+]o buffering lowers E_K, hyperpolarizing the soma
            #    to de-inactivate low-threshold T-type Ca2+ channels (T-VSCCs / CaV3).
            kir41_hyperclear = 0.0
            if domain_potassium is not None:
                kir41_hyperclear = max(0.0, min(1.0, (4.0 - domain_potassium[d]) / 1.4))
            if lhb_state is not None and len(lhb_state) >= 6 and lhb_state[3] > 0.30:
                kir41_hyperclear = max(kir41_hyperclear, min(1.0, lhb_state[3] * 0.50))

            # 2. Hyperpolarization-First T-VSCC De-inactivation (h_T)
            if i == idx_lhb_lateral or i == idx_lhb_lateral_r:
                h_t = h_t_lat_start
            elif i == idx_lhb_medial or i == idx_lhb_medial_r:
                h_t = h_t_med_start
            else:
                h_t = 0.5 * (h_t_lat_start + h_t_med_start)

            is_reward_silenced = is_rewarded_now or (is_avoidance_relief and (i == idx_lhb_lateral or i == idx_lhb_lateral_r))
            if is_reward_silenced:
                # Physiological VTA -> LHb reward suppression & safety relief relax h_T smoothly without rebound
                h_t = max(0.15, h_t * 0.85)
            elif kir41_hyperclear > 0.0:
                neg_mag = min(1.0, max(0.0, -signal_in))
                h_t = min(1.0, (h_t * 0.90) + (0.45 * kir41_hyperclear) + (0.35 * neg_mag))
            elif signal_in < -0.35:
                h_t = min(0.40, (h_t * 0.92) + (0.15 * min(1.0, (-signal_in) - 0.35)))
            else:
                h_t = max(0.15, h_t * 0.88)

            # 3. Intrinsic HCN Tonic Pacemaker & Retinohabenular (ipRGC / SCN) Photic Resilience Suppression
            photic_drive = max(current_light, scn_signal)
            photic_inhib = photic_drive * (0.22 if (i == idx_lhb_medial or i == idx_lhb_medial_r) else 0.14)
            tonic_drive = (0.12 - photic_inhib) if not is_asleep else -0.10

            # 4. Presynaptic 5-HT1B Resilience Brake vs. Postsynaptic 5-HT2C/TRP Depolarization
            ser_mod = 1.0
            ser_depol = 0.0
            if 0.15 <= serotonin[d] <= 0.90:
                ser_mod = 0.80
            elif serotonin[d] > 1.80:
                ser_depol = min(0.35, 0.18 * (serotonin[d] - 1.80))

            pos_drive = max(0.0, signal_in) * ser_mod
            neg_drive = min(0.0, signal_in)
            rebound_nmda = (0.38 * h_t) if (h_t > 0.35 and (pos_drive > 0.05 or kir41_hyperclear > 0.15) and neg_drive > -0.15) else 0.0
            lhb_total_drive = pos_drive + neg_drive + tonic_drive + rebound_nmda + ser_depol
            lhb_thresh = max(0.12, (p_act_thresh * 0.55) - (0.18 * h_t) + (neuron_fatigue[i] * 0.30))

            if lhb_total_drive > lhb_thresh and not is_asleep:
                next_activations[i] = 1.0
                if h_t > 0.35 and (pos_drive > 0.10 or kir41_hyperclear > 0.15):
                    # High-frequency T-VSCC + NMDAR Rebound Burst Mode (1-frame refractory prevents 60Hz lockup)
                    refractory_timers[i] = 1.0
                    neuron_fatigue[i] = min(0.35, neuron_fatigue[i] + 0.03)
                    if kir41_hyperclear <= 0.15:
                        h_t = max(0.15, h_t * 0.55)
                else:
                    # Baseline Tonic Pacemaker Mode (~10 Hz at 60 FPS)
                    refractory_timers[i] = 5.0
                    neuron_fatigue[i] = min(0.25, neuron_fatigue[i] + 0.01)
                if not is_asleep:
                    adenosine_pool[d] += (0.055 / float(max(1, dom_active_n[d]))) * tau_i_scale * max(0.15, 1.0 - (adenosine_pool[d] / 120.0))
            else:
                next_activations[i] = 0.0

            if i == idx_lhb_lateral or i == idx_lhb_lateral_r:
                new_ht_lat_sum += h_t
                new_ht_lat_cnt += 1
            elif i == idx_lhb_medial or i == idx_lhb_medial_r:
                new_ht_med_sum += h_t
                new_ht_med_cnt += 1

        elif b_type == 10:
            # --- UBC_GRANULE_BASIS (Unipolar Brush Cell / Granule Cell Basis) ---
            # Even nodes: ON-UBC with slow mGluR1 depolarizing tail (~20 frames)
            # Odd nodes: OFF-UBC / GrC with mGluR2 -> GIRK hyperpolarizing pause
            is_on_ubc = (i % 2 == 0)
            if node_hemisphere is not None and node_hemisphere[i] != 0:
                side = 0 if node_hemisphere[i] < 0 else 1
            else:
                side = 0 if (i % 2 == 0) else 1
            if is_on_ubc:
                slow_basis = cb_state[side] if (cb_state is not None and len(cb_state) >= 12) else 0.0
                ubc_drive = signal_in + (0.35 * slow_basis)
                ubc_thresh = (p_act_thresh * 0.85) + (neuron_fatigue[i] * sahp_mod) + ais_1a_gate
                if ubc_drive > ubc_thresh and not is_asleep:
                    next_activations[i] = 1.0
                    refractory_timers[i] = 1.0
                    neuron_fatigue[i] = min(0.40, neuron_fatigue[i] + 0.04)
                    if cb_state is not None and len(cb_state) >= 12:
                        cb_state[side] = min(1.5, cb_state[side] + 0.18)
                else:
                    next_activations[i] = 0.0
            else:
                ubc_drive = signal_in - (0.30 * ambient_gaba[d])
                ubc_thresh = (p_act_thresh * 0.95) + (neuron_fatigue[i] * sahp_mod) + ais_1a_gate
                if ubc_drive > ubc_thresh and not is_asleep:
                    next_activations[i] = 1.0
                    refractory_timers[i] = 1.0
                    neuron_fatigue[i] = min(0.45, neuron_fatigue[i] + 0.05)
                else:
                    next_activations[i] = 0.0

        elif b_type == 11:
            # --- PURKINJE_DUAL_SPIKE (Purkinje Dual-Spike Projection Neurons) ---
            # 1) Complex Spike (CS) triggered by ipsilateral climbing fiber (IO_CLIMBING)
            #    (with contralateral cross-talk when Bergmann Glia wrap factor cb_state[6] < 0.60)
            # 2) Simple-Spike (SS) intrinsic pacemaking modulated by PF drive and MLI GABA
            if node_hemisphere is not None and node_hemisphere[i] != 0:
                is_left_pc = (node_hemisphere[i] < 0)
            else:
                is_left_pc = ((i % 2) == 0)
            io_node = idx_io_climbing_l if is_left_pc else idx_io_climbing_r
            contra_io = idx_io_climbing_r if is_left_pc else idx_io_climbing_l

            cf_drive = 0.0
            if 0 <= io_node < num_neurons:
                cf_drive = max(activations[io_node], max(0.0, inputs[io_node]))
            if cb_state is not None and len(cb_state) >= 12 and cb_state[6] < 0.60:
                if 0 <= contra_io < num_neurons:
                    cf_drive += (0.60 - cb_state[6]) * max(activations[contra_io], max(0.0, inputs[contra_io]))

            is_aldoc = is_aldoc_domain[d]
            if cf_drive > 0.25 and not is_asleep:
                # All-or-none Complex Spike:
                next_activations[i] = 1.0
                refractory_timers[i] = 6.0  # Clamps Purkinje firing to 1-2 Hz CS rate
                cs_surge = calcium_spike * (0.80 if is_aldoc else 1.50)
                calcium[i] += cs_surge
                neuron_fatigue[i] = min(0.60, neuron_fatigue[i] + 0.15)
                if ecb_2ag is not None:
                    ecb_2ag[i] = min(1.0, ecb_2ag[i] + 0.40)
            else:
                # High-frequency Simple-Spike pacemaking:
                ss_pacemaker = 0.62 + 0.08 * math.sin(frames_lived * 0.35)
                ss_drive = signal_in + ss_pacemaker - (0.40 * ambient_gaba[d])
                ss_thresh = (p_act_thresh * 0.70) + (neuron_fatigue[i] * 0.50 * sahp_mod)
                if ss_drive > ss_thresh and not is_asleep:
                    next_activations[i] = 1.0
                    refractory_timers[i] = 1.0
                    neuron_fatigue[i] = min(0.35, neuron_fatigue[i] + 0.02)
                else:
                    next_activations[i] = 0.0

        elif b_type == 12:
            # --- DCN_VESTIBULAR_COMPARATOR (Deep Cerebellar & Sox14+ Nucleo-Olivary Neurons) ---
            # Constitutive NALCN-like tonic cation inward pacemaker prevents 0 Hz silence under adult PC GABA,
            # while Syt7 fast depression allows phasic modulation and post-inhibitory rebound.
            if node_hemisphere is not None and node_hemisphere[i] != 0:
                is_left_dcn = (node_hemisphere[i] < 0)
            else:
                is_left_dcn = ((i % 2) == 0)
            side_dcn = 4 if is_left_dcn else 5
            is_sox14_no = (node_signs[i] < 0.0)
            nalcn_drive = 0.32 if is_sox14_no else 0.42
            dcn_drive = signal_in + nalcn_drive - (0.25 * neuron_fatigue[i])
            dcn_thresh = (p_act_thresh * 0.50) + (0.08 if is_sox14_no else 0.0)
            if dcn_drive > dcn_thresh and not is_asleep:
                next_activations[i] = 1.0
                refractory_timers[i] = 1.0
                neuron_fatigue[i] = min(0.35, neuron_fatigue[i] + (0.02 if is_sox14_no else 0.03))
                if cb_state is not None and len(cb_state) >= 12:
                    cb_state[side_dcn] = min(1.5, (cb_state[side_dcn] * 0.94) + (0.08 * m_prop))
                if m_prop > 0.50 and (not is_sox14_no):
                    dopamine[d] = min(5.0, dopamine[d] + (0.008 * m_prop))
            else:
                next_activations[i] = 0.0
                if cb_state is not None and len(cb_state) >= 12:
                    cb_state[side_dcn] = max(0.10, cb_state[side_dcn] * 0.98)
            if is_sox14_no and cb_state is not None and len(cb_state) >= 14:
                no_slot = 12 if is_left_dcn else 13
                cb_state[no_slot] = (0.75 * cb_state[no_slot]) + (0.25 * next_activations[i])

        elif b_type == 13:
            # --- RENSHAW_INTERNEURON (Ventral-Horn Recurrent Negative Feedback) ---
            # Opposing monoaminergic gain switch:
            # - Serotonin (5-HT2A) ENHANCES Renshaw stabilization (pairing PIC boost with damping brake)
            # - Noradrenaline (LC/NE) SUPPRESSES Renshaw braking (releasing peak escape/sprint thrust)
            # - REM sleep suppresses 85% of Renshaw activity while direct GiV shunting clamps alpha-MNs
            rc_5ht_boost = 1.0 + (0.55 * eff_2a)
            rc_ne_brake = max(0.30, 1.0 - (0.60 * min(1.0, max(0.0, norepinephrine[d] - 0.20))))
            rc_rem_gate = 0.15 if is_rem else 1.0
            rc_drive = signal_in * rc_5ht_boost * rc_ne_brake * rc_rem_gate * p_renshaw_gain
            signals_in[i] = rc_drive
            rc_thresh = 0.18 + (neuron_fatigue[i] * 0.20)
            if rc_drive > rc_thresh and not is_asleep:
                next_activations[i] = 1.0
                refractory_timers[i] = 1.0
                neuron_fatigue[i] = min(0.30, neuron_fatigue[i] + 0.025)
                adenosine_pool[d] += (0.055 / float(max(1, dom_active_n[d]))) * tau_i_scale * max(0.15, 1.0 - (adenosine_pool[d] / 120.0))
            else:
                next_activations[i] = 0.0

        elif b_type >= 14 and b_type <= 26:
            # --- v12 HIPPOCAMPAL LOOP (14..18), MPFC/MD (19..20), STRIATUM/BG (21..24), INSULA/PBN (25), TRIGEMINAL_GRIP (26) ---
            fast_drive = (v_fast_buf[i] if v_fast_buf is not None else 0.0)
            tot_drive = signal_in + (0.45 * fast_drive)
            eff_v12_thresh = (p_act_thresh * 0.72) + (neuron_fatigue[i] * sahp_mod)

            if has_cog_v12 and (b_type == 19 or b_type == 20):
                # mPFC <-> MD slow GluN2B (tau=330ms -> alpha=0.9508) & STSP backup (tau=2.0s -> alpha=0.9917)
                if is_zone3_crisis or is_asleep or norepinephrine[d] > 0.55:
                    cog_state[3, i] *= 0.15
                    cog_state[4, i] *= 0.25
                else:
                    ne_d = norepinephrine[d]
                    g_a2a = (1.0 + (0.45 * p_wm_glun2b_gain)) if (0.08 <= ne_d <= 0.52) else 1.0
                    tot_drive += (cog_state[3, i] * g_a2a) + (0.35 * cog_state[4, i])
                    # Preserve working-memory goal across Zone 2 recoverable freeze
                    if lpgi_freeze_active:
                        cog_state[3, i] = max(cog_state[3, i] * 0.985, cog_state[3, i])
                        cog_state[4, i] = max(cog_state[4, i] * 0.995, cog_state[4, i])
                    else:
                        cog_state[3, i] *= 0.9508
                        cog_state[4, i] *= 0.9917

            if b_type == 16 and has_cog_v12:
                # CA3 assembly SFA decay (alpha=0.965) prevents single-assembly SWR lock
                cog_state[2, i] *= 0.965
                tot_drive *= max(0.20, 1.0 - (0.60 * cog_state[2, i]))
                if is_nrem and cog_state[1, i] > 0.25:
                    tot_drive += 0.20 * cog_state[1, i]

            if b_type == 25 and node_subtype_id is not None and node_subtype_id[i] == 14 and vagal_cramp_us > 0.20:
                # Innate vagal/NTS visceral US drive excites physical elPBN CGRP+ projection neurons
                tot_drive += 0.85 * vagal_cramp_us

            if b_type == 26 and cb_state is not None and len(cb_state) >= 16:
                # MesV jaw-load carry latch (5-HT2A/alpha1 PIC) + Su5 overload brake
                jaw_load = cb_state[14]
                if jaw_load > 0.05 and (not is_zone3_crisis) and (not is_asleep):
                    if node_signs[i] > 0.0:
                        if jaw_load <= 0.85:
                            pic_boost = 0.25 * (1.0 + (0.65 * o_5ht2a[d]) + (0.35 * min(1.0, norepinephrine[d])))
                            tot_drive += pic_boost * jaw_load
                    elif jaw_load > 0.85:
                        tot_drive += 0.85 * (jaw_load - 0.50)

            fired_v12 = (tot_drive > eff_v12_thresh) and (not (is_asleep and b_type != 16 and b_type != 17 and b_type != 18))
            if fired_v12:
                next_activations[i] = 1.0
                refractory_timers[i] = 1.0
                neuron_fatigue[i] = min(0.40, neuron_fatigue[i] + 0.03)
                if has_cog_v12:
                    if b_type == 15 or b_type == 16:
                        cog_state[0, i] = min(1.0, (0.9934 * cog_state[0, i]) + 0.18)
                    if b_type == 16 or b_type == 17:
                        if (not is_asleep) and (dopamine[d] > 0.05 or abs(signal_in) > 0.40):
                            cog_state[1, i] = min(1.0, max(cog_state[1, i], 0.45 + (0.35 * min(1.0, dopamine[d]))))
                    if (b_type == 19 or b_type == 20) and (not is_zone3_crisis) and (not is_asleep):
                        cog_state[3, i] = min(1.2, cog_state[3, i] + (0.28 * p_wm_glun2b_gain))
                        cog_state[4, i] = min(1.0, cog_state[4, i] + 0.18)
                    if b_type == 25:
                        sub_i_25 = node_subtype_id[i] if node_subtype_id is not None else 0
                        if sub_i_25 == 14:
                            h_pbn = node_hemisphere[i] if node_hemisphere is not None else 0
                            if h_pbn <= 0:
                                elpbn_cgrp_l_now = True
                            if h_pbn >= 0:
                                elpbn_cgrp_r_now = True
                        elif node_signs[i] > 0.0 and (not is_asleep) and (0 <= idx_bite < num_neurons) and activations[idx_bite] > 0.20:
                            cck_now_25 = satiety_cck[0] if satiety_cck is not None else 0.0
                            nutr_conf_25 = min(1.0, cck_now_25 * 3.0) * min(1.0, max(0.0, dopamine[d]) * 25.0)
                            if nutr_conf_25 > 0.50:
                                cog_state[5, i] *= max(0.10, 1.0 - (0.85 * nutr_conf_25))
                            nov_gate_25 = max(0.005, 1.0 - (0.995 * nutr_conf_25))
                            cog_state[5, i] = min(1.0, cog_state[5, i] + (0.85 * acetylcholine[d] * nov_gate_25))
                if b_type == 26 and cb_state is not None and len(cb_state) >= 16 and cb_state[14] > 0.05:
                    if node_signs[i] > 0.0 and (not is_zone3_crisis) and 0 <= idx_bite < num_neurons and cb_state[14] <= 0.85:
                        inputs[idx_bite] = max(inputs[idx_bite], 0.45)
            else:
                next_activations[i] = 0.0
                if has_cog_v12 and (b_type == 15 or b_type == 16):
                    cog_state[0, i] *= 0.9934
                if has_cog_v12 and (b_type == 16 or b_type == 17):
                    cog_state[1, i] *= 0.9992

        else:
            # --- CANONICAL LEAKY INTEGRATE-AND-FIRE (b_type == 0) ---
            if is_amygdala_hub:
                effective_thresh = 0.15
            elif is_sensory:
                effective_thresh = 0.05
            elif is_motor:
                effective_thresh = 0.15 + (neuron_fatigue[i] * 0.25)
            else:
                effective_thresh = p_act_thresh + (neuron_fatigue[i] * sahp_mod) + ais_1a_gate

            if signal_in > effective_thresh:
                next_activations[i] = 1.0
                # Sensory, interoceptive, and alpha-motoneuron units rate-code via drive-modulated refractory intervals;
                # Inhibitory interneurons transition to fast-spiking precision in adulthood.
                if is_sensory:
                    # Stochastic dithered rate-coding preserves continuous stereo contrast across [0.05, 1.0]
                    # without integer-bin dead zones (exact mean ISI = 1 + 6 * (1 - signal_in))
                    raw_skip = 6.0 * (1.0 - min(1.0, max(0.0, signal_in)))
                    base_skip = int(raw_skip)
                    r_skip = _physio_rand(rng_state) if rng_state is not None else np.random.rand()
                    skip_frames = base_skip + (1 if r_skip < (raw_skip - float(base_skip)) else 0)
                    refractory_timers[i] = float(skip_frames + 1) if skip_frames > 0 else 0.0
                elif is_motor:
                    norm_drive = min(1.0, max(0.0, (signal_in - effective_thresh) / 0.90))
                    skip_frames = int(5.99 * (1.0 - norm_drive))
                    refractory_timers[i] = float(skip_frames + 1) if skip_frames > 0 else 0.0
                elif node_signs[i] < 0.0:
                    refractory_timers[i] = 1.0 + (1.0 * thprog_level)
                else:
                    refractory_timers[i] = 2.0 

                if is_motor:
                    neuron_fatigue[i] = min(0.30, neuron_fatigue[i] + 0.02)
                elif not is_sensory:
                    neuron_fatigue[i] = min(0.4, neuron_fatigue[i] + 0.05)
                if not is_asleep and not is_sensory:
                    adenosine_pool[d] += (0.085 / float(max(1, dom_active_n[d]))) * tau_i_scale * max(0.15, 1.0 - (adenosine_pool[d] / 120.0))
            else:
                next_activations[i] = 0.0

    if lhb_state is not None and len(lhb_state) >= 6:
        if new_ht_lat_cnt > 0:
            lhb_state[4] = new_ht_lat_sum / float(new_ht_lat_cnt)
        if new_ht_med_cnt > 0:
            lhb_state[5] = new_ht_med_sum / float(new_ht_med_cnt)

    # Decay labile flavor_tag (cog_state[5]) uniformly across all chemosensory cell types (b_type 0 & 25)
    if has_cog_v12:
        for i_ft in range(num_neurons):
            if cog_state[5, i_ft] > 0.0:
                cog_state[5, i_ft] *= 0.99963

    # ====================================================================
    # 3.5 DENTATE GYRUS SPARSE PRINCIPAL CODING (Domain-Local PV+ Basket Shunting)
    # ====================================================================
    _dg_sparse_shunt_step(
        num_neurons, num_domains, node_biophysics_type, allowed_node_mask, neuron_health,
        node_to_domain, flat_domains, domain_offsets, is_dg_domain,
        dg_excess, dg_refr_pending, next_activations, refractory_timers,
        neuron_fatigue, adenosine_pool, ambient_gaba, is_asleep, dom_active_n, tau_i_scale,
        dg_living_dom, dg_supra_dom, dg_rmax_dom, v_pv_dom
    )

    # ====================================================================
    # 4. SYNAPTIC TAGGING & NEO-HEBBIAN CAPTURE (3-FACTOR PLASTICITY)
    # ====================================================================
    # Anatomically localized chemosensory flavor_tag (cog_state[5]):
    # 1. Restricted strictly to physical chemosensory domains (OLFACTORY_L/R, INSULA_PBN_L/R).
    # 2. Local intra-domain periglomerular lateral inhibition gates out weak distant background plumes.
    # 3. Local post-ingestive CCK x DA confirmation gates out familiar/nutritive safe berries (Latent Inhibition).
    if has_cog_v12 and (not is_asleep) and (0 <= idx_bite < num_neurons) and next_activations[idx_bite] > 0.20:
        cck_now = satiety_cck[0] if satiety_cck is not None else 0.0
        for d_cs in range(num_domains):
            if chemosensory_domains_mask is not None:
                if not chemosensory_domains_mask[d_cs]:
                    continue
            elif motor_domain_mask[d_cs] or is_vis_domain[d_cs] or is_intero_domain[d_cs]:
                continue
            d_s_cs = domain_offsets[d_cs]
            d_e_cs = domain_offsets[d_cs + 1] if (d_cs + 1) < len(domain_offsets) else len(flat_domains)
            dom_max_in = 0.0
            for k_cs in range(d_s_cs, d_e_cs):
                n_cs = flat_domains[k_cs]
                if 0 <= n_cs < num_neurons and allowed_node_mask[n_cs] and neuron_health[n_cs] > 0.0 and protected_nodes_mask[n_cs]:
                    if inputs[n_cs] > dom_max_in:
                        dom_max_in = inputs[n_cs]
            if dom_max_in <= 0.30:
                continue
            nutr_conf = min(1.0, cck_now * 3.0) * min(1.0, max(0.0, dopamine[d_cs]) * 25.0)
            nov_gate = max(0.005, 1.0 - (0.995 * nutr_conf))
            lat_thresh = max(0.30, 0.72 * dom_max_in)
            for k_cs in range(d_s_cs, d_e_cs):
                n_cs = flat_domains[k_cs]
                if 0 <= n_cs < num_neurons and allowed_node_mask[n_cs] and neuron_health[n_cs] > 0.0 and protected_nodes_mask[n_cs]:
                    if inputs[n_cs] >= lat_thresh:
                        if nutr_conf > 0.50:
                            cog_state[5, n_cs] *= max(0.10, 1.0 - (0.85 * nutr_conf))
                        cog_state[5, n_cs] = min(1.0, cog_state[5, n_cs] + (1.20 * acetylcholine[d_cs] * inputs[n_cs] * nov_gate))

    # Endogenous NREM SO-Spindle-SWR Envelope-Hop Consolidation -> p_struct scaffold
    if is_nrem and has_cog_v12 and p_struct is not None:
        infra_wave = 0.25 * (1.0 + math.sin(frames_lived * (2.0 * math.pi / 50.0)))
        if cb_state is not None and len(cb_state) >= 16:
            cb_state[15] = max(0.0, cb_state[15] - 1.0)
            swr_ready = (cb_state[15] <= 0.0)
        else:
            swr_ready = True
        if swr_ready and infra_wave < 0.18:
            best_ca3 = -1
            best_drive = 0.0
            for i_sw in range(num_neurons):
                if allowed_node_mask[i_sw] and neuron_health[i_sw] > 0.0 and node_biophysics_type[i_sw] == 16:
                    d_sw = node_to_domain[i_sw]
                    lac_ok = (domain_lactate is None) or (domain_lactate[d_sw] > 0.28)
                    if lac_ok and acetylcholine[d_sw] < 0.35:
                        dr_sw = cog_state[1, i_sw] * (1.0 - cog_state[2, i_sw])
                        if dr_sw > best_drive:
                            best_drive = dr_sw
                            best_ca3 = i_sw
            if best_ca3 >= 0 and best_drive > 0.25:
                r_swr = _physio_rand(rng_state) if rng_state is not None else np.random.rand()
                if r_swr < min(0.85, best_drive):
                    next_activations[best_ca3] = 1.0
                    cog_state[2, best_ca3] = min(0.95, cog_state[2, best_ca3] + 0.55)
                    d_best = node_to_domain[best_ca3]
                    if domain_lactate is not None:
                        domain_lactate[d_best] = max(0.0, domain_lactate[d_best] - 0.015)
                    adenosine_pool[d_best] = min(120.0, adenosine_pool[d_best] + 0.05)
                    if cb_state is not None and len(cb_state) >= 16:
                        cb_state[15] = 5.0
                    s_ptr_sw = csr_indptr[best_ca3]
                    e_ptr_sw = csr_indptr[best_ca3 + 1]
                    for ptr_sw in range(s_ptr_sw, e_ptr_sw):
                        j_sw = csr_indices[ptr_sw]
                        if allowed_node_mask[j_sw] and neuron_health[j_sw] > 0.0:
                            w_i_sw = best_ca3 * num_neurons + j_sw
                            if weights[w_i_sw] != 0.0:
                                g_ds = (0.5 + 0.5 * domain_d_serine[d_best]) if domain_d_serine is not None else 1.0
                                eta_sw = 0.022 * p_swr_consol_gain * g_ds
                                p_struct[w_i_sw] = np.float32(min(1.0, float(p_struct[w_i_sw]) + eta_sw))
                                if node_biophysics_type[j_sw] == 16:
                                    weights[w_i_sw] *= 0.9997
                                else:
                                    weights[w_i_sw] += (0.008 * p_swr_consol_gain * g_ds) * max(0.0, 1.0 - (abs(weights[w_i_sw]) / 1.20))

    lhb_burst_now = False
    if 0 <= idx_lhb_lateral < num_neurons and next_activations[idx_lhb_lateral] > 0.0:
        if refractory_timers[idx_lhb_lateral] <= 1.5 and dopamine[node_to_domain[idx_lhb_lateral]] < 0.22:
            lhb_burst_now = True
    if 0 <= idx_lhb_lateral_r < num_neurons and next_activations[idx_lhb_lateral_r] > 0.0:
        if refractory_timers[idx_lhb_lateral_r] <= 1.5 and dopamine[node_to_domain[idx_lhb_lateral_r]] < 0.22:
            lhb_burst_now = True
    cramp_now = (0 <= idx_stomach_cramp < num_neurons and inputs[idx_stomach_cramp] > 0.25)

    base_tag_retention = 0.9999 - (0.0004 * nr2a_maturation)
    effective_lr_mult = 1.5 - (0.5 * nr2a_maturation)
    _plasticity_capture_step(
        num_neurons, frames_lived, neuron_health, allowed_node_mask, node_biophysics_type,
        node_to_domain, resurrected_nodes, is_abgc_domain, is_vis_domain, is_aldoc_domain,
        is_spinal_domain, protected_nodes_mask, motor_domain_mask, csr_indices, csr_indptr,
        weights, synaptic_tags, node_signs, activations, calcium, node_traces, refractory_timers,
        dom_nr2a, dom_bcm_theta, dom_dser_syn_occ, o_5ht1a, o_5ht2a, dopamine, serotonin,
        acetylcholine, oxt_metabolite, nitric_oxide, domain_ip3, domain_lactate, domain_d_serine,
        domain_glycine, ecb_2ag, flat_anatomy_mask,
        is_embryonic, is_juvenile, is_asleep, is_rem, worm_lr, p_cb_ltd_gate, p_gaba_start,
        p_istdp_rho0, tonic_serotonin,
        p_struct, cog_state, cb_state, norepinephrine,
        is_amygdala_domain, pain_signal, lhb_burst_now, cramp_now,
        p_btsp_m4_gain, p_aversion_cta_gain, node_hemisphere,
        idx_amygdala_bla, idx_amygdala_bla_r, idx_amygdala_cea, idx_amygdala_cea_r,
        chemosensory_domains_mask, node_subtype_id,
        elpbn_cgrp_l_now, elpbn_cgrp_r_now
    )

    # ====================================================================
    # 5. RETROGRADE TARGET NEUROTROPHIN COMPETITION & WIRING ECONOMY
    # ====================================================================
    competition_active = (frames_lived > (emb_dur + 50.0))
    if scratch_nf is not None:
        retrograde_nt_soma = scratch_nf[4]
        target_nt = scratch_nf[5]
        target_demand = scratch_nf[6]
        if competition_active:
            retrograde_nt_soma.fill(0.0)
            target_nt.fill(0.0)
            target_demand.fill(0.0)
    else:
        retrograde_nt_soma = np.zeros(num_neurons, dtype=np.float64)
        target_nt = np.zeros(num_neurons, dtype=np.float64)
        target_demand = np.zeros(num_neurons, dtype=np.float64)
    if scratch_nb is not None:
        has_outgoing_axon = scratch_nb[0]
        if competition_active:
            has_outgoing_axon.fill(False)
    else:
        has_outgoing_axon = np.zeros(num_neurons, dtype=np.bool_)

    # Precompute Target Neurotrophin Synthesis (NT_j) and Convergent Demand (total_demand_j)
    # Afferents to target j compete for limited retrograde trophic factors.
    # Precomputing outside the presynaptic afferent loop eliminates O(in-degree^2) redundant evaluation.
    check_gm_rmax = (not gm_rmax_enforced) or (frames_lived <= int(emb_dur + 50.0) + 1)
    if competition_active:
        for j in range(num_neurons):
            if neuron_health[j] > 0.0 and allowed_node_mask[j]:
                d_j = node_to_domain[j]
                # Astrocytic 5-HT1A activation stimulates S100B neurotrophic factor release
                target_nt[j] = min(1.0, 0.20 + (0.80 * node_traces[j]) + (0.30 * calcium[j]) + (0.08 * o_5ht1a[d_j]))
        # Contiguous row-major CSR accumulation (ascending k=0..N-1 preserves exact bit-order)
        for k in range(num_neurons):
            if neuron_health[k] > 0.0 and allowed_node_mask[k]:
                tr_k = max(0.01, node_traces[k])
                check_gm_k = check_gm_rmax and (neuron_type[k] == 0)
                row_off_k = k * num_neurons
                csr_start_k = csr_indptr[k]
                csr_end_k = csr_indptr[k + 1]
                for csr_ptr_k in range(csr_start_k, csr_end_k):
                    j = csr_indices[csr_ptr_k]
                    if neuron_health[j] > 0.0 and allowed_node_mask[j]:
                        w_idx_kj = row_off_k + j
                        w_kj = weights[w_idx_kj]
                        if w_kj != 0.0:
                            if check_gm_k and distance_buffer[w_idx_kj] > r_max:
                                weights[w_idx_kj] = 0.0
                            else:
                                target_demand[j] += abs(w_kj) * tr_k

    any_resurrected_this_step = False
    for d_idx in range(len(domain_offsets) - 1):
        start = domain_offsets[d_idx]
        end = domain_offsets[d_idx + 1]
        domain_demand = 0.0
        
        for idx in range(start, end):
            i = flat_domains[idx]
            # Photoreceptor Light-Gated Dark-Current Metabolism (Okawa et al., 2008):
            # Analog photoreceptor ATP burn scales with inward dark current (activations[i])
            # and drops 3x-4x in daylight when photons close cGMP-gated channels, while keeping
            # node_traces[i] active for retinal STDP eligibility and SHY downscaling protection.
            if node_biophysics_type[i] == 1:
                sleep_phot_scale = 0.50 if is_asleep else 1.0
                cell_demand_i = 0.22 * (0.20 + (0.80 * activations[i])) * sleep_phot_scale
            else:
                cell_demand_i = node_traces[i]
            domain_demand += cell_demand_i
            
            if competition_active and allowed_node_mask[i] and neuron_health[i] > 0.0:
                is_gm_i = (neuron_type[i] == 0)
                b_type_i_s5 = node_biophysics_type[i]
                is_myelinated_wm = (neuron_type[i] == 1 and b_type_i_s5 != 1 and b_type_i_s5 != 10)
                tr_i_s5 = max(0.01, node_traces[i])
                row_off_i_s5 = i * num_neurons
                src_is_fascicle = False
                is_vis_wm_src = False
                if is_myelinated_wm:
                    is_vis_wm_src = is_vis_domain[d_idx]
                    src_is_fascicle = (
                        b_type_i_s5 == 6
                        or b_type_i_s5 == 9
                        or (0 <= idx_amygdala_bla < num_neurons and i == idx_amygdala_bla)
                        or (0 <= idx_amygdala_bla_r < num_neurons and i == idx_amygdala_bla_r)
                        or (0 <= idx_amygdala_cea < num_neurons and i == idx_amygdala_cea)
                        or (0 <= idx_amygdala_cea_r < num_neurons and i == idx_amygdala_cea_r)
                        or (0 <= idx_oxytocin_pvn < num_neurons and i == idx_oxytocin_pvn)
                        or (0 <= idx_lhb_lateral < num_neurons and i == idx_lhb_lateral)
                        or (0 <= idx_lhb_medial < num_neurons and i == idx_lhb_medial)
                        or (0 <= idx_lhb_lateral_r < num_neurons and i == idx_lhb_lateral_r)
                        or (0 <= idx_lhb_medial_r < num_neurons and i == idx_lhb_medial_r)
                        or i == idx_hunger_hypothalamus or i == idx_sated or i == idx_stomach_cramp or i == idx_pain_int
                    )

                start_ptr = csr_indptr[i]
                end_ptr = csr_indptr[i + 1]
                for ptr in range(start_ptr, end_ptr):
                    j = csr_indices[ptr]
                    w_idx = row_off_i_s5 + j
                    w = weights[w_idx]
                    if w != 0.0:
                        if is_myelinated_wm:
                            wire_length = distance_buffer[w_idx]
                            is_myelinated_fascicle = src_is_fascicle or (
                                (is_vis_wm_src and node_biophysics_type[j] == 7)
                                or (0 <= idx_amygdala_bla < num_neurons and j == idx_amygdala_bla)
                                or (0 <= idx_amygdala_bla_r < num_neurons and j == idx_amygdala_bla_r)
                                or (0 <= idx_amygdala_cea < num_neurons and j == idx_amygdala_cea)
                                or (0 <= idx_amygdala_cea_r < num_neurons and j == idx_amygdala_cea_r)
                                or (0 <= idx_oxytocin_pvn < num_neurons and j == idx_oxytocin_pvn)
                                or (0 <= idx_lhb_lateral < num_neurons and j == idx_lhb_lateral)
                                or (0 <= idx_lhb_medial < num_neurons and j == idx_lhb_medial)
                                or (0 <= idx_lhb_lateral_r < num_neurons and j == idx_lhb_lateral_r)
                                or (0 <= idx_lhb_medial_r < num_neurons and j == idx_lhb_medial_r)
                            )
                            eff_len = wire_length if is_myelinated_fascicle else (wire_length * wire_length)
                            distance_tax = (p_astro_cost * 0.005) * (1.0 + 0.015 * eff_len)
                            stomach[0] = max(0.0, stomach[0] - distance_tax)
                            wire_cost = 0.015 * (1.0 + (0.005 * eff_len))
                        else:
                            if check_gm_rmax and is_gm_i and (neuron_health[j] <= 0.0 or not allowed_node_mask[j]):
                                if distance_buffer[w_idx] > r_max:
                                    weights[w_idx] = 0.0
                                    continue
                            wire_cost = 0.010

                        has_outgoing_axon[i] = True

                        # Multi-Afferent Convergence Competition for Target NT_j:
                        efficacy_ij = abs(w) * tr_i_s5
                        nt_j = target_nt[j]
                        total_demand_j = target_demand[j]

                        # Captured retrograde neurotrophic signal internalized via Trk receptors
                        retrograde_nt_ij = nt_j * (efficacy_ij / (total_demand_j + 0.05))
                        retrograde_nt_soma[i] += retrograde_nt_ij

                        # 3. Axon-Specific Viability vs. Retraction:
                        p_s_ret = float(p_struct[w_idx]) if p_struct is not None else 0.0
                        if p_s_ret < 0.20 and retrograde_nt_ij < (wire_cost * max(0.0, 1.0 - (0.90 * p_s_ret) - (0.50 * synaptic_tags[w_idx]))):
                            weights[w_idx] *= 0.9995
                            if abs(weights[w_idx]) < 0.005:
                                weights[w_idx] = 0.0  # Axon severed (tombstoned)

        if domain_demand > 0.0:
            energy_cost = domain_demand * (p_astro_cost * 0.05)
            if stomach[0] >= energy_cost:
                stomach[0] -= energy_cost
                heal_amount = decay_rate * p_heal_mult
                for i in range(start, end):
                    n_idx = flat_domains[i]
                    # Astrocyte capitalism: withhold resources from axons lacking target neurotrophic return
                    if competition_active and has_outgoing_axon[n_idx] and retrograde_nt_soma[n_idx] < 0.05:
                        continue
                    if node_biophysics_type[n_idx] == 1:
                        sleep_phot_scale_n = 0.50 if is_asleep else 1.0
                        cell_demand_n = 0.22 * (0.20 + (0.80 * activations[n_idx])) * sleep_phot_scale_n
                    else:
                        cell_demand_n = node_traces[n_idx]
                    neuron_health[n_idx] = min(1.0, neuron_health[n_idx] + (cell_demand_n / domain_demand) * heal_amount)
                    
                # Adult Neurogenesis (Biophysical Stem-Cell Differentiation & Nascent Filopodial Sprouting)
                if neuro_domains_mask[d_idx] and stomach[0] > (max_stomach_val * 0.8) and domain_demand > p_neuro_demand:
                    r_neuro = _physio_rand(rng_state) if rng_state is not None else np.random.rand()
                    if r_neuro < p_neuro_prob:
                        for i in range(start, end):
                            node_id = flat_domains[i]
                            if neuron_health[node_id] <= 0.0 and allowed_node_mask[node_id]:
                                # 1. Reset newborn somatic & vesicular state (clear pre-apoptotic toxicity/fatigue)
                                neuron_health[node_id] = 1.0
                                metabolic_waste[node_id] = 0.0
                                calcium[node_id] = 0.0
                                neuron_fatigue[node_id] = 0.0
                                refractory_timers[node_id] = 0.0
                                activations[node_id] = 0.0
                                next_activations[node_id] = 0.0
                                signals[node_id] = 0.0
                                node_traces[node_id] = 0.0
                                vesicles[node_id] = max_vesicle_pool
                                vesicular_zinc[node_id] = 1.0
                                if nitric_oxide is not None and node_id < len(nitric_oxide):
                                    nitric_oxide[node_id] = 0.0
                                if ecb_2ag is not None and node_id < len(ecb_2ag):
                                    ecb_2ag[node_id] = 0.0

                                # 2. Nascent filopodial spine sprouting:
                                # - Strictly non-negative conductances (w >= 0.0) so Dale's Principle is preserved
                                #   via signals[src] * node_signs[src] without sign inversion.
                                # - Strict grey-matter spatial radius (distance_buffer <= r_max for neuron_type == 0)
                                #   and distance-guided axonal growth cone contact probability for white-matter tracts.
                                # - Weak exploratory amplitudes [0.02, 0.12] onto living, unlocked partners only,
                                #   requiring 2.2x is_abgc STDP/STC capture to mature into strong synapses.
                                is_gm_newborn = (neuron_type[node_id] == 0)
                                for j in range(num_neurons):
                                    out_idx = node_id * num_neurons + j
                                    in_idx = j * num_neurons + node_id
                                    weights[out_idx] = 0.0
                                    weights[in_idx] = 0.0
                                    synaptic_tags[out_idx] = 0.0
                                    synaptic_tags[in_idx] = 0.0

                                    if j == node_id or neuron_health[j] <= 0.0 or not allowed_node_mask[j]:
                                        continue

                                    # Efferent nascent spine (node_id -> j)
                                    if flat_anatomy_mask[out_idx] > 0.0 and flat_tier_mask[out_idx] > 0.0:
                                        dist_out = distance_buffer[out_idx]
                                        if is_gm_newborn:
                                            if dist_out <= r_max:
                                                w_gm_o = _physio_uniform(rng_state, 0.02, 0.12) if rng_state is not None else np.random.uniform(0.02, 0.12)
                                                weights[out_idx] = w_gm_o * flat_anatomy_mask[out_idx] * flat_tier_mask[out_idx]
                                        else:
                                            p_grow_out = 1.0 / (1.0 + (0.12 * dist_out * dist_out))
                                            r_go = _physio_rand(rng_state) if rng_state is not None else np.random.rand()
                                            if r_go < p_grow_out:
                                                w_wm_o = _physio_uniform(rng_state, 0.02, 0.12) if rng_state is not None else np.random.uniform(0.02, 0.12)
                                                weights[out_idx] = w_wm_o * flat_anatomy_mask[out_idx] * flat_tier_mask[out_idx]

                                    # Afferent nascent spine (j -> node_id)
                                    if flat_anatomy_mask[in_idx] > 0.0 and flat_tier_mask[in_idx] > 0.0:
                                        dist_in = distance_buffer[in_idx]
                                        if neuron_type[j] == 0:
                                            if dist_in <= r_max:
                                                w_gm_i = _physio_uniform(rng_state, 0.02, 0.12) if rng_state is not None else np.random.uniform(0.02, 0.12)
                                                weights[in_idx] = w_gm_i * flat_anatomy_mask[in_idx] * flat_tier_mask[in_idx]
                                        else:
                                            p_grow_in = 1.0 / (1.0 + (0.12 * dist_in * dist_in))
                                            r_gi = _physio_rand(rng_state) if rng_state is not None else np.random.rand()
                                            if r_gi < p_grow_in:
                                                w_wm_i = _physio_uniform(rng_state, 0.02, 0.12) if rng_state is not None else np.random.uniform(0.02, 0.12)
                                                weights[in_idx] = w_wm_i * flat_anatomy_mask[in_idx] * flat_tier_mask[in_idx]

                                resurrected_nodes[node_id] = True
                                if node_id < len(resurrected_domains):
                                    resurrected_domains[node_id] = d_idx
                                any_resurrected_this_step = True
                                break

    # Somatic Retrograde Integration & Programmed Apoptosis:
    living_cells = 0.0
    for i in range(num_neurons):
        if neuron_health[i] > 0.0 and allowed_node_mask[i]:
            living_cells += 1.0
            if not protected_nodes_mask[i] and not resurrected_nodes[i]:
                if competition_active:
                    if has_outgoing_axon[i]:
                        # Parent neuron survival depends on retrograde Trk signaling from downstream targets
                        if retrograde_nt_soma[i] >= 0.05:
                            neuron_health[i] = min(1.0, neuron_health[i] + 0.0015)
                        else:
                            # Unliganded dependence receptors recruit pro-apoptotic cascades
                            neuron_health[i] -= 0.00010
                    else:
                        # Orphan neurons with no efferents undergo retrograde starvation
                        neuron_health[i] -= 0.00010
                else:
                    # Embryonic grace period: basal trace maintenance
                    if node_traces[i] > 0.02:
                        neuron_health[i] = min(1.0, neuron_health[i] + 0.001)

                if neuron_health[i] <= 0.0:
                    neuron_health[i] = 0.0  
                    node_traces[i] = 0.0
                    weights[i * num_neurons : (i + 1) * num_neurons] = 0.0
                    weights[i :: num_neurons] = 0.0

    # Rebuild CSR/CSC sparse adjacency immediately when adult neurogenesis sprouts
    # nascent spines (works identically in headless amortized evolution and headed GUI)
    if any_resurrected_this_step:
        max_syn = num_neurons * num_neurons
        if len(csr_indices) >= max_syn and len(csc_indices) >= max_syn:
            compile_sparse_matrices_numba(
                weights, num_neurons,
                csr_indices, csr_indptr,
                csc_indices, csc_indptr
            )

    if node_metab_weight is not None and len(node_metab_weight) >= num_neurons:
        u_eff = max(1.0, float(connectome_ratio_u))
        u_scale_rest = u_eff ** -0.15
        u_scale_soma = u_eff ** 0.15
        has_maturity = (node_synaptic_maturity is not None and len(node_synaptic_maturity) >= num_neurons)
        dom_burn.fill(0.0)
        total_neural_burn = 0.0
        for i_mb in range(num_neurons):
            if allowed_node_mask[i_mb] and neuron_health[i_mb] > 0.0:
                d_mb = node_to_domain[i_mb]
                mat_i = node_synaptic_maturity[i_mb] if has_maturity else 1.0
                burn_i = 0.00125 * node_metab_weight[i_mb] * u_scale_rest * mat_i
                if next_activations[i_mb] > 0.0 and (not protected_nodes_mask[i_mb]) and node_biophysics_type[i_mb] != 1:
                    burn_i += 0.0045
                if 0 <= d_mb < num_domains:
                    dom_burn[d_mb] += burn_i
                total_neural_burn += burn_i
        lc_phasic_arousal = lc_p_phasic if has_lc_state else 0.0
        p_soma = (p_basal_metab * 0.64) * u_scale_soma * (1.0 + (0.08 * lc_phasic_arousal))
        if stomach[0] > 0.0:
            stomach[0] = max(0.0, stomach[0] - (total_neural_burn + p_soma))
        if has_metab_brakes:
            stomach_ratio_lac = max(0.0, min(1.0, stomach[0] / max(1.0, max_stomach_val)))
            glc_lac = stomach_ratio_lac / (stomach_ratio_lac + 0.12)
            for d_mb in range(num_domains):
                if motor_domain_mask[d_mb] or is_photo_domain[d_mb]:
                    excess_burn_d = 0.0
                else:
                    st_d_mb = domain_offsets[d_mb]
                    en_d_mb = domain_offsets[d_mb + 1] if (d_mb + 1) < len(domain_offsets) else len(flat_domains)
                    dom_n_mb = max(1, en_d_mb - st_d_mb)
                    p_target_d = max(0.010, ((0.00130 * u_scale_rest) + 0.00035) * float(dom_n_mb))
                    excess_burn_d = max(0.0, dom_burn[d_mb] - p_target_d)
                domain_metab_state[d_mb] = max(0.0, (0.94 * domain_metab_state[d_mb]) + (18.0 * excess_burn_d))
                if domain_lactate is not None and d_mb < len(domain_lactate):
                    if excess_burn_d > 0.0:
                        domain_lactate[d_mb] = max(0.075, domain_lactate[d_mb] - (2.34 * excess_burn_d))
                    elif domain_lactate[d_mb] < 1.5 and stomach[0] > 0.0:
                        domain_lactate[d_mb] = min(1.5, domain_lactate[d_mb] + (0.04 * glc_lac * (1.5 - domain_lactate[d_mb])))
    elif stomach[0] > 0.0:
        base_drain = p_basal_metab * (living_cells / float(max(1, num_neurons)))
        cognitive_load_multiplier = 1.0 + (orexin_level * 0.5)
        stomach[0] = max(0.0, stomach[0] - (base_drain * cognitive_load_multiplier))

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

        # MÜLLER GLIA & ASTROCYTIC 5-HT1A NEUROPROTECTION MODULE:
        d_i = node_to_domain[i]
        b_type_i = node_biophysics_type[i]
        if b_type_i == 1 or b_type_i == 2:
            # Accelerated GLAST/EAAT1 metabolic waste & glutamate clearance
            metabolic_waste[i] *= 0.65
            # Taurine & Osmolyte buffering: active photoreceptor protection
            if b_type_i == 1 and neuron_health[i] < 1.0:
                neuron_health[i] = min(1.0, neuron_health[i] + 0.005)
        elif o_5ht1a[d_i] > 0.05:
            # Astrocytic 5-HT1A -> EAAT2 / Nrf2 / metallothionein upregulation accelerates glutamate & ROS clearance
            metabolic_waste[i] *= max(0.95, 1.0 - (0.012 * o_5ht1a[d_i]))

        # Postsynaptic 5-HT2A & OXTR Gq/PKC suppression of I_M/I_sAHP accelerates spike-frequency adaptation recovery
        oxt_rec_boost = (0.80 * oxytocin[d_i]) if (oxytocin is not None and (is_dg_domain[d_i] or b_type_i == 3 or b_type_i == 4)) else 0.0
        neuron_fatigue[i] = max(0.0, neuron_fatigue[i] - (0.005 * (1.0 + (1.20 * o_5ht2a[d_i]) + oxt_rec_boost)))

        d_in_usws_shy = (not is_asleep) and (domain_hemisphere is not None) and (
            (usws_left and domain_hemisphere[d_i] == -1) or (usws_right and domain_hemisphere[d_i] == 1)
        )
        if is_nrem or d_in_usws_shy:
            # --- CSR SPARSE MATH: Downscale only living synapses (SHY / Homer1a) ---
            # Elevated symmetrical NE during USWS (~73% QW) imposes an empirical ~0.60x Homer1a
            # downscaling efficiency penalty relative to deep low-NE bilateral NREM.
            shy_rate = 0.0001 if is_nrem else 0.00006
            start_ptr = csr_indptr[i]
            end_ptr = csr_indptr[i + 1]
            for ptr in range(start_ptr, end_ptr):
                j = csr_indices[ptr]
                w_idx = i * num_neurons + j
                if weights[w_idx] != 0.0:
                    p_s_shy = float(p_struct[w_idx]) if p_struct is not None else 0.0
                    protection_factor = min(1.0, (0.95 * p_s_shy) + (0.80 * synaptic_tags[w_idx]))
                    downscale = (1.0 - shy_rate) + (shy_rate * protection_factor)
                    weights[w_idx] *= downscale

    # ====================================================================
    # 7. METABOLISM & CIRCADIAN RHYTHM (SCN & VLPO Sleep Latch)
    # ====================================================================
    # Physiological Thermoregulation: Filter strictly through living, curriculum-unlocked thermal sensors
    sum_hot, valid_hot = 0.0, 0
    for idx in hot_sensor_indices:
        if 0 <= idx < len(inputs):
            if allowed_node_mask[idx] and neuron_health[idx] > 0.0:
                sum_hot += inputs[idx] * neuron_health[idx]
                valid_hot += 1
    avg_hot = (sum_hot / valid_hot) if valid_hot > 0 else 0.0

    sum_cold, valid_cold = 0.0, 0
    for idx in cold_sensor_indices:
        if 0 <= idx < len(inputs):
            if allowed_node_mask[idx] and neuron_health[idx] > 0.0:
                sum_cold += inputs[idx] * neuron_health[idx]
                valid_cold += 1
    avg_cold = (sum_cold / valid_cold) if valid_cold > 0 else 0.0

    active_domain_ado = 0.0
    active_domains_count = 0
    ado_left_sum = 0.0
    ado_left_cnt = 0
    ado_right_sum = 0.0
    ado_right_cnt = 0
    for d in range(num_domains):
        if dom_is_active[d]:
            active_domain_ado += adenosine_pool[d]
            active_domains_count += 1
            if domain_hemisphere is not None:
                if domain_hemisphere[d] == -1:
                    ado_left_sum += adenosine_pool[d]
                    ado_left_cnt += 1
                elif domain_hemisphere[d] == 1:
                    ado_right_sum += adenosine_pool[d]
                    ado_right_cnt += 1
            
    mean_adenosine = active_domain_ado / max(1, active_domains_count)
    ado_left = (ado_left_sum / ado_left_cnt) if ado_left_cnt > 0 else 0.0
    ado_right = (ado_right_sum / ado_right_cnt) if ado_right_cnt > 0 else 0.0

    # Domain-level A1 receptor tone update (native synaptic Hill slope n_H = 1.52 + waking PET upregulation)
    if a1_receptors is not None:
        for d in range(num_domains):
            ado_pos_d = max(0.0, adenosine_pool[d])
            ado_pow_d = ado_pos_d ** 1.52 if ado_pos_d > 0.0 else 0.0
            a1_receptors[d] = ado_pow_d / (ado_pow_d + k_a1_eff_pow)

    # Postsynaptic A2A Receptor Somnogenic Drive (8x VLPO/NAc glial CD73 microdomain switching):
    # Stays low (~4-10%) during rested early wakefulness and surges sharply (~79-89%) at sleep-onset pressure.
    mean_ado_pos = max(0.0, mean_adenosine)
    a2a_drive = ((mean_ado_pos * mean_ado_pos) / ((mean_ado_pos * mean_ado_pos) + (42.0 * 42.0))) * 100.0

    mean_ne = 0.0
    mean_5ht = 0.0
    for d in range(num_domains):
        mean_ne += norepinephrine[d]
        mean_5ht += serotonin[d]
    inv_num_domains = 1.0 / max(1, num_domains)
    mean_ne *= inv_num_domains
    mean_5ht *= inv_num_domains

    # Pineal melatonin synthesis follows SCN dark phase continuously across wake and sleep,
    # gated by the SCN evening Wake Maintenance Zone (DLMO ignites after WMZ crest as c_alert < 0.42);
    # trans-palpebral dawn irradiance (>0.028 post-OD=2.1 bleed) acutely suppresses pineal AANAT prior to waking.
    trans_palpebral_dawn = is_asleep and (current_light > 0.028)
    wmz_pineal_gate = (c_alert < 0.42) or (iprgc_melanopsin is not None and sun_intensity == 0.0 and current_light < 0.15 and math.sin(circadian_phase[0]) > 0.0)
    is_dark_phase = wmz_pineal_gate and (((scn_signal < 0.15) and (not trans_palpebral_dawn)) or (iprgc_melanopsin is not None and sun_intensity == 0.0 and current_light < 0.15))
    if is_dark_phase:
        melatonin[0] = min(1.0, melatonin[0] + 0.005)
    else:
        melatonin[0] = max(0.0, melatonin[0] - 0.02)

    # Daan 5-harmonic Process C scale modulated by evolvable Gene 37 (p_circ_amp) and ontogenetic M_circ(t)
    circ_scale = (p_circ_amp / 0.12) * (0.25 + (0.75 * m_circ))
    # Pineal melatonin suppresses SCN wake drive via MT1 GIRK/Slo1 channels
    eff_c_alert = (c_alert * (1.0 - (0.35 * melatonin[0]))) - (0.30 * melatonin[0])
    # Photothermal POA OPN5: daytime short-wavelength light tempers excessive cold thermogenic burden
    opn5_cold_mod = max(0.82, 1.0 - (0.18 * current_light)) if current_light > 0.25 else 1.0
    eff_cold = avg_cold * opn5_cold_mod

    # Late-wake iNOS/NO induction (Kalinchuk 2010/2011; Rosenberg 2000) & waking A1R PET upregulation (Elmenhorst)
    has_rem_ext = (rem_ach is not None and len(rem_ach) >= 6)
    inos_state = rem_ach[3] if has_rem_ext else 0.0
    if not is_asleep:
        if has_rem_ext:
            # Track waking duration in simulated hours (@ 125 f/h); iNOS ignites past ~15h sustained wakefulness
            rem_ach[5] = min(48.0, rem_ach[5] + (1.0 / 125.0))
            inos_target = 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, 1.25 * (rem_ach[5] - 15.0)))))
            rem_ach[3] = max(0.0, min(1.0, rem_ach[3] + ((inos_target - rem_ach[3]) / 125.0)))
            inos_state = rem_ach[3]
            # Slow waking cerebral A1R density upregulation (+15.3% over prolonged wakefulness)
            rem_ach[4] = max(0.0, min(0.153, rem_ach[4] + ((0.153 - rem_ach[4]) / 1800.0)))

        f_atp_adk = 1.0 - (0.30 * inos_state)
        adk_mat = 0.40 + (0.60 * m_circ)
        for d in range(num_domains):
            if not dom_is_active[d]:
                continue
            in_usws_d = (domain_hemisphere is not None) and ((usws_left and domain_hemisphere[d] == -1) or (usws_right and domain_hemisphere[d] == 1))
            if not in_usws_d:
                ado_cur = max(0.0, adenosine_pool[d])
                # Saturating Borbely basal waking turnover scaled by evolvable tau_i (Gene 36) & late-wake iNOS
                basal_influx = (0.022 * tau_i_scale) * max(0.10, (100.0 - ado_cur) / 100.0) * (1.0 + (0.30 * inos_state))
                # Astrocytic ENT1-ADK Haldane substrate-inhibition clearance sink (Km=10, Ki=45; ~75x over ADA1)
                j_adk = 0.016 * f_atp_adk * adk_mat * (ado_cur / (10.0 + ado_cur + ((ado_cur * ado_cur) / 45.0)))
                adenosine_pool[d] = max(0.0, min(130.0, ado_cur + basal_influx - j_adk))

        circadian_wmz_boost = 16.0 * circ_scale * eff_c_alert
        circadian_relief = melatonin[0] * 26.0
        hunger_panic = orexin_level * 40.0
        hypothermic_stress = max(0.0, eff_cold - 0.50) * 100.0 + (eff_cold * 10.0)
        thermal_modifier = hypothermic_stress - (avg_hot * 30.0)
        
        # Histaminergic ARAS Wake Driver (TMN / HDC):
        histamine_level = min(1.0, 0.40 * (1.0 - melatonin[0]) + 0.60 * orexin_level)
        histamine_arousal = histamine_level * 30.0
        
        dynamic_sleep_thresh = max(25.0, p_sleep_thresh + circadian_wmz_boost + hunger_panic + thermal_modifier + histamine_arousal - circadian_relief)
        
        # ====================================================================
        # TWO-STAGE VLPO RELAY (Type-2 Permissive -> Type-1 Executive)
        # ====================================================================
        # Stage 1: Type-2 Permissive Sleep-Initiator Neurons (A2A + waking 5-HT2C)
        ht2c_mod = 1.0 + 0.40 * min(1.0, mean_5ht)
        type2_drive = a2a_drive * ht2c_mod

        type2_active = (type2_drive > dynamic_sleep_thresh) or (mean_adenosine > dynamic_sleep_thresh)
        type1_disinhibition = 1.0 if type2_active else 0.0

        # Stage 2: Type-1 Executive Sleep-Maintaining Neurons (Melatonin-modulated Monoaminergic & DMH Clamp)
        # Calibrated to live Section 8 daytime 5-HT/NE/histamine levels plus direct SCN->SPZ->DMH->VLPO GABA clamp.
        dmh_vlpo_inhib = 0.55 * (0.25 + (0.75 * m_circ)) * max(0.0, 0.50 + (0.50 * c_alert)) * (1.0 - melatonin[0])
        i_mono = (2.60 * mean_5ht + 2.20 * mean_ne + 0.85 * histamine_level + dmh_vlpo_inhib) / (1.0 + 3.00 * melatonin[0])
        extreme_ado_override = max(0.0, (mean_adenosine - 120.0) * 0.05)
        e_v1 = (2.0 * type1_disinhibition) + extreme_ado_override - i_mono

        type1_active = False
        if type2_active and (e_v1 > 0.40):
            vlpo_state[0] = 1
            is_asleep = True
            is_nrem = True
            is_rem = False
            type1_active = True
            usws_left = False
            usws_right = False
            if has_rem_ext:
                rem_ach[0] = 0.05  # SLD REM-on starts low at NREM entry
                rem_ach[1] = 0.92  # vlPAG/LPT REM-off starts high
                rem_ach[2] = 0.0   # REM fatigue reset
                rem_ach[5] = 0.0   # Waking duration counter reset
        elif domain_hemisphere is not None and len(vlpo_state) >= 5 and ado_left_cnt > 0 and ado_right_cnt > 0:
            # Rule 6: Phillips (2010) / Kedziora (2012) Contralateral Preoptic Coupling (eta) USWS Gate
            # Calm safe darkness + symmetric debt -> low eta (defers to consolidated bilateral BSWS + REM).
            # Vigilance (daylight/predator CeA/cold) or strong unilateral adenosine skew -> elevated eta (~2.4x),
            # gating facultative USWS with strictly lateralized cortical ACh & symmetrical bilateral NE/5-HT.
            ado_asym = abs(ado_left - ado_right)
            min_hemi_ado = min(ado_left, ado_right)
            vigilance_load = (
                (0.45 * (1.0 - melatonin[0]))
                + (0.90 * cea_activity)
                + (0.75 * max(0.0, eff_cold - 0.25))
                + (0.50 * min(1.0, ado_asym / max(20.0, 0.50 * dynamic_sleep_thresh)))
            )
            eta_vlpo = 0.25 * (1.0 + (2.40 * min(1.5, vigilance_load)))
            symmetric_bilat_override = (
                (min_hemi_ado > (0.85 * dynamic_sleep_thresh))
                or (melatonin[0] > 0.65 and cea_activity < 0.20 and eff_cold < 0.35 and ado_asym < (0.35 * dynamic_sleep_thresh))
            )
            usws_enter = 0.85 * dynamic_sleep_thresh
            usws_contra_cap = 0.75 * dynamic_sleep_thresh
            if pain_signal > 0.6 or avg_cold > 0.75 or symmetric_bilat_override:
                usws_left = False
                usws_right = False
            else:
                if usws_left and ado_left <= 14.0:
                    usws_left = False
                if usws_right and ado_right <= 14.0:
                    usws_right = False
                if not usws_left and not usws_right and eta_vlpo >= 0.45:
                    if ado_left > usws_enter and ado_right < usws_contra_cap:
                        usws_left = True
                    elif ado_right > usws_enter and ado_left < usws_contra_cap:
                        usws_right = True

        if len(vlpo_state) >= 3:
            vlpo_state[1] = 1 if type2_active else 0
            vlpo_state[2] = 1 if type1_active else 0
        if len(vlpo_state) >= 5:
            vlpo_state[3] = 1 if usws_left else 0
            vlpo_state[4] = 1 if usws_right else 0

        if not is_asleep:
            if rem_ach is not None:
                rem_ach[0] = max(0.0, rem_ach[0] * 0.95)
                if has_rem_ext:
                    rem_ach[1] = min(1.0, rem_ach[1] + 0.05 * (1.0 - rem_ach[1]))
                    rem_ach[2] = max(0.0, rem_ach[2] * 0.96)
            lc_rem_off_recov = max(0.0, lc_rem_off_recov * 0.94)

    else: 
        type2_active = True
        type1_active = True
        # During recovery sleep, iNOS collapses rapidly and elevated A1R availability normalizes
        if has_rem_ext:
            rem_ach[3] = max(0.0, rem_ach[3] * 0.990)
            rem_ach[5] = 0.0
            if is_nrem:
                rem_ach[4] = max(0.0, rem_ach[4] * 0.996)

        # Hysteretic Brainstem REM Flip-Flop (Lu/Saper/Weber vlPAG/LPT REM-Off <-> SLD REM-On)
        if rem_ach is not None:
            mean_monoamines = (mean_ne + mean_5ht) * 0.5
            if has_rem_ext:
                sld_on = rem_ach[0]
                vlpag_off = rem_ach[1]
                rem_fat = rem_ach[2]

                # Honor explicit external/test REM priming (e.g. rem_ach[0] >= 0.55 injected during NREM)
                if sld_on >= 0.55 and vlpag_off > 0.50 and (not is_rem):
                    vlpag_off = 0.15
                    rem_ach[1] = vlpag_off

                # Circadian REM propensity crests ~2h post-CBTmin (~05:00 -> phi = 6.0214 rad)
                circ_rem = 0.5 * (1.0 + math.cos(circadian_phase[0] - 6.0214))
                # High early-night homeostatic SWA suppresses REM; late-night depletion disinhibits REM expansion
                swa_inhib = min(1.0, max(0.0, (mean_adenosine - 18.0) / 50.0))
                # Ontogenetic 2.4-yr shift (Cao et al. 2020): neonatal sleep leans higher in active/REM reorganization
                neo_rem_bias = 0.35 * (1.0 - m_circ)

                d_vlpag = (
                    0.50 + (0.85 * swa_inhib) + (0.95 * rem_fat) + (0.55 * mean_monoamines)
                    + (0.40 * lc_rem_off_recov if has_lc_state else 0.0)
                    - (0.42 * circ_rem) - neo_rem_bias - (1.35 * sld_on)
                )
                d_sld = (
                    0.50 + (0.72 * circ_rem) + neo_rem_bias
                    - (0.75 * swa_inhib) - (0.72 * rem_fat) - (0.55 * mean_monoamines)
                    - (0.40 * lc_rem_off_recov if has_lc_state else 0.0) - (1.35 * vlpag_off)
                )
                t_vlpag = 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, 6.0 * d_vlpag))))
                t_sld   = 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, 6.0 * d_sld))))
                vlpag_off = max(0.0, min(1.0, vlpag_off + ((t_vlpag - vlpag_off) / 7.5)))
                sld_on    = max(0.0, min(1.0, sld_on + ((t_sld - sld_on) / 7.5)))

                # Hysteretic Schmitt boundary [0.45, 0.55] eliminates boundary chatter
                if sld_on >= 0.55:
                    is_rem = True
                    is_nrem = False
                    vlpo_state[0] = 2
                elif sld_on <= 0.45:
                    is_rem = False
                    is_nrem = True
                    vlpo_state[0] = 1

                if is_rem:
                    # Authentic REM monoaminergic silence: LC-NE = 0.0 and DRN 5-HT -> 0.0
                    rem_fat = min(1.0, rem_fat + ((1.0 - rem_fat) / 40.0))
                    lc_rem_off_recov = min(1.0, lc_rem_off_recov + (0.015 * sld_on))
                    for d in range(num_domains):
                        serotonin[d] *= 0.92
                else:
                    rem_fat = max(0.0, rem_fat - (rem_fat / 185.0))
                    lc_rem_off_recov = max(0.0, lc_rem_off_recov * 0.985)

                rem_ach[0] = sld_on
                rem_ach[1] = vlpag_off
                rem_ach[2] = rem_fat
            else:
                # Backward-compatible 1-element rem_ach path for legacy unit tests
                effective_mono = mean_monoamines + (0.45 * lc_rem_off_recov if has_lc_state else 0.0)
                target_rem_ach = 1.0 / (1.0 + math.exp(15.0 * (effective_mono - 0.22)))
                rem_ach[0] += 0.08 * (target_rem_ach - rem_ach[0])
                if rem_ach[0] >= 0.50:
                    vlpo_state[0] = 2
                    is_nrem = False
                    is_rem = True
                    lc_rem_off_recov = min(1.0, lc_rem_off_recov + (0.022 * rem_ach[0]))
                    for d in range(num_domains):
                        serotonin[d] *= 0.92
                else:
                    vlpo_state[0] = 1
                    is_nrem = True
                    is_rem = False
                    lc_rem_off_recov = max(0.0, lc_rem_off_recov * 0.94)
        else:
            if frames_lived % 200 < 150:
                vlpo_state[0] = 1
                is_nrem = True
                is_rem = False
            else:
                vlpo_state[0] = 2
                is_nrem = False
                is_rem = True
        
        # Smooth sinusoidal infraslow noradrenergic vasomotor oscillations (~50 frames rhythm)
        # Drives coordinated vascular pumping through interstitial space during NREM sleep.
        if is_nrem:
            rem_gate = max(0.0, 1.0 - rem_ach[0] * 1.8) if rem_ach is not None else 1.0
            infraslow_wave = 0.25 * (1.0 + math.sin(frames_lived * (2.0 * math.pi / 50.0))) * rem_gate
            for d in range(num_domains):
                norepinephrine[d] = max(norepinephrine[d], infraslow_wave)

        # Sleep Termination Hysteresis (Process C Lower Threshold H_lower + Emergency Arousal):
        # Across nocturnal CBTmin + high melatonin, H_lower drops below Rusterholz LA (10.7), holding
        # consolidated sleep across all 4-5 NREM-REM cycles until the rising dawn limb + trans-palpebral
        # melatonin suppression lifts H_lower above mean_adenosine for natural sunrise awakening.
        h_lower = max(7.5, 18.0 + (12.0 * circ_scale * c_alert) - (6.0 * melatonin[0]))
        if idx_hunger_hypothalamus >= 0 and allowed_node_mask[idx_hunger_hypothalamus] and neuron_health[idx_hunger_hypothalamus] > 0.0:
            hunger_drive = max(hunger_drive, min(1.0, max(calcium[idx_hunger_hypothalamus] / 0.90, next_activations[idx_hunger_hypothalamus] * 0.30)))
        if idx_stomach_cramp >= 0 and allowed_node_mask[idx_stomach_cramp] and neuron_health[idx_stomach_cramp] > 0.0:
            cramp_drive = max(cramp_drive, min(1.0, max(calcium[idx_stomach_cramp] / 0.90, next_activations[idx_stomach_cramp] * 0.30)))
        is_starving_terminal = (cramp_drive > 0.20) or (orexin_level > 0.75 and hunger_drive > 0.60)
        is_emergency_wake = is_starving_terminal or (avg_cold > 0.75) or (pain_signal > 0.6)
        if mean_adenosine <= h_lower or is_emergency_wake:
            if is_emergency_wake:
                # Emergency arousal spikes orexin & LC-NE (lifting H+ above current S without erasing metabolic_waste)
                if iprgc_melanopsin is not None and len(iprgc_melanopsin) >= 2:
                    iprgc_melanopsin[1] = 1.0
                for d in range(num_domains):
                    # Partial acute wash only if no orexin surge buffer is wired (legacy tests)
                    if iprgc_melanopsin is None or len(iprgc_melanopsin) < 2:
                        adenosine_pool[d] = min(adenosine_pool[d] * 0.35, 16.0)
                    acetylcholine[d] = 0.25
                    ambient_gaba[d] = 0.0
            else:
                # Natural homeostatic/dawn awakening: preserve natural morning floor (~LA) without artificial zeroing
                for d in range(num_domains):
                    if dom_is_active[d]:
                        adenosine_pool[d] = min(adenosine_pool[d], max(6.0, h_lower * 0.90))
                    acetylcholine[d] = 0.30
                    ambient_gaba[d] = 0.0
            if rem_ach is not None:
                rem_ach[0] = 0.0
                if has_rem_ext:
                    rem_ach[1] = 1.0
                    rem_ach[2] = 0.0
            lc_rem_off_recov = 0.0
            vlpo_state[0] = 0
            is_asleep = False
            is_nrem = False
            is_rem = False
            type2_active = False
            type1_active = False

        if len(vlpo_state) >= 3:
            vlpo_state[1] = 1 if type2_active else 0
            vlpo_state[2] = 1 if type1_active else 0
        if len(vlpo_state) >= 5:
            vlpo_state[3] = 0
            vlpo_state[4] = 0

    # ====================================================================
    # 8. CONTINUOUS CHEMICAL PHYSICS (Runs EVERY frame)
    # ====================================================================
    eff_tonic_serotonin = tonic_serotonin
    if lhb_state is not None and len(lhb_state) >= 6:
        if is_asleep or max(current_light, scn_signal) > 0.50:
            lhb_state[3] = max(0.0, lhb_state[3] * 0.96)
        if lhb_state[3] > 0.60:
            # Chronic LHb hyperactivity recruits DRN GABAergic interneurons to clamp tonic 5-HT output
            eff_tonic_serotonin = tonic_serotonin * max(0.45, 1.0 - (0.35 * lhb_state[3]))

    # --- Locus Coeruleus (LC-NE) Soma Firing, Alpha2A-GIRK Autoreceptor Brake & TH Store ---
    cur_mean_ne = 0.0
    mean_o_5ht2a = 0.0
    mean_amb_gaba = 0.0
    mean_dopegal = 1.4
    for d_lc in range(num_domains):
        cur_mean_ne += max(0.0, norepinephrine[d_lc])
        mean_o_5ht2a += o_5ht2a[d_lc]
        mean_amb_gaba += ambient_gaba[d_lc]
    inv_nd_lc = 1.0 / float(max(1, num_domains))
    cur_mean_ne *= inv_nd_lc
    mean_o_5ht2a *= inv_nd_lc
    mean_amb_gaba *= inv_nd_lc
    if has_dopegal_b:
        mean_dopegal = 0.0
        for d_lc in range(num_domains):
            mean_dopegal += dopegal[d_lc]
        mean_dopegal *= inv_nd_lc

    # 5-HT2A -> Raphe GABAergic & peri-LC GABA cross-brake on LC burst drive
    ht2a_gaba_brake = max(0.25, 1.0 - (0.35 * min(1.5, mean_o_5ht2a)) - (0.30 * min(1.5, mean_amb_gaba)))
    i_tonic_lc = (0.85 + (0.45 * orexin_level) + (0.25 * (1.0 - lc_p_phasic))) * max(0.35, 1.0 - (0.50 * melatonin[0]))
    burst_urg = (1.60 * tectal_pgi_drive) + (1.80 * pain_signal)
    burst_sal = (1.10 * max(0.0, cea_activity - 0.20) + (0.65 * lhb_omission_lc)) * (0.45 + (0.55 * lc_p_phasic))
    i_burst_lc = burst_urg + burst_sal

    # Somatodendritic [Ca2+]i (tau_Ca = 4.8 frames / 80 ms, M_Ca = 42.4 uM, [Ca]_high = 1.3 uM)
    ca_target_lc = min(42.4, 0.12 + (0.28 * lc_r_prev) + (0.45 * min(3.0, i_burst_lc)))
    lc_ca_soma = max(0.0, min(42.4, lc_ca_soma + ((ca_target_lc - lc_ca_soma) / 4.8)))
    ca_hill_lc = (lc_ca_soma * lc_ca_soma) / ((lc_ca_soma * lc_ca_soma) + (1.30 * 1.30))

    # Non-desensitizing alpha2A-AR -> GIRK (V_rev,K clamp: tau_rise = 6 frames, tau_decay = 24..240 frames)
    alpha2_occ_lc = (cur_mean_ne * cur_mean_ne) / ((cur_mean_ne * cur_mean_ne) + 0.18)
    girk_drive_lc = min(1.5, (alpha2_occ_lc + (0.35 * ca_hill_lc)) * p_alpha2_brake)
    lc_girk_x += (girk_drive_lc - lc_girk_x) / 6.0
    if lc_girk_x > lc_girk_g:
        lc_girk_g += (lc_girk_x - lc_girk_g) / 6.0
    else:
        net_sat_lc = cur_mean_ne / (cur_mean_ne + 0.219)
        sig_net_lc = 1.0 / (1.0 + math.exp(-10.0 * (net_sat_lc - 0.55)))
        ca_prolong_lc = 1.0 / (1.0 + math.exp(-4.0 * (lc_ca_soma - 1.30)))
        tau_girk_decay = 24.0 + (216.0 * max(sig_net_lc, 0.75 * ca_prolong_lc))
        lc_girk_g += (lc_girk_x - lc_girk_g) / tau_girk_decay
    lc_girk_g = max(0.0, lc_girk_g)

    if is_rem:
        lc_r_now = 0.0
    elif is_nrem:
        lc_r_now = 0.15 * max(0.0, 1.0 - (0.85 * lc_girk_g))
    else:
        lc_r_now = max(0.0, min(12.0, (i_tonic_lc + (i_burst_lc * ht2a_gaba_brake)) - (2.15 * lc_girk_g)))

    # Tyrosine Hydroxylase (TH) synthesis & alpha2A ATP savings (inhibited by DOPEGAL > 6.0 uM)
    th_inhib_dopegal = max(0.25, 1.0 - (0.25 * max(0.0, mean_dopegal - 6.0)))
    girk_atp_save = max(0.25, 1.0 - (0.55 * min(1.2, lc_girk_g)))
    if not is_rem and stomach[0] > 0.0 and lc_th_store < 1.25:
        th_synth = 0.025 * glc_avail_lc * th_inhib_dopegal * girk_atp_save
        lc_th_store = min(2.0, lc_th_store + th_synth)
        stomach[0] = max(0.0, stomach[0] - (0.008 * th_synth))
    lc_th_store = max(0.05, lc_th_store - (0.008 * lc_r_now))

    # Decay tectal Short-Term Facilitation (tau_STF = 15 frames -> exp(-1/15)=0.9355) and dPAG EPSP integrator (tau ~10f -> 0.90)
    lc_u_stf = max(0.15, 0.15 + ((lc_u_stf - 0.15) * 0.9355))
    lc_tect_int *= 0.90

    if has_lc_state:
        lc_state[0] = lc_r_now
        lc_state[1] = lc_ca_soma
        lc_state[2] = lc_girk_x
        lc_state[3] = lc_girk_g
        lc_state[5] = lc_u_stf
        lc_state[6] = lc_tect_int
        lc_state[7] = lc_th_store
        lc_state[9] = lc_rem_off_recov

    mean_dopegal_post = 1.4
    for d in range(num_domains):
        dopamine[d] = max(0.0, dopamine[d] * 0.98)

        # Locus Coeruleus Release + Dual NET (Km=0.219) / I_CORT-gated OCT3 (Km=2.52) Clearance
        ne_pos = max(0.0, norepinephrine[d])
        j_net = (0.036 * ne_pos) / (0.219 + ne_pos)
        j_oct3 = (1.0 - dom_i_cort[d]) * ((0.18 * ne_pos) / (2.52 + ne_pos))
        total_ne_clear = min(ne_pos, j_net + j_oct3)

        if is_rem:
            release_ne = 0.0
        else:
            r_eff_d = lc_r_now * min(1.30, 0.40 + (0.60 * lc_th_store))
            urgent_dom_boost = 0.16 if tectal_urgent_dom[d] > 0 else (0.08 * tectal_pgi_drive if (is_amygdala_domain[d] or is_vis_domain[d]) else 0.0)
            release_ne = (0.022 * r_eff_d) + urgent_dom_boost
            if stomach[0] > 0.0:
                # NET vesicular recycling lowers de novo TH ATP demand
                de_novo_ne = max(0.0, release_ne - (j_net * 0.85))
                stomach[0] = max(0.0, stomach[0] - (0.012 * de_novo_ne))

        if has_lc_state:
            # Recycled NET NE replenishes vesicular TH store fractionally
            lc_state[7] = min(2.0, lc_state[7] + (0.12 * j_net * inv_nd_lc))

        norepinephrine[d] = max(0.0, min(3.0, ne_pos - total_ne_clear + release_ne))

        # Mitochondrial MAO-A -> DOPEGAL metabolic toxicity (basal ~1.4 uM, toxic > 6.0 uM)
        if has_dopegal_b:
            dop_d = max(1.0, dopegal[d])
            vmat_spill = 0.15 + (0.60 * max(0.0, 1.0 - glc_avail_lc))
            excess_ne_d = max(0.0, ne_pos - 0.15)
            mao_prod = (0.045 * ne_pos * vmat_spill) + (0.22 * excess_ne_d)
            aldh_eff = max(0.20, 1.0 - (0.18 * max(0.0, dop_d - 5.5)))
            aldh_clear = 0.04 * aldh_eff * max(0.0, dop_d - 1.4)
            dopegal[d] = max(1.0, min(15.0, dop_d + mao_prod - aldh_clear))
            if d == 0:
                mean_dopegal_post = dopegal[d]
            else:
                mean_dopegal_post += dopegal[d]
        
        if serotonin[d] > eff_tonic_serotonin:
            # Synaptic SERT reuptake + Cortical Layer V 5-HT2A -> DRN local GABA negative feedback loop:
            base_sert_clear = (1.0 - decay_rate) if decay_rate > 0.5 else (0.05 if is_asleep else 0.12)
            sert_clear = base_sert_clear if is_asleep else min(0.35, base_sert_clear * (1.0 + (1.20 * mean_cortical_2a)))
            serotonin[d] -= (serotonin[d] - eff_tonic_serotonin) * sert_clear
        else:
            if not is_asleep:
                deficit = eff_tonic_serotonin - serotonin[d]
                if deficit > 0.0:
                    # Somatodendritic DRN 5-HT1A autoreceptors (Gi/o -> GIRK) homeostatically pace basal 5-HT synthesis
                    autoreceptor_brake = max(0.35, 1.0 - (0.45 * o_5ht1a_raw[d]))
                    production = min(deficit, 0.005 * autoreceptor_brake)
                    serotonin[d] += production
                    stomach[0] = max(0.0, stomach[0] - production * 0.05)

        dopamine[d] = min(5.0, dopamine[d])
        serotonin[d] = min(5.0, serotonin[d])
        
        acetylcholine[d] = max(0.0, acetylcholine[d] * 0.96)
        
        if not is_asleep:
            d_in_usws = (domain_hemisphere is not None) and ((usws_left and domain_hemisphere[d] == -1) or (usws_right and domain_hemisphere[d] == 1))
            if d_in_usws:
                # Lateralized cortical ACh suppression during Unihemispheric Slow-Wave Sleep (USWS);
                # ascending brainstem monoamines (NE, 5-HT) remain bilaterally symmetrical.
                acetylcholine[d] *= 0.88
            else:
                ado_pos_ach = max(0.0, adenosine_pool[d])
                ado_pow_ach = ado_pos_ach ** 1.52 if ado_pos_ach > 0.0 else 0.0
                a1_tone = ado_pow_ach / (ado_pow_ach + k_a1_eff_pow)
                ach_pump = 0.05 * (1.0 - a1_tone)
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
            # Authentic REM: high pontine ACh driven by SLD REM-on while 5-HT remains silenced
            serotonin[d] *= 0.92
            sld_drv = rem_ach[0] if (rem_ach is not None and len(rem_ach) >= 1) else 0.75
            ach_pump = 0.08 * max(0.35, sld_drv)
            stomach[0] = max(0.0, stomach[0] - (ach_pump * 0.02))
            acetylcholine[d] += ach_pump

        acetylcholine[d] = min(1.0, acetylcholine[d])


    # ====================================================================
    # 9. GLYMPHATIC METABOLIC CLEARANCE (NREM-Exclusive Exponential Clearance)
    # ====================================================================
    # Grounded in Rusterholz et al. (2010) non-zero-asymptote decay (tau_d ~ 2.55h = 318.75f @ 125 f/h, LA = 10.7),
    # Peng et al. (2020) GRAB_Ado REM adenosine surge, and Ungurean et al. (2023) 7T fMRI showing convective CSF
    # inflow surges during bilateral NREM, drops sharply during REM, and suffers ~0.55x penalty during USWS.
    for d in range(num_domains):
        wash_multiplier = 1.0
        if is_nrem:
            wash_multiplier = max(0.2, 0.95 - (norepinephrine[d] * 0.40))
            nrem_decay_rate = (1.0 + (0.60 * norepinephrine[d])) / 318.75
            if adenosine_pool[d] > 10.7:
                adenosine_pool[d] = 10.7 + ((adenosine_pool[d] - 10.7) * math.exp(-nrem_decay_rate))
            else:
                adenosine_pool[d] = max(0.0, adenosine_pool[d] * 0.998)
            if has_dopegal_b and dopegal[d] > 1.4:
                dopegal[d] = 1.4 + ((dopegal[d] - 1.4) * wash_multiplier)
        elif is_rem:
            # REM sleep pauses glymphatic CSF flush and gently nudges active-domain adenosine (GRAB_Ado)
            wash_multiplier = 0.995
            if dom_is_active[d]:
                adenosine_pool[d] = min(120.0, adenosine_pool[d] + 0.002)
        elif (domain_hemisphere is not None) and ((usws_left and domain_hemisphere[d] == -1) or (usws_right and domain_hemisphere[d] == 1)):
            # Local unihemispheric slow-wave clearance (~0.55x bilateral NREM rate; contralateral awake vigilance
            # compromises whole-brain convective CSF flow per Ungurean et al. 2023)
            wash_multiplier = 0.985
            usws_decay_rate = 0.55 / 318.75
            if adenosine_pool[d] > 10.7:
                adenosine_pool[d] = 10.7 + ((adenosine_pool[d] - 10.7) * math.exp(-usws_decay_rate))
            else:
                adenosine_pool[d] = max(0.0, adenosine_pool[d] * 0.999)
            if has_dopegal_b and dopegal[d] > 1.4:
                dopegal[d] = 1.4 + ((dopegal[d] - 1.4) * wash_multiplier)

        dopegal_tox_inj = 0.0
        if has_dopegal_b and dopegal[d] > 6.0:
            dopegal_tox_inj = 0.018 * min(3.0, dopegal[d] - 6.0)

        start = domain_offsets[d]
        end = domain_offsets[d+1] if d + 1 < len(domain_offsets) else len(flat_domains)
        for idx in range(start, end):
            i = flat_domains[idx]
            metabolic_waste[i] = (metabolic_waste[i] * wash_multiplier) + dopegal_tox_inj

    # ====================================================================
    # 10. STATE COMMIT & MOTOR ATONIA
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
                if protected_nodes_mask[i]:
                    calcium[i] = 0.0
            else:
                activations[i] = next_activations[i]
                total_activity += activations[i]
        
    if total_activity == 0.0:
        if not is_asleep:
            coma_counter[0] += 1
    else:
        coma_counter[0] = 0

    # Clear transient amygdala, cerebellar IO/vestibular, and PVN hub inputs AFTER Section 3 spikes commit
    # so neither hemisphere nor transient afferent channels latch across frames.
    if 0 <= idx_amygdala_cea < num_neurons:
        inputs[idx_amygdala_cea] = 0.0
    if 0 <= idx_amygdala_cea_r < num_neurons:
        inputs[idx_amygdala_cea_r] = 0.0
    if 0 <= idx_amygdala_bla < num_neurons:
        inputs[idx_amygdala_bla] = 0.0
    if 0 <= idx_amygdala_bla_r < num_neurons:
        inputs[idx_amygdala_bla_r] = 0.0
    if 0 <= idx_io_climbing_l < num_neurons:
        inputs[idx_io_climbing_l] = 0.0
    if 0 <= idx_io_climbing_r < num_neurons:
        inputs[idx_io_climbing_r] = 0.0
    if 0 <= idx_vestib_proprio_l < num_neurons:
        inputs[idx_vestib_proprio_l] = 0.0
    if 0 <= idx_vestib_proprio_r < num_neurons:
        inputs[idx_vestib_proprio_r] = 0.0
    if 0 <= idx_oxytocin_pvn < num_neurons:
        inputs[idx_oxytocin_pvn] = 0.0

    return bool(coma_counter[0] > p_coma_thresh)
