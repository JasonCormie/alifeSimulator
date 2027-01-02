# partitions/midline_hub.py
"""
Unpaired Midline Hub Microservice Worker (MIDLINE_HUB on Core 3).
Owns unpaired midline homeostatic, neuroendocrine, axial CPG, mastication (OUT_BITE),
IPN_MIDLINE, SOMA1 (OPN), and Cerebellar Vermis domains. Coordinates:
1. Fast 1-tick dynamical relaying between HEMISPHERE_L and HEMISPHERE_R.
2. Global bilateral sleep/REM arbitration alongside hemisphere-local USWS flags.
3. Plastic fibrous astrocyte syncytium_step() every 6 ticks across SHM.
4. Final motor egress synthesis (thrusters + OUT_BITE + tau=0 spinal pain withdrawal)
   into egress_ring for client_gateway.py.
"""
import argparse
import math
import sys
import time
import numpy as np

from models.organism import OrganismBlueprint
from core.curriculum import Curriculum
from core.genetics import generate_dna
from core.physiology_engine import (
    apply_pcdh_culling,
    brain_step,
    syncytium_step,
    compile_sparse_matrices_numba,
    init_p_struct_pnn,
)
from systems.ipc_shm import (
    OrganismSharedMemory,
    RING_BUFFER_DEPTH,
    MAX_HEMI_DOMAINS,
    EXT_ADOPTION_EPOCH,
    EXT_EGG_COST,
    EXT_OESTRUS_STAGE,
    EGRESS_OVIP_TRIG, EGRESS_EGG_X, EGRESS_EGG_Y, EGRESS_CFLAGS, EGRESS_BRAIN_ATP,
)
from systems.mmo_protocol import (
    OESTRUS_OESTRUS, CFLAG_ASLEEP, CFLAG_FROZEN, CFLAG_RECEPTIVE,
    unpack_sparse_dna_bytes,
)


def attach_to_gateway(client_id: int, timeout: float = 10.0) -> OrganismSharedMemory:
    start = time.time()
    print(f"⚖️ Midline Hub awaiting Gateway SHM for Organism #{client_id}...", end="", flush=True)
    while time.time() - start < timeout:
        try:
            shm = OrganismSharedMemory(client_id=client_id, create=False)
            print(" Connected!")
            return shm
        except FileNotFoundError:
            print(".", end="", flush=True)
            time.sleep(0.5)
    print("\n❌ Timed out waiting for Master Gateway.")
    sys.exit(1)


class MidlineHubWorker:
    """Executes the unpaired MIDLINE_HUB partition (node_hemisphere == 0) over POSIX SHM."""

    def __init__(
        self,
        shm_ctx: OrganismSharedMemory,
        schema_path: str = "species_org_v12.json",
        dna=None,
        tier: int = 6,
        seed: int = None,
    ):
        self.shm = shm_ctx
        self.blueprint = OrganismBlueprint(schema_path, seed=seed)
        self.curriculum = Curriculum(blueprint=self.blueprint, seed=seed)

        bp = self.blueprint
        N = bp.num_neurons
        D = bp.num_domains
        self.num_neurons = N
        self.num_domains = D

        if dna is None:
            dna = generate_dna(bp, self.curriculum, target_tier=tier)
        self.dna = np.asarray(dna, dtype=np.float64).copy()
        self.weights = np.abs(self.dna[:bp.synapse_count]).copy()
        self.physio_dna = self.dna[bp.synapse_count:].copy()
        if len(self.physio_dna) < len(bp.physio_start):
            self.physio_dna = np.concatenate((self.physio_dna, bp.physio_start[len(self.physio_dna):].copy()))

        self.midline_node_mask = (bp.node_hemisphere == 0)
        self.left_node_mask = (bp.node_hemisphere == -1)
        self.right_node_mask = (bp.node_hemisphere == 1)

        self.allowed_node_mask = np.zeros(N, dtype=np.bool_)
        self.allowed_node_mask[self.curriculum.get_all_unlocked_nodes_up_to(tier)] = True
        self.flat_tier_mask = np.outer(self.allowed_node_mask, self.allowed_node_mask).flatten().astype(np.float64)
        self.weights *= (bp.flat_anatomy_mask * self.flat_tier_mask)

        self.activations = np.zeros(N, dtype=np.float64)
        self.inputs = np.zeros(N, dtype=np.float64)
        self.neuron_health = np.where(self.allowed_node_mask, 1.0, 0.0).astype(np.float64)
        self.calcium = np.zeros(N, dtype=np.float64)
        self.vesicles = np.full(N, bp.max_vesicle_pool, dtype=np.float64)
        self.node_traces = np.zeros(N, dtype=np.float64)
        self.astrocyte_gaba = np.full(D, bp.max_astrocyte_gaba, dtype=np.float64)
        self.ambient_gaba = np.zeros(D, dtype=np.float64)
        self.dopamine = np.zeros(D, dtype=np.float64)
        self.serotonin = np.zeros(D, dtype=np.float64)
        self.norepinephrine = np.zeros(D, dtype=np.float64)
        self.acetylcholine = np.ones(D, dtype=np.float64)
        self.melatonin = np.zeros(1, dtype=np.float64)
        self.stomach = np.array([1000.0], dtype=np.float64)
        self.resurrected_nodes = np.zeros(N, dtype=np.bool_)
        self.resurrected_domains = np.zeros(N, dtype=np.int32)
        self.coma_counter = np.zeros(2, dtype=np.int64)
        self.refractory_timers = np.zeros(N, dtype=np.float64)
        self.signals = np.zeros(N, dtype=np.float64)
        self.adenosine_pool = np.zeros(D, dtype=np.float64)
        self.metabolic_waste = np.zeros(N, dtype=np.float64)
        self.neuron_fatigue = np.zeros(N, dtype=np.float64)
        self.synaptic_tags = np.zeros(bp.synapse_count, dtype=np.float64)
        self.p_struct = np.zeros(bp.synapse_count, dtype=np.float32)
        self.cog_state = np.zeros((6, N), dtype=np.float64)
        self.vesicular_zinc = np.ones(N, dtype=np.float64)
        self.sac_ach = np.zeros(N, dtype=np.float64)
        self.sac_gaba = np.zeros(N, dtype=np.float64)
        self.vlpo_state = np.zeros(5, dtype=np.int32)
        self.circadian_phase = np.zeros(1, dtype=np.float64)
        self.rem_ach = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.satiety_cck = np.zeros(1, dtype=np.float64)
        self.satiety_leptin = np.full(1, 0.5, dtype=np.float64)
        self.satiety_ghrelin = np.zeros(1, dtype=np.float64)
        self.a1_receptors = np.zeros(D, dtype=np.float64)
        self.nitric_oxide = np.zeros(N, dtype=np.float64)
        self.ecb_2ag = np.zeros(N, dtype=np.float64)
        self.domain_calcium = np.zeros(D, dtype=np.float64)
        self.domain_ip3 = np.zeros(D, dtype=np.float64)
        self.domain_lactate = np.full(D, 1.5, dtype=np.float64)
        self.domain_potassium = np.full(D, 4.0, dtype=np.float64)
        self.domain_d_serine = np.full(D, 0.35, dtype=np.float64)
        self.domain_glycine = np.full(D, 0.20, dtype=np.float64)
        self.domain_activity = np.zeros(D, dtype=np.float64)
        self.syncytium_weights = bp.syncytium_init_weights.copy()
        self.lhb_state = np.array([0.0, 0.0, 0.0, 0.0, 0.25, 0.25, 0.0], dtype=np.float64)
        self.cb_state = np.array([0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.oxytocin = np.zeros(D, dtype=np.float64)
        self.oxt_metabolite = np.zeros(D, dtype=np.float64)
        self.iprgc_melanopsin = np.zeros(2, dtype=np.float64)
        self.lc_state = np.array([0.88, 0.15, 0.0, 0.0, 0.50, 0.15, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.cx43_state = np.zeros((D, 4), dtype=np.float64)
        self.cx43_state[:, 0] = 0.75
        self.dopegal = np.full(D, 1.4, dtype=np.float64)
        self.signal_history = np.zeros((4, N), dtype=np.float64)
        self.gaba_b_clamp = np.zeros(N, dtype=np.float64)
        self.brain_scratch_nf = np.zeros((12, N), dtype=np.float64)
        self.brain_scratch_nb = np.zeros((1, N), dtype=np.bool_)
        self.brain_scratch_df = np.zeros((18, D), dtype=np.float64)
        self.brain_scratch_di = np.zeros((5, D), dtype=np.int32)
        self.brain_scratch_db = np.zeros((11, D), dtype=np.bool_)
        self.dom_active_sync = np.array(
            [any(self.allowed_node_mask[bp.astrocyte_domains[d]]) if d < len(bp.astrocyte_domains) else False for d in range(D)],
            dtype=np.bool_
        )

        self.node_to_domain = np.zeros(N, dtype=np.int32)
        for d, nodes in enumerate(bp.astrocyte_domains):
            for n in nodes:
                self.node_to_domain[n] = d

        self.csr_indices = np.zeros(bp.synapse_count, dtype=np.int32)
        self.csr_indptr = np.zeros(N + 1, dtype=np.int32)
        self.csc_indices = np.zeros(bp.synapse_count, dtype=np.int32)
        self.csc_indptr = np.zeros(N + 1, dtype=np.int32)
        self.compile_sparse_matrices()
        init_p_struct_pnn(
            self.weights, bp.node_biophysics_type, N, self.p_struct,
            self.csr_indices, self.csr_indptr, getattr(bp, 'purkinje_nodes', None)
        )
        self.adoption_epoch = 0
        self.egg_cooldown = 0
        self.frames_lived = 0

        self.num_motors = len(bp.motor_nodes)
        self.motor_l_slots = [i for i, n in enumerate(bp.motor_nodes) if n in bp.motor_l]
        self.motor_r_slots = [i for i, n in enumerate(bp.motor_nodes) if n in bp.motor_r]
        self.bite_slot = bp.bite_motor_idx
        self.worm_cpg = max(1, int(self.physio_dna[2]))

    def reinitialize_from_shm_zygote(self, epoch: int):
        """Hot-reloads adopted sexual zygote DNA from shm_zygote in lockstep across workers."""
        ep, comp = self.shm.read_zygote_dna()
        if ep <= self.adoption_epoch or not comp:
            return False
        bp = self.blueprint
        new_dna = unpack_sparse_dna_bytes(comp)
        self.dna = new_dna.copy()
        self.weights = np.abs(self.dna[:bp.synapse_count]) * (bp.flat_anatomy_mask * self.flat_tier_mask)
        if len(self.dna) >= bp.synapse_count + len(bp.physio_start):
            self.physio_dna = self.dna[bp.synapse_count:bp.synapse_count + len(bp.physio_start)].copy()
        self.worm_cpg = max(1, int(self.physio_dna[2]))
        self.neuron_health = np.where(self.allowed_node_mask, 1.0, 0.0).astype(np.float64)
        apply_pcdh_culling(
            self.num_neurons, self.weights, self.neuron_health,
            bp.distance_buffer, bp.protected_nodes_mask, bp.node_biophysics_type,
            r_crowd=3.5, crowd_capacity=6, survival_coeff=0.08,
            phylogenetic_mask=None, flat_anatomy_mask=bp.flat_anatomy_mask,
            pcdh_nbr_indices=getattr(bp, 'pcdh_nbr_indices', None),
            pcdh_nbr_indptr=getattr(bp, 'pcdh_nbr_indptr', None),
            pcdh_r_crowd=getattr(bp, 'pcdh_r_crowd', 3.5),
        )
        self.compile_sparse_matrices()
        init_p_struct_pnn(
            self.weights, bp.node_biophysics_type, self.num_neurons, self.p_struct,
            self.csr_indices, self.csr_indptr, getattr(bp, 'purkinje_nodes', None)
        )
        self.activations.fill(0.0)
        self.inputs.fill(0.0)
        self.calcium.fill(0.0)
        self.node_traces.fill(0.0)
        self.synaptic_tags.fill(0.0)
        self.cog_state.fill(0.0)
        self.signal_history.fill(0.0)
        self.egg_cooldown = int(self.physio_dna[18] + self.physio_dna[19])
        self.frames_lived = 0
        self.adoption_epoch = int(ep)
        return True

    def compile_sparse_matrices(self):
        compile_sparse_matrices_numba(
            self.weights, self.num_neurons,
            self.csr_indices, self.csr_indptr, self.csc_indices, self.csc_indptr
        )

    def step_tick(self, tick: int, sensory_slot: np.ndarray = None, inject_sensors: bool = True):
        """Steps unpaired MIDLINE_HUB neurons, syncytium bridges, and writes motor egress_ring."""
        bp = self.blueprint
        N = self.num_neurons
        shm_slot = tick % RING_BUFFER_DEPTH
        sun_intensity = 1.0
        pain_l = pain_r = bird_attack = 0.0
        oes_stage = 0
        egg_cost = 0.35 * bp.max_stomach
        w_x = w_y = 0.0

        if sensory_slot is not None and len(sensory_slot) > EXT_ADOPTION_EPOCH:
            ep_in = int(sensory_slot[EXT_ADOPTION_EPOCH])
            if ep_in > self.adoption_epoch:
                self.reinitialize_from_shm_zygote(ep_in)
            if sensory_slot[EXT_EGG_COST] > 0.0:
                egg_cost = float(sensory_slot[EXT_EGG_COST])
            oes_stage = int(sensory_slot[EXT_OESTRUS_STAGE])
            w_x = float(sensory_slot[2])
            w_y = float(sensory_slot[3])

        self.inputs.fill(0.0)
        stomach_before = float(self.stomach[0])
        if inject_sensors and sensory_slot is not None:
            self.stomach[0] = float(sensory_slot[5])
            stomach_before = float(self.stomach[0])
            sun_intensity = float(sensory_slot[7])
            pain_l = float(sensory_slot[13])
            pain_r = float(sensory_slot[14])
            bird_attack = float(sensory_slot[15])
            stomach_ratio = max(0.0, min(1.0, self.stomach[0] / max(1.0, bp.max_stomach)))
            if bp.idx_hunger_hypothalamus >= 0:
                self.inputs[bp.idx_hunger_hypothalamus] = min(1.0, max(0.0, (0.45 - stomach_ratio) / 0.30))
            if bp.idx_sated >= 0:
                self.inputs[bp.idx_sated] = min(1.0, max(0.0, (stomach_ratio - 0.50) / 0.35))
            if bp.idx_stomach_cramp >= 0:
                self.inputs[bp.idx_stomach_cramp] = min(1.0, max(0.0, (0.10 - stomach_ratio) / 0.08))
            if bp.idx_pain_int >= 0:
                self.inputs[bp.idx_pain_int] = bird_attack
            if bp.idx_cpg_pacemaker >= 0 and self.worm_cpg > 0:
                self.inputs[bp.idx_cpg_pacemaker] = math.sin(tick * (2.0 * math.pi / float(self.worm_cpg)))

        # Ingest current-tick hemispheric signals (1-tick relay from L & R into Midline Hub!)
        l_sigs = self.shm.callosum_l2r_ring[shm_slot, :N]
        r_sigs = self.shm.callosum_r2l_ring[shm_slot, :N]
        for i in range(N):
            if not self.midline_node_mask[i]:
                continue
            s_ptr = self.csc_indptr[i]
            e_ptr = self.csc_indptr[i + 1]
            for ptr in range(s_ptr, e_ptr):
                j = self.csc_indices[ptr]
                if self.left_node_mask[j] and l_sigs[j] != 0.0:
                    w = self.weights[j * N + i]
                    if w != 0.0:
                        self.inputs[i] += l_sigs[j] * w
                elif self.right_node_mask[j] and r_sigs[j] != 0.0:
                    w = self.weights[j * N + i]
                    if w != 0.0:
                        self.inputs[i] += r_sigs[j] * w

        self.activations[~self.midline_node_mask] = 0.0

        brain_step(
            tick,
            self.activations, self.weights, self.inputs, self.neuron_health,
            self.calcium, self.vesicles, self.node_traces,
            self.astrocyte_gaba, self.ambient_gaba, self.dopamine, self.serotonin,
            self.norepinephrine, self.acetylcholine, self.melatonin,
            self.stomach, bp.max_stomach,
            self.allowed_node_mask, self.resurrected_nodes, self.resurrected_domains, self.coma_counter,
            self.refractory_timers, self.node_to_domain,
            self.signals, bp.node_signs,
            self.adenosine_pool, self.metabolic_waste,
            self.neuron_fatigue, self.synaptic_tags,
            self.csr_indices, self.csr_indptr, self.csc_indices, self.csc_indptr,
            bp.neuron_type, bp.distance_buffer, bp.r_max, bp.node_biophysics_type,
            self.vesicular_zinc, self.sac_ach, self.sac_gaba,
            bp.num_neurons, bp.max_astrocyte_gaba, bp.gaba_recovery_rate,
            bp.gaba_atp_tax, bp.calcium_spike, bp.calcium_decay,
            bp.vesicle_depletion_rate, bp.vesicle_recovery_rate,
            bp.num_domains, bp.trace_decay, bp.decay_rate,
            bp.flat_domains, bp.domain_offsets, bp.max_vesicle_pool,
            self.physio_dna, bp.flat_anatomy_mask, self.flat_tier_mask,
            bp.protected_nodes_mask, bp.neuro_domains_mask,
            bp.idx_hunger_hypothalamus, bp.idx_amygdala_cea, bp.idx_sated,
            bp.idx_eye_l, bp.idx_eye_r,
            self.vlpo_state, bp.idx_pain_l, bp.idx_pain_r, bp.idx_pain_int,
            bp.motor_domain_mask,
            bp.coma_threshold, bp.toxic_threshold, bp.sleep_threshold,
            self.circadian_phase, bp.idx_scn, bp.hot_sensor_indices, bp.cold_sensor_indices,
            rem_ach=self.rem_ach, satiety_cck=self.satiety_cck, satiety_leptin=self.satiety_leptin,
            satiety_ghrelin=self.satiety_ghrelin, a1_receptors=self.a1_receptors,
            fear_domains_mask=bp.fear_domains_mask, nitric_oxide=self.nitric_oxide,
            idx_stomach_cramp=bp.idx_stomach_cramp, visual_domains_mask=bp.visual_domains_mask,
            abgc_domains_mask=bp.abgc_domains_mask, dg_domains_mask=bp.dg_domains_mask,
            idx_bite=bp.idx_bite, ecb_2ag=self.ecb_2ag, domain_ip3=self.domain_ip3,
            domain_lactate=self.domain_lactate, idx_lhb_lateral=bp.idx_lhb_lateral,
            idx_lhb_medial=bp.idx_lhb_medial, lhb_state=self.lhb_state,
            domain_potassium=self.domain_potassium, idx_amygdala_bla=bp.idx_amygdala_bla,
            domain_d_serine=self.domain_d_serine, domain_glycine=self.domain_glycine,
            cb_state=self.cb_state,
            idx_io_climbing_l=bp.idx_io_climbing_l, idx_io_climbing_r=bp.idx_io_climbing_r,
            idx_vestib_proprio_l=bp.idx_vestib_proprio_l, idx_vestib_proprio_r=bp.idx_vestib_proprio_r,
            aldoc_domains_mask=bp.aldoc_domains_mask, cerebellar_domains_mask=bp.cerebellar_domains_mask,
            oxytocin=self.oxytocin, oxt_metabolite=self.oxt_metabolite,
            idx_oxytocin_pvn=bp.idx_oxytocin_pvn,
            idx_smell_bots_l=getattr(bp, 'idx_smell_bots_l', -1),
            idx_smell_bots_r=getattr(bp, 'idx_smell_bots_r', -1),
            iprgc_melanopsin=self.iprgc_melanopsin, sun_intensity=sun_intensity,
            lc_state=self.lc_state, cx43_state=self.cx43_state, dopegal=self.dopegal,
            node_hemisphere=bp.node_hemisphere,
            domain_hemisphere=bp.domain_hemisphere,
            signal_history=self.signal_history,
            splenial_seam_mask=bp.splenial_seam_mask,
            tau_callosum=bp.tau_callosum,
            tau_callosum_fast=bp.tau_callosum_fast,
            gaba_b_clamp=self.gaba_b_clamp,
            idx_amygdala_bla_r=bp.idx_amygdala_bla_r,
            idx_amygdala_cea_r=bp.idx_amygdala_cea_r,
            idx_lhb_lateral_r=bp.idx_lhb_lateral_r,
            idx_lhb_medial_r=bp.idx_lhb_medial_r,
            spinal_domain_mask=getattr(bp, 'spinal_domain_mask', None),
            scratch_nf=self.brain_scratch_nf,
            scratch_nb=self.brain_scratch_nb,
            scratch_df=self.brain_scratch_df,
            scratch_di=self.brain_scratch_di,
            scratch_db=self.brain_scratch_db,
            p_struct=self.p_struct,
            cog_state=self.cog_state,
            node_in_domain_pos=getattr(bp, 'node_in_domain_pos', None),
            hipp_pfc_nodes=getattr(bp, 'hipp_pfc_nodes', None),
            chemosensory_domains_mask=getattr(bp, 'chemosensory_domains_mask', None),
            node_subtype_id=getattr(bp, 'node_subtype_id', None),
        )
        self.frames_lived += 1
        brain_atp_burned = max(0.0, stomach_before - float(self.stomach[0]))

        self.activations[~self.midline_node_mask] = 0.0
        self.shm.midline_signals_ring[shm_slot, :N] = np.where(self.midline_node_mask, self.signals, 0.0)

        # Pull domain metabolites published by HEMISPHERE_L / R & step plastic fibrous syncytium every 6 ticks
        if tick % 6 == 0:
            sync_row = self.shm.syncytium_meta_ring[shm_slot]
            for d in range(min(self.num_domains, MAX_HEMI_DOMAINS)):
                if bp.domain_hemisphere[d] != 0:
                    base = d * 4
                    self.domain_lactate[d] = sync_row[base + 0]
                    self.domain_potassium[d] = sync_row[base + 1]
                    self.adenosine_pool[d] = sync_row[base + 2]
                    self.domain_activity[d] = sync_row[base + 3]
                else:
                    d_nodes = bp.astrocyte_domains[d]
                    self.domain_activity[d] = float(np.mean(self.node_traces[d_nodes])) if d_nodes else 0.0
            syncytium_step(
                self.num_domains, bp.syncytium_adjacency,
                self.dopamine, self.serotonin, self.norepinephrine, self.acetylcholine,
                self.adenosine_pool, self.stomach, bp.max_stomach, self.vlpo_state,
                6, self.domain_calcium, bp.seizure_threshold,
                self.domain_potassium, self.domain_lactate, self.domain_ip3,
                self.domain_d_serine, self.cx43_state,
                self.syncytium_weights, self.domain_activity, bp.domain_hemisphere,
                self.dom_active_sync, getattr(bp, 'syncytium_edges', None)
            )

        # Synthesize final motor egress vector for client_gateway.py
        meta = self.shm.hemi_meta_ring[shm_slot]
        meta[2] = float(tick)
        meta[8] = float(self.vlpo_state[0])
        bite_cmd = float(self.activations[bp.idx_bite]) if bp.idx_bite >= 0 else 0.0
        meta[5] = bite_cmd

        motor_l_cmd = float(meta[3])
        motor_r_cmd = float(meta[4])
        cpg_osc = math.sin(tick * (2.0 * math.pi / float(self.worm_cpg)))
        cpg_l = 0.25 * max(0.0, cpg_osc)
        cpg_r = 0.25 * max(0.0, -cpg_osc)

        egress = self.shm.egress_ring[shm_slot]
        is_global_asleep = int(self.vlpo_state[0] > 0)
        is_frozen = int(self.lc_state[10] > 0.5)
        egress[0] = float(is_global_asleep)
        egress[1] = float(self.vlpo_state[0])
        egress[2] = float(self.num_motors)

        if self.egg_cooldown > 0:
            self.egg_cooldown -= 1
        min_mat = int(self.physio_dna[18] + self.physio_dna[19])
        is_receptive = (
            (not is_global_asleep)
            and self.frames_lived >= min_mat
            and self.egg_cooldown <= 0
            and oes_stage == OESTRUS_OESTRUS
            and self.stomach[0] >= max(egg_cost, 0.70 * bp.max_stomach)
        )
        cflags = 0
        if is_global_asleep: cflags |= CFLAG_ASLEEP
        if is_frozen: cflags |= CFLAG_FROZEN
        if is_receptive: cflags |= CFLAG_RECEPTIVE
        egress[EGRESS_CFLAGS] = float(cflags)
        egress[EGRESS_BRAIN_ATP] = float(brain_atp_burned)
        if is_receptive and sensory_slot is not None and len(sensory_slot) > EXT_ADOPTION_EPOCH:
            egress[EGRESS_OVIP_TRIG] = 1.0
            egress[EGRESS_EGG_X] = w_x
            egress[EGRESS_EGG_Y] = w_y
            self.egg_cooldown = 250

        if is_global_asleep:
            for m_idx in range(self.num_motors):
                egress[3 + m_idx] = 0.0
        else:
            # Fast tau=0 emergency spinal withdrawal overrides foraging during acute trauma
            withdrawal = (bird_attack > 0.5 or pain_l > 0.5 or pain_r > 0.5)
            for m_idx in range(self.num_motors):
                if m_idx == self.bite_slot:
                    egress[3 + m_idx] = 0.0 if withdrawal else max(0.0, min(1.0, bite_cmd))
                elif m_idx in self.motor_l_slots:
                    if withdrawal:
                        egress[3 + m_idx] = 1.0 if (bird_attack > 0.5 or pain_l > 0.5) else 0.0
                    else:
                        egress[3 + m_idx] = max(0.0, min(1.0, motor_l_cmd + cpg_l))
                elif m_idx in self.motor_r_slots:
                    if withdrawal:
                        egress[3 + m_idx] = 1.0 if (bird_attack > 0.5 or pain_r > 0.5) else 0.0
                    else:
                        egress[3 + m_idx] = max(0.0, min(1.0, motor_r_cmd + cpg_r))


def run_midline_hub():
    parser = argparse.ArgumentParser(description="Unpaired Midline Hub Microservice Worker (Core 3)")
    parser.add_argument("--id", type=int, default=1)
    parser.add_argument("--schema", type=str, default="species_org_v12.json")
    parser.add_argument("--dna", type=str, default="")
    parser.add_argument("--tier", type=int, default=6)
    parser.add_argument("--seed", type=int, default=839149)
    args = parser.parse_args()

    shm_ctx = attach_to_gateway(client_id=args.id)
    dna = None
    if args.dna:
        d = np.load(args.dna, allow_pickle=True)
        dna = d["dna"] if "dna" in d else d["weights"]

    hub = MidlineHubWorker(shm_ctx, schema_path=args.schema, dna=dna, tier=args.tier, seed=args.seed)
    print("⚡ MIDLINE_HUB operational (CPG, Interoception, OPN, Vermis, Plastic Syncytium, Egress).")

    last_tick = -1
    try:
        while True:
            for slot in range(RING_BUFFER_DEPTH):
                s_slot = shm_ctx.sensory_ring[slot]
                tick = int(s_slot[0])
                if tick > last_tick:
                    last_tick = tick
                    hub.step_tick(tick, s_slot)
            time.sleep(0.002)
    except KeyboardInterrupt:
        print("\n🛑 MIDLINE_HUB shutting down...")
    finally:
        shm_ctx.close()


if __name__ == "__main__":
    run_midline_hub()
