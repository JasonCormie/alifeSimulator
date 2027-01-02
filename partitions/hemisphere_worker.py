# partitions/hemisphere_worker.py
"""
Bilateral Cerebral Hemisphere Microservice Worker (HEMISPHERE_L on Core 1 / HEMISPHERE_R on Core 2).
Runs ipsilateral 8x8 retinotopic vision, ipsilateral olfaction/thermal/tactile/nociceptive sensing,
local SNN & USWS physiology via brain_step(), and exchanges cross-midline axonal release vectors
deterministically over POSIX Shared Memory callosal ring buffers at exact (tick - tau_callosum) % K
to maintain 1:1 conduction-delay parity with headless.py evolution.
"""
import argparse
import sys
import time
import numpy as np

from models.organism import OrganismBlueprint
from core.curriculum import Curriculum
from core.genetics import generate_dna
from core.physics_engine import (
    calculate_olfactory_signals,
    calculate_thermal_sensors,
    calculate_retinotopic_vision,
)
from core.physiology_engine import (
    apply_pcdh_culling,
    brain_step,
    compile_sparse_matrices_numba,
    init_p_struct_pnn,
)
from systems.ipc_shm import (
    OrganismSharedMemory,
    RING_BUFFER_DEPTH,
    MAX_FOODS,
    MAX_BIRDS,
    MAX_OTHER_WORMS,
    MAX_HEMI_DOMAINS,
    EXT_ADOPTION_EPOCH,
    EXT_MAX_STOMACH,
)
from systems.mmo_protocol import unpack_sparse_dna_bytes


def attach_to_gateway(client_id: int, timeout: float = 10.0) -> OrganismSharedMemory:
    start = time.time()
    print(f"🧠 Hemisphere Worker awaiting Gateway SHM for Organism #{client_id}...", end="", flush=True)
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


class HemisphereWorker:
    """
    Executes one cerebral hemisphere (side='L' -> -1, side='R' -> +1) over shared memory.
    Importable for deterministic lockstep parity tests and runnable standalone via CLI.
    """
    def __init__(
        self,
        shm_ctx: OrganismSharedMemory,
        side: str = "L",
        schema_path: str = "species_org_v12.json",
        dna=None,
        tier: int = 6,
        seed: int = None,
        tau_callosum: int = None,
        tau_fast: int = None,
        env_width: float = 1000.0,
        env_height: float = 1000.0,
    ):
        self.shm = shm_ctx
        self.side = str(side).upper()
        if self.side not in ("L", "R"):
            raise ValueError(f"side must be 'L' or 'R', got {side!r}")
        self.hemi_val = -1 if self.side == "L" else 1
        self.contra_val = -self.hemi_val
        self.env_width = float(env_width)
        self.env_height = float(env_height)

        self.blueprint = OrganismBlueprint(schema_path, seed=seed)
        self.curriculum = Curriculum(blueprint=self.blueprint, seed=seed)
        self.tau_callosum = int(self.blueprint.tau_callosum if tau_callosum is None else tau_callosum)
        self.tau_fast = int(self.blueprint.tau_callosum_fast if tau_fast is None else tau_fast)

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

        # Node ownership masks
        self.local_node_mask = (bp.node_hemisphere == self.hemi_val)
        self.contra_node_mask = (bp.node_hemisphere == self.contra_val)
        self.midline_node_mask = (bp.node_hemisphere == 0)
        self.local_domain_indices = [d for d in range(D) if bp.domain_hemisphere[d] == self.hemi_val]

        # Unlock tier mask
        self.allowed_node_mask = np.zeros(N, dtype=np.bool_)
        self.allowed_node_mask[self.curriculum.get_all_unlocked_nodes_up_to(tier)] = True
        self.flat_tier_mask = np.outer(self.allowed_node_mask, self.allowed_node_mask).flatten().astype(np.float64)
        self.weights *= (bp.flat_anatomy_mask * self.flat_tier_mask)

        # Pre-allocate Numba C-buffers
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
        self.domain_ip3 = np.zeros(D, dtype=np.float64)
        self.domain_lactate = np.full(D, 1.5, dtype=np.float64)
        self.lhb_state = np.array([0.0, 0.0, 0.0, 0.0, 0.25, 0.25, 0.0], dtype=np.float64)
        self.domain_potassium = np.full(D, 4.0, dtype=np.float64)
        self.domain_d_serine = np.full(D, 0.35, dtype=np.float64)
        self.domain_glycine = np.full(D, 0.20, dtype=np.float64)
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
        self._midline_in_buf = np.zeros(N, dtype=np.float64)
        self.brain_scratch_nf = np.zeros((12, N), dtype=np.float64)
        self.brain_scratch_nb = np.zeros((1, N), dtype=np.bool_)
        self.brain_scratch_df = np.zeros((18, D), dtype=np.float64)
        self.brain_scratch_di = np.zeros((5, D), dtype=np.int32)
        self.brain_scratch_db = np.zeros((11, D), dtype=np.bool_)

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

        # Ipsilateral sensory subsets
        self.eye_start = bp.idx_eye_l if self.side == "L" else bp.idx_eye_r
        self.eye_angle = -30.0 if self.side == "L" else 30.0
        self.ipsi_motors = bp.motor_l if self.side == "L" else bp.motor_r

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
        self.adoption_epoch = int(ep)
        return True

    def compile_sparse_matrices(self):
        compile_sparse_matrices_numba(
            self.weights, self.num_neurons,
            self.csr_indices, self.csr_indptr, self.csc_indices, self.csc_indptr
        )

    def _hydrate_external_signals_from_shm(self, tick: int):
        """
        Pulls delayed contralateral callosal spikes and 1-tick midline relay spikes from SHM
        into the exact signal_history slots read by brain_step() on this tick.
        """
        bp = self.blueprint
        N = self.num_neurons
        contra_ring = self.shm.callosum_r2l_ring if self.side == "L" else self.shm.callosum_l2r_ring

        # Hydrate contralateral delayed callosal slots (both tau_callosum and tau_fast)
        for delay in set((self.tau_callosum, self.tau_fast)):
            if delay > 0 and tick >= delay:
                src_tick = tick - delay
                shm_slot = src_tick % RING_BUFFER_DEPTH
                hist_slot = src_tick % 4
                self.signal_history[hist_slot, self.contra_node_mask] = contra_ring[shm_slot, :N][self.contra_node_mask]

        # Hydrate 1-tick midline relay signals (tick - 1) into a full-width N buffer
        self._midline_in_buf.fill(0.0)
        if tick >= 1:
            mid_slot = (tick - 1) % RING_BUFFER_DEPTH
            mid_sigs = self.shm.midline_signals_ring[mid_slot, :N]
            self._midline_in_buf[self.midline_node_mask] = mid_sigs[self.midline_node_mask]
            self.signals[self.midline_node_mask] = mid_sigs[self.midline_node_mask]
            self.signal_history[tick % 4, self.midline_node_mask] = mid_sigs[self.midline_node_mask]

    def _inject_ipsilateral_world_sensors(self, sensory_slot: np.ndarray):
        """Runs ipsilateral 8x8 retinotopic vision, olfaction, thermal, tactile, and pain sensing."""
        bp = self.blueprint
        w_x = float(sensory_slot[2])
        w_y = float(sensory_slot[3])
        w_angle = float(sensory_slot[4])
        self.stomach[0] = float(sensory_slot[5])
        sun_intensity = float(sensory_slot[7])
        sun_x = float(sensory_slot[8])
        sun_y = float(sensory_slot[9])
        ambient_temp = float(sensory_slot[10])
        touch_val = float(sensory_slot[11] if self.side == "L" else sensory_slot[12])
        pain_val = float(sensory_slot[13] if self.side == "L" else sensory_slot[14])
        bird_attack = float(sensory_slot[15])

        num_foods = int(sensory_slot[17])
        num_birds = int(sensory_slot[18])
        num_bots = int(sensory_slot[19])

        foods_x = np.zeros(num_foods, dtype=np.float64)
        foods_y = np.zeros(num_foods, dtype=np.float64)
        f_off = 20
        for f in range(num_foods):
            foods_x[f] = sensory_slot[f_off + f * 2]
            foods_y[f] = sensory_slot[f_off + f * 2 + 1]

        birds_x = np.zeros(num_birds, dtype=np.float64)
        birds_y = np.zeros(num_birds, dtype=np.float64)
        b_off = 20 + MAX_FOODS * 2
        for b in range(num_birds):
            birds_x[b] = sensory_slot[b_off + b * 2]
            birds_y[b] = sensory_slot[b_off + b * 2 + 1]

        bots_x = np.zeros(num_bots, dtype=np.float64)
        bots_y = np.zeros(num_bots, dtype=np.float64)
        o_off = b_off + MAX_BIRDS * 2
        for ow in range(num_bots):
            bots_x[ow] = sensory_slot[o_off + ow * 2]
            bots_y[ow] = sensory_slot[o_off + ow * 2 + 1]

        self.inputs.fill(0.0)
        # 1. Ipsilateral 8x8 Retinotopic Raycasting (reuses core/physics_engine.py directly)
        calculate_retinotopic_vision(
            w_x, w_y, w_angle, self.eye_angle, 60.0, 8, 8, self.eye_start,
            foods_x, foods_y, np.ones(num_foods, dtype=np.bool_), 5.0,
            birds_x, birds_y, np.ones(num_birds, dtype=np.bool_), 8.0,
            self.env_width, self.env_height, self.inputs,
            sun_x, sun_y, sun_intensity,
            np.zeros(num_birds, dtype=np.uint32),
            bots_x, bots_y, np.ones(num_bots, dtype=np.bool_), 8.0
        )

        # 2. Olfactory & Thermal (calibrated 50.0 px smell falloff)
        if len(bp.food_sensor_nodes) > 0 and num_foods > 0:
            calculate_olfactory_signals(
                w_x, w_y, w_angle, bp.head_radius,
                foods_x, foods_y, np.ones(num_foods, dtype=np.bool_),
                bp.food_sensor_nodes, bp.food_sensor_angles, bp.food_sensor_radii,
                50.0, self.inputs
            )
        if len(bp.bird_sensor_nodes) > 0 and num_birds > 0:
            calculate_olfactory_signals(
                w_x, w_y, w_angle, bp.head_radius,
                birds_x, birds_y, np.ones(num_birds, dtype=np.bool_),
                bp.bird_sensor_nodes, bp.bird_sensor_angles, bp.bird_sensor_radii,
                50.0, self.inputs
            )
        calculate_thermal_sensors(ambient_temp, self.inputs, bp.hot_sensor_indices, bp.cold_sensor_indices)

        # 3. Ipsilateral Tactile & Spinothalamic Pain -> Ipsilateral Amygdala
        if self.side == "L":
            if bp.idx_touch_l >= 0: self.inputs[bp.idx_touch_l] = touch_val
            if bp.idx_pain_l >= 0: self.inputs[bp.idx_pain_l] = pain_val
            hem_pain = max(pain_val, bird_attack)
            if bp.idx_amygdala_cea >= 0: self.inputs[bp.idx_amygdala_cea] = hem_pain
            if bp.idx_amygdala_bla >= 0: self.inputs[bp.idx_amygdala_bla] = min(1.0, 0.5 * hem_pain)
        else:
            if bp.idx_touch_r >= 0: self.inputs[bp.idx_touch_r] = touch_val
            if bp.idx_pain_r >= 0: self.inputs[bp.idx_pain_r] = pain_val
            hem_pain = max(pain_val, bird_attack)
            if bp.idx_amygdala_cea_r >= 0: self.inputs[bp.idx_amygdala_cea_r] = hem_pain
            if bp.idx_amygdala_bla_r >= 0: self.inputs[bp.idx_amygdala_bla_r] = min(1.0, 0.5 * hem_pain)

        # Zero out non-local sensory slots so this worker strictly owns its own hemisphere
        self.inputs[~self.local_node_mask] = 0.0
        return sun_intensity

    def step_tick(self, tick: int, sensory_slot: np.ndarray = None, inject_sensors: bool = True):
        """
        Executes a single deterministic hemispheric tick:
        1. Hydrates contralateral callosal & midline signals from SHM ring buffers.
        2. Optionally transduces ipsilateral world sensors from sensory_slot.
        3. Runs brain_step() with local hemisphere release & exact tau_callosum arrival.
        4. Publishes local hemisphere release signals & metadata back to SHM ring buffers.
        """
        bp = self.blueprint
        N = self.num_neurons
        sun_intensity = 1.0
        if sensory_slot is not None and len(sensory_slot) > EXT_ADOPTION_EPOCH:
            ep_in = int(sensory_slot[EXT_ADOPTION_EPOCH])
            if ep_in > self.adoption_epoch:
                self.reinitialize_from_shm_zygote(ep_in)
        if inject_sensors and sensory_slot is not None:
            sun_intensity = self._inject_ipsilateral_world_sensors(sensory_slot)
        else:
            self.inputs.fill(0.0)

        # Keep external activations zeroed before release so only SHM signals drive cross-midline inputs
        self.activations[~self.local_node_mask] = 0.0
        self._hydrate_external_signals_from_shm(tick)

        # Apply incoming midline relay spikes directly to local postsynaptic inputs using CSC weights
        # before Section 2 zeros non-local signals[]
        if tick >= 1 and np.any(self._midline_in_buf != 0.0):
            for i in range(N):
                if not self.local_node_mask[i]:
                    continue
                s_ptr = self.csc_indptr[i]
                e_ptr = self.csc_indptr[i + 1]
                for ptr in range(s_ptr, e_ptr):
                    j = self.csc_indices[ptr]
                    sig_j = self._midline_in_buf[j]
                    if sig_j != 0.0:
                        w = self.weights[j * N + i]
                        if w != 0.0:
                            self.inputs[i] += sig_j * w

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
            tau_callosum=self.tau_callosum,
            tau_callosum_fast=self.tau_fast,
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

        # Zero non-local activations so this hemisphere stays strictly partitioned
        self.activations[~self.local_node_mask] = 0.0

        # Publish this hemisphere's post-release signals into callosal SHM ring
        shm_slot = tick % RING_BUFFER_DEPTH
        out_ring = self.shm.callosum_l2r_ring if self.side == "L" else self.shm.callosum_r2l_ring
        out_ring[shm_slot, :N] = np.where(self.local_node_mask, self.signals, 0.0)

        # Publish motor command, USWS flag, and domain metabolites to SHM meta rings
        motor_cmd = float(np.mean(self.activations[self.ipsi_motors])) if len(self.ipsi_motors) > 0 else 0.0
        mean_ado = float(np.mean(self.adenosine_pool[self.local_domain_indices])) if self.local_domain_indices else 0.0
        meta = self.shm.hemi_meta_ring[shm_slot]
        if self.side == "L":
            meta[0] = float(tick)
            meta[3] = motor_cmd
            meta[6] = float(self.vlpo_state[3])
            meta[9] = mean_ado
        else:
            meta[1] = float(tick)
            meta[4] = motor_cmd
            meta[7] = float(self.vlpo_state[4])
            meta[10] = mean_ado

        sync_row = self.shm.syncytium_meta_ring[shm_slot]
        for d in self.local_domain_indices:
            if d < MAX_HEMI_DOMAINS:
                base = d * 4
                d_nodes = bp.astrocyte_domains[d]
                sync_row[base + 0] = self.domain_lactate[d]
                sync_row[base + 1] = self.domain_potassium[d]
                sync_row[base + 2] = self.adenosine_pool[d]
                sync_row[base + 3] = float(np.mean(self.node_traces[d_nodes])) if d_nodes else 0.0


def run_hemisphere_worker():
    parser = argparse.ArgumentParser(description="Hemispheric Split Microservice Worker (Core 1 = L, Core 2 = R)")
    parser.add_argument("--id", type=int, default=1)
    parser.add_argument("--side", type=str, required=True, choices=["L", "R"])
    parser.add_argument("--schema", type=str, default="species_org_v12.json")
    parser.add_argument("--dna", type=str, default="")
    parser.add_argument("--tier", type=int, default=6)
    parser.add_argument("--seed", type=int, default=839149)
    parser.add_argument("--tau-callosum", type=int, default=None)
    parser.add_argument("--tau-fast", type=int, default=None)
    args = parser.parse_args()

    shm_ctx = attach_to_gateway(client_id=args.id)
    dna = None
    if args.dna:
        d = np.load(args.dna, allow_pickle=True)
        dna = d["dna"] if "dna" in d else d["weights"]

    worker = HemisphereWorker(
        shm_ctx, side=args.side, schema_path=args.schema, dna=dna, tier=args.tier, seed=args.seed,
        tau_callosum=args.tau_callosum, tau_fast=args.tau_fast
    )
    print(f"⚡ HEMISPHERE_{args.side} operational (tau_callosum={worker.tau_callosum}, tau_fast={worker.tau_fast}).")

    last_tick = -1
    try:
        while True:
            for slot in range(RING_BUFFER_DEPTH):
                s_slot = shm_ctx.sensory_ring[slot]
                tick = int(s_slot[0])
                if tick > last_tick:
                    last_tick = tick
                    worker.step_tick(tick, s_slot)
            time.sleep(0.002)
    except KeyboardInterrupt:
        print(f"\n🛑 HEMISPHERE_{args.side} shutting down...")
    finally:
        shm_ctx.close()


if __name__ == "__main__":
    run_hemisphere_worker()
