# client.py
# Autonomous MMO Biological Client (v12 + Priority 4 Ecology + Dual-Channel UDP/TCP)
# Preserves Weismann Barrier (immutable germline_dna on server) and saves Dale-signed
# somatic plasticity on graceful shutdown ("Saving the Soul") to champions/client_<id>_soul.npz.
# All comments strictly use Python # syntax throughout.
import argparse
import math
import os
import random
import signal
import socket
import struct
import time
import numpy as np

from core.curriculum import Curriculum
from core.genetics import generate_dna
from core.physics_engine import (
    calculate_olfactory_signals,
    calculate_tactile_signals,
    calculate_thermal_sensors,
    local_temperature_at,
)
from core.physiology_engine import (
    apply_pcdh_culling,
    apply_the_harrowing,
    brain_step,
    compile_sparse_matrices_numba,
    init_p_struct_pnn,
    syncytium_step,
)
from core.vision_engine import calculate_retinotopic_vision
from models.organism import OrganismBlueprint
from systems.mmo_protocol import (
    SERVER_IP, SERVER_PORT,
    OP_HANDSHAKE, OP_TICK, OP_ACK, OP_ERROR, OP_DISCONNECT,
    OP_EGG_LAY, OP_EGG_HATCH, OP_ADOPT_EGG, OP_REBIRTH, OP_EGG_ACK,
    OESTRUS_OESTRUS,
    TcpFrameBuffer, send_tcp_frame, recv_tcp_frame_blocking,
    pack_handshake_tcp, unpack_ack_tcp, unpack_adopt_egg_tcp,
    CFLAG_ASLEEP, CFLAG_FROZEN, CFLAG_RECEPTIVE,
    SFLAG_TOUCH_L, SFLAG_TOUCH_R, SFLAG_PAIN_L, SFLAG_PAIN_R,
    SFLAG_BIRD_ATTACK, SFLAG_MEAL, SFLAG_MATED, SFLAG_TOXIN_CRAMP,
    SFLAG_IN_BURROW, SFLAG_SPERMATHECA,
    EGG_ACK_ACCEPTED,
    FMT_CLIENT_TICK_HDR,
    FMT_SERVER_TICK_HDR, SZ_SERVER_TICK_HDR,
    FMT_TICK_FOOD, SZ_TICK_FOOD,
    FMT_TICK_BIRD, SZ_TICK_BIRD,
    FMT_TICK_PEBBLE, SZ_TICK_PEBBLE,
    FMT_TICK_PEER, SZ_TICK_PEER,
    FMT_EGG_LAY_HDR, FMT_EGG_ACK, SZ_EGG_ACK,
    FMT_REBIRTH_TCP,
)
from systems.simulator import refresh_synaptic_maturity_numba
from systems.state_manager import _upgrade_physio_tail_if_compatible


def _safe_soul_path(client_id: int, requested_path: str) -> str:
    """Prevents client soul saves from ever overwriting evolutionary tier_*_best.npz vaults."""
    default_path = os.path.join("champions", f"client_{int(client_id)}_soul.npz")
    if not requested_path:
        return default_path
    base = os.path.basename(requested_path)
    if base.startswith("tier_") and base.endswith("_best.npz"):
        print(f"⚠️ Refusing to overwrite vault {requested_path}; redirecting soul save to {default_path}")
        return default_path
    return requested_path


def _is_in_burrow_py(px, py, env_objects):
    for b_i in range(3):
        if env_objects[16 + b_i, 4] > 0.5:
            br = env_objects[16 + b_i, 2]
            dx = px - env_objects[16 + b_i, 0]
            dy = py - env_objects[16 + b_i, 1]
            if (dx * dx + dy * dy) <= (br * br):
                return True
    return False


class MMOClient:
    """
    Importable v12 autonomous biological client supporting dual-channel UDP+TCP MMO,
    Priority 4 ecology, realized-kinematics cerebellar/grid anchoring, oestrous heat
    behaviour, and Dale-compliant somatic soul persistence.
    """
    def __init__(
        self,
        client_id: int = 1,
        dna_path: str = "",
        dna_array=None,
        schema_path: str = "species_org_v12.json",
        server_ip: str = SERVER_IP,
        server_port: int = SERVER_PORT,
        tier: int = 6,
        seed: int = 839149,
        soul_path: str = "",
        save_soul: bool = True,
    ):
        self.client_id = int(client_id)
        self.schema_path = schema_path
        self.server_ip = server_ip
        self.server_port = int(server_port)
        self.tier = int(tier)
        self.seed = int(seed)
        self.save_soul_enabled = bool(save_soul)
        self.soul_path = _safe_soul_path(self.client_id, soul_path)

        with open(self.schema_path, "r") as f:
            self.schema_str = f.read()

        self.blueprint = OrganismBlueprint(self.schema_path, seed=self.seed)
        self.curriculum = Curriculum(blueprint=self.blueprint, seed=self.seed)
        bp = self.blueprint
        N = bp.num_neurons
        D = bp.num_domains
        self.num_neurons = N
        self.num_domains = D
        self.num_motors = len(bp.motor_nodes)

        # 1. Load initial germline genome (immutable Weismann copy)
        if dna_array is not None:
            loaded_dna = np.asarray(dna_array, dtype=np.float64).copy()
        elif dna_path and os.path.exists(dna_path):
            with np.load(dna_path) as data:
                raw = data['weights'] if 'weights' in data else data['dna']
                loaded_dna = np.asarray(raw, dtype=np.float64).copy()
        else:
            loaded_dna = generate_dna(bp, self.curriculum, target_tier=self.tier)

        loaded_dna = _upgrade_physio_tail_if_compatible(loaded_dna, bp, bp.dna_length)
        self.germline_dna = loaded_dna.copy()

        # World/tier parameters (updated by server OP_ACK / OP_ADOPT_EGG)
        active_tier = self.curriculum.get_tier(self.tier)
        self.env_width = 1000.0
        self.env_height = 800.0
        self.max_stomach = float(active_tier.max_stomach if getattr(active_tier, 'max_stomach', None) is not None else bp.max_stomach)
        self.food_yield = float(active_tier.food_yield if getattr(active_tier, 'food_yield', None) is not None else 500.0)
        self.egg_cost = float(active_tier.egg_cost if getattr(active_tier, 'egg_cost', None) is not None else (0.35 * self.max_stomach))
        self.connectome_ratio_u = float(getattr(active_tier, 'connectome_ratio_u', 1.0))
        self.radius_ratio_r = float(getattr(active_tier, 'radius_ratio_r', 1.0))
        self.env_objects = np.zeros((32, 6), dtype=np.float64)
        self.foods_meta = np.zeros((64, 5), dtype=np.float64)

        # Phylogenetic & tier masks
        self.allowed_node_mask = np.zeros(N, dtype=np.bool_)
        self.allowed_node_mask[self.curriculum.get_all_unlocked_nodes_up_to(self.tier)] = True
        self.phylogenetic_mask = np.zeros(N, dtype=np.bool_)
        if self.tier > 0:
            self.phylogenetic_mask[self.curriculum.get_all_unlocked_nodes_up_to(self.tier - 1)] = True
        self.flat_tier_mask = np.outer(self.allowed_node_mask, self.allowed_node_mask).flatten().astype(np.float64)
        self.combined_tier_anatomy_mask = bp.flat_anatomy_mask * self.flat_tier_mask
        self.dom_active_sync = np.array(
            [any(self.allowed_node_mask[bp.astrocyte_domains[d]]) if d < len(bp.astrocyte_domains) else False for d in range(D)],
            dtype=np.bool_
        )
        self.node_to_domain = np.zeros(N, dtype=np.int32)
        for d_idx, d_nodes in enumerate(bp.astrocyte_domains):
            for n_i in d_nodes:
                self.node_to_domain[n_i] = d_idx

        # Biological buffers (exact v12 shapes)
        self.weights = np.zeros(bp.synapse_count, dtype=np.float64)
        self.physio_dna = bp.physio_start.copy()
        self.worm_decay = float(self.physio_dna[1])
        self.worm_cpg = max(1, int(self.physio_dna[2]))
        self.activations = np.zeros(N, dtype=np.float64)
        self.inputs = np.zeros(N, dtype=np.float64)
        self.calcium = np.zeros(N, dtype=np.float64)
        self.vesicles = np.full(N, bp.max_vesicle_pool, dtype=np.float64)
        self.node_traces = np.zeros(N, dtype=np.float64)
        self.astrocyte_gaba = np.full(D, bp.max_astrocyte_gaba, dtype=np.float64)
        self.ambient_gaba = np.zeros(D, dtype=np.float64)
        self.dopamine = np.zeros(D, dtype=np.float64)
        self.serotonin = np.zeros(D, dtype=np.float64)
        self.norepinephrine = np.zeros(D, dtype=np.float64)
        self.acetylcholine = np.ones(D, dtype=np.float64)
        self.domain_calcium = np.zeros(D, dtype=np.float64)
        self.domain_potassium = np.full(D, 4.0, dtype=np.float64)
        self.domain_lactate = np.full(D, 1.5, dtype=np.float64)
        self.domain_ip3 = np.zeros(D, dtype=np.float64)
        self.domain_d_serine = np.full(D, 0.35, dtype=np.float64)
        self.domain_glycine = np.full(D, 0.20, dtype=np.float64)
        self.oxytocin = np.zeros(D, dtype=np.float64)
        self.oxt_metabolite = np.zeros(D, dtype=np.float64)
        self.ecb_2ag = np.zeros(N, dtype=np.float64)
        self.lhb_state = np.array([0.0, 0.0, 0.0, 0.0, 0.25, 0.25, 0.0], dtype=np.float64)
        self.cb_state = np.array([0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.iprgc_melanopsin = np.zeros(2, dtype=np.float64)
        self.lc_state = np.array([0.88, 0.15, 0.0, 0.0, 0.50, 0.15, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.cx43_state = np.zeros((D, 4), dtype=np.float64)
        self.cx43_state[:, 0] = 0.75
        self.dopegal = np.full(D, 1.4, dtype=np.float64)
        self.signal_history = np.zeros((4, N), dtype=np.float64)
        self.gaba_b_clamp = np.zeros(N, dtype=np.float64)
        self.syncytium_weights = bp.syncytium_init_weights.copy() if hasattr(bp, "syncytium_init_weights") else bp.syncytium_adjacency.astype(np.float64).copy()
        self.domain_activity = np.zeros(D, dtype=np.float64)
        self.domain_metab_state = np.zeros(D, dtype=np.float64)
        self.node_metab_weight = np.asarray(getattr(bp, 'node_metab_weight', np.full(N, 0.75, dtype=np.float64)), dtype=np.float64)
        self.node_synaptic_maturity = np.ones(N, dtype=np.float64)
        self.raw_bird_odor = np.zeros(max(2, len(getattr(bp, 'bird_sensor_nodes', []))), dtype=np.float64)
        self.bird_odor_state = np.zeros(16, dtype=np.float64)
        self.bird_odor_state[0] = 1.0
        self.bird_odor_state[1] = 1.0
        self.metab_ema_state = np.array([0.85, 0.0], dtype=np.float64)
        self.brain_rng_state = np.array([random.getrandbits(63) | 1, random.getrandbits(63) | 1], dtype=np.uint64)

        self.melatonin = np.zeros(1, dtype=np.float64)
        self.coma_counter = np.zeros(2, dtype=np.int64)
        self.refractory_timers = np.zeros(N, dtype=np.float64)
        self.signals = np.zeros(N, dtype=np.float64)
        self.adenosine_pool = np.zeros(D, dtype=np.float64)
        self.metabolic_waste = np.zeros(N, dtype=np.float64)
        self.vlpo_state = np.zeros(5, dtype=np.int32)
        self.stomach = np.array([self.max_stomach], dtype=np.float64)
        self.neuron_health = np.ones(N, dtype=np.float64)
        self.neuron_fatigue = np.zeros(N, dtype=np.float64)
        self.synaptic_tags = np.zeros(bp.synapse_count, dtype=np.float64)
        self.p_struct = np.zeros(bp.synapse_count, dtype=np.float32)
        self.cog_state = np.zeros((6, N), dtype=np.float64)
        self.vesicular_zinc = np.ones(N, dtype=np.float64)
        self.sac_ach = np.zeros(N, dtype=np.float64)
        self.sac_gaba = np.zeros(N, dtype=np.float64)
        self.nitric_oxide = np.zeros(N, dtype=np.float64)
        self.circadian_phase = np.zeros(1, dtype=np.float64)
        self.resurrected_nodes = np.zeros(N, dtype=np.bool_)
        self.resurrected_domains = np.zeros(N, dtype=np.int32)
        self.rem_ach = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.satiety_cck = np.zeros(1, dtype=np.float64)
        self.satiety_leptin = np.full(1, 0.5, dtype=np.float64)
        self.satiety_ghrelin = np.zeros(1, dtype=np.float64)
        self.a1_receptors = np.zeros(D, dtype=np.float64)
        self.brain_scratch_nf = np.zeros((12, N), dtype=np.float64)
        self.brain_scratch_nb = np.zeros((1, N), dtype=np.bool_)
        self.brain_scratch_df = np.zeros((18, D), dtype=np.float64)
        self.brain_scratch_di = np.zeros((5, D), dtype=np.int32)
        self.brain_scratch_db = np.zeros((11, D), dtype=np.bool_)

        max_syn = bp.synapse_count
        self.csr_indices = np.zeros(max_syn, dtype=np.int32)
        self.csr_indptr = np.zeros(N + 1, dtype=np.int32)
        self.csc_indices = np.zeros(max_syn, dtype=np.int32)
        self.csc_indptr = np.zeros(N + 1, dtype=np.int32)

        # Lifecycle & networking state
        self.session_token = 0
        self.tcp_sock = None
        self.udp_sock = None
        self.tcp_buf = TcpFrameBuffer()
        self.frames_lived = 0
        self.ticks_processed = 0
        self.oestrous_phase = 0.0
        self.oestrous_stage = 0
        self.egg_cooldown = 0
        self.clutch_seq = 0
        self.pending_clutch_seq = 0
        self.pending_clutch_time = 0.0
        self.is_perished = False
        self.last_rebirth_attempt = 0.0
        self.last_brain_atp_burned = 0.0
        self.motor_intents = [0.0] * self.num_motors
        self.last_cflags = 0
        self.adoptions_count = 0
        self.eggs_accepted_count = 0
        self.mated_events_count = 0

        self.reinitialize_biology(self.germline_dna)

    def reinitialize_biology(self, new_dna):
        """Full v12 developmental reset: PCDH culling, CSR/CSC build, PNN scaffold, and maturity."""
        bp = self.blueprint
        N = self.num_neurons
        new_dna = _upgrade_physio_tail_if_compatible(np.asarray(new_dna, dtype=np.float64), bp, bp.dna_length)
        self.germline_dna = new_dna.copy()
        self.weights = np.abs(self.germline_dna[:bp.synapse_count]) * self.combined_tier_anatomy_mask
        self.physio_dna = self.germline_dna[bp.synapse_count:].copy()
        self.worm_decay = float(self.physio_dna[1])
        self.worm_cpg = max(1, int(self.physio_dna[2]))
        p_emb = float(self.physio_dna[18])
        p_juv = float(self.physio_dna[19])
        self.egg_cooldown = int(p_emb + p_juv)
        self.frames_lived = 0

        self.neuron_health.fill(1.0)
        self.neuron_health[~self.allowed_node_mask] = 0.0
        apply_pcdh_culling(
            N, self.weights, self.neuron_health,
            bp.distance_buffer, bp.protected_nodes_mask, bp.node_biophysics_type,
            r_crowd=3.5, crowd_capacity=6, survival_coeff=0.08,
            phylogenetic_mask=self.phylogenetic_mask,
            flat_anatomy_mask=bp.flat_anatomy_mask,
            pcdh_nbr_indices=getattr(bp, 'pcdh_nbr_indices', None),
            pcdh_nbr_indptr=getattr(bp, 'pcdh_nbr_indptr', None),
            pcdh_r_crowd=getattr(bp, 'pcdh_r_crowd', 3.5),
        )

        compile_sparse_matrices_numba(self.weights, N, self.csr_indices, self.csr_indptr, self.csc_indices, self.csc_indptr)
        init_p_struct_pnn(self.weights, bp.node_biophysics_type, N, self.p_struct, self.csr_indices, self.csr_indptr, getattr(bp, 'purkinje_nodes', None))
        refresh_synaptic_maturity_numba(self.weights, N, self.allowed_node_mask, self.node_synaptic_maturity, self.csr_indices, self.csr_indptr)

        self.activations.fill(0.0)
        self.inputs.fill(0.0)
        self.signals.fill(0.0)
        self.calcium.fill(0.0)
        self.vesicles.fill(bp.max_vesicle_pool)
        self.vesicular_zinc.fill(1.0)
        self.sac_ach.fill(0.0)
        self.sac_gaba.fill(0.0)
        self.node_traces.fill(0.0)
        self.astrocyte_gaba.fill(bp.max_astrocyte_gaba)
        self.ambient_gaba.fill(0.0)
        self.dopamine.fill(0.0)
        self.serotonin.fill(0.0)
        self.norepinephrine.fill(0.0)
        self.acetylcholine.fill(1.0)
        self.adenosine_pool.fill(0.0)
        self.metabolic_waste.fill(0.0)
        self.neuron_fatigue.fill(0.0)
        self.synaptic_tags.fill(0.0)
        self.cog_state.fill(0.0)
        self.nitric_oxide.fill(0.0)
        self.ecb_2ag.fill(0.0)
        self.domain_d_serine.fill(0.35)
        self.domain_glycine.fill(0.20)
        self.domain_potassium.fill(4.0)
        self.domain_lactate.fill(1.5)
        self.domain_ip3.fill(0.0)
        self.oxytocin.fill(0.0)
        self.oxt_metabolite.fill(0.0)
        self.lhb_state[:] = [0.0, 0.0, 0.0, 0.0, 0.25, 0.25, 0.0]
        self.cb_state[:] = [0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.iprgc_melanopsin.fill(0.0)
        self.lc_state[:] = [0.88, 0.15, 0.0, 0.0, 0.50, 0.15, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.cx43_state.fill(0.0)
        self.cx43_state[:, 0] = 0.75
        self.dopegal.fill(1.4)
        self.signal_history.fill(0.0)
        self.gaba_b_clamp.fill(0.0)
        self.domain_activity.fill(0.0)
        self.domain_metab_state.fill(0.0)
        self.raw_bird_odor.fill(0.0)
        self.bird_odor_state.fill(0.0)
        self.bird_odor_state[0] = 1.0
        self.bird_odor_state[1] = 1.0
        self.metab_ema_state[:] = [0.85, 0.0]
        self.rem_ach[:] = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
        self.satiety_cck.fill(0.0)
        self.satiety_leptin.fill(0.5)
        self.satiety_ghrelin.fill(0.0)
        self.a1_receptors.fill(0.0)
        self.resurrected_nodes.fill(False)
        self.resurrected_domains.fill(0)
        self.stomach[0] = self.max_stomach
        self.coma_counter.fill(0)
        self.vlpo_state.fill(0)
        self.pending_clutch_seq = 0

    def connect(self, timeout: float = 5.0):
        """Establishes TCP handshake on port 5555 and binds non-blocking UDP socket."""
        self.tcp_sock = socket.create_connection((self.server_ip, self.server_port), timeout=timeout)
        hs_payload = pack_handshake_tcp(self.client_id, self.tier, self.schema_str, self.germline_dna)
        send_tcp_frame(self.tcp_sock, OP_HANDSHAKE, hs_payload)
        op, payload = recv_tcp_frame_blocking(self.tcp_sock, timeout=timeout)

        if op == OP_ACK:
            info = unpack_ack_tcp(payload)
            self._apply_world_info(info)
            self.session_token = info['token']
            self.oestrous_phase = info['init_oestrous_phase']
        elif op == OP_ADOPT_EGG:
            info = unpack_adopt_egg_tcp(payload)
            self._apply_world_info(info)
            self.session_token = info['token']
            self.oestrous_phase = info['init_oestrous_phase']
            self.reinitialize_biology(info['zygote_dna'])
            self.adoptions_count += 1
        elif op == OP_ERROR:
            raise RuntimeError(f"Server rejected handshake for client #{self.client_id}")
        else:
            raise RuntimeError(f"Unexpected handshake reply opcode: {op}")

        self.tcp_sock.setblocking(False)
        self.udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.udp_sock.setblocking(False)
        self.send_intent_udp()

    def _apply_world_info(self, info: dict):
        self.env_width = float(info['env_width'])
        self.env_height = float(info['env_height'])
        self.max_stomach = float(info['max_stomach'])
        self.food_yield = float(info['food_yield'])
        self.egg_cost = float(info['egg_cost'])
        self.connectome_ratio_u = float(info['connectome_ratio_u'])
        self.radius_ratio_r = float(info['radius_ratio_r'])
        self.env_objects[:, :] = info['env_objects']
        self.stomach[0] = self.max_stomach

    def build_intent_packet(self) -> bytes:
        hdr = struct.pack(
            FMT_CLIENT_TICK_HDR,
            OP_TICK, self.client_id, self.session_token,
            self.last_cflags, int(self.vlpo_state[0]), int(self.oestrous_stage),
            self.num_motors, float(self.oestrous_phase), float(self.last_brain_atp_burned)
        )
        return hdr + struct.pack(f'<{self.num_motors}f', *self.motor_intents)

    def send_intent_udp(self):
        if self.udp_sock is not None:
            self.udp_sock.sendto(self.build_intent_packet(), (self.server_ip, self.server_port))

    def process_server_tick(self, data: bytes, now: float):
        if len(data) < SZ_SERVER_TICK_HDR:
            return
        (
            _, _,
            w_x, w_y, w_angle, v_real, omega_real,
            w_stomach, w_max_stomach, w_health, body_temp_c,
            sun_intensity, sun_x, sun_y, ambient_temp, wind_x, wind_y,
            sflags, carried_pebble, server_oes_stage,
            num_foods, num_birds, num_pebbles, num_peers
        ) = struct.unpack(FMT_SERVER_TICK_HDR, data[:SZ_SERVER_TICK_HDR])

        self.max_stomach = float(w_max_stomach)
        self.stomach[0] = float(w_stomach)
        self.oestrous_stage = int(server_oes_stage)
        self.env_objects[25, 0] = float(carried_pebble)
        self.env_objects[25, 3] = float(body_temp_c)
        self.env_objects[25, 4] = 1.0 if (sflags & SFLAG_IN_BURROW) else 0.0

        off = SZ_SERVER_TICK_HDR
        foods_x = np.zeros(num_foods, dtype=np.float64)
        foods_y = np.zeros(num_foods, dtype=np.float64)
        foods_active = np.zeros(num_foods, dtype=np.bool_)
        for f in range(num_foods):
            fx, fy, k_b, m_b = struct.unpack(FMT_TICK_FOOD, data[off:off + SZ_TICK_FOOD])
            off += SZ_TICK_FOOD
            foods_x[f] = fx
            foods_y[f] = fy
            if k_b == 255:
                foods_active[f] = False
                if f < len(self.foods_meta):
                    self.foods_meta[f, 0] = 0.0
            else:
                foods_active[f] = True
                if f < len(self.foods_meta):
                    self.foods_meta[f, 0] = float(k_b)
                    self.foods_meta[f, 1] = float(m_b)

        birds_x = np.zeros(max(1, num_birds), dtype=np.float32)
        birds_y = np.zeros(max(1, num_birds), dtype=np.float32)
        birds_active = np.zeros(max(1, num_birds), dtype=np.bool_)
        birds_state = np.zeros(max(1, num_birds), dtype=np.uint32)
        for b in range(num_birds):
            bx, by, bs = struct.unpack(FMT_TICK_BIRD, data[off:off + SZ_TICK_BIRD])
            off += SZ_TICK_BIRD
            birds_x[b] = bx
            birds_y[b] = by
            birds_active[b] = True
            birds_state[b] = bs

        for p_i in range(min(6, num_pebbles)):
            px, py, _holder = struct.unpack(FMT_TICK_PEBBLE, data[off:off + SZ_TICK_PEBBLE])
            off += SZ_TICK_PEBBLE
            self.env_objects[19 + p_i, 0] = px
            self.env_objects[19 + p_i, 1] = py
            self.env_objects[19 + p_i, 4] = 1.0

        peers_x = np.zeros(max(1, num_peers), dtype=np.float64)
        peers_y = np.zeros(max(1, num_peers), dtype=np.float64)
        peers_active = np.zeros(max(1, num_peers), dtype=np.bool_)
        has_peer_near = False
        for p in range(num_peers):
            _pw, pwx, pwy, _pa, _po, _pf = struct.unpack(FMT_TICK_PEER, data[off:off + SZ_TICK_PEER])
            off += SZ_TICK_PEER
            peers_x[p] = pwx
            peers_y[p] = pwy
            peers_active[p] = True
            if math.hypot(pwx - w_x, pwy - w_y) <= 45.0:
                has_peer_near = True

        # Post-mating & oestrous neuroendocrine pulses
        if sflags & SFLAG_MATED:
            self.mated_events_count += 1
            self.oxytocin[:] = np.minimum(5.0, self.oxytocin + 0.45)
            self.dopamine[:] = np.minimum(5.0, self.dopamine + 0.35)
        if self.oestrous_stage == OESTRUS_OESTRUS:
            self.oxytocin[:] = np.minimum(5.0, self.oxytocin + 0.015)
            if num_peers > 0:
                self.dopamine[:] = np.minimum(5.0, self.dopamine + 0.01)

        bp = self.blueprint
        self.inputs.fill(0.0)

        # Full v12 Priority 4 sensory pipelines
        calculate_olfactory_signals(
            w_x, w_y, w_angle, bp.head_radius,
            foods_x, foods_y, foods_active,
            bp.food_sensor_nodes, bp.food_sensor_angles, bp.food_sensor_radii,
            50.0, self.inputs, wind_x, wind_y, self.frames_lived,
            None, self.foods_meta[:num_foods], getattr(bp, 'sensor_meta', None), self.env_objects
        )
        calculate_olfactory_signals(
            w_x, w_y, w_angle, bp.head_radius,
            birds_x, birds_y, birds_active,
            bp.bird_sensor_nodes, bp.bird_sensor_angles, bp.bird_sensor_radii,
            50.0, self.inputs, wind_x, wind_y, self.frames_lived,
            self.raw_bird_odor, None, None, self.env_objects
        )
        if hasattr(bp, 'bots_sensor_nodes') and num_peers > 0:
            calculate_olfactory_signals(
                w_x, w_y, w_angle, bp.head_radius,
                peers_x, peers_y, peers_active,
                bp.bots_sensor_nodes, bp.bots_sensor_angles, bp.bots_sensor_radii,
                50.0, self.inputs, wind_x, wind_y, self.frames_lived,
                None, None, None, self.env_objects
            )

        calculate_tactile_signals(
            w_x, w_y, w_angle, bp.head_radius,
            foods_x, foods_y, foods_active,
            bp.tactile_sensor_nodes, bp.tactile_sensor_angles, bp.tactile_sensor_radii,
            self.inputs, self.env_width, self.env_height,
            peers_x, peers_y, peers_active, self.env_objects
        )

        # Stereo thermoreception including local microclimates & peer huddling warmth
        smeta = getattr(bp, 'sensor_meta', None)
        if smeta is not None:
            huddle_warmth = 0.0
            raw_t = local_temperature_at(w_x, w_y, ambient_temp, sun_intensity, sun_x, sun_y, self.env_objects)
            if raw_t < 20.0 and num_peers > 0:
                hs = 0.0
                for p in range(num_peers):
                    hd = math.hypot(w_x - peers_x[p], w_y - peers_y[p])
                    if hd < 60.0:
                        hs += 1.0 - (hd / 60.0)
                if hs > 0.0:
                    huddle_warmth = (20.0 - raw_t) * min(0.85, 0.55 * hs)
            for h_i in range(int(smeta[15, 0])):
                idx_h = int(smeta[h_i, 0])
                if 0 <= idx_h < len(self.inputs):
                    ah = w_angle + smeta[h_i, 1]
                    rh = bp.head_radius * smeta[h_i, 2]
                    ts = local_temperature_at(w_x + math.cos(ah) * rh, w_y + math.sin(ah) * rh, ambient_temp, sun_intensity, sun_x, sun_y, self.env_objects) + huddle_warmth
                    self.inputs[idx_h] = min(1.0, (ts - 25.0) / 25.0) if ts > 25.0 else 0.0
            for c_i in range(int(smeta[15, 1])):
                idx_c = int(smeta[2 + c_i, 0])
                if 0 <= idx_c < len(self.inputs):
                    ac = w_angle + smeta[2 + c_i, 1]
                    rc = bp.head_radius * smeta[2 + c_i, 2]
                    ts = local_temperature_at(w_x + math.cos(ac) * rc, w_y + math.sin(ac) * rc, ambient_temp, sun_intensity, sun_x, sun_y, self.env_objects) + huddle_warmth
                    self.inputs[idx_c] = min(1.0, (20.0 - ts) / 20.0) if ts < 20.0 else 0.0
        else:
            calculate_thermal_sensors(body_temp_c, self.inputs, bp.hot_sensor_indices, bp.cold_sensor_indices)

        # Dual 8x8 3D retinotopic vision with birds_state, peers, rocks & food morphs
        calculate_retinotopic_vision(
            w_x, w_y, w_angle, -30.0, 60.0, 8, 8, bp.idx_eye_l,
            foods_x, foods_y, foods_active, 5.0,
            birds_x, birds_y, birds_active, 8.0,
            self.env_width, self.env_height, self.inputs,
            sun_x, sun_y, sun_intensity, birds_state,
            peers_x, peers_y, peers_active, 8.0,
            self.env_objects, self.foods_meta[:num_foods]
        )
        calculate_retinotopic_vision(
            w_x, w_y, w_angle, 30.0, 60.0, 8, 8, bp.idx_eye_r,
            foods_x, foods_y, foods_active, 5.0,
            birds_x, birds_y, birds_active, 8.0,
            self.env_width, self.env_height, self.inputs,
            sun_x, sun_y, sun_intensity, birds_state,
            peers_x, peers_y, peers_active, 8.0,
            self.env_objects, self.foods_meta[:num_foods]
        )

        # Touch, bilateral pain, and spinothalamic amygdala drives
        touch_l = bool(sflags & SFLAG_TOUCH_L)
        touch_r = bool(sflags & SFLAG_TOUCH_R)
        pain_l = bool(sflags & SFLAG_PAIN_L)
        pain_r = bool(sflags & SFLAG_PAIN_R)
        bird_attack = bool(sflags & SFLAG_BIRD_ATTACK)
        meal_trig = bool(sflags & SFLAG_MEAL)
        toxin_cramp = bool(sflags & SFLAG_TOXIN_CRAMP)

        if touch_l and bp.idx_touch_l >= 0: self.inputs[bp.idx_touch_l] = max(self.inputs[bp.idx_touch_l], 1.0)
        if touch_r and bp.idx_touch_r >= 0: self.inputs[bp.idx_touch_r] = max(self.inputs[bp.idx_touch_r], 1.0)
        if pain_l and bp.idx_pain_l >= 0: self.inputs[bp.idx_pain_l] = 1.0
        if pain_r and bp.idx_pain_r >= 0: self.inputs[bp.idx_pain_r] = 1.0
        if bird_attack and bp.idx_pain_int >= 0: self.inputs[bp.idx_pain_int] = 1.0

        sp_l = max(1.0 if bird_attack else 0.0, 1.0 if pain_l else 0.0)
        sp_r = max(1.0 if bird_attack else 0.0, 1.0 if pain_r else 0.0)
        if bp.idx_amygdala_cea >= 0: self.inputs[bp.idx_amygdala_cea] = sp_l
        if bp.idx_amygdala_bla >= 0: self.inputs[bp.idx_amygdala_bla] = min(1.0, 0.5 * sp_l)
        if bp.idx_amygdala_cea_r >= 0: self.inputs[bp.idx_amygdala_cea_r] = sp_r
        if bp.idx_amygdala_bla_r >= 0: self.inputs[bp.idx_amygdala_bla_r] = min(1.0, 0.5 * sp_r)

        # Interoception & delayed visceral CTA cramp
        stomach_ratio = max(0.0, min(1.0, self.stomach[0] / max(1.0, self.max_stomach)))
        if bp.idx_hunger_hypothalamus >= 0:
            self.inputs[bp.idx_hunger_hypothalamus] = min(1.0, (0.45 - stomach_ratio) / 0.30) if stomach_ratio < 0.45 else 0.0
        if bp.idx_sated >= 0:
            self.inputs[bp.idx_sated] = min(1.0, (stomach_ratio - 0.50) / 0.35) if stomach_ratio > 0.50 else 0.0
        if bp.idx_stomach_cramp >= 0:
            cramp_v = min(1.0, (0.10 - stomach_ratio) / 0.08) if stomach_ratio < 0.10 else 0.0
            if toxin_cramp:
                cramp_v = max(cramp_v, 0.92)
            self.inputs[bp.idx_stomach_cramp] = cramp_v

        if meal_trig:
            self.satiety_cck[0] = min(1.0, self.satiety_cck[0] + 0.35)
            orexin_lvl = max(0.0, min(1.0, (self.satiety_ghrelin[0] * 0.65) + ((1.0 - self.satiety_leptin[0]) * 0.35)))
            self.dopamine[:] += ((3.0 / self.num_domains) * (1.0 + (orexin_lvl * 2.0)))

        # Realized-kinematics cerebellar SPE + PoS_HD heading ring + MEC_GRID speed torus
        v_pred = max(0.0, float(self.cb_state[4]))
        omega_pred = float(self.cb_state[5])
        spe_l = max(0.0, min(1.5, abs(v_real - v_pred) + max(0.0, omega_pred - omega_real)))
        spe_r = max(0.0, min(1.5, abs(v_real - v_pred) + max(0.0, omega_real - omega_pred)))
        if bp.idx_vestib_proprio_l >= 0 and bp.idx_vestib_proprio_r >= 0:
            d_cb = int(self.node_to_domain[bp.idx_vestib_proprio_l])
            g_evs = 0.50 + 0.50 * min(1.0, float(self.acetylcholine[d_cb]))
            self.inputs[bp.idx_vestib_proprio_l] = max(0.0, min(1.0, (0.28 + v_real * 0.45 - omega_real * 1.25) * g_evs))
            self.inputs[bp.idx_vestib_proprio_r] = max(0.0, min(1.0, (0.28 + v_real * 0.45 + omega_real * 1.25) * g_evs))
        if bp.idx_io_climbing_l >= 0:
            self.inputs[bp.idx_io_climbing_l] = max(self.inputs[bp.idx_io_climbing_l], spe_l)
        if bp.idx_io_climbing_r >= 0:
            self.inputs[bp.idx_io_climbing_r] = max(self.inputs[bp.idx_io_climbing_r], spe_r)

        if v_real > 0.01 or abs(omega_real) > 0.005:
            spd_drive = min(1.0, v_real * 0.28)
            for i_h in getattr(bp, 'pos_hd_exc_nodes', ()):
                if self.allowed_node_mask[i_h]:
                    pref = (float(i_h % 6) / 6.0) * (2.0 * math.pi)
                    c_val = math.cos(w_angle - pref)
                    if c_val > 0.35:
                        self.inputs[i_h] = max(self.inputs[i_h], 0.35 + (0.45 * c_val))
            for i_g in getattr(bp, 'mec_grid_exc_nodes', ()):
                if self.allowed_node_mask[i_g]:
                    self.inputs[i_g] = max(self.inputs[i_g], spd_drive)

        # 6 biological sub-frames per 10Hz network tick
        accumulated = np.zeros(self.num_motors, dtype=np.float64)
        stomach_before = float(self.stomach[0])
        brain_dead = False
        p_emb = float(self.physio_dna[18])
        p_juv = float(self.physio_dna[19])
        min_mat = int(p_emb + p_juv)
        deferred_mask = getattr(bp, 'deferred_harrowing_mask', None)

        for _ in range(6):
            self.frames_lived += 1
            if self.worm_cpg > 0 and bp.idx_cpg_pacemaker >= 0:
                self.inputs[bp.idx_cpg_pacemaker] = math.sin(self.frames_lived * (2.0 * math.pi / float(self.worm_cpg)))
            if self.frames_lived % 60 == 0:
                refresh_synaptic_maturity_numba(self.weights, self.num_neurons, self.allowed_node_mask, self.node_synaptic_maturity, self.csr_indices, self.csr_indptr)

            brain_dead = brain_step(
                self.frames_lived,
                self.activations, self.weights, self.inputs, self.neuron_health,
                self.calcium, self.vesicles, self.node_traces,
                self.astrocyte_gaba, self.ambient_gaba, self.dopamine, self.serotonin,
                self.norepinephrine, self.acetylcholine, self.melatonin,
                self.stomach, self.max_stomach,
                self.allowed_node_mask, self.resurrected_nodes, self.resurrected_domains, self.coma_counter,
                self.refractory_timers, self.node_to_domain,
                self.signals, bp.node_signs,
                self.adenosine_pool, self.metabolic_waste,
                self.neuron_fatigue, self.synaptic_tags,
                self.csr_indices, self.csr_indptr, self.csc_indices, self.csc_indptr,
                bp.neuron_type, bp.distance_buffer, bp.r_max, bp.node_biophysics_type,
                self.vesicular_zinc, self.sac_ach, self.sac_gaba,
                self.num_neurons, bp.max_astrocyte_gaba, bp.gaba_recovery_rate,
                bp.gaba_atp_tax, bp.calcium_spike, bp.calcium_decay,
                bp.vesicle_depletion_rate, bp.vesicle_recovery_rate,
                self.num_domains, bp.trace_decay, self.worm_decay,
                bp.flat_domains, bp.domain_offsets, bp.max_vesicle_pool,
                self.physio_dna, bp.flat_anatomy_mask, self.flat_tier_mask,
                bp.protected_nodes_mask, bp.neuro_domains_mask,
                bp.idx_hunger_hypothalamus, bp.idx_amygdala_cea, bp.idx_sated,
                bp.idx_eye_l, bp.idx_eye_r,
                self.vlpo_state, bp.idx_pain_l, bp.idx_pain_r, bp.idx_pain_int,
                bp.motor_domain_mask,
                bp.coma_threshold, bp.toxic_threshold, bp.sleep_threshold,
                self.circadian_phase, bp.idx_scn, bp.hot_sensor_indices, bp.cold_sensor_indices,
                self.rem_ach, self.satiety_cck, self.satiety_leptin, self.satiety_ghrelin, self.a1_receptors,
                bp.fear_domains_mask, self.nitric_oxide,
                getattr(bp, 'idx_stomach_cramp', -1),
                getattr(bp, 'visual_domains_mask', None),
                getattr(bp, 'abgc_domains_mask', None),
                getattr(bp, 'dg_domains_mask', None),
                getattr(bp, 'idx_bite', -1),
                self.ecb_2ag, self.domain_ip3, self.domain_lactate,
                bp.idx_lhb_lateral, bp.idx_lhb_medial, self.lhb_state,
                self.domain_potassium, bp.idx_amygdala_bla, self.domain_d_serine, self.domain_glycine,
                self.cb_state,
                bp.idx_io_climbing_l, bp.idx_io_climbing_r,
                bp.idx_vestib_proprio_l, bp.idx_vestib_proprio_r,
                getattr(bp, 'aldoc_domains_mask', None),
                getattr(bp, 'cerebellar_domains_mask', None),
                self.oxytocin, self.oxt_metabolite, bp.idx_oxytocin_pvn,
                getattr(bp, 'idx_smell_bots_l', -1), getattr(bp, 'idx_smell_bots_r', -1),
                bp.idx_touch_l, bp.idx_touch_r,
                self.iprgc_melanopsin, sun_intensity, self.lc_state, self.cx43_state, self.dopegal,
                bp.node_hemisphere, bp.domain_hemisphere,
                self.signal_history, bp.splenial_seam_mask,
                bp.tau_callosum, bp.tau_callosum_fast,
                self.gaba_b_clamp,
                bp.idx_amygdala_bla_r, bp.idx_amygdala_cea_r,
                bp.idx_lhb_lateral_r, bp.idx_lhb_medial_r,
                getattr(bp, 'spinal_domain_mask', None),
                self.brain_rng_state,
                self.node_metab_weight, self.node_synaptic_maturity, self.connectome_ratio_u,
                self.raw_bird_odor, bp.bird_sensor_nodes, self.bird_odor_state, self.domain_metab_state,
                self.brain_scratch_nf, self.brain_scratch_nb,
                self.brain_scratch_df, self.brain_scratch_di, self.brain_scratch_db,
                self.p_struct, self.cog_state,
                getattr(bp, 'node_in_domain_pos', None),
                getattr(bp, 'hipp_pfc_nodes', None),
                True,
                getattr(bp, 'chemosensory_domains_mask', None),
                getattr(bp, 'node_subtype_id', None)
            )

            # Stage 1 & Heterochronous Stage 2 Harrowing
            if self.frames_lived == int(p_emb):
                pruned, _ = apply_the_harrowing(
                    self.num_neurons, self.weights, self.synaptic_tags, self.node_traces,
                    bp.protected_nodes_mask, 0.05, 0.04,
                    phylogenetic_mask=self.phylogenetic_mask, deferred_mask=deferred_mask, only_deferred=False
                )
                if pruned > 0:
                    compile_sparse_matrices_numba(self.weights, self.num_neurons, self.csr_indices, self.csr_indptr, self.csc_indices, self.csc_indptr)
            elif deferred_mask is not None and self.frames_lived == min_mat:
                pruned, _ = apply_the_harrowing(
                    self.num_neurons, self.weights, self.synaptic_tags, self.node_traces,
                    bp.protected_nodes_mask, 0.05, 0.04,
                    phylogenetic_mask=self.phylogenetic_mask, deferred_mask=deferred_mask, only_deferred=True
                )
                if pruned > 0:
                    compile_sparse_matrices_numba(self.weights, self.num_neurons, self.csr_indices, self.csr_indptr, self.csc_indices, self.csc_indptr)

            is_lpgi_frozen = (self.lc_state[10] > 0.5)
            for m_i, node_id in enumerate(bp.motor_nodes):
                if self.vlpo_state[0] == 0 and self.allowed_node_mask[node_id] and self.neuron_health[node_id] > 0.0:
                    twitch_onset = (0.65 if self.refractory_timers[node_id] == 0.0 else 0.22) * self.activations[node_id]
                    m_tension = min(1.0, max(self.calcium[node_id] / 0.90, twitch_onset))
                    if is_lpgi_frozen and node_id != bp.idx_bite:
                        m_tension *= 0.15
                else:
                    m_tension = 0.0
                accumulated[m_i] += m_tension

        self.last_brain_atp_burned = max(0.0, stomach_before - float(self.stomach[0]))
        step_gain = self.food_yield if meal_trig else 0.0
        self.metab_ema_state[0] = (0.97 * self.metab_ema_state[0]) + (0.03 * (self.last_brain_atp_burned / 6.0))
        self.metab_ema_state[1] = (0.985 * self.metab_ema_state[1]) + (0.015 * (step_gain - self.last_brain_atp_burned))

        for d in range(self.num_domains):
            d_nodes = bp.astrocyte_domains[d]
            if d_nodes:
                self.domain_calcium[d] = float(np.mean(self.calcium[d_nodes]))
                self.domain_activity[d] = float(np.mean(self.node_traces[d_nodes]))

        syncytium_step(
            self.num_domains, bp.syncytium_adjacency,
            self.dopamine, self.serotonin, self.norepinephrine, self.acetylcholine,
            self.adenosine_pool, self.stomach, self.max_stomach, self.vlpo_state, 6,
            self.domain_calcium, bp.seizure_threshold,
            self.domain_potassium, self.domain_lactate, self.domain_ip3,
            self.domain_d_serine, self.cx43_state, self.syncytium_weights,
            self.domain_activity, bp.domain_hemisphere, self.dom_active_sync,
            getattr(bp, 'syncytium_edges', None)
        )

        self.motor_intents = [float(accumulated[m_i] / 6.0) for m_i in range(self.num_motors)]
        if self.egg_cooldown > 0:
            self.egg_cooldown = max(0, self.egg_cooldown - 6)

        # Hybrid Capital-Income + Oestrous Heat receptivity gate
        intero_unlocked = (
            (bp.idx_sated >= 0 and self.allowed_node_mask[bp.idx_sated]) or
            (bp.idx_hunger_hypothalamus >= 0 and self.allowed_node_mask[bp.idx_hunger_hypothalamus])
        )
        capital_ok = (self.stomach[0] >= 0.70 * self.max_stomach) and ((not intero_unlocked) or self.satiety_leptin[0] >= 0.60)
        p_ema = float(self.metab_ema_state[0])
        f_net = float(self.metab_ema_state[1])
        dyn_thresh = min(0.75 * self.max_stomach, self.egg_cost + (2.0 * 280.0 * self.radius_ratio_r * p_ema))
        income_ok = (self.stomach[0] >= dyn_thresh) and ((not intero_unlocked) or self.satiety_leptin[0] >= 0.45) and (f_net >= 0.05 * p_ema)
        is_receptive = (
            self.vlpo_state[0] == 0
            and self.frames_lived >= min_mat
            and self.egg_cooldown <= 0
            and self.oestrous_stage == OESTRUS_OESTRUS
            and (capital_ok or income_ok)
            and self.stomach[0] >= self.egg_cost
        )

        cflags = 0
        if self.vlpo_state[0] > 0: cflags |= CFLAG_ASLEEP
        if self.lc_state[10] > 0.5: cflags |= CFLAG_FROZEN
        if is_receptive: cflags |= CFLAG_RECEPTIVE
        self.last_cflags = cflags

        # Compact UDP oviposition trigger (no 7.4 MB genome upload!)
        has_sperm = bool(sflags & SFLAG_SPERMATHECA)
        if is_receptive and (has_peer_near or has_sperm or num_peers == 0):
            if self.pending_clutch_seq == 0 or (now - self.pending_clutch_time) > 0.5:
                self.clutch_seq += 1
                self.pending_clutch_seq = self.clutch_seq
                self.pending_clutch_time = now
                egg_pkt = struct.pack(FMT_EGG_LAY_HDR, OP_EGG_LAY, self.client_id, self.session_token, self.clutch_seq, float(w_x), float(w_y))
                self.udp_sock.sendto(egg_pkt, (self.server_ip, self.server_port))

        # Check death & request TCP rebirth/adoption
        if w_health <= 0.0 or self.stomach[0] <= 0.0 or brain_dead:
            if (not self.is_perished) or (now - self.last_rebirth_attempt > 2.0):
                self.is_perished = True
                self.last_rebirth_attempt = now
                send_tcp_frame(self.tcp_sock, OP_REBIRTH, struct.pack(FMT_REBIRTH_TCP, self.client_id, self.session_token))
        else:
            self.is_perished = False

        self.ticks_processed += 1

    def poll_once(self, now: float = None):
        if now is None:
            now = time.time()
        # Non-blocking TCP lifecycle replies (OP_ADOPT_EGG / OP_ACK)
        if self.tcp_sock is not None:
            try:
                while True:
                    chunk = self.tcp_sock.recv(65536)
                    if not chunk:
                        break
                    for op, payload in self.tcp_buf.feed(chunk):
                        if op == OP_ADOPT_EGG:
                            info = unpack_adopt_egg_tcp(payload)
                            self._apply_world_info(info)
                            self.session_token = info['token']
                            self.oestrous_phase = info['init_oestrous_phase']
                            self.reinitialize_biology(info['zygote_dna'])
                            self.adoptions_count += 1
                            self.is_perished = False
                        elif op == OP_ACK:
                            info = unpack_ack_tcp(payload)
                            self._apply_world_info(info)
                            self.session_token = info['token']
                            self.oestrous_phase = info['init_oestrous_phase']
                            self.reinitialize_biology(self.germline_dna)
                            self.is_perished = False
            except BlockingIOError:
                pass

        # Non-blocking UDP ticks & egg acks
        if self.udp_sock is not None:
            try:
                while True:
                    data, _ = self.udp_sock.recvfrom(65535)
                    if not data:
                        continue
                    op = data[0]
                    if op == OP_TICK:
                        self.process_server_tick(data, now)
                    elif op == OP_EGG_ACK and len(data) >= SZ_EGG_ACK:
                        _, _cid, cseq, _eid, _sid, flags = struct.unpack(FMT_EGG_ACK, data[:SZ_EGG_ACK])
                        if cseq == self.pending_clutch_seq:
                            self.pending_clutch_seq = 0
                        if flags & EGG_ACK_ACCEPTED:
                            self.eggs_accepted_count += 1
                            self.egg_cooldown = 250
            except BlockingIOError:
                pass

    def save_soul(self) -> str:
        """
        "Saving the Soul": Atomically saves learned intra-lifetime somatic weights
        with Dale's Principle signs restored (never touches tier_*_best.npz vaults).
        """
        bp = self.blueprint
        N = self.num_neurons
        signed_syn = (np.abs(self.weights).reshape((N, N)) * bp.node_signs[:, None]).ravel()
        soul_dna = np.concatenate((signed_syn, self.physio_dna))
        os.makedirs(os.path.dirname(self.soul_path) or ".", exist_ok=True)
        tmp_path = self.soul_path[:-4] + ".tmp.npz" if self.soul_path.endswith(".npz") else self.soul_path + ".tmp.npz"
        np.savez(tmp_path, weights=soul_dna, time=np.int64(self.frames_lived), client_id=np.int64(self.client_id), seed=np.int64(self.seed))
        os.replace(tmp_path, self.soul_path)
        return self.soul_path

    def close(self):
        if self.save_soul_enabled:
            try:
                p = self.save_soul()
                print(f"💾 Saved Dale-signed somatic soul to {p}")
            except Exception as e:
                print(f"⚠️ Failed to save soul: {e}")
        if self.udp_sock is not None:
            try:
                self.udp_sock.sendto(struct.pack('<B I', OP_DISCONNECT, self.client_id), (self.server_ip, self.server_port))
            except OSError:
                pass
            self.udp_sock.close()
            self.udp_sock = None
        if self.tcp_sock is not None:
            try:
                self.tcp_sock.close()
            except OSError:
                pass
            self.tcp_sock = None

    def run(self, max_ticks: int = 0):
        stop = {'flag': False}
        def _sig_handler(_s, _f):
            stop['flag'] = True
        prev_term = signal.signal(signal.SIGTERM, _sig_handler)
        try:
            self.connect()
            print(f"🧬 Client #{self.client_id} connected to {self.server_ip}:{self.server_port} (Tier {self.tier})")
            while not stop['flag'] and (max_ticks <= 0 or self.ticks_processed < max_ticks):
                self.poll_once()
                self.send_intent_udp()
                time.sleep(0.016)
        except KeyboardInterrupt:
            print(f"\n🛑 Client #{self.client_id} shutting down...")
        finally:
            signal.signal(signal.SIGTERM, prev_term)
            self.close()


def main():
    parser = argparse.ArgumentParser(description="Autonomous v12 MMO Biological Client")
    parser.add_argument('--id', type=int, default=1)
    parser.add_argument('--dna', type=str, default="champions/tier_0_best.npz")
    parser.add_argument('--schema', type=str, default="species_org_v12.json")
    parser.add_argument('--server', type=str, default=SERVER_IP)
    parser.add_argument('--port', type=int, default=SERVER_PORT)
    parser.add_argument('--tier', type=int, default=6)
    parser.add_argument('--seed', type=int, default=839149)
    parser.add_argument('--soul-path', type=str, default="")
    parser.add_argument('--no-save-soul', action='store_true')
    parser.add_argument('--max-ticks', type=int, default=0)
    args = parser.parse_args()

    cli = MMOClient(
        client_id=args.id,
        dna_path=args.dna,
        schema_path=args.schema,
        server_ip=args.server,
        server_port=args.port,
        tier=args.tier,
        seed=args.seed,
        soul_path=args.soul_path,
        save_soul=(not args.no_save_soul),
    )
    cli.run(max_ticks=args.max_ticks)


if __name__ == "__main__":
    main()
