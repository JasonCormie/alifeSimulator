# client_gateway.py
# Dual-Channel Master Gateway for Multi-Core Hemispheric Split (L + R + Midline).
# Handles TCP lifecycle (OP_HANDSHAKE, OP_ADOPT_EGG, OP_REBIRTH) and UDP 10Hz ticks + OP_EGG_LAY.
# All comments strictly use Python # syntax throughout.
import argparse
import os
import socket
import struct
import sys
import time
import numpy as np

from core.curriculum import Curriculum
from core.genetics import generate_dna
from models.organism import OrganismBlueprint
from systems.ipc_shm import (
    OrganismSharedMemory,
    RING_BUFFER_DEPTH,
    SENSORY_SCALARS_COUNT,
    MAX_FOODS,
    MAX_BIRDS,
    MAX_OTHER_WORMS,
    MAX_MOTORS,
    EXT_V_REAL, EXT_OMEGA_REAL, EXT_MAX_STOMACH, EXT_FOOD_YIELD, EXT_EGG_COST,
    EXT_BODY_TEMP, EXT_WIND_X, EXT_WIND_Y, EXT_SFLAGS, EXT_CARRIED_PEBBLE,
    EXT_OESTRUS_STAGE, EXT_OESTRUS_PHASE, EXT_ADOPTION_EPOCH,
    EXT_FOODS_META_OFF, EXT_BIRDS_STATE_OFF, EXT_PEBBLES_OFF,
    EGRESS_OVIP_TRIG, EGRESS_EGG_X, EGRESS_EGG_Y, EGRESS_CFLAGS, EGRESS_BRAIN_ATP,
)
from systems.mmo_protocol import (
    SERVER_IP, SERVER_PORT,
    OP_HANDSHAKE, OP_TICK, OP_ACK, OP_ERROR, OP_DISCONNECT,
    OP_EGG_LAY, OP_ADOPT_EGG, OP_REBIRTH, OP_EGG_ACK,
    TcpFrameBuffer, send_tcp_frame, recv_tcp_frame_blocking,
    pack_handshake_tcp, pack_sparse_dna_bytes, unpack_ack_tcp, unpack_adopt_egg_tcp,
    FMT_SERVER_TICK_HDR, SZ_SERVER_TICK_HDR,
    FMT_TICK_FOOD, SZ_TICK_FOOD,
    FMT_TICK_BIRD, SZ_TICK_BIRD,
    FMT_TICK_PEBBLE, SZ_TICK_PEBBLE,
    FMT_TICK_PEER, SZ_TICK_PEER,
    FMT_CLIENT_TICK_HDR, FMT_EGG_LAY_HDR, FMT_EGG_ACK, SZ_EGG_ACK,
    FMT_REBIRTH_TCP,
)
from systems.state_manager import _upgrade_physio_tail_if_compatible


class ClientGateway:
    """Importable dual-channel SHM gateway coordinating HEMISPHERE_L, R, and MIDLINE_HUB."""
    def __init__(
        self,
        client_id: int = 1,
        schema_path: str = "species_org_v12.json",
        dna_path: str = "",
        dna_array=None,
        server_ip: str = SERVER_IP,
        server_port: int = SERVER_PORT,
        tier: int = 6,
        seed: int = 839149,
    ):
        self.client_id = int(client_id)
        self.schema_path = schema_path
        self.server_ip = server_ip
        self.server_port = int(server_port)
        self.tier = int(tier)
        self.seed = int(seed)

        with open(self.schema_path, "r") as f:
            self.schema_str = f.read()

        bp = OrganismBlueprint(self.schema_path, seed=self.seed)
        curr = Curriculum(blueprint=bp, seed=self.seed)
        if dna_array is not None:
            germline = np.asarray(dna_array, dtype=np.float64).copy()
        elif dna_path and os.path.exists(dna_path):
            with np.load(dna_path) as d:
                raw = d['weights'] if 'weights' in d else d['dna']
                germline = np.asarray(raw, dtype=np.float64).copy()
        else:
            germline = generate_dna(bp, curr, target_tier=self.tier)
        self.germline_dna = _upgrade_physio_tail_if_compatible(germline, bp, bp.dna_length)

        try:
            self.shm = OrganismSharedMemory(client_id=self.client_id, create=True)
        except FileExistsError:
            stale = OrganismSharedMemory(client_id=self.client_id, create=False)
            stale.close()
            stale_own = OrganismSharedMemory(client_id=self.client_id, create=False)
            stale_own.create = True
            stale_own.unlink()
            stale_own.close()
            self.shm = OrganismSharedMemory(client_id=self.client_id, create=True)

        self.tcp_sock = None
        self.udp_sock = None
        self.tcp_buf = TcpFrameBuffer()
        self.session_token = 0
        self.adoption_epoch = 1
        self.tick_counter = 0
        self.clutch_seq = 0
        self.max_stomach = float(bp.max_stomach)
        self.food_yield = 500.0
        self.egg_cost = 0.35 * self.max_stomach
        self.oestrous_phase = 0.0
        self.eggs_dispatched = 0

    def connect(self, timeout: float = 5.0):
        self.tcp_sock = socket.create_connection((self.server_ip, self.server_port), timeout=timeout)
        hs = pack_handshake_tcp(self.client_id, self.tier, self.schema_str, self.germline_dna)
        send_tcp_frame(self.tcp_sock, OP_HANDSHAKE, hs)
        op, payload = recv_tcp_frame_blocking(self.tcp_sock, timeout=timeout)

        if op == OP_ACK:
            info = unpack_ack_tcp(payload)
            self._publish_lifecycle(info, self.germline_dna)
        elif op == OP_ADOPT_EGG:
            info = unpack_adopt_egg_tcp(payload)
            self._publish_lifecycle(info, info['zygote_dna'])
        elif op == OP_ERROR:
            raise RuntimeError(f"Gateway handshake rejected for client #{self.client_id}")
        else:
            raise RuntimeError(f"Unexpected gateway handshake opcode: {op}")

        self.tcp_sock.setblocking(False)
        self.udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.udp_sock.setblocking(False)
        self._send_intent_udp(0, 0, 0, 0, 1, [0.0], 0.0)

    def _publish_lifecycle(self, info: dict, dna_arr: np.ndarray):
        self.session_token = int(info['token'])
        self.max_stomach = float(info['max_stomach'])
        self.food_yield = float(info['food_yield'])
        self.egg_cost = float(info['egg_cost'])
        self.oestrous_phase = float(info['init_oestrous_phase'])
        self.shm.arena_objects[:, :] = info['env_objects']
        self.adoption_epoch += 1
        self.shm.write_zygote_dna(self.adoption_epoch, pack_sparse_dna_bytes(dna_arr))

    def _send_intent_udp(self, cflags, sleep_stage, oes_stage, oes_phase, num_motors, motor_vals, brain_atp):
        hdr = struct.pack(
            FMT_CLIENT_TICK_HDR,
            OP_TICK, self.client_id, self.session_token,
            int(cflags), int(sleep_stage), int(oes_stage),
            int(num_motors), float(oes_phase), float(brain_atp)
        )
        pkt = hdr + struct.pack(f'<{num_motors}f', *motor_vals)
        self.udp_sock.sendto(pkt, (self.server_ip, self.server_port))

    def poll_once(self):
        # 1. Non-blocking TCP lifecycle replies
        if self.tcp_sock is not None:
            try:
                while True:
                    chunk = self.tcp_sock.recv(65536)
                    if not chunk:
                        break
                    for op, payload in self.tcp_buf.feed(chunk):
                        if op == OP_ADOPT_EGG:
                            info = unpack_adopt_egg_tcp(payload)
                            self._publish_lifecycle(info, info['zygote_dna'])
                        elif op == OP_ACK:
                            info = unpack_ack_tcp(payload)
                            self._publish_lifecycle(info, self.germline_dna)
            except BlockingIOError:
                pass

        # 2. Non-blocking UDP ticks
        if self.udp_sock is not None:
            try:
                while True:
                    data, _ = self.udp_sock.recvfrom(65535)
                    if not data:
                        continue
                    op = data[0]
                    if op == OP_TICK and len(data) >= SZ_SERVER_TICK_HDR:
                        self._handle_server_tick(data)
                    elif op == OP_EGG_ACK and len(data) >= SZ_EGG_ACK:
                        pass
            except BlockingIOError:
                pass

    def _handle_server_tick(self, data: bytes):
        (
            _, wid,
            w_x, w_y, w_angle, v_real, omega_real,
            w_stomach, w_max_stomach, w_health, body_temp_c,
            sun_intensity, sun_x, sun_y, ambient_temp, wind_x, wind_y,
            sflags, carried_pebble, server_oes_stage,
            num_foods, num_birds, num_pebbles, num_peers
        ) = struct.unpack(FMT_SERVER_TICK_HDR, data[:SZ_SERVER_TICK_HDR])

        if w_health <= 0.0 or w_stomach <= 0.0:
            if self.tick_counter % 10 == 0:
                send_tcp_frame(self.tcp_sock, OP_REBIRTH, struct.pack(FMT_REBIRTH_TCP, self.client_id, self.session_token))
            return

        ring_idx = self.tick_counter % RING_BUFFER_DEPTH
        s_slot = self.shm.sensory_ring[ring_idx]
        s_slot.fill(0.0)

        # Legacy indices [0..19] preserved identically
        s_slot[0] = float(self.tick_counter)
        s_slot[1] = float(wid)
        s_slot[2] = float(w_x)
        s_slot[3] = float(w_y)
        s_slot[4] = float(w_angle)
        s_slot[5] = float(w_stomach)
        s_slot[6] = float(w_health)
        s_slot[7] = float(sun_intensity)
        s_slot[8] = float(sun_x)
        s_slot[9] = float(sun_y)
        s_slot[10] = float(ambient_temp)
        s_slot[11] = 1.0 if (sflags & 1) else 0.0
        s_slot[12] = 1.0 if (sflags & 2) else 0.0
        s_slot[13] = 1.0 if (sflags & 4) else 0.0
        s_slot[14] = 1.0 if (sflags & 8) else 0.0
        s_slot[15] = 1.0 if (sflags & 16) else 0.0
        s_slot[16] = 1.0 if (sflags & 32) else 0.0
        s_slot[17] = float(min(num_foods, MAX_FOODS))
        s_slot[18] = float(min(num_birds, MAX_BIRDS))
        s_slot[19] = float(min(num_peers, MAX_OTHER_WORMS))

        off = SZ_SERVER_TICK_HDR
        c_f = SENSORY_SCALARS_COUNT
        for f in range(num_foods):
            fx, fy, k_b, m_b = struct.unpack(FMT_TICK_FOOD, data[off:off + SZ_TICK_FOOD])
            off += SZ_TICK_FOOD
            if f < MAX_FOODS:
                s_slot[c_f + f * 2] = fx
                s_slot[c_f + f * 2 + 1] = fy
                s_slot[EXT_FOODS_META_OFF + f] = float(k_b * 10 + m_b)

        c_b = SENSORY_SCALARS_COUNT + MAX_FOODS * 2
        for b in range(num_birds):
            bx, by, bs = struct.unpack(FMT_TICK_BIRD, data[off:off + SZ_TICK_BIRD])
            off += SZ_TICK_BIRD
            if b < MAX_BIRDS:
                s_slot[c_b + b * 2] = bx
                s_slot[c_b + b * 2 + 1] = by
                s_slot[EXT_BIRDS_STATE_OFF + b] = float(bs)

        for p_i in range(num_pebbles):
            px, py, phold = struct.unpack(FMT_TICK_PEBBLE, data[off:off + SZ_TICK_PEBBLE])
            off += SZ_TICK_PEBBLE
            if p_i < 6:
                s_slot[EXT_PEBBLES_OFF + p_i * 3] = px
                s_slot[EXT_PEBBLES_OFF + p_i * 3 + 1] = py
                s_slot[EXT_PEBBLES_OFF + p_i * 3 + 2] = float(phold)

        c_w = c_b + MAX_BIRDS * 2
        for p in range(num_peers):
            _pw, pwx, pwy, _pa, _po, _pf = struct.unpack(FMT_TICK_PEER, data[off:off + SZ_TICK_PEER])
            off += SZ_TICK_PEER
            if p < MAX_OTHER_WORMS:
                s_slot[c_w + p * 2] = pwx
                s_slot[c_w + p * 2 + 1] = pwy

        # Extended telemetry (>= 212)
        s_slot[EXT_V_REAL] = float(v_real)
        s_slot[EXT_OMEGA_REAL] = float(omega_real)
        s_slot[EXT_MAX_STOMACH] = float(w_max_stomach)
        s_slot[EXT_FOOD_YIELD] = float(self.food_yield)
        s_slot[EXT_EGG_COST] = float(self.egg_cost)
        s_slot[EXT_BODY_TEMP] = float(body_temp_c)
        s_slot[EXT_WIND_X] = float(wind_x)
        s_slot[EXT_WIND_Y] = float(wind_y)
        s_slot[EXT_SFLAGS] = float(sflags)
        s_slot[EXT_CARRIED_PEBBLE] = float(carried_pebble)
        s_slot[EXT_OESTRUS_STAGE] = float(server_oes_stage)
        s_slot[EXT_OESTRUS_PHASE] = float(self.oestrous_phase)
        s_slot[EXT_ADOPTION_EPOCH] = float(self.adoption_epoch)

        # Read egress intent produced by MIDLINE_HUB & dispatch UDP intent + OP_EGG_LAY
        egress = self.shm.egress_ring[ring_idx]
        sleep_stage = int(egress[1])
        num_motors = max(1, min(int(egress[2]), MAX_MOTORS))
        motor_vals = [float(egress[3 + m]) for m in range(num_motors)]
        cflags = int(egress[EGRESS_CFLAGS])
        if egress[0] > 0.5:
            cflags |= 1
        brain_atp = max(0.0, float(egress[EGRESS_BRAIN_ATP]))
        self._send_intent_udp(cflags, sleep_stage, server_oes_stage, self.oestrous_phase, num_motors, motor_vals, brain_atp)

        if egress[EGRESS_OVIP_TRIG] > 0.5:
            egg_x = float(egress[EGRESS_EGG_X])
            egg_y = float(egress[EGRESS_EGG_Y])
            egress[EGRESS_OVIP_TRIG] = 0.0
            self.clutch_seq += 1
            egg_pkt = struct.pack(FMT_EGG_LAY_HDR, OP_EGG_LAY, self.client_id, self.session_token, self.clutch_seq, egg_x, egg_y)
            self.udp_sock.sendto(egg_pkt, (self.server_ip, self.server_port))
            self.eggs_dispatched += 1

        self.tick_counter += 1

    def close(self):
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
        self.shm.close()
        self.shm.unlink()

    def run(self, max_ticks: int = 0):
        try:
            self.connect()
            print(f"🛰️ Gateway #{self.client_id} live -> {self.server_ip}:{self.server_port} (Tier {self.tier})")
            while max_ticks <= 0 or self.tick_counter < max_ticks:
                self.poll_once()
                time.sleep(0.005)
        except KeyboardInterrupt:
            print("\n🛑 Gateway shutting down...")
        finally:
            self.close()


def run_gateway():
    parser = argparse.ArgumentParser(description="ALife Dual-Channel Client Master Gateway (Hemispheric SHM)")
    parser.add_argument('--id', type=int, default=1)
    parser.add_argument('--schema', type=str, default="species_org_v12.json")
    parser.add_argument('--dna', type=str, default="")
    parser.add_argument('--server', type=str, default=SERVER_IP)
    parser.add_argument('--port', type=int, default=SERVER_PORT)
    parser.add_argument('--tier', type=int, default=6)
    parser.add_argument('--seed', type=int, default=839149)
    parser.add_argument('--max-ticks', type=int, default=0)
    args = parser.parse_args()

    gw = ClientGateway(
        client_id=args.id,
        schema_path=args.schema,
        dna_path=args.dna,
        server_ip=args.server,
        server_port=args.port,
        tier=args.tier,
        seed=args.seed,
    )
    gw.run(max_ticks=args.max_ticks)


if __name__ == "__main__":
    run_gateway()
