# test_priority5_mmo_sexual_reproduction.py
# Comprehensive verification suite for Priority 5:
# 1. Sparse float64+zlib TCP codec & single-MTU UDP packet sizes (< 1,500 B).
# 2. Infradian oestrous cycle gating, Whitten synchrony & hypothalamic amenorrhea.
# 3. Live in-situ sexual reproduction, spermathecal burrow laying, Weismann Barrier & facultative/obligate modes.
# 4. Priority 4 ecology parity (burrow immunity, pebbles/nuts, mimic CTA, brain_atp) & Dale-signed soul save.
# 5. Multi-core SHM gateway + 3-worker lockstep zygote adoption & offscreen spectator render.
# All tests use ephemeral localhost ports and /tmp directories (zero impact on champions/ or Tier 2).
import math
import os
import random
import socket
import struct
import tempfile
import threading
import time
import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from models.organism import OrganismBlueprint
from core.curriculum import Curriculum
from core.genetics import generate_dna
import server as srv_mod
import client as cli_mod
import client_gateway as gw_mod
import spectator as spec_mod
from partitions.hemisphere_worker import HemisphereWorker
from partitions.midline_hub import MidlineHubWorker
from systems.ipc_shm import OrganismSharedMemory, RING_BUFFER_DEPTH, EXT_ADOPTION_EPOCH
from systems.mmo_protocol import (
    OP_HANDSHAKE, OP_TICK, OP_EGG_LAY, OP_ADOPT_EGG, OP_REBIRTH, OP_EGG_ACK,
    OESTRUS_DIOESTRUS, OESTRUS_PROESTRUS, OESTRUS_OESTRUS, OESTRUS_METOESTRUS,
    OESTROUS_PERIOD_FRAMES,
    compute_oestrous_stage, advance_oestrous_phase,
    pack_sparse_dna_bytes, unpack_sparse_dna_bytes,
    pack_tcp_frame, TcpFrameBuffer,
    CFLAG_RECEPTIVE, SFLAG_MATED, SFLAG_TOXIN_CRAMP, SFLAG_IN_BURROW, SFLAG_SPERMATHECA,
    EGG_ACK_ACCEPTED, EGG_ACK_SEXUAL, EGG_ACK_USED_SPERMATHECA,
    FMT_CLIENT_TICK_HDR, FMT_EGG_LAY_HDR, FMT_EGG_ACK, SZ_EGG_ACK,
)

V12_PATH = os.path.join(os.path.dirname(__file__), "species_org_v12.json")


def _assert_v12_genome_invariants(dna, bp, curr, tier):
    N = bp.num_neurons
    syn = bp.synapse_count
    w_2d = dna[:syn].reshape((N, N))
    signs_2d = bp.node_signs.reshape((N, 1))
    assert np.all(w_2d[signs_2d[:, 0] > 0.0] >= 0.0), "Dale + violated"
    assert np.all(w_2d[signs_2d[:, 0] < 0.0] <= 0.0), "Dale - violated"
    assert np.all(np.abs(w_2d) <= 2.0 + 1e-12), "Weight clamp violated"
    anat_2d = bp.flat_anatomy_mask.reshape((N, N))
    assert np.all(w_2d[anat_2d == 0.0] == 0.0), "flat_anatomy_mask violated"
    if hasattr(bp, 'idx_eye_l'):
        assert np.all(w_2d[:, bp.idx_eye_l:bp.idx_eye_l + 64] == 0.0), "Left Retina Shield violated"
    if hasattr(bp, 'idx_eye_r'):
        assert np.all(w_2d[:, bp.idx_eye_r:bp.idx_eye_r + 64] == 0.0), "Right Retina Shield violated"
    dist_2d = bp.distance_buffer.reshape((N, N))
    is_local = (bp.neuron_type == 0).reshape((N, 1))
    assert np.all(w_2d[is_local & (dist_2d > bp.r_max)] == 0.0), "Grey-matter r_max violated"
    allowed = np.zeros(N, dtype=bool)
    allowed[curr.get_all_unlocked_nodes_up_to(tier)] = True
    assert np.all(w_2d[~np.outer(allowed, allowed)] == 0.0), "Tier mask violated"
    p = dna[syn:]
    assert np.all(p >= bp.physio_min[:len(p)] - 1e-12), "physio_min violated"
    assert np.all(p <= bp.physio_max[:len(p)] + 1e-12), "physio_max violated"


def _register_raw_client(srv, cid, dna, schema_str, bp):
    """Registers a client directly in MMOServer via loopback TCP handshake for deterministic unit testing."""
    conn_c = socket.create_connection(("127.0.0.1", srv.port), timeout=3.0)
    from systems.mmo_protocol import pack_handshake_tcp, send_tcp_frame, recv_tcp_frame_blocking, unpack_ack_tcp
    send_tcp_frame(conn_c, OP_HANDSHAKE, pack_handshake_tcp(cid, srv.tier, schema_str, dna))
    srv.poll_network(time.time())
    op, payload = recv_tcp_frame_blocking(conn_c, timeout=3.0)
    assert op in (2, OP_ADOPT_EGG)
    info = unpack_ack_tcp(payload) if op == 2 else None
    token = info['token'] if info else struct.unpack_from('<2I', payload, 0)[1]
    udp_c = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp_c.bind(("127.0.0.1", 0))
    udp_c.settimeout(2.0)
    return conn_c, udp_c, token


def test_1_sparse_zlib_tcp_codec_and_single_mtu_udp_sizes():
    bp = OrganismBlueprint(V12_PATH, seed=839149)
    curr = Curriculum(blueprint=bp, seed=839149)
    dna = generate_dna(bp, curr, target_tier=6, seed=839149)

    comp = pack_sparse_dna_bytes(dna)
    restored = unpack_sparse_dna_bytes(comp)
    assert dna.shape == restored.shape
    assert np.array_equal(dna, restored), "Sparse zlib genome round-trip must be bit-exact"
    assert len(comp) < 350_000, f"Expected <350 KB compressed v12 DNA, got {len(comp)} B"

    # Verify fragmented TCP frame reassembly
    frame = pack_tcp_frame(OP_HANDSHAKE, comp)
    tbuf = TcpFrameBuffer()
    got = []
    for i in range(0, len(frame), 137):
        got.extend(tbuf.feed(frame[i:i + 137]))
    assert len(got) == 1 and got[0][0] == OP_HANDSHAKE
    assert np.array_equal(unpack_sparse_dna_bytes(got[0][1]), dna)

    # Verify single-MTU UDP sizes on Tier 6
    srv = srv_mod.MMOServer(host="127.0.0.1", port=0, tier=6, seed=839149)
    try:
        srv.active_clients_mask[0] = True
        srv.active_clients_mask[1] = True
        srv.server_healths[0] = 100.0
        srv.server_healths[1] = 100.0
        tick_pkt = srv._build_tick_packet(0, [0, 1])
        spec_pkt = srv._build_global_state_packet([0, 1])
        assert len(tick_pkt) < 1500, f"UDP OP_TICK exceeded MTU: {len(tick_pkt)} B"
        assert len(spec_pkt) < 1500, f"UDP OP_GLOBAL_STATE exceeded MTU: {len(spec_pkt)} B"
    finally:
        srv.close()
    print(f"✅ test_1 passed (z_dna={len(comp)/1024:.1f} KB, tick={len(tick_pkt)} B, spec={len(spec_pkt)} B)")


def test_2_oestrous_cycle_gating_whitten_synchrony_and_amenorrhea():
    # Stage progression across full 3600-frame cycle
    seen = set()
    ph = 0.0
    for _ in range(int(OESTROUS_PERIOD_FRAMES // 6) + 1):
        ph, st = advance_oestrous_phase(ph, 6, is_adult=True, stomach_ratio=0.80, leptin=0.80, under_trauma=False)
        seen.add(st)
    assert seen == {OESTRUS_DIOESTRUS, OESTRUS_PROESTRUS, OESTRUS_OESTRUS, OESTRUS_METOESTRUS}

    # Juvenile locked in DIOESTRUS
    _, st_juv = advance_oestrous_phase(0.75 * 2.0 * math.pi, 60, is_adult=False, stomach_ratio=0.90)
    assert st_juv == OESTRUS_DIOESTRUS

    # Hypothalamic amenorrhea: late PRO-OESTRUS stalls 5x under starvation or trauma
    start_late_pro = 0.60 * 2.0 * math.pi
    ph_fed, _ = advance_oestrous_phase(start_late_pro, 60, is_adult=True, stomach_ratio=0.85, leptin=0.85, under_trauma=False)
    ph_starv, _ = advance_oestrous_phase(start_late_pro, 60, is_adult=True, stomach_ratio=0.20, leptin=0.20, under_trauma=False)
    ph_trauma, _ = advance_oestrous_phase(start_late_pro, 60, is_adult=True, stomach_ratio=0.85, leptin=0.85, under_trauma=True)
    d_fed = (ph_fed - start_late_pro) % (2.0 * math.pi)
    d_starv = (ph_starv - start_late_pro) % (2.0 * math.pi)
    d_trauma = (ph_trauma - start_late_pro) % (2.0 * math.pi)
    assert abs((d_starv / d_fed) - 0.20) < 1e-6
    assert abs((d_trauma / d_fed) - 0.20) < 1e-6

    # Whitten pheromonal synchrony pulls phases closer over time
    p1, p2 = 0.40 * 2.0 * math.pi, 0.72 * 2.0 * math.pi
    init_gap = abs(math.sin(0.5 * (p2 - p1)))
    for _ in range(40):
        n1, _ = advance_oestrous_phase(p1, 6, True, 0.8, nearby_adult_phases=(p2,))
        n2, _ = advance_oestrous_phase(p2, 6, True, 0.8, nearby_adult_phases=(p1,))
        p1, p2 = n1, n2
    final_gap = abs(math.sin(0.5 * (p2 - p1)))
    assert final_gap < init_gap, f"Whitten synchrony failed to narrow gap ({init_gap:.3f} -> {final_gap:.3f})"
    print(f"✅ test_2 passed (amenorrhea 0.20x, Whitten gap {init_gap:.3f} -> {final_gap:.3f})")


def test_3_in_situ_sexual_reproduction_spermatheca_burrow_and_weismann_barrier():
    bp = OrganismBlueprint(V12_PATH, seed=839149)
    curr = Curriculum(blueprint=bp, seed=839149)
    schema_str = open(V12_PATH, "r").read()
    dna_a = generate_dna(bp, curr, target_tier=6, seed=101)
    dna_b = generate_dna(bp, curr, target_tier=6, seed=202)

    srv = srv_mod.MMOServer(host="127.0.0.1", port=0, tier=6, seed=839149, sex_mode="facultative")
    srv.birds_active[:] = False  # isolate reproduction from random bird strikes
    c1 = u1 = c2 = u2 = None
    try:
        c1, u1, t1 = _register_raw_client(srv, 1, dna_a, schema_str, bp)
        c2, u2, t2 = _register_raw_client(srv, 2, dna_b, schema_str, bp)

        # Make both adults near each other (30 px) with full stomachs
        for wid in (1, 2):
            srv.client_directory[wid]['frames_lived'] = 2000
            srv.server_stomachs[wid] = srv.max_stomach
        srv.server_worm_x[1], srv.server_worm_y[1] = 400.0, 400.0
        srv.server_worm_x[2], srv.server_worm_y[2] = 430.0, 400.0

        # 3A: Reject egg laying when mother is in DIOESTRUS even with full stomach & nearby mate
        srv.oestrous_phase[1] = 0.20 * 2.0 * math.pi
        srv.oestrous_stage[1] = OESTRUS_DIOESTRUS
        srv.oestrous_phase[2] = 0.75 * 2.0 * math.pi
        srv.oestrous_stage[2] = OESTRUS_OESTRUS
        srv.is_receptive_mask[2] = True
        u1.sendto(struct.pack(FMT_EGG_LAY_HDR, OP_EGG_LAY, 1, t1, 1, 400.0, 400.0), ("127.0.0.1", srv.port))
        srv.poll_network(time.time())
        ack = struct.unpack(FMT_EGG_ACK, u1.recvfrom(64)[0])
        assert (ack[5] & EGG_ACK_ACCEPTED) == 0, "DIOESTRUS mother must not lay"

        # 3B: Reject unfertilized egg when mother is in OESTRUS but peer is in DIOESTRUS & no spermatheca
        srv.oestrous_phase[1] = 0.75 * 2.0 * math.pi
        srv.oestrous_stage[1] = OESTRUS_OESTRUS
        srv.oestrous_phase[2] = 0.20 * 2.0 * math.pi
        srv.oestrous_stage[2] = OESTRUS_DIOESTRUS
        u1.sendto(struct.pack(FMT_EGG_LAY_HDR, OP_EGG_LAY, 1, t1, 2, 400.0, 400.0), ("127.0.0.1", srv.port))
        srv.poll_network(time.time())
        ack = struct.unpack(FMT_EGG_ACK, u1.recvfrom(64)[0])
        assert (ack[5] & EGG_ACK_ACCEPTED) == 0, "2-client world must block unfertilized laying"

        # 3C: Proximity sexual fertilization when sire enters PRO-OESTRUS
        srv.oestrous_phase[2] = 0.55 * 2.0 * math.pi
        srv.oestrous_stage[2] = OESTRUS_PROESTRUS
        sire_st_before = float(srv.server_stomachs[2])
        u1.sendto(struct.pack(FMT_EGG_LAY_HDR, OP_EGG_LAY, 1, t1, 3, 400.0, 400.0), ("127.0.0.1", srv.port))
        srv.poll_network(time.time())
        ack = struct.unpack(FMT_EGG_ACK, u1.recvfrom(64)[0])
        assert (ack[5] & EGG_ACK_ACCEPTED) != 0
        assert (ack[5] & EGG_ACK_SEXUAL) != 0
        assert ack[4] == 2, f"Expected sire_id=2, got {ack[4]}"
        assert srv.oestrous_stage[1] == OESTRUS_METOESTRUS, "Post-ovulatory jump to METOESTRUS missing"
        assert srv.mated_event_arr[1] and srv.mated_event_arr[2], "Both parents must receive SFLAG_MATED"
        assert float(srv.server_stomachs[2]) < sire_st_before, "Sire must pay modest courtship ATP cost"
        egg = srv.eggs[ack[3]]
        assert egg.is_sexual and egg.parent_id == 1 and egg.sire_id == 2
        _assert_v12_genome_invariants(egg.dna, bp, curr, 6)

        # 3D: Spermathecal storage -> separate > 150 px into a safe burrow -> lay sexually
        srv.egg_cooldown_frames[1] = 0
        srv.sire_cooldown[2] = 0
        srv.server_stomachs[1] = srv.max_stomach
        srv.oestrous_phase[1] = 0.72 * 2.0 * math.pi
        srv.oestrous_stage[1] = OESTRUS_OESTRUS
        srv.oestrous_phase[2] = 0.56 * 2.0 * math.pi
        srv.oestrous_stage[2] = OESTRUS_PROESTRUS
        srv.server_worm_x[1], srv.server_worm_y[1] = 400.0, 400.0
        srv.server_worm_x[2], srv.server_worm_y[2] = 420.0, 400.0
        for _ in range(4):
            srv.step_world_tick(broadcast=False)
        assert 1 in srv.spermatheca and srv.spermatheca[1]['sire_id'] == 2

        # Move mother into a safe burrow far from sire
        bx, by = float(srv.env_objects[16, 0]), float(srv.env_objects[16, 1])
        srv.server_worm_x[1], srv.server_worm_y[1] = bx, by
        srv.server_worm_x[2], srv.server_worm_y[2] = bx + 220.0, by
        srv.oestrous_phase[1] = 0.75 * 2.0 * math.pi
        srv.oestrous_stage[1] = OESTRUS_OESTRUS
        u1.sendto(struct.pack(FMT_EGG_LAY_HDR, OP_EGG_LAY, 1, t1, 4, bx, by), ("127.0.0.1", srv.port))
        srv.poll_network(time.time())
        ack = struct.unpack(FMT_EGG_ACK, u1.recvfrom(64)[0])
        assert (ack[5] & EGG_ACK_ACCEPTED) != 0 and (ack[5] & EGG_ACK_SEXUAL) != 0 and (ack[5] & EGG_ACK_USED_SPERMATHECA) != 0

        # 3E: Solo facultative clonal fallback vs obligate rejection (during OESTRUS)
        srv._cleanup_client(2)
        srv.egg_cooldown_frames[1] = 0
        srv.server_stomachs[1] = srv.max_stomach
        srv.oestrous_phase[1] = 0.75 * 2.0 * math.pi
        srv.oestrous_stage[1] = OESTRUS_OESTRUS
        u1.sendto(struct.pack(FMT_EGG_LAY_HDR, OP_EGG_LAY, 1, t1, 5, bx, by), ("127.0.0.1", srv.port))
        srv.poll_network(time.time())
        ack = struct.unpack(FMT_EGG_ACK, u1.recvfrom(64)[0])
        assert (ack[5] & EGG_ACK_ACCEPTED) != 0 and (ack[5] & EGG_ACK_SEXUAL) == 0, "Solo facultative should allow clonal"

        srv.sex_mode = "obligate"
        srv.egg_cooldown_frames[1] = 0
        srv.server_stomachs[1] = srv.max_stomach
        srv.oestrous_phase[1] = 0.75 * 2.0 * math.pi
        srv.oestrous_stage[1] = OESTRUS_OESTRUS
        u1.sendto(struct.pack(FMT_EGG_LAY_HDR, OP_EGG_LAY, 1, t1, 6, bx, by), ("127.0.0.1", srv.port))
        srv.poll_network(time.time())
        ack = struct.unpack(FMT_EGG_ACK, u1.recvfrom(64)[0])
        assert (ack[5] & EGG_ACK_ACCEPTED) == 0, "Obligate mode must reject solo clonal"

        # 3F: Weismann Barrier (runtime client weight tampering never leaks into server germline)
        assert np.array_equal(srv.client_germline[1], dna_a), "Server germline must stay strictly immutable"
    finally:
        for s in (c1, u1, c2, u2):
            if s is not None:
                s.close()
        srv.close()
    print("✅ test_3 passed (Oestrus gate, proximity sex, spermatheca burrow lay, facultative/obligate, Weismann)")


def test_4_priority4_ecology_brain_atp_and_dale_soul_save():
    bp = OrganismBlueprint(V12_PATH, seed=839149)
    curr = Curriculum(blueprint=bp, seed=839149)
    schema_str = open(V12_PATH, "r").read()
    dna = generate_dna(bp, curr, target_tier=6, seed=303)

    srv = srv_mod.MMOServer(host="127.0.0.1", port=0, tier=6, seed=839149)
    c1 = u1 = None
    try:
        c1, u1, t1 = _register_raw_client(srv, 1, dna, schema_str, bp)
        # 1. brain_atp_burned deduction
        st0 = float(srv.server_stomachs[1])
        pkt = struct.pack(FMT_CLIENT_TICK_HDR, OP_TICK, 1, t1, 0, 0, OESTRUS_OESTRUS, 5, 0.0, 12.5) + struct.pack('<5f', 0, 0, 0, 0, 0)
        u1.sendto(pkt, ("127.0.0.1", srv.port))
        srv.poll_network(time.time())
        srv.step_world_tick(broadcast=False)
        assert st0 - float(srv.server_stomachs[1]) >= 12.5, "brain_atp_burned must deduct on server"

        # 2. Burrow predator immunity (worm & egg)
        bx, by = float(srv.env_objects[16, 0]), float(srv.env_objects[16, 1])
        srv.server_worm_x[1], srv.server_worm_y[1] = bx, by
        srv.birds_active[0] = True
        srv.birds_x[0], srv.birds_y[0] = bx, by
        srv.eggs[99] = srv_mod.ServerEgg(99, 1, 2, True, 1, bx, by, dna.copy())
        srv.step_world_tick(broadcast=False)
        assert srv.in_burrow_arr[1] and not srv.bird_attacking_arr[1]
        assert srv.eggs[99].health == srv_mod.EGG_MAX_HEALTH, "Burrow must shield incubating eggs"

        # 3. Pebble pickup cracks hard-shelled nut (1.75x)
        px, py = float(srv.env_objects[19, 0]), float(srv.env_objects[19, 1])
        srv.server_worm_x[1], srv.server_worm_y[1] = px - 5.0, py
        srv.server_worm_angle[1] = 0.0
        srv.client_num_motors[1] = 5
        srv.bite_idx_arr[1] = 4
        srv.bite_force_arr[1] = 1.0
        srv.intent_cache[1, 4] = 1.0
        srv.foods_active[0] = True
        srv.foods_x[0], srv.foods_y[0] = px + 10.0, py
        srv.foods_meta[0, 0] = 2.0
        srv.foods_meta[0, 3] = 1.75
        srv.step_world_tick(broadcast=False)
        assert srv.client_carried_pebble[1] == 0, "Expected pebble 0 picked up"
        assert srv.foods_meta[0, 0] == 0.0, "Carried pebble must crack hard-shelled nut"

        # 4. Toxic mimic berry triggers delayed SFLAG_TOXIN_CRAMP
        srv.intent_cache[1, 4] = 0.0
        srv.client_toxin_timers[1, 0] = 1.0
        srv.step_world_tick(broadcast=False)
        assert srv.toxin_cramp_arr[1], "Expired enterotoxin queue must fire toxin_cramp_arr"
    finally:
        for s in (c1, u1):
            if s is not None:
                s.close()
        srv.close()

    # 5. Dale-compliant soul save in /tmp (and vault protection redirect)
    with tempfile.TemporaryDirectory(prefix="alife_soul_test_") as tmpd:
        soul_out = os.path.join(tmpd, "client_1_soul.npz")
        cli = cli_mod.MMOClient(client_id=1, dna_array=dna, schema_path=V12_PATH, tier=6, soul_path=soul_out, save_soul=True)
        saved = cli.save_soul()
        assert saved == soul_out and os.path.exists(soul_out)
        with np.load(soul_out) as sd:
            s_dna = sd['weights']
        w_2d = s_dna[:bp.synapse_count].reshape((bp.num_neurons, bp.num_neurons))
        assert np.all(w_2d[bp.node_signs > 0.0] >= 0.0)
        assert np.all(w_2d[bp.node_signs < 0.0] <= 0.0)
        assert cli_mod._safe_soul_path(1, "champions/tier_6_best.npz") != "champions/tier_6_best.npz"
    print("✅ test_4 passed (brain_atp, burrow immunity, pebble nut-crack, toxin CTA, Dale soul save)")


def test_5_shm_gateway_3worker_adoption_and_spectator_render():
    import pygame
    bp = OrganismBlueprint(V12_PATH, seed=839149)
    curr = Curriculum(blueprint=bp, seed=839149)
    dna_m = generate_dna(bp, curr, target_tier=6, seed=404)
    dna_z = generate_dna(bp, curr, target_tier=6, seed=505)

    srv = srv_mod.MMOServer(host="127.0.0.1", port=0, tier=6, seed=839149)
    # Pre-seed a hatched sexual egg ready for lockstep adoption on handshake
    srv.hatched_pool.append(srv_mod.ServerEgg(77, 1, 2, True, 1, 450.0, 380.0, dna_z))

    cid = 3
    gw = gw_mod.ClientGateway(client_id=cid, dna_array=dna_m, schema_path=V12_PATH, server_ip="127.0.0.1", server_port=srv.port, tier=6)
    shm_l = shm_r = shm_m = None
    try:
        # Run handshake in background poll loop
        stop_ev = threading.Event()
        def _srv_loop():
            while not stop_ev.is_set():
                srv.poll_network(time.time())
                time.sleep(0.005)
        th = threading.Thread(target=_srv_loop, daemon=True)
        th.start()
        gw.connect(timeout=5.0)
        stop_ev.set()
        th.join(timeout=2.0)

        shm_l = OrganismSharedMemory(client_id=cid, create=False)
        shm_r = OrganismSharedMemory(client_id=cid, create=False)
        shm_m = OrganismSharedMemory(client_id=cid, create=False)
        wl = HemisphereWorker(shm_l, side="L", schema_path=V12_PATH, dna=dna_m.copy(), tier=6, seed=839149)
        wr = HemisphereWorker(shm_r, side="R", schema_path=V12_PATH, dna=dna_m.copy(), tier=6, seed=839149)
        wm = MidlineHubWorker(shm_m, schema_path=V12_PATH, dna=dna_m.copy(), tier=6, seed=839149)

        # Drain gateway's initial UDP OP_TICK so server registers udp_addr, then broadcast
        srv.poll_network(time.time())
        srv.step_world_tick(broadcast=True)
        time.sleep(0.02)
        gw.poll_once()
        slot0 = gw.shm.sensory_ring[0]
        assert int(slot0[EXT_ADOPTION_EPOCH]) >= 2
        wl.step_tick(0, slot0)
        wr.step_tick(0, slot0)
        wm.step_tick(0, slot0)
        assert wl.adoption_epoch >= 2 and wr.adoption_epoch >= 2 and wm.adoption_epoch >= 2
        assert np.array_equal(wl.dna, dna_z), "Workers must hot-reload exact float64 sexual zygote DNA"

        # Offscreen spectator render smoke test with sexual eggs, oestrus halo & mating arc
        srv.eggs[4] = srv_mod.ServerEgg(4, 1, 2, True, 1, 460.0, 390.0, dna_z)
        srv.oestrous_stage[cid if cid < 16 else 0] = OESTRUS_OESTRUS
        srv.mating_arcs.append([400.0, 400.0, 430.0, 400.0, 10])
        spec_raw = srv._build_global_state_packet([w for w in srv.client_directory if srv.active_clients_mask[w]])
        state = spec_mod.parse_global_state(spec_raw)
        assert state is not None and len(state['eggs']) == 1 and len(state['arcs']) == 1

        pygame.init()
        surf = pygame.Surface((1000, 800))
        fonts = {
            'font': pygame.font.SysFont("Arial", 16, bold=True),
            'hud': pygame.font.SysFont("Courier", 13),
            'status': pygame.font.SysFont("Courier", 11),
            'sleep': pygame.font.SysFont("Courier", 15, bold=True),
        }
        spec_mod.render_spectator_frame(surf, state, fonts, show_hud=True, fps=60)
        px_sum = int(np.sum(pygame.surfarray.array3d(surf)))
        assert px_sum > 100000
    finally:
        for s in (shm_l, shm_r, shm_m):
            if s is not None:
                s.close()
        gw.close()
        srv.close()
    print("✅ test_5 passed (SHM gateway, 3-worker lockstep zygote adoption, spectator offscreen render)")


if __name__ == "__main__":
    test_1_sparse_zlib_tcp_codec_and_single_mtu_udp_sizes()
    test_2_oestrous_cycle_gating_whitten_synchrony_and_amenorrhea()
    test_3_in_situ_sexual_reproduction_spermatheca_burrow_and_weismann_barrier()
    test_4_priority4_ecology_brain_atp_and_dale_soul_save()
    test_5_shm_gateway_3worker_adoption_and_spectator_render()
    print("\n🎉 ALL 5 PRIORITY 5 MMO & SEXUAL REPRODUCTION TESTS PASSED!")
