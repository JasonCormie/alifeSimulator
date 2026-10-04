# client_gateway.py
import argparse
import math
import select
import socket
import struct
import sys
import time
import numpy as np

from systems.ipc_shm import (
    OrganismSharedMemory,
    RING_BUFFER_DEPTH,
    SENSORY_SCALARS_COUNT,
    MAX_FOODS,
    MAX_BIRDS,
    MAX_OTHER_WORMS,
    MAX_MOTORS
)
from systems.mmo_protocol import (
    SERVER_IP, SERVER_PORT,
    OP_HANDSHAKE, OP_TICK, OP_ACK, OP_ERROR, OP_DISCONNECT,
    OP_EGG_LAY, OP_ADOPT_EGG,
    FMT_SERVER_TICK_HDR, SZ_SERVER_TICK_HDR,
    FMT_CLIENT_TICK_HDR, SZ_CLIENT_TICK_HDR,
    FMT_EGG_LAY_HDR, SZ_EGG_LAY_HDR,
    FMT_ADOPT_EGG_HDR, SZ_ADOPT_EGG_HDR
)

def run_gateway():
    parser = argparse.ArgumentParser(description="ALife Client Master Gateway")
    parser.add_argument('--id', type=int, default=1, help="Client organism ID.")
    parser.add_argument('--schema', type=str, default="species_org_v1.json", help="Blueprint JSON path.")
    parser.add_argument('--server', type=str, default=SERVER_IP, help="Server IP address.")
    parser.add_argument('--port', type=int, default=SERVER_PORT, help="Server UDP port.")
    args = parser.parse_args()

    print(f"🛰️ Initializing Master Gateway for Organism #{args.id}...")

    # 1. Initialize Shared Memory Layout
    try:
        shm_ctx = OrganismSharedMemory(client_id=args.id, create=True)
    except FileExistsError:
        # Re-attach and reset if left over from improper shutdown
        shm_ctx = OrganismSharedMemory(client_id=args.id, create=False)
        shm_ctx.unlink()
        shm_ctx = OrganismSharedMemory(client_id=args.id, create=True)

    with open(args.schema, "r") as f:
        schema_bytes = f.read().encode('utf-8')

    # 2. Handshake Phase
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setblocking(False)

    handshake_payload = struct.pack(
        f'<B I I {len(schema_bytes)}s',
        OP_HANDSHAKE, args.id, len(schema_bytes), schema_bytes
    )
    sock.sendto(handshake_payload, (args.server, args.port))
    print(f"📡 Handshake dispatched to {args.server}:{args.port}. Awaiting acknowledgment...")

    session_token = 0
    handshake_confirmed = False
    start_wait = time.time()

    while time.time() - start_wait < 5.0 and not handshake_confirmed:
        r, _, _ = select.select([sock], [], [], 0.5)
        if r:
            data, _ = sock.recvfrom(65535)
            opcode = struct.unpack('<B', data[:1])[0]
            if opcode == OP_ACK:
                _, _, token = struct.unpack('<B I I', data[:9])
                session_token = token
                handshake_confirmed = True
                print(f"✅ Handshake accepted by server. Session token: {session_token}")
            elif opcode == OP_ADOPT_EGG:
                _, _, token, sx, sy, dna_len = struct.unpack(FMT_ADOPT_EGG_HDR, data[:SZ_ADOPT_EGG_HDR])
                session_token = token
                handshake_confirmed = True
                print(f"🐣 Egg adopted at spawn ({sx:.1f}, {sy:.1f}). Token: {session_token}")
            elif opcode == OP_ERROR:
                print(f"❌ Handshake rejected: Entity ID {args.id} is taken or server is full.")
                shm_ctx.unlink()
                sys.exit(1)

    if not handshake_confirmed:
        print("❌ Handshake timed out. Aborting.")
        shm_ctx.unlink()
        sys.exit(1)

    # 3. Non-blocking Network Execution Loop
    tick_counter = 0
    running = True

    try:
        while running:
            # Poll socket for new authoritative ticks
            r, _, _ = select.select([sock], [], [], 0.005)
            if r:
                data, _ = sock.recvfrom(65535)
                if len(data) < 1:
                    continue

                opcode = struct.unpack('<B', data[:1])[0]

                if opcode == OP_TICK:
                    if len(data) < SZ_SERVER_TICK_HDR:
                        continue
                    (
                        _, wid,
                        w_x, w_y, w_angle,
                        w_stomach, w_health,
                        sun_intensity, sun_x, sun_y, ambient_temp,
                        touch_l, touch_r, pain_l, pain_r,
                        bird_attacking, meal_triggered,
                        num_foods, num_birds, num_other_worms
                    ) = struct.unpack(FMT_SERVER_TICK_HDR, data[:SZ_SERVER_TICK_HDR])

                    # Check for Organism Death and Trigger Rebirth
                    is_dead = (w_health <= 0.0) or (w_stomach <= 0.0)
                    if is_dead:
                        if tick_counter % 20 == 0:
                            print(f"💀 Organism #{args.id} perished (Health: {w_health:.1f}, Stomach: {w_stomach:.1f}). Requesting rebirth...")
                            sock.sendto(handshake_payload, (args.server, args.port))
                        continue

                    ring_idx = tick_counter % RING_BUFFER_DEPTH
                    sensory_slot = shm_ctx.sensory_ring[ring_idx]
                    sensory_slot.fill(0.0)

                    # Pack continuous physical and telemetry scalars
                    sensory_slot[0] = float(tick_counter)
                    sensory_slot[1] = float(wid)
                    sensory_slot[2] = float(w_x)
                    sensory_slot[3] = float(w_y)
                    sensory_slot[4] = float(w_angle)
                    sensory_slot[5] = float(w_stomach)
                    sensory_slot[6] = float(w_health)
                    sensory_slot[7] = float(sun_intensity)
                    sensory_slot[8] = float(sun_x)
                    sensory_slot[9] = float(sun_y)
                    sensory_slot[10] = float(ambient_temp)
                    sensory_slot[11] = 1.0 if touch_l else 0.0
                    sensory_slot[12] = 1.0 if touch_r else 0.0
                    sensory_slot[13] = 1.0 if pain_l else 0.0
                    sensory_slot[14] = 1.0 if pain_r else 0.0
                    sensory_slot[15] = 1.0 if bird_attacking else 0.0
                    sensory_slot[16] = 1.0 if meal_triggered else 0.0
                    sensory_slot[17] = float(min(num_foods, MAX_FOODS))
                    sensory_slot[18] = float(min(num_birds, MAX_BIRDS))
                    sensory_slot[19] = float(min(num_other_worms, MAX_OTHER_WORMS))

                    # Pack variable coordinates into pre-allocated contiguous slice
                    offset = SZ_SERVER_TICK_HDR
                    cursor = SENSORY_SCALARS_COUNT

                    # Unpack Foods
                    valid_f = min(num_foods, MAX_FOODS)
                    for f in range(num_foods):
                        fx, fy = struct.unpack('<2f', data[offset:offset+8])
                        offset += 8
                        if f < valid_f:
                            sensory_slot[cursor] = fx
                            sensory_slot[cursor + 1] = fy
                            cursor += 2

                    # Unpack Birds
                    cursor = SENSORY_SCALARS_COUNT + (MAX_FOODS * 2)
                    valid_b = min(num_birds, MAX_BIRDS)
                    for b in range(num_birds):
                        bx, by = struct.unpack('<2f', data[offset:offset+8])
                        offset += 8
                        if b < valid_b:
                            sensory_slot[cursor] = bx
                            sensory_slot[cursor + 1] = by
                            cursor += 2

                    # Unpack Conspecifics
                    cursor = SENSORY_SCALARS_COUNT + (MAX_FOODS * 2) + (MAX_BIRDS * 2)
                    valid_w = min(num_other_worms, MAX_OTHER_WORMS)
                    for w in range(num_other_worms):
                        ox, oy = struct.unpack('<2f', data[offset:offset+8])
                        offset += 8
                        if w < valid_w:
                            sensory_slot[cursor] = ox
                            sensory_slot[cursor + 1] = oy
                            cursor += 2

                    # 4. Dispatch Current Actuator Intent to Server
                    # Read egress ring buffer matching the current or previous computed tick
                    egress_slot = shm_ctx.egress_ring[ring_idx]
                    is_asleep_flag = int(egress_slot[0])
                    sleep_stage_val = int(egress_slot[1])
                    num_motors = max(1, min(int(egress_slot[2]), MAX_MOTORS))
                    motor_vals = [float(egress_slot[3 + m]) for m in range(num_motors)]

                    intent_hdr = struct.pack(
                        FMT_CLIENT_TICK_HDR,
                        OP_TICK, args.id, session_token,
                        is_asleep_flag, sleep_stage_val,
                        num_motors
                    )
                    intent_payload = intent_hdr + struct.pack(f'<{num_motors}f', *motor_vals)
                    sock.sendto(intent_payload, (args.server, args.port))

                    # Check for Oviposition Trigger
                    if egress_slot[3 + MAX_MOTORS] > 0.5:
                        egg_x = egress_slot[3 + MAX_MOTORS + 1]
                        egg_y = egress_slot[3 + MAX_MOTORS + 2]
                        # Reset trigger flag immediately
                        egress_slot[3 + MAX_MOTORS] = 0.0
                        print(f"🥚 Gateway routed OP_EGG_LAY at ({egg_x:.1f}, {egg_y:.1f})")

                    tick_counter += 1

                elif opcode == OP_ADOPT_EGG:
                    _, _, token, sx, sy, _ = struct.unpack(FMT_ADOPT_EGG_HDR, data[:SZ_ADOPT_EGG_HDR])
                    session_token = token
                    print(f"🐣 Reincarnated into child organism at ({sx:.1f}, {sy:.1f})!")

    except KeyboardInterrupt:
        print("\n🛑 Gateway shutting down...")
    finally:
        sock.sendto(struct.pack('<B I', OP_DISCONNECT, args.id), (args.server, args.port))
        sock.close()
        shm_ctx.close()
        shm_ctx.unlink()
        print("🧹 Shared memory segments unlinked. Gateway exited.")

if __name__ == "__main__":
    run_gateway()