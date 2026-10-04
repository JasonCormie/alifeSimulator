# test_worker.py
import argparse
import time
import math
import sys
from systems.ipc_shm import OrganismSharedMemory, RING_BUFFER_DEPTH, MAX_MOTORS

def attach_with_retry(client_id: int, timeout: float = 10.0):
    """Waits for the Gateway process to create the SHM segments."""
    start_time = time.time()
    print(f"🤖 Waiting for Gateway to create SHM for Organism #{client_id}...", end="", flush=True)
    
    while time.time() - start_time < timeout:
        try:
            shm_ctx = OrganismSharedMemory(client_id=client_id, create=False)
            print(" Connected!")
            return shm_ctx
        except FileNotFoundError:
            print(".", end="", flush=True)
            time.sleep(0.5)

    print("\n❌ Timed out waiting for Gateway. Ensure client_gateway.py is running first.")
    sys.exit(1)

def run_mock_worker():
    parser = argparse.ArgumentParser(description="Mock Neural Worker for Gateway Testing")
    parser.add_argument('--id', type=int, default=1, help="Client organism ID.")
    args = parser.parse_args()

    # Retry loop instead of immediate crash
    shm_ctx = attach_with_retry(client_id=args.id, timeout=10.0)

    last_seen_tick = -1
    print("⚡ Mock worker operational. Listening to sensory ring buffer...")

    try:
        while True:
            for slot in range(RING_BUFFER_DEPTH):
                sensory_data = shm_ctx.sensory_ring[slot]
                current_tick = int(sensory_data[0])

                if current_tick > last_seen_tick:
                    last_seen_tick = current_tick
                    w_x = sensory_data[2]
                    w_y = sensory_data[3]
                    stomach = sensory_data[5]

                    # Sine wave thrusters
                    thruster_l = max(0.0, math.sin(current_tick * 0.2))
                    thruster_r = max(0.0, math.cos(current_tick * 0.2))

                    egress_slot = shm_ctx.egress_ring[slot]
                    egress_slot[0] = 0.0  # is_asleep
                    egress_slot[1] = 0.0  # sleep_stage
                    egress_slot[2] = 2.0  # num_motors
                    egress_slot[3] = thruster_l
                    egress_slot[4] = thruster_r

                    if current_tick % 20 == 0:
                        print(f"   [Mock Worker] Tick {current_tick:04d} | Pos: ({w_x:.1f}, {w_y:.1f}) | St: {stomach:.1f} | Thrusters: [{thruster_l:.2f}, {thruster_r:.2f}]")

            time.sleep(0.005)

    except KeyboardInterrupt:
        print("\n🛑 Mock worker exiting...")
    finally:
        shm_ctx.close()

if __name__ == "__main__":
    run_mock_worker()