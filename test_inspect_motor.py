# test_inspect_motor.py
import argparse
import time
import numpy as np
from systems.ipc_shm import OrganismSharedMemory, RING_BUFFER_DEPTH

def monitor_motor_hub():
    parser = argparse.ArgumentParser(description="Motor Hub Diagnostic Probe")
    parser.add_argument('--id', type=int, default=1, help="Organism ID.")
    args = parser.parse_args()

    print(f"🔍 Attaching Motor Hub Probe to Organism #{args.id}...")
    shm_ctx = OrganismSharedMemory(client_id=args.id, create=False)

    last_tick = -1
    try:
        while True:
            for slot in range(RING_BUFFER_DEPTH):
                sensory_data = shm_ctx.sensory_ring[slot]
                tick = int(sensory_data[0])

                if tick > last_tick:
                    last_tick = tick
                    egress_data = shm_ctx.egress_ring[slot]

                    is_asleep = int(egress_data[0])
                    num_motors = int(egress_data[2])
                    m_l = egress_data[3]
                    m_r = egress_data[4]
                    m_bite = egress_data[5] if num_motors >= 3 else 0.0
                    egg_flag = int(egress_data[11])

                    if tick % 20 == 0:
                        status = "Zzz..." if is_asleep else "Active"
                        egg_status = "🥚 LAYING" if egg_flag else ""
                        print(
                            f"   [Motor Probe] Tick {tick:04d} | State: {status:<7} | "
                            f"Thrusters: [{m_l:.2f}, {m_r:.2f}] | Bite: {m_bite:.2f} {egg_status}"
                        )
            time.sleep(0.01)
    except KeyboardInterrupt:
        print("\n🛑 Motor Probe detached.")
    finally:
        shm_ctx.close()

if __name__ == "__main__":
    monitor_motor_hub()