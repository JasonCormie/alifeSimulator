# test_inspect_axon.py
import argparse
import time
import numpy as np
from systems.ipc_shm import OrganismSharedMemory, RING_BUFFER_DEPTH

def monitor_axon_stream():
    parser = argparse.ArgumentParser(description="Axonal Delay Buffer Diagnostic Monitor")
    parser.add_argument('--id', type=int, default=1, help="Organism ID.")
    args = parser.parse_args()

    print(f"🔍 Attaching Axon Probe to Organism #{args.id}...")
    shm_ctx = OrganismSharedMemory(client_id=args.id, create=False)

    last_tick = -1
    try:
        while True:
            for slot in range(RING_BUFFER_DEPTH):
                tick = int(shm_ctx.sensory_ring[slot, 0])
                if tick > last_tick:
                    last_tick = tick
                    axon_slice = shm_ctx.axon_vis_ring[slot]
                    active_channels = np.count_nonzero(np.abs(axon_slice) > 0.05)
                    max_signal = np.max(np.abs(axon_slice))

                    if tick % 15 == 0:
                        print(f"   [Axon Vis Probe] Tick {tick:04d} | Active Channels: {active_channels:02d}/64 | Peak Amp: {max_signal:.3f}")
            time.sleep(0.01)
    except KeyboardInterrupt:
        print("\n🛑 Axon Probe detached.")
    finally:
        shm_ctx.close()

if __name__ == "__main__":
    monitor_axon_stream()