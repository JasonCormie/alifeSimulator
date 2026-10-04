# test_inspect_cognitive.py
import argparse
import time
import numpy as np
from systems.ipc_shm import OrganismSharedMemory, RING_BUFFER_DEPTH

def monitor_cognitive_core():
    parser = argparse.ArgumentParser(description="Cognitive Core Diagnostic Monitor")
    parser.add_argument('--id', type=int, default=1, help="Organism ID.")
    args = parser.parse_args()

    print(f"🔍 Attaching Cognitive Core Probe to Organism #{args.id}...")
    shm_ctx = OrganismSharedMemory(client_id=args.id, create=False)

    last_tick = -1
    try:
        while True:
            for slot in range(RING_BUFFER_DEPTH):
                tick = int(shm_ctx.sensory_ring[slot, 0])
                if tick > last_tick:
                    last_tick = tick
                    axon_cog = shm_ctx.axon_cog_ring[slot]

                    # Granule Cells: Channels 0-31
                    dg_spikes = np.count_nonzero(axon_cog[:32] > 0.5)
                    # Mossy Cells: Channels 32-47
                    mc_spikes = np.count_nonzero(axon_cog[32:48] > 0.5)
                    # Limbic signals
                    food_l = axon_cog[48]
                    food_r = axon_cog[49]
                    hunger = axon_cog[52]
                    fear = axon_cog[53]
                    sleep_gate = axon_cog[54]

                    if tick % 15 == 0:
                        print(
                            f"   [Cog Probe] Tick {tick:04d} | "
                            f"DG Active: {dg_spikes:02d}/32 | MC Active: {mc_spikes:02d}/16 | "
                            f"Food(L/R): [{food_l:.2f}, {food_r:.2f}] | "
                            f"Hunger: {hunger:.2f} | Fear: {fear:.2f} | Sleep: {sleep_gate:.2f}"
                        )
            time.sleep(0.01)
    except KeyboardInterrupt:
        print("\n🛑 Cognitive Probe detached.")
    finally:
        shm_ctx.close()

if __name__ == "__main__":
    monitor_cognitive_core()