# partitions/visual_partition.py
import argparse
import time
import sys
import numpy as np

from models.environment import EnvironmentBlueprint
from core.vision_engine import calculate_retinotopic_vision
from systems.ipc_shm import (
    OrganismSharedMemory,
    RING_BUFFER_DEPTH,
    MAX_FOODS,
    MAX_BIRDS,
    MAX_AXON_VIS
)

def attach_to_gateway(client_id: int, timeout: float = 10.0) -> OrganismSharedMemory:
    start = time.time()
    print(f"👁️ Visual Partition awaiting Gateway SHM for Organism #{client_id}...", end="", flush=True)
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

def run_visual_partition():
    parser = argparse.ArgumentParser(description="Retinotopic Visual Partition (Reusing Native Vision Engine)")
    parser.add_argument('--id', type=int, default=1, help="Client organism ID.")
    parser.add_argument('--env-width', type=float, default=1000.0, help="Arena width.")
    parser.add_argument('--env-height', type=float, default=800.0, help="Arena height.")
    args = parser.parse_args()

    shm_ctx = attach_to_gateway(client_id=args.id, timeout=10.0)

    # Pre-allocated arrays for zero-allocation raycasting (8x8 = 64 channels)
    retina_inputs = np.zeros(MAX_AXON_VIS, dtype=np.float64)
    foods_active_buf = np.ones(MAX_FOODS, dtype=np.bool_)
    birds_active_buf = np.ones(MAX_BIRDS, dtype=np.bool_)

    last_processed_tick = -1
    print(f"⚡ Visual Partition operational. Raycasting 8x8 retinotopic vision via vision_engine.py...")

    try:
        while True:
            for slot in range(RING_BUFFER_DEPTH):
                sensory_slot = shm_ctx.sensory_ring[slot]
                current_tick = int(sensory_slot[0])

                if current_tick > last_processed_tick:
                    last_processed_tick = current_tick

                    # 1. Unpack Spatial Coordinates & Entity Counts
                    w_x = sensory_slot[2]
                    w_y = sensory_slot[3]
                    w_angle = sensory_slot[4]
                    num_foods = int(sensory_slot[17])
                    num_birds = int(sensory_slot[18])

                    # 2. Extract Foods Array
                    foods_x = np.zeros(num_foods, dtype=np.float64)
                    foods_y = np.zeros(num_foods, dtype=np.float64)
                    f_offset = 20
                    for f in range(num_foods):
                        foods_x[f] = sensory_slot[f_offset + (f * 2)]
                        foods_y[f] = sensory_slot[f_offset + (f * 2) + 1]

                    # 3. Extract Birds Array
                    birds_x = np.zeros(num_birds, dtype=np.float64)
                    birds_y = np.zeros(num_birds, dtype=np.float64)
                    b_offset = 20 + (MAX_FOODS * 2)
                    for b in range(num_birds):
                        birds_x[b] = sensory_slot[b_offset + (b * 2)]
                        birds_y[b] = sensory_slot[b_offset + (b * 2) + 1]

                    # 4. Execute Native Raycaster from core/vision_engine.py
                    retina_inputs.fill(0.0)
                    if num_foods > 0 or num_birds > 0:
                        calculate_retinotopic_vision(
                            w_x, w_y, w_angle,
                            0.0,    # Eye offset angle (forward-facing)
                            90.0,   # Field of view (degrees)
                            8, 8,   # Resolution (8x8 = 64 pixels)
                            0,      # Start node index in inputs
                            foods_x, foods_y, foods_active_buf[:num_foods], 5.0, # Food hit radius
                            birds_x, birds_y, birds_active_buf[:num_birds], 8.0, # Bird hit radius
                            args.env_width, args.env_height,
                            retina_inputs
                        )
                        # Müller Glia Direct Optical Waveguiding: Photon funneling to photoreceptor outer segments
                        retina_inputs = np.clip(retina_inputs * 1.15, 0.0, 1.0)

                    # 5. Zero-Copy Write into Axonal Delay Buffer
                    shm_ctx.axon_vis_ring[slot][:] = retina_inputs[:]

                    if current_tick % 25 == 0:
                        active_pixels = np.count_nonzero(retina_inputs > 0.01)
                        max_lum = np.max(retina_inputs) if active_pixels > 0 else 0.0
                        print(
                            f"   [Visual #{args.id}] Tick {current_tick:04d} | "
                            f"Retina Active: {active_pixels:02d}/64 | Peak Drive: {max_lum:.2f}"
                        )

            time.sleep(0.002)

    except KeyboardInterrupt:
        print("\n🛑 Visual Partition shutting down...")
    finally:
        shm_ctx.close()

if __name__ == "__main__":
    run_visual_partition()