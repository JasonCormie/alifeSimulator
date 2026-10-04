# partitions/motor_hub.py
import argparse
import time
import sys
import numpy as np

from models.organism import OrganismBlueprint
from systems.ipc_shm import OrganismSharedMemory, RING_BUFFER_DEPTH, MAX_MOTORS

def attach_to_gateway(client_id: int, timeout: float = 10.0) -> OrganismSharedMemory:
    start = time.time()
    print(f"🦾 Motor Hub awaiting Gateway SHM for Organism #{client_id}...", end="", flush=True)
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

def run_motor_hub():
    parser = argparse.ArgumentParser(description="Motor Hub Microservice (Reusing Native Motor Logic)")
    parser.add_argument('--id', type=int, default=1, help="Client organism ID.")
    parser.add_argument('--schema', type=str, default="species_org_v7_2.json", help="Blueprint JSON path.")
    parser.add_argument('--axon-delay', type=int, default=1, help="Axonal conduction delay frames.")
    args = parser.parse_args()

    shm_ctx = attach_to_gateway(client_id=args.id, timeout=10.0)

    # 1. Load Blueprint and Dynamically Derive Motor Grouping Indices
    print(f"📖 Loading OrganismBlueprint from {args.schema}...")
    blueprint = OrganismBlueprint(args.schema)
    num_motors = len(blueprint.motor_nodes)
    bite_motor_idx = blueprint.bite_motor_idx

    # Dynamically derive left and right slot indices within motor_nodes
    motor_l_indices = [i for i, n in enumerate(blueprint.motor_nodes) if n in blueprint.motor_l]
    motor_r_indices = [i for i, n in enumerate(blueprint.motor_nodes) if n in blueprint.motor_r]

    labels = blueprint.get_node_labels()
    motor_labels = [labels.get(m, f"M_{m}") for m in blueprint.motor_nodes]
    print(f"🧬 Mapped {num_motors} actuators: {motor_labels}")
    print(f"   Left Thrusters  (Slots): {motor_l_indices}")
    print(f"   Right Thrusters (Slots): {motor_r_indices}")
    print(f"   Bite Actuator   (Slot) : {bite_motor_idx}")

    last_processed_tick = -1
    print("⚡ Motor Hub operational. Routing true neural activations to Gateway egress...")

    try:
        while True:
            for slot in range(RING_BUFFER_DEPTH):
                sensory_slot = shm_ctx.sensory_ring[slot]
                current_tick = int(sensory_slot[0])

                if current_tick > last_processed_tick:
                    last_processed_tick = current_tick

                    # Read delayed cognitive axonal buffer: (t - τ) % K
                    delayed_slot = (current_tick - args.axon_delay) % RING_BUFFER_DEPTH
                    axon_cog_delayed = shm_ctx.axon_cog_ring[delayed_slot]
                    egress_slot = shm_ctx.egress_ring[slot]

                    # Read interoception telemetry from Cognitive Core
                    is_asleep = int(axon_cog_delayed[48])

                    # Egress layout: [0: is_asleep, 1: sleep_stage, 2: num_motors, 3..3+num_motors: motors]
                    egress_slot[0] = float(is_asleep)
                    egress_slot[1] = float(is_asleep)
                    egress_slot[2] = float(num_motors)

                    # Extract motor activations from axon_cog channels 32..(32 + num_motors)
                    for m_idx in range(num_motors):
                        if is_asleep:
                            egress_slot[3 + m_idx] = 0.0
                        else:
                            raw_activation = axon_cog_delayed[32 + m_idx]
                            egress_slot[3 + m_idx] = max(0.0, min(1.0, float(raw_activation)))

                    if current_tick % 25 == 0:
                        l_vals = [f"{egress_slot[3 + m]:.2f}" for m in motor_l_indices]
                        r_vals = [f"{egress_slot[3 + m]:.2f}" for m in motor_r_indices]
                        bite_val = f"{egress_slot[3 + bite_motor_idx]:.2f}" if 0 <= bite_motor_idx < num_motors else "N/A"
                        print(
                            f"   [Motor #{args.id}] Tick {current_tick:04d} | "
                            f"L: [{', '.join(l_vals)}] | R: [{', '.join(r_vals)}] | Bite: {bite_val} | "
                            f"Sleep: {is_asleep}"
                        )

            time.sleep(0.002)

    except KeyboardInterrupt:
        print("\n🛑 Motor Hub shutting down...")
    finally:
        shm_ctx.close()

if __name__ == "__main__":
    run_motor_hub()