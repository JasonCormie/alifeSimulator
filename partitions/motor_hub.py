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
    parser = argparse.ArgumentParser(description="Motor Hub Microservice (CPG, Spinal Reflex Loops & Actuator Drive)")
    parser.add_argument('--id', type=int, default=1, help="Client organism ID.")
    parser.add_argument('--schema', type=str, default="species_org_v7_3.json", help="Blueprint JSON path.")
    parser.add_argument('--axon-delay', type=int, default=1, help="Axonal conduction delay frames.")
    parser.add_argument('--dna', type=str, default="champions/tier_0_best.npz", help="Path to champion DNA npz.")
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

    # 2. Extract CPG Pacemaker Period from Champion DNA or Schema Default
    worm_cpg = 16
    if args.dna:
        try:
            dna_data = np.load(args.dna)
            current_dna = dna_data['weights'] if 'weights' in dna_data else dna_data['dna']
            physio_dna = current_dna[blueprint.synapse_count:].copy()
            if len(physio_dna) > 2:
                worm_cpg = max(1, int(physio_dna[2]))
            print(f"🧬 Loaded CPG period from DNA: {worm_cpg} ticks")
        except Exception as e:
            worm_cpg = max(1, int(blueprint.raw_json.get("cpg_period", 16)))
            print(f"⚠️ Could not load DNA ({e}), using default CPG period: {worm_cpg} ticks")
    else:
        worm_cpg = max(1, int(blueprint.raw_json.get("cpg_period", 16)))

    # 3. Initialize Grey Matter (Type 0 Canonical LIF) Reflex Interneuron State
    v_tactile_l = 0.0
    v_tactile_r = 0.0
    tau_tactile = 0.5  # Membrane potential decay factor

    last_processed_tick = -1
    print("⚡ Motor Hub operational: CPG pacemaker, Grey Matter reflex loops & spinal pain withdrawal active.")

    try:
        while True:
            for slot in range(RING_BUFFER_DEPTH):
                sensory_slot = shm_ctx.sensory_ring[slot]
                current_tick = int(sensory_slot[0])

                if current_tick > last_processed_tick:
                    last_processed_tick = current_tick

                    # Ingest direct tactile and nociceptive afferents from sensory_slot
                    touch_l = float(sensory_slot[11])
                    touch_r = float(sensory_slot[12])
                    pain_l = float(sensory_slot[13])
                    pain_r = float(sensory_slot[14])
                    bird_attacking = float(sensory_slot[15])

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

                    if is_asleep:
                        # Sleep state: motor outputs and spinal reflexes silenced by thalamic/brainstem gating
                        v_tactile_l = 0.0
                        v_tactile_r = 0.0
                        for m_idx in range(num_motors):
                            egress_slot[3 + m_idx] = 0.0
                    else:
                        # =================================================================
                        # 1. CENTRAL PATTERN GENERATOR (CPG Pacemaker Oscillator)
                        # =================================================================
                        # Rhythmic pacemaker (idx_cpg_pacemaker) runs directly inside Motor Hub
                        # driving locomotion thrusters with zero cognitive brain latency
                        cpg_phase = current_tick * (2.0 * np.pi / float(worm_cpg))
                        cpg_osc = float(np.sin(cpg_phase))
                        cpg_amp = 0.25
                        cpg_drive_l = cpg_amp * max(0.0, cpg_osc)
                        cpg_drive_r = cpg_amp * max(0.0, -cpg_osc)

                        # =================================================================
                        # 2. GREY MATTER REFLEX INTERNEURONS (Tactile Obstacle Avoidance)
                        # =================================================================
                        # Ingest tactile afferents via a localized pool of Grey Matter (Type 0)
                        # interneurons, executing instantaneous obstacle avoidance while
                        # preserving the Blood-Brain Barrier
                        v_tactile_l = (v_tactile_l * tau_tactile) + (touch_l * 0.8)
                        v_tactile_r = (v_tactile_r * tau_tactile) + (touch_r * 0.8)

                        reflex_delta_l = 0.0
                        reflex_delta_r = 0.0

                        if v_tactile_l >= 0.4 and v_tactile_r >= 0.4:
                            # Symmetrical collision: brake both thrusters
                            reflex_delta_l = -0.5
                            reflex_delta_r = -0.5
                        elif v_tactile_l >= 0.4:
                            # Left obstacle: brake ipsilateral thrusters, boost contralateral (turn right)
                            reflex_delta_l = -0.5
                            reflex_delta_r = +0.35
                        elif v_tactile_r >= 0.4:
                            # Right obstacle: brake ipsilateral thrusters, boost contralateral (turn left)
                            reflex_delta_r = -0.5
                            reflex_delta_l = +0.35

                        # =================================================================
                        # 3. BIFURCATED NOCICEPTIVE ROUTING (Spinal Withdrawal Reflex Arc)
                        # =================================================================
                        # Branch 1: Immediate local emergency escape reflex arc within Motor Hub (τ = 0)
                        # (Branch 2: Ascending spinothalamic tract targets Cognitive Core for Amygdala trauma)
                        withdrawal_active = False
                        withdrawal_l = 0.0
                        withdrawal_r = 0.0

                        if bird_attacking > 0.0 or (pain_l > 0.0 and pain_r > 0.0):
                            # Acute predation attack or bilateral tissue trauma: maximum bilateral dart escape
                            withdrawal_active = True
                            withdrawal_l = 1.0
                            withdrawal_r = 1.0
                        elif pain_l > 0.0:
                            # Left noxious impact: sharp contralateral escape whip away from damage
                            withdrawal_active = True
                            withdrawal_l = 0.0
                            withdrawal_r = 1.0
                        elif pain_r > 0.0:
                            # Right noxious impact: sharp contralateral escape whip away from damage
                            withdrawal_active = True
                            withdrawal_l = 1.0
                            withdrawal_r = 0.0

                        # =================================================================
                        # 4. MOTOR INTENT SYNTHESIS & EGRESS DISPATCH
                        # =================================================================
                        # Synthesize high-level cognitive commands, autonomous CPG rhythm,
                        # and spinal reflex modulations
                        for m_idx in range(num_motors):
                            raw_cog = float(axon_cog_delayed[32 + m_idx])

                            if m_idx == bite_motor_idx:
                                # Bite actuator governed by cognitive feeding/foraging intent;
                                # silenced during nociceptive withdrawal
                                if withdrawal_active:
                                    egress_slot[3 + m_idx] = 0.0
                                else:
                                    egress_slot[3 + m_idx] = max(0.0, min(1.0, raw_cog))
                            elif m_idx in motor_l_indices:
                                if withdrawal_active:
                                    egress_slot[3 + m_idx] = withdrawal_l
                                else:
                                    m_val = raw_cog + cpg_drive_l + reflex_delta_l
                                    egress_slot[3 + m_idx] = max(0.0, min(1.0, m_val))
                            elif m_idx in motor_r_indices:
                                if withdrawal_active:
                                    egress_slot[3 + m_idx] = withdrawal_r
                                else:
                                    m_val = raw_cog + cpg_drive_r + reflex_delta_r
                                    egress_slot[3 + m_idx] = max(0.0, min(1.0, m_val))
                            else:
                                if withdrawal_active:
                                    egress_slot[3 + m_idx] = 1.0
                                else:
                                    egress_slot[3 + m_idx] = max(0.0, min(1.0, raw_cog))

                    if current_tick % 25 == 0:
                        l_vals = [f"{egress_slot[3 + m]:.2f}" for m in motor_l_indices]
                        r_vals = [f"{egress_slot[3 + m]:.2f}" for m in motor_r_indices]
                        bite_val = f"{egress_slot[3 + bite_motor_idx]:.2f}" if 0 <= bite_motor_idx < num_motors else "N/A"
                        status_str = "Zzz..." if is_asleep else ("WITHDRAW!" if withdrawal_active else "Cruising")
                        print(
                            f"   [Motor #{args.id}] Tick {current_tick:04d} | "
                            f"L: [{', '.join(l_vals)}] | R: [{', '.join(r_vals)}] | Bite: {bite_val} | "
                            f"State: {status_str}"
                        )

            time.sleep(0.002)

    except KeyboardInterrupt:
        print("\n🛑 Motor Hub shutting down...")
    finally:
        shm_ctx.close()

if __name__ == "__main__":
    run_motor_hub()