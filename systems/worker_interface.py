# Worker process attachment pattern
from systems.ipc_shm import OrganismSharedMemory, RING_BUFFER_DEPTH

class WorkerInterface:
    def __init__(self, client_id: int):
        # Attach to the gateway's shared memory segments (create=False)
        self.shm_ctx = OrganismSharedMemory(client_id=client_id, create=False)

    def read_sensory_frame(self, target_tick: int):
        ring_idx = target_tick % RING_BUFFER_DEPTH
        return self.shm_ctx.sensory_ring[ring_idx]

    def read_axonal_projection(self, target_tick: int, delay: int):
        # Read from the past to compute the present (lock-free pipelining)
        delayed_idx = (target_tick - delay) % RING_BUFFER_DEPTH
        return self.shm_ctx.axon_vis_ring[delayed_idx]

    def write_egress_intent(self, target_tick: int, motor_intents: list, is_asleep: int, sleep_stage: int):
        ring_idx = target_tick % RING_BUFFER_DEPTH
        egress = self.shm_ctx.egress_ring[ring_idx]
        egress[0] = float(is_asleep)
        egress[1] = float(sleep_stage)
        egress[2] = float(len(motor_intents))
        for i, val in enumerate(motor_intents):
            egress[3 + i] = val