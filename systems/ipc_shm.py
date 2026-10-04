# systems/ipc_shm.py
import numpy as np
from multiprocessing import shared_memory
from multiprocessing import resource_tracker

# Fixed topology constants
RING_BUFFER_DEPTH = 16  # K frames of axonal / sensory delay history
MAX_FOODS = 64
MAX_BIRDS = 16
MAX_OTHER_WORMS = 16
MAX_MOTORS = 8
MAX_AXON_VIS = 64        # Retinotopic projection nodes to cognitive core
MAX_AXON_COG = 64        # Cognitive projection nodes to motor hub

SENSORY_SCALARS_COUNT = 20
SENSORY_BUFFER_STRIDE = (
    SENSORY_SCALARS_COUNT
    + (MAX_FOODS * 2)
    + (MAX_BIRDS * 2)
    + (MAX_OTHER_WORMS * 2)
)

EGRESS_BUFFER_STRIDE = 3 + MAX_MOTORS + 3

def _detach_from_tracker(shm_obj: shared_memory.SharedMemory):
    """
    Prevents the local process resource_tracker from monitoring an attached SHM block.
    This stops spurious leak warnings and prevents consumer processes from unlinking
    memory owned by the Gateway during exit.
    """
    try:
        resource_tracker.unregister(shm_obj._name, "shared_memory")
    except Exception:
        pass

class OrganismSharedMemory:
    """Manages POSIX shared memory allocations and NumPy buffer views for IPC."""

    def __init__(self, client_id: int, create: bool = False):
        self.client_id = client_id
        self.create = create
        self.name_sensory = f"alife_sensory_shm_{client_id}"
        self.name_axon_vis = f"alife_axon_vis_shm_{client_id}"
        self.name_axon_cog = f"alife_axon_cog_shm_{client_id}"
        self.name_egress = f"alife_egress_shm_{client_id}"

        self.sensory_bytes = RING_BUFFER_DEPTH * SENSORY_BUFFER_STRIDE * 8
        self.axon_vis_bytes = RING_BUFFER_DEPTH * MAX_AXON_VIS * 8
        self.axon_cog_bytes = RING_BUFFER_DEPTH * MAX_AXON_COG * 8
        self.egress_bytes = RING_BUFFER_DEPTH * EGRESS_BUFFER_STRIDE * 8

        if create:
            self.shm_sensory = shared_memory.SharedMemory(create=True, size=self.sensory_bytes, name=self.name_sensory)
            self.shm_axon_vis = shared_memory.SharedMemory(create=True, size=self.axon_vis_bytes, name=self.name_axon_vis)
            self.shm_axon_cog = shared_memory.SharedMemory(create=True, size=self.axon_cog_bytes, name=self.name_axon_cog)
            self.shm_egress = shared_memory.SharedMemory(create=True, size=self.egress_bytes, name=self.name_egress)
        else:
            self.shm_sensory = shared_memory.SharedMemory(name=self.name_sensory)
            self.shm_axon_vis = shared_memory.SharedMemory(name=self.name_axon_vis)
            self.shm_axon_cog = shared_memory.SharedMemory(name=self.name_axon_cog)
            self.shm_egress = shared_memory.SharedMemory(name=self.name_egress)

            # Untrack consumer attachments from this process's tracker
            for shm in (self.shm_sensory, self.shm_axon_vis, self.shm_axon_cog, self.shm_egress):
                _detach_from_tracker(shm)

        # Map 1D and 2D ndarray views with zero copies
        self.sensory_ring = np.ndarray((RING_BUFFER_DEPTH, SENSORY_BUFFER_STRIDE), dtype=np.float64, buffer=self.shm_sensory.buf)
        self.axon_vis_ring = np.ndarray((RING_BUFFER_DEPTH, MAX_AXON_VIS), dtype=np.float64, buffer=self.shm_axon_vis.buf)
        self.axon_cog_ring = np.ndarray((RING_BUFFER_DEPTH, MAX_AXON_COG), dtype=np.float64, buffer=self.shm_axon_cog.buf)
        self.egress_ring = np.ndarray((RING_BUFFER_DEPTH, EGRESS_BUFFER_STRIDE), dtype=np.float64, buffer=self.shm_egress.buf)

        if create:
            self.sensory_ring.fill(0.0)
            self.axon_vis_ring.fill(0.0)
            self.axon_cog_ring.fill(0.0)
            self.egress_ring.fill(0.0)

    def close(self):
        self.shm_sensory.close()
        self.shm_axon_vis.close()
        self.shm_axon_cog.close()
        self.shm_egress.close()

    def unlink(self):
        if self.create:
            for shm in (self.shm_sensory, self.shm_axon_vis, self.shm_axon_cog, self.shm_egress):
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass