# systems/ipc_shm.py
# POSIX Shared Memory IPC Ring Buffers for Multi-Core Hemispheric Split (L + R + Midline).
# Indices 0..211 of sensory_ring remain 100% backward-compatible with parity tests.
# All comments strictly use Python # syntax throughout.
import inspect
import struct
import numpy as np
from multiprocessing import shared_memory
from multiprocessing import resource_tracker

# Fixed topology constants
RING_BUFFER_DEPTH = 16   # K frames of axonal / sensory delay history
MAX_FOODS = 64
MAX_BIRDS = 16
MAX_OTHER_WORMS = 16
MAX_MOTORS = 16          # Matches server.py MAX_MOTORS_PER_CLIENT = 16
MAX_HEMI_NODES = 2048    # Full v12 (1360+) connectome signal vector width
MAX_HEMI_DOMAINS = 128   # Max astrocyte domains for cross-process fibrous syncytium sync
HEMI_META_STRIDE = 16    # Per-tick lock-free coordination, motor commands & USWS flags

# Legacy sensory_ring layout [0..211] preserved identically for parity test compatibility:
#   [0..19]     scalars (tick, wid, x, y, angle, stomach, health, sun_i, sun_x, sun_y, temp,
#                        touch_l, touch_r, pain_l, pain_r, bird_attack, meal, nf, nb, nw)
#   [20..147]   foods (64 * 2)
#   [148..179]  birds (16 * 2)
#   [180..211]  other_worms (16 * 2)
SENSORY_SCALARS_COUNT = 20
SENSORY_EXT_OFFSET = (
    SENSORY_SCALARS_COUNT
    + (MAX_FOODS * 2)
    + (MAX_BIRDS * 2)
    + (MAX_OTHER_WORMS * 2)
)  # 212
SENSORY_EXT_STRIDE = 160
SENSORY_BUFFER_STRIDE = SENSORY_EXT_OFFSET + SENSORY_EXT_STRIDE  # 372

# Extended sensory_ring indices (>= 212):
#   [212]: v_real, [213]: omega_real, [214]: max_stomach, [215]: food_yield,
#   [216]: egg_cost, [217]: body_temp_c, [218]: wind_x, [219]: wind_y,
#   [220]: sflags, [221]: carried_pebble, [222]: oestrous_stage,
#   [223]: oestrous_phase, [224]: adoption_epoch
#   [225..288]: foods_kind_morph[64] (kind * 10 + morph, 2550+ = inactive)
#   [289..304]: birds_state[16]
#   [305..322]: pebbles[6 * 3] (px, py, holder_id)
EXT_V_REAL          = 212
EXT_OMEGA_REAL      = 213
EXT_MAX_STOMACH     = 214
EXT_FOOD_YIELD      = 215
EXT_EGG_COST        = 216
EXT_BODY_TEMP       = 217
EXT_WIND_X          = 218
EXT_WIND_Y          = 219
EXT_SFLAGS          = 220
EXT_CARRIED_PEBBLE  = 221
EXT_OESTRUS_STAGE   = 222
EXT_OESTRUS_PHASE   = 223
EXT_ADOPTION_EPOCH  = 224
EXT_FOODS_META_OFF  = 225
EXT_BIRDS_STATE_OFF = 289
EXT_PEBBLES_OFF     = 305

# Egress buffer: [0]=is_asleep, [1]=sleep_stage, [2]=num_motors,
#                [3..18]=motors[16], [19]=oviposit_trigger, [20]=egg_x, [21]=egg_y,
#                [22]=cflags, [23]=brain_atp_burned
EGRESS_BUFFER_STRIDE = 3 + MAX_MOTORS + 5  # 24
EGRESS_OVIP_TRIG = 3 + MAX_MOTORS
EGRESS_EGG_X     = 3 + MAX_MOTORS + 1
EGRESS_EGG_Y     = 3 + MAX_MOTORS + 2
EGRESS_CFLAGS    = 3 + MAX_MOTORS + 3
EGRESS_BRAIN_ATP = 3 + MAX_MOTORS + 4

ARENA_OBJ_SHAPE = (32, 6)
ZYGOTE_SHM_BYTES = 524_288  # 512 KB for zlib-compressed sparse float64 v12 zygote DNA


_SHM_SUPPORTS_TRACK = "track" in inspect.signature(shared_memory.SharedMemory.__init__).parameters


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


def _attach_shm(name: str) -> shared_memory.SharedMemory:
    """Attaches to an existing SHM segment without stealing owner resource tracking."""
    if _SHM_SUPPORTS_TRACK:
        return shared_memory.SharedMemory(name=name, create=False, track=False)
    shm = shared_memory.SharedMemory(name=name, create=False)
    _detach_from_tracker(shm)
    return shm


class OrganismSharedMemory:
    """Manages POSIX shared memory allocations and NumPy buffer views for IPC."""

    def __init__(self, client_id: int, create: bool = False):
        self.client_id = client_id
        self.create = create
        self.name_sensory = f"alife_sensory_shm_{client_id}"
        self.name_egress = f"alife_egress_shm_{client_id}"
        self.name_callosum_l2r = f"alife_callosum_l2r_shm_{client_id}"
        self.name_callosum_r2l = f"alife_callosum_r2l_shm_{client_id}"
        self.name_midline_sig = f"alife_midline_sig_shm_{client_id}"
        self.name_hemi_meta = f"alife_hemi_meta_shm_{client_id}"
        self.name_sync_meta = f"alife_sync_meta_shm_{client_id}"
        self.name_arena = f"alife_arena_shm_{client_id}"
        self.name_zygote = f"alife_zygote_shm_{client_id}"

        self.sensory_bytes = RING_BUFFER_DEPTH * SENSORY_BUFFER_STRIDE * 8
        self.egress_bytes = RING_BUFFER_DEPTH * EGRESS_BUFFER_STRIDE * 8
        self.callosum_bytes = RING_BUFFER_DEPTH * MAX_HEMI_NODES * 8
        self.hemi_meta_bytes = RING_BUFFER_DEPTH * HEMI_META_STRIDE * 8
        self.sync_meta_bytes = RING_BUFFER_DEPTH * (MAX_HEMI_DOMAINS * 4) * 8
        self.arena_bytes = ARENA_OBJ_SHAPE[0] * ARENA_OBJ_SHAPE[1] * 8

        if create:
            self.shm_sensory = shared_memory.SharedMemory(create=True, size=self.sensory_bytes, name=self.name_sensory)
            self.shm_egress = shared_memory.SharedMemory(create=True, size=self.egress_bytes, name=self.name_egress)
            self.shm_callosum_l2r = shared_memory.SharedMemory(create=True, size=self.callosum_bytes, name=self.name_callosum_l2r)
            self.shm_callosum_r2l = shared_memory.SharedMemory(create=True, size=self.callosum_bytes, name=self.name_callosum_r2l)
            self.shm_midline_sig = shared_memory.SharedMemory(create=True, size=self.callosum_bytes, name=self.name_midline_sig)
            self.shm_hemi_meta = shared_memory.SharedMemory(create=True, size=self.hemi_meta_bytes, name=self.name_hemi_meta)
            self.shm_sync_meta = shared_memory.SharedMemory(create=True, size=self.sync_meta_bytes, name=self.name_sync_meta)
            self.shm_arena = shared_memory.SharedMemory(create=True, size=self.arena_bytes, name=self.name_arena)
            self.shm_zygote = shared_memory.SharedMemory(create=True, size=ZYGOTE_SHM_BYTES, name=self.name_zygote)
        else:
            self.shm_sensory = _attach_shm(self.name_sensory)
            self.shm_egress = _attach_shm(self.name_egress)
            self.shm_callosum_l2r = _attach_shm(self.name_callosum_l2r)
            self.shm_callosum_r2l = _attach_shm(self.name_callosum_r2l)
            self.shm_midline_sig = _attach_shm(self.name_midline_sig)
            self.shm_hemi_meta = _attach_shm(self.name_hemi_meta)
            self.shm_sync_meta = _attach_shm(self.name_sync_meta)
            self.shm_arena = _attach_shm(self.name_arena)
            self.shm_zygote = _attach_shm(self.name_zygote)

        # Map zero-copy NumPy views
        self.sensory_ring = np.ndarray((RING_BUFFER_DEPTH, SENSORY_BUFFER_STRIDE), dtype=np.float64, buffer=self.shm_sensory.buf)
        self.egress_ring = np.ndarray((RING_BUFFER_DEPTH, EGRESS_BUFFER_STRIDE), dtype=np.float64, buffer=self.shm_egress.buf)
        self.callosum_l2r_ring = np.ndarray((RING_BUFFER_DEPTH, MAX_HEMI_NODES), dtype=np.float64, buffer=self.shm_callosum_l2r.buf)
        self.callosum_r2l_ring = np.ndarray((RING_BUFFER_DEPTH, MAX_HEMI_NODES), dtype=np.float64, buffer=self.shm_callosum_r2l.buf)
        self.midline_signals_ring = np.ndarray((RING_BUFFER_DEPTH, MAX_HEMI_NODES), dtype=np.float64, buffer=self.shm_midline_sig.buf)
        self.hemi_meta_ring = np.ndarray((RING_BUFFER_DEPTH, HEMI_META_STRIDE), dtype=np.float64, buffer=self.shm_hemi_meta.buf)
        self.syncytium_meta_ring = np.ndarray((RING_BUFFER_DEPTH, MAX_HEMI_DOMAINS * 4), dtype=np.float64, buffer=self.shm_sync_meta.buf)
        self.arena_objects = np.ndarray(ARENA_OBJ_SHAPE, dtype=np.float64, buffer=self.shm_arena.buf)
        self.zygote_buf = np.ndarray((ZYGOTE_SHM_BYTES,), dtype=np.uint8, buffer=self.shm_zygote.buf)

        if create:
            self.sensory_ring.fill(0.0)
            self.egress_ring.fill(0.0)
            self.callosum_l2r_ring.fill(0.0)
            self.callosum_r2l_ring.fill(0.0)
            self.midline_signals_ring.fill(0.0)
            self.hemi_meta_ring.fill(0.0)
            self.syncytium_meta_ring.fill(0.0)
            self.arena_objects.fill(0.0)
            self.zygote_buf.fill(0)

    def write_zygote_dna(self, epoch: int, compressed_dna_bytes: bytes):
        """Publishes zlib-compressed sparse float64 zygote DNA for lockstep worker hot-reload."""
        n = len(compressed_dna_bytes)
        if n + 8 > ZYGOTE_SHM_BYTES:
            raise ValueError(f"Compressed zygote DNA ({n} B) exceeds SHM cap ({ZYGOTE_SHM_BYTES - 8} B)")
        self.zygote_buf[8:8 + n] = np.frombuffer(compressed_dna_bytes, dtype=np.uint8)
        self.zygote_buf[0:8] = np.frombuffer(struct.pack('<2I', int(epoch), int(n)), dtype=np.uint8)

    def read_zygote_dna(self):
        """Returns (epoch, compressed_dna_bytes) currently stored in shm_zygote."""
        epoch, n = struct.unpack('<2I', bytes(self.zygote_buf[0:8]))
        if n == 0 or n + 8 > ZYGOTE_SHM_BYTES:
            return int(epoch), b""
        return int(epoch), bytes(self.zygote_buf[8:8 + n])

    def _all_shms(self):
        return (
            self.shm_sensory, self.shm_egress,
            self.shm_callosum_l2r, self.shm_callosum_r2l, self.shm_midline_sig,
            self.shm_hemi_meta, self.shm_sync_meta,
            self.shm_arena, self.shm_zygote,
        )

    def close(self):
        for shm in self._all_shms():
            shm.close()

    def unlink(self):
        if self.create:
            for shm in self._all_shms():
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass
