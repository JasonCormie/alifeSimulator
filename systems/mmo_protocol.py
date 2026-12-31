# systems/mmo_protocol.py
# Dual-Channel MMO Network Protocol (UDP 10Hz Real-Time + TCP Lifecycle on Port 5555)
# Single Source of Truth for Server, Client, Gateway, and Spectator.
# Includes lossless sparse float64+zlib genome codecs and Infradian Oestrous Cycle helpers.
# All comments strictly use Python # syntax throughout.
import math
import socket
import struct
import zlib
import numpy as np

SERVER_IP = '127.0.0.1'
SERVER_PORT = 5555

# Protocol Opcodes
OP_HANDSHAKE    = 0   # TCP: Client -> Server registration (compressed schema + sparse float64 germline DNA)
OP_TICK         = 1   # UDP: 10Hz real-time bidirectional world/intent stream (< 1,200 B)
OP_ACK          = 2   # TCP: Server -> Client handshake/rebirth confirmation + tier params + static env_objects
OP_ERROR        = 3   # TCP/UDP: Server -> Client rejection
OP_DISCONNECT   = 4   # UDP/TCP: Client -> Server graceful exit
OP_SPECTATOR    = 5   # UDP: Spectator -> Server keepalive registration
OP_GLOBAL_STATE = 6   # UDP: Server -> Spectator ecosystem snapshot
OP_EGG_LAY      = 7   # UDP: Client -> Server compact 21-byte oviposition trigger
OP_EGG_HATCH    = 8   # UDP: Server -> Clients notification (<B I I i B>)
OP_ADOPT_EGG    = 9   # TCP: Server -> Client adoption payload + exact float64 sparse zygote DNA
OP_REBIRTH      = 10  # TCP: Client -> Server (<I I> client_id, token) death reincarnation request
OP_EGG_ACK      = 11  # UDP: Server -> Client (<B 3I i B>) oviposition result

# =====================================================================
# INFRADIAN NEUROENDOCRINE OESTROUS CYCLE
# =====================================================================
OESTROUS_PERIOD_FRAMES = 3600.0  # 1.2 solar days at 3000 frames/day (60 s at 60 Hz)
OESTRUS_DIOESTRUS  = 0           # [0.00, 0.50) * 2pi: basal quiescence, non-receptive
OESTRUS_PROESTRUS  = 1           # [0.50, 0.68) * 2pi: estradiol/Kisspeptin rise; eligible to sire
OESTRUS_OESTRUS    = 2           # [0.68, 0.88) * 2pi: fertile heat; required to ovulate & oviposit
OESTRUS_METOESTRUS = 3           # [0.88, 1.00) * 2pi: post-ovulatory luteal refractory
OESTRUS_ENTRY_PHASE = 0.68 * 2.0 * math.pi
METOESTRUS_ENTRY_PHASE = 0.88 * 2.0 * math.pi
OESTRUS_STAGE_NAMES = ("DIOESTRUS", "PRO-OESTRUS", "OESTRUS", "METOESTRUS")

TWO_PI = 2.0 * math.pi
GOLDEN_ANGLE = 2.399963229728653

def initial_oestrous_phase(client_id: int, jitter: float = 0.0) -> float:
    """Golden-angle phase dispersion so organisms start naturally desynchronized."""
    return ((int(client_id) * GOLDEN_ANGLE) + float(jitter)) % TWO_PI

def compute_oestrous_stage(phase: float) -> int:
    """Maps normalized oestrous phase [0, 2pi) to discrete neuroendocrine stage 0..3."""
    frac = (float(phase) % TWO_PI) / TWO_PI
    if frac < 0.50:
        return OESTRUS_DIOESTRUS
    if frac < 0.68:
        return OESTRUS_PROESTRUS
    if frac < 0.88:
        return OESTRUS_OESTRUS
    return OESTRUS_METOESTRUS

def advance_oestrous_phase(
    phase: float,
    frames: int,
    is_adult: bool,
    stomach_ratio: float,
    leptin: float = 0.65,
    under_trauma: bool = False,
    nearby_adult_phases=(),
):
    """
    Advances the infradian oestrous oscillator with:
    1. Juvenile quiescence (held in DIOESTRUS prior to maturation).
    2. Hypothalamic amenorrhea (late PRO-OESTRUS stalls 5x under starvation or acute trauma).
    3. Whitten pheromonal synchrony (gentle Kuramoto phase pulling from adults within 90 px).
    Returns (new_phase, new_stage).
    """
    norm_phase = float(phase) % TWO_PI
    if not is_adult:
        return norm_phase, OESTRUS_DIOESTRUS

    d_phase = float(frames) * (TWO_PI / OESTROUS_PERIOD_FRAMES)

    # Nutritional / stress LH-surge gate in late PRO-OESTRUS [0.58, 0.68) * 2pi
    frac = norm_phase / TWO_PI
    if 0.58 <= frac < 0.68:
        if float(stomach_ratio) < 0.35 or float(leptin) < 0.40 or bool(under_trauma):
            d_phase *= 0.20

    # Whitten pheromonal synchrony from nearby awake adult conspecifics
    if nearby_adult_phases:
        sync_pull = 0.0
        for p_phase in nearby_adult_phases:
            sync_pull += 0.0025 * float(frames) * math.sin(float(p_phase) - norm_phase)
        if sync_pull > 0.08:
            sync_pull = 0.08
        elif sync_pull < -0.08:
            sync_pull = -0.08
        d_phase += sync_pull

    new_phase = (norm_phase + d_phase) % TWO_PI
    return new_phase, compute_oestrous_stage(new_phase)

# =====================================================================
# LOSSLESS SPARSE FLOAT64 + ZLIB GENOME CODEC
# =====================================================================
MAX_TCP_PAYLOAD_BYTES = 32_000_000

def pack_sparse_dna_bytes(dna) -> bytes:
    """Losslessly encodes a 1D float64 DNA array as zlib-compressed (int32 idx, float64 val)."""
    arr = np.ascontiguousarray(np.asarray(dna, dtype=np.float64).ravel())
    nz = np.flatnonzero(arr).astype(np.int32)
    vals = np.ascontiguousarray(arr[nz], dtype=np.float64)
    raw = struct.pack('<I I', len(arr), len(nz)) + nz.tobytes() + vals.tobytes()
    return zlib.compress(raw, level=3)

def unpack_sparse_dna_bytes(comp: bytes) -> np.ndarray:
    """Restores a compressed sparse genome payload back to an exact 1D float64 array."""
    raw = zlib.decompress(comp)
    total_len, nnz = struct.unpack_from('<I I', raw, 0)
    out = np.zeros(int(total_len), dtype=np.float64)
    if nnz > 0:
        idx_off = 8
        val_off = idx_off + (int(nnz) * 4)
        idx = np.frombuffer(raw, dtype=np.int32, count=int(nnz), offset=idx_off)
        vals = np.frombuffer(raw, dtype=np.float64, count=int(nnz), offset=val_off)
        out[idx] = vals
    return out

# =====================================================================
# TCP RELIABLE FRAMING (<B I> + PAYLOAD)
# =====================================================================
FMT_TCP_HDR = '<B I'
SZ_TCP_HDR = struct.calcsize(FMT_TCP_HDR)  # 5 Bytes

def pack_tcp_frame(opcode: int, payload: bytes) -> bytes:
    return struct.pack(FMT_TCP_HDR, int(opcode) & 0xFF, len(payload)) + payload

def send_tcp_frame(sock: socket.socket, opcode: int, payload: bytes):
    sock.sendall(pack_tcp_frame(opcode, payload))

def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("TCP peer closed connection")
        buf.extend(chunk)
    return bytes(buf)

def recv_tcp_frame_blocking(sock: socket.socket, timeout: float = 5.0):
    prev_timeout = sock.gettimeout()
    sock.settimeout(timeout)
    try:
        hdr = _recv_exact(sock, SZ_TCP_HDR)
        opcode, length = struct.unpack(FMT_TCP_HDR, hdr)
        if length > MAX_TCP_PAYLOAD_BYTES:
            raise ValueError(f"TCP payload length {length} exceeds cap {MAX_TCP_PAYLOAD_BYTES}")
        payload = _recv_exact(sock, length) if length > 0 else b""
        return int(opcode), payload
    finally:
        sock.settimeout(prev_timeout)

class TcpFrameBuffer:
    """Non-blocking stream reassembler for <B I> + payload TCP frames."""
    def __init__(self, max_payload: int = MAX_TCP_PAYLOAD_BYTES):
        self._buf = bytearray()
        self._max_payload = int(max_payload)

    def feed(self, data: bytes):
        if data:
            self._buf.extend(data)
        frames = []
        while len(self._buf) >= SZ_TCP_HDR:
            opcode, length = struct.unpack_from(FMT_TCP_HDR, self._buf, 0)
            if length > self._max_payload:
                self._buf.clear()
                raise ValueError(f"Malformed TCP frame length: {length}")
            total = SZ_TCP_HDR + length
            if len(self._buf) < total:
                break
            payload = bytes(self._buf[SZ_TCP_HDR:total])
            del self._buf[:total]
            frames.append((int(opcode), payload))
        return frames

# =====================================================================
# TCP LIFECYCLE PAYLOADS
# =====================================================================
FMT_HANDSHAKE_TCP_HDR = '<4I'
SZ_HANDSHAKE_TCP_HDR = struct.calcsize(FMT_HANDSHAKE_TCP_HDR)  # 16 Bytes

def pack_handshake_tcp(client_id: int, tier: int, schema_str: str, germline_dna) -> bytes:
    z_schema = zlib.compress(schema_str.encode('utf-8'), level=3)
    z_dna = pack_sparse_dna_bytes(germline_dna)
    hdr = struct.pack(FMT_HANDSHAKE_TCP_HDR, int(client_id), int(tier), len(z_schema), len(z_dna))
    return hdr + z_schema + z_dna

def unpack_handshake_tcp(payload: bytes):
    client_id, tier, z_schema_len, z_dna_len = struct.unpack_from(FMT_HANDSHAKE_TCP_HDR, payload, 0)
    off = SZ_HANDSHAKE_TCP_HDR
    schema_str = zlib.decompress(payload[off:off + z_schema_len]).decode('utf-8')
    off += z_schema_len
    germline_dna = unpack_sparse_dna_bytes(payload[off:off + z_dna_len])
    return int(client_id), int(tier), schema_str, germline_dna

# ACK: client_id, token, 10 floats, 192 floats (32x6 env_objects)
FMT_ACK_TCP = '<2I 10f 192f'
SZ_ACK_TCP = struct.calcsize(FMT_ACK_TCP)

def pack_ack_tcp(
    client_id, token,
    env_width, env_height, max_stomach, food_yield, egg_cost,
    connectome_ratio_u, radius_ratio_r, spawn_x, spawn_y,
    init_oestrous_phase_val, env_objects
) -> bytes:
    eo_flat = np.zeros(192, dtype=np.float32)
    if env_objects is not None:
        eo_arr = np.asarray(env_objects[:32, :6], dtype=np.float32).ravel()
        eo_flat[:len(eo_arr)] = eo_arr
    return struct.pack(
        FMT_ACK_TCP,
        int(client_id), int(token),
        float(env_width), float(env_height), float(max_stomach), float(food_yield), float(egg_cost),
        float(connectome_ratio_u), float(radius_ratio_r), float(spawn_x), float(spawn_y),
        float(init_oestrous_phase_val),
        *eo_flat.tolist()
    )

def unpack_ack_tcp(payload: bytes) -> dict:
    vals = struct.unpack_from(FMT_ACK_TCP, payload, 0)
    eo = np.asarray(vals[12:204], dtype=np.float64).reshape((32, 6))
    return {
        'client_id': int(vals[0]),
        'token': int(vals[1]),
        'env_width': float(vals[2]),
        'env_height': float(vals[3]),
        'max_stomach': float(vals[4]),
        'food_yield': float(vals[5]),
        'egg_cost': float(vals[6]),
        'connectome_ratio_u': float(vals[7]),
        'radius_ratio_r': float(vals[8]),
        'spawn_x': float(vals[9]),
        'spawn_y': float(vals[10]),
        'init_oestrous_phase': float(vals[11]),
        'env_objects': eo,
    }

# ADOPT_EGG: client_id, token, spawn_x, spawn_y, egg_id, parent_id, sire_id, is_sexual,
#            8 floats (env_w, env_h, max_st, yield, egg_cost, u, r, init_phase), 192 floats, z_dna_len
FMT_ADOPT_EGG_TCP = '<2I 2f 2I i B 8f 192f I'
SZ_ADOPT_EGG_TCP = struct.calcsize(FMT_ADOPT_EGG_TCP)

def pack_adopt_egg_tcp(
    client_id, token, spawn_x, spawn_y, egg_id, parent_id, sire_id, is_sexual,
    env_width, env_height, max_stomach, food_yield, egg_cost,
    connectome_ratio_u, radius_ratio_r, init_oestrous_phase_val, env_objects, zygote_dna
) -> bytes:
    eo_flat = np.zeros(192, dtype=np.float32)
    if env_objects is not None:
        eo_arr = np.asarray(env_objects[:32, :6], dtype=np.float32).ravel()
        eo_flat[:len(eo_arr)] = eo_arr
    z_dna = pack_sparse_dna_bytes(zygote_dna)
    hdr = struct.pack(
        FMT_ADOPT_EGG_TCP,
        int(client_id), int(token),
        float(spawn_x), float(spawn_y),
        int(egg_id), int(parent_id), int(sire_id), 1 if is_sexual else 0,
        float(env_width), float(env_height), float(max_stomach), float(food_yield), float(egg_cost),
        float(connectome_ratio_u), float(radius_ratio_r), float(init_oestrous_phase_val),
        *eo_flat.tolist(),
        len(z_dna)
    )
    return hdr + z_dna

def unpack_adopt_egg_tcp(payload: bytes) -> dict:
    vals = struct.unpack_from(FMT_ADOPT_EGG_TCP, payload, 0)
    eo = np.asarray(vals[16:208], dtype=np.float64).reshape((32, 6))
    z_len = int(vals[208])
    z_dna = payload[SZ_ADOPT_EGG_TCP:SZ_ADOPT_EGG_TCP + z_len]
    return {
        'client_id': int(vals[0]),
        'token': int(vals[1]),
        'spawn_x': float(vals[2]),
        'spawn_y': float(vals[3]),
        'egg_id': int(vals[4]),
        'parent_id': int(vals[5]),
        'sire_id': int(vals[6]),
        'is_sexual': bool(vals[7]),
        'env_width': float(vals[8]),
        'env_height': float(vals[9]),
        'max_stomach': float(vals[10]),
        'food_yield': float(vals[11]),
        'egg_cost': float(vals[12]),
        'connectome_ratio_u': float(vals[13]),
        'radius_ratio_r': float(vals[14]),
        'init_oestrous_phase': float(vals[15]),
        'env_objects': eo,
        'zygote_dna': unpack_sparse_dna_bytes(z_dna),
    }

FMT_REBIRTH_TCP = '<2I'
SZ_REBIRTH_TCP = struct.calcsize(FMT_REBIRTH_TCP)

# =====================================================================
# SINGLE-MTU UDP PACKET FORMATS (< 1,200 BYTES)
# =====================================================================
# Client -> Server bitflags
CFLAG_ASLEEP      = 1
CFLAG_FROZEN      = 2
CFLAG_RECEPTIVE   = 4
CFLAG_DROP_PEBBLE = 8

# Server -> Client bitflags (uint16)
SFLAG_TOUCH_L     = 1
SFLAG_TOUCH_R     = 2
SFLAG_PAIN_L      = 4
SFLAG_PAIN_R      = 8
SFLAG_BIRD_ATTACK = 16
SFLAG_MEAL        = 32
SFLAG_MATED       = 64
SFLAG_TOXIN_CRAMP = 128
SFLAG_IN_BURROW   = 256
SFLAG_SPERMATHECA = 512

# Peer status bitflags inside OP_TICK peer entries
PFLAG_ASLEEP      = 1
PFLAG_RECEPTIVE   = 2
PFLAG_FROZEN      = 4
PFLAG_IN_BURROW   = 8

# OP_EGG_ACK flags
EGG_ACK_ACCEPTED        = 1
EGG_ACK_SEXUAL          = 2
EGG_ACK_USED_SPERMATHECA = 4

# Client Intent Header (23 Bytes) + num_motors * float32
FMT_CLIENT_TICK_HDR = '<B 2I 4B 2f'
SZ_CLIENT_TICK_HDR = struct.calcsize(FMT_CLIENT_TICK_HDR)

# Authoritative Server Tick Header (77 Bytes)
FMT_SERVER_TICK_HDR = '<B I 15f H b B 4H'
SZ_SERVER_TICK_HDR = struct.calcsize(FMT_SERVER_TICK_HDR)

FMT_TICK_FOOD = '<2f 2B'
SZ_TICK_FOOD = struct.calcsize(FMT_TICK_FOOD)

FMT_TICK_BIRD = '<2f B'
SZ_TICK_BIRD = struct.calcsize(FMT_TICK_BIRD)

FMT_TICK_PEBBLE = '<2f b'
SZ_TICK_PEBBLE = struct.calcsize(FMT_TICK_PEBBLE)

FMT_TICK_PEER = '<H 3f 2B'
SZ_TICK_PEER = struct.calcsize(FMT_TICK_PEER)

# Compact Oviposition Trigger (21 Bytes)
FMT_EGG_LAY_HDR = '<B 3I 2f'
SZ_EGG_LAY_HDR = struct.calcsize(FMT_EGG_LAY_HDR)

# Oviposition Ack (18 Bytes)
FMT_EGG_ACK = '<B 3I i B'
SZ_EGG_ACK = struct.calcsize(FMT_EGG_ACK)

# Egg Hatch Notification (14 Bytes)
FMT_EGG_HATCH = '<B 2I i B'
SZ_EGG_HATCH = struct.calcsize(FMT_EGG_HATCH)

# Spectator Global State Header (37 Bytes)
FMT_GLOBAL_STATE_HDR = '<B 6H 6f'
SZ_GLOBAL_STATE_HDR = struct.calcsize(FMT_GLOBAL_STATE_HDR)

FMT_SPEC_WORM = '<H 6f 4B b'
SZ_SPEC_WORM = struct.calcsize(FMT_SPEC_WORM)

FMT_SPEC_EGG = '<I H h B 4f'
SZ_SPEC_EGG = struct.calcsize(FMT_SPEC_EGG)

FMT_SPEC_OBJ = '<B 4f b'
SZ_SPEC_OBJ = struct.calcsize(FMT_SPEC_OBJ)

FMT_SPEC_ARC = '<4f'
SZ_SPEC_ARC = struct.calcsize(FMT_SPEC_ARC)

# Arena object type codes for OP_GLOBAL_STATE
OBJ_THERMAL = 0
OBJ_ROCK    = 1
OBJ_PATCH   = 2
OBJ_BURROW  = 3
OBJ_PEBBLE  = 4
