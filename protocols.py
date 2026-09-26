import struct
import numpy as np

# Network Configuration
SERVER_IP = '127.0.0.1'
SERVER_PORT = 5555

# Protocol Opcodes
OP_HANDSHAKE    = 0  # Client -> Server (Register)
OP_TICK         = 1  # Bidirectional (State broadcast / Motor intent)
OP_ACK          = 2  # Server -> Client (Handshake accept with security token)
OP_ERROR        = 3  # Server -> Client (Connection rejected)
OP_DISCONNECT   = 4  # Bidirectional (Graceful session exit)
OP_SPECTATOR    = 5  # Spectator -> Server (Register LAN observer)
OP_GLOBAL_STATE = 6  # Server -> Spectator (Full world snapshot)
OP_EGG_LAY      = 7  # Client -> Server (In-situ oviposition payload)
OP_EGG_HATCH    = 8  # Server -> Broadcast (Egg matured notification)

# Packed C-Struct Header Formats
# Handshake: Opcode(B), ID(I), SchemaLen(I)
FMT_HANDSHAKE = '<B I I'

# Ack: Opcode(B), ClientID(I), SessionToken(I)
FMT_ACK = '<B I I'

# Client Tick Intent: Opcode(B), ClientID(I), SessionToken(I), Motors(N*f)
FMT_CLIENT_TICK_HDR = '<B I I'

# Server Tick Broadcast Header (41 Bytes):
# Opcode(B), ClientID(I), X(f), Y(f), Angle(f), Stomach(f), Health(f), Sun(f), Temp(f), NumFoods(I), NumBirds(I)
FMT_SERVER_TICK_HDR = '<B I 7f I I'
SZ_SERVER_TICK_HDR = struct.calcsize(FMT_SERVER_TICK_HDR)

# Egg Lay Payload Header:
# Opcode(B), ClientID(I), SessionToken(I), X(f), Y(f), DnaLength(H)
FMT_EGG_LAY_HDR = '<B I I 2f H'
SZ_EGG_LAY_HDR = struct.calcsize(FMT_EGG_LAY_HDR)

# Global State Header for Spectators:
# Opcode(B), NumActiveWorms(I), NumFoods(I), NumBirds(I), NumEggs(I), SunIntensity(f), SunX(f), SunY(f), AmbientTemp(f)
FMT_GLOBAL_STATE_HDR = '<B 4I 4f'
SZ_GLOBAL_STATE_HDR = struct.calcsize(FMT_GLOBAL_STATE_HDR)
