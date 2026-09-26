# Network Protocol Specifications & Byte Alignments (Port 5555)
# Single Source of Truth for Server, Client, and Spectator.
# All comments and markers strictly use Python # syntax throughout.
import struct

SERVER_IP = '127.0.0.1'
SERVER_PORT = 5555

# Protocol Opcodes
OP_HANDSHAKE    = 0
OP_TICK         = 1
OP_ACK          = 2
OP_ERROR        = 3
OP_DISCONNECT   = 4
OP_SPECTATOR    = 5
OP_GLOBAL_STATE = 6
OP_EGG_LAY      = 7
OP_EGG_HATCH    = 8
OP_ADOPT_EGG    = 9

# Dynamic Client Intent Header (12 Bytes):
# Opcode(B:1) + ClientID(I:4) + SessionToken(I:4) + IsAsleep(B:1) + SleepStage(B:1) + NumMotors(B:1)
# Followed by NumMotors floats (4 bytes each).
# Preserves individual actuator activations (e.g. OUT_L_1, OUT_R_1, OUT_BITE) without loss.
FMT_CLIENT_TICK_HDR = '<B 2I 2B B'
SZ_CLIENT_TICK_HDR = struct.calcsize(FMT_CLIENT_TICK_HDR)  # 12 Bytes

# Authoritative 59-Byte Server Tick Header:
# Opcode(B:1) + ClientID(I:4)
# + X(f:4) + Y(f:4) + Angle(f:4) + Stomach(f:4) + Health(f:4)
# + SunIntensity(f:4) + SunX(f:4) + SunY(f:4) + AmbientTemp(f:4)
# + TouchL(B:1) + TouchR(B:1) + PainL(B:1) + PainR(B:1) + BirdAttacking(B:1) + MealTriggered(B:1)
# + NumFoods(I:4) + NumBirds(I:4) + NumOtherWorms(I:4)
FMT_SERVER_TICK_HDR = '<B I 9f 6B 3I'
SZ_SERVER_TICK_HDR = struct.calcsize(FMT_SERVER_TICK_HDR)  # 59 Bytes

# Egg Laying Request Header:
# Opcode(B:1) + ClientID(I:4) + Token(I:4) + X(f:4) + Y(f:4) + DnaLen(H:2)
FMT_EGG_LAY_HDR = '<B I I 2f I'
SZ_EGG_LAY_HDR = struct.calcsize(FMT_EGG_LAY_HDR)  # 19 Bytes

# Egg Adoption Provisioning Header:
# Opcode(B:1) + ClientID(I:4) + Token(I:4) + X(f:4) + Y(f:4) + DnaLen(H:2)
FMT_ADOPT_EGG_HDR = '<B I I 2f I'
SZ_ADOPT_EGG_HDR = struct.calcsize(FMT_ADOPT_EGG_HDR)  # 19 Bytes

# Authoritative 33-Byte Global State Header for Spectators:
# Opcode(B:1) + NumWorms(I:4) + NumFoods(I:4) + NumBirds(I:4) + NumEggs(I:4)
# + SunIntensity(f:4) + SunX(f:4) + SunY(f:4) + AmbientTemp(f:4)
FMT_GLOBAL_STATE_HDR = '<B 4I 4f'
SZ_GLOBAL_STATE_HDR = struct.calcsize(FMT_GLOBAL_STATE_HDR)  # 33 Bytes
