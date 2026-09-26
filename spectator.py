# ALife God Mode: MMO Ecosystem & Egg Incubation LAN Spectator
# Single Source of Truth for Real-Time Ecosystem Observation.
# All comments and markers strictly use Python # syntax throughout.
import time
import socket
import struct
import pygame
import math
import sys

from systems.mmo_protocol import (
    SERVER_IP, SERVER_PORT,
    OP_SPECTATOR, OP_GLOBAL_STATE,
    FMT_GLOBAL_STATE_HDR, SZ_GLOBAL_STATE_HDR
)

def main():
    print("👁️ Booting God Mode LAN Spectator...")

    pygame.init()
    SCREEN_WIDTH = 1000
    SCREEN_HEIGHT = 800
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    pygame.display.set_caption("🌍 ALife God Mode: MMO Ecosystem & In-Situ Egg Registry")

    font = pygame.font.SysFont("Arial", 16, bold=True)
    hud_font = pygame.font.SysFont("Courier", 14)
    status_font = pygame.font.SysFont("Courier", 12)
    sleep_font = pygame.font.SysFont("Courier", 16, bold=True)

    # 1. Connect Non-Blocking UDP Socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setblocking(False)

    # Dispatch Initial Spectator Registration Handshake (OP_SPECTATOR = 5)
    sock.sendto(struct.pack('<B', OP_SPECTATOR), (SERVER_IP, SERVER_PORT))
    print(f"📡 Registered with MMO Server on UDP {SERVER_IP}:{SERVER_PORT}")

    clock = pygame.time.Clock()
    running = True
    show_hud = True
    last_ping_time = time.time()

    # World Telemetry State Buffers
    worms = []
    foods = []
    birds = []
    eggs = []
    sun_intensity = 1.0
    sun_x = 500.0
    sun_y = 400.0
    ambient_temp = 20.0

    while running:
        current_time = time.time()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_h:
                    show_hud = not show_hud

        # Periodically refresh spectator keepalive registration every 4 seconds
        if current_time - last_ping_time > 4.0:
            try:
                sock.sendto(struct.pack('<B', OP_SPECTATOR), (SERVER_IP, SERVER_PORT))
            except Exception:
                pass
            last_ping_time = current_time

        # Drain incoming UDP socket packets (always render the freshest world frame)
        try:
            while True:
                data, _ = sock.recvfrom(65535)
                if len(data) < 1:
                    continue

                opcode = struct.unpack('<B', data[:1])[0]

                if opcode == OP_GLOBAL_STATE:
                    # Check for exact 33-byte header (<B 4I 4f)
                    if len(data) >= SZ_GLOBAL_STATE_HDR:
                        (
                            _, num_worms, num_food, num_birds, num_eggs,
                            sun_intensity, sun_x, sun_y, ambient_temp
                        ) = struct.unpack(FMT_GLOBAL_STATE_HDR, data[:SZ_GLOBAL_STATE_HDR])

                        offset = SZ_GLOBAL_STATE_HDR

                        # 1. Unpack Worms: ID(I), X(f), Y(f), Angle(f), Stomach(f), Health(f), IsAsleep(B), SleepStage(B) -> 26 Bytes
                        worms = []
                        for _ in range(num_worms):
                            if offset + 26 <= len(data):
                                wid, wx, wy, wa, st, hp, is_asleep_b, sleep_stage_b = struct.unpack('<I 5f 2B', data[offset:offset+26])
                                worms.append((wid, wx, wy, wa, st, hp, bool(is_asleep_b), int(sleep_stage_b)))
                                offset += 26
                            elif offset + 24 <= len(data):
                                # Fallback compatibility for 24-byte worm entry
                                wid, wx, wy, wa, st, hp = struct.unpack('<I 5f', data[offset:offset+24])
                                worms.append((wid, wx, wy, wa, st, hp, False, 0))
                                offset += 24

                        # 2. Unpack Food: X(f), Y(f) -> 8 Bytes
                        foods = []
                        for _ in range(num_food):
                            if offset + 8 <= len(data):
                                fx, fy = struct.unpack('<2f', data[offset:offset+8])
                                foods.append((fx, fy))
                                offset += 8

                        # 3. Unpack Birds: X(f), Y(f), State(I) -> 12 Bytes
                        birds = []
                        for _ in range(num_birds):
                            if offset + 12 <= len(data):
                                bx, by, b_state = struct.unpack('<2f I', data[offset:offset+12])
                                birds.append((bx, by, b_state))
                                offset += 12

                        # 4. Unpack Incubating Eggs: ID(I), X(f), Y(f), Health(f), TimerRatio(f) -> 20 Bytes
                        eggs = []
                        for _ in range(num_eggs):
                            if offset + 20 <= len(data):
                                eid, ex, ey, ehp, eratio = struct.unpack('<I 4f', data[offset:offset+20])
                                eggs.append((eid, ex, ey, ehp, eratio))
                                offset += 20

        except BlockingIOError:
            pass
        except Exception as e:
            print(f"⚠️ Spectator Network Decode Error: {e}")

        screen.fill((20, 20, 25))

        # Diurnal night atmosphere overlay
        if sun_intensity < 1.0:
            darkness = int(220 * (1.0 - max(0.0, min(1.0, sun_intensity))))
            night_surface = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT))
            night_surface.set_alpha(darkness)
            night_surface.fill((0, 0, 22))
            screen.blit(night_surface, (0, 0))

        # Sun orbit indicator
        if sun_intensity > 0.05:
            sun_render_y = max(20, int(sun_y - 280))
            sun_render_x = max(20, min(SCREEN_WIDTH - 20, int(sun_x)))
            pygame.draw.circle(screen, (255, 255, 200), (sun_render_x, sun_render_y), 14)
            halo_radius = int(32 * sun_intensity)
            pygame.draw.circle(screen, (255, 200, 0), (sun_render_x, sun_render_y), halo_radius, 2)

        # Arena physical boundary (where worms suffer blunt trauma if rammed)
        arena_rect = pygame.Rect(10, 10, SCREEN_WIDTH - 20, SCREEN_HEIGHT - 20)
        pygame.draw.rect(screen, (70, 70, 90), arena_rect, 3, border_radius=10)

        # Draw Food Pellets
        for fx, fy in foods:
            pygame.draw.circle(screen, (100, 255, 100), (int(fx), int(fy)), 5)
            pygame.draw.circle(screen, (50, 160, 50), (int(fx), int(fy)), 6, 1)

        # Draw Incubating Eggs & Countdown Rings
        for eid, ex, ey, ehp, eratio in eggs:
            ix, iy = int(ex), int(ey)
            clamped_ratio = max(0.0, min(1.0, eratio))

            # Shell color transition: Ivory (newly laid) -> Glowing Gold (near maturation)
            shell_col = (
                int(180 + 75 * clamped_ratio),
                int(160 + 80 * clamped_ratio),
                120
            )
            pygame.draw.ellipse(screen, shell_col, (ix - 8, iy - 11, 16, 22))
            pygame.draw.ellipse(screen, (255, 255, 255), (ix - 8, iy - 11, 16, 22), 1)

            # Circular Incubation Progress Ring (Cyan arc)
            sweep_angle = clamped_ratio * 2.0 * math.pi
            if sweep_angle > 0.1:
                arc_rect = pygame.Rect(ix - 15, iy - 15, 30, 30)
                pygame.draw.arc(screen, (0, 255, 255), arc_rect, 0, sweep_angle, 2)

            # Egg Health Bar (decreases if attacked by birds)
            hp_ratio = max(0.0, min(1.0, ehp / 50.0))
            hp_w = max(1, int(18 * hp_ratio))
            pygame.draw.rect(screen, (255, 60, 60), (ix - 9, iy + 14, 18, 3))
            pygame.draw.rect(screen, (60, 255, 60), (ix - 9, iy + 14, hp_w, 3))

            lbl = status_font.render(f"Egg #{eid}", True, (200, 220, 255))
            screen.blit(lbl, (ix - 18, iy - 26))

        # Draw Worm Organisms
        for wid, wx, wy, wa, st, hp, is_asleep, sleep_stage in worms:
            ix, iy = int(wx), int(wy)

            # Body color: Cyan if asleep, normal blue-green if awake
            body_col = (100, 200, 255) if is_asleep else (100, 180, 255)
            pygame.draw.circle(screen, body_col, (ix, iy), 10)

            # Heading Antenna
            hx = ix + math.cos(wa) * 14
            hy = iy + math.sin(wa) * 14
            pygame.draw.circle(screen, (255, 255, 255), (int(hx), int(hy)), 4)
            pygame.draw.line(screen, (255, 255, 255), (ix, iy), (int(hx), int(hy)), 2)

            # Health Bar (Green/Red)
            hp_ratio = max(0.0, min(1.0, hp / 100.0))
            pygame.draw.rect(screen, (255, 50, 50), (ix - 20, iy - 26, 40, 4))
            pygame.draw.rect(screen, (50, 255, 100), (ix - 20, iy - 26, int(40 * hp_ratio), 4))

            # Stomach Energy Bar (Gold/Blue)
            st_ratio = max(0.0, min(1.0, st / 2000.0))
            pygame.draw.rect(screen, (50, 50, 50), (ix - 20, iy - 20, 40, 4))
            pygame.draw.rect(screen, (255, 220, 50), (ix - 20, iy - 20, int(40 * st_ratio), 4))

            label = font.render(f"Worm #{wid}", True, (255, 255, 255))
            screen.blit(label, (ix - 26, iy - 45))

            # Render Sleep State ("Zzz..." for NREM, "Dreaming" for REM, matching headed.py)
            if is_asleep:
                sleep_txt = "Dreaming" if sleep_stage == 2 else "Zzz..."
                sleep_col = (200, 200, 255) if sleep_stage == 2 else (150, 150, 255)
                screen.blit(sleep_font.render(sleep_txt, True, sleep_col), (ix + 16, iy - 22))

        # Draw Avian Predators (Birds)
        for bx, by, b_state in birds:
            ibx, iby = int(bx), int(by)
            # AI State: 0=Wander(Green), 1=Pause(Yellow), 2=Dive/Hunt(Red), 3=Flee(Blue)
            color = (80, 220, 80)
            if b_state == 1:
                color = (240, 220, 50)
            elif b_state == 2:
                color = (255, 60, 60)
            elif b_state == 3:
                color = (180, 80, 255)

            pygame.draw.polygon(screen, color, [
                (ibx, iby - 12),
                (ibx - 10, iby + 10),
                (ibx + 10, iby + 10)
            ])

        # Draw Top-Left Ecosystem HUD
        if show_hud:
            hud_bg = pygame.Rect(18, 18, 340, 115)
            pygame.draw.rect(screen, (12, 12, 18), hud_bg, border_radius=8)
            pygame.draw.rect(screen, (80, 80, 110), hud_bg, width=2, border_radius=8)

            fps = int(clock.get_fps())
            screen.blit(font.render("🌍 ALife God Mode Spectator", True, (0, 255, 255)), (28, 24))
            screen.blit(hud_font.render(f"Sun: {sun_intensity*100:4.1f}% | Temp: {ambient_temp:4.1f}°C | FPS: {fps}", True, (255, 255, 255)), (28, 48))
            screen.blit(hud_font.render(f"Active Worms    : {len(worms)}", True, (100, 180, 255)), (28, 68))
            screen.blit(hud_font.render(f"Incubating Eggs : {len(eggs)}", True, (255, 220, 80)), (28, 88))
            screen.blit(hud_font.render(f"Active Foods    : {len(foods)} | Predators: {len(birds)}", True, (100, 255, 100)), (28, 108))

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()
