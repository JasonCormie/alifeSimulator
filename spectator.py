# spectator.py
# ALife God Mode: MMO Ecosystem, Priority 4 Ecology, Oestrous Cycle & Sexual Lineage Spectator.
# All comments strictly use Python # syntax throughout.
import argparse
import math
import socket
import struct
import sys
import time
import pygame

from systems.mmo_protocol import (
    SERVER_IP, SERVER_PORT,
    OP_SPECTATOR, OP_GLOBAL_STATE,
    CFLAG_ASLEEP, CFLAG_FROZEN, CFLAG_RECEPTIVE,
    OESTRUS_PROESTRUS, OESTRUS_OESTRUS,
    FMT_GLOBAL_STATE_HDR, SZ_GLOBAL_STATE_HDR,
    FMT_SPEC_WORM, SZ_SPEC_WORM,
    FMT_TICK_FOOD, SZ_TICK_FOOD,
    FMT_TICK_BIRD, SZ_TICK_BIRD,
    FMT_SPEC_EGG, SZ_SPEC_EGG,
    FMT_SPEC_OBJ, SZ_SPEC_OBJ,
    FMT_SPEC_ARC, SZ_SPEC_ARC,
    OBJ_THERMAL, OBJ_ROCK, OBJ_PATCH, OBJ_BURROW, OBJ_PEBBLE,
)


def parse_global_state(data: bytes):
    """Decodes an OP_GLOBAL_STATE UDP datagram into a structured world state dict."""
    if len(data) < SZ_GLOBAL_STATE_HDR or data[0] != OP_GLOBAL_STATE:
        return None
    (
        _, num_worms, num_foods, num_birds, num_eggs, num_objs, num_arcs,
        sun_intensity, sun_x, sun_y, ambient_temp, wind_x, wind_y
    ) = struct.unpack(FMT_GLOBAL_STATE_HDR, data[:SZ_GLOBAL_STATE_HDR])

    off = SZ_GLOBAL_STATE_HDR
    worms = []
    for _ in range(num_worms):
        if off + SZ_SPEC_WORM <= len(data):
            worms.append(struct.unpack(FMT_SPEC_WORM, data[off:off + SZ_SPEC_WORM]))
            off += SZ_SPEC_WORM
    foods = []
    for _ in range(num_foods):
        if off + SZ_TICK_FOOD <= len(data):
            foods.append(struct.unpack(FMT_TICK_FOOD, data[off:off + SZ_TICK_FOOD]))
            off += SZ_TICK_FOOD
    birds = []
    for _ in range(num_birds):
        if off + SZ_TICK_BIRD <= len(data):
            birds.append(struct.unpack(FMT_TICK_BIRD, data[off:off + SZ_TICK_BIRD]))
            off += SZ_TICK_BIRD
    eggs = []
    for _ in range(num_eggs):
        if off + SZ_SPEC_EGG <= len(data):
            eggs.append(struct.unpack(FMT_SPEC_EGG, data[off:off + SZ_SPEC_EGG]))
            off += SZ_SPEC_EGG
    objs = []
    for _ in range(num_objs):
        if off + SZ_SPEC_OBJ <= len(data):
            objs.append(struct.unpack(FMT_SPEC_OBJ, data[off:off + SZ_SPEC_OBJ]))
            off += SZ_SPEC_OBJ
    arcs = []
    for _ in range(num_arcs):
        if off + SZ_SPEC_ARC <= len(data):
            arcs.append(struct.unpack(FMT_SPEC_ARC, data[off:off + SZ_SPEC_ARC]))
            off += SZ_SPEC_ARC

    return {
        'worms': worms,
        'foods': foods,
        'birds': birds,
        'eggs': eggs,
        'objs': objs,
        'arcs': arcs,
        'sun_intensity': float(sun_intensity),
        'sun_x': float(sun_x),
        'sun_y': float(sun_y),
        'ambient_temp': float(ambient_temp),
        'wind_x': float(wind_x),
        'wind_y': float(wind_y),
    }


def render_spectator_frame(screen: pygame.Surface, state: dict, fonts: dict, show_hud: bool = True, fps: int = 60):
    """Renders one complete ecosystem frame (importable for offscreen dummy-SDL tests)."""
    w, h = screen.get_size()
    screen.fill((20, 20, 25))

    sun_intensity = state['sun_intensity']
    sun_x = state['sun_x']
    sun_y = state['sun_y']
    ambient_temp = state['ambient_temp']
    wind_x = state['wind_x']
    wind_y = state['wind_y']
    objs = state['objs']
    foods = state['foods']
    birds = state['birds']
    eggs = state['eggs']
    worms = state['worms']
    arcs = state['arcs']

    font = fonts['font']
    hud_font = fonts['hud']
    status_font = fonts['status']
    sleep_font = fonts['sleep']

    # 1. Thermal microclimate zones (non-overlapping translucent rings)
    overlay = pygame.Surface((w, h), pygame.SRCALPHA)
    for ot, ox, oy, orad, odel, _ohold in objs:
        ix, iy, ir = int(ox), int(oy), max(4, int(orad))
        if ot == OBJ_THERMAL:
            if odel >= 17.0:
                pygame.draw.circle(overlay, (255, 110, 40, 48), (ix, iy), ir)
                pygame.draw.circle(overlay, (255, 140, 60, 120), (ix, iy), ir, 2)
            elif odel > 0.0:
                pygame.draw.circle(overlay, (240, 170, 50, 36), (ix, iy), ir)
                pygame.draw.circle(overlay, (240, 190, 80, 100), (ix, iy), ir, 1)
            else:
                pygame.draw.circle(overlay, (70, 165, 255, 42), (ix, iy), ir)
                pygame.draw.circle(overlay, (110, 200, 255, 115), (ix, iy), ir, 2)
        elif ot == OBJ_PATCH:
            pygame.draw.circle(overlay, (60, 130, 60, 26), (ix, iy), ir)
            pygame.draw.circle(overlay, (90, 180, 90, 75), (ix, iy), ir, 1)
    screen.blit(overlay, (0, 0))

    # 2. Safe subterranean burrows
    for ot, ox, oy, orad, _odel, _ohold in objs:
        if ot == OBJ_BURROW:
            ix, iy, ir = int(ox), int(oy), max(6, int(orad))
            pygame.draw.circle(screen, (52, 38, 28), (ix, iy), ir)
            pygame.draw.circle(screen, (118, 86, 56), (ix, iy), ir, 2)

    # 3. Solid rock boulders + directional solar shadow wakes
    for ot, ox, oy, orad, _odel, _ohold in objs:
        if ot == OBJ_ROCK:
            ix, iy, ir = int(ox), int(oy), max(5, int(orad))
            if sun_intensity > 0.15:
                dx_s = ox - sun_x
                dy_s = oy - sun_y
                mag = max(1e-4, math.hypot(dx_s, dy_s))
                ux, uy = dx_s / mag, dy_s / mag
                sh_len = ir * 2.2 * sun_intensity
                sx1 = int(ox + ux * sh_len)
                sy1 = int(oy + uy * sh_len)
                pygame.draw.line(screen, (12, 12, 22), (ix, iy), (sx1, sy1), max(6, int(ir * 1.4)))
            pygame.draw.circle(screen, (110, 110, 122), (ix, iy), ir)
            pygame.draw.circle(screen, (150, 150, 165), (ix - max(1, ir // 4), iy - max(1, ir // 4)), max(2, ir // 3))

    # 4. Free stone pebbles (carried pebbles render attached to jaws below)
    for ot, ox, oy, orad, _odel, ohold in objs:
        if ot == OBJ_PEBBLE:
            ix, iy = int(ox), int(oy)
            col = (210, 210, 225) if ohold >= 0 else (165, 165, 180)
            pygame.draw.circle(screen, col, (ix, iy), max(4, int(orad)))
            pygame.draw.circle(screen, (235, 235, 245), (ix, iy), max(4, int(orad)), 1)

    # 5. Diurnal night overlay & Sun indicator
    if sun_intensity < 1.0:
        darkness = int(190 * (1.0 - max(0.0, min(1.0, sun_intensity))))
        night_surface = pygame.Surface((w, h))
        night_surface.set_alpha(darkness)
        night_surface.fill((0, 0, 22))
        screen.blit(night_surface, (0, 0))
    if sun_intensity > 0.05:
        sun_render_y = max(20, int(sun_y - 280))
        sun_render_x = max(20, min(w - 20, int(sun_x)))
        pygame.draw.circle(screen, (255, 255, 200), (sun_render_x, sun_render_y), 14)
        pygame.draw.circle(screen, (255, 200, 0), (sun_render_x, sun_render_y), max(16, int(32 * sun_intensity)), 2)

    # Arena boundary wall
    pygame.draw.rect(screen, (70, 70, 90), pygame.Rect(10, 10, w - 20, h - 20), 3, border_radius=10)

    # 6. Foods: nutritious berries (green), toxic mimics (violet-green), hard-shelled nuts (brown)
    for fx, fy, kind_b, _morph_b in foods:
        if kind_b == 255:
            continue
        ix, iy = int(fx), int(fy)
        if kind_b == 1:
            pygame.draw.circle(screen, (165, 100, 220), (ix, iy), 5)
            pygame.draw.circle(screen, (100, 200, 110), (ix, iy), 6, 1)
        elif kind_b == 2:
            pygame.draw.circle(screen, (145, 98, 52), (ix, iy), 6)
            pygame.draw.circle(screen, (205, 160, 100), (ix, iy), 6, 1)
        else:
            pygame.draw.circle(screen, (100, 255, 100), (ix, iy), 5)
            pygame.draw.circle(screen, (50, 160, 50), (ix, iy), 6, 1)

    # 7. Courtship fertilization arcs
    for ax1, ay1, ax2, ay2 in arcs:
        pygame.draw.line(screen, (255, 110, 210), (int(ax1), int(ay1)), (int(ax2), int(ay2)), 3)
        mx, my = int(0.5 * (ax1 + ax2)), int(0.5 * (ay1 + ay2))
        pygame.draw.circle(screen, (255, 220, 100), (mx, my), 5)

    # 8. Incubating Eggs (bi-parental sexual [1x2] vs clonal [1])
    sexual_eggs = 0
    clonal_eggs = 0
    for eid, parent_id, sire_id, is_sex_b, ex, ey, ehp, eratio in eggs:
        ix, iy = int(ex), int(ey)
        clamped = max(0.0, min(1.0, eratio))
        is_sex = bool(is_sex_b)
        if is_sex:
            sexual_eggs += 1
            shell_col = (int(220 + 35 * clamped), int(150 + 75 * clamped), int(195 - 50 * clamped))
            arc_col = (255, 100, 210)
            tag = f"Egg #{eid} [{parent_id}x{sire_id}]"
        else:
            clonal_eggs += 1
            shell_col = (int(180 + 75 * clamped), int(160 + 80 * clamped), 120)
            arc_col = (0, 255, 255)
            tag = f"Egg #{eid} [{parent_id}]"
        pygame.draw.ellipse(screen, shell_col, (ix - 8, iy - 11, 16, 22))
        pygame.draw.ellipse(screen, (255, 255, 255), (ix - 8, iy - 11, 16, 22), 1)
        sweep = clamped * 2.0 * math.pi
        if sweep > 0.1:
            pygame.draw.arc(screen, arc_col, pygame.Rect(ix - 15, iy - 15, 30, 30), 0, sweep, 2)
        hp_ratio = max(0.0, min(1.0, ehp / 50.0))
        pygame.draw.rect(screen, (255, 60, 60), (ix - 9, iy + 14, 18, 3))
        pygame.draw.rect(screen, (60, 255, 60), (ix - 9, iy + 14, max(1, int(18 * hp_ratio)), 3))
        screen.blit(status_font.render(tag, True, (240, 220, 255) if is_sex else (200, 220, 255)), (ix - 30, iy - 26))

    # 9. Organisms (oestrous heat halo, freeze outline, sleep indicator)
    oestrus_count = 0
    for wid, wx, wy, wa, st, max_st, hp, cflags, sleep_stage, oes_stage, in_burrow_b, _peb in worms:
        ix, iy = int(wx), int(wy)
        is_asleep = bool(cflags & CFLAG_ASLEEP)
        is_frozen = bool(cflags & CFLAG_FROZEN)
        if oes_stage == OESTRUS_OESTRUS:
            oestrus_count += 1
            pygame.draw.circle(screen, (255, 95, 195), (ix, iy), 16, 2)
        elif oes_stage == OESTRUS_PROESTRUS:
            pygame.draw.circle(screen, (255, 195, 80), (ix, iy), 15, 1)
        if is_frozen:
            pygame.draw.circle(screen, (120, 225, 255), (ix, iy), 13, 2)

        body_col = (100, 200, 255) if is_asleep else (90, 175, 255)
        if in_burrow_b:
            body_col = (130, 165, 200)
        pygame.draw.circle(screen, body_col, (ix, iy), 10)
        hx = int(ix + math.cos(wa) * 14)
        hy = int(iy + math.sin(wa) * 14)
        pygame.draw.circle(screen, (255, 255, 255), (hx, hy), 4)
        pygame.draw.line(screen, (255, 255, 255), (ix, iy), (hx, hy), 2)

        hp_ratio = max(0.0, min(1.0, hp / 100.0))
        st_ratio = max(0.0, min(1.0, st / max(1.0, max_st)))
        pygame.draw.rect(screen, (255, 50, 50), (ix - 20, iy - 26, 40, 4))
        pygame.draw.rect(screen, (50, 255, 100), (ix - 20, iy - 26, int(40 * hp_ratio), 4))
        pygame.draw.rect(screen, (50, 50, 50), (ix - 20, iy - 20, 40, 4))
        pygame.draw.rect(screen, (255, 220, 50), (ix - 20, iy - 20, int(40 * st_ratio), 4))

        screen.blit(font.render(f"Worm #{wid}", True, (255, 255, 255)), (ix - 28, iy - 45))
        if is_asleep:
            txt = "Dreaming" if sleep_stage == 2 else "Zzz..."
            col = (200, 200, 255) if sleep_stage == 2 else (150, 150, 255)
            screen.blit(sleep_font.render(txt, True, col), (ix + 16, iy - 22))

    # 10. Avian Predators
    for bx, by, b_state in birds:
        ibx, iby = int(bx), int(by)
        col = (80, 220, 80)
        if b_state == 1: col = (240, 220, 50)
        elif b_state == 2: col = (255, 60, 60)
        elif b_state == 3: col = (180, 80, 255)
        pygame.draw.polygon(screen, col, [(ibx, iby - 12), (ibx - 10, iby + 10), (ibx + 10, iby + 10)])

    # 11. Top-Left HUD
    if show_hud:
        hud_bg = pygame.Rect(18, 18, 390, 134)
        pygame.draw.rect(screen, (12, 12, 18), hud_bg, border_radius=8)
        pygame.draw.rect(screen, (80, 80, 110), hud_bg, width=2, border_radius=8)
        wind_mag = math.hypot(wind_x, wind_y)
        active_foods = sum(1 for f in foods if f[2] != 255)
        screen.blit(font.render("ALife God Mode Spectator (v12 MMO)", True, (0, 255, 255)), (28, 24))
        screen.blit(hud_font.render(f"Sun: {sun_intensity*100:4.1f}% | Temp: {ambient_temp:4.1f}C | Wind: {wind_mag:.2f}", True, (255, 255, 255)), (28, 48))
        screen.blit(hud_font.render(f"Active Worms: {len(worms)} (Oestrus: {oestrus_count}) | FPS: {fps}", True, (120, 200, 255)), (28, 68))
        screen.blit(hud_font.render(f"Eggs: {len(eggs)} (Sexual: {sexual_eggs} | Clonal: {clonal_eggs})", True, (255, 160, 220)), (28, 88))
        screen.blit(hud_font.render(f"Foods: {active_foods} | Predators: {len(birds)} | Objects: {len(objs)}", True, (110, 255, 120)), (28, 108))
        screen.blit(status_font.render("Rings: Amber=Hot Blue=Cool | Magenta=Oestrus | [MxS]=Sexual", True, (190, 190, 210)), (28, 130))


def main():
    parser = argparse.ArgumentParser(description="ALife God Mode MMO Spectator")
    parser.add_argument('--server', type=str, default=SERVER_IP)
    parser.add_argument('--port', type=int, default=SERVER_PORT)
    args = parser.parse_args()

    pygame.init()
    screen = pygame.display.set_mode((1000, 800))
    pygame.display.set_caption("ALife God Mode: v12 MMO Ecosystem & Sexual Lineage Registry")
    fonts = {
        'font': pygame.font.SysFont("Arial", 16, bold=True),
        'hud': pygame.font.SysFont("Courier", 13),
        'status': pygame.font.SysFont("Courier", 11),
        'sleep': pygame.font.SysFont("Courier", 15, bold=True),
    }

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setblocking(False)
    sock.sendto(struct.pack('<B', OP_SPECTATOR), (args.server, args.port))

    state = {
        'worms': [], 'foods': [], 'birds': [], 'eggs': [], 'objs': [], 'arcs': [],
        'sun_intensity': 1.0, 'sun_x': 500.0, 'sun_y': 400.0, 'ambient_temp': 20.0,
        'wind_x': 0.0, 'wind_y': 0.0,
    }
    clock = pygame.time.Clock()
    running = True
    show_hud = True
    last_ping = time.time()

    while running:
        now = time.time()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_h:
                    show_hud = not show_hud

        if now - last_ping > 4.0:
            try:
                sock.sendto(struct.pack('<B', OP_SPECTATOR), (args.server, args.port))
            except OSError:
                pass
            last_ping = now

        try:
            while True:
                data, _ = sock.recvfrom(65535)
                parsed = parse_global_state(data)
                if parsed is not None:
                    state = parsed
        except BlockingIOError:
            pass

        render_spectator_frame(screen, state, fonts, show_hud=show_hud, fps=int(clock.get_fps()))
        pygame.display.flip()
        clock.tick(60)

    sock.close()
    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
