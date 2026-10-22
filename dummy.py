### dummy_isometric_brain.py
### Standalone 2.5D Isometric "Motherboard + PCI Daughterboard" Visualizer Mockup
### Matches runners/headed.py palette, HUD vitals, Ca2+ borders, and telemetry pods.

import os
import sys
import math
import random

# Automatically fallback to headless dummy driver if no X11/Wayland display is attached
HEADLESS_EXPORT_ONLY = False
if "DISPLAY" not in os.environ and "WAYLAND_DISPLAY" not in os.environ and sys.platform != "win32" and sys.platform != "darwin":
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    HEADLESS_EXPORT_ONLY = True

import pygame

SCREEN_W, SCREEN_H = 1200, 920
GRID_N = 16  # 16x16 Compacted Motherboard & 16-wide Daughterboards


def iso_project(mb_x, mb_y, card_z, cx, cy, scale_xy, scale_z, rot_step):
    """Projects (mb_x, mb_y, card_z) with 90-degree discrete rotation onto 2D screen pixels."""
    # Center coordinates around (7.5, 7.5) for clean 90-degree orbital rotation
    rx, ry = mb_x - 7.5, mb_y - 7.5
    for _ in range(rot_step % 4):
        rx, ry = -ry, rx
    rx += 7.5
    ry += 7.5

    u = cx + (rx - ry) * math.cos(math.radians(30)) * scale_xy
    v = cy + (rx + ry) * math.sin(math.radians(30)) * scale_xy - (card_z * scale_z)
    depth = rx + ry + (card_z * 0.15)
    return int(u), int(v), depth


def draw_iso_arrow(surface, color, start_pos, end_pos, thickness=2):
    """Matches draw_directional_synapse from runners/headed.py."""
    x1, y1 = start_pos
    x2, y2 = end_pos
    dx, dy = x2 - x1, y2 - y1
    dist = math.hypot(dx, dy)
    if dist < 12:
        return
    angle = math.atan2(dy, dx)
    ex = x2 - 6 * math.cos(angle)
    ey = y2 - 6 * math.sin(angle)
    pygame.draw.line(surface, color, (x1, y1), (ex, ey), thickness)
    a_len = 7
    a_ang = math.pi / 6
    p1 = (ex - a_len * math.cos(angle - a_ang), ey - a_len * math.sin(angle - a_ang))
    p2 = (ex - a_len * math.cos(angle + a_ang), ey - a_len * math.sin(angle + a_ang))
    pygame.draw.polygon(surface, color, [(ex, ey), p1, p2])


def main():
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
    pygame.display.set_caption("Neuro-Glial V22.0: 2.5D Isometric Motherboard + PCI Daughterboard Mockup")
    clock = pygame.time.Clock()

    font_lg = pygame.font.SysFont("Arial", 22, bold=True)
    font_md = pygame.font.SysFont("Arial", 16, bold=True)
    font_mono = pygame.font.SysFont("monospace", 12, bold=True)
    font_sm = pygame.font.SysFont("monospace", 10, bold=True)

    # Interactive Toggle States
    show_vis_l = True   # [1] Left Retino-Tectal-Visual Card (West Edge X=0)
    show_vis_r = False  # [2] Right Retino-Tectal-Visual Card (East Edge X=15) -> Starts OFF to show Ghost Slot!
    show_cog_dg = True  # [3] Rostral Hippocampal DG Card (North Edge Y=0)
    rot_step = 0        # [Q]/[E] 90-degree orbital rotation index

    # 5 Motherboard Functional Zones (16x16 = 256 Base Nodes)
    mb_domains = [
        {"name": "ROSTRAL: OPN & AMYGDALA", "x0": 1, "y0": 1, "x1": 14, "y1": 3, "col": (48, 22, 36), "border": (180, 70, 120)},
        {"name": "dSC_LATERAL_PREY_L (Pitx2+)", "x0": 1, "y0": 4, "x1": 5, "y1": 10, "col": (20, 42, 48), "border": (60, 190, 220)},
        {"name": "dSC_MEDIAL_DEFENSE (Looming)", "x0": 6, "y0": 4, "x1": 9, "y1": 10, "col": (45, 30, 65), "border": (165, 95, 245)},
        {"name": "dSC_LATERAL_PREY_R & ZI_GATE", "x0": 10, "y0": 4, "x1": 14, "y1": 10, "col": (20, 42, 48), "border": (60, 190, 220)},
        {"name": "CAUDAL: SOMA / SPINAL / OUT_*", "x0": 1, "y0": 11, "x1": 14, "y1": 15, "col": (42, 42, 18), "border": (210, 190, 60)},
    ]

    frame = 0
    saved_snapshot = False
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_1:
                    show_vis_l = not show_vis_l
                elif event.key == pygame.K_2:
                    show_vis_r = not show_vis_r
                elif event.key == pygame.K_3:
                    show_cog_dg = not show_cog_dg
                elif event.key == pygame.K_0:
                    if show_vis_l or show_vis_r or show_cog_dg:
                        show_vis_l = show_vis_r = show_cog_dg = False
                    else:
                        show_vis_l = show_vis_r = show_cog_dg = True
                elif event.key == pygame.K_q:
                    rot_step = (rot_step - 1) % 4
                elif event.key == pygame.K_e:
                    rot_step = (rot_step + 1) % 4

        screen.fill((14, 18, 25))
        cx, cy = SCREEN_W // 2, 540
        scale_xy = 25.0
        scale_z = 16.5

        # =====================================================================
        # 1. TOP HUD BAR (Exact match to runners/headed.py Vitals & Labels)
        # =====================================================================
        hud_rect = pygame.Rect(14, 12, SCREEN_W - 28, 108)
        pygame.draw.rect(screen, (20, 26, 36), hud_rect, border_radius=8)
        pygame.draw.rect(screen, (50, 65, 90), hud_rect, width=1, border_radius=8)

        screen.blit(font_lg.render("🧬 TIER: 4  |  2.5D ISOMETRIC PCI BRAIN ARCHITECT", True, (0, 255, 255)), (28, 20))
        screen.blit(font_md.render("Gen: 142 | Life: 1840f | Best: 6420f | EPOCH: PHASE 4: THE PREY", True, (220, 235, 255)), (28, 50))

        hotkey_str = (
            f"[1] CARD_VIS_L: {'ON ' if show_vis_l else 'OFF'}   "
            f"[2] CARD_VIS_R: {'ON ' if show_vis_r else 'OFF (Ghost Slot)'}   "
            f"[3] CARD_COG_DG: {'ON ' if show_cog_dg else 'OFF'}   "
            f"[0] Toggle All   [Q/E] Orbit ({rot_step * 90}°)"
        )
        screen.blit(font_mono.render(hotkey_str, True, (255, 220, 90)), (28, 82))

        # 4 Vitals Bars on Top-Right (Sleep Pressure, Stomach, Health, Vesicles)
        bars = [
            ("SLEEP PRESSURE: 34%", 0.34, (100, 200, 255), SCREEN_W - 410, 22),
            ("STOMACH: 82.5%", 0.825, (100, 255, 100), SCREEN_W - 205, 22),
            ("HEALTH: 96.0%", 0.96, (50, 255, 100), SCREEN_W - 410, 66),
            ("VESICLES: 78%", 0.78, (0, 255, 255), SCREEN_W - 205, 66),
        ]
        for label, pct, col, bx, by in bars:
            pygame.draw.rect(screen, (45, 48, 58), (bx, by, 180, 16), border_radius=4)
            pygame.draw.rect(screen, col, (bx, by, int(180 * pct), 16), border_radius=4)
            pygame.draw.rect(screen, (190, 200, 215), (bx, by, 180, 16), 1, border_radius=4)
            screen.blit(font_sm.render(label, True, (235, 240, 255)), (bx + 4, by + 19))

        # =====================================================================
        # 2. RENDER 16x16 MOTHERBOARD BASE PLANE (Z = 0)
        # =====================================================================
        mb_corners = [
            iso_project(-0.6, -0.6, 0, cx, cy, scale_xy, scale_z, rot_step)[:2],
            iso_project(15.6, -0.6, 0, cx, cy, scale_xy, scale_z, rot_step)[:2],
            iso_project(15.6, 15.6, 0, cx, cy, scale_xy, scale_z, rot_step)[:2],
            iso_project(-0.6, 15.6, 0, cx, cy, scale_xy, scale_z, rot_step)[:2],
        ]
        pygame.draw.polygon(screen, (22, 28, 38), mb_corners)
        pygame.draw.polygon(screen, (80, 105, 140), mb_corners, width=2)

        # Draw Astrocyte Domain Backdrops on Motherboard
        for dom in mb_domains:
            d_pts = [
                iso_project(dom["x0"] - 0.35, dom["y0"] - 0.35, 0, cx, cy, scale_xy, scale_z, rot_step)[:2],
                iso_project(dom["x1"] + 0.35, dom["y0"] - 0.35, 0, cx, cy, scale_xy, scale_z, rot_step)[:2],
                iso_project(dom["x1"] + 0.35, dom["y1"] + 0.35, 0, cx, cy, scale_xy, scale_z, rot_step)[:2],
                iso_project(dom["x0"] - 0.35, dom["y1"] + 0.35, 0, cx, cy, scale_xy, scale_z, rot_step)[:2],
            ]
            pygame.draw.polygon(screen, dom["col"], d_pts)
            pygame.draw.polygon(screen, dom["border"], d_pts, width=1)

        # Draw Syncytium Gap-Junction Bridges between Motherboard Domains
        gap_pairs = [((3, 7), (7, 7), True), ((8, 7), (12, 7), True), ((7, 3), (7, 5), False), ((7, 9), (7, 12), True)]
        for (x1, y1), (x2, y2), is_open in gap_pairs:
            p1 = iso_project(x1, y1, 0, cx, cy, scale_xy, scale_z, rot_step)[:2]
            p2 = iso_project(x2, y2, 0, cx, cy, scale_xy, scale_z, rot_step)[:2]
            g_col = (100, 200, 255) if is_open else (255, 60, 60)
            pygame.draw.line(screen, g_col, p1, p2, 4 if is_open else 2)

        # Draw 16x16 Motherboard Nodes & PCI Edge Connector Pins
        rng = random.Random(42 + (frame // 6))
        for mx in range(GRID_N):
            for my in range(GRID_N):
                u, v, _ = iso_project(mx, my, 0, cx, cy, scale_xy, scale_z, rot_step)
                is_west_pin = (mx == 0)
                is_east_pin = (mx == 15)
                is_north_pin = (my == 0)

                if is_west_pin or is_east_pin or is_north_pin:
                    # PCI Edge Connector Pin (Gold/Cyan LED pad)
                    pulse = (math.sin(frame * 0.15 + mx + my) + 1.0) * 0.5
                    pin_col = (255, 215, 60) if pulse < 0.65 else (0, 255, 255)
                    pygame.draw.rect(screen, pin_col, (u - 4, v - 4, 8, 8), border_radius=2)
                    pygame.draw.rect(screen, (255, 255, 255), (u - 4, v - 4, 8, 8), width=1, border_radius=2)
                else:
                    # Standard Motherboard Neuron (dSC, OPN, Amygdala, Spinal, Motor)
                    wave = math.sin(frame * 0.12 - mx * 0.4 + my * 0.3)
                    is_firing = wave > 0.72
                    ca_level = max(0.0, (wave + 0.5) * 0.7)

                    fill = (220, 255, 220) if is_firing else ((180, 95, 95) if my >= 13 else (32, 42, 56))
                    pygame.draw.circle(screen, fill, (u, v), 4)
                    if ca_level > 0.25:
                        c_b = int(min(1.0, ca_level) * 255)
                        pygame.draw.circle(screen, (0, int(c_b * 0.85), c_b), (u, v), 5, width=1)

        # Draw Sample Synaptic Highways on Motherboard (Crossed Predorsal Bundle & Uncrossed Escape)
        synapses = [
            # Left sSC Pin -> dSC Lateral Prey L -> Crossed Predorsal Bundle -> OUT_R / OUT_BITE
            ((0, 6, 0), (3, 6, 0), (100, 255, 100), 2),
            ((3, 6, 0), (11, 14, 0), (255, 255, 255), 3),
            # Left sSC Looming Pin -> dSC Medial Defense -> Uncrossed Ipsilateral Flight -> OUT_L
            ((0, 11, 0), (7, 7, 0), (100, 255, 100), 2),
            ((7, 7, 0), (4, 14, 0), (255, 255, 255), 3),
            # Inhibitory Corollary Discharge (dSC Premotor -> East/West Visual PCI Slots)
            ((3, 6, 0), (0, 4, 0), (255, 100, 100), 2),
            ((12, 6, 0), (15, 4, 0), (255, 100, 100), 2),
            # Rostral Fixation OPN inhibiting Caudal Premotor Turning
            ((7, 2, 0), (3, 6, 0), (255, 100, 100), 2),
            ((8, 2, 0), (12, 6, 0), (255, 100, 100), 2),
        ]
        for (x1, y1, z1), (x2, y2, z2), s_col, thick in synapses:
            p1 = iso_project(x1, y1, z1, cx, cy, scale_xy, scale_z, rot_step)[:2]
            p2 = iso_project(x2, y2, z2, cx, cy, scale_xy, scale_z, rot_step)[:2]
            draw_iso_arrow(screen, s_col, p1, p2, thick)

        # Draw 4-Bar Chemical Telemetry Pods (DA, 5-HT, NE, ACh) on Motherboard Domains
        chem_colors = [(255, 50, 255), (255, 255, 50), (50, 255, 255), (50, 255, 50)]
        for dom_cx, dom_cy, levels in [(3.0, 7.0, [0.85, 0.4, 0.3, 0.9]), (7.5, 7.0, [0.3, 0.2, 0.95, 0.7]), (12.0, 7.0, [0.75, 0.5, 0.25, 0.8])]:
            pu, pv, _ = iso_project(dom_cx, dom_cy, 0.2, cx, cy, scale_xy, scale_z, rot_step)
            pygame.draw.rect(screen, (10, 12, 18), (pu - 10, pv - 14, 21, 16))
            pygame.draw.rect(screen, (120, 130, 150), (pu - 10, pv - 14, 21, 16), 1)
            for idx, lvl in enumerate(levels):
                bh = int(lvl * 12)
                pygame.draw.rect(screen, chem_colors[idx], (pu - 8 + idx * 4, pv - 1 - bh, 3, bh))

        # Motherboard Zone Labels
        for dom in mb_domains:
            lu, lv, _ = iso_project((dom["x0"] + dom["x1"]) / 2.0, (dom["y0"] + dom["y1"]) / 2.0, 0, cx, cy, scale_xy, scale_z, rot_step)
            lbl_s = font_sm.render(dom["name"], True, (210, 225, 245))
            screen.blit(lbl_s, (lu - lbl_s.get_width() // 2, lv + 8))

        # =====================================================================
        # 3. COLLECT & DEPTH-SORT VERTICAL PCI DAUGHTERBOARDS
        # =====================================================================
        cards_to_render = []

        if show_vis_l:
            # West Edge (X = 0, Y = 0..15, Z = 1..16)
            _, _, d_val = iso_project(0, 7.5, 8, cx, cy, scale_xy, scale_z, rot_step)
            cards_to_render.append(("VIS_L", d_val))

        if show_vis_r:
            # East Edge (X = 15, Y = 0..15, Z = 1..16)
            _, _, d_val = iso_project(15, 7.5, 8, cx, cy, scale_xy, scale_z, rot_step)
            cards_to_render.append(("VIS_R", d_val))

        if show_cog_dg:
            # North Edge (X = 0..15, Y = 0, Z = 1..14)
            _, _, d_val = iso_project(7.5, 0, 7, cx, cy, scale_xy, scale_z, rot_step)
            cards_to_render.append(("COG_DG", d_val))

        # Painter's Algorithm: sort cards from furthest back (lowest depth) to closest front
        cards_to_render.sort(key=lambda item: item[1])

        for card_id, _ in cards_to_render:
            if card_id in ("VIS_L", "VIS_R"):
                fixed_x = 0 if card_id == "VIS_L" else 15
                title = "[1] CARD_VIS_L (Retina -> SAC -> V1 -> sSC_L)" if card_id == "VIS_L" else "[2] CARD_VIS_R (Retina -> SAC -> V1 -> sSC_R)"
                # Translucent PCB Backing Plane
                c_pts = [
                    iso_project(fixed_x, -0.4, 0.6, cx, cy, scale_xy, scale_z, rot_step)[:2],
                    iso_project(fixed_x, 15.4, 0.6, cx, cy, scale_xy, scale_z, rot_step)[:2],
                    iso_project(fixed_x, 15.4, 16.5, cx, cy, scale_xy, scale_z, rot_step)[:2],
                    iso_project(fixed_x, -0.4, 16.5, cx, cy, scale_xy, scale_z, rot_step)[:2],
                ]
                overlay = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
                pygame.draw.polygon(overlay, (16, 38, 46, 205), c_pts)
                pygame.draw.polygon(overlay, (0, 220, 190, 240), c_pts, width=2)
                screen.blit(overlay, (0, 0))

                # Horizontal Laminar Tier Dividers (sSC, V1, SAC, Retina)
                tiers = [
                    (1, 4, "Z=1..4: sSC (WFV Looming / NFV)", (180, 130, 255)),
                    (5, 8, "Z=5..8: VISUAL_CORTEX (V1)", (100, 220, 255)),
                    (9, 12, "Z=9..12: SAC_DUAL_TRANSMITTER", (255, 200, 90)),
                    (13, 16, "Z=13..16: ANALOG_RETINA (8x8)", (120, 255, 160)),
                ]
                for z_low, z_high, t_lbl, t_col in tiers:
                    p_l = iso_project(fixed_x, 0, z_low - 0.4, cx, cy, scale_xy, scale_z, rot_step)[:2]
                    p_r = iso_project(fixed_x, 15, z_low - 0.4, cx, cy, scale_xy, scale_z, rot_step)[:2]
                    pygame.draw.line(screen, t_col, p_l, p_r, 1)
                    mid_u, mid_v, _ = iso_project(fixed_x, 15.6, (z_low + z_high) / 2.0, cx, cy, scale_xy, scale_z, rot_step)
                    screen.blit(font_sm.render(t_lbl, True, t_col), (mid_u + 6, mid_v - 5))

                # Draw 16x16 Card Nodes & Vertical Columnar Axons dropping into the PCI Slot
                for cy_idx in range(16):
                    for cz in range(1, 17):
                        nu, nv, _ = iso_project(fixed_x, cy_idx, cz, cx, cy, scale_xy, scale_z, rot_step)
                        # Simulate descending retinal wave -> sSC -> PCI pin
                        active_wave = ((16 - cz) - (frame // 3) + cy_idx) % 16 == 0
                        n_col = (230, 255, 230) if active_wave else (28, 52, 62)
                        pygame.draw.rect(screen, n_col, (nu - 3, nv - 3, 6, 6))
                        if active_wave:
                            pygame.draw.rect(screen, (0, 235, 255), (nu - 4, nv - 4, 8, 8), 1)
                            if cz > 1:
                                pu, pv, _ = iso_project(fixed_x, cy_idx, cz - 1, cx, cy, scale_xy, scale_z, rot_step)
                                pygame.draw.line(screen, (100, 255, 140), (nu, nv), (pu, pv), 2)
                            else:
                                # Drop into Z=0 PCI Pin
                                pin_u, pin_v, _ = iso_project(fixed_x, cy_idx, 0, cx, cy, scale_xy, scale_z, rot_step)
                                pygame.draw.line(screen, (0, 255, 255), (nu, nv), (pin_u, pin_v), 2)

                top_u, top_v, _ = iso_project(fixed_x, 7.5, 17.3, cx, cy, scale_xy, scale_z, rot_step)
                t_surf = font_mono.render(title, True, (160, 255, 220))
                screen.blit(t_surf, (top_u - t_surf.get_width() // 2, top_v - 10))

            elif card_id == "COG_DG":
                # North Edge (X = 0..15, Y = 0, Z = 1..14)
                c_pts = [
                    iso_project(-0.4, 0, 0.6, cx, cy, scale_xy, scale_z, rot_step)[:2],
                    iso_project(15.4, 0, 0.6, cx, cy, scale_xy, scale_z, rot_step)[:2],
                    iso_project(15.4, 0, 14.5, cx, cy, scale_xy, scale_z, rot_step)[:2],
                    iso_project(-0.4, 0, 14.5, cx, cy, scale_xy, scale_z, rot_step)[:2],
                ]
                overlay = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
                pygame.draw.polygon(overlay, (36, 24, 48, 210), c_pts)
                pygame.draw.polygon(overlay, (255, 175, 50, 240), c_pts, width=2)
                screen.blit(overlay, (0, 0))

                dg_tiers = [
                    (1, 4, "Z=1..4: CORE1 Mature DG_GRANULE (Sparse 1-10%)", (90, 170, 255)),
                    (5, 9, "Z=5..9: CORE2 Immature abGC (Hyper-Plastic)", (255, 185, 55)),
                    (10, 14, "Z=10..14: CORE3 HILAR_MOSSY (Isolated Feedback)", (255, 110, 150)),
                ]
                for z_low, z_high, t_lbl, t_col in dg_tiers:
                    p_l = iso_project(0, 0, z_low - 0.4, cx, cy, scale_xy, scale_z, rot_step)[:2]
                    p_r = iso_project(15, 0, z_low - 0.4, cx, cy, scale_xy, scale_z, rot_step)[:2]
                    pygame.draw.line(screen, t_col, p_l, p_r, 1)

                for cx_idx in range(16):
                    for cz in range(1, 15):
                        nu, nv, _ = iso_project(cx_idx, 0, cz, cx, cy, scale_xy, scale_z, rot_step)
                        # Preserve sparse firing in CORE1 (Z=1..4), higher activity in CORE2/CORE3
                        is_spiking = ((cx_idx * 7 + cz * 13 + (frame // 5)) % (29 if cz <= 4 else 11)) == 0
                        if cz <= 4:
                            base_c = (70, 150, 245)
                        elif cz <= 9:
                            base_c = (255, 175, 40)
                        else:
                            base_c = (235, 95, 135)
                        fill_c = (255, 255, 240) if is_spiking else (base_c[0] // 3, base_c[1] // 3, base_c[2] // 3)
                        pygame.draw.circle(screen, fill_c, (nu, nv), 4)
                        pygame.draw.circle(screen, base_c, (nu, nv), 4, 1)

                # Draw Recurrent CORE1/2 <-> CORE3 Vertical Feedback Loops inside Card
                for loop_x in (3, 7, 12):
                    p_dg = iso_project(loop_x, 0, 3, cx, cy, scale_xy, scale_z, rot_step)[:2]
                    p_hm = iso_project(loop_x + 1, 0, 12, cx, cy, scale_xy, scale_z, rot_step)[:2]
                    draw_iso_arrow(screen, (255, 180, 80), p_dg, p_hm, 2)
                    draw_iso_arrow(screen, (255, 100, 140), p_hm, p_dg, 2)

                top_u, top_v, _ = iso_project(7.5, 0, 15.3, cx, cy, scale_xy, scale_z, rot_step)
                t_surf = font_mono.render("[3] CARD_COG_DG (CORE1 DG / CORE2 abGC / CORE3 Hilar Loop)", True, (255, 210, 120))
                screen.blit(t_surf, (top_u - t_surf.get_width() // 2, top_v - 10))

        # If CARD_VIS_R is hidden, call out the glowing 16-Pin Ghost Slot on the East Edge
        if not show_vis_r:
            gu, gv, _ = iso_project(15.5, 8.0, 0.5, cx, cy, scale_xy, scale_z, rot_step)
            pygame.draw.rect(screen, (18, 24, 34), (gu + 14, gv - 22, 275, 42), border_radius=6)
            pygame.draw.rect(screen, (255, 215, 60), (gu + 14, gv - 22, 275, 42), 1, border_radius=6)
            pygame.draw.line(screen, (255, 215, 60), (gu, gv), (gu + 14, gv - 4), 2)
            screen.blit(font_sm.render("EAST 16-PIN PCI GHOST SLOT [Press 2]", True, (255, 225, 90)), (gu + 22, gv - 16))
            screen.blit(font_sm.render("Card hidden; pin I/O & Ca2+ still live!", True, (180, 220, 255)), (gu + 22, gv + 2))

        # =====================================================================
        # 4. BOTTOM FORENSIC LEGEND BAR
        # =====================================================================
        leg_rect = pygame.Rect(14, SCREEN_H - 46, SCREEN_W - 28, 34)
        pygame.draw.rect(screen, (20, 26, 36), leg_rect, border_radius=6)
        pygame.draw.rect(screen, (50, 65, 90), leg_rect, width=1, border_radius=6)
        leg_txt = (
            "LEGEND:  [Gold/Cyan Square] = 16-Pin PCI Slot Bus   |   "
            "(White/Green Dot) = Spiking Neuron + Cyan Ca2+ Border   |   "
            "Green/Red/White Arrows = Excitatory / Inhibitory Corollary / White-Matter Tract   |   "
            "[4-Bar Pod] = DA / 5-HT / NE / ACh"
        )
        screen.blit(font_sm.render(leg_txt, True, (200, 215, 235)), (26, SCREEN_H - 34))

        pygame.display.flip()

        if not saved_snapshot:
            out_path = "isometric_brain_mockup.png"
            pygame.image.save(screen, out_path)
            print(f"✅ Saved high-res isometric mockup snapshot to '{out_path}'.")
            saved_snapshot = True
            if HEADLESS_EXPORT_ONLY:
                print("💡 Headless environment detected; exiting cleanly after saving PNG.")
                break

        frame += 1
        clock.tick(30)

    pygame.quit()


if __name__ == "__main__":
    main()
