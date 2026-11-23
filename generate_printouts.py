#!/home/jason/.venvs/worm/bin/python
"""
ALIFE Neuro-Glial Architecture Printout Generator (Blueprint v11 Option A — Ventral Midline Hub)
Generates high-contrast, publication-grade black & white printable 300-DPI domain maps
for all 6 physical 2.5D cards:
  Sheet 1: CARD_VIS_L   (8x8x4 Left Retino-Tectal Laminar Sandwich, 256 nodes)
  Sheet 2: CARD_VIS_R   (8x8x4 Right Retino-Tectal Laminar Sandwich, 256 nodes)
  Sheet 3: CARD_COG_DG  (16x6x3 Bilateral Hippocampal Sandwich, 256 nodes)
  Sheet 4: MOTHERBOARD  (16x16 Pure Bilateral 8-West L / 8-East R Chassis, 256 nodes)
  Sheet 5: CARD_MIDLINE (5x16 Ventral Sub-Motherboard Midline Hub Z=-1.0, 80 nodes)
  Sheet 6: CARD_CB      (16x4 Bilateral Cerebellum + Midline Vermis, 64 nodes + v11 Summary)
plus a combined 6-page printable PDF.

Usage:
    ~/.venvs/worm/bin/python generate_printouts.py [--species species_org_v11.json]
"""

import os
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.image as mpimg

from models.organism import OrganismBlueprint


def _style_table(table, header_color="#E0E0E0"):
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("black")
        cell.set_linewidth(0.65)
        if row == 0:
            cell.set_facecolor(header_color)
            cell.set_text_props(weight="bold")
        else:
            cell.set_facecolor("#FAFAFA" if row % 2 == 1 else "white")


def _draw_footer(fig, sheet_tag, spec_note=None):
    left_note = spec_note or (
        "PRINTABLE SPECIFICATION: 100% High-Contrast Black & White | "
        "Filled Black Circle = Labeled Sensor/Intero/Motor | Double Ring = Splenial Seam / WM"
    )
    fig.text(0.035, 0.010, left_note, fontsize=5.5, style="italic")
    fig.text(0.965, 0.010, f"{sheet_tag} — ALIFE Blueprint v11 (Option A)", fontsize=5.5, ha="right", style="italic")


def _render_visual_sandwich_sheet(bp: OrganismBlueprint, side: str, out_dir: str):
    """Sheets 1 (L) & 2 (R): 4 parallel 8x8 vertical laminar blades (256 neurons)."""
    is_left = (side == "L")
    sheet_num = 1 if is_left else 2
    card_name = f"CARD_VIS_{side}"
    edge_label = "WEST SLOT BUS (16 PINS, X=0)" if is_left else "EAST SLOT BUS (16 PINS, X=15)"
    part_label = f"HEMISPHERE_{side} (Core {'1' if is_left else '2'})"
    x_map = (
        {"RETINA": -3, "SAC": -2, "VISUAL_CORTEX": -1, "SSC": 0}
        if is_left
        else {"RETINA": 18, "SAC": 17, "VISUAL_CORTEX": 16, "SSC": 15}
    )
    base_off = 0 if is_left else 256
    labels = bp.get_node_labels()

    fig = plt.figure(figsize=(8.5, 11), dpi=300)
    fig.patch.set_facecolor("white")

    plt.suptitle("ALIFE NEURO-GLIAL ENGINE v11 — PRINTABLE BRAIN ARCHITECTURE MAP",
                 fontsize=11.2, fontweight="bold", fontfamily="sans-serif", y=0.980)
    plt.figtext(0.5, 0.957,
                f"SHEET {sheet_num} OF 6: [{card_name}] {'LEFT' if is_left else 'RIGHT'} RETINO-TECTAL 8×8×4 LAMINAR SANDWICH",
                fontsize=9.6, fontweight="bold", ha="center")
    plt.figtext(0.5, 0.941,
                f"Partition: {part_label} | 4 Parallel 8×8 Blades (256 Neurons) | {edge_label}",
                fontsize=7.6, ha="center", style="italic")
    plt.figtext(0.5, 0.927,
                f"3D Laminar Stack (Y=4..11, Z=1..8): RETINA (X={x_map['RETINA']}) → SAC (X={x_map['SAC']}) "
                f"→ V1 (X={x_map['VISUAL_CORTEX']}) → SSC (X={x_map['SSC']}) | Splenial Seam: {'px=6..7 (MYEL px=7)' if is_left else 'px=0..1 (MYEL px=0)'}",
                fontsize=7.1, ha="center", color="#222222")

    blades = [
        ("RETINA", f"RETINA_{side}", base_off + 0, "white", "", "Analog Photoreceptor (Type 1) — Müller Glia Insulated"),
        ("SAC", f"SAC_{side}", base_off + 64, "#F5F5F5", "//", "Starburst Amacrine Cell (Type 2) — Dual ACh/GABA Flow"),
        ("VISUAL_CORTEX", f"VISUAL_CORTEX_{side}", base_off + 128, "white", "xx", "Primary Visual Cortex V1 (Type 0) — Splenial Seam (tau_fast=1)"),
        ("SSC", f"SSC_{side}", base_off + 192, "#EFEFEF", "..", "Superficial SC (Type 6, Projection WM) — mSC Defense / lSC Prey"),
    ]

    panel_boxes = [
        [0.08, 0.635, 0.39, 0.255],
        [0.54, 0.635, 0.39, 0.255],
        [0.08, 0.295, 0.39, 0.255],
        [0.54, 0.295, 0.39, 0.255],
    ]

    for (key, d_name, start_n, fill, hatch, role), rect_box in zip(blades, panel_boxes):
        ax = fig.add_axes(rect_box)
        ax.set_facecolor("white")
        ax.set_xlim(-0.5, 7.5)
        ax.set_ylim(7.5, -0.5)
        d_idx = bp.domain_name_to_idx[d_name]

        ax.add_patch(patches.Rectangle((-0.45, -0.45), 7.9, 7.9, facecolor=fill, hatch=hatch, edgecolor="black", lw=1.4, zorder=1))

        if key in ("VISUAL_CORTEX", "SSC"):
            seam_x0 = 5.5 if is_left else -0.45
            ax.add_patch(patches.Rectangle(
                (seam_x0, -0.45), 1.95, 7.9,
                facecolor="#DCDCDC", alpha=0.65, edgecolor="black", lw=1.1, ls="--", zorder=1.5
            ))
            ax.text(6.5 if is_left else 0.5, -0.58, "SPLENIAL SEAM", fontsize=4.8, fontweight="bold", ha="center", va="bottom")

        if key == "SSC":
            ax.axhline(3.5, color="black", lw=1.6, zorder=2.5)
            ax.text(3.5, 1.5, "mSC (DEFENSE · UNCROSSED)", fontsize=4.8, fontweight="bold", ha="center", va="center",
                    bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="black", lw=0.5, alpha=0.85), zorder=6)
            ax.text(3.5, 5.5, "lSC (PREY · CROSSED + BITE)", fontsize=4.8, fontweight="bold", ha="center", va="center",
                    bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="black", lw=0.5, alpha=0.85), zorder=6)

        for g in range(9):
            ax.axvline(g - 0.5, color="#C8C8C8", lw=0.45, ls=":", zorder=2)
            ax.axhline(g - 0.5, color="#C8C8C8", lw=0.45, ls=":", zorder=2)

        for py in range(8):
            for px in range(8):
                n_idx = start_n + py * 8 + px
                lbl_text = labels.get(n_idx, None)
                is_seam = bool(bp.splenial_seam_mask[n_idx])
                if lbl_text is not None:
                    ax.add_patch(patches.Circle((px, py), 0.38, facecolor="black", edgecolor="black", lw=1.0, zorder=3))
                    ax.text(px, py, str(n_idx), fontsize=4.8, fontweight="bold", ha="center", va="center", color="white", zorder=4)
                    ax.text(px, py + 0.44, lbl_text, fontsize=3.8, fontweight="bold", ha="center", va="top",
                            bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="black", lw=0.4), zorder=5)
                else:
                    if is_seam:
                        ax.add_patch(patches.Circle((px, py), 0.39, facecolor="none", edgecolor="black", lw=1.1, zorder=2.8))
                    ax.add_patch(patches.Circle((px, py), 0.31, facecolor="white", edgecolor="black", lw=0.75, zorder=3))
                    ax.text(px, py, str(n_idx), fontsize=4.6, ha="center", va="center", color="black", zorder=4)

        ax.set_xticks(range(8))
        ax.set_xticklabels([f"px{c}\nY={4+c}" for c in range(8)], fontsize=4.7)
        ax.set_yticks(range(8))
        ax.set_yticklabels([f"py{r} Z={1+r}" for r in range(8)], fontsize=4.8)
        ax.set_title(f"{d_name} [D{d_idx:02d} | X={x_map[key]} | #{start_n}..#{start_n+63}]", fontsize=6.8, fontweight="bold", pad=9)

    tab_ax = fig.add_axes([0.035, 0.040, 0.93, 0.215])
    tab_ax.axis("off")
    table_data = [["Domain", "ID", "Hemi", "Plane (X, Y, Z)", "Nodes (Cnt)", "Biophysics, Commissural & Glial Specification"]]
    for key, d_name, start_n, _, _, role in blades:
        d_idx = bp.domain_name_to_idx[d_name]
        extra = ""
        if key == "VISUAL_CORTEX": extra = " | Bridge V1_L↔R (w0=0.60)"
        elif key == "SSC": extra = " | Sync V1↔SSC↔GEN3"
        elif key == "RETINA": extra = f" | EYE_{side} #{start_n}"
        table_data.append([d_name, f"D{d_idx:02d}", f"HEMI_{side}", f"X={x_map[key]}, Y=4..11, Z=1..8", f"{start_n}..{start_n+63} (64)", role + extra])

    table = tab_ax.table(cellText=table_data, loc="upper center", cellLoc="left",
                         colWidths=[0.140, 0.042, 0.068, 0.160, 0.120, 0.470])
    table.auto_set_font_size(False)
    table.set_fontsize(5.1)
    table.scale(1.0, 1.50)
    _style_table(table)

    _draw_footer(fig, f"SHEET {sheet_num} OF 6")
    fname = os.path.join(out_dir, f"{card_name.lower()}_domain_map.png")
    fig.savefig(fname, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"  ✓ Saved sheet: {fname}")
    return fname


def _render_cog_dg_sheet(bp: OrganismBlueprint, out_dir: str):
    """Sheet 3 of 6: CARD_COG_DG Bilateral Hippocampal 3D Laminar Sandwich (256 neurons: 512..767)."""
    grid = np.zeros((16, 16), dtype=int)
    for n in range(512, 768):
        if n >= 672:
            off = n - 672
            r, c = 5 + (off // 16), off % 16
        elif n >= 592:
            off = n - 592
            r, c = off // 16, off % 16
        else:
            off = n - 512
            r, c = 11 + (off // 16), off % 16
        grid[r, c] = n

    fig = plt.figure(figsize=(8.5, 11), dpi=300)
    fig.patch.set_facecolor("white")

    plt.suptitle("ALIFE NEURO-GLIAL ENGINE v11 — PRINTABLE BRAIN ARCHITECTURE MAP",
                 fontsize=11.2, fontweight="bold", fontfamily="sans-serif", y=0.980)
    plt.figtext(0.5, 0.957, "SHEET 3 OF 6: [CARD_COG_DG] BILATERAL HIPPOCAMPAL 3D LAMINAR SANDWICH",
                fontsize=9.6, fontweight="bold", ha="center")
    plt.figtext(0.5, 0.941,
                "Partitions: HEMISPHERE_L (C0..C7, 128) | Hippocampal Fissure | HEMISPHERE_R (C8..C15, 128) | NORTH SLOT BUS (16 PINS)",
                fontsize=7.3, ha="center", style="italic")
    plt.figtext(0.5, 0.927,
                "3 Laminar Blades: CORE2_L/R (Y=-2, Z=1..5) | CORE3_L/R (Y=-1, Z=1..6, VHC/DHC Commissure) | CORE1_L/R (Y=0, Z=1..5)",
                fontsize=7.1, ha="center", color="#222222")

    ax = fig.add_axes([0.15, 0.37, 0.69, 0.51])
    ax.set_facecolor("white")
    ax.set_xlim(-0.5, 15.5)
    ax.set_ylim(15.5, -0.5)

    domains = [
        ("CORE2_L", (0, 4), (0, 7), "Y=-2, Z=1..5", "white", "++", "HEMI_L", "Adult-Born Granule Cells (Type 3, abGC) — Fissure Isolated"),
        ("CORE2_R", (0, 4), (8, 15), "Y=-2, Z=1..5", "#F9F9F9", "++", "HEMI_R", "Adult-Born Granule Cells (Type 3, abGC) — Fissure Isolated"),
        ("CORE3_L", (5, 10), (0, 7), "Y=-1, Z=1..6", "#EAEAEA", "\\\\", "HEMI_L", "Hilar Mossy Cells (Type 4, EIF) — VHC/DHC Commissure + Bridge"),
        ("CORE3_R", (5, 10), (8, 15), "Y=-1, Z=1..6", "#E2E2E2", "\\\\", "HEMI_R", "Hilar Mossy Cells (Type 4, EIF) — VHC/DHC Commissure + Bridge"),
        ("CORE1_L", (11, 15), (0, 7), "Y=0, Z=1..5", "#F4F4F4", "..", "HEMI_L", "Mature DG Granule Cells (Type 3, Zn2+) — Fissure Isolated"),
        ("CORE1_R", (11, 15), (8, 15), "Y=0, Z=1..5", "#ECECEC", "..", "HEMI_R", "Mature DG Granule Cells (Type 3, Zn2+) — Fissure Isolated"),
    ]

    for _, (r0, r1), (c0, c1), _, fill, hatch, _, _ in domains:
        ax.add_patch(patches.Rectangle(
            (c0 - 0.45, r0 - 0.45), (c1 - c0 + 1) - 0.1, (r1 - r0 + 1) - 0.1,
            facecolor=fill, hatch=hatch, edgecolor="black", lw=1.4, zorder=1
        ))

    ax.text(15.65, 2.0, "◀ CORE2_L/R (abGC)\n   [Y=-2, Z=1..5]\n   Fissure Severed", fontsize=6.0, fontweight="bold", va="center")
    ax.text(15.65, 7.5, "◀ CORE3_L/R (HILUS)\n   [Y=-1, Z=1..6]\n   VHC/DHC Bridge", fontsize=6.0, fontweight="bold", va="center")
    ax.text(15.65, 13.0, "◀ CORE1_L/R (DG)\n   [Y=0, Z=1..5]\n   Fissure Severed", fontsize=6.0, fontweight="bold", va="center")

    ax.axvline(7.42, color="black", lw=1.5, zorder=2.6)
    ax.axvline(7.58, color="black", lw=1.5, zorder=2.6)
    ax.text(3.5, -0.60, "HEMISPHERE_L (X=0..7)", fontsize=6.2, fontweight="bold", ha="center", va="bottom")
    ax.text(11.5, -0.60, "HEMISPHERE_R (X=8..15)", fontsize=6.2, fontweight="bold", ha="center", va="bottom")
    ax.text(7.5, 7.5, "VHC/DHC\nCOMMISSURE", fontsize=4.8, fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="black", lw=0.8), zorder=6)

    for g in range(17):
        ax.axvline(g - 0.5, color="#D0D0D0", lw=0.45, ls=":", zorder=2)
        ax.axhline(g - 0.5, color="#D0D0D0", lw=0.45, ls=":", zorder=2)

    for r in range(16):
        for c in range(16):
            n_idx = grid[r, c]
            if bp.neuron_type[n_idx] == 1:
                ax.add_patch(patches.Circle((c, r), 0.39, facecolor="none", edgecolor="black", lw=1.0, zorder=2.8))
            ax.add_patch(patches.Circle((c, r), 0.31, facecolor="white", edgecolor="black", lw=0.75, zorder=3))
            ax.text(c, r, str(n_idx), fontsize=4.5, ha="center", va="center", color="black", zorder=4)

    ax.set_xticks(range(16))
    ax.set_xticklabels([f"C{c}" for c in range(16)], fontsize=5.3)
    ax.set_yticks(range(16))
    row_labels = (
        [f"R{r} (Y=-2 Z={r+1})" for r in range(5)]
        + [f"R{r} (Y=-1 Z={r-4})" for r in range(5, 11)]
        + [f"R{r} (Y=0 Z={r-10})" for r in range(11, 16)]
    )
    ax.set_yticklabels(row_labels, fontsize=5.2)
    ax.set_ylabel("LAMINAR ROWS / ELEVATION", fontsize=6.6, fontweight="bold", labelpad=5)

    ax.add_patch(patches.Rectangle((-0.45, 16.05), 15.9, 0.65, facecolor="#F0F0F0", edgecolor="black", lw=1.2, zorder=2, clip_on=False))
    for p in range(16):
        ax.add_patch(patches.Rectangle((p - 0.25, 16.15), 0.5, 0.45, facecolor="black", edgecolor="black", zorder=3, clip_on=False))
        ax.text(p, 16.37, f"{p}", fontsize=4.2, color="white", ha="center", va="center", fontweight="bold", zorder=4, clip_on=False)
    ax.text(7.5, 16.92, "▲ 16-PIN EDGE CONNECTOR BUS (NORTH SLOT BUS — MATES WITH MOTHERBOARD Y=0) ▲",
            fontsize=6.1, fontweight="bold", ha="center", va="top", clip_on=False)

    tab_ax = fig.add_axes([0.035, 0.035, 0.93, 0.260])
    tab_ax.axis("off")
    table_data = [["Domain", "ID", "Hemi", "Cols", "Plane", "Nodes (Cnt)", "Functional & Commissural Role"]]
    for name, _, (c0, c1), z_str, _, _, hemi, role in domains:
        d_idx = bp.domain_name_to_idx[name]
        nodes = bp.named_domains[name]
        table_data.append([name, f"D{d_idx:02d}", hemi, f"C{c0}..C{c1}", z_str, f"{min(nodes)}..{max(nodes)} ({len(nodes)})", role])
    table = tab_ax.table(cellText=table_data, loc="upper center", cellLoc="left",
                         colWidths=[0.11, 0.045, 0.075, 0.075, 0.115, 0.135, 0.445])
    table.auto_set_font_size(False)
    table.set_fontsize(5.7)
    table.scale(1.0, 1.40)
    _style_table(table)

    _draw_footer(fig, "SHEET 3 OF 6")
    fname = os.path.join(out_dir, "card_cog_dg_domain_map.png")
    fig.savefig(fname, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"  ✓ Saved sheet: {fname}")
    return fname


def _render_motherboard_sheet(bp: OrganismBlueprint, out_dir: str):
    """
    Sheet 4 of 6: MOTHERBOARD (16x16 PURE BILATERAL Subcortical Chassis, 256 neurons: 768..1023, 14 domains)
    Exact 8-West HEMISPHERE_L (C0..C7, 128) | Fissure X=7.5 | 8-East HEMISPHERE_R (C8..C15, 128).
    Zero midline domains on Z=0 — all unpaired midline hubs reside ventrally on CARD_MIDLINE (Sheet 5).
    """
    grid = np.zeros((16, 16), dtype=int)
    for n in range(768, 1024):
        off = n - 768
        grid[off // 16, off % 16] = n
    labels = bp.get_node_labels()

    fig = plt.figure(figsize=(8.5, 11), dpi=300)
    fig.patch.set_facecolor("white")

    plt.suptitle("ALIFE NEURO-GLIAL ENGINE v11 — PRINTABLE BRAIN ARCHITECTURE MAP",
                 fontsize=11.2, fontweight="bold", fontfamily="sans-serif", y=0.980)
    plt.figtext(0.5, 0.957,
                "SHEET 4 OF 6: [MOTHERBOARD] PURE BILATERAL CHASSIS (8-WEST L | 8-EAST R, 14 DOMAINS)",
                fontsize=9.4, fontweight="bold", ha="center")
    plt.figtext(0.5, 0.941,
                "5-PORT HOST: N (COG_DG) | W (VIS_L) | E (VIS_R) | S (CARD_CB) | VENTRAL VIAS (CARD_MIDLINE Z=-1) | 128 L / 128 R",
                fontsize=7.2, ha="center", style="italic")
    plt.figtext(0.5, 0.927,
                "Z = 0.0 (r_max = 3.2) | Spacious AMYGDALA_L/R (12 ea) & HABENULA_L/R (12 ea) | Zero Unpaired Domains on Z=0",
                fontsize=7.0, ha="center", color="#222222")

    ax = fig.add_axes([0.16, 0.455, 0.67, 0.425])
    ax.set_facecolor("white")
    ax.set_xlim(-0.5, 15.5)
    ax.set_ylim(15.5, -0.5)

    rect_domains = [
        ("THERMAL_L", (0, 1), (0, 3), "#F8F8F8", "", "HEMI_L", "West Thermal (8: 2 sens + 6 hid): Cold (#769), Hot (#770)"),
        ("AMYGDALA_L", (0, 2), (4, 7), "#EAEAEA", "//", "HEMI_L", "Left Limbic Fear (12: 2 hub + 10 hid): BLA_L (#789), CeA_L (#790) ← PAIN_L"),
        ("AMYGDALA_R", (0, 2), (8, 11), "#E2E2E2", "//", "HEMI_R", "Right Limbic Fear (12: 2 hub + 10 hid): CeA_R (#793), BLA_R (#794) ← PAIN_R"),
        ("THERMAL_R", (0, 1), (12, 15), "#F8F8F8", "", "HEMI_R", "East Thermal (8: 2 sens + 6 hid): Hot (#781), Cold (#782)"),
        ("OLFACTORY_L", (2, 5), (0, 3), "white", "\\\\", "HEMI_L", "West Olfactory (16, Robo3.2): Bird (#801), Bots (#802), Food (#833, #834)"),
        ("HABENULA_L", (3, 5), (4, 7), "#DCDCDC", "++", "HEMI_L", "Left LHb (12, Type 9 VGLUT2+): LHbL_L (#837), LHbM_L (#838) → IPN (d=2.50)"),
        ("HABENULA_R", (3, 5), (8, 11), "#D4D4D4", "++", "HEMI_R", "Right LHb (12, Type 9 VGLUT2+): LHbM_R (#841), LHbL_R (#842) → IPN (d=2.50)"),
        ("OLFACTORY_R", (2, 5), (12, 15), "white", "\\\\", "HEMI_R", "East Olfactory (16, Robo3.2): Bots (#813), Bird (#814), Food (#845, #846)"),
        ("GEN3_L", (6, 11), (0, 7), "#F2F2F2", "", "HEMI_L", "Left SC Premotor (48: 24 mSC Uncrossed / 24 lSC Crossed); Fast IHI tau=1"),
        ("GEN3_R", (6, 11), (8, 15), "#EBEBEB", "", "HEMI_R", "Right SC Premotor (48: 24 mSC Uncrossed / 24 lSC Crossed); Fast IHI tau=1"),
        ("SPINAL_REFLEX_L", (12, 13), (0, 7), "white", "//", "HEMI_L", "Left Reflex Arc (16: 2 sens + 14 hid): TOUCH_L (#961), PAIN_L (#962)"),
        ("SPINAL_REFLEX_R", (12, 13), (8, 15), "white", "//", "HEMI_R", "Right Reflex Arc (16: 2 sens + 14 hid): PAIN_R (#973), TOUCH_R (#974)"),
        ("OUT_L", (14, 15), (0, 7), "#DEDEDE", "", "HEMI_L", "Left Motor Pool (16, Final Common Pathway): OUT_L_1 (#994), OUT_L_2 (#1010)"),
        ("OUT_R", (14, 15), (8, 15), "#D8D8D8", "", "HEMI_R", "Right Motor Pool (16, Final Common Pathway): OUT_R_1 (#1005), OUT_R_2 (#1021)"),
    ]

    for _, (r0, r1), (c0, c1), fill, hatch, _, _ in rect_domains:
        ax.add_patch(patches.Rectangle(
            (c0 - 0.45, r0 - 0.45), (c1 - c0 + 1) - 0.1, (r1 - r0 + 1) - 0.1,
            facecolor=fill, hatch=hatch, edgecolor="black", lw=1.35, zorder=1
        ))

    # Central double-line Bilateral Midline Fissure at X=7.5 + Ventral Via footprint dashed box (X=5..10)
    ax.axvline(7.42, color="black", lw=1.6, zorder=2.5)
    ax.axvline(7.58, color="black", lw=1.6, zorder=2.5)
    ax.add_patch(patches.Rectangle((5.0, -0.42), 5.0, 15.84, facecolor="none", edgecolor="#555555", lw=1.0, ls="--", zorder=2.3))

    ax.text(3.5, -0.62, "WEST: HEMISPHERE_L (C0..C7 · 128 NODES)", fontsize=5.8, fontweight="bold", ha="center", va="bottom")
    ax.text(11.5, -0.62, "EAST: HEMISPHERE_R (C8..C15 · 128 NODES)", fontsize=5.8, fontweight="bold", ha="center", va="bottom")

    for g in range(17):
        ax.axvline(g - 0.5, color="#D0D0D0", lw=0.45, ls=":", zorder=2)
        ax.axhline(g - 0.5, color="#D0D0D0", lw=0.45, ls=":", zorder=2)

    short_map = {
        "AMYGDALA_BLA_L": "BLA_L", "AMYGDALA_CEA_L": "CeA_L",
        "AMYGDALA_CEA_R": "CeA_R", "AMYGDALA_BLA_R": "BLA_R",
        "LHB_LATERAL_L": "LHbL_L", "LHB_LATERAL_R": "LHbL_R",
        "LHB_MEDIAL_L": "LHbM_L", "LHB_MEDIAL_R": "LHbM_R",
    }

    for r in range(16):
        for c in range(16):
            n_idx = grid[r, c]
            lbl_text = labels.get(n_idx, None)
            if lbl_text is not None:
                ax.add_patch(patches.Circle((c, r), 0.37, facecolor="black", edgecolor="black", lw=0.9, zorder=3))
                ax.text(c, r, str(n_idx), fontsize=4.3, fontweight="bold", ha="center", va="center", color="white", zorder=4)
                b_short = short_map.get(lbl_text, lbl_text.replace("SMELL_", "SM_").replace("TEMP_", "T_"))
                if r == 0 or "OUT" in lbl_text or r >= 14:
                    b_y = r + 0.44 if c % 2 == 0 else r + 0.66
                else:
                    b_y = r - 0.44 if c % 2 == 0 else r - 0.66
                ax.text(c, b_y, b_short, fontsize=3.4, fontweight="bold", ha="center", va="center", color="black",
                        bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="black", lw=0.35), zorder=5)
            else:
                ax.add_patch(patches.Circle((c, r), 0.31, facecolor="white", edgecolor="black", lw=0.70, zorder=3))
                ax.text(c, r, str(n_idx), fontsize=4.3, ha="center", va="center", color="black", zorder=4)

    ax.set_xticks(range(16))
    ax.set_xticklabels([f"C{c}" for c in range(16)], fontsize=5.2)
    ax.set_yticks(range(16))
    ax.set_yticklabels([f"R{r} (Y={r})" for r in range(16)], fontsize=5.2)
    ax.set_ylabel("CHASSIS ROWS (Y)", fontsize=6.5, fontweight="bold", labelpad=15)

    ax.text(7.5, -1.16, "▲ NORTH SLOT BUS (16 PINS) ➔ CARD_COG_DG ▲", fontsize=5.8, fontweight="bold", ha="center", va="bottom")
    ax.text(-2.05, 7.5, "◄ WEST SLOT BUS (16 PINS)\n(CARD_VIS_L 8×8×4)", fontsize=5.3, fontweight="bold", ha="center", va="center", rotation=90)
    ax.text(17.55, 7.5, "EAST SLOT BUS (16 PINS) ►\n(CARD_VIS_R 8×8×4)", fontsize=5.3, fontweight="bold", ha="center", va="center", rotation=270)
    ax.text(7.5, 16.38, "▼ SOUTH SLOT BUS ➔ CARD_CB | DASHED CENTER ZONE (X=5.5..9.5) ➔ VENTRAL CARD_MIDLINE (Z=-1) ▼",
            fontsize=5.3, fontweight="bold", ha="center", va="top")

    tab_ax = fig.add_axes([0.030, 0.035, 0.94, 0.370])
    tab_ax.axis("off")
    table_data = [["Domain", "ID", "Hemi", "Grid", "Cnt", "Functional Role & Labeled Landmarks"]]
    for name, (r0, r1), (c0, c1), _, _, hemi, role in rect_domains:
        d_idx = bp.domain_name_to_idx[name]
        cnt = len(bp.named_domains[name])
        table_data.append([name, f"D{d_idx:02d}", hemi, f"R{r0}..{r1} C{c0}..{c1}", str(cnt), role])

    table = tab_ax.table(cellText=table_data, loc="upper center", cellLoc="left",
                         colWidths=[0.135, 0.042, 0.068, 0.115, 0.040, 0.600])
    table.auto_set_font_size(False)
    table.set_fontsize(5.1)
    table.scale(1.0, 1.18)
    _style_table(table)

    _draw_footer(fig, "SHEET 4 OF 6")
    fname = os.path.join(out_dir, "motherboard_domain_map.png")
    fig.savefig(fname, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"  ✓ Saved sheet: {fname}")
    return fname


def _render_midline_ventral_sheet(bp: OrganismBlueprint, out_dir: str):
    """
    Sheet 5 of 6: CARD_MIDLINE Ventral Sub-Motherboard Unpaired Midline Hub (5x16 = 80 nodes: 1088..1167, Z=-1.0)
    Centered at exact X = 7.5 (columns X = 5.5, 6.5, 7.5, 8.5, 9.5) with vertical through-board vias.
    """
    grid = np.zeros((16, 5), dtype=int)
    for n in range(1088, 1168):
        off = n - 1088
        grid[off // 5, off % 5] = n
    labels = bp.get_node_labels()

    fig = plt.figure(figsize=(8.5, 11), dpi=300)
    fig.patch.set_facecolor("white")

    plt.suptitle("ALIFE NEURO-GLIAL ENGINE v11 — PRINTABLE BRAIN ARCHITECTURE MAP",
                 fontsize=11.2, fontweight="bold", fontfamily="sans-serif", y=0.980)
    plt.figtext(0.5, 0.957,
                "SHEET 5 OF 6: [CARD_MIDLINE] VENTRAL SUB-MOTHERBOARD MIDLINE HUB (Z = -1.0)",
                fontsize=9.5, fontweight="bold", ha="center")
    plt.figtext(0.5, 0.941,
                "Partition: MIDLINE_HUB (Core 3) | 5 Cols × 16 Rows (80 Neurons, 7 Domains) | DIRECT VERTICAL THROUGH-BOARD VIAS",
                fontsize=7.3, ha="center", style="italic")
    plt.figtext(0.5, 0.927,
                "X ∈ {5.5, 6.5, 7.5, 8.5, 9.5}, Y = 0..15, Z = -1.0 | Exact Centerline X = 7.5 Guarantees Equidistant L/R Wiring",
                fontsize=7.0, ha="center", color="#222222")

    # Centered tall 5x16 ventral chassis panel with vertical dorsal-alignment callouts on the right!
    ax = fig.add_axes([0.16, 0.365, 0.34, 0.525])
    ax.set_facecolor("white")
    ax.set_xlim(-0.5, 4.5)
    ax.set_ylim(15.5, -0.5)

    mid_domains = [
        ("HYPOTHALAMUS", (0, 1), "#F2F2F2", "", "AMYGDALA_L/R & THERMAL_L/R",
         "Homeostasis (10: 4+6): HUNGER(#1090), CRAMP(#1094), SATED(#1095), PAIN_INT(#1096) | SON PAP"),
        ("NEUROENDOCRINE", (2, 3), "white", "xx", "AMYGDALA, OLF(BOTS), HABENULA",
         "Circadian & Prosocial (10: 2 hub + 8 hid): SCN_CLOCK(#1100), OXYTOCIN_PVN(#1105)"),
        ("IPN_HUB", (4, 5), "#E6E6E6", "//", "HABENULA_L/R (d=2.50 exact L=R!)",
         "Epithalamic Convergence (10: 1 hub + 9 hid): IPN_MIDLINE(#1110) ← LHB_MEDIAL_L/R"),
        ("SOMA1", (6, 10), "white", "++", "GEN3_L/R Premotor (d_GM=1.50)",
         "Unpaired SC Fixation Omnipause Neurons (25, Type 8 OPN) — Reciprocal Clamp w/ GEN3"),
        ("PULSE", (11, 12), "#E2E2E2", "..", "Caudal GEN3 & Rostral Reflex",
         "Locomotor CPG Oscillator (10, Type 5): CPG_PACEMAKER(#1145) Colocated Inside PULSE (+9 burst)"),
        ("SPINAL_REFLEX_M", (13, 13), "#F4F4F4", "\\\\", "SPINAL_REFLEX_L/R (R12..13)",
         "Midline Collision Reflex (5: 2 sens + 3 hid): TOUCH_M_L(#1154), TOUCH_M_R(#1156)"),
        ("OUT_M", (14, 15), "#D2D2D2", "\\\\", "OUT_L/R Thruster Pools (R14..15)",
         "Unpaired Mandibular Pool (10: 1 motor + 9 hid): OUT_BITE(#1160) — d=1.414 from TOUCH_M"),
    ]

    for name, (r0, r1), fill, hatch, dorsal_align, _ in mid_domains:
        ax.add_patch(patches.Rectangle(
            (-0.45, r0 - 0.45), 4.9, (r1 - r0 + 1) - 0.1,
            facecolor=fill, hatch=hatch, edgecolor="black", lw=1.35, zorder=1
        ))
        ym = (r0 + r1) / 2.0
        d_idx = bp.domain_name_to_idx[name]
        ax.text(4.70, ym, f"◀ {name} [D{d_idx:02d}]\n   Dorsal Z=0: {dorsal_align}",
                fontsize=5.8, fontweight="bold", va="center", ha="left", clip_on=False)

    # Exact X=7.5 centerline guide
    ax.axvline(2.0, color="black", lw=1.2, ls="--", zorder=2.2)
    ax.text(2.0, -0.58, "EXACT MIDLINE (X=7.5)", fontsize=5.5, fontweight="bold", ha="center", va="bottom")

    for x in range(6):
        ax.axvline(x - 0.5, color="#D0D0D0", lw=0.45, ls=":", zorder=2)
    for y in range(17):
        ax.axhline(y - 0.5, color="#D0D0D0", lw=0.45, ls=":", zorder=2)

    short_mid = {
        "HUNGER_HYPOTHALAMUS": "HUNGER", "STOMACH_CRAMP": "CRAMP", "SATED": "SATED",
        "PAIN_INT": "PAIN_INT", "SCN_CLOCK": "SCN", "OXYTOCIN_PVN": "OXT_PVN",
        "IPN_MIDLINE": "IPN_MID", "CPG_PACEMAKER": "CPG_PACE",
        "TOUCH_M_L": "TCH_ML", "TOUCH_M_R": "TCH_MR", "OUT_BITE": "OUT_BITE",
    }

    for r in range(16):
        for c in range(5):
            n_idx = grid[r, c]
            lbl_text = labels.get(n_idx, None)
            if lbl_text is not None:
                ax.add_patch(patches.Circle((c, r), 0.37, facecolor="black", edgecolor="black", lw=0.95, zorder=3))
                ax.text(c, r, str(n_idx), fontsize=4.5, fontweight="bold", ha="center", va="center", color="white", zorder=4)
                b_short = short_mid.get(lbl_text, lbl_text)
                b_y = r + 0.43 if (r in (0, 1) and c == 2) or r >= 14 else r - 0.43
                ax.text(c, b_y, b_short, fontsize=3.7, fontweight="bold", ha="center", va="center", color="black",
                        bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="black", lw=0.4), zorder=5)
            else:
                if bp.neuron_type[n_idx] == 1:
                    ax.add_patch(patches.Circle((c, r), 0.38, facecolor="none", edgecolor="black", lw=0.95, zorder=2.8))
                ax.add_patch(patches.Circle((c, r), 0.30, facecolor="white", edgecolor="black", lw=0.72, zorder=3))
                ax.text(c, r, str(n_idx), fontsize=4.4, ha="center", va="center", color="black", zorder=4)

    ax.set_xticks(range(5))
    ax.set_xticklabels(["X=5.5", "X=6.5", "X=7.5", "X=8.5", "X=9.5"], fontsize=5.3)
    ax.set_yticks(range(16))
    ax.set_yticklabels([f"R{r} (Y={r})" for r in range(16)], fontsize=5.2)
    ax.set_ylabel("VENTRAL CHASSIS ROWS (Y=0..15, Z=-1.0)", fontsize=6.3, fontweight="bold", labelpad=6)

    tab_ax = fig.add_axes([0.035, 0.040, 0.93, 0.285])
    tab_ax.axis("off")
    table_data = [["Domain", "ID", "Rows", "Nodes (Cnt)", "Ventral Midline Role & Exact Landmarks"]]
    for name, (r0, r1), _, _, _, role in mid_domains:
        d_idx = bp.domain_name_to_idx[name]
        nodes = bp.named_domains[name]
        r_s = f"R{r0}..{r1}" if r0 != r1 else f"R{r0}"
        table_data.append([name, f"D{d_idx:02d}", r_s, f"{min(nodes)}..{max(nodes)} ({len(nodes)})", role])

    table = tab_ax.table(cellText=table_data, loc="upper center", cellLoc="left",
                         colWidths=[0.140, 0.045, 0.065, 0.145, 0.605])
    table.auto_set_font_size(False)
    table.set_fontsize(5.3)
    table.scale(1.0, 1.42)
    _style_table(table)

    _draw_footer(fig, "SHEET 5 OF 6")
    fname = os.path.join(out_dir, "card_midline_domain_map.png")
    fig.savefig(fname, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"  ✓ Saved sheet: {fname}")
    return fname


def _render_cerebellar_sheet(bp: OrganismBlueprint, out_dir: str):
    """Sheet 6 of 6: CARD_CB (64 neurons, 12 domains) + Complete v11 Option A Summary Table."""
    grid = np.zeros((4, 16), dtype=int)
    for z_idx, base in enumerate([1072, 1056, 1040, 1024]):
        for c in range(16):
            grid[z_idx, c] = base + c
    labels = bp.get_node_labels()

    fig = plt.figure(figsize=(8.5, 11), dpi=300)
    fig.patch.set_facecolor("white")

    plt.suptitle("ALIFE NEURO-GLIAL ENGINE v11 — PRINTABLE BRAIN ARCHITECTURE MAP",
                 fontsize=11.2, fontweight="bold", fontfamily="sans-serif", y=0.980)
    plt.figtext(0.5, 0.957,
                "SHEET 6 OF 6: [CARD_CB] CEREBELLAR FORWARD-MODEL CARD & v11 OPTION A SUMMARY",
                fontsize=9.4, fontweight="bold", ha="center")
    plt.figtext(0.5, 0.941,
                "Architecture: 16 Cols × 4 Laminar Rows (64 Neurons, 12 Domains) | SOUTH SLOT BUS (16 PINS, Y=15)",
                fontsize=7.5, ha="center", style="italic")
    plt.figtext(0.5, 0.927,
                "Bilateral Split: Lateral Hemispheres (C0..5 HEMI_L=24 | C10..15 HEMI_R=24) + Unpaired Midline Vermis (C6..9 MIDLINE=16)",
                fontsize=7.0, ha="center", color="#222222")

    ax = fig.add_axes([0.14, 0.68, 0.72, 0.21])
    ax.set_facecolor("white")
    ax.set_xlim(-0.5, 15.5)
    ax.set_ylim(3.5, -0.5)

    cb_domains = [
        ("CB_PURKINJE_ALDOC_L", 0, (0, 5), "#EAEAEA", "//", "HEMI_L"),
        ("CB_VERMIS_ALDOC", 0, (6, 9), "#DFDFDF", "//", "MIDLINE"),
        ("CB_PURKINJE_ALDOC_R", 0, (10, 15), "#EAEAEA", "//", "HEMI_R"),
        ("CB_PURKINJE_PLCB4_L", 1, (0, 5), "white", "\\\\", "HEMI_L"),
        ("CB_VERMIS_PLCB4", 1, (6, 9), "#F2F2F2", "\\\\", "MIDLINE"),
        ("CB_PURKINJE_PLCB4_R", 1, (10, 15), "white", "\\\\", "HEMI_R"),
        ("CB_GRANULAR_L", 2, (0, 5), "#F7F7F7", "..", "HEMI_L"),
        ("CB_VERMIS_GRANULAR", 2, (6, 9), "#ECECEC", "..", "MIDLINE"),
        ("CB_GRANULAR_R", 2, (10, 15), "#F7F7F7", "..", "HEMI_R"),
        ("CB_NUCLEI_L", 3, (0, 5), "white", "", "HEMI_L"),
        ("CB_VERMIS_NUCLEI", 3, (6, 9), "#E8E8E8", "xx", "MIDLINE"),
        ("CB_NUCLEI_R", 3, (10, 15), "white", "", "HEMI_R"),
    ]

    for _, row_i, (c0, c1), fill, hatch, _ in cb_domains:
        ax.add_patch(patches.Rectangle(
            (c0 - 0.45, row_i - 0.45), (c1 - c0 + 1) - 0.1, 0.90,
            facecolor=fill, hatch=hatch, edgecolor="black", lw=1.35, zorder=1
        ))

    ax.axvline(5.5, color="black", lw=1.8, zorder=2.4)
    ax.axvline(9.5, color="black", lw=1.8, zorder=2.4)
    ax.text(2.5, -0.58, "LATERAL HEMI_L (C0..5 · 24)", fontsize=5.8, fontweight="bold", ha="center", va="bottom")
    ax.text(7.5, -0.58, "MIDLINE VERMIS (C6..9 · 16)", fontsize=5.8, fontweight="bold", ha="center", va="bottom")
    ax.text(12.5, -0.58, "LATERAL HEMI_R (C10..15 · 24)", fontsize=5.8, fontweight="bold", ha="center", va="bottom")

    for g in range(17):
        ax.axvline(g - 0.5, color="#D0D0D0", lw=0.45, ls=":", zorder=2)
    for g in range(5):
        ax.axhline(g - 0.5, color="#D0D0D0", lw=0.45, ls=":", zorder=2)

    cb_short = {
        "IO_CLIMBING_L": "IO_CF_L", "IO_CLIMBING_R": "IO_CF_R",
        "VESTIB_PROPRIO_L": "VEST_L", "VESTIB_PROPRIO_R": "VEST_R",
    }

    for r in range(4):
        for c in range(16):
            n_idx = grid[r, c]
            lbl_text = labels.get(n_idx, None)
            if lbl_text is not None:
                ax.add_patch(patches.Circle((c, r), 0.37, facecolor="black", edgecolor="black", lw=1.0, zorder=3))
                ax.text(c, r, str(n_idx), fontsize=4.4, fontweight="bold", ha="center", va="center", color="white", zorder=4)
                ax.text(c, r - 0.45, cb_short.get(lbl_text, lbl_text), fontsize=3.8, fontweight="bold",
                        ha="center", va="bottom", bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="black", lw=0.4), zorder=5)
            else:
                ax.add_patch(patches.Circle((c, r), 0.31, facecolor="white", edgecolor="black", lw=0.75, zorder=3))
                ax.text(c, r, str(n_idx), fontsize=4.4, ha="center", va="center", color="black", zorder=4)

    ax.set_xticks(range(16))
    ax.set_xticklabels([f"C{c}" for c in range(16)], fontsize=5.4)
    ax.set_yticks(range(4))
    ax.set_yticklabels(["Z=4 ALDOC+", "Z=3 PLCB4+", "Z=2 UBC/GR", "Z=1 DCN/IO"], fontsize=5.6)

    ax.add_patch(patches.Rectangle((-0.45, 3.92), 15.9, 0.42, facecolor="#F0F0F0", edgecolor="black", lw=1.2, zorder=2, clip_on=False))
    for p in range(16):
        ax.add_patch(patches.Rectangle((p - 0.25, 3.98), 0.5, 0.30, facecolor="black", edgecolor="black", zorder=3, clip_on=False))
        ax.text(p, 4.13, f"{p}", fontsize=4.1, color="white", ha="center", va="center", fontweight="bold", zorder=4, clip_on=False)
    ax.text(7.5, 4.46, "▲ 16-PIN SOUTH SLOT BUS (MATES WITH MOTHERBOARD Y=15.0) ▲", fontsize=6.0, fontweight="bold", ha="center", va="top", clip_on=False)

    tab1 = fig.add_axes([0.035, 0.335, 0.93, 0.280])
    tab1.axis("off")
    cb_rows = [["Domain", "ID", "Hemi", "Z / Cols", "Nodes (Cnt)", "Biophysics & Forward-Model Role"]]
    cb_roles = {
        "ALDOC": "Purkinje Dual-Spike (Type 11, -1.0) — Zebrin II+, EAAT4 Sink, LTD-Resistant",
        "PLCB4": "Purkinje Dual-Spike (Type 11, -1.0) — High PF-CF Conjunctive LTD Sensitivity",
        "GRANULAR": "UBC Temporal Basis (Type 10, +1.0) — ON/OFF UBCs + 1.4× nNOS Retrograde NO",
        "NUCLEI": "DCN Comparator (Type 12, +1.0; Rule 13) + Climbing Fiber",
        "VERMIS_NUCLEI": "Midline Vestibular/DCN Hub — VESTIB_PROPRIO_L (#1030), VESTIB_PROPRIO_R (#1033)",
    }
    for name, row_i, (c0, c1), _, _, hemi in cb_domains:
        d_idx = bp.domain_name_to_idx[name]
        nodes = bp.named_domains[name]
        z_val = 4 - row_i
        if name == "CB_VERMIS_NUCLEI": role = cb_roles["VERMIS_NUCLEI"]
        elif "ALDOC" in name: role = cb_roles["ALDOC"]
        elif "PLCB4" in name: role = cb_roles["PLCB4"]
        elif "GRANULAR" in name: role = cb_roles["GRANULAR"]
        else:
            cf_tag = " | IO_CLIMBING_L (#1029)" if name.endswith("_L") else " | IO_CLIMBING_R (#1034)"
            role = cb_roles["NUCLEI"] + cf_tag
        cb_rows.append([name, f"D{d_idx:02d}", hemi, f"Z={z_val} C{c0}..{c1}", f"{min(nodes)}..{max(nodes)} ({len(nodes)})", role])

    t1 = tab1.table(cellText=cb_rows, loc="upper center", cellLoc="left",
                    colWidths=[0.175, 0.042, 0.072, 0.095, 0.125, 0.491])
    t1.auto_set_font_size(False)
    t1.set_fontsize(5.0)
    t1.scale(1.0, 1.12)
    _style_table(t1)

    fig.text(0.035, 0.300, "BLUEPRINT v11 (OPTION A) HEMISPHERIC SPLIT & VENTRAL MIDLINE SPECIFICATION",
             fontsize=7.2, fontweight="bold", va="bottom", ha="left")
    tab2 = fig.add_axes([0.035, 0.040, 0.93, 0.255])
    tab2.axis("off")
    summary_rows = [
        ["Subsystem / Rule", "v11 Option A Specification & Exact Constants"],
        ["6-Card Accounting (1,168 N / 47 D)", "HEMISPHERE_L: 18 domains, 536 nodes (Core 1) | HEMISPHERE_R: 18 domains, 536 nodes (Core 2) | MIDLINE_HUB: 11 domains, 96 nodes (Core 3)"],
        ["Pure Bilateral MB + Ventral Midline", "MOTHERBOARD (Z=0): 100% Bilateral 8L/8R (128+128) | CARD_MIDLINE (Z=-1, X=5.5..9.5): 80 Ventral Midline nodes w/ vertical through-board vias"],
        ["Bilateral Genetic Mirroring", "bilateral_mirror = true — Exact mirror parity of neuron_type, node_signs & profiles across all 18 paired L/R domains + equidistant midline"],
        ["Callosal Latency (tau_callosum)", "General L↔R WM: tau_callosum = 2 (3 frames ≈ 50 ms) | Splenial Seam & GEN3 IHI: tau_callosum_fast = 1 (2 frames ≈ 33 ms) | Local/Midline: 0"],
        ["Rule 1 Allometric Detour", "Virtual commissural distance penalty: +4.0 general L↔R | +1.0 myelinated splenial visual vertical-meridian seam | abs(z) ventral vias"],
        ["Rule 14a SC Ecological Crossing", "mSC Defense (upper): Uncrossed (mSC_L → mSC_pm_L → OUT_L, no bite) | lSC Prey (lower): Crossed (lSC_L → lSC_pm_R → OUT_R + OUT_BITE)"],
        ["Rules 14b–14c Midline Ratchets", "Splenial V1/SSC Seam px∈{6,7}↔{0,1} (|dpy|≤1) | Robo3.2 Olf Exc↔Exc Blocked | CORE1/2 Severed, CORE3 VHC/DHC | LHbM_L/R → IPN (d=2.50 eq)"],
        ["Slow Metabotropic GABA-B IHI", "gaba_b_clamp[N] (decay ×0.85) recruited by contralateral CC-Parv GABA & GEN3 bursts; attenuates apical drive & dendritic Ca²⁺"],
        ["Plastic Fibrous Syncytium & USWS", "4 transcallosal fibrous bridges (V1, OLF, CORE3, AMYGDALA; w0=0.60) + vlpo_state[3/4] USWS:L/R (strictly bilateral REM) | 0 isolated domains"],
    ]
    t2 = tab2.table(cellText=summary_rows, loc="lower center", cellLoc="left", colWidths=[0.24, 0.76])
    t2.auto_set_font_size(False)
    t2.set_fontsize(5.05)
    t2.scale(1.0, 1.22)
    _style_table(t2, header_color="#D8D8D8")

    _draw_footer(fig, "SHEET 6 OF 6")
    fname = os.path.join(out_dir, "card_cb_domain_map.png")
    fig.savefig(fname, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"  ✓ Saved sheet: {fname}")
    return fname


def generate_printouts(blueprint_path="species_org_v11.json"):
    print(f"📄 Loading blueprint: {blueprint_path}...")
    with open(blueprint_path) as f:
        spec = json.load(f)
    bp = OrganismBlueprint(spec)

    out_dir = os.path.abspath("printouts")
    os.makedirs(out_dir, exist_ok=True)

    generated_files = [
        _render_visual_sandwich_sheet(bp, "L", out_dir),
        _render_visual_sandwich_sheet(bp, "R", out_dir),
        _render_cog_dg_sheet(bp, out_dir),
        _render_motherboard_sheet(bp, out_dir),
        _render_midline_ventral_sheet(bp, out_dir),
        _render_cerebellar_sheet(bp, out_dir),
    ]

    pdf_path = os.path.join(out_dir, "astrocyte_domain_maps_all_cards.pdf")
    with PdfPages(pdf_path) as pdf:
        for img_path in generated_files:
            img = mpimg.imread(img_path)
            fig = plt.figure(figsize=(8.5, 11), dpi=300)
            ax = fig.add_axes([0, 0, 1, 1])
            ax.imshow(img)
            ax.axis("off")
            pdf.savefig(fig, dpi=300)
            plt.close(fig)

    print(f"  ✓ Compiled 6-page PDF: {pdf_path}")
    print("✨ All v11 Option A printouts generated successfully.")
    return generated_files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ALIFE v11 Option A Domain Maps Printout Generator")
    parser.add_argument("--species", default="species_org_v11.json", help="Path to species JSON blueprint")
    args = parser.parse_args()
    generate_printouts(args.species)
