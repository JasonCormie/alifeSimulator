#!/home/jason/.venvs/worm/bin/python
"""
ALIFE Neuro-Glial Architecture Printout Generator (Blueprint v12 — Full Neuro-Glial Cognition 2.5D)
Generates high-contrast, publication-grade black & white printable 300-DPI domain maps
for all 7 physical 2.5D cards (1,360 neurons, 75 astrocyte domains, 42 physio_dna genes):
  Sheet 1: CARD_VIS_L   (8x8x4 Left Retino-Tectal Laminar Sandwich, 256 nodes)
  Sheet 2: CARD_VIS_R   (8x8x4 Right Retino-Tectal Laminar Sandwich, 256 nodes)
  Sheet 3: CARD_COG_DG  (16x7x3 Bilateral Hippocampal Spatial Loop Sandwich, 256 nodes, 16 domains)
  Sheet 4: MOTHERBOARD  (16x16 Pure Bilateral 8-West L / 8-East R Chassis, 256 nodes, 14 domains)
  Sheet 5: CARD_MIDLINE (5x16 Ventral Sub-Motherboard Midline Hub Z=-1.0, 80 nodes, 7 domains)
  Sheet 6: CARD_PFC_BG  (16x12 Dorsal Mezzanine PFC / Thalamus / BG / CTA / Grip Z=+1.0, 192 nodes, 18 domains)
  Sheet 7: CARD_CB      (16x4 Bilateral Cerebellum + Midline Vermis, 64 nodes, 12 domains + v12 Summary)
plus a combined 7-page printable PDF.

Usage:
    python3 generate_printouts.py [--species species_org_v12.json]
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
        "100% B&W Print | Filled Black = Labeled Sensor/Intero/Motor | Double Ring = Splenial/WM"
    )
    fig.text(0.035, 0.010, left_note, fontsize=5.3, style="italic")
    fig.text(0.965, 0.010, f"{sheet_tag} | ALIFE v12 (7 Cards, 75 Domains, 1,360 N)", fontsize=5.3, ha="right", style="italic")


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

    plt.suptitle("ALIFE NEURO-GLIAL ENGINE v12 — PRINTABLE BRAIN ARCHITECTURE MAP",
                 fontsize=11.2, fontweight="bold", fontfamily="sans-serif", y=0.980)
    plt.figtext(0.5, 0.957,
                f"SHEET {sheet_num} OF 7: [{card_name}] {'LEFT' if is_left else 'RIGHT'} RETINO-TECTAL 8×8×4 LAMINAR SANDWICH",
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

    _draw_footer(fig, f"SHEET {sheet_num} OF 7")
    fname = os.path.join(out_dir, f"{card_name.lower()}_domain_map.png")
    fig.savefig(fname, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"  ✓ Saved sheet: {fname}")
    return fname


def _render_cog_dg_sheet(bp: OrganismBlueprint, out_dir: str):
    """Sheet 3 of 7: CARD_COG_DG v12 16-Domain Bilateral Hippocampal Spatial Loop (256 neurons: 512..767)."""
    grid = np.zeros((16, 16), dtype=int)
    cog_rows = [
        ("SUBICULUM", 0, 1, "Y=0, Z=6", "#E5E5E5", "..", "Subiculum Readout (Type 18) → mPFC/LS/NAc"),
        ("CA1",       1, 2, "Y=-1, Z=6..7", "#F4F4F4", "//", "CA1 Comparator (Type 17) — BTSP 2.5s (Gene 38)"),
        ("CA3",       3, 2, "Y=-2, Z=4..5", "#DCDCDC", "\\\\", "CA3 Autoassoc (Type 16) — VHC/DHC Bridge & SWR Replay"),
        ("MEC_GRID",  5, 2, "Y=-1, Z=4..5", "#EFEFEF", "xx", "MEC Grid Torus (Type 15) — Couey E–I (No E→E)"),
        ("POS_HD",    7, 1, "Y=0, Z=4", "#F8F8F8", "", "Postsubicular HD Ring (Type 14) — Cosine Heading"),
        ("CORE3",     8, 2, "Y=-2, Z=1..2", "#E2E2E2", "\\\\", "Hilar Mossy Cells (Type 4, EIF) — VHC/DHC Bridge"),
        ("CORE2",    10, 3, "Y=-1, Z=1..3", "#F6F6F6", "++", "abGC Granule Cells (Type 3) — Fissure Isolated"),
        ("CORE1",    13, 3, "Y=0, Z=1..3", "#EAEAEA", "..", "Mature DG Granule (Type 3, Zn2+) — Fissure Isolated"),
    ]
    for prefix, r0, r_cnt, _, _, _, _ in cog_rows:
        for suffix, c0 in (("_L", 0), ("_R", 8)):
            nodes = bp.named_domains.get(prefix + suffix, [])
            for k, n_idx in enumerate(nodes):
                grid[r0 + (k // 8), c0 + (k % 8)] = n_idx

    fig = plt.figure(figsize=(8.5, 11), dpi=300)
    fig.patch.set_facecolor("white")

    plt.suptitle("ALIFE NEURO-GLIAL ENGINE v12 — PRINTABLE BRAIN ARCHITECTURE MAP",
                 fontsize=11.2, fontweight="bold", fontfamily="sans-serif", y=0.980)
    plt.figtext(0.5, 0.957, "SHEET 3 OF 7: [CARD_COG_DG] 16-DOMAIN BILATERAL HIPPOCAMPAL SPATIAL LOOP",
                fontsize=9.4, fontweight="bold", ha="center")
    plt.figtext(0.5, 0.941,
                "Partitions: HEMISPHERE_L (C0..C7, 128) | Fissure X=7.5 | HEMISPHERE_R (C8..C15, 128) | NORTH SLOT BUS (16×7×3)",
                fontsize=7.2, ha="center", style="italic")
    plt.figtext(0.5, 0.927,
                "Blade Y=0: CORE1/PoS/SUB | Blade Y=-1: CORE2/MEC/CA1 | Blade Y=-2: CORE3/CA3 (Commissural VHC/DHC Bridges)",
                fontsize=7.0, ha="center", color="#222222")

    ax = fig.add_axes([0.13, 0.435, 0.65, 0.455])
    ax.set_facecolor("white")
    ax.set_xlim(-0.5, 15.5)
    ax.set_ylim(15.5, -0.5)

    for prefix, r0, r_cnt, plane, fill, hatch, _ in cog_rows:
        r1 = r0 + r_cnt - 1
        for suffix, (c0, c1) in (("_L", (0, 7)), ("_R", (8, 15))):
            shade = fill if suffix == "_L" else ("#EDEDED" if fill == "#F4F4F4" else fill)
            ax.add_patch(patches.Rectangle(
                (c0 - 0.45, r0 - 0.45), (c1 - c0 + 1) - 0.1, (r1 - r0 + 1) - 0.1,
                facecolor=shade, hatch=hatch, edgecolor="black", lw=1.25, zorder=1
            ))
        ym = (r0 + r1) / 2.0
        tag_extra = " ★" if prefix in ("CA3", "CORE3") else ""
        ax.text(15.70, ym, f"◀ {prefix}{tag_extra} [{plane}]", fontsize=5.0, fontweight="bold", va="center")

    ax.axvline(7.42, color="black", lw=1.5, zorder=2.6)
    ax.axvline(7.58, color="black", lw=1.5, zorder=2.6)
    ax.text(3.5, -0.60, "HEMISPHERE_L (X=0..7)", fontsize=6.0, fontweight="bold", ha="center", va="bottom")
    ax.text(11.5, -0.60, "HEMISPHERE_R (X=8..15)", fontsize=6.0, fontweight="bold", ha="center", va="bottom")
    for yc_lbl, txt_c in ((3.5, "CA3 BRIDGE"), (8.5, "VHC/DHC")):
        ax.text(7.5, yc_lbl, txt_c, fontsize=4.0, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="square,pad=0.10", fc="white", ec="black", lw=0.7), zorder=6)

    for g in range(17):
        ax.axvline(g - 0.5, color="#D0D0D0", lw=0.45, ls=":", zorder=2)
        ax.axhline(g - 0.5, color="#D0D0D0", lw=0.45, ls=":", zorder=2)

    for r in range(16):
        for c in range(16):
            n_idx = grid[r, c]
            if bp.neuron_type[n_idx] == 1:
                ax.add_patch(patches.Circle((c, r), 0.39, facecolor="none", edgecolor="black", lw=0.95, zorder=2.8))
            ax.add_patch(patches.Circle((c, r), 0.30, facecolor="white", edgecolor="black", lw=0.70, zorder=3))
            ax.text(c, r, str(n_idx), fontsize=4.3, ha="center", va="center", color="black", zorder=4)

    ax.set_xticks(range(16))
    ax.set_xticklabels([f"C{c}" for c in range(16)], fontsize=5.1)
    ax.set_yticks(range(16))
    row_labels = [
        "R0 SUB", "R1 CA1", "R2 CA1", "R3 CA3", "R4 CA3",
        "R5 MEC", "R6 MEC", "R7 PoS", "R8 C3", "R9 C3",
        "R10 C2", "R11 C2", "R12 C2", "R13 C1", "R14 C1", "R15 C1",
    ]
    ax.set_yticklabels(row_labels, fontsize=4.9)
    ax.set_ylabel("UNROLLED 16-DOMAIN STACK (3 PARALLEL BLADES)", fontsize=6.0, fontweight="bold", labelpad=5)

    ax.add_patch(patches.Rectangle((-0.45, 16.05), 15.9, 0.65, facecolor="#F0F0F0", edgecolor="black", lw=1.2, zorder=2, clip_on=False))
    for p in range(16):
        ax.add_patch(patches.Rectangle((p - 0.25, 16.15), 0.5, 0.45, facecolor="black", edgecolor="black", zorder=3, clip_on=False))
        ax.text(p, 16.37, f"{p}", fontsize=4.2, color="white", ha="center", va="center", fontweight="bold", zorder=4, clip_on=False)
    ax.text(7.5, 16.90, "▲ 16-PIN EDGE CONNECTOR BUS (NORTH SLOT BUS — MATES WITH MOTHERBOARD Y=0) ▲",
            fontsize=5.8, fontweight="bold", ha="center", va="top", clip_on=False)

    tab_ax = fig.add_axes([0.030, 0.036, 0.94, 0.345])
    tab_ax.axis("off")
    table_data = [["Domain", "ID", "Hemi", "Cols", "Plane", "Nodes (Cnt)", "Biophysics & Spatial Loop Role (★ = Fibrous Bridge)"]]
    for prefix, r0, r_cnt, plane, _, _, role in cog_rows:
        for suffix, hemi, c_str in (("_L", "HEMI_L", "C0..C7"), ("_R", "HEMI_R", "C8..C15")):
            d_name = prefix + suffix
            d_idx = bp.domain_name_to_idx[d_name]
            nodes = bp.named_domains[d_name]
            table_data.append([d_name, f"D{d_idx:02d}", hemi, c_str, plane, f"{min(nodes)}..{max(nodes)} ({len(nodes)})", role])

    table = tab_ax.table(cellText=table_data, loc="upper center", cellLoc="left",
                         colWidths=[0.130, 0.044, 0.068, 0.068, 0.110, 0.125, 0.455])
    table.auto_set_font_size(False)
    table.set_fontsize(4.8)
    table.scale(1.0, 1.07)
    _style_table(table)

    _draw_footer(fig, "SHEET 3 OF 7")
    fname = os.path.join(out_dir, "card_cog_dg_domain_map.png")
    fig.savefig(fname, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"  ✓ Saved sheet: {fname}")
    return fname


def _render_motherboard_sheet(bp: OrganismBlueprint, out_dir: str):
    """Sheet 4 of 7: MOTHERBOARD (16x16 PURE BILATERAL Subcortical Chassis, 256 neurons: 768..1023, 14 domains)."""
    grid = np.zeros((16, 16), dtype=int)
    for n in range(768, 1024):
        off = n - 768
        grid[off // 16, off % 16] = n
    labels = bp.get_node_labels()

    fig = plt.figure(figsize=(8.5, 11), dpi=300)
    fig.patch.set_facecolor("white")

    plt.suptitle("ALIFE NEURO-GLIAL ENGINE v12 — PRINTABLE BRAIN ARCHITECTURE MAP",
                 fontsize=11.2, fontweight="bold", fontfamily="sans-serif", y=0.980)
    plt.figtext(0.5, 0.957,
                "SHEET 4 OF 7: [MOTHERBOARD] PURE BILATERAL CHASSIS (8-WEST L | 8-EAST R, 14 DOMAINS)",
                fontsize=9.4, fontweight="bold", ha="center")
    plt.figtext(0.5, 0.941,
                "6-PORT HOST: N (COG_DG) | W (VIS_L) | E (VIS_R) | S (CARD_CB) | DORSAL (PFC_BG Z=+1) | VENTRAL (MIDLINE Z=-1)",
                fontsize=7.0, ha="center", style="italic")
    plt.figtext(0.5, 0.927,
                "Z = 0.0 (r_max = 3.2) | BLA Rspo2+/Ppp1r1b+/VIP+/ITC Subtypes | Stereo Thermal & Dual-Channel OR1/OR2 Olfaction",
                fontsize=6.9, ha="center", color="#222222")

    ax = fig.add_axes([0.16, 0.455, 0.67, 0.425])
    ax.set_facecolor("white")
    ax.set_xlim(-0.5, 15.5)
    ax.set_ylim(15.5, -0.5)

    rect_domains = [
        ("THERMAL_L", (0, 1), (0, 3), "#F8F8F8", "", "HEMI_L", "West Stereo Thermal (8): Cold (#769), Hot (#770) — ±90° Lateral + Huddling"),
        ("AMYGDALA_L", (0, 2), (4, 7), "#EAEAEA", "//", "HEMI_L", "Left BLA/CeA (12): Rspo2+/Ppp1r1b+/VIP+/ITCdm/vm; BLA_L(#789), CeA_L(#790)"),
        ("AMYGDALA_R", (0, 2), (8, 11), "#E2E2E2", "//", "HEMI_R", "Right BLA/CeA (12): Rspo2+/Ppp1r1b+/VIP+/ITCdm/vm; CeA_R(#793), BLA_R(#794)"),
        ("THERMAL_R", (0, 1), (12, 15), "#F8F8F8", "", "HEMI_R", "East Stereo Thermal (8): Hot (#781), Cold (#782) — ±90° Lateral + Huddling"),
        ("OLFACTORY_L", (2, 5), (0, 3), "white", "\\\\", "HEMI_L", "West Olf (16, OR1/OR2 CTA): Bird(#801), Bots(#802), Food_1/2(#833,#834)"),
        ("HABENULA_L", (3, 5), (4, 7), "#DCDCDC", "++", "HEMI_L", "Left LHb (12, Type 9 VGLUT2+): LHbL_L(#837), LHbM_L(#838) → IPN (d=2.50)"),
        ("HABENULA_R", (3, 5), (8, 11), "#D4D4D4", "++", "HEMI_R", "Right LHb (12, Type 9 VGLUT2+): LHbM_R(#841), LHbL_R(#842) → IPN (d=2.50)"),
        ("OLFACTORY_R", (2, 5), (12, 15), "white", "\\\\", "HEMI_R", "East Olf (16, OR1/OR2 CTA): Bots(#813), Bird(#814), Food_2/1(#845,#846)"),
        ("GEN3_L", (6, 11), (0, 7), "#F2F2F2", "", "HEMI_L", "Left SC Premotor (48: 24 mSC Uncrossed / 24 lSC Crossed); Fast IHI tau=1"),
        ("GEN3_R", (6, 11), (8, 15), "#EBEBEB", "", "HEMI_R", "Right SC Premotor (48: 24 mSC Uncrossed / 24 lSC Crossed); Fast IHI tau=1"),
        ("SPINAL_REFLEX_L", (12, 13), (0, 7), "white", "//", "HEMI_L", "Left Reflex Arc (16, V0d/dI6 CINs): TOUCH_L(#961), PAIN_L(#962)"),
        ("SPINAL_REFLEX_R", (12, 13), (8, 15), "white", "//", "HEMI_R", "Right Reflex Arc (16, V0d/dI6 CINs): PAIN_R(#973), TOUCH_R(#974)"),
        ("OUT_L", (14, 15), (0, 7), "#DEDEDE", "", "HEMI_L", "Left Motor Pool (16, 70% Inh + RC #993,#1009): OUT_L_1(#994), OUT_L_2(#1010)"),
        ("OUT_R", (14, 15), (8, 15), "#D8D8D8", "", "HEMI_R", "Right Motor Pool (16, 70% Inh + RC #1006,#1022): OUT_R_1(#1005), OUT_R_2(#1021)"),
    ]

    for _, (r0, r1), (c0, c1), fill, hatch, _, _ in rect_domains:
        ax.add_patch(patches.Rectangle(
            (c0 - 0.45, r0 - 0.45), (c1 - c0 + 1) - 0.1, (r1 - r0 + 1) - 0.1,
            facecolor=fill, hatch=hatch, edgecolor="black", lw=1.35, zorder=1
        ))

    ax.axvline(7.42, color="black", lw=1.6, zorder=2.5)
    ax.axvline(7.58, color="black", lw=1.6, zorder=2.5)
    ax.add_patch(patches.Rectangle((5.0, -0.42), 5.0, 15.84, facecolor="none", edgecolor="#555555", lw=1.0, ls="--", zorder=2.3))
    ax.add_patch(patches.Rectangle((-0.42, -0.42), 15.84, 11.84, facecolor="none", edgecolor="#333333", lw=0.9, ls="-.", zorder=2.2))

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

    ax.text(7.5, -1.16, "▲ NORTH SLOT BUS (16 PINS) ➔ CARD_COG_DG (16×7×3) ▲", fontsize=5.8, fontweight="bold", ha="center", va="bottom")
    ax.text(-2.05, 7.5, "◄ WEST SLOT BUS (16 PINS)\n(CARD_VIS_L 8×8×4)", fontsize=5.3, fontweight="bold", ha="center", va="center", rotation=90)
    ax.text(17.55, 7.5, "EAST SLOT BUS (16 PINS) ►\n(CARD_VIS_R 8×8×4)", fontsize=5.3, fontweight="bold", ha="center", va="center", rotation=270)
    ax.text(7.5, 16.38, "▼ SOUTH: CARD_CB | DASH-DOT (R0..11): DORSAL CARD_PFC_BG (Z=+1) | DASHED (X=5.5..9.5): VENTRAL MIDLINE (Z=-1) ▼",
            fontsize=4.9, fontweight="bold", ha="center", va="top")

    tab_ax = fig.add_axes([0.030, 0.035, 0.94, 0.370])
    tab_ax.axis("off")
    table_data = [["Domain", "ID", "Hemi", "Grid", "Cnt", "Functional Role, Subtypes & Labeled Landmarks"]]
    for name, (r0, r1), (c0, c1), _, _, hemi, role in rect_domains:
        d_idx = bp.domain_name_to_idx[name]
        cnt = len(bp.named_domains[name])
        table_data.append([name, f"D{d_idx:02d}", hemi, f"R{r0}..{r1} C{c0}..{c1}", str(cnt), role])

    table = tab_ax.table(cellText=table_data, loc="upper center", cellLoc="left",
                         colWidths=[0.135, 0.042, 0.068, 0.115, 0.040, 0.600])
    table.auto_set_font_size(False)
    table.set_fontsize(5.0)
    table.scale(1.0, 1.18)
    _style_table(table)

    _draw_footer(fig, "SHEET 4 OF 7")
    fname = os.path.join(out_dir, "motherboard_domain_map.png")
    fig.savefig(fname, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"  ✓ Saved sheet: {fname}")
    return fname


def _render_midline_ventral_sheet(bp: OrganismBlueprint, out_dir: str):
    """Sheet 5 of 7: CARD_MIDLINE Ventral Sub-Motherboard Unpaired Midline Hub (5x16 = 80 nodes: 1088..1167, Z=-1.0)."""
    grid = np.zeros((16, 5), dtype=int)
    for n in range(1088, 1168):
        off = n - 1088
        grid[off // 5, off % 5] = n
    labels = bp.get_node_labels()

    fig = plt.figure(figsize=(8.5, 11), dpi=300)
    fig.patch.set_facecolor("white")

    plt.suptitle("ALIFE NEURO-GLIAL ENGINE v12 — PRINTABLE BRAIN ARCHITECTURE MAP",
                 fontsize=11.2, fontweight="bold", fontfamily="sans-serif", y=0.980)
    plt.figtext(0.5, 0.957,
                "SHEET 5 OF 7: [CARD_MIDLINE] VENTRAL SUB-MOTHERBOARD MIDLINE HUB (Z = -1.0)",
                fontsize=9.5, fontweight="bold", ha="center")
    plt.figtext(0.5, 0.941,
                "Partition: MIDLINE_HUB (Core 3) | 5 Cols × 16 Rows (80 Neurons, 7 Domains) | DIRECT VERTICAL THROUGH-BOARD VIAS",
                fontsize=7.3, ha="center", style="italic")
    plt.figtext(0.5, 0.927,
                "X ∈ {5.5, 6.5, 7.5, 8.5, 9.5}, Y = 0..15, Z = -1.0 | Exact Centerline X = 7.5 Guarantees Equidistant L/R Wiring",
                fontsize=7.0, ha="center", color="#222222")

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
         "Mandibular Pool (10, 56% Inh, No RC): OUT_BITE(#1160) — MesV Grip & Nut Cracking"),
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

    _draw_footer(fig, "SHEET 5 OF 7")
    fname = os.path.join(out_dir, "card_midline_domain_map.png")
    fig.savefig(fname, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"  ✓ Saved sheet: {fname}")
    return fname


def _render_pfc_bg_sheet(bp: OrganismBlueprint, out_dir: str):
    """Sheet 6 of 7: CARD_PFC_BG Dorsal Mezzanine (16x12 = 192 nodes: 1168..1359, Z=+1.0, 18 domains)."""
    grid = np.zeros((12, 16), dtype=int)
    for n in range(1168, 1360):
        c = int(round(float(bp.node_coords_3d[n, 0])))
        r = int(round(float(bp.node_coords_3d[n, 1])))
        if 0 <= r < 12 and 0 <= c < 16:
            grid[r, c] = n

    pfc_rows = [
        ("MPFC",            0, 2, "white",   "",    "mPFC Persistent (Type 19) — PL(0..5) / IL(6..11) / PV(12..15) · GluN2B WM (Gene 40)"),
        ("MD_THALAMUS",     2, 1, "#F0F0F0", "//",  "MD Thalamic Relay (Type 20) — Reciprocal mPFC↔MD Delay Loop"),
        ("LATERAL_SEPTUM",  3, 1, "#E6E6E6", "\\\\", "Lateral Septum (Type 0, GABA) — Contextual Freeze Gate"),
        ("STRIATUM_D1",     4, 2, "#F5F5F5", "..",  "Direct-Pathway D1 MSNs (Type 21, GABA) — Go / Reward & eCB-LTD"),
        ("STRIATUM_D2",     6, 2, "#EAEAEA", "xx",  "Indirect-Pathway D2 MSNs (Type 22, GABA) — No-Go / Aversion LTP"),
        ("STRIATUM_TS",     8, 1, "#DCDCDC", "++",  "Tail-of-Striatum MSNs (Type 23, GABA) — Threat Novelty & Avoidance"),
        ("BG_GATING",       9, 1, "#E2E2E2", "//",  "SNr_MD / SNr_LSC_ORO / VP_VGLUT2 / STN (Type 24) — Action Gate"),
        ("INSULA_PBN",     10, 1, "#F4F4F4", "",    "aIC_GUST (0..3) / elPBN_CGRP (4..5) / Inh (6..7) (Type 25) — CTA (Gene 41)"),
        ("TRIGEMINAL_GRIP", 11, 1, "#D8D8D8", "\\\\", "MesV / Su5 / Sup5Phox2b / ZIm_TAC1 (Type 26) — Jaw Grip Servo (cb[14])"),
    ]

    fig = plt.figure(figsize=(8.5, 11), dpi=300)
    fig.patch.set_facecolor("white")

    plt.suptitle("ALIFE NEURO-GLIAL ENGINE v12 — PRINTABLE BRAIN ARCHITECTURE MAP",
                 fontsize=11.2, fontweight="bold", fontfamily="sans-serif", y=0.980)
    plt.figtext(0.5, 0.957,
                "SHEET 6 OF 7: [CARD_PFC_BG] DORSAL MEZZANINE PFC, THALAMUS, BASAL GANGLIA, CTA & GRIP",
                fontsize=9.2, fontweight="bold", ha="center")
    plt.figtext(0.5, 0.941,
                "16 Cols × 12 Rows (192 Neurons, 18 Domains) | Z = +1.0 | VERTICAL THROUGH-BOARD VIAS (OVER MOTHERBOARD R0..11)",
                fontsize=7.0, ha="center", style="italic")
    plt.figtext(0.5, 0.927,
                "HEMISPHERE_L (C0..C7, 96 Nodes) | Bilateral Midline Fissure X=7.5 | HEMISPHERE_R (C8..C15, 96 Nodes) | BBB Rules 19–22",
                fontsize=6.9, ha="center", color="#222222")

    ax = fig.add_axes([0.12, 0.495, 0.67, 0.390])
    ax.set_facecolor("white")
    ax.set_xlim(-0.5, 15.5)
    ax.set_ylim(11.5, -0.5)

    for prefix, r0, r_cnt, fill, hatch, _ in pfc_rows:
        r1 = r0 + r_cnt - 1
        for (c0, c1) in ((0, 7), (8, 15)):
            ax.add_patch(patches.Rectangle(
                (c0 - 0.45, r0 - 0.45), (c1 - c0 + 1) - 0.1, (r1 - r0 + 1) - 0.1,
                facecolor=fill, hatch=hatch, edgecolor="black", lw=1.25, zorder=1
            ))
        ym = (r0 + r1) / 2.0
        bridge_tag = " ★" if prefix == "MPFC" else ""
        ax.text(15.70, ym, f"◀ {prefix}{bridge_tag}", fontsize=5.1, fontweight="bold", va="center")

    ax.axvline(7.42, color="black", lw=1.5, zorder=2.6)
    ax.axvline(7.58, color="black", lw=1.5, zorder=2.6)
    ax.text(3.5, -0.58, "HEMISPHERE_L (X=0..7 · 96)", fontsize=5.9, fontweight="bold", ha="center", va="bottom")
    ax.text(11.5, -0.58, "HEMISPHERE_R (X=8..15 · 96)", fontsize=5.9, fontweight="bold", ha="center", va="bottom")

    for g in range(17):
        ax.axvline(g - 0.5, color="#D0D0D0", lw=0.45, ls=":", zorder=2)
    for g in range(13):
        ax.axhline(g - 0.5, color="#D0D0D0", lw=0.45, ls=":", zorder=2)

    for r in range(12):
        for c in range(16):
            n_idx = grid[r, c]
            if bp.neuron_type[n_idx] == 1:
                ax.add_patch(patches.Circle((c, r), 0.39, facecolor="none", edgecolor="black", lw=0.95, zorder=2.8))
            ax.add_patch(patches.Circle((c, r), 0.30, facecolor="white", edgecolor="black", lw=0.70, zorder=3))
            ax.text(c, r, str(n_idx), fontsize=4.2, ha="center", va="center", color="black", zorder=4)

    ax.set_xticks(range(16))
    ax.set_xticklabels([f"C{c}" for c in range(16)], fontsize=5.1)
    ax.set_yticks(range(12))
    ax.set_yticklabels([f"R{r} (Y={r})" for r in range(12)], fontsize=5.0)
    ax.set_ylabel("DORSAL MEZZANINE ROWS (Z=+1.0)", fontsize=6.0, fontweight="bold", labelpad=5)

    tab_ax = fig.add_axes([0.030, 0.035, 0.94, 0.415])
    tab_ax.axis("off")
    table_data = [["Domain", "ID", "Hemi", "Rows / Cols", "Nodes (Cnt)", "Biophysics, Subtypes & Circuit Role (★ = Fibrous Bridge)"]]
    for prefix, r0, r_cnt, _, _, role in pfc_rows:
        r_str = f"R{r0}..{r0 + r_cnt - 1}" if r_cnt > 1 else f"R{r0}"
        for suffix, hemi, c_str in (("_L", "HEMI_L", "C0..7"), ("_R", "HEMI_R", "C8..15")):
            d_name = prefix + suffix
            d_idx = bp.domain_name_to_idx[d_name]
            nodes = bp.named_domains[d_name]
            table_data.append([d_name, f"D{d_idx:02d}", hemi, f"{r_str} {c_str}", f"{min(nodes)}..{max(nodes)} ({len(nodes)})", role])

    table = tab_ax.table(cellText=table_data, loc="upper center", cellLoc="left",
                         colWidths=[0.155, 0.042, 0.064, 0.088, 0.125, 0.526])
    table.auto_set_font_size(False)
    table.set_fontsize(4.55)
    table.scale(1.0, 1.07)
    _style_table(table)

    _draw_footer(fig, "SHEET 6 OF 7")
    fname = os.path.join(out_dir, "card_pfc_bg_domain_map.png")
    fig.savefig(fname, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"  ✓ Saved sheet: {fname}")
    return fname


def _render_cerebellar_sheet(bp: OrganismBlueprint, out_dir: str):
    """Sheet 7 of 7: CARD_CB (64 neurons, 12 domains) + Complete v12 Summary Table."""
    grid = np.zeros((4, 16), dtype=int)
    for z_idx, base in enumerate([1072, 1056, 1040, 1024]):
        for c in range(16):
            grid[z_idx, c] = base + c
    labels = bp.get_node_labels()

    fig = plt.figure(figsize=(8.5, 11), dpi=300)
    fig.patch.set_facecolor("white")

    plt.suptitle("ALIFE NEURO-GLIAL ENGINE v12 — PRINTABLE BRAIN ARCHITECTURE MAP",
                 fontsize=11.2, fontweight="bold", fontfamily="sans-serif", y=0.980)
    plt.figtext(0.5, 0.957,
                "SHEET 7 OF 7: [CARD_CB] CEREBELLAR FORWARD MODEL & v12 ARCHITECTURE SUMMARY",
                fontsize=9.3, fontweight="bold", ha="center")
    plt.figtext(0.5, 0.941,
                "16 Cols × 4 Laminar Rows (64 Neurons, 12 Domains) | SOUTH SLOT BUS (16 PINS, Y=15) | NALCN / Syt7 / Sox14+ NO / PNN",
                fontsize=7.1, ha="center", style="italic")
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
        "GRANULAR": "UBC Temporal Basis (Type 10, +1.0) — ON-UBC mGluR1 Tail (×0.95/frame) + 1.4× nNOS",
        "NUCLEI": "DCN (Type 12, NALCN+0.42/Syt7, PNN p_struct=0.35) + Sox14+ NO → ipsi IO",
        "VERMIS_NUCLEI": "Midline Vestibular/DCN Hub — VESTIB_PROPRIO_L(#1030), VESTIB_PROPRIO_R(#1033)",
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
            cf_tag = " | IO_CLIMBING_L(#1029)" if name.endswith("_L") else " | IO_CLIMBING_R(#1034)"
            role = cb_roles["NUCLEI"] + cf_tag
        cb_rows.append([name, f"D{d_idx:02d}", hemi, f"Z={z_val} C{c0}..{c1}", f"{min(nodes)}..{max(nodes)} ({len(nodes)})", role])

    t1 = tab1.table(cellText=cb_rows, loc="upper center", cellLoc="left",
                    colWidths=[0.175, 0.042, 0.072, 0.095, 0.125, 0.491])
    t1.auto_set_font_size(False)
    t1.set_fontsize(5.0)
    t1.scale(1.0, 1.12)
    _style_table(t1)

    fig.text(0.035, 0.300, "BLUEPRINT v12 (7-CARD / 75-DOMAIN / 42-GENE) FULL ARCHITECTURE SUMMARY",
             fontsize=7.2, fontweight="bold", va="bottom", ha="left")
    tab2 = fig.add_axes([0.035, 0.040, 0.93, 0.255])
    tab2.axis("off")
    summary_rows = [
        ["Subsystem / Rule", "v12 Specification & Exact Constants"],
        ["7-Card Accounting (1,360 N / 75 D)", "HEMISPHERE_L: 32 domains, 632 nodes | HEMISPHERE_R: 32 domains, 632 nodes | MIDLINE_HUB: 11 domains, 96 nodes"],
        ["42-Gene Unified Genome", "physio_dna[0..41]: Genes 0..37 + Gene 38 (BTSP/M4), Gene 39 (SWR/p_struct), Gene 40 (mPFC-MD WM), Gene 41 (Aversion/CTA)"],
        ["27 Biophysics Profiles (0..26)", "Types 0..13 (incl. Renshaw) + Types 14..18 (PoS_HD/MEC/CA3/CA1/SUB) + Types 19..26 (mPFC/MD/D1/D2/TS/BG/CTA/Grip)"],
        ["Hippocampal Spatial Loop (CARD_COG_DG)", "4× zero-alloc fast micro-substep, Hasselmo M4 clamp, PV+ norm, 2.5s CA1/CA3 BTSP, SWR p_struct replay, zero-monoamine REM"],
        ["Dorsal Mezzanine (CARD_PFC_BG)", "Z=+1.0 vertical vias | mPFC↔MD GluN2B WM (Zone 3 flush) | Opponent D1/D2/TS & BLA | 15s delayed elPBN-CGRP CTA | MesV Grip"],
        ["Cerebellar Homeostasis (CARD_CB)", "NALCN/Syt7 DCN balance | Sox14+ NO → IO subtraction | PC→DCN p_struct=0.35 PNN shield | ON-UBC ×0.95/frame decay"],
        ["Priority 4 Ecological Enrichment", "T0 clean → T1 non-overlapping Hot/Cold → T2–3 rocks/patches → T4–5 15s toxic mimics/burrows → T5–6 pebbles & 1.75× nuts"],
        ["Multi-Fidelity Evolution & Lineage", "4-Island MF Racing (I0 25L / I1 12L / I2 21L / I3 12L) | 120L 2-stage Vault | Gold Double-Octagon HEROIC WINNER dot node"],
        ["Fibrous Syncytium & Callosal Rules", "6 transcallosal bridges (V1, OLF, CORE3, CA3, AMYGDALA, MPFC; w0=0.60) | tau_callosum=2, fast=1 | 0 isolated domains"],
    ]
    t2 = tab2.table(cellText=summary_rows, loc="lower center", cellLoc="left", colWidths=[0.26, 0.74])
    t2.auto_set_font_size(False)
    t2.set_fontsize(4.95)
    t2.scale(1.0, 1.22)
    _style_table(t2, header_color="#D8D8D8")

    _draw_footer(fig, "SHEET 7 OF 7")
    fname = os.path.join(out_dir, "card_cb_domain_map.png")
    fig.savefig(fname, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"  ✓ Saved sheet: {fname}")
    return fname


def generate_printouts(blueprint_path="species_org_v12.json"):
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
        _render_pfc_bg_sheet(bp, out_dir),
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

    print(f"  ✓ Compiled 7-page PDF: {pdf_path}")
    print("✨ All v12 printouts generated successfully.")
    return generated_files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ALIFE v12 Domain Maps Printout Generator")
    parser.add_argument("--species", default="species_org_v12.json", help="Path to species JSON blueprint")
    args = parser.parse_args()
    generate_printouts(args.species)
