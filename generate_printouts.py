#!/home/jason/.venvs/worm/bin/python
"""
ALIFE Neuro-Glial Architecture Printout Generator
Generates high-contrast, publication-grade black & white printable 300-DPI domain maps
for each card (Daughterboards and Motherboard) plus a combined multi-page PDF.

Usage:
    ~/.venvs/worm/bin/python generate_printouts.py [--species species_org_v10.json]
"""

import os
import sys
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

def generate_printouts(blueprint_path="species_org_v10.json"):
    print(f"📄 Loading blueprint: {blueprint_path}...")
    with open(blueprint_path) as f:
        spec = json.load(f)
    bp = OrganismBlueprint(spec)

    out_dir = os.path.abspath("printouts")
    os.makedirs(out_dir, exist_ok=True)
    art_dir = "/home/jason/.gemini/antigravity-ide/brain/bfa70111-b231-49c9-918e-7c797996cbd1"

    labels = bp.get_node_labels()

    # Build canonical 2D flat node coordinates for each card
    card_grids = {card: np.zeros((16, 16), dtype=int) for card in ['CARD_VIS_L', 'CARD_VIS_R', 'CARD_COG_DG', 'MOTHERBOARD']}
    for n in range(bp.num_neurons):
        if n < 256:
            card = 'CARD_VIS_L'
            r = n // 16
            c = n % 16
        elif n < 512:
            card = 'CARD_VIS_R'
            off = n - 256
            r = off // 16
            c = off % 16
        elif n < 768:
            card = 'CARD_COG_DG'
            if n >= 672:
                # CORE3 (Hilus, y=-1, z=1..6): middle rows 5..10
                off = n - 672
                r = 5 + (off // 16)
                c = off % 16
            elif n >= 592:
                # CORE2 (abGC, y=-2, z=1..5): top rows 0..4
                off = n - 592
                r = off // 16
                c = off % 16
            else:
                # CORE1 (Mature DG, y=0, z=1..5): bottom rows 11..15 adjacent to North bus
                off = n - 512
                r = 11 + (off // 16)
                c = off % 16
        elif n < 1024:
            card = 'MOTHERBOARD'
            off = n - 768
            r = off // 16
            c = off % 16
        else:
            continue
        card_grids[card][r, c] = n

    cpg_node = spec.get("anatomy", {}).get("interoception", {}).get("CPG_PACEMAKER", 856)

    card_meta = {
        "CARD_VIS_L": {
            "title": "SHEET 1 OF 4: [CARD_VIS_L] LEFT RETINO-TECTAL & VISUAL CORTEX",
            "bus": "WEST SLOT BUS (16 PINS) — Mates with Motherboard West Edge",
            "z_range": "Z = 1.0 (sSC) to Z = 16.0 (Retina 16×4 Array)",
            "domains": [
                {"name": "RETINA_L", "d_idx": 0, "rows": (0, 3), "cols": (0, 15), "z": "Z=13..16", "nodes": "0 .. 63 (64)", "desc": "Photoreceptors & Ganglion Array 16×4 (EYE_L at Node #0)", "fill": "white", "hatch": ""},
                {"name": "SAC_L", "d_idx": 1, "rows": (4, 7), "cols": (0, 15), "z": "Z=9..12", "nodes": "64 .. 127 (64)", "desc": "Starburst Amacrine Cells (Direction-selective motion processing)", "fill": "#F4F4F4", "hatch": "//"},
                {"name": "VISUAL_CORTEX_L", "d_idx": 2, "rows": (8, 11), "cols": (0, 15), "z": "Z=5..8", "nodes": "128 .. 191 (64)", "desc": "Primary Visual Cortex V1 (Orientation & spatial feature maps)", "fill": "white", "hatch": "xx"},
                {"name": "SSC_L", "d_idx": 3, "rows": (12, 15), "cols": (0, 15), "z": "Z=1..4", "nodes": "192 .. 255 (64)", "desc": "Superficial Superior Colliculus (Tectal bus driver & retinotopic motor)", "fill": "#EAEAEA", "hatch": ".."}
            ]
        },
        "CARD_VIS_R": {
            "title": "SHEET 2 OF 4: [CARD_VIS_R] RIGHT RETINO-TECTAL & VISUAL CORTEX",
            "bus": "EAST SLOT BUS (16 PINS) — Mates with Motherboard East Edge",
            "z_range": "Z = 1.0 (sSC) to Z = 16.0 (Retina 16×4 Array)",
            "domains": [
                {"name": "RETINA_R", "d_idx": 4, "rows": (0, 3), "cols": (0, 15), "z": "Z=13..16", "nodes": "256 .. 319 (64)", "desc": "Photoreceptors & Ganglion Array 16×4 (EYE_R at Node #256)", "fill": "white", "hatch": ""},
                {"name": "SAC_R", "d_idx": 5, "rows": (4, 7), "cols": (0, 15), "z": "Z=9..12", "nodes": "320 .. 383 (64)", "desc": "Starburst Amacrine Cells (Direction-selective motion processing)", "fill": "#F4F4F4", "hatch": "//"},
                {"name": "VISUAL_CORTEX_R", "d_idx": 6, "rows": (8, 11), "cols": (0, 15), "z": "Z=5..8", "nodes": "384 .. 447 (64)", "desc": "Primary Visual Cortex V1 (Orientation & spatial feature maps)", "fill": "white", "hatch": "xx"},
                {"name": "SSC_R", "d_idx": 7, "rows": (12, 15), "cols": (0, 15), "z": "Z=1..4", "nodes": "448 .. 511 (64)", "desc": "Superficial Superior Colliculus (Tectal bus driver & retinotopic motor)", "fill": "#EAEAEA", "hatch": ".."}
            ]
        },
        "CARD_COG_DG": {
            "title": "SHEET 3 OF 4: [CARD_COG_DG] HIPPOCAMPAL COGNITIVE 3D SANDWICH",
            "bus": "NORTH SLOT BUS (16 PINS) — Mates with Motherboard North Edge",
            "z_range": "3 Laminar Blades: CORE1 (Y=0, Z=1..5) | CORE3 (Y=-1, Z=1..6) | CORE2 (Y=-2, Z=1..5)",
            "domains": [
                {"name": "CORE2 (abGC)", "d_idx": 9, "rows": (0, 4), "cols": (0, 15), "z": "Y=-2, Z=1..5", "nodes": "592 .. 671 (80)", "desc": "Adult-Born Granule Cells (Outer blade; neurogenic plasticity & pattern separation)", "fill": "white", "hatch": "++"},
                {"name": "CORE3 (HILUS)", "d_idx": 10, "rows": (5, 10), "cols": (0, 15), "z": "Y=-1, Z=1..6", "nodes": "672 .. 767 (96)", "desc": "Hilar Mossy Interneurons (Central bridge sandwiched between CORE1 & CORE2)", "fill": "#EAEAEA", "hatch": "\\\\"},
                {"name": "CORE1 (DG)", "d_idx": 8, "rows": (11, 15), "cols": (0, 15), "z": "Y=0, Z=1..5", "nodes": "512 .. 591 (80)", "desc": "Mature Dentate Gyrus Granule Cells (North-bus interface blade)", "fill": "#F4F4F4", "hatch": ".."}
            ]
        },
        "MOTHERBOARD": {
            "title": "SHEET 4 OF 4: [MOTHERBOARD] 6-WEST / 4-MIDLINE / 6-EAST RECTANGULAR CHASSIS",
            "bus": "3-SLOT HOST: NORTH (COG_DG) | WEST (VIS_L) | EAST (VIS_R)",
            "z_range": "Z = 0.0 (Subcortical Base Chassis Plane)",
            "domains": [
                # Rostral Row 0..1
                {"name": "THERMAL_L", "d_idx": 11, "rows": (0, 1), "cols": (0, 5), "z": "Y=0..1", "nodes": "768..773, 784..789 (12)", "desc": "West Thermal Sensors: Cold (#770), Hot (#771)", "fill": "#F8F8F8", "hatch": ""},
                {"name": "AMYGDALA", "d_idx": 12, "rows": (0, 2), "cols": (6, 9), "z": "Y=0..2", "nodes": "774..777, 790..793, 806..809 (12)", "desc": "Rostro-Medial Limbic Fear: BLA (#791), CeA (#792)", "fill": "#EAEAEA", "hatch": "//"},
                {"name": "THERMAL_R", "d_idx": 13, "rows": (0, 1), "cols": (10, 15), "z": "Y=0..1", "nodes": "778..783, 794..799 (12)", "desc": "East Thermal Sensors: Hot (#780), Cold (#781)", "fill": "#F8F8F8", "hatch": ""},

                # Sensory Olfactory & Interoception Row 2..5
                {"name": "OLFACTORY_L", "d_idx": 14, "rows": (2, 5), "cols": (0, 5), "z": "Y=2..5", "nodes": "800..805, 816..821, 832..837, 848..853 (24)", "desc": "West Olfactory: Birds (#803), Bots (#804), Food (#834, #835)", "fill": "white", "hatch": "\\\\"},
                {"name": "INTERO", "d_idx": 15, "rows": (3, 5), "cols": (6, 9), "z": "Y=3..5", "nodes": "822..825, 838..841, 854..857 (12)", "desc": f"Clock (#823), Hunger (#824), Sated (#839), Cramp/Pain (#840..855), CPG (#{cpg_node})", "fill": "white", "hatch": "xx"},
                {"name": "OLFACTORY_R", "d_idx": 16, "rows": (2, 5), "cols": (10, 15), "z": "Y=2..5", "nodes": "810..815, 826..831, 842..847, 858..863 (24)", "desc": "East Olfactory: Bots (#811), Birds (#812), Food (#844, #845)", "fill": "white", "hatch": "\\\\"},

                # Intermediate/Deep Collicular Premotor Vectors Row 6..11
                {"name": "GEN3_L", "d_idx": 17, "rows": (6, 11), "cols": (0, 5), "z": "Y=6..11", "nodes": "864..869..944..949 (36)", "desc": "Left Tectal Premotor Switchboard & Collicular Motor Vectors", "fill": "#F2F2F2", "hatch": ""},
                {"name": "SOMA1", "d_idx": 18, "rows": (6, 10), "cols": (6, 9), "z": "Y=6..10", "nodes": "870..873..934..937 (20)", "desc": "Medial Somatosensory & SC Fixation Omnipause (OPN)", "fill": "white", "hatch": "++"},
                {"name": "GEN3_R", "d_idx": 19, "rows": (6, 11), "cols": (10, 15), "z": "Y=6..11", "nodes": "874..879..954..959 (36)", "desc": "Right Tectal Premotor Switchboard & Collicular Motor Vectors", "fill": "#F2F2F2", "hatch": ""},

                # CPG Oscillator Row 11..12
                {"name": "PULSE", "d_idx": 20, "rows": (11, 12), "cols": (6, 9), "z": "Y=11..12", "nodes": "950..953, 966..969 (8)", "desc": "Locomotor Burst Oscillator & Subcortical CPG Wave Generator", "fill": "#E5E5E5", "hatch": ".."},

                # Spinal Reflex Arcs Row 12..13
                {"name": "SPINAL_REFLEX_L", "d_idx": 21, "rows": (12, 13), "cols": (0, 5), "z": "Y=12..13", "nodes": "960..965, 976..981 (12)", "desc": "Left Somatosensory Reflex: Whisker (#961), Pain (#962)", "fill": "white", "hatch": "//"},
                {"name": "SPINAL_REFLEX_M", "d_idx": 22, "rows": (13, 13), "cols": (6, 9), "z": "Y=13", "nodes": "982..985 (4)", "desc": "Midline Collision Reflex: Touch ML (#983), Touch MR (#984)", "fill": "#EAEAEA", "hatch": "xx"},
                {"name": "SPINAL_REFLEX_R", "d_idx": 23, "rows": (12, 13), "cols": (10, 15), "z": "Y=12..13", "nodes": "970..975, 986..991 (12)", "desc": "Right Somatosensory Reflex: Pain (#973), Whisker (#974)", "fill": "white", "hatch": "//"},

                # Caudal Motors Row 14..15
                {"name": "OUT_L", "d_idx": 24, "rows": (14, 15), "cols": (0, 5), "z": "Y=14..15", "nodes": "992..997, 1008..1013 (12)", "desc": "Left Motor Pool: OUT_L_1 (#994), OUT_L_2 (#1010)", "fill": "#DEDEDE", "hatch": ""},
                {"name": "OUT_M", "d_idx": 25, "rows": (14, 15), "cols": (6, 9), "z": "Y=14..15", "nodes": "998..1001, 1014..1017 (8)", "desc": "Forward / Mandibular Motor Pool: OUT_BITE (#999)", "fill": "#CCCCCC", "hatch": "\\\\"},
                {"name": "OUT_R", "d_idx": 26, "rows": (14, 15), "cols": (10, 15), "z": "Y=14..15", "nodes": "1002..1007, 1018..1023 (12)", "desc": "Right Motor Pool: OUT_R_1 (#1005), OUT_R_2 (#1021)", "fill": "#DEDEDE", "hatch": ""}
            ]
        }
    }

    generated_files = []

    for card, meta in card_meta.items():
        grid = card_grids[card]

        fig = plt.figure(figsize=(8.5, 11), dpi=300)
        fig.patch.set_facecolor("white")

        # Top title area with non-overlapping spacing
        plt.suptitle("ALIFE NEURO-GLIAL ENGINE v10 — PRINTABLE BRAIN ARCHITECTURE MAP", 
                     fontsize=11.5, fontweight="bold", fontfamily="sans-serif", y=0.980)
        plt.figtext(0.5, 0.957, meta["title"], fontsize=10.0, fontweight="bold", ha="center")
        plt.figtext(0.5, 0.941, f"Architecture: 16 Cols × 16 Rows (256 Neurons) | {meta['bus']}", 
                    fontsize=7.8, ha="center", style="italic")
        plt.figtext(0.5, 0.927, f"Vertical Elevation Profile: {meta['z_range']}", 
                    fontsize=7.5, ha="center", color="#333333")

        # Adjust grid axes based on whether it is daughterboard or motherboard
        is_mb = (card == "MOTHERBOARD")
        if is_mb:
            ax = fig.add_axes([0.16, 0.42, 0.67, 0.46])
            tab_bottom = 0.030
            tab_height = 0.37
        else:
            ax = fig.add_axes([0.16, 0.38, 0.67, 0.51])
            tab_bottom = 0.05
            tab_height = 0.28

        ax.set_facecolor("white")
        ax.set_xlim(-0.5, 15.5)
        ax.set_ylim(15.5, -0.5)

        # Draw domain background boxes
        for dom in meta["domains"]:
            r_start, r_end = dom["rows"]
            c_start, c_end = dom["cols"]
            w = (c_end - c_start + 1) - 0.1
            h = (r_end - r_start + 1) - 0.1

            rect = patches.Rectangle((c_start - 0.45, r_start - 0.45), w, h, 
                                     facecolor=dom["fill"], hatch=dom["hatch"], 
                                     edgecolor="black", linewidth=1.5, zorder=1)
            ax.add_patch(rect)

            # Domain side indicator for daughterboards
            if not is_mb:
                lbl_y = (r_start + r_end) / 2.0
                ax.text(15.65, lbl_y, f"◀ {dom['name']}\n   [{dom['z']}]", 
                        fontsize=6.5, fontweight="bold", va="center", ha="left", color="black")

        # Column divider lines and zone headers for Motherboard (West = 0..5, Midline = 6..9, East = 10..15)
        if is_mb:
            ax.axvline(5.5, color="black", linewidth=1.6, linestyle="-", zorder=2)
            ax.axvline(9.5, color="black", linewidth=1.6, linestyle="-", zorder=2)
            # Add top column banners
            ax.text(2.5, -0.55, "WEST FLANK (COLS 0..5)", fontsize=5.8, fontweight="bold", ha="center", va="bottom")
            ax.text(7.5, -0.55, "MIDLINE CHANNEL (6..9)", fontsize=5.8, fontweight="bold", ha="center", va="bottom")
            ax.text(12.5, -0.55, "EAST FLANK (COLS 10..15)", fontsize=5.8, fontweight="bold", ha="center", va="bottom")

        # Grid lines
        for x in range(17):
            ax.axvline(x - 0.5, color="#D0D0D0", linewidth=0.5, linestyle=":", zorder=2)
        for y in range(17):
            ax.axhline(y - 0.5, color="#D0D0D0", linewidth=0.5, linestyle=":", zorder=2)

        # Plot cells and node indices with staggered labels
        for r in range(16):
            for c in range(16):
                node_idx = grid[r, c]
                lbl_text = labels.get(node_idx, None)

                if lbl_text is not None:
                    circ = patches.Circle((c, r), 0.38, facecolor="black", edgecolor="black", linewidth=1.0, zorder=3)
                    ax.add_patch(circ)
                    ax.text(c, r, str(node_idx), fontsize=4.6, fontweight="bold", 
                            ha="center", va="center", color="white", zorder=4)
                    
                    b_short = lbl_text.replace("SMELL_", "SM_").replace("TEMP_", "T_").replace("AMYGDALA_", "AMYG_").replace("CPG_PACEMAKER", "CPG_PACE")
                    # Stagger label offsets to avoid horizontal overlap
                    if "OUT" in lbl_text or r >= 14:
                        b_y = r + 0.45 if c % 2 == 0 else r + 0.68
                    else:
                        b_y = r - 0.45 if c % 2 == 0 else r - 0.68

                    ax.text(c, b_y, b_short, fontsize=3.6, fontweight="bold", 
                            ha="center", va="center", color="black", 
                            bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="black", lw=0.4), zorder=5)
                else:
                    circ = patches.Circle((c, r), 0.32, facecolor="white", edgecolor="black", linewidth=0.75, zorder=3)
                    ax.add_patch(circ)
                    ax.text(c, r, str(node_idx), fontsize=4.6, ha="center", va="center", color="black", zorder=4)

        # Axis ticks and labels
        ax.set_xticks(range(16))
        ax.set_xticklabels([f"C{c}" for c in range(16)], fontsize=5.5)
        ax.set_yticks(range(16))
        if card in ('CARD_VIS_L', 'CARD_VIS_R'):
            row_labels = [f"R{r} (Z={16-r})" for r in range(16)]
        elif card == 'CARD_COG_DG':
            row_labels = (
                [f"R{r} (Y=-2 Z={r+1})" for r in range(5)]
                + [f"R{r} (Y=-1 Z={r-4})" for r in range(5, 11)]
                + [f"R{r} (Y=0 Z={r-10})" for r in range(11, 16)]
            )
        else:
            row_labels = [f"R{r} (Y={r})" for r in range(16)]
        ax.set_yticklabels(row_labels, fontsize=5.5)

        # Clean axis labels
        ax.set_ylabel("CARD ROWS / ELEVATION", fontsize=6.8, fontweight="bold", labelpad=18 if is_mb else 6)

        # Bus Pin Strip Visualization
        if card != "MOTHERBOARD":
            bus_patch = patches.Rectangle((-0.45, 15.65), 15.9, 0.65, 
                                          facecolor="#F0F0F0", edgecolor="black", linewidth=1.2, zorder=2)
            ax.add_patch(bus_patch)
            for p in range(16):
                pin_pad = patches.Rectangle((p - 0.25, 15.75), 0.5, 0.45, 
                                            facecolor="black", edgecolor="black", zorder=3)
                ax.add_patch(pin_pad)
                ax.text(p, 15.97, f"{p}", fontsize=4.2, color="white", ha="center", va="center", fontweight="bold", zorder=4)
            ax.text(7.5, 16.6, f"▲ 16-PIN EDGE CONNECTOR BUS ({meta['bus'].split('—')[0].strip()}) ▲", 
                    fontsize=6.5, fontweight="bold", ha="center", va="top")
        else:
            # Motherboard slot indicators
            ax.text(7.5, -1.05, "▲ NORTH SLOT BUS (16 PINS) ➔ MATES WITH CARD_COG_DG ▲", 
                    fontsize=6.0, fontweight="bold", ha="center", va="bottom", color="black")
            ax.text(-2.0, 7.5, "◄ WEST SLOT BUS (16 PINS)\n(MATES WITH CARD_VIS_L)", 
                    fontsize=5.4, fontweight="bold", ha="center", va="center", rotation=90)
            ax.text(17.5, 7.5, "EAST SLOT BUS (16 PINS) ►\n(MATES WITH CARD_VIS_R)", 
                    fontsize=5.4, fontweight="bold", ha="center", va="center", rotation=270)
            ax.text(7.5, 16.4, "▼ CAUDAL AXIAL MOTOR TERMINUS & SPINAL REFLEX OUTLETS ▼",
                    fontsize=5.8, fontweight="bold", ha="center", va="top")

        # Bottom Table: Domain Specifications & Legend
        tab_ax = fig.add_axes([0.035, tab_bottom, 0.93, tab_height])
        tab_ax.axis("off")

        if not is_mb:
            table_data = [
                ["Domain Name", "ID", "Rows", "Elevation", "Node Range (Count)", "Functional Role & Microcircuit Cytology"]
            ]
            for d in meta["domains"]:
                r_str = f"R{d['rows'][0]}..R{d['rows'][1]}" if d['rows'][0] != d['rows'][1] else f"R{d['rows'][0]}"
                table_data.append([
                    d["name"], str(d["d_idx"]), r_str, d["z"], d["nodes"], d["desc"]
                ])
            col_widths = [0.17, 0.05, 0.08, 0.12, 0.16, 0.42]
            f_size = 6.5
            s_y = 1.45
        else:
            # 16 domains on Motherboard
            table_data = [
                ["Domain Name", "ID", "Zone", "Rows", "Cols", "Nodes (Count)", "Functional Microcircuit Role"]
            ]
            for d in meta["domains"]:
                r_str = f"R{d['rows'][0]}..R{d['rows'][1]}" if d['rows'][0] != d['rows'][1] else f"R{d['rows'][0]}"
                c_str = f"C{d['cols'][0]}..C{d['cols'][1]}"
                zone = "West" if d['cols'][1] <= 5 else ("Midline" if d['cols'][0] >= 6 and d['cols'][1] <= 9 else "East")
                table_data.append([
                    d["name"], str(d["d_idx"]), zone, r_str, c_str, d["nodes"], d["desc"]
                ])
            col_widths = [0.15, 0.04, 0.08, 0.07, 0.07, 0.17, 0.42]
            f_size = 5.0
            s_y = 1.05

        table = tab_ax.table(cellText=table_data, loc="upper center", cellLoc="left", colWidths=col_widths)
        table.auto_set_font_size(False)
        table.set_fontsize(f_size)
        table.scale(1.0, s_y)

        for (row, col), cell in table.get_celld().items():
            cell.set_edgecolor("black")
            cell.set_linewidth(0.65)
            if row == 0:
                cell.set_facecolor("#E0E0E0")
                cell.set_text_props(weight="bold")
            else:
                if row % 2 == 1:
                    cell.set_facecolor("#FAFAFA")
                else:
                    cell.set_facecolor("white")

        # Footer notes
        fig.text(0.04, 0.010, 
                 "PRINTABLE SPECIFICATION: 100% High-Contrast Black & White | Circles = Neurons (Filled Black = Labeled Sensory/Motor)", 
                 fontsize=5.8, style="italic")
        fig.text(0.96, 0.010, f"{meta['title'].split(':')[0]} — ALIFE Forensic Diagnostics", fontsize=5.8, ha="right", style="italic")

        fname = os.path.join(out_dir, f"{card.lower()}_domain_map.png")
        fig.savefig(fname, dpi=300, facecolor="white")
        if os.path.exists(art_dir):
            art_fname = os.path.join(art_dir, f"{card.lower()}_domain_map.png")
            fig.savefig(art_fname, dpi=300, facecolor="white")
        plt.close(fig)
        print(f"  ✓ Saved sheet: {fname}")
        generated_files.append(fname)

    # Re-compile combined PDF
    cards = [
        'card_vis_l_domain_map.png',
        'card_vis_r_domain_map.png',
        'card_cog_dg_domain_map.png',
        'motherboard_domain_map.png'
    ]
    pdf_path = os.path.join(out_dir, "astrocyte_domain_maps_all_cards.pdf")
    with PdfPages(pdf_path) as pdf:
        for c in cards:
            img = mpimg.imread(os.path.join(out_dir, c))
            fig = plt.figure(figsize=(8.5, 11), dpi=300)
            ax = fig.add_axes([0, 0, 1, 1])
            ax.imshow(img)
            ax.axis('off')
            pdf.savefig(fig, dpi=300)
            plt.close(fig)

    if os.path.exists(art_dir):
        os.system(f"cp {pdf_path} {art_dir}/astrocyte_domain_maps_all_cards.pdf")
    print(f"  ✓ Compiled multi-page PDF: {pdf_path}")
    print("✨ All printouts generated successfully.")
    return generated_files

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ALIFE Domain Maps Printout Generator")
    parser.add_argument("--species", default="species_org_v10.json", help="Path to species JSON blueprint")
    args = parser.parse_args()
    generate_printouts(args.species)
