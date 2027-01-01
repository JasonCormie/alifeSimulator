import argparse
import os
import re
import sys
import numpy as np
import matplotlib

# Choose non-interactive backend automatically when --no-show is requested or DISPLAY is unset
if "--no-show" in sys.argv or (sys.platform != "win32" and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY")):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D


ISLAND_META = {
    0: ("I0: Elite (25L MF)", "#2e9d4c"),
    1: ("I1: Neutral Drift (12L NI)", "#2b82d9"),
    2: ("I2: Hill Climber (21L MF)", "#d99a1e"),
    3: ("I3: Wasteland (12L Mut)", "#9c3ec9"),
}

_NID_RE = re.compile(r'^\s*"([^"]+)"')
_ISL_RE = re.compile(r'(?:^i|_i)(\d+)_')
_GEN_RE = re.compile(r'_(\d+)$')
_SCORE_RE = re.compile(r'Score (\d+)')
_TARGET_RE = re.compile(r'Target (\d+)')
_WIN_RE = re.compile(r'Winner:\s*([^\\"\n]+)')


def _load_history_csv(csv_file):
    """Loads both legacy 4-col and extended 7-col multi-island CSV rows cleanly."""
    rows = []
    with open(csv_file, "r") as f:
        for line in f:
            parts = [p.strip() for p in line.strip().split(",")]
            if len(parts) < 3:
                continue
            try:
                gen = float(parts[0])
                score = float(parts[1])
                target = float(parts[2])
                avg = float(parts[3]) if len(parts) >= 4 and parts[3] != "" else np.nan
                isl_id = int(parts[4]) if len(parts) >= 5 and parts[4] != "" else None
                op_tag = parts[5] if len(parts) >= 6 else None
                ceiling = float(parts[6]) if len(parts) >= 7 and parts[6] != "" else np.nan
            except ValueError:
                continue
            if rows and gen < rows[-1]["gen"]:
                rows = []
            rows.append({
                "gen": gen,
                "score": score,
                "target": target,
                "avg": np.nan if (np.isnan(avg) or avg <= 0) else avg,
                "island": isl_id,
                "op": op_tag,
                "ceiling": np.nan if (np.isnan(ceiling) or ceiling <= 0) else ceiling,
            })
    return rows


def _load_benchmark_csv(csv_file):
    """Loads fixed-seed unseen validation benchmark snapshots from history/benchmark_tier_{tier}.csv."""
    if not csv_file or not os.path.exists(csv_file):
        return []
    rows = []
    with open(csv_file, "r") as f:
        for line in f:
            parts = [p.strip() for p in line.strip().split(",")]
            if len(parts) < 9 or parts[0].lower() == "gen":
                continue
            try:
                row = {
                    "gen": float(parts[0]),
                    "event": parts[1],
                    "vault_mean": float(parts[2]),
                    "vault_tm": float(parts[3]),
                    "vault_med": float(parts[4]),
                    "vault_avgf": float(parts[5]),
                    "vault_eggs": int(float(parts[6])),
                    "best_isl_id": int(float(parts[7])),
                    "best_isl_tm": float(parts[8]),
                }
            except ValueError:
                continue
            if rows and row["gen"] < rows[-1]["gen"]:
                rows = []
            rows.append(row)
    rows.sort(key=lambda r: r["gen"])
    return rows


def _parse_lineage_dot(dot_file):
    """Extracts multi-island milestones, operators, peaks, dethrones, and Cross-Island Tournaments from the DOT file."""
    if not os.path.exists(dot_file):
        return None

    island_events = {}  # isl_id -> list of dicts
    tournaments = []    # list of (gen, winner, target)
    peaks = []          # list of (gen, isl_id, score, op)
    dethrones = []      # list of (gen, isl_id, score, op)
    hero_winner = None  # optional (gen, score)
    seed_gens = []

    with open(dot_file, "r") as f:
        for line in f:
            if "->" in line:
                continue
            m_id = _NID_RE.match(line)
            if not m_id:
                continue
            nid = m_id.group(1)
            m_g = _GEN_RE.search(nid)
            if not m_g:
                continue
            gen = int(m_g.group(1))

            if nid.startswith("hero_"):
                m_sc_h = _SCORE_RE.search(line)
                hero_winner = (gen, int(m_sc_h.group(1)) if m_sc_h else 0)
                continue

            if re.match(r'^i\d+_seed_', nid):
                seed_gens.append(gen)
                continue

            if nid.startswith("doom_") and not nid.startswith(("doom_reseed_", "doom_winner_")):
                if "Cross-Island Tournament" in line:
                    m_w = _WIN_RE.search(line)
                    m_t = _TARGET_RE.search(line)
                    winner = m_w.group(1).strip() if m_w else "?"
                    target = int(m_t.group(1)) if m_t else 0
                    tournaments.append((gen, winner, target))
                continue

            m_isl = _ISL_RE.search(nid)
            if m_isl:
                isl = int(m_isl.group(1))
            elif nid.startswith("elite_reanchor_"):
                isl = 0
            elif nid.startswith("waste_"):
                isl = 3
            else:
                continue

            m_sc = _SCORE_RE.search(line)
            score = int(m_sc.group(1)) if m_sc else None
            is_dethrone = ("DETHRONE " in line) or ('color="slategray"' in line and "peripheries=2" in line)
            is_peak = (not is_dethrone) and (("PEAK " in line) or ("peripheries=2" in line))

            if nid.startswith("stag_"):
                op = "stag"
            elif nid.startswith("doom_reseed_") or nid.startswith("branch_reseed_"):
                op = "reseed"
            elif nid.startswith("doom_winner_"):
                op = "winner_anchor"
            elif "Wasteland Repop" in line:
                op = "repop"
            elif "GRAFT [" in line:
                op = "graft"
            elif "SEX [" in line:
                op = "sex"
            elif "(micro)" in line:
                op = "micro"
            elif "(std)" in line:
                op = "std"
            elif "(macro)" in line:
                op = "macro"
            elif "(waste)" in line:
                op = "waste"
            else:
                op = "other"

            if score is not None:
                ev = {"gen": gen, "score": score, "op": op, "peak": is_peak, "dethrone": is_dethrone, "nid": nid}
                island_events.setdefault(isl, []).append(ev)
                if is_peak:
                    peaks.append((gen, isl, score, op))
                elif is_dethrone:
                    dethrones.append((gen, isl, score, op))

    if not seed_gens and not island_events:
        return None

    for k in island_events:
        island_events[k].sort(key=lambda e: e["gen"])
    tournaments.sort(key=lambda t: t[0])
    peaks.sort(key=lambda p: p[0])
    dethrones.sort(key=lambda d: d[0])

    island_start_gen = min(seed_gens) if seed_gens else min(
        e["gen"] for evs in island_events.values() for e in evs
    )
    return {
        "island_start_gen": island_start_gen,
        "island_events": island_events,
        "tournaments": tournaments,
        "peaks": peaks,
        "dethrones": dethrones,
        "hero_winner": hero_winner,
    }


def _island_label_color(isl_id):
    if isl_id in ISLAND_META:
        return ISLAND_META[isl_id]
    palette = ["#2e9d4c", "#2b82d9", "#d99a1e", "#9c3ec9", "#d9534f", "#17a2b8"]
    return f"I{isl_id}", palette[isl_id % len(palette)]


def _overlay_benchmark_on_ax(ax, bench_rows, x_min=None, annotate_latest=False):
    """Overlays noise-free fixed-seed validation benchmark curves (Vault TM and Best Island TM)."""
    if not bench_rows:
        return
    pts = [r for r in bench_rows if (x_min is None or r["gen"] >= x_min)]
    if not pts:
        return
    bg = [r["gen"] for r in pts]
    v_tm = [r["vault_tm"] for r in pts]
    ax.plot(
        bg, v_tm,
        color="#1a1a1a",
        linewidth=2.3,
        marker="o",
        markerfacecolor="#e53935",
        markeredgecolor="#1a1a1a",
        markersize=6.0,
        label="Vault Val-60 (Unseen TM)",
        zorder=9,
    )
    isl_pts = [r for r in pts if r["best_isl_id"] >= 0 and r["best_isl_tm"] > 0]
    if isl_pts:
        ax.plot(
            [r["gen"] for r in isl_pts],
            [r["best_isl_tm"] for r in isl_pts],
            color="#00695c",
            linestyle="-.",
            linewidth=1.5,
            marker="s",
            markersize=4.0,
            alpha=0.85,
            label="Best Island Val-60 TM",
            zorder=8,
        )
    if annotate_latest:
        last = pts[-1]
        if len(pts) >= 2:
            delta = int(round(last["vault_tm"] - pts[0]["vault_tm"]))
            lbl = f"Val-60: {int(round(last['vault_tm'])):,} ({delta:+,})"
        else:
            lbl = f"Val-60: {int(round(last['vault_tm'])):,}"
        ax.annotate(
            lbl,
            xy=(last["gen"], last["vault_tm"]),
            xytext=(-8, 10),
            textcoords="offset points",
            ha="right",
            fontsize=8.2,
            fontweight="bold",
            color="#b71c1c",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#fff8f8", edgecolor="#e53935", alpha=0.9),
            zorder=10,
        )


def _plot_single_lineage(rows, tier, window, output_img, show_gui, bench_rows=None):
    gens = np.array([r["gen"] for r in rows])
    bests = np.array([r["score"] for r in rows])
    targets = np.array([r["target"] for r in rows])
    avgs = np.array([r["avg"] for r in rows])

    if len(avgs) > 0 and np.all(np.isnan(avgs)):
        w = max(1, min(window, len(bests)))
        avgs = np.convolve(bests, np.ones(w) / w, mode="same")

    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.plot(gens, bests, label="Verified / Batch Best", color="#7ec8e3", alpha=0.45, linewidth=1.0)
    ax.plot(gens, targets, label="Selection Hurdle (EMA Target)", color="#1f6feb", linewidth=2.0)
    valid_avg = ~np.isnan(avgs)
    if np.any(valid_avg):
        ax.plot(gens[valid_avg], avgs[valid_avg], label="Lineage Era Average", color="#e67e22", linewidth=2.2)
    _overlay_benchmark_on_ax(ax, bench_rows, annotate_latest=True)

    ax.set_title(f"Evolution Engine: Tier {tier} Progress (Single-Lineage)")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Fitness Score (Trimmed Mean)")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.28)
    fig.tight_layout()
    fig.savefig(output_img, dpi=150)
    print(f"✅ Chart saved as '{output_img}'.")
    _maybe_show(show_gui, output_img)
    plt.close(fig)


def _plot_island_events_on_ax(ax, dot_info, csv_rows, bench_rows=None, x_min=None, show_tourney_labels=True):
    island_events = dot_info["island_events"]
    tournaments = dot_info["tournaments"]
    peaks = dot_info["peaks"]
    dethrones = dot_info.get("dethrones", [])
    start_gen = dot_info["island_start_gen"]

    # Plot per-island verified milestone lines + operator markers
    for k in sorted(island_events.keys()):
        evs = [e for e in island_events[k] if (x_min is None or e["gen"] >= x_min)]
        if not evs:
            continue
        lbl, color = _island_label_color(k)
        xs = [e["gen"] for e in evs]
        ys = [e["score"] for e in evs]
        ls = "--" if k == max(island_events.keys()) and k >= 3 else "-"
        ax.plot(xs, ys, color=color, linewidth=1.7, alpha=0.85, linestyle=ls, label=lbl, zorder=3)

        # Highlight sexual recombination (SEX = diamond, GRAFT = triangle) vs asexual (small dot)
        asex_x = [e["gen"] for e in evs if e["op"] not in ("sex", "graft") and not e["peak"] and not e.get("dethrone")]
        asex_y = [e["score"] for e in evs if e["op"] not in ("sex", "graft") and not e["peak"] and not e.get("dethrone")]
        sex_x = [e["gen"] for e in evs if e["op"] == "sex" and not e["peak"] and not e.get("dethrone")]
        sex_y = [e["score"] for e in evs if e["op"] == "sex" and not e["peak"] and not e.get("dethrone")]
        graft_x = [e["gen"] for e in evs if e["op"] == "graft" and not e["peak"] and not e.get("dethrone")]
        graft_y = [e["score"] for e in evs if e["op"] == "graft" and not e["peak"] and not e.get("dethrone")]

        if asex_x:
            ax.scatter(asex_x, asex_y, color=color, s=16, alpha=0.75, zorder=4)
        if sex_x:
            ax.scatter(sex_x, sex_y, color="#00bcd4", edgecolors=color, linewidths=1.1, marker="D", s=34, zorder=5)
        if graft_x:
            ax.scatter(graft_x, graft_y, color="#26e0a8", edgecolors="#7b1fa2", linewidths=1.1, marker="^", s=44, zorder=5)

    # Plot Vault Dethrones (silver/slate pentagons — head-to-head swap without breaking all-time peak)
    deth_pts = [(g, isl_id, sc, op) for g, isl_id, sc, op in dethrones if (x_min is None or g >= x_min)]
    if deth_pts:
        ax.scatter(
            [p[0] for p in deth_pts],
            [p[2] for p in deth_pts],
            color="#b0bec5",
            edgecolors="#37474f",
            linewidths=1.2,
            marker="p",
            s=90,
            zorder=6,
        )

    # Plot Vault Peaks (gold stars — strictly monotonic upward ceiling breaks)
    for g, isl_id, sc, op in peaks:
        if x_min is not None and g < x_min:
            continue
        ax.scatter([g], [sc], color="#f5b800", edgecolors="#6b4e00", linewidths=1.1, marker="*", s=180, zorder=7)
        ax.annotate(
            f"Peak {sc:,}",
            xy=(g, sc),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=8,
            fontweight="bold",
            color="#8a6200",
        )

    # Overlay fixed-seed unseen validation benchmark curve (noise-free progress meter)
    _overlay_benchmark_on_ax(ax, bench_rows, x_min=x_min, annotate_latest=show_tourney_labels)

    # Overlay per-island CSV Era Averages (handles both legacy I0-only and new 7-col per-island rows)
    ext_rows = [r for r in csv_rows if r["island"] is not None and not np.isnan(r["avg"]) and (x_min is None or r["gen"] >= x_min)]
    if ext_rows:
        for k in sorted({r["island"] for r in ext_rows}):
            _, color = _island_label_color(k)
            pts = [r for r in ext_rows if r["island"] == k]
            ax.plot([p["gen"] for p in pts], [p["avg"] for p in pts], color=color, linewidth=1.2, alpha=0.35, linestyle=":")
    else:
        # Legacy 4-col CSV rows in multi-island era carry I0's Era Avg
        leg_pts = [r for r in csv_rows if r["gen"] >= start_gen and not np.isnan(r["avg"]) and (x_min is None or r["gen"] >= x_min)]
        if leg_pts:
            existing_labels = ax.get_legend_handles_labels()[1]
            avg_lbl = None if "Era Avg" in existing_labels else "I0 Era Avg (CSV)"
            ax.plot(
                [p["gen"] for p in leg_pts],
                [p["avg"] for p in leg_pts],
                color="#e67e22",
                linewidth=1.8,
                alpha=0.75,
                label=avg_lbl,
                zorder=2,
            )

    # Vertical Cross-Island Tournament lines
    y_lo, y_hi = ax.get_ylim()
    for idx, (tg, winner, targ) in enumerate(tournaments):
        if x_min is not None and tg < x_min:
            continue
        ax.axvline(tg, color="#7b4bb7", linestyle=":", linewidth=1.1, alpha=0.6, zorder=1)
        if show_tourney_labels:
            short_w = winner.replace("I0:ELITE", "I0").replace("I1:BR_A", "I1").replace("I2:BR_B", "I2").replace("I3:WASTE", "I3")
            ax.text(
                tg, y_hi - (y_hi - y_lo) * 0.03,
                f" T{idx + 1}:{short_w}",
                rotation=90,
                va="top",
                ha="left",
                fontsize=7.5,
                color="#5d3396",
                alpha=0.85,
            )


def _plot_multi_island(rows, dot_info, tier, output_img, show_gui, islands_only=False, bench_rows=None):
    start_gen = dot_info["island_start_gen"]
    tournaments = dot_info["tournaments"]
    island_events = dot_info["island_events"]
    dethrones = dot_info.get("dethrones", [])

    # Split pre-island trunk rows
    pre_rows = [r for r in rows if r["gen"] < start_gen]
    all_isl_ids = sorted(island_events.keys())

    if islands_only or not pre_rows:
        fig = plt.figure(figsize=(14, 8.5))
        gs = GridSpec(2, 1, height_ratios=[2.1, 1.0], hspace=0.32)
        ax_zoom = fig.add_subplot(gs[0])
        ax_era = fig.add_subplot(gs[1])
        ax_full = None
    else:
        fig = plt.figure(figsize=(15.5, 9.5))
        gs = GridSpec(2, 2, height_ratios=[1.15, 1.35], width_ratios=[1.65, 1.0], hspace=0.32, wspace=0.22)
        ax_full = fig.add_subplot(gs[0, :])
        ax_zoom = fig.add_subplot(gs[1, 0])
        ax_era = fig.add_subplot(gs[1, 1])

    # --- PANEL 1 (TOP): Full Tier History (Legacy Trunk -> 4-Island Era) ---
    if ax_full is not None:
        pre_g = np.array([r["gen"] for r in pre_rows])
        pre_b = np.array([r["score"] for r in pre_rows])
        pre_t = np.array([r["target"] for r in pre_rows])
        pre_a = np.array([r["avg"] for r in pre_rows])
        ax_full.plot(pre_g, pre_b, color="#9ecae1", alpha=0.35, linewidth=0.9, label="Legacy Promotions")
        ax_full.plot(pre_g, pre_t, color="#1f6feb", linewidth=1.8, label="Legacy Hurdle (EMA)")
        valid_a = ~np.isnan(pre_a)
        if np.any(valid_a):
            ax_full.plot(pre_g[valid_a], pre_a[valid_a], color="#e67e22", linewidth=1.8, alpha=0.85, label="Era Avg")

        ax_full.axvline(start_gen, color="#333333", linestyle="--", linewidth=1.3, alpha=0.75)
        ax_full.text(
            start_gen, 0.97, f" 4-Island Start (Gen {start_gen:,})",
            transform=ax_full.get_xaxis_transform(),
            va="top", ha="left", fontsize=8.5, fontweight="bold", color="#333333",
        )
        _plot_island_events_on_ax(ax_full, dot_info, rows, bench_rows=bench_rows, x_min=start_gen, show_tourney_labels=False)
        ax_full.set_title(f"Evolution Engine: Tier {tier} Full History (Single-Lineage Trunk + 4-Island Era)", fontsize=12, fontweight="bold")
        ax_full.set_xlabel("Generation")
        ax_full.set_ylabel("Fitness Score (Trimmed Mean)")
        ax_full.grid(True, alpha=0.25)
        ax_full.legend(loc="upper left", ncol=4, fontsize=8, framealpha=0.88)

    # --- PANEL 2 (BOTTOM-LEFT): Zoomed 4-Island Era Trajectories ---
    _plot_island_events_on_ax(ax_zoom, dot_info, rows, bench_rows=bench_rows, x_min=start_gen, show_tourney_labels=True)
    zoom_title = f"4-Island Era Zoom (Gen {start_gen:,} → Latest)"
    if bench_rows:
        last_b = bench_rows[-1]
        delta_s = f" ({int(round(last_b['vault_tm'] - bench_rows[0]['vault_tm'])):+,})" if len(bench_rows) >= 2 else ""
        zoom_title += f" | Val-60 Vault TM: {int(round(last_b['vault_tm'])):,}{delta_s} | Eggs: {last_b['vault_eggs']}/60"
    ax_zoom.set_title(zoom_title, fontsize=10.5, fontweight="bold")
    ax_zoom.set_xlabel("Generation")
    ax_zoom.set_ylabel("Verified Milestone / Era Avg Score")
    ax_zoom.grid(True, alpha=0.25)

    # Clean combined legend for islands + markers
    handles, labels = ax_zoom.get_legend_handles_labels()
    handles.extend([
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#00bcd4", markeredgecolor="#2b82d9", markersize=7, label="SEX (domain_block)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#26e0a8", markeredgecolor="#7b1fa2", markersize=8, label="GRAFT (wasteland)"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#f5b800", markeredgecolor="#6b4e00", markersize=11, label="Vault Peak (Up)"),
    ])
    if dethrones:
        handles.append(
            Line2D([0], [0], marker="p", color="w", markerfacecolor="#b0bec5", markeredgecolor="#37474f", markersize=8, label="Vault Dethrone (H2H)")
        )
    handles.append(
        Line2D([0], [0], color="#7b4bb7", linestyle=":", linewidth=1.3, label="Tournament (T#)")
    )
    ax_zoom.legend(handles=handles, loc="lower left", ncol=2, fontsize=8, framealpha=0.88)

    # --- PANEL 3 (BOTTOM-RIGHT): Promotions per Era by Island + Operator Mix ---
    t_gens = [t[0] for t in tournaments]
    n_eras = len(t_gens) + 1
    era_counts = {k: [0] * n_eras for k in all_isl_ids}
    op_totals = {"micro": 0, "std": 0, "macro": 0, "sex": 0, "graft": 0, "waste": 0}

    for k, evs in island_events.items():
        for e in evs:
            ep = 0
            for tg in t_gens:
                if e["gen"] > tg:
                    ep += 1
            era_counts[k][ep] += 1
            if e["op"] in op_totals:
                op_totals[e["op"]] += 1

    x = np.arange(n_eras)
    n_k = max(1, len(all_isl_ids))
    bar_w = 0.78 / n_k
    for idx_k, k in enumerate(all_isl_ids):
        lbl, color = _island_label_color(k)
        offset = (idx_k - (n_k - 1) / 2.0) * bar_w
        ax_era.bar(x + offset, era_counts[k], width=bar_w * 0.92, color=color, alpha=0.88, label=lbl)

    era_labels = []
    for ep in range(n_eras):
        if ep < len(tournaments):
            short_w = tournaments[ep][1].replace("I0:ELITE", "I0").replace("I1:BR_A", "I1").replace("I2:BR_B", "I2").replace("I3:WASTE", "I3")
            era_labels.append(f"E{ep + 1}\n({short_w})")
        else:
            era_labels.append(f"E{ep + 1}\n(now)")

    ax_era.set_xticks(x)
    ax_era.set_xticklabels(era_labels, fontsize=8.5)
    ax_era.set_ylabel("DOT Milestones")
    ax_era.set_title("Milestones per Era by Island (Winner Below)", fontsize=11, fontweight="bold")
    ax_era.grid(True, axis="y", alpha=0.25)
    ax_era.legend(loc="upper right", fontsize=8, framealpha=0.88)

    tot_ops = sum(op_totals.values())
    if tot_ops > 0:
        items = [f"{k}: {v} ({100 * v / tot_ops:.0f}%)" for k, v in op_totals.items() if v > 0]
        mid = (len(items) + 1) // 2
        op_summary = "  |  ".join(items[:mid]) + "\n" + "  |  ".join(items[mid:])
        ax_era.set_xlabel(f"Operator Mix ({tot_ops} milestones)\n{op_summary}", fontsize=8)

    fig.savefig(output_img, dpi=150, bbox_inches="tight")
    print(f"✅ Multi-island chart saved as '{output_img}' ({n_eras} Eras, {len(tournaments)} Tournaments).")
    _maybe_show(show_gui, output_img)
    plt.close(fig)


def _maybe_show(show_gui, output_img):
    if not show_gui:
        return
    print("🚀 Attempting to initialize interactive chart viewer...")
    try:
        plt.show()
        print("📈 Interactive viewer closed cleanly.")
    except Exception:
        print("\n⚠️  Interactive window could not be opened.")
        print("💡 Reason: You are likely running on a headless server or an SSH connection without X11 forwarding enabled.")
        print(f"📂 You can still review the run by inspecting '{output_img}' directly.")


def main():
    parser = argparse.ArgumentParser(description="Plot evolution progress for a specific Tier (single-lineage or multi-island).")
    parser.add_argument('--tier', type=int, default=0, help="Tier to plot")
    parser.add_argument('--window', type=int, default=50, help="Rolling window size for fallback lineage average")
    parser.add_argument('--islands-only', action="store_true", help="Plot only the multi-island era (skip pre-island single-lineage trunk)")
    parser.add_argument('--no-show', action="store_true", help="Save PNG chart without opening an interactive GUI window")
    parser.add_argument('--output', type=str, default=None, help="Optional custom output PNG filename")
    args = parser.parse_args()

    csv_file = os.path.join("history", f"history_tier_{args.tier}.csv")
    if not os.path.exists(csv_file) and os.path.exists(f"history_tier_{args.tier}.csv"):
        csv_file = f"history_tier_{args.tier}.csv"

    bench_file = os.path.join("history", f"benchmark_tier_{args.tier}.csv")
    if not os.path.exists(bench_file) and os.path.exists(f"benchmark_tier_{args.tier}.csv"):
        bench_file = f"benchmark_tier_{args.tier}.csv"
    bench_rows = _load_benchmark_csv(bench_file)

    dot_file = os.path.join("champions", f"tier_{args.tier}_lineage.dot")
    dot_info = _parse_lineage_dot(dot_file)

    if not os.path.exists(csv_file) and dot_info is None:
        print(f"No {csv_file} or {dot_file} found. Make sure headless.py is logging Tier {args.tier}!")
        sys.exit(1)

    rows = _load_history_csv(csv_file) if os.path.exists(csv_file) else []
    output_img = args.output or f"evolution_chart_tier_{args.tier}.png"
    show_gui = not args.no_show

    if dot_info is not None:
        _plot_multi_island(
            rows, dot_info, args.tier, output_img, show_gui,
            islands_only=args.islands_only, bench_rows=bench_rows,
        )
    else:
        _plot_single_lineage(rows, args.tier, args.window, output_img, show_gui, bench_rows=bench_rows)


if __name__ == "__main__":
    main()
