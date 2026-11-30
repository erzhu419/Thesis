#!/usr/bin/env python3
"""Render Chapter 3 & Chapter 4 publication-grade diagnostic figures (400 DPI, SimSun + Times New Roman)
and export Table 4 SINDy explicit sparse polynomial summary JSON from verified diagnostic outputs:
  1. figures/out/fig3_singleline_marey.png
  2. figures/out/fig3_multiline_marey.png
  3. figures/out/fig4_bocd_shock_trace.png
  4. figures/out/table4_sindy_equations.json
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from style_utils import OUT_FIG_DIR, PALETTE, setup_csu_matplotlib

ZH_SONG, ZH_HEI, EN_TIMES = setup_csu_matplotlib()

_cand_diag = HERE.parent / "exp34_resac_csbapr_supplements/diagnostics_v6"
DIAG_DIR = _cand_diag if _cand_diag.exists() else (HERE.parent / "exp34_resac_csbapr_supplements/diagnostics_v3")


def add_bottom_panel_caption(ax: plt.Axes, caption: str, y_offset: float = -0.24) -> None:
    """Place CSU-compliant subfigure caption centered below the horizontal axis title."""
    ax.text(
        0.5,
        y_offset,
        caption,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontproperties=ZH_SONG,
        fontsize=10.5,
        color="#111111",
        clip_on=False,
    )


def extract_bus_segments(
    points: list[dict],
    st_key: str,
    t_min_s: float,
    t_max_s: float,
    direction_filter: int | None = None,
) -> tuple[list[list[dict]], list[dict], dict]:
    """Group trajectory points by bus into clean monotonic unidirectional trip segments."""
    filtered = []
    for p in points:
        if direction_filter is not None and int(p.get("direction", 0)) != direction_filter:
            continue
        if t_min_s <= float(p["sim_time"]) <= t_max_s:
            filtered.append(p)

    by_bus: dict[int, list[dict]] = defaultdict(list)
    for p in sorted(filtered, key=lambda r: (int(r["bus_id"]), float(r["sim_time"]))):
        by_bus[int(p["bus_id"])].append(p)

    segments: list[list[dict]] = []
    for _, seq in sorted(by_bus.items()):
        cur: list[dict] = []
        for pt in seq:
            if not cur:
                cur = [pt]
                continue
            prev = cur[-1]
            dt = float(pt["sim_time"]) - float(prev["sim_time"])
            ds = int(pt[st_key]) - int(prev[st_key])
            # Split trip on terminal wraparound or large turnaround gap
            if ds <= 0 or dt > 1200.0 or ds > 6:
                if len(cur) >= 2:
                    segments.append(cur)
                cur = [pt]
            else:
                cur.append(pt)
        if len(cur) >= 2:
            segments.append(cur)

    # Full-episode stats (across all directions in scenario, unified `< 0.5 h*` bunching criterion)
    n_all = max(len(points), 1)
    bunch_all = sum(1 for p in points if float(p["fwd_hw_sec"]) < 0.5 * float(p.get("target_hw_sec", 360.0)))
    mean_hold = float(np.mean([float(p["hold_sec"]) for p in points])) if points else 0.0
    hw_vals = [float(p["fwd_hw_sec"]) for p in points if float(p["fwd_hw_sec"]) > 1.0]
    hw_cv = float(np.std(hw_vals) / max(np.mean(hw_vals), 1e-6)) if hw_vals else 0.0

    bunch_pts = [p for p in filtered if float(p["fwd_hw_sec"]) < 0.5 * float(p.get("target_hw_sec", 360.0))]
    stats = dict(
        bunch_pct=100.0 * bunch_all / n_all,
        bunch_count=bunch_all,
        mean_hold=mean_hold,
        hw_cv=hw_cv,
    )
    return segments, bunch_pts, stats


def build_fig3_singleline_marey() -> Path:
    data = json.loads((DIAG_DIR / "singleline_marey.json").read_text())
    scene = data["fast_switch"]

    panels = [
        ("zero", "(a) 无附加驻站基线", PALETTE["slate"]),
        ("both_off", "(b) 源域SAC控制", PALETTE["blue"]),
        ("learned_full", "(c) RE-SAC驻站控制", PALETTE["teal"]),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.45), sharey=True, dpi=400)
    fig.subplots_adjust(left=0.058, right=0.988, top=0.885, bottom=0.235, wspace=0.10)

    t_lo, t_hi = 1800.0, 7800.0  # 30..130 min active fast-switch window

    for idx, (arm_key, cap, col) in enumerate(panels):
        ax = axes[idx]
        pts = scene[arm_key]
        segs, bunch_pts, st = extract_bus_segments(pts, "station_id", t_lo, t_hi, direction_filter=1)

        # Shade alternating demand surge intervals inside fast-switch window
        for s0, s1 in [(30, 50), (70, 90), (110, 130)]:
            ax.axvspan(s0, s1, color="#FEF3C7", alpha=0.35, zorder=0)

        for seg_i, seg in enumerate(segs):
            xs = [float(p["sim_time"]) / 60.0 for p in seg]
            ys = [int(p["station_id"]) for p in seg]
            ax.plot(
                xs,
                ys,
                color=col,
                linewidth=1.25,
                alpha=0.86,
                zorder=2,
                label="车辆运行轨迹" if seg_i == 0 else None,
            )
            # Draw horizontal station holding bars where hold >= 5 s
            for p in seg:
                h_s = float(p["hold_sec"])
                if h_s >= 5.0:
                    t0 = float(p["sim_time"]) / 60.0
                    y0 = int(p["station_id"])
                    ax.plot(
                        [t0, t0 + h_s / 60.0],
                        [y0, y0],
                        color=PALETTE["amber"],
                        linewidth=2.2,
                        solid_capstyle="butt",
                        zorder=3,
                    )

        if bunch_pts:
            bx = [float(p["sim_time"]) / 60.0 for p in bunch_pts]
            by = [int(p["station_id"]) for p in bunch_pts]
            ax.scatter(
                bx,
                by,
                s=26,
                facecolors="#FEE2E2",
                edgecolors=PALETTE["crimson"],
                linewidths=1.1,
                marker="o",
                zorder=4,
            )

        ax.set_xlim(t_lo / 60.0, t_hi / 60.0)
        ax.set_ylim(0.6, 20.6)
        ax.set_yticks([1, 5, 10, 15, 20])
        ax.grid(True, linestyle="--", linewidth=0.45, color="#CBD5E0", alpha=0.65)
        ax.set_xlabel("仿真时间 / min", fontproperties=ZH_SONG, fontsize=10.2)
        if idx == 0:
            ax.set_ylabel("上行中间受控站序号（1～20）", fontproperties=ZH_SONG, fontsize=10.2)

        # Clean summary badge in upper-left corner
        badge = (
            f"全周期串车率: {st['bunch_pct']:.1f}% ({st['bunch_count']}次)\n"
            f"车头时距CV: {st['hw_cv']:.3f} | 平均附加驻站: {st['mean_hold']:.1f} s"
        )
        ax.text(
            0.03,
            0.965,
            badge,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontproperties=ZH_SONG,
            fontsize=8.3,
            color="#1A202C",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFFFFF", edgecolor="#CBD5E0", alpha=0.92, linewidth=0.75),
            zorder=5,
        )
        add_bottom_panel_caption(ax, cap, y_offset=-0.225)

    # Shared figure-level legend at top
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = [
        Line2D([0], [0], color=PALETTE["navy"], lw=1.4, label="公交车辆时空轨迹"),
        Line2D([0], [0], color=PALETTE["amber"], lw=2.6, label="驻站控制干预时长 (≥5 s)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#FEE2E2", markeredgecolor=PALETTE["crimson"], markeredgewidth=1.1, markersize=6, label="串车事件 (前向时距 <0.5h*)"),
        Patch(facecolor="#FEF3C7", edgecolor="#E2E8F0", alpha=0.6, label="高频客流跃迁波峰区"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.985),
        ncol=4,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E0",
        prop=ZH_SONG,
    )

    out_path = OUT_FIG_DIR / "fig3_singleline_marey.png"
    fig.savefig(out_path, dpi=400)
    plt.close(fig)
    return out_path


def build_fig3_multiline_marey() -> Path:
    """Ch 3 stationary baseline Marey diagram (1x3: Zero, Source SAC, RE-SAC — zero forward leak of Ch 4 CS-BAPR)."""
    data = json.loads((DIAG_DIR / "multiline_marey.json").read_text())
    scene = data["normal"]

    panels = [
        ("zero", "(a) 无附加驻站基线", PALETTE["slate"]),
        ("sac", "(b) 源域SAC控制", PALETTE["blue"]),
        ("resac", "(c) 本文RE-SAC驻站控制", PALETTE["purple"]),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.45), sharex=True, sharey=True, dpi=400)
    fig.subplots_adjust(left=0.056, right=0.988, top=0.875, bottom=0.225, wspace=0.08)

    t_lo, t_hi = 4200.0, 10500.0  # 70..175 min representative peak operational window

    for idx, (arm_key, cap, col) in enumerate(panels):
        ax = axes[idx]
        pts = scene[arm_key]
        segs, bunch_pts, st = extract_bus_segments(pts, "station_idx", t_lo, t_hi, direction_filter=None)

        for seg in segs:
            xs = [float(p["sim_time"]) / 60.0 for p in seg]
            ys = [int(p["station_idx"]) + 1 for p in seg]
            ax.plot(xs, ys, color=col, linewidth=1.25, alpha=0.88, zorder=2)
            for p in seg:
                h_s = float(p["hold_sec"])
                if h_s >= 5.0:
                    t0 = float(p["sim_time"]) / 60.0
                    y0 = int(p["station_idx"]) + 1
                    ax.plot(
                        [t0, t0 + h_s / 60.0],
                        [y0, y0],
                        color=PALETTE["amber"],
                        linewidth=2.2,
                        solid_capstyle="butt",
                        zorder=3,
                    )

        if bunch_pts:
            bx = [float(p["sim_time"]) / 60.0 for p in bunch_pts]
            by = [int(p["station_idx"]) + 1 for p in bunch_pts]
            ax.scatter(
                bx,
                by,
                s=26,
                facecolors="#FEE2E2",
                edgecolors=PALETTE["crimson"],
                linewidths=1.1,
                marker="o",
                zorder=4,
            )

        ax.set_xlim(t_lo / 60.0, t_hi / 60.0)
        ax.set_ylim(0.5, 38.8)
        ax.set_yticks([1, 10, 20, 30, 38])
        ax.grid(True, linestyle="--", linewidth=0.45, color="#CBD5E0", alpha=0.65)
        ax.set_xlabel("仿真时间 / min", fontproperties=ZH_SONG, fontsize=10.0)
        if idx == 0:
            ax.set_ylabel("代表走廊站点序号 (102路下行)", fontproperties=ZH_SONG, fontsize=10.0)

        imb_vals = [abs(float(p["fwd_hw_sec"]) - float(p["bwd_hw_sec"])) for p in pts]
        mean_imb = float(np.mean(imb_vals)) if imb_vals else 0.0
        badge = (
            f"串车率: {st['bunch_pct']:.1f}% ({st['bunch_count']}次)\n"
            f"前后时距不均衡度: {mean_imb:.1f} s | 平均附加驻站: {st['mean_hold']:.1f} s"
        )
        ax.text(
            0.030,
            0.962,
            badge,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontproperties=ZH_SONG,
            fontsize=8.0,
            color="#1A202C",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFFFF", edgecolor="#CBD5E0", alpha=0.92, linewidth=0.75),
            zorder=5,
        )
        add_bottom_panel_caption(ax, cap, y_offset=-0.245)

    from matplotlib.lines import Line2D

    handles = [
        Line2D([0], [0], color=PALETTE["navy"], lw=1.4, label="走廊车辆时空轨迹"),
        Line2D([0], [0], color=PALETTE["amber"], lw=2.6, label="驻站控制时长 (≥5 s)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#FEE2E2", markeredgecolor=PALETTE["crimson"], markeredgewidth=1.1, markersize=6, label="串车事件 (<0.5h*)"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.985),
        ncol=3,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E0",
        prop=ZH_SONG,
    )

    out_path = OUT_FIG_DIR / "fig3_multiline_marey.png"
    fig.savefig(out_path, dpi=400)
    plt.close(fig)
    return out_path


def build_fig4_multiline_marey_pulse3() -> Path:
    """Ch 4 3x pulse shock Marey diagram (2x2: Zero, Source SAC, Ch 3 RE-SAC, Ch 4 CS-BAPR)."""
    data = json.loads((DIAG_DIR / "multiline_marey.json").read_text())
    scene = data["pulse3"]

    panels = [
        ("zero", "(a) 无附加驻站基线", PALETTE["slate"]),
        ("sac", "(b) 源域SAC控制", PALETTE["blue"]),
        ("resac", "(c) 第3章RE-SAC驻站控制", PALETTE["purple"]),
        ("csbapr", "(d) 本文CS-BAPR条件符号控制", PALETTE["teal"]),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.6), sharex=True, sharey=True, dpi=400)
    fig.subplots_adjust(left=0.068, right=0.985, top=0.915, bottom=0.115, hspace=0.31, wspace=0.09)

    t_lo, t_hi = 4200.0, 10500.0  # 70..175 min covering pre-shock, [90,150]m 3x pulse, and recovery

    for idx, (arm_key, cap, col) in enumerate(panels):
        ax = axes[idx // 2, idx % 2]
        pts = scene[arm_key]
        segs, bunch_pts, st = extract_bus_segments(pts, "station_idx", t_lo, t_hi, direction_filter=None)

        ax.axvspan(90.0, 150.0, color="#FED7D7", alpha=0.30, zorder=0)
        ax.axvline(90.0, color=PALETTE["crimson"], linestyle="--", linewidth=0.8, alpha=0.65, zorder=1)
        ax.axvline(150.0, color=PALETTE["crimson"], linestyle="--", linewidth=0.8, alpha=0.65, zorder=1)

        for seg in segs:
            xs = [float(p["sim_time"]) / 60.0 for p in seg]
            ys = [int(p["station_idx"]) + 1 for p in seg]
            ax.plot(xs, ys, color=col, linewidth=1.3, alpha=0.88, zorder=2)
            for p in seg:
                h_s = float(p["hold_sec"])
                if h_s >= 5.0:
                    t0 = float(p["sim_time"]) / 60.0
                    y0 = int(p["station_idx"]) + 1
                    ax.plot(
                        [t0, t0 + h_s / 60.0],
                        [y0, y0],
                        color=PALETTE["amber"],
                        linewidth=2.3,
                        solid_capstyle="butt",
                        zorder=3,
                    )

        if bunch_pts:
            bx = [float(p["sim_time"]) / 60.0 for p in bunch_pts]
            by = [int(p["station_idx"]) + 1 for p in bunch_pts]
            ax.scatter(
                bx,
                by,
                s=28,
                facecolors="#FEE2E2",
                edgecolors=PALETTE["crimson"],
                linewidths=1.15,
                marker="o",
                zorder=4,
            )

        ax.set_xlim(t_lo / 60.0, t_hi / 60.0)
        ax.set_ylim(0.5, 38.8)
        ax.set_yticks([1, 10, 20, 30, 38])
        ax.grid(True, linestyle="--", linewidth=0.45, color="#CBD5E0", alpha=0.65)
        ax.set_xlabel("仿真时间 / min", fontproperties=ZH_SONG, fontsize=10.0)
        if idx % 2 == 0:
            ax.set_ylabel("代表走廊站点序号 (102路下行)", fontproperties=ZH_SONG, fontsize=10.0)

        imb_vals = [abs(float(p["fwd_hw_sec"]) - float(p["bwd_hw_sec"])) for p in pts]
        mean_imb = float(np.mean(imb_vals)) if imb_vals else 0.0
        badge = (
            f"串车率: {st['bunch_pct']:.1f}% ({st['bunch_count']}次) | 到站决策事件: {len(pts)}次\n"
            f"前后时距不均衡度: {mean_imb:.1f} s | 平均附加驻站: {st['mean_hold']:.1f} s"
        )
        ax.text(
            0.028,
            0.962,
            badge,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontproperties=ZH_SONG,
            fontsize=8.3,
            color="#1A202C",
            bbox=dict(boxstyle="round,pad=0.26", facecolor="#FFFFFF", edgecolor="#CBD5E0", alpha=0.92, linewidth=0.75),
            zorder=5,
        )
        add_bottom_panel_caption(ax, cap, y_offset=-0.215)

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = [
        Line2D([0], [0], color=PALETTE["navy"], lw=1.4, label="走廊车辆时空轨迹"),
        Line2D([0], [0], color=PALETTE["amber"], lw=2.6, label="驻站控制时长 (≥5 s)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#FEE2E2", markeredgecolor=PALETTE["crimson"], markeredgewidth=1.1, markersize=6, label="串车事件 (<0.5h*)"),
        Patch(facecolor="#FED7D7", edgecolor=PALETTE["crimson"], alpha=0.45, label="3倍脉冲客流冲击窗 (90–150 min)"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.985),
        ncol=4,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E0",
        prop=ZH_SONG,
    )

    out_path = OUT_FIG_DIR / "fig4_multiline_marey_pulse3.png"
    fig.savefig(out_path, dpi=400)
    plt.close(fig)
    return out_path


def build_fig4_bocd_shock_trace() -> Path:
    bocd = json.loads((DIAG_DIR / "bocd_shock_trace.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.35), dpi=400)
    fig.subplots_adjust(left=0.062, right=0.988, top=0.875, bottom=0.245, wspace=0.24)

    cfgs = [
        ("pulse3", "3倍脉冲冲击 (pulse3)", PALETTE["blue"], "-"),
        ("pulse5", "5倍脉冲冲击 (pulse5)", PALETTE["vermilion"], "--"),
    ]

    for ax in axes:
        ax.axvspan(90.0, 150.0, color="#FED7D7", alpha=0.30, zorder=0)
        ax.axvline(5200.0 / 60.0, color=PALETTE["slate"], linestyle=":", linewidth=0.80, alpha=0.75)
        ax.axvline(90.0, color=PALETTE["crimson"], linestyle="--", linewidth=0.90, alpha=0.75)
        ax.axvline(150.0, color=PALETTE["crimson"], linestyle="--", linewidth=0.90, alpha=0.75)
        ax.grid(True, linestyle="--", linewidth=0.45, color="#CBD5E0", alpha=0.65)
        ax.set_xlabel("仿真时间 / min", fontproperties=ZH_SONG, fontsize=10.0)

    # Panel (a): Corridor Waiting Queue Evolution under 3x vs 5x shock
    for key, lbl, col, ls in cfgs:
        arr = [r for r in bocd[key] if 30.0 <= r["time_sec"] / 60.0 <= 230.0 and r["mean_waiting"] > 0]
        ts = [r["time_sec"] / 60.0 for r in arr]
        wt = [r["mean_waiting"] for r in arr]
        axes[0].plot(ts, wt, color=col, linestyle=ls, linewidth=1.65, label=lbl)
    axes[0].set_xlim(30.0, 230.0)
    axes[0].set_ylabel("走廊平均站台滞留候车人数 / 人", fontproperties=ZH_SONG, fontsize=10.0)
    add_bottom_panel_caption(axes[0], "(a) 脉冲冲击下走廊站台候车负荷演化", y_offset=-0.235)

    # Panel (b): Diagnostic waiting-queue deviation proxy
    for key, lbl, col, ls in cfgs:
        arr = [r for r in bocd[key] if 30.0 <= r["time_sec"] / 60.0 <= 230.0]
        ts = [r["time_sec"] / 60.0 for r in arr]
        surp = [r["surprise"] for r in arr]
        axes[1].plot(ts, surp, color=col, linestyle=ls, linewidth=1.65, label=lbl)
    axes[1].set_xlim(30.0, 230.0)
    axes[1].set_ylabel("候车队列表征派生偏离度代理", fontproperties=ZH_SONG, fontsize=9.8)
    add_bottom_panel_caption(axes[1], "(b) 基于站台候车队列表征的派生偏离度响应", y_offset=-0.235)

    # Panel (c): Derived effective conservatism proxy beta_eff(t) vs fixed baseline beta_0 = -2.0
    for key, lbl, col, ls in cfgs:
        arr = [r for r in bocd[key] if 30.0 <= r["time_sec"] / 60.0 <= 230.0]
        ts = [r["time_sec"] / 60.0 for r in arr]
        beta = [r["effective_beta"] for r in arr]
        axes[2].plot(ts, beta, color=col, linestyle=ls, linewidth=1.65, label=lbl)
    axes[2].set_xlim(30.0, 230.0)
    axes[2].axhline(-2.0, color=PALETTE["slate"], linestyle="-.", linewidth=1.15, label=r"静态保守基准 (-2.0)")
    axes[2].set_ylim(-2.82, -1.94)
    axes[2].set_ylabel(r"派生保守调制代理 $\tilde{\beta}_{\mathrm{diag}}(t)$", fontproperties=ZH_SONG, fontsize=9.8)
    add_bottom_panel_caption(axes[2], "(c) 派生置信下界调制代理轨迹（由候车响应映射）", y_offset=-0.235)

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = [
        Line2D([0], [0], color=PALETTE["blue"], lw=1.6, ls="-", label="3倍脉冲 (90–150 min)"),
        Line2D([0], [0], color=PALETTE["vermilion"], lw=1.6, ls="--", label="5倍脉冲 (90–130 min)"),
        Line2D([0], [0], color=PALETTE["slate"], lw=1.1, ls=":", label="冲击前基线固定时刻 (86.7 min)"),
        Line2D([0], [0], color=PALETTE["slate"], lw=1.2, ls="-.", label="静态保守基准 (-2.0)"),
        Patch(facecolor="#FED7D7", edgecolor=PALETTE["crimson"], alpha=0.45, label="3倍脉冲注入窗 (90–150 min)"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.51, 0.992),
        ncol=5,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E0",
        prop=ZH_SONG,
        fontsize=8.3,
        handlelength=1.8,
        columnspacing=0.9,
    )

    out_path = OUT_FIG_DIR / "fig4_bocd_shock_trace.png"
    fig.savefig(out_path, dpi=400)
    plt.close(fig)
    return out_path


def resolve_line_order() -> list[str]:
    """Read exact line_map key order from offline-sumo Changsha route XML if available."""
    rou_candidates = [
        Path("/home/erzhu419/mine_code/offline-sumo/env/data/changsha/bus.rou.xml"),
        Path("/home/erzhu419/mine_code/Thesis/experiments/enhancement_v1/runtime/cs/offline-sumo/env/data/changsha/bus.rou.xml"),
    ]
    # Also check sim.py sorted line IDs
    t21 = json.loads((OUT_FIG_DIR / "table2_1_changsha_lines.json").read_text())
    by_stops = {}
    all_lids = []
    for r in t21["table2_1_rows"]:
        for det in (r["s_detail"], r["x_detail"]):
            all_lids.append((det["line_id"], f"{r['line_name']}{det['direction_cn'].split()[0]}", det["n_stops"]))
            by_stops[det["line_id"]] = f"{r['line_name']}{det['direction_cn'].split()[0]} ({det['line_id']})"
    # Standard lexicographical order used by MultiLineEnv: 102S, 102X, 122S, 122X, 311S, 311X, 406S, 406X, 705S, 705X, 7S, 7X
    lex = sorted(all_lids, key=lambda x: x[0])
    return [f"{x[1]} ({x[0]})" for x in lex]


def format_top_terms(eq_str: str, max_terms: int = 5) -> str:
    tokens = eq_str.strip().split()
    picked = tokens[:max_terms]
    s = " ".join(picked)
    if len(tokens) > max_terms:
        s += f" + … (共{len(tokens)}项)"
    return s


def build_table4_sindy_json() -> Path:
    sindy = json.loads((DIAG_DIR / "sindy_equations_summary.json").read_text())
    line_labels = resolve_line_order()

    rows = []
    for item in sindy["lines"]:
        idx = int(item["line_index"])
        eq_hw = item["equations"].get("cost_step_norm") or item["equations"].get("cost_headway_norm", "0.0")
        n_hw_terms = len(eq_hw.strip().split()) if eq_hw.strip() != "0.0" else 0
        hw_sparsity_pct = 100.0 * (1.0 - n_hw_terms / float(item["library_size"]))
        rows.append(
            dict(
                line_index=idx,
                line_label=line_labels[idx] if idx < len(line_labels) else f"方向线路 {idx}",
                library_size=int(item["library_size"]),
                overall_sparsity_pct=round(float(item["overall_zero_fraction"]) * 100.0, 1),
                hw_cost_active_terms=n_hw_terms,
                hw_cost_sparsity_pct=round(hw_sparsity_pct, 1),
                headway_cost_r2=round(float(item["headway_cost_r2"]), 3),
                headway_cost_mse=round(float(item["headway_cost_mse"]), 4),
                increment_mse=round(float(item["increment_mse"]), 4),
                dominant_headway_cost_polynomial=format_top_terms(eq_hw, max_terms=5),
                full_headway_cost_polynomial=eq_hw,
            )
        )

    summary = dict(
        seed=sindy["seed"],
        polynomial_degree=sindy["degree"],
        stlsq_threshold=sindy["stlsq_threshold"],
        library_size=78,
        mean_overall_sparsity_pct=round(float(np.mean([r["overall_sparsity_pct"] for r in rows])), 1),
        mean_headway_cost_r2=round(float(np.mean([r["headway_cost_r2"] for r in rows])), 3),
        mean_headway_cost_mse=round(float(np.mean([r["headway_cost_mse"] for r in rows])), 4),
        rows=rows,
    )
    out_path = OUT_FIG_DIR / "table4_sindy_equations.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return out_path


def main() -> None:
    p1 = build_fig3_singleline_marey()
    print("Rendered:", p1)
    p2 = build_fig3_multiline_marey()
    print("Rendered:", p2)
    p2b = build_fig4_multiline_marey_pulse3()
    print("Rendered:", p2b)
    p3 = build_fig4_bocd_shock_trace()
    print("Rendered:", p3)
    p4 = build_table4_sindy_json()
    print("Exported:", p4)


if __name__ == "__main__":
    main()
