#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate PPT-dedicated large-font, aspect-ratio-optimized, whitespace-trimmed figures
for ALL 20 thesis figures embedded in the CSU PhD Defense PPT.

CRITICAL SAFETY GUARANTEE:
  - NEVER touches `latex_thesis/figures/` or `experiments/thesis_revision_20261115/figures/out/`.
  - Redirects `style_utils.OUT_FIG_DIR` to `defense_ppt/assets/ppt_figs/_tmp/` and writes final
    auto-trimmed PNGs cleanly into `defense_ppt/assets/ppt_figs/fig*.png`.
  - Upgrades thin SimSun hairlines to crisp Microsoft YaHei (+ Times New Roman / STIX math),
    enlarges fonts for auditorium projector legibility, tunes canvas aspect ratios to match
    each slide's exact slot, and enforces automated overflow & caption-collision guards.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import sys
import traceback

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.text import Text
from PIL import Image, ImageChops

THESIS = Path("/home/erzhu419/mine_code/Thesis")
FIG_SCRIPTS_DIR = THESIS / "experiments/thesis_revision_20261115/figures"
PPT_FIG_DIR = THESIS / "defense_ppt/assets/ppt_figs"
TMP_DIR = PPT_FIG_DIR / "_tmp"
FONT_DIR = Path("/mnt/c/Windows/Fonts")

PPT_FIG_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR.mkdir(parents=True, exist_ok=True)

# Register Windows crisp sans-serif + serif fonts once
for fn in ("msyh.ttc", "msyhbd.ttc", "simhei.ttf", "simsun.ttc", "times.ttf", "timesbd.ttf"):
    p = FONT_DIR / fn
    if p.exists():
        fm.fontManager.addfont(str(p))

FP_YAHEI = fm.FontProperties(fname=str(FONT_DIR / "msyh.ttc"))
FP_YAHEI_BOLD = fm.FontProperties(fname=str(FONT_DIR / "msyhbd.ttc"))
FP_MIXED_REG = fm.FontProperties(family=["Times New Roman", "Microsoft YaHei"])
FP_MIXED_BOLD = fm.FontProperties(family=["Times New Roman", "Microsoft YaHei"], weight="bold")
FP_TIMES = fm.FontProperties(fname=str(FONT_DIR / "times.ttf"))
FP_TIMES_BOLD = fm.FontProperties(fname=str(FONT_DIR / "timesbd.ttf"))


def _has_cjk(s: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in s)


def _pick_ppt_fp(text: str, bold: bool = False) -> fm.FontProperties:
    if not _has_cjk(text) and "$" not in text:
        return FP_TIMES_BOLD if bold else FP_TIMES
    if "$" in text:
        return FP_YAHEI_BOLD if bold else FP_YAHEI
    return FP_MIXED_BOLD if bold else FP_MIXED_REG


def trim_white_png(src: Path, dst: Path, pad_px: int = 14) -> tuple[int, int]:
    with Image.open(src) as im:
        rgb = im.convert("RGB")
        bg = Image.new("RGB", rgb.size, (255, 255, 255))
        diff = ImageChops.difference(rgb, bg)
        bbox = diff.getbbox()
        if bbox:
            x0 = max(0, bbox[0] - pad_px)
            y0 = max(0, bbox[1] - pad_px)
            x1 = min(rgb.width, bbox[2] + pad_px)
            y1 = min(rgb.height, bbox[3] + pad_px)
            out_im = rgb.crop((x0, y0, x1, y1))
        else:
            out_im = rgb
        out_im.save(dst, dpi=(350, 350))
        return out_im.size


# =============================================================================
# 1. Dedicated Large-Font PPT Renderer for Fig 1-1 (Slide 6, slot 5.65 x 6.00 in)
# =============================================================================
def build_ppt_fig1_1() -> Path:
    fig, ax = plt.subplots(figsize=(8.6, 9.4), dpi=350)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    checked: list[tuple[Text, tuple[float, float, float, float]]] = []

    def draw_box(x, y, w, h, title, body="", fc="#FFFFFF", title_fc="#EDF2F7",
                 ec="#1E293B", lw=1.25, title_fs=12.6, body_fs=11.4):
        outer = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.0,rounding_size=0.011",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
        )
        ax.add_patch(outer)
        if body:
            th = min(h * 0.35, 0.044)
            band = Rectangle((x, y + h - th), w, th, facecolor=title_fc, edgecolor="none", zorder=2.5)
            band.set_clip_path(outer)
            ax.add_patch(band)
            outer_border = FancyBboxPatch(
                (x, y), w, h,
                boxstyle="round,pad=0.0,rounding_size=0.011",
                facecolor="none", edgecolor=ec, linewidth=lw, zorder=4
            )
            ax.add_patch(outer_border)
            ax.plot([x, x + w], [y + h - th, y + h - th], color=ec, lw=lw * 0.75, zorder=4)
            t1 = ax.text(
                x + w / 2, y + h - th / 2, title,
                ha="center", va="center", fontproperties=FP_YAHEI_BOLD, fontsize=title_fs,
                color="#0F172A", zorder=5
            )
            t2 = ax.text(
                x + w / 2, y + (h - th) / 2, body,
                ha="center", va="center", fontproperties=FP_YAHEI, fontsize=body_fs,
                color="#1E293B", linespacing=1.28, zorder=5
            )
            checked.append((t1, (x, y + h - th, w, th)))
            checked.append((t2, (x, y, w, h - th)))
        else:
            t1 = ax.text(
                x + w / 2, y + h / 2, title,
                ha="center", va="center", fontproperties=FP_YAHEI_BOLD, fontsize=title_fs,
                color="#0F172A", linespacing=1.25, zorder=5
            )
            checked.append((t1, (x, y, w, h)))

    def arrow(x1, y1, x2, y2, ls="-", lw=1.35):
        ax.add_patch(FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=6.5,head_width=4.0",
            linestyle=ls, linewidth=lw, color="#1E293B", zorder=6
        ))

    # Full-width layout (0.015 .. 0.985) gives 11% wider boxes than thesis version!
    draw_box(0.015, 0.930, 0.970, 0.056,
             "从仿真到现实的公交系统驻站控制方法研究技术路线",
             fc="#EBF2FA", ec="#0B3969", lw=1.5, title_fs=14.8)

    draw_box(0.015, 0.788, 0.462, 0.115,
             "第1章  问题界定与研究脉络",
             "双向按时刻表逐站驻站与跨班次周转\n以目标数据可得性与仿真可信度为主轴\n界定 Sim-to-Real 分布偏移核心挑战",
             title_fs=12.4, body_fs=11.0)
    draw_box(0.523, 0.788, 0.462, 0.115,
             "第2章  统一建模与双保真平台",
             "事件驱动半马尔可夫驻站决策统一模型\n长沙6线走廊简易仿真与 SUMO 高保真代理\n车头时距均衡与乘客广义时间成本指标",
             title_fs=12.4, body_fs=11.0)
    arrow(0.246, 0.930, 0.246, 0.903)
    arrow(0.754, 0.930, 0.754, 0.903)
    arrow(0.477, 0.845, 0.523, 0.845)

    draw_box(0.015, 0.724, 0.462, 0.039, "运行条件与核心科学问题（逐章递进）", fc="#E2E8F0", lw=1.1, title_fs=12.0)
    draw_box(0.523, 0.724, 0.462, 0.039, "所提核心方法与关键机制", fc="#E2E8F0", lw=1.1, title_fs=12.0)
    arrow(0.246, 0.788, 0.246, 0.763)
    arrow(0.754, 0.788, 0.754, 0.763)

    rows = [
        (0.576, "第3章  平稳随机环境（无目标转移）",
         "车队交互样本悬殊，随机扰动与\n样本稀疏引发动作价值过估计",
         "RE-SAC：类别嵌入共享与双重不确定性正则",
         "四元类别嵌入共享与权重/集成分歧双重正则\n单/多线迁移验证与双尺度时刻表联调边界"),
        (0.425, "第4章  非平稳时变环境（无目标转移）",
         "客流脉冲与模式切换致历史经验失配\n分布外状态下策略外推响应失稳",
         "BAPR / CS-BAPR：条件识别与符号约束",
         "变点/双窗口偏离追踪调节保守强度\n条件符号理论原型与双分支工程实现协同验证"),
        (0.274, "第5章  标定可信跨保真（离线集+简易仿真）",
         "目标域禁止在线试错，纯离线覆盖受限\n简易仿真与 SUMO 存在微观动力学差异",
         "公交H2O+：离线初始化与双域混合训练",
         "十维 Sim-to-Real 鸿沟量化与并发车组编码\nIQL 离线初始化＋双判别器加权混训与偏差评测"),
        (0.123, "第6章  持续标定偏差（离线集+有偏仿真）",
         "简易仿真标定不足产生持续动力学偏移\n无模型混合回放与长时域权重发生退化",
         "MC-WM：模型修正世界模型与置信递推",
         "六分支世界模型＋校准集残差/直接双族路由\n有效时域归一化置信递推与 1%–75% 失配验证"),
    ]
    bh = 0.125
    for idx, (y0, lt, lb, rt, rb) in enumerate(rows):
        draw_box(0.015, y0, 0.462, bh, lt, lb, title_fc="#F1F5F9", title_fs=11.6, body_fs=11.0)
        draw_box(0.523, y0, 0.462, bh, rt, rb, title_fc="#F1F5F9", title_fs=11.6, body_fs=10.8)
        arrow(0.477, y0 + bh / 2, 0.523, y0 + bh / 2)
        if idx == 0:
            arrow(0.246, 0.724, 0.246, y0 + bh)
            arrow(0.754, 0.724, 0.754, y0 + bh)
        else:
            prev_y0 = rows[idx - 1][0]
            arrow(0.246, prev_y0, 0.246, y0 + bh)
            arrow(0.754, prev_y0, 0.754, y0 + bh)

    draw_box(0.015, 0.016, 0.970, 0.078,
             "第7章  全文总结、工程边界与未来展望",
             "跨章纵向对照验证（简易仿真与 SUMO 高保真代理） ｜ 凝练方法适用边界与实车落地路线",
             title_fc="#EBF2FA", ec="#0B3969", title_fs=12.4, body_fs=11.2)
    arrow(0.246, 0.123, 0.246, 0.094)
    arrow(0.754, 0.123, 0.754, 0.094)

    # Auto-fit every text strictly inside its box
    pad_px = 7.0
    for _ in range(25):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        shrunk = False
        for artist, (bx, by, bw, bh_box) in checked:
            ext = artist.get_window_extent(renderer)
            p0, p1 = ax.transData.transform([(bx, by), (bx + bw, by + bh_box)])
            if ext.x0 < p0[0] + pad_px or ext.x1 > p1[0] - pad_px or ext.y0 < p0[1] + pad_px * 0.6 or ext.y1 > p1[1] - pad_px * 0.6:
                fs = float(artist.get_fontsize())
                if fs > 8.0:
                    artist.set_fontsize(round(fs - 0.25, 2))
                    shrunk = True
        if not shrunk:
            break

    plt.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    tmp_out = TMP_DIR / "fig1-1_raw.png"
    fig.savefig(tmp_out, dpi=350, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)
    dst = PPT_FIG_DIR / "fig1-1.png"
    sz = trim_white_png(tmp_out, dst, pad_px=12)
    print(f"[OK] fig1-1.png -> {sz}")
    return dst


# =============================================================================
# 2. Per-figure PPT Enhancement Config for ALL Empirical Plots & Schematics
# =============================================================================
# Empirical plots config:
#   figsize: override (w, h) in inches to match PPT slot AR cleanly!
#   scale_label / scale_tick / scale_title / scale_legend / scale_annot: font scale multipliers
#   adjust: optional fig.subplots_adjust overrides
EMPIRICAL_CFG: dict[str, dict] = {
    "fig2_1_changsha_corridor.png": dict(
        out_name="fig2-1.png",
        figsize=(13.0, 7.3),
        scale_label=1.35, scale_tick=1.28, scale_title=1.30, scale_legend=1.16, scale_annot=1.32,
        min_label=13.5, min_tick=12.0, min_title=14.0, min_legend=11.0, min_annot=10.8,
        adjust=dict(bottom=0.24, top=0.92, wspace=0.18),
        fig_legend_anchor=(0.5, 0.005),
    ),
    "fig3_multiline_curves.png": dict(
        out_name="fig3-8.png",
        figsize=(13.6, 4.40),
        scale_label=1.24, scale_tick=1.26, scale_title=1.28, scale_legend=1.24, scale_annot=1.24,
        min_label=12.6, min_tick=11.8, min_title=13.2, min_legend=10.8, min_annot=10.8,
        adjust=dict(left=0.072, right=0.985, top=0.93, bottom=0.25, wspace=0.24),
        caption_extra_dy=-0.03,
        wrap_long_ylabel=True,
    ),
    "fig3_multiline_marey.png": dict(
        out_name="fig3-9.png",
        figsize=(13.6, 4.05),
        scale_label=1.38, scale_tick=1.35, scale_title=1.35, scale_legend=1.28, scale_annot=1.28,
        min_label=14.0, min_tick=12.5, min_title=13.8, min_legend=11.2, min_annot=11.0,
        adjust=dict(left=0.058, right=0.988, top=0.87, bottom=0.26, wspace=0.11),
        caption_extra_dy=-0.03,
    ),
    "fig4_multiline_curves.png": dict(
        out_name="fig4-4.png",
        figsize=(13.6, 4.55),
        scale_label=1.22, scale_tick=1.18, scale_title=1.28, scale_legend=1.22, scale_annot=1.22,
        min_label=12.4, min_tick=11.0, min_title=13.2, min_legend=10.6, min_annot=10.2,
        adjust=dict(left=0.075, right=0.985, top=0.93, bottom=0.26, wspace=0.28),
        caption_extra_dy=-0.03,
        wrap_long_ylabel=True,
    ),
    "fig4_multiline_marey_pulse3.png": dict(
        out_name="fig4-5.png",
        figsize=(11.8, 7.6),
        scale_label=1.38, scale_tick=1.34, scale_title=1.35, scale_legend=1.30, scale_annot=1.28,
        min_label=14.0, min_tick=12.5, min_title=13.8, min_legend=11.4, min_annot=11.0,
        adjust=dict(left=0.070, right=0.985, top=0.91, bottom=0.14, hspace=0.40, wspace=0.15),
        caption_extra_dy=-0.03,
    ),
    "fig5_fidelity_quant.png": dict(
        out_name="fig5-9.png",
        figsize=(13.4, 9.4),
        scale_label=1.26, scale_tick=1.22, scale_title=1.16, scale_legend=1.12, scale_annot=1.14,
        min_label=12.8, min_tick=11.2, min_title=12.6, min_legend=9.6, min_annot=9.5,
        adjust=dict(left=0.075, right=0.920, bottom=0.09, top=0.94, wspace=0.35, hspace=0.38),
        fit_wide_labels=True,
    ),
    "fig5_task2_curves.png": dict(
        out_name="fig5-10.png",
        figsize=(14.4, 4.30),
        scale_label=1.24, scale_tick=1.18, scale_title=1.28, scale_legend=1.22, scale_annot=1.20,
        min_label=12.6, min_tick=11.0, min_title=13.2, min_legend=10.6, min_annot=10.2,
        adjust=dict(left=0.068, right=0.985, top=0.92, bottom=0.26, wspace=0.56),
        caption_extra_dy=-0.03,
        wrap_long_ylabel=True,
    ),
    "fig5_mismatch_sweep.png": dict(
        out_name="fig5-12.png",
        figsize=(14.6, 8.9),
        scale_label=1.18, scale_tick=1.12, scale_title=1.16, scale_legend=1.22, scale_annot=1.16,
        min_label=11.8, min_tick=10.2, min_title=11.8, min_legend=11.2, min_annot=10.0,
        adjust=dict(left=0.068, right=0.935, top=0.89, bottom=0.12, hspace=0.52, wspace=0.34),
        caption_extra_dy=-0.03,
        fit_wide_labels=True,
    ),
    "fig6_convergence_curves.png": dict(
        out_name="fig6-3.png",
        figsize=(14.4, 4.35),
        scale_label=1.24, scale_tick=1.18, scale_title=1.28, scale_legend=1.20, scale_annot=1.18,
        min_label=12.6, min_tick=11.0, min_title=13.0, min_legend=10.4, min_annot=10.0,
        adjust=dict(left=0.068, right=0.985, top=0.88, bottom=0.25, wspace=0.46),
        caption_extra_dy=-0.03,
        wrap_long_ylabel=True,
    ),
    "fig6_mismatch_sweep.png": dict(
        out_name="fig6-5.png",
        figsize=(14.8, 8.9),
        scale_label=1.18, scale_tick=1.10, scale_title=1.16, scale_legend=1.20, scale_annot=1.16,
        min_label=11.8, min_tick=10.0, min_title=11.8, min_legend=11.0, min_annot=10.0,
        adjust=dict(left=0.068, right=0.935, top=0.88, bottom=0.12, hspace=0.52, wspace=0.34),
        caption_extra_dy=-0.03,
        fit_wide_labels=True,
    ),
    "fig6_routing_evolution.png": dict(
        out_name="fig6-6.png",
        figsize=(13.2, 4.45),
        scale_label=1.36, scale_tick=1.30, scale_title=1.34, scale_legend=1.26, scale_annot=1.26,
        min_label=13.8, min_tick=11.8, min_title=13.6, min_legend=11.0, min_annot=10.5,
        adjust=dict(left=0.068, right=0.985, top=0.89, bottom=0.25, wspace=0.24),
        caption_extra_dy=-0.04,
    ),
    "fig6_sumo_marey_corridor.png": dict(
        out_name="fig6-9.png",
        figsize=(12.0, 8.6),
        scale_label=1.35, scale_tick=1.30, scale_title=1.32, scale_legend=1.26, scale_annot=1.26,
        min_label=13.6, min_tick=12.0, min_title=13.4, min_legend=10.8, min_annot=10.4,
        adjust=dict(left=0.072, right=0.980, top=0.93, bottom=0.13, hspace=0.44, wspace=0.23),
        caption_extra_dy=-0.03,
    ),
    "fig6_hold_spatiotemporal_quant.png": dict(
        out_name="fig6-10.png",
        figsize=(13.6, 9.4),
        scale_label=1.22, scale_tick=1.18, scale_title=1.22, scale_legend=1.10, scale_annot=1.14,
        min_label=12.4, min_tick=10.8, min_title=12.6, min_legend=9.4, min_annot=9.4,
        adjust=dict(left=0.072, right=0.925, bottom=0.14, top=0.94, hspace=0.50, wspace=0.34),
        caption_extra_dy=-0.03,
        extra_ylim_headroom=True,
    ),
}

SCHEMATIC_MAP: dict[str, dict] = {
    "fig3_2_event_loop.png": dict(out_name="fig3-2.png", w_scale=0.82, h_scale=0.70, font_boost=1.20, title_boost=1.12, pad_px=7.0),
    "fig3_4_resac_arch.png": dict(out_name="fig3-4.png", w_scale=0.76, h_scale=0.72, font_boost=1.26, title_boost=1.20, pad_px=6.5),
    "fig4_2_csbapr_arch.png": dict(out_name="fig4-2.png", w_scale=0.76, h_scale=0.72, font_boost=1.26, title_boost=1.20, pad_px=6.5),
    "fig5_2_data_split.png": dict(out_name="fig5-2.png", w_scale=0.84, h_scale=0.58, font_boost=1.32, title_boost=1.24, pad_px=6.5),
    "fig5_4_h2oplus_arch.png": dict(out_name="fig5-4.png", w_scale=0.76, h_scale=0.72, font_boost=1.26, title_boost=1.20, pad_px=6.5),
    "fig6_2_mcwm_arch.png": dict(out_name="fig6-2.png", w_scale=0.76, h_scale=0.72, font_boost=1.26, title_boost=1.08, pad_px=6.5),
}


def _restyle_text(t: Text, scale: float, floor_pt: float, cap_pt: float = 19.0, make_bold: bool = False) -> None:
    txt = t.get_text()
    if not txt or not txt.strip():
        return
    cur = float(t.get_fontsize() or 10.0)
    new_sz = min(cap_pt, max(floor_pt, round(cur * scale, 1)))
    t.set_fontproperties(_pick_ppt_fp(txt, bold=make_bold))
    t.set_fontsize(new_sz)


def enhance_empirical_figure(fig: Figure, cfg: dict) -> None:
    if "figsize" in cfg:
        fig.set_size_inches(*cfg["figsize"], forward=True)
    if "adjust" in cfg:
        try:
            fig.subplots_adjust(**cfg["adjust"])
        except Exception:
            pass

    s_lbl = cfg.get("scale_label", 1.35)
    s_tck = cfg.get("scale_tick", 1.30)
    s_tit = cfg.get("scale_title", 1.32)
    s_leg = cfg.get("scale_legend", 1.25)
    s_ann = cfg.get("scale_annot", 1.25)

    m_lbl = cfg.get("min_label", 13.5)
    m_tck = cfg.get("min_tick", 11.8)
    m_tit = cfg.get("min_title", 13.5)
    m_leg = cfg.get("min_legend", 10.5)
    m_ann = cfg.get("min_annot", 10.0)

    # First draw so ticks are instantiated
    fig.canvas.draw()

    bottom_captions: list[tuple[plt.Axes, Text]] = []

    for ax in fig.axes:
        # Detect small inset axes (e.g. fig5-9 panel a dwell inset) so we don't blow up inset text too aggressively
        bbox_ax = ax.get_position()
        is_inset = (bbox_ax.width < 0.22 and bbox_ax.height < 0.22)
        inset_k = 0.80 if is_inset else 1.0

        # Axis spines & lines slightly bolder for projector clarity
        for sp in ax.spines.values():
            if sp.get_visible():
                sp.set_linewidth(max(sp.get_linewidth(), 1.05))
        for ln in ax.lines:
            lw = ln.get_linewidth()
            if lw and lw > 0.7:
                ln.set_linewidth(min(lw * 1.15, 3.6))

        # Axis labels
        if ax.xaxis.label.get_text().strip():
            _restyle_text(ax.xaxis.label, s_lbl * inset_k, m_lbl * inset_k, make_bold=False)
        if ax.yaxis.label.get_text().strip():
            _restyle_text(ax.yaxis.label, s_lbl * inset_k, m_lbl * inset_k, make_bold=False)

        # Subplot title
        if ax.title.get_text().strip():
            _restyle_text(ax.title, s_tit * inset_k, m_tit * inset_k, make_bold=True)

        # Ticks
        for axis_name, getter in (("x", ax.get_xticklabels), ("y", ax.get_yticklabels)):
            lbls = getter()
            cur_sizes = [float(tl.get_fontsize()) for tl in lbls if tl.get_text().strip()]
            base_sz = max(cur_sizes) if cur_sizes else 9.5
            target_tck = min(16.0, max(m_tck * inset_k, round(base_sz * s_tck * inset_k, 1)))
            ax.tick_params(axis=axis_name, labelsize=target_tck, width=1.0)
            for tl in lbls:
                txt = tl.get_text()
                if txt.strip():
                    tl.set_fontproperties(_pick_ppt_fp(txt, bold=False))
                    tl.set_fontsize(target_tck)

        # Legend inside axes
        leg = ax.get_legend()
        if leg is not None:
            for lt in leg.get_texts():
                _restyle_text(lt, s_leg * inset_k, m_leg * inset_k, cap_pt=14.5, make_bold=False)
            if leg.get_title() and leg.get_title().get_text().strip():
                _restyle_text(leg.get_title(), s_leg * inset_k, m_leg * inset_k, cap_pt=15.0, make_bold=True)

        # Texts & annotations inside/below axes
        for t in ax.texts:
            txt = t.get_text()
            if not txt.strip():
                continue
            x_pos, y_pos = t.get_position()
            is_bottom_cap = (t.get_transform() == ax.transAxes and y_pos < -0.05)
            if is_bottom_cap:
                _restyle_text(t, s_tit, m_tit, cap_pt=16.5, make_bold=True)
                extra_dy = cfg.get("caption_extra_dy", -0.03)
                t.set_position((x_pos, y_pos + extra_dy))
                bottom_captions.append((ax, t))
            else:
                _restyle_text(t, s_ann * inset_k, m_ann * inset_k, cap_pt=15.0, make_bold=False)
                if "全分布距离" in txt and 0.25 <= y_pos <= 0.38:
                    t.set_position((x_pos, 0.43))

    # Figure-level legends & texts
    for leg in fig.legends:
        for lt in leg.get_texts():
            _restyle_text(lt, s_leg, m_leg, cap_pt=15.0, make_bold=False)
        if leg.get_title() and leg.get_title().get_text().strip():
            _restyle_text(leg.get_title(), s_leg, m_leg, cap_pt=15.5, make_bold=True)
        if "fig_legend_anchor" in cfg:
            leg.set_bbox_to_anchor(cfg["fig_legend_anchor"])
    for t in fig.texts:
        _restyle_text(t, s_tit, m_tit, cap_pt=17.0, make_bold=True)

    # Extra y-limit headroom for fig6-10 panels (b) & (d) so top legends float cleanly above data & ticks!
    if cfg.get("extra_ylim_headroom"):
        for ax in fig.axes:
            ylbl = ax.yaxis.label.get_text()
            if "站均执行驻站时长" in ylbl:
                lo, hi = ax.get_ylim()
                ax.set_ylim(lo, hi * 1.24)
            elif "站台平均候车人数" in ylbl:
                lo, hi = ax.get_ylim()
                ax.set_ylim(lo, hi * 1.22)
            elif "SUMO人均广义时间成本" in ylbl:
                lo, hi = ax.get_ylim()
                ax.set_ylim(lo, hi + 78.0)

    # Wrap tall y-labels on short 1-row figures so they never exceed subplot height or clip at canvas top!
    if cfg.get("wrap_long_ylabel"):
        for ax in fig.axes:
            yl = ax.yaxis.label
            ytxt = yl.get_text().strip()
            if ytxt and "\n" not in ytxt and "$" not in ytxt and len(ytxt) >= 13:
                if " / " in ytxt:
                    p0, p1 = ytxt.split(" / ", 1)
                    if len(p0) >= 8:
                        yl.set_text(f"{p0}\n/ {p1}")
                    else:
                        mid = len(ytxt) // 2
                        yl.set_text(ytxt[:mid] + "\n" + ytxt[mid:])
                else:
                    mid = len(ytxt) // 2
                    yl.set_text(ytxt[:mid] + "\n" + ytxt[mid:])
                yl.set_linespacing(1.15)

    # Automated width-guard for multi-column figures (prevents titles, xlabels, bottom captions from hitting neighbors!)
    if cfg.get("fit_wide_labels"):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for ax in fig.axes:
            ax_w = ax.get_window_extent(renderer).width
            if ax_w < 80:
                continue
            for artist, max_ratio in [(ax.title, 1.04), (ax.xaxis.label, 1.06)]:
                if artist.get_text().strip():
                    for _ in range(14):
                        w = artist.get_window_extent(renderer).width
                        fs = float(artist.get_fontsize())
                        if w <= ax_w * max_ratio or fs <= 9.2:
                            break
                        artist.set_fontsize(round(fs - 0.35, 2))
        for ax, cap_t in bottom_captions:
            ax_w = ax.get_window_extent(renderer).width
            for _ in range(14):
                w = cap_t.get_window_extent(renderer).width
                fs = float(cap_t.get_fontsize())
                if w <= ax_w * 1.08 or fs <= 9.2:
                    break
                cap_t.set_fontsize(round(fs - 0.35, 2))

    # Automated renderer collision guard: ensure bottom (a)/(b) captions NEVER touch xlabel / xticklabels!
    if bottom_captions:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for ax, cap_t in bottom_captions:
            ax_box = ax.get_window_extent(renderer)
            ax_h_px = max(ax_box.height, 1.0)
            lowest_y0 = ax_box.y0
            if ax.xaxis.label.get_text().strip():
                eb = ax.xaxis.label.get_window_extent(renderer)
                lowest_y0 = min(lowest_y0, eb.y0)
            for tl in ax.get_xticklabels():
                if tl.get_text().strip() and tl.get_visible():
                    tb = tl.get_window_extent(renderer)
                    if tb.width > 0 and tb.height > 0:
                        lowest_y0 = min(lowest_y0, tb.y0)
            cap_box = cap_t.get_window_extent(renderer)
            min_gap_px = 10.0
            if cap_box.y1 > lowest_y0 - min_gap_px:
                shift_px = (cap_box.y1 - (lowest_y0 - min_gap_px))
                cx, cy = cap_t.get_position()
                cap_t.set_position((cx, cy - shift_px / ax_h_px))


# =============================================================================
# 3. Run All Generators Safely With Monkeys Redirected Strictly to TMP_DIR
# =============================================================================
def run_all(only: set[str] | None = None) -> None:
    sys.path.insert(0, str(FIG_SCRIPTS_DIR))
    import style_utils

    # CRITICAL: redirect OUT_FIG_DIR to TMP_DIR BEFORE importing any generator script!
    style_utils.OUT_FIG_DIR = TMP_DIR

    def ppt_setup_csu_matplotlib():
        mpl.rcParams.update({
            "font.family": ["Times New Roman", "Microsoft YaHei", "DejaVu Sans"],
            "font.serif": ["Times New Roman", "Microsoft YaHei"],
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "figure.dpi": 150,
            "savefig.dpi": 350,
            "axes.linewidth": 1.05,
            "xtick.major.width": 0.95,
            "ytick.major.width": 0.95,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "axes.labelsize": 13.5,
            "xtick.labelsize": 12.0,
            "ytick.labelsize": 12.0,
            "legend.fontsize": 11.2,
            "axes.titlesize": 14.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        })
        zh_reg = fm.FontProperties(fname=str(FONT_DIR / "msyh.ttc"), size=12.5)
        zh_bold = fm.FontProperties(fname=str(FONT_DIR / "msyhbd.ttc"), size=13.5)
        en_t = fm.FontProperties(fname=str(FONT_DIR / "times.ttf"), size=12.2)
        return zh_reg, zh_bold, en_t

    style_utils.setup_csu_matplotlib = ppt_setup_csu_matplotlib

    # Hook Figure.savefig globally to enhance empirical figures and copy/trim to PPT_FIG_DIR
    _orig_savefig = Figure.savefig

    def _ppt_savefig(self, fname, *args, **kwargs):
        p = Path(str(fname))
        base = p.name
        if base in EMPIRICAL_CFG:
            cfg = EMPIRICAL_CFG[base]
            enhance_empirical_figure(self, cfg)
            kwargs["dpi"] = 350
            kwargs.setdefault("bbox_inches", "tight")
            kwargs.setdefault("pad_inches", 0.05)
            kwargs.setdefault("facecolor", "white")
            tmp_target = TMP_DIR / base
            res = _orig_savefig(self, tmp_target, *args, **kwargs)
            dst = PPT_FIG_DIR / cfg["out_name"]
            sz = trim_white_png(tmp_target, dst, pad_px=14)
            print(f"[OK] {cfg['out_name']} (from {base}) -> {sz}")
            return res
        # Safety net: NEVER allow writing outside TMP_DIR or PPT_FIG_DIR!
        if TMP_DIR not in p.parents and PPT_FIG_DIR not in p.parents:
            p = TMP_DIR / base
        return _orig_savefig(self, p, *args, **kwargs)

    Figure.savefig = _ppt_savefig  # type: ignore[assignment]

    def want(name: str) -> bool:
        return (only is None) or (name in only)

    # ── A. Fig 1-1 (Standalone Large-Font PPT Roadmap) ──
    if want("fig1-1"):
        build_ppt_fig1_1()

    # ── B. 6 Boxed Schematics via schematic_primitives + build_all_schematics ──
    need_schematics = [k for k, v in SCHEMATIC_MAP.items() if want(v["out_name"].removesuffix(".png"))]
    if need_schematics:
        import schematic_primitives as sp
        sp.OUT_FIG_DIR = TMP_DIR
        sp.ZH_SONG = fm.FontProperties(fname=str(FONT_DIR / "msyh.ttc"), size=11.0)
        sp.ZH_HEI = fm.FontProperties(fname=str(FONT_DIR / "msyhbd.ttc"), size=11.5)
        sp.ZH_SONG_MIXED = fm.FontProperties(family=["Times New Roman", "Microsoft YaHei"], size=11.0)
        sp.ZH_HEI_MIXED = fm.FontProperties(family=["Times New Roman", "Microsoft YaHei"], weight="bold", size=11.5)

        active_schem_cfg: dict = {}

        _orig_canvas_init = sp.Canvas.__init__
        _orig_panel = sp.Canvas.panel
        _orig_box = sp.Canvas.box
        _orig_badge = sp.Canvas.badge
        _orig_diamond = sp.Canvas.diamond

        def _ppt_canvas_init(self, width_in=11.2, height_in=7.4, w_scale=0.75, h_scale=0.72):
            ws = active_schem_cfg.get("w_scale", w_scale)
            hs = active_schem_cfg.get("h_scale", h_scale)
            _orig_canvas_init(self, width_in=width_in, height_in=height_in, w_scale=ws, h_scale=hs)
            self.checked_panel_titles = []
            # Also wrap self.ax.text to boost direct text calls (e.g. fig3-2 bus labels)
            _orig_ax_text = self.ax.text
            def _wrapped_ax_text(x, y, s, *a, **kw):
                if not getattr(self, "_in_primitive", False):
                    boost = active_schem_cfg.get("font_boost", 1.25)
                    if "fontsize" in kw and isinstance(kw["fontsize"], (int, float)):
                        kw["fontsize"] = round(kw["fontsize"] * boost, 2)
                    if "fontproperties" in kw:
                        kw["fontproperties"] = sp._pick_fp(str(s), bold=False)
                    # Prevent fig3-2 panel (a) headway arrow labels at y=0.916 from touching the header bar at y=0.936
                    if 0.910 <= y <= 0.922 and kw.get("va") == "bottom":
                        y = 0.904
                        if "fontsize" in kw:
                            kw["fontsize"] = min(float(kw["fontsize"]), 10.6)
                return _orig_ax_text(x, y, s, *a, **kw)
            self.ax.text = _wrapped_ax_text

        def _ppt_panel(self, x, y, w, h, title, accent=sp.PALETTE["navy"], bg="#FAFBFD", header_h=0.044, title_size=10.2):
            self._in_primitive = True
            try:
                tb = active_schem_cfg.get("title_boost", 1.20)
                _orig_panel(self, x, y, w, h, title, accent=accent, bg=bg, header_h=header_h, title_size=round(title_size * tb, 2))
                t_obj = self.ax.texts[-1]
                self.checked_panel_titles.append((t_obj, (x + 0.008, y + h - header_h, w - 0.016, header_h)))
            finally:
                self._in_primitive = False

        def _ppt_box(self, x, y, w, h, text, edge=sp.PALETTE["navy"], fill="#FFFFFF", size=9.2,
                     bold_title=None, dashed=False, linespacing=1.32, zorder=4):
            self._in_primitive = True
            try:
                fb = active_schem_cfg.get("font_boost", 1.26)
                ls = min(linespacing, 1.18)
                _orig_box(self, x, y, w, h, text, edge=edge, fill=fill, size=round(size * fb, 2),
                          bold_title=bold_title, dashed=dashed, linespacing=ls, zorder=zorder)
            finally:
                self._in_primitive = False

        def _ppt_badge(self, x, y, text, bg="#EDF2F7", fg="#1A202C", ec="#CBD5E0", size=8.4):
            self._in_primitive = True
            try:
                fb = active_schem_cfg.get("font_boost", 1.24)
                _orig_badge(self, x, y, text, bg=bg, fg=fg, ec=ec, size=round(size * min(fb, 1.24), 2))
            finally:
                self._in_primitive = False

        def _ppt_diamond(self, cx, cy, rx, ry, text, edge=sp.PALETTE["purple"], fill="#FAF5FF", size=8.8):
            self._in_primitive = True
            try:
                fb = active_schem_cfg.get("font_boost", 1.22)
                _orig_diamond(self, cx, cy, rx, ry, text, edge=edge, fill=fill, size=round(size * min(fb, 1.22), 2))
            finally:
                self._in_primitive = False

        def _ppt_canvas_save(self, filename: str) -> Path:
            pad_px = active_schem_cfg.get("pad_px", 6.5)
            # Auto-fit BOTH box texts and panel titles cleanly inside their containers!
            all_checks = list(self.checked_boxes) + list(getattr(self, "checked_panel_titles", []))
            for _ in range(30):
                self.fig.canvas.draw()
                renderer = self.fig.canvas.get_renderer()
                shrunk_any = False
                for artist, (bx, by, bw, bh) in all_checks:
                    ext = artist.get_window_extent(renderer)
                    p0, p1 = self.ax.transData.transform([(bx, by), (bx + bw, by + bh)])
                    if (ext.x0 < p0[0] + pad_px or ext.x1 > p1[0] - pad_px or ext.y0 < p0[1] + pad_px * 0.7 or ext.y1 > p1[1] - pad_px * 0.7):
                        cur_fs = float(artist.get_fontsize())
                        if cur_fs > 6.8:
                            artist.set_fontsize(round(cur_fs - 0.22, 2))
                            shrunk_any = True
                if not shrunk_any:
                    break

            tmp_out = TMP_DIR / filename
            _orig_savefig(self.fig, tmp_out, dpi=350, bbox_inches="tight", pad_inches=0.04, facecolor="white")
            plt.close(self.fig)
            if filename in SCHEMATIC_MAP:
                dst = PPT_FIG_DIR / SCHEMATIC_MAP[filename]["out_name"]
                sz = trim_white_png(tmp_out, dst, pad_px=12)
                print(f"[OK] {SCHEMATIC_MAP[filename]['out_name']} (schematic {filename}) -> {sz}")
                return dst
            return tmp_out

        sp.Canvas.__init__ = _ppt_canvas_init
        sp.Canvas.panel = _ppt_panel
        sp.Canvas.box = _ppt_box
        sp.Canvas.badge = _ppt_badge
        sp.Canvas.diamond = _ppt_diamond
        sp.Canvas.save = _ppt_canvas_save

        import build_all_schematics as bas
        bas.ZH_SONG = sp.ZH_SONG
        bas.ZH_HEI = sp.ZH_HEI

        schem_funcs = [
            ("fig3_2_event_loop.png", bas.build_fig3_2_event_loop),
            ("fig3_4_resac_arch.png", bas.build_fig3_4_resac_arch),
            ("fig4_2_csbapr_arch.png", bas.build_fig4_2_csbapr_arch),
            ("fig5_2_data_split.png", bas.build_fig5_2_data_split),
            ("fig5_4_h2oplus_arch.png", bas.build_fig5_4_h2oplus_arch),
            ("fig6_2_mcwm_arch.png", bas.build_fig6_2_mcwm_arch),
        ]
        for fname, fn in schem_funcs:
            if fname in need_schematics:
                active_schem_cfg.clear()
                active_schem_cfg.update(SCHEMATIC_MAP[fname])
                fn()

    # ── C. Fig 2-1 (Changsha 6-line SUMO network map) ──
    if want("fig2-1"):
        import build_fig2_1_and_table2_1 as b21
        b21.OUT_FIG_DIR = TMP_DIR
        b21.main()

    # ── D. Ch3 & Ch4 empirical curves (fig3-8, fig4-4) ──
    if want("fig3-8") or want("fig4-4"):
        import json
        import build_exp34_figs as b34
        b34.OUT_FIG_DIR = TMP_DIR
        summary34 = json.loads(b34.SUMMARY_PATH.read_text(encoding="utf-8"))
        if want("fig3-8"):
            b34.plot_ch3_multiline_curves(summary34)
        if want("fig4-4"):
            b34.plot_ch4_multiline_curves(summary34)

    # ── E. Ch3 & Ch4 Marey diagrams (fig3-9, fig4-5) ──
    if want("fig3-9") or want("fig4-5"):
        import build_ch34_diagnostics_figs as bdiag
        bdiag.OUT_FIG_DIR = TMP_DIR
        if want("fig3-9"):
            bdiag.build_fig3_multiline_marey()
        if want("fig4-5"):
            bdiag.build_fig4_multiline_marey_pulse3()

    # ── F. Fig 5-9 (10-indicator fidelity quantification) ──
    if want("fig5-9"):
        import build_fig5_fidelity_quant as bf5
        bf5.OUT_FIG_DIR = TMP_DIR
        bf5.main()

    # ── G. Ch5 & Ch6 main mismatch & convergence & routing plots (fig5-10, fig5-12, fig6-3, fig6-5, fig6-6) ──
    exp1_targets = [
        ("fig5-10", "plot_ch5_task2_curves"),
        ("fig5-12", "plot_ch5_mismatch_sweep"),
        ("fig6-3",  "plot_ch6_convergence_curves"),
        ("fig6-5",  "plot_ch6_mismatch_sweep"),
        ("fig6-6",  "plot_ch6_routing_evolution"),
    ]
    if any(want(t) for t, _ in exp1_targets):
        import json
        import build_exp1_figs as be1
        be1.OUT_FIG_DIR = TMP_DIR
        be1.ZH_SONG = fm.FontProperties(family=["Times New Roman", "Microsoft YaHei"], size=12.2)
        rep1 = json.loads(be1.SUMMARY_PATH.read_text(encoding="utf-8"))
        for t, fn_name in exp1_targets:
            if want(t):
                getattr(be1, fn_name)(rep1)

    # ── H. Ch6 SUMO microscopic Marey & holding spatiotemporal plots (fig6-9, fig6-10) ──
    if want("fig6-9") or want("fig6-10"):
        import json
        import build_exp5_sumo_micro_figs as be5
        be5.OUT_FIG_DIR = TMP_DIR
        be5.ZH_SONG = fm.FontProperties(family=["Times New Roman", "Microsoft YaHei"], size=12.0)
        summary5 = json.loads(be5.SUMMARY_PATH.read_text(encoding="utf-8"))
        hub_meta = json.loads(be5.HUB_PATH.read_text(encoding="utf-8"))
        if want("fig6-9"):
            be5.plot_sumo_marey_corridor(summary5, hub_meta)
        if want("fig6-10"):
            be5.plot_hold_spatiotemporal_quant(summary5)

    # Clean up temporary intermediate folder (keep only crisp final PPT PNGs)
    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR, ignore_errors=True)
    print("\nALL REQUESTED PPT FIGURES BUILT CLEANLY IN:", PPT_FIG_DIR)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="Optional subset of figure names, e.g. fig1-1 fig5-12")
    args = ap.parse_args()
    only_set = set(args.only) if args.only else None
    try:
        run_all(only_set)
    except Exception:
        traceback.print_exc()
        sys.exit(1)
