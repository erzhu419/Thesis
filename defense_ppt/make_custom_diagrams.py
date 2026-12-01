#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate two crisp, large-font, aspect-ratio-matched custom diagrams for the PhD defense PPT.
Strictly harmonized to the 3-color CSU Academic Palette:
  1. CSU Deep Navy   (#0B3969)
  2. Transport Teal  (#16779E / #0E5C7D)
  3. Academic Amber  (#B45309 / #92400E)
  + Neutral white/slate/gray canvas & body text.
Outputs to /home/erzhu419/mine_code/Thesis/defense_ppt/assets/."""
from __future__ import annotations

import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image, ImageChops

OUT_DIR = pathlib.Path("/home/erzhu419/mine_code/Thesis/defense_ppt/assets")
OUT_DIR.mkdir(parents=True, exist_ok=True)

FONT_DIR = pathlib.Path("/mnt/c/Windows/Fonts")
for fn in ("msyh.ttc", "msyhbd.ttc", "simhei.ttf", "times.ttf"):
    p = FONT_DIR / fn
    if p.exists():
        fm.fontManager.addfont(str(p))

FP_REG = fm.FontProperties(fname=str(FONT_DIR / "msyh.ttc")) if (FONT_DIR / "msyh.ttc").exists() else fm.FontProperties(family="Noto Sans CJK SC")
FP_BOLD = fm.FontProperties(fname=str(FONT_DIR / "msyhbd.ttc")) if (FONT_DIR / "msyhbd.ttc").exists() else fm.FontProperties(family="Noto Sans CJK SC", weight="bold")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# Strict 3-color CSU Academic Palette (+ neutral slate/white/border)
NAVY       = "#0B3969"
NAVY_BG    = "#EEF3F8"
TEAL       = "#16779E"
TEAL_DARK  = "#0E5A7A"
TEAL_BG    = "#E8F4F9"
AMBER      = "#B45309"
AMBER_DARK = "#92400E"
AMBER_BG   = "#FEF7EC"
AMBER_EDGE = "#E6B87A"
SLATE      = "#334155"
BORDER     = "#CBD5E1"


def trim_white(path: pathlib.Path, pad: int = 12) -> None:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        bg = Image.new("RGB", rgb.size, (255, 255, 255))
        diff = ImageChops.difference(rgb, bg)
        bbox = diff.getbbox()
        if not bbox:
            return
        x0 = max(0, bbox[0] - pad)
        y0 = max(0, bbox[1] - pad)
        x1 = min(rgb.width, bbox[2] + pad)
        y1 = min(rgb.height, bbox[3] + pad)
        rgb.crop((x0, y0, x1, y1)).save(path, dpi=(350, 350))


def draw_box(ax, x, y, w, h, title, sub="", fc="#FFFFFF", ec=NAVY, lw=1.9,
             title_color=NAVY, sub_color=SLATE, title_size=14.0, sub_size=11.8, radius=0.020):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.006,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(box)
    if sub:
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center",
                fontproperties=FP_BOLD, fontsize=title_size, color=title_color, zorder=4)
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center",
                fontproperties=FP_REG, fontsize=sub_size, color=sub_color, linespacing=1.24, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontproperties=FP_BOLD, fontsize=title_size, color=title_color, zorder=4)


def draw_arrow(ax, p1, p2, color=SLATE, lw=2.4, rad=0.0, label="", lpos=(0, 0), lcolor=None, lsize=11.5):
    arr = FancyArrowPatch(
        p1, p2,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=8.5,head_width=5.2",
        color=color, linewidth=lw, zorder=5
    )
    ax.add_patch(arr)
    if label:
        ax.text(lpos[0], lpos[1], label, ha="center", va="center",
                fontproperties=FP_BOLD, fontsize=lsize, color=lcolor or color,
                bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec="none", alpha=0.92), zorder=6)


def make_bunching_diagram() -> pathlib.Path:
    # Wide 12.2 x 3.65 canvas matches Slide 3 slot (12.43 x 3.72 in) almost 1:1
    fig, ax = plt.subplots(figsize=(12.2, 3.65), dpi=350)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    # Left panel: Bus Bunching positive feedback (Warm Amber theme)
    panel_l = FancyBboxPatch((0.010, 0.03), 0.565, 0.94, boxstyle="round,pad=0.008,rounding_size=0.020",
                             fc=AMBER_BG, ec=AMBER_EDGE, lw=1.6, zorder=1)
    ax.add_patch(panel_l)
    ax.text(0.292, 0.915, "① 现实痛点：公交“串车（Bus Bunching）”正反馈循环",
            ha="center", va="center", fontproperties=FP_BOLD, fontsize=15.0, color=AMBER_DARK, zorder=4)

    # Top row (Leading bus slows down)
    draw_box(ax, 0.026, 0.625, 0.160, 0.215, "随机扰动", "红灯阻滞 / 上下客波动",
             fc="#FFFFFF", ec=AMBER, title_color=AMBER, title_size=13.5, sub_size=11.2)
    draw_box(ax, 0.212, 0.625, 0.160, 0.215, "前车小幅晚点", "站台候客人数累积增加",
             fc="#FFFFFF", ec=AMBER, title_color=AMBER, title_size=13.5, sub_size=11.2)
    draw_box(ax, 0.398, 0.625, 0.160, 0.215, "前车越跑越慢", "上客耗时拉长、车厢满载",
             fc="#FDECD3", ec=AMBER_DARK, title_color=AMBER_DARK, title_size=13.5, sub_size=11.2)

    draw_arrow(ax, (0.190, 0.732), (0.208, 0.732), color=AMBER)
    draw_arrow(ax, (0.376, 0.732), (0.394, 0.732), color=AMBER)

    # Bottom row (Trailing bus catches up)
    draw_box(ax, 0.026, 0.325, 0.160, 0.215, "后车间隔缩小", "前车刚拉走客、候客减少",
             fc="#FFFFFF", ec=TEAL, title_color=TEAL, title_size=13.5, sub_size=11.2)
    draw_box(ax, 0.212, 0.325, 0.160, 0.215, "后车越跑越快", "停站缩短、不断追近前车",
             fc="#FFFFFF", ec=TEAL, title_color=TEAL, title_size=13.5, sub_size=11.2)
    draw_box(ax, 0.398, 0.325, 0.160, 0.215, "两车首尾扎堆", "串车发生：前满后空",
             fc=AMBER_DARK, ec=AMBER_DARK, title_color="#FFFFFF", sub_color="#FEF7EC", title_size=13.5, sub_size=11.4)

    draw_arrow(ax, (0.190, 0.432), (0.208, 0.432), color=TEAL)
    draw_arrow(ax, (0.376, 0.432), (0.394, 0.432), color=AMBER_DARK)
    draw_arrow(ax, (0.478, 0.618), (0.478, 0.546), color=AMBER_DARK, lw=2.6)

    # Consequence bar
    draw_box(ax, 0.026, 0.065, 0.532, 0.195,
             "运行后果：候车时间拉长 ＋ 满载不均 ＋ 运力利用率下降",
             "前车满载滞留、后车空载跟跑；长沙 6 线简易仿真无控制串车率达 6.65%",
             fc="#FFFFFF", ec=AMBER, lw=1.5, title_color=AMBER_DARK, title_size=12.8, sub_size=11.2)
    draw_arrow(ax, (0.478, 0.318), (0.478, 0.266), color=AMBER_DARK, lw=2.3)

    # Right panel: Dynamic Bus Holding (Navy + Teal solution theme)
    panel_r = FancyBboxPatch((0.592, 0.03), 0.398, 0.94, boxstyle="round,pad=0.008,rounding_size=0.020",
                             fc=NAVY_BG, ec="#B8CDE0", lw=1.6, zorder=1)
    ax.add_patch(panel_r)
    ax.text(0.791, 0.915, "② 核心调控手段：动态驻站控制",
            ha="center", va="center", fontproperties=FP_BOLD, fontsize=15.0, color=NAVY, zorder=4)

    draw_box(ax, 0.614, 0.635, 0.354, 0.205,
             "关键站点“适度多停几秒”",
             "对偏快后车施加适度附加驻站，拉开车距、阻断串车",
             fc="#FFFFFF", ec=NAVY, title_color=NAVY, title_size=13.5, sub_size=11.2)

    draw_box(ax, 0.614, 0.365, 0.354, 0.205,
             "车头时距恢复均匀分布",
             "各班次均衡分担客流，站台平均候车时间显著缩短",
             fc=TEAL_BG, ec=TEAL, title_color=TEAL_DARK, title_size=13.5, sub_size=11.2)

    draw_box(ax, 0.614, 0.065, 0.354, 0.235,
             "核心权衡（候车时间 vs 车内乘车时间）",
             "驻站偏少→难抑串车；偏久→延误车内乘客、占周转\n→ 需依据全线实时运行状态精细调节",
             fc="#FFFFFF", ec=AMBER, lw=1.6, title_color=AMBER, title_size=12.8, sub_size=10.8)

    draw_arrow(ax, (0.791, 0.628), (0.791, 0.576), color=TEAL, lw=2.5)
    draw_arrow(ax, (0.791, 0.358), (0.791, 0.306), color=NAVY, lw=2.2)

    plt.subplots_adjust(left=0.004, right=0.996, top=0.992, bottom=0.008)
    out = OUT_DIR / "bunching_mechanism.png"
    fig.savefig(out, dpi=350, facecolor="#FFFFFF")
    plt.close(fig)
    trim_white(out, pad=10)
    return out


def make_sim2real_matrix() -> pathlib.Path:
    # Wide 12.2 x 4.85 canvas matches Slide 4 slot (12.43 x 4.96 in) 1:1
    fig, ax = plt.subplots(figsize=(12.2, 4.85), dpi=350)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    def draw_quad(x, y, w, h, title, lines, fc, ec, tc, lw=2.0):
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.007,rounding_size=0.018",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h * 0.835, title, ha="center", va="center",
                fontproperties=FP_BOLD, fontsize=14.0, color=tc, zorder=4)
        ax.plot([x + 0.014, x + w - 0.014], [y + h * 0.71, y + h * 0.71], color=ec, lw=0.9, alpha=0.55, zorder=4)
        ax.text(x + 0.014, y + h * 0.355, lines, ha="left", va="center",
                fontproperties=FP_REG, fontsize=11.4, color=SLATE, linespacing=1.42, zorder=4)

    # Axes (CSU Navy)
    ax.add_patch(FancyArrowPatch((0.135, 0.115), (0.988, 0.115), arrowstyle="-|>,head_length=8.5,head_width=5.2", color=NAVY, lw=2.3, zorder=5))
    ax.add_patch(FancyArrowPatch((0.135, 0.115), (0.135, 0.975), arrowstyle="-|>,head_length=8.5,head_width=5.2", color=NAVY, lw=2.3, zorder=5))

    ax.text(0.562, 0.045, "环境复杂性与源域仿真失配程度  （由平稳可控 → 突变冲击 / 50%–75% 重度标定失配）",
            ha="center", va="center", fontproperties=FP_BOLD, fontsize=13.5, color=NAVY)
    ax.text(0.028, 0.545, "目标域历史运营数据可得性",
            ha="center", va="center", fontproperties=FP_BOLD, fontsize=13.5, color=NAVY, rotation=90)

    ax.text(0.088, 0.315, "无目标\n历史日志", ha="center", va="center", fontproperties=FP_BOLD, fontsize=11.8, color=SLATE,
            bbox=dict(boxstyle="round,pad=0.26", fc="#F4F6F9", ec=BORDER, lw=1.0))
    ax.text(0.088, 0.755, "有固定\n历史日志\n(零试错)", ha="center", va="center", fontproperties=FP_BOLD, fontsize=11.8, color=TEAL_DARK,
            bbox=dict(boxstyle="round,pad=0.26", fc=TEAL_BG, ec=TEAL, lw=1.0))

    # Divider lines
    ax.plot([0.135, 0.978], [0.532, 0.532], ls="--", color=BORDER, lw=1.5, zorder=1)
    ax.plot([0.560, 0.560], [0.115, 0.960], ls="--", color=BORDER, lw=1.5, zorder=1)

    # 4 Quadrants strictly in Navy / Teal / Amber
    draw_quad(0.158, 0.148, 0.372, 0.352,
              "第 3 章 · RE-SAC（研究一：平稳随机）",
              "• 场景：无目标日志 ＋ 平稳随机扰动\n• 问题：异质车队样本失衡、动作价值过估计\n• 思路：类别嵌入车队共享 ＋ 双重不确定性正则\n• 效果：长沙 6 线串车率 6.65% → 0.61%",
              "#F4F8FB", TEAL, NAVY)

    draw_quad(0.588, 0.148, 0.388, 0.352,
              "第 4 章 · CS-BAPR（研究二：非平稳突变）",
              "• 场景：无目标日志 ＋ 突发客流/路况突变\n• 问题：历史经验失配、分布外策略外推失稳\n• 思路：在线变点检测(BOCD) ＋ 物理代价约束/双分支\n• 效果：7 类工况均最优，5× 脉冲省 55.6 s",
              AMBER_BG, AMBER, AMBER_DARK)

    draw_quad(0.158, 0.568, 0.372, 0.365,
              "第 5 章 · 公交 H2O+（研究三：跨保真混合）",
              "• 场景：固定历史日志(零试错) ＋ 中低偏差(≤20%)\n• 问题：纯离线偏保守、纯仿真难以适应真实路网\n• 思路：IQL 离线预训练 ＋ 双判别器相似度加权混合\n• 效果：SUMO 较纯离线省 79.2 s，保持率≥90.7%",
              NAVY_BG, NAVY, NAVY)

    draw_quad(0.588, 0.568, 0.388, 0.365,
              "第 6 章 · MC-WM（研究四：抗重度失配）",
              "• 场景：固定历史日志(零试错) ＋ 重度失配(50–75%)\n• 问题：仿真参数显著偏离，无模型混合回放退化\n• 思路：独立校准双族自动择优 ＋ 归一化置信世界模型\n• 效果：75% 失配再省 95.7 s，保持率 104.4%",
              TEAL_BG, TEAL_DARK, TEAL_DARK, lw=2.5)

    draw_arrow(ax, (0.535, 0.320), (0.583, 0.320), color=AMBER, lw=2.6, label="路况突变", lpos=(0.559, 0.395), lsize=11.2)
    draw_arrow(ax, (0.592, 0.506), (0.525, 0.564), color=NAVY, lw=2.6, label="接入历史日志", lpos=(0.559, 0.534), lsize=11.2)
    draw_arrow(ax, (0.535, 0.750), (0.583, 0.750), color=TEAL_DARK, lw=2.6, label="重度失配", lpos=(0.559, 0.825), lsize=11.2)

    plt.subplots_adjust(left=0.004, right=0.996, top=0.990, bottom=0.010)
    out = OUT_DIR / "sim2real_matrix.png"
    fig.savefig(out, dpi=350, facecolor="#FFFFFF")
    plt.close(fig)
    trim_white(out, pad=10)
    return out


if __name__ == "__main__":
    p1 = make_bunching_diagram()
    p2 = make_sim2real_matrix()
    print("Generated 3-color PPT custom diagrams:", p1.name, p2.name)
