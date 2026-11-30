#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Redraw Figure 1-1 as a clean, concise, pure monochrome/grayscale doctoral
research roadmap per advisor feedback:
  - Remove all rainbow/pastel colors (pure black lines, white/light-gray fills)
  - High-level, concise synthesis (eliminate dense walls of text)
  - 400 DPI crisp Chinese typography
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

OUT_PNG = Path("/home/erzhu419/mine_code/Thesis/latex_thesis/figures/fig1-1.png")
WIN_FONTS = Path("/mnt/c/Windows/Fonts")
for fn in ("simsun.ttc", "simhei.ttf", "times.ttf"):
    fp = WIN_FONTS / fn
    if fp.exists():
        fm.fontManager.addfont(str(fp))

FP_HEI = fm.FontProperties(fname=str(WIN_FONTS / "simhei.ttf")) if (WIN_FONTS / "simhei.ttf").exists() else None
FP_SONG = fm.FontProperties(fname=str(WIN_FONTS / "simsun.ttc")) if (WIN_FONTS / "simsun.ttc").exists() else None
plt.rcParams["font.sans-serif"] = ["SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["font.serif"] = ["SimSun", "Noto Serif CJK SC", "DejaVu Serif"]
plt.rcParams["axes.unicode_minus"] = False


def draw_box(ax, x, y, w, h, title, body="", fc="#FFFFFF", title_fc="#F0F0F0", lw=1.1, title_fs=10.5, body_fs=9.2):
    # Outer crisp box
    outer = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.012",
        facecolor=fc, edgecolor="#1A1A1A", linewidth=lw, zorder=2
    )
    ax.add_patch(outer)
    t_kw = {"fontproperties": FP_HEI} if FP_HEI else {"fontweight": "bold"}
    b_kw = {"fontproperties": FP_SONG} if FP_SONG else {}
    if body:
        th = min(h * 0.34, 0.044)
        # Sharp rectangle header band clipped cleanly to rounded outer box
        band = Rectangle(
            (x, y + h - th), w, th,
            facecolor=title_fc, edgecolor="none", zorder=2.5
        )
        band.set_clip_path(outer)
        ax.add_patch(band)
        # Re-draw crisp outer border on top so clipping edge is razor sharp
        outer_border = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.0,rounding_size=0.012",
            facecolor="none", edgecolor="#1A1A1A", linewidth=lw, zorder=4
        )
        ax.add_patch(outer_border)
        ax.plot([x, x + w], [y + h - th, y + h - th], color="#1A1A1A", lw=lw * 0.8, zorder=4)
        ax.text(
            x + w / 2, y + h - th / 2, title,
            ha="center", va="center", fontsize=title_fs,
            color="#111111", zorder=5, **t_kw
        )
        ax.text(
            x + w / 2, y + (h - th) / 2, body,
            ha="center", va="center", fontsize=body_fs,
            color="#222222", linespacing=1.45, zorder=5, **b_kw
        )
    else:
        ax.text(
            x + w / 2, y + h / 2, title,
            ha="center", va="center", fontsize=title_fs,
            color="#111111", linespacing=1.35, zorder=5, **t_kw
        )


def arrow(ax, x1, y1, x2, y2, ls="-", lw=1.15):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=6,head_width=3.5",
        linestyle=ls, linewidth=lw, color="#222222", zorder=6
    )
    ax.add_patch(arr)


def main() -> None:
    fig, ax = plt.subplots(figsize=(10.2, 11.4), dpi=400)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Title banner (pure white/light gray)
    draw_box(
        ax, 0.05, 0.925, 0.90, 0.055,
        "从仿真到现实的公交系统驻站控制方法研究技术路线",
        fc="#F5F5F5", lw=1.35, title_fs=12.5
    )

    # Layer 1: Foundation (Ch 1 & Ch 2)
    draw_box(
        ax, 0.05, 0.785, 0.42, 0.112,
        "第1章  问题界定与研究脉络",
        "双向按时刻表逐站驻站与跨班次周转\n以目标数据可得性与仿真可信度为主轴\n界定 Sim-to-Real 分布偏移核心挑战",
        fc="#FFFFFF", title_fc="#EFEFEF", title_fs=10.2, body_fs=9.0
    )
    draw_box(
        ax, 0.53, 0.785, 0.42, 0.112,
        "第2章  统一建模与双保真平台",
        "事件驱动半马尔可夫驻站决策统一模型\n长沙6线走廊简易仿真与 SUMO 高保真代理\n车头时距均衡与乘客广义时间成本指标",
        fc="#FFFFFF", title_fc="#EFEFEF", title_fs=10.2, body_fs=9.0
    )
    arrow(ax, 0.26, 0.925, 0.26, 0.897)
    arrow(ax, 0.74, 0.925, 0.74, 0.897)
    arrow(ax, 0.47, 0.841, 0.53, 0.841)

    # Column header pills (grayscale)
    draw_box(ax, 0.05, 0.722, 0.42, 0.036, "运行条件与核心科学问题（逐章递进）", fc="#EAEAEA", lw=1.0, title_fs=9.8)
    draw_box(ax, 0.53, 0.722, 0.42, 0.036, "所提核心方法与关键机制", fc="#EAEAEA", lw=1.0, title_fs=9.8)
    arrow(ax, 0.26, 0.785, 0.26, 0.758)
    arrow(ax, 0.74, 0.785, 0.74, 0.758)

    # 4 Progressive Chapters (Ch 3 -> Ch 6)
    rows = [
        (
            0.575,
            "第3章  平稳随机环境（训练不用目标转移）",
            "车队交互样本悬殊，随机扰动与\n样本稀疏引发动作价值过估计",
            "RE-SAC：类别嵌入共享与双重不确定性正则",
            "四元类别嵌入共享与权重/集成分歧双重正则\n单/多线迁移验证与双尺度时刻表联调边界"
        ),
        (
            0.425,
            "第4章  非平稳时变环境（训练不用目标转移）",
            "客流脉冲与模式切换致历史经验失配\n分布外状态下策略外推响应失稳",
            "BAPR / CS-BAPR：条件识别与符号约束",
            "变点/双窗口偏离追踪调节保守强度\n条件符号理论原型与双分支工程实现协同验证"
        ),
        (
            0.275,
            "第5章  标定可信跨保真（固定离线集+简易仿真）",
            "目标域禁止在线试错，纯离线覆盖受限\n简易仿真与 SUMO 存在微观动力学差异",
            "公交H2O+：离线初始化与双域混合训练",
            "十维 Sim-to-Real 鸿沟量化与并发车组编码\nIQL 离线初始化＋双判别器加权混训与偏差评测"
        ),
        (
            0.125,
            "第6章  持续标定偏差（固定离线集+有偏仿真）",
            "简易仿真标定不足产生持续动力学偏移\n无模型混合回放与长时域权重发生退化",
            "MC-WM：模型修正世界模型与置信递推",
            "六分支世界模型＋校准集残差/直接双族路由\n有效时域归一化置信递推与 1%～75% 失配验证"
        ),
    ]

    bh = 0.122
    for idx, (y0, lt, lb, rt, rb) in enumerate(rows):
        draw_box(ax, 0.05, y0, 0.42, bh, lt, lb, fc="#FFFFFF", title_fc="#F3F3F3", title_fs=9.8, body_fs=9.0)
        draw_box(ax, 0.53, y0, 0.42, bh, rt, rb, fc="#FFFFFF", title_fc="#F3F3F3", title_fs=9.8, body_fs=9.0)
        # Left -> Right horizontal arrow
        arrow(ax, 0.47, y0 + bh / 2, 0.53, y0 + bh / 2)
        # Vertical progression arrows
        if idx == 0:
            arrow(ax, 0.26, 0.722, 0.26, y0 + bh)
            arrow(ax, 0.74, 0.722, 0.74, y0 + bh)
        else:
            prev_y0 = rows[idx - 1][0]
            arrow(ax, 0.26, prev_y0, 0.26, y0 + bh)
            arrow(ax, 0.74, prev_y0, 0.74, y0 + bh)

    # Bottom Synthesis (Ch 7)
    draw_box(
        ax, 0.05, 0.025, 0.90, 0.068,
        "第7章  全文总结、工程边界与未来展望",
        "跨章纵向对照验证（简易仿真与 SUMO 高保真代理）  |  凝练方法适用边界与实车落地路线",
        fc="#FFFFFF", title_fc="#EFEFEF", title_fs=10.2, body_fs=9.0
    )
    arrow(ax, 0.26, 0.125, 0.26, 0.093)
    arrow(ax, 0.74, 0.125, 0.74, 0.093)

    plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(OUT_PNG, dpi=400, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)
    print(f"Saved monochrome minimalist Fig 1-1 -> {OUT_PNG} ({OUT_PNG.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
