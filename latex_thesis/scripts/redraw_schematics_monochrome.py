#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Redraw all 6 remaining schematic/architecture diagrams in pure monochrome/grayscale
academic style matching fig1-1.png (0% saturation: crisp charcoal/black lines, white and
light-gray fills, 400 DPI, SimSun + SimHei + Times New Roman + STIX math):
  - fig3-2.png (图3-1): 事件触发的公交运行过程控制闭环
  - fig3-4.png (图3-3): RE-SAC四元类别特征嵌入共享策略与集成价值学习结构
  - fig4-2.png (图4-1): CS-BAPR条件符号雅可比约束、归零差分策略与BOCD动态保守结构
  - fig5-2.png (图5-1): 跨保真实验与真实运营应用的数据分工
  - fig5-4.png (图5-3): 公交H2O+结构化并发车组编码与双域混合回放训练架构
  - fig6-2.png (图6-1): MC-WM双候选世界模型校准路由、一步展开与归一化置信流程
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

OUT_DIR = Path("/home/erzhu419/mine_code/Thesis/latex_thesis/figures")
FONT_DIR = Path("/mnt/c/Windows/Fonts")

for fname in ("simsun.ttc", "simhei.ttf", "msyh.ttc", "times.ttf", "timesbd.ttf", "timesi.ttf"):
    fp = FONT_DIR / fname
    if fp.exists():
        fm.fontManager.addfont(str(fp))

mpl.rcParams.update({
    "font.family": ["Times New Roman", "SimSun", "DejaVu Serif"],
    "font.serif": ["Times New Roman", "SimSun"],
    "font.sans-serif": ["SimHei", "Microsoft YaHei", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "figure.dpi": 150,
    "savefig.dpi": 400,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

ZH_SONG = fm.FontProperties(fname=str(FONT_DIR / "simsun.ttc"), size=10.0)
ZH_HEI = fm.FontProperties(fname=str(FONT_DIR / "simhei.ttf"), size=10.5)
ZH_SONG_MIXED = fm.FontProperties(family=["Times New Roman", "SimSun"], size=10.0)
ZH_HEI_MIXED = fm.FontProperties(family=["Times New Roman", "SimHei"], size=10.5)

# Pure monochrome grayscale tokens (matching fig1-1.png)
MONO = {
    "black": "#111111",
    "ink": "#1A1A1A",
    "dark": "#222222",
    "mid_dark": "#404040",
    "mid": "#666666",
    "bus_gray": "#8A8A8A",
    "panel_edge": "#8C8C8C",
    "road": "#D8D8D8",
    "hdr_bg": "#ECECEC",
    "pill_bg": "#F0F0F0",
    "tint_strong": "#EDEDED",
    "tint_soft": "#F6F6F6",
    "panel_bg": "#FCFCFC",
    "white": "#FFFFFF",
}


def _pick_fp(text: str, bold: bool = False):
    if "$" in text:
        return ZH_HEI if bold else ZH_SONG
    return ZH_HEI_MIXED if bold else ZH_SONG_MIXED


class MonoCanvas:
    def __init__(self, width_in: float = 11.2, height_in: float = 7.4, w_scale: float = 0.75, h_scale: float = 0.72):
        self.fig, self.ax = plt.subplots(figsize=(width_in * w_scale, height_in * h_scale), dpi=400)
        self.fig.patch.set_facecolor("white")
        self.fig.subplots_adjust(left=0.012, right=0.988, bottom=0.012, top=0.988)
        self.ax.set_xlim(0.0, 1.0)
        self.ax.set_ylim(0.0, 1.0)
        self.ax.axis("off")
        self.checked_boxes: list[tuple] = []

    def panel(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        bg: str = MONO["panel_bg"],
        header_bg: str = MONO["hdr_bg"],
        header_h: float = 0.044,
        title_size: float = 10.2,
    ) -> None:
        outer = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.004,rounding_size=0.010",
            facecolor=bg, edgecolor=MONO["panel_edge"], linewidth=1.0, zorder=1,
        )
        self.ax.add_patch(outer)
        hdr = FancyBboxPatch(
            (x, y + h - header_h), w, header_h,
            boxstyle="round,pad=0.004,rounding_size=0.010",
            facecolor=header_bg, edgecolor=MONO["mid_dark"], linewidth=0.85, zorder=2,
        )
        self.ax.add_patch(hdr)
        self.ax.text(
            x + 0.014,
            y + h - header_h / 2.0,
            title,
            ha="left", va="center",
            fontproperties=_pick_fp(title, bold=True),
            fontsize=title_size,
            color=MONO["black"],
            zorder=3,
        )

    def box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        text: str,
        edge: str = MONO["ink"],
        fill: str = MONO["white"],
        size: float = 9.2,
        bold_title: str | None = None,
        dashed: bool = False,
        lw: float = 1.15,
        linespacing: float = 1.32,
        zorder: int = 4,
    ) -> None:
        self.ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h,
                boxstyle="round,pad=0.003,rounding_size=0.008",
                facecolor=fill, edgecolor=edge,
                linewidth=lw,
                linestyle="--" if dashed else "-",
                zorder=zorder,
            )
        )
        eff_size = size + 0.55
        if bold_title:
            title_pad = min(0.036, max(0.026, h * 0.24))
            t_top = self.ax.text(
                x + w / 2.0,
                (y + h - title_pad * 0.54) if text else (y + h / 2.0),
                bold_title,
                ha="center", va="center",
                fontproperties=_pick_fp(bold_title, bold=True),
                fontsize=eff_size + 0.45,
                color=MONO["black"],
                linespacing=1.18,
                zorder=zorder + 1,
            )
            self.checked_boxes.append((t_top, (x, y, w, h) if not text else (x, y + h - title_pad, w, title_pad)))
            if text:
                t_sub = self.ax.text(
                    x + w / 2.0,
                    y + (h - title_pad) * 0.50,
                    text,
                    ha="center", va="center",
                    fontproperties=_pick_fp(text, bold=False),
                    fontsize=eff_size,
                    color=MONO["ink"],
                    linespacing=linespacing,
                    zorder=zorder + 1,
                )
                self.checked_boxes.append((t_sub, (x, y, w, h - title_pad)))
        else:
            t_obj = self.ax.text(
                x + w / 2.0,
                y + h / 2.0,
                text,
                ha="center", va="center",
                fontproperties=_pick_fp(text, bold=False),
                fontsize=eff_size,
                color=MONO["ink"],
                linespacing=linespacing,
                zorder=zorder + 1,
            )
            self.checked_boxes.append((t_obj, (x, y, w, h)))

    def badge(
        self, x: float, y: float, text: str,
        bg: str = MONO["pill_bg"], fg: str = MONO["black"], ec: str = MONO["mid_dark"], size: float = 8.4,
    ) -> None:
        self.ax.text(
            x, y, text,
            ha="center", va="center",
            fontproperties=_pick_fp(text, bold=False),
            fontsize=size + 0.35,
            color=fg,
            bbox=dict(boxstyle="round,pad=0.20", facecolor=bg, edgecolor=ec, linewidth=0.85, alpha=0.98),
            zorder=8,
        )

    def arrow(
        self, p0: tuple[float, float], p1: tuple[float, float],
        color: str = MONO["dark"], dashed: bool = False, lw: float = 1.25, rad: float = 0.0, zorder: int = 5,
    ) -> None:
        self.ax.add_patch(
            FancyArrowPatch(
                p0, p1,
                arrowstyle="-|>,head_length=5.5,head_width=3.4",
                lw=lw, color=color,
                linestyle="--" if dashed else "-",
                connectionstyle=f"arc3,rad={rad}",
                zorder=zorder,
            )
        )

    def polyline_arrow(
        self, pts: list[tuple[float, float]],
        color: str = MONO["dark"], dashed: bool = False, lw: float = 1.25, zorder: int = 5,
    ) -> None:
        if len(pts) > 2:
            self.ax.plot(
                [p[0] for p in pts[:-1]],
                [p[1] for p in pts[:-1]],
                color=color, lw=lw,
                linestyle="--" if dashed else "-",
                zorder=zorder,
            )
        self.arrow(pts[-2], pts[-1], color=color, dashed=dashed, lw=lw, zorder=zorder)

    def diamond(
        self, cx: float, cy: float, rx: float, ry: float, text: str,
        edge: str = MONO["ink"], fill: str = MONO["pill_bg"], size: float = 8.8, lw: float = 1.25,
    ) -> None:
        pts = [[cx - rx, cy], [cx, cy + ry], [cx + rx, cy], [cx, cy - ry]]
        self.ax.add_patch(Polygon(pts, closed=True, facecolor=fill, edgecolor=edge, lw=lw, zorder=4))
        t_obj = self.ax.text(
            cx, cy, text,
            ha="center", va="center",
            fontproperties=_pick_fp(text, bold=False),
            fontsize=size + 0.2,
            color=MONO["ink"],
            linespacing=1.24,
            zorder=5,
        )
        self.checked_boxes.append((t_obj, (cx - rx * 0.72, cy - ry * 0.65, rx * 1.44, ry * 1.30)))

    def save(self, filename: str) -> Path:
        pad_px = 14.0
        for _ in range(14):
            self.fig.canvas.draw()
            renderer = self.fig.canvas.get_renderer()
            shrunk_any = False
            for artist, (bx, by, bw, bh) in self.checked_boxes:
                ext = artist.get_window_extent(renderer)
                p0, p1 = self.ax.transData.transform([(bx, by), (bx + bw, by + bh)])
                if ext.x0 < p0[0] + pad_px or ext.x1 > p1[0] - pad_px or ext.y0 < p0[1] + pad_px or ext.y1 > p1[1] - pad_px:
                    cur_fs = float(artist.get_fontsize())
                    if cur_fs > 6.6:
                        artist.set_fontsize(round(cur_fs - 0.3, 2))
                        shrunk_any = True
            if not shrunk_any:
                break
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        overflows = []
        for artist, (bx, by, bw, bh) in self.checked_boxes:
            ext = artist.get_window_extent(renderer)
            p0, p1 = self.ax.transData.transform([(bx, by), (bx + bw, by + bh)])
            if ext.x0 < p0[0] + 2 or ext.x1 > p1[0] - 2 or ext.y0 < p0[1] + 2 or ext.y1 > p1[1] - 2:
                overflows.append((artist.get_text()[:35], artist.get_fontsize()))
        if overflows:
            print(f"[WARN tight/overflow in {filename}]: {overflows}")
        out = OUT_DIR / filename
        self.fig.savefig(out, dpi=400, facecolor="white")
        plt.close(self.fig)
        print(f"Saved monochrome {filename} -> {out} ({out.stat().st_size / 1024:.1f} KiB)")
        return out


# ─────────────────────────────────────────────────────────────────────────────
# 1. fig3-2.png (图3-1): 事件触发的公交运行过程控制闭环
# ─────────────────────────────────────────────────────────────────────────────
def build_fig3_2() -> None:
    c = MonoCanvas(11.0, 7.6)
    c.panel(0.02, 0.68, 0.96, 0.30, "(a) 双向干道走廊前后车头时距与驻站控制站点几何关系")
    c.ax.plot([0.07, 0.93], [0.774, 0.774], color=MONO["road"], lw=11.0, solid_capstyle="round", zorder=2)
    c.ax.plot([0.07, 0.93], [0.774, 0.774], color=MONO["white"], lw=1.2, ls=(0, (6, 5)), zorder=3)

    for bx, lbl, col in [
        (0.14, "后随班次 $i+1$", MONO["bus_gray"]),
        (0.46, "当前到站受控车 $i$", MONO["ink"]),
        (0.79, "前导班次 $i-1$", MONO["bus_gray"]),
    ]:
        c.ax.add_patch(Rectangle((bx, 0.784), 0.085, 0.042, facecolor=col, edgecolor="white", lw=1.0, zorder=5))
        for wx in (0.15, 0.43, 0.71):
            c.ax.add_patch(Rectangle((bx + 0.085 * wx, 0.801), 0.016, 0.016, facecolor="white", edgecolor="none", zorder=6))
        for wh in (0.22, 0.78):
            c.ax.add_patch(Circle((bx + 0.085 * wh, 0.782), 0.008, facecolor=MONO["black"], edgecolor="white", lw=0.6, zorder=6))
        c.ax.text(bx + 0.0425, 0.840, lbl, ha="center", va="bottom", fontproperties=ZH_SONG, fontsize=9.0, color=MONO["black"], zorder=6)

    c.ax.plot([0.502, 0.502], [0.724, 0.769], color=MONO["ink"], lw=2.0, zorder=5)
    c.badge(0.502, 0.708, "控制站点 $j$（完成上下客触发决策事件 $k$）", bg=MONO["pill_bg"], fg=MONO["black"], ec=MONO["ink"], size=8.6)

    c.ax.annotate("", xy=(0.46, 0.884), xytext=(0.225, 0.884), arrowprops=dict(arrowstyle="<->", color=MONO["mid_dark"], lw=1.3))
    c.ax.text(0.342, 0.892, r"后向车头时距估计 $\hat{h}_b$", ha="center", va="bottom", fontproperties=ZH_SONG, fontsize=9.2, color=MONO["mid_dark"])
    c.ax.annotate("", xy=(0.79, 0.884), xytext=(0.545, 0.884), arrowprops=dict(arrowstyle="<->", color=MONO["black"], lw=1.3))
    c.ax.text(0.667, 0.892, r"前向车头时距 $h_f$", ha="center", va="bottom", fontproperties=ZH_SONG, fontsize=9.2, color=MONO["black"])

    c.panel(0.02, 0.37, 0.96, 0.28, "(b) 单次到站决策事件的物理时间分解（半马尔可夫非均匀步长）")
    segs = [
        (0.074, 0.232, MONO["tint_soft"], MONO["mid_dark"], 1.1, "必要上下客停站时间\n$d_{i,j}^{\\mathrm{svc}}$（由在站客流决定）"),
        (0.314, 0.252, MONO["white"], MONO["ink"], 1.4, "附加驻站控制时长\n$a \\in [0, a_{\\max}]$（策略输出）"),
        (0.574, 0.342, MONO["tint_strong"], MONO["mid_dark"], 1.1, "出站驶离与站间道路运行\n$d_{i,j}^{\\mathrm{exit}} + d_{i,j}^{\\mathrm{run}}$（随机路况演化）"),
    ]
    for sx, sw, sbg, sec, slw, stxt in segs:
        c.box(sx, 0.455, sw, 0.095, stxt, edge=sec, fill=sbg, lw=slw, size=8.7)
    ticks = [(0.07, "实际到站 $y_{i,j}^{\\mathrm{a}}$"), (0.31, "驻站决策时刻 $t_s$"), (0.57, "实际离站 $y_{i,j}^{\\mathrm{d}}$"), (0.92, "同车下一站决策")]
    for tx, tlbl in ticks:
        c.ax.plot([tx, tx], [0.425, 0.560], color=MONO["dark"], lw=1.0, zorder=6)
        c.ax.text(tx, 0.402, tlbl, ha="center", va="center", fontproperties=ZH_SONG, fontsize=8.6, color=MONO["black"])

    c.panel(0.02, 0.02, 0.96, 0.32, "(c) 异步事件驱动的车队经验共享闭环控制流")
    c.box(0.05, 0.145, 0.25, 0.105, "事件状态 $s$\n四元类别嵌入 $\\oplus$ 前后时距\n车内载客 $\\oplus$ 站间速度观测", edge=MONO["ink"], fill=MONO["white"], size=8.6)
    c.box(0.375, 0.145, 0.25, 0.105, "共享策略网络 $\\pi_\\theta(a \\mid s)$\n输出有界附加驻站动作\n$a \\in [0, a_{\\max}]$", edge=MONO["ink"], fill=MONO["tint_soft"], lw=1.35, size=8.6)
    c.box(0.70, 0.145, 0.25, 0.105, "走廊交通与客流事件推进\n更新乘客候车、乘车与\n相邻班次车头时距耦合", edge=MONO["ink"], fill=MONO["white"], size=8.6)
    c.arrow((0.30, 0.197), (0.375, 0.197), color=MONO["dark"], lw=1.3)
    c.arrow((0.625, 0.197), (0.70, 0.197), color=MONO["dark"], lw=1.3)
    c.polyline_arrow([(0.825, 0.145), (0.825, 0.068), (0.175, 0.068), (0.175, 0.145)], color=MONO["mid_dark"], lw=1.25)
    c.badge(0.50, 0.068, r"同车跨站转移元组 $(s,\; a,\; r,\; s',\; d)$ 汇总写入全车队共享经验回放池 $\mathcal{D}$", bg=MONO["pill_bg"], fg=MONO["black"], ec=MONO["mid_dark"], size=8.7)
    c.save("fig3-2.png")


# ─────────────────────────────────────────────────────────────────────────────
# 2. fig3-4.png (图3-3): 类别共享策略与RE-SAC集成价值学习结构
# ─────────────────────────────────────────────────────────────────────────────
def build_fig3_4() -> None:
    c = MonoCanvas(11.4, 8.2)
    c.panel(0.02, 0.72, 0.96, 0.26, "(a) 异构事件特征编码与四元可学习类别嵌入层（式(3-6)）")
    c.box(0.04, 0.755, 0.27, 0.155, "离散结构类别标识 $(c_v, c_s, c_t, c_d)$\n车辆 · 站点 · 时段 · 线路方向\n经可学习嵌入矩阵查表拼接\n$e_{\\mathrm{cat}} = E_v(c_v) \\oplus E_s(c_s) \\oplus E_t(c_t) \\oplus E_d(c_d)$", edge=MONO["ink"], fill=MONO["tint_soft"], size=7.6)
    c.box(0.36, 0.755, 0.27, 0.155, "归一化连续运行观测 $o$\n前/后向时距偏差、车内载客\n在站候车负荷与近期站间速度\n按物理量纲上界无量纲化", edge=MONO["ink"], fill=MONO["white"], size=8.5)
    c.box(0.68, 0.755, 0.27, 0.155, "联合特征向量 $x = e_{\\mathrm{cat}} \\oplus o$\n组成车队共享事件状态 $s$\n同步馈入共享策略网络 $\\pi_\\theta$ 与\n$K$ 成员并行价值集成网络", edge=MONO["ink"], fill=MONO["tint_strong"], lw=1.3, size=8.5)
    c.arrow((0.31, 0.832), (0.36, 0.832), color=MONO["mid_dark"], lw=1.2, dashed=True)
    c.polyline_arrow([(0.175, 0.755), (0.175, 0.735), (0.815, 0.735), (0.815, 0.755)], color=MONO["dark"], lw=1.2)
    c.arrow((0.63, 0.832), (0.68, 0.832), color=MONO["dark"], lw=1.3)

    c.panel(0.02, 0.30, 0.96, 0.39, "(b) 共享策略网络与 K 成员动作价值集成（原型逐成员自举 / 六线共享随机双头，K=10）")
    c.box(
        0.04, 0.335, 0.27, 0.275,
        "全连接隐藏层 (单线3×64 / 六线2×64)\n$\\downarrow$\n高斯均值头 $\\mu_\\theta(s)$ 与对数标准差\n$\\downarrow$\n$\\tanh$ 压缩映射 $\\tilde{a} \\in [-1, 1]$\n线性还原有界驻站 $a \\in [0, 60]\\,\\mathrm{s}$\n（温度 $\\alpha$ 截断上界 $0.6$）",
        edge=MONO["ink"], fill=MONO["white"], bold_title="共享策略网络 $\\pi_\\theta(\\cdot \\mid s)$", size=8.1, linespacing=1.26,
    )
    c.box(
        0.36, 0.474, 0.36, 0.138,
        "输入拼接 $(x, \\tilde{a})$，维护 $K=10$ 个独立成员：\n全连接网络（单线3层 / 六线2层，宽64）\n并行输出成员价值 $\\{Q_{\\phi_k}(s,a)\\}_{k=1}^K$\n计算均值 $\\bar{Q}(s,a)$ 与标准差 $\\sigma_Q(s,a)$",
        edge=MONO["ink"], fill=MONO["tint_soft"], bold_title="在线动作价值集成 $\\{Q_{\\phi_k}\\}_{k=1}^K$", size=8.0, linespacing=1.22,
    )
    c.box(
        0.36, 0.312, 0.36, 0.118,
        "单线原型逐成员自举，六线正式实现共享随机双头：\n$\\phi'_k \\leftarrow \\tau_{\\mathrm{soft}}\\phi_k + (1-\\tau_{\\mathrm{soft}})\\phi'_k,\\; k=1,\\dots,K$\n兼顾成员多样性与多线路大样本数值稳定性",
        edge=MONO["mid_dark"], fill=MONO["white"], bold_title="目标价值集成 $\\{\\hat{Q}_{\\phi'_k}\\}_{k=1}^K$", size=8.0, linespacing=1.22,
    )
    c.arrow((0.54, 0.474), (0.54, 0.430), color=MONO["mid_dark"], dashed=True, lw=1.2)
    c.badge(0.642, 0.452, "软更新率 $\\tau_{\\mathrm{soft}}$", bg=MONO["pill_bg"], fg=MONO["black"], ec=MONO["mid"], size=7.6)

    c.box(
        0.755, 0.314, 0.205, 0.296,
        "双重不确定性统计量：\n\n"
        "1) 目标集成分歧方差（式(3-27)）：\n$\\Gamma_{\\mathrm{epi}}(s',a') = \\mathrm{Var}_k(\\hat{Q}_{\\phi'_k})$\n\n"
        "2) 在线集成标准差：\n$\\sigma_Q(s,a) = \\mathrm{Std}_k(Q_{\\phi_k})$\n\n"
        "3) 目标全层 $\\ell_1$ 范数（式(3-28)）：\n$\\kappa_k = \\sum_l \\Vert W_{\\phi'_k}^{(l)}\\Vert_1$",
        edge=MONO["ink"], fill=MONO["tint_strong"], lw=1.35, size=7.8, linespacing=1.22,
    )

    c.polyline_arrow([(0.815, 0.755), (0.815, 0.632), (0.175, 0.632), (0.175, 0.610)], color=MONO["dark"], lw=1.2)
    c.polyline_arrow([(0.815, 0.632), (0.54, 0.632), (0.54, 0.612)], color=MONO["dark"], lw=1.2)
    c.arrow((0.31, 0.540), (0.36, 0.540), color=MONO["dark"], lw=1.3)
    c.arrow((0.72, 0.543), (0.755, 0.543), color=MONO["dark"], lw=1.25)
    c.arrow((0.72, 0.371), (0.755, 0.371), color=MONO["mid_dark"], lw=1.25)

    c.panel(0.02, 0.02, 0.96, 0.25, "(c) 权重范数代理正则化的独立目标回归与置信下界策略更新（式(3-29)～(3-32)）")
    c.box(
        0.04, 0.040, 0.46, 0.162,
        "逐成员独立目标 $y_k = r + \\gamma(1-d)[\\hat{Q}_{\\phi'_k}(s',a') - \\lambda_{\\mathrm{epi}}\\Gamma_{\\mathrm{epi}} - \\lambda_{\\mathrm{ale}}\\kappa_k - \\alpha\\log\\pi_\\theta(a'\\mid s')]$：\n"
        "$\\mathcal{L}_Q(\\phi_k) = \\mathbb{E}_{\\mathcal{D}}\\left[(Q_{\\phi_k}(s,a) - y_k)^2 + \\beta_{\\mathrm{ood}}\\,\\sigma_Q(s,a)\\right]$（式(3-31)）",
        edge=MONO["ink"], fill=MONO["white"], bold_title="动作价值成员更新（权重范数代理正则与认知分歧抑制）", size=7.9,
    )
    c.box(
        0.52, 0.040, 0.44, 0.162,
        "置信下界（LCB，$\\beta_{\\mathrm{lcb}} \\leq 0$）保守柔性策略损失（式(3-32)）：\n"
        "$\\mathcal{L}_\\pi(\\theta) = \\mathbb{E}_{s\\sim\\mathcal{D},\\,\\tilde{a}\\sim\\pi_\\theta}\\left[\\alpha\\log\\pi_\\theta(\\tilde{a}\\mid s) - (\\bar{Q}(s,\\tilde{a}) + \\beta_{\\mathrm{lcb}}\\,\\sigma_Q(s,\\tilde{a}))\\right]$",
        edge=MONO["ink"], fill=MONO["white"], bold_title="共享策略网络更新（主动规避高分歧未知动作）", size=7.9,
    )
    c.polyline_arrow([(0.855, 0.314), (0.855, 0.216), (0.265, 0.216), (0.265, 0.202)], color=MONO["dark"], lw=1.25)
    c.polyline_arrow([(0.855, 0.216), (0.74, 0.216), (0.74, 0.202)], color=MONO["dark"], lw=1.25)
    c.save("fig3-4.png")


# ─────────────────────────────────────────────────────────────────────────────
# 3. fig4-2.png (图4-1): CS-BAPR条件符号约束与BOCD动态保守调制结构
# ─────────────────────────────────────────────────────────────────────────────
def build_fig4_2() -> None:
    c = MonoCanvas(11.4, 8.4)
    c.panel(0.02, 0.68, 0.96, 0.30, "(a) 通用理论原型：12方向11维 SINDy 稀疏辨识与13点玻尔兹曼软极小参考（式(4-14)）")
    c.box(
        0.04, 0.705, 0.28, 0.205,
        "10维连续状态与1维驻站动作（共11维）：\n前/后向时距、计划偏差、基础停站、\n候车/载客负荷、路段速度与进度 + $\\tilde{a}$\n构造含78项的二阶多项式库 $\\Theta(X)$",
        edge=MONO["ink"], fill=MONO["white"], size=8.1,
    )
    c.box(
        0.36, 0.705, 0.28, 0.205,
        "STLSQ稀疏回归（阈值 $\\tau_{\\mathrm{sindy}}=0.01$，式(2-32)）\n按12个线路方向独立拟合11维耦合系统\n（10维状态增量+1维短期代理代价）\n并冻结显式代理代价多项式 $\\hat{c}(x,\\tilde{a})$",
        edge=MONO["ink"], fill=MONO["tint_soft"], size=8.1,
    )
    c.box(
        0.68, 0.705, 0.28, 0.205,
        "13点离散驻站网格 $\\{\\tilde{a}_k\\}_{k=0}^{12}$（步长 5 s）\n玻尔兹曼平滑符号参考映射（式(4-14)）：\n$\\tilde{a}_{\\mathrm{sym}}(x) = \\mathrm{clip}\\sum_{k=0}^{12}\\frac{e^{-\\hat{c}(x,\\tilde{a}_k)/\\tau_{\\mathrm{boltz}}}}{\\sum_{k'}e^{-\\hat{c}(x,\\tilde{a}_{k'})/\\tau_{\\mathrm{boltz}}}}\\tilde{a}_k$\n自动微分提取符号参考雅可比 $Df_{\\mathrm{sym}}(x)$",
        edge=MONO["ink"], fill=MONO["tint_strong"], lw=1.3, size=7.8, linespacing=1.20,
    )
    c.arrow((0.32, 0.807), (0.36, 0.807), color=MONO["dark"], lw=1.3)
    c.arrow((0.64, 0.807), (0.68, 0.807), color=MONO["dark"], lw=1.3)

    c.panel(0.02, 0.35, 0.96, 0.30, "(b) 坐标替换归零差分策略与归一化 Frobenius 雅可比软约束（式(4-13)、式(4-15)）")
    c.box(
        0.04, 0.375, 0.28, 0.20,
        "当前状态 $x$ 与坐标替换参考锚点 $x_{\\mathrm{ref}}(x)$\n同步输入共享分支网络 $f_\\theta(\\cdot)$：\n计算归零差分增量 $f_\\theta(x) - f_\\theta(x_{\\mathrm{ref}}(x))$\n保证参考锚点 $x = x_{\\mathrm{ref}}$ 处增量精确归零",
        edge=MONO["ink"], fill=MONO["tint_soft"], size=8.0,
    )
    c.box(
        0.36, 0.375, 0.28, 0.20,
        "叠加全局基准偏置 $\\beta_0$ 并有界映射（式(4-13)）：\n$\\tilde{a}(x) = \\tanh(\\beta_0 + f_\\theta(x) - f_\\theta(x_{\\mathrm{ref}}(x)))$\n$a_{\\mathrm{hold}}(x) = 30[1 + \\tilde{a}(x)] \\in [0, 60]\\,\\mathrm{s}$\n基准对齐时压低式(4-24)基准点动作误差",
        edge=MONO["ink"], fill=MONO["white"], lw=1.35, size=7.9,
    )
    c.box(
        0.68, 0.375, 0.28, 0.20,
        "归一化雅可比导数软约束（式(4-15)）：\n$\\ell_{\\mathrm{sym}}(x) = \\frac{\\Vert D\\mu_{\\mathrm{det},\\theta}(x) - Df_{\\mathrm{sym}}(x)\\Vert_F^2}{1 + \\Vert Df_{\\mathrm{sym}}(x)\\Vert_F^2}$\n$\\mathcal{L}_{\\mathrm{JC}}(\\theta) = \\frac{1}{B}\\sum_{i=1}^B \\ell_{\\mathrm{sym}}(x_i)$\n以符号参考导数引导策略一阶响应",
        edge=MONO["ink"], fill=MONO["tint_strong"], size=7.8, linespacing=1.20,
    )
    c.arrow((0.32, 0.475), (0.36, 0.475), color=MONO["dark"], lw=1.3)
    c.arrow((0.64, 0.475), (0.68, 0.475), color=MONO["dark"], lw=1.3)
    c.arrow((0.82, 0.705), (0.82, 0.575), color=MONO["mid_dark"], dashed=True, lw=1.25)
    c.badge(0.885, 0.665, "雅可比导数锚定", bg=MONO["pill_bg"], fg=MONO["black"], ec=MONO["mid_dark"], size=7.8)

    c.panel(0.02, 0.02, 0.96, 0.30, "(c) BOCD 游程长度信念更新、动态保守调制与两层实现分工（式(4-10)～(4-16)，表4-1）")
    c.box(
        0.04, 0.052, 0.29, 0.195,
        "近期滑动窗口 $\\mathcal{W}_{\\mathrm{rec}}$ 统计诊断：\n融合 $\\chi_j^{(r)}, \\chi_j^{(q)}, \\chi_j^{(w)}$ 平滑得 $\\tilde{\\chi}_j$\n按似然 $L_j(\\ell)=\\exp[-\\tilde{\\chi}_j^2(1+0.05\\ell)/2]$\n与重置率 $p_{\\mathrm{reset}}=0.02$ 更新后验 $\\rho_j(\\ell)$",
        edge=MONO["ink"], fill=MONO["white"], size=7.9,
    )
    c.box(
        0.365, 0.052, 0.28, 0.195,
        "动态保守系数调制（式(4-11)）：\n$\\lambda_w = \\sum_{\\ell=0}^{19}\\rho_j(\\ell)e^{-0.1\\ell}$\n$\\beta_{\\mathrm{eff}} = -2 - c_{\\mathrm{pen}}\\,\\lambda_w$\n（长沙6线主实现用8/32双窗口门控双分支）",
        edge=MONO["ink"], fill=MONO["tint_soft"], size=7.8,
    )
    c.box(
        0.68, 0.052, 0.28, 0.195,
        "训练稳定化与价值回归目标（式(4-16)）：\n① 奖励标准差 $\\sigma_r$ 缩放  ② $\\alpha \\geq 0.01$ 下界\n③ 目标集成取小 $\\min_{1\\leq k\\leq K} \\hat{Q}_{\\phi'_k}$\n④ 后继批导数惩罚 $-\\lambda_{\\mathrm{sym}}\\mathrm{sg}(\\bar{\\mathcal{L}}'_{\\mathrm{JC}})$",
        edge=MONO["mid_dark"], fill=MONO["tint_strong"], size=7.8, linespacing=1.22,
    )
    c.arrow((0.33, 0.150), (0.365, 0.150), color=MONO["dark"], lw=1.3)
    c.arrow((0.645, 0.150), (0.68, 0.150), color=MONO["dark"], lw=1.3)
    c.save("fig4-2.png")


# ─────────────────────────────────────────────────────────────────────────────
# 4. fig5-2.png (图5-1): 跨保真实验与真实运营应用的数据分工
# ─────────────────────────────────────────────────────────────────────────────
def build_fig5_2() -> None:
    c = MonoCanvas(11.0, 6.2)
    c.panel(0.02, 0.56, 0.96, 0.40, "(a) 本研究实验室跨保真度双仿真基准设定（可复现、可精确受控注入1%–50%偏差）", header_h=0.062)
    c.box(0.05, 0.62, 0.26, 0.22, "固定目标域离线数据集 $\\mathcal{D}_{\\mathrm{off}}$\n由高保真 SUMO 多线走廊采集\n（混合历史规则与探索轨迹，\n训练期零新增 SUMO 在线交互）", edge=MONO["ink"], fill=MONO["tint_soft"], size=8.8)
    c.box(0.37, 0.62, 0.26, 0.22, "低成本源域交互环境 $\\mathcal{M}_{\\mathrm{sim}}$\n经参数标定的简易仿真\n（支持大规模策略探索及 1%–50%\n客流/旅行时间受控偏差注入）", edge=MONO["ink"], fill=MONO["white"], lw=1.3, size=8.8)
    c.box(0.69, 0.62, 0.26, 0.22, "高保真目标域冻结评价 $\\mathcal{M}_{\\mathrm{tgt}}$\n长沙6线信号控制 SUMO 路网\n（冻结训练所得策略参数，执行\n多测试场景闭环乘客服务检验）", edge=MONO["ink"], fill=MONO["tint_strong"], size=8.8)
    c.arrow((0.31, 0.73), (0.37, 0.73), color=MONO["dark"], lw=1.4)
    c.arrow((0.63, 0.73), (0.69, 0.73), color=MONO["dark"], lw=1.4)

    roles = [(0.18, "角色映射：固定目标域历史数据"), (0.50, "角色映射：可廉价试错简易仿真"), (0.82, "角色映射：目标域真实部署检验")]
    for rx, rtxt in roles:
        c.arrow((rx, 0.56), (rx, 0.515), color=MONO["mid"], dashed=True, lw=1.15)
        c.badge(rx, 0.485, rtxt, bg=MONO["pill_bg"], fg=MONO["black"], ec=MONO["panel_edge"], size=8.4)
        c.arrow((rx, 0.455), (rx, 0.41), color=MONO["mid"], dashed=True, lw=1.15)

    c.panel(0.02, 0.03, 0.96, 0.38, "(b) 面向城市实际公交企业落地部署的数据与系统角色同构映射", header_bg=MONO["tint_soft"], header_h=0.062)
    c.box(0.05, 0.09, 0.26, 0.21, "公交AVL/AFC/APC历史运营库\n提取历史到离站时刻、断面客流\n与调度员人工驻站记录", edge=MONO["mid_dark"], fill=MONO["white"], dashed=True, size=8.8)
    c.box(0.37, 0.09, 0.26, 0.21, "经历史AVL标定的仿真训练平台\n（简易仿真或校准微观走廊模型）\n安全承载混合策略与世界模型训练", edge=MONO["mid_dark"], fill=MONO["white"], dashed=True, size=8.8)
    c.box(0.69, 0.09, 0.26, 0.21, "车载调度终端分阶段灰度上线\n结合车载准点/安全护栏约束\n执行实时站点级驻站建议", edge=MONO["mid_dark"], fill=MONO["white"], dashed=True, size=8.8)
    c.arrow((0.31, 0.195), (0.37, 0.195), color=MONO["mid_dark"], dashed=True, lw=1.3)
    c.arrow((0.63, 0.195), (0.69, 0.195), color=MONO["mid_dark"], dashed=True, lw=1.3)
    c.save("fig5-2.png")


# ─────────────────────────────────────────────────────────────────────────────
# 5. fig5-4.png (图5-3): 公交H2O+结构化并发车组编码与双域混合回放训练架构
# ─────────────────────────────────────────────────────────────────────────────
def build_fig5_4() -> None:
    c = MonoCanvas(11.4, 8.4)
    c.panel(0.02, 0.53, 0.96, 0.45, "(a) 结构化同刻车组池化编码器与门控混合驻站策略头（第5.2.3节）")
    c.box(
        0.04, 0.76, 0.24, 0.145,
        "全局上下文前缀 $g_t \\in \\mathbb{R}^5$\n归一化时钟、并发车数与决策序号\n全系统候车 $N^w(t)$ 与车内人数 $N^b(t)$",
        edge=MONO["ink"], fill=MONO["tint_soft"], size=7.8,
    )
    c.box(
        0.04, 0.565, 0.24, 0.170,
        "并发车槽张量 $V_t \\in \\mathbb{R}^{16 \\times 27}$（由229维展开为437维）\n• 槽 $j=c$：当前受控本车 (Ego)\n• 其余槽：同刻顺序车（含已/待决策\n  标志、相对槽位与已选动作 $a_j^{\\mathrm{prev}}$）",
        edge=MONO["ink"], fill=MONO["white"], size=7.7,
    )
    c.box(
        0.32, 0.565, 0.20, 0.170,
        "参数共享车槽编码器\nShared Slot MLP $\\phi_{\\mathrm{slot}}$\nLinear($27 \\to 128$)+LN+SiLU\nLinear($128 \\to 128$)+LN+SiLU\n输出槽嵌入 $H_t \\in \\mathbb{R}^{16 \\times 128}$",
        edge=MONO["ink"], fill=MONO["tint_soft"], size=7.9,
    )
    c.box(
        0.56, 0.565, 0.22, 0.340,
        "五分支掩码对称池化拼接：\n"
        "1) 本车槽嵌入 $h_{\\mathrm{ego}} \\in \\mathbb{R}^{128}$\n"
        "2) 有效槽掩码均值池化 $\\in \\mathbb{R}^{128}$\n"
        "3) 有效槽掩码最大池化 $\\in \\mathbb{R}^{128}$\n"
        "4) 已决策槽均值池化 $\\in \\mathbb{R}^{128}$\n"
        "5) 待决策槽均值池化 $\\in \\mathbb{R}^{128}$\n"
        "$\\oplus$ 全局前缀 $g_t \\in \\mathbb{R}^5 \\Rightarrow z_t \\in \\mathbb{R}^{645}$",
        edge=MONO["ink"], fill=MONO["tint_strong"], lw=1.3, size=7.8, linespacing=1.24,
    )
    c.box(
        0.815, 0.565, 0.145, 0.340,
        "融合主干与门控头：\n"
        "$645\\to 256\\to 256$\n（两层 LN+SiLU）\n$\\downarrow$\n门控对数几率 $g$、\n均值$\\mu$与$\\log\\sigma$\n$p_{\\mathrm{hold}}<0.5\\Rightarrow -1$\n否则 $2\\sigma(\\mu)-1$\n再接物理映射 $F$",
        edge=MONO["ink"], fill=MONO["white"], lw=1.35, size=7.5, linespacing=1.22,
    )
    c.arrow((0.28, 0.65), (0.32, 0.65), color=MONO["dark"], lw=1.3)
    c.arrow((0.52, 0.65), (0.56, 0.65), color=MONO["dark"], lw=1.3)
    c.arrow((0.28, 0.832), (0.56, 0.832), color=MONO["dark"], lw=1.25)
    c.arrow((0.78, 0.735), (0.815, 0.735), color=MONO["dark"], lw=1.3)

    c.panel(0.02, 0.02, 0.96, 0.48, "(b) 公交H2O+ IQL预训练、混合后继价值目标与双域混合回放闭环（式(5-10)～(5-14)，算法 5-1）")
    c.box(
        0.04, 0.285, 0.25, 0.145,
        "目标域固定离线集 $\\mathcal{D}_{\\mathrm{off}}$\n（高保真 SUMO 历史轨迹）\n阶段一：隐式Q学习 (IQL) 50k预训练\n初始化 $V_\\nu, Q_{\\phi_1}, Q_{\\phi_2}$ 与 $\\pi_\\theta$",
        edge=MONO["ink"], fill=MONO["tint_soft"], size=8.1,
    )
    c.box(
        0.04, 0.065, 0.25, 0.175,
        "源域在线回放池 $\\mathcal{D}_{\\mathrm{sim}}$\n（阶段二：简易仿真5k探索预热）\n阶段三：每批次 $50\\%\\,\\mathcal{D}_{\\mathrm{off}}$\n$+\\,50\\%\\,\\mathcal{D}_{\\mathrm{sim}}$ 同步更新 $V_\\nu,Q,\\pi,\\alpha$",
        edge=MONO["ink"], fill=MONO["white"], size=7.8,
    )
    c.box(
        0.34, 0.175, 0.30, 0.255,
        "转移比率判别器（式(5-13)）：\n"
        "• 边缘分类器 $D_{\\psi_M}(s,a)$\n"
        "• 联合分类器 $D_{\\psi_J}(s,a,s',\\Delta t/T_{\\mathrm{hor}})$\n\n"
        "计算截断源样本重要性权重：\n"
        "$w_{\\mathrm{sim}} \\in [10^{-5}, 1]$\n"
        "（验证集泛化不足时自动退回 $w_{\\mathrm{sim}}\\equiv 1$）",
        edge=MONO["ink"], fill=MONO["tint_soft"], size=8.0, linespacing=1.26,
    )
    c.box(
        0.69, 0.235, 0.27, 0.195,
        "混合价值与双域 Huber 回归（式(5-12)、(5-14)）：\n"
        "$y_{\\mathrm{mix}} = r + (1-d)(0.1V_\\nu(s') + 0.9V_{\\mathrm{soft}}(s'))$\n"
        "$\\mathcal{L}_{Q,\\mathrm{mix}}(\\phi_k) = 0.5\\mathbb{E}_{\\mathcal{D}_{\\mathrm{off}}}[l_H(Q_{\\phi_k}-y_{\\mathrm{mix}})]$\n"
        "$\\quad + 0.5\\mathbb{E}_{\\mathcal{D}_{\\mathrm{sim}}}[w_{\\mathrm{sim}} l_H(Q_{\\phi_k}-y_{\\mathrm{mix}})]$",
        edge=MONO["ink"], fill=MONO["tint_strong"], lw=1.35, size=7.5, linespacing=1.26,
    )
    c.box(
        0.69, 0.055, 0.27, 0.140,
        "零新增目标试错确定性部署：\n冻结参数 $\\theta^\\star$ 按门控确定性提案\n经物理映射 $F$ 在 SUMO 闭环检验",
        edge=MONO["ink"], fill=MONO["white"], size=8.1,
    )
    c.arrow((0.29, 0.355), (0.34, 0.34), color=MONO["dark"], lw=1.25)
    c.arrow((0.29, 0.155), (0.34, 0.24), color=MONO["dark"], lw=1.25)
    c.polyline_arrow([(0.165, 0.430), (0.165, 0.446), (0.825, 0.446), (0.825, 0.430)], color=MONO["mid_dark"], dashed=True, lw=1.15)
    c.arrow((0.64, 0.31), (0.69, 0.31), color=MONO["dark"], lw=1.3)
    c.arrow((0.825, 0.235), (0.825, 0.195), color=MONO["dark"], lw=1.3)
    c.save("fig5-4.png")


# ─────────────────────────────────────────────────────────────────────────────
# 6. fig6-2.png (图6-1): MC-WM双候选世界模型校准路由、一步展开与归一化置信流程
# ─────────────────────────────────────────────────────────────────────────────
def build_fig6_2() -> None:
    c = MonoCanvas(11.6, 8.6)
    c.panel(0.02, 0.52, 0.96, 0.46, "(a) 目标离线集按种子互斥三划分、六类输出双模型族与独立校准集自动路由（式(6-2)、式(6-9)）")
    c.box(
        0.04, 0.70, 0.245, 0.205,
        "固定目标域离线集 $\\mathcal{D}_{\\mathrm{off}}$\n按10组需求种子互斥三划分（8:1:1）：\n• 参数拟合集 $\\mathcal{D}_{\\mathrm{fit}}$（训练与展开起点）\n• 早停验证集 $\\mathcal{D}_{\\mathrm{es}}$（早停与置信泛化比）\n• 独立校准集 $\\mathcal{I}_{\\mathrm{cal}}$（模型族比选）",
        edge=MONO["ink"], fill=MONO["tint_soft"], size=7.6,
    )
    c.box(
        0.33, 0.775, 0.305, 0.135,
        "候选族 A：门控残差世界模型（式(6-3)）\n$\\hat{y}_{\\mathrm{res}}(x) = \\hat{\\Delta}(x) + (\\sigma(g_c) m_c + \\sigma(g_d)(1-m_c))\\odot \\hat{y}_{\\mathrm{sim}}(x)$\n（可学习 sigmoid 门控复用冻结源先验）",
        edge=MONO["ink"], fill=MONO["white"], size=7.5,
    )
    c.box(
        0.33, 0.615, 0.305, 0.135,
        "候选族 B：直接目标世界模型（式(6-3)）\n$\\hat{y}_{\\mathrm{dir}}(x) = \\hat{f}_{\\mathrm{dir}}(x)$\n（摆脱重度失准简易仿真的错误先验）",
        edge=MONO["ink"], fill=MONO["tint_soft"], size=7.8,
    )
    c.box(
        0.245, 0.540, 0.465, 0.056,
        "5k初拟合+10k/15k/20k三次加权刷新（重置至首轮权重）；六头路由权[2,2,1,1,1,1]",
        edge=MONO["mid_dark"], fill=MONO["white"], lw=1.0, size=6.8,
    )
    c.diamond(
        0.815, 0.745, 0.145, 0.125,
        "独立校准集 $\\mathcal{I}_{\\mathrm{cal}}$\n加权损失比较（式(6-9)）\n$R_{\\mathrm{dir}} \\leq R_{\\mathrm{res}} \\Rightarrow \\mathrm{dir}$\n否则择优 $\\mathrm{res}$",
        edge=MONO["ink"], fill=MONO["tint_strong"], lw=1.35, size=7.6,
    )
    c.arrow((0.285, 0.840), (0.33, 0.840), color=MONO["dark"], lw=1.3)
    c.arrow((0.285, 0.760), (0.33, 0.682), color=MONO["dark"], lw=1.3)
    c.arrow((0.635, 0.840), (0.692, 0.785), color=MONO["dark"], lw=1.25)
    c.arrow((0.635, 0.682), (0.692, 0.710), color=MONO["dark"], lw=1.25)

    c.panel(0.02, 0.02, 0.96, 0.47, "(b) 目标拟合态一步模型展开、每4步归一化置信更新与价值网络协同优化（式(6-7)～(6-8)，算法 6-1）")
    c.box(
        0.04, 0.255, 0.255, 0.165,
        "双域真实交互经验流 $\\mathcal{L}_{\\mathrm{env}}$\n$\\mathcal{D}_{\\mathrm{off}}$（目标固定离线转移）\n$\\mathcal{D}_{\\mathrm{sim}}$（简易仿真在线探索转移）",
        edge=MONO["ink"], fill=MONO["white"], size=8.1,
    )
    c.box(
        0.345, 0.255, 0.285, 0.165,
        "优胜模型族 $m^\\star$ 一步修正展开\n抽样目标拟合态 $s_i \\sim \\mathcal{D}_{\\mathrm{fit}}$（$t_i/T_{\\mathrm{hor}}<0.75$）\n以当前门控确定性策略 $a_i = \\pi_\\theta^{\\mathrm{det}}(s_i)$ 展开\n泛化比放大误差并按中位数 EMA 维护 $\\tau_e$",
        edge=MONO["ink"], fill=MONO["tint_soft"], lw=1.3, size=7.5,
    )
    c.box(
        0.675, 0.255, 0.285, 0.165,
        "归一化置信网络 $Q_\\xi^\\Delta(s_i,a_i)\\leq 0$（每4步更新）：\n$q_i^{\\mathrm{norm}} = (1-\\gamma_\\Delta)\\log c_i + \\gamma_\\Delta(1-d_i)Q_{\\bar{\\xi}}^\\Delta$\n（$\\gamma_\\Delta=0.9$，非终止步凸组合，式(6-7)）\n模型样本权重：$w_i^\\Delta = \\exp(Q_\\xi^\\Delta) \\in (0, 1]$",
        edge=MONO["ink"], fill=MONO["tint_strong"], size=7.5, linespacing=1.26,
    )
    c.box(
        0.18, 0.055, 0.64, 0.130,
        "双价值网络联合更新（式(6-8)，主配置 $\\lambda_{\\mathrm{mod}} = 0.25$；策略网络按最大熵目标独立更新）：\n"
        "$\\mathcal{L}_Q(\\phi_k) = 0.75\\,\\mathcal{L}_{\\mathrm{env}}(\\phi_k) + 0.25\\,\\mathbb{E}_i\\left[w_i^\\Delta \\cdot l_H\\left(Q_{\\phi_k}(s_i, a_i) - y_i\\right)\\right]$",
        edge=MONO["ink"], fill=MONO["white"], lw=1.35, bold_title="双价值网络与共享车组策略网络协同优化", size=7.9,
    )

    c.polyline_arrow([(0.815, 0.620), (0.815, 0.436), (0.4875, 0.436), (0.4875, 0.420)], color=MONO["dark"], lw=1.35)
    c.badge(0.892, 0.570, "优胜模型族 $m^\\star$", bg=MONO["pill_bg"], fg=MONO["black"], ec=MONO["ink"], size=7.8)

    c.arrow((0.295, 0.338), (0.345, 0.338), color=MONO["dark"], lw=1.25)
    c.arrow((0.630, 0.338), (0.675, 0.338), color=MONO["dark"], lw=1.25)

    c.polyline_arrow([(0.165, 0.255), (0.165, 0.120), (0.180, 0.120)], color=MONO["dark"], lw=1.35)
    c.badge(0.098, 0.195, "双域环境经验 (0.75)", bg=MONO["pill_bg"], fg=MONO["black"], ec=MONO["mid_dark"], size=7.8)

    c.polyline_arrow([(0.835, 0.255), (0.835, 0.120), (0.820, 0.120)], color=MONO["dark"], lw=1.35)
    c.badge(0.902, 0.195, "置信模型经验 (0.25)", bg=MONO["pill_bg"], fg=MONO["black"], ec=MONO["mid_dark"], size=7.8)
    c.save("fig6-2.png")


def main() -> None:
    build_fig3_2()
    build_fig3_4()
    build_fig4_2()
    build_fig5_2()
    build_fig5_4()
    build_fig6_2()
    print("ALL 6 MONOCHROME SCHEMATICS RENDERED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
