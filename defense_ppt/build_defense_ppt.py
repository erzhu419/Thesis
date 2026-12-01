#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build the 35-slide Chinese PhD Defense Presentation (中南大学博士学位论文答辩)
for 《从仿真到现实的公交系统驻站控制方法研究》.

Design principles:
- 16:9 widescreen (13.333 x 7.5 in), CSU Navy + Transport Teal academic palette
- Traffic-problem-first storytelling (assertion-evidence titles, real 400-DPI figures,
  crisp KPI cards, minimal formulas, clear 4-stage Sim-to-Real progression)
- 32 main slides (~35-38 min standard Chinese PhD defense) + 3 strategic Q&A backup slides
- Native Windows Microsoft YaHei typography + embedded quick-cue Presenter Notes
"""
from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.xmlchemy import OxmlElement

THESIS_DIR = Path("/home/erzhu419/mine_code/Thesis")
FIG_DIR = THESIS_DIR / "defense_ppt" / "assets" / "ppt_figs"
ASSET_DIR = THESIS_DIR / "defense_ppt" / "assets"
OUT_PPTX = THESIS_DIR / "defense_ppt" / "中南大学博士学位论文答辩_从仿真到现实的公交系统驻站控制方法研究.pptx"

# Strict 3-Color CSU Academic Palette (<= 3 chromatic colors per slide across all 35 slides)
#   Color 1 (Primary):   CSU Deep Navy   (#0B3969 / dark #072547 / light tint #EEF3F8)
#   Color 2 (Secondary): Transport Teal  (#16779E / deep #0E5A7A / light tint #E8F4F9)
#   Color 3 (Accent):    Academic Amber  (#B45309 / on-navy gold #E09F3E / light tint #FEF7EC)
#   Neutrals (Achromatic): White #FFFFFF, Soft Card #F6F8FB, Border #CBD5E1, Ink/Slate/Muted
C_NAVY      = RGBColor(0x0B, 0x39, 0x69)  # Color 1: Primary CSU Deep Navy
C_NAVY_DARK = RGBColor(0x07, 0x25, 0x47)  # Color 1 (darker shade on cover/closing)
C_NAVY_BG   = RGBColor(0xEE, 0xF3, 0xF8)  # Color 1 (very soft tint)
C_TEAL      = RGBColor(0x16, 0x77, 0x9E)  # Color 2: Secondary Transport Teal
C_TEAL_DARK = RGBColor(0x0E, 0x5A, 0x7A)  # Color 2 (high-contrast hero text)
C_TEAL_BG   = RGBColor(0xE8, 0xF4, 0xF9)  # Color 2 (soft hero/method tint)
C_AMBER     = RGBColor(0xB4, 0x53, 0x09)  # Color 3: Warm Academic Amber-Ochre (alerts/pain points/accent)
C_AMBER_BG  = RGBColor(0xFE, 0xF7, 0xEC)  # Color 3 (soft warm alert tint)
C_GOLD_LINE = RGBColor(0xE0, 0x9F, 0x3E)  # Color 3 (luminous amber-gold on dark navy backgrounds)

# Semantic aliases strictly mapped inside the 3-color system (NO extra crimson/green hues!)
C_CRIMSON   = C_AMBER                     # Pain points & risks -> unified into Color 3 (Amber)
C_CRIM_BG   = C_AMBER_BG
C_GREEN     = C_TEAL_DARK                 # Hero wins & savings -> unified into Color 2 (Deep Teal)
C_GREEN_BG  = C_TEAL_BG

# Pure Neutral Grays & Text
C_INK       = RGBColor(0x1E, 0x29, 0x3B)  # Body dark charcoal
C_SLATE     = RGBColor(0x47, 0x55, 0x69)  # Secondary text
C_MUTED     = RGBColor(0x64, 0x74, 0x8B)  # Captions / footer
C_BG_CARD   = RGBColor(0xF6, 0xF8, 0xFB)  # Subtle neutral card fill
C_BORDER    = RGBColor(0xCB, 0xD5, 0xE1)  # Hairline border
C_WHITE     = RGBColor(0xFF, 0xFF, 0xFF)

FONT_ZH = "Microsoft YaHei"
FONT_NUM = "Segoe UI"

SECTIONS = [
    ("01 研究背景", C_NAVY),
    ("02 平稳随机·RE-SAC", C_TEAL),
    ("03 非平稳突变·CS-BAPR", C_AMBER),
    ("04 跨保真混合·H2O+", C_NAVY),
    ("05 重度失配·MC-WM", C_TEAL_DARK),
    ("06 总结与成果", C_NAVY_DARK),
]

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK_LAYOUT = prs.slide_layouts[6]


def set_cell_border(cell, color="CBD5E1", sz="6"):
    tcPr = cell._tc.get_or_add_tcPr()
    for edge in ("lnL", "lnR", "lnT", "lnB"):
        ln = OxmlElement(f"a:{edge}")
        ln.set("w", str(int(sz) * 1270))
        ln.set("cap", "flat")
        ln.set("cmpd", "sng")
        ln.set("algn", "ctr")
        solidFill = OxmlElement("a:solidFill")
        srgbClr = OxmlElement("a:srgbClr")
        srgbClr.set("val", color)
        solidFill.append(srgbClr)
        ln.append(solidFill)
        tcPr.append(ln)


def set_cell_margins(cell, left=0.06, right=0.06, top=0.04, bottom=0.04):
    cell.margin_left = Inches(left)
    cell.margin_right = Inches(right)
    cell.margin_top = Inches(top)
    cell.margin_bottom = Inches(bottom)


def set_notes(slide, text):
    notes_slide = slide.notes_slide
    notes_slide.notes_text_frame.text = text


def add_rect(slide, x, y, w, h, fill=None, line=None, line_pt=0.75, rounded=False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        shp.adjustments[0] = 0.04
    if fill is not None:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    else:
        shp.fill.background()
    if line is not None:
        shp.line.color.rgb = line
        shp.line.width = Pt(line_pt)
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def add_textbox(slide, x, y, w, h, text="", font_size=14, bold=False, color=C_INK,
                align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, font_name=FONT_ZH, line_spacing=1.22):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    if text:
        lines = text.split("\n")
        for idx, line in enumerate(lines):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.alignment = align
            p.line_spacing = line_spacing
            run = p.add_run()
            run.text = line
            run.font.name = font_name
            run.font.size = Pt(font_size)
            run.font.bold = bold
            run.font.color.rgb = color
    return tb


def add_bullets(slide, x, y, w, h, items, font_size=13.5, color=C_INK, space_after=6, line_spacing=1.24):
    """items: list of (lead_bold, body_text, optional_lead_color)"""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing
        lead = item[0]
        body = item[1]
        lcol = item[2] if len(item) > 2 else C_NAVY
        if lead:
            r0 = p.add_run()
            r0.text = f"▪ {lead}"
            r0.font.name = FONT_ZH
            r0.font.size = Pt(font_size)
            r0.font.bold = True
            r0.font.color.rgb = lcol
        if body:
            r1 = p.add_run()
            r1.text = body if lead else f"▪ {body}"
            r1.font.name = FONT_ZH
            r1.font.size = Pt(font_size)
            r1.font.bold = False
            r1.font.color.rgb = color
    return tb


def add_picture_fit(slide, img_path, x, y, w, h, border=True, caption=None):
    """Place image centered inside (x, y, w, h) preserving exact aspect ratio."""
    img_path = Path(img_path)
    if border:
        add_rect(slide, x, y, w, h, fill=C_WHITE, line=C_BORDER, line_pt=0.85, rounded=True)
    cap_h = 0.25 if caption else 0.0
    pad = 0.04
    box_w = w - 2 * pad
    box_h = h - 2 * pad - cap_h
    with Image.open(img_path) as im:
        iw, ih = im.size
    ar = iw / ih
    if box_w / box_h > ar:
        pic_h = box_h
        pic_w = pic_h * ar
    else:
        pic_w = box_w
        pic_h = pic_w / ar
    px = x + pad + (box_w - pic_w) / 2
    py = y + pad + (box_h - pic_h) / 2
    slide.shapes.add_picture(str(img_path), Inches(px), Inches(py), width=Inches(pic_w), height=Inches(pic_h))
    if caption:
        add_textbox(slide, x + 0.06, y + h - cap_h - 0.01, w - 0.12, cap_h,
                    caption, font_size=10.2, bold=False, color=C_MUTED, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)


def add_kpi_card(slide, x, y, w, h, big_val, label, sub="", accent=C_NAVY, bg=C_BG_CARD, val_size=None):
    add_rect(slide, x, y, w, h, fill=bg, line=C_BORDER, line_pt=0.75, rounded=True)
    # Left accent bar
    add_rect(slide, x, y + 0.08, 0.07, h - 0.16, fill=accent, line=None, rounded=False)
    if val_size is None:
        if w < 2.55 and len(big_val) >= 11:
            val_size = 15.5
        elif w < 2.55 and len(big_val) >= 8:
            val_size = 17.5
        elif len(big_val) >= 13:
            val_size = 18.5
        elif len(big_val) >= 10:
            val_size = 20.0
        else:
            val_size = 22.0
    add_textbox(slide, x + 0.14, y + 0.06, w - 0.20, 0.42, big_val,
                font_size=val_size, bold=True, color=accent, font_name=FONT_NUM, valign=MSO_ANCHOR.MIDDLE)
    add_textbox(slide, x + 0.14, y + 0.47, w - 0.20, 0.28, label,
                font_size=11.8 if w >= 2.55 else 11.2, bold=True, color=C_INK, valign=MSO_ANCHOR.MIDDLE)
    if sub:
        add_textbox(slide, x + 0.14, y + 0.74, w - 0.20, h - 0.78, sub,
                    font_size=10.3 if w >= 2.55 else 9.8, bold=False, color=C_SLATE, line_spacing=1.15)


def add_card(slide, x, y, w, h, title, items=None, body_text=None, accent=C_NAVY, bg=C_BG_CARD, title_size=13.5, body_size=12.5):
    add_rect(slide, x, y, w, h, fill=bg, line=C_BORDER, line_pt=0.8, rounded=True)
    # Top accent strip
    add_rect(slide, x, y, w, 0.06, fill=accent, line=None)
    is_two_line = ("\n" in title)
    th = 0.56 if is_two_line else 0.34
    by = y + (0.72 if is_two_line else 0.46)
    add_textbox(slide, x + 0.14, y + 0.10, w - 0.28, th, title,
                font_size=title_size, bold=True, color=accent, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.16)
    if items:
        add_bullets(slide, x + 0.12, by, w - 0.24, h - (by - y) - 0.06, items, font_size=body_size, space_after=5)
    elif body_text:
        add_textbox(slide, x + 0.14, by, w - 0.28, h - (by - y) - 0.06, body_text,
                    font_size=body_size, color=C_INK, line_spacing=1.25)


def add_styled_table(slide, x, y, w, h, headers, rows, col_widths, hero_row_idx=None, font_size=11.0):
    n_rows = len(rows) + 1
    n_cols = len(headers)
    tbl_shape = slide.shapes.add_table(n_rows, n_cols, Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = tbl_shape.table
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)
    # Header row
    for ci, htxt in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        set_cell_margins(cell, 0.05, 0.05, 0.04, 0.04)
        set_cell_border(cell, "0B3969", "6")
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER if ci > 0 else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = htxt
        r.font.name = FONT_ZH
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = C_WHITE
    # Data rows
    for ri, row in enumerate(rows):
        is_hero = (hero_row_idx is not None and ri == hero_row_idx)
        bg = C_GREEN_BG if is_hero else (C_WHITE if ri % 2 == 0 else C_BG_CARD)
        for ci, val in enumerate(row):
            cell = tbl.cell(ri + 1, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            set_cell_margins(cell, 0.05, 0.05, 0.03, 0.03)
            set_cell_border(cell, "CBD5E1", "5")
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if ci > 0 else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT_ZH
            r.font.size = Pt(font_size)
            r.font.bold = is_hero or (ci == 0 and is_hero)
            r.font.color.rgb = C_GREEN if is_hero else C_INK
    return tbl_shape


def new_content_slide(sec_idx, title, page_label, backup=False):
    slide = prs.slides.add_slide(BLANK_LAYOUT)
    # Pure white background
    add_rect(slide, 0, 0, 13.333, 7.5, fill=C_WHITE)

    # Top header band
    sec_name, sec_col = ("备用页 · 专家问答", C_SLATE) if backup else SECTIONS[sec_idx]
    # Thin top accent bar
    add_rect(slide, 0, 0, 13.333, 0.07, fill=sec_col)
    # Section pill badge
    pill_w = 2.05 if not backup else 2.15
    pill = add_rect(slide, 0.45, 0.22, pill_w, 0.36, fill=sec_col, rounded=True)
    add_textbox(slide, 0.45, 0.22, pill_w, 0.36, sec_name,
                font_size=11.5, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    # Assertion title
    add_textbox(slide, 0.45 + pill_w + 0.18, 0.16, 13.333 - (0.45 + pill_w + 0.18) - 0.45, 0.50,
                title, font_size=19.5, bold=True, color=C_NAVY, valign=MSO_ANCHOR.MIDDLE)
    # Crisp divider under header
    add_rect(slide, 0.45, 0.74, 12.433, 0.02, fill=C_BORDER)
    add_rect(slide, 0.45, 0.74, 2.2, 0.03, fill=sec_col)

    # Bottom footer band
    add_rect(slide, 0.45, 7.08, 12.433, 0.015, fill=C_BORDER)
    add_textbox(slide, 0.45, 7.12, 5.8, 0.30,
                "中南大学博士学位论文答辩  ｜  从仿真到现实的公交系统驻站控制方法研究",
                font_size=9.5, color=C_MUTED, valign=MSO_ANCHOR.MIDDLE)
    # Progress dots in center (for main slides)
    if not backup:
        start_x = 6.65
        seg_w = 0.68
        gap = 0.10
        for i in range(6):
            fc = SECTIONS[i][1] if i == sec_idx else (RGBColor(0x94, 0xA3, 0xB8) if i < sec_idx else RGBColor(0xE2, 0xE8, 0xF0))
            add_rect(slide, start_x + i * (seg_w + gap), 7.23, seg_w, 0.08, fill=fc, rounded=True)
    add_textbox(slide, 11.4, 7.12, 1.48, 0.30, page_label,
                font_size=10.0, bold=True, color=C_NAVY, align=PP_ALIGN.RIGHT, valign=MSO_ANCHOR.MIDDLE, font_name=FONT_NUM)
    return slide


def add_staircase_sidebar(slide, active_stage):
    """Left vertical 4-stage Sim-to-Real research tracker on chapter opener slides (stage 1..4)."""
    add_rect(slide, 0.45, 0.96, 3.05, 5.92, fill=C_NAVY, rounded=True)
    add_textbox(slide, 0.62, 1.08, 2.70, 0.56, "从仿真到现实\n四阶段递进研究主线",
                font_size=14.2, bold=True, color=C_WHITE, line_spacing=1.22)
    add_rect(slide, 0.62, 1.75, 1.25, 0.04, fill=C_GOLD_LINE)

    stages = [
        (1, "第 3 章 · RE-SAC", "平稳随机 · 稳定车队", "无目标日志｜车队共享＋风险正则"),
        (2, "第 4 章 · CS-BAPR", "非平稳突变 · 抗客流冲击", "无目标日志｜变点检测＋物理约束"),
        (3, "第 5 章 · 公交 H2O+", "跨保真混合 · 零试错迁移", "固定日志｜相似度加权混合训练"),
        (4, "第 6 章 · MC-WM", "重度失配 · 世界模型修正", "固定日志｜抗 50%–75% 仿真失准"),
    ]
    y0 = 1.92
    for num, head, sub1, sub2 in stages:
        is_act = (num == active_stage)
        is_done = (num < active_stage)
        fc = C_WHITE if is_act else (RGBColor(0x16, 0x4E, 0x7A) if is_done else RGBColor(0x0E, 0x2F, 0x56))
        ec = C_GOLD_LINE if is_act else None
        add_rect(slide, 0.62, y0, 2.71, 1.05, fill=fc, line=ec, line_pt=2.0 if is_act else 0, rounded=True)
        badge_col = C_AMBER if is_act else (C_GREEN if is_done else C_MUTED)
        badge_txt = f"当前：研究 {num}" if is_act else (f"✓ 已汇报：研究 {num}" if is_done else f"研究 {num}")
        add_textbox(slide, 0.74, y0 + 0.06, 2.45, 0.24, badge_txt,
                    font_size=9.5, bold=True, color=badge_col)
        add_textbox(slide, 0.74, y0 + 0.30, 2.45, 0.28, head,
                    font_size=12.5, bold=True, color=C_NAVY if is_act else C_WHITE)
        add_textbox(slide, 0.74, y0 + 0.58, 2.45, 0.42, f"{sub1}\n{sub2}",
                    font_size=9.5, color=C_SLATE if is_act else RGBColor(0xCB, 0xD5, 0xE1), line_spacing=1.15)
        y0 += 1.20


# =============================================================================
# SLIDE 1: COVER PAGE (中南大学博士学位论文答辩封面)
# =============================================================================
s1 = prs.slides.add_slide(BLANK_LAYOUT)
add_rect(s1, 0, 0, 13.333, 7.5, fill=C_WHITE)
# Left deep navy architectural block
add_rect(s1, 0, 0, 4.35, 7.5, fill=C_NAVY)
add_rect(s1, 4.35, 0, 0.12, 7.5, fill=C_GOLD_LINE)
# Decorative translucent-like geometry on left navy panel
add_rect(s1, 0, 5.75, 4.35, 1.75, fill=C_NAVY_DARK)
add_rect(s1, 0.55, 0.75, 3.25, 0.05, fill=C_GOLD_LINE)
add_textbox(s1, 0.55, 0.95, 3.25, 0.55, "中 南 大 学",
            font_size=28, bold=True, color=C_WHITE)
add_textbox(s1, 0.55, 1.52, 3.35, 0.40, "CENTRAL SOUTH UNIVERSITY",
            font_size=12.5, bold=True, color=RGBColor(0x93, 0xC5, 0xFD), font_name=FONT_NUM)
add_textbox(s1, 0.55, 2.05, 3.35, 0.70, "交通运输工程学院\n博士学位论文答辩",
            font_size=17, bold=True, color=C_WHITE, line_spacing=1.35)

# Four-stage mini summary on left bottom dark block
add_textbox(s1, 0.55, 5.90, 3.35, 1.40,
            "核心研究主线\n• 平稳随机稳健控制（RE-SAC）\n• 非平稳突变自适应（CS-BAPR）\n• 零试错跨保真混合（公交 H2O+）\n• 重度失配世界模型（MC-WM）",
            font_size=11.0, color=RGBColor(0xE2, 0xE8, 0xF0), line_spacing=1.32)

# Right main title area
add_rect(s1, 5.05, 0.85, 2.55, 0.38, fill=C_TEAL_BG, line=C_TEAL, line_pt=1.0, rounded=True)
add_textbox(s1, 5.05, 0.85, 2.55, 0.38, "博士学位论文答辩报告",
            font_size=12, bold=True, color=C_TEAL, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

add_textbox(s1, 5.05, 1.48, 7.75, 1.45,
            "从仿真到现实的公交系统\n驻站控制方法研究",
            font_size=33, bold=True, color=C_NAVY, line_spacing=1.22)
add_textbox(s1, 5.05, 3.00, 7.75, 0.72,
            "Research on Bus System Holding Control Methods\nfrom Simulation to Reality",
            font_size=15.5, bold=False, color=C_SLATE, font_name=FONT_NUM, line_spacing=1.25)

add_rect(s1, 5.05, 3.92, 7.45, 0.03, fill=C_NAVY)

# Metadata grid on right bottom
meta_rows = [
    ("博 士 研 究 生", "张异凡", "指 导 教 师", "郑  亮  教授"),
    ("一 级 学 科", "交通运输工程", "二 级 学 科", "交通运输规划与管理"),
    ("研 究 方 向", "公共交通运营优化与智能控制", "答 辩 日 期", "2026 年 12 月"),
]
my = 4.25
for k1, v1, k2, v2 in meta_rows:
    add_textbox(s1, 5.05, my, 1.40, 0.42, k1, font_size=12.5, bold=True, color=C_SLATE, valign=MSO_ANCHOR.MIDDLE)
    add_textbox(s1, 6.45, my, 2.75, 0.42, v1, font_size=13.2, bold=True, color=C_NAVY, valign=MSO_ANCHOR.MIDDLE)
    add_textbox(s1, 9.30, my, 1.30, 0.42, k2, font_size=12.5, bold=True, color=C_SLATE, valign=MSO_ANCHOR.MIDDLE)
    add_textbox(s1, 10.60, my, 2.30, 0.42, v2, font_size=13.2, bold=True, color=C_NAVY, valign=MSO_ANCHOR.MIDDLE)
    my += 0.62

add_textbox(s1, 5.05, 6.62, 7.70, 0.40,
            "依托场景：长沙市中心城区 6 条双向骨干公交共线走廊（12 方向 · 353 站 · 246 信号路口 · 389 班次）",
            font_size=11.0, color=C_MUTED)
set_notes(s1, "【封面｜0.5分钟】尊敬的各位答辩委员会专家、老师：下午好！我是交通运输工程学院博士研究生张异凡，导师是郑亮教授。今天汇报的题目是《从仿真到现实的公交系统驻站控制方法研究》。整篇论文围绕一个大家每天坐公交都深有体会的老大难问题展开——怎么让公交车不串车、少让乘客干等，并且让智能调度算法真正安全地从计算机仿真走向真实城市道路。")


# =============================================================================
# SLIDE 2: OUTLINE (汇报提纲与演进主线)
# =============================================================================
s2 = new_content_slide(0, "汇报提纲：围绕“从仿真到现实”四阶段递进研究", "2 / 32")

outline_cards = [
    ("01", "研究背景与核心科学问题", "为什么公交总串车？为何实车不能试错？\n长沙 6 线实证底座与 4 大递进问题", C_NAVY),
    ("02", "第 3 章 · 平稳随机稳健控制", "RE-SAC：区分车/站/时段共享经验＋\n两类风险分离控制，串车率降超九成", C_TEAL),
    ("03", "第 4 章 · 非平稳突变自适应", "CS-BAPR：在线突变检测＋短期物理约束\n七类平稳及冲击工况成本均为最低", C_AMBER),
    ("04", "第 5 章 · 跨保真离线混合训练", "公交 H2O+：严守零试错，巧用历史日志\n按相似度加权混合，探明 ≤20% 边界", C_NAVY),
    ("05", "第 6 章 · 抗重度失配世界模型", "MC-WM：仿真失准高达 50%–75% 时，\n双族自动择优世界模型稳住全网收益", C_GREEN),
    ("06", "全文总结、创新点与成果展望", "四章工程选型建议、四大核心创新、\n攻读博士期间论文成果与实车落地路线", C_NAVY_DARK),
]

for idx, (num, head, desc, col) in enumerate(outline_cards):
    row = idx // 3
    col_i = idx % 3
    cx = 0.45 + col_i * 4.22
    cy = 1.02 + row * 2.22
    add_rect(s2, cx, cy, 4.00, 1.98, fill=C_BG_CARD, line=C_BORDER, line_pt=0.9, rounded=True)
    add_rect(s2, cx, cy, 4.00, 0.08, fill=col)
    # Number badge
    add_rect(s2, cx + 0.18, cy + 0.22, 0.56, 0.46, fill=col, rounded=True)
    add_textbox(s2, cx + 0.18, cy + 0.22, 0.56, 0.46, num,
                font_size=16, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, font_name=FONT_NUM)
    add_textbox(s2, cx + 0.86, cy + 0.20, 2.98, 0.50, head,
                font_size=14.5, bold=True, color=col, valign=MSO_ANCHOR.MIDDLE)
    add_textbox(s2, cx + 0.18, cy + 0.82, 3.64, 1.02, desc,
                font_size=12.5, color=C_INK, line_spacing=1.35)

# Bottom narrative ribbon
add_rect(s2, 0.45, 5.65, 12.433, 1.20, fill=C_NAVY, rounded=True)
add_textbox(s2, 0.68, 5.76, 12.0, 0.34, "贯穿全文的交通工程叙事主线（预计汇报约 35 分钟）",
            font_size=13.5, bold=True, color=C_GOLD_LINE)
add_textbox(s2, 0.68, 6.14, 12.0, 0.62,
            "现实痛点（串车与实车零试错）  →  先在平稳路况稳住车队（Ch3）  →  再扛住早晚高峰与突发脉冲（Ch4）  →  接着引入历史日志安全跨越仿真与现实鸿沟（Ch5）  →  最终连仿真严重失准也能稳健控场（Ch6）",
            font_size=12.2, color=C_WHITE, line_spacing=1.32)
set_notes(s2, "【汇报提纲｜0.8分钟】整个汇报分六部分，核心围绕同一条工程主线展开：为了把强化学习驻站控制安全送上真实公交车，我们依次解决四个现实问题——先稳定日常随机运行，再应对突发客流与路况突变，接着利用现成历史运营日志在零试错下跨越仿真到现实鸿沟，最后解决仿真参数重度失配下的稳健控制。")


# =============================================================================
# SLIDE 3: TRAFFIC PAIN POINT — BUS BUNCHING & WHY BUS HOLDING
# =============================================================================
s3 = new_content_slide(0, "现实痛点：为什么公交车总串车？为什么首选“动态驻站控制”？", "3 / 32")

# Top: custom bunching diagram
add_picture_fit(s3, ASSET_DIR / "bunching_mechanism.png", 0.45, 0.92, 12.433, 3.72, border=True)

# Bottom: compact comparison of 5 transit control strategies (Table 2-1 distilled)
add_textbox(s3, 0.45, 4.74, 12.433, 0.32, "表：五类常见公交在途控制措施对比 —— 为何本文聚焦“动态驻站控制（Bus Holding）”？",
            font_size=12.5, bold=True, color=C_NAVY)

add_styled_table(
    s3, 0.45, 5.08, 12.433, 1.84,
    headers=["在途控制措施", "物理控制对象", "所需权限与硬件门槛", "对乘客与社会交通的工程影响"],
    rows=[
        ["动态驻站控制（本文）", "车辆离站时刻（利用既有停站）", "仅需公交企业自身调度权限，无需改信号", "不取消站、不拒载、不扰社会车；仅微调在途时间与折返余量"],
        ["跳站控制 / 限制上客", "跳过中间站 / 提前关门拒载", "公交运营调度与司乘配合", "直接破坏服务承诺，被拒载/越站乘客抱怨强烈"],
        ["路段车速调节", "路段区间行驶速度", "依赖网联车路协同或高精度驾驶", "受道路限速与社会车拥堵挤压，现实提速空间极窄"],
        ["公交信号优先（TSP）", "路口红绿灯绿时延长/早断", "需城市交警部门路侧信号机开放权限", "跨部门协调难，且容易侵占相交方向社会车绿灯资源"],
    ],
    col_widths=[2.25, 2.55, 3.25, 4.383],
    hero_row_idx=0,
    font_size=10.8
)
set_notes(s3, "【现实痛点｜1.5分钟】各位老师，坐公交最常遇到“等半天不来，一来来两三辆”。上半张图画出串车机理：它是一个自我放大的正反馈——前车吃个红灯晚点几十秒，下一站候客变多、上客变慢、越来越慢；后车候客减少、停站变短、不断追近，最后首尾扎堆。下半张表对比了五种在途措施：跳站和限客伤乘客、调速受拥堵限制、信号优先需交警开放权限；唯独动态驻站控制完全在公交企业自身调度权限内，在关键站让偏快的车适度多停几秒、拉匀车头时距，是最易落地的调控手段。")


# =============================================================================
# SLIDE 4: SIM-TO-REAL GAP & 2x2 RESEARCH POSITIONING MATRIX
# =============================================================================
s4 = new_content_slide(0, "核心工程瓶颈：强化学习落地真实公交的“Sim-to-Real”鸿沟与研究格局", "4 / 32")

# Top conflict strip (2 cards)
add_rect(s4, 0.45, 0.90, 6.08, 0.96, fill=C_CRIM_BG, line=C_CRIMSON, line_pt=1.2, rounded=True)
add_textbox(s4, 0.62, 0.94, 5.75, 0.30, "现实硬约束：真实公交车绝对不能上马路做几万次在线试错！",
            font_size=13.0, bold=True, color=C_CRIMSON)
add_textbox(s4, 0.62, 1.25, 5.75, 0.56, "公交运营严守安全与服务底线，AI 只能在自建“简易仿真（源域）”练手，再部署至真实路网（本文以高保真微观 SUMO 作为安全代理目标域）。",
            font_size=10.6, color=C_INK, line_spacing=1.20)

add_rect(s4, 6.80, 0.90, 6.08, 0.96, fill=C_TEAL_BG, line=C_TEAL, line_pt=1.2, rounded=True)
add_textbox(s4, 6.97, 0.94, 5.75, 0.30, "必然撞上的核心矛盾：仿真便宜但失真，现实复杂又善变！",
            font_size=13.0, bold=True, color=C_NAVY)
add_textbox(s4, 6.97, 1.26, 5.75, 0.54, "一旦从简易仿真搬进真实路网，随机扰动、客流突变、微观信号混行差异与长期参数标定失配会层层爆发——必须按“数据条件 × 失配程度”两轴逐关破解！",
            font_size=11.0, color=C_INK, line_spacing=1.22)

# Main visual: custom 2x2 Sim-to-Real positioning matrix
add_picture_fit(s4, ASSET_DIR / "sim2real_matrix.png", 0.45, 1.98, 12.433, 4.96, border=True)
set_notes(s4, "【核心瓶颈与2x2格局｜1.5分钟】为什么用传统规则不够、直接套现成强化学习又落不了地？核心卡点就在“Sim-to-Real 鸿沟”：真车每天拉着几万乘客，不可能像下围棋那样让 AI 在马路上试错几万回；只能在简化仿真里练，可一搬到真实路网就水土不服。这张 2×2 矩阵就是我整篇博士论文的顶层骨架：横轴是路况突变和仿真失真有多严重，纵轴是公交公司手头有没有历史运行日志，四章正好把四个现实象限严丝合缝地逐级打通。")


# =============================================================================
# SLIDE 5: CHANGSHA 6-LINE REAL-WORLD CORRIDOR BASELINE
# =============================================================================
s5 = new_content_slide(0, "实证底座：长沙市中心城区 6 条双向骨干公交共线走廊与真实数据", "5 / 32")

# Top 4 KPI cards
add_kpi_card(s5, 0.45, 0.92, 2.96, 1.15, "6 线 · 12 方向", "多线共线骨干走廊", "7/102/122/311/406/705 路\n24,000 s 完整早高峰运营时域", C_NAVY)
add_kpi_card(s5, 3.60, 0.92, 2.96, 1.15, "353 站 · 75 共站", "含 27 处 ≥3 线枢纽", "贯穿 H1（4线）及 H2–H4（3线）\n四大核心共线换乘枢纽", C_TEAL)
add_kpi_card(s5, 6.75, 0.92, 2.96, 1.15, "246 信号 · 2260 边", "高保真微观 SUMO 路网", "反推 217 小区社会车流 OD\n真实红灯排队与混行车道竞争", C_AMBER)
add_kpi_card(s5, 9.90, 0.92, 2.98, 1.15, "389 班 · 1162 万条", "真实 GPS / AFC 资料校准", "5 工作日 252 车 GPS + 29.17 万 AFC\n全线约 50 辆在线活跃公交车", C_GREEN, val_size=18.5)

# Left: Real SUMO corridor map fig2-1.png
add_picture_fit(s5, FIG_DIR / "fig2-1.png", 0.45, 2.22, 8.15, 4.70, border=True,
                caption="图 2-1  长沙市中心城区 6 条双向骨干公交共线走廊 SUMO 路网拓扑与 H1–H4 换乘枢纽")

# Right: Compact table of the 6 lines (Table 2-3 distilled, full bidirectional values)
add_textbox(s5, 8.78, 2.22, 4.10, 0.30, "长沙 6 线核心运营特征（表 2-3，上/下行）", font_size=12.0, bold=True, color=C_NAVY)
add_styled_table(
    s5, 8.78, 2.55, 4.10, 2.95,
    headers=["线路", "里程(km)", "站数", "信号灯", "班次"],
    rows=[
        ["7 路", "12.0/12.0", "26/25", "17/17", "102"],
        ["102 路", "21.8/19.9", "40/38", "30/26", "66"],
        ["122 路", "15.1/15.0", "35/36", "26/26", "65"],
        ["311 路", "21.8/21.8", "42/43", "36/36", "54"],
        ["406 路", "16.1/15.9", "39/40", "30/29", "56"],
        ["705 路", "20.0/19.9", "47/48", "35/34", "46"],
    ],
    col_widths=[0.74, 1.04, 0.80, 0.82, 0.70],
    font_size=9.8
)
add_card(s5, 8.78, 5.64, 4.10, 1.28, "为什么选这套共线走廊极具挑战？",
         body_text="既有 7 路高频短线（平均间隔 6 min），又有 102/311/705 等 20 km 跨区长线（30+ 个红绿灯），多线共享站台与换乘衔接，远比简化单线更贴近实际！",
         accent=C_TEAL, bg=C_TEAL_BG, title_size=11.8, body_size=10.8)
set_notes(s5, "【长沙6线底座｜1.5分钟】为了避免仅在理想单线上验证，全文依托长沙市中心城区 6 条真实骨干公交共线走廊——涵盖 7、102、122、311、406、705 路共 12 个方向、353 个停靠站、75 个共用站和 246 个实测信号交叉口。右表能看出，既有高频短线 7 路，也有 21.8 公里、途经 30 多个红绿灯的 102 路和 311 路，还有 H1 到 H4 四个多线换乘枢纽，非常贴近真实复杂公交线网。")


# =============================================================================
# SLIDE 6: OVERALL RESEARCH FRAMEWORK & TECHNICAL ROADMAP
# =============================================================================
s6 = new_content_slide(0, "总体技术路线：四项递进研究与论文整体架构", "6 / 32")

# Left: Real fig1-1.png (ar=0.90)
add_picture_fit(s6, FIG_DIR / "fig1-1.png", 0.45, 0.92, 5.65, 6.00, border=True,
                caption="图 1-1  按目标信息条件与利用方式递进的论文技术路线图")

# Right: 4 crisp stacked cards walking through the story
steps_info = [
    ("第 3 章 · 平稳随机稳健控制（RE-SAC）", C_TEAL, C_TEAL_BG,
     "核心问题：无目标域数据、平稳随机扰动下的主力/支援车样本失衡与动作价值过估计。\n解决思路：四元类别嵌入车队共享 ＋ 双重不确定性正则；同时界定发车时刻表与驻站双尺度权衡。"),
    ("第 4 章 · 非平稳突变自适应（BAPR / CS-BAPR）", C_AMBER, C_AMBER_BG,
     "核心问题：无目标域数据，面对早晚高峰切换、3×/5× 突发大客流脉冲导致策略外推失稳。\n解决思路：通用理论原型（BOCD 变点调制＋12 向 SINDy 符号先验）→ 6 线 8/32 双窗口双分支工程落地。"),
    ("第 5 章 · 跨保真离线混合训练（公交 H2O+）", C_NAVY, C_BG_CARD,
     "核心问题：已有 328 万条固定目标历史日志、严禁新增目标域试错、双平台存在微观动力学差异。\n解决思路：十项指标量化保真鸿沟 → 并发车组编码 ＋ IQL 离线预训练 ＋ 双判别器加权混合，探明 ≤20% 边界。"),
    ("第 6 章 · 抗重度失配世界模型（MC-WM）", C_GREEN, C_GREEN_BG,
     "核心问题：严守零新增试错，但简易仿真四轴参数持续偏离高达 50%–75%，无模型混合回放退化。\n解决思路：六分支混合事件世界模型 ＋ 独立校准集残差/直接双族路由 ＋ 有效时域归一化置信度递推。"),
]
sy = 0.92
for title, col, bg, text in steps_info:
    add_card(s6, 6.32, sy, 6.56, 1.38, title, body_text=text, accent=col, bg=bg, title_size=13.0, body_size=11.3)
    sy += 1.54
set_notes(s6, "【总体技术路线｜1.5分钟】图 1-1 是整篇论文的技术路线全景。四章工作沿实际落地路径层层递进：第 3 章解决平稳随机运行下的车队稳定控制；第 4 章解决突发客流与路况突变下的自适应控制；第 5 章引入历史离线运营日志，在零新增目标域试错下跨越简易仿真与 SUMO 的保真度鸿沟；第 6 章进一步解决源域仿真严重失准 50%–75% 时的世界模型修正与稳健控制。")


# =============================================================================
# SLIDE 7: UNIFIED EVALUATION METRICS & DUAL-PLATFORM VERIFICATION
# =============================================================================
s7 = new_content_slide(0, "统一交通评价体系与双平台安全验证范式", "7 / 32")

# Top hero formula card: 2W + R
add_rect(s7, 0.45, 0.92, 12.433, 1.48, fill=C_NAVY, rounded=True)
add_textbox(s7, 0.70, 1.00, 4.30, 0.34, "全书统一核心交通优化目标", font_size=13.0, bold=True, color=C_GOLD_LINE)
add_textbox(s7, 0.70, 1.38, 7.75, 0.85,
            "人均广义时间成本 = 2 × 平均候车时间 (W) + 1 × 平均乘车时间 (R)",
            font_size=17.2, bold=True, color=C_WHITE, valign=MSO_ANCHOR.MIDDLE)
add_rect(s7, 8.55, 1.08, 0.03, 1.12, fill=C_GOLD_LINE)
add_textbox(s7, 8.78, 1.04, 3.88, 1.24,
            "交通行为经济学直觉：\n• 站台干等 1 分钟的焦虑痛感 ≈ 车上坐车 2 分钟\n• 兼顾直达与换乘，计入未完成截断计时防作弊\n• 辅助监测：串车率、满载次数、完行率、周转时长",
            font_size=11.2, color=RGBColor(0xE2, 0xE8, 0xF0), line_spacing=1.28)

# Bottom comparison table: Simple Sim (Source) vs SUMO (Target Proxy)
add_textbox(s7, 0.45, 2.55, 12.433, 0.32, "为什么构建“简易仿真（源域）→ SUMO 微观仿真（目标代理）”双平台验证闭环？（表 2-6）",
            font_size=13.0, bold=True, color=C_NAVY)
add_styled_table(
    s7, 0.45, 2.92, 12.433, 3.20,
    headers=["交通建模环节", "事件驱动简易仿真（源域 · 训练平台）", "高保真微观 SUMO（目标域 · 现实代理）", "跨平台差异对控制的影响"],
    rows=[
        ["道路车辆行驶", "按站间统计速度/分布跳步推进，运行极快", "2,260 条有向边逐秒模拟加减速、跟驰与换道", "相同驻站动作对应不同下一站到达分布"],
        ["社会车流干扰", "不显式生成社会车，仅用随机延误项近似", "按 217 小区 OD 生成海量社会车混行排队", "长尾拥堵相关性与车道抢行难以简单拟合"],
        ["交叉口信号灯", "简化路口随机延误模型", "246 个路口按实测配时逐相位红绿灯放行", "微调离站 5 s 可能刚好错过或赶上一个绿灯"],
        ["上下客与驻站", "附加驻站期间新到客上车不延长倒计时", "微观停靠按 max(1.5下, 2.5上)+4s 及持续上客", "同样扣车秒数导致不同离站载客与队列"],
        ["跨线换乘衔接", "按发车与到站事件计算换乘等待", "389 班次与四大枢纽 H1–H4 真实微观耦合", "单线局部调匀未必降低全网换乘总成本"],
    ],
    col_widths=[1.85, 3.45, 3.85, 3.283],
    font_size=10.8
)

# Bottom honesty strip
add_rect(s7, 0.45, 6.26, 12.433, 0.68, fill=C_AMBER_BG, line=C_AMBER, line_pt=1.0, rounded=True)
add_textbox(s7, 0.65, 6.32, 12.0, 0.56,
            "严守统一物理口径与边界界定：第 5–6 章所有学习方法共用同一套物理执行映射 F，严格零新增目标域在线交互；同时全文明确界定 SUMO 是高保真检验代理而非实车闭环。",
            font_size=11.5, bold=True, color=RGBColor(0x92, 0x40, 0x0E), valign=MSO_ANCHOR.MIDDLE)
set_notes(s7, "【评价体系与双平台｜1.2分钟】这一页交代全文统一的评价指标与双平台验证方案。核心指标是人均广义时间成本 = 2×候车时间 + 1×乘车时间，符合乘客等车焦虑感高于乘车时间的行为规律。验证采用双平台：高速简易仿真用于源域训练，还原 2,260 条道路、246 个实测信号灯和混行社会车的 SUMO 作为目标域现实代理。第 5–6 章所有方法共用同一套物理执行映射 F，保证对比公平。")


# =============================================================================
# SLIDE 8: CH3 OPENER — PROBLEM STATEMENT (平稳随机)
# =============================================================================
s8 = new_content_slide(1, "研究一（第 3 章）：平稳随机运行下，常规强化学习为何易过度驻站？", "8 / 32")
add_staircase_sidebar(s8, active_stage=1)

# Top-right: 3 traffic pain points in stationary random operation
add_card(s8, 3.72, 0.96, 9.16, 2.48, "即便在日常平稳运营中，常规强化学习也面临三类实际问题",
         items=[
             ("车队样本极度不均：", "双向排班中，全天运行的主力车样本充足，高峰加密支援车样本稀少；独立训练学不充分，简单合并又难以区分不同车辆、站点与时段。", C_NAVY),
             ("随机扰动诱发价值高估：", "红绿灯与乘客到达随机波动大，常规 SAC/DQN 易把偶然高回报当成常态，导致策略偏向激进驻站、控制不稳定。", C_CRIMSON),
             ("奖励函数目标偏置：", "传统指数型车距奖励尺度敏感，易为了追求车头时距绝对均匀而过度驻站，反而拖慢车内乘客。", C_AMBER),
         ],
         accent=C_TEAL, bg=C_BG_CARD, title_size=13.5, body_size=12.0)

# Bottom-right: Real fig3-2.png (event-driven bus holding loop)
add_picture_fit(s8, FIG_DIR / "fig3-2.png", 3.72, 3.55, 5.88, 3.35, border=True,
                caption="图 3-1  事件触发的半马尔可夫公交驻站控制闭环")

# Bottom-far-right: Chapter 3 objective card
add_card(s8, 9.74, 3.55, 3.14, 3.35, "第 3 章核心任务与设定",
         items=[
             ("信息条件：", "训练阶段完全不使用目标域数据，仅在源域简易仿真训练。", C_NAVY),
             ("事件触发：", "并非每秒瞎算，而是在车辆进站完成必要上下客那一刻触发决策（半马尔可夫过程）。", C_TEAL),
             ("验证尺度：", "从双向单线路起步，扩展到长沙 6 线 12 方向共线走廊，并加做发车时刻表×驻站双尺度权衡复评。", C_GREEN),
         ],
         accent=C_NAVY, bg=C_TEAL_BG, title_size=12.6, body_size=10.8)
set_notes(s8, "【第3章引入｜1.3分钟】先汇报研究一（第 3 章）。在没有突发事故、路况平稳的日常运营下，直接套用主流强化学习 SAC 为什么效果不够理想？主要存在三个现实问题：第一，全天主力车与高峰支援车的样本量差异悬殊；第二，红绿灯与随机上下客噪声大，常规算法容易过估计动作价值、导致过度驻站；第三，传统指数奖励偏重车距整齐而忽视车内乘客时间。因此我们先建立进站事件触发模型，重点解决平稳运行下的稳健控制。")


# =============================================================================
# SLIDE 9: CH3 METHOD INTUITION — RE-SAC
# =============================================================================
s9 = new_content_slide(1, "第 3 章思路（RE-SAC）：区分车/站/时段的车队共享 ＋ 两类风险分离控制", "9 / 32")

# Top: High-res fig3-4.png (RE-SAC architecture, ar=1.45)
add_picture_fit(s9, FIG_DIR / "fig3-4.png", 0.45, 0.90, 7.65, 5.98, border=True,
                caption="图 3-3  RE-SAC 四元类别嵌入共享策略与双重不确定性集成价值学习架构")

# Right side: 3 plain-language traffic intuition cards
add_card(s9, 8.30, 0.90, 4.58, 1.85, "思路 ①：带类别区分的全车队经验共享",
         body_text="用低维可学习嵌入表示【车辆、站点、方向、时段】四类特征，全车队共享同一套策略网络。既让高峰支援车直接复用主力车学到的驻站规律，又保留不同线路、站点和高峰时段的个性差异（较独热编码降成本 1.41%–5.51%）。",
         accent=C_TEAL, bg=C_TEAL_BG, title_size=12.8, body_size=11.3)

add_card(s9, 8.30, 2.92, 4.58, 1.92, "思路 ②：把随机波动与样本稀疏分开处理",
         body_text="• 固有随机波动（红灯/上下客波动）：用目标价值网络权重范数正则，平滑网络对随机噪声的过度敏感。\n• 认知不确定性（冷门站点/少见延迟）：由集成评价网络共同估计，分歧较大时按置信下界（LCB）审慎决策，避免盲目过度驻站。",
         accent=C_NAVY, bg=C_BG_CARD, title_size=12.8, body_size=11.2)

add_card(s9, 8.30, 5.00, 4.58, 1.88, "思路 ③：计划间隔导向奖励 ＋ 理论收敛支撑",
         body_text="放弃易失衡的纯指数奖励，改用计划车头时距对称对齐奖励；同时从理论上证明了冻结惩罚算子的压缩映射唯一不动点与误差正交分解——即便价值存在整体平移偏差，也不影响最优驻站动作排序。",
         accent=C_GREEN, bg=C_GREEN_BG, title_size=12.8, body_size=11.3)
set_notes(s9, "【第3章方法思路｜1.3分钟】RE-SAC 的核心思路可以概括为三点：第一，将车辆、站点、方向、时段编成低维可学习嵌入，让全车队共享一套策略网络，同时保留不同班次、站点和时段的差异，使高峰支援车能复用主力车经验；第二，把环境固有随机波动与样本稀疏带来的认知不确定性分开处理——前者用目标网络权重正则平滑波动，后者用集成评价网络取置信下界（LCB）审慎决策，避免过度驻站；第三，采用对称计划间隔奖励并给出了收敛与误差分解理论证明。")


# =============================================================================
# SLIDE 10: CH3 RESULTS — SINGLE LINE & CHANGSHA 6-LINE CORRIDOR
# =============================================================================
s10 = new_content_slide(1, "第 3 章成效：长沙 6 线串车率由 6.65% 压至 0.61%，全面优于主流基线", "10 / 32")

# Top 4 KPI strip
add_kpi_card(s10, 0.45, 0.90, 2.96, 1.18, "6.65% → 0.61%", "长沙 6 线串车率骤降 90.8%", "无驻站 6.65% → RE-SAC 0.61%\n基本消除常态串车现象", C_GREEN, C_GREEN_BG)
add_kpi_card(s10, 3.60, 0.90, 2.96, 1.18, "-5.6 s / -7.5 s", "较源域 SAC 稳定净省", "双向单线降 5.6 s (1193.7 s)\n长沙 6 线降 7.5 s (2686.5 s)", C_NAVY)
add_kpi_card(s10, 6.75, 0.90, 2.96, 1.18, "-4.1 ~ -12.8 s", "优于确定性参考规则 a=u*", "基准净降 4.1 s，3×脉冲净降 12.8 s\n同时跑赢 PPO/TD3/REDQ/TQC", C_TEAL)
add_kpi_card(s10, 9.90, 0.90, 2.98, 1.18, "-1.41% ~ -5.51%", "可学习嵌入消融增益", "较传统独热编码显著提效\n车头时距不均衡度降 32.8%–37.7%", C_AMBER)

# Middle: Real fig3-8.png
add_picture_fit(s10, FIG_DIR / "fig3-8.png", 0.45, 2.16, 12.433, 3.22, border=True,
                caption="图 3-7  长沙 6 条双向骨干公交走廊 RE-SAC 与主流深度强化学习基线训练收敛曲线及多工况测试对比（5 随机种子）")

# Bottom takeaway table (distilled key comparison in Changsha 6 lines)
add_styled_table(
    s10, 0.45, 5.46, 12.433, 1.48,
    headers=["长沙 6 线简易仿真对比方法（开放登车统一口径）", "基准广义成本 (s)", "基准平均候车 (s)", "计划时距偏差 (s)", "基准串车率 (%)", "3× 突发脉冲成本 (s)"],
    rows=[
        ["无附加驻站基线 / 单向车头时距规则", "2702.7 / 2743.3", "659.1 / 616.1", "116.6 / 53.8", "6.65 / 0.19", "4253.4 / 4190.1"],
        ["启发式参考规则 (a=u*) / 源域 SAC", "2690.6 / 2694.0", "634.8 / 639.8", "72.6 / 75.9", "0.61 / 0.54", "4175.0 / 4197.0"],
        ["本文第 3 章方法（RE-SAC 完整配置）", "2686.5 ± 2.6", "633.9 ± 1.2", "73.5 ± 0.2", "0.61 ± 0.02", "4162.2 ± 5.4"],
    ],
    col_widths=[3.65, 1.85, 1.75, 1.75, 1.65, 1.783],
    hero_row_idx=2,
    font_size=10.8
)
set_notes(s10, "【第3章成效｜1.4分钟】来看长沙 6 线简易仿真上的运行效果：无驻站时串车率达 6.65%，传统单向车距规则虽然压低了串车，却因过度驻站把广义总成本反推高到 2743.3 秒；而 RE-SAC 兼顾候车与车内乘车总成本，在将串车率压降至 0.61% 的同时，把基准广义成本降至全场最低的 2686.5 秒，优于 SAC、PPO、TD3、REDQ、TQC 及启发式参考规则，且五次重复训练方差最小。")


# =============================================================================
# SLIDE 11: CH3 MAREY DIAGRAM & BRIDGE TO CH4
# =============================================================================
s11 = new_content_slide(1, "第 3 章微观时空证据与工程发现：时空图直观消串车，但引出新挑战", "11 / 32")

# Top: Panoramic Marey diagram fig3-9.png (ar=2.97)
add_picture_fit(s11, FIG_DIR / "fig3-9.png", 0.45, 0.92, 12.433, 3.65, border=True,
                caption="图 3-8  长沙 102 路平稳运行下无附加驻站、源域 SAC 与 RE-SAC 车辆时空轨迹（Marey 图）对比")

# Bottom 3 insight cards: Traffic physics + Bi-level trade-off + Cliffhanger to Ch4
add_card(s11, 0.45, 4.74, 4.00, 2.18, "时空轨迹物理洞察",
         body_text="从 102 路 Marey 图可清晰看到：无控制时中下游出现多组轨迹相交黏连（两车贴尾串车）；RE-SAC 在关键中间站适度微调后，全线车头时距舒展均匀，明显缓解前车满载、后车空跑。",
         accent=C_TEAL, bg=C_TEAL_BG, title_size=12.8, body_size=11.3)

add_card(s11, 4.66, 4.74, 4.00, 2.18, "规划×执行双尺度权衡发现",
         body_text="结合 22 站双峰单线双尺度复评（262 班次 TransitDuet 对照）：联合优化发车间隔与驻站可将平均候车压至 3.30 min，但同步伴随车头时距 CV 权衡——厘清了排班与驻站的协作边界。",
         accent=C_NAVY, bg=C_BG_CARD, title_size=12.8, body_size=11.3)

add_card(s11, 8.88, 4.74, 4.00, 2.18, "暴露的新瓶颈 ⇒ 引出第 4 章",
         body_text="RE-SAC 假定环境统计规律平稳！一旦遭遇突发大客流激增（3×/5× 脉冲）、早晚高峰骤变，静态策略来不及反应，分布外（OOD）动作容易失稳；且跨到 SUMO 极度依赖接口标定。",
         accent=C_AMBER, bg=C_AMBER_BG, title_size=12.8, body_size=11.4)
set_notes(s11, "【第3章时空图与过渡｜1.3分钟】看长沙 102 路时空轨迹图（Marey 图）：左图无驻站时车辆轨迹多次贴近交叉，说明沿线反复串车；右图经 RE-SAC 微调后，全线车头时距分布明显更均匀。此外在 22 站双峰单线双尺度复评中，也厘清了发车排班与在途驻站的候车—时距权衡边界。但第 3 章假设路况统计规律平稳；面对暴雨、大型活动散场等突发客流冲击，静态策略就会失效，由此自然进入研究二（第 4 章）。")


# =============================================================================
# SLIDE 12: CH4 OPENER — NON-STATIONARY SHOCKS
# =============================================================================
s12 = new_content_slide(2, "研究二（第 4 章）：客流骤增与路况突变下，静态策略为何失效？", "12 / 32")
add_staircase_sidebar(s12, active_stage=2)

add_card(s12, 3.72, 0.96, 9.16, 2.52, "真实城市公交常见的非平稳冲击（构造七类典型压力工况）",
         items=[
             ("静态重度过载（2.0× / 3.0×）：", "持续高密度早晚高峰，站台客流翻倍甚至三倍，车厢频繁满载。", C_NAVY),
             ("突发尖峰脉冲（单次 3× / 重复 3× 方波 / 短时 5× 极端脉冲）：", "大型活动散场、暴雨突降或地铁故障接驳，短时间内站台客流急剧积压。", C_CRIMSON),
             ("持续渐变漂移（渐变 2× 漂移）：", "平峰向高峰过渡阶段，客流需求与路段拥堵持续单向攀升。", C_AMBER),
         ],
         accent=C_AMBER, bg=C_AMBER_BG, title_size=13.5, body_size=12.0)

add_card(s12, 3.72, 3.68, 4.46, 3.20, "常规黑箱强化学习为何难以应对非平稳突变？",
         items=[
             ("模式变化感知滞后：", "策略仍沿用平峰期参数与保守程度，面对客流骤增调整迟钝。", C_CRIMSON),
             ("分布外（OOD）外推失稳：", "当站台候车人数升至训练期未见过的高位时，纯神经网络输出易饱和发散，甚至出现 60 秒过度驻站加剧滞留。", C_CRIMSON),
             ("现场难以重新训练：", "等积累足够新样本重新训练模型，早高峰或突发散场冲击早已结束。", C_SLATE),
         ],
         accent=C_CRIMSON, bg=C_CRIM_BG, title_size=12.6, body_size=11.3)

add_card(s12, 8.42, 3.68, 4.46, 3.20, "第 4 章解决目标：检测快、外推稳、能落地",
         items=[
             ("在线快速检测突变：", "无需事后重训，根据最新到站候车与回报偏离实时识别运行状态切换。", C_NAVY),
             ("物理代价规律约束：", "结合可解释的短期物理代价关系，防止策略在陌生高负荷区无约束发散。", C_TEAL),
             ("兼顾理论与规模化：", "构建“通用理论原型（BAPR/CS-BAPR）→ 长沙 6 线轻量双分支工程实现”两层递进体系。", C_GREEN),
         ],
         accent=C_GREEN, bg=C_GREEN_BG, title_size=12.6, body_size=11.3)
set_notes(s12, "【第4章引入｜1.2分钟】下面汇报研究二（第 4 章）：非平稳客流与路况突变。现实中遇到暴雨、赛事散场或早高峰骤增，站台客流可能短时暴涨 3 倍甚至 5 倍。常规强化学习遇到这种训练期未见过的高负荷状态，一方面察觉滞后、仍沿用平峰节奏，另一方面在分布外容易输出发散甚至过度驻站加剧滞留。第 4 章重点解决在线快速识别突变与约束极端外推失稳。")


# =============================================================================
# SLIDE 13: CH4 METHOD INTUITION — CS-BAPR TWO-TIER ARCHITECTURE
# =============================================================================
s13 = new_content_slide(2, "第 4 章思路（CS-BAPR）：在线突变检测 ＋ 短期物理代价约束两层体系", "13 / 32")

# Left: High-res fig4-2.png (CS-BAPR architecture, ar=1.41)
add_picture_fit(s13, FIG_DIR / "fig4-2.png", 0.45, 0.90, 7.65, 5.98, border=True,
                caption="图 4-1  CS-BAPR 变点保守调制、SINDy 条件符号先验与长沙 6 线双分支工程架构")

# Right: 3 plain-language mechanism cards
add_card(s13, 8.30, 0.90, 4.58, 1.88, "模块 ①：在线变点检测（BOCD）动态调稳",
         body_text="实时追踪近期运行回报偏差与模型分歧变化：路况平稳时游程长、正常精细调节；一旦检测到结构性突变，立即降低过时历史经验权重、动态提高策略保守程度，避免沿用旧模式失调。",
         accent=C_AMBER, bg=C_AMBER_BG, title_size=12.4, body_size=11.3)

add_card(s13, 8.30, 2.94, 4.58, 1.92, "模块 ②：12 方向 SINDy 短期物理代价约束",
         body_text="从长沙 6 线 12 个方向数据中稀疏辨识可解释的短期代价多项式（验证 R² 达 0.753–0.915，反映车速、前向时距偏差与驻站时长的物理关系），结合归零差分锚定策略方向，从理论上限制陌生高负荷区的外推误差。",
         accent=C_NAVY, bg=C_BG_CARD, title_size=12.4, body_size=11.2)

add_card(s13, 8.30, 5.02, 4.58, 1.86, "模块 ③：长沙 6 线工程落地——8/32 双窗口双分支",
         body_text="面向复杂 6 线高负荷主实验，将上述机理轻量化落地：用 8 步短窗与 32 步长窗实时追踪站台候车偏离度，在“常规精细控车分支”与“大客流抗冲击分支”间平滑切换，兼顾精度与实时性。",
         accent=C_GREEN, bg=C_GREEN_BG, title_size=12.2, body_size=11.3)
set_notes(s13, "【第4章方法思路｜1.5分钟】第 4 章 CS-BAPR 采用“理论原型—工程落地”两层架构，核心有三点：第一，用贝叶斯在线变点检测（BOCD）实时监测回报与模型分歧变化，一旦察觉客流或路况突变，立即降低旧经验权重并调高策略保守度；第二，对长沙 12 个线路方向分别用 SINDy 辨识出简洁可解释的短期物理代价关系，配合归零差分输出，从理论上约束陌生高负荷下的外推误差；第三，面向长沙 6 线高负荷主实验，落地为 8/32 双窗口候车追踪＋常规/冲击双分支轻量切换。")


# =============================================================================
# SLIDE 14: CH4 RESULTS — 7-REGIME SWEEP
# =============================================================================
s14 = new_content_slide(2, "第 4 章成效：七类平稳及冲击工况成本均最低，5× 脉冲净省 55.6 s", "14 / 32")

# Top: Real fig4-4.png
add_picture_fit(s14, FIG_DIR / "fig4-4.png", 0.45, 0.88, 12.433, 3.24, border=True,
                caption="图 4-3  长沙多线路七类平稳及非平稳冲击工况下 CS-BAPR 与上下文适应/集成 RL 基线性能对比（5 种子）")

# Bottom: Compact 7-regime flagship table (Table 4-2 distilled)
add_textbox(s14, 0.45, 4.18, 12.433, 0.28, "表 4-2 精华：长沙 6 线简易仿真七类工况人均广义时间成本对比（单位：s；5 种子均值，显著优于 RE-SAC/UP-OSI/RMA，p < 0.045）",
            font_size=11.5, bold=True, color=C_NAVY)

add_styled_table(
    s14, 0.45, 4.48, 12.433, 2.44,
    headers=["控制方法", "基准 1.0×", "静态 2.0×", "静态 3.0×", "单次 3× 脉冲", "重复 3× 冲击", "渐变 2× 漂移", "短时 5× 脉冲"],
    rows=[
        ["无附加驻站基线", "2702.7", "5996.7", "8960.2", "4253.4", "5574.5", "5779.9", "4488.7"],
        ["启发式参考规则 (a=u*)", "2690.6", "5940.7", "8894.2", "4175.0", "5501.9", "5719.8", "4429.3"],
        ["RE-SAC（第 3 章）", "2686.5", "5933.8", "8896.5", "4162.2", "5498.3", "5724.8", "4433.7"],
        ["上下文适应 UP-OSI / RMA", "2688.1/2685.9", "5931.1/5929.7", "8901.6/8893.4", "4170.4/4166.6", "5499.4/5494.6", "5725.4/5720.0", "4431.7/4440.8"],
        ["BAPR（无符号先验）", "2685.5", "5918.9", "8880.8", "4141.6", "5483.8", "5715.6", "4384.8"],
        ["CS-BAPR（本文第 4 章）", "2685.3", "5915.3", "8873.3", "4134.3", "5480.1", "5710.9", "4373.7"],
    ],
    col_widths=[2.65, 1.32, 1.38, 1.38, 1.42, 1.42, 1.42, 1.443],
    hero_row_idx=5,
    font_size=10.3
)
set_notes(s14, "【第4章七类工况成效｜1.4分钟】看表 4-2 与图 4-3：涵盖常规 1 倍、静态 2 倍和 3 倍过载、单次和重复 3 倍脉冲、渐变 2 倍漂移及短时 5 倍脉冲，CS-BAPR 在全部七类工况中均取得最低的人均广义时间成本，且客流冲击越剧烈优势越显著——较参考规则净降 5.3 到 55.6 秒，较 RE-SAC 最多净降 60.0 秒，并显著优于 UP-OSI 与 RMA。")


# =============================================================================
# SLIDE 15: CH4 MICROSCOPIC EVIDENCE & HONEST CAPACITY BOUNDARY -> CH5
# =============================================================================
s15 = new_content_slide(2, "第 4 章微观防串车与诚实边界：3× 脉冲零串车，5× 脉冲看清纯驻站极限", "15 / 32")

# Left: Real fig4-5.png (ar=1.55)
add_picture_fit(s15, FIG_DIR / "fig4-5.png", 0.45, 0.90, 7.75, 5.00, border=True,
                caption="图 4-4  长沙 102 路 3× 突发客流脉冲窗口内各控制策略车辆时空轨迹对比（CS-BAPR 实现冲击窗零串车）")

# Right: 3 stacked cards (Micro win, Honest capacity boundary, Cliffhanger to Ch5)
add_card(s15, 8.40, 0.90, 4.48, 1.65, "微观交通亮点：3× 冲击窗 102 路零串车",
         body_text="在 3 倍客流突袭 102 路时，常规策略被冲散出现多起串车黏连；CS-BAPR 迅速感知候车激增并动态重排车距，在冲击窗口内直接将 102 路串车清零！",
         accent=C_GREEN, bg=C_GREEN_BG, title_size=12.5, body_size=11.3)

add_card(s15, 8.40, 2.72, 4.48, 1.98, "交通工程诚实边界：5× 极端脉冲的运力天花板",
         body_text="在 5 倍极端需求脉冲受控实验中，所有固定班次驻站方案在 300 min 观测窗内均无法独自清空全部滞留（末窗口仍余约 3.5 万人滞留）——这恰恰印证了交通基本规律：超过物理运力上限时，必须联合加密发车/区间车！",
         accent=C_AMBER, bg=C_AMBER_BG, title_size=12.5, body_size=11.1)

add_card(s15, 8.40, 4.86, 4.48, 2.04, "暴露的跨域硬伤 ⇒ 自然引出第 5 章",
         body_text="在 SUMO 探索性部署中，CS-BAPR 虽优于其他纯源域方法（常规 2629.7 s），但纯靠源域训练仍严重依赖繁琐的外部接口标定。\n下一问：既然不能实车试错，能不能直接用公交公司现成的历史离线日志来跨平台？",
         accent=C_NAVY, bg=C_TEAL_BG, title_size=12.5, body_size=11.1)

# Bottom strip under fig4-5
add_rect(s15, 0.45, 6.02, 7.75, 0.88, fill=C_BG_CARD, line=C_BORDER, line_pt=0.8, rounded=True)
add_textbox(s15, 0.62, 6.08, 7.45, 0.76,
            "诊断响应验证（图 4-5）：客流脉冲触发后，8/32 双窗口候车偏离度与保守调制代理信号在数分钟内同步抬升，冲击退去后平稳回落，证实控制器能够及时识别运行状态变化。",
            font_size=11.2, color=C_INK, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.25)
set_notes(s15, "【第4章微观证据与诚实边界｜1.4分钟】左边这张 102 路 3 倍突发脉冲时空图非常有说服力——冲击一到，其他方法轨迹扭曲粘连，CS-BAPR 硬是把 102 路冲击窗的串车给清零了！同时我们做科研讲实话：当客流暴涨到 5 倍超出公交物理运力上限时，光靠驻站不加车是不可能清空滞留的，我们把这条运力天花板也量得清清楚楚。更重要的是，前两章都不碰目标域数据，搬到 SUMO 里非常挑接口——既然公交公司每天攒了海量历史日志，第 5 章我们就把这些“沉睡的数据”用起来！")


# =============================================================================
# SLIDE 16: CH5 OPENER — OFFLINE LOGS + ZERO TARGET TRIAL-AND-ERROR
# =============================================================================
s16 = new_content_slide(3, "研究三（第 5 章）：实车不能在线试错，如何用好现成的历史运营日志？", "16 / 32")
add_staircase_sidebar(s16, active_stage=3)

# Top-right: Real fig5-2.png (data division schematic, ar=1.85)
add_picture_fit(s16, FIG_DIR / "fig5-2.png", 3.72, 0.94, 9.16, 3.62, border=True,
                caption="图 5-1  本文跨保真实验（简易仿真＋SUMO 历史日志）与真实运营应用的数据安全分工")

# Bottom-right: 3 paradigm comparison cards
add_card(s16, 3.72, 4.72, 2.92, 2.16, "纯离线学习（如 BC/CQL/IQL）",
         body_text="仅用 328 万条历史日志：\n✓ 绝对安全、零在线试错\n✗ 历史策略未尝试过的动作不敢探索，上限受限于 2705.3 s。",
         accent=C_SLATE, bg=C_BG_CARD, title_size=12.0, body_size=11.0)

add_card(s16, 6.84, 4.72, 2.92, 2.16, "纯源域仿真（如源域 SAC）",
         body_text="仅在简易仿真里训练：\n✓ 探索充分、试错零风险\n✗ 缺乏真实微观信号与混行规律，迁移至 SUMO 表现偏弱（2665.2 s）。",
         accent=C_CRIMSON, bg=C_CRIM_BG, title_size=12.0, body_size=10.8)

add_card(s16, 9.96, 4.72, 2.92, 2.16, "第 5 章思路：跨保真混合训练",
         body_text="固定历史日志 ＋ 简易仿真：\n✓ 严守零新增目标域试错\n✓ 兼顾真实历史数据约束与源域低成本策略探索。",
         accent=C_NAVY, bg=C_TEAL_BG, title_size=12.0, body_size=11.0)
set_notes(s16, "【第5章引入｜1.3分钟】接下来进入研究三（第 5 章），是从纯源域仿真迈向跨保真迁移的关键一步。现实中公交企业虽不允许在线试错，但长期积累了大量历史运营日志（对应本文 240 个 SUMO 历史回合、328 万条固定离线转移）。纯离线学习偏保守、上限受限，纯简易仿真又难以适应真实微观路网；第 5 章的目标正是在严格零新增目标域试错下，将两者有机结合。")


# =============================================================================
# SLIDE 17: CH5 QUANTIFYING THE SIM-TO-REAL GAP (10 INDICATORS)
# =============================================================================
s17 = new_content_slide(3, "先摸清“仿真到现实”到底差多远：十项微观—宏观保真度定量刻画", "17 / 32")

# Right: Real fig5-9.png (ar=1.47)
add_picture_fit(s17, FIG_DIR / "fig5-9.png", 5.55, 0.92, 7.33, 5.96, border=True,
                caption="图 5-7  简易仿真与 SUMO 间十项微观分布距离、驻站干预偏置及跨域鸿沟全景")

# Left: Top 4 shock KPIs + summary table of key gap indicators (strictly aligned with Table 5-3: SUMO vs Simple Sim)
add_kpi_card(s17, 0.45, 0.92, 2.38, 1.15, "+19.89%", "基础停站时间偏差", "SUMO 6.40s vs 简易 7.67s\nD_KS = 0.213（简易偏高）", C_CRIMSON, C_CRIM_BG)
add_kpi_card(s17, 2.98, 0.92, 2.38, 1.15, "16.41 s", "车头时距分布距离 W₁", "均值看似接近，但分布\n形态与尾部离散显著不同", C_AMBER, C_AMBER_BG)
add_kpi_card(s17, 0.45, 2.22, 2.38, 1.15, "1.11% vs 5.28%", "自然串车率差 +4.17 pp", "SUMO 1.11% vs 简易 5.28%\n简易仿真尾部串车明显高估", C_NAVY, C_BG_CARD)
add_kpi_card(s17, 2.98, 2.22, 2.38, 1.15, "+3.24% / -3.59%", "简易候车偏高 · 乘车偏低", "宏观成本差仅 +0.25% (1.0×)\n却掩盖了巨大的微观鸿沟！", C_TEAL, C_TEAL_BG)

add_card(s17, 0.45, 3.55, 4.91, 3.33, "深层洞察：为何“宏观均值吻合”仍会迁移失灵？",
         items=[
             ("微观失真被均值掩盖：", "1.0×无驻站宏观总成本仅差 +0.25%（SUMO 2380.0 vs 简易 2385.9 s），但简易仿真因缺 75 个共用站排队与信号截断细节，基础停站偏高 +19.89%、串车率高估至 5.28%！", C_CRIMSON),
             ("绿灯门槛与干预偏置：", "SUMO 多扣 5 s 可能跨过红灯相位，且驻站增强时简易仿真高估乘车延误惩罚，导致策略跨平台排名错位。", C_NAVY),
             ("方法启示：", "单靠宏观均值标定治标不治本，必须在学习过程中直接识别并校正两域的微观转移动力学差异！", C_GREEN),
         ],
         accent=C_NAVY, bg=C_BG_CARD, title_size=12.4, body_size=11.0)
set_notes(s17, "【十项保真度鸿沟｜1.3分钟】动手设计算法前先用表 5-3 十项微观到宏观指标把 Sim-to-Real 鸿沟量透：1.0×常规无驻站下，宏观总成本均值只差 +0.25%（SUMO 2380.0 vs 简易 2385.9 s），乍看标得很准；但一扒微观，简易仿真相对 SUMO 基础停站偏高 +19.89%（7.67 vs 6.40 s）、车头时距 W1 距离达 16.41 s、自然串车率高估至 5.28%（SUMO 仅 1.11%），且驻站增强时高估乘车惩罚，说明必须直接校正微观动力学差异。")


# =============================================================================
# SLIDE 18: CH5 METHOD INTUITION — BUS H2O+
# =============================================================================
s18 = new_content_slide(3, "第 5 章思路（公交 H2O+）：离线日志预训练 ＋ 双判别器相似度加权混合", "18 / 32")

# Left: High-res fig5-4.png (Bus H2O+ architecture, ar=1.41)
add_picture_fit(s18, FIG_DIR / "fig5-4.png", 0.45, 0.90, 7.65, 5.98, border=True,
                caption="图 5-3  公交 H2O+ 全网并发车组五分支编码、IQL 离线预训练与双判别器混合训练架构")

# Right: 3 plain-language mechanism cards
add_card(s18, 8.30, 0.90, 4.58, 1.88, "思路 ①：全网同刻“并发车组”协同决策",
         body_text="6 条线约 50 辆车同时运行，同一时刻常有多辆车一起进站。设计五分支掩码池化车组编码器＋门控混合策略头，把并发进站车组统一协同优化全网乘客广义时间成本（表 5-9 消融证实该结构贡献 51.0 s）。",
         accent=C_NAVY, bg=C_BG_CARD, title_size=12.6, body_size=11.2)

add_card(s18, 8.30, 2.94, 4.58, 1.88, "思路 ②：先用固定历史日志离线预训练初始化",
         body_text="先在 328 万条固定目标域离线日志上完成隐式 Q 学习（IQL）全量预训练，为策略网络和价值网络建立符合真实路网规律的稳妥初始参数。",
         accent=C_TEAL, bg=C_TEAL_BG, title_size=12.6, body_size=11.3)

add_card(s18, 8.30, 4.98, 4.58, 1.90, "思路 ③：双判别器相似度加权——贴近多学、失真降权",
         body_text="后续策略探索全部在低成本简易仿真中完成（目标域零新增试错）。用双判别器对比仿真转移与真实日志的相似程度，计算双侧截断权重：贴近现实规律的仿真样本充分复用，偏差过大的样本降权抑制。",
         accent=C_GREEN, bg=C_GREEN_BG, title_size=11.6, body_size=11.2)
set_notes(s18, "【第5章方法思路｜1.5分钟】公交 H2O+ 的思路很清晰，分三步：第一，针对多线并发进站，设计五分支掩码池化车组编码器与门控混合策略头，协同优化全网乘客广义时间成本（表 5-9 消融证实该结构贡献 51.0 s）；第二，先在 328 万条固定目标域离线日志上做 IQL 预训练，建立稳妥的初始策略与价值估计；第三，将新增探索全部放在简易仿真中（目标域零新增试错），用双判别器按与真实日志的相似度对仿真样本加权，贴近现实的样本充分复用，偏差过大的样本降权抑制。")


# =============================================================================
# SLIDE 19: CH5 MAIN RESULTS IN SUMO
# =============================================================================
s19 = new_content_slide(3, "第 5 章成效：零新增目标试错下，SUMO 全面超越纯离线、纯仿真与规则", "19 / 32")

# Top 4 KPIs
add_kpi_card(s19, 0.45, 0.90, 2.96, 1.15, "2626.1 s", "SUMO 人均广义成本新低", "较无驻站净省 204.1 s\n全部方法共用统一物理映射 F", C_GREEN, C_GREEN_BG)
add_kpi_card(s19, 3.60, 0.90, 2.96, 1.15, "-79.2 s", "显著超越纯离线 IQL", "p = 0.0164（5 种子统计显著）\n打破纯离线动作保守天花板", C_NAVY)
add_kpi_card(s19, 6.75, 0.90, 2.96, 1.15, "-39.1 s", "超越纯源域 SAC", "4/5 种子胜出，同时压低\n候车（782.6 s）与乘车时间", C_TEAL)
add_kpi_card(s19, 9.90, 0.90, 2.98, 1.15, "94.43% → 95.59%", "全网乘客出行完成率跃升", "较无驻站提升 +1.16 百分点\n兼顾效率与服务可达性", C_AMBER)

# Middle: Real fig5-10.png
add_picture_fit(s19, FIG_DIR / "fig5-10.png", 0.45, 2.12, 12.433, 3.08, border=True,
                caption="图 5-8  跨保真简易仿真交互收敛曲线及 SUMO 目标域全范式对比（10 未见场景 × 5 训练种子）")

# Bottom: Compact flagship comparison table (Table 5-6 distilled)
add_styled_table(
    s19, 0.45, 5.28, 12.433, 1.64,
    headers=["控制范式与代表方法（统一物理映射 F）", "人均广义成本 (s)", "平均候车 W (s)", "平均乘车 R (s)", "出行完成率 (%)", "目标域新增试错"],
    rows=[
        ["无附加驻站基线 / 单向车头时距规则", "2830.2 / 2654.4", "899.5 / 792.6", "1031.3 / 1069.2", "94.43 / 95.48", "0（基线/规则）"],
        ["纯离线学习：BC / CQL / IQL (70k)", "2699.9 / 2716.3 / 2705.3", "820.5 / 829.9 / 823.1", "1059.0 / 1056.4 / 1059.2", "95.17 / 95.07 / 95.14", "0（仅历史日志）"],
        ["纯源域 SAC / 比率加权对照 DARC-RW", "2665.2 / 2707.2", "800.7 / 826.8", "1063.8 / 1053.6", "95.43 / 95.13", "0（跨平台训练）"],
        ["公交 H2O+（本文第 5 章完整配置）", "2626.1 ± 43.9", "782.6 ± 22.5", "1060.9 ± 5.2", "95.59 ± 0.19", "0（零新增试错）"],
    ],
    col_widths=[3.65, 2.25, 1.80, 1.85, 1.50, 1.383],
    hero_row_idx=3,
    font_size=10.5
)
set_notes(s19, "【第5章SUMO主结果｜1.4分钟】在 10 个未见 SUMO 场景、5 个训练种子且共用统一物理执行映射 F 的评测中：严守零新增目标域试错，公交 H2O+ 将人均广义时间成本降至 2626.1 秒，较纯离线 IQL 显著净省 79.2 秒（p=0.0164），较纯源域 SAC 净省 39.1 秒，较单向车头时距规则净省 28.3 秒，同时将全网乘客出行完成率由 94.43% 提升至 95.59%。")


# =============================================================================
# SLIDE 20: CH5 BOUNDARY DISCOVERY -> BRIDGE TO CH6
# =============================================================================
s20 = new_content_slide(3, "主动探明边界：偏差 ≤20% 稳健，但 50%–75% 重度失配为何明显退化？", "20 / 32")

# Left: Real fig5-12.png (ar=1.71)
add_picture_fit(s20, FIG_DIR / "fig5-12.png", 0.45, 0.92, 8.20, 5.96, border=True,
                caption="图 5-9  客流 OD、站间旅行时间及四因素联合 1%–50% 偏差下公交 H2O+ 收益保持率对比")

# Right: Clear diagnostic + bridge to Ch6
add_card(s20, 8.85, 0.92, 4.03, 1.85, "稳健区间：中低偏差（1%–20%）表现可靠",
         body_text="在客流 OD、站间行驶时间及四因素联合 1%–20% 偏差范围内，公交 H2O+ 控制收益保持率维持在 90.7%–111.5%，且训练开销相对轻量，适合标定误差可控的常规场景。",
         accent=C_GREEN, bg=C_GREEN_BG, title_size=12.3, body_size=11.2)

add_card(s20, 8.85, 2.95, 4.03, 1.88, "适用边界：50%–75% 重度失配明显回落",
         body_text="当偏差增至 50% 时，单轴保持率降至 83.5%–87.4%（联合 95.6%）；延伸至第 6 章 75% 重度联合失配时，保持率骤降至 69.6%，成本升至 2686.9 s 且方差扩大。",
         accent=C_CRIMSON, bg=C_CRIM_BG, title_size=12.3, body_size=11.2)

add_card(s20, 8.85, 5.01, 4.03, 1.87, "根本原因 ⇒ 自然引出第 6 章",
         body_text="无模型重要性加权只能调整源域样本的训练权重，却无法修正失准仿真本身算错的下一站到达时刻与乘客成本。\n核心问题：能否直接修正失准的环境转移模型？",
         accent=C_NAVY, bg=C_TEAL_BG, title_size=12.3, body_size=11.2)
set_notes(s20, "【第5章边界与过渡｜1.3分钟】我们进一步测试了公交 H2O+ 在源域参数偏差下的适用边界：在 1%–20% 常规标定误差内，收益保持率维持在 90.7%–111.5%，非常稳健；但当四因素联合偏差增至 50% 乃至 75% 时，保持率骤降至 69.6%，成本反弹且方差增大。根本原因在于重要性加权只能调节源域样本权重，却无法修正失准仿真本身算错的下一站转移与成本——这就自然引出研究四（第 6 章）。")


# =============================================================================
# SLIDE 21: CH6 OPENER — SEVERE CALIBRATION MISMATCH (50%-75%)
# =============================================================================
s21 = new_content_slide(4, "研究四（第 6 章）：当简易仿真重度失准（50%–75%）且免重标定怎么办？", "21 / 32")
add_staircase_sidebar(s21, active_stage=4)

add_card(s21, 3.72, 0.96, 9.16, 2.38, "真实城市公交调度的常态难题：仿真参数难以频繁重新精细标定",
         items=[
             ("四类核心参数易同时漂移：", "道路施工改道（车速偏）、季节或商圈变化（客流 OD 偏）、交警调灯（信号延误偏）、车型或刷卡变化（停站耗时偏），易共同造成 50%–75% 的重度失配。", C_CRIMSON),
             ("重新标定成本过高：", "对全网微观/中观参数做人工调查与重新标定耗时数周，难以跟上城市路网与客流变化节奏。", C_AMBER),
             ("严苛工程要求：", "依然严守“固定历史离线日志 ＋ 零新增目标域试错”，如何让算法自主克服重度失配？", C_NAVY),
         ],
         accent=C_GREEN, bg=C_BG_CARD, title_size=13.5, body_size=11.7)

add_card(s21, 3.72, 3.55, 4.46, 3.33, "现有模型 RL（MBPO/MOPO/COMBO）为何不适用？",
         items=[
             ("多步展开误差累积：", "公交是异步并发混合事件（含离散车组与连续时距/间隔/成本），长步展开（如 MBPO 3 步）误差迅速放大。", C_CRIMSON),
             ("高维保守惩罚过重：", "在 1,124 维并发车组状态上施加全局不确定性惩罚（MOPO/COMBO），策略趋于过度保守，退化回纯离线水平（2721–2724 s）。", C_AMBER),
             ("长时域权重塌陷：", "经典递推置信度在长运营时域里连乘衰减，训练后期模型样本权重跌至 0.001，难以发挥作用。", C_NAVY),
         ],
         accent=C_CRIMSON, bg=C_CRIM_BG, title_size=11.8, body_size=11.0)

add_card(s21, 8.42, 3.55, 4.46, 3.33, "第 6 章思路：构建自适应世界模型（MC-WM）",
         items=[
             ("专建公交混合事件世界模型：", "六分支联合预测下一并发车组的离散属性、连续状态、事件间隔 Δt 与区间乘客成本。", C_NAVY),
             ("按独立校准集误差自动选模型：", "低偏差时在仿真预测上做残差修正以节省数据；重度失配时自动切换至直接基于历史日志建模。", C_GREEN),
             ("消除长时域置信度衰减：", "提出有效时域归一化对数置信度递推，使末期模型样本权重稳定保持在约 0.49，持续辅助价值学习。", C_TEAL),
         ],
         accent=C_GREEN, bg=C_GREEN_BG, title_size=11.8, body_size=11.0)
set_notes(s21, "【第6章引入｜1.2分钟】最后汇报研究四（第 6 章）：当简易仿真因修路、调灯、客流变化出现 50%–75% 重度参数失配且无力频繁重标定时如何应对。直接套用现有基于模型强化学习方法（MBPO、MOPO、COMBO）效果均不理想：多步展开误差快速累积，高维保守惩罚使策略过于消极，且长时域经典置信度连乘会导致末期模型权重跌至 0.001。为此我们提出了模型修正世界模型方法 MC-WM。")


# =============================================================================
# SLIDE 22: CH6 METHOD INTUITION — MC-WM ARCHITECTURE
# =============================================================================
s22 = new_content_slide(4, "第 6 章思路（MC-WM）：校准集双族自动路由＋归一化置信度世界模型", "22 / 32")

# Left: High-res fig6-2.png (MC-WM architecture, ar=1.41)
add_picture_fit(s22, FIG_DIR / "fig6-2.png", 0.45, 0.90, 7.65, 5.98, border=True,
                caption="图 6-1  MC-WM 六分支混合事件世界模型、独立校准双族自动路由与归一化置信度训练架构")

# Right: 3 plain-language mechanism cards
add_card(s22, 8.30, 0.90, 4.58, 1.88, "思路 ①：按独立校准集误差在两类模型族间择优",
         body_text="预留独立目标校准集评估预测风险，在两类模型族间自动选择：\n• 门控残差族（0%–20% 偏差 60%–85% 选中）：源域大致可信时，在仿真预测上做残差修正更省数据；\n• 直接目标族（50%–75% 偏差 85%–95% 选中）：源域重度失准时，隔断源域干扰直接基于历史日志建模。",
         accent=C_GREEN, bg=C_GREEN_BG, title_size=12.2, body_size=10.8)

add_card(s22, 8.30, 2.94, 4.58, 1.88, "思路 ②：真实状态起跑 ＋ 稳妥“一步虚拟展开”",
         body_text="不采用易累积误差的长步展开，严格以真实目标域日志状态为起点，仅用最优世界模型生成高精度“一步虚拟转移”，并随策略演进分阶段加权重拟合，始终贴合当前策略分布。",
         accent=C_NAVY, bg=C_BG_CARD, title_size=12.2, body_size=11.2)

add_card(s22, 8.30, 4.98, 4.58, 1.90, "思路 ③：有效时域归一化置信——保持权重稳定",
         body_text="传统长时域递推置信度连乘易产生幂次塌陷，使末期模型权重跌至 0.0013–0.0016。本文提出有效时域归一化对数递推（理论证明保持排序一致性），将末期权重稳定维持在 0.486–0.494。",
         accent=C_TEAL, bg=C_TEAL_BG, title_size=12.2, body_size=11.1)
set_notes(s22, "【第6章方法思路｜1.6分钟】MC-WM 的核心思路可概括为三点：第一，在专门构建的六分支混合事件世界模型基础上，预留独立目标校准集评估预测风险，在“门控残差修正族”与“直接目标预测族”间自动择优——低中偏差时复用有效源域先验，重度失配时果断切至直接建模隔离误导；第二，严格以真实日志状态为起点只做高精度一步虚拟展开，避免多步误差累积；第三，提出有效时域归一化对数置信度递推，在保持排序一致性的同时将末期模型权重由 0.0013 恢复并稳定在 0.49 左右。")


# =============================================================================
# SLIDE 23: CH6 FLAGSHIP RESULTS — 0% TO 75% JOINT MISMATCH
# =============================================================================
s23 = new_content_slide(4, "第 6 章主实验结果：0%–75% 失配成本保持稳定，75% 较 H2O+ 再省 95.7 s", "23 / 32")

# Top: Flagship Table 6-4 distilled (10 scenarios x 5 seeds)
add_textbox(s23, 0.45, 0.86, 12.433, 0.28, "表 6-4 精华：0%–75% 四档联合失配下 SUMO 人均广义时间成本对比（单位：s；10 测试场景 × 5 训练种子）",
            font_size=12.0, bold=True, color=C_NAVY)

add_styled_table(
    s23, 0.45, 1.16, 12.433, 2.66,
    headers=["控制范式与算法名称（统一物理执行映射 F）", "标定 0% (s)", "联合 20% (s)", "联合 50% (s)", "重度 75% (s)", "75% 较 H2O+ 净省"],
    rows=[
        ["无附加驻站基线 / 单向车头时距规则", "2830.2 / 2654.4", "2830.2 / 2654.4", "2830.2 / 2654.4", "2830.2 / 2654.4", "规则参照"],
        ["纯离线学习：BC / IQL (70k)", "2699.9 / 2705.3", "2699.9 / 2705.3", "2699.9 / 2705.3", "2699.9 / 2705.3", "-13.0 / -18.4 s"],
        ["无模型跨保真：公交 H2O+（第 5 章）", "2626.1 ± 43.9", "2604.1 ± 20.6", "2635.7 ± 50.9", "2686.9 ± 42.9", "0.0 s（基准）"],
        ["基于模型基线：MBPO / MOPO / COMBO 适配", "2626.9 / 2672.1 / 2716.5", "2679.1 / 2660.3 / 2724.8", "2708.0 / 2642.5 / 2694.9", "2641.6 / 2721.9 / 2723.6", "+45.3 / -35.0 / -36.6 s"],
        ["MC-WM（本文第 6 章：双族路由＋归一化置信）", "2595.5 ± 6.2", "2597.5 ± 4.8", "2598.7 ± 8.3", "2591.2 ± 1.0", "+95.7 s (p=0.0076)"],
    ],
    col_widths=[3.98, 1.72, 1.72, 1.72, 1.72, 1.573],
    hero_row_idx=4,
    font_size=10.2
)

# Bottom: Real fig6-3.png
add_picture_fit(s23, FIG_DIR / "fig6-3.png", 0.45, 3.92, 12.433, 3.02, border=True,
                caption="图 6-2  MC-WM 交互收敛稳定性及 75% 重度联合失配下候车与乘车时间分解（较 H2O+ 显著降候车且不牺牲乘车时间）")
set_notes(s23, "【第6章主实验结果｜1.6分钟】看表 6-4 在 10 个未见 SUMO 场景、5 个训练种子下的对比：当四因素联合失配从 0% 增至 75% 时，第 5 章公交 H2O+ 退化至 2686.9±42.9 秒，MBPO/MOPO/COMBO 也出现明显恶化；而 MC-WM 全程稳定保持在 2591.2–2598.7 秒，在 75% 重度失配下五种子标准差仅 ±1.0 秒，较公交 H2O+ 再省 95.7 秒（p=0.0076），较双向车头时距规则省 101.2 秒，且在不增加乘车时间的前提下大幅压缩了候车时间。")


# =============================================================================
# SLIDE 24: CH6 FULL 22-GRADIENT ROBUSTNESS (BIG CLEAR FIGURE!)
# =============================================================================
s24 = new_content_slide(4, "全梯度压力测试：22 组非零偏差全胜，重度失配保持率稳超 100%", "24 / 32")

# Left: Large crystal-clear fig6-5.png (1%-75% retention curves, ar=1.71)
add_picture_fit(s24, FIG_DIR / "fig6-5.png", 0.45, 0.90, 8.65, 5.98, border=True,
                caption="图 6-4  单因素（客流 OD / 站间 TT 1%–50%）及四因素联合（1%–75%）全梯度控制收益保持率对比")

# Right: 3 stacked high-impact KPI/proof cards
add_kpi_card(s24, 9.28, 0.90, 3.60, 1.85, "100.4% / 104.4%", "50% / 75% 重度失配收益保持率",
             "4 场景失配子集 5 种子评测：\n公交 H2O+ 在 75% 骤降至 69.6%\nMC-WM 逆势稳住 104.4%！", C_GREEN, C_GREEN_BG, val_size=21.0)

add_kpi_card(s24, 9.28, 2.95, 3.60, 1.85, "22 / 22 组全胜", "1%–50% 较源域 SAC 省 33.7–91.0 s",
             "全部 22 组非零偏差梯度中，\nMC-WM 一致优于纯离线 IQL 与\n公交 H2O+（0% 较 SAC 省 60.7 s）", C_NAVY, C_BG_CARD, val_size=21.0)

add_card(s24, 9.28, 5.00, 3.60, 1.88, "单轴客流与车速失配同样稳健",
         body_text="客流 OD 偏 50% 时 MC-WM 保持率 91.3%（省 60.4 s），站间旅行时间 TT 偏 50% 保持率 94.5%（省 54.4 s），彻底拉平失配敏感度！",
         accent=C_TEAL, bg=C_TEAL_BG, title_size=12.4, body_size=11.0)
set_notes(s24, "【第6章22组全梯度验证｜1.1分钟】为检验泛化稳健性，我们覆盖了全部 22 组非零偏差梯度（客流 OD、站间旅行时间 1%–50% 及四因素联合 1%–75%）。图中可见 MC-WM 在全部 22 组偏差下一致优于纯离线 IQL 与公交 H2O+，50% 和 75% 联合失配保持率达 100.4% 与 104.4%，1%–50% 的 21 个配对档位较源域 SAC 稳定净省 33.7–91.0 秒。")


# =============================================================================
# SLIDE 25: CH6 ADAPTIVE ROUTING & SAME-SCHEDULE ABLATION (BIG CLEAR FIGURE!)
# =============================================================================
s25_route = new_content_slide(4, "自适应双族路由与同日程消融验证：低偏复用先验、重偏及时切族", "25 / 32")

# Top: Full-widescreen crisp fig6-6.png (ar=2.32)
add_picture_fit(s25_route, FIG_DIR / "fig6-6.png", 0.45, 0.90, 12.433, 4.18, border=True,
                caption="图 6-5  (a) 不同目标域离线预算下“直接目标族”选中比例自动跃升曲线；(b) 统一 15k 学习率日程四档偏差消融净收益")

# Bottom: 3 side-by-side mechanism proof cards
add_card(s25_route, 0.45, 5.22, 4.00, 1.66, "低中偏差（0%–20%）：优先复用源域先验",
         body_text="标准 768 条预算下，60%–85% 选中“门控残差族”，充分利用仍有价值的源域动力学先验，以更少目标样本实现精准修偏。",
         accent=C_NAVY, bg=C_BG_CARD, title_size=12.4, body_size=11.0)

add_card(s25_route, 4.66, 5.22, 4.00, 1.66, "重度失配（50%–75%）：自动切至直接建模",
         body_text="当源域参数显著偏离时，独立校准集自动将 85%–95% 的阶段切换至“直接目标族”，有效隔离失准源域的误导干扰。",
         accent=C_GREEN, bg=C_GREEN_BG, title_size=12.4, body_size=11.0)

add_card(s25_route, 8.88, 5.22, 4.00, 1.66, "同日程严格消融：主体收益来自模型机制",
         body_text="在锁死与公交 H2O+ 完全相同的 15k 学习率日程下（表 6-10），引入归一化置信度的模型辅助配置在 75% 失配已净省 67.9–75.9 s。",
         accent=C_TEAL, bg=C_TEAL_BG, title_size=12.4, body_size=11.0)
set_notes(s25_route, "【第6章双族路由与同日程消融｜1.1分钟】这一页展示 MC-WM 的内部机理验证。左图(a)证实双族路由能随偏差自适应切换：0%–20% 低中偏差下 60%–85% 选残差族复用有效源域先验，50%–75% 重度失配下 85%–95% 自动切至直接目标族隔离误差；右图(b)对应表 6-10 同 15k 学习率日程受控对照，证实仅靠模型辅助与归一化置信度在 75% 失配下已净省 67.9–75.9 秒。")


# =============================================================================
# SLIDE 25: CH6 MICROSCOPIC TRAFFIC REALITY — 102 BUS CORRIDOR & HUBS
# =============================================================================
s25 = new_content_slide(4, "回到真实交通现场：串车率压至 0.20%、满载降 14.3%、换乘少等 34.7%", "26 / 32")

# Left: Real fig6-9.png (S15 high-load 102 bus Marey + per-stop queues, ar=1.55)
add_picture_fit(s25, FIG_DIR / "fig6-9.png", 0.45, 0.90, 7.80, 5.98, border=True,
                caption="图 6-8  75% 联合失配高负荷工况（S15）下 SUMO 中 102 路下行时空轨迹（Marey 图）与逐站候车队列演化")

# Right: 4 crisp traffic-operations KPIs + hub table snippet
add_kpi_card(s25, 8.45, 0.90, 2.15, 1.32, "0.20%", "客流加权串车率", "75% 失配由无控 0.54%\n与 H2O+ 0.87% 压至 0.20%", C_GREEN, C_GREEN_BG)
add_kpi_card(s25, 10.73, 0.90, 2.15, 1.32, "-14.3%", "全网满载到站骤减", "全网 389 班次满载次数\n由 878 次降至 752 次", C_NAVY, C_BG_CARD)
add_kpi_card(s25, 8.45, 2.38, 2.15, 1.32, "-34.7%", "换乘次段候车缩短", "共线走廊跨线换乘乘客\n二次候车体验显著改善", C_TEAL, C_TEAL_BG)
add_kpi_card(s25, 10.73, 2.38, 2.15, 1.32, "H1–H4 全降", "四大共线枢纽减压", "H1 枢纽队列 5.5→4.6 人\nH3 枢纽串车直接清零", C_AMBER, C_AMBER_BG)

add_textbox(s25, 8.45, 3.84, 4.43, 0.28, "表 6-12 精华：75% 失配典型测试块分线/枢纽微观对比", font_size=11.0, bold=True, color=C_NAVY)
add_styled_table(
    s25, 8.45, 4.14, 4.43, 2.74,
    headers=["线路/枢纽", "无控串车", "H2O+串车", "MC-WM", "满载次数"],
    rows=[
        ["7 路(双向)", "0.55%", "0.01%", "0.00%", "0→0"],
        ["102 路(双向)", "1.08%", "0.57%", "0.08%", "32→24"],
        ["705 路(双向)", "0.12%", "1.53%", "0.00%", "439→406"],
        ["枢纽 H1(4线)", "1.07%", "1.50%", "0.21%", "24→17"],
        ["枢纽 H3(3线)", "0.96%", "0.72%", "0.00%", "22→20"],
        ["全网 389 班", "0.54%", "0.87%", "0.20%", "878→752"],
    ],
    col_widths=[1.22, 0.80, 0.83, 0.78, 0.80],
    hero_row_idx=5,
    font_size=9.6
)
set_notes(s25, "【第6章微观交通现场｜1.5分钟】数字降了只是表象，交通评委最想看“站台上到底发生了什么”。请看左边 75% 失配高负荷下 102 路下行的微观实景：没有控制时中游站台队列冲天、多组车辆扎堆串车；换上 MC-WM 后，车流线条均匀拉开、瓶颈站台候车队列明显削平！右边表里的数据实打实落地到了乘客体感：客流加权串车率压到 0.20%，全网挤不上车的满载到站从 878 次降到 752 次（降 14.3%），跨线换乘乘客少等了 34.7%，H1 到 H4 四个核心换乘大站全面减压！")


# =============================================================================
# SLIDE 26: CH6 REAL-WORLD ENGINEERING DEPLOYMENT BOUNDARIES
# =============================================================================
s26 = new_content_slide(4, "面向真实车队落地的工程边界：指令粒度 × 首末站周转 × 感知算力", "27 / 32")

# Left: Real fig6-10.png (action distribution & 5s/10s rounding, ar=1.55)
add_picture_fit(s26, FIG_DIR / "fig6-10.png", 0.45, 0.90, 7.65, 5.98, border=True,
                caption="图 6-9  MC-WM 驻站动作时空分布热力图及 5 s / 10 s 人工指令取整可执行性评估")

# Right: 3 candid transport-engineering deployment boundary cards
add_card(s26, 8.30, 0.90, 4.58, 2.08, "边界 ①：司机执行粒度（连续微调 vs 5 s/10 s 取整）",
         body_text="MC-WM 0–5 s 决策占 87.9%（(0,5] s 占 80.5%，中位数 2.65 s）。零重训直接 5/10 s 取整仍较无驻站省 150.8–171.1 s 且优于纯离线 IQL，但相对连续输出折损 85.8–106.1 s；\n⇒ 启示：人工线宜训练期离散重训 {0,5,10...} s，网联公交可将 <5 s 微阻尼交给车速引导/绿波协同！",
         accent=C_AMBER, bg=C_AMBER_BG, title_size=12.3, body_size=10.5)

add_card(s26, 8.30, 3.10, 4.58, 1.78, "边界 ②：单程周转时长与首末站折返松弛约束",
         body_text="典型测试块各线路单程周转增 2.3–5.2 min（全网均增 4.3 min）；全 10 场景均值增幅 9.5%–10.4%，全部 389 班完行率 100.0%。\n⇒ 启示：排班表需确保首末站留有 ≥5 min 折返冗余，防延误下传。",
         accent=C_NAVY, bg=C_BG_CARD, title_size=12.3, body_size=10.7)

add_card(s26, 8.30, 5.02, 4.58, 1.86, "边界 ③：感知频率与车载边缘端推理时延匹配",
         body_text="离线建模用的 6 s 中心端历史 GPS 不足以支撑 (0,5] s 级秒级触发。\n⇒ 工程启示：实车部署须依托 1 Hz 车载 GNSS ＋ 车门开关传感 ＋ 边缘本地推理；实测本文 256 宽网络在实验 CPU 单次推理 <0.5 ms，具备轻量车载端落地算力基础。",
         accent=C_TEAL, bg=C_TEAL_BG, title_size=12.3, body_size=10.9)
set_notes(s26, "【工程落地边界｜1.6分钟】这一页我专门站在公交调度总工的角度，坦诚剖析把这套算法装上真车前必须过好的三道工程关：第一是司机怎么执行——我们发现 MC-WM 八成以上的精华调控都在 0 到 5 秒的细腻微调里，不能直接事后四舍五入成 5 秒或 10 秒整档，未来要么训练期就用 5 秒离散档位，要么借网联车速引导配合；第二是单程多花 2.3 到 5.2 分钟，必须靠首末站折返松弛时间兜住；第三是不能靠 6 秒一传的旧 GPS，得接车载高频定位和车门信号，而我们的模型单次推理不到 0.5 毫秒，算力完全扛得住。")


# =============================================================================
# SLIDE 27: FULL-THESIS SYNTHESIS & ENGINEERING SELECTION GUIDE
# =============================================================================
s27 = new_content_slide(5, "全文体系闭环与工程选型指南：四章方法按工况各司其职", "28 / 32")

add_styled_table(
    s27, 0.45, 0.94, 12.433, 4.30,
    headers=["章节与方法", "适用交通与数据工况", "核心机制简述", "关键实证效果与工程边界"],
    rows=[
        ["第 3 章\nRE-SAC", "无目标域历史日志\n平稳随机日常运营", "四元类别嵌入车队共享 ＋\n两类风险分离正则", "单线/长沙 6 线较 SAC 省 5.6 / 7.5 s；串车率 6.65%→0.61%；双尺度揭示排班-驻站权衡"],
        ["第 4 章\nCS-BAPR", "无目标域历史日志\n突发大客流 / 路况突变", "在线变点检测（BOCD）＋\n短期物理代价约束 / 双分支", "7 类工况均最低，较参考规则省 5.3–55.6 s；3× 脉冲 102 路零串车；5× 揭示运力上限"],
        ["第 5 章\n公交 H2O+", "有固定目标历史日志（零试错）\n源域仿真标定良好（偏差 ≤20%）", "并发车组编码 ＋ IQL 离线预训练 ＋\n双判别器相似度加权混合", "SUMO 较纯离线省 79.2 s (p=0.0164)，较 SAC 省 39.1 s；1%–20% 保持率 90.7%–111.5%"],
        ["第 6 章\nMC-WM", "有固定目标历史日志（零试错）\n仿真持续重度失配（50%–75%）", "独立校准残差/直接双族择优 ＋\n一步展开 ＋ 归一化置信度递推", "0%–75% 稳居 2591–2599 s；75% 较 H2O+ 再省 95.7 s (p=0.0076)；保持率 100.4%–104.4%"],
    ],
    col_widths=[1.55, 2.75, 3.35, 4.783],
    hero_row_idx=3,
    font_size=11.0
)

# Bottom engineering decision strip
add_rect(s27, 0.45, 5.42, 12.433, 1.48, fill=C_NAVY, rounded=True)
add_textbox(s27, 0.70, 5.52, 12.0, 0.34, "给公交运营企业的实操选型建议（第 3–6 章分工清晰、互不冗余）",
            font_size=13.5, bold=True, color=C_GOLD_LINE)
add_textbox(s27, 0.70, 5.90, 12.0, 0.88,
            "• 新建线路暂无历史日志：日常平稳期用 RE-SAC，大型活动/季节突变多发线路用 CS-BAPR；\n• 成熟线路有历史日志且仿真刚标定完（误差 ≤20%）：优选 公交 H2O+（无模型混合，训练更轻快）；\n• 路网施工/客流大改导致仿真长期失准（50%–75%）又没预算重标定：必选 MC-WM（免重标定稳健保底）！",
            font_size=12.0, color=C_WHITE, line_spacing=1.35)
set_notes(s27, "【全文总结与选型建议｜1.2分钟】汇总全文，四章方法针对不同数据条件与仿真可信度各有分工：无历史日志时，平稳日常选用 RE-SAC，突发客流多发线路选用 CS-BAPR；有历史日志且仿真误差控制在 20% 以内时，优先采用轻量高效的公交 H2O+；当路网与客流大变导致仿真持续失配 50%–75% 且难以重标定时，选用 MC-WM 稳健兜底。")


# =============================================================================
# SLIDE 28: FOUR CORE INNOVATIONS
# =============================================================================
s28 = new_content_slide(5, "论文四大核心创新点", "29 / 32")

innovs = [
    ("创新点 1", "类别嵌入车队共享与双重不确定性正则（RE-SAC）", C_TEAL, C_TEAL_BG,
     "• 痛点：解决异质排班车队样本失衡与随机环境动作价值高估。\n• 突破：四元可学习类别嵌入共享 ＋ 目标网络权重范数与集成分歧 LCB 双重正则；理论确立压缩映射与误差正交分解。\n• 成效：长沙 6 线串车率 6.65% → 0.61%，单线/6 线均优于主流 RL 基线。"),
    ("创新点 2", "非平稳扰动“变点符号原型—双分支落地”两层递进框架（CS-BAPR）", C_AMBER, C_AMBER_BG,
     "• 痛点：解决突发大客流/路况突变下历史经验失配与分布外外推失稳。\n• 突破：理论原型融合 BOCD 游程调制、12 向 SINDy 符号先验与归零差分（给出二阶外推误差界）；工程层落地 8/32 双窗口双分支轻量化方案。\n• 成效：七类工况全第一，5× 脉冲较参考规则净省 55.6 s，3× 冲击 102 路零串车。"),
    ("创新点 3", "全网并发车组跨保真混合训练（公交 H2O+）与十项保真度评测体系", C_NAVY, C_BG_CARD,
     "• 痛点：解决实车零试错限制下纯离线保守与纯仿真“水土不服”的矛盾。\n• 突破：首次十项微观—宏观指标量化简易仿真与 SUMO 鸿沟；构建五分支并发车组编码、IQL 预训练与双边截断双判别器加权混合框架。\n• 成效：零新增目标试错较纯离线净省 79.2 s，探明 1%–20% 稳健边界与重度退化机理。"),
    ("创新点 4", "校准风险双族路由与有效时域归一化置信度世界模型（MC-WM）", C_GREEN, C_GREEN_BG,
     "• 痛点：解决简易仿真持续重度失配（50%–75%）引发的无模型混合回放失效。\n• 突破：六分支混合事件世界模型 ＋ 独立校准集残差/直接双族自动择优 ＋ 有效时域归一化对数置信度递推（理论确立不动点尺度与排序一致性，末期权重 0.001→0.49）。\n• 成效：75% 失配较 H2O+ 再省 95.7 s (p=0.0076)，22 组偏差全胜，保持率达 104.4%。"),
]

for idx, (tag, head, col, bg, body) in enumerate(innovs):
    r = idx // 2
    c = idx % 2
    x = 0.45 + c * 6.32
    y = 0.96 + r * 3.04
    add_rect(s28, x, y, 6.11, 2.86, fill=bg, line=col, line_pt=1.3, rounded=True)
    add_rect(s28, x + 0.16, y + 0.16, 1.08, 0.34, fill=col, rounded=True)
    add_textbox(s28, x + 0.16, y + 0.16, 1.08, 0.34, tag,
                font_size=11.0, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_textbox(s28, x + 1.34, y + 0.12, 4.62, 0.46, head,
                font_size=12.6, bold=True, color=col, valign=MSO_ANCHOR.MIDDLE)
    add_rect(s28, x + 0.16, y + 0.64, 5.79, 0.015, fill=C_BORDER)
    add_textbox(s28, x + 0.16, y + 0.74, 5.79, 2.02, body,
                font_size=11.2, color=C_INK, line_spacing=1.32)
set_notes(s28, "【四大创新点｜1.5分钟】凝练全文，核心学术创新正好对应四章递进体系：一是车队类别共享与双风险分离的 RE-SAC；二是兼顾理论可解释外推界与 6 线工程落地的 CS-BAPR 两层框架；三是十项保真度定量评测与零试错并发车组混合训练公交 H2O+；四是面向 50%–75% 重度标定失配的双族自动路由＋归一化置信度世界模型 MC-WM。")


# =============================================================================
# SLIDE 29: PHD PUBLICATIONS & ACHIEVEMENTS
# =============================================================================
s29 = new_content_slide(5, "攻读博士学位期间主要学术成果（与论文主体章节紧密对应）", "30 / 32")

# Left: Published & Accepted (4 papers)
add_card(s29, 0.45, 0.94, 6.10, 5.94, "一、已发表与录用学术论文（4 篇 · 均见刊/录用于 TSE）",
         items=[
             ("[1] 一作 · 已发表（对应第 3 章）：\n", "ZHANG Y, ZHENG L, ZHANG Q, TANG H. Single agent robust deep reinforcement learning for bus fleet control[J]. Transportation Safety and Environment, 2026, 8(2): tdag005.", C_NAVY),
             ("[2] 一作 · 已发表（对应第 5 章先导基准）：\n", "ZHANG Y, LI H, ZHENG L, ZHANG Q. Offline and offline-to-online reinforcement learning for bus holding control[J/OL]. Transportation Safety and Environment, 2026: tdag059.", C_TEAL),
             ("[3] 导师一作、本人二作 · 已录用（对应第 2–3 章双尺度）：\n", "ZHENG L, ZHANG Y, LI H, ZHANG Q. TransitDuet: Bi-level reinforcement learning for joint bus target-headway planning and holding control[J]. Transportation Safety and Environment, 2026 (TSE-2026-074.R2).", C_GREEN),
             ("[4] 二作 · 已发表（网联混合交通拓展研究，未入主体）：\n", "LI H, ZHANG Y, ZHENG L, ZHANG Z. Safety-oriented decision-making for connected and automated vehicles in highway mixed-autonomy traffic...[J/OL]. Transportation Safety and Environment, 2026: tdag062.", C_SLATE),
         ],
         accent=C_NAVY, bg=C_BG_CARD, title_size=13.2, body_size=11.0)

# Right: Under Review & Preprints (5 first-author manuscripts)
add_card(s29, 6.78, 0.94, 6.10, 5.94, "二、与论文核心章节直接对应的在审及预印本（5 篇全一作）",
         items=[
             ("[1] 第一作者 · 对应第 3 章 RE-SAC：\n", "RE-SAC: Disentangling aleatoric and epistemic risks in bus fleet control: A stable and robust ensemble DRL approach (arXiv:2603.18396v5, 2026).", C_TEAL),
             ("[2] 第一作者 · 对应第 4 章 BAPR：\n", "BAPR: Bayesian amnesic piecewise-robust reinforcement learning for non-stationary continuous control (arXiv:2605.16170v3, 2026).", C_AMBER),
             ("[3] 第一作者 · 对应第 4 章算术外推稳定化：\n", "Arithmetic actor heads and training stabilization for out-of-distribution reinforcement learning (arXiv:2610.05143v2, 2026).", C_AMBER),
             ("[4] 第一作者 · 对应第 5 章公交 H2O+（在审）：\n", "Completion-aware cross-fidelity offline-to-online reinforcement learning for multi-line bus holding (审稿中, 2026).", C_NAVY),
             ("[5] 第一作者 · 对应第 6 章 MC-WM：\n", "Calibration-risk routing for controlled world-model adaptation (arXiv:2610.01001v2, 2026).", C_GREEN),
         ],
         accent=C_GREEN, bg=C_GREEN_BG, title_size=13.2, body_size=11.0)
set_notes(s29, "【学术成果｜1.0分钟】攻读博士期间，论文各章工作均已形成扎实的阶段性学术产出：已在 Transportation Safety and Environment 正式发表及录用 4 篇论文（其中 2 篇第一作者、1 篇导师一作本人二作，精准支撑第 2、3、5 章），另有 5 篇第一作者预印本及在审稿件系统覆盖第 3 至第 6 章的核心方法。")


# =============================================================================
# SLIDE 30: LIMITATIONS & FUTURE OUTLOOK
# =============================================================================
s30 = new_content_slide(5, "研究局限与面向真实公交车队的未来研究展望", "31 / 32")

add_card(s30, 0.45, 0.96, 3.96, 5.90, "展望 ①：影子模式 → 受控实车试验\n与安全回滚持续闭环更新",
         items=[
             ("当前局限：", "全部策略在仿真平台完成检验（SUMO 为高保真检验代理），尚未开展真实道路实车闭环。", C_AMBER),
             ("两阶段落地路线：", "第一阶段“影子模式（Shadow Mode）”接入真实 AVL/AFC 并行出建议不控车；安全验真后第二阶段选单条骨干线非极端高峰开展车载倒计时提示试点。", C_NAVY),
             ("持续更新安全回滚机制：", "附录 E 探索已显示定期回流新目标反馈平均再降 5.95 s，但局部单元存在退化风险（最坏 +4.66 s），未来需结合反事实归因构建早停与安全回滚机制。", C_TEAL),
         ],
         accent=C_NAVY, bg=C_BG_CARD, title_size=13.0, body_size=11.4)

add_card(s30, 4.68, 0.96, 3.96, 5.90, "展望 ②：共线泊位冲突、离散执行粒度\n与网联车速协同建模",
         items=[
             ("站台泊位与换乘显式建模：", "将共线多车进站排队溢出、泊位占用冲突以及枢纽换乘同步性（Transfer Synchronization）直接纳入状态与奖励。", C_TEAL),
             ("破解人工执行分辨率损失：", "面向传统人工驾驶，在训练期即采用 {0, 5, 10, ..., 60} s 离散动作集合并注入随机执行偏差核，让策略学会跨站补偿。", C_NAVY),
             ("网联公交车路协同：", "把 (0, 5] s 细腻微阻尼交给路段车速引导或交叉口绿波倒计时承担，驻站与调速形成“站-路一体化”防串车闭环。", C_GREEN),
         ],
         accent=C_TEAL, bg=C_TEAL_BG, title_size=13.0, body_size=11.4)

add_card(s30, 8.92, 0.96, 3.96, 5.90, "展望 ③：大语言模型（LLM）辅助\n非结构化通告事前预判",
         items=[
             ("突破数值检测滞后：", "第 4 章在线变点检测依赖到站数值反馈，事件发生到检出必然存在一定滞后窗口。", C_AMBER),
             ("变事后检测为事前预判：", "施工封道通告、演唱会/赛事散场预告、暴雨预警等非结构化文本在拥堵爆发前就已到达调度中心；可用 LLM 结构化抽取时空范围与冲击量级作为先验向量输入。", C_NAVY),
             ("坚守物理与数据底线：", "LLM 仅提供事件先验与候选符号基函数假设，所有模型参数拟合与策略优劣筛选仍严格交由真实数据和校准误差闭环把关！", C_GREEN),
         ],
         accent=C_GREEN, bg=C_GREEN_BG, title_size=13.0, body_size=11.4)
set_notes(s30, "【局限与展望｜1.0分钟】最后汇报三点后续展望：第一，稳步向实车推进，先经不干预车辆的影子模式伴随验证，再选单线非高峰开展车载倒计时受控试点，并为持续更新配备安全回滚机制；第二，显式建模共线站台泊位冲突、人工 5 秒离散训练与网联车速协同；第三，利用大语言模型解析施工封道、赛事散场与极端天气通告，将事后数值检测前移为事前先验预判。")


# =============================================================================
# SLIDE 31: CLOSING / THANK YOU
# =============================================================================
s31 = prs.slides.add_slide(BLANK_LAYOUT)
add_rect(s31, 0, 0, 13.333, 7.5, fill=C_NAVY)
add_rect(s31, 0, 0, 13.333, 0.14, fill=C_GOLD_LINE)
add_rect(s31, 0, 6.45, 13.333, 1.05, fill=C_NAVY_DARK)

add_textbox(s31, 1.2, 1.55, 10.933, 0.95, "汇报完毕，恳请各位专家批评指正！",
            font_size=36, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
add_rect(s31, 5.4, 2.70, 2.533, 0.05, fill=C_GOLD_LINE)
add_textbox(s31, 1.2, 2.98, 10.933, 0.55, "Thank You for Your Attention  ｜  Q & A",
            font_size=18, bold=False, color=RGBColor(0x93, 0xC5, 0xFD), align=PP_ALIGN.CENTER, font_name=FONT_NUM)

add_textbox(s31, 1.5, 4.05, 10.333, 0.95,
            "博士学位论文：《从仿真到现实的公交系统驻站控制方法研究》\n汇报人：张异凡    ｜    指导教师：郑亮 教授",
            font_size=16, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, line_spacing=1.55)

add_textbox(s31, 1.5, 5.25, 10.333, 0.70,
            "衷心感谢郑亮教授的悉心指导，感谢中南大学交通运输工程学院各位老师的培养，\n感谢各位答辩委员会专家在百忙之中审阅论文并莅临指导！",
            font_size=13.0, color=RGBColor(0xCB, 0xD5, 0xE1), align=PP_ALIGN.CENTER, line_spacing=1.45)

add_textbox(s31, 0.6, 6.68, 12.133, 0.55,
            "中南大学交通运输工程学院  ·  交通运输规划与管理  ·  2026 年 12 月",
            font_size=12.5, color=RGBColor(0x94, 0xA3, 0xB8), align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
set_notes(s31, "【致谢结束｜0.3分钟】以上就是我博士学位论文的全部汇报内容。衷心感谢郑亮教授的悉心指导，感谢各位评委专家的宝贵时间与审阅。汇报完毕，恳请各位专家批评指正！（保持微笑，准备好切入后 3 页备用页回答高频追问）")


# =============================================================================
# BACKUP SLIDE B1 (32): SUMO PROXY BOUNDARY & REAL-WORLD PATH
# =============================================================================
sb1 = new_content_slide(0, "【备用页 1】为何选 SUMO 作代理目标域？离真实车队落地还差哪几步？", "备用页 B1", backup=True)

add_card(sb1, 0.45, 0.94, 6.08, 2.85, "1. 为什么在博士阶段采用高保真 SUMO 作为检验代理？",
         items=[
             ("安全与伦理红线：", "真实城市公交涉及每日数万人通勤，不可能让未收敛算法在实车上做上万次在线试错，也无法在真实道路人为制造 5× 极端脉冲与 75% 参数失配对比实验。", C_NAVY),
             ("高保真微观还原：", "SUMO 还原了长沙 2,260 条有向边、246 处实测信号配时、217 小区反推社会车流混行、389 个真实班次及四大共线枢纽，与简易仿真存在真实可测的十项微观—宏观保真度鸿沟。", C_TEAL),
         ],
         accent=C_NAVY, bg=C_BG_CARD, title_size=13.0, body_size=11.4)

add_card(sb1, 6.80, 0.94, 6.08, 2.85, "2. 论文对“代理界限”的严谨自省（绝不夸大结论）",
         items=[
             ("明确边界声明：", "全书摘要、第 2 章、第 6 章与第 7 章均明确界定 SUMO 属于高保真代理目标域，其结论不等同于真实道路闭环验证。", C_AMBER),
             ("主动量化实车落地制约：", "已提前定量揭示三大实车落地约束——连续 (0,5] s 微阻尼与人工 5/10 s 离散执行的分辨率损失（+85.8–106.1 s）、单程周转 +2.3–5.2 min 的折返余量要求，以及 6 s 历史 GPS 频率不足问题。", C_CRIMSON),
         ],
         accent=C_AMBER, bg=C_AMBER_BG, title_size=13.0, body_size=11.4)

add_styled_table(
    sb1, 0.45, 4.00, 12.433, 2.88,
    headers=["向真实车队落地的分阶段路线", "核心实施内容", "安全保障与准出验收指标"],
    rows=[
        ["阶段一：影子模式（Shadow Mode）", "接入公交调度中心 1 Hz 车载定位＋车门状态流，MC-WM 在后台静默生成驻站建议但不干预司机", "零运营风险；核验世界模型一步预测误差与实际到站/候车偏差收敛"],
        ["阶段二：离散化 / 车速协同适配", "人工线按 {0,5,10...} s 离散空间与随机执行核重训；网联线将 <5 s 微阻尼分配给车速引导", "消除事后取整折损，验证车路通信＋边缘本地推理总时延（模型推理 <0.5 ms）"],
        ["阶段三：单线非极端高峰受控试点", "选取单条骨干双向线（如 102 路平峰/次高峰），车载终端显示驻站倒计时并设首末站折返保护", "配反事实归因早停与一键回滚开关，对比同期串车率与乘客候车改善"],
    ],
    col_widths=[3.00, 5.20, 4.233],
    hero_row_idx=None,
    font_size=10.8
)
set_notes(sb1, "【备用页B1：应对“为什么没跑真车/SUMO能代表现实吗”】坦诚、自信、有工程路线图：先讲清安全不可试错＋可控对比的必要性，再亮出我们自己主动量出的三大实车落地障碍（5s取整、折返余量、1Hz定位），最后给出“影子模式→离散/车速适配→单线受控试点”三步走。")


# =============================================================================
# BACKUP SLIDE B2 (33): CH4 TWO-TIER ARCHITECTURE CORRESPONDENCE
# =============================================================================
sb2 = new_content_slide(0, "【备用页 2】第 4 章“通用理论原型”与“长沙 6 线双分支实现”对应关系", "备用页 B2", backup=True)

add_styled_table(
    sb2, 0.45, 0.96, 12.433, 4.10,
    headers=["核心维度", "第一层：通用理论原型（BAPR / CS-BAPR 原型）", "第二层：长沙 6 线规模化工程实现（双分支 ELU）", "两层分工的工程合理性"],
    rows=[
        ["验证范围", "双向单线路原型 ＋ 12 方向 SINDy 辨识检验", "长沙 6 线 12 方向 353 站高负荷七类主实验", "单线透彻验证机理，复杂多线兼顾实时算力"],
        ["突变感知机制", "贝叶斯在线变点检测（BOCD）估计游程长度，动态调节保守系数 β", "8 步短窗 / 32 步长窗实时追踪全走廊候车偏离度，驱动模式门控", "双窗口追踪是变点感知在多线并发高噪场景的轻量工程等价实现"],
        ["分布外约束机制", "12 方向 11 维 78 项 SINDy 稀疏多项式（验证 R²=0.753–0.915）＋ 归零差分输出", "常规精细控车分支 ＋ 冲击抗过载分支平滑切换（ELU 稳定输出头）", "避免高维多线在线求导开销过大，同时保留冲击期稳定外推能力"],
        ["理论与实证支撑", "证明复合策略导数 Lipschitz 界、二阶外推误差上界与冻结信念压缩映射", "全部七类工况均取得最低成本（5× 脉冲降 55.6 s，3× 冲击 102 路零串车）", "理论边界清晰、大规模多线实验结果扎实可复现"],
    ],
    col_widths=[1.85, 3.65, 3.65, 3.283],
    font_size=10.8
)

add_card(sb2, 0.45, 5.26, 12.433, 1.62, "一句话回答评委：为什么第 4 章要写两层架构？",
         body_text="就像飞机研发先在风洞做气动理论缩比原型、再做工程轻量化机翼定型：通用原型用来在数学上把“变点保守调制＋符号先验控外推”的收敛和误差界证透，而面对长沙 6 线 12 方向高负荷实时调度，我们用轻量 8/32 双窗口双分支实现承接了同样的“检测突变→切换保守/抗冲击策略”思想，且在正文第 4.2–4.4 节与表 4-5 中对原型变体和双分支实现做了严格区分与透明对照。",
         accent=C_AMBER, bg=C_AMBER_BG, title_size=13.0, body_size=11.6)
set_notes(sb2, "【备用页B2：应对“第4章理论原型和6线主实验实现有什么区别”】主动透明、不藏不掖：解释清楚理论原型（BOCD+SINDy+归零差分）负责确立严谨数学边界，6线主实现（8/32双窗口+常规/冲击双分支）是同一思想在大规模多线高噪环境下的轻量工程落地，文中所有对照表都做了明确区分。")


# =============================================================================
# BACKUP SLIDE B3 (34): CH6 MC-WM ATTRIBUTION & CONTROLLED ABLATION
# =============================================================================
sb3 = new_content_slide(0, "【备用页 3】第 6 章 MC-WM 性能增益归因与严格受控消融", "备用页 B3", backup=True)

add_kpi_card(sb3, 0.45, 0.96, 2.96, 1.32, "统一映射 F", "100% 公平执行口径", "第 5–6 章所有 RL 与世界模型\n共用同一物理动作映射与仿真", C_NAVY)
add_kpi_card(sb3, 3.60, 0.96, 2.96, 1.32, "+67.9 ~ 75.9 s", "同学习率日程纯机制贡献", "完全锁定与 H2O+ 一致的 15k 日程\n模型辅助＋归一化置信已贡献主体", C_TEAL, C_TEAL_BG)
add_kpi_card(sb3, 6.75, 0.96, 2.96, 1.32, "+95.3 / +95.7 s", "完整 MC-WM 综合净收益", "4 场景子集省 95.3 s (2589.8 s)\n10 场景全集省 95.7 s (p=0.0076)", C_GREEN, C_GREEN_BG, val_size=19.0)
add_kpi_card(sb3, 9.90, 0.96, 2.98, 1.32, "0.001 → 0.49", "归一化置信度防塌陷验证", "末期权重由 0.0013–0.0016 恢复\n至 0.486–0.494（梯度占 4–14%）", C_AMBER, C_AMBER_BG)

add_styled_table(
    sb3, 0.45, 2.50, 12.433, 2.75,
    headers=["归因拆解层（表 6-10：75% 联合失配 · 4 场景失配子集 × 5 种子）", "SUMO 广义成本 (s)", "较 H2O+ 净省", "验证的核心结论"],
    rows=[
        ["基线：第 5 章公交 H2O+（同 15k 策略单端日程）", "2685.1 ± 41.2", "0.0 s", "重度失配下重要性加权无法修正失准源域转移"],
        ["同日程模型辅助（单次不刷新 / 仅直接族 / 仅残差族）", "2609.2 ~ 2617.2", "+67.9 ~ +75.9 s", "锁死相同学习率日程，模型辅助＋归一化已贡献超七成增益"],
        ["完整 MC-WM（双族路由 ＋ 刷新 ＋ 11.5k 双端衰减）", "2589.8 ± 1.8", "+95.3 s", "10 场景全集（表 6-4）为 2591.2±1.0 s（+95.7 s, p=0.0076）"],
        ["未归一化置信（同 15k 日程，原始递推置信度）", "2669.9 ± 55.6", "+15.2 s", "末期权重塌陷至 0.0013–0.0016，模型辅助几乎丧失增益"],
    ],
    col_widths=[4.65, 2.05, 1.85, 3.883],
    hero_row_idx=2,
    font_size=10.4
)

add_card(sb3, 0.45, 5.45, 12.433, 1.43, "一句话回应评委：MC-WM 的 95.7 s 提升是不是“靠调学习率日程刷出来的”？",
         body_text="绝不是！表 6-10 和图 6-5(b) 在统一 4 场景失配子集上做了“同 15k 策略单端日程”严格控制变量对照：学习率完全一致时，引入归一化置信度世界模型辅助就已净省 67.9–75.9 s（而未归一化版本仅省 15.2 s）；再叠加分阶段重拟合与双端衰减，4 场景子集净省 95.3 s、10 场景全集净省 95.7 s（±1.0 s）。",
         accent=C_GREEN, bg=C_GREEN_BG, title_size=12.8, body_size=11.3)
set_notes(sb3, "【备用页B3：应对学习率日程与模块贡献追问】直接对照表 6-10 四场景子集同日程消融数据：锁定相同 15k 日程已净省 67.9–75.9 s（未归一化版本仅省 15.2 s），结合 0.0013→0.494 的末期权重诊断，证实主体收益来自世界模型修正与归一化置信度机制本身。")

OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
prs.save(str(OUT_PPTX))
print(f"Saved {len(prs.slides)} slides to: {OUT_PPTX}")
