#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Apply Stage-1 Advisor Revisions cleanly across `latex_thesis/`:
  1. Convert all prose `图X-Y` and `表X-Y` cross-references into live LaTeX
     `图\\ref{fig:X-Y}` / `表\\ref{tab:X-Y}` so figure/table removals never
     break numbering anywhere in the thesis.
  2. Apply all 11 Advisor Word Comments & 3 Track Changes (Abstracts CN/EN,
     Ch 1 minimal targeted edits, Ch 5 opening mini-abstract + Sim-to-Real gap
     integration, Ch 3-6 overview & redundant flowchart figure removals).
  3. Unify all 51 red/yellow advisor-flagged terms globally across every chapter.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path("/home/erzhu419/mine_code/Thesis/latex_thesis")

REMOVED_FIGS = {"3-1", "3-4", "4-1", "4-2", "5-1", "5-4", "6-1", "6-2"}


def read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def write(rel: str, txt: str) -> None:
    (ROOT / rel).write_text(txt, encoding="utf-8")


def must_replace(txt: str, old: str, new: str, ctx: str) -> str:
    assert old in txt, f"[{ctx}] Target not found:\n{old[:160]}"
    return txt.replace(old, new, 1)


def main() -> None:
    # ------------------------------------------------------------------
    # 1. Remove the 8 redundant overview/flowchart figures & clean their
    #    prose cross-references BEFORE converting remaining refs to \ref{}
    # ------------------------------------------------------------------
    fig_block_re = re.compile(
        r"\n?\\begin\{figure\}\[htbp\](?:(?!\\end\{figure\})[\s\S])*?\\label\{fig:("
        + "|".join(re.escape(x) for x in sorted(REMOVED_FIGS))
        + r")\}\n\\end\{figure\}\n?"
    )
    removed_blocks = 0
    for rel in (
        "chapters/ch03_resac.tex",
        "chapters/ch04_csbapr.tex",
        "chapters/ch05_h2oplus.tex",
        "chapters/ch06_mcwm.tex",
    ):
        txt = read(rel)
        new_txt, n = fig_block_re.subn("\n", txt)
        new_txt = re.sub(r"\n{3,}", "\n\n", new_txt)
        removed_blocks += n
        write(rel, new_txt)
    assert removed_blocks == len(REMOVED_FIGS), f"Expected {len(REMOVED_FIGS)} fig blocks removed, got {removed_blocks}"
    print(f"[Stage1] Removed {removed_blocks}/8 overview & pseudocode-duplicate figure blocks.")

    # Delete the 8 obsolete PNGs so figures/ stays clean
    for fid in sorted(REMOVED_FIGS):
        fp = ROOT / "figures" / f"fig{fid}.png"
        if fp.exists():
            fp.unlink()

    # Clean all 13 prose references to the 8 removed figures
    c3 = read("chapters/ch03_resac.tex")
    c3 = must_replace(c3, "本章整体研究框架如图3-1所示。", "", "ch03 fig3-1")
    c3 = must_replace(c3, "（见表3-1、图3-4及附录E表E-1）", "（见表3-1及附录E表E-1）", "ch03 fig3-4a")
    c3 = must_replace(
        c3,
        "类别嵌入共享策略与RE-SAC集成价值学习的整体训练架构如图3-4所示，完整的离策略交替更新流程如算法3-1所示。",
        "类别嵌入共享策略与RE-SAC集成价值学习的完整离策略交替更新流程如算法3-1所示。",
        "ch03 fig3-4b",
    )
    write("chapters/ch03_resac.tex", c3)

    c4 = read("chapters/ch04_csbapr.tex")
    c4 = must_replace(c4, "本章整体研究框架如图4-1所示。", "", "ch04 fig4-1")
    c4 = must_replace(
        c4,
        "CS-BAPR的整体策略结构与训练稳定化机制如图4-2所示，通用原型求解流程如算法4-1所示。",
        "CS-BAPR通用原型的完整求解流程如算法4-1所示。",
        "ch04 fig4-2",
    )
    write("chapters/ch04_csbapr.tex", c4)

    c5 = read("chapters/ch05_h2oplus.tex")
    c5 = must_replace(c5, "本章整体研究框架如图5-1所示。", "", "ch05 fig5-1")
    c5 = must_replace(c5, "结构化五分支掩码池化车组编码器（图5-4(a)）：", "结构化五分支掩码池化车组编码器：", "ch05 fig5-4a")
    c5 = must_replace(c5, "可按图5-4(b)的安全回退机制置$w_{\\mathrm{sim}}\\equiv1$", "可按安全回退机制置$w_{\\mathrm{sim}}\\equiv1$", "ch05 fig5-4b1")
    c5 = must_replace(
        c5,
        "（整体架构如图5-4所示，完整训练伪代码见算法5-1）",
        "（完整训练伪代码见算法5-1）",
        "ch05 fig5-4c",
    )
    c5 = must_replace(c5, "此时须按图5-4(b)退回无加权基线", "此时须按安全回退机制退回无加权基线", "ch05 fig5-4b2")
    write("chapters/ch05_h2oplus.tex", c5)

    c6 = read("chapters/ch06_mcwm.tex")
    c6 = must_replace(c6, "本章整体研究框架如图6-1所示。", "", "ch06 fig6-1a")
    c6 = must_replace(c6, "在式(6-2)与图6-1的网络分支划分中", "在式(6-2)与表6-1的网络分支划分中", "ch06 fig6-1b")
    c6 = must_replace(
        c6,
        "整体架构如图6-2所示，完整算法流程如算法6-1所示。",
        "完整算法流程如算法6-1所示。",
        "ch06 fig6-2",
    )
    write("chapters/ch06_mcwm.tex", c6)

    # ------------------------------------------------------------------
    # 2. Apply Advisor Comments #1-#8 & Track Changes #1-#3 to Abstracts,
    #    Chapter 1 (minimal, targeted), and Chapter 5 opening mini-abstract
    # ------------------------------------------------------------------
    # 2a. Chinese Abstract (Comment #6: Sim-to-Real shift + real world <-> SUMO proxy; Comment #1: what IQL initializes; figure count 42)
    ab_cn = read("frontmatter/abstract_cn.tex")
    ab_cn = must_replace(
        ab_cn,
        "然而，考虑到公交运营的安全性与服务连续性要求，本文不在实车运营中直接开展策略在线试错；而在自建简易仿真（以下简称简易仿真）中训练的深度强化学习策略迁移至以实际城市走廊为背景构建的高保真微观交通仿真（SUMO）环境时，面临车队异质性与价值过估计、非平稳客流冲击外推失稳以及跨保真动力学偏移与标定失配等核心难题。面向“从仿真到现实”的工程应用需求，本文围绕目标域历史数据是否可得、运行环境是否平稳以及源域简易仿真的标定程度，依托双向单线路及长沙市6条双向骨干公交线路共线走廊（12个运营方向、353个分方向停靠站、75个共用走廊站及389个计划班次）开展系统研究，以SUMO微观仿真作为高保真目标检验代理，主要研究工作与成果如下：",
        "然而，考虑到真实城市公交运营对安全性与服务连续性的严格要求，深度强化学习策略无法在实车运行中直接开展在线试错，必须依托事件驱动的自建简易仿真（以下简称简易仿真，作为源域）完成大规模训练，再迁移部署至真实运行环境；由此必然面临从仿真到现实（Sim-to-Real）的分布偏移与保真度鸿沟，具体表现为车队异质性与价值过估计、非平稳客流冲击下的分布外策略失稳，以及源域与目标域之间的跨保真动力学偏移与参数标定失配等核心难题。为安全、可控地检验策略向现实运营的迁移效能，本文采用基于真实路网拓扑、信号配时与客流资料构建的高保真微观交通仿真软件SUMO作为真实城市公交运行环境的代理目标域，围绕目标域历史数据是否可得、运行环境是否平稳以及源域简易仿真的标定程度，依托双向单线路及长沙市6条双向骨干公交线路共线走廊（12个运营方向、353个分方向停靠站、75个共用走廊站及389个计划班次）开展系统研究，主要研究工作与成果如下：",
        "abstract_cn intro",
    )
    ab_cn = must_replace(
        ab_cn,
        "结合隐式Q学习（IQL）离线预训练与双判别器双侧截断条件转移比率加权进行双域混合训练。",
        "先在目标域离线数据上通过隐式Q学习（IQL）离线预训练初始化策略网络、双动作价值网络与状态价值基准，再结合双判别器双侧截断条件转移比率加权开展双域混合训练。",
        "abstract_cn ch5 init",
    )
    ab_cn = must_replace(ab_cn, "图50幅，表58个，参考文献221篇", "图42幅，表58个，参考文献221篇", "abstract_cn fig count")
    write("frontmatter/abstract_cn.tex", ab_cn)

    # 2b. English Abstract (mirror Comment #6 & Comment #1)
    ab_en = read("frontmatter/abstract_en.tex")
    ab_en = must_replace(
        ab_en,
        "However, given safety and service-continuity requirements in transit operations, this dissertation does not conduct live online trial-and-error on real vehicles. Meanwhile, deep reinforcement learning (RL) policies trained in an in-house simplified simulator suffer degradation when transferred to high-fidelity microscopic traffic simulation (SUMO) built on real urban corridors due to fleet heterogeneity, value overestimation, non-stationary demand shocks, and cross-fidelity dynamics mismatch. Targeting practical simulation-to-reality deployment, this dissertation systematically investigates holding control across varying target-data availability, environmental stationarity, and source-simulator calibration fidelity on a bidirectional single line and a six-line arterial bus corridor in Changsha (12 service directions, 353 directional stops, 75 shared corridor stops, and 389 scheduled trips), using SUMO as a high-fidelity target evaluation proxy.",
        "However, strict safety and service-continuity requirements prohibit direct online trial-and-error of deep reinforcement learning (RL) policies on real urban bus fleets. Policies must instead be trained in a fast, event-driven in-house simplified simulator (source domain) before deployment, inevitably encountering simulation-to-reality (Sim-to-Real) distribution shift and fidelity gaps—manifested in fleet heterogeneity and action-value overestimation, out-of-distribution (OOD) extrapolation instability under non-stationary shocks, and cross-fidelity dynamics shift under imperfect calibration. To evaluate real-world transfer safely and reproducibly, this dissertation adopts the high-fidelity microscopic traffic simulator SUMO—calibrated with real urban road topology, signal timing, and passenger demand—as a high-fidelity proxy for the real-world target bus operating environment. Organized by target-data availability, environmental stationarity, and source calibration fidelity, this dissertation conducts systematic studies on a bidirectional single line and a six-line arterial bus corridor in Changsha (12 service directions, 353 directional stops, 75 shared corridor stops, and 389 scheduled trips).",
        "abstract_en intro",
    )
    ab_en = must_replace(
        ab_en,
        "Implicit Q-Learning (IQL) pretraining, and dual-classifier two-sided clipped importance weighting",
        "Implicit Q-Learning (IQL) offline pretraining to initialize the policy network, twin Q-networks, and state-value baseline, followed by dual-classifier two-sided clipped importance weighting",
        "abstract_en ch5 init",
    )
    write("frontmatter/abstract_en.tex", ab_en)

    # 2c. Chapter 1 (minimal, targeted edits preserving accepted structure)
    c1 = read("chapters/ch01_intro.tex")
    # 1.1: SUMO proxy clarity + Track Changes #1/#2 + Comment #1 + red/yellow terms
    c1 = must_replace(
        c1,
        "而微观交通仿真软件SUMO（Simulation of Urban MObility）能够精细刻画社会车辆跟驰换道、交叉口排队消散与信号相位放行等复杂交通流交互，可作为现实运营环境的高保真代理（High-Fidelity Proxy）\\cite{ref10}。",
        "而基于实际道路拓扑、交叉口信号配时与客流资料构建的微观交通仿真软件SUMO（Simulation of Urban MObility），能够精细刻画社会车辆跟驰换道、交叉口排队消散与信号相位放行等复杂交通流交互，因此本文以SUMO作为真实城市公交运行环境的高保真代理目标域（High-Fidelity Proxy）\\cite{ref10}，用以安全、可重复地检验策略从仿真向现实环境迁移的实际效能。",
        "ch01 1.1 SUMO proxy",
    )
    c1 = must_replace(
        c1,
        "策略仅能通过在简易仿真中引入动力学随机化（Domain Randomization）接触多样化的运行条件\\cite{ref11}。然而，即便客流与路况的基础统计分布保持平稳，逐站决策中连续运行状态的方差仍会随日常运营进程累积放大，使SAC类算法的自举（Bootstrapping）价值目标受到环境偶然随机噪声的严重污染，并在训练样本稀疏的状态—动作区域产生显著的认知高估偏差。第3章据此研究融合类别嵌入车队经验共享与双重不确定性正则的鲁棒集成强化学习方法（RE-SAC）",
        "策略仅能通过在简易仿真中引入域随机化（Domain Randomization）接触多样化的运行条件\\cite{ref11}。然而，即便客流与路况的基础统计分布保持平稳，逐站决策中连续运行状态的方差仍会随日常运营进程累积放大，使SAC类算法的时序差分自举（Bootstrapping，即利用当前价值估计更新目标）价值目标受到环境偶然随机噪声的严重污染，并在训练样本稀疏的状态-动作区域产生显著的认知高估偏差。第3章据此研究融合类别嵌入车队经验共享与双重不确定性正则的鲁棒集成柔性执行者-评论家方法（RE-SAC）",
        "ch01 1.1 item1",
    )
    c1 = must_replace(
        c1,
        "第4章据此研究结合近期统计反馈调节（BAPR）与软符号雅可比导数约束（CS-BAPR）的非平稳适应方法，兼顾历史经验的动态取舍与分布外状态的响应稳定性。",
        "第4章据此提出贝叶斯遗忘分段鲁棒强化学习方法（BAPR，引入近期统计反馈调节）及其条件符号扩展方法（CS-BAPR，引入软符号雅可比导数约束），兼顾历史经验的动态取舍与分布外状态的响应稳定性。",
        "ch01 1.1 item2",
    )
    c1 = must_replace(
        c1,
        "第5章在混合离线—在线强化学习框架H2O与H2O+\\cite{ref12,ref13}的基础上，构建“目标域离线数据初始化＋简易仿真在线续训＋两域样本混合回放”的公交跨保真训练流程",
        "第5章在混合离线-在线强化学习框架H2O与H2O+\\cite{ref12,ref13}的基础上，构建“基于目标域离线数据的隐式Q学习（IQL）预训练初始化（初始化策略网络、双动作价值网络与状态价值基准）＋简易仿真在线续训＋两域样本混合回放”的公交跨保真训练流程",
        "ch01 1.1 item3",
    )
    # 1.3: Comment #2 explicit Research Objective vs Research Content + Track Change #3 + remove L183
    c1 = must_replace(
        c1,
        "\\section{研究目标与内容}\n\n本文以双向发车、按时刻表排班运行的城市公交车队为研究对象，聚焦沿线每个站点均可实施附加驻站的在途协同控制问题：在保持既定线路走向、班次时刻表与车辆跨班次周转安排不变的前提下，以车辆到站完成必要上下客服务后的附加驻站时长（$0\\sim60$秒）为唯一控制决策变量，分别以改善车头时距规律性和降低乘客广义时间成本（定义为两倍候车时间与一倍车内时间之和，按规定评价时域内进入系统的全部出行乘客人均统计）为优化目标，综合采用计划间隔偏差、前后车头时距不均衡度与人均广义时间成本等指标全面评价控制效能。全文沿“目标域运行数据可得性与简易仿真标定可信度”这一核心轴线递进展开，各研究章节保持统一的驻站控制物理内核，依次放宽环境假设并拓展可用数据条件，具体开展以下四个方面的研究工作：",
        "\\section{研究目标与内容}\n\n\\textbf{研究目标：}面向双向发车、按既定时刻表排班并执行车辆跨班次周转的城市公交走廊，针对深度强化学习驻站策略“难以在实车中直接试错、从简易仿真向高保真现实代理环境（SUMO）迁移存在分布偏移”的核心工程难题，本文旨在建立一套沿“目标域数据可得性与简易仿真标定可信度”逐层递进的公交逐站动态驻站控制方法体系。在保持线路走向、发车时刻表与周转排班不变、仅以车辆完成上下客后的附加驻站时长（$0\\sim60$秒）为控制变量的前提下，力求在平稳随机波动、非平稳客流冲击、跨保真微观动力学差异及持续参数标定偏差四类递进条件下，持续抑制串车传播、稳定车头时距规律性并降低全系统乘客广义时间成本（定义为两倍候车时间与一倍车内时间之和，按评价时域内全部出发乘客人均统计）。\n\n\\textbf{研究内容：}围绕上述研究目标，全文保持统一的事件驱动驻站控制物理内核，依次放宽环境平稳性与仿真标定假设、拓展目标域离线数据的利用方式，具体开展以下四个方面的研究工作：",
        "ch01 1.3 objective",
    )
    c1 = must_replace(
        c1,
        "解决过时历史经验误导价值更新以及极端分布外状态下策略输出失真的问题。",
        "解决过时历史经验误导价值更新以及分布外（Out-of-Distribution，OOD）状态下策略输出失真的问题。",
        "ch01 1.3 item2 ood",
    )
    c1 = must_replace(
        c1,
        "并利用SINDy按线路方向提取短期代价多项式参考模型",
        "并利用非线性动力系统稀疏辨识（SINDy）按线路方向提取短期代价多项式参考模型",
        "ch01 1.3 item2 sindy",
    )
    c1 = must_replace(
        c1,
        "针对已获得目标域（SUMO高保真代理）固定历史离线数据、且简易仿真经参数标定与目标域足够接近的条件，解决纯离线强化学习受制于未覆盖动作高估、而高保真目标域又难以支撑大规模在线试错的两难问题。首先开展简易仿真与SUMO在自然运行与多策略驻站响应下的双层标定检验；进而设置递进实证体系：先导微调对照在18,000秒多线路SUMO环境中对比纯离线学习（BC、CQL、纯离线RE-SAC）与允许追加30,000次目标域在线交互的微调方法（WSRL、RLPD），探明固定目标数据的支撑能力与在线交互的计算代价；跨保真主验证在24,000秒完整运营场景中，基于H2O/H2O+框架\\cite{ref12,ref13}构建“固定目标域数据IQL离线初始化＋简易仿真预热与在线采样＋源与目标数据等量混合回放更新”的跨保真训练流程\\cite{ref181}。",
        "针对已获得目标域（SUMO高保真微观交通仿真代理环境）固定历史离线数据、且简易仿真经参数标定与目标域足够接近的条件，解决纯离线强化学习受制于未覆盖动作高估、而高保真目标域又难以支撑大规模在线试错的两难问题。首先定量刻画简易仿真与SUMO在自然运行与多策略驻站响应下的十维微观-宏观保真度差异；进而设置递进实证体系：先导微调对照在18,000秒多线路SUMO环境中对比纯离线学习（BC、CQL、纯离线RE-SAC）与允许追加30,000次目标域在线交互的微调方法（WSRL、RLPD），探明固定目标数据的支撑能力与在线交互的计算代价；跨保真主验证在24,000秒完整运营场景中，基于H2O/H2O+框架\\cite{ref12,ref13}构建“固定目标域数据隐式Q学习（IQL）离线预训练初始化（初始化策略网络、双动作价值网络与状态价值基准）＋简易仿真预热与在线采样＋源与目标数据等量混合回放更新”的跨保真训练流程\\cite{ref181}。",
        "ch01 1.3 item3",
    )
    # Delete 1.3 last paragraph (Sim-to-Real gap moved organically into Ch 5; paper publication mapping deleted per Comment #8!)
    c1_old_tail = (
        "\n此外，既有跨环境公交强化学习研究多停留在定性指出“简易仿真与微观交通仿真存在保真度鸿沟”，"
        "较少从站间道路运行时间、基础上下客停站耗时、到站车头时距分布距离（Kolmogorov–Smirnov统计量与一阶Wasserstein距离）"
        "及全走廊出行完成率等维度定量刻画简易仿真与SUMO的结构差异，亦缺乏在客流需求、站间旅行时间及四因素联合偏离"
        "1\\%、2\\%、5\\%、10\\%、15\\%、20\\%、50\\%乃至75\\%等多梯度失配条件下，对跨保真策略相对于源域SAC和同条件纯离线强化学习策略的收益保持率开展系统评测"
        "（关于在SUMO目标域内纯离线学习与直接追加在线微调的收益—代价权衡，作者前期先导工作\\cite{ref204}已在18,000 s多线路场景中开展了系统比较）。"
        "上述研究空白构成了本文第3章至第6章递进展开的切入点；其中，第3章车队类别共享表征与双向单线路驻站控制基础建模部分已发表于"
        "《Transportation Safety and Environment》（2026，Vol. 8, No. 2）\\cite{ref89}，双重不确定性集成正则（RE-SAC）方法形成预印本\\cite{ref120}，"
        "长沙6线走廊扩展对比、SUMO跨平台部署验证与双尺度边界复评对照（对应录用待刊论文\\cite{ref6}）均为本论文扩展完善内容；"
        "第4章对应预印本\\cite{ref133,ref143}，第5章18,000 s离线与在线微调先导对照发表于《Transportation Safety and Environment》（2026: tdag059）\\cite{ref204}、"
        "24,000 s公交H2O+跨保真混合训练主方法对应在审研究稿\\cite{ref181}，第6章模型修正世界模型成果对应预印本\\cite{ref203}。\n"
    )
    c1 = must_replace(c1, c1_old_tail, "\n", "ch01 1.3 remove last para")
    c1 = must_replace(
        c1,
        "建立“IQL离线初始化＋简易仿真预热采样＋双域样本混合回放更新”的公交跨保真训练流程",
        "建立“隐式Q学习（IQL）离线初始化策略与价值网络＋简易仿真预热采样＋双域样本混合回放更新”的公交跨保真训练流程",
        "ch01 1.4 item3",
    )
    c1 = must_replace(
        c1,
        "构建融合IQL离线初始化与简易仿真混合续训的公交跨保真训练流程",
        "构建融合隐式Q学习（IQL）离线初始化策略与价值网络及简易仿真混合续训的公交跨保真训练流程",
        "ch01 1.5 ch5",
    )
    write("chapters/ch01_intro.tex", c1)

    # 2d. Chapter 5 opening mini-abstract + Section 5.1 (Comment #7 & #1: Sim-to-Real gap + Ch 5 & Ch 6 role + what IQL initializes)
    c5 = read("chapters/ch05_h2oplus.tex")
    c5 = must_replace(
        c5,
        "本章面向已积累目标域固定历史离线日志、但禁止新增目标域在线试错的跨保真迁移条件，先从十个微观与宏观维度定量刻画简易仿真与SUMO之间的动力学差异，再提出面向同时到站车组的混合离线—在线控制方法（公交H2O+），并在多梯度参数偏差下检验其适用范围。",
        "第3章与第4章在无目标域训练数据条件下提升了策略的抗随机波动与非平稳冲击能力，但当简易仿真中训练的策略部署至以真实城市路网构建的高保真微观交通仿真（SUMO，作为现实运行环境代理）时，仍面临从仿真到现实（Sim-to-Real）的分布偏移与保真度鸿沟。既有跨环境公交强化学习研究多停留在定性指出这一保真度差异，既缺乏微观与宏观维度的定量刻画，也缺少多梯度参数失配下的系统迁移评测。为此，本文第5章与第6章专门聚焦于利用目标域固定历史离线日志破解Sim-to-Real分布偏移难题：本章面向简易仿真经标定与目标域较为接近的条件，先从站间道路运行时间、基础停站耗时、到站车头时距分布距离（Kolmogorov–Smirnov统计量与一阶Wasserstein距离）及全走廊出行完成率等十个微观-宏观维度定量刻画简易仿真与SUMO的保真度鸿沟，再提出面向同时到站车组的混合离线-在线控制方法（公交H2O+）——利用隐式Q学习（IQL）在目标域离线数据上预先初始化策略网络、双动作价值网络与状态价值基准，进而结合简易仿真在线交互开展双域混合续训，并在多梯度参数偏差下定量界定无模型混合回放的适用边界，为第6章严重失配下的世界模型显式修正奠定基准。",
        "ch05 opening mini-abstract",
    )
    c5 = must_replace(
        c5,
        "融合全量离线库50k步隐式Q学习（IQL）预训练、混合后继价值目标与含相对步长特征的双边截断双判别器重要性加权",
        "融合全量离线库50,000步隐式Q学习（IQL）离线预训练（初始化策略网络$\\pi_{\\theta}$、双动作价值网络$Q_{\\phi_{1}},Q_{\\phi_{2}}$与状态价值基准$V_{\\nu}$）、混合后继价值目标与含相对步长特征的双边截断双判别器重要性加权",
        "ch05 5.1 init clarity",
    )
    write("chapters/ch05_h2oplus.tex", c5)

    # ------------------------------------------------------------------
    # 3. Global Terminology Unification across ALL .tex files (51 red/yellow marks)
    # ------------------------------------------------------------------
    global_subs = [
        ("动力学随机化", "域随机化"),
        ("极端分布外", "分布外"),
        ("基于模型修正的世界模型方法（MC-WM）", "模型修正世界模型方法（MC-WM）"),
        ("条件符号增强方法（CS-BAPR）", "条件符号扩展方法（CS-BAPR）"),
        ("贝叶斯遗忘分段鲁棒方法（BAPR）", "贝叶斯遗忘分段鲁棒强化学习方法（BAPR）"),
        ("在线系统辨识方法（如UP-OSI", "通用策略与在线系统辨识方法（如UP-OSI"),
        ("在线系统辨识（UP-OSI", "通用策略与在线系统辨识（UP-OSI"),
        ("状态—动作", "状态-动作"),
        ("离线—在线", "离线-在线"),
        ("下一车组车辆", "下一到站车组车辆"),
        ("下一到达车组", "下一到站车组"),
    ]
    term_hits = 0
    for tf in sorted(ROOT.rglob("*.tex")):
        if tf.name in ("main.tex", "preamble.tex"):
            continue
        txt = tf.read_text(encoding="utf-8")
        orig = txt
        for old, new in global_subs:
            cnt = txt.count(old)
            if cnt:
                txt = txt.replace(old, new)
                term_hits += cnt
        if txt != orig:
            tf.write_text(txt, encoding="utf-8")
    print(f"[Stage1] Applied {term_hits} global terminology & hyphen consistency unifications.")

    # ------------------------------------------------------------------
    # 4. Convert ALL valid prose `图X-Y` and `表X-Y` references into live
    #    LaTeX `图\ref{fig:X-Y}` and `表\ref{tab:X-Y}` so all future
    #    pruning automatically keeps every figure/table number 100% synced!
    # ------------------------------------------------------------------
    all_fig_labels: set[str] = set()
    all_tab_labels: set[str] = set()
    for tf in ROOT.rglob("*.tex"):
        s = tf.read_text(encoding="utf-8")
        all_fig_labels.update(re.findall(r"\\label\{fig:([^}]+)\}", s))
        all_tab_labels.update(re.findall(r"\\label\{tab:([^}]+)\}", s))
    print(f"[Stage1] Active labels: {len(all_fig_labels)} figures, {len(all_tab_labels)} tables.")

    fig_ref_re = re.compile(r"图([1-7A-E]-\d+)")
    tab_ref_re = re.compile(r"表([1-7A-E]-\d+)")
    n_fref = 0
    n_tref = 0
    dangling: list[tuple[str, str]] = []

    for tf in sorted(ROOT.rglob("*.tex")):
        if tf.name in ("main.tex", "preamble.tex", "references.tex"):
            continue
        lines = tf.read_text(encoding="utf-8").splitlines()
        out_lines = []
        for ln in lines:
            # Skip comments, captions, labels, includegraphics lines
            st = ln.lstrip()
            if st.startswith("%") or "\\includegraphics" in ln:
                out_lines.append(ln)
                continue
            # Also handle range patterns like `图3-12～3-17` or `表5-9～5-10` before single replacement
            def _sub_fig(m: re.Match[str]) -> str:
                nonlocal n_fref
                fid = m.group(1)
                if fid in all_fig_labels:
                    n_fref += 1
                    return f"图\\ref{{fig:{fid}}}"
                dangling.append((tf.name, f"图{fid}"))
                return m.group(0)

            def _sub_tab(m: re.Match[str]) -> str:
                nonlocal n_tref
                tid = m.group(1)
                if tid in all_tab_labels:
                    n_tref += 1
                    return f"表\\ref{{tab:{tid}}}"
                dangling.append((tf.name, f"表{tid}"))
                return m.group(0)

            ln2 = fig_ref_re.sub(_sub_fig, ln)
            ln2 = tab_ref_re.sub(_sub_tab, ln2)
            out_lines.append(ln2)
        tf.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    print(f"[Stage1] Converted {n_fref} figure refs and {n_tref} table refs to live \\ref{{}}.")
    assert not dangling, f"Dangling figure/table references found: {dangling}"
    print("[Stage1] ZERO dangling figure/table references!")


if __name__ == "__main__":
    main()
