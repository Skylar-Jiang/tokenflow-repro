#!/usr/bin/env python3
"""Data figures of the Track A (RTX 4090) report, all in one style.

Run after build_tables.py:  python final_materials/track_a_4090/scripts/make_figures.py
Reads final_materials/track_a_4090/tables/*.csv, reproduction/results/** and (optional) ../data_raw_track_a/unpacked.
Writes figures/F##_*.png (200 dpi) and .svg. Every figure is drawn by us from our RTX 4090 data (no paper image).
"""
from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TAB = ROOT / "tables"
FIG = ROOT / "figures"
REPO = HERE.parents[2]
RES = REPO / "reproduction" / "results"
RAW = REPO.parent / "data_raw_track_a" / "unpacked"
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"], "axes.unicode_minus": False, "font.size": 10,
    "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 8.5, "xtick.labelsize": 8.5, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "svg.fonttype": "path", "figure.dpi": 100})

C = {  # one colour per system across all figures
    "sglang": "#9e9e9e", "sglang_chunked": "#5f6368", "sglang_priority": "#a1887f", "hicache_only": "#b0bec5",
    "tokenflow": "#1f77b4", "andes": "#9467bd", "andes2": "#9467bd", "tf_fix": "#ff7f0e", "tf_fix_sync": "#d62728",
    "tf_fix_hs": "#8c1d18", "tf_fix_hyst": "#2ca02c", "paper": "#000000"}
N = {  # display names
    "sglang": "SGLang", "sglang_chunked": "SGLang-chunked", "sglang_priority": "Priority-only",
    "hicache_only": "HiCache-only", "tokenflow": "官方 TokenFlow", "andes": "Andes v1*", "andes2": "Andes v2*",
    "tf_fix": "Fixed TokenFlow", "tf_fix_sync": "Fixed + Sync-Evict", "tf_fix_hs": "Fixed + Sync + Hyst",
    "tf_fix_hyst": "Fixed + Hysteresis"}
WL = {"burst_short": "Burst Short\n60 req\n512/1024", "burst_long": "Burst Long\n80 req\n1024/2048",
      "poisson2": "Poisson λ=2\n200 req", "poisson4": "Poisson λ=4\n200 req"}
WLS = ["burst_short", "burst_long", "poisson2", "poisson4"]
FOOT = "RTX 4090 · Llama-3-8B-Instruct BF16 · KV 池 ≈37k tok · 20 tok/s 读者"
MADE = []


def legends_below(fig):
    """Re-anchor every axes legend under its own axes (below tick labels), so it never covers data or labels."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for a in fig.axes:
        leg = a.get_legend()
        if leg is None:
            continue
        handles, labels = leg.legend_handles, [x.get_text() for x in leg.get_texts()]
        fs = leg.get_texts()[0].get_fontsize() if leg.get_texts() else 8
        leg.set_visible(False)
        bb = a.get_tightbbox(r).transformed(a.transAxes.inverted())
        leg.remove()
        a.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, bb.y0 - 0.02), ncol=min(len(labels), 4),
                 fontsize=fs, frameon=False, columnspacing=1.2, handlelength=1.6)


def save(fig, name, foot=FOOT, below=True):
    if below:
        legends_below(fig)
    if foot:   # place the provenance line below everything already drawn (rotated tick labels included)
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        y0 = min(a.get_tightbbox(r).transformed(fig.transFigure.inverted()).y0 for a in fig.axes)
        fig.text(0.005, y0 - 0.02, foot, fontsize=7, color="#666666", ha="left", va="top")
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    MADE.append(name)
    print("[fig]", name)


def t(name):
    return pd.read_csv(TAB / f"{name}.csv")


def bar_labels(ax, bars, fmt="{:.0f}", fs=7, rot=0):
    tops = None
    eb = getattr(bars, "errorbar", None)
    if eb is not None and eb.lines[2]:
        tops = [max(seg[0][1], seg[1][1]) for seg in eb.lines[2][0].get_segments()]
    for i, b in enumerate(bars):
        h = b.get_height()
        if not np.isfinite(h):
            continue
        y = h
        if tops is not None and i < len(tops) and np.isfinite(tops[i]) and h >= 0:
            y = max(h, tops[i])
        ax.text(b.get_x() + b.get_width() / 2, y, fmt.format(h), ha="center", va="bottom" if h >= 0 else "top",
                fontsize=fs, rotation=rot)


# ------------------------------------------------------------------------------------------------------------------
# F07  Fig. 2 motivation
# ------------------------------------------------------------------------------------------------------------------
f2 = t("T01_fig2_motivation")
fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.4))
for s, mk in (("sglang", "o"), ("sglang_chunked", "s")):
    g = f2[f2.system == s]
    ax[0].plot(g.burst, g.ttft_mean, marker=mk, color=C[s], label=f"{N[s]} 均值")
    ax[0].plot(g.burst, g.ttft_p99, marker=mk, ls="--", color=C[s], alpha=.7, label=f"{N[s]} P99")
ax[0].axhline(1.3, color="r", lw=1, ls=":")
ax[0].text(62, 3, "1.3 s 可接受阈值", color="r", fontsize=8)
ax[0].axvline(24, color="#999", lw=.8, ls=":")
ax[0].text(26, 40, "KV 池一次可容纳\n≈24 个请求", fontsize=7.5, color="#555")
ax[0].set(xlabel="突发请求数 N", ylabel="TTFT (s)", title="(a) 队头阻塞：TTFT 随突发规模增长")
ax[0].legend(fontsize=7.5, loc="upper left")
g = f2[f2.system == "sglang"]
ax[1].plot(g.burst, g.speed_mean, marker="o", color=C["sglang"], label="平均生成速度")
ax[1].plot(g.burst, g.speed_p10, marker="v", color=C["sglang"], ls="--", label="P10 生成速度")
ax[1].axhline(20, color="r", lw=1, ls=":")
ax[1].axhline(40, color="#d98", lw=1, ls=":")
ax[1].text(70, 21, "用户阅读速度 20 tok/s", color="r", fontsize=8)
ax[1].text(70, 41, "2× 阅读速度", color="#c76", fontsize=8)
ax[1].set(xlabel="突发请求数 N", ylabel="每请求生成速度 (tok/s)", ylim=(0, 60), title="(b) 运行中请求的生成速度")
ax[1].legend(fontsize=7.5, loc="lower left")
ax[2].bar(g.burst.astype(str), 100 * g.unread_at_finish, color=C["sglang"])
ax[2].set(xlabel="突发请求数 N", ylabel="生成结束时尚未被阅读的比例 (%)", ylim=(0, 80),
          title="(c) 过量生成：生成完成时仍积压在缓冲区")
bar_labels(ax[2], ax[2].patches, "{:.0f}%")
save(fig, "F07_fig2_motivation", below=False, foot=FOOT + " · 3 次重复 · 数据 r3_fig2 (job 1937248)")

# ------------------------------------------------------------------------------------------------------------------
# F08  Official TokenFlow on the controlled workloads (dedicated 4090) + paper claims
# ------------------------------------------------------------------------------------------------------------------
h = t("T03_official_table1_24gb")
systems = ["sglang", "sglang_chunked", "sglang_priority", "tokenflow"]
fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.6))
w = 0.2
x = np.arange(len(WLS))
for k, (col, title, yl) in enumerate([("eff_tput_mean", "(a) 有效吞吐 (§7.1.3)", "tok/s"),
                                      ("p50_ttft_s_mean", "(b) P50 TTFT", "s"), ("p99_ttft_s_mean", "(c) P99 TTFT", "s")]):
    for i, s in enumerate(systems):
        vals = [h[(h.workload == wl) & (h.system == s)][col].iloc[0] for wl in WLS]
        err = [h[(h.workload == wl) & (h.system == s)]["eff_tput_std"].iloc[0] for wl in WLS] if k == 0 else None
        b = ax[k].bar(x + (i - 1.5) * w, vals, w, color=C[s], label=N[s], yerr=err, capsize=2)
        if k == 0:
            bar_labels(ax[k], b, "{:.0f}", 6)
    ax[k].set_xticks(x, [WL[w_] for w_ in WLS], fontsize=8)
    ax[k].set(title=title, ylabel=yl)
ax[0].legend(ncol=2, fontsize=7.5, loc="upper right")
save(fig, "F08_official_table1_hpc", FOOT + " · 3 次重复 · 数据 hpc4090 (jobs 1907914/1912173) · "
     "官方 TokenFlow = README 配置")

# relative gains vs paper
c4 = t("T04_official_vs_paper")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
for k, (col, title, pv) in enumerate([("eff_vs_sglang", "(a) 有效吞吐相对 SGLang 的变化", {"burst": 52.9, "poisson": 82.5}),
                                       ("p99_ttft_vs_sglang", "(b) P99 TTFT 相对 SGLang 的变化", {"burst": -80.2})]):
    for i, plat in enumerate(["48GB", "24GB"]):
        g = c4[c4.platform == plat].set_index("workload").loc[WLS]
        b = ax[k].bar(x + (i - 0.5) * 0.35, g[col], 0.35, color=["#7fb3e0", "#1f77b4"][i],
                      label={"48GB": "48 GB 卡（KV 池限为 24 GB 容量）", "24GB": "24 GB 卡"}[plat])
        bar_labels(ax[k], b, "{:+.1f}%", 7)
    for wl_i, wl in enumerate(WLS):
        key = "burst" if "burst" in wl else "poisson"
        if key in pv:
            ax[k].plot([wl_i - .4, wl_i + .4], [pv[key]] * 2, color="k", ls="--", lw=1.2)
    ax[k].axhline(0, color="k", lw=.6)
    ax[k].set_xticks(x, [WL[w_] for w_ in WLS], fontsize=8)
    ax[k].set(title=title, ylabel="%")
ax[0].plot([], [], "k--", label="论文报告的最大值 (4090)")
ax[0].legend(fontsize=7.5, loc="upper left")
save(fig, "F08b_official_vs_paper", FOOT + " · 3 次重复 · 论文数值为 §7.3 文本中的“最高”值，非逐负载值")

# ------------------------------------------------------------------------------------------------------------------
# F09  Where does the official gain come from? (lab ablation)
# ------------------------------------------------------------------------------------------------------------------
lab = t("T02_official_table1_48gb")
abl = [("sglang_chunked", "SGLang-chunked"), ("hicache_only", "HiCache-only"),
       ("sglang_priority_nopreempt", "Priority 排序\n(无抢占模式)"), ("sglang_priority", "Priority-only\n(抢占模式)"),
       ("hicache_priority", "HiCache\n+Priority"), ("tokenflow", "官方 TokenFlow"), ("tokenflow_iv50", "官方 TF\nΔ=50 ticks")]
fig, ax = plt.subplots(figsize=(11.5, 3.6))
cols4 = ["#5f6368", "#b0bec5", "#d7ccc8", "#a1887f", "#80cbc4", "#1f77b4", "#64b5f6"]
for i, (s, lbl) in enumerate(abl):
    vals = []
    for wl in WLS:
        r = lab[(lab.workload == wl) & (lab.system == s)]
        vals.append(r["eff_vs_sglang_%"].iloc[0] if len(r) else np.nan)
    b = ax.bar(x + (i - 3) * 0.12, vals, 0.12, color=cols4[i], label=lbl.replace("\n", " "))
    bar_labels(ax, b, "{:+.0f}", 6)
ax.axhline(0, color="k", lw=.6)
ax.set_xticks(x, [WL[w_] for w_ in WLS], fontsize=8)
ax.set(ylabel="有效吞吐相对 SGLang (%)", title="官方 TokenFlow 的收益来源：只有 SGLang 优先级抢占模式能复现全部突发收益")
ax.legend(ncol=4, fontsize=7.5, loc="upper right")
save(fig, "F09_official_gain_source", FOOT + " · 48 GB 卡（KV 池限为 24 GB 容量）· 3 次重复 · 数据 stage4 summary_stage4_all")

# ------------------------------------------------------------------------------------------------------------------
# F10  BurstGPT 180 s official systems + queue timelines
# ------------------------------------------------------------------------------------------------------------------
bg = t("T06_burstgpt180_official")
fig, ax = plt.subplots(1, 3, figsize=(14.5, 3.8), gridspec_kw={"width_ratios": [1.1, 1, 1], "wspace": 0.42})
sysb = ["sglang", "sglang_chunked", "sglang_priority", "tokenflow", "andes2"]
for i, s in enumerate(sysb):
    vals, err = [], []
    for wl in ["burst_winA_p180", "burst_winB_p180"]:
        r = bg[(bg.workload == wl) & (bg.system == s) & bg.set.str.startswith("formal")]
        vals.append(r.eff.iloc[0]); err.append(r.eff_sd.iloc[0])
    b = ax[0].bar(np.arange(2) + (i - 2) * 0.16, vals, 0.16, yerr=err, capsize=2, color=C[s], label=N[s])
    bar_labels(ax[0], b, "{:.0f}", 6)
ax[0].set_xticks([0, 1], ["窗口 A（长回答, 61 req）", "窗口 B（短回答, 448 req）"], fontsize=8)
ax[0].set(ylabel="有效吞吐 (tok/s)", title="(a) BurstGPT 180 s，原始时间轴")
ax[0].legend(fontsize=7, ncol=2)
for k, (sysn, lab_) in enumerate([("sglang_chunked", "SGLang-chunked"), ("tokenflow", "官方 TokenFlow")]):
    p = RES / "hpc_burst" / "analysis" / f"timeline_burst_winB_p180__{sysn}__r0.csv"
    d = pd.read_csv(p)
    a = ax[1 + k]
    a.plot(d.t, d.running, color="#2a7", label="运行中请求")
    a.plot(d.t, d.waiting, color="#c33", label="等待队列")
    a2 = a.twinx()
    a2.plot(d.t, d.token_usage, color="#888", lw=.8, alpha=.7)
    a2.set_ylim(0, 1.05); a2.set_ylabel("KV 占用率", color="#888")
    a.set(xlabel="时间 (s)", ylabel="请求数", title=f"({'bc'[k]}) 窗口 B 队列：{lab_}")
    a.legend(fontsize=7, loc="upper left")
save(fig, "F10_burstgpt180_official", FOOT + " · 3 次重复（时间线为 rep0）· 数据 hpc_burst · Andes v2 为队友移植版")

# ------------------------------------------------------------------------------------------------------------------
# F11  20-minute BurstGPT, waiting / running (paper Fig. 14/15 analogue), fix set (one node)
# ------------------------------------------------------------------------------------------------------------------
sys20 = ["sglang_chunked", "tokenflow", "tf_fix", "tf_fix_sync"]
fig, ax = plt.subplots(2, 1, figsize=(12.5, 5.2), sharex=True)
for s in sys20:
    d = pd.read_csv(RES / "r3_burst20fix" / f"timeline_burst_winB_20m__{s}__r0.csv")
    d = d.set_index("t").rolling(10, min_periods=1).mean().reset_index()
    ax[0].plot(d.t, d.waiting, color=C[s], lw=1, label=N[s])
    ax[1].plot(d.t, d.running, color=C[s], lw=1, label=N[s])
ax[0].set(ylabel="排队请求数（10 s 平滑）", title="BurstGPT 窗口 B 20 分钟回放：(a) 排队请求（对应论文 Fig.14）")
ax[1].set(ylabel="运行中请求数（10 s 平滑）", xlabel="时间 (s)", title="(b) 运行中请求（对应论文 Fig.15）")
ax[1].legend(ncol=4, fontsize=8)
save(fig, "F11_burstgpt20min_timeline", FOOT + " · 同一台机器 · 每系统 1 次 20 分钟回放 · 数据 r3_burst20fix (job 1944399)")

# ------------------------------------------------------------------------------------------------------------------
# F12  Fig. 6 directed test: late-request TTFT, official vs fixed
# ------------------------------------------------------------------------------------------------------------------
p0 = t("T08a_fig6_official")
fx = t("T08b_fig6_fixed")
fig, ax = plt.subplots(1, 2, figsize=(12.5, 3.6), gridspec_kw={"width_ratios": [1.5, 1]})
offs = ["sglang", "priority", "tf", "tf_iv50", "tf_wall", "tf_sync", "tf_trackb", "andes", "tf_diag"]
offl = ["SGLang", "Priority", "官方 TF", "TF Δ50", "TF 墙钟", "TF+SyncCache", "队友改编 TF", "Andes v1*", "诊断:prio=-buf"]
cl = ["#9e9e9e", "#a1887f", "#1f77b4", "#4a90c8", "#6aa6d6", "#2b5f8a", "#5c9bd1", "#9467bd", "#bbbbbb"]
for j, cap in enumerate(["count", "memtight"]):
    vals = []
    for s in offs:
        r = p0[(p0.cap == cap) & (p0.system == s)]
        vals.append(r.late_ttft_mean.iloc[0] if len(r) else np.nan)
    b = ax[0].bar(np.arange(len(offs)) + (j - .5) * .4, vals, .4, color=cl, alpha=[1, .55][j],
                  edgecolor="k" if j else None, hatch="//" if j else None)
    bar_labels(ax[0], b, "{:.1f}", 6)
ax[0].set_xticks(np.arange(len(offs)), offl, rotation=30, fontsize=7.5, ha="right")
ax[0].set(ylabel="后到请求平均 TTFT (s)", title="(a) 官方代码：count 限制(实心) / memtight(斜线)，0 次缓冲区驱动抢占")
mt = fx[(fx.cap == "memtight")]
cnt = fx[(fx.cap == "count")]
items = [("SGLang", mt[mt.system == "sglang"]), ("Fixed TF", mt[mt.system == "tf_fix"]),
         ("Fixed 无 offload", mt[mt.system == "tf_fix_nooff"]), ("Fixed 无 KV 插入", mt[mt.system == "tf_fix_noinsert"]),
         ("Fixed+Sync", mt[mt.system == "tf_fix_sync"]), ("Fixed+写回", mt[mt.system == "tf_fix_wb"])]
cc = ["#9e9e9e", "#ff7f0e", "#ffbb78", "#f5a35c", "#d62728", "#e377c2"]
b = ax[1].bar(range(len(items)), [r.late_ttft_mean.iloc[0] for _, r in items], color=cc,
              yerr=None)
bar_labels(ax[1], b, "{:.2f}", 7)
ax[1].set_xticks(range(len(items)), [k for k, _ in items], rotation=30, fontsize=7.5, ha="right")
ax[1].set(ylabel="后到请求平均 TTFT (s)", title="(b) Fixed TokenFlow，memtight（KV 11k tok）")
save(fig, "F12_fig6_late_ttft", "RTX 4090 · Llama-3-8B · 定向测试：8 个请求 t=0 + 8 个请求 t=12 s · 3 次重复 · "
     "(a) 48 GB 卡 (p0_fig6)，(b) 24 GB 卡 (r3_fig6_v4, I12 树)")

# ------------------------------------------------------------------------------------------------------------------
# F14  consumption rates (Fig. 20) and F15 mixed rates (Fig. 19)
# ------------------------------------------------------------------------------------------------------------------
r = t("T09a_rates")
fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.4))
for k, (setname, base, tf, title) in enumerate([("official (48GB)", "sglang", "tokenflow", "(a) 官方 TokenFlow vs SGLang（48 GB 卡）"),
                                                 ("fix", "sglang_chunked", "tf_fix", "(b) Fixed TokenFlow vs SGLang-chunked（24 GB 卡）")]):
    g = r[r.set.str.startswith(setname)]
    for i, s in enumerate([base, tf]):
        gg = g[g.system == s].sort_values("rate")
        b = ax[k].bar(np.arange(3) + (i - .5) * .35, gg.eff, .35, yerr=gg.eff_sd, capsize=2, color=C[s], label=N[s])
    gg = g[g.system == tf].sort_values("rate")
    for j, (_, rr) in enumerate(gg.iterrows()):
        ax[k].text(j + .17, rr.eff * 1.02, f"{rr['gain_%']:+.0f}%", ha="center", fontsize=8, color=C[tf])
    ax[k].set_xticks(range(3), ["20 tok/s", "25 tok/s", "30 tok/s"])
    ax[k].set(ylabel="有效吞吐 (tok/s)", title=title)
    ax[k].legend(fontsize=8)
ax[0].text(0.5, 0.97, "论文报告：+53.7% / +48.7% / +52.9%", transform=ax[0].transAxes, fontsize=8, ha="center", va="top")
for a_ in ax:
    a_.set_ylim(top=a_.get_ylim()[1] * 1.12)
save(fig, "F14_rates_fig20", FOOT.replace(" · 20 tok/s 读者", "") + " · Burst Short · 3 次重复 · (b) 20 tok/s 点来自 r3_p1b2，25/30 来自 r3_rates2（不同机器）")

mx = t("T09c_mixed_fix")
f19 = t("T09b_fig19_official")
fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.4))
for i, s in enumerate(["sglang_chunked", "tokenflow", "tokenflow_trackb"]):
    g = f19[f19.system == s].sort_values("output_speed")
    ax[0].bar(np.arange(2) + (i - 1) * .27, g.ttft_mean, .27, color=[C["sglang_chunked"], C["tokenflow"], "#5c9bd1"][i],
              label={"tokenflow_trackb": "队友改编 TF"}.get(s, N.get(s, s)))
    for j, (_, rr) in enumerate(g.iterrows()):
        ax[0].text(j + (i - 1) * .27, rr.ttft_mean + .3, f"rebuf\n{rr.rebuffer_s_mean:.2f}s", ha="center", fontsize=6)
ax[0].set_xticks([0, 1], ["15 tok/s 类 (40%)", "20 tok/s 类 (60%)"])
ax[0].set(ylabel="平均 TTFT (s)", title="(a) 官方系统：两类读者无速率区分（3 次）", ylim=(0, 20))
ax[0].legend(fontsize=7.5, loc="upper left")
for i, s in enumerate(["tf_fix", "tf_fix_sync", "tf_fix_hs"]):
    vals = [mx[mx.system == f"{s}:mixed15x20@15"].eff_tput.iloc[0], mx[mx.system == f"{s}:mixed15x20@20"].eff_tput.iloc[0],
            mx[mx.system == f"{s}:mixed15x20"].eff_tput.iloc[0]]
    b = ax[1].bar(np.arange(3) + (i - 1) * .27, vals, .27, color=C[s], label=N[s])
    bar_labels(ax[1], b, "{:.0f}", 6)
ax[1].set_xticks(range(3), ["15 tok/s 类", "20 tok/s 类", "总计"])
ax[1].set(ylabel="有效吞吐 (tok/s)", title="(b) Fixed TokenFlow 变体（50%/50%，2 次，I12 树）")
ax[1].legend(fontsize=7.5)
save(fig, "F15_mixed_rates_fig19", FOOT.replace(" · 20 tok/s 读者", "") + " · Burst Short 混合消费速率 · 数据 hpc_p2 / r3_innov_burst2")

# ------------------------------------------------------------------------------------------------------------------
# F16  Table 2: paper vs official-tree vs fixed tree
# ------------------------------------------------------------------------------------------------------------------
pt2 = t("T10c_table2_paper")
o2 = t("T10a_table2_official")
f2t = t("T10b_table2_fixed")
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
vars_ = ["w/o offload", "w/o write-through", "w/o load-evict overlap"]
vl = ["无 CPU Offload", "无 Write-through\n(写回)", "无 Load–Evict\nOverlap"]
pv = [pt2[pt2.variant == v]["paper_completion_vs_full_%"].iloc[0] for v in vars_]
b = ax[0].bar(range(3), pv, color="#444")
bar_labels(ax[0], b, "{:+.0f}%", 8)
ax[0].set_xticks(range(3), vl, fontsize=8)
ax[0].set(ylabel="完成时间相对 Full 的变化 (%)", title="(a) 论文 Table 2（完成时间, 4090(b)）", ylim=(-10, 105))
om = {"w/o offload": "t2_nooffload", "w/o write-through": "t2_nowritethrough", "w/o load-evict overlap": "t2_nooverlap"}
for i, plat in enumerate(["24GB", "48GB"]):
    g = o2[o2.platform.str.startswith(plat)]
    vals = [g[g.system == om[v]]["completion_vs_full_%"].iloc[0] for v in vars_]
    b = ax[1].bar(np.arange(3) + (i - .5) * .35, vals, .35, color=["#1f77b4", "#9cc3e5"][i],
                  label={"24GB": "24 GB 卡", "48GB": "48 GB 卡"}[plat])
    bar_labels(ax[1], b, "{:+.1f}%", 7)
ax[1].axhline(0, color="k", lw=.6)
ax[1].set_xticks(range(3), vl, fontsize=8)
ax[1].set(ylabel="完成时间相对 Full (%)", title="(b) 论文式 TokenFlow（队友改编树 + 消融开关）", ylim=(-10, 105))
ax[1].legend(fontsize=7.5)
fm = {"w/o offload": "w/o offload", "w/o write-through": "write-back (w/o write-through)",
      "w/o load-evict overlap": "w/o load-evict overlap"}
for i, wl in enumerate(["burst_short", "burst_long"]):
    g = f2t[f2t.workload == wl]
    ve = [g[g.variant == fm[v]].eff_vs_full_pct.iloc[0] for v in vars_]
    vc = [g[g.variant == fm[v]].completion_vs_full_pct.iloc[0] for v in vars_]
    b = ax[2].bar(np.arange(3) + (i - .5) * .35, ve, .35, color=["#ff7f0e", "#ffbb78"][i],
                  label=f"{'Burst Short' if i == 0 else 'Burst Long'}：有效吞吐")
    bar_labels(ax[2], b, "{:+.0f}%", 7)
    ax[2].scatter(np.arange(3) + (i - .5) * .35, vc, marker="D", color="k", s=14, zorder=5,
                  label="完成时间 (◆)" if i == 0 else None)
ax[2].axhline(0, color="k", lw=.6)
ax[2].set_xticks(range(3), vl, fontsize=8)
ax[2].set(ylabel="相对 Fixed TokenFlow Full (%)", title="(c) Fixed TokenFlow（同机器 Full 参照）")
ax[2].legend(fontsize=7)
save(fig, "F16_table2_ablation", FOOT + " · 3 次重复 · (a) 论文完成时间 (b) hpc_t2 / table2_clean (c) r3_t2fix3/4, r3_t2wb5；"
     "注意 (c) 柱为有效吞吐、◆ 为完成时间，二者口径不同")

# ------------------------------------------------------------------------------------------------------------------
# F17  sensitivity: Δt and μ (fix) + Track B tree
# ------------------------------------------------------------------------------------------------------------------
s2 = t("T11b_sens_fixed")
tb = t("T11a_sens_trackb_tf")
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8), gridspec_kw={"wspace": 0.42})
for i, wl in enumerate(["burst_short", "burst_long"]):
    g = s2[s2.workload == wl].set_index("system")
    dts = [("tf_fix:dt025", .25), ("tf_fix", 1), ("tf_fix:dt4", 4)]
    ax[0].plot([d for _, d in dts], [g.loc[s, "eff_tput"] for s, _ in dts], marker="o", color=["#ff7f0e", "#b35806"][i],
               label=f"{'Short' if i == 0 else 'Long'}: 有效吞吐")
    ax0b = ax[0].twinx() if i == 0 else ax0b
    ax0b.plot([d for _, d in dts], [g.loc[s, "mean_ttft_s"] for s, _ in dts], marker="s", ls="--",
              color=["#1f77b4", "#08306b"][i], label=f"{'Short' if i == 0 else 'Long'}: 平均 TTFT")
    mus = [("tf_fix:cons05", .5), ("tf_fix", 2), ("tf_fix:cons2", 2.0001), ("tf_fix:cons4", 4)]
    ax[1].plot([m for _, m in mus], [g.loc[s, "eff_tput"] for s, _ in mus], marker="o", color=["#ff7f0e", "#b35806"][i],
               label=f"{'Short' if i == 0 else 'Long'}")
ax[0].set_xscale("log"); ax[0].set_xticks([.25, 1, 4], ["0.25", "1", "4"])
ax[0].set(xlabel="调度间隔 Δt (s)", ylabel="有效吞吐 (tok/s)", title="(a) Fixed TokenFlow：Δt（2 次）")
ax0b.set_ylabel("平均 TTFT (s)")
h0, l0 = ax[0].get_legend_handles_labels(); h1, l1 = ax0b.get_legend_handles_labels()
ax[0].legend(h0 + h1, l0 + l1, fontsize=7)
ax[1].set(xlabel="缓冲保守度 μ（μ=2 为默认，重复两次配置）", ylabel="有效吞吐 (tok/s)",
          title="(b) Fixed TokenFlow：μ", ylim=(0, 700))
ax[1].legend(fontsize=7.5)
for i, wl in enumerate(["burst_short", "burst_long"]):
    g = tb[tb.workload == wl].drop_duplicates("variant", keep="last").set_index("variant")
    ax[2].plot([0.5, 1, 1.5], [g.loc[v, "eff"] for v in ("dt500", "dt1000", "dt1500")], marker="o",
               color=["#1f77b4", "#08306b"][i], label=f"{'Short' if i == 0 else 'Long'}：Δt")
    ax[2].scatter([2.2, 2.6], [g.loc[v, "eff"] for v in ("cons2", "cons20")], marker="^", color=["#1f77b4", "#08306b"][i])
ax[2].set_xticks([.5, 1, 1.5, 2.2, 2.6], ["Δt 0.5", "1", "1.5", "cons 2", "cons 20"], fontsize=8)
ax[2].set(ylabel="有效吞吐 (tok/s)", title="(c) 论文式 TokenFlow（队友改编树，3 次）", ylim=(0, 400))
ax[2].legend(fontsize=7.5)
save(fig, "F17_sensitivity", FOOT + " · (a)(b) r3_sens2，pre-I12 树 · (c) hpc_p2")

# ------------------------------------------------------------------------------------------------------------------
# F18 overhead
# ------------------------------------------------------------------------------------------------------------------
oh = t("T12_overhead").set_index("system")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
order = ["sglang_chunked", "tokenflow", "tf_fix"]
b = ax[0].bar([N[s] for s in order], [oh.loc[s, "policy_per_busy_iteration_us"] / 1000 for s in order],
              color=[C[s] for s in order])
bar_labels(ax[0], b, "{:.2f} ms", 8)
ax[0].set(ylabel="每个忙碌调度迭代的策略开销 (ms)", title="(a) 调度策略开销（论文：0.07 → 0.4 ms）")
b = ax[1].bar([N[s] for s in order], [oh.loc[s, "policy_over_model_step_%"] for s in order], color=[C[s] for s in order])
bar_labels(ax[1], b, "{:.1f}%", 8)
ax[1].set(ylabel="占一次模型前向的比例 (%)", title="(b) 相对模型步长")
save(fig, "F18_overhead", FOOT + " · job 1937432 · 计时器开启 · burst_short+poisson4")

# ------------------------------------------------------------------------------------------------------------------
# F19 GPU physical timeline (Nsight): D2H / H2D copy kernels vs compute
# ------------------------------------------------------------------------------------------------------------------
profs = [("tffix3_tight", "Fixed TokenFlow（写穿, 默认重叠）"), ("tffix3_serial_tight", "+ 串行 KV I/O 开关（无 load–evict 重叠）"),
         ("tffix3_wb_tight", "+ 写回 (I13)")]
have = [p for p in profs if (RAW / "r3_prof" / p[0] / "prof_timeline.csv").exists()]
if have:
    fig, ax = plt.subplots(len(have), 1, figsize=(12.5, 1.9 * len(have) + .4), sharex=True)
    ax = np.atleast_1d(ax)
    for a, (p, lbl) in zip(ax, have):
        d = pd.read_csv(RAW / "r3_prof" / p / "prof_timeline.csv")
        a.fill_between(d.t_s, d.compute, step="post", color="#cfd8dc", label="计算核占用")
        a.step(d.t_s, d.xk_29, where="post", color="#d62728", lw=1, label="D2H 写 (stream 29)")
        a.step(d.t_s, d.xk_33, where="post", color="#1f77b4", lw=1, label="H2D 加载 (stream 33)")
        both = np.minimum(d.xk_29, d.xk_33)
        a.fill_between(d.t_s, both, step="post", color="#6a1b9a", alpha=.9, label="H2D ∩ D2H（同 100 ms 桶内）")
        a.set_ylim(0, 1.05); a.set_ylabel("100 ms 内占比")
        a.set_title(lbl, fontsize=9.5, loc="left")
    ax[0].legend(ncol=4, fontsize=7.5, loc="upper right")
    ax[-1].set_xlabel("时间 (s)")
    save(fig, "F19_nsys_gpu_timeline", below=False, foot="RTX 4090 · Nsight Systems 2025.5 · CUPTI GPU 时间戳（物理执行区间，非 CPU 提交）· memtight 定向测试 · "
         "job 1944396 · 100 ms 分桶；桶内重叠仅为示意，精确重叠见 T15")

# ------------------------------------------------------------------------------------------------------------------
# F20 Sync-Evict mechanism counters
# ------------------------------------------------------------------------------------------------------------------
cnt = t("T14_fix_counters")
cnt = cnt[cnt.preempt_mem >= 50]   # servers with enough memory-path preemptions
cnt["kind"] = np.where(cnt.sync_evict, "Sync-Evict 开", np.where(cnt.server.str.contains("_wb"), "写回 (无写穿锁)",
                       np.where(cnt.server.str.contains("nooffload"), "无 Offload", "Sync-Evict 关（写穿）")))
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
kinds = ["Sync-Evict 关（写穿）", "Sync-Evict 开", "写回 (无写穿锁)", "无 Offload"]
kc = ["#ff7f0e", "#d62728", "#e377c2", "#bbbbbb"]
for k, col in enumerate(["retry_admit_rate_pct", "wasted_victim_pct"]):
    for i, kd in enumerate(kinds):
        g = cnt[cnt.kind == kd]
        xs = np.full(len(g), i) + np.random.default_rng(0).uniform(-.15, .15, len(g))
        ax[k].scatter(xs, g[col], color=kc[i], s=22, alpha=.85)
        if len(g):
            ax[k].plot([i - .25, i + .25], [g[col].median()] * 2, color="k", lw=1.5)
            ax[k].text(i + .28, g[col].median(), f"中位 {g[col].median():.1f}%", fontsize=7.5, va="center")
    ax[k].set_xticks(range(len(kinds)), kinds, fontsize=8)
ax[0].set(ylabel="%", title="(a) 内存路径抢占后，立即重试即接纳成功的比例")
ax[1].set(ylabel="%", title="(b) 被抢占后“无人被接纳而被放回”的 victim 比例")
save(fig, "F20_sync_evict_counters", FOOT + " · 每点 = 一个服务器实例的累计计数（≥50 次内存路径抢占）· 43 个服务器，13 个作业 · 数据 tf_fix_trace.jsonl")

# ------------------------------------------------------------------------------------------------------------------
# F21 main controlled-workload comparison (fix set), F22 BurstGPT fix
# ------------------------------------------------------------------------------------------------------------------
t13 = t("T13_table1_fixed")
mains = [("sglang_chunked", "sglang_chunked"), ("tokenflow", "tokenflow"), ("tf_fix", "tf_fix"), ("tf_fix_sync:sync", "tf_fix_sync")]
fig, ax = plt.subplots(1, 3, figsize=(14, 3.7))
for i, (s, ck) in enumerate(mains):
    g = t13[t13.system == s].set_index("workload").loc[WLS]
    b = ax[0].bar(x + (i - 1.5) * .2, g.eff_tput, .2, yerr=g.eff_tput_sd, capsize=2, color=C[ck], label=N[ck])
    bar_labels(ax[0], b, "{:.0f}", 6)
    ax[1].bar(x + (i - 1.5) * .2, g.mean_ttft_s, .2, color=C[ck])
    ax[2].bar(x + (i - 1.5) * .2, g.rebuffer_x_chunked, .2, color=C[ck])
for a in ax:
    a.set_xticks(x, [WL[w_] for w_ in WLS], fontsize=7.5)
ax[0].set(ylabel="tok/s", title="(a) 有效吞吐")
ax[1].set(ylabel="s", title="(b) 平均 TTFT")
ax[2].set(ylabel="× SGLang-chunked", title="(c) 总重缓冲时间（相对同机器 chunked）")
ax[2].axhline(1, color="k", lw=.6)
ax[0].legend(fontsize=7.5, loc="upper left")
save(fig, "F21_table1_fixed_main", FOOT + " · 3 次重复 · chunked/Fixed/Sync 同一台机器（I12 树），官方 TF 在另一台机器上并以该机器的 chunked 为参照 · 数据 r3_table1")

wb = t("T16_winB_same_node").set_index("system")
b20 = t("T07_burstgpt20min")
b20 = b20[b20.set.str.startswith("fix")].set_index("system")
fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.5))
s3 = ["sglang_chunked", "tf_fix", "tf_fix_sync"]
s4 = ["sglang_chunked", "tokenflow", "tf_fix", "tf_fix_sync"]
for k, (col_wb, col_20, title, yl) in enumerate([("eff_tput", "eff", "(a) 有效吞吐", "tok/s"),
                                                  ("p99_ttft_s", "ttft_p99", "(b) P99 TTFT", "s"),
                                                  ("total_rebuffer_s", None, "(c) 平均每请求重缓冲", "s")]):
    v1 = [wb.loc[s, col_wb] / (448 if k == 2 else 1) for s in s3]
    b = ax[k].bar(np.arange(3) * 0 + np.arange(3) * .2 - .3, v1, .2, color=[C[s] for s in s3])
    bar_labels(ax[k], b, "{:.2f}" if k == 2 else "{:.0f}" if k == 0 else "{:.1f}", 6)
    v2 = [b20.loc[s, col_20] if col_20 else b20.loc[s, "rebuf_mean"] for s in s4]
    b = ax[k].bar(1 + np.arange(4) * .2 - .3, v2, .2, color=[C[s] for s in s4])
    bar_labels(ax[k], b, "{:.2f}" if k == 2 else "{:.0f}" if k == 0 else "{:.1f}", 6)
    ax[k].set_xticks([-0.1, 1.0], ["窗口 B 180 s\n(同机器, 3 次)", "窗口 B 20 min\n(同机器, 1 次)"], fontsize=8)
    ax[k].set(title=title, ylabel=yl)
for s in s4:
    ax[0].bar(0, 0, color=C[s], label=N[s])
ax[0].legend(fontsize=7, loc="upper left")
save(fig, "F22_burstgpt_fixed", FOOT + " · 180 s：job 1944400；20 min：job 1944399 · 数据 r3_winb_same, r3_burst20fix")

# ------------------------------------------------------------------------------------------------------------------
# F23 QoS weight sensitivity heat maps (winner per λ×μ cell at default τ) + Sync−chunked difference
# ------------------------------------------------------------------------------------------------------------------
q = t("T18_qos_grid_all")
q = q[(q.set == "table1_i12") & (q.tau1 == 0.1)]
labs = {"sglang_chunked": "chunked", "tokenflow": "官方TF", "tf_fix": "Fixed", "tf_fix_sync[sync]": "Sync",
        "tf_fix_hs[hs]": "Sync+Hyst", "tf_fix_hyst[h05]": "Hyst"}
lcol = {"chunked": C["sglang_chunked"], "官方TF": C["tokenflow"], "Fixed": C["tf_fix"], "Sync": C["tf_fix_sync"],
        "Sync+Hyst": C["tf_fix_hs"], "Hyst": C["tf_fix_hyst"]}
lams, mus = [0.0, 0.5, 1.0, 5.0], [0.0, 1.0, 5.0, 20.0]
fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
for k, wl in enumerate(WLS):
    g = q[q.workload == wl]
    a = ax[k]
    for i, lam in enumerate(lams):
        for j, mu in enumerate(mus):
            c = g[(g.lam_x == lam) & (g.mu_x == mu)]
            best = c.loc[c["mean"].idxmax()]
            name = labs[best.label]
            a.add_patch(plt.Rectangle((j, i), 1, 1, color=lcol[name], alpha=.85))
            a.text(j + .5, i + .5, f"{name}\n{best['mean']:.0f}", ha="center", va="center", fontsize=6.5, color="white")
    a.set_xlim(0, 4); a.set_ylim(0, 4)
    a.set_xticks(np.arange(4) + .5, [f"{m:g}r" for m in mus]); a.set_yticks(np.arange(4) + .5, [f"{l:g}r" for l in lams])
    a.set(xlabel="μ（重缓冲权重）", ylabel="λ（TTFT 权重）" if k == 0 else "", title=WL[wl].replace("\n", " "))
    a.grid(False)
fig.suptitle("QoS (论文 Eq. 2) 最优系统随权重变化（τ = 10%/20% L；格内为最优系统及其 QoS 值）", fontsize=11, y=1.02)
save(fig, "F23_qos_heatmap", FOOT + " · 3 次重复均值 · 数据 r3_qos/table1_i12 (scripts/qos_eq12.py) · λ, μ 以阅读速率 r 的倍数表示")

# ------------------------------------------------------------------------------------------------------------------
# F24 TTFT vs rebuffering trade-off (controlled workloads + BurstGPT)
# ------------------------------------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
for k, wl in enumerate(WLS):
    g = t13[t13.workload == wl]
    for s, ck in mains + [("tf_fix_hs:hs", "tf_fix_hs")]:
        r = g[g.system == s].iloc[0]
        ax[k].scatter(r.mean_ttft_s, r.total_rebuffer_s / 60, s=60, color=C[ck], label=N[ck], zorder=3)
        ax[k].annotate(f"{r.eff_tput:.0f}", (r.mean_ttft_s, r.total_rebuffer_s / 60), fontsize=7,
                       xytext=(4, 3), textcoords="offset points")
    ax[k].set(xlabel="平均 TTFT (s)", ylabel="总重缓冲 (min)" if k == 0 else "", title=WL[wl].replace("\n", " "))
ax[0].legend(fontsize=7)
save(fig, "F24_ttft_rebuffer_tradeoff", FOOT + " · 点旁数字 = 有效吞吐 (tok/s) · 3 次重复 · 数据 T13")

# ------------------------------------------------------------------------------------------------------------------
# F25 innovation calibration
# ------------------------------------------------------------------------------------------------------------------
cal = t("T17_innovation_calibration")
fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
lbls = ["Fixed TF", "Hyst 0.5", "Hyst 1.0", "Cost-aware", "Cooldown 5s", "MinRun 3s", "组合", "Sync-Evict"]
cc = ["#ff7f0e", "#2ca02c", "#55b755", "#17becf", "#8c564b", "#bcbd22", "#7f7f7f", "#d62728"]
for k, (col, title) in enumerate([("preemptions_per_rep", "(a) 每次实验抢占次数"), ("h2d_ktokens_per_rep", "(b) H2D 恢复流量 (k tok)"),
                                   ("late_ttft_mean_s", "(c) 后到请求平均 TTFT (s)")]):
    b = ax[k].bar(range(len(cal)), cal[col], color=cc)
    bar_labels(ax[k], b, "{:.1f}", 7)
    ax[k].set_xticks(range(len(cal)), lbls, rotation=35, fontsize=7.5, ha="right")
    ax[k].set_title(title)
ax[2].set_ylim(0, 1.75)
save(fig, "F25_innovation_calibration", "RTX 4090 · Llama-3-8B · memtight 定向测试（KV 11k）· 3 次重复 · job 1937429 · pre-I11 树 · 校准实验，非正式评估 · 组合策略：victim 恢复时最小缓冲仅 3.9 s")

# ------------------------------------------------------------------------------------------------------------------
# F26 Andes vs TokenFlow (official) and the Andes v2 ping-pong
# ------------------------------------------------------------------------------------------------------------------
an = t("T05_andes_matrix")
fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.4))
for i, s in enumerate(["sglang_chunked", "andes", "tokenflow"]):
    g = an[an.system == s].set_index("workload").loc[WLS]
    b = ax[0].bar(x + (i - 1) * .27, g.eff, .27, yerr=g.eff_sd, capsize=2, color=C[s], label=N[s])
    bar_labels(ax[0], b, "{:.0f}", 6)
    ax[1].bar(x + (i - 1) * .27, g.ttft_p99, .27, color=C[s], label=N[s])
for a in ax:
    a.set_xticks(x, [WL[w_] for w_ in WLS], fontsize=7.5)
ax[0].set(ylabel="tok/s", title="(a) 有效吞吐")
ax[1].set(ylabel="s", title="(b) P99 TTFT")
ax[0].legend(fontsize=7.5, loc="upper left")
save(fig, "F26_andes", FOOT + " · 3 次重复 · Andes v1* = 队友移植版（非 Andes 作者实现）· 数据 hpc_p2/tables/andes_matrix.csv")

# ------------------------------------------------------------------------------------------------------------------
# existing figures produced earlier by the reproduction scripts (copied unchanged, prefixed E##)
# ------------------------------------------------------------------------------------------------------------------
existing = [
    ("E01_fig18_tokens_burst_short.png", RES / "r3_fig23" / "fig23_fig18_burst_short.png"),
    ("E02_fig18_tokens_burst_long.png", RES / "r3_fig23" / "fig23_fig18_burst_long.png"),
    ("E03_fig22_dt_burst_short.png", RES / "r3_fig23" / "fig23_dt_burst_short.png"),
    ("E04_fig23_cons_burst_short.png", RES / "r3_fig23" / "fig23_cons_burst_short.png"),
    ("E05_fig6_official_count.png", RES / "p0_fig6" / "fig6_timeline_count.png"),
    ("E06_fig6_official_memtight.png", RES / "p0_fig6" / "fig6_timeline_memtight.png"),
    ("E07_fig6_fixed_memtight.png", RES / "r3_fig6_v4" / "fig6_timeline_memtight.png"),
    ("E08_fig6_fixed_count.png", RES / "r3_fig6_v2" / "fig6_timeline_count.png"),
    ("E09_burstgpt20_official_timeline.png", RES / "r3_burst20" / "timeline_burst_winB_20m.png"),
    ("E10_burstgpt_winA_timeline.png", RES / "hpc_burst" / "analysis" / "timeline_burst_winA_p180.png"),
    ("E11_fig2_4090_original.png", RES / "r3_fig2" / "fig2_4090.png"),
    ("E12_stage5_trace_timeline.png", RES / "stage4" / "figures" / "timeline_burst_short_r0.png"),
    ("E13_fig22_dt_burst_long.png", RES / "r3_fig23" / "fig23_dt_burst_long.png"),
]
for dst, src in existing:
    if src.exists():
        shutil.copyfile(src, FIG / dst)
        MADE.append(dst)
print(f"{len(MADE)} figures")
