"""Schematic diagrams (F01-F06) for the Track A report.  No experimental data: these are drawings.
F03 is an illustrative toy example (hand-picked numbers), labelled as such in the figure.
Run from the repository root:  python final_materials/track_a_4090/scripts/make_diagrams.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"], "axes.unicode_minus": False})
OUT = Path(__file__).resolve().parents[1] / "figures"
OUT.mkdir(exist_ok=True)


def box(ax, x, y, w, h, text, fc="#eef3fb", ec="#1f77b4", fs=9, bold=False, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.3, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal",
            wrap=True)


def arrow(ax, p, q, text="", color="#333", fs=8, rad=0.0, ls="-", off=(0, 0.12)):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, color=color, lw=1.2, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], text, ha="center", va="bottom", fontsize=fs,
                color=color)


def canvas(w, h, xl, yl):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, xl); ax.set_ylim(0, yl); ax.axis("off")
    return fig, ax


def save(fig, name, note="示意图（非实验数据）"):
    fig.text(0.005, 0.005, note, fontsize=7, color="#777")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)
    print("[diag]", name)


# ---------------------------------------------------------------- F01 architecture
fig, ax = canvas(12, 6.2, 12, 6.2)
box(ax, 0.2, 4.6, 2.2, 1.1, "客户端\n(流式读取, 20 tok/s)", fc="#f5f5f5", ec="#666")
box(ax, 3.0, 4.3, 5.6, 1.7, "", fc="#fff8ef", ec="#ff7f0e")
ax.text(5.8, 5.8, "调度器 (SGLang Scheduler + TokenFlow 策略)", ha="center", fontsize=10, weight="bold", color="#b35a00")
box(ax, 3.2, 4.45, 1.6, 1.05, "缓冲区跟踪\nb = 已生成 − 已读", fc="#fffdf7", ec="#ff7f0e", fs=8)
box(ax, 5.0, 4.45, 1.6, 1.05, "效用/优先级\nU = v·t' + γ·φ(b)", fc="#fffdf7", ec="#ff7f0e", fs=8)
box(ax, 6.8, 4.45, 1.6, 1.05, "准入/抢占\n(工作集 W, 安全条件)", fc="#fffdf7", ec="#ff7f0e", fs=8)
box(ax, 9.2, 4.6, 2.5, 1.1, "等待队列 / 运行批\n(连续批处理, chunked prefill)", fc="#f5f5f5", ec="#666", fs=8)
box(ax, 3.0, 2.1, 3.6, 1.4, "GPU: 模型前向\n(prefill / decode)", fc="#eef3fb", ec="#1f77b4")
box(ax, 7.0, 2.1, 4.7, 1.4, "GPU KV 池 (≈37k token, 4090)\nHiRadixCache 前缀树", fc="#eef3fb", ec="#1f77b4")
box(ax, 7.0, 0.2, 4.7, 1.2, "主机 KV 缓存 (HiCache, 16–32 GiB pinned)", fc="#f1eaf7", ec="#9467bd")
arrow(ax, (2.4, 5.15), (3.0, 5.15), "请求", fs=8)
arrow(ax, (3.0, 4.75), (2.4, 4.75))
ax.text(2.7, 4.45, "token 流", ha="center", fontsize=8)
arrow(ax, (8.6, 5.15), (9.2, 5.15))
arrow(ax, (9.9, 4.6), (5.5, 3.5), rad=0.1)
ax.text(8.6, 3.65, "选出的批", fontsize=8)
arrow(ax, (6.6, 2.8), (7.0, 2.8))
arrow(ax, (8.6, 2.1), (8.6, 1.4), "D2H 卸载\n(写穿/写回, stream 29)", color="#d62728", fs=7.5, off=(-0.95, -0.25))
arrow(ax, (10.2, 1.4), (10.2, 2.1), "H2D 加载\n(逐层, stream 33)", color="#1f77b4", fs=7.5, off=(0.95, -0.25))
ax.text(0.2, 3.3, "论文贡献 = 调度器中橙色三块\n+ 与分层 KV 的协同 (§4–§5)\n\n公开代码只实现其中一部分：\n见 §2.5 与附录 A (I1–I10)",
        fontsize=8.5, color="#444", va="top")
ax.set_title("图 F01  TokenFlow 系统结构（基于 SGLang）", fontsize=11)
save(fig, "F01_architecture")

# ---------------------------------------------------------------- F02 request lifecycle
fig, ax = canvas(12, 4.6, 12, 4.6)
box(ax, 0.3, 2.0, 2.2, 1.0, "等待\n(未 prefill)", fc="#f5f5f5", ec="#666")
box(ax, 3.6, 2.0, 2.2, 1.0, "运行\n(在 decode 批中)", fc="#eef3fb", ec="#1f77b4")
box(ax, 8.2, 3.1, 2.8, 1.0, "被抢占\nKV 留在 GPU 前缀树", fc="#fff3e6", ec="#ff7f0e", fs=8.5)
box(ax, 8.2, 0.7, 2.8, 1.0, "被抢占\nKV 已卸载到主机", fc="#f1eaf7", ec="#9467bd", fs=8.5)
box(ax, 3.6, 0.1, 2.2, 0.8, "完成", fc="#eaf6ea", ec="#2ca02c")
arrow(ax, (2.5, 2.5), (3.6, 2.5), "准入 (prefill)", fs=8)
arrow(ax, (5.8, 2.85), (8.2, 3.75), "抢占：缓冲 b 大", fs=8, color="#b35a00", off=(-0.3, 0.12))
arrow(ax, (8.2, 3.35), (5.8, 2.65), "恢复：前缀命中（无 I/O）", fs=8, color="#1f77b4", off=(0.5, -0.55))
arrow(ax, (9.6, 3.1), (9.6, 1.7), "内存压力 → 驱逐 (D2H)", fs=8, color="#d62728", off=(1.15, -0.1))
arrow(ax, (8.2, 1.2), (5.8, 2.15), "恢复：H2D 加载或重算", fs=8, color="#9467bd", off=(0.2, -0.75))
arrow(ax, (4.7, 2.0), (4.7, 0.9), "生成结束", fs=8, off=(0.5, -0.1))
ax.text(0.3, 4.35, "缓冲区 b 在所有状态下都以阅读速度 r 递减；被抢占期间若 b 降到 0 即发生 rebuffer（卡顿）", fontsize=8.5,
        color="#444")
ax.set_title("图 F02  请求生命周期与 TokenFlow 抢占（Fixed TokenFlow 的实现路径）", fontsize=11)
save(fig, "F02_request_lifecycle")

# ---------------------------------------------------------------- F03 toy example
fig, axs = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
r = 20
for ax, title, sched in (
        (axs[0], "(a) FCFS：A、B 一直占用批，C 排队", [("A", 0, 6), ("B", 0, 6), ("C", 6, 10)]),
        (axs[1], "(b) 缓冲感知：A 缓冲足够（≈6 s 可读）时暂停 3 s，C 立即开始", [("A", 0, 3), ("A", 6, 9), ("B", 0, 6), ("C", 3, 7)])):
    lanes = {"A": 2, "B": 1, "C": 0}
    for name, s, e in sched:
        ax.barh(lanes[name], e - s, left=s, color={"A": "#1f77b4", "B": "#9467bd", "C": "#ff7f0e"}[name], alpha=.8, height=.55)
    ax.axvline(3, color="#999", ls=":", lw=.8)
    ax.set_yticks([0, 1, 2], ["C (t=3 到达)", "B", "A"])
    ax.set_xlabel("时间 (s)"); ax.set_title(title, fontsize=10); ax.set_xlim(0, 10); ax.set_ylim(-0.5, 2.6)
axs[0].text(6.1, 0.33, "C 首 token 在 t=6\n(TTFT 3 s)", fontsize=8, color="#b35a00")
axs[1].text(7.1, -0.1, "C 首 token 在 t≈3\n(TTFT ≈0)", fontsize=8, color="#b35a00")
axs[1].text(3.15, 1.9, "A 暂停期间读者\n消耗缓冲，不卡顿", fontsize=7.5)
fig.suptitle("图 F03  缓冲感知调度的玩具示例（批容量 2；生成 60 tok/s，读者 20 tok/s；数字为示意）", fontsize=11, y=1.02)
save(fig, "F03_toy_buffer_aware", note="示意图：手工设定的数字，非实验数据")

# ---------------------------------------------------------------- F04 hierarchical KV
fig, ax = canvas(12, 4.6, 12, 4.6)
box(ax, 0.3, 2.6, 3.2, 1.4, "GPU KV 池\n(HBM, ≈37k token = 4.5 GiB)", fc="#eef3fb", ec="#1f77b4")
box(ax, 0.3, 0.3, 3.2, 1.4, "主机 KV 缓存\n(pinned DRAM, 16–32 GiB)", fc="#f1eaf7", ec="#9467bd")
arrow(ax, (1.2, 2.6), (1.2, 1.7), "D2H", color="#d62728", fs=8, off=(-0.35, -0.1))
arrow(ax, (2.6, 1.7), (2.6, 2.6), "H2D", color="#1f77b4", fs=8, off=(0.35, -0.1))
items = [
    ("写穿 (write-through)", "token 一生成就异步写主机；驱逐时只需确认写完成。\nSGLang 默认；I/O 量大（实测 4.3× 写回）", "#d62728"),
    ("写回 (write-back)", "只有被驱逐时才写；I/O 少，但驱逐要等写完。\nSGLang 中写回路径有锁竞争 bug → I13 守卫", "#9467bd"),
    ("load–evict 重叠", "加载新请求 KV 的同时驱逐旧 KV（两条 CUDA 流）。\n论文 §5 声称的重叠；实测 10.5 ms ≈ 加载时间 5%", "#2ca02c"),
    ("SyncCache（论文 §5.2）", "限制未同步 token 数，使驱逐时间可预测。\n官方代码仅在 SGLANG_ENABLE_SYNC_CACHE=1 时启用", "#ff7f0e"),
]
for i, (h, d, c) in enumerate(items):
    y = 3.7 - i * 1.05
    ax.text(4.2, y, h, fontsize=9.5, weight="bold", color=c)
    ax.text(4.2, y - 0.5, d, fontsize=8.3, color="#333")
ax.set_title("图 F04  分层 KV 缓存与 I/O 机制", fontsize=11)
save(fig, "F04_hierarchical_kv")

# ---------------------------------------------------------------- F05 Fixed TokenFlow flow
fig, ax = canvas(12.5, 6.2, 12.5, 6.2)
steps = [
    (0.3, 5.0, "每次调度循环\nrefresh(): 墙钟更新所有\n请求缓冲 b 和效用 U", "#fff8ef", "#ff7f0e"),
    (3.6, 5.0, "工作集满？\nW_static = KV 容量 / β\n或 新请求放不下 KV", "#fff8ef", "#ff7f0e"),
    (6.9, 5.0, "选择 victim\nb 大者优先；安全条件\nb ≥ μ(t_evict+t_load+Δt)", "#fff8ef", "#ff7f0e"),
    (10.0, 5.0, "抢占 (每 Δt 至多一轮)\n锁前缀 (I11)，跳过本轮\n已准入请求 (I12)", "#fff8ef", "#ff7f0e"),
    (10.0, 2.7, "KV 插入前缀树\n(cache_preempted)\n可被后续驱逐到主机", "#eef3fb", "#1f77b4"),
    (6.9, 2.7, "Sync-Evict (本组创新)\n等待写穿事件完成\n→ 立刻可驱逐", "#fdecea", "#d62728"),
    (3.6, 2.7, "同一轮内重试准入\n新请求拿到 KV 空间", "#eef3fb", "#1f77b4"),
    (0.3, 2.7, "victim 回等待队列\n按效用排序；恢复时\n前缀命中 / H2D / 重算", "#eef3fb", "#1f77b4"),
]
for x, y, t, fc, ec in steps:
    box(ax, x, y, 2.4, 1.05, t, fc=fc, ec=ec, fs=7.8)
for a, b in (((2.7, 5.5), (3.6, 5.5)), ((6.0, 5.5), (6.9, 5.5)), ((9.3, 5.5), (10.0, 5.5)), ((11.2, 5.0), (11.2, 3.75)),
             ((10.0, 3.2), (9.3, 3.2)), ((6.9, 3.2), (6.0, 3.2)), ((3.6, 3.2), (2.7, 3.2))):
    arrow(ax, a, b)
ax.text(4.8, 4.75, "否 → 正常 FCFS 准入", fontsize=7.5, color="#666", ha="center")
ax.text(0.3, 1.7, "橙色：论文思想的实现（Eq.1 权重、Eq.3 效用、Eq.4 工作集、§4.3 安全条件），参数 Δt=1 s, γ=4, τ=2 s, α=0.25, μ=2\n"
                  "蓝色：为使抢占在 SGLang 中正确可用所做的工程修正（I11–I12，论文未描述）\n"
                  "红色：本组新增机制 Sync-Evict（论文与官方代码均无）", fontsize=8.3, color="#333", va="top")
ax.set_title("图 F05  Fixed TokenFlow 的调度路径", fontsize=11)
save(fig, "F05_fixed_tokenflow_flow")

# ---------------------------------------------------------------- F06 Sync-Evict before/after
fig, axs = plt.subplots(1, 2, figsize=(12, 3.4), sharey=True)
for ax, title, segs, res in (
        (axs[0], "(a) 无 Sync-Evict：victim KV 仍在写穿中 → 不可驱逐",
         [(0, 0.3, "抢占 victim", "#ff7f0e"), (0.3, 1.0, "驱逐尝试失败 (节点被写锁)", "#bbbbbb"),
          (1.0, 1.4, "victim 放回队列", "#9e9e9e")], "重试准入成功率 ≈2%；94.7% 的 victim 白白被抢占"),
        (axs[1], "(b) Sync-Evict：等待挂起写完成后再驱逐",
         [(0, 0.3, "抢占 victim", "#ff7f0e"), (0.3, 0.33, "", "#d62728"), (0.33, 0.6, "驱逐成功", "#2ca02c"),
          (0.6, 1.0, "新请求 prefill", "#1f77b4")], "重试成功率 ≈62%；平均等待 3.0 ms/次")):
    for s, e, t, c in segs:
        ax.barh(0, e - s, left=s, color=c, height=.4)
        if t:
            ax.text((s + e) / 2, 0, t, ha="center", va="center", fontsize=8, color="white" if c != "#bbbbbb" else "#333")
    ax.text(0, -0.45, res, fontsize=8.5, color="#8c1d18")
    ax.set_title(title, fontsize=9.5); ax.set_yticks([]); ax.set_xlim(0, 1.45); ax.set_ylim(-0.6, 0.4)
    ax.set_xticks([]); [sp.set_visible(False) for sp in ax.spines.values()]
axs[1].annotate("同步等待\n(sync_pending_writes)", (0.315, 0.2), (0.5, 0.33), fontsize=7.5, color="#d62728",
                arrowprops=dict(arrowstyle="-", color="#d62728"))
fig.suptitle("图 F06  Sync-Evict 机制（时间轴为示意，比例数据来自 T14）", fontsize=11, y=1.03)
save(fig, "F06_sync_evict")
