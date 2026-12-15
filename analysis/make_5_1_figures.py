"""Sinh 2 hình mới cho màn ngoài danh sách 5-1 (không ghi đè hình cũ, dpi 150):
  - analysis/figures/curves_5-1_chain.png: ghép pilot_5-1 + extra_5-1 + extra_5-1_ft, đường dọc ở các mốc resume.
  - analysis/figures/failure_5-1_final.png: vị trí x cuối từng lượt từ ket-qua-5-1.json.
Chạy: .venv\Scripts\python.exe analysis/make_5_1_figures.py
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIG = Path("analysis/figures")
RESUME_1 = 2_502_656
RESUME_2 = 6_500_352


def save(fig, name: str):
    p = FIG / name
    if p.exists():
        print(f"[!] đã tồn tại, bỏ qua: {p}")
        plt.close(fig)
        return
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print(f"saved {p} ({p.stat().st_size} B)")


def make_curves():
    p1 = pd.read_csv("runs/5-1/pilot_5-1/progress.csv")
    p2 = pd.read_csv("runs/5-1/extra_5-1/progress.csv")
    p3 = pd.read_csv("runs/5-1/extra_5-1_ft/progress.csv")

    cols = [
        ("ep_return", "1. Lợi tức trung bình (ep_return)"),
        ("x_pos", "2. Vị trí x trung bình (x_pos)"),
        ("flag_rate", "3. Tỉ lệ chạm cờ (flag_rate, 100 lượt)"),
        ("entropy", "4. Entropy của chính sách"),
        ("approx_kl", "5. Xấp xỉ phân kỳ KL (approx_kl)"),
        ("clipfrac", "6. Tỉ lệ cắt PPO (clipfrac)"),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(14, 11))
    for ax, (col, title) in zip(axes.ravel(), cols):
        ax.plot(p1["global_step"], p1[col], color="#1f77b4", lw=1.2, label="pilot_5-1 (2.0M–2.5M)")
        ax.plot(p2["global_step"], p2[col], color="#ff7f0e", lw=1.2, alpha=0.9, label="extra_5-1 (2.5M–7.5M)")
        ax.plot(p3["global_step"], p3[col], color="#2ca02c", lw=1.4, label="extra_5-1_ft (6.5M–7.6M)")
        ax.axvline(RESUME_1, color="k", ls="--", lw=0.9, label="resume 2,502,656")
        ax.axvline(RESUME_2, color="#9467bd", ls="--", lw=0.9, label="resume 6,500,352")
        if col == "flag_rate":
            ax.axhline(0.8, color="green", ls=":", lw=1.0)
        if col == "x_pos":
            ax.axhline(3177, color="green", ls=":", lw=1.0)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("global_step")
        ax.grid(alpha=0.4)
        ax.legend(fontsize=7.5)
    fig.suptitle("Màn 5-1: Chuỗi chuyển giao pilot_5-1 → extra_5-1 → extra_5-1_ft", fontsize=12, fontweight="bold")
    save(fig, "curves_5-1_chain.png")


def make_failure():
    d = json.loads(Path("ket-qua-5-1.json").read_text(encoding="utf-8"))
    xs = d["x_pos"]
    steps = d["steps"]
    noops = d["noop_steps"]
    ep_idx = np.arange(1, len(xs) + 1)
    colors = ["#2ca02c" if x >= 3177 else "#d62728" for x in xs]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(ep_idx, xs, color=colors, edgecolor="black", alpha=0.85)
    ax.axhline(d["mean_x_pos"], color="#1f77b4", ls="--", lw=1.5, label=f"x trung bình: {d['mean_x_pos']:.1f}")
    ax.axhline(3177, color="green", ls=":", lw=1.5, label="Cột cờ 5-1 (3177)")
    for i, (x, st, np_st) in enumerate(zip(xs, steps, noops), 1):
        if x < 3177:
            ax.annotate(f"L{i}: x={x}\n({st} bước, noop={np_st})",
                        xy=(i, x), xytext=(i, x + 280),
                        ha="center", fontsize=8,
                        arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set_xticks(ep_idx)
    ax.set_ylim(0, 3500)
    ax.set_xlabel("Lượt đánh giá (1–20, seed 2026)")
    ax.set_ylabel("Vị trí x cuối lượt")
    ax.set_title(f"Màn 5-1 ({d['checkpoint']}, bước {d['global_step']:,}): flag_rate = {d['flag_rate']:.2f} (17/20 lượt)",
                 fontsize=11, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.4)
    save(fig, "failure_5-1_final.png")


if __name__ == "__main__":
    make_curves()
    make_failure()
