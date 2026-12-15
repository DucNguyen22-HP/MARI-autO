"""Hình bổ sung: 3-1 pilot+bonus, failure 3-1, xu hướng/eval các pilot. Chỉ đọc dữ liệu trong repo.
Chạy: .venv\Scripts\python.exe analysis/make_extra_figures.py
Không ghi đè hình có sẵn (bỏ qua nếu tệp đã tồn tại)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIG = Path("analysis/figures")
SPLIT = 2_502_656
PILOTS = {"1-2": "runs/1-2/pilot_1-2", "2-1": "runs/2-1/pilot_2-1", "3-1": "runs/3-1/pilot_3-1",
          "4-2": "runs/4-2/pilot_4-2", "5-1": "runs/5-1/pilot_5-1", "7-1": "runs/7-1/pilot_7-1"}


def save(fig, name):
    p = FIG / name
    if p.exists():
        print("[!] đã tồn tại, bỏ qua:", p); plt.close(fig); return
    fig.tight_layout(); fig.savefig(p, dpi=150); plt.close(fig); print("saved", p, p.stat().st_size)


def fig1():
    a = pd.read_csv(PILOTS["3-1"] + "/progress.csv")
    b = pd.read_csv("runs/3-1/bonus_3-1/progress.csv")
    a = a[a.global_step <= SPLIT]; b = b[b.global_step > SPLIT]
    df = pd.concat([a, b], ignore_index=True)
    cols = [("ep_return", "Lợi tức"), ("x_pos", "x_pos TB (100 lượt gần nhất)"), ("flag_rate", "flag_rate (100 lượt)"),
            ("entropy", "Entropy"), ("approx_kl", "approx_kl"), ("clipfrac", "clipfrac")]
    fig, ax = plt.subplots(3, 2, figsize=(14, 11))
    for x, (c, t) in zip(ax.ravel(), cols):
        x.plot(a.global_step, a[c], color="#1f77b4", lw=1.2, label="pilot_3-1")
        x.plot(b.global_step, b[c], color="#d62728", lw=1.2, label="bonus_3-1")
        x.axvline(SPLIT, color="k", ls="--", lw=1, label="bước 2,502,656")
        if c == "flag_rate": x.axhline(0.8, color="green", ls=":", lw=1)
        if c == "x_pos": x.axhline(3160, color="green", ls=":", lw=1)
        x.set_title(t); x.set_xlabel("global_step"); x.grid(alpha=.4); x.legend(fontsize=8)
    fig.suptitle("Màn 3-1: pilot (2.0M-2.5M) + bonus (2.5M-7.5M)")
    save(fig, "curves_3-1_pilot_bonus.png")
    return df


def fig2():
    d = json.load(open("ket-qua-3-1.json", encoding="utf-8"))
    xs = d["x_pos"]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(xs, bins=16, range=(0, 3250), color="#e74c3c", edgecolor="k", alpha=.75)
    ax.axvline(d["mean_x_pos"], color="b", ls="--", label=f"x trung bình {d['mean_x_pos']:.0f}")
    ax.axvline(3160, color="g", ls=":", label="cột cờ ~3160")
    i = 10
    ax.annotate(f"lượt {i+1}: chết ở x={xs[i]} sau {d['steps'][i]} bước", xy=(xs[i], 1), xytext=(1100, 5),
                arrowprops=dict(arrowstyle="->"))
    ax.set_title(f"3-1 (best_bonus.pt, seed 2026): flag_rate {d['flag_rate']:.2f}, {len(xs)} lượt")
    ax.set_xlabel("x cuối lượt"); ax.set_ylabel("số lượt"); ax.legend(); ax.grid(alpha=.4)
    save(fig, "failure_3-1_final.png")

    e = pd.read_csv("runs/3-1/bonus_3-1/evals.csv")
    fig, ax = plt.subplots(figsize=(12, 6))
    for k, r in enumerate(e.itertuples()):
        v = [float(t) for t in r.x_pos.split()]
        ax.scatter([k] * len(v) + np.random.default_rng(0).uniform(-.12, .12, len(v)), v, s=28, alpha=.7, color="#1f77b4")
        ax.plot([k - .3, k + .3], [np.mean(v)] * 2, color="r")
    ax.set_xticks(range(len(e))); ax.set_xticklabels([f"{s/1e6:.2f}M\nf={f}" for s, f in zip(e.global_step, e.flag_rate)], fontsize=8)
    ax.axhline(3193, color="g", ls=":", label="x cờ (3193)"); ax.legend()
    ax.set_ylabel("x cuối lượt"); ax.set_title("bonus_3-1: x cuối từng lượt theo mốc đánh giá (đỏ = trung bình)"); ax.grid(alpha=.4)
    save(fig, "failure_3-1_by_checkpoint.png")


def fig3():
    fig, ax = plt.subplots(figsize=(10, 6))
    rows = []
    for lv, r in PILOTS.items():
        p = pd.read_csv(r + "/progress.csv")
        p = p[p.global_step <= SPLIT]  # pilot_2-1 còn chạy tới 3.0M; cắt để cùng khoảng 2.0M-2.5M
        t = p[["global_step", "x_pos"]].copy(); t["m"] = (t.global_step // 100_000) * 100_000
        t = t.groupby("m", as_index=False).x_pos.mean()
        ax.plot(t.m, t.x_pos, marker="o", label=lv); rows.append((lv, t))
    ax.set_xlabel("mốc 100k bước"); ax.set_ylabel("x_pos trung bình"); ax.legend(); ax.grid(alpha=.4)
    ax.set_title("Pilot: x_pos TB theo mốc 100k (progress.csv, cùng cách tính compare_pilots.py)")
    save(fig, "pilots_x_trend.png")
    fig, ax = plt.subplots(figsize=(9, 6))
    for k, (lv, r) in enumerate(PILOTS.items()):
        e = pd.read_csv(r + "/evals.csv")
        v = [float(t) for t in e.x_pos.iloc[-1].split()]
        ax.scatter([k] * len(v) + np.linspace(-.15, .15, len(v)), v, s=40, alpha=.8)
        ax.plot([k - .3, k + .3], [np.mean(v)] * 2, color="r")
        print(lv, "eval step", e.global_step.iloc[-1], "mean", round(np.mean(v), 1), "flag", e.flag_rate.iloc[-1])
    ax.set_xticks(range(6)); ax.set_xticklabels(PILOTS.keys()); ax.set_ylabel("x cuối lượt")
    ax.set_title("Pilot: x cuối từng lượt (evals.csv, bước 2,502,656, 5 lượt; đỏ = TB)"); ax.grid(alpha=.4)
    save(fig, "pilots_x_eval.png")
    for lv, t in rows: print(lv, t.set_index("m").x_pos.round(1).to_dict())


if __name__ == "__main__":
    df = fig1(); fig2(); fig3()
    print("3-1 combined rows", len(df), "ep_return/x/flag at ends:")
    print(df.iloc[[0, -1]][["global_step", "ep_return", "x_pos", "flag_rate", "entropy", "approx_kl", "clipfrac"]])
    print("max approx_kl", df.approx_kl.max(), "max clipfrac", df.clipfrac.max())
