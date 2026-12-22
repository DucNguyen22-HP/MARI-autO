"""Phân tích số liệu & vẽ biểu đồ cho Đòn 2 (Micro-CNN) và Đòn 3 (PPO Dynamics & Reward Geometry)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_run(root: Path, rel: str, max_step: int | None = None) -> pd.DataFrame:
    df = pd.read_csv(root / rel / "progress.csv")
    if max_step is not None:
        df = df[df["global_step"] <= max_step].copy()
    return df


def summarize(name: str, df: pd.DataFrame, eval_json: Path | None = None):
    info = {
        "name": name,
        "steps": int(df["global_step"].iloc[-1]),
        "sps_last": float(df["sps"].iloc[-1]),
        "kl_med": float(df["approx_kl"].median()),
        "kl_max": float(df["approx_kl"].max()),
        "clip_med": float(df["clipfrac"].median()),
        "ent_end": float(df["entropy"].iloc[-1]),
        "mb_mean": float(df["minibatch_updates"].mean()),
        "x_end": float(df["x_pos"].iloc[-1]),
        "len_end": float(df["ep_length"].iloc[-1]),
    }
    if eval_json and eval_json.exists():
        ev = json.loads(eval_json.read_text(encoding="utf-8"))
        info["eval_flag"] = ev["flag_rate"]
        info["eval_x"] = ev["mean_x_pos"]
    return info


def main():
    root = Path(__file__).resolve().parents[1]
    base_1m = load_run(root, "runs/1-1/2026-11-29_09-01-58", max_step=1_003_520)
    base_500k = load_run(root, "runs/1-1/2026-11-29_09-01-58", max_step=503_808)
    micro_1m = load_run(root, "runs/1-1/exp_micro_cnn_1m")
    collapse_500k = load_run(root, "runs/1-1/exp_ppo_collapse_500k")
    rescue_500k = load_run(root, "runs/1-1/exp_ppo_rescue_500k")
    coward_500k = load_run(root, "runs/1-1/exp_reward_coward_500k")

    probe = json.loads((root / "analysis/blackbox_probe_results.json").read_text(encoding="utf-8"))
    eval_dir = root / "analysis/eval_extra"

    rows = [
        {**summarize("Baseline 1-1 (500k)", base_500k), "eval_flag": probe["sample_vs_argmax"]["1-1_500k"]["sample"]["flag_rate"], "eval_x": probe["sample_vs_argmax"]["1-1_500k"]["sample"]["mean_x_pos"]},
        {**summarize("Baseline 1-1 (1.0M)", base_1m), "eval_flag": probe["sample_vs_argmax"]["1-1_1m"]["sample"]["flag_rate"], "eval_x": probe["sample_vs_argmax"]["1-1_1m"]["sample"]["mean_x_pos"]},
        summarize("Micro-CNN 88k (1.0M)", micro_1m, eval_dir / "ket-qua-micro-cnn-1m.json"),
        summarize("PPO Aggressive (12ep,c=0.5)", collapse_500k, eval_dir / "ket-qua-ppo-collapse-500k.json"),
        summarize("PPO + target_kl=0.015", rescue_500k, eval_dir / "ket-qua-ppo-rescue-500k.json"),
        summarize("Reward Coward (w_d=20,w_t=0)", coward_500k, eval_dir / "ket-qua-reward-coward-500k.json"),
    ]
    print("=== SUMMARY TABLE ===")
    for r in rows:
        print(
            f"{r['name']:29s} | steps={r['steps']:7d} | sps={r['sps_last']:5.1f} | "
            f"kl_med={r['kl_med']:.4f} (max {r['kl_max']:.4f}) | clip={r['clip_med']:.3f} | "
            f"mb={r['mb_mean']:4.1f} | ent={r['ent_end']:.3f} | "
            f"eval_flag={r.get('eval_flag', -1):.2f} (x={r.get('eval_x', -1):.0f})"
        )

    # Save JSON summary
    (root / "analysis/deep_experiments_summary.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Plot 2x2 publication figure
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.2), dpi=200)

    # (a) Micro-CNN vs Nature-DQN (1.0M steps)
    ax = axes[0, 0]
    ax.plot(base_1m["global_step"] / 1e6, base_1m["x_pos"], label="Nature-DQN (1,69M params) — Eval: 60% (argmax 100%)", color="#1f5aa6", lw=2)
    ax.plot(micro_1m["global_step"] / 1e6, micro_1m["x_pos"], label="Micro-CNN (88,3k params, -94,8%) — Eval: 0% (x=1345)", color="#d9534f", lw=2)
    ax.axhline(3161, color="gray", ls=":", lw=1, label="Cột cờ 1-1 (x=3161)")
    ax.set_title("(a) Dung lượng mạng: Nature-DQN vs Micro-CNN", fontsize=10, fontweight="bold")
    ax.set_xlabel("Số bước tác tử (triệu)")
    ax.set_ylabel("Vị trí x trung bình (train)")
    ax.set_ylim(400, 3350)
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(fontsize=7.8, loc="upper left")

    # (b) PPO Dynamics: x_pos over 500k
    ax = axes[0, 1]
    ax.plot(base_500k["global_step"] / 1e3, base_500k["x_pos"], label="Baseline (4 ep, ε=0,2) — Eval: 45% (x=2239)", color="#1f5aa6", lw=2)
    ax.plot(collapse_500k["global_step"] / 1e3, collapse_500k["x_pos"], label="Aggressive (12 ep, ε=0,5) — Eval: 65% (x=2774)", color="#2e7d32", lw=2)
    ax.plot(rescue_500k["global_step"] / 1e3, rescue_500k["x_pos"], label="+ target_kl=0,015 — Eval: 20% (x=2631)", color="#e67e22", lw=2)
    ax.axhline(3161, color="gray", ls=":", lw=1)
    ax.set_title("(b) Động lực PPO: 12 epoch, ε=0,5 vs target_kl", fontsize=10, fontweight="bold")
    ax.set_xlabel("Số bước tác tử (nghìn)")
    ax.set_ylabel("Vị trí x trung bình (train)")
    ax.set_ylim(400, 3350)
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(fontsize=7.8, loc="upper left")

    # (c) PPO Diagnostics: approx_kl & minibatch_updates
    ax = axes[1, 0]
    ax.plot(base_500k["global_step"] / 1e3, base_500k["approx_kl"], label="Baseline KL (4 ep, 32 mini-batch/rollout)", color="#1f5aa6", lw=1.6)
    ax.plot(collapse_500k["global_step"] / 1e3, collapse_500k["approx_kl"], label="Aggressive KL (12 ep, 96 mini-batch/rollout)", color="#2e7d32", lw=1.6)
    ax.plot(rescue_500k["global_step"] / 1e3, rescue_500k["approx_kl"], label="target_kl=0,015 (TB {:.1f} mini-batch/rollout)".format(rescue_500k["minibatch_updates"].mean()).replace(".", ","), color="#e67e22", lw=1.6)
    ax.axhline(0.015, color="#c0392b", ls="--", lw=1.1, label="Ngưỡng dừng sớm target_kl = 0,015")
    ax.set_title("(c) Chẩn đoán approx_kl & hiệu ứng phanh của target_kl", fontsize=10, fontweight="bold")
    ax.set_xlabel("Số bước tác tử (nghìn)")
    ax.set_ylabel("approx_kl trung bình mỗi rollout")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(fontsize=7.8, loc="upper right")

    # (d) Reward Geometry (Default vs Coward Mario)
    ax = axes[1, 1]
    ax.plot(base_500k["global_step"] / 1e3, base_500k["x_pos"], label="Mặc định [1; 1; 2; 0,05; 0,05] — Eval: 45% (x=2239)", color="#1f5aa6", lw=2)
    ax.plot(coward_500k["global_step"] / 1e3, coward_500k["x_pos"], label="Mario nhát gan [1; 0; 20; 0; 0] — Eval: 0% (x=1011)", color="#8e44ad", lw=2)
    ax.axhline(720, color="#8e44ad", ls="--", lw=1, alpha=0.7, label="Vùng chần chừ / kẹt Goomba đầu màn (x ≈ 720)")
    ax.axhline(3161, color="gray", ls=":", lw=1)
    ax.set_title("(d) Hình học phần thưởng (Phạt chết 10× & bỏ phạt giờ)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Số bước tác tử (nghìn)")
    ax.set_ylabel("Vị trí x trung bình (train)")
    ax.set_ylim(400, 3350)
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(fontsize=7.8, loc="upper left")

    fig.tight_layout()
    out_path = root / "analysis/figures/fig_deep_experiments.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved -> {out_path}")


if __name__ == "__main__":
    main()
