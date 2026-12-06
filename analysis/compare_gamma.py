"""So sánh hai run khác gamma (0.9 vs 0.99) trên cùng một hình và in bảng mốc đạt flag_rate >= 0.8.

Ví dụ:
    python analysis/compare_gamma.py
    python analysis/compare_gamma.py --run-a runs/1-1/2026-11-29_09-01-58 --run-b runs/1-1/sv2_ablation_gamma_099
"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml


def _load_yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def first_step_reaching(df: pd.DataFrame | None, threshold: float = 0.8) -> int | None:
    """Trả về global_step đầu tiên đạt flag_rate >= threshold, hoặc None nếu chưa đạt."""
    if df is None or df.empty or "flag_rate" not in df.columns or "global_step" not in df.columns:
        return None
    hit = df[df["flag_rate"] >= threshold]
    return int(hit.iloc[0]["global_step"]) if not hit.empty else None


def load_run(run_dir: Path) -> dict:
    cfg = _load_yaml(run_dir / "config.yaml")
    algo = cfg.get("algo", {}) if isinstance(cfg, dict) else {}
    gamma = algo.get("gamma", "chưa có")
    prog_path = run_dir / "progress.csv"
    eval_path = run_dir / "evals.csv"
    df_prog = pd.read_csv(prog_path) if prog_path.exists() else None
    df_eval = pd.read_csv(eval_path) if eval_path.exists() else None
    return {
        "dir": run_dir,
        "label": f"gamma = {gamma} ({run_dir.name})",
        "gamma": gamma,
        "prog": df_prog,
        "eval": df_eval,
    }


def compare_runs(run_a_dir: Path, run_b_dir: Path, output_path: Path, threshold: float = 0.8) -> None:
    runs = [load_run(run_a_dir), load_run(run_b_dir)]
    colors = ["#1f77b4", "#d62728"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    metrics = [
        ("ep_return", "1. Lợi tức trung bình (Episode Return)", "Lợi tức", None, None),
        ("x_pos", "2. Vị trí x trung bình (x_pos)", "Tọa độ x", 3160, "Cột cờ (~3160)"),
        ("flag_rate", "3. Tỉ lệ chạm cờ (Flag Rate)", "Tỉ lệ (0.0 - 1.0)", threshold, f"Ngưỡng {threshold:.1f}"),
    ]

    for ax, (col, title, ylabel, ref_y, ref_label) in zip(axes, metrics):
        for run, color in zip(runs, colors):
            df = run["prog"]
            if df is not None and col in df.columns:
                ax.plot(df["global_step"], df[col], label=run["label"], color=color, linewidth=1.6, alpha=0.9)
            if col == "flag_rate" and run["eval"] is not None and not run["eval"].empty:
                ev = run["eval"]
                ax.scatter(ev["global_step"], ev["flag_rate"], color=color, marker="o", s=36, zorder=5,
                           edgecolors="white", linewidths=0.8)
        if ref_y is not None:
            ax.axhline(y=ref_y, color="green", linestyle="--", linewidth=1.2, label=ref_label)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Số bước tác tử (Global Steps)")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(fontsize=8.5)

    fig.suptitle("So sánh ảnh hưởng của hệ số chiết khấu gamma (Màn 1-1)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"[✓] Đã lưu biểu đồ so sánh gamma vào: {output_path}\n")

    print(f"### Bảng: Bước đạt `flag_rate >= {threshold}` lần đầu\n")
    print("| Run | Gamma | Bước đầu đạt (progress.csv - train 100 lượt) | Bước đầu đạt (evals.csv - đánh giá 5 lượt) | flag_rate cuối (eval) |")
    print("| --- | --- | --- | --- | --- |")
    for run in runs:
        s_prog = first_step_reaching(run["prog"], threshold)
        s_eval = first_step_reaching(run["eval"], threshold)
        last_eval_flag = (
            f"{float(run['eval'].iloc[-1]['flag_rate']):.2f}"
            if run["eval"] is not None and not run["eval"].empty and "flag_rate" in run["eval"].columns
            else "chưa có"
        )
        print(
            f"| `{run['dir'].as_posix()}` | {run['gamma']} | "
            f"{f'{s_prog:,}' if s_prog is not None else 'chưa có'} | "
            f"{f'{s_eval:,}' if s_eval is not None else 'chưa có'} | "
            f"{last_eval_flag} |"
        )


def _self_check() -> None:
    df = pd.DataFrame({"global_step": [100, 200, 300], "flag_rate": [0.2, 0.8, 1.0]})
    assert first_step_reaching(df, 0.8) == 200
    assert first_step_reaching(df, 1.1) is None
    assert first_step_reaching(None, 0.8) is None


def main() -> None:
    p = argparse.ArgumentParser(description="So sánh hai run gamma 0.9 và 0.99.")
    p.add_argument("--run-a", default="runs/1-1/2026-11-29_09-01-58", help="Thư mục run 1 (gamma 0.9)")
    p.add_argument("--run-b", default="runs/1-1/sv2_ablation_gamma_099", help="Thư mục run 2 (gamma 0.99)")
    p.add_argument("--out", default="analysis/figures/compare_gamma_09_vs_099.png", help="Đường dẫn ảnh PNG xuất ra")
    p.add_argument("--threshold", type=float, default=0.8, help="Ngưỡng flag_rate")
    args = p.parse_args()
    _self_check()
    compare_runs(Path(args.run_a), Path(args.run_b), Path(args.out), args.threshold)


if __name__ == "__main__":
    main()
