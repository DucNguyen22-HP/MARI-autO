"""So sánh kết quả các lần chạy pilot màn thưởng từ progress.csv và evals.csv.

Ví dụ:
    python analysis/compare_pilots.py
    python analysis/compare_pilots.py --runs runs/1-2/pilot_1-2 runs/2-1/pilot_2-1 runs/3-1/pilot_3-1
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

DEFAULT_PILOTS = [
    "runs/1-2/pilot_1-2",
    "runs/2-1/pilot_2-1",
    "runs/3-1/pilot_3-1",
]


def _parse_eval_x(val) -> float:
    parts = [float(x) for x in str(val).split() if x.strip()]
    return float(np.mean(parts)) if parts else float("nan")


def summarize_run(run_dir: Path) -> tuple[dict, pd.DataFrame] | tuple[None, None]:
    prog_path = run_dir / "progress.csv"
    if not prog_path.exists():
        return None, None

    df_prog = pd.read_csv(prog_path)
    if df_prog.empty:
        return None, None
    last_p = df_prog.iloc[-1]

    cfg_path = run_dir / "config.yaml"
    if cfg_path.exists():
        level = str(OmegaConf.load(cfg_path).get("level", run_dir.parent.name))
    else:
        level = run_dir.parent.name

    eval_path = run_dir / "evals.csv"
    eval_flag = float("nan")
    eval_mean_x = float("nan")
    if eval_path.exists():
        df_eval = pd.read_csv(eval_path)
        if not df_eval.empty:
            last_e = df_eval.iloc[-1]
            eval_flag = float(last_e.get("flag_rate", float("nan")))
            eval_mean_x = _parse_eval_x(last_e.get("x_pos", ""))

    mean_x = eval_mean_x if not np.isnan(eval_mean_x) else float(last_p.get("x_pos", float("nan")))
    flag_rate = eval_flag if not np.isnan(eval_flag) else float(last_p.get("flag_rate", float("nan")))

    summary = {
        "màn": level,
        "bước": int(last_p["global_step"]),
        "mean_x": round(mean_x, 1),
        "flag_rate": round(flag_rate, 3),
        "tỉ lệ cắt": round(float(last_p["clipfrac"]), 5),
        "entropy": round(float(last_p["entropy"]), 5),
        "approx_kl": round(float(last_p["approx_kl"]), 5),
    }

    trend = df_prog[["global_step", "x_pos"]].copy()
    trend["mốc_100k"] = (trend["global_step"] // 100_000) * 100_000
    trend = trend.groupby("mốc_100k", as_index=False)["x_pos"].mean()
    trend["màn"] = level
    return summary, trend


def main(argv=None):
    p = argparse.ArgumentParser(description="So sánh bảng tổng hợp các run pilot.")
    p.add_argument("--runs", nargs="+", default=DEFAULT_PILOTS, help="Danh sách thư mục run cần so sánh")
    args = p.parse_args(argv)

    rows = []
    trends = []
    for r in args.runs:
        row, trend = summarize_run(Path(r))
        if row is not None:
            rows.append(row)
            trends.append(trend)
        else:
            print(f"[!] Bỏ qua (chưa có progress.csv): {r}")

    if not rows:
        print("[!] Không có dữ liệu run hợp lệ để so sánh.")
        return

    print("=== TỔNG HỢP DÒNG CUỐI ===")
    print(pd.DataFrame(rows).to_string(index=False))

    if trends:
        df_trend = pd.concat(trends, ignore_index=True)
        pivot = df_trend.pivot(index="mốc_100k", columns="màn", values="x_pos").round(1)
        print("\n=== XU HƯỚNG VỊ TRÍ X TRUNG BÌNH THEO MỐC 100K BƯỚC ===")
        print(pivot.to_string())


if __name__ == "__main__":
    main()
