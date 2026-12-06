"""Đọc config.yaml, progress.csv, evals.csv của từng run trong runs/ và in bảng Markdown.

Ví dụ:
    python analysis/make_tables.py
    python analysis/make_tables.py --runs-dir runs --include-hidden
"""
import argparse
from pathlib import Path
import pandas as pd
import yaml


def _load_yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _fmt_duration(seconds: float | None) -> str:
    if seconds is None or seconds <= 0:
        return "chưa có"
    total = int(round(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m {s:02d}s" if h > 0 else f"{m}m {s:02d}s"


def _fmt_val(val, fmt: str | None = None) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "chưa có"
    return format(val, fmt) if fmt else str(val)


def discover_runs(runs_dir: Path, include_hidden: bool = False) -> list[Path]:
    found = []
    for cfg in sorted(runs_dir.rglob("config.yaml")):
        run_dir = cfg.parent
        rel_parts = run_dir.relative_to(runs_dir).parts
        if not include_hidden and any(part.startswith("_") for part in rel_parts):
            continue
        found.append(run_dir)
    return found


def summarize_run(run_dir: Path, runs_dir: Path) -> dict:
    cfg = _load_yaml(run_dir / "config.yaml")
    algo = cfg.get("algo", {}) if isinstance(cfg, dict) else {}

    prog_path = run_dir / "progress.csv"
    eval_path = run_dir / "evals.csv"
    df_prog = pd.read_csv(prog_path) if prog_path.exists() else pd.DataFrame()
    df_eval = pd.read_csv(eval_path) if eval_path.exists() else pd.DataFrame()

    num_envs = algo.get("num_envs")
    num_steps = algo.get("num_steps")

    if not df_prog.empty and "global_step" in df_prog.columns:
        first_step = int(df_prog.iloc[0]["global_step"])
        last_step = int(df_prog.iloc[-1]["global_step"])
        batch = int(num_envs) * int(num_steps) if num_envs and num_steps else first_step
        # train.py ghi sps = (global_step - step_start) / elapsed_sec; với run resume thì step_start = first_step - batch
        step_start = max(0, first_step - batch) if cfg.get("resume") else 0
        steps_run = max(0, last_step - step_start)
        step_str = f"{last_step:,} (+{steps_run:,})" if step_start > 0 else f"{last_step:,}"
        last_sps = float(df_prog.iloc[-1]["sps"]) if "sps" in df_prog.columns else None
        elapsed = (steps_run / last_sps) if (last_sps and last_sps > 0 and steps_run > 0) else None
        train_flag = float(df_prog.iloc[-1]["flag_rate"]) if "flag_rate" in df_prog.columns else None
    else:
        step_str, last_sps, elapsed, train_flag = "chưa có", None, None, None

    eval_flag = (
        float(df_eval.iloc[-1]["flag_rate"])
        if not df_eval.empty and "flag_rate" in df_eval.columns
        else None
    )

    rel_name = run_dir.relative_to(runs_dir).as_posix()
    return {
        "Run": f"`{rel_name}`",
        "Màn": _fmt_val(cfg.get("level")),
        "Seed": _fmt_val(cfg.get("seed")),
        "Gamma": _fmt_val(algo.get("gamma")),
        "Lambda": _fmt_val(algo.get("gae_lambda")),
        "Clip": _fmt_val(algo.get("clip_coef")),
        "LR": _fmt_val(algo.get("lr")),
        "Số env": _fmt_val(num_envs),
        "Số bước": step_str,
        "Thời gian chạy": _fmt_duration(elapsed),
        "Bước/giây TB": _fmt_val(last_sps, ".1f"),
        "flag_rate cuối (eval)": _fmt_val(eval_flag, ".2f"),
        "flag_rate cuối (train)": _fmt_val(train_flag, ".2f"),
    }


def _self_check() -> None:
    assert _fmt_duration(4057) == "1h 07m 37s"
    assert _fmt_duration(903) == "15m 03s"
    assert _fmt_duration(None) == "chưa có"


def main() -> None:
    p = argparse.ArgumentParser(description="Tổng hợp bảng Markdown cho các run trong runs/.")
    p.add_argument("--runs-dir", default="runs", help="Thư mục gốc chứa các run")
    p.add_argument("--include-hidden", action="store_true", help="Bao gồm cả thư mục bắt đầu bằng '_'")
    args = p.parse_args()
    _self_check()

    runs_dir = Path(args.runs_dir)
    run_dirs = discover_runs(runs_dir, include_hidden=args.include_hidden)
    if not run_dirs:
        print("[!] Không tìm thấy run nào có config.yaml.")
        return

    rows = [summarize_run(r, runs_dir) for r in run_dirs]
    cols = list(rows[0].keys())
    print("| " + " | ".join(cols) + " |")
    print("| " + " | ".join(["---"] * len(cols)) + " |")
    for row in rows:
        print("| " + " | ".join(row[c] for c in cols) + " |")


if __name__ == "__main__":
    main()
