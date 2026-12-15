# Hình trong analysis/figures/

Lệnh chung cho 5 hình mới (script mới `analysis/make_extra_figures.py`, không sửa `plot_curves.py`; bỏ qua nếu tệp đã tồn tại; dpi 150):

```
.venv\Scripts\python.exe analysis/make_extra_figures.py
```

| PNG | Run / dữ liệu nguồn | Lệnh |
|---|---|---|
| curves_5-1_chain.png | `runs/5-1/pilot_5-1/progress.csv`, `runs/5-1/extra_5-1/progress.csv`, `runs/5-1/extra_5-1_ft/progress.csv` | `.venv\Scripts\python.exe analysis/make_5_1_figures.py` |
| failure_5-1_final.png | `ket-qua-5-1.json` | `.venv\Scripts\python.exe analysis/make_5_1_figures.py` |
| curves_3-1_pilot_bonus.png | `runs/3-1/pilot_3-1/progress.csv` (≤2,502,656) + `runs/3-1/bonus_3-1/progress.csv` (>2,502,656) | make_extra_figures.py |
| failure_3-1_final.png | `ket-qua-3-1.json` | make_extra_figures.py |
| failure_3-1_by_checkpoint.png | `runs/3-1/bonus_3-1/evals.csv` | make_extra_figures.py |
| pilots_x_trend.png | `progress.csv` của pilot 1-2, 2-1, 3-1, 4-2, 5-1, 7-1 (2-1 cắt ở ≤2,502,656) | make_extra_figures.py |
| pilots_x_eval.png | `evals.csv` của 6 pilot trên | make_extra_figures.py |
| compare_gamma_09_vs_099_fair.png | `runs/1-1/2026-11-29_09-01-58`, `runs/1-1/sv2_gamma099_fair` (đã kiểm trên chú giải ảnh) | `analysis/compare_gamma.py --run-a runs/1-1/2026-11-29_09-01-58 --run-b runs/1-1/sv2_gamma099_fair --out analysis/figures/compare_gamma_09_vs_099_fair.png` (PR #16) |
| compare_gamma_09_vs_099.png | `runs/1-1/2026-11-29_09-01-58`, `runs/1-1/sv2_ablation_gamma_099` | `analysis/compare_gamma.py` (mặc định; lệnh gốc không ghi lại) |
| curves_1-1_gamma099_fair.png, failure_1-1_gamma099_fair.png, curves_2-1_bonus.png, curves_3-1_bonus.png, curves_{4-2,5-1,7-1}_pilot.png, failure_1-1_final.png, failure_3-1_bonus.png | Các run và JSON tương ứng (thêm trong PR #16, commit `57a3894`) | `plot_curves.py` / `plot_failure_analysis.py` (PR #16) |
| curves_1-1_gamma09.png | `runs/1-1/2026-11-29_09-01-58/progress.csv` | `plot_curves.py --log ...` (phỏng đoán) |
| curves_1-1_gamma099.png | `runs/1-1/sv2_ablation_gamma_099/progress.csv` | như trên (phỏng đoán) |
| curves_1-2_pilot.png, curves_2-1_pilot.png, curves_3-1_pilot.png | `progress.csv` pilot tương ứng | như trên (phỏng đoán) |
| failure_1-1_step1503232.png | `ket-qua-1-1-checkpoint1503232.json` | `plot_failure_analysis.py --json ...` (phỏng đoán) |
| failure_1-1_step2002944.png | `ket-qua-1-1-checkpoint2002944.json` | như trên (phỏng đoán) |
| failure_1-1_configB_gamma099.png | `ket-qua-config-B.json` | như trên (phỏng đoán) |
