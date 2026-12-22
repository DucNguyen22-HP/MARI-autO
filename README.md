# MARI-autO: Dạy Mario Vượt Màn Bằng PPO

> **Học phần:** Học Tăng Cường (Reinforcement Learning) - HK1 năm học 2026-2027  
> **Nhóm 14:** Trịnh Tuấn Hải (24022318) · Nguyễn Minh Đức (24022294) · Tống Đức Hồng Anh (24022258)  
> **Môi trường:** `mo-supermario-v0` (MO-Gymnasium, thưởng véc-tơ 5 thành phần `[x_pos, time, death, coin, enemy]`)  
> **Đầu vào mạng:** 4 khung ảnh xám `84x84` xếp chồng (`shape = (4, 84, 84)`)

---

## 1. Kết quả đạt được (theo giao thức Mục 4: 20 lượt, seed 2026)

| Hạng mục | Màn / Phạm vi | Checkpoint nộp | Kết quả | Bằng chứng |
| :--- | :--- | :--- | :---: | :--- |
| **A. Cài đặt** | `wrappers`, `model`, `gae`, `ppo`, `pipeline` | - | **35 / 35 qua** | `pytest-log.txt` (20,91 s, Win 11; 28,96 s, WSL2) |
| **B. Màn 1-1** | Màn bắt buộc (`1-1`) | `checkpoints/best_1-1.pt` (2.002.944 bước) | **flag_rate = 1,00** (20/20, x = 3161) | `ket-qua-1-1.json`, `1-1.mp4` |
| **C. Màn thưởng** | Màn trong danh sách (`3-1`, chuyển giao, 5,50M mới) | `checkpoints/best_bonus.pt` (7.503.872 bước) | **flag_rate = 0,95** (19/20, mean_x = 3072,15) | `ket-qua-3-1.json`, `3-1.mp4` |
| **Điểm thưởng** | Màn ngoài danh sách (`5-1`, chuyển giao, 6,62M mới) | `checkpoints/best_extra_5-1.pt` (7.000.064 bước) | **flag_rate = 0,85** (17/20, mean_x = 2913,95) | `ket-qua-5-1.json`, `5-1.mp4` |
| **Đối chứng $\gamma$** | `1-1` ($\gamma=0{,}9$ vs $\gamma=0{,}99$ công bằng, 2,0M) | `runs/1-1/sv2_gamma099_fair` | **1,00 vs 0,75** (mean_x 3161 vs 2727,3) | `ket-qua-gamma099-fair.json` |
| **Khảo sát sâu (Mục 6)** | Giải phẫu hộp đen CNN, `Micro-CNN` (88,3k), PPO KL, thưởng | `configs/exp_*.yaml`, `analysis/probe_blackbox.py` | **HUD 100→30%**, Non-Markov **0%**, **3,72× MACs** | `analysis/blackbox_probe_results.json`, `analysis/deep_experiments_summary.json` |

---

## 2. Cấu trúc kho mã nộp bài

```text
MARI-autO/
├── mario_ppo/              # Package cốt lõi: wrappers.py, model.py, ppo.py, env.py, evaluate.py, train.py
├── tests/                  # 35 bài kiểm thử đơn vị và tích hợp (pytest)
├── configs/                # Cấu hình OmegaConf cho 1-1, pilot, bonus 3-1, extra 5-1, gamma099_fair
├── runs/                   # config.yaml, progress.csv, evals.csv của tất cả các lần chạy
├── checkpoints/            # best_1-1.pt, best_bonus.pt (3-1), best_extra_5-1.pt (5-1)
├── analysis/               # Script vẽ biểu đồ, bảng tổng hợp và thư mục figures/
├── report/bao_cao.pdf      # Báo cáo đồ án (7 trang PDF)
├── slides/trinh-bay.pdf    # Slide thuyết trình (15 trang PDF)
├── ket-qua-1-1.json        # Kết quả đánh giá Mục 4 màn 1-1 (kèm 1-1.mp4)
├── ket-qua-3-1.json        # Kết quả đánh giá Mục 4 màn thưởng 3-1 (kèm 3-1.mp4)
├── ket-qua-5-1.json        # Kết quả đánh giá Mục 4 màn điểm cộng 5-1 (kèm 5-1.mp4)
├── ket-qua-gamma099-fair.json  # Kết quả đánh giá Mục 4 đối chứng công bằng gamma=0,99
├── package_submission.py   # Script đóng gói nhom-14.zip theo Mục 7
├── pyproject.toml
└── requirements.txt
```

---

## 3. Cài đặt môi trường

> Bắt buộc dùng **Python 3.10** và **NumPy < 2.0.0** vì `nes-py 8.2.1` bị tràn số trên NumPy 2.x.

```bash
conda create -n mario-ppo python=3.10 -y
conda activate mario-ppo
pip install -e .
```

---

## 4. Hướng dẫn kiểm thử, đánh giá và đóng gói

### 4.1. Kiểm thử cài đặt (Mục 3.1)
```bash
pytest -v
```

### 4.2. Đánh giá lại các checkpoint nộp bài (giao thức Mục 4)
```bash
# Màn 1-1 (flag_rate = 1.00)
python -m mario_ppo.evaluate --ckpt checkpoints/best_1-1.pt --level 1-1 --episodes 20 --seed 2026 --out ket-qua-1-1.json --video 1-1.mp4

# Màn thưởng bắt buộc 3-1 (flag_rate = 0.95)
python -m mario_ppo.evaluate --ckpt checkpoints/best_bonus.pt --level 3-1 --episodes 20 --seed 2026 --out ket-qua-3-1.json --video 3-1.mp4

# Màn thưởng ngoài danh sách 5-1 (flag_rate = 0.85)
python -m mario_ppo.evaluate --ckpt checkpoints/best_extra_5-1.pt --level 5-1 --episodes 20 --seed 2026 --out ket-qua-5-1.json --video 5-1.mp4
```

### 4.3. Huấn luyện tái tạo từ cấu hình
```bash
# 1-1 baseline (dừng tay sau mốc 2.002.944)
python -m mario_ppo.train --config configs/default.yaml

# 3-1 (học chuyển giao: pilot -> bonus)
python -m mario_ppo.train --config configs/pilot_3-1.yaml
python -m mario_ppo.train --config configs/bonus_3-1.yaml

# 5-1 (học chuyển giao: pilot -> extra -> fine-tune từ 6,5M)
python -m mario_ppo.train --config configs/pilot_extra_5-1.yaml
python -m mario_ppo.train --config configs/extra_5-1.yaml
python -m mario_ppo.train --config runs/5-1/extra_5-1_ft/config.yaml

# Đối chứng công bằng gamma = 0.99 trên 1-1
python -m mario_ppo.train --config configs/gamma099_fair.yaml

# Khảo sát sâu bản chất (Mục 6: giải phẫu hộp đen, Micro-CNN, PPO KL, phần thưởng)
python analysis/probe_blackbox.py
python -m mario_ppo.train --config configs/exp_micro_cnn_1m.yaml
python -m mario_ppo.train --config configs/exp_ppo_collapse_500k.yaml
python -m mario_ppo.train --config configs/exp_ppo_rescue_500k.yaml
python -m mario_ppo.train --config configs/exp_reward_coward_500k.yaml
python analysis/plot_deep_experiments.py
```

### 4.4. Đóng gói bài nộp (Mục 7)
```bash
python package_submission.py --group 14
```

---

## 5. Tuân thủ quy định (Mục 3.5)

1. `mario_ppo/evaluate.py` và `mario_ppo/env.py` (kể cả phần `eval_mode`) giữ nguyên commit gốc `4a166b9`.
2. Đầu vào của mạng `ActorCritic` chỉ là 4 khung ảnh xám `84x84` đã tiền xử lý; không đọc RAM, tọa độ hay `info`.
3. Không sử dụng checkpoint hoặc trọng số từ bên ngoài nhóm.
4. Mọi checkpoint nộp đều tái tạo được từ cấu hình đã nộp trong `configs/` và `runs/`.
