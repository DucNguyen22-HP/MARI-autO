"""Sinh report/bao-cao.md và report/bao-cao.docx (bản nháp) từ cùng một nội dung.
Chạy: .venv\Scripts\python.exe report/build_report.py
Số liệu đọc từ runs/, ket-qua-*.json, pytest-log.txt, configs/, mario_ppo/, report/phan-cung-va-thoi-gian.md."""
from pathlib import Path
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

FIG = "analysis/figures/"
B = []  # khối nội dung


def H(t): B.append(("h", t))
def P(t): B.append(("p", t))
def T(rows, widths=None): B.append(("t", rows, widths))
def F(*figs): B.append(("f", figs))  # mỗi fig: (tên tệp, chú thích)


# ------------------------------------------------------------------ NỘI DUNG
B.append(("title", "BÁO CÁO ĐỒ ÁN: DẠY MARIO VƯỢT MÀN BẰNG PPO (BẢN NHÁP)"))
P("Nhóm [CHỜ: số nhóm]. Thành viên: SV1 – Hải; SV2 – Đức; SV3 – Hồng Anh ([CHỜ: họ tên đầy đủ và MSSV]). Học phần Học tăng cường, học kỳ 1 năm học 2026–2027.")

H("Kết quả tổng hợp")
P("Màn 1-1 (Mục 3.2): `flag_rate` = **1,00** (20/20 lượt, seed 2026, `ket-qua-1-1.json`, ckpt `checkpoints/best_1-1.pt`, bước 2,002,944; video `1-1.mp4`). "
  "Màn thưởng bắt buộc là **3-1** (thuộc danh sách cho phép 1-2, 1-4, 2-1, 3-1, 3-3, 4-1, 5-2, 6-1; Mục 3.3, học chuyển giao từ `best_1-1.pt`): `flag_rate` = **0,95** (19/20 lượt, seed 2026, `ket-qua-3-1.json`, ckpt `checkpoints/best_bonus.pt`, bước 7,503,872; video `3-1.mp4`); ngân sách bước mới 5,500,928 < 10 triệu. "
  "Theo Hải báo, chạy lại `evaluate.py` cho 1-1 và 3-1 cho kết quả không đổi (chờ tệp xác nhận nếu có cập nhật). "
  "Điểm thưởng (màn ngoài danh sách **5-1**, chuyển giao từ `best_1-1.pt`): [CHỜ: tệp `ket-qua-5-1.json`, `5-1.mp4` và dữ liệu `runs/5-1/extra_5-1*` chưa có trong repo]; theo Hải báo (chờ tệp xác nhận), chạy `evaluate.py` trên `runs/5-1/extra_5-1_ft/checkpoints/step_007000064.pt` (20 lượt, seed 2026, chưa xuất `--out`/`--video`) đạt `flag_rate` 0,85, `mean_x_pos` 2914 (VƯỢT). "
  "Ghi chú tên run: `runs/1-1/2026-11-29_09-01-58` dùng giờ UTC của WSL.")

H("1. Cài đặt")
P("**Wrapper** (`mario_ppo/wrappers.py`). *FrameSkip* lặp hành động `skip`=4 khung, cộng véc-tơ phần thưởng (float32), dừng sớm khi lượt kết thúc/bị cắt, trả max theo điểm ảnh của hai khung cuối (chống nhấp nháy sprite NES). "
  "*GrayResize* đổi RGB sang xám theo độ sáng (`cv2.COLOR_RGB2GRAY`, không lấy trung bình kênh), co về 84×84 bằng `INTER_AREA`. "
  "*ScalarizeReward* tính w·r với w = (1; 1; 2; 0,05; 0,05), giữ véc-tơ gốc ở `info[\"vector_reward\"]`, ném `ValueError` nếu sai số trọng số. Quan sát mạng nhận: 4 khung xám 84×84 xếp chồng.")
P("**GAE** (`compute_gae`, `mario_ppo/ppo.py`). Duyệt lùi theo t. Lượt *kết thúc thật* (`terminated`: chết, chạm cờ): tương lai bằng 0, không bootstrap. Lượt *bị cắt* (`truncated`): bootstrap bằng v của quan sát cuối (`final_values`) và cắt truy hồi GAE (bước kế thuộc lượt khác). "
  "Cuối đoạn thu (t = T−1) mà lượt chưa xong: bootstrap bằng `last_value`. Công thức: δ_t = r_t + γ(1−term_t)·V_next − V_t; A_t = δ_t + γλ(1−term_t)(1−trunc_t)A_{t+1}; returns = A + V.")
P("**PPO** (`mario_ppo/ppo.py`). `clipped_policy_loss` = −mean(min(ρA, clip(ρ,1±ε)A)); `value_loss` = mean((V−R)²) kèm biến thể cắt; `approx_kl_and_clipfrac` (kl = mean((ρ−1) − log ρ), clipfrac = tỉ lệ |ρ−1| > ε); "
  "`ppo_loss` = policy + vf_coef·value − ent_coef·entropy, chuẩn hóa lợi thế theo mini-batch khi `norm_adv`; `ppo_update` chạy `update_epochs` epoch, xáo trộn, chia mini-batch, cắt chuẩn gradient, dừng sớm theo `target_kl` (None = tắt). "
  "**ActorCritic** (`mario_ppo/model.py`): thân CNN kiểu Nature-DQN (Conv 32@8×8/4 → 64@4×4/2 → 64@3×3/1 → FC 512, ReLU, khởi tạo trực giao; tổng 1,688,232 tham số), đầu chính sách gain 0,01 (chính sách đầu gần đều), đầu giá trị 1 số; `forward` chuẩn hóa uint8/255.")
P("**Tuân thủ quy định (Mục 3.5).** (1) `mario_ppo/evaluate.py` và `mario_ppo/env.py` (kể cả phần `eval_mode`) không bị sửa kể từ commit gốc `4a166b9`. "
  "(2) Đầu vào mạng chỉ là 4 khung hình xám 84×84 đã tiền xử lý; không đọc RAM, tọa độ hay `info` vào `ActorCritic`. "
  "(3) Không dùng checkpoint hay trọng số từ bên ngoài nhóm; mọi `resume` đều trỏ vào checkpoint do nhóm huấn luyện. "
  "(4) Checkpoint nộp tái tạo được từ cấu hình đã nộp: `best_1-1.pt` từ `runs/1-1/2026-11-29_09-01-58/config.yaml`; `best_bonus.pt` từ chuỗi `runs/3-1/pilot_3-1/config.yaml` (resume `best_1-1.pt`) → `runs/3-1/bonus_3-1/config.yaml` (checkpoint trung gian pilot không lưu trên git).")
P("**Lỗi đã gặp.** (1) Windows không hỗ trợ `forkserver`: `train.py` dùng `spawn` khi `sys.platform == \"win32\"` (commit `df082bc`). "
  "(2) `nes-py 8.2.1` tràn số trên NumPy 2.x nên cần Python 3.10 và NumPy < 2 (`README.md`). (3) Lỗi biên dịch MSVC/nes-py: [CHỜ: thành viên gặp lỗi mô tả triệu chứng và cách xử lý; repo không có bằng chứng]. Huấn luyện thực tế chạy trong WSL2 Ubuntu.")
P("**Kết quả pytest** (`pytest-log.txt`; chạy trên Linux/WSL, Python 3.10.22, pytest 9.2.0, 28,96 s; ngày chạy [CHỜ]): **35/35 qua**.")
T([["Tệp test", "Qua / tổng", "Điểm theo đề (Mục 5)"],
   ["tests/test_wrappers.py", "7/7", "6"], ["tests/test_model.py", "5/5", "6"],
   ["tests/test_gae.py", "8/8", "9 (GAE)"], ["tests/test_ppo.py", "10/10", "9 (PPO)"],
   ["tests/test_pipeline.py", "5/5", "(kiểm tra tích hợp)"], ["Tổng", "35/35", ""]], [5.5, 3, 8])

H("2. Thiết lập huấn luyện")
P("**Kỹ thuật đã dùng và không dùng (Mục 3.4).** Nhóm chỉ dùng hai kỹ thuật: (i) **đổi siêu tham số** theo từng run (`gamma`, `lr`, `anneal_lr`, `total_steps`, `seed`, `eval_episodes` — xem bảng dưới); và (ii) **học chuyển giao** từ `checkpoints/best_1-1.pt` sang màn thưởng. "
  "Các kỹ thuật **không dùng**: không thêm wrapper định hình phần thưởng (giữ nguyên `env.py` gốc và trọng số mặc định 1; 1; 2; 0,05; 0,05), không đổi kiến trúc mạng (`model: {}`), giữ nguyên tập hành động `simple` (7 nút), không dùng học theo chương trình (curriculum).")
P("**Màn thưởng bắt buộc (Mục 3.3): 3-1**, dùng **học chuyển giao** theo chuỗi `best_1-1.pt` (2,002,944) → `pilot_3-1` (+499,712 bước, đến 2,502,656) → `bonus_3-1` (+5,001,216 bước, đến 7,503,872). **Ngân sách bước mới = 5,500,928 < 10,000,000.** "
  "Ở pilot, `anneal_lr=false` để giữ lr = 1,5e-4 (bằng lr của run 1-1 tại 2,0M trong `progress.csv`; chú thích trong `configs/pilot_3-1.yaml`); nếu bật anneal với `total_steps`=2,5M thì lr khởi đầu chỉ ≈ 3,0e-5 theo `linear_schedule`. Ở bonus, lr = 2,25e-4 giảm tuyến tính về 0 theo `total_steps` 7,5M (đi qua 1,5e-4 tại 2,5M, liền mạch với pilot). "
  "Tiêu chí chọn checkpoint nộp (`best_1-1.pt`, `best_bonus.pt`, và 5-1): [CHỜ: Hải xác nhận] (nếu chọn theo seed 2026 thì là hạn chế vì chọn trên chính giao thức chấm).")
P("**Cấu hình cuối** (`config.yaml` của từng run). Chung cho mọi run: λ = 0,95; ε = 0,2; 16 env × 256 bước; 8 mini-batch; 4 epoch; ent_coef 0,01; vf_coef 0,25; max_grad_norm 0,5; `norm_adv` bật; `clip_vloss` tắt; Adam eps 1e-5; `simple`; frame_skip 4; frame_stack 4; 84×84; NOOP 0–30; chuẩn hóa thưởng bật; trọng số (1; 1; 2; 0,05; 0,05).")
T([["Run", "seed", "γ", "lr", "anneal_lr", "total_steps (config)", "resume"],
   ["1-1 (2026-11-29_09-01-58)", "1", "0,9", "2,5e-4", "true", "5,000,000 (dừng tay ≈2,0M)", "không"],
   ["1-1 sv2_ablation_gamma_099", "1", "0,99", "2,5e-4", "true", "2,000,000", "không"],
   ["3-1 pilot_3-1", "101", "0,9", "1,5e-4", "false", "2,500,000", "best_1-1.pt"],
   ["3-1 bonus_3-1", "202", "0,9", "2,25e-4", "true", "7,500,000", "pilot_3-1 @2,502,656"],
   ["5-1 pilot_5-1", "101", "0,9", "1,5e-4", "false", "2,500,000", "best_1-1.pt"],
   ["5-1 extra_5-1 (theo config)", "202", "0,9", "2,25e-4", "true", "7,500,000", "pilot_5-1 @2,502,656"],
   ["5-1 extra_5-1_ft", "[CHỜ]", "[CHỜ]", "[CHỜ]", "[CHỜ]", "[CHỜ]", "extra_5-1 @6,5M [CHỜ]"]], [4.3, 1.0, 1.0, 1.5, 1.6, 4.2, 3.4])
P("**Màn ngoài danh sách 5-1 (điểm thưởng, công thức 10·min(1, f/0,8)).** 5-1 nằm ngoài danh sách bắt buộc (1-2, 1-4, 2-1, 3-1, 3-3, 4-1, 5-2, 6-1), chuyển giao từ `best_1-1.pt` theo chuỗi `pilot_5-1 → extra_5-1 → extra_5-1_ft`. "
  "**Công thức ngân sách bước mới trên 5-1** = pilot `499,712` + phần `extra_5-1` đã tiêu (kể cả phần bỏ sau 6,5M, tối đa 5,000,000 nếu chạy hết 7,5M) + phần `extra_5-1_ft` < `10,000,000`. Hiện repo mới có `runs/5-1/pilot_5-1`; các ô `[CHỜ]` chờ `runs/5-1/extra_5-1*` và `ket-qua-5-1.json`.")
T([["Run 5-1", "resume từ", "lr / anneal", "Bước đầu → cuối", "flag_rate (evals.csv)", "Kết quả Mục 4 (20 lượt, seed 2026)"],
   ["pilot_5-1", "best_1-1.pt", "1,5e-4 / false", "2,007,040 → 2,502,656", "2,5M: 0,4 (5 lượt, x TB 1927,0)", "không áp dụng (pilot)"],
   ["extra_5-1", "pilot_5-1 @2,5M", "2,25e-4 / true", "[CHỜ] (đã thấy 2,797,568)", "[CHỜ: chưa có evals.csv]", "[CHỜ]"],
   ["extra_5-1_ft", "extra_5-1 @6,5M (theo Hải báo)", "[CHỜ: chờ config.yaml]", "[CHỜ] → [CHỜ]", "[CHỜ: chưa có evals.csv]", "[CHỜ tệp]; theo Hải báo @7,000,064: f=0,85, x TB 2914 (VƯỢT)"]], [2.3, 2.7, 2.5, 3.0, 3.1, 3.4])
P("**Phần cứng và thời gian** (đo thật, `report/phan-cung-va-thoi-gian.md`): Windows + WSL2 Ubuntu; CPU Intel Core i5-12400F (6 lõi, 12 luồng); RAM cấp cho WSL2 7,6 GiB; Python 3.10; thiết bị tính toán thực tế (CPU/GPU): [CHỜ: xác nhận; `config.yaml` ghi `device: auto`]. Giờ ghi theo giờ Việt Nam; sps = bước mới / thời lượng.")
T([["Run", "Thời lượng", "Bước cuối", "sps"],
   ["1-1 baseline (γ=0,9) / γ=0,99", "01:07:40 / 01:06:41", "2,007,040 / 2,002,944", "494,7 / 501,0"],
   ["3-1 pilot_3-1 / bonus_3-1", "00:18:11 / 03:04:54 (tổng 03:23:05)", "2,502,656 / 7,503,872 (+5,5M)", "459,4 / 451,0"],
   ["4-2 / 5-1 / 7-1 pilot", "00:20:39 / 00:22:48 / 00:20:58", "2,502,656 (+500k)", "404,6 / 366,5 / 398,5"],
   ["5-1 extra_5-1 / extra_5-1_ft", "[CHỜ: đang chạy]", "[CHỜ] (extra_5-1: 2,797,568 khi xuất)", "[CHỜ] (469,6 khi xuất)"]], [4.8, 4.9, 4.3, 3.0])
P("Ghi chú: `pilot_2-1` chạy 2 đợt (≈41 phút máy), `bonus_2-1` 00:39:04 tới 3,489,792 rồi dừng (xem Mục 5).")
F((FIG + "pilots_x_trend.png", "Hình 1. x_pos TB theo mốc 100k của 6 pilot (progress.csv, 2,0M–2,5M). Dùng để chọn màn (Mục 5)."))

H("3. Đường cong học")
P("Mỗi hình gồm 6 đồ thị theo `global_step`: lợi tức, x_pos, flag_rate (100 lượt huấn luyện gần nhất), entropy, approx_kl, clipfrac (nguồn: `progress.csv`). Các hình khác (`curves_1-1_gamma099.png`, `curves_1-2_pilot.png`, `curves_2-1_pilot.png`, `curves_3-1_pilot.png`) có trong `analysis/figures/`, dành cho slide.")
F((FIG + "curves_1-1_gamma09.png", "Hình 2. Màn 1-1, γ=0,9 (runs/1-1/2026-11-29_09-01-58)."),
  (FIG + "curves_3-1_pilot_bonus.png", "Hình 3. Màn 3-1: pilot (2,0M–2,5M) và bonus (2,5M–7,5M); đường dọc: bước 2,502,656."))
P("**Hình 2 (1-1).** Lợi tức tăng 13,5 → 101,7 và x_pos TB 509 → 3116 trong 2,0M bước; flag_rate 0,59 ở 0,50M, 0,82 ở 1,00M, 0,98 ở 2,00M (lần đầu ≥ 0,8 tại bước 831,488). Entropy giảm 1,94 → 0,65. approx_kl tối đa 0,041 và clipfrac tối đa 0,170; lr giảm 2,5e-4 → 1,5e-4 (lịch lr tính theo `total_steps` 5M, run dừng tay ở 2,0M).")
P("**Hình 3 (3-1).** Pilot: x_pos TB 476 → 1609, flag_rate 0,0, lợi tức 12,7 → 51,0, approx_kl tối đa 0,0356 và clipfrac tối đa 0,203 (đỉnh clipfrac toàn chuỗi); approx_kl toàn cục tối đa 0,0511 tại bước 2,719,744 (đầu bonus). Bonus: flag_rate đạt ≥ 0,8 lần đầu ở bước 3,936,256 (`progress.csv`), cuối run 0,95, x_pos TB 3163,5, lợi tức 107,0. "
  "Entropy giảm 0,948 → 0,643 (thấp nhất 0,552) và không về 0 ở cuối run. **approx_kl và clipfrac về 0 ở cuối run**: lần đầu bằng 0 tại bước 7,475,200 và 7,393,280, khi lr đã xuống 8,7e-7 và 3,3e-6 (cột `lr`). "
  "Cột `lr` khớp 2,25e-4×(1−bước/7,5M) với sai lệch tối đa 1,2e-7, nên việc approx_kl/clipfrac về 0 phù hợp với `anneal_lr` đưa lr về 0; chưa có đối chứng tắt anneal nên không khẳng định nhân quả.")

H("4. Thí nghiệm so sánh γ = 0,9 so với γ = 0,99 (màn 1-1)")
P("**Giả thuyết:** γ=0,99 (tầm nhìn xa hơn) cho tốc độ hội tụ khác γ=0,9 trên 1-1; chưa có số liệu để dự đoán chiều. Hai run so sánh: `runs/1-1/2026-11-29_09-01-58` (γ=0,9) và `runs/1-1/sv2_ablation_gamma_099` (γ=0,99), cùng seed 1. "
  "`runs/1-1/sv2_gamma099_fair` (cùng `total_steps` 5M, dừng tay ở 2,0M) và seed 2 (`configs/sv3_seed2_baseline.yaml`): [CHỜ: chưa chạy].")
P("**Hạn chế (quan trọng):** ngoài γ, hai run khác `total_steps` (5,000,000 so với 2,000,000), nên với `anneal_lr=true` lịch lr khác nhau: tại 2,0M, lr của γ=0,9 ≈ 1,5e-4 còn γ=0,99 ≈ 0 (`progress.csv`). Sự khác biệt vì vậy **không quy hoàn toàn cho γ**. Cỡ mẫu đánh giá chỉ 5 lượt/mốc (1 lượt = 0,2) và 1 seed.")
T([["Bước", "γ=0,9: eval flag / x TB", "γ=0,99: eval flag / x TB", "γ=0,9: train flag (100 lượt)", "γ=0,99: train flag"],
   ["503,808", "0,8 / 2758,8", "0,0 / 2197,6", "0,59", "0,02"],
   ["1,003,520", "0,8 / 2888,6", "0,6 / 2748,6", "0,82", "0,53"],
   ["1,503,232", "1,0 / 3161,0", "0,8 / 3082,4", "0,90", "0,86"],
   ["2,002,944", "1,0 / 3161,0", "1,0 / 3161,0", "0,98", "0,95"]], [2.2, 3.7, 3.7, 3.7, 3.7])
F((FIG + "compare_gamma_09_vs_099.png", "Hình 4. So sánh γ=0,9 và γ=0,99 trên 1-1. Lưu ý: hai run khác total_steps (5M và 2M) nên khác lịch lr."))
P("**Kết quả và kết luận.** Bước đầu tiên đạt flag_rate ≥ 0,8: eval 503,808 (γ=0,9) so với 1,503,232 (γ=0,99); train 831,488 so với 1,368,064. Cả hai đều đạt 1,0 ở eval 2,002,944. "
  "Trong thiết lập hiện có, γ=0,9 đạt ngưỡng sớm hơn ở cả hai cách đo; nguyên nhân thuộc về γ hay lịch lr là **giả thuyết** cần `gamma099_fair` và thêm seed để kiểm chứng.")

H("5. Phân tích thất bại")
P("**Chọn màn thưởng và so sánh 2-1 với 3-1.** Ở bước 2,502,656 hai pilot sát nhau (`x_pos` TB progress: 2-1 = 1614,7; 3-1 = 1609,0; eval 5 lượt: 1711,6 và 1453,2; `flag_rate` 0,0). "
  "Trong `bonus_2-1`, dữ liệu cho thấy **2-1 vẫn tiến** (`x_pos` TB tăng từ 1151,8 lên 1985,1 khi dừng ở 3,489,792), nhưng **chậm hơn 3-1 ở cùng số bước**: tại 3,489,792, `bonus_2-1` có `x_pos` TB 1985,1 và `flag_rate` huấn luyện 0,0 (eval 3,0M: 0,0, x TB 1914,0), còn `bonus_3-1` đạt `x_pos` TB 2415,0 và `flag_rate` huấn luyện 0,47 (rồi chạy đủ 7,5M, đạt 0,95 theo Mục 4). "
  "Lý do chọn 3-1 và dừng 2-1: [CHỜ: Hải xác nhận].")
F((FIG + "failure_3-1_by_checkpoint.png", "Hình 5. bonus_3-1: x cuối từng lượt theo mốc đánh giá (10 lượt/mốc; đỏ = trung bình)."),
  (FIG + "failure_3-1_final.png", "Hình 6. ket-qua-3-1.json (best_bonus.pt, seed 2026): histogram x cuối 20 lượt."))
P("**Kết quả cuối 3-1 (Hình 6).** 19/20 lượt chạm cờ (x = 3193); lượt thứ 11 chết ở x = 776 sau 81 bước (`steps` trong JSON); `mean_x_pos` = 3072,15. "
  "**Theo mốc bước (Hình 5, `evals.csv`).** `flag_rate` qua 10 mốc: 0,1; 0,6; 0,4; 0,6; 0,6; 0,6; 0,9; 0,9; 0,8; 1,0 (x TB 1922,6 → 3193,0). Có 35/100 lượt không chạm cờ; ở 3,0M, 7/9 lượt thất bại dừng ở x ≈ 1648–1651 (1650 ba lượt, 1651 hai lượt); từ 6,0M còn 1–2 lượt/mốc (x = 2644; 2931; 1464; 1783). "
  "Nguyên nhân dừng ở x ≈ 1650: *giả thuyết* do chướng ngại hoặc khoảng trống tại vùng đó ([CHỜ: xem video để xác nhận]).")
P("**Các pilot khác** (500k bước từ `best_1-1.pt`; Hình 1, `evals.csv`): ở 2,5M, x TB progress của 1-2 / 4-2 / 7-1 là 1038,1 / 1527,9 / 1281,0; eval 5 lượt là 992,4 / 1428,4 / 1503,4 (`flag_rate` 0,0). Mức tăng 100k bước cuối: 1-2 (+5,4), 4-2 (+52,1), 7-1 (−161,7). Vậy 1-2 và 7-1 gần như chững quanh 1000–1500, còn 4-2 vẫn tăng; với 0,5M bước chưa đủ kết luận các màn này khó hơn (*giả thuyết*). Riêng 5-1: eval x TB 1927,0, `flag_rate` 0,4 (2/5 lượt tới x = 3177). "
  "**Đã thử:** chuyển giao 6 màn ở mức pilot; mở rộng 3-1 tới 7,5M; mở rộng 2-1 tới 3,49M rồi dừng; mở rộng 5-1 (đang chạy, Mục 2). Chưa thử định hình phần thưởng.")

H("6. Phân công")
P("Đóng góp tổng hợp từ `git log` (tệp, ngày); phần không để lại commit (chạy máy ngoài commit, vẽ hình thủ công, viết báo cáo, làm slide) ghi `[CHỜ XÁC NHẬN]`. Không ước lượng tỉ lệ phần trăm.")
T([["Thành viên (tài khoản git)", "Đóng góp có bằng chứng trong git (tệp, ngày)", "Phần ngoài commit"],
   ["SV1 – Hải (`TrinhTuanHai`; merge PR dưới tên `GoatChoy`)", "11-21: khung dự án, `requirements.txt`, cấu trúc `mario_ppo/` & `tests/` (`c1df2b0`, `5afab5c`, `4a166b9`). 11-25: `mario_ppo/ppo.py` (`758d4f8`). 11-29: run 1-1 (`dfbc2cb`). 12-02: run γ=0,99 (`8c44b71`), pilot 1-2/2-1/3-1 (`eef896a`). 12-14: `bonus_3-1`, `bonus_2-1`, pilot 4-2/5-1/7-1, `best_bonus.pt`, `ket-qua-{1-1,3-1}.json`, `pytest-log.txt` (`83f7552`). 12-15: `1-1.mp4`, `3-1.mp4` qua nhánh `BonkChoy` (`eca5220`, `1eb4cc7`); merge 6 PR (`GoatChoy`).", "Chạy máy `extra_5-1`/`extra_5-1_ft`, viết báo cáo, slide: [CHỜ XÁC NHẬN]"],
   ["SV2 – Đức (`DucNguyen22-HP`)", "10-21: khởi tạo repo (`e31c6b7`). 11-26: `compute_gae` (`f52c082`), `FrameSkip`/`GrayResize`/`ScalarizeReward` (`6137d80`), sửa `spawn` Windows ở `train.py` (`df082bc`). 12-02: config pilot 1-2/2-1/3-1, `compare_pilots.py`, `best_1-1.pt` (`c18d410`), `.gitignore` (`c76582b`), `package_submission.py` (`75794fd`). 12-06: 6 config `bonus_*`/`gamma099_fair`/`pilot_extra_*` (`ac881d0`). 12-15: 5 hình bổ sung (`e0c8d74`), `phan-cung-va-thoi-gian.md` (`6caeea1`).", "Biên tập báo cáo nháp, slide: [CHỜ XÁC NHẬN]"],
   ["SV3 – Hồng Anh (`khongten124`)", "11-27: `ActorCritic` CNN trong `mario_ppo/model.py` (`1d5c19c`). 12-06: `compare_gamma.py`, `make_tables.py`, cập nhật `plot_curves.py`/`plot_failure_analysis.py`, 9 hình PNG trong `analysis/figures/` (`f8d08d5`). 12-14: `configs/extra_5-1.yaml` (`cc88f64`).", "Viết báo cáo, slide: [CHỜ XÁC NHẬN]"]], [3.4, 10.6, 3.0])

H("7. Thảo luận và hạn chế")
P("**Điểm mạnh và yếu của PPO trong bài toán này.** PPO cắt tỉ số xác suất (`clipped_policy_loss`, ε = 0,2) giữ mức đổi chính sách nhỏ (`approx_kl` tối đa 0,041 trên 1-1 và 0,051 trên 3-1; `clipfrac` ≤ 0,203), cho phép học trực tiếp từ điểm ảnh đạt `flag_rate` 1,00 (1-1) và 0,95 (3-1) mà không cần mẹo định hình phần thưởng. "
  "Điểm yếu là tính on-policy (vứt bỏ mẫu sau mỗi lần cập nhật): 1-1 cần ≈2,0M bước (68 phút), 3-1 cần thêm 5,5M bước mới (3 giờ 23 phút) dù đã chuyển giao từ 1-1; các màn khác chưa chạm cờ sau 0,5M bước pilot (trừ 5-1 đạt 0,4). Ngoài ra, hiệu năng nhạy với lịch lr và siêu tham số (khác biệt tốc độ học giữa hai run γ=0,9 và 0,99 khi đổi `total_steps`).")
P("**Điều kiện áp dụng.** Cách tiếp cận dựa trên hai điều kiện: (i) trình giả lập chạy song song đủ nhanh trên CPU (16 env + `FrameSkip=4` đạt 366–553 sps trên i5-12400F, tức ~1,5k–2,2k khung NES/giây); (ii) phần thưởng véc-tơ có thành phần tiến sang phải `x_pos` dày đặc (`ScalarizeReward`), tạo tín hiệu liên tục trước khi chạm cờ; nếu chỉ có thưởng thưa ở cuối màn, PPO khó khám phá được (*giả thuyết*).")
P("**Độ phức tạp tính toán và bộ nhớ.** Mỗi vòng cập nhật (`train.py` L100–104, `ppo.py` L140–179) thu `B = N×T = 16×256 = 4,096` bước tác tử (16,384 khung NES), thực hiện 4,096 lượt `act()` không gradient, sau đó lặp `update_epochs = 4` × `num_minibatches = 8` = **32 bước gradient** trên mini-batch 512 mẫu (16,384 lượt lan truyền xuôi+ngược/vòng) với `ActorCritic` **1,688,232 tham số** (≈6,44 MB float32; checkpoint ~20,3 MB gồm trạng thái Adam). "
  "Bộ nhớ đệm rollout lưu `b_obs` kiểu `uint8` chiếm **110,25 MiB** (tổng đệm 110,38 MiB); việc không import `torch` trong 16 tiến trình con (`train.py` L25, ước tính tiết kiệm ~300 MB/tiến trình) giúp tiến trình nằm gọn trong 7,6 GiB RAM WSL2.")
P("**Hạn chế thực nghiệm.** (1) Mọi cấu hình chỉ chạy **1 seed**, chưa đo phương sai giữa các seed (`sv3_seed2_baseline.yaml` chưa chạy). "
  "(2) Đánh giá trung gian dùng 5 lượt (1-1, pilot) hoặc 10 lượt (`bonus_3-1`), nên `flag_rate` rời rạc (bước nhảy 0,2 hoặc 0,1) và dao động mạnh (0,6 → 0,4 → 0,6 ở `bonus_3-1`). "
  "(3) Thí nghiệm so sánh γ chưa công bằng do lệch `total_steps` (5M vs 2M → lệch lịch lr). "
  "(4) Nếu checkpoint nộp (đặc biệt trên 5-1) được chọn dựa trên điểm chạy thử với seed 2026 thì sẽ có nguy cơ quá khớp vào chính tập 20 điểm xuất phát chấm điểm ([CHỜ: Hải xác nhận tiêu chí chọn]).")


# ------------------------------------------------------------------ MARKDOWN
def md():
    out = []
    for b in B:
        k = b[0]
        if k == "title": out.append("# " + b[1] + "\n")
        elif k == "h": out.append("\n## " + b[1] + "\n")
        elif k == "p": out.append(b[1] + "\n")
        elif k == "t":
            r = b[1]; out.append("| " + " | ".join(r[0]) + " |"); out.append("|" + "---|" * len(r[0]))
            out += ["| " + " | ".join(x) + " |" for x in r[1:]]; out.append("")
        elif k == "f":
            for fn, cap in b[1]: out.append(f'<img src="../{fn}" width="320" alt="{cap}"> \n*{cap}*\n')
    return "\n".join(out)


# ------------------------------------------------------------------ DOCX
def run_fmt(par, text, size=10.5):
    """Hỗ trợ **đậm**, *nghiêng*, `mã`."""
    import re
    for tok in re.split(r"(\*\*.+?\*\*|\*.+?\*|`.+?`)", text):
        if not tok: continue
        if tok.startswith("**"): r = par.add_run(tok[2:-2]); r.bold = True
        elif tok.startswith("`"): r = par.add_run(tok[1:-1]); r.font.name = "Consolas"
        elif tok.startswith("*") and len(tok) > 2: r = par.add_run(tok[1:-1]); r.italic = True
        else: r = par.add_run(tok)
        r.font.size = Pt(size)


def spacing(par, before=0, after=3):
    f = par.paragraph_format; f.space_before = Pt(before); f.space_after = Pt(after); f.line_spacing = 1.0


def docx():
    d = Document()
    s = d.sections[0]
    s.page_width, s.page_height = Cm(21), Cm(29.7)
    s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Cm(2)
    st = d.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(10.5)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    for idx, b in enumerate(B):
        k = b[0]
        is_last = idx == len(B) - 1
        if k == "title":
            p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(b[1]); r.bold = True; r.font.size = Pt(13); spacing(p, 0, 4)
        elif k == "h":
            p = d.add_paragraph(); r = p.add_run(b[1]); r.bold = True; r.font.size = Pt(11.5); spacing(p, 6, 2)
            p.paragraph_format.keep_with_next = True
        elif k == "p":
            p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; run_fmt(p, b[1]); spacing(p)
        elif k == "t":
            rows, w = b[1], b[2]
            t = d.add_table(rows=len(rows), cols=len(rows[0])); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
            for i, row in enumerate(rows):
                for j, c in enumerate(row):
                    cell = t.cell(i, j); cell.text = ""
                    if w: cell.width = Cm(w[j])
                    par = cell.paragraphs[0]; spacing(par, 0, 0); run_fmt(par, c, 9)
                    if i == 0:
                        for r in par.runs: r.bold = True
            if not is_last:
                spacing(d.add_paragraph(), 0, 2)
        elif k == "f":
            figs = b[1]
            t = d.add_table(rows=2, cols=len(figs)); t.alignment = WD_TABLE_ALIGNMENT.CENTER
            for j, (fn, cap) in enumerate(figs):
                c = t.cell(0, j); c.width = Cm(8.6); par = c.paragraphs[0]; par.alignment = WD_ALIGN_PARAGRAPH.CENTER
                par.add_run().add_picture(fn, width=Cm(8.5)); spacing(par, 0, 0)
                c2 = t.cell(1, j); c2.width = Cm(8.6); p2 = c2.paragraphs[0]; p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
                run_fmt(p2, cap, 9); spacing(p2, 0, 0)
            if not is_last:
                spacing(d.add_paragraph(), 0, 2)
    d.save("report/bao-cao.docx")


if __name__ == "__main__":
    Path("report/bao-cao.md").write_text(md(), encoding="utf-8")
    docx()
    print("ok")
