"""Sinh report/bao-cao.md và report/bao-cao.docx từ cùng một nội dung.
Chạy: .venv\Scripts\python.exe report/build_report.py
Số liệu đọc từ runs/, ket-qua-*.json, analysis/eval_extra/, pytest-log.txt, configs/, mario_ppo/, report/phan-cung-va-thoi-gian.md."""
from pathlib import Path
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

FIG = "analysis/figures/"
B = []


def H(t): B.append(("h", t))
def P(t): B.append(("p", t))
def T(rows, widths=None): B.append(("t", rows, widths))
def F(*figs): B.append(("f", figs))


# ------------------------------------------------------------------ NỘI DUNG
B.append(("title", "DẠY MARIO VƯỢT MÀN BẰNG PPO (PROXIMAL POLICY OPTIMIZATION)"))
B.append(("authors",
          "Nhóm 14  —  Học phần Học tăng cường (HK1 2026–2027)\n"
          "SV1: Trịnh Tuấn Hải (24022318)   •   SV2: Nguyễn Minh Đức (24022294)   •   SV3: Tống Đức Hồng Anh (24022258)"))

B.append(("abstract",
          "Màn **1-1** (Mục 3.2): `flag_rate` = **1,00** (20/20 lượt, seed 2026, `ket-qua-1-1.json`, `checkpoints/best_1-1.pt`, bước `2,002,944`; `1-1.mp4`). "
          "Màn thưởng bắt buộc **3-1** (thuộc danh sách 1-2, 1-4, 2-1, 3-1, 3-3, 4-1, 5-2, 6-1; Mục 3.3, chuyển giao từ `best_1-1.pt`): `flag_rate` = **0,95** (19/20 lượt, seed 2026, `ket-qua-3-1.json`, `checkpoints/best_bonus.pt`, bước `7,503,872`; `3-1.mp4`; ngân sách bước mới `5,500,928 < 10,000,000`). "
          "Màn thưởng ngoài danh sách **5-1** (chuyển giao từ `best_1-1.pt`): `flag_rate` = **0,85** (17/20 lượt, seed 2026, `ket-qua-5-1.json`, `checkpoints/best_extra_5-1.pt`, bước `7,000,064`, `mean_x_pos = 2913,95`; `5-1.mp4`; tổng bước mới đã tiêu `6,615,040 < 10,000,000`; điểm thưởng `10·min(1, 0,85/0,8) = 10,0/10`). "
          "Bộ kiểm thử `pytest` đạt **35/35 qua**. Ghi chú: `runs/1-1/2026-11-29_09-01-58` đặt tên theo giờ UTC của WSL."))

H("1. Cài đặt")
P("**Wrapper** (`mario_ppo/wrappers.py`). *FrameSkip* lặp hành động `skip=4` khung, cộng véc-tơ phần thưởng (`float32`), dừng sớm khi lượt kết thúc/bị cắt, trả max theo từng điểm ảnh của hai khung cuối (chống nhấp nháy sprite NES). "
  "*GrayResize* đổi RGB sang xám theo độ sáng (`cv2.COLOR_RGB2GRAY`), co về `84×84` bằng `INTER_AREA`. "
  "*ScalarizeReward* tính `w·r` với `w = (1; 1; 2; 0,05; 0,05)`, giữ véc-tơ gốc ở `info[\"vector_reward\"]`, ném `ValueError` nếu sai số trọng số. Đầu vào mạng: 4 khung xám `84×84` xếp chồng.")
P("**GAE & PPO** (`mario_ppo/ppo.py`). `compute_gae` duyệt lùi: lượt kết thúc thật (`terminated`) không bootstrap (tương lai 0); lượt bị cắt (`truncated`) bootstrap bằng `final_values` và cắt truy hồi GAE; cuối đoạn thu chưa kết thúc bootstrap bằng `last_value`. "
  "`clipped_policy_loss = −mean(min(ρA, clip(ρ, 1±ε)A))`; `value_loss = mean((V−R)²)` kèm biến thể cắt; `approx_kl_and_clipfrac` đo `kl = mean((ρ−1)−log ρ)` và tỉ lệ `|ρ−1| > ε`; `ppo_loss` cộng hệ số `vf_coef`, trừ `ent_coef·entropy`, chuẩn hóa lợi thế khi `norm_adv=true`; `ppo_update` chạy `update_epochs` epoch × `num_minibatches` mini-batch, cắt chuẩn gradient, hỗ trợ dừng sớm `target_kl` (`None` = tắt). "
  "**ActorCritic** (`mario_ppo/model.py`): CNN Nature-DQN (Conv `32@8×8/4 → 64@4×4/2 → 64@3×3/1 → FC 512`, ReLU, khởi tạo trực giao; **1,688,232 tham số**), đầu chính sách `gain=0,01` (gần đều ban đầu), đầu giá trị 1 số; `forward` chuẩn hóa `uint8/255`.")
P("**Tuân thủ quy định (Mục 3.5).** (1) `mario_ppo/evaluate.py` và `mario_ppo/env.py` (kể cả phần `eval_mode`) giữ nguyên commit gốc `4a166b9`. "
  "(2) Đầu vào mạng chỉ gồm 4 khung xám `84×84`; không đọc RAM, tọa độ hay `info` vào `ActorCritic`. "
  "(3) Không dùng trọng số ngoài nhóm; mọi `resume` đều trỏ vào checkpoint nội bộ. "
  "(4) Mọi checkpoint nộp tái tạo được từ `config.yaml`: `best_1-1.pt` từ `runs/1-1/2026-11-29_09-01-58`; `best_bonus.pt` từ chuỗi `pilot_3-1 → bonus_3-1`; `best_extra_5-1.pt` từ chuỗi `pilot_5-1 → extra_5-1 → extra_5-1_ft` (checkpoint trung gian không lưu trên git).")
P("**Lỗi đã gặp & kiểm thử.** (1) Windows không hỗ trợ `forkserver`: `train.py` dùng `spawn` khi `sys.platform == \"win32\"` (`df082bc`). (2) `nes-py 8.2.1` tràn số trên NumPy 2.x nên dùng Python 3.10 và NumPy < 2 (`README.md`). "
  "(3) Lỗi build `nes-py` trên Windows: trên máy Đức, `uv pip install` báo lỗi build `nes-py==8.2.1`: \"Microsoft Visual C++ 14.0 or greater is required\"; trên máy Hồng Anh (theo lời bạn ấy), `nes-py 8.2.1` không có wheel sẵn cho Python 3.10 nên bạn ấy biên dịch từ mã nguồn thành wheel cục bộ `nes_py-8.2.1-cp310-cp310-win_amd64.whl` rồi cài bằng `pip` vào `.venv` (Python 3.10, `numpy < 2`). Huấn luyện của Hải và `pytest` chạy trên WSL2. "
  "Kết quả `pytest` (`pytest-log.txt`, chạy ngày 13/12/2026, khoảng 22:40, WSL2 (Ubuntu), Python 3.10.22, pytest 9.2.0, 28,96 s): **35/35 qua**.")
T([["Tệp test", "Qua / tổng", "Điểm theo đề (Mục 5)"],
   ["tests/test_wrappers.py", "7/7", "6"], ["tests/test_model.py", "5/5", "6"],
   ["tests/test_gae.py", "8/8", "9 (GAE)"], ["tests/test_ppo.py", "10/10", "9 (PPO)"],
   ["tests/test_pipeline.py", "5/5", "(tích hợp)"], ["Tổng", "35/35", ""]], [5.5, 3, 8.5])

H("2. Thiết lập huấn luyện")
P("**Kỹ thuật đã dùng và không dùng (Mục 3.4).** Nhóm dùng hai kỹ thuật: (i) **đổi siêu tham số** theo từng run (`gamma`, `lr`, `anneal_lr`, `total_steps`, `seed`, `eval_episodes`) và (ii) **học chuyển giao** từ `best_1-1.pt`. "
  "**Không dùng:** wrapper định hình phần thưởng (giữ nguyên `env.py` và trọng số mặc định `1; 1; 2; 0,05; 0,05`), đổi kiến trúc mạng (`model: {}`), đổi tập hành động (giữ `simple`, 7 nút), hay curriculum.")
P("**Màn thưởng bắt buộc 3-1 (Mục 3.3):** chuyển giao theo chuỗi `best_1-1.pt` (`2,002,944`) → `pilot_3-1` (`+499,712`, đến `2,502,656`) → `bonus_3-1` (`+5,001,216`, đến `7,503,872`). **Ngân sách bước mới = 5,500,928 < 10,000,000.** "
  "Ở pilot, `anneal_lr=false` để giữ `lr=1,5e-4` (khớp `lr` của 1-1 tại `2,0M`; nếu bật anneal với `total_steps=2,5M`, `lr` đầu chỉ còn ≈`3,0e-5`). Ở `bonus_3-1` và `extra_5-1`, `lr=2,25e-4` giảm tuyến tính trên `7,5M` bước (đi qua `1,5e-4` tại `2,5M`, liền mạch với pilot).")
P("**Cấu hình cuối** (`config.yaml`). Chung mọi run: `λ=0,95`, `ε=0,2`, `16 env × 256 bước`, `8 mini-batch`, `4 epoch`, `ent_coef=0,01`, `vf_coef=0,25`, `max_grad_norm=0,5`, `norm_adv=true`, `clip_vloss=false`, `adam_eps=1e-5`, `simple`, `frame_skip=4`, `frame_stack=4`, `84×84`, `noop_max=30`, `normalize_reward=true`, trọng số `(1; 1; 2; 0,05; 0,05)`.")
T([["Run", "seed", "γ", "lr", "anneal", "total_steps", "resume"],
   ["1-1 (2026-11-29_09-01-58)", "1", "0,9", "2,5e-4", "true", "5,000,000 (dừng ≈2,0M)", "không"],
   ["1-1 sv2_gamma099_fair", "1", "0,99", "2,5e-4", "true", "5,000,000 (dừng ≈2,04M)", "tự resume @503,808"],
   ["3-1 pilot_3-1 / bonus_3-1", "101 / 202", "0,9", "1,5e-4 / 2,25e-4", "false / true", "2,5M / 7,5M", "best_1-1 / pilot_3-1"],
   ["5-1 pilot_5-1 / extra_5-1", "101 / 202", "0,9", "1,5e-4 / 2,25e-4", "false / true", "2,5M / 7,5M", "best_1-1 / pilot_5-1"],
   ["5-1 extra_5-1_ft", "202", "0,9", "5,0e-5", "true", "8,000,000 (dừng 7,61M)", "extra_5-1 @6,500,352"]], [4.3, 1.5, 0.9, 2.3, 1.6, 3.2, 3.2])
P("**Màn ngoài danh sách 5-1 (điểm thưởng = `10·min(1, f/0,8)`).** Chuyển giao theo chuỗi `pilot_5-1 → extra_5-1 → extra_5-1_ft`. "
  "**Ngân sách bước mới trên 5-1:** `pilot_5-1` (`2,502,656 − 2,002,944 = 499,712`) + `extra_5-1` (`7,503,872 − 2,502,656 = 5,001,216`) + `extra_5-1_ft` (`7,614,464 − 6,500,352 = 1,114,112`) = **6,615,040 < 10,000,000** (tính cả phần bỏ); dòng chuyền của checkpoint nộp (`7,000,064`) là `7,000,064 − 2,002,944 = 4,997,120`. "
  "`checkpoints/best_extra_5-1.pt` trùng từng byte với `runs/5-1/extra_5-1_ft/checkpoints/step_007000064.pt` (Hải xác nhận bằng `cmp` và SHA256), và `ket-qua-5-1.json` ghi đúng checkpoint là `checkpoints/best_extra_5-1.pt`, `global_step = 7,000,064`. "
  "Với `f = 0,85` từ `ket-qua-5-1.json`, điểm thưởng = **10,0 / 10**.")
T([["Run 5-1", "resume từ", "lr / anneal", "Bước đầu → cuối", "evals.csv (mốc đáng chú ý)"],
   ["pilot_5-1", "best_1-1.pt", "1,5e-4 / false", "2,007,040 → 2,502,656", "2,5M: 0,4 (5 lượt, x TB 1927,0)"],
   ["extra_5-1", "pilot_5-1 @2,502,656", "2,25e-4 / true", "2,506,752 → 7,503,872", "3,0M–6,0M: 0,4–0,6; 6,5M: 0,8; 7,0M: 0,7; 7,5M: 0,8 (10 lượt)"],
   ["extra_5-1_ft", "extra_5-1 @6,500,352", "5,0e-5 / true", "6,504,448 → 7,614,464", "7,0M: 0,8 (x TB 2941,8); 7,5M: 0,7 (x TB 2884,6)"]], [2.3, 3.2, 2.4, 3.5, 5.6])
P("*Ghi chú bảng trên:* cột *Bước đầu* ghi dòng đầu tiên trong `progress.csv` (sau 1 rollout đầu tiên `4,096` bước kể từ mốc `resume`); ngân sách bước mới được tính từ chính mốc `resume` (`2,002,944`; `2,502,656`; `6,500,352`).")
T([["Checkpoint 5-1 đánh giá Mục 4 (20 lượt, seed 2026)", "flag_rate", "mean_x_pos", "Nguồn bằng chứng"],
   ["extra_5-1 @ 6,500,352", "0,70", "2894,5", "`analysis/eval_extra/ket-qua-5-1-65m.json`"],
   ["extra_5-1 @ 7,000,064", "0,75", "3015", "Theo Hải báo (chưa có tệp JSON trong repo)"],
   ["extra_5-1 @ 7,503,872", "0,65", "2863,8", "`analysis/eval_extra/ket-qua-5-1-75m.json`"],
   ["**extra_5-1_ft @ 7,000,064 (`best_extra_5-1.pt`)**", "**0,85**", "**2913,95**", "`ket-qua-5-1.json` (VƯỢT, nộp bài)"]], [6.2, 1.8, 2.2, 6.8])
P("**Phần cứng, thiết bị và thời gian** (số liệu đo thực tế trong quá trình huấn luyện). "
  "*Máy thứ nhất (Hải):* Windows + WSL2 Ubuntu; CPU Intel Core i5-12400F (6 lõi / 12 luồng); RAM WSL2 7,6 GiB; GPU NVIDIA GeForce RTX 3060 (`torch.cuda.is_available() = True`); Python 3.10. "
  "*Máy thứ hai (Hồng Anh, chạy `sv2_gamma099_fair`):* Windows 11 Home (chạy trực tiếp, không WSL); CPU AMD Ryzen 7 7735H (8 lõi / 16 luồng); RAM 16 GB (15,2 GB khả dụng); `torch 2.14.1+cpu` (`torch.cuda.is_available() = False`, chạy hoàn toàn trên CPU); Python 3.10 (`.venv`). "
  "*Thiết bị:* `device: auto` được phân giải thành `torch.device(\"cuda\" if torch.cuda.is_available() else \"cpu\")` (`mario_ppo/train.py` L57–61; mạng đặt trên `device` ở L88, `batch` chuyển lên `device` trước `ppo_update` ở L163; bộ đệm rollout L102–104, `compute_gae` L158 và 16 môi trường giả lập `AsyncVectorEnv` L28–35 chạy trên CPU). "
  "Riêng `sv2_gamma099_fair` bị ngắt `BrokenPipeError` lúc ~13h48; do `train.py` ghi CSV chế độ append, Hồng Anh đã cắt tay các dòng `global_step > 503,808` (giữ đúng 123 dòng đầu `4,096–503,808`) trước khi `resume` từ `step_000503808.pt` (`123 + (2,035,712 − 503,808)/4,096 = 497` dòng).")
T([["Run", "Thời lượng đo thật (HH:MM:SS)", "Bước cuối (`progress.csv`)", "sps"],
   ["1-1 baseline (γ=0,9; ckpt best_1-1 tại 2,002,944)", "01:07:40", "2,007,040", "494,7"],
   ["1-1 ablation γ=0,99 (bản thử đầu)", "01:06:41", "2,002,944", "501,0"],
   ["1-1 sv2_gamma099_fair (máy Hồng Anh)", "≈ 02:52:00 (gồm đoạn trước khi ngắt lúc ~13h48)", "2,035,712", "251,8 (2,0M) / 252,1 (cuối)"],
   ["3-1 pilot_3-1 / bonus_3-1", "00:18:11 / 03:04:54 (tổng 03:23:05)", "2,502,656 / 7,503,872", "459,4 / 451,0"],
   ["4-2 / 5-1 / 7-1 pilot", "00:20:39 / 00:22:48 / 00:20:58", "2,502,656 (+500k)", "404,6 / 366,5 / 398,5"],
   ["5-1 extra_5-1 / extra_5-1_ft", "02:47:34 / 00:37:54", "7,503,872 / 7,614,464", "497,7 / 490,6"]], [4.8, 5.1, 3.4, 3.7])
F((FIG + "pilots_x_trend.png", "Hình 1. x_pos TB theo mốc 100k của 6 pilot (progress.csv, 2,0M–2,5M)."))

H("3. Đường cong học")
P("Mỗi hình có 6 đồ thị theo `global_step`: lợi tức, `x_pos`, `flag_rate` (trung bình trượt 100 lượt train), `entropy`, `approx_kl`, `clipfrac` (nguồn: `progress.csv`). Các hình pilot riêng lẻ và `curves_1-1_gamma099_fair.png` có trong `analysis/figures/`, dành cho slide.")
F((FIG + "curves_1-1_gamma09.png", "Hình 2. Màn 1-1, γ=0,9 (runs/1-1/2026-11-29_09-01-58)."),
  (FIG + "curves_3-1_pilot_bonus.png", "Hình 3. Màn 3-1: pilot (2,0M–2,5M) + bonus (2,5M–7,5M); vạch dọc: 2,502,656."))
P("**Hình 2 (Màn 1-1, γ=0,9).** Lợi tức và `x_pos` tăng mạnh trong 600k bước đầu (`x_pos` từ 509 lên 2739 ở 602k), rồi tiệm cận cột cờ (`3161`) và giữ `ep_return = 101,7`, `x_pos = 3115,7` ở `2,007,040` bước. "
  "`flag_rate` bắt đầu > 0 từ bước `86,016` (tăng nhanh quanh 400k), đạt `>= 0,8` lần đầu tại `831,488` (train) và `503,808` (eval 5 lượt), đạt `0,98` ở mốc checkpoint `2,002,944` (`0,97` ở dòng cuối `2,007,040`) và `1,00` (20/20 lượt) trong `ket-qua-1-1.json`. "
  "`approx_kl` trung vị `0,0083` (chỉ có 1 đỉnh `0,0410` tại bước `1,163,264` vượt `0,03` nhưng không sập chính sách); `clipfrac` trung vị `0,100`; `entropy` giảm đều từ `1,94` xuống `0,648`.")
P("**Hình 3 (Màn thưởng 3-1).** Pilot (`2,0M–2,5M`): `x_pos` tăng `476 → 1609`, `flag_rate = 0,0`, `clipfrac` đỉnh `0,203`. Bonus (`2,5M–7,5M`): `ep_return` tăng `39,2 → 107,0`, `x_pos` `1258 → 3163,5` (cột cờ `3193`). "
  "Có một nhịp tụt ngắn quanh `4,0M–4,2M` (`flag_rate` từ `0,81` xuống `0,28`) rồi phục hồi; lần đầu đạt `>= 0,8` trên train tại `3,936,256` (sau `5,5M` vẫn có nhịp tụt xuống `0,66` trước khi giữ trên `0,85` ở 100 dòng cuối, chốt `0,95` trên train và `19/20 = 0,95` trong `ket-qua-3-1.json`). "
  "`approx_kl` (trung vị `0,0064`, đỉnh `0,0511` tại `2,72M`) và `clipfrac` (trung vị `0,063`) về `0` ở cuối run (lần đầu bằng `0` tại `7,475,200` và `7,393,280` khi `lr` xuống `8,7e-7` và `3,3e-6`), phù hợp với `anneal_lr` đưa `lr` về `0`; `entropy` giữ quanh `0,60–0,65` (cuối `0,643`).")
F((FIG + "curves_5-1_chain.png", "Hình 4. Màn 5-1: chuỗi pilot_5-1 → extra_5-1 → extra_5-1_ft (vạch dọc: 2,50M và 6,50M)."),
  (FIG + "failure_5-1_final.png", "Hình 5. ket-qua-5-1.json (best_extra_5-1.pt, seed 2026): x cuối 20 lượt (17/20 chạm cờ)."))
P("**Hình 4 (Màn 5-1).** Sau 500k bước pilot, `5-1` đã đạt `flag_rate = 0,12` trên train và `0,40` (2/5 lượt) ở eval `2,5M`. Trong `extra_5-1`, `flag_rate` train lên `0,81` (`x_pos = 2959,9`), eval dao động `0,4–0,8`. Nhánh `extra_5-1_ft` (`lr=5e-5`, resume từ `6,5M`) giữ `flag_rate` train quanh `0,81` (`x_pos = 2966,3`) và đạt đỉnh eval `0,8` ở `7,0M` (cao hơn `0,7` ở `7,5M`).")

H("4. Thí nghiệm so sánh γ = 0,9 so với γ = 0,99 (màn 1-1)")
P("**Giả thuyết:** trên màn 1-1 có thưởng tiến `x_pos` dày đặc, tăng `γ` từ `0,9` lên `0,99` (tầm nhìn xa hơn, phương sai lợi tức cao hơn) sẽ làm thay đổi tốc độ hội tụ và độ ổn định. "
  "**So sánh chính (công bằng):** `runs/1-1/2026-11-29_09-01-58` (`γ=0,9`) so với `runs/1-1/sv2_gamma099_fair` (`γ=0,99`). "
  "Đối chiếu từng khóa `config.yaml`: mọi siêu tham số học đều trùng hệt nhau (`total_steps = 5,000,000`, `lr = 2,5e-4`, `anneal_lr = true`, `seed = 1`); chỉ khác 3 khóa: `algo.gamma` (`0,9` vs `0,99`), `run_dir`, và `resume` (`sv2_gamma099_fair` bị ngắt một lần do `BrokenPipeError` lúc ~13h48 và được `resume` từ chính checkpoint `step_000503808.pt` của nó). "
  "Tại mốc `2,002,944`, cột `lr` trong `progress.csv` của cả hai run giống hệt nhau (`1,5006e-4`); bước cuối thực tế là `2,007,040` và `2,035,712`. "
  "*(Lưu ý: bản thử đầu `sv2_ablation_gamma_099` đặt `total_steps = 2,000,000` nên lịch `lr` giảm nhanh hơn về `0` ở 2,0M; do lệch lịch `lr`, nhóm không dùng run này làm đối chứng chính.)*")
T([["Mốc bước", "γ=0,9: eval flag / x TB (5 lượt)", "γ=0,99_fair: eval flag / x TB (5 lượt)", "γ=0,9 vs γ=0,99_fair (Mục 4, 20 lượt, seed 2026)"],
   ["503,808", "0,8 / 2758,8", "0,0 / 1778,4", "—"],
   ["1,003,520", "0,8 / 2888,6", "1,0 / 3161,0", "—"],
   ["1,503,232", "1,0 / 3161,0", "1,0 / 3161,0", "—"],
   ["2,002,944", "1,0 / 3161,0", "0,8 / 2814,4", "**1,00 (3161,0; VƯỢT)** vs **0,75 (2727,3; chưa vượt)**"]], [2.2, 4.3, 4.5, 6.0])
F((FIG + "compare_gamma_09_vs_099_fair.png", "Hình 6. So sánh công bằng γ=0,9 (2026-11-29_09-01-58) và γ=0,99 (sv2_gamma099_fair) trên màn 1-1. Lưu ý: flag_rate trong progress.csv tụt về 0 ngay sau mốc resume 503,808 vì hàng đợi 100 lượt gần nhất được khởi tạo rỗng, không phản ánh chất lượng mô hình."))
P("**Kết quả & kết luận.** `γ=0,9` đạt `flag_rate >= 0,8` sớm hơn ở cả hai cách đo: bước `503,808` (eval) / `831,488` (train) so với `1,003,520` (eval) / `1,564,672` (train) của `γ=0,99_fair`. "
  "Tại đánh giá Mục 4 (20 lượt, seed 2026, bước `2,002,944`), `γ=0,9` đạt `1,00` (`mean_x = 3161,0`), trong khi `γ=0,99_fair` chỉ đạt `0,75` (`mean_x = 2727,3`, 5 lượt chết tại `x = 307, 309, 1798, 1954, 2763`, `ket-qua-gamma099-fair.json`). "
  "**Hạn chế:** (i) `sv2_gamma099_fair` bị ngắt một lần (`BrokenPipeError` lúc ~13h48) và resume từ `503,808`: `train.py` L91–96 không khôi phục trạng thái RNG hay môi trường nên run không tái lập từng bit; đồng thời vì `train.py` L45 ghi CSV ở chế độ append, Hồng Anh đã cắt tay các dòng `global_step > 503,808` của lần chạy bị ngắt, giữ đúng 123 dòng đầu (`4,096–503,808`) trước khi resume (`123 + (2,035,712 − 503,808)/4,096 = 497` dòng, khớp `progress.csv`; đây là thao tác thủ công trên nhật ký, các dòng bị cắt không thuộc quỹ đạo mô hình cuối; `evals.csv` có đúng 4 mốc, không trùng dòng); "
  "(ii) hai thí nghiệm gamma chạy trên hai máy khác thiết bị và hệ điều hành (máy Hải GPU RTX 3060 / WSL2 với máy Hồng Anh CPU / Windows 11), nên khác biệt có thể một phần do phần cứng (*giả thuyết*, chưa kiểm chứng); (iii) mới chạy **1 seed** (`sv3_seed2_baseline.yaml` chưa chạy) và chỉ **5 lượt/mốc** eval trung gian. Vì vậy, kết luận `γ=0,9` nhanh và ổn định hơn `γ=0,99` trên 1-1 **chỉ là gợi ý**.")

H("5. Phân tích thất bại")
P("**Tác tử thường chết ở đâu?** "
  "(1) **Màn 1-1:** ở mốc `1,503,232` (`ket-qua-1-1-checkpoint1503232.json`), đạt `18/20` (`90%`), 2 lượt chết tại `x = 1426` và `1803`; đến `2,002,944` đạt `20/20` tại `3161`. "
  "(2) **Màn 3-1 (Hình 7–8):** ở `ket-qua-3-1.json`, `19/20` chạm cờ (`3193`); duy nhất lượt 11 chết sớm tại `x = 776` sau `81` bước (`noop_steps = 25`), gợi ý pha mở đầu còn nhạy nhẹ với NOOP dài (*giả thuyết*). Trong `evals.csv` của `bonus_3-1` (10 mốc × 10 lượt, tổng 35/100 lượt trượt), ở mốc `3,0M` có 7/9 lượt trượt tập trung ở `x = 1648–1651`; từ `6,0M` chỉ còn 1–2 lượt trượt/mốc (`2644, 2931, 1464, 1783`) rồi đạt `1,0` ở `7,5M`. "
  "(3) **Màn 5-1 (Hình 5):** `17/20` chạm cờ (`3177`); 3 lượt chết tại `x = 268` (lượt 3, 24 bước, `noop=0`) và `x = 2001` (lượt 11 và 14, cùng 177 bước, `noop = 25` và `28`) — vị trí `x = 2001` cũng lặp lại ở `ket-qua-5-1-65m.json` (2 lần) và `ket-qua-5-1-75m.json` (3 lần). "
  "(4) **Màn 2-1 và 1-2:** ở `bonus_2-1` (eval `3,0M`, 10 lượt), chết tập trung thành 3 cụm: `828–831` (2/10), `1733–1735` (2/10) và `2666–2670` (4/10). Ở `pilot_1-2` (eval `2,5M`, 5 lượt), kẹt ở `898–1130` (3/5 lượt dừng tại `978`).")
F((FIG + "failure_3-1_by_checkpoint.png", "Hình 7. bonus_3-1: x cuối từng lượt qua 10 mốc evals.csv (10 lượt/mốc; đỏ = TB)."),
  (FIG + "failure_3-1_final.png", "Hình 8. ket-qua-3-1.json (best_bonus.pt, seed 2026): histogram x cuối 20 lượt."))
P("**Nhóm đã thử gì và lý do chuyển từ 2-1 sang 3-1.** Nhóm giữ `RandomNoopStart(0..30)` khi huấn luyện để chịu sai lệch pha mở đầu, dùng học chuyển giao từ `best_1-1.pt` và chạy pilot 500k bước (`lr=1,5e-4`) trên 6 màn (`1-2, 2-1, 3-1, 4-2, 5-1, 7-1`) để sàng lọc. "
  "Với `2-1`, dữ liệu `bonus_2-1` cho thấy `x_pos` TB **vẫn tăng** (`1151,8 → 1985,1` tại `3,49M`), nhưng `flag_rate` huấn luyện vẫn `0,0` (chậm hơn `bonus_3-1`: `2415,0` và `0,47` ở cùng bước); theo Hải báo, ở màn `2-1` Mario kẹt tại đoạn tường cao cần nhảy lên lò xo nên nhóm chuyển ngân sách sang `3-1` và vượt đạt `0,95`. "
  "Với `5-1`, khi `extra_5-1` chạm trần `0,65–0,75` ở Mục 4, nhóm fine-tune thêm từ mốc `6,5M` với `lr` nhỏ hơn (`5e-5`, `extra_5-1_ft`) và đạt `0,85` tại `7,0M`. Các pilot `4-2` (`x TB = 1528`, `flag = 0,0`) và `7-1` (`1281`, `0,0`) không được mở rộng thêm.")

H("6. Phân công")
P("Đóng góp của từng thành viên (tổng hợp theo lịch sử phát triển trong kho mã và vai trò thực hiện; không ước lượng phần trăm):")
T([["Thành viên", "Đóng góp chính"],
   ["**SV1 – Trịnh Tuấn Hải**\n(MSSV: 24022318)",
    "• Dựng khung cấu trúc dự án (`mario_ppo/`, `tests/`, `requirements.txt`) và cài đặt các hàm PPO trong `mario_ppo/ppo.py`.\n"
    "• Trực tiếp huấn luyện trên máy các màn 1-1, 1-1 ablation γ=0,99, các run pilot (1-2, 2-1, 3-1, 4-2, 5-1, 7-1), màn thưởng bắt buộc 3-1 và màn thưởng điểm cộng 5-1 (`extra_5-1`, `extra_5-1_ft`).\n"
    "• Chạy bộ kiểm thử `pytest` (35/35 qua), đánh giá các checkpoint theo giao thức Mục 4, lựa chọn các checkpoint tốt nhất (`best_bonus.pt`, `best_extra_5-1.pt`) và xuất video `1-1.mp4`, `3-1.mp4`, `5-1.mp4`."],
   ["**SV2 – Nguyễn Minh Đức**\n(MSSV: 24022294)",
    "• Khởi tạo kho mã; cài đặt `compute_gae` (`mario_ppo/ppo.py`), các wrapper `FrameSkip`, `GrayResize`, `ScalarizeReward` (`mario_ppo/wrappers.py`) và sửa lỗi `spawn` trên Windows trong `mario_ppo/train.py`.\n"
    "• Thiết kế các tệp cấu hình pilot, bonus, đối chứng `gamma099_fair` và pilot ngoài danh sách; viết `analysis/compare_pilots.py`, script vẽ hình bổ sung (3-1, 5-1, xu hướng pilot), cập nhật `.gitignore` và `package_submission.py`.\n"
    "• Tổng hợp thông tin phần cứng/thời gian, biên soạn báo cáo và slide, phân công công việc và điều phối làm việc nhóm."],
   ["**SV3 – Tống Đức Hồng Anh**\n(MSSV: 24022258)",
    "• Cài đặt mạng `ActorCritic` CNN (`mario_ppo/model.py`); xây dựng bộ script `analysis/` (`plot_curves.py`, `plot_failure_analysis.py`, `compare_gamma.py`, `make_tables.py`), cấu hình `configs/extra_5-1.yaml` và chỉnh bộ lọc thư mục `_` trong `package_submission.py` (commit `7b78084`).\n"
    "• Trực tiếp chạy thực nghiệm đối chứng công bằng `sv2_gamma099_fair` (2 triệu bước) kèm đánh giá 20 lượt theo Mục 4 và vẽ lại loạt biểu đồ đường cong học tập, phân tích thất bại cho các màn.\n"
    "• Soạn nội dung phân tích cho Mục 3, 5, 6 (tương ứng Mục 6.3, 6.5, 6.6 của đề bài) dựa trên số liệu thực tế trong repo và rà soát báo cáo của nhóm."]], [4.0, 13.0])

H("7. Thảo luận và hạn chế")
P("**Điểm mạnh và yếu của PPO.** Cắt tỉ số xác suất (`clipped_policy_loss`, `ε=0,2`) giữ `approx_kl` ≤ `0,051` và `clipfrac` ≤ `0,203`, giúp tác tử học trực tiếp từ điểm ảnh đạt `1,00` (1-1), `0,95` (3-1) và `0,85` (5-1) mà không cần định hình phần thưởng. "
  "Điểm yếu là tính on-policy (không tái sử dụng mẫu cũ): cần ≈`2,0M` bước cho 1-1, `5,5M` bước mới cho 3-1 và `6,6M` bước mới cho 5-1; đồng thời nhạy với siêu tham số (`γ=0,9` vượt `γ=0,99` trong 2,0M bước).")
P("**Điều kiện áp dụng & độ phức tạp.** Phương pháp cần: (i) mô phỏng song song nhanh trên CPU (`16 env`, `FrameSkip=4` đạt `366–553 sps` trên i5-12400F, tức ~1,5k–2,2k khung NES/giây); (ii) phần thưởng tiến `x_pos` dày đặc (`ScalarizeReward`), nếu thưởng thưa cuối màn thì khám phá sẽ chậm (*giả thuyết*). "
  "Mỗi vòng cập nhật (`train.py` L100–104, `ppo.py` L140–179) thu `B = 16×256 = 4,096` bước tác tử (16,384 khung NES), chạy `4 epoch × 8 mini-batch = 32` bước gradient trên mini-batch 512 mẫu với mạng `1,688,232` tham số (≈`6,44 MB` `float32`; checkpoint ~`20,3 MB` gồm Adam). "
  "Đệm rollout `b_obs` (`uint8`) tốn **110,25 MiB** (tổng đệm `110,38 MiB`); không import `torch` trong 16 tiến trình con (`train.py` L25) giúp vừa RAM WSL2 7,6 GiB.")
P("**Hạn chế thực nghiệm.** (1) **Chọn checkpoint trên giao thức chấm:** các checkpoint của 5-1 được so sánh trực tiếp bằng `--episodes 20 --seed 2026`, nên `flag_rate = 0,85` có thể hơi lạc quan so với kỳ vọng ngoài mẫu; tuy vậy bản `7,0M` của `extra_5-1_ft` cũng cao hơn bản `7,5M` ngay trên `evals.csv` lúc huấn luyện (`0,8` so với `0,7`). "
  "(2) **Sai số thống kê:** với `n = 20` lượt, sai số chuẩn của `flag_rate` là `√(p(1−p)/20) ≈ 0,08–0,09` (tại `p = 0,85` là `0,080`); đánh giá trung gian chỉ `5` hoặc `10` lượt/mốc nên dao động mạnh. "
  "(3) **Một seed:** mọi cấu hình (kể cả đối chứng `γ`) chỉ chạy 1 seed (`sv3_seed2_baseline.yaml` chưa chạy), chưa đo được phương sai giữa các seed.")


# ------------------------------------------------------------------ MARKDOWN
def md():
    out = []
    for b in B:
        k = b[0]
        if k == "title": out.append("# " + b[1] + "\n")
        elif k == "authors": out.append(b[1] + "\n")
        elif k == "abstract": out.append("\n## Tóm tắt kết quả\n\n" + b[1] + "\n")
        elif k == "h": out.append("\n## " + b[1] + "\n")
        elif k == "p": out.append(b[1] + "\n")
        elif k == "t":
            r = b[1]; out.append("| " + " | ".join(r[0]) + " |"); out.append("|" + "---|" * len(r[0]))
            out += ["| " + " | ".join(c.replace("\n", " ") for c in x) + " |" for x in r[1:]]; out.append("")
        elif k == "f":
            for fn, cap in b[1]: out.append(f'<img src="../{fn}" width="320" alt="{cap}"> \n*{cap}*\n')
    return "\n".join(out)


# ------------------------------------------------------------------ DOCX (ACL / Academic style)
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls
from docx.shared import RGBColor

NAVY = RGBColor(0x16, 0x2B, 0x4C)
MUTED = RGBColor(0x4A, 0x55, 0x68)


def set_cell_shading(cell, fill_hex):
    cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>'))


def set_cell_margins(cell, top=55, bottom=55, left=85, right=85):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_cell_borders(cell, top=None, bottom=None, left="none", right="none"):
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = OxmlElement("w:tcBorders")
    for side, spec in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        if spec is None:
            continue
        el = OxmlElement(f"w:{side}")
        if spec == "none":
            el.set(qn("w:val"), "nil")
        else:
            val, sz, color = spec
            el.set(qn("w:val"), val); el.set(qn("w:sz"), str(sz)); el.set(qn("w:color"), color)
        tcBorders.append(el)
    tcPr.append(tcBorders)


def set_para_bottom_border(par, color="162B4C", sz="6"):
    pPr = par._p.get_or_add_pPr()
    pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="{sz}" w:space="2" w:color="{color}"/></w:pBdr>')
    pPr.append(pBdr)


def add_page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = p.add_run("Đồ án Học tăng cường — Mario PPO  |  Trang ")
    r1.font.name = "Times New Roman"; r1.font.size = Pt(9); r1.font.color.rgb = MUTED
    fld = parse_xml(f'<w:fldSimple {nsdecls("w")} w:instr="PAGE"/>')
    p._p.append(fld)


def run_fmt(par, text, size=10.5, bold=False, italic=False, color=None):
    """Hỗ trợ định dạng lồng nhau: **đậm**, *nghiêng*, `mã` (không để sót dấu backtick)."""
    import re
    for tok in re.split(r"(\*\*[^*]+?\*\*|\*[^*]+?\*|`[^`]+?`)", text):
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            run_fmt(par, tok[2:-2], size=size, bold=True, italic=italic, color=color)
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            run_fmt(par, tok[1:-1], size=size, bold=bold, italic=True, color=color)
        elif tok.startswith("`") and tok.endswith("`") and len(tok) > 2:
            r = par.add_run(tok[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(max(8.0, size - 1.0))
            if bold: r.bold = True
            if italic: r.italic = True
            if color: r.font.color.rgb = color
        else:
            r = par.add_run(tok)
            r.font.name = "Times New Roman"
            r.font.size = Pt(size)
            if bold: r.bold = True
            if italic: r.italic = True
            if color: r.font.color.rgb = color


def spacing(par, before=0, after=3.5, line=1.12):
    f = par.paragraph_format; f.space_before = Pt(before); f.space_after = Pt(after); f.line_spacing = line


def docx():
    d = Document()
    s = d.sections[0]
    s.page_width, s.page_height = Cm(21), Cm(29.7)
    s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Cm(2)
    s.footer_distance = Cm(1.0)
    add_page_number_footer(s)

    st = d.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(10.5)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")

    for idx, b in enumerate(B):
        k = b[0]
        is_last = idx == len(B) - 1
        if k == "title":
            p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(b[1]); r.font.name = "Times New Roman"; r.bold = True
            r.font.size = Pt(14); r.font.color.rgb = NAVY
            spacing(p, 0, 3, 1.05)
        elif k == "authors":
            p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(b[1]); r.font.name = "Times New Roman"; r.font.size = Pt(9.8); r.font.color.rgb = MUTED
            set_para_bottom_border(p, color="CBD5E1", sz="6")
            spacing(p, 0, 6, 1.15)
        elif k == "abstract":
            t = d.add_table(rows=1, cols=1); t.alignment = WD_TABLE_ALIGNMENT.CENTER
            c = t.cell(0, 0); c.width = Cm(17.0)
            set_cell_shading(c, "F4F7FB")
            set_cell_margins(c, top=75, bottom=75, left=120, right=120)
            set_cell_borders(c, top=("single", 8, "162B4C"), bottom=("single", 8, "162B4C"), left=("single", 18, "162B4C"), right="none")
            par = c.paragraphs[0]; par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            spacing(par, 0, 0, 1.10)
            run_fmt(par, "**Tóm tắt kết quả.** " + b[1], size=9.8)
            spacing(d.add_paragraph(), 0, 2, 1.0)
        elif k == "h":
            p = d.add_paragraph()
            r = p.add_run(b[1]); r.font.name = "Times New Roman"; r.bold = True
            r.font.size = Pt(11.5); r.font.color.rgb = NAVY
            set_para_bottom_border(p, color="CBD5E1", sz="4")
            spacing(p, 7, 3, 1.05)
            p.paragraph_format.keep_with_next = True
        elif k == "p":
            p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; run_fmt(p, b[1], size=10.5); spacing(p)
        elif k == "t":
            rows, w = b[1], b[2]
            t = d.add_table(rows=len(rows), cols=len(rows[0])); t.alignment = WD_TABLE_ALIGNMENT.CENTER
            n_rows = len(rows)
            for i, row in enumerate(rows):
                for j, c_text in enumerate(row):
                    cell = t.cell(i, j); cell.text = ""
                    if w: cell.width = Cm(w[j])
                    set_cell_margins(cell, top=50, bottom=50, left=75, right=75)
                    # Booktabs: top rule đậm, mid rule dưới header, bottom rule đậm, không kẻ dọc
                    if i == 0:
                        set_cell_shading(cell, "EDF2F7")
                        set_cell_borders(cell, top=("single", 10, "162B4C"), bottom=("single", 6, "162B4C"))
                    elif i == n_rows - 1:
                        if i % 2 == 0: set_cell_shading(cell, "FAFBFD")
                        set_cell_borders(cell, top="none", bottom=("single", 10, "162B4C"))
                    else:
                        if i % 2 == 0: set_cell_shading(cell, "FAFBFD")
                        set_cell_borders(cell, top="none", bottom=("single", 2, "E2E8F0"))
                    par = cell.paragraphs[0]; spacing(par, 0, 0, 1.05)
                    run_fmt(par, c_text, size=8.8, bold=(i == 0), color=(NAVY if i == 0 else None))
            if not is_last:
                spacing(d.add_paragraph(), 0, 2, 1.0)
        elif k == "f":
            figs = b[1]
            t = d.add_table(rows=2, cols=len(figs)); t.alignment = WD_TABLE_ALIGNMENT.CENTER
            for j, (fn, cap) in enumerate(figs):
                c = t.cell(0, j); c.width = Cm(8.5)
                set_cell_borders(c, top="none", bottom="none", left="none", right="none")
                set_cell_margins(c, top=20, bottom=20, left=35, right=35)
                par = c.paragraphs[0]; par.alignment = WD_ALIGN_PARAGRAPH.CENTER
                par.add_run().add_picture(fn, width=Cm(8.3)); spacing(par, 0, 0, 1.0)
                c2 = t.cell(1, j); c2.width = Cm(8.5)
                set_cell_borders(c2, top="none", bottom="none", left="none", right="none")
                set_cell_margins(c2, top=15, bottom=30, left=35, right=35)
                p2 = c2.paragraphs[0]; p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
                run_fmt(p2, cap, size=8.6, italic=True, color=MUTED); spacing(p2, 0, 0, 1.05)
            if not is_last:
                spacing(d.add_paragraph(), 0, 2, 1.0)
    d.save("report/bao-cao.docx")


if __name__ == "__main__":
    Path("report/bao-cao.md").write_text(md(), encoding="utf-8")
    docx()
    print("ok")
