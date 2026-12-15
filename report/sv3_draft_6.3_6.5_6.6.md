# Bản nháp phần phụ trách của Hồng Anh (SV3) — Mục 6.3, 6.5 và 6.6

*(Số liệu trích trực tiếp từ các tệp `progress.csv`, `evals.csv`, `ket-qua-*.json` và lịch sử `git log` trong kho mã; chỗ nào chưa có dữ liệu được ghi rõ "chưa có". Sẽ đối chiếu và ghép lại vào bản nháp báo cáo chung của nhóm sau khi nhận bản thảo.)*

---

## 6.3. Đường cong học (Learning Curves)

### Màn 1-1 (Baseline: `runs/1-1/2026-11-29_09-01-58`, $\gamma = 0.9$, seed 1)
- **Hình tham chiếu:** `analysis/figures/curves_1-1_gamma09.png`
- **Nhận xét:**
  - **Lợi tức & vị trí `x`:** Tăng mạnh và ổn định trong 600k bước đầu (`x_pos` từ ~509 lên ~2800), sau đó tiệm cận vùng cột cờ (`3161`) và giữ mức `ep_return ≈ 101.7`, `x_pos ≈ 3115.7` ở mốc `2,007,040` bước.
  - **Tỉ lệ chạm cờ (`flag_rate`):** Bắt đầu chạm cờ quanh mốc ~400k bước, đạt ngưỡng `>= 0.8` lần đầu ở bước `831,488` (trung bình trượt 100 lượt train) và `503,808` (đánh giá 5 lượt tại checkpoint), đạt `0.97` (train) và `1.00` (20/20 lượt theo `ket-qua-1-1.json`) ở mốc `2,002,944` bước.
  - **Các đại lượng chẩn đoán PPO:** `approx_kl` trung vị `0.0083` (chỉ có 1 đỉnh nhọn `0.0410` vượt ngưỡng cảnh báo `0.03` quanh mốc ~1.15M bước nhưng không làm sập chính sách); tỉ lệ cắt `clipfrac` dao động quanh trung vị `0.100`; `entropy` giảm đều từ `1.94` (gần phân phối đều trên 7 hành động) xuống `0.648`, cho thấy chính sách hội tụ ổn định mà chưa bị sập khám phá.

### Màn thưởng bắt buộc 3-1 (Chuyển giao: `runs/3-1/bonus_3-1`, $\gamma = 0.9$, seed 202)
- **Hình tham chiếu:** `analysis/figures/curves_3-1_bonus.png`
- **Nhận xét:**
  - Chạy nối tiếp từ `runs/3-1/pilot_3-1` (từ bước `2,502,656` tới `7,503,872`, tức +5.0M bước mới, `lr` giảm tuyến tính từ `1.5e-4` về `0`).
  - **Tiến độ học:** `ep_return` tăng từ ~39 lên `107.0`, `x_pos` tăng từ ~1250 lên `3163.5` (cột cờ màn `3-1` tại `x = 3193`). Có một nhịp tụt ngắn quanh mốc `4.0M–4.2M` bước (`flag_rate` giảm từ ~0.8 xuống ~0.3) rồi phục hồi và vượt bền vững ngưỡng `0.8` sau mốc `5.5M` bước (lần đầu chạm `>= 0.8` trên train tại `3,936,256`).
  - **Chẩn đoán PPO:** `approx_kl` (trung vị `0.0064`) và `clipfrac` (trung vị `0.063`) giảm mượt về gần `0` theo lịch `anneal_lr`, giúp chính sách ổn định ở cuối run (`flag_rate = 0.95` trên train và `19/20 = 0.95` trong `ket-qua-3-1.json`). `entropy` duy trì ổn định quanh `0.60–0.65`.

### Các lần chạy thử (Pilot) chọn màn thưởng và màn ngoài danh sách
- **Hình tham chiếu:** `analysis/figures/curves_1-2_pilot.png`, `curves_2-1_pilot.png`, `curves_2-1_bonus.png`, `curves_3-1_pilot.png`, `curves_4-2_pilot.png`, `curves_5-1_pilot.png`, `curves_7-1_pilot.png`
- **Nhận xét:**
  - **Nhóm màn thưởng bắt buộc (`1-2`, `2-1`, `3-1`):** Trong 500k bước pilot đầu từ `best_1-1.pt`, `1-2` dừng sớm ở `x ≈ 1038` (địa hình hầm ngầm có trần thấp và ống chui khác hẳn `1-1`). `2-1` và `3-1` cùng tiến tới `x ≈ 1600`, nhưng khi kéo dài `2-1` thêm 1M bước (`bonus_2-1`, tới `3.49M` bước), `flag_rate` vẫn bằng `0.00` (`x ≈ 1985`, `entropy = 1.15`), nên nhóm dồn ngân sách sang `3-1` và vượt thành công.
  - **Nhóm pilot màn ngoài danh sách (`4-2`, `5-1`, `7-1`):** Chỉ sau 500k bước chuyển giao, `5-1` đã đạt `flag_rate = 0.40` (2/5 lượt chạm cờ tại `x = 3177` trong `evals.csv`, `0.12` trên train), vượt trội so với `4-2` (`0.00`, `x = 1528`) và `7-1` (`0.00`, `x = 1281`).

---

## 6.5. Phân tích thất bại (Failure Analysis)

- **Hình tham chiếu:**
  - `analysis/figures/failure_1-1_step1503232.png` (màn `1-1`, checkpoint `1.5M`, 20 lượt)
  - `analysis/figures/failure_1-1_final.png` (màn `1-1`, `best_1-1.pt` ở `2.0M`, 20 lượt)
  - `analysis/figures/failure_3-1_bonus.png` (màn `3-1`, `best_bonus.pt` ở `7.5M`, 20 lượt)

### 1. Tác tử thường chết ở đâu?
- **Màn 1-1:** Ở checkpoint trung gian `1,503,232` bước (`ket-qua-1-1-checkpoint1503232.json`), tác tử đạt `18/20` lượt chạm cờ (`90%`), 2 lượt thất bại rơi vào đoạn giữa màn tại `x = 1426` và `x = 1803` (khu vực hố nhảy và chuỗi kẻ địch dày). Đến mốc `2,002,944` bước (`ket-qua-1-1.json`), tác tử khắc phục hoàn toàn và đạt `20/20` lượt chạm cờ tại `x = 3161`.
- **Màn 3-1:** Ở checkpoint chốt `best_bonus.pt` (`7,503,872` bước, `ket-qua-3-1.json`), tác tử đạt `19/20` lượt chạm cờ tại `x = 3193` (`95%`); duy nhất 1 lượt thất bại sớm tại `x = 776` (bước 81, ứng với `noop_steps = 25`), cho thấy pha mở đầu vẫn nhạy nhẹ với độ trễ NOOP dài khiến nhịp gặp địch đầu màn lệch pha.
- **Màn 2-1 (không vượt được ở `bonus_2-1`):** Trên 10 lượt đánh giá cuối (`evals.csv` bước `3,002,368`), tác tử chết tập trung thành 3 cụm rõ rệt: `x ≈ 828–831` (2/10 lượt), `x ≈ 1733–1735` (2/10 lượt) và đặc biệt kẹt nặng tại `x ≈ 2666–2670` (4/10 lượt — khu vực cầu/bật nhảy đoạn cuối màn đòi hỏi căn lực nhảy chính xác).
- **Màn 1-2 (pilot):** Kẹt quanh `x ≈ 898–1130` (4/5 lượt đánh giá dừng ở `978`), do địa hình hang ngầm có trần thấp làm chính sách nhảy cao học từ `1-1` dễ đập đầu và mất đà.

### 2. Nhóm đã thử gì để xử lý?
- **Giữ chuẩn hóa quan sát & phần thưởng ổn định:** Giữ `RandomNoopStart(0..30)` khi huấn luyện để tác tử chịu được sai lệch pha mở đầu (khớp giao thức đánh giá `seed=2026`).
- **Học chuyển giao + chọn màn có cấu trúc gần `1-1`:** Khởi tạo từ `best_1-1.pt`, chạy pilot 500k bước với `lr = 1.5e-4` cố định để sàng lọc nhanh trước khi đầu tư ngân sách lớn. Khi `1-2` và `2-1` kẹt cục bộ, nhóm chuyển ngân sách 5M bước sang `3-1` kèm giảm tuyến tính `lr` (`2.25e-4` trên `7.5M` bước) và đạt `95%`.
- **So sánh $\gamma$ (đối chứng công bằng `gamma099_fair`):** Khi giữ nguyên toàn bộ cấu hình (kể cả `total_steps = 5,000,000` và lịch `anneal_lr`), $\gamma = 0.9$ vượt trội rõ rệt so với $\gamma = 0.99$: đạt `flag_rate >= 0.8` lần đầu ở bước `831,488` (train) / `503,808` (eval) so với `1,564,672` (train) / `1,003,520` (eval) của $\gamma = 0.99$; tại mốc `2,002,944` bước (đánh giá 20 lượt, seed 2026), $\gamma = 0.9$ đạt `1.00` (`mean_x = 3161.0`), còn `gamma099_fair` chỉ đạt `0.75` (`mean_x = 2727.3`, 5 lượt chết tại `x = 307, 309, 1798, 1954, 2763`, hình `analysis/figures/compare_gamma_09_vs_099_fair.png` và `failure_1-1_gamma099_fair.png`).

---

## 6.6. Phân công đóng góp (Phần của Hồng Anh — SV3)

*(Cần ghép cùng phần của SV1/SV2 và đối chiếu tên thật của 3 thành viên theo danh sách nhóm trước khi xuất PDF.)*

| Thành viên (GitHub) | Đóng góp chính (khớp lịch sử Git) | Pull Request / Tệp đại diện |
| --- | --- | --- |
| **Hồng Anh — SV3 (`khongten124`)** | Cài đặt mạng `ActorCritic` CNN (3 lớp Conv + FC 512, khởi tạo trực giao); xây dựng và sửa bộ script vẽ biểu đồ & tổng hợp bảng (`plot_curves.py`, `plot_failure_analysis.py`, `compare_gamma.py`, `make_tables.py`); tạo cấu hình `configs/extra_5-1.yaml`; hoàn thiện `package_submission.py` (lọc thư mục nháp `_`); chạy trực tiếp run đối chứng công bằng `gamma099_fair` (2M bước) + đánh giá 20 lượt và vẽ lại hình so sánh $\gamma$; viết & rà soát mục 6.3, 6.5, 6.6 và ghép báo cáo/slide. | PR #6 (`mario_ppo/model.py`), PR #12 (`analysis/*`, `analysis/figures/*`), PR #14 (`configs/extra_5-1.yaml`), nhánh `tdha-report-and-gamma` |
| **Minh Đức (`DucNguyen22-HP`)** | *(Điền theo xác nhận của Minh Đức: `wrappers.py`, `compute_gae`, sửa lỗi Windows, thiết kế config pilot/bonus/gamma công bằng, `compare_pilots.py`, `package_submission.py`, soạn nháp báo cáo)* | PR #5, PR #8, PR #11 |
| **Tuấn Hải (`TrinhTuanHai` / `GoatChoy`)** | *(Điền theo xác nhận của Tuấn Hải: `ppo.py`, chạy kiểm thử `pytest-log.txt`, huấn luyện `1-1`, ablation `gamma=0.99`, các run pilot và màn thưởng `3-1` đạt 95%)* | PR #4, PR #7, PR #9, PR #10, PR #13 |
