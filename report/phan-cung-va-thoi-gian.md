# Thông Tin Phần Cứng & Nhật Ký Thời Gian Các Lần Chạy

> Tài liệu tổng hợp phục vụ **Mục 6.2 (Thiết lập huấn luyện)** trong báo cáo đồ án.

---

## 1. Thông tin phần cứng & môi trường

### Máy thứ nhất (Tuấn Hải)

| Thành phần | Thông số thực tế |
| :--- | :--- |
| **CPU** | 12th Gen Intel(R) Core(TM) i5-12400F |
| **Số lõi / luồng** | 6 lõi vật lý (6 cores) / 12 luồng (12 threads) |
| **RAM** | 7.6 GiB được cấp cho WSL2 |
| **GPU / CUDA** | `NVIDIA GeForce RTX 3060`, `torch.cuda.is_available() = True` (WSL2, kiểm tra ngày 15/12/2026; chưa có log xác nhận GPU thực sự được dùng ở từng run) |
| **Hệ điều hành** | Windows + WSL2 (Ubuntu, `Linux 6.18.58.1-microsoft-standard-WSL2`) |
| **Python** | Python `3.10` (trong môi trường `mario-ppo`) |

### Máy thứ hai (Hồng Anh — chạy `sv2_gamma099_fair`)

| Thành phần | Thông số thực tế |
| :--- | :--- |
| **CPU** | AMD Ryzen 7 7735H |
| **Số lõi / luồng** | 8 lõi vật lý (8 cores) / 16 luồng (16 threads) |
| **RAM** | 16 GB (15.2 GB khả dụng) |
| **GPU / CUDA** | `torch 2.14.1+cpu`, `torch.cuda.is_available() = False` (chạy hoàn toàn trên CPU) |
| **Hệ điều hành** | Windows 11 Home (chạy trực tiếp, không WSL) |
| **Python** | Python `3.10` (`.venv`) |

---

## 2. Thời gian bắt đầu, kết thúc & tốc độ từng lần chạy (`runs/`)

| Lần chạy (Run) | Bắt đầu (giờ VN) | Kết thúc (giờ VN) | Thời lượng | Tổng bước (`global_step`) | Tốc độ (`sps`) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `runs/1-1/2026-11-29_09-01-58` *(Baseline 1-1)* | 2026-11-29 16:01:58 | 2026-11-29 17:09:39 | `01:07:40` | `2,007,040` | `494.7` |
| `runs/1-1/sv2_ablation_gamma_099` | 2026-12-02 15:57:30 | 2026-12-02 17:04:12 | `01:06:41` | `2,002,944` | `501.0` |
| `runs/1-2/pilot_1-2` | 2026-12-02 17:09:44 | 2026-12-02 17:24:51 | `00:15:07` | `2,502,656` *(+500k)* | `553.1` |
| `runs/2-1/pilot_2-1` | 2026-12-02 17:26:00 | 2026-12-07 20:50:03 | *(chạy 2 đợt, ~41 phút máy)* | `3,002,368` *(+1M)* | `407.2` |
| `runs/3-1/pilot_3-1` | 2026-12-02 17:44:31 | 2026-12-02 18:02:42 | `00:18:11` | `2,502,656` *(+500k)* | `459.4` |
| `runs/2-1/bonus_2-1` | 2026-12-07 20:57:47 | 2026-12-07 21:36:52 | `00:39:04` | `3,489,792` *(+1M)* | `421.8` |
| `runs/3-1/bonus_3-1` *(Màn thưởng chính thức)* | 2026-12-07 21:37:07 | 2026-12-08 00:42:02 | `03:04:54` | `7,503,872` *(+5M)* | `451.0` |
| `runs/4-2/pilot_4-2` | 2026-12-13 22:55:49 | 2026-12-13 23:16:28 | `00:20:39` | `2,502,656` *(+500k)* | `404.6` |
| `runs/5-1/pilot_5-1` | 2026-12-13 23:16:52 | 2026-12-13 23:39:40 | `00:22:48` | `2,502,656` *(+500k)* | `366.5` |
| `runs/7-1/pilot_7-1` | 2026-12-13 23:39:58 | 2026-12-14 00:00:57 | `00:20:58` | `2,502,656` *(+500k)* | `398.5` |
| `runs/5-1/extra_5-1` | 2026-12-15 12:16:17 | 2026-12-15 15:03:52 | `02:47:34` | `7,503,872` *(+5M)* | `497.7` |
| `runs/5-1/extra_5-1_ft` | 2026-12-15 15:15:03 | 2026-12-15 15:52:58 | `00:37:54` | `7,614,464` *(+1,1M từ 6,5M)* | `490.6` |
| `runs/1-1/sv2_gamma099_fair` *(Máy thứ hai — Hồng Anh)* | 2026-12-15 12:37:44 | ≈ 2026-12-15 15:30:00 | `≈ 02:52:00` *(gồm đoạn trước khi ngắt lúc ~13h48)* | `2,035,712` | `251.8` |

> **Ghi chú:**
> - Tên thư mục `runs/1-1/2026-11-29_09-01-58` sử dụng múi giờ UTC trong WSL (`09:01:58 UTC` = `16:01:58` giờ Việt Nam UTC+7).
> - Run `runs/1-1/sv2_gamma099_fair` bị ngắt (`BrokenPipeError`) lúc khoảng `13:48` và được `resume` từ checkpoint `runs/1-1/sv2_gamma099_fair/checkpoints/step_000503808.pt` (lưu `step_002002944.pt` lúc `15:28`, dừng tiến trình lúc `15:30`; `sps = 251.8` tại `2,002,944`, `252.1` ở dòng cuối). Vì `train.py` ghi CSV ở chế độ append, Hồng Anh đã cắt tay các dòng `global_step > 503,808` của lần chạy bị ngắt, giữ đúng 123 dòng đầu (`4,096` đến `503,808`) trước khi `resume` (`123 + (2,035,712 - 503,808)/4,096 = 497` dòng).
