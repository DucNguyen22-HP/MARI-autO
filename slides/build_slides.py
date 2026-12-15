"""Sinh slides/trinh-bay.pptx (11 slide, tỉ lệ 16:9, thời lượng 10 phút trình bày + 5 phút hỏi đáp).
Chạy: .venv\Scripts\python.exe slides/build_slides.py
Mọi số liệu khớp 100% với report/bao-cao.md và các tệp trong repo."""
from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt
from PIL import Image

FIG = Path("analysis/figures")
OUT = Path("slides/trinh-bay.pptx")

# Bảng màu học thuật (Navy + Slate + Accent)
NAVY = RGBColor(0x16, 0x2B, 0x4C)
BLUE = RGBColor(0x1F, 0x5A, 0x99)
TEAL = RGBColor(0x0E, 0x7C, 0x7B)
TEXT = RGBColor(0x22, 0x22, 0x22)
MUTED = RGBColor(0x5A, 0x65, 0x77)
BG_LIGHT = RGBColor(0xF4, 0xF7, 0xFB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xD3, 0xDC, 0xE6)
ACCENT = RGBColor(0xC8, 0x3E, 0x37)

FONT = "Segoe UI"


def new_prs():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    return prs


def blank_slide(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def add_header(slide, title, subtitle=None, page_num=None, total=11):
    # Thanh navy trên cùng
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.95))
    bar.fill.solid(); bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.12), Inches(11.8), Inches(0.55))
    tf = tb.text_frame; tf.word_wrap = True; tf.margin_left = tf.margin_top = 0
    p = tf.paragraphs[0]
    r = p.add_run(); r.text = title
    r.font.name = FONT; r.font.size = Pt(24); r.font.bold = True; r.font.color.rgb = WHITE

    if subtitle:
        p2 = tf.add_paragraph()
        r2 = p2.add_run(); r2.text = subtitle
        r2.font.name = FONT; r2.font.size = Pt(12); r2.font.color.rgb = RGBColor(0xC9, 0xD8, 0xEA)

    # Chân trang
    ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.1), Inches(10.5), Inches(0.3))
    p_ft = ft.text_frame.paragraphs[0]
    r_ft = p_ft.add_run()
    r_ft.text = "Đồ án Học tăng cường — Dạy Mario vượt màn bằng PPO (Nhóm 14)"
    r_ft.font.name = FONT; r_ft.font.size = Pt(10); r_ft.font.color.rgb = MUTED

    if page_num is not None:
        pg = slide.shapes.add_textbox(Inches(11.8), Inches(7.1), Inches(1.0), Inches(0.3))
        p_pg = pg.text_frame.paragraphs[0]; p_pg.alignment = PP_ALIGN.RIGHT
        r_pg = p_pg.add_run(); r_pg.text = f"{page_num} / {total}"
        r_pg.font.name = FONT; r_pg.font.size = Pt(10); r_pg.font.bold = True; r_pg.font.color.rgb = NAVY


def add_bullets(slide, left, top, width, height, items, font_size=15, space_after=8):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        if isinstance(item, tuple):
            lead, body = item
            r0 = p.add_run(); r0.text = "▸ " + lead + " "
            r0.font.name = FONT; r0.font.size = Pt(font_size); r0.font.bold = True; r0.font.color.rgb = NAVY
            r1 = p.add_run(); r1.text = body
            r1.font.name = FONT; r1.font.size = Pt(font_size); r1.font.color.rgb = TEXT
        else:
            r = p.add_run(); r.text = "▸ " + item
            r.font.name = FONT; r.font.size = Pt(font_size); r.font.color.rgb = TEXT
    return tb


def add_card(slide, left, top, width, height, heading, big_val, sub, accent=BLUE):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.fill.solid(); box.fill.fore_color.rgb = BG_LIGHT
    box.line.color.rgb = BORDER; box.line.width = Pt(1)
    # Thanh nhấn trên thẻ
    stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.08))
    stripe.fill.solid(); stripe.fill.fore_color.rgb = accent; stripe.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.16), Inches(width - 0.36), Inches(height - 0.24))
    tf = tb.text_frame; tf.word_wrap = True
    p1 = tf.paragraphs[0]
    r1 = p1.add_run(); r1.text = heading
    r1.font.name = FONT; r1.font.size = Pt(12); r1.font.bold = True; r1.font.color.rgb = MUTED

    p2 = tf.add_paragraph(); p2.space_before = Pt(4)
    r2 = p2.add_run(); r2.text = big_val
    r2.font.name = FONT; r2.font.size = Pt(28); r2.font.bold = True; r2.font.color.rgb = accent

    p3 = tf.add_paragraph(); p3.space_before = Pt(4)
    r3 = p3.add_run(); r3.text = sub
    r3.font.name = FONT; r3.font.size = Pt(11.5); r3.font.color.rgb = TEXT


def add_table(slide, left, top, width, height, rows, col_widths=None, font_size=12):
    tbl_shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = tbl_shape.table
    if col_widths:
        for j, w in enumerate(col_widths):
            tbl.columns[j].width = Inches(w)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if i == 0:
                cell.fill.fore_color.rgb = NAVY
            else:
                cell.fill.fore_color.rgb = WHITE if i % 2 == 1 else BG_LIGHT
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run(); r.text = val
            r.font.name = FONT; r.font.size = Pt(font_size)
            if i == 0:
                r.font.bold = True; r.font.color.rgb = WHITE
            else:
                r.font.color.rgb = TEXT
    return tbl_shape


def add_image_fit(slide, img_path, left, top, max_w, max_h, caption=None):
    im = Image.open(img_path)
    ratio = im.width / im.height
    w, h = max_w, max_w / ratio
    if h > max_h:
        h = max_h; w = max_h * ratio
    x = left + (max_w - w) / 2
    y = top + (max_h - h) / 2
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))
    if caption:
        tb = slide.shapes.add_textbox(Inches(left), Inches(top + max_h + 0.04), Inches(max_w), Inches(0.45))
        tf = tb.text_frame; tf.word_wrap = True
        p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = caption
        r.font.name = FONT; r.font.size = Pt(10.5); r.font.italic = True; r.font.color.rgb = MUTED


def build():
    prs = new_prs()
    TOTAL = 11

    # SLIDE 1: Trang bìa
    s = blank_slide(prs)
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
    accent_bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(2.05), Inches(1.4), Inches(0.09))
    accent_bar.fill.solid(); accent_bar.fill.fore_color.rgb = RGBColor(0x4E, 0xB8, 0xB0); accent_bar.line.fill.background()

    tb = s.shapes.add_textbox(Inches(0.8), Inches(2.3), Inches(11.7), Inches(2.6))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run(); r.text = "DẠY MARIO VƯỢT MÀN BẰNG PPO"
    r.font.name = FONT; r.font.size = Pt(42); r.font.bold = True; r.font.color.rgb = WHITE
    p2 = tf.add_paragraph(); p2.space_before = Pt(12)
    r2 = p2.add_run(); r2.text = "Đồ án cuối kỳ — Học phần Học tăng cường (HK1 2026–2027)"
    r2.font.name = FONT; r2.font.size = Pt(20); r2.font.color.rgb = RGBColor(0xC9, 0xD8, 0xEA)

    tb2 = s.shapes.add_textbox(Inches(0.8), Inches(5.05), Inches(11.7), Inches(1.8))
    tf2 = tb2.text_frame; tf2.word_wrap = True
    lines = [
        "Nhóm 14",
        "SV1: Trịnh Tuấn Hải (24022318)  •  SV2: Nguyễn Minh Đức (24022294)  •  SV3: Tống Đức Hồng Anh (24022258)",
        "Môi trường: mo-supermario-v0  |  Đánh giá chuẩn Mục 4: 20 lượt, seed 2026"
    ]
    for i, ln in enumerate(lines):
        pi = tf2.paragraphs[0] if i == 0 else tf2.add_paragraph()
        pi.space_after = Pt(6)
        ri = pi.add_run(); ri.text = ln
        ri.font.name = FONT; ri.font.size = Pt(15 if i < 2 else 13)
        ri.font.bold = (i == 0)
        ri.font.color.rgb = WHITE if i < 2 else RGBColor(0xA8, 0xBD, 0xD6)

    # SLIDE 2: Kết quả tổng hợp
    s = blank_slide(prs)
    add_header(s, "Kết quả tổng hợp theo giao thức Mục 4", "Đánh giá 20 lượt, seed 2026, không mẹo huấn luyện — kiểm thử pytest 35/35", 2, TOTAL)
    add_card(s, 0.55, 1.3, 2.85, 2.05, "A. KIỂM THỬ CÀI ĐẶT", "35 / 35", "test_wrappers (7), model (5), gae (8), ppo (10), pipeline (5)", TEAL)
    add_card(s, 3.65, 1.3, 2.85, 2.05, "B. MÀN 1-1 (BẮT BUỘC)", "1,00", "20/20 lượt chạm cờ (x = 3161)\nbest_1-1.pt @ 2,002,944 bước", BLUE)
    add_card(s, 6.75, 1.3, 2.85, 2.05, "C. MÀN 3-1 (MÀN THƯỞNG)", "0,95", "19/20 lượt (mean_x = 3072)\nbest_bonus.pt — 5,50M bước mới", BLUE)
    add_card(s, 9.85, 1.3, 2.95, 2.05, "ĐIỂM THƯỞNG: MÀN 5-1", "0,85", "17/20 lượt (mean_x = 2914)\nbest_extra_5-1.pt — 6,62M bước mới", RGBColor(0x2E, 0x7D, 0x32))

    add_bullets(s, 0.55, 3.7, 12.2, 3.1, [
        ("Tuân thủ Mục 3.5:", "Không sửa evaluate.py và phần eval_mode của env.py (giữ nguyên commit gốc 4a166b9); mạng chỉ nhận 4 khung ảnh xám 84×84, không đọc RAM/info; toàn bộ checkpoint tái tạo được từ config."),
        ("Kỹ thuật sử dụng (Mục 3.4):", "Chỉ đổi siêu tham số theo từng run và dùng học chuyển giao từ best_1-1.pt; KHÔNG dùng wrapper định hình phần thưởng, giữ nguyên kiến trúc CNN và tập hành động simple (7 nút)."),
        ("Thí nghiệm đối chứng γ (Mục 6.4):", "So sánh công bằng trên 1-1 (cùng total_steps 5M & lịch lr): γ = 0,9 đạt 1,00 vs γ = 0,99 đạt 0,75 ở mốc 2,0M bước."),
        ("Đầy đủ bằng chứng nộp bài:", "best_1-1.pt, best_bonus.pt, best_extra_5-1.pt; ket-qua-{1-1, 3-1, 5-1}.json và 3 video 1-1.mp4, 3-1.mp4, 5-1.mp4."),
    ], font_size=14.5, space_after=10)

    # SLIDE 3: Cài đặt & Kiến trúc
    s = blank_slide(prs)
    add_header(s, "1. Cài đặt: Tiền xử lý, GAE, PPO và ActorCritic", "Tự cài đặt các khối cốt lõi và vượt qua 35/35 bài kiểm tra đơn vị & tích hợp", 3, TOTAL)
    add_bullets(s, 0.55, 1.25, 6.4, 5.5, [
        ("Wrappers (mario_ppo/wrappers.py):", "FrameSkip (skip=4, max-pool 2 khung cuối chống nhấp nháy sprite NES); GrayResize (luminance RGB→Gray, 84×84 INTER_AREA); ScalarizeReward (w = [1; 1; 2; 0,05; 0,05])."),
        ("GAE (compute_gae):", "Phân biệt rõ terminated (không bootstrap, tương lai = 0) và truncated (bootstrap từ final_values, cắt truy hồi GAE); cuối rollout bootstrap bằng last_value."),
        ("PPO (mario_ppo/ppo.py):", "clipped_policy_loss (ε=0,2), value_loss MSE, approx_kl & clipfrac, chuẩn hóa lợi thế theo mini-batch (norm_adv), cập nhật 4 epoch × 8 mini-batch = 32 bước gradient/vòng."),
        ("ActorCritic (mario_ppo/model.py):", "CNN Nature-DQN (32@8×8/4 → 64@4×4/2 → 64@3×3/1 → FC 512, 1,688,232 tham số), khởi tạo trực giao; đầu policy gain = 0,01."),
        ("Lỗi thực tế đã xử lý:", "Đổi forkserver → spawn trên Windows (train.py); Python 3.10 + NumPy < 2 cho nes-py 8.2.1; biên dịch wheel cục bộ nes-py trên Windows / chạy WSL2."),
    ], font_size=13.5, space_after=9)

    add_table(s, 7.25, 1.35, 5.5, 3.2, [
        ["Tệp kiểm thử (pytest-log.txt)", "Kết quả", "Trọng số"],
        ["tests/test_wrappers.py", "7 / 7", "6 đ"],
        ["tests/test_model.py", "5 / 5", "6 đ"],
        ["tests/test_gae.py", "8 / 8", "9 đ"],
        ["tests/test_ppo.py", "10 / 10", "9 đ"],
        ["tests/test_pipeline.py", "5 / 5", "Tích hợp"],
        ["Tổng (13/12/2026, WSL2, 28,96 s)", "35 / 35", "30 / 30 đ"],
    ], col_widths=[3.1, 1.15, 1.25], font_size=12)

    add_bullets(s, 7.25, 4.85, 5.5, 2.0, [
        ("Độ phức tạp mỗi vòng cập nhật:", "16 env × 256 bước = 4,096 bước tác tử (16,384 khung NES); mini-batch 512 mẫu."),
        ("Bộ nhớ đệm rollout:", "b_obs uint8 chỉ tốn 110,25 MiB (tổng 110,38 MiB); không import torch trong 16 tiến trình con."),
    ], font_size=12.5, space_after=8)

    # SLIDE 4: Thiết lập huấn luyện & Học chuyển giao
    s = blank_slide(prs)
    add_header(s, "2. Thiết lập huấn luyện & Chiến lược học chuyển giao", "Sàng lọc 6 màn bằng pilot 500k bước trước khi dồn ngân sách", 4, TOTAL)
    add_table(s, 0.55, 1.2, 12.2, 2.7, [
        ["Run chính", "Seed", "γ", "lr / anneal_lr", "Bước cuối", "Thời lượng", "sps"],
        ["1-1 baseline (ckpt 2,002,944)", "1", "0,9", "2,5e-4 / true (5M)", "2,007,040", "01:07:40", "494,7"],
        ["1-1 sv2_gamma099_fair (máy SV3)", "1", "0,99", "2,5e-4 / true (5M)", "2,035,712", "≈ 02:52:00*", "251,8"],
        ["3-1 pilot → bonus_3-1", "101 / 202", "0,9", "1,5e-4 (F) → 2,25e-4 (T)", "7,503,872", "03:23:05", "451,0"],
        ["5-1 pilot → extra_5-1 → _ft", "101 / 202", "0,9", "1,5e-4 → 2,25e-4 → 5e-5", "7,614,464", "03:48:16", "490–498"],
    ], col_widths=[3.4, 1.1, 0.7, 2.5, 1.5, 1.6, 1.4], font_size=12)

    add_image_fit(s, FIG / "pilots_x_trend.png", 0.55, 4.05, 5.7, 2.85, "Xu hướng x_pos trung bình theo mốc 100k của 6 pilot (2,0M–2,5M)")
    add_bullets(s, 6.5, 4.15, 6.2, 2.8, [
        ("Tại sao tắt anneal_lr ở pilot?", "Giữ nguyên lr = 1,5e-4 (liền mạch với 1-1 tại 2,0M); nếu bật anneal trên 2,5M thì lr khởi đầu tụt còn ~3e-5."),
        ("Ngân sách bước mới (giới hạn 10M):", "Màn 3-1 dùng 5,500,928 bước; màn 5-1 dùng tổng 6,615,040 bước (tính cả phần bỏ sau 6,5M)."),
        ("Phần cứng thực nghiệm:", "Máy Hải: i5-12400F (6C/12T), RTX 3060, WSL2; Máy Hồng Anh: Ryzen 7 7735H (8C/16T), CPU-only, Win 11."),
    ], font_size=13, space_after=8)

    # SLIDE 5: Đường cong học 1-1
    s = blank_slide(prs)
    add_header(s, "3. Đường cong học — Màn 1-1 (Baseline γ = 0,9)", "Hội tụ nhanh trong 2,0M bước, đạt 20/20 lượt chạm cờ (flag_rate = 1,00)", 5, TOTAL)
    add_image_fit(s, FIG / "curves_1-1_gamma09.png", 0.5, 1.15, 7.6, 5.55, "6 đại lượng chẩn đoán PPO trên runs/1-1/2026-11-29_09-01-58")
    add_bullets(s, 8.3, 1.35, 4.5, 5.3, [
        ("Tốc độ học:", "x_pos tăng mạnh từ 509 lên 2,739 trong 600k bước đầu; chạm cột cờ (3,161) ổn định ở cuối run (x TB = 3,116)."),
        ("Tỉ lệ chạm cờ:", "flag_rate > 0 từ bước 86,016; đạt ≥ 0,8 lần đầu ở 503,808 (eval) / 831,488 (train); đạt 0,98 tại mốc ckpt 2,002,944."),
        ("Độ ổn định PPO:", "approx_kl trung vị 0,0083 (1 đỉnh 0,041 tại 1,16M nhưng không sập); clipfrac trung vị 0,100."),
        ("Khám phá (Entropy):", "Giảm đều từ 1,94 (gần đều trên 7 nút) xuống 0,648 — hội tụ tốt mà không sập entropy."),
    ], font_size=13.5, space_after=12)

    # SLIDE 6: Đường cong học 3-1
    s = blank_slide(prs)
    add_header(s, "3. Đường cong học — Màn thưởng bắt buộc 3-1", "Học chuyển giao pilot (0,5M) + bonus (5,0M) → đạt 19/20 lượt (flag_rate = 0,95)", 6, TOTAL)
    add_image_fit(s, FIG / "curves_3-1_pilot_bonus.png", 0.5, 1.15, 7.6, 5.55, "Ghép pilot_3-1 (2,0M–2,5M) và bonus_3-1 (2,5M–7,5M); vạch dọc: mốc resume 2,502,656")
    add_bullets(s, 8.3, 1.35, 4.5, 5.3, [
        ("Giai đoạn pilot (0,5M):", "x_pos tăng 476 → 1,609, chưa chạm cờ; clipfrac đạt đỉnh 0,203 khi thích nghi địa hình mới."),
        ("Giai đoạn bonus (5,0M):", "flag_rate đạt ≥ 0,8 lần đầu tại 3,936,256 (train) và 6,000,640 (eval 10 lượt); có nhịp tụt ngắn quanh 4,0–4,2M (0,81 → 0,28) rồi phục hồi."),
        ("Cuối run (7,503,872):", "ep_return = 107,0; x_pos TB = 3,163,5 (cờ 3,193); flag_rate = 0,95 trên cả train và Mục 4."),
        ("KL & clipfrac về 0:", "Về 0 sau 7,39M–7,48M khi lr giảm xuống ~1e-6 (phù hợp anneal_lr); entropy giữ ~0,64."),
    ], font_size=13.5, space_after=11)

    # SLIDE 7: Màn ngoài danh sách 5-1
    s = blank_slide(prs)
    add_header(s, "3. Điểm thưởng — Màn ngoài danh sách 5-1", "Chuỗi pilot_5-1 → extra_5-1 → extra_5-1_ft đạt flag_rate = 0,85 (10/10 điểm thưởng)", 7, TOTAL)
    add_image_fit(s, FIG / "curves_5-1_chain.png", 0.45, 1.15, 6.7, 5.4, "Chuỗi 3 giai đoạn trên màn 5-1 (vạch dọc: 2,50M và 6,50M)")
    add_image_fit(s, FIG / "failure_5-1_final.png", 7.3, 1.15, 5.55, 3.05, "ket-qua-5-1.json (best_extra_5-1.pt @ 7,0M): 17/20 chạm cờ")
    add_table(s, 7.3, 4.65, 5.55, 2.2, [
        ["Checkpoint 5-1 (Mục 4, 20 lượt)", "flag_rate", "mean_x"],
        ["extra_5-1 @ 6,5M (JSON)", "0,70", "2,894,5"],
        ["extra_5-1 @ 7,0M (Hải báo)", "0,75", "3,015,0"],
        ["extra_5-1 @ 7,5M (JSON)", "0,65", "2,863,8"],
        ["extra_5-1_ft @ 7,0M (NỘP)", "0,85", "2,914,0"],
    ], col_widths=[3.15, 1.15, 1.25], font_size=11.5)

    # SLIDE 8: Thí nghiệm so sánh Gamma (CÓ DÒNG BỔ SUNG CỦA USER)
    s = blank_slide(prs)
    add_header(s, "4. Thí nghiệm so sánh: γ = 0,9 vs γ = 0,99 (Màn 1-1)", "Đối chứng công bằng cùng total_steps = 5M và cùng lịch anneal_lr (lr@2M = 1,50e-4)", 8, TOTAL)
    add_image_fit(s, FIG / "compare_gamma_09_vs_099_fair.png", 0.45, 1.15, 12.4, 3.35, "So sánh công bằng γ = 0,9 (2026-11-29_09-01-58) và γ = 0,99 (sv2_gamma099_fair)")

    add_table(s, 0.55, 4.75, 6.3, 2.15, [
        ["Tiêu chí (1-1, seed 1)", "γ = 0,9", "γ = 0,99 (fair)"],
        ["Bước đầu ≥ 0,8 (eval 5 lượt)", "503,808", "1,003,520"],
        ["Bước đầu ≥ 0,8 (train 100 lượt)", "831,488", "1,564,672"],
        ["Mục 4 @ 2,0M (20 lượt, seed 2026)", "1,00 (3,161)", "0,75 (2,727)"],
    ], col_widths=[3.1, 1.5, 1.7], font_size=11.5)

    add_bullets(s, 7.1, 4.75, 5.7, 2.25, [
        ("Kết quả:", "γ = 0,9 hội tụ sớm hơn và ổn định hơn ở mốc 2,0M (1,00 vs 0,75; 5 lượt chết của γ = 0,99 tại x = 307, 309, 1798, 1954, 2763)."),
        ("Lưu ý bản thử đầu:", "sv2_ablation_gamma_099 dùng total_steps = 2M nên lệch lịch lr, không dùng làm đối chứng chính."),
        ("Hạn chế (quan trọng):", "Hai run gamma chạy trên hai máy khác nhau (GPU RTX 3060/WSL2 với CPU/Windows 11); run công bằng bị ngắt và resume một lần tại 503,808 (1 seed, 5 lượt/mốc) → kết luận chỉ mang tính gợi ý."),
    ], font_size=12, space_after=6)

    # SLIDE 9: Phân tích thất bại
    s = blank_slide(prs)
    add_header(s, "5. Phân tích thất bại & Quá trình chọn màn", "Xác định điểm chết theo tọa độ x và cách nhóm điều chỉnh ngân sách", 9, TOTAL)
    add_image_fit(s, FIG / "failure_3-1_by_checkpoint.png", 0.45, 1.15, 6.2, 3.25, "3-1: x cuối từng lượt qua 10 mốc evals.csv (cụm kẹt 1648–1651 ở 3,0M)")
    add_image_fit(s, FIG / "failure_3-1_final.png", 6.85, 1.15, 5.95, 3.25, "ket-qua-3-1.json: 19/20 chạm cờ; lượt 11 chết x = 776 (81 bước, noop = 25)")

    add_bullets(s, 0.55, 4.7, 12.2, 2.3, [
        ("Màn 3-1 & 5-1:", "Ở 3-1, cụm chết 1648–1651 ở 3,0M biến mất sau 6,0M; chỉ còn 1 lượt chết sớm (x=776, noop=25). Ở 5-1, 3/20 lượt chết rơi vào x=268 (24 bước) và lặp lại ở x=2001 (2 lượt, 177 bước)."),
        ("Vì sao chuyển từ 2-1 sang 3-1?", "Ở bonus_2-1, x_pos TB vẫn tăng (1152 → 1985) nhưng flag_rate = 0,0 (chết 4/10 lượt tại x ≈ 2666–2670 — theo Hải, Mario kẹt đoạn tường cao cần nhảy lên lò xo); cùng mốc 3,49M, 3-1 đã đạt x = 2415 và flag = 0,47."),
        ("Các pilot khác:", "1-2 kẹt 898–1130 (3/5 lượt dừng 978, địa hình hầm trần thấp); 4-2 (x=1528) và 7-1 (x=1281) chưa chạm cờ sau 0,5M bước."),
    ], font_size=13, space_after=7)

    # SLIDE 10: Thảo luận, hạn chế & Phân công
    s = blank_slide(prs)
    add_header(s, "6. Thảo luận, hạn chế & Phân công nhóm", "Đánh giá trung thực điểm mạnh/yếu của PPO và đóng góp từng thành viên", 10, TOTAL)
    add_bullets(s, 0.55, 1.2, 5.6, 5.6, [
        ("Điểm mạnh PPO:", "Cơ chế cắt (ε=0,2) giữ approx_kl ≤ 0,051, học trực tiếp từ điểm ảnh đạt 1,00 / 0,95 / 0,85 mà không cần định hình thưởng."),
        ("Điểm yếu & điều kiện:", "On-policy tốn nhiều mẫu (2M–6,6M bước); phụ thuộc giả lập CPU nhanh (366–553 sps) và thưởng x_pos dày đặc."),
        ("Hạn chế chọn checkpoint 5-1:", "So sánh checkpoint 5-1 trực tiếp trên seed 2026 nên 0,85 có thể hơi lạc quan (tuy bản 7,0M của _ft cũng cao hơn 7,5M ngay trên evals.csv: 0,8 vs 0,7)."),
        ("Sai số thống kê & 1 seed:", "Với 20 lượt, SE ≈ 0,08–0,09; đánh giá trung gian 5–10 lượt gây dao động; mọi cấu hình mới chạy 1 seed."),
    ], font_size=13, space_after=9)

    add_table(s, 6.4, 1.25, 6.4, 5.4, [
        ["Thành viên", "Đóng góp chính"],
        ["SV1: Trịnh Tuấn Hải\n(24022318)", "Khung dự án, cài đặt ppo.py; chạy huấn luyện 1-1, gamma ablation, pilot 6 màn, bonus 3-1 và extra 5-1; chạy pytest (35/35); đánh giá Mục 4, chọn checkpoint và xuất video."],
        ["SV2: Nguyễn Minh Đức\n(24022294)", "Khởi tạo repo; cài đặt compute_gae, wrappers.py, sửa spawn Windows; thiết kế config pilot/bonus/gamma-fair/extra; compare_pilots.py, hình bổ sung, package_submission.py; tổng hợp phần cứng/thời gian, biên soạn báo cáo & slide, điều phối nhóm."],
        ["SV3: Tống Đức Hồng Anh\n(24022258)", "Cài đặt ActorCritic CNN; bộ script analysis/ và lọc thư mục _ trong package_submission.py (7b78084); chạy đối chứng công bằng sv2_gamma099_fair (2M bước) + đánh giá & vẽ hình; soạn Mục 3, 5, 6 và rà soát báo cáo."],
    ], col_widths=[2.1, 4.3], font_size=11.5)

    # SLIDE 11: Demo & Kết thúc
    s = blank_slide(prs)
    add_header(s, "Demo Video & Hỏi đáp (5 phút)", "Sẵn sàng trình chiếu 3 video đánh giá chuẩn Mục 4 (seed 2026)", 11, TOTAL)
    add_card(s, 0.7, 1.75, 3.7, 2.3, "VIDEO DEMO 1", "1-1.mp4", "best_1-1.pt (2,002,944 bước)\nflag_rate = 1,00 (20/20 lượt)", BLUE)
    add_card(s, 4.8, 1.75, 3.7, 2.3, "VIDEO DEMO 2", "3-1.mp4", "best_bonus.pt (7,503,872 bước)\nflag_rate = 0,95 (19/20 lượt)", TEAL)
    add_card(s, 8.9, 1.75, 3.7, 2.3, "VIDEO DEMO 3", "5-1.mp4", "best_extra_5-1.pt (7,000,064 bước)\nflag_rate = 0,85 (17/20 lượt)", RGBColor(0x2E, 0x7D, 0x32))

    tb = s.shapes.add_textbox(Inches(0.7), Inches(4.55), Inches(11.9), Inches(2.0))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = "Cảm ơn thầy/cô và các bạn đã lắng nghe!"
    r.font.name = FONT; r.font.size = Pt(28); r.font.bold = True; r.font.color.rgb = NAVY
    p2 = tf.add_paragraph(); p2.alignment = PP_ALIGN.CENTER; p2.space_before = Pt(12)
    r2 = p2.add_run(); r2.text = "Mời thầy/cô đặt câu hỏi — nhóm sẵn sàng giải thích mã nguồn, thiết lập và số liệu thực nghiệm."
    r2.font.name = FONT; r2.font.size = Pt(15); r2.font.color.rgb = MUTED

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    print(f"saved {OUT} ({OUT.stat().st_size} B, {len(prs.slides)} slides)")


if __name__ == "__main__":
    build()
