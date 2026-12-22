"""Giải phẫu hộp đen (Black-box Probing) trên các checkpoint Mario PPO đã huấn luyện.

Gồm 3 thí nghiệm không cần huấn luyện lại:
  1. Nghịch lý sample() vs argmax() (Stochastic Dithering vs Deterministic Deadlock)
     trên 1-1 (500k, 1.0M, 2.0M), 3-1 và 5-1 theo đúng giao thức Mục 4 (20 lượt, seed 2026).
  2. Kiểm định độ nhạy & phá hủy đầu vào (Input Perturbation / Occlusion) trên best_1-1.pt:
     - baseline (gốc)
     - no_velocity: lặp khung cuối 4 lần [t,t,t,t] (phá tính Markov của FrameStack)
     - mask_hud: che thanh điểm/thời gian phía trên (y < 16)
     - mask_ahead: che vùng phía trước mặt Mario (x in [44, 76], y in [24, 72])
     - mask_ground: che mặt đất & hố (y >= 68)
     - rgb_mean_gray: thay cv2.COLOR_RGB2GRAY (luminance) bằng trung bình đều (R+G+B)/3
  3. Bản đồ nhiệt Saliency (|d logit[a*]/d pixel| của Actor vs |d V(s)/d pixel| của Critic)
     tại 3 tình huống kinh điển trên màn 1-1.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from mario_ppo.env import make_env
from mario_ppo.evaluate import NOOP, load_model
from mario_ppo.wrappers import GrayResize


class MeanGrayResize(gym.ObservationWrapper):
    """Thay thế luminance bằng trung bình 3 kênh (R+G+B)/3 để kiểm định distribution shift."""

    def __init__(self, env, size=84):
        super().__init__(env)
        self.size = size
        self.observation_space = gym.spaces.Box(low=0, high=255, shape=(size, size), dtype=np.uint8)

    def observation(self, obs):
        gray = np.mean(obs.astype(np.float32), axis=2).astype(np.uint8)
        resized = cv2.resize(gray, (self.size, self.size), interpolation=cv2.INTER_AREA)
        return resized.astype(np.uint8, copy=False)


def _swap_gray_wrapper(env, size=84):
    """Thay thế GrayResize bên trong chuỗi wrapper thành MeanGrayResize (giữ nguyên phần còn lại)."""
    cur = env
    while hasattr(cur, "env"):
        if isinstance(cur.env, GrayResize):
            cur.env = MeanGrayResize(cur.env.env, size=size)
            return env
        cur = cur.env
    raise RuntimeError("Không tìm thấy GrayResize trong chuỗi wrapper")


def _perturb_obs(obs_np: np.ndarray, mode: str) -> np.ndarray:
    """Biến đổi tensor quan sát (4, 84, 84) uint8 theo phép thử occlusion."""
    if mode == "clean" or mode == "rgb_mean_gray":
        return obs_np
    arr = obs_np.copy()
    if mode == "no_velocity":
        arr[:] = arr[-1:]
    elif mode == "mask_hud":
        arr[:, :16, :] = 0
    elif mode == "mask_ahead":
        arr[:, 24:72, 44:76] = 0
    elif mode == "mask_ground":
        arr[:, 68:, :] = 0
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return arr


@torch.no_grad()
def eval_probe(
    ckpt: str,
    level: str | None = None,
    episodes: int = 20,
    seed: int = 2026,
    max_steps: int = 3000,
    greedy: bool = False,
    perturb: str = "clean",
) -> dict:
    model, ck = load_model(ckpt, device="cpu")
    cfg = ck["config"]
    level = level or cfg["level"]
    rng = np.random.default_rng(seed)
    noops = [int(n) for n in rng.integers(0, 31, size=episodes)]
    env = make_env(level, **dict(cfg["env"], eval_mode=True, record_frames=False))
    if perturb == "rgb_mean_gray":
        _swap_gray_wrapper(env, size=cfg["env"].get("size", 84))

    model.eval()
    torch.manual_seed(seed)
    results = []
    entropies = []
    timeouts = 0
    try:
        for i, n in enumerate(noops):
            obs, info = env.reset(seed=seed + i)
            done, steps = False, 0
            for _ in range(n):
                obs, _, term, trunc, info = env.step(NOOP)
                if term or trunc:
                    done = True
                    break
            while not done and steps < max_steps:
                obs_in = _perturb_obs(np.asarray(obs), perturb)
                logits, _ = model(torch.as_tensor(obs_in[None]))
                dist = torch.distributions.Categorical(logits=logits)
                entropies.append(float(dist.entropy().item()))
                action = int(logits.argmax(dim=-1).item()) if greedy else int(dist.sample().item())
                obs, _, term, trunc, info = env.step(action)
                done, steps = term or trunc, steps + 1
            if not done and steps >= max_steps:
                timeouts += 1
            results.append({
                "x_pos": int(info.get("x_pos", 0)),
                "flag_get": bool(info.get("flag_get", False)),
                "steps": steps,
            })
    finally:
        env.close()

    xs = [r["x_pos"] for r in results]
    st = [r["steps"] for r in results]
    return {
        "level": level,
        "checkpoint": str(ckpt),
        "global_step": int(ck.get("global_step", 0)),
        "greedy": greedy,
        "perturb": perturb,
        "episodes": episodes,
        "flag_rate": float(np.mean([r["flag_get"] for r in results])),
        "flags": int(sum(r["flag_get"] for r in results)),
        "mean_x_pos": float(np.mean(xs)),
        "mean_steps": float(np.mean(st)),
        "timeouts": int(timeouts),
        "mean_entropy": float(np.mean(entropies)) if entropies else 0.0,
        "x_pos": xs,
        "steps": st,
    }


def generate_saliency_figure(ckpt: str, out_path: Path):
    """Chụp 3 khoảnh khắc tiêu biểu trên 1-1 và vẽ Saliency Map: Actor vs Critic."""
    model, ck = load_model(ckpt, device="cpu")
    cfg = ck["config"]
    model.eval()
    env = make_env("1-1", **dict(cfg["env"], eval_mode=True, record_frames=False))

    # 3 mốc x tiêu biểu trên 1-1: đầu màn gặp Goomba/ống, giữa màn nhảy hố/ống cao, cầu thang cuối
    targets = [
        ("Goomba & Ống đầu (x ≈ 420)", 420),
        ("Hố & Ống cao giữa màn (x ≈ 1150)", 1150),
        ("Cầu thang gần cờ (x ≈ 2400)", 2400),
    ]
    captured = {}

    torch.manual_seed(2026)
    obs, info = env.reset(seed=2026)
    try:
        for _ in range(1500):
            x = int(info.get("x_pos", 0))
            for title, tx in targets:
                if title not in captured and x >= tx:
                    captured[title] = (np.asarray(obs).copy(), x)
            if len(captured) == len(targets):
                break
            with torch.no_grad():
                action, _, _ = model.act(torch.as_tensor(np.asarray(obs)[None]))
            obs, _, term, trunc, info = env.step(int(action))
            if term or trunc:
                break
    finally:
        env.close()

    action_names = ["NOOP", "R", "R+A", "R+B", "R+A+B", "A", "L"]
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 9.2), dpi=200)
    col_titles = ["Khung xám hiện tại (84×84)", "Actor Saliency |∂logit[a*]/∂I|", "Critic Saliency |∂V(s)/∂I|"]

    for row, (title, _) in enumerate(targets):
        if title not in captured:
            continue
        obs_np, actual_x = captured[title]
        x_in = torch.as_tensor(obs_np[None], dtype=torch.float32) / 255.0
        x_in.requires_grad_(True)

        # Forward thủ công qua trunk để giữ gradient theo x_in float32
        hidden = model.trunk(x_in)
        logits = model.policy(hidden)
        value = model.value(hidden).squeeze(-1)

        a_star = int(logits.argmax(dim=-1).item())
        prob_star = float(torch.softmax(logits, dim=-1)[0, a_star].item())

        model.zero_grad()
        logits[0, a_star].backward(retain_graph=True)
        sal_actor = x_in.grad.detach().abs()[0].mean(dim=0).numpy()
        sal_actor = sal_actor / (np.percentile(sal_actor, 99.5) + 1e-8)
        sal_actor = np.clip(sal_actor, 0.0, 1.0)

        x_in.grad.zero_()
        model.zero_grad()
        value[0].backward()
        sal_critic = x_in.grad.detach().abs()[0].mean(dim=0).numpy()
        sal_critic = sal_critic / (np.percentile(sal_critic, 99.5) + 1e-8)
        sal_critic = np.clip(sal_critic, 0.0, 1.0)

        frame = obs_np[-1]
        axes[row, 0].imshow(frame, cmap="gray", vmin=0, vmax=255)
        axes[row, 0].set_ylabel(f"{title}\n(x={actual_x}, a*={action_names[a_star]} {prob_star:.0%}, V={value.item():.1f})",
                                fontsize=8.5, fontweight="bold")
        axes[row, 1].imshow(frame, cmap="gray", vmin=0, vmax=255, alpha=0.55)
        axes[row, 1].imshow(sal_actor, cmap="inferno", alpha=0.65, vmin=0, vmax=1)
        axes[row, 2].imshow(frame, cmap="gray", vmin=0, vmax=255, alpha=0.55)
        axes[row, 2].imshow(sal_critic, cmap="viridis", alpha=0.65, vmin=0, vmax=1)

        for col in range(3):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            if row == 0:
                axes[row, col].set_title(col_titles[col], fontsize=10, fontweight="bold")

    fig.suptitle("Giải phẫu hộp đen CNN (best_1-1.pt): Actor tập trung hành động tức thời vs Critic đánh giá địa hình",
                 fontsize=11, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved saliency figure -> {out_path}")


def plot_probe_summary(results: dict, out_path: Path):
    """Vẽ 2 biểu đồ tổng hợp: (trái) sample vs argmax; (phải) input occlusion."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=200)

    # Panel 1: sample vs argmax
    sa = results["sample_vs_argmax"]
    labels = ["1-1\n(500k)", "1-1\n(1.0M)", "1-1\n(2.0M best)", "3-1\n(best)", "5-1\n(best)"]
    keys = ["1-1_500k", "1-1_1m", "1-1_best", "3-1_best", "5-1_best"]
    y_samp = [sa[k]["sample"]["flag_rate"] * 100 for k in keys]
    y_argm = [sa[k]["argmax"]["flag_rate"] * 100 for k in keys]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax1.bar(x - w / 2, y_samp, w, label="Stochastic sample() (Mục 4)", color="#1f5aa6")
    b2 = ax1.bar(x + w / 2, y_argm, w, label="Greedy argmax()", color="#d9534f")
    ax1.axhline(80, color="gray", linestyle="--", linewidth=1, label="Ngưỡng vượt màn (80%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Tỉ lệ chạm cờ (%)", fontsize=9.5)
    ax1.set_title("(a) Nghịch lý sample() vs argmax() (20 lượt, seed 2026)", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=8, loc="lower left")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5)

    # Panel 2: Input perturbation / occlusion on best_1-1.pt
    occ = results["occlusion_1-1"]
    occ_items = [
        ("Gốc (4 khung\nLuminance)", "clean", "#2e7d32"),
        ("Che HUD\n(y < 16)", "mask_hud", "#1f5aa6"),
        ("Ảnh xám\n(R+G+B)/3", "rgb_mean_gray", "#6a5acd"),
        ("Che mặt đất\n(y ≥ 68)", "mask_ground", "#e67e22"),
        ("Xóa vận tốc\n[t, t, t, t]", "no_velocity", "#c0392b"),
        ("Che trước mặt\nMario", "mask_ahead", "#7f1d1d"),
    ]
    olabels = [it[0] for it in occ_items]
    ovals = [occ[it[1]]["flag_rate"] * 100 for it in occ_items]
    ocols = [it[2] for it in occ_items]
    ox = np.arange(len(olabels))
    obars = ax2.bar(ox, ovals, width=0.58, color=ocols)
    ax2.set_xticks(ox)
    ax2.set_xticklabels(olabels, fontsize=8)
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("Tỉ lệ chạm cờ (%)", fontsize=9.5)
    ax2.set_title("(b) Phá hủy đầu vào trên best_1-1.pt (20 lượt, seed 2026)", fontsize=10, fontweight="bold")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    for bar, it in zip(obars, occ_items):
        h = bar.get_height()
        mx = occ[it[1]]["mean_x_pos"]
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%\n(x={mx:.0f})",
                 ha="center", va="bottom", fontsize=7.2)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved probe summary figure -> {out_path}")


def main():
    root = Path(__file__).resolve().parents[1]
    ckpts = {
        "1-1_500k": (root / "runs/1-1/2026-11-29_09-01-58/checkpoints/step_000503808.pt", "1-1"),
        "1-1_1m": (root / "runs/1-1/2026-11-29_09-01-58/checkpoints/step_001003520.pt", "1-1"),
        "1-1_best": (root / "checkpoints/best_1-1.pt", "1-1"),
        "3-1_best": (root / "checkpoints/best_bonus.pt", "3-1"),
        "5-1_best": (root / "checkpoints/best_extra_5-1.pt", "5-1"),
    }

    out = {"sample_vs_argmax": {}, "occlusion_1-1": {}}

    print("=== 1. Stochastic sample() vs Greedy argmax() ===")
    for key, (path, lvl) in ckpts.items():
        r_s = eval_probe(str(path), level=lvl, greedy=False)
        r_a = eval_probe(str(path), level=lvl, greedy=True)
        out["sample_vs_argmax"][key] = {"sample": r_s, "argmax": r_a}
        print(
            f"  {key:10s} | sample: {r_s['flag_rate']:.2f} (x={r_s['mean_x_pos']:.0f}, ent={r_s['mean_entropy']:.3f}, to={r_s['timeouts']}) "
            f"| argmax: {r_a['flag_rate']:.2f} (x={r_a['mean_x_pos']:.0f}, to={r_a['timeouts']})",
            flush=True,
        )

    print("\n=== 2. Input Perturbation / Occlusion on best_1-1.pt ===")
    best_1_1 = str(root / "checkpoints/best_1-1.pt")
    for mode in ("clean", "mask_hud", "rgb_mean_gray", "mask_ground", "no_velocity", "mask_ahead"):
        if mode == "clean":
            r = out["sample_vs_argmax"]["1-1_best"]["sample"]
        else:
            r = eval_probe(best_1_1, level="1-1", greedy=False, perturb=mode)
        out["occlusion_1-1"][mode] = r
        print(
            f"  {mode:15s} | flag_rate={r['flag_rate']:.2f} ({r['flags']}/20) | mean_x={r['mean_x_pos']:.0f} | to={r['timeouts']}",
            flush=True,
        )

    res_path = root / "analysis/blackbox_probe_results.json"
    res_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[OK] Saved results -> {res_path}")

    print("\n=== 3. Generating Saliency Map & Summary Figures ===")
    generate_saliency_figure(best_1_1, root / "analysis/figures/fig_saliency_actor_critic.png")
    plot_probe_summary(out, root / "analysis/figures/fig_blackbox_probe.png")


if __name__ == "__main__":
    main()
