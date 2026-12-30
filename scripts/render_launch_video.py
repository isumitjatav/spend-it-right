"""Render a sleek ~105s (1920x1080) dark glassmorphic launch demo video for Spend It Right.

Features:
- 5 timed scenes matching 1:45 pacing, #050505 obsidian + #00d9ff cyan + #10b981 emerald theme
- Subtle Ken Burns zoom/pan on report_assets/ figures and live UI screenshots
- Pure-Python rendering (Pillow + NumPy + OpenCV) piped directly to FFmpeg (H.264, yuv420p, BT.709)
- Automatic audio slot for video_assets/demo_voiceover.mp3 (normalizes & mixes when present)

Usage:
    python scripts/render_launch_video.py
    python scripts/render_launch_video.py --config scripts/video_config.json
"""
import argparse
import json
import math
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "report_assets"

# Brand palette (RGB)
BG_RGB = (5, 5, 5)
CYAN = (0, 217, 255)
EMERALD = (16, 185, 129)
OFF_WHITE = (244, 244, 245)
MUTED = (161, 161, 170)
DARK_CARD = (12, 14, 18)


def ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def ease_in_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 4 * t * t * t if t < 0.5 else 1 - ((-2 * t + 2) ** 3) / 2


_FONT_CACHE: Dict[Tuple[int, bool], ImageFont.FreeTypeFont] = {}
_FRAME_CACHE: Dict[Tuple[int, int, Tuple[int, int, int]], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
_TEXT_CACHE: Dict[Tuple, Tuple[np.ndarray, np.ndarray]] = {}


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    key = (size, bold)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/calibrib.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/calibri.ttf"]
    )
    font = None
    for path in candidates:
        if Path(path).exists():
            font = ImageFont.truetype(path, size=size)
            break
    if font is None:
        font = ImageFont.load_default()
    _FONT_CACHE[key] = font
    return font


def _get_frame_chrome(box_w: int, box_h: int, accent_bgr: Tuple[int, int, int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    key = (box_w, box_h, accent_bgr)
    if key in _FRAME_CACHE:
        return _FRAME_CACHE[key]
    mask_img = Image.new("L", (box_w, box_h), 0)
    ImageDraw.Draw(mask_img).rounded_rectangle([0, 0, box_w - 1, box_h - 1], radius=22, fill=255)
    mask = np.asarray(mask_img, dtype=np.float32) / 255.0

    border_img = Image.new("RGBA", (box_w, box_h), (0, 0, 0, 0))
    bdraw = ImageDraw.Draw(border_img)
    bdraw.rounded_rectangle([1, 1, box_w - 2, box_h - 2], radius=22, outline=(255, 255, 255, 42), width=2)
    bdraw.line([(40, 2), (box_w - 40, 2)], fill=(accent_bgr[2], accent_bgr[1], accent_bgr[0], 170), width=2)
    b_arr = np.asarray(border_img, dtype=np.float32)
    ba = b_arr[:, :, 3:4] / 255.0
    b_bgr = b_arr[:, :, [2, 1, 0]]
    _FRAME_CACHE[key] = (mask, ba, b_bgr)
    return _FRAME_CACHE[key]


def build_background(w: int, h: int) -> np.ndarray:
    """Create sleek #050505 obsidian canvas with soft cyan/emerald ambient glows (BGR uint8)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = xx / w
    ny = yy / h

    bg = np.zeros((h, w, 3), dtype=np.float32)
    bg[:, :, 0] = BG_RGB[2]
    bg[:, :, 1] = BG_RGB[1]
    bg[:, :, 2] = BG_RGB[0]

    # Top-left electric cyan glow
    g1 = np.exp(-(((nx - 0.14) ** 2) / 0.16 + ((ny - 0.08) ** 2) / 0.22))
    bg[:, :, 0] += g1 * 26.0
    bg[:, :, 1] += g1 * 22.0
    bg[:, :, 2] += g1 * 2.0

    # Bottom-right emerald glow
    g2 = np.exp(-(((nx - 0.86) ** 2) / 0.18 + ((ny - 0.90) ** 2) / 0.22))
    bg[:, :, 0] += g2 * 12.0
    bg[:, :, 1] += g2 * 22.0
    bg[:, :, 2] += g2 * 3.0

    # Very subtle top-center radial lift
    g3 = np.exp(-(((nx - 0.50) ** 2) / 0.28 + ((ny - 0.45) ** 2) / 0.30))
    bg += g3[:, :, None] * 6.0

    # Subtle dot grid texture for dark glass depth
    grid = ((np.arange(h) % 48 == 0)[:, None] & (np.arange(w) % 48 == 0)[None, :])
    bg[grid] += 14.0

    return np.clip(bg, 0, 255).astype(np.uint8)


def load_image_bgr(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def make_glass_framed_panel(
    img_bgr: np.ndarray,
    box_w: int,
    box_h: int,
    zoom: float = 1.0,
    pan_x: float = 0.0,
    pan_y: float = 0.0,
    pad: int = 18,
    accent_bgr: Tuple[int, int, int] = (255, 217, 0),
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit img_bgr into a sleek frosted dark-glass container with smooth Ken Burns zoom/pan.

    Returns (panel_bgr, alpha_mask_0_1).
    """
    inner_w = box_w - 2 * pad
    inner_h = box_h - 2 * pad
    ih, iw = img_bgr.shape[:2]

    # Aspect-preserving fit inside inner box
    scale = min(inner_w / iw, inner_h / ih) * zoom
    nw = max(1, int(round(iw * scale)))
    nh = max(1, int(round(ih * scale)))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)

    # Crop/center inside inner_w x inner_h with gentle pan
    canvas = np.full((inner_h, inner_w, 3), (24, 26, 32), dtype=np.uint8)
    # If image is bright (white-background Matplotlib figure), mount on crisp off-white rounded mat
    mean_luma = float(img_bgr.mean())
    if mean_luma > 180:
        canvas[:] = (250, 250, 252)

    cx = (inner_w - nw) // 2 + int(pan_x * min(max(0, nw - inner_w), 120))
    cy = (inner_h - nh) // 2 + int(pan_y * min(max(0, nh - inner_h), 80))

    sx1 = max(0, -cx)
    sy1 = max(0, -cy)
    dx1 = max(0, cx)
    dy1 = max(0, cy)
    cw = min(nw - sx1, inner_w - dx1)
    ch = min(nh - sy1, inner_h - dy1)
    if cw > 0 and ch > 0:
        canvas[dy1:dy1 + ch, dx1:dx1 + cw] = resized[sy1:sy1 + ch, sx1:sx1 + cw]

    # Compose rounded glass outer frame
    panel = np.full((box_h, box_w, 3), (18, 20, 26), dtype=np.uint8)
    panel[pad:pad + inner_h, pad:pad + inner_w] = canvas

    # Reuse cached rounded glass mask & border chrome
    mask, ba, b_bgr = _get_frame_chrome(box_w, box_h, accent_bgr)
    # Apply border only along top/side border pixels cleanly
    panel = np.clip(panel.astype(np.float32) * (1.0 - ba) + b_bgr * ba, 0, 255).astype(np.uint8)

    return panel, mask


def blend_rgba(dst_bgr: np.ndarray, src_bgr: np.ndarray, mask: np.ndarray, x: int, y: int, opacity: float = 1.0) -> None:
    if opacity <= 0.001:
        return
    H, W = dst_bgr.shape[:2]
    h, w = src_bgr.shape[:2]
    sx1 = max(0, -x)
    sy1 = max(0, -y)
    dx1 = max(0, x)
    dy1 = max(0, y)
    cw = min(w - sx1, W - dx1)
    ch = min(h - sy1, H - dy1)
    if cw <= 0 or ch <= 0:
        return
    roi = dst_bgr[dy1:dy1 + ch, dx1:dx1 + cw]
    patch = src_bgr[sy1:sy1 + ch, sx1:sx1 + cw]
    if opacity >= 0.995:
        # Fast copy for fully opaque interior
        roi[mask[sy1:sy1 + ch, sx1:sx1 + cw] > 0.99] = patch[mask[sy1:sy1 + ch, sx1:sx1 + cw] > 0.99]
        edge = (mask[sy1:sy1 + ch, sx1:sx1 + cw] > 0.0) & (mask[sy1:sy1 + ch, sx1:sx1 + cw] <= 0.99)
        if np.any(edge):
            a = mask[sy1:sy1 + ch, sx1:sx1 + cw][edge, None]
            roi[edge] = (roi[edge].astype(np.float32) * (1.0 - a) + patch[edge].astype(np.float32) * a).astype(np.uint8)
    else:
        cv2.addWeighted(patch, opacity, roi, 1.0 - opacity, 0, dst=roi)


def _build_text_sprite(
    W: int,
    H: int,
    kicker: str,
    headline: str,
    subline: str,
    center_mode: bool,
    pills: Optional[Tuple[Tuple[str, Tuple[int, int, int]], ...]],
    footer_note: str,
) -> Tuple[np.ndarray, np.ndarray]:
    key = (W, H, kicker, headline, subline, center_mode, pills, footer_note)
    if key in _TEXT_CACHE:
        return _TEXT_CACHE[key]
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    f_kick = load_font(22, bold=True)
    f_head = load_font(62 if center_mode else 50, bold=True)
    f_sub = load_font(26 if center_mode else 23, bold=False)
    f_pill = load_font(21, bold=True)
    f_foot = load_font(19, bold=False)

    if center_mode:
        ky = 360
        kw = draw.textlength(kicker, font=f_kick)
        draw.text(((W - kw) / 2, ky), kicker, font=f_kick, fill=(CYAN[0], CYAN[1], CYAN[2], 255))
        hw = draw.textlength(headline, font=f_head)
        draw.text(((W - hw) / 2, ky + 48), headline, font=f_head, fill=(OFF_WHITE[0], OFF_WHITE[1], OFF_WHITE[2], 255))
        x0 = (W - 280) // 2
        draw.line([(x0, ky + 138), (x0 + 280, ky + 138)], fill=(EMERALD[0], EMERALD[1], EMERALD[2], 255), width=3)
        sw = draw.textlength(subline, font=f_sub)
        draw.text(((W - sw) / 2, ky + 168), subline, font=f_sub, fill=(MUTED[0], MUTED[1], MUTED[2], 220))
    else:
        kx, ky = 96, 58
        draw.ellipse([kx, ky + 8, kx + 11, ky + 19], fill=(CYAN[0], CYAN[1], CYAN[2], 255))
        draw.text((kx + 22, ky), kicker, font=f_kick, fill=(CYAN[0], CYAN[1], CYAN[2], 255))
        draw.text((kx, ky + 34), headline, font=f_head, fill=(OFF_WHITE[0], OFF_WHITE[1], OFF_WHITE[2], 255))
        draw.text((kx, ky + 100), subline, font=f_sub, fill=(MUTED[0], MUTED[1], MUTED[2], 220))

    if pills:
        widths = [int(draw.textlength(lbl, font=f_pill)) + 44 for lbl, _ in pills]
        gap = 18
        total_w = sum(widths) + gap * (len(pills) - 1)
        px = (W - total_w) // 2
        py = 650 if center_mode else 956
        for (lbl, col), pw in zip(pills, widths):
            draw.rounded_rectangle(
                [px, py, px + pw, py + 48],
                radius=24,
                fill=(col[0], col[1], col[2], 34),
                outline=(col[0], col[1], col[2], 160),
                width=2,
            )
            lw = draw.textlength(lbl, font=f_pill)
            draw.text((px + (pw - lw) / 2, py + 11), lbl, font=f_pill, fill=(OFF_WHITE[0], OFF_WHITE[1], OFF_WHITE[2], 255))
            px += pw + gap

    if footer_note:
        fw = draw.textlength(footer_note, font=f_foot)
        draw.text(((W - fw) / 2, H - 50), footer_note, font=f_foot, fill=(MUTED[0], MUTED[1], MUTED[2], 170))

    arr = np.asarray(overlay, dtype=np.uint8)
    bgr = arr[:, :, [2, 1, 0]]
    alpha = arr[:, :, 3]
    _TEXT_CACHE[key] = (bgr, alpha)
    return _TEXT_CACHE[key]


def draw_text_layer(
    frame_bgr: np.ndarray,
    kicker: str,
    headline: str,
    subline: str,
    opacity: float,
    y_shift: int = 0,
    center_mode: bool = False,
    pills: Optional[List[Tuple[str, Tuple[int, int, int]]]] = None,
    progress_bar: Optional[Tuple[str, float]] = None,
    footer_note: str = "",
) -> np.ndarray:
    if opacity <= 0.01:
        return frame_bgr
    H, W = frame_bgr.shape[:2]
    pills_key = tuple(pills) if pills else None
    t_bgr, t_alpha = _build_text_sprite(W, H, kicker, headline, subline, center_mode, pills_key, footer_note)

    # Fast composite using non-zero mask pixels only (10-20x faster than full 1080p float32)
    ys = slice(max(0, y_shift), H) if y_shift >= 0 else slice(0, H + y_shift)
    sy = slice(0, H - y_shift) if y_shift >= 0 else slice(-y_shift, H)
    alpha_roi = t_alpha[sy, :]
    nz = alpha_roi > 0
    if np.any(nz):
        roi = frame_bgr[ys, :]
        a = (alpha_roi[nz].astype(np.float32) * (opacity / 255.0))[:, None]
        roi[nz] = (roi[nz].astype(np.float32) * (1.0 - a) + t_bgr[sy, :][nz].astype(np.float32) * a).astype(np.uint8)

    if progress_bar is not None:
        label, frac = progress_bar
        frac = max(0.0, min(1.0, frac))
        bx, by, bw, bh = 260, 962, W - 520, 16
        # Draw crisp rounded-ish progress bar directly with OpenCV
        cv2.rectangle(frame_bgr, (bx, by), (bx + bw, by + bh), (40, 44, 52), -1)
        fill_w = max(8, int(bw * frac))
        cv2.rectangle(frame_bgr, (bx, by), (bx + fill_w, by + bh), (EMERALD[2], EMERALD[1], EMERALD[0]), -1)
        # Render label cleanly via tiny Pillow patch
        strip = Image.new("RGBA", (bw, 36), (0, 0, 0, 0))
        sd = ImageDraw.Draw(strip)
        ff = load_font(20, bold=False)
        lw = sd.textlength(label, font=ff)
        sd.text(((bw - lw) / 2, 4), label, font=ff, fill=(OFF_WHITE[0], OFF_WHITE[1], OFF_WHITE[2], int(230 * opacity)))
        sa = np.asarray(strip, dtype=np.uint8)
        snz = sa[:, :, 3] > 0
        if np.any(snz):
            sroi = frame_bgr[by - 34:by + 2, bx:bx + bw]
            aa = (sa[:, :, 3][snz].astype(np.float32) / 255.0)[:, None]
            sroi[snz] = (sroi[snz].astype(np.float32) * (1.0 - aa) + sa[:, :, [2, 1, 0]][snz].astype(np.float32) * aa).astype(np.uint8)

    return frame_bgr


def generate_ambient_bed(wav_path: Path, duration_s: float, sample_rate: int = 44100) -> None:
    """Synthesize a gentle, clean obsidian ambient pad + subtle scene-change chimes."""
    n = int(duration_s * sample_rate)
    t = np.linspace(0, duration_s, n, endpoint=False, dtype=np.float32)

    # Warm minimal minor-9th drone pad (A2, E3, B3, C4)
    freqs = [110.0, 164.81, 246.94, 261.63]
    left = np.zeros(n, dtype=np.float32)
    right = np.zeros(n, dtype=np.float32)
    for idx, f in enumerate(freqs):
        lfo = 0.72 + 0.28 * np.sin(2 * np.pi * (0.06 + idx * 0.015) * t + idx)
        left += 0.14 * lfo * np.sin(2 * np.pi * (f - 0.18) * t)
        right += 0.14 * lfo * np.sin(2 * np.pi * (f + 0.18) * t)

    # Soft scene boundary chime cues
    for mark in [0.05, 18.0, 38.0, 60.0, 84.0]:
        s = int(mark * sample_rate)
        ln = min(int(1.8 * sample_rate), n - s)
        if ln > 0:
            tt = np.linspace(0, ln / sample_rate, ln, endpoint=False, dtype=np.float32)
            env = np.exp(-tt * 2.6) * (1.0 - np.exp(-tt * 45.0))
            chime = 0.18 * env * (np.sin(2 * np.pi * 523.25 * tt) + 0.5 * np.sin(2 * np.pi * 783.99 * tt))
            left[s:s + ln] += chime
            right[s:s + ln] += chime * 0.9

    # Master fade in/out
    fade_in = int(1.5 * sample_rate)
    fade_out = int(2.5 * sample_rate)
    env_master = np.ones(n, dtype=np.float32)
    env_master[:fade_in] = np.linspace(0, 1, fade_in)
    env_master[-fade_out:] = np.linspace(1, 0, fade_out)
    left *= env_master
    right *= env_master

    stereo = np.stack([left, right], axis=1)
    stereo = np.clip(stereo, -0.95, 0.95)
    pcm = (stereo * 32767).astype(np.int16)

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def render_video(config_path: Path) -> None:
    with open(config_path, encoding="utf-8") as f:
        cfg = json.load(f)

    W = int(cfg["width"])
    H = int(cfg["height"])
    FPS = int(cfg["fps"])
    scenes = cfg["scenes"]
    total_dur = float(scenes[-1]["end"])
    total_frames = int(round(total_dur * FPS))
    out_path = ROOT / cfg["output_path"]
    vo_path = ROOT / cfg["voiceover_path"]
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Rendering {W}x{H} @ {FPS}fps ({total_dur:.1f}s = {total_frames} frames) -> {out_path}")

    bg_base = build_background(W, H)

    # Load all real project visuals
    imgs: Dict[str, np.ndarray] = {
        "fig1": load_image_bgr(ASSETS / "fig1_architecture.png"),
        "fig2": load_image_bgr(ASSETS / "fig2_budget_allocation.png"),
        "fig3": load_image_bgr(ASSETS / "fig3_model_performance.png"),
        "fig4": load_image_bgr(ASSETS / "fig4_data_overview.png"),
        "dash": load_image_bgr(ASSETS / "ui_dashboard.png"),
        "plan1": load_image_bgr(ASSETS / "ui_plan1.png"),
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        raw_mp4 = tmp / "video_only.mp4"

        ff_cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{W}x{H}", "-r", str(FPS),
            "-i", "-",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
            "-pix_fmt", "yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-movflags", "+faststart",
            str(raw_mp4),
        ]
        proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

        try:
            for fi in range(total_frames):
                t = fi / FPS
                frame = bg_base.copy()

                # Scene 1 (0–18s): Hook + Architecture
                if t < 18.0:
                    sc = scenes[0]
                    lt = t - sc["start"]
                    dur = sc["end"] - sc["start"]
                    fade_out = 1.0 - ease_out_cubic((lt - (dur - 0.8)) / 0.8) if lt > dur - 0.8 else 1.0

                    if lt < 3.6:
                        # Opening title lockup in motion
                        op = ease_out_cubic(lt / 0.7) * (1.0 - ease_out_cubic((lt - 3.0) / 0.6) if lt > 3.0 else 1.0)
                        frame = draw_text_layer(
                            frame, sc["kicker"], sc["headline"], sc["subline"],
                            opacity=op, y_shift=int((1.0 - ease_out_cubic(lt / 0.8)) * 26),
                            center_mode=True,
                        )
                    else:
                        pt = lt - 3.6
                        op_t = ease_out_cubic(pt / 0.7) * fade_out
                        zoom = 1.0 + 0.045 * ease_in_out_cubic(pt / 14.4)
                        panel, mask = make_glass_framed_panel(imgs["fig1"], 1728, 690, zoom=zoom, accent_bgr=(255, 217, 0))
                        y_off = int((1.0 - ease_out_cubic(pt / 0.8)) * 34)
                        blend_rgba(frame, panel, mask, (W - 1728) // 2, 226 + y_off, op_t)
                        frame = draw_text_layer(
                            frame, sc["kicker"], "Three agents. One grounded plan.",
                            "Zero follower-count leakage  ·  Deterministic ML + grounded LLM layer",
                            opacity=op_t,
                            pills=[
                                ("Trend Scout", CYAN),
                                ("Influencer Intel · 80% CI", EMERALD),
                                ("Campaign Auditor · 6.85/10", CYAN),
                            ],
                        )

                # Scene 2 (18–38s): Real Public Data (YouNiverse)
                elif t < 38.0:
                    sc = scenes[1]
                    lt = t - sc["start"]
                    dur = sc["end"] - sc["start"]
                    op = ease_out_cubic(lt / 0.7) * (1.0 - ease_out_cubic((lt - (dur - 0.8)) / 0.8) if lt > dur - 0.8 else 1.0)
                    p = ease_in_out_cubic(lt / dur)
                    zoom = 1.0 + 0.055 * p
                    pan_x = -0.35 + 0.70 * p
                    panel, mask = make_glass_framed_panel(imgs["fig4"], 1728, 690, zoom=zoom, pan_x=pan_x, accent_bgr=(129, 185, 16))
                    y_off = int((1.0 - ease_out_cubic(lt / 0.8)) * 28)
                    blend_rgba(frame, panel, mask, (W - 1728) // 2, 226 + y_off, op)
                    frame = draw_text_layer(
                        frame, sc["kicker"], sc["headline"], sc["subline"],
                        opacity=op,
                        pills=[
                            ("500 Creators (50 Unseen)", CYAN),
                            ("120,502 Posts · 2017–2019", EMERALD),
                            ("235,868 Topic-Week Rows", CYAN),
                            ("4 / 5 Price Bands", EMERALD),
                        ],
                    )

                # Scene 3 (38–60s): Live Product & Glassmorphic UI
                elif t < 60.0:
                    sc = scenes[2]
                    lt = t - sc["start"]
                    dur = sc["end"] - sc["start"]
                    op_scene = ease_out_cubic(lt / 0.7) * (1.0 - ease_out_cubic((lt - (dur - 0.8)) / 0.8) if lt > dur - 0.8 else 1.0)

                    # Beat A: Dashboard (0–10s), Beat B: Plan #1 (10–22s)
                    if lt < 10.5:
                        p = ease_in_out_cubic(lt / 10.5)
                        fade_swap = 1.0 - ease_out_cubic((lt - 9.7) / 0.8) if lt > 9.7 else 1.0
                        panel, mask = make_glass_framed_panel(imgs["dash"], 1660, 665, zoom=1.0 + 0.04 * p, accent_bgr=(255, 217, 0))
                        blend_rgba(frame, panel, mask, (W - 1660) // 2, 228, op_scene * fade_swap)
                        bar_frac = ease_out_cubic(min(1.0, lt / 3.0)) * 0.92
                        frame = draw_text_layer(
                            frame, sc["kicker"], "Live Dashboard on Render",
                            "spend-it-right-nf00.onrender.com  ·  500 creators  ·  120,502 posts ready",
                            opacity=op_scene,
                            progress_bar=("Plan #1 Approved  ·  ₹9,20,000 / ₹10,00,000 allocated (92%)", bar_frac),
                        )
                    else:
                        bt = lt - 10.5
                        p = ease_in_out_cubic(bt / 11.5)
                        op_b = ease_out_cubic(bt / 0.6) * op_scene
                        panel, mask = make_glass_framed_panel(imgs["plan1"], 1660, 665, zoom=1.0 + 0.05 * p, pan_y=0.25 * p, accent_bgr=(129, 185, 16))
                        blend_rgba(frame, panel, mask, (W - 1660) // 2, 228, op_b)
                        bar_frac = ease_out_cubic(min(1.0, bt / 2.2)) * 0.92
                        frame = draw_text_layer(
                            frame, sc["kicker"], sc["headline"],
                            "Live budget/limit edits  ·  80% CQR range bars  ·  Disagreement cards  ·  $0.0000 fallback",
                            opacity=op_b,
                            progress_bar=("Live Re-plan: \"Cut budget to ₹6,00,000, max 1 mega\" → ₹5,96,000 / 9 creators", bar_frac),
                        )

                # Scene 4 (60–84s): Proof, Baselines & Budget Allocation
                elif t < 84.0:
                    sc = scenes[3]
                    lt = t - sc["start"]
                    dur = sc["end"] - sc["start"]
                    op_scene = ease_out_cubic(lt / 0.7) * (1.0 - ease_out_cubic((lt - (dur - 0.8)) / 0.8) if lt > dur - 0.8 else 1.0)

                    if lt < 13.0:
                        p = ease_in_out_cubic(lt / 13.0)
                        fade_swap = 1.0 - ease_out_cubic((lt - 12.2) / 0.8) if lt > 12.2 else 1.0
                        panel, mask = make_glass_framed_panel(imgs["fig3"], 1728, 690, zoom=1.0 + 0.06 * p, pan_x=0.35 * p, accent_bgr=(129, 185, 16))
                        blend_rgba(frame, panel, mask, (W - 1728) // 2, 226, op_scene * fade_swap)
                        frame = draw_text_layer(
                            frame, sc["kicker"], sc["headline"],
                            "15,798,459 views over 5 weekly dates  ·  +53.3% vs. most-followed · +0.8% vs. planner-only",
                            opacity=op_scene,
                            pills=[
                                ("Seen MAE: 0.8438 (vs 0.8820)", EMERALD),
                                ("Unseen Full: 0.7262", CYAN),
                                ("80% CQR: 79.32%", EMERALD),
                                ("Auditor: 6.85 / 10", CYAN),
                            ],
                        )
                    else:
                        bt = lt - 13.0
                        p = ease_in_out_cubic(bt / 11.0)
                        op_b = ease_out_cubic(bt / 0.6) * op_scene
                        panel, mask = make_glass_framed_panel(imgs["fig2"], 1728, 690, zoom=1.0 + 0.05 * p, pan_x=-0.25 + 0.50 * p, accent_bgr=(255, 217, 0))
                        blend_rgba(frame, panel, mask, (W - 1728) // 2, 226, op_b)
                        frame = draw_text_layer(
                            frame, sc["kicker"], "97.6% budget utilization.",
                            "Plan #1: ₹9,20,000 approved  ·  Plans #2 & #3: ₹9,76,000 / ₹10,00,000",
                            opacity=op_b,
                            progress_bar=("Plan #2 Allocation  ·  ₹9,76,000 / ₹10,00,000 (97.6%)", 0.976 * ease_out_cubic(min(1.0, bt / 2.2))),
                        )

                # Scene 5 (84–105s): Honest Limits + Closing Lockup (stationary final 1.5s+)
                else:
                    sc = scenes[4]
                    lt = t - sc["start"]
                    op = ease_out_cubic(lt / 0.9)
                    y_shift = int((1.0 - ease_out_cubic(lt / 0.9)) * 22)
                    frame = draw_text_layer(
                        frame,
                        sc["kicker"],
                        sc["headline"],
                        sc["subline"],
                        opacity=op,
                        y_shift=y_shift,
                        center_mode=True,
                        pills=[
                            ("Trend Scout: 3.60/10 (vs 0.60/10)", EMERALD),
                            ("3-Post Cold Start: 0.7750", MUTED),
                            ("Offline Cost: $0.00 / plan", EMERALD),
                        ],
                        footer_note="UDGAM '27 · EnCode × Live2.ai  ·  Data: YouNiverse (CC-BY-4.0)  ·  Reproduce: python reproduce.py",
                    )

                # Subtle global timeline progress bar along very bottom edge (2px)
                prog_w = int(W * (fi / max(1, total_frames - 1)))
                frame[H - 4:H, :prog_w] = (255, 217, 0) if t < 60 else (129, 185, 16)

                proc.stdin.write(frame.tobytes())
                if fi % (FPS * 15) == 0:
                    print(f"  Progress: {t:5.1f}s / {total_dur:.1f}s ({int(100 * fi / total_frames)}%)", flush=True)

            proc.stdin.close()
            stderr = proc.stderr.read().decode("utf-8", errors="replace")
            rc = proc.wait()
            if rc != 0:
                print(stderr)
                sys.exit(rc)
        except Exception:
            proc.kill()
            raise

        # Mux audio (voiceover slot if present + subtle ambient bed)
        amb_wav = tmp / "ambient.wav"
        if cfg.get("ambient_bed_enabled", True):
            generate_ambient_bed(amb_wav, total_dur)

        if vo_path.exists():
            print(f"Detected voiceover track: {vo_path} — mixing and normalizing to -14 LUFS...")
            vo_vol = float(cfg.get("ambient_volume_with_vo", 0.06))
            mux_cmd = [
                "ffmpeg", "-y",
                "-i", str(raw_mp4),
                "-i", str(vo_path),
                "-i", str(amb_wav),
                "-filter_complex",
                f"[1:a]aresample=44100,volume=1.0[vo];"
                f"[2:a]volume={vo_vol}[bg];"
                f"[vo][bg]amix=inputs=2:duration=first:dropout_transition=2,loudnorm=I=-14:TP=-1.5:LRA=11[aout]",
                "-map", "0:v", "-map", "[aout]",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                "-shortest", "-movflags", "+faststart",
                str(out_path),
            ]
        elif cfg.get("ambient_bed_enabled", True):
            print(f"No voiceover at {vo_path} — muxing subtle ambient bed (drop demo_voiceover.mp3 in later & re-run!).")
            amb_vol = float(cfg.get("ambient_volume_no_vo", 0.16))
            mux_cmd = [
                "ffmpeg", "-y",
                "-i", str(raw_mp4),
                "-i", str(amb_wav),
                "-filter_complex", f"[1:a]volume={amb_vol}[aout]",
                "-map", "0:v", "-map", "[aout]",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
                "-shortest", "-movflags", "+faststart",
                str(out_path),
            ]
        else:
            mux_cmd = ["ffmpeg", "-y", "-i", str(raw_mp4), "-c", "copy", str(out_path)]

        res = subprocess.run(mux_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if res.returncode != 0:
            print(res.stderr.decode("utf-8", errors="replace"))
            sys.exit(res.returncode)

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"\nDone! Exported: {out_path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="scripts/video_config.json")
    args = parser.parse_args()
    render_video(ROOT / args.config if not Path(args.config).is_absolute() else Path(args.config))
