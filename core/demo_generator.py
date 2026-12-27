"""Sample Demo Video Generator for Video Sense AI.

Generates realistic MP4 videos with Windows SAPI speech synthesis (or fallback
audio) + rendered visual slides + blank/silent sections so the user can test
and demonstrate all 3 features immediately without needing external test files.
"""

from pathlib import Path
import subprocess
from typing import List, Tuple

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import soundfile as sf


def _synthesize_speech_wav(text: str, wav_path: str) -> bool:
    """Use Windows SAPI SpeechSynthesizer via PowerShell to render spoken WAV."""
    safe_text = text.replace("'", "''")
    ps_cmd = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$s.Rate = 0; "
        f"$s.SetOutputToWaveFile('{wav_path}'); "
        f"$s.Speak('{safe_text}'); "
        "$s.Dispose();"
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return proc.returncode == 0 and Path(wav_path).exists() and Path(wav_path).stat().st_size > 2000


def _render_slide_image(
    title: str,
    bullets: List[str],
    bg_rgb: Tuple[int, int, int],
    accent_rgb: Tuple[int, int, int],
    out_path: str,
    width: int = 854,
    height: int = 480,
) -> None:
    img = Image.new("RGB", (width, height), bg_rgb)
    draw = ImageDraw.Draw(img)

    # Top banner
    draw.rectangle([0, 0, width, 74], fill=accent_rgb)
    try:
        font_title = ImageFont.truetype("arial.ttf", 28)
        font_body = ImageFont.truetype("arial.ttf", 20)
        font_small = ImageFont.truetype("arial.ttf", 15)
    except Exception:
        font_title = ImageFont.load_default()
        font_body = font_title
        font_small = font_title

    draw.text((32, 22), title, fill=(255, 255, 255), font=font_title)
    y = 110
    for b in bullets:
        draw.text((40, y), f"-  {b}", fill=(25, 35, 50), font=font_body)
        y += 52

    draw.rectangle([32, height - 48, width - 32, height - 46], fill=accent_rgb)
    draw.text((32, height - 36), "Video Sense AI — Sample Demo Clip", fill=(90, 100, 120), font=font_small)
    img.save(out_path)


def _render_blank_image(out_path: str, width: int = 854, height: int = 480) -> None:
    img = Image.new("RGB", (width, height), (0, 0, 0))
    img.save(out_path)


def _build_video_from_segments(
    segments: List[Tuple[str, float, str]],
    output_mp4: str,
    work_dir: Path,
) -> str:
    """segments = list of (image_path, duration_sec, wav_path_or_empty)."""
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    clip_paths: List[str] = []

    for idx, (img_path, dur, wav_path) in enumerate(segments):
        seg_mp4 = str(work_dir / f"seg_{idx:02d}.mp4")
        if wav_path and Path(wav_path).exists():
            # Measure wav duration and pad or match
            samples, sr = sf.read(wav_path)
            wav_dur = len(samples) / float(sr)
            final_dur = max(dur, wav_dur + 0.4)
            cmd = [
                ffmpeg_exe, "-y",
                "-loop", "1", "-i", img_path,
                "-i", wav_path,
                "-t", f"{final_dur:.2f}",
                "-c:v", "libx264", "-tune", "stillimage", "-pix_fmt", "yuv420p",
                "-r", "24", "-c:a", "aac", "-b:a", "128k",
                "-ar", "16000", "-ac", "1",
                seg_mp4,
            ]
        else:
            # Silent audio track
            cmd = [
                ffmpeg_exe, "-y",
                "-loop", "1", "-i", img_path,
                "-f", "lavfi", "-i", "anullsrc=channel_layout=mono:sample_rate=16000",
                "-t", f"{dur:.2f}",
                "-c:v", "libx264", "-tune", "stillimage", "-pix_fmt", "yuv420p",
                "-r", "24", "-c:a", "aac", "-b:a", "128k",
                "-shortest",
                seg_mp4,
            ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Segment build failed: {proc.stderr[-500:]}")
        clip_paths.append(seg_mp4)

    concat_txt = work_dir / "concat_list.txt"
    concat_txt.write_text(
        "\n".join(f"file '{Path(p).resolve().as_posix()}'" for p in clip_paths),
        encoding="utf-8",
    )
    cmd_cat = [
        ffmpeg_exe, "-y",
        "-f", "concat", "-safe", "0",
        "-i", str(concat_txt),
        "-c", "copy",
        "-movflags", "+faststart",
        output_mp4,
    ]
    proc = subprocess.run(cmd_cat, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Demo concat failed: {proc.stderr[-500:]}")
    return output_mp4


def generate_sample_videos(sample_dir: str) -> dict:
    """Create ready-to-use demo videos if they do not already exist."""
    base = Path(sample_dir)
    base.mkdir(parents=True, exist_ok=True)
    tmp = base / "_build_tmp"
    tmp.mkdir(parents=True, exist_ok=True)

    outputs = {}

    # 1. Educational Lecture with 30-second blank+silent intro
    edu_mp4 = base / "demo_educational_30s_blank.mp4"
    if not edu_mp4.exists():
        blank_img = str(tmp / "blank.png")
        _render_blank_image(blank_img)

        s1_img = str(tmp / "edu_1.png")
        _render_slide_image(
            "Machine Learning Lecture — Chapter 1",
            [
                "What is Machine Learning?",
                "Algorithms learn patterns directly from training data",
                "Supervised vs Unsupervised Learning concepts",
            ],
            (245, 249, 255),
            (37, 99, 235),
            s1_img,
        )
        s1_wav = str(tmp / "edu_1.wav")
        _synthesize_speech_wav(
            "Welcome to today's university lecture on Machine Learning basics. "
            "In this lesson, students learn how supervised algorithms study labeled examples "
            "to predict accurate outcomes on unseen exam data.",
            s1_wav,
        )

        s2_img = str(tmp / "edu_2.png")
        _render_slide_image(
            "Neural Networks & Key Summary",
            [
                "Input Layer -> Hidden Layers -> Output Layer",
                "Training minimizes prediction loss iteratively",
                "Review questions help reinforce core concepts",
            ],
            (240, 253, 249),
            (13, 148, 136),
            s2_img,
        )
        s2_wav = str(tmp / "edu_2.wav")
        _synthesize_speech_wav(
            "Next, let us understand neural networks. Each artificial neuron computes "
            "a weighted sum and applies an activation function. To summarize this chapter, "
            "clean training data and proper validation improve model accuracy significantly.",
            s2_wav,
        )

        _build_video_from_segments(
            [
                (blank_img, 30.0, ""),
                (s1_img, 12.0, s1_wav),
                (s2_img, 13.0, s2_wav),
            ],
            str(edu_mp4),
            tmp,
        )
    outputs["Educational (with 30s Blank Intro)"] = str(edu_mp4)

    # 2. News Clip with 6s blank intro
    news_mp4 = base / "demo_news_report.mp4"
    if not news_mp4.exists():
        blank_img = str(tmp / "blank.png")
        if not Path(blank_img).exists():
            _render_blank_image(blank_img)
        n_img = str(tmp / "news_1.png")
        _render_slide_image(
            "BREAKING NEWS  |  NATIONAL UPDATE",
            [
                "Headline: Renewable Energy Investment Surges 24%",
                "Government announces clean grid policy today",
                "Weather forecast predicts mild temperatures",
            ],
            (248, 250, 252),
            (185, 28, 28),
            n_img,
        )
        n_wav = str(tmp / "news_1.wav")
        _synthesize_speech_wav(
            "Good evening, here are tonight's breaking news headlines. "
            "Government officials announced a new national renewable energy policy today "
            "as global market reports show clean power investments rising sharply. "
            "In our weather update, coastal cities expect clear skies tomorrow.",
            n_wav,
        )
        _build_video_from_segments(
            [
                (blank_img, 6.0, ""),
                (n_img, 14.0, n_wav),
            ],
            str(news_mp4),
            tmp,
        )
    outputs["News Bulletin (with 6s Blank Intro)"] = str(news_mp4)

    return outputs
