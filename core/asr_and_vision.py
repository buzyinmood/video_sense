"""Shared Multimodal Extraction: Speech-to-Text (Faster-Whisper) and Visual Keyframes (OpenCV + ViT)."""

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
import subprocess
from typing import Any, Dict, List, Optional, Tuple

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image
import soundfile as sf
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str


@dataclass
class KeyframeInfo:
    index: int
    timestamp: float
    timestamp_str: str
    image_path: str
    top_labels: List[str]
    top_scores: List[float]
    brightness: float
    saturation: float


@dataclass
class MultimodalExtraction:
    duration: float
    has_audio: bool
    language: str
    transcript_text: str
    segments: List[TranscriptSegment] = field(default_factory=list)
    keyframes: List[KeyframeInfo] = field(default_factory=list)
    visual_tags_summary: List[str] = field(default_factory=list)
    scene_cuts_per_min: float = 0.0
    words_per_min: float = 0.0
    avg_motion: float = 0.0
    avg_saturation: float = 0.0


def _fmt_mmss(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


@lru_cache(maxsize=2)
def _load_whisper_model(model_size: str = "tiny"):
    from faster_whisper import WhisperModel

    return WhisperModel(model_size, device="cpu", compute_type="int8")


@lru_cache(maxsize=1)
def _load_vit_classifier():
    model_id = "google/vit-base-patch16-224"
    try:
        processor = AutoImageProcessor.from_pretrained(model_id, local_files_only=True)
        model = AutoModelForImageClassification.from_pretrained(model_id, local_files_only=True)
    except Exception:
        processor = AutoImageProcessor.from_pretrained(model_id)
        model = AutoModelForImageClassification.from_pretrained(model_id)
    model.eval()
    return processor, model


def _extract_wav_for_asr(video_path: str, wav_path: str) -> bool:
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        video_path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "wav",
        wav_path,
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return proc.returncode == 0 and Path(wav_path).exists() and Path(wav_path).stat().st_size > 1000


def transcribe_video(
    video_path: str,
    work_dir: str,
    model_size: str = "tiny",
) -> Tuple[str, List[TranscriptSegment], str, bool]:
    """Run local Faster-Whisper ASR on the video's audio track."""
    wav_path = str(Path(work_dir) / "asr_audio.wav")
    has_audio = _extract_wav_for_asr(video_path, wav_path)
    if not has_audio:
        return "", [], "none", False

    # Load 16 kHz mono float32 array directly to avoid PyAV decode_audio version quirks
    audio_array, _ = sf.read(wav_path, dtype="float32")
    if audio_array.ndim > 1:
        audio_array = audio_array.mean(axis=1)
    if len(audio_array) < 800:
        return "", [], "none", False

    model = _load_whisper_model(model_size)
    try:
        segments_iter, info = model.transcribe(audio_array, beam_size=1, vad_filter=True)
        segments_raw = list(segments_iter)
    except Exception:
        segments_iter, info = model.transcribe(audio_array, beam_size=1, vad_filter=False)
        segments_raw = list(segments_iter)

    segments: List[TranscriptSegment] = []
    texts: List[str] = []
    for seg in segments_raw:
        clean = (seg.text or "").strip()
        if clean:
            segments.append(
                TranscriptSegment(
                    start=round(float(seg.start), 2),
                    end=round(float(seg.end), 2),
                    text=clean,
                )
            )
            texts.append(clean)

    lang = getattr(info, "language", "en") or "en"
    return " ".join(texts), segments, lang, True


def _classify_keyframe_vit(bgr_frame: np.ndarray, top_k: int = 3) -> Tuple[List[str], List[float]]:
    """Run cached Vision Transformer (ViT) to identify objects/scenes in a keyframe."""
    processor, model = _load_vit_classifier()
    rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    inputs = processor(images=pil_img, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0]
    top_probs, top_idxs = torch.topk(probs, k=top_k)
    labels = [str(model.config.id2label[int(i)]).split(",")[0].strip() for i in top_idxs]
    scores = [round(float(p), 3) for p in top_probs]
    return labels, scores


def extract_keyframes_and_visuals(
    video_path: str,
    work_dir: str,
    max_keyframes: int = 8,
) -> Tuple[List[KeyframeInfo], float, float, float, float]:
    """Detect scene changes via OpenCV histograms, extract thumbnails, and tag with ViT."""
    kf_dir = Path(work_dir) / "keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)
    for old_f in kf_dir.glob("*.jpg"):
        old_f.unlink()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return [], 0.0, 0.0, 0.0, 0.0

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = (total_frames / fps) if (total_frames > 0 and fps > 0) else 0.0

    sample_interval_sec = max(1.0, duration / 120.0) if duration > 120.0 else 1.0
    step_frames = max(1, int(round(fps * sample_interval_sec)))

    candidates: List[Dict[str, Any]] = []
    prev_hist = None
    prev_gray = None
    scene_cuts = 0
    motions: List[float] = []
    saturations: List[float] = []

    frame_idx = 0
    while frame_idx < max(1, total_frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            break

        ts = frame_idx / fps
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small_gray = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)

        brightness = float(np.mean(small_gray))
        std_val = float(np.std(small_gray))
        sat = float(np.mean(hsv[:, :, 1]))
        saturations.append(sat)

        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)

        is_cut = False
        corr = 1.0
        if prev_hist is not None:
            corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
            if corr < 0.80:
                is_cut = True
                scene_cuts += 1

        motion = 0.0
        if prev_gray is not None:
            motion = float(np.mean(np.abs(small_gray.astype(np.float32) - prev_gray.astype(np.float32))))
            motions.append(motion)

        if brightness >= 18.0 and std_val >= 6.0:
            candidates.append(
                {
                    "ts": ts,
                    "frame": frame,
                    "is_cut": is_cut,
                    "score": (1.0 - corr) + (0.01 * std_val),
                    "brightness": brightness,
                    "saturation": sat,
                }
            )

        prev_hist = hist
        prev_gray = small_gray
        frame_idx += step_frames

    cap.release()

    if not candidates:
        return [], duration, 0.0, float(np.mean(motions) if motions else 0.0), float(np.mean(saturations) if saturations else 0.0)

    # Select well-spaced representative keyframes prioritizing scene cuts
    selected: List[Dict[str, Any]] = []
    min_gap = max(2.0, duration / max(1, max_keyframes + 1))

    # First pick strongest scene cuts respecting spacing
    cuts_sorted = sorted([c for c in candidates if c["is_cut"]], key=lambda x: x["score"], reverse=True)
    for c in cuts_sorted:
        if len(selected) >= max_keyframes:
            break
        if all(abs(c["ts"] - s["ts"]) >= min_gap * 0.7 for s in selected):
            selected.append(c)

    # Fill remaining slots evenly across timeline
    if len(selected) < max_keyframes:
        target_slots = np.linspace(0, len(candidates) - 1, num=min(max_keyframes, len(candidates)), dtype=int)
        for idx in target_slots:
            if len(selected) >= max_keyframes:
                break
            c = candidates[int(idx)]
            if all(abs(c["ts"] - s["ts"]) >= min_gap * 0.55 for s in selected):
                selected.append(c)

    selected.sort(key=lambda x: x["ts"])

    keyframes: List[KeyframeInfo] = []
    for i, item in enumerate(selected):
        out_img = str(kf_dir / f"kf_{i+1:02d}.jpg")
        cv2.imwrite(out_img, item["frame"])
        try:
            labels, scores = _classify_keyframe_vit(item["frame"], top_k=3)
        except Exception:
            labels, scores = ["video frame"], [1.0]

        keyframes.append(
            KeyframeInfo(
                index=i + 1,
                timestamp=round(float(item["ts"]), 2),
                timestamp_str=_fmt_mmss(item["ts"]),
                image_path=out_img,
                top_labels=labels,
                top_scores=scores,
                brightness=round(item["brightness"], 1),
                saturation=round(item["saturation"], 1),
            )
        )

    cuts_per_min = (scene_cuts / max(duration / 60.0, 0.1)) if duration > 0 else 0.0
    avg_motion = float(np.mean(motions)) if motions else 0.0
    avg_sat = float(np.mean(saturations)) if saturations else 0.0
    return keyframes, duration, round(cuts_per_min, 2), round(avg_motion, 2), round(avg_sat, 2)


def extract_multimodal_features(
    video_path: str,
    work_dir: str,
    whisper_model_size: str = "tiny",
    max_keyframes: int = 8,
) -> MultimodalExtraction:
    """Run both ASR transcription and visual keyframe extraction + ViT tagging."""
    Path(work_dir).mkdir(parents=True, exist_ok=True)
    transcript_text, segments, lang, has_audio = transcribe_video(
        video_path, work_dir, model_size=whisper_model_size
    )
    keyframes, duration, cuts_per_min, avg_motion, avg_sat = extract_keyframes_and_visuals(
        video_path, work_dir, max_keyframes=max_keyframes
    )

    word_count = len(transcript_text.split())
    words_per_min = (word_count / max(duration / 60.0, 0.1)) if duration > 0 else 0.0

    # Aggregate most frequent visual tags across keyframes
    tag_counts: Dict[str, int] = {}
    for kf in keyframes:
        for lbl in kf.top_labels[:2]:
            tag_counts[lbl] = tag_counts.get(lbl, 0) + 1
    visual_tags_summary = [
        k for k, _ in sorted(tag_counts.items(), key=lambda x: x[1], reverse=True)[:8]
    ]

    return MultimodalExtraction(
        duration=round(duration, 2),
        has_audio=has_audio,
        language=lang,
        transcript_text=transcript_text,
        segments=segments,
        keyframes=keyframes,
        visual_tags_summary=visual_tags_summary,
        scene_cuts_per_min=cuts_per_min,
        words_per_min=round(words_per_min, 1),
        avg_motion=avg_motion,
        avg_saturation=avg_sat,
    )
