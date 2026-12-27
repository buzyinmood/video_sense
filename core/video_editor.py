"""Feature 1: Audio-Video Auto Editor.

Detects blank/black/uniform frames (via OpenCV) and silent audio segments
(via FFmpeg + RMS dBFS analysis), removes dead sections such as a 30-second
blank intro, and writes a clean trimmed MP4 with synchronized audio.
"""

from dataclasses import dataclass, field
from pathlib import Path
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Tuple

import av
import cv2
import imageio_ffmpeg
import numpy as np
import soundfile as sf


@dataclass
class CutSegment:
    start: float
    end: float
    reason: str

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class EditResult:
    input_path: str
    output_path: str
    original_duration: float
    edited_duration: float
    removed_duration: float
    reduction_pct: float
    has_audio: bool
    trim_mode: str
    status_message: str
    removed_segments: List[Dict[str, Any]] = field(default_factory=list)
    kept_segments: List[Tuple[float, float]] = field(default_factory=list)
    timeline: Dict[str, List[float]] = field(default_factory=dict)


def format_timestamp(seconds: float) -> str:
    """Format seconds into MM:SS.s for clear display."""
    seconds = max(0.0, float(seconds))
    mins = int(seconds // 60)
    secs = seconds - (mins * 60)
    return f"{mins:02d}:{secs:04.1f}"


def probe_video_info(video_path: str) -> Dict[str, Any]:
    """Read duration, fps, resolution, and audio presence via PyAV and OpenCV."""
    has_audio = False
    duration = 0.0
    width, height, fps = 0, 0, 25.0

    with av.open(video_path) as container:
        has_audio = len(container.streams.audio) > 0
        if container.duration is not None:
            duration = float(container.duration / av.time_base)
        if container.streams.video:
            vs = container.streams.video[0]
            width = int(vs.width or 0)
            height = int(vs.height or 0)
            if vs.average_rate:
                fps = float(vs.average_rate)

    if duration <= 0 or width == 0:
        cap = cv2.VideoCapture(video_path)
        if cap.isOpened():
            fc = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            cfps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            fps = float(cfps)
            if duration <= 0 and fc > 0:
                duration = float(fc / fps)
            if width == 0:
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

    return {
        "duration": max(0.0, duration),
        "fps": max(1.0, fps),
        "width": width,
        "height": height,
        "has_audio": has_audio,
    }


def _extract_audio_rms_bins(
    video_path: str,
    temp_wav_path: str,
    duration: float,
    bin_sec: float,
) -> Tuple[np.ndarray, bool]:
    """Extract 16 kHz mono WAV via FFmpeg and compute RMS dBFS per time bin."""
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    num_bins = max(1, int(np.ceil(duration / bin_sec)))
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
        temp_wav_path,
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0 or not Path(temp_wav_path).exists():
        return np.full(num_bins, -90.0, dtype=np.float32), False

    samples, sr = sf.read(temp_wav_path, dtype="float32")
    if samples.ndim > 1:
        samples = samples.mean(axis=1)

    win_len = max(1, int(sr * bin_sec))
    db_bins = np.full(num_bins, -90.0, dtype=np.float32)
    for idx in range(num_bins):
        s_idx = idx * win_len
        e_idx = min(len(samples), s_idx + win_len)
        if s_idx >= len(samples):
            break
        chunk = samples[s_idx:e_idx]
        rms = float(np.sqrt(np.mean(np.square(chunk)) + 1e-12))
        db_bins[idx] = float(20.0 * np.log10(max(rms, 1e-5)))

    return db_bins, True


def _analyze_visual_bins(
    video_path: str,
    duration: float,
    bin_sec: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample frames on a uniform time grid and measure luminance, std, and motion."""
    num_bins = max(1, int(np.ceil(duration / bin_sec)))
    mean_luma = np.zeros(num_bins, dtype=np.float32)
    std_luma = np.zeros(num_bins, dtype=np.float32)
    motion_diff = np.zeros(num_bins, dtype=np.float32)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step_frames = max(1, int(round(fps * bin_sec)))
    prev_small: Optional[np.ndarray] = None

    frame_idx = 0
    bin_idx = 0
    while bin_idx < num_bins:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            if bin_idx > 0:
                mean_luma[bin_idx:] = mean_luma[bin_idx - 1]
                std_luma[bin_idx:] = std_luma[bin_idx - 1]
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)

        mean_luma[bin_idx] = float(np.mean(small))
        std_luma[bin_idx] = float(np.std(small))
        if prev_small is not None:
            diff = np.abs(small.astype(np.float32) - prev_small.astype(np.float32))
            motion_diff[bin_idx] = float(np.mean(diff))
        else:
            motion_diff[bin_idx] = 0.0

        prev_small = small
        bin_idx += 1
        frame_idx += step_frames

    cap.release()
    return mean_luma, std_luma, motion_diff


def _group_boolean_intervals(
    mask: np.ndarray,
    reasons: List[str],
    bin_sec: float,
    total_duration: float,
    min_cut_sec: float,
    padding_sec: float,
) -> List[CutSegment]:
    """Convert per-bin boolean mask into smoothed cut intervals."""
    raw_cuts: List[CutSegment] = []
    n = len(mask)
    i = 0
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j < n and mask[j]:
            j += 1
        raw_start = i * bin_sec
        raw_end = min(total_duration, j * bin_sec)

        # Keep small padding around non-cut content so speech isn't clipped
        adj_start = raw_start if i == 0 else raw_start + padding_sec
        adj_end = raw_end if j == n else raw_end - padding_sec

        if (adj_end - adj_start) >= min_cut_sec:
            seg_reasons = sorted({r for r in reasons[i:j] if r})
            raw_cuts.append(
                CutSegment(
                    start=round(adj_start, 2),
                    end=round(adj_end, 2),
                    reason=" + ".join(seg_reasons) if seg_reasons else "Dead Space",
                )
            )
        i = j

    # Merge touching/overlapping cuts
    merged: List[CutSegment] = []
    for seg in raw_cuts:
        if merged and seg.start <= merged[-1].end + 0.15:
            prev = merged[-1]
            combined_reasons = " + ".join(
                sorted(set(prev.reason.split(" + ") + seg.reason.split(" + ")))
            )
            merged[-1] = CutSegment(prev.start, max(prev.end, seg.end), combined_reasons)
        else:
            merged.append(seg)
    return merged


def _invert_cuts_to_keeps(
    cuts: List[CutSegment],
    total_duration: float,
    min_keep_sec: float = 0.25,
) -> List[Tuple[float, float]]:
    """Compute kept [start, end] intervals by subtracting cut segments."""
    keeps: List[Tuple[float, float]] = []
    cursor = 0.0
    for cut in cuts:
        if cut.start - cursor >= min_keep_sec:
            keeps.append((round(cursor, 3), round(cut.start, 3)))
        cursor = max(cursor, cut.end)
    if total_duration - cursor >= min_keep_sec:
        keeps.append((round(cursor, 3), round(total_duration, 3)))
    return keeps


def _render_concat_video(
    input_path: str,
    output_path: str,
    keep_segments: List[Tuple[float, float]],
    has_audio: bool,
) -> None:
    """Use bundled FFmpeg filter_complex trim/atrim + concat for frame-accurate output."""
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    filter_parts: List[str] = []
    concat_inputs: List[str] = []

    for idx, (start_t, end_t) in enumerate(keep_segments):
        filter_parts.append(
            f"[0:v]trim=start={start_t:.3f}:end={end_t:.3f},setpts=PTS-STARTPTS[v{idx}]"
        )
        if has_audio:
            filter_parts.append(
                f"[0:a]atrim=start={start_t:.3f}:end={end_t:.3f},asetpts=PTS-STARTPTS[a{idx}]"
            )
            concat_inputs.append(f"[v{idx}][a{idx}]")
        else:
            concat_inputs.append(f"[v{idx}]")

    if has_audio:
        filter_parts.append(
            f"{''.join(concat_inputs)}concat=n={len(keep_segments)}:v=1:a=1[outv][outa]"
        )
        map_args = ["-map", "[outv]", "-map", "[outa]"]
        audio_args = ["-c:a", "aac", "-b:a", "128k"]
    else:
        filter_parts.append(
            f"{''.join(concat_inputs)}concat=n={len(keep_segments)}:v=1:a=0[outv]"
        )
        map_args = ["-map", "[outv]"]
        audio_args = ["-an"]

    filter_complex = ";".join(filter_parts)
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        input_path,
        "-filter_complex",
        filter_complex,
        *map_args,
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        *audio_args,
        "-movflags",
        "+faststart",
        output_path,
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg trimming failed:\n{proc.stderr[-1000:]}")


def edit_video_auto(
    input_path: str,
    output_path: str,
    work_dir: str,
    trim_mode: str = "Blank & Silent",
    blank_luma_thresh: float = 20.0,
    uniform_std_thresh: float = 6.0,
    silence_db_thresh: float = -38.0,
    min_cut_sec: float = 1.5,
    padding_sec: float = 0.2,
    remove_static: bool = False,
    static_diff_thresh: float = 0.8,
    bin_sec: float = 0.25,
) -> EditResult:
    """Analyze a video for blank/static frames and silence, then export trimmed MP4."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(work_dir).mkdir(parents=True, exist_ok=True)

    info = probe_video_info(input_path)
    duration = info["duration"]
    has_audio = info["has_audio"]

    if duration <= 0.1:
        shutil.copyfile(input_path, output_path)
        return EditResult(
            input_path=input_path,
            output_path=output_path,
            original_duration=duration,
            edited_duration=duration,
            removed_duration=0.0,
            reduction_pct=0.0,
            has_audio=has_audio,
            trim_mode=trim_mode,
            status_message="Video is too short to trim; kept original.",
        )

    mean_luma, std_luma, motion_diff = _analyze_visual_bins(input_path, duration, bin_sec)
    num_bins = len(mean_luma)

    temp_wav = str(Path(work_dir) / "editor_probe_audio.wav")
    if has_audio:
        audio_db, audio_ok = _extract_audio_rms_bins(input_path, temp_wav, duration, bin_sec)
        has_audio = audio_ok
    else:
        audio_db = np.full(num_bins, -90.0, dtype=np.float32)

    is_dark = mean_luma < blank_luma_thresh
    is_uniform = std_luma < uniform_std_thresh
    is_static = (motion_diff < static_diff_thresh) if remove_static else np.zeros(num_bins, dtype=bool)
    is_visual_dead = is_dark | is_uniform | is_static
    is_silent = audio_db < silence_db_thresh if has_audio else np.ones(num_bins, dtype=bool)

    cut_mask = np.zeros(num_bins, dtype=bool)
    reasons: List[str] = [""] * num_bins

    for idx in range(num_bins):
        vis_flag = bool(is_visual_dead[idx])
        sil_flag = bool(is_silent[idx])

        if trim_mode == "Blank Screens Only":
            cut_mask[idx] = vis_flag
        elif trim_mode == "Silent Parts Only":
            cut_mask[idx] = sil_flag if has_audio else vis_flag
        else:
            # "Blank & Silent" (safe default)
            cut_mask[idx] = vis_flag and sil_flag

        if cut_mask[idx]:
            parts = []
            if is_dark[idx]:
                parts.append("Black/Blank Frame")
            elif is_uniform[idx]:
                parts.append("Uniform Empty Screen")
            elif is_static[idx]:
                parts.append("Static Frame")
            if has_audio and sil_flag:
                parts.append("Silent Audio")
            reasons[idx] = " + ".join(parts) if parts else "Dead Space"

    cuts = _group_boolean_intervals(
        cut_mask, reasons, bin_sec, duration, min_cut_sec, padding_sec
    )
    keeps = _invert_cuts_to_keeps(cuts, duration)

    time_axis = [round(i * bin_sec, 2) for i in range(num_bins)]
    timeline = {
        "time": time_axis,
        "brightness": [round(float(x), 2) for x in mean_luma],
        "audio_db": [round(float(x), 2) for x in audio_db],
        "cut_flag": [1 if bool(x) else 0 for x in cut_mask],
    }

    if not cuts:
        shutil.copyfile(input_path, output_path)
        return EditResult(
            input_path=input_path,
            output_path=output_path,
            original_duration=round(duration, 2),
            edited_duration=round(duration, 2),
            removed_duration=0.0,
            reduction_pct=0.0,
            has_audio=has_audio,
            trim_mode=trim_mode,
            status_message="No blank or silent segments exceeded the threshold; kept original video.",
            removed_segments=[],
            kept_segments=[(0.0, round(duration, 2))],
            timeline=timeline,
        )

    if not keeps:
        shutil.copyfile(input_path, output_path)
        return EditResult(
            input_path=input_path,
            output_path=output_path,
            original_duration=round(duration, 2),
            edited_duration=round(duration, 2),
            removed_duration=0.0,
            reduction_pct=0.0,
            has_audio=has_audio,
            trim_mode=trim_mode,
            status_message="Entire video matched cut threshold; kept original to avoid empty output.",
            removed_segments=[],
            kept_segments=[(0.0, round(duration, 2))],
            timeline=timeline,
        )

    _render_concat_video(input_path, output_path, keeps, has_audio)
    new_info = probe_video_info(output_path)
    edited_dur = new_info["duration"] if new_info["duration"] > 0 else sum(e - s for s, e in keeps)
    removed_dur = max(0.0, duration - edited_dur)
    red_pct = (removed_dur / duration * 100.0) if duration > 0 else 0.0

    removed_dicts = [
        {
            "start": c.start,
            "end": c.end,
            "start_str": format_timestamp(c.start),
            "end_str": format_timestamp(c.end),
            "duration": round(c.duration, 2),
            "reason": c.reason,
        }
        for c in cuts
    ]

    return EditResult(
        input_path=input_path,
        output_path=output_path,
        original_duration=round(duration, 2),
        edited_duration=round(edited_dur, 2),
        removed_duration=round(removed_dur, 2),
        reduction_pct=round(red_pct, 1),
        has_audio=has_audio,
        trim_mode=trim_mode,
        status_message=f"Removed {len(cuts)} dead segment(s), saving {removed_dur:.1f}s ({red_pct:.1f}%).",
        removed_segments=removed_dicts,
        kept_segments=keeps,
        timeline=timeline,
    )
