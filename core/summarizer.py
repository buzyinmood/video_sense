"""Feature 3: Smart Video Summarization.

Combines Whisper ASR transcript segments and OpenCV + ViT scene keyframes to
produce:
1) A concise Executive Summary paragraph (using SentenceTransformer MMR / TextRank)
2) Key Takeaways (bullet points)
3) A chronological Scene-by-Scene Timeline pairing keyframe thumbnails with timestamps
"""

from dataclasses import dataclass, field
from functools import lru_cache
import re
from typing import Dict, List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from core.asr_and_vision import KeyframeInfo, MultimodalExtraction, TranscriptSegment


@dataclass
class TimelineEvent:
    timestamp: float
    timestamp_str: str
    image_path: str
    visual_description: str
    spoken_summary: str


@dataclass
class SummaryResult:
    executive_summary: str
    highlights: List[str] = field(default_factory=list)
    timeline_events: List[TimelineEvent] = field(default_factory=list)
    original_word_count: int = 0
    summary_word_count: int = 0
    compression_pct: float = 0.0


@lru_cache(maxsize=1)
def _get_embedder():
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
    except Exception:
        return SentenceTransformer("all-MiniLM-L6-v2")


def _split_sentences(segments: List[TranscriptSegment], full_text: str) -> List[str]:
    # Prefer clean sentence boundaries across full transcript while keeping sensible chunks
    raw = re.split(r"(?<=[.!?])\s+", full_text.strip())
    sentences = [s.strip() for s in raw if len(s.strip().split()) >= 4]
    if len(sentences) >= 2:
        return sentences
    # Fallback to Whisper segments if punctuation is sparse
    seg_sentences = [s.text.strip() for s in segments if len(s.text.strip().split()) >= 3]
    return seg_sentences if seg_sentences else ([full_text.strip()] if full_text.strip() else [])


def _rank_sentences_mmr(sentences: List[str], top_k: int = 5) -> List[int]:
    """Select central yet diverse sentences using embeddings + Maximal Marginal Relevance."""
    n = len(sentences)
    if n <= top_k:
        return list(range(n))

    try:
        embedder = _get_embedder()
        embs = embedder.encode(sentences, normalize_embeddings=True)
        sim_matrix = np.dot(embs, embs.T)
    except Exception:
        vec = TfidfVectorizer(stop_words="english")
        mat = vec.fit_transform(sentences)
        sim_matrix = cosine_similarity(mat)

    # Centrality = average similarity to all sentences (with slight boost to early context)
    centrality = sim_matrix.mean(axis=1)
    centrality[0] *= 1.08

    selected: List[int] = []
    remaining = list(range(n))
    lam = 0.72

    while remaining and len(selected) < top_k:
        if not selected:
            best_idx = max(remaining, key=lambda idx: float(centrality[idx]))
        else:
            def mmr_score(idx: int) -> float:
                redundancy = max(float(sim_matrix[idx, s]) for s in selected)
                return lam * float(centrality[idx]) - (1.0 - lam) * redundancy

            best_idx = max(remaining, key=mmr_score)
        selected.append(best_idx)
        remaining.remove(best_idx)

    # Return in chronological order so summary flows naturally
    selected.sort()
    return selected


def _build_timeline_events(
    extraction: MultimodalExtraction,
) -> List[TimelineEvent]:
    """Pair each visual keyframe with ViT scene tags and the speech around that timestamp."""
    keyframes: List[KeyframeInfo] = extraction.keyframes
    segments: List[TranscriptSegment] = extraction.segments
    events: List[TimelineEvent] = []

    if not keyframes:
        for seg in segments[:8]:
            mins = int(seg.start // 60)
            secs = int(seg.start % 60)
            events.append(
                TimelineEvent(
                    timestamp=seg.start,
                    timestamp_str=f"{mins:02d}:{secs:02d}",
                    image_path="",
                    visual_description="Audio segment",
                    spoken_summary=seg.text,
                )
            )
        return events

    for idx, kf in enumerate(keyframes):
        start_bound = 0.0 if idx == 0 else (keyframes[idx - 1].timestamp + kf.timestamp) / 2.0
        end_bound = (
            extraction.duration + 1.0
            if idx == len(keyframes) - 1
            else (kf.timestamp + keyframes[idx + 1].timestamp) / 2.0
        )

        spoken_parts = [
            seg.text
            for seg in segments
            if (seg.end >= start_bound and seg.start <= end_bound)
        ]
        spoken_text = " ".join(spoken_parts).strip()
        if len(spoken_text.split()) > 36:
            spoken_text = " ".join(spoken_text.split()[:36]) + "..."
        if not spoken_text:
            spoken_text = "Visual scene without spoken dialogue."

        vis_desc = ", ".join(kf.top_labels[:3]) if kf.top_labels else "Video scene"
        events.append(
            TimelineEvent(
                timestamp=kf.timestamp,
                timestamp_str=kf.timestamp_str,
                image_path=kf.image_path,
                visual_description=f"Detected scene: {vis_desc}",
                spoken_summary=spoken_text,
            )
        )
    return events


def summarize_video(
    extraction: MultimodalExtraction,
    predicted_genre: str = "",
    num_highlights: int = 5,
) -> SummaryResult:
    """Create a structured executive summary, key takeaways, and scene timeline."""
    full_text = extraction.transcript_text.strip()
    orig_words = len(full_text.split())
    timeline_events = _build_timeline_events(extraction)

    if orig_words < 6:
        # Silent or music-only video fallback using visual scene descriptions
        vis_list = extraction.visual_tags_summary[:4]
        vis_str = ", ".join(vis_list) if vis_list else "general video frames"
        exec_sum = (
            f"This video ({extraction.duration:.1f}s) contains minimal or no spoken narration. "
            f"Visual analysis extracted {len(extraction.keyframes)} key scenes featuring {vis_str}."
        )
        if predicted_genre:
            exec_sum = f"[{predicted_genre}] " + exec_sum
        highlights = [
            f"[{ev.timestamp_str}] {ev.visual_description}" for ev in timeline_events[:num_highlights]
        ]
        return SummaryResult(
            executive_summary=exec_sum,
            highlights=highlights,
            timeline_events=timeline_events,
            original_word_count=orig_words,
            summary_word_count=len(exec_sum.split()),
            compression_pct=0.0,
        )

    sentences = _split_sentences(extraction.segments, full_text)
    exec_idxs = _rank_sentences_mmr(sentences, top_k=min(4, max(2, len(sentences))))
    exec_sentences = [sentences[i] for i in exec_idxs]
    exec_sum = " ".join(exec_sentences)

    hi_idxs = _rank_sentences_mmr(sentences, top_k=min(num_highlights, len(sentences)))
    highlights = [sentences[i] for i in hi_idxs]

    sum_words = len(exec_sum.split())
    comp_pct = max(0.0, (1.0 - (sum_words / max(1, orig_words))) * 100.0)

    return SummaryResult(
        executive_summary=exec_sum,
        highlights=highlights,
        timeline_events=timeline_events,
        original_word_count=orig_words,
        summary_word_count=sum_words,
        compression_pct=round(comp_pct, 1),
    )
