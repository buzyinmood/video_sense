"""Feature 2: Multimodal Video Genre Classifier.

Classifies videos into Educational, News, Entertainment, or Tutorial / Tech
by fusing:
1) Semantic text embeddings (SentenceTransformer MiniLM / TF-IDF fallback) + domain keywords
2) Visual object/scene tags from cached Vision Transformer (ViT)
3) Audio-visual pacing metrics (scene cut rate, speech rate, visual saturation)
"""

from dataclasses import dataclass, field
from functools import lru_cache
import re
from typing import Dict, List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from core.asr_and_vision import MultimodalExtraction


GENRE_PROFILES: Dict[str, Dict[str, object]] = {
    "Educational": {
        "description": (
            "Academic lecture, classroom lesson, university course, science explanation, "
            "mathematics derivation, student study material, concept breakdown, definitions, "
            "machine learning, physics, biology, history, and exam preparation."
        ),
        "keywords": [
            "learn", "learning", "lecture", "lesson", "chapter", "topic", "concept",
            "definition", "example", "formula", "equation", "theorem", "explain",
            "explanation", "understand", "student", "students", "study", "course",
            "neural", "algorithm", "data", "supervised", "unsupervised", "science",
            "history", "diagram", "summary", "question", "quiz", "exam", "research",
            "theory", "principle", "class", "professor", "teacher", "training",
        ],
        "visual_cues": [
            "monitor", "screen", "television", "desktop computer", "laptop", "notebook",
            "book", "bookcase", "library", "blackboard", "whiteboard", "slide", "web site",
            "menu", "crossword", "envelope", "paper", "desk", "oscilloscope",
        ],
    },
    "News": {
        "description": (
            "Breaking news broadcast, journalism report, news anchor desk, headline update, "
            "current affairs, government policy, election, weather forecast, stock market, "
            "economy, press conference, international affairs, and live field reporting."
        ),
        "keywords": [
            "breaking", "news", "report", "reporter", "anchor", "headline", "headlines",
            "today", "update", "government", "minister", "president", "parliament",
            "election", "economy", "market", "inflation", "policy", "official", "officials",
            "statement", "broadcast", "live", "correspondent", "weather", "forecast",
            "police", "court", "city", "national", "global", "crisis", "summit",
        ],
        "visual_cues": [
            "suit", "tie", "microphone", "podium", "television", "studio", "flag",
            "building", "street", "crowd", "megaphone", "newspaper", "map",
        ],
    },
    "Entertainment": {
        "description": (
            "Comedy show, movie trailer, music concert, gaming stream, daily vlog, "
            "celebrity interview, sports highlights, dance performance, drama, reaction video, "
            "fun challenge, festival, and storytelling for leisure."
        ),
        "keywords": [
            "funny", "comedy", "laugh", "music", "song", "concert", "movie", "film",
            "trailer", "game", "gaming", "vlog", "subscribe", "awesome", "amazing",
            "party", "dance", "celebrity", "actor", "actress", "match", "goal", "win",
            "episode", "season", "fun", "enjoy", "crazy", "challenge", "prank", "magic",
        ],
        "visual_cues": [
            "stage", "spotlight", "theater", "cinema", "guitar", "drum", "microphone",
            "jersey", "ball", "stadium", "sunglasses", "costume", "party", "neon",
            "acoustic guitar", "electric guitar", "grand piano", "concert",
        ],
    },
    "Tutorial / Tech": {
        "description": (
            "Step-by-step software tutorial, coding walkthrough, installation guide, "
            "DIY how-to demonstration, product review, Python programming, UI demo, "
            "configuring settings, and practical hands-on engineering guide."
        ),
        "keywords": [
            "step", "install", "setup", "click", "open", "create", "build", "code",
            "python", "script", "terminal", "command", "button", "settings", "file",
            "folder", "download", "configure", "demo", "tutorial", "how to", "walkthrough",
            "interface", "dashboard", "run", "output", "error", "fix", "feature",
        ],
        "visual_cues": [
            "web site", "monitor", "desktop computer", "laptop", "keyboard", "mouse",
            "ipod", "cellular telephone", "screen", "menu", "joystick",
        ],
    },
}


@dataclass
class GenreResult:
    predicted_genre: str
    confidence: float
    scores: Dict[str, float] = field(default_factory=dict)
    matched_keywords: List[str] = field(default_factory=list)
    visual_tags: List[str] = field(default_factory=list)
    explanation: str = ""


@lru_cache(maxsize=1)
def _load_sentence_embedder():
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
    except Exception:
        return SentenceTransformer("all-MiniLM-L6-v2")


def _compute_text_semantic_scores(transcript: str) -> Tuple[Dict[str, float], Dict[str, List[str]]]:
    genres = list(GENRE_PROFILES.keys())
    clean_text = transcript.strip()
    if not clean_text:
        return {g: 0.25 for g in genres}, {g: [] for g in genres}

    lower_text = clean_text.lower()
    words = re.findall(r"[a-z0-9]+", lower_text)
    total_words = max(1, len(words))

    # Keyword density score
    kw_scores: Dict[str, float] = {}
    matched_map: Dict[str, List[str]] = {}
    for g in genres:
        hits = []
        hit_count = 0
        for kw in GENRE_PROFILES[g]["keywords"]:
            occurrences = len(re.findall(rf"\b{re.escape(kw)}\b", lower_text))
            if occurrences > 0:
                hits.append(kw)
                hit_count += occurrences
        matched_map[g] = hits[:8]
        kw_scores[g] = min(1.0, (hit_count / total_words) * 12.0 + (len(hits) * 0.08))

    # Semantic similarity score (MiniLM embeddings, fallback to TF-IDF)
    proto_texts = [str(GENRE_PROFILES[g]["description"]) for g in genres]
    try:
        embedder = _load_sentence_embedder()
        # Use up to first ~350 words for clean embedding signal
        snippet = " ".join(clean_text.split()[:350])
        embs = embedder.encode([snippet] + proto_texts, normalize_embeddings=True)
        sims = np.dot(embs[1:], embs[0])
    except Exception:
        vec = TfidfVectorizer(stop_words="english")
        mat = vec.fit_transform([clean_text] + proto_texts)
        sims = cosine_similarity(mat[0:1], mat[1:])[0]

    sem_scores = {g: float(max(0.0, sims[i])) for i, g in enumerate(genres)}

    # Combine semantic + keyword density
    combined = {}
    for g in genres:
        combined[g] = 0.55 * sem_scores[g] + 0.45 * kw_scores[g]
    return combined, matched_map


def _compute_visual_scores(extraction: MultimodalExtraction) -> Dict[str, float]:
    genres = list(GENRE_PROFILES.keys())
    all_tags = []
    for kf in extraction.keyframes:
        all_tags.extend([lbl.lower() for lbl in kf.top_labels])

    scores = {g: 0.1 for g in genres}
    if all_tags:
        for g in genres:
            cues = GENRE_PROFILES[g]["visual_cues"]
            matches = 0
            for tag in all_tags:
                if any(cue in tag or tag in cue for cue in cues):
                    matches += 1
            scores[g] += min(0.9, matches / max(2.0, len(all_tags) * 0.45))

    # Pacing & color saturation heuristics
    if extraction.scene_cuts_per_min >= 8.0 or extraction.avg_saturation >= 115.0:
        scores["Entertainment"] += 0.25
    if extraction.words_per_min >= 90.0 and extraction.scene_cuts_per_min < 8.0:
        scores["Educational"] += 0.15
        scores["News"] += 0.12
    if extraction.avg_motion < 4.5 and extraction.words_per_min >= 60.0:
        scores["Educational"] += 0.15
        scores["Tutorial / Tech"] += 0.12

    return scores


def classify_video_genre(extraction: MultimodalExtraction) -> GenreResult:
    """Fuse text semantics, ViT visual cues, and pacing into calibrated genre probabilities."""
    genres = list(GENRE_PROFILES.keys())
    has_text = len(extraction.transcript_text.split()) >= 5

    text_scores, matched_map = _compute_text_semantic_scores(extraction.transcript_text)
    vis_scores = _compute_visual_scores(extraction)

    raw_logits = {}
    for g in genres:
        if has_text:
            raw_logits[g] = 0.68 * text_scores[g] + 0.32 * vis_scores[g]
        else:
            raw_logits[g] = 0.15 * text_scores[g] + 0.85 * vis_scores[g]

    # Temperature-scaled softmax for readable confidence percentages
    vals = np.array([raw_logits[g] for g in genres], dtype=np.float64)
    temp = 0.22
    exp_vals = np.exp((vals - np.max(vals)) / temp)
    probs = exp_vals / np.sum(exp_vals)

    prob_dict = {g: round(float(probs[i] * 100.0), 1) for i, g in enumerate(genres)}
    best_idx = int(np.argmax(probs))
    best_genre = genres[best_idx]
    best_conf = prob_dict[best_genre]

    matched_kws = matched_map.get(best_genre, [])
    vis_tags = extraction.visual_tags_summary[:5]

    reasons = []
    if has_text:
        if matched_kws:
            reasons.append(f"speech contains domain terms ({', '.join(matched_kws[:4])})")
        else:
            reasons.append("speech semantics align closest with this category")
    else:
        reasons.append("video has minimal speech, so visual scenes were weighted higher")

    if vis_tags:
        reasons.append(f"visual keyframes show {', '.join(vis_tags[:3])}")

    explanation = f"Classified as {best_genre} ({best_conf:.1f}%) because " + " and ".join(reasons) + "."

    return GenreResult(
        predicted_genre=best_genre,
        confidence=best_conf,
        scores=prob_dict,
        matched_keywords=matched_kws,
        visual_tags=vis_tags,
        explanation=explanation,
    )
