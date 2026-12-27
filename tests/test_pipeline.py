"""End-to-end verification tests for all 3 Video Sense AI modules."""

from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.asr_and_vision import extract_multimodal_features
from core.database import VideoDatabase
from core.demo_generator import generate_sample_videos
from core.genre_classifier import classify_video_genre
from core.summarizer import summarize_video
from core.video_editor import edit_video_auto


def run_all_tests() -> None:
    base_dir = Path(__file__).resolve().parents[1]
    sample_dir = base_dir / "sample_videos"

    print("[1/5] Generating realistic sample demo videos (30s blank intro + TTS audio)...")
    samples = generate_sample_videos(str(sample_dir))
    edu_video = samples["Educational (with 30s Blank Intro)"]
    news_video = samples["News Bulletin (with 6s Blank Intro)"]
    assert Path(edu_video).exists(), "Educational demo video not created"
    assert Path(news_video).exists(), "News demo video not created"
    print(f"      Created: {Path(edu_video).name} & {Path(news_video).name}")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)

        # Test Feature 1: Audio-Video Editor on Educational video with 30s blank intro
        print("[2/5] Testing Feature 1: Audio-Video Auto Editor (30s blank intro removal)...")
        edited_edu = str(tmp_path / "edited_edu.mp4")
        edit_res = edit_video_auto(
            input_path=edu_video,
            output_path=edited_edu,
            work_dir=str(tmp_path / "edit_edu"),
            trim_mode="Blank & Silent",
            min_cut_sec=1.5,
        )
        print(
            f"      Original: {edit_res.original_duration:.1f}s -> Edited: {edit_res.edited_duration:.1f}s "
            f"(Removed: {edit_res.removed_duration:.1f}s, {edit_res.reduction_pct:.1f}%)"
        )
        assert Path(edited_edu).exists()
        assert edit_res.removed_duration >= 25.0, f"Expected >=25s blank removed, got {edit_res.removed_duration}"
        assert edit_res.edited_duration < edit_res.original_duration

        # Test Feature 2 & 3 on Educational Video
        print("[3/5] Testing ASR + ViT Keyframes + Feature 2 (Genre) + Feature 3 (Summary) on Educational video...")
        ext_edu = extract_multimodal_features(
            video_path=edited_edu,
            work_dir=str(tmp_path / "ext_edu"),
            whisper_model_size="tiny",
            max_keyframes=4,
        )
        print(f"      Transcript words: {len(ext_edu.transcript_text.split())} | Keyframes: {len(ext_edu.keyframes)}")
        print(f"      Transcript sample: {ext_edu.transcript_text[:140]}...")
        assert len(ext_edu.transcript_text.split()) >= 10, "Transcript too short"
        assert len(ext_edu.keyframes) >= 1, "No keyframes extracted"

        genre_edu = classify_video_genre(ext_edu)
        print(f"      Genre: {genre_edu.predicted_genre} ({genre_edu.confidence:.1f}%) | Scores: {genre_edu.scores}")
        assert genre_edu.predicted_genre == "Educational", f"Expected Educational, got {genre_edu.predicted_genre}"

        sum_edu = summarize_video(ext_edu, predicted_genre=genre_edu.predicted_genre)
        print(f"      Summary ({sum_edu.summary_word_count} words): {sum_edu.executive_summary[:140]}...")
        assert len(sum_edu.executive_summary.split()) >= 8
        assert len(sum_edu.highlights) >= 2
        assert len(sum_edu.timeline_events) >= 1

        # Test News Video classification & editing
        print("[4/5] Testing Pipeline on News video (6s blank intro + News classification)...")
        edited_news = str(tmp_path / "edited_news.mp4")
        edit_news = edit_video_auto(
            input_path=news_video,
            output_path=edited_news,
            work_dir=str(tmp_path / "edit_news"),
            trim_mode="Blank & Silent",
            min_cut_sec=1.5,
        )
        assert edit_news.removed_duration >= 4.0, f"Expected >=4s removed, got {edit_news.removed_duration}"
        ext_news = extract_multimodal_features(
            video_path=edited_news,
            work_dir=str(tmp_path / "ext_news"),
            whisper_model_size="tiny",
            max_keyframes=3,
        )
        genre_news = classify_video_genre(ext_news)
        print(f"      News Genre: {genre_news.predicted_genre} ({genre_news.confidence:.1f}%) | Scores: {genre_news.scores}")
        assert genre_news.predicted_genre == "News", f"Expected News, got {genre_news.predicted_genre}"

        # Test SQLite Database persistence
        print("[5/5] Testing SQLite history persistence...")
        db = VideoDatabase(str(tmp_path / "test.db"))
        row_id = db.save_run(
            {
                "filename": "demo_educational_30s_blank.mp4",
                "original_duration": edit_res.original_duration,
                "edited_duration": edit_res.edited_duration,
                "removed_duration": edit_res.removed_duration,
                "trim_mode": "Blank & Silent",
                "predicted_genre": genre_edu.predicted_genre,
                "genre_confidence": genre_edu.confidence,
                "genre_scores": genre_edu.scores,
                "summary_text": sum_edu.executive_summary,
                "highlights": sum_edu.highlights,
                "transcript_text": ext_edu.transcript_text,
                "edited_video_path": edited_edu,
            }
        )
        runs = db.list_runs()
        assert row_id == 1 and len(runs) == 1
        print("      SQLite DB read/write OK!")

    print("=" * 60)
    print("ALL END-TO-END TESTS PASSED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
