"""Video Sense AI — Streamlit Web Application.

Implements the 3 core modules:
1. Audio-Video Auto Editor (blank/static frame + silent audio trimming)
2. Multimodal Video Genre Classifier (Educational, News, Entertainment, Tutorial / Tech)
3. Smart Summarization (Executive summary, key takeaways, and scene timeline)
"""

import os
from pathlib import Path
import time
import pandas as pd
import streamlit as st

from core.asr_and_vision import extract_multimodal_features
from core.database import VideoDatabase
from core.demo_generator import generate_sample_videos
from core.genre_classifier import classify_video_genre
from core.summarizer import summarize_video
from core.video_editor import edit_video_auto, format_timestamp


BASE_DIR = Path(__file__).resolve().parent
WORK_ROOT = BASE_DIR / "workspace"
SAMPLE_DIR = BASE_DIR / "sample_videos"
DB_PATH = BASE_DIR / "video_sense.db"

WORK_ROOT.mkdir(parents=True, exist_ok=True)
SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(
    page_title="Video Sense AI",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Light, simple, student-friendly styling
st.markdown(
    """
    <style>
    .stApp {
        background-color: #FFFFFF;
        color: #1F2937;
    }
    .hero-box {
        background-color: #F5F9FF;
        border: 1px solid #BFDBFE;
        border-left: 6px solid #2563EB;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 18px;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #1E40AF;
        margin: 0 0 4px 0;
    }
    .hero-sub {
        font-size: 0.98rem;
        color: #4B5563;
        margin: 0;
    }
    .info-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 12px;
    }
    .genre-badge {
        display: inline-block;
        background-color: #EFF6FF;
        color: #1E40AF;
        border: 1.5px solid #93C5FD;
        border-radius: 999px;
        padding: 6px 18px;
        font-weight: 700;
        font-size: 1.25rem;
    }
    .summary-box {
        background-color: #F0FDF9;
        border: 1px solid #99F6E4;
        border-left: 5px solid #0D9488;
        border-radius: 10px;
        padding: 16px 18px;
        font-size: 1.03rem;
        line-height: 1.6;
        color: #1F2937;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

db = VideoDatabase(str(DB_PATH))

st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">🎬 Video Sense AI</div>
        <p class="hero-sub">
            Automated Python AI System for <b>Audio-Video Auto Editing</b>,
            <b>Video Genre Classification</b>, and <b>Smart Summarization</b>
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# SIDEBAR: INPUT & SETTINGS
# ------------------------------------------------------------------
with st.sidebar:
    st.header("1. Video Input")
    input_source = st.radio(
        "Choose Video Source",
        ["Upload Video File", "Use Built-In Demo Video"],
        index=0,
    )

    selected_video_path = None
    selected_filename = None

    if input_source == "Upload Video File":
        uploaded = st.file_uploader(
            "Upload MP4 / MKV / AVI / MOV",
            type=["mp4", "mkv", "avi", "mov"],
        )
        if uploaded is not None:
            upload_dir = WORK_ROOT / "uploads"
            upload_dir.mkdir(parents=True, exist_ok=True)
            save_path = upload_dir / uploaded.name
            with open(save_path, "wb") as f:
                f.write(uploaded.getbuffer())
            selected_video_path = str(save_path)
            selected_filename = uploaded.name
            st.success(f"Loaded: {uploaded.name}")
    else:
        demo_choice = st.selectbox(
            "Select Sample Video",
            [
                "Educational (with 30s Blank Intro)",
                "News Bulletin (with 6s Blank Intro)",
            ],
        )
        if st.button("Prepare / Load Sample Video", use_container_width=True):
            with st.spinner("Preparing sample demo video..."):
                samples = generate_sample_videos(str(SAMPLE_DIR))
                st.session_state["demo_videos"] = samples
                st.session_state["active_demo_key"] = demo_choice

        if "demo_videos" in st.session_state:
            key = st.session_state.get("active_demo_key", demo_choice)
            if demo_choice in st.session_state["demo_videos"]:
                key = demo_choice
            selected_video_path = st.session_state["demo_videos"][key]
            selected_filename = Path(selected_video_path).name
            st.success(f"Ready: {selected_filename}")

    st.divider()
    st.header("2. Pipeline Features")
    enable_editor = st.checkbox("1. Audio-Video Auto Editor", value=True)
    enable_genre = st.checkbox("2. Video Genre Classifier", value=True)
    enable_summary = st.checkbox("3. Smart Summarization", value=True)

    with st.expander("Editor Threshold Settings", expanded=False):
        trim_mode = st.selectbox(
            "Trim Mode",
            ["Blank & Silent", "Blank Screens Only", "Silent Parts Only"],
            index=0,
        )
        blank_luma_thresh = st.slider("Blank Brightness Threshold (0-255)", 5, 50, 20)
        silence_db_thresh = st.slider("Silence Threshold (dBFS)", -60, -15, -38)
        min_cut_sec = st.slider("Minimum Dead Segment Length (sec)", 0.5, 5.0, 1.5, 0.5)
        remove_static = st.checkbox("Also remove frozen/static frames", value=False)

    with st.expander("AI Model Settings", expanded=False):
        whisper_size = st.selectbox("Whisper ASR Model", ["tiny", "base"], index=0)
        max_keyframes = st.slider("Max Scene Keyframes", 3, 12, 6)

    run_btn = st.button(
        "🚀 Run Video Sense AI",
        type="primary",
        use_container_width=True,
        disabled=(selected_video_path is None),
    )

# ------------------------------------------------------------------
# RUN PIPELINE
# ------------------------------------------------------------------
if run_btn and selected_video_path:
    run_id_tag = time.strftime("%Y%m%d_%H%M%S")
    run_dir = WORK_ROOT / f"run_{run_id_tag}"
    run_dir.mkdir(parents=True, exist_ok=True)
    edited_out_path = str(run_dir / f"edited_{Path(selected_filename).stem}.mp4")

    with st.status("Running Video Sense AI Pipeline...", expanded=True) as status:
        t0 = time.time()

        # Step 1: Audio-Video Auto Editor
        if enable_editor:
            st.write("✂️ **Step 1:** Detecting blank screens & silent audio segments...")
            edit_res = edit_video_auto(
                input_path=selected_video_path,
                output_path=edited_out_path,
                work_dir=str(run_dir),
                trim_mode=trim_mode,
                blank_luma_thresh=float(blank_luma_thresh),
                silence_db_thresh=float(silence_db_thresh),
                min_cut_sec=float(min_cut_sec),
                remove_static=bool(remove_static),
            )
            analysis_video_path = edit_res.output_path
            st.write(f"   → {edit_res.status_message}")
        else:
            edit_res = None
            analysis_video_path = selected_video_path

        # Step 2: Multimodal Extraction (Whisper ASR + OpenCV Keyframes + ViT)
        extraction = None
        genre_res = None
        sum_res = None

        if enable_genre or enable_summary:
            st.write("🎙️ **Step 2:** Extracting speech transcript (Whisper) & scene keyframes (OpenCV + ViT)...")
            extraction = extract_multimodal_features(
                video_path=analysis_video_path,
                work_dir=str(run_dir),
                whisper_model_size=whisper_size,
                max_keyframes=int(max_keyframes),
            )
            st.write(
                f"   → Extracted {len(extraction.transcript_text.split())} spoken words and "
                f"{len(extraction.keyframes)} visual keyframes."
            )

        # Step 3: Genre Classification
        if enable_genre and extraction is not None:
            st.write("🏷️ **Step 3:** Classifying video genre (Educational / News / Entertainment / Tutorial)...")
            genre_res = classify_video_genre(extraction)
            st.write(f"   → Predicted Genre: **{genre_res.predicted_genre}** ({genre_res.confidence:.1f}%)")

        # Step 4: Smart Summarization
        if enable_summary and extraction is not None:
            st.write("📝 **Step 4:** Generating smart summary & chronological timeline...")
            sum_res = summarize_video(
                extraction=extraction,
                predicted_genre=genre_res.predicted_genre if genre_res else "",
            )
            st.write("   → Smart summary ready!")

        elapsed = time.time() - t0

        # Persist to SQLite
        db.save_run(
            {
                "filename": selected_filename,
                "original_duration": edit_res.original_duration if edit_res else (extraction.duration if extraction else 0.0),
                "edited_duration": edit_res.edited_duration if edit_res else (extraction.duration if extraction else 0.0),
                "removed_duration": edit_res.removed_duration if edit_res else 0.0,
                "trim_mode": trim_mode if enable_editor else "Skipped",
                "predicted_genre": genre_res.predicted_genre if genre_res else "N/A",
                "genre_confidence": genre_res.confidence if genre_res else 0.0,
                "genre_scores": genre_res.scores if genre_res else {},
                "summary_text": sum_res.executive_summary if sum_res else "",
                "highlights": sum_res.highlights if sum_res else [],
                "transcript_text": extraction.transcript_text if extraction else "",
                "edited_video_path": edit_res.output_path if edit_res else selected_video_path,
            }
        )

        st.session_state["last_run"] = {
            "filename": selected_filename,
            "input_path": selected_video_path,
            "edit_res": edit_res,
            "extraction": extraction,
            "genre_res": genre_res,
            "sum_res": sum_res,
            "elapsed": round(elapsed, 2),
        }
        status.update(label=f"Pipeline finished in {elapsed:.1f}s!", state="complete", expanded=False)

# ------------------------------------------------------------------
# DISPLAY RESULTS
# ------------------------------------------------------------------
if "last_run" not in st.session_state:
    st.info(
        "👈 Upload a video in the sidebar (or click **Use Built-In Demo Video** → **Prepare / Load Sample Video**), "
        "then press **Run Video Sense AI**."
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="info-card">
                <h4>1. Audio-Video Auto Editor</h4>
                <p>Detects black/blank frames and silent audio intervals (such as a 30-second blank intro) and removes them cleanly.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="info-card">
                <h4>2. Video Genre Classifier</h4>
                <p>Combines speech semantics and Vision Transformer (ViT) keyframes to classify <b>Educational</b>, <b>News</b>, <b>Entertainment</b>, or <b>Tutorial</b>.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="info-card">
                <h4>3. Smart Summarization</h4>
                <p>Produces an Executive Summary, Key Takeaways, and a timestamped Scene-by-Scene Visual Timeline.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
else:
    res = st.session_state["last_run"]
    edit_res = res["edit_res"]
    extraction = res["extraction"]
    genre_res = res["genre_res"]
    sum_res = res["sum_res"]

    # Top KPI Strip
    m1, m2, m3, m4 = st.columns(4)
    if edit_res:
        m1.metric("Original Length", format_timestamp(edit_res.original_duration))
        m2.metric(
            "Cleaned Length",
            format_timestamp(edit_res.edited_duration),
            delta=f"-{edit_res.removed_duration:.1f}s ({edit_res.reduction_pct:.1f}%)" if edit_res.removed_duration > 0 else "0s removed",
        )
    else:
        dur = extraction.duration if extraction else 0.0
        m1.metric("Video Length", format_timestamp(dur))
        m2.metric("Editor Status", "Skipped")

    if genre_res:
        m3.metric("Predicted Genre", genre_res.predicted_genre, f"{genre_res.confidence:.1f}% confidence")
    else:
        m3.metric("Predicted Genre", "Skipped")

    if sum_res:
        m4.metric("Summary Compression", f"{sum_res.compression_pct:.1f}%", f"{sum_res.summary_word_count} / {sum_res.original_word_count} words")
    else:
        m4.metric("Processing Time", f"{res['elapsed']}s")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "✂️ 1. Audio-Video Editor",
            "🏷️ 2. Genre Classifier",
            "📝 3. Smart Summarization",
            "🗄️ 4. Run History",
        ]
    )

    # TAB 1: AUDIO-VIDEO EDITOR
    with tab1:
        if not edit_res:
            st.warning("Audio-Video Auto Editor was disabled for this run.")
        else:
            st.info(edit_res.status_message)
            col_before, col_after = st.columns(2)
            with col_before:
                st.subheader(f"Before ({format_timestamp(edit_res.original_duration)})")
                st.video(res["input_path"])
            with col_after:
                st.subheader(f"After Editing ({format_timestamp(edit_res.edited_duration)})")
                st.video(edit_res.output_path)
                with open(edit_res.output_path, "rb") as vf:
                    st.download_button(
                        label="⬇️ Download Cleaned Video (.mp4)",
                        data=vf.read(),
                        file_name=Path(edit_res.output_path).name,
                        mime="video/mp4",
                    )

            st.subheader("Removed Dead Segments")
            if edit_res.removed_segments:
                df_cuts = pd.DataFrame(edit_res.removed_segments)[
                    ["start_str", "end_str", "duration", "reason"]
                ]
                df_cuts.columns = ["Start Time", "End Time", "Duration (s)", "Reason"]
                st.dataframe(df_cuts, use_container_width=True, hide_index=True)
            else:
                st.write("No dead segments were removed.")

            if edit_res.timeline:
                st.subheader("Video Activity Timeline (Brightness & Audio Level)")
                df_tl = pd.DataFrame(edit_res.timeline).set_index("time")
                st.line_chart(df_tl[["brightness", "audio_db"]])

    # TAB 2: GENRE CLASSIFIER
    with tab2:
        if not genre_res:
            st.warning("Video Genre Classifier was disabled for this run.")
        else:
            c_left, c_right = st.columns([1.1, 1.2])
            with c_left:
                st.markdown(
                    f'<div class="genre-badge">Predicted Genre: {genre_res.predicted_genre} ({genre_res.confidence:.1f}%)</div>',
                    unsafe_allow_html=True,
                )
                st.write("")
                st.write(f"**Why?** {genre_res.explanation}")
                if genre_res.matched_keywords:
                    st.write("**Detected Domain Keywords:** " + ", ".join(f"`{k}`" for k in genre_res.matched_keywords))
                if genre_res.visual_tags:
                    st.write("**Top Visual Scene Tags (ViT):** " + ", ".join(f"`{v}`" for v in genre_res.visual_tags))
            with c_right:
                st.subheader("Confidence Breakdown by Genre (%)")
                df_scores = pd.DataFrame(
                    {
                        "Genre": list(genre_res.scores.keys()),
                        "Confidence (%)": list(genre_res.scores.values()),
                    }
                ).set_index("Genre")
                st.bar_chart(df_scores)

    # TAB 3: SMART SUMMARIZATION
    with tab3:
        if not sum_res:
            st.warning("Smart Summarization was disabled for this run.")
        else:
            st.subheader("Executive Summary")
            st.markdown(
                f'<div class="summary-box">{sum_res.executive_summary}</div>',
                unsafe_allow_html=True,
            )

            st.subheader("Key Takeaways")
            for idx, item in enumerate(sum_res.highlights, start=1):
                st.markdown(f"**{idx}.** {item}")

            st.subheader("Chronological Scene-by-Scene Timeline")
            for ev in sum_res.timeline_events:
                with st.container(border=True):
                    tc1, tc2 = st.columns([1, 2.5])
                    with tc1:
                        if ev.image_path and Path(ev.image_path).exists():
                            st.image(ev.image_path, caption=f"Timestamp {ev.timestamp_str}", use_container_width=True)
                    with tc2:
                        st.markdown(f"**⏱️ {ev.timestamp_str}** — *{ev.visual_description}*")
                        st.write(ev.spoken_summary)

            with st.expander("Full Speech Transcript (Whisper ASR)"):
                if extraction and extraction.transcript_text:
                    st.write(extraction.transcript_text)
                else:
                    st.write("No spoken audio detected.")

            # Downloadable text report
            report_lines = [
                f"VIDEO SENSE AI REPORT — {res['filename']}",
                "=" * 60,
                f"Original Duration: {edit_res.original_duration if edit_res else extraction.duration}s",
                f"Cleaned Duration: {edit_res.edited_duration if edit_res else extraction.duration}s",
                f"Predicted Genre: {genre_res.predicted_genre if genre_res else 'N/A'} ({genre_res.confidence if genre_res else 0}%)",
                "",
                "EXECUTIVE SUMMARY:",
                sum_res.executive_summary,
                "",
                "KEY TAKEAWAYS:",
            ]
            for idx, h in enumerate(sum_res.highlights, start=1):
                report_lines.append(f"  {idx}. {h}")
            report_lines.extend(["", "FULL TRANSCRIPT:", extraction.transcript_text if extraction else ""])
            report_text = "\n".join(report_lines)

            st.download_button(
                label="⬇️ Download Summary Report (.txt)",
                data=report_text.encode("utf-8"),
                file_name=f"{Path(res['filename']).stem}_report.txt",
                mime="text/plain",
            )

    # TAB 4: RUN HISTORY
    with tab4:
        st.subheader("Saved Processing History (SQLite)")
        runs = db.list_runs(limit=25)
        if not runs:
            st.write("No saved runs yet.")
        else:
            df_hist = pd.DataFrame(runs)[
                [
                    "created_at",
                    "filename",
                    "original_duration",
                    "edited_duration",
                    "removed_duration",
                    "predicted_genre",
                    "genre_confidence",
                ]
            ]
            df_hist.columns = [
                "Timestamp",
                "Video File",
                "Original (s)",
                "Cleaned (s)",
                "Removed (s)",
                "Genre",
                "Confidence (%)",
            ]
            st.dataframe(df_hist, use_container_width=True, hide_index=True)
            if st.button("🗑️ Clear History"):
                db.clear_runs()
                st.rerun()
