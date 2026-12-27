# Video Sense AI — Implementation (3 Core Modules)

An automated Python AI system implementing the three selected modules from the First Demo:

1. **Audio-Video Auto Editor (`core/video_editor.py`)**
   - Detects blank/black/uniform frames via OpenCV (`cv2`) and silent audio via FFmpeg + RMS dBFS analysis.
   - Automatically trims out dead segments (for example, removing a 30-second blank/silent intro from a 2-minute video) with frame-accurate A/V synchronization.

2. **Multimodal Video Genre Classifier (`core/genre_classifier.py`)**
   - Classifies videos into **Educational**, **News**, **Entertainment**, or **Tutorial / Tech**.
   - Fuses Whisper ASR transcript semantics (`SentenceTransformer all-MiniLM-L6-v2` + domain cues), Vision Transformer keyframe tags (`google/vit-base-patch16-224`), and audio-visual pacing features.

3. **Smart Summarization (`core/summarizer.py`)**
   - Generates a concise **Executive Summary**, **Key Takeaways**, and a **Chronological Timeline** pairing extracted keyframe thumbnails with timestamps and spoken content.

## How to Run

From `c:\Users\DELL\Documents\Syed_RP\video_sense_ai`:

```powershell
C:\Users\DELL\AppData\Local\Python\pythoncore-3.12-64\python.exe -m streamlit run app.py
```

## Automated End-to-End Verification

```powershell
C:\Users\DELL\AppData\Local\Python\pythoncore-3.12-64\python.exe -m tests.test_pipeline
```
