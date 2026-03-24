import os
import uuid
import threading
import queue
import json
import sys
import io
import re
import subprocess

import mlx_whisper
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lsa import LsaSummarizer
from flask import Flask, request, jsonify, render_template, Response

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024 * 1024

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

jobs = {}
sse_queues = {}

MLX_MODEL = "mlx-community/whisper-large-v3-turbo"


def push_event(job_id: str, payload: dict):
    if job_id in sse_queues:
        sse_queues[job_id].put(json.dumps(payload))


def get_audio_duration(file_path: str) -> float:
    """Use ffprobe to get the exact duration of the audio/video file in seconds."""
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                file_path
            ],
            capture_output=True, text=True, timeout=30
        )
        return float(result.stdout.strip())
    except Exception:
        return 0.0


def format_timestamp(seconds: float, srt: bool = False) -> str:
    ms = int(round((seconds % 1) * 1000))
    s  = int(seconds) % 60
    m  = (int(seconds) // 60) % 60
    h  = int(seconds) // 3600
    if srt:
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
    return f"[{h:02d}:{m:02d}:{s:02d}]"


def parse_timestamp_to_seconds(ts: str) -> float:
    """Convert MM:SS.mmm or HH:MM:SS.mmm string to float seconds."""
    try:
        parts = ts.strip().split(":")
        if len(parts) == 2:
            return float(parts[0]) * 60 + float(parts[1])
        elif len(parts) == 3:
            return float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
    except Exception:
        pass
    return 0.0


def build_srt(segments: list) -> str:
    lines = []
    for i, seg in enumerate(segments, 1):
        start = format_timestamp(seg["start"], srt=True)
        end   = format_timestamp(seg["end"],   srt=True)
        text  = seg["text"].strip()
        lines.append(f"{i}\n{start} --> {end}\n{text}\n")
    return "\n".join(lines)


def build_timestamped_transcript(segments: list) -> str:
    lines = []
    for seg in segments:
        ts   = format_timestamp(seg["start"])
        text = seg["text"].strip()
        lines.append(f"{ts}  {text}")
    return "\n".join(lines)


def build_minutes_prompt(timestamped_transcript: str) -> str:
    return (
        "You are an expert meeting minutes writer. "
        "Using the timestamped transcript below, produce formal meeting minutes including:\n"
        "1. Meeting Overview (date if mentioned, attendees if mentioned, duration)\n"
        "2. Agenda Items Discussed\n"
        "3. Key Discussion Points (with timestamps)\n"
        "4. Decisions Made\n"
        "5. Action Items (owner, deadline if mentioned)\n"
        "6. Next Steps / Follow-ups\n\n"
        "Format the output as clean, professional meeting minutes.\n\n"
        "--- TRANSCRIPT ---\n"
        f"{timestamped_transcript}\n"
        "--- END TRANSCRIPT ---"
    )


def summarize_text(text: str, sentence_count: int = 8) -> str:
    try:
        parser = PlaintextParser.from_string(text, Tokenizer("english"))
        summarizer = LsaSummarizer()
        return " ".join(str(s) for s in summarizer(parser.document, sentence_count))
    except Exception as exc:
        return f"(Auto-summary failed: {exc})\n\n{text[:1000]}..."


class _ProgressInterceptor(io.TextIOBase):
    """
    Replaces sys.stdout during transcription.
    MLX Whisper prints lines like:
        [00:00.000 --> 00:30.000]  Hello world...
    We parse the end timestamp to compute real % progress.
    """

    # Matches lines like [00:00.000 --> 00:30.000] or [00:00:00.000 --> 00:00:30.000]
    SEGMENT_RE = re.compile(r'\[[\d:]+\.?\d*\s*-->\s*([\d:]+\.?\d*)\]')

    def __init__(self, job_id: str, total_duration: float, original_stdout):
        self.job_id          = job_id
        self.total_duration  = total_duration
        self.original_stdout = original_stdout
        self._buffer         = ""

    def write(self, text: str) -> int:
        # Always pass through to real stdout so console still shows progress
        self.original_stdout.write(text)
        self.original_stdout.flush()

        self._buffer += text
        # Process complete lines
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            self._process_line(line)
        return len(text)

    def flush(self):
        self.original_stdout.flush()

    def _process_line(self, line: str):
        match = self.SEGMENT_RE.search(line)
        if match and self.total_duration > 0:
            end_secs = parse_timestamp_to_seconds(match.group(1))
            # Scale: 20% (start) → 95% (finish of transcription phase)
            raw_pct  = end_secs / self.total_duration
            pct      = int(20 + raw_pct * 75)
            pct      = min(pct, 95)

            # Build a human-readable elapsed time label
            elapsed_str = format_timestamp(end_secs).strip("[]")
            total_str   = format_timestamp(self.total_duration).strip("[]")

            push_event(self.job_id, {
                "status": "transcribing",
                "progress": pct,
                "message": f"Transcribing... {elapsed_str} / {total_str}  ({pct}%)"
            })


def process_video(job_id: str, file_path: str):
    try:
        jobs[job_id]["status"] = "loading_model"
        push_event(job_id, {
            "status": "loading_model",
            "progress": 5,
            "message": "Loading Whisper model..."
        })

        # Get exact duration so we can compute true %
        push_event(job_id, {
            "status": "loading_model",
            "progress": 8,
            "message": "Measuring audio duration..."
        })
        total_duration = get_audio_duration(file_path)

        jobs[job_id]["status"] = "transcribing"
        push_event(job_id, {
            "status": "transcribing",
            "progress": 15,
            "message": "Starting transcription on Apple GPU + Neural Engine..."
        })

        # Intercept stdout to capture MLX's segment lines
        original_stdout  = sys.stdout
        progress_capture = _ProgressInterceptor(job_id, total_duration, original_stdout)
        sys.stdout       = progress_capture

        try:
            result = mlx_whisper.transcribe(
                file_path,
                path_or_hf_repo=MLX_MODEL,
                word_timestamps=True,
                verbose=True,          # must be True so MLX prints segment lines we can parse
                fp16=False,
                language="en",
                task="transcribe",
                initial_prompt=(
                    "This is a business meeting recording. "
                    "Transcribe all speech accurately including technical terms and proper nouns."
                )
            )
        finally:
            sys.stdout = original_stdout  # always restore stdout

        push_event(job_id, {
            "status": "building_outputs",
            "progress": 96,
            "message": "Building SRT, timestamped transcript, and minutes prompt..."
        })

        segments               = result.get("segments", [])
        full_text              = result["text"].strip()
        srt_content            = build_srt(segments)
        timestamped_transcript = build_timestamped_transcript(segments)
        minutes_prompt         = build_minutes_prompt(timestamped_transcript)

        push_event(job_id, {
            "status": "summarizing",
            "progress": 98,
            "message": "Generating auto-summary..."
        })

        summary = summarize_text(full_text)

        jobs[job_id].update({
            "status": "completed",
            "transcript": full_text,
            "timestamped_transcript": timestamped_transcript,
            "srt": srt_content,
            "minutes_prompt": minutes_prompt,
            "summary": summary
        })

        push_event(job_id, {
            "status": "completed",
            "progress": 100,
            "message": "Done!",
            "transcript": full_text,
            "timestamped_transcript": timestamped_transcript,
            "srt": srt_content,
            "minutes_prompt": minutes_prompt,
            "summary": summary
        })

    except Exception as exc:
        err_msg = str(exc)
        jobs[job_id].update({"status": "error", "error": err_msg})
        push_event(job_id, {
            "status": "error",
            "progress": 0,
            "message": f"Error: {err_msg}"
        })
    finally:
        try:
            os.remove(file_path)
        except Exception:
            pass
        push_event(job_id, {"__done__": True})


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    if "video" not in request.files:
        return jsonify({"error": "No file provided"}), 400
    f = request.files["video"]
    if not f.filename.lower().endswith(".mp4"):
        return jsonify({"error": "Only .mp4 files are supported"}), 400

    job_id    = str(uuid.uuid4())
    file_path = os.path.join(UPLOAD_FOLDER, f"{job_id}.mp4")
    f.save(file_path)

    jobs[job_id] = {
        "status": "queued", "progress": 0,
        "transcript": "", "timestamped_transcript": "",
        "srt": "", "minutes_prompt": "", "summary": "", "error": ""
    }
    sse_queues[job_id] = queue.Queue()

    threading.Thread(target=process_video, args=(job_id, file_path), daemon=True).start()
    return jsonify({"job_id": job_id})


@app.route("/stream/<job_id>")
def stream(job_id):
    if job_id not in sse_queues:
        return jsonify({"error": "Unknown job"}), 404

    def event_generator():
        q = sse_queues[job_id]
        while True:
            try:
                raw    = q.get(timeout=60)
                parsed = json.loads(raw)
                yield f" {raw}\n\n"
                if parsed.get("__done__") or parsed.get("status") in ("completed", "error"):
                    break
            except queue.Empty:
                yield ' {"ping": true}\n\n'

    return Response(event_generator(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache",
                             "X-Accel-Buffering": "no",
                             "Connection": "keep-alive"})


@app.route("/status/<job_id>")
def status(job_id):
    if job_id not in jobs:
        return jsonify({"error": "Unknown job"}), 404
    return jsonify(jobs[job_id])


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, debug=False, threaded=True)
