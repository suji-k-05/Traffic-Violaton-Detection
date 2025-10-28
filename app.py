import os
import shutil
import stat
import sys
from pathlib import Path

from flask import Flask, render_template, request, redirect, url_for, flash

# --- make 'yolov5' folder importable ---
BASE_DIR = Path(__file__).resolve().parent
YOLO_DIR = BASE_DIR / "yolov5"
if str(YOLO_DIR) not in sys.path:
    sys.path.insert(0, str(YOLO_DIR))

from yolo_helmet_detect import detect_helmet
from yolo_triple_detect import detect_triple
from yolo_overspeed_detect import detect_overspeeding  # import overspeeding detect

app = Flask(__name__)
app.secret_key = "dev"

UPLOADS_DIR = BASE_DIR / "uploads"
RESULTS_DIR = BASE_DIR / "static" / "results" / "yolov5"

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def _remove_readonly(func, path, excinfo):
    os.chmod(path, stat.S_IWRITE)
    func(path)


def clear_previous():
    if RESULTS_DIR.exists():
        shutil.rmtree(RESULTS_DIR, onerror=_remove_readonly)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if UPLOADS_DIR.exists():
        shutil.rmtree(UPLOADS_DIR, onerror=_remove_readonly)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)


def detect_all_violations(video_path):
    results = []

    # 1️⃣ Check Without Helmet
    helmet_results = detect_helmet(video_path, save_dir=str(RESULTS_DIR))
    print("🚀 DEBUG helmet_results:", helmet_results)
    if helmet_results:
        results.extend(helmet_results)

    # 2️⃣ Check Triple Riding
    triple_results = detect_triple(video_path, save_dir=str(RESULTS_DIR))
    print("🚀 DEBUG triple_results:", triple_results)
    if triple_results:
        results.extend(triple_results)

    # 3️⃣ Check Overspeeding
    overspeeding_results = detect_overspeeding(video_path, save_dir=str(RESULTS_DIR))
    print("🚀 DEBUG overspeeding_results:", overspeeding_results)
    if overspeeding_results:
        results.extend(overspeeding_results)

    # Final result
    if results:
        return results

    print("✅ DEBUG detect_all_violations returned empty list")
    return []


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", results=[], video_name=None)


@app.route("/upload", methods=["POST"])
def upload():
    file = request.files.get("video")
    if not file or file.filename.strip() == "":
        flash("Please choose a video file.")
        return redirect(url_for("index"))

    clear_previous()

    dst = UPLOADS_DIR / file.filename
    file.save(str(dst))

    # 🚀 Run the unified pipeline
    results = detect_all_violations(str(dst))

    return render_template("index.html",
                           results=results,
                           video_name=file.filename)


if __name__ == "__main__":
    app.run(debug=True)
