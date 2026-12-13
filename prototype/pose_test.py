"""
pose_test.py - run MediaPipe pose detection on climbing clips.

Pose prototype, steps 1 and 2:
    1. Draw the climber's skeleton on every frame, so you can see where tracking works and fails.
    2. Save the landmarks of every frame to a CSV, so the start / topped / fell rules can be
       worked out later on the saved numbers without running MediaPipe again.

Usage (from the prototype/ folder, with the venv active):
    python pose_test.py ../footage/2026-10-01_suas_lime_greentag_topped.mp4
    python pose_test.py <clip> --save-video        # also save the video with the skeleton drawn on
    python pose_test.py <clip> --model lite        # lite / full / heavy (default full)
    python pose_test.py <clip> --log               # add the summary row to pose_tracking_notes.csv
    python pose_test.py ../footage/*.mp4 --no-show --skip-done    # every clip not done yet

Needs the model file in prototype/models/, e.g. models/pose_landmarker_full.task
(download links at the bottom of this file).

Output (in footage/, which is git-ignored and copied between machines with the videos):
    footage/landmarks/<clip>.csv              one row per frame (full model)
    footage/landmarks/<clip>_lite.csv         ... from the lite / heavy model, so model
    footage/landmarks/<clip>_heavy.csv            comparisons don't overwrite each other
    footage/pose_videos/<clip>_pose.mp4       only with --save-video (_pose_lite / _pose_heavy)

At the end of each clip it prints:
    - how fast it ran and in what % of frames a person was found
    - how often each key point (wrists, hips, ankles) was unsure (visibility < 0.5)
    - a ready-to-paste row for footage-notes/pose_tracking_notes.csv
      (--log adds it for you, replacing an older row for the same clip + model)

Keys while the window is open:
    space           pause / resume
    Right or d      step 1 frame forward while paused (MediaPipe tracks forwards in time,
                    so there's no stepping back - use the saved pose video in video_test.py)
    s               save the current frame (with skeleton) as a .jpg in footage/pose_frames/
    n               stop this clip and go to the next one (when running several clips)
    q or Esc        quit (the CSV keeps every frame processed so far, but isn't logged)

Drawing:
    cyan = left side of the body, orange = right side (from the climber's point of view)
    big dots = wrists, hips and ankles (the points the start/top/fall rules will use)
    red dot = MediaPipe isn't sure about that point (visibility < 0.5)
"""
import argparse
import csv
import glob
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp

from keys import read_key

PROTOTYPE_DIR = Path(__file__).parent
FOOTAGE_DIR = PROTOTYPE_DIR.parent / "footage"
LANDMARKS_DIR = FOOTAGE_DIR / "landmarks"
POSE_VIDEOS_DIR = FOOTAGE_DIR / "pose_videos"
POSE_FRAMES_DIR = FOOTAGE_DIR / "pose_frames"
MODELS_DIR = PROTOTYPE_DIR / "models"
NOTES_CSV = PROTOTYPE_DIR.parent / "footage-notes" / "pose_tracking_notes.csv"
NOTES_HEADER = ["clip", "outcome", "model", "person_found_pct", "fps", "problems", "notes"]

MAX_WINDOW_HEIGHT = 800
VISIBILITY_OK = 0.5                     # below this a point is drawn red ("not sure")

# The 33 BlazePose landmarks, in MediaPipe's order (index = landmark number)
LANDMARK_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer", "left_ear", "right_ear",
    "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky", "right_pinky",
    "left_index", "right_index", "left_thumb", "right_thumb",
    "left_hip", "right_hip", "left_knee", "right_knee",
    "left_ankle", "right_ankle", "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
]

# The points the start / topped / fell rules will use (drawn bigger)
KEY_POINTS = {15, 16, 23, 24, 27, 28}   # wrists, hips, ankles

# Pairs of landmarks joined by a line to draw the skeleton
CONNECTIONS = [
    (11, 12), (11, 23), (12, 24), (23, 24),                    # body
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),  # left arm + hand
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),  # right arm + hand
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),            # left leg + foot
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),            # right leg + foot
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),  # face
]

# Colours (BGR)
LEFT_COLOUR = (255, 200, 0)             # cyan-ish
RIGHT_COLOUR = (0, 140, 255)            # orange
MIDDLE_COLOUR = (220, 220, 220)         # lines across the body / face
UNSURE_COLOUR = (0, 0, 255)             # red


# ---------------------------------------------------------------------------
# MediaPipe
# ---------------------------------------------------------------------------

def create_landmarker(model_path):
    """Make a PoseLandmarker for video (VIDEO mode tracks the person between frames)."""
    vision = mp.tasks.vision
    options = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,                    # only the climber for now (background people later)
    )
    return vision.PoseLandmarker.create_from_options(options)


def detect_pose(landmarker, frame_bgr, timestamp_ms):
    """Run pose detection on one frame.

    Returns a list of 33 (x, y, visibility) tuples, or None if nobody was found.
    x and y are 0-1 (fractions of the image width / height), y grows downwards.
    """
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)          # MediaPipe wants RGB
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect_for_video(mp_image, timestamp_ms)

    if not result.pose_landmarks:                           # empty list = nobody found
        return None
    person = result.pose_landmarks[0]                       # first (only) person
    points = []
    for lm in person:
        visibility = lm.visibility if lm.visibility is not None else 1.0
        points.append((lm.x, lm.y, visibility))
    return points


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def side_colour(index):
    """Colour for a landmark: left side, right side, or middle (the nose)."""
    name = LANDMARK_NAMES[index]
    if "left" in name:
        return LEFT_COLOUR
    if "right" in name:
        return RIGHT_COLOUR
    return MIDDLE_COLOUR


def draw_skeleton(image, points):
    """Draw lines and dots for one person. points are 0-1, so scale to this image's size."""
    h, w = image.shape[:2]
    pixel = [(int(x * w), int(y * h)) for x, y, _ in points]
    thickness = max(2, w // 300)

    for a, b in CONNECTIONS:
        # a line takes its side's colour if both ends are on the same side
        colour = side_colour(a) if side_colour(a) == side_colour(b) else MIDDLE_COLOUR
        cv2.line(image, pixel[a], pixel[b], colour, thickness, cv2.LINE_AA)

    for i, (x, y, visibility) in enumerate(points):
        radius = thickness * (3 if i in KEY_POINTS else 1) + 1
        colour = side_colour(i) if visibility >= VISIBILITY_OK else UNSURE_COLOUR
        cv2.circle(image, pixel[i], radius, colour, -1, cv2.LINE_AA)
        if i in KEY_POINTS:
            cv2.circle(image, pixel[i], radius, (0, 0, 0), 1, cv2.LINE_AA)   # dark ring


def draw_status(image, frame_no, time_s, points):
    """Frame number, time and whether a person was found, top-left."""
    text = f"Frame {frame_no}  {time_s:.2f}s  " + ("person found" if points else "NO PERSON")
    colour = (0, 255, 0) if points else (0, 0, 255)
    scale = image.shape[1] / 1000
    cv2.putText(image, text, (10, int(40 * scale) + 10), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (0, 0, 0), int(4 * scale) + 2, cv2.LINE_AA)
    cv2.putText(image, text, (10, int(40 * scale) + 10), cv2.FONT_HERSHEY_SIMPLEX,
                scale, colour, int(2 * scale) + 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------

def csv_header():
    """frame, time_s, detected, then x / y / visibility for each of the 33 landmarks."""
    header = ["frame", "time_s", "detected"]
    for name in LANDMARK_NAMES:
        header += [f"{name}_x", f"{name}_y", f"{name}_vis"]
    return header


def csv_row(frame_no, time_s, points):
    row = [frame_no, f"{time_s:.3f}", 1 if points else 0]
    if points:
        for x, y, visibility in points:
            row += [f"{x:.4f}", f"{y:.4f}", f"{visibility:.3f}"]
    else:
        row += [""] * (3 * len(LANDMARK_NAMES))             # empty cells when nobody was found
    return row


# ---------------------------------------------------------------------------
# Output names and the tracking-notes file
# ---------------------------------------------------------------------------

def output_paths(video_path, model):
    """Landmarks CSV and pose video for this clip. The full model keeps the plain names."""
    suffix = "" if model == "full" else f"_{model}"
    return (LANDMARKS_DIR / f"{video_path.stem}{suffix}.csv",
            POSE_VIDEOS_DIR / f"{video_path.stem}_pose{suffix}.mp4")


def landmarks_complete(csv_path, video_path):
    """True if csv_path has a row for every frame of the video (not stopped early)."""
    if not csv_path.exists():
        return False
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    with open(csv_path, newline="") as f:
        rows = sum(1 for _ in f) - 1                    # minus the header
    return total > 0 and rows >= total - 1              # frame counts can be off by one


def outcome_from_name(name):
    """The clip names say how the climb ended, e.g. ..._lime_greentag_topped."""
    if "topped" in name:
        return "topped"
    if "fell" in name:
        return "fell"
    return "unknown"


def save_notes_row(row):
    """Add a row to pose_tracking_notes.csv, replacing an older one for the same clip + model.

    The problems / notes you typed into an older row are kept.
    """
    rows = []
    if NOTES_CSV.exists():
        with open(NOTES_CSV, newline="") as f:
            rows = list(csv.DictReader(f))
    for old in rows:
        if old.get("clip") == row["clip"] and old.get("model") == row["model"]:
            row["problems"] = row["problems"] or old.get("problems", "")
            row["notes"] = row["notes"] or old.get("notes", "")
    rows = [old for old in rows
            if not (old.get("clip") == row["clip"] and old.get("model") == row["model"])]
    rows.append(row)
    NOTES_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(NOTES_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=NOTES_HEADER, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# One clip
# ---------------------------------------------------------------------------

def process_clip(video_path, model_path, args):
    """Run pose detection on one clip. Returns "done", "next" (n pressed) or "quit"."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"OpenCV couldn't open: {video_path}")
        return "done"
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"\nClip:   {video_path.name}  {width}x{height}  {fps:.1f} fps  {total} frames "
          f"(~{total / fps:.1f} s)")
    print(f"Model:  {model_path.name}")

    csv_path, video_out_path = output_paths(video_path, args.model)
    LANDMARKS_DIR.mkdir(parents=True, exist_ok=True)
    csv_file = open(csv_path, "w", newline="")
    writer = csv.writer(csv_file)
    writer.writerow(csv_header())

    video_writer = None
    if args.save_video:
        POSE_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
        video_writer = cv2.VideoWriter(str(video_out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                       fps, (width, height))

    # A new landmarker per clip: VIDEO mode needs timestamps that keep going up
    landmarker = create_landmarker(model_path)
    window = "SendIt - pose test"
    frame_no = 0
    found = 0
    unsure = {i: 0 for i in KEY_POINTS}     # frames where each key point was unsure
    last_timestamp = -1
    paused = False
    step_once = False
    shown = None
    shown_frame = 0
    status = "done"
    start = time.time()

    while True:
        if not paused or step_once:
            step_once = False
            ok, frame = cap.read()
            if not ok:
                break
            frame_no += 1
            time_s = (frame_no - 1) / fps

            # VIDEO mode needs a timestamp (ms) that always goes up
            timestamp_ms = max(int(time_s * 1000), last_timestamp + 1)
            last_timestamp = timestamp_ms

            points = detect_pose(landmarker, frame, timestamp_ms)
            if points:
                found += 1
                for i in KEY_POINTS:
                    if points[i][2] < VISIBILITY_OK:
                        unsure[i] += 1
            writer.writerow(csv_row(frame_no, time_s, points))

            drawn = frame.copy()
            if points:
                draw_skeleton(drawn, points)
            draw_status(drawn, frame_no, time_s, points)
            if video_writer:
                video_writer.write(drawn)

            if args.no_show and frame_no % 100 == 0:            # progress without a window
                print(f"  {frame_no}/{total} frames")

        if not args.no_show:
            if shown is None or not paused or frame_no != shown_frame:
                scale = min(1.0, MAX_WINDOW_HEIGHT / drawn.shape[0])   # resize for display only
                shown = cv2.resize(drawn, (int(drawn.shape[1] * scale), int(drawn.shape[0] * scale)))
                shown_frame = frame_no
            cv2.imshow(window, shown)
            key, _, _ = read_key(0 if paused else 1)
            if key in ("q", "esc"):
                status = "quit"
                break
            elif key == "n":
                status = "next"
                break
            elif key == " ":
                paused = not paused
            elif key in ("right", "d") and paused:
                step_once = True
            elif key == "s":
                POSE_FRAMES_DIR.mkdir(parents=True, exist_ok=True)
                out = POSE_FRAMES_DIR / f"{video_path.stem}_f{frame_no:05d}_pose.jpg"
                cv2.imwrite(str(out), drawn)
                print(f"Saved {out.name}")
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                status = "quit"
                break

    # Tidy up
    elapsed = max(time.time() - start, 1e-6)
    landmarker.close()
    cap.release()
    csv_file.close()
    if video_writer:
        video_writer.release()
        print(f"Saved video: {video_out_path}")
    if not args.no_show:
        cv2.destroyWindow(window)

    if frame_no == 0:
        print("No frames read.")
        return status

    # Summary
    finished = status == "done"
    run_fps = frame_no / elapsed
    found_pct = 100 * found / frame_no
    print(f"Processed {frame_no} frames in {elapsed:.1f}s ({run_fps:.1f} fps)"
          + ("" if finished else "  - STOPPED EARLY, CSV is incomplete"))
    print(f"Person found in {found}/{frame_no} frames ({found_pct:.0f}%)")
    if found:
        parts = [f"{LANDMARK_NAMES[i].replace('_', ' ')} {100 * unsure[i] / found:.0f}%"
                 for i in sorted(KEY_POINTS)]
        print("Unsure (visibility < 0.5), % of frames with a person: " + ", ".join(parts))
    print(f"Landmarks saved: {csv_path}")

    row = {"clip": video_path.stem, "outcome": outcome_from_name(video_path.stem),
           "model": args.model, "person_found_pct": f"{found_pct:.0f}", "fps": f"{run_fps:.1f}",
           "problems": "", "notes": ""}
    print("Tracking-notes row (add problems / notes yourself):")
    print(",".join(row[h] for h in NOTES_HEADER))
    if args.log:
        if finished:
            save_notes_row(row)
            print(f"Logged to {NOTES_CSV.name}")
        else:
            print("Not logged: the clip was stopped early.")
    return status


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Run MediaPipe pose detection on climbing clips.")
    parser.add_argument("videos", nargs="+", help="video file(s); patterns like ../footage/*.mp4 work")
    parser.add_argument("--model", choices=["lite", "full", "heavy"], default="full",
                        help="model size (default: full)")
    parser.add_argument("--no-show", action="store_true", help="don't open a window")
    parser.add_argument("--save-video", action="store_true", help="save a video with the skeleton")
    parser.add_argument("--log", action="store_true",
                        help="add the summary row to footage-notes/pose_tracking_notes.csv")
    parser.add_argument("--skip-done", action="store_true",
                        help="skip clips that already have a complete landmarks CSV for this model")
    return parser.parse_args()


def expand_videos(patterns):
    """Video paths from the command line. Windows PowerShell doesn't expand *.mp4, so we do."""
    paths = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern)) if any(ch in pattern for ch in "*?[") else [pattern]
        if not matches:
            print(f"No files match: {pattern}")
        paths += [Path(m) for m in matches]
    return paths


def main():
    args = parse_args()
    model_path = MODELS_DIR / f"pose_landmarker_{args.model}.task"
    if not model_path.exists():
        sys.exit(f"Model not found: {model_path}\nDownload it into prototype/models/ (see the "
                 f"bottom of this file for the link).")

    videos = expand_videos(args.videos)
    if not videos:
        sys.exit("No videos to process.")
    if not args.no_show:
        print("Keys: space = pause, Right/d = step (paused), s = save frame, n = next clip, q = quit")

    for number, video_path in enumerate(videos, start=1):
        if len(videos) > 1:
            print(f"\n=== Clip {number}/{len(videos)} ===")
        if not video_path.exists():
            print(f"File not found: {video_path}")
            continue
        if args.skip_done and landmarks_complete(output_paths(video_path, args.model)[0], video_path):
            print(f"Skipping {video_path.name} (complete landmarks CSV already there)")
            continue
        if process_clip(video_path, model_path, args) == "quit":
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# Model files (save into prototype/models/; *.task is git-ignored):
#   https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
#   https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
#   https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task
# ---------------------------------------------------------------------------
