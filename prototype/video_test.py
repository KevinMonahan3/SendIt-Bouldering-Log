"""
This script is a prototype for testing video processing using OpenCV.
It plays a video file (or the webcam), lets you step through it frame by frame,
save stills, and label the true start / top / land frames of a climb
(the ground truth that attempt detection is checked against).

Usage (from the prototype/ folder, with the venv active):
    python video_test.py ../footage/<clip>.mp4
    python video_test.py ../footage/pose_videos/<clip>_pose.mp4    (pose video, same frame numbers)
    python video_test.py                                            (webcam)

Keys while the video is playing:
- 'space':            Pause or resume.
- Left / Right:       Step 1 frame back / forward (pauses the video). Also 'a' / 'd'.
- Up / Down:          Jump 10 frames forward / back. Also Ctrl+Left / Ctrl+Right, and 'A' / 'D'.
                      (Ctrl+arrows don't reach the script on every system - Up/Down always work.)
- Home / End:         Jump to the first / last frame. Also '0'.
- '+' / '-':          Play faster / slower (0.25x to 4x).
- 's':                Save the current frame as a still in footage/stills/.
- '1' / '2' / '3':    Mark the current frame as the START / TOP / LAND frame of the climb.
- 'c':                Clear the marks.
- 'w':                Write the marks to footage-notes/clip_ground_truth.csv
                      (replaces this clip's row if it's already there).
- 'k':                Print the code of the next key you press (for checking keys).
- 'q' or Esc:         Quit.

Frame numbers start at 1 and match pose_test.py, the saved stills and the pose videos.
"""

import csv
import sys
from pathlib import Path

import cv2

from keys import read_key, describe

PROJECT_DIR = Path(__file__).parent.parent
STILLS_DIR = PROJECT_DIR / "footage" / "stills"
GROUND_TRUTH_CSV = PROJECT_DIR / "footage-notes" / "clip_ground_truth.csv"
GROUND_TRUTH_HEADER = ["clip", "outcome", "start_frame", "top_frame", "land_frame"]

MAX_WINDOW_HEIGHT = 800
SPEEDS = [0.25, 0.5, 1, 2, 4]
WINDOW = "SendIt - video test"


# ---------------------------------------------------------------------------
# Ground truth file
# ---------------------------------------------------------------------------

def clip_name(source):
    """The clip's name without .mp4, and without _pose if this is a pose video."""
    name = Path(source).stem
    for suffix in ("_pose_lite", "_pose_heavy", "_pose"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def outcome_from_name(name):
    """The clip names say how the climb ended, e.g. ..._lime_greentag_topped."""
    if "topped" in name:
        return "topped"
    if "fell" in name:
        return "fell"
    return "unknown"


def read_ground_truth():
    """All rows of the ground-truth CSV as dictionaries (empty list if there's no file)."""
    if not GROUND_TRUTH_CSV.exists():
        return []
    with open(GROUND_TRUTH_CSV, newline="") as f:
        return list(csv.DictReader(f))


def load_marks(clip):
    """Marks already saved for this clip, so you see them when you open it again."""
    marks = {"start": None, "top": None, "land": None}
    for row in read_ground_truth():
        if row.get("clip") == clip:
            for key in marks:
                value = row.get(f"{key}_frame", "")
                marks[key] = int(value) if value.strip() else None
    return marks


def save_marks(clip, marks):
    """Write this clip's row, replacing an older row for the same clip."""
    rows = [row for row in read_ground_truth() if row.get("clip") != clip]
    rows.append({
        "clip": clip,
        "outcome": outcome_from_name(clip),
        "start_frame": marks["start"] or "",
        "top_frame": marks["top"] or "",
        "land_frame": marks["land"] or "",
    })
    GROUND_TRUTH_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(GROUND_TRUTH_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=GROUND_TRUTH_HEADER, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def put_text(image, text, y, colour=(0, 255, 0)):
    """Text with a dark outline so it's readable on any background."""
    cv2.putText(image, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(image, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2, cv2.LINE_AA)


def draw_info(shown, frame_no, total, fps, paused, speed, marks, is_file):
    """Frame / time / state on the first line, the marks on the second."""
    of_total = f"/{total}" if total > 0 else ""
    state = "PAUSED" if paused else "playing"
    put_text(shown, f"Frame {frame_no}{of_total}   {(frame_no - 1) / fps:.2f}s   {state}   {speed:g}x", 30)
    if is_file:
        def fmt(value):
            return str(value) if value else "-"
        here = [name.upper() for name, value in marks.items() if value == frame_no]
        text = f"start {fmt(marks['start'])}   top {fmt(marks['top'])}   land {fmt(marks['land'])}"
        if here:
            text += "   <- " + "/".join(here)
        put_text(shown, text, 60, (0, 255, 255))


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main():
    # 1. Choose the source: a file path if given, otherwise webcam 0
    source = sys.argv[1] if len(sys.argv) > 1 else 0    # In OpenCV, 0 means the first webcam
    is_file = source != 0
    if is_file and not Path(source).exists():
        sys.exit(f"File not found: {source}")

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        sys.exit(f"OpenCV couldn't open: {source}")

    # 2. Print the video's details
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30              # webcams sometimes report 0 fps
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if is_file else 0
    print(f"Source:         {source}")
    print(f"Resolution:     {width} x {height}")
    print(f"FPS:            {fps:.1f}")
    if total > 0:
        print(f"Frames:         {total} (~{total / fps:.1f} s)")

    clip = clip_name(source) if is_file else "webcam"
    marks = load_marks(clip) if is_file else {"start": None, "top": None, "land": None}
    if is_file and any(marks.values()):
        print(f"Saved marks for {clip}: {marks}")
    print("Keys: space pause | Left/Right 1 frame | Up/Down 10 frames | Home/End | + - speed")
    print("      s save still | 1/2/3 mark start/top/land | c clear | w write marks | k key code | q quit")

    paused = False
    speed_index = SPEEDS.index(1)
    frame = None
    frame_no = 0                       # number of the frame on screen (1 = first frame)
    show_next_key = False

    def go_to(number):
        """Show frame `number` (1-based). Returns True if it worked."""
        nonlocal frame, frame_no
        number = max(1, min(number, total)) if total > 0 else max(1, number)
        cap.set(cv2.CAP_PROP_POS_FRAMES, number - 1)        # OpenCV counts from 0
        ok, new_frame = cap.read()
        if ok:
            frame, frame_no = new_frame, number
        return ok

    def step(amount):
        """Move `amount` frames (negative = back) and pause."""
        nonlocal paused, frame, frame_no
        if not is_file:
            print("Frame stepping only works on video files, not the webcam.")
            return
        paused = True
        if amount == 1:                 # forward 1: just read the next frame (fast)
            ok, new_frame = cap.read()
            if ok:
                frame, frame_no = new_frame, frame_no + 1
        else:                           # anything else: jump to that frame number
            go_to(frame_no + amount)

    # 3. Read and show frames one at a time
    while True:
        if not paused:
            ok, new_frame = cap.read()
            if not ok:
                if frame is None:
                    sys.exit("Couldn't read any frames.")
                print("End of video (paused on the last frame - q to quit).")
                paused = True
            else:
                frame, frame_no = new_frame, frame_no + 1

        # Resize for display only (the original frame is kept for saving)
        h, w = frame.shape[:2]
        scale = min(1.0, MAX_WINDOW_HEIGHT / h)
        shown = cv2.resize(frame, (int(w * scale), int(h * scale)))
        draw_info(shown, frame_no, total, fps, paused, SPEEDS[speed_index], marks, is_file)
        cv2.imshow(WINDOW, shown)

        delay = max(1, int(1000 / (fps * SPEEDS[speed_index])))
        key, ctrl, raw = read_key(0 if paused else delay)

        if show_next_key and key is not None:
            print(describe(key, ctrl, raw))
            show_next_key = False
            continue

        if key in ("q", "esc"):
            break
        elif key == " ":
            paused = not paused
        elif key in ("right", "left"):
            amount = 10 if ctrl else 1
            step(amount if key == "right" else -amount)
        elif key in ("d", "a"):
            step(1 if key == "d" else -1)
        elif key in ("up", "D"):
            step(10)
        elif key in ("down", "A"):
            step(-10)
        elif key in ("home", "0") and is_file:
            paused = True
            go_to(1)
        elif key == "end" and is_file:
            paused = True
            go_to(total)
        elif key in ("+", "="):
            speed_index = min(speed_index + 1, len(SPEEDS) - 1)
            print(f"Speed {SPEEDS[speed_index]:g}x")
        elif key in ("-", "_"):
            speed_index = max(speed_index - 1, 0)
            print(f"Speed {SPEEDS[speed_index]:g}x")
        elif key == "s":
            STILLS_DIR.mkdir(parents=True, exist_ok=True)
            out = STILLS_DIR / f"{clip}_f{frame_no:05d}.jpg"
            cv2.imwrite(str(out), frame)
            print(f"Saved {out.name}")
        elif key in ("1", "2", "3") and is_file:
            name = {"1": "start", "2": "top", "3": "land"}[key]
            marks[name] = frame_no
            print(f"Marked {name.upper()} = frame {frame_no}")
        elif key == "c" and is_file:
            marks = {"start": None, "top": None, "land": None}
            print("Marks cleared (press w to save that)")
        elif key == "w" and is_file:
            save_marks(clip, marks)
            print(f"Saved to {GROUND_TRUTH_CSV.name}: {clip}, {outcome_from_name(clip)}, "
                  f"start {marks['start']}, top {marks['top']}, land {marks['land']}")
            if outcome_from_name(clip) == "topped" and not marks["top"]:
                print("  Note: this clip is a 'topped' climb but has no TOP frame marked.")
        elif key == "k":
            show_next_key = True
            print("Press any key to see its code...")

        # Stop if the window was closed with the X button
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()           # Closes the video file or frees up the webcam
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
