"""
PixelsToArmature.py

Stage 1: video -> YOLO-Pose -> 2D skeleton (x, y, confidence) per frame.

Pick a video, track one person, save their joints for every frame.
YOLO's joints are converted into armature joints (hips, spine, neck, head,
arms, legs) that map straight onto Blender bones.

Outputs (in "<video name>_2d_skeleton"):
    armature_2d.npy    armature joints (frames, 17, 3)  <- use this for Blender
    armature_2d.json   armature joints + bone list + video info
    keypoints_2d.npy   raw YOLO joints (frames, 17, 3)
    keypoints_2d.json  raw YOLO joints + video info
    keypoints_2d.csv   raw YOLO joints as a table
    annotated.mp4      video with armature drawn on

Run:
    python PixelsToArmature.py
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# Pose model (n = fastest, s = fast, m = balanced, x = accurate)
MODEL_NAME = "yolo26s-pose.pt"

IMG_SIZE = 640               # model input size (lower = faster, e.g. 480)
PERSON_CONFIDENCE = 0.40     # min confidence to count as a person
SHOW_PREVIEW = True          # show live window (Q to stop)
PREVIEW_WIDTH = 960          # preview window width (smaller = faster)
SAVE_ANNOTATED_VIDEO = True  # save video with skeleton

# Allowed video types
VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi", ".mkv", ".m4v", ".wmv", ".webm", ".mpg", ".mpeg")

# Joint names (COCO order)
COCO_KEYPOINTS = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

# Joint pairs to draw as bones
COCO_BONES = [
    (0, 1), (0, 2), (1, 3), (2, 4),                    # head
    (5, 6), (5, 11), (6, 12), (11, 12),                # torso
    (5, 7), (7, 9), (6, 8), (8, 10),                   # arms
    (11, 13), (13, 15), (12, 14), (14, 16),            # legs
]

NUM_JOINTS = len(COCO_KEYPOINTS)

# Armature joints (Human3.6M order - same as MotionBERT uses for 2D -> 3D)
ARMATURE_JOINTS = [
    "hips", "right_hip", "right_knee", "right_ankle",
    "left_hip", "left_knee", "left_ankle",
    "spine", "neck", "nose", "head",
    "left_shoulder", "left_elbow", "left_wrist",
    "right_shoulder", "right_elbow", "right_wrist",
]

# Parent of each armature joint (-1 = root)
ARMATURE_PARENTS = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 9, 8, 11, 12, 8, 14, 15]

# Blender bones: name -> (start joint, end joint, parent bone)
# .L / .R names let Blender mirror the rig
BLENDER_BONES = {
    "hips":        (0, 7, None),
    "spine":       (7, 8, "hips"),
    "neck":        (8, 9, "spine"),
    "head":        (9, 10, "neck"),
    "shoulder.L":  (8, 11, "spine"),
    "upper_arm.L": (11, 12, "shoulder.L"),
    "forearm.L":   (12, 13, "upper_arm.L"),
    "shoulder.R":  (8, 14, "spine"),
    "upper_arm.R": (14, 15, "shoulder.R"),
    "forearm.R":   (15, 16, "upper_arm.R"),
    "pelvis.L":    (0, 4, "hips"),
    "thigh.L":     (4, 5, "pelvis.L"),
    "shin.L":      (5, 6, "thigh.L"),
    "pelvis.R":    (0, 1, "hips"),
    "thigh.R":     (1, 2, "pelvis.R"),
    "shin.R":      (2, 3, "thigh.R"),
}

# Bones to draw on the video
ARMATURE_BONES = [(a, b) for a, b, _ in BLENDER_BONES.values()]


# ---------------------------------------------------------------------------
# 1. Pick a video
# ---------------------------------------------------------------------------

def select_video_file() -> Path | None:
    """Open a file window and return the chosen video."""
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox
    except ImportError:
        print("tkinter is not installed, so the file dialog cannot be opened.\n"
              "Linux: sudo apt install python3-tk")
        return None

    root = tk.Tk()
    root.withdraw()                    # hide blank window
    root.attributes("-topmost", True)  # keep dialog on top

    patterns = " ".join(f"*{ext}" for ext in VIDEO_EXTENSIONS)
    while True:
        filename = filedialog.askopenfilename(
            title="Select a pre-recorded video for motion capture",
            filetypes=[("Video files", patterns), ("All files", "*.*")],
        )
        if not filename:            # cancelled
            root.destroy()
            return None

        path = Path(filename)
        problem = validate_video(path)
        if problem is None:
            root.destroy()
            return path

        # Bad file - ask to try again
        retry = messagebox.askretrycancel("Unsupported file", f"{path.name}\n\n{problem}")
        if not retry:
            root.destroy()
            return None


def validate_video(path: Path) -> str | None:
    """Check the video can be read. Returns None if OK, else the problem."""
    if not path.is_file():
        return "The file does not exist."
    if path.suffix.lower() not in VIDEO_EXTENSIONS:
        return f"Please choose a video file ({', '.join(VIDEO_EXTENSIONS)})."

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return "OpenCV could not open this video. It may be corrupt or use an unsupported codec."
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, _ = cap.read()
        if not ok or frame_count <= 0:
            return "The video contains no readable frames."
    finally:
        cap.release()
    return None


# ---------------------------------------------------------------------------
# 2. Follow one person
# ---------------------------------------------------------------------------

@dataclass
class PerformerSelector:
    """
    Sticks to one person for the whole video.
    Starts with the biggest person; if lost, picks whoever is nearest.
    """
    locked_id: int | None = None
    last_center: np.ndarray | None = None
    switches: int = field(default=0)

    def choose(self, boxes_xyxy: np.ndarray, ids: np.ndarray | None) -> int | None:
        """Return which detection is the performer, or None."""
        if len(boxes_xyxy) == 0:
            return None

        centers = np.column_stack(((boxes_xyxy[:, 0] + boxes_xyxy[:, 2]) / 2,
                                   (boxes_xyxy[:, 1] + boxes_xyxy[:, 3]) / 2))
        areas = (boxes_xyxy[:, 2] - boxes_xyxy[:, 0]) * (boxes_xyxy[:, 3] - boxes_xyxy[:, 1])

        # Same ID as last frame
        if ids is not None and self.locked_id is not None:
            matches = np.where(ids == self.locked_id)[0]
            if len(matches):
                idx = int(matches[0])
                self.last_center = centers[idx]
                return idx

        # First frame: biggest person. Otherwise: nearest person.
        if self.last_center is None:
            idx = int(np.argmax(areas))
        else:
            idx = int(np.argmin(np.linalg.norm(centers - self.last_center, axis=1)))
            self.switches += 1

        if ids is not None:
            self.locked_id = int(ids[idx])
        self.last_center = centers[idx]
        return idx


# ---------------------------------------------------------------------------
# 3. Run YOLO-Pose
# ---------------------------------------------------------------------------

def coco_to_armature(kpts: np.ndarray) -> np.ndarray:
    """
    Convert YOLO joints (..., 17, 3) to armature joints (..., 17, 3).
    Hips, spine, neck and head are worked out from nearby joints.
    Missing joints stay missing (NaN, confidence 0).
    """
    def mid(a, b):
        p = (kpts[..., a, :2] + kpts[..., b, :2]) / 2
        c = np.minimum(kpts[..., a, 2], kpts[..., b, 2])  # trust the weaker joint
        return np.concatenate([p, c[..., None]], axis=-1)

    out = np.empty(kpts.shape, dtype=np.float32)
    out[..., 0, :] = mid(11, 12)                 # hips = between hips
    out[..., 1, :] = kpts[..., 12, :]            # right hip
    out[..., 2, :] = kpts[..., 14, :]            # right knee
    out[..., 3, :] = kpts[..., 16, :]            # right ankle
    out[..., 4, :] = kpts[..., 11, :]            # left hip
    out[..., 5, :] = kpts[..., 13, :]            # left knee
    out[..., 6, :] = kpts[..., 15, :]            # left ankle
    out[..., 8, :] = mid(5, 6)                   # neck = between shoulders
    hips, neck = out[..., 0, :], out[..., 8, :]
    out[..., 7, :2] = (hips[..., :2] + neck[..., :2]) / 2           # spine = hips to neck
    out[..., 7, 2] = np.minimum(hips[..., 2], neck[..., 2])
    out[..., 9, :] = kpts[..., 0, :]             # nose
    out[..., 10, :] = mid(1, 2)                  # head = between eyes
    out[..., 11, :] = kpts[..., 5, :]            # left shoulder
    out[..., 12, :] = kpts[..., 7, :]            # left elbow
    out[..., 13, :] = kpts[..., 9, :]            # left wrist
    out[..., 14, :] = kpts[..., 6, :]            # right shoulder
    out[..., 15, :] = kpts[..., 8, :]            # right elbow
    out[..., 16, :] = kpts[..., 10, :]           # right wrist
    return out


def draw_skeleton(frame: np.ndarray, kpts: np.ndarray, bones=ARMATURE_BONES,
                  min_conf: float = 0.3) -> None:
    """Draw bones and joints on the frame."""
    for a, b in bones:
        if kpts[a, 2] >= min_conf and kpts[b, 2] >= min_conf:
            pa = tuple(int(v) for v in kpts[a, :2])
            pb = tuple(int(v) for v in kpts[b, :2])
            cv2.line(frame, pa, pb, (0, 255, 255), 2, cv2.LINE_AA)
    for x, y, c in kpts:
        if c >= min_conf:
            cv2.circle(frame, (int(x), int(y)), 4, (0, 0, 255), -1, cv2.LINE_AA)


def extract_2d_skeleton(video_path: Path, output_dir: Path) -> dict:
    """Get the 2D skeleton from every frame and save it."""
    import torch
    from ultralytics import YOLO  # loaded here so the file window opens fast

    output_dir.mkdir(parents=True, exist_ok=True)

    # Use the GPU if there is one
    if torch.cuda.is_available():
        device, device_name = 0, torch.cuda.get_device_name(0)
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device, device_name = "mps", "Apple GPU"
    else:
        device, device_name = "cpu", "CPU"

    # Half precision = faster on NVIDIA (setting name depends on Ultralytics version)
    from ultralytics.cfg import DEFAULT_CFG_DICT
    precision = {}
    if device == 0:
        precision = {"quantize": 16} if "quantize" in DEFAULT_CFG_DICT else {"half": True}

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"\nVideo     : {video_path.name}")
    print(f"Resolution: {width} x {height} @ {fps:.2f} fps, ~{total_frames} frames")
    print(f"Model     : {MODEL_NAME} (input {IMG_SIZE}px)")
    print(f"Device    : {device_name}\n")
    if device == "cpu":
        print("Running on CPU. For a big speed-up, install CUDA PyTorch from pytorch.org.\n")

    model = YOLO(MODEL_NAME)
    selector = PerformerSelector()

    writer = None
    if SAVE_ANNOTATED_VIDEO:
        writer = cv2.VideoWriter(str(output_dir / "annotated.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    preview = SHOW_PREVIEW
    all_keypoints: list[np.ndarray] = []
    timestamps: list[float] = []
    frames_with_person = 0
    start = time.perf_counter()
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # Detect people (persist keeps IDs between frames)
        result = model.track(frame, persist=True, conf=PERSON_CONFIDENCE,
                             classes=[0], imgsz=IMG_SIZE, device=device,
                             verbose=False, **precision)[0]

        # Default: empty frame
        frame_kpts = np.full((NUM_JOINTS, 3), np.nan, dtype=np.float32)
        frame_kpts[:, 2] = 0.0

        if result.keypoints is not None and result.boxes is not None and len(result.boxes):
            boxes = result.boxes.xyxy.cpu().numpy()
            ids = result.boxes.id.cpu().numpy().astype(int) if result.boxes.id is not None else None
            idx = selector.choose(boxes, ids)
            if idx is not None:
                xy = result.keypoints.xy[idx].cpu().numpy()
                conf = (result.keypoints.conf[idx].cpu().numpy()
                        if result.keypoints.conf is not None else np.ones(NUM_JOINTS))
                frame_kpts = np.column_stack((xy, conf)).astype(np.float32)
                # Unseen joints -> missing
                frame_kpts[conf <= 0, :2] = np.nan
                frames_with_person += 1

        all_keypoints.append(frame_kpts)
        timestamps.append(frame_idx / fps)

        # Draw, save and show
        if writer is not None or preview:
            draw_skeleton(frame, np.nan_to_num(coco_to_armature(frame_kpts)))
            cv2.putText(frame, f"frame {frame_idx}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            if writer is not None:
                writer.write(frame)
            if preview:
                try:
                    # Shrink big frames for the preview only
                    shown = frame
                    if width > PREVIEW_WIDTH:
                        shown = cv2.resize(frame, (PREVIEW_WIDTH, int(height * PREVIEW_WIDTH / width)))
                    cv2.imshow("YOLO-Pose 2D skeleton (Q to stop)", shown)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                        print("\nStopped early by user.")
                        break
                except cv2.error:
                    preview = False  # no screen

        # Progress
        frame_idx += 1
        if frame_idx % 25 == 0 or frame_idx == total_frames:
            pct = 100 * frame_idx / total_frames if total_frames else 0
            speed = frame_idx / (time.perf_counter() - start)
            print(f"\rProcessing frame {frame_idx}/{total_frames} ({pct:5.1f}%) "
                  f"at {speed:4.1f} fps", end="", flush=True)

    elapsed = time.perf_counter() - start
    cap.release()
    if writer is not None:
        writer.release()
    if SHOW_PREVIEW:
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass

    keypoints = (np.stack(all_keypoints) if all_keypoints
                 else np.zeros((0, NUM_JOINTS, 3), dtype=np.float32))

    # Stats for evaluation
    valid_conf = keypoints[..., 2][keypoints[..., 2] > 0]
    stats = {
        "frames_processed": int(len(keypoints)),
        "frames_with_performer": int(frames_with_person),
        "detection_rate": round(frames_with_person / max(len(keypoints), 1), 4),
        "mean_keypoint_confidence": round(float(valid_conf.mean()), 4) if valid_conf.size else 0.0,
        "per_joint_mean_confidence": {
            name: round(float(keypoints[:, j, 2].mean()), 4) if len(keypoints) else 0.0
            for j, name in enumerate(COCO_KEYPOINTS)
        },
        "performer_switches": selector.switches,
        "processing_seconds": round(elapsed, 2),
        "processing_fps": round(len(keypoints) / elapsed, 2) if elapsed > 0 else 0.0,
    }

    save_outputs(keypoints, timestamps, video_path, output_dir,
                 fps, width, height, stats)
    return stats


# ---------------------------------------------------------------------------
# 4. Save results
# ---------------------------------------------------------------------------

def save_outputs(keypoints: np.ndarray, timestamps: list[float], video_path: Path,
                 output_dir: Path, fps: float, width: int, height: int, stats: dict) -> None:
    # Armature files (for the next stages and Blender)
    armature = coco_to_armature(keypoints)
    np.save(output_dir / "armature_2d.npy", armature)

    arm_frames = []
    for i, (kp, t) in enumerate(zip(armature, timestamps)):
        arm_frames.append({
            "frame": i,
            "time_s": round(t, 4),
            "joints": {
                name: None if np.isnan(x) else [round(float(x), 2), round(float(y), 2), round(float(c), 4)]
                for name, (x, y, c) in zip(ARMATURE_JOINTS, kp)
            },
        })
    arm_data = {
        "source_video": video_path.name,
        "fps": fps,
        "width": width,
        "height": height,
        "joint_format": "Human3.6M-17 (MotionBERT input)",
        "joint_names": ARMATURE_JOINTS,
        "joint_parents": ARMATURE_PARENTS,
        "blender_bones": {
            name: {"head": ARMATURE_JOINTS[a], "tail": ARMATURE_JOINTS[b], "parent": parent}
            for name, (a, b, parent) in BLENDER_BONES.items()
        },
        "coordinate_system": "pixels, origin top-left, x right, y down",
        "frames": arm_frames,
    }
    with open(output_dir / "armature_2d.json", "w", encoding="utf-8") as f:
        json.dump(arm_data, f, indent=1)

    # Raw YOLO joints
    np.save(output_dir / "keypoints_2d.npy", keypoints)

    # JSON file (joints + video info)
    frames = []
    for i, (kp, t) in enumerate(zip(keypoints, timestamps)):
        frames.append({
            "frame": i,
            "time_s": round(t, 4),
            "keypoints": [
                None if np.isnan(x) else [round(float(x), 2), round(float(y), 2), round(float(c), 4)]
                for x, y, c in kp
            ],
        })
    data = {
        "source_video": video_path.name,
        "model": MODEL_NAME,
        "fps": fps,
        "width": width,
        "height": height,
        "keypoint_format": "COCO-17",
        "keypoint_names": COCO_KEYPOINTS,
        "bones": COCO_BONES,
        "coordinate_system": "pixels, origin top-left, x right, y down",
        "stats": stats,
        "frames": frames,
    }
    with open(output_dir / "keypoints_2d.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)

    # CSV file (one row per frame)
    with open(output_dir / "keypoints_2d.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = ["frame", "time_s"]
        for name in COCO_KEYPOINTS:
            header += [f"{name}_x", f"{name}_y", f"{name}_conf"]
        w.writerow(header)
        for i, (kp, t) in enumerate(zip(keypoints, timestamps)):
            row = [i, round(t, 4)]
            for x, y, c in kp:
                row += ["" if np.isnan(x) else round(float(x), 2),
                        "" if np.isnan(y) else round(float(y), 2),
                        round(float(c), 4)]
            w.writerow(row)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("Low-cost motion capture - Stage 1: 2D skeleton extraction (YOLO-Pose)")
    print("Please choose a pre-recorded video in the file window...")

    video_path = select_video_file()
    if video_path is None:
        print("No video selected.")
        return

    output_dir = video_path.with_name(f"{video_path.stem}_2d_skeleton")
    stats = extract_2d_skeleton(video_path, output_dir)

    print("\n\nDone.")
    print(f"  Frames processed      : {stats['frames_processed']}")
    print(f"  Performer detected in : {stats['frames_with_performer']} "
          f"({stats['detection_rate'] * 100:.1f}%)")
    print(f"  Mean joint confidence : {stats['mean_keypoint_confidence']:.3f}")
    print(f"  Processing speed      : {stats['processing_fps']:.1f} fps")
    print(f"  Output folder         : {output_dir}")


if __name__ == "__main__":
    main()
