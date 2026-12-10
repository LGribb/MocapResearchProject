from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# MotionBERT folder (None = look next to this file, else ask)
MOTIONBERT_DIR = None

# Model (the "global" lite model keeps the person's movement around the scene)
CONFIG_FILE = "configs/pose3d/MB_ft_h36m_global_lite.yaml"
CHECKPOINT_FILE = "checkpoint/pose3d/FT_MB_lite_MB_ft_h36m_global_lite/best_epoch.bin"
CHECKPOINT_URL = ("https://huggingface.co/walterzhu/MotionBERT/resolve/main/"
                  "checkpoint/pose3d/FT_MB_lite_MB_ft_h36m_global_lite/best_epoch.bin")

CLIP_LEN = 243               # frames MotionBERT looks at in one go
OVERLAP = 27                 # frames shared between clips (for smooth joins)
PERFORMER_HEIGHT_M = 1.75    # default height for scaling (optional: set real height for exact travel distance)
SAVE_PREVIEW_VIDEO = True    # save preview_3d.mp4

# Armature joints (same order as PixelsToArmature.py)
ARMATURE_JOINTS = [
    "hips", "right_hip", "right_knee", "right_ankle",
    "left_hip", "left_knee", "left_ankle",
    "spine", "neck", "nose", "head",
    "left_shoulder", "left_elbow", "left_wrist",
    "right_shoulder", "right_elbow", "right_wrist",
]
ARMATURE_PARENTS = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 9, 8, 11, 12, 8, 14, 15]

# Blender bones: name -> (start joint, end joint, parent bone)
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

# Left/right joints (for the flip trick)
LEFT_JOINTS = [4, 5, 6, 11, 12, 13]
RIGHT_JOINTS = [1, 2, 3, 14, 15, 16]


# ---------------------------------------------------------------------------
# 1. Pick files
# ---------------------------------------------------------------------------

def find_input() -> Path | None:
    """
    Find the 2D file automatically:
      1. the last output of PixelsToArmature.py (last_run.json)
      2. else the newest armature_2d file in this folder
      3. else ask with a file window
    A smoothed file is used if there is one.
    """
    here = Path(__file__).resolve().parent

    def newest_in(folder: Path) -> Path | None:
        files = [p for p in folder.glob("armature_2d*.npy") if p.is_file()]
        return max(files, key=lambda p: p.stat().st_mtime) if files else None

    # 1. Last run
    last_run = here / "last_run.json"
    if last_run.is_file():
        try:
            with open(last_run, encoding="utf-8") as f:
                found = newest_in(Path(json.load(f)["output_dir"]))
            if found:
                return found
        except (OSError, KeyError, ValueError):
            pass

    # 2. Search this folder
    files = [p for p in here.rglob("armature_2d*.npy") if "MotionBERT" not in p.parts]
    if files:
        return max(files, key=lambda p: p.stat().st_mtime)

    # 3. Ask
    print("No 2D file found automatically - please choose one.")
    return ask_for_file()


def ask_for_file() -> Path | None:
    """Open a file window and return the chosen 2D armature file."""
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    filename = filedialog.askopenfilename(
        title="Select armature_2d.npy (from PixelsToArmature.py)",
        filetypes=[("2D armature", "*.npy"), ("All files", "*.*")],
    )
    root.destroy()
    return Path(filename) if filename else None


def find_motionbert() -> Path | None:
    """Find the MotionBERT folder, asking the user if needed."""
    candidates = []
    if MOTIONBERT_DIR:
        candidates.append(Path(MOTIONBERT_DIR))
    here = Path(__file__).resolve().parent
    candidates += [here / "MotionBERT", here.parent / "MotionBERT"]

    for c in candidates:
        if (c / "lib" / "model" / "DSTformer.py").is_file():
            return c

    # Not found - ask
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    folder = filedialog.askdirectory(title="Select the MotionBERT folder")
    root.destroy()
    if folder and (Path(folder) / "lib" / "model" / "DSTformer.py").is_file():
        return Path(folder)
    return None


def load_metadata(npy_path: Path) -> dict:
    """Read video size and fps from armature_2d.json in the same folder."""
    json_path = npy_path.parent / "armature_2d.json"
    if not json_path.is_file():
        raise FileNotFoundError(f"Could not find {json_path.name} next to {npy_path.name}")
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    return {"width": data["width"], "height": data["height"],
            "fps": data["fps"], "source_video": data.get("source_video", "")}


# ---------------------------------------------------------------------------
# 2. Prepare the 2D joints
# ---------------------------------------------------------------------------

def fill_gaps(joints: np.ndarray) -> tuple[np.ndarray, int]:
    """
    Fill missing joints by drawing a straight line between known positions.
    Filled joints keep confidence 0 so the model knows they are guesses.
    """
    out = joints.copy()
    frames = np.arange(len(out))
    filled = 0
    for j in range(out.shape[1]):
        known = ~np.isnan(out[:, j, 0])
        if not known.any():
            raise ValueError(f"Joint '{ARMATURE_JOINTS[j]}' was never detected - cannot make 3D.")
        missing = ~known
        filled += int(missing.sum())
        for axis in (0, 1):
            out[missing, j, axis] = np.interp(frames[missing], frames[known], out[known, j, axis])
        out[missing, j, 2] = 0.0
    return out, filled


def normalise(joints: np.ndarray, width: int, height: int) -> np.ndarray:
    """Pixels -> MotionBERT range (centre of video = 0, edges about -1..1)."""
    out = joints.copy()
    scale = min(width, height) / 2.0
    out[..., :2] = (out[..., :2] - np.array([width, height]) / 2.0) / scale
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Run MotionBERT
# ---------------------------------------------------------------------------

def load_model(mb_dir: Path):
    """Build MotionBERT and load its weights."""
    import sys
    import torch

    sys.path.insert(0, str(mb_dir))
    from lib.utils.tools import get_config
    from lib.utils.learning import load_backbone

    args = get_config(str(mb_dir / CONFIG_FILE))
    model = load_backbone(args)

    # Download weights if missing
    ckpt = mb_dir / CHECKPOINT_FILE
    if not ckpt.is_file():
        print("Downloading MotionBERT weights (~64 MB)...")
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        tmp = ckpt.with_suffix(".part")
        urllib.request.urlretrieve(CHECKPOINT_URL, tmp)
        tmp.rename(ckpt)

    # Official checkpoint stores more than tensors, so full loading is needed
    state = torch.load(ckpt, map_location="cpu", weights_only=False)["model_pos"]
    state = {k.removeprefix("module."): v for k, v in state.items()}  # saved with DataParallel
    model.load_state_dict(state, strict=True)

    if torch.cuda.is_available():
        device, name = "cuda", torch.cuda.get_device_name(0)
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device, name = "mps", "Apple GPU"
    else:
        device, name = "cpu", "CPU"
    model = model.to(device).eval()
    return model, args, device, name


def predict_clip(model, clip: np.ndarray, args, device: str) -> np.ndarray:
    """Run MotionBERT on one clip (frames, 17, 3) -> (frames, 17, 3)."""
    import torch

    x = torch.from_numpy(clip)[None].to(device)
    if args.no_conf:
        x = x[..., :2]
    with torch.no_grad():
        pred = model(x)
        if args.flip:
            # Also run on a mirrored copy and average (more accurate)
            xf = x.clone()
            xf[..., 0] *= -1
            xf[..., LEFT_JOINTS + RIGHT_JOINTS, :] = xf[..., RIGHT_JOINTS + LEFT_JOINTS, :]
            pf = model(xf)
            pf[..., 0] *= -1
            pf[..., LEFT_JOINTS + RIGHT_JOINTS, :] = pf[..., RIGHT_JOINTS + LEFT_JOINTS, :]
            pred = (pred + pf) / 2
    return pred[0].cpu().numpy()


def lift_sequence(model, joints: np.ndarray, args, device: str) -> np.ndarray:
    """
    Run MotionBERT over the whole video in overlapping clips.
    Clips are blended where they overlap so there are no jumps.
    """
    total = len(joints)
    if total <= CLIP_LEN:
        return predict_clip(model, joints, args, device)

    step = CLIP_LEN - OVERLAP
    starts = list(range(0, total - CLIP_LEN + 1, step))
    if starts[-1] + CLIP_LEN < total:
        starts.append(total - CLIP_LEN)  # last clip ends at the last frame

    result = np.zeros((total, joints.shape[1], 3), dtype=np.float32)
    done = 0  # frames already filled
    for n, s in enumerate(starts):
        pred = predict_clip(model, joints[s:s + CLIP_LEN], args, device)
        if n == 0:
            result[:CLIP_LEN] = pred
            done = CLIP_LEN
        else:
            shared = done - s  # frames this clip shares with the result so far
            # Depth is relative to each clip's first frame - line it up
            pred[..., 2] += np.mean(result[s:done, 0, 2] - pred[:shared, 0, 2])
            # Fade from old clip to new clip across the shared frames
            w = np.linspace(0, 1, shared, dtype=np.float32)[:, None, None]
            result[s:done] = (1 - w) * result[s:done] + w * pred[:shared]
            result[done:s + CLIP_LEN] = pred[shared:]
            done = s + CLIP_LEN
        print(f"\rLifting clip {n + 1}/{len(starts)}", end="", flush=True)
    print()
    return result


# ---------------------------------------------------------------------------
# 4. Convert to Blender
# ---------------------------------------------------------------------------

def to_blender(camera: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Camera space (x right, y down, z away) -> Blender (X right, Y away, Z up).
    Scaled to metres using leg length, feet put on the floor.
    """
    b = np.stack([camera[..., 0], camera[..., 2], -camera[..., 1]], axis=-1)

    # Scale: hip-to-ankle is about 49% of body height
    def length(a, c):
        return np.linalg.norm(b[:, a] - b[:, c], axis=-1)
    leg = (length(1, 2) + length(2, 3) + length(4, 5) + length(5, 6)) / 2
    scale = 0.49 * PERFORMER_HEIGHT_M / float(np.median(leg))
    b *= scale

    # Start at the origin, ankles on the floor (ankle ~8 cm above ground)
    b[..., 0] -= b[0, 0, 0]
    b[..., 1] -= b[0, 0, 1]
    b[..., 2] -= np.percentile(b[:, [3, 6], 2], 5) - 0.08
    return b.astype(np.float32), scale


def bone_stats(joints: np.ndarray) -> dict:
    """
    Bone length steadiness (real bones don't change length).
    Lower % = more believable 3D.
    """
    stats = {}
    for name, (a, b, _) in BLENDER_BONES.items():
        lengths = np.linalg.norm(joints[:, a] - joints[:, b], axis=-1)
        mean = float(lengths.mean())
        stats[name] = {"mean_length_m": round(mean, 4),
                       "variation_percent": round(100 * float(lengths.std()) / mean, 2) if mean else 0.0}
    return stats


# ---------------------------------------------------------------------------
# 5. Preview video
# ---------------------------------------------------------------------------

def save_preview(joints: np.ndarray, path: Path, fps: float, size: int = 480) -> None:
    """Draw front view (X-Z) and side view (Y-Z) next to each other."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (size * 2, size))
    centre = np.median(joints[:, 0], axis=0)
    half = max(1.2, float(np.abs(joints - centre).max()) * 1.1)  # metres shown each side

    def to_px(h, v, h_centre):
        return (int(size / 2 + (h - h_centre) / half * size / 2),
                int(size - 20 - v / (2 * half) * (size - 40)))

    for frame in joints:
        img = np.full((size, size * 2, 3), 30, np.uint8)
        for view, (h_axis, label) in enumerate([(0, "Front (X)"), (1, "Side (Y)")]):
            ox = view * size
            cv2.line(img, (ox, size - 20), (ox + size, size - 20), (90, 90, 90), 1)  # floor
            cv2.putText(img, label, (ox + 10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            cv2.putText(img, "blue = left, orange = right", (ox + 10, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
            for a, b, _ in BLENDER_BONES.values():
                pa = to_px(frame[a, h_axis], frame[a, 2], centre[h_axis])
                pb = to_px(frame[b, h_axis], frame[b, 2], centre[h_axis])
                colour = (255, 160, 60) if b in LEFT_JOINTS else (60, 160, 255) if b in RIGHT_JOINTS else (0, 255, 255)
                cv2.line(img, (pa[0] + ox, pa[1]), (pb[0] + ox, pb[1]), colour, 2, cv2.LINE_AA)
        writer.write(img)
    writer.release()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("Low-cost motion capture - Stage 3: 2D -> 3D (MotionBERT)")

    npy_path = find_input()
    if npy_path is None:
        print("No file selected.")
        return

    mb_dir = find_motionbert()
    if mb_dir is None:
        print("MotionBERT folder not found. Clone it with:\n"
              "  git clone https://github.com/Walter0807/MotionBERT")
        return

    meta = load_metadata(npy_path)
    joints_2d = np.load(npy_path).astype(np.float32)
    if joints_2d.ndim != 3 or joints_2d.shape[1:] != (17, 3):
        print(f"Expected shape (frames, 17, 3), got {joints_2d.shape}.")
        return

    print(f"\nInput     : {npy_path.parent.name}/{npy_path.name} ({len(joints_2d)} frames)")
    print(f"Video     : {meta['width']} x {meta['height']} @ {meta['fps']:.2f} fps")

    model, args, device, device_name = load_model(mb_dir)
    print(f"Device    : {device_name}\n")

    start = time.perf_counter()
    filled_2d, filled_count = fill_gaps(joints_2d)
    model_input = normalise(filled_2d, meta["width"], meta["height"])
    camera_3d = lift_sequence(model, model_input, args, device)
    blender_3d, scale = to_blender(camera_3d)
    elapsed = time.perf_counter() - start

    # Save
    out_dir = npy_path.parent
    np.save(out_dir / "armature_3d_camera.npy", camera_3d)
    np.save(out_dir / "armature_3d.npy", blender_3d)

    stats = {
        "frames": int(len(blender_3d)),
        "joints_filled": filled_count,
        "joints_filled_percent": round(100 * filled_count / blender_3d[..., 0].size, 2),
        "scale_to_metres": round(scale, 4),
        "processing_seconds": round(elapsed, 2),
        "processing_fps": round(len(blender_3d) / elapsed, 2) if elapsed > 0 else 0.0,
        "bone_lengths": bone_stats(blender_3d),
    }
    data = {
        "source_video": meta["source_video"],
        "source_2d": npy_path.name,
        "fps": meta["fps"],
        "model": Path(CHECKPOINT_FILE).parent.name,
        "units": "metres",
        "coordinate_system": "Blender: X right, Y away from camera, Z up",
        "joint_names": ARMATURE_JOINTS,
        "joint_parents": ARMATURE_PARENTS,
        "blender_bones": {
            name: {"head": ARMATURE_JOINTS[a], "tail": ARMATURE_JOINTS[b], "parent": parent}
            for name, (a, b, parent) in BLENDER_BONES.items()
        },
        "stats": stats,
        "frames": [
            {"frame": i,
             "joints": {n: [round(float(v), 5) for v in p] for n, p in zip(ARMATURE_JOINTS, f)}}
            for i, f in enumerate(blender_3d)
        ],
    }
    with open(out_dir / "armature_3d.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)

    if SAVE_PREVIEW_VIDEO:
        save_preview(blender_3d, out_dir / "preview_3d.mp4", meta["fps"])

    worst = max(stats["bone_lengths"].items(), key=lambda kv: kv[1]["variation_percent"])
    print("\nDone.")
    print(f"  Frames                : {stats['frames']}")
    print(f"  Joints filled in      : {filled_count} ({stats['joints_filled_percent']}%)")
    print(f"  Least steady bone     : {worst[0]} ({worst[1]['variation_percent']}% length change)")
    print(f"  Processing speed      : {stats['processing_fps']:.1f} fps")
    print(f"  Output folder         : {out_dir}")


if __name__ == "__main__":
    main()  # no sys.exit, so the editor stays open
