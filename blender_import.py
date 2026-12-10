import json
from pathlib import Path

import bpy
from mathutils import Vector

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

JSON_PATH = None        # set a path to skip the automatic search
SCRIPTS_FOLDER = None   # folder with last_run.json (None = this script's folder)
KEEP_EMPTIES = False    # keep the joint markers after baking (for checking)
ARMATURE_NAME = "Mocap"

# Bones: name -> (start joint, end joint, parent bone)
BONES = {
    "neck": ("neck", "nose", None),
    "head": ("nose", "head", "neck"),
}

# Joints needed (left_shoulder sets which way the body faces)
JOINTS = ["neck", "nose", "head", "left_shoulder"]


# ---------------------------------------------------------------------------
# 1. Find the 3D file
# ---------------------------------------------------------------------------

def script_folder() -> Path | None:
    """Folder this script lives in (works from the Text Editor too)."""
    if SCRIPTS_FOLDER:
        return Path(SCRIPTS_FOLDER)
    space = getattr(bpy.context, "space_data", None)
    text = getattr(space, "text", None)
    if text is not None and text.filepath:
        return Path(bpy.path.abspath(text.filepath)).parent
    here = Path(__file__)
    if here.is_file():
        return here.parent
    if bpy.data.filepath:
        return Path(bpy.data.filepath).parent
    return None


def find_json() -> Path | None:
    """
    1. JSON_PATH setting
    2. the last output of PixelsToArmature.py (last_run.json)
    3. the newest armature_3d.json in the scripts folder
    """
    if JSON_PATH:
        return Path(JSON_PATH)

    folder = script_folder()
    if folder is None:
        return None

    last_run = folder / "last_run.json"
    if last_run.is_file():
        try:
            with open(last_run, encoding="utf-8") as f:
                candidate = Path(json.load(f)["output_dir"]) / "armature_3d.json"
            if candidate.is_file():
                return candidate
        except (OSError, KeyError, ValueError):
            pass

    files = [p for p in folder.rglob("armature_3d.json") if "MotionBERT" not in p.parts]
    return max(files, key=lambda p: p.stat().st_mtime) if files else None


# ---------------------------------------------------------------------------
# 2. Build the armature
# ---------------------------------------------------------------------------

def bone_length(data: dict, bone: str) -> float:
    """Average bone length from liftTo3d.py's stats (or the first frame)."""
    stats = data.get("stats", {}).get("bone_lengths", {})
    if bone in stats:
        return max(stats[bone]["mean_length_m"], 0.01)
    start, end, _ = BONES[bone]
    j = data["frames"][0]["joints"]
    return max((Vector(j[end]) - Vector(j[start])).length, 0.01)


def build_armature(data: dict, name: str) -> bpy.types.Object:
    """Make the neck and head bones, standing straight up."""
    arm_data = bpy.data.armatures.new(name)
    arm_obj = bpy.data.objects.new(name, arm_data)
    bpy.context.collection.objects.link(arm_obj)
    arm_data.display_type = "OCTAHEDRAL"
    arm_obj.show_in_front = True

    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    # Start where the neck is on the first frame
    joint_pos = {"neck": Vector(data["frames"][0]["joints"]["neck"])}
    for bone_name, (start, end, parent) in BONES.items():
        eb = arm_data.edit_bones.new(bone_name)
        eb.head = joint_pos[start]
        eb.tail = eb.head + Vector((0, 0, 1)) * bone_length(data, bone_name)
        joint_pos[end] = eb.tail.copy()
        eb.align_roll(Vector((0, -1, 0)))  # bone X axis = character's left
        if parent:
            eb.parent = arm_data.edit_bones[parent]
            eb.use_connect = True

    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj


# ---------------------------------------------------------------------------
# 3. Joint markers (empties)
# ---------------------------------------------------------------------------

def make_empties(data: dict, name: str) -> dict:
    """One empty per joint used, keyframed on every frame."""
    collection = bpy.data.collections.new(f"{name}_joints")
    bpy.context.scene.collection.children.link(collection)

    empties = {}
    for joint in JOINTS:
        e = bpy.data.objects.new(f"{name}_{joint}", None)
        e.empty_display_type = "SPHERE"
        e.empty_display_size = 0.03
        collection.objects.link(e)
        empties[joint] = e

    for i, frame in enumerate(data["frames"]):
        for joint in JOINTS:
            e = empties[joint]
            e.location = frame["joints"][joint]
            e.keyframe_insert(data_path="location", frame=i + 1)
    return empties


# ---------------------------------------------------------------------------
# 4. Make the bones follow the joints, then bake
# ---------------------------------------------------------------------------

def add_constraints(arm_obj: bpy.types.Object, empties: dict) -> None:
    """Neck moves with the body and faces the same way; both bones point at their joints."""
    neck = arm_obj.pose.bones["neck"]
    c = neck.constraints.new("COPY_LOCATION")    # follow the neck joint
    c.target = empties["neck"]

    for bone_name, (_, end, _) in BONES.items():
        c = arm_obj.pose.bones[bone_name].constraints.new("DAMPED_TRACK")
        c.target = empties[end]                  # point along the bone
        c.track_axis = "TRACK_Y"

    c = neck.constraints.new("LOCKED_TRACK")     # turn with the shoulders
    c.target = empties["left_shoulder"]
    c.lock_axis = "LOCK_Y"
    c.track_axis = "TRACK_X"


def bake(arm_obj: bpy.types.Object, frame_count: int) -> None:
    """Turn the constraint motion into normal keyframes."""
    bpy.context.view_layer.objects.active = arm_obj
    arm_obj.select_set(True)
    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.pose.select_all(action="SELECT")
    bpy.ops.nla.bake(
        frame_start=1, frame_end=frame_count, only_selected=True,
        visual_keying=True, clear_constraints=True, bake_types={"POSE"},
    )
    bpy.ops.object.mode_set(mode="OBJECT")


def remove_empties(empties: dict) -> None:
    collection = next(iter(empties.values())).users_collection[0]
    for e in empties.values():
        bpy.data.objects.remove(e, do_unlink=True)
    bpy.data.collections.remove(collection)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def set_frame_rate(scene, fps: float) -> None:
    """Match the video's frame rate (handles 29.97 etc.)."""
    whole = round(fps)
    scene.render.fps = whole
    scene.render.fps_base = whole / fps if fps > 0 else 1.0


def import_mocap(json_path: Path) -> bpy.types.Object:
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    frame_count = len(data["frames"])
    name = f"{ARMATURE_NAME}_{Path(data.get('source_video', 'video')).stem}"

    print(f"Importing neck and head from {json_path} ({frame_count} frames)")
    if bpy.context.object and bpy.context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    scene = bpy.context.scene
    set_frame_rate(scene, data["fps"])
    scene.frame_start, scene.frame_end = 1, frame_count

    arm_obj = build_armature(data, name)
    empties = make_empties(data, name)
    add_constraints(arm_obj, empties)
    bake(arm_obj, frame_count)
    if arm_obj.animation_data and arm_obj.animation_data.action:
        arm_obj.animation_data.action.name = f"{name}_action"
    if not KEEP_EMPTIES:
        remove_empties(empties)

    scene.frame_set(1)
    print(f"Done: '{arm_obj.name}' (neck + head) with {frame_count} frames at {data['fps']:.2f} fps")
    return arm_obj


class IMPORT_OT_mocap_json(bpy.types.Operator):
    """File window, used only if no file is found automatically"""
    bl_idname = "import_anim.mocap_json"
    bl_label = "Import Mocap (armature_3d.json)"

    filepath: bpy.props.StringProperty(subtype="FILE_PATH")
    filter_glob: bpy.props.StringProperty(default="*.json", options={"HIDDEN"})

    def execute(self, context):
        import_mocap(Path(self.filepath))
        return {"FINISHED"}

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}


def main() -> None:
    json_path = find_json()
    if json_path and json_path.is_file():
        import_mocap(json_path)
        return

    # Not found - ask with Blender's file window
    if bpy.app.background:
        print("No armature_3d.json found. Set JSON_PATH at the top of this script.")
        return
    if not hasattr(bpy.types, IMPORT_OT_mocap_json.__name__):
        bpy.utils.register_class(IMPORT_OT_mocap_json)
    bpy.ops.import_anim.mocap_json("INVOKE_DEFAULT")


if __name__ == "__main__":
    main()
