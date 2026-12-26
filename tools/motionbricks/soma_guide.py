"""Draw a SOMA motion as the moving skeleton that MiniMax H3 follows: fit it to a character's
proportions, project it to a side view and draw OpenPose-style keypoints. Used by motion_service.py,
in the MotionBricks environment, which holds the SOMA skeleton."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw

from kimodo_engine import JOINTS
from motionbricks.io.usd import load_skeleton_from_usd
from motionbricks.io.utils import SOMA_SKELETON_PRIM_PATH, get_asset_file

SOMA_HEIGHT = 1.7359943193107605  # metres from sole to crown when the SOMA skeleton stands relaxed


def quat_rotate(q, v):
    """Rotate vectors v [..., 3] by XYZW quaternions q [..., 4]."""
    u, w = q[..., :3], q[..., 3:4]
    t = 2.0*np.cross(u, v)
    return v + w*t + np.cross(u, t)


def quat_mul(a, b):
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([aw*bx+ax*bw+ay*bz-az*by, aw*by-ax*bz+ay*bw+az*bx,
                     aw*bz+ax*by-ay*bx+az*bw, aw*bw-ax*bx-ay*by-az*bz], -1)


def world_positions(local, parents):
    """Forward kinematics: local transforms [F, J, 7] (p, q xyzw) to world positions [F, J, 3]."""
    frames, joints, _ = local.shape
    pos = np.zeros((frames, joints, 3))
    rot = np.zeros((frames, joints, 4))
    for j in range(joints):
        p, q = local[:, j, :3], local[:, j, 3:]
        parent = parents[j]
        if parent < 0:
            pos[:, j], rot[:, j] = p, q
        else:
            pos[:, j] = pos[:, parent] + quat_rotate(rot[:, parent], p)
            rot[:, j] = quat_mul(rot[:, parent], q)
    return pos


ADULT_HEAD_LENGTH = 0.13  # crown to chin, fraction of adult height


GROUPS = {
    "legs": ["LeftShin", "LeftFoot", "LeftToeBase", "RightShin", "RightFoot", "RightToeBase"],
    "torso": ["Spine1", "Spine2", "Chest", "Neck1", "LeftShoulder", "RightShoulder", "LeftArm", "RightArm",
              "LeftLeg", "RightLeg"],
    "neck": ["Neck2", "Head", "Jaw", "LeftEye", "RightEye"],
    "arms": ["LeftForeArm", "LeftHand", "LeftHandThumbEnd", "LeftHandMiddleEnd",
             "RightForeArm", "RightHand", "RightHandThumbEnd", "RightHandMiddleEnd"],
}


def bind_pose():
    skeleton = load_skeleton_from_usd(get_asset_file("human", "soma_base_skel_minimal_no_root.usd"), SOMA_SKELETON_PRIM_PATH)
    world = world_positions(skeleton.reference_local_transforms.numpy()[None].astype(np.float64),
                            skeleton.parent_indices.numpy())[0]
    return skeleton, world


def soma_fractions(skeleton, world):
    """Fractions of standing height in the bind pose (Y up, T-pose arms)."""
    y = world[:, 1] - world[:, 1].min()
    height = y[skeleton.joint_index("HeadEnd")] + 0.02
    at = lambda n: y[skeleton.joint_index(n)]/height  # noqa: E731
    length = lambda a, b: float(np.linalg.norm(world[skeleton.joint_index(a)] - world[skeleton.joint_index(b)]))  # noqa: E731
    return {"hip": at("LeftLeg"), "shoulder": at("LeftArm"), "eye": at("LeftEye"),
            "arm": (length("LeftArm", "LeftForeArm") + length("LeftForeArm", "LeftHand"))/height}


def model_parents(skeleton, joints):
    """Parent of each model joint among the model joints, skipping joints in between."""
    parents = skeleton.parent_indices.numpy()
    position = {skeleton.joint_index(n): k for k, n in enumerate(joints)}
    result = []
    for name in joints:
        p = parents[skeleton.joint_index(name)]
        while p >= 0 and p not in position:
            p = parents[p]
        result.append(position.get(p, -1))
    return result


def rescale(world, parents, joints, scale):
    group = {name: g for g, names in GROUPS.items() for name in names}
    out = np.empty_like(world)
    root = world[:, 0]
    start = root[0]*[1, 1, 0]
    out[:, 0] = start + (root - start)*scale["legs"]  # travel and root height follow the legs
    for j in range(1, len(joints)):
        p = parents[j]
        out[:, j] = out[:, p] + (world[:, j] - world[:, p])*scale[group[joints[j]]]
    return out


def body_scales(target):
    """Per-group bone scales that bring the SOMA bind pose to target's fractions of standing height,
    and the head's drawn size. Returns (skeleton, soma fractions, scale, head)."""
    skeleton, bind = bind_pose()
    soma = soma_fractions(skeleton, bind)
    scale = {"legs": target["hip"]/soma["hip"],
             "torso": (target["shoulder"] - target["hip"])/(soma["shoulder"] - soma["hip"]),
             "neck": (target["eye"] - target["shoulder"])/(soma["eye"] - soma["shoulder"]),
             "arms": target["arm"]/soma["arm"]}
    return skeleton, soma, scale, target["head_length"]/ADULT_HEAD_LENGTH


def proportions_record(target, soma, scale, head):
    return {"source": "character side view, fractions of standing height", "target": target,
            "soma_bind": {k: round(v, 4) for k, v in soma.items()},
            "scale": {k: round(v, 4) for k, v in scale.items()}, "head": round(head, 3)}


SIZE = 768  # the guide's width and height in pixels
FPS = 24
SOURCE_FPS = 30
STANDING_FRACTION, GROUND_FRACTION = 0.68, 0.88  # of the canvas: how tall the figure is, and where the ground is


def resample(points, count, loop):
    """Linear resample of [F, ...] arrays to count frames, wrapping when loop."""
    frames = len(points)
    if loop:
        t = np.arange(count)*(frames/round(frames*FPS/SOURCE_FPS)) % frames
        a = np.floor(t).astype(int)
        b = (a + 1) % frames
    else:
        t = np.linspace(0, frames - 1, count)
        a = np.floor(t).astype(int)
        b = np.minimum(a + 1, frames - 1)
    w = (t - a).reshape((-1,) + (1,)*(points.ndim - 1))
    return points[a]*(1 - w) + points[b]*w


def treadmill_drift(root_x, start, count):
    """Travel to remove for an in-place clip of `count` frames from `start` of a longer
    motion: a 1 s Gaussian of the root's ground position, so the body's sway stays. It
    runs over the whole motion and pads by odd reflection (continuing the edge velocity);
    smoothing only the clipped window lags at its ends and slides the figure forward
    whenever the window cuts mid-run."""
    kernel = np.exp(-0.5*(np.arange(-30, 31)/10.0)**2)
    padded = np.pad(root_x, 30, mode="reflect", reflect_type="odd")
    return np.convolve(padded, kernel/kernel.sum(), mode="valid")[start:start + count]


def project(world, joints, loop, character_height, soma_height, full_root_x=None, start=0):
    """World positions [F, J, 3] (Z up, travel +X) to canvas pixels [F, J, 2] plus depth [F, J].
    For a non-loop clip cut from a longer motion, pass that motion's root x and the cut's start."""
    index = {name: i for i, name in enumerate(joints)}
    for side in ("Left", "Right"):  # a toe tip beyond the ball of the foot
        foot, ball = world[:, index[f"{side}Foot"]], world[:, index[f"{side}ToeBase"]]
        tip = ball + 0.45*(ball - foot)*[1, 1, 0]
        world = np.concatenate([world, tip[:, None]], axis=1)
        index[f"{side}ToeTip"] = world.shape[1] - 1
    ground = np.percentile(world[:, [index["LeftToeBase"], index["RightToeBase"]], 2], 2)
    root_x = world[:, 0, 0]
    if loop:  # remove the cycle's constant travel so the loop closes in place
        drift = root_x[0] + (root_x[-1] - root_x[0])*np.arange(len(root_x))/len(root_x)
    else:  # treadmill: remove travel, keep the body's sway around it
        drift = treadmill_drift(root_x if full_root_x is None else full_root_x, start, len(root_x))
    px_per_m = STANDING_FRACTION*SIZE/soma_height
    x = SIZE/2 + (world[..., 0] - drift[:, None])*px_per_m
    y = GROUND_FRACTION*SIZE - (world[..., 2] - ground)*px_per_m
    depth = -world[..., 1]  # camera on the -Y side sees the character's right side
    meta = {"px_per_soma_metre": px_per_m, "px_per_character_metre": STANDING_FRACTION*SIZE/character_height,
            "ground_z": float(ground), "ground_y": GROUND_FRACTION*SIZE,
            "travel_px_per_frame_24": float(np.diff(drift).mean()*px_per_m*SOURCE_FPS/FPS)}
    return np.stack([x, y], -1), depth, index, meta


def write_video(path, frames):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (SIZE, SIZE))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open video writer for {path}")
    for frame in frames:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()


def contact_sheet(path, frames, points, index, contacts, ground_y, every=4, columns=8):
    picks = list(range(0, len(frames), every))
    thumb = SIZE//3
    rows = (len(picks) + columns - 1)//columns
    sheet = Image.new("RGB", (columns*thumb, rows*thumb), (40, 40, 40))
    for n, i in enumerate(picks):
        image = Image.fromarray(frames[i])
        draw = ImageDraw.Draw(image)
        draw.line([(0, ground_y), (SIZE, ground_y)], fill=(20, 200, 255), width=2)
        for k, joint in enumerate(("LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase")):
            if contacts[i, k] >= 0.5:
                x, y = points[i, index[joint]]
                draw.ellipse([x-7, y-7, x+7, y+7], outline=(255, 255, 0) if k < 2 else (0, 255, 0), width=3)
        draw.text((8, 8), str(i), fill=(255, 255, 255))
        sheet.paste(image.resize((thumb, thumb)), ((n % columns)*thumb, (n//columns)*thumb))
    sheet.save(path)


# OpenPose body-18 order, with the SOMA joint (or derived point) behind each.
BODY = ["nose", "neck", "RightArm", "RightForeArm", "RightHand", "LeftArm", "LeftForeArm", "LeftHand",
        "RightLeg", "RightShin", "RightFoot", "LeftLeg", "LeftShin", "LeftFoot", "RightEye", "LeftEye", "right_ear", "left_ear"]
LIMBS = [(1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13),
         (1, 0), (0, 14), (14, 16), (0, 15), (15, 17)]
COLOURS = [(255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0), (85, 255, 0), (0, 255, 0),
           (0, 255, 85), (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255),
           (170, 0, 255), (255, 0, 255), (255, 0, 170), (255, 0, 85)]
FEET = [("LeftToeTip", "LeftFoot", (255, 255, 0)), ("RightToeTip", "RightFoot", (0, 255, 255))]


def openpose_points(points, index):
    p = lambda name: points[index[name]]  # noqa: E731
    head, neck = p("Head"), p("Neck1")
    forward = np.array([1.0, 0.0])
    named = {"nose": head + forward*14 + (head - neck)*0.15, "neck": (p("LeftArm") + p("RightArm"))/2,
             "right_ear": head - forward*6, "left_ear": head - forward*6}
    return [named[n] if n in named else p(n) for n in BODY]


def draw_keypoints(points, index, image=None):
    """The skeleton on black, or over image when given."""
    image = Image.new("RGB", (SIZE, SIZE), (0, 0, 0)) if image is None else image
    draw = ImageDraw.Draw(image)
    body = openpose_points(points, index)
    for n, (a, b) in enumerate(LIMBS):
        colour = tuple(int(c*0.6) for c in COLOURS[n])
        draw.line([tuple(body[a]), tuple(body[b])], fill=colour, width=4)
    for n, (x, y) in enumerate(body):
        draw.ellipse([x-4, y-4, x+4, y+4], fill=COLOURS[n])
    for toe, heel, colour in FEET:  # big toe and heel, as whole-body foot points
        draw.line([tuple(points[index[heel]]), tuple(points[index[toe]])], fill=colour, width=3)
        for q in (points[index[toe]], points[index[heel]]):
            draw.ellipse([q[0]-3, q[1]-3, q[0]+3, q[1]+3], fill=colour)
    return np.asarray(image)
