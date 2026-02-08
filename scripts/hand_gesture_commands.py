#!/usr/bin/env python3
"""Hand gesture commands for the Vision Q60 sim."""
import argparse
import math
import os
import time
import urllib.request
from collections import deque
from enum import Enum
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision


WRIST = 0
THUMB_TIP = 4
THUMB_IP = 3
INDEX_TIP = 8
INDEX_PIP = 6
MIDDLE_TIP = 12
MIDDLE_PIP = 10
RING_TIP = 16
RING_PIP = 14
PINKY_TIP = 20
PINKY_PIP = 18

HAND_CONNECTIONS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (0, 17),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hand gesture commands")
    parser.add_argument("--camera-id", type=int, default=0)
    parser.add_argument("--repeat-ms", type=int, default=200)
    parser.add_argument(
        "--extend-ratio",
        type=float,
        default=1.2,
        help="Tip distance ratio to consider a finger extended",
    )
    parser.add_argument(
        "--gesture-window",
        type=int,
        default=7,
        help="History window size for gesture smoothing",
    )
    parser.add_argument(
        "--min-gesture-count",
        type=int,
        default=4,
        help="Minimum occurrences in the window to accept a gesture",
    )
    parser.add_argument(
        "--min-gesture-score",
        type=float,
        default=0.45,
        help="Minimum gesture classifier score to accept a gesture",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "v4l2"],
        default="auto",
        help="Video backend to use (Linux only supports v4l2 or auto)",
    )
    parser.add_argument(
        "--pixel-format",
        choices=["auto", "MJPG", "YUYV"],
        default="auto",
        help="Force pixel format when opening the camera",
    )
    parser.add_argument("--width", type=int, default=None, help="Capture width")
    parser.add_argument("--height", type=int, default=None, help="Capture height")
    parser.add_argument(
        "--force-color",
        action="store_true",
        help="Try to force a color camera format (MJPG/YUYV)",
    )
    parser.add_argument(
        "--min-detect",
        type=float,
        default=0.6,
        help="Minimum hand detection confidence",
    )
    parser.add_argument(
        "--min-track",
        type=float,
        default=0.6,
        help="Minimum hand tracking confidence",
    )
    parser.add_argument(
        "--max-hands",
        type=int,
        default=1,
        help="Maximum number of hands to track",
    )
    parser.add_argument(
        "--gesture-model-path",
        default=None,
        help="Path to gesture_recognizer.task (downloads if missing)",
    )
    parser.add_argument(
        "--print-camera-info",
        action="store_true",
        help="Log camera FOURCC and frame shape once on startup",
    )
    parser.add_argument(
        "--debug-overlay",
        action="store_true",
        help="Show hand landmarks and finger state",
    )
    parser.add_argument(
        "--exec-delay-ms",
        type=int,
        default=400,
        help="Delay in ms before a command is actually executed (simulates robot latency)",
    )
    parser.add_argument(
        "--ros2",
        action="store_true",
        help="Publish commands to /vision60/cmd ROS2 topic (requires sourced ROS2 workspace)",
    )
    parser.add_argument("--no-show", action="store_true")
    return parser.parse_args()


def ensure_model(model_path: Optional[str]) -> str:
    if model_path and os.path.exists(model_path):
        return model_path
    cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "mediapipe")
    os.makedirs(cache_dir, exist_ok=True)
    target = os.path.join(cache_dir, "gesture_recognizer.task")
    if not os.path.exists(target):
        url = (
            "https://storage.googleapis.com/mediapipe-models/"
            "gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task"
        )
        urllib.request.urlretrieve(url, target)
    return target


def finger_extended(
    kpts: np.ndarray, tip_idx: int, joint_idx: int, extend_ratio: float
) -> bool:
    wrist = kpts[WRIST]
    tip = kpts[tip_idx]
    joint = kpts[joint_idx]
    tip_dist = float(np.linalg.norm(tip - wrist))
    joint_dist = float(np.linalg.norm(joint - wrist))
    return tip_dist > joint_dist * extend_ratio


def is_open_palm_by_landmarks(kpts: np.ndarray, extend_ratio: float) -> bool:
    """Open palm check using landmarks."""
    ext = extended_fingers(kpts, extend_ratio)
    if not all(ext.values()):
        return False
    # Check fingers are spread: measure distances between adjacent fingertips
    tips = [kpts[THUMB_TIP], kpts[INDEX_TIP], kpts[MIDDLE_TIP],
            kpts[RING_TIP], kpts[PINKY_TIP]]
    palm_size = float(np.linalg.norm(kpts[INDEX_PIP] - kpts[PINKY_PIP]))
    if palm_size < 1.0:
        return False
    for i in range(len(tips) - 1):
        gap = float(np.linalg.norm(tips[i] - tips[i + 1]))
        if gap < palm_size * 0.15:
            return False
    return True


def extended_fingers(kpts: np.ndarray, extend_ratio: float) -> Dict[str, bool]:
    return {
        "thumb": finger_extended(kpts, THUMB_TIP, THUMB_IP, extend_ratio),
        "index": finger_extended(kpts, INDEX_TIP, INDEX_PIP, extend_ratio),
        "middle": finger_extended(kpts, MIDDLE_TIP, MIDDLE_PIP, extend_ratio),
        "ring": finger_extended(kpts, RING_TIP, RING_PIP, extend_ratio),
        "pinky": finger_extended(kpts, PINKY_TIP, PINKY_PIP, extend_ratio),
    }


def finger_angle(kpts: np.ndarray, tip_idx: int) -> float:
    wrist = kpts[WRIST]
    tip = kpts[tip_idx]
    return float(math.atan2(tip[1] - wrist[1], tip[0] - wrist[0]))


def update_angle_history(history: Deque[float], angle: float) -> None:
    if history:
        last = history[-1]
        while angle - last > math.pi:
            angle -= 2 * math.pi
        while angle - last < -math.pi:
            angle += 2 * math.pi
    history.append(angle)


def rotation_detected(history: Deque[float]) -> bool:
    if len(history) < 4:
        return False
    diffs = [abs(b - a) for a, b in zip(history, list(history)[1:])]
    avg_diff = sum(diffs) / len(diffs)
    span = max(history) - min(history)
    return avg_diff >= 0.25 and span >= 0.8


def smooth_gesture(history: Deque[Optional[str]], min_count: int) -> Optional[str]:
    if not history:
        return None
    counts: Dict[str, int] = {}
    for value in history:
        if not value:
            continue
        counts[value] = counts.get(value, 0) + 1
    if not counts:
        return None
    best = max(counts.items(), key=lambda item: item[1])
    if best[1] < min_count:
        return None
    return best[0]



class RobotState(Enum):
    SITTING = "SITTING"
    STANDING = "STANDING"
    WALKING_FORWARD = "WALKING_FORWARD"
    WALKING_BACKWARD = "WALKING_BACKWARD"
    TURNING_LEFT = "TURNING_LEFT"
    TURNING_RIGHT = "TURNING_RIGHT"
    STOPPED = "STOPPED"  # standing but idle


GESTURE_TO_COMMAND = {
    "OPEN_PALM": "STOP",
    "CLOSED_FIST": "SIT",
    "INDEX_MIDDLE": "STAND",
    "POINTING_UP": "WALK_FORWARD",
    "THUMB_DOWN": "WALK_BACKWARD",
    "INDEX_ROTATE": "TURN_LEFT",
    "PINKY_ROTATE": "TURN_RIGHT",
    "THUMB_INDEX": "TURN_LEFT",
    "THUMB_PINKY": "TURN_RIGHT",
}

REQUIRES_STANDING = {"WALK_FORWARD", "WALK_BACKWARD", "TURN_LEFT", "TURN_RIGHT"}


def command_for_gesture(gesture: Optional[str]) -> Optional[str]:
    if not gesture:
        return None
    return GESTURE_TO_COMMAND.get(gesture)


def publish_command(
    command: str,
    robot_state: RobotState,
    ros2_pub=None,
) -> None:
    """Print command and optionally publish to /vision60/cmd ROS2 topic."""
    ts = time.strftime("%H:%M:%S")
    print(
        f"[{ts}] /vision60/cmd  \u2192  {command:18s}  (state: {robot_state.value})",
        flush=True,
    )
    if ros2_pub is not None:
        from std_msgs.msg import String as RosString
        msg = RosString()
        msg.data = command
        ros2_pub.publish(msg)


def apply_state_machine(
    command: Optional[str],
    robot_state: RobotState,
    exec_delay_ms: int,
) -> Tuple[List[str], RobotState]:
    """Enforce state transitions; return (commands_to_execute, new_state).

    If the robot is sitting and a walk/turn is requested, it will
    automatically issue STAND first, wait the execution delay, then
    proceed with the requested command.
    """
    if not command:
        return [], robot_state

    commands: List[str] = []

    if command == "SIT":
        if robot_state != RobotState.SITTING:
            commands.append("SIT")
            return commands, RobotState.SITTING
        return [], robot_state  # already sitting

    if command == "STAND":
        if robot_state == RobotState.SITTING:
            commands.append("STAND")
            return commands, RobotState.STANDING
        if robot_state == RobotState.STANDING or robot_state == RobotState.STOPPED:
            return [], robot_state  # already standing
        commands.append("STOP")
        return commands, RobotState.STOPPED

    if command == "STOP":
        if robot_state == RobotState.SITTING:
            return [], robot_state  # can't stop if sitting
        commands.append("STOP")
        return commands, RobotState.STOPPED

    if command in REQUIRES_STANDING:
        if robot_state == RobotState.SITTING:
            commands.append("STAND")
            commands.append(command)
            new_state = {
                "WALK_FORWARD": RobotState.WALKING_FORWARD,
                "WALK_BACKWARD": RobotState.WALKING_BACKWARD,
                "TURN_LEFT": RobotState.TURNING_LEFT,
                "TURN_RIGHT": RobotState.TURNING_RIGHT,
            }[command]
            return commands, new_state
        new_state = {
            "WALK_FORWARD": RobotState.WALKING_FORWARD,
            "WALK_BACKWARD": RobotState.WALKING_BACKWARD,
            "TURN_LEFT": RobotState.TURNING_LEFT,
            "TURN_RIGHT": RobotState.TURNING_RIGHT,
        }[command]
        commands.append(command)
        return commands, new_state

    return [], robot_state


def draw_debug(
    frame: np.ndarray,
    kpts: Optional[np.ndarray],
    extended: Optional[Dict[str, bool]],
    gesture: Optional[str],
    raw_gesture: Optional[str] = None,
    raw_score: Optional[float] = None,
) -> None:
    if kpts is not None:
        for start, end in HAND_CONNECTIONS:
            x1, y1 = kpts[start]
            x2, y2 = kpts[end]
            cv2.line(
                frame,
                (int(x1), int(y1)),
                (int(x2), int(y2)),
                (255, 220, 0),
                1,
            )
        for x, y in kpts:
            cv2.circle(frame, (int(x), int(y)), 2, (0, 255, 255), -1)
    if extended:
        label = " ".join(
            f"{name}:{'1' if value else '0'}" for name, value in extended.items()
        )
        cv2.putText(
            frame,
            label,
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
    if raw_gesture is not None:
        score_str = f"{raw_score:.2f}" if raw_score is not None else "?"
        cv2.putText(
            frame,
            f"raw:{raw_gesture} ({score_str})",
            (20, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (180, 180, 180),
            2,
            cv2.LINE_AA,
        )
    if gesture:
        cv2.putText(
            frame,
            f"gesture:{gesture}",
            (20, 125),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 200, 255),
            2,
            cv2.LINE_AA,
        )


def draw_state_hud(
    frame: np.ndarray, robot_state: RobotState, pending_cmd: Optional[str]
) -> None:
    """Draw the robot state and pending command on the frame."""
    state_color = {
        RobotState.SITTING: (0, 0, 255),       # red
        RobotState.STANDING: (0, 200, 0),       # green
        RobotState.STOPPED: (0, 200, 200),      # yellow
        RobotState.WALKING_FORWARD: (0, 255, 0),
        RobotState.WALKING_BACKWARD: (0, 180, 255),
        RobotState.TURNING_LEFT: (255, 180, 0),
        RobotState.TURNING_RIGHT: (255, 100, 0),
    }.get(robot_state, (200, 200, 200))
    cv2.putText(
        frame,
        f"Robot: {robot_state.value}",
        (20, 160),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        state_color,
        2,
        cv2.LINE_AA,
    )
    if pending_cmd:
        cv2.putText(
            frame,
            f"Pending: {pending_cmd}",
            (20, 190),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (100, 100, 255),
            2,
            cv2.LINE_AA,
        )


def normalize_gesture_name(name: Optional[str]) -> Optional[str]:
    if not name:
        return None
    return name.upper()


def main() -> None:
    args = parse_args()

    if args.backend == "v4l2":
        cap = cv2.VideoCapture(args.camera_id, cv2.CAP_V4L2)
    else:
        cap = cv2.VideoCapture(args.camera_id)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open camera {args.camera_id}")

    cap.set(cv2.CAP_PROP_CONVERT_RGB, 1)
    if args.pixel_format != "auto":
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*args.pixel_format))
    elif args.force_color:
        for fourcc in ("MJPG", "YUYV"):
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    if args.width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if args.height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    model_path = ensure_model(args.gesture_model_path)
    options = mp_vision.GestureRecognizerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=model_path),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=args.max_hands,
        min_hand_detection_confidence=args.min_detect,
        min_hand_presence_confidence=args.min_detect,
        min_tracking_confidence=args.min_track,
    )

    last_sent = 0.0
    last_cmd = None
    index_angles: Deque[float] = deque(maxlen=6)
    pinky_angles: Deque[float] = deque(maxlen=6)
    gesture_history: Deque[Optional[str]] = deque(
        maxlen=max(3, args.gesture_window)
    )

    # Robot state
    robot_state = RobotState.SITTING
    pending_command: Optional[str] = None
    pending_time: float = 0.0
    exec_delay_sec = args.exec_delay_ms / 1000.0

    print(f"[INIT] Vision Q60 Ghost Robot controller started  (state: SITTING)", flush=True)
    print(f"[INIT] Execution delay: {args.exec_delay_ms}ms", flush=True)

    # Optional ROS2 publisher
    ros2_pub = None
    ros2_node = None
    if args.ros2:
        try:
            import rclpy
            from std_msgs.msg import String as RosString
            rclpy.init()
            ros2_node = rclpy.create_node("gesture_commander")
            ros2_pub = ros2_node.create_publisher(RosString, "/vision60/cmd", 10)
            print("[INIT] ROS2 publisher on /vision60/cmd active", flush=True)
        except ImportError:
            print("[WARN] rclpy not found - run with sourced ROS2 workspace", flush=True)
            args.ros2 = False

    with mp_vision.GestureRecognizer.create_from_options(options) as recognizer:
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if args.print_camera_info:
                    fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
                    fourcc = "".join(
                        [chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)]
                    )
                    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    print(
                        "Camera FOURCC="
                        f"{fourcc} size={width}x{height} frame_shape={frame.shape} dtype={frame.dtype}",
                        flush=True,
                    )
                    args.print_camera_info = False

                if frame.ndim == 2:
                    frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                elif frame.shape[2] == 1:
                    frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(mp.ImageFormat.SRGB, rgb)
                result = recognizer.recognize(mp_image)

                gesture = None
                extended = None
                kpts = None
                raw_gesture = None
                raw_score = None

                if result.gestures:
                    top = result.gestures[0][0] if result.gestures[0] else None
                    if top:
                        raw_gesture = top.category_name
                        raw_score = top.score
                        if top.score is not None and top.score >= args.min_gesture_score:
                            gesture = normalize_gesture_name(top.category_name)

                if result.hand_landmarks:
                    height, width = frame.shape[:2]
                    hand = result.hand_landmarks[0]
                    kpts = np.array(
                        [(lm.x * width, lm.y * height) for lm in hand],
                        dtype=float,
                    )
                    extended = extended_fingers(kpts, args.extend_ratio)

                    # Landmark-based open palm fallback when classifier
                    # misses or scores below threshold
                    if gesture != "OPEN_PALM" and is_open_palm_by_landmarks(
                        kpts, args.extend_ratio
                    ):
                        gesture = "OPEN_PALM"

                    if extended["index"]:
                        angle = finger_angle(kpts, INDEX_TIP)
                        update_angle_history(index_angles, angle)
                    else:
                        index_angles.clear()

                    if extended["pinky"]:
                        angle = finger_angle(kpts, PINKY_TIP)
                        update_angle_history(pinky_angles, angle)
                    else:
                        pinky_angles.clear()

                    count = sum(1 for value in extended.values() if value)
                    if extended["index"] and extended["middle"] and count == 2:
                        gesture = "INDEX_MIDDLE"
                    elif extended["thumb"] and extended["index"] and count == 2:
                        gesture = "THUMB_INDEX"
                    elif extended["thumb"] and extended["pinky"] and count == 2:
                        gesture = "THUMB_PINKY"
                    elif extended["index"] and rotation_detected(index_angles):
                        gesture = "INDEX_ROTATE"
                    elif extended["pinky"] and rotation_detected(pinky_angles):
                        gesture = "PINKY_ROTATE"

                gesture_history.append(gesture)
                smoothed = smooth_gesture(gesture_history, args.min_gesture_count)
                command = command_for_gesture(smoothed)
                now = time.monotonic()

                if command and command != last_cmd:
                    pending_command = command
                    pending_time = now
                    last_cmd = command
                elif command and command == last_cmd and pending_command is None:
                    pending_command = command
                    pending_time = now
                elif not command:
                    pending_command = None
                    last_cmd = None

                if (
                    pending_command
                    and (now - pending_time) >= exec_delay_sec
                    and (now - last_sent) * 1000.0 >= args.repeat_ms
                ):
                    cmds_to_exec, robot_state = apply_state_machine(
                        pending_command, robot_state, args.exec_delay_ms
                    )
                    for cmd in cmds_to_exec:
                        publish_command(cmd, robot_state, ros2_pub)
                        if len(cmds_to_exec) > 1:
                            time.sleep(exec_delay_sec)  # pause between chained cmds
                    last_sent = now

                if not args.no_show:
                    label = command or "NONE"
                    if smoothed:
                        label = f"{smoothed} -> {label}"
                    cv2.putText(
                        frame,
                        label,
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.0,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA,
                    )
                    if args.debug_overlay:
                        draw_debug(frame, kpts, extended, gesture, raw_gesture, raw_score)
                        draw_state_hud(frame, robot_state, pending_command)
                    cv2.imshow("Hand Gesture Commands", frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
        finally:
            cap.release()
            cv2.destroyAllWindows()
            if ros2_node is not None:
                ros2_node.destroy_node()
            if args.ros2:
                try:
                    import rclpy
                    rclpy.shutdown()
                except Exception:
                    pass


if __name__ == "__main__":
    main()
