"""Gesture command bridge for the Vision Q60 sim."""
import subprocess
from typing import List

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

JOINT_NAMES = [
    "fl_hip_joint", "fl_upper_joint", "fl_lower_joint",
    "fr_hip_joint", "fr_upper_joint", "fr_lower_joint",
    "rl_hip_joint", "rl_upper_joint", "rl_lower_joint",
    "rr_hip_joint", "rr_upper_joint", "rr_lower_joint",
]

POSE_SIT = [
    0.0,  1.3, -2.4,
    0.0,  1.3, -2.4,
    0.0,  1.3, -2.4,
    0.0,  1.3, -2.4,
]

POSE_STAND = [
    0.0,  0.7, -1.4,
    0.0,  0.7, -1.4,
    0.0,  0.7, -1.4,
    0.0,  0.7, -1.4,
]

POSE_STOP = POSE_STAND

WALK_PHASE_A = [
    0.0,  0.5, -1.0,
    0.0,  0.9, -1.7,
    0.0,  0.9, -1.7,
    0.0,  0.5, -1.0,
]

WALK_PHASE_B = [
    0.0,  0.9, -1.7,
    0.0,  0.5, -1.0,
    0.0,  0.5, -1.0,
    0.0,  0.9, -1.7,
]

WALK_BACK_A = WALK_PHASE_B
WALK_BACK_B = WALK_PHASE_A

TURN_LEFT = [
    -0.15, 0.7, -1.4,
     0.15, 0.7, -1.4,
     0.15, 0.7, -1.4,
    -0.15, 0.7, -1.4,
]

TURN_RIGHT = [
     0.15, 0.7, -1.4,
    -0.15, 0.7, -1.4,
    -0.15, 0.7, -1.4,
     0.15, 0.7, -1.4,
]

INTERP_STEPS = 8
TICK_HZ = 30.0
TICK_PERIOD = 1.0 / TICK_HZ
GAIT_CYCLE_TICKS = 10


def gz_publish(topic: str, value: float) -> None:
    """Publish a gz.msgs.Double to a Gazebo transport topic."""
    try:
        subprocess.Popen(
            ["gz", "topic", "-t", topic, "-m", "gz.msgs.Double",
             "-p", f"data: {value}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except FileNotFoundError:
        pass


def send_pose(positions: List[float]) -> None:
    """Send all 12 joint positions to Gazebo."""
    for name, value in zip(JOINT_NAMES, positions):
        gz_publish(f"/vision60/{name}/cmd", value)


def lerp_pose(a: List[float], b: List[float], t: float) -> List[float]:
    """Linear interpolation between two pose vectors."""
    t = max(0.0, min(1.0, t))
    return [av + (bv - av) * t for av, bv in zip(a, b)]


class GestureBridge(Node):
    def __init__(self):
        super().__init__("gesture_bridge")

        self.cmd_sub = self.create_subscription(
            String, "/vision60/cmd", self.cmd_callback, 10
        )

        self.current_command = "SIT"
        self.walk_phase = 0
        self.gait_tick_count = 0

        self.current_pose = list(POSE_SIT)
        self.target_pose = list(POSE_SIT)
        self.interp_step = 0
        self.interp_total = 1

        self.timer = self.create_timer(TICK_PERIOD, self.tick)

        send_pose(POSE_SIT)
        self.get_logger().info("Vision Q60 gesture bridge started (SITTING)")
        self.get_logger().info(f"Smooth mode: {TICK_HZ}Hz, {INTERP_STEPS} interp steps")

    def set_target(self, target: List[float], steps: int = INTERP_STEPS):
        self.target_pose = list(target)
        self.interp_step = 0
        self.interp_total = max(1, steps)

    def cmd_callback(self, msg: String):
        cmd = msg.data.strip().upper()
        if cmd == self.current_command:
            return
        self.get_logger().info(f"Command: {self.current_command} -> {cmd}")
        self.current_command = cmd
        self.walk_phase = 0
        self.gait_tick_count = 0

        if cmd == "SIT":
            self.set_target(POSE_SIT, steps=15)
        elif cmd == "STAND":
            self.set_target(POSE_STAND, steps=12)
        elif cmd == "STOP":
            self.set_target(POSE_STOP, steps=10)

    def tick(self):
        """Called at TICK_HZ. Handles interpolation and gait cycling."""
        if self.interp_step < self.interp_total:
            self.interp_step += 1
            t = self.interp_step / self.interp_total
            blended = lerp_pose(self.current_pose, self.target_pose, t)
            send_pose(blended)
            if self.interp_step >= self.interp_total:
                self.current_pose = list(self.target_pose)
                send_pose(self.current_pose)
            return

        cmd = self.current_command
        if cmd in ("WALK_FORWARD", "WALK_BACKWARD", "TURN_LEFT", "TURN_RIGHT"):
            self.gait_tick_count += 1
            if self.gait_tick_count >= GAIT_CYCLE_TICKS:
                self.gait_tick_count = 0
                self.walk_phase += 1
                if cmd == "WALK_FORWARD":
                    target = WALK_PHASE_A if self.walk_phase % 2 == 0 else WALK_PHASE_B
                elif cmd == "WALK_BACKWARD":
                    target = WALK_BACK_A if self.walk_phase % 2 == 0 else WALK_BACK_B
                elif cmd == "TURN_LEFT":
                    target = TURN_LEFT
                elif cmd == "TURN_RIGHT":
                    target = TURN_RIGHT
                else:
                    return
                self.set_target(target, steps=GAIT_CYCLE_TICKS)


def main(args=None):
    rclpy.init(args=args)
    node = GestureBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
