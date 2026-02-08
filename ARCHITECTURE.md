# Architecture

```mermaid
flowchart LR
  subgraph Vision
    CAM[Webcam] --> GEST[hand_gesture_commands.py]
  end

  subgraph ROS2
    CMD["/vision60/cmd"]
    RSP["robot_state_publisher"]
    DESC["vision60_description URDF"]
    JSTATE["/vision60/joint_states"]
    CLOCK["/clock"]
  end

  subgraph Gazebo
    SIM[Vision60 model]
    JOINTS[12 JointPositionController plugins]
    BRIDGE[gesture_bridge.py]
    GZBR[ros_gz_bridge parameter_bridge]
  end

  GEST --> CMD
  CMD --> BRIDGE
  BRIDGE --> JOINTS
  JOINTS --> SIM

  DESC --> RSP
  RSP --> JSTATE
  GZBR --> JSTATE
  GZBR --> CLOCK
```
