# Architecture — mujoco-ros2-vla-sim

## Deployment Model
Monolith — single ROS2 Python workspace (`colcon`), one `ament_python` package per component. All inter-node communication is strictly via ROS2 topics and services.

---

## Technology Stack

| Decision | Choice |
|---|---|
| ROS2 | Jazzy Jalopy (Ubuntu 24.04) / Humble (Ubuntu 22.04) |
| Python | 3.10+ |
| MuJoCo | ≥ 3.0 (PyPI `mujoco`) |
| Robot model | Franka Panda — `mujoco_menagerie` MJCF |
| IK solver | Pink (primary, Pinocchio-based), ikpy (fallback) |
| OpenVLA | HuggingFace `openvla/openvla-7b` |
| V-JEPA 2 | Meta pretrained weights via HF Hub |
| Inference device | MPS (Apple Silicon), fallback CPU |
| Build | colcon + ament_python |
| Test | pytest + rclpy mock node pattern |

---

## Components

### 1. vla_sim_msgs
- **Responsibility:** Shared custom ROS2 message and service definitions
- **Interface:** CMake package (msgs require ament_cmake)
- **Depends on:** none (leaf)
- **Depended on by:** all other packages

**Messages:** `EEDelta`, `JointCorrection`, `EpisodeStatus`
**Services:** `ResetEpisode`, `SetServoMode`

---

### 2. mujoco_sim / sim_node
- **Responsibility:** Run MuJoCo physics loop; publish stereo images, joint states, EE pose; accept joint commands; detect grasp success; handle episode reset
- **Publishes:** `/camera/left/image_raw`, `/camera/right/image_raw` (30 Hz), `/joint_states`, `/ee_pose` (100 Hz), `/episode_status` (1 Hz)
- **Subscribes:** `/joint_position_cmd`
- **Services offered:** `/reset_episode`
- **Depends on:** `vla_sim_msgs`

---

### 3. perception_openvla / openvla_node
- **Responsibility:** Load OpenVLA weights; run inference on left camera image + EE pose; publish EE Cartesian action deltas
- **Publishes:** `/openvla/ee_delta` (5–10 Hz)
- **Subscribes:** `/camera/left/image_raw`, `/ee_pose`
- **Depends on:** `vla_sim_msgs`

---

### 4. ik_solver / ik_node
- **Responsibility:** Convert (current EE pose + OpenVLA Cartesian delta) → joint position targets via numerical IK (Pink/ikpy)
- **Publishes:** `/ik/joint_target` (5–10 Hz)
- **Subscribes:** `/ee_pose`, `/openvla/ee_delta`, `/joint_states`
- **Depends on:** `vla_sim_msgs`

---

### 5. vjepa_servoing / vjepa_node
- **Responsibility:** Load V-JEPA 2 weights; encode frames into latent space; run closed-loop PD controller (far from goal) or open-loop world model rollout (near goal); publish joint velocity corrections
- **Publishes:** `/vjepa/joint_correction` (5–10 Hz), `/vjepa/mode_event` (event)
- **Subscribes:** `/camera/left/image_raw`, `/joint_states`
- **Services offered:** `/set_servo_mode`
- **Depends on:** `vla_sim_msgs`

---

### 6. joint_command_mixer / mixer_node
- **Responsibility:** Blend IK joint position target with V-JEPA velocity corrections → final `/joint_position_cmd`
- **Publishes:** `/joint_position_cmd` (5–10 Hz)
- **Subscribes:** `/ik/joint_target`, `/vjepa/joint_correction`, `/joint_states`
- **Depends on:** `vla_sim_msgs`

---

### 7. sim_bringup
- **Responsibility:** Launch files, YAML parameter orchestration, top-level config
- **Depends on:** all above packages

---

## Topic / Service Map

```
Topic                           Type                              Hz      Producer → Consumers
/camera/left/image_raw          sensor_msgs/Image                 30      sim_node → openvla_node, vjepa_node
/camera/right/image_raw         sensor_msgs/Image                 30      sim_node → (future)
/joint_states                   sensor_msgs/JointState            100     sim_node → ik_node, vjepa_node, mixer_node
/ee_pose                        geometry_msgs/PoseStamped         100     sim_node → openvla_node, ik_node
/episode_status                 vla_sim_msgs/EpisodeStatus        1       sim_node → (monitor)
/openvla/ee_delta               vla_sim_msgs/EEDelta              5-10    openvla_node → ik_node
/ik/joint_target                sensor_msgs/JointState            5-10    ik_node → mixer_node
/vjepa/joint_correction         vla_sim_msgs/JointCorrection      5-10    vjepa_node → mixer_node
/vjepa/mode_event               rcl_interfaces/Log                event   vjepa_node → (logger)
/joint_position_cmd             sensor_msgs/JointState            5-10    mixer_node → sim_node

Service                         Type                              Server
/reset_episode                  vla_sim_msgs/ResetEpisode         sim_node
/set_servo_mode                 vla_sim_msgs/SetServoMode         vjepa_node
```

---

## Dependency Graph

```mermaid
graph TD
    MSG[vla_sim_msgs]

    SIM[mujoco_sim]
    VLA[perception_openvla]
    IK[ik_solver]
    VJEPA[vjepa_servoing]
    MIXER[joint_command_mixer]
    BRINGUP[sim_bringup]

    MSG --> SIM
    MSG --> VLA
    MSG --> IK
    MSG --> VJEPA
    MSG --> MIXER

    SIM --> MIXER
    VLA --> IK
    IK --> MIXER
    VJEPA --> MIXER
    MIXER --> SIM

    SIM --> BRINGUP
    VLA --> BRINGUP
    IK --> BRINGUP
    VJEPA --> BRINGUP
    MIXER --> BRINGUP
```

## Parallel Build Groups

- **Group 0** (build first): `vla_sim_msgs`
- **Group 1** (parallel, after Group 0): `mujoco_sim`, `perception_openvla`, `ik_solver`, `vjepa_servoing`, `joint_command_mixer`
- **Group 2** (build last): `sim_bringup`
