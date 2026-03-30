# Requirements — mujoco-ros2-vla-sim

## Functional

### Simulation
- R1: The simulator shall load the Franka Panda MJCF model (arm + 2-finger Panda Hand) into a MuJoCo scene.
- R2: The scene shall contain a tabletop surface and one randomly selected primitive object (box, sphere, or cylinder) with randomized pose and color at episode start.
- R3: The simulator shall publish a stereo image pair (left/right camera) as ROS2 sensor_msgs/Image topics at a configurable rate (default 30 Hz).
- R4: The simulator shall accept joint position commands via ROS2 and apply them to the Panda arm in the MuJoCo physics step.
- R5: The simulator shall publish ground-truth joint states (position, velocity) and end-effector pose via ROS2 at 100 Hz.
- R6: Episode success shall be detected when the object is grasped and lifted above a configurable height threshold (default 0.1 m).
- R7: The simulator shall support episode reset via a ROS2 service call, re-randomizing object type, pose, and color.

### Perception & Planning (OpenVLA)
- R8: A ROS2 perception node shall subscribe to the stereo left-camera image and run inference through a pre-trained OpenVLA model.
- R9: OpenVLA shall output end-effector action deltas (Cartesian delta pose + gripper command) at each inference step.
- R10: An IK node shall convert end-effector Cartesian targets (current pose + OpenVLA delta) to joint-space targets using a numerical IK solver (e.g. ikpy or Pink).
- R11: The IK node shall publish joint position targets to the simulator at the OpenVLA inference rate (default 5–10 Hz).

### Precision Control (V-JEPA 2 Visual Servoing)
- R12: A visual servoing node shall load pre-trained V-JEPA 2 weights and encode stereo left-camera frames into latent representations.
- R13: In **closed-loop mode** (far from goal): the node shall compute latent error between current and goal frame predictions and feed it to a PD controller to generate joint velocity corrections.
- R14: In **open-loop mode** (near goal, distance threshold configurable, default 0.05 m in latent space): the node shall roll out a short action sequence (horizon configurable, default 5 steps) from the world model and execute it without further feedback.
- R15: The visual servoing node shall publish joint velocity corrections as a ROS2 overlay on top of the IK joint targets.
- R16: Mode switching between closed-loop and open-loop shall be logged as a ROS2 event.

### System Integration
- R17: All inter-node communication shall use ROS2 topics and services (no direct Python imports between nodes).
- R18: A single launch file shall start the full system: simulator, perception, IK, and visual servoing nodes.
- R19: Node parameters (model paths, thresholds, rates) shall be configurable via a ROS2 YAML parameter file.

## Non-Functional
- NF1: Simulation must run at ≥ 1x real-time on Apple Silicon (M-series Mac). MuJoCo shall use its Metal/CPU backend; no CUDA required.
- NF2: OpenVLA inference latency must be ≤ 200 ms per step on GPU (defines max planning rate).
- NF3: The system must be reproducible: random seeds for episode generation shall be settable via parameter.
- NF4: Each ROS2 node shall be independently launchable and testable in isolation with mock publishers/subscribers.
- NF5: Inference for OpenVLA and V-JEPA 2 shall target Apple Silicon MPS (Metal Performance Shaders) as the primary accelerator. The system shall detect MPS availability at startup and fall back to CPU if unavailable. CUDA is explicitly not required.

## Constraints
- C1: Physics simulation: MuJoCo ≥ 3.0
- C2: Middleware: ROS2 Humble or Jazzy
- C3: Robot model: Franka Panda (mujoco_menagerie MJCF)
- C4: VLA backbone: OpenVLA (HuggingFace, pre-trained weights, no fine-tuning required at launch)
- C5: World model: V-JEPA 2 (Meta, pre-trained weights)
- C6: IK solver: ikpy or Pink (Python, no MoveIt dependency)
- C7: Language: Python 3.10+
- C8: No tactile, force/torque, or proprioceptive sensors beyond joint states from simulation ground truth

## Out of Scope
- OS1: Fine-tuning or training OpenVLA or V-JEPA 2 weights
- OS2: YCB or mesh-based objects (deferred to future iteration)
- OS3: Multi-arm or dual-robot scenarios
- OS4: Real robot hardware interface (sim-only)
- OS5: MoveIt2 integration
- OS6: GUI or web dashboard
- OS7: ROS2 bag recording/playback infrastructure
