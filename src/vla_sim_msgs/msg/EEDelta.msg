# End-effector Cartesian delta from OpenVLA inference.
# All deltas are in the robot base frame.
std_msgs/Header header

float64 dx          # metres
float64 dy          # metres
float64 dz          # metres
float64 droll       # radians
float64 dpitch      # radians
float64 dyaw        # radians
float64 gripper_cmd # 0.0 = fully open, 1.0 = fully closed
