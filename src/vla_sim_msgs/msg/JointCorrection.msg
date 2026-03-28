# Joint velocity corrections from V-JEPA 2 visual servoing.
# 7 values corresponding to the 7 Franka Panda arm joints (rad/s).
std_msgs/Header header

float64[7] velocity_correction
string     mode          # "closed_loop" or "open_loop"
float64    latent_error  # L2 distance in latent space (diagnostic)
