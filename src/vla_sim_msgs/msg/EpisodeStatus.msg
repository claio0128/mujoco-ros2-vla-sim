# Per-episode status published by the simulator at 1 Hz.
std_msgs/Header header

bool    success           # true when object lifted above height threshold
float32 lift_height       # current object centroid height (metres)
string  object_type       # "box" | "sphere" | "cylinder"
int32   episode_seed      # seed used for this episode
float32 elapsed_time_sec  # seconds since episode start
