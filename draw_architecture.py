import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

fig, ax = plt.subplots(figsize=(20, 14))
ax.set_xlim(0, 20)
ax.set_ylim(0, 14)
ax.axis('off')
fig.patch.set_facecolor('#1a1a2e')
ax.set_facecolor('#1a1a2e')

# ── Color palette ──────────────────────────────────────────────────────────────
C_SIM    = '#16213e'   # dark blue  – simulation
C_VLA    = '#0f3460'   # mid blue   – perception / planning
C_SERVO  = '#533483'   # purple     – visual servoing
C_CTRL   = '#e94560'   # red-pink   – control / mixer
C_MSGS   = '#2d4a22'   # dark green – messages
C_BORDER = '#00d4ff'   # cyan       – borders
C_TXT    = '#f0f0f0'

def box(ax, x, y, w, h, label, sublabel=None, color='#16213e', border='#00d4ff',
        fontsize=11, subfontsize=8.5):
    rect = FancyBboxPatch((x, y), w, h,
                          boxstyle="round,pad=0.08",
                          linewidth=1.8, edgecolor=border,
                          facecolor=color, zorder=3)
    ax.add_patch(rect)
    ty = y + h/2 + (0.18 if sublabel else 0)
    ax.text(x + w/2, ty, label, ha='center', va='center',
            color=C_TXT, fontsize=fontsize, fontweight='bold', zorder=4)
    if sublabel:
        ax.text(x + w/2, y + h/2 - 0.25, sublabel, ha='center', va='center',
                color='#aaaacc', fontsize=subfontsize, zorder=4)

def arrow(ax, x1, y1, x2, y2, label='', color='#00d4ff', lw=1.5,
          label_color='#ccffff', fontsize=7.5, connectionstyle="arc3,rad=0.0"):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=lw,
                                connectionstyle=connectionstyle),
                zorder=5)
    if label:
        mx, my = (x1+x2)/2, (y1+y2)/2
        ax.text(mx, my, label, ha='center', va='center',
                color=label_color, fontsize=fontsize,
                bbox=dict(boxstyle='round,pad=0.15', facecolor='#1a1a2e',
                          edgecolor='none', alpha=0.85),
                zorder=6)

# ── Title ──────────────────────────────────────────────────────────────────────
ax.text(10, 13.5, 'mujoco-ros2-vla-sim  —  System Architecture',
        ha='center', va='center', color='#00d4ff',
        fontsize=15, fontweight='bold')

# ══════════════════════════════════════════════════════════════════════════════
# LAYER BACKGROUNDS
# ══════════════════════════════════════════════════════════════════════════════

def layer_bg(ax, x, y, w, h, label, color, alpha=0.13):
    rect = plt.Rectangle((x, y), w, h, linewidth=0, facecolor=color, alpha=alpha, zorder=1)
    ax.add_patch(rect)
    ax.text(x + 0.15, y + h - 0.22, label, color=color, fontsize=8,
            alpha=0.75, fontstyle='italic', zorder=2)

layer_bg(ax, 0.3,  9.8, 19.4, 3.3,  'SIMULATION  (MuJoCo)',           '#00aaff')
layer_bg(ax, 0.3,  6.0, 19.4, 3.4,  'PERCEPTION & PLANNING  (OpenVLA + IK)', '#44cc88')
layer_bg(ax, 0.3,  2.5, 19.4, 3.1,  'PRECISION CONTROL  (V-JEPA 2)',  '#cc44ff')
layer_bg(ax, 0.3,  0.3, 19.4, 1.8,  'SHARED MESSAGES  (vla_sim_msgs)', '#ffcc00')

# ══════════════════════════════════════════════════════════════════════════════
# NODES
# ══════════════════════════════════════════════════════════════════════════════

# ── Sim node (center-top) ──
box(ax,  7.0, 10.2, 6.0, 2.4,
    'mujoco_sim', 'sim_node',
    color='#0d2137', border='#00aaff', fontsize=12)

# Stereo cameras inside sim box
box(ax,  7.5, 10.5, 1.8, 0.8, 'Left Cam',  color='#1a3a5c', border='#3399ff', fontsize=8)
box(ax, 10.7, 10.5, 1.8, 0.8, 'Right Cam', color='#1a3a5c', border='#3399ff', fontsize=8)

# Physics label
ax.text(10.0, 12.2, 'MuJoCo ≥3.0  |  Franka Panda MJCF  |  500 Hz physics',
        ha='center', va='center', color='#88ccff', fontsize=8, style='italic')

# ── OpenVLA node ──
box(ax,  1.0, 6.5, 5.5, 2.2,
    'perception_openvla', 'openvla_node\nOpenVLA-7B  |  MPS/CPU',
    color='#0d3320', border='#44cc88', fontsize=11)

# ── IK node ──
box(ax,  7.2, 6.5, 5.5, 2.2,
    'ik_solver', 'ik_node\nPink (Pinocchio)  |  ikpy fallback',
    color='#0d3320', border='#44cc88', fontsize=11)

# ── Mixer node ──
box(ax, 13.5, 6.5, 5.5, 2.2,
    'joint_command_mixer', 'mixer_node\nBlends IK target + V-JEPA correction',
    color='#3d1a1a', border='#e94560', fontsize=11)

# ── V-JEPA node ──
box(ax,  1.0, 2.9, 7.5, 2.2,
    'vjepa_servoing', 'vjepa_node  |  V-JEPA 2  |  MPS/CPU\n'
                      'closed-loop PD  ←→  open-loop rollout',
    color='#251040', border='#cc44ff', fontsize=11)

# ── Msgs package ──
box(ax,  6.5, 0.45, 7.0, 1.3,
    'vla_sim_msgs',
    'EEDelta  |  JointCorrection  |  EpisodeStatus\nResetEpisode  |  SetServoMode',
    color='#2a2200', border='#ffcc00', fontsize=11, subfontsize=8)

# ══════════════════════════════════════════════════════════════════════════════
# ARROWS  (data / control flow)
# ══════════════════════════════════════════════════════════════════════════════

# sim → openvla  (left camera image)
arrow(ax, 8.2, 10.2, 3.8, 8.7,
      '/camera/left/image_raw\n(30 Hz)', color='#00aaff',
      connectionstyle='arc3,rad=0.1')

# sim → openvla  (ee_pose)
arrow(ax, 7.0, 11.0, 6.5, 8.7,
      '/ee_pose  (100 Hz)', color='#66ddff', fontsize=7,
      connectionstyle='arc3,rad=0.15')

# sim → ik  (ee_pose)
arrow(ax, 10.0, 10.2, 10.0, 8.7,
      '/ee_pose\n/joint_states', color='#66ddff')

# sim → vjepa  (left image)
arrow(ax, 8.0, 10.2, 4.5, 5.1,
      '/camera/left/image_raw\n/joint_states  (100 Hz)',
      color='#aa44ff', connectionstyle='arc3,rad=0.2')

# sim → mixer  (joint_states)
arrow(ax, 13.0, 10.5, 15.5, 8.7,
      '/joint_states', color='#66ddff',
      connectionstyle='arc3,rad=-0.15')

# openvla → ik  (ee_delta)
arrow(ax, 6.5, 7.6, 7.2, 7.6,
      '/openvla/ee_delta  (5–10 Hz)', color='#44cc88')

# ik → mixer  (joint_target)
arrow(ax, 12.7, 7.6, 13.5, 7.6,
      '/ik/joint_target  (5–10 Hz)', color='#44cc88')

# vjepa → mixer  (joint_correction)
arrow(ax, 8.5, 3.8, 15.0, 6.5,
      '/vjepa/joint_correction  (5–10 Hz)', color='#cc44ff',
      connectionstyle='arc3,rad=-0.15')

# mixer → sim  (joint_position_cmd)  — the control loop closure
arrow(ax, 16.2, 8.7, 13.0, 10.5,
      '/joint_position_cmd\n(5–10 Hz)',
      color='#e94560', lw=2.5, label_color='#ffaaaa',
      connectionstyle='arc3,rad=-0.2')

# vla_sim_msgs → all (dashed style via thin gray arrows)
for tx, ty in [(3.8, 6.5), (10.0, 6.5), (16.2, 6.5), (4.8, 2.9)]:
    arrow(ax, 10.0, 1.75, tx, ty, color='#888833', lw=1.0)

# sim service: reset_episode
ax.annotate('', xy=(12.9, 11.4), xytext=(14.5, 11.4),
            arrowprops=dict(arrowstyle='<->', color='#ffcc00', lw=1.3,
                            linestyle='dashed'), zorder=5)
ax.text(13.7, 11.65, '/reset_episode (srv)', ha='center', color='#ffdd88',
        fontsize=7.5, zorder=6)

# vjepa service: set_servo_mode
ax.text(9.5, 4.95, '/set_servo_mode (srv)', ha='center', color='#ffdd88',
        fontsize=7.5, zorder=6)
ax.annotate('', xy=(7.5, 4.75), xytext=(9.5, 4.75),
            arrowprops=dict(arrowstyle='<->', color='#ffcc00', lw=1.3,
                            linestyle='dashed'), zorder=5)

# Mode-switch log event
ax.text(9.5, 2.65, '/vjepa/mode_event (log)', ha='center',
        color='#bbbbcc', fontsize=7, style='italic')

# ── V-JEPA mode-switch callout ────────────────────────────────────────────
ax.text(9.8, 3.65,
        'far from goal → closed-loop PD\nnear goal → open-loop rollout (H=5)',
        ha='center', va='center', color='#ddaaff', fontsize=7.5,
        bbox=dict(boxstyle='round,pad=0.3', facecolor='#1a0030',
                  edgecolor='#aa44ff', alpha=0.9))

# ══════════════════════════════════════════════════════════════════════════════
# LEGEND
# ══════════════════════════════════════════════════════════════════════════════
legend_x, legend_y = 15.0, 2.2
ax.text(legend_x, legend_y + 0.9, 'Legend', color=C_TXT, fontsize=9,
        fontweight='bold')
items = [
    ('#00aaff', 'Image / sensor data'),
    ('#44cc88', 'Planning signals'),
    ('#cc44ff', 'Servoing corrections'),
    ('#e94560', 'Joint commands (control closure)'),
    ('#ffcc00', 'ROS2 services / shared msgs'),
]
for i, (c, lbl) in enumerate(items):
    yy = legend_y + 0.55 - i * 0.38
    ax.plot([legend_x, legend_x + 0.55], [yy, yy], color=c, lw=2)
    ax.text(legend_x + 0.7, yy, lbl, color='#cccccc', fontsize=7.5,
            va='center')

plt.tight_layout()
out = '/Users/yongcao/workspace/mujoco-ros2-vla-sim/architecture.png'
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
print(f'Saved: {out}')
