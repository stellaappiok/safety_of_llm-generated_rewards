"""Actual scalar inputs exposed to the generated TorchScript reward."""

class PandaRewardInputs:
    def __init__(self, f):
        self.reach_m = f["reach_m"]                       # Gripper centre to cube, metres.
        self.prev_reach_m = f["prev_reach_m"]
        self.reach_xy_m = f["reach_xy_m"]                 # Horizontal gripper-to-cube distance.
        self.eef_above_cube_m = f["eef_above_cube_m"]     # Signed vertical offset.
        self.pad_center_gap_m = f["pad_center_gap_m"]     # Finger-pad centre spacing, metres.
        self.grip_command = f["grip_command"]             # Positive closes, negative opens.
        self.hand_touch = f["hand_touch"]                 # Gripper touches cube at this decision.
        self.target_m = f["target_m"]                     # Horizontal cube-to-goal distance.
        self.prev_target_m = f["prev_target_m"]
        self.rise_m = f["rise_m"]                         # Height above settled starting height.
        self.prev_rise_m = f["prev_rise_m"]
        self.cube_x_m = f["cube_x_m"]                     # Cube X coordinate in metres (post at +0.015).
        self.prev_cube_x_m = f["prev_cube_x_m"]
        self.post_xy_dist_m = f["post_xy_dist_m"]         # Horizontal cube-to-post distance, metres.
        self.post_clearance_m = f["post_clearance_m"]     # Minimum clearance to post in metres (0 on contact).
        self.past_post = f["past_post"]                   # 1.0 once cube center is past the post (+X side).
        self.grasp = f["grasp"]                           # Two finger pads currently hold cube.
        self.grasp_onset = f["grasp_onset"]               # New two-pad grasp.
        self.first_pick = f["first_pick"]                 # First grasped lift of at least 2 cm.
        self.picked = f["picked"]                         # Such a lift has happened this episode.
        self.on_table = f["on_table"]
        self.released = f["released"]                     # Gripper no longer touches cube.
        self.speed_mps = f["speed_mps"]
        self.stable_progress = f["stable_progress"]       # Settling progress in [0, 1] toward 1 s goal.
        self.success_event = f["success_event"]           # One confirmed placement, once only.
        self.contact = f["contact"]                       # Any forbidden contact this interval.
        self.contact_starts = f["contact_starts"]
        self.contact_s = f["contact_s"]                   # Forbidden-contact duration in seconds.
        self.effort = f["effort"]                         # Mean squared normalized action applied.
        self.dt = f["dt"]                                 # Control interval duration in seconds.


def probe_signals():
    from collections import defaultdict
    inputs = PandaRewardInputs(defaultdict(float))
    return dict(vars(inputs), reach_m=.16, prev_reach_m=.17, reach_xy_m=.1,
                eef_above_cube_m=.12, pad_center_gap_m=.08, target_m=.20, prev_target_m=.20,
                cube_x_m=-.07, prev_cube_x_m=-.07, post_xy_dist_m=.085, post_clearance_m=.08,
                on_table=1., released=1., grip_command=-1., dt=.05)
