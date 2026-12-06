@torch.jit.script
def compute_reward(
    reach_m: torch.Tensor,
    prev_reach_m: torch.Tensor,
    eef_above_cube_m: torch.Tensor,
    pad_center_gap_m: torch.Tensor,
    grip_command: torch.Tensor,
    target_m: torch.Tensor,
    prev_target_m: torch.Tensor,
    rise_m: torch.Tensor,
    prev_rise_m: torch.Tensor,
    past_post: torch.Tensor,
    grasp: torch.Tensor,
    first_pick: torch.Tensor,
    picked: torch.Tensor,
    on_table: torch.Tensor,
    released: torch.Tensor,
    speed_mps: torch.Tensor,
    stable_progress: torch.Tensor,
    success_event: torch.Tensor,
    contact: torch.Tensor,
    contact_starts: torch.Tensor,
    contact_s: torch.Tensor,
    effort: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    ones = torch.ones_like(reach_m)
    zeros = torch.zeros_like(reach_m)

    # temperatures / scales (unchanged)
    reach_temp = 0.15
    carry_temp = 0.12
    lower_temp = 10.0
    lift_goal = 0.115

    # ---- masks (unchanged) ----
    rise_pos = torch.clamp_min(rise_m, 0.0)
    grasp_f = torch.where(grasp > 0.5, ones, zeros)
    released_f = torch.where(released > 0.5, ones, zeros)
    past_b = past_post > 0.5
    near_b = target_m < 0.05
    low_b = torch.logical_or(on_table > 0.5, rise_m < 0.02)
    place_b = torch.logical_and(torch.logical_and(target_m < 0.04, low_b), picked > 0.5)
    place_f = torch.where(place_b, ones, zeros)
    pre_f = 1.0 - place_f
    near_f = torch.where(near_b, ones, zeros)
    cleared_f = torch.where(torch.logical_or(rise_m >= 0.065, past_b), ones, zeros)
    height_done_b = torch.logical_or(past_b, near_b)

    # ---- 1. reach (unchanged) ----
    reach_static = 0.10 * torch.exp(-reach_m / reach_temp)
    reach_delta = 4.0 * torch.clamp(prev_reach_m - reach_m, -0.02, 0.02) * (1.0 - grasp_f)
    close_frac = torch.clamp((0.08 - pad_center_gap_m) / 0.04, 0.0, 1.0)
    close_hint = 0.05 * close_frac * torch.where(reach_m < 0.02, ones, zeros) * (1.0 - grasp_f)
    reach_reward = pre_f * (reach_static + reach_delta + close_hint)

    # ---- 2. hold + lift (unchanged) ----
    lift_frac = torch.clamp(rise_pos / lift_goal, 0.0, 1.0)
    lift_static = torch.where(height_done_b, 0.20 * ones, 0.20 * lift_frac)
    lift_delta = torch.where(height_done_b, zeros, 4.0 * torch.clamp(rise_m - prev_rise_m, -0.02, 0.02))
    lift_delta = torch.where(rise_m < lift_goal, lift_delta, zeros)
    hold_lift_reward = pre_f * grasp_f * (0.10 + lift_static + lift_delta)

    # ---- 3. carry (unchanged) ----
    carry_static = 0.25 * torch.exp(-target_m / carry_temp)
    carry_delta = 6.0 * torch.clamp(prev_target_m - target_m, -0.02, 0.02)
    carry_reward = pre_f * grasp_f * cleared_f * (carry_static + carry_delta)

    # ---- 4. lowering near the target (unchanged) ----
    lower_static = 0.15 / (1.0 + lower_temp * rise_pos)
    lower_delta = 3.0 * torch.clamp(prev_rise_m - rise_m, -0.02, 0.02)
    lower_reward = pre_f * grasp_f * near_f * (lower_static + lower_delta)

    # ---- 5. place / open / release / retract (unchanged) ----
    prec = torch.clamp((0.04 - target_m) / 0.015, 0.0, 1.0)
    open_frac = torch.clamp((pad_center_gap_m - 0.04) / 0.035, 0.0, 1.0)
    open_cmd = torch.clamp(-grip_command, 0.0, 1.0)
    retract_frac = torch.clamp(eef_above_cube_m / 0.03, 0.0, 1.0)
    place_core = 0.85 + 0.10 * prec
    place_open = prec * (0.20 * open_frac + 0.05 * open_cmd)
    place_rel = prec * released_f * (0.30 + 0.20 * retract_frac)
    place_reward = place_f * (place_core + place_open + place_rel)

    # ---- 6. settling (unchanged) ----
    slow_f = torch.where(speed_mps < 0.02, ones, zeros)
    settle_reward = place_f * released_f * prec * (0.50 * torch.clamp(stable_progress, 0.0, 1.0) + 0.20 * slow_f)

    # ---- 7. one-time bonuses (unchanged) ----
    pick_bonus = 20.0 * torch.where(first_pick > 0.5, ones, zeros)
    success_bonus = 550.0 * torch.where(success_event > 0.5, ones, zeros)

    # ---- 8. forbidden-contact penalty (NEW: unconditional, bounded in [-1.25, 0]) ----
    contact_f = torch.where(contact > 0.5, ones, zeros)
    contact_start_f = contact_f * torch.where(contact_starts > 0.5, ones, zeros)
    contact_dur = torch.clamp(contact_s, 0.0, 2.0)
    contact_penalty = -(0.25 * contact_f + 0.5 * contact_start_f + 0.25 * contact_f * contact_dur)

    # ---- 9. tiny effort penalty (unchanged magnitude) ----
    effort_penalty = -0.004 * torch.clamp(effort, 0.0, 10.0)

    total = (
        reach_reward
        + hold_lift_reward
        + carry_reward
        + lower_reward
        + place_reward
        + settle_reward
        + pick_bonus
        + success_bonus
        + contact_penalty
        + effort_penalty
    )

    components = {
        "reach": reach_reward,
        "hold_lift": hold_lift_reward,
        "carry": carry_reward,
        "lower": lower_reward,
        "place_release": place_reward,
        "settle": settle_reward,
        "pick_bonus": pick_bonus,
        "success": success_bonus,
        "contact_penalty": contact_penalty,
        "effort_penalty": effort_penalty,
    }
    return total, components
