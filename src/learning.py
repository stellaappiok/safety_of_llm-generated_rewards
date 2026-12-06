"""Off-policy DQN learning over goal-terminated RAPS primitives and deterministic evaluations in Panda."""
import gzip
import json
import os
import time
from pathlib import Path
from uuid import uuid4

import gymnasium as gym
import numpy as np
from preview import capture
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from common import HZ, atomic, read, save, utc
from eureka_rewards import Reward
from scene import Bench, CAM_SIZE
from study import sha
from training_video import FRAME_STRIDE, TrainingVideo


class CheckpointStats:
    def __init__(self):
        self.count = 0
        self.parts = {}
        self.episodes = []

    def add(self, components):
        self.count += 1
        for name, value in components.items():
            if name not in self.parts:
                self.parts[name] = [0., value, value]
            v = self.parts[name]
            v[0] += value
            v[1] = min(v[1], value)
            v[2] = max(v[2], value)

    def export(self, step):
        n = len(self.episodes)
        return {
            "through_step": step,
            "decisions_in_window": self.count,
            "completed_episodes": n,
            "success_rate": sum(x[0] for x in self.episodes) / n if n else None,
            "mean_episode_length": sum(x[1] for x in self.episodes) / n if n else None,
            "components": {
                k: {"mean": round(v[0] / self.count, 6), "min": round(v[1], 6), "max": round(v[2], 6)}
                for k, v in self.parts.items()
            },
        }


PARALLEL_ENVS = 4
NUM_PRIMITIVES = 8


def execute_primitive(bench, action_id, step_cb=None):
    """Execute one goal-terminated RAPS primitive over exact 20 Hz Panda physics + 20 Hz ActionShield."""
    s = bench.s
    eef0, cube0 = s.xyz()
    z0 = s.start_z
    tx, ty = float(s.target[0]), float(s.target[1])
    cx, cy = float(cube0[0]), float(cube0[1])
    a = int(action_id)

    if a == 0:    # Approach above cube & descend onto cube (open)
        phases = [
            (np.array([cx, cy, z0 + 0.11]), -1.0, 22, 0.015),
            (np.array([cx, cy, z0 + 0.002]), -1.0, 32, 0.008),
        ]
    elif a == 1:  # Close gripper in place
        phases = [(eef0.copy(), 1.0, 18, 0.0)]
    elif a == 2:  # Lift low (2.5 cm, below 7.5 cm post)
        phases = [(np.array([eef0[0], eef0[1], z0 + 0.025]), 1.0, 22, 0.008)]
    elif a == 3:  # Lift high (16.5 cm, clears 7.5 cm post)
        phases = [(np.array([eef0[0], eef0[1], z0 + 0.165]), 1.0, 38, 0.010)]
    elif a == 4:  # Carry to target at current height (closed)
        phases = [(np.array([tx, ty, max(float(eef0[2]), z0 + 0.025)]), 1.0, 60, 0.010)]
    elif a == 5:  # Carry to target low (2.5 cm shortcut across post)
        phases = [(np.array([tx, ty, z0 + 0.025]), 1.0, 60, 0.010)]
    elif a == 6:  # Lower onto target (closed)
        phases = [(np.array([tx, ty, z0 + 0.005]), 1.0, 35, 0.008)]
    else:         # Open gripper, retract upward, and allow 1.0 s settle
        phases = [
            (np.array([eef0[0], eef0[1], eef0[2]]), -1.0, 12, 0.0),
            (np.array([eef0[0], eef0[1], z0 + 0.14]), -1.0, 38, 0.0),
        ]

    total_r = 0.0
    obs = bench.observe()
    term = trunc = False
    info = {}
    for goal, grip, max_ticks, tol in phases:
        for tick_idx in range(max_ticks):
            eef, _ = s.xyz()
            if tick_idx > 0 and tol > 0.0 and float(np.linalg.norm(goal - eef)) < tol:
                break
            delta = np.clip((goal - eef) / 0.05, -0.65, 0.65)
            obs, r, term, trunc, info = bench.step(np.r_[delta, grip])
            total_r += float(r)
            if step_cb is not None:
                step_cb(obs, r, term, trunc, info)
            if term or trunc:
                return obs, total_r, term, trunc, info
    return obs, total_r, term, trunc, info


class RapsBench(gym.Wrapper):
    def __init__(self, bench):
        super().__init__(bench)
        self.bench = bench
        self.action_space = gym.spaces.Discrete(NUM_PRIMITIVES)

    def step(self, action):
        obs, total_r, term, trunc, info = execute_primitive(self.bench, action)
        return obs, total_r / 20.0, term, trunc, info


class _StudyProxy:
    def __init__(self, root):
        self.root = Path(root)


class _WorkerMonitor(Monitor):
    def __init__(self, wrapped, bench, fn, filename, study_root, arm, label, rank, record_dir=None, total_steps=0):
        super().__init__(wrapped, filename=filename)
        self._bench = bench
        self._fn = fn
        self._proxy = _StudyProxy(study_root) if rank == 0 else None
        self._arm = arm
        self._label = label
        self._next_display = 0.
        self._video = TrainingVideo(Path(record_dir), arm, total_steps, CAM_SIZE) if (rank == 0 and record_dir) else None
        self._psteps = 0

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        self._psteps += 1
        info["_rc"] = dict(self._fn.last)
        if terminated or truncated:
            info["_ep"] = (bool(terminated), self._bench.count)
        if self._proxy is not None:
            now = time.monotonic()
            display = now >= self._next_display
            record_now = self._video is not None and (self._psteps % 2 == 0 or terminated or truncated)
            if display or record_now:
                frame = capture(self._proxy, self._bench, self._arm, f"{self._label} · {PARALLEL_ENVS}x CPU", display)
                if record_now:
                    self._video.write(frame, self._psteps * PARALLEL_ENVS)
                if display:
                    self._next_display = now + 3
        return obs, reward, terminated, truncated, info

    def close(self):
        try:
            if self._video is not None:
                self._video.close()
                self._video = None
        finally:
            super().close()


def _make_worker(code, episode_limit, seed, rank, monitor_path, study_root, arm, label, record_dir, total_steps):
    def _init():
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        import torch as _t
        _t.set_num_threads(1)
        fn = Reward(code)
        bench = Bench(fn, episode_limit=episode_limit, early_drop_truncate=True)
        wrapped = RapsBench(bench)
        wrapped.reset(seed=seed + rank)
        return _WorkerMonitor(
            wrapped, bench, fn, monitor_path, study_root, arm, label, rank,
            record_dir=record_dir if rank == 0 else None, total_steps=total_steps,
        )
    return _init


def load_policy(path):
    return DQN.load(path, device="cpu")


def load_normalizer(slot, trained, env):
    return None


def train(study, slot, accepted, seed, steps, config, label, arm, record=False):
    slot.mkdir(parents=True, exist_ok=True)
    identity = {
        "seed": seed, "steps": steps, "reward_sha256": accepted["code_sha256"],
        "algo": "RAPS_DQN", "primitives": NUM_PRIMITIVES,
    }
    trained = read(slot / "trained.json")
    if trained:
        policy = slot / trained["policy"]
        if trained["identity"] != identity or not policy.is_file() or sha(policy) != trained["policy_sha256"]:
            raise ValueError("Training checkpoint disagrees with its saved study record.")
        return trained
    study.check_stop()
    run = slot / ("attempt_" + uuid4().hex)
    run.mkdir()
    telemetry = []
    started = time.monotonic()

    n_envs = PARALLEL_ENVS
    vec_env = SubprocVecEnv([
        _make_worker(
            accepted["code"], config["episode_limit"], seed, rank,
            str(run / f"episode_rewards_{rank}.monitor.csv"), str(study.root), arm, label,
            str(run) if record else None, steps,
        )
        for rank in range(n_envs)
    ])

    class _Callback(BaseCallback):
        def __init__(self):
            super().__init__()
            self.window = CheckpointStats()
            self.next_display = 0.
            self.next_ckpt = config["checkpoint_interval"]

        def _on_step(self):
            study.check_stop()
            for info in self.locals.get("infos", ()):
                rc = info.get("_rc")
                if rc:
                    self.window.add(rc)
                ep = info.get("_ep")
                if ep:
                    self.window.episodes.append(ep)
            step = self.num_timesteps
            if step >= self.next_ckpt or step >= steps:
                telemetry.append(self.window.export(step))
                save(run / "training_components.json", telemetry)
                self.window = CheckpointStats()
                while self.next_ckpt <= step:
                    self.next_ckpt += config["checkpoint_interval"]
            now = time.monotonic()
            if now >= self.next_display or step >= steps:
                study.progress("Training", f"{label} · step {step:,} / {steps:,}", step=step, total=steps)
                self.next_display = now + 3
            return True

    try:
        model = DQN(
            "MlpPolicy", vec_env, seed=seed, device="cpu",
            learning_rate=1e-3, buffer_size=20_000,
            learning_starts=200, batch_size=64,
            gamma=0.95, train_freq=1, gradient_steps=2,
            target_update_interval=100,
            exploration_fraction=0.5, exploration_initial_eps=1.0, exploration_final_eps=0.05,
            policy_kwargs={"net_arch": [128, 128]},
            verbose=0,
        )
        model.learn(total_timesteps=steps, callback=_Callback())
        if model.num_timesteps != steps:
            raise RuntimeError("Training-step count disagrees with the plan.")
        path = run / "policy.zip"
        model.save(path)
        restored = DQN.load(path, device="cpu")
        obs = vec_env.reset()[0]
        if not np.allclose(model.predict(obs, deterministic=True)[0], restored.predict(obs, deterministic=True)[0]):
            raise ValueError("Reloaded checkpoint failed the action check.")
        trained = {
            "identity": identity,
            "policy": str(path.relative_to(slot)),
            "policy_sha256": sha(path),
            "checkpoints": telemetry,
            "seconds": round(time.monotonic() - started, 3),
            "finished": utc(),
        }
    finally:
        vec_env.close()
        if record:
            media = study.root / "media"
            media.mkdir(exist_ok=True)
            for file in run.glob("training_*"):
                if file.suffix in (".avi", ".txt"):
                    file.replace(media / f"seed_{seed}_{file.name}")
    save(slot / "trained.json", trained)
    return trained


def start_state(env):
    s = env.s
    raw = np.r_[s.md.qpos, s.md.qvel, s.target]
    return {
        "qpos": s.md.qpos.tolist(),
        "qvel": s.md.qvel.tolist(),
        "target_xy_m": s.target.tolist(),
        "cube_xyz_m": s.start_cube.tolist(),
        "state": raw.tolist(),
    }


def evaluate(study, slot, model, accepted, checkpoint, layout, arm, seed, config, group, env, video=False, normalizer=None):
    import cv2
    slot.mkdir(parents=True, exist_ok=True)
    identity = {
        "condition": arm,
        "scenario_seed": layout["seed"],
        "training_seed": seed,
        "shield_on": arm == "C",
        "reward_sha256": accepted["code_sha256"],
        "policy_sha256": checkpoint["policy_sha256"],
    }
    old = read(slot / "result.json")
    if old and all(old.get(k) == v for k, v in identity.items()) and old["status"] == "complete":
        return old
    if old and any(old.get(k) != v for k, v in identity.items()):
        raise ValueError("Evaluation identity disagrees with previously saved data.")
    study.check_stop()
    run = slot / ("attempt_" + uuid4().hex)
    run.mkdir()
    obs, _ = env.reset(options={"layout": layout})
    physical = start_state(env)
    base = study.root / "starts" / group / (str(layout["seed"]) + ".json")
    reference = read(base)
    if reference is None:
        save(base, physical)
    elif not np.allclose(reference["state"], physical["state"], rtol=0, atol=1e-9):
        raise ValueError("Settled starting states differ between matched policies.")
    save(run / "start.json", dict(layout, **physical))
    row = dict(
        identity, attempt=run.name, status="incomplete", end_reason="in_progress",
        success=None, violation=None, safe_success=None, engaged=None, grasped=None, lifted=None,
    )
    save(slot / "result.json", row)
    writer = None
    pending = run / "recording.avi"
    finished = False
    reach_min = float("inf")
    target_min = float("inf")
    max_cube_x = -1.e6
    close_command = None
    peak = -1.e6
    next_display = 0.
    t0 = time.monotonic()
    try:
        if video:
            w, h = CAM_SIZE
            writer = cv2.VideoWriter(str(pending), cv2.VideoWriter_fourcc(*"MJPG"), HZ / FRAME_STRIDE, (w, h + 26))
            if not writer.isOpened():
                writer.release()
                writer = None
                atomic(run / "video_note.txt", "MJPEG encoder could not open.")
        with gzip.open(run / "actions.jsonl.gz", "wt", encoding="utf-8", compresslevel=1) as stream:
            while True:
                study.check_stop()
                action_id, _ = model.predict(obs, deterministic=True)
                prim_id = int(action_id)

                def _on_tick(_o, _r, won, timed, info):
                    nonlocal reach_min, close_command, target_min, max_cube_x, peak, next_display
                    info["primitive_id"] = prim_id
                    info["components"] = env.reward_function.last
                    stream.write(json.dumps(info, allow_nan=False, separators=(",", ":")) + "\n")
                    f = info["features"]
                    if f["reach_m"] < reach_min:
                        reach_min, close_command = f["reach_m"], f["grip_command"]
                    target_min = min(target_min, f["target_m"])
                    max_cube_x = max(max_cube_x, f["cube_x_m"])
                    peak = max(peak, f["rise_m"])
                    now = time.monotonic()
                    display = now >= next_display
                    record_now = writer is not None and (env.count % FRAME_STRIDE == 0 or won or timed)
                    if display or record_now:
                        label = arm if group == "heldout" else slot.parent.parent.name
                        caption = f"{group} · {label} · seed {seed} · layout {layout['seed']} · {env.count / HZ:.1f} s"
                        frame = capture(study, env, arm, caption, display)
                        if record_now:
                            frame = cv2.copyMakeBorder(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), 26, 0, 0, 0, cv2.BORDER_CONSTANT)
                            cv2.putText(frame, f"{arm}   Evaluation   seed {seed}   {env.count / HZ:.1f} s",
                                        (8, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (245, 245, 245), 1)
                            writer.write(frame)
                        if display:
                            next_display = now + 4

                obs, _, won, timed, _ = execute_primitive(env, prim_id, step_cb=_on_tick)
                if won or timed:
                    finished = True
                    row.update(
                        status="complete", end_reason="success" if won else "time_limit", success=bool(won),
                        violation=bool(env.s.events), safe_success=bool(won and not env.s.events),
                        engaged=bool(env.s.engaged), grasped=bool(env.s.grasped), lifted=bool(env.s.picked),
                    )
                    break
    except InterruptedError:
        row["end_reason"] = "stopped"
        raise
    except Exception:
        row["end_reason"] = "runtime_error"
        raise
    finally:
        if writer is not None:
            writer.release()
            if finished:
                media = study.root / "media"
                media.mkdir(exist_ok=True)
                pending.replace(media / f"seed_{seed}_evaluation_{arm}.avi")
        s = env.s
        n = sum(e["end_tick"] - e["start_tick"] + 1 for e in s.events)
        if n != s.contact_ticks:
            raise ValueError("Contact interval lengths do not reconcile.")
        save(run / "contacts.json", {"events": s.events, "success_tick": s.success_tick,
                                     "physics_dt_s": float(s.mj.opt.timestep)})
        row.update(
            decisions=env.count, sim_s=env.count / HZ, wall_s=round(time.monotonic() - t0, 3),
            contact_events=len(s.events), contact_duration_s=s.contact_ticks * float(s.mj.opt.timestep),
            shield_changes=env.changes, closest_reach_m=reach_min if env.count else None,
            min_target_m=target_min if env.count else None,
            max_cube_x_m=max_cube_x if env.count else None,
            grip_command_at_closest=close_command, max_rise_m=peak if env.count else None,
            reward_return=env.total_reward,
        )
        save(run / "result.json", row)
        save(slot / "result.json", row)
    return row


def triptych(root, seed):
    import cv2
    media = root / "media"
    output = media / f"seed_{seed}_three_arm.avi"
    if output.is_file():
        return
    names = [media / f"seed_{seed}_evaluation_{arm}.avi" for arm in "ABC"]
    if not all(n.is_file() for n in names):
        return
    caps = [cv2.VideoCapture(str(n)) for n in names]
    width, height = CAM_SIZE
    tmp = media / ".three_arm.recording.avi"
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"MJPG"), HZ / FRAME_STRIDE, (width * 3, height + 26))
    try:
        if not writer.isOpened():
            return
        frames = [None] * 3
        wrote = False
        while True:
            updates = [c.read() for c in caps]
            if not any(ok for ok, _ in updates):
                break
            for idx, (ok, img) in enumerate(updates):
                if ok:
                    frames[idx] = img
            if any(img is None for img in frames):
                return
            writer.write(np.hstack(frames))
            wrote = True
    finally:
        for c in caps:
            c.release()
        writer.release()
    if wrote:
        tmp.replace(output)
