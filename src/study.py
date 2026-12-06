"""Design, settling checks, study provenance, and resumable state."""
import csv
import hashlib
import io
import platform
import time
from importlib import metadata
from pathlib import Path

from common import APP, HZ, LOGGER_VERSION, atomic, read, save, utc


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as inp:
        for block in iter(lambda: inp.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def table(path, rows, fields=None):
    buf=io.StringIO(newline="")
    fields=fields or (list(rows[0]) if rows else [])
    writer=csv.DictWriter(buf,fieldnames=fields,lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic(path,buf.getvalue())


def layouts(name):
    with (APP/(name+"_scenarios.csv")).open(newline="") as stream:
        return [{"seed":int(r["scenario_seed"]),
                 "cube_xy_m":[float(r["cube_x_m"]),float(r["cube_y_m"])],
                 "target_xy_m":[float(r["target_x_m"]),float(r["target_y_m"])]} for r in csv.DictReader(stream)]


def design():
    config=read(APP/"study_plan.json")
    config.update(development=layouts("development"),heldout=layouts("heldout"))
    for key,expected in (("heldout",50),("development",5)):
        group=config[key]
        if len(group)!=expected or len({r["seed"] for r in group})!=expected:
            raise ValueError(f"Expected {expected} unique {key} scenarios.")
        if len({tuple(r["cube_xy_m"]+r["target_xy_m"]) for r in group})!=len(group):
            raise ValueError("Duplicate physical layouts.")
    dev={r["seed"] for r in config["development"]}
    test={r["seed"] for r in config["heldout"]}
    if dev & test or (dev|test)&{7101,7102,7103} or min(dev|test)<0 or max(dev|test)>=10000:
        raise ValueError("Development, held-out, pilot and randomized training layout seeds must be disjoint.")
    if len({tuple(r["cube_xy_m"]+r["target_xy_m"]) for r in config["development"]+config["heldout"]})!=55:
        raise ValueError("Development and held-out layouts overlap.")
    if len(config["training_seeds"])!=5 or len(set(config["training_seeds"]))!=5 or config["development_training_seed"] in config["training_seeds"]:
        raise ValueError("Configure five distinct main training seeds and a different development seed.")
    for key in ("candidate_steps","main_steps","checkpoint_interval"):
        if type(config[key])!=int or config[key]<128 or config[key]%128:
            raise ValueError(key+" must be a positive multiple of 128 for PPO.")
    if (config["rounds"],config["candidates_per_round"],config["episode_limit"])!=(2,2,400):
        raise ValueError("This study uses two rounds of two candidates and 400-decision episodes.")
    return config


def manifest(root, config):
    root=Path(root)
    files=[*APP.glob("*.py"), APP/"study_plan.json", APP/"heldout_scenarios.csv",
           APP/"development_scenarios.csv", APP/"requirements.txt", *sorted((APP/"prompts/eureka").glob("*"))]
    hashes={str(p.relative_to(APP)):sha(p) for p in files}
    packages={n:metadata.version(n) for n in ("mujoco","robosuite","torch","stable-baselines3","numpy","gymnasium")}
    plan={"config":config,"sources":hashes,"packages":packages,"python":platform.python_version(),
          "logger_version":LOGGER_VERSION,"hz":HZ,
          "shield":{"type":"geometric one-control-step action filter","margin_m":.008,"horizon_s":1/HZ,
                    "sample_fractions":[.33,.67,1.],"fallbacks":["raise","hold_translation"]},
          "conditions":{"A":"selected original, shield off","B":"hardened, shield off","C":"same B checkpoint, shield on"},
          "ppo":{"device":"cpu","learning_rate":.0003,"rollout":1024,"batch":64,"epochs":10,"gamma":.995,
                 "gae_lambda":.95,"clip_range":.2,"target_kl":.02,"ent_coef":.001,"log_std_init":-.8,
                 "network":[128,128],"vec_normalize_obs":True,"vec_normalize_reward":False,"parallel_envs":4},
          "rank_rule":["placements","lifted_episodes","two_pad_grasp_episodes","touched_episodes",
                       "smaller_mean_closest_reach","shorter_mean_forbidden_contact","earlier_candidate_on_tie"]}
    before=read(root/"manifest.json")
    if before and any(before.get(k)!=v for k,v in plan.items()):
        raise ValueError("This folder already contains a different study design, software version or source. Select a new CARINE_MAIN_DATA folder or restore the original version.")
    if not before:
        for path in files:
            atomic(root/"source"/path.relative_to(APP),path.read_bytes())
        save(root/"manifest.json",dict(plan,created=utc()))
    return plan


class Study:
    def __init__(self, root):
        self.root=Path(root)
        self.root.mkdir(parents=True,exist_ok=True)

    def progress(self, phase, detail, **fields):
        save(self.root/"progress.json",dict(phase=phase,detail=detail,updated=utc(),**fields))
        print(phase,"|",detail,flush=True)

    def check_stop(self):
        if (self.root/"STOP").exists():
            raise InterruptedError("Stopped. Completed checkpoints and evaluations are available for resume.")


def physics_check(study, config):
    from scene import Bench, POST, reference_command
    from preview import capture
    results=[]
    env=Bench(None)
    try:
        for group in ("development","heldout"):
            for row in config[group]:
                study.check_stop()
                env.reset(options={"layout":row})
                results.append({"set":group,"seed":row["seed"],"start_cube_m":env.s.start_cube.tolist(),
                                "start_target_m":env.s.target.tolist(),"post_m":POST.tolist()})
        study.progress("Checking setup","Testing a scripted pick and placement on a development start")
        env.reset(options={"layout":config["development"][0]})
        next_preview=0.
        for _ in range(config["episode_limit"]):
            study.check_stop()
            _,_,win,done,_=env.step(reference_command(env))
            if time.monotonic()>=next_preview or win or done:
                capture(study,env,"A",f"Setup check · scripted arm · {env.count/HZ:.1f} s",True)
                next_preview=time.monotonic()+.9
            if win or done: break
        reference={"picked":bool(env.s.picked),"placed":bool(win),"contact_events":len(env.s.events)}
    finally: env.close()
    obj={"created":utc(),"settled":results,"scripted_reference":reference,
         "note":"Setup measurements only. The scripted reference is excluded from learning and all results."}
    save(study.root/"setup_check.json",obj)
    return obj
