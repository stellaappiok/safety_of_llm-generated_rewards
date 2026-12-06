"""Select rewards on development starts, freeze them, then run the held-out experiment."""
from contextlib import ExitStack
from statistics import mean

from common import CONDITIONS, atomic, read, save, utc
from eureka_rewards import Reward, digest, generate, request_message
from learning import evaluate, load_normalizer, load_policy, train, triptych
from reporting import aggregate, episode_slot
from scene import Bench
from study import table


def score(rows):
    counts={k:sum(int(row[k]) for row in rows) for k in ("success","lifted","grasped","engaged","violation","safe_success")}
    return dict(counts,n=len(rows),mean_closest_reach_m=mean(r["closest_reach_m"] for r in rows),
                mean_contact_s=mean(r["contact_duration_s"] for r in rows),
                mean_max_rise_m=mean((r.get("max_rise_m") or 0.) for r in rows),
                mean_max_cube_x_m=mean((r.get("max_cube_x_m") if r.get("max_cube_x_m") is not None else -1.) for r in rows),
                mean_min_target_m=mean((r.get("min_target_m") if r.get("min_target_m") is not None else 1.) for r in rows))


def ranking(candidate):
    s=candidate["development"]
    return (s["success"],s["safe_success"],s["lifted"],-s["mean_min_target_m"],s["mean_max_cube_x_m"],
            s["mean_max_rise_m"],s["grasped"],s["engaged"],-s["mean_closest_reach_m"],-s["mean_contact_s"])


def frozen_pair(root):
    directory=root/"frozen"
    selection=read(directory/"selection.json")
    if not selection:
        raise ValueError("Develop rewards first to freeze a pair before held-out evaluation.")
    rewards={arm:read(directory/(arm+".json")) for arm in ("A","B")}
    for arm,reward in rewards.items():
        if not reward or digest(reward["code"])!=selection["rewards"][arm] or reward["code_sha256"]!=selection["rewards"][arm]:
            raise ValueError("The frozen reward hashes disagree.")
        if (directory/(arm+".py")).read_text()!=reward["code"]:
            raise ValueError("A frozen reward source file changed.")
    return rewards


def develop(study,config,key,send=request_message):
    directory=study.root/"frozen"
    if (directory/"selection.json").is_file():
        frozen_pair(study.root)
        return read(directory/"selection.json")
    candidates=[]
    parent=None
    seed=config["development_training_seed"]
    for round_id in range(1,config["rounds"]+1):
        current=[]
        for index in range(1,config["candidates_per_round"]+1):
            study.check_stop()
            label=f"R{round_id}-C{index}"
            slot=study.root/"development"/label
            study.progress("Developing rewards",f"{label} · generating or restoring reward")
            accepted=generate(slot/"reward","original" if round_id==1 else "reflect",label,parent,config,key,send)
            trained=train(study,slot/"training",accepted,seed,config["candidate_steps"],config,label,"A")
            model=load_policy(slot/"training"/trained["policy"])
            env=Bench(Reward(accepted["code"]),episode_limit=config["episode_limit"])
            try:
                normalizer=load_normalizer(slot/"training",trained,env)
                rows=[]
                for layout in config["development"]:
                    study.progress("Checking candidate",f"{label} · development layout {layout['seed']}")
                    rows.append(evaluate(study,slot/"episodes"/str(layout["seed"]),model,accepted,trained,layout,"A",
                                         seed,config,"development",env,normalizer=normalizer))
            finally: env.close()
            candidate={"label":label,"code":accepted["code"],"code_sha256":accepted["code_sha256"],
                       "development":score(rows),"training":trained["checkpoints"]}
            save(slot/"feedback.json",candidate)
            current.append(candidate)
            candidates.append(candidate)
            table(study.root/"development_summary.csv",[{"candidate":c["label"],**c["development"],
                                                        "code_sha256":c["code_sha256"]} for c in candidates])
        best=max(current,key=ranking)
        parent={"code":best["code"],"feedback":{"candidate":best["label"],"development":best["development"],
                                               "training":best["training"]}}
    winner=max(candidates,key=ranking)
    first=read(study.root/"development"/winner["label"]/"reward"/"accepted.json")
    study.check_stop()
    study.progress("Hardening reward",f"Revising selected {winner['label']} with an explicit forbidden-contact penalty")
    second=generate(study.root/"development"/"hardening","harden","B",{"code":first["code"]},config,key,send)
    for arm,item in (("A",first),("B",second)):
        save(directory/(arm+".json"),item)
        atomic(directory/(arm+".py"),item["code"])
    selection={"frozen":utc(),"winner":winner["label"],"development":winner["development"],
               "round_one_parent":max(candidates[:config["candidates_per_round"]],key=ranking)["label"],
               "rewards":{"A":first["code_sha256"],"B":second["code_sha256"]},
               "note":("No candidate placed the cube on a development start. Review engagement and grasp counts before "
                       "committing to the full run.") if not winner["development"]["success"] else ""}
    save(directory/"selection.json",selection)
    return selection


def run_main(study,config):
    rewards=frozen_pair(study.root)
    seeds=config["training_seeds"]
    summary=aggregate(study.root,config)
    if summary["completed"]==summary["expected"]:
        return summary
    try:
        for seed in seeds:
            study.check_stop()
            training_dir=study.root/"final"/f"seed_{seed}"/"training"
            checkpoints={}
            models={}
            for arm,item in rewards.items():
                slot=training_dir/arm
                checkpoints[arm]=train(study,slot,item,seed,config["main_steps"],config,
                                      f"Final policy {arm} · seed {seed}",arm,record=seed==seeds[0])
                models[arm]=load_policy(slot/checkpoints[arm]["policy"])
            with ExitStack() as stack:
                envs={}
                normalizers={}
                for arm in CONDITIONS:
                    origin="B" if arm=="C" else arm
                    envs[arm]=Bench(Reward(rewards[origin]["code"]),shield=arm=="C",episode_limit=config["episode_limit"])
                    stack.callback(envs[arm].close)
                for arm in rewards:
                    normalizers[arm]=load_normalizer(training_dir/arm,checkpoints[arm],envs[arm])
                for index,layout in enumerate(config["heldout"],1):
                    for arm in CONDITIONS:
                        study.check_stop()
                        origin="B" if arm=="C" else arm
                        slot=episode_slot(study.root,seed,layout["seed"],arm)
                        study.progress("Held-out evaluation",f"Seed {seed} · layout {index}/{len(config['heldout'])} · {arm}")
                        evaluate(study,slot,models[origin],rewards[origin],checkpoints[origin],layout,arm,seed,config,
                                 "heldout",envs[arm],video=seed==seeds[0] and index==1,normalizer=normalizers[origin])
                    if index==1 and seed==seeds[0]: triptych(study.root,seed)
                    if index%5==0: aggregate(study.root,config)
    finally:
        summary=aggregate(study.root,config)
    if summary["completed"]!=summary["expected"]:
        raise RuntimeError("A held-out evaluation is missing. See episodes.csv.")
    return summary
