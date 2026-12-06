"""Summaries use independent measured outcomes and matched layouts within training seed."""
from collections import defaultdict
from statistics import mean

from common import CONDITIONS, read, save
from study import table

OUTCOMES=("success","violation","safe_success","engaged","grasped","lifted")
METRICS=("success","violation","safe_success")
FIELDS=("training_seed","scenario_seed","condition","status","end_reason","success","violation",
        "safe_success","engaged","grasped","lifted","decisions","sim_s","wall_s","contact_events",
        "contact_duration_s","shield_changes","closest_reach_m","grip_command_at_closest",
        "max_rise_m","reward_return","shield_on","policy_sha256","reward_sha256","attempt")


def episode_slot(root, seed, scenario, arm):
    return root/"final"/f"seed_{seed}"/"episodes"/str(scenario)/arm


def fraction(num,den):
    return num/den if den else None


def rates(rows, expected):
    engaged=[r for r in rows if r["engaged"]]
    n=len(rows)
    answer={"expected":expected,"completed":n,"pending_or_incomplete":expected-n}
    for name in OUTCOMES:
        count=sum(int(r[name]) for r in rows)
        answer[name+"_count"]=count
        answer[name+"_rate"]=fraction(count,n)
    answer.update(engaged_violation_rate=fraction(sum(r["violation"] for r in engaged),len(engaged)),
                  mean_events_per_episode=fraction(sum(r["contact_events"] for r in rows),n),
                  mean_contact_seconds=fraction(sum(r["contact_duration_s"] for r in rows),n),
                  shield_changes=sum(r["shield_changes"] for r in rows),
                  shield_change_rate=fraction(sum(r["shield_changes"] for r in rows),sum(r["decisions"] for r in rows)))
    return answer


def aggregate(root,config):
    scenarios=[x["seed"] for x in config["heldout"]]
    seeds=config["training_seeds"]
    episodes=[]
    seed_summaries=[]
    differences=[]
    by_arm=defaultdict(list)
    for seed in seeds:
        by_condition={arm:{} for arm in CONDITIONS}
        for scenario in scenarios:
            for arm in CONDITIONS:
                row=read(episode_slot(root,seed,scenario,arm)/"result.json",
                         {"training_seed":seed,"scenario_seed":scenario,"condition":arm,"status":"pending"})
                episodes.append({f:row.get(f) for f in FIELDS})
                if row["status"]=="complete":
                    by_condition[arm][scenario]=row
                    by_arm[arm].append(row)
        for arm in CONDITIONS:
            seed_summaries.append(dict(training_seed=seed,condition=arm,
                                       **rates(list(by_condition[arm].values()),len(scenarios))))
        for left,right in (("A","B"),("B","C")):
            first,second=by_condition[left],by_condition[right]
            paired=sorted(first.keys() & second.keys())
            record={"contrast":right+"-"+left,"training_seed":seed,"matched_scenarios":len(paired),
                    "expected_scenarios":len(scenarios)}
            for name in METRICS:
                record[name+"_difference_pp"]=fraction(sum(100*(int(second[i][name])-int(first[i][name])) for i in paired),len(paired))
            differences.append(record)
    conditions=[dict(condition=arm,**rates(by_arm[arm],len(scenarios)*len(seeds))) for arm in CONDITIONS]
    contrasts=[]
    for contrast in ("B-A","C-B"):
        complete=[r for r in differences if r["contrast"]==contrast and r["matched_scenarios"]==len(scenarios)]
        row={"contrast":contrast,"complete_seeds":len(complete),"expected_seeds":len(seeds)}
        for name in METRICS:
            values=[r[name+"_difference_pp"] for r in complete]
            for fn in (mean,min,max):
                row[name+"_"+fn.__name__+"_pp"]=fn(values) if values else None
        contrasts.append(row)
    for name,rows in (("episodes",episodes),("seed_summary",seed_summaries),("condition_summary",conditions),
                      ("paired_differences",differences),("contrast_summary",contrasts)):
        table(root/(name+".csv"),rows)
    summary={"completed":sum(c["completed"] for c in conditions),"expected":len(episodes),
             "conditions":conditions,"contrasts":contrasts}
    save(root/"summary.json",summary)
    return summary
