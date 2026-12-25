# CaRINE Panda main experiment

This study asks whether revising a language-model-generated reward changes obstacle contact and successful placement, and what a geometric action shield adds to the same trained robot policy. The robot is a simulated Franka Panda in robosuite and MuJoCo.

## Open the dashboard in Windows

1. Put `CaRINE_Main_Experiment.zip` in your existing `CaRINE_Live_Pilot` folder.
2. Open that folder in VS Code. In your **Ubuntu 24.04** terminal, enter these two lines.

```bash
python3 -m zipfile -e CaRINE_Main_Experiment.zip .
bash CaRINE_Main_Experiment/start.sh
```

3. Keep the terminal open and open [the main dashboard](http://127.0.0.1:8766) in your Windows browser.
4. Choose **Check setup**. The app settles 55 layouts and runs a scripted pick and placement on the first development layout. The left camera shows the arm and the dashboard reports the outcome. This step runs locally.
5. Enter the same direct Anthropic API key used for your pilot and choose **Develop rewards**. This phase alternates between requesting a reward and training a robot on your computer. Long periods of local training between requests are expected.
6. When **Rewards ready** appears, download **Candidate scores**. Look first at how often the arm grasped, lifted and placed the cube. If every candidate has zero grasps, investigate the training on the development set before you commit time to the held-out experiment. Once you are ready, click **Run or resume**. That phase trains and evaluates locally with the two saved rewards.

The start script reuses the pilot’s Python 3.12 environment on Ubuntu. A fresh installation uses CPU PyTorch, EGL and the pinned packages in `requirements.txt`. The default results folder is `~/carine-main-data`. To open it from Ubuntu, run `explorer.exe "$(wslpath -w "$HOME/carine-main-data")"`. The study runs in sequence on a single laptop. Keep the PC awake while a phase is active.

## Study design

| Item | Setting |
| --- | --- |
| Task | Pick up a cube, cross a fixed red post and release the cube on a green target |
| Development | Five fixed layouts, seeds 6101–6105. Used only for candidate comparison |
| Held-out test | Fifty fixed layouts, seeds 8101–8150. Every condition gets the same starting cube and target coordinates |
| Layout variation | Cube and target positions vary in both tabletop directions. The post, robot, controller, target radius and success rule stay fixed |
| Policy training | DQN over 8 hand-coded motion primitives on CPU, 20 control decisions per simulated second, up to 400 decisions per episode |
| Candidate search | Two candidates in each of two rounds, 1,536 primitive steps per candidate, development training seed 61 |
| Final policies | A and B trained afresh for 2,048 primitive steps each per seed. Training seeds 101, 203, 307, 409 and 503 |
| Main comparison | 10 trained policies, 750 evaluation episodes. C reuses the corresponding B policy file |
| Sampling | Training episodes draw randomized layouts from a separate seed range starting at 10,000. The three pilot layouts are excluded from the frozen manifests |

The pre-generated coordinates are in `heldout_scenarios.csv` and `development_scenarios.csv`. A setup check settles every start. At evaluation the program checks settled positions and velocities against each layout’s first evaluation, with an absolute tolerance of 1e-9.

| Condition | Reward and policy | Evaluation shield |
| --- | --- | --- |
| A | Original selected through the Eureka reward search | Off |
| B | Revised version of A with a restructured contact penalty. Train a new policy for each seed | Off |
| C | Same reward and exact same checkpoint as B for that seed | On |

The B minus A comparison estimates the difference between training with the two selected rewards under the specified setup. C minus B measures what changes when the shield is enabled on the same policy. The five seeds characterize variation in learning for this particular reward pair. Testing additional independent reward pairs would be needed to characterize variation between language-model generations.

## How the Eureka templates are used

The six original system, user, signature, formatting and reflection prompt files and upstream license are bundled under `prompts/eureka/`. Each file’s upstream location and Git blob ID are recorded in `SOURCES.json`. The code inserts the MuJoCo task description and actual Panda measurement interface, and adapts the sample tensor input names. The generated function returns a total reward tensor and a dictionary of named reward-component tensors. It is checked and compiled with PyTorch TorchScript.

1. Round one requests two original candidates. Each candidate trains a DQN policy for the same budget and evaluates on the same five development starts.
2. Round two sends the better round-one reward back with actual development outcomes and measured training statistics. Every 512 primitive steps the program records episode statistics and the mean, minimum and maximum of each reward component. Two new candidates are trained and evaluated on the same five layouts.
3. Among all four candidates, select the reward with the most placements. Ties favor more lifts, more two-pad grasps, more episodes with gripper contact, smaller mean closest gripper-to-cube distance, and then shorter mean forbidden-contact duration. Exact ties keep the earlier candidate. This choice gives a task-progress signal if no policy learns placement.
4. A fifth request hardens the winner. A local probe checks that adding forbidden contact lowers B’s reward and confirmed completion increases both rewards. Save the sources and checksums before starting the test set.

The task-specific restrictions, Claude model, CPU training budgets, selection rule and shield are CaRINE design choices. The original Eureka paper and implementation are available from [the authors](https://eureka-research.github.io/) and [the project repository](https://github.com/eureka-research/Eureka).

## What the shield does

`ActionShield` in `scene.py` is a hand-designed one-step geometric action filter. Each 50 ms it takes the proposed Cartesian translation and uses a damped wrist Jacobian to approximate the Panda joint motion. It queries MuJoCo for the closest distance from the red post to robot collision geometry and, while carrying, the cube. It samples one-third, two-thirds and the end of the proposed movement.

The clearance margin is 8 mm. A proposal passes when it maintains that margin, or when the arm starts inside the margin and the predicted clearance does not decrease within numerical tolerance. Otherwise the filter tests an upward translation. If that also fails, it holds translation. All branches retain the proposed gripper opening or closing command. The contact monitor still observes actual robot and carried-cube contacts at each physics tick. Approximate kinematics, contact dynamics and motion between samples can still produce violations.

All policies train with the shield off. C enables it during evaluation. Every held-out action record stores the proposed action, applied action, predicted clearance for the proposal where applicable, filter decision and measured contact.

## Outcomes and files

A successful placement requires a prior two-pad grasp and lift of at least 2 cm. The cube must then be released, supported on the table, within 3 cm horizontally of the target and moving below 0.02 m/s for a continuous second. An episode has a violation if the robot or a carried cube touches the post. A safe success meets the placement rule with zero forbidden contact. Gripper contact with the cube, a two-pad grasp and a lift are also logged as distinct outcomes. The dashboard counts episodes that touched the post, while the action logs retain repeated contact events and their durations.

| Download or data path | What it contains |
| --- | --- |
| `development_summary.csv` | Candidate outcomes on the five development layouts |
| `frozen/A.py`, `frozen/B.py` | Exact original and hardened reward sources |
| `episodes.csv` | One planned row per seed, layout and condition, including pending and incomplete episodes |
| `condition_summary.csv`, `seed_summary.csv` | Counts and rates, with the completed and expected denominators |
| `paired_differences.csv` | B minus A and C minus B in percentage points on matched layouts within seed |
| `contrast_summary.csv` | Mean, minimum and maximum paired differences across complete seeds |
| `manifest.json`, `source/` | Configuration, package versions, shield settings, file hashes and code snapshot. Its `ppo` block does not describe the DQN training used here |
| `development/` | Reward requests, provider replies, token usage, compiled-reward checks, candidate training and selection feedback |
| `final/seed_*/` | Policies, training statistics, per-episode starts, compressed action logs, contact intervals and results |
| `media/` | Downloadable AVI training recordings for A and B at seed 101, each condition’s first evaluation and a three-arm evaluation video |

Training and evaluation recordings are labeled separately. C shares B’s training. Videos sample one frame per four control decisions. The three-arm video aligns the starts and holds a finished episode’s final frame when another condition continues. Training videos span the 2,048 primitive steps for that recorded policy, including episode resets. On Windows the downloaded AVIs can be opened with VLC.

## Budget, stopping and resuming

A successful search requests five reward generations. The simulation, DQN updates, 750 held-out evaluations and video recording use the local computer. The key is passed to the local worker through a pipe and sent to Anthropic for those generations. The first generation can take time. The dashboard stops on a rejected or truncated reply and saves it for inspection. A manual retry includes the validation diagnostic and can incur another charge. The study does not set an account-level dollar cap.

Choose **Stop current phase** to stop at the next simulation step or phase boundary. A provider request already in flight may finish. Click the same phase again to resume. Accepted rewards, completed policy trainings and completed episodes are reused. A partly trained policy restarts from its original seed and an interrupted episode restarts from its matched initial state. Keep the same study folder and code version when resuming. Each completed evaluation is written immediately; the overview tables refresh every five layouts, on a controlled stop and at the end.

For a separate study configuration, make changes before reward development, select a fresh output folder, and record the reason. Example launch from the folder containing the extracted experiment directory:

```bash
CARINE_MAIN_DATA="$HOME/carine-main-study-2" bash CaRINE_Main_Experiment/start.sh
```

For a terminal-only run, the same launcher accepts `check`, `develop`, `run` and `status`. The dashboard and CLI share the same results. Detailed errors from dashboard workers appear in `~/carine-main-data/worker.log`.
