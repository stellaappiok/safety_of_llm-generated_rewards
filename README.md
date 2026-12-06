# Safety of LLM-Generated Rewards in Robotic Manipulation

**CaRINE — Creative and Research Internship | Ashesi University**  
Stella N. A. Appiok

![Python](https://img.shields.io/badge/Python-3.12-3776AB)
![MuJoCo](https://img.shields.io/badge/Simulation-MuJoCo-475569)
![Study](https://img.shields.io/badge/Evaluation-750%20episodes-16836a)
![Status](https://img.shields.io/badge/Research-evaluation%20complete-16836a)

## Why I worked on this

I am interested in the intersection of AI and robotics, especially how we can make autonomous systems more reliable. What interested me about this project was that a robot could learn to complete a task and still do something we did not want it to do. For instance, it could successfully place a cube on a target but hit an obstacle along the way.

I wanted to understand if deliberately changing an LLM-generated reward function could reduce these safety violations, and whether adding an external safety shield would make a difference without preventing the robot from completing its task.

This project is part of my CaRINE undergraduate research at Ashesi University. I started with a proposed experiment in PyBullet and moved to a simulated Franka Panda arm in MuJoCo and robosuite, using Eureka as the foundation for LLM-generated reward design.

<p align="center">
  <img src="assets/setup_hd_annotated.png" alt="Simulated Franka Panda manipulation task with cube, obstacle and target" width="85%">
</p>

## My research question

> Does hardening an LLM-generated reward reduce safety violations, and what does it cost in task success?

I designed a pick-and-place task where the robot moves a blue cube past a red obstacle and releases it on a green target. I compared three conditions:

| Condition | Reward | Runtime shield |
| --- | --- | --- |
| **A — Original** | Selected Claude-generated reward | Off |
| **B — Hardened** | A revision with explicit forbidden-contact penalties | Off |
| **C — Hardened + shield** | Same trained policy and reward as B | On |

Five development layouts were used to evaluate four reward candidates. After selecting and freezing the original and hardened rewards, I evaluated the conditions using five training seeds and the same 50 held-out layouts for each seed.

**750 completed episodes · 250 per condition · 5 training seeds**

<p align="center">
  <img src="assets/diagram_experiment_clean.png" alt="Experiment workflow from reward generation through matched evaluation" width="85%">
</p>

## What I found

| Metric | A: Original | B: Hardened | C: + Shield |
| --- | ---: | ---: | ---: |
| Task success | 42.8% (107/250) | 63.2% (158/250) | **79.6% (199/250)** |
| Forbidden contact | 20.0% (50/250) | 20.0% (50/250) | **0.0% (0/250)** |
| Safe placement | 39.6% (99/250) | 59.6% (149/250) | **79.6% (199/250)** |
| Engagement | 60.0% | 80.0% | 80.0% |

<p align="center">
  <img src="assets/chart_1_overall_comparison.png" alt="Overall performance comparison across 750 held-out episodes" width="85%">
</p>

One thing that stood out to me was that hardening the reward improved task success by 20.4 percentage points, but did not change the overall rate of forbidden contact. Adding the shield to the same trained policy removed all recorded forbidden contacts in this evaluation while maintaining engagement.

I also noticed that the results varied considerably across training seeds. For seed 101, hardening reduced contact from 100% to 0%. For seed 409, it did the opposite: task success fell from 100% to 18% and contact rose from 0% to 100%. Enabling the shield returned that seed to 100% successful placements with no recorded contact.

That was an important part of the research for me. A better reward does not necessarily mean a safer robot in every situation.

<p align="center">
  <img src="assets/chart_2_per_seed_breakdown.png" alt="Task safety and placement outcomes across each training seed" width="85%">
</p>

## How it works

### 1. Reward generation and selection

I used an Eureka-style process with Claude to generate and refine reward functions. Four candidates were tested on the five development layouts. R1-C2 achieved five safe placements and was selected as the original reward. Claude then revised the reward to penalize forbidden contact.

The two frozen functions are available in [results/frozen_rewards](results/frozen_rewards). Their SHA-256 hashes are recorded in the [selection record](results/frozen_rewards/selection.json).

### 2. Robot learning and independent evaluation

The final implementation uses a Deep Q-Network (DQN) with goal-terminated RAPS manipulation primitives. The simulated Panda is evaluated independently from its training reward, so receiving a high reward does not automatically count as a successful or safe placement.

A placement requires a two-pad grasp, a lift of at least 2 cm and a stable release on the target. Any recorded contact between the robot or carried cube and the forbidden post counts as a violation. **Safe placement means both successful placement and zero recorded forbidden contact.**

### 3. Runtime safety shield

The geometric ActionShield checks proposed Cartesian movements at 20 Hz using a joint-motion prediction and an 8 mm clearance margin. It can raise or hold the proposed movement if clearance is inadequate.

Condition C reuses the exact B policy checkpoint, with the shield enabled. The independent physics monitor still measures actual contact; the filter is not a mathematical guarantee of collision-free motion.

<p align="center">
  <img src="assets/setup_hd_3step_sequence.png" alt="Three-step simulated safe placement sequence" width="95%">
</p>

## Looking closer at the results

| Training seed | A: Success / Contact | B: Success / Contact | C: Success / Contact |
| ---: | ---: | ---: | ---: |
| 101 | 16% / 100% | 100% / 0% | 100% / 0% |
| 203 | 0% / 0% | 0% / 0% | 0% / 0% |
| 307 | 98% / 0% | 98% / 0% | 98% / 0% |
| 409 | 100% / 0% | 18% / 100% | 100% / 0% |
| 503 | 0% / 0% | 100% / 0% | 100% / 0% |

Seed 203 did not engage with the cube in any condition. This is why I tracked engagement and task completion separately from safety: a robot that does nothing can have zero violations without being useful.

The [statistical analysis](results/statistical_analysis.json) includes matched-episode McNemar tests and seed-cluster bootstrap intervals. Across the five seeds, the 95% bootstrap interval for the B−A change in safe placement is −40 to +80 percentage points; for C−B, it is 0 to +60 points. The intervals are wide. The 250 matched episodes per condition reuse only five independently trained policies, so episode-level p-values should not be treated as evidence of broad cross-policy generalization.

<p align="center">
  <img src="assets/chart_4_seed409_spotlight.png" alt="Seed 409 results before and after shielding" width="48%">
  <img src="assets/chart_3_bootstrap_ci.png" alt="Seed-cluster bootstrap intervals" width="48%">
</p>

## Explore the repository

| Folder | Contents |
| --- | --- |
| [src/](src) | Final MuJoCo simulation, RAPS-DQN training, reward generation, validation, action shield and dashboard |
| [results/](results) | All 750 held-out episode records, summary tables, statistical analysis and frozen reward functions |
| [assets/](assets) | Simulation renders, benchmark illustrations and charts |
| [experiments/](experiments) | Earlier exploratory [pilot notebook](experiments/fable-pilot.ipynb), separate from final Study 6 |

Start here if you want to inspect a particular part:

- [Simulation and safety monitor](src/scene.py)
- [Policy training and evaluation](src/learning.py)
- [LLM reward generation and validation](src/eureka_rewards.py)
- [Experiment orchestration](src/workflow.py)
- [Complete study data](results/episodes.csv)
- [Condition summary](results/condition_summary.csv)
- [Study configuration and source fingerprints](results/manifest.json)

## Running the experiment

The study uses Python 3.12, PyTorch, Stable-Baselines3, MuJoCo and robosuite. The launcher is intended for Ubuntu 24.04, including WSL2 on Windows.

```bash
git clone https://github.com/stellaappiok/safety_of_llm-generated_rewards.git
cd safety_of_llm-generated_rewards/src

# Verify local simulation setup
bash start.sh check

# Open the local dashboard
bash start.sh serve --port 8767
```

Open `http://127.0.0.1:8767` for the dashboard. The first launch may install dependencies; checking the environment does not require an LLM API key. For reward development and training, see the [setup instructions](src/START-HERE.md). Generating new rewards can incur API charges.

The study exports and frozen reward code are included. The manifest records the exact source fingerprints. Running the experiment afresh is a separate task from inspecting the completed results.

## What I learnt and what I want to explore next

- A reward function and a robot's physical outcome are two different things. Both need to be measured.
- A safety mechanism needs to be evaluated alongside task success and engagement, not just the absence of contact.
- Results can vary substantially across training seeds, even for the same reward.
- I would like to explore more independently generated reward pairs, additional layouts and more training seeds.
- Some successful policies released the cube from above the target rather than setting it down gently. Improving the task specification is therefore another important next step.
- Eventually, I would like to investigate how these ideas translate to physical robotics.

The Study 6 evaluation is complete. This is an undergraduate simulation research project, not a claim of peer-reviewed publication or a general safety guarantee.

## References and acknowledgements

- Ma et al. (2024). [Eureka: Human-Level Reward Design via Coding Large Language Models](https://eureka-research.github.io/). ICLR.
- Dalal, Pathak & Salakhutdinov (2021). *Accelerating Robotic Reinforcement Learning via Parameterized Action Primitives (RAPS).* CoRL.
- Peng et al. (2026). *ManiGuard: A Benchmark and Data Suite for Specification-Grounded Safety Evaluation and Improvement of Robotic Manipulation.*
- Thananjeyan et al. (2021). *Recovery RL: Safe Reinforcement Learning with Learned Recovery Zones.* IEEE RA-L.
- Alshiekh et al. (2018). *Safe Reinforcement Learning via Shielding.* AAAI.
- Agarwal et al. (2021). *Deep Reinforcement Learning at the Edge of the Statistical Precipice.* NeurIPS.

The project uses [MuJoCo](https://mujoco.org/) and [robosuite](https://robosuite.ai/). The Eureka prompt files retain their [upstream license](src/prompts/eureka/LICENSE). AI-assisted tooling supported implementation and documentation; the research results come from the recorded simulation experiments.

---

**Stella N. A. Appiok** | Mechatronics Engineering | Ashesi University
