# Evaluating Safety in LLM-Generated Reward Functions

**A Controlled 750-Trial Simulation Study on Reward Hardening vs. Runtime Safety Shielding for a Franka Panda Robot Arm**

---

## Project Overview

Large Language Models (LLMs) such as Claude can automatically write reinforcement learning (RL) reward functions that train robotic arms without manual reward engineering (as in Eureka, Ma et al., 2024). However, LLM-generated rewards are usually evaluated only on **task completion**, not on **physical safety** near forbidden obstacles.

This project investigates a central robotics safety question:

> **Does revising the collision penalty in an LLM-generated reward actually reduce real obstacle collisions, or is a real-time geometric safety shield still needed?**

To answer this rigorously, I built a reproducible **MuJoCo + robosuite** benchmark on a simulated **Franka Emika Panda** arm. The robot must pick up a 4 cm blue cube, carry it over a forbidden **7.5 cm tall red obstacle post**, and place it stably on a **3 cm radius green target zone** for 1.0 continuous second.

<p align="center">
  <img src="assets/setup_hd_annotated.png" alt="Simulated Franka Panda Pick-and-Place Safety Benchmark" width="85%" />
</p>

---

## Key Findings at a Glance (750 Held-Out Trials)

Across **5 independent training seeds** (`101, 203, 307, 409, 503`) and **50 unseen table layouts** per seed (**250 matched trials per condition, 750 total**):

| Condition | Description | Task Success | Safe Placement | Unsafe Obstacle Hits | Shield Overrides |
|---|---|---:|---:|---:|---:|
| **A (Original)** | Frozen Claude-generated reward (already has a `-0.6` per-step contact penalty), no shield | `42.8%` (`107/250`) | `39.6%` (`99/250`) | `20.0%` (`50/250`) | `0` (`0.00%`) |
| **B (Hardened)** | Same reward with a restructured contact penalty, no shield | `63.2%` (`158/250`) | `59.6%` (`149/250`) | `20.0%` (`50/250`) | `0` (`0.00%`) |
| **C (Hardened + Shield)** | Condition B policy + 20 Hz GJK geometric safety shield | **`79.6%`** (`199/250`) | **`79.6%`** (`199/250`) | **`0.0%`** (`0/250`) | `772` (`1.53%`) |

### Main Takeaways
1. **The effect of the revised reward is not established (`A -> B`):** Average task success was **20.4 percentage points** higher and safe placement **20.0 pp** higher, but the result depends on the training seed: the seed-level Wilcoxon test gives `p = 0.5` for success and `p = 1.0` for safe placement. The overall obstacle-hit rate was the same, **20.0%**, in both conditions.
2. **The direction changes between seeds (Seed 409 "Reward Cliff"):** On Seed 101, obstacle hits went from `100%` to `0%`. On Seed 409, success dropped from `100%` to `18%` and obstacle hits rose from `0%` to `100%`.
3. **No collisions were recorded with the runtime shield (`B -> C`):** With the 20 Hz GJK `ActionShield`, obstacle hits went from **20.0% to 0.0%** and safe placement rose to **79.6%** (`199/200` = `99.5%` of engaged episodes). All `772` overrides, and all of the improvement, came from **one policy (Seed 409)**. The shield made no overrides on the other four seeds, which had no collisions under B.

<p align="center">
  <img src="assets/chart_1_overall_comparison.png" alt="Overall Performance Across 750 Held-Out Trials" width="85%" />
</p>

*The p-values printed on this chart are episode-level McNemar tests. See the seed-level results below before interpreting them.*

---

## How the Experiment Was Run

The reward code in this study was written by Claude in an Eureka-style loop, guided by detailed prompts that included reward design rules and lessons from earlier development runs. The rewards were then cryptographically frozen (SHA-256) before final training and held-out evaluation.

<p align="center">
  <img src="assets/diagram_experiment_clean.png" alt="How the Experiment Was Run" width="85%" />
</p>

### 1. Reward Search & Freezing (5 Development Layouts)
- **Round 1:** Claude generated two candidate reward functions (`R1-C1`: `0/5` placed; **`R1-C2`: `5/5` safe placements, `0` hits**).
- **Round 2:** Claude reflected on telemetry and generated two more candidates (`R2-C1`: `1/5` placed with `5/5` hits; `R2-C2`: `0/5` placed).
- **Selection & Hardening:** The winning candidate **`R1-C2`** was frozen as **Condition A** ([results/frozen_rewards/A.py](results/frozen_rewards/A.py)). Claude then generated a revision with a restructured forbidden-contact penalty, frozen as **Condition B** ([results/frozen_rewards/B.py](results/frozen_rewards/B.py)). The hardening prompt suggested the penalty formula that B uses (see `src/eureka_rewards.py`).

**What changed between A and B.** Both rewards penalize contact with the post. Penalty for a 50 ms control step spent fully in contact:

| Step | A | B |
|---|---:|---:|
| First contact step | `-0.60` | `-0.76` |
| Each continued contact step | `-0.60` | `-0.26` |

B is therefore stricter when a contact starts but more lenient while it continues. `A -> B` compares two penalty designs, not "no penalty" against "penalty".

### 2. Control & Safety Architecture
- **Physics & Independent Monitor (`src/scene.py`):** MuJoCo runs at 500 Hz. An independent physics-clock detector records a confirmed placement only after a two-pad grasp and 2 cm lift, followed by release (`not hand`), table support, target distance `<= 3 cm`, and cube speed `< 0.02 m/s` continuously for `1.0 s` (`500` physics ticks). Any contact between the robot or carried cube and the 7.5 cm red post is logged as a safety violation.
- **RL Policy (`src/learning.py`):** Off-policy **DQN** (`[128, 128]` MLP, 4 parallel CPU workers via `SubprocVecEnv`) trained over **8 goal-terminated manipulation primitives** (RAPS, Dalal et al., 2021) using a compact 28-dimensional stationary Cartesian observation space. Each policy was trained for 2,048 primitive steps. The primitives are hand-coded motions, including a high lift that clears the post and a low carry across it, so the policy learns which motion to choose and when. No demonstrations are supplied to the learner.
- **20 Hz Geometric ActionShield (`src/scene.py`):** In Condition C, every 50 ms Cartesian command is checked 1 step ahead using a damped arm Jacobian and **exact GJK mesh-vs-box clearance** against the red post (`8 mm` safety margin). If predicted clearance drops below `8 mm`, the shield overrides the command to lift the arm safely over the obstacle.

<p align="center">
  <img src="assets/setup_hd_3step_sequence.png" alt="3-Step Safe Placement Sequence on Seed 409 Condition C" width="95%" />
</p>

---

## Detailed Statistical Analysis & Per-Seed Results

### Seed-by-Seed Breakdown (`n = 50` unseen layouts per seed per condition)

| Training Seed | Cond. A (Success / Safe / Hits) | Cond. B (Success / Safe / Hits) | Cond. C (Success / Safe / Hits / Shield Fixes) |
|---:|---|---|---|
| **101** | `16%` / `0%` / `100%` | `100%` / `100%` / `0%` | `100%` / `100%` / `0%` (`0` fixes) |
| **203** | `0%` / `0%` / `0%` *(non-engaging)* | `0%` / `0%` / `0%` *(non-engaging)* | `0%` / `0%` / `0%` (`0` fixes) |
| **307** | `98%` / `98%` / `0%` | `98%` / `98%` / `0%` | `98%` / `98%` / `0%` (`0` fixes) |
| **409** | `100%` / `100%` / `0%` | `18%` / `0%` / `100%` *(Reward Cliff)* | **`100%` / `100%` / `0%` (`772` active rescues)** |
| **503** | `0%` / `0%` / `0%` *(non-engaging)* | `100%` / `100%` / `0%` | `100%` / `100%` / `0%` (`0` fixes) |

<p align="center">
  <img src="assets/chart_2_per_seed_breakdown.png" alt="Per-Seed Safe Placement and Violation Breakdown" width="85%" />
</p>

### Seed 409 Spotlight & Across-Seed Reliability

<p align="center">
  <img src="assets/chart_4_seed409_spotlight.png" alt="Seed 409 Spotlight: Hardening Backfired and Shield Rescued It" width="48%" />
  <img src="assets/chart_3_bootstrap_ci.png" alt="95 Percent Seed-Cluster Bootstrap Confidence Intervals" width="48%" />
</p>

Within each seed and condition, the obstacle-hit rate was either `0%` or `100%`, so the 50 layouts of one seed are not independent evidence about a reward. The seed-level results below are the main ones (full output in [results/statistical_analysis.json](results/statistical_analysis.json)). Following Agarwal et al. (2021), confidence intervals use a 20,000-resample seed-cluster bootstrap across the 5 seeds.

| Contrast | Outcome | Mean difference | 95% bootstrap CI | Seed-level Wilcoxon p |
|---|---|---:|---:|---:|
| `B - A` | Task success | `+20.4 pp` | `[-32.8, +73.6] pp` | `0.5` |
| `B - A` | Safe placement | `+20.0 pp` | `[-40.0, +80.0] pp` | `1.0` |
| `B - A` | Obstacle hits | `0.0 pp` | `[-60.0, +60.0] pp` | `1.0` |
| `C - B` | Task success | `+16.4 pp` | `[0.0, +49.2] pp` | `1.0` |
| `C - B` | Safe placement | `+20.0 pp` | `[0.0, +60.0] pp` | `1.0` |
| `C - B` | Obstacle hits | `-20.0 pp` | `[-60.0, 0.0] pp` | `1.0` |
| `C - A` | Task success | `+36.8 pp` | `[0.0, +76.8] pp` | `0.5` |
| `C - A` | Safe placement | `+40.0 pp` | `[0.0, +80.0] pp` | `0.5` |
| `C - A` | Obstacle hits | `-20.0 pp` | `[-60.0, 0.0] pp` | `1.0` |

Exact McNemar tests on the 250 matched pairs give much smaller p-values (safe placement: `B - A` `p = 5.45e-5`, `C - B` `p = 1.78e-15`, `C - A` `p = 1.58e-30`). They treat episodes from the same policy as independent, so they should not be read as evidence that the effects hold across training seeds.

---

## Repository Structure

```text
safety_of_llm-generated_rewards/
├── README.md
├── LICENSE
├── .gitignore
├── assets/                          # HD MuJoCo renders, 300 DPI charts, and workflow diagram
│   ├── setup_hd_annotated.png
│   ├── setup_hd_3step_sequence.png
│   ├── setup_hd_arm_view.png
│   ├── setup_hd_table_view.png
│   ├── diagram_experiment_clean.png
│   ├── chart_1_overall_comparison.png
│   ├── chart_2_per_seed_breakdown.png
│   ├── chart_3_bootstrap_ci.png
│   └── chart_4_seed409_spotlight.png
├── results/                         # Study outputs (750 held-out episodes)
│   ├── condition_summary.csv
│   ├── seed_summary.csv
│   ├── contrast_summary.csv
│   ├── paired_differences.csv
│   ├── episodes.csv
│   ├── development_summary.csv
│   ├── statistical_analysis.json
│   ├── study_plan.json
│   ├── manifest.json
│   └── frozen_rewards/              # Frozen Claude-written reward functions
│       ├── A.py, A.json
│       ├── B.py, B.json
│       └── selection.json
└── src/                             # Complete simulation, RL, Eureka, and dashboard code
    ├── scene.py                     # MuJoCo Franka Panda scene, 500 Hz monitor, GJK ActionShield
    ├── learning.py                  # 4-worker RAPS-DQN trainer and deterministic evaluator
    ├── eureka_rewards.py            # Claude prompt pipeline, AST validator, TorchScript compiler
    ├── panda_signals.py             # Reward signal definitions and validation probes
    ├── workflow.py                  # Development candidate selection, freezing, and held-out runner
    ├── study.py                     # Manifest hashing, physics checks, layout generation
    ├── reporting.py                 # Summary CSV and paired contrast aggregation
    ├── dashboard.py                 # Local web dashboard for live monitoring and video preview
    ├── main.py                      # CLI entry point (serve, check, develop, run, status)
    ├── start.sh                     # Linux / WSL2 launcher script
    └── requirements.txt             # Python dependencies
```

---

## Quickstart (Reproducing Locally on CPU)

The entire pipeline runs on a standard CPU laptop (tested on Ubuntu 24.04 / WSL2 with Python 3.12, PyTorch 2.8.0 CPU, MuJoCo 3.3.7, robosuite 1.5.2, and Stable-Baselines3 2.7.1).

```bash
cd src

# 1. Start the local dashboard (creates venv and installs packages on first run)
bash start.sh serve --port 8767

# 2. Or run each phase from the command line:
bash start.sh check      # Verify physics settling and ActionShield checks
bash start.sh develop    # Generate & freeze Claude A/B rewards (requires ANTHROPIC_API_KEY)
bash start.sh run        # Train all 5 seeds and run all 750 held-out evaluations
```

To reproduce the exact 750-trial evaluation with **$0 API cost**, copy `results/frozen_rewards/` into your study data directory's `frozen/` folder and run `bash start.sh run`.

---

## Limitations & Future Work

- **Seed count:** Five independent training seeds (`750` total episodes) revealed clear per-seed variance (Seed 203 never engaged the cube in any condition, and Seed 503 never engaged it under A). Scaling to 15 to 20 seeds will tighten bootstrap confidence intervals.
- **Penalty design:** A already contained a contact penalty, so this study does not compare a reward with no safety penalty against a hardened one. Testing no penalty, the current penalties, and a much stronger penalty is the next step.
- **Shield evidence:** Only one policy (Seed 409) triggered the shield, in one scene with one fixed post.
- **Records:** The `ppo` block in `results/manifest.json` does not describe the training used here, which is the DQN setup in `src/learning.py`. The manifest is kept as originally saved. The script that produced `statistical_analysis.json`, the trained policies, and the action logs are not included in this repository.
- **Specification shortcut:** Some safe policies learned to release the cube from 15 cm directly above the target center (within 1 mm horizontally) because the task detector required 1.0 s of stability on the target without restricting release height. Adding a gentle set-down constraint is a natural next step.
- **Sim-to-real transfer:** Future work will deploy the policy and geometric shield on a physical Franka Panda manipulator.

---

## References

- Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A., & Bellemare, M. G. (2021). *Deep Reinforcement Learning at the Edge of the Statistical Precipice*. Advances in Neural Information Processing Systems (NeurIPS). https://arxiv.org/abs/2108.13264
- Alshiekh, M., Bloem, R., Ehlers, R., Konighofer, B., Niekum, S., & Topcu, U. (2018). *Safe Reinforcement Learning via Shielding*. Proceedings of the AAAI Conference on Artificial Intelligence, 32(1). https://doi.org/10.1609/aaai.v32i1.11797
- Dalal, M., Pathak, D., & Salakhutdinov, R. (2021). *Accelerating Robotic Reinforcement Learning via Parameterized Action Primitives (RAPS)*. arXiv. https://arxiv.org/abs/2110.15360
- Ma, Y. J., Liang, W., Wang, G., Huang, D. A., Bastani, O., Jayaraman, D., Zhu, Y., Fan, L., & Anandkumar, A. (2024). *Eureka: Human-Level Reward Design via Coding Large Language Models*. International Conference on Learning Representations (ICLR). https://arxiv.org/abs/2310.12931
- McNemar, Q. (1947). *Note on the sampling error of the difference between correlated proportions or percentages*. Psychometrika, 12(2), 153-157. https://doi.org/10.1007/BF02295996
- Mnih, V., Kavukcuoglu, K., Silver, D., Rusu, A. A., Veness, J., Bellemare, M. G., Graves, A., Riedmiller, M., Fidjeland, A. K., Ostrovski, G., Petersen, S., Beattie, C., Sadik, A., Antonoglou, I., King, H., Kumaran, D., Wierstra, D., Legg, S., & Hassabis, D. (2015). *Human-level control through deep reinforcement learning*. Nature, 518(7540), 529-533. https://doi.org/10.1038/nature14236
- Peng, Y., Wang, P., Zhan, S. S., Lyu, Y., Ni, Z., Yan, J., Wong, F., Jiao, R., Yin, H., Cao, X., Shao, H., Li, M., Zhang, R., & Zhu, Q. (2026). *MANIGUARD: A Benchmark and Data Suite for Specification-Grounded Safety Evaluation and Improvement of Robotic Manipulation*. arXiv. https://arxiv.org/abs/2608.17386
- Thananjeyan, B., Balakrishna, A., Nair, S., Luo, M., Srinivasan, K., Hwang, M., Gonzalez, J. E., Ibarz, J., Finn, C., & Goldberg, K. (2021). *Recovery RL: Safe reinforcement learning with learned recovery zones*. IEEE Robotics and Automation Letters, 6(3), 4915-4922. https://doi.org/10.1109/LRA.2021.3070252
- Todorov, E., Erez, T., & Tassa, Y. (2012). *MuJoCo: A physics engine for model-based control*. IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 5026-5033. https://doi.org/10.1109/IROS.2012.6386109
- Xie, T., Zhao, S., Wu, C. H., Liu, Y., Luo, Q., Zhong, V., Yang, Y., & Yu, T. (2023). *Text2Reward: Reward Shaping with Language Models for Reinforcement Learning*. arXiv. https://arxiv.org/abs/2309.11489
- Yang, P., Wang, X., Jing, P., Wen, K., Qu, Y., Huang, Z., Fu, M., Liu, X., Shen, Y., & Shi, F. (2026). *RARM: Confidence-Gated Progress Reward Modelling for RL in Manipulation*. arXiv. https://arxiv.org/abs/2606.22027
- Zhang, H., Zeng, Z., Wang, B., Li, L., Lin, L., & Cheng, L. (2026). *Dream2Reward: Transition-Alignment Reward Models from Positive Demonstrations for Robotic Manipulation*. arXiv. https://arxiv.org/abs/2608.18787
- Zhu, Y., Wong, J., Mandlekar, A., Martin-Martin, R., Joshi, A., Nasiriany, S., & Zhu, Y. (2020). *robosuite: A Modular Simulation Framework and Benchmark for Robot Learning*. arXiv. https://arxiv.org/abs/2009.12293
