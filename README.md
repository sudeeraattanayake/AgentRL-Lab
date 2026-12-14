# 🧠 AgentRL Lab — Reinforcement Learning Research & Live Neural Intelligence Platform

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.25189333"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25189333.svg" alt="Research preprint DOI"></a>
  <a href="https://github.com/sudeeraattanayake/AgentRL-Lab/releases/tag/v3.1.0"><img src="https://img.shields.io/badge/Release-v3.1.0-0891B2" alt="Release v3.1.0"></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-Neural_Networks-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/FastAPI-Web_Application-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/WebSocket-Live_Telemetry-2563EB" alt="WebSocket">
  <img src="https://img.shields.io/badge/RL-PPO_%7C_Double_DQN-7C3AED" alt="Reinforcement learning">
  <img src="https://img.shields.io/badge/MARL-VDN_%7C_QMIX_%7C_MAPPO-7C3AED" alt="Multi-agent reinforcement learning">
  <img src="https://img.shields.io/badge/Visualization-2D_%2F_3D-06B6D4" alt="Neural visualization">
  <img src="https://img.shields.io/badge/Gymnasium-Optional-22C55E" alt="Gymnasium">
  <img src="https://img.shields.io/badge/MiniGrid-Optional-22C55E" alt="MiniGrid">
  <img src="https://img.shields.io/badge/Tests-18_passed_on_Windows-16A34A" alt="18 tests passed on Windows">
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code-MIT-yellow" alt="MIT license"></a>
  <a href="LICENSE-CC-BY-4.0.txt"><img src="https://img.shields.io/badge/Research-CC_BY_4.0-lightgrey" alt="CC BY 4.0"></a>
  <img src="https://img.shields.io/badge/Publication-Preprint-orange" alt="Preprint, not peer-reviewed">
</p>

<p align="center">
  <strong>An experimental PyTorch research laboratory for single-agent and cooperative multi-agent reinforcement learning, potential-based reward shaping, reproducible evaluation, and real-time visualization of neural network activity.</strong>
</p>

<p align="center">
  🌐 <strong>Environment</strong> → 🧠 <strong>Neural Policy</strong> → 🎮 <strong>Action</strong> → 🎯 <strong>Reward</strong> → ⚙️ <strong>Optimization</strong> → 📡 <strong>Live Telemetry</strong>
</p>

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.25189333">Research Paper</a> ·
  <a href="#user-interface">Screenshots</a> ·
  <a href="#system-architecture">Architecture</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#scientific-results">Results</a> ·
  <a href="#reproducibility">Reproduce Experiments</a> ·
  <a href="#citation">Citation</a>
</p>

---

## 📌 Overview

**AgentRL Lab** is a local, inspectable reinforcement learning research platform built with Python, PyTorch, FastAPI, WebSockets, and a custom HTML/CSS/JavaScript research console.

It integrates five compact RL implementations: **PPO, Double DQN, VDN, QMIX and MAPPO**. The project investigates how fixed and episode-adaptive potential-based reward shaping interact with different learners in controlled navigation and cooperative rescue simulations.

Unlike a static training animation, the console displays telemetry collected from actual model execution, including signed network weights, activations, action scores, losses, gradient norms and episode returns. It supports switching between 2D and perspective-projected 3D representations while the model trains.

The repository also includes experiment scripts, raw results, saved model checkpoints, figure-generation scripts and a research manuscript. The published version is available on Zenodo as an **open-access research preprint, not a peer-reviewed journal article**. This is exploratory research, not a state-of-the-art performance claim.

| Research milestone | Details |
| --- | --- |
| Research edition | V3.1 / GitHub tag `v3.1.0` |
| Training application | V3.0 |
| RL implementations | 5 |
| Reward-shaping conditions | 4 |
| Primary controlled configurations | 20 (excluding seed) |
| Training seeds per configuration | 3 |
| Original + local reproduction runs | 120 combined |
| Combined training budget | 360,000 environment steps |
| Combined evaluation episode records | 8,640 |
| Combined model checkpoints | 120 |
| Local Windows test result | 18 passed |
| Published preprint | 14 December 2026 |
| DOI | [10.5281/zenodo.25189333](https://doi.org/10.5281/zenodo.25189333) |

---

## ✨ Features

### 🧠 Reinforcement learning

- PPO actor-critic learning with clipped policy updates.
- Double DQN with replay and target-network evaluation.
- VDN cooperative value decomposition.
- Compact QMIX with a positive-weight state-conditioned mixing network.
- MAPPO with shared policy and centralized joint-observation critic.
- Four reward conditions: no shaping, fixed shaping, adaptive V1 and adaptive V2.
- Local CPU training without external AI APIs or API keys.

### 🌍 Simulation environments

- Single-agent 7×7 GridWorld navigation.
- Three-agent cooperative rescue simulation.
- Optional Gymnasium CartPole integration.
- Optional MiniGrid full-state adapter.
- Held-out and challenge wall layouts for custom-task evaluation.

### 📡 Neural telemetry and visualization

- Real-time model activations and signed weights.
- 2D SVG neural network visualization.
- Perspective-projected 3D Canvas visualization.
- Action probabilities for policy methods and Q-values for value methods.
- Episode base-return curves and recent training success rate.
- Loss and layer gradient-norm monitoring.
- Start, pause and stop controls.
- Seed, training-step, shaping and delay configuration.
- Camera reset, rotation, zoom and edge filtering.
- CSV export and benchmark table.

### 🔬 Research engineering

- Multi-seed controlled experiments and reward-condition ablations.
- Frozen checkpoint evaluation and cross-layout generalization tests.
- Raw episode records, summaries, metadata and trained weights.
- Independent local reproduction and paired comparison analysis.
- Scientific figure-generation scripts and LaTeX manuscript source.
- Automated tests, CI workflow and a core-environment Dockerfile.
- Open-source code and open-access research artifacts under their respective licenses.

---

<a id="user-interface"></a>

## 📸 User Interface

The following screenshots show actual local Windows execution checks captured by the author on 14 December 2026 using the V3.0 training application. All five runs used seed 11 and 8,192 environment steps. Screenshots are cropped to remove desktop/browser chrome; application data are unchanged.

> **Important:** Dashboard success rates below refer to the final 20 **training** episodes, not independent evaluation. Runs differ in algorithm, task and/or reward condition and are not a controlled comparison.

### 🎮 Double DQN — Single-agent navigation

<p align="center"><img src="docs/screenshots/double-dqn-training.webp" alt="Double DQN dashboard with GridWorld and live Q-network telemetry" width="1000"></p>

Fixed potential shaping; 393 completed episodes; 100% success over the final 20 training episodes.

### 📈 Double DQN — Performance and optimization

<p align="center"><img src="docs/screenshots/double-dqn-metrics.webp" alt="Double DQN episode returns, TD loss and gradient norms" width="1000"></p>

The optimization panel displays the training objective and measured gradient norms; the return chart tracks the unshaped episode reward.

### 🧠 PPO — Adaptive reward shaping

<p align="center"><img src="docs/screenshots/ppo-training.webp" alt="PPO actor-critic network and GridWorld simulation" width="1000"></p>

Adaptive V2; 199 completed episodes; 55% final-20 training success.

### 🤝 VDN — Cooperative rescue

<p align="center"><img src="docs/screenshots/vdn-cooperative-rescue.webp" alt="Three-agent VDN rescue simulation and shared Q-network" width="1000"></p>

Fixed potential shaping; 208 completed episodes; 55% final-20 training success.

### 🧊 QMIX — 3D neural visualization

<p align="center"><img src="docs/screenshots/qmix-3d-neural-network.webp" alt="QMIX cooperative rescue and perspective-projected neural visualization" width="1000"></p>

Fixed potential shaping; 149 completed episodes; 5% final-20 training success. This low-performing run is intentionally retained for transparency.

### 🤖 MAPPO — Policy and centralized critic telemetry

<p align="center"><img src="docs/screenshots/mappo-3d-telemetry.webp" alt="MAPPO 3D actor telemetry, episode returns and centralized critic gradient norms" width="1000"></p>

Fixed potential shaping; 179 completed episodes; 60% final-20 training success.

---

<a id="system-architecture"></a>

## 🏗️ System Architecture

The following diagram describes the logical components and data flow, rather than exact Python class or function names.

```mermaid
flowchart TD
    USER[Researcher] --> UI[Research console]
    UI --> API[FastAPI application]
    API --> SESSION[Training session]
    SESSION --> CONFIG[Algorithm and experiment configuration]
    CONFIG --> ENV[Simulation environment]
    CONFIG --> AGENT[PyTorch RL learner]
    ENV -->|Observation| AGENT
    AGENT -->|Action| ENV
    ENV -->|Base reward and transition| SHAPE[Reward shaping]
    SHAPE --> BUFFER[Rollout or replay data]
    BUFFER --> OPT[Policy or value optimization]
    OPT -->|Parameter updates| AGENT
    AGENT --> TELEMETRY[Weights and activations]
    OPT --> TELEMETRY
    ENV --> TELEMETRY
    TELEMETRY --> WS[WebSocket messages]
    WS --> UI
    BENCH[Offline benchmark scripts] --> ENV
    BENCH --> AGENT
    BENCH --> RESULTS[Evaluation data and checkpoints]
    RESULTS --> ANALYSIS[Research analysis and figures]
    ANALYSIS --> PAPER[Research manuscript]
```

### Component responsibilities

| Component | Responsibility |
| --- | --- |
| Research console | Configure experiments, display simulation and training metrics |
| FastAPI | Serve the local web application and manage training sessions |
| Environment layer | Provide observations, rewards, actions and episode transitions |
| RL learner | Select actions and update policy/value networks |
| Shaping layer | Apply the selected potential-based reward condition |
| Rollout / replay layer | Supply algorithm-specific experience for learning |
| Neural telemetry | Collect model weights, activations, action scores and gradients |
| WebSocket transport | Stream training snapshots to the browser |
| Benchmark and evaluation | Run controlled seeded experiments and frozen checkpoint evaluations |
| Research analysis | Aggregate results and generate scientific figures |

---

## 🔄 How It Works

### 1️⃣ Configure an experiment

Select an algorithm, environment, seed, training budget, reward-shaping mode, strength and visual step delay. Use PPO or Double DQN with single-agent environments and VDN, QMIX or MAPPO with Rescue.

### 2️⃣ Observe the environment

The environment provides a compact numerical observation. The learner converts that observation into policy logits or action values. The shared feed-forward network uses hidden widths of 32 and 24 with tanh activations.

### 3️⃣ Select an action

Policy methods use a categorical action distribution; value methods use action-value estimates and exploration during training. In the cooperative task, three agents take actions in a joint environment step.

### 4️⃣ Apply reward shaping

The environment produces the original task reward. The shaping condition can add a potential-based term to provide a denser training signal. Base episode return is recorded separately so shaping rewards do not inflate the reported task metric.

### 5️⃣ Store experience and optimize

PPO/MAPPO use rollout-based updates. Double DQN/VDN/QMIX use replay-based updates. The optimizer modifies the neural weights using the selected learning objective.

### 6️⃣ Stream live neural telemetry

The application sends actual model and training snapshots to the browser. The simulation panel, neural graph, metrics and optimization charts update during execution. Displayed activations may reflect a subsequent optimizer update on the same observation; telemetry is illustrative, not a causal explanation of decisions.

### 7️⃣ Evaluate and reproduce

The offline experiment scripts train multiple seeded configurations, save checkpoints, and evaluate policies on held-out layouts. The research scripts generate summaries, comparison tables and figures used in the manuscript.

---

## 🧠 Reinforcement Learning Algorithms

| Algorithm | Family | Task in primary study | Main mechanism |
| --- | --- | --- | --- |
| PPO | On-policy actor-critic | GridWorld | Clipped policy objective, GAE and value learning |
| Double DQN | Off-policy value learning | GridWorld | Online action selection and target-network evaluation |
| VDN | Cooperative value learning | Rescue | Additive decomposition of team action values |
| QMIX | Cooperative value learning | Rescue | Monotonic state-conditioned value mixing |
| MAPPO | Multi-agent actor-critic | Rescue | Shared policy and centralized joint-observation critic |

These are compact feed-forward research variants, not complete reference implementations of every original algorithm.

### PPO / MAPPO

The clipped PPO policy objective is conventionally written as:

$$
L^{\mathrm{CLIP}}(\theta)=\mathbb{E}_t\left[\min\left(\rho_t(\theta)\hat A_t,\operatorname{clip}(\rho_t(\theta),1-\epsilon,1+\epsilon)\hat A_t\right)\right]
$$

where $\rho_t$ is the policy probability ratio and $\hat A_t$ is an advantage estimate. The implementation uses GAE, entropy and value MSE alongside the clipped policy loss. MAPPO additionally uses a centralized critic over concatenated joint observations.

### Double DQN

The conventional Double DQN target separates online greedy action selection from target-network evaluation:

$$
y_t=r_t^{\prime}+\gamma(1-d_t)Q_{\bar\theta}\left(s_{t+1},\arg\max_a Q_\theta(s_{t+1},a)\right)
$$

The value methods use replay and Huber loss. Here $d_t$ denotes the terminal mask; refer to the implementation and manuscript for exact transition handling.

### VDN and QMIX

VDN represents the joint action value as an additive combination of individual agent values:

$$
Q_{\mathrm{tot}}=\sum_{i=1}^{N}Q_i
$$

QMIX adds a state-conditioned mixing network with a monotonicity constraint, conventionally expressed as:

$$
\frac{\partial Q_{\mathrm{tot}}}{\partial Q_i}\geq 0
$$

These equations explain the algorithm families; the paper and source are authoritative for implementation-specific details.

---

## 🎯 Adaptive Potential-Based Reward Shaping

The central research question is whether changing the strength of potential-based shaping across episodes improves learning compared with no shaping or fixed shaping under a matched experimental budget.

A conceptual episode-frozen shaping formulation is:

$$
r_t^{\prime}=r_t+\alpha_e\left(\gamma\Phi(s_{t+1})-\Phi(s_t)\right)
$$

where $r_t$ is the base reward, $\Phi$ is a state potential, $\gamma$ is the discount factor, and $\alpha_e$ is the coefficient held fixed during episode $e$.

| Condition | CLI identifier | Purpose |
| --- | --- | --- |
| No shaping | `none` | Unshaped baseline |
| Fixed potential | `fixed` | Constant shaping coefficient |
| Adaptive V1 | `adaptive` | Initial episode-adaptive schedule |
| Adaptive V2 | `adaptive_v2` | Bounded competence-based schedule |

Terminal potential is zero in the experimental formulation. Replay retains historical shaped rewards, and changing shaping coefficients across episodes can interact with exploration, function approximation and replay. The ideal policy-invariance result has assumptions and does not guarantee faster learning for these finite-budget experiments.

See the [published research manuscript](https://doi.org/10.5281/zenodo.25189333) for exact schedule equations, assumptions and experimental methods.

---

## 🌍 Environment Design

| Environment | Agent count | Primary use |
| --- | --- | --- |
| GridWorld | 1 | Controlled 7×7 navigation and wall-layout generalization |
| Rescue | 3 | Cooperative target-rescue simulation |
| Gymnasium CartPole | 1 | Optional external-task integration |
| MiniGrid | 1 | Optional adapter with privileged compact state features |

The controlled primary study uses GridWorld and Rescue. Rescue is a simplified simulation, not a real-world disaster-response system or an emergent communication benchmark. MiniGrid uses privileged compact state features rather than its canonical image observation. External-task evaluation uses a fresh random seed, not a changed wall layout; external-task benchmark results are not included.

---

## 📡 Real-Time Neural Network Visualization

The visualization is designed to expose numerical model behavior during training, not to simulate a biological brain or claim to explain the model's reasoning.

| Signal | Interpretation |
| --- | --- |
| Node intensity | Absolute activation magnitude |
| Edge sign | Positive or negative network weight |
| Edge filtering | Presentation-only threshold |
| Policy outputs | Action probabilities in policy methods |
| Value outputs | Q-values in value methods |
| Gradient norm | Magnitude of layer weight gradients before clipping |
| Episode base return | Unshaped task reward accumulated over an episode |
| Recent success | Success rate over the latest 20 training episodes |

The 2D view uses SVG; the 3D view uses perspective-projected Canvas, **not Three.js or WebGL**. Multi-agent telemetry shows the first shared actor, with separate centralized critic or mixer gradient norms where applicable. Camera movement, rotation, edge cutoff and view mode do not modify the trained model.

---

<a id="scientific-results"></a>

## 📊 Scientific Results

### Primary experimental design

| Parameter | Value |
| --- | --- |
| Algorithms | PPO, Double DQN, VDN, QMIX, MAPPO |
| Reward conditions | 4 per algorithm |
| Seeds | 11, 22, 33 |
| Training budget per run | 3,000 joint environment steps |
| Primary held-out evaluation | 24 episodes per checkpoint |
| Secondary cross-layout evaluation | 16 episodes per layout, three layouts |
| Original experiment | 60 runs, 180,000 steps |
| Local reproduction | 60 runs, 180,000 steps |

### Selected primary held-out results

| Algorithm | Reward condition | Mean success |
| --- | --- | ---: |
| Double DQN | None | 25.0% |
| Double DQN | Fixed | **70.8%** |
| Double DQN | Adaptive V2 | 38.9% |
| PPO | Adaptive V2 | 9.7% |
| VDN | Fixed | 22.2% |

These values are from the original controlled experiment, not the live dashboard runs. The paper includes all 20 configurations, seed dispersion and negative findings. Compare reward conditions within the same algorithm and task; do not compare navigation and rescue success as interchangeable measures.

### Main findings

- Fixed shaping improved Double DQN success compared with its unshaped baseline in this study.
- Adaptive V2 produced the highest observed PPO success among the tested PPO conditions, but absolute success remained low.
- Adaptive shaping did not uniformly improve other learners.
- The small seed count and training budget limit the strength of general conclusions.

### Reproducibility audit

The same-protocol rerun on a second software environment reproduced 18 of 20 primary and 54 of 60 cross-layout configuration-level success means. Reported success discrepancies were confined to QMIX; numerical identity across all metrics, hardware or software environments is not claimed.

| Evaluation artifact | Original | Reproduction | Combined |
| --- | ---: | ---: | ---: |
| Training runs | 60 | 60 | 120 |
| Training steps | 180,000 | 180,000 | 360,000 |
| Primary evaluation episodes | 1,440 | 1,440 | 2,880 |
| Secondary cross-layout episodes | 2,880 | 2,880 | 5,760 |
| Total evaluation episode records | 4,320 | 4,320 | 8,640 |
| Model checkpoints | 60 | 60 | 120 |

For exact metrics, methods and limitations, consult the raw results and manuscript.

---

## 📄 Published Research Preprint

**AgentRL Lab: An Exploratory Study of Episode-Adaptive Potential-Based Reward Shaping**  
*Single-Agent and Cooperative Multi-Agent Reinforcement Learning with Live Neural Telemetry*

| Metadata | Details |
| --- | --- |
| Author | Sudeera Attanayake |
| Archive | Zenodo |
| Date | 14 December 2026 |
| Version | 3.1 |
| Publication type | Research preprint (not peer-reviewed) |
| Manuscript length | 14 pages |
| DOI | [10.5281/zenodo.25189333](https://doi.org/10.5281/zenodo.25189333) |
| ORCID | [0009-0009-5644-8078](https://orcid.org/0009-0009-5644-8078) |
| Research license | CC BY 4.0 |

**[📖 Read the published paper on Zenodo](https://doi.org/10.5281/zenodo.25189333)** · **[📦 GitHub research software release](https://github.com/sudeeraattanayake/AgentRL-Lab/releases/tag/v3.1.0)**

The Zenodo PDF is the authoritative published preprint. The repository and original release may contain an earlier manuscript revision; use the DOI for the published text and author disclosures. The source-code release and research paper are related but distinct records.

---

## 🛠️ Technologies Used

| Technology | Purpose |
| --- | --- |
| Python | Training, simulation, evaluation and application logic |
| PyTorch | Neural networks, autograd and optimization |
| NumPy | Numerical operations and experiment data |
| FastAPI | Local application and session API |
| Uvicorn | ASGI server |
| WebSockets | Live neural and training telemetry |
| HTML / CSS | Dark research console interface |
| JavaScript | Controls, charts and visualizations |
| SVG / Canvas | 2D and perspective-projected 3D network rendering |
| Gymnasium / MiniGrid | Optional environment integrations |
| pytest | Automated validation |
| LaTeX / pdfLaTeX | Research manuscript |
| Docker | Core-environment containerization starter |
| Git / GitHub | Version control, CI and release hosting |
| Zenodo / ORCID | Research archiving, DOI and author identification |

---

## 📁 Project Structure

```text
AgentRL-Lab/
├── agentrl/                     # Training, environments, networks, session logic
├── static/                      # Research console and benchmark table
├── docs/
│   └── screenshots/
│       ├── double-dqn-training.webp
│       ├── double-dqn-metrics.webp
│       ├── ppo-training.webp
│       ├── vdn-cooperative-rescue.webp
│       ├── qmix-3d-neural-network.webp
│       └── mappo-3d-telemetry.webp
├── results/
│   ├── v3/                      # Original experimental data and checkpoints
│   └── reproduction/            # Author's local reproduction data
├── research/
│   ├── paper.pdf
│   ├── paper.tex
│   ├── make_figures.py
│   ├── audit_reproduction.py
│   ├── plot_reproduction.py
│   └── requirements-reproduction.txt
├── tests/
├── .github/
│   └── workflows/ci.yml
├── app.py
├── benchmark.py
├── cross_layout.py
├── evaluate_checkpoint.py
├── requirements.txt
├── requirements-core.txt
├── requirements-research.txt
├── PUBLICATION_CHECKLIST.md
├── Dockerfile
├── LICENSE
├── LICENSE-CC-BY-4.0.txt
├── .gitignore
└── README.md
```

The tree lists key documented paths and is not an exhaustive listing of every source or generated file.

---

<a id="installation"></a>

## ⚙️ Installation

Python 3.11 is recommended for broad package compatibility. The bundled original experiments ran on Python 3.13.5. No external API key is required.

### 1️⃣ Clone the repository

```bash
git clone https://github.com/sudeeraattanayake/AgentRL-Lab.git
cd AgentRL-Lab
```

For the archived software version, optionally run `git checkout v3.1.0` before setup. If you extracted a ZIP instead, open its `AgentRL-Lab-v3` project directory.

### 2️⃣ Create a virtual environment and install dependencies

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS / Linux**

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

If the optional Gymnasium/MiniGrid dependencies fail to install, use `requirements-core.txt` instead and run GridWorld or Rescue.

### 3️⃣ Start the local research console

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

**macOS / Linux**

```bash
.venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser.

### 4️⃣ Run your first experiment

| Setting | Suggested first run |
| --- | --- |
| Algorithm | Double DQN |
| Environment | GridWorld |
| Seed | 11 |
| Steps | 3000 |
| Reward shaping | Fixed potential |
| Strength | 1 |
| Step delay | Visual mode for inspection; 0 for faster benchmarking |

Click **Start training**. Inspect the simulation, weights, activations, return and loss plots. These settings are a suggested demonstration, not a guarantee of matching any particular dashboard success rate.

---

<a id="reproducibility"></a>

## 🔬 Reproduce the Experiments

Run the following commands from the repository root. Windows commands use the virtual environment directly; on macOS/Linux substitute `.venv/bin/python` for `.\.venv\Scripts\python.exe`.

### 1️⃣ Automated tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The author reported 18 passing tests on Windows, with one Starlette deprecation warning. The initial validation environment had 16 passes and two optional tests skipped because Gymnasium/MiniGrid distributions were unavailable. Results can vary with installed dependencies.

### 2️⃣ Primary benchmark

```powershell
.\.venv\Scripts\python.exe benchmark.py --steps 3000 --episodes 24 --seeds 11 22 33 --checkpoints --out results/new_reproduction
```

This produces 60 training runs across five algorithms, four reward conditions and three seeds. Use a new output directory to avoid overwriting the bundled results.

### 3️⃣ Cross-layout evaluation

```powershell
.\.venv\Scripts\python.exe cross_layout.py --root results/new_reproduction --episodes 16
```

The secondary evaluation tests saved checkpoints across three wall layouts without retraining.

### 4️⃣ Evaluate one trusted checkpoint

```powershell
.\.venv\Scripts\python.exe evaluate_checkpoint.py results/v3/checkpoints/dqn-grid-fixed-11.pt --episodes 100 --variant challenge
```

Only load trusted model checkpoint files. New evaluation outcomes should be recorded separately from the original study.

### 5️⃣ Regenerate the original scientific figures

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-research.txt
.\.venv\Scripts\python.exe research/make_figures.py
```

### 6️⃣ Regenerate V3.1 comparison artifacts

```powershell
.\.venv\Scripts\python.exe -m pip install -r research/requirements-reproduction.txt
.\.venv\Scripts\python.exe research/audit_reproduction.py
.\.venv\Scripts\python.exe research/plot_reproduction.py
```

These scripts analyze the bundled original and reproduction data. Consult the manuscript and script options before substituting new experiment directories.

### 7️⃣ Compile the repository manuscript

Install a LaTeX distribution that supplies `pdflatex`, then run:

```powershell
Push-Location research
pdflatex paper.tex
pdflatex paper.tex
Pop-Location
```

The manuscript's numerical prose is specific to the bundled study; update the text if you replace its data. Compiling the repository source does not necessarily reproduce the exact final Zenodo PDF until the source has been synchronized with that published revision.

### 8️⃣ Optional extended study

The following is a proposed larger experiment, not a completed or validated result of this release:

```powershell
.\.venv\Scripts\python.exe benchmark.py --steps 50000 --episodes 100 --seeds 11 22 33 44 55 66 77 88 99 111 --external --checkpoints --out results/extended
```

---

## 🧪 Testing and Validation

| Validation | Status |
| --- | --- |
| Automated tests on author's Windows environment | 18 passed, one deprecation warning |
| FastAPI / WebSocket tests | Checked using FastAPI TestClient |
| JavaScript syntax | Checked during initial validation |
| Local browser execution | Author demonstrated all five algorithms |
| 2D and 3D visualization | Visible in actual local screenshots |
| Original + reproduction experiment data | Included as documented research artifacts |
| GPU execution | Not verified |
| Docker runtime | Not verified |
| Production deployment | Not verified |
| External-task benchmark results | Not included |

The initial automated browser end-to-end attempt was blocked by environment policy; local execution screenshots are not equivalent to a full automated browser test suite.

---

## 📦 Version 3.1 Research Edition

V3.1 is primarily a **data and manuscript revision** of the V3.0 training application. It adds the author's local reproduction data, paired comparison CSVs and updated manuscript materials while keeping the original V3 results unchanged. The DOI identifies the published research preprint, not a separate archived software DOI.

- [GitHub V3.1.0 release](https://github.com/sudeeraattanayake/AgentRL-Lab/releases/tag/v3.1.0)
- [Published research preprint](https://doi.org/10.5281/zenodo.25189333)
- [Publication checklist](PUBLICATION_CHECKLIST.md)

---

## ⚠️ Current Limitations

- This is an exploratory, small-scale research prototype, not a state-of-the-art RL benchmark.
- Three seeds and 3,000 training steps per run do not support strong generalization claims.
- Compact implementations differ from full reference implementations.
- Navigation and cooperative rescue are controlled simulations; no real-world robot deployment or emergent communication is demonstrated.
- Optional MiniGrid uses privileged state features, and external benchmark results are not included.
- Adaptive schedules do not guarantee superior outcomes; replay retains historical shaped rewards.
- Neural visualization covers selected model computations and is not a causal interpretation of agent decisions.
- Multi-agent telemetry does not display all joint network computations.
- Exact floating-point reproducibility across environments is not guaranteed.
- The application is designed for local single-session use; GPU, Docker runtime and production deployment are unverified.
- The Zenodo publication is a preprint and has not undergone peer review.

---

## 🚀 Future Improvements

- [ ] Larger training budgets and more independent random seeds.
- [ ] Additional environments with standard observation protocols.
- [ ] Stronger reference-algorithm baselines and systematic hyperparameter studies.
- [ ] Additional uncertainty estimates and independent statistical validation.
- [ ] Replay-aware adaptive shaping ablations.
- [ ] Multi-agent communication and partial-observability experiments.
- [ ] Per-agent and joint neural telemetry.
- [ ] GPU profiling and optional accelerated training.
- [ ] Additional automated browser and deployment tests.
- [ ] Independent research replication and peer-review submission.

These are proposed extensions, not claims about the existing release.

---

## 🔒 Local Deployment & Configuration Hygiene

Use the local loopback address by default. Do not expose the training server directly to the internet without authentication, isolation, resource limits and appropriate security controls. The Dockerfile intentionally installs only the core environment; successful container runtime execution has not been verified.

Keep virtual environments, caches, personal data and unrelated generated outputs out of version control. Preserve the curated research data and screenshots required for reproducibility. No API credentials are required for the local RL training workflow.

---

<a id="citation"></a>

## 📚 Citation

If you use or discuss this research, cite the Zenodo preprint:

> Attanayake, S. (2026). *AgentRL Lab: An Exploratory Study of Episode-Adaptive Potential-Based Reward Shaping* (Version 3.1) [Preprint]. Zenodo. https://doi.org/10.5281/zenodo.25189333

```bibtex
@misc{attanayake2026agentrl,
  author       = {Attanayake, Sudeera},
  title        = {{AgentRL Lab: An Exploratory Study of Episode-Adaptive Potential-Based Reward Shaping}},
  year         = {2026},
  month        = dec,
  howpublished = {Zenodo, research preprint},
  version      = {3.1},
  doi          = {10.5281/zenodo.25189333},
  url          = {https://doi.org/10.5281/zenodo.25189333}
}
```

For exact exported metadata, use the citation export on the Zenodo record. For software-specific reproducibility, also record the GitHub version tag or commit hash used.

---

## ⚖️ Licensing & Research Disclosures

- **Source code:** [MIT License](LICENSE).
- **Model checkpoints:** MIT License, to the extent applicable.
- **Research paper, original figures and experimental data:** [CC BY 4.0](LICENSE-CC-BY-4.0.txt).
- **Third-party materials:** retain their respective licenses.

The published manuscript includes funding, competing-interest and AI-assistance disclosures. Generative AI was used in code and manuscript preparation, including drafting and editing; the human author is responsible for the research content. No institutional affiliation or approval is asserted on the author's behalf. Refer to the published paper for the full statements.

---

## 👨‍💻 Researcher

**Sudeera Attanayake**  
AI Engineer & Independent Researcher

Reinforcement Learning · Deep Learning · Multi-Agent Systems · Neural Network Research · AI Engineering

- **GitHub:** [sudeeraattanayake](https://github.com/sudeeraattanayake)
- **ORCID:** [0009-0009-5644-8078](https://orcid.org/0009-0009-5644-8078)
- **Research paper:** [Zenodo DOI](https://doi.org/10.5281/zenodo.25189333)
- **Project:** [AgentRL Lab](https://github.com/sudeeraattanayake/AgentRL-Lab)

---

## 🤝 Support & Contributions

If you find the project useful, consider starring the repository, reporting reproducible issues, proposing controlled experiments or sharing independent replication results. Please include environment details, algorithm, seed and configuration when reporting experimental differences.

<p align="center">
  <strong>Built with 🐍 Python + 🔥 PyTorch + 🌐 FastAPI + 📡 WebSockets + 🧠 Reinforcement Learning</strong>
</p>

<p align="center">
  <strong>✦ AgentRL Lab — Train. Observe. Evaluate. Reproduce.</strong>
</p>
