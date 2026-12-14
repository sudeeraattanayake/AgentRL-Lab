# AgentRL Lab — V3.1 publication candidate

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25189333.svg)](https://doi.org/10.5281/zenodo.25189333)

**Research Preprint:** [Read the paper on Zenodo](https://doi.org/10.5281/zenodo.25189333)

A local, inspectable PyTorch reinforcement learning laboratory with PPO, Double DQN, VDN, compact QMIX and MAPPO, fixed and episode-adaptive potential reward shaping, a 2D/3D neural telemetry dashboard, and a reproducible experimental package. The research is exploratory, not a claim of state-of-the-art performance.

## Research dashboard — actual local runs

Screenshots captured by the author on the Windows laptop during V3.0 live execution checks (14 December 2026). Each run used seed 11 and 8,192 environment steps. Screenshots are cropped to remove browser and desktop chrome; the application data are unchanged. Displayed success rates refer to the final 20 **training** episodes, not independent evaluation or benchmark scores. These runs differ in task and/or shaping method and are not a controlled algorithm comparison.

### Double DQN — single-agent navigation

![Double DQN dashboard with GridWorld and live Q-network telemetry](docs/screenshots/double-dqn-training.webp)

Fixed potential shaping; 393 completed episodes; 100% success over the final 20 training episodes.

![Double DQN episode return, TD loss and gradient norms](docs/screenshots/double-dqn-metrics.webp)

### PPO — adaptive reward shaping

![PPO actor-critic network and GridWorld simulation](docs/screenshots/ppo-training.webp)

Adaptive V2; 199 completed episodes; 55% final-20 training success.

### VDN — cooperative rescue

![Three-agent VDN rescue simulation and shared Q-network](docs/screenshots/vdn-cooperative-rescue.webp)

Fixed potential shaping; 208 completed episodes; 55% final-20 training success.

### QMIX — 3D neural network visualization

![QMIX cooperative rescue and perspective-projected 3D neural activations](docs/screenshots/qmix-3d-neural-network.webp)

Fixed potential shaping; 149 completed episodes; 5% final-20 training success. This low-performing run is retained for transparency.

### MAPPO — neural telemetry and optimization

![MAPPO 3D actor telemetry, episode returns and centralized critic gradient norms](docs/screenshots/mappo-3d-telemetry.webp)

Fixed potential shaping; 179 completed episodes; 60% final-20 training success.

## Run on Windows (VS Code PowerShell)

Extract the ZIP and open the `AgentRL-Lab-v3` directory. Python 3.11 is recommended for broad package compatibility; the bundled experiments ran on Python 3.13.5. No API key is needed.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. If optional Gymnasium/MiniGrid installation fails, install `requirements-core.txt` instead and use GridWorld or Rescue. On Linux/macOS, substitute `.venv/bin/python` for the Windows executable path. The default UI uses actual live model data, not synthetic values. Choose PPO or Double DQN with a single-agent environment, or VDN/QMIX/MAPPO with Rescue. For a first run choose 3,000 steps. The visual delay controls training speed; use 0 for benchmarking. The edge cutoff, reset camera, rotation, drag, scroll, and 2D/3D switch affect presentation only.

## Algorithms and evaluation

- PPO / MAPPO: clipped policy loss, GAE, entropy, value MSE; shared MAPPO policy and centralized joint-observation critic.
- Double DQN / VDN / QMIX: replay, online greedy selection, target evaluation, Huber loss. QMIX adds a positive-weight state-conditioned mixer.
- Four shaping arms: none, fixed, adaptive V1, bounded competence-based V2. Episode-frozen coefficient and terminal-zero potential. Adaptive targets are experimental; replay retains historical shaped rewards.
- Single-agent 7x7 navigation, three-agent simulated rescue, optional Gymnasium CartPole and full-state MiniGrid adapter.
- Live 2D SVG / perspective-projected 3D Canvas; signed weights, real activations, action scores, gradient norms, loss, return, controls, CSV export. Multi-agent telemetry shows the first shared actor, with separate central/mixer gradient norms. Not a Three.js/WebGL implementation.

## Reproduce the actual experiments

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe benchmark.py --steps 3000 --episodes 24 --seeds 11 22 33 --checkpoints --out results/new_reproduction
.\.venv\Scripts\python.exe cross_layout.py --root results/new_reproduction --episodes 16
```

Bundled `results/v3` contains the original completed 60 runs, 180,000 joint environment steps, 1,440 primary held-out evaluation episodes, 2,880 secondary cross-layout evaluation episodes and 60 model checkpoints. To evaluate one trusted bundled checkpoint without retraining:

```powershell
.\.venv\Scripts\python.exe evaluate_checkpoint.py results/v3/checkpoints/dqn-grid-fixed-11.pt --episodes 100 --variant challenge
```

For a larger independent study (not included or validated here), use a separate output directory:

```powershell
.\.venv\Scripts\python.exe benchmark.py --steps 50000 --episodes 100 --seeds 11 22 33 44 55 66 77 88 99 111 --external --checkpoints --out results/extended
```

External task evaluation uses a fresh random seed, not a changed wall layout; MiniGrid uses privileged compact state features, not the canonical image observation. The primary evidence comes only from custom simulated tasks. To regenerate manuscript figures from the bundled V3 data, install `requirements-research.txt`, then execute `python research/make_figures.py`. Compile `research/paper.tex` twice with pdflatex from the research directory. Numerical prose in the manuscript is specific to bundled V3 results; update it if replacing data.

## Results and limitations

Primary success: Double DQN fixed 70.8%, Double DQN none 25.0%, Double DQN adaptive V2 38.9%; PPO adaptive V2 9.7%; VDN fixed 22.2%. See all twenty configurations, seed dispersion and negative findings in the paper. Do not compare algorithms across different tasks as if their scores measured the same problem.

Initial validation: 16 passing tests, 2 optional tests skipped (package index had no Gymnasium/MiniGrid distributions). API and WebSocket checked through FastAPI TestClient; JavaScript syntax checked. Actual browser end-to-end attempt blocked by environment policy. The author subsequently reported 18/18 tests passing on Windows and completed live runs for all five algorithms, with 2D and 3D rendering visible in the supplied screenshots. GPU, Docker and production deployment remain unverified. External-task benchmark results are not included. The algorithms are compact feed-forward research variants, not full reference implementations; no emergent communication is demonstrated. Three seeds and 3,000 steps are insufficient for strong publication claims. See `PUBLICATION_CHECKLIST.md` before public submission.

## Project contents

- `agentrl/`: training, environments, neural networks, API session logic.
- `static/`: research console and benchmark table.
- `benchmark.py`, `cross_layout.py`, `evaluate_checkpoint.py`: experiments and evaluation.
- `results/v3/`: raw data, summaries, metadata, saved weights.
- `research/`: manuscript PDF, LaTeX source, six original vector figures and generator.
- `tests/`, `.github/workflows/ci.yml`, `Dockerfile`: validation and deployment starter.

This is a local single-session research application. Do not publish the server directly on the internet without authentication, isolation and resource limits. The Dockerfile intentionally installs the core environment only. Project licensing and public archive destination must be selected by the author before distribution; no license or institutional affiliation is asserted on the author's behalf.

## Version 3.1 publication candidate (data/manuscript revision)
The training application remains V3.0. The archive adds the author's local reproduction data under `results/reproduction`, paired comparison CSVs and an updated manuscript. Original data under `results/v3` are unchanged. To regenerate comparison tables and figures, install `research/requirements-reproduction.txt` and run `python research/audit_reproduction.py` then `python research/plot_reproduction.py` from the root. Compile `research/paper.tex` twice from the research directory with pdfLaTeX. The preprint is for author review; no DOI or peer review is claimed.

## Licensing

- Source code: MIT License.
- Model checkpoints: MIT License, to the extent applicable.
- Research paper, original figures and experimental data: CC BY 4.0.
- Third-party materials retain their respective licenses.

## Researcher

**Sudeera Attanayake**
AI Engineer & Independent Researcher

- ORCID: https://orcid.org/0009-0009-5644-8078
- GitHub: https://github.com/sudeeraattanayake

