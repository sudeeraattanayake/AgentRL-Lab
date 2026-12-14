# Adaptive Potential-Based Reward Shaping in Reinforcement Learning: A Multi-Algorithm Pilot Study

Sudeera Attanayake | AgentRL Lab | December 2026 | Preliminary manuscript, not peer reviewed

## Abstract
We investigate whether an episode-adaptive coefficient on potential-based shaping improves held-out performance compared with no shaping and a fixed coefficient. A custom CPU PyTorch platform implements PPO, Double DQN and parameter-shared VDN with live neural telemetry. We conduct 27 training runs (three seeds, 2,000 environment steps per run) in single-agent grid navigation and cooperative rescue, followed by 324 evaluation episodes on held-out wall layouts. Fixed shaping produces higher mean success than adaptive shaping for all three algorithms in this pilot (PPO: 5.6% vs 2.8%; DQN: 55.6% vs 33.3%; VDN: 25.0% vs 22.2%). These results do not establish adaptive shaping superiority and motivate extended experiments.

## 1. Research question and related work
Potential-based reward shaping adds a discounted difference in state potential to the environment reward (Ng et al., 1999). PPO (Schulman et al., 2017) optimizes a clipped policy objective; Double DQN (van Hasselt et al., 2016) separates target action selection and evaluation; VDN (Sunehag et al., 2018) approximates team action values by summing individual action values. We ask whether decreasing the shaping coefficient with observed competence helps generalization. The proposed heuristic is not asserted novel or policy-invariant under adaptation.

## 2. Method
Reward: r' = r + alpha_e (gamma Phi(s') - Phi(s)), with gamma = 0.99 and terminal potential zero. Grid potential is negative normalized Manhattan distance to the goal. Rescue potential is negative mean normalized distance of remaining targets to the nearest agent (normalized by original target count). Fixed alpha = 1; baseline alpha = 0. Adaptive alpha starts at 1 and is updated after each episode: m_e = 0.9 m_(e-1) + 0.1 I(success), alpha_(e+1) = max(0.1, 1 - m_e), m_0 = 0. The coefficient is frozen within an episode. Across-episode nonstationarity limits claims of policy invariance.

The 7x7 navigation task has randomized start and goal, four actions and a 60-step horizon. Rescue has three agents and three targets, a shared collection reward minus time and collision penalties, and sequential resolution of simultaneous proposed moves. Each agent observes its own position, nearest-target displacement, local wall indicators, episode time, remaining target count, other agents' positions and identity. The VDN network is shared and uses summed chosen Q-values for TD learning. There is no learned communication or centralized nonlinear mixer.

All models have 32- and 24-unit tanh hidden layers. PPO uses GAE (lambda .95), clipping .2, Adam 0.0003, 128-step rollouts, 4 epochs, minibatch 32, value coefficient .5 and entropy .01. Double DQN/VDN use Adam .001, replay capacity 20,000, batch 64, update every four steps after warmup, target sync every 50 updates, epsilon decayed from near 1 to .05 over 70% of the budget. The PPO objective is not tuned against DQN. The platform exposes real activations, weights, gradients and losses using 3D perspective visualization and WebSocket transport.

## 3. Evaluation protocol
Three seeds (11, 22, 33) per configuration, 2,000 training steps each. After training, evaluate greedily on 12 episodes per seed using independent seeds 10011, 10022 and 10033 and held-out wall layouts. Identical evaluation seeds are paired across shaping arms. Report unshaped base return and success rate averaged over seed-level means; SD is sample standard deviation over three seeds, not episode-level uncertainty. No significance testing was performed. Total 27 runs, 54,000 environment steps and 324 evaluation episodes. VDN joint steps are not equivalent to individual action counts; compare reward modes within algorithm/task rather than interpreting cross-algorithm compute efficiency.

## 4. Results
See summary.csv (bundled under results/pilot) for actual means and SDs. DQN fixed has the strongest navigation pilot success rate (55.6%), compared with 27.8% without shaping and 33.3% adaptive. PPO is weak across all arms. VDN fixed yields 25% success versus 16.7% baseline and 22.2% adaptive. Fixed shaping improves mean base return versus no shaping across the three algorithms; adaptive does not consistently improve baseline success. The small pilot does not establish significance or sample efficiency.

## 5. Limitations and future work
Only 3 seeds, 2,000 steps, 12 evaluation episodes per seed, two custom tasks, one adaptive schedule and no hyperparameter sweep. Greedy evaluation can disadvantage stochastic policies. The task observations are compact and partially privileged; rescue does not test learned communication. The Gymnasium and MiniGrid adapters were not executable in the build environment due to unavailable dependencies, so no external results are claimed. The next study should predefine primary endpoints, run longer budgets with more seeds, test held-out layouts and environments, add learning-curve AUC and time-to-threshold analysis, compare schedules and evaluate confidence intervals. The present paper is preliminary, not publication-ready evidence of an original algorithm.

## References
Ng, Harada & Russell (1999). Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping. ICML.
Schulman et al. (2017). Proximal Policy Optimization Algorithms. arXiv:1707.06347.
van Hasselt, Guez & Silver (2016). Deep Reinforcement Learning with Double Q-learning. AAAI.
Sunehag et al. (2018). Value-Decomposition Networks For Cooperative Multi-Agent Learning Based On Team Reward. AAMAS.
