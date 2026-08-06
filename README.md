# Multi-Agent Reinforcement Learning

[![Tests](https://github.com/Aksharma127/PettingZoo/actions/workflows/tests.yml/badge.svg)](https://github.com/Aksharma127/PettingZoo/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A from-scratch MARL framework implementing **IPPO**, **MAPPO**, and **MADDPG** on [PettingZoo MPE](https://pettingzoo.farama.org/environments/mpe/) environments. The three algorithms span the MARL design spectrum — independent learning, centralised-critic PPO, and centralised-critic off-policy learning — and training them on the same tasks exposes the trade-offs in a way that reading papers alone cannot.

Built with PyTorch, PettingZoo, and OmegaConf. Ships with YAML configs, TensorBoard logging, a 29-test suite running in CI on every push, and CLI scripts for training, evaluation, and visualisation.

---

## Table of Contents

- [The Problem](#the-problem)
- [Algorithms](#algorithms)
  - [IPPO — Independent PPO](#ippo--independent-ppo)
  - [MAPPO — Multi-Agent PPO](#mappo--multi-agent-ppo)
  - [MADDPG — Multi-Agent DDPG](#maddpg--multi-agent-ddpg)
  - [IPPO vs MAPPO vs MADDPG: When to Use Which](#ippo-vs-mappo-vs-maddpg-when-to-use-which)
- [Environments](#environments)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
  - [Training](#training)
  - [Evaluation](#evaluation)
  - [Visualisation](#visualisation)
  - [TensorBoard](#tensorboard)
- [Results](#results)
- [Configuration System](#configuration-system)
- [Architecture Deep Dive](#architecture-deep-dive)
  - [Environment Layer](#environment-layer)
  - [Network Layer](#network-layer)
  - [Agent Layer](#agent-layer)
  - [Training Layer](#training-layer)
  - [Evaluation Layer](#evaluation-layer)
- [Testing](#testing)
- [Design Decisions](#design-decisions)
- [Extending the Framework](#extending-the-framework)
- [Tech Stack](#tech-stack)
- [References](#references)

---

## The Problem

In single-agent RL, one agent interacts with a static environment. Multi-agent RL breaks this assumption: **multiple agents act simultaneously**, and each agent's actions affect the observations and rewards of every other agent.

This creates a fundamental challenge called **non-stationarity**. From any single agent's perspective, the environment appears to change over time — not because the environment rules changed, but because the other agents' policies are evolving during training. Standard RL algorithms assume a stationary MDP; violating that assumption can cause training to diverge.

This framework implements three algorithms that handle this challenge differently:

| Approach | Algorithm | How It Handles Non-Stationarity |
|---|---|---|
| Ignore it | **IPPO** | Each agent trains its own PPO independently. Simple, but the MDP assumption is violated. Works surprisingly well in practice. |
| Model it (V) | **MAPPO** | Agents maintain independent actors but share a Centralized Value Critic. This provides global context for PPO advantages without requiring continuous actions. |
| Model it (Q) | **MADDPG** | Each agent's critic sees *all* agents' observations and actions during training, giving it a consistent view of the full system. At execution time, actors use only local observations. |

---

## Algorithms

### IPPO — Independent PPO

**File:** `agents/ippo_agent.py`

Each of the *N* agents maintains its own actor-critic pair and its own on-policy rollout buffer. The agents are completely unaware of each other — from agent *i*'s perspective, the other agents are just part of the environment dynamics.

**Actor:** Categorical policy πᵢ(aᵢ | oᵢ) over discrete actions, parameterised by a 2-layer MLP.

**Critic:** Value function Vᵢ(oᵢ) estimating expected return from local observation only.

**Update rule (PPO-Clip):**

The policy objective uses a clipped importance-sampling ratio to prevent destructively large updates:

```
rᵢ(θ) = πᵢ(aᵢ|oᵢ; θ) / πᵢ(aᵢ|oᵢ; θ_old)
L(θ) = E[min(rᵢ · Â, clip(rᵢ, 1-ε, 1+ε) · Â)]
```

where Â is the GAE advantage estimate:

```
δₜ = rₜ + γ · V(oₜ₊₁) · (1 - dₜ) - V(oₜ)
Âₜ = δₜ + (γλ)(1 - dₜ) · Âₜ₊₁
```

The total loss combines policy, value, and entropy terms:

```
L_total = -L_clip + 0.5 · MSE(V, R) - 0.01 · H[π]
```

**Data flow:**
1. Collect `rollout_len` steps (128 by default) into per-agent rollout buffers.
2. Compute GAE advantages in one backward pass over the buffer.
3. Run 4 epochs of minibatch SGD (batch size 64) on the clipped objective.
4. Clear the buffer and repeat.

**Why it works despite non-stationarity:** The other agents' policies change slowly relative to any single agent's update window. The PPO clip constraint limits each update's magnitude, which acts as an implicit stabiliser. See [de Witt et al. (2020)](https://arxiv.org/abs/2011.09533) for empirical evidence on StarCraft.

---

### MAPPO — Multi-Agent PPO

**File:** `agents/mappo_agent.py`

MAPPO is the natural bridge between IPPO and MADDPG. It uses PPO's clipped on-policy objective for the actors, but computes advantages using a **Centralized Value Critic**.

**Actor:** Categorical policy πᵢ(aᵢ | oᵢ) over discrete actions, exactly like IPPO.

**Critic:** Centralised Value function V(o₁…oₙ) → scalar. Takes the concatenation of all agents' observations.

Because the critic sees the global state, it provides a much more stable and accurate baseline for the Generalized Advantage Estimation (GAE), directly addressing the non-stationarity of the environment while remaining highly sample-efficient and easy to tune.

---

### MADDPG — Multi-Agent DDPG

**File:** `agents/maddpg_agent.py`

MADDPG implements **Centralised Training, Decentralised Execution (CTDE)** — the critic has access to all agents' observations and actions during training, but each actor uses only its own observation at execution time.

**Actor:** Deterministic policy πᵢ(oᵢ) → aᵢ ∈ [-1, 1]^d, with tanh output. Actions are continuous.

**Critic:** Centralised Q-function Qᵢ(o₁…oₙ, a₁…aₙ) → scalar. Takes the concatenation of *all* agents' observations and *all* agents' actions as input.

**Critic update (TD with target networks):**

```
yᵢ = rᵢ + γ · Qᵢ'(o', a')|_{a'ⱼ = π'ⱼ(o'ⱼ)}
L(φᵢ) = E[(yᵢ - Qᵢ(o, a))²]
```

The target Q-value uses target networks (copies of actor and critic that are slowly updated) to reduce overestimation bias.

**Actor update (deterministic policy gradient):**

```
∇J(θᵢ) = E[∇_{θᵢ} πᵢ(oᵢ) · ∇_{aᵢ} Qᵢ(o, a)|_{aᵢ = πᵢ(oᵢ)}]
```

The gradient flows through the critic: the actor adjusts its output to increase the Q-value predicted by the critic.

**Target network update (Polyak averaging):**

```
θ' ← τ · θ + (1 - τ) · θ'    (τ = 0.01)
```

**Exploration:** Ornstein-Uhlenbeck noise process added to actions during training. OU noise is temporally correlated (mean-reverting), which produces smoother exploration trajectories than i.i.d. Gaussian noise in continuous action spaces.

**Data flow:**
1. Collect transitions into a shared joint replay buffer (capacity: 100k).
2. Wait for `warmup_steps` (1000) transitions before training starts.
3. Every `update_every` (100) environment steps, sample a batch (1024) and update all agents.
4. Polyak-average target networks after each update.

**Why the centralised critic solves non-stationarity:** The critic conditions on the full joint state (o, a) of all agents. Even as other agents' policies change, the critic's input includes their current actions — so from the critic's perspective, the training data distribution remains consistent.

---

### IPPO vs MAPPO vs MADDPG: When to Use Which

| Factor | IPPO | MAPPO | MADDPG |
|---|---|---|---|
| Action space | Discrete | Discrete | Continuous |
| Critic | Local, per-agent | Centralised (joint obs) | Centralised (joint obs + joint actions) |
| Sample efficiency | Lower (on-policy, discards data) | Lower (on-policy, discards data) | Higher (off-policy, replays data) |
| Scalability | Excellent — each agent is independent | Good — critic input grows with N agents | Joint obs/action dims grow with N agents |
| Implementation complexity | Low | Low–Medium | Medium |
| Cooperative tasks | Good | Better (shared value signal) | Good |
| Competitive tasks | Fair | Good | Better (critic sees opponent's actions) |
| Memory footprint | Low (rollout buffers only) | Low (rollout buffers only) | Higher (100k-transition replay buffer) |

---

## Environments

All environments are from [MPE2](https://github.com/Farama-Foundation/MPE2) (the Multi-Particle Environments, migrated out of PettingZoo in v1.26). They are 2D continuous-space simulations with multiple interacting agents.

| Scenario | Type | Agents | Task |
|---|---|---|---|
| `simple_spread_v3` | Cooperative | 3 agents, 3 landmarks | Agents must spread out to cover all landmarks while avoiding collisions. Reward is shared. |
| `simple_adversary_v3` | Mixed | 1 adversary + 2 cooperators | The adversary tries to reach a secret target landmark. The two cooperators know the target and try to block the adversary. |
| `simple_tag_v3` | Competitive | 3 predators + 1 prey | Predators cooperate to chase and tag the prey, which moves faster. |

Each agent observes only its own position, velocity, and relative positions to landmarks/other agents. This is a **Decentralised Partially Observable MDP (Dec-POMDP)** — no agent has access to the full global state.

---

## Project Structure

```
.
├── agents/
│   ├── base_agent.py          Abstract interface — select_actions, update, save, load
│   ├── ippo_agent.py          Independent PPO (per-agent actor-critic + rollout buffer)
│   ├── mappo_agent.py         MAPPO (per-agent actor + shared centralised value critic)
│   ├── maddpg_agent.py        MADDPG (centralised critics + joint replay buffer)
│   ├── random_agent.py        Uniform-random baseline
│   ├── factory.py             make_agent() — single entry point for agent construction
│   └── protocols.py           OnPolicyAgent / OffPolicyAgent runtime-checkable protocols
│
├── networks/
│   ├── mlp.py                 build_mlp() — shared MLP constructor used by all networks
│   ├── actor.py               Actor (deterministic, MADDPG) + StochasticActor (categorical, IPPO/MAPPO)
│   ├── critic.py              VCritic (IPPO) + CentralizedVCritic (MAPPO) + CentralizedCritic (MADDPG) + QCritic (extension)
│   └── shared_encoder.py      Optional shared observation encoder (for parameter sharing / CommNet)
│
├── envs/
│   ├── env_wrapper.py         Translates PettingZoo AEC to synchronous round-based API
│   └── env_registry.py        Environment name → constructor mapping + make_env()
│
├── training/
│   ├── buffer.py              RolloutBuffer (on-policy, IPPO/MAPPO) + ReplayBuffer (off-policy, MADDPG)
│   ├── runner.py              Algorithm-agnostic training loop with eval + checkpointing
│   ├── logger.py              TensorBoard + CSV + rich console logging
│   └── types.py               TypedDict definitions (RolloutBatch, EvalResult, LossDict)
│
├── evaluation/
│   ├── evaluator.py           Deterministic policy evaluation with per-agent breakdowns
│   └── visualizer.py          Episode rendering + training curve plotting
│
├── configs/
│   ├── default.yaml           Base config (inherited by all experiments)
│   ├── ippo_spread.yaml       IPPO hyperparameters for simple_spread_v3
│   ├── ippo_tag.yaml          IPPO hyperparameters for simple_tag_v3
│   ├── mappo_spread.yaml      MAPPO hyperparameters for simple_spread_v3
│   ├── mappo_tag.yaml         MAPPO hyperparameters for simple_tag_v3
│   ├── maddpg_spread.yaml     MADDPG hyperparameters for simple_spread_v3
│   └── maddpg_tag.yaml        MADDPG hyperparameters for simple_tag_v3
│
├── scripts/
│   ├── train.py               CLI: train an agent from config
│   ├── evaluate.py            CLI: evaluate a saved checkpoint
│   └── visualize.py           CLI: render episodes or plot reward curves
│
├── tests/
│   ├── test_agents.py         Agent construction, action shape, save/load roundtrip
│   ├── test_buffer.py         Buffer storage, GAE, overflow, capacity wrapping
│   └── test_env_wrapper.py    Env creation, reset, step, full episode rollout
│
├── notebooks/
│   └── 01_exploration.ipynb   Interactive environment exploration
│
├── assets/                    Learning curves and evaluation GIFs referenced in Results
├── .github/
│   ├── workflows/tests.yml    CI — runs the full pytest suite on every push/PR
│   └── PULL_REQUEST_TEMPLATE.md
│
├── runs/                      Training outputs (checkpoints, logs, TensorBoard events) — gitignored
├── requirements.txt
├── setup.py
├── CONTRIBUTING.md
├── SECURITY.md
└── LICENSE
```

---

## Installation

```bash
# Clone and enter the project
git clone https://github.com/Aksharma127/PettingZoo.git
cd PettingZoo

# Create a virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate    # Linux/macOS

# Install in editable mode (includes all dependencies)
pip install -e .
```

**Python version:** 3.10 or later.

**Note on `supersuit`:** The `supersuit` library (for environment vectorisation and frame stacking) is not included in requirements because it requires MSVC build tools on Windows. If you need it:
```bash
pip install supersuit --no-build-isolation
```

---

## Usage

### Training

```bash
# Train IPPO on cooperative navigation (5000 episodes, ~2 minutes)
python scripts/train.py --config configs/ippo_spread.yaml

# Train MAPPO on cooperative navigation
python scripts/train.py --config configs/mappo_spread.yaml

# Train MADDPG on cooperative navigation (5000 episodes, ~1.5 minutes)
python scripts/train.py --config configs/maddpg_spread.yaml

# Any algorithm also has a config for the competitive simple_tag_v3 scenario
python scripts/train.py --config configs/mappo_tag.yaml
```

Override any config value from the command line using OmegaConf dot-list syntax:

```bash
# Shorter run on GPU
python scripts/train.py --config configs/ippo_spread.yaml \
    training.num_episodes=1000 \
    training.device=cuda

# Different learning rate and network size
python scripts/train.py --config configs/maddpg_spread.yaml \
    algorithm.actor_lr=5e-4 \
    network.hidden_dim=256
```

Training outputs are saved to the directory specified in `logging.log_dir`:

```
runs/ippo_spread/
├── checkpoints/
│   ├── best/                  Best checkpoint (by eval return)
│   ├── ep_000500/             Periodic checkpoints every 500 episodes
│   ├── ep_001000/
│   └── ...
├── config.yaml                Exact config used for this run
├── metrics.csv                Per-episode metrics (long format)
└── events.out.tfevents.*      TensorBoard event files
```

### Evaluation

```bash
# Evaluate the best MADDPG checkpoint over 20 episodes
python scripts/evaluate.py \
    --config configs/maddpg_spread.yaml \
    --checkpoint runs/maddpg_spread/checkpoints/best

# Evaluate a specific IPPO checkpoint
python scripts/evaluate.py \
    --config configs/ippo_spread.yaml \
    --checkpoint runs/ippo_spread/checkpoints/ep_005000 \
    --n_episodes 50
```

Output includes mean return, per-agent breakdowns, and episode-by-episode values.

### Visualisation

```bash
# Plot training curves from one or more runs
python scripts/visualize.py --plot \
    runs/ippo_spread/metrics.csv \
    runs/maddpg_spread/metrics.csv \
    --labels IPPO MADDPG

# Save the plot instead of showing it
python scripts/visualize.py --plot runs/maddpg_spread/metrics.csv --save_plot curves.png

# Render a live episode (opens a pygame window)
python scripts/visualize.py \
    --config configs/maddpg_spread.yaml \
    --checkpoint runs/maddpg_spread/checkpoints/best \
    --render
```

### TensorBoard

```bash
# View all runs
python -m tensorboard.main --logdir runs/

# View a specific run
python -m tensorboard.main --logdir runs/maddpg_spread
```

Then open http://localhost:6006 in your browser. Logged scalars include:
- `train/episode_return` — mean reward per episode across agents
- `train/policy_loss`, `train/value_loss`, `train/entropy` (IPPO)
- `train/critic_loss`, `train/actor_loss` (MADDPG)
- `eval/mean_return` — deterministic evaluation return (every 100 episodes)

---

## Results

> [!NOTE]
> **Hardware Benchmark:** Training completes in ~1.5 min on an RTX 3050 vs ~4 min on a standard CPU for 200 episodes.

### 1. Cooperative Scenario: `simple_spread_v3`

Below is a comparison of learning curves for IPPO, MAPPO, and MADDPG on the cooperative `simple_spread_v3` environment.

![Learning Curve](assets/learning_curve.png)

#### Seed Variance (Final Eval Return over 3 Seeds):
To demonstrate empirical robustness, agents were evaluated across 3 independent seeds.

| Algorithm | Mean Return (± Std) |
|---|---|
| **MADDPG** | -0.810 ± 0.033 |
| **MAPPO** | -3.046 ± 0.231 |
| **IPPO** | -3.349 ± 0.471 |

**Observations:** MADDPG tends to converge faster to a higher mean return on this specific cooperative task, benefiting from full joint state-action Q-values. MAPPO provides a noticeable improvement over IPPO due to its centralized value function stabilizing advantage estimation.

### 2. Competitive Scenario: `simple_tag_v3`

The real value of Centralized Training with Decentralized Execution (CTDE) shines in competitive scenarios. In `simple_tag_v3`, 3 predators cooperate to chase 1 faster prey.

![Learning Curve Tag](assets/learning_curve_tag.png)

![MADDPG Tag Evaluation](assets/evaluation_tag.gif)

*MAPPO predators successfully cornering and tagging the evasive prey.*

**Observations:** CTDE algorithms (MADDPG, MAPPO) excel here because their centralized critics can see the opponent's actions/state during training, allowing them to learn cooperative trapping strategies much faster than IPPO, which treats the evasive prey as unpredictable noise.

---

## Configuration System

Configs use [OmegaConf](https://omegaconf.readthedocs.io/) with YAML files. Every experiment config inherits from `configs/default.yaml` and can override any value.

### `default.yaml` (base config)

```yaml
env:
  name: simple_spread_v3
  max_cycles: 25             # max steps per episode
  continuous_actions: false

training:
  num_episodes: 5000
  eval_interval: 100         # evaluate every N episodes
  save_interval: 500         # save checkpoint every N episodes
  seed: 42
  device: cpu                # "cpu" or "cuda"

network:
  hidden_dim: 128
  num_hidden_layers: 2
  activation: relu           # "relu", "tanh", or "elu"

logging:
  log_dir: runs/
  use_tensorboard: true
  use_csv: true
  print_interval: 50
```

### IPPO-specific (`ippo_spread.yaml`)

```yaml
algorithm:
  name: ippo
  clip_eps: 0.2              # PPO clipping range
  entropy_coef: 0.01         # entropy bonus weight
  value_coef: 0.5            # value loss weight
  gamma: 0.95                # discount factor
  gae_lambda: 0.95           # GAE parameter
  rollout_len: 128           # steps per rollout
  num_epochs: 4              # SGD passes per update
  minibatch_size: 64
  lr: 3.0e-4
  max_grad_norm: 0.5         # gradient clipping
```

### MAPPO-specific (`mappo_spread.yaml`)

Same PPO hyperparameters as IPPO — the difference is entirely in the critic (`CentralizedVCritic` instead of `VCritic`), so no new algorithm-level knobs are introduced:

```yaml
algorithm:
  name: mappo
  clip_eps: 0.2
  entropy_coef: 0.01
  value_coef: 0.5
  gamma: 0.95
  gae_lambda: 0.95
  rollout_len: 128
  num_epochs: 4
  minibatch_size: 64
  lr: 3.0e-4
  max_grad_norm: 0.5
```

### MADDPG-specific (`maddpg_spread.yaml`)

```yaml
env:
  continuous_actions: true   # MADDPG needs continuous actions

algorithm:
  name: maddpg
  buffer_size: 100000        # replay buffer capacity
  batch_size: 1024
  gamma: 0.95
  tau: 0.01                  # Polyak target update rate
  actor_lr: 1.0e-4
  critic_lr: 1.0e-3
  ou_noise_theta: 0.15       # OU noise mean-reversion rate
  ou_noise_sigma: 0.2        # OU noise volatility
  warmup_steps: 1000         # fill buffer before first update
  update_every: 100          # update every N environment steps
  num_updates: 1             # gradient steps per update trigger
```

---

## Architecture Deep Dive

### Environment Layer

**`envs/env_wrapper.py` — `MARLEnvWrapper`**

PettingZoo uses an AEC (Agent-Environment-Cycle) API where agents step one at a time. MARL algorithms expect synchronous round-based transitions where all agents act simultaneously. This wrapper bridges the gap:

- `reset()` → `dict[str, np.ndarray]` — per-agent initial observations.
- `step(actions)` → `(obs, rewards, terminations, truncations, infos)` — all dicts keyed by agent ID.

The wrapper handles done-agent `None` observations (returning zero arrays), and provides `obs_dim` / `act_dim` properties that auto-detect discrete vs. continuous spaces.

**`envs/env_registry.py`**

Maps environment name strings to their constructors. `make_env(cfg)` is the only entry point — the registry validates the name, constructs the raw PettingZoo env, and wraps it.

To add a new environment, add an entry to `_REGISTRY` with the module and metadata.

---

### Network Layer

**`networks/mlp.py` — `build_mlp()`**

All neural networks (actors, critics, encoder) share the same underlying architecture: an MLP with configurable width, depth, and activation. `build_mlp()` is the single constructor that eliminates duplication.

**`networks/actor.py`**

Two actor types cover all three algorithms:

| Class | Algorithm | Output |
|---|---|---|
| `StochasticActor` | IPPO, MAPPO | Categorical distribution over discrete actions. Provides `get_action()` (sample + log-prob + entropy) and `evaluate_action()` (recompute log-prob for a previously taken action — needed for the importance-sampling ratio in PPO). |
| `Actor` | MADDPG | Deterministic continuous action in [-1, 1] via tanh. |

**`networks/critic.py`**

Four critic types:

| Class | Algorithm | Input | Output |
|---|---|---|---|
| `VCritic` | IPPO | Local obs oᵢ | Scalar V(oᵢ) — used as the GAE baseline |
| `CentralizedVCritic` | MAPPO | Joint obs (all agents' observations concatenated) | Scalar V(o₁…oₙ) — CTDE baseline for PPO's GAE |
| `CentralizedCritic` | MADDPG | Joint obs + joint actions (all agents concatenated) | Scalar Q(o, a) — the CTDE mechanism |
| `QCritic` | Extension | Local obs oᵢ + action aᵢ | Scalar Q(oᵢ, aᵢ) — for SAC/TD3 |

**`networks/shared_encoder.py`**

Optional preprocessing head for parameter sharing across homogeneous agents. When all agents have the same observation space, routing observations through shared weights reduces parameter count and regularises training. This is also the extension point for learned communication (CommNet, TarMAC).

---

### Agent Layer

**`agents/base_agent.py` — `BaseAgent`**

Abstract base class defining the four-method interface consumed by Runner and Evaluator:

- `select_actions(obs, explore)` → joint action dict
- `update()` → loss dict
- `save(path)` / `load(path)`

Everything else — buffer management, scheduling, noise — is implementation detail of the subclass.

**`agents/protocols.py`**

Runtime-checkable Protocol types that the training Runner uses for algorithm-specific dispatch:

- `OnPolicyAgent` — has `buffers_ready() → bool` (IPPO: update when rollout buffer is full)
- `OffPolicyAgent` — has `reset_noise() → None` (MADDPG: reset OU noise at episode start)

This replaces `isinstance` checks on concrete classes, keeping the runner decoupled from specific algorithms.

**`agents/factory.py` — `make_agent()`**

Single canonical factory: reads `cfg.algorithm.name` and returns the appropriate agent. Uses lazy imports so importing the factory doesn't pull in both algorithm modules.

---

### Training Layer

**`training/buffer.py`**

Two buffer implementations matching the two algorithmic paradigms:

**`RolloutBuffer`** (on-policy, one per agent):
- Fixed-length: stores exactly `rollout_len` transitions, then blocks.
- GAE computation is built into `get()` — computes advantages and returns in one backward pass.
- Raises `BufferFullError` (not `AssertionError`) when overflowed — this is a real error that should never be silently swallowed.

**`ReplayBuffer`** (off-policy, shared across agents):
- Circular buffer with `capacity` slots.
- Stores **joint** transitions: all agents' observations, actions, rewards, next-observations, and dones together.
- `sample()` guards against requesting more samples than stored (raises `ValueError` with a diagnostic message instead of returning garbage indices).

**`training/runner.py` — `Runner`**

Algorithm-agnostic training loop. The runner drives episode collection, update scheduling, evaluation, and checkpointing without knowing which algorithm it's running. Algorithm-specific behaviour is dispatched via the `OnPolicyAgent` / `OffPolicyAgent` protocols:

- **IPPO path:** check `buffers_ready()` after each step → update when full.
- **MADDPG path:** reset noise at episode start → update every N steps after warmup.

The `run()` method wraps the loop in `try/finally` to guarantee logger flush even on `KeyboardInterrupt` or exceptions.

**`training/logger.py` — `Logger`**

Writes to TensorBoard and CSV simultaneously. Features:
- Context manager (`with Logger(cfg) as log:`).
- Idempotent `close()` — safe to call multiple times.
- Metric name sanitisation (strips control characters before CSV write).
- `PermissionError` guard on CSV open (logs a warning instead of crashing).
- Uses `time.monotonic()` instead of `time.time()` for accurate elapsed timing.

**`training/types.py`**

`TypedDict` definitions for structured data crossing module boundaries:
- `RolloutBatch` — the tensor dict returned by `RolloutBuffer.get()`.
- `EvalResult` — the dict returned by `Evaluator.evaluate_verbose()`.
- `LossDict` — alias for `dict[str, float]`.

---

### Evaluation Layer

**`evaluation/evaluator.py` — `Evaluator`**

Runs episodes with `explore=False` (no noise, no sampling — greedy/deterministic policy) and reports returns. Used both during training (called by Runner every `eval_interval` episodes) and post-training (called by `scripts/evaluate.py`).

`evaluate()` returns a single float (mean across episodes and agents). `evaluate_verbose()` returns a `EvalResult` TypedDict with per-agent and per-episode breakdowns.

**`evaluation/visualizer.py` — `Visualizer`**

Two capabilities:
1. **`render_episode()`** — runs one episode and renders it via PettingZoo's built-in renderer (pygame window or RGB frame capture).
2. **`plot_reward_curves()`** — reads metrics CSV files, pivots them from long to wide format, and plots training/eval curves with smoothing and confidence bands. Supports comparing multiple runs side-by-side.

---

## Testing

```bash
# Run all 29 tests
python -m pytest tests/ -v

# With coverage
python -m pytest tests/ -v --cov=agents --cov=training --cov=envs
```

The test suite comprises **29 tests** across 3 modules, providing comprehensive coverage of the framework's core components:

| Test File | Count | What It Verifies |
|---|---|---|
| `test_agents.py` | 11 tests | Agent construction, action shapes (discrete for IPPO, continuous for MADDPG), buffer fill → update cycle, save/load roundtrip |
| `test_buffer.py` | 10 tests | RolloutBuffer fill detection, GAE output shapes, clear/reset, `BufferFullError` on overflow. ReplayBuffer empty state, store increment, capacity wraparound, sample tensor types and shapes. |
| `test_env_wrapper.py` | 8 tests | Registry listing, unknown env error, env creation, reset/step shapes, obs/act dim properties, full episode completion |

All 29 tests run automatically in CI (`.github/workflows/tests.yml`) on every push and pull request — see the badge at the top of this README for current status.

See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines and [SECURITY.md](SECURITY.md) for the vulnerability reporting policy.

---

## Design Decisions

**Why not Hydra?** OmegaConf gives us structured config merging and CLI overrides without Hydra's magic working-directory changes and decorator-based entry points. For a project this size, the added complexity isn't worth it.

**Why separate actor classes instead of one parametric actor?** A `StochasticActor` (Categorical output) and `Actor` (tanh-bounded deterministic output) have fundamentally different forward signatures. Merging them into one class with mode flags makes the type system useless and the code harder to follow. Two small classes are better than one clever one.

**Why `BufferFullError` instead of `assert`?** Python's `-O` flag strips all `assert` statements. A buffer overflow is a logic error that should always be caught, not silently skipped in production.

**Why `weights_only=True` on `torch.load`?** The default `torch.load` uses `pickle`, which can execute arbitrary Python code. A malicious `.pt` file could run anything on your machine. `weights_only=True` restricts deserialization to tensor data only.

**Why `Protocol` over `isinstance(agent, IPPOAgent)`?** The runner shouldn't know about specific agent classes. Protocols let new algorithms opt into on-policy or off-policy scheduling by implementing the right methods, without modifying the runner.

**Why OU noise instead of Gaussian?** In continuous action spaces, i.i.d. Gaussian noise produces jerky, random trajectories. OU noise is mean-reverting, so the exploration is temporally correlated — the agent tends to keep moving in a direction rather than flipping randomly each step. This produces more coherent exploration.

---

## Extending the Framework

### Add a new algorithm

1. Subclass `BaseAgent` in `agents/`.
2. Implement `select_actions`, `update`, `save`, `load`.
3. If on-policy, implement `buffers_ready()` so Runner knows when to update.
4. If off-policy, implement `reset_noise()` for episode-level noise reset.
5. Add a branch to `agents/factory.py`.
6. Create a config in `configs/`.

### Add a new environment

1. Import the PettingZoo module in `envs/env_registry.py`.
2. Add an entry to `_REGISTRY` with the module and metadata.
3. Create a config file with `env.name` set to the new scenario.

### Possible next steps

- **QMIX** — value decomposition for cooperative tasks, where a mixing network combines per-agent Q-values into a joint Q-value while maintaining the Individual-Global-Max (IGM) property.
- **Learned communication** — replace `SharedEncoder` with a CommNet or TarMAC message-passing layer so agents can exchange information during execution.
- **Self-play** — train competitive agents against copies of themselves, with a curriculum that avoids catastrophic forgetting of earlier strategies.

---

## Tech Stack

| Library | Version | Role |
|---|---|---|
| `torch` | ≥ 2.2 | Neural networks, autograd, optimisation |
| `pettingzoo` | ≥ 1.26 | Multi-agent environment API (AEC interface) |
| `mpe2` | ≥ 1.1 | MPE environments (split out from PettingZoo in v1.26) |
| `gymnasium` | 1.0 | Observation/action space types |
| `omegaconf` | ≥ 2.3 | YAML config loading, merging, CLI overrides |
| `tensorboard` | ≥ 2.16 | Training metric visualisation |
| `matplotlib` | ≥ 3.8 | Reward curve plotting |
| `pandas` | ≥ 2.1 | CSV metrics processing |
| `numpy` | ≥ 1.26 | Array operations |
| `tqdm` | ≥ 4.66 | Training progress bar |
| `rich` | ≥ 13.7 | Console table output during training |
| `pytest` | ≥ 8.0 | Test framework |

---

## References

- Lowe, R., Wu, Y., Tamar, A., Harb, J., Abbeel, P., & Mordatch, I. (2017). *Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments.* NeurIPS. [arXiv:1706.02275](https://arxiv.org/abs/1706.02275) — the MADDPG paper.
- de Witt, C. S., Gupta, T., Makoviichuk, D., Makoviychuk, V., Torr, P. H. S., Sun, M., & Whiteson, S. (2020). *Is Independent Learning All You Need in the StarCraft Multi-Agent Challenge?* [arXiv:2011.09533](https://arxiv.org/abs/2011.09533) — empirical evidence that IPPO works well despite theoretical concerns.
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). *Proximal Policy Optimization Algorithms.* [arXiv:1707.06347](https://arxiv.org/abs/1707.06347) — the PPO algorithm.
- PettingZoo documentation: [https://pettingzoo.farama.org](https://pettingzoo.farama.org)
- MPE2 repository: [https://github.com/Farama-Foundation/MPE2](https://github.com/Farama-Foundation/MPE2)
