# 🚀 Deep RL on LunarLander-v2

A clean, well-documented implementation of three Deep Q-Network variants trained on the **LunarLander-v2** environment from Gymnasium.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange?logo=pytorch)
![Gymnasium](https://img.shields.io/badge/Gymnasium-0.29%2B-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 📌 Algorithms Implemented

| Script | Algorithm | Key Idea |
|--------|-----------|----------|
| `q1_dqn.py` | **DQN** | Experience replay + periodic hard target sync |
| `q2_ddqn.py` | **Double DQN** | Decouple action selection from value estimation |
| `q3_dueling_ddqn.py` | **Dueling DDQN** | Split value & advantage streams + LR sweep |
| `watch_agent.py` | **Visualizer** | Load any saved model and watch it play |

---

## 🧠 Algorithm Overview

### Q1 — Deep Q-Network (DQN)

The foundational deep RL algorithm. Maintains two identical networks:

- **Online network** — updated every step via gradient descent
- **Target network** — frozen copy, hard-synced every `N` steps to stabilize training

```
Bellman target:  y = r + γ · max_{a'} Q_target(s', a')
```

**Network:** `obs(8) → 128 → 128 → 64 → actions(4)`

---

### Q2 — Double DQN (DDQN)

Fixes the **overestimation bias** in vanilla DQN. Instead of letting the same network both *select* and *evaluate* the next action:

```
Vanilla DQN:   y = r + γ · max_{a'} Q_target(s', a')          ← same net picks & evaluates
Double DQN:    y = r + γ · Q_target(s', argmax_{a'} Q_online(s', a'))
                                         ───────────────────────
                                         online picks, target evaluates
```

Also adds: reward shaping (altitude-gain bonus), linear ε-decay, larger hidden layers (256).

---

### Q3 — Dueling DDQN + Hyperparameter Sweep

Adds the **dueling architecture** on top of DDQN:

```
                    ┌─────────────────┐
                    │  Shared Encoder  │
                    │  (128 → 128)     │
                    └────────┬────────┘
                             │
              ┌──────────────┴──────────────┐
              ▼                             ▼
      Value Stream V(s)          Advantage Stream A(s,a)
        (128 → 64 → 1)             (128 → 64 → n_actions)
              │                             │
              └──────────────┬──────────────┘
                             ▼
              Q(s,a) = V(s) + A(s,a) − mean(A)
```

Runs a **learning rate sweep** across 4 configs × 5 seeds and produces comparison plots automatically.

| Config | LR | Expected behavior |
|--------|----|-------------------|
| `lr_5e-5` | 5×10⁻⁵ | Very slow, very stable |
| `lr_1e-4` | 1×10⁻⁴ | Slow but reliable |
| `lr_5e-4` | 5×10⁻⁴ | Good balance ✅ |
| `lr_1e-3` | 1×10⁻³ | Fast, risk of instability |

---

## 📁 Repository Structure

```
deep-rl-lunarlander/
│
├── q1_dqn.py              # DQN training script
├── q2_ddqn.py             # Double DQN training script
├── q3_dueling_ddqn.py     # Dueling DDQN + LR hyperparameter sweep
├── watch_agent.py         # Visualize any saved model
│
├── requirements.txt       # Python dependencies
├── .gitignore             # Ignores models, results, pycache
└── README.md              # This file
```

> **Note:** `models/` and `results/` are created automatically at runtime and are excluded from version control via `.gitignore`.

---

## ⚙️ Setup

### 1. Clone the repo
```bash
git clone https://github.com/<your-username>/deep-rl-lunarlander.git
cd deep-rl-lunarlander
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## 🏃 Training

### Q1 — DQN
```bash
python q1_dqn.py
```
Trains 3 seeds × 100k steps. Saves:
- `dqn_lunar.pth` — best model weights
- `q1_dqn_performance.png` — mean ± std learning curve

---

### Q2 — Double DQN
```bash
python q2_ddqn.py
```
Trains 3 seeds × 200k steps. Saves:
- `ddqn_lunar_best.pth` — best model weights
- `ddqn_lunar_seed{N}.pth` — per-seed checkpoints
- `q2_ddqn_performance.png` — eval + training curves

---

### Q3 — Dueling DDQN Hyperparameter Sweep
```bash
# Full sweep (all 4 LR configs, 5 seeds, 30k steps each)
python q3_dueling_ddqn.py

# Custom options
python q3_dueling_ddqn.py --seeds 0,1,2 --steps 50000 --configs lr_5e-4,lr_1e-3
```

| Flag | Default | Description |
|------|---------|-------------|
| `--seeds` | `0,1,2,3,4` | Comma-separated random seeds |
| `--steps` | `30000` | Training steps per config per seed |
| `--configs` | `all` | Which LR configs to run |

Saves models to `q3_results/<config>/` and plots to `q3_results/`.

---

## 👁️ Watching a Trained Agent

```bash
# Watch DQN agent
python watch_agent.py --model dqn_lunar.pth --agent dqn

# Watch Double DQN agent
python watch_agent.py --model ddqn_lunar_best.pth --agent ddqn

# Watch Dueling DDQN agent
python watch_agent.py --model q3_results/lr_5e-4/model_best.pth --agent dueling

# Extra flags
python watch_agent.py --model <path> --agent <type> --episodes 10 --fps 30
```

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | `dqn_lunar.pth` | Path to `.pth` weights file |
| `--agent` | `dqn` | Architecture: `dqn`, `ddqn`, or `dueling` |
| `--episodes` | `5` | Number of episodes to watch |
| `--fps` | `60` | Playback speed |

> ⚠️ Always match `--agent` to the script that produced the `.pth` file — a mismatch will throw a PyTorch size error.

---

## 📊 Key Hyperparameters

| Parameter | DQN (Q1) | DDQN (Q2) | Dueling (Q3) |
|-----------|----------|-----------|--------------|
| Learning rate | 1e-3 | 1e-3 | sweep |
| Discount γ | 0.99 | 0.99 | 0.99 |
| Batch size | 64 | 64 | 64 |
| Buffer capacity | 50k | 100k | 100k |
| ε start → end | 1.0 → 0.01 | 1.0 → 0.05 | 1.0 → 0.05 |
| ε schedule | multiplicative | linear (80k steps) | linear (15k steps) |
| Target sync | every 500 steps | every 1000 steps | every 500 steps |
| Training steps | 100k | 200k | 30k per config |
| Seeds | 3 | 3 | 5 |

---

## 🌍 Environment

**LunarLander-v2** from [Gymnasium](https://gymnasium.farama.org/environments/box2d/lunar_lander/)

- **Observation:** 8-dimensional vector (position, velocity, angle, leg contacts)
- **Actions:** 4 discrete (do nothing, fire left, fire main, fire right engine)
- **Reward:** +200 for safe landing, −100 for crash, shaping for efficiency
- **Solved:** Mean return ≥ 200 over 100 consecutive episodes

---

## 📦 Dependencies

```
numpy>=1.24.0
torch>=2.0.0
gymnasium>=0.29.0
matplotlib>=3.7.0
```

Install: `pip install -r requirements.txt`

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

## 🙏 References

- Mnih et al. (2015) — [Human-level control through deep reinforcement learning](https://www.nature.com/articles/nature14236) (DQN)
- van Hasselt et al. (2016) — [Deep Reinforcement Learning with Double Q-learning](https://arxiv.org/abs/1509.06461) (DDQN)
- Wang et al. (2016) — [Dueling Network Architectures for Deep Reinforcement Learning](https://arxiv.org/abs/1511.06581) (Dueling)
