"""
Q3: Dueling Double DQN – Learning Rate Hyperparameter Sweep
=============================================================
New component vs Q2: Dueling network architecture.
  • Shared feature extractor
  • Value stream  V(s)        — scalar
  • Advantage stream A(s, a)  — vector of size n_actions
  • Q(s,a) = V(s) + A(s,a) - mean_a[A(s,a)]

This decomposition helps when many actions produce the same value
(the value stream can learn that, without needing individual action data).

Hyperparameter sweep:
  Learning rates: 5e-5, 1e-4, 5e-4, 1e-3
  Each config is run with 5 seeds for 30,000 steps.
  Final comparison plots are saved automatically.
"""

import os, math, random, shutil
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from collections import deque
import matplotlib.pyplot as plt
import gymnasium as gym

# ── device / shared constants ─────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

GAMMA          = 0.99
BATCH_SIZE     = 64
BUFFER_CAP     = 100_000
WARMUP_STEPS   = 500
EPS_START      = 1.0
EPS_END        = 0.05
EPS_DECAY_STEPS = 15_000
TARGET_SYNC    = 500
MAX_EP_STEPS   = 1_000
EVAL_FREQ      = 2_000
EVAL_EPISODES  = 5

# Learning rate configurations to compare
LR_CONFIGS = {
    "lr_5e-5": {"lr": 5e-5, "label": "LR = 5e-5 (very slow)"},
    "lr_1e-4": {"lr": 1e-4, "label": "LR = 1e-4 (slow)"},
    "lr_5e-4": {"lr": 5e-4, "label": "LR = 5e-4 (moderate)"},
    "lr_1e-3": {"lr": 1e-3, "label": "LR = 1e-3 (fast)"},
}


# ── helpers ───────────────────────────────────────────────────────────────────
def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def linear_eps(step: int) -> float:
    return EPS_START + min(1.0, step / EPS_DECAY_STEPS) * (EPS_END - EPS_START)


def argmax_ties(q: np.ndarray) -> int:
    best = q.max()
    return int(np.random.choice(np.flatnonzero(np.isclose(q, best))))


# ═══════════════════════════════════════════════════════════════════════════════
# Dueling Q-Network
# ═══════════════════════════════════════════════════════════════════════════════
class DuelingQNet(nn.Module):
    """
    Dueling architecture (Wang et al., 2016).

    Forward pass:
        feat = shared_encoder(obs)
        V    = value_head(feat)          # shape (B, 1)
        A    = advantage_head(feat)      # shape (B, n_actions)
        Q    = V + (A - A.mean(dim=1))  # broadcast addition
    """

    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128):
        super().__init__()

        # Shared feature layers
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),  nn.ReLU(),
        )

        # Value stream: hidden → 1
        self.value_head = nn.Sequential(
            nn.Linear(hidden, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )

        # Advantage stream: hidden → n_actions
        self.advantage_head = nn.Sequential(
            nn.Linear(hidden, 64), nn.ReLU(),
            nn.Linear(64, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(x)
        V    = self.value_head(feat)                          # (B, 1)
        A    = self.advantage_head(feat)                      # (B, n_actions)
        Q    = V + (A - A.mean(dim=1, keepdim=True))         # (B, n_actions)
        return Q


# ═══════════════════════════════════════════════════════════════════════════════
# Replay Buffer (same as Q2)
# ═══════════════════════════════════════════════════════════════════════════════
class ReplayBuffer:
    def __init__(self, cap: int = BUFFER_CAP):
        self.buf = deque(maxlen=cap)

    def push(self, s, a, r, ns, done):
        self.buf.append((s, a, r, ns, float(done)))

    def sample(self, n: int):
        batch = random.sample(self.buf, n)
        s, a, r, ns, d = map(np.array, zip(*batch))
        return (s.astype(np.float32), a.astype(np.int64),
                r.astype(np.float32), ns.astype(np.float32),
                d.astype(np.float32))

    def __len__(self):
        return len(self.buf)


# ═══════════════════════════════════════════════════════════════════════════════
# Dueling DDQN Agent
# ═══════════════════════════════════════════════════════════════════════════════
class DuelingDDQNAgent:
    """
    Combines:
      • Dueling architecture (value + advantage streams)
      • Double DQN Bellman target (online picks action, target evaluates it)
    """

    def __init__(self, obs_dim: int, n_actions: int, lr: float = 1e-3):
        self.n_actions   = n_actions
        self._grad_steps = 0

        self.online = DuelingQNet(obs_dim, n_actions).to(DEVICE)
        self.target = DuelingQNet(obs_dim, n_actions).to(DEVICE)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()

        self.optimizer = optim.Adam(self.online.parameters(), lr=lr)
        self.buffer    = ReplayBuffer(BUFFER_CAP)

    def act(self, obs: np.ndarray, eps: float) -> int:
        if random.random() < eps:
            return random.randrange(self.n_actions)
        with torch.no_grad():
            t = torch.tensor(obs, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            q = self.online(t).squeeze(0).cpu().numpy()
        return argmax_ties(q)

    def push(self, *args):
        self.buffer.push(*args)

    def update(self) -> float | None:
        if len(self.buffer) < BATCH_SIZE:
            return None

        s, a, r, ns, d = self.buffer.sample(BATCH_SIZE)
        s  = torch.tensor(s,  device=DEVICE)
        ns = torch.tensor(ns, device=DEVICE)
        a  = torch.tensor(a,  dtype=torch.long, device=DEVICE).unsqueeze(1)
        r  = torch.tensor(r,  device=DEVICE).unsqueeze(1)
        d  = torch.tensor(d,  device=DEVICE).unsqueeze(1)

        q_sa = self.online(s).gather(1, a)

        with torch.no_grad():
            # Double DQN: online selects, target evaluates
            best_a   = self.online(ns).argmax(dim=1, keepdim=True)
            next_q   = self.target(ns).gather(1, best_a)
            target_q = r + GAMMA * next_q * (1.0 - d)

        loss = F.mse_loss(q_sa, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()

        self._grad_steps += 1
        if self._grad_steps % TARGET_SYNC == 0:
            self.target.load_state_dict(self.online.state_dict())

        return loss.item()

    def save(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save(self.online.state_dict(), path)


# ═══════════════════════════════════════════════════════════════════════════════
# Evaluate
# ═══════════════════════════════════════════════════════════════════════════════
def evaluate(agent: DuelingDDQNAgent, env, n: int = EVAL_EPISODES):
    returns = []
    for _ in range(n):
        obs, _ = env.reset()
        total, done = 0.0, False
        while not done:
            a = agent.act(obs, eps=0.0)
            obs, r, terminated, truncated, _ = env.step(a)
            done = terminated or truncated
            total += r
        returns.append(total)
    return float(np.mean(returns)), float(np.std(returns))


# ═══════════════════════════════════════════════════════════════════════════════
# Single training run
# ═══════════════════════════════════════════════════════════════════════════════
def train_one(
    seed: int,
    lr: float,
    total_steps: int = 30_000,
    save_path: str | None = None,
):
    set_seed(seed)
    env = gym.make("LunarLander-v3")
    env.reset(seed=seed)
    env.action_space.seed(seed)

    obs_dim   = env.observation_space.shape[0]
    n_actions = env.action_space.n
    agent     = DuelingDDQNAgent(obs_dim, n_actions, lr=lr)

    # warmup
    obs, _ = env.reset()
    for _ in range(WARMUP_STEPS):
        a = env.action_space.sample()
        ns, r, t, tr, _ = env.step(a)
        agent.push(obs, a, float(r), ns, t or tr)
        obs = ns if not (t or tr) else env.reset()[0]

    obs, _ = env.reset()
    eval_log, ep_returns = [], []
    ep_r, ep_len = 0.0, 0

    for step in range(1, total_steps + 1):
        eps = linear_eps(step)
        a   = agent.act(obs, eps)
        ns, r_env, terminated, truncated, _ = env.step(a)
        done = terminated or truncated

        agent.push(obs, a, float(r_env), ns, done)
        agent.update()

        ep_r   += r_env
        ep_len += 1
        obs     = ns

        if done or ep_len >= MAX_EP_STEPS:
            ep_returns.append(ep_r)
            ep_r, ep_len = 0.0, 0
            obs, _ = env.reset()

        if step % EVAL_FREQ == 0:
            mean_r, std_r = evaluate(agent, env)
            eval_log.append((step, len(ep_returns), mean_r, std_r))
            if save_path:
                agent.save(save_path)

    env.close()
    return eval_log, ep_returns


# ═══════════════════════════════════════════════════════════════════════════════
# Multi-seed configuration trainer
# ═══════════════════════════════════════════════════════════════════════════════
def train_config(
    config_key: str,
    config: dict,
    seeds: list,
    total_steps: int = 30_000,
    save_dir: str = "q3_results",
) -> dict:
    lr    = config["lr"]
    label = config["label"]
    print(f"\n{'='*65}")
    print(f"  Config: {label}  (seeds={seeds})")
    print(f"{'='*65}")

    config_dir = os.path.join(save_dir, config_key)
    os.makedirs(config_dir, exist_ok=True)

    all_logs, all_ep_returns = [], []

    for s in seeds:
        path = os.path.join(config_dir, f"model_seed{s}.pth")
        log, ep_rets = train_one(seed=s, lr=lr, total_steps=total_steps, save_path=path)
        all_logs.append(log)
        all_ep_returns.append(ep_rets)
        if log:
            print(f"  seed {s} final eval: {log[-1][2]:+.2f}")

    # save best seed's model
    if all_logs and all_logs[0]:
        scores = [log[-1][2] for log in all_logs]
        best_s = seeds[int(np.argmax(scores))]
        src    = os.path.join(config_dir, f"model_seed{best_s}.pth")
        dst    = os.path.join(config_dir, "model_best.pth")
        try:
            shutil.copy(src, dst)
            print(f"  Best seed={best_s} ({max(scores):+.2f}) saved → {dst}")
        except Exception as e:
            print(f"  Warning: could not copy best model: {e}")

    return {
        "config_key": config_key,
        "label": label,
        "lr": lr,
        "all_logs": all_logs,
        "all_ep_returns": all_ep_returns,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Comparison plots
# ═══════════════════════════════════════════════════════════════════════════════
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]


def plot_comparison(all_results: list, save_dir: str = "q3_results"):
    os.makedirs(save_dir, exist_ok=True)

    # Build (steps, mean_curve, std_curve) per config
    configs = []
    for res in all_results:
        logs = res["all_logs"]
        if not logs or not logs[0]:
            continue
        steps = [s for s, _, _, _ in logs[0]]
        mat   = np.array([[m for _, _, m, _ in log] for log in logs])
        configs.append({
            "label": res["label"],
            "steps": steps,
            "mean":  mat.mean(axis=0),
            "std":   mat.std(axis=0),
            "final_mean": mat[:, -1].mean(),
            "final_std":  mat[:, -1].std(),
        })

    if len(configs) < 2:
        print("Need ≥2 configs to plot."); return

    # ── Plot 1: all configs on one axes ───────────────────────────────────────
    plt.figure(figsize=(11, 6))
    for i, c in enumerate(configs):
        col = COLORS[i % len(COLORS)]
        plt.plot(c["steps"], c["mean"], color=col, linewidth=2, label=c["label"])
        plt.fill_between(c["steps"],
                         c["mean"] - c["std"],
                         c["mean"] + c["std"],
                         color=col, alpha=0.18)
    plt.axhline(200, color="gray", linestyle="--", linewidth=1, label="solved (200)")
    plt.xlabel("Training steps", fontsize=12)
    plt.ylabel("Average eval return", fontsize=12)
    plt.title("Q3: Dueling DDQN – Learning Rate Comparison", fontsize=14, fontweight="bold")
    plt.legend(fontsize=10); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "Q3_all_configs.png"), dpi=150)
    plt.close()
    print(f"Saved → {save_dir}/Q3_all_configs.png")

    # ── Plot 2: individual 2×2 subplots ───────────────────────────────────────
    n = len(configs)
    ncols = 2; nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 5 * nrows))
    axes = np.array(axes).flatten()

    for i, c in enumerate(configs):
        ax  = axes[i]
        col = COLORS[i % len(COLORS)]
        ax.plot(c["steps"], c["mean"], color=col, linewidth=2, label="Mean")
        ax.fill_between(c["steps"], c["mean"] - c["std"],
                        c["mean"] + c["std"], color=col, alpha=0.25, label="±1 std")
        ax.axhline(200, color="gray", linestyle="--", linewidth=1)
        ax.set_title(c["label"], fontsize=11, fontweight="bold")
        ax.set_xlabel("Steps"); ax.set_ylabel("Return")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)

    for j in range(i + 1, len(axes)):   # hide unused axes
        axes[j].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "Q3_individual_configs.png"), dpi=150)
    plt.close()
    print(f"Saved → {save_dir}/Q3_individual_configs.png")

    # ── Plot 3: bar chart of final performance ────────────────────────────────
    labels       = [c["label"].replace(" ", "\n") for c in configs]
    final_means  = [c["final_mean"] for c in configs]
    final_stds   = [c["final_std"]  for c in configs]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(range(len(labels)), final_means,
                  yerr=final_stds, capsize=8,
                  color=COLORS[:len(labels)], alpha=0.75,
                  edgecolor="black", linewidth=1.5)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Final eval return", fontsize=12)
    ax.set_title("Q3: Final Performance by Learning Rate", fontsize=14, fontweight="bold")
    ax.grid(alpha=0.3, axis="y")

    for bar, m, s in zip(bars, final_means, final_stds):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{m:.1f}\n±{s:.1f}",
                ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "Q3_final_performance.png"), dpi=150)
    plt.close()
    print(f"Saved → {save_dir}/Q3_final_performance.png")

    # ── Summary ───────────────────────────────────────────────────────────────
    best_i = int(np.argmax(final_means))
    print("\n" + "="*65)
    print("  Q3 SUMMARY")
    print("="*65)
    for c, m, s in zip(configs, final_means, final_stds):
        marker = "◀ BEST" if c["label"] == configs[best_i]["label"] else ""
        print(f"  {c['label']:<35} {m:+.2f} ± {s:.2f}  {marker}")
    print(f"\n  Best config: {configs[best_i]['label']}")
    print("="*65)


# ═══════════════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds",   default="0,1,2,3,4",
                        help="Comma-separated seeds")
    parser.add_argument("--steps",  type=int, default=30_000,
                        help="Training steps per config per seed")
    parser.add_argument("--configs", default="all",
                        help="'all' or comma-separated config keys, "
                             "e.g. lr_5e-4,lr_1e-3")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]

    if args.configs == "all":
        configs = LR_CONFIGS
    else:
        keys = [k.strip() for k in args.configs.split(",")]
        configs = {k: LR_CONFIGS[k] for k in keys if k in LR_CONFIGS}

    print(f"\nDevice: {DEVICE}")
    print(f"Seeds:   {seeds}")
    print(f"Steps:   {args.steps:,} per config per seed")
    print(f"Configs: {list(configs.keys())}\n")

    save_dir    = "q3_results"
    all_results = []

    for key, cfg in configs.items():
        result = train_config(
            config_key=key, config=cfg,
            seeds=seeds, total_steps=args.steps, save_dir=save_dir,
        )
        all_results.append(result)

    plot_comparison(all_results, save_dir=save_dir)

    print("\n✅  Q3 complete!")
    print(f"    Models & plots in: {save_dir}/")
