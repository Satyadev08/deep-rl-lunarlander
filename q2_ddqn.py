"""
Q2: Double DQN (DDQN) on LunarLander-v2
==========================================
Key difference from vanilla DQN (Q1):
  • Action selection: online network picks the best *action*
  • Value estimation: target network evaluates that action's value
  This decoupling eliminates the maximization bias present in vanilla DQN.

Also adds:
  • Linear epsilon decay (instead of multiplicative)
  • Reward shaping: small bonus proportional to altitude gain
  • Multi-seed training with mean±std plots
"""

import os
import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from collections import deque
import matplotlib.pyplot as plt
import gymnasium as gym

# ── device / config ───────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

GAMMA          = 0.99
LR             = 1e-3
BATCH_SIZE     = 64
BUFFER_CAP     = 100_000
WARMUP_STEPS   = 1_000          # fill buffer before learning starts
EPS_START      = 1.0
EPS_END        = 0.05
EPS_DECAY_STEPS = 80_000        # linear decay over this many env steps
TARGET_SYNC    = 1_000          # hard-copy target every N gradient steps
MAX_EP_STEPS   = 1_000          # max steps per episode (safety cap)
EVAL_FREQ      = 10_000
EVAL_EPISODES  = 8


# ── helpers ───────────────────────────────────────────────────────────────────
def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def linear_epsilon(step: int) -> float:
    """Linearly anneal ε from EPS_START to EPS_END over EPS_DECAY_STEPS."""
    frac = min(1.0, step / EPS_DECAY_STEPS)
    return EPS_START + frac * (EPS_END - EPS_START)


def argmax_break_ties(q: np.ndarray) -> int:
    """Uniform random tiebreaking among maximum Q-value actions."""
    best = q.max()
    candidates = np.flatnonzero(np.isclose(q, best))
    return int(np.random.choice(candidates))


# ═══════════════════════════════════════════════════════════════════════════════
# Network (same architecture for both vanilla DQN and DDQN — difference is in
# the Bellman target computation, NOT the network)
# ═══════════════════════════════════════════════════════════════════════════════
class QNet(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),  nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)


# ═══════════════════════════════════════════════════════════════════════════════
# Replay Buffer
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
# DDQN Agent
# ═══════════════════════════════════════════════════════════════════════════════
class DDQNAgent:
    """
    Double DQN agent.

    Bellman target:
        y = r + γ · Q_target(s', argmax_{a'} Q_online(s', a'))
                   ─────────────────────────────────────────────
                   target evaluates the action that *online* picks
                   (instead of directly taking max over target's Q-values)
    """

    def __init__(self, obs_dim: int, n_actions: int):
        self.n_actions = n_actions
        self._grad_steps = 0

        self.online = QNet(obs_dim, n_actions).to(DEVICE)
        self.target = QNet(obs_dim, n_actions).to(DEVICE)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()

        self.optimizer = optim.Adam(self.online.parameters(), lr=LR)
        self.buffer = ReplayBuffer(BUFFER_CAP)

    def act(self, obs: np.ndarray, eps: float) -> int:
        if random.random() < eps:
            return random.randrange(self.n_actions)
        with torch.no_grad():
            t = torch.tensor(obs, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            q = self.online(t).squeeze(0).cpu().numpy()
        return argmax_break_ties(q)

    def push(self, s, a, r, ns, done):
        self.buffer.push(s, a, r, ns, done)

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
            # DDQN: online picks action, target evaluates it
            best_actions = self.online(ns).argmax(dim=1, keepdim=True)
            next_q       = self.target(ns).gather(1, best_actions)
            target_q     = r + GAMMA * next_q * (1.0 - d)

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
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(self.online.state_dict(), path)


# ═══════════════════════════════════════════════════════════════════════════════
# Reward shaping
# ═══════════════════════════════════════════════════════════════════════════════
# LunarLander obs[1] = y-position (higher = further from ground).
# We give a small bonus for moving upward (early on, the lander tends to
# crash quickly; this nudges it to stay aloft and explore).
ALTITUDE_SHAPING = 0.3

def shape_reward(r_env: float, obs: np.ndarray, next_obs: np.ndarray) -> float:
    """Add a small altitude-gain shaping signal on top of environment reward."""
    altitude_gain = float(next_obs[1]) - float(obs[1])
    return r_env + ALTITUDE_SHAPING * altitude_gain


# ═══════════════════════════════════════════════════════════════════════════════
# Evaluation
# ═══════════════════════════════════════════════════════════════════════════════
def evaluate(agent: DDQNAgent, env, n_episodes: int = EVAL_EPISODES):
    returns = []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        total, done = 0.0, False
        while not done:
            a = agent.act(obs, eps=0.0)   # fully greedy
            obs, r, terminated, truncated, _ = env.step(a)
            done = terminated or truncated
            total += r
        returns.append(total)
    return float(np.mean(returns)), float(np.std(returns))


# ═══════════════════════════════════════════════════════════════════════════════
# Training loop
# ═══════════════════════════════════════════════════════════════════════════════
def train(
    seed: int = 0,
    total_steps: int = 200_000,
    save_path: str = "ddqn_lunar.pth",
):
    set_seed(seed)

    env = gym.make("LunarLander-v3")
    env.reset(seed=seed)
    env.action_space.seed(seed)

    obs_dim   = env.observation_space.shape[0]
    n_actions = env.action_space.n
    agent     = DDQNAgent(obs_dim, n_actions)

    # ── warmup: fill buffer with random transitions ───────────────────────────
    obs, _ = env.reset()
    for _ in range(WARMUP_STEPS):
        a = env.action_space.sample()
        next_obs, r, terminated, truncated, _ = env.step(a)
        done = terminated or truncated
        agent.push(obs, a, shape_reward(r, obs, next_obs), next_obs, done)
        obs = next_obs if not done else env.reset()[0]

    # ── main training loop ────────────────────────────────────────────────────
    obs, _ = env.reset()
    ep_returns, ep_steps_log = [], []
    eval_log     = []   # list of (step, mean_r, std_r)
    ep_r, ep_len = 0.0, 0

    print(f"[seed {seed}]  DDQN  {total_steps:,} steps …")

    for step in range(1, total_steps + 1):
        eps = linear_epsilon(step)
        a   = agent.act(obs, eps)

        next_obs, r_env, terminated, truncated, _ = env.step(a)
        done = terminated or truncated

        r_shaped = shape_reward(r_env, obs, next_obs)
        agent.push(obs, a, r_shaped, next_obs, done)
        agent.update()

        ep_r   += r_shaped
        ep_len += 1
        obs     = next_obs

        if done or ep_len >= MAX_EP_STEPS:
            ep_returns.append(ep_r)
            ep_steps_log.append(ep_len)
            ep_r, ep_len = 0.0, 0
            obs, _ = env.reset()

        if step % EVAL_FREQ == 0:
            mean_r, std_r = evaluate(agent, env)
            eval_log.append((step, mean_r, std_r))
            recent = np.mean(ep_returns[-50:]) if ep_returns else 0.0
            print(
                f"  step {step:>7,} | eval {mean_r:+.1f}±{std_r:.1f} "
                f"| train(50) {recent:+.1f} | ε={eps:.3f}"
            )
            agent.save(save_path)

    env.close()
    return agent, eval_log, ep_returns, ep_steps_log


# ═══════════════════════════════════════════════════════════════════════════════
# Multi-seed training + plotting
# ═══════════════════════════════════════════════════════════════════════════════
def train_multiseed(seeds, total_steps: int = 200_000, save_prefix: str = "ddqn_lunar"):
    all_logs, all_ep_returns = [], []
    best_agent, best_score   = None, -1e9

    for s in seeds:
        agent, log, ep_rets, _ = train(
            seed=s,
            total_steps=total_steps,
            save_path=f"{save_prefix}_seed{s}.pth",
        )
        all_logs.append(log)
        all_ep_returns.append(ep_rets)

        final = float(np.mean([m for _, m, _ in log[-5:]])) if log else -1e9
        if final > best_score:
            best_score = final
            best_agent = agent

    if best_agent:
        best_agent.save(f"{save_prefix}_best.pth")
        print(f"\nBest model saved  (final eval={best_score:.1f})")

    # Align eval curves across seeds (same step checkpoints assumed)
    if not all_logs or not all_logs[0]:
        return

    steps = [s for s, _, _ in all_logs[0]]
    mat   = np.array([[m for _, m, _ in log] for log in all_logs])
    mean_curve = mat.mean(axis=0)
    std_curve  = mat.std(axis=0)

    # ── subplots ──────────────────────────────────────────────────────────────
    fig, axs = plt.subplots(1, 2, figsize=(14, 5))

    # (a) eval mean±std
    axs[0].plot(steps, mean_curve, linewidth=2, label="mean eval return")
    axs[0].fill_between(steps, mean_curve - std_curve,
                         mean_curve + std_curve, alpha=0.25, label="±1 std")
    axs[0].axhline(200, color="gray", linestyle="--", linewidth=1, label="solved (200)")
    axs[0].set_xlabel("Training steps"); axs[0].set_ylabel("Average return")
    axs[0].set_title("DDQN – Evaluation return (mean ± std)")
    axs[0].legend(); axs[0].grid(alpha=0.3)

    # (b) training curves per seed (100-ep moving average)
    def moving_avg(x, w=100):
        x = np.asarray(x, dtype=float)
        if len(x) < w:
            return np.convolve(x, np.ones(len(x)) / len(x), mode="valid")
        return np.convolve(x, np.ones(w) / w, mode="valid")

    for i, (ep_rets, s) in enumerate(zip(all_ep_returns, seeds)):
        ma = moving_avg(ep_rets)
        axs[1].plot(np.arange(1, len(ma) + 1), ma, label=f"seed {s}")
    axs[1].set_xlabel("Episode"); axs[1].set_ylabel("Return (100-ep MA)")
    axs[1].set_title("DDQN – Training return (100-episode moving avg)")
    axs[1].legend(); axs[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("q2_ddqn_performance.png", dpi=150)
    print("Plot saved → q2_ddqn_performance.png")
    plt.show()


# ── entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    train_multiseed(seeds=[0, 1, 2], total_steps=200_000)
