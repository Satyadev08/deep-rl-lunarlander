"""
Q1: Deep Q-Network (DQN) on LunarLander-v3
============================================
Implements:
  - QNetwork: 3-layer MLP
  - ReplayBuffer: fixed-capacity circular buffer
  - DQNAgent: epsilon-greedy + target network + experience replay
  - train(): step-based training loop with periodic evaluation
  - main(): runs 3 seeds, saves best model, plots mean±std curve
"""

import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from collections import deque
import matplotlib.pyplot as plt
import gymnasium as gym

# ── device ────────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── helpers ───────────────────────────────────────────────────────────────────
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_model(net: nn.Module, path: str):
    torch.save(net.state_dict(), path)


# ═══════════════════════════════════════════════════════════════════════════════
# Q-Network
# ═══════════════════════════════════════════════════════════════════════════════
class QNetwork(nn.Module):
    """
    Three hidden-layer MLP mapping observations → Q-values.
    Architecture: obs → 128 → 128 → 64 → n_actions
    """

    def __init__(self, obs_dim: int, n_actions: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128), nn.ReLU(),
            nn.Linear(128, 128),    nn.ReLU(),
            nn.Linear(128, 64),     nn.ReLU(),
            nn.Linear(64, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ═══════════════════════════════════════════════════════════════════════════════
# Replay Buffer
# ═══════════════════════════════════════════════════════════════════════════════
class ReplayBuffer:
    """
    Fixed-capacity FIFO experience replay buffer.
    Stores (s, a, r, s', done) tuples and returns random mini-batches.
    """

    def __init__(self, capacity: int = 50_000):
        self.buf = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buf.append((state, action, reward, next_state, float(done)))

    def sample(self, batch_size: int):
        batch = random.sample(self.buf, batch_size)
        s, a, r, ns, d = map(np.array, zip(*batch))
        return s.astype(np.float32), a, r.astype(np.float32), \
               ns.astype(np.float32), d.astype(np.float32)

    def __len__(self):
        return len(self.buf)


# ═══════════════════════════════════════════════════════════════════════════════
# DQN Agent
# ═══════════════════════════════════════════════════════════════════════════════
class DQNAgent:
    """
    Vanilla DQN agent.
    Key ideas:
      • Online network selects + learns; target network provides stable targets.
      • Target network is hard-copied every `target_sync_freq` gradient steps.
      • Epsilon decays multiplicatively each episode.
    """

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        lr: float = 1e-3,
        gamma: float = 0.99,
        eps_start: float = 1.0,
        eps_end: float = 0.01,
        eps_decay: float = 0.997,
        buffer_cap: int = 50_000,
        batch_size: int = 64,
        target_sync_freq: int = 500,   # gradient steps between hard target copies
    ):
        self.n_actions = n_actions
        self.gamma = gamma
        self.eps = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay
        self.batch_size = batch_size
        self.target_sync_freq = target_sync_freq

        self.online = QNetwork(obs_dim, n_actions).to(DEVICE)
        self.target = QNetwork(obs_dim, n_actions).to(DEVICE)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()

        self.optimizer = optim.Adam(self.online.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_cap)
        self._grad_steps = 0

    # ── action selection ──────────────────────────────────────────────────────
    def select_action(self, state: np.ndarray, explore: bool = True) -> int:
        if explore and random.random() < self.eps:
            return random.randrange(self.n_actions)
        with torch.no_grad():
            s = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            return self.online(s).argmax(dim=1).item()

    # ── learning step ─────────────────────────────────────────────────────────
    def update(self) -> float | None:
        if len(self.buffer) < self.batch_size:
            return None

        s, a, r, ns, d = self.buffer.sample(self.batch_size)

        s  = torch.tensor(s,  device=DEVICE)
        ns = torch.tensor(ns, device=DEVICE)
        a  = torch.tensor(a,  dtype=torch.long,  device=DEVICE).unsqueeze(1)
        r  = torch.tensor(r,  device=DEVICE).unsqueeze(1)
        d  = torch.tensor(d,  device=DEVICE).unsqueeze(1)

        # Current Q(s, a)
        q_sa = self.online(s).gather(1, a)

        # Target: r + γ * max_a' Q_target(s', a')  (zeroed if terminal)
        with torch.no_grad():
            max_next_q = self.target(ns).max(dim=1, keepdim=True)[0]
            target_q   = r + self.gamma * max_next_q * (1.0 - d)

        loss = F.mse_loss(q_sa, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()

        # Hard sync target network
        self._grad_steps += 1
        if self._grad_steps % self.target_sync_freq == 0:
            self.target.load_state_dict(self.online.state_dict())

        return loss.item()

    def decay_epsilon(self):
        self.eps = max(self.eps_end, self.eps * self.eps_decay)


# ═══════════════════════════════════════════════════════════════════════════════
# Evaluation
# ═══════════════════════════════════════════════════════════════════════════════
def evaluate(agent: DQNAgent, env, n_episodes: int = 10):
    """Run n_episodes greedy episodes; return (mean_return, std_return)."""
    returns = []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        total, done = 0.0, False
        while not done:
            a = agent.select_action(obs, explore=False)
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
    total_steps: int = 100_000,
    eval_freq: int = 5_000,
    eval_episodes: int = 10,
) -> tuple:
    """
    Train DQN for `total_steps` environment steps.
    Returns (agent, eval_steps, eval_means, ep_returns).
    """
    set_seed(seed)

    env = gym.make("LunarLander-v3")
    env.reset(seed=seed)
    env.action_space.seed(seed)

    obs_dim  = env.observation_space.shape[0]
    n_actions = env.action_space.n

    agent = DQNAgent(obs_dim, n_actions)

    eval_steps, eval_means = [], []
    ep_returns = []
    total = 0
    ep_return = 0.0

    obs, _ = env.reset()
    print(f"[seed {seed}] training DQN for {total_steps:,} steps …")

    while total < total_steps:
        a = agent.select_action(obs)
        next_obs, r, terminated, truncated, _ = env.step(a)
        done = terminated or truncated

        agent.buffer.push(obs, a, r, next_obs, done)
        agent.update()

        ep_return += r
        obs = next_obs
        total += 1

        if done:
            ep_returns.append(ep_return)
            agent.decay_epsilon()
            ep_return = 0.0
            obs, _ = env.reset()

        # Periodic evaluation
        if total % eval_freq == 0:
            mean_r, std_r = evaluate(agent, env, eval_episodes)
            eval_steps.append(total)
            eval_means.append(mean_r)
            recent = np.mean(ep_returns[-50:]) if ep_returns else 0.0
            print(
                f"  step {total:>6,} | eval {mean_r:+.1f}±{std_r:.1f} "
                f"| train(50) {recent:+.1f} | ε={agent.eps:.3f}"
            )

    env.close()
    return agent, eval_steps, eval_means, ep_returns


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    SEEDS = [0, 1, 2]
    TOTAL_STEPS = 100_000

    all_eval_steps  = None
    all_eval_means  = []
    best_agent, best_score = None, -1e9

    for seed in SEEDS:
        agent, eval_steps, eval_means, _ = train(seed=seed, total_steps=TOTAL_STEPS)
        all_eval_steps = eval_steps
        all_eval_means.append(eval_means)

        final_score = float(np.mean(eval_means[-5:])) if len(eval_means) >= 5 else float(np.mean(eval_means))
        if final_score > best_score:
            best_score = final_score
            best_agent = agent

    # Save best model
    save_model(best_agent.online, "dqn_lunar.pth")
    print(f"\nBest model saved  (score={best_score:.1f})")

    # Plot mean ± std across seeds
    arr = np.array(all_eval_means)
    mean_curve = arr.mean(axis=0)
    std_curve  = arr.std(axis=0)

    plt.figure(figsize=(9, 5))
    plt.plot(all_eval_steps, mean_curve, linewidth=2, label="Mean eval return")
    plt.fill_between(
        all_eval_steps,
        mean_curve - std_curve,
        mean_curve + std_curve,
        alpha=0.25, label="±1 std"
    )
    plt.axhline(200, color="gray", linestyle="--", linewidth=1, label="Solved (200)")
    plt.xlabel("Training steps")
    plt.ylabel("Average return")
    plt.title(f"DQN on LunarLander-v3 ({len(SEEDS)} seeds)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("q1_dqn_performance.png", dpi=150)
    print("Plot saved → q1_dqn_performance.png")
    plt.show()
