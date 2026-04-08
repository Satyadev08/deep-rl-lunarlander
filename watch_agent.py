"""
watch_agent.py — Visualize trained DQN, DDQN, or Dueling DDQN on LunarLander-v3
==================================================================================
Usage:
    python watch_agent.py --model dqn_lunar.pth               --agent dqn
    python watch_agent.py --model ddqn_lunar_best.pth         --agent ddqn
    python watch_agent.py --model q3_results/lr_5e-4/model_best.pth --agent dueling

    # Extra options
    python watch_agent.py --model <path> --agent <type> --episodes 10 --fps 30
"""

import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import gymnasium as gym


# ═══════════════════════════════════════════════════════════════════════════════
# Network architectures — must match q1_dqn.py / q2_ddqn.py / q3_dueling_ddqn.py
# ═══════════════════════════════════════════════════════════════════════════════

class QNetwork(nn.Module):
    """DQN — matches q1_dqn.py  (128 → 128 → 64 → actions)"""
    def __init__(self, obs_dim: int, n_actions: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128), nn.ReLU(),
            nn.Linear(128, 128),    nn.ReLU(),
            nn.Linear(128, 64),     nn.ReLU(),
            nn.Linear(64, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class QNet(nn.Module):
    """DDQN — matches q2_ddqn.py  (256 → 256 → actions)"""
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),  nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class DuelingQNet(nn.Module):
    """Dueling DDQN — matches q3_dueling_ddqn.py
       Shared encoder → value stream (scalar) + advantage stream (n_actions)
       Q(s,a) = V(s) + A(s,a) - mean(A)
    """
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),  nn.ReLU(),
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )
        self.advantage_head = nn.Sequential(
            nn.Linear(hidden, 64), nn.ReLU(),
            nn.Linear(64, n_actions),
        )

    def forward(self, x):
        feat = self.encoder(x)
        V    = self.value_head(feat)
        A    = self.advantage_head(feat)
        return V + (A - A.mean(dim=1, keepdim=True))


# ═══════════════════════════════════════════════════════════════════════════════
# Load the right network based on --agent flag
# ═══════════════════════════════════════════════════════════════════════════════

AGENT_MAP = {
    "dqn":     QNetwork,
    "ddqn":    QNet,
    "dueling": DuelingQNet,
}

def load_model(model_path: str, agent_type: str) -> nn.Module:
    if agent_type not in AGENT_MAP:
        raise ValueError(f"Unknown agent '{agent_type}'. Choose from: {list(AGENT_MAP)}")

    env_tmp   = gym.make("LunarLander-v3")
    obs_dim   = env_tmp.observation_space.shape[0]
    n_actions = env_tmp.action_space.n
    env_tmp.close()

    net = AGENT_MAP[agent_type](obs_dim, n_actions)
    net.load_state_dict(torch.load(model_path, map_location="cpu"))
    net.eval()

    print(f"  Agent type : {agent_type.upper()}")
    print(f"  Model file : {model_path}")
    return net


# ═══════════════════════════════════════════════════════════════════════════════
# Watch loop
# ═══════════════════════════════════════════════════════════════════════════════

def watch(model_path: str, agent_type: str, n_episodes: int = 5, fps: int = 60):
    net = load_model(model_path, agent_type)
    env = gym.make("LunarLander-v3", render_mode="human")

    print(f"\nWatching {n_episodes} episodes — close the window to stop early.\n")

    all_returns = []

    for ep in range(1, n_episodes + 1):
        obs, _ = env.reset()
        total, done, steps = 0.0, False, 0

        while not done:
            with torch.no_grad():
                s = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
                a = net(s).argmax(dim=1).item()

            obs, r, terminated, truncated, _ = env.step(a)
            done   = terminated or truncated
            total += r
            steps += 1
            time.sleep(1 / fps)

        all_returns.append(total)
        if total >= 200:
            status = "✅ LANDED"
        elif total >= 0:
            status = "🟡 partial"
        else:
            status = "💥 crashed"

        print(f"  Episode {ep:>2}/{n_episodes}  |  return = {total:+.1f}  |  steps = {steps}  {status}")

    env.close()

    print(f"\n── Summary ({agent_type.upper()}) ─────────────────────────")
    print(f"  Mean return  : {np.mean(all_returns):+.1f}")
    print(f"  Std          : {np.std(all_returns):.1f}")
    print(f"  Best episode : {max(all_returns):+.1f}")
    print(f"  Worst episode: {min(all_returns):+.1f}")
    print(f"  Solved (≥200): {sum(r >= 200 for r in all_returns)}/{n_episodes} episodes")


# ═══════════════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Watch a trained agent on LunarLander-v3",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--model", type=str, default="dqn_lunar.pth",
                        help="Path to saved .pth model file")
    parser.add_argument("--agent", type=str, default="dqn",
                        choices=["dqn", "ddqn", "dueling"],
                        help=(
                            "Architecture to load:\n"
                            "  dqn     → q1_dqn.py         (dqn_lunar.pth)\n"
                            "  ddqn    → q2_ddqn.py        (ddqn_lunar_best.pth)\n"
                            "  dueling → q3_dueling_ddqn.py (q3_results/.../model_best.pth)"
                        ))
    parser.add_argument("--episodes", type=int, default=5,
                        help="Number of episodes to watch (default: 5)")
    parser.add_argument("--fps", type=int, default=60,
                        help="Playback speed in frames per second (default: 60)")
    args = parser.parse_args()

    watch(
        model_path=args.model,
        agent_type=args.agent,
        n_episodes=args.episodes,
        fps=args.fps,
    )