import collections
import os
import random

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    TORCH_OK = True
except ImportError:
    TORCH_OK = False


# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
class DQNConfig:
    HIDDEN_DIM    = 128        # smaller network = faster on CPU
    LR            = 3e-4
    GAMMA         = 0.99       # discount factor for future rewards
    EPSILON_START = 1.0        # start fully random
    EPSILON_END   = 0.05       # minimum exploration
    EPSILON_DECAY = 0.995      # multiplicative decay per episode
    BATCH_SIZE    = 64
    REPLAY_SIZE   = 20_000
    TARGET_UPDATE = 10         # episodes between target-net syncs
    MIN_REPLAY    = 200        # minimum experiences before learning
    NUM_EPISODES  = 500
    MAX_STEPS     = 500
    SAVE_EVERY    = 50
    MODEL_PATH    = "outputs/dqn_model.pth"
    PLOT_PATH     = "outputs/dqn_curves.png"
    LOG_PATH      = "outputs/dqn_log.csv"


# ---------------------------------------------------------------------------
# Neural Network — Dueling DQN architecture
# ---------------------------------------------------------------------------
class QNetwork(nn.Module if TORCH_OK else object):

    def __init__(self, state_dim: int, action_dim: int, hidden: int):
        if not TORCH_OK:
            return
        super().__init__()
        # Shared feature extractor
        self.feature = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        # Value stream V(s)
        self.value = nn.Sequential(
            nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )
        # Advantage stream A(s,a)
        self.advantage = nn.Sequential(
            nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, action_dim),
        )

    def forward(self, x):
        feat = self.feature(x)
        V    = self.value(feat)
        A    = self.advantage(feat)
        return V + A - A.mean(dim=-1, keepdim=True)


# ---------------------------------------------------------------------------
# Replay Buffer
# ---------------------------------------------------------------------------
class ReplayBuffer:
    def __init__(self, capacity: int):
        self._buf = collections.deque(maxlen=capacity)

    def push(self, s, a, r, s_, done):
        self._buf.append((
            np.array(s,  dtype=np.float32), int(a), float(r),
            np.array(s_, dtype=np.float32), float(done),
        ))

    def sample(self, batch_size: int):
        batch = random.sample(self._buf, batch_size)
        s, a, r, s_, d = zip(*batch)
        return (np.array(s), np.array(a), np.array(r),
                np.array(s_), np.array(d))

    def __len__(self):
        return len(self._buf)


# ---------------------------------------------------------------------------
# DQN Agent
# ---------------------------------------------------------------------------
class DQNAgent:

    def __init__(self, state_dim: int, action_dim: int):
        self.state_dim  = state_dim
        self.action_dim = action_dim
        self.epsilon    = DQNConfig.EPSILON_START
        self.replay     = ReplayBuffer(DQNConfig.REPLAY_SIZE)
        self.cfg        = DQNConfig

        if TORCH_OK:
            self.device     = torch.device("cpu")   # CPU-only as required
            self.policy_net = QNetwork(state_dim, action_dim,
                                       DQNConfig.HIDDEN_DIM).to(self.device)
            self.target_net = QNetwork(state_dim, action_dim,
                                       DQNConfig.HIDDEN_DIM).to(self.device)
            self.target_net.load_state_dict(self.policy_net.state_dict())
            self.target_net.eval()
            self.optimizer  = optim.Adam(self.policy_net.parameters(),
                                         lr=DQNConfig.LR)
            self.loss_fn    = nn.SmoothL1Loss()   # Huber loss — robust to outliers
            n_params = sum(p.numel() for p in self.policy_net.parameters())
            print(f"[DQN] Parameters: {n_params:,}")

    def select_action(self, state: np.ndarray, explore: bool = True) -> int:
        # Epsilon-greedy: random action with prob epsilon, greedy otherwise
        if explore and random.random() < self.epsilon:
            return random.randrange(self.action_dim)
        if not TORCH_OK:
            return random.randrange(self.action_dim)
        with torch.no_grad():
            s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            return int(self.policy_net(s).argmax(dim=1).item())

    def learn(self):
        if not TORCH_OK or len(self.replay) < DQNConfig.MIN_REPLAY:
            return None

        s, a, r, s_, d = self.replay.sample(DQNConfig.BATCH_SIZE)
        S  = torch.FloatTensor(s).to(self.device)
        A  = torch.LongTensor(a).unsqueeze(1).to(self.device)
        R  = torch.FloatTensor(r).unsqueeze(1).to(self.device)
        S_ = torch.FloatTensor(s_).to(self.device)
        D  = torch.FloatTensor(d).unsqueeze(1).to(self.device)

        # Bellman target using Double DQN
        with torch.no_grad():
            best_a  = self.policy_net(S_).argmax(dim=1, keepdim=True)
            tgt_q   = self.target_net(S_).gather(1, best_a)
            y       = R + DQNConfig.GAMMA * tgt_q * (1 - D)

        q    = self.policy_net(S).gather(1, A)
        loss = self.loss_fn(q, y)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)
        self.optimizer.step()
        return float(loss.item())

    def decay_epsilon(self):
        self.epsilon = max(DQNConfig.EPSILON_END,
                           self.epsilon * DQNConfig.EPSILON_DECAY)

    def sync_target(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def save(self, path: str):
        if TORCH_OK:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torch.save({
                "policy": self.policy_net.state_dict(),
                "target": self.target_net.state_dict(),
                "epsilon": self.epsilon,
            }, path)

    def load(self, path: str) -> bool:
        if TORCH_OK and os.path.exists(path):
            ckpt = torch.load(path, map_location=self.device)
            self.policy_net.load_state_dict(ckpt["policy"])
            self.target_net.load_state_dict(ckpt["target"])
            self.epsilon = ckpt.get("epsilon", DQNConfig.EPSILON_END)
            self.target_net.eval()
            print(f"[DQN] Loaded model from {path}")
            return True
        return False
