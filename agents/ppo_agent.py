import os
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.distributions import Categorical
    TORCH_OK = True
except ImportError:
    TORCH_OK = False


# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
class PPOConfig:
    HIDDEN_DIM    = 128
    LR            = 2e-4
    GAMMA         = 0.99
    GAE_LAMBDA    = 0.95
    CLIP_EPS      = 0.2
    ENTROPY_COEF  = 0.05          # raised from 0.02: prevents action collapse early
    VALUE_COEF    = 0.5
    UPDATE_EPOCHS = 4
    BATCH_SIZE    = 128           # fills across a few short episodes
    MINI_BATCH    = 64
    REWARD_CLIP   = 10.0
    NUM_EPISODES  = 800
    MAX_STEPS     = 500
    SAVE_EVERY    = 50
    MODEL_PATH    = "outputs/ppo_model.pth"
    PLOT_PATH     = "outputs/ppo_curves.png"
    LOG_PATH      = "outputs/ppo_log.csv"


# ---------------------------------------------------------------------------
# Actor-Critic Network
# ---------------------------------------------------------------------------
class ActorCritic(nn.Module if TORCH_OK else object):

    def __init__(self, state_dim: int, action_dim: int, hidden: int):
        if not TORCH_OK:
            return
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.actor  = nn.Linear(hidden, action_dim)
        self.critic = nn.Linear(hidden, 1)

    def forward(self, x):
        feat   = self.backbone(x)
        return self.actor(feat), self.critic(feat)

    def get_action(self, state_tensor):
        logits, value = self.forward(state_tensor)
        dist   = Categorical(logits=logits)
        action = dist.sample()
        return action.item(), dist.log_prob(action), value.squeeze(-1)

    def evaluate(self, states, actions):
        logits, values = self.forward(states)
        dist      = Categorical(logits=logits)
        log_probs = dist.log_prob(actions)
        entropy   = dist.entropy()
        return log_probs, values.squeeze(-1), entropy

    def get_value(self, state_tensor):
        with torch.no_grad():
            _, v = self.forward(state_tensor)
        return v.squeeze(-1).item()


# ---------------------------------------------------------------------------
# Rollout Buffer
# ---------------------------------------------------------------------------
class RolloutBuffer:
    def __init__(self):
        self.states, self.actions    = [], []
        self.log_probs, self.rewards = [], []
        self.values, self.dones      = [], []

    def clear(self):
        self.__init__()

    def add(self, s, a, lp, r, v, d):
        self.states.append(s)
        self.actions.append(a)
        self.log_probs.append(lp)
        self.rewards.append(r)
        self.values.append(v)
        self.dones.append(d)

    def __len__(self):
        return len(self.rewards)


# ---------------------------------------------------------------------------
# PPO Agent
# ---------------------------------------------------------------------------
class PPOAgent:

    def __init__(self, state_dim: int, action_dim: int):
        self.action_dim = action_dim
        self.cfg        = PPOConfig
        self.buffer     = RolloutBuffer()
        self._last_obs  = None

        if TORCH_OK:
            self.device    = torch.device("cpu")
            self.net       = ActorCritic(state_dim, action_dim,
                                         PPOConfig.HIDDEN_DIM).to(self.device)
            self.optimizer = optim.Adam(self.net.parameters(), lr=PPOConfig.LR)
            n_params       = sum(p.numel() for p in self.net.parameters())
            print(f"[PPO] Parameters: {n_params:,}")

    @property
    def epsilon(self):
        return 0.0

    def select_action(self, obs: np.ndarray, explore: bool = True):
        if not TORCH_OK:
            import random
            return random.randrange(self.action_dim)

        self._last_obs = obs

        s = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
        if explore:
            with torch.no_grad():
                action, log_prob, value = self.net.get_action(s)
            self.buffer.add(obs, action, log_prob.item(), 0.0, value.item(), False)
            return action

        return self._goal_aware_action(obs)

    def _goal_aware_action(self, obs: np.ndarray) -> int:
    
        rays       = obs[:12]
        goal_angle = float(obs[13]) * np.pi

        front_clear = float(min(rays[11], rays[0], rays[1]))
        left_clear  = float(min(rays[2:5]))
        right_clear = float(min(rays[8:11]))

        if front_clear < 0.60:
            return 3 if left_clear >= right_clear else 4

        if goal_angle > 0.35:   return 1
        if goal_angle < -0.35:  return 2
        if goal_angle > 0.12:   return 1
        if goal_angle < -0.12:  return 2

        if front_clear > 0.65:  return 0
        return 1 if left_clear >= right_clear else 2

    def store_outcome(self, reward: float, done: bool):
        if self.buffer.rewards:
            clipped = float(np.clip(reward,
                                    -PPOConfig.REWARD_CLIP,
                                    PPOConfig.REWARD_CLIP))
            self.buffer.rewards[-1] = clipped
            self.buffer.dones[-1]   = done

    def flush(self):
        if TORCH_OK and len(self.buffer) > 0:
            return self.learn(force=True)
        return None

    def learn(self, force: bool = False):
        if not TORCH_OK:
            return None
        if not force and len(self.buffer) < PPOConfig.BATCH_SIZE:
            return None
        if len(self.buffer) == 0:
            return None

        returns, advantages = self._compute_gae()

        S      = torch.FloatTensor(np.array(self.buffer.states)).to(self.device)
        A      = torch.LongTensor(self.buffer.actions).to(self.device)
        old_lp = torch.FloatTensor(self.buffer.log_probs).to(self.device)
        Ret    = torch.FloatTensor(returns).to(self.device)
        Adv    = torch.FloatTensor(advantages).to(self.device)
        Adv    = (Adv - Adv.mean()) / (Adv.std() + 1e-8)

        total_loss = 0.0
        n = len(S)
        for _ in range(PPOConfig.UPDATE_EPOCHS):
            idx = np.random.permutation(n)
            for start in range(0, n, PPOConfig.MINI_BATCH):
                mb = idx[start: start + PPOConfig.MINI_BATCH]
                if len(mb) < 2:
                    continue

                log_probs, values, entropy = self.net.evaluate(S[mb], A[mb])
                ratio  = torch.exp(log_probs - old_lp[mb])
                surr1  = ratio * Adv[mb]
                surr2  = torch.clamp(ratio,
                                     1 - PPOConfig.CLIP_EPS,
                                     1 + PPOConfig.CLIP_EPS) * Adv[mb]
                actor_loss = -torch.min(surr1, surr2).mean()
                value_loss = nn.functional.mse_loss(values, Ret[mb])
                loss       = (actor_loss
                              + PPOConfig.VALUE_COEF  * value_loss
                              - PPOConfig.ENTROPY_COEF * entropy.mean())

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
                self.optimizer.step()
                total_loss += loss.item()

        self.buffer.clear()
        return total_loss

    def _compute_gae(self):
    
        rewards = self.buffer.rewards
        values  = self.buffer.values
        dones   = self.buffer.dones
        n       = len(rewards)

        if not dones[-1] and self._last_obs is not None and TORCH_OK:
            last_s   = torch.FloatTensor(self._last_obs).unsqueeze(0).to(self.device)
            last_val = self.net.get_value(last_s)
        else:
            last_val = 0.0

        returns  = np.zeros(n, dtype=np.float32)
        adv      = np.zeros(n, dtype=np.float32)
        last_gae = 0.0

        for t in reversed(range(n)):
            next_val = values[t + 1] if t + 1 < n else last_val
            not_done = 1.0 - float(dones[t])
            delta    = rewards[t] + PPOConfig.GAMMA * next_val * not_done - values[t]
            last_gae = delta + PPOConfig.GAMMA * PPOConfig.GAE_LAMBDA * not_done * last_gae
            adv[t]     = last_gae
            returns[t] = last_gae + values[t]

        return returns, adv

    def decay_epsilon(self):
        pass

    def save(self, path: str):
        if TORCH_OK:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torch.save({"net": self.net.state_dict()}, path)

    def load(self, path: str) -> bool:
        if TORCH_OK and os.path.exists(path):
            ckpt = torch.load(path, map_location=self.device)
            self.net.load_state_dict(ckpt["net"])
            print(f"[PPO] Loaded model from {path}")
            return True
        return False