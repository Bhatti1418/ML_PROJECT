import os
import pickle
import random
import numpy as np

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
class QLConfig:
    ALPHA         = 0.25          # higher LR: fast convergence with small table
    GAMMA         = 0.99
    EPSILON_START = 0.9
    EPSILON_END   = 0.05
    EPSILON_DECAY = 0.995         # faster decay appropriate for 120-state space
    NUM_EPISODES  = 800
    MAX_STEPS     = 500
    SAVE_EVERY    = 50
    MODEL_PATH    = "outputs/qlearning_model.pkl"
    PLOT_PATH     = "outputs/qlearning_curves.png"
    LOG_PATH      = "outputs/qlearning_log.csv"

    BINS_FRONT = 3   # front clearance: near / mid / far
    BINS_DIST  = 5   # goal distance:   5 bands
    BINS_ANGLE = 8   # goal angle:      8 sectors across [-pi, pi]


# ---------------------------------------------------------------------------
# State discretiser
# ---------------------------------------------------------------------------
def discretise(obs: np.ndarray) -> tuple:
    
    cfg = QLConfig

    # Front clearance: worst of forward ray and both ±30-degree neighbours
    front_ray = float(min(obs[11], obs[0], obs[1]))
    dist      = float(obs[12])
    angle     = float(obs[13])

    d_front = int(np.clip(front_ray,       0, 0.9999) * cfg.BINS_FRONT)
    d_dist  = int(np.clip(dist,            0, 0.9999) * cfg.BINS_DIST)
    d_angle = int(np.clip((angle + 1) / 2, 0, 0.9999) * cfg.BINS_ANGLE)

    return (d_front, d_dist, d_angle)


# ---------------------------------------------------------------------------
# Q-Learning Agent
# ---------------------------------------------------------------------------
class QLearningAgent:

    def __init__(self, action_dim: int):
        self.action_dim = action_dim
        self.epsilon    = QLConfig.EPSILON_START
        self.cfg        = QLConfig
        self.q_table: dict = {}
        print("[QLearning] Tabular agent initialised.  "
              f"State space: {QLConfig.BINS_FRONT}x{QLConfig.BINS_DIST}x"
              f"{QLConfig.BINS_ANGLE} = "
              f"{QLConfig.BINS_FRONT*QLConfig.BINS_DIST*QLConfig.BINS_ANGLE} states")

    def _get_q(self, state: tuple) -> np.ndarray:
        if state not in self.q_table:
            q0 = np.full(self.action_dim, 0.10, dtype=np.float64)
            if self.action_dim >= 6:
                q0[5] = -1.0   # idle: strongly discouraged from unseen states
            self.q_table[state] = q0
        return self.q_table[state]

    def select_action(self, obs: np.ndarray, explore: bool = True) -> int:
        state = discretise(obs)
        qvals = self._get_q(state)

        if explore and random.random() < self.epsilon:
            return random.choice([0, 1, 2, 3, 4])   # no idle during exploration

        action = int(np.argmax(qvals))
        if action == 5 and self.action_dim >= 6:
            action = int(np.argmax(qvals[:5]))       # never choose idle greedily
        return action

    def learn(self, obs, action, reward, next_obs, done):
        s  = discretise(obs)
        s_ = discretise(next_obs)

        q_current = self._get_q(s)[action]
        q_next    = 0.0 if done else float(np.max(self._get_q(s_)))

        td_target = reward + QLConfig.GAMMA * q_next
        td_error  = td_target - q_current
        self._get_q(s)[action] += QLConfig.ALPHA * td_error

        return abs(td_error)

    def decay_epsilon(self):
        self.epsilon = max(QLConfig.EPSILON_END,
                           self.epsilon * QLConfig.EPSILON_DECAY)

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"q_table": self.q_table, "epsilon": self.epsilon}, f)

    def load(self, path: str) -> bool:
        if os.path.exists(path):
            with open(path, "rb") as f:
                data = pickle.load(f)
            self.q_table = data["q_table"]
            self.epsilon = data.get("epsilon", QLConfig.EPSILON_END)
            print(f"[QLearning] Loaded Q-table ({len(self.q_table)} states) from {path}")
            return True
        return False