import csv
import os
import sys

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    MPL_OK = True
except ImportError:
    MPL_OK = False

from environment import RobotNavEnv, STATE_DIM, ACTION_DIM


# ---------------------------------------------------------------------------
# Helper: smooth a list with a rolling window
# ---------------------------------------------------------------------------
def smooth(arr, w=20):
    return [np.mean(arr[max(0, i - w + 1): i + 1]) for i in range(len(arr))]


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------
class Trainer:
    def __init__(self, agent, agent_name: str, env_kwargs: dict | None = None):
        self.agent      = agent
        self.name       = agent_name
        self.cfg        = agent.cfg
        self.env        = RobotNavEnv(render=False, **(env_kwargs or {}))
        self.history    = {k: [] for k in
                           ["episode", "reward", "success",
                            "epsilon", "steps", "loss"]}

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------
    def run(self):
        print("=" * 60)
        print(f"  Training: {self.name.upper()}  |  "
              f"Episodes: {self.cfg.NUM_EPISODES}")
        print("=" * 60)

        best_reward = -float("inf")
        is_ppo      = self.name.lower() == "ppo"

        for ep in range(1, self.cfg.NUM_EPISODES + 1):
            obs      = self.env.reset()
            total_r  = 0.0
            losses   = []
            success  = False
            steps    = 0

            for step in range(self.cfg.MAX_STEPS):
                action = self.agent.select_action(obs, explore=True)

                next_obs, reward, done, info = self.env.step(action)
                total_r += reward
                steps   += 1

                # Store experience and learn
                if is_ppo:
                    # PPO stores transitions internally via select_action,
                    # we just update the reward/done for the last transition
                    self.agent.store_outcome(reward, done)
                    # FIX: do NOT flush mid-episode based on BATCH_SIZE.
                    # Flushing mid-episode cuts trajectories and produces a
                    # wrong bootstrap value, which corrupts the advantages.
                    # Instead, accumulate the full episode and flush at end.
                else:
                    # DQN / Q-Learning: learn after every step
                    if hasattr(self.agent, "replay"):
                        # DQN
                        self.agent.replay.push(obs, action, reward,
                                               next_obs, done)
                        loss = self.agent.learn()
                    else:
                        # Q-Learning
                        loss = self.agent.learn(obs, action, reward,
                                                next_obs, done)
                    if loss is not None:
                        losses.append(loss)

                obs = next_obs
                if done:
                    success = info.get("success", False)
                    break

            if is_ppo:
                # FIX: Always flush at episode end, regardless of buffer size.
                # Previously gated on >= BATCH_SIZE, so short episodes (e.g.
                # a 30-step collision) never triggered an update at all — the
                # policy never learned from early terminations.
                # flush() passes force=True to skip the size guard.
                if hasattr(self.agent, "flush"):
                    loss = self.agent.flush()
                elif len(self.agent.buffer) > 0:
                    loss = self.agent.learn(force=True)
                else:
                    loss = None
                if loss is not None:
                    losses.append(loss)

            self.agent.decay_epsilon()

            # Sync DQN target network periodically
            if (self.name.lower() == "dqn"
                    and ep % self.cfg.TARGET_UPDATE == 0):
                self.agent.sync_target()

            avg_loss = float(np.mean(losses)) if losses else 0.0
            self._record(ep, total_r, success, avg_loss, steps)

            if ep % 10 == 0 or ep <= 3:
                self._log_console(ep, total_r, success, avg_loss)

            # Save best model
            if total_r > best_reward:
                best_reward = total_r
                best_path = self.cfg.MODEL_PATH.replace(
                    ".pth", "_best.pth").replace(".pkl", "_best.pkl")
                self.agent.save(best_path)

            if ep % self.cfg.SAVE_EVERY == 0:
                self.agent.save(self.cfg.MODEL_PATH)
                self._save_plots()
                self._save_csv()

        # Final save
        self.agent.save(self.cfg.MODEL_PATH)
        self._save_plots()
        self._save_csv()
        self.env.close()
        print(f"\n[{self.name.upper()}] Training complete. "
              f"Best reward: {best_reward:.1f}")

    # ------------------------------------------------------------------
    # Logging helpers
    # ------------------------------------------------------------------
    def _record(self, ep, reward, success, loss, steps):
        h = self.history
        h["episode"].append(ep)
        h["reward"].append(reward)
        h["success"].append(int(success))
        h["epsilon"].append(float(self.agent.epsilon))
        h["steps"].append(steps)
        h["loss"].append(loss)

    def _log_console(self, ep, reward, success, loss):
        recent_r  = self.history["reward"][-20:]
        recent_sr = self.history["success"][-20:]
        print(
            f"[{self.name.upper()}] "
            f"Ep {ep:>3}/{self.cfg.NUM_EPISODES}  "
            f"R: {reward:>8.1f}  "
            f"AvgR(20): {np.mean(recent_r):>7.1f}  "
            f"SR(20): {np.mean(recent_sr)*100:>5.1f}%  "
            f"eps: {self.agent.epsilon:.3f}  "
            f"Loss: {loss:.4f}"
        )

    def _save_plots(self):
        if not MPL_OK or len(self.history["episode"]) < 2:
            return
        os.makedirs("outputs", exist_ok=True)

        h   = self.history
        eps = h["episode"]

        fig, axes = plt.subplots(2, 2, figsize=(11, 7))
        fig.suptitle(f"{self.name.upper()} Training Curves",
                     fontsize=13, fontweight="bold")

        # Reward
        ax = axes[0, 0]
        ax.plot(eps, h["reward"], alpha=0.25, color="steelblue")
        ax.plot(eps, smooth(h["reward"]), color="steelblue",
                linewidth=2, label="20-ep avg")
        ax.set_title("Episode Reward"); ax.set_xlabel("Episode")
        ax.set_ylabel("Total Reward"); ax.legend(); ax.grid(alpha=0.3)

        # Success rate
        ax = axes[0, 1]
        sr = [np.mean(h["success"][max(0, i-19): i+1]) * 100
              for i in range(len(h["success"]))]
        ax.plot(eps, sr, color="green", linewidth=2)
        ax.set_title("Success Rate (20-ep rolling)")
        ax.set_xlabel("Episode"); ax.set_ylabel("Success Rate (%)")
        ax.set_ylim(0, 105); ax.grid(alpha=0.3)

        # Epsilon
        ax = axes[1, 0]
        ax.plot(eps, h["epsilon"], color="orange", linewidth=2)
        ax.set_title("Exploration Rate"); ax.set_xlabel("Episode")
        ax.set_ylabel("Epsilon"); ax.grid(alpha=0.3)

        # Loss
        ax = axes[1, 1]
        ax.plot(eps, h["loss"], alpha=0.3, color="red")
        ax.plot(eps, smooth(h["loss"]), color="red",
                linewidth=2, label="20-ep avg")
        ax.set_title("Training Loss"); ax.set_xlabel("Episode")
        ax.set_ylabel("Loss"); ax.legend(); ax.grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.cfg.PLOT_PATH, dpi=130, bbox_inches="tight")
        plt.close(fig)
        print(f"  [Plot] Saved -> {self.cfg.PLOT_PATH}")

    def _save_csv(self):
        os.makedirs("outputs", exist_ok=True)
        h = self.history
        with open(self.cfg.LOG_PATH, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["episode", "reward", "success",
                             "epsilon", "steps", "loss"])
            for i in range(len(h["episode"])):
                writer.writerow([h["episode"][i], h["reward"][i],
                                  h["success"][i], h["epsilon"][i],
                                  h["steps"][i],   h["loss"][i]])


# ---------------------------------------------------------------------------
# Comparison plot — call after training all three agents
# ---------------------------------------------------------------------------
def plot_comparison():
    if not MPL_OK:
        return

    import glob
    logs = {
        "DQN":       "outputs/dqn_log.csv",
        "Q-Learning":"outputs/qlearning_log.csv",
        "PPO":       "outputs/ppo_log.csv",
    }
    colors = {"DQN": "steelblue", "Q-Learning": "darkorange", "PPO": "green"}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Agent Comparison", fontsize=14, fontweight="bold")

    for name, path in logs.items():
        if not os.path.exists(path):
            continue
        data = np.genfromtxt(path, delimiter=",", skip_header=1)
        if data.ndim < 2 or len(data) == 0:
            continue
        eps     = data[:, 0]
        rewards = data[:, 1]
        success = data[:, 2]

        sr_smooth = [np.mean(success[max(0, i-19): i+1]) * 100
                     for i in range(len(success))]

        axes[0].plot(eps, smooth(rewards), label=name,
                     color=colors[name], linewidth=2)
        axes[1].plot(eps, sr_smooth, label=name,
                     color=colors[name], linewidth=2)

    axes[0].set_title("Avg Reward (20-ep rolling)")
    axes[0].set_xlabel("Episode"); axes[0].set_ylabel("Reward")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].set_title("Success Rate (20-ep rolling)")
    axes[1].set_xlabel("Episode"); axes[1].set_ylabel("Success Rate (%)")
    axes[1].set_ylim(0, 105); axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    path = "outputs/comparison.png"
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"[Comparison] Saved -> {path}")