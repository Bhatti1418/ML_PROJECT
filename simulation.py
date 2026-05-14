import time
import numpy as np
from environment import RobotNavEnv, STATE_DIM, ACTION_DIM, SIM_HZ, SUBSTEPS


def run_simulation(agent, agent_name: str, model_path: str,
                   n_episodes: int = 5,
                   env_kwargs: dict | None = None,
                   stochastic_demo: bool = False):

    print(f"\n[Simulation] Opening PyBullet GUI for {agent_name.upper()} ...")

    loaded = agent.load(model_path)
    if not loaded:
        # Try the _best variant
        best_path = model_path.replace(".pth", "_best.pth").replace(
            ".pkl", "_best.pkl")
        loaded = agent.load(best_path)

    if not loaded:
        print("[Simulation] No saved model found — showing random policy.")

    env = RobotNavEnv(render=True, **(env_kwargs or {}))

    episode_data = []   # collect all episodes, then display best

    for ep in range(1, n_episodes + 1):
        obs     = env.reset()
        done    = False
        total_r = 0.0
        steps   = 0
        frames  = []    # store (obs, reward, done, info) for replay
        info    = {}

        while not done:
            action = agent.select_action(obs, explore=stochastic_demo)
            obs, r, done, info = env.step(action)
            total_r += r
            steps   += 1
            # Small sleep so the GUI is visible at human speed
            time.sleep(1.0 / (SIM_HZ / SUBSTEPS * 2))

        status = ("SUCCESS" if info.get("success")
                  else "COLLISION" if info.get("collision")
                  else "TIMEOUT")
        print(f"  Ep {ep}/{n_episodes}  {status:<10}  "
              f"Reward: {total_r:>8.1f}  Steps: {steps}")
        episode_data.append((total_r, status))

    env.close()

    # Summary
    successes = sum(1 for _, s in episode_data if s == "SUCCESS")
    print(f"\n[Simulation] Done. Success: {successes}/{n_episodes}")
