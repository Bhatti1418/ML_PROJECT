import os
import numpy as np
from environment import RobotNavEnv, STATE_DIM, ACTION_DIM


def evaluate_agent(agent, agent_name: str, n_episodes: int = 30,
                   render: bool = False,
                   env_kwargs: dict | None = None) -> dict:

    env     = RobotNavEnv(render=render, **(env_kwargs or {}))
    results = []

    print(f"\n[Eval] {agent_name.upper()} — {n_episodes} episodes ...")

    for ep in range(1, n_episodes + 1):
        obs  = env.reset()
        done = False
        total_r = 0.0
        steps   = 0
        info    = {}

        while not done:
            action          = agent.select_action(obs, explore=False)
            obs, r, done, info = env.step(action)
            total_r += r
            steps   += 1

        results.append({
            "reward":    total_r,
            "success":   info.get("success",   False),
            "collision": info.get("collision", False),
            "timeout":   info.get("timeout",   False),
            "steps":     steps,
        })

        if ep % 10 == 0:
            print(f"  {ep}/{n_episodes} done ...")

    env.close()

    total      = len(results)
    successes  = sum(r["success"]   for r in results)
    collisions = sum(r["collision"] for r in results)
    timeouts   = sum(r["timeout"]   for r in results)
    avg_r      = float(np.mean([r["reward"] for r in results]))
    win_steps  = [r["steps"] for r in results if r["success"]]
    avg_steps  = float(np.mean(win_steps)) if win_steps else float("nan")

    metrics = {
        "agent":          agent_name,
        "episodes":       total,
        "success_rate":   successes  / total,
        "collision_rate": collisions / total,
        "timeout_rate":   timeouts   / total,
        "avg_reward":     avg_r,
        "avg_steps_win":  avg_steps,
    }

    _print_metrics(metrics)
    return metrics


def _print_metrics(m: dict):
    print("\n" + "=" * 50)
    print(f"  Evaluation Results — {m['agent'].upper()}")
    print("=" * 50)
    print(f"  Episodes       : {m['episodes']}")
    print(f"  Success Rate   : {m['success_rate']*100:.1f}%")
    print(f"  Collision Rate : {m['collision_rate']*100:.1f}%")
    print(f"  Timeout Rate   : {m['timeout_rate']*100:.1f}%")
    print(f"  Avg Reward     : {m['avg_reward']:.2f}")
    print(f"  Avg Steps(win) : {m['avg_steps_win']:.1f}")
    print("=" * 50)


def compare_agents(metrics_list: list):
    """Print a side-by-side comparison table of multiple agents."""
    print("\n" + "=" * 65)
    print(f"  {'Agent':<14} {'Success%':>9} {'Collision%':>11} "
          f"{'AvgReward':>10} {'AvgSteps':>9}")
    print("=" * 65)
    for m in metrics_list:
        print(f"  {m['agent'].upper():<14} "
              f"{m['success_rate']*100:>8.1f}%  "
              f"{m['collision_rate']*100:>9.1f}%  "
              f"{m['avg_reward']:>10.2f}  "
              f"{m['avg_steps_win']:>8.1f}")
    print("=" * 65)
