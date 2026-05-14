import argparse
import os
import sys

# Make sure imports resolve correctly when run from project root
sys.path.insert(0, os.path.dirname(__file__))

from environment import STATE_DIM, ACTION_DIM

from agents.dqn_agent       import DQNAgent,        DQNConfig
from agents.qlearning_agent import QLearningAgent,  QLConfig
from agents.ppo_agent       import PPOAgent,         PPOConfig

from train      import Trainer, plot_comparison
from evaluate   import evaluate_agent, compare_agents
from simulation import run_simulation


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------
def make_agent(name: str):
    name = name.lower()
    if name == "dqn":
        return DQNAgent(STATE_DIM, ACTION_DIM),  DQNConfig,  "dqn"
    elif name in ("qlearn", "qlearning", "ql"):
        return QLearningAgent(ACTION_DIM),        QLConfig,   "qlearn"
    elif name == "ppo":
        return PPOAgent(STATE_DIM, ACTION_DIM),   PPOConfig,  "ppo"
    else:
        raise ValueError(f"Unknown agent '{name}'. "
                         "Choose from: dqn, qlearn, ppo, all")


def get_model_path(agent_name: str) -> str:
    paths = {
        "dqn":    DQNConfig.MODEL_PATH,
        "qlearn": QLConfig.MODEL_PATH,
        "ppo":    PPOConfig.MODEL_PATH,
    }
    return paths[agent_name]


def get_env_kwargs(agent_name: str, mode: str) -> dict:
    
    if agent_name == "qlearn":
        return {
            "num_obstacles":        0,       # tabular agent: start obstacle-free
            "goal_radius":          1.2,
            "goal_min_dist":        1.6,
            "front_goal_only":      False,   # FIX: was True — inconsistent with random heading
            "fixed_goal":           None,
            "random_start_heading": True,
            "max_steps":            420,
            "linear_vel":           1.6,
            "angular_vel":          1.4,
        }
    if agent_name == "ppo":
        return {
            "num_obstacles":        4,       # FIX: was 6 — fewer obstacles while learning goal-seeking
            "goal_radius":          1.25,
            "goal_min_dist":        1.6,
            "front_goal_only":      False,   # FIX: was True — inconsistent with random heading
            "fixed_goal":           None,
            "random_start_heading": True,
            "max_steps":            420,
            "linear_vel":           1.7,
            "angular_vel":          1.5,
        }
    return {}


# ---------------------------------------------------------------------------
# Mode handlers
# ---------------------------------------------------------------------------
def do_train(agent_name: str):
    os.makedirs("outputs", exist_ok=True)
    agent, cfg, name = make_agent(agent_name)
    trainer = Trainer(agent, name, env_kwargs=get_env_kwargs(name, "train"))
    trainer.run()


def do_eval(agent_name: str):
    agent, cfg, name = make_agent(agent_name)
    model_path = get_model_path(name)
    best = model_path.replace(".pth", "_best.pth").replace(
        ".pkl", "_best.pkl")

    if name in ("dqn", "qlearn", "ppo") and agent.load(best):
        pass
    elif not agent.load(model_path):
        agent.load(best)
    evaluate_agent(agent, name, n_episodes=30,
                   env_kwargs=get_env_kwargs(name, "eval"))


def do_demo(agent_name: str):
    agent, cfg, name = make_agent(agent_name)
    model_path = get_model_path(name)
    if name == "qlearn":
        model_path = model_path.replace(".pkl", "_best.pkl")
    elif name == "ppo":
        model_path = model_path.replace(".pth", "_best.pth")
    run_simulation(agent, name, model_path, n_episodes=5,
                   env_kwargs=get_env_kwargs(name, "eval"),
                   stochastic_demo=False)


def do_compare():
    """Evaluate all three agents and print comparison table + plot."""
    all_metrics = []
    for name in ["dqn", "qlearn", "ppo"]:
        agent, cfg, aname = make_agent(name)
        path = get_model_path(aname)
        best = path.replace(".pth", "_best.pth").replace(".pkl", "_best.pkl")
        if aname in ("dqn", "qlearn", "ppo") and agent.load(best):
            pass
        elif not agent.load(path):
            agent.load(best)
        m = evaluate_agent(agent, aname, n_episodes=20,
                           env_kwargs=get_env_kwargs(aname, "eval"))
        all_metrics.append(m)

    compare_agents(all_metrics)
    plot_comparison()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Autonomous Robot Navigation — RL Project",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--agent",
        choices=["dqn", "qlearn", "ppo", "all"],
        required=True,
        help=(
            "dqn    — Deep Q-Network\n"
            "qlearn — Tabular Q-Learning\n"
            "ppo    — Proximal Policy Optimisation\n"
            "all    — run all three sequentially (train/compare)"
        ),
    )
    parser.add_argument(
        "--mode",
        choices=["train", "eval", "demo", "compare"],
        required=True,
        help=(
            "train   — run training loop\n"
            "eval    — evaluate saved model (no GUI)\n"
            "demo    — visual PyBullet demo\n"
            "compare — evaluate & compare all three agents"
        ),
    )
    parser.add_argument(
        "--episodes", type=int, default=None,
        help="Override default number of training episodes.",
    )

    args = parser.parse_args()

    if args.episodes:
        DQNConfig.NUM_EPISODES = args.episodes
        QLConfig.NUM_EPISODES  = args.episodes
        PPOConfig.NUM_EPISODES = args.episodes

    if args.mode == "compare":
        do_compare()
        return

    if args.agent == "all":
        if args.mode != "train":
            print("[ERROR] --agent all only supports --mode train or compare.")
            sys.exit(1)
        for name in ["dqn", "qlearn", "ppo"]:
            do_train(name)
        plot_comparison()
        return

    if args.mode == "train":
        do_train(args.agent)
    elif args.mode == "eval":
        do_eval(args.agent)
    elif args.mode == "demo":
        do_demo(args.agent)


if __name__ == "__main__":
    main()