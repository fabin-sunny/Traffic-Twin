# Trains tuned PPO and DQN agents for 500,000 steps with reward scaling and EvalCallback, compares all baselines on 100 unseen seeds, and plots docs/toy_sb3_curves.png and docs/toy_comparison.png.
from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

from toy_qlearning import (
    EVAL_EPISODES,
    EVAL_SEED_OFFSET,
    FIXED_TIMER_MAX_N,
    FIXED_TIMER_MIN_N,
    NUM_EPISODES as TABULAR_EPISODES,
    evaluate_always_switch_policy,
    evaluate_q_policy,
    evaluate_random_policy,
    find_best_fixed_timer,
    find_best_queue_diff_heuristic,
    make_env,
    train_q_learning,
)

SB3_TRAIN_STEPS = 500_000
REWARD_SCALE = 0.1
EVAL_FREQ_STEPS = 10_000
EVAL_CALLBACK_EPISODES = 20


class RewardScaleWrapper(gym.RewardWrapper):
    """Scales environment rewards during RL training while leaving evaluation units unchanged."""

    # Stores the scalar multiplier applied to rewards returned to the training algorithm.
    # Scaling [-20, 0] rewards by 0.1 keeps critic/Q targets smaller for cleaner neural optimization.
    def __init__(self, env: gym.Env, scale: float = REWARD_SCALE) -> None:
        super().__init__(env)
        self.scale = scale

    # Multiplies each step reward by `self.scale` during training rollouts.
    # Evaluation runs use the unwrapped ToyJunctionEnv so reported returns remain in original units.
    def reward(self, reward: float) -> float:
        return float(reward) * self.scale


# Evaluates any trained Stable-Baselines3 policy deterministically over `num_episodes` unseen seeds.
# Uses unscaled ToyJunctionEnv and unseen seeds (10_000..10_099) so scores match all other baselines.
def evaluate_sb3_policy(
    model: PPO | DQN, num_episodes: int = EVAL_EPISODES
) -> tuple[np.ndarray, np.ndarray]:
    env = make_env()
    returns = []
    avg_rewards = []

    for i in range(num_episodes):
        obs, _ = env.reset(seed=EVAL_SEED_OFFSET + i)
        total_reward = 0.0
        steps = 0
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(int(action))
            total_reward += reward
            steps += 1
            done = terminated or truncated
        returns.append(total_reward)
        avg_rewards.append(total_reward / max(1, steps))

    return np.array(returns), np.array(avg_rewards)


# Loads EvalCallback evaluations.npz files and plots DQN & PPO learning curves to docs/toy_sb3_curves.png.
# Shows mean evaluation return (original units) ± 1 std band every 10,000 training steps.
def save_sb3_learning_curves(
    dqn_eval_npz: Path,
    ppo_eval_npz: Path,
    tabular_mean: float,
    heuristic_mean: float,
    plot_path: Path,
) -> None:
    dqn_data = np.load(dqn_eval_npz)
    ppo_data = np.load(ppo_eval_npz)

    fig, ax = plt.subplots(figsize=(9.5, 5.0))

    for label, data, color in [
        ("DQN (500k steps)", dqn_data, "#16a34a"),
        ("PPO (500k steps)", ppo_data, "#ea580c"),
    ]:
        steps = data["timesteps"]
        means = np.mean(data["results"], axis=1)
        stds = np.std(data["results"], axis=1)
        ax.plot(steps, means, color=color, linewidth=2.0, label=label)
        ax.fill_between(steps, means - stds, means + stds, color=color, alpha=0.16)

    ax.axhline(
        tabular_mean,
        color="#2563eb",
        linestyle="--",
        linewidth=1.4,
        label=f"Tabular Q-Learning ({tabular_mean:.1f})",
    )
    ax.axhline(
        heuristic_mean,
        color="#7c3aed",
        linestyle=":",
        linewidth=1.6,
        label=f"Best Queue-Diff Heuristic ({heuristic_mean:.1f})",
    )

    ax.set_xlabel("Training Timesteps")
    ax.set_ylabel("Eval Episode Return (original units, ±1 std)")
    ax.set_title("DQN & PPO Learning Curves on ToyJunctionEnv (EvalCallback every 10k steps)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.8)

    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# Saves a horizontal bar chart sorted best-to-worst with ±1 std error bars to docs/toy_comparison.png.
# Sorting policies by score makes it immediately obvious which adaptive and heuristic strategies win.
def save_comparison_chart(
    sorted_results: list[tuple[str, np.ndarray, np.ndarray]], plot_path: Path
) -> None:
    labels = [name for name, _, _ in sorted_results]
    means = [float(np.mean(rets)) for _, rets, _ in sorted_results]
    stds = [float(np.std(rets)) for _, rets, _ in sorted_results]

    fig, ax = plt.subplots(figsize=(10.2, 5.6))
    palette = ["#2563eb", "#7c3aed", "#16a34a", "#ea580c", "#64748b", "#94a3b8", "#cbd5e1"]
    y_pos = np.arange(len(labels))

    bars = ax.barh(
        y_pos,
        means,
        xerr=stds,
        capsize=4,
        color=palette[: len(labels)],
        edgecolor="#0f172a",
        linewidth=0.9,
        error_kw={"ecolor": "#0f172a", "elinewidth": 1.2},
    )

    for bar, mean_val, std_val in zip(bars, means, stds):
        x_text = mean_val - std_val - 45.0
        ax.text(
            x_text,
            bar.get_y() + bar.get_height() / 2.0,
            f"{mean_val:.1f} ± {std_val:.1f}",
            ha="right",
            va="center",
            fontsize=8.8,
            fontweight="bold",
        )

    ax.axvline(0.0, color="#0f172a", linewidth=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.invert_yaxis()  # Best-performing policy at the top.
    ax.set_xlabel("Mean Episode Return over 100 Unseen Seeds (closer to 0 is better)")
    ax.set_title("ToyJunctionEnv Policy Comparison (Sorted Best to Worst)")
    min_bound = min(m - s for m, s in zip(means, stds))
    ax.set_xlim(min_bound - 650.0, 120.0)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)

    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# Trains 500k-step PPO and DQN with reward scaling + EvalCallback, evaluates all 7 policies, and plots.
# Reports episode counts trained on and flags if the fixed-timer sweep hits its search-range boundary.
def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    tb_dir = repo_root / "training" / "tb_logs"
    eval_dir = repo_root / "training" / "eval_logs"
    curves_path = repo_root / "docs" / "toy_sb3_curves.png"
    comparison_path = repo_root / "docs" / "toy_comparison.png"

    tb_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "ppo").mkdir(parents=True, exist_ok=True)
    (eval_dir / "dqn").mkdir(parents=True, exist_ok=True)
    curves_path.parent.mkdir(parents=True, exist_ok=True)

    # Step 1: Train PPO (500k steps, n_steps=256, batch_size=64, ent_coef=0.01) with 0.1x reward scaling.
    print(f"Step 1/4: Training PPO for {SB3_TRAIN_STEPS:,} timesteps...")
    ppo_train_env = Monitor(RewardScaleWrapper(make_env(), scale=REWARD_SCALE))
    ppo_train_env.reset(seed=100)
    ppo_eval_env = Monitor(make_env())
    ppo_eval_env.reset(seed=101)
    ppo_callback = EvalCallback(
        ppo_eval_env,
        eval_freq=EVAL_FREQ_STEPS,
        n_eval_episodes=EVAL_CALLBACK_EPISODES,
        deterministic=True,
        log_path=str(eval_dir / "ppo"),
        best_model_save_path=None,
        verbose=0,
    )
    ppo_model = PPO(
        "MlpPolicy",
        ppo_train_env,
        n_steps=256,
        batch_size=64,
        ent_coef=0.01,
        verbose=0,
        tensorboard_log=str(tb_dir),
        seed=42,
    )
    ppo_model.learn(
        total_timesteps=SB3_TRAIN_STEPS,
        callback=ppo_callback,
        tb_log_name="PPO_500k",
    )
    ppo_episodes = len(ppo_train_env.get_episode_rewards())

    # Step 2: Train DQN (500k steps, tuned buffer/target/exploration) with 0.1x reward scaling.
    print(f"Step 2/4: Training DQN for {SB3_TRAIN_STEPS:,} timesteps...")
    dqn_train_env = Monitor(RewardScaleWrapper(make_env(), scale=REWARD_SCALE))
    dqn_train_env.reset(seed=200)
    dqn_eval_env = Monitor(make_env())
    dqn_eval_env.reset(seed=201)
    dqn_callback = EvalCallback(
        dqn_eval_env,
        eval_freq=EVAL_FREQ_STEPS,
        n_eval_episodes=EVAL_CALLBACK_EPISODES,
        deterministic=True,
        log_path=str(eval_dir / "dqn"),
        best_model_save_path=None,
        verbose=0,
    )
    dqn_model = DQN(
        "MlpPolicy",
        dqn_train_env,
        learning_rate=1e-3,
        buffer_size=50_000,
        learning_starts=1_000,
        train_freq=4,
        target_update_interval=250,
        exploration_fraction=0.3,
        verbose=0,
        tensorboard_log=str(tb_dir),
        seed=42,
    )
    dqn_model.learn(
        total_timesteps=SB3_TRAIN_STEPS,
        callback=dqn_callback,
        tb_log_name="DQN_500k",
    )
    dqn_episodes = len(dqn_train_env.get_episode_rewards())

    # Step 3: Train Tabular Q-Learning and evaluate all baseline policies on the 100 unseen seeds.
    print("Step 3/4: Evaluating Tabular Q-Learning, Fixed-Timer (N=2..100), Heuristic (k=1..5), Random, Always-Switch...")
    q_table, _, _ = train_q_learning()
    tabular_steps = TABULAR_EPISODES * 200
    q_returns, q_avg = evaluate_q_policy(q_table, EVAL_EPISODES)

    best_n, fixed_returns, fixed_avg, fixed_at_edge = find_best_fixed_timer(
        FIXED_TIMER_MIN_N, FIXED_TIMER_MAX_N, EVAL_EPISODES, verbose=False
    )
    best_k, heur_returns, heur_avg = find_best_queue_diff_heuristic(
        1, 5, EVAL_EPISODES, verbose=False
    )
    rand_returns, rand_avg = evaluate_random_policy(EVAL_EPISODES)
    always_returns, always_avg = evaluate_always_switch_policy(EVAL_EPISODES)

    # Step 4: Evaluate DQN and PPO deterministically on the same 100 unseen seeds, sort, print, and plot.
    print(f"Step 4/4: Evaluating DQN and PPO on {EVAL_EPISODES} unseen seeds...")
    dqn_returns, dqn_avg = evaluate_sb3_policy(dqn_model, EVAL_EPISODES)
    ppo_returns, ppo_avg = evaluate_sb3_policy(ppo_model, EVAL_EPISODES)

    print("\n=== Training Experience ===")
    print(f"  Tabular Q-Learning: {TABULAR_EPISODES:,} episodes ({tabular_steps:,} steps)")
    print(f"  DQN (SB3):          {dqn_episodes:,} episodes ({SB3_TRAIN_STEPS:,} steps)")
    print(f"  PPO (SB3):          {ppo_episodes:,} episodes ({SB3_TRAIN_STEPS:,} steps)")

    if fixed_at_edge:
        print(
            f"\n[FLAG] Best Fixed-Timer N={best_n} is at the edge of "
            f"[{FIXED_TIMER_MIN_N}, {FIXED_TIMER_MAX_N}]!"
        )
    else:
        print(
            f"\nBest Fixed-Timer: N={best_n} ticks (interior of [{FIXED_TIMER_MIN_N}, {FIXED_TIMER_MAX_N}])"
        )
    print(f"Best Queue-Diff Heuristic: k={best_k} (swept k=1..5)")

    results = [
        ("Tabular Q-Learning", q_returns, q_avg),
        (f"Heuristic (k={best_k})", heur_returns, heur_avg),
        ("DQN (SB3, 500k)", dqn_returns, dqn_avg),
        ("PPO (SB3, 500k)", ppo_returns, ppo_avg),
        (f"Fixed-Timer (N={best_n})", fixed_returns, fixed_avg),
        ("Random Policy", rand_returns, rand_avg),
        ("Always-Switch", always_returns, always_avg),
    ]
    sorted_results = sorted(results, key=lambda item: float(np.mean(item[1])), reverse=True)

    print(f"\n=== Policy Comparison over {EVAL_EPISODES} Unseen Seeds (Sorted by Score) ===")
    header = f"{'Policy':<24} | {'Mean Return ± Std':>21} | {'Per-Tick Reward ± Std':>22}"
    print(header)
    print("-" * len(header))
    for name, rets, avgs in sorted_results:
        ret_str = f"{np.mean(rets):8.2f} ± {np.std(rets):6.2f}"
        avg_str = f"{np.mean(avgs):6.3f} ± {np.std(avgs):5.3f}"
        print(f"{name:<24} | {ret_str:>21} | {avg_str:>22}")

    save_sb3_learning_curves(
        eval_dir / "dqn" / "evaluations.npz",
        eval_dir / "ppo" / "evaluations.npz",
        float(np.mean(q_returns)),
        float(np.mean(heur_returns)),
        curves_path,
    )
    save_comparison_chart(sorted_results, comparison_path)
    print(f"\nSaved SB3 learning curves to {curves_path}")
    print(f"Saved sorted comparison chart to {comparison_path}")


if __name__ == "__main__":
    main()
