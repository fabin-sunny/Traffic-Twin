# Notebook-style script training tabular Q-learning on ToyJunctionEnv, evaluating baselines, and plotting docs/toy_learning_curve.png.
# %%
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from toy_junction import ToyJunctionEnv

# %%
# ==============================================================================
# Tunable Hyperparameters (edit these to experiment!)
# ==============================================================================
LEARNING_RATE = 0.1      # alpha: how fast Q-values move toward new experience
DISCOUNT_FACTOR = 0.95   # gamma: how strongly future rewards matter vs. immediate reward

EPSILON_START = 1.0      # initial exploration probability (100% random actions)
EPSILON_END = 0.05       # minimum exploration probability near end of training
NUM_EPISODES = 5000      # total training episodes
EVAL_EPISODES = 100      # number of unseen evaluation seeds

ARRIVAL_PROBS = (0.55, 0.15)          # first-half (road A, road B) arrival probabilities
SHIFT_HALFWAY = True                  # flip busy road halfway through each episode
SHIFTED_ARRIVAL_PROBS = (0.15, 0.55)  # second-half (road A, road B) arrival probabilities
TRAIN_SEED_OFFSET = 0
EVAL_SEED_OFFSET = 10_000
FIXED_TIMER_MIN_N = 2
FIXED_TIMER_MAX_N = 100


# %%
# Creates a configured ToyJunctionEnv instance using the top-level scenario parameters.
# Ensures training and baseline evaluations test on the exact same traffic dynamics.
def make_env() -> ToyJunctionEnv:
    return ToyJunctionEnv(
        arrival_probs=ARRIVAL_PROBS,
        shift_halfway=SHIFT_HALFWAY,
        shifted_arrival_probs=SHIFTED_ARRIVAL_PROBS,
    )


# Selects an action using epsilon-greedy exploration over the tabular Q-table.
# Breaks ties randomly or picks the highest-Q action so the agent keeps discovering better timing.
def choose_action(
    q_table: np.ndarray,
    state: np.ndarray,
    epsilon: float,
    rng: np.random.Generator,
) -> int:
    if rng.random() < epsilon:
        return int(rng.integers(0, 2))
    qa, qb, green = int(state[0]), int(state[1]), int(state[2])
    q_vals = q_table[qa, qb, green]
    if q_vals[0] == q_vals[1]:
        return int(rng.integers(0, 2))
    return int(np.argmax(q_vals))


# %%
# ==============================================================================
# Tabular Q-Learning Training Loop
# ==============================================================================
# Trains a NumPy Q-table on ToyJunctionEnv with decaying epsilon-greedy exploration.
# Tracks per-episode average reward (mean reward per tick) to monitor learning convergence.
def train_q_learning() -> tuple[np.ndarray, list[float], list[float]]:
    env = make_env()
    # Q-table shape: (queue_a in 0..10, queue_b in 0..10, green_road in 0..1, action in 0..1).
    q_table = np.zeros((11, 11, 2, 2), dtype=np.float64)
    action_rng = np.random.default_rng(seed=42)

    episode_returns: list[float] = []
    episode_avg_rewards: list[float] = []

    decay_episodes = max(1, int(0.85 * NUM_EPISODES))

    for episode in range(NUM_EPISODES):
        # Linearly decay epsilon from 1.0 down to 0.05 over the first 85% of episodes.
        progress = min(1.0, episode / decay_episodes)
        epsilon = EPSILON_START - (EPSILON_START - EPSILON_END) * progress

        state, _ = env.reset(seed=TRAIN_SEED_OFFSET + episode)
        total_reward = 0.0
        steps = 0
        done = False

        while not done:
            action = choose_action(q_table, state, epsilon, action_rng)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # Unpack current state indices (queue A, queue B, active green road).
            qa, qb, green = int(state[0]), int(state[1]), int(state[2])
            # Unpack next state indices reached after taking `action`.
            n_qa, n_qb, n_green = int(next_state[0]), int(next_state[1]), int(next_state[2])

            # Estimate the best achievable future value from `next_state` (0 if episode ended).
            best_next_q = 0.0 if done else float(np.max(q_table[n_qa, n_qb, n_green]))
            # Form the Bellman target: immediate reward plus discounted best future Q-value.
            td_target = reward + DISCOUNT_FACTOR * best_next_q
            # Measure the prediction error (TD error) between the Bellman target and current estimate.
            td_error = td_target - q_table[qa, qb, green, action]
            # Nudge the stored Q-value a fraction `LEARNING_RATE` (alpha) toward the Bellman target.
            q_table[qa, qb, green, action] += LEARNING_RATE * td_error

            state = next_state
            total_reward += reward
            steps += 1

        episode_returns.append(total_reward)
        episode_avg_rewards.append(total_reward / max(1, steps))

    return q_table, episode_returns, episode_avg_rewards


# %%
# ==============================================================================
# Shared Evaluation Helper & Baseline Policies
# ==============================================================================
# Evaluates any stateless or stateful step policy across `num_episodes` unseen seeds.
# Reusing one evaluation loop guarantees all policies are scored on identical traffic arrivals.
def evaluate_policy(
    make_policy_fn: Callable[[], Callable[[np.ndarray, int], int]],
    num_episodes: int = EVAL_EPISODES,
) -> tuple[np.ndarray, np.ndarray]:
    env = make_env()
    returns = []
    avg_rewards = []

    for i in range(num_episodes):
        state, _ = env.reset(seed=EVAL_SEED_OFFSET + i)
        policy_fn = make_policy_fn()
        total_reward = 0.0
        steps = 0
        done = False
        while not done:
            action = policy_fn(state, steps)
            state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            steps += 1
            done = terminated or truncated
        returns.append(total_reward)
        avg_rewards.append(total_reward / max(1, steps))

    return np.array(returns), np.array(avg_rewards)


# Evaluates the trained greedy Q-table (epsilon = 0) across 100 unseen episode seeds.
# Returns arrays of total episode returns and per-tick average rewards for mean/std reporting.
def evaluate_q_policy(
    q_table: np.ndarray, num_episodes: int = EVAL_EPISODES
) -> tuple[np.ndarray, np.ndarray]:
    def make_greedy() -> Callable[[np.ndarray, int], int]:
        def act(state: np.ndarray, _step: int) -> int:
            qa, qb, green = int(state[0]), int(state[1]), int(state[2])
            return int(np.argmax(q_table[qa, qb, green]))

        return act

    return evaluate_policy(make_greedy, num_episodes)


# Evaluates a fixed-timer baseline that switches every `switch_every` ticks across unseen seeds.
# Measures how well a rigid schedule copes compared to adaptive policies.
def evaluate_fixed_timer(
    switch_every: int, num_episodes: int = EVAL_EPISODES
) -> tuple[np.ndarray, np.ndarray]:
    def make_timer() -> Callable[[np.ndarray, int], int]:
        ticks_since_switch = 0

        def act(_state: np.ndarray, _step: int) -> int:
            nonlocal ticks_since_switch
            if ticks_since_switch >= switch_every:
                ticks_since_switch = 0
                return 1
            ticks_since_switch += 1
            return 0

        return act

    return evaluate_policy(make_timer, num_episodes)


# Sweeps fixed-timer intervals from `min_n` to `max_n` (default 2..100) and flags edge optima.
# Checking a wide range prevents mistaking a range-boundary N for a true optimum.
def find_best_fixed_timer(
    min_n: int = FIXED_TIMER_MIN_N,
    max_n: int = FIXED_TIMER_MAX_N,
    num_episodes: int = EVAL_EPISODES,
    verbose: bool = False,
) -> tuple[int, np.ndarray, np.ndarray, bool]:
    best_n = min_n
    best_returns = np.array([])
    best_avg = np.array([])
    best_mean = -float("inf")

    for n in range(min_n, max_n + 1):
        returns, avg_rewards = evaluate_fixed_timer(n, num_episodes)
        mean_ret = float(np.mean(returns))
        if verbose and (n <= 10 or n % 10 == 0 or n == max_n):
            print(
                f"  N={n:3d} ticks -> mean return: {mean_ret:7.2f} ± {float(np.std(returns)):5.2f} "
                f"(per-tick: {float(np.mean(avg_rewards)):6.3f})"
            )
        if mean_ret > best_mean:
            best_mean = mean_ret
            best_n = n
            best_returns = returns
            best_avg = avg_rewards

    at_edge = best_n == min_n or best_n == max_n
    return best_n, best_returns, best_avg, at_edge


# Evaluates a seeded uniformly random baseline (50% keep, 50% switch each tick).
# Provides a lower-bound sanity check showing that excessive dead-time switching hurts queues.
def evaluate_random_policy(
    num_episodes: int = EVAL_EPISODES, seed: int = 777
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)

    def make_random() -> Callable[[np.ndarray, int], int]:
        def act(_state: np.ndarray, _step: int) -> int:
            return int(rng.integers(0, 2))

        return act

    return evaluate_policy(make_random, num_episodes)


# Evaluates an always-switch baseline that flips the signal every single tick.
# Demonstrates the worst-case effect of incurring dead time on every step so zero cars depart.
def evaluate_always_switch_policy(
    num_episodes: int = EVAL_EPISODES,
) -> tuple[np.ndarray, np.ndarray]:
    def make_always_switch() -> Callable[[np.ndarray, int], int]:
        def act(_state: np.ndarray, _step: int) -> int:
            return 1

        return act

    return evaluate_policy(make_always_switch, num_episodes)


# Evaluates a queue-difference heuristic that switches when `other_queue - current_queue >= k`.
# Offers a strong, interpretable hand-crafted adaptive baseline to compare against RL agents.
def evaluate_queue_diff_heuristic(
    k: int, num_episodes: int = EVAL_EPISODES
) -> tuple[np.ndarray, np.ndarray]:
    def make_heuristic() -> Callable[[np.ndarray, int], int]:
        def act(state: np.ndarray, _step: int) -> int:
            qa, qb, green = int(state[0]), int(state[1]), int(state[2])
            current_q = qa if green == 0 else qb
            other_q = qb if green == 0 else qa
            return 1 if (other_q - current_q) >= k else 0

        return act

    return evaluate_policy(make_heuristic, num_episodes)


# Sweeps queue-difference thresholds k = 1..5 on the unseen evaluation seeds and returns the best.
# Lets us see how closely a simple threshold rule approaches learned RL policies.
def find_best_queue_diff_heuristic(
    min_k: int = 1,
    max_k: int = 5,
    num_episodes: int = EVAL_EPISODES,
    verbose: bool = False,
) -> tuple[int, np.ndarray, np.ndarray]:
    best_k = min_k
    best_returns = np.array([])
    best_avg = np.array([])
    best_mean = -float("inf")

    for k in range(min_k, max_k + 1):
        returns, avg_rewards = evaluate_queue_diff_heuristic(k, num_episodes)
        mean_ret = float(np.mean(returns))
        if verbose:
            print(
                f"  Heuristic k={k} -> mean return: {mean_ret:7.2f} ± {float(np.std(returns)):5.2f} "
                f"(per-tick: {float(np.mean(avg_rewards)):6.3f})"
            )
        if mean_ret > best_mean:
            best_mean = mean_ret
            best_k = k
            best_returns = returns
            best_avg = avg_rewards

    return best_k, best_returns, best_avg


# %%
# ==============================================================================
# Run Training, Sweep Baselines, Plot Learning Curve & Print Results
# ==============================================================================
# Coordinates training, baseline sweeps (fixed timer N=2..100, random, always-switch, heuristic k=1..5),
# unseen-seed evaluation, and saving the tabular learning curve plot.
def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    plot_path = repo_root / "docs" / "toy_learning_curve.png"
    plot_path.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"Training tabular Q-learning for {NUM_EPISODES} episodes "
        f"(alpha={LEARNING_RATE}, gamma={DISCOUNT_FACTOR}, "
        f"eps={EPSILON_START}->{EPSILON_END})..."
    )
    q_table, _, episode_avg_rewards = train_q_learning()

    # Plot per-episode average reward and its 100-episode moving average.
    fig, ax = plt.subplots(figsize=(9, 4.8))
    episodes = np.arange(1, len(episode_avg_rewards) + 1)
    avg_series = np.array(episode_avg_rewards)
    ax.plot(
        episodes,
        avg_series,
        color="#93c5fd",
        alpha=0.45,
        linewidth=0.8,
        label="Per-episode mean reward",
    )

    window = 100
    if len(avg_series) >= window:
        rolling = np.convolve(avg_series, np.ones(window) / window, mode="valid")
        ax.plot(
            episodes[window - 1 :],
            rolling,
            color="#1d4ed8",
            linewidth=2.0,
            label=f"{window}-episode moving average",
        )

    ax.set_xlabel("Episode")
    ax.set_ylabel("Average Reward per Tick (-total queue)")
    ax.set_title("Tabular Q-Learning on ToyJunctionEnv")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right")
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved learning curve to {plot_path}")

    print(f"\nFixed-timer baseline sweep (N={FIXED_TIMER_MIN_N}..{FIXED_TIMER_MAX_N}, {EVAL_EPISODES} unseen seeds):")
    best_n, best_fixed_returns, best_fixed_avg, at_edge = find_best_fixed_timer(
        FIXED_TIMER_MIN_N, FIXED_TIMER_MAX_N, EVAL_EPISODES, verbose=True
    )
    if at_edge:
        print(f"  [FLAG] Best N={best_n} is at the edge of [{FIXED_TIMER_MIN_N}, {FIXED_TIMER_MAX_N}]!")

    print(f"\nQueue-difference heuristic sweep (k=1..5, {EVAL_EPISODES} unseen seeds):")
    best_k, best_heur_returns, best_heur_avg = find_best_queue_diff_heuristic(
        1, 5, EVAL_EPISODES, verbose=True
    )

    rand_returns, rand_avg = evaluate_random_policy(EVAL_EPISODES)
    always_returns, always_avg = evaluate_always_switch_policy(EVAL_EPISODES)
    q_returns, q_avg = evaluate_q_policy(q_table, EVAL_EPISODES)

    print(f"\n=== Evaluation over {EVAL_EPISODES} Unseen Seeds ===")
    for name, rets, avgs in [
        ("Always-Switch", always_returns, always_avg),
        ("Random Policy", rand_returns, rand_avg),
        (f"Best Fixed-Timer (N={best_n})", best_fixed_returns, best_fixed_avg),
        (f"Heuristic (k={best_k})", best_heur_returns, best_heur_avg),
        (f"Tabular Q ({NUM_EPISODES} ep)", q_returns, q_avg),
    ]:
        print(
            f"{name:<24}: episode return = {np.mean(rets):8.2f} ± {np.std(rets):6.2f} | "
            f"per-tick = {np.mean(avgs):6.3f} ± {np.std(avgs):5.3f}"
        )


if __name__ == "__main__":
    main()
