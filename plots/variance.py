import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# --- 1. Bulletproof Paths ---
current_dir = os.path.dirname(os.path.abspath(__file__))
log_dir = os.path.join(current_dir, "..", "training", "logs", "ippo")
output_path = os.path.join(current_dir, "ippo_seed_variance.png")


def extract_latest_run(target_log_dir, seed_filter):
    """Finds the most recent TensorBoard log for a specific seed, ensuring it is a 3-agent run."""
    # THE FIX: Added 'and "Parallel" in d' to strictly exclude the 5-agent runs
    subdirs = [os.path.join(target_log_dir, d) for d in os.listdir(target_log_dir)
               if os.path.isdir(os.path.join(target_log_dir, d))
               and "Parallel" in d
               and f"Seed{seed_filter}" in d]

    if not subdirs:
        print(f"Warning: No valid 3-agent logs found for Seed {seed_filter}")
        return [], []

    latest_subdir = max(subdirs, key=os.path.getmtime)
    events_files = [f for f in os.listdir(latest_subdir) if "events.out.tfevents" in f]
    event_path = os.path.join(latest_subdir, events_files[0])

    ea = EventAccumulator(event_path)
    ea.Reload()

    t_steps, v_rewards = [], []
    available_tags = ea.Tags().get('scalars', [])

    if 'rollout/ep_rew_mean' in available_tags:
        for event in ea.Scalars('rollout/ep_rew_mean'):
            t_steps.append(event.step)
            v_rewards.append(event.value)

    return t_steps, v_rewards
def plot_variance():
    seeds = [42, 100, 999]
    all_rewards = []
    common_steps = None

    print("Extracting data for variance plot...")
    for seed in seeds:
        steps, rewards = extract_latest_run(log_dir, seed)
        if not steps:
            continue

        # RL frameworks sometimes drop the last logging step, so we truncate to minimum length
        if common_steps is None or len(steps) < len(common_steps):
            common_steps = steps

        all_rewards.append(rewards)

    if not all_rewards:
        print("No data extracted. Exiting.")
        return

    # Truncate all reward lists to the same length so we can do numpy math on them
    min_length = len(common_steps)
    truncated_rewards = [r[:min_length] for r in all_rewards]

    # Convert to a 2D numpy array: shape = (number_of_seeds, number_of_steps)
    reward_matrix = np.array(truncated_rewards)

    # Apply smoothing to each individual run BEFORE calculating variance to avoid noisy bands
    window = 10
    smoothed_matrix = pd.DataFrame(reward_matrix.T).rolling(window=window, min_periods=1).mean().T.values

    # Calculate Mean and Standard Deviation across the seeds (axis=0)
    mean_rewards = np.mean(smoothed_matrix, axis=0)
    std_rewards = np.std(smoothed_matrix, axis=0)

    # --- Plotting ---
    plt.figure(figsize=(10, 6))

    # Plot the shaded variance region
    plt.fill_between(common_steps, mean_rewards - std_rewards, mean_rewards + std_rewards,
                     color='#007ACC', alpha=0.2, label='± 1 Std Dev')

    # Plot the mean line on top
    plt.plot(common_steps, mean_rewards, color='#007ACC', linewidth=2.5, label=f'IPPO Mean (3 Seeds)')

    # Formatting
    plt.xlabel("Total Timesteps", fontsize=12)
    plt.ylabel("Mean Episode Reward", fontsize=12)
    plt.title("IPPO Stability: 3-Agent Cooperative Navigation", fontsize=14, fontweight="bold")
    plt.grid(True, alpha=0.3, linestyle="--")
    plt.legend(loc="lower right", fontsize=12)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    print(f"\nVariance graph successfully saved to: {output_path}")
    plt.show()


if __name__ == "__main__":
    plot_variance()