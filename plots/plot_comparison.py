import os
import matplotlib.pyplot as plt
import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# --- 1. Bulletproof Paths ---
current_dir = os.path.dirname(os.path.abspath(__file__))
log_dir = os.path.join(current_dir, "..", "training", "logs", "ippo")
output_path = os.path.join(current_dir, "ippo_scalability_comparison.png")


def extract_run_data(target_log_dir, run_name_filter):
    # Find the specific folder that matches our filter (e.g., "3Agents" or "Parallel")
    subdirs = [os.path.join(target_log_dir, d) for d in os.listdir(target_log_dir) if
               os.path.isdir(os.path.join(target_log_dir, d)) and run_name_filter in d]

    if not subdirs:
        print(f"Warning: No log directories found containing '{run_name_filter}'")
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


def plot_comparison():
    # Make sure these strings match parts of your actual folder names in the logs directory!
    steps_3, rewards_3 = extract_run_data(log_dir, "Parallel_Seed42")  # Your 3-agent run
    steps_5, rewards_5 = extract_run_data(log_dir, "5Agents")  # Your 5-agent run

    plt.figure(figsize=(10, 6))
    window_size = 15  # Smoother line

    # Plot 3 Agents
    if rewards_3:
        smoothed_3 = pd.Series(rewards_3).rolling(window=window_size).mean()
        plt.plot(steps_3, smoothed_3, label="IPPO (3 Agents)", color="blue", linewidth=2.5)

    # Plot 5 Agents
    if rewards_5:
        smoothed_5 = pd.Series(rewards_5).rolling(window=window_size).mean()
        plt.plot(steps_5, smoothed_5, label="IPPO (5 Agents)", color="red", linewidth=2.5, linestyle="--")

    # Academic formatting
    plt.xlabel("Total Timesteps", fontsize=12)
    plt.ylabel("Mean Episode Reward", fontsize=12)
    plt.title("IPPO Scalability: 3 Agents vs 5 Agents", fontsize=14, fontweight="bold")
    plt.grid(True, alpha=0.3, linestyle="--")
    plt.legend(fontsize=12)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    print(f"Comparison graph saved to: {output_path}")
    plt.show()


if __name__ == "__main__":
    plot_comparison()