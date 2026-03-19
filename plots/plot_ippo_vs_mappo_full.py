import os
import matplotlib.pyplot as plt
import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# --- Bulletproof Paths ---
current_dir = os.path.dirname(os.path.abspath(__file__))
ippo_log_dir = os.path.join(current_dir, "..", "training", "logs", "ippo")
mappo_log_dir = os.path.join(current_dir, "..", "training", "logs", "mappo")
output_path = os.path.join(current_dir, "ippo_vs_mappo_full_obs.png")


def extract_data(log_dir, filter_str):
    # Find the specific folder
    subdirs = [os.path.join(log_dir, d) for d in os.listdir(log_dir)
               if os.path.isdir(os.path.join(log_dir, d)) and filter_str in d]

    if not subdirs:
        print(f"Warning: No logs found in {log_dir} for {filter_str}")
        return [], []

    latest_subdir = max(subdirs, key=os.path.getmtime)
    event_file = [f for f in os.listdir(latest_subdir) if "events.out.tfevents" in f][0]
    ea = EventAccumulator(os.path.join(latest_subdir, event_file))
    ea.Reload()

    steps, values = [], []
    if 'rollout/ep_rew_mean' in ea.Tags()['scalars']:
        for event in ea.Scalars('rollout/ep_rew_mean'):
            steps.append(event.step)
            values.append(event.value)
    return steps, values


def plot_battle():
    # Load Seed 42 for both (fair comparison)
    steps_ippo, rewards_ippo = extract_data(ippo_log_dir, "Parallel_Seed42")
    steps_mappo, rewards_mappo = extract_data(mappo_log_dir, "Seed42")

    plt.figure(figsize=(10, 6))
    window = 15  # Smoothing

    if rewards_ippo:
        ippo_smooth = pd.Series(rewards_ippo).rolling(window=window).mean()
        plt.plot(steps_ippo, ippo_smooth, label="IPPO (Decentralized)", color="blue", linewidth=2.5)

    if rewards_mappo:
        mappo_smooth = pd.Series(rewards_mappo).rolling(window=window).mean()
        plt.plot(steps_mappo, mappo_smooth, label="MAPPO (Centralized Critic)", color="orange", linewidth=2.5)

    plt.xlabel("Total Timesteps")
    plt.ylabel("Mean Episode Reward")
    plt.title("Experimental Results: IPPO vs MAPPO (Full Observability)")
    plt.grid(True, alpha=0.3, linestyle="--")
    plt.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    print(f"Comparison graph saved: {output_path}")
    plt.show()


if __name__ == "__main__":
    plot_battle()