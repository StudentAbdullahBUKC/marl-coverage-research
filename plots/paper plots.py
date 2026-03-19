import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# --- CONFIGURATION ---
# Bulletproof absolute paths
LOG_DIRS = {
    "IPPO_42": r"C:\Users\ABS\PycharmProjects\marl-coverage\training\logs\ippo\IPPO_Spread_2M_Parallel_Seed42_1",
    "IPPO_100": r"C:\Users\ABS\PycharmProjects\marl-coverage\training\logs\ippo\IPPO_Spread_2M_Parallel_Seed100_1",
    "IPPO_999": r"C:\Users\ABS\PycharmProjects\marl-coverage\training\logs\ippo\IPPO_Spread_2M_Parallel_Seed999_1",
    "MAPPO_42": r"C:\Users\ABS\PycharmProjects\marl-coverage\training\logs\mappo\MAPPO_Run_Seed42_1",
    "IPPO_BLIND_42": r"C:\Users\ABS\PycharmProjects\marl-coverage\training\logs\ippo_blind\IPPO_Blind_Seed42_1",
    "MAPPO_BLIND_42": r"C:\Users\ABS\PycharmProjects\marl-coverage\training\logs\mappo_blind\MAPPO_Blind_Seed42_1"
}

TAGS = {
    "reward": "rollout/ep_rew_mean",
    "collisions": "env_metrics/avg_collisions_per_step",
    "obs_rate": "env_metrics/avg_observation_rate"
}

OUTPUT_DIR = r"C:\Users\ABS\PycharmProjects\marl-coverage\plots\results"
SMOOTHING_WINDOW = 20


def extract_tb_data(log_path, tag):
    """Explicitly extracts scalar data from TensorBoard event files."""
    if not os.path.exists(log_path):
        print(f"WARNING: Path not found - {log_path}")
        return None

    event_acc = EventAccumulator(log_path, size_guidance={'scalars': 0})
    event_acc.Reload()

    if tag not in event_acc.Tags()['scalars']:
        print(f"WARNING: Tag '{tag}' not found in {log_path}")
        return None

    events = event_acc.Scalars(tag)
    step_nums = [event.step for event in events]
    vals = [event.value for event in events]

    return pd.DataFrame({'step': step_nums, 'value': vals})


def plot_metric(ax, data_dict, metric_tag, title, ylabel, show_raw=True):
    """Plots a single metric on the provided matplotlib axis."""
    for label, path in data_dict.items():
        df = extract_tb_data(path, metric_tag)
        if df is not None and not df.empty:
            if show_raw:
                ax.plot(df['step'], df['value'], alpha=0.2)

            smoothed = df['value'].rolling(window=SMOOTHING_WINDOW, min_periods=1).mean()
            ax.plot(df['step'], smoothed, label=label, linewidth=2)

    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel('Total Timesteps', fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(fontsize=9)
    ax.ticklabel_format(style='sci', axis='x', scilimits=(0, 0))


def generate_stability_plot():
    print("Generating IPPO Stability Plot...")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    ippo_data = {
        "IPPO (Seed 42)": LOG_DIRS["IPPO_42"],
        "IPPO (Seed 100)": LOG_DIRS["IPPO_100"],
        "IPPO (Seed 999)": LOG_DIRS["IPPO_999"]
    }
    plot_metric(axes[0], ippo_data, TAGS["reward"], "IPPO Stability: Episode Reward", "Reward")
    plot_metric(axes[1], ippo_data, TAGS["collisions"], "IPPO Stability: Collision Avoidance", "Avg Collisions / Step")
    plot_metric(axes[2], ippo_data, TAGS["obs_rate"], "IPPO Stability: Landmark Coverage", "Observation Rate")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "ippo_seed_stability.png"), dpi=300)


def generate_full_obs_comparison_plot():
    print("Generating MAPPO vs IPPO (Full Obs) Plot...")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    compare_data = {
        "IPPO (Independent)": LOG_DIRS["IPPO_42"],
        "MAPPO (Centralized)": LOG_DIRS["MAPPO_42"]
    }
    plot_metric(axes[0], compare_data, TAGS["reward"], "Full Visibility: Episode Reward", "Reward")
    plot_metric(axes[1], compare_data, TAGS["collisions"], "Full Visibility: Collisions", "Avg Collisions / Step")
    plot_metric(axes[2], compare_data, TAGS["obs_rate"], "Full Visibility: Coverage", "Observation Rate")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "mappo_vs_ippo_full_obs.png"), dpi=300)


def generate_fog_of_war_comparison_plot():
    print("Generating Fog of War Paradox Plot...")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    blind_data = {
        "IPPO (Blind)": LOG_DIRS["IPPO_BLIND_42"],
        "MAPPO (Blind Critic)": LOG_DIRS["MAPPO_BLIND_42"]
    }
    plot_metric(axes[0], blind_data, TAGS["reward"], "Blind: Episode Reward", "Reward")
    plot_metric(axes[1], blind_data, TAGS["collisions"], "Blind: Collisions", "Avg Collisions / Step")
    plot_metric(axes[2], blind_data, TAGS["obs_rate"], "Blind: Coverage", "Observation Rate")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Blind_paradox.png"), dpi=300)


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    generate_stability_plot()
    generate_full_obs_comparison_plot()
    generate_fog_of_war_comparison_plot()  # The new money shot
    print(f"All plots generated successfully. Check: {OUTPUT_DIR}")