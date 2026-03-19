import os
import matplotlib.pyplot as plt
import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def extract_tensorboard_data(log_dir):
    # Find the most recent event file
    subdirs = [os.path.join(log_dir, d) for d in os.listdir(log_dir) if os.path.isdir(os.path.join(log_dir, d))]
    latest_subdir = max(subdirs, key=os.path.getmtime)
    event_file = [f for f in os.listdir(latest_subdir) if "events.out.tfevents" in f][0]
    event_path = os.path.join(latest_subdir, event_file)

    print(f"Loading data from: {event_path}")
    ea = EventAccumulator(event_path)
    ea.Reload()

    # Extract reward
    t_steps = []
    v_rewards = []

    if 'rollout/ep_rew_mean' in ea.Scalars().Keys():
        for event in ea.Scalars('rollout/ep_rew_mean'):
            t_steps.append(event.step)
            v_rewards.append(event.value)

    return t_steps, v_rewards


def plot_learning_curve(log_dir):
    steps, rewards = extract_tensorboard_data(log_dir)

    plt.figure(figsize=(10, 6))

    # Plot the raw data
    plt.plot(steps, rewards, label="IPPO (Mean Reward)", color="#007ACC", alpha=0.3)

    # Calculate a moving average (Smooth the jitter)
    window_size = 10
    if len(rewards) > window_size:
        smoothed_rewards = pd.Series(rewards).rolling(window=window_size).mean()
        plt.plot(steps, smoothed_rewards, label="IPPO (Smoothed)", color="#007ACC", linewidth=2)

    plt.xlabel("Total Timesteps")
    plt.ylabel("Mean Episode Reward")
    plt.title("Cooperative Navigation: IPPO Learning Curve")
    plt.grid(True, alpha=0.3)
    plt.legend()

    # Save it
    output_path = "plots/ippo_learning_curve.png"
    plt.savefig(output_path, dpi=300)
    print(f"Graph saved to {output_path}")
    plt.show()


if __name__ == "__main__":
    # Point this to your actual logs folder
    log_directory = "../training/logs/ippo/"
    plot_learning_curve(log_directory)