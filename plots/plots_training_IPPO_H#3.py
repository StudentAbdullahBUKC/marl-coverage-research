import os
import matplotlib.pyplot as plt
import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# --- 1. Bulletproof Paths ---
# Get the directory where plot_training.py is located (marl-coverage/plots)
current_dir = os.path.dirname(os.path.abspath(__file__))

# Navigate to marl-coverage/training/logs/ippo
log_dir = os.path.join(current_dir, "..", "training", "logs", "ippo")

# Save the image right next to this script in the plots folder
output_path = os.path.join(current_dir, "ippo_learning_curve.png")


def extract_tensorboard_data(target_log_dir):
    # Find all subdirectories
    subdirs = [os.path.join(target_log_dir, d) for d in os.listdir(target_log_dir) if
               os.path.isdir(os.path.join(target_log_dir, d))]

    if not subdirs:
        raise FileNotFoundError(f"No log directories found in {target_log_dir}")

    # Get the most recently modified folder (your 2M run)
    latest_subdir = max(subdirs, key=os.path.getmtime)
    print(f"Found latest log directory: {latest_subdir}")

    # Find the actual TensorBoard file inside it
    events_files = [f for f in os.listdir(latest_subdir) if "events.out.tfevents" in f]
    if not events_files:
        raise FileNotFoundError(f"No tfevents file found in {latest_subdir}")

    event_path = os.path.join(latest_subdir, events_files[0])
    print(f"Extracting data from: {event_path}")

    # Load the data
    ea = EventAccumulator(event_path)
    ea.Reload()

    t_steps = []
    v_rewards = []

    # --- THE FIX IS HERE ---
    # Get the list of all available scalar tags
    available_tags = ea.Tags().get('scalars', [])

    # Pull out the Mean Reward metric
    if 'rollout/ep_rew_mean' in available_tags:
        for event in ea.Scalars('rollout/ep_rew_mean'):
            t_steps.append(event.step)
            v_rewards.append(event.value)
    else:
        print(f"Error: 'rollout/ep_rew_mean' not found. Available tags are: {available_tags}")

    return t_steps, v_rewards
def plot_learning_curve():
    steps, rewards = extract_tensorboard_data(log_dir)

    if not steps:
        print("No data to plot. Exiting.")
        return

    # Create a nice wide aspect ratio for the document
    plt.figure(figsize=(10, 6))

    # Plot the raw jagged data lightly in the background
    plt.plot(steps, rewards, label="IPPO (Raw)", color="#007ACC", alpha=0.3)

    # Calculate a moving average to show the true trend clearly
    window_size = 10
    if len(rewards) > window_size:
        smoothed_rewards = pd.Series(rewards).rolling(window=window_size).mean()
        plt.plot(steps, smoothed_rewards, label="IPPO (Smoothed)", color="#007ACC", linewidth=2)

    # Academic formatting
    plt.xlabel("Total Timesteps")
    plt.ylabel("Mean Episode Reward")
    plt.title("Cooperative Navigation (3 Agents): IPPO Learning Curve")
    plt.grid(True, alpha=0.3, linestyle="--")
    plt.legend()

    # Save the file
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)  # 300 DPI is required for most research papers
    print(f"Graph saved successfully to: {output_path}")

    # Show it on screen
    plt.show()


if __name__ == "__main__":
    plot_learning_curve()