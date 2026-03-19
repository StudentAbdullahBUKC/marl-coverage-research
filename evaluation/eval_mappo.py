import os
import sys
import time
import supersuit as ss
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecMonitor

# Add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from envs.mappo_wrapper import GlobalStateWrapper
from models.mappo_policy import MAPPOPolicy
from pettingzoo.mpe import simple_spread_v3


def eval_mappo():
    # 1. Recreate the environment.
    # Since render_mode is "human", PettingZoo will open and manage the window for us.
    raw_env = simple_spread_v3.parallel_env(
        N=3,
        max_cycles=100,  # Increased to give you more time to watch
        local_ratio=0.5,
        render_mode="human",  # PettingZoo handles the window
        continuous_actions=False
    )

    # Apply our custom God-View wrapper
    env = GlobalStateWrapper(raw_env)

    # Apply SuperSuit wrappers to make it SB3-compatible
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = ss.concat_vec_envs_v1(env, num_vec_envs=1, num_cpus=0, base_class="stable_baselines3")
    env = VecMonitor(env)

    # 2. Path to your trained MAPPO model
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(current_dir, "..", "training", "models", "mappo_simple_spread_seed42.zip")

    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        return

    # Load with custom surgery objects
    model = PPO.load(model_path, env=env, custom_objects={"policy_class": MAPPOPolicy})

    print("Starting MAPPO Evaluation. Watch the Pygame window...")

    for episode in range(5):
        obs = env.reset()
        episode_reward = 0
        done = [False]

        while not done[0]:
            # Predict using Decentralized Actor logic
            action, _ = model.predict(obs, deterministic=True)

            # Step the environment
            obs, rewards, done, infos = env.step(action)
            episode_reward += rewards[0]

            # NO MANUAL RENDER CALL HERE. PettingZoo does it automatically.
            time.sleep(0.05)  # Control the playback speed

        print(f"Episode {episode + 1}: Total Reward: {episode_reward:.2f}")

    env.close()


if __name__ == "__main__":
    eval_mappo()