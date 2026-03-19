import os
import sys
import numpy as np
import pandas as pd
import torch
import supersuit as ss
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecMonitor
from pettingzoo.mpe import simple_spread_v3

# Add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from envs.mappo_wrapper import GlobalStateWrapper
from models.mappo_policy import MAPPOPolicy


def run_deep_eval(model_path, is_mappo=False, num_episodes=50):
    # 1. Setup Env (Standard 3-agent setup)
    raw_env = simple_spread_v3.parallel_env(N=3, max_cycles=25, render_mode=None, continuous_actions=False)

    if is_mappo:
        env = GlobalStateWrapper(raw_env)
    else:
        env = raw_env

    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = ss.concat_vec_envs_v1(env, num_vec_envs=1, num_cpus=0, base_class="stable_baselines3")
    env = VecMonitor(env)

    # 2. Load Model
    custom_objs = {"policy_class": MAPPOPolicy} if is_mappo else {}
    model = PPO.load(model_path, env=env, custom_objects=custom_objs)

    # 3. Data Accumulators
    stats = {
        "rewards": [],
        "collisions": [],
        "coverage": [],
        "action_variance": []  # Proxy for Jitter/Exploration
    }

    print(f"Logging data for {'MAPPO' if is_mappo else 'IPPO'}...")

    for _ in range(num_episodes):
        obs = env.reset()
        done = [False]
        ep_reward = 0
        ep_actions = []

        while not done[0]:
            action, _ = model.predict(obs, deterministic=True)
            ep_actions.append(action)

            obs, rewards, done, infos = env.step(action)
            ep_reward += rewards[0]

            # MPE internal metrics
            # Note: access info from the first (and only) vectorized env
            stats["collisions"].append(infos[0].get("n_collisions", 0))
            stats["coverage"].append(infos[0].get("n_occupied_landmarks", 0))

        stats["rewards"].append(ep_reward)
        stats["action_variance"].append(np.var(ep_actions))

    return {
        "Mean Reward": np.mean(stats["rewards"]),
        "Collisions/Step": np.mean(stats["collisions"]),
        "Coverage Rate": (np.mean(stats["coverage"]) / 3) * 100,  # % of 3 landmarks
        "Jitter (Action Var)": np.mean(stats["action_variance"])
    }


if __name__ == "__main__":
    # Define paths to your models
    base_path = os.path.join(os.path.dirname(__file__), "..", "training", "models")

    ippo_path = os.path.join(base_path, "ippo_simple_spread_final_seed42.zip")
    mappo_path = os.path.join(base_path, "mappo_simple_spread_seed42.zip")

    # Collect Results
    ippo_results = run_deep_eval(ippo_path, is_mappo=False)
    mappo_results = run_deep_eval(mappo_path, is_mappo=True)

    # Display Table
    df = pd.DataFrame([ippo_results, mappo_results], index=["IPPO", "MAPPO"])
    print("\n" + "=" * 50)
    print("FINAL QUANTITATIVE COMPARISON (Full Obs)")
    print("=" * 50)
    print(df.to_string())
    print("=" * 50)