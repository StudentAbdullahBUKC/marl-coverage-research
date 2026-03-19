import os
import sys
import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.utils import set_random_seed

# Add the project root to path so we can import envs
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from envs.simple_spread_env import make_env

from training.metrics_factory import UniversalMARLMetrics


def train_ippo(seed=42):
    # Scientific Standard: Set seed for reproducibility
    set_random_seed(seed)

    # Paths
    log_dir = "./logs/ippo/"
    model_dir = "models/"
    run_name = f"IPPO_Spread_2M_Parallel_Seed{seed}"

    # Create the fast environment (8 parallel envs)
    # n_envs=8 is a good standard for PPO data collection
    env = make_env(n_agents=3, max_cycles=25, n_envs=8)

    # The "Smart" Brain Architecture
    # [128, 128] gives agents enough neurons to process complex strategies
    policy_kwargs = dict(
        activation_fn=th.nn.ReLU,
        net_arch=dict(pi=[128, 128], vf=[128, 128])
    )

    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=2048,  # Larger buffer for stable updates
        batch_size=256,  # Mini-batch size
        n_epochs=10,  # Optimization epochs per update
        gamma=0.99,  # Discount factor (Long-term planning)
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,  # <--- CRITICAL: Forces exploration to break the -25 plateau
        policy_kwargs=policy_kwargs,
        verbose=1,
        tensorboard_log=log_dir,
        #seed=seed,
        device="auto"  # Automatically picks GPU if available
    )

    print(f"Training started: {run_name}")
    print("---------------------------------------")

    # The Grind: 2 Million Steps
    # With parallel CPUs, this runs much faster than 300k did on 1 CPU.

    # Start learning
    callback = UniversalMARLMetrics()

    model.learn(
        total_timesteps=2_000_000,
        callback=callback,
        tb_log_name=run_name
    )

    # Save
    os.makedirs(model_dir, exist_ok=True)
    model.save(f"{model_dir}/ippo_simple_spread_final_seed{seed}")
    print("Model saved successfully.")

    env.close()


if __name__ == "__main__":
    train_ippo(seed=42)