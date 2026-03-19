import os
from stable_baselines3 import PPO
from envs.simple_spread_env import make_env
from envs.partial_obs_wrapper import PARTIALOBSWrapper
from training.metrics_factory import UniversalMARLMetrics


def train_ippo_blind(seed=42):
    print(f"\n>>> Initializing BLIND IPPO Environment (Seed: {seed}) <<<")

    # We pass new PobsWrapper into our factory
    env = make_env(n_agents=3, max_cycles=25, n_envs=8, wrapper_class=PARTIALOBSWrapper)

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        tensorboard_log="./logs/ippo_blind/"
    )

    metrics_callback = UniversalMARLMetrics()

    print(f"Training started: IPPO_Blind_2M_Seed{seed}")

    model.learn(
        total_timesteps=2000000,
        callback=metrics_callback,
        tb_log_name=f"IPPO_Blind_Seed{seed}"
    )

    os.makedirs("./models", exist_ok=True)
    model.save(f"./models/ippo_blind_seed{seed}")
    print("Model saved successfully.")


if __name__ == "__main__":
    train_ippo_blind(seed=42)