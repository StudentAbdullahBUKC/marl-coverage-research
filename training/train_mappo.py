import os
from stable_baselines3 import PPO
from envs.simple_spread_env import make_env
from envs.mappo_wrapper import GlobalStateWrapper
from training.metrics_factory import UniversalMARLMetrics


def train_mappo(seed=42):
    print(f"\n>>> Initializing MAPPO God-View Environment (Seed: {seed}) <<<")

    # 1. Strict Factory Call
    # This guarantees the RecordMetricsWrapper AND the GlobalStateWrapper are applied
    env = make_env(
        n_agents=3,
        max_cycles=25,
        n_envs=8,
        wrapper_class=GlobalStateWrapper
    )

    # 2. Define the Model
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        tensorboard_log="./logs/mappo/"
    )

    # 3. Instantiate the "RAM Stick" Logger
    metrics_callback = UniversalMARLMetrics()

    print(f"Training started: MAPPO_Spread_2M_Seed{seed}")

    # 4. THE CRITICAL CONNECTION
    # If callback is not passed here, all our work is useless.
    model.learn(
        total_timesteps=2000000,
        callback=metrics_callback,  # <-- THIS IS WHAT YOU WERE MISSING
        tb_log_name=f"MAPPO_Run_Seed{seed}"
    )

    # 5. Save the model
    os.makedirs("./models", exist_ok=True)
    model.save(f"./models/mappo_spread_seed{seed}")
    print("Model saved successfully.")


if __name__ == "__main__":
    # Test a single seed to verify the pipeline
    train_mappo(seed=42)