import os
from train_ippo import train_ippo


def run_multiple_seeds():
    # Standard research practice: test across 3-5 distinct seeds
    seeds = [42, 100, 999]

    print(f"Starting Multi-Seed Evaluation for IPPO...")
    print(f"Testing Seeds: {seeds}")
    print("=" * 40)

    for seed in seeds:
        print(f"\n>>> Launching Run for Seed: {seed} <<<")
        # Ensure your train_ippo function accepts the seed and names the log folder properly
        train_ippo(seed=seed)
        print(f">>> Finished Run for Seed: {seed} <<<\n")

    print("All seed runs complete. Ready for variance plotting.")


if __name__ == "__main__":
    run_multiple_seeds()