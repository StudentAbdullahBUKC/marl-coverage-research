import os
import sys
import time
import pygame
from stable_baselines3 import PPO

# Add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from envs.simple_spread_env import make_env

# 1. Initialize Pygame basics
pygame.init()

# 2. Robust Model Loading
# Finds the model folder regardless of where you run the script from
current_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(current_dir, "..", "training", "models", "ippo_simple_spread_final")

print(f"Loading model from: {model_path}")
try:
    model = PPO.load(model_path)
except FileNotFoundError:
    print("Error: Model file not found. Did you finish training?")
    sys.exit(1)

# 3. Initialize Environment (Visual Mode)
print("Creating environment...")
# n_envs=1 and render_mode="human" are critical for visualization
env = make_env(n_agents=3, max_cycles=25, n_envs=1, render_mode="human")

obs = env.reset()

print("Watching agent behavior... (Press Close button on window to stop)")

# 4. The Loop
running = True
clock = pygame.time.Clock()

try:
    while running:
        # --- A. DEFENSIVE EVENT CHECK ---
        # Only check for clicks if the window actually exists!
        if pygame.display.get_init() and pygame.display.get_surface() is not None:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

        # --- B. Predict & Step ---
        action, _states = model.predict(obs, deterministic=True)
        obs, rewards, dones, info = env.step(action)

        # --- C. Robust Render ---
        # We try to render. This is what actually creates the window.
        try:
            # Reaching through the wrapper to the raw environment
            env.venv.envs[0].render()
        except AttributeError:
            # Fallback for different wrapper versions
            try:
                env.render()
            except:
                pass

        # Limit FPS to 30 so it's smooth
        clock.tick(30)

except KeyboardInterrupt:
    print("Force stopping...")

finally:
    print("Closing environment...")
    env.close()
    pygame.quit()
    print("Done.")