"""
This script loads a pre-trained PPO agent and runs it in the JSBGym
environment with FlightGear visualization enabled.

**BEFORE RUNNING:**
1. Make sure you have trained an agent and saved it (e.g., as 'ppo_c172_heading_control.zip').
2. Make sure you have configured your system PATH and FG_ROOT variables
   as described in the jsbgym README.md.
"""

import gymnasium as gym
import jsbgym  # Registers the envs
from stable_baselines3 import PPO
import time

def visualize_agent():
    """
    Loads and visualizes a trained agent.
    """
    
    # --- Configuration ---
    
    # 1. Use the FlightGear-enabled environment ID
    env_id = "C172-HeadingControlTask-Shaping.STANDARD-FG-v0"
    
    # 2. Specify the render mode
    # 'flightgear' opens FlightGear and the 2D plot
    render_mode = "human_fg" 
    
    # 3. Path to your saved model
    model_load_path = "./ppo_c172_heading_control.zip"
    
    num_episodes = 5
    
    # --- Load Model and Env ---
    print(f"Loading environment '{env_id}' for visualization...")
    
    # Load VecNormalize stats if they exist
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    import os

    # We need to wrap the env in a DummyVecEnv to use VecNormalize
    # and to be compatible with how the agent was trained.
    env = DummyVecEnv([lambda: gym.make(env_id, render_mode=render_mode)])
    
    vec_norm_path = "./ppo_c172_heading_control_vecnormalize.pkl"
    if os.path.exists(vec_norm_path):
        print(f"Loading normalization stats from '{vec_norm_path}'...")
        env = VecNormalize.load(vec_norm_path, env)
        env.training = False # Do not update stats during evaluation
        env.norm_reward = False # See raw rewards
    else:
        print("Warning: Normalization stats not found. Agent may perform poorly.")

    print("Loading saved model...")
    try:
        model = PPO.load(model_load_path, env=env)
    except FileNotFoundError:
        print(f"Error: Model file not found at {model_load_path}")
        print("Please train the agent first using 'train_heading_agent.py'")
        env.close()
        return
    except Exception as e:
        print(f"Error loading model. Did you change the environment?")
        print(f"Details: {e}")
        env.close()
        return

    print("Model loaded. Starting visualization...")
    
    # --- Run Visualization Loop ---
    for i in range(num_episodes):
        print(f"\nStarting evaluation episode {i+1}...")
        # Reset returns obs (and info if gymnasium, but VecEnv returns just obs)
        # SB3 VecEnv reset returns just observations
        obs = env.reset()
        
        # Call render() once at the start to launch FlightGear
        # The 'block_until_loaded' in the visualiser will pause here
        # until FlightGear is running.
        env.render()
        
        terminated = False
        truncated = False
        episode_reward = 0
        step = 0

        while True:
            # Use deterministic=True for evaluation
            action, _states = model.predict(obs, deterministic=True)
            
            # VecEnv step returns (obs, rewards, dones, infos)
            # "dones" is a boolean array (terminated or truncated)
            obs, reward, dones, info = env.step(action)
            
            # We must call render() every step to update the visuals
            env.render()
            
            # Extract scalar values from the vector environment (n_envs=1)
            episode_reward += reward[0]
            step += 1
            
            if dones[0]:
                break

            # Optional: slow down the simulation to watch it in real-time
            # time.sleep(1.0 / 60.0) # 60 Hz

        print(f"Episode {i+1} finished.")
        print(f"  Total Reward: {episode_reward:.2f}")
        print(f"  Episode Length: {step} steps")
    
    print("\nVisualization finished. Closing environment.")
    env.close()

if __name__ == "__main__":
    visualize_agent()