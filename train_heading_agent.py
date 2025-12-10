"""
This script trains a basic reinforcement learning agent (using PPO from stable-baselines3)
to control the heading of a C172 aircraft in the JSBGym environment.

This version is modified to use multiprocessing for faster training
and allows continuing from a saved model checkpoint.

To train from scratch:
    python train_heading_agent.py

To continue training from a checkpoint:
    python train_heading_agent.py --load-model ./path/to/model.zip
"""

import gymnasium as gym
import jsbgym  # IMPORTANT: This import registers the JSBGym environments
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
import multiprocessing  # To get the number of CPUs
import argparse  # To handle command-line arguments
import os  # To check if file exists

def train_agent(load_path=None):
    """
    Trains and evaluates a PPO agent for the C172 Heading Control task
    using parallel environments.

    :param load_path: (str) Path to a saved model to continue training from.
                      If None, a new model is created.
    """
    print("Initializing environment...")
    
    # Environment ID structure: f"{aircraft}-{task}-{shaping}-{flightgear}-v0"
    env_id = "C172-HeadingControlTask-Shaping.STANDARD-NoFG-v0"
    
    # Get the number of available CPU cores
    num_cpu = multiprocessing.cpu_count()
    print(f"Using {num_cpu} parallel processes for training.")

    # Create the vectorized, multiprocess environment
    env = make_vec_env(env_id, n_envs=num_cpu, vec_env_cls=SubprocVecEnv)

    print(f"Environment '{env_id}' created with {num_cpu} parallel instances.")
    
    # --- Fix for model output issues: Normalize observations and rewards ---
    # We explicitly normalize observations and rewards because PPO struggles 
    # with raw values that have vastly different magnitudes (e.g. Altitude ~3000 vs Angle ~0.0)
    vec_norm_path = "./ppo_c172_heading_control_vecnormalize.pkl"
    
    if os.path.exists(vec_norm_path):
        print(f"Loading normalization stats from '{vec_norm_path}'...")
        env = VecNormalize.load(vec_norm_path, env)
        # We need to set training to True to update stats during training, 
        # normally load() sets it to correct state but good to be explicit if creating fresh
        env.training = True 
        env.norm_reward = True
    else:
        print("Creating new VecNormalize wrapper.")
        env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.)
    
    print(f"Action Space: {env.action_space}")
    print(f"Observation Space: {env.observation_space}")

    # --- This is the main change: Load model or create new ---
    
    # Path to save the model (and load from, if not specified)
    model_save_path = "./ppo_c172_heading_control"
    tensorboard_log_path = "./ppo_jsbgym_tensorboard/"

    if load_path and os.path.exists(load_path):
        print(f"\n--- Loading model from '{load_path}' and continuing training. ---")
        model = PPO.load(
            load_path, 
            env=env,
            # We reset the tensorboard log to ensure continuity
            tensorboard_log=tensorboard_log_path 
        )
        # Note: model.set_env(env) is often called, but PPO.load(env=env) handles this.
    else:
        if load_path:
            print(f"\n--- Warning: Model path '{load_path}' not found. ---")
        
        print("\n--- Creating new PPO agent. ---")
        model = PPO(
            "MlpPolicy", 
            env, 
            verbose=1,
            tensorboard_log=tensorboard_log_path
        )
    # --- End of main change ---


    # --- Training ---
    print("Starting agent training...")
    # 1,000,000 is a good starting point for a complex problem like this.
    train_timesteps = 1_000_000
    
    # We add reset_num_timesteps=False so that loading a model
    # doesn't reset the total_timesteps counter in TensorBoard.
    model.learn(
        total_timesteps=train_timesteps, 
        reset_num_timesteps=False 
    )
    print("Training complete.")

    # Save the trained model
    model.save(model_save_path)
    # Save the normalization stats
    env.save(vec_norm_path)
    print(f"Model saved to {model_save_path}.zip")
    print(f"Normalization stats saved to {vec_norm_path}")


    # --- Evaluation ---
    print("\nStarting evaluation of trained agent...")
    num_eval_episodes = 5
    
    # Don't update normalization stats during evaluation
    env.training = False
    # Optional: Don't normalize rewards during evaluation so we see 'real' returns
    # But for consistency with training metrics, we often keep it. 
    # For user clarity, let's turn OFF reward normalization to see actual physics rewards.
    env.norm_reward = False
    
    obs = env.reset()

    for i in range(num_eval_episodes):
        episode_reward = 0
        step = 0
        
        while True:
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, info = env.step(action)
            episode_reward += reward[0]
            step += 1

            if terminated[0]:
                print(f"Episode {i+1} finished.")
                print(f"  Total Reward: {episode_reward:.2f}")
                print(f"  Episode Length: {step} steps")
                break
    
    print("Evaluation finished.")
    env.close()

if __name__ == "__main__":
    # This __name__ == "__main__" check is CRITICAL for multiprocessing
    # to work correctly.

    # --- Argument Parsing ---
    parser = argparse.ArgumentParser(description="Train a PPO agent for JSBGym.")
    parser.add_argument(
        "--load-model",
        type=str,
        default=None,
        help="Path to a saved .zip model file to continue training from."
    )
    args = parser.parse_args()
    
    train_agent(load_path=args.load_model)

