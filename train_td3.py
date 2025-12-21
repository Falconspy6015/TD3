#!/usr/bin/env python3
import os
import threading
import time
import sys # Import sys for clean exit
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import rclpy
# --- TORCH IMPORTS REMOVED FROM TOP ---
from ament_index_python.packages import get_package_share_directory
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from bots.td3_rl.gazebo_env import GazeboEnv
from bots.td3_rl.replay_buffer import ReplayBuffer
pkg_bots = get_package_share_directory("bots")
# --- SUMMARYWRITER IMPORT ALSO REMOVED FROM TOP ---
# from torch.utils.tensorboard import SummaryWriter

def clean_shutdown(node):
    """Ensure clean shutdown of ROS and PyTorch runtime."""
    try:
        node.get_logger().info("Shutting down executor...")
        node.executor.shutdown()
        node.get_logger().info("Executor stopped successfully.")
    except Exception as e:
        print(f"[WARN] Executor shutdown error: {e}")

    try:
        node.get_logger().info("Destroying node...")
        node.destroy_node()
    except Exception as e:
        print(f"[WARN] Node destroy error: {e}")

    try:
        # This import is already "lazy" so it's fine
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass

    import os, sys
    node.get_logger().info("Final ROS shutdown...")
    rclpy.shutdown()
    os._exit(0)  # Hard exit prevents Python GC races


# --- DEVICE DEFINITION REMOVED FROM TOP ---
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(device)

class Actor(nn.Module):
    def __init__(self, state_dim, action_dim):
        # --- LAZY IMPORT ---
        import torch.nn as nn
        # -------------------
        super(Actor, self).__init__()

        self.layer_1 = nn.Linear(state_dim, 256)
        self.layer_2 = nn.Linear(256, 128)
        self.layer_3 = nn.Linear(128, action_dim)
        self.tanh = nn.Tanh()

    def forward(self, s):
        # --- LAZY IMPORT ---
        import torch.nn.functional as F
        # -------------------
        s = F.relu(self.layer_1(s))
        s = F.relu(self.layer_2(s))
        a = self.tanh(self.layer_3(s))
        return a


class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        # --- LAZY IMPORT ---
        import torch.nn as nn
        # -------------------
        super(Critic, self).__init__()

        # Q1 architecture
        self.l1 = nn.Linear(state_dim + action_dim, 256)
        self.l2 = nn.Linear(256, 128)
        self.l3 = nn.Linear(128, 1)

        # Q2 architecture
        self.l4 = nn.Linear(state_dim + action_dim, 256)
        self.l5 = nn.Linear(256, 128)
        self.l6 = nn.Linear(128, 1)

    def forward(self, s, a):
        # --- LAZY IMPORT ---
        import torch
        import torch.nn.functional as F
        # -------------------
        sa = torch.cat([s, a], 1)

        q1 = F.relu(self.l1(sa))
        q1 = F.relu(self.l2(q1))
        q1 = self.l3(q1)

        q2 = F.relu(self.l4(sa))
        q2 = F.relu(self.l5(q2))
        q2 = self.l6(q2)
        return q1, q2

    def Q1(self, s, a):
        import torch
        import torch.nn.functional as F
        sa = torch.cat([s, a], 1)

        q1 = F.relu(self.l1(sa))
        q1 = F.relu(self.l2(q1))
        q1 = self.l3(q1)
        return q1


# TD3 network
class TD3(object):
    def __init__(self, state_dim, action_dim, max_action):
        # --- LAZY IMPORT ---
        import torch
        # Use a no-op writer to avoid importing TensorBoard/TensorFlow
        class _NoopWriter:
            def add_scalar(self, *args, **kwargs):
                return

        # -------------------
        
        # --- DEVICE NOW DEFINED HERE ---
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"PyTorch using device: {self.device}")
        
        # Use the directory of the current script
        td3_rl_path = os.path.dirname(os.path.abspath(__file__))
        
        # Initialize the Actor network
        self.actor = Actor(state_dim, action_dim).to(self.device)
        self.actor_target = Actor(state_dim, action_dim).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters())

        # Initialize the Critic networks
        self.critic = Critic(state_dim, action_dim).to(self.device)
        self.critic_target = Critic(state_dim, action_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters())

        self.max_action = max_action
        
        # --- SUMMARY WRITER: use no-op writer to avoid TF/tensorboard imports ---
        self.writer = _NoopWriter()
        
        self.iter_count = 0

    def get_action(self, state):
        # --- LAZY IMPORT ---
        import torch
        # -------------------
        state = torch.Tensor(state.reshape(1, -1)).to(self.device)
        return self.actor(state).cpu().data.numpy().flatten()

    # training cycle
    def train(
        self,
        replay_buffer,
        iterations,
        batch_size=100,
        discount=1,
        tau=0.005,
        policy_noise=0.2,
        noise_clip=0.5,
        policy_freq=2,
    ):
        # --- LAZY IMPORT ---
        import torch
        import torch.nn.functional as F
        # -------------------
        av_Q = 0
        max_Q = -np.inf
        av_loss = 0
        for it in range(iterations):
            (
                batch_states,
                batch_actions,
                batch_rewards,
                batch_dones,
                batch_next_states,
            ) = replay_buffer.sample_batch(batch_size)
            state = torch.Tensor(batch_states).to(self.device)
            next_state = torch.Tensor(batch_next_states).to(self.device)
            action = torch.Tensor(batch_actions).to(self.device)
            reward = torch.Tensor(batch_rewards).to(self.device)
            done = torch.Tensor(batch_dones).to(self.device)

            next_action = self.actor_target(next_state)

            noise = torch.Tensor(batch_actions).data.normal_(0, policy_noise).to(self.device)
            noise = noise.clamp(-noise_clip, noise_clip)
            next_action = (next_action + noise).clamp(-self.max_action, self.max_action)

            target_Q1, target_Q2 = self.critic_target(next_state, next_action)

            target_Q = torch.min(target_Q1, target_Q2)
            av_Q += torch.mean(target_Q)
            max_Q = max(max_Q, torch.max(target_Q))
            target_Q = reward + ((1 - done) * discount * target_Q).detach()

            current_Q1, current_Q2 = self.critic(state, action)

            loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)

            self.critic_optimizer.zero_grad()
            loss.backward()
            self.critic_optimizer.step()

            if it % policy_freq == 0:
                actor_grad, _ = self.critic(state, self.actor(state))
                actor_grad = -actor_grad.mean()
                self.actor_optimizer.zero_grad()
                actor_grad.backward()
                self.actor_optimizer.step()

                for param, target_param in zip(
                    self.actor.parameters(), self.actor_target.parameters()
                ):
                    target_param.data.copy_(
                        tau * param.data + (1 - tau) * target_param.data
                    )
                for param, target_param in zip(
                    self.critic.parameters(), self.critic_target.parameters()
                ):
                    target_param.data.copy_(
                        tau * param.data + (1 - tau) * target_param.data
                    )

            av_loss += loss
        self.iter_count += 1
        
        # Write new values for tensorboard
        self.writer.add_scalar("loss", av_loss / iterations, self.iter_count)
        self.writer.add_scalar("Av. Q", av_Q / iterations, self.iter_count)
        self.writer.add_scalar("Max. Q", max_Q, self.iter_count)

    def save(self, filename, directory):
        # --- LAZY IMPORT ---
        import torch
        # -------------------
        torch.save(self.actor.state_dict(), os.path.join(directory, f"{filename}_actor.pth"))
        torch.save(self.critic.state_dict(), os.path.join(directory, f"{filename}_critic.pth"))

    def load(self, filename, directory):
        # --- LAZY IMPORT ---
        import torch
        # -------------------
        self.actor.load_state_dict(torch.load(os.path.join(directory, f"{filename}_actor.pth")))
        self.critic.load_state_dict(torch.load(os.path.join(directory, f"{filename}_critic.pth")))


class TD3Trainer(Node):
    def __init__(self):
        super().__init__('td3_trainer')
        self.declare_params()
        # The executor is now saved to self.executor for later use
        self.executor = self.initialize_environment() 
        self.train_loop()

    def declare_params(self):
        self.declare_parameter('seed', 0)
        self.declare_parameter('eval_freq', 500)
        self.declare_parameter('max_ep', 150)
        self.declare_parameter('eval_ep', 10)
        self.declare_parameter('max_timesteps', 500000)
        self.declare_parameter('expl_noise', 1.0)
        self.declare_parameter('expl_decay_steps', 500000)
        self.declare_parameter('expl_min', 0.1)
        self.declare_parameter('batch_size', 256)
        self.declare_parameter('discount', 0.99)
        self.declare_parameter('tau', 0.005)
        self.declare_parameter('policy_noise', 0.2)
        self.declare_parameter('noise_clip', 0.5)
        self.declare_parameter('policy_freq', 4)
        self.declare_parameter('buffer_size', 1000000)
        self.declare_parameter('file_name', 'TD3_Mecanum')
        self.declare_parameter('save_model', True)
        self.declare_parameter('load_model', False)
        self.declare_parameter('random_near_obstacle', True)
        self.declare_parameter('environment_dim', 20)
    
    def print_parameters(self):
        self.get_logger().info("Loaded Parameters:")
        for param in self._parameters.keys():
            self.get_logger().info(f"{param}: {self.get_parameter(param).value}")

    def initialize_environment(self):
        # --- NO TORCH HERE ---
        self.seed = self.get_parameter('seed').value
        self.eval_freq = self.get_parameter('eval_freq').value
        self.max_ep = self.get_parameter('max_ep').value
        self.eval_ep = self.get_parameter('eval_ep').value
        self.max_timesteps = self.get_parameter('max_timesteps').value
        self.expl_noise = self.get_parameter('expl_noise').value
        self.expl_decay_steps = self.get_parameter('expl_decay_steps').value
        self.expl_min = self.get_parameter('expl_min').value
        self.batch_size = self.get_parameter('batch_size').value
        self.discount = self.get_parameter('discount').value
        self.tau = self.get_parameter('tau').value
        self.policy_noise = self.get_parameter('policy_noise').value
        self.noise_clip = self.get_parameter('noise_clip').value
        self.policy_freq = self.get_parameter('policy_freq').value
        self.buffer_size = self.get_parameter('buffer_size').value
        self.file_name = self.get_parameter('file_name').value
        self.save_model = self.get_parameter('save_model').value
        self.load_model = self.get_parameter('load_model').value
        self.random_near_obstacle = self.get_parameter('random_near_obstacle').value
        self.environment_dim = self.get_parameter('environment_dim').value
        
        self.print_parameters()
        self.get_logger().info("--- DEBUG: STEP 1 (Params Printed) ---")

        # Use the directory of the current script to ensure models are saved in the workspace
        td3_rl_path = os.path.dirname(os.path.abspath(__file__))
        
        self.results_path = os.path.join(td3_rl_path, "results")
        self.models_path = os.path.join(td3_rl_path, "pytorch_models")
        os.makedirs(self.results_path, exist_ok=True)
        os.makedirs(self.models_path, exist_ok=True)

        self.get_logger().info("--- DEBUG: STEP 2 (Initializing GazeboEnv) ---")
        self.env = GazeboEnv(self.environment_dim)
        self.get_logger().info("--- DEBUG: STEP 3 (GazeboEnv Created) ---")
        
        executor = MultiThreadedExecutor()
        self.get_logger().info("--- DEBUG: STEP 4 (Executor Created) ---")
        
        executor.add_node(self.env)
        self.get_logger().info("--- DEBUG: STEP 5 (Env Node Added) ---")
        
        executor.add_node(self) 
        self.get_logger().info("--- DEBUG: STEP 6 (Trainer Node Added) ---")
        
        env_thread = threading.Thread(target=executor.spin, daemon=True)
        env_thread.start()
        self.get_logger().info("--- DEBUG: STEP 7 (Spin Thread Started) ---")
        
        time.sleep(5)
        # --- LAZY IMPORT ---
        import torch 
        # -------------------
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.get_logger().info("--- DEBUG: STEP 8 (Seeds Set Post-Sleep) ---")
        
        self.action_dim = 3 
        self.state_dim = self.environment_dim + 5 
        self.max_action = 1 

        self.get_logger().info("--- DEBUG: STEP 9 (Initializing Network) ---")
        self.network = TD3(self.state_dim, self.action_dim, self.max_action)
        self.get_logger().info("--- DEBUG: STEP 10 (Initializing Replay Buffer) ---")
        self.replay_buffer = ReplayBuffer(self.buffer_size, self.seed)
        self.get_logger().info("--- DEBUG: STEP 11 (Replay Buffer Created) ---")
        
        if self.load_model:
            try:
                self.network.load(self.file_name, self.models_path)
            except:
                self.get_logger().warn("Could not load model, initializing training with random parameters")
        
        self.get_logger().info("--- DEBUG: STEP 12 (Initialization Complete) ---")
        return executor
        
    def train_loop(self):
        evaluations = []
        success_rates = []
        collision_rates = []
        timestep, timesteps_since_eval, episode_num = 0, 0, 0
        done = True
        epoch = 1
        last_time = time.time()
        
        # Early stopping criteria
        best_eval_reward = -float('inf')
        patience_counter = 0
        patience_limit = 5  # Stop if no improvement for 5 evaluations
        
        # Curriculum Learning
        current_difficulty = 0.0
        self.env.set_difficulty(current_difficulty)
        success_threshold = 0.80 # 80% success rate to increase difficulty
        consecutive_successes = 0
        required_consecutive = 2 # Need 2 consecutive good evals to level up
        
        count_rand_actions = 0
        episode_timesteps = 0
        random_action = np.zeros(self.action_dim) 
        last_time = time.time()
        
        self.get_logger().info("\n" + "="*80)
        self.get_logger().info("TRAINING STARTED - Convergence Monitoring Enabled")
        self.get_logger().info(f"Early stopping: patience={patience_limit} evaluations")
        self.get_logger().info("="*80 + "\n")

        try:
            while timestep < self.max_timesteps:
                if timestep % 100 == 0:
                    current_time = time.time()
                    self.get_logger().info(f"{timestep} timesteps. Last 100 timesteps finished in {(current_time - last_time):.2f} seconds")
                    last_time = current_time
                
                if done:
                    if timestep != 0:
                        self.network.train(
                            self.replay_buffer,
                            episode_timesteps,
                            self.batch_size,
                            self.discount,
                            self.tau,
                            self.policy_noise,
                            self.noise_clip,
                            self.policy_freq,
                        )
                    if timesteps_since_eval >= self.eval_freq:
                        self.get_logger().info(f"Validating at timestep {timestep}")
                        timesteps_since_eval %= self.eval_freq
                        
                        avg_reward_eval, avg_col_eval, success_rate = self.evaluate(network=self.network, epoch=epoch, eval_episodes=self.eval_ep)
                        self.network.writer.add_scalar("Evaluation/Avg_Reward", avg_reward_eval, timestep)
                        self.network.writer.add_scalar("Evaluation/Collision_Rate", avg_col_eval, timestep)
                        
                        evaluations.append(avg_reward_eval)
                        success_rates.append(success_rate)
                        collision_rates.append(avg_col_eval)
                        
                        # Convergence monitoring
                        if avg_reward_eval > best_eval_reward:
                            best_eval_reward = avg_reward_eval
                            patience_counter = 0
                            self.get_logger().info(f"✓ NEW BEST REWARD: {best_eval_reward:.2f}")
                        else:
                            patience_counter += 1
                            self.get_logger().info(f"⚠ No improvement ({patience_counter}/{patience_limit})")
                            
                        # Curriculum Update
                        if success_rate >= success_threshold:
                            consecutive_successes += 1
                            self.get_logger().info(f"★ High Success Rate! ({consecutive_successes}/{required_consecutive})")
                            
                            if consecutive_successes >= required_consecutive:
                                if current_difficulty < 1.0:
                                    current_difficulty += 0.34 # 3 steps to reach ~1.0 (0.0 -> 0.34 -> 0.68 -> 1.02)
                                    current_difficulty = min(1.0, current_difficulty)
                                    self.env.set_difficulty(current_difficulty)
                                    self.get_logger().info(f"\n{'^'*40}")
                                    self.get_logger().info(f"LEVEL UP! Increasing difficulty to {current_difficulty:.2f}")
                                    self.get_logger().info(f"{'^'*40}\n")
                                    consecutive_successes = 0 # Reset counter
                                    patience_counter = 0 # Reset early stopping on level up
                                else:
                                    self.get_logger().info("Max difficulty reached.")
                        else:
                            consecutive_successes = 0
                        
                        # Print convergence summary
                        if len(evaluations) >= 3:
                            recent_avg = np.mean(evaluations[-3:])
                            reward_trend = evaluations[-1] - evaluations[-3] if len(evaluations) >= 3 else 0
                            self.get_logger().info("\n" + "="*80)
                            self.get_logger().info(f"EPOCH {epoch} SUMMARY (timestep {timestep})")
                            self.get_logger().info(f"  Current Reward: {avg_reward_eval:.2f}")
                            self.get_logger().info(f"  Best Reward:    {best_eval_reward:.2f}")
                            self.get_logger().info(f"  Recent Avg (3): {recent_avg:.2f}")
                            self.get_logger().info(f"  Trend:          {reward_trend:+.2f}")
                            self.get_logger().info(f"  Success Rate:   {success_rate:.1%}")
                            self.get_logger().info(f"  Collision Rate: {avg_col_eval:.1%}")
                            self.get_logger().info(f"  Difficulty:     {current_difficulty:.2f}")
                            self.get_logger().info(f"  Patience:       {patience_counter}/{patience_limit}")
                            self.get_logger().info("="*80 + "\n")
                        
                        # Early stopping check
                        if patience_counter >= patience_limit:
                            self.get_logger().info("\n" + "!"*80)
                            self.get_logger().info("EARLY STOPPING TRIGGERED - No improvement detected")
                            self.get_logger().info(f"Best reward: {best_eval_reward:.2f} at epoch {epoch - patience_limit}")
                            self.get_logger().info("!"*80 + "\n")
                            if self.save_model:
                                self.network.save(f"{self.file_name}_converged", directory=self.models_path)
                                np.save(os.path.join(self.results_path, f"{self.file_name}_converged.npy"), evaluations)
                            break
                        
                        if self.save_model:
                            self.network.save(self.file_name, directory=self.models_path)
                            np.save(os.path.join(self.results_path, f"{self.file_name}.npy"), evaluations)
                        epoch += 1
                    
                    state = self.env.reset()
                    done = False
                    episode_reward = 0
                    episode_timesteps = 0
                    episode_num += 1
                
                if self.expl_noise > self.expl_min:
                    self.expl_noise = self.expl_noise - ((1 - self.expl_min) / self.expl_decay_steps)
                
                action = self.network.get_action(np.array(state))
                action = (action + np.random.normal(0, self.expl_noise, size=self.action_dim)).clip(
                    -self.max_action, self.max_action)
                
                if self.random_near_obstacle:
                    if (
                        np.random.uniform(0, 1) > 0.85
                        and min(state[4:-8]) < 0.6 # Check for proximity to obstacles
                        and count_rand_actions < 1
                    ):
                        count_rand_actions = np.random.randint(8, 15)
                        random_action = np.random.uniform(-1, 1, self.action_dim) 

                    if count_rand_actions > 0:
                        count_rand_actions -= 1
                        action = random_action
                        action[0] = -1 
                
                # Scale to [-0.5, 1] for forward/backward
                a_in = [
                    action[0] * 0.75 + 0.25,
                    action[1],
                    action[2]
                ]
                
                next_state, reward, done, target, executed_action = self.env.step(a_in)
                
                # Inverse scale executed_action to actor space [-1, 1] for replay buffer
                action_to_store = list(executed_action)
                action_to_store[0] = (action_to_store[0] - 0.25) / 0.75

                done_bool = 0 if episode_timesteps + 1 == self.max_ep else int(done)
                done = 1 if episode_timesteps + 1 == self.max_ep else int(done)
                episode_reward += reward
                
                self.replay_buffer.add(state, action_to_store, reward, done_bool, next_state)

                state = next_state
                episode_timesteps += 1
                timestep += 1
                timesteps_since_eval += 1

        except KeyboardInterrupt:
            self.get_logger().info("Caught CTRL+C. Shutting down gracefully and saving model...")
            np.save(os.path.join(self.results_path, f"{self.file_name}_interrupted.npy"), evaluations)
            if self.save_model:
                self.network.save(f"{self.file_name}_interrupted", directory=self.models_path)
                self.get_logger().info(f"Model and evaluation results saved at timestep {timestep}.")
            
            # Save replay buffer for GPU training
            self._save_replay_buffer()
        
        # Save replay buffer after training completes
        self._save_replay_buffer()
        
        if timestep < self.max_timesteps and self.save_model:
            pass 
        elif timestep >= self.max_timesteps:
            evaluations.append(self.evaluate(network=self.network, epoch=epoch, eval_episodes=self.eval_ep))
            if self.save_model:
                self.network.save(self.file_name, directory=self.models_path)
                np.save(os.path.join(self.results_path, f"{self.file_name}.npy"), evaluations)


    def evaluate(self, network, epoch, eval_episodes=10):
        avg_reward = 0.0
        col = 0
        success = 0
        for _ in range(eval_episodes):
            count = 0
            state = self.env.reset()
            done = False
            episode_reward = 0
            while not done and count < self.max_ep:
                action = network.get_action(np.array(state))
                
                a_in = [
                    action[0] * 0.75 + 0.25, 
                    action[1],
                    action[2]
                ]

                state, reward, done, target, _ = self.env.step(a_in)
                episode_reward += reward
                count += 1
                if reward < -90:
                    col += 1
                if target:  # Goal reached
                    success += 1
            avg_reward += episode_reward
        avg_reward /= eval_episodes
        avg_col = col / eval_episodes
        success_rate = success / eval_episodes
        self.get_logger().info("..............................................")
        self.get_logger().info(
            f"Average Reward over {eval_episodes} Evaluation Episodes, Epoch {epoch}: {avg_reward:.2f}, Collision Rate: {avg_col:.2f}, Success Rate: {success_rate:.1%}"
        )
        self.get_logger().info("..............................................")
        return avg_reward, avg_col, success_rate

    def _save_replay_buffer(self):
        """Save replay buffer for offline GPU training"""
        size = self.replay_buffer.size
        
        if size < 1000:
            self.get_logger().warn(f"Replay buffer too small ({size} transitions), not saving")
            return
        
        # Extract data
        states = self.replay_buffer.storage['states'][:size]
        actions = self.replay_buffer.storage['actions'][:size]
        rewards = self.replay_buffer.storage['rewards'][:size]
        dones = self.replay_buffer.storage['dones'][:size]
        next_states = self.replay_buffer.storage['next_states'][:size]
        
        # Save to compressed file
        output_file = os.path.join(self.results_path, "replay_buffer.npz")
        np.savez_compressed(
            output_file,
            states=states,
            actions=actions,
            rewards=rewards,
            dones=dones,
            next_states=next_states
        )
        
        file_size = os.path.getsize(output_file) / 1e6
        self.get_logger().info(f"\\n{'='*60}")
        self.get_logger().info(f"Replay buffer saved for GPU training!")
        self.get_logger().info(f"  Location: {output_file}")
        self.get_logger().info(f"  Size: {size} transitions")
        self.get_logger().info(f"  File size: {file_size:.2f} MB")
        self.get_logger().info(f"  Upload to Colab: gpu_training_colab.ipynb")
        self.get_logger().info(f"{'='*60}\\n")


def main(args=None):
    rclpy.init(args=args)
    node = TD3Trainer()

    try:
        pass
    except KeyboardInterrupt:
        node.get_logger().info("KeyboardInterrupt received in main.")
    finally:
        clean_shutdown(node)


if __name__ == '__main__':
    main()
