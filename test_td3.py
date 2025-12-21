#!/usr/bin/env python3
import os
import threading
import time
import sys # Added sys for clean exit

import numpy as np
import rclpy
import torch
import torch.nn as nn
import torch.nn.functional as F
from ament_index_python.packages import get_package_share_directory
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from bots.td3_rl.gazebo_env import GazeboEnv

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Actor(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(Actor, self).__init__()
        # NOTE: Model architecture matches your Trainer script (800, 600)
        self.layer_1 = nn.Linear(state_dim, 800)
        self.layer_2 = nn.Linear(800, 600)
        self.layer_3 = nn.Linear(600, action_dim)
        self.tanh = nn.Tanh()

    def forward(self, s):
        s = F.relu(self.layer_1(s))
        s = F.relu(self.layer_2(s))
        a = self.tanh(self.layer_3(s))
        return a

class TD3:
    def __init__(self, state_dim, action_dim):
        self.actor = Actor(state_dim, action_dim).to(device)

    def get_action(self, state):
        state = torch.Tensor(state.reshape(1, -1)).to(device)
        # Ensure model is in evaluation mode
        self.actor.eval()
        with torch.no_grad():
            action = self.actor(state).cpu().data.numpy().flatten()
        return action

    def load(self, filename, directory):
        # The file is loaded with the suffix '_actor.pth' as defined in your TD3 class's load method.
        self.actor.load_state_dict(torch.load(os.path.join(directory, f"{filename}_actor.pth")))

class TD3Tester(Node):
    def __init__(self):
        super().__init__('td3_tester')
        self.get_logger().info("Initializing TD3 Tester Node")

        # --- PATH FIX: Use the exact path where the TRAINER saves the model ---
        # Trainer's path: /home/hillman/ROS2_NEW/pathblazers/src/bots/bots/td3_rl/pytorch_models
        # We must align with this.
        td3_rl_path = "/home/dark/ros2_ws/src/bots/bots/td3_rl"
        models_path = os.path.join(td3_rl_path, "pytorch_models")
        self.get_logger().info(f"Model path set to: {models_path}")
        # ----------------------------------------------------------------------

        self.seed = self.declare_parameter("seed", 0).value
        self.max_ep = self.declare_parameter("max_ep", -1).value
        # --- FILENAME FIX: Use the Trainer's default Mecanum file name ---
        self.file_name = self.declare_parameter("file_name", "TD3_Mecanum_interrupted").value
        self.environment_dim = self.declare_parameter("environment_dim", 20).value
        
        self.print_parameters()
        
        # Create and spin GazeboEnv in a separate thread
        env = GazeboEnv(environment_dim=self.environment_dim)
        env.set_difficulty(0.0)
        executor = MultiThreadedExecutor()
        executor.add_node(env)

        # Run the environment in a separate thread so that its subscriptions work
        env_thread = threading.Thread(target=executor.spin, daemon=True)
        env_thread.start()

        # --- DIMENSION FIX FOR MECANUM ROBOT ---
        # State: 20 (Lidar) + 5 (Robot State: dist, theta, LinX, LinY, AngZ)
        state_dim = self.environment_dim + 5
        # Action: Lin_X, Lin_Y, Ang_Z
        action_dim = 3
        # ---------------------------------------

        self.env = env  # Pass the already-running GazeboEnv instance
        time.sleep(5)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        self.network = TD3(state_dim, action_dim)
        try:
            self.get_logger().info(f"Attempting to load: {self.file_name}_actor.pth from {models_path}")
            self.network.load(self.file_name, models_path)
            self.get_logger().info(f"Successfully loaded model: {self.file_name}_actor.pth")
        except Exception as e:
            self.get_logger().error(f"Could not load the stored model parameters. Error: {e}")
            # Use sys.exit(1) for cleaner failure instead of raising a generic ValueError
            sys.exit(1) 

        self.done = False
        self.episode_timesteps = 0
        self.state = self.env.reset()

        # Run the model without blocking the main ROS thread, using a timer is generally better
        self.timer = self.create_timer(0.01, self._timer_callback)

    def print_parameters(self):
        self.get_logger().info("Loaded Parameters:")
        for param in self._parameters.keys():
            self.get_logger().info(f"{param}: {self.get_parameter(param).value}")

    # Renamed from run_model to use the ROS 2 timer callback style
    def _timer_callback(self):
        if not rclpy.ok():
            self.timer.cancel()
            return

        action = self.network.get_action(np.array(self.state))
        
        # --- CORRECTED MECANUM ACTION SCALING ---
        # Action is [Lin_X, Lin_Y, Ang_Z] from [-1, 1]
        # a_in: [Lin_X (-0.5 to 1), Lin_Y (-1 to 1), Ang_Z (-1 to 1)]
        a_in = [
            action[0] * 0.75 + 0.25, # Lin X: Scale [-1, 1] to [-0.5, 1]
            action[1],           # Lin Y: Keep [-1, 1] (Strafe left/right)
            action[2]            # Ang Z: Keep [-1, 1] (Rotate CW/CCW)
        ]
        # --------------------------------------

        next_state, reward, done, target, _ = self.env.step(a_in)

        if self.max_ep != -1:
            done = 1 if self.episode_timesteps + 1 == self.max_ep else int(done)

        if done:
            self.get_logger().info('Episode finished. Restarting environment...')
            self.state = self.env.reset()
            self.done = False
            self.episode_timesteps = 0
        else:
            self.state = next_state
            self.episode_timesteps += 1


def main(args=None):
    rclpy.init(args=args)

    tester = TD3Tester()
    rclpy.spin(tester)

    tester.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
