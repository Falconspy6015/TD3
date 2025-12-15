import math
import random
import time

import numpy as np
import rclpy
from ros_gz_interfaces.srv import SetEntityPose
from geometry_msgs.msg import Pose, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from scipy.spatial.transform import Rotation as R
from std_srvs.srv import Empty
from ros_gz_interfaces.msg import Entity
from visualization_msgs.msg import Marker, MarkerArray

GOAL_REACHED_DIST = 0.5
COLLISION_DIST = 1.0
TIME_DELTA = 0.1


def check_pos(x, y):
    # Check if position is within an obstacle or outside the main boundary.
    obstacles = [
        # Note: Original coordinates used here. Assumed format: (x_max, x_min, y_max, y_min)
        (-3.8, -6.2, 6.2, 3.8), (-1.3, -2.7, 4.7, -0.2), (-0.3, -4.2, 2.7, 1.3),
        (-0.8, -4.2, -2.3, -4.2), (-1.3, -3.7, -0.8, -2.7), (4.2, 0.8, -1.8, -3.2),
        (4, 2.5, 0.7, -3.2), (6.2, 3.8, -3.3, -4.2), (4.2, 1.3, 3.7, 1.5), (-3.0, -7.2, 0.5, -1.5)
    ]
    if any(x1 > x > x2 and y1 > y > y2 for x1, x2, y1, y2 in obstacles) or not (-4.5 <= x <= 4.5 and -4.5 <= y <= 4.5):
        return False
    return True


class GazeboEnv(Node):
    def __init__(self, environment_dim):
        super().__init__('gazebo_env')
        self.environment_dim = environment_dim
        self.odom_x = 0
        self.odom_y = 0
        # Stop before scraping obstacles and use it in reward shaping
        self.safe_stop_dist = 0.35
        self.in_recovery = False
        self.recovery_steps = 0
        self.recovery_duration = 8
        self.recovery_action = [0.0, 0.0, 0.0]

        self.goal_x = 1
        self.goal_y = 0.0

        self.max_distance = 3.5

        self.upper, self.lower = 5.0, -5.0
        self.scan_data = np.ones(self.environment_dim) * self.max_distance
        self.last_odom = None
        self.last_distance = None

        self.vel_pub = self.create_publisher(Twist, "/cmd_vel", 1)
        self.goal_point_publisher = self.create_publisher(MarkerArray, "goal_point", 3)

        self.scan_sub = self.create_subscription(LaserScan, "/scan", self.scan_callback, 10)
        self.odom_sub = self.create_subscription(Odometry, "/odom", self.odom_callback, 10)

        self.set_entity_state = self.create_client(SetEntityPose, "/world/default/set_entity_state")
        self.unpause = self.create_client(Empty, "/world/default/unpause_physics")
        self.pause = self.create_client(Empty, "/world/default/pause_physics")
        self.reset_proxy = self.create_client(Empty, "/world/default/reset")

    def scan_callback(self, scan):
        mod = len(scan.ranges) // self.environment_dim
        self.scan_data = [
            min(self.max_distance, scan.ranges[i]) if not np.isnan(scan.ranges[i]) else 0
            for i in range(0, len(scan.ranges), mod)
        ]

    def odom_callback(self, od_data):
        self.last_odom = od_data

    def step(self, action):
        # ACTION VECTOR EXPECTED: [Lin_X, Lin_Y, Ang_Z] (3 elements)
        action = [float(a) for a in action]
        if len(action) != 3:
            # Simple check for robust execution
            raise ValueError(f"Action vector must be size 3 for Mecanum, got {len(action)}")

        # If currently recovering, override the commanded action.
        if self.in_recovery and self.recovery_steps > 0:
            action = self.recovery_action
            self.recovery_steps -= 1
            if self.recovery_steps == 0:
                self.in_recovery = False
        else:
            # Pre-emptively halt if something is too close before sending a motion command.
            min_scan_before = min(self.scan_data) if self.scan_data is not None else self.max_distance
            if min_scan_before < self.safe_stop_dist:
                action = [0.0, 0.0, 0.0]

        vel_cmd = Twist()
        vel_cmd.linear.x = action[0] # Forward/Backward
        vel_cmd.linear.y = action[1] # Strafing
        vel_cmd.angular.z = action[2] # Rotation
        
        self.vel_pub.publish(vel_cmd)
        self.publish_markers(action)

        self.unpause.call_async(Empty.Request())
        self.get_clock().sleep_for(rclpy.duration.Duration(seconds=TIME_DELTA))
        self.pause.call_async(Empty.Request())

        collision, min_laser = self.observe_collision(self.scan_data)
        self.odom_x = self.last_odom.pose.pose.position.x
        self.odom_y = self.last_odom.pose.pose.position.y

        q = self.last_odom.pose.pose.orientation
        r = R.from_quat([q.x, q.y, q.z, q.w])
        euler = r.as_euler('xyz', degrees=False)
        angle = round(euler[2], 4)

        distance = np.linalg.norm([self.odom_x - self.goal_x, self.odom_y - self.goal_y])
        skew_x = self.goal_x - self.odom_x
        skew_y = self.goal_y - self.odom_y
        dot = skew_x * 1 + skew_y * 0
        mag1 = math.sqrt(skew_x ** 2 + skew_y ** 2)
        mag2 = 1
        beta = math.acos(dot / (mag1 * mag2)) if mag1 * mag2 != 0 else 0.0

        if skew_y < 0:
            if skew_x < 0:
                beta = -beta
            else:
                beta = -beta
        theta = beta - angle

        if theta > np.pi:
            theta = np.pi - theta
            theta = -np.pi - theta
        if theta < -np.pi:
            theta = -np.pi - theta
            theta = np.pi - theta

        target = distance < GOAL_REACHED_DIST
        if collision and not target:
            self.in_recovery = True
            self.recovery_action = self.plan_recovery_action()
            self.recovery_steps = self.recovery_duration
        done = target
        prev_distance = self.last_distance if self.last_distance is not None else distance
        
        # ROBOT STATE: 5 elements (distance, theta, LinX, LinY, AngZ)
        robot_state = [distance, theta, action[0], action[1], action[2]]
        state = np.append(self.scan_data, robot_state) # Total size: 20 + 5 = 25

        reward = self.get_reward(target, collision, action, min_laser, distance, prev_distance, theta)
        self.last_distance = distance
        return state, reward, done, target

    def reset(self):
        self.reset_proxy.call_async(Empty.Request())

        angle = np.random.uniform(-np.pi, np.pi)

        x = 0
        y = 0
        position_ok = False
        while not position_ok:
            x = np.random.uniform(-4.5, 4.5)
            y = np.random.uniform(-4.5, 4.5)
            position_ok = check_pos(x, y)

        self.change_object_position("burger", x, y, angle)

        self.odom_x = x
        self.odom_y = y

        self.change_goal()
        self.random_box()
        # Publish markers with zero action (3 elements)
        self.publish_markers([0.0, 0.0, 0.0]) 

        self.unpause.call_async(Empty.Request())
        self.get_clock().sleep_for(rclpy.duration.Duration(seconds=TIME_DELTA))
        self.pause.call_async(Empty.Request())

        distance = np.linalg.norm([self.odom_x - self.goal_x, self.odom_y - self.goal_y])
        skew_x = self.goal_x - self.odom_x
        skew_y = self.goal_y - self.odom_y
        dot = skew_x * 1 + skew_y * 0
        mag1 = math.sqrt(skew_x ** 2 + skew_y ** 2)
        mag2 = 1
        beta = math.acos(dot / (mag1 * mag2)) if mag1 * mag2 != 0 else 0.0
        if skew_y < 0:
            if skew_x < 0:
                beta = -beta
            else:
                beta = -beta
        theta = beta - angle
        if theta > np.pi:
            theta = np.pi - theta
            theta = -np.pi - theta
        if theta < -np.pi:
            theta = -np.pi - theta
            theta = np.pi - theta

        # ROBOT STATE: 5 elements (Initial actions are zero)
        robot_state = [distance, theta, 0.0, 0.0, 0.0] 
        state = np.append(self.scan_data, robot_state)
        self.last_distance = distance
        return state
        
    def change_object_position(self, name, x, y, angle):
        r = R.from_euler('xyz', [0.0, 0.0, angle])
        quat = r.as_quat()

        pose = Pose()
        pose.position.x = x
        pose.position.y = y
        pose.position.z = 0.0
        pose.orientation.x = quat[0]
        pose.orientation.y = quat[1]
        pose.orientation.z = quat[2]
        pose.orientation.w = quat[3]

        request = SetEntityPose.Request()
        entity_msg = Entity()
        entity_msg.name = name

        request.entity = entity_msg
        request.pose = pose

        self.set_entity_state.call_async(request)


    def change_goal(self):
        if self.upper < 10:
            self.upper += 0.004
        if self.lower > -10:
            self.lower -= 0.004

        goal_ok = False
        while not goal_ok:
            self.goal_x = self.odom_x + random.uniform(self.upper, self.lower)
            self.goal_y = self.odom_y + random.uniform(self.upper, self.lower)
            goal_ok = check_pos(self.goal_x, self.goal_y)

    def random_box(self):
        for i in range(4):
            name = "cardboard_box_" + str(i)
            x, y = 0, 0
            box_ok = False
            while not box_ok:
                x = np.random.uniform(-6, 6)
                y = np.random.uniform(-6, 6)
                box_ok = check_pos(x, y)
                distance_to_robot = np.linalg.norm([x - self.odom_x, y - self.odom_y])
                distance_to_goal = np.linalg.norm([x - self.goal_x, y - self.goal_y])
                if distance_to_robot < 1.5 or distance_to_goal < 1.5:
                    box_ok = False
            self.change_object_position(name, x, y, 0.0)

    def publish_markers(self, action):
        # NOTE: Action argument must be 3 elements long for Mecanum
        markerArray = MarkerArray()
        marker = Marker()
        marker.header.frame_id = "odom"
        marker.type = marker.CYLINDER
        marker.action = marker.ADD
        marker.scale.x = 0.3
        marker.scale.y = 0.3
        marker.scale.z = 0.01
        marker.color.a = 1.0
        marker.color.r = 0.0
        marker.color.g = 1.0
        marker.color.b = 0.0
        marker.pose.orientation.w = 1.0
        marker.pose.position.x = self.goal_x
        marker.pose.position.y = self.goal_y
        marker.pose.position.z = 0.0

        markerArray.markers.append(marker)
        self.goal_point_publisher.publish(markerArray)

    def observe_collision(self, laser_data):
        min_laser = min(laser_data)
        collision = min_laser < COLLISION_DIST
        return collision, min_laser

    def plan_recovery_action(self):
        # Steer toward the most open direction from lidar and rotate toward it.
        if self.scan_data is None or len(self.scan_data) == 0:
            return [-0.2, 0.0, 0.5]

        scan = np.array(self.scan_data)
        idx = int(np.argmax(scan))
        angle_per_beam = (2 * np.pi) / len(scan)
        # Map index to angle in [-pi, pi]
        free_heading = -np.pi + idx * angle_per_beam

        linear_mag = 0.25
        lin_x = linear_mag * math.cos(free_heading)
        lin_y = linear_mag * math.sin(free_heading)
        ang_z = 0.6 * np.sign(free_heading)

        lin_x = float(np.clip(lin_x, -0.5, 0.5))
        lin_y = float(np.clip(lin_y, -0.5, 0.5))
        ang_z = float(np.clip(ang_z, -0.8, 0.8))

        # If motion magnitude is tiny, bias to back-and-turn.
        if abs(lin_x) + abs(lin_y) < 0.05:
            lin_x = -0.2
            ang_z = 0.6

        return [lin_x, lin_y, ang_z]

    def get_reward(self, target, collision, action, min_laser, distance, prev_distance, theta):
        # Encourage goal reaching, discourage collisions, and shape progress/heading.
        if target:
            return 300.0

        if collision:
            proximity_penalty = max(0.0, COLLISION_DIST - min_laser) * 200.0
            return -300.0 - proximity_penalty

        # Progress toward goal (positive when distance decreases)
        progress = (prev_distance - distance) * 80.0

        # Penalize being far away to keep it moving inwards
        distance_penalty = -distance * 1.5

        # Heading penalty: smaller when facing goal
        heading_penalty = -abs(theta) * 0.5

        # Encourage smooth, moderate linear motion; discourage spin in place
        linear_speed = np.linalg.norm([action[0], action[1]])
        linear_reward = linear_speed * 0.5
        angular_penalty = abs(action[2]) * 0.2

        # Proximity penalty grows sharply near obstacles to avoid grazing walls
        if min_laser < COLLISION_DIST:
            proximity_risk = -(COLLISION_DIST - min_laser) * 50.0
        else:
            proximity_risk = 0.0

        reward = (
            progress
            + distance_penalty
            + heading_penalty
            + linear_reward
            - angular_penalty
            + proximity_risk
        )

        return reward
