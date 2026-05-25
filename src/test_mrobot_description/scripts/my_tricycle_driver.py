#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import math
import tf  # 必须在顶端
from geometry_msgs.msg import Twist, Quaternion
from nav_msgs.msg import Odometry
from std_msgs.msg import Float64
from sensor_msgs.msg import JointState, Imu

class TricycleKinematics:
    def __init__(self):
        # 1. 物理参数
        self.wheelbase = 0.9     
        self.wheel_radius = 0.15 
        self.d_lever = 0.45      
        self.max_steer = 0.785

        # 2. 发布者
        self.steer_pub = rospy.Publisher('/front_steer_position_controller/command', Float64, queue_size=10)
        self.left_pub = rospy.Publisher('/rear_left_wheel_velocity_controller/command', Float64, queue_size=10)
        self.right_pub = rospy.Publisher('/rear_right_wheel_velocity_controller/command', Float64, queue_size=10)
        self.odom_pub = rospy.Publisher('/odom', Odometry, queue_size=10)

        # 3. 状态变量
        self.x, self.y, self.th = 0.0, 0.0, 0.0
        self.actual_v = 0.0
        self.actual_omega = 0.0
        self.last_time = rospy.Time.now()

        # 4. 订阅者 (确保话题名称没有任何前缀)
        rospy.Subscriber('cmd_vel', Twist, self.cmd_callback)
        rospy.Subscriber('joint_states', JointState, self.joint_states_callback)
        
        # 5. 定时器 (50Hz)
        rospy.Timer(rospy.Duration(0.02), self.update_odometry)
        rospy.loginfo("🚀 驱动节点已完全挂载到 cmd_vel")

    def cmd_callback(self, msg):
        v = msg.linear.x
        omega = msg.angular.z
        if v == 0:
            target_steer = self.max_steer if omega > 0 else (-self.max_steer if omega < 0 else 0.0)
        else:
            target_steer = math.atan((omega * self.wheelbase) / v)
            target_steer = max(min(target_steer, self.max_steer), -self.max_steer)
        
        wheel_speed = v / self.wheel_radius
        self.steer_pub.publish(target_steer)
        self.left_pub.publish(wheel_speed)
        self.right_pub.publish(wheel_speed)

    def joint_states_callback(self, msg):
        try:
            s_idx = msg.name.index('front_steer_joint')
            l_idx = msg.name.index('rear_left_wheel_joint')
            r_idx = msg.name.index('rear_right_wheel_joint')
            self.actual_v = ((msg.velocity[l_idx] + msg.velocity[r_idx]) / 2.0) * self.wheel_radius
            self.actual_omega = (self.actual_v / self.wheelbase) * math.tan(msg.position[s_idx])
        except (ValueError, IndexError): pass

    def update_odometry(self, event):
        now = rospy.Time.now()
        dt = (now - self.last_time).to_sec()
        if dt <= 0: return
        self.last_time = now
        vx, vy = self.actual_v, self.actual_omega * self.d_lever
        self.x += (vx * math.cos(self.th) - vy * math.sin(self.th)) * dt
        self.y += (vx * math.sin(self.th) + vy * math.cos(self.th)) * dt
        self.th += self.actual_omega * dt

        odom = Odometry()
        odom.header.stamp, odom.header.frame_id = now, "odom"
        odom.child_frame_id = "base_footprint"
        odom.pose.pose.position.x, odom.pose.pose.position.y = self.x, self.y
        q = tf.transformations.quaternion_from_euler(0, 0, self.th)
        odom.pose.pose.orientation = Quaternion(*q)
        odom.twist.twist.linear.x, odom.twist.twist.linear.y = vx, vy
        odom.twist.twist.angular.z = self.actual_omega
        self.odom_pub.publish(odom)

if __name__ == '__main__':
    rospy.init_node('my_tricycle_driver') # 先初始化节点
    try:
        TricycleKinematics()
        rospy.spin()
    except rospy.ROSInterruptException: pass