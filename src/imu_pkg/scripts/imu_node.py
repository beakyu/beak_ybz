#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
from sensor_msgs.msg import Imu
from geometry_msgs.msg import Twist  # 引入速度消息
import tf.transformations
import math
# 创建一个全局的发布者，这样我们在回调函数里也能用它
pub = None
def imu_callback(msg):
    global pub
    # 1. 获取 IMU 的四元数
    orientation_q = msg.orientation
    quaternion = (
        orientation_q.x,
        orientation_q.y,
        orientation_q.z,
        orientation_q.w)
    
    # 2. 将四元数转换为欧拉角
    euler = tf.transformations.euler_from_quaternion(quaternion)
    roll = euler[0]
    pitch = euler[1]
    yaw = euler[2]
    roll=roll*180.0/math.pi
    pitch=pitch*180.0/math.pi
    yaw=yaw*180.0/math.pi
    # 3. 创建速度对象
    vel_cmd = Twist()

    # 4. 决策逻辑：如果倾斜角度过大，就停车；否则前进
    if abs(roll) > 30 or abs(pitch) > 30:
        rospy.logwarn("倾斜过大！停车！滚转: %.2f, 俯仰: %.2f, 朝向: %.2f", roll, pitch, yaw)
        vel_cmd.linear.x = 0.0  # 停车
    else:
        rospy.loginfo("姿态正常，前进... 滚转: %.2f, 俯仰: %.2f, 朝向: %.2f", roll, pitch, yaw)
        vel_cmd.linear.x = 0.1  # 前进速度

    # 5. 发送指令
    pub.publish(vel_cmd)
def imu_node():
    global pub
    rospy.init_node('imu_node', anonymous=True)

    # 这里的发布者负责向 /cmd_vel 发送指令
    pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)
    
    # 这里的订阅者负责监听 /imu/data
    rospy.Subscriber('/imu/data', Imu, imu_callback)

    rospy.spin()
if __name__ == '__main__':
    imu_node()