#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist  # 引入速度消息

# 创建一个全局的发布者，这样我们在回调函数里也能用它
pub = None
count = 0
def lidar_callback(msg):
    global pub
    global count
    # 1. 获取正前方的距离
    distance = msg.ranges[180]
    if count > 0:
        count = count - 1
        return
    # 2. 创建速度对象
    vel_cmd = Twist()

    # 3. 决策逻辑：如果距离小于 1.5 米，就停车；否则前进
    if distance < 1.5:
        rospy.logwarn("快撞墙了！停车！距离: %.2f", distance)
        count = 50
        vel_cmd.angular.z = 0.3  # 填空：停车时速度是多少？
    else:
        rospy.loginfo("前方安全，前进... 距离: %.2f", distance)
        vel_cmd.linear.x = 0.05  # 填空：前进时速度是多少？(比如 0.3)
       

    # 4. 发送指令
    pub.publish(vel_cmd)

def wall_stop():
    global pub
    rospy.init_node('wall_stop_node', anonymous=True)

    # 这里的发布者负责向 /cmd_vel 发送指令
    pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)
    
    # 这里的订阅者负责监听 /scan
    rospy.Subscriber('/scan', LaserScan, lidar_callback)

    rospy.spin()

if __name__ == '__main__':
    wall_stop()