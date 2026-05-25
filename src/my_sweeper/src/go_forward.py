#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
from geometry_msgs.msg import Twist  # 引入“速度指令”这种消息类型

def move_robot():
    # 1. 初始化节点：告诉ROS系统，“我”来了，我的名字叫 'cmd_publisher'
    rospy.init_node('cmd_publisher', anonymous=True)

    # 2. 创建发布者：我要向 '/cmd_vel' 这个话题发送 'Twist' 类型的消息
    #    /cmd_vel 就是机器人的“耳朵”，专门听运动指令
    vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)

    # 3. 设置发送频率：每秒发 10 次 (10Hz)
    rate = rospy.Rate(10)

    # 4. 构建一个速度消息
    vel_msg = Twist()
    vel_msg.linear.x = 0.5   # 线速度：前进 0.5 米/秒
    vel_msg.angular.z = 0.0  # 角速度：不转弯

    rospy.loginfo("开始发送速度指令...小心撞墙！")

    # 5. 循环发送，直到程序被关闭
    while not rospy.is_shutdown():
        vel_pub.publish(vel_msg) # 把消息发出去
        rate.sleep()             # 睡一觉，等待下一次发送时间

if __name__ == '__main__':
    try:
        move_robot()
    except rospy.ROSInterruptException:
        pass