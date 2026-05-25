#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import rospy
from std_msgs.msg import String

if  __name__ == '__main__':
    rospy.init_node('yao_node', anonymous=True)
    rospy.logwarn("Yao node has started.")
    pub = rospy.Publisher('/yao_topic', String, queue_size=10)
    rate = rospy.Rate(1)  # 1 Hz
    while not rospy.is_shutdown():
        rospy.loginfo("Publishing message from yao_node.")
        msg = String()
        msg.data = "Hello from yao_node!"
        pub.publish(msg)
        rate.sleep()