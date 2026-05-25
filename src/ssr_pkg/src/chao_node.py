#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import rospy
from std_msgs.msg import String
from qq_msgs.msg import carry

if  __name__ == '__main__':
    rospy.init_node('chao_node', anonymous=True)
    rospy.logwarn("Chao node has started.")
    pub = rospy.Publisher('/chao_topic', carry, queue_size=10)
    rate = rospy.Rate(1)  # 1 Hz
    while not rospy.is_shutdown():
        rospy.loginfo("Publishing message from chao_node.")
        msg = carry()
        msg.grade = "王者"
        msg.star = 5
        msg.data = "快来背我啊!"
        pub.publish(msg)
        rate.sleep()