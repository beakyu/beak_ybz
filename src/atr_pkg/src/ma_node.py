#!/usr/bin/env python3  
# -*- coding: utf-8 -*-
import rospy
from std_msgs.msg import String
from qq_msgs.msg import carry

def chao_function(msg):
    rospy.loginfo("Chao function received message: %s", msg.data)
    rospy.loginfo("段位 %s, 星级: %d ,内容 %s", msg.grade, msg.star, msg.data)
def yao_function(msg):
    rospy.logwarn("Yao function received message: %s", msg.data)   

if  __name__ == '__main__':
    rospy.init_node('ma_node', anonymous=True)
    rospy.logwarn("MA node has started.")
    
    sub = rospy.Subscriber('/chao_topic', carry, chao_function, queue_size=10)
    sub2 = rospy.Subscriber('/yao_topic', String, yao_function, queue_size=10)
 
    rospy.spin()