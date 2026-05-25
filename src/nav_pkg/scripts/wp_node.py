#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import rospy
from std_msgs.msg import String

def NavResultCallback(msg):
    rospy.loginfo(f"导航结果: {msg.data}")
if __name__ == '__main__':
    rospy.init_node('wp_node', anonymous=True)
    wp_pub = rospy.Publisher('/waterplus/navi_waypoint', String, queue_size=10, latch=True)
    wp_sub = rospy.Subscriber('/waterplus/navi_result', String, NavResultCallback, queue_size=10)
    
rospy.sleep(1)  # 确保发布者和订阅者连接建立

navi_msg = String()
navi_msg.data = "2"
wp_pub.publish(navi_msg)
rospy.loginfo(f"初始发布路径点: {navi_msg.data}")
rospy.spin()