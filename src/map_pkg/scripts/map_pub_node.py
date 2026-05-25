#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import rospy
from nav_msgs.msg import OccupancyGrid


if  __name__ == '__main__':
    rospy.init_node('map_pub_node', anonymous=True)
    rospy.logwarn("Map Pub Node has started.")
    pub = rospy.Publisher('/my_map', OccupancyGrid, queue_size=10)
    rate = rospy.Rate(1)  # 1 Hz
    while not rospy.is_shutdown():
        rospy.loginfo("Publishing map message from map_pub_node.")
        msg = OccupancyGrid()
        # Here you can fill in the msg with actual map data if needed
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = "map"
        msg.info.resolution = 1  # Each grid cell is 1 meter
        msg.info.width = 4        # Map width is 4 grid cells
        msg.info.height = 2       # Map height is 2 grid cells
        msg.info.origin.position.x = 0.0
        msg.info.origin.position.y = 0.0
        msg.info.origin.position.z = 0.0
        msg.info.origin.orientation.w = 1.0

        # Fill in the map data, -1 for unknown, 0 for free, 100 for occupied
        msg.data = [0]*4*2  # A simple empty map
        msg.data[0] = 100
        msg.data[1] = 100
        msg.data[2] = 0
        msg.data[3] = -1
      

        pub.publish(msg)
        rate.sleep()