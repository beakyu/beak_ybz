#!/usr/bin/env python3
import math

import rospy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import Float64
import tf


class CmdVelToRearDrive:
    def __init__(self):
        self.wheelbase = rospy.get_param("~wheelbase", 0.9)
        self.track_width = rospy.get_param("~track_width", 0.8)
        self.wheel_radius = rospy.get_param("~wheel_radius", 0.15)
        self.max_steer = rospy.get_param("~max_steer", 0.785)
        self.cmd_timeout = rospy.get_param("~cmd_timeout", 0.5)
        self.publish_odom = rospy.get_param("~publish_odom", True)
        self.odom_topic = rospy.get_param("~odom_topic", "/odom")
        self.odom_frame = rospy.get_param("~odom_frame", "odom")
        self.base_frame = rospy.get_param("~base_frame", "base_footprint")

        self.steer_sign = rospy.get_param("~steer_sign", 1.0)
        self.left_wheel_sign = rospy.get_param("~left_wheel_sign", 1.0)
        self.right_wheel_sign = rospy.get_param("~right_wheel_sign", 1.0)

        left_topic = rospy.get_param(
            "~left_wheel_topic", "/rear_left_wheel_velocity_controller/command"
        )
        right_topic = rospy.get_param(
            "~right_wheel_topic", "/rear_right_wheel_velocity_controller/command"
        )
        steer_topic = rospy.get_param(
            "~steer_topic", "/front_steer_position_controller/command"
        )
        cmd_vel_topic = rospy.get_param("~cmd_vel_topic", "/cmd_vel")

        self.left_pub = rospy.Publisher(left_topic, Float64, queue_size=10)
        self.right_pub = rospy.Publisher(right_topic, Float64, queue_size=10)
        self.steer_pub = rospy.Publisher(steer_topic, Float64, queue_size=10)

        self.odom_pub = None
        self.tf_br = None
        if self.publish_odom:
            self.odom_pub = rospy.Publisher(self.odom_topic, Odometry, queue_size=20)
            self.tf_br = tf.TransformBroadcaster()

        self.last_cmd_time = rospy.Time.now()
        self.last_update_time = rospy.Time.now()
        self.cmd_linear = 0.0
        self.cmd_angular = 0.0
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0

        rospy.Subscriber(cmd_vel_topic, Twist, self.cmd_callback, queue_size=10)
        rospy.Timer(rospy.Duration(0.02), self.timer_callback)

    def cmd_callback(self, msg):
        self.last_cmd_time = rospy.Time.now()

        v = msg.linear.x
        w = msg.angular.z
        self.cmd_linear = v
        self.cmd_angular = w

        steer = 0.0
        if abs(v) > 1e-4:
            steer = math.atan2(self.wheelbase * w, v)
        elif abs(w) > 1e-4:
            steer = math.copysign(self.max_steer, w)

        steer = max(-self.max_steer, min(self.max_steer, steer))

        left_linear = v - 0.5 * self.track_width * w
        right_linear = v + 0.5 * self.track_width * w

        left_angular = self.left_wheel_sign * (left_linear / self.wheel_radius)
        right_angular = self.right_wheel_sign * (right_linear / self.wheel_radius)
        steer_cmd = self.steer_sign * steer

        self.left_pub.publish(Float64(data=left_angular))
        self.right_pub.publish(Float64(data=right_angular))
        self.steer_pub.publish(Float64(data=steer_cmd))

    def timer_callback(self, _event):
        now = rospy.Time.now()
        dt = (now - self.last_update_time).to_sec()
        self.last_update_time = now

        if dt < 0.0:
            dt = 0.0

        if self.publish_odom and dt > 0.0:
            self.yaw += self.cmd_angular * dt
            self.x += self.cmd_linear * math.cos(self.yaw) * dt
            self.y += self.cmd_linear * math.sin(self.yaw) * dt
            quat = tf.transformations.quaternion_from_euler(0.0, 0.0, self.yaw)

            self.tf_br.sendTransform(
                (self.x, self.y, 0.0),
                quat,
                now,
                self.base_frame,
                self.odom_frame,
            )

            odom = Odometry()
            odom.header.stamp = now
            odom.header.frame_id = self.odom_frame
            odom.child_frame_id = self.base_frame
            odom.pose.pose.position.x = self.x
            odom.pose.pose.position.y = self.y
            odom.pose.pose.position.z = 0.0
            odom.pose.pose.orientation.x = quat[0]
            odom.pose.pose.orientation.y = quat[1]
            odom.pose.pose.orientation.z = quat[2]
            odom.pose.pose.orientation.w = quat[3]
            odom.twist.twist.linear.x = self.cmd_linear
            odom.twist.twist.angular.z = self.cmd_angular
            self.odom_pub.publish(odom)

        if (rospy.Time.now() - self.last_cmd_time).to_sec() > self.cmd_timeout:
            self.cmd_linear = 0.0
            self.cmd_angular = 0.0
            self.left_pub.publish(Float64(data=0.0))
            self.right_pub.publish(Float64(data=0.0))
            self.steer_pub.publish(Float64(data=0.0))


if __name__ == "__main__":
    rospy.init_node("cmdvel_to_rear_drive")
    CmdVelToRearDrive()
    rospy.spin()
