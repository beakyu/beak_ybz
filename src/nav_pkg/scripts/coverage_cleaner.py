#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import actionlib
import tf
import tf.transformations
import math

from actionlib_msgs.msg import GoalStatus
from geometry_msgs.msg import Quaternion
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal


def generate_zigzag_waypoints(x_min, x_max, y_min, y_max, step_size):
    """
    生成“弓”字形覆盖航点
    """
    waypoints = []
    x = x_min
    going_up = True

    while x <= x_max:
        if going_up:
            waypoints.append((x, y_min))
            waypoints.append((x, y_max))
        else:
            waypoints.append((x, y_max))
            waypoints.append((x, y_min))

        going_up = not going_up
        x += step_size

    return waypoints


def wait_for_tf_ready(target_frame="map", source_frame="base_footprint", timeout_sec=20.0):
    """
    等待 TF 链路可用，避免启动初期 map/odom 尚未就绪导致首个目标失败。
    """
    listener = tf.TransformListener()
    deadline = rospy.Time.now() + rospy.Duration(timeout_sec)
    rate = rospy.Rate(5)

    while not rospy.is_shutdown():
        try:
            listener.lookupTransform(target_frame, source_frame, rospy.Time(0))
            rospy.loginfo(f"TF 就绪: {target_frame} -> {source_frame}")
            return True
        except (tf.LookupException, tf.ConnectivityException, tf.ExtrapolationException):
            if rospy.Time.now() > deadline:
                rospy.logerr(f"等待 TF 超时: {target_frame} -> {source_frame}")
                return False
            rate.sleep()

    return False


def build_goal(x, y, yaw=0.0):
    goal = MoveBaseGoal()
    goal.target_pose.header.frame_id = "map"
    goal.target_pose.header.stamp = rospy.Time.now()
    goal.target_pose.pose.position.x = x
    goal.target_pose.pose.position.y = y
    q = tf.transformations.quaternion_from_euler(0.0, 0.0, yaw)
    goal.target_pose.pose.orientation = Quaternion(*q)
    return goal


def compute_waypoint_yaws(waypoints):
    """
    根据相邻航点方向计算每个航点朝向，减少无意义掉头。
    """
    if not waypoints:
        return []

    yaws = []
    for i in range(len(waypoints)):
        if i < len(waypoints) - 1:
            x1, y1 = waypoints[i]
            x2, y2 = waypoints[i + 1]
        else:
            x1, y1 = waypoints[i - 1]
            x2, y2 = waypoints[i]

        yaw = math.atan2(y2 - y1, x2 - x1)
        yaws.append(yaw)

    return yaws


def main():
    rospy.init_node("coverage_cleaner_node")

    # 参数化（可在 launch 或 rosparam 中覆盖）
    x_min = rospy.get_param("~x_min", -23.0)
    x_max = rospy.get_param("~x_max", -7.0)
    y_min = rospy.get_param("~y_min", -23.0)
    y_max = rospy.get_param("~y_max", -7.0)
    sweep_step = rospy.get_param("~sweep_step", 0.7)
    goal_timeout = rospy.get_param("~goal_timeout", 120.0)
    max_retries = rospy.get_param("~max_retries", 1)
    continue_on_failure = rospy.get_param("~continue_on_failure", False)
    wait_tf_timeout = rospy.get_param("~wait_tf_timeout", 20.0)

    # 连接 move_base
    client = actionlib.SimpleActionClient("move_base", MoveBaseAction)
    rospy.loginfo("正在等待 move_base 启动...")
    if not client.wait_for_server(rospy.Duration(15.0)):
        rospy.logerr("等待 move_base 超时，任务终止。")
        return
    if not wait_for_tf_ready(timeout_sec=wait_tf_timeout):
        return
    rospy.loginfo("move_base 与 TF 已就绪，开始下发覆盖航点。")

    waypoints = generate_zigzag_waypoints(x_min, x_max, y_min, y_max, sweep_step)
    yaws = compute_waypoint_yaws(waypoints)
    rospy.loginfo(f"已生成 {len(waypoints)} 个航点。")

    all_ok = True

    for i, (x, y) in enumerate(waypoints, start=1):
        yaw = yaws[i - 1]
        reached = False
        attempts = max_retries + 1

        for attempt in range(1, attempts + 1):
            goal = build_goal(x, y, yaw=yaw)
            rospy.loginfo(
                f"==> 前往航点 {i}/{len(waypoints)}: (x={x:.1f}, y={y:.1f})，尝试 {attempt}/{attempts}"
            )
            client.send_goal(goal)

            if not client.wait_for_result(rospy.Duration(goal_timeout)):
                client.cancel_goal()
                rospy.logwarn(f"航点 {i} 超时（尝试 {attempt}/{attempts}）。")
                continue

            state = client.get_state()
            if state == GoalStatus.SUCCEEDED:
                rospy.loginfo(f"航点 {i} 完成。")
                reached = True
                break

            rospy.logwarn(f"航点 {i} 失败（state={state}，尝试 {attempt}/{attempts}）。")

        if not reached:
            all_ok = False
            if continue_on_failure:
                rospy.logwarn(f"航点 {i} 最终失败，按配置跳过继续。")
                continue
            rospy.logerr(f"航点 {i} 最终失败，任务中止。")
            break

    if all_ok:
        rospy.loginfo("🎉 覆盖清扫任务完成。")
    else:
        rospy.logwarn("任务未完成，请检查导航与 TF。")


if __name__ == "__main__":
    try:
        main()
    except rospy.ROSInterruptException:
        pass