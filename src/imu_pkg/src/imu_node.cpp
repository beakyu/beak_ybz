#include <ros/ros.h>
#include <sensor_msgs/Imu.h>
#include <random>
#include<tf/tf.h>
#include<geometry_msgs/Twist.h>


ros::Publisher vel_pub;
void IMUcallback(const sensor_msgs::Imu::ConstPtr& msg)
{
    if(msg->orientation_covariance[0] == -1)
    {
        ROS_WARN("IMU没有校准，数据无效");
        return;
    }
    tf::Quaternion quat(
        msg->orientation.x,
        msg->orientation.y,
        msg->orientation.z,
        msg->orientation.w
    );
    // 1. 获取IMU数据
    double roll, pitch, yaw;
    tf::Matrix3x3(quat).getRPY(roll, pitch, yaw);
    roll=roll*180.0/3.14159;
    pitch=pitch*180.0/3.14159;
    yaw=yaw*180.0/3.14159;
    ROS_INFO("IMU数据：滚转: %.2f, 俯仰: %.2f, 朝向: %.2f", roll, pitch, yaw);

    double target_yaw = 90; // 目标朝向为90度
    double yaw_error = target_yaw - yaw;
    geometry_msgs::Twist vel_cmd;
    vel_cmd.angular.z = 0.01 * yaw_error; // 简单的比例控制
    vel_cmd.linear.x = 0.1; // 保持静止
    vel_pub.publish(vel_cmd);

}
int main(int argc, char** argv)
{
    setlocale(LC_ALL, "");
    // 初始化节点
    ros::init(argc, argv, "imu_node");
    ros::NodeHandle nh;
     ROS_INFO("imu_node 已启动，等待 IMU 数据...");
    // 创建发布者
    vel_pub = nh.advertise<geometry_msgs::Twist>("cmd_vel", 10);
    ros::Subscriber imu_sub = nh.subscribe("/imu/data",10,IMUcallback);
        
    ros::spin();
    return 0;
}