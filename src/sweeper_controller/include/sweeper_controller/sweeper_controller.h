#ifndef SWEEPER_CONTROLLER_H
#define SWEEPER_CONTROLLER_H

#include <ros/node_handle.h>
#include <geometry_msgs/Twist.h>
#include <hardware_interface/joint_command_interface.h>
#include <controller_interface/controller.h>
#include <realtime_tools/realtime_buffer.h>

namespace sweeper_controller {

class SweeperController : public controller_interface::Controller<hardware_interface::RobotHW> {
public:
    SweeperController() : wheelbase_(0.9), wheel_radius_(0.15), wheel_separation_(0.8) {}

    bool init(hardware_interface::RobotHW* robot_hw, ros::NodeHandle& root_nh, ros::NodeHandle& controller_nh) override;
    void update(const ros::Time& time, const ros::Duration& period) override;
    void starting(const ros::Time& time) override;
    void stopping(const ros::Time& time) override;

private:
    // 硬件句柄
    hardware_interface::JointHandle steering_joint_;      // 位置接口 (转向)
    hardware_interface::JointHandle left_rear_joint_;     // 速度接口 (左驱)
    hardware_interface::JointHandle right_rear_joint_;    // 速度接口 (右驱)

    // 实时指令缓冲区与订阅者
    realtime_tools::RealtimeBuffer<geometry_msgs::Twist> cmd_buffer_;
    ros::Subscriber sub_command_;
    void cmdVelCallback(const geometry_msgs::TwistConstPtr& msg);

    // 物理参数
    double wheelbase_;
    double wheel_radius_;
    double wheel_separation_;
};

} // namespace
#endif