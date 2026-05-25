#include <sweeper_controller/sweeper_controller.h>
#include <pluginlib/class_list_macros.hpp>
#include <cmath>

namespace sweeper_controller {

bool SweeperController::init(hardware_interface::RobotHW* robot_hw, ros::NodeHandle& root_nh, ros::NodeHandle& controller_nh) {
    // 1. 加载参数
    controller_nh.param("wheelbase", wheelbase_, 0.9);
    controller_nh.param("wheel_radius", wheel_radius_, 0.15);
    controller_nh.param("wheel_separation", wheel_separation_, 0.8);

    // 2. 获取硬件接口
    auto pos_hw = robot_hw->get<hardware_interface::PositionJointInterface>();
    auto vel_hw = robot_hw->get<hardware_interface::VelocityJointInterface>();

    if (!pos_hw || !vel_hw) {
        ROS_ERROR("SweeperController: Could not find required hardware interfaces!");
        return false;
    }

    try {
        steering_joint_ = pos_hw->getHandle("front_steer_joint");
        left_rear_joint_ = vel_hw->getHandle("rear_left_wheel_joint");
        right_rear_joint_ = vel_hw->getHandle("rear_right_wheel_joint");
    } catch (const std::exception& e) {
        ROS_ERROR_STREAM("SweeperController: Exception thrown during joint handles acquisition: " << e.what());
        return false;
    }

    // 3. 订阅指令
    sub_command_ = controller_nh.subscribe<geometry_msgs::Twist>("cmd_vel", 1, &SweeperController::cmdVelCallback, this);

    return true;
}

void SweeperController::update(const ros::Time& time, const ros::Duration& period) {
    // 读取实时指令
    geometry_msgs::Twist cmd = *(cmd_buffer_.readFromRT());
    double v = cmd.linear.x;
    double omega = cmd.angular.z;

    // --- 1. 计算前轮转向角 (Bicycle Model) ---
    // 设定 0.05m/s 的死区，防止静止时舵机震荡
    double steer_angle = (std::abs(v) < 0.05) ? 0.0 : std::atan2(wheelbase_ * omega, std::abs(v));

    // 约束转向角在 Xacro 限制的 [-0.785, 0.785] 内
    steer_angle = std::max(-0.785, std::min(0.785, steer_angle));

    // --- 2. 计算电子差速 (Electronic Differential) ---
    // 公式: v_L = v * (1 - (W * tan(phi) / 2L)), v_R = v * (1 + (W * tan(phi) / 2L))
    double diff_factor = (wheel_separation_ * std::tan(steer_angle)) / (2.0 * wheelbase_);
    
    double vel_left_linear  = v * (1.0 - diff_factor);
    double vel_right_linear = v * (1.0 + diff_factor);

    // --- 3. 写入硬件指令 ---
    steering_joint_.setCommand(steer_angle);
    left_rear_joint_.setCommand(vel_left_linear / wheel_radius_);
    right_rear_joint_.setCommand(vel_right_linear / wheel_radius_);
}

void SweeperController::cmdVelCallback(const geometry_msgs::TwistConstPtr& msg) {
    cmd_buffer_.writeFromNonRT(*msg);
}

void SweeperController::starting(const ros::Time& time) {
    geometry_msgs::Twist stop_cmd;
    cmd_buffer_.initRT(stop_cmd);
}

void SweeperController::stopping(const ros::Time& time) {
    steering_joint_.setCommand(0.0);
    left_rear_joint_.setCommand(0.0);
    right_rear_joint_.setCommand(0.0);
}

} // namespace

PLUGINLIB_EXPORT_CLASS(sweeper_controller::SweeperController, controller_interface::ControllerBase);