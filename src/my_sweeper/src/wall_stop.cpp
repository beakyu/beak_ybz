#include <ros/ros.h>
#include <sensor_msgs/LaserScan.h>
#include <geometry_msgs/Twist.h>

// 全局发布者对象
ros::Publisher pub;
int count = 0;
// 回调函数
void lidarCallback(const sensor_msgs::LaserScan::ConstPtr& msg)
{
    // 1. 获取正前方的距离 (第180个数据)
    // 注意：在C++里我们要明确说 distance 是一个浮点数 (float)
    float distance = msg->ranges[180];
    ROS_INFO("前方距离: %.2f 米", distance);
    // 2. 创建速度对象
    geometry_msgs::Twist vel_cmd;
    if (count > 0) {
        count--;
        return;
    }
    // ==========================================
    // 🎯 挑战任务：请在这里把 Python 的逻辑翻译成 C++
    // Python逻辑回忆：
    // 如果 距离 < 0.5:
    //     停车 (linear.x = 0)
    //     旋转 (angular.z = 0.5)
    // 否则:
    //     直行 (linear.x = 0.5)
    //     不转 (angular.z = 0.0)
    // ==========================================

    // 请在下方写出你的 C++ 代码：
    if (distance < 1.5) {
        ROS_WARN("快撞墙了！停车！距离: %.2f", distance);
        vel_cmd.linear.x = 0.0;  // 填空：停车时速度是多少？
        vel_cmd.angular.z = 0.3;  // 填空：停车时速度是多少？
    }
    else {
        ROS_INFO("前方安全，前进... 距离: %.2f", distance);
        vel_cmd.linear.x = 0.05;  // 填空：前进时速度是多少？(比如 0.3)
        vel_cmd.angular.z = 0.0;  // 填空：前进时角速度是多少？
    }


    // ==========================================

    // 4. 发送指令
    pub.publish(vel_cmd);
}

int main(int argc, char **argv)
{
    setlocale(LC_ALL, "");
    // 初始化节点
    ros::init(argc, argv, "wall_stop_cpp_node");
    ros::NodeHandle nh;

    // 创建发布者和订阅者
    pub = nh.advertise<geometry_msgs::Twist>("/cmd_vel", 10);
    ros::Subscriber sub = nh.subscribe("/scan", 10, lidarCallback);

    // 循环等待回调
    ros::spin();

    return 0;
}