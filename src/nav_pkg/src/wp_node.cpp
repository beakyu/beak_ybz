#include "ros/ros.h"
#include "std_msgs/String.h"
#include <vector>
#include <string>

// 全局变量，方便回调函数访问
ros::Publisher wp_pub;
std::vector<std::string> waypoint_list; // 存放任务列表
int current_index = 0; // 当前执行到第几个任务

void SendNextWaypoint()
{
    // 检查是否还有任务
    if(current_index >= waypoint_list.size())
    {
        ROS_INFO("所有航点任务已完成！收工！");
        return;
    }

    // 构建消息
    std_msgs::String msg;
    msg.data = waypoint_list[current_index];

    // 发送指令
    ROS_INFO("前往航点: %s", msg.data.c_str());
    wp_pub.publish(msg);
}

void NavResultCallback(const std_msgs::String::ConstPtr& msg)
{
    ROS_INFO("[调试] 收到导航状态: %s", msg->data.c_str());

    // 如果收到的结果是 "done"，说明上一个点到了
    if (msg->data == "done")
    {
        current_index++; 
        
        // 【修改 1】到达航点后，停车等待 3.0 秒（原为 1.0）
        ROS_INFO("到达航点，休息 3 秒...");
        ros::Duration(3.0).sleep(); 
        
        SendNextWaypoint(); 
    }
    // 【新增】如果收到失败或其他状态，也处理一下
    else 
    {
        ROS_WARN("导航未完成或暂停，状态为: %s", msg->data.c_str());
    }
}
int main(int argc, char** argv){
    ros::init(argc, argv, "wp_node");
    ros::NodeHandle nh;

    // 【关键修复】 必须把这些行加回来，否则列表是空的！
    // 这里的名字必须和你保存的航点名一致（例如 "1", "2", "3"）
    waypoint_list.push_back("1");
    waypoint_list.push_back("2");
    waypoint_list.push_back("3"); 
    waypoint_list.push_back("4");
    
    // 增加第三个参数 true，开启 Latching (锁定) 模式
    wp_pub = nh.advertise<std_msgs::String>("/waterplus/navi_waypoint", 10, true);
    
    ros::Subscriber wp_sub = nh.subscribe("/waterplus/navi_result", 10, NavResultCallback);

    // 稍微延时，确保连接（虽然开了 latching，延时一下更稳妥）
    ros::Duration(1.0).sleep();

    // 触发第一个任务
    SendNextWaypoint();

    ros::spin(); 

    return 0;
}