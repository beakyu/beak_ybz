#include <ros/ros.h>
#include <std_msgs/String.h>
#include <qq_msgs/carry.h>

void chao_callback(qq_msgs::carry msg)
{
    ROS_INFO("收到国驸马超的消息：");
    ROS_INFO("段位：%s", msg.grade.c_str());
    ROS_INFO("星级：%d", msg.star);
    ROS_INFO(msg.data.c_str());
    
}
void yao_callback(std_msgs::String msg)
{
    ROS_WARN(msg.data.c_str());
    
}
int main(int argc, char *argv[])
{
    setlocale(LC_ALL,"");
    ros::init(argc, argv, "ma_node");

    ros::NodeHandle nh;

    ros::Subscriber sub = nh.subscribe("kuai_lai_carry",10,chao_callback);
    ros::Subscriber sub_2 = nh.subscribe("gie_gie_qiu_c",10,yao_callback);
    while(ros::ok())
    {
        ros::spinOnce();
    }
    return 0;
}