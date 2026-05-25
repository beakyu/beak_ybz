#include  <ros/ros.h>
int main(int argc, char **argv)
{
    setlocale(LC_ALL, "");
    ros::init(argc, argv, "test_node");
    ros::NodeHandle nh;
    ros::Rate rate(10); // 10 Hz
    while (ros::ok())
    {
            ROS_INFO("测试节点启动成功！");
            rate.sleep();
            ros::spinOnce();
    } 
    

    return 0;
}