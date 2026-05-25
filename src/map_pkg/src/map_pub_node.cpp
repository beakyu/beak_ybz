#include <ros/ros.h>
#include<nav_msgs/OccupancyGrid.h>

int main(int argc, char *argv[])
{
    ros::init(argc, argv, "map_pub_node");
    ros::NodeHandle nh;
    ros::Publisher map_pub = nh.advertise<nav_msgs::OccupancyGrid>("my_map",10);

    ros::Rate loop_rate(1);
    while(ros::ok())
    {
        nav_msgs::OccupancyGrid map_msg;
        map_msg.header.stamp = ros::Time::now();
        map_msg.header.frame_id = "map";
        map_msg.info.resolution = 0.5; // 每个栅格的大小为0.5米
        map_msg.info.width = 20;       // 地图宽度为20个栅格
        map_msg.info.height = 20;      // 地图高度为20个栅格
        map_msg.info.origin.position.x = 1.0;
        map_msg.info.origin.position.y = 0.0;
        map_msg.info.origin.position.z = 0.0;
        map_msg.info.origin.orientation.w = 1.0;

        // 填充地图数据，-1表示未知，0表示空闲，100表示占用
        map_msg.data.resize(map_msg.info.width * map_msg.info.height);
        for(int i=0; i<map_msg.info.width * map_msg.info.height; i++)
        {
            if(i % 5 == 0)
                map_msg.data[i] = 100; // 占用
            else
                map_msg.data[i] = 0;   // 空闲
        }

        map_pub.publish(map_msg);
        ROS_INFO("Published a new map.");
        loop_rate.sleep();
    }
    return 0;
}
