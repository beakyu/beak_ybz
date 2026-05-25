#include<ros/ros.h>
#include<geometry_msgs/Twist.h>

int main(int argc, char** argv)
{
    setlocale(LC_ALL, "");
    ros::init(argc, argv, "go_forward_node");
    ros::NodeHandle nh;
    ros::Publisher pub = nh.advertise<geometry_msgs::Twist>("cmd_vel", 10);
    ros::Rate rate(10); // 10 Hz

    geometry_msgs::Twist move_cmd;
    move_cmd.linear.x = 0.0; // Set forward speed to 0.5 m/s
    move_cmd.angular.z = 0; // No rotation

    while (ros::ok())
    {
        pub.publish(move_cmd);
        ROS_INFO("Moving forward at 0.5 m/s");
        rate.sleep();
        ros::spinOnce();
    }

    return 0;
}