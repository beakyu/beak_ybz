#include <ros/ros.h>
#include <std_msgs/String.h>
#include <qq_msgs/carry.h>

int main(int argc, char *argv[])
{
   ros::init(argc, argv, "chao_node");
    printf("我的枪去而复返，你的生命有去无回!\n");

    ros::NodeHandle nh;
    ros::Publisher pub = nh.advertise<qq_msgs::carry>("kuai_lai_carry",10);//创建发布者对象，发布主题名为kuai_lai_carry，消息队列长度10
    ros::Rate loop_rate(10);//设置发布频率10Hz
    while (ros::ok())
    {
        printf("俺要刷屏了! \n");
        qq_msgs::carry msg;       //创建消息对象
        msg.grade= "王者";
        msg.star= 5;
        msg.data= "快来背我啊!";
        pub.publish(msg);//发布消息
        loop_rate.sleep();
    }
    return 0;
}