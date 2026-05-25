#include "ros/ros.h"
#include "cv_bridge/cv_bridge.h"
#include "sensor_msgs/image_encodings.h"
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/highgui/highgui.hpp>

using namespace cv;// 全局变量，方便回调函数访问

void Cam_RGB_Callback(const sensor_msgs::ImageConstPtr& msg)
{
    cv_bridge::CvImagePtr cv_ptr; // 转换指针
    try
    {
        cv_ptr = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8);  // 转换为 OpenCV 格式
    }
    catch (cv_bridge::Exception& e)
    {
        ROS_ERROR("cv_bridge exception: %s", e.what());
        return;
    }
    Mat img_rgb = cv_ptr->image;
    // 显示图像
    imshow("RGB", img_rgb);
    waitKey(1); // 添加一个小延时以确保图像窗口更新
}

int main(int argc, char** argv){
    ros::init(argc, argv, "cv_image_node");
    ros::NodeHandle nh;

    ros::Subscriber image_sub = nh.subscribe("/kinect2/qhd/image_color_rect", 1,Cam_RGB_Callback);
    // 创建一个窗口用于显示图像
    cv::namedWindow("RGB", cv::WINDOW_AUTOSIZE);

    ros::spin();
    cv::destroyWindow("RGB");
    return 0;
}