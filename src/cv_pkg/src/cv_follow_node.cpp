#include <ros/ros.h>
#include <cv_bridge/cv_bridge.h>
#include <sensor_msgs/image_encodings.h>
#include <opencv2/opencv.hpp>   
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <geometry_msgs/Twist.h>

using namespace cv;
using namespace std;

// 全局参数
static int iLowH = 10;
static int iHighH = 40;
static int iLowS = 90;
static int iHighS = 255;
static int iLowV = 0;   
static int iHighV = 255;

ros::Publisher vel_pub;
geometry_msgs::Twist vel_msg;

// 控制参数
const float Kp_linear = 0.0015;         // 线速度系数 (针对Y轴像素差)
const float Kp_angular = 0.004;         // 角速度系数
const int turn_deadzone = 10;           // X轴死区
const int linear_deadzone = 10;         // Y轴死区
const int turn_priority_thresh = 80;    // 优先旋转阈值
const float linear_max = 0.25;
const float angular_max = 1.0;

void Cam_Rgb_Callback(const sensor_msgs::ImageConstPtr& msg)
{
    cv_bridge::CvImagePtr cv_ptr;
    try
    {
        cv_ptr = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8);
    }
    catch (cv_bridge::Exception& e)
    {
        ROS_ERROR("cv_bridge exception: %s", e.what());
        return;
    }

    Mat img_rgb = cv_ptr->image;
    Mat img_hsv, img_thresholded;

    // 1. 颜色空间转换
    cvtColor(img_rgb, img_hsv, COLOR_BGR2HSV);

    // 2. 颜色阈值分割
    inRange(img_hsv, Scalar(iLowH, iLowS, iLowV), Scalar(iHighH, iHighS, iHighV), img_thresholded);

    // 3. 形态学操作（去噪）
    // 先开运算去除背景噪点，再闭运算填充目标内部空洞
    Mat element = getStructuringElement(MORPH_RECT, Size(5, 5));
    morphologyEx(img_thresholded, img_thresholded, MORPH_OPEN, element);
    morphologyEx(img_thresholded, img_thresholded, MORPH_CLOSE, element);

    // 4. 使用 Moments 计算质心 (比双层for循环快很多且标准)
    Moments mu = moments(img_thresholded, true);
    double area = mu.m00; 

    // 降低面积阈值
    if (area > 100) 
    {
        // 计算质心
        int nCentroidX = (int)(mu.m10 / area);
        int nCentroidY = (int)(mu.m01 / area);

        // --- 绘制可视化 ---
        circle(img_rgb, Point(nCentroidX, nCentroidY), 5, Scalar(0, 255, 0), -1);
        Point line_begin = Point(img_rgb.cols / 2, img_rgb.rows / 2); // 画线起点改为图像绝对中心
        Point line_end = Point(nCentroidX, nCentroidY);
        line(img_rgb, line_begin, line_end, Scalar(255, 0, 0), 2);
        
        // --- 核心控制逻辑 (双轴对中) ---
        int center_x = img_rgb.cols / 2;
        int center_y = img_rgb.rows / 2; // 【新增】图像垂直中心

        int error_x = center_x - nCentroidX; // X轴偏差 (左右)
        int error_y = center_y - nCentroidY; // Y轴偏差 (前后) 
        // 逻辑：
        // 如果球在上方 (Y小, error_y > 0) -> 说明球远 -> 需要前进 (+linear.x)
        // 如果球在下方 (Y大, error_y < 0) -> 说明球近 -> 需要后退 (-linear.x)

        printf("目标坐标:(%d,%d) 偏差:(%d,%d)\n", nCentroidX, nCentroidY, error_x, error_y);

        // 1. 角速度控制
        if (abs(error_x) > turn_deadzone) {
            vel_msg.angular.z = Kp_angular * error_x; 
        } else {
            vel_msg.angular.z = 0;
        }

        // 2. 线速度控制 (Y轴对中策略)
        // 策略：如果车头还没对准(X偏差大)，先别急着前后跑，防止跟丢
        if (abs(error_x) > turn_priority_thresh)
        {
            vel_msg.linear.x = 0;
        }
        else
        {
            // X轴差不多准了，开始调整前后距离
            if (abs(error_y) > linear_deadzone) {
                vel_msg.linear.x = Kp_linear * error_y; 
            } else {
                vel_msg.linear.x = 0;
            }
        }

        // 3. 安全限幅
        if (vel_msg.linear.x > linear_max) vel_msg.linear.x = linear_max;
        if (vel_msg.linear.x < -linear_max) vel_msg.linear.x = -linear_max;
        if (vel_msg.angular.z > angular_max) vel_msg.angular.z = angular_max;
        if (vel_msg.angular.z < -angular_max) vel_msg.angular.z = -angular_max;
    }
    else
    {
        // 丢失目标，立即停车
        // 【修改】打印调试信息，方便知道当前检测到的面积是多少
        printf("丢失目标 (当前检测面积: %.0f)，停车搜寻...\n", area);
        vel_msg.linear.x = 0;
        vel_msg.angular.z = 0;
    }

    // 发布速度
    vel_pub.publish(vel_msg);

    // 显示图像
    imshow("View", img_rgb);
    imshow("Threshold", img_thresholded);
    waitKey(1);
}

int main(int argc, char** argv)
{
    ros::init(argc, argv, "cv_follow_node");
    ros::NodeHandle nh;
    ros::NodeHandle pnh("~"); // 私有句柄，用于获取参数

    // 参数获取：允许从launch文件配置，如果没配则使用默认值
    string image_topic;
    pnh.param<string>("image_topic", image_topic, "kinect2/qhd/image_color_rect");

    vel_pub = nh.advertise<geometry_msgs::Twist>("cmd_vel", 10);
    
    // 订阅话题
    ros::Subscriber image_sub = nh.subscribe(image_topic, 1, Cam_Rgb_Callback);

    // 创建调试窗口
    namedWindow("Control Panel", WINDOW_AUTOSIZE);
    createTrackbar("LowH", "Control Panel", &iLowH, 179);
    createTrackbar("HighH", "Control Panel", &iHighH, 179);
    createTrackbar("LowS", "Control Panel", &iLowS, 255);
    createTrackbar("HighS", "Control Panel", &iHighS, 255);
    createTrackbar("LowV", "Control Panel", &iLowV, 255);
    createTrackbar("HighV", "Control Panel", &iHighV, 255);

    ROS_INFO("Vision Follow Node Started. Listening on: %s", image_topic.c_str());

    ros::spin();
    return 0;
}