#include <ros/ros.h>
#include <cv_bridge/cv_bridge.h>
#include <sensor_msgs/image_encodings.h>
#include <opencv2/opencv.hpp>   
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/objdetect/objdetect.hpp>

using namespace cv;
using namespace std;

// 全局变量
static CascadeClassifier face_cascade;
static Mat img_rgb;
static Mat frame_gray; // 修正拼写：fram -> frame
static vector<Rect> faces;

// 【修改点 1】将回调函数提取到 main 外面
void ImageCallback(const sensor_msgs::ImageConstPtr& msg)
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
    img_rgb = cv_ptr->image;
    
    // 转灰度图
    cvtColor(img_rgb, frame_gray, COLOR_BGR2GRAY);
    equalizeHist(frame_gray, frame_gray);

    // 检测人脸
    // 0 | CASCADE_SCALE_IMAGE 在 OpenCV 高版本中可能需要用 CASCADE_SCALE_IMAGE
    face_cascade.detectMultiScale(frame_gray, faces, 1.1, 3, 0 | CASCADE_SCALE_IMAGE, Size(30, 30));

    // 绘制结果
    for (size_t i = 0; i < faces.size(); i++)
    {
        rectangle(img_rgb, faces[i], Scalar(0, 255, 0), 2);
    }

    imshow("Face Detection", img_rgb);
    waitKey(1);
}

int main(int argc, char** argv)
{
    ros::init(argc, argv, "cv_face_detect_node");
    
    // 【建议】把创建窗口移到这里，防止回调未运行就操作窗口报错
    namedWindow("Face Detection", WINDOW_AUTOSIZE);

    std::string strLoadFile;
    const char* home = getenv("HOME");
    if(home == NULL) {
         ROS_ERROR("Environment variable HOME not set.");
         return -1;
    }

    strLoadFile = home;
    strLoadFile +="/catkin_ws";
    strLoadFile += "/src/cv_pkg/haarcascades/haarcascade_frontalface_default.xml";

    if (!face_cascade.load(strLoadFile)) {
        ROS_ERROR("Error loading face cascade from %s", strLoadFile.c_str());
        return -1;
    }
    ROS_INFO("Loaded face cascade successfully");

    ros::NodeHandle nh;
    
    // 【修改点 2】在这里直接传入函数名
    ros::Subscriber image_sub = nh.subscribe("kinect2/qhd/image_color_rect", 1, ImageCallback);

    ros::spin();

    return 0;
}