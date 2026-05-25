#include "ros/ros.h"
#include "cv_bridge/cv_bridge.h"
#include "sensor_msgs/Image.h"
#include <opencv2/opencv.hpp>   
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/highgui/highgui.hpp>
using namespace cv;// 全局变量，方便回调函数访问
using namespace std;// 全局变量，方便回调函数访问
static int iLowH = 10;
static int iHighH = 40;
static int iLowS = 90;
static int iHighS = 255;
static int iLowV = 1;   
static int iHighV = 255;
void Cam_Rgb_Callback(const sensor_msgs::ImageConstPtr& msg)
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

    Mat img_hsv;
    cvtColor(img_rgb, img_hsv, COLOR_BGR2HSV); 
    vector<Mat> hsv_channels;
    split(img_hsv, hsv_channels);
    equalizeHist(hsv_channels[2], hsv_channels[2]);
    merge(hsv_channels, img_hsv);


    Mat img_thresholded;
    inRange(img_hsv, Scalar(iLowH, iLowS, iLowV), Scalar(iHighH, iHighS, iHighV), img_thresholded); 

    Mat element = getStructuringElement(MORPH_RECT, Size(5, 5));
    morphologyEx(img_thresholded, img_thresholded, MORPH_OPEN, element);
    morphologyEx(img_thresholded, img_thresholded, MORPH_CLOSE, element);
int nTargetx=0;
int nTargety=0;
int nPixelCount=0;
int nImgwidth=img_thresholded.cols;
int nImgheight=img_thresholded.rows;
int nImgArea=img_thresholded.channels();
for(int i=0;i<nImgheight;i++)
{
    uchar* pData=img_thresholded.ptr<uchar>(i);
    for(int j=0;j<nImgwidth;j++)
    {
        if(pData[j]>0)
        {
            nTargetx+=j;
            nTargety+=i;
            nPixelCount++;
        }
    }
}
if (nPixelCount>0)
{
    nTargetx=nTargetx/nPixelCount;
    nTargety=nTargety/nPixelCount;
    printf("质心坐标：(%d,%d) 点数：%d\n",nTargetx,nTargety,nPixelCount);
    Point line_begin=Point(nImgwidth/2,nImgheight);
    Point line_end=Point(nTargetx,nTargety);
    line(img_rgb,line_begin,line_end,Scalar(255,0,0));
    line_begin.x=nTargetx;
    line_begin.y=nTargety-10;

    line_end.x=nTargetx;
    line_end.y=nTargety+10;
    line(img_rgb,line_begin,line_end,Scalar(255,0,0));
 
}
else
{
    printf("未找到目标色块\n");
}

    imshow("Rgb", img_rgb);
    imshow("HSV Thresholded Image", img_hsv);
    imshow("Result Thresholded Image", img_thresholded);
    waitKey(5); // 添加一个小延时以确保图像窗口更新
}

int main(int argc, char** argv)
{
    ros::init(argc, argv, "cv_hsv_node");
    ros::NodeHandle nh;

    ros::Subscriber image_sub = nh.subscribe("/kinect2/qhd/image_color_rect", 1,Cam_Rgb_Callback);
 
    namedWindow("HSV Thresholded Image", cv::WINDOW_AUTOSIZE);
    createTrackbar("LowH", "HSV Thresholded Image", &iLowH, 179); //Hue (0 - 179)
    createTrackbar("HighH", "HSV Thresholded Image", &iHighH, 179);
    createTrackbar("LowS", "HSV Thresholded Image", &iLowS, 255); //Saturation (0 - 255)
    createTrackbar("HighS", "HSV Thresholded Image", &iHighS, 255);
    createTrackbar("LowV", "HSV Thresholded Image", &iLowV, 255); //Value (0 - 255)
    createTrackbar("HighV", "HSV Thresholded Image", &iHighV, 255); 
    namedWindow("Rgb");
    namedWindow("HSV Thresholded Image");
    namedWindow("Result Thresholded Image");
    ros::Rate loop_rate(30);
    while (ros::ok())
    {
        ros::spinOnce();
        loop_rate.sleep();
    }
    return 0;
}
