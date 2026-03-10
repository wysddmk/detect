#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>
#include <pcl_ros/point_cloud.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_types.h>
#include <pcl/common/transforms.h>
#include <pcl/features/normal_3d.h>
#include <pcl/search/kdtree.h>
#include <pcl/common/concatenate.h> 
#include<pcl/filters/statistical_outlier_removal.h>
#include<pcl/surface/mls.h>
#include <iostream>
#include <deque>
#include <utility>
#include "util.hpp"
#include <Eigen/Core>
#include <chrono>
#include<cmath>

#include <pcl/filters/voxel_grid.h>

#include <tf2_sensor_msgs/tf2_sensor_msgs.h>


using PointCloud = pcl::PointCloud<pcl::PointNormal>;

tr3d lidar2base, lidarinit2lidar;
std::shared_ptr<TF2Pack> tf2pack;

ros::Subscriber subLidar;
double selfRadius;
double setangle, min_height, max_height, radius_search;
int merge_size;
sensor_msgs::PointCloud2 output_msg;
std::deque<sensor_msgs::PointCloud2> pt_result;
ros::Publisher pub_result, pub_debug;
bool debug, StatisticalOutlierRemoval, use_mls, fast_lio;
std::deque<pcl::PointCloud<pcl::PointXYZ>::Ptr> cloud_buffer;




void publish_callback(const ros::TimerEvent&)
{
    if (!pt_result.empty()) {
        auto msg = pt_result.front();
        pub_result.publish(msg);
        // 删除已发布消息
        pt_result.pop_front();
    }
}

/*
void publish_debugpcl(const ros::TimerEvent&)
{
    sensor_msgs::PointCloud2 debugpcl;
    pcl::toROSMsg(*tmp1,debugpcl);
    debugpcl.header.frame_id = "base";
    pub_debug.publish(debugpcl);
    
}
*/

using PointVector = std::vector<pcl::PointXYZ>;
bool esti_plane(
    Eigen::Matrix<double, 4, 1> &pca_result, 
    const PointVector &point, 
    const double &threshold)
{
    const size_t input_num = point.size();
    assert(input_num >= 5);
    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(input_num, 3);
    Eigen::MatrixXd b = Eigen::MatrixXd::Zero(input_num, 1);
    b.setOnes();
    b *= -1.0f;
    for (int j = 0; j < input_num; j++)
    {
        A(j,0) = point[j].x;
        A(j,1) = point[j].y;
        A(j,2) = point[j].z;
    }

    Eigen::Matrix<double, 3, 1> normvec = A.colPivHouseholderQr().solve(b);

    double n = normvec.norm();
    pca_result(0) = normvec(0) / n;
    pca_result(1) = normvec(1) / n;
    pca_result(2) = normvec(2) / n;
    pca_result(3) = 1.0 / n;

    for (int j = 0; j < input_num; j++)
    {
        if (fabs(pca_result(0) * point[j].x + 
            pca_result(1) * point[j].y + 
            pca_result(2) * point[j].z + 
            pca_result(3)) > threshold)
        {
            return false;
        }
    }
    return true;
}


PointCloud::Ptr compute_norm_fastlio(pcl::PointCloud<pcl::PointXYZ>::Ptr pt_first)
{
    pcl::PointCloud<pcl::PointXYZ>::Ptr env = pt_first;
    pcl::PointCloud<pcl::PointXYZ>::Ptr target(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::PointCloud<pcl::PointNormal>::Ptr res(new pcl::PointCloud<pcl::PointNormal>);

    pcl::VoxelGrid<pcl::PointXYZ> vg;
    vg.setLeafSize(0.12, 0.12, 0.05);
    vg.setInputCloud(env);
    vg.filter(*target);

    constexpr int K = 15;

    pcl::KdTreeFLANN<pcl::PointXYZ> kdtree;
    kdtree.setInputCloud(env);
    std::vector<int> pointIdxKNNSearch(K);
    std::vector<float> pointKNNSquaredDistance(K);
    int neigbfail = 0;
    int estifail = 0;
    
    const size_t target_num = target->size();
    for(size_t i=0;i<target_num;i++)
    {
        const auto &pt = target->points[i];
        
        const int neighbor_cnt = kdtree.nearestKSearch(pt, K, 
            pointIdxKNNSearch, pointKNNSquaredDistance);
        
        std::vector<pcl::PointXYZ> ptvec(neighbor_cnt);
        for(int j=0;j<neighbor_cnt;j++)
        {
            ptvec[j] = env->points[pointIdxKNNSearch[j]];
        }
        if(neighbor_cnt >= 5)
        {
            Eigen::Vector4d result;
            if(esti_plane(result, ptvec, 0.05))
            {
                if(result(2) < 0)
                {
                    result = -result;
                }
                Eigen::Vector3d alpha = result.block<3,1>(0,0);
                pcl::PointNormal newpt;
                newpt.x = pt.x;
                newpt.y = pt.y;
                newpt.z = pt.z;
                newpt.normal_x = alpha.x();
                newpt.normal_y = alpha.y();
                newpt.normal_z = alpha.z();
                
                res->push_back(newpt);
            }
            else 
            {
                estifail++;
            }
            
        }
        else 
        {
            neigbfail ++;
        }
    }

    ROS_INFO("neibfail %d estifial %d  findal %d", neigbfail, estifail, res->size());
    return res;

}




PointCloud::Ptr compute_norm_vec(pcl::PointCloud<pcl::PointXYZ>::Ptr pt_first)
{   
    // 创建法线估计对象
    pcl::NormalEstimation<pcl::PointXYZ, pcl::Normal> ne;
    ne.setInputCloud(pt_first);
    

    //定义视点
    ne.setViewPoint(0.0, 0.0, 50.0);
    // 创建 KDTree 搜索对象并传入法线估计器
    pcl::search::KdTree<pcl::PointXYZ>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZ>());
    ne.setSearchMethod(tree);
    // 设置邻域搜索半径（也可以用 setKSearch）
    //ne.setRadiusSearch(radius_search);  //米为单位,不好用
    ne.setKSearch(12);
    // 输出：法线点云
    pcl::PointCloud<pcl::Normal>::Ptr normals(new pcl::PointCloud<pcl::Normal>());
    ne.compute(*normals);

    // 合并位置 + 法线信息
    pcl::PointCloud<pcl::PointNormal>::Ptr cloud_with_normals(new pcl::PointCloud<pcl::PointNormal>);
    pcl::concatenateFields(*pt_first, *normals, *cloud_with_normals);
    return cloud_with_normals;

}

pcl::PointCloud<pcl::PointXYZ>::Ptr norm_vec_computewithmsl(pcl::PointCloud<pcl::PointXYZ>::Ptr pt_first)
{
    pcl::MovingLeastSquares<pcl::PointXYZ, pcl::PointXYZ> mls;
    mls.setInputCloud(pt_first);

    // 设置搜索树
    pcl::search::KdTree<pcl::PointXYZ>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZ>);
    mls.setSearchMethod(tree);

    // 设置搜索邻域
    mls.setSearchRadius(0.4);  // 控制局部拟合的范围，越大越光滑

    // 设置为插值模式（生成新点）
    mls.setUpsamplingMethod(pcl::MovingLeastSquares<pcl::PointXYZ, pcl::PointXYZ>::SAMPLE_LOCAL_PLANE);

    

    // 设置采样半径：生成点时的影响半径
    mls.setUpsamplingRadius(0.09);

    // 设置采样步长：影响新点分布密度
    mls.setUpsamplingStepSize(0.07);

    // 设置拟合参数
    mls.setPolynomialFit(true);         // 使用多项式曲面拟合
    mls.setPolynomialOrder(2);          // 二阶曲面拟合（默认是2）
    mls.setComputeNormals(false);       // 不输出法向量

    // 输出平滑 + 插值后的点云
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_upsampled(new pcl::PointCloud<pcl::PointXYZ>);
    mls.process(*cloud_upsampled);

    return cloud_upsampled;
}

PointCloud::Ptr getPointCloudWithNormals(pcl::PointCloud<pcl::PointXYZ>::Ptr input, bool use_mls)
{
    if (use_mls)
    {
        pcl::PointCloud<pcl::PointXYZ>::Ptr tmp(new pcl::PointCloud<pcl::PointXYZ>());
        tmp = norm_vec_computewithmsl(input);  // 你自己写的 MLS 函数
        return compute_norm_fastlio(tmp);
    }
    else
        return compute_norm_vec(input);  // 原来的法线估计函数
}


double computeAngleWithPlane(const Eigen::Vector3d &v, const Eigen::Vector3d &planeNormal)
{
    double dot = v.normalized().dot(planeNormal.normalized());
    double angle_rad = std::acos(std::abs(dot));  // always get acute angle
    double angle_deg = angle_rad * 180.0/M_PI;
    return angle_deg;
}

void subscribePCL(const sensor_msgs::PointCloud2::ConstPtr msg_ros)    //接收的是lidar_init系下的点云以便于帧间累加
{
    pcl::PointCloud<pcl::PointXYZ>::Ptr msg(new pcl::PointCloud<pcl::PointXYZ>());
    pcl::fromROSMsg(*msg_ros,*msg);
    
    // 加入缓存
    cloud_buffer.push_back(msg);
    if(cloud_buffer.size() < merge_size) return;

     // 合并两帧
    pcl::PointCloud<pcl::PointXYZ>::Ptr merged(new pcl::PointCloud<pcl::PointXYZ>());
    for (auto& pc : cloud_buffer)
        *merged += *pc;
    cloud_buffer.clear();  // 清空缓存
    lidarinit2lidar = tf2pack->listenTransform("lidar","lidar_init");
    pcl::transformPointCloud(*merged,*msg,lidarinit2lidar.matrix());
    
    pcl::PointCloud<pcl::PointXYZ>::Ptr tmp1(new pcl::PointCloud<pcl::PointXYZ>);   //tmp1为第一次过滤筛选的点云
    for(const auto&pt : msg->points)    //第一次过滤非障碍物点云
    {
       
      Eigen::Vector3d tmp(pt.x,pt.y,pt.z);//lidar系
      
      const double lidarDisSQ = pt.x*pt.x+pt.y*pt.y+pt.z*pt.z;  //原始xyz为lidar系下的点（fastlio直接传过来的）
      if(lidarDisSQ < 0.15*0.15) continue;    //去除雷达半径0.15内的点（默认不可信）

      // const double lidarAlpha = atan2(z , sqrt(x*x+y*y)) /M_PI*180;
      tmp = lidar2base * tmp;
      const double disSQ = tmp.x()*tmp.x() + tmp.y()*tmp.y();
      if(disSQ < selfRadius*selfRadius) continue;    //过滤自车身范围内的点
      if(tmp.z() > 3.0) continue;
   
        pcl::PointXYZ shitpt(tmp.x(), tmp.y(), tmp.z());
        tmp1->points.emplace_back(shitpt);   //base系
    }
    
    
    if(debug)
    {
        sensor_msgs::PointCloud2 debugpcl;
        pcl::toROSMsg(*tmp1,debugpcl);
        debugpcl.header.frame_id = "base";
        debugpcl.header.stamp = msg_ros->header.stamp;
        pub_debug.publish(debugpcl);
    }
    
    //ROS_INFO("first filter finished");
    
    
    
    PointCloud::Ptr pt_norm = getPointCloudWithNormals(tmp1,use_mls);
    //ROS_INFO("normal compute finished");
    
    if(StatisticalOutlierRemoval)
    {
        pcl::StatisticalOutlierRemoval<pcl::PointNormal> sor;
        sor.setInputCloud(pt_norm);
        sor.setMeanK(8);           // 每个点考虑20个邻居
        sor.setStddevMulThresh(0.15); // 超出1倍标准差视为离群
        sor.filter(*pt_norm);
    }


    Eigen::Vector3d plannormal(0,0,1);

    PointCloud::Ptr filtered_cloud(new PointCloud());

    for(const auto& pt : pt_norm->points)   //第二次筛选（主要是为了上坡）(从base系下筛选)
    {
        
        Eigen::Vector3d normal(pt.normal_x, pt.normal_y, pt.normal_z);
        
        if (!normal.allFinite() || normal.norm() == 0)
        {
            // ROS_INFO("normal is not vaild");
            
            continue;
        }
        
        double angelwithplane = computeAngleWithPlane(normal,plannormal);
        if(angelwithplane <= setangle) 
        {
            // ROS_INFO("angle is %.2f, point at (%.2f, %.2f, %.2f)", angelwithplane, pt.x, pt.y, pt.z);
            continue;
        }

        filtered_cloud->points.emplace_back(pt); // 添加符合条件的点
        

    }
    
    pcl::toROSMsg(*filtered_cloud, output_msg);
    output_msg.header.stamp = msg_ros->header.stamp;
    output_msg.header.frame_id ="base"; 
    pt_result.emplace_back(output_msg);
    //ROS_INFO("ready to publish");
}


int main(int argc, char** argv) {
    ros::init(argc, argv, "obstacle_detection");
    ros::NodeHandle nh("~");
    
    // 初始化TF变换
    
    tf2pack = TF2Pack::newInstance();
    try {
        lidar2base = tf2pack->listenTransform("base", "lidar");
       
    } catch(const tf2::TransformException& e) {
        ROS_ERROR("TF Error %s", e.what());
        return -1;
    } catch(const std::exception& e) {
        ROS_ERROR("Error %s", e.what()); 
        return -1;
    }

    nh.param<double>("selfRadius", selfRadius, 0.34);
    nh.param<double>("setangle", setangle, 25.0);
    nh.param<double>("min_height", min_height, -0.2);
    nh.param<double>("max_height", max_height, 1.0);
    nh.param<double>("radius_search", radius_search, 0.35);
    nh.param<int>("merge_size", merge_size, 2);
    nh.param<bool>("debug", debug, 0);
    nh.param<bool>("StatisticalOutlierRemoval", StatisticalOutlierRemoval, 0);
    nh.param<bool>("use_mls", use_mls, 0);
    nh.param<bool>("fastlio", fast_lio, 0);
    
    // 初始化发布订阅
    pub_result = nh.advertise<sensor_msgs::PointCloud2>("/dection/PCL", 1000);
    pub_debug = nh.advertise<sensor_msgs::PointCloud2>("/depug/PCL", 1000);
    subLidar = ros::Subscriber(nh.subscribe<sensor_msgs::PointCloud2>("/cloud_registered", 2, subscribePCL));

    // 设置定时器
   
    ros::Timer publish_timer = nh.createTimer(ros::Duration(0.033), publish_callback);
   
    ROS_INFO("obstacle_detection_node started");
    ros::spin();

    return 0;
}













