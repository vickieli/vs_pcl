// vs_pcl.cpp : This file contains the 'main' function. Program execution begins and ends there.
//
#define EIGEN_MAX_ALIGN_BYTES 32
#define _CRT_SECURE_NO_WARNINGS 
#define _SILENCE_CXX17_ITERATOR_BASE_CLASS_DEPRECATION_WARNING
#include <iostream>
#include <sstream>

#include <pcl/PCLHeader.h>
#include <pcl/point_cloud.h>
#include <pcl/visualization/cloud_viewer.h>
#include <pcl/visualization/pcl_visualizer.h>
#include <pcl/io/pcd_io.h>
#include<pcl/point_types.h>

#include <pcl/filters/passthrough.h>
#include <pcl/filters/statistical_outlier_removal.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/ModelCoefficients.h>
#include <pcl/segmentation/sac_segmentation.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/segmentation/extract_clusters.h>
#include <pcl/search/kdtree.h>

#include <pcl/common/centroid.h>


#include <librealsense2/rs.hpp>
#include <opencv2/opencv.hpp>


int main()
{
    try {

        ///initialize realsense pipeline
        rs2::pipeline   pipe;
        rs2::config     cfg;
        cfg.enable_stream(RS2_STREAM_COLOR);
        cfg.enable_stream(RS2_STREAM_DEPTH);

        pipe.start(cfg);

        
        rs2::align align_to_color(RS2_STREAM_COLOR);

        //Define variables for method1 point cloud 
        rs2::pointcloud pc;
        rs2::points points;
     
        pcl::PointCloud<pcl::PointXYZRGB>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZRGB>);
        pcl::visualization::CloudViewer  viewer("3D Viewer");


        std::cout << "Camera started successfully." << std::endl;
        while (!viewer.wasStopped())
        {
            rs2::frameset frames = pipe.wait_for_frames();

            //align frames
            
            rs2::frameset aligned_frames = align_to_color.process(frames);

            rs2::depth_frame depth_frame = aligned_frames.get_depth_frame();
            rs2::video_frame color_frame = aligned_frames.get_color_frame();

            if (!depth_frame || !color_frame)
            {
                std::cout << "Failed to get frame." << std::endl;
                return -1;
            }
            //get size of color_frame and convert image to mat format
            int color_width = color_frame.get_width();
            int color_height = color_frame.get_height();
            
            cv::Mat colorImage(cv::Size(color_width, color_height), CV_8UC3, (void*)color_frame.get_data(), cv::Mat::AUTO_STEP);
            cv::cvtColor(colorImage, colorImage, cv::COLOR_RGB2BGR);
            
            //get size of depth_frame and convert image to mat format
            int depth_height = depth_frame.get_height();
            int depth_width = depth_frame.get_width();
            cv::Mat depthImage(cv::Size(depth_width, depth_height), CV_16U, (void*)depth_frame.get_data(), cv::Mat::AUTO_STEP);
            cv::cvtColor(depthImage, depthImage, cv::COLOR_RGB2BGR);
            cv::Mat depth8u, depth_colormap;
            depthImage.convertTo(depth8u, CV_8U, 255.0 / 4000);

            //display mat image.
            cv::applyColorMap(depth8u, depth_colormap, cv::COLORMAP_AUTUMN);
            cv::imshow("Color", colorImage);
            cv::imshow("Depth", depth_colormap);
            if (cv::waitKey(1) == 27)
                break;

            /*********************************************************/
            /*                                                       */
            /*                get points from realsense              */
            /*                                                       */
            /********************************************************
            //realsense point cloud 
            pc.map_to(color_frame);
            points = pc.calculate(depth_frame);

            //convet to pcl 
            cloud->width    = depth_width;
            cloud->height   = depth_height;
            cloud->is_dense = false;
            cloud->points.resize(depth_width* depth_height);

            const rs2::vertex* vertices = points.get_vertices();
            const rs2::texture_coordinate* tex_coords = points.get_texture_coordinates();

            std::cout << color_frame.get_profile().format() << std::endl;

            for (int y = 0; y < depth_height; y++)
            {
                for (int x = 0; x < depth_width; x++)
                {
                    int i = y * depth_width + x;
                    cloud->points[i].x = vertices[i].x;
                    cloud->points[i].y = vertices[i].y;
                    if (vertices[i].z <= 0.f)
                    {
                        cloud->points[i].x = std::numeric_limits<float>::quiet_NaN();
                        cloud->points[i].y = std::numeric_limits<float>::quiet_NaN();
                        cloud->points[i].z = std::numeric_limits<float>::quiet_NaN();
                        cloud->points[i].r = 0;
                        cloud->points[i].g = 0;
                        cloud->points[i].b = 0;
                        continue;
                    }

                    cloud->points[i].z = vertices[i].z;
                    
                    float u = tex_coords[i].u;
                    float v = tex_coords[i].v;
                    if (u < 0.f || u > 1.f || v < 0.f || v > 1.f) {
                        cloud->points[i].r = cloud->points[i].g = cloud->points[i].b = 0;
                        continue;
                    }

                    int cx = std::clamp(int(u * color_width + 0.5f),0, color_width - 1);
                    int cy = std::clamp(int(v * color_height + 0.5f),0, color_height - 1);

                    uint8_t* pixel = (uint8_t*)color_frame.get_data()
                        + cy * color_frame.get_stride_in_bytes()
                        + cx * 3;
                    cv::Vec3b color = colorImage.at<cv::Vec3b>(cy, cx);
                    cloud->points[i].r = pixel[0];
                    cloud->points[i].g = pixel[1];
                    cloud->points[i].b = pixel[2];
                   
                }
            }*/

            /*********************************************************/
            /*                                                       */
            /*                get points from depthmap               */
            /*                                                       */
            /*********************************************************/

            //convet to pcl
            cloud->clear();
            cloud->is_dense = false;
            
            //getting camera intrinsic parameters from the depth camera
            rs2::video_stream_profile depthProfile = depth_frame.get_profile().as<rs2::video_stream_profile>();
            rs2_intrinsics intrinsics = depthProfile.get_intrinsics();
            

            const uint8_t* colorData = reinterpret_cast<const uint8_t*>(color_frame.get_data());


            for (int v = 0; v < depth_height; v++)
            {
                for (int u = 0; u < depth_width; u++)
                {
                    int idx = v * depth_width + u;
                    

                    float Z = depth_frame.get_distance(u, v);
                    if (Z <= 0.f)
                        continue;               

                    pcl::PointXYZRGB pt;

                    //get the cordinates
                    pt.x = (u - intrinsics.ppx) * Z / intrinsics.fx;
                    pt.y = (v - intrinsics.ppy) * Z / intrinsics.fy;
                    pt.z = Z;

                    int cu = std::clamp(int(u * color_width / depth_width + 0.5f), 0, color_width - 1);
                    int cv = std::clamp(int(v * color_height/depth_height + 0.5f), 0, color_height - 1);
                    int colorIdx = (cv * color_width + cu) * 3;

                    if (colorIdx + 2 < color_width * color_height * 3)
                    {
                        pt.r = colorData[colorIdx];
                        pt.g = colorData[colorIdx + 1];
                        pt.b = colorData[colorIdx + 2];
                    }
                    else
                    {
                        pt.r = pt.g = pt.b = 0;
                    }

                    cloud->points.push_back(pt);
                }
            }
            
            cloud->width = static_cast<uint32_t>(cloud->points.size());
            cloud->height = 1;

            /*********************************************************/
            /*                                                       */
            /*                      preprocess                       */
            /*                                                       */
            /*********************************************************/
            
            //passThrough to Get ROI
            pcl::PointCloud<pcl::PointXYZRGB>::Ptr cloud_roi(new pcl::PointCloud<pcl::PointXYZRGB>);
            pcl::PassThrough<pcl::PointXYZRGB> pass;
            
            // Z oritation 0.5~1.2m
            pass.setInputCloud(cloud);
            pass.setFilterFieldName("z");     
            pass.setFilterLimits(0.3f, 0.8f);  
            pass.filter(*cloud_roi);

            //X oritation 
            pass.setInputCloud(cloud_roi);
            pass.setFilterFieldName("x");
            pass.setFilterLimits(-0.3f, 0.3f);
            pass.filter(*cloud_roi);

            //Y oritation 
            pass.setInputCloud(cloud_roi);
            pass.setFilterFieldName("y");
            pass.setFilterLimits(-0.3f, 0.3f);
            pass.filter(*cloud_roi);

            //downsample the point cloud to reduce the number of points
            pcl::PointCloud<pcl::PointXYZRGB>::Ptr cloud_downsampled(new pcl::PointCloud<pcl::PointXYZRGB>);
            pcl::VoxelGrid<pcl::PointXYZRGB> vox;
            vox.setInputCloud(cloud_roi);
            vox.setLeafSize(0.004f, 0.004f, 0.004f); 
            vox.filter(*cloud_downsampled);

            //noise removal
            pcl::PointCloud<pcl::PointXYZRGB>::Ptr cloud_denoised(new pcl::PointCloud<pcl::PointXYZRGB>);
            pcl::StatisticalOutlierRemoval<pcl::PointXYZRGB> sor;
            sor.setInputCloud(cloud_downsampled);
            sor.setStddevMulThresh(1.5);
            sor.setMeanK(25);
            sor.filter(*cloud_denoised);
            
            //plane segmentation

            pcl::SACSegmentation<pcl::PointXYZRGB> seg;
            pcl::PointIndices::Ptr inliers(new pcl::PointIndices);
            pcl::ModelCoefficients::Ptr coefficients(new pcl::ModelCoefficients);

            seg.setOptimizeCoefficients(true);
            seg.setInputCloud(cloud_denoised);
            seg.setModelType(pcl::SACMODEL_PLANE);
            seg.setMethodType(pcl::SAC_RANSAC);
            seg.setDistanceThreshold(0.01);
            seg.segment(*inliers, *coefficients);

            if (inliers->indices.empty())
            {
                std::cout << "No plane found." << std::endl;
                continue;
            }

            // extract plane points
            pcl::PointCloud<pcl::PointXYZRGB>::Ptr cloud_objects(new pcl::PointCloud<pcl::PointXYZRGB>);
            pcl::ExtractIndices<pcl::PointXYZRGB> extract;
            extract.setInputCloud(cloud_denoised);
            extract.setIndices(inliers);
            extract.setNegative(true);
            extract.filter(*cloud_objects);

            // Perform Euclidean clustering on the object point cloud to segment individual objects using a KdTree for efficient nearest neighbor search
            pcl::search::KdTree<pcl::PointXYZRGB>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZRGB>);
            tree->setInputCloud(cloud_objects);

            std::vector<pcl::PointIndices> cluster_indices;

            pcl::EuclideanClusterExtraction<pcl::PointXYZRGB> ec;
            ec.setClusterTolerance(0.01); 
            ec.setMinClusterSize(300);
            ec.setMaxClusterSize(25000);
            ec.setSearchMethod(tree);
            ec.setInputCloud(cloud_objects);
            ec.extract(cluster_indices);

            int cluster_id = 0;

            for (const auto& indices : cluster_indices)
            {
                pcl::PointCloud<pcl::PointXYZRGB>::Ptr cluster(new pcl::PointCloud<pcl::PointXYZRGB>);

                for (int idx : indices.indices)
                    cluster->points.push_back(cloud_objects->points[idx]);

                cluster->width = cluster->points.size();
                cluster->height = 1;
                cluster->is_dense = true;

                Eigen::Vector4f centroid;
                pcl::compute3DCentroid(*cloud_objects, indices, centroid);
                std::cout << "Centroid: " << centroid.transpose() << std::endl;

                std::cout << "Cluster " << cluster_id++
                    << " size: " << cluster->size() << std::endl;
            }

            viewer.showCloud(cloud_objects);
        }
  
    }
    catch (const rs2::error& e)
    {
        std::cerr << "RealSense error calling " << e.get_failed_function() << "(" << e.get_failed_args() << "):\n    " << e.what() << std::endl;
        return EXIT_FAILURE;
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << std::endl;
        return EXIT_FAILURE;
    }
    
    return 0;
}
