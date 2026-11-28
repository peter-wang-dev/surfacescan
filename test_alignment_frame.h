#pragma once

#include <algorithm>
#include <cmath>
#include <numbers>
#include <opencv2/core.hpp>
#include "algorithm.h"

namespace alignment_test
{
	inline constexpr int width=1200,height=320;
	inline constexpr double radius=6000.0,ox=600.0,oy=-5770.0,dx=14.0,dy=-9.0;

	inline ContourCalcParameter synthetic_contour_parameters(double pixel_size=4.0)
	{
		return {2.0*radius*pixel_size/1000.0,ContourFeature::Notch,17.0,height,width,pixel_size,SearchDirection::TopToBottom,128};
	}

	// A cropped view of the lower rim. The notch tip lies directly below the wafer center.
	inline cv::Mat synthetic_contour_image(double stage_angle,bool notch)
	{
		const double t=stage_angle*std::numbers::pi/180.0;
		const double cx=ox+dx*std::cos(t)-dy*std::sin(t),cy=oy+dx*std::sin(t)+dy*std::cos(t);
		cv::Mat image(height,width,CV_8UC1,cv::Scalar(0));
		for(int x=0;x<width;++x)
		{
			const double u=x-cx;
			double edge=cy+std::sqrt(radius*radius-u*u);
			if(notch) edge-=std::max(0.0,140.0-0.55*std::abs(u));
			const int row=static_cast<int>(std::floor(edge+0.5));
			image.col(x).rowRange(0,row).setTo(255);
			image.at<unsigned char>(row,x)=cv::saturate_cast<unsigned char>(255.0*(edge+0.5-row));
		}
		return image;
	}
}
