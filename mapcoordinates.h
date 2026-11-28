#pragma once

#include <opencv2/core/types.hpp>
#include "algorithm.h"

namespace calibration
{
	inline cv::Point2d stitched_to_wafer_um(double column_um,double row_um)
	{
		cv::Point2d wafer_mm;
		//// The raw stitched image increases right/down; stage +X is up, stage +Y is left.
		//ConvertCoordinates(-row_um/1000.0,-column_um/1000.0,&wafer_mm.x,&wafer_mm.y,0.0);
		//In the raw stitched image, stage +X is down, stage +Y is right
		//ConvertCoordinates(row_um/1000.0,column_um/1000.0,&wafer_mm.x,&wafer_mm.y,0.0);
		ConvertCoordinates(column_um/1000.0,row_um/1000.0,&wafer_mm.x,&wafer_mm.y,0.0);
		return wafer_mm*1000.0;
	}
}
