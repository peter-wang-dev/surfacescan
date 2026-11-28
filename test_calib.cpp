#include <gtest/gtest.h>
#include "test_alignment_frame.h"
#include "mapcoordinates.h"
import std;

namespace
{
	struct CachedTransform
	{
		double ox=0.0,oy=0.0,dx=0.0,dy=0.0,azimuth=0.0,radius=0.0;
		AlgoResult read() { return GetTransformParams(&ox,&oy,&dx,&dy,&azimuth,&radius); }
	};

	AlgoResult calibrate(ContourCalcParameter parameters,double notch_angle,double& angle,bool center=false)
	{
		auto result=center?BeginCenterCalculation(parameters):BeginContourCalculation(parameters);
		if(!result.IsSuccess) return result;
		for(double stage_angle:{180.0,45.0,315.0,notch_angle,225.0,135.0})
		{
			auto image=alignment_test::synthetic_contour_image(stage_angle,stage_angle==notch_angle);
			result=center?AddCenterCalculationImage(image.data,stage_angle):AddContourCalculationImage(image.data,stage_angle);
			if(!result.IsSuccess) return result;
		}
		double x=0.0,y=0.0;
		return center?EndCenterCalculation(&x,&y,&angle):EndContourCalculation(&x,&y,&angle);
	}

	void expect_conversion(double stage_x,double stage_y,double encoder,double expected_x,double expected_y,double tolerance=0.0)
	{
		double wafer_x=0.0,wafer_y=0.0;
		ConvertCoordinates(stage_x,stage_y,&wafer_x,&wafer_y,encoder);
		EXPECT_NEAR(wafer_x,expected_x,tolerance);
		EXPECT_NEAR(wafer_y,expected_y,tolerance);
	}
}

class CoordinateConversionTest: public ::testing::Test
{
protected:
	void SetUp() override
	{
		ASSERT_TRUE(Initialize().IsSuccess);
	}
	void TearDown() override
	{
		EXPECT_TRUE(Initialize().IsSuccess);
	}
};

TEST_F(CoordinateConversionTest,IdentityBeforeCalibration)
{
	CachedTransform t;
	EXPECT_FALSE(t.read().IsSuccess);
	expect_conversion(1.25,-4.5,67.0,1.25,-4.5);
	double unused=7.0;
	ConvertCoordinates(2.0,3.0,nullptr,&unused,0.0);
	EXPECT_DOUBLE_EQ(unused,7.0);
}

TEST_F(CoordinateConversionTest,ReportsEncoderZeroGeometryInCameraMillimeters)
{
	for(double pixel_size:{4.0,7.0})
	{
		SCOPED_TRACE(pixel_size);
		double angle=0.0;
		const auto p=alignment_test::synthetic_contour_parameters(pixel_size);
		const auto result=calibrate(p,450.0,angle);
		ASSERT_TRUE(result.IsSuccess)<<result.ErrorMessage;
		CachedTransform t;
		ASSERT_TRUE(t.read().IsSuccess);
		const double mm=pixel_size/1000.0;
		EXPECT_NEAR(t.ox,600.0*mm,2.0*mm);
		EXPECT_NEAR(t.oy,5770.0*mm,2.0*mm);
		EXPECT_NEAR(t.dx,14.0*mm,mm);
		EXPECT_NEAR(t.dy,9.0*mm,mm);
		EXPECT_DOUBLE_EQ(t.radius,p.WaferSize/2.0);
		EXPECT_NEAR(t.azimuth,360.0,0.1); // Raw notch encoder angle, not wrapped or offset by FeatureAngle.
		EXPECT_DOUBLE_EQ(t.azimuth,angle);
		EXPECT_FALSE(GetTransformParams(&t.ox,&t.oy,nullptr,&t.dy,&t.azimuth,&t.radius).IsSuccess);
	}
}

TEST_F(CoordinateConversionTest,RotatesEccentricityAndWaferAxesAtTheSuppliedEncoderAngle)
{
	auto parameters=alignment_test::synthetic_contour_parameters();
	double angle=0.0;
	auto result=calibrate(parameters,90.0,angle);
	ASSERT_TRUE(result.IsSuccess)<<result.ErrorMessage;
	expect_conversion(0.0,0.0,0.0,-0.036,0.056,0.004);
	expect_conversion(1.056,2.036,0.0,2.0,-1.0,0.006);
	expect_conversion(1.036,1.944,90.0,1.0,2.0,0.006);
	expect_conversion(1.036,1.944,-270.0,1.0,2.0,0.006);
	expect_conversion(2.0,3.0,std::numeric_limits<double>::quiet_NaN(),2.0,3.0);
	parameters.CameraMountAngle=90.0;
	result=calibrate(parameters,90.0,angle);
	ASSERT_TRUE(result.IsSuccess)<<result.ErrorMessage;
	expect_conversion(1.036,1.944,0.0,1.0,2.0,0.006);
	expect_conversion(-1.056,-0.036,90.0,0.0,-1.0,0.004);
}

TEST_F(CoordinateConversionTest,StitchedMapConvertsRawAxesAndMicrometersAtEncoderZero)
{
	auto point=calibration::stitched_to_wafer_um(1600.0,2400.0);
	EXPECT_DOUBLE_EQ(point.x,-2400.0);
	EXPECT_DOUBLE_EQ(point.y,-1600.0);
	double angle=0.0;
	const auto result=calibrate(alignment_test::synthetic_contour_parameters(),90.0,angle);
	ASSERT_TRUE(result.IsSuccess)<<result.ErrorMessage;
	point=calibration::stitched_to_wafer_um(1600.0,2400.0);
	EXPECT_NEAR(point.x,-1636.0,6.0);
	EXPECT_NEAR(point.y,2456.0,6.0);
}

TEST_F(CoordinateConversionTest,OnlyContourSuccessPublishesAndNewContourBeginOrInitializeInvalidates)
{
	auto p=alignment_test::synthetic_contour_parameters();
	double angle=0.0;
	CachedTransform t;
	ASSERT_TRUE(calibrate(p,90.0,angle,true).IsSuccess);
	EXPECT_FALSE(t.read().IsSuccess);
	ASSERT_TRUE(calibrate(p,90.0,angle).IsSuccess);
	ASSERT_TRUE(calibrate(p,270.0,angle,true).IsSuccess);
	ASSERT_TRUE(t.read().IsSuccess);
	EXPECT_NEAR(t.azimuth,0.0,0.1);
	ASSERT_TRUE(BeginContourCalculation(p).IsSuccess);
	EXPECT_FALSE(t.read().IsSuccess);
	expect_conversion(1.25,-4.5,0.0,1.25,-4.5);
	ASSERT_TRUE(calibrate(p,270.0,angle).IsSuccess);
	ASSERT_TRUE(t.read().IsSuccess);
	EXPECT_NEAR(t.azimuth,180.0,0.1);
	auto invalid=p;
	invalid.CameraMountAngle=std::numeric_limits<double>::quiet_NaN();
	EXPECT_FALSE(BeginContourCalculation(invalid).IsSuccess);
	EXPECT_FALSE(t.read().IsSuccess);
	ASSERT_TRUE(calibrate(p,90.0,angle).IsSuccess);
	ASSERT_TRUE(Initialize().IsSuccess);
	EXPECT_FALSE(t.read().IsSuccess);
	expect_conversion(1.25,-4.5,90.0,1.25,-4.5);
}

TEST_F(CoordinateConversionTest,FailedFitCannotPublishAndNullEndCannotReplaceAValidTransform)
{
	auto parameters=alignment_test::synthetic_contour_parameters();
	parameters.FixedRadiusPx=2.0*alignment_test::radius;
	double angle=1.0;
	auto result=calibrate(parameters,90.0,angle);
	ASSERT_FALSE(result.IsSuccess);
	EXPECT_STREQ(result.ErrorMessage,"Fit validation failed: radius or edge RMSE outside allowed range");
	CachedTransform t;
	EXPECT_FALSE(t.read().IsSuccess);
	expect_conversion(1.25,-4.5,30.0,1.25,-4.5);

	result=calibrate(alignment_test::synthetic_contour_parameters(),90.0,angle);
	ASSERT_TRUE(result.IsSuccess)<<result.ErrorMessage;
	ASSERT_TRUE(t.read().IsSuccess);
	EXPECT_FALSE(EndContourCalculation(nullptr,&t.oy,&angle).IsSuccess);
	CachedTransform after;
	ASSERT_TRUE(after.read().IsSuccess);
	EXPECT_DOUBLE_EQ(after.azimuth,t.azimuth);
	EXPECT_DOUBLE_EQ(after.dx,t.dx);
}
