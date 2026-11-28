#include "algorithm.h"
#include "calibcore.h"
#include <opencv2/calib3d.hpp>
import std;

void write_log(LogType level,const char* source,const char* message);

namespace
{
	constexpr double kPi=3.14159265358979323846;
	struct Session
	{
		ContourCalcParameter parameters{};
		std::vector<cv::Mat> images;
		std::vector<double> angles;
		std::array<double,9> camera_matrix{};
		std::vector<double> distortion;
		bool has_camera=false;
		bool ready=false;
	} center_session,contour_session;

	struct Transform
	{
		cv::Point2d origin,eccentricity;
		double azimuth=0.0,radius=0.0,mount=0.0;
	};
	std::optional<Transform> transform;

	cv::Point2d rotate(cv::Point2d point,double degrees)
	{
		const double t=std::remainder(degrees,360.0)*(kPi/180.0);
		const double c=std::cos(t),s=std::sin(t);
		return {c*point.x-s*point.y,s*point.x+c*point.y};
	}

	void bridge_log(const char* message)
	{
		write_log(LogType::Info,"joint_solve_v16",message);
	}
}

void reset_calibration_state()
{
	center_session={};
	contour_session={};
	transform.reset();
}

namespace
{
AlgoResult begin(Session& session,const ContourCalcParameter& parameters,const char* source)
{
	session={};
	if(parameters.ImageWidth<=0||parameters.ImageHeight<=0)
		return AlgoResult::Failure("Invalid image dimensions");
	if(!std::isfinite(parameters.PixelSize)||parameters.PixelSize<=0.0)
		return AlgoResult::Failure("PixelSize must be > 0 um/pixel");
	if(!std::isfinite(parameters.WaferSize)||parameters.WaferSize<=0.0)
		return AlgoResult::Failure("WaferSize must be > 0 mm");
	const double nominal_radius=parameters.WaferSize*500.0/parameters.PixelSize;
	if(!std::isfinite(nominal_radius)||nominal_radius<=0.0)
		return AlgoResult::Failure("Nominal radius is outside the supported numeric range");
	if(!std::isfinite(parameters.FeatureAngle))
		return AlgoResult::Failure("FeatureAngle must be finite");
	if(!std::isfinite(parameters.CameraMountAngle))
		return AlgoResult::Failure("CameraMountAngle must be finite");
	if(parameters.RoundnessHarmonics<0||parameters.RoundnessHarmonics>3)
		return AlgoResult::Failure("RoundnessHarmonics must be 0..3");
	if(!std::isfinite(parameters.FixedRadiusPx)||parameters.FixedRadiusPx<0.0)
		return AlgoResult::Failure("FixedRadiusPx must be >= 0");
	if(parameters.FrameWeightMode<ContourFrameWeightMode::None||parameters.FrameWeightMode>ContourFrameWeightMode::Density)
		return AlgoResult::Failure("FrameWeightMode must be 0..2");
	if(!std::isfinite(parameters.FrameWeightWindowDeg))
		return AlgoResult::Failure("FrameWeightWindowDeg must be finite");
	if(!std::isfinite(parameters.RadiusTolRatio)||parameters.RadiusTolRatio<0.0)
		return AlgoResult::Failure("RadiusTolRatio must be >= 0");
	if(!std::isfinite(parameters.SubpixelSearchPx)||!std::isfinite(parameters.SubpixelStepPx))
		return AlgoResult::Failure("Subpixel search and step must be finite");
	const double search=parameters.SubpixelSearchPx>0.0?parameters.SubpixelSearchPx:1.5;
	const double step=parameters.SubpixelStepPx>0.0?parameters.SubpixelStepPx:0.25;
	if(parameters.EnableSubpixel&&search/step>static_cast<double>((std::numeric_limits<int>::max()-1)/2))
		return AlgoResult::Failure("Subpixel search has too many samples");
	if(parameters.DistCoeffsCount<0||(!parameters.DistCoeffs&&parameters.DistCoeffsCount>0))
		return AlgoResult::Failure("Invalid distortion coefficient buffer");
	if(parameters.DistCoeffsCount!=0&&parameters.DistCoeffsCount!=4&&parameters.DistCoeffsCount!=5&&
		parameters.DistCoeffsCount!=8&&parameters.DistCoeffsCount!=12&&parameters.DistCoeffsCount!=14)
		return AlgoResult::Failure("DistCoeffsCount must be 0, 4, 5, 8, 12, or 14");
	if(parameters.CameraMatrix)
	{
		for(size_t i=0;i<9;++i)
			if(!std::isfinite(parameters.CameraMatrix[i])) return AlgoResult::Failure("CameraMatrix must be finite");
		if(parameters.CameraMatrix[0]<=0.0||parameters.CameraMatrix[4]<=0.0)
			return AlgoResult::Failure("CameraMatrix must have positive focal lengths");
	}
	for(int i=0;i<parameters.DistCoeffsCount;++i)
		if(!std::isfinite(parameters.DistCoeffs[i])) return AlgoResult::Failure("DistCoeffs must be finite");
	try
	{
		session.parameters=parameters;
		session.has_camera=parameters.CameraMatrix!=nullptr;
		if(session.has_camera) std::copy_n(parameters.CameraMatrix,9,session.camera_matrix.begin());
		if(parameters.DistCoeffsCount>0)
			session.distortion.assign(parameters.DistCoeffs,parameters.DistCoeffs+parameters.DistCoeffsCount);
		session.parameters.CameraMatrix=nullptr;
		session.parameters.DistCoeffs=nullptr;
		write_log(LogType::Info,source,"Adaptive alignment initialized");
		session.ready=true;
		return AlgoResult::Success();
	}
	catch(const std::exception& error)
	{
		session={};
		return AlgoResult::Failure(error.what());
	}
}
AlgoResult add(Session& session,const unsigned char* imageData,double stageAngle,const char* source)
{
	if(!session.ready) return AlgoResult::Failure("Call Begin before adding calibration images");
	if(!imageData) return AlgoResult::Failure("Image data is null");
	if(!std::isfinite(stageAngle)) return AlgoResult::Failure("Stage angle is not finite");
	try
	{
		const auto& parameters=session.parameters;
		cv::Mat view(parameters.ImageHeight,parameters.ImageWidth,CV_8UC1,const_cast<unsigned char*>(imageData));
		cv::Mat image=view.clone();
		if(session.has_camera&&!session.distortion.empty())
		{
			cv::Mat camera(3,3,CV_64F,session.camera_matrix.data());
			cv::Mat distortion(1,static_cast<int>(session.distortion.size()),CV_64F,session.distortion.data());
			try
			{
				cv::Mat undistorted;
				cv::undistort(image,undistorted,camera,distortion,camera);
				image=undistorted;
			}
			catch(const cv::Exception& error)
			{
				write_log(LogType::Warn,source,std::format("undistort skipped: {}",error.what()).c_str());
			}
		}
		session.images.push_back(std::move(image));
		try { session.angles.push_back(stageAngle); }
		catch(...) { session.images.pop_back(); throw; }
		write_log(LogType::Info,source,std::format("Added frame {}, {}x{}, stageAngle={} deg",
			session.images.size(),parameters.ImageWidth,parameters.ImageHeight,stageAngle).c_str());
		return AlgoResult::Success();
	}
	catch(const std::exception& error)
	{
		return AlgoResult::Failure(error.what());
	}
}
AlgoResult end(const Session& session,double* x,double* y,double* angle,bool contour)
{
	if(!x||!y||!angle) return AlgoResult::Failure("Output pointer is null");
	*x=*y=*angle=0.0;
	if(!session.ready) return AlgoResult::Failure(contour?"Call BeginContourCalculation before ending calculation":"Call BeginCenterCalculation before ending calculation");
	try
	{
		const auto& parameters=session.parameters;
		const size_t count=session.images.size();
		if(count<3) return AlgoResult::Failure("At least 3 frames are required");
		const double nominal=parameters.WaferSize*500.0/parameters.PixelSize;
		const double radius=parameters.FixedRadiusPx>0.0?parameters.FixedRadiusPx:nominal;
		if(std::abs(radius-nominal)>0.10*nominal) return AlgoResult::Failure("Fit validation failed: radius or edge RMSE outside allowed range");
		std::vector<calibration::FrameData> frames;
		std::vector<cv::Point2d> seeds;
		std::optional<cv::Point2d> valley;
		double notch_angle=0.0;
		std::set<double> distinct_angles;
		size_t points=0;
		for(size_t i=0;i<count;++i)
		{
			auto arc=calibration::measure_alignment_arc(session.images[i],parameters.EnableSubpixel!=0);
			if(arc.edges.size()<3) continue;
			const bool first_notch=!valley&&arc.notch.has_value();
			if(first_notch) { valley=arc.notch; notch_angle=session.angles[i]; }
			double cx=0.0,cy=0.0,r=0.0;
			if(!calibration::ls_fit_circle(arc.edges,cx,cy,r)||std::abs(r-radius)>parameters.RadiusTolRatio*radius)
			{
				// A shallow lower arc can look straight: seed the center one radius above its middle.
				const auto& middle=arc.edges[arc.edges.size()/2];
				cx=middle.x; cy=middle.y-radius;
			}
			if(parameters.EnableSubpixel)
				arc.edges=calibration::refine_edges_subpixel(session.images[i],arc.edges,cx,cy,parameters.SubpixelSearchPx,parameters.SubpixelStepPx);
			const double encoder=calibration::normalize_angle_360(session.angles[i]);
			distinct_angles.insert(encoder);
			points+=arc.edges.size();
			seeds.emplace_back(cx,cy);
			frames.push_back({encoder,std::move(arc.edges),first_notch});
		}
		if(!valley) return AlgoResult::Failure("Notch not found; check diagnostics");
		if(distinct_angles.size()<3) return AlgoResult::Failure("Need usable edges at three distinct stage angles");
		if(points<50) return AlgoResult::Failure("Too few edge points");
		double ox=0.0,oy=0.0,dx=0.0,dy=0.0,rmse=0.0;
		std::vector<double> coeffs;
		if(!calibration::joint_solve_v16(frames,0.0,radius,parameters.RoundnessHarmonics,seeds,std::vector<unsigned char>(seeds.size(),1),
			0.05,parameters.FrameWeightMode,parameters.FrameWeightWindowDeg,ox,oy,dx,dy,coeffs,rmse,bridge_log))
			return AlgoResult::Failure("Joint solve failed");
		const cv::Point2d wafer=cv::Point2d(ox,oy)+rotate({dx,dy},notch_angle);
		const double mm=parameters.PixelSize/1000.0;
		const cv::Point2d wafer_mm(wafer.x*mm,-wafer.y*mm);
		const Transform result={{ox*mm,-oy*mm},{dx*mm,-dy*mm},notch_angle+std::atan2(wafer.y-valley->y,valley->x-wafer.x)*180.0/kPi,
			radius*mm,parameters.CameraMountAngle};
		if(!std::isfinite(rmse)||rmse>10.0||!std::isfinite(wafer_mm.x)||!std::isfinite(wafer_mm.y)||
			!std::isfinite(result.origin.x)||!std::isfinite(result.origin.y)||!std::isfinite(result.eccentricity.x)||
			!std::isfinite(result.eccentricity.y)||!std::isfinite(result.azimuth)||!std::isfinite(result.radius))
			return AlgoResult::Failure("Fit validation failed: radius or edge RMSE outside allowed range");
		const auto point=contour?wafer_mm:result.origin;
		write_log(LogType::Info,contour?"EndContourCalculation":"EndCenterCalculation",
			std::format("Center=({},{}) mm, azimuth={} deg, radius={} mm, edge RMSE={} px",point.x,point.y,result.azimuth,result.radius,rmse).c_str());
		if(contour) transform=result;
		*x=point.x; *y=point.y; *angle=result.azimuth;
		return AlgoResult::Success();
	}
	catch(const std::exception& error)
	{
		return AlgoResult::Failure(error.what());
	}
}
}
AlgoResult BeginCenterCalculation(ContourCalcParameter parameters)
{
	return begin(center_session,parameters,"BeginCenterCalculation");
}
AlgoResult AddCenterCalculationImage(const unsigned char* imageData,double stageAngle)
{
	return add(center_session,imageData,stageAngle,"AddCenterCalculationImage");
}
AlgoResult EndCenterCalculation(double* dx,double* dy,double* angle)
{
	return end(center_session,dx,dy,angle,false);
}

AlgoResult BeginContourCalculation(ContourCalcParameter parameters)
{
	transform.reset();
	return begin(contour_session,parameters,"BeginContourCalculation");
}
AlgoResult AddContourCalculationImage(const unsigned char* imageData,double stageAngle)
{
	return add(contour_session,imageData,stageAngle,"AddContourCalculationImage");
}
AlgoResult EndContourCalculation(double* transX,double* transY,double* angle)
{
	return end(contour_session,transX,transY,angle,true);
}

void ConvertCoordinates(double X_stage,double Y_stage,double* X_wafer,double* Y_wafer,double stage_angle)
{
	if(!X_wafer||!Y_wafer) return;
	cv::Point2d point(X_stage,Y_stage);
	if(transform&&std::isfinite(X_stage)&&std::isfinite(Y_stage)&&std::isfinite(stage_angle))
	{
		const double a=std::remainder(stage_angle,360.0);
		point=rotate(rotate(point,transform->mount)-rotate(transform->eccentricity,-a),a-std::remainder(transform->azimuth,360.0)-90.0);
		//point=rotate(rotate(point,transform->mount)-rotate(transform->eccentricity,-a),a-std::remainder(transform->azimuth,360.0));
	}
	*X_wafer=point.x;
	*Y_wafer=point.y;
}

AlgoResult GetTransformParams(double* oxMm,double* oyMm,double* dxMm,double* dyMm,double* notchAzimuthDeg,double* waferRadiusMm)
{
	if(!oxMm||!oyMm||!dxMm||!dyMm||!notchAzimuthDeg||!waferRadiusMm)
		return AlgoResult::Failure("Output pointer is null");
	if(!transform) return AlgoResult::Failure("Run EndContourCalculation first");
	*oxMm=transform->origin.x;
	*oyMm=transform->origin.y;
	*dxMm=transform->eccentricity.x;
	*dyMm=transform->eccentricity.y;
	*notchAzimuthDeg=transform->azimuth;
	*waferRadiusMm=transform->radius;
	return AlgoResult::Success();
}
