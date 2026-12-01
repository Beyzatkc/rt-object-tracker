#include "video_source.hpp"

namespace tracker {
   VideoSource::VideoSource(int camera_index) {
      cap_.open(camera_index);
   }
   VideoSource::VideoSource(const std::string& video_path){
      cap_.open(video_path);
   }
   VideoSource::~VideoSource() {
      if (cap_.isOpened()) {
         cap_.release();
      }
   }
   bool VideoSource::isOpened() const {
      return cap_.isOpened();
   }

   bool VideoSource::readFrame(cv::Mat &frame) {
      return cap_.read(frame) && !frame.empty();
   }

   cv::Size VideoSource::getFrameSize() const {
      return {
         static_cast<int>(cap_.get(cv::CAP_PROP_FRAME_WIDTH)),
         static_cast<int>(cap_.get(cv::CAP_PROP_FRAME_HEIGHT)),
      };
   }
}
