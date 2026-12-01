#pragma once
#include "types.hpp"
#include <string>
#include <fstream>

namespace tracker {
    class MetricsLogger {
        public:
            explicit MetricsLogger(const std::string& filepath) : file_(filepath) {
                if (file_.is_open()) {
                    file_ << "frame_id,preprocess_ms,inference_ms,postprocess_ms,total_ms,fps,gating_triggered\n";
                }
            }

            ~MetricsLogger() {
                if (file_.is_open()) {
                    file_.close();
                }
            }
            void log(const FrameMetrics& m) {
                if (!file_.is_open()) return;
                file_ << m.frame_id << ","
                      << m.preprocess_ms << ","
                      << m.inference_ms << ","
                      << m.postprocess_ms << ","
                      << m.total_ms << ","
                      << m.fps << ","
                      << m.gating_triggered << "\n";
            }


    private:
        std::ofstream file_;
    };

}
