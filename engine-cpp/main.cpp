#include <iostream>
#include <opencv2/opencv.hpp>

int main() {
    std::cout << "OpenCV Surumu: " << CV_VERSION << std::endl;

    // 400x600 boyutunda siyah bir test görseli oluştur
    cv::Mat testGoruntusu = cv::Mat::zeros(400, 600, CV_8UC3);
    cv::putText(testGoruntusu, "OpenCV Hazir!", cv::Point(150, 200),
                cv::FONT_HERSHEY_SIMPLEX, 1.2, cv::Scalar(0, 255, 0), 2);

    cv::imshow("Test Penceresi", testGoruntusu);
    cv::waitKey(0); // Bir tuşa basılana kadar pencereyi açık tut
    return 0;
}