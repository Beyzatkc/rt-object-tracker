#include <iostream>
#include <chrono>
#include <opencv2/opencv.hpp>

int main() {
    // 0 genellikle dahili/varsayılan kamerayı açar.
    // Video dosyası denemek istersen: cv::VideoCapture cap("/home/beyza/test.mp4");
    cv::VideoCapture cap(0);

    if (!cap.isOpened()) {
        std::cerr << "Hata: Kamera veya video acilamadi!" << std::endl;
        return -1;
    }

    cv::Mat frame;
    auto oncekiZaman = std::chrono::steady_clock::now();

    while (true) {
        cap >> frame; // Kameradan yeni bir kare (frame) oku
        if (frame.empty()) {
            std::cout << "Goruntu akisi bitti veya kare bos geldi." << std::endl;
            break;
        }

        // Kare basina gecen sureyi olcup FPS hesapla
        auto simdikiZaman = std::chrono::steady_clock::now();
        double gecenSureMs = std::chrono::duration<double, std::milli>(simdikiZaman - oncekiZaman).count();
        oncekiZaman = simdikiZaman;

        double fps = (gecenSureMs > 0.0) ? (1000.0 / gecenSureMs) : 0.0;

        // Ekrana FPS bilgisini yazdir
        std::string fpsMetni = "FPS: " + std::to_string(static_cast<int>(fps));
        cv::putText(frame, fpsMetni, cv::Point(20, 40),
                    cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(0, 255, 0), 2);

        cv::imshow("RT Object Tracker - Camera Feed", frame);

        // 'q' tusuna basildiginda donguden cik
        if (cv::waitKey(1) == 'q') {
            break;
        }
    }

    cap.release();
    cv::destroyAllWindows();
    return 0;
}