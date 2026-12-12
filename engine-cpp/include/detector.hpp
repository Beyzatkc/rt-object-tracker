#pragma once
#include "types.hpp"
#include <opencv2/opencv.hpp>
#include <vector>

namespace tracker {
    struct DetectorConfig {
        cv::Size input_size{640,640};//modelin bekledıgı giris goruntuusnun boyutlarıdır
        float conf_threshold = 0.25f;//modelin bir nesne icin urettıgı olasılık guven puanıdır 0.25 altındaysa o tespıt elenir
        float nms_iou_threshold = 0.45f;
        //NMS(Non-maximum supression)cakısma esigidir. Aynı nesnenin üstünde birden fazla benzer kutu çizildiğinde kutuların kesişim/ birleşim oranı(IoU) 0.45 üstündeyse en yüksek skorlu kutu kalır çakısan fazla kutular temizlenir
    };
    class IDetector {
    public:
        //virtual olduğunda önce OnnxDetector'ın(ınterfaceyı kulnana sınıf) yıkıcısı, sonra IDetector'ın yıkıcısı düzgün sırayla çalışır.
        virtual ~IDetector() = default;
        //karede bulunan tüm nesnelerin kutu/sınıf/güven bilgilerini tutatn dinamik liste(vektör).
        virtual std::vector<Detection> detect(const cv::Mat& frame) = 0;
    };
}