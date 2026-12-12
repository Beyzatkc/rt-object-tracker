#pragma once

#include "detector.hpp"
#include <opencv2/dnn.hpp>
#include <string>

namespace tracker {
    // kameradan gelen goruntuyu en boy oranı korunarak kucultgunda kalan bosluklara dolgu(gri bant)eklenır bu teknige LETTERBOX denir
    //Modelin bulduğu tespit kutularını (Detection) tekrar orijinal kameradaki koordinatlara geri çevirmek için şu üç bilgiye ihtiyaç duyarız:
    struct LetterBoxInfo {
        float scale = 1.0f;//Orijinal görüntünün model boyutuna sığarken hangi çarpanla küçültüldüğünü (veya büyütüldüğünü) tutar.
        int pad_x = 0;//Yatayda (sol/sağ) eklenen dolgu piksel miktarıdır.
        int pad_y = 0;//Dikeyde (üst/alt) eklenen dolgu piksel miktarıdır.
    };
    class OnnxDetector : public IDetector {
    public:
        OnnxDetector(const std::string& model_path, const DetectorConfig& config = DetectorConfig{});
        std::vector<Detection> detect(const cv::Mat &frame) override;

    private:
        cv::Mat applyLetterBox(const cv::Mat &frame, LetterBoxInfo& info) const;
//ondaki const: Bu fonksiyonun OnnxDetector nesnesinin üye değişkenlerini değiştirmediğini garanti eder.
        DetectorConfig config_;
        cv::dnn::Net net_;
        // YUklenen ONNX sinir ağını bellekte tutan OpenCV DNN ağ nesnesiir
    };
}

//DNN = Deep Neural Networks Derin sinir ağları
//PyTorch, TensorFlow veya ONNX gibi araçlarla eğitilmiş hazır yapay zeka modellerini(örnegin YOLO gibi nesne tespit modellerini) C++ içinde yükleyip yeni görüntüler üzerinde çalıştırmanı sağlar.

//ONNX, Open Neural Networks Exchange açılımının kısaltmasııdr: farklı yapay zeka çerçeveleri arasında ortak bir model dosya formatıdır
//Diyelim ki modelini Python'da PyTorch ile eğittin, ama gerçek zamanlı takip uygulamanı C++ ve OpenCV ile koşuyorsun. Modeli .onnx formatına dışa aktardığında, C++ tarafındaki OnnxDetector bu dosyayı doğrudan okuyup çalıştırabilir.