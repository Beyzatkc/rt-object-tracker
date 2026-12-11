#include "adaptive_preprocessor.hpp"

namespace tracker {
    AdaptivePreprocessor::AdaptivePreprocessor(const PreprocessorConfig& config)
        : config_(config),lab_channels_(3) {
        clahe_ = cv::createCLAHE(config_.clahe_min_clip, config_.clahe_tile_size);
        buildGammaLUT();
    }
    //Diyelim ki 1920x1080 bir karede 2.073.600 piksel var. Gama gerektiği her karede her piksele std::pow uygulamak yerine, bir kere bu 256 elemanlık tabloyu kurup OpenCV'nin cv::LUT(frame, gamma_lut_, frame) fonksiyonuyla tabloyu uygularsan iş çok daha hızlı biter.
    //cv::LUT(frame, gamma_lut_, frame) çağrısı, az önce buildGammaLUT() ile hazırladığın 256 elemanlık gama tablosunu (gamma_lut_) alıp tüm frame görüntüsüne tek seferde uygulayan hazır bir OpenCV fonksiyonudur.
    void AdaptivePreprocessor::buildGammaLUT() {
        gamma_lut_.create(1, 256, CV_8UC1);
        uchar* p = gamma_lut_.ptr<uchar>();
        //uchar (unsigned char), C++'ta 0–255 arası değer tutan 8 bitlik bayt tipidir
        for (int i = 0; i < 256; ++i) {
            double normalized = static_cast<double>(i) / 255.0;
            double corrected = std::pow(normalized, config_.gamma_value) * 255.0;
            p[i] = cv::saturate_cast<uchar>(corrected);
        }
    }

    void AdaptivePreprocessor::analyzeScene(const cv::Mat& frame, SceneStats& stats) {
        // goruntuyu kücültüp proxy_bgr alanına yazar INTER AREA pikselleri ortalayarak daha temız goruntu saglar
        cv::resize(frame, proxy_bgr_, config_.proxy_size, 0, 0, cv::INTER_AREA);
        cv::cvtColor(proxy_bgr_, proxy_gray_, cv::COLOR_BGR2GRAY);
        // goruntuyu BGR yerıne tek kanallı griye cevırır

        cv::Scalar mean, stddev;
        //proxy_gray icindeki piksellerin ortalamasını ve standart sapmaısnı tek seferde hesaplar
        cv::meanStdDev(proxy_gray_, mean, stddev);
        //ortalama parlaklık degerını statsbrightness icine kaydeder
        stats.brightness = mean[0];
        //piksellerin ortalamadan ne kadar saptıgını stats.contrast icine kaydeder.
        stats.contrast = stddev[0];

        cv::Laplacian(proxy_gray_, laplacian_, CV_64F);
        // goruntudeki kenar degisimlerini ölcen laplacıan fıltresını uygular
        cv::Scalar lap_mean, lap_std;
        cv::meanStdDev(laplacian_, lap_mean, lap_std);// laplacian sonucunun standart sapmasını hesaplar
        //karesini aalarak varyansı hesaplar kenarları keskınse yuksek bulanıksa bu deger kucuk cıkar
        stats.blur_score = lap_std[0] * lap_std[0];
    }

    void AdaptivePreprocessor::updateHysteresis(const SceneStats &stats) {
        // düsük ısık modu suan kapalıysa ve parlaklık degerın altına indiyse mod acılır
        if (!low_light_active_ && stats.brightness < config_.brightness_enter) {
            low_light_active_ = true;
            // mod suan acıksa ve parlaklık sınırın ustundeyse mod kapanır
        } else if (low_contrast_active_ && stats.brightness > config_.brightness_exit) {
            low_light_active_ = false;
        }// iki kosul da saglanmadıgı ıcın emvcut duurm değismez acıksa acık kapalıysa kapalı kalır

        if (!low_contrast_active_ && stats.contrast < config_.contrast_enter) {
            low_contrast_active_ = true;
        } else if (low_contrast_active_ && stats.contrast > config_.contrast_exit) {
            low_contrast_active_ = false;
        }

        if (!blur_active_ && stats.blur_score < config_.blur_enter) {
            blur_active_ = true;
        } else if (blur_active_ && stats.blur_score > config_.blur_exit) {
            blur_active_ = false;
        }
    }

    bool AdaptivePreprocessor::process(cv::Mat& frame, SceneStats& out_stats, EnhancementFlags& out_flags) {
        out_flags = EnhancementFlags{};
        if (frame.empty()) return false;

        analyzeScene(frame, out_stats);
        updateHysteresis(out_stats);

        if (!low_light_active_ && !low_contrast_active_ && !blur_active_) {
            return false;
        }

        if (low_light_active_) {
            cv::LUT(frame, gamma_lut_, frame);
            out_flags.gamma_applied = true;
        }

        if (low_light_active_ || low_contrast_active_) {
            //std clamp sayıyı 0.0 ile 1.0 arasına sıkıstırır kontrast ne kadar dusukse bu rakam o kadar artar
            double severity = std::clamp(
                (config_.contrast_exit - out_stats.contrast) / config_.contrast_exit,
                0.0, 1.0
                );
            //dynamic_clip, o anki sahne bozulmasının şiddetine (0.0 ile 1.0 arası severity sayısına) göre 1.8 ile 3.5 arasında kademeli olarak ayarlanmış o anki sınır değeridir.
            double dynamic_clip = config_.clahe_min_clip + severity * (config_.clahe_max_clip - config_.clahe_min_clip);
            //CLAHE aracının kontrast sınırını şu anki dynamic_clip değerine güncelle.Her karede sahnenin şiddetine göre bu sınırı güncelleriz ki hafif bozulmada görüntüyü gereksiz yere sertleştirmeyelim, ağır bozulmada ise daha güçlü kontrast açalım
            clahe_->setClipLimit(dynamic_clip);

            //BGR Yerşne Lab uzayına cevırır. L parlaklık a ve b renk bilgisi
            cv::cvtColor(frame, lab_, cv::COLOR_BGR2Lab);
            // split ile kanalları ayırırız sadece labchannels[0] yanı L parlaklık kanalı uzerıne Clahe uygularız boylece renk tonlaırnı bozmayız
            cv::split(lab_, lab_channels_);
            clahe_->apply(lab_channels_[0], lab_channels_[0]);
            // sonra merge ile kanallaır birlestırıp tekrar normal BGR goruntuusne ceviririz
            cv::merge(lab_channels_, lab_);
            cv::cvtColor(lab_, frame, cv::COLOR_Lab2BGR);

            out_flags.clahe_applied = true;
        }

        // frameın bulanık kpyasını cıkarıırız iki goruntuyu agırlıklı toplar cıkarırız sonucta net goruntuden bulanık fark uygulanmıs olur ve kenarlar daha belırgın hale gelır
        if (blur_active_) {
            cv::GaussianBlur(frame, blurred_, cv::Size(0,0),1.5);
            cv::addWeighted(frame, 1.0 + config_.sharpen_amount,blurred_,-config_.sharpen_amount,0.0,frame);
            out_flags.sharpen_applied = true;
        }

        return out_flags.any();
    }
}




































