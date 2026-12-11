#pragma once
#include <opencv2/imgproc.hpp>
#include <opencv2/core/types.hpp>

namespace tracker {
    struct SceneStats {
        double brightness = 0.0;// parlaklık skoru
        double contrast = 0.0;// kontrast skoru
        double blur_score = 0.0; // bulanıklık skoru
    };
    struct EnhancementFlags {
        bool gamma_applied = false;
        bool clahe_applied = false;
        bool sharpen_applied = false;

        bool any() const {
            return gamma_applied || clahe_applied || sharpen_applied;
        }
    };
    //Neden hepsinde cift esik kullandım
    // diyelim ki esik tek bir sayı goruntu 69.9 ve 70.1 arasında gidip gelseydı
    //ön işleme her karede açılıp kapanıp açılıp kapanırdı (buna titreme / chattering denir).
    //Bu da hem görüntüde dalgalanmaya hem de kararsız süre/FPS sıçramalarına yol açar.
    //HİSTEREZİS(ÇİFT EŞİK) titremeyi önler
    struct PreprocessorConfig {
        cv::Size proxy_size{160, 120};// parlaklık kontrast ve bulanıklık ölçümlerini tam çözünürlüklü orn 1920x1080 goruntu yerıne 160 x 120 boyutuna küçültüp yapma hesap bittiginde atılır
        double brightness_enter = 70.0;
        double brightness_exit = 82.0;

        double contrast_enter = 35.0;
        double contrast_exit = 43.0;

        double blur_enter = 60.0;
        double blur_exit = 75.0;

        double gamma_value = 0.65; //gamma duzeltme katsayısı karanlık bölgeelri daha aydınlık görünür hale getirir
        double clahe_min_clip = 1.8; // clahe de clip limit , kontrastı ne kadar agresif arttıracağını belirler
        //degeri yukseldikce kontrast artısı guclenır ancak gürültü de artabilir bu yuzden bozulma hafıfse 1.8 nazık sınır yuksekse yanı cok karanlık veya pusluysa 3.5 e kadar cıkan daha guclu sınır
        double clahe_max_clip = 3.5;
        cv::Size clahe_tile_size{8, 8};// goruntunun yerel kontrast esitlenirken kac parcalık hucre ızgarasına bölünecegini belirtir daha kuck karolar daha yerel detay cıkarıır
        double sharpen_amount = 0.6;//unsharp masking (goruntunun bulanıklastırılmıs kopyasını cıkarıp kenar farkını orıjınale gerı ekleme teknıgı)isleminin şiddet katsayısıdır
        // 0.6 orta hafif bir keskınlestırme verır cok arttırılırsa gurultu ve kenarlarda yapay halo olusabılır
    };
    //TERİMLER
    // HALO: keskinleştirme veya yogun kontrast artırma uygulandıgında koyu ve acık bölgelerin birleştiği kenarların çevresinde oluşan ince yapay aydınlık veya karanlık şerit/parlama demektir.
    // CLAHE: kontrast sınırlı uyarlamalı histogram esitleme ,goruntunun farklı bölgelerindeki kontrastı kendi yerel ortamına göre artırıp detayları ortaya cıkaran bir goruntu isleme yöntemidir
    // Keskinleştirme:Kenar geçişlerindeki farkı doğrudan artırarak nesne sınırlarını daha net/diri gösterir

    //Sahne karanlıksa -> Gamma
    //Kontrast/detay düşükse -> CLAHE
    //Görüntü bulanıksa -> Keskinleştirme

    class AdaptivePreprocessor {
    public:
        explicit AdaptivePreprocessor(const PreprocessorConfig& config = PreprocessorConfig{});
        bool process(cv::Mat& frame, SceneStats& out_stats, EnhancementFlags& out_flags);

    private:
        void buildGammaLUT();// gamma düzeltmesi için 256 olası piksel değerinin karşılııgnı tek seferde hesaplayıp tablo haline getirir.Her karede bastan hesaplamak yerine bu tabloya bakar
        void analyzeScene(const cv::Mat& frame, SceneStats& stats);// gelen frame görüntüsünü küçültüp parlaklık, kontrats ve bulanıklık skorlarını ölçer ve sonucu stats içine yazar.
        void updateHysteresis(const SceneStats& stats);//ölçülen stats değerleirne bakarak düşük ışık düsük kontrats ve bulanıklık durumlarının acılıp kapanmasına karar verir

        PreprocessorConfig config_;//kurucu metodda verilen ayarların sınıf icinde saklanan kopyası
        cv::Ptr<cv::CLAHE> clahe_;// opencvnin clahe nesnesini tutan akıllı isaretci her karede sıfırdan clhae nesnesi uretmek yerıne bir kez olusturuo tekrar kullanmayı saglar
        cv::Mat gamma_lut_;//buildGammaLUT() ile hazırlanan 256 elemanlık gamma dönüsüm tablosunu tutan matris

        //bir oncekı karede hangi bozulmanın aktif olduugnu hatırlatır.
        bool low_light_active_ = false;
        bool low_contrast_active_ = false;
        bool blur_active_ = false;

        //normalde bir fonksiyon icinde her karede yeni matrisler acıp kapatmak bellekten sureklı yer isteyıp bırakmak zaman kaybına ve dalgalanmaya yol açabilir
        //bu matrisler sınıfın içinde bir kere tanımlanmıs hazır kaplar olarak tutuluyor
        cv::Mat proxy_bgr_;// kucultulmus renklı ve gri analız goruntusu icin hazır kaplar
        cv::Mat proxy_gray_;
        cv::Mat laplacian_;// bulanıklık kenar keskinligi ölcerken ara sonucu tutan matris
        cv::Mat lab_;
        std::vector<cv::Mat> lab_channels_;// renkli goruntuyu LAB renk uzyaına cevırıdıgnde( parlaklık,A ve B renk kanalları )kanalları tutmak icin kullanılan matris ve kanal listesi
        cv::Mat blurred_;// keskinlestirme yaparken bulanıklastırılmıs ara goruntuyu tutan amtris

    };
}







































