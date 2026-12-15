#pragma once
 namespace tracker {
     struct PIDConfig {
         double kp = 0.85;// ana tepki katsayısı
         double ki = 0.05;// birikmiş hatayı(integral) duzletme katsayısı kalıcı sapmayı sıfırlar
         double kd = 0.12;// hatanın zamana gore degısım hızına uygulanan fren katsayısı Görüntü kutusundaki küçük gürültüler türevi zıplatabileceğinden dikkatli ayarlanır.
         double deadband = 0.02;//hedef zaten merkeze cok yakınsa kamreanın mılımetrık titremelerle sureklı vızıldamasını önlemek icin cıkısı 0.0 yapar
         double integral_limit = 0.5;// hedef uzun sure gorunmezse veya sınırda kalırsa integralin kontrolsuz şişmesini engellemek icin biriken integral degerini sınırlar
         double max_output = 1.0;// çıkıs doyurma sınırı.Hesaplanan toplam PID komutunu -1 +1 normalıze aralıgına sıkıstırırı boylece sonraki kontrol katmanı her zaman öngorulebılır sınırlar ııcnde bir komut alır
     };

     class PIDController {
     public:
         explicit PIDController(const PIDConfig& config = PIDConfig{});

         double compute(double error, double dt_sec);
         void reset();

     private:
         PIDConfig config_;
         double integral_ = 0.0;//Zaman içinde biriken hata toplamı.
         double prev_error_ = 0.0;//Bir önceki adımdaki hata değeri
         bool first_run_ = true;// kontrolcu ilkkez çalıstırıldııgnda veya reset sonrası ilk adımda onckeı hata henuz anlamlı olmadıgı icin ilk karede turev sıcramasını önlemek amacıyla kullanılır
     };
 }

/*
 PID (Proportional–Integral–Derivative / Oransal–İntegral–Türevsel), bir sistemin mevcut durumunu hedeflediği duruma getirmek için ne kadar ve ne yönde tepki vermesi gerektiğini hesaplayan klasik ve çok yaygın bir kontrol algoritmasıdır.
 Görüntü işleme ve takip boru hattınızda (OnnxDetector $\rightarrow$ ByteTracker) şu an nesneyi görüp kutusunu ve yörüngesini tahmin ediyorsunuz. PID ise bu takip bilgisini alıp "kamerayı/platformu/hedefi nereye ve ne hızla çevirmeliyim?" sorusuna sayısal bir kontrol komutu üretir.

PID bu hatayı üç ayrı bileşenle yorumlar:

    P — Oransal (Proportional): "Şu an hedeften ne kadar uzaktayım?" Hata büyükse güçlü, hedefe yaklaştıkça daha yumuşak tepki verir. Tek başına bırakılırsa hedefe yaklaşırken sallanmaya veya küçük bir kalıcı hataya yol açabilir.

    I — İntegral (Integral): "Geçmişten beri biriken küçük ama inatçı hatalar var mı?" Zamanla biriken hatayı toplar; örneğin sistemde sürekli hafif bir sapma varsa bunu yavaş yavaş sıfırlamaya zorlar.

    D — Türevsel (Derivative): "Hata ne kadar hızlı değişiyor?" Hatanın değişim hızına bakar. Hedefe çok hızlı yaklaşıyorsan "fazla hızlı geliyorsun, frenle!" diyerek aşımı ve titremeyi sönümler.
 */