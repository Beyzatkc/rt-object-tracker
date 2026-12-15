#include "pid_controller.hpp"
#include <algorithm>
#include <cmath>

namespace tracker {
    PIDController::PIDController(const PIDConfig& config) : config_(config) {}

    void PIDController::reset() {
        integral_ = 0.0;
        prev_error_ = 0.0;
        first_run_ = true;//first_run_ = true yaparak bir sonraki compute() çağrısını "ilk çalışma gibi" ele alır. Hedef kilitlenmesi koptuğunda veya yeni bir hedefe geçildiğinde eski birikmiş hatanın sistemi yanlış yönlendirmesini önler.
    }

    double PIDController::compute(double error, double dt_sec) {
        if (dt_sec <= 1e-6) return 0.0;

        if (std::abs(error) < config_.deadband) {//hedef zaten merkeze yeterince yakın demektir.
            prev_error_ = 0.0;//Ayrıca prev_error_ = 0.0 yapılması, ölü bölgeden çıkıldığında bir önceki hatanın sıfırdan başlamasını sağlar. (Not: Burada integral_ sıfırlanmıyor; çok küçük kalıcı sapmalar için birikmiş integralin korunması istendiği için böyle bıraktık)
            return 0.0;//Bu durumda 0.0 döndürerek kutu/tespit gürültüsünden kaynaklanan ufak mikro titremelerin kontrol çıkışını sürekli oynatmasını engeller.
        }
         double p_term = config_.kp * error;
        //anlık hatayı kp kazancıyla carparhata ne kadar nuyukse oransal tepkı de o kadar guclu olur hedefe yaklastıkca buyuklugu azalır

        //Her adımda error * dt_sec kadar alan/birikim integral_ üzerine eklenir.
        //std::clamp(..., -config_.integral_limit, config_.integral_limit) ile integral değerinin [-integral_limit, +integral_limit] aralığında kalması sağlanır (anti-windup). Böylece uzun süreli hatalarda integral şişip hedef geçildikten sonra aşırı aşım yapmaz.
        integral_ = std::clamp(integral_ + error * dt_sec, -config_.integral_limit, config_.integral_limit);
        double i_term = config_.ki * integral_;

        //Hatanın zamana göre değişim hızını (Δerror / Δt) hesaplar: hatanın ne kadar hızlı büyüdüğünü veya ne kadar hızlı sıfıra yaklaştığını ölçer.
        //first_run_ ? 0.0 : ...: Kontrolcü ilk kez çalışıyorsa (veya reset() sonrası ilk adımdaysa) prev_error_ henüz anlamlı bir geçmiş değildir; bu yüzden derivative = 0.0 alınarak ilk karede ani sıçrama (derivative kick) engellenir.
        double derivative = first_run_ ? 0.0 : (error - prev_error_) / dt_sec;
        double d_term = config_.kd * derivative;

        prev_error_ = error;
        first_run_ = false;

        //p_term + i_term + d_term toplamı, std::clamp(..., -config_.max_output, config_.max_output) ile [-max_output, +max_output] aralığına sıkıştırılarak güvenli kontrol çıkışı olarak döndürülür.
        return std::clamp(p_term + i_term + d_term,
                          -config_.max_output, config_.max_output);
    }
}
