# Deney Günlüğü — Zorlu Görsel Koşullarda Gerçek Zamanlı Çoklu Nesne Takibi

- **Proje:** `rt-object-tracker` (Monorepo: `engine-cpp`, `training-python`, `docs`)
- **Geliştirici Ekip:** Emrullah Uygun & Beyza Nur Takça
- **Hedef Uç Donanım:** NVIDIA GeForce RTX 3050 Ti (4 GB VRAM) — Gerçek zamanlı hedef: 60+ FPS (< 16.6 ms toplam kare süresi)
- **Eğitim Ortamı:** Google Colab (NVIDIA Tesla T4, ~15 GB VRAM)
- **Arayüz Sözleşmesi:** Giriş `[1, 3, 640, 640]` RGB (`pixel / 255.0`), Çıkış `[1, 6, 8400]` (`[cx, cy, w, h]` + 2 sınıf), Sınıflar: `0: uav`, `1: bird`

---

## 1. Veri Seti Kaynakları ve Birleştirme (`datasets/uav_bird_merged`)

Ham arşivlere dokunulmadan kopyaları üzerinden iki Roboflow YOLOv11 nesne tespiti veri seti tek bir ortak şemada (`0: uav`, `1: bird`) birleştirildi:

- **Kaynak 1 — UAV (`0: uav`):**
  - **Kaynak:** Roboflow Universe (`detectron2pierrel-sbgmk/flying-bird-xqws0` değil, `yogith-nams8/anti-uav-s8wri` — sürüm `1`, lisans `CC BY 4.0`)
  - **Bağlantı:** `https://universe.roboflow.com/yogith-nams8/anti-uav-s8wri/dataset/1`
  - **Adetler:** 15.591 train (15.715 kutu), 2.599 val (2.619 kutu), 1.659 test (1.704 kutu) — toplam **19.849 görsel / 20.038 kutu**.

- **Kaynak 2 — Bird (`1: bird`):**
  - **Kaynak:** Roboflow Universe (`detectron2pierrel-sbgmk/flying-bird-xqws0` — sürüm `1`, lisans `CC BY 4.0`)
  - **Bağlantı:** `https://universe.roboflow.com/detectron2pierrel-sbgmk/flying-bird-xqws0/dataset/1`
  - **Adetler:** 3.617 train (28.349 kutu), 156 val (1.971 kutu), 85 test (911 kutu) — toplam **3.858 görsel / 31.231 kutu**.

- **Birleştirilmiş Toplam:** 19.208 train, 2.755 val, 1.744 test görseli (**23.707 görsel**). Görsel sayısında İHA tarafı (~5,14 kat) daha yoğun iken, kuş sahnelerindeki sürü/çoklu nesne yapısı nedeniyle toplam etiket kutusu sayısında kuş sınıfı daha yüksektir.
- **Takip Edilecek Veri Seti Notları:** Kuş sınıfının `val` (156 görsel) ve `test` (85 görsel) örnek sayısının görece dar olması, ilk baseline sonuçlarından sonra bölünme dengesi ve `640` vs `960` çözünürlük karşılaştırmasında ayrıca değerlendirilecektir.

---

## 2. Deney Koşuları

### Koşu 001 — `uav_bird_640_n_ep50` (İlk Baseline Model)
- **Durum:** Google Colab (Tesla T4) üzerinde eğitim devam ediyor
- **Temel Model:** `yolo11n.pt`
- **Giriş Çözünürlüğü (`imgsz`):** `640`
- **Epoch / Batch / Seed:** `50` / `32` / `42`
- **Öne Çıkan Parametreler:** `optimizer="auto"`, `patience=15`, `close_mosaic=10`, `amp=True`
- **Kaydedilen Metrikler:** Genel ve sınıf bazlı (`uav`, `bird`) `Precision`, `Recall`, `F1-Score`, `mAP@0.5`, `mAP@0.5:0.95`, son epoch kayıp değerleri (`box_loss`, `cls_loss`, `dfl_loss`), parametre sayısı, `GFLOPs` ve `preprocess / inference / postprocess` süreleri (ms).

#### Gözlemler ve Sonuçlar
- **Eğitim ve Doğrulama Özeti:** `yolo11n` (`640x640`, `batch=32`, `seed=42`, `50` epoch) modeli birleştirilmiş `val` kümesinde (2.755 görsel, 4.590 kutu; `max_det=444`) **0,8280 Precision**, **0,6990 Recall**, **0,7581 F1-Score**, **0,7417 mAP@0.5** ve **0,3952 mAP@0.5:0.95** değerlerine ulaştı.
- **Sınıf Bazlı Performans:** İHA sınıfı (`0: uav`, 2.599 görsel / 2.619 kutu) **0,9029 mAP@0.5** ve **0,5846 mAP@0.5:0.95** (`F1 = 0,9002`) ile güçlü bir başlangıç tabanı sundu. Kuş sınıfı (`1: bird`, 156 görsel / 1.971 kutu) **0,5804 mAP@0.5** ve **0,2057 mAP@0.5:0.95** (`F1 = 0,6117`, `Recall = 0,5332`) seviyesinde kaldı; yoğun sürü sahneleri, küçük nesne boyutu ve sınırlı `val` görsel adedi (`156`) kutu hassasiyetini baskılayan başlıca etkenlerdir.
- **Hız ve Çıktılar:** Tesla T4 doğrulamasında görsel başına `0,7 ms` ön işleme, `3,8 ms` çıkarım ve `0,9 ms` son işleme (`5,4 ms` toplam) ölçüldü. Metrikler `paper_metrics/uav_bird_640_n_ep50_metrics.json` ve `.csv` olarak kaydedildi; ağırlıklar ve çıktılar Drive yedeğine alındı.