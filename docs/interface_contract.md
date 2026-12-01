# Interface Contract (Python <-> C++)

## 1. Model Input Specification
- **Format:** ONNX (Opset 17+, static batch=1 recommended for TensorRT)
- **Shape:** `[1, 3, 640, 640]` (NCHW) *(640x640 veya 960x960 kesinleşince tek değer bırakın)*
- **Color Space:** RGB (OpenCV `cv::Mat` BGR girdisi ön işlemede RGB'ye çevrilir)
- **Resize / Padding Policy:** Letterbox (gri dolgu `[114, 114, 114]`) veya doğrudan resize — iki tarafta aynı olmalı
- **Normalization:** `pixel / 255.0` (`Float32`, range `[0.0, 1.0]`)
- **Pre-processing Order:** Adaptif ön işleme (koşullu CLAHE / LAB-HSV / hafif filtre) tamamlandıktan sonra giriş tensörü hazırlanır

## 2. Model Output Specification (YOLOv11)
- **Shape:** `[1, 4 + num_classes, 8400]` (640x640 giriş için; NMS C++ post-process tarafında yapılır)
- **Box Format:** `[cx, cy, w, h]` (Center X, Center Y, Width, Height — giriş çözünürlüğü ölçeğinde)
- **Default Thresholds:** `conf_threshold = 0.25`, `nms_iou_threshold = 0.45`

## 3. Class Mapping (Veri setine göre güncellenecek)
- `0`: uav
- `1`: vehicle
  *(Kullanılan VisDrone / Anti-UAV alt kümesine göre sınıf listesi ve sayısı birebir güncellenecek)*

## 4. Artifact & Experiment Sharing
- `.pt`, `.onnx`, `.engine`, ham/işlenmiş veri setleri ve test videoları Git'e yüklenmez.
- Model dosyaları ve test videoları: Google Drive veya GitHub Releases.
- Hafif metrik tabloları / benchmark çıktıları (`CSV`/`JSON`/grafik): `docs/benchmarks/` altında tutulabilir.