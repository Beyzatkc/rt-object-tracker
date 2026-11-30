# Interface Contract (Python <-> C++)

## 1. Model Input Specification
- **Format:** ONNX (Opset 17+)
- **Shape:** `[1, 3, 640, 640]` (NCHW)
- **Color Space:** RGB
- **Normalization:** `pixel / 255.0` (Float32, range `[0.0, 1.0]`)

## 2. Model Output Specification (YOLOv11)
- **Shape:** `[1, 4 + num_classes, 8400]`
- **Box Format:** `[cx, cy, w, h]` (Center X, Center Y, Width, Height)

## 3. Class Mapping (Taslak - Veri setine göre güncellenecek)
- `0`: target_primary (Örn: UAV / Araç)
- `1`: target_secondary

## 4. Artifact Sharing
- `.pt`, `.onnx`, `.engine` ve test videoları Git'e yüklenmez.
- Paylaşım: Google Drive veya GitHub Releases.