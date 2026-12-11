# C++ Engine Yerel Kurulum ve Test Rehberi (Ubuntu / RTX 3050 Ti)

Bu belge, `engine-cpp` modülünün yerel Ubuntu ortamında ONNX Runtime GPU (CUDA 13) ve OpenCV ile derlenip test edilmesi için uygulanan kurulum adımlarını ve ilk benchmark sonuçlarını içerir.

## 1. Hedef Donanım ve Ortam
- **İşletim Sistemi:** Ubuntu `26.04` (x86_64)
- **GPU:** NVIDIA GeForce RTX 3050 Ti Laptop GPU (4 GB VRAM)
- **NVIDIA Driver:** `595.99.02` (Desteklenen CUDA: `13.2`)
- **CUDA Toolkit / cuDNN:** `cuda-toolkit-13-1` (`nvcc 13.1.115`) ve `cudnn9-cuda-13` (`9.29.0.40`)
- **IDE / Derleme:** CLion, CMake (`>= 3.20`), C++17

## 2. ONNX Runtime C++ GPU Kurulumu
1. Resmi sürüm arşivi indirilir:
   - **Paket:** `onnxruntime-linux-x64-gpu_cuda13-1.32.0.tgz`
   - **Link:** [https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-linux-x64-gpu_cuda13-1.32.0.tgz](https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-linux-x64-gpu_cuda13-1.32.0.tgz)
2. Arşiv `/opt/onnxruntime` dizinine açılır:
   ```bash
   cd ~/Downloads
   sudo mkdir -p /opt/onnxruntime
   sudo tar -xzf onnxruntime-linux-x64-gpu_cuda13-1.32.0.tgz -C /opt/onnxruntime --strip-components=1
   ```
3. Doğrulama:
   ```bash
   ls -lh /opt/onnxruntime/include/onnxruntime_cxx_api.h /opt/onnxruntime/lib/libonnxruntime*
   ```

## 3. CUDA Toolkit 13.1 ve cuDNN 9 Kurulumu
ONNX Runtime CUDA Execution Provider, çalışma zamanında `libcublasLt.so.13` ve `libcudnn.so.9` kütüphanelerine ihtiyaç duyar.

1. NVIDIA CUDA reposu eklenir (mevcut sürücüye dokunulmaz):
   ```bash
   cd ~/Downloads
   wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2604/x86_64/cuda-keyring_1.1-1_all.deb
   sudo dpkg -i cuda-keyring_1.1-1_all.deb
   sudo apt-get update
   ```
   *(Not: Yerel `wget` sertifika doğrulama hatası verirse `openssl` ile sertifika doğrulandıktan sonra `wget --no-check-certificate ...` kullanılabilir.)*

2. CUDA Toolkit 13.1 ve cuDNN 9 kurulur:
   ```bash
   sudo apt-get install -y cuda-toolkit-13-1 cudnn9-cuda-13
   ```

3. Ortam değişkenleri `~/.bashrc` dosyasına eklenir:
   ```bash
   echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc
   echo 'export LD_LIBRARY_PATH=/usr/local/cuda/lib64:/opt/onnxruntime/lib:$LD_LIBRARY_PATH' >> ~/.bashrc
   source ~/.bashrc
   ```

4. Doğrulama:
   ```bash
   nvcc --version
   ls /usr/local/cuda/lib64/libcublasLt.so.13*
   ```

## 4. CLion Yapılandırması
1. **CMake Options:** `File -> Settings -> Build, Execution, Deployment -> CMake`
   ```text
   -DONNXRUNTIME_ROOT=/opt/onnxruntime
   ```
2. **Run Configuration:** `Run -> Edit Configurations -> onnx_smoke_test`
   - **Working directory:** `/home/emrullah/Projects/ImageProcessing/engine-cpp`
   - **Environment variables:** `LD_LIBRARY_PATH=/usr/local/cuda/lib64:/opt/onnxruntime/lib`
   - **Program arguments (örnek):**
     ```text
     models/uav_bird_640_n_ep50_best.onnx ../datasets/uav_bird_merged/test/images/<ORNEK_GORSEL>.jpg 100
     ```

## 5. Model Yerleşimi ve Çıktılar
- **ONNX Model (Git'e eklenmez):** `engine-cpp/models/uav_bird_640_n_ep50_best.onnx` (`opset=17`, `640x640`, çıkış `[1, 6, 8400]`)
- **Benchmark ve Görsel Çıktılar:** `engine-cpp/benchmark_results/` (`onnx_test_metrics.csv`, `onnx_test_metrics.json`, `sample_detection.png`)

## 6. İlk GPU Smoke Test Sonuçları (RTX 3050 Ti)
- **Model:** `uav_bird_640_n_ep50_best.onnx` (`YOLO11n`, FP32, `640x640`)
- **Provider:** CUDA Execution Provider (`CUDA aktif : EVET`)
- **Koşu:** 10 warmup + 100 ölçüm karesi
- **Sentetik 640×640 Kare:** Ort. inference `4.98 ms` | Ort. toplam `6.41 ms` (`155.97 FPS`)
- **Gerçek Test Görseli (`uav_00032`):** Ort. inference `5.09 ms` | Ort. toplam `6.28 ms` (`159.17 FPS`)
- **Gözlem:** Kuş tespitleri tutarlı; `onnx_smoke_test.cpp` içinde doğrudan `cv::resize` ve `conf_thresh = 0.25` kullanıldığı için arka plan dokularında (ör. kaya) yanlış pozitif görülebiliyor. Ana çıkarım motorunda letterbox ön işleme ve kalibre edilmiş güven eşiği uygulanacaktır.