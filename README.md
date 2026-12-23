# ML16 — Nhận diện bệnh lá đậu từ ảnh đồng ruộng bằng học chuyển giao với ít dữ liệu

Đồ án môn Học máy: Phân loại lá đậu thành 3 trạng thái (**khỏe**, **bệnh đốm góc**, **bệnh gỉ sắt**) từ 1.295 ảnh đồng ruộng (`AI-Lab-Makerere/beans`), đánh giá hiệu năng khi ít dữ liệu, kiểm tra độ bền ảnh suy giảm và đóng gói mô hình nhẹ ONNX (< 20 MB) chạy trên CPU.

## 1. Cấu trúc thư mục
```text
ML16-BeanLeaf/
├── data/                     # Ảnh train (1.034), val (133), test (128)
├── notebooks/
│   ├── 01_eda.ipynb          # Thống kê, 15 ảnh/lớp, phash, t-SNE embedding
│   ├── 02_baseline_features.ipynb  # HSV + vàng/nâu + LBP + RF vs MobileNetV3 + LR
│   ├── 03_finetune_learning_curve.ipynb  # Fine-tuning 2 giai đoạn & đường cong học
│   └── 04_eval_robustness_export.ipynb   # Test 128 ảnh, Bootstrap CI, độ bền, xuất ONNX
├── models/
│   └── efficientnet_b0_single.onnx  # Mô hình nhẹ xuất ra (15.29 MB)
├── app/
│   └── app.py                # Ứng dụng demo Gradio chạy trên CPU (ONNX Runtime)
├── download_data.py          # Script tải dữ liệu tự động từ Hugging Face
└── README.md
```

## 2. Dữ liệu
- **Nguồn:** `AI-Lab-Makerere/beans` (iBean, Makerere AI Lab) trên Hugging Face.
- **Tải tự động:**
  ```powershell
  python download_data.py
  ```
- **Nguyên tắc đánh giá:** Tập `test` (128 ảnh) chỉ được sử dụng **duy nhất 1 lần** ở `04_eval_robustness_export.ipynb`.

## 3. Tóm tắt kết quả thực nghiệm
| Mô hình | Val Macro-F1 | Test Macro-F1 | 95% CI (Macro-F1) | Kích thước |
| :--- | :---: | :---: | :---: | :---: |
| HSV + Vàng/Nâu + LBP + Random Forest | 0.8793 | — | — | 5.20 MB |
| MobileNetV3-Large (đóng băng) + LR | 0.9181 | — | — | 11.58 MB |
| MobileNetV3-Large (Fine-tuned 2 giai đoạn) | 0.9702 | **0.9691** | [0.9349, 0.9927] | 16.24 MB |
| **EfficientNet-B0 (Fine-tuned 2 giai đoạn)** | **0.9775** | **0.9689** | [0.9373, 0.9925] | **15.29 MB (ONNX)** |

- **Tốc độ suy luận ONNX Runtime trên CPU:** ~16.57 ms / ảnh.
- **Phân tích lỗi (`efficientnet_b0`):** 124/128 ảnh đúng (96.88%); 4 ảnh sai đều là `angular_leaf_spot` nhầm sang `bean_rust` (`test_0006.jpg`, `test_0035.jpg`, `test_0037.jpg`, `test_0039.jpg`).

## 4. Hướng dẫn chạy ứng dụng Demo (trên CPU)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install gradio onnxruntime pillow numpy
python app/app.py
```
Mở trình duyệt tại `http://127.0.0.1:7860`, tải ảnh lá đậu để nhận chẩn đoán, độ tin cậy và khuyến nghị xử lý (cảnh báo *"không chắc chắn"* khi độ tin cậy < 70%).