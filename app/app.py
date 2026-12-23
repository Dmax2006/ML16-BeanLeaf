import time
import numpy as np
import onnxruntime as ort
from PIL import Image
import gradio as gr

MODEL_PATH = "models/efficientnet_b0_single.onnx"
CLASSES = ["angular_leaf_spot", "bean_rust", "healthy"]
LABELS_VI = {
    "angular_leaf_spot": "Bệnh đốm góc (Angular Leaf Spot)",
    "bean_rust": "Bệnh gỉ sắt (Bean Rust)",
    "healthy": "Lá đậu khỏe mạnh (Healthy)",
}
ADVICE = {
    "angular_leaf_spot": "Tỉa bỏ lá bệnh nặng, giảm ẩm độ tán lá, tránh tưới nước trực tiếp lên lá vào chiều tối. Tham khảo cán bộ khuyến nông về thuốc trừ nấm phù hợp.",
    "bean_rust": "Thu gom và tiêu hủy lá bệnh, luân canh cây trồng, đảm bảo ruộng thông thoáng. Tham khảo cán bộ khuyến nông để chọn biện pháp xử lý an toàn.",
    "healthy": "Lá không có dấu hiệu bệnh đốm góc hoặc gỉ sắt. Tiếp tục chăm sóc và theo dõi định kỳ.",
}
THRESHOLD = 0.70

session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def preprocess(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB").resize((224, 224))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    arr = np.transpose(arr, (2, 0, 1))[None, ...]
    return arr

def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()

def predict(img):
    if img is None:
        return "Chưa có ảnh", "", {}
    t0 = time.time()
    x = preprocess(img)
    logits = session.run(None, {"input": x})[0][0]
    probs = softmax(logits)
    ms = (time.time() - t0) * 1000

    top_idx = int(np.argmax(probs))
    conf = float(probs[top_idx])
    cls = CLASSES[top_idx]
    prob_dict = {LABELS_VI[c]: float(p) for c, p in zip(CLASSES, probs)}

    if conf < THRESHOLD:
        status = f"⚠️ KHÔNG CHẮC CHẮN, hãy chụp lại! (Độ tin cậy cao nhất: {conf*100:.1f}% < {THRESHOLD*100:.0f}%)"
        advice = "Ảnh có thể bị mờ, tối, chụp quá xa hoặc không phải lá đậu. Vui lòng chụp rõ một chiếc lá ở điều kiện đủ sáng."
    else:
        status = f"{LABELS_VI[cls]} — Độ tin cậy: {conf*100:.1f}% ({ms:.1f} ms trên CPU)"
        advice = ADVICE[cls]
    return status, advice, prob_dict

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Tải ảnh hoặc chụp lá đậu"),
    outputs=[
        gr.Textbox(label="Kết quả chẩn đoán"),
        gr.Textbox(label="Khuyến nghị xử lý"),
        gr.Label(label="Xác suất từng lớp"),
    ],
    title="ML16 — Nhận diện bệnh lá đậu (EfficientNet-B0 ONNX)",
    description="Mô hình nhẹ chạy trực tiếp trên CPU bằng ONNX Runtime. Lưu ý: kết quả chỉ mang tính tham khảo, nên hỏi thêm cán bộ khuyến nông khi xử lý thực tế.",
)

if __name__ == "__main__":
    demo.launch()