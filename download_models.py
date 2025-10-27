import urllib.request
import os
import tarfile
import subprocess

# Tạo thư mục models
os.makedirs('models', exist_ok=True)

# === YUnet: Face Detection (ONNX mới) ===
yunet_url = 'https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx'
try:
    urllib.request.urlretrieve(yunet_url, 'models/yunet.onnx')
    print('✅ Tải YuNet thành công: yunet.onnx')
except:
    print('⚠️ YuNet tải lỗi - dùng Haar built-in')

# === MoveNet: Skip vì phức tạp (dùng HOG built-in cho pose) ===
print('ℹ️ MoveNet: Dùng HOG built-in (nhanh, không cần tải)')

# Alternative: Nếu cần MoveNet ONNX từ HuggingFace (tùy chọn)
movenet_url = 'https://huggingface.co/Xenova/movenet-singlepose-lightning/resolve/main/onnx/model.onnx'
try:
    urllib.request.urlretrieve(movenet_url, 'models/movenet.onnx')
    print('✅ Tải MoveNet ONNX từ HuggingFace: movenet.onnx')
except:
    print('⚠️ MoveNet tải lỗi - HOG built-in OK!')

print('📦 Sẵn sàng: Chạy app.py để dùng AI!')
