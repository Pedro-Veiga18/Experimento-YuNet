import cv2 as cv
import numpy as np
from huggingface_hub import hf_hub_download
import sys

# Baixa o modelo oficial do YuNet (OpenCV)
yunet_path = hf_hub_download(repo_id="opencv/face_detection_yunet",
                             filename="face_detection_yunet_2023mar.onnx")

# Hiperparâmetros
conf_thresh = 0.85
nms_thresh = 0.3
top_k = 5000

# Cria detector 
detector = cv.FaceDetectorYN.create(
    yunet_path,
    "",
    (320, 320),            # tamanho de inferência (mude p/ 480x480 se quiser)
    conf_thresh,
    nms_thresh,
    top_k
)

# Fonte do vídeo ou arquivo de imagem
src = 0  # 0 = webcam; ou passe caminho de imagem via linha de comando
if len(sys.argv) > 1:
    src = sys.argv[1]

cap = cv.VideoCapture(src)
if not cap.isOpened():
    raise SystemExit(f"Não consegui abrir {src}")

# Ajusta input size do modelo para o tamanho real do frame
w = int(cap.get(cv.CAP_PROP_FRAME_WIDTH) or 320)
h = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT) or 320)
detector.setInputSize((w, h))

while True:
    ok, frame = cap.read()
    if not ok:
        break

    # Detecta: retorna [x,y,w,h, l0x,l0y, ..., l4x,l4y, score]
    faces = detector.detect(frame)[1]
    if faces is not None:
        for f in faces:
            x, y, w, h = f[:4].astype(int)
            score = f[-1]
            # Caixa
            cv.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            # Landmarks (olhos, nariz, boca)
            landmarks = f[4:14].reshape((5, 2)).astype(int)
            for (lx, ly) in landmarks:
                cv.circle(frame, (lx, ly), 2, (255, 0, 0), -1)
            cv.putText(frame, f"{score:.2f}", (x, y-7),
                       cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    cv.imshow("YuNet Face Detection", frame)
    key = cv.waitKey(1) & 0xFF
    if key in (27, ord('q')):  # ESC ou q
        break

cap.release()
cv.destroyAllWindows()
