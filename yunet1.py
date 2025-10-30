import cv2 as cv
import numpy as np
from huggingface_hub import hf_hub_download
import sys, time
from math import degrees

# --- seu setup (mantido) ---
yunet_path = hf_hub_download(repo_id="opencv/face_detection_yunet",
                             filename="face_detection_yunet_2023mar.onnx")
conf_thresh, nms_thresh, top_k = 0.85, 0.3, 5000
detector = cv.FaceDetectorYN.create(yunet_path, "", (320, 320), conf_thresh, nms_thresh, top_k)

src = 0
if len(sys.argv) > 1: src = sys.argv[1]
cap = cv.VideoCapture(src)
if not cap.isOpened(): raise SystemExit(f"Não consegui abrir {src}")

w = int(cap.get(cv.CAP_PROP_FRAME_WIDTH) or 320)
h = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT) or 320)
detector.setInputSize((w, h))

# ======= (1) MODELO 3D E MATRIZ DE CÂMERA =======
# Pontos 3D canônicos (unidade arbitrária). Proporções realistas ajudam.
# Ordem deve bater com YuNet: L-eye, R-eye, Nose, L-mouth, R-mouth.
model_points_3d = np.array([
    [-30.0,  0.0,   0.0],   # olho esq
    [ 30.0,  0.0,   0.0],   # olho dir
    [  0.0,  -25.0, 15.0],  # nariz (um pouco "pra fora")
    [-20.0, -35.0,  0.0],   # boca esq
    [ 20.0, -35.0,  0.0],   # boca dir
], dtype=np.float32)

# Aproximação de intrínseca (sem calibração): focal ~ largura, centro no meio
focal = w
camera_matrix = np.array([[focal,    0, w/2],
                          [   0 , focal, h/2],
                          [   0 ,    0,   1 ]], dtype=np.float32)
dist_coeffs = np.zeros((4,1), dtype=np.float32)

def rvec_to_euler_deg(rvec):
    R, _ = cv.Rodrigues(rvec)
    # Convenção: yaw (Y), pitch (X), roll (Z) – escolha ZX Y ou outra se preferir.
    # Aqui extraímos Y-X-Z (aprox. aeronáutica). Ajuste se quiser outra convenção.
    sy = np.sqrt(R[0,0]**2 + R[1,0]**2)
    singular = sy < 1e-6
    if not singular:
        pitch = np.arctan2(R[2,1], R[2,2])   # X
        yaw   = np.arctan2(-R[2,0], sy)      # Y
        roll  = np.arctan2(R[1,0], R[0,0])   # Z
    else:
        pitch = np.arctan2(-R[1,2], R[1,1])
        yaw   = np.arctan2(-R[2,0], sy)
        roll  = 0
    return degrees(yaw), degrees(pitch), degrees(roll)

# ======= (2) ACÚMULO DE TEMPO QUANDO FRONTAL =======
frontal_seconds = 0.0
last_t = time.time()

# thresholds (ajuste ao seu gosto/dataset)
YAW_MAX = 15    # esquerda/direita
PITCH_MAX = 15  # cima/baixo
ROLL_MAX = 15   # inclinação lateral

while True:
    ok, frame = cap.read()
    if not ok: break

    faces = detector.detect(frame)[1]

    # dt para o acumulador
    now = time.time()
    dt = now - last_t
    last_t = now

    is_frontal_now = False

    if faces is not None and len(faces) > 0:
        # pegue a face com maior score (ou faça um for/track IDs)
        f = max(faces, key=lambda r: r[-1])

        x, y, w_box, h_box = f[:4].astype(int)
        score = float(f[-1])

        # landmarks 2D (ordem esperada do YuNet):
        # [L-eye(x,y), R-eye(x,y), Nose(x,y), L-mouth(x,y), R-mouth(x,y)]
        lm = f[4:14].reshape((5, 2)).astype(np.float32)



        # ... antes: lm = f[4:14].reshape((5, 2)).astype(np.float32)

image_points_2d = lm.astype(np.float64)             # (5,2) float64
obj_points_3d   = model_points_3d.astype(np.float64)
K               = camera_matrix.astype(np.float64)
dist            = dist_coeffs.astype(np.float64)

# Use EPNP com 5 pontos; se tiver 6+ pontos, você pode voltar ao ITERATIVE
method = cv.SOLVEPNP_EPNP

ok_pnp, rvec, tvec = cv.solvePnP(
    obj_points_3d, image_points_2d,
    K, dist,
    flags=method
)

# (Opcional) refinamento LM – se sua versão tiver essa função:
try:
    if ok_pnp:
        rvec, tvec = cv.solvePnPRefineVVS(
            obj_points_3d, image_points_2d, K, dist, rvec, tvec
        )
except AttributeError:
    pass

        
        # Desenha bbox/landmarks
        cv.rectangle(frame, (x, y), (x+w_box, y+h_box), (0, 255, 0), 2)
        for (lx, ly) in lm.astype(int):
            cv.circle(frame, (lx, ly), 2, (255, 0, 0), -1)
        cv.putText(frame, f"{score:.2f}", (x, y-7), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

        # ======= (3) ESTIMA POSE COM PnP =======
        image_points_2d = lm.copy()  # (5,2)
        ok_pnp, rvec, tvec = cv.solvePnP(
            model_points_3d, image_points_2d,
            camera_matrix, dist_coeffs,
            flags=cv.SOLVEPNP_ITERATIVE
        )
        if ok_pnp:
            yaw, pitch, roll = rvec_to_euler_deg(rvec)

            # condição de frontalidade
            if abs(yaw) <= YAW_MAX and abs(pitch) <= PITCH_MAX and abs(roll) <= ROLL_MAX:
                is_frontal_now = True

            # Debug na tela
            cv.putText(frame, f"Yaw:{yaw:+.1f}  Pitch:{pitch:+.1f}  Roll:{roll:+.1f}",
                       (x, y+h_box+20), cv.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,255), 2)

    # ======= (4) ACUMULA TEMPO SE FRONTAL =======
    if is_frontal_now:
        frontal_seconds += dt

    # HUD com tempo acumulado
    cv.putText(frame, f"Tempo frontal: {frontal_seconds:.1f}s",
               (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # dica visual de estado
    color = (0,200,0) if is_frontal_now else (0,0,200)
    cv.circle(frame, (20,55), 8, color, -1)
    cv.putText(frame, "frente" if is_frontal_now else "nao-frente",
               (40, 60), cv.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    cv.imshow("YuNet Face Detection + Pose/Tempo", frame)
    key = cv.waitKey(1) & 0xFF
    if key in (27, ord('q')):
        break

cap.release()
cv.destroyAllWindows()
