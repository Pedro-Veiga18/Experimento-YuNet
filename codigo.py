# yunet_pose_tempo.py
import cv2 as cv
import numpy as np
from huggingface_hub import hf_hub_download
import sys, time
from math import degrees

# ==========================
# Configurações gerais
# ==========================
CONF_THRESH = 0.85
NMS_THRESH  = 0.30
TOP_K       = 5000

# Limiar de "frente"
YAW_MAX   = 15.0   # esq/dir
PITCH_MAX = 15.0   # cima/baixo
ROLL_MAX  = 15.0   # inclinação lateral

# Suavização opcional (média exponencial dos ângulos) - 0 desliga
EMA_ALPHA = 0.25

# Fonte de vídeo: 0 = webcam. Você pode passar caminho de arquivo na linha de comando.
SRC = 0
if len(sys.argv) > 1:
    SRC = sys.argv[1]

# ==========================
# Baixa modelo YuNet
# ==========================
yunet_path = hf_hub_download(
    repo_id="opencv/face_detection_yunet",
    filename="face_detection_yunet_2023mar.onnx"
)

# ==========================
# Cria detector YuNet
# ==========================
detector = cv.FaceDetectorYN.create(
    yunet_path, "",
    (320, 320),
    CONF_THRESH, NMS_THRESH, TOP_K
)

# ==========================
# Abre vídeo
# ==========================
cap = cv.VideoCapture(SRC)
if not cap.isOpened():
    raise SystemExit(f"Não consegui abrir {SRC}")

w = int(cap.get(cv.CAP_PROP_FRAME_WIDTH) or 320)
h = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT) or 320)
detector.setInputSize((w, h))

# ==========================
# Modelo 3D dos 5 pontos (ordem deve bater com YuNet):
# [olho esq, olho dir, nariz, boca esq, boca dir]
# ==========================
model_points_3d = np.array([
    [-30.0,   0.0,  0.0],   # olho esq
    [ 30.0,   0.0,  0.0],   # olho dir
    [  0.0, -25.0, 15.0],   # ponta do nariz
    [-20.0, -35.0,  0.0],   # canto boca esq
    [ 20.0, -35.0,  0.0],   # canto boca dir
], dtype=np.float64)

# ==========================
# Matriz intrínseca (aproximação, sem calibração)
# ==========================
focal = float(w)
camera_matrix = np.array([
    [focal,   0.0,  w/2.0],
    [  0.0, focal,  h/2.0],
    [  0.0,   0.0,    1.0]
], dtype=np.float64)
dist_coeffs = np.zeros((4, 1), dtype=np.float64)

# ==========================
# Utilitários
# ==========================
def rvec_to_euler_deg(rvec):
    """Converte rvec em yaw/pitch/roll (graus)."""
    R, _ = cv.Rodrigues(rvec)
    sy = np.sqrt(R[0,0]**2 + R[1,0]**2)
    singular = sy < 1e-6
    if not singular:
        pitch = np.arctan2(R[2,1], R[2,2])   # X
        yaw   = np.arctan2(-R[2,0], sy)      # Y
        roll  = np.arctan2(R[1,0], R[0,0])   # Z
    else:
        pitch = np.arctan2(-R[1,2], R[1,1])
        yaw   = np.arctan2(-R[2,0], sy)
        roll  = 0.0
    return degrees(yaw), degrees(pitch), degrees(roll)

def is_frontal(yaw, pitch, roll):
    return (abs(yaw) <= YAW_MAX and
            abs(pitch) <= PITCH_MAX and
            abs(roll) <= ROLL_MAX)

def ema_update(prev, val, alpha):
    if prev is None or alpha <= 0.0:
        return val
    return (1.0 - alpha) * prev + alpha * val

# ==========================
# Estado (EMA e tempo)
# ==========================
ema_yaw   = None
ema_pitch = None
ema_roll  = None

frontal_seconds = 0.0
last_t = time.time()

# ==========================
# Loop principal
# ==========================
while True:
    ok, frame = cap.read()
    if not ok:
        break

    now = time.time()
    dt = now - last_t
    last_t = now

    faces = detector.detect(frame)[1]
    is_frontal_now = False
    shown_angles = None

    if faces is not None and len(faces) > 0:
        face = max(faces, key=lambda r: r[-1])

        x, y, w_box, h_box = face[:4].astype(int)
        score = float(face[-1])
        cv.rectangle(frame, (x, y), (x + w_box, y + h_box), (0, 255, 0), 2)
        cv.putText(frame, f"{score:.2f}", (x, y - 7),
                   cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # Landmarks (L-eye, R-eye, Nose, L-mouth, R-mouth)
        lm = face[4:14].reshape((5, 2)).astype(np.float64)
        for (lx, ly) in lm.astype(int):
            cv.circle(frame, (lx, ly), 2, (255, 0, 0), -1)

        # Pose com EPNP (aceita 5 pontos)
        ok_pnp, rvec, tvec = cv.solvePnP(
            model_points_3d, lm,
            camera_matrix, dist_coeffs,
            flags=cv.SOLVEPNP_EPNP
        )

        if ok_pnp:
            # Refino opcional
            refined = False
            if hasattr(cv, "solvePnPRefineLM"):
                try:
                    rvec, tvec = cv.solvePnPRefineLM(
                        model_points_3d, lm,
                        camera_matrix, dist_coeffs,
                        rvec, tvec
                    )
                    refined = True
                except Exception:
                    pass
            if not refined and hasattr(cv, "solvePnPRefineVVS"):
                try:
                    rvec, tvec = cv.solvePnPRefineVVS(
                        model_points_3d, lm,
                        camera_matrix, dist_coeffs,
                        rvec, tvec
                    )
                except Exception:
                    pass

            yaw, pitch, roll = rvec_to_euler_deg(rvec)

            # Suavização EMA
            ema_yaw   = ema_update(ema_yaw, yaw, EMA_ALPHA)
            ema_pitch = ema_update(ema_pitch, pitch, EMA_ALPHA)
            ema_roll  = ema_update(ema_roll, roll, EMA_ALPHA)

            ryaw, rpitch, rroll = ema_yaw, ema_pitch, ema_roll
            shown_angles = (ryaw, rpitch, rroll)

            if is_frontal(ryaw, rpitch, rroll):
                is_frontal_now = True

            cv.putText(frame, f"Yaw:{ryaw:+.1f}  Pitch:{rpitch:+.1f}  Roll:{rroll:+.1f}",
                       (x, y + h_box + 20), cv.FONT_HERSHEY_SIMPLEX, 0.60, (0, 255, 255), 2)

    # Tempo acumulado se frontal
    if is_frontal_now:
        frontal_seconds += dt

    # HUD
    cv.putText(frame, f"Tempo frontal: {frontal_seconds:.1f}s",
               (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2)
    color = (0, 200, 0) if is_frontal_now else (0, 0, 200)
    cv.circle(frame, (20, 55), 8, color, -1)
    cv.putText(frame, "frente" if is_frontal_now else "nao-frente",
               (40, 60), cv.FONT_HERSHEY_SIMPLEX, 0.60, color, 2)

    if shown_angles is None and ema_yaw is not None:
        cv.putText(frame, f"Yaw:{ema_yaw:+.1f}  Pitch:{ema_pitch:+.1f}  Roll:{ema_roll:+.1f}",
                   (10, 90), cv.FONT_HERSHEY_SIMPLEX, 0.60, (0, 255, 255), 2)

    cv.imshow("YuNet + Pose + Tempo Frontal", frame)
    key = cv.waitKey(1) & 0xFF
    if key in (27, ord('q')):
        break

cap.release()
cv.destroyAllWindows()
