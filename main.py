import cv2 as cv
import numpy as np
import time
import requests
import json
from typing import List, Dict, Any

ENDPOINT_DADOS = "http://127.0.0.1:5000/api/dados"

# ---------------- ENVIO DE LISTA COMPLETA ---------------- #

def send_data_list(data_list: List[Dict[str, Any]], endpoint: str = ENDPOINT_DADOS):
    try:
        json_data = json.dumps(data_list)
        params = {"data": json_data}
        response = requests.get(endpoint, params=params, timeout=5)

        if response.status_code != 200:
            print(f"[AVISO] Falha ao enviar dados. Status: {response.status_code}")
            print("Resposta:", response.text)
        else:
            print(f"[OK] Enviados {len(data_list)} objetos.")
    
    except requests.exceptions.RequestException as e:
        print(f"[ERRO] Erro ao enviar para servidor: {e}")

# ---------------- CONFIGURAÇÕES INICIAIS ---------------- #

model = "face_detection_yunet_2023mar.onnx"
conf_threshold = 0.9
nms_threshold = 0.3
top_k = 5000

face_detector = cv.FaceDetectorYN.create(
    model=model,
    config="",
    input_size=(320, 320),
    score_threshold=conf_threshold,
    nms_threshold=nms_threshold,
    top_k=top_k
)

cap = cv.VideoCapture(0)
if not cap.isOpened():
    raise IOError("Erro: Não foi possível abrir a câmera.")

frame_width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
face_detector.setInputSize((frame_width, frame_height))

# Parâmetros de câmera
focal_length = frame_width
center = (frame_width / 2, frame_height / 2)
camera_matrix = np.array([
    [focal_length, 0, center[0]],
    [0, focal_length, center[1]],
    [0, 0, 1]
], dtype=np.float64)

dist_coeffs = np.zeros((4, 1), dtype=np.float64)

# Pontos 3D de referência
model_points_3d = np.array([
    [-30.0,  0.0,   0.0],
    [ 30.0,  0.0,   0.0],
    [  0.0, -25.0, 15.0],
    [-20.0, 35.0,   0.0],
    [ 20.0, 35.0,   0.0],
], dtype=np.float64)

# ---------------- VARIÁVEIS DO SISTEMA ---------------- #

frame_count = 0
start_time = time.time()

video_id = 1                 # AUTO-INCREMENT REAL DO OBJETO
buffer_envio = []            # vai juntar até 100 objetos
MAX_BUFFER = 5000            # limite absoluto

ultima_qtd = -1              # usado para detectar mudança de pessoas
ultimo_estado = None         # atento/desatento

# ---------------- LOOP PRINCIPAL ---------------- #

while True:
    ret, frame = cap.read()
    if not ret:
        print("Fim da captura.")
        break

    frame_count += 1
    elapsed_time = time.time() - start_time
    timeStamp = int(elapsed_time)

    start = time.time()
    faces = face_detector.detect(frame)
    end = time.time()

    qtdpessoas = 0
    dedlta = 0.0
    estado_atencao = "N/A"

    if faces[1] is not None:
        qtdpessoas = len(faces[1])

        # Detecta mudança de número de pessoas (evento instantâneo)
        mudou_qtd = qtdpessoas != ultima_qtd

        for face in faces[1]:
            box = face[0:4].astype(np.int32)
            landmarks = face[4:14].reshape((5, 2)).astype(np.float64)

            left_eye, right_eye, nose, mouth_left, mouth_right = landmarks

            cv.rectangle(frame, (box[0], box[1]), 
                         (box[0] + box[2], box[1] + box[3]), 
                         (0, 255, 0), 2)
            for (x, y) in landmarks.astype(np.int32):
                cv.circle(frame, (x, y), 2, (0, 255, 255), -1)

            # Pose
            try:
                ok_pnp, rvec, tvec = cv.solvePnP(
                    model_points_3d, landmarks,
                    camera_matrix, dist_coeffs,
                    flags=cv.SOLVEPNP_EPNP
                )

                if ok_pnp:
                    rot_matrix, _ = cv.Rodrigues(rvec)

                    sy = np.sqrt(rot_matrix[0,0]**2 + rot_matrix[1,0]**2)
                    singular = sy < 1e-6

                    if not singular:
                        yaw = np.degrees(np.arctan2(rot_matrix[2,0], rot_matrix[0,0]))
                        pitch = np.degrees(np.arctan2(-rot_matrix[1,0], sy))
                        roll = np.degrees(np.arctan2(rot_matrix[1,2], rot_matrix[1,1]))
                    else:
                        yaw = np.degrees(np.arctan2(-rot_matrix[0,2], rot_matrix[0,0]))
                        pitch = np.degrees(np.arctan2(-rot_matrix[1,0], sy))
                        roll = 0

                    dedlta = abs(yaw) / 180.0

                    if abs(yaw) < 25 and abs(pitch) < 20:
                        estado_atencao = "ATENTO"
                        color = (0, 255, 0)
                    else:
                        estado_atencao = "DESATENTO"
                        color = (0, 0, 255)

                    cv.putText(frame, estado_atencao, (box[0], box[1] - 10),
                               cv.FONT_HERSHEY_SIMPLEX, 1, color, 2)

            except:
                pass

    # Detecta mudança de estado de atenção
    mudou_estado = estado_atencao != ultimo_estado and ultimo_estado is not None

    # ----- CONDIÇÃO PARA GERAR NOVO OBJETO -----
    if mudou_qtd or mudou_estado or frame_count % 30 == 0:

        obj = {
            "idvideo": video_id,
            "qtdpessoas": qtdpessoas,
            "dedlta": round(dedlta, 3),
            "timeStamp": timeStamp
        }

        buffer_envio.append(obj)
        video_id += 1  # <-- AUTO-INCREMENT REAL

        print("Novo objeto:", obj)

        # Envio automático
        if len(buffer_envio) >= 100 or len(buffer_envio) == MAX_BUFFER:
            send_data_list(buffer_envio)
            buffer_envio = []

    # Atualiza histórico
    ultima_qtd = qtdpessoas
    ultimo_estado = estado_atencao

    # FPS
    fps = 1.0 / max((end - start), 1e-6)
    cv.putText(frame, f"FPS: {fps:.2f}", (10, 30),
               cv.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv.imshow("YU-NET Tracking", frame)

    if cv.waitKey(1) & 0xFF == ord('q'):
        break

# Envia o restante do buffer ao finalizar
if len(buffer_envio) > 0:
    send_data_list(buffer_envio)

cap.release()
cv.destroyAllWindows()
