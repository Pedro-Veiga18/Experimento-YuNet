import cv2 as cv
import numpy as np
import time

# --- CONFIGURAÇÕES INICIAIS ---
model = "face_detection_yunet_2023mar.onnx"
conf_threshold = 0.9
nms_threshold = 0.3
top_k = 5000

# --- INICIALIZA YUNET ---
face_detector = cv.FaceDetectorYN.create(
    model=model,
    config="",
    input_size=(320, 320),
    score_threshold=conf_threshold,
    nms_threshold=nms_threshold,
    top_k=top_k
)

# --- INICIALIZA CÂMERA ---
cap = cv.VideoCapture(0)
if not cap.isOpened():
    raise IOError("Erro: Não foi possível abrir a câmera.")

frame_width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
face_detector.setInputSize((frame_width, frame_height))

# --- PARÂMETROS DA CÂMERA (genéricos) ---
focal_length = frame_width
center = (frame_width / 2, frame_height / 2)
camera_matrix = np.array([
    [focal_length, 0, center[0]],
    [0, focal_length, center[1]],
    [0, 0, 1]
], dtype=np.float64)
dist_coeffs = np.zeros((4, 1), dtype=np.float64)

# --- PONTOS 3D DE REFERÊNCIA (ordem: L-eye, R-eye, Nose, L-mouth, R-mouth) ---
# Unidades arbitrárias; mantenha proporções rosto-realistas
model_points_3d = np.array([
    [-30.0,  0.0,   0.0],   # L-eye
    [ 30.0,  0.0,   0.0],   # R-eye
    [  0.0, -25.0,  15.0],  # Nose (um pouco "pra frente")
    [-20.0,  35.0,   0.0],  # L-mouth
    [ 20.0,  35.0,   0.0],  # R-mouth
], dtype=np.float64)

# --- LOOP PRINCIPAL ---
while True:
    ret, frame = cap.read()
    if not ret:
        print("Não foi possível capturar frame.")
        break

    start = time.time()
    faces = face_detector.detect(frame)
    end = time.time()

    if faces[1] is not None:
        for face in faces[1]:
            box = face[0:4].astype(np.int32)
            landmarks = face[4:14].reshape((5, 2)).astype(np.float64)
            # YuNet landmarks order: [L-eye, R-eye, Nose, L-mouth, R-mouth]
            left_eye = landmarks[0]
            right_eye = landmarks[1]
            nose = landmarks[2]
            mouth_left = landmarks[3]
            mouth_right = landmarks[4]

            # --- DESENHA CAIXA E LANDMARKS ---
            cv.rectangle(frame, (box[0], box[1]), (box[0] + box[2], box[1] + box[3]), (0, 255, 0), 2)
            for (x, y) in landmarks.astype(np.int32):
                cv.circle(frame, (x, y), 2, (0, 255, 255), -1)

            # --- ESTIMA POSE COM EPNP (funciona com 5 pontos) ---
            image_points_2d = landmarks  # (5,2) float64
            obj_points_3d = model_points_3d  # (5,3) float64

            try:
                ok_pnp, rvec, tvec = cv.solvePnP(
                    obj_points_3d, image_points_2d,
                    camera_matrix, dist_coeffs,
                    flags=cv.SOLVEPNP_EPNP
                )

                if ok_pnp:
                    # refinamento opcional (nem toda build tem)
                    try:
                        rvec_ref, tvec_ref = cv.solvePnPRefineVVS(
                            obj_points_3d, image_points_2d, camera_matrix, dist_coeffs, rvec, tvec
                        )
                        rvec, tvec = rvec_ref, tvec_ref
                    except Exception:
                        pass

                    # --- CONVERTE ROTAÇÃO EM ÂNGULOS (YAW, PITCH, ROLL) ---
                    rot_matrix, _ = cv.Rodrigues(rvec)
                    sy = np.sqrt(rot_matrix[0,0] ** 2 + rot_matrix[1,0] ** 2)
                    singular = sy < 1e-6

                    if not singular:
                        yaw = np.degrees(np.arctan2(rot_matrix[2,0], rot_matrix[0,0]))   # esquerda-direita
                        pitch = np.degrees(np.arctan2(-rot_matrix[1,0], sy))             # cima-baixo
                        roll = np.degrees(np.arctan2(rot_matrix[1,2], rot_matrix[1,1]))  # inclinação lateral
                    else:
                        yaw = np.degrees(np.arctan2(-rot_matrix[0,2], rot_matrix[0,0]))
                        pitch = np.degrees(np.arctan2(-rot_matrix[1,0], sy))
                        roll = 0

                    # --- AVALIA ATENÇÃO ---
                    if abs(yaw) < 25 and abs(pitch) < 20:
                        status = "ATENTO"
                        color = (0, 255, 0)
                    else:
                        status = "DESATENTO"
                        color = (0, 0, 255)

                    # --- DESENHA TEXTO NA TELA ---
                    cv.putText(frame, f"{status}", (box[0], box[1] - 10),
                            cv.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

                    # --- DESENHA EIXOS PROJETADOS ---
                    axis_len = 60.0
                    axis_3d = np.array([
                        [axis_len, 0.0, 0.0],
                        [0.0, axis_len, 0.0],
                        [0.0, 0.0, axis_len]
                    ], dtype=np.float64)

                    imgpts, _ = cv.projectPoints(axis_3d, rvec, tvec, camera_matrix, dist_coeffs)
                    origin = tuple(nose.astype(int))

                    p_x = tuple(imgpts[0].ravel().astype(int))
                    p_y = tuple(imgpts[1].ravel().astype(int))
                    p_z = tuple(imgpts[2].ravel().astype(int))

                    cv.line(frame, origin, p_x, (0, 0, 255), 2)
                    cv.line(frame, origin, p_y, (0, 255, 0), 2)
                    cv.line(frame, origin, p_z, (255, 0, 0), 2)

                    # desenha pontos dos eixos
                    cv.circle(frame, p_x, 3, (0, 0, 255), -1)
                    cv.circle(frame, p_y, 3, (0, 255, 0), -1)
                    cv.circle(frame, p_z, 3, (255, 0, 0), -1)

            except cv.error as e:
                print("Erro no solvePnP:", e)

    fps = 1.0 / max((end - start), 1e-6)
    cv.putText(frame, f"FPS: {fps:.2f}", (10, 30), cv.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv.imshow("YuNet Face + Pose Estimation", frame)

    if cv.waitKey(1) & 0xFF == ord('q'):
        break

# --- LIBERA TUDO ---
cap.release()
cv.destroyAllWindows()



lista = [
    {
        "idvideo": 0,
        "qtdpessoas": 5,
        "dedlta": 1.3,
        "timeStamp": 18
    }
]