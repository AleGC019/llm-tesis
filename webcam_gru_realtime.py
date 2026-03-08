"""
webcam_gru_realtime.py
Reconocimiento de Lenguaje de Senas en TIEMPO REAL con webcam.
Carga el modelo GRU v2 (bidireccional + atencion) y predice senas continuamente.

Controles:
  q / ESC  — Salir
  r        — Reiniciar buffer de frames
  SPACE    — Forzar prediccion inmediata

Uso:
  python webcam_gru_realtime.py
"""

import os
import sys
from pathlib import Path

os.environ["GLOG_minloglevel"] = "2"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf")

import numpy as np
import torch
import torch.nn as nn
import cv2
import mediapipe as mp_lib

# ═══════════════════════════════════════════════════════════════
#  Constantes
# ═══════════════════════════════════════════════════════════════
POSE_VALUES = 33 * 4
LEFT_HAND_VALUES = 21 * 3
RIGHT_HAND_VALUES = 21 * 3
NUM_LANDMARKS = POSE_VALUES + LEFT_HAND_VALUES + RIGHT_HAND_VALUES  # 258
FC_HIDDEN = 64

MODEL_FILE = "sign_language_gru.pt"
SCRIPT_DIR = Path(__file__).parent

BUFFER_SIZE = 30        # Frames para una prediccion (debe coincidir con seq_len)
PREDICT_EVERY = 15      # Predecir cada N frames (overlap)
CONFIDENCE_THRESHOLD = 0.45  # Minima confianza para mostrar prediccion


# ═══════════════════════════════════════════════════════════════
#  Modelo GRU — Bidireccional + Atencion (v2)
# ═══════════════════════════════════════════════════════════════
class SignLanguageGRU(nn.Module):
    def __init__(self, input_size=258, hidden_size=128, num_layers=2,
                 num_classes=3, dropout=0.3, bidirectional=True):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        self.input_bn = nn.BatchNorm1d(input_size)

        self.gru = nn.GRU(
            input_size=input_size, hidden_size=hidden_size,
            num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        gru_out_size = hidden_size * self.num_directions

        self.attention = nn.Sequential(
            nn.Linear(gru_out_size, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

        self.classifier = nn.Sequential(
            nn.Linear(gru_out_size, FC_HIDDEN), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(FC_HIDDEN, num_classes))

    def forward(self, x):
        B, T, F = x.shape
        x = self.input_bn(x.transpose(1, 2)).transpose(1, 2)

        h0 = torch.zeros(
            self.num_layers * self.num_directions, B, self.hidden_size,
            device=x.device, dtype=x.dtype)
        out, _ = self.gru(x, h0)

        attn_scores = self.attention(out).squeeze(-1)
        attn_weights = torch.softmax(attn_scores, dim=1)
        context = torch.bmm(attn_weights.unsqueeze(1), out).squeeze(1)

        return self.classifier(context)


# ═══════════════════════════════════════════════════════════════
#  Cargar modelo
# ═══════════════════════════════════════════════════════════════
def load_model(device):
    model_path = str(SCRIPT_DIR / MODEL_FILE)
    if not os.path.exists(model_path):
        print(f"[ERROR] Modelo no encontrado: {model_path}")
        print("        Ejecuta primero: python replicacion_gru_real.py")
        sys.exit(1)

    ckpt = torch.load(model_path, map_location=device, weights_only=True)

    bidirectional = ckpt.get("bidirectional", False)

    model = SignLanguageGRU(
        input_size=ckpt.get("input_size", 258),
        hidden_size=ckpt.get("hidden_size", 128),
        num_layers=ckpt.get("num_layers", 2),
        num_classes=ckpt.get("num_classes", 3),
        dropout=ckpt.get("dropout", 0.3),
        bidirectional=bidirectional,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    class_names = ckpt.get("class_names", [f"clase_{i}" for i in range(3)])
    seq_len = ckpt.get("sequence_length", 30)
    return model, class_names, seq_len


# ═══════════════════════════════════════════════════════════════
#  Extraer landmarks de un frame
# ═══════════════════════════════════════════════════════════════
def extract_frame_landmarks(results) -> np.ndarray:
    """Extrae 258 valores de un resultado de MediaPipe Holistic."""
    row = np.zeros(NUM_LANDMARKS, dtype=np.float32)

    if results.pose_landmarks:
        for i, lm in enumerate(results.pose_landmarks.landmark):
            b = i * 4
            row[b] = lm.x
            row[b + 1] = lm.y
            row[b + 2] = lm.z
            row[b + 3] = lm.visibility

    if results.left_hand_landmarks:
        for i, lm in enumerate(results.left_hand_landmarks.landmark):
            b = POSE_VALUES + i * 3
            row[b] = lm.x
            row[b + 1] = lm.y
            row[b + 2] = lm.z

    if results.right_hand_landmarks:
        for i, lm in enumerate(results.right_hand_landmarks.landmark):
            b = POSE_VALUES + LEFT_HAND_VALUES + i * 3
            row[b] = lm.x
            row[b + 1] = lm.y
            row[b + 2] = lm.z

    return row


# ═══════════════════════════════════════════════════════════════
#  Dibujar landmarks en el frame
# ═══════════════════════════════════════════════════════════════
def draw_landmarks(frame, results):
    """Dibuja pose y manos sobre el frame."""
    mp_draw = mp_lib.solutions.drawing_utils
    mp_holistic = mp_lib.solutions.holistic

    if results.pose_landmarks:
        mp_draw.draw_landmarks(
            frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
            mp_draw.DrawingSpec(color=(80, 110, 10), thickness=1, circle_radius=1),
            mp_draw.DrawingSpec(color=(80, 256, 121), thickness=1))

    if results.left_hand_landmarks:
        mp_draw.draw_landmarks(
            frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
            mp_draw.DrawingSpec(color=(121, 22, 76), thickness=1, circle_radius=1),
            mp_draw.DrawingSpec(color=(121, 44, 250), thickness=1))

    if results.right_hand_landmarks:
        mp_draw.draw_landmarks(
            frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
            mp_draw.DrawingSpec(color=(245, 117, 66), thickness=1, circle_radius=1),
            mp_draw.DrawingSpec(color=(245, 66, 230), thickness=1))


# ═══════════════════════════════════════════════════════════════
#  Dibujar HUD con prediccion
# ═══════════════════════════════════════════════════════════════
def draw_hud(frame, prediction, probs, class_names, buffer_count, seq_len):
    """Dibuja la interfaz con prediccion y barras de probabilidad."""
    h, w = frame.shape[:2]

    # Panel superior
    cv2.rectangle(frame, (0, 0), (w, 80), (0, 0, 0), -1)

    # Prediccion
    if prediction is not None:
        color = (0, 255, 0) if probs[prediction] > CONFIDENCE_THRESHOLD else (0, 180, 255)
        cv2.putText(frame, f"Sena: {class_names[prediction]}",
                    (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
        cv2.putText(frame, f"Confianza: {probs[prediction]:.1%}",
                    (15, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
    else:
        cv2.putText(frame, "Esperando frames...",
                    (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (150, 150, 150), 2)

    # Barra de progreso del buffer
    prog = min(buffer_count / seq_len, 1.0)
    bar_w = int(200 * prog)
    cv2.rectangle(frame, (w - 220, 15), (w - 20, 35), (60, 60, 60), -1)
    cv2.rectangle(frame, (w - 220, 15), (w - 220 + bar_w, 35), (0, 200, 0), -1)
    cv2.putText(frame, f"{buffer_count}/{seq_len}",
                (w - 215, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    # Panel inferior con barras de probabilidad
    if probs is not None:
        panel_y = h - 30 * len(class_names) - 15
        cv2.rectangle(frame, (0, panel_y - 5), (300, h), (0, 0, 0), -1)
        for i, name in enumerate(class_names):
            y = panel_y + i * 30 + 20
            p = probs[i]
            bar_len = int(p * 150)
            c = (0, 255, 0) if i == prediction else (100, 100, 100)
            cv2.putText(frame, f"{name}", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            cv2.rectangle(frame, (130, y - 12), (130 + bar_len, y + 2), c, -1)
            cv2.putText(frame, f"{p:.0%}", (285, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

    # Controles
    cv2.putText(frame, "[Q] Salir  [R] Reset  [SPACE] Predecir",
                (w - 380, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 120, 120), 1)


# ═══════════════════════════════════════════════════════════════
#  Main — bucle de webcam
# ═══════════════════════════════════════════════════════════════
def main():
    print("=" * 60)
    print("  Sign Language GRU v2 — Webcam en Tiempo Real")
    print("=" * 60)

    # Device
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"  Device: {device}")

    # Cargar modelo
    model, class_names, seq_len = load_model(device)
    print(f"  Clases: {class_names}")
    print(f"  Parametros: {sum(p.numel() for p in model.parameters()):,}")

    # Abrir webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] No se pudo abrir la webcam")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

    print(f"\n  Webcam abierta. Mostrando ventana...")
    print(f"  Controles: [Q/ESC] Salir | [R] Reset | [SPACE] Predecir\n")

    mp_holistic = mp_lib.solutions.holistic
    frame_buffer: list[np.ndarray] = []
    frame_count = 0
    prediction = None
    probs_np = None

    # Suprimir stderr de MediaPipe
    stderr_fd = os.dup(2)
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull_fd, 2)

    try:
        with mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as holistic:

            # Restaurar stderr para que cv2.imshow funcione
            os.dup2(stderr_fd, 2)

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                # Flip horizontal (espejo)
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # MediaPipe
                results = holistic.process(rgb)

                # Extraer landmarks y agregar al buffer
                landmarks = extract_frame_landmarks(results)
                frame_buffer.append(landmarks)
                if len(frame_buffer) > seq_len:
                    frame_buffer.pop(0)
                frame_count += 1

                # Predecir cada PREDICT_EVERY frames (si buffer lleno)
                force = False
                if len(frame_buffer) >= seq_len and (
                    frame_count % PREDICT_EVERY == 0 or force
                ):
                    seq = np.array(frame_buffer[-seq_len:], dtype=np.float32)
                    tensor = torch.tensor(seq).unsqueeze(0).to(device)
                    with torch.no_grad():
                        logits = model(tensor)
                        probs = torch.softmax(logits, dim=1).squeeze()
                    prediction = probs.argmax().item()
                    probs_np = probs.cpu().numpy()

                # Dibujar landmarks
                draw_landmarks(frame, results)

                # Dibujar HUD
                draw_hud(frame, prediction, probs_np, class_names,
                         len(frame_buffer), seq_len)

                # Mostrar
                cv2.imshow("Sign Language GRU v2 — Webcam", frame)

                # Controles de teclado
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):  # q o ESC
                    break
                elif key == ord("r"):  # Reset
                    frame_buffer.clear()
                    prediction = None
                    probs_np = None
                    frame_count = 0
                    print("  [RESET] Buffer limpiado")
                elif key == ord(" "):  # Forzar prediccion
                    if len(frame_buffer) >= seq_len:
                        seq = np.array(frame_buffer[-seq_len:], dtype=np.float32)
                        tensor = torch.tensor(seq).unsqueeze(0).to(device)
                        with torch.no_grad():
                            logits = model(tensor)
                            probs = torch.softmax(logits, dim=1).squeeze()
                        prediction = probs.argmax().item()
                        probs_np = probs.cpu().numpy()
                        print(f"  [PRED] {class_names[prediction]} "
                              f"({probs_np[prediction]:.1%})")

    finally:
        os.close(devnull_fd)
        os.close(stderr_fd)
        cap.release()
        cv2.destroyAllWindows()

    print("\n[OK] Webcam cerrada.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[!] Interrumpido.")
        cv2.destroyAllWindows()
        sys.exit(0)
    except Exception as e:
        print(f"\n[FATAL] {e}")
        import traceback
        traceback.print_exc()
        cv2.destroyAllWindows()
        sys.exit(1)
