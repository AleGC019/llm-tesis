"""
probar_modelo_gru.py
Carga el modelo GRU entrenado y ejecuta predicciones para verificar
que el checkpoint funciona correctamente.

Modos de uso:
  python probar_modelo_gru.py                    # Test con datos sinteticos
  python probar_modelo_gru.py video.mp4          # Predecir sobre un video real
  python probar_modelo_gru.py video1.mp4 video2.mp4  # Multiples videos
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
#  Constantes (deben coincidir con el entrenamiento)
# ═══════════════════════════════════════════════════════════════
POSE_VALUES = 33 * 4
LEFT_HAND_VALUES = 21 * 3
RIGHT_HAND_VALUES = 21 * 3
NUM_LANDMARKS = POSE_VALUES + LEFT_HAND_VALUES + RIGHT_HAND_VALUES  # 258
FC_HIDDEN = 64

MODEL_FILE = "sign_language_gru.pt"
SCRIPT_DIR = Path(__file__).parent


# ═══════════════════════════════════════════════════════════════
#  Modelo GRU — Bidireccional + Atencion (v2)
# ═══════════════════════════════════════════════════════════════
class SignLanguageGRU(nn.Module):
    def __init__(
        self,
        input_size: int = NUM_LANDMARKS,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_classes: int = 3,
        dropout: float = 0.3,
        bidirectional: bool = True,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        self.input_bn = nn.BatchNorm1d(input_size)

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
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
            nn.Linear(gru_out_size, FC_HIDDEN),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(FC_HIDDEN, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, F = x.shape
        x = self.input_bn(x.transpose(1, 2)).transpose(1, 2)

        h0 = torch.zeros(
            self.num_layers * self.num_directions, B, self.hidden_size,
            device=x.device, dtype=x.dtype,
        )
        out, _ = self.gru(x, h0)

        attn_scores = self.attention(out).squeeze(-1)
        attn_weights = torch.softmax(attn_scores, dim=1)
        context = torch.bmm(attn_weights.unsqueeze(1), out).squeeze(1)

        return self.classifier(context)


# ═══════════════════════════════════════════════════════════════
#  Extraccion de landmarks (misma logica que en entrenamiento)
# ═══════════════════════════════════════════════════════════════
def extract_landmarks(video_path: str) -> np.ndarray | None:
    mp_holistic = mp_lib.solutions.holistic
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  [!] No se pudo abrir: {video_path}")
        return None

    sequence = []
    stderr_fd = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)
    try:
        with mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as holistic:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = holistic.process(rgb)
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

                sequence.append(row)
    finally:
        os.dup2(stderr_fd, 2)
        os.close(stderr_fd)
        os.close(devnull)

    cap.release()
    if len(sequence) == 0:
        return None
    return np.array(sequence, dtype=np.float32)


def pad_or_truncate(seq: np.ndarray, target: int) -> np.ndarray:
    n = seq.shape[0]
    if n == target:
        return seq
    if n > target:
        idx = np.linspace(0, n - 1, target, dtype=int)
        return seq[idx]
    pad = np.zeros((target - n, seq.shape[1]), dtype=np.float32)
    return np.vstack([seq, pad])


# ═══════════════════════════════════════════════════════════════
#  Carga del modelo
# ═══════════════════════════════════════════════════════════════
def load_model(model_path: str, device: torch.device):
    """Carga el checkpoint y reconstruye el modelo."""
    if not os.path.exists(model_path):
        print(f"[ERROR] No se encontro el modelo: {model_path}")
        print("        Ejecuta primero: python replicacion_gru_real.py")
        sys.exit(1)

    checkpoint = torch.load(model_path, map_location=device, weights_only=True)

    bidirectional = checkpoint.get("bidirectional", False)

    model = SignLanguageGRU(
        input_size=checkpoint.get("input_size", NUM_LANDMARKS),
        hidden_size=checkpoint.get("hidden_size", 128),
        num_layers=checkpoint.get("num_layers", 2),
        num_classes=checkpoint.get("num_classes", 3),
        dropout=checkpoint.get("dropout", 0.3),
        bidirectional=bidirectional,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    class_names = checkpoint.get("class_names", [f"clase_{i}" for i in range(3)])
    seq_len = checkpoint.get("sequence_length", 30)

    print(f"  Bidireccional: {bidirectional}")
    if checkpoint.get("best_epoch"):
        print(f"  Mejor epoch  : {checkpoint['best_epoch']}")
    if checkpoint.get("best_val_acc") is not None:
        print(f"  Mejor val_acc: {checkpoint['best_val_acc']:.4f}")

    return model, class_names, seq_len


# ═══════════════════════════════════════════════════════════════
#  Prediccion
# ═══════════════════════════════════════════════════════════════
def predict_video(
    model: nn.Module,
    video_path: str,
    class_names: list[str],
    seq_len: int,
    device: torch.device,
) -> None:
    """Extrae landmarks de un video y predice la clase."""
    print(f"\n  Video: {video_path}")

    landmarks = extract_landmarks(video_path)
    if landmarks is None:
        print("  [!] No se pudieron extraer landmarks")
        return

    print(f"  Frames extraidos: {landmarks.shape[0]}")
    seq = pad_or_truncate(landmarks, seq_len)
    tensor = torch.tensor(seq, dtype=torch.float32).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze()

    pred_idx = probs.argmax().item()
    print(f"  Prediccion: {class_names[pred_idx]}")
    print(f"  Probabilidades:")
    for i, name in enumerate(class_names):
        bar_len = int(probs[i].item() * 30)
        bar = "\u2588" * bar_len + "\u2591" * (30 - bar_len)
        print(f"    {name:20s} |{bar}| {probs[i].item():.4f}")


def predict_synthetic(
    model: nn.Module,
    class_names: list[str],
    seq_len: int,
    device: torch.device,
) -> None:
    """Genera datos sinteticos y prueba el modelo."""
    print("\n[TEST] Predicciones con datos sinteticos aleatorios")
    print("-" * 50)

    num_tests = 5
    for t in range(num_tests):
        rng = np.random.RandomState(seed=t)
        fake_seq = rng.randn(seq_len, NUM_LANDMARKS).astype(np.float32) * 0.3
        tensor = torch.tensor(fake_seq, dtype=torch.float32).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze()

        pred_idx = probs.argmax().item()
        prob_str = " | ".join(
            f"{name}: {probs[i].item():.3f}" for i, name in enumerate(class_names)
        )
        print(f"  Test {t+1}: {class_names[pred_idx]:15s}  [{prob_str}]")


# ═══════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════
def main():
    print("=" * 60)
    print("  Verificacion del Modelo GRU v2")
    print("=" * 60)

    # Device
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        device = torch.device("mps")
        print(f"  Device: MPS")
    else:
        device = torch.device("cpu")
        print(f"  Device: CPU")

    # Cargar modelo
    model_path = str(SCRIPT_DIR / MODEL_FILE)
    print(f"  Modelo: {model_path}")
    model, class_names, seq_len = load_model(model_path, device)

    print(f"\n[OK] Modelo cargado exitosamente")
    print(f"  Clases       : {class_names}")
    print(f"  Seq length   : {seq_len}")
    print(f"  Parametros   : {sum(p.numel() for p in model.parameters()):,}")

    # Verificacion rapida: forward pass con tensor aleatorio
    dummy = torch.randn(1, seq_len, NUM_LANDMARKS, device=device)
    with torch.no_grad():
        out = model(dummy)
    print(f"  Forward pass : OK (output shape: {tuple(out.shape)})")

    # Modo de uso segun argumentos
    video_args = sys.argv[1:]
    if video_args:
        print(f"\n{'='*60}")
        print(f"  Predicciones sobre {len(video_args)} video(s)")
        print(f"{'='*60}")
        for vpath in video_args:
            if not os.path.exists(vpath):
                print(f"\n  [!] Archivo no encontrado: {vpath}")
                continue
            predict_video(model, vpath, class_names, seq_len, device)
    else:
        predict_synthetic(model, class_names, seq_len, device)

    print(f"\n{'='*60}")
    print("  Verificacion completada")
    print(f"{'='*60}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[!] Interrumpido por el usuario.")
        sys.exit(0)
    except Exception as e:
        print(f"\n[FATAL] Error inesperado: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
