"""
replicacion_gru_real.py
Reconocimiento de Lenguaje de Senas con GRU — Apple Silicon (MPS)
Basado en arquitectura de investigacion reciente usando redes GRU.

Mejoras v2:
  - Glosses con mas URLs directas disponibles
  - Data augmentation sobre landmarks
  - GRU bidireccional con atencion temporal
  - Class weights, LR scheduler, early stopping
"""

import os
import sys
import copy
import json
import shutil
import tempfile
import urllib.request
import urllib.error
import warnings
from pathlib import Path
from collections import Counter
from difflib import get_close_matches

# Suprimir warnings de MediaPipe/TF/absl antes de importar
os.environ["GLOG_minloglevel"] = "2"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import cv2
import mediapipe as mp_lib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from torchinfo import summary

# ═══════════════════════════════════════════════════════════════
#  Constantes
# ═══════════════════════════════════════════════════════════════
SEQUENCE_LENGTH = 30
POSE_VALUES = 33 * 4          # 132
LEFT_HAND_VALUES = 21 * 3     # 63
RIGHT_HAND_VALUES = 21 * 3    # 63
NUM_LANDMARKS = POSE_VALUES + LEFT_HAND_VALUES + RIGHT_HAND_VALUES  # 258

TARGET_GLOSSES = ["hello", "thank you", "help"]
MAX_VIDEOS_PER_CLASS = 20

NUM_EPOCHS = 80
BATCH_SIZE = 16
LEARNING_RATE = 5e-4
DROPOUT = 0.3
HIDDEN_SIZE = 128
NUM_GRU_LAYERS = 2
FC_HIDDEN = 64
AUGMENT_COPIES = 4
EARLY_STOP_PATIENCE = 10

OUTPUT_FILE = "grafica_real_gru.png"
MODEL_FILE = "sign_language_gru.pt"
WLASL_HF_REPO = "Voxel51/WLASL"
WLASL_GITHUB_JSON = (
    "https://raw.githubusercontent.com/dxli94/WLASL/master/start_kit/WLASL_v0.3.json"
)


# ═══════════════════════════════════════════════════════════════
#  1. Hardware — verificacion MPS
# ═══════════════════════════════════════════════════════════════
def check_mps() -> torch.device:
    print(f"  Python  : {sys.version}")
    print(f"  PyTorch : {torch.__version__}")
    print(f"  NumPy   : {np.__version__}")
    print(f"  OpenCV  : {cv2.__version__}")

    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        device = torch.device("mps")
        # Prueba rapida de sanidad
        try:
            a = torch.randn(4, 4, device=device)
            _ = a @ a.T
            print(f"  Device  : MPS (Apple Silicon) — OK")
        except Exception as e:
            print(f"  [WARN] MPS sanity check failed ({e}), usando CPU")
            device = torch.device("cpu")
    else:
        print("  [WARN] MPS no disponible, usando CPU")
        device = torch.device("cpu")

    return device


# ═══════════════════════════════════════════════════════════════
#  2. Carga de datos — cadena de fallback
# ═══════════════════════════════════════════════════════════════
def try_load_wlasl_huggingface() -> list[dict] | None:
    """Intento 1: HuggingFace datasets library."""
    print("\n[1/3] Intentando cargar via HuggingFace datasets...")
    try:
        from datasets import load_dataset as hf_load

        ds = hf_load(WLASL_HF_REPO, streaming=True)
        samples = []
        split_name = list(ds.keys())[0] if hasattr(ds, "keys") else None
        stream = ds[split_name] if split_name else ds
        for i, row in enumerate(stream):
            gloss = row.get("gloss", row.get("label", None))
            url = row.get("url", row.get("video", None))
            if gloss and url:
                if isinstance(gloss, dict):
                    gloss = gloss.get("label", str(gloss))
                samples.append({"gloss": str(gloss), "url": str(url)})
            if i > 15000:
                break
        if samples:
            print(f"  [OK] {len(samples)} muestras encontradas via HuggingFace")
            return samples
        print("  [!] Dataset cargado pero sin muestras utiles")
        return None
    except Exception as e:
        print(f"  [!] HuggingFace fallo: {e}")
        return None


def try_load_wlasl_github() -> list[dict] | None:
    """Intento 2: JSON original de WLASL desde GitHub."""
    print("\n[2/3] Descargando WLASL JSON desde GitHub...")
    try:
        req = urllib.request.Request(
            WLASL_GITHUB_JSON,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read().decode("utf-8")
        data = json.loads(raw)
        samples = []
        for entry in data:
            gloss = entry.get("gloss", "")
            for inst in entry.get("instances", []):
                url = inst.get("url", "")
                vid = inst.get("video_id", "")
                if gloss and url:
                    samples.append(
                        {"gloss": gloss, "url": url, "video_id": vid}
                    )
        print(f"  [OK] {len(samples)} muestras, "
              f"{len(set(s['gloss'] for s in samples))} glosses unicas")
        return samples if samples else None
    except Exception as e:
        print(f"  [!] GitHub JSON fallo: {e}")
        return None


def find_matching_glosses(
    all_glosses: list[str], targets: list[str]
) -> list[str]:
    """Busca glosses objetivo con match exacto, case-insensitive o fuzzy."""
    unique = list(set(all_glosses))
    lower_map = {g.lower(): g for g in unique}
    found: list[str] = []

    for target in targets:
        if target in unique:
            found.append(target)
            continue
        if target.lower() in lower_map:
            found.append(lower_map[target.lower()])
            continue
        close = get_close_matches(
            target.lower(), list(lower_map.keys()), n=1, cutoff=0.6
        )
        if close:
            found.append(lower_map[close[0]])
            continue

    # Rellenar con glosses frecuentes si faltan
    num_target = len(targets)
    if len(found) < num_target:
        counts = Counter(all_glosses)
        for gloss, _ in counts.most_common():
            if gloss not in found:
                found.append(gloss)
            if len(found) == num_target:
                break

    return found[:num_target]


def _is_direct_video_url(url: str) -> bool:
    """Devuelve True si la URL apunta a un archivo de video directo."""
    yt_domains = ("youtube.com", "youtu.be", "vimeo.com")
    lower = url.lower()
    if any(d in lower for d in yt_domains):
        return False
    return True


def download_video(url: str, output_path: str, timeout: int = 30) -> bool:
    """Descarga un video desde URL directa a archivo local. Valida con OpenCV."""
    if not _is_direct_video_url(url):
        return False
    try:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                    "AppleWebKit/537.36"
                )
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            with open(output_path, "wb") as f:
                while True:
                    chunk = resp.read(8192)
                    if not chunk:
                        break
                    f.write(chunk)
        # Validar que sea video real (suprimir stderr de OpenCV)
        stderr_fd = os.dup(2)
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 2)
        try:
            cap = cv2.VideoCapture(output_path)
            valid = cap.isOpened() and cap.get(cv2.CAP_PROP_FRAME_COUNT) >= 1
            cap.release()
        finally:
            os.dup2(stderr_fd, 2)
            os.close(stderr_fd)
            os.close(devnull)
        return valid
    except Exception:
        return False


# ═══════════════════════════════════════════════════════════════
#  3. Extraccion de landmarks con MediaPipe
# ═══════════════════════════════════════════════════════════════
def extract_landmarks(video_path: str) -> np.ndarray | None:
    """
    Extrae 258 landmarks por frame usando MediaPipe Holistic.
    Retorna array (num_frames, 258) o None si falla.
    """
    mp_holistic = mp_lib.solutions.holistic
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    sequence = []

    # Suprimir stderr de C++ (MediaPipe/TFLite/absl)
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

                # Pose: 33 landmarks x 4 (x, y, z, visibility) -> [0:132]
                if results.pose_landmarks:
                    for i, lm in enumerate(results.pose_landmarks.landmark):
                        b = i * 4
                        row[b] = lm.x
                        row[b + 1] = lm.y
                        row[b + 2] = lm.z
                        row[b + 3] = lm.visibility

                # Mano izquierda: 21 x 3 -> [132:195]
                if results.left_hand_landmarks:
                    for i, lm in enumerate(results.left_hand_landmarks.landmark):
                        b = POSE_VALUES + i * 3
                        row[b] = lm.x
                        row[b + 1] = lm.y
                        row[b + 2] = lm.z

                # Mano derecha: 21 x 3 -> [195:258]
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


def pad_or_truncate(
    seq: np.ndarray, target: int = SEQUENCE_LENGTH
) -> np.ndarray:
    """Estandariza a exactamente `target` frames."""
    n = seq.shape[0]
    if n == target:
        return seq
    if n > target:
        idx = np.linspace(0, n - 1, target, dtype=int)
        return seq[idx]
    pad = np.zeros((target - n, seq.shape[1]), dtype=np.float32)
    return np.vstack([seq, pad])


# ═══════════════════════════════════════════════════════════════
#  3b. Data augmentation sobre landmarks
# ═══════════════════════════════════════════════════════════════
def augment_sequence(
    seq: np.ndarray, rng: np.random.RandomState
) -> np.ndarray:
    """Aplica augmentaciones aleatorias a una secuencia (T, 258)."""
    aug = seq.copy()
    T, F = aug.shape

    # 1. Gaussian noise (p=0.5)
    if rng.rand() < 0.5:
        noise = rng.randn(T, F).astype(np.float32) * 0.01
        aug = aug + noise

    # 2. Scaling (p=0.5) — escalar coordenadas x,y,z
    if rng.rand() < 0.5:
        scale = rng.uniform(0.9, 1.1)
        aug = aug * scale

    # 3. Temporal crop + stretch (p=0.5)
    if rng.rand() < 0.5 and T > 5:
        crop_frac = rng.uniform(0.8, 1.0)
        crop_len = max(5, int(T * crop_frac))
        start = rng.randint(0, T - crop_len + 1)
        cropped = aug[start:start + crop_len]
        # Re-muestrear de vuelta a T frames
        idx = np.linspace(0, crop_len - 1, T, dtype=int)
        aug = cropped[idx]

    # 4. Frame drop (p=0.5) — eliminar 10-20% de frames y re-muestrear
    if rng.rand() < 0.5 and T > 5:
        drop_frac = rng.uniform(0.1, 0.2)
        keep = max(5, int(T * (1 - drop_frac)))
        keep_idx = np.sort(rng.choice(T, size=keep, replace=False))
        dropped = aug[keep_idx]
        idx = np.linspace(0, len(dropped) - 1, T, dtype=int)
        aug = dropped[idx]

    return aug.astype(np.float32)


# ═══════════════════════════════════════════════════════════════
#  4. Datos sinteticos (fallback garantizado)
# ═══════════════════════════════════════════════════════════════
def generate_synthetic_data(
    num_classes: int = 3, samples_per_class: int = 30
) -> tuple[list[np.ndarray], list[int], list[str]]:
    """Genera landmarks sinteticos con patrones distintos por clase."""
    print("\n[SYNTH] Generando datos sinteticos de landmarks...")
    sequences, labels = [], []
    names = [f"synthetic_sign_{chr(65 + c)}" for c in range(num_classes)]

    for c in range(num_classes):
        rng = np.random.RandomState(seed=c * 42)
        base = rng.randn(SEQUENCE_LENGTH, NUM_LANDMARKS).astype(np.float32) * 0.3
        for _ in range(samples_per_class):
            noise = rng.randn(SEQUENCE_LENGTH, NUM_LANDMARKS).astype(np.float32) * 0.1
            sample = base + noise
            # Suavizado temporal (media movil ventana=3)
            for t in range(1, SEQUENCE_LENGTH - 1):
                sample[t] = (sample[t - 1] + sample[t] + sample[t + 1]) / 3.0
            sample = np.clip(sample, -1.0, 1.0)
            sequences.append(sample)
            labels.append(c)

    print(f"  [OK] {len(sequences)} muestras sinteticas generadas")
    return sequences, labels, names


# ═══════════════════════════════════════════════════════════════
#  5. Orquestador de carga de datos
# ═══════════════════════════════════════════════════════════════
def load_dataset_pipeline() -> tuple[list[np.ndarray], list[int], list[str]]:
    """
    Pipeline maestro: intenta datos reales, fallback a sinteticos.
    Aplica data augmentation para multiplicar muestras.
    """
    # Intentar fuentes de metadatos
    samples = try_load_wlasl_huggingface()
    if samples is None:
        samples = try_load_wlasl_github()

    if samples is None:
        print("\n[!] Todas las fuentes de datos fallaron.")
        return generate_synthetic_data()

    # Buscar glosses objetivo
    all_glosses = [s["gloss"] for s in samples]
    target = find_matching_glosses(all_glosses, TARGET_GLOSSES)
    print(f"\n[INFO] Glosses seleccionadas: {target}")

    # Filtrar muestras para las glosses objetivo (URLs directas primero)
    class_map = {g: i for i, g in enumerate(target)}
    filtered: dict[str, list[dict]] = {g: [] for g in target}
    for s in samples:
        if s["gloss"] in class_map and len(filtered[s["gloss"]]) < MAX_VIDEOS_PER_CLASS:
            filtered[s["gloss"]].append(s)

    # Ordenar: URLs directas primero, YouTube al final
    for g in target:
        filtered[g].sort(key=lambda x: (not _is_direct_video_url(x.get("url", "")),))
        direct = sum(1 for x in filtered[g] if _is_direct_video_url(x.get("url", "")))
        yt = len(filtered[g]) - direct
        print(f"  '{g}': {len(filtered[g])} videos ({direct} directos, {yt} YouTube)")
    print("  [INFO] URLs de YouTube requieren yt-dlp, se omiten automaticamente")

    # Descargar y procesar videos
    raw_sequences: list[np.ndarray] = []
    raw_labels: list[int] = []
    temp_dir = tempfile.mkdtemp(prefix="wlasl_")
    success_count = 0

    try:
        for gloss, class_idx in class_map.items():
            items = filtered[gloss]
            class_ok = 0
            for j, item in enumerate(items):
                url = item.get("url", "")
                vid = item.get("video_id", f"v{j}")
                temp_path = os.path.join(temp_dir, f"{vid}.mp4")

                sys.stdout.write(
                    f"\r  Descargando '{gloss}' [{j+1}/{len(items)}] ..."
                )
                sys.stdout.flush()

                ok = download_video(url, temp_path)
                if ok:
                    lm = extract_landmarks(temp_path)
                    if lm is not None:
                        raw_sequences.append(pad_or_truncate(lm))
                        raw_labels.append(class_idx)
                        class_ok += 1
                        success_count += 1

                # Limpiar archivo temporal inmediatamente
                if os.path.exists(temp_path):
                    os.unlink(temp_path)

            print(f"\r  '{gloss}': {class_ok} videos procesados exitosamente"
                  + " " * 20)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    print(f"\n[INFO] Total videos procesados: {success_count}")

    # Si muy pocos, fallback a sinteticos
    if success_count < 6:
        print("[WARN] Muy pocos videos reales, usando datos sinteticos")
        return generate_synthetic_data()

    # Data augmentation — multiplicar dataset
    print(f"\n[AUG] Aplicando {AUGMENT_COPIES} copias augmentadas por video...")
    sequences: list[np.ndarray] = list(raw_sequences)
    labels: list[int] = list(raw_labels)

    rng = np.random.RandomState(seed=123)
    for i, (seq, lab) in enumerate(zip(raw_sequences, raw_labels)):
        for _ in range(AUGMENT_COPIES):
            aug_seq = augment_sequence(seq, rng)
            sequences.append(aug_seq)
            labels.append(lab)

    print(f"  [OK] {len(raw_sequences)} originales -> "
          f"{len(sequences)} muestras totales (x{AUGMENT_COPIES + 1})")

    # Distribucion de clases
    dist = Counter(labels)
    for g, idx in class_map.items():
        print(f"  '{g}': {dist[idx]} muestras")

    return sequences, labels, target


# ═══════════════════════════════════════════════════════════════
#  6. PyTorch Dataset
# ═══════════════════════════════════════════════════════════════
class SignLanguageDataset(Dataset):
    def __init__(self, seqs: list[np.ndarray], labs: list[int]):
        self.X = [torch.tensor(s, dtype=torch.float32) for s in seqs]
        self.y = [torch.tensor(l, dtype=torch.long) for l in labs]

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


# ═══════════════════════════════════════════════════════════════
#  7. Modelo GRU — Bidireccional + Atencion
# ═══════════════════════════════════════════════════════════════
class SignLanguageGRU(nn.Module):
    """
    Arquitectura GRU bidireccional con atencion temporal.

    Input  (B, 30, 258)
       |
    BatchNorm1d sobre features
       |
    GRU bidireccional 2 capas, hidden=128, dropout=0.3
       |
    Atencion temporal -> contexto ponderado (B, 256)
       |
    Linear(256,64) -> ReLU -> Dropout(0.3) -> Linear(64, num_classes)
       |
    Logits (B, num_classes)
    """

    def __init__(
        self,
        input_size: int = NUM_LANDMARKS,
        hidden_size: int = HIDDEN_SIZE,
        num_layers: int = NUM_GRU_LAYERS,
        num_classes: int = 3,
        dropout: float = DROPOUT,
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

        # Atencion temporal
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
        # BatchNorm espera (B, F, T) -> transponer, normalizar, transponer
        x = self.input_bn(x.transpose(1, 2)).transpose(1, 2)

        h0 = torch.zeros(
            self.num_layers * self.num_directions, B, self.hidden_size,
            device=x.device, dtype=x.dtype,
        )
        out, _ = self.gru(x, h0)  # (B, T, hidden * num_directions)

        # Atencion: pesos por timestep
        attn_scores = self.attention(out).squeeze(-1)  # (B, T)
        attn_weights = torch.softmax(attn_scores, dim=1)  # (B, T)
        # Contexto ponderado: sum(attn_weight_t * out_t)
        context = torch.bmm(
            attn_weights.unsqueeze(1), out
        ).squeeze(1)  # (B, gru_out_size)

        return self.classifier(context)


# ═══════════════════════════════════════════════════════════════
#  8. Barra de progreso ASCII
# ═══════════════════════════════════════════════════════════════
def print_progress(
    epoch: int,
    total: int,
    tl: float,
    ta: float,
    vl: float,
    va: float,
    lr: float,
    bar_len: int = 30,
) -> None:
    frac = epoch / total
    filled = int(bar_len * frac)
    bar = "\u2588" * filled + "\u2591" * (bar_len - filled)
    line = (
        f"\rEpoch {epoch:3d}/{total} "
        f"|{bar}| "
        f"TrL:{tl:.4f} TrA:{ta:.4f} "
        f"VaL:{vl:.4f} VaA:{va:.4f} "
        f"LR:{lr:.1e}"
    )
    sys.stdout.write(line)
    sys.stdout.flush()
    if epoch == total:
        print()


# ═══════════════════════════════════════════════════════════════
#  9. Entrenamiento — mejorado
# ═══════════════════════════════════════════════════════════════
def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    train_labels: list[int],
    num_classes: int,
    num_epochs: int = NUM_EPOCHS,
    lr: float = LEARNING_RATE,
) -> tuple[dict[str, list[float]], int]:
    # Class weights — inversamente proporcionales a frecuencia
    class_counts = Counter(train_labels)
    total_samples = sum(class_counts.values())
    weights = torch.tensor(
        [total_samples / class_counts.get(i, 1) for i in range(num_classes)],
        dtype=torch.float32,
    )
    weights = weights / weights.sum() * num_classes
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-5
    )

    history: dict[str, list[float]] = {
        "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": [],
    }

    # Early stopping
    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    patience_counter = 0

    print(f"\n{'='*60}")
    print(f"  Entrenando SignLanguageGRU en {device}")
    print(f"  Epochs: {num_epochs} | Batch: {BATCH_SIZE} | LR: {lr}")
    print(f"  Class weights: {weights.tolist()}")
    print(f"  Early stopping patience: {EARLY_STOP_PATIENCE}")
    print(f"{'='*60}\n")

    for epoch in range(1, num_epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]

        # — Fase de entrenamiento —
        model.train()
        run_loss, correct, total = 0.0, 0, 0
        for seqs, labs in train_loader:
            seqs, labs = seqs.to(device), labs.to(device)
            optimizer.zero_grad()
            out = model(seqs)
            loss = criterion(out, labs)
            loss.backward()
            optimizer.step()

            run_loss += loss.item() * labs.size(0)
            _, pred = torch.max(out, 1)
            total += labs.size(0)
            correct += (pred == labs).sum().item()

        tl = run_loss / max(total, 1)
        ta = correct / max(total, 1)

        # — Fase de validacion —
        model.eval()
        v_loss, v_correct, v_total = 0.0, 0, 0
        with torch.no_grad():
            for seqs, labs in val_loader:
                seqs, labs = seqs.to(device), labs.to(device)
                out = model(seqs)
                loss = criterion(out, labs)
                v_loss += loss.item() * labs.size(0)
                _, pred = torch.max(out, 1)
                v_total += labs.size(0)
                v_correct += (pred == labs).sum().item()

        vl = v_loss / max(v_total, 1)
        va = v_correct / max(v_total, 1)

        history["train_loss"].append(tl)
        history["train_acc"].append(ta)
        history["val_loss"].append(vl)
        history["val_acc"].append(va)

        # LR scheduler
        scheduler.step(vl)

        # Early stopping
        if vl < best_val_loss:
            best_val_loss = vl
            best_epoch = epoch
            patience_counter = 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            patience_counter += 1

        print_progress(epoch, num_epochs, tl, ta, vl, va, current_lr)

        if patience_counter >= EARLY_STOP_PATIENCE:
            print(f"\n  [EARLY STOP] No mejora en {EARLY_STOP_PATIENCE} epochs. "
                  f"Mejor epoch: {best_epoch}")
            break

    # Restaurar mejor modelo
    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"  [OK] Restaurado mejor modelo (epoch {best_epoch}, "
              f"val_loss={best_val_loss:.4f})")

    return history, best_epoch


# ═══════════════════════════════════════════════════════════════
#  10. Visualizacion — grafica doble eje
# ═══════════════════════════════════════════════════════════════
def plot_results(history: dict[str, list[float]], path: str) -> None:
    fig, ax1 = plt.subplots(figsize=(10, 6))
    epochs = range(1, len(history["train_loss"]) + 1)

    c_tl, c_vl = "#1f77b4", "#aec7e8"
    c_ta, c_va = "#ff7f0e", "#ffbb78"

    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Loss", color=c_tl, fontsize=12)
    ax1.plot(epochs, history["train_loss"], color=c_tl, lw=2, label="Train Loss")
    ax1.plot(epochs, history["val_loss"], color=c_vl, lw=2, ls="--", label="Val Loss")
    ax1.tick_params(axis="y", labelcolor=c_tl)

    ax2 = ax1.twinx()
    ax2.set_ylabel("Accuracy", color=c_ta, fontsize=12)
    ax2.plot(epochs, history["train_acc"], color=c_ta, lw=2, label="Train Acc")
    ax2.plot(epochs, history["val_acc"], color=c_va, lw=2, ls="--", label="Val Acc")
    ax2.tick_params(axis="y", labelcolor=c_ta)
    ax2.set_ylim(0, 1.05)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=10)

    plt.title("Sign Language GRU — Training History (v2)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n[OK] Grafica guardada en: {path}")


# ═══════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════
def main():
    print("=" * 60)
    print("  Sign Language Recognition con GRU v2")
    print("  Bidirectional + Attention + Augmentation")
    print("  Apple Silicon (MPS) Accelerated")
    print("=" * 60)

    # 1. Hardware
    device = check_mps()

    # 2. Datos (con augmentation)
    sequences, labels, class_names = load_dataset_pipeline()
    num_classes = len(class_names)
    print(f"\n[INFO] Dataset listo: {len(sequences)} muestras, "
          f"{num_classes} clases")
    print(f"[INFO] Clases: {class_names}")
    print(f"[INFO] Forma de secuencia: ({SEQUENCE_LENGTH}, {NUM_LANDMARKS})")

    # 3. Split train/val
    try:
        X_tr, X_va, y_tr, y_va = train_test_split(
            sequences, labels, test_size=0.2, random_state=42, stratify=labels
        )
    except ValueError:
        X_tr, X_va, y_tr, y_va = train_test_split(
            sequences, labels, test_size=0.2, random_state=42
        )
    print(f"[INFO] Train: {len(X_tr)} | Val: {len(X_va)}")

    # 4. DataLoaders
    tr_ds = SignLanguageDataset(X_tr, y_tr)
    va_ds = SignLanguageDataset(X_va, y_va)
    tr_dl = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True)
    va_dl = DataLoader(va_ds, batch_size=BATCH_SIZE, shuffle=False)

    # 5. Modelo + summary
    model = SignLanguageGRU(num_classes=num_classes).to(device)
    print(f"\n{'='*60}")
    print("  Arquitectura del Modelo (v2 — Bidirectional + Attention)")
    print(f"{'='*60}")
    summary(
        model,
        input_size=(BATCH_SIZE, SEQUENCE_LENGTH, NUM_LANDMARKS),
        col_names=["input_size", "output_size", "num_params"],
        device=str(device),
    )

    # 6. Entrenamiento
    history, best_epoch = train_model(
        model, tr_dl, va_dl, device,
        train_labels=y_tr,
        num_classes=num_classes,
    )

    # 7. Grafica
    out_path = str(Path(__file__).parent / OUTPUT_FILE)
    plot_results(history, out_path)

    # 8. Guardar modelo
    model_path = str(Path(__file__).parent / MODEL_FILE)
    checkpoint = {
        "model_state_dict": model.cpu().state_dict(),
        "class_names": class_names,
        "input_size": NUM_LANDMARKS,
        "hidden_size": HIDDEN_SIZE,
        "num_layers": NUM_GRU_LAYERS,
        "num_classes": num_classes,
        "dropout": DROPOUT,
        "sequence_length": SEQUENCE_LENGTH,
        "bidirectional": True,
        "best_epoch": best_epoch,
        "best_val_loss": history["val_loss"][best_epoch - 1] if best_epoch > 0 else None,
        "best_val_acc": history["val_acc"][best_epoch - 1] if best_epoch > 0 else None,
    }
    torch.save(checkpoint, model_path)
    print(f"[OK] Modelo guardado en: {model_path}")

    # Resumen final
    best_idx = best_epoch - 1 if best_epoch > 0 else -1
    print(f"\n{'='*60}")
    print("  Resultados Finales (mejor epoch)")
    print(f"{'='*60}")
    print(f"  Best Epoch : {best_epoch}")
    print(f"  Train Loss : {history['train_loss'][best_idx]:.4f}")
    print(f"  Train Acc  : {history['train_acc'][best_idx]:.4f}")
    print(f"  Val Loss   : {history['val_loss'][best_idx]:.4f}")
    print(f"  Val Acc    : {history['val_acc'][best_idx]:.4f}")
    print(f"  Grafica    : {out_path}")
    print(f"  Modelo     : {model_path}")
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
