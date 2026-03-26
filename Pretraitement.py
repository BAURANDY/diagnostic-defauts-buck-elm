# -*- coding: utf-8 -*-

# Windowing + Labelling + Feature Extraction
# Nouvelle stratégie 252 fichiers
# Fichiers attendus :
#   SIM_FAULT_pattern_XXXXXXXXXX.csv
# avec XXXXXXXXXX = pattern binaire de longueur 10
# Convention :
#   1 = SCF
#   0 = OCF

import numpy as np
import pandas as pd
import re
from pathlib import Path

# =========================================================
# CONFIGURATIONS
# =========================================================

# Dossier contenant les 252 CSV générés par MATLAB
DATA_DIR = Path(r"D:/MEMOIRES/TFE/SIMULATION/DATASETS_ALL_PATTERNS")

# Dossier de sortie pour le dataset final
OUTPUT_DIR = DATA_DIR.parent / "Dataset_Diagnostic"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_SEP = ","

# =========================================================
# MODIFICATION 1
# Choix manuel du ratio d'équilibrage
# Valeurs autorisées : "3:1", "2:1", "1:1"
# =========================================================
BALANCE_RATIO = "3:1"

# Pour reproductibilité du tirage aléatoire des fenêtres normales
RANDOM_STATE = 42

# Paramètres d'échantillonnage / fenêtrage
Fsw = 20000
Te  = 1e-6
FS  = int(round(1 / Te))

PWM_PERIOD_SAMPLES = int(round(FS / Fsw))
NB_PWM_PERIODS_PER_WINDOW = 2
WINDOW_SIZE = PWM_PERIOD_SAMPLES * NB_PWM_PERIODS_PER_WINDOW
STEP = WINDOW_SIZE

# Filtrage temporel
# On enlève toutes les lignes avant 0.01 s
T_MIN = 0.01

# Colonnes attendues dans les CSV générés par MATLAB
TIME_COL = "temps"
CMD_COL  = "Cmd"

FEATURES_CONSIDERED = [
    "Vpv", "Ipv",
    "Vin", "Iin",
    "IL", "IC", "ID",
    "Vbat", "Ibat",
    "VLoad", "ILoad",
]
NUM_FEATURES = len(FEATURES_CONSIDERED)

# Labels de classification du défaut
# 0 = SCF, 1 = OCF
FAULT_LABELS = ["SCF", "OCF"]

# =========================================================
# PARAMETRES DES INTERVALLES FIXES DE DEFAUT
# =========================================================

SIM_DURATION = 1.0
NB_PALIERS = 5
PALIER_DUR = 0.2
FAULT_DURATION = 0.002
FAULT_RELATIVE_POSITIONS = (0.40, 0.80)

NB_FAULT_WINDOWS = NB_PALIERS * len(FAULT_RELATIVE_POSITIONS)

# =========================================================
# REGEX ET METADONNEES
# =========================================================

RE_PATTERN = re.compile(
    r"^SIM_FAULT_pattern_(?P<pattern>[01]{10})\.csv$",
    re.IGNORECASE
)

def parse_meta(filename: str):
    meta = dict(
        pattern_str=None,
        pattern_vec=None,
        has_pattern=False
    )

    m = RE_PATTERN.search(filename)
    if m:
        pattern_str = m.group("pattern")
        meta["pattern_str"] = pattern_str
        meta["pattern_vec"] = np.array([int(bit) for bit in pattern_str], dtype=np.int8)
        meta["has_pattern"] = True

    return meta

# =========================================================
# INTERVALLES FIXES DE DEFAUT
# =========================================================

def build_fault_intervals():
    intervals = []
    idx = 0

    for k in range(NB_PALIERS):
        start_palier = k * PALIER_DUR

        for rel_pos in FAULT_RELATIVE_POSITIONS:
            t_start = start_palier + rel_pos * PALIER_DUR
            t_end   = t_start + FAULT_DURATION

            intervals.append({
                "idx": idx,
                "start": float(t_start),
                "end": float(t_end)
            })
            idx += 1

    return intervals

FAULT_INTERVALS = build_fault_intervals()

def find_fault_interval_index(tc: float):
    for interval in FAULT_INTERVALS:
        if interval["start"] <= tc <= interval["end"]:
            return interval["idx"]
    return -1

# =========================================================
# EXTRACTION DES FEATURES
# =========================================================

def extract_features_window(window_2d: np.ndarray, fs: int, cmd_col_index: int):
    cmd = window_2d[:, cmd_col_index]
    X = np.delete(window_2d, cmd_col_index, axis=1)

    mean = np.mean(X, axis=0)
    mn   = np.min(X, axis=0)
    mx   = np.max(X, axis=0)
    std  = np.std(X, axis=0, ddof=0)

    if X.shape[0] > 1:
        dX = np.diff(X, axis=0) * fs
        dabs_mean = np.mean(np.abs(dX), axis=0)

        duration = (X.shape[0] - 1) / fs
        slope = (X[-1, :] - X[0, :]) / duration
    else:
        dabs_mean = np.zeros((X.shape[1],), dtype=np.float64)
        slope = np.zeros((X.shape[1],), dtype=np.float64)

    feat_analog = np.stack([mean, mn, mx, std, dabs_mean, slope], axis=1).reshape(-1)

    x = (cmd >= 0.5).astype(np.int8)

    if x.size > 1:
        toggle_count = int(np.sum(x[1:] != x[:-1]))
        change_idx = np.flatnonzero(x[1:] != x[:-1]) + 1
    else:
        toggle_count = 0
        change_idx = np.array([], dtype=int)

    starts = np.r_[0, change_idx]
    ends   = np.r_[change_idx, x.size]
    lengths = ends - starts
    values  = x[starts]

    max_run_1 = int(np.max(lengths[values == 1]) if np.any(values == 1) else 0)
    max_run_0 = int(np.max(lengths[values == 0]) if np.any(values == 0) else 0)

    feat_cmd = np.array([max_run_1, max_run_0, toggle_count], dtype=np.float64)

    return np.concatenate([feat_analog.astype(np.float64), feat_cmd], axis=0)

# =========================================================
# MODIFICATION 2
# Fonction d'équilibrage selon le ratio choisi
# Ratio = normales : fautives
# =========================================================

def balance_dataset(
    X_feat,
    y_det,
    y_cls_fault,
    y_cls_fault_full,
    file_id,
    file_id_fault,
    window_center_s,
    window_center_s_fault,
    fault_interval_idx,
    fault_interval_idx_fault,
    file_patterns,
    fault_labels,
    balance_ratio="3:1",
    random_state=42
):
    ratio_map = {
        "3:1": 3,
        "2:1": 2,
        "1:1": 1,
    }

    if balance_ratio not in ratio_map:
        raise ValueError(
            f"Ratio invalide: {balance_ratio}. Valeurs autorisées: {list(ratio_map.keys())}"
        )

    normal_to_fault_ratio = ratio_map[balance_ratio]

    normal_idx = np.where(y_det == 0)[0]
    fault_idx = np.where(y_det == 1)[0]

    n_fault = len(fault_idx)
    n_normal_available = len(normal_idx)
    n_normal_target = normal_to_fault_ratio * n_fault

    if n_fault == 0:
        raise RuntimeError("Aucune fenêtre fautive trouvée. Équilibrage impossible.")

    if n_normal_available < n_normal_target:
        print(f"[AVERTISSEMENT] Pas assez de fenêtres normales pour le ratio {balance_ratio}.")
        print(f"Normales disponibles = {n_normal_available}, normales requises = {n_normal_target}")
        print("Toutes les fenêtres normales disponibles seront utilisées.")
        selected_normal_idx = normal_idx
    else:
        rng = np.random.default_rng(random_state)
        selected_normal_idx = rng.choice(
            normal_idx,
            size=n_normal_target,
            replace=False
        )

    selected_idx = np.concatenate([selected_normal_idx, fault_idx])
    selected_idx = np.sort(selected_idx)

    X_feat_bal = X_feat[selected_idx]
    y_det_bal = y_det[selected_idx]
    y_cls_fault_full_bal = y_cls_fault_full[selected_idx]
    file_id_bal = file_id[selected_idx]
    window_center_s_bal = window_center_s[selected_idx]
    fault_interval_idx_bal = fault_interval_idx[selected_idx]

    fault_mask_bal = (y_det_bal == 1)

    y_cls_fault_bal = y_cls_fault_full_bal[fault_mask_bal]
    file_id_fault_bal = file_id_bal[fault_mask_bal]
    window_center_s_fault_bal = window_center_s_bal[fault_mask_bal]
    fault_interval_idx_fault_bal = fault_interval_idx_bal[fault_mask_bal]

    return (
        X_feat_bal,
        y_det_bal,
        y_cls_fault_bal,
        y_cls_fault_full_bal,
        file_id_bal,
        file_id_fault_bal,
        window_center_s_bal,
        window_center_s_fault_bal,
        fault_interval_idx_bal,
        fault_interval_idx_fault_bal,
        file_patterns,
        fault_labels,
    )

# =========================================================
# CREATION DU DATASET COMPLET
# =========================================================

def build_dataset_from_folder(data_dir: Path):
    files = sorted(data_dir.glob("*.csv"))
    if not files:
        raise RuntimeError(f"Aucun CSV trouvé dans {data_dir}")

    parsed = []
    for fpath in files:
        meta = parse_meta(fpath.name)
        if meta["has_pattern"]:
            parsed.append((fpath, meta))

    if not parsed:
        raise RuntimeError("Aucun fichier CSV valide au format SIM_FAULT_pattern_XXXXXXXXXX.csv")

    X_feat_chunks = []
    y_det_chunks = []
    y_cls_fault_full_chunks = []
    file_id_chunks = []
    window_center_s_chunks = []
    fault_interval_idx_chunks = []

    file_patterns = []

    cmd_col_index = NUM_FEATURES
    feature_dim = None

    for file_id, (fpath, meta) in enumerate(parsed):
        df = pd.read_csv(fpath, sep=CSV_SEP)

        required = [TIME_COL] + FEATURES_CONSIDERED + [CMD_COL]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"{fpath.name}: colonnes manquantes: {missing}")

        df = df[required].dropna().reset_index(drop=True)

        # On conserve seulement les lignes à partir de 0.01 s
        df = df[df[TIME_COL] >= T_MIN].reset_index(drop=True)

        if len(df) < WINDOW_SIZE:
            continue

        t = df[TIME_COL].to_numpy(dtype=np.float64)
        df_sig = df[FEATURES_CONSIDERED + [CMD_COL]]
        arr = df_sig.to_numpy(dtype=np.float64)

        starts = np.arange(0, len(arr) - WINDOW_SIZE + 1, STEP, dtype=int)
        if starts.size == 0:
            continue

        centers = starts + (WINDOW_SIZE // 2)
        t_centers = t[centers]

        if feature_dim is None:
            feature_dim = extract_features_window(
                arr[0:WINDOW_SIZE], FS, cmd_col_index
            ).shape[0]

        n_win = len(starts)

        X_feat_file = np.empty((n_win, feature_dim), dtype=np.float32)
        y_det_file = np.zeros(n_win, dtype=np.int8)
        y_cls_fault_full_file = np.full(n_win, -1, dtype=np.int8)
        file_id_file = np.full(n_win, file_id, dtype=np.int32)
        window_center_s_file = t_centers.astype(np.float64)
        fault_interval_idx_file = np.full(n_win, -1, dtype=np.int8)

        pattern_vec = meta["pattern_vec"]
        file_patterns.append(meta["pattern_str"])

        for i, (s, tc) in enumerate(zip(starts, t_centers)):
            w = arr[s:s+WINDOW_SIZE]

            feat = extract_features_window(w, FS, cmd_col_index)
            X_feat_file[i, :] = feat.astype(np.float32)

            interval_idx = find_fault_interval_index(float(tc))
            fault_interval_idx_file[i] = interval_idx

            if interval_idx >= 0:
                y_det_file[i] = 1
                y_cls_fault_full_file[i] = 0 if pattern_vec[interval_idx] == 1 else 1

        X_feat_chunks.append(X_feat_file)
        y_det_chunks.append(y_det_file)
        y_cls_fault_full_chunks.append(y_cls_fault_full_file)
        file_id_chunks.append(file_id_file)
        window_center_s_chunks.append(window_center_s_file)
        fault_interval_idx_chunks.append(fault_interval_idx_file)

    if not X_feat_chunks:
        raise RuntimeError("Aucune fenêtre n'a été générée. Vérifie les CSV, WINDOW_SIZE et T_MIN.")

    X_feat = np.vstack(X_feat_chunks)
    y_det = np.concatenate(y_det_chunks)
    y_cls_fault_full = np.concatenate(y_cls_fault_full_chunks)
    file_id = np.concatenate(file_id_chunks)
    window_center_s = np.concatenate(window_center_s_chunks)
    fault_interval_idx = np.concatenate(fault_interval_idx_chunks)

    fault_mask = (y_det == 1)
    y_cls_fault = y_cls_fault_full[fault_mask]

    file_id_fault = file_id[fault_mask]
    window_center_s_fault = window_center_s[fault_mask]
    fault_interval_idx_fault = fault_interval_idx[fault_mask]

    fault_labels = np.array(FAULT_LABELS, dtype=object)
    file_patterns = np.array(file_patterns, dtype=object)

    return (
        X_feat,
        y_det,
        y_cls_fault,
        y_cls_fault_full,
        file_id,
        file_id_fault,
        window_center_s,
        window_center_s_fault,
        fault_interval_idx,
        fault_interval_idx_fault,
        file_patterns,
        fault_labels,
    )

# =========================================================
# EXECUTION
# =========================================================

# 1. Construction du dataset complet
(
    X_feat,
    y_det,
    y_cls_fault,
    y_cls_fault_full,
    file_id,
    file_id_fault,
    window_center_s,
    window_center_s_fault,
    fault_interval_idx,
    fault_interval_idx_fault,
    file_patterns,
    fault_labels,
) = build_dataset_from_folder(DATA_DIR)

print("\n=== DATASET COMPLET AVANT EQUILIBRAGE ===")
print("X_feat:", X_feat.shape, "Dfeat =", X_feat.shape[1])
print("y_det:", y_det.shape, "faults =", int(y_det.sum()))
print("y_cls_fault:", y_cls_fault.shape, "K =", len(fault_labels))
print("y_cls_fault_full:", y_cls_fault_full.shape)
print("file_id:", file_id.shape)
print("Nombre de fichiers valides:", len(file_patterns))

# 2. Équilibrage selon le ratio choisi
(
    X_feat,
    y_det,
    y_cls_fault,
    y_cls_fault_full,
    file_id,
    file_id_fault,
    window_center_s,
    window_center_s_fault,
    fault_interval_idx,
    fault_interval_idx_fault,
    file_patterns,
    fault_labels,
) = balance_dataset(
    X_feat=X_feat,
    y_det=y_det,
    y_cls_fault=y_cls_fault,
    y_cls_fault_full=y_cls_fault_full,
    file_id=file_id,
    file_id_fault=file_id_fault,
    window_center_s=window_center_s,
    window_center_s_fault=window_center_s_fault,
    fault_interval_idx=fault_interval_idx,
    fault_interval_idx_fault=fault_interval_idx_fault,
    file_patterns=file_patterns,
    fault_labels=fault_labels,
    balance_ratio=BALANCE_RATIO,
    random_state=RANDOM_STATE
)

print(f"\n=== DATASET APRES EQUILIBRAGE {BALANCE_RATIO} ===")
print("X_feat:", X_feat.shape, "Dfeat =", X_feat.shape[1])
print("y_det:", y_det.shape, "faults =", int(y_det.sum()))
print("y_cls_fault:", y_cls_fault.shape, "K =", len(fault_labels))
print("y_cls_fault_full:", y_cls_fault_full.shape)
print("file_id:", file_id.shape)
print("Nombre de fichiers valides:", len(file_patterns))

n_norm = int(np.sum(y_det == 0))
n_fault = int(np.sum(y_det == 1))
print("Fenêtres normales:", n_norm)
print("Fenêtres fautives:", n_fault)

# =========================================================
# MODIFICATION 3
# Nouveau nom du fichier NPZ
# =========================================================
output_file = OUTPUT_DIR / "Dataset_Diagnostic_Equilibrage.npz"

np.savez_compressed(
    output_file,
    X_feat=X_feat,
    y_det=y_det,
    y_cls_fault=y_cls_fault,
    y_cls_fault_full=y_cls_fault_full,
    file_id=file_id,
    file_id_fault=file_id_fault,
    window_center_s=window_center_s,
    window_center_s_fault=window_center_s_fault,
    fault_interval_idx=fault_interval_idx,
    fault_interval_idx_fault=fault_interval_idx_fault,
    file_patterns=file_patterns,
    fault_labels=fault_labels,
    fs=FS,
    window_size=WINDOW_SIZE,
    step=STEP,
    t_min=T_MIN,
    balance_ratio=BALANCE_RATIO,
    random_state=RANDOM_STATE,
    features_considered=np.array(FEATURES_CONSIDERED + [CMD_COL], dtype=object),
    sim_duration=SIM_DURATION,
    nb_paliers=NB_PALIERS,
    palier_dur=PALIER_DUR,
    fault_duration=FAULT_DURATION,
    fault_relative_positions=np.array(FAULT_RELATIVE_POSITIONS, dtype=np.float64),
)

print(f"Saved: {output_file}")