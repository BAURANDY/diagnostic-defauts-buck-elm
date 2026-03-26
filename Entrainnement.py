# -*- coding: utf-8 -*-

# Train_Dataset_Colab
# ELM Training sur Google Colab
# Classification multiclasse
# Codes des classes :
#   0 = Normal
#   1 = SCF
#   2 = OCF
# Séparation PAR FICHIERS :
#   Train = 80%
#   Test = 20%

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from google.colab import drive
drive.mount('/content/drive')

# =========================================================
# CONFIGURATION
# =========================================================

# Dossier contenant les fichiers NPZ sur Google Drive
DATA_DIR = Path(r"/content/drive/MyDrive/Colab Notebooks/Datatset_Diagnostic")

# Choix du dataset à charger
DATASET_NAME = "Dataset_Diagnostic_Equilibrage_1to1.npz"

# Dossier de sortie séparé pour les résultats d'entraînement
OUTPUT_DIR = Path(r"/content/drive/MyDrive/Colab Notebooks/Train_Dataset_Colab")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Paramètres de séparation par fichiers
TRAIN_RATIO = 0.80
TEST_RATIO = 0.20
RANDOM_STATE = 42

# Paramètres ELM multiclasse
MULTI_HIDDEN = 300
MULTI_ACT = "tanh"
MULTI_SEED = 0

# Couleur des matrices de confusion
CMAP_NAME = "Blues"

# =========================================================
# FONCTION D'AFFICHAGE DES MATRICES DE CONFUSION
# =========================================================

def plot_confusion_matrix(cm, labels, title, figsize=(4, 3), cmap=CMAP_NAME):
    plt.figure(figsize=figsize)
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap=cmap,
        cbar=True,
        xticklabels=labels,
        yticklabels=labels
    )
    plt.title(title)
    plt.xlabel("Predicted Labels")
    plt.ylabel("True Labels")
    plt.xticks(rotation=0)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()

# =========================================================
# CHARGEMENT DU DATASET
# =========================================================

dataset_path = DATA_DIR / DATASET_NAME

if not dataset_path.exists():
    raise FileNotFoundError(f"Fichier introuvable : {dataset_path}")

D = np.load(dataset_path, allow_pickle=True)

required_keys = ["X_feat", "y_det", "y_cls_fault_full", "file_id", "fault_labels"]
missing_keys = [k for k in required_keys if k not in D.files]
if missing_keys:
    raise KeyError(f"Clés manquantes dans le NPZ : {missing_keys}")

X_feat = D["X_feat"].astype(np.float64)
selected_cols = [18]   # IL_mean
# Vin
#selected_cols = [12, 16]   # Vin_mean, Vin_dabs_mean
# Iin
#selected_cols = [18, 22]   # Iin_mean, Iin_dabs_mean
# IL
#selected_cols = [24, 28]   # IL_mean, IL_dabs_mean
# Vbat
#selected_cols = [42, 46]   # Vbat_mean, Vbat_dabs_mean
X_feat = X_feat[:, selected_cols]

y_det = D["y_det"].astype(int)
y_cls_fault_full = D["y_cls_fault_full"].astype(int)
file_id = D["file_id"].astype(int)
fault_labels = list(D["fault_labels"])

# 0 = Normal, 1 = SCF, 2 = OCF
y_multi = np.zeros_like(y_det, dtype=int)
y_multi[y_cls_fault_full == 0] = 1
y_multi[y_cls_fault_full == 1] = 2

print("=== CHARGEMENT DU DATASET ===")
print("Fichier chargé :", dataset_path.name)
print("Chemin complet :", dataset_path)
print("X_feat :", X_feat.shape)
print("y_det :", y_det.shape)
print("y_cls_fault_full :", y_cls_fault_full.shape)
print("y_multi :", y_multi.shape)
print("file_id :", file_id.shape)
print("fault_labels :", fault_labels)
print("Classes finales :", [0, 1, 2])

if len(X_feat) != len(y_multi):
    raise ValueError("Incohérence : len(X_feat) != len(y_multi)")

# =========================================================
# SEPARATION PAR FICHIERS
# =========================================================

unique_files = np.unique(file_id)
n_files = len(unique_files)

if n_files < 2:
    raise ValueError("Pas assez de fichiers pour faire une séparation train/test.")

# 80% train, 20% test
train_files, test_files = train_test_split(
    unique_files,
    test_size=TEST_RATIO,
    random_state=RANDOM_STATE,
    shuffle=True
)

print("\n=== SEPARATION PAR FICHIERS ===")
print("Nombre total de fichiers :", n_files)
print("Fichiers train :", len(train_files))
print("Fichiers test  :", len(test_files))

mask_train = np.isin(file_id, train_files)
mask_test = np.isin(file_id, test_files)

# =========================================================
# CLASSE ELM
# =========================================================

class ExtremeLearningMachine:
    def __init__(self, num_hidden_neurons=50, activation_function='tanh', seed=0):
        self.num_hidden_neurons = int(num_hidden_neurons)
        self.activation_function = activation_function
        self.seed = int(seed)

        self.input_weights = None
        self.biases = None
        self.output_weights = None

    def _activation(self, x):
        if self.activation_function == 'sigmoid':
            return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))
        elif self.activation_function == 'tanh':
            return np.tanh(x)
        elif self.activation_function == 'relu':
            return np.maximum(0.0, x)
        else:
            raise ValueError("Unsupported activation. Choose 'sigmoid', 'tanh', 'relu'.")

    def fit(self, X, Y):
        rng = np.random.default_rng(self.seed)
        _, D = X.shape

        self.input_weights = rng.standard_normal((self.num_hidden_neurons, D)).astype(np.float64)
        self.biases = rng.standard_normal((self.num_hidden_neurons,)).astype(np.float64)

        H = self._activation(X @ self.input_weights.T + self.biases[None, :])
        self.output_weights = np.linalg.pinv(H) @ Y

    def predict_scores(self, X):
        H = self._activation(X @ self.input_weights.T + self.biases[None, :])
        return H @ self.output_weights

    def predict_proba(self, X):
        Y = self.predict_scores(X)
        Y = Y - Y.max(axis=1, keepdims=True)
        expY = np.exp(Y)
        return expY / expY.sum(axis=1, keepdims=True)

    def predict_classes(self, X):
        P = self.predict_proba(X)
        return np.argmax(P, axis=1)

# =========================================================
# CLASSIFICATION MULTICLASSE : 0 / 1 / 2
# =========================================================

print("\n=== CLASSIFICATION MULTICLASSE ===")

X_train = X_feat[mask_train]
X_test = X_feat[mask_test]

y_train = y_multi[mask_train]
y_test = y_multi[mask_test]

enc_multi = OneHotEncoder(sparse_output=False)
Y_train = enc_multi.fit_transform(y_train.reshape(-1, 1))
Y_test = enc_multi.transform(y_test.reshape(-1, 1))

print("Tailles classification multiclasse")
print("Train :", X_train.shape, Y_train.shape)
print("Test  :", X_test.shape, Y_test.shape)

sc_multi = StandardScaler()
X_train_N = sc_multi.fit_transform(X_train)
X_test_N = sc_multi.transform(X_test)

elm_multi = ExtremeLearningMachine(
    num_hidden_neurons=MULTI_HIDDEN,
    activation_function=MULTI_ACT,
    seed=MULTI_SEED
)
elm_multi.fit(X_train_N, Y_train)

y_true_test = y_test
y_pred_test = elm_multi.predict_classes(X_test_N)
acc_test = accuracy_score(y_true_test, y_pred_test)
cm_test = confusion_matrix(y_true_test, y_pred_test)

print("\n=== REPORT TEST : 0 / 1 / 2 ===")
print("Accuracy test :", acc_test)
print(classification_report(
    y_true_test,
    y_pred_test,
    target_names=["0", "1", "2"],
    zero_division=1
))
print("Matrice de confusion test :")
print(cm_test)

plot_confusion_matrix(
    cm_test,
    labels=["0", "1", "2"],
    title="Confusion Matrix"
)

print("\nMapping code -> label")
print("0 -> Normal")
print("1 -> SCF")
print("2 -> OCF")

# =========================================================
# SAUVEGARDE DU DEPLOIEMENT
# =========================================================

dataset_stem = dataset_path.stem
deploy_filename = f"ELM_deploy_{dataset_stem}.npz"
deploy_path = OUTPUT_DIR / deploy_filename

deploy = {
    "multi": {
        "W": elm_multi.input_weights,
        "b": elm_multi.biases,
        "Beta": elm_multi.output_weights,
        "act": elm_multi.activation_function,
        "mu": sc_multi.mean_,
        "sig": sc_multi.scale_,
        "K": 3,
    },
    "class_labels": np.array(["0", "1", "2"], dtype=object),
    "source_dataset": np.array(dataset_path.name, dtype=object),
    "split_info": np.array("Split par fichiers | Train=80%, Test=20%", dtype=object),
    "train_files": train_files,
    "test_files": test_files,
}

np.savez(
    deploy_path,
    multi=deploy["multi"],
    class_labels=deploy["class_labels"],
    source_dataset=deploy["source_dataset"],
    split_info=deploy["split_info"],
    train_files=deploy["train_files"],
    test_files=deploy["test_files"],
)

print("\n=== SAUVEGARDE ===")
print("Fichier de déploiement sauvegardé :", deploy_path)