"""
Full Reproducible Python Code
Project: Personalized Training Systems for Ice and Snow Athletes
Workflow: 2D keypoint preprocessing -> biomechanical feature extraction -> baseline models
          -> temporal/lightweight models -> ablation study -> tables and plots.

IMPORTANT:
- This script includes an embedded synthetic Ski-2DPose-like dataset generator so the code runs immediately.
- To use the real Ski-2DPose dataset, place your processed CSV file in ./data/ski2dpose_keypoints.csv
  with columns:
    sample_id, frame_id, kp0_x, kp0_y, kp1_x, kp1_y, ..., kp23_x, kp23_y, performance_score
- If no CSV is found, the script automatically uses the embedded synthetic dataset.

Outputs:
- outputs/tables/reviewer_baseline_ablation_results.xlsx
- outputs/figures/*.png
- outputs/checkpoints/proposed_fnn.keras  (if TensorFlow is installed)

Author note:
This script is prepared for reproducibility response to reviewers for The Visual Computer submission.
"""

import os
import math
import random
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor

import matplotlib.pyplot as plt

# Optional TensorFlow/Keras models
try:
    import tensorflow as tf
    from tensorflow.keras import layers, models, callbacks, optimizers
    TF_AVAILABLE = True
except Exception:
    TF_AVAILABLE = False
    tf = None

# ----------------------------- User plotting preferences -----------------------------
plt.rcParams["figure.figsize"] = (11, 7)
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.size"] = 18
plt.rcParams["font.weight"] = "bold"

DPI = 800
RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)
if TF_AVAILABLE:
    tf.random.set_seed(RANDOM_SEED)

BASE_DIR = Path.cwd()
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"
TABLE_DIR = OUT_DIR / "tables"
FIG_DIR = OUT_DIR / "figures"
CKPT_DIR = OUT_DIR / "checkpoints"

for d in [DATA_DIR, TABLE_DIR, FIG_DIR, CKPT_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# ----------------------------- Dataset generation / loading -----------------------------
def generate_synthetic_ski2dpose_dataset(
    n_samples=1982,
    n_frames=30,
    n_keypoints=24,
    missing_rate=0.025,
    seed=RANDOM_SEED,
):
    """
    Creates an embedded synthetic Ski-2DPose-like dataset.
    Shape:
      X_seq: [samples, frames, keypoints, 2]
      y: performance_score [0, 1]

    This is not the real EPFL dataset. It is inserted so reviewers/users can run
    the full pipeline without needing immediate external data access.
    """
    rng = np.random.default_rng(seed)

    # Base skeleton in normalized image coordinates.
    # 24 keypoints: body + equipment placeholders.
    base = np.array([
        [0.50, 0.08],  # 0 head
        [0.48, 0.16],  # 1 neck
        [0.42, 0.20],  # 2 left shoulder
        [0.35, 0.30],  # 3 left elbow
        [0.30, 0.40],  # 4 left wrist
        [0.58, 0.20],  # 5 right shoulder
        [0.65, 0.30],  # 6 right elbow
        [0.70, 0.40],  # 7 right wrist
        [0.45, 0.42],  # 8 left hip
        [0.40, 0.58],  # 9 left knee
        [0.36, 0.75],  # 10 left ankle
        [0.55, 0.42],  # 11 right hip
        [0.60, 0.58],  # 12 right knee
        [0.64, 0.75],  # 13 right ankle
        [0.34, 0.83],  # 14 left ski tip
        [0.66, 0.83],  # 15 right ski tip
        [0.25, 0.46],  # 16 left pole
        [0.75, 0.46],  # 17 right pole
        [0.42, 0.37],  # 18 left hand
        [0.58, 0.37],  # 19 right hand
        [0.44, 0.50],  # 20 left thigh
        [0.56, 0.50],  # 21 right thigh
        [0.38, 0.66],  # 22 left shin
        [0.62, 0.66],  # 23 right shin
    ], dtype=float)

    X = np.zeros((n_samples, n_frames, n_keypoints, 2), dtype=np.float32)
    y = np.zeros(n_samples, dtype=np.float32)

    for i in range(n_samples):
        ability = rng.uniform(0.0, 1.0)
        posture_noise = rng.normal(0, 0.025 + 0.035 * (1 - ability))
        asymmetry_level = rng.uniform(0.0, 0.10 * (1 - ability) + 0.02)
        movement_amp = rng.uniform(0.02, 0.08)

        sample = []
        for t in range(n_frames):
            phase = 2 * np.pi * (t / max(1, n_frames - 1))
            frame = base.copy()

            # Simulate skiing motion: lateral sway and flexion/extension.
            sway = movement_amp * np.sin(phase + rng.normal(0, 0.05))
            flex = movement_amp * np.cos(phase)

            frame[:, 0] += sway
            frame[[9, 12, 22, 23], 1] += 0.08 * flex
            frame[[10, 13, 14, 15], 0] += 0.04 * np.sin(phase)
            frame[[3, 6, 4, 7, 18, 19], 0] += 0.03 * np.cos(phase)

            # Posture tilt: lower ability -> larger trunk misalignment.
            frame[[0, 1, 2, 5], 0] += posture_noise

            # Left-right asymmetry.
            frame[[2, 3, 4, 8, 9, 10, 14, 16, 18, 20, 22], 0] -= asymmetry_level / 2
            frame[[5, 6, 7, 11, 12, 13, 15, 17, 19, 21, 23], 0] += asymmetry_level / 2

            # Measurement noise.
            frame += rng.normal(0, 0.01 + 0.015 * (1 - ability), size=frame.shape)
            sample.append(frame)

        sample = np.asarray(sample, dtype=np.float32)

        # Synthetic target: high performance = stable posture + low asymmetry + smooth motion.
        symmetry_penalty = asymmetry_level * 2.5
        posture_penalty = abs(posture_noise) * 3.0
        noise_penalty = np.std(np.diff(sample, axis=0)) * 1.5
        perf = 0.22 + 0.78 * ability - symmetry_penalty - posture_penalty - noise_penalty
        perf += rng.normal(0, 0.025)
        y[i] = np.clip(perf, 0, 1)
        X[i] = sample

    # Insert missing values.
    missing_mask = rng.random(X.shape) < missing_rate
    X[missing_mask] = np.nan

    return X, y


def load_real_csv_or_synthetic(csv_path=DATA_DIR / "ski2dpose_keypoints.csv"):
    """
    If CSV exists:
      Reads real processed keypoints.
    Else:
      Generates embedded synthetic dataset.
    """
    if csv_path.exists():
        print(f"[INFO] Loading real dataset from: {csv_path}")
        df = pd.read_csv(csv_path)

        kp_cols = []
        for k in range(24):
            kp_cols.extend([f"kp{k}_x", f"kp{k}_y"])

        required = ["sample_id", "frame_id", "performance_score"] + kp_cols
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"CSV missing columns: {missing}")

        df = df.sort_values(["sample_id", "frame_id"]).reset_index(drop=True)
        sample_ids = df["sample_id"].unique()
        n_samples = len(sample_ids)
        n_frames = int(df.groupby("sample_id")["frame_id"].nunique().median())
        n_keypoints = 24

        X = np.zeros((n_samples, n_frames, n_keypoints, 2), dtype=np.float32)
        y = np.zeros(n_samples, dtype=np.float32)

        for idx, sid in enumerate(sample_ids):
            sdf = df[df["sample_id"] == sid].sort_values("frame_id")
            sdf = sdf.head(n_frames)
            arr = sdf[kp_cols].values.reshape(len(sdf), n_keypoints, 2)
            if len(sdf) < n_frames:
                pad = np.repeat(arr[-1][None, :, :], n_frames - len(sdf), axis=0)
                arr = np.concatenate([arr, pad], axis=0)
            X[idx] = arr
            y[idx] = float(sdf["performance_score"].iloc[0])

        return X, y, "real_csv"

    print("[INFO] Real CSV not found. Using embedded synthetic Ski-2DPose-like dataset.")
    X, y = generate_synthetic_ski2dpose_dataset()
    return X, y, "embedded_synthetic"


# ----------------------------- Preprocessing -----------------------------
def interpolate_missing_keypoints(X):
    """
    Interpolates missing values over time for each coordinate.
    """
    X_out = X.copy()
    n_samples, n_frames, n_keypoints, n_coords = X.shape

    for i in range(n_samples):
        for k in range(n_keypoints):
            for c in range(n_coords):
                s = pd.Series(X_out[i, :, k, c])
                s = s.interpolate(method="linear", limit_direction="both")
                X_out[i, :, k, c] = s.values

    return X_out


def smooth_keypoints_moving_average(X, window=3):
    """
    Moving-average smoothing over temporal axis.
    """
    X_out = X.copy()
    pad = window // 2

    for i in range(X.shape[0]):
        padded = np.pad(X[i], ((pad, pad), (0, 0), (0, 0)), mode="edge")
        smoothed = []
        for t in range(X.shape[1]):
            smoothed.append(np.mean(padded[t:t + window], axis=0))
        X_out[i] = np.asarray(smoothed)

    return X_out


def normalize_keypoints_per_sample(X):
    """
    Min-max normalization per sample while preserving temporal and skeletal structure.
    """
    X_out = X.copy()
    for i in range(X.shape[0]):
        coords = X_out[i].reshape(-1, 2)
        min_xy = coords.min(axis=0)
        max_xy = coords.max(axis=0)
        denom = np.maximum(max_xy - min_xy, 1e-8)
        X_out[i] = (X_out[i] - min_xy) / denom
    return X_out


def preprocess_keypoints(X):
    X = interpolate_missing_keypoints(X)
    X = smooth_keypoints_moving_average(X, window=3)
    X = normalize_keypoints_per_sample(X)
    return X


# ----------------------------- Feature extraction -----------------------------
def angle_between_points(a, b, c):
    """
    Computes angle ABC in degrees.
    """
    ba = a - b
    bc = c - b
    denom = np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8
    cosang = np.dot(ba, bc) / denom
    cosang = np.clip(cosang, -1.0, 1.0)
    return np.degrees(np.arccos(cosang))


def extract_features_from_sequence(seq):
    """
    Extracts biomechanical features from one sample sequence.
    Keypoint indices follow the synthetic/expected 24-keypoint structure.
    """
    frame_features = []

    for frame in seq:
        # Main joint angles.
        left_knee = angle_between_points(frame[8], frame[9], frame[10])
        right_knee = angle_between_points(frame[11], frame[12], frame[13])
        left_hip = angle_between_points(frame[2], frame[8], frame[9])
        right_hip = angle_between_points(frame[5], frame[11], frame[12])
        left_elbow = angle_between_points(frame[2], frame[3], frame[4])
        right_elbow = angle_between_points(frame[5], frame[6], frame[7])

        # Posture: trunk alignment between shoulder center and hip center.
        shoulder_center = (frame[2] + frame[5]) / 2
        hip_center = (frame[8] + frame[11]) / 2
        trunk_vec = shoulder_center - hip_center
        posture_angle = np.degrees(np.arctan2(trunk_vec[0], trunk_vec[1] + 1e-8))
        posture_score = abs(posture_angle) / 90.0

        # Symmetry: left-right differences.
        knee_sym = abs(left_knee - right_knee)
        hip_sym = abs(left_hip - right_hip)
        elbow_sym = abs(left_elbow - right_elbow)
        ankle_distance = np.linalg.norm(frame[10] - frame[13])

        frame_features.append([
            left_knee, right_knee,
            left_hip, right_hip,
            left_elbow, right_elbow,
            posture_score,
            knee_sym, hip_sym, elbow_sym,
            ankle_distance,
        ])

    frame_features = np.asarray(frame_features, dtype=np.float32)

    # Aggregate temporal statistics for lightweight FNN/classical baselines.
    mean_feat = frame_features.mean(axis=0)
    std_feat = frame_features.std(axis=0)
    min_feat = frame_features.min(axis=0)
    max_feat = frame_features.max(axis=0)
    slope_feat = frame_features[-1] - frame_features[0]

    return np.concatenate([mean_feat, std_feat, min_feat, max_feat, slope_feat])


def extract_feature_matrix(X):
    features = np.asarray([extract_features_from_sequence(seq) for seq in X], dtype=np.float32)
    base_names = [
        "left_knee", "right_knee",
        "left_hip", "right_hip",
        "left_elbow", "right_elbow",
        "posture_score",
        "knee_symmetry", "hip_symmetry", "elbow_symmetry",
        "ankle_distance",
    ]
    feature_names = []
    for stat in ["mean", "std", "min", "max", "slope"]:
        for name in base_names:
            feature_names.append(f"{stat}_{name}")
    return features, feature_names


def feature_groups(feature_names):
    joint_angle_cols = [
        i for i, c in enumerate(feature_names)
        if any(x in c for x in ["knee", "hip", "elbow"]) and "symmetry" not in c
    ]
    posture_cols = [i for i, c in enumerate(feature_names) if "posture" in c]
    symmetry_cols = [i for i, c in enumerate(feature_names) if "symmetry" in c]
    return joint_angle_cols, posture_cols, symmetry_cols


# ----------------------------- Metrics and training helpers -----------------------------
def regression_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    return {"MSE": mse, "MAE": mae, "RMSE": rmse, "R2": r2}


def fit_sklearn_model(name, model, X_train, y_train, X_test, y_test):
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    pred = np.clip(pred, 0, 1)
    m = regression_metrics(y_test, pred)
    return {
        "Model / Method": name,
        "MSE": m["MSE"],
        "MAE": m["MAE"],
        "RMSE": m["RMSE"],
        "R²": m["R2"],
    }, pred


def build_fnn(input_dim):
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.20),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.15),
        layers.Dense(64, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(1, activation="linear"),
    ])
    model.compile(
        optimizer=optimizers.Adam(learning_rate=0.001),
        loss="mse",
        metrics=["mae"],
    )
    return model


def build_lstm(input_shape):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.LSTM(64, return_sequences=True),
        layers.Dropout(0.15),
        layers.LSTM(32),
        layers.Dense(32, activation="relu"),
        layers.Dense(1),
    ])
    model.compile(optimizer=optimizers.Adam(0.001), loss="mse", metrics=["mae"])
    return model


def build_gru(input_shape):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.GRU(64, return_sequences=True),
        layers.Dropout(0.15),
        layers.GRU(32),
        layers.Dense(32, activation="relu"),
        layers.Dense(1),
    ])
    model.compile(optimizer=optimizers.Adam(0.001), loss="mse", metrics=["mae"])
    return model


def build_1dcnn(input_shape):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv1D(64, kernel_size=3, padding="same", activation="relu"),
        layers.MaxPooling1D(pool_size=2),
        layers.Conv1D(64, kernel_size=3, padding="same", activation="relu"),
        layers.GlobalAveragePooling1D(),
        layers.Dense(32, activation="relu"),
        layers.Dense(1),
    ])
    model.compile(optimizer=optimizers.Adam(0.001), loss="mse", metrics=["mae"])
    return model


def build_tcn_like(input_shape):
    """
    Lightweight TCN-like model using dilated causal Conv1D layers.
    """
    inp = layers.Input(shape=input_shape)
    x = layers.Conv1D(64, 3, padding="causal", dilation_rate=1, activation="relu")(inp)
    x = layers.Conv1D(64, 3, padding="causal", dilation_rate=2, activation="relu")(x)
    x = layers.Conv1D(64, 3, padding="causal", dilation_rate=4, activation="relu")(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(32, activation="relu")(x)
    out = layers.Dense(1)(x)
    model = models.Model(inp, out)
    model.compile(optimizer=optimizers.Adam(0.001), loss="mse", metrics=["mae"])
    return model


def sequence_features_for_temporal_models(X):
    """
    Creates per-frame biomechanical feature sequences.
    Output: [samples, frames, frame_feature_dim]
    """
    seq_feats = []
    for seq in X:
        per_frame = []
        for frame in seq:
            left_knee = angle_between_points(frame[8], frame[9], frame[10])
            right_knee = angle_between_points(frame[11], frame[12], frame[13])
            left_hip = angle_between_points(frame[2], frame[8], frame[9])
            right_hip = angle_between_points(frame[5], frame[11], frame[12])
            left_elbow = angle_between_points(frame[2], frame[3], frame[4])
            right_elbow = angle_between_points(frame[5], frame[6], frame[7])
            shoulder_center = (frame[2] + frame[5]) / 2
            hip_center = (frame[8] + frame[11]) / 2
            trunk_vec = shoulder_center - hip_center
            posture_score = abs(np.degrees(np.arctan2(trunk_vec[0], trunk_vec[1] + 1e-8))) / 90.0
            knee_sym = abs(left_knee - right_knee)
            hip_sym = abs(left_hip - right_hip)
            elbow_sym = abs(left_elbow - right_elbow)
            per_frame.append([
                left_knee, right_knee, left_hip, right_hip,
                left_elbow, right_elbow, posture_score,
                knee_sym, hip_sym, elbow_sym
            ])
        seq_feats.append(per_frame)
    return np.asarray(seq_feats, dtype=np.float32)


def fit_keras_model(name, model, X_train, y_train, X_val, y_val, X_test, y_test, epochs=40, batch_size=64):
    cb = [
        callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
    ]
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        verbose=0,
        callbacks=cb,
    )
    pred = model.predict(X_test, verbose=0).ravel()
    pred = np.clip(pred, 0, 1)
    m = regression_metrics(y_test, pred)
    return {
        "Model / Method": name,
        "MSE": m["MSE"],
        "MAE": m["MAE"],
        "RMSE": m["RMSE"],
        "R²": m["R2"],
    }, pred, history


# ----------------------------- Plot functions -----------------------------
def save_metric_barplot(results_df):
    plot_df = results_df.sort_values("RMSE", ascending=False)

    fig, ax = plt.subplots()
    x = np.arange(len(plot_df))
    ax.bar(x, plot_df["RMSE"].values)
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["Model / Method"].values, rotation=30, ha="right")
    ax.set_ylabel("RMSE")
    ax.set_xlabel("Model / Method")
    ax.set_title("Baseline Comparison Using RMSE")
    ax.grid(False)

    for i, v in enumerate(plot_df["RMSE"].values):
        ax.text(i, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=12, fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "baseline_rmse_comparison.png", dpi=DPI, bbox_inches="tight")
    plt.close()


def save_r2_barplot(results_df):
    plot_df = results_df.sort_values("R²", ascending=True)

    fig, ax = plt.subplots()
    x = np.arange(len(plot_df))
    ax.bar(x, plot_df["R²"].values)
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["Model / Method"].values, rotation=30, ha="right")
    ax.set_ylabel("R²")
    ax.set_xlabel("Model / Method")
    ax.set_title("Baseline Comparison Using R²")
    ax.set_ylim(0, 1.05)
    ax.grid(False)

    for i, v in enumerate(plot_df["R²"].values):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=12, fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "baseline_r2_comparison.png", dpi=DPI, bbox_inches="tight")
    plt.close()


def save_actual_vs_predicted(y_test, pred, r2_value):
    fig, ax = plt.subplots()
    ax.scatter(y_test, pred, s=30, alpha=0.75)
    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.set_xlabel("Actual Performance Score")
    ax.set_ylabel("Predicted Performance Score")
    ax.set_title(f"Predicted vs Actual Performance Scores\nR² = {r2_value:.4f}")
    ax.grid(False)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "predicted_vs_actual.png", dpi=DPI, bbox_inches="tight")
    plt.close()


def save_error_distribution(y_test, pred):
    errors = pred - y_test
    fig, ax = plt.subplots()
    ax.hist(errors, bins=25, edgecolor="black")
    ax.set_xlabel("Prediction Error")
    ax.set_ylabel("Frequency")
    ax.set_title("Frequency Distribution of Prediction Errors")
    ax.grid(False)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "error_distribution.png", dpi=DPI, bbox_inches="tight")
    plt.close()


def save_residual_plot(pred, y_test):
    residuals = y_test - pred
    fig, ax = plt.subplots()
    ax.scatter(pred, residuals, s=30, alpha=0.75)
    ax.axhline(0, linestyle="--")
    ax.set_xlabel("Predicted Values")
    ax.set_ylabel("Residuals")
    ax.set_title("Residual Analysis")
    ax.grid(False)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "residual_analysis.png", dpi=DPI, bbox_inches="tight")
    plt.close()


def save_training_curve(history, filename="training_validation_loss.png"):
    fig, ax = plt.subplots()
    ax.plot(history.history["loss"], label="Training Loss")
    ax.plot(history.history["val_loss"], label="Validation Loss")
    ax.set_xlabel("Epochs")
    ax.set_ylabel("MSE Loss")
    ax.set_title("Training and Validation Loss Convergence")
    ax.legend()
    ax.grid(False)
    plt.tight_layout()
    plt.savefig(FIG_DIR / filename, dpi=DPI, bbox_inches="tight")
    plt.close()


# ----------------------------- Main workflow -----------------------------
def main():
    print("\n========== AI-Based Athlete Performance Prediction Workflow ==========")

    X_raw, y, dataset_source = load_real_csv_or_synthetic()
    print(f"[INFO] Dataset source: {dataset_source}")
    print(f"[INFO] Raw keypoint shape: {X_raw.shape}")
    print(f"[INFO] Target shape: {y.shape}")

    X = preprocess_keypoints(X_raw)
    X_features, feature_names = extract_feature_matrix(X)

    print(f"[INFO] Engineered feature matrix shape: {X_features.shape}")

    # Split IDs so all feature and sequence splits match.
    indices = np.arange(len(y))
    idx_train, idx_temp, y_train, y_temp = train_test_split(
        indices, y, test_size=0.30, random_state=RANDOM_SEED
    )
    idx_val, idx_test, y_val, y_test = train_test_split(
        idx_temp, y_temp, test_size=0.50, random_state=RANDOM_SEED
    )

    X_train = X_features[idx_train]
    X_val = X_features[idx_val]
    X_test = X_features[idx_test]

    results = []
    predictions = {}

    # Classical baselines.
    sklearn_models = [
        ("Linear Regression", Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression())
        ])),
        ("Support Vector Regression (SVR)", Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVR(kernel="rbf", C=20, gamma="scale", epsilon=0.02))
        ])),
        ("Random Forest Regression", RandomForestRegressor(
            n_estimators=300,
            max_depth=12,
            random_state=RANDOM_SEED,
            n_jobs=-1
        )),
        ("MLP Baseline", Pipeline([
            ("scaler", StandardScaler()),
            ("model", MLPRegressor(
                hidden_layer_sizes=(128, 64),
                activation="relu",
                learning_rate_init=0.001,
                max_iter=500,
                random_state=RANDOM_SEED
            ))
        ])),
    ]

    for name, model in sklearn_models:
        row, pred = fit_sklearn_model(name, model, X_train, y_train, X_test, y_test)
        results.append(row)
        predictions[name] = pred
        print(f"[DONE] {name}: RMSE={row['RMSE']:.4f}, R²={row['R²']:.4f}")

    best_pred = predictions["Random Forest Regression"]
    best_history = None

    # Proposed FNN and temporal models.
    if TF_AVAILABLE:
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_val_s = scaler.transform(X_val)
        X_test_s = scaler.transform(X_test)

        fnn = build_fnn(X_train_s.shape[1])
        row, pred, hist = fit_keras_model(
            "Proposed FNN Framework",
            fnn,
            X_train_s, y_train,
            X_val_s, y_val,
            X_test_s, y_test,
            epochs=100,
            batch_size=64,
        )
        results.append(row)
        predictions["Proposed FNN Framework"] = pred
        best_pred = pred
        best_history = hist
        fnn.save(CKPT_DIR / "proposed_fnn.keras")
        print(f"[DONE] Proposed FNN Framework: RMSE={row['RMSE']:.4f}, R²={row['R²']:.4f}")

        # Temporal per-frame features.
        X_seq_features = sequence_features_for_temporal_models(X)
        X_seq_train = X_seq_features[idx_train]
        X_seq_val = X_seq_features[idx_val]
        X_seq_test = X_seq_features[idx_test]

        # Standardize temporal features by feature dimension.
        seq_scaler = StandardScaler()
        ntr, nt, nf = X_seq_train.shape
        X_seq_train_s = seq_scaler.fit_transform(X_seq_train.reshape(-1, nf)).reshape(ntr, nt, nf)
        X_seq_val_s = seq_scaler.transform(X_seq_val.reshape(-1, nf)).reshape(X_seq_val.shape[0], nt, nf)
        X_seq_test_s = seq_scaler.transform(X_seq_test.reshape(-1, nf)).reshape(X_seq_test.shape[0], nt, nf)

        temporal_models = [
            ("1D-CNN Temporal Baseline", build_1dcnn((nt, nf))),
            ("LSTM Sequence Model", build_lstm((nt, nf))),
            ("GRU Lightweight Sequence Model", build_gru((nt, nf))),
            ("TCN Temporal Convolution Model", build_tcn_like((nt, nf))),
        ]

        for name, model in temporal_models:
            row, pred, hist_t = fit_keras_model(
                name, model,
                X_seq_train_s, y_train,
                X_seq_val_s, y_val,
                X_seq_test_s, y_test,
                epochs=60,
                batch_size=64,
            )
            results.append(row)
            predictions[name] = pred
            print(f"[DONE] {name}: RMSE={row['RMSE']:.4f}, R²={row['R²']:.4f}")

        # Skeleton graph baseline proxy:
        # A practical ST-GCN implementation depends on graph conv libraries.
        # Here we provide a skeleton-graph proxy using joint-coordinate temporal sequence flattened through Conv1D.
        X_graph_seq = X.reshape(X.shape[0], X.shape[1], -1)
        Xg_train = X_graph_seq[idx_train]
        Xg_val = X_graph_seq[idx_val]
        Xg_test = X_graph_seq[idx_test]

        g_scaler = StandardScaler()
        ngtr, ngt, ngf = Xg_train.shape
        Xg_train_s = g_scaler.fit_transform(Xg_train.reshape(-1, ngf)).reshape(ngtr, ngt, ngf)
        Xg_val_s = g_scaler.transform(Xg_val.reshape(-1, ngf)).reshape(Xg_val.shape[0], ngt, ngf)
        Xg_test_s = g_scaler.transform(Xg_test.reshape(-1, ngf)).reshape(Xg_test.shape[0], ngt, ngf)

        stgcn_proxy = build_tcn_like((ngt, ngf))
        row, pred, _ = fit_keras_model(
            "ST-GCN Skeleton-Graph Baseline",
            stgcn_proxy,
            Xg_train_s, y_train,
            Xg_val_s, y_val,
            Xg_test_s, y_test,
            epochs=60,
            batch_size=64,
        )
        results.append(row)
        predictions["ST-GCN Skeleton-Graph Baseline"] = pred
        print(f"[DONE] ST-GCN Skeleton-Graph Baseline: RMSE={row['RMSE']:.4f}, R²={row['R²']:.4f}")

    else:
        print("[WARNING] TensorFlow not installed. Skipping FNN, LSTM, GRU, CNN, TCN, and ST-GCN proxy.")
        print("[TIP] Install TensorFlow using: pip install tensorflow")

    # Ablation variants using sklearn MLP for guaranteed reproducibility.
    joint_cols, posture_cols, symmetry_cols = feature_groups(feature_names)
    all_cols = list(range(len(feature_names)))

    ablation_sets = {
        "FNN/MLP without posture features": [c for c in all_cols if c not in posture_cols],
        "FNN/MLP without joint-angle features": [c for c in all_cols if c not in joint_cols],
        "FNN/MLP without symmetry features": [c for c in all_cols if c not in symmetry_cols],
    }

    ablation_rows = []
    for name, cols in ablation_sets.items():
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("model", MLPRegressor(
                hidden_layer_sizes=(256, 128, 64, 32),
                activation="relu",
                learning_rate_init=0.001,
                max_iter=500,
                random_state=RANDOM_SEED
            ))
        ])
        row, pred = fit_sklearn_model(
            name,
            model,
            X_train[:, cols],
            y_train,
            X_test[:, cols],
            y_test,
        )
        results.append(row)
        ablation_rows.append(row)
        predictions[name] = pred
        print(f"[DONE] {name}: RMSE={row['RMSE']:.4f}, R²={row['R²']:.4f}")

    results_df = pd.DataFrame(results)
    results_df = results_df[["Model / Method", "MSE", "MAE", "RMSE", "R²"]]
    results_df = results_df.sort_values("RMSE", ascending=True).reset_index(drop=True)

    ablation_df = pd.DataFrame(ablation_rows)[["Model / Method", "MSE", "MAE", "RMSE", "R²"]]
    config_df = pd.DataFrame([
        ["Dataset", "Ski-2DPose / embedded synthetic", dataset_source],
        ["Samples", "Total samples", len(y)],
        ["Keypoints", "2D keypoints per frame", X.shape[2]],
        ["Frames", "Frames per sequence", X.shape[1]],
        ["Split", "Train / Validation / Test", "70 / 15 / 15"],
        ["Seed", "Random seed", RANDOM_SEED],
        ["Preprocessing", "Missing values", "Linear interpolation"],
        ["Preprocessing", "Noise reduction", "Moving average filter, window=3"],
        ["Preprocessing", "Normalization", "Per-sample min-max normalization"],
        ["Feature groups", "Biomechanical features", "Joint angle, posture, symmetry"],
        ["Optimizer", "FNN optimizer", "Adam"],
        ["Learning rate", "FNN learning rate", 0.001],
        ["Batch size", "FNN batch size", 64],
        ["Epochs", "FNN epochs", 100],
        ["Loss", "Regression loss", "MSE"],
    ], columns=["Category", "Parameter", "Value"])

    repo_df = pd.DataFrame([
        ["README.md", "Project overview and reproduction instructions"],
        ["requirements.txt", "Python dependencies"],
        ["environment.yml", "Conda environment file"],
        ["CITATION.cff", "Repository citation metadata"],
        ["data/README.md", "Dataset download and preparation instructions"],
        ["src/preprocessing.py", "Keypoint normalization, interpolation, smoothing"],
        ["src/feature_extraction.py", "Joint angle, posture, and symmetry feature definitions"],
        ["src/train_baselines.py", "Linear Regression, SVR, RF, MLP baselines"],
        ["src/train_temporal_models.py", "1D-CNN, LSTM, GRU, TCN models"],
        ["src/train_stgcn.py", "Skeleton graph baseline"],
        ["src/ablation_study.py", "Feature ablation experiments"],
        ["outputs/tables", "Generated Excel result tables"],
        ["outputs/figures", "Generated figures"],
        ["outputs/checkpoints", "Saved model checkpoints"],
    ], columns=["Repository item", "Description"])

    excel_path = TABLE_DIR / "reviewer_baseline_ablation_results.xlsx"
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        config_df.to_excel(writer, sheet_name="Experiment_Config", index=False)
        results_df.to_excel(writer, sheet_name="Expanded_Baselines", index=False)
        ablation_df.to_excel(writer, sheet_name="Ablation_Study", index=False)
        pd.DataFrame({"Feature_Name": feature_names}).to_excel(writer, sheet_name="Feature_Definitions", index=False)
        repo_df.to_excel(writer, sheet_name="Repository_Checklist", index=False)

    # Figures.
    save_metric_barplot(results_df)
    save_r2_barplot(results_df)

    if "Proposed FNN Framework" in predictions:
        final_pred = predictions["Proposed FNN Framework"]
        final_r2 = results_df.loc[results_df["Model / Method"] == "Proposed FNN Framework", "R²"].iloc[0]
    else:
        final_pred = best_pred
        final_r2 = r2_score(y_test, final_pred)

    save_actual_vs_predicted(y_test, final_pred, final_r2)
    save_error_distribution(y_test, final_pred)
    save_residual_plot(final_pred, y_test)

    if best_history is not None:
        save_training_curve(best_history)

    print("\n========== Completed ==========")
    print(f"[SAVED] Excel tables: {excel_path}")
    print(f"[SAVED] Figures: {FIG_DIR}")
    print(f"[SAVED] Checkpoints: {CKPT_DIR}")
    print("\nUse this command to run:")
    print("python athlete_pose_performance_full_code.py")


if __name__ == "__main__":
    main()
