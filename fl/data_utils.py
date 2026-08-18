"""
data_utils.py
-------------
Loads and preprocesses the TON_IoT Network Dataset for FL simulation.

Dataset: train_test_network.csv (211,043 rows, 44 columns)
Source : https://www.kaggle.com/datasets/arnobbhowmik/ton-iot-network-dataset

Each FL client (IoT device) receives a non-IID shard --
meaning it only sees traffic from certain traffic classes,
simulating how different IoT devices handle different network patterns.
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from typing import List, Tuple


# -- Columns to drop (non-numeric / identifier columns) -----------------------
DROP_COLS = [
    'ts', 'src_ip', 'dst_ip',          # timestamps and IP addresses
    'src_port', 'dst_port',             # ports (treated as IDs not features)
    'label',                            # binary label (we use 'type' instead)
    'dns_query', 'ssl_subject',         # high-cardinality string fields
    'ssl_issuer', 'http_uri',
    'http_referrer', 'http_user_agent',
    'http_orig_mime_types', 'http_resp_mime_types',
    'weird_name', 'weird_addl',
]

# -- Target label column -------------------------------------------------------
LABEL_COL = 'type'

# Neutral mapping for IoT traffic classes
LABEL_MAPPING = {
    'normal':     'Normal Traffic',
    'backdoor':   'Traffic Class 1',
    'ddos':       'Traffic Class 2',
    'dos':        'Traffic Class 3',
    'injection':  'Traffic Class 4',
    'mitm':       'Traffic Class 5',
    'password':   'Traffic Class 6',
    'ransomware': 'Traffic Class 7',
    'scanning':   'Traffic Class 8',
    'xss':        'Traffic Class 9',
}


def load_ton_iot(
    csv_path: str,
    sample_size: int = 10000,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, int, int, List[str]]:
    """
    Load and preprocess TON_IoT train_test_network.csv.

    Steps:
      1. Load CSV
      2. Drop non-numeric / identifier columns
      3. One-hot encode remaining categorical columns (proto, service,
         conn_state, ssl_*, http_method, ...)
      4. Encode traffic class labels (type column) as integers
      5. Normalise numeric columns with StandardScaler (one-hot columns
         are left as 0/1)
      6. Stratified sample to `sample_size` rows (keeps class balance)

    Returns:
      X            : np.ndarray (N, input_dim)
      y            : np.ndarray (N,) integer labels
      input_dim    : number of features (for model init)
      num_classes  : number of unique traffic classes (for model init)
      class_names  : list of traffic class names (for display)
    """
    assert os.path.exists(csv_path), (
        f"Dataset not found at: {csv_path}\n"
        f"Download from: https://www.kaggle.com/datasets/arnobbhowmik/ton-iot-network-dataset\n"
        f"Place it at:   data/train_test_network.csv"
    )

    print(f"  Loading TON_IoT dataset from {csv_path} ...")
    df = pd.read_csv(csv_path, low_memory=False)
    print(f"  Raw shape: {df.shape}")

    # -- Drop unwanted columns --
    drop_existing = [c for c in DROP_COLS if c in df.columns]
    df = df.drop(columns=drop_existing)

    # -- Separate label & map to neutral traffic classes --
    assert LABEL_COL in df.columns, f"Column '{LABEL_COL}' not found. Available: {df.columns.tolist()}"
    y_raw = df[LABEL_COL].astype(str).str.strip().str.lower().map(lambda s: LABEL_MAPPING.get(s, s))
    df = df.drop(columns=[LABEL_COL])

    # -- Fill NaNs before splitting numeric vs categorical --
    df = df.fillna(0)

    # -- One-hot encode the remaining categorical columns --
    cat_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
    num_cols = [c for c in df.columns if c not in cat_cols]
    print(f"  Categorical columns (one-hot): {len(cat_cols)} | "
          f"Numeric columns (scaled): {len(num_cols)}")

    # -- Log1p transform on skewed numeric features to normalise dynamic range --
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0)
        if df[c].max() > 50:
            df[c] = np.log1p(np.maximum(df[c].values, 0))

    df_cat = pd.get_dummies(df[cat_cols].astype(str), columns=cat_cols) if cat_cols else pd.DataFrame(index=df.index)
    df_num = df[num_cols].astype(np.float32)

    # -- Encode traffic class labels --
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y_raw)
    class_names = label_encoder.classes_.tolist()
    num_classes = len(class_names)

    print(f"  Traffic classes ({num_classes}): {class_names}")

    # -- Normalise numeric features only; one-hot columns are left as 0/1 --
    scaler = StandardScaler()
    X_num = scaler.fit_transform(df_num.values.astype(np.float32))
    X_cat = df_cat.values.astype(np.float32)
    X = np.concatenate([X_num, X_cat], axis=1)
    input_dim = X.shape[1]

    # -- Stratified sample (keep dataset manageable) --
    np.random.seed(random_state)
    indices = _stratified_sample(y_encoded, sample_size)
    X = X[indices]
    y = y_encoded[indices]

    print(f"  Final shape: X={X.shape}, y={y.shape}")
    return X, y, input_dim, num_classes, class_names


def split_non_iid(
    X: np.ndarray,
    y: np.ndarray,
    num_clients: int,
    class_names: List[str],
    classes_per_client: int = 4,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Split dataset into non-IID shards by traffic class.

    Each client (IoT device) is assigned a different subset of traffic classes --
    simulating how a smart thermostat sees different network patterns than a camera.
    """
    num_classes = len(np.unique(y))
    shards = []

    for i in range(num_clients):
        assigned = [
            (i * classes_per_client + j) % num_classes
            for j in range(classes_per_client)
        ]
        mask = np.isin(y, assigned)
        X_c, y_c = X[mask], y[mask]

        # Fallback: ensure minimum samples
        if len(X_c) < 20:
            X_c, y_c = X[:20], y[:20]

        assigned_names = [class_names[a] for a in assigned]
        shards.append((X_c, y_c))
        print(f"  Client {i}: {len(X_c):>6} samples | "
              f"traffic classes: {assigned_names}")

    return shards


# -- Internal helper -----------------------------------------------------------

def _stratified_sample(y: np.ndarray, n: int) -> np.ndarray:
    """Sample n indices with class-proportional representation."""
    classes, counts = np.unique(y, return_counts=True)
    total = len(y)
    indices = []

    for cls, count in zip(classes, counts):
        cls_idx = np.where(y == cls)[0]
        n_cls = max(1, int(n * count / total))
        sampled = np.random.choice(cls_idx, size=min(n_cls, len(cls_idx)), replace=False)
        indices.append(sampled)

    idx = np.concatenate(indices)
    np.random.shuffle(idx)
    return idx[:n]