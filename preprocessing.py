import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler


SPLIT_SEED = 42
VALIDATION_FRACTION = 0.2
TRAIN_FILE = 'KDDTrain+.txt'
TRAIN_SHA256 = '1b86d2f957b33082081bba410fe129b475efebcc13c9014c3f447c8271aadf95'
CLASS_ORDER = ('DoS', 'Probe', 'R2L', 'U2R', 'normal')
COLUMN_NAMES = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
    'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
    'num_compromised', 'root_shell', 'su_attempted', 'num_root',
    'num_file_creations', 'num_shells', 'num_access_files', 'num_outbound_cmds',
    'is_host_login', 'is_guest_login', 'count', 'srv_count', 'serror_rate',
    'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate', 'same_srv_rate',
    'diff_srv_rate', 'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
    'dst_host_same_srv_rate', 'dst_host_diff_srv_rate',
    'dst_host_same_src_port_rate', 'dst_host_srv_diff_host_rate',
    'dst_host_serror_rate', 'dst_host_srv_serror_rate', 'dst_host_rerror_rate',
    'dst_host_srv_rerror_rate', 'label', 'difficulty_level',
]
CATEGORICAL_COLUMNS = ['protocol_type', 'service', 'flag']
NUMERIC_COLUMNS = [
    column for column in COLUMN_NAMES
    if column not in CATEGORICAL_COLUMNS + ['label', 'difficulty_level']
]

ATTACK_MAP = {
    'normal': 'normal',
    'back': 'DoS', 'land': 'DoS', 'neptune': 'DoS', 'pod': 'DoS', 'smurf': 'DoS',
    'teardrop': 'DoS', 'mailbomb': 'DoS', 'apache2': 'DoS', 'processtable': 'DoS',
    'udpstorm': 'DoS', 'worm': 'DoS',
    'ipsweep': 'Probe', 'nmap': 'Probe', 'portsweep': 'Probe', 'satan': 'Probe',
    'mscan': 'Probe', 'saint': 'Probe',
    'ftp_write': 'R2L', 'guess_passwd': 'R2L', 'imap': 'R2L', 'multihop': 'R2L',
    'phf': 'R2L', 'spy': 'R2L', 'warezclient': 'R2L', 'warezmaster': 'R2L',
    'sendmail': 'R2L', 'named': 'R2L', 'snmpgetattack': 'R2L', 'snmpguess': 'R2L',
    'xlock': 'R2L', 'xsnoop': 'R2L', 'httptunnel': 'R2L',
    'buffer_overflow': 'U2R', 'loadmodule': 'U2R', 'perl': 'U2R', 'rootkit': 'U2R',
    'ps': 'U2R', 'sqlattack': 'U2R', 'xterm': 'U2R',
}


def transform_features(rows, scaler, encoder):
    """Transform raw rows into numeric features followed by one-hot features."""
    scaled = scaler.transform(rows[NUMERIC_COLUMNS])
    encoded = encoder.transform(rows[CATEGORICAL_COLUMNS])
    return np.hstack([scaled, encoded])


def read_training_data(train_path):
    train_path = Path(train_path)
    if any(p.name.casefold() != TRAIN_FILE.casefold() for p in (train_path, train_path.resolve())):
        raise ValueError(f'Supply the canonical {TRAIN_FILE} file for development.')
    raw = train_path.read_bytes()
    if sha256(raw).hexdigest() != TRAIN_SHA256:
        raise ValueError(f'{TRAIN_FILE} differs from the recorded training file SHA-256.')
    rows = pd.read_csv(BytesIO(raw), names=COLUMN_NAMES)
    if rows.isna().any().any() or not set(rows['label']).issubset(ATTACK_MAP):
        raise ValueError(f'{TRAIN_FILE} has missing values or unexpected labels.')
    return rows


def fit_feature_transforms(train_rows):
    encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    encoder.fit(train_rows[CATEGORICAL_COLUMNS])
    scaler = StandardScaler()
    scaler.fit(train_rows[NUMERIC_COLUMNS])
    return scaler, encoder


def split_development(rows):
    return train_test_split(
        rows, test_size=VALIDATION_FRACTION, random_state=SPLIT_SEED, stratify=rows['label'].map(ATTACK_MAP),
    )


def fit_label_encoder(fit):
    return LabelEncoder().fit(fit['label'].map(ATTACK_MAP))


def encoder_from_schema(columns):
    """Restore the vocabulary and order from the exported one-hot column names."""
    groups = [
        [col.removeprefix(f'{name}_') for col in columns if col.startswith(f'{name}_')]
        for name in CATEGORICAL_COLUMNS
    ]
    if any(not group or len(group) != len(set(group)) or '' in group for group in groups):
        raise ValueError('Invalid one-hot vocabulary.')
    encoder = OneHotEncoder(categories=groups, sparse_output=False, handle_unknown='ignore')
    example = pd.DataFrame([[group[0] for group in groups]], columns=CATEGORICAL_COLUMNS)
    encoder.fit(example)
    if encoder.get_feature_names_out().tolist() != columns:
        raise ValueError('Unexpected one-hot feature order.')
    return encoder


def load_preprocessing(artifact_dir):
    """Load the three preprocessing files from a trusted model bundle."""
    directory = Path(artifact_dir)
    columns = json.loads((directory / 'onehot_columns.json').read_text(encoding='utf-8'))
    labels = json.loads((directory / 'label_map.json').read_text(encoding='utf-8'))
    if labels != {str(i): name for i, name in enumerate(CLASS_ORDER)}:
        raise ValueError('Unexpected class order in the label map.')
    if not isinstance(columns, list) or len(columns) != 84 or not all(isinstance(c, str) for c in columns):
        raise ValueError('Expected an ordered list of 84 one-hot feature names.')
    encoder = encoder_from_schema(columns)
    scaler = joblib.load(directory / 'scaler.pkl')
    feature_names = getattr(scaler, 'feature_names_in_', ())
    if not isinstance(scaler, StandardScaler) or list(feature_names) != NUMERIC_COLUMNS:
        raise ValueError('Unexpected numeric feature schema.')
    return scaler, encoder, CLASS_ORDER


def preprocess_data(train_path, artifact_dir=None):
    train_rows, val_rows = split_development(read_training_data(train_path))
    scaler, encoder = fit_feature_transforms(train_rows)
    label_encoder = fit_label_encoder(train_rows)
    X_train, X_val = (transform_features(part, scaler, encoder) for part in (train_rows, val_rows))
    y_train, y_val = (label_encoder.transform(part['label'].map(ATTACK_MAP)) for part in (train_rows, val_rows))

    if artifact_dir is not None:
        artifact_dir = Path(artifact_dir)
        artifact_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler, artifact_dir / 'scaler.pkl')
        for name, value in (
            ('onehot_columns.json', encoder.get_feature_names_out().tolist()),
            ('label_map.json', dict(enumerate(label_encoder.classes_.tolist()))),
        ):
            (artifact_dir / name).write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')

    return X_train, y_train, X_val, y_val, label_encoder.classes_
