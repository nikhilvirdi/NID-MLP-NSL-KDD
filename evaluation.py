from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

from model import load_model
from preprocessing import load_preprocessing, transform_features


def load_artifacts(artifact_dir='artifacts', *, initial=False):
    """Return the model, fitted feature transforms, and output class order."""
    directory = Path(artifact_dir)
    scaler, encoder, classes = load_preprocessing(directory)
    return load_model(directory / 'model.pth', initial=initial), scaler, encoder, classes


def inference_inputs(rows, scaler, encoder):
    return torch.from_numpy(transform_features(rows, scaler, encoder).astype(np.float32))


def predict_labels(rows, model, scaler, encoder, classes):
    logits = inference_logits(model, inference_inputs(rows, scaler, encoder))
    return [classes[i] for i in logits.argmax(dim=1).tolist()]


def array_digest(arrays):
    """Hash ordered names, dtypes, shapes, and bytes as in the frozen benchmark."""
    digest = sha256()
    for name, value in arrays:
        values = np.ascontiguousarray(value)
        schema = json.dumps([str(name), values.dtype.str, list(values.shape)], indent=2, sort_keys=True)
        digest.update((schema + '\n').encode('utf-8'))
        digest.update(values.tobytes())
    return digest.hexdigest()


def model_digest(model):
    return array_digest((key, tensor.detach().cpu().numpy()) for key, tensor in model.state_dict().items())


def inference_logits(model, features):
    model.eval()
    with torch.inference_mode():
        return model(features)


def evaluate_model(model, features, labels, class_names):
    outputs = inference_logits(model, features)
    loss = torch.nn.functional.cross_entropy(outputs, labels).item()
    predicted = outputs.argmax(dim=1)

    accuracy = (predicted == labels).sum().item() / len(labels)
    report = classification_report(labels, predicted, target_names=class_names, digits=4)
    return loss, accuracy, report


def validation_metrics(targets, predictions, class_names):
    labels = range(len(class_names))
    matrix = confusion_matrix(targets, predictions, labels=labels)
    report = classification_report(
        targets, predictions, labels=labels, target_names=class_names,
        output_dict=True, zero_division=0,
    )
    minority_counts = {}
    for name in ('R2L', 'U2R'):
        index = class_names.index(name)
        correct = int(matrix[index, index])
        predicted = int(matrix[:, index].sum())
        actual = int(matrix[index, :].sum())
        minority_counts[name] = {
            'predicted': predicted, 'true_positives': correct,
            'false_positives': predicted - correct, 'false_negatives': actual - correct,
        }
    return {
        'report': report,
        'confusion_matrix': matrix.tolist(),
        'minority_counts': minority_counts,
    }


def evaluate_checkpoint(model, features, labels, class_names):
    logits = inference_logits(model, features)
    loss = torch.nn.functional.cross_entropy(logits, labels).item()
    return {
        'validation_loss': loss,
        **validation_metrics(labels.numpy(), logits.argmax(dim=1).numpy(), class_names),
    }
