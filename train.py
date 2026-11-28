import argparse
import random
from copy import deepcopy
from dataclasses import dataclass, replace
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch import nn, optim
from torch.utils.data import BatchSampler, DataLoader, TensorDataset

from evaluation import evaluate_model
from model import INPUT_DIM, NUM_CLASSES, IntrusionMLP, IntrusionMLPEnhanced
from preprocessing import preprocess_data


SEED = 42
NUM_THREADS = 2


@dataclass(frozen=True)
class MLPConfig:
    learning_rate: float = 0.001
    batch_size: int = 64
    hidden: tuple[int, ...] = (128, 64)
    dropout: float = 0.30
    weight_decay: float = 0.0001
    patience: int | None = 3

    @property
    def max_epochs(self):
        return 10 if self.patience is None else 30


ENHANCED = MLPConfig()
MODEL_CONFIGS = {
    'initial': replace(ENHANCED, dropout=0.0, weight_decay=0.0, patience=None),
    'enhanced': ENHANCED,
    'lower-lr': replace(ENHANCED, learning_rate=0.0005),
}
DEFAULT_MODEL = 'lower-lr'


class BatchNormSafeSampler(BatchSampler):
    def __iter__(self):
        batches = iter(super().__iter__())
        yield from islice(batches, len(self) - 2)
        full, tail = next(batches), next(batches)
        yield full[:-1]
        yield [full[-1], *tail]


def rebalance_batchnorm(loader):
    if len(loader.dataset) % loader.batch_size != 1:
        return loader
    sampler = BatchNormSafeSampler(loader.sampler, loader.batch_size, drop_last=False)
    return DataLoader(loader.dataset, batch_sampler=sampler)


def make_train_loader(X_train, y_train, class_names, *, batch_size=64):
    u2r_class_index = list(class_names).index('U2R')
    u2r_indices = np.flatnonzero(y_train == u2r_class_index)
    repeated = np.tile(u2r_indices, 20)
    dataset = TensorDataset(
        torch.tensor(np.vstack([X_train, X_train[repeated]]), dtype=torch.float32),
        torch.tensor(np.concatenate([y_train, y_train[repeated]]), dtype=torch.long),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


def build_model(config, input_dim=INPUT_DIM):
    if config.patience is None:
        return IntrusionMLP(input_dim=input_dim, num_classes=NUM_CLASSES)
    if config.hidden == ENHANCED.hidden:
        return IntrusionMLPEnhanced(input_dim=input_dim, num_classes=NUM_CLASSES, dropout_p=config.dropout)
    layers = []
    for width in config.hidden:
        layers.extend([nn.Linear(input_dim, width), nn.BatchNorm1d(width), nn.ReLU(), nn.Dropout(config.dropout)])
        input_dim = width
    return nn.Sequential(*layers, nn.Linear(input_dim, NUM_CLASSES))


def fit_model(loader, X_val, y_val, config, *, class_weights=None, input_dim=INPUT_DIM):
    """Fit one preset. An enhanced checkpoint is chosen exclusively by validation loss."""
    torch.manual_seed(SEED)
    model = build_model(config, input_dim)
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    val_criterion = nn.CrossEntropyLoss()
    train_criterion = val_criterion if class_weights is None else nn.CrossEntropyLoss(weight=class_weights)
    train_losses, val_losses = [], []
    best_state, best_epoch, best_loss = None, 0, float('inf')

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        total_loss = 0.0
        for batch_X, batch_y in loader:
            optimizer.zero_grad()
            loss = train_criterion(model(batch_X), batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        train_losses.append(total_loss / len(loader))
        if config.patience is None:
            print(f'Epoch {epoch}/{config.max_epochs} - Average Loss: {train_losses[-1]:.4f}')
            continue

        model.eval()
        with torch.no_grad():
            val_loss = val_criterion(model(X_val), y_val).item()
        val_losses.append(val_loss)
        print(f'Epoch {epoch}/{config.max_epochs} - Train Loss: {train_losses[-1]:.4f} - Validation Loss: {val_loss:.4f}')
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = deepcopy(model.state_dict())
        elif epoch - best_epoch >= config.patience:
            print(f'\nEarly stopping triggered after epoch {epoch}. Best validation loss: {best_loss:.4f}')
            break

    if config.patience is not None:
        if best_state is None:
            raise RuntimeError('Training did not produce a finite validation checkpoint.')
        model.load_state_dict(best_state)
        print(f'\nRestored epoch {best_epoch} with validation loss {best_loss:.4f}.')
    return model, train_losses, val_losses


def train_model(train_loader, X_val, y_val, *, initial=False, class_weights=None, input_dim=INPUT_DIM):
    """Retain the established training API for the research runners."""
    config = MODEL_CONFIGS['initial' if initial else 'enhanced']
    return fit_model(train_loader, X_val, y_val, config, class_weights=class_weights, input_dim=input_dim)


def main():
    parser = argparse.ArgumentParser(description='Train and validate a frozen MLP preset using KDDTrain+.txt.')
    parser.add_argument('train_file', type=Path, help='Path to KDDTrain+.txt')
    parser.add_argument('--artifact-dir', type=Path, help='New bundle directory (default: runs/<model>)')
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument('--model', choices=MODEL_CONFIGS, default=DEFAULT_MODEL)
    choice.add_argument('--initial', action='store_true', help='Alias for --model initial.')
    args = parser.parse_args()
    name = 'initial' if args.initial else args.model
    config = MODEL_CONFIGS[name]
    output = args.artifact_dir or Path('runs') / name
    if output.exists():
        parser.error(f'Choose a new artifact directory. {output} already exists.')

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(NUM_THREADS)
    torch.use_deterministic_algorithms(True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(NUM_THREADS), TemporaryDirectory(dir=output.parent) as scratch:
        bundle = Path(scratch) / 'bundle'
        X_train, y_train, X_val, y_val, class_names = preprocess_data(args.train_file, bundle)
        if X_train.shape[1] != INPUT_DIM or X_val.shape[1] != INPUT_DIM or len(class_names) != NUM_CLASSES:
            raise ValueError('The MLP presets require the full KDDTrain+ feature and family schema.')
        loader = make_train_loader(X_train, y_train, class_names, batch_size=config.batch_size)
        if config.patience is not None:
            loader = rebalance_batchnorm(loader)
        features = torch.tensor(X_val, dtype=torch.float32)
        targets = torch.tensor(y_val, dtype=torch.long)
        model, _, _ = fit_model(loader, features, targets, config)
        loss, accuracy, report = evaluate_model(model, features, targets, class_names)
        print(f'Validation loss: {loss:.6f}')
        print(f'Validation accuracy: {accuracy:.4%}')
        print(report)
        torch.save(model.state_dict(), bundle / 'model.pth')
        bundle.rename(output)


if __name__ == '__main__':
    main()
