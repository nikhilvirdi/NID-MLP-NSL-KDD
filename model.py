import torch
from torch import nn


INPUT_DIM = 122
NUM_CLASSES = 5


class IntrusionMLP(nn.Module):
    """Initial 3-layer MLP without regularization (122 -> 128 -> 64 -> 5)."""

    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(128, 64)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.fc2(x)
        x = self.relu2(x)
        return self.fc3(x)


class IntrusionMLPEnhanced(nn.Module):
    def __init__(self, input_dim, num_classes, dropout_p=0.3):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.bn1 = nn.BatchNorm1d(128)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout_p)

        self.fc2 = nn.Linear(128, 64)
        self.bn2 = nn.BatchNorm1d(64)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout_p)

        self.fc3 = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.dropout1(x)

        x = self.fc2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.dropout2(x)

        return self.fc3(x)


def load_model(weights_path, *, initial=False):
    """Load a state dictionary from a trusted bundle onto the CPU."""
    architecture = IntrusionMLP if initial else IntrusionMLPEnhanced
    model = architecture(INPUT_DIM, NUM_CLASSES)
    state = torch.load(weights_path, map_location='cpu', weights_only=True)
    model.load_state_dict(state)
    return model.eval()
