import torch.nn as nn


class FFN(nn.Module):
    def __init__(self, input_size, n_layers, hidden_size, activation, dropout_rate):
        super().__init__()

        act_fn = nn.ReLU() if activation == "relu" else nn.LeakyReLU()

        layers = []
        in_features = input_size
        for _ in range(n_layers):
            layers.append(nn.Linear(in_features, hidden_size))
            layers.append(act_fn)
            layers.append(nn.Dropout(dropout_rate))
            in_features = hidden_size
        layers.append(nn.Linear(hidden_size, 1))

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)