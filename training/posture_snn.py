
import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate


class SNNPostureClassifier(nn.Module):

    def __init__(
        self,
        num_classes=4,
        hidden_size=128,
        beta=0.90,
        threshold=1.0,
        dropout=0.20,
        time_steps=5
    ):
        super().__init__()

        self.time_steps = int(time_steps)

        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
        )

        self.dropout = nn.Dropout(float(dropout))

        self.hidden = nn.Linear(
            64 * 4 * 4,
            int(hidden_size)
        )

        spike_grad = surrogate.fast_sigmoid(slope=25)

        self.lif_hidden = snn.Leaky(
            beta=float(beta),
            threshold=float(threshold),
            spike_grad=spike_grad,
            reset_mechanism="subtract"
        )

        self.output = nn.Linear(
            int(hidden_size),
            num_classes
        )

        self.lif_output = snn.Leaky(
            beta=float(beta),
            threshold=float(threshold),
            spike_grad=spike_grad,
            reset_mechanism="subtract"
        )

    def forward(self, x):

        features = self.features(x)

        hidden_current = self.hidden(
            self.dropout(features)
        )

        mem_hidden = torch.zeros_like(hidden_current)

        mem_output = torch.zeros(
            x.size(0),
            self.output.out_features,
            device=x.device,
            dtype=hidden_current.dtype
        )

        output_trace = []

        for _ in range(self.time_steps):

            hidden_spikes, mem_hidden = self.lif_hidden(
                hidden_current,
                mem_hidden
            )

            output_current = self.output(hidden_spikes)

            _, mem_output = self.lif_output(
                output_current,
                mem_output
            )

            output_trace.append(mem_output)

        return torch.stack(
            output_trace,
            dim=0
        ).mean(dim=0)
