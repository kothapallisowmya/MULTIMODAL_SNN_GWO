import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate


class ContextSNNClassifier(nn.Module):

    def __init__(
        self,
        input_dim,
        num_classes,
        hidden_size=128,
        beta=0.9,
        threshold=1.0,
        dropout=0.4,
        time_steps=5,
    ):
        super().__init__()

        self.time_steps = time_steps
        self.dropout = nn.Dropout(dropout)

        self.fc1 = nn.Linear(input_dim, hidden_size)

        spike_grad = surrogate.fast_sigmoid(slope=25)

        self.lif1 = snn.Leaky(
            beta=beta,
            threshold=threshold,
            spike_grad=spike_grad,
            reset_mechanism="subtract",
        )

        self.fc2 = nn.Linear(hidden_size, num_classes)

        self.lif2 = snn.Leaky(
            beta=beta,
            threshold=threshold,
            spike_grad=spike_grad,
            reset_mechanism="subtract",
        )

    def forward(self, x):

        current1 = self.fc1(self.dropout(x))
        mem1 = torch.zeros_like(current1)

        mem2 = torch.zeros(
            x.size(0),
            self.fc2.out_features,
            device=x.device,
            dtype=x.dtype,
        )

        outputs = []

        for _ in range(self.time_steps):
            spk1, mem1 = self.lif1(current1, mem1)

            current2 = self.fc2(self.dropout(spk1))
            _, mem2 = self.lif2(current2, mem2)

            outputs.append(mem2)

        return torch.stack(outputs).mean(dim=0)