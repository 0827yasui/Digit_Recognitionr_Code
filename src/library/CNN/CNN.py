import torch
import torch.nn as nn

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList()

    def add_cov_layer(self, input_channel, output_channel, kernel_size, stride):
        self.layers.append(
            nn.Conv2d(
                in_channels=input_channel,
                out_channels=output_channel,
                kernel_size=kernel_size,
                stride=stride
            )
        )

    def add_pool_layer(self, kernel_size, padding, stride,
        ):
        self.layers.append(
            nn.MaxPool2d(
                kernel_size=kernel_size,
                padding=padding,
                stride=stride
            )
        )

    def add_relu_layer(self):
        self.layers.append(
            nn.ReLU()
        )

    def add_flatten_layer(self):
        self.layers.append(
            nn.Flatten()
        )

    def add_linear_layer(self, input_size, output_size):
        self.layers.append(
            nn.Linear(
                in_features=input_size,
                out_features=output_size
            )
        )

# ------------------------------------------------------------------

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def train_step(self, frame, label, optimizer, loss_fn):
        optimizer.zero_grad()
        logits = self.forward(frame)

        loss = loss_fn(
            logits,
            label
        )
        loss.backward()
        optimizer.step()
        return logits, loss

    def softmax(self, logits):
        probability = torch.softmax(
            logits,
            dim=1
        )
        return probability