import torch
import torch.nn as nn
import torch.nn.functional as F


class ChatGPTforEIT(nn.Module):
    """
    Basic 3D CNN model for EIT classification.
    """

    def __init__(self, num_classes=4):
        super(ChatGPTforEIT, self).__init__()

        # 3D convolution layers
        self.conv1 = nn.Conv3d(1, 8, kernel_size=(3, 3, 3), padding=1)
        self.conv2 = nn.Conv3d(8, 16, kernel_size=(3, 3, 3), padding=1)
        self.pool = nn.MaxPool3d((1, 2, 2))
        # Fully connected layers
        self.fc1 = nn.Linear(16 * 32 * 32, 128)  # Flatten size after pooling
        self.fc2 = nn.Linear(128, num_classes)
        # Grad-CAM target layer
        self.target_conv_layer = self.conv2

    def forward(self, x):
        """
        Input shape: (batch, 1, depth, height, width)
        """

        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = torch.flatten(x, 1)  # Flatten except batch dimension
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x
