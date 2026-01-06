### IMPORT LIBRARIES
import torch
import torch.nn as nn
import torch.nn.functional as F


### FEEDFORWARD NEURAL NETWORK
class DigitNeuralNetwork(nn.Module):
    """
    architecture:
    - input: 784 neurons (28x28 flattened image)
    - hidden layer 1: 256 neurons with ReLU + BatchNorm + Dropout
    - hidden layer 2: 128 neurons with ReLU + BatchNorm + Dropout
    - hidden layer 3: 64 neurons with ReLU + Dropout
    - output: 10 neurons (one for each digit 0-9)
    """
    
    def __init__(self):
        super(DigitNeuralNetwork, self).__init__()
        
        # define layers
        self.fc1 = nn.Linear(784, 256)
        self.bn1 = nn.BatchNorm1d(256)
        self.dropout1 = nn.Dropout(0.3)
        
        self.fc2 = nn.Linear(256, 128)
        self.bn2 = nn.BatchNorm1d(128)
        self.dropout2 = nn.Dropout(0.3)
        
        self.fc3 = nn.Linear(128, 64)
        self.dropout3 = nn.Dropout(0.2)
        
        self.fc4 = nn.Linear(64, 10)
        
        # initialize weights using He initialization
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        arguments: 
            x: input tensor of shape (batch_size, 1, 28, 28)
        returns:
            output tensor of shape (batch_size, 10) with class logits
        """
        # flatten the image
        x = x.view(-1, 784)
        
        # layer 1
        x = self.fc1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout1(x)
        
        # layer 2
        x = self.fc2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.dropout2(x)
        
        # layer 3
        x = self.fc3(x)
        x = F.relu(x)
        x = self.dropout3(x)
        
        # output layer
        x = self.fc4(x)
        
        return x