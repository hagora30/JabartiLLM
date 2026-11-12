import torch.nn as nn

from jabarti_llm import config 

class FeedForward(nn.Module):
    
    def __init__(self, config):
        self.fc1 = nn.Linear(config.d_model, config.d_ff)
        self.act = nn.GELU(aproximate='tanh')
        self.fc2 = nn.Linear(config.d_ff, config.d_model)
        
        
    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x