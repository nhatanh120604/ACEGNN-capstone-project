import torch
import torch.nn as nn
from torch_geometric.nn import global_max_pool as gmp


class Classification_Module(nn.Module):
    def __init__(self, num_features_xd=256, output_dim=1, dropout=0, regression=False):
        super(Classification_Module, self).__init__()
        self.fc_g1 = torch.nn.Linear(num_features_xd, num_features_xd)
        self.fc_g2 = torch.nn.Linear(num_features_xd, num_features_xd // 2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(num_features_xd // 2, output_dim)
        self.sigmoid = nn.Sigmoid()
        self.regression = regression

    def forward(self, x, batch, return_latent=False):
        # Maxpool
        x_pool = gmp(x, batch)
        # MLP
        x = self.relu(self.fc_g1(x_pool))
        x = self.dropout(x)
        x_latent = self.fc_g2(x)
        x = self.dropout(x_latent)
        out = self.out(x).view(-1)

        if not self.regression:
            out = self.sigmoid(out)

        if return_latent:
            # We return the initial max-pooled vector (num_features_xd)
            # and the deep 64D vector before the final prediction head
            return out, x_pool, x_latent
        return out
