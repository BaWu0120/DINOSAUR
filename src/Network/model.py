# File: Network/model.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

# ==========================================
# Lightweight main model (SPPNet)
# ==========================================
class SPPNet(nn.Module):
    def __init__(
        self,
        spp_levels: List[int],
        aspect: str = "BPO",
        layer_list: list = [1024, 512],
        embed_dim: int = 1920, 
        dropout: float = 0.5,
        activation: str = 'gelu',
        go_term_list: list = [],
        add_res: bool = False, # parameter kept for backward compatibility
        seed: int = 42,
    ):
        super(SPPNet, self).__init__()
        
        # Save parameters
        self.aspect = aspect
        self.layer_list = layer_list
        self.embed_dim = embed_dim
        self.dropout = dropout
        self.activation = activation
        self.go_term_list = go_term_list
        self.add_res = add_res
        self.seed = seed
        self.spp_levels = spp_levels 

        # 💡 Key change: self.spp_layer is no longer defined because features are already pooled offline
        # Total pooled feature dim = sum(SPP levels) x feature width, e.g. (1+2+4) x 1920 = 13440
        # (encoder-dependent: 13,440 / 16,128 / 26,880 for RNA-FM / ERNIE-RNA / RiNALMo)
        self.spp_output_dim = sum(self.spp_levels) * self.embed_dim

        # 1. Batch normalization (applied directly to the pooled features)
        self.bn = nn.BatchNorm1d(self.spp_output_dim)

        # 2. Build MLP layers
        self.layers = nn.ModuleList()
        input_dim = self.spp_output_dim
        
        for output_dim in layer_list:
            self.layers.append(nn.Linear(input_dim, output_dim))
            self.layers.append(nn.Dropout(self.dropout))
            self.layers.append(nn.BatchNorm1d(output_dim))
            
            # Activation selection
            if activation == 'gelu':
                self.layers.append(nn.GELU())
            elif activation == 'relu':
                self.layers.append(nn.ReLU())
            elif activation == 'leaky_relu':
                self.layers.append(nn.LeakyReLU())
                
            input_dim = output_dim

        # 3. Final classification layer
        num_go_terms = len(go_term_list)
        self.layers.append(nn.Linear(input_dim, num_go_terms))
        
        # Note: no Sigmoid here because the loss function uses BCEWithLogitsLoss

    def forward(self, x: torch.Tensor):
        """
        🚀 Fast forward pass
        x: (batch, pooled_dim) fixed-length tensor already processed by offline SPP
        """
        # Directly pass through BatchNorm
        out = self.bn(x)
        
        # Pass through all MLP layers in order
        for layer in self.layers:
            out = layer(out)
            
        # Return logits (for BCEWithLogitsLoss)
        return out

    def save_config(self, save_path):
        """Save model configuration and parameters."""
        config = {
            'aspect': self.aspect,
            'layer_list': self.layer_list,
            'embed_dim': self.embed_dim,
            'dropout': self.dropout,
            'activation': self.activation,
            'go_term_list': self.go_term_list,
            'add_res': self.add_res,
            'seed': self.seed,
            'spp_levels': self.spp_levels, 
            'state_dict': self.state_dict()
        }
        torch.save(config, save_path)
    
    @classmethod
    def load_model(cls, model_path):
        """Load a model from a saved configuration."""
        config = torch.load(model_path)
        model = cls(
            aspect=config['aspect'],
            layer_list=config['layer_list'],
            embed_dim=config['embed_dim'],
            dropout=config['dropout'],
            activation=config['activation'],
            go_term_list=config['go_term_list'],
            add_res=config.get('add_res', False), 
            seed=config['seed'],
            spp_levels=config['spp_levels'], 
        )
        model.load_state_dict(config['state_dict'])
        return model