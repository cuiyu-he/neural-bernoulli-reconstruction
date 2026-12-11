import torch
import torch.nn as nn


class ResBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(), # SiLU is better for ResNets
            nn.Linear(dim, dim),
            nn.SiLU()
        )

    def forward(self, x):
        return x + self.net(x)

class StateNetwork(nn.Module):
    """
    Approximates the PDE solution u_gamma(x) in the physical domain.
    """
    def __init__(
        self,
        hidden_dim=128,
        layers=5,
        arch_type="mlp",
        spatial_dim=2,
    ):
        super().__init__()
        self.spatial_dim = int(spatial_dim)
        if arch_type == "resnet":
            modules = [nn.Linear(self.spatial_dim, hidden_dim), nn.SiLU()]
            for _ in range(layers // 2):
                modules.append(ResBlock(hidden_dim))
            modules.append(nn.Linear(hidden_dim, 1))
        else: # Default MLP with Tanh for comparison
            modules = [nn.Linear(self.spatial_dim, hidden_dim), nn.Tanh()]
            for _ in range(layers - 1):
                modules.append(nn.Linear(hidden_dim, hidden_dim))
                modules.append(nn.Tanh())
            modules.append(nn.Linear(hidden_dim, 1))
            
        self.net = nn.Sequential(*modules)
        
    def forward(self, x):
        return self.net(x)


class DomainMappingNetwork(nn.Module):
    def __init__(
        self,
        hidden_dim=128,
        num_layers=5,
        T_init=None,
        phi_free=None,
        phi_fixed=None,
        arch_type="mlp",
        spatial_dim=2,
    ):
        super().__init__()
        self.spatial_dim = int(spatial_dim)
        self.T_init = T_init if T_init is not None else lambda x: x
        self.phi_free = phi_free
        self.phi_fixed = phi_fixed
        
        if arch_type == "resnet":
            modules = [nn.Linear(self.spatial_dim, hidden_dim), nn.SiLU()]
            for _ in range(num_layers // 2):
                modules.append(ResBlock(hidden_dim))
            modules.append(nn.Linear(hidden_dim, self.spatial_dim))
        else: # MLP
            modules = []
            modules.append(nn.Linear(self.spatial_dim, hidden_dim))
            modules.append(nn.Tanh())
            for _ in range(num_layers - 1):
                modules.append(nn.Linear(hidden_dim, hidden_dim))
                modules.append(nn.Tanh())
            modules.append(nn.Linear(hidden_dim, self.spatial_dim))
            
        self.net = nn.Sequential(*modules)
        
        # Zero initialization for the displacement field
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
                
    def forward(self, x):
        T_val = self.T_init(x)
        
        if self.phi_free is None or self.phi_fixed is None:
            r = torch.norm(x, dim=1, keepdim=True)
            alpha = torch.clamp((3.0 - r) / 1.5, 0.0, 1.0)
        else:
            v_fixed = self.phi_fixed(x)
            v_free = self.phi_free(x)
            alpha = torch.abs(v_fixed) / (torch.abs(v_fixed) + torch.abs(v_free) + 1e-8)
            alpha = torch.where(v_fixed >= 0, torch.zeros_like(alpha), alpha)
            alpha = torch.clamp(alpha, 0.0, 1.0)
        
        return T_val + alpha * self.net(x)
