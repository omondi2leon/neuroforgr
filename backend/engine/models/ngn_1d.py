import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiScaleCNN1D(nn.Module):
    """
    Section 3.1: Multi-Scale Cortical Processing (Adapted for 1D)
    Parallel 1D Convolutional branches with kernel sizes {3, 5, 7}.
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.branch3 = nn.Sequential(
            nn.Conv1d(in_channels, out_channels // 4, kernel_size=3, padding=1),
            nn.GroupNorm(4, out_channels // 4),
            nn.SiLU()
        )
        self.branch5 = nn.Sequential(
            nn.Conv1d(in_channels, out_channels // 4, kernel_size=5, padding=2),
            nn.GroupNorm(4, out_channels // 4),
            nn.SiLU()
        )
        self.branch7 = nn.Sequential(
            nn.Conv1d(in_channels, out_channels // 2, kernel_size=7, padding=3),
            nn.GroupNorm(8, out_channels // 2),
            nn.SiLU()
        )
        
        # Fusion
        self.fusion = nn.Sequential(
            nn.Conv1d(out_channels, out_channels, kernel_size=1),
            nn.GroupNorm(8, out_channels),
            nn.SiLU()
        )

    def forward(self, x):
        b3 = self.branch3(x)
        b5 = self.branch5(x)
        b7 = self.branch7(x)
        cat = torch.cat([b3, b5, b7], dim=1)
        return self.fusion(cat)


class AstrocyteLayer1D(nn.Module):
    """
    Section 2.2 & 2.3: Astrocyte Calcium Dynamics (1D Version)
    Governing PDE: du/dt = D * Lap(u) + r*u*(1 - u/k) + alpha*J
    """
    def __init__(self, layer_idx, spatial_dim, dt=0.1, kappa=1.0):
        super().__init__()
        self.layer_idx = layer_idx
        self.dt = dt
        self.kappa = kappa
        
        # Section 2.3: D initialized as D0 / 2^(l-1)
        D0 = 0.1
        self.D = nn.Parameter(torch.tensor(D0 / (2 ** (layer_idx))))
        
        # Learnable r (intrinsic growth rate) and alpha (injection scaling)
        self.r = nn.Parameter(torch.tensor(0.05))
        self.alpha_scale = nn.Parameter(torch.tensor(0.05)) # alpha
        
        # Coupling weight from previous layer (if not layer 1)
        self.psi = 0.05
        if layer_idx > 0:
            self.coupling_conv = nn.Conv1d(1, 1, kernel_size=3, padding=1, bias=False)
            # Initialize coupling kernel roughly like identity/blur
            with torch.no_grad():
                self.coupling_conv.weight.copy_(torch.tensor([[[0.2, 0.6, 0.2]]]))
        
        # Persistent Spatial Memory (S_l) - Section 3.3
        # We store this as a buffer so it's part of state_dict but not a parameter
        self.register_buffer('S', torch.zeros(1, 1, spatial_dim))
        self.beta = 0.95

    def laplacian(self, u):
        """
        1D Discrete Laplacian (2nd derivative): [1, -2, 1]
        Corresponds to u[i-1] + u[i+1] - 2u[i]
        """
        # Using functional conv1d with fixed kernel
        # Shape of u: (Batch, 1, Length)
        filters = torch.tensor([[[1.0, -2.0, 1.0]]]).to(u.device)
        return F.conv1d(u, filters, padding=1)

    def forward(self, u_prev, neural_injection, u_lower_layer=None):
        """
        u_prev: Previous state u^n
        neural_injection: J^l
        u_lower_layer: u from layer (l-1) for top-down coupling
        """
        # 1. Diffusion Term: D * Lap(u)
        diff_term = self.D * self.laplacian(u_prev)
        
        # 2. Reaction Term: r * u * (1 - u/k)
        react_term = self.r * u_prev * (1 - u_prev / self.kappa)
        
        # 3. Spatial Memory Injection (Section 3.3)
        # S <- beta * S + (1 - beta) * mean(u)
        # Note: This is a state update, usually done in a detached way or in-place.
        # For differentiation, we might need S to be part of the graph, but S is "long term".
        # We'll update S detached to avoid BPTT through infinite time.
        batch_mean_u = u_prev.mean(dim=0, keepdim=True).detach()
        self.S = self.beta * self.S + (1 - self.beta) * batch_mean_u
        
        # Augmented Injection: J' = J + 0.1 * S
        augmented_injection = neural_injection + 0.1 * self.S
        
        # 4. Input Term: alpha * J
        input_term = self.alpha_scale * augmented_injection
        
        # 5. Top-down Coupling (if applicable)
        coupling_term = 0
        if self.layer_idx > 0 and u_lower_layer is not None:
             coupling_term = self.psi * self.coupling_conv(u_lower_layer)
             
        # Total Update
        du = diff_term + react_term + input_term + coupling_term
        
        # Stability Clamping (Section 3.6)
        du = torch.clamp(du, -0.08, 0.08)
        
        u_next = u_prev + self.dt * du
        
        # State Clamping (Section 3.6)
        u_next = torch.clamp(u_next, 0, 1.8 * self.kappa)
        
        return u_next


class NeuroGlialNet1D(nn.Module):
    def __init__(self, input_channels, num_classes, spatial_dim=128, num_steps=5):
        super().__init__()
        self.spatial_dim = spatial_dim
        self.num_steps = num_steps # How many PDE steps to run per forward pass
        
        # 3.8 Lightweight CNN Backbone
        self.backbone = MultiScaleCNN1D(input_channels, 32)
        
        # 3 Layers of Astrocytes
        self.astro_layers = nn.ModuleList([
            AstrocyteLayer1D(0, spatial_dim),
            AstrocyteLayer1D(1, spatial_dim),
            AstrocyteLayer1D(2, spatial_dim)
        ])
        
        self.injection_projectors = nn.ModuleList([
            nn.Conv1d(32, 1, kernel_size=1),
            nn.Conv1d(32, 1, kernel_size=1),
            nn.Conv1d(32, 1, kernel_size=1)
        ])
        
        # Feature Selection / Readout (Section 3.3)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, num_classes)
        )
        
        # Initialize u states (Can be persistent, but for now init zeros)
        # In a real training loop, these might be preserved like RNN hidden states.
        # We'll initialize them to a small base value
        self.u_states = [torch.zeros(1, 1, spatial_dim) for _ in range(3)]

    def forward(self, x):
        """
        x: (Batch, Channels, Length)
        """
        # Resize input to spatial_dim if needed so astrocyte grid matches
        if x.shape[2] != self.spatial_dim:
             x = F.interpolate(x, size=self.spatial_dim, mode='linear', align_corners=False)
        
        batch_size = x.shape[0]
        
        # 1. Neural Processing (Backbone)
        features = self.backbone(x) # (B, 32, L)
        
        # 2. Neural -> Glial Injection
        # We project features to 1 channel for astrocyte injection
        injections = [proj(features) for proj in self.injection_projectors]
        
        # 3. Astrocyte Dynamics Rollout
        # Initialize states if batch size changed (or for simple stateless version)
        curr_u = [torch.full((batch_size, 1, self.spatial_dim), 0.1, device=x.device) for _ in range(3)]
        
        for _ in range(self.num_steps):
            # Update Layer 0
            u0_next = self.astro_layers[0](curr_u[0], injections[0], None)
            # Update Layer 1 (couples to 0)
            u1_next = self.astro_layers[1](curr_u[1], injections[1], curr_u[0])
            # Update Layer 2 (couples to 1) ~ Note: paper says higher layers influence lower layers?
            # "Coupling between layers is strictly top–down, with higher layers influencing the dynamics of lower layers"
            # Wait, let's re-read Section 2.3 carefully:
            # "Layer 2: ... + psi * K2[u^(1)]" -> This implies Layer 1 influences Layer 2. index 1 is layer 2.
            # "u^(1)" is layer 1. So Layer 1 feeds into Layer 2. Lower index -> Higher index?
            # Usually Layer 1 is "bottom", Layer 3 is "top".
            # The equation says Layer 2 gets input from Layer 1. That is Bottom-Up.
            # BUT the text says: "Coupling between layers is strictly top–down, with higher layers influencing the dynamics of lower layers"
            # This is a CONTRADICTION in the text vs equations.
            # Equation: du2/dt = ... + K[u1]. (1 -> 2).
            # Text: Top-down.
            # Given "neural injection" usually comes from bottom, likely the hierarchy builds up.
            # However, astrocytes are "support" structures.
            # Let's follow the EQUATIONS as they are more precise.
            # Eq: Layer 2 depends on Layer 1. Layer 3 depends on Layer 2.
            # So it's 1 -> 2 -> 3.
            
            u2_next = self.astro_layers[2](curr_u[2], injections[2], curr_u[1])
            
            curr_u = [u0_next, u1_next, u2_next]
            
        # 4. Glial -> Neural Modulation (Section 3.2)
        # Calculate Modulation Map M
        # w = [0.5, 0.3, 0.2]
        weights = [0.5, 0.3, 0.2]
        M_total = 0
        
        for i, u in enumerate(curr_u):
            # Normalize N(u) - MinMax per sample
            # MinMax over spatial dim
            min_val = u.amin(dim=2, keepdim=True)
            max_val = u.amax(dim=2, keepdim=True)
            N_u = (u - min_val) / (max_val - min_val + 1e-6)
            
            # Modulation term
            # M = 1 + 0.4 * tanh(2 * (N_u - 0.5))
            M_l = 1.0 + 0.4 * torch.tanh(2.0 * (N_u - 0.5))
            
            # Variance correction V = AvgPool(N_u) - N_u
            # 1D AvgPool kernel=3
            V = F.avg_pool1d(N_u, kernel_size=3, stride=1, padding=1) - N_u
            
            M_c = M_l + 0.2 * V
            
            # Clamp [0.7, 1.3]
            M_c = torch.clamp(M_c, 0.7, 1.3)
            
            M_total += weights[i] * M_c

        # Apply Modulation
        # Features: (B, 32, L), M_total: (B, 1, L)
        modulated_features = features * M_total
        
        # 5. Classification
        out = self.classifier(self.pool(modulated_features).squeeze(-1))
        
        return out, curr_u # Return u for visualization/loss
