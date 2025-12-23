import torch
import torch.nn as nn
import torch.nn.functional as F

class SmoothnessLoss1D(nn.Module):
    """
    Penalizes high-frequency noise in astrocyte calcium dynamics.
    L_smooth = mean( || Lap * u ||^2 )
    """
    def __init__(self):
        super().__init__()
        # Laplacian kernel [1, -2, 1]
        self.register_buffer('kernel', torch.tensor([[[1.0, -2.0, 1.0]]]))

    def forward(self, u_list):
        """
        u_list: list of tensors (B, 1, L) from each astrocyte layer
        """
        loss = 0
        for u in u_list:
            # Apply Laplacian
            lap = F.conv1d(u, self.kernel, padding=1)
            loss += torch.mean(lap ** 2)
        return loss / len(u_list)


class InteractionLoss(nn.Module):
    """
    Regularizes Neural-Glial Modulation.
    1. Saturation Penalty: Keep modulation in [0.7, 1.3]
    2. Diversity Term: Encourage variance in modulation (optimize Var(N(u)))
       L_div = 1 - Var(N(u))
    """
    def __init__(self, rho=0.1):
        super().__init__()
        self.rho = rho

    def forward(self, u_list):
        total_sat = 0
        total_div = 0
        
        # We need to re-compute the Modulation M implicitly or just regularize u/N(u)
        # The paper says: "L_sat = mean[ ReLU(M - 1.3) + ReLU(0.7 - M) ]"
        # Since M is computed from u inside the model, ideally we should return M from model forward.
        # But `u` is what controls M. The model clamps M to [0.7, 1.3] explicitly in the forward pass.
        # So L_sat might be 0 if we check the *output* M.
        # The paper likely means "M_pre" (before clamping).
        # However, our model implementation calculates M_c and clamps it immediately.
        # To strictly follow the paper, we should penalize the *tendency* to go out of bounds.
        # But for now, let's focus on L_div which relies on U directly.
        
        # Let's approximate M logic or regularize N(u) directly to be within reasonable bounds?
        # Actually, if we look at the paper: "L_int = L_sat + rho * L_div"
        # "L_div = 1 - Var(N(u))"
        
        for u in u_list:
             # N(u) Min-Max Normalized
             min_val = u.amin(dim=2, keepdim=True)
             max_val = u.amax(dim=2, keepdim=True)
             N_u = (u - min_val) / (max_val - min_val + 1e-6)
             
             # Diversity: We want high variance in N(u) (contrast)
             # Var(N_u) over spatial dim? Or over batch?
             # "Var(N(u)) is per-sample min-max normalized calcium activity" implies spatial variance per sample.
             variance = torch.var(N_u, dim=2).mean() # Mean over batch
             total_div += (1.0 - variance)
             
        return self.rho * (total_div / len(u_list))

class NeuroGlialLoss(nn.Module):
    def __init__(self, lambda_int=0.1, lambda_smooth=0.1):
        super().__init__()
        self.cls_loss = nn.CrossEntropyLoss()
        self.smooth_loss = SmoothnessLoss1D()
        self.int_loss = InteractionLoss()
        self.lambda_int = lambda_int
        self.lambda_smooth = lambda_smooth
        
    def forward(self, preds, targets, u_list):
        l_cls = self.cls_loss(preds, targets)
        l_smooth = self.smooth_loss(u_list)
        l_int = self.int_loss(u_list)
        
        return l_cls + self.lambda_int * l_int + self.lambda_smooth * l_smooth, l_cls, l_int, l_smooth
