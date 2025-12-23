import torch
import torch.optim as optim
from backend.engine.models.ngn_1d import NeuroGlialNet1D
from backend.engine.training.losses import NeuroGlialLoss

class NeuroTrainer:
    def __init__(self, model: NeuroGlialNet1D, learning_rate=1e-3):
        self.model = model
        self.optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
        self.criterion = NeuroGlialLoss()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

    def train_epoch(self, dataloader, epoch_idx, on_batch_end=None):
        """
        on_batch_end: callback(step_stats)
        """
        self.model.train()
        total_loss = 0
        
        for batch_idx, (inputs, targets) in enumerate(dataloader):
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            
            # Forward
            outputs, u_states = self.model(inputs)
            
            # Loss
            loss, l_cls, l_int, l_smooth = self.criterion(outputs, targets, u_states)
            
            # Backward
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient Clipping (Section 4.2)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            
            self.optimizer.step()
            
            total_loss += loss.item()
            
            # Live Reaction Hook
            if on_batch_end and batch_idx % 5 == 0:
                # Extract signals for visualization (take first sample in batch)
                # Neuron Signal: The raw input (or feature map?) - PRD says "Raw, noisy fast signal" so Input.
                # Astrocyte Signal: The u state from top layer (slow wave)
                
                raw_input = inputs[0, 0, :].detach().cpu().numpy().tolist()
                astro_wave = u_states[2][0, 0, :].detach().cpu().numpy().tolist() # Layer 2 is top
                
                stats = {
                    'epoch': epoch_idx,
                    'batch': batch_idx,
                    'total_loss': loss.item(),
                    'cls_loss': l_cls.item(),
                    'int_loss': l_int.item(),
                    'smooth_loss': l_smooth.item(),
                    'vis_neuron': raw_input,
                    'vis_astrocyte': astro_wave
                }
                on_batch_end(stats)
                
        return total_loss / len(dataloader)
