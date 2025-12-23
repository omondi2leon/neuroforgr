import torch
from torch.utils.data import DataLoader, TensorDataset
from backend.engine.models.ngn_1d import NeuroGlialNet1D
from backend.engine.training.trainer import NeuroTrainer

def run_test():
    print("Initializing Model...")
    model = NeuroGlialNet1D(input_channels=1, num_classes=2, spatial_dim=128)
    
    print("Creating Dummy Data...")
    # Batch=4, Channels=1, Length=128
    x = torch.randn(4, 1, 128)
    y = torch.randint(0, 2, (4,))
    dataset = TensorDataset(x, y)
    dataloader = DataLoader(dataset, batch_size=2)
    
    trainer = NeuroTrainer(model)
    
    def callback(stats):
        print(f"Batch {stats['batch']} | Loss: {stats['total_loss']:.4f}")
        print(f"  Cls: {stats['cls_loss']:.4f} | Int: {stats['int_loss']:.4f} | Smooth: {stats['smooth_loss']:.4f}")
        print(f"  Vis Data Size: Neuron {len(stats['vis_neuron'])} Astro {len(stats['vis_astrocyte'])}")

    print("Starting Training Loop...")
    trainer.train_epoch(dataloader, epoch_idx=0, on_batch_end=callback)
    print("Training finished successfully.")

if __name__ == "__main__":
    run_test()
