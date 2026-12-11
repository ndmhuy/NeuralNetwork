import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import json
import sys

# Residual block matching C++ ResidualBlock.cpp
class ResidualBlock(nn.Module):
    def __init__(self, wrapped, shortcut=None):
        super().__init__()
        self.wrapped = wrapped
        self.shortcut = shortcut

    def forward(self, x):
        if self.shortcut is not None:
            return self.shortcut(x) + self.wrapped(x)
        else:
            return x + self.wrapped(x)

# VAE model matching C++ cpu_vs_gpu_bench.cpp
class VAE(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super().__init__()
        # Common Encoder
        self.encoder_common = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            ResidualBlock(
                nn.Sequential(
                    nn.Linear(128, 128),
                    nn.BatchNorm1d(128),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                    nn.Linear(128, 128),
                    nn.BatchNorm1d(128)
                )
            ),
            nn.ReLU()
        )
        self.fc_mu = nn.Linear(128, latent_dim)
        self.fc_logvar = nn.Linear(128, latent_dim)

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            ResidualBlock(
                nn.Sequential(
                    nn.Linear(128, 128),
                    nn.BatchNorm1d(128),
                    nn.ReLU(),
                    nn.Linear(128, 128),
                    nn.BatchNorm1d(128)
                )
            ),
            nn.ReLU(),
            nn.Linear(128, input_dim),
            nn.Sigmoid()
        )

    def forward_vae(self, x):
        h = self.encoder_common(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        
        # Reparameterization trick
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z = mu + eps * std
        else:
            z = mu
            
        recon = self.decoder(z)
        return recon, mu, logvar

def run_matmul(device):
    results = {}
    sizes = [128, 256, 512, 1024]
    
    for size in sizes:
        A = torch.full((size, size), 1.5, dtype=torch.float32, device=device)
        B = torch.full((size, size), 2.5, dtype=torch.float32, device=device)

        # Warm up AT THIS SHAPE. MPS compiles/specialises a kernel per shape on
        # first use; warming up only at 128x128 (as this script used to) leaves
        # that compilation inside the timed region for every other size. With
        # the old iters=2 at 1024 it inflated the MPS result by roughly 17x.
        for _ in range(10):
            _ = torch.matmul(A, B)
        if device.type == 'mps':
            torch.mps.synchronize()

        iters = 20 if size >= 1024 else 50

        # Synchronize before starting timer
        if device.type == 'mps':
            torch.mps.synchronize()

        t0 = time.perf_counter()
        for _ in range(iters):
            C = torch.matmul(A, B)
        if device.type == 'mps':
            torch.mps.synchronize()
        t1 = time.perf_counter()
        
        avg_ms = ((t1 - t0) * 1000.0) / iters
        results[str(size)] = avg_ms
        
    return results

def run_vae(device):
    results = {}
    
    # Init data
    X = torch.full((512, 784), 0.5, dtype=torch.float32, device=device)
    beta = 0.001
    
    # Model & Opt
    model = VAE(784, 16).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    
    # Warmup: 10 full steps so every forward AND backward kernel shape is
    # compiled and cached before timing. A single step is not enough on MPS.
    model.train()
    for _ in range(10):
        optimizer.zero_grad()
        recon, mu, logvar = model.forward_vae(X)
        loss_recon = 0.5 * F.mse_loss(recon, X, reduction='mean')
        kld = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp())
        loss_kld = beta * kld / 512.0
        tLoss = loss_recon + loss_kld
        tLoss.backward()
        optimizer.step()
    if device.type == 'mps':
        torch.mps.synchronize()

    vae_iters = 30
    
    # 1. Forward + Loss benchmark
    model.train()
    if device.type == 'mps':
        torch.mps.synchronize()
    t0 = time.perf_counter()
    for _ in range(vae_iters):
        optimizer.zero_grad()
        recon, mu, logvar = model.forward_vae(X)
        loss_recon = 0.5 * F.mse_loss(recon, X, reduction='mean')
        kld = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp())
        loss_kld = beta * kld / 512.0
        tLoss = loss_recon + loss_kld
    if device.type == 'mps':
        torch.mps.synchronize()
    t1 = time.perf_counter()
    forward_ms = ((t1 - t0) * 1000.0) / vae_iters
    
    # 2. Total step benchmark (Forward + Loss + Backward + Step)
    model.train()
    if device.type == 'mps':
        torch.mps.synchronize()
    t0 = time.perf_counter()
    for _ in range(vae_iters):
        optimizer.zero_grad()
        recon, mu, logvar = model.forward_vae(X)
        loss_recon = 0.5 * F.mse_loss(recon, X, reduction='mean')
        kld = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp())
        loss_kld = beta * kld / 512.0
        tLoss = loss_recon + loss_kld
        tLoss.backward()
        optimizer.step()
    if device.type == 'mps':
        torch.mps.synchronize()
    t1 = time.perf_counter()
    total_ms = ((t1 - t0) * 1000.0) / vae_iters
    backward_ms = total_ms - forward_ms
    
    results['forward'] = forward_ms
    results['backward'] = backward_ms
    results['total'] = total_ms
    
    return results

def main():
    # Setup devices
    device_cpu = torch.device("cpu")
    has_mps = torch.backends.mps.is_available()
    device_gpu = torch.device("mps") if has_mps else None
    
    # CPU Benchmarks
    cpu_matmul = run_matmul(device_cpu)
    cpu_vae = run_vae(device_cpu)
    
    # GPU Benchmarks (if available)
    gpu_matmul = {}
    gpu_vae = {}
    if device_gpu:
        try:
            gpu_matmul = run_matmul(device_gpu)
            gpu_vae = run_vae(device_gpu)
        except Exception as e:
            print(f"GPU MPS Benchmark failed: {e}", file=sys.stderr)
            
    # Output structure
    report = {
        "matmul": {
            "128": {"cpu": cpu_matmul.get("128", 0), "gpu": gpu_matmul.get("128", 0)},
            "256": {"cpu": cpu_matmul.get("256", 0), "gpu": gpu_matmul.get("256", 0)},
            "512": {"cpu": cpu_matmul.get("512", 0), "gpu": gpu_matmul.get("512", 0)},
            "1024": {"cpu": cpu_matmul.get("1024", 0), "gpu": gpu_matmul.get("1024", 0)}
        },
        "vae": {
            "forward": {"cpu": cpu_vae.get("forward", 0), "gpu": gpu_vae.get("forward", 0)},
            "backward": {"cpu": cpu_vae.get("backward", 0), "gpu": gpu_vae.get("backward", 0)},
            "total": {"cpu": cpu_vae.get("total", 0), "gpu": gpu_vae.get("total", 0)}
        },
        "system": {
            "pytorch_version": torch.__version__,
            "mps_available": has_mps
        }
    }
    
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
