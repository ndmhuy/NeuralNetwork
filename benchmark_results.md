# Benchmark Report: Custom C++ DL Library vs. PyTorch

This report compares the performance of our custom C++20 deep learning library (`nn`) against PyTorch 2.13.0 on Apple Silicon.

- **C++ CPU**: ARM NEON SIMD + 8-thread ThreadPool
- **C++ GPU**: Custom Metal Compute Shaders
- **PyTorch CPU**: Multi-threaded ATen CPU Backend
- **PyTorch GPU**: Metal Performance Shaders (MPS)

## 1. Matrix Multiplication (matmul)
Times are shown in milliseconds (ms). Lower is better. Speedup/Ratio shows how many times faster our C++ library is compared to PyTorch.

### CPU Performance (C++ CPU vs. PyTorch CPU)
| Matrix Size | C++ CPU (ms) | PyTorch CPU (ms) | Ratio (PyTorch / C++) |
|-------------|--------------|------------------|-----------------------|
| 128 x 128 | 0.59 | 0.01 | 0.01x |
| 256 x 256 | 4.72 | 0.05 | 0.01x |
| 512 x 512 | 38.85 | 0.27 | 0.01x |
| 1024 x 1024 | 348.03 | 3.01 | 0.01x |

### GPU Performance (C++ Metal vs. PyTorch MPS)
| Matrix Size | C++ Metal (ms) | PyTorch MPS (ms) | Ratio (PyTorch / C++) |
|-------------|----------------|------------------|-----------------------|
| 128 x 128 | 0.55 | 0.18 | 0.34x |
| 256 x 256 | 1.19 | 1.41 | 1.19x |
| 512 x 512 | 4.49 | 1.13 | 0.25x |
| 1024 x 1024 | 18.75 | 23.15 | 1.23x |

## 2. Deep Residual VAE Model Step
Batch Size: 512 | Input Dim: 784 | Latent Dim: 16. Times in milliseconds (ms).

### CPU Performance
| Phase | C++ CPU (ms) | PyTorch CPU (ms) | Ratio (PyTorch / C++) |
|-------|--------------|------------------|-----------------------|
| Forward + Loss | 42.06 | 2.73 | 0.06x |
| Backward + Opt | 126.28 | 3.13 | 0.02x |
| Total Step | 168.34 | 5.86 | 0.03x |

### GPU Performance
| Phase | C++ Metal (ms) | PyTorch MPS (ms) | Ratio (PyTorch / C++) |
|-------|----------------|------------------|-----------------------|
| Forward + Loss | 13.09 | 2.27 | 0.17x |
| Backward + Opt | 129.05 | 4.49 | 0.03x |
| Total Step | 142.14 | 6.76 | 0.05x |