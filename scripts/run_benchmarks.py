import subprocess
import re
import json
import sys
import os

def run_cmd(cmd, cwd=None):
    res = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=cwd)
    if res.returncode != 0:
        print(f"Error executing command: {cmd}", file=sys.stderr)
        print(f"Stderr: {res.stderr}", file=sys.stderr)
        sys.exit(res.returncode)
    return res.stdout

def parse_cpp_output(output):
    cpp_data = {
        "matmul": {},
        "vae": {}
    }
    
    # Parse Matmul lines
    # Example: 128 x 128      0.67                0.79                0.85x
    matmul_matches = re.findall(r"(\d+)\s*x\s*\d+\s+([\d\.]+)\s+([\d\.]+)", output)
    for match in matmul_matches:
        sz = match[0]
        cpu_time = float(match[1])
        gpu_time = float(match[2])
        cpp_data["matmul"][sz] = {"cpu": cpu_time, "gpu": gpu_time}
        
    # Parse VAE lines
    # Example: Forward + Loss 42.80               13.65               3.14x
    forward_match = re.search(r"Forward \+ Loss\s+([\d\.]+)\s+([\d\.]+)", output)
    backward_match = re.search(r"Backward \+ Opt\s+([\d\.]+)\s+([\d\.]+)", output)
    total_match = re.search(r"Total Step\s+([\d\.]+)\s+([\d\.]+)", output)
    
    if forward_match:
        cpp_data["vae"]["forward"] = {"cpu": float(forward_match.group(1)), "gpu": float(forward_match.group(2))}
    if backward_match:
        cpp_data["vae"]["backward"] = {"cpu": float(backward_match.group(1)), "gpu": float(backward_match.group(2))}
    if total_match:
        cpp_data["vae"]["total"] = {"cpu": float(total_match.group(1)), "gpu": float(total_match.group(2))}
        
    return cpp_data

def generate_report(cpp_data, py_data):
    report = []
    report.append("# Benchmark Report: Custom C++ DL Library vs. PyTorch")
    report.append("\nThis report compares the performance of our custom C++20 deep learning library (`nn`) against PyTorch 2.13.0 on Apple Silicon.")
    report.append("\n- **C++ CPU**: ARM NEON SIMD + 8-thread ThreadPool")
    report.append("- **C++ GPU**: Custom Metal Compute Shaders")
    report.append("- **PyTorch CPU**: Multi-threaded ATen CPU Backend")
    report.append("- **PyTorch GPU**: Metal Performance Shaders (MPS)")
    
    # 1. Matmul section
    report.append("\n## 1. Matrix Multiplication (matmul)")
    report.append("Times are shown in milliseconds (ms). Lower is better. Speedup/Ratio shows how many times faster our C++ library is compared to PyTorch.")
    report.append("\n### CPU Performance (C++ CPU vs. PyTorch CPU)")
    report.append("| Matrix Size | C++ CPU (ms) | PyTorch CPU (ms) | Ratio (PyTorch / C++) |")
    report.append("|-------------|--------------|------------------|-----------------------|")
    
    for sz in ["128", "256", "512", "1024"]:
        cpp_cpu = cpp_data["matmul"][sz]["cpu"]
        py_cpu = py_data["matmul"][sz]["cpu"]
        ratio = py_cpu / cpp_cpu if cpp_cpu > 0 else 0
        report.append(f"| {sz} x {sz} | {cpp_cpu:.2f} | {py_cpu:.2f} | {ratio:.2f}x |")
        
    report.append("\n### GPU Performance (C++ Metal vs. PyTorch MPS)")
    report.append("| Matrix Size | C++ Metal (ms) | PyTorch MPS (ms) | Ratio (PyTorch / C++) |")
    report.append("|-------------|----------------|------------------|-----------------------|")
    
    for sz in ["128", "256", "512", "1024"]:
        cpp_gpu = cpp_data["matmul"][sz]["gpu"]
        py_gpu = py_data["matmul"][sz]["gpu"]
        ratio = py_gpu / cpp_gpu if cpp_gpu > 0 else 0
        report.append(f"| {sz} x {sz} | {cpp_gpu:.2f} | {py_gpu:.2f} | {ratio:.2f}x |")

    # 2. VAE Section
    report.append("\n## 2. Deep Residual VAE Model Step")
    report.append("Batch Size: 512 | Input Dim: 784 | Latent Dim: 16. Times in milliseconds (ms).")
    report.append("\n### CPU Performance")
    report.append("| Phase | C++ CPU (ms) | PyTorch CPU (ms) | Ratio (PyTorch / C++) |")
    report.append("|-------|--------------|------------------|-----------------------|")
    
    for phase in ["forward", "backward", "total"]:
        phase_name = "Forward + Loss" if phase == "forward" else ("Backward + Opt" if phase == "backward" else "Total Step")
        cpp_cpu = cpp_data["vae"][phase]["cpu"]
        py_cpu = py_data["vae"][phase]["cpu"]
        ratio = py_cpu / cpp_cpu if cpp_cpu > 0 else 0
        report.append(f"| {phase_name} | {cpp_cpu:.2f} | {py_cpu:.2f} | {ratio:.2f}x |")
        
    report.append("\n### GPU Performance")
    report.append("| Phase | C++ Metal (ms) | PyTorch MPS (ms) | Ratio (PyTorch / C++) |")
    report.append("|-------|----------------|------------------|-----------------------|")
    
    for phase in ["forward", "backward", "total"]:
        phase_name = "Forward + Loss" if phase == "forward" else ("Backward + Opt" if phase == "backward" else "Total Step")
        cpp_gpu = cpp_data["vae"][phase]["gpu"]
        py_gpu = py_data["vae"][phase]["gpu"]
        ratio = py_gpu / cpp_gpu if cpp_gpu > 0 else 0
        report.append(f"| {phase_name} | {cpp_gpu:.2f} | {py_gpu:.2f} | {ratio:.2f}x |")
        
    return "\n".join(report)

def main():
    print("Compiling C++ benchmark executable...")
    run_cmd("cmake .. && make nn_cpu_vs_gpu_bench", cwd="build")
    
    print("Running C++ benchmarks...")
    cpp_out = run_cmd("./build/nn_cpu_vs_gpu_bench")
    print(cpp_out)
    
    print("Running PyTorch benchmarks...")
    py_out = run_cmd("./venv/bin/python scripts/pytorch_bench.py")
    try:
        py_data = json.loads(py_out)
    except json.JSONDecodeError:
        print("Failed to decode PyTorch JSON output:")
        print(py_out)
        sys.exit(1)
        
    cpp_data = parse_cpp_output(cpp_out)
    
    report_md = generate_report(cpp_data, py_data)
    
    # Save the report.
    # NOTE: this writes benchmark_tables.md, NOT benchmark_results.md.
    # benchmark_results.md is a curated report: it carries the methodology
    # notes, the corrections history (including the retraction of a false
    # "faster than MPS" claim caused by a warmup bug) and the architectural
    # analysis, none of which can be regenerated from timings. Overwriting it
    # from this script silently destroyed that. Regenerate the raw tables here
    # and fold the numbers into the curated report by hand.
    report_path = "benchmark_tables.md"
    with open(report_path, "w") as f:
        f.write(report_md)
        
    print("\n=======================================================")
    print("                 BENCHMARK RESULTS                     ")
    print("=======================================================")
    print(report_md)
    print("\nReport saved to:", os.path.abspath(report_path))

if __name__ == '__main__':
    main()
