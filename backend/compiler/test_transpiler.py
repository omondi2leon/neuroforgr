import torch
import os
import subprocess
import numpy as np
from backend.engine.models.ngn_1d import NeuroGlialNet1D
from backend.compiler.transpiler import export_to_cpp

def run_verification():
    print("1. Initializing Model...")
    torch.manual_seed(42)
    model = NeuroGlialNet1D(input_channels=1, num_classes=2, spatial_dim=128)
    model.eval()
    
    # Random Weights (small values to avoid explosions for testing)
    with torch.no_grad():
        for p in model.parameters():
            p.uniform_(-0.1, 0.1)
            
    # Input: All ones
    input_tensor = torch.ones(1, 1, 128)
    
    print("2. Running Python Inference...")
    with torch.no_grad():
        py_out, _ = model(input_tensor)
    py_probs = py_out.numpy().flatten()
    print(f"Python Output: {py_probs}")
    
    print("3. Generating C++ Code...")
    cpp_header = export_to_cpp(model, spatial_dim=128)
    
    header_path = "backend/compiler/ngn_model.h"
    with open(header_path, "w") as f:
        f.write(cpp_header)
        
    main_cpp = """
    #include <iostream>
    #include <vector>
    #include "ngn_model.h"

    int main() {
        float input[128];
        for(int i=0; i<128; i++) input[i] = 1.0f;
        
        float output[2];
        ngn_inference(input, output);
        
        std::cout << output[0] << " " << output[1] << std::endl;
        return 0;
    }
    """
    
    main_path = "backend/compiler/test_main.cpp"
    with open(main_path, "w") as f:
        f.write(main_cpp)
        
    print("4. Compiling C++...")
    try:
        subprocess.check_call(["g++", main_path, "-o", "backend/compiler/test_ngn", "-Ibackend/compiler"])
    except FileNotFoundError:
        print("Error: g++ not found. Skipping C++ execution.")
        return

    print("5. Running C++ Inference...")
    result = subprocess.check_output(["./backend/compiler/test_ngn"]).decode().strip()
    c_out = [float(x) for x in result.split()]
    print(f"C++ Output:    {c_out}")
    
    # Compare
    diff = np.abs(py_probs - c_out)
    print(f"Difference: {diff}")
    
    if np.all(diff < 1e-4):
        print("SUCCESS: Python and C++ outputs match!")
    else:
        print("FAILURE: Outputs verify diverge.")

if __name__ == "__main__":
    run_verification()
