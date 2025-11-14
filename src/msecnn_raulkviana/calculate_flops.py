#!/usr/bin/env python3
"""
Script to calculate FLOPs (Floating Point Operations) for MSE-CNN model stages
"""

import torch
from fvcore.nn import FlopCountAnalysis, parameter_count
import msecnn

# Device
DEVICE = "cpu"  # Use CPU for FLOPs calculation
QP = 32


def calculate_model_flops(model, input_tensor, model_name="Model", *args):
    """
    Calculate FLOPs for a given model and input
    
    Args:
        model: PyTorch model
        input_tensor: Input tensor
        model_name: Name for display
        *args: Additional arguments to pass to model
    """
    print(f"\n{'='*70}")
    print(f"{model_name} FLOPs Analysis")
    print(f"{'='*70}")
    
    # Calculate FLOPs
    flops = FlopCountAnalysis(model, (input_tensor,) + args)
    total_flops = flops.total()
    
    # Get parameter count
    params = parameter_count(model)
    total_params = params['']  # Total parameters
    
    # Convert to human-readable format
    flops_m = total_flops / 1e6  # MFLOPs
    flops_g = total_flops / 1e9  # GFLOPs
    params_k = total_params / 1e3  # K parameters
    params_m = total_params / 1e6  # M parameters
    
    print(f"Input shape: {input_tensor.shape}")
    if args:
        print(f"Additional inputs: {[arg.shape if isinstance(arg, torch.Tensor) else arg for arg in args]}")
    print(f"\nTotal FLOPs: {total_flops:,}")
    print(f"  = {flops_m:.2f} MFLOPs")
    print(f"  = {flops_g:.4f} GFLOPs")
    print(f"\nTotal Parameters: {total_params:,}")
    print(f"  = {params_k:.2f} K")
    print(f"  = {params_m:.4f} M")
    
    # Detailed breakdown by operation type
    print(f"\nFLOPs by operation type:")
    by_operator = flops.by_operator()
    for op, count in sorted(by_operator.items(), key=lambda x: x[1], reverse=True):
        if count > 0:
            print(f"  {op:30s}: {count:15,} ({count/total_flops*100:5.2f}%)")
    
    return total_flops, total_params


def main():
    """Main function to calculate FLOPs for all stages"""
    print("MSE-CNN FLOPs Calculation")
    print("=" * 70)
    
    # Initialize models
    print("\nInitializing models...")
    stg1_2 = msecnn.MseCnnStg1(device=DEVICE, QP=QP).to(DEVICE)
    stg3 = msecnn.MseCnnStgX(device=DEVICE, QP=QP).to(DEVICE)
    stg4 = msecnn.MseCnnStgX(device=DEVICE, QP=QP).to(DEVICE)
    stg5 = msecnn.MseCnnStgX(device=DEVICE, QP=QP).to(DEVICE)
    stg6 = msecnn.MseCnnStgX(device=DEVICE, QP=QP).to(DEVICE)
    
    # Set to eval mode
    stg1_2.eval()
    stg3.eval()
    stg4.eval()
    stg5.eval()
    stg6.eval()
    
    # Store results
    results = {}
    
    # ========== Stage 2: 64x64 CUs ==========
    print("\n" + "="*70)
    print("STAGE 2 (First Decision Point)")
    print("="*70)
    
    # Stage 2 model is designed for 64x64 inputs only
    # The sub-network uses two stride-4 convolutions:
    # 64x64 -> 16x16 -> 4x4 -> flatten to 128 features
    cu = torch.randn(1, 1, 64, 64).to(DEVICE)
    cu_size_tensor = torch.tensor([[64, 64]]).to(DEVICE)
    cu_pos_tensor = torch.tensor([[0, 0]]).to(DEVICE)
    
    flops, params = calculate_model_flops(
        stg1_2, cu, 
        "Stage 2 - 64x64",
        cu_size_tensor, cu_pos_tensor
    )
    results["Stage 2 - 64x64"] = (flops, params)
    
    # ========== Stage 3-6: Various CU sizes ==========
    # Stage 3 and beyond use MseCnnStgX with parent info
    # These stages expect 16-channel feature maps, not raw 1-channel pixels
    
    stages_config = [
        (stg3, "Stage 3", 64, [(32, 32), (32, 64), (16, 16), (16, 32), (16, 64), (8, 8), (4, 4)]),
        (stg4, "Stage 4", 32, [(16, 16), (16, 32), (8, 8), (8, 16), (4, 4), (4, 8)]),
        (stg5, "Stage 5", 16, [(8, 8), (8, 16), (4, 4), (4, 8)]),
        (stg6, "Stage 6", 8, [(4, 4), (4, 8)]),
    ]
    
    for model, stage_name, parent_axis, cu_sizes in stages_config:
        print(f"\n" + "="*70)
        print(f"{stage_name} (parent_axis={parent_axis})")
        print("="*70)
        
        for height, width in cu_sizes:
            # Use 16-channel input (feature maps, not raw pixels)
            cu = torch.randn(1, 16, height, width).to(DEVICE)
            cu_size_tensor = torch.tensor([[height, width]]).to(DEVICE)
            cu_pos_tensor = torch.tensor([[0, 0]]).to(DEVICE)
            splits = torch.tensor([1]).to(DEVICE)  # Quad-tree split from parent
            
            desc = f"{height}x{width}"
            try:
                flops, params = calculate_model_flops(
                    model, cu,
                    f"{stage_name} - {desc}",
                    parent_axis, splits, cu_size_tensor, cu_pos_tensor
                )
                results[f"{stage_name} - {desc}"] = (flops, params)
            except Exception as e:
                print(f"  Skipped {desc}: {str(e)[:80]}")
    
    # ========== Summary ==========
    print(f"\n" + "="*70)
    print("SUMMARY - FLOPs for All Configurations")
    print("="*70)
    print(f"\n{'Configuration':<30} {'FLOPs (M)':<15} {'Params (K)':<15}")
    print("-" * 70)
    
    for config, (flops, params) in results.items():
        flops_m = flops / 1e6
        params_k = params / 1e3
        print(f"{config:<30} {flops_m:>12.2f}   {params_k:>12.2f}")
    
    # Calculate average and total
    avg_flops = sum(f for f, _ in results.values()) / len(results)
    total_params_all = stg1_2  # All stages share same parameters except stage-specific
    
    print("-" * 70)
    print(f"{'Average FLOPs':<30} {avg_flops/1e6:>12.2f}")
    
    print(f"\n\nNote: FLOPs vary based on input CU size.")
    print("Stages 2-6 process CUs of different sizes in a hierarchical manner.")


if __name__ == "__main__":
    main()
