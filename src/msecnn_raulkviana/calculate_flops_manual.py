"""
Manual FLOPs calculation for MSE-CNN stages
Counts all operations including Conv2d, Linear, PReLU, Add, Mul, etc.
"""

import torch
import torch.nn as nn

def count_conv2d_flops(in_channels, out_channels, kernel_size, input_shape, stride=1, padding=0):
    """Calculate FLOPs for a Conv2d operation"""
    if isinstance(kernel_size, int):
        kernel_size = (kernel_size, kernel_size)
    if isinstance(stride, int):
        stride = (stride, stride)
    if isinstance(padding, int):
        padding = (padding, padding)
    
    # Calculate output dimensions
    h_in, w_in = input_shape
    h_out = (h_in + 2*padding[0] - kernel_size[0]) // stride[0] + 1
    w_out = (w_in + 2*padding[1] - kernel_size[1]) // stride[1] + 1
    
    # FLOPs = output_size * kernel_ops
    # kernel_ops = kernel_h * kernel_w * in_channels * out_channels * 2 (multiply-add)
    kernel_flops = kernel_size[0] * kernel_size[1] * in_channels * 2  # 2 for multiply-add
    total_flops = h_out * w_out * out_channels * kernel_flops
    
    return total_flops, (h_out, w_out)

def count_linear_flops(in_features, out_features):
    """Calculate FLOPs for a Linear layer"""
    # Each output = in_features multiplications + (in_features-1) additions
    return out_features * in_features * 2  # 2 for multiply-add

def count_prelu_flops(num_elements):
    """Calculate FLOPs for PReLU activation"""
    # PReLU: x if x > 0 else alpha * x (1 comparison + 1 conditional multiply)
    return num_elements * 2

def count_add_flops(num_elements):
    """Calculate FLOPs for element-wise addition"""
    return num_elements

def count_mul_flops(num_elements):
    """Calculate FLOPs for element-wise multiplication"""
    return num_elements


def calculate_stage2_flops(h, w):
    """Calculate FLOPs for Stage 2 (MseCnnStg1) with input size (h, w)"""
    total_flops = 0
    current_shape = (h, w)
    
    print(f"\n  Stage 2 - {h}x{w} CU:")
    
    # first_simple_conv: Conv2d(1->16, k=3, stride=1, padding=same)
    flops, current_shape = count_conv2d_flops(1, 16, 3, current_shape, stride=1, padding=1)
    total_flops += flops
    print(f"    first_simple_conv (Conv2d): {flops:,} FLOPs -> {current_shape}")
    
    # PReLU after first conv
    flops = count_prelu_flops(16 * current_shape[0] * current_shape[1])
    total_flops += flops
    print(f"    PReLU: {flops:,} FLOPs")
    
    # Residual Unit Stage 1 (assuming nr=1)
    # simple_conv_stg1: Conv2d(16->16, k=3, stride=1, padding=same)
    flops, _ = count_conv2d_flops(16, 16, 3, current_shape, stride=1, padding=1)
    total_flops += flops
    print(f"    simple_conv_stg1 (Conv2d): {flops:,} FLOPs")
    
    # PReLU
    flops = count_prelu_flops(16 * current_shape[0] * current_shape[1])
    total_flops += flops
    
    # simple_conv_no_activation_stg1: Conv2d(16->16, k=3, stride=1, padding=same)
    flops, _ = count_conv2d_flops(16, 16, 3, current_shape, stride=1, padding=1)
    total_flops += flops
    print(f"    simple_conv_no_activation_stg1 (Conv2d): {flops:,} FLOPs")
    
    # Add operation (residual connection)
    flops = count_add_flops(16 * current_shape[0] * current_shape[1])
    total_flops += flops
    print(f"    Add (residual): {flops:,} FLOPs")
    
    # PReLU activation
    flops = count_prelu_flops(16 * current_shape[0] * current_shape[1])
    total_flops += flops
    
    # Residual Unit Stage 2 (similar to Stage 1)
    flops, _ = count_conv2d_flops(16, 16, 3, current_shape, stride=1, padding=1)
    total_flops += flops
    print(f"    simple_conv_stg2 (Conv2d): {flops:,} FLOPs")
    
    flops = count_prelu_flops(16 * current_shape[0] * current_shape[1])
    total_flops += flops
    
    flops, _ = count_conv2d_flops(16, 16, 3, current_shape, stride=1, padding=1)
    total_flops += flops
    print(f"    simple_conv_no_activation_stg2 (Conv2d): {flops:,} FLOPs")
    
    flops = count_add_flops(16 * current_shape[0] * current_shape[1])
    total_flops += flops
    print(f"    Add (residual): {flops:,} FLOPs")
    
    flops = count_prelu_flops(16 * current_shape[0] * current_shape[1])
    total_flops += flops
    
    # Sub-network
    # QP_half_mask (element-wise multiply)
    flops = count_mul_flops(16 * current_shape[0] * current_shape[1])
    total_flops += flops
    
    # Conv2d(16->8, k=4, stride=4)
    flops, current_shape = count_conv2d_flops(16, 8, 4, current_shape, stride=4, padding=0)
    total_flops += flops
    print(f"    sub_net Conv2d(16->8): {flops:,} FLOPs -> {current_shape}")
    
    # PReLU
    flops = count_prelu_flops(8 * current_shape[0] * current_shape[1])
    total_flops += flops
    
    # Conv2d(8->8, k=4, stride=4)
    flops, current_shape = count_conv2d_flops(8, 8, 4, current_shape, stride=4, padding=0)
    total_flops += flops
    print(f"    sub_net Conv2d(8->8): {flops:,} FLOPs -> {current_shape}")
    
    # PReLU
    flops = count_prelu_flops(8 * current_shape[0] * current_shape[1])
    total_flops += flops
    
    # QP_half_mask
    flops = count_mul_flops(8 * current_shape[0] * current_shape[1])
    total_flops += flops
    
    # Flatten and Linear layers
    flat_size = 8 * current_shape[0] * current_shape[1]
    print(f"    Flatten: {flat_size} features")
    
    # Linear(128, 8)
    flops = count_linear_flops(flat_size, 8)
    total_flops += flops
    print(f"    Linear({flat_size}, 8): {flops:,} FLOPs")
    
    # PReLU
    flops = count_prelu_flops(8)
    total_flops += flops
    
    # Linear(8, 6)
    flops = count_linear_flops(8, 6)
    total_flops += flops
    print(f"    Linear(8, 6): {flops:,} FLOPs")
    
    # Softmax (approximate: 3 ops per element - exp, sum, div)
    flops = 6 * 3
    total_flops += flops
    
    print(f"    Total: {total_flops:,} FLOPs = {total_flops/1e6:.2f} MFLOPs")
    return total_flops


def calculate_stageX_flops(stage_num, h, w, parent_axis):
    """Calculate FLOPs for Stage 3-6 (MseCnnStgX) with input size (h, w)"""
    total_flops = 0
    current_shape = (h, w)
    min_dim = min(h, w)
    
    print(f"\n  Stage {stage_num} - {h}x{w} CU (parent_axis={parent_axis}):")
    
    # Input is 16-channel feature map (already processed by first_simple_conv)
    # No first_simple_conv in MseCnnStgX
    
    # Residual units (simplified - assuming 1 residual unit)
    # Conv2d(16->16, k=3, stride=1, padding=same)
    flops, _ = count_conv2d_flops(16, 16, 3, current_shape, stride=1, padding=1)
    total_flops += flops
    print(f"    Residual Conv2d(16->16): {flops:,} FLOPs")
    
    flops = count_prelu_flops(16 * current_shape[0] * current_shape[1])
    total_flops += flops
    
    flops, _ = count_conv2d_flops(16, 16, 3, current_shape, stride=1, padding=1)
    total_flops += flops
    print(f"    Residual Conv2d(16->16): {flops:,} FLOPs")
    
    flops = count_add_flops(16 * current_shape[0] * current_shape[1])
    total_flops += flops
    
    flops = count_prelu_flops(16 * current_shape[0] * current_shape[1])
    total_flops += flops
    
    # QP_half_mask
    flops = count_mul_flops(16 * current_shape[0] * current_shape[1])
    total_flops += flops
    
    # Size-specific convolution to normalize dimensions
    # Determine which conv layer is used based on input shape
    if min_dim == 32:
        if (h, w) == (32, 64) or (h, w) == (64, 32):
            # conv_32_64: stride=(4, 8)
            flops, current_shape = count_conv2d_flops(16, 16, (4, 8), current_shape, stride=(4, 8), padding=0)
        else:  # 32x32
            # conv_32_32: stride=(4, 4)
            flops, current_shape = count_conv2d_flops(16, 16, (4, 4), current_shape, stride=(4, 4), padding=0)
        total_flops += flops
        print(f"    conv_32_xx (Conv2d): {flops:,} FLOPs -> {current_shape}")
        sub_net_type = "min_32"
    
    elif min_dim == 16:
        if (h, w) == (16, 64) or (h, w) == (64, 16):
            flops, current_shape = count_conv2d_flops(16, 16, (4, 16), current_shape, stride=(4, 16), padding=0)
        elif (h, w) == (16, 32) or (h, w) == (32, 16):
            flops, current_shape = count_conv2d_flops(16, 16, (4, 8), current_shape, stride=(4, 8), padding=0)
        else:  # 16x16
            flops, current_shape = count_conv2d_flops(16, 16, (4, 4), current_shape, stride=(4, 4), padding=0)
        total_flops += flops
        print(f"    conv_16_xx (Conv2d): {flops:,} FLOPs -> {current_shape}")
        sub_net_type = "min_16"
    
    elif min_dim == 8:
        if (h, w) == (8, 64) or (h, w) == (64, 8):
            flops, current_shape = count_conv2d_flops(16, 16, (4, 32), current_shape, stride=(4, 32), padding=0)
        elif (h, w) == (8, 32) or (h, w) == (32, 8):
            flops, current_shape = count_conv2d_flops(16, 16, (4, 16), current_shape, stride=(4, 16), padding=0)
        elif (h, w) == (8, 16) or (h, w) == (16, 8):
            flops, current_shape = count_conv2d_flops(16, 16, (4, 8), current_shape, stride=(4, 8), padding=0)
        else:  # 8x8
            flops, current_shape = count_conv2d_flops(16, 16, (4, 4), current_shape, stride=(4, 4), padding=0)
        total_flops += flops
        print(f"    conv_8_xx (Conv2d): {flops:,} FLOPs -> {current_shape}")
        sub_net_type = "min_8"
    
    else:  # min_dim == 4
        if (h, w) == (4, 32) or (h, w) == (32, 4):
            flops, current_shape = count_conv2d_flops(16, 16, (2, 16), current_shape, stride=(2, 16), padding=0)
        elif (h, w) == (4, 16) or (h, w) == (16, 4):
            flops, current_shape = count_conv2d_flops(16, 16, (2, 8), current_shape, stride=(2, 8), padding=0)
        elif (h, w) == (4, 8) or (h, w) == (8, 4):
            flops, current_shape = count_conv2d_flops(16, 16, (2, 4), current_shape, stride=(2, 4), padding=0)
        else:  # 4x4
            flops, current_shape = count_conv2d_flops(16, 16, (2, 2), current_shape, stride=(2, 2), padding=0)
        total_flops += flops
        print(f"    conv_4_xx (Conv2d): {flops:,} FLOPs -> {current_shape}")
        sub_net_type = "min_4"
    
    # Sub-network based on min dimension
    flops = count_prelu_flops(16 * current_shape[0] * current_shape[1])
    total_flops += flops
    
    if sub_net_type == "min_32":
        # Conv2d(16->32, k=4, stride=4)
        flops, current_shape = count_conv2d_flops(16, 32, 4, current_shape, stride=4, padding=0)
        total_flops += flops
        print(f"    sub_net Conv2d(16->32): {flops:,} FLOPs -> {current_shape}")
        
        flops = count_prelu_flops(32 * current_shape[0] * current_shape[1])
        total_flops += flops
        
        # Conv2d(32->128, k=2, stride=2)
        flops, current_shape = count_conv2d_flops(32, 128, 2, current_shape, stride=2, padding=0)
        total_flops += flops
        print(f"    sub_net Conv2d(32->128): {flops:,} FLOPs -> {current_shape}")
        
        flops = count_prelu_flops(128 * current_shape[0] * current_shape[1])
        total_flops += flops
        
        # QP_half_mask
        flops = count_mul_flops(128 * current_shape[0] * current_shape[1])
        total_flops += flops
        
        flat_size = 128 * current_shape[0] * current_shape[1]
        flops = count_linear_flops(flat_size, 64)
        total_flops += flops
        print(f"    Linear({flat_size}, 64): {flops:,} FLOPs")
        
        flops = count_prelu_flops(64)
        total_flops += flops
        
        flops = count_linear_flops(64, 6)
        total_flops += flops
        print(f"    Linear(64, 6): {flops:,} FLOPs")
    
    elif sub_net_type == "min_16":
        # Conv2d(16->32, k=2, stride=2)
        flops, current_shape = count_conv2d_flops(16, 32, 2, current_shape, stride=2, padding=0)
        total_flops += flops
        print(f"    sub_net Conv2d(16->32): {flops:,} FLOPs -> {current_shape}")
        
        flops = count_prelu_flops(32 * current_shape[0] * current_shape[1])
        total_flops += flops
        
        # Conv2d(32->64, k=2, stride=2)
        flops, current_shape = count_conv2d_flops(32, 64, 2, current_shape, stride=2, padding=0)
        total_flops += flops
        print(f"    sub_net Conv2d(32->64): {flops:,} FLOPs -> {current_shape}")
        
        flops = count_prelu_flops(64 * current_shape[0] * current_shape[1])
        total_flops += flops
        
        # QP_half_mask
        flops = count_mul_flops(64 * current_shape[0] * current_shape[1])
        total_flops += flops
        
        flat_size = 64 * current_shape[0] * current_shape[1]
        flops = count_linear_flops(flat_size, 64)
        total_flops += flops
        print(f"    Linear({flat_size}, 64): {flops:,} FLOPs")
        
        flops = count_prelu_flops(64)
        total_flops += flops
        
        flops = count_linear_flops(64, 6)
        total_flops += flops
        print(f"    Linear(64, 6): {flops:,} FLOPs")
    
    elif sub_net_type == "min_8":
        # Conv2d(16->32, k=2, stride=2)
        flops, current_shape = count_conv2d_flops(16, 32, 2, current_shape, stride=2, padding=0)
        total_flops += flops
        print(f"    sub_net Conv2d(16->32): {flops:,} FLOPs -> {current_shape}")
        
        flops = count_prelu_flops(32 * current_shape[0] * current_shape[1])
        total_flops += flops
        
        # QP_half_mask
        flops = count_mul_flops(32 * current_shape[0] * current_shape[1])
        total_flops += flops
        
        flat_size = 32 * current_shape[0] * current_shape[1]
        flops = count_linear_flops(flat_size, 16)
        total_flops += flops
        print(f"    Linear({flat_size}, 16): {flops:,} FLOPs")
        
        flops = count_prelu_flops(16)
        total_flops += flops
        
        flops = count_linear_flops(16, 6)
        total_flops += flops
        print(f"    Linear(16, 6): {flops:,} FLOPs")
    
    else:  # min_4
        # Conv2d(16->32, k=2, stride=2)
        flops, current_shape = count_conv2d_flops(16, 32, 2, current_shape, stride=2, padding=0)
        total_flops += flops
        print(f"    sub_net Conv2d(16->32): {flops:,} FLOPs -> {current_shape}")
        
        flops = count_prelu_flops(32 * current_shape[0] * current_shape[1])
        total_flops += flops
        
        # QP_half_mask
        flops = count_mul_flops(32 * current_shape[0] * current_shape[1])
        total_flops += flops
        
        flat_size = 32 * current_shape[0] * current_shape[1]
        flops = count_linear_flops(flat_size, 16)
        total_flops += flops
        print(f"    Linear({flat_size}, 16): {flops:,} FLOPs")
        
        flops = count_prelu_flops(16)
        total_flops += flops
        
        flops = count_linear_flops(16, 6)
        total_flops += flops
        print(f"    Linear(16, 6): {flops:,} FLOPs")
    
    # Softmax
    flops = 6 * 3
    total_flops += flops
    
    print(f"    Total: {total_flops:,} FLOPs = {total_flops/1e6:.2f} MFLOPs")
    return total_flops


def main():
    print("="*70)
    print("MSE-CNN FLOPs Calculation (Manual)")
    print("="*70)
    print("\nCounting all operations: Conv2d, Linear, PReLU, Add, Mul, etc.")
    
    results = {}
    
    # Stage 2: 64x64 only
    print("\n" + "="*70)
    print("STAGE 2 (64x64 CUs)")
    print("="*70)
    flops = calculate_stage2_flops(64, 64)
    results["Stage 2 - 64x64"] = flops
    
    # Stage 3-6: Various sizes
    stages_config = [
        (3, 64, [(32, 32), (32, 64), (16, 16), (16, 32), (16, 64), (8, 8), (4, 4)]),
        (4, 32, [(16, 16), (16, 32), (8, 8), (8, 16), (4, 4), (4, 8)]),
        (5, 16, [(8, 8), (8, 16), (4, 4), (4, 8)]),
        (6, 8, [(4, 4), (4, 8)]),
    ]
    
    for stage_num, parent_axis, cu_sizes in stages_config:
        print("\n" + "="*70)
        print(f"STAGE {stage_num} (parent_axis={parent_axis})")
        print("="*70)
        
        for h, w in cu_sizes:
            flops = calculate_stageX_flops(stage_num, h, w, parent_axis)
            results[f"Stage {stage_num} - {h}x{w}"] = flops
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY - FLOPs for All Configurations")
    print("="*70)
    print(f"\n{'Configuration':<30} {'FLOPs (M)':<15} {'FLOPs':<15}")
    print("-" * 70)
    
    for config, flops in results.items():
        flops_m = flops / 1e6
        print(f"{config:<30} {flops_m:>12.2f}   {flops:>12,}")
    
    print("\n" + "="*70)
    print(f"Average FLOPs: {sum(results.values())/len(results)/1e6:.2f} MFLOPs")
    print("="*70)
    
    # Note
    print("\n📝 Notes:")
    print("  - Stage 2 processes raw 1-channel pixels (64x64 CUs)")
    print("  - Stages 3-6 process 16-channel feature maps (various CU sizes)")
    print("  - FLOPs include Conv2d, Linear, PReLU, Add, Mul operations")
    print("  - Smaller CUs require fewer FLOPs but occur more frequently")


if __name__ == "__main__":
    main()
