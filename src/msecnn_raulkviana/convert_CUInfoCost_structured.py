"""Convert CUInfoCost.dat files to structured label format for MSE-CNN."""

import os
import csv
import pickle
from collections import defaultdict
from typing import Dict, List, Any

def read_cuinfo_dat(dat_file: str) -> List[Dict[str, Any]]:
    """Read CUInfoCost.dat file and parse into list of CU entries."""
    cu_list = []
    
    with open(dat_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            cu_entry = {
                'POC': int(row['poc']),
                'color_ch': int(row['color_channel']),
                'cu_pos': {
                    'CU_loc_left': int(row['cu_left']),
                    'CU_loc_top': int(row['cu_top'])
                },
                'cu_size': {
                    'width': int(row['cu_width']),
                    'height': int(row['cu_height'])
                },
                'RD0': float(row['rd_cost_mode0']),
                'RD1': float(row['rd_cost_mode1']),
                'RD2': float(row['rd_cost_mode2']),
                'RD3': float(row['rd_cost_mode3']),
                'RD4': float(row['rd_cost_mode4']),
                'RD5': float(row['rd_cost_mode5']),
                'split': int(row['min_mode'])  # min_mode is the split decision (0-5)
            }
            cu_list.append(cu_entry)
    
    return cu_list

def build_hierarchical_tree(cu_list: List[Dict[str, Any]], poc: int) -> List[Dict[str, Any]]:
    """
    Build hierarchical CTU trees from flat CU list.
    Each CTU is organized as a tree: root (128x128) -> children at different stages.
    """
    # Filter for this POC and luma channel only
    poc_cus = [cu for cu in cu_list if cu['POC'] == poc and cu['color_ch'] == 0]
    
    if not poc_cus:
        return []
    
    # Group CUs by their position to build CTU trees
    # A CTU is identified by its top-left position at the coarsest level
    ctu_map = defaultdict(list)
    
    for cu in poc_cus:
        # Calculate which CTU this CU belongs to (128x128 grid)
        ctu_x = (cu['cu_pos']['CU_loc_left'] // 128) * 128
        ctu_y = (cu['cu_pos']['CU_loc_top'] // 128) * 128
        ctu_key = (ctu_x, ctu_y)
        ctu_map[ctu_key].append(cu)
    
    # Build structured entries for each CTU
    structured_entries = []
    
    for (ctu_x, ctu_y), ctu_cus in ctu_map.items():
        # Create entry for this CTU
        entry = {
            'POC': poc,
            'color_ch': 0,
            'pic_name': f'frame_{poc:04d}_ctu_{ctu_x}_{ctu_y}',
            'split': 'unknown',  # train/val/test split, to be set later
        }
        
        # Build hierarchy by finding CUs at each stage position
        # We need to trace the actual partition tree, not just by size
        
        # Stage 1: Root CTU (128x128)
        root_cu = next((cu for cu in ctu_cus 
                       if cu['cu_pos']['CU_loc_left'] == ctu_x 
                       and cu['cu_pos']['CU_loc_top'] == ctu_y
                       and cu['cu_size']['width'] == 128
                       and cu['cu_size']['height'] == 128), None)
        
        if root_cu:
            entry['stg_1'] = root_cu
            
            # Based on root split decision, find children
            if root_cu['split'] == 1:  # Quad-tree split
                # Stage 2: Four 64x64 blocks
                for i in range(2):
                    for j in range(2):
                        child_x = ctu_x + i * 64
                        child_y = ctu_y + j * 64
                        child_cu = next((cu for cu in ctu_cus
                                       if cu['cu_pos']['CU_loc_left'] == child_x
                                       and cu['cu_pos']['CU_loc_top'] == child_y
                                       and cu['cu_size']['width'] == 64
                                       and cu['cu_size']['height'] == 64), None)
                        
                        if child_cu:
                            # Create separate entry for this child and its descendants
                            child_entry = build_child_entry(child_cu, ctu_cus, 2, poc)
                            if child_entry:
                                structured_entries.append(child_entry)
            else:
                # Non-split or other split types - still process as single entry
                entry = build_child_entry(root_cu, ctu_cus, 1, poc)
                if entry:
                    structured_entries.append(entry)
        
    return structured_entries

def build_child_entry(parent_cu: Dict[str, Any], all_cus: List[Dict[str, Any]], 
                      stage: int, poc: int) -> Dict[str, Any]:
    """
    Recursively build entry with all child stages for a given parent CU.
    """
    entry = {
        'POC': poc,
        'color_ch': 0,
        'pic_name': f'frame_{poc:04d}_cu_{parent_cu["cu_pos"]["CU_loc_left"]}_{parent_cu["cu_pos"]["CU_loc_top"]}',
        'split': 'unknown',
        f'stg_{stage}': parent_cu
    }
    
    # Determine next stage size based on split decision
    if parent_cu['split'] == 0:  # Non-split
        return entry
    
    parent_size = parent_cu['cu_size']['width']
    parent_x = parent_cu['cu_pos']['CU_loc_left']
    parent_y = parent_cu['cu_pos']['CU_loc_top']
    
    # Find children based on split mode
    child_size = parent_size // 2  # For quad-tree
    
    # Look for children at next stage
    if stage < 6:
        children = [cu for cu in all_cus
                   if cu['cu_pos']['CU_loc_left'] >= parent_x
                   and cu['cu_pos']['CU_loc_left'] < parent_x + parent_size
                   and cu['cu_pos']['CU_loc_top'] >= parent_y
                   and cu['cu_pos']['CU_loc_top'] < parent_y + parent_size
                   and cu['cu_size']['width'] <= child_size
                   and cu['cu_size']['height'] <= child_size
                   and (cu['cu_pos']['CU_loc_left'], cu['cu_pos']['CU_loc_top']) != (parent_x, parent_y)]
        
        # Add immediate children to next stage
        for child_cu in children:
            child_stage = stage + 1
            if child_stage <= 6:
                entry[f'stg_{child_stage}'] = child_cu
                # Note: For simplicity, we're adding all descendants to the same entry
                # A more sophisticated approach would create separate entries for each branch
    
    return entry

def organize_by_hierarchy_simple(cu_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Simplified approach: Create one entry per CU, with stages representing the hierarchy level.
    This matches how the original structured labels are organized.
    """
    structured_data = []
    
    # Group by POC
    by_poc = defaultdict(list)
    for cu in cu_list:
        if cu['color_ch'] == 0:  # Only luma
            by_poc[cu['POC']].append(cu)
    
    # Size-based stage assignment
    def get_stage_from_size(width: int, height: int) -> int:
        """Determine stage based on CU size."""
        max_dim = max(width, height)
        if max_dim == 128:
            return 1
        elif max_dim == 64:
            return 2
        elif max_dim == 32:
            return 3
        elif max_dim == 16:
            return 4
        elif max_dim == 8:
            return 5
        else:  # 4 or smaller
            return 6
    
    # Process each POC
    for poc, cus in by_poc.items():
        # Group CUs by position and size to form hierarchical entries
        # Each unique CTU path becomes one entry
        
        # Create one entry per leaf CU (smallest units)
        for cu in cus:
            stage = get_stage_from_size(cu['cu_size']['width'], cu['cu_size']['height'])
            
            entry = {
                'POC': poc,
                'color_ch': 0,
                'pic_name': f'frame_{poc:04d}',
                'split': 'unknown',  # Will be set based on train/val/test
                f'stg_{stage}': cu
            }
            
            # Try to find parent CUs for earlier stages
            for parent_stage in range(stage - 1, 0, -1):
                parent_size = 128 // (2 ** (parent_stage - 1))
                
                # Find parent that contains this CU
                parent_cu = next((p for p in cus
                                 if p['cu_pos']['CU_loc_left'] <= cu['cu_pos']['CU_loc_left']
                                 and p['cu_pos']['CU_loc_top'] <= cu['cu_pos']['CU_loc_top']
                                 and p['cu_pos']['CU_loc_left'] + p['cu_size']['width'] >= cu['cu_pos']['CU_loc_left'] + cu['cu_size']['width']
                                 and p['cu_pos']['CU_loc_top'] + p['cu_size']['height'] >= cu['cu_pos']['CU_loc_top'] + cu['cu_size']['height']
                                 and p['cu_size']['width'] == parent_size
                                 and p['cu_size']['height'] == parent_size), None)
                
                if parent_cu:
                    entry[f'stg_{parent_stage}'] = parent_cu
            
            structured_data.append(entry)
    
    return structured_data

def save_structured_labels(data: List[Dict[str, Any]], output_file: str):
    """Save structured labels in pickle format."""
    with open(output_file + '.txt', 'wb') as f:
        pickle.dump(data, f)
    print(f"Saved {len(data)} entries to {output_file}.txt")

def main():
    # Configuration - Process RAISE_Valid_768x512 QP22
    INPUT_FILE = r"C:\Users\adibr\Desktop\Anant\MTECH\sem3\MSE-CNN-Implementations-main\CUInfoCost_val_QP22.csv"
    OUTPUT_DIR = r"C:\Users\adibr\Desktop\Anant\MTECH\sem3\MSE-CNN-Implementations-main\structured_labels\valid"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # File metadata
    RESOLUTION = "768x512"
    QP = 22
    DATASET = "RAISE_Valid"
    
    print(f"Processing: {DATASET}_{RESOLUTION} QP={QP}")
    print(f"Input file: {INPUT_FILE}")
    print("=" * 70)
    
    if not os.path.exists(INPUT_FILE):
        print(f"Error: {INPUT_FILE} not found!")
        return
    
    # Read and parse
    print("\nReading CU entries from .dat file...")
    cu_list = read_cuinfo_dat(INPUT_FILE)
    print(f"  Read {len(cu_list)} CU entries from .dat file")
    
    # Print sample entry to verify parsing
    if cu_list:
        print("\nSample CU entry (first entry):")
        print(f"  POC: {cu_list[0]['POC']}")
        print(f"  Position: ({cu_list[0]['cu_pos']['CU_loc_left']}, {cu_list[0]['cu_pos']['CU_loc_top']})")
        print(f"  Size: {cu_list[0]['cu_size']['width']}x{cu_list[0]['cu_size']['height']}")
        print(f"  Split mode: {cu_list[0]['split']}")
        print(f"  RD costs: RD0={cu_list[0]['RD0']:.2f}, RD1={cu_list[0]['RD1']:.2f}")
    
    # Organize into hierarchical structure (using simplified approach)
    print("\nOrganizing into hierarchical structure...")
    structured_data = organize_by_hierarchy_simple(cu_list)
    print(f"  Organized into {len(structured_data)} hierarchical structures")
    
    # Print sample structured entry
    if structured_data:
        print("\nSample structured entry (first entry):")
        sample = structured_data[0]
        print(f"  POC: {sample['POC']}")
        print(f"  pic_name: {sample['pic_name']}")
        print(f"  Stages present: {[k for k in sample.keys() if k.startswith('stg_')]}")
        
        # Print details of each stage in the sample (only first 2 stages)
        for stage_key in sorted([k for k in sample.keys() if k.startswith('stg_')])[:2]:
            stage_data = sample[stage_key]
            print(f"    {stage_key}: pos=({stage_data['cu_pos']['CU_loc_left']}, {stage_data['cu_pos']['CU_loc_top']}), "
                  f"size={stage_data['cu_size']['width']}x{stage_data['cu_size']['height']}, split={stage_data['split']}")
    
    # Save with proper naming convention
    output_file = f"{OUTPUT_DIR}/{DATASET}_{RESOLUTION}_QP{QP}_Enc_processed_labels"
    save_structured_labels(structured_data, output_file)
    
    print("\n" + "=" * 70)
    print("Processing complete!")
    print(f"Output saved to: {output_file}.txt")
    print("\nNext step: Run adding_real_CTU.py to add pixel data from YUV file")
    print(f"  Command: python adding_real_CTU.py --splits valid --target-resolution {RESOLUTION}")

if __name__ == "__main__":
    main()