"""
Parse binary CUInfoCost.dat file and convert to CSV format.
Based on VTM encoder output format.
"""

import struct
import csv
import sys

def parse_binary_dat(input_file, output_file):
    """
    Parse binary .dat file to CSV.
    
    Expected binary format per CU entry (based on VTM format):
    - poc: uint16 (2 bytes, offset 0-1)
    - color_channel: uint16 (2 bytes, offset 2-3)
    - cu_left: uint16 (2 bytes, offset 4-5)
    - cu_top: uint16 (2 bytes, offset 6-7)
    - cu_width: uint16 (2 bytes, offset 8-9)
    - cu_height: uint16 (2 bytes, offset 10-11)
    - rd_cost_mode0: double (8 bytes, offset 12-19)
    - rd_cost_mode1: double (8 bytes, offset 20-27)
    - rd_cost_mode2: double (8 bytes, offset 28-35)
    - rd_cost_mode3: double (8 bytes, offset 36-43)
    - rd_cost_mode4: double (8 bytes, offset 44-51)
    - rd_cost_mode5: double (8 bytes, offset 52-59)
    
    Total: 12 + 48 = 60 bytes per entry
    min_mode is calculated as the mode with minimum RD cost
    """
    
    ENTRY_SIZE = 60  # Total bytes per CU entry
    
    print(f"Reading binary file: {input_file}")
    
    with open(input_file, 'rb') as f:
        data = f.read()
    
    total_bytes = len(data)
    num_entries = total_bytes // ENTRY_SIZE
    
    print(f"File size: {total_bytes} bytes")
    print(f"Expected entries: {num_entries} (assuming {ENTRY_SIZE} bytes per entry)")
    
    # Parse entries
    entries = []
    for i in range(num_entries):
        offset = i * ENTRY_SIZE
        chunk = data[offset:offset + ENTRY_SIZE]
        
        if len(chunk) < ENTRY_SIZE:
            print(f"Warning: Incomplete entry at index {i}, skipping remaining data")
            break
        
        try:
            # Unpack binary data
            # Format: 6 uint16 (H), 6 doubles (d)
            unpacked = struct.unpack('<6H6d', chunk)
            
            poc = unpacked[0]
            color_channel = unpacked[1]
            cu_left = unpacked[2]
            cu_top = unpacked[3]
            cu_width = unpacked[4]
            cu_height = unpacked[5]
            rd_cost_mode0 = unpacked[6]
            rd_cost_mode1 = unpacked[7]
            rd_cost_mode2 = unpacked[8]
            rd_cost_mode3 = unpacked[9]
            rd_cost_mode4 = unpacked[10]
            rd_cost_mode5 = unpacked[11]
            
            # Calculate min_mode: find the mode with minimum RD cost
            # Ignore modes with cost = 0.0 (means mode not valid)
            rd_costs = [rd_cost_mode0, rd_cost_mode1, rd_cost_mode2, 
                       rd_cost_mode3, rd_cost_mode4, rd_cost_mode5]
            
            # Filter out zero costs and find minimum
            valid_costs = [(idx, cost) for idx, cost in enumerate(rd_costs) if cost > 0.0]
            if valid_costs:
                min_mode = min(valid_costs, key=lambda x: x[1])[0]
            else:
                # If all costs are 0, default to mode 0
                min_mode = 0
            
            entry = {
                'poc': poc,
                'color_channel': color_channel,
                'cu_left': cu_left,
                'cu_top': cu_top,
                'cu_width': cu_width,
                'cu_height': cu_height,
                'rd_cost_mode0': rd_cost_mode0,
                'rd_cost_mode1': rd_cost_mode1,
                'rd_cost_mode2': rd_cost_mode2,
                'rd_cost_mode3': rd_cost_mode3,
                'rd_cost_mode4': rd_cost_mode4,
                'rd_cost_mode5': rd_cost_mode5,
                'min_mode': min_mode
            }
            
            entries.append(entry)
            
        except struct.error as e:
            print(f"Error unpacking entry {i}: {e}")
            continue
    
    print(f"Successfully parsed {len(entries)} entries")
    
    # Write to CSV
    if entries:
        print(f"\nWriting to CSV: {output_file}")
        fieldnames = ['poc', 'color_channel', 'cu_left', 'cu_top', 'cu_width', 'cu_height',
                     'rd_cost_mode0', 'rd_cost_mode1', 'rd_cost_mode2', 'rd_cost_mode3',
                     'rd_cost_mode4', 'rd_cost_mode5', 'min_mode']
        
        with open(output_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(entries)
        
        print(f"CSV file created successfully!")
        
        # Show sample
        print("\nSample entries (first 3):")
        for i, entry in enumerate(entries[:3]):
            print(f"\nEntry {i+1}:")
            print(f"  POC: {entry['poc']}, Channel: {entry['color_channel']}")
            print(f"  Position: ({entry['cu_left']}, {entry['cu_top']})")
            print(f"  Size: {entry['cu_width']}x{entry['cu_height']}")
            print(f"  Min mode: {entry['min_mode']}")
            print(f"  RD0: {entry['rd_cost_mode0']:.2f}, RD1: {entry['rd_cost_mode1']:.2f}")
    else:
        print("No entries parsed!")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        input_file = sys.argv[1]
        output_file = sys.argv[2] if len(sys.argv) > 2 else input_file.replace('.dat', '.csv')
    else:
        input_file = r"C:\Users\adibr\Desktop\Anant\MTECH\sem3\MSE-CNN-Implementations-main\CUInfoCost_val_QP22.dat"
        output_file = r"C:\Users\adibr\Desktop\Anant\MTECH\sem3\MSE-CNN-Implementations-main\CUInfoCost_val_QP22.csv"
    
    parse_binary_dat(input_file, output_file)
