import os
from totalsegmentator.python_api import totalsegmentator

# Path to your CT scan (NIfTI format)
ct_path = "../data/output_data/1A_sample1/heart_ct.nii.gz"  # Update with your CT file path
output_dir = "../data/segmentation_output"

# Run TotalSegmentator (this will segment all supported structures)
totalsegmentator(
    input=ct_path,
    output=output_dir,
    task="heart",  # Use the 'heart' task for cardiac structures
    fast=True      # Set to False for best quality, True for speed
)

# The aortic root mask will be saved as:
aortic_root_mask = os.path.join(output_dir, "aortic_root.nii.gz")

if os.path.exists(aortic_root_mask):
    print(f"Aortic root mask saved at: {aortic_root_mask}")
else:
    print("Aortic root mask not found. Check TotalSegmentator output.")