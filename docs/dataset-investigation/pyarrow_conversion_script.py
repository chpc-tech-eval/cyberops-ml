import pyarrow.parquet as pq
from pathlib import Path

# Open the first patient record
filename = "train-00001-of-00149.parquet"
table = pq.read_table(filename, columns=["subject_id", "ncct"])
patient = table.to_pylist()[0]

print("Patient ID:", patient["subject_id"])

# Get the embedded CT scan
scan = patient["ncct"]
data = scan["bytes"]
original_path = scan["path"]

print("Original file:", original_path)
print("Image size:", len(data) / (1024 * 1024), "MB")

# Create an output folder
output_folder = Path("ISLES_sample")
output_folder.mkdir(exist_ok=True)

# Save the CT scan
output_name = Path(original_path).name if original_path else "ncct.nii.gz"
output_file = output_folder / output_name

output_file.write_bytes(data)

print("\nSUCCESS!")
print("Extracted CT scan:", output_file.resolve())
