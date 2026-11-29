import pyarrow.parquet as pq
from pathlib import Path

# Open the first patient record
table = pq.read_table(
    "train-00001-of-00149.parquet",
    columns=["subject_id", "lesion_mask"]
)

patient = table.to_pylist()[0]
mask = patient["lesion_mask"]

print("Patient:", patient["subject_id"])
print("Mask file:", mask["path"])

# Save the lesion mask
folder = Path("ISLES_sample")
folder.mkdir(exist_ok=True)

filename = Path(mask["path"]).name
output = folder / filename

output.write_bytes(mask["bytes"])

print("SUCCESS! Mask saved at:", output.resolve())