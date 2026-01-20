import json
import matplotlib.pyplot as plt
import pandas as pd
import matplotlib.patches as patches
from PIL import Image 
import os

#1. Define paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
DATA_ROOT = os.path.join(BASE_DIR, "data", "raw")

ANNOTATIONS_DIR = os.path.join(DATA_ROOT, "Annotations")
IMAGES_DIR = os.path.join(DATA_ROOT, "images")

NO_TUMOR_CSV = os.path.join(DATA_ROOT, "notumorimages.csv")
TUMOR_CSV = os.path.join(DATA_ROOT, "dataset_cleaned_final.csv")

# Load csv files and inspect structure(number of samples, color names, label schema)
tumor_df = pd.read_csv(TUMOR_CSV)
no_tumor_df = pd.read_csv(NO_TUMOR_CSV)

print("Tumor csv shape: ", tumor_df.shape )
print("No tumor csv shape: ", no_tumor_df.shape)

print("Tumor csv column count:", tumor_df.columns)
print("No tumor csv column count:", no_tumor_df.columns)

print("Tumor csv age statistics:")
print(tumor_df["age"].describe)

print("Non tumor age statistics:")
print(no_tumor_df["age"].describe())

print("Tumor csv gender distribution:")
print(tumor_df["gender"].value_counts)

print("No tumor csv gender distibution:")
print(no_tumor_df["gender"].value_counts)

plt.hist(tumor_df["age"], bins =20)
plt.title("Age Distribution (Tumor)")
plt.show()

plt.hist(no_tumor_df["age"], bins =20)
plt.title("Age Distribution (No Tumor)")
plt.show()

sample_image_id = tumor_df.iloc[0]['image_id']

image_path = os.path.join(IMAGES_DIR, sample_image_id)
annotation_name = os.path.splitext(sample_image_id)[0]+ ".json"
annotation_path = os.path.join(ANNOTATIONS_DIR, annotation_name)

image = Image.open(image_path)
with open (annotation_path, "r") as f:
    annotation = json.load(f)

fig, ax = plt.subplots(1)
ax.imshow(image)


bbox = None
for shape in annotation["shapes"]:
    if shape == "rectangle":
        bbox = shape["points"]
        break


if bbox is None:
    raise ValueError("No rectangle annotation found")

(x1 , y1), (x2 , y2) = bbox
rect = patches.Rectangle(
    (x1,y1),
    x2-x1,
    y2-y1,
    linewidth=2,
    edgecolor="red",
    facecolor="none"

)

ax.add_patch(rect)
plt.show()