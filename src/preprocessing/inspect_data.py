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

print("\nTumor csv columns:" )
print(tumor_df.columns)

print("\n No tumor csv columns:")
print(no_tumor_df.columns)

#3. Basic dataset statistics (label distribution, imbalance, feasibility of stage 1, dataset bias)
print("\n Tumor label distribution:")
print(tumor_df["label"].value_counts())

print("\n No tumor label distribution")
print(no_tumor_df["label"].value_counts())

#4. if age and gender exists
if "age" in tumor_df.columns:
    print("\n Age stats:")
    print(tumor_df["label"].describe())

if "gender" in tumor_df.columns:
    print("\n Gender distribution:")
    print(tumor_df["gender"].value_counts())

#5. load 1 image for checks
sample_image = tumor_df.iloc[0]["image_id"]
image_path = os.path.join(IMAGES_DIR, "IMG000001.JPEG")

image = Image.open(image_path)

plt.figure(figsize=(6,8))
plt.imshow(image)
plt.axis("off")
plt.title("Sample image Check")
plt.show


#6. Load corresponding JSON annotations
annotation_name= "IMG000001.jpeg".replace(".jpeg", ".json")
annotation_path= os.path.join(ANNOTATIONS_DIR, annotation_name)

with open(annotation_path, "r") as f:
    annotation = json.load(f)

print("Annotation keys:", annotation.keys())
print("Annotation shapes:", len(annotation["shapes"]))

# 7. Extract Rectangle bounding boxes from the annotation files
bbox = None # initailize bounding box

for shape in annotation["shapes"]:
    if shape["shape_type"] == "rectangle":
        (x1,y1), (x2,y2) = shape["points"]
        bbox = (x1,y1,x2,y2)
        break

    if bbox is None:
        raise ValueError("No rectangle found")

fig, ax = plt.subplots(1,figsize=(6,8))
ax.imshow(image)

xmin, ymin, xmax,ymax = bbox
width = xmax - xmin
height = ymax - ymin

rect = (patches.Rectangle)(
    (xmin, ymin),
    width,
    height,
    linewidth=2,
    edgecolor= "red",
    facecolor= "none")

ax.add_patch(rect)
ax.set_title("Tumor Image with Bounding box")
ax.axis("off")
plt.show()

# 7. Show 1 sample of non tumor image
no_tumor_image_name = no_tumor_df.iloc[0]["image_id"]
no_tumor_path = os.path.join(IMAGES_DIR, "IMG001868.jpeg")

no_tumor_image = Image.open(no_tumor_path)

plt.figure(figsize=(6,8))
plt.imshow(no_tumor_image)
plt.axis("off")
plt.title("No tumor Sample Image")
plt.show()





