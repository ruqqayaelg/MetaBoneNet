import os
import json
import pandas as pd
from PIL import Image

#1. import datasets
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname("data")))
DATA_ROOT = os.path.join("data/raw")

ANNOTATION_DIR = os.path.join( DATA_ROOT , "Annotations")
IMAGES_DIR = os.path.join(DATA_ROOT, "images")

TUMOR_CSV = os.path.join(DATA_ROOT, "dataset_cleaned_final.csv")
NO_TUMOR_CSV = os.path.join(DATA_ROOT, "notumorimages.csv")

#2. Load csvs becuase we'll resuse this everywhere and keeps logic centralized
def load_metadata():
    tumor_df = pd.read_csv(TUMOR_CSV)
    no_tumor_df = pd.read_csv(NO_TUMOR_CSV)
    return tumor_df, no_tumor_df

#3.  load 1 image 
def load_image(image_name):
    image_path = os.path.join(IMAGES_DIR, image_name)
    image = Image.open(image_path)
    return image

#4. Load annotation:
def load_annotation(image_name):
    base_name = os.path.splitext(image_name)[0]
    annotation_name = base_name + ".json"
    annotation_path = os.path.join(ANNOTATION_DIR, annotation_name)

    with open (annotation_path, "r") as f:
        annotation = json.load(f)

    return annotation





if __name__ == "__main__":
    tumor_df, _ = load_metadata()
    ann = load_annotation(tumor_df.iloc[0]["image_id"])
    print(ann.keys())

