from torch.utils.data import Dataset
from src.preprocessing.load_data import load_metadata, load_image, load_annotation
import torch



class DemographicsDataset(Dataset):
    def __init__(self, split="tumor", transform=None):
        tumor_df, no_tumor_df = load_metadata()
        self.df = tumor_df if split == "tumor" else no_tumor_df
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = load_image(row["image_id"])
        age = row["age"]
        gender_raw = row["gender"]

        if isinstance(gender_raw, str):
            gender_raw = gender_raw.lower().strip()
            if gender_raw in ["male", "m"]:
                gender = 0
            elif gender_raw in ["female", "f"]:
                gender = 1
            else:
                return None
        else:
            gender = int(gender_raw)

    


        if self.transform:
            image = self.transform(image)

        return (
                image,
                torch.as_tensor(age, dtype=torch.float32),
                torch.as_tensor(gender, dtype=torch.long)
            )


class TumorPresenceDataset(Dataset):
    def __init__(self, transform=None):
        tumor_df, no_tumor_df = load_metadata()
        tumor_df = tumor_df.copy()
        no_tumor_df = no_tumor_df.copy()
        self.transform = transform

        tumor_df["presence"]= 1
        no_tumor_df["presence"]= 0

        self.df = tumor_df.append(no_tumor_df, ignore_index=True)

        self.transform = transform

        def __len__(self):
            return len(self.df)
        

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            image = load_image(row["image_id"])
            label = row["label"]

            if self.transform:
                image = self.transform(image)

            return image, label
        

class LocalizationDataset(Dataset):
    def __init__(self, transform=None):
        tumor_df, _ = load_metadata
        self.df = tumor_df
        self.transform = transform

        def __len__(self):
            return len(self.df)
        
        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            image = load_image(row["iamge_id"])
            annotation = load_annotation(row["image_id"])

            if self.transform:
                image = self.transform(image)

            return image, annotation
    

class TumorTypeDataset(Dataset):
    def __init__(self, transform= None):
        tumor_df, _ = load_metadata
        self.df = tumor_df(tumor_df["tumor"]== 1)
        self.transform = transform

    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = load_image(row["image_id"])
        label = row["label"]

        if self.transform:
            image = self.transform(image)


        return image, label



