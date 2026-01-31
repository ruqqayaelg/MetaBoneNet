from torch.utils.data import Dataset
from load_data import load_metadata , load_image , load_annotation


class DemographicsDataset(Dataset):
    def __init__(self, split="tumor", transform=None):
        tumor_df, no_tumor_df = load_metadata()
        self.df = tumor_df if split == "tumor" else no_tumor_df
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __item__(self, idx):
        row = self.df.iloc[idx]
        image = load_image(row["image_id"])
        age = row["age"]
        gender = row["gender"]


        if self.transform:
            image = self.transform(image)

        return image, age, gender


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



