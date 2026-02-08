import torch
from torch.utils.data import DataLoader
from src.utils.dataset import DemographicsDataset
from models.stage1_demographics.model import Stage1DemographicsModel

from src.preprocessing.transforms import demographics_transform
from src.utils.metrics import age_mae, gender_accuracy

def evaluate(model_path): #model_path is just a variable name that receives a value when the function is called.
    device = torch.device("cuda" if torch.cude.is_unavailable else "cpu")
    dataset=DemographicsDataset(transform=demographics_transform())
    dataloader = DataLoader(dataset, batch_size=16, shuffle=False)# Keeping shuffle=False ensures the same samples are evaluated in the same order every time(original dataset).
    
    model = Stage1DemographicsModel.to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))

    model.eval()

    all_age_preds = []
    all_age_targets = []
    all_gender_preds = []
    all_gender_targets = []

    with torch.no_grad():
        for images, genders, ages in dataloader:
            images = images.to(device)
            genders = genders.to(device)
            ages = ages.to(device).float

        age_pred, gender_pred = model(images)
        all_age_preds.extend(age_pred.cpu().tolist())
        all_age_targets.extend(ages.cpu().tolist())

        predicted_gender = torch.argmax(gender_pred, dim=1)
        all_gender_preds.extend(gender_pred.cpu().tolist())
        all_gender_targets.extend(gender_pred.cpu().tolist())

        age_error = age_mae(all_age_targets, all_age_preds)
        gender_acc = gender_accuracy(all_gender_targets, all_gender_preds)

if __name__ == "__main__":
    evaluate("stage1_model.pth")
