import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from models.stage1_demographics.model import Stage1DemographicsModel

from src.utils.dataset import DemographicsDataset
from src.preprocessing.transforms import demographics_transform

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = DemographicsDataset(transform=demographics_transform())
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)
    model = Stage1DemographicsModel().to(device)
    age_criterion = nn.MSELoss()
    gender_criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    
    model.train()

    for epoch in range(10):
        total_loss = 0.0 #Accumulates loss for monitoring progress.
        for images, ages, genders in dataloader:
            images = images.to(device)
            ages = ages.to(device).float()
            genders = genders.to(device)
            optimizer.zero_grad()
            age_pred, gender_pred = model(images)
            age_loss = age_criterion(age_pred, ages)
            gender_loss= gender_criterion(gender_pred,genders)
            
            loss= gender_loss + age_loss
            
            loss.backward()
           
            optimizer.step()
            
            total_loss+= loss.item()

        print(f"Epoch {epoch+1}, Loss: {total_loss / len(dataloader)}")
if __name__ == "__main__":
    model =train()
    torch.save(model.state_dict(), "stage1_model.pth")




