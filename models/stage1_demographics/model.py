import torch.nn as nn
from torchvision.models import resnet18


class StageDemographics(nn.Module):
    def __init__(self):
        super().__init__() # initialized parent module
        backbone = resnet18(pretrained=True)
        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-1])
        #Removes ResNet’s final classification layer and keeps everything else
        feature_dim = backbone.fc.in_features
        self.age_head = nn.Linear(feature_dim, 1) # nn.Linear is used when you want one final decision layer
        self.gender_head = nn.Linear(feature_dim, 2) # gender has 2 classes thats why 2 is used here

    def forward(self, x):
        features = features.extractor(x)
        features = features.view(features.size(0), -1) 
        #the -1 means it will let python figure out this number which
        # would turn this into 512, (batch_size, 512)
        age_pred = self.age_head(features).squeeze(1) # squeeze(1) removes useless brackets.
        gender_pred = self.gender_head(features) # higher number in score takes the win since there are 2 numbers for each image

        return age_pred, gender_pred

        

        