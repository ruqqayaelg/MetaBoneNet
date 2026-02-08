from torchvision import transforms



def demographics_transform():
    return transforms.Compose([
        transforms.Resize((224,224)),
        transforms.Lambda(lambda img: img.convert("RGB")),

        transforms.ToTensor()
    ])

def tumor_presence_transform():
    return transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor()
    ])

def Localization_transform():
    return transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor()
    ])

def tumor_type_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

print("LOADED preprocessing.transforms")
