from torchvision import transforms



#1. set image size
IMAGE_SIZE = 224

#2. Set image transforms
def get_train_transforms():
    return transforms.Compose ([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RamdomRotation(degrees=10),
        transforms.ToTensor(),
        transforms.Normalize(
            mean= [0.485, 0.456, 0.406],
            std = [0.229, 0.224,0.225],
        )
    ])

#3. Evaluate transforms
def get_eval_transforms():
    return transforms.Compose ([
        transforms.Resize(IMAGE_SIZE, IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(
            mean = [0.485, 0.465, 0.406],
            std = [0.229, 0.224, 0.225]
        )        ])