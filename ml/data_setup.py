import os
from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, WeightedRandomSampler

NUM_WORKERS = 0


def get_transforms(image_size=224, in_channels=1):
    if in_channels == 1:
        color_mode = transforms.Grayscale(num_output_channels=1)
    else:
        color_mode = transforms.Lambda(lambda x: x.convert('RGB'))

    train_transform = transforms.Compose([
        color_mode,
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * in_channels, [0.5] * in_channels),
    ])

    eval_transform = transforms.Compose([
        color_mode,
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * in_channels, [0.5] * in_channels),
    ])

    return train_transform, eval_transform


def create_dataloaders(train_dir, val_dir=None, test_dir=None,
                       train_transform=None, eval_transform=None,
                       batch_size=8, num_workers=NUM_WORKERS):

    train_dataset = datasets.ImageFolder(root=train_dir, transform=train_transform)
    class_names = train_dataset.classes

    targets = train_dataset.targets
    class_counts = [targets.count(i) for i in range(len(class_names))]
    class_weights = [1.0 / c for c in class_counts]
    sample_weights = [class_weights[t] for t in targets]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

    train_dataloader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers
    )

    val_dataloader = None
    if val_dir and Path(val_dir).exists():
        for d in os.listdir(val_dir):
            if Path(val_dir, d).is_dir() and list(Path(val_dir, d).iterdir()):
                val_dataset = datasets.ImageFolder(root=val_dir, transform=eval_transform)
                val_dataloader = DataLoader(dataset=val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
                break

    test_dataloader = None
    if test_dir and Path(test_dir).exists():
        for d in os.listdir(test_dir):
            if Path(test_dir, d).is_dir() and list(Path(test_dir, d).iterdir()):
                test_dataset = datasets.ImageFolder(root=test_dir, transform=eval_transform)
                test_dataloader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
                break

    return train_dataloader, val_dataloader, test_dataloader, class_names
