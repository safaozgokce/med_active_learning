import os
import torch
import numpy as np
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image


class UnlabeledDataset(Dataset):
    def __init__(self, image_paths, transform):
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        try:
            img = Image.open(self.image_paths[idx]).convert('RGB')
        except:
            img = Image.new('RGB', (224, 224), (0, 0, 0))
        return self.transform(img), self.image_paths[idx]


def select_uncertain_samples(model, unlabeled_dir, transform, strategy='entropy',
                              n_samples=20, device=torch.device('cpu')):
    extensions = ('.png', '.jpg', '.jpeg', '.bmp')
    image_paths = []
    if os.path.exists(unlabeled_dir):
        for f in sorted(os.listdir(unlabeled_dir)):
            if f.lower().endswith(extensions):
                image_paths.append(os.path.join(unlabeled_dir, f))

    if not image_paths:
        return []

    if strategy == 'random':
        indices = np.random.choice(len(image_paths), min(n_samples, len(image_paths)), replace=False)
        return [(image_paths[i], 0.0) for i in indices]

    dataset = UnlabeledDataset(image_paths, transform)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)

    model.eval()
    all_scores = []
    all_paths = []

    with torch.inference_mode():
        for images, paths in dataloader:
            images = images.to(device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)

            if strategy == 'entropy':
                scores = -torch.sum(probs * torch.log(probs + 1e-10), dim=1)
            elif strategy == 'least_confidence':
                scores = 1 - torch.max(probs, dim=1)[0]
            else:
                sorted_probs, _ = torch.sort(probs, descending=True, dim=1)
                scores = 1 - (sorted_probs[:, 0] - sorted_probs[:, 1])

            all_scores.extend(scores.cpu().numpy().tolist())
            all_paths.extend(paths)

    scored = list(zip(all_paths, all_scores))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:min(n_samples, len(scored))]
