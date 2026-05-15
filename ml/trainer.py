import os, json, torch
from torch import nn
from pathlib import Path
from datetime import datetime
from . import data_setup, engine, model_builder, active_learning

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_disease_config(disease_path):
    config_file = Path(disease_path) / 'config.json'
    if not config_file.exists(): return {}
    with open(config_file, 'r', encoding='utf-8') as f: return json.load(f)


def save_disease_config(disease_path, config):
    config_file = Path(disease_path) / 'config.json'
    with open(config_file, 'w', encoding='utf-8') as f: json.dump(config, f, indent=2, ensure_ascii=False)


def create_disease_structure(disease_path, name, classes, in_channels=1, image_size=224, al_strategy='entropy', query_size=20):
    disease_path = Path(disease_path)
    for split in ['train', 'val', 'test']:
        for cls in classes:
            (disease_path / split / cls).mkdir(parents=True, exist_ok=True)
    (disease_path / 'unlabeled').mkdir(parents=True, exist_ok=True)
    (disease_path / 'model').mkdir(parents=True, exist_ok=True)
    (disease_path / 'patients' / 'images').mkdir(parents=True, exist_ok=True)
    save_disease_config(disease_path, {
        'name': name, 'classes': classes, 'in_channels': in_channels, 'image_size': image_size,
        'created_at': datetime.now().isoformat(), 'metrics': {},
        'active_learning': {'strategy': al_strategy, 'query_size': query_size, 'current_round': 0},
        'training_status': 'idle', 'training_history': [], 'patients': [],
    })


def train_disease_model(disease_path, epochs=15, lr=0.0005, train_type='belirsiz'):
    disease_path = Path(disease_path)
    config = get_disease_config(disease_path)
    in_channels = config.get('in_channels', 1)
    image_size = config.get('image_size', 224)
    num_classes = len(config['classes'])

    train_transform, eval_transform = data_setup.get_transforms(image_size=image_size, in_channels=in_channels)

    train_dataloader, val_dataloader, test_dataloader, class_names = data_setup.create_dataloaders(
        train_dir=str(disease_path / 'train'), val_dir=str(disease_path / 'val'),
        test_dir=str(disease_path / 'test'), train_transform=train_transform, eval_transform=eval_transform)

    model = model_builder.PneumoniaCNN(in_channels=in_channels, num_classes=num_classes, dropout_rate=0.5).to(device)

    model_path = disease_path / 'model' / 'best_model.pth'
    if model_path.exists():
        try:
            model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        except: pass

    import numpy as np
    class_counts = []
    for cls in sorted(os.listdir(str(disease_path / 'train'))):
        cls_path = disease_path / 'train' / cls
        if cls_path.is_dir():
            count = len([f for f in cls_path.iterdir() if f.suffix.lower() in ('.png', '.jpg', '.jpeg', '.bmp')])
            class_counts.append(count)

    class_weight_tensor = None
    if class_counts and min(class_counts) > 0:
        total = sum(class_counts)
        weights = [total / (len(class_counts) * c) for c in class_counts]
        class_weight_tensor = torch.FloatTensor(weights).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    loss_fn = nn.CrossEntropyLoss(weight=class_weight_tensor)

    results = engine.train(model, train_dataloader, val_dataloader, optimizer, loss_fn, epochs, device, scheduler)

    torch.save(model.state_dict(), model_path)

    metrics = {}
    if val_dataloader:
        val_metrics = engine.evaluate(model, val_dataloader, class_names, device)
        metrics.update({'val_acc': val_metrics['accuracy'], 'val_precision': val_metrics['macro_precision'],
                        'val_recall': val_metrics['macro_recall'], 'val_f1': val_metrics['macro_f1'],
                        'confusion_matrix': val_metrics['confusion_matrix']})
    if test_dataloader:
        test_metrics = engine.evaluate(model, test_dataloader, class_names, device)
        metrics.update({'test_acc': test_metrics['accuracy'], 'test_precision': test_metrics['macro_precision'],
                        'test_recall': test_metrics['macro_recall'], 'test_f1': test_metrics['macro_f1']})

    metrics['train_acc'] = results['train_acc'][-1] if results['train_acc'] else 0
    metrics['train_loss'] = results['train_loss'][-1] if results['train_loss'] else 0
    metrics['val_loss'] = results['val_loss'][-1] if results['val_loss'] else 0

    version = len(config.get('training_history', [])) + 1
    config['metrics'] = metrics
    config['training_history'].append({
        'timestamp': datetime.now().isoformat(), 'epochs': epochs, 'lr': lr,
        'version': version, 'train_type': train_type,
        'train_loss_history': results['train_loss'], 'train_acc_history': results['train_acc'],
        'val_loss_history': results['val_loss'], 'val_acc_history': results['val_acc'],
        'al_round': config.get('active_learning', {}).get('current_round', 0),
    })
    save_disease_config(disease_path, config)
    return results


def get_uncertain_samples(disease_path, n_samples=20, strategy='entropy'):
    disease_path = Path(disease_path)
    config = get_disease_config(disease_path)
    model_path = disease_path / 'model' / 'best_model.pth'
    if not model_path.exists():
        raise FileNotFoundError("Model bulunamadi.")

    in_channels = config.get('in_channels', 1)
    image_size = config.get('image_size', 224)
    num_classes = len(config['classes'])

    _, eval_transform = data_setup.get_transforms(image_size=image_size, in_channels=in_channels)

    model = model_builder.PneumoniaCNN(in_channels=in_channels, num_classes=num_classes).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))

    return active_learning.select_uncertain_samples(
        model=model, unlabeled_dir=str(disease_path / 'unlabeled'),
        transform=eval_transform, strategy=strategy, n_samples=n_samples, device=device)


def predict_image(disease_path, image_path):
    from PIL import Image
    disease_path = Path(disease_path)
    config = get_disease_config(disease_path)
    in_channels = config.get('in_channels', 1)
    image_size = config.get('image_size', 224)
    num_classes = len(config['classes'])
    classes = config['classes']

    _, eval_transform = data_setup.get_transforms(image_size=image_size, in_channels=in_channels)

    model = model_builder.PneumoniaCNN(in_channels=in_channels, num_classes=num_classes).to(device)
    model.load_state_dict(torch.load(disease_path / 'model' / 'best_model.pth', map_location=device, weights_only=True))
    model.eval()

    img = Image.open(image_path).convert('RGB')
    img_tensor = eval_transform(img).unsqueeze(0).to(device)

    with torch.inference_mode():
        logits = model(img_tensor)
        probs = torch.softmax(logits, dim=1)[0]

    pred_idx = probs.argmax().item()
    return {
        'prediction': classes[pred_idx],
        'confidence': round(probs[pred_idx].item() * 100, 2),
        'all_probs': {cls: round(probs[i].item() * 100, 2) for i, cls in enumerate(classes)}
    }
