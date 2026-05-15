import os, json, shutil, threading, uuid
from datetime import datetime
from pathlib import Path
from django.shortcuts import render, redirect
from django.contrib.auth.decorators import login_required
from django.http import JsonResponse
from django.conf import settings
from django.contrib import messages
import sys
sys.path.insert(0, str(settings.BASE_DIR))
from ml.trainer import (
    train_disease_model, get_uncertain_samples, get_disease_config,
    save_disease_config, create_disease_structure, predict_image,
)

# ===================== PATIENT HELPERS =====================

def read_patient_json(disease_path):
    filepath = Path(disease_path) / 'patients' / 'patients.json'
    if not filepath.exists(): return []
    with open(filepath, 'r', encoding='utf-8') as f: return json.load(f)

def write_patient_json(disease_path, data):
    filepath = Path(disease_path) / 'patients' / 'patients.json'
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f: json.dump(data, f, indent=2, ensure_ascii=False)

def pending_patient_count(disease_path):
    patients = read_patient_json(disease_path)
    return len([p for p in patients if p.get('label') and not p.get('trained')])

# ===================== MAIN VIEWS =====================

@login_required
def home_view(request):
    diseases = []
    if settings.DATASETS_DIR.exists():
        for folder in sorted(settings.DATASETS_DIR.iterdir()):
            config_path = folder / 'config.json'
            if folder.is_dir() and config_path.exists():
                with open(config_path) as f: config = json.load(f)
                labeled_count = 0
                train_dir = folder / 'train'
                if train_dir.exists():
                    for class_dir in train_dir.iterdir():
                        if class_dir.is_dir():
                            labeled_count += len([f for f in class_dir.iterdir() if f.suffix.lower() in ('.png','.jpg','.jpeg')])
                unlabeled_count = 0
                unlabeled_dir = folder / 'unlabeled'
                if unlabeled_dir.exists():
                    unlabeled_count = len([f for f in unlabeled_dir.iterdir() if f.suffix.lower() in ('.png','.jpg','.jpeg')])
                val_acc = config.get('metrics', {}).get('val_acc')
                diseases.append({
                    'slug': folder.name, 'name': config.get('name', folder.name),
                    'classes': config.get('classes', []), 'labeled_count': labeled_count,
                    'unlabeled_count': unlabeled_count,
                    'has_model': (folder / 'model' / 'best_model.pth').exists(),
                    'accuracy': round(val_acc * 100, 1) if val_acc else None,
                    'al_round': config.get('active_learning', {}).get('current_round', 0),
                })
    return render(request, 'home.html', {'diseases': diseases})

@login_required
def create_disease_view(request):
    if request.method == 'POST':
        name = request.POST.get('name', '').strip()
        class_list = [s.strip() for s in request.POST.get('classes', '').split(',') if s.strip()]
        in_channels = int(request.POST.get('in_channels', 1))
        image_size = int(request.POST.get('image_size', 224))
        al_strategy = request.POST.get('al_strategy', 'entropy')
        query_size = int(request.POST.get('query_size', 20))
        if not name or len(class_list) < 2:
            messages.error(request, 'Ad ve en az 2 sınıf gerekli.')
            return redirect('create_disease')
        slug = name.lower().replace(' ','_').replace('ı','i').replace('ö','o').replace('ü','u').replace('ş','s').replace('ç','c').replace('ğ','g')
        disease_path = settings.DATASETS_DIR / slug
        if disease_path.exists():
            messages.error(request, 'Bu alan zaten var.')
            return redirect('create_disease')
        create_disease_structure(disease_path, name, class_list, in_channels, image_size, al_strategy, query_size)
        messages.success(request, f'"{name}" oluşturuldu.')
        return redirect('disease_detail', slug=slug)
    return render(request, 'create_disease.html')

@login_required
def disease_detail_view(request, slug):
    disease_path = settings.DATASETS_DIR / slug
    if not disease_path.exists():
        return redirect('home')
    config = get_disease_config(disease_path)
    metrics = config.get('metrics', {})
    history = config.get('training_history', [])
    patients = read_patient_json(disease_path)
    pending_count = len([p for p in patients if p.get('label') and not p.get('trained')])

    stats = {'train': {}, 'val': {}, 'test': {}, 'unlabeled': 0}
    for split in ['train', 'val', 'test']:
        split_dir = disease_path / split
        if split_dir.exists():
            for class_dir in split_dir.iterdir():
                if class_dir.is_dir():
                    stats[split][class_dir.name] = len([f for f in class_dir.iterdir() if f.suffix.lower() in ('.png','.jpg','.jpeg','.bmp')])
    unlabeled_dir = disease_path / 'unlabeled'
    if unlabeled_dir.exists():
        stats['unlabeled'] = len([f for f in unlabeled_dir.iterdir() if f.suffix.lower() in ('.png','.jpg','.jpeg','.bmp')])

    classes = config.get('classes', [])
    cm_data = metrics.get('confusion_matrix', [])
    cm_rows = [{'label': classes[i] if i < len(classes) else str(i), 'values': row} for i, row in enumerate(cm_data)]

    display_metrics = {}
    if metrics:
        for key in ['val_acc','val_precision','val_recall','val_f1','test_acc','test_precision','test_recall','test_f1']:
            display_metrics[key] = round(metrics.get(key, 0) * 100, 2)

    return render(request, 'disease_detail.html', {
        'config': config, 'slug': slug, 'stats': stats, 'metrics': metrics,
        'history': history, 'cm_rows': cm_rows, 'patients': patients,
        'has_model': (disease_path / 'model' / 'best_model.pth').exists(),
        'status': config.get('training_status', 'idle'),
        'total_train': sum(stats['train'].values()),
        'total_val': sum(stats['val'].values()),
        'total_test': sum(stats['test'].values()),
        'display': display_metrics,
        'pending_count': pending_count,
    })

@login_required
def start_training_view(request, slug):
    disease_path = settings.DATASETS_DIR / slug
    config = get_disease_config(disease_path)
    if config.get('training_status') == 'training':
        return JsonResponse({'status': 'already_training'})
    config['training_status'] = 'training'
    save_disease_config(disease_path, config)

    def background_train():
        try:
            epochs = int(request.POST.get('epochs', 15))
            lr = float(request.POST.get('lr', 0.0005))
            train_type = request.POST.get('train_type', 'belirsiz')
            train_disease_model(disease_path, epochs=epochs, lr=lr, train_type=train_type)
            updated = get_disease_config(disease_path)
            updated['training_status'] = 'completed'
            save_disease_config(disease_path, updated)
        except Exception as error:
            err_config = get_disease_config(disease_path)
            err_config['training_status'] = 'error'
            err_config['training_error'] = str(error)
            save_disease_config(disease_path, err_config)

    threading.Thread(target=background_train).start()
    return JsonResponse({'status': 'training_started'})

@login_required
def training_status_view(request, slug):
    config = get_disease_config(settings.DATASETS_DIR / slug)
    return JsonResponse({'status': config.get('training_status', 'idle'), 'error': config.get('training_error', '')})

@login_required
def labeling_view(request, slug):
    disease_path = settings.DATASETS_DIR / slug
    config = get_disease_config(disease_path)
    classes = config.get('classes', [])
    if not (disease_path / 'model' / 'best_model.pth').exists():
        messages.warning(request, 'Önce modeli eğitin.')
        return redirect('disease_detail', slug=slug)
    query_size = config.get('active_learning', {}).get('query_size', settings.AL_SORGU_SAYISI)
    strategy = config.get('active_learning', {}).get('strategy', 'entropy')
    try:
        uncertain_samples = get_uncertain_samples(disease_path, n_samples=query_size, strategy=strategy)
    except Exception as error:
        messages.error(request, f'Hata: {error}')
        return redirect('disease_detail', slug=slug)
    if not uncertain_samples:
        messages.info(request, 'Etiketsiz veri kalmadı!')
        return redirect('disease_detail', slug=slug)
    samples = []
    for image_path, score in uncertain_samples:
        relative_path = os.path.relpath(image_path, settings.DATASETS_DIR)
        samples.append({'filename': os.path.basename(image_path), 'url': f'/media/{relative_path}', 'score': f'{score:.4f}'})
    unlabeled_dir = disease_path / 'unlabeled'
    remaining = len([f for f in unlabeled_dir.iterdir() if f.suffix.lower() in ('.png','.jpg','.jpeg')]) if unlabeled_dir.exists() else 0
    return render(request, 'labeling.html', {
        'slug': slug, 'config': config, 'samples': samples, 'classes': classes,
        'remaining': remaining, 'al_round': config.get('active_learning', {}).get('current_round', 0) + 1})

@login_required
def save_labels_view(request, slug):
    if request.method != 'POST': return JsonResponse({'error': 'POST required'}, status=405)
    disease_path = settings.DATASETS_DIR / slug
    config = get_disease_config(disease_path)
    classes = config.get('classes', [])
    body = json.loads(request.body)
    labels = body.get('labels', {})
    moved_count = 0
    for filename, label in labels.items():
        if label not in classes: continue
        source = disease_path / 'unlabeled' / filename
        target_dir = disease_path / 'train' / label
        target_dir.mkdir(parents=True, exist_ok=True)
        if source.exists():
            try:
                shutil.copy2(str(source), str(target_dir / filename))
                os.remove(str(source))
                moved_count += 1
            except: pass
    al_info = config.get('active_learning', {})
    al_info['current_round'] = al_info.get('current_round', 0) + 1
    config['active_learning'] = al_info
    save_disease_config(disease_path, config)
    return JsonResponse({'status': 'success', 'moved_count': moved_count, 'message': f'{moved_count} örnek taşındı.'})

@login_required
def upload_data_view(request, slug):
    disease_path = settings.DATASETS_DIR / slug
    if request.method != 'POST': return JsonResponse({'error': 'POST required'}, status=405)
    target = request.POST.get('target', 'unlabeled')
    class_name = request.POST.get('class_name', '')
    target_dir = disease_path / 'unlabeled' if target == 'unlabeled' else disease_path / target / class_name
    target_dir.mkdir(parents=True, exist_ok=True)
    saved_count = 0
    for file in request.FILES.getlist('images'):
        if file.name.lower().endswith(('.png','.jpg','.jpeg','.bmp')):
            with open(target_dir / file.name, 'wb+') as f:
                for chunk in file.chunks(): f.write(chunk)
            saved_count += 1
    return JsonResponse({'status': 'success', 'message': f'{saved_count} dosya yüklendi.'})

@login_required
def delete_disease_view(request, slug):
    disease_path = settings.DATASETS_DIR / slug
    if request.method == 'POST' and disease_path.exists():
        shutil.rmtree(disease_path)
        messages.success(request, 'Alan silindi.')
    return redirect('home')

# ===================== PATIENT TEST PANEL =====================

@login_required
def patient_predict_view(request, slug):
    if request.method != 'POST': return JsonResponse({'error': 'POST required'}, status=405)
    disease_path = settings.DATASETS_DIR / slug
    if not (disease_path / 'model' / 'best_model.pth').exists():
        return JsonResponse({'error': 'Model bulunamadı'}, status=400)

    uploaded_file = request.FILES.get('image')
    if not uploaded_file: return JsonResponse({'error': 'Görsel gerekli'}, status=400)

    custom_name = request.POST.get('filename', '').strip()
    patient_id = str(uuid.uuid4())[:8]
    extension = os.path.splitext(uploaded_file.name)[1]
    file_name = f"{custom_name}{extension}" if custom_name else f"hasta_{patient_id}{extension}"

    image_dir = disease_path / 'patients' / 'images'
    image_dir.mkdir(parents=True, exist_ok=True)
    image_path = image_dir / file_name

    with open(image_path, 'wb+') as f:
        for chunk in uploaded_file.chunks(): f.write(chunk)

    try:
        result = predict_image(disease_path, image_path)
    except Exception as error:
        return JsonResponse({'error': str(error)}, status=500)

    relative_path = os.path.relpath(image_path, settings.DATASETS_DIR)
    return JsonResponse({
        'status': 'success', 'patient_id': patient_id, 'file_name': file_name,
        'prediction': result['prediction'], 'confidence': result['confidence'],
        'all_probs': result['all_probs'], 'image_url': f'/media/{relative_path}',
    })

@login_required
def patient_save_view(request, slug):
    if request.method != 'POST': return JsonResponse({'error': 'POST required'}, status=405)
    disease_path = settings.DATASETS_DIR / slug
    body = json.loads(request.body)

    patients = read_patient_json(disease_path)
    new_patient = {
        'id': body.get('patient_id', str(uuid.uuid4())[:8]),
        'filename': body.get('file_name'),
        'prediction': body.get('prediction'),
        'confidence': body.get('confidence'),
        'label': body.get('label'),
        'date': datetime.now().strftime('%Y-%m-%d %H:%M'),
        'trained': False,
    }
    patients.append(new_patient)
    write_patient_json(disease_path, patients)

    pending = len([p for p in patients if p.get('label') and not p.get('trained')])
    auto_train = False

    if pending >= 20:
        config = get_disease_config(disease_path)
        moved = 0
        for patient in patients:
            if patient.get('label') and not patient.get('trained'):
                source = disease_path / 'patients' / 'images' / patient['filename']
                target = disease_path / 'train' / patient['label']
                target.mkdir(parents=True, exist_ok=True)
                if source.exists():
                    try:
                        shutil.copy2(str(source), str(target / patient['filename']))
                        patient['trained'] = True
                        moved += 1
                    except: pass
        write_patient_json(disease_path, patients)

        if moved > 0 and config.get('training_status') != 'training':
            config['training_status'] = 'training'
            save_disease_config(disease_path, config)
            def auto_train_task():
                try:
                    train_disease_model(disease_path, epochs=10, lr=0.0005, train_type=f'hasta_verisi ({moved} veri)')
                    updated = get_disease_config(disease_path)
                    updated['training_status'] = 'completed'
                    save_disease_config(disease_path, updated)
                except Exception as e:
                    err = get_disease_config(disease_path)
                    err['training_status'] = 'error'
                    err['training_error'] = str(e)
                    save_disease_config(disease_path, err)
            threading.Thread(target=auto_train_task).start()
            auto_train = True

    return JsonResponse({
        'status': 'success', 'message': 'Hasta kaydedildi.',
        'pending_count': pending, 'auto_train': auto_train,
    })

@login_required
def patient_list_view(request, slug):
    disease_path = settings.DATASETS_DIR / slug
    patients = read_patient_json(disease_path)
    for patient in patients:
        patient['image_url'] = f'/media/{slug}/patients/images/{patient["filename"]}'
    return JsonResponse({'patients': patients})
