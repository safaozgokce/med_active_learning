# Aktif Öğrenme Tabanlı Medikal Görüntü Analiz Sistemi

Derin öğrenme ve aktif öğrenme yöntemleriyle medikal görüntülerden hastalık tespiti yapan, Django tabanlı web uygulaması. Doktorlar web arayüzü üzerinden model eğitebilir, belirsiz örnekleri etiketleyebilir ve gerçek hastalar üzerinde tahmin yapabilir.

---

## İçindekiler

- [Proje Hakkında](#proje-hakkında)
- [Özellikler](#özellikler)
- [Nasıl Çalışır?](#nasıl-çalışır)
- [Teknoloji Yığını](#teknoloji-yığını)
- [Kurulum](#kurulum)
- [Kullanım](#kullanım)
- [Proje Yapısı](#proje-yapısı)
- [Aktif Öğrenme Stratejileri](#aktif-öğrenme-stratejileri)
- [Model Mimarisi](#model-mimarisi)
- [Veri Akışı](#veri-akışı)

---

## Proje Hakkında

Bu sistem, medikal görüntü analizi alanında yaygın bir problemi çözmeyi amaçlar: **etiketli veri kıtlığı**. Geleneksel derin öğrenme için binlerce etiketli görüntü gerekirken, medikal alanda etiketleme uzman doktor zamanı gerektirir ve maliyetlidir.

**Aktif öğrenme** yaklaşımı bu sorunu şöyle çözer: model, kendisinin en çok zorlandığı (en belirsiz tahmin yaptığı) örnekleri seçer ve sadece bunları doktora etiketletir. Bu sayede çok daha az etiketli veri ile yüksek doğruluk oranlarına ulaşılabilir.

### Neden Aktif Öğrenme?

- **%70'e kadar az etiket ihtiyacı:** Rastgele etiketleme yerine bilgilendirici örnekler seçilir
- **Doktor zamanı verimli kullanılır:** Modelin zaten bildiği "kolay" örnekler doktora gösterilmez
- **Sürekli iyileşme:** Her yeni etiketle model daha iyi olur
- **Pratik kullanım:** Gerçek hastane verileri üzerinde sürekli güncellenebilen bir sistem

### Proje Geçmişi

- **Birinci Dönem:** Göğüs röntgenleri üzerinde zatürre tespiti için CNN modeli geliştirildi
- **İkinci Dönem (Bu Proje):** Aktif öğrenme algoritmaları eklendi ve sistem Django ile web uygulamasına dönüştürüldü

---

## Özellikler

### Doktor Yönetimi
- Doktor kayıt ve giriş sistemi
- Oturum yönetimi
- Yetkilendirme kontrolleri

### Hastalık Alanı Yönetimi
- **Dinamik yapı:** Birden fazla hastalık alanı oluşturulabilir
- Her alan kendi modelini, verilerini ve istatistiklerini tutar
- Sınıf sayısı, görüntü tipi (gri tonlama / RGB) ve aktif öğrenme stratejisi seçilebilir

### Model Eğitimi
- Web arayüzünden eğitim başlatma
- Arka planda asenkron eğitim (sayfa donmaz)
- Eğitim durumu canlı takibi
- Fine-tuning desteği (önceki modelden devam)
- Otomatik en iyi model takibi (best model tracking)

### Aktif Öğrenme
- 3 farklı belirsizlik stratejisi:
  - Shannon Entropi
  - En Düşük Güven (Least Confidence)
  - Marjin Örnekleme (Margin Sampling)
- Etiketsiz veri havuzundan akıllı seçim
- Görsel etiketleme arayüzü
- Otomatik veri taşıma (`unlabeled/` → `train/<sınıf>/`)

### Hasta Test Paneli
- Yeni hasta görüntüsü yükleme
- Anlık model tahmini + güven skoru
- Tüm sınıfların olasılık çubukları
- Doktor etiketi ile karşılaştırma
- Hasta geçmişi tablosu
- **Otomatik eğitim:** 20 hasta birikince model otomatik yeniden eğitilir

### Metrikler ve Görselleştirme
- Accuracy, Precision, Recall, F1 skorları
- Karmaşıklık matrisi (Confusion Matrix)
- Test seti sonuçları
- Eğitim geçmişi grafikleri (Chart.js)
- Model versiyon takibi

### Veri Yönetimi
- Web arayüzünden veri yükleme
- Eğitim/doğrulama/test set ayrımı
- Etiketsiz veri havuzu yönetimi
- Dosya tabanlı saklama (veritabanı bağımlılığı yok)

---

## Nasıl Çalışır?

Sistem üç ana akışla çalışır:

### 1. İlk Eğitim Akışı
```
Doktor verileri klasörlere yerleştirir
        ↓
"Eğitimi Başlat" butonuna basar
        ↓
CNN modeli eğitilir
        ↓
Metrikler ve karmaşıklık matrisi hesaplanır
        ↓
Model best_model.pth dosyasına kaydedilir
```

### 2. Aktif Öğrenme Akışı
```
Model unlabeled/ klasöründeki tüm görselleri değerlendirir
        ↓
Belirsizlik skorları hesaplanır (entropi vb.)
        ↓
En belirsiz N örnek doktora gösterilir
        ↓
Doktor her birine doğru etiketi atar
        ↓
Etiketlenen veriler train/ klasörüne taşınır
        ↓
Model fine-tuning ile yeniden eğitilir
        ↓
Döngü tekrarlanır
```

### 3. Hasta Verisi Akışı
```
Doktor hasta X-ray'i yükler
        ↓
Model tahmin yapar + güven skoru gösterir
        ↓
Doktor doğru etiketi seçer ve kaydeder
        ↓
20 hasta birikince otomatik eğitim tetiklenir
```

---

## Teknoloji Yığını

### Backend
- **Python 3.10+**
- **Django 4.2** — Web framework
- **PyTorch 2.0+** — Derin öğrenme kütüphanesi
- **Torchvision** — Görüntü işleme ve veri yükleyiciler
- **NumPy** — Bilimsel hesaplama
- **Pillow (PIL)** — Görüntü işleme

### Frontend
- **Bootstrap 5** — UI framework
- **Chart.js 4** — Veri görselleştirme
- **Vanilla JavaScript** — AJAX işlemleri

### Veri Saklama
- **SQLite** — Sadece kullanıcı kimlik bilgileri için
- **JSON dosyaları** — Hastalık ayarları, metrikler, hasta kayıtları
- **Dosya sistemi** — Görüntüler ve model ağırlıkları

---

## Kurulum

### Gereksinimler

- Python 3.10 veya üzeri
- pip
- (Opsiyonel) NVIDIA GPU + CUDA — eğitim çok daha hızlı olur

### Adım 1: Repoyu Klonlayın

```bash
git clone https://github.com/safaozgokce/med_active_learning.git
cd med_active_learning
```

### Adım 2: Sanal Ortam Oluşturun (Önerilir)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### Adım 3: Bağımlılıkları Yükleyin

```bash
pip install -r requirements.txt
```

**GPU kullanmak isteyenler için:** PyTorch'un CUDA versiyonunu kurun:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### Adım 4: Veritabanını Hazırlayın

```bash
python manage.py migrate
```

Bu komut sadece doktor kimlik bilgileri için gerekli olan SQLite tablolarını oluşturur. Hastalık verileri için ek bir kurulum gerekmez.

### Adım 5: Süper Kullanıcı (Yönetici Doktor) Oluşturun

```bash
python manage.py createsuperuser
```

Kullanıcı adı, e-posta ve şifre girin.

### Adım 6: Sunucuyu Başlatın

```bash
python manage.py runserver
```

Tarayıcınızda `http://127.0.0.1:8000` adresine gidin.

---

## Kullanım

### 1. Sisteme Giriş

`http://127.0.0.1:8000/accounts/login/` adresinden giriş yapın. Yeni kullanıcı oluşturmak için "Kayıt Ol" sayfasını kullanabilirsiniz.

### 2. Yeni Hastalık Alanı Oluşturma

Ana sayfada "**+ Yeni Alan**" butonuna tıklayın:
- **Hastalık Adı:** Örn. "Pnömoni Tespiti"
- **Sınıflar:** Virgülle ayırın → `NORMAL,OPACITY`
- **Kanal:** 1 (gri tonlama X-Ray için) veya 3 (renkli görüntüler için)
- **Görüntü Boyutu:** 224x224 önerilir
- **Aktif Öğrenme Stratejisi:** Entropi (önerilir), Düşük Güven veya Marjin
- **Tur Başı Örnek:** Her etiketleme turunda kaç örnek gösterileceği (varsayılan 20)

### 3. Verileri Yerleştirme

Oluşturulan `datasets/<alan_adı>/` klasörüne verilerinizi koyun:

```
datasets/zaturre/
├── train/
│   ├── NORMAL/      → 150 görüntü
│   └── OPACITY/     → 150 görüntü
├── val/
│   ├── NORMAL/      → 30 görüntü
│   └── OPACITY/     → 30 görüntü
├── test/
│   ├── NORMAL/      → 20 görüntü
│   └── OPACITY/     → 20 görüntü
└── unlabeled/       → Etiketsiz tüm görüntüler
```

Alternatif olarak, detay sayfasındaki "**Veri Yükle**" bölümünden web üzerinden de yükleyebilirsiniz.

### 4. İlk Modeli Eğitin

Hastalık detay sayfasında:
- **Epoch:** 15-20 (önerilen)
- **Learning Rate:** 0.0003-0.0005

"**Eğit**" butonuna tıklayın. Eğitim arka planda çalışır, sayfa otomatik güncellenir.

### 5. Aktif Öğrenme

Model eğitildikten sonra "**Etiketlemeye Başla**" butonuna tıklayın:
1. Sistem en belirsiz 20 görüntüyü seçer
2. Her görüntüye doğru sınıfı atayın
3. "**Kaydet ve Eğit**" → görüntüler taşınır + model yeniden eğitilir
4. Bu döngüyü `unlabeled/` boşalana kadar tekrarlayın

### 6. Hasta Tahmini

Detay sayfasındaki "**Hasta Test Paneli**":
1. Dosya adı girin (opsiyonel)
2. X-ray görselini seçin
3. "**Tahmin Et**" → model tahmini görüntülenir
4. Doktor olarak doğru etiketi seçin
5. "**Kaydet**" → hasta veritabanına eklenir
6. 20 hasta birikince model otomatik yeniden eğitilir

### 7. Metrikleri İzleme

Detay sayfasında:
- Anlık metrikler (accuracy, precision, recall, f1)
- Karmaşıklık matrisi
- Eğitim geçmişi tablosu (versiyon, tür, tarih)
- Tıklanabilir eğitim grafikleri

---

## Proje Yapısı

```
med_active_learning/
├── manage.py                 # Django giriş noktası
├── requirements.txt          # Python bağımlılıkları
├── README.md                 # Bu dosya
├── .gitignore               # Git'in görmezden geleceği dosyalar
│
├── config/                  # Django proje ayarları
│   ├── __init__.py
│   ├── settings.py          # Tüm ayarlar (dizinler, INSTALLED_APPS vb.)
│   ├── urls.py              # Ana URL yönlendirmesi
│   └── wsgi.py              # Web sunucusu köprüsü
│
├── accounts/                # Doktor giriş sistemi
│   ├── __init__.py
│   ├── forms.py             # Giriş/kayıt formları
│   ├── views.py             # Login/register/logout view'ları
│   └── urls.py              # /accounts/ altındaki URL'ler
│
├── dashboard/               # Ana uygulama mantığı
│   ├── __init__.py
│   ├── views.py             # Tüm sayfa fonksiyonları (en büyük dosya)
│   └── urls.py              # Dashboard URL'leri
│
├── ml/                      # Makine öğrenmesi modülleri
│   ├── __init__.py
│   ├── model_builder.py     # CNN mimarisi (ResNet + SE Attention)
│   ├── data_setup.py        # Veri yükleyiciler + Data Augmentation
│   ├── engine.py            # Eğitim ve değerlendirme döngüleri
│   ├── active_learning.py   # Belirsizlik stratejileri
│   └── trainer.py           # Tüm ML modüllerinin orkestratörü
│
├── templates/               # HTML şablonları
│   ├── base.html            # Ortak iskelet
│   ├── login.html           # Giriş sayfası
│   ├── register.html        # Kayıt sayfası
│   ├── home.html            # Ana sayfa (alan listesi)
│   ├── create_disease.html  # Yeni alan oluşturma
│   ├── disease_detail.html  # Detay sayfası (metrikler, hasta paneli)
│   └── labeling.html        # Aktif öğrenme etiketleme sayfası
│
├── static/                  # CSS, JS, görsel dosyalar
│   └── css/
│       └── style.css        # Özel stiller
│
└── datasets/                # Hastalık verileri (gitignore'da)
    └── <hastalik_adı>/
        ├── train/<sınıf>/
        ├── val/<sınıf>/
        ├── test/<sınıf>/
        ├── unlabeled/
        ├── patients/
        │   ├── images/     # Hasta görselleri
        │   └── patients.json  # Hasta kayıtları
        ├── model/
        │   └── best_model.pth  # Eğitilmiş model
        └── config.json     # Alan ayarları ve geçmiş
```

---

## Aktif Öğrenme Stratejileri

Sistem, belirsizlik tabanlı örnekleme için 3 farklı strateji destekler:

### 1. Shannon Entropi (Önerilen)

Tüm sınıf olasılıklarındaki belirsizliği ölçer.

**Formül:** `H(p) = -Σ p_i × log(p_i)`

- Model %50/%50 derse → entropi maksimum (0.693) → çok belirsiz
- Model %99/%1 derse → entropi minimum → çok emin

**Ne zaman kullanılır?** Çok sınıflı problemlerde en iyi.

### 2. En Düşük Güven (Least Confidence)

Modelin en emin olmadığı örnekleri seçer.

**Formül:** `skor = 1 - max(p)`

- Model %55 emin → skor 0.45
- Model %99 emin → skor 0.01

**Ne zaman kullanılır?** İkili sınıflandırma için iyi.

### 3. Marjin Örnekleme (Margin Sampling)

En yüksek iki olasılık arasındaki farkı ölçer.

**Formül:** `skor = 1 - (p₁ - p₂)`

- %99/%1 → büyük fark → düşük belirsizlik
- %51/%49 → küçük fark → yüksek belirsizlik

**Ne zaman kullanılır?** Karar sınırındaki örnekleri yakalar.

---

## Model Mimarisi

Sistem, modern derin öğrenme tekniklerini kullanan özel bir CNN modeli kullanır:

### Bileşenler

- **Stem Katmanı:** 7×7 büyük filtre ile geniş alan tarama
- **4 Residual Block:** Skip connection'lar ile derin gradyan akışı
- **Squeeze-and-Excitation (SE) Blok:** Kanal dikkat mekanizması
- **Adaptive Global Pooling:** Boyut bağımsız özellik çıkarımı
- **3 Katmanlı Sınıflandırıcı:** Dropout regularizasyonu ile

### Eğitim Teknikleri

- **WeightedRandomSampler:** Sınıf dengesizliğini batch seviyesinde çözer
- **Weighted CrossEntropy Loss:** Loss fonksiyonunda sınıf ağırlıkları
- **Data Augmentation:** Rotation, flip, color jitter, perspective
- **Adam Optimizer:** Adaptif öğrenme oranı
- **ReduceLROnPlateau:** Plato'da öğrenme oranı azaltma
- **Best Model Tracking:** En iyi epoch'taki ağırlıkları saklar
- **Fine-tuning:** Her turda önceki ağırlıklardan devam

### Önerilen Hiperparametreler

| Parametre | Değer | Açıklama |
|-----------|-------|----------|
| Epoch | 20 | Yeterli yakınsama için |
| Learning Rate | 0.0003 | Derin model için optimum |
| Batch Size | 8 | Az veriyle kararlı gradyan |
| Dropout | 0.5 | Overfitting önleme |
| Image Size | 224×224 | Standart boyut |

---

## Veri Akışı

### config.json Yapısı

Her hastalık alanı bir `config.json` dosyası içerir:

```json
{
  "name": "Pnömoni Tespiti",
  "classes": ["NORMAL", "OPACITY"],
  "in_channels": 1,
  "image_size": 224,
  "created_at": "2025-04-10T12:30:00",
  "metrics": {
    "val_acc": 0.9167,
    "val_precision": 0.9286,
    "val_recall": 0.9167,
    "val_f1": 0.9161,
    "confusion_matrix": [[25, 5], [0, 30]]
  },
  "active_learning": {
    "strategy": "entropy",
    "query_size": 20,
    "current_round": 3
  },
  "training_status": "completed",
  "training_history": [
    {
      "version": 1,
      "timestamp": "2025-04-10T12:35:00",
      "train_type": "belirsiz",
      "epochs": 15,
      "lr": 0.0005,
      "train_acc_history": [...],
      "val_acc_history": [...]
    }
  ],
  "patients": []
}
```

### patients.json Yapısı

```json
[
  {
    "id": "a3f8c1e2",
    "filename": "hasta_001.jpg",
    "prediction": "OPACITY",
    "confidence": 87.45,
    "label": "OPACITY",
    "date": "2025-04-10 14:23",
    "trained": false
  }
]
```

---

## Performans

Örnek bir eğitim sonucu (Chest X-Ray Pneumonia veri seti, 300 başlangıç verisi):

| Metrik | Değer |
|--------|-------|
| Validation Accuracy | %91.67 |
| Precision | %92.86 |
| Recall | %91.67 |
| F1 Score | %91.61 |
| Test Accuracy | %87.50 |

Aktif öğrenme döngüleri ile bu sonuçların **%95+** seviyelerine çıkması mümkündür.

---

## Önemli Notlar

### Hasta Verisi Gizliliği

Bu sistem yerel bilgisayarda çalışır ve hasta verilerini dış sunuculara göndermez. Ancak gerçek hasta verileri kullanırken:

- KVKK ve etik kurallarına uyun
- Hasta verilerini asla GitHub'a yüklemeyin
- `.gitignore` dosyası bu durumu engelleyecek şekilde ayarlanmıştır

### Sistem Gereksinimleri

- **CPU:** Çalışır ama yavaştır (300 görüntü ~5-10 dakika)
- **GPU:** NVIDIA GPU ile 10-100x hızlı (300 görüntü ~30 saniye)
- **RAM:** En az 4 GB (8 GB önerilir)
- **Disk:** Veri setine bağlı (1-10 GB)

---

## Lisans

Bu proje akademik amaçlı geliştirilmiştir (Bitirme Projesi). Eğitim ve araştırma amaçlı kullanıma açıktır.

---

## Geliştirici

Bu proje Konya Teknik Üniversitesi Bilgisayar Mühendisliği bitirme projesi olarak geliştirilmiştir.

---

## Bilinen Sınırlamalar

- Sadece ikili veya çoklu sınıflandırma (segmentasyon yok)
- Tek seferde tek görüntü tahmini
- Yerel kullanım için tasarlandı (production için ek güvenlik gerekli)
- Hasta verilerinin yedeklenmesi manuel yapılmalı

---

## Gelecek İyileştirmeler

- [ ] Transfer learning desteği (ResNet, EfficientNet)
- [ ] Çoklu sınıf desteği genişletme
- [ ] Görüntü segmentasyonu
- [ ] Hasta verilerinin Excel/PDF olarak dışa aktarımı
- [ ] Daha gelişmiş aktif öğrenme stratejileri (Query-by-Committee)
- [ ] Web API endpoint'leri
- [ ] Docker desteği
