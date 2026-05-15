# Katkıda Bulunma Rehberi

Bu projeye katkıda bulunmak istediğiniz için teşekkürler! Aşağıdaki adımları takip ederek katkıda bulunabilirsiniz.

## Nasıl Katkıda Bulunabilirim?

### Hata Bildirimi

Bir hata bulduysanız, lütfen şunları içeren bir issue açın:

- Hatanın açıklaması
- Hatayı yeniden üretme adımları
- Beklenen davranış
- Gerçekleşen davranış
- Ekran görüntüleri (varsa)
- Sistem bilgisi (işletim sistemi, Python sürümü vb.)

### Özellik Önerisi

Yeni bir özellik önermek istiyorsanız:

1. Önce mevcut issue'ları kontrol edin
2. Yeni bir issue açıp önerinizi detaylı şekilde açıklayın
3. Neden bu özelliğin yararlı olacağını belirtin

### Kod Katkısı

1. **Fork** edin
2. Yeni bir branch oluşturun: `git checkout -b ozellik/yeni-ozellik`
3. Değişikliklerinizi commit edin: `git commit -m 'Yeni özellik: X eklendi'`
4. Branch'inizi push edin: `git push origin ozellik/yeni-ozellik`
5. **Pull Request** açın

## Kod Standartları

### Python

- **Değişken/Fonksiyon İsimleri:** İngilizce ve `snake_case` formatında
  - İyi: `train_model`, `patient_data`, `prediction_confidence`
  - Kötü: `egit_model`, `hasta_verisi`
- **Sınıf İsimleri:** İngilizce ve `PascalCase` formatında
  - İyi: `PneumoniaCNN`, `UnlabeledDataset`
- **Yorumlar:** Türkçe veya İngilizce olabilir, tutarlı olun
- **PEP 8** standartlarına uyun

### HTML/Template

- **Görünür Metinler:** Türkçe olmalı (kullanıcı arayüzü)
- **CSS sınıfları/ID'ler:** İngilizce
- **Bootstrap 5** sınıflarını tercih edin

### JavaScript

- **Değişken/Fonksiyon İsimleri:** İngilizce, `camelCase`
  - İyi: `startTraining()`, `predictPatient()`
- **Vanilla JS** kullanılıyor (jQuery yok)

## Geliştirme Ortamı Kurulumu

```bash
# Repoyu klonlayın
git clone https://github.com/safaozgokce/med_active_learning.git
cd med_active_learning

# Sanal ortam oluşturun
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate    # Windows

# Bağımlılıkları yükleyin
pip install -r requirements.txt

# Veritabanını hazırlayın
python manage.py migrate

# Test sunucusunu başlatın
python manage.py runserver
```

## Test Etme

Değişikliklerinizi göndermeden önce:

1. Mevcut özelliklerin bozulmadığını doğrulayın
2. Yeni özellikler için test senaryoları hazırlayın
3. Tüm Python dosyalarının syntax kontrolünden geçtiğini doğrulayın:
   ```bash
   python -m py_compile $(find . -name "*.py" -not -path "./venv/*")
   ```

## Commit Mesajları

Anlamlı commit mesajları yazın:

```
İYİ:
- "Hasta tahmin paneline çoklu görüntü desteği eklendi"
- "Aktif öğrenme entropi hesaplamasındaki hata düzeltildi"
- "README dosyası güncellendi"

KÖTÜ:
- "fix"
- "update"
- "wip"
```

## Pull Request Şablonu

```markdown
## Değişiklik Türü
- [ ] Hata düzeltmesi
- [ ] Yeni özellik
- [ ] Performans iyileştirmesi
- [ ] Dokümantasyon
- [ ] Diğer:

## Açıklama
Yapılan değişiklikleri açıklayın.

## Test Edildi mi?
- [ ] Evet, kendi sistemimde test ettim
- [ ] Hayır

## Ekran Görüntüleri (varsa)
```

## İletişim

Sorularınız için issue açabilir veya doğrudan iletişime geçebilirsiniz.

Teşekkürler!
