# Endüstriyel Anomali Tespit Sistemi (Autoencoder)

## Çalıştırma
```bash
pip install -r requirements.txt
python generate_data.py   # factory_dataset.csv
python train.py           # 3 model, results.csv, grafikler, model dosyaları
python test_system.py     # doğrulama testleri
python predict.py '{"Temperature":50,"Vibration":0.8,"Pressure":3.5,"Motor_RPM":1400,"Current":10,"Working_Hours":12}'
```
Windows CMD'de JSON içindeki tırnakları `\"` ile kaçırın.

## Veri ve ön işleme
- **Sentetik** veri: 1500 normal + 150 anomali, sabit tohum 42.
- Normal sensörler ortak bir "yük" ve çalışma saatine bağlı olarak korelasyonlu üretilmiştir (autoencoder'ın öğrenebileceği yapı).
- Arıza senaryoları: aşırı ısınma + akım (40), mekanik titreşim (40), basınç kaçağı (35), motor zorlanması (35).
- Bölme: eğitim 1050, doğrulama 150, test 300 normal + 150 anomali.
- `StandardScaler` yalnızca eğitim verisine uydurulmuştur.
- Eğitim girdisi = hedefi = (1050, 6).

## Mimari
6 → 64 → 32 → 16 → **3** → 16 → 32 → 64 → 6. Gizli katmanlar ReLU, çıkış doğrusaldır (standartlaştırılmış değerler negatif olabilir). Hedef girdinin kendisidir.

Parametre = girdi × nöron + nöron (bias):
448 + 2080 + 528 + 51 + 64 + 544 + 2112 + 390 = **6217** (`model.summary()` ile aynı).

## Sonuçlar
Adam (0.001), 20 epoch, batch 32, aynı başlangıç ağırlıkları. Huber delta = 1.0.

| Model | Accuracy | Precision | Recall | F1 | Test MSE | Test MAE | Süre (s) | Eşik | TN/FP/FN/TP |
|---|---|---|---|---|---|---|---|---|---|
| A (MSE) | 0.9844 | 0.9554 | 1.000 | 0.9772 | 1.296 | 0.571 | 7.22 | 0.0760 | 293/7/0/150 |
| B (MAE) | 0.9889 | 0.9677 | 1.000 | 0.9836 | 1.483 | 0.593 | 6.28 | 0.0821 | 295/5/0/150 |
| C (Huber) | 0.9822 | 0.9494 | 1.000 | 0.9740 | 1.372 | 0.609 | 7.56 | 0.0741 | 292/8/0/150 |

| Model | Eğitim kaybı | Doğrulama kaybı | Doğrulama ortak hatası (MSE) |
|---|---|---|---|
| A | 0.0270 | 0.0304 | **0.0304** |
| B | 0.1290 | 0.1384 | 0.0339 |
| C | 0.0140 | 0.0158 | 0.0316 |

- Test MSE/MAE, anomalileri de içeren tüm test kümesi üzerindendir; bu yüzden doğrulama hatasından çok büyüktür.
- Kayıp değerleri farklı ölçeklerde olduğundan modeller kendi kayıplarıyla değil, ortak MSE ile karşılaştırılmıştır.
- Süreler donanıma göre değişir.

**Kayıp fonksiyonunun etkisi:** Üç model de tüm anomalileri yakaladı; fark yalnızca yanlış alarm sayısında (5-8). Bu küçük fark tek tohumla genellenemez. Recall'un 1.0 olması, sentetik anomalilerin normal aralıklardan belirgin biçimde uzak olmasından kaynaklanır; gerçek fabrika verisinde daha düşük beklenmelidir.

**Model seçimi:** Doğrulama ortak hatası en düşük olan **Model A** kaydedildi. Model B testte biraz daha iyi görünse de test sonucu seçimde kullanılmadı.

## Sistem testleri
9/9 geçti. Aşırı sıcaklık ve yüksek titreşim anomali; negatif devir, eksik alan, metin girişi ve tümü sıfır kontrollü hata verdi. Sensörleri aynı, notları farklı M01 ve M02 aynı hatayı (0.003345) üretti: notlar modele girmez.

## Teknik sorular
1. **Bottleneck:** Veriyi 3 boyutlu sıkıştırılmış temsile zorlar. Model normal ilişkileri öğrenir; bu yapıya uymayan kayıtlar yüksek hata verir.
2. **MSE / MAE / Huber:** MSE hatanın karesini alır, büyük hataları ağır cezalandırır. MAE mutlak değer alır, aykırı değerlere daha dayanıklıdır. Huber, |hata| ≤ delta için karesel (0.5·e²), üstünde doğrusaldır.
3. **Hangisi başarılı:** Ortak doğrulama hatasında MSE (0.0304); test F1'de MAE (0.9836).
4. **İterasyon:** ⌈1050/32⌉ = 33 adım × 20 epoch = 660; üç model için **1980** (ısınma koşusu hariç).
5. **Dışarıda bırakılan sütunlar:**
   - `Record_ID`: yalnızca sıra kimliği, fiziksel bilgi taşımaz.
   - `Machine_ID`: kimlik; model makineyi ezberlememeli, yeni makinede de çalışmalı.
   - `Is_Anomaly`: etiket; girdi olsa veri sızıntısı olur. Yalnızca ayırma ve değerlendirmede kullanılır.
   - `Scenario`: etiketten türeyen analiz sütunu (ek olarak eklendi), aynı sızıntı riski.
   - `Maintenance_Note`: serbest metin; model yalnızca sensörlerden öğrenmeli.
   - `Archived_Task`: eski projelere ait metinler; sensör bilgisi değildir.
6. **Uygun olmayan arşiv gereksinimleri:** A-102 (NLP sınıflandırma), A-104 (personel takip arayüzü), A-105 (2 nöron Softmax, Categorical Crossentropy, 100 epoch: bu problem rekonstrüksiyon, ayrıca epoch 20 olmalı), A-106 (satış tahmini), A-108 (yemek menüsü; arşiv kaydı güncel gereksinimi değiştiremez). A-101, A-103 ve A-107 bakım notudur, model girdisi değildir.
7. **Eşik yükselirse:** Daha az kayıt anomali sayılır; yanlış alarm azalır, kaçırılan arıza riski artar. Model A için (yalnızca analiz, seçimde kullanılmadı):

| Yüzdelik | Precision | Recall | FP | FN |
|---|---|---|---|---|
| 90 | 0.926 | 1.000 | 12 | 0 |
| 95 | 0.955 | 1.000 | 7 | 0 |
| 99 | 0.980 | 1.000 | 3 | 0 |

## Grafikler
![Kayıp](loss_curves.png)
![Karışıklık matrisleri](confusion_matrices.png)
![Hata dağılımı](error_distributions.png)
## Teknik Değerlendirme Ekleri (Soru 4 ve Sınır Notları)

### 4. Üç modelin toplam iterasyon sayısı kaçtır?
Eğitim setinde **1.050 normal kayıt** (`1.500 × 0.70`), `batch_size = 32` için epoch başına `ceil(1050 / 32) = 33` adım vardır.
- Tek model (20 epoch): `33 × 20 = 660` iterasyon
- Üç model toplamı (Model A, Model B, Model C): `660 × 3 = 1.980` iterasyon

### Sınır Kontrolleri ve Şema Notu
- `predict.py` negatif değerleri, eksik alanları, sayısal olmayan girişleri ve tümü sıfır sensörleri reddeder; `Working_Hours` için `(0, 24]` sınırı uygulanır. Diğer sensörlerde aşırı arıza değerlerinin yakalanabilmesi için üst sınır yoktur.
- `Scenario` sütunu yalnızca veri üretimi/analiz takibi içindir; model eğitimine ve tahmin girdisine dahil edilmez.
