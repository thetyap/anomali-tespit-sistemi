# Yapay Zekâ Kullanım ve Geliştirme Günlüğü (AI_LOG.md)

## 1. Kullanılan Araçlar ve Amaç
- Veri üretimi, Autoencoder kurulumu, MSE/MAE/Huber deneyleri, test betikleri ve dokümantasyon taslaklarında yapay zekâ destekli araçlar kullanıldı.

## 2. Öğrencinin Düzenlemeleri ve Doğrulama
- Arşiv `tar -xf` ile çıkarıldı, `pip install -r requirements.txt` kuruldu.
- `python train.py` ile `(150, 6)` doğrulama, `(450, 6)` test (`150` anomali) ve `6.217` parametre doğrulandı; doğrulama ortak MSE hatasına göre **Model A (MSE)** seçildi.
- `python test_system.py` sonucunda **9/9 test geçti**, `M01` ve `M02` aynı hatayı (`0.002219`) verdi.

## 3. Karşılaşılan Sorunlar ve Çözümler
- CMD'de PowerShell komutları çalışmadı; `git` kimliği ayarlandı ve `main` dalına pushlandı.
- `LF will be replaced by CRLF` uyarılarının Windows kaynaklı zararsız uyarılar olduğu doğrulandı.
- Akademik denetim sonrası `README.md` (Soru 4: `1.980` iterasyon, sınır ve şema notları) ve `AI_LOG.md` güncellendi.
