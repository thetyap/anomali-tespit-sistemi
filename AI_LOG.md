# Yapay Zekâ Kullanım Kaydı

## Yapay zekânın ürettikleri
Claude (Anthropic) veri üretimi, eğitim, tahmin ve test kodlarını, README'yi ve bu kaydın ilk halini üretti; kodları kendi ortamında çalıştırdı.

## Tasarım kararları ve dikkat edilen riskler (yapay zekâ)
- Arşiv kayıtlarındaki ilgisiz görevler talimat olarak uygulanmadı, yalnızca veri olarak saklandı.
- Notlar etiketten bağımsız atandı (sızıntı önlemi).
- Sensörler bağımsız rastgele yerine korelasyonlu üretildi.
- Süre ölçümünde ilk çalıştırma yükünü azaltmak için ısınma koşusu eklendi.
- TensorFlow oneDNN uyarıları görüldü; küçük sayısal farklara yol açabilir.

## Doğrulama yöntemleri
- Parametre sayısı elle hesaplandı ve `count_params` ile kontrol edildi (6217).
- Yeniden yüklenen modelin çıktıları karşılaştırıldı (en büyük fark 0.0).
- `test_system.py`: 9/9 geçti.

## Öğrencinin düzenlemeleri (kendiniz doldurun)
- Kendi bilgisayarımda çalıştırma sonucu:
- Kodda yaptığım değişiklikler:
- Karşılaştığım sorunlar ve çözümleri:
