# MindMate AI — BERTurk Tabanlı Sokratik BDT Düşünce Günlüğü

Afyon Kocatepe Üniversitesi Bilgisayar Mühendisliği lisans projesi kapsamında geliştirilen, **tamamen yerel (local-first)** çalışan Türkçe Bilişsel Davranışçı Terapi (BDT / CBT) düşünce günlüğü ve çok görevli (multi-task) derin öğrenme uygulamasıdır.

## Özellikler
- **Çok Görevli BERTurk Mimarisi:** `dbmdz/bert-base-turkish-cased` kodlayıcısı üzerine kurulu çift başlı sınıflandırıcı:
  - **Duygu Başlığı (4 sınıf):** Kaygı / Telaş & Endişe, Üzüntü / Kırgınlık, Öfke / Hayal Kırıklığı, Nötr / Umutlu
  - **Bilişsel Çarpıtma Başlığı (5 sınıf):** Felaketleştirme, Zihin Okuma & Kişiselleştirme, Aşırı Genelleme, Meli / Malı Katı Kuralları, Duygusal Çıkarsama
- **Dinamik 7 Adımlı Sokratik Diyalog:** Tespit edilen bilişsel çarpıtmaya göre özelleştirilmiş soru havuzu (`DISTORTION_QUESTIONS`) ve akıllı onay yakalama (`is_approval_reply`).
- **Duygu Regülasyonu Araçları:** Animasyonlu Sakinleşme Nefesi balonu, 5-4-3-2-1 Topraklama Tekniği ve 5 farklı Huzur & Doğa Sesi.
- **Yerel Kayıt & Görselleştirme:** SQLite veritabanı, CSV dışa aktarım ve Plotly destekli analiz grafikleri.

## Doğrulama Sonuçları (`best_val`, 18 Örnek / 6 Epoch)
| Görev | Sınıf Sayısı | Doğruluk (Accuracy) | Macro F1 |
| :--- | :---: | :---: | :---: |
| **Duygu Sınıflandırması** | 4 | **%83.3** | **0.818** |
| **Bilişsel Çarpıtma** | 5 | **%33.3** | — |

## Kurulum ve Çalıştırma
```bash
pip install streamlit torch transformers plotly pandas scikit-learn
streamlit run app.py
