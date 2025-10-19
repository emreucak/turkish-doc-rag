# RAG Tabanlı Türkçe Soru-Cevap Sistemi

Bu proje, Retrieval-Augmented Generation (RAG) mimarisini kullanarak Türkçe dokümanlar üzerinde soru-cevap yapabilen bir yapay zeka sistemidir.

## Özellikler

- 🔍 PDF dokümanlarından otomatik bilgi çıkarımı
- 🧠 Türkçe dil modeli ile doğal dil anlama
- 📚 Vektör tabanlı semantik arama
- 🎯 Yüksek doğrulukta cevap üretimi
- 💡 Akıllı bağlam yönetimi
- 🌐 Kullanıcı dostu web arayüzü

## Teknolojiler

- **Dil Modeli**: Mistral-7B-Instruct
- **Embedding Modeli**: BERT (dbmdz/bert-base-turkish-cased)
- **Vektör Veritabanı**: FAISS
- **Web Arayüzü**: Gradio
- **Backend**: Python FastAPI

## Kurulum

1. Gereksinimleri yükleyin:
```bash
pip install -r requirements.txt
```

2. Modeli indirin:
- Mistral-7B-Instruct modelini [buradan](https://huggingface.co/TheBloke/Mistral-7B-Instruct-v0.1-GGUF) indirin
- İndirilen modeli `models/` klasörüne yerleştirin

3. Uygulamayı başlatın:
```bash
python webui.py
```

## Kullanım

1. Web arayüzünü açın: `http://localhost:7860`
2. PDF dokümanlarınızı yükleyin
3. Sorularınızı Türkçe olarak sorun
4. Sistem dokümanlarınızdaki bilgileri kullanarak cevap verecektir

## Mimari

1. **Doküman İşleme**:
   - PDF'lerden metin çıkarımı
   - Akıllı metin bölümleme
   - Vektör dönüşümü

2. **Bilgi Çıkarımı**:
   - Semantik arama
   - Bağlam optimizasyonu
   - MMR çeşitlendirme

3. **Cevap Üretimi**:
   - Dil modeli entegrasyonu
   - Bağlam-bilinçli yanıtlar
   - Doğruluk kontrolü

## Lisans

MIT License

## İletişim

Projeyle ilgili soru ve önerileriniz için Issues bölümünü kullanabilirsiniz.