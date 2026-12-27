# ChurnCek: Prediksi Churn Pelanggan

Web dashboard untuk memperkirakan risiko pelanggan telekomunikasi berhenti
berlangganan, beserta simulasi langkah retensi yang paling menurunkan risikonya.

![Tampilan ChurnCek](image.png)

**Demo:** https://raasrtaa.github.io/ChurnCek/

## Dataset
[Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn),
7.043 pelanggan, 26,5% churn.

## Model
Random Forest (80 pohon, max_depth 7, min_samples_leaf 5) dengan
class_weight balanced, split 80:20 stratified. Parameter dipilih dengan
GridSearchCV (5-fold, skor F1) pada data training.

| Accuracy | Precision | Recall | F1-score |
|---|---|---|---|
| 75,7% | 52,8% | 79,1% | 63,3% |

Model dengan recall tinggi dipilih karena pelanggan churn yang terlewat
lebih merugikan daripada pelanggan setia yang salah ditandai.

## Catatan
- Dataset memakai tagihan dalam USD. Input Rupiah di web dikonversi dengan
  kurs tetap Rp18.400 per USD.
- Tagihan di luar rentang data latih (sekitar Rp331 ribu sampai Rp2,19 juta)
  menghasilkan prediksi yang kurang akurat.

## Menjalankan
    pip install -r requirements.txt
    python train.py
Lalu buka `index.html` di browser.

## Teknologi
Python, pandas, scikit-learn, HTML, CSS, JavaScript

## Dibuat oleh
Rahma Sarita Nasution