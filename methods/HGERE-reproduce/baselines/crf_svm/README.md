# CRF + SVM Traditional Machine Learning Baseline for SciERC

Hệ thống **CRF + Linear SVM** độc lập (không sử dụng neural encoders, BERT/SciBERT hay embeddings tiền huấn luyện) cho bài toán trích xuất thực thể và quan hệ (**Joint Entity and Relation Extraction**) trên bộ dữ liệu **SciERC**, tuân thủ tuyệt đối định dạng split và quy ước đánh giá của **HGERE**.

---

## 1. Cấu trúc thư mục

```text
baselines/crf_svm/
├── __init__.py
├── config.py             # Đường dẫn tương đối, danh sách nhãn SciERC, cấu hình CRF/SVM & seeds
├── data_loader.py        # Đọc SciERC JSONL (bỏ qua predicted_ner), chuyển đổi offset doc <-> sent
├── preprocessing.py      # Chuẩn hóa PTB token, NLTK POS + WordNet lemmatizer + shallow phrase tags, BIO codec
├── ner_features.py       # Đặc trưng token, cửa sổ ngữ cảnh ±2, hình thái học & ngôn ngữ cho CRF
├── crf_model.py          # Huấn luyện/suy luận Linear-Chain CRF (python-crfsuite, L-BFGS)
├── relation_features.py  # Sinh cặp ứng viên phân biệt (13 lớp hướng) & trích xuất đặc trưng quan hệ
├── svm_model.py          # DictVectorizer + TF-IDF (between & sentence) + LinearSVC
├── evaluate.py           # Hàm đánh giá chuẩn 100% HGERE (Ent, Rel, Rel+, per-class, distance & error analysis)
├── train.py              # Pipeline 1 seed: CRF + 5-fold OOF CRF -> SVM (Gold Entity & Predicted Entity)
├── run_experiments.py    # CLI chạy đa seed, Mean ± Std, lưu CSV/JSON/model/predictions
└── README.md             # Tài liệu kỹ thuật & phân tích thực nghiệm
```

---

## 2. Cài đặt môi trường

Yêu cầu Python 3.10+ (đã kiểm chứng trên Python 3.11.9, CPU):

```bash
pip install scikit-learn python-crfsuite nltk scipy joblib numpy
python -c "import nltk; nltk.download('averaged_perceptron_tagger_eng'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

---

## 3. Lệnh chạy thực nghiệm

Chạy đầy đủ 5 random seeds (`13, 21, 42, 87, 100`) từ thư mục gốc `HGERE` hoặc từ `baselines/crf_svm/`:

```bash
python baselines/crf_svm/run_experiments.py --dataset scierc --seeds 13 21 42 87 100
```

Hoặc tinh chỉnh `LinearSVC` trên tập Dev trước khi chạy 5 seeds:

```bash
python baselines/crf_svm/run_experiments.py --dataset scierc --seeds 13 21 42 87 100 --tune_dev
```

Chạy kiểm tra nhanh 1 seed (`sanity_check`, gồm kiểm tra khớp evaluator với HGERE):

```bash
python baselines/crf_svm/run_experiments.py --dataset scierc --sanity_check --output_dir baselines/crf_svm/outputs_sanity
```

---

## 4. Kiến trúc, Đặc trưng & Chống rò rỉ dữ liệu

### 4.1. Giai đoạn 1 — Linear-Chain CRF (`python-crfsuite`)
- **Lược đồ nhãn:** BIO chuẩn (`O`, `B-<TYPE>`, `I-<TYPE>`, 13 nhãn cho 6 loại thực thể SciERC: `Method`, `OtherScientificTerm`, `Task`, `Generic`, `Material`, `Metric`). Thực thể lồng nhau trên tập Train (`61/5.598` spans, ~`1.1%`) được giữ span ngoài/dài nhất khi mã hóa BIO; khi đánh giá Dev/Test vẫn chấm trên **toàn bộ** tập gold (`811` Dev / `1.685` Test).
- **Tối ưu hóa:** `L-BFGS`, `c1 = 0.1`, `c2 = 0.1`, `max_iterations = 100`, `all_possible_transitions = True`.
- **Nhóm đặc trưng (`ner_features.py`):**
  1. **Token-level:** từ gốc, chữ thường, tiền tố/hậu tố độ dài `1..4`, viết hoa toàn bộ (`is_upper`), viết hoa đầu (`is_title`), chứa số, dấu gạch nối `-`, dấu `/`, ký tự đặc biệt, viết tắt (`is_acronym`), hậu tố khoa học (`-tion`, `-ic`, `-net`, `-based`, ...), `word_shape` / `short_shape`, nhóm độ dài từ, vị trí tương đối trong câu, nhãn `BOS`/`EOS`.
  2. **Contextual (`±2`):** cửa sổ 2 token hai phía (`-2, -1, +1, +2`) gồm chữ thường, lemma, POS, `pos[:2]`, `phrase`, `short_shape`, capitalization, dấu gạch nối; cùng bigram từ/POS (`[-1,0]`, `[0,+1]`, `[-2,-1]`, `[+1,+2]`) và trigram POS (`[-1,0,+1]`).
  3. **Linguistic:** POS tag (Penn Treebank qua NLTK `averaged_perceptron_tagger_eng`), lemma (WordNet), và shallow phrase tags (`NP/VP/PP/CONJ`). *(Ghi chú: spaCy không dùng được trên môi trường cục bộ do `thinc` tự import `torch` gây lỗi `WinError 126` với `caffe2_nvrtc.dll`.)*

### 4.2. Giai đoạn 2 — Multiclass `LinearSVC` (`svm_model.py`)
- **Biểu diễn 13 lớp & hướng quan hệ:** Duyệt mọi cặp phân biệt `(e1, e2)` theo thứ tự xuất hiện (`e1 < e2`) trong cùng câu → phân loại vào 13 lớp: `NONE`, `CONJUNCTION`, `COMPARE`, 5 lớp chiều xuôi (`e1 → e2`), và 5 lớp chiều ngược (`<REL>_REV`, giải mã thành `e2 → e1`). Mỗi cặp chỉ cho tối đa 1 dự đoán nên **không trùng lặp** và **không mâu thuẫn hai chiều**.
- **Nhóm đặc trưng (`relation_features.py`):**
  1. **Lexical:** từ đầu/cuối, surface form, syntactic head word (ước lượng qua ranh giới giới từ trong cụm danh từ khoa học) & head lemma của `e1`/`e2`, chuỗi từ giữa 2 thực thể (`between_exact`, unigram, bigram), từ khóa quan hệ (`of`, `for`, `in`, `using`, `and`, `than`, `outperform`, ...), ngữ cảnh `±2` quanh hai đầu mút.
  2. **Entity:** loại thực thể `t1`, `t2`, cặp `(t1, t2)`, độ dài span, khoảng cách token (`0, 1-2, 3-5, 6-10, 11-15, 16+`), cờ liền kề/chồng lấn, số thực thể chen giữa, tổng số thực thể trong câu, vị trí tương đối trong câu.
  3. **Syntactic (POS & shallow phrase):** POS của head word, tổ hợp `(pos1, pos2)`, chuỗi POS giữa `e1` và `e2` (`type1 -> POS_seq -> type2`), động từ & giới từ chen giữa, dấu phẩy / liên từ (`and`, `or`), cờ cùng nằm trong một cụm `NP`.
  4. **Contextual TF-IDF:** Hai bộ `TfidfVectorizer(ngram_range=(1,2), min_df=2)` tách riêng cho đoạn văn bản giữa `e1–e2` và toàn câu có gắn thẻ loại thực thể (`__E1_<TYPE>__`, `__E2_<TYPE>__`), ghép qua `scipy.sparse.hstack` với `DictVectorizer`.
- **Siêu tham số SVM (chọn thuần trên Dev):** `C = 0.05`, `class_weight = "balanced"`, `max_iter = 5000`. Hệ số phạt `C = 0.05` + `balanced` kiểm soát overfitting trên tập đặc trưng thưa chiều cao và giúp mô hình học tốt các lớp quan hệ ít mẫu.

### 4.3. Ngăn chặn rò rỉ dữ liệu (Data Leakage Prevention)
1. **Không sử dụng `predicted_ner` sẵn có của HGERE** trong quá trình đọc dữ liệu (`data_loader.py`).
2. **Hai thiết lập tách biệt rõ ràng:**
   - **Gold Entity Setting:** Train và eval SVM trên thực thể gold.
   - **Predicted Entity Setting (End-to-End):** Dùng **5-fold Document-Level Out-of-Fold (OOF) CRF** trên 350 tài liệu Train để tạo thực thể dự đoán ngoài fold cho toàn bộ 1.861 câu Train → huấn luyện SVM trên phân bố lỗi thật của CRF, sau đó mới đánh giá trên thực thể CRF dự đoán ở Dev/Test.
3. Toàn bộ `DictVectorizer` và `TfidfVectorizer` chỉ `fit` trên tập Train.

---

## 5. Kết quả thực nghiệm 5 seeds (`13, 21, 42, 87, 100`) trên SciERC Test

*(Evaluator đã được kiểm chứng khớp **100.00%** với `run_hgnn.py` trên output `seed_42` của HGERE: `Ent=73.67 | Rel=54.88 | Rel+=42.94`.)*

| Thiết lập | Metric | Precision (%) | Recall (%) | **F1 (%)** |
| :--- | :---: | :---: | :---: | :---: |
| **Stage 1: CRF NER** *(Test, 1.685 gold)* | `Ent` | `56.91 ± 0.00` | `48.37 ± 0.00` | **`52.29 ± 0.00`** |
| **Stage 2A: SVM RE — Gold Entity Setting** | `Rel` (= `Rel+`) | `59.12 ± 0.00` | `59.24 ± 0.00` | **`59.18 ± 0.00`** |
| **Stage 2B: CRF + SVM — Predicted Entity (End-to-End)** | `Rel` | `39.69 ± 1.68` | `14.25 ± 0.63` | **`20.97 ± 0.89`** |
| **Stage 2B: CRF + SVM — Predicted Entity (End-to-End)** | **`Rel+`** | `25.33 ± 1.29` | `9.10 ± 0.47` | **`13.39 ± 0.67`** |

- **Thời gian trung bình / seed (CPU):**
  - Huấn luyện End-to-End: **`221.27 ± 27.98s`** (`~3.7 phút`, gồm CRF `43.29s` + 5-fold OOF `174.55s` + SVM `3.43s`).
  - Suy luận toàn bộ tập Test (`551` câu): **`1.15 ± 0.11s`** (`CRF 0.66s` + `SVM 0.49s`).

---

## 6. Đối chiếu tổng quan với HGERE

| Phương pháp | Phần cứng | Thời gian Train / seed | Thời gian Inf Test | **Ent F1** | **Rel F1** | **Rel+ F1** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CRF + SVM (Gold Entities)** | CPU | `49.2s` *(CRF+SVM)* | `<1.2s` | *(Oracle 100)* | `59.18 ± 0.00` | `59.18 ± 0.00` |
| **CRF + SVM (Predicted Entities)** | CPU | **`3.7 phút`** | **`1.15s`** | `52.29 ± 0.00` | `20.97 ± 0.89` | **`13.39 ± 0.67`** |
| **HGERE (Full Pipeline Reproduction)** | RTX PRO 6000 | `~56.4 phút` | `~49s` | `73.59 ± 0.21` | `54.15 ± 0.82` | `41.03 ± 1.02` |
| **HGERE (Phase-2 Only Reproduction)** | RTX PRO 6000 | `51.4 phút` | `~46s` | `73.45 ± 0.65` | `53.94 ± 1.14` | `41.70 ± 0.98` |
| **HGERE⋆ (Paper Table 1)** | GPU | — | — | `74.9` | `55.7` | `43.6` |
