# Web Attack Detection CNN Demo

Demo nay co 2 nhanh:

1. `CSIC 2010`: tai hien y tuong bai bao cu **"A novel architecture for web-based attack detection using convolutional neural network"**, phan loai nhi phan `normal/anomaly`.
2. `SR-BH 2020 CAPEC`: dataset moi hon, cong bo 2022, phan loai **multi-label** theo CAPEC attack patterns.

## CAPEC/SR-BH 2020

CAPEC cua MITRE la taxonomy/danh muc attack pattern. Dataset dung cho bai toan nay la **SR-BH 2020 multi-label dataset**, DOI `10.7910/DVN/OGOIXX`, gom cac request HTTP duoc gan nhieu nhan CAPEC:

- `000 - Normal`
- `272 - Protocol Manipulation`
- `242 - Code Injection`
- `88 - OS Command Injection`
- `126 - Path Traversal`
- `66 - SQL Injection`
- `16 - Dictionary-based Password Attack`
- `310 - Scanning for Vulnerable Software`
- `153 - Input Data Manipulation`
- `248 - Command Injection`
- `274 - HTTP Verb Tampering`
- `194 - Fake the Source of Data`
- `34 - HTTP Response Splitting`
- `33 - HTTP Request Smuggling`

## Cau truc

```text
.
├── data/
│   ├── raw/              # du lieu tai ve
│   └── processed/        # vectorizer da fit
├── models/               # model da train
├── reports/              # metric sau khi train
├── src/web_attack_cnn_demo/
│   ├── dataset.py        # tai va doc CSIC
│   ├── srbh_dataset.py   # tai va doc SR-BH 2020 CAPEC
│   ├── preprocess.py     # parser + BoW image vectorizer
│   ├── model.py          # CNN PyTorch
│   ├── train.py          # train/evaluate
│   ├── train_capec.py    # train multi-label CAPEC
│   └── predict.py        # du doan request moi
└── tests/
```

## Chay nhanh

Nen dung Python 3.11 hoac 3.12 neu may ban cai PyTorch kho voi Python 3.13.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

Tai dataset:

```bash
python -m web_attack_cnn_demo.dataset --download
```

Tai dataset CAPEC/SR-BH 2020, file khoang 436 MB:

```bash
python -m web_attack_cnn_demo.srbh_dataset --download
```

Neu mang cham hoac bi dung giua chung, chay lai dung lenh tren de tiep tuc tai.

Train CAPEC multi-label nhanh tren 20,000 dong:

```bash
python -m web_attack_cnn_demo.train_capec --limit 20000 --epochs 5
```

Train CAPEC nhieu hon:

```bash
python -m web_attack_cnn_demo.train_capec --limit 0 --epochs 10 --vocab-size 16384
```

Du doan CAPEC:

```bash
python -m web_attack_cnn_demo.predict_capec \
  --request "GET /wp-login.php?user=admin' OR '1'='1 HTTP/1.1"
```

## CSIC 2010 nhi phan

Train demo nhanh tren moi lop 5000 request:

```bash
python -m web_attack_cnn_demo.train --limit-per-class 5000 --epochs 5
```

Train day du hon:

```bash
python -m web_attack_cnn_demo.train --limit-per-class 0 --epochs 20 --vocab-size 8192
```

Du doan mot request:

```bash
python -m web_attack_cnn_demo.predict \
  --request "GET http://localhost:8080/tienda1/publico/anadir.jsp?id=1%20OR%201=1 HTTP/1.1"
```

Hoac du doan tu file request raw:

```bash
python -m web_attack_cnn_demo.predict --file sample_request.txt
```

## Ket qua mau da chay

Trong workspace nay da co model mau tai `models/http_cnn.pt`, train tren 3,000 normal + 3,000 anomaly, test split 30%, 10 epoch:

- Accuracy: 92.17%
- Precision: 94.59%
- Recall/TPR: 89.44%
- F1: 91.95%
- FPR: 5.11%
- Confusion matrix `[[854, 46], [95, 805]]`

Chi tiet nam trong `reports/metrics.json`.

## Noi dung co the dua vao bao cao

Bai bao dat accuracy tot nhat khoang **97.07%** va F1 khoang **97.51%** tren CSIC2010v2 voi 400 epoch. Demo nay khong co muc tieu copy y nguyen tung tham so cua bai bao, vi bai bao khong cong bo day du ma nguon va kien truc chi tiet. Mac dinh script dung Adam de hoi tu nhanh khi demo; co the them `--optimizer sgd --lr 0.03` neu muon gan voi bai bao hon. Pipeline chinh van giu:

1. Chon URL va payload vi day la noi hay bi thao tung trong SQL injection, XSS, CRLF injection, path traversal, parameter tampering.
2. Chuyen HTTP request thanh token BoW.
3. Reshape vector thanh ma tran 2D de CNN hoc mau xuat hien cua token.
4. Danh gia bang accuracy, precision, recall, F1, FPR, FNR va confusion matrix.

## Goi y de xuat cai tien

- Them dac trung header co chon loc: `User-Agent`, `Content-Length`, `Content-Type`.
- Dung character-level CNN hoac embedding thay cho BoW nhi phan de giu thu tu ky tu.
- Phan loai da lop: SQLi, XSS, CRLF, path traversal, normal.
- Ket hop rule-based WAF voi CNN: rule bat mau ro rang, CNN xu ly mau la/chua biet.

## Transformer baseline de so sanh

File `src/web_attack_cnn_demo/train_capec_transformer.py` la nhanh thu nghiem rieng, khong thay the BoW+CNN baseline. No cho phep dung BERT/DistilBERT/SecBERT style model cho CAPEC multi-label de so sanh voi `train_capec.py`.

Cai them dependency:

```bash
python -m pip install -r requirements-transformer.txt
```

Train DistilBERT nhe hon tren 20,000 dong:

```bash
python -m web_attack_cnn_demo.train_capec_transformer train \
  --limit 20000 \
  --epochs 3 \
  --model-name distilbert-base-uncased
```

Muon dung BERT/SecBERT thi doi `--model-name` thanh checkpoint Hugging Face phu hop, vi du `bert-base-uncased` hoac mot checkpoint SecBERT co san.

Predict va in them `zero_day_suspected`:

```bash
python -m web_attack_cnn_demo.train_capec_transformer predict \
  --request "GET /wp-login.php?user=admin'%20OR%20'1'='1 HTTP/1.1"
```

Neu muon dung header thay vi chi URL + payload, them flag:

```bash
--no-url-payload-only
```

Zero-day nen tach thanh buoc sau: co the dung output xac suat/embedding cua model Transformer nay de xay co che unknown/anomaly detection rieng.
