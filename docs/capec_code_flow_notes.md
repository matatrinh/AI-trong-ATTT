# Note luong code CAPEC

Muc dich cua nhanh CNN la phan loai multi-label 14 nhan CAPEC tu mot HTTP
request. Luong chay:

    CSV SR-BH/CAPEC
      -> HTTP request text
      -> method + URL + payload/body
      -> token
      -> Bag-of-Words 0/1
      -> ma tran 2D
      -> CNN
      -> sigmoid + threshold
      -> 14 nhan CAPEC

## 1. Doc dataset

File: src/web_attack_cnn_demo/srbh_dataset.py

- download_srbh(raw_dir): tai file CSV goc tu Harvard Dataverse. Co resume
  neu tai dang do.
- LABEL_COLUMNS: danh sach 14 nhan dau ra. Vi tri cua nhan trong list chinh
  la vi tri cua no trong vector y.
- row_to_request(row): ghep cac cot trong mot dong CSV thanh HTTP request,
  gom request line, header va body.
- row_to_labels(row): chuyen 14 cot 0/1 cua CSV thanh vector label, vi du
  [1, 0, 0, ..., 0].
- load_srbh_requests(...): doc CSV, goi hai ham tren, roi shuffle. Bien
  limit=0 nghia la doc toan bo dataset.

Header van duoc ghep o row_to_request de request co dung dang HTTP. Chung se
bi bo o buoc preprocess mac dinh.

## 2. Preprocess va BoW

File: src/web_attack_cnn_demo/preprocess.py

- extract_url_and_payload(raw_request): bo phan lon header; giu method,
  URL/target va body payload. Day la doan bam gan voi input URL + payload cua
  bai bao goc.
- tokenize_request(raw_request): tach URL va payload thanh token. No tao
  token cho method, path, ten tham so, gia tri tham so, va cac keyword/ky tu
  dang nghi nhu union, select, ../, <, >.
- BowImageVectorizer.fit(train_req): dem token trong TAP TRAIN va lay
  vocab_size token pho bien nhat. Chi fit tren train de test set khong bi
  nhin truoc.
- BowImageVectorizer.transform_one(request): tao vector BoW nhi phan:
  token co mat = 1, khong co = 0. Sau do reshape vector thanh
  (1, height, width), trong do 1 la mot kenh anh xam.

CNN khong nhin truc tiep chuoi HTTP. No nhin ma tran 2D do BoW tao ra.

## 3. CNN

File: src/web_attack_cnn_demo/model.py

- HttpCnn.features: 3 khoi Conv2d -> ReLU -> MaxPool de trich dac trung tu
  ma tran BoW.
- HttpCnn.classifier: flatten feature map, dropout, roi fully-connected
  layers de tao output_dim logit.
- output_dim=len(LABEL_COLUMNS): dat 14 dau ra, moi dau ra ung voi mot nhan
  CAPEC.
- forward: tra ve logit, chua qua sigmoid. Day la cach dung dung voi
  BCEWithLogitsLoss.

## 4. Train va danh gia CNN

File: src/web_attack_cnn_demo/train_capec.py

- HttpRequestDataset.__getitem__: chi vectorize request khi DataLoader lay
  batch. Cach nay tranh giu ca ma tran BoW cua dataset trong RAM.
- train_test_split: chia 70% train, 30% test.
- vectorizer.fit(train_req): hoc vocabulary BoW tu train set.
- HttpCnn(..., output_dim=14): tao CNN multi-label.
- nn.BCEWithLogitsLoss(): loss cho multi-label. Moi nhan la mot cau hoi doc
  lap co/khong; khong dung CrossEntropyLoss vi mot request co the co nhieu
  nhan.
- Vong model.train(): forward -> loss -> backward() -> optimizer.step() de
  cap nhat trong so.
- Vong model.eval(): sigmoid(logit) thanh xac suat; xac suat >= threshold thi
  gan nhan 1.
- compute_multilabel_metrics: tinh micro-F1, macro-F1, Hamming loss va F1
  tung nhan.

## 5. Cho Transformer thi doi o dau?

File: src/web_attack_cnn_demo/train_capec_transformer.py

Dataset, label va y tu CAPEC van giu nguyen. Chi thay phan giua:

    CNN:         tokenize_request -> BowImageVectorizer -> HttpCnn
    Transformer: AutoTokenizer -> BERT/DistilBERT/SecBERT

- AutoTokenizer.from_pretrained(model_name): tokenizer cua checkpoint.
- AutoModelForSequenceClassification.from_pretrained(...): tai model
  pretrained va gan classifier 14 nhan moi.
- problem_type="multi_label_classification": yeu cau Hugging Face dung
  BCEWithLogitsLoss.

Vi tai trong so pretrained roi train tiep tren CAPEC, day la fine-tuning.
CNN BoW thi bat dau trong so ngau nhien, nen la train from scratch.
