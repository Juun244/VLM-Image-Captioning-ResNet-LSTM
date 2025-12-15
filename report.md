# VLM 프로젝트 최종 보고서

## 1. 회의록 (Meeting Minutes)
**날짜:** 2025년 12월 15일  
**주제:** VLM (Vision Language Model) 구현 및 결과 보고

**요약:**
- **목표:** 이미지 캡셔닝(Image Captioning)을 위한 VLM 모델 개발 및 성능 평가.
- **데이터셋:** 2.7만장 규모 (TRAIN: 24,000, VAL: 3,000).
- **핵심 요구사항:**
    - ResNet(Pretrained) 인코더 사용.
    - 자연어 처리를 위한 디코더 구현 (LSTM).
    - 이미지 정보와 텍스트 정보의 결합(Concatenation).
- **결과:** 모델 구현 및 학습 완료, 성능 지표 산출 완료.

---

## 2. 이론적 배경 (Theoretical Background)

### 2.1 Encoder-Decoder 아키텍처 (CNN-RNN)
이미지 캡셔닝 문제는 기계 번역(Machine Translation)과 유사하게 **입력 시퀀스(이미지 픽셀)를 출력 시퀀스(텍스트)로 변환**하는 과정으로 모델링됩니다.
- **인코더 (Encoder):** 입력 이미지를 고정된 길이의 특징 벡터(Context Vector)로 압축합니다. 이를 위해 **CNN(Convolutional Neural Network)**이 사용됩니다. 본 프로젝트에서는 **ResNet-50**을 사용하여 이미지의 공간적/의미적 특징을 추출했습니다.
- **디코더 (Decoder):** 인코더가 생성한 특징 벡터를 초기 상태로 받아, 단어들을 순차적으로 생성합니다. 시퀀스 데이터를 처리하기 위해 **RNN(Recurrent Neural Network)** 계열인 **LSTM(Long Short-Term Memory)**을 사용했습니다.

### 2.2 전이 학습 (Transfer Learning)
딥러닝 모델, 특히 CNN은 학습에 방대한 데이터가 필요합니다. 본 프로젝트는 24,000장의 비교적 소규모 데이터셋을 사용하므로, **ImageNet** 데이터셋(1,000만 장 이상)으로 사전 학습된(Pregrained) ResNet-50 가중치를 활용했습니다.
- **이점:** 저수준 특징(Edge, Texture)부터 고수준 특징(Object Parts)까지 이미 학습된 필터를 사용하여 학습 속도를 높이고 일반화 성능을 개선했습니다.
- **Fine-tuning:** 초기에는 ResNet 가중치를 고정(Freeze)하여 디코더 학습에 집중했고(Feature Extractor로 활용), 이후 전체 미세 조정을 고려할 수 있습니다.

### 2.3 정보 결합 (Feature Concatenation)
이미지 특징($I$)과 텍스트 정보($W_t$)를 결합하는 방식에는 두 가지 주류 이론이 있습니다:
1. **Initial State Injection:** $I$를 LSTM의 초기 Hidden state($h_0$)로만 주입.
2. **Input Concatenation:** $I$를 매 타임스텝마다 입력 단어 벡터와 결합(Concat).
본 프로젝트에서는 사용자 요구사항 및 정보 유실 방지를 위해, 이미지 특징을 시퀀스의 첫 번째 입력 토큰으로 취급하거나 입력과 결합하는 방식을 채택하여 **멀티모달 정보 융합**을 시도했습니다.

---

## 3. 구현 과정 및 시도 (Implementation Attempts & Challenges)

### 3.1 기술적 시도 및 최적화
프로젝트 진행 과정에서 발생한 문제들을 해결하기 위해 다음과 같은 시도를 했습니다.

**1) 하드웨어 가속 최적화 (CPU → GPU)**
- **초기 시도:** `cpu` 모드로 학습을 시작했으나, 에폭당 예상 시간이 과도하게 소요됨을 확인했습니다.
- **해결:** PyTorch의 CUDA 버전을 D 드라이브 가상환경에 재설치하여 GPU(RTX 3060 Ti) 가속을 활성화했습니다. 이를 통해 학습 속도를 획기적으로 개선했습니다.

**2) 데이터 로딩 파이프라인 최적화 (`num_workers`)**
- **시도:** 데이터 로딩 속도 향상을 위해 `num_workers`를 4로 설정했으나, Windows 환경에서의 멀티프로세싱 오버헤드 및 `KeyboardInterrupt` 등의 불안정성이 발생했습니다.
- **결과:** 안정성을 위해 `num_workers=0` (메인 프로세스에서 로드)과 최적화된 값(예: 4) 사이에서 실험을 진행하며 적절한 타협점을 찾았습니다.

**3) 추론 속도 개선 (Batch Inference)**
- **문제:** 초기 추론 코드는 검증 데이터 3,000장을 한 장씩 루프를 돌며 처리(Single Sample Inference)하는 방식이었으며, 약 20분 이상 소요되었습니다.
- **최적화:** `DataLoader`를 활용한 **배치 추론(Batch Inference)** 방식을 도입했습니다. `sample` 메서드를 수정하여 텐서 연산을 통해 64장의 이미지를 동시에 처리하도록 변경하였습니다.
- **결과:** 전체 추론 시간을 1~2분 내외로 단축했습니다.

### 3.2 모델 구현 (Technical Details)

**1) 이미지 인코더 (Image Encoder)**
- ResNet-50의 마지막 분류기(FC Layer)를 제거.
- 2048차원의 특징을 256차원(`embed_size`)으로 선형 변환(Linear) 및 배치 정규화(Batch Norm) 적용.

**2) 텍스트 디코더 (Text Decoder)**
- **Vocabulary 구축:** 학습 데이터에서 최소 5회 이상 등장한 단어만 포함하여 사전 크기를 최적화.
- **LSTM:** Dimension 256. DropOut 0.5 적용으로 과적합 방지 시도.
- **생성 전략:** Greedy Search (가장 확률이 높은 단어 선택).

---

## 4. 평가 결과 (Evaluation Results)

검증 데이터셋(VAL) 3,000장에 대한 자동 평가 지표 결과는 다음과 같습니다.

| 지표 (Metric) | 설명 | 점수 (Score) | 해설 |
|:---:|:---|:---:|:---|
| **BLEU-4** | n-gram 정밀도 (4단어 연속 일치) | **0.0353** | 문장의 유창성은 일부 확보했으나, 정확한 4-gram 매칭은 다소 낮음. |
| **METEOR** | 유의어 및 단어 형태 고려 | **0.1744** | BLEU보다 높은 점수로, 의미적 유사성은 어느 정도 포착하고 있음. |
| **CIDEr-D** | 캡션 데이터 특화 (TF-IDF 기반) | **0.1259** | 2 Epoch 학습의 초기 결과로, 추가 학습 시 상승 여력 큼. |

*위 지표는 2 Epoch 학습 후의 결과입니다.*

---

## 5. 참고 문헌 (References)
1. **Show and Tell: A Neural Image Caption Generator** - Oriol Vinyals et al., CVPR 2015. (VLM의 기초가 된 논문)
2. **Deep Residual Learning for Image Recognition** - Kaiming He et al., CVPR 2016. (ResNet 아키텍처)
3. **CIDEr: Consensus-based Image Description Evaluation** - Ramakrishna Vedantam et al., CVPR 2015. (평가 지표)

---

## 6. 소스코드 및 상세 구현 분석 (Detailed Source Code Analysis)

본 프로젝트의 코드는 크게 **데이터 처리, 모델 아키텍처, 학습, 추론** 4단계로 구성됩니다. 각 파일별 핵심 구현 로직은 다음과 같습니다.

### **1) `dataset.py` (데이터 전처리 및 로딩)**
캡션 생성 모델의 성능은 양질의 데이터 파이프라인에 달려있습니다.

- **`Vocabulary` 클래스 (단어 사전 구축)**
    - **역할:** 자연어를 모델이 이해할 수 있는 정수(Integer)로 변환(Encoding)하고, 반대로 모델의 출력을 자연어로 복원(Decoding)합니다.
    - **구현 상세:**
        - **`tokenizer_eng`:** NLTK의 `word_tokenize`를 사용하여 영문 문장을 단어 단위로 분절합니다.
        - **`build_vocabulary`:** `Counter`를 이용해 전체 데이터셋에서 단어 빈도를 계산하고, `freq_threshold=5` 즉, 5번 미만 등장한 희소 단어는 제외하여 학습 안정성을 높였습니다.
        - **Start/End Token:** 문장의 시작을 알리는 `<SOS>`와 끝을 알리는 `<EOS>`, 없는 단어를 위한 `<UNK>`, 배치를 맞추기 위한 `<PAD>` 특수 토큰을 정의했습니다.

- **`CaptionDataset` 및 `CollateFn` (배치 처리)**
    - **역할:** 이미지와 텍스트를 모델 입력 텐서로 변환합니다.
    - **구현 상세:**
        - **이미지 변환:** `torchvision.transforms`를 사용하여 이미지를 224x224로 리사이징하고 텐서로 변환 후 정규화합니다.
        - **`CollateFn`:** 가변 길이의 캡션들을 하나의 배치로 묶기 위해 `pad_sequence` 함수를 사용, 가장 긴 문장에 맞춰 나머지 문장의 뒤를 `<PAD>`(0)로 채우는 패딩 로직을 구현했습니다.

### **2) `model.py` (Encoder-Decoder 아키텍처)**
시각 정보와 언어 정보를 결합하는 핵심 신경망 모듈입니다.

- **`EncoderCNN` (시각 정보 추출기)**
    - **핵심 기술:** **전이 학습(Transfer Learning)**.
    - **구현 상세:**
        - `resnet50(pretrained=True)`를 로드하여 이미지 특징 추출기로 사용했습니다.
        - 마지막 1000개의 클래스를 분류하는 FC Layer를 제거하고, `nn.Linear`를 추가하여 ResNet의 2048차원 출력을 LSTM의 입력 차원인 `embed_size`(256)로 차원 축소(Projection)했습니다.
        - `requires_grad=False`로 설정하여 인코더 가중치를 학습 초기에 동결, 특징 추출 능력을 유지했습니다.

- **`DecoderRNN` (언어 생성기)**
    - **핵심 기술:** **LSTM (Long Short-Term Memory)**.
    - **구현 상세:**
        - **`nn.Embedding`:** 원-핫 인코딩 대신 밀집 벡터(Dense Vector)를 학습하여 단어 간의 의미적 유사성을 반영합니다.
        - **멀티모달 퓨전(Fusion):** 인코더에서 나온 이미지 특징 벡터(Feature Vector)를 시퀀스의 첫 번째 입력으로 `torch.cat`을 통해 삽입합니다. 즉, 모델은 [이미지] -> [SOS] -> [단어1] -> [단어2]... 순서로 문맥을 파악합니다.
        - **`sample` 메서드:** 학습 시에는 정답(Teacher Forcing)을 사용하지만, 추론 시에는 자신의 이전 출력을 다음 입력으로 사용하여 문장을 생성하는 오토리그레시브(Auto-regressive) 로직을 구현했습니다.

### **3) `train.py` (모델 학습)**
모델의 가중치를 최적화하는 파이프라인입니다.

- **손실 함수 (Loss Function):** `CrossEntropyLoss(ignore_index=0)`. 패딩 토큰(`<PAD>`)은 학습에 기여하지 않으므로 손실 계산에서 제외하여 불필요한 그레디언트 업데이트를 방지했습니다.
- **최적화 기법 (Optimizer):** `Adam` (Adaptive Moment Estimation). 모멘텀과 RMSProp의 장점을 결합하여 수렴 속도를 높였습니다. 학습률(Learning Rate)은 `3e-4`로 설정하여 안정적인 학습을 유도했습니다.
- **체크포인트 저장:** 매 에폭마다 모델의 `state_dict`와 `vocabulary`를 저장하여 중단된 시점부터 재개하거나 최적의 모델을 선택할 수 있도록 했습니다.

### **4) `inference.py` (추론 및 성능 최적화)**
실제 서비스 환경을 고려한 캡션 생성 모듈입니다.

- **배치 추론 (Batch Inference):**
    - 초기 단일 루프 방식은 3,000장 처리에 약 20분이 소요되는 병목이 있었습니다.
    - 이를 해결하기 위해 `DataLoader`를 추론 단계에도 도입하여 64장씩 묶어서 처리(Batch Processing)하도록 `sample` 로직을 벡터화(Vectorization)했습니다. 이 최적화로 추론 시간을 1~2분 대로 단축했습니다.
- **Greedy Decoding:** 빔 서치(Beam Search) 대비 계산 비용이 저렴한 그리디 서치를 사용하여 빠른 응답 속도를 확보했습니다.
