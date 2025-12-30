# 🤖 Review Insight AI (리뷰 분석 시스템)

**Review Insight AI**는 딥러닝(Deep Learning) 기술을 활용하여 대량의 고객 리뷰를 분석하고, 핵심 인사이트(감성 및 키워드)를 추출해주는 웹 애플리케이션입니다.

![App Screenshot](https://via.placeholder.com/800x400?text=Review+Insight+AI+Dashboard)
*(추후 실행 화면 스크린샷을 여기에 추가하세요)*

## 🌟 주요 기능

1.  **감성 분석 (Sentiment Analysis)**
    *   긍정(Positive) / 부정(Negative) / 중립(Neutral) 3가지 척도로 자동 분류합니다.
    *   단일 모델이 아닌 **3중 앙상블(Ensemble) 모델**을 사용하여 정확도를 높였습니다.
2.  **키워드 추출 (Keyword Extraction)**
    *   단순 빈도수가 아닌, **KeyBERT** 알고리즘을 이용해 문맥상 중요한 핵심 연관어를 추출합니다.
3.  **데이터 시각화 (Visualization)**
    *   감성 분포 차트, 주요 키워드 Top 10 그래프 등을 직관적인 대시보드로 제공합니다.
4.  **파일 업로드 지원**
    *   Excel(`.xlsx`) 및 CSV 파일을 업로드하여 수천 건의 리뷰를 한 번에 분석할 수 있습니다.

---

## 🧠 사용된 AI 모델 (Model Architecture)

이 프로젝트는 Hugging Face의 최신 한국어 사전학습 모델들을 활용합니다.

| 분류 | 모델명 | 역할 |
| :--- | :--- | :--- |
| **감성 분석 1** | `WhitePeak/bert-base-cased-Korean-sentiment` | 기본적인 긍/부정 이진 분류 |
| **감성 분석 2** | `blockenters/finetuned-nsmc-sentiment` | 네이버 영화 리뷰 기반(구어체/신조어 강점) |
| **감성 분석 3** | `alsgyu/sentiment-analysis-fine-tuned-model` | 3-Class(긍/부/중) 정밀 분류 |
| **키워드 추출** | `BM-K/KoSimCSE-roberta` (Embedding) | 한국어 문장 유사도 기반 핵심어 추출 |

> **💡 작동 원리**: 3개의 감성 분석 모델이 투표(Voting)를 통해 과반수 의견을 최종 감성을 채택하는 **Ensemble** 방식을 사용합니다.

---

## 🚀 설치 및 실행 방법 (Installation)

### 1. 환경 설정 (Prerequisites)
Python 3.10 이상 사용을 권장합니다. (GPU 가속을 위해 필수)

```bash
# 저장소 복제 (Clone)
git clone https://github.com/your-username/Review_Analyzer.git
cd Review_Analyzer

# 가상환경 생성 (선택사항)
python -m venv venv
source venv/bin/activate  # Mac/Linux
venv\Scripts\activate     # Windows
```

### 2. 패키지 설치
```bash
pip install -r requirements.txt
```
> **참고**: GPU(NVIDIA)를 사용하려면 본인의 CUDA 버전에 맞는 [PyTorch](https://pytorch.org/)를 별도로 설치하는 것이 좋습니다.

### 3. 웹 앱 실행
```bash
streamlit run app.py
```
브라우저가 자동으로 열리며 `http://localhost:8501`에서 앱을 사용하실 수 있습니다.

---

## ⚡ 성능 참고 (Performance Note)

*   **GPU 권장**: 이 프로젝트는 무거운 BERT 모델을 다수 사용하므로, **NVIDIA GPU**가 있는 환경에서 실행 시 속도가 10~50배 빨라집니다.
*   **CPU 실행**: 일반 노트북(CPU)에서도 작동하지만, 데이터가 많을 경우 분석 시간이 소요될 수 있습니다.

## 📂 폴더 구조
```
Review_Analyzer/
├── input/              # 분석할 샘플 데이터 (리뷰데이터.xlsx)
├── logs/               # (생성됨) 로그 파일
├── output/             # (생성됨) 분석 결과 저장
├── app.py              # Streamlit 웹 앱 메인 코드
├── review_analyzer.py  # 핵심 분석 로직 (Class)
├── requirements.txt    # 의존성 패키지 목록
└── README.md           # 프로젝트 문서
```

---
*Developed by JAESEOK*
