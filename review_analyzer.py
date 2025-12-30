import torch
from transformers import pipeline
from keybert import KeyBERT
from sentence_transformers import SentenceTransformer
import pandas as pd
from tqdm import tqdm
from collections import Counter

class ReviewAnalyzer:
    def __init__(self):
        self.device = 0 if torch.cuda.is_available() else -1
        print(f"Using device: {'GPU' if self.device == 0 else 'CPU'}")
        
        # 1. 감성 분석 모델 (Ensemble)
        self.sentiment_models = [
            ("WhitePeak/bert-base-cased-Korean-sentiment", "binary"),
            ("blockenters/finetuned-nsmc-sentiment", "binary"),
            ("alsgyu/sentiment-analysis-fine-tuned-model", "multi")
        ]
        self.pipelines = {}
        
        # 2. 키워드 추출 모델 (KeyBERT)
        self.embedding_model_name = "BM-K/KoSimCSE-roberta"
        self.kw_model = None

    def load_models(self):
        """모델을 메모리에 로드합니다."""
        print("Loading Sentiment Models...")
        for name, type_ in self.sentiment_models:
            try:
                self.pipelines[name] = pipeline(
                    "text-classification", 
                    model=name, 
                    tokenizer=name, 
                    device=self.device,
                    truncation=True, 
                    max_length=512,
                    top_k=None # Return all scores
                )
            except Exception as e:
                print(f"Failed to load {name}: {e}")

        print("Loading Keyword Model...")
        try:
            embedder = SentenceTransformer(self.embedding_model_name)
            self.kw_model = KeyBERT(model=embedder)
        except Exception as e:
            print(f"Failed to load KeyBERT model: {e}")

    def analyze_sentiment(self, text):
        """단일 텍스트에 대한 앙상블 감성 분석"""
        if not text or not isinstance(text, str):
            return "중립"

        votes = []
        for name, p in self.pipelines.items():
            try:
                # 결과: [[{'label': 'LABEL_1', 'score': 0.9}, ...]]
                results = p(text)[0] 
                # 가장 높은 점수의 라벨 찾기
                top_res = max(results, key=lambda x: x['score'])
                label = top_res['label']
                
                # 모델별 라벨 매핑
                if "WhitePeak" in name or "blockenters" in name:
                    # LABEL_1: 긍정, LABEL_0: 부정
                    if label == 'LABEL_1':
                        votes.append("긍정")
                    else:
                        votes.append("부정")
                elif "alsgyu" in name:
                    # LABEL_0: 부정, LABEL_1: 중립, LABEL_2: 긍정
                    if label == 'LABEL_0':
                        votes.append("부정")
                    elif label == 'LABEL_1':
                        votes.append("중립")
                    else:
                        votes.append("긍정")
            except Exception:
                votes.append("중립")
        
        if not votes:
            return "중립"
            
        # 다수결
        count = Counter(votes)
        return count.most_common(1)[0][0]

    def extract_keywords(self, text, top_n=5):
        """단일 텍스트 키워드 추출"""
        if not self.kw_model or not text or not isinstance(text, str):
            return []
        
        try:
            # ngram_range=(1, 2)로 단어~2어절 구 추출
            keywords = self.kw_model.extract_keywords(
                text, 
                keyphrase_ngram_range=(1, 2), 
                stop_words=None, 
                top_n=top_n,
                use_mmr=True, # 다양성 보장
                diversity=0.3
            )
            return [k[0] for k in keywords]
        except Exception:
            return []

    def process_dataframe(self, df, text_column):
        """데이터프레임 전체 처리"""
        sentiments = []
        keywords_list = []
        
        total = len(df)
        for i, row in tqdm(df.iterrows(), total=total, desc="Analyzing"):
            text = str(row[text_column])
            
            # 감성
            sent = self.analyze_sentiment(text)
            sentiments.append(sent)
            
            # 키워드
            kws = self.extract_keywords(text)
            keywords_list.append(", ".join(kws))
            
        df['Sentiment'] = sentiments
        df['Keywords'] = keywords_list
        return df