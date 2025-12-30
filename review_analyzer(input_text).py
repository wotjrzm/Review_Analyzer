#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
통합 리뷰 감성분석 및 연관어 추출 시스템
- 단일 텍스트 입력(--text) 지원
- 콘솔 출력 형식:
  ['리뷰':'...', '감성분석':'...', '연관어top5':['...','...'], '연관어top10':['...','...']]

사용법:
  1) 배치: input/리뷰데이터.csv 또는 .xlsx 준비 후
     python review_analyzer_fixed.py
  2) 단일 텍스트:
     python review_analyzer_fixed.py --text "사장님 맛있어요"
"""

import os
import re
import math
import argparse
import numpy as np
import pandas as pd
import torch
from datetime import datetime
from typing import List, Dict, Any, Optional
from tqdm import tqdm

from transformers import pipeline
from keybert import KeyBERT
from sentence_transformers import SentenceTransformer

# Optional POS tagger
try:
    from kiwipiepy import Kiwi
    _KIWI = Kiwi()
except Exception:
    _KIWI = None
    print("Warning: kiwipiepy not available. POS filtering will be limited.")


class ReviewAnalyzer:
    def __init__(self):
        self.device = 0 if torch.cuda.is_available() else -1
        print(f"Using device: {'GPU' if self.device == 0 else 'CPU'}")

        self.sentiment_models = [
            ("WhitePeak/bert-base-cased-Korean-sentiment", "binary"),
            ("blockenters/finetuned-nsmc-sentiment", "binary"),
            ("alsgyu/sentiment-analysis-fine-tuned-model", "multi"),
            ("dlckdfuf141/korean-emotion-kluebert-v2", "emotion"),
        ]
        self.embedding_model_name = "BM-K/KoSimCSE-roberta"

        self.sentiment_pipelines: Dict[str, Any] = {}
        self.embedder = None
        self.keybert_model: Optional[KeyBERT] = None

        self._setup_korean_processing()

    def _setup_korean_processing(self):
        self.josa_endings = ["은","는","이","가","을","를","에","에게","에서","으로","로",
                             "와","과","도","만","까지","부터","조차","라도","마저","께","께서","밖에"]
        self.eomi_endings = ["요","다","네요","이네","이네요","라니","란다","랜니다","입니다",
                             "했습니다","했어요","해요","해서","하고","하였다","했다","면니다","끝습니다","되네요","되었어요",
                             "고","며","서","면서","거나","지만","이라서","이라면","인데","인데요",
                             "하기","하기에","하면","하려고","하려니","하려니라","하려면","하려는데"]
        self.endings = sorted(set(self.josa_endings + self.eomi_endings), key=len, reverse=True)
        self.verb_adj_stem_blacklist = {"하","해","했","되","된","될","좋","쉬","어","그랬","같","많","적","빠르","느리","높","낮"}
        self.stop_short = {"아","어","음","흥","헉","와","오","근데","그리고","또한"}
        self.hangul_token = re.compile(r"[가-힣A-Za-z0-9]+")
        self.punct_regex = re.compile(r"[^\w\s가-힣]+")
        self.space_regex = re.compile(r"\s+")

    def setup_sentiment_models(self):
        print("Setting up sentiment analysis models...")
        for model_name, _ in tqdm(self.sentiment_models, desc="Loading models"):
            try:
                self.sentiment_pipelines[model_name] = self._build_textclf(model_name)
                print(f"✓ Loaded: {model_name}")
            except Exception as e:
                print(f"✗ Failed to load {model_name}: {e}")

    def setup_keyword_models(self):
        print("Setting up keyword extraction models...")
        try:
            self.embedder = SentenceTransformer(self.embedding_model_name)
            self.keybert_model = KeyBERT(model=self.embedder)
            print(f"✓ Loaded keyword extraction model: {self.embedding_model_name}")
        except Exception as e:
            print(f"✗ Failed to load keyword model: {e}")
            raise e

    def _build_textclf(self, model_name: str):
        try:
            clf = pipeline(
                "text-classification",
                model=model_name,
                tokenizer=model_name,
                device=self.device,
                truncation=True,
                padding=True,
            )
        except Exception:
            clf = pipeline(
                "text-classification",
                model=model_name,
                tokenizer=model_name,
                device=self.device,
                truncation=True,
                padding=True,
                trust_remote_code=True,
            )
        return clf

    # ---------------- Sentiment ----------------
    def analyze_sentiment_single(self, text: str) -> str:
        votes = []
        for model_name, pipe in self.sentiment_pipelines.items():
            try:
                res = pipe(text, return_all_scores=True, truncation=True, padding=True, max_length=256)
                if "WhitePeak" in model_name or "blockenters" in model_name:
                    top = max(res[0], key=lambda x: x["score"])
                    if top["score"] < 0.75:
                        votes.append("중립")
                    else:
                        votes.append("부정" if top["label"] == "LABEL_0" else "긍정")
                elif "alsgyu" in model_name:
                    top = max(res[0], key=lambda x: x["score"])
                    votes.append({"LABEL_0":"부정","LABEL_1":"중립"}.get(top["label"], "긍정"))
                elif "dlckdfuf141" in model_name:
                    top = max(res[0], key=lambda x: x["score"])
                    emotion_to_sentiment = {0:"중립",1:"중립",2:"부정",3:"부정",4:"중립",5:"긍정",6:"부정"}
                    idx = int(top["label"]) if str(top["label"]).isdigit() else 0
                    votes.append(emotion_to_sentiment.get(idx, "중립"))
            except Exception as e:
                print(f"Error in model {model_name}: {e}")
                votes.append("중립")
        if not votes:
            return "중립"
        tally = {"긍정":0,"부정":0,"중립":0}
        for v in votes:
            if v in tally: tally[v] += 1
        return max(tally.items(), key=lambda x: x[1])[0]

    # ---------------- Keyword ----------------
    def _strip_suffix(self, token: str) -> str:
        prev = None
        while token and token != prev:
            prev = token
            for suf in self.endings:
                if token.endswith(suf) and len(token) > len(suf):
                    token = token[:-len(suf)]
                    break
        return token

    def _looks_like_verb_adj(self, token: str) -> bool:
        if token in self.verb_adj_stem_blacklist:
            return True
        if _KIWI is not None and len(token) >= 2:
            try:
                ana = _KIWI.analyze(token, top_n=1)
                if ana and ana[0][0]:
                    last_tag = ana[0][0][-1][1]
                    if last_tag.startswith("V") or last_tag in {"VX","XSA"}:
                        return True
                    if len(ana[0][0]) == 1 and ana[0][0][0][1].startswith("V"):
                        return True
            except Exception:
                pass
        if len(token) <= 2 and token not in {"맛","품","질","감","색","향","배","취","톡"}:
            if any(token.startswith(p) for p in ["하","되","가","오","보","같","좋","쉬"]):
                return True
        return False

    def clean_korean_token(self, token: str) -> str:
        token = token.strip()
        token = re.sub(r"[^\w가-힣]", "", token)
        if not token: return ""
        token = self._strip_suffix(token)
        if not token: return ""
        if self._looks_like_verb_adj(token): return ""
        if len(token) <= 1 or token in self.stop_short: return ""
        return token

    def tokenize_nounish(self, text: str) -> List[str]:
        raw = self.hangul_token.findall(text or "")
        out = []
        for t in raw:
            t2 = self.clean_korean_token(t)
            if t2: out.append(t2)
        return out

    def normalize_phrase_for_output(self, phrase: str) -> str:
        toks = self.tokenize_nounish(phrase)
        cleaned = []
        for t in toks:
            if not cleaned or cleaned[-1] != t:
                cleaned.append(t)
        return " ".join(cleaned)

    def select_keywords_nonoverlap(self, phrases: List[str], scores: List[float], k: int = 5) -> List[str]:
        candidates = []
        for p, s in zip(phrases, scores):
            np_ = self.normalize_phrase_for_output(p)
            toks = np_.split()
            if toks: candidates.append((np_, float(s), toks))
        if not candidates:
            return []
        docs = [" ".join(c[2]) for c in candidates]
        df_count, N = {}, len(docs)
        for d in docs:
            for tok in set(d.split()):
                df_count[tok] = df_count.get(tok, 0) + 1
        idf_map = {tok: math.log((N + 1) / (df + 1)) + 1.0 for tok, df in df_count.items()}
        idf_min = min(idf_map.values()) if idf_map else 0.0
        idf_max = max(idf_map.values()) if idf_map else 1.0

        def novelty_local(toks):
            if not toks or not idf_map: return 0.0
            vals = [idf_map.get(t, idf_min) for t in toks]
            raw = sum(vals)/len(vals)
            return 0.0 if idf_max == idf_min else (raw - idf_min)/(idf_max - idf_min)

        scored = []
        for p, s, toks in candidates:
            length_score = min(len(toks)/4.0, 1.0)
            nov = novelty_local(toks)
            combined = 0.70*s + 0.15*length_score + 0.15*nov
            scored.append((combined, p, s, toks))
        scored.sort(key=lambda x: (-x[0], -x[2], -len(x[3])))

        used, picked = set(), []
        for _, p, s, toks in scored:
            if any(t in used for t in toks): continue
            picked.append(p); used.update(toks)
            if len(picked) >= k: break
        return picked

    def select_unigram_nouns(self, phrases: List[str], scores: List[float], k: int = 5) -> List[str]:
        words = []
        for p, s in zip(phrases, scores):
            toks = self.tokenize_nounish(p)
            if len(toks) == 1:
                words.append((toks[0], float(s)))
        words.sort(key=lambda x: (-x[1], -len(x[0])) if not np.isnan(x[1]) else (0, -len(x[0])))
        seen, out = set(), []
        for w, sc in words:
            if w in seen: continue
            seen.add(w); out.append(w)
            if len(out) >= k: break
        return out

    def extract_keywords_single(self, text: str) -> Dict[str, str]:
        try:
            phrase_cands = self.keybert_model.extract_keywords(
                text, keyphrase_ngram_range=(1, 2), stop_words=None,
                use_maxsum=False, use_mmr=True, diversity=0.5, top_n=40
            )
            unigram_cands = self.keybert_model.extract_keywords(
                text, keyphrase_ngram_range=(1, 1), stop_words=None,
                use_maxsum=False, use_mmr=True, diversity=0.5, top_n=40
            )
            phrases = [p for p, s in phrase_cands]
            phrase_scores = [s for p, s in phrase_cands]
            unigrams = [p for p, s in unigram_cands]
            unigram_scores = [s for p, s in unigram_cands]

            _ = self.select_keywords_nonoverlap(phrases, phrase_scores, k=5)   # 동일 로직 유지(미사용)
            _ = self.select_keywords_nonoverlap(phrases, phrase_scores, k=10)

            top5_unigrams = self.select_unigram_nouns(unigrams, unigram_scores, k=5)
            top10_unigrams = self.select_unigram_nouns(unigrams, unigram_scores, k=10)

            return {
                "연관어Top5": ", ".join(top5_unigrams) if top5_unigrams else "",
                "연관어Top10": ", ".join(top10_unigrams) if top10_unigrams else "",
            }
        except Exception as e:
            print(f"Error extracting keywords: {e}")
            return {"연관어Top5": "", "연관어Top10": ""}

    # ---------------- Pipeline ----------------
    def analyze_texts(self, texts: List[str]) -> pd.DataFrame:
        texts = [str(t or "") for t in texts]
        sentiments = []
        for t in tqdm(texts, desc="Analyzing sentiment"):
            sentiments.append(self.analyze_sentiment_single(t))
        kw_rows = []
        for t in tqdm(texts, desc="Extracting keywords"):
            kw_rows.append(self.extract_keywords_single(t))
        df = pd.DataFrame({"리뷰": texts, "감성분석": sentiments})
        for i, kw in enumerate(kw_rows):
            df.loc[i, "연관어Top5"] = kw.get("연관어Top5", "")
            df.loc[i, "연관어Top10"] = kw.get("연관어Top10", "")
        return df

    @staticmethod
    def _split_kw_str(s: str) -> List[str]:
        """'맛, 사장님' -> ['맛', '사장님']"""
        if not s: return []
        return [t.strip() for t in str(s).split(",") if t.strip()]

    @staticmethod
    def _escape_single_quotes(s: str) -> str:
        return str(s).replace("'", "\\'").replace("\n", " ").strip()

    @classmethod
    def print_list_style(cls, df: pd.DataFrame):
        """
        요청 포맷으로 출력:
        ['리뷰':'...', '감성분석':'...', '연관어top5':['...','...'], '연관어top10':['...','...']]
        (주의: 정확히 대괄호 기반의 문자열 포맷 요구에 맞춤)
        """
        for _, r in df.iterrows():
            review = cls._escape_single_quotes(r.get("리뷰",""))
            senti = cls._escape_single_quotes(r.get("감성분석",""))
            top5_list = cls._split_kw_str(r.get("연관어Top5",""))
            top10_list = cls._split_kw_str(r.get("연관어Top10",""))

            top5_str = ", ".join([f"'{cls._escape_single_quotes(w)}'" for w in top5_list])
            top10_str = ", ".join([f"'{cls._escape_single_quotes(w)}'" for w in top10_list])

            # 정확히 사용자가 요구한 모양(딕셔너리 중괄호 없이 대괄호 표현)으로 출력
            out = (f"['리뷰':'{review}', '감성분석':'{senti}', "
                   f"'연관어top5':[ {top5_str} ], '연관어top10':[ {top10_str} ]]")
            print(out)

    def process_file(self, input_path: str, output_path: Optional[str] = None):
        print(f"Processing file: {input_path}")
        if input_path.endswith(".csv"):
            df_in = pd.read_csv(input_path)
        else:
            df_in = pd.read_excel(input_path)
        if "리뷰" not in df_in.columns:
            raise ValueError("'리뷰' column not found in the input file")
        df_in["리뷰"] = df_in["리뷰"].astype(str).fillna("")
        df_out = self.analyze_texts(df_in["리뷰"].tolist())
        if output_path:
            df_out.to_excel(output_path, index=False, engine="openpyxl")
            print(f"Results saved to: {output_path}")
        self.print_list_style(df_out)

    def process_text(self, text: str, output_path: Optional[str] = None):
        df_out = self.analyze_texts([text])
        if output_path:
            df_out.to_excel(output_path, index=False, engine="openpyxl")
            print(f"Results saved to: {output_path}")
        self.print_list_style(df_out)


def main():
    parser = argparse.ArgumentParser(description="리뷰 감성/연관어 분석")
    parser.add_argument("--text", type=str, default=None,
                        help="단일 텍스트 입력 (예: --text '사장님 맛있어요')")
    args = parser.parse_args()

    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(output_dir, f"리뷰분석결과_{timestamp}.xlsx")

    analyzer = ReviewAnalyzer()
    print("Initializing models...")
    analyzer.setup_sentiment_models()
    analyzer.setup_keyword_models()

    # 1) 단일 텍스트 모드
    if args.text is not None:
        txt = args.text.strip()
        if not txt:
            raise ValueError("--text에 빈 문자열이 들어왔습니다.")
        analyzer.process_text(txt, output_path=output_file)
        return

    # 2) 파일 모드
    input_dir = "input"
    os.makedirs(input_dir, exist_ok=True)
    input_file = None
    for filename in ["리뷰데이터.csv", "리뷰데이터.xlsx"]:
        path = os.path.join(input_dir, filename)
        if os.path.exists(path):
            input_file = path
            break

    if input_file:
        analyzer.process_file(input_file, output_path=output_file)
        return

    # 3) 파일 없고 --text도 없으면 한 줄 입력받아 처리
    user_line = input("단일 텍스트 한 줄을 입력하세요 (예: 사장님 맛있어요):  ").strip()
    if not user_line:
        print("입력이 없어 종료합니다.")
        return
    analyzer.process_text(user_line, output_path=output_file)


if __name__ == "__main__":
    main()
