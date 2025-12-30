import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import time

# -----------------------------------------------------------------------------
# Page Setting
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Review Insight AI",
    page_icon="🤖",
    layout="wide"
)

# Custom CSS for modern look
st.markdown("""
<style>
    .reportview-container {
        background: #f0f2f6;
    }
    .main-header {
        font-size: 2.5rem;
        color: #4B4B4B;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    div[data-testid="stMetricValue"] {
        font-size: 2rem;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Model Loading (Cached)
# -----------------------------------------------------------------------------
@st.cache_resource
def get_analyzer():
    # Lazy import to prevent UI blocking
    try:
        from review_analyzer import ReviewAnalyzer
        analyzer = ReviewAnalyzer()
        analyzer.load_models()
        return analyzer
    except ImportError as e:
        st.error(f"라이브러리 임포트 실패: {e}")
        return None
    except Exception as e:
        st.error(f"모델 로드 실패: {e}")
        return None

# -----------------------------------------------------------------------------
# Main Application
# -----------------------------------------------------------------------------
def main():
    st.markdown("<h1 class='main-header'>🤖 Review Insight AI</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub-header'>딥러닝 기반 리뷰 감성 & 키워드 분석 시스템</p>", unsafe_allow_html=True)

    # Sidebar: Model Status & File Upload
    with st.sidebar:
        st.header("⚙️ 설정 및 입력")
        
        # Show loading state explicitly
        analyzer = None
        with st.status("AI 모델을 준비하는 중...", expanded=True) as status:
            st.write("모델을 메모리에 로드하고 있습니다.")
            st.write("처음 실행 시에는 몇 분 정도 걸릴 수 있습니다.")
            analyzer = get_analyzer()
            if analyzer:
                status.update(label="✅ 모델 로드 완료", state="complete", expanded=False)
            else:
                status.update(label="❌ 모델 로드 실패", state="error")
            
        if not analyzer:
            st.error("모델을 불러오지 못했습니다. 로그를 확인해주세요.")
            st.stop()
            
        st.markdown("---")
        uploaded_file = st.file_uploader("리뷰 데이터 업로드 (Excel/CSV)", type=['xlsx', 'csv'])
        
        # Sample Download
        st.markdown("###### 테스트용 샘플 데이터가 없다면?")
        st.info("`input/` 폴더 내의 파일을 사용하세요.")

    # Main Content
    if uploaded_file:
        try:
            # Load Data
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file)
            else:
                df = pd.read_excel(uploaded_file)
            
            st.markdown(f"### 📂 데이터 미리보기 ({len(df)}건)")
            st.dataframe(df.head(), use_container_width=True)
            
            # Column Selection
            cols = df.columns.tolist()
            text_col = st.selectbox("분석할 리뷰 텍스트 컬럼을 선택하세요:", cols, index=0)
            
            if st.button("🚀 분석 시작 (Start Analysis)"):
                progress_container = st.empty()
                bar = progress_container.progress(0)
                
                # Analysis Wrapper for Progress Update
                result_df = df.copy()
                sentiments = []
                keywords_list = []
                
                total = len(df)
                start_time = time.time()
                
                for i, row in df.iterrows():
                    # Update Progress
                    prog = (i + 1) / total
                    bar.progress(prog, text=f"분석 중... ({i+1}/{total})")
                    
                    text = str(row[text_col])
                    
                    # Logic
                    s = analyzer.analyze_sentiment(text)
                    k = analyzer.extract_keywords(text)
                    
                    sentiments.append(s)
                    keywords_list.append(", ".join(k))
                
                result_df['Sentiment'] = sentiments
                result_df['Keywords'] = keywords_list
                
                end_time = time.time()
                progress_container.success(f"분석 완료! (소요 시간: {end_time - start_time:.2f}초)")
                
                # ---------------------------------------------------------
                # Results Dashboard
                # ---------------------------------------------------------
                st.divider()
                st.markdown("## 📊 분석 결과 대시보드")
                
                # 1. Metrics
                c1, c2, c3, c4 = st.columns(4)
                counts = result_df['Sentiment'].value_counts()
                
                total_cnt = len(result_df)
                pos_cnt = counts.get("긍정", 0)
                neg_cnt = counts.get("부정", 0)
                neu_cnt = counts.get("중립", 0)
                
                c1.metric("전체 리뷰", f"{total_cnt}건")
                c2.metric("긍정 😀", f"{pos_cnt}건", f"{pos_cnt/total_cnt*100:.1f}%")
                c3.metric("중립 😐", f"{neu_cnt}건", f"{neu_cnt/total_cnt*100:.1f}%", delta_color="off")
                c4.metric("부정 😡", f"{neg_cnt}건", f"{neg_cnt/total_cnt*100:.1f}%", delta_color="inverse")
                
                # 2. Charts
                col_chart1, col_chart2 = st.columns(2)
                
                with col_chart1:
                    st.markdown("#### 감성 분포 (Sentiment Distribution)")
                    fig_pie = px.pie(
                        result_df, 
                        names='Sentiment', 
                        color='Sentiment',
                        color_discrete_map={'긍정':'#00CC96', '부정':'#EF553B', '중립':'#AB63FA'},
                        hole=0.4
                    )
                    st.plotly_chart(fig_pie, use_container_width=True)
                    
                with col_chart2:
                    st.markdown("#### 주요 키워드 Top 10")
                    # Keywords Flattening
                    all_kws = []
                    for k_str in result_df['Keywords']:
                        if k_str:
                            all_kws.extend([x.strip() for x in k_str.split(',')])
                    
                    if all_kws:
                        from collections import Counter
                        kw_counts = Counter(all_kws).most_common(10)
                        kw_df = pd.DataFrame(kw_counts, columns=['Keyword', 'Count'])
                        
                        fig_bar = px.bar(
                            kw_df, x='Count', y='Keyword', orientation='h',
                            color='Count', color_continuous_scale='Viridis'
                        )
                        fig_bar.update_layout(yaxis={'categoryorder':'total ascending'})
                        st.plotly_chart(fig_bar, use_container_width=True)
                    else:
                        st.info("추출된 키워드가 없습니다.")

                # 3. Data Table & Download
                st.markdown("#### 📋 상세 데이터")
                st.dataframe(result_df, use_container_width=True)
                
                csv = result_df.to_csv(index=False).encode('utf-8-sig')
                st.download_button(
                    label="📥 분석 결과 다운로드 (CSV)",
                    data=csv,
                    file_name='review_analysis_result.csv',
                    mime='text/csv'
                )
                
        except Exception as e:
            st.error(f"파일 처리 중 오류가 발생했습니다: {e}")
    else:
        st.info("👈 왼쪽 사이드바에서 파일을 업로드해주세요.")
        
        # Guide
        st.markdown("""
        ### 사용 방법
        1. **데이터 준비**: '리뷰' 텍스트 컬럼이 포함된 Excel(.xlsx) 또는 CSV 파일을 준비합니다.
        2. **업로드**: 사이드바의 업로드 버튼을 통해 파일을 선택합니다.
        3. **컬럼 선택**: 리뷰 텍스트가 담긴 컬럼을 확인합니다.
        4. **분석 시작**: [분석 시작] 버튼을 누르면 AI가 감성과 키워드를 분석합니다.
        """)

if __name__ == "__main__":
    main()
