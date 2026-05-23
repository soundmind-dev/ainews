# AI News Platform

AI 관련 뉴스를 크롤링하고 지식 그래프를 생성하여 분석하는 플랫폼입니다.

## 주요 기능
1. **Admin**: 크롤링 대상 URL 관리 및 모델 설정
2. **Dashboard**: 최신 뉴스, 워드클라우드, 지식 그래프 시각화
3. **GraphRAG**: 자연어 기반 지식 그래프 질의응답

## 설치 및 실행

### 1. 필수 프로그램
- Python 3.9+
- Neo4j (실행 중이어야 함)
- Ollama (실행 중이어야 함, `llama3` 모델 권장)

### 2. 패키지 설치
```bash
pip install -r requirements.txt
```

### 3. 실행
```bash
streamlit run main.py --server.port 8022
```

## 접속 정보
- URL: `work.soundmind.life:8022`
- Admin 초기 비밀번호: `admin123`
