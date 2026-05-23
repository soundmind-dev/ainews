import os
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

class OllamaService:
    def __init__(self):
        self.model_name = os.getenv("OLLAMA_MODEL", "llama3")
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.llm = OllamaLLM(model=self.model_name, base_url=self.base_url)

    def summarize_news(self, text, custom_prompt=None):
        if not text or len(text.strip()) < 50:
            return "본문 내용이 너무 짧아 요약할 수 없습니다."
            
        if not custom_prompt:
            custom_prompt = "다음 뉴스를 핵심 위주로 요약하고 시사점을 도출해줘. 안내 문구 없이 결과만 출력해: {text}"
        
        prompt = PromptTemplate.from_template(custom_prompt)
        chain = prompt | self.llm
        result = chain.invoke({"text": text})
        return result.strip()

    def analyze_impact(self, text):
        if not text:
            return "중립"
            
        prompt = PromptTemplate.from_template(
            "다음 뉴스가 우리 회사에 미치는 영향을 분석해서 '긍정', '부정', '중립' 중 하나로만 답해줘: {text}"
        )
        chain = prompt | self.llm
        result = chain.invoke({"text": text})
        
        if "긍정" in result: return "긍정"
        if "부정" in result: return "부정"
        return "중립"

    def extract_entities(self, text):
        """Extract entities for GraphRAG relationships"""
        if not text or len(text.strip()) < 50:
            return []
            
        prompt = PromptTemplate.from_template(
            "다음 텍스트에서 주요 인물, 조직, 기술명을 쉼표로 구분해서 추출해줘. 다른 설명 없이 단어만 출력해: {text}"
        )
        chain = prompt | self.llm
        result = chain.invoke({"text": text})
        return [e.strip() for e in result.split(",") if e.strip()]
