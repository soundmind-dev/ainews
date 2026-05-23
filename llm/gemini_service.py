import os
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

class GeminiService:
    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY")
        if api_key and api_key != "your_gemini_api_key_here":
            genai.configure(api_key=api_key)
            # Switch to gemini-1.5-flash which has better availability and speed
            self.model = genai.GenerativeModel('gemini-1.5-flash')
            self.enabled = True
        else:
            self.enabled = False

    def analyze_content(self, content, prompt_text=None):
        if not self.enabled:
            return "Gemini API Key is not configured."
        
        if not prompt_text:
            prompt_text = "다음 내용을 상세히 분석하고 요약해줘:"
            
        try:
            response = self.model.generate_content(f"{prompt_text}\n\n{content}")
            return response.text
        except Exception as e:
            return f"Gemini Analysis Error: {str(e)}"
