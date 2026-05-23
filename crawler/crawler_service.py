import requests
from bs4 import BeautifulSoup
import re
import logging
import os
import tempfile
import json
import gc
from datetime import datetime
from database.neo4j_manager import Neo4jManager
from llm.ollama_service import OllamaService
from llm.gemini_service import GeminiService

# Set PyTorch memory management flag
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# LangChain & Advanced Tools
from langchain_community.document_loaders import YoutubeLoader
import yt_dlp
import torch

# Qwen3 ASR Support
try:
    from qwen_asr import Qwen3ASRModel
    QWEN_AVAILABLE = True
except ImportError:
    QWEN_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.error("qwen-asr package is not installed.")

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class CrawlerService:
    def __init__(self):
        self.db = Neo4jManager()
        self.llm = OllamaService()
        self.gemini = GeminiService()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.asr_model = None
        
        try:
            with open("config/settings.json", "r") as f:
                settings = json.load(f)
                self.asr_model_name = settings.get("asr_model", "Qwen/Qwen3-ASR-1.7B")
        except:
            self.asr_model_name = "Qwen/Qwen3-ASR-1.7B"

    def unload_ollama(self):
        """Force Ollama to unload all models from VRAM"""
        try:
            logger.info(f"Aggressively unloading Ollama model ({self.llm.model_name})...")
            # Sending a request with keep_alive: 0 to force immediate unload
            # We use a dummy prompt to trigger the unload logic
            requests.post(
                f"{self.llm.base_url}/api/generate",
                json={"model": self.llm.model_name, "prompt": "", "keep_alive": 0},
                timeout=5
            )
            # Give it a second to settle
            import time
            time.sleep(2)
        except Exception as e:
            logger.warning(f"Ollama unload request failed (may already be unloaded): {e}")

    def _get_asr_model(self):
        if self.asr_model is None:
            if QWEN_AVAILABLE:
                # Aggressive cleanup before loading
                gc.collect()
                if self.device == "cuda":
                    torch.cuda.empty_cache()
                
                logger.info(f"Loading Qwen3 ASR Model ({self.asr_model_name})...")
                try:
                    self.asr_model = Qwen3ASRModel.from_pretrained(
                        self.asr_model_name, 
                        dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
                        device_map="auto" if self.device == "cuda" else None,
                        low_cpu_mem_usage=True
                    )
                except Exception as e:
                    logger.error(f"Failed to load Qwen3 ASR: {e}")
                    raise e
            else:
                raise ImportError("Qwen3 ASR is not available.")
        return self.asr_model

    def crawl_webpage(self, url):
        try:
            logger.info(f"Crawling webpage: {url}")
            headers = {'User-Agent': 'Mozilla/5.0'}
            response = requests.get(url, timeout=10, headers=headers)
            response.raise_for_status()
            soup = BeautifulSoup(response.text, 'html.parser')
            title = soup.title.string if soup.title else "No Title"
            
            meta_desc = soup.find("meta", property="og:description") or soup.find("meta", attrs={"name": "description"})
            content_parts = [meta_desc["content"]] if meta_desc else []
            paragraphs = soup.find_all('p')
            for p in paragraphs:
                text = p.get_text().strip()
                if text and len(text) > 20: content_parts.append(text)
            
            content = " ".join(content_parts)
            thumbnail = soup.find("meta", property="og:image")["content"] if soup.find("meta", property="og:image") else ""

            return {"url": url, "title": title, "content": content, "thumbnail": thumbnail, "date": datetime.now().isoformat()}
        except Exception as e:
            logger.error(f"Web crawl failed: {e}")
            return None

    def crawl_youtube(self, url):
        try:
            logger.info(f"Processing YouTube: {url}")
            video_id_match = re.search(r"(?:v=|\/)([0-9A-Za-z_-]{11}).*", url)
            if not video_id_match: return None
            video_id = video_id_match.group(1)
            
            # 1. Try Transcripts
            try:
                loader = YoutubeLoader.from_url(url, add_video_info=True, language=["ko", "en"])
                docs = loader.load()
                if docs and docs[0].page_content:
                    return {
                        "url": url, "title": docs[0].metadata.get("title", video_id),
                        "content": docs[0].page_content,
                        "thumbnail": f"https://img.youtube.com/vi/{video_id}/hqdefault.jpg",
                        "date": datetime.now().isoformat()
                    }
            except: pass

            # 2. Memory Swap: Unload Ollama -> Load ASR
            self.unload_ollama()
            
            logger.info(f"Memory cleared. Starting STT for {video_id}...")
            with tempfile.TemporaryDirectory() as tmpdir:
                ydl_opts = {
                    'format': 'bestaudio/best',
                    'outtmpl': os.path.join(tmpdir, 'audio.%(ext)s'),
                    'postprocessors': [{'key': 'FFmpegExtractAudio', 'preferredcodec': 'wav', 'preferredquality': '192'}],
                }
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    ydl.download([url])
                
                audio_path = os.path.join(tmpdir, 'audio.wav')
                model = self._get_asr_model()
                
                with torch.no_grad():
                    result = model.transcribe(audio_path)
                
                # Immediate Unload ASR
                self.asr_model = None
                gc.collect()
                if self.device == "cuda":
                    torch.cuda.empty_cache()
                logger.info("ASR model unloaded. Ready for LLM.")
                
                if isinstance(result, list) and len(result) > 0:
                    text = result[0].get('text', '')
                else:
                    text = result.get('text', '') if isinstance(result, dict) else str(result)
                
                return {
                    "url": url, "title": f"YouTube Video (ASR): {video_id}",
                    "content": text,
                    "thumbnail": f"https://img.youtube.com/vi/{video_id}/hqdefault.jpg",
                    "date": datetime.now().isoformat()
                }
        except Exception as e:
            logger.error(f"YouTube Pipeline Error: {e}")
            return None

    def process_and_store(self, url):
        data = self.crawl_youtube(url) if "youtube.com" in url or "youtu.be" in url else self.crawl_webpage(url)
        
        if data and data.get('content') and len(data['content']) > 50:
            try:
                struct_prompt = (
                    "다음 내용을 바탕으로 두 가지 항목으로 정리해줘:\n"
                    "1. 요약: 전체 내용을 핵심 위주로 3문장 이내 요약\n"
                    "2. 시사점: 우리에게 주는 의미나 시사점을 2가지 도출\n"
                    "다른 안내 멘트 없이 위 형식으로만 답해줘."
                )
                
                if self.gemini.enabled:
                    summary = self.gemini.analyze_content(data['content'], struct_prompt)
                else:
                    summary = self.llm.summarize_news(data['content'], struct_prompt)
                
                data['summary'] = summary
                data['impact'] = self.llm.analyze_impact(data['content'])
                self.db.add_news(data)
                
                entities = self.llm.extract_entities(data['content'])
                for name in entities:
                    if name.strip():
                        self.db.query("MERGE (n:News {url: $url}) MERGE (e:Entity {name: $name}) MERGE (n)-[:MENTIONS]->(e)",
                                      {"url": data['url'], "name": name.strip()})
                return True
            except Exception as e:
                logger.error(f"Storage failed: {e}")
        return False
