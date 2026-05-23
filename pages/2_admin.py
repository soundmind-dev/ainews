import streamlit as st
import json
import os
import psutil
import torch
from crawler.crawler_service import CrawlerService
from streamlit_autorefresh import st_autorefresh

CONFIG_FILE = "config/settings.json"
LOG_FILE = "streamlit.log"

# Auto-refresh every 2 seconds
st_autorefresh(interval=2000, key="log_refresh")

def load_settings():
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, "r") as f:
            data = json.load(f)
            # Ensure defaults for new keys
            if "asr_model" not in data:
                data["asr_model"] = "Qwen/Qwen3-ASR-1.7B"
            return data
    return {
        "urls": [],
        "prompt": "다음 내용을 바탕으로 두 가지 항목으로 정리해줘:\n1. 요약: 핵심 위주 요약\n2. 시사점: 시사점 도출",
        "model": "llama3",
        "asr_model": "Qwen/Qwen3-ASR-1.7B",
        "schedule": "00:00"
    }

def save_settings(settings):
    with open(CONFIG_FILE, "w") as f:
        json.dump(settings, f, indent=4)

def get_system_stats():
    stats = {"cpu": psutil.cpu_percent(), "ram": psutil.virtual_memory().percent, "gpu": "N/A", "gpu_mem": "N/A"}
    if torch.cuda.is_available():
        stats["gpu"] = f"{torch.cuda.get_device_name(0)}"
        stats["gpu_mem"] = f"{torch.cuda.memory_reserved(0) / 1024**3:.2f} / {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
    return stats

def read_logs(n=20):
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, "r") as f:
            lines = f.readlines()
            return "".join(lines[-n:])
    return "No logs found."

st.set_page_config(page_title="Admin Panel", layout="wide")

if "authenticated" not in st.session_state:
    st.session_state["authenticated"] = False

if not st.session_state["authenticated"]:
    password = st.text_input("Admin Password", type="password")
    if st.button("Login"):
        admin_password = os.getenv("ADMIN_PASSWORD", "admin123")
        if password == admin_password:
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("Invalid password")
    st.stop()

st.title("Admin Configuration & Monitoring")

stats = get_system_stats()
c1, c2, c3, c4 = st.columns(4)
c1.metric("CPU Usage", f"{stats['cpu']}%")
c2.metric("RAM Usage", f"{stats['ram']}%")
c3.metric("GPU", stats['gpu'])
c4.metric("GPU VRAM", stats['gpu_mem'])

st.divider()

settings = load_settings()
col1, col2 = st.columns(2)

with col1:
    st.subheader("Crawler URLs")
    new_url = st.text_input("Add URL")
    if st.button("Add URL"):
        if new_url and new_url not in settings["urls"]:
            settings["urls"].append(new_url)
            save_settings(settings)
            st.success("Added!")
    for i, url in enumerate(settings["urls"]):
        ca, cb = st.columns([0.8, 0.2])
        ca.write(url)
        if cb.button("🗑️", key=f"del_{i}"):
            settings["urls"].pop(i)
            save_settings(settings)
            st.rerun()

with col2:
    st.subheader("LLM & ASR Settings")
    settings["model"] = st.text_input("Ollama Model Name", settings["model"])
    
    asr_options = ["Qwen/Qwen3-ASR-1.7B", "Qwen/Qwen3-ASR-7B"]
    current_asr = settings.get("asr_model", "Qwen/Qwen3-ASR-1.7B")
    try:
        asr_index = asr_options.index(current_asr)
    except ValueError:
        asr_index = 0
    settings["asr_model"] = st.selectbox("YouTube ASR Model", asr_options, index=asr_index)
    
    settings["prompt"] = st.text_area("Summarization Prompt", settings["prompt"], height=150)
    settings["schedule"] = st.text_input("Crawl Schedule (HH:MM)", settings["schedule"])
    
    if st.button("Save Settings"):
        save_settings(settings)
        st.success("Settings saved!")

st.divider()

col_proc, col_log = st.columns([0.5, 0.5])

with col_proc:
    st.subheader("Manual Crawl")
    if "manual_logs" not in st.session_state:
        st.session_state.manual_logs = ["Ready to start..."]
    
    run_now = st.button("Run Crawler Now", use_container_width=True)
    status_container = st.container(height=400)
    
    if run_now:
        crawler = CrawlerService()
        st.session_state.manual_logs = ["--- Crawl Started ---"]
        progress_bar = st.progress(0)
        
        for i, url in enumerate(settings["urls"]):
            step_info = f"Step {i+1}: {url[:40]}..."
            st.session_state.manual_logs.append(f"Processing {step_info}")
            
            success = crawler.process_and_store(url)
            
            if success:
                st.session_state.manual_logs[-1] = f"✅ Success - {step_info}"
            else:
                st.session_state.manual_logs[-1] = f"❌ Failed - {step_info}"
            
            progress_bar.progress((i + 1) / len(settings['urls']))
            
            status_container.empty()
            with status_container:
                st.code("\n".join(st.session_state.manual_logs[-20:]), language="text")
                    
        st.session_state.manual_logs.append("--- Crawl Complete ---")
        st.success("Done!")
    else:
        with status_container:
            st.code("\n".join(st.session_state.manual_logs[-20:]), language="text")

with col_log:
    st.subheader("Process Logs")
    st.button("Auto-refreshing (2s)", disabled=True, use_container_width=True)
    log_container = st.container(height=400)
    log_content = read_logs(20)
    with log_container:
        st.code(log_content, language="text")
