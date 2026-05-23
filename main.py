import streamlit as st
from database.neo4j_manager import Neo4jManager
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from datetime import datetime
from streamlit_agraph import agraph, Node, Edge, Config
import pandas as pd
import os
import plotly.graph_objects as go
import plotly.express as px
import psutil
import torch
import numpy as np

# Set page config for a wider minimalist view
st.set_page_config(page_title="AI News Board", layout="wide")

# Custom CSS for a cleaner look
st.markdown("""
    <style>
    .stApp {
        background-color: #FFFFFF;
    }
    h1, h2, h3 {
        color: #222222 !important;
        font-family: 'Inter', sans-serif;
    }
    .stExpander {
        border: none !important;
        box-shadow: none !important;
    }
    </style>
    """, unsafe_allow_html=True)

def get_system_stats():
    stats = {"cpu": psutil.cpu_percent(), "ram": psutil.virtual_memory().percent, "gpu": "N/A", "gpu_mem": "N/A"}
    if torch.cuda.is_available():
        stats["gpu"] = f"{torch.cuda.get_device_name(0)}"
        stats["gpu_mem"] = f"{torch.cuda.memory_reserved(0) / 1024**3:.2f} / {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
    return stats

db = Neo4jManager()

# Header Section (No emojis, grayscale)
st.title("AI News Board")
now = datetime.now()
st.caption(f"Last updated: {now.strftime('%Y-%m-%d %H:%M:%S')}")

# System Status Bar (Same as Admin)
stats = get_system_stats()
c1, c2, c3, c4 = st.columns(4)
c1.metric("CPU Usage", f"{stats['cpu']}%")
c2.metric("RAM Usage", f"{stats['ram']}%")
c3.metric("GPU", stats['gpu'])
c4.metric("GPU VRAM", stats['gpu_mem'])

# Data fetching
entity_stats_query = """
MATCH (e:Entity)<-[:MENTIONS]-(n:News)
RETURN e.name as word, count(n) as count, collect(n.summary)[0] as sample_summary
ORDER BY count DESC
LIMIT 50
"""
entity_stats = db.query(entity_stats_query)

# Top Row: WordCloud & Leaderboard
st.divider()
row1_col1, row1_col2 = st.columns([1.2, 0.8])

# Set a consistent height for both visualizations
FIXED_HEIGHT = 450

with row1_col1:
    st.subheader("Keyword Cloud")
    if entity_stats:
        try:
            text_for_wc = {str(e['word']).replace('\n', ' ').strip(): e['count'] for e in entity_stats if e['word']}
            font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
            if not os.path.exists(font_path): font_path = None
            
            wc = WordCloud(
                width=800, height=400, background_color='white', font_path=font_path, 
                prefer_horizontal=0.8, relative_scaling=0.5
            )
            wc.generate_from_frequencies(text_for_wc)
            
            words_data = []
            for (word, freq), font_size, pos, orient, color in wc.layout_:
                stat = next((e for e in entity_stats if str(e['word']).replace('\n', ' ').strip() == word), None)
                summary = stat['sample_summary'] if stat else ""
                words_data.append({
                    'word': word, 'size': font_size, 'x': pos[1], 'y': 400 - pos[0],
                    'color': color, 'count': text_for_wc[word], 'summary': summary
                })
            
            fig = go.Figure()
            for row in words_data:
                fig.add_trace(go.Scatter(
                    x=[row['x']], y=[row['y']], text=[row['word']], mode='text',
                    textfont={'size': row['size'], 'color': row['color']},
                    hovertext=f"<b>{row['word']}</b><br>News Count: {row['count']}<br>Summary: {row['summary'][:150]}...",
                    hoverinfo='text', showlegend=False
                ))
            fig.update_layout(
                xaxis={'showgrid': False, 'zeroline': False, 'showticklabels': False, 'range': [0, 800]},
                yaxis={'showgrid': False, 'zeroline': False, 'showticklabels': False, 'range': [0, 400]},
                margin=dict(l=0, r=0, b=0, t=0), height=FIXED_HEIGHT, plot_bgcolor='white'
            )
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Error generating WordCloud: {e}")
    else:
        st.info("No data available.")

with row1_col2:
    st.subheader("sLLM Ranking")
    leaderboard_data = {
        "Model": ["Llama 3.1", "Gemma 2", "Qwen 2.5", "Mistral v0.3", "Phi-3.5"],
        "Score": [88, 86, 85, 84, 82],
        "Size": ["8B / 70B", "9B / 27B", "7B / 72B", "7B", "3.8B"],
        "Released": ["2024-07", "2024-05", "2024-06", "2024-08", "2024-09"]
    }
    df = pd.DataFrame(leaderboard_data)
    
    # Grayscale bar chart with consistent height
    fig_llm = px.bar(
        df, x="Model", y="Score", text="Size",
        hover_data=["Released"],
        color_discrete_sequence=['#444444'], # Solid dark gray
        height=FIXED_HEIGHT - 100 # Adjust to account for the dataframe below
    )
    fig_llm.update_layout(
        plot_bgcolor='white',
        paper_bgcolor='white',
        xaxis={'showgrid': False},
        yaxis={'showgrid': True, 'gridcolor': '#EEEEEE'},
        margin=dict(l=0, r=0, b=30, t=10)
    )
    st.plotly_chart(fig_llm, use_container_width=True)
    st.dataframe(df.set_index("Model"), use_container_width=True, height=100)

# Middle Row: Knowledge Graph (Grayscale)
st.divider()
st.subheader("Knowledge Graph")
graph_query = "MATCH (n:News)-[r:MENTIONS]->(e:Entity) RETURN n.title as news, e.name as entity LIMIT 30"
graph_data = db.query(graph_query)
nodes, edges, unique_nodes = [], [], set()

for record in graph_data:
    news, entity = record['news'], record['entity']
    if news not in unique_nodes:
        # News nodes: Black/Dark Gray
        nodes.append(Node(id=news, label=news[:15]+"...", size=15, color="#333333"))
        unique_nodes.add(news)
    if entity not in unique_nodes:
        # Entity nodes: Medium Gray
        nodes.append(Node(id=entity, label=entity, size=10, color="#888888"))
        unique_nodes.add(entity)
    edges.append(Edge(source=news, target=entity, color="#CCCCCC")) # Light gray edges

if nodes:
    config = Config(
        width=1200, height=400, directed=True, 
        nodeHighlightBehavior=True, highlightColor="#AAAAAA"
    )
    agraph(nodes=nodes, edges=edges, config=config)

# Bottom Row: News Feed (Clean Grid)
st.divider()
st.subheader("Latest News")
recent_news = db.get_recent_news(limit=6)

if recent_news:
    rows = [recent_news[i:i + 3] for i in range(0, len(recent_news), 3)]
    for row_news in rows:
        cols = st.columns(3)
        for i, record in enumerate(row_news):
            news = record['n']
            with cols[i]:
                with st.container(border=True):
                    if news.get('thumbnail'):
                        st.image(news['thumbnail'], use_container_width=True)
                    st.markdown(f"**{news['title']}**")
                    st.caption(f"{news.get('date', '')}") # No icon
                    with st.expander("Summary"):
                        st.write(news.get('summary', ''))
                    st.caption(f"Impact: {news.get('impact', 'Neutral')}") # Neutral caption
else:
    st.info("No news data found.")
