import streamlit as st
from langchain_neo4j import GraphCypherQAChain
from langchain_community.graphs import Neo4jGraph
from langchain_ollama import OllamaLLM
from database.neo4j_manager import Neo4jManager
import os
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="GraphRAG Q&A", layout="wide")

st.title("🤖 GraphRAG Q&A")

# 1. Check if data exists using our Neo4jManager
db_manager = Neo4jManager()
recent_news = db_manager.get_recent_news(limit=1)

if not recent_news:
    st.warning("⚠️ 지식 그래프를 구성할 데이터가 없습니다. Admin 페이지에서 크롤링을 먼저 진행해주세요.")
    if st.button("⚙️ Admin 페이지로 이동"):
        st.switch_page("pages/3_admin.py")
    st.stop()

st.write("Neo4j 지식 그래프를 기반으로 자연어 질의응답을 진행합니다.")

# 2. Manual Schema Definition
node_properties = [
    {'label': 'News', 'properties': [
        {'property': 'url', 'type': 'STRING'},
        {'property': 'title', 'type': 'STRING'},
        {'property': 'summary', 'type': 'STRING'},
        {'property': 'impact', 'type': 'STRING'},
        {'property': 'date', 'type': 'DATE'}
    ]},
    {'label': 'Entity', 'properties': [
        {'property': 'name', 'type': 'STRING'}
    ]}
]

relationships = [
    {'start': 'News', 'type': 'MENTIONS', 'end': 'Entity'}
]

# 3. Robust Graph Connection
@st.cache_resource
def get_graph_conn():
    try:
        # We use a custom approach to avoid the APOC call in __init__
        # By providing the schema manually and disabling automatic refresh
        graph = Neo4jGraph(
            url=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
            username=os.getenv("NEO4J_USER", "neo4j"),
            password=os.getenv("NEO4J_PASSWORD", "password"),
            enhanced_schema=False,
            refresh_schema=False # Crucial: Don't try to auto-fetch schema
        )
        # Manually set the structured schema
        graph.structured_schema = {
            "node_props": {node['label']: node['properties'] for node in node_properties},
            "rel_props": {},
            "relationships": relationships,
            "metadata": {"constraint": [], "index": []}
        }
        return graph
    except Exception as e:
        st.error(f"데이터베이스 구조 분석 중 오류가 발생했습니다: {e}")
        st.info("💡 Neo4j APOC 플러그인이 없어 자동 분석이 불가능합니다. 수동 설정을 시도 중입니다.")
        return None

graph = get_graph_conn()

if graph:
    # LLM for Cypher generation and answering
    model_name = os.getenv("OLLAMA_MODEL", "gemma2:27b")
    llm = OllamaLLM(model=model_name, base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))

    chain = GraphCypherQAChain.from_llm(
        llm=llm,
        graph=graph,
        verbose=True,
        allow_dangerous_requests=True
    )

    query = st.text_input("질문을 입력하세요 (예: '최근 인공지능 관련 뉴스는 무엇인가요?')")

    if query:
        with st.spinner("생각 중..."):
            try:
                response = chain.invoke({"query": query})
                st.write("### 답변")
                st.write(response["result"])
            except Exception as e:
                st.error(f"질의 처리 중 오류가 발생했습니다: {e}")
else:
    st.error("지식 그래프 연결을 생성할 수 없습니다. Neo4j 설정을 확인해주세요.")
