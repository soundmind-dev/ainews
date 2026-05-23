import os
from neo4j import GraphDatabase
from dotenv import load_dotenv

load_dotenv()

class Neo4jManager:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(Neo4jManager, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        
        uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
        user = os.getenv("NEO4J_USER", "neo4j")
        password = os.getenv("NEO4J_PASSWORD", "password")
        
        try:
            self.driver = GraphDatabase.driver(uri, auth=(user, password))
            self._initialized = True
        except Exception as e:
            print(f"Failed to connect to Neo4j: {e}")

    def close(self):
        if self.driver:
            self.driver.close()

    def query(self, query, parameters=None):
        with self.driver.session() as session:
            result = session.run(query, parameters)
            return [record for record in result]

    def add_news(self, news_data):
        """
        Adds news to Neo4j if it doesn't already exist based on URL.
        news_data: dict with keys (url, title, content, summary, impact, date, thumbnail)
        """
        query = """
        MERGE (n:News {url: $url})
        ON CREATE SET 
            n.title = $title,
            n.content = $content,
            n.summary = $summary,
            n.impact = $impact,
            n.date = datetime($date),
            n.thumbnail = $thumbnail,
            n.created_at = datetime()
        RETURN n
        """
        return self.query(query, news_data)

    def get_recent_news(self, limit=10):
        query = """
        MATCH (n:News)
        RETURN n
        ORDER BY n.date DESC
        LIMIT $limit
        """
        return self.query(query, {"limit": limit})

    def get_news_for_wordcloud(self, days=7):
        query = """
        MATCH (n:News)
        WHERE n.date >= datetime() - duration('P' + $days + 'D')
        RETURN n.summary as text
        """
        return self.query(query, {"days": days})
