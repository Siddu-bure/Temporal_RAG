#!/usr/bin/env python3
"""
DyG-RAG with Gemini - Simple Temporal QA
Single file application for temporal question answering
"""

import os
import sys
import json
from pathlib import Path

# Add DyG-RAG to path
DYGRAG_PATH = Path(__file__).parent / "DyG-RAG"
sys.path.insert(0, str(DYGRAG_PATH))

from graphrag import GraphRAG, QueryParam
import google.generativeai as genai
from tenacity import retry, stop_after_attempt, wait_exponential
import asyncio
import re

# Configure Gemini
GEMINI_KEY = os.getenv("GEMINI_API_KEY", "")
if not GEMINI_KEY:
    print("❌ GEMINI_API_KEY not set!")
    print("Please set it: export GEMINI_API_KEY='your-api-key-here'")
    print("Get free API key: https://aistudio.google.com/app/apikey")
    sys.exit(1)
genai.configure(api_key=GEMINI_KEY)

def clean_json_response(text):
    """Remove markdown code blocks from Gemini responses"""
    text = re.sub(r'^```json\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'^```\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'```$', '', text)
    return text.strip()

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
async def gemini_complete(prompt, system_prompt=None, history_messages=[], **kwargs):
    """Gemini completion function"""
    
    # await asyncio.sleep(4) #15req/min gemini limit
    
    model = genai.GenerativeModel("models/gemini-2.5-flash")
    
    full_prompt = ""
    if system_prompt:
        full_prompt += f"{system_prompt}\n\n"
    for msg in history_messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        full_prompt += f"{role}: {content}\n"
    full_prompt += f"User: {prompt}\n\nAssistant:"
    
    loop = asyncio.get_event_loop()
    response = await loop.run_in_executor(
        None,
        lambda: model.generate_content(full_prompt)
    )
    
    return clean_json_response(response.text)

async def gemini_embedding(texts):
    """Gemini embedding function"""
    embeddings = []
    for text in texts:
        result = genai.embed_content(
            model="models/text-embedding-004",
            content=text,
            task_type="retrieval_document"
        )
        embeddings.append(result['embedding'])
    return embeddings

# Set embedding dimension attribute
gemini_embedding.embedding_dim = 768

def main():
    """Main application"""
    print("=" * 70)
    print("DyG-RAG: Temporal Question Answering with Gemini")
    print("=" * 70)
    print()
    
    # Initialize GraphRAG with Gemini
    models_path = str(DYGRAG_PATH / "models")
    
    graph = GraphRAG(
        working_dir="work_dir",
        best_model_func=gemini_complete,
        cheap_model_func=gemini_complete,
        embedding_func=gemini_embedding,
        model_path=models_path,
        best_model_max_token_size=16384,
        cheap_model_max_token_size=16384
    )
    
    # Load documents
    print("Choose data source:")
    print("1. Demo dataset (12 documents)")
    print("2. Custom JSON file")
    choice = input("Enter choice (1 or 2): ").strip()
    
    if choice == "1":
        # Load demo
        corpus_file = DYGRAG_PATH / "demo" / "Corpus.json"
        with open(corpus_file, 'r') as f:
            data = json.load(f)
        
        docs = []
        for obj in data:
            enriched = f"Title: {obj['title']}\nDocument ID: {obj['doc_id']}\n\n{obj['context']}"
            docs.append(enriched)
        
        print(f"✅ Loaded {len(docs)} documents from demo")
    
    else:
        # Load custom file
        file_path = input("Enter path to your JSON file: ").strip()
        with open(file_path, 'r') as f:
            data = json.load(f)
        
        docs = []
        for obj in data:
            title = obj.get('title', '')
            content = obj.get('context', obj.get('content', ''))
            doc_id = obj.get('doc_id', obj.get('id', ''))
            enriched = f"Title: {title}\nDocument ID: {doc_id}\n\n{content}"
            docs.append(enriched)
        
        print(f"✅ Loaded {len(docs)} documents")
    
    # Build graph
    print("\n📊 Building dynamic graph (this may take a few minutes)...")
    graph.insert(docs)
    print("✅ Graph built!")
    
    # Interactive query
    print("\n" + "=" * 70)
    print("Ask Temporal Questions (type 'quit' to exit)")
    print("=" * 70)
    print()
    
    # Example questions
    print("Example: Which position did Pat Duncan hold in Feb 1996?")
    print()
    
    while True:
        question = input("\nYour question: ").strip()
        
        if not question or question.lower() in ['quit', 'exit', 'q']:
            print("\nGoodbye!")
            break
        
        try:
            answer = graph.query(question, param=QueryParam(mode="dynamic"))
            print(f"\nAnswer: {answer}\n")
            print("-" * 70)
        except Exception as e:
            print(f"\n❌ Error: {e}")

if __name__ == "__main__":
    main()

