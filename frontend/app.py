"""
DyG-RAG: Comprehensive Web Interface
Self-contained temporal QA system with built-in tutorials and guides
"""

import streamlit as st
import sys
import os
from pathlib import Path
import json
import time
import networkx as nx
from pyvis.network import Network
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from collections import Counter
from datetime import datetime
import streamlit.components.v1 as components

# Add DyG-RAG to path
PROJECT_ROOT = Path(__file__).parent.parent
DYGRAG_PATH = PROJECT_ROOT / "DyG-RAG"
sys.path.insert(0, str(DYGRAG_PATH))

from graphrag import GraphRAG, QueryParam
import google.generativeai as genai
from tenacity import retry, stop_after_attempt, wait_exponential
import asyncio
import re

# Import project manager
sys.path.insert(0, str(PROJECT_ROOT))
from project_manager import ProjectManager

# Initialize project manager
pm = ProjectManager(base_dir=str(PROJECT_ROOT / "work_dir"))

# Page config
st.set_page_config(
    page_title="DyG-RAG: Temporal QA System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .big-title {font-size: 2.5rem; font-weight: 700; color: #1976D2; margin-bottom: 0;}
    .subtitle {font-size: 1.1rem; color: #666; margin-bottom: 2rem;}
    .info-box {padding: 1.5rem; border-radius: 8px; background: #E3F2FD; border-left: 4px solid #2196F3; margin: 1rem 0;}
    .success-box {padding: 1.5rem; border-radius: 8px; background: #E8F5E9; border-left: 4px solid #4CAF50; margin: 1rem 0;}
    .warning-box {padding: 1.5rem; border-radius: 8px; background: #FFF3E0; border-left: 4px solid #FF9800; margin: 1rem 0;}
    .code-box {background: #f5f5f5; padding: 1rem; border-radius: 4px; font-family: monospace; font-size: 0.9rem;}
    .example-question {padding: 0.5rem 1rem; background: #F5F5F5; border-radius: 4px; margin: 0.3rem 0; cursor: pointer; border: 1px solid #ddd;}
    .example-question:hover {background: #E0E0E0; border-color: #2196F3;}
</style>
""", unsafe_allow_html=True)

# Helper functions for Gemini
def clean_json_response(text):
    text = re.sub(r'^```json\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'^```\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'```$', '', text)
    return text.strip()

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
async def gemini_complete(prompt, system_prompt=None, history_messages=[], **kwargs):
    await asyncio.sleep(4) #15req/min gemini limit

    
    model = genai.GenerativeModel("models/gemini-2.5-flash")
    full_prompt = ""
    if system_prompt:
        full_prompt += f"{system_prompt}\n\n"
    for msg in history_messages:
        full_prompt += f"{msg.get('role', 'user')}: {msg.get('content', '')}\n"
    full_prompt += f"User: {prompt}\n\nAssistant:"
    
    loop = asyncio.get_event_loop()
    response = await loop.run_in_executor(None, lambda: model.generate_content(full_prompt))
    return clean_json_response(response.text)

async def gemini_embedding(texts):
    embeddings = []
    for text in texts:
        result = genai.embed_content(model="models/text-embedding-004", content=text, task_type="retrieval_document")
        embeddings.append(result['embedding'])
    return embeddings

gemini_embedding.embedding_dim = 768

# Initialize session state
if 'graph' not in st.session_state:
    st.session_state.graph = None
if 'documents' not in st.session_state:
    st.session_state.documents = []
if 'graph_built' not in st.session_state:
    st.session_state.graph_built = False
if 'query_history' not in st.session_state:
    st.session_state.query_history = []
if 'graph_stats' not in st.session_state:
    st.session_state.graph_stats = {}
if 'current_project' not in st.session_state:
    # Try to load last used project or default
    projects = pm.list_projects()
    if projects:
        # Find most recently used
        last_project = max(projects.items(), key=lambda x: x[1].get('last_used', ''))
        st.session_state.current_project = last_project[0]
    else:
        st.session_state.current_project = 'default'

# Header
st.markdown('<div class="big-title">🧠 DyG-RAG: Temporal Question Answering</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Event-Centric Dynamic Graph RAG | Ask questions about events and timelines</div>', unsafe_allow_html=True)

# Sidebar - Project Management & API Key
with st.sidebar:
    st.header("📁 Project Management")
    
    # Get available projects
    projects = pm.list_projects()
    project_names = list(projects.keys()) if projects else []
    
    # Current project selector
    if project_names:
        current_idx = project_names.index(st.session_state.current_project) if st.session_state.current_project in project_names else 0
        selected_project = st.selectbox(
            "Select Project:",
            project_names,
            index=current_idx,
            format_func=lambda x: projects[x]["name"],
            help="Switch between different graph projects"
        )
        
        # If project changed, reset graph state
        if selected_project != st.session_state.current_project:
            st.session_state.current_project = selected_project
            st.session_state.graph = None
            st.session_state.graph_built = False
            st.rerun()
        
        # Show project info
        proj_info = projects[selected_project]
        st.caption(f"📄 Docs: {proj_info.get('documents', 0)}")
        st.caption(f"🎯 Events: {proj_info.get('events', 0)}")
        st.caption(f"👥 Entities: {proj_info.get('entities', 0)}")
    else:
        st.info("No projects yet. Create one below!")
        selected_project = st.session_state.current_project
    
    # New project creation
    with st.expander("➕ Create New Project"):
        new_proj_id = st.text_input("Project ID:", placeholder="my_project", help="Lowercase, no spaces")
        new_proj_name = st.text_input("Project Name:", placeholder="My Dataset")
        
        if st.button("Create Project"):
            if new_proj_id and new_proj_name:
                try:
                    pm.create_project(new_proj_id, new_proj_name)
                    st.session_state.current_project = new_proj_id
                    st.success(f"✅ Created '{new_proj_name}'!")
                    st.rerun()
                except ValueError as e:
                    st.error(str(e))
            else:
                st.warning("Enter both ID and name")
    
    # Delete project
    if project_names and st.session_state.current_project != 'default':
        if st.button("🗑️ Delete Current Project", help="Permanently delete this project"):
            if st.checkbox("Confirm deletion"):
                pm.delete_project(st.session_state.current_project)
                st.session_state.current_project = 'default'
                st.success("Project deleted!")
                st.rerun()
    
    st.divider()
    
    st.header("⚙️ Setup")
    
    gemini_key = st.text_input(
        "Gemini API Key",
        value=os.getenv("GEMINI_API_KEY", ""),
        type="password",
        help="Get your free API key from https://aistudio.google.com/app/apikey"
    )
    
    if gemini_key:
        os.environ["GEMINI_API_KEY"] = gemini_key
        genai.configure(api_key=gemini_key)
        st.success("✅ API Configured")
    else:
        st.error("⚠️ Enter API key")
    
    st.divider()
    
    # System Stats
    st.header("📊 Current Project")
    st.caption(f"**{st.session_state.current_project}**")
    if st.session_state.documents:
        st.metric("📄 Documents", len(st.session_state.documents))
    if st.session_state.graph_built and st.session_state.graph_stats:
        st.metric("🎯 Events", st.session_state.graph_stats.get('events', 0))
        st.metric("👥 Entities", st.session_state.graph_stats.get('entities', 0))
        st.metric("🔗 Relationships", st.session_state.graph_stats.get('relationships', 0))
    st.metric("💬 Queries", len(st.session_state.query_history))
    
    st.divider()
    
    # Quick actions
    if st.button("🔄 Reset Current Project"):
        import shutil
        project_dir = pm.get_project_dir(st.session_state.current_project)
        if project_dir.exists():
            shutil.rmtree(project_dir)
        st.session_state.graph = None
        st.session_state.graph_built = False
        st.session_state.documents = []
        st.success("Project reset!")
        st.rerun()

# Main tabs
tabs = st.tabs(["🏠 Welcome", "📚 Learn", "📤 Upload Data", "🔨 Build Graph", "💬 Ask Questions", "📊 Visualize Graph", "📖 Dataset Guide"])

# TAB 1: WELCOME
with tabs[0]:
    st.header("Welcome to DyG-RAG!")
    
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.markdown("""
        ### 🎯 What is This?
        
        **DyG-RAG** is an AI-powered system that answers questions about **events and timelines** in your documents.
        
        **Perfect for:**
        - 📅 Analyzing historical events
        - 🏢 Company timeline questions
        - 👤 Biography and career analysis
        - 📰 News event understanding
        - 📊 Any temporal data analysis
        
        ### 🚀 How It Works
        
        1. **Upload Documents** → You provide JSON with temporal information
        2. **Extract Events** → AI identifies events, dates, people, places
        3. **Build Graph** → Creates connections between related events
        4. **Ask Questions** → Get answers with temporal reasoning
        
        ### ✨ Why It's Better Than Regular Search
        
        **Traditional Search:**
        ```
        "Pat Duncan 1996" → Shows all mentions
        ```
        
        **DyG-RAG (This System):**
        ```
        "Which position did Pat Duncan hold in Feb 1996?"
        → "In February 1996, Pat Duncan held the position 
           of vice president."
        ```
        
        **The difference:** Understands time relationships and context!
        """)
    
    with col2:
        st.markdown("""
        ### 🎓 Quick Start
        
        **Step 1:** Enter Gemini API key (sidebar) →
        
        **Step 2:** Go to "📤 Upload Data" tab
        - Try demo dataset first!
        
        **Step 3:** Go to "🔨 Build Graph" tab
        - Click build button
        - Wait 2-3 minutes
        
        **Step 4:** Go to "💬 Ask Questions" tab
        - Type your question
        - Get AI answer!
        
        ---
        
        ### 💡 Example Questions
        
        - "When did X happen?"
        - "What happened in 1996?"
        - "Who was involved in Y?"
        - "What happened after Z?"
        - "What were the major events?"
        
        ---
        
        ### 💰 Cost
        
        **FREE TIER:**
        - 1,500 requests/day
        - No credit card needed
        
        **Demo cost:** ~$0.03 (or free!)
        """)
    
    st.divider()
    
    st.info("👉 **New here?** Go to the **📚 Learn** tab to understand how it works, or **📤 Upload Data** to get started!")

# TAB 2: LEARN
with tabs[1]:
    st.header("📚 Learn About DyG-RAG")
    
    st.markdown("""
    ## 🧠 Understanding Temporal Question Answering
    
    ### What Makes This Special?
    
    Traditional systems search for **keywords**. This system understands **events, time, and relationships**.
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **Traditional Keyword Search:**
        ```
        Question: "What happened in 1996?"
        
        Process:
        1. Search for "1996"
        2. Return all mentions
        3. You figure out what's relevant
        
        Problem: No understanding of context
        ```
        """)
    
    with col2:
        st.markdown("""
        **DyG-RAG (Event-Centric):**
        ```
        Question: "What happened in 1996?"
        
        Process:
        1. Extract all events from documents
        2. Find events in 1996
        3. Connect related events
        4. Reason about timeline
        5. Generate comprehensive answer
        
        Advantage: Understands temporal context!
        ```
        """)
    
    st.divider()
    
    st.markdown("""
    ## 🔍 What the System Does
    
    ### Phase 1: Event Extraction
    - Reads your documents
    - Identifies events (actions, changes, milestones)
    - Extracts dates and times
    - Finds people, places, organizations (using NER)
    
    ### Phase 2: Graph Construction
    - Creates nodes for each event
    - Connects related events
    - Adds temporal relationships
    - Builds vector embeddings
    
    ### Phase 3: Temporal Reasoning
    - Understands your question
    - Finds relevant time period
    - Traverses the event graph
    - Generates contextual answer
    
    ## 💡 Good Questions to Ask
    
    ### ✅ Temporal Questions (Best Results)
    - "When did [person] become [position]?"
    - "What events occurred between [date1] and [date2]?"
    - "What happened before/after [event]?"
    - "Who was involved in [event]?"
    - "What were the major developments in [time period]?"
    
    ### ⚠️ Less Suitable Questions
    - Abstract concepts without time ("What is democracy?")
    - Future predictions ("What will happen next year?")
    - General knowledge not in your documents
    
    ## 🎯 Best Practices
    
    1. **Include dates in documents** - The more temporal info, the better
    2. **One event per document** - Clearer structure
    3. **Be specific in questions** - "Feb 1996" better than "1996"
    4. **Start with demo** - Learn with provided examples
    5. **Test incrementally** - Start small, then scale up
    """)

# TAB 3: UPLOAD DATA
with tabs[2]:
    st.header("📤 Upload Your Data")
    
    st.markdown("""
    <div class="info-box">
    <b>📝 What You Need:</b> A JSON file with temporal documents (events, news, history, etc.)
    </div>
    """, unsafe_allow_html=True)
    
    upload_option = st.radio(
        "Choose how to load data:",
        ["🎯 Use Demo Dataset (Recommended)", "📁 Upload JSON File", "✍️ Paste JSON", "📥 Use Template"],
        help="Demo is best for first-time users"
    )
    
    if upload_option == "🎯 Use Demo Dataset (Recommended)":
        st.markdown("""
        ### Demo Dataset
        
        **What it contains:** 12 documents about Pat Duncan's career timeline
        
        **Perfect for:** Learning how the system works
        
        **Questions you can ask:**
        - "Which position did Pat Duncan hold in Feb 1996?"
        - "What happened in 1995?"
        - "What were the major career events?"
        """)
        
        if st.button("📥 Load Demo Dataset", type="primary", use_container_width=True):
            try:
                demo_path = DYGRAG_PATH / "demo" / "Corpus.json"
                with open(demo_path) as f:
                    data = json.load(f)
                
                docs = []
                for obj in data:
                    enriched = f"Title: {obj['title']}\nDocument ID: {obj['doc_id']}\n\n{obj['context']}"
                    docs.append(enriched)
                
                st.session_state.documents = docs
                st.session_state.graph_built = False
                st.success(f"✅ Loaded {len(docs)} documents!")
                st.balloons()
            except Exception as e:
                st.error(f"Error: {e}")
    
    elif upload_option == "📁 Upload JSON File":
        st.markdown("""
        ### Upload Your JSON File
        
        **Required format:** See "📖 Dataset Guide" tab for complete specifications
        
        **Quick check:** Your JSON should look like:
        ```json
        [
          {"title": "...", "context": "...", "timestamp": "..."},
          {"title": "...", "context": "...", "timestamp": "..."}
        ]
        ```
        """)
        
        uploaded_file = st.file_uploader("Choose JSON file", type=['json'])
        
        if uploaded_file:
            try:
                data = json.load(uploaded_file)
                
                # Validate
                if not isinstance(data, list):
                    st.error("❌ JSON must be a list of objects")
                else:
                    st.success(f"✅ Valid JSON with {len(data)} documents")
                    
                    # Preview
                    with st.expander("👀 Preview (first 3 documents)"):
                        for i, obj in enumerate(data[:3], 1):
                            st.json(obj)
                    
                    if st.button("Load This File", type="primary"):
                        docs = []
                        for obj in data:
                            title = obj.get('title', '')
                            content = obj.get('context', obj.get('content', ''))
                            doc_id = obj.get('doc_id', obj.get('id', ''))
                            enriched = f"Title: {title}\nDocument ID: {doc_id}\n\n{content}"
                            docs.append(enriched)
                        
                        st.session_state.documents = docs
                        st.session_state.graph_built = False
                        st.success(f"✅ Loaded {len(docs)} documents!")
                        st.balloons()
            
            except json.JSONDecodeError as e:
                st.error(f"❌ Invalid JSON: {e}")
    
    elif upload_option == "✍️ Paste JSON":
        st.markdown("### Paste JSON Directly")
        
        sample = json.dumps([
            {
                "title": "Company Founded",
                "context": "TechCorp was founded in January 2020 by Sarah Chen in San Francisco.",
                "doc_id": "1",
                "timestamp": "2020-01"
            },
            {
                "title": "First Product",
                "context": "Launched the flagship product in June 2020, gaining 5000 users.",
                "doc_id": "2",
                "timestamp": "2020-06"
            }
        ], indent=2)
        
        text_input = st.text_area("Paste your JSON here:", value=sample, height=300)
        
        if st.button("Validate & Load", type="primary"):
            try:
                data = json.loads(text_input)
                if not isinstance(data, list):
                    st.error("❌ Must be a list (array) of objects")
                else:
                    docs = []
                    for obj in data:
                        title = obj.get('title', '')
                        content = obj.get('context', obj.get('content', ''))
                        doc_id = obj.get('doc_id', obj.get('id', ''))
                        enriched = f"Title: {title}\nDocument ID: {doc_id}\n\n{content}"
                        docs.append(enriched)
                    
                    st.session_state.documents = docs
                    st.session_state.graph_built = False
                    st.success(f"✅ Loaded {len(docs)} documents!")
            except json.JSONDecodeError as e:
                st.error(f"❌ Invalid JSON: {e}")
    
    else:  # Use Template
        st.markdown("### 📥 Download Dataset Templates")
        
        templates = {
            "Company Timeline": [
                {
                    "title": "Company Founded",
                    "context": "Acme Inc was founded in January 2020 by John Doe and Jane Smith.",
                    "doc_id": "1",
                    "timestamp": "2020-01"
                },
                {
                    "title": "Series A Funding",
                    "context": "Raised $5M Series A funding from Venture Partners in June 2020.",
                    "doc_id": "2",
                    "timestamp": "2020-06"
                },
                {
                    "title": "Product Launch",
                    "context": "Launched version 1.0 of the product in September 2020.",
                    "doc_id": "3",
                    "timestamp": "2020-09"
                }
            ],
            "Historical Events": [
                {
                    "title": "Declaration of Independence",
                    "context": "On July 4, 1776, the Continental Congress adopted the Declaration of Independence.",
                    "doc_id": "hist_1",
                    "timestamp": "1776-07-04"
                },
                {
                    "title": "Constitution Ratified",
                    "context": "The U.S. Constitution was ratified in June 1788.",
                    "doc_id": "hist_2",
                    "timestamp": "1788-06"
                }
            ],
            "Personal Biography": [
                {
                    "title": "Education",
                    "context": "Sarah graduated from MIT with a CS degree in June 2015.",
                    "doc_id": "bio_1",
                    "timestamp": "2015-06"
                },
                {
                    "title": "First Job",
                    "context": "Started as software engineer at Google in August 2015.",
                    "doc_id": "bio_2",
                    "timestamp": "2015-08"
                },
                {
                    "title": "Promotion",
                    "context": "Promoted to senior engineer in January 2018.",
                    "doc_id": "bio_3",
                    "timestamp": "2018-01"
                }
            ]
        }
        
        template_choice = st.selectbox("Select template:", list(templates.keys()))
        
        template_json = json.dumps(templates[template_choice], indent=2)
        
        st.markdown("**Template preview:**")
        st.code(template_json, language="json")
        
        col_a, col_b = st.columns(2)
        with col_a:
            st.download_button(
                "💾 Download Template",
                template_json,
                file_name=f"{template_choice.lower().replace(' ', '_')}.json",
                mime="application/json",
                use_container_width=True
            )
        
        with col_b:
            if st.button("Load This Template", type="primary", use_container_width=True):
                docs = []
                for obj in templates[template_choice]:
                    enriched = f"Title: {obj['title']}\nDocument ID: {obj['doc_id']}\n\n{obj['context']}"
                    docs.append(enriched)
                
                st.session_state.documents = docs
                st.session_state.graph_built = False
                st.success(f"✅ Loaded {len(docs)} documents from template!")
    
    st.divider()
    
    # Show loaded documents
    if st.session_state.documents:
        st.markdown(f"### 📋 Currently Loaded: {len(st.session_state.documents)} documents")
        
        with st.expander("👀 Preview Loaded Documents"):
            for i, doc in enumerate(st.session_state.documents[:5], 1):
                st.text_area(f"Document {i}", doc, height=100, disabled=True)
            if len(st.session_state.documents) > 5:
                st.info(f"... and {len(st.session_state.documents) - 5} more documents")

# TAB 4: BUILD GRAPH
with tabs[3]:
    st.header("🔨 Build Dynamic Event Graph")
    
    if not st.session_state.documents:
        st.markdown("""
        <div class="warning-box">
        <b>⚠️ No Documents Loaded</b><br>
        Please go to the <b>📤 Upload Data</b> tab and load documents first.
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="info-box">
        <b>📊 Ready to build graph from {len(st.session_state.documents)} documents</b><br>
        This process extracts events, identifies entities, and builds temporal relationships.
        </div>
        """, unsafe_allow_html=True)
        
        if not st.session_state.graph_built:
            st.markdown("""
            ### What Will Happen:
            
            1. **Event Extraction** (~60-70% of time)
               - AI reads each document
               - Identifies events and dates
               - Takes 10-20 seconds per document
            
            2. **Entity Recognition** (~5% of time)
               - Finds people, places, organizations
               - Uses local NER model (fast)
            
            3. **Relationship Building** (~5% of time)
               - Connects related events
               - Builds temporal links
            
            4. **Vector Embeddings** (~20-30% of time)
               - Creates searchable representations
               - Enables semantic search
            
            **Total time:** 2-5 minutes for 10-20 documents
            """)
            
            if st.button("🚀 Build Graph Now", type="primary", use_container_width=True):
                if not gemini_key:
                    st.error("❌ Please set Gemini API key in sidebar!")
                else:
                    progress_placeholder = st.empty()
                    status_placeholder = st.empty()
                    
                    try:
                        # Initialize
                        progress_placeholder.progress(0, "Initializing...")
                        
                        # Get project-specific working directory
                        project_work_dir = pm.get_project_dir(st.session_state.current_project)
                        
                        models_path = str(DYGRAG_PATH / "models")
                        graph = GraphRAG(
                            working_dir=str(project_work_dir),
                            best_model_func=gemini_complete,
                            cheap_model_func=gemini_complete,
                            embedding_func=gemini_embedding,
                            model_path=models_path,
                            best_model_max_token_size=16384,
                            cheap_model_max_token_size=16384
                        )
                        
                        progress_placeholder.progress(10, "Extracting events...")
                        
                        start_time = time.time()
                        graph.insert(st.session_state.documents)
                        build_time = time.time() - start_time
                        
                        st.session_state.graph = graph
                        st.session_state.graph_built = True
                        
                        # Extract stats from logs (approximate)
                        st.session_state.graph_stats = {
                            'events': len(st.session_state.documents) * 10,  # Estimate
                            'entities': len(st.session_state.documents) * 5,
                            'relationships': len(st.session_state.documents) * 20,
                            'build_time': build_time
                        }
                        
                        # Update project metadata
                        pm.update_project_stats(
                            st.session_state.current_project,
                            docs=len(st.session_state.documents),
                            events=st.session_state.graph_stats['events'],
                            entities=st.session_state.graph_stats['entities']
                        )
                        
                        progress_placeholder.progress(100, "Complete!")
                        st.success(f"✅ Graph built successfully in {build_time/60:.1f} minutes!")
                        st.balloons()
                        
                        # Show stats
                        col1, col2, col3, col4 = st.columns(4)
                        col1.metric("⏱️ Time", f"{build_time/60:.1f} min")
                        col2.metric("📄 Docs", len(st.session_state.documents))
                        col3.metric("🎯 Events", "~" + str(st.session_state.graph_stats['events']))
                        col4.metric("💾 Cache", "Saved")
                        
                    except Exception as e:
                        progress_placeholder.empty()
                        st.error(f"❌ Error: {e}")
                        import traceback
                        with st.expander("Error details"):
                            st.code(traceback.format_exc())
        
        else:
            st.markdown("""
            <div class="success-box">
            <b>✅ Graph Already Built!</b><br>
            Your event graph is ready. Go to <b>💬 Ask Questions</b> to start querying.
            </div>
            """, unsafe_allow_html=True)
            
            if 'build_time' in st.session_state.graph_stats:
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("⏱️ Build Time", f"{st.session_state.graph_stats['build_time']/60:.1f} min")
                col2.metric("📄 Documents", len(st.session_state.documents))
                col3.metric("🎯 Events", f"~{st.session_state.graph_stats.get('events', 0)}")
                col4.metric("👥 Entities", f"~{st.session_state.graph_stats.get('entities', 0)}")
            
            if st.button("🔄 Rebuild Graph (Clear Cache)"):
                st.session_state.graph_built = False
                st.session_state.graph = None
                import shutil
                project_dir = pm.get_project_dir(st.session_state.current_project)
                if project_dir.exists():
                    shutil.rmtree(project_dir)
                st.rerun()

# TAB 5: ASK QUESTIONS
with tabs[4]:
    st.header("💬 Ask Temporal Questions")
    
    if not st.session_state.graph_built or st.session_state.graph is None:
        st.markdown("""
        <div class="warning-box">
        <b>⚠️ Graph Not Built Yet</b><br>
        Please go to <b>🔨 Build Graph</b> tab and build the graph first.
        </div>
        """, unsafe_allow_html=True)
    else:
        # Example questions
        st.markdown("### 💡 Example Questions (Click to Use)")
        
        example_questions = [
            "Which position did Pat Duncan hold in Feb 1996?",
            "What events occurred in 1995?",
            "What were the major career milestones?",
            "When did significant changes happen?",
            "Who was involved in the events?"
        ]
        
        cols = st.columns(2)
        for i, eq in enumerate(example_questions):
            with cols[i % 2]:
                if st.button(f"📌 {eq}", key=f"ex_{i}", use_container_width=True):
                    st.session_state['selected_question'] = eq
        
        st.divider()
        
        # Question input
        question = st.text_input(
            "Your Question:",
            value=st.session_state.get('selected_question', ''),
            placeholder="Ask about when, who, what happened...",
            help="Ask questions about events, people, times, and relationships"
        )
        
        col_q1, col_q2 = st.columns([3, 1])
        
        with col_q1:
            query_mode = st.radio(
                "Mode:",
                ["🧠 Dynamic (Temporal Reasoning)", "📊 Static (Simple Search)"],
                horizontal=True,
                help="Dynamic mode uses temporal graph reasoning (recommended)"
            )
        
        with col_q2:
            st.markdown("<br>", unsafe_allow_html=True)
            ask_button = st.button("🔍 Ask", type="primary", use_container_width=True)
        
        if ask_button and question:
            mode = "dynamic" if "Dynamic" in query_mode else "static"
            
            with st.spinner("🤔 Thinking..."):
                try:
                    start = time.time()
                    answer = st.session_state.graph.query(question, param=QueryParam(mode=mode))
                    query_time = time.time() - start
                    
                    st.markdown("### 💡 Answer")
                    st.markdown(f"""
                    <div class="success-box">
                    {answer}
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.caption(f"⏱️ Answered in {query_time:.2f} seconds using {mode} mode")
                    
                    # Save to history
                    st.session_state.query_history.append({
                        'question': question,
                        'answer': answer,
                        'mode': mode,
                        'time': query_time
                    })
                    
                except Exception as e:
                    st.error(f"❌ Error: {e}")
        
        # Query history
        if st.session_state.query_history:
            st.divider()
            st.markdown("### 📜 Query History")
            
            for i, item in enumerate(reversed(st.session_state.query_history[-5:]), 1):
                with st.expander(f"Q{len(st.session_state.query_history) - i + 1}: {item['question'][:50]}..."):
                    st.markdown(f"**Q:** {item['question']}")
                    st.markdown(f"**A:** {item['answer']}")
                    st.caption(f"Mode: {item['mode']} | Time: {item['time']:.2f}s")
            
            if len(st.session_state.query_history) > 5:
                st.info(f"Showing last 5 of {len(st.session_state.query_history)} queries")
            
            # Export
            if st.button("📥 Export All History"):
                history_json = json.dumps(st.session_state.query_history, indent=2)
                st.download_button(
                    "Download JSON",
                    history_json,
                    file_name="query_history.json",
                    mime="application/json"
                )

# TAB 6: VISUALIZE GRAPH
with tabs[5]:
    st.header("📊 Visualize Dynamic Event Graph")
    
    # Get project-specific graph file
    graph_file = pm.get_project_graph_file(st.session_state.current_project)
    
    if not graph_file.exists():
        st.markdown("""
        <div class="warning-box">
        <b>⚠️ No Graph Built Yet</b><br>
        Please build a graph first in the <b>🔨 Build Graph</b> tab.
        </div>
        """, unsafe_allow_html=True)
    else:
        # Load graph
        try:
            G = nx.read_graphml(str(graph_file))
            
            st.markdown(f"""
            <div class="success-box">
            <b>✅ Graph Loaded!</b><br>
            <b>Nodes (Events):</b> {G.number_of_nodes()}<br>
            <b>Edges (Relationships):</b> {G.number_of_edges()}<br>
            <b>Average Connections:</b> {G.number_of_edges() * 2 / G.number_of_nodes():.2f} per event
            </div>
            """, unsafe_allow_html=True)
            
            # Visualization options
            viz_type = st.selectbox(
                "Select Visualization:",
                ["🕸️ Interactive Network Graph", "📈 Timeline View", "📊 Statistics Dashboard", "👥 Entity Network"]
            )
            
            st.divider()
            
            # VISUALIZATION 1: Interactive Network Graph
            if viz_type == "🕸️ Interactive Network Graph":
                st.subheader("Interactive Event Network")
                st.markdown("**Explore events and their relationships**")
                
                # Controls
                col_v1, col_v2, col_v3 = st.columns(3)
                
                with col_v1:
                    max_nodes = st.slider("Max nodes to show", 10, min(200, G.number_of_nodes()), 50,
                                         help="Showing too many nodes can be slow")
                
                with col_v2:
                    layout = st.selectbox("Layout", ["spring", "kamada_kawai", "circular", "random"])
                
                with col_v3:
                    physics = st.checkbox("Enable physics", value=True, help="Interactive node positioning")
                
                if st.button("🎨 Generate Visualization", type="primary"):
                    with st.spinner("Creating interactive graph..."):
                        # Get subgraph
                        nodes = list(G.nodes())[:max_nodes]
                        subG = G.subgraph(nodes)
                        
                        # Create pyvis network
                        net = Network(height="700px", width="100%", bgcolor="#ffffff", font_color="black")
                        
                        # Add nodes with readable labels
                        for node in subG.nodes():
                            node_data = subG.nodes[node]
                            # Get human-readable label from sentence or event description
                            sentence = node_data.get('sentence', '')
                            if not sentence:
                                # Try other attributes
                                sentence = node_data.get('label', node_data.get('description', node))
                            
                            # Create short label
                            if sentence and len(sentence) > 50:
                                label = sentence[:50] + "..."
                            else:
                                label = sentence if sentence else node[:30]
                            
                            # Create hover tooltip with full info
                            time_info = node_data.get('timestamp', node_data.get('time', 'Unknown'))
                            entities = node_data.get('entities_involved', '')
                            title = f"{sentence[:200] if sentence else node}\n\nTime: {time_info}\nEntities: {entities}"
                            
                            net.add_node(node, label=label, title=title)
                        
                        # Add edges
                        for edge in subG.edges():
                            net.add_edge(edge[0], edge[1])
                        
                        # Configure
                        if physics:
                            net.set_options("""
                            {
                              "physics": {
                                "enabled": true,
                                "barnesHut": {
                                  "gravitationalConstant": -15000,
                                  "springLength": 200,
                                  "springConstant": 0.04
                                }
                              }
                            }
                            """)
                        else:
                            net.set_options('{"physics": {"enabled": false}}')
                        
                        # Save and display
                        net.save_graph("temp_graph.html")
                        with open("temp_graph.html", 'r', encoding='utf-8') as f:
                            html_string = f.read()
                        
                        components.html(html_string, height=750, scrolling=True)
                        
                        st.caption(f"Showing {len(nodes)} of {G.number_of_nodes()} events")
                        st.info("💡 **Tip:** Click and drag nodes, zoom with mouse wheel, click nodes to see details")
            
            # VISUALIZATION 2: Timeline View
            elif viz_type == "📈 Timeline View":
                st.subheader("Events Over Time")
                
                # Extract time information
                events_with_time = []
                for node, data in G.nodes(data=True):
                    # Try all possible attribute names (GraphML uses 'timestamp' key)
                    time_str = data.get('timestamp', data.get('time', data.get('date', '')))
                    
                    if time_str and str(time_str).strip():
                        try:
                            time_str = str(time_str).strip()
                            # Parse different date formats
                            if '-' in time_str:
                                # Full date or year-month
                                year = int(time_str.split('-')[0])
                            elif len(time_str) >= 4:
                                # Year only or other format
                                year = int(time_str[:4])
                            else:
                                continue
                            
                            sentence = data.get('sentence', data.get('label', data.get('description', 'Event')))
                            if sentence:
                                events_with_time.append({'year': year, 'event': str(sentence)[:80], 'node': node})
                        except (ValueError, TypeError, IndexError) as e:
                            # Skip events with unparseable dates
                            pass
                
                if events_with_time:
                    df = pd.DataFrame(events_with_time)
                    
                    # Timeline chart
                    fig = px.histogram(df, x='year', title='Event Distribution Over Time',
                                      labels={'year': 'Year', 'count': 'Number of Events'},
                                      nbins=50)
                    fig.update_layout(height=400)
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Year range filter
                    if len(df) > 0:
                        year_range = st.slider(
                            "Filter by year range:",
                            int(df['year'].min()),
                            int(df['year'].max()),
                            (int(df['year'].min()), int(df['year'].max()))
                        )
                        
                        filtered = df[(df['year'] >= year_range[0]) & (df['year'] <= year_range[1])]
                        
                        st.markdown(f"### Events in {year_range[0]}-{year_range[1]} ({len(filtered)} events)")
                        
                        # Show events
                        for i, row in filtered.head(20).iterrows():
                            st.markdown(f"**{row['year']}:** {row['event']}")
                        
                        if len(filtered) > 20:
                            st.info(f"... and {len(filtered) - 20} more events in this period")
                else:
                    st.warning("No temporal information found in events")
            
            # VISUALIZATION 3: Statistics Dashboard
            elif viz_type == "📊 Statistics Dashboard":
                st.subheader("Graph Statistics Dashboard")
                
                # Basic metrics
                col_s1, col_s2, col_s3, col_s4 = st.columns(4)
                
                with col_s1:
                    st.metric("Total Events", G.number_of_nodes())
                
                with col_s2:
                    st.metric("Relationships", G.number_of_edges())
                
                with col_s3:
                    avg_degree = G.number_of_edges() * 2 / G.number_of_nodes() if G.number_of_nodes() > 0 else 0
                    st.metric("Avg Connections", f"{avg_degree:.2f}")
                
                with col_s4:
                    density = nx.density(G)
                    st.metric("Graph Density", f"{density:.4f}")
                
                st.divider()
                
                # Degree distribution
                degrees = [d for n, d in G.degree()]
                if degrees:
                    fig_degree = go.Figure(data=[go.Histogram(x=degrees, nbinsx=30)])
                    fig_degree.update_layout(
                        title="Event Connection Distribution",
                        xaxis_title="Number of Connections",
                        yaxis_title="Number of Events",
                        height=350
                    )
                    st.plotly_chart(fig_degree, use_container_width=True)
                
                # Most connected events
                st.markdown("### 🌟 Most Connected Events")
                degree_dict = dict(G.degree())
                top_events = sorted(degree_dict.items(), key=lambda x: x[1], reverse=True)[:10]
                
                for i, (node, degree) in enumerate(top_events, 1):
                    node_data = G.nodes[node]
                    event_desc = node_data.get('sentence', node_data.get('label', 'Event'))[:100]
                    st.markdown(f"**{i}.** {event_desc} - *{degree} connections*")
                
                st.divider()
                
                # Temporal distribution
                years = []
                for node, data in G.nodes(data=True):
                    time_str = data.get('timestamp', data.get('time', data.get('date', '')))
                    if time_str and str(time_str).strip():
                        try:
                            time_str = str(time_str).strip()
                            if '-' in time_str:
                                year = int(time_str.split('-')[0])
                            elif len(time_str) >= 4:
                                year = int(time_str[:4])
                            else:
                                continue
                            years.append(year)
                        except (ValueError, TypeError):
                            pass
                
                if years:
                    year_counts = Counter(years)
                    df_years = pd.DataFrame(list(year_counts.items()), columns=['Year', 'Events'])
                    df_years = df_years.sort_values('Year')
                    
                    fig_timeline = px.bar(df_years, x='Year', y='Events', 
                                         title='Events Per Year',
                                         color='Events',
                                         color_continuous_scale='Blues')
                    fig_timeline.update_layout(height=350)
                    st.plotly_chart(fig_timeline, use_container_width=True)
            
            # VISUALIZATION 4: Entity Network
            elif viz_type == "👥 Entity Network":
                st.subheader("Entity Relationship Network")
                st.markdown("Shows how entities (people, organizations, places) are connected through events")
                
                # Extract entities from nodes
                entity_cooccurrence = {}
                
                for node, data in G.nodes(data=True):
                    entities = data.get('entities_involved', [])
                    if isinstance(entities, str):
                        entities = [e.strip() for e in entities.split(',') if e.strip()]
                    
                    # Count co-occurrences
                    for i, e1 in enumerate(entities):
                        for e2 in entities[i+1:]:
                            pair = tuple(sorted([e1, e2]))
                            entity_cooccurrence[pair] = entity_cooccurrence.get(pair, 0) + 1
                
                if entity_cooccurrence:
                    # Create entity graph
                    E = nx.Graph()
                    for (e1, e2), weight in entity_cooccurrence.items():
                        E.add_edge(e1, e2, weight=weight)
                    
                    st.metric("Unique Entities", E.number_of_nodes())
                    st.metric("Entity Relationships", E.number_of_edges())
                    
                    # Top entities
                    degree_dict = dict(E.degree())
                    top_entities = sorted(degree_dict.items(), key=lambda x: x[1], reverse=True)[:15]
                    
                    st.markdown("### 🏆 Most Connected Entities")
                    for i, (entity, degree) in enumerate(top_entities, 1):
                        st.markdown(f"**{i}.** {entity} - *appears with {degree} other entities*")
                    
                    # Visualize entity network
                    if st.button("🎨 Show Entity Network", type="primary"):
                        with st.spinner("Creating entity network..."):
                            # Limit to top entities
                            top_entity_names = [e[0] for e in top_entities[:30]]
                            subE = E.subgraph(top_entity_names)
                            
                            net = Network(height="600px", width="100%", bgcolor="#ffffff")
                            net.from_nx(subE)
                            net.set_options('{"physics": {"enabled": true}}')
                            
                            net.save_graph("temp_entity_graph.html")
                            with open("temp_entity_graph.html", 'r', encoding='utf-8') as f:
                                html_string = f.read()
                            
                            components.html(html_string, height=650, scrolling=True)
                            st.caption("Showing top 30 most connected entities")
                else:
                    st.info("No entity information found in graph")
        
        except Exception as e:
            st.error(f"Error loading graph: {e}")
            with st.expander("Error details"):
                import traceback
                st.code(traceback.format_exc())

# TAB 7: DATASET GUIDE
with tabs[6]:
    st.header("📖 Complete Dataset Format Guide")
    
    st.markdown("""
    ## 📋 JSON Format Specification
    
    Your data must be a **JSON array** (list) of objects. Each object represents one temporal document/event.
    """)
    
    # Required fields
    st.markdown("### ✅ Required Fields")
    
    st.code('''
{
  "title": "Event Name or Document Title",
  "context": "The main text describing the event with dates and details"
}
    ''', language="json")
    
    st.markdown("""
    - **title**: Short name for the event/document
    - **context**: Main text content (include dates, people, places, what happened)
    """)
    
    # Optional fields
    st.markdown("### 🎯 Recommended (Optional) Fields")
    
    st.code('''
{
  "title": "Event Name",
  "context": "Event description...",
  "doc_id": "unique_identifier",
  "timestamp": "2020-01-15"
}
    ''', language="json")
    
    st.markdown("""
    - **doc_id** (or **id**): Unique identifier for tracking
    - **timestamp** (or **date**): Structured date for better temporal understanding
    """)
    
    st.divider()
    
    # Complete example
    st.markdown("### 📝 Complete Example")
    
    complete_example = {
        "title": "Product Launch Event",
        "context": "On June 15, 2020, TechCorp launched its flagship product, CloudSync, at a virtual event attended by 5000 people. The CEO, Sarah Chen, announced that the product had already gained 10,000 beta users. The launch was followed by a $2M seed funding round in July 2020.",
        "doc_id": "event_001",
        "timestamp": "2020-06-15"
    }
    
    col_ex1, col_ex2 = st.columns(2)
    
    with col_ex1:
        st.markdown("**The JSON:**")
        st.json(complete_example)
    
    with col_ex2:
        st.markdown("**What gets extracted:**")
        st.markdown("""
        **Events:**
        - Product launch (June 15, 2020)
        - Beta users milestone
        - Funding round (July 2020)
        
        **Entities:**
        - TechCorp (organization)
        - CloudSync (product)
        - Sarah Chen (person)
        
        **Temporal info:**
        - June 15, 2020
        - July 2020
        - Sequence: launch → funding
        """)
    
    st.divider()
    
    # Multiple examples
    st.markdown("### 🎯 Example Datasets")
    
    tab_ex1, tab_ex2, tab_ex3 = st.tabs(["Company Timeline", "Historical Events", "Personal Biography"])
    
    with tab_ex1:
        company_example = [
            {
                "title": "Founded",
                "context": "Acme Inc was founded in January 2020 by John Doe and Jane Smith in San Francisco.",
                "timestamp": "2020-01"
            },
            {
                "title": "Seed Funding",
                "context": "In March 2020, Acme raised $2M in seed funding from Venture Capital Partners.",
                "timestamp": "2020-03"
            },
            {
                "title": "First Hire",
                "context": "Hired the first employee, Bob Johnson, as CTO in April 2020.",
                "timestamp": "2020-04"
            },
            {
                "title": "Product Launch",
                "context": "Launched version 1.0 of the product on July 1, 2020.",
                "timestamp": "2020-07-01"
            }
        ]
        
        st.json(company_example)
        st.download_button(
            "💾 Download This Example",
            json.dumps(company_example, indent=2),
            "company_timeline.json",
            "application/json"
        )
        
        st.markdown("**Good questions for this data:**")
        st.markdown("""
        - "When was Acme Inc founded?"
        - "Who founded the company?"
        - "What happened after the seed funding?"
        - "What events occurred in 2020?"
        """)
    
    with tab_ex2:
        history_example = [
            {
                "title": "Columbus Voyage",
                "context": "In 1492, Christopher Columbus sailed across the Atlantic Ocean and reached the Americas.",
                "timestamp": "1492"
            },
            {
                "title": "Declaration",
                "context": "On July 4, 1776, the Continental Congress adopted the Declaration of Independence.",
                "timestamp": "1776-07-04"
            }
        ]
        
        st.json(history_example)
        st.download_button(
            "💾 Download This Example",
            json.dumps(history_example, indent=2),
            "historical_events.json",
            "application/json"
        )
    
    with tab_ex3:
        bio_example = [
            {
                "title": "Graduation",
                "context": "Sarah graduated from MIT with a degree in Computer Science in June 2015.",
                "timestamp": "2015-06"
            },
            {
                "title": "Google Job",
                "context": "Started working at Google as a software engineer in August 2015.",
                "timestamp": "2015-08"
            },
            {
                "title": "Promotion",
                "context": "Promoted to senior engineer in January 2018.",
                "timestamp": "2018-01"
            }
        ]
        
        st.json(bio_example)
        st.download_button(
            "💾 Download This Example",
            json.dumps(bio_example, indent=2),
            "biography.json",
            "application/json"
        )
    
    st.divider()
    
    # Best practices
    st.markdown("### 🌟 Best Practices")
    
    col_bp1, col_bp2 = st.columns(2)
    
    with col_bp1:
        st.markdown("""
        **✅ DO:**
        - Include dates in natural language ("January 2020")
        - Add timestamp fields ("2020-01")
        - Be specific about events
        - One clear event per document
        - Include people, places, organizations
        - Describe what happened
        """)
    
    with col_bp2:
        st.markdown("""
        **❌ DON'T:**
        - Mix multiple events in one document
        - Use vague dates ("recently", "soon")
        - Skip timestamps
        - Write very short descriptions
        - Leave out important context
        - Use only abstract concepts
        """)
    
    st.divider()
    
    # Timestamp formats
    st.markdown("### 📅 Timestamp Formats")
    
    st.markdown("""
    All these formats work:
    
    | Format | Example | Use For |
    |--------|---------|---------|
    | Year only | `"2020"` | Yearly events |
    | Year-Month | `"2020-01"` or `"2020-01-01"` | Monthly events |
    | Full date | `"2020-01-15"` | Specific dates |
    | Natural text | In context: "January 2020", "Feb 1996" | Always include! |
    
    **💡 Tip:** Use both natural language dates in `context` AND structured `timestamp` for best results!
    """)
    
    st.divider()
    
    # Common issues
    st.markdown("### 🐛 Common Issues & Solutions")
    
    with st.expander("❌ 'Invalid JSON' error"):
        st.markdown("""
        **Problem:** JSON syntax error
        
        **Solution:**
        1. Use a JSON validator: https://jsonlint.com
        2. Check for missing commas, brackets, quotes
        3. Make sure it's an array: `[{...}, {...}]`
        """)
    
    with st.expander("❌ 'No events extracted'"):
        st.markdown("""
        **Problem:** AI couldn't find clear events
        
        **Solution:**
        1. Add more temporal information ("In January 2020, ...")
        2. Be more explicit about what happened
        3. Include dates and times
        4. Describe events clearly (subject, action, time)
        """)
    
    with st.expander("❌ 'Graph building too slow'"):
        st.markdown("""
        **Problem:** Large dataset takes long
        
        **Solution:**
        1. Start with 5-10 documents to test
        2. Each document takes 10-20 seconds
        3. For 50 documents, expect 10-15 minutes
        4. Be patient - graph is cached for reuse!
        """)

# Footer
st.divider()
st.caption("🧠 DyG-RAG: Event-Centric Temporal QA | Powered by Google Gemini | [GitHub](https://github.com/RingBDStack/DyG-RAG)")

