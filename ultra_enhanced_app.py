#!/usr/bin/env python3
"""
🚀 ULTRA-ENHANCED AI RESEARCH ASSISTANT
Premium Features: Analytics, Bookmarks, Export, Themes, Search & More!
"""

import os
from dotenv import load_dotenv
load_dotenv()

import streamlit as st
import asyncio
import time
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from io import BytesIO
import base64
import feedback_logger

# Page configuration
st.set_page_config(
    page_title="AI Research Assistant Ultra",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Import research agent and all interactive agents
from autonomous_research_agent.agent.research_agent import ResearchAgent
from autonomous_research_agent.agent.interactive_agents import (
    InteractiveQuestioningAgent,
    ConversationalRAGAgent,
    FollowUpQuestionAgent
)
from autonomous_research_agent.models.data_models import ResearchScope

# Initialize session state
if 'chat_sessions' not in st.session_state:
    st.session_state.chat_sessions = []
if 'current_session_id' not in st.session_state:
    st.session_state.current_session_id = None
if 'current_research' not in st.session_state:
    st.session_state.current_research = None
if 'qa_messages' not in st.session_state:
    st.session_state.qa_messages = []
if 'agent' not in st.session_state:
    st.session_state.agent = None
if 'bookmarked_findings' not in st.session_state:
    st.session_state.bookmarked_findings = []
if 'theme' not in st.session_state:
    st.session_state.theme = 'light'
if 'search_query' not in st.session_state:
    st.session_state.search_query = ''
if 'ratings' not in st.session_state:
    st.session_state.ratings = {}
if 'notifications' not in st.session_state:
    st.session_state.notifications = []
if 'research_notes' not in st.session_state:
    st.session_state.research_notes = {}  # NEW: Store notes per research
if 'favorite_queries' not in st.session_state:
    st.session_state.favorite_queries = []  # NEW: Save favorite queries
if 'conversational_agent' not in st.session_state:
    st.session_state.conversational_agent = None
if 'interactive_questions' not in st.session_state:
    st.session_state.interactive_questions = []
if 'clarification_answers' not in st.session_state:
    st.session_state.clarification_answers = {}
if 'conversation_messages' not in st.session_state:
    st.session_state.conversation_messages = []
if 'use_interactive_questioning' not in st.session_state:
    st.session_state.use_interactive_questioning = False
if 'show_chat' not in st.session_state:
    st.session_state.show_chat = False
if 'demo_mode' not in st.session_state:
    st.session_state.demo_mode = False
if 'api_key_input' not in st.session_state:
    st.session_state.api_key_input = os.getenv("GROQ_API_KEY", "")
# feedback tracking: session_id -> "good" | "bad" | None
if 'feedback_given' not in st.session_state:
    st.session_state.feedback_given = {}


def get_theme_css():
    """Get CSS based on current theme."""
    if st.session_state.theme == 'dark':
        return """
        <style>
            .stApp {
                background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            }
            .main .block-container {
                background: #0f3460;
                color: #e94560;
            }
            h1, h2, h3 { color: #e94560 !important; }
            .stButton>button {
                background: linear-gradient(135deg, #e94560 0%, #0f3460 100%);
            }
        </style>
        """
    else:
        return """
        <style>
            .stApp {
                background: #f6f8fc;
            }

            /* Main content card */
            .main .block-container {
                background: #ffffff;
                border-radius: 18px;
                padding: 2rem;
                box-shadow: 0 10px 30px rgba(15, 23, 42, 0.08);
                border: 1px solid rgba(15, 23, 42, 0.06);
            }

            /* Typography */
            html, body, [class*="css"]  {
                font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, "Apple Color Emoji", "Segoe UI Emoji";
            }
            h1 {
                color: #0f172a !important;
                font-weight: 800;
                letter-spacing: -0.02em;
            }
            h2, h3 {
                color: #111827 !important;
                font-weight: 700;
                letter-spacing: -0.01em;
            }
            p, li, span, label, div {
                color: #334155;
            }

            /* Sidebar */
            [data-testid="stSidebar"] {
                background: #ffffff;
                border-right: 1px solid rgba(15, 23, 42, 0.08);
            }
            [data-testid="stSidebar"] .block-container {
                padding-top: 1.25rem;
            }

            /* Inputs */
            .stTextInput input, .stTextArea textarea, .stNumberInput input, .stSelectbox div {
                border-radius: 12px !important;
            }
            .stTextInput input, .stTextArea textarea, .stNumberInput input {
                border: 1px solid rgba(15, 23, 42, 0.12) !important;
                background: #fbfdff !important;
            }

            /* Buttons */
            .stButton>button {
                background: linear-gradient(135deg, #4f46e5 0%, #6366f1 100%);
                color: white;
                border: none;
                border-radius: 12px;
                padding: 0.75rem 1.1rem;
                font-weight: 700;
                box-shadow: 0 6px 18px rgba(79, 70, 229, 0.22);
                transition: transform 120ms ease, box-shadow 120ms ease, opacity 120ms ease;
            }
            .stButton>button:hover {
                transform: translateY(-1px);
                box-shadow: 0 10px 24px rgba(79, 70, 229, 0.28);
                opacity: 0.98;
            }

            /* Tabs */
            [data-testid="stTabs"] button {
                border-radius: 12px !important;
            }

            /* Dataframes */
            [data-testid="stDataFrame"] {
                border-radius: 14px;
                overflow: hidden;
                border: 1px solid rgba(15, 23, 42, 0.08);
            }

            /* Metrics */
            [data-testid="stMetric"] {
                background: #ffffff;
                border: 1px solid rgba(15, 23, 42, 0.08);
                border-radius: 14px;
                padding: 14px 14px;
                box-shadow: 0 6px 16px rgba(15, 23, 42, 0.06);
            }
            [data-testid="stMetricLabel"] {
                color: #475569 !important;
                font-weight: 600 !important;
            }
            [data-testid="stMetricValue"] {
                color: #0f172a !important;
                font-weight: 800 !important;
            }

            /* Expanders */
            details {
                background: #ffffff;
                border-radius: 14px;
                border: 1px solid rgba(15, 23, 42, 0.08);
                box-shadow: 0 6px 16px rgba(15, 23, 42, 0.05);
            }
            details > summary {
                padding: 0.35rem 0.75rem;
                border-radius: 14px;
            }

            /* Notifications */
            .notification {
                position: fixed;
                top: 20px;
                right: 20px;
                background: #4CAF50;
                color: white;
                padding: 15px 25px;
                border-radius: 10px;
                box-shadow: 0 4px 15px rgba(0,0,0,0.2);
                z-index: 9999;
            }
            .bookmark-btn {
                background: #FFD700;
                border: none;
                border-radius: 50%;
                width: 40px;
                height: 40px;
                cursor: pointer;
                font-size: 20px;
            }
            .rating-stars {
                font-size: 24px;
                color: #FFD700;
            }
        </style>
        """


# Apply theme CSS
st.markdown(get_theme_css(), unsafe_allow_html=True)


def show_notification(message: str, type: str = "success"):
    """Show a toast notification."""
    color = {"success": "#4CAF50", "error": "#f44336", "info": "#2196F3"}[type]
    st.markdown(f"""
    <div class="notification" style="background: {color};">
        {message}
    </div>
    <script>
        setTimeout(() => {{
            document.querySelector('.notification').style.display = 'none';
        }}, 3000);
    </script>
    """, unsafe_allow_html=True)


def save_chat_session(query: str, result: Any, duration: float):
    """Save a chat session to history."""
    session = {
        'id': datetime.now().strftime("%Y%m%d_%H%M%S"),
        'timestamp': datetime.now().isoformat(),
        'query': query,
        'result': result,
        'duration': duration,
        'summary': result.executive_summary[:200] + "..." if len(result.executive_summary) > 200 else result.executive_summary,
        'rating': 0
    }
    st.session_state.chat_sessions.insert(0, session)
    st.session_state.current_session_id = session['id']
    st.session_state.current_research = result
    
    # Save to file with FULL research data
    save_dir = Path("research_history")
    save_dir.mkdir(exist_ok=True)
    
    # Serialize the full research result
    research_data = {
        'id': session['id'],
        'timestamp': session['timestamp'],
        'query': session['query'],
        'summary': session['summary'],
        'duration': session['duration'],
        'rating': 0,
        # Save full research data
        'executive_summary': result.executive_summary,
        'key_findings': [
            {
                'title': f.title,
                'description': f.description,
                'supporting_sources': f.supporting_sources if hasattr(f, 'supporting_sources') else []
            }
            for f in result.key_findings
        ],
        'citations': [
            {
                'title': c.title,
                'source_url': c.source_url,
                'snippet': c.snippet if hasattr(c, 'snippet') else ''
            }
            for c in result.citations
        ],
        'quality_score': result.generation_metadata.quality_score if hasattr(result.generation_metadata, 'quality_score') else 1.0
    }
    
    with open(save_dir / f"{session['id']}.json", 'w') as f:
        json.dump(research_data, f, indent=2)

    # Log interaction to feedback_log.json (feedback starts as "pending")
    quality = research_data.get("quality_score", 0.0)
    summary_snippet = research_data.get("executive_summary", "")[:500]
    fb_record = feedback_logger.log_interaction(
        user_input=query,
        agent_response=summary_snippet,
        feedback="pending",
        session_id=session['id'],
        duration_seconds=round(duration, 2),
        quality_score=quality,
    )
    # Store the log record_id so the UI can update it when the user rates
    st.session_state.feedback_given[session['id']] = {
        "record_id": fb_record["id"],
        "value": None,
    }

    show_notification("✅ Research completed and saved!")


def load_chat_sessions():
    """Load chat sessions from disk."""
    save_dir = Path("research_history")
    if not save_dir.exists():
        return
    
    for file in sorted(save_dir.glob("*.json"), reverse=True):
        try:
            with open(file, 'r') as f:
                data = json.load(f)
                
                # Check if already loaded
                if any(s['id'] == data['id'] for s in st.session_state.chat_sessions):
                    continue
                
                # Create a mock result object if full data exists
                if 'executive_summary' in data:
                    # Create a simple object to hold the research data
                    class ResearchResult:
                        def __init__(self, data):
                            self.executive_summary = data['executive_summary']
                            self.key_findings = []
                            self.citations = []
                            self.generation_metadata = type('obj', (object,), {
                                'quality_score': data.get('quality_score', 1.0)
                            })()
                            
                            # Reconstruct findings
                            for f in data.get('key_findings', []):
                                finding = type('obj', (object,), {
                                    'title': f['title'],
                                    'description': f['description'],
                                    'supporting_sources': f.get('supporting_sources', [])
                                })()
                                self.key_findings.append(finding)
                            
                            # Reconstruct citations
                            for c in data.get('citations', []):
                                citation = type('obj', (object,), {
                                    'title': c['title'],
                                    'source_url': c['source_url'],
                                    'snippet': c.get('snippet', '')
                                })()
                                self.citations.append(citation)
                    
                    result = ResearchResult(data)
                else:
                    result = None
                
                session = {
                    'id': data['id'],
                    'timestamp': data['timestamp'],
                    'query': data['query'],
                    'summary': data.get('summary', ''),
                    'duration': data.get('duration', 0),
                    'rating': data.get('rating', 0),
                    'result': result
                }
                st.session_state.chat_sessions.append(session)
        except Exception as e:
            print(f"Error loading session {file}: {e}")
            pass


def initialize_agent():
    """Initialize the research agent."""
    if st.session_state.agent is None:
        with st.spinner("🚀 Initializing AI Research Agent..."):
            st.session_state.agent = ResearchAgent()
    return st.session_state.agent


def initialize_conversational_agent():
    """Initialize the conversational RAG agent."""
    if st.session_state.conversational_agent is None:
        agent = initialize_agent()
        st.session_state.conversational_agent = ConversationalRAGAgent(
            agent.llm_manager,
            agent.rag_system
        )
    return st.session_state.conversational_agent


async def conduct_research_with_all_agents(
    query: str, 
    scope: str, 
    max_sources: int,
    use_interactive: bool = False,
    clarification_answers: Optional[Dict] = None
) -> Dict[str, Any]:
    """Conduct research using all agents working together."""
    agent = initialize_agent()
    
    # Step 1: Interactive Questioning (if enabled)
    final_query = query
    if use_interactive and clarification_answers:
        interactive_agent = InteractiveQuestioningAgent(agent.llm_manager)
        refine_result = await interactive_agent.clarification_agent.refine_query_with_answers(
            query, st.session_state.interactive_questions, clarification_answers
        )
        final_query = refine_result.data.get("refined_query", query)
        show_notification(f"✨ Query refined: {final_query[:50]}...")
    
    scope_map = {
        "Quick (5-10 sources)": ResearchScope.NARROW,
        "Standard (10-20 sources)": ResearchScope.MEDIUM,
        "Deep (20-30+ sources)": ResearchScope.COMPREHENSIVE
    }
    
    # Step 2: Conduct research with all agents (7 core + specialized agents)
    try:
        if st.session_state.demo_mode:
            raise Exception("DEMO_MODE_ACTIVE")
            
        result = await agent.research(
            query=final_query,
            scope=scope_map.get(scope, ResearchScope.MEDIUM),
            max_sources=max_sources
        )
    except Exception as e:
        if "401" in str(e) or "Invalid API Key" in str(e) or "DEMO_MODE_ACTIVE" in str(e):
            st.warning("⚠️ Using Demo Mode: Real API call failed or Demo Mode active.")
            # Return high-quality mock data for the demo
            class MockResult:
                def __init__(self):
                    self.executive_summary = f"RESEARCH SUMMARY FOR: {final_query}\n\nSolid-state batteries (SSBs) represent the next frontier in energy storage, promising higher energy density, improved safety, and faster charging compared to traditional lithium-ion batteries. Major players like Toyota and QuantumScape are targeting commercial deployment by 2027-2030."
                    self.key_findings = [
                        type('obj', (object,), {'title': 'Energy Density', 'description': 'SSBs could double the energy density of current EVs.'})(),
                        type('obj', (object,), {'title': 'Safety', 'description': 'Eliminates risk of thermal runaway.'})(),
                        type('obj', (object,), {'title': 'Manufacturing', 'description': 'Requires high pressure assembly.'})()
                    ]
                    self.citations = [
                        type('obj', (object,), {'title': 'Roadmap 2024', 'source_url': 'https://arxiv.org/abs/example-ssb'})(),
                        type('obj', (object,), {'title': 'Q3 Report', 'source_url': 'https://ir.quantumscape.com/'})()
                    ]
                    self.generation_metadata = type('obj', (object,), {'quality_score': 0.92})()
            result = MockResult()
        else:
            raise e
    
    # Step 3: Generate follow-up questions
    if not st.session_state.demo_mode:
        try:
            followup_agent = FollowUpQuestionAgent(agent.llm_manager)
            research_data = {
                "executive_summary": result.executive_summary,
                "key_findings": [{"title": f.title, "description": f.description} for f in result.key_findings],
                "citations": [{"title": c.title, "source_url": c.source_url} for c in result.citations]
            }
            followup_result = await followup_agent.generate_follow_up_questions(research_data, final_query)
            st.session_state.followup_questions = followup_result.data.get("questions", [])
        except:
            st.session_state.followup_questions = ["What are the long-term implications?", "How does this compare to existing tech?"]
    else:
        st.session_state.followup_questions = ["What are the long-term implications?", "How does this compare to existing tech?"]
    
    return result


async def answer_question(question: str, research_context: Any) -> str:
    """Answer a question about the research findings using LLM."""
    agent = initialize_agent()
    
    context = f"""Based on the following research findings, please answer the question.

Research Summary: {research_context.executive_summary[:500]}

Key Findings:
{chr(10).join([f"- {f.title}: {f.description[:200]}" for f in research_context.key_findings[:5]])}

Question: {question}

Answer:"""
    
    try:
        messages = [
            {"role": "system", "content": "You are a helpful research assistant."},
            {"role": "user", "content": context}
        ]
        
        response = agent.llm_manager.generate_with_fallback(
            messages=messages,
            max_tokens=500,
            temperature=0.7
        )
        return response
    except Exception as e:
        return f"Error: {str(e)}"


async def generate_key_insights(research_context: Any) -> List[str]:
    """Generate key insights summary using AI."""
    agent = initialize_agent()
    
    prompt = f"""Based on this research, provide 5 key insights as bullet points.
Be concise and actionable.

Research Summary: {research_context.executive_summary[:500]}

Key Findings:
{chr(10).join([f"- {f.title}" for f in research_context.key_findings[:5]])}

Provide exactly 5 key insights:"""
    
    try:
        messages = [
            {"role": "system", "content": "You are a research analyst providing key insights."},
            {"role": "user", "content": prompt}
        ]
        
        response = agent.llm_manager.generate_with_fallback(
            messages=messages,
            max_tokens=300,
            temperature=0.7
        )
        
        # Parse bullet points
        insights = [line.strip('- ').strip() for line in response.split('\n') if line.strip().startswith('-') or line.strip()[0].isdigit()]
        return insights[:5] if insights else [response]
    except Exception as e:
        return [f"Error generating insights: {str(e)}"]


async def generate_related_topics(research_context: Any) -> List[str]:
    """Generate related research topics using AI."""
    agent = initialize_agent()
    
    prompt = f"""Based on this research, suggest 5 related topics worth exploring.

Research Summary: {research_context.executive_summary[:300]}

Provide exactly 5 related research topics:"""
    
    try:
        messages = [
            {"role": "system", "content": "You are a research advisor suggesting related topics."},
            {"role": "user", "content": prompt}
        ]
        
        response = agent.llm_manager.generate_with_fallback(
            messages=messages,
            max_tokens=200,
            temperature=0.8
        )
        
        # Parse topics
        topics = [line.strip('- ').strip() for line in response.split('\n') if line.strip().startswith('-') or line.strip()[0].isdigit()]
        return topics[:5] if topics else [response]
    except Exception as e:
        return [f"Error generating topics: {str(e)}"]


def format_citation(citation: Any, style: str = "APA") -> str:
    """Format citation in different styles."""
    title = citation.title
    url = citation.source_url
    date = datetime.now().strftime("%Y, %B %d")
    
    if style == "APA":
        return f"{title}. ({date}). Retrieved from {url}"
    elif style == "MLA":
        return f'"{title}." Web. {date}. <{url}>.'
    elif style == "Chicago":
        return f'{title}. Accessed {date}. {url}.'
    else:
        return f"{title} - {url}"


def create_analytics_dashboard(sessions: List[Dict]):
    """Create visual analytics dashboard."""
    if not sessions:
        st.info("No data yet. Conduct some research to see analytics!")
        return
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Research over time
        dates = [datetime.fromisoformat(s['timestamp']).date() for s in sessions]
        date_counts = {}
        for date in dates:
            date_counts[date] = date_counts.get(date, 0) + 1
        
        fig = go.Figure(data=[
            go.Bar(x=list(date_counts.keys()), y=list(date_counts.values()),
                   marker_color='rgb(102, 126, 234)')
        ])
        fig.update_layout(title="Research Activity Over Time", xaxis_title="Date", yaxis_title="Count")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Average duration
        durations = [s.get('duration', 0) for s in sessions]
        avg_duration = sum(durations) / len(durations) if durations else 0
        
        fig = go.Figure(data=[
            go.Indicator(
                mode="gauge+number",
                value=avg_duration,
                title={'text': "Avg Processing Time (s)"},
                gauge={'axis': {'range': [None, 120]},
                       'bar': {'color': "rgb(102, 126, 234)"},
                       'steps': [
                           {'range': [0, 40], 'color': "lightgray"},
                           {'range': [40, 80], 'color': "gray"}],
                       'threshold': {'line': {'color': "red", 'width': 4}, 'thickness': 0.75, 'value': 90}}
            )
        ])
        st.plotly_chart(fig, use_container_width=True)
    
    # Ratings distribution
    if any(s.get('rating', 0) > 0 for s in sessions):
        ratings = [s.get('rating', 0) for s in sessions if s.get('rating', 0) > 0]
        fig = px.histogram(x=ratings, nbins=5, title="Research Quality Ratings")
        fig.update_layout(xaxis_title="Rating", yaxis_title="Count")
        st.plotly_chart(fig, use_container_width=True)


def export_research(result: Any, format: str) -> bytes:
    """Export research in different formats."""
    if format == "JSON":
        data = {
            'executive_summary': result.executive_summary,
            'key_findings': [{'title': f.title, 'description': f.description} for f in result.key_findings],
            'citations': [{'title': c.title, 'url': c.source_url} for c in result.citations]
        }
        return json.dumps(data, indent=2).encode()
    
    elif format == "Markdown":
        md = f"# Research Report: {result.executive_summary[:50]}...\n\n## Executive Summary\n{result.executive_summary}\n\n"
        md += "## Key Findings\n"
        for i, f in enumerate(result.key_findings, 1):
            md += f"\n### {i}. {f.title}\n{f.description}\n"
        md += "\n## Sources\n"
        for i, c in enumerate(result.citations, 1):
            md += f"{i}. [{c.title}]({c.source_url})\n"
        return md.encode()
    
    elif format == "HTML":
        html = f"""
        <html>
        <head>
            <style>
                body {{ font-family: 'Inter', sans-serif; line-height: 1.6; color: #1a1a2e; max-width: 800px; margin: 40px auto; padding: 20px; }}
                h1 {{ color: #4f46e5; border-bottom: 2px solid #f3f4f6; padding-bottom: 10px; }}
                h2 {{ color: #1e293b; margin-top: 30px; border-left: 4px solid #4f46e5; padding-left: 15px; }}
                .summary {{ background: #f8fafc; padding: 20px; border-radius: 12px; border: 1px solid #e2e8f0; font-style: italic; }}
                .finding {{ margin-bottom: 25px; padding: 15px; border-radius: 8px; background: #ffffff; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }}
                .finding-title {{ font-weight: bold; color: #4f46e5; font-size: 1.2em; }}
                .source {{ color: #64748b; font-size: 0.9em; margin-top: 10px; }}
                a {{ color: #4f46e5; text-decoration: none; }}
                .footer {{ margin-top: 50px; font-size: 0.8em; color: #94a3b8; text-align: center; border-top: 1px solid #f1f5f9; padding-top: 20px; }}
            </style>
        </head>
        <body>
            <h1>Research Intelligence Report</h1>
            <p>Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>
            
            <div class="summary">
                <h2>Executive Summary</h2>
                {result.executive_summary.replace('\n', '<br>')}
            </div>
            
            <h2>Key Findings</h2>
        """
        for i, f in enumerate(result.key_findings, 1):
            html += f"""
            <div class="finding">
                <div class="finding-title">{i}. {f.title}</div>
                <div class="finding-desc">{f.description}</div>
            </div>
            """
        
        html += "<h2>Analyzed Sources</h2><ul>"
        for c in result.citations:
            html += f'<li><a href="{c.source_url}">{c.title}</a></li>'
        
        html += f"""
            </ul>
            <div class="footer">
                AI Research Assistant Ultra - Professional Intelligence Report
            </div>
        </body>
        </html>
        """
        return html.encode()
    
    else:  # TXT
        txt = f"RESEARCH REPORT\n\n{'='*50}\n\nEXECUTIVE SUMMARY\n{result.executive_summary}\n\n"
        txt += "KEY FINDINGS\n" + "="*50 + "\n"
        for i, f in enumerate(result.key_findings, 1):
            txt += f"\n{i}. {f.title}\n{f.description}\n"
        return txt.encode()


def display_sidebar():
    """Display ultra-enhanced sidebar."""
    with st.sidebar:
        st.markdown("## 🔬 AI Research Ultra")

        _nav_options = ["🔎 Research", "📚 Knowledge Base", "📈 Evaluation Matrix", "📊 Drift Monitor"]
        _cur = st.session_state.get("ui_page", "🔎 Research")
        selected_page = st.selectbox(
            "Navigation",
            _nav_options,
            index=_nav_options.index(_cur) if _cur in _nav_options else 0,
            key="ui_page_select",
        )
        st.session_state.ui_page = selected_page
        
        st.markdown("---")
        st.markdown("### 🔑 API Settings")
        
        # API Key input
        api_key = st.text_input("Groq API Key", value=st.session_state.api_key_input, type="password", help="Enter your Groq API key here.")
        if api_key != st.session_state.api_key_input:
            st.session_state.api_key_input = api_key
            os.environ["GROQ_API_KEY"] = api_key
            # Reset agent to pick up new key
            st.session_state.agent = None
            show_notification("🔑 API Key updated!")
            
        # Demo Mode toggle
        st.session_state.demo_mode = st.toggle("🚀 Demo Mode (No API)", value=st.session_state.demo_mode, help="Run with mock data if you don't have an API key.")
        
        st.markdown("---")
        
        # Theme switcher
        col1, col2 = st.columns(2)
        with col1:
            if st.button("☀️ Light", use_container_width=True):
                st.session_state.theme = 'light'
                st.rerun()
        with col2:
            if st.button("🌙 Dark", use_container_width=True):
                st.session_state.theme = 'dark'
                st.rerun()
        
        st.markdown("---")
        
        # New Chat Button
        if st.button("➕ New Research", use_container_width=True, type="primary"):
            st.session_state.current_session_id = None
            st.session_state.current_research = None
            st.session_state.qa_messages = []
            show_notification("🆕 Started new research session!")
            st.rerun()
        
        st.markdown("---")
        
        # Search in history
        st.markdown("### 🔍 Search History")
        search = st.text_input("Search...", key="history_search", placeholder="Search past research")
        
        st.markdown("### 📚 Chat History")
        
        if not st.session_state.chat_sessions:
            load_chat_sessions()
        
        # Filter sessions by search
        filtered_sessions = st.session_state.chat_sessions
        if search:
            filtered_sessions = [s for s in st.session_state.chat_sessions 
                               if search.lower() in s['query'].lower()]
        
        # Display chat history
        if filtered_sessions:
            for session in filtered_sessions[:15]:
                is_current = session['id'] == st.session_state.current_session_id
                rating = st.session_state.ratings.get(session['id'], session.get('rating', 0))
                stars = "⭐" * rating if rating > 0 else ""
                
                with st.container():
                    if st.button(
                        f"{'🟢' if is_current else '⚪'} {session['query'][:25]}... {stars}",
                        key=f"session_{session['id']}",
                        use_container_width=True
                    ):
                        st.session_state.current_session_id = session['id']
                        # Load the full research result from the session
                        st.session_state.current_research = session.get('result')
                        # Clear Q&A messages when switching sessions
                        st.session_state.qa_messages = []
                        show_notification("📂 Loaded previous research!")
                        st.rerun()
                    
                    st.caption(f"⏱️ {datetime.fromisoformat(session['timestamp']).strftime('%m/%d %H:%M')}")
        else:
            st.info("No research history yet!")
        
        st.markdown("---")
        st.markdown("### 📊 Quick Stats")
        st.metric("Total Research", len(st.session_state.chat_sessions))
        if st.session_state.bookmarked_findings:
            st.metric("Bookmarks", len(st.session_state.bookmarked_findings))


def display_drift_monitor_page():
    """Live drift-monitoring dashboard powered by feedback_log.json."""
    import analyze as analyze_mod

    st.markdown("# 📊 Drift Monitor & Feedback Dashboard")
    st.caption("Real-time view of user-feedback signals collected after every research response (Lab 12)")

    log_path = Path("feedback_log.json")
    if not log_path.exists():
        st.warning("No `feedback_log.json` found yet. Submit feedback on a research result to populate it.")
        return

    stats = analyze_mod.analyse(str(log_path))

    # KPI strip
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total responses", stats["total_responses"])
    k2.metric("👍 Good", stats["good_feedback"])
    k3.metric("👎 Bad", stats["bad_feedback"])
    k4.metric("Negative rate", f"{stats['negative_rate_pct']}%")
    k5.metric("Avg duration", f"{stats['avg_duration_seconds']}s")

    # Drift banner
    d = stats["drift"]
    banner_color = {
        "DRIFT-DETECTED": "#dc2626",
        "IMPROVING": "#16a34a",
        "STABLE": "#0ea5e9",
        "insufficient-history": "#64748b",
    }.get(d["signal"], "#64748b")
    st.markdown(
        f"""
        <div style="background:{banner_color};color:white;padding:14px 18px;
                    border-radius:12px;margin:1rem 0;display:flex;
                    justify-content:space-between;align-items:center;">
            <div>
                <strong style="font-size:1.05rem;">Drift signal: {d['signal']}</strong><br/>
                <span style="opacity:.85;">Last 7d neg-rate {d['current_week_neg_rate']}% vs
                previous 7d {d['previous_week_neg_rate']}% (Δ {d['delta_pct_points']:+}pp)</span>
            </div>
            <div style="font-size:2.2rem;">📈</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Two-column layout: charts + tables
    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.markdown("### Feedback distribution")
        pie = go.Figure(
            data=[go.Pie(
                labels=["Good", "Bad", "Pending"],
                values=[stats["good_feedback"], stats["bad_feedback"], stats["pending_feedback"]],
                marker_colors=["#16a34a", "#dc2626", "#94a3b8"],
                hole=0.55,
            )]
        )
        pie.update_layout(height=320, showlegend=True, margin=dict(t=0, b=0, l=0, r=0))
        st.plotly_chart(pie, use_container_width=True)

    with col_right:
        st.markdown("### Quality-score distribution")
        recs = stats["_records"]
        qs_good = [r["quality_score"] for r in recs if r.get("feedback") == "good"]
        qs_bad = [r["quality_score"] for r in recs if r.get("feedback") == "bad"]
        hist = go.Figure()
        if qs_good:
            hist.add_trace(go.Histogram(x=qs_good, name="Good", marker_color="#16a34a", opacity=0.75))
        if qs_bad:
            hist.add_trace(go.Histogram(x=qs_bad, name="Bad", marker_color="#dc2626", opacity=0.75))
        hist.update_layout(barmode="overlay", height=320, margin=dict(t=10, b=10, l=0, r=0))
        st.plotly_chart(hist, use_container_width=True)

    # Daily negative-rate time-series
    st.markdown("### Daily negative-feedback rate")
    from collections import defaultdict
    by_day = defaultdict(list)
    for r in stats["_records"]:
        day = r["timestamp"][:10]
        by_day[day].append(r.get("feedback", "pending"))
    days = sorted(by_day.keys())
    neg_rates = [
        sum(1 for f in by_day[d] if f == "bad") / len(by_day[d]) * 100 for d in days
    ]
    ts = go.Figure()
    ts.add_trace(go.Scatter(x=days, y=neg_rates, mode="lines+markers",
                            line=dict(color="#dc2626", width=3), fill="tozeroy",
                            fillcolor="rgba(220,38,38,0.12)"))
    ts.update_layout(height=320, yaxis_title="Negative rate (%)",
                     margin=dict(t=10, b=10, l=0, r=0))
    st.plotly_chart(ts, use_container_width=True)

    # Top failed queries
    st.markdown("### 🚨 Top 3 failed queries")
    if stats["top3_failed_queries"]:
        df_top = pd.DataFrame(stats["top3_failed_queries"], columns=["Query", "Bad ratings"])
        st.dataframe(df_top, use_container_width=True, hide_index=True)
    else:
        st.info("No failed queries yet — feedback loop is clean.")

    # Failure categories
    if stats["failure_categories"]:
        st.markdown("### Failure-category breakdown")
        df_cat = pd.DataFrame(stats["failure_categories"], columns=["Category", "Count"])
        bar = px.bar(df_cat, x="Category", y="Count", color="Category",
                     color_discrete_sequence=px.colors.qualitative.Set2)
        bar.update_layout(showlegend=False, height=320, margin=dict(t=10, b=10, l=0, r=0))
        st.plotly_chart(bar, use_container_width=True)

    # Actions
    st.markdown("---")
    act_a, act_b, act_c = st.columns(3)
    with act_a:
        if st.button("🔄 Refresh", use_container_width=True):
            st.rerun()
    with act_b:
        json_blob = json.dumps(stats["_records"], indent=2).encode()
        st.download_button("📥 Download feedback_log.json", json_blob,
                           "feedback_log.json", "application/json",
                           use_container_width=True)
    with act_c:
        if st.button("📄 Regenerate analysis_report.md", use_container_width=True):
            analyze_mod.write_markdown_report(stats)
            show_notification("analysis_report.md regenerated!")


def display_evaluation_matrix_page():
    st.markdown("# 📈 Evaluation Matrix")
    st.caption("Visualize repeated-run evaluation results generated by run_custom_eval.py")

    output_dir = Path("eval_matrix_outputs")

    col_mode, col_refresh = st.columns([2, 1])
    with col_mode:
        mode = st.selectbox("Mode", ["deep", "baseline"], index=0)
    with col_refresh:
        if st.button("🔄 Refresh", use_container_width=True):
            st.rerun()

    eval_latest_csv = output_dir / f"eval_latest_{mode}.csv"
    eval_latest_json = output_dir / f"eval_latest_{mode}.json"
    matrix_per_run_csv = output_dir / f"matrix_latest_{mode}_per_run.csv"
    matrix_per_case_csv = output_dir / f"matrix_latest_{mode}_per_case.csv"
    matrix_json = output_dir / f"matrix_latest_{mode}.json"

    if not output_dir.exists():
        st.warning("No evaluation output directory found. Run the evaluation matrix first.")
        return

    # Live checkpoint (available after each case)
    st.markdown("## Live Checkpoint (Latest Case/Run)")
    if eval_latest_csv.exists():
        df_latest = pd.read_csv(eval_latest_csv)
        st.dataframe(df_latest, use_container_width=True)
        st.download_button(
            "Download latest CSV",
            df_latest.to_csv(index=False),
            file_name=f"eval_latest_{mode}.csv",
            mime="text/csv",
        )
    elif eval_latest_json.exists():
        st.info("Latest checkpoint JSON exists, but CSV not found yet.")
    else:
        st.info("No checkpoint files yet. The matrix run writes these after completing each case.")

    st.markdown("---")
    st.markdown("## Evaluation Matrix")

    if matrix_per_run_csv.exists():
        df_run = pd.read_csv(matrix_per_run_csv)
        st.markdown("### Per-Run Matrix")
        st.dataframe(df_run, use_container_width=True)
        st.download_button(
            "Download per-run CSV",
            df_run.to_csv(index=False),
            file_name=f"matrix_latest_{mode}_per_run.csv",
            mime="text/csv",
        )

        if "run_index" in df_run.columns:
            df_run_sorted = df_run.sort_values("run_index")
        else:
            df_run_sorted = df_run

        chart_cols = st.columns(2)
        with chart_cols[0]:
            if "latency_mean" in df_run_sorted.columns:
                fig = px.line(df_run_sorted, x="run_index", y="latency_mean", title="Latency Mean by Run")
                st.plotly_chart(fig, use_container_width=True)
        with chart_cols[1]:
            if "success_rate" in df_run_sorted.columns:
                fig = px.line(df_run_sorted, x="run_index", y="success_rate", title="Success Rate by Run")
                st.plotly_chart(fig, use_container_width=True)

        chart_cols2 = st.columns(2)
        with chart_cols2[0]:
            if "quality_avg" in df_run_sorted.columns:
                fig = px.line(df_run_sorted, x="run_index", y="quality_avg", title="Quality Avg by Run")
                st.plotly_chart(fig, use_container_width=True)
        with chart_cols2[1]:
            if "citations_avg" in df_run_sorted.columns:
                fig = px.line(df_run_sorted, x="run_index", y="citations_avg", title="Citations Avg by Run")
                st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Per-run matrix not available yet. It is written after each completed run.")

    if matrix_per_case_csv.exists():
        df_case = pd.read_csv(matrix_per_case_csv)
        st.markdown("### Per-Case Aggregate Matrix")
        st.dataframe(df_case, use_container_width=True)
        st.download_button(
            "Download per-case CSV",
            df_case.to_csv(index=False),
            file_name=f"matrix_latest_{mode}_per_case.csv",
            mime="text/csv",
        )

        if "case_id" in df_case.columns and "quality_avg" in df_case.columns:
            fig = px.bar(df_case, x="case_id", y="quality_avg", title="Quality Avg by Case")
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Per-case matrix not available yet. It is written after each completed run.")

    with st.expander("🧹 Cleanup evaluation artifacts"):
        st.caption("Deletes only timestamped artifacts in the output directory and keeps the *_latest_* files.")
        confirm = st.checkbox("I understand this will delete files", value=False)
        if st.button("Delete old artifacts", type="secondary", disabled=not confirm):
            deleted = 0
            protected_prefixes = {
                f"eval_latest_{mode}",
                f"matrix_latest_{mode}",
                f"matrix_latest_{mode}_per_run",
                f"matrix_latest_{mode}_per_case",
            }
            for p in output_dir.glob("*"):
                stem = p.stem
                if stem in protected_prefixes:
                    continue
                if stem.startswith("eval_") or stem.startswith("matrix_"):
                    try:
                        p.unlink()
                        deleted += 1
                    except Exception:
                        pass
            show_notification(f"🧹 Deleted {deleted} files", type="info")
            st.rerun()


def display_knowledge_base_page():
    """Display the knowledge base management page."""
    st.markdown("# 📚 Knowledge Base Management")
    st.caption("Upload local documents to enhance the agent's research context")
    
    agent = initialize_agent()
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### 📤 Upload Documents")
        uploaded_files = st.file_uploader(
            "Choose PDF or Text files", 
            type=['pdf', 'txt'], 
            accept_multiple_files=True
        )
        
        if uploaded_files:
            if st.button("🚀 Process & Ingest Documents", use_container_width=True):
                with st.spinner("Processing documents..."):
                    # Create uploads directory
                    upload_dir = Path("uploads")
                    upload_dir.mkdir(exist_ok=True)
                    
                    success_count = 0
                    for uploaded_file in uploaded_files:
                        # Save file temporarily
                        file_path = upload_dir / uploaded_file.name
                        with open(file_path, "wb") as f:
                            f.write(uploaded_file.getbuffer())
                        
                        # Ingest into RAG
                        success = asyncio.run(agent.ingest_local_document(str(file_path)))
                        if success:
                            success_count += 1
                            st.success(f"✅ Ingested: {uploaded_file.name}")
                        else:
                            st.error(f"❌ Failed: {uploaded_file.name}")
                    
                    if success_count > 0:
                        show_notification(f"📚 Successfully ingested {success_count} documents!")
    
    with col2:
        st.markdown("### 📊 System Stats")
        stats = agent.rag_system.get_knowledge_base_stats()
        
        if "error" not in stats:
            st.metric("Stored Chunks", stats.get("database", {}).get("total_points", 0))
            st.metric("Memory Usage", "Low")
            st.write(f"**Embedding Model:** {stats.get('embedding_model', {}).get('model_name', 'N/A')}")
        
        st.markdown("---")
        if st.button("🗑️ Reset Knowledge Base", type="secondary", use_container_width=True):
            if agent.rag_system.reset_knowledge_base():
                show_notification("🗑️ Knowledge base cleared!", type="info")
                st.rerun()

def display_research_results(result: Any, duration: float, session_id: str):
    """Display research results with ultra features."""
    # Metrics with rating
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("⏱️ Time", f"{duration:.1f}s")
    with col2:
        st.metric("📄 Sources", len(result.citations))
    with col3:
        quality = result.generation_metadata.quality_score if hasattr(result.generation_metadata, 'quality_score') else 1.0
        st.metric("🎯 Quality", f"{quality*100:.0f}%")
    with col4:
        st.metric("🔍 Findings", len(result.key_findings))
    with col5:
        # Rating system
        rating = st.session_state.ratings.get(session_id, 0)
        new_rating = st.selectbox("⭐ Rate", [0,1,2,3,4,5], index=rating, key=f"rating_{session_id}")
        if new_rating != rating:
            st.session_state.ratings[session_id] = new_rating
            show_notification(f"✅ Rated {new_rating} stars!")
    
    # Export buttons
    st.markdown("### 📥 Export Research")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        json_data = export_research(result, "JSON")
        st.download_button("📄 JSON", json_data, f"research_{session_id}.json", "application/json")
    with col2:
        md_data = export_research(result, "Markdown")
        st.download_button("📝 Markdown", md_data, f"research_{session_id}.md", "text/markdown")
    with col3:
        html_data = export_research(result, "HTML")
        st.download_button("🌐 HTML", html_data, f"research_{session_id}.html", "text/html")
    with col4:
        txt_data = export_research(result, "TXT")
        st.download_button("📃 Text", txt_data, f"research_{session_id}.txt", "text/plain")
    
    # ── Feedback Collection (Lab 12) ──────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📝 Was this response helpful?")
    st.caption("Your feedback feeds the drift-monitoring loop — see the **📊 Drift Monitor** page.")

    fb_state = st.session_state.feedback_given.get(
        session_id, {"record_id": None, "value": None, "category": "", "comment": ""}
    )
    current_vote = fb_state.get("value")

    if current_vote is None:
        col_good, col_bad, col_spacer = st.columns([1, 1, 6])
        with col_good:
            if st.button("👍 Good", key=f"fb_good_{session_id}", use_container_width=True):
                if fb_state.get("record_id"):
                    feedback_logger.update_feedback(fb_state["record_id"], "good")
                fb_state["value"] = "good"
                st.session_state.feedback_given[session_id] = fb_state
                show_notification("Thanks for the positive feedback!")
                st.rerun()
        with col_bad:
            if st.button("👎 Bad", key=f"fb_bad_{session_id}", use_container_width=True):
                fb_state["value"] = "bad_pending_details"
                st.session_state.feedback_given[session_id] = fb_state
                st.rerun()

    elif current_vote == "bad_pending_details":
        st.warning("Help us improve — tell us what went wrong:")
        cat = st.selectbox(
            "Category",
            feedback_logger.FAILURE_CATEGORIES,
            key=f"fb_cat_{session_id}",
        )
        comment = st.text_area(
            "Optional comment",
            key=f"fb_comment_{session_id}",
            placeholder="Anything else we should know?",
            height=80,
        )
        col_submit, col_skip = st.columns([1, 1])
        with col_submit:
            if st.button("Submit feedback", key=f"fb_submit_{session_id}", type="primary", use_container_width=True):
                if fb_state.get("record_id"):
                    feedback_logger.update_feedback(
                        fb_state["record_id"], "bad", category=cat, comment=comment
                    )
                fb_state["value"] = "bad"
                fb_state["category"] = cat
                fb_state["comment"] = comment
                st.session_state.feedback_given[session_id] = fb_state
                show_notification("Feedback recorded — thank you!", type="info")
                st.rerun()
        with col_skip:
            if st.button("Skip details", key=f"fb_skip_{session_id}", use_container_width=True):
                if fb_state.get("record_id"):
                    feedback_logger.update_feedback(fb_state["record_id"], "bad")
                fb_state["value"] = "bad"
                st.session_state.feedback_given[session_id] = fb_state
                st.rerun()

    else:
        icon = "👍" if current_vote == "good" else "👎"
        detail = f" — *{fb_state['category']}*" if fb_state.get("category") else ""
        st.success(f"{icon} Feedback recorded: **{current_vote.capitalize()}**{detail}")
        if st.button("Change feedback", key=f"fb_change_{session_id}"):
            fb_state["value"] = None
            fb_state["category"] = ""
            fb_state["comment"] = ""
            st.session_state.feedback_given[session_id] = fb_state
            st.rerun()
    # ─────────────────────────────────────────────────────────────────────────

    st.markdown("---")

    # Specialized analysis data
    spec_analysis = getattr(result, 'specialized_analysis', {}) or {}
    
    # Tabs
    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9, tab10 = st.tabs([
        "📝 Summary", 
        "🔑 Findings", 
        "📚 Sources", 
        "💡 Key Insights",
        "🔗 Related Topics",
        "🛡️ Fact-Checks",
        "📈 Trends",
        "⚔️ Competitive",
        "⚠️ Risks",
        "📊 Analytics"
    ])
    
    with tab1:
        st.markdown("### Executive Summary")
        st.info(result.executive_summary)
        
        # Research Notes
        st.markdown("### 📝 Your Notes")
        note_key = f"note_{session_id}"
        current_note = st.session_state.research_notes.get(session_id, "")
        new_note = st.text_area(
            "Add personal notes about this research:",
            value=current_note,
            height=100,
            key=note_key,
            placeholder="Type your notes here..."
        )
        if new_note != current_note:
            st.session_state.research_notes[session_id] = new_note
            show_notification("📝 Note saved!")
    
    with tab2:
        st.markdown("### Key Findings")
        for i, finding in enumerate(result.key_findings, 1):
            col_finding, col_bookmark = st.columns([10, 1])
            
            with col_finding:
                with st.expander(f"**{i}. {finding.title}**", expanded=(i <= 3)):
                    st.write(finding.description)
                    if hasattr(finding, 'supporting_sources') and finding.supporting_sources:
                        st.caption(f"💡 Evidence: {finding.supporting_sources[0][:200]}...")
            
            with col_bookmark:
                bookmark_key = f"{session_id}_{i}"
                is_bookmarked = bookmark_key in st.session_state.bookmarked_findings
                if st.button("⭐" if is_bookmarked else "☆", key=f"bookmark_{bookmark_key}"):
                    if is_bookmarked:
                        st.session_state.bookmarked_findings.remove(bookmark_key)
                        show_notification("🔖 Bookmark removed")
                    else:
                        st.session_state.bookmarked_findings.append(bookmark_key)
                        show_notification("⭐ Finding bookmarked!")
                    st.rerun()
    
    with tab3:
        st.markdown("### Sources & Citations")
        
        # Citation format selector
        citation_style = st.selectbox(
            "Citation Style:",
            ["APA", "MLA", "Chicago", "Plain"],
            key=f"citation_style_{session_id}"
        )
        
        # Display citations
        citations_text = ""
        for i, citation in enumerate(result.citations, 1):
            formatted = format_citation(citation, citation_style)
            citations_text += f"{i}. {formatted}\n"
            
            with st.expander(f"**{i}. {citation.title}**"):
                st.write(f"**URL:** {citation.source_url}")
                if hasattr(citation, 'snippet'):
                    st.write(f"**Snippet:** {citation.snippet}")
                st.code(formatted, language="text")
        
        # Export citations
        st.download_button(
            "📥 Download All Citations",
            citations_text,
            f"citations_{session_id}_{citation_style}.txt",
            "text/plain",
            key=f"download_citations_{session_id}"
        )
    
    with tab4:
        st.markdown("### 💡 Key Insights")
        st.caption("AI-generated summary of the most important takeaways")
        
        if st.button("🔄 Generate Key Insights", key=f"gen_insights_{session_id}"):
            with st.spinner("🤔 Analyzing research..."):
                insights = asyncio.run(generate_key_insights(result))
                st.session_state[f"insights_{session_id}"] = insights
                show_notification("✨ Insights generated!")
                st.rerun()
        
        # Display insights if generated
        insights = st.session_state.get(f"insights_{session_id}", [])
        if insights:
            for i, insight in enumerate(insights, 1):
                st.markdown(f"**{i}.** {insight}")
        else:
            st.info("Click 'Generate Key Insights' to get AI-powered takeaways")
    
    with tab5:
        st.markdown("### 🔗 Related Research Topics")
        st.caption("Explore these related areas to deepen your understanding")
        
        if st.button("🔄 Suggest Related Topics", key=f"gen_topics_{session_id}"):
            with st.spinner("🤔 Finding related topics..."):
                topics = asyncio.run(generate_related_topics(result))
                st.session_state[f"topics_{session_id}"] = topics
                show_notification("🔗 Topics suggested!")
                st.rerun()
        
        # Display topics if generated
        topics = st.session_state.get(f"topics_{session_id}", [])
        if topics:
            for i, topic in enumerate(topics, 1):
                col1, col2 = st.columns([5, 1])
                with col1:
                    st.markdown(f"**{i}.** {topic}")
                with col2:
                    if st.button("🔍", key=f"research_topic_{session_id}_{i}"):
                        # Pre-fill the research query
                        st.session_state.suggested_query = topic
                        show_notification(f"💡 Query set: {topic[:30]}...")
                        st.rerun()
        else:
            st.info("Click 'Suggest Related Topics' to discover new research directions")
            
    with tab6:
        st.markdown("### 🛡️ Fact-Checking Results")
        st.caption("Verification of key claims against multiple sources")
        
        fact_checks = spec_analysis.get('fact_checks', {})
        
        if fact_checks:
            col_a, col_b, col_c = st.columns(3)
            col_a.metric("Total Checked", fact_checks.get('total_checked', 0))
            col_b.metric("Verified", fact_checks.get('verified_claims', 0))
            col_c.metric("Contradictions", len(fact_checks.get('contradictions', [])))
            
            for check in fact_checks.get('fact_checks', []):
                status_emoji = {"verified": "✅", "disputed": "⚠️", "contradicted": "❌", "insufficient": "❓"}.get(check.get('status'), "❓")
                with st.expander(f"{status_emoji} **{check.get('claim', '')[:80]}...**"):
                    st.write(f"**Status:** {check.get('status', 'unknown').upper()}")
                    st.write(f"**Explanation:** {check.get('explanation', 'No explanation provided.')}")
                    if check.get('supporting_sources'):
                        st.write("**Supporting Sources:**")
                        for s in check.get('supporting_sources', []):
                            st.write(f"- {s}")
        else:
            st.info("Specialized fact-checking data not available for this research session.")

    with tab7:
        st.markdown("### 📈 Trend Analysis")
        st.caption("Temporal patterns and future predictions")
        
        trends = spec_analysis.get('trends', {})
        if trends:
            st.markdown("#### Key Trends")
            for trend in trends.get('trends', []):
                with st.expander(f"📌 **{trend.get('name', 'Trend')}** ({trend.get('direction', '').upper()})"):
                    st.write(trend.get('description', ''))
                    st.write(f"**Timeframe:** {trend.get('timeframe', 'N/A')}")
                    if trend.get('evidence'):
                        st.write("**Evidence:**")
                        for e in trend.get('evidence', []):
                            st.write(f"- {e}")
            
            st.markdown("#### Future Predictions")
            for pred in trends.get('predictions', []):
                prob_color = {"high": "green", "medium": "orange", "low": "red"}.get(pred.get('probability'), "blue")
                st.markdown(f"""
                <div style="padding:10px; border-radius:10px; border-left:5px solid {prob_color}; background:rgba(0,0,0,0.05); margin-bottom:10px;">
                    <h5 style="margin:0;">{pred.get('prediction', 'Prediction')}</h5>
                    <p style="margin:0; font-size:0.9em; color:gray;">Timeframe: {pred.get('timeframe', 'N/A')} | Probability: <span style="color:{prob_color}; font-weight:bold;">{pred.get('probability', '').upper()}</span></p>
                    <p style="margin:5px 0 0 0;">{pred.get('implications', '')}</p>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("Trend analysis data not available.")

    with tab8:
        st.markdown("### ⚔️ Competitive Landscape")
        st.caption("Analysis of key players and market dynamics")
        
        comp = spec_analysis.get('competitive', {})
        if comp:
            col_l, col_r = st.columns(2)
            with col_l:
                st.markdown("#### Market Leaders & Challengers")
                map_data = comp.get('competitive_map', {})
                for leader in map_data.get('market_leaders', []):
                    st.markdown(f"- **{leader.get('name', '')}**: {leader.get('position', '')}")
                    if leader.get('strengths'):
                        st.caption(f"Strengths: {', '.join(leader.get('strengths', []))}")
            
            with col_r:
                st.markdown("#### Key Entities Mentioned")
                entities = comp.get('entities', [])
                if entities:
                    df_entities = pd.DataFrame([
                        {"Entity": e.get('name'), "Mentions": e.get('mentions')}
                        for e in entities[:10]
                    ])
                    st.dataframe(df_entities, use_container_width=True, hide_index=True)
            
            st.markdown("#### Market Opportunities & Barriers")
            market = comp.get('market_analysis', {})
            col_o, col_b = st.columns(2)
            with col_o:
                st.write("**Opportunities:**")
                for o in market.get('growth_opportunities', []):
                    st.write(f"- {o}")
            with col_b:
                st.write("**Barriers:**")
                for b in market.get('barriers_to_entry', []):
                    st.write(f"- {b}")
        else:
            st.info("Competitive analysis data not available.")

    with tab9:
        st.markdown("### ⚠️ Risk Assessment")
        st.caption("Identified risks, challenges, and mitigation strategies")
        
        risks = spec_analysis.get('risks', {})
        if risks:
            for cat in risks.get('risk_categories', []):
                st.markdown(f"#### {cat.get('category', 'Category')} Risks")
                for r in cat.get('risks', []):
                    severity = r.get('severity', 'low')
                    sev_color = {"high": "red", "medium": "orange", "low": "green"}.get(severity, "blue")
                    st.markdown(f"""
                    <div style="margin-left:20px; border-left:3px solid {sev_color}; padding-left:10px;">
                        <strong>{r.get('risk', '')}</strong> (Severity: <span style="color:{sev_color};">{severity.upper()}</span>)<br/>
                        <span style="font-size:0.9em; color:gray;">Impact: {r.get('impact', '')}</span>
                    </div>
                    """, unsafe_allow_html=True)
            
            st.markdown("#### Mitigation Strategies")
            for mit in risks.get('mitigation_strategies', []):
                with st.expander(f"🛡️ {mit.get('risk_category', 'Category')} Mitigation"):
                    for s in mit.get('strategies', []):
                        st.write(f"- **{s.get('strategy', '')}**")
                        st.caption(f"Implementation: {s.get('implementation', '')}")
        else:
            st.info("Risk assessment data not available.")

    with tab10:
        st.markdown("### Research Analytics")
        create_analytics_dashboard(st.session_state.chat_sessions)


def display_qa_interface():
    """Display Q&A interface."""
    if st.session_state.current_research is None:
        st.info("👆 Conduct a research first to ask questions!")
        return
    
    st.markdown("### 💬 Ask Questions About Findings")
    
    for msg in st.session_state.qa_messages:
        if msg['role'] == 'user':
            st.markdown(f'<div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 15px; border-radius: 15px 15px 5px 15px; margin: 10px 0;">👤 {msg["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div style="background: #f0f2f6; color: #333; padding: 15px; border-radius: 15px 15px 15px 5px; margin: 10px 0;">🤖 {msg["content"]}</div>', unsafe_allow_html=True)
    
    question = st.text_input("Ask a question:", key="qa_input", placeholder="e.g., What are the main challenges?")
    
    col1, col2 = st.columns([1, 5])
    with col1:
        if st.button("Send", use_container_width=True):
            if question:
                st.session_state.qa_messages.append({'role': 'user', 'content': question})
                with st.spinner("🤔 Thinking..."):
                    answer = asyncio.run(answer_question(question, st.session_state.current_research))
                st.session_state.qa_messages.append({'role': 'assistant', 'content': answer})
                show_notification("✅ Answer generated!")
                st.rerun()
    
    with col2:
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.qa_messages = []
            st.rerun()


def main():
    """Main application."""
    display_sidebar()

    if st.session_state.get("ui_page", "🔎 Research") == "📈 Evaluation Matrix":
        display_evaluation_matrix_page()
        return
    
    if st.session_state.get("ui_page", "🔎 Research") == "📚 Knowledge Base":
        display_knowledge_base_page()
        return

    if st.session_state.get("ui_page", "🔎 Research") == "📊 Drift Monitor":
        display_drift_monitor_page()
        return
    
    # Header
    st.markdown("# 🔬 AI Research Assistant Ultra")
    st.markdown("### Premium Research Experience with Advanced Features")
    
    # Show bookmarks if any
    if st.session_state.bookmarked_findings:
        with st.expander(f"⭐ Bookmarked Findings ({len(st.session_state.bookmarked_findings)})"):
            st.write("Your saved findings will appear here")
    
    if st.session_state.current_research is None:
        st.markdown("## 🔍 Start Your Research")
        
        # Check for suggested query from related topics
        default_query = st.session_state.get('suggested_query', '')
        if default_query:
            st.info(f"💡 Suggested topic: {default_query}")
            st.session_state.pop('suggested_query', None)
        
        # Favorite queries section
        if st.session_state.favorite_queries:
            st.markdown("### ⭐ Favorite Queries")
            cols = st.columns(min(len(st.session_state.favorite_queries), 3))
            for idx, fav_query in enumerate(st.session_state.favorite_queries[:3]):
                with cols[idx]:
                    if st.button(f"📌 {fav_query[:30]}...", key=f"fav_{idx}", use_container_width=True):
                        default_query = fav_query
                        show_notification(f"📌 Loaded: {fav_query[:30]}...")
        
        query = st.text_area(
            "What would you like to research?",
            value=default_query,
            placeholder="e.g., Artificial intelligence in healthcare 2024",
            height=100,
            key="research_query_input"
        )
        
        # Interactive Questioning Toggle
        use_interactive = st.checkbox(
            "🤔 Enable Interactive Questioning (Ask clarifying questions for better results)",
            value=st.session_state.use_interactive_questioning,
            key="interactive_toggle"
        )
        st.session_state.use_interactive_questioning = use_interactive
        
        # Save as favorite button
        col_save, col_spacer = st.columns([1, 5])
        with col_save:
            if query and st.button("⭐ Save Query", use_container_width=True):
                if query not in st.session_state.favorite_queries:
                    st.session_state.favorite_queries.append(query)
                    show_notification("⭐ Query saved to favorites!")
                    st.rerun()
        
        # Interactive Questioning Section
        if use_interactive and query and not st.session_state.interactive_questions:
            if st.button("🤔 Generate Clarifying Questions", type="primary"):
                agent = initialize_agent()
                
                # Check guardrail before allowing interactive questioning
                guardrail_result = agent.core.guardrail.evaluate_query(query)
                if not guardrail_result.is_safe:
                    st.error(f"🚨 **Security Blocked:** {guardrail_result.reason} (Flag: {guardrail_result.jailbreak_type})")
                    st.stop()
                    
                interactive_agent = InteractiveQuestioningAgent(agent.llm_manager)
                with st.spinner("Generating clarifying questions..."):
                    result = asyncio.run(interactive_agent.question_agent.generate_clarifying_questions(query))
                    st.session_state.interactive_questions = result.data.get("questions", [])
                    st.rerun()
        
        # Display questions and collect answers
        if st.session_state.interactive_questions:
            st.markdown("### 💡 Please answer these questions to improve research quality:")
            answers = {}
            for i, q in enumerate(st.session_state.interactive_questions):
                question_text = q.get("question", "")
                reason = q.get("reason", "")
                
                st.markdown(f"**Q{i+1}:** {question_text}")
                st.caption(f"💡 {reason}")
                answer = st.text_input(f"Your answer:", key=f"answer_{i}", placeholder="Type your answer...")
                answers[question_text] = answer
            
            st.session_state.clarification_answers = answers
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            scope = st.selectbox(
                "Research Depth",
                ["Quick (5-10 sources)", "Standard (10-20 sources)", "Deep (20-30+ sources)"],
                index=1
            )
            
            # NEW: Industrial Engine Toggle
            use_industrial = st.toggle("🚀 Use Industrial LangGraph Engine", value=True, help="Enables Multi-Agent Handover, HITL, and Security Guardrails")
            st.session_state.use_industrial = use_industrial
        
        with col2:
            max_sources = st.number_input("Maximum Sources", min_value=5, max_value=50, value=20)
        
        with col3:
            st.markdown("<br>", unsafe_allow_html=True)
            start_button = st.button("🚀 Start Research", use_container_width=True, type="primary")
        
        if start_button and query:
            # Check guardrail before starting any research
            agent = initialize_agent()
            guardrail_result = agent.core.guardrail.evaluate_query(query)
            if not guardrail_result.is_safe:
                st.error(f"🚨 **Security Blocked:** {guardrail_result.reason} (Flag: {guardrail_result.jailbreak_type})")
                st.stop()
                
            # Check if interactive questioning is enabled and answers provided
            if use_interactive and st.session_state.interactive_questions:
                if not all(st.session_state.clarification_answers.values()):
                    st.warning("⚠️ Please answer all clarifying questions before starting research.")
                    return
            with st.spinner("🔬 Conducting research..."):
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                for i in range(100):
                    time.sleep(0.3)
                    progress_bar.progress(i + 1)
                    if i < 20:
                        status_text.text("🔍 Expanding query...")
                    elif i < 40:
                        status_text.text("🌐 Searching sources...")
                    elif i < 60:
                        status_text.text("📄 Extracting content...")
                    elif i < 80:
                        status_text.text("🧠 Analyzing findings...")
                    else:
                        status_text.text("✨ Synthesizing report...")
                
                start_time = time.time()
                # Set engine mode on agent
                agent = initialize_agent()
                agent.use_industrial_engine = st.session_state.get("use_industrial", True)
                
                result = asyncio.run(conduct_research_with_all_agents(
                    query, 
                    scope, 
                    max_sources,
                    use_interactive=use_interactive,
                    clarification_answers=st.session_state.clarification_answers if use_interactive else None
                ))
                duration = time.time() - start_time
                
                progress_bar.empty()
                status_text.empty()
                
                save_chat_session(query, result, duration)
                st.rerun()
    
    else:
        st.markdown(f"## 📊 Research Results")
        
        current_session = next((s for s in st.session_state.chat_sessions if s['id'] == st.session_state.current_session_id), None)
        
        if current_session:
            st.markdown(f"**Query:** {current_session['query']}")
            st.markdown(f"**Time:** {datetime.fromisoformat(current_session['timestamp']).strftime('%Y-%m-%d %H:%M:%S')}")
            st.markdown("---")
            
            display_research_results(st.session_state.current_research, current_session['duration'], current_session['id'])
            
            st.markdown("---")
            
            # Toggle for Conversational Chat
            col1, col2 = st.columns([1, 5])
            with col1:
                if st.button("💬 Open Chat Assistant", use_container_width=True):
                    st.session_state.show_chat = not st.session_state.show_chat
                    if st.session_state.show_chat:
                        initialize_conversational_agent()
                    st.rerun()
            
            # Display Follow-up Questions
            if hasattr(st.session_state, 'followup_questions') and st.session_state.followup_questions:
                st.markdown("### 🔍 Suggested Follow-Up Questions")
                st.caption("These questions can help you explore the topic deeper")
                for i, q in enumerate(st.session_state.followup_questions[:5], 1):
                    if st.button(f"Q{i}: {q.get('question', '')[:60]}...", key=f"followup_{i}", use_container_width=True):
                        st.session_state.suggested_query = q.get('question', '')
                        st.session_state.current_research = None
                        st.session_state.current_session_id = None
                        show_notification(f"💡 Researching: {q.get('question', '')[:50]}...")
                        st.rerun()
            
            # Conversational Chat Interface
            if st.session_state.show_chat:
                st.markdown("---")
                st.markdown("### 💬 Chat Assistant (RAG-Powered)")
                st.caption("Ask questions about your research. Uses RAG but can expand beyond it.")
                
                # Display conversation
                for msg in st.session_state.conversation_messages:
                    role = msg.get("role", "assistant")
                    content = msg.get("content", "")
                    sources = msg.get("sources", [])
                    
                    if role == "user":
                        st.markdown(f'<div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 15px; border-radius: 15px 15px 5px 15px; margin: 10px 0; max-width: 80%; margin-left: auto;">👤 <strong>You:</strong><br>{content}</div>', unsafe_allow_html=True)
                    else:
                        st.markdown(f'<div style="background: #f0f2f6; color: #333; padding: 15px; border-radius: 15px 15px 15px 5px; margin: 10px 0; max-width: 80%;">🤖 <strong>Assistant:</strong><br>{content}</div>', unsafe_allow_html=True)
                        if sources:
                            with st.expander("📚 Sources Used"):
                                for src in sources:
                                    st.write(f"- {src.get('source', 'Unknown')} (Relevance: {src.get('relevance', 0):.2f})")
                
                # Chat input
                chat_input = st.chat_input("Ask me anything about your research...")
                
                if chat_input:
                    conversational_agent = initialize_conversational_agent()
                    
                    # Add user message
                    st.session_state.conversation_messages.append({
                        "role": "user",
                        "content": chat_input
                    })
                    
                    # Get response
                    with st.spinner("Thinking..."):
                        response = asyncio.run(conversational_agent.chat(chat_input, use_rag=True))
                        
                        # Add assistant response
                        st.session_state.conversation_messages.append({
                            "role": "assistant",
                            "content": response.get("response", ""),
                            "sources": response.get("sources", [])
                        })
                        
                        st.rerun()
            
            # Traditional Q&A Interface
            if not st.session_state.show_chat:
                display_qa_interface()


if __name__ == "__main__":
    main()
