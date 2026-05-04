#!/usr/bin/env python3
"""
Launch script for Ultra-Enhanced AI Research Assistant
"""

import subprocess
import sys
import webbrowser
import time

def main():
    print("=" * 70)
    print("LAUNCHING AI RESEARCH ASSISTANT SYSTEM")
    print("=" * 70)
    print("FEATURES:")
    print("   - 16 Agents Working Together")
    print("   - Interactive Two-Way Questioning")
    print("   - Conversational RAG Chatbot")
    print("   - Modern UI with Dark/Light Theme")
    print("   - Visual Analytics Dashboard")
    print("   - Bookmark & Rate Findings")
    print("   - Export (JSON, Markdown, TXT)")
    print("   - AI-Generated Key Insights")
    print("   - Related Topics Suggestions")
    print("   - Research Notes")
    print("   - Citation Export (APA/MLA/Chicago)")
    print("=" * 70)
    print("Streamlit: http://localhost:8503")
    print("FastAPI:   http://localhost:8000")
    print("Press Ctrl+C to stop both services")
    print("=" * 70)
    
    # Start FastAPI backend
    print("Starting FastAPI backend...")
    fastapi_process = subprocess.Popen([
        sys.executable, "-m", "uvicorn", 
        "autonomous_research_agent.api.main:app",
        "--host", "0.0.0.0",
        "--port", "8000",
        "--log-level", "info"
    ])
    
    # Open browser after a delay
    def open_browser():
        time.sleep(5)
        try:
            webbrowser.open("http://localhost:8503")
        except:
            pass
    
    import threading
    threading.Thread(target=open_browser, daemon=True).start()
    
    # Run streamlit
    print("Starting Streamlit UI...")
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run",
            "ultra_enhanced_app.py",
            "--server.port", "8503",
            "--server.headless", "true"
        ])
    except KeyboardInterrupt:
        print("\nStopping services...")
    finally:
        fastapi_process.terminate()
        print("Services stopped.")

if __name__ == "__main__":
    main()
