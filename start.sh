#!/bin/bash
# Start FastAPI backend in the background
echo "Starting FastAPI backend on port 8000..."
uvicorn main:app --host 0.0.0.0 --port 8000 &

# Start Streamlit UI in the foreground
echo "Starting Streamlit UI on port 8503..."
streamlit run ultra_enhanced_app.py --server.port 8503 --server.address 0.0.0.0 --server.headless true
