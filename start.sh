#!/bin/bash

# Quick startup script for chatbot application
# Automatically sets API key and starts the server

echo "🚀 Starting chatbot application..."

# Check if API key is set
if [ -z "$OPENAI_API_KEY" ]; then
    echo "⚠️  Warning: OPENAI_API_KEY environment variable not set"
    echo "   Please set your OpenAI API key before running the application"
    echo "   Example: export OPENAI_API_KEY='your-api-key-here'"
fi

# Add current directory to Python path for local imports
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# Start the Flask application
echo "🌐 Starting Flask server on port 8081..."
python3 chatbot_web.py

echo "✅ Application started successfully!"
echo "🌍 Access the application at: http://localhost:8081" 