#!/bin/bash

# Safe local link startup script
# Includes port checking, backup creation and process management
# Exits on error

# Color definitions
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

print_step() {
    echo -e "${BLUE}[STEP]${NC} $1"
}

# Check if running as root
if [ "$EUID" -eq 0 ]; then
    print_error "Please do not run this script as root"
    exit 1
fi

# Get script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

print_step "Starting safe startup process..."

# Check if port 8081 is already in use
print_status "Checking if port 8081 is available..."
if lsof -i:8081 >/dev/null 2>&1; then
    print_warning "Port 8081 is already in use"
    
    # Show what's using the port
    print_status "Processes using port 8081:"
    lsof -i:8081
    
    # Ask user if they want to kill existing processes
    read -p "Do you want to kill existing processes? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        print_status "Killing existing processes..."
        pkill -f "chatbot_web.py" || true
        sleep 2
        
        # Check again
        if lsof -i:8081 >/dev/null 2>&1; then
            print_error "Failed to free port 8081"
            exit 1
        else
            print_status "Port 8081 is now available"
        fi
    else
        print_error "Cannot start application while port is in use"
        exit 1
    fi
else
    print_status "Port 8081 is available"
fi

# Create backup
print_step "Creating backup..."
BACKUP_DIR="backup_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$BACKUP_DIR"

# Copy important files
print_status "Backing up important files..."
cp -r *.py "$BACKUP_DIR/" 2>/dev/null || true
cp -r templates "$BACKUP_DIR/" 2>/dev/null || true
cp -r static "$BACKUP_DIR/" 2>/dev/null || true
cp *.sh "$BACKUP_DIR/" 2>/dev/null || true
cp *.md "$BACKUP_DIR/" 2>/dev/null || true

print_status "Backup created in: $BACKUP_DIR"

# Check Python dependencies
print_step "Checking Python dependencies..."
if ! python3 -c "import flask" 2>/dev/null; then
    print_warning "Flask not found, installing dependencies..."
    if [ -f "requirements.txt" ]; then
        pip install -r requirements.txt
    else
        print_error "requirements.txt not found"
        exit 1
    fi
fi

# Set environment variables
print_step "Setting environment variables..."
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# Check API key
if [ -z "$OPENAI_API_KEY" ]; then
    print_warning "OPENAI_API_KEY not set"
    print_status "You can set it with: export OPENAI_API_KEY='your-key-here'"
fi

# Start application
print_step "Starting application..."
print_status "Starting chatbot_web.py..."

# Start in background and capture PID
nohup python3 chatbot_web.py > server.log 2>&1 &
APP_PID=$!

# Wait a moment for startup
sleep 3

# Check if process is running
if kill -0 $APP_PID 2>/dev/null; then
    print_status "Application started successfully (PID: $APP_PID)"
    print_status "Logs are being written to: server.log"
    print_status "Access the application at: http://localhost:8081"
    
    # Save PID to file
    echo $APP_PID > app.pid
    print_status "Process ID saved to: app.pid"
    
    # Show log tail
    print_status "Recent logs:"
    tail -10 server.log 2>/dev/null || print_warning "No logs available yet"
    
else
    print_error "Failed to start application"
    print_status "Check server.log for error details"
    exit 1
fi

print_step "Safe startup completed successfully!"
print_status "To stop the application, run: kill $APP_PID"
print_status "Or use: pkill -f chatbot_web.py" 