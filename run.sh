#!/bin/bash
set -e  # Exit on error

show_help() {
    echo "Usage: $0 [options]"
    echo "Options:"
    echo "  download     Download sample data"
    echo "  server       Start FastAPI server"
    echo "  all          Download data and start server (default)"
    echo "  help         Show this help message"
}

# If no arguments are passed, default to 'all'
if [ $# -eq 0 ]; then
    ACTION="all"
else
    ACTION=$1
fi

case "$ACTION" in
    download)
        echo "Downloading data..."
        if [ -f src/dataset/download_sample_data.py ]; then
            python3 src/dataset/download_sample_data.py
        else
            echo "Error: src/dataset/download_sample_data.py not found"
            exit 1
        fi
        ;;
    server)
        echo "Starting FastAPI server..."
        uvicorn src.app:app --host 0.0.0.0 --port 8000 --reload
        ;;
    all)
        echo "Downloading data..."
        if [ -f src/dataset/download_sample_data.py ]; then
            python3 src/dataset/download_sample_data.py
        else
            echo "Error: src/dataset/download_sample_data.py not found"
            exit 1
        fi

        echo "Starting FastAPI server..."
        uvicorn src.app:app --host 0.0.0.0 --port 8000 --reload
        ;;
    help|*)
        show_help
        exit 0
        ;;
esac
