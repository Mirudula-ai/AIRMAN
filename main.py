#!/usr/bin/env python3
"""
AIRMAN RAG - Application Entry Point

Starts the FastAPI server for the Aviation Document AI Chat API.

Usage:
    python main.py                    # Start server with defaults
    python main.py --host 0.0.0.0 --port 8000
    python main.py --reload           # Development mode with auto-reload
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import uvicorn

from app.core.config import get_settings
from app.core.logging_config import setup_logging


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Start AIRMAN RAG API Server",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                    # Start with default settings
  python main.py --host 0.0.0.0     # Bind to all interfaces
  python main.py --port 9000        # Use port 9000
  python main.py --reload           # Development mode
  python main.py --workers 4        # Production with 4 workers
        """,
    )

    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Host to bind to (default: from env or 0.0.0.0)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Port to bind to (default: from env or 8000)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of worker processes (default: 1)",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for development",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )

    args = parser.parse_args()

    # Setup logging
    setup_logging(log_level=args.log_level)

    # Get settings
    settings = get_settings()

    # Override with CLI args
    host = args.host or settings.api_host
    port = args.port or settings.api_port
    workers = args.workers or settings.api_workers

    if args.reload:
        workers = 1

    print(f"""
╔══════════════════════════════════════════════════════╗
║           AIRMAN RAG - Aviation Document AI          ║
║              Starting API Server...                  ║
╠══════════════════════════════════════════════════════╣
║  Host:    {host:<20}                       ║
║  Port:    {port:<20}                       ║
║  Workers: {workers:<20}                       ║
║  Model:   {settings.openai_model:<20}                       ║
║  Reload:  {str(args.reload):<20}                       ║
╚══════════════════════════════════════════════════════╝
    """)

    uvicorn.run(
        "app.main:app",
        host=host,
        port=port,
        workers=workers if not args.reload else 1,
        reload=args.reload,
        log_level=args.log_level.lower(),
    )


if __name__ == "__main__":
    main()
