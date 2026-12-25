#!/usr/bin/env python3
"""Benchmark runner. See `python benchmark.py --help`.

Examples:
  python benchmark.py --model openai/gpt-4o-mini --limit 5
  python benchmark.py --base-url http://localhost:11434/v1 --model llama3.1:8b
  python benchmark.py --render results/*.json
"""
import sys

from agent_guard.bench import main

if __name__ == "__main__":
    sys.exit(main())
