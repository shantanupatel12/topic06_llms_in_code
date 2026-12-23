"""Run every experiment. Usage: python run_all.py --provider openai|offline"""
from __future__ import annotations

import argparse
import os
import shutil


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=["openai", "offline"], default="offline")
    os.environ["LLM_PROVIDER"] = parser.parse_args().provider

    from src.common import config
    from src.stretch_semantic_cache import semantic_cache
    from src.task1_tokens import tokens
    from src.task2_context import context
    from src.task3_sampling import sampling
    from src.task4_native_tools import native_tools
    from src.task5_router_cache import router_cache

    for folder in (config.OUTPUT_DIR, config.TRACE_DIR):  # never mix runs
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir()
    for name, step in [("Task 1", tokens.run), ("Task 2", context.run), ("Task 3", sampling.run),
                       ("Task 4", native_tools.run), ("Task 5", router_cache.run),
                       ("Stretch", semantic_cache.run)]:
        print(f"{name}: {step()}", flush=True)


if __name__ == "__main__":
    main()
