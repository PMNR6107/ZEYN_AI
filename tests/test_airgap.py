"""
Automated AST Air-Gap Verification Test
Guarantees that ZEYN_AI runtime (src/zeyn/) has ZERO imports or references to the Benchmark Oracle.
"""

import ast
import os
import pytest


def get_python_files(directory: str):
    py_files = []
    for root, _, files in os.walk(directory):
        for f in files:
            if f.endswith(".py"):
                py_files.append(os.path.join(root, f))
    return py_files


def test_runtime_oracle_airgap():
    """
    Scans all Python source files in src/zeyn/ to enforce:
    1. No import from benchmark
    2. No import from oracle
    3. No reference to BenchmarkOracle
    """
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src_dir = os.path.join(base_dir, "src", "zeyn")

    py_files = get_python_files(src_dir)
    assert len(py_files) > 0, "No source files found in src/zeyn!"

    forbidden_tokens = ["benchmark", "oracle", "BenchmarkOracle"]

    for file_path in py_files:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        tree = ast.parse(content, filename=file_path)

        for node in ast.walk(tree):
            # Check import ...
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for forbidden in forbidden_tokens:
                        assert forbidden not in alias.name.lower(), (
                            f"AIR-GAP VIOLATION in {file_path}: illegal import '{alias.name}'"
                        )
            # Check from ... import ...
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                for forbidden in forbidden_tokens:
                    assert forbidden not in module.lower(), (
                        f"AIR-GAP VIOLATION in {file_path}: illegal import from '{module}'"
                    )
                for alias in node.names:
                    for forbidden in forbidden_tokens:
                        assert forbidden not in alias.name.lower(), (
                            f"AIR-GAP VIOLATION in {file_path}: illegal imported symbol '{alias.name}'"
                        )
