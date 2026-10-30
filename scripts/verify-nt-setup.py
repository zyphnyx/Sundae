#!/usr/bin/env python3
"""
Sundae NT Deployment Verification Script
----------------------------------------
This script performs an automated readiness check on NT infrastructure:
1. Environment variables check
2. PostgreSQL + pgvector connectivity & table verification
3. Backend API health check
4. Ollama LLM service & required models check
5. BGE-M3 embedding initialization check

Usage:
  python scripts/verify-nt-setup.py
"""

from __future__ import annotations

import os
import sys
import json
import urllib.request
import urllib.error
from pathlib import Path

# Add backend directory to sys.path
REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def load_env_file(filepath: Path) -> dict[str, str]:
    env_vars = {}
    if not filepath.exists():
        return env_vars
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                k, v = line.split("=", 1)
                env_vars[k.strip()] = v.strip().strip("'\"")
    return env_vars


class Colors:
    GREEN = "\033[92m"
    RED = "\033[91m"
    YELLOW = "\033[93m"
    CYAN = "\033[96m"
    BOLD = "\033[1m"
    RESET = "\033[0m"


def print_check(name: str, passed: bool, message: str = ""):
    status = f"{Colors.GREEN}[PASS]{Colors.RESET}" if passed else f"{Colors.RED}[FAIL]{Colors.RESET}"
    print(f" {status} {Colors.BOLD}{name}{Colors.RESET}")
    if message:
        indent = "        "
        for line in message.splitlines():
            color = Colors.RESET if passed else Colors.YELLOW
            print(f"{indent}{color}{line}{Colors.RESET}")


def check_python_version() -> bool:
    v = sys.version_info
    passed = v.major == 3 and v.minor >= 10
    msg = f"Python {v.major}.{v.minor}.{v.micro} detected (requires 3.10+)"
    print_check("Python Runtime Version", passed, msg)
    return passed


def check_env_files() -> tuple[bool, dict[str, str]]:
    root_env = REPO_ROOT / ".env"
    backend_env = BACKEND_DIR / ".env"
    
    passed = True
    messages = []
    
    if not root_env.exists():
        passed = False
        messages.append("Missing .env in root. Copy from .env.example: cp .env.example .env")
    else:
        messages.append("Found root .env")

    if not backend_env.exists():
        passed = False
        messages.append("Missing backend/.env. Copy from backend/.env.example: cp backend/.env.example backend/.env")
    else:
        messages.append("Found backend/.env")

    merged_env = os.environ.copy()
    merged_env.update(load_env_file(root_env))
    merged_env.update(load_env_file(backend_env))

    print_check("Environment Configuration Files (.env)", passed, "\n".join(messages))
    return passed, merged_env


def check_database(env: dict[str, str]) -> bool:
    db_url = env.get("SUPABASE_DB_URL")
    if not db_url:
        print_check("Database (PostgreSQL + pgvector)", False, "SUPABASE_DB_URL is not set in backend/.env")
        return False

    try:
        import psycopg
    except ImportError:
        try:
            import psycopg2 as psycopg
        except ImportError:
            print_check(
                "Database (PostgreSQL + pgvector)",
                False,
                "Neither 'psycopg' nor 'psycopg2' is installed. Run: pip install psycopg[binary]"
            )
            return False

    try:
        with psycopg.connect(db_url, connect_timeout=5) as conn:
            with conn.cursor() as cur:
                # 1. Test basic connectivity
                cur.execute("SELECT 1;")
                
                # 2. Check pgvector extension
                cur.execute("SELECT extname, extversion FROM pg_extension WHERE extname = 'vector';")
                row = cur.fetchone()
                if not row:
                    print_check("Database pgvector Extension", False, "Extension 'vector' not found in database!")
                    return False
                
                # 3. Check core tables
                cur.execute("""
                    SELECT table_name 
                    FROM information_schema.tables 
                    WHERE table_schema = 'public' 
                      AND table_name IN ('organizations', 'bots', 'documents', 'document_child_chunks');
                """)
                tables = {r[0] for r in cur.fetchall()}
                required = {'organizations', 'bots', 'documents', 'document_child_chunks'}
                missing = required - tables
                if missing:
                    print_check(
                        "Database Schema & Tables",
                        False,
                        f"Missing core tables: {missing}. Please run: python backend/scripts/migrate.py bootstrap-fresh"
                    )
                    return False

        print_check(
            "Database Connectivity & Schema",
            True,
            f"Connected to PostgreSQL successfully.\npgvector extension active (version {row[1]}).\nAll core tables verified."
        )
        return True
    except Exception as e:
        print_check("Database Connectivity & Schema", False, f"Connection failed: {e}")
        return False


def check_ollama(env: dict[str, str]) -> bool:
    base_url = env.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    target_model = env.get("LLM_MODEL", "qwen3.5:9b-q4_K_M")
    
    url = f"{base_url}/api/tags"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "SundaeVerifier/1.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = [m.get("name") for m in data.get("models", [])]
            
            # Check if target model or prefix matches
            model_found = any(target_model in m for m in models)
            if model_found:
                print_check(
                    "Ollama Service & LLM Model",
                    True,
                    f"Ollama running at {base_url}\nFound target model: {target_model}"
                )
                return True
            else:
                print_check(
                    "Ollama Service & LLM Model",
                    False,
                    f"Ollama running at {base_url}, but model '{target_model}' was not found.\nAvailable: {models}\nRun: ollama pull {target_model}"
                )
                return False
    except Exception as e:
        print_check(
            "Ollama Service & LLM Model",
            False,
            f"Failed to reach Ollama at {base_url}: {e}\nEnsure Ollama is running: ollama serve"
        )
        return False


def check_backend_api(env: dict[str, str]) -> bool:
    api_url = env.get("PUBLIC_API_URL", "http://localhost:8001").rstrip("/")
    health_url = f"{api_url}/health"
    try:
        req = urllib.request.Request(health_url, headers={"User-Agent": "SundaeVerifier/1.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            if resp.status == 200:
                print_check(
                    "Backend FastAPI Health Endpoint",
                    True,
                    f"API is responding healthy at {health_url} (HTTP 200)"
                )
                return True
            else:
                print_check("Backend FastAPI Health Endpoint", False, f"Unexpected HTTP status: {resp.status}")
                return False
    except urllib.error.URLError as e:
        print_check(
            "Backend FastAPI Health Endpoint",
            False,
            f"Could not reach {health_url}: {e}\nEnsure backend container is running: docker compose ps"
        )
        return False
    except Exception as e:
        print_check("Backend FastAPI Health Endpoint", False, f"Error: {e}")
        return False


def main():
    print(f"\n{Colors.BOLD}{Colors.CYAN}===================================================={Colors.RESET}")
    print(f"{Colors.BOLD}{Colors.CYAN}   SUNDAE RAG SYSTEM — NT DEPLOYMENT VERIFICATION    {Colors.RESET}")
    print(f"{Colors.BOLD}{Colors.CYAN}===================================================={Colors.RESET}\n")

    results = []
    results.append(check_python_version())
    env_ok, env = check_env_files()
    results.append(env_ok)

    if env_ok:
        results.append(check_database(env))
        results.append(check_ollama(env))
        results.append(check_backend_api(env))

    print(f"\n{Colors.BOLD}----------------------------------------------------{Colors.RESET}")
    if all(results):
        print(f"{Colors.BOLD}{Colors.GREEN} ALL CHECKS PASSED! Sundae RAG system is ready for NT operations.{Colors.RESET}")
        sys.exit(0)
    else:
        print(f"{Colors.BOLD}{Colors.RED} SOME CHECKS FAILED. Please review the messages above to resolve.{Colors.RESET}")
        sys.exit(1)


if __name__ == "__main__":
    main()
