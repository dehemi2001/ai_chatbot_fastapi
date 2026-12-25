# LocalAI Chat — 100% Self-Hosted Stateless FastAPI AI Chatbot

A modern, 100% self-hosted conversational AI chatbot built with **FastAPI (`fastapi[standard]`)** and **llama.cpp (`llama-server`)**, engineered specifically for an **Oracle Cloud Always Free AMD Instance (Ubuntu, 1 GB RAM, 1 OCPU)** with **zero external API keys, zero server-side visitor storage, and optional Deep Think reasoning**.

---

## Why This Architecture?

Running an LLM smoothly inside **1 GB RAM and 1 OCPU** requires minimizing every megabyte of overhead:

| Component | Design Choice | Approx. RAM |
|---|---|---|
| **Web & API Layer** | 100% stateless FastAPI (`fastapi[standard]`) + async `httpx` (no database, no cookies) | ~40–50 MB |
| **Inference Engine** | Prebuilt native C++ `llama-server` (`--jinja`, zero Python GIL overhead, zero C++ compile) | ~550–610 MB (Qwen 3 0.6B Q5_K_M) |
| **Grounding & Tools** | Optional live **Web Search** (`ddgs` + Wikipedia API, zero API keys) + built-in exact **Math Evaluator** | ~0 MB extra RAM |
| **KV-Cache Optimization** | Quantized KV cache (`--cache-type-k q8_0 --cache-type-v q8_0`), `--ctx-size 2048`, `--parallel 1` | Cuts KV RAM by ~50% |
| **Chat History** | Stored privately in each visitor's browser `localStorage` (with Export `.md` & Clear All) | **0 MB on server** |
| **Concurrency Guard** | `asyncio.Semaphore(1)` generation queue + per-IP sliding-window rate limiter | Prevents CPU thrashing & OOM |
| **Streaming UX** | Real-time Server-Sent Events (SSE) + instant abort on **Stop** | Snappy even on 1 OCPU |

### Supported Tiny GGUF Models

| Preset (`LLAMA_MODEL_PRESET`) | Model | File Size | Est. RAM | Deep Think | Best For |
|---|---|---|---|---|---|
| `qwen3-0.6b-q5` *(default)* | **Qwen 3 0.6B** (`Q5_K_M`) | ~444 MB | ~600 MB | Yes | **Best overall for 1 GB RAM** — sharper precision + Fast & Deep Think |
| `qwen3-0.6b-q6` | **Qwen 3 0.6B** (`Q6_K`) | ~495 MB | ~660 MB | Yes | Maximum near-lossless precision inside 1 GB RAM (with 2 GB swap) |
| `qwen3-0.6b` | Qwen 3 0.6B (`Q4_K_M`) | ~397 MB | ~550 MB | Yes | Faster & lighter Q4 variant with Fast & Deep Think |
| `qwen2.5-0.5b` | Qwen 2.5 0.5B Instruct (`Q4_K_M`) | ~469 MB | ~600 MB | No | Classic lightweight instruct model |
| `smollm2-360m` | SmolLM2 360M Instruct (`Q4_K_M`) | ~271 MB | ~420 MB | No | Faster token/sec & extra RAM headroom |
| `smollm2-135m` | SmolLM2 135M Instruct (`Q4_K_M`) | ~105 MB | ~220 MB | No | Ultra-lightweight & maximum speed |

---

## Key Features

- **100% Self-Hosted & Private**: No OpenAI/Gemini/Anthropic API keys, no usage limits, and zero visitor chat data stored on your server.
- **Free Live Web Search + Sources**: Toggle **Web Search** in the composer to fetch live web + Wikipedia snippets (zero API keys) and render clickable source citation chips right above the answer.
- **Built-In Exact Math Verification**: Arithmetic and scientific calculations are computed safely in Python AST (<1 ms, 0 MB RAM) and injected as verified context so the small local LLM never misses arithmetic.
- **Fast Mode + Deep Think Mode**: Toggle Qwen 3's chain-of-thought reasoning right from the composer bar — reasoning streams into a collapsible *Thought Process* panel above the final answer.
- **ChatGPT-Style Web UI**: Served directly by FastAPI (zero Node.js build step), with dark/light themes, browser `localStorage` history, Markdown rendering, syntax-highlighted code blocks with 1-click Copy, **Export `.md`**, **Stop Generation**, **Regenerate**, and live `tok/s` telemetry.
- **Smart General Assistant**: One unified assistant that automatically tunes sampling temperature (`0.35` for code/math, `0.8` for creative writing, `0.6` for everyday chat) with zero mode-switching clutter.
- **OpenAPI / Swagger UI**: Interactive API docs automatically available at `/docs`.

---

## Quick Start (Local Development)

### 1. Create virtual environment & install dependencies

```bash
python -m venv .venv

# Windows (Git Bash)
source .venv/Scripts/activate

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Download `llama-server` & Qwen 3 0.6B Q5_K_M GGUF (no compiler needed!)

```bash
python scripts/setup_runtime.py --model qwen3-0.6b-q5
```

*(Want max precision? Pass `--model qwen3-0.6b-q6`. Want lighter/faster? Pass `--model qwen3-0.6b` or `--model smollm2-360m` and update `LLAMA_MODEL_PRESET` in `.env`.)*

### 3. Configure environment & run FastAPI

```bash
cp .env.example .env
fastapi dev app/main.py
```

Open **http://127.0.0.1:8000** in your browser!
*(In local dev, `AUTO_START_LLAMA_SERVER=true` automatically starts and stops `llama-server` with FastAPI.)*

---

## Deploying to Oracle Cloud Always Free (AMD 1 GB RAM, 1 OCPU, Ubuntu)

### 1. System packages & 2 GB Swapfile (strongly recommended)

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y python3 python3-pip python3-venv git nginx curl iptables-persistent

# Add 2 GB swap as safety cushion for 1 GB RAM
sudo fallocate -l 2G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
echo 'vm.swappiness=10' | sudo tee -a /etc/sysctl.conf
sudo sysctl -p
```

### 2. Clone repo, install Python deps & download runtime

```bash
git clone https://github.com/<your-username>/ai_chatbot_fastapi.git
cd ai_chatbot_fastapi

python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Downloads prebuilt Ubuntu x64 llama-server + Qwen3-0.6B Q5_K_M GGUF (444 MB)
python scripts/setup_runtime.py --model qwen3-0.6b-q5
```

### 3. Create production `.env`

```bash
cp .env.example .env
nano .env
```

Set these production values in `.env`:
```env
APP_ENV=production
AUTO_START_LLAMA_SERVER=false
LLAMA_MODEL_PRESET=qwen3-0.6b-q5
ENABLE_WEB_SEARCH=true
```

### 4. Install systemd services (separate `llama-server` + FastAPI)

```bash
sudo cp deploy/llama-server.service /etc/systemd/system/
sudo cp deploy/chatbot-api.service /etc/systemd/system/

sudo systemctl daemon-reload
sudo systemctl enable --now llama-server
sudo systemctl enable --now chatbot-api

# Verify both services are healthy
sudo systemctl status llama-server chatbot-api
curl -s http://127.0.0.1:8000/api/health
```

### 5. Configure Nginx (SSE-ready) & HTTPS with Certbot

Update `server_name` in `deploy/nginx-chatbot.conf`, then install it:

```bash
sudo cp deploy/nginx-chatbot.conf /etc/nginx/sites-available/chatbot
sudo ln -sf /etc/nginx/sites-available/chatbot /etc/nginx/sites-enabled/chatbot
sudo nginx -t && sudo systemctl reload nginx

# Open HTTP/HTTPS ports in Oracle Ubuntu iptables
sudo iptables -I INPUT 5 -p tcp --dport 80 -j ACCEPT
sudo iptables -I INPUT 5 -p tcp --dport 443 -j ACCEPT
sudo netfilter-persistent save

# Enable free Let's Encrypt SSL
sudo certbot --nginx -d your-domain.example.com
```

---

## Running Tests

```bash
pytest -v
```
