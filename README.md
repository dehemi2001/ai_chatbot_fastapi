# LocalAI Chat — 100% Self-Hosted FastAPI AI Chatbot

A modern, self-hosted conversational AI chatbot built with **FastAPI (`fastapi[standard]`)** and **llama.cpp (`llama-server`)**, engineered specifically to run reliably on an **Oracle Cloud Always Free AMD Instance (Ubuntu, 1 GB RAM, 1 OCPU)** with **zero external API keys, zero usage limits, and zero cloud AI costs**.

---

## Why This Architecture?

Running an LLM inside **1 GB RAM and 1 OCPU** requires careful engineering:

| Component | Design Choice | Approx. RAM |
|---|---|---|
| **Web & API Layer** | FastAPI (`fastapi[standard]`) + async `httpx` + `aiosqlite` (WAL) | ~45–60 MB |
| **Inference Engine** | Prebuilt native C++ `llama-server` (zero Python GIL overhead, zero C++ build step) | ~450–560 MB (Qwen 2.5 0.5B Q4_K_M) |
| **KV-Cache Optimization** | Quantized KV cache (`--cache-type-k q8_0 --cache-type-v q8_0`), `--ctx-size 2048`, `--parallel 1` | Saves ~50% KV RAM |
| **Concurrency Guard** | `asyncio.Semaphore(1)` generation queue + per-IP sliding-window rate limiter | Prevents CPU thrashing & OOM |
| **Streaming UX** | Real-time Server-Sent Events (SSE) + instant abort on **Stop** | Feels fast even at 8–15 tok/s |

### Supported Tiny GGUF Models

| Preset (`LLAMA_MODEL_PRESET`) | Model | File Size | Est. RAM | Best For |
|---|---|---|---|---|
| `qwen2.5-0.5b` *(default)* | Qwen 2.5 0.5B Instruct (`Q4_K_M`) | ~469 MB | ~600 MB | Best reasoning, coding & multilingual quality on 1 GB RAM |
| `smollm2-360m` | SmolLM2 360M Instruct (`Q4_K_M`) | ~271 MB | ~420 MB | Faster token/sec & extra RAM headroom |
| `smollm2-135m` | SmolLM2 135M Instruct (`Q4_K_M`) | ~105 MB | ~220 MB | Ultra-lightweight & maximum speed |

---

## Key Features

- **100% Self-Hosted**: No OpenAI/Gemini/Anthropic API keys, no rate quotas, no third-party data sharing.
- **ChatGPT-Style Web UI**: Served directly by FastAPI (no Node.js build step), featuring dark/light themes, Markdown rendering, syntax-highlighted code blocks with 1-click Copy, Stop Generation, Regenerate, and live `tok/s` telemetry.
- **Assistant Modes (Personas)**: Switch between *General Assistant*, *Code Helper*, *Study Tutor*, and *Creative Writer*.
- **Public Demo Ready**: Anonymous persistent sessions stored in SQLite via `HttpOnly` cookie, per-IP rate limiting, prompt length caps, and single-slot CPU queueing with live queue position feedback.
- **OpenAPI / Swagger UI**: Interactive API docs automatically available at `/docs`.

---

## Quick Start (Local Development)

### 1. Create virtual environment & install dependencies

```bash
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Download `llama-server` & GGUF model (no compiler needed!)

```bash
python scripts/setup_runtime.py --model qwen2.5-0.5b
```

*(Prefer faster/lighter? Pass `--model smollm2-360m` and set `LLAMA_MODEL_PRESET=smollm2-360m` in `.env`.)*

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

# Downloads prebuilt Ubuntu x64 llama-server + Qwen2.5-0.5B Q4_K_M GGUF
python scripts/setup_runtime.py --model qwen2.5-0.5b
```

### 3. Create production `.env`

```bash
cp .env.example .env
nano .env
```

Set these production values in `.env`:
```env
APP_ENV=production
COOKIE_SECURE=true
AUTO_START_LLAMA_SERVER=false
LLAMA_MODEL_PRESET=qwen2.5-0.5b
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
