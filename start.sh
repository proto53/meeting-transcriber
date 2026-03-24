#!/bin/bash

# ── Colors ──────────────────────────────────────────────────
GREEN='\033[0;32m'
CYAN='\033[0;36m'
YELLOW='\033[1;33m'
BOLD='\033[1m'
RESET='\033[0m'

# ── Header ──────────────────────────────────────────────────
clear
echo ""
echo -e "${BOLD}${CYAN}╔══════════════════════════════════════════╗${RESET}"
echo -e "${BOLD}${CYAN}║       🎙️  Meeting Transcriber             ║${RESET}"
echo -e "${BOLD}${CYAN}╚══════════════════════════════════════════╝${RESET}"
echo ""

# ── Navigate to app folder ───────────────────────────────────
cd ~/meeting-transcriber || { echo "❌ Could not find ~/meeting-transcriber"; exit 1; }

# ── Activate virtual environment ────────────────────────────
echo -e "${YELLOW}▶ Activating virtual environment...${RESET}"
source venv/bin/activate || { echo "❌ venv not found. Run setup first."; exit 1; }

# ── Show access info ─────────────────────────────────────────
echo ""
echo -e "${GREEN}${BOLD}✅ Ready! Open your browser and go to:${RESET}"
echo ""
echo -e "   ${BOLD}${CYAN}http://127.0.0.1:5050${RESET}"
echo ""
echo -e "${YELLOW}   Press Ctrl+C to stop the server${RESET}"
echo ""
echo -e "────────────────────────────────────────────"
echo ""

# ── Launch Flask app ─────────────────────────────────────────
python3 app.py
