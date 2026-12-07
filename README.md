# Assignment 1: Detecting Scientific Conflicts with Prompting (Gemini)

This repository contains the gold-label dataset, Gemini prompting scripts, and generated JSON outputs for detecting scientific disagreements across three computer science paper pairs.

## Repository Structure
- `data/`: Gold-label JSON files (`gold_pair1.json`, `gold_pair2.json`, `gold_pair3.json`)
- `outputs/`: Generated JSON predictions from each prompting strategy
- `run_experiment.py`: Script running Strategy 1 (Zero-Shot) and Strategy 2 (Few-Shot Structured Comparison) using `gemini-2.5-flash`
- `requirements.txt`: Python dependencies

## Setup & Usage (Windows PowerShell)
1. Install dependencies:
   ```powershell
   python -m pip install -r requirements.txt
   ```
2. Set your Gemini API key from Google AI Studio (`aistudio.google.com/apikey`):
   ```powershell
   $env:GEMINI_API_KEY="AIzaSy-your-secret-key"
   ```
3. Run the experiment:
   ```powershell
   python run_experiment.py
   ```
