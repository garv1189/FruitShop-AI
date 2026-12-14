# 🍎 FruitShop AI (beginner version)

A tiny app for a fruit & vegetable seller:
- 📸 Take a photo -> AI counts the items -> stock updates (you can correct it)
- 🩺 Pick a fruit/vegetable + a medical condition (e.g. diabetes) -> AI says whether it is OK to eat

Uses **one free API: [Groq](https://groq.com)**, which hosts the open-source
**Meta Llama 4 Scout** model (understands photos and text). No credit card needed.

## Setup (4 steps)
1. Install Python 3.9+
2. Get a free API key: https://console.groq.com/keys  (starts with `gsk_`)
3. Install the libraries:
   ```
   pip install -r requirements.txt
   ```
4. Start the app:
   ```
   streamlit run app.py
   ```
   Then paste your key into the sidebar box. (Or set it once instead:
   Mac/Linux `export GROQ_API_KEY=gsk_...`, Windows `set GROQ_API_KEY=gsk_...`)

## Files
- `app.py` – the whole app (about 100 lines)
- `stock.json` – created automatically; your stock is saved here

## Tips
- Small models can miscount, so the detected list is editable before saving.
- "Model not found" error? Groq sometimes retires models. Pick a current vision model at
  https://console.groq.com/docs/models and run with `GROQ_MODEL=<model-id>`.
- Never share your API key or upload it to GitHub.
- Answers are general information, not medical advice.
