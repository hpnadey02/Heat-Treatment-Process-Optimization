# Smart Heat-Treatment Optimization Agent

Autonomous advisory system for furnace heat-treatment optimization with RAG, digital twin simulation, hardness prediction, RL optimization, Google Cloud integration, and human approval logging.

## Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## Inputs

- Local process documents: `documents/`
- ASM handbook source: `F:\data\Metallurgy` or `ASM_SOURCE_DIR` in `.env`
- Google service account: `credentials.json` at project root or uploaded in the Cloud tab
- Streamlit Cloud secrets: copy `.streamlit/secrets.example.toml` to `.streamlit/secrets.toml`

## Safety

The optimizer only produces advisory control actions. The Streamlit approval gate records `approve`, `reject`, and `modify` decisions before any plant execution step can be implemented.

