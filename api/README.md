# api/

The Python backend (FastAPI) for the website will live here. It will run the flow model for a
chosen vent, return paths and scores as JSON, and call the LLM with the server-side
`LLM_API_KEY` so the key never reaches the browser. It is planned to be hosted on Railway.
