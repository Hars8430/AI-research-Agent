.PHONY: install install-dev test demo demo-auto run app clean

install:
	pip install -e .

install-dev:
	pip install -e ".[dev,ui,groq]"

test:
	pytest -q

# Offline demo — no API keys required
demo:
	python -m research_agent --topic "retrieval-augmented generation" --mock

demo-auto:
	python -m research_agent --topic "vector databases" --mock --auto -o report.md

# Live run (needs .env with OPENAI_API_KEY + TAVILY_API_KEY)
run:
	python -m research_agent

app:
	streamlit run app/streamlit_app.py

clean:
	rm -rf build dist *.egg-info .pytest_cache && find . -name __pycache__ -type d -prune -exec rm -rf {} +
