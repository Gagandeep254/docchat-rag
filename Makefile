.PHONY: install ingest test lint api ui eval eval-retrieval docker

install:
	pip install -e ".[dev]"

ingest:
	docchat ingest data/docs

test:
	pytest -q

lint:
	ruff check .

api:
	uvicorn docchat.api:app --reload

ui:
	streamlit run app/streamlit_app.py

eval:
	docchat eval

eval-retrieval:
	docchat eval --no-generate

docker:
	docker compose up --build
