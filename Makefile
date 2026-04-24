.PHONY: upload embed index deploy query pipeline clean

upload:
	uv run --no-project python upload_docs.py

embed:
	uv run --no-project python chunk_and_embed.py

index:
	uv run --no-project python create_index.py

deploy:
	uv run --no-project python deploy_index.py

query:
	uv run --no-project python query.py

pipeline: upload embed index deploy
	@echo "Pipeline complete. Run 'make query' to search."

clean:
	@echo "Use cleanup.py to tear down GCP resources"
