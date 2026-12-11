.PHONY: up down logs produce test lint type replay train clean

up:            ## start redpanda, redis, api, worker (demo profile adds producer)
	docker compose up -d --build

down:          ## stop everything, keep volumes
	docker compose down

logs:
	docker compose logs -f --tail=100

produce:       ## replay ULB creditcard.csv into the transactions topic (run on host)
	python -m fraudstream.producer.generate --csv artifacts/data/creditcard.csv --events-per-second 200

test:
	python -m pytest -m "not slow"

lint:
	ruff check src tests

type:
	mypy src

replay:        ## full prequential backtest; writes artifacts/report.json
	python -m fraudstream.backtest.replay --data-dir artifacts/data --out artifacts/report.json

train:         ## train IF/AE/MLP on the offline corpus, register artifacts
	python -m fraudstream.model.registry --data-dir artifacts/data --model-dir artifacts/models

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache artifacts/report.json
	docker compose down -v
