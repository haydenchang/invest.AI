.PHONY: run test build-index build-investors-index

run:
	python main.py

test:
	python validate_api.py

build-index:
	python build_index.py

build-investors-index:
	python build_investors_index.py
