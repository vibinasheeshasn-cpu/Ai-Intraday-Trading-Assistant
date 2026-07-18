.PHONY: test run dashboard
test:
	pytest -q
run:
	uvicorn backend.main:app --reload
dashboard:
	streamlit run dashboard/app.py
