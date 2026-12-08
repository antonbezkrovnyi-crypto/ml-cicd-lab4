# ml-cicd-lab4

Застосунок з ML-моделлю (класифікація вина) для практичного проєкту №4: CI/CD/CT pipeline.

- `app.py`: HTTP API (`GET /health`, `POST /predict`)
- `train.py`: навчання моделі
- `tests/`: тести pytest
- `Dockerfile`: збірка образу застосунку
- `.github/workflows/ci.yaml`: workflow GitHub Actions