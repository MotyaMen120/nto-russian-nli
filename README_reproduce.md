# Воспроизводимое решение (Russian NLI / Fact-Checking)

## Запуск (офлайн, NVIDIA T4 16 GB, <= 4 часа)
1. Поместите `train.csv` и `test.csv` в текущую папку.
2. Укажите путь к локально предзагруженной модели `Qwen/Qwen2.5-7B-Instruct`:
   ```bash
   python reproduce_99.py --model-dir ./models_cache/Qwen__Qwen2.5-7B-Instruct
   ```
3. Итоговый файл ответов сохраняется в `submission.csv`.
