# VLM Auto-labeling

Семинарское ДЗ курса «Проектирование архитектур нейросетей» (seminar_05).
Авторазметка изображений vision-language моделью: на каждую картинку
генерируется текстовое описание, результат пишется в `dataset.jsonl`.

## Что внутри
- `vlm_autolabel.py`: скрипт разметки. Два бэкенда: OpenAI-совместимый API
  (прокси или GitHub Models) и локальный Qwen2.5-VL.
- `dataset.jsonl`: результат разметки, 174 подписи в формате `{"image", "text"}`.

## Запуск
```
set VLM_BASE_URL=...
set VLM_API_KEY=...
set VLM_MODEL=...
python vlm_autolabel.py --image_dir data --out dataset.jsonl --task caption
```
Есть `--resume` (дописать остаток), `--sleep` и `--retries` против лимитов API.

## Результат
Размечено 174/174 изображения, описания на русском. Сами изображения это
датасет семинара (в репозиторий не кладутся).
