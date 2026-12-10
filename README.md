# LLM Fine-Tuning with Hugging Face - Step by Step

One Python file per course topic. Every file is standalone and commented step by step.

| # | File | Topic |
|---|------|-------|
| 01 | 01_introduction_to_fine_tuning.py | Introduction to Fine Tuning |
| 02 | 02_prompt_engineering_vs_rag_vs_finetuning.py | Prompt Engineering vs RAG vs Fine-Tuning |
| 03 | 03_llm_training_pipeline.py | LLM Training Pipeline |
| 04 | 04_types_of_fine_tuning.py | Types of Fine Tuning |
| 05 | 05_hardware_and_environment_setup.py | Hardware and Environment Setup |
| 06 | 06_choosing_the_right_base_model.py | Choosing the Right Base Model |
| 07 | 07_understanding_datasets_for_fine_tuning.py | Understanding Datasets for Fine-Tuning |
| 08 | 08_creating_and_preparing_your_own_dataset.py | Creating and Preparing Your Own Dataset |
| 09 | 09_tokenization_and_chat_templates.py | Tokenization & Chat Templates |
| 10 | 10_lora_and_qlora_configuration.py | LoRA and QLoRA Configuration |
| 11 | 11_fine_tune_your_first_llm.py | Fine Tune Your First LLM (Hands-on) |
| 12 | 12_monitoring_and_overfitting.py | Monitoring and Overfitting |
| 13 | 13_evaluating_the_model.py | Evaluating the Model |
| 14 | 14_merge_lora_and_saving_model.py | Merge LoRA and Saving Model |
| 15 | 15_running_model_inference.py | Running Model Inference |
| 16 | 16_building_model_as_an_api_with_fastapi.py | Building Model as an API with FastAPI |

## Quick start
```bash
pip install -r requirements.txt
python 08_creating_and_preparing_your_own_dataset.py   # creates data/train.jsonl + data/val.jsonl
python 11_fine_tune_your_first_llm.py                  # trains LoRA adapter -> outputs/lora-adapter
python 13_evaluating_the_model.py
python 14_merge_lora_and_saving_model.py               # -> outputs/merged-model
python 16_building_model_as_an_api_with_fastapi.py     # API on :8000/docs
```
Files 01-07, 09, 10 are learning/demo scripts and can run in any order.
Training order: 08 -> 11 (or 12) -> 13 -> 14 -> 15 -> 16.

Default model: `HuggingFaceTB/SmolLM2-135M-Instruct` (very light, runs fine on CPU).
Change `BASE_MODEL` at the top of each file to use a bigger model.
