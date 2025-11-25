# ThreatNet: A Multi-Class Dataset and Instruction-Tuned Framework for Human Life Threat Detection
This repository provides a complete implementation for fine-tuning a Large Language Model (LLM) for a custom threat detection dataset. The model is trained for classifying textual data into multiple threat categories and evaluated using various methods, including LoRA fine-tuning, zero-shot, and few-shot approaches.

## Overview

This project involves the following steps:

1. **Dataset Preprocessing**: Load and preprocess a threat classification dataset.
2. **Model Setup**: Fine-tune an LLM on the dataset.
3. **Evaluation**: Evaluate the model using different methods (LoRA fine-tuning, zero-shot, and few-shot).
4. **Metrics Computation**: Compute metrics such as accuracy, precision, recall, F1-score, and confusion matrix.
5. **Results**: Save detailed results, including per-class metrics and comparison of methods.

## Dataset

The dataset used in this project is a custom **ThreatNet**. The dataset must contain at least two columns:

- **Comment Text**: The textual content to be classified.
- **Label**: The threat level of the comment, with the following categories:
  - `non-threat`
  - `weak threat`
  - `moderate threat`
  - `strong threat`
  - `public threat`

The dataset should be formatted as follows:

| Comment Text        | Label         |
|---------------------|---------------|
| This is a threat    | strong threat |
| Not a threat        | non-threat    |
| Something moderate  | moderate threat |
| Weak threat alert   | weak threat   |
| Urgent public threat | public threat |

## Requirements

To run the project, you'll need the following dependencies:

- Python 3.8+
- PyTorch 1.8+
- Hugging Face Transformers
- PeFT (for LoRA)
- Matplotlib
- Seaborn
- Pandas
- Scikit-learn
- TQDM

You can install the required dependencies using `pip`:

```bash
pip install torch transformers peft datasets scikit-learn matplotlib seaborn pandas tqdm

Project Structure

/threat_classification
├── data/
│   └── threat_dataset.csv         # Your dataset
├── model/
│   └── llm-model                  # Pre-trained LLM model directory
├── output/
│   └── llm_model_finetuned_20     # Fine-tuned model and results
├── scripts/
│   └── train_model.py             # Script to train and evaluate the model
└── README.md                      # This README file


Setup Instructions

1. Dataset Preparation

Place your dataset file (threat_dataset.csv) in the data/ directory.

2. Pre-trained Model

This project assumes you are using a Large Language Model (LLM) for fine-tuning. You need to provide the pre-trained LLM model, which will be fine-tuned on the dataset.

Download the pre-trained LLM model (e.g., from Hugging Face) and place it in the model/ directory.

The llm-model directory should contain the model weights and configuration files.

3. Fine-Tuning the Model

Once the dataset and model are set up, you can start fine-tuning the LLM using the following command:

python scripts/train_model.py

This script will:

Load the dataset from the data/ directory.

Load the pre-trained LLM model from the model/ directory.

Tokenize the dataset and split it into training, validation, and test sets.

Fine-tune the model with LoRA configuration, if supported.

Save the fine-tuned model in the output/ directory.

4. Prompt-based Evaluation (Zero-shot and Few-shot)

The model will be evaluated in three ways:

LoRA Fine-tuning: Trained on the dataset with LoRA configuration.

Zero-shot: Using the LLM model without fine-tuning.

Few-shot: Using a few-shot approach, where the model is provided with a few examples for classification.

Results for all methods will be saved in the output/ directory.

5. Results

Once the model finishes training and evaluation, the following results will be saved:

Training Loss and Validation Accuracy: Plotted and saved as training_history.png.

Test Set Results: Accuracy, Macro F1, and Weighted F1 scores, saved as finetune_results.csv.

Per-class Metrics: Precision, Recall, F1, and Support for each class, saved as per_class_results.csv.

Confusion Matrix: For each evaluation method, saved as .png images in the output/ directory.

Comprehensive Comparison: Comparison between methods (LoRA, Zero-shot, Few-shot), saved as comprehensive_method_comparison.csv and plotted as a bar chart.

Summary Report: A text summary of the experiment, saved as experiment_summary.txt.

Evaluation Metrics

The following metrics are computed during the evaluation:

Accuracy: The overall accuracy of the model.

Macro Precision: Precision averaged across all classes.

Macro Recall: Recall averaged across all classes.

Macro F1: F1 score averaged across all classes.

Weighted Precision: Precision weighted by class support.

Weighted Recall: Recall weighted by class support.

Weighted F1: F1 score weighted by class support.

Additionally, confusion matrices are generated for each evaluation method.

Fine-Tuning with LoRA

LoRA (Low-Rank Adaptation) is applied to the embedding and classifier layers of the LLM. If LoRA fine-tuning is successful, it will be reported in the output. If not, the training proceeds without LoRA.

Results Summary

The final results are summarized in the experiment_summary.txt file. It includes:

Dataset information

Test set metrics (accuracy, macro F1, weighted F1)

Best validation accuracy

Class distribution

A comparison of different evaluation methods

Conclusion

This repository provides a comprehensive pipeline for fine-tuning and evaluating an LLM for threat classification tasks. You can use it as a template to train models for similar text classification tasks with custom datasets.

