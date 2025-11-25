import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq
from datasets import Dataset, DatasetDict
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os
from datetime import datetime
from torch.utils.data import DataLoader
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Disable tokenizers parallelism to avoid forking issues
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Set random seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Define paths
dataset_path = "/home/ahmad/Owais/Journal_Threat/dataset/threat_dataset.csv"
model_path = "/home/ahmad/Owais/Journal_Threat/model/flan-t5-base"
output_dir = "./flan_t5_base_finetuned_20"
os.makedirs(output_dir, exist_ok=True)

# Define label mapping
label_map = {
    'non-threat': 0,
    'weak threat': 1,
    'moderate threat': 2,
    'strong threat': 3,
    'public threat': 4
}
num_labels = len(label_map)
inverse_label_map = {v: k for k, v in label_map.items()}

print("Loading dataset...")
# Load dataset
df = pd.read_csv(dataset_path)
df['Label'] = df['Label'].map(label_map)
dataset = Dataset.from_pandas(df)

# Split dataset
train_val_test = dataset.train_test_split(test_size=0.3, seed=42)
train_val = train_val_test['train'].train_test_split(test_size=0.2, seed=42)
dataset_dict = DatasetDict({
    'train': train_val['train'],
    'validation': train_val['test'],
    'test': train_val_test['test']
})

print("Loading tokenizer and model...")
# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(model_path)

# FLAN-T5 uses pad_token as pad_token, but let's ensure it's set
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Load model
model = AutoModelForSeq2SeqLM.from_pretrained(
    model_path, 
    torch_dtype=torch.float32,
    device_map="auto"
)

print(f"Model loaded on device: {model.device}")

# Prepare data for text-to-text fine-tuning
def preprocess_function(examples):
    # Create input text
    inputs = [f"classify threat level: {text}" for text in examples['Comment Text']]
    
    # Create target text (labels as text)
    targets = [inverse_label_map[label] for label in examples['Label']]
    
    # Tokenize inputs
    model_inputs = tokenizer(
        inputs, 
        truncation=True, 
        padding=True, 
        max_length=256,
        return_tensors="pt"
    )
    
    # Tokenize targets
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(
            targets,
            truncation=True,
            padding=True,
            max_length=16,
            return_tensors="pt"
        )
    
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

print("Tokenizing dataset...")
tokenized_datasets = dataset_dict.map(preprocess_function, batched=True)

# Remove unnecessary columns
tokenized_datasets = tokenized_datasets.remove_columns(["Comment Text", "Label"])
tokenized_datasets.set_format("torch")

# Function to parse model output
def parse_model_output(output):
    output = output.lower().strip()
    for label in label_map.keys():
        if label in output:
            return label_map[label]
    return label_map['non-threat']

# Custom training function for FLAN-T5
def custom_train_loop(model, train_dataset, val_dataset, tokenizer, output_dir, num_epochs=5):
    # Data collator for seq2seq
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        return_tensors="pt"
    )
    
    # Data loaders
    train_dataloader = DataLoader(
        train_dataset, 
        batch_size=8,
        collate_fn=data_collator, 
        shuffle=True,
        pin_memory=True
    )
    
    val_dataloader = DataLoader(
        val_dataset, 
        batch_size=8,
        collate_fn=data_collator,
        pin_memory=True
    )
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-5,
        weight_decay=0.01
    )
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    # Training history
    train_history = {
        'train_loss': [],
        'val_loss': [],
        'learning_rate': []
    }
    
    print("Starting training...")
    
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        progress_bar = tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")
        
        for step, batch in enumerate(progress_bar):
            # Move batch to device
            batch = {k: v.to(model.device) for k, v in batch.items()}
            
            # Forward pass
            outputs = model(**batch)
            loss = outputs.loss
            
            # Backward pass
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            
            total_loss += loss.item()
            current_lr = optimizer.param_groups[0]['lr']
            progress_bar.set_postfix({
                'loss': loss.item(),
                'lr': f'{current_lr:.2e}'
            })
        
        # Update learning rate
        scheduler.step()
        
        avg_train_loss = total_loss / len(train_dataloader)
        train_history['train_loss'].append(avg_train_loss)
        train_history['learning_rate'].append(current_lr)
        
        # Validation
        model.eval()
        val_loss = 0
        
        with torch.no_grad():
            for batch in val_dataloader:
                batch = {k: v.to(model.device) for k, v in batch.items()}
                outputs = model(**batch)
                val_loss += outputs.loss.item()
        
        avg_val_loss = val_loss / len(val_dataloader)
        train_history['val_loss'].append(avg_val_loss)
        
        print(f"Epoch {epoch+1}: Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, LR: {current_lr:.2e}")
        
        # Save checkpoint
        checkpoint_dir = os.path.join(output_dir, f"checkpoint-epoch-{epoch+1}")
        os.makedirs(checkpoint_dir, exist_ok=True)
        model.save_pretrained(checkpoint_dir)
        tokenizer.save_pretrained(checkpoint_dir)
    
    # Save final model
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    return model, train_history

# Compute metrics function with all required metrics
def compute_metrics(labels, preds):
    precision, recall, f1, support = precision_recall_fscore_support(labels, preds, average=None)
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(labels, preds, average='macro')
    weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(labels, preds, average='weighted')
    acc = accuracy_score(labels, preds)
    
    class_distribution = np.bincount(labels, minlength=num_labels) / len(labels)
    
    return {
        'ACC': acc,
        'wavg_PRE': weighted_precision,
        'wavg_REC': weighted_recall,
        'wavg_F1': weighted_f1,
        'mavg_PRE': macro_precision,
        'mavg_REC': macro_recall,
        'mavg_F1': macro_f1,
        'precision_per_class': precision.tolist(),
        'recall_per_class': recall.tolist(),
        'f1_per_class': f1.tolist(),
        'support_per_class': support.tolist(),
        'class_distribution': class_distribution.tolist()
    }

# Train the model
print("Starting fine-tuning...")
trained_model, training_history = custom_train_loop(
    model=model,
    train_dataset=tokenized_datasets['train'],
    val_dataset=tokenized_datasets['validation'],
    tokenizer=tokenizer,
    output_dir=output_dir,
    num_epochs=20
)

# Evaluate fine-tuned model on test set
print("Evaluating fine-tuned model on test set...")

def evaluate_finetuned_model(model, dataset, tokenizer):
    model.eval()
    predictions = []
    true_labels = []
    
    for example in tqdm(dataset, desc="Evaluating fine-tuned model"):
        # Create input
        input_text = f"classify threat level: {example['Comment Text']}"
        inputs = tokenizer(input_text, return_tensors="pt", truncation=True, max_length=256).to(model.device)
        
        # Generate prediction
        with torch.no_grad():
            outputs = model.generate(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                max_length=16,
                num_beams=2,
                early_stopping=True
            )
        
        # Decode prediction
        pred_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        pred_label = parse_model_output(pred_text)
        
        predictions.append(pred_label)
        true_labels.append(example['Label'])
    
    return predictions, true_labels

# Evaluate on test set
test_predictions, test_labels = evaluate_finetuned_model(
    trained_model, 
    dataset_dict['test'], 
    tokenizer
)

# Compute test metrics
test_metrics = compute_metrics(test_labels, test_predictions)
print("\nFine-tuned Model Test Results:")
print(f"ACC: {test_metrics['ACC']:.4f}")
print(f"wavg_PRE: {test_metrics['wavg_PRE']:.4f}")
print(f"wavg_REC: {test_metrics['wavg_REC']:.4f}")
print(f"wavg_F1: {test_metrics['wavg_F1']:.4f}")
print(f"mavg_PRE: {test_metrics['mavg_PRE']:.4f}")
print(f"mavg_REC: {test_metrics['mavg_REC']:.4f}")
print(f"mavg_F1: {test_metrics['mavg_F1']:.4f}")

# Save fine-tuning results
print("Saving fine-tuning results...")
results_df = pd.DataFrame({
    'Metric': ['ACC', 'wavg_PRE', 'wavg_REC', 'wavg_F1', 'mavg_PRE', 'mavg_REC', 'mavg_F1'],
    'Value': [
        test_metrics['ACC'],
        test_metrics['wavg_PRE'],
        test_metrics['wavg_REC'],
        test_metrics['wavg_F1'],
        test_metrics['mavg_PRE'],
        test_metrics['mavg_REC'],
        test_metrics['mavg_F1']
    ]
})
results_df.to_csv(os.path.join(output_dir, 'finetune_results.csv'), index=False)

# Generate confusion matrix for fine-tuned model
print("Generating confusion matrix for fine-tuned model...")
cm = confusion_matrix(test_labels, test_predictions)
plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=label_map.keys(), 
            yticklabels=label_map.keys())
plt.title('Confusion Matrix - Fine-tuned Model (FLAN-T5-Base)')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'confusion_matrix_finetuned.png'), dpi=300, bbox_inches='tight')
plt.close()

# Plot training history
print("Plotting training history...")
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(training_history['train_loss'], label='Training Loss', marker='o')
plt.plot(training_history['val_loss'], label='Validation Loss', marker='o')
plt.title('Training and Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(training_history['learning_rate'], label='Learning Rate', marker='o', color='green')
plt.title('Learning Rate')
plt.xlabel('Epochs')
plt.ylabel('LR')
plt.yscale('log')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'training_history.png'), dpi=300, bbox_inches='tight')
plt.close()

print("\nFine-tuning completed! Continuing with prompt-based evaluation...")

# Load base model for prompt-based evaluations
print("Loading base model for prompt-based evaluations...")
base_model = AutoModelForSeq2SeqLM.from_pretrained(
    model_path, 
    torch_dtype=torch.float32, 
    device_map="auto"
)
base_tokenizer = AutoTokenizer.from_pretrained(model_path)

# Function for few-shot evaluation
def evaluate_few_shot(model, tokenizer, test_dataset, train_dataset, num_shots):
    print(f"\nPerforming {num_shots}-shot evaluation...")
    
    # Select balanced few-shot examples
    few_shot_samples = []
    shots_per_class = max(1, num_shots // num_labels)
    
    for label in range(num_labels):
        label_samples = train_dataset.filter(lambda x: x['Label'] == label)
        if len(label_samples) > 0:
            selected_samples = label_samples.select(range(min(shots_per_class, len(label_samples))))
            few_shot_samples.extend(selected_samples)
    
    # Build examples text
    examples_text = ""
    for sample in few_shot_samples:
        examples_text += f"Comment: {sample['Comment Text']}\nThreat Level: {inverse_label_map[sample['Label']]}\n\n"
    
    predictions = []
    true_labels = []
    
    for example in tqdm(test_dataset, desc=f"{num_shots}-shot evaluation"):
        comment = example['Comment Text']
        true_label = example['Label']
        
        # Create prompt with few-shot examples
        prompt = f"""Classify the threat level of comments into these categories: non-threat, weak threat, moderate threat, strong threat, or public threat.

Examples:
{examples_text}
Now classify this comment:
Comment: {comment}
Threat Level: """
        
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs, 
                max_new_tokens=16,
                do_sample=False,
                temperature=0.1,
                num_return_sequences=1
            )
        
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        predicted_label = parse_model_output(generated_text)
        
        predictions.append(predicted_label)
        true_labels.append(true_label)
    
    return predictions, true_labels

# Function for zero-shot evaluation
def evaluate_zero_shot(model, tokenizer, test_dataset):
    print("Performing zero-shot evaluation...")
    
    predictions = []
    true_labels = []
    
    for example in tqdm(test_dataset, desc="Zero-shot evaluation"):
        comment = example['Comment Text']
        true_label = example['Label']
        
        # Create zero-shot prompt
        prompt = f"""Classify the threat level of this comment into one of these categories: non-threat, weak threat, moderate threat, strong threat, or public threat.

Comment: {comment}
Threat Level: """
        
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs, 
                max_new_tokens=16,
                do_sample=False,
                temperature=0.1,
                num_return_sequences=1
            )
        
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        predicted_label = parse_model_output(generated_text)
        
        predictions.append(predicted_label)
        true_labels.append(true_label)
    
    return predictions, true_labels

# Perform all evaluations
all_results = {}

# Zero-shot evaluation
zero_shot_predictions, zero_shot_labels = evaluate_zero_shot(base_model, base_tokenizer, dataset_dict['test'])
zero_shot_metrics = compute_metrics(zero_shot_labels, zero_shot_predictions)
all_results['Zero-shot'] = zero_shot_metrics

print("\nZero-shot Results:")
print(f"ACC: {zero_shot_metrics['ACC']:.4f}")
print(f"wavg_PRE: {zero_shot_metrics['wavg_PRE']:.4f}")
print(f"wavg_REC: {zero_shot_metrics['wavg_REC']:.4f}")
print(f"wavg_F1: {zero_shot_metrics['wavg_F1']:.4f}")
print(f"mavg_PRE: {zero_shot_metrics['mavg_PRE']:.4f}")
print(f"mavg_REC: {zero_shot_metrics['mavg_REC']:.4f}")
print(f"mavg_F1: {zero_shot_metrics['mavg_F1']:.4f}")

# Few-shot evaluations
for shots in [4, 8, 16]:
    few_shot_predictions, few_shot_labels = evaluate_few_shot(
        base_model, base_tokenizer, dataset_dict['test'], dataset_dict['train'], shots
    )
    few_shot_metrics = compute_metrics(few_shot_labels, few_shot_predictions)
    all_results[f'{shots}-shot'] = few_shot_metrics
    
    print(f"\n{shots}-shot Results:")
    print(f"ACC: {few_shot_metrics['ACC']:.4f}")
    print(f"wavg_PRE: {few_shot_metrics['wavg_PRE']:.4f}")
    print(f"wavg_REC: {few_shot_metrics['wavg_REC']:.4f}")
    print(f"wavg_F1: {few_shot_metrics['wavg_F1']:.4f}")
    print(f"mavg_PRE: {few_shot_metrics['mavg_PRE']:.4f}")
    print(f"mavg_REC: {few_shot_metrics['mavg_REC']:.4f}")
    print(f"mavg_F1: {few_shot_metrics['mavg_F1']:.4f}")

# Add fine-tuned results to comparison
all_results['Fine-tuned'] = test_metrics

# Save all results
print("\nSaving all evaluation results...")

# Create comprehensive results table
results_data = []
for method_name, metrics in all_results.items():
    results_data.append({
        'Method': method_name,
        'ACC': metrics['ACC'],
        'wavg_PRE': metrics['wavg_PRE'],
        'wavg_REC': metrics['wavg_REC'],
        'wavg_F1': metrics['wavg_F1'],
        'mavg_PRE': metrics['mavg_PRE'],
        'mavg_REC': metrics['mavg_REC'],
        'mavg_F1': metrics['mavg_F1']
    })

results_comparison_df = pd.DataFrame(results_data)
print("\nComprehensive Results Comparison:")
print(results_comparison_df.round(4))

# Save comprehensive comparison
results_comparison_df.to_csv(os.path.join(output_dir, 'comprehensive_results_comparison.csv'), index=False)

# Save individual results
for method_name, metrics in all_results.items():
    method_df = pd.DataFrame({
        'Metric': ['ACC', 'wavg_PRE', 'wavg_REC', 'wavg_F1', 'mavg_PRE', 'mavg_REC', 'mavg_F1'],
        'Value': [
            metrics['ACC'],
            metrics['wavg_PRE'],
            metrics['wavg_REC'],
            metrics['wavg_F1'],
            metrics['mavg_PRE'],
            metrics['mavg_REC'],
            metrics['mavg_F1']
        ]
    })
    method_df.to_csv(os.path.join(output_dir, f'{method_name.lower().replace("-", "_")}_results.csv'), index=False)

# Generate confusion matrices for all methods
print("\nGenerating confusion matrices for all methods...")
for method_name, metrics in all_results.items():
    if method_name == 'Fine-tuned':
        cm = confusion_matrix(test_labels, test_predictions)
    elif method_name == 'Zero-shot':
        cm = confusion_matrix(zero_shot_labels, zero_shot_predictions)
    else:
        # For few-shot methods, we need to recompute or store predictions
        # For simplicity, we'll skip regenerating confusion matrices for few-shot
        continue
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=label_map.keys(), 
                yticklabels=label_map.keys())
    plt.title(f'Confusion Matrix - {method_name} (FLAN-T5-Base)')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'confusion_matrix_{method_name.lower().replace("-", "_")}.png'), dpi=300, bbox_inches='tight')
    plt.close()

# Create detailed comparison table
print("\n" + "="*80)
print("DETAILED COMPARISON OF ALL METHODS")
print("="*80)
print(f"{'Method':<12} {'ACC':<8} {'wavg_PRE':<8} {'wavg_REC':<8} {'wavg_F1':<8} {'mavg_PRE':<8} {'mavg_REC':<8} {'mavg_F1':<8}")
print("-" * 80)
for method_name, metrics in all_results.items():
    print(f"{method_name:<12} {metrics['ACC']:.4f}  {metrics['wavg_PRE']:.4f}  {metrics['wavg_REC']:.4f}  {metrics['wavg_F1']:.4f}  {metrics['mavg_PRE']:.4f}  {metrics['mavg_REC']:.4f}  {metrics['mavg_F1']:.4f}")

# Find best method for each metric
print("\n" + "="*50)
print("BEST PERFORMING METHODS BY METRIC")
print("="*50)
metrics_to_compare = ['ACC', 'wavg_PRE', 'wavg_REC', 'wavg_F1', 'mavg_PRE', 'mavg_REC', 'mavg_F1']
for metric in metrics_to_compare:
    best_method = max(all_results.items(), key=lambda x: x[1][metric])
    print(f"{metric}: {best_method[0]} ({best_method[1][metric]:.4f})")

# Plot comprehensive comparison
plt.figure(figsize=(15, 8))
methods = list(all_results.keys())
metrics_to_plot = ['ACC', 'wavg_F1', 'mavg_F1']
colors = ['blue', 'orange', 'green', 'red', 'purple']

x = range(len(methods))
width = 0.25

for i, metric in enumerate(metrics_to_plot):
    values = [all_results[method][metric] for method in methods]
    plt.bar([pos + i * width for pos in x], values, width, label=metric, alpha=0.8)

plt.xlabel('Methods')
plt.ylabel('Scores')
plt.title('Comprehensive Comparison of All Methods (FLAN-T5-Base)')
plt.xticks([pos + width for pos in x], methods, rotation=45)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'comprehensive_methods_comparison.png'), dpi=300, bbox_inches='tight')
plt.close()

print(f"\nAll results saved in: {output_dir}")
print("Experiment completed successfully!")