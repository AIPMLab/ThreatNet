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
import json
warnings.filterwarnings('ignore')

# Disable tokenizers parallelism to avoid forking issues
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Set random seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Define paths
dataset_path = "/home/ahmad/Owais/Journal_Threat/dataset/threat_dataset.csv"
model_path = "/home/ahmad/Owais/Journal_Threat/model/flan-t5-base"
base_output_dir = "./flan_t5_base_ablation_LR"
os.makedirs(base_output_dir, exist_ok=True)

# Define learning rates for ablation study
learning_rates = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]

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

print("Loading tokenizer...")
# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_path)

# FLAN-T5 uses pad_token as pad_token, but let's ensure it's set
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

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
def custom_train_loop(model, train_dataset, val_dataset, tokenizer, output_dir, learning_rate, num_epochs=5):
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
        lr=learning_rate,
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
    
    print(f"Starting training with learning rate: {learning_rate}")
    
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
        'Accuracy': acc,
        'Macro_Precision': macro_precision,
        'Macro_Recall': macro_recall,
        'Macro_F1': macro_f1,
        'Weighted_Precision': weighted_precision,
        'Weighted_Recall': weighted_recall,
        'Weighted_F1': weighted_f1,
        'precision_per_class': precision.tolist(),
        'recall_per_class': recall.tolist(),
        'f1_per_class': f1.tolist(),
        'support_per_class': support.tolist(),
        'class_distribution': class_distribution.tolist()
    }

# Evaluate fine-tuned model on test set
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

# Store consolidated results
consolidated_results = []

# Perform ablation study over learning rates
for lr in learning_rates:
    print(f"\n{'='*80}")
    print(f"STARTING EXPERIMENT WITH LEARNING RATE: {lr}")
    print(f"{'='*80}")
    
    # Create output directory for this learning rate
    lr_output_dir = os.path.join(base_output_dir, f"lr_{lr}")
    os.makedirs(lr_output_dir, exist_ok=True)
    
    # Load fresh model for each learning rate
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_path, 
        torch_dtype=torch.float32,
        device_map="auto"
    )
    
    print(f"Model loaded on device: {model.device}")
    
    # Train the model with current learning rate
    print(f"Starting fine-tuning with learning rate: {lr}")
    trained_model, training_history = custom_train_loop(
        model=model,
        train_dataset=tokenized_datasets['train'],
        val_dataset=tokenized_datasets['validation'],
        tokenizer=tokenizer,
        output_dir=lr_output_dir,
        learning_rate=lr,
        num_epochs=20
    )
    
    # Evaluate fine-tuned model on test set
    print("Evaluating fine-tuned model on test set...")
    test_predictions, test_labels = evaluate_finetuned_model(
        trained_model, 
        dataset_dict['test'], 
        tokenizer
    )
    
    # Compute test metrics
    test_metrics = compute_metrics(test_labels, test_predictions)
    
    # Store fine-tuned results
    lr_results = {
        'Learning_Rate': lr,
        'Method': 'Fine-tuned',
        'Accuracy': test_metrics['Accuracy'],
        'Macro_Precision': test_metrics['Macro_Precision'],
        'Macro_Recall': test_metrics['Macro_Recall'],
        'Macro_F1': test_metrics['Macro_F1'],
        'Weighted_Precision': test_metrics['Weighted_Precision'],
        'Weighted_Recall': test_metrics['Weighted_Recall'],
        'Weighted_F1': test_metrics['Weighted_F1']
    }
    consolidated_results.append(lr_results)
    
    print(f"\nFine-tuned Model Test Results (LR={lr}):")
    print(f"Accuracy: {test_metrics['Accuracy']:.4f}")
    print(f"Weighted_Precision: {test_metrics['Weighted_Precision']:.4f}")
    print(f"Weighted_Recall: {test_metrics['Weighted_Recall']:.4f}")
    print(f"Weighted_F1: {test_metrics['Weighted_F1']:.4f}")
    print(f"Macro_Precision: {test_metrics['Macro_Precision']:.4f}")
    print(f"Macro_Recall: {test_metrics['Macro_Recall']:.4f}")
    print(f"Macro_F1: {test_metrics['Macro_F1']:.4f}")
    
    # Save fine-tuning results
    results_df = pd.DataFrame({
        'Metric': ['Accuracy', 'Weighted_Precision', 'Weighted_Recall', 'Weighted_F1', 
                  'Macro_Precision', 'Macro_Recall', 'Macro_F1'],
        'Value': [
            test_metrics['Accuracy'],
            test_metrics['Weighted_Precision'],
            test_metrics['Weighted_Recall'],
            test_metrics['Weighted_F1'],
            test_metrics['Macro_Precision'],
            test_metrics['Macro_Recall'],
            test_metrics['Macro_F1']
        ]
    })
    results_df.to_csv(os.path.join(lr_output_dir, 'finetune_results.csv'), index=False)
    
    # Load base model for prompt-based evaluations
    print("Loading base model for prompt-based evaluations...")
    base_model = AutoModelForSeq2SeqLM.from_pretrained(
        model_path, 
        torch_dtype=torch.float32, 
        device_map="auto"
    )
    base_tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    # Perform all evaluations
    all_results = {}
    
    # Zero-shot evaluation
    zero_shot_predictions, zero_shot_labels = evaluate_zero_shot(base_model, base_tokenizer, dataset_dict['test'])
    zero_shot_metrics = compute_metrics(zero_shot_labels, zero_shot_predictions)
    all_results['Zero-shot'] = zero_shot_metrics
    
    # Store zero-shot results
    consolidated_results.append({
        'Learning_Rate': lr,
        'Method': 'Zero-shot',
        'Accuracy': zero_shot_metrics['Accuracy'],
        'Macro_Precision': zero_shot_metrics['Macro_Precision'],
        'Macro_Recall': zero_shot_metrics['Macro_Recall'],
        'Macro_F1': zero_shot_metrics['Macro_F1'],
        'Weighted_Precision': zero_shot_metrics['Weighted_Precision'],
        'Weighted_Recall': zero_shot_metrics['Weighted_Recall'],
        'Weighted_F1': zero_shot_metrics['Weighted_F1']
    })
    
    print(f"\nZero-shot Results (LR={lr}):")
    print(f"Accuracy: {zero_shot_metrics['Accuracy']:.4f}")
    print(f"Weighted_Precision: {zero_shot_metrics['Weighted_Precision']:.4f}")
    print(f"Weighted_Recall: {zero_shot_metrics['Weighted_Recall']:.4f}")
    print(f"Weighted_F1: {zero_shot_metrics['Weighted_F1']:.4f}")
    print(f"Macro_Precision: {zero_shot_metrics['Macro_Precision']:.4f}")
    print(f"Macro_Recall: {zero_shot_metrics['Macro_Recall']:.4f}")
    print(f"Macro_F1: {zero_shot_metrics['Macro_F1']:.4f}")
    
    # Few-shot evaluations
    for shots in [4, 8, 16]:
        few_shot_predictions, few_shot_labels = evaluate_few_shot(
            base_model, base_tokenizer, dataset_dict['test'], dataset_dict['train'], shots
        )
        few_shot_metrics = compute_metrics(few_shot_labels, few_shot_predictions)
        all_results[f'{shots}-shot'] = few_shot_metrics
        
        # Store few-shot results
        consolidated_results.append({
            'Learning_Rate': lr,
            'Method': f'{shots}-shot',
            'Accuracy': few_shot_metrics['Accuracy'],
            'Macro_Precision': few_shot_metrics['Macro_Precision'],
            'Macro_Recall': few_shot_metrics['Macro_Recall'],
            'Macro_F1': few_shot_metrics['Macro_F1'],
            'Weighted_Precision': few_shot_metrics['Weighted_Precision'],
            'Weighted_Recall': few_shot_metrics['Weighted_Recall'],
            'Weighted_F1': few_shot_metrics['Weighted_F1']
        })
        
        print(f"\n{shots}-shot Results (LR={lr}):")
        print(f"Accuracy: {few_shot_metrics['Accuracy']:.4f}")
        print(f"Weighted_Precision: {few_shot_metrics['Weighted_Precision']:.4f}")
        print(f"Weighted_Recall: {few_shot_metrics['Weighted_Recall']:.4f}")
        print(f"Weighted_F1: {few_shot_metrics['Weighted_F1']:.4f}")
        print(f"Macro_Precision: {few_shot_metrics['Macro_Precision']:.4f}")
        print(f"Macro_Recall: {few_shot_metrics['Macro_Recall']:.4f}")
        print(f"Macro_F1: {few_shot_metrics['Macro_F1']:.4f}")
    
    # Save individual learning rate results
    lr_comparison_df = pd.DataFrame([
        {**{'Method': method}, **{k: v for k, v in metrics.items() if k in ['Accuracy', 'Macro_Precision', 'Macro_Recall', 'Macro_F1', 'Weighted_Precision', 'Weighted_Recall', 'Weighted_F1']}}
        for method, metrics in all_results.items()
    ])
    lr_comparison_df.to_csv(os.path.join(lr_output_dir, 'learning_rate_comparison.csv'), index=False)
    
    # Plot training history
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(training_history['train_loss'], label='Training Loss', marker='o')
    plt.plot(training_history['val_loss'], label='Validation Loss', marker='o')
    plt.title(f'Training and Validation Loss (LR={lr})')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(training_history['learning_rate'], label='Learning Rate', marker='o', color='green')
    plt.title(f'Learning Rate (LR={lr})')
    plt.xlabel('Epochs')
    plt.ylabel('LR')
    plt.yscale('log')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(lr_output_dir, 'training_history.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nCompleted experiment with learning rate: {lr}")
    print(f"Results saved in: {lr_output_dir}")

# Create consolidated results DataFrame
consolidated_df = pd.DataFrame(consolidated_results)

# Save consolidated results
consolidated_csv_path = os.path.join(base_output_dir, 'consolidated_learning_rate_results.csv')
consolidated_df.to_csv(consolidated_csv_path, index=False)

# Save in a more readable format
readable_df = consolidated_df.round(4)
readable_csv_path = os.path.join(base_output_dir, 'consolidated_learning_rate_results_readable.csv')
readable_df.to_csv(readable_csv_path, index=False)

# Create summary tables
print("\n" + "="*100)
print("CONSOLIDATED RESULTS SUMMARY")
print("="*100)

# Summary by Learning Rate
print("\nBEST PERFORMING LEARNING RATES BY METHOD:")
methods = consolidated_df['Method'].unique()
for method in methods:
    method_df = consolidated_df[consolidated_df['Method'] == method]
    best_acc = method_df.loc[method_df['Accuracy'].idxmax()]
    best_f1 = method_df.loc[method_df['Weighted_F1'].idxmax()]
    
    print(f"\n{method}:")
    print(f"  Best Accuracy: LR={best_acc['Learning_Rate']}, Accuracy={best_acc['Accuracy']:.4f}")
    print(f"  Best Weighted F1: LR={best_f1['Learning_Rate']}, F1={best_f1['Weighted_F1']:.4f}")

# Create visualization for learning rate comparison
plt.figure(figsize=(15, 10))

# Plot for each method
methods = ['Fine-tuned', 'Zero-shot', '4-shot', '8-shot', '16-shot']
metrics_to_plot = ['Accuracy', 'Weighted_F1', 'Macro_F1']

for i, metric in enumerate(metrics_to_plot):
    plt.subplot(2, 2, i+1)
    
    for method in methods:
        method_data = consolidated_df[consolidated_df['Method'] == method]
        if not method_data.empty:
            plt.plot(method_data['Learning_Rate'], method_data[metric], 
                    marker='o', label=method, linewidth=2, markersize=6)
    
    plt.xscale('log')
    plt.xlabel('Learning Rate')
    plt.ylabel(metric)
    plt.title(f'{metric} vs Learning Rate')
    plt.legend()
    plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(base_output_dir, 'learning_rate_ablation_comparison.png'), 
            dpi=300, bbox_inches='tight')
plt.close()

# Create heatmap of results
pivot_accuracy = consolidated_df.pivot(index='Learning_Rate', columns='Method', values='Accuracy')
pivot_f1 = consolidated_df.pivot(index='Learning_Rate', columns='Method', values='Weighted_F1')

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))

sns.heatmap(pivot_accuracy, annot=True, fmt='.3f', cmap='YlOrRd', ax=ax1)
ax1.set_title('Accuracy by Learning Rate and Method')
ax1.set_xlabel('Method')
ax1.set_ylabel('Learning Rate')

sns.heatmap(pivot_f1, annot=True, fmt='.3f', cmap='YlOrRd', ax=ax2)
ax2.set_title('Weighted F1 by Learning Rate and Method')
ax2.set_xlabel('Method')
ax2.set_ylabel('Learning Rate')

plt.tight_layout()
plt.savefig(os.path.join(base_output_dir, 'learning_rate_heatmap.png'), 
            dpi=300, bbox_inches='tight')
plt.close()

print(f"\n{'='*80}")
print("ABLATION STUDY COMPLETED SUCCESSFULLY!")
print(f"{'='*80}")
print(f"Consolidated results saved to: {consolidated_csv_path}")
print(f"Readable results saved to: {readable_csv_path}")
print(f"All individual results saved in: {base_output_dir}")

# Print final summary table
print("\nFINAL SUMMARY TABLE (Best Results):")
summary_data = []
for method in methods:
    method_data = consolidated_df[consolidated_df['Method'] == method]
    if not method_data.empty:
        best_row = method_data.loc[method_data['Accuracy'].idxmax()]
        summary_data.append({
            'Method': method,
            'Best_LR': best_row['Learning_Rate'],
            'Accuracy': best_row['Accuracy'],
            'Weighted_F1': best_row['Weighted_F1'],
            'Macro_F1': best_row['Macro_F1']
        })

summary_df = pd.DataFrame(summary_data)
print(summary_df.round(4))
summary_df.to_csv(os.path.join(base_output_dir, 'best_results_summary.csv'), index=False)