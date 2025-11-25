# Llama_3.1_8B_Instruct_ablation_LR.py
# ------------------------------------------------------------
# IMPORTANT: Uninstall deprecated AWQ packages
# pip uninstall autoawq awq -y
# ------------------------------------------------------------
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset, DatasetDict
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns
import os
from datetime import datetime
from torch.cuda import amp
from torch.utils.data import DataLoader
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Disable tokenizers parallelism to avoid forking issues
os.environ["TOKENIZERS_PARALLELISM"] = "false"
# Set random seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# ============================================================================
# CONFIGURATION
# ============================================================================
dataset_path = "/home/ahmad/Owais/Journal_Threat/dataset/threat_dataset.csv"
model_path = "/home/ahmad/Owais/Journal_Threat/model/Llama_3.1_8B_Instruct"

# ABLATION: Learning rates
learning_rates = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]

# Base output directory
base_output_dir = "./Llama_31_8B_Instruct_finetuned_20_abl_new_LR"
os.makedirs(base_output_dir, exist_ok=True)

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

# ============================================================================
# LOAD & SPLIT DATASET (unchanged)
# ============================================================================
print("Loading dataset...")
df = pd.read_csv(dataset_path)
df['Label'] = df['Label'].map(label_map)
dataset = Dataset.from_pandas(df)
train_val_test = dataset.train_test_split(test_size=0.3, seed=42)
train_val = train_val_test['train'].train_test_split(test_size=0.2, seed=42)
dataset_dict = DatasetDict({
    'train': train_val['train'],
    'validation': train_val['test'],
    'test': train_val_test['test']
})

# ============================================================================
# TOKENIZER & MODEL SETUP (reused in loop)
# ============================================================================
print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_path)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
tokenizer.padding_side = "left"

def tokenize_function(examples):
    return tokenizer(
        examples['Comment Text'],
        truncation=True,
        padding=True,
        max_length=512,
        return_tensors="pt"
    )

print("Tokenizing dataset...")
tokenized_datasets = dataset_dict.map(tokenize_function, batched=True)

# ============================================================================
# CLASS WEIGHTS (computed once)
# ============================================================================
print("Computing class weights...")
labels = np.array(dataset_dict['train']['Label'])
class_weights = compute_class_weight('balanced', classes=np.unique(labels), y=labels)
class_weights = np.sqrt(class_weights)
class_weights = class_weights / class_weights.sum() * len(class_weights)
class_weights = torch.tensor(class_weights, dtype=torch.float32)
print(f"Normalized class weights: {class_weights}")

tokenized_datasets = tokenized_datasets.rename_column("Label", "labels")
tokenized_datasets = tokenized_datasets.remove_columns(["Comment Text"])
tokenized_datasets.set_format("torch")

# ============================================================================
# LOSS FUNCTION (unchanged)
# ============================================================================
class WeightedCrossEntropyLoss(nn.Module):
    def __init__(self, weight=None, reduction='mean'):
        super(WeightedCrossEntropyLoss, self).__init__()
        self.weight = weight
        self.reduction = reduction
    def forward(self, inputs, targets):
        inputs = inputs.float()
        return nn.functional.cross_entropy(
            inputs, targets,
            weight=self.weight,
            reduction=self.reduction
        )

# ============================================================================
# CUSTOM TRAINING LOOP (unchanged, but takes LR)
# ============================================================================
def custom_train_loop(model, train_dataset, val_dataset, tokenizer, output_dir, num_epochs=20, learning_rate=1e-5):
    data_collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        padding=True,
        max_length=512,
        return_tensors="pt"
    )
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=1,
        collate_fn=data_collator,
        shuffle=True,
        pin_memory=True
    )
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=2,
        collate_fn=data_collator,
        pin_memory=True
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=0.01
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    loss_fn = WeightedCrossEntropyLoss(weight=class_weights.to(model.device))
    train_history = {
        'train_loss': [],
        'val_accuracy': [],
        'val_loss': [],
        'learning_rate': []
    }
    best_val_accuracy = 0
    gradient_accumulation_steps = 8

    print(f"Starting training with LR={learning_rate:.2e}...")
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        progress_bar = tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for step, batch in enumerate(progress_bar):
            batch = {k: v.to(model.device) for k, v in batch.items()}
            try:
                outputs = model(**batch)
                loss = loss_fn(outputs.logits, batch['labels']) / gradient_accumulation_steps
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                if (step + 1) % gradient_accumulation_steps == 0:
                    optimizer.step()
                    optimizer.zero_grad()
                total_loss += loss.item() * gradient_accumulation_steps
                current_lr = optimizer.param_groups[0]['lr']
                progress_bar.set_postfix({
                    'loss': f'{loss.item() * gradient_accumulation_steps:.4f}',
                    'lr': f'{current_lr:.2e}'
                })
            except RuntimeError as e:
                print(f"Error in training step {step}: {e}")
                optimizer.zero_grad()
                continue
        scheduler.step()
        avg_train_loss = total_loss / len(train_dataloader)
        train_history['train_loss'].append(avg_train_loss)
        train_history['learning_rate'].append(current_lr)

        model.eval()
        val_preds, val_labels, val_loss = [], [], 0
        with torch.no_grad():
            for batch in val_dataloader:
                batch = {k: v.to(model.device) for k, v in batch.items()}
                try:
                    outputs = model(**batch)
                    loss = loss_fn(outputs.logits, batch['labels'])
                    val_loss += loss.item()
                    val_preds.extend(outputs.logits.argmax(-1).cpu().numpy())
                    val_labels.extend(batch['labels'].cpu().numpy())
                except RuntimeError as e:
                    print(f"Error in validation: {e}")
                    continue
        avg_val_loss = val_loss / len(val_dataloader) if len(val_dataloader) > 0 else 0
        val_accuracy = accuracy_score(val_labels, val_preds) if len(val_labels) > 0 else 0
        train_history['val_loss'].append(avg_val_loss)
        train_history['val_accuracy'].append(val_accuracy)
        print(f"Epoch {epoch+1}: Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, Val Accuracy: {val_accuracy:.4f}, LR: {current_lr:.2e}")

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            print(f"New best validation accuracy: {best_val_accuracy:.4f}")
            model.save_pretrained(os.path.join(output_dir, "best_model"))
            tokenizer.save_pretrained(os.path.join(output_dir, "best_model"))
        checkpoint_dir = os.path.join(output_dir, f"checkpoint-epoch-{epoch+1}")
        os.makedirs(checkpoint_dir, exist_ok=True)
        model.save_pretrained(checkpoint_dir)
        tokenizer.save_pretrained(checkpoint_dir)

    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    return model, train_history, best_val_accuracy

# ============================================================================
# METRICS (unchanged)
# ============================================================================
def compute_metrics(labels, preds):
    precision, recall, f1, support = precision_recall_fscore_support(labels, preds, average=None)
    macro_avg = precision_recall_fscore_support(labels, preds, average='macro')[:3]
    weighted_avg = precision_recall_fscore_support(labels, preds, average='weighted')[:3]
    acc = accuracy_score(labels, preds)
    class_distribution = np.bincount(labels, minlength=num_labels) / len(labels)
    return {
        'accuracy': acc,
        'precision_per_class': precision.tolist(),
        'recall_per_class': recall.tolist(),
        'f1_per_class': f1.tolist(),
        'support_per_class': support.tolist(),
        'class_distribution': class_distribution.tolist(),
        'macro_precision': macro_avg[0],
        'macro_recall': macro_avg[1],
        'macro_f1': macro_avg[2],
        'weighted_precision': weighted_avg[0],
        'weighted_recall': weighted_avg[1],
        'weighted_f1': weighted_avg[2]
    }

# ============================================================================
# ABLATION LOOP (added, structure preserved)
# ============================================================================
all_results = {}
global_per_class_df = None

print("\n" + "="*60)
print("STARTING LEARNING RATE ABLATION")
print("="*60)

for lr in learning_rates:
    lr_str = f"{lr:.0e}".replace('e-', 'e').replace('e0', 'e')  # e.g., 1e-5 ? 1e5
    lr_str = lr_str.replace('e', 'e') if 'e' in lr_str else f"{lr:.0e}".split('e')[1].replace('-', '')
    output_dir = os.path.join(base_output_dir, f"lr_{lr_str}")
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n--- TRAINING WITH LR = {lr:.2e} ---")

    # === RELOAD FRESH MODEL (critical) ===
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        num_labels=num_labels,
        torch_dtype=torch.float32,
        device_map="auto"
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.gradient_checkpointing_enable()

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        inference_mode=False,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # === TRAIN ===
    print("Starting LoRA fine-tuning with custom training loop...")
    trained_model, training_history, best_val_acc = custom_train_loop(
        model=model,
        train_dataset=tokenized_datasets['train'],
        val_dataset=tokenized_datasets['validation'],
        tokenizer=tokenizer,
        output_dir=output_dir,
        num_epochs=20,
        learning_rate=lr
    )

    # === LOAD BEST MODEL ===
    print("Loading best model for evaluation...")
    best_model_path = os.path.join(output_dir, "best_model")
    if os.path.exists(best_model_path):
        base_model = AutoModelForSequenceClassification.from_pretrained(
            model_path,
            num_labels=num_labels,
            torch_dtype=torch.float32,
            device_map="auto"
        )
        base_model.config.pad_token_id = tokenizer.pad_token_id
        lora_config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            inference_mode=False,
            r=8, lora_alpha=16, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        )
        model = get_peft_model(base_model, lora_config)
        model.load_adapter(best_model_path, "default")
        model.eval()
        trained_model = model
        print("Best model loaded successfully")
    else:
        print("Best model not found, using final trained model")

    # === EVALUATE ===
    print("Evaluating fine-tuned model on test set...")
    test_dataloader = DataLoader(
        tokenized_datasets['test'],
        batch_size=2,
        collate_fn=DataCollatorWithPadding(tokenizer=tokenizer)
    )
    trained_model.eval()
    test_preds, test_labels = [], []
    with torch.no_grad():
        for batch in tqdm(test_dataloader, desc="Evaluating"):
            batch = {k: v.to(trained_model.device) for k, v in batch.items()}
            try:
                outputs = trained_model(**batch)
                test_preds.extend(outputs.logits.argmax(-1).cpu().numpy())
                test_labels.extend(batch['labels'].cpu().numpy())
            except Exception as e:
                print(f"Error in evaluation: {e}")
                continue

    test_metrics = compute_metrics(test_labels, test_preds)
    print(f"\nTest Results (LR={lr:.2e}): Acc: {test_metrics['accuracy']:.4f}, Macro F1: {test_metrics['macro_f1']:.4f}")

    # === SAVE FINE-TUNE RESULTS ===
    results_df = pd.DataFrame({
        'Metric': ['Accuracy', 'Macro Precision', 'Macro Recall', 'Macro F1', 'Weighted Precision', 'Weighted Recall', 'Weighted F1'],
        'Value': [test_metrics['accuracy'], test_metrics['macro_precision'], test_metrics['macro_recall'], test_metrics['macro_f1'],
                  test_metrics['weighted_precision'], test_metrics['weighted_recall'], test_metrics['weighted_f1']]
    })
    results_df.to_csv(os.path.join(output_dir, 'finetune_lora_results.csv'), index=False)

    per_class_df = pd.DataFrame({
        'Class': list(label_map.keys()),
        'Precision': test_metrics['precision_per_class'],
        'Recall': test_metrics['recall_per_class'],
        'F1': test_metrics['f1_per_class'],
        'Support': test_metrics['support_per_class'],
        'Distribution': test_metrics['class_distribution']
    })
    per_class_df.to_csv(os.path.join(output_dir, 'per_class_results.csv'), index=False)
    if global_per_class_df is None:
        global_per_class_df = per_class_df

    # === CONFUSION MATRIX ===
    cm = confusion_matrix(test_labels, test_preds)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=label_map.keys(),
                yticklabels=label_map.keys())
    plt.title(f'Confusion Matrix - LoRA Fine-tuned (LR={lr:.2e})')
    plt.xlabel('Predicted'); plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confusion_matrix_finetuned_lora.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # === TRAINING HISTORY PLOT ===
    plt.figure(figsize=(15, 5))
    plt.subplot(1, 3, 1); plt.plot(training_history['train_loss'], 'o-'); plt.title('Train Loss'); plt.grid(alpha=0.3)
    plt.subplot(1, 3, 2); plt.plot(training_history['val_accuracy'], 'o-', color='orange'); plt.title('Val Accuracy'); plt.grid(alpha=0.3)
    plt.subplot(1, 3, 3); plt.plot(training_history['learning_rate'], 'o-', color='green'); plt.yscale('log'); plt.title('LR'); plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_history_lora.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # === STORE RESULTS ===
    all_results[lr] = {
        'test_metrics': test_metrics,
        'best_val_accuracy': best_val_acc,
        'training_history': training_history,
        'output_dir': output_dir
    }

# ============================================================================
# PROMPT-BASED EVALUATION (RUN ONCE)
# ============================================================================
print("\n" + "="*60)
print("PROMPT-BASED EVALUATION (Zero-shot + Few-shot)")
print("="*60)

prompt_model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float16,
    device_map="auto"
)
prompt_tokenizer = AutoTokenizer.from_pretrained(model_path)
if prompt_tokenizer.pad_token is None:
    prompt_tokenizer.pad_token = prompt_tokenizer.eos_token
    prompt_tokenizer.pad_token_id = prompt_tokenizer.eos_token_id
prompt_tokenizer.padding_side = "left"

def parse_model_output(output):
    output = output.lower().strip()
    for label in label_map.keys():
        if label in output:
            return label_map[label]
    return label_map['non-threat']

zero_shot_prompt_template = """Analyze the following comment and classify its threat level. Choose only one category from: non-threat, weak threat, moderate threat, strong threat, or public threat.
Comment: {comment}
Based on the content, this comment should be classified as: """

few_shot_prompt_template = """Analyze comments and classify their threat level into one of these categories: non-threat, weak threat, moderate threat, strong threat, or public threat.
Examples:
{examples}
Now classify this new comment:
Comment: {comment}
Threat level: """

prompt_based_results = {}
prompt_output_dir = os.path.join(base_output_dir, "prompt_based")
os.makedirs(prompt_output_dir, exist_ok=True)

# Zero-shot
print("Performing zero-shot prompt-based evaluation...")
zero_shot_predictions, zero_shot_labels = [], []
for example in tqdm(dataset_dict['test'], desc="Zero-shot evaluation"):
    comment = example['Comment Text']
    true_label = example['Label']
    prompt = zero_shot_prompt_template.format(comment=comment)
    inputs = prompt_tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(prompt_model.device)
    with torch.no_grad():
        outputs = prompt_model.generate(
            **inputs,
            max_new_tokens=10,
            pad_token_id=prompt_tokenizer.eos_token_id,
            do_sample=False,
            temperature=0.1
        )
    generated_text = prompt_tokenizer.decode(outputs[0], skip_special_tokens=True)
    generated_part = generated_text[len(prompt):].strip()
    predicted_label = parse_model_output(generated_part)
    zero_shot_predictions.append(predicted_label)
    zero_shot_labels.append(true_label)

zero_shot_metrics = compute_metrics(zero_shot_labels, zero_shot_predictions)
prompt_based_results['zero_shot'] = zero_shot_metrics
print(f"Zero-shot: Acc {zero_shot_metrics['accuracy']:.4f}, Macro F1 {zero_shot_metrics['macro_f1']:.4f}")

# Few-shot
for shots in [4, 8, 16]:
    print(f"\nPerforming {shots}-shot prompt-based evaluation...")
    few_shot_samples = []
    shots_per_class = max(1, shots // num_labels)
    for label in range(num_labels):
        label_samples = dataset_dict['train'].filter(lambda x: x['Label'] == label)
        if len(label_samples) > 0:
            selected_samples = label_samples.select(range(min(shots_per_class, len(label_samples))))
            few_shot_samples.extend(selected_samples)
    examples_text = ""
    for sample in few_shot_samples:
        examples_text += f"Comment: {sample['Comment Text']}\nClassification: {inverse_label_map[sample['Label']]}\n\n"
    few_shot_predictions, few_shot_labels = [], []
    for example in tqdm(dataset_dict['test'], desc=f"{shots}-shot evaluation"):
        comment = example['Comment Text']
        true_label = example['Label']
        prompt = few_shot_prompt_template.format(examples=examples_text, comment=comment)
        inputs = prompt_tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(prompt_model.device)
        with torch.no_grad():
            outputs = prompt_model.generate(
                **inputs,
                max_new_tokens=10,
                pad_token_id=prompt_tokenizer.eos_token_id,
                do_sample=False,
                temperature=0.1
            )
        generated_text = prompt_tokenizer.decode(outputs[0], skip_special_tokens=True)
        generated_part = generated_text[len(prompt):].strip()
        predicted_label = parse_model_output(generated_part)
        few_shot_predictions.append(predicted_label)
        few_shot_labels.append(true_label)
    few_shot_metrics = compute_metrics(few_shot_labels, few_shot_predictions)
    prompt_based_results[f'{shots}_shot'] = few_shot_metrics
    print(f"{shots}-shot: Acc {few_shot_metrics['accuracy']:.4f}, Macro F1 {few_shot_metrics['macro_f1']:.4f}")

# ============================================================================
# COMPREHENSIVE COMPARISON (same as Gemma)
# ============================================================================
print("\n" + "="*60)
print("COMPREHENSIVE COMPARISON OF ALL METHODS")
print("="*60)

comparison_data = []
for lr in learning_rates:
    m = all_results[lr]['test_metrics']
    comparison_data.append({
        'Method': f'LoRA Fine-tuned (LR={lr:.0e})',
        'Learning_Rate': lr,
        'Accuracy': m['accuracy'],
        'Macro_F1': m['macro_f1'],
        'Weighted_F1': m['weighted_f1'],
        'Best_Val_Accuracy': all_results[lr]['best_val_accuracy']
    })
for name, m in prompt_based_results.items():
    comparison_data.append({
        'Method': f'Prompt-based ({name.replace("_", "-")})',
        'Learning_Rate': None,
        'Accuracy': m['accuracy'],
        'Macro_F1': m['macro_f1'],
        'Weighted_F1': m['weighted_f1'],
        'Best_Val_Accuracy': None
    })

comparison_df = pd.DataFrame(comparison_data)
comparison_df.to_csv(os.path.join(base_output_dir, 'comprehensive_ablation_results.csv'), index=False)
print("\nComprehensive Comparison Table:")
print(comparison_df.round(4))

# Plot ablation
plt.figure(figsize=(14, 8))
ft = comparison_df[comparison_df['Learning_Rate'].notna()]
plt.subplot(2, 2, 1); plt.semilogx(ft['Learning_Rate'], ft['Accuracy'], 'o-'); plt.title('LR vs Accuracy'); plt.grid(alpha=0.3)
plt.subplot(2, 2, 2); plt.semilogx(ft['Learning_Rate'], ft['Macro_F1'], 's-'); plt.title('LR vs Macro F1'); plt.grid(alpha=0.3)
plt.subplot(2, 2, 3); plt.semilogx(ft['Learning_Rate'], ft['Weighted_F1'], '^-'); plt.title('LR vs Weighted F1'); plt.grid(alpha=0.3)
plt.subplot(2, 2, 4); plt.semilogx(ft['Learning_Rate'], ft['Best_Val_Accuracy'], 'd-'); plt.title('LR vs Best Val Acc'); plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(base_output_dir, 'ablation_study_results.png'), dpi=300, bbox_inches='tight')
plt.close()

# Summary
best_method = comparison_df.loc[comparison_df['Accuracy'].idxmax()]
accuracy_improvement = best_method['Accuracy'] - prompt_based_results['zero_shot']['accuracy']
summary_report = f"""
LLAMA 3.1 8B INSTRUCT - LEARNING RATE ABLATION SUMMARY
{'='*60}
Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Dataset: {dataset_path}
Model: {model_path}
Learning Rates: {learning_rates}

BEST METHOD:
  {best_method['Method']}
  Accuracy: {best_method['Accuracy']:.4f}
  Macro F1: {best_method['Macro_F1']:.4f}
  Weighted F1: {best_method['Weighted_F1']:.4f}

IMPROVEMENT OVER ZERO-SHOT:
  Accuracy: {accuracy_improvement:+.4f}

CLASS DISTRIBUTION:
{global_per_class_df.to_string(index=False) if global_per_class_df is not None else 'N/A'}

All results saved in: {base_output_dir}
"""
with open(os.path.join(base_output_dir, 'ablation_study_summary.txt'), 'w') as f:
    f.write(summary_report)
print(summary_report)
print("Ablation complete!")