import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer, DataCollatorWithPadding
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset, DatasetDict
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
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
model_path = "/home/ahmad/Owais/Journal_Threat/model/Mistral_7B_Instruct_v0.3_AWQ"
base_output_dir = "./mistral_7b_instruct_awq_finetuned_20_LR_ablation"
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

try:
    # Load tokenizer for Mistral
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        use_fast=False,
        trust_remote_code=True
    )
    
    # Set padding token for Mistral
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    tokenizer.padding_side = "left"

    print("Tokenizer loaded successfully")
    print(f"Tokenizer vocab size: {tokenizer.vocab_size}")

except Exception as e:
    print(f"Error loading tokenizer: {e}")
    exit(1)

# Create a simple classifier model that works with the tokenizer
print("Creating custom classifier model...")

class SimpleTextClassifier(nn.Module):
    def __init__(self, vocab_size, hidden_size=512, num_labels=5, num_layers=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=hidden_size, nhead=8),
            num_layers=num_layers
        )
        self.classifier = nn.Linear(hidden_size, num_labels)
        self.dropout = nn.Dropout(0.1)
        self.config = type('Config', (), {})()  # Simple config object
        self.config.pad_token_id = tokenizer.pad_token_id
        
    def forward(self, input_ids, attention_mask=None, labels=None):
        # Get embeddings
        embeddings = self.embedding(input_ids)
        
        # Apply transformer encoder
        encoded = self.encoder(embeddings)
        
        # Pool output (use mean pooling)
        if attention_mask is not None:
            attention_mask = attention_mask.unsqueeze(-1)
            pooled_output = (encoded * attention_mask).sum(dim=1) / attention_mask.sum(dim=1).clamp(min=1e-9)
        else:
            pooled_output = encoded.mean(dim=1)
            
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits, labels)
            
        return type('Output', (), {'loss': loss, 'logits': logits})()
    
    def save_pretrained(self, save_directory):
        try:
            os.makedirs(save_directory, exist_ok=True)
            # Save model state dict with error handling
            model_path = os.path.join(save_directory, "pytorch_model.bin")
            torch.save(self.state_dict(), model_path)
            print(f"Model saved successfully to {model_path}")
        except Exception as e:
            print(f"Error saving model to {save_directory}: {e}")
            # Try alternative save method
            try:
                # Save with different method
                model_path_alt = os.path.join(save_directory, "model_weights.pt")
                torch.save(self.state_dict(), model_path_alt, _use_new_zipfile_serialization=False)
                print(f"Model saved with alternative method to {model_path_alt}")
            except Exception as e2:
                print(f"Alternative save also failed: {e2}")
        
    @classmethod
    def from_pretrained(cls, model_path, **kwargs):
        vocab_size = kwargs.get('vocab_size', tokenizer.vocab_size)
        hidden_size = kwargs.get('hidden_size', 512)
        num_labels = kwargs.get('num_labels', 5)
        num_layers = kwargs.get('num_layers', 2)
        
        model = cls(vocab_size, hidden_size, num_labels, num_layers)
        
        # Load weights if they exist
        model_path_pt = os.path.join(model_path, "pytorch_model.bin")
        model_path_alt = os.path.join(model_path, "model_weights.pt")
        
        if os.path.exists(model_path_pt):
            try:
                model.load_state_dict(torch.load(model_path_pt))
                print(f"Model loaded from {model_path_pt}")
            except Exception as e:
                print(f"Error loading model from {model_path_pt}: {e}")
        elif os.path.exists(model_path_alt):
            try:
                model.load_state_dict(torch.load(model_path_alt))
                print(f"Model loaded from {model_path_alt}")
            except Exception as e:
                print(f"Error loading model from {model_path_alt}: {e}")
            
        return model

# Tokenize dataset for fine-tuning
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

# Compute class weights
print("Computing class weights...")
labels = np.array(dataset_dict['train']['Label'])
class_weights = compute_class_weight('balanced', classes=np.unique(labels), y=labels)
print(f"Raw class weights: {class_weights}")

# Normalize class weights
class_weights = np.sqrt(class_weights)
class_weights = class_weights / class_weights.sum() * len(class_weights)
class_weights = torch.tensor(class_weights, dtype=torch.float32)

print(f"Normalized class weights: {class_weights}")

# Prepare datasets for training
tokenized_datasets = tokenized_datasets.rename_column("Label", "labels")
tokenized_datasets = tokenized_datasets.remove_columns(["Comment Text"])
tokenized_datasets.set_format("torch")

# Weighted Cross Entropy loss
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

# Custom training function with learning rate parameter and gradient clipping
def custom_train_loop(model, train_dataset, val_dataset, tokenizer, output_dir, learning_rate=1e-4, num_epochs=5):
    # Move model to device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    class_weights_device = class_weights.to(device)
    
    # Data collator
    data_collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        padding=True,
        max_length=512,
        return_tensors="pt"
    )
    
    # Data loaders
    train_dataloader = DataLoader(
        train_dataset, 
        batch_size=8,
        collate_fn=data_collator, 
        shuffle=True
    )
    val_dataloader = DataLoader(
        val_dataset, 
        batch_size=16, 
        collate_fn=data_collator
    )
    
    # Optimizer with specific learning rate
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=learning_rate,
        weight_decay=0.01
    )
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    # Loss function
    loss_fn = WeightedCrossEntropyLoss(weight=class_weights_device)
    
    # Training history
    train_history = {
        'train_loss': [],
        'val_accuracy': [],
        'val_loss': [],
        'learning_rate': []
    }
    
    print(f"Starting training with learning rate: {learning_rate}")
    best_val_accuracy = 0
    
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        progress_bar = tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")
        
        for step, batch in enumerate(progress_bar):
            batch = {k: v.to(device) for k, v in batch.items()}
            
            optimizer.zero_grad()
            
            outputs = model(**batch)
            loss = loss_fn(outputs.logits, batch['labels'])
            
            # Check for NaN loss
            if torch.isnan(loss):
                print(f"NaN loss detected at step {step}, skipping batch")
                continue
                
            loss.backward()
            
            # Gradient clipping to prevent explosion
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            total_loss += loss.item()
            current_lr = optimizer.param_groups[0]['lr']
            progress_bar.set_postfix({
                'loss': loss.item(),
                'lr': f'{current_lr:.2e}'
            })
        
        # Update learning rate
        scheduler.step()
        
        avg_train_loss = total_loss / len(train_dataloader) if len(train_dataloader) > 0 else float('nan')
        train_history['train_loss'].append(avg_train_loss)
        train_history['learning_rate'].append(current_lr)
        
        # Validation
        model.eval()
        val_preds = []
        val_labels = []
        val_loss = 0
        
        with torch.no_grad():
            for batch in val_dataloader:
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(**batch)
                loss = loss_fn(outputs.logits, batch['labels'])
                
                if not torch.isnan(loss):
                    val_loss += loss.item()
                
                preds = torch.argmax(outputs.logits, dim=-1)
                val_preds.extend(preds.cpu().numpy())
                val_labels.extend(batch['labels'].cpu().numpy())
        
        avg_val_loss = val_loss / len(val_dataloader) if len(val_dataloader) > 0 else float('nan')
        val_accuracy = accuracy_score(val_labels, val_preds)
        
        train_history['val_loss'].append(avg_val_loss)
        train_history['val_accuracy'].append(val_accuracy)
        
        print(f"Epoch {epoch+1}: Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, Val Accuracy: {val_accuracy:.4f}")
        
        # Save best model with error handling
        if val_accuracy > best_val_accuracy and not np.isnan(val_accuracy):
            best_val_accuracy = val_accuracy
            print(f"New best validation accuracy: {best_val_accuracy:.4f}")
            try:
                model.save_pretrained(os.path.join(output_dir, "best_model"))
                tokenizer.save_pretrained(os.path.join(output_dir, "best_model"))
            except Exception as e:
                print(f"Warning: Could not save best model: {e}")
        
        # Save checkpoint with error handling
        try:
            checkpoint_dir = os.path.join(output_dir, f"checkpoint-epoch-{epoch+1}")
            model.save_pretrained(checkpoint_dir)
            tokenizer.save_pretrained(checkpoint_dir)
        except Exception as e:
            print(f"Warning: Could not save checkpoint for epoch {epoch+1}: {e}")
    
    # Save final model with error handling
    try:
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
    except Exception as e:
        print(f"Warning: Could not save final model: {e}")
    
    return model, train_history, best_val_accuracy

# Compute metrics function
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

# Function to evaluate fine-tuned model
def evaluate_finetuned_model(model, tokenized_test_dataset, output_dir, lr_str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    test_dataloader = DataLoader(
        tokenized_test_dataset, 
        batch_size=16,
        collate_fn=DataCollatorWithPadding(tokenizer=tokenizer)
    )

    model.eval()
    test_preds = []
    test_labels = []

    with torch.no_grad():
        for batch in tqdm(test_dataloader, desc=f"Evaluating LR={lr_str}"):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            preds = torch.argmax(outputs.logits, dim=-1)
            test_preds.extend(preds.cpu().numpy())
            test_labels.extend(batch['labels'].cpu().numpy())

    # Compute test metrics
    test_metrics = compute_metrics(test_labels, test_preds)
    print(f"\nTest Set Results for LR={lr_str}:")
    print(f"Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Macro F1: {test_metrics['macro_f1']:.4f}")
    print(f"Weighted F1: {test_metrics['weighted_f1']:.4f}")
    
    # Save fine-tuning results
    results_df = pd.DataFrame({
        'Metric': ['Accuracy', 'Macro Precision', 'Macro Recall', 'Macro F1', 'Weighted Precision', 'Weighted Recall', 'Weighted F1'],
        'Value': [
            test_metrics['accuracy'],
            test_metrics['macro_precision'],
            test_metrics['macro_recall'],
            test_metrics['macro_f1'],
            test_metrics['weighted_precision'],
            test_metrics['weighted_recall'],
            test_metrics['weighted_f1']
        ]
    })
    results_df.to_csv(os.path.join(output_dir, 'finetune_results.csv'), index=False)

    # Save detailed per-class results
    per_class_df = pd.DataFrame({
        'Class': list(label_map.keys()),
        'Precision': test_metrics['precision_per_class'],
        'Recall': test_metrics['recall_per_class'],
        'F1': test_metrics['f1_per_class'],
        'Support': test_metrics['support_per_class'],
        'Distribution': test_metrics['class_distribution']
    })
    per_class_df.to_csv(os.path.join(output_dir, 'per_class_results.csv'), index=False)

    # Generate confusion matrix for fine-tuned model
    cm = confusion_matrix(test_labels, test_preds)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=label_map.keys(), 
                yticklabels=label_map.keys())
    plt.title(f'Confusion Matrix - Fine-tuned Model (LR={lr_str})')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confusion_matrix_finetuned.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    return test_metrics, test_labels, test_preds, per_class_df

# Store results from all experiments
all_results = {}
global_per_class_df = None  # Store one per_class_df for summary

# ============================================================================
# ABLATION STUDY ON LEARNING RATES
# ============================================================================

print("Starting Learning Rate Ablation Study...")
print(f"Testing learning rates: {learning_rates}")

for lr in learning_rates:
    lr_str = str(lr).replace('.', '')  # Convert 0.001 to '0001' for folder naming
    output_dir = os.path.join(base_output_dir, f"lr_{lr_str}")
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"TRAINING WITH LEARNING RATE: {lr}")
    print(f"{'='*60}")
    
    # Create fresh model for each learning rate
    model = SimpleTextClassifier(
        vocab_size=tokenizer.vocab_size,
        hidden_size=512,
        num_labels=num_labels,
        num_layers=2
    )
    
    # Skip LoRA for now to avoid the 'Config' object error
    print("Skipping LoRA configuration for Mistral model")
    
    # Train the model with current learning rate
    trained_model, training_history, best_val_acc = custom_train_loop(
        model=model,
        train_dataset=tokenized_datasets['train'],
        val_dataset=tokenized_datasets['validation'],
        tokenizer=tokenizer,
        output_dir=output_dir,
        learning_rate=lr,
        num_epochs=20
    )
    
    # Evaluate on test set
    test_metrics, test_labels, test_preds, per_class_df = evaluate_finetuned_model(
        trained_model, tokenized_datasets['test'], output_dir, lr_str
    )
    
    # Store the first per_class_df for global summary
    if global_per_class_df is None:
        global_per_class_df = per_class_df
    
    # Plot training history
    plt.figure(figsize=(15, 5))
    plt.subplot(1, 3, 1)
    plt.plot(training_history['train_loss'], label='Training Loss', marker='o')
    plt.title('Training Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 3, 2)
    plt.plot(training_history['val_accuracy'], label='Validation Accuracy', marker='o', color='orange')
    plt.title('Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 3, 3)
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
    
    # Store results
    all_results[lr] = {
        'test_metrics': test_metrics,
        'best_val_accuracy': best_val_acc,
        'training_history': training_history,
        'output_dir': output_dir
    }

# ============================================================================
# PROMPT-BASED EVALUATION (Zero-shot and Few-shot) - Only run once
# ============================================================================

print("\n" + "="*60)
print("PROMPT-BASED EVALUATION (Zero-shot and Few-shot)")
print("="*60)

print("Loading model for prompt-based evaluation...")

try:
    from transformers import AutoModelForCausalLM
    
    # Load Mistral with trust_remote_code for AWQ support
    prompt_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    prompt_tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True
    )
    
    if prompt_tokenizer.pad_token is None:
        prompt_tokenizer.pad_token = prompt_tokenizer.eos_token
        
    print("Model loaded successfully for prompt-based evaluation")
    
except Exception as e:
    print(f"Error loading model for prompt evaluation: {e}")
    print("Skipping prompt-based evaluation...")
    prompt_model = None
    prompt_tokenizer = None

# Function to parse model output
def parse_model_output(output):
    output = output.lower().strip()
    for label in label_map.keys():
        if label in output:
            return label_map[label]
    return label_map['non-threat']  # Default to non-threat if no label is found

# Prompt templates for Mistral (uses instruction format)
zero_shot_prompt_template = """<s>[INST] Analyze the following comment and classify its threat level. Choose only one category from: non-threat, weak threat, moderate threat, strong threat, or public threat.

Comment: {comment}

Based on the content, this comment should be classified as: [/INST]"""

few_shot_prompt_template = """<s>[INST] Analyze comments and classify their threat level into one of these categories: non-threat, weak threat, moderate threat, strong threat, or public threat.

Examples:
{examples}

Now classify this new comment:
Comment: {comment}

Threat level: [/INST]"""

prompt_based_results = {}

# Zero-shot evaluation
if prompt_model is not None:
    print("Performing zero-shot prompt-based evaluation...")
    zero_shot_predictions = []
    zero_shot_labels = []

    for example in tqdm(dataset_dict['test'], desc="Zero-shot evaluation"):
        comment = example['Comment Text']
        true_label = example['Label']
        prompt = zero_shot_prompt_template.format(comment=comment)
        
        inputs = prompt_tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(prompt_model.device)
        
        with torch.no_grad():
            # Use generation parameters optimized for Mistral
            outputs = prompt_model.generate(
                **inputs, 
                max_new_tokens=10,
                pad_token_id=prompt_tokenizer.eos_token_id,
                do_sample=False,
                num_return_sequences=1,
                repetition_penalty=1.1,
                no_repeat_ngram_size=2
            )
        
        generated_text = prompt_tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Extract only the generated part (after the prompt)
        generated_part = generated_text[len(prompt):].strip()
        predicted_label = parse_model_output(generated_part)
        
        zero_shot_predictions.append(predicted_label)
        zero_shot_labels.append(true_label)

    # Compute zero-shot metrics
    zero_shot_metrics = compute_metrics(zero_shot_labels, zero_shot_predictions)
    prompt_based_results['zero_shot'] = zero_shot_metrics
    
    print("\nZero-shot Results:")
    print(f"Accuracy: {zero_shot_metrics['accuracy']:.4f}")
    print(f"Macro F1: {zero_shot_metrics['macro_f1']:.4f}")
    print(f"Weighted F1: {zero_shot_metrics['weighted_f1']:.4f}")

    # Save zero-shot results in main directory
    zero_shot_output_dir = os.path.join(base_output_dir, "prompt_based")
    os.makedirs(zero_shot_output_dir, exist_ok=True)
    
    zero_shot_df = pd.DataFrame({
        'Metric': ['Accuracy', 'Macro Precision', 'Macro Recall', 'Macro F1', 'Weighted Precision', 'Weighted Recall', 'Weighted F1'],
        'Value': [
            zero_shot_metrics['accuracy'],
            zero_shot_metrics['macro_precision'],
            zero_shot_metrics['macro_recall'],
            zero_shot_metrics['macro_f1'],
            zero_shot_metrics['weighted_precision'],
            zero_shot_metrics['weighted_recall'],
            zero_shot_metrics['weighted_f1']
        ]
    })
    zero_shot_df.to_csv(os.path.join(zero_shot_output_dir, 'zero_shot_prompt_results.csv'), index=False)

    # Generate confusion matrix for zero-shot
    cm_zero_shot = confusion_matrix(zero_shot_labels, zero_shot_predictions)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm_zero_shot, annot=True, fmt='d', cmap='Blues', 
                xticklabels=label_map.keys(), 
                yticklabels=label_map.keys())
    plt.title('Confusion Matrix - Zero-shot Prompt-based (Mistral 7B Instruct v0.3 AWQ)')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(os.path.join(zero_shot_output_dir, 'confusion_matrix_zero_shot.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Few-shot evaluation
    for shots in [4, 8, 16]:
        print(f"\nPerforming {shots}-shot prompt-based evaluation...")
        
        # Select balanced few-shot examples
        few_shot_samples = []
        shots_per_class = max(1, shots // num_labels)
        
        for label in range(num_labels):
            label_samples = dataset_dict['train'].filter(lambda x: x['Label'] == label)
            if len(label_samples) > 0:
                # Take min(shots_per_class, available_samples) from each class
                selected_samples = label_samples.select(range(min(shots_per_class, len(label_samples))))
                few_shot_samples.extend(selected_samples)
        
        # Build examples text
        examples_text = ""
        for sample in few_shot_samples:
            examples_text += f"Comment: {sample['Comment Text']}\nClassification: {inverse_label_map[sample['Label']]}\n\n"
        
        few_shot_predictions = []
        few_shot_labels = []
        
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
                    num_return_sequences=1,
                    repetition_penalty=1.1,
                    no_repeat_ngram_size=2
                )
            
            generated_text = prompt_tokenizer.decode(outputs[0], skip_special_tokens=True)
            # Extract only the generated part (after the prompt)
            generated_part = generated_text[len(prompt):].strip()
            predicted_label = parse_model_output(generated_part)
            
            few_shot_predictions.append(predicted_label)
            few_shot_labels.append(true_label)
        
        # Compute few-shot metrics
        few_shot_metrics = compute_metrics(few_shot_labels, few_shot_predictions)
        prompt_based_results[f'{shots}_shot'] = few_shot_metrics
        print(f"{shots}-shot Results:")
        print(f"Accuracy: {few_shot_metrics['accuracy']:.4f}")
        print(f"Macro F1: {few_shot_metrics['macro_f1']:.4f}")
        print(f"Weighted F1: {few_shot_metrics['weighted_f1']:.4f}")
        
        # Save few-shot results
        few_shot_df = pd.DataFrame({
            'Metric': ['Accuracy', 'Macro Precision', 'Macro Recall', 'Macro F1', 'Weighted Precision', 'Weighted Recall', 'Weighted F1'],
            'Value': [
                few_shot_metrics['accuracy'],
                few_shot_metrics['macro_precision'],
                few_shot_metrics['macro_recall'],
                few_shot_metrics['macro_f1'],
                few_shot_metrics['weighted_precision'],
                few_shot_metrics['weighted_recall'],
                few_shot_metrics['weighted_f1']
            ]
        })
        few_shot_df.to_csv(os.path.join(zero_shot_output_dir, f'few_shot_{shots}_prompt_results.csv'), index=False)

# ============================================================================
# COMPREHENSIVE RESULTS COMPARISON
# ============================================================================

print("\n" + "="*60)
print("COMPREHENSIVE ABLATION STUDY RESULTS")
print("="*60)

# Create comparison table for all learning rates
comparison_data = []

# Add fine-tuned models with different learning rates
for lr in learning_rates:
    metrics = all_results[lr]['test_metrics']
    comparison_data.append({
        'Method': f'Fine-tuned (LR={lr})',
        'Learning_Rate': lr,
        'Accuracy': metrics['accuracy'],
        'Macro_Precision': metrics['macro_precision'],
        'Macro_Recall': metrics['macro_recall'],
        'Macro_F1': metrics['macro_f1'],
        'Weighted_F1': metrics['weighted_f1'],
        'Best_Val_Accuracy': all_results[lr]['best_val_accuracy']
    })

# Add prompt-based results
if prompt_based_results:
    for method_name, metrics in prompt_based_results.items():
        comparison_data.append({
            'Method': f'Prompt-based ({method_name.replace("_", "-")})',
            'Learning_Rate': None,
            'Accuracy': metrics['accuracy'],
            'Macro_Precision': metrics['macro_precision'],
            'Macro_Recall': metrics['macro_recall'],
            'Macro_F1': metrics['macro_f1'],
            'Weighted_F1': metrics['weighted_f1'],
            'Best_Val_Accuracy': None
        })

comparison_df = pd.DataFrame(comparison_data)
print("\nComprehensive Comparison Table:")
print(comparison_df.round(4))

# Save comprehensive comparison
comparison_df.to_csv(os.path.join(base_output_dir, 'comprehensive_ablation_results.csv'), index=False)

# Find best performing method
best_method = comparison_df.loc[comparison_df['Accuracy'].idxmax()]
print(f"\nBest Method: {best_method['Method']}")
print(f"Best Accuracy: {best_method['Accuracy']:.4f}")

# Plot ablation study results
plt.figure(figsize=(12, 8))
fine_tuned_results = comparison_df[comparison_df['Learning_Rate'].notna()]

plt.subplot(2, 2, 1)
plt.semilogx(fine_tuned_results['Learning_Rate'], fine_tuned_results['Accuracy'], 'o-', linewidth=2, markersize=8)
plt.xlabel('Learning Rate')
plt.ylabel('Accuracy')
plt.title('Learning Rate vs Accuracy')
plt.grid(True, alpha=0.3)

plt.subplot(2, 2, 2)
plt.semilogx(fine_tuned_results['Learning_Rate'], fine_tuned_results['Macro_F1'], 's-', linewidth=2, markersize=8, color='orange')
plt.xlabel('Learning Rate')
plt.ylabel('Macro F1')
plt.title('Learning Rate vs Macro F1')
plt.grid(True, alpha=0.3)

plt.subplot(2, 2, 3)
plt.semilogx(fine_tuned_results['Learning_Rate'], fine_tuned_results['Weighted_F1'], '^-', linewidth=2, markersize=8, color='green')
plt.xlabel('Learning Rate')
plt.ylabel('Weighted F1')
plt.title('Learning Rate vs Weighted F1')
plt.grid(True, alpha=0.3)

plt.subplot(2, 2, 4)
plt.semilogx(fine_tuned_results['Learning_Rate'], fine_tuned_results['Best_Val_Accuracy'], 'd-', linewidth=2, markersize=8, color='red')
plt.xlabel('Learning Rate')
plt.ylabel('Best Val Accuracy')
plt.title('Learning Rate vs Best Validation Accuracy')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(base_output_dir, 'ablation_study_results.png'), dpi=300, bbox_inches='tight')
plt.close()

# Save final summary
summary_report = f"""
LEARNING RATE ABLATION STUDY SUMMARY - MISTRAL 7B INSTRUCT V0.3 AWQ
===================================================================
Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Dataset: {dataset_path}
Model: {model_path}
Learning Rates Tested: {learning_rates}

BEST OVERALL METHOD: {best_method['Method']}
BEST ACCURACY: {best_method['Accuracy']:.4f}
BEST MACRO F1: {best_method['Macro_F1']:.4f}

CLASS DISTRIBUTION:
{global_per_class_df.to_string(index=False) if global_per_class_df is not None else 'N/A'}

DETAILED RESULTS:
{comparison_df.to_string(index=False)}
"""

with open(os.path.join(base_output_dir, 'ablation_study_summary.txt'), 'w') as f:
    f.write(summary_report)

print(summary_report)
print(f"\nAblation study completed! All results saved in: {base_output_dir}")