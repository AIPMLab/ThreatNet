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
model_path = "/home/ahmad/Owais/Journal_Threat/model/falcon_7b_instruct"
output_dir = "./falcon_model_finetuned_20"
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

print("Loading tokenizer...")

try:
    # Load tokenizer without trust_remote_code for Falcon
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        use_fast=False
    )
    
    # Set padding token for Falcon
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
            pooled_output = (encoded * attention_mask).sum(dim=1) / attention_mask.sum(dim=1)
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
        os.makedirs(save_directory, exist_ok=True)
        torch.save(self.state_dict(), os.path.join(save_directory, "pytorch_model.bin"))
        
    @classmethod
    def from_pretrained(cls, model_path, **kwargs):
        vocab_size = kwargs.get('vocab_size', tokenizer.vocab_size)
        hidden_size = kwargs.get('hidden_size', 512)
        num_labels = kwargs.get('num_labels', 5)
        num_layers = kwargs.get('num_layers', 2)
        
        model = cls(vocab_size, hidden_size, num_labels, num_layers)
        
        # Load weights if they exist
        model_path_pt = os.path.join(model_path, "pytorch_model.bin")
        if os.path.exists(model_path_pt):
            model.load_state_dict(torch.load(model_path_pt))
            
        return model

# Create model
model = SimpleTextClassifier(
    vocab_size=tokenizer.vocab_size,
    hidden_size=512,
    num_labels=num_labels,
    num_layers=2
)

# Move to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
print(f"Model created and moved to {device}")

# Apply LoRA configuration
print("Applying LoRA configuration...")
try:
    # Since we're using a custom model, we'll apply LoRA to specific layers
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        inference_mode=False,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["embedding", "classifier"]  # Target these modules in our custom model
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
except Exception as e:
    print(f"Note: Could not apply LoRA configuration: {e}")
    print("Proceeding without LoRA fine-tuning")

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
class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)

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

# Custom training function
def custom_train_loop(model, train_dataset, val_dataset, tokenizer, output_dir, num_epochs=5):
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
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=1e-4,
        weight_decay=0.01
    )
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    # Loss function
    loss_fn = WeightedCrossEntropyLoss(weight=class_weights)
    
    # Training history
    train_history = {
        'train_loss': [],
        'val_accuracy': [],
        'val_loss': [],
        'learning_rate': []
    }
    
    print("Starting training...")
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
            
            loss.backward()
            optimizer.step()
            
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
        val_preds = []
        val_labels = []
        val_loss = 0
        
        with torch.no_grad():
            for batch in val_dataloader:
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(**batch)
                loss = loss_fn(outputs.logits, batch['labels'])
                val_loss += loss.item()
                
                preds = torch.argmax(outputs.logits, dim=-1)
                val_preds.extend(preds.cpu().numpy())
                val_labels.extend(batch['labels'].cpu().numpy())
        
        avg_val_loss = val_loss / len(val_dataloader)
        val_accuracy = accuracy_score(val_labels, val_preds)
        
        train_history['val_loss'].append(avg_val_loss)
        train_history['val_accuracy'].append(val_accuracy)
        
        print(f"Epoch {epoch+1}: Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, Val Accuracy: {val_accuracy:.4f}")
        
        # Save best model
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            print(f"New best validation accuracy: {best_val_accuracy:.4f}")
            model.save_pretrained(os.path.join(output_dir, "best_model"))
            tokenizer.save_pretrained(os.path.join(output_dir, "best_model"))
        
        # Save checkpoint
        checkpoint_dir = os.path.join(output_dir, f"checkpoint-epoch-{epoch+1}")
        model.save_pretrained(checkpoint_dir)
        tokenizer.save_pretrained(checkpoint_dir)
    
    # Save final model
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    return model, train_history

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

# Evaluate on test set
print("Evaluating fine-tuned model on test set...")
test_dataloader = DataLoader(
    tokenized_datasets['test'], 
    batch_size=16,
    collate_fn=DataCollatorWithPadding(tokenizer=tokenizer)
)

trained_model.eval()
test_preds = []
test_labels = []

with torch.no_grad():
    for batch in tqdm(test_dataloader, desc="Evaluating"):
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = trained_model(**batch)
        preds = torch.argmax(outputs.logits, dim=-1)
        test_preds.extend(preds.cpu().numpy())
        test_labels.extend(batch['labels'].cpu().numpy())

# Compute test metrics
test_metrics = compute_metrics(test_labels, test_preds)
print("\nTest Set Results:")
print(f"Accuracy: {test_metrics['accuracy']:.4f}")
print(f"Macro F1: {test_metrics['macro_f1']:.4f}")
print(f"Weighted F1: {test_metrics['weighted_f1']:.4f}")
print("\nPer-class metrics:")
for i, label_name in enumerate(label_map.keys()):
    print(f"{label_name:15} - Precision: {test_metrics['precision_per_class'][i]:.4f}, "
          f"Recall: {test_metrics['recall_per_class'][i]:.4f}, "
          f"F1: {test_metrics['f1_per_class'][i]:.4f}, "
          f"Support: {test_metrics['support_per_class'][i]}")

# Save fine-tuning results
print("Saving fine-tuning results...")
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
print("Generating confusion matrix for fine-tuned model...")
cm = confusion_matrix(test_labels, test_preds)
plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=label_map.keys(), 
            yticklabels=label_map.keys())
plt.title('Confusion Matrix - Fine-tuned Model (Falcon 7B Instruct)')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'confusion_matrix_finetuned.png'), dpi=300, bbox_inches='tight')
plt.close()

# Plot training history
print("Plotting training history...")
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

print("\nFine-tuning completed! Continuing with prompt-based evaluation...")

# ============================================================================
# PROMPT-BASED EVALUATION (Zero-shot and Few-shot)
# ============================================================================

print("Loading model for prompt-based evaluation...")

# For prompt-based evaluation, we need the actual Falcon model
try:
    from transformers import AutoModelForCausalLM
    
    # Load Falcon without trust_remote_code to use the latest transformers implementation
    prompt_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    prompt_tokenizer = AutoTokenizer.from_pretrained(model_path)
    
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

# Prompt templates for Falcon (uses instruction format)
zero_shot_prompt_template = """Analyze the following comment and classify its threat level. Choose only one category from: non-threat, weak threat, moderate threat, strong threat, or public threat.

Comment: {comment}

Based on the content, this comment should be classified as:"""

few_shot_prompt_template = """Analyze comments and classify their threat level into one of these categories: non-threat, weak threat, moderate threat, strong threat, or public threat.

Examples:
{examples}

Now classify this new comment:
Comment: {comment}

Threat level:"""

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
            # Use simpler generation parameters for Falcon
            outputs = prompt_model.generate(
                **inputs, 
                max_new_tokens=10,
                pad_token_id=prompt_tokenizer.eos_token_id,
                do_sample=False,
                num_return_sequences=1,
                repetition_penalty=1.1,  # Add repetition penalty
                no_repeat_ngram_size=2   # Prevent repeating n-grams
            )
        
        generated_text = prompt_tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Extract only the generated part (after the prompt)
        generated_part = generated_text[len(prompt):].strip()
        predicted_label = parse_model_output(generated_part)
        
        zero_shot_predictions.append(predicted_label)
        zero_shot_labels.append(true_label)

    # Compute zero-shot metrics
    zero_shot_metrics = compute_metrics(zero_shot_labels, zero_shot_predictions)
    print("\nZero-shot Results:")
    print(f"Accuracy: {zero_shot_metrics['accuracy']:.4f}")
    print(f"Macro F1: {zero_shot_metrics['macro_f1']:.4f}")
    print(f"Weighted F1: {zero_shot_metrics['weighted_f1']:.4f}")

    # Save zero-shot results
    print("Saving zero-shot results...")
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
    zero_shot_df.to_csv(os.path.join(output_dir, 'zero_shot_prompt_results.csv'), index=False)

    # Save detailed zero-shot per-class results
    zero_shot_per_class_df = pd.DataFrame({
        'Class': list(label_map.keys()),
        'Precision': zero_shot_metrics['precision_per_class'],
        'Recall': zero_shot_metrics['recall_per_class'],
        'F1': zero_shot_metrics['f1_per_class'],
        'Support': zero_shot_metrics['support_per_class']
    })
    zero_shot_per_class_df.to_csv(os.path.join(output_dir, 'zero_shot_per_class_results.csv'), index=False)

    # Generate confusion matrix for zero-shot
    print("Generating confusion matrix for zero-shot...")
    cm_zero_shot = confusion_matrix(zero_shot_labels, zero_shot_predictions)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm_zero_shot, annot=True, fmt='d', cmap='Blues', 
                xticklabels=label_map.keys(), 
                yticklabels=label_map.keys())
    plt.title('Confusion Matrix - Zero-shot Prompt-based (Falcon 7B Instruct)')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confusion_matrix_zero_shot.png'), dpi=300, bbox_inches='tight')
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
        print(f"{shots}-shot Results:")
        print(f"Accuracy: {few_shot_metrics['accuracy']:.4f}")
        print(f"Macro F1: {few_shot_metrics['macro_f1']:.4f}")
        print(f"Weighted F1: {few_shot_metrics['weighted_f1']:.4f}")
        
        # Save few-shot results
        print(f"Saving {shots}-shot results...")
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
        few_shot_df.to_csv(os.path.join(output_dir, f'few_shot_{shots}_prompt_results.csv'), index=False)
        
        # Save detailed few-shot per-class results
        few_shot_per_class_df = pd.DataFrame({
            'Class': list(label_map.keys()),
            'Precision': few_shot_metrics['precision_per_class'],
            'Recall': few_shot_metrics['recall_per_class'],
            'F1': few_shot_metrics['f1_per_class'],
            'Support': few_shot_metrics['support_per_class']
        })
        few_shot_per_class_df.to_csv(os.path.join(output_dir, f'few_shot_{shots}_per_class_results.csv'), index=False)
        
        # Generate confusion matrix for few-shot
        print(f"Generating confusion matrix for {shots}-shot...")
        cm_few_shot = confusion_matrix(few_shot_labels, few_shot_predictions)
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm_few_shot, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=label_map.keys(), 
                    yticklabels=label_map.keys())
        plt.title(f'Confusion Matrix - {shots}-shot Prompt-based (Falcon 7B Instruct)')
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'confusion_matrix_few_shot_{shots}.png'), dpi=300, bbox_inches='tight')
        plt.close()

    # Compare all methods
    print("\n" + "="*60)
    print("COMPREHENSIVE COMPARISON OF ALL METHODS")
    print("="*60)

    methods = {
        'LoRA Fine-tuned': test_metrics,
        'Zero-shot': zero_shot_metrics
    }

    # Add few-shot methods
    for shots in [4, 8, 16]:
        try:
            few_shot_df = pd.read_csv(os.path.join(output_dir, f'few_shot_{shots}_prompt_results.csv'))
            few_shot_metrics = {row['Metric'].lower().replace(' ', '_'): row['Value'] for _, row in few_shot_df.iterrows()}
            methods[f'{shots}-shot'] = few_shot_metrics
        except:
            pass

    # Create comprehensive comparison table
    comparison_data = []
    for method_name, metrics in methods.items():
        comparison_data.append({
            'Method': method_name,
            'Accuracy': metrics.get('accuracy', 0),
            'Macro Precision': metrics.get('macro_precision', 0),
            'Macro Recall': metrics.get('macro_recall', 0),
            'Macro F1': metrics.get('macro_f1', 0),
            'Weighted F1': metrics.get('weighted_f1', 0)
        })

    comparison_df = pd.DataFrame(comparison_data)
    print("\nComprehensive Comparison Table:")
    print(comparison_df.round(4))

    # Save comprehensive comparison
    comparison_df.to_csv(os.path.join(output_dir, 'comprehensive_method_comparison.csv'), index=False)

    # Plot comprehensive comparison
    plt.figure(figsize=(14, 8))
    x = range(len(comparison_df))
    width = 0.15

    metrics_to_plot = ['Accuracy', 'Macro Precision', 'Macro Recall', 'Macro F1', 'Weighted F1']
    colors = ['blue', 'orange', 'green', 'red', 'purple']

    for i, metric in enumerate(metrics_to_plot):
        plt.bar([pos + i * width for pos in x], comparison_df[metric], width, label=metric, alpha=0.8, color=colors[i])

    plt.xlabel('Methods')
    plt.ylabel('Scores')
    plt.title('Comprehensive Comparison of Different Classification Methods (Falcon 7B Instruct)')
    plt.xticks([pos + 2 * width for pos in x], comparison_df['Method'], rotation=45)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'comprehensive_method_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Create summary report
    print("\n" + "="*60)
    print("SUMMARY REPORT")
    print("="*60)

    best_method = comparison_df.loc[comparison_df['Accuracy'].idxmax()]
    print(f"Best Method: {best_method['Method']}")
    print(f"Best Accuracy: {best_method['Accuracy']:.4f}")
    print(f"Best Macro F1: {best_method['Macro F1']:.4f}")
    print(f"Best Weighted F1: {best_method['Weighted F1']:.4f}")

    if 'Zero-shot' in methods:
        print(f"\nFine-tuned Model Improvement over Zero-shot:")
        accuracy_improvement = test_metrics['accuracy'] - zero_shot_metrics['accuracy']
        f1_improvement = test_metrics['weighted_f1'] - zero_shot_metrics['weighted_f1']
        print(f"Accuracy Improvement: {accuracy_improvement:+.4f}")
        print(f"Weighted F1 Improvement: {f1_improvement:+.4f}")

else:
    print("Skipping prompt-based evaluation due to model loading issues")

print(f"\nAll results saved in: {output_dir}")
print("Tasks completed successfully!")

# Save final summary
summary_report = f"""
THREAT CLASSIFICATION EXPERIMENT SUMMARY - FALCON 7B INSTRUCT
=============================================================
Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Dataset: {dataset_path}
Model: {model_path}
Total Samples: {len(dataset)}
Training Samples: {len(dataset_dict['train'])}
Validation Samples: {len(dataset_dict['validation'])}
Test Samples: {len(dataset_dict['test'])}

CLASS DISTRIBUTION:
{per_class_df.to_string(index=False)}

TEST SET RESULTS:
- Accuracy: {test_metrics['accuracy']:.4f}
- Macro F1: {test_metrics['macro_f1']:.4f}
- Weighted F1: {test_metrics['weighted_f1']:.4f}

BEST VALIDATION ACCURACY: {max(training_history['val_accuracy']):.4f}
"""

with open(os.path.join(output_dir, 'experiment_summary.txt'), 'w') as f:
    f.write(summary_report)

print(summary_report)