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
import json
warnings.filterwarnings('ignore')

# Disable tokenizers parallelism to avoid forking issues
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Set random seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Define loss function strategies for ablation
loss_functions = [
    {"name": "CrossEntropy", "weighted": True},
    {"name": "CrossEntropy", "weighted": False},
    {"name": "FocalLoss", "gamma": 1.0},
    {"name": "FocalLoss", "gamma": 2.0},
    {"name": "FocalLoss", "gamma": 3.0},
]

# Define paths
dataset_path = "/home/ahmad/Owais/Journal_Threat/dataset/threat_dataset.csv"
model_path = "/home/ahmad/Owais/Journal_Threat/model/gemma-3-4b-it"
base_output_dir = "./loss_function_ablation_1"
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
    # Load tokenizer for Gemma
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        use_fast=False
    )
    
    # Set padding token for Gemma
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
        self.config = type('Config', (), {})()
        self.config.pad_token_id = tokenizer.pad_token_id
        
    def forward(self, input_ids, attention_mask=None, labels=None):
        embeddings = self.embedding(input_ids)
        encoded = self.encoder(embeddings)
        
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
        
        model_path_pt = os.path.join(model_path, "pytorch_model.bin")
        if os.path.exists(model_path_pt):
            model.load_state_dict(torch.load(model_path_pt))
            
        return model

# Custom loss functions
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

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

# Function to compute class weights
def compute_class_weights(labels, device="cpu"):
    labels_np = np.array(labels)
    classes = np.unique(labels_np)
    weights = compute_class_weight('balanced', classes=classes, y=labels_np)
    return torch.tensor(weights, dtype=torch.float32).to(device)

# Compute metrics function
def compute_metrics(labels, preds):
    precision, recall, f1, support = precision_recall_fscore_support(labels, preds, average=None)
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(labels, preds, average='macro')
    weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(labels, preds, average='weighted')
    acc = accuracy_score(labels, preds)
    
    return {
        'accuracy': acc,
        'precision_per_class': precision.tolist(),
        'recall_per_class': recall.tolist(),
        'f1_per_class': f1.tolist(),
        'support_per_class': support.tolist(),
        'macro_precision': macro_precision,
        'macro_recall': macro_recall,
        'macro_f1': macro_f1,
        'weighted_precision': weighted_precision,
        'weighted_recall': weighted_recall,
        'weighted_f1': weighted_f1
    }

# Custom training function with loss strategy
def custom_train_loop(model, train_dataset, val_dataset, tokenizer, output_dir, 
                     loss_config, num_epochs=5):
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
    
    # Compute class weights
    train_labels = train_dataset['labels']
    device = next(model.parameters()).device
    class_weights = compute_class_weights(train_labels, device)
    
    # Setup loss function based on configuration
    if loss_config["name"] == "CrossEntropy":
        if loss_config["weighted"]:
            loss_fn = WeightedCrossEntropyLoss(weight=class_weights)
            print("Using Weighted CrossEntropy Loss")
        else:
            loss_fn = WeightedCrossEntropyLoss(weight=None)
            print("Using Standard CrossEntropy Loss")
    elif loss_config["name"] == "FocalLoss":
        gamma = loss_config["gamma"]
        loss_fn = FocalLoss(alpha=class_weights, gamma=gamma)
        print(f"Using Focal Loss with gamma={gamma}")
    
    print(f"Class weights: {class_weights.cpu().numpy()}")
    
    # Training history
    train_history = {
        'train_loss': [],
        'val_accuracy': [],
        'val_loss': [],
        'learning_rate': [],
        'loss_config': loss_config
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
    
    # Save final model
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    return model, train_history

# Main ablation study function
def run_loss_function_ablation():
    # Tokenize dataset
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
    
    # Prepare datasets for training
    tokenized_datasets = tokenized_datasets.rename_column("Label", "labels")
    tokenized_datasets = tokenized_datasets.remove_columns(["Comment Text"])
    tokenized_datasets.set_format("torch")
    
    # Store results for all strategies
    all_results = {}
    
    for loss_config in loss_functions:
        print(f"\n{'='*60}")
        print(f"RUNNING ABLATION STUDY FOR: {loss_config['name']}")
        if loss_config['name'] == 'CrossEntropy':
            print(f"Weighted: {loss_config['weighted']}")
        else:
            print(f"Gamma: {loss_config['gamma']}")
        print(f"{'='*60}")
        
        # Create output directory for this strategy
        if loss_config['name'] == 'CrossEntropy':
            strategy_name = f"CE_{'weighted' if loss_config['weighted'] else 'standard'}"
        else:
            strategy_name = f"Focal_gamma_{loss_config['gamma']}"
        
        strategy_dir = os.path.join(base_output_dir, strategy_name)
        os.makedirs(strategy_dir, exist_ok=True)
        
        # Save strategy info
        with open(os.path.join(strategy_dir, 'loss_config.json'), 'w') as f:
            json.dump(loss_config, f, indent=2)
        
        # Create model for this strategy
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
            lora_config = LoraConfig(
                task_type=TaskType.SEQ_CLS,
                inference_mode=False,
                r=8,
                lora_alpha=16,
                lora_dropout=0.05,
                target_modules=["embedding", "classifier"]
            )
            model = get_peft_model(model, lora_config)
            model.print_trainable_parameters()
        except Exception as e:
            print(f"Note: Could not apply LoRA configuration: {e}")
            print("Proceeding without LoRA fine-tuning")
        
        # Train the model with current loss configuration
        trained_model, training_history = custom_train_loop(
            model=model,
            train_dataset=tokenized_datasets['train'],
            val_dataset=tokenized_datasets['validation'],
            tokenizer=tokenizer,
            output_dir=strategy_dir,
            loss_config=loss_config,
            num_epochs=10
        )
        
        # Evaluate on test set
        print("Evaluating on test set...")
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
        
        # Display results
        if loss_config['name'] == 'CrossEntropy':
            config_str = f"CE ({'weighted' if loss_config['weighted'] else 'standard'})"
        else:
            config_str = f"Focal (?={loss_config['gamma']})"
            
        print(f"\n{config_str} - Test Set Results:")
        print(f"Accuracy: {test_metrics['accuracy']:.4f}")
        print(f"Macro F1: {test_metrics['macro_f1']:.4f}")
        print(f"Weighted F1: {test_metrics['weighted_f1']:.4f}")
        print(f"Weighted Precision: {test_metrics['weighted_precision']:.4f}")
        print(f"Weighted Recall: {test_metrics['weighted_recall']:.4f}")
        
        # Save results
        all_results[config_str] = {
            'test_metrics': test_metrics,
            'training_history': training_history
        }
        
        # Save detailed results with your specified naming convention
        results_df = pd.DataFrame({
            'Metric': ['ACC', 'MAVG-PRE', 'MAVG-REC', 'MAVG-F1', 'WAVG-PRE', 'WAVG-REC', 'WAVG-F1'],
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
        results_df.to_csv(os.path.join(strategy_dir, 'test_results.csv'), index=False)

        # Save per-class results
        per_class_df = pd.DataFrame({
            'Class': list(label_map.keys()),
            'Precision': test_metrics['precision_per_class'],
            'Recall': test_metrics['recall_per_class'],
            'F1': test_metrics['f1_per_class'],
            'Support': test_metrics['support_per_class']
        })
        per_class_df.to_csv(os.path.join(strategy_dir, 'per_class_results.csv'), index=False)

        # Generate confusion matrix
        cm = confusion_matrix(test_labels, test_preds)
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=label_map.keys(), 
                    yticklabels=label_map.keys())
        plt.title(f'Confusion Matrix - {config_str}')
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.tight_layout()
        plt.savefig(os.path.join(strategy_dir, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
        plt.close()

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
        plt.savefig(os.path.join(strategy_dir, 'training_history.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # Clean up to free memory
        del model, trained_model
        torch.cuda.empty_cache()
    
    # Create comprehensive comparison
    create_loss_comparison_plot(all_results)
    create_comprehensive_comparison(all_results)

def create_loss_comparison_plot(all_results):
    """Create comparison plot for loss functions"""
    print("\nCreating loss function comparison plot...")
    
    # Extract data for plotting
    strategies = list(all_results.keys())
    weighted_f1_scores = [all_results[strat]['test_metrics']['weighted_f1'] for strat in strategies]
    
    # Colors for the bars
    colors = [
        "#f4c2c2",  # CE weighted (light red)
        "#d3d3d3",  # CE standard (light gray)
        "#b0c4de",  # Focal ?=1.0 (light steel blue)
        "#fffacd",  # Focal ?=2.0 (light yellow)
        "#ffd8a6"   # Focal ?=3.0 (light orange)
    ]
    
    x = np.arange(len(strategies))
    width = 0.7
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Create bars
    bars = ax.bar(
        x, 
        weighted_f1_scores, 
        width, 
        color=colors, 
        edgecolor='black',
        linewidth=1.5
    )
    
    # Find the best performing strategy and add star
    best_value = np.max(weighted_f1_scores)
    best_indices = np.where(weighted_f1_scores == best_value)[0]
    
    # Add star over the best performing bar
    for idx in best_indices:
        best_bar = bars[idx]
        bar_height = best_bar.get_height()
        star_x = best_bar.get_x() + best_bar.get_width() / 2
        star_y = bar_height + 0.01
        
        ax.plot(star_x, star_y, marker='*', markersize=25, color='gold', 
                markeredgecolor='black', markeredgewidth=1)
    
    # Customize the plot
    ax.set_xticks(x)
    ax.set_xticklabels(
        strategies,
        rotation=0,
        fontsize=14
    )
    
    ax.set_ylabel("Weighted F1", fontsize=16)
    ax.set_xlabel("Loss Function", fontsize=16)
    ax.set_ylim(0.75, 0.90)
    ax.tick_params(axis='y', labelsize=14)
    
    # Add value labels on top of bars
    for i, bar in enumerate(bars):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                f'{height:.3f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(base_output_dir, 'loss_function_comparison.png'), dpi=300, bbox_inches='tight')
    plt.show()

def create_comprehensive_comparison(all_results):
    """Create comprehensive comparison table"""
    print("\nCreating comprehensive comparison...")
    
    comparison_data = []
    for strategy_name, results in all_results.items():
        metrics = results['test_metrics']
        comparison_data.append({
            'Loss Function': strategy_name,
            'ACC': metrics['accuracy'],
            'MAVG-PRE': metrics['macro_precision'],
            'MAVG-REC': metrics['macro_recall'],
            'MAVG-F1': metrics['macro_f1'],
            'WAVG-PRE': metrics['weighted_precision'],
            'WAVG-REC': metrics['weighted_recall'],
            'WAVG-F1': metrics['weighted_f1'],
            'Best Val Accuracy': max(results['training_history']['val_accuracy'])
        })
    
    comparison_df = pd.DataFrame(comparison_data)
    comparison_df = comparison_df.sort_values('WAVG-F1', ascending=False)
    
    print("\nComprehensive Comparison of Loss Functions:")
    print(comparison_df.round(4))
    
    # Save comprehensive comparison with your naming convention
    comparison_df.to_csv(os.path.join(base_output_dir, 'loss_function_comparison.csv'), index=False)
    
    # Create summary report
    best_strategy = comparison_df.iloc[0]
    summary_report = f"""
LOSS FUNCTION ABLATION STUDY SUMMARY
====================================
Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Total Strategies Tested: {len(loss_functions)}
Best Strategy: {best_strategy['Loss Function']}
Best WAVG-F1: {best_strategy['WAVG-F1']:.4f}
Best ACC: {best_strategy['ACC']:.4f}

DETAILED RESULTS:
{comparison_df.to_string(index=False)}
"""
    
    with open(os.path.join(base_output_dir, 'ablation_study_summary.txt'), 'w') as f:
        f.write(summary_report)
    
    print(summary_report)

# Run the ablation study
if __name__ == "__main__":
    run_loss_function_ablation()
    print(f"\nLoss function ablation study completed! All results saved in: {base_output_dir}")