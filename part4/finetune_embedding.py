import json
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel, TrainingArguments, Trainer
from torch.utils.data import Dataset
from datetime import datetime
import os

# Hyperparameters - clearly documented
HYPERPARAMETERS = {
    "model_name": "intfloat/e5-base-v2",
    "learning_rate": 2e-5,
    "batch_size": 16,
    "num_epochs": 3,
    "warmup_steps": 100,
    "max_length": 128,
    "temperature": 0.05,  # for contrastive loss
    "output_dir": "./part4/finetuned_model",
    "logging_steps": 10,
    "save_steps": 50,
    "eval_steps": 50,
}

class ContrastiveDataset(Dataset):
    """Dataset for contrastive learning with question-context pairs"""
    def __init__(self, pairs, tokenizer, max_length=128):
        self.pairs = pairs
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        pair = self.pairs[idx]
        
        # E5 requires "query: " prefix for questions
        question = "query: " + pair["question"]
        # E5 requires "passage: " prefix for contexts
        context = "passage: " + pair["context"]
        
        # Tokenize question and context
        q_encoding = self.tokenizer(
            question,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        c_encoding = self.tokenizer(
            context,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'question_input_ids': q_encoding['input_ids'].squeeze(),
            'question_attention_mask': q_encoding['attention_mask'].squeeze(),
            'context_input_ids': c_encoding['input_ids'].squeeze(),
            'context_attention_mask': c_encoding['attention_mask'].squeeze(),
        }

class ContrastiveEmbeddingModel(torch.nn.Module):
    """Wrapper model for contrastive learning"""
    def __init__(self, model_name, temperature=0.05):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.temperature = temperature
    
    def mean_pooling(self, model_output, attention_mask):
        """Mean pooling to get sentence embeddings"""
        token_embeddings = model_output[0]
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)
    
    def forward(self, question_input_ids, question_attention_mask, 
                context_input_ids, context_attention_mask):
        # Encode questions
        q_output = self.encoder(input_ids=question_input_ids, attention_mask=question_attention_mask)
        q_embeddings = self.mean_pooling(q_output, question_attention_mask)
        q_embeddings = torch.nn.functional.normalize(q_embeddings, p=2, dim=1)
        
        # Encode contexts
        c_output = self.encoder(input_ids=context_input_ids, attention_mask=context_attention_mask)
        c_embeddings = self.mean_pooling(c_output, context_attention_mask)
        c_embeddings = torch.nn.functional.normalize(c_embeddings, p=2, dim=1)
        
        # Contrastive loss (InfoNCE)
        batch_size = q_embeddings.shape[0]
        
        # Compute similarity matrix
        similarity_matrix = torch.matmul(q_embeddings, c_embeddings.T) / self.temperature
        
        # Labels: diagonal elements are positive pairs
        labels = torch.arange(batch_size).to(q_embeddings.device)
        
        # Cross entropy loss
        loss = torch.nn.functional.cross_entropy(similarity_matrix, labels)
        
        return {"loss": loss}

def train_model():
    """Main training function"""
    print("=" * 50)
    print("Starting E5 Embedding Fine-Tuning")
    print("=" * 50)
    
    # Log hyperparameters
    print("\nHyperparameters:")
    for key, value in HYPERPARAMETERS.items():
        print(f"  {key}: {value}")
    
    # Load data
    print("\nLoading training data...")
    with open('part4/training_data.json', 'r') as f:
        train_pairs = json.load(f)
    
    with open('part4/eval_data.json', 'r') as f:
        eval_pairs = json.load(f)
    
    print(f"  Training pairs: {len(train_pairs)}")
    print(f"  Evaluation pairs: {len(eval_pairs)}")
    
    # Initialize tokenizer and model
    print(f"\nLoading model: {HYPERPARAMETERS['model_name']}")
    tokenizer = AutoTokenizer.from_pretrained(HYPERPARAMETERS['model_name'])
    model = ContrastiveEmbeddingModel(
        HYPERPARAMETERS['model_name'],
        temperature=HYPERPARAMETERS['temperature']
    )
    
    # Create datasets
    train_dataset = ContrastiveDataset(train_pairs, tokenizer, HYPERPARAMETERS['max_length'])
    eval_dataset = ContrastiveDataset(eval_pairs, tokenizer, HYPERPARAMETERS['max_length'])
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=HYPERPARAMETERS['output_dir'],
        num_train_epochs=HYPERPARAMETERS['num_epochs'],
        per_device_train_batch_size=HYPERPARAMETERS['batch_size'],
        per_device_eval_batch_size=HYPERPARAMETERS['batch_size'],
        learning_rate=HYPERPARAMETERS['learning_rate'],
        warmup_steps=HYPERPARAMETERS['warmup_steps'],
        logging_dir='./part4/logs',
        logging_steps=HYPERPARAMETERS['logging_steps'],
        save_steps=HYPERPARAMETERS['save_steps'],
        eval_steps=HYPERPARAMETERS['eval_steps'],
        evaluation_strategy="steps",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="loss",
        greater_is_better=False,
        report_to="none",  # Disable wandb/tensorboard
    )
    
    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )
    
    # Train
    print("\nStarting training...")
    train_start = datetime.now()
    trainer.train()
    train_end = datetime.now()
    
    print(f"\nTraining completed in {train_end - train_start}")
    
    # Save final model
    print(f"\nSaving model to {HYPERPARAMETERS['output_dir']}")
    model.encoder.save_pretrained(HYPERPARAMETERS['output_dir'])
    tokenizer.save_pretrained(HYPERPARAMETERS['output_dir'])
    
    # Save training configuration
    config = {
        "hyperparameters": HYPERPARAMETERS,
        "training_duration": str(train_end - train_start),
        "num_training_samples": len(train_pairs),
        "num_eval_samples": len(eval_pairs),
        "training_completed": datetime.now().isoformat()
    }
    
    with open('part4/training_config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    print("\n" + "=" * 50)
    print("Training Complete!")
    print("=" * 50)

if __name__ == "__main__":
    train_model()