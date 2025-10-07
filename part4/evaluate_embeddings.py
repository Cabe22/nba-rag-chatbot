import json
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from backend.config import EMBED_MODEL
from backend.utils import ollama_embed
from sklearn.metrics.pairwise import cosine_similarity

def mean_pooling(model_output, attention_mask):
    """Mean pooling for sentence embeddings"""
    token_embeddings = model_output[0]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

def get_finetuned_embedding(text, model, tokenizer):
    """Get embedding from fine-tuned model"""
    # Add E5 prefix
    if text.startswith("query:") or text.startswith("passage:"):
        input_text = text
    else:
        input_text = "query: " + text
    
    encoded = tokenizer(input_text, padding=True, truncation=True, return_tensors='pt', max_length=128)
    
    with torch.no_grad():
        model_output = model(**encoded)
        embedding = mean_pooling(model_output, encoded['attention_mask'])
        embedding = torch.nn.functional.normalize(embedding, p=2, dim=1)
    
    return embedding.cpu().numpy()[0]

def get_baseline_embedding(text):
    """Get embedding from baseline nomic-embed-text"""
    return np.array(ollama_embed(EMBED_MODEL, text))

def calculate_recall_at_k(query_embeddings, context_embeddings, k_values=[1, 3, 5]):
    """Calculate Recall@k metrics"""
    results = {}
    
    # Compute similarity matrix
    similarities = cosine_similarity(query_embeddings, context_embeddings)
    
    # For each k
    for k in k_values:
        correct = 0
        for i in range(len(similarities)):
            # Get top-k indices
            top_k_indices = np.argsort(similarities[i])[-k:][::-1]
            # Check if the correct context (same index) is in top-k
            if i in top_k_indices:
                correct += 1
        
        recall = correct / len(similarities)
        results[f'Recall@{k}'] = recall
    
    return results

def calculate_mrr(query_embeddings, context_embeddings):
    """Calculate Mean Reciprocal Rank"""
    similarities = cosine_similarity(query_embeddings, context_embeddings)
    
    reciprocal_ranks = []
    for i in range(len(similarities)):
        # Get ranked indices
        ranked_indices = np.argsort(similarities[i])[::-1]
        # Find position of correct context (index i)
        rank = np.where(ranked_indices == i)[0][0] + 1  # +1 because rank starts at 1
        reciprocal_ranks.append(1.0 / rank)
    
    mrr = np.mean(reciprocal_ranks)
    return mrr

def evaluate_models():
    """Main evaluation function"""
    print("=" * 50)
    print("Embedding Model Evaluation")
    print("=" * 50)
    
    # Load evaluation data
    print("\nLoading evaluation data...")
    with open('part4/eval_data.json', 'r') as f:
        eval_pairs = json.load(f)
    
    print(f"Evaluating on {len(eval_pairs)} question-context pairs\n")
    
    # Load fine-tuned model
    print("Loading fine-tuned model...")
    finetuned_model = AutoModel.from_pretrained('./part4/finetuned_model')
    finetuned_tokenizer = AutoTokenizer.from_pretrained('./part4/finetuned_model')
    finetuned_model.eval()
    
    print("Loading baseline model (nomic-embed-text via Ollama)...\n")
    
    # Extract questions and contexts
    questions = [pair['question'] for pair in eval_pairs]
    contexts = [pair['context'] for pair in eval_pairs]
    
    # Get embeddings from fine-tuned model
    print("Generating embeddings from fine-tuned model...")
    finetuned_query_embs = np.array([get_finetuned_embedding(q, finetuned_model, finetuned_tokenizer) for q in questions])
    finetuned_context_embs = np.array([get_finetuned_embedding(c, finetuned_model, finetuned_tokenizer) for c in contexts])
    
    # Get embeddings from baseline model
    print("Generating embeddings from baseline model (this may take a while)...")
    baseline_query_embs = np.array([get_baseline_embedding(q) for q in questions])
    baseline_context_embs = np.array([get_baseline_embedding(c) for c in contexts])
    
    print("\nCalculating metrics...\n")
    
    # Evaluate fine-tuned model
    print("Fine-Tuned Model Results:")
    print("-" * 30)
    finetuned_recall = calculate_recall_at_k(finetuned_query_embs, finetuned_context_embs)
    finetuned_mrr = calculate_mrr(finetuned_query_embs, finetuned_context_embs)
    
    for metric, value in finetuned_recall.items():
        print(f"{metric}: {value:.4f}")
    print(f"MRR: {finetuned_mrr:.4f}")
    
    # Evaluate baseline model
    print("\nBaseline Model Results:")
    print("-" * 30)
    baseline_recall = calculate_recall_at_k(baseline_query_embs, baseline_context_embs)
    baseline_mrr = calculate_mrr(baseline_query_embs, baseline_context_embs)
    
    for metric, value in baseline_recall.items():
        print(f"{metric}: {value:.4f}")
    print(f"MRR: {baseline_mrr:.4f}")
    
    # Calculate improvements
    print("\nImprovement (Fine-tuned vs Baseline):")
    print("-" * 30)
    for key in finetuned_recall:
        improvement = finetuned_recall[key] - baseline_recall[key]
        pct_improvement = (improvement / baseline_recall[key]) * 100 if baseline_recall[key] > 0 else 0
        print(f"{key}: {improvement:+.4f} ({pct_improvement:+.2f}%)")
    
    mrr_improvement = finetuned_mrr - baseline_mrr
    mrr_pct_improvement = (mrr_improvement / baseline_mrr) * 100 if baseline_mrr > 0 else 0
    print(f"MRR: {mrr_improvement:+.4f} ({mrr_pct_improvement:+.2f}%)")
    
    # Save results
    results = {
        "fine_tuned_model": {
            **finetuned_recall,
            "MRR": float(finetuned_mrr)
        },
        "baseline_model": {
            **baseline_recall,
            "MRR": float(baseline_mrr)
        },
        "improvements": {
            f"{key}_improvement": float(finetuned_recall[key] - baseline_recall[key]) 
            for key in finetuned_recall
        },
        "num_eval_samples": len(eval_pairs)
    }
    results["improvements"]["MRR_improvement"] = float(mrr_improvement)
    
    with open('part4/evaluation_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to part4/evaluation_results.json")
    print("=" * 50)

if __name__ == "__main__":
    evaluate_models()