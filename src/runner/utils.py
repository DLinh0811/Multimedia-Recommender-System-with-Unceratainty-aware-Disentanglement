import torch
import pandas as pd
import numpy as np
import scipy.sparse as sp
from runner.temp import *
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from loader.dataset_loader import VAEDataset, BPRDataset
from architecture.eval import evaluate_model
from loader.preprocessing import preprocess_data

def load_data(data_path, image_feat_path):
    data_df = pd.read_pickle(data_path)
    image_features_df = pd.read_pickle(image_feat_path)
    return data_df, image_features_df

def prepare_dataloaders(data_df, image_features_df, batch_size):
    all_items = data_df['asin'].unique()
    user_to_idx, item_to_idx, user_item_matrix, item_features = preprocess_data(data_df, image_features_df, all_items)
    train_users, test_users = train_test_split(list(user_item_matrix.keys()), test_size=0.3, random_state=42)
    train_matrix = {u: user_item_matrix[u] for u in train_users}
    test_matrix = {u: user_item_matrix[u] for u in test_users}

    vae_loader = DataLoader(VAEDataset(train_matrix, user_to_idx, item_to_idx, all_items), batch_size=batch_size, shuffle=True)
    bpr_loader = DataLoader(BPRDataset(train_matrix, user_to_idx, item_to_idx, len(item_to_idx)), batch_size=batch_size, shuffle=True)

    return user_to_idx, item_to_idx, all_items, item_features, train_matrix, test_matrix, vae_loader, bpr_loader

def build_normalized_adj(train_matrix, user_to_idx, item_to_idx, num_users, num_items):
    adj_mat = sp.dok_matrix((num_users + num_items, num_users + num_items), dtype=np.float32)
    for u, items in train_matrix.items():
        for i in items:
            u_idx, i_idx = user_to_idx[u], item_to_idx[i] + num_users
            adj_mat[u_idx, i_idx] = 1
            adj_mat[i_idx, u_idx] = 1
    D_inv_sqrt = np.power(np.array(adj_mat.sum(axis=1)), -0.5).flatten()
    D_inv_sqrt[np.isinf(D_inv_sqrt)] = 0.
    norm_adj_mat = sp.diags(D_inv_sqrt).dot(adj_mat).dot(sp.diags(D_inv_sqrt)).tocoo()
    return torch.sparse.FloatTensor(
        torch.LongTensor(np.vstack((norm_adj_mat.row, norm_adj_mat.col))),
        torch.FloatTensor(norm_adj_mat.data),
        torch.Size(norm_adj_mat.shape)
    )

def train_and_evaluate(model, optimizer, dataloader, loss_fn, epochs, train_matrix, test_matrix, user_to_idx, item_to_idx, k, name=None):
    model.train()
    for _ in range(epochs):
        for batch in dataloader:
            optimizer.zero_grad()
            outputs = model(*batch) if isinstance(batch, (tuple, list)) else model(batch)
            loss = loss_fn(*outputs, batch) if callable(loss_fn) else outputs[0]  # Simplify for flexibility
            loss.backward()
            optimizer.step()
    recall, ndcg = evaluate_model(model, train_matrix, test_matrix, user_to_idx, item_to_idx, k)
    return {"Model": name or model.__class__.__name__, f"Recall@{k}": recall, f"NDCG@{k}": ndcg}

def print_final_results(results, losses, k):
    results_df = pd.DataFrame(results).sort_values(by=f"NDCG@{k}", ascending=False)
    
    print("\n\n" + "="*40)
    print("🔍 FINAL BENCHMARK RESULTS")
    print("="*40)
    print(results_df.to_string(index=False))

    print("\n\n" + "="*40)
    print("📉 TRAINING LOSSES PER MODEL")
    print("="*40)

    vae_models = ["UA-DVAE (Ours)", "Standard VAE"]
    bpr_models = [m for m in losses.keys() if m not in vae_models]

    # Print VAE-base models losses first
    if vae_models:
        print("\n📌 VAE-base models:")
        for model_name in vae_models:
            if model_name in losses:
                rounded_losses = [round(l, 4) for l in losses[model_name]]
                print(f"\n🔧 {model_name} Losses:")
                print(rounded_losses)

    # Then print BPR-based models losses
    if bpr_models:
        print("\n📌 BPR-based models:")
        for model_name in bpr_models:
            rounded_losses = [round(l, 4) for l in losses[model_name]]
            print(f"\n🔧 {model_name} Losses:")
            print(rounded_losses)



