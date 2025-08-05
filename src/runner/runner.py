import torch
from tqdm import tqdm
import pandas as pd
import numpy as np
import scipy.sparse as sp
from sklearn.model_selection import train_test_split
import torch.optim as optim
from torch.utils.data import DataLoader
from architecture.architecture import StandardVAE, DGCF, VBPR, LightGCN, UA_DVAE
from loader.dataset_loader import VAEDataset, BPRDataset
from architecture.eval import evaluate_model, vae_loss_function, bpr_loss_function
from loader.preprocessing import preprocess_data
from runner.utils import load_data
import os

def run_vbpr(train_matrix, test_matrix, user_to_idx, item_to_idx, item_features, all_items, config):
    print("\n🔧 Running VBPR...")
    num_users, num_items = len(user_to_idx), len(item_to_idx)
    visual_features = np.array([item_features[item]['static_image'] for item in all_items])
    model = VBPR(num_users, num_items, config['latent_dim'], visual_features)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    bpr_loader = DataLoader(BPRDataset(train_matrix, user_to_idx, item_to_idx, num_items), batch_size=config['batch_size'], shuffle=True)
    epoch_losses = []
    for epoch in tqdm(range(1, config['epochs'] + 1), desc="VBPR Training", unit="epoch"):
        model.train()
        total_loss = 0
        for u, i, j in bpr_loader:
            optimizer.zero_grad()
            s_i, s_j = model(u, i, j)
            loss = bpr_loss_function(s_i, s_j)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_epoch_loss = total_loss / len(bpr_loader)
        epoch_losses.append(avg_epoch_loss)

    model_save_path = f"models/vbpr_model_e{config['epochs']}.pth"
    torch.save(model.state_dict(), model_save_path)

    recall, ndcg = evaluate_model(model, train_matrix, test_matrix, user_to_idx, item_to_idx, config['top_k'])
    return {
        "Model": "VBPR", 
        f"Recall@{config['top_k']}": recall, 
        f"NDCG@{config['top_k']}": ndcg,
        "losses": epoch_losses
    }

def run_lightgcn(train_matrix, test_matrix, user_to_idx, item_to_idx, config):
    print("\n🔧 Running LightGCN...")
    num_users, num_items = len(user_to_idx), len(item_to_idx)
    adj = build_normalized_adj(train_matrix, user_to_idx, item_to_idx, num_users, num_items)
    model = LightGCN(num_users, num_items, config['latent_dim'], adj)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    bpr_loader = DataLoader(BPRDataset(train_matrix, user_to_idx, item_to_idx, num_items), batch_size=config['batch_size'], shuffle=True)
    epoch_losses = []

    for epoch in tqdm(range(1, config['epochs'] + 1), desc="LightGCN Training", unit="epoch"):
        model.train()
        total_loss = 0.0
        for u, i, j in bpr_loader:
            optimizer.zero_grad()
            s_i, s_j = model(u, i, j)
            loss = bpr_loss_function(s_i, s_j)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_epoch_loss = total_loss / len(bpr_loader)
        epoch_losses.append(avg_epoch_loss)

    model_save_path = f"models/lightgcn_model_e{config['epochs']}.pth"
    torch.save(model.state_dict(), model_save_path)

    recall, ndcg = evaluate_model(model, train_matrix, test_matrix, user_to_idx, item_to_idx, config['top_k'])
    return {
        "Model": "LightGCN", 
        f"Recall@{config['top_k']}": recall, 
        f"NDCG@{config['top_k']}": ndcg,
    }, epoch_losses

def run_dgcf(train_matrix, test_matrix, user_to_idx, item_to_idx, config):
    print("\n🔧 Running DGCF...")
    num_users, num_items = len(user_to_idx), len(item_to_idx)
    adj = build_normalized_adj(train_matrix, user_to_idx, item_to_idx, num_users, num_items)
    model = DGCF(num_users, num_items, config['latent_dim'], adj)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    bpr_loader = DataLoader(BPRDataset(train_matrix, user_to_idx, item_to_idx, num_items), batch_size=config['batch_size'], shuffle=True)
    epoch_losses = []

    for epoch in tqdm(range(1, config['epochs'] + 1), desc="DGCF Training", unit="epoch"):
        model.train()
        total_loss = 0.0
        for u, i, j in bpr_loader:
            optimizer.zero_grad()
            s_i, s_j = model(u, i, j)
            loss = bpr_loss_function(s_i, s_j)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_epoch_loss = total_loss / len(bpr_loader)
        epoch_losses.append(avg_epoch_loss)

    model_save_path = f"models/dgcf_model_e{config['epochs']}.pth"
    torch.save(model.state_dict(), model_save_path)

    recall, ndcg = evaluate_model(model, train_matrix, test_matrix, user_to_idx, item_to_idx, config['top_k'])
    return {
        "Model": "DGCF", 
        f"Recall@{config['top_k']}": recall, 
        f"NDCG@{config['top_k']}": ndcg,
    }, epoch_losses

def run_standard_vae(train_matrix, test_matrix, user_to_idx, item_to_idx, item_features, all_items, config):
    print("\n🔧 Running StandardVAE...")
    num_items = len(item_to_idx)
    model = StandardVAE(num_items, config['latent_dim'], item_features, item_to_idx)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    vae_loader = DataLoader(VAEDataset(train_matrix, user_to_idx, item_to_idx, all_items), batch_size=config['batch_size'], shuffle=True)
    epoch_losses = []

    for epoch in tqdm(range(1, config['epochs'] + 1), desc="StandardVAE Training", unit="epoch"):
        model.train()
        for batch in vae_loader:
            optimizer.zero_grad()
            recon, mu, logvar = model(batch)
            loss = vae_loss_function(recon, batch, mu, logvar, beta=1.0)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_epoch_loss = total_loss / len(vae_loader)
        epoch_losses.append(avg_epoch_loss)

    model_save_path = f"models/standard_vae_model_e{config['epochs']}.pth"
    torch.save(model.state_dict(), model_save_path)

    recall, ndcg = evaluate_model(model, train_matrix, test_matrix, user_to_idx, item_to_idx, config['top_k'])
    return {
        "Model": "StandardVAE", 
        f"Recall@{config['top_k']}": recall, 
        f"NDCG@{config['top_k']}": ndcg,
    }, epoch_losses

def run_ua_dvae(train_matrix, test_matrix, user_to_idx, item_to_idx, item_features, all_items, config):
    print("\n🔧 Running UA-DVAE...")
    num_items = len(item_to_idx)
    cold_item_indices = {item_to_idx[item] for item in np.random.choice(all_items, size=int(len(all_items) * 0.2), replace=False)}
    model = UA_DVAE(item_features, item_to_idx, latent_dim=config['latent_dim'])
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    vae_loader = DataLoader(VAEDataset(train_matrix, user_to_idx, item_to_idx, all_items), batch_size=config['batch_size'], shuffle=True)
    epoch_losses = []

    for epoch in tqdm(range(1, config['epochs'] + 1), desc="UA-DVAE Training", unit="epoch"):
        model.train()
        total_loss = 0.0
        for batch in vae_loader:
            optimizer.zero_grad()
            recon, mu, logvar = model(batch)
            loss = vae_loss_function(recon, batch, mu, logvar, beta=config['beta'])
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_epoch_loss = total_loss / len(vae_loader)
        epoch_losses.append(avg_epoch_loss)

    model_save_path = f"models/ua_dvae_model_e{config['epochs']}.pth"
    torch.save(model.state_dict(), model_save_path)

    model.eval()
    all_item_vectors = torch.stack([model._get_gated_item_rep(i, i in cold_item_indices) for i in range(num_items)])
    recall, ndcg = evaluate_model(model, train_matrix, test_matrix, user_to_idx, item_to_idx, config['top_k'],
                                  cold_item_indices=cold_item_indices, all_item_vectors_ua_dvae=all_item_vectors)
    return {
        "Model": "UA-DVAE", 
        f"Recall@{config['top_k']}": recall, 
        f"NDCG@{config['top_k']}": ndcg,
    }, epoch_losses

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

def run_all_models(config):
    save_dir = "models"
    os.makedirs(save_dir, exist_ok=True)

    data_df, image_features_df = load_data(config['data_path'], config['image_feat_path'])
    all_items = data_df['asin'].unique()
    user_to_idx, item_to_idx, user_item_matrix, item_features = preprocess_data(data_df, image_features_df, all_items)
    train_users, test_users = train_test_split(list(user_item_matrix.keys()), test_size=0.3, random_state=42)
    train_matrix = {u: user_item_matrix[u] for u in train_users}
    test_matrix = {u: user_item_matrix[u] for u in test_users}

    results = []
    losses = {}

    result, loss = run_vbpr(train_matrix, test_matrix, user_to_idx, item_to_idx, item_features, all_items, config)
    results.append(result)
    losses["VBPR"] = loss

    result, loss = run_lightgcn(train_matrix, test_matrix, user_to_idx, item_to_idx, config)
    results.append(result)
    losses["LightGCN"] = loss

    result, loss = run_dgcf(train_matrix, test_matrix, user_to_idx, item_to_idx, config)
    results.append(result)
    losses["DGCF"] = loss

    result, loss = run_standard_vae(train_matrix, test_matrix, user_to_idx, item_to_idx, item_features, all_items, config)
    results.append(result)
    losses["StandardVAE"] = loss

    result, loss = run_ua_dvae(train_matrix, test_matrix, user_to_idx, item_to_idx, item_features, all_items, config)
    results.append(result)
    losses["UA-DVAE"] = loss

    return results, losses


