import torch
import numpy as np
import torch.nn as nn
from loader.dataset_loader import *
import tqdm

def vae_loss_function(recon_x, x, mu, logvar, beta=1.0):
  BCE = nn.functional.binary_cross_entropy_with_logits(recon_x, x, reduction='sum')
  KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
  return BCE + beta * KLD


def bpr_loss_function(score_i, score_j):
  return -torch.log(torch.sigmoid(score_i - score_j)).mean()


def calculate_recall(pred_items, true_items, k):
  return len(set(pred_items[:k]).intersection(set(true_items))) / len(true_items) if len(true_items) > 0 else 0.0


def calculate_ndcg(pred_items, true_items, k):
  dcg = sum(1.0 / np.log2(i + 2) for i, item in enumerate(pred_items[:k]) if item in true_items)
  idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(true_items), k)))
  return dcg / idcg if idcg > 0 else 0.0

def evaluate_model(model, train_user_item_matrix, test_user_item_matrix, user_to_idx, item_to_idx, k=10, **kwargs):
    total_recall, total_ndcg, num_users = 0, 0, len(test_user_item_matrix)
    for user_id, test_items in tqdm(test_user_item_matrix.items(), desc=f"Evaluating {model.name}"):
        user_idx = user_to_idx[user_id]; train_items = train_user_item_matrix.get(user_id, [])
        ranked_indices = model.predict(user_idx=user_idx, train_user_item_matrix=train_user_item_matrix, user_to_idx=user_to_idx, item_to_idx=item_to_idx, **kwargs)
        train_indices = [item_to_idx[i] for i in train_items]; ranked_indices = [idx for idx in ranked_indices if idx not in train_indices]
        true_item_indices = [item_to_idx[i] for i in test_items]
        total_recall += calculate_recall(ranked_indices, true_item_indices, k); total_ndcg += calculate_ndcg(ranked_indices, true_item_indices, k)
    return total_recall / num_users, total_ndcg / num_users

def vae_loss_function(recon_x, x, mu, logvar, beta=1.0): 
    BCE = nn.functional.binary_cross_entropy_with_logits(recon_x, x, reduction='sum')
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return BCE + beta * KLD
def bpr_loss_function(score_i, score_j): 
    return -torch.log(torch.sigmoid(score_i - score_j)).mean()

def calculate_recall(pred_items, true_items, k): 
    return len(set(pred_items[:k]).intersection(set(true_items))) / len(true_items) if len(true_items) > 0 else 0.0

def calculate_ndcg(pred_items, true_items, k): 
    dcg = sum(1.0 / np.log2(i + 2) for i, item in enumerate(pred_items[:k]) if item in true_items)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(true_items), k)))
    return dcg / idcg if idcg > 0 else 0.0