from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class VBPR(nn.Module):
    def __init__(self, num_users, num_items, latent_dim, visual_features):
        super().__init__(); self.name = "VBPR"
        self.num_users, self.num_items, self.latent_dim = num_users, num_items, latent_dim
        self.U, self.V, self.V_bias = nn.Embedding(num_users, latent_dim), nn.Embedding(num_items, latent_dim), nn.Embedding(num_items, 1)
        self.visual_features = torch.tensor(visual_features, dtype=torch.float)
        self.E = nn.Embedding(self.visual_features.shape[1], latent_dim)
        self.apply(lambda m: nn.init.xavier_uniform_(m.weight.data) if isinstance(m, nn.Embedding) else None)
    def forward(self, u, i, j):
        u_e = self.U(u).squeeze(1)
        i_e, i_b, i_v = self.V(i).squeeze(1), self.V_bias(i).squeeze(1), self.visual_features[i].squeeze(1) @ self.E.weight
        j_e, j_b, j_v = self.V(j).squeeze(1), self.V_bias(j).squeeze(1), self.visual_features[j].squeeze(1) @ self.E.weight
        score_i = i_b + torch.sum(u_e * i_e, 1, True) + torch.sum(u_e * i_v, 1, True)
        score_j = j_b + torch.sum(u_e * j_e, 1, True) + torch.sum(u_e * j_v, 1, True)
        return score_i, score_j
    def predict(self, user_idx):
        with torch.no_grad():
            u_e = self.U(torch.LongTensor([user_idx]))
            scores = self.V_bias.weight + (u_e @ self.V.weight.T) + (u_e @ (self.visual_features @ self.E.weight).T)
            return torch.argsort(scores.squeeze(), descending=True).cpu().numpy()

class LightGCN(nn.Module):
    def __init__(self, num_users, num_items, latent_dim, adj_matrix, n_layers=3):
        super().__init__(); self.name = "LightGCN"
        self.num_users, self.num_items, self.latent_dim, self.n_layers = num_users, num_items, latent_dim, n_layers
        self.U_0, self.V_0 = nn.Embedding(num_users, latent_dim), nn.Embedding(num_items, latent_dim)
        self.adj_matrix = adj_matrix
        self.apply(lambda m: nn.init.xavier_uniform_(m.weight.data) if isinstance(m, nn.Embedding) else None)
    def _propagate(self):
        all_embeds = torch.cat([self.U_0.weight, self.V_0.weight])
        embeds_list = [all_embeds]
        for _ in range(self.n_layers):
            all_embeds = torch.sparse.mm(self.adj_matrix, all_embeds)
            embeds_list.append(all_embeds)
        final_embeds = torch.stack(embeds_list, dim=1).mean(dim=1)
        return torch.split(final_embeds, [self.num_users, self.num_items])
    def forward(self, u, i, j):
        u_final, i_final = self._propagate()
        u_e, i_e, j_e = u_final[u].squeeze(1), i_final[i].squeeze(1), i_final[j].squeeze(1)
        return torch.sum(u_e * i_e, dim=1), torch.sum(u_e * j_e, dim=1)
    def predict(self, user_idx):
        with torch.no_grad():
            u_final, i_final = self._propagate()
            scores = u_final[user_idx] @ i_final.T
            return torch.argsort(scores, descending=True).cpu().numpy()
        
class DGCF(nn.Module):
    def __init__(self, num_users, num_items, latent_dim, adj_matrix, num_intents=4, n_layers=1):
        super().__init__(); self.name = "DGCF"
        self.num_users, self.num_items, self.latent_dim = num_users, num_items, latent_dim
        self.num_intents, self.n_layers = num_intents, n_layers

        # Embeddings for K intents
        self.user_embeddings = nn.Embedding(num_users, latent_dim * num_intents)
        self.item_embeddings = nn.Embedding(num_items, latent_dim * num_intents)
        self.adj_matrix = adj_matrix

        nn.init.xavier_uniform_(self.user_embeddings.weight)
        nn.init.xavier_uniform_(self.item_embeddings.weight)

    def _propagate(self):
        # Reshape to (N, K, D) for K intents
        u_embeds = self.user_embeddings.weight.view(-1, self.num_intents, self.latent_dim)
        i_embeds = self.item_embeddings.weight.view(-1, self.num_intents, self.latent_dim)

        # Propagate each intent graph
        intent_propagated_embeds = []
        for k in range(self.num_intents):
            all_embeds_k = torch.cat([u_embeds[:, k, :], i_embeds[:, k, :]])
            # Simple propagation like LightGCN for each intent
            for _ in range(self.n_layers):
                 all_embeds_k = torch.sparse.mm(self.adj_matrix, all_embeds_k)
            intent_propagated_embeds.append(all_embeds_k)

        final_embeds = torch.stack(intent_propagated_embeds, dim=1) # (N, K, D)
        return torch.split(final_embeds, [self.num_users, self.num_items])

    def forward(self, u, i, j):
        u_final, i_final = self._propagate()

        u_embeds = u_final[u].squeeze(1) # (B, K, D)
        i_embeds = i_final[i].squeeze(1) # (B, K, D)
        j_embeds = i_final[j].squeeze(1) # (B, K, D)

        # BPR loss for each intent
        score_i = torch.sum(u_embeds * i_embeds, dim=2) # (B, K)
        score_j = torch.sum(u_embeds * j_embeds, dim=2) # (B, K)

        return score_i, score_j

    def predict(self, user_idx):
        with torch.no_grad():
            u_final, i_final = self._propagate()

            user_intents = u_final[user_idx] # (K, D)
            item_intents = i_final # (num_items, K, D)

            # Attention mechanism: dot product between user intents and item intents
            # Reshape for batch matrix multiplication
            user_intents_att = user_intents.unsqueeze(0) # (1, K, D)
            item_intents_att = item_intents.permute(1, 0, 2) # (K, num_items, D)

            # Intent scores for each item
            intent_scores = torch.bmm(user_intents_att, item_intents_att.transpose(1, 2)).squeeze(0) # (K, num_items)

            # Simple attention: just average the scores across intents
            # The original paper uses a more complex attention calculation
            final_scores = intent_scores.mean(dim=0)

            return torch.argsort(final_scores, descending=True).cpu().numpy()
                
class StandardVAE(nn.Module):
    def __init__(self, num_items, latent_dim, item_features, item_to_idx):
        super().__init__(); self.name = "Standard VAE"
        self.num_items, self.latent_dim = num_items, latent_dim
        s_text_dim, s_img_dim = item_features[next(iter(item_features))]['static_text'].shape[0], item_features[next(iter(item_features))]['static_image'].shape[0]
        input_dim = s_text_dim + s_img_dim + s_text_dim + 1
        self.all_features = torch.zeros(num_items, input_dim)
        for item, idx in item_to_idx.items(): self.all_features[idx] = torch.cat([torch.tensor(item_features[item]['static_text']), torch.tensor(item_features[item]['static_image']), torch.tensor(item_features[item]['interaction_text']), torch.tensor([item_features[item]['interaction_rating']])]).float()
        self.encoder, self.decoder = nn.Sequential(nn.Linear(input_dim, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, latent_dim * 2)), nn.Sequential(nn.Linear(latent_dim, 256), nn.ReLU(), nn.Linear(256, num_items))
    def reparameterize(self, mu, logvar):
      std = torch.exp(0.5 * logvar)
      eps = torch.randn_like(std)
      return mu + eps * std
    def forward(self, user_profile):
      item_indices = user_profile.nonzero(as_tuple=True)[1]
      user_features = self.all_features[item_indices].mean(0)
      mu, logvar = self.encoder(user_features).chunk(2, dim=-1)
      z = self.reparameterize(mu, logvar)
      return self.decoder(z), mu, logvar
    def predict(self, user_idx, train_user_item_matrix, user_to_idx, item_to_idx):
        with torch.no_grad():
            user_id = [k for k,v in user_to_idx.items() if v == user_idx][0]
            if user_id not in train_user_item_matrix or len(train_user_item_matrix[user_id])==0:
              return np.arange(self.num_items)
            user_profile = torch.zeros(self.num_items); user_profile[[item_to_idx[i] for i in train_user_item_matrix[user_id]]] = 1.0
            recon, _, _ = self.forward(user_profile.unsqueeze(0))
            return torch.argsort(recon.squeeze(), descending=True).cpu().numpy()

class UA_DVAE(nn.Module): # (Implementation from previous response)
    def __init__(self, item_features, item_to_idx, latent_dim=64, dropout_rate=0.5):
        super().__init__(); self.name = "UA-DVAE (Ours)"
        self.num_items, self.latent_dim, self.dropout_rate = len(item_to_idx), latent_dim, dropout_rate
        s_text_dim, s_img_dim = item_features[next(iter(item_features))]['static_text'].shape[0], item_features[next(iter(item_features))]['static_image'].shape[0]
        self.static_features, self.interaction_features = torch.zeros(self.num_items, s_text_dim + s_img_dim), torch.zeros(self.num_items, s_text_dim + 1)
        for item, idx in item_to_idx.items():
            f = item_features[item]
            self.static_features[idx] = torch.cat([torch.tensor(f['static_text']), torch.tensor(f['static_image'])]).float()
            self.interaction_features[idx] = torch.cat([torch.tensor(f['interaction_text']), torch.tensor([f['interaction_rating']])]).float()
        self.static_encoder, self.interaction_encoder = self._build_encoder(self.static_features.shape[1], latent_dim), self._build_encoder(self.interaction_features.shape[1], latent_dim)
        self.decoder = nn.Sequential(nn.Linear(latent_dim, 256), nn.ReLU(), nn.Linear(256, self.num_items))
    def _build_encoder(self, input_dim, output_dim): 
        return nn.Sequential(nn.Linear(input_dim, 128), nn.ReLU(), nn.Dropout(self.dropout_rate), nn.Linear(128, output_dim * 2))
    def reparameterize(self, mu, logvar): 
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    def forward(self, user_profile):
        item_indices = user_profile.nonzero(as_tuple=True)[1]
        mu_s, logvar_s = self.static_encoder(self.static_features[item_indices].mean(0)).chunk(2)
        mu_i, logvar_i = self.interaction_encoder(self.interaction_features[item_indices].mean(0)).chunk(2)
        mu_c, logvar_c = (mu_s + mu_i) / 2, (logvar_s + logvar_i) / 2; z = self.reparameterize(mu_c, logvar_c)
        return self.decoder(z), mu_c, logvar_c
    def predict(self, user_idx, cold_item_indices, all_item_vectors, train_user_item_matrix, user_to_idx, item_to_idx):
        with torch.no_grad():
            user_id = [k for k,v in user_to_idx.items() if v == user_idx][0]
            if user_id not in train_user_item_matrix or len(train_user_item_matrix[user_id])==0: 
                return np.arange(self.num_items)
            interacted_indices = [item_to_idx[item] for item in train_user_item_matrix[user_id]]
            user_vector = all_item_vectors[interacted_indices].mean(dim=0)
            scores = torch.nn.functional.cosine_similarity(user_vector.unsqueeze(0), all_item_vectors)
            return torch.argsort(scores, descending=True).cpu().numpy()
    def _get_gated_item_rep(self, item_idx, is_cold, T=30):
        self.eval(); [m.train() for m in self.modules() if isinstance(m, nn.Dropout)]
        s_passes = [self.static_encoder(self.static_features[item_idx]).chunk(2)[0] for _ in range(T)]; s_mean, s_unc = torch.stack(s_passes).mean(0), torch.stack(s_passes).var(0).mean().item()
        i_input = self.interaction_features[item_idx] if not is_cold else torch.zeros_like(self.interaction_features[item_idx]); i_passes = [self.interaction_encoder(i_input).chunk(2)[0] for _ in range(T)]
        i_mean, i_unc = torch.stack(i_passes).mean(0), torch.stack(i_passes).var(0).mean().item() * (5. if is_cold else 1.)
        s_w, i_w = np.exp(-s_unc), np.exp(-i_unc); total_w = s_w + i_w; s_w, i_w = s_w/total_w, i_w/total_w
        return s_mean * s_w + i_mean * i_w
    def analyze_item_gate(model, item_idx, is_cold, T=30):
        model.eval()
        for m in model.modules():
            if isinstance(m, nn.Dropout):
                m.train()

        with torch.no_grad():
            # --- Static Profile Uncertainty ---
            s_item_features = model.static_features[item_idx]
            s_passes = [model.static_encoder(s_item_features).chunk(2)[0] for _ in range(T)]
            s_unc = torch.stack(s_passes).var(0).mean().item()

            # --- Interaction Profile Uncertainty ---
            i_item_features = model.interaction_features[item_idx]
            # For a cold item, use zero-vector as input and amplify uncertainty
            if is_cold:
                i_item_features = torch.zeros_like(i_item_features)
            
            i_passes = [model.interaction_encoder(i_item_features).chunk(2)[0] for _ in range(T)]
            i_unc = torch.stack(i_passes).var(0).mean().item()
            
            if is_cold:
                i_unc *= 5.0 # Amplify uncertainty for cold items as in the paper

            # --- Calculate Gating Weights (Softmax on negative uncertainty) ---
            s_w_unnormalized = np.exp(-s_unc)
            i_w_unnormalized = np.exp(-i_unc)
            total_w = s_w_unnormalized + i_w_unnormalized
            
            s_w = s_w_unnormalized / total_w
            i_w = i_w_unnormalized / total_w

        return {
            "Static Uncertainty": s_unc,
            "Interaction Uncertainty": i_unc,
            "Static Weight": s_w,
            "Interaction Weight": i_w
        }
    