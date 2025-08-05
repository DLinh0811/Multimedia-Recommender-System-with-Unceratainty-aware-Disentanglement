import torch
import array
import numpy as np
from torch.utils.data import Dataset

class VAEDataset(Dataset):
    def __init__(self, user_item_matrix, user_to_idx, item_to_idx, all_items):
        self.users, self.user_to_idx, self.item_to_idx = list(user_item_matrix.keys()), user_to_idx, item_to_idx
        self.user_item_matrix, self.num_items = user_item_matrix, len(all_items)
    def __len__(self): return len(self.users)
    def __getitem__(self, idx):
        user_id = self.users[idx]
        item_indices = [self.item_to_idx[item] for item in self.user_item_matrix[user_id]]
        user_profile = torch.zeros(self.num_items); user_profile[item_indices] = 1.0
        return user_profile

class BPRDataset(Dataset):
    def __init__(self, user_item_matrix, user_to_idx, item_to_idx, num_items, num_neg_samples=1):
        self.user_to_idx, self.item_to_idx = user_to_idx, item_to_idx
        self.num_items, self.num_neg_samples = num_items, num_neg_samples
        self.triplets = []
        for user_id, items in user_item_matrix.items():
            for item_id in items:
                self.triplets.append((user_to_idx[user_id], item_to_idx[item_id]))
    def __len__(self): return len(self.triplets)
    def __getitem__(self, idx):
        u, i = self.triplets[idx]
        j = np.random.randint(self.num_items)
        return torch.LongTensor([u]), torch.LongTensor([i]), torch.LongTensor([j])
    
def readImageFeaturesFiltered(path: str, valid_asins: set):
    """
    Read only image features from binary file for ASINs in valid_asins.
    """
    features = {}
    with open(path, 'rb') as f:
        while True:
            asin_bytes = f.read(10)
            if not asin_bytes:
                break
            asin = asin_bytes.decode('utf-8').strip()
            a = array.array('f')
            a.fromfile(f, 4096)
            if asin in valid_asins:
                features[asin] = a.tolist()
    return features