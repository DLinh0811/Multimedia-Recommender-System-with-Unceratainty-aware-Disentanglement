import torch
import numpy as np
import pandas as pd
from architecture.architecture import UA_DVAE

def suggest_and_analyze(model, target_item_id, all_item_ids, item_id_to_name, top_k=10):
    """
    Suggests similar items to a target item and analyzes the model's uncertainty
    and gating weights for each recommendation.

    Args:
        model (UA_DVAE): A trained instance of the model.
        target_item_id (str): The ID of the item to get recommendations for.
        all_item_ids (list): A list of all item IDs in the dataset.
        item_id_to_name (dict): A mapping from item ID to a human-readable name.
        top_k (int): The number of recommendations to return.
    """
    print(f"▶️ Analyzing recommendations for: '{item_id_to_name[target_item_id]}'")
    print("-" * 80)

    model.eval() # Set model to evaluation mode

    # --- 1. Generate representations for all items ---
    # In a real scenario, we'd pre-compute and cache these.
    # We randomly decide if an item is 'cold' for this demonstration.
    all_reps = []
    item_is_cold = {}
    with torch.no_grad():
        for item_id in all_item_ids:
            # For this example, let's assume items with an odd number are "cold"
            is_cold = int(item_id.split('_')[1]) % 2 != 0
            item_is_cold[item_id] = is_cold
            item_idx = item_to_idx[item_id]
            # Use the model's internal method to get the gated representation
            rep = model._get_gated_item_rep(item_idx, is_cold=is_cold)
            all_reps.append(rep)
    all_reps = torch.stack(all_reps)

    # --- 2. Calculate Similarity ---
    target_idx = all_item_ids.index(target_item_id)
    target_rep = all_reps[target_idx].unsqueeze(0)
    
    # Compute cosine similarity between the target and all other items
    similarities = torch.nn.functional.cosine_similarity(target_rep, all_reps)
    
    # Get top K most similar items (excluding the item itself)
    top_k_indices = torch.topk(similarities, k=top_k + 1).indices
    recommended_indices = [idx.item() for idx in top_k_indices if idx.item() != target_idx][:top_k]

    # --- 3. Analyze and Print Results ---
    results_data = []
    for rank, rec_idx in enumerate(recommended_indices):
        rec_item_id = all_item_ids[rec_idx]
        
        # Call the analysis function on the recommended item
        analysis = model.analyze_item_gate(rec_idx, is_cold=item_is_cold[rec_item_id])
        
        results_data.append({
            "Rank": rank + 1,
            "Item Name": item_id_to_name[rec_item_id],
            "Static Unc.": analysis['Static Uncertainty'],
            "Interaction Unc.": analysis['Interaction Uncertainty'],
            "Static Weight": analysis['Static Weight'],
            "Interaction Weight": analysis['Interaction Weight']
        })

    df = pd.DataFrame(results_data)
    print(df.to_string(index=False, float_format="%.4f"))