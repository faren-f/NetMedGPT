"""
generate_subnetwork.py

Subnetwork of one query at a confidence level chosen by the user: the model is run once and the subnetwork is written
directly, so that no separate aggregation step (generate_subnetwork_all_frequencies.py +
generate_subnetwork_node_frequencies.py + make_node_based_subnetworks.py) has to be run first.

For every requested head node:
  1. the top --N_top tails of --tail_type are predicted for [head, relation, MASK, ...] and kept if their
     link-prediction score is >= --lp_threshold (skipped when --tail_index is given: then exactly that pair is used)
  2. for every pair, 2 x --N_metapath paths are sampled (forward [head, relation, tail, ...] and backward
     [tail, relation, head, ...]), exactly as in generate_subnetwork_all_frequencies.py and with the same seed per
     head node, so the paths are identical to those of the precomputed subnetworks
  3. from the same paths both aggregations are computed:
       - node frequency  = share of the 2 x N_metapath paths of the pair that contain the node
       - triplet frequency = share of those paths that contain the triplet (direction-independent)
  4. a node is kept if its frequency is >= the given confidence, a triplet is written if BOTH of its nodes are kept
     (the selection of make_node_based_subnetworks.py). The two query nodes are in every path (frequency 1) and are
     therefore always kept.

The script works for every relation of the knowledge graph and writes the same columns for all of them: the columns of
the consensus files with relation-neutral names (lp_score = link-prediction score of the pair, pair_in_KG = the pair is
an edge of the KG) plus head_frequency / tail_frequency, the node frequencies of the two nodes of the triplet, so a
line between two frequent nodes can still be drawn with its own support.
The contraindication score and the warning sign of the drug-disease files of the user interface are not written here;
they come from the bulk pipeline named above.

Run from the NetMedGPT folder with the netmedgpt environment activated:

    python generate_subnetwork.py --gpu 0 --head_index 14016 --frequency 0.10

  --head_index    node_index of the query node(s) in data/KG/nodes_preprocessed.csv (several allowed)
  --frequency     the confidence: minimum node frequency (several allowed, one output folder each)
  --head_type / --tail_type / --relation_type   the query relation (default disease -> drug, indication)
  --tail_index    one specific partner node: the subnetwork of exactly this pair is generated and the top-k
                  prediction and the LP threshold are not used
  --N_top         number of predicted tails per head (default 100)
  --N_metapath    paths per direction (default 250, i.e. 500 per pair)
  --lp_threshold  minimum link-prediction score of a predicted tail (default 0.8)
  --connect_isolated  additionally write the strongest edge of a kept node that would otherwise have no line to
                  another kept node (its partner is then shown although it is below the threshold)

Examples:
    # five best drugs of one disease at two confidence levels
    python generate_subnetwork.py --gpu 0 --head_index 14016 --N_top 5 --frequency 0.15 0.05
    # one chosen drug-disease pair, no prediction step
    python generate_subnetwork.py --gpu 0 --head_index 14016 --tail_index 14 --frequency 0.10
    # another relation
    python generate_subnetwork.py --gpu 0 --head_index 14016 --head_type drug --tail_type gene/protein \
        --relation_type drug_protein --frequency 0.10

Output (one file per head node and confidence, the same naming for every relation):
    <output_dir>/threshold_<frequency>/subnetwork_<head_index>.csv
"""

import os
import json
import time
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm

from netmedgpt.model import TransformerModel, Classifier
from config import set_seed, print_reproducibility_settings

####### arg parser
parser = argparse.ArgumentParser(description='NetMedGPT subnetwork for one query at a chosen confidence')
parser.add_argument("--gpu",            required=False, default=0,               help="GPU device ID")
parser.add_argument("--head_index",     required=False, default=[14016],         help="node_index of head node(s)", nargs='+', type=int)
parser.add_argument("--tail_index",     required=False, default=None, type=int,   help="node_index of one specific tail node; replaces the top-k prediction and the LP threshold")
parser.add_argument("--head_type",      required=False, default="disease",        help="type of the head node")
parser.add_argument("--tail_type",      required=False, default="drug",           help="type of the tail node")
parser.add_argument("--relation_type",  required=False, default="indication",     help="relation type between head and tail")
parser.add_argument("--frequency",      required=False, default=[0.10], nargs='+', type=float,
                    help="confidence: minimum node frequency, one output folder per value")
parser.add_argument("--N_top",          required=False, default=100,  type=int,   help="number of top tail predictions per head")
parser.add_argument("--N_metapath",     required=False, default=250,  type=int,   help="number of paths per direction (2 x N_metapath per pair)")
parser.add_argument("--temperature",    required=False, default=1.0,  type=float, help="sampling temperature")
parser.add_argument("--lp_threshold",   required=False, default=0.8,  type=float, help="minimum LP score to process a tail candidate")
parser.add_argument("--connect_isolated", action="store_true",
                    help="keep the strongest edge of a kept node that has no edge to another kept node")
parser.add_argument("--output_dir",     required=False, default="data/user_response/subnetworks",
                    help="folder for the subnetwork files (one subfolder per confidence)")

args = parser.parse_args()

SEED         = 1
TEMPERATURE  = args.temperature
N_METAPATH   = args.N_metapath
LP_THRESHOLD = args.lp_threshold
THRESHOLDS   = sorted(args.frequency, reverse=True)

set_seed(SEED)
print_reproducibility_settings(SEED)

device        = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
head_idx      = args.head_index
head_type     = args.head_type
tail_type     = args.tail_type
relation_type = args.relation_type
N_top         = args.N_top

print(f"Device        : {device}")
print(f"Head nodes    : {head_idx}")
print(f"Relation      : {relation_type}  ({head_type} → {tail_type})")
if args.tail_index is not None:
    print(f"Tail node     : {args.tail_index}  (given, no top-k prediction and no LP threshold)")
else:
    print(f"N_top         : {N_top}")
    print(f"LP threshold  : {LP_THRESHOLD}")
print(f"N_metapath    : {N_METAPATH}  per direction ({2 * N_METAPATH} paths per pair)")
print(f"Temperature   : {TEMPERATURE}")
print(f"Confidence    : {', '.join(f'{t:.3f}' for t in THRESHOLDS)} (minimum node frequency)")

#########################
# load parameters and data
with open("data/parameters.json", 'r') as file:
    all_param = json.load(file)

model_dir  = os.path.join(all_param['files']['data_dir'], 'model_checkpoints')
data_dir   = all_param['files']['data_dir']
output_dir = args.output_dir

checkpoint_path           = os.path.join(model_dir, "netmedgpt.pt")
checkpoint_path_LP        = os.path.join(model_dir, "netmedgpt_LP_indication.pt")

nodes = pd.read_csv(os.path.join(data_dir, 'KG/nodes_preprocessed.csv'), sep=',')
edge  = pd.read_csv(os.path.join(data_dir, 'KG/edges_preprocessed.csv'))
feat  = torch.load(os.path.join(data_dir, 'KG/embeddings_preprocessedKG.pt'))

# identify edge indices and concat with node indices
index_relations = edge[['relation', 'z_index', 'relation']].drop_duplicates()
index_relations.columns = ['node_type', 'node_index', 'node_name']
node_edge_indices = pd.concat([nodes, index_relations])
mask_token_id     = edge['z_index'].max() + 1
relation_token_id = edge.loc[edge['relation'] == relation_type, 'z_index'].drop_duplicates().values.item()

# for model instantiation
all_relation_type   = list(edge['relation'].unique())
node_types          = list(nodes['node_type'].unique())
entity              = node_types + all_relation_type + ['mask']
relation_index      = edge.loc[edge['relation'].isin(all_relation_type), ['relation', 'z_index']].drop_duplicates()
mask_row            = pd.DataFrame([['mask', mask_token_id]], columns=['relation', 'z_index'])
relation_mask_index = pd.concat([relation_index, mask_row], ignore_index=True)
vocab_size          = mask_token_id + 1

#########################
# load model
print('\nLoading model...')
checkpoint = torch.load(checkpoint_path, map_location=device)
param      = checkpoint['parameters']
state_dict = checkpoint['model_state_dict']

model = TransformerModel(
    vocab_size,
    param['hidden_channels'],
    param['nhead'],
    param['N_encoder_layers'],
    (param['walk_length'] * 2) - 1,
    device=device,
    feat=feat,
    nodes=nodes,
    entity=entity,
    relation_mask_index=relation_mask_index,
    pos_emb='fixed',
).to(device)
model.load_state_dict(state_dict)
model.eval()
print(f'Model loaded. Parameters: {sum(p.numel() for p in model.parameters()):,}')

#########################
# load LP indication classifier
print('Loading LP indication classifier...')
checkpoint_LP = torch.load(checkpoint_path_LP, map_location=device)
param_LP      = checkpoint_LP['parameters']
classifier    = Classifier(param_LP['hidden_channels_encoder'], param_LP['d_classifier'], device)
classifier.load_state_dict(checkpoint_LP['classifier_state_dict'])
classifier.eval()

# The contraindication score and the warning sign of the drug-disease consensus subnetworks are not computed here:
# they are defined for disease -> drug only, while this script works for any relation. They are part of the bulk
# pipeline (generate_subnetwork_all_frequencies.py / generate_subnetwork_node_frequencies.py +
# make_node_based_subnetworks.py) that produces the files of the user interface.

#########################
# lookup maps and constants
seq_len = param['walk_length'] * 2 - 1
n_mask  = seq_len - 3  # positions after [head, relation, tail] are masked

index_name_map = dict(zip(node_edge_indices['node_index'], node_edge_indices['node_name']))
index_type_map = dict(zip(node_edge_indices['node_index'], node_edge_indices['node_type']))
relation_edges = set(edge.loc[
    (edge['relation'] == relation_type) & (edge['node_types'] == f"{head_type}|{tail_type}"), 'xy'
])

tail_ids    = nodes.loc[nodes['node_type'] == tail_type, 'node_index'].values
tail_tensor = torch.tensor(tail_ids.astype(int)).to(device)
N_actual    = min(N_top, len(tail_ids))

# columns of the consensus files used by the user interface, with relation-neutral names for the two scores
# and the two node frequencies of the triplet; identical for every relation
OUT_COLUMNS = ["head_index", "relation_index", "tail_index", "head_prob", "relation_prob", "tail_prob",
               "head_prob_scaled", "relation_prob_scaled", "tail_prob_scaled", "head_type", "relation_type",
               "tail_type", "head_name", "tail_name", "pair_id", "lp_score", "pair_in_KG", "frequency",
               "head_frequency", "tail_frequency"]
PROB_COLUMNS = ['head_prob', 'relation_prob', 'tail_prob',
                'head_prob_scaled', 'relation_prob_scaled', 'tail_prob_scaled']

folder = {t: os.path.join(output_dir, f"threshold_{t:.3f}") for t in THRESHOLDS}
for f in folder.values():
    os.makedirs(f, exist_ok=True)

##############################################################################################################
# Step 1: top-k tail prediction for all head nodes (single batched pass); skipped if --tail_index is given
if args.tail_index is None:
    sentence = torch.full((len(head_idx), seq_len), mask_token_id, dtype=torch.long)
    sentence[:, 0] = torch.tensor(head_idx, dtype=torch.long)
    sentence[:, 1] = relation_token_id

    dataloader    = DataLoader(TensorDataset(sentence), batch_size=512, shuffle=False)
    top_tails_all = []

    for batch in tqdm(dataloader, desc='Top-k tails'):
        input_batch = batch[0].to(device)
        with torch.inference_mode():
            output = model(input_batch)
            logits = output[:, 2, tail_tensor]
            probs  = F.softmax(logits, dim=1)
            _, top_idx = torch.topk(probs, N_actual, dim=1)
            top_tails_all.append(tail_tensor[top_idx].cpu())

    top_tails_all = torch.cat(top_tails_all, dim=0)          # (n_heads, N_actual)
else:
    top_tails_all = torch.full((len(head_idx), 1), args.tail_index, dtype=torch.long)


##############################################################################################################
def metapath_generation_batched(walk_input, n_metapath, mask_token, model, T=1.0):
    """
    Generate n_metapath independent paths from a seed walk using a single batched
    forward pass per masked position (~50x fewer passes than the sequential approach).
    """
    walks = walk_input.expand(n_metapath, -1).clone()          # (n_metapath, L)
    L = walks.shape[1]
    probs        = torch.ones(n_metapath, L, dtype=torch.double, device=walks.device)
    probs_scaled = torch.ones(n_metapath, L, dtype=torch.double, device=walks.device)

    for pos in range(L):
        if walks[0, pos].item() != mask_token:
            continue
        with torch.inference_mode():
            output = model(walks)                               # (n_metapath, L, vocab_size)
        logits = output[:, pos, :]                              # (n_metapath, vocab_size)
        topk_logits, topk_indices = torch.topk(logits, k=5, dim=-1)
        p    = F.softmax(topk_logits,     dim=-1)
        p_sc = F.softmax(topk_logits / T, dim=-1)
        sampled = torch.multinomial(p_sc, num_samples=1).squeeze(-1)   # (n_metapath,)
        walks[:, pos]        = topk_indices.gather(1, sampled.unsqueeze(-1)).squeeze(-1)
        probs[:, pos]        = p.gather(   1, sampled.unsqueeze(-1)).squeeze(-1).to(torch.double)
        probs_scaled[:, pos] = p_sc.gather(1, sampled.unsqueeze(-1)).squeeze(-1).to(torch.double)

    return walks, probs_scaled, probs


def triplet_frequencies(triplet_df, n_metapath):
    """
    Direction-independent frequency of every sampled triplet: share of all 2 x n_metapath paths of a pair that contain
    it (A -r- B and B -r- A are the same triplet; counted at most once per path). One row per triplet.
    """
    df = triplet_df.copy()
    df["edge_a"] = df[["head_index", "tail_index"]].min(axis=1)
    df["edge_b"] = df[["head_index", "tail_index"]].max(axis=1)
    key = ["edge_a", "relation_index", "edge_b"]

    paths = df.drop_duplicates(key + ["path_id"])
    freq = (paths.groupby(key)["path_id"].nunique() / (2 * n_metapath)).rename("frequency")

    return (df.drop_duplicates(key)
              .merge(freq.reset_index(), on=key, how="left")
              .drop(columns=["edge_a", "edge_b", "path_id"])
              .reset_index(drop=True))


def node_frequencies(node_df, n_metapath):
    """
    Frequency of every sampled node: share of all 2 x n_metapath paths of a pair that contain it, counted at most once
    per path and independent of the relation and the position. Returns a node_index -> frequency mapping.
    """
    paths = node_df.drop_duplicates(["node_index", "path_id"])
    return (paths.groupby("node_index")["path_id"].nunique() / (2 * n_metapath)).to_dict()


def select_by_node_frequency(triplets, node_freq, threshold, connect_isolated=False):
    """
    Keep the triplets whose two nodes both have a node frequency >= threshold (the selection of
    make_node_based_subnetworks.py). With connect_isolated, a kept node without any surviving line additionally keeps
    its strongest line, so that it is not shown alone.
    Returns the kept triplets and the number of kept nodes and of isolated nodes.
    """
    keep = triplets[(triplets["head_frequency"] >= threshold) & (triplets["tail_frequency"] >= threshold)]
    kept_nodes = {n for n, f in node_freq.items() if f >= threshold}
    connected  = set(keep["head_index"]) | set(keep["tail_index"])
    isolated   = kept_nodes - connected

    if connect_isolated and isolated:
        touching = triplets[triplets["head_index"].isin(isolated) | triplets["tail_index"].isin(isolated)]
        if len(touching):
            strongest = touching.loc[touching.groupby(["head_index", "tail_index"])["frequency"].idxmax()]
            keep = pd.concat([keep, strongest]).drop_duplicates(
                subset=["head_index", "relation_index", "tail_index"])

    return keep, len(kept_nodes), len(isolated)


##############################################################################################################
# Step 2: per-head subnetwork generation with LP filtering and node-frequency selection
start_total = time.time()
all_saved   = []


def out_file(head_index, threshold):
    """output file of one head node at one confidence"""
    return os.path.join(folder[threshold], f'subnetwork_{head_index}.csv')


for i in tqdm(range(len(head_idx)), desc='Heads'):
    start      = time.time()
    head_index = head_idx[i]
    per_threshold = {t: [] for t in THRESHOLDS}
    # seed per head node: the sampled paths are the same as in the precomputed subnetworks
    set_seed(SEED + head_index)

    top_tails_i = top_tails_all[i].to(device)
    if args.tail_index is None:
        # LP scores of all top tails in a single forward pass
        batch_sen = torch.full((N_actual, seq_len), mask_token_id, dtype=torch.long, device=device)
        batch_sen[:, 0] = head_index
        batch_sen[:, 1] = relation_token_id
        batch_sen[:, 2] = top_tails_i

        with torch.inference_mode():
            embs     = model.get_embeddings(batch_sen, select='transformer')
            probs_lp = F.sigmoid(classifier(embs)).squeeze(-1)

        passing_js = (probs_lp >= LP_THRESHOLD).nonzero(as_tuple=True)[0].tolist()
        if not passing_js:
            print(f"Head {head_index}: no tails passed LP threshold — skipping")
            continue
    else:
        # the given pair is used as it is; its scores are still reported in the output columns
        batch_sen = torch.full((1, seq_len), mask_token_id, dtype=torch.long, device=device)
        batch_sen[:, 0] = head_index
        batch_sen[:, 1] = relation_token_id
        batch_sen[:, 2] = top_tails_i

        with torch.inference_mode():
            embs     = model.get_embeddings(batch_sen, select='transformer')
            probs_lp = F.sigmoid(classifier(embs)).squeeze(-1)

        passing_js = [0]

    for j in tqdm(passing_js, desc=f'  Head {head_index} (pairs)', leave=False):
        tail_index = top_tails_i[j].item()
        prob_lp    = probs_lp[j].item()
        is_existing = f'{head_index}|{tail_index}' in relation_edges

        walk1 = torch.tensor(
            [[head_index, relation_token_id, tail_index] + [mask_token_id] * n_mask],
            device=device,
        )
        walk2 = torch.tensor(
            [[tail_index, relation_token_id, head_index] + [mask_token_id] * n_mask],
            device=device,
        )

        walks1, psc1, p1 = metapath_generation_batched(walk1, N_METAPATH, mask_token_id, model, T=TEMPERATURE)
        walks2, psc2, p2 = metapath_generation_batched(walk2, N_METAPATH, mask_token_id, model, T=TEMPERATURE)

        metapath     = torch.cat([walks1, walks2], dim=0).detach().cpu().numpy()
        probs_arr    = torch.cat([p1,     p2    ], dim=0).detach().cpu().numpy()
        probs_sc_arr = torch.cat([psc1,   psc2  ], dim=0).detach().cpu().numpy()

        # triplets (positions k, k+1, k+2) and nodes (even positions) of the same paths
        triplets, prob_trips, prob_sc_trips, triplet_paths = [], [], [], []
        node_rows, node_paths = [], []
        for path_id, (row, p_sc, p) in enumerate(zip(metapath, probs_sc_arr, probs_arr)):
            for k in range(0, len(row) - 2, 2):
                triplets.append(row[k:k + 3].tolist())
                prob_trips.append(p[k:k + 3].tolist())
                prob_sc_trips.append(p_sc[k:k + 3].tolist())
                triplet_paths.append(path_id)
            for k in range(0, len(row), 2):
                node_rows.append(int(row[k]))
                node_paths.append(path_id)

        triplet_df = pd.concat([
            pd.DataFrame(triplets,      columns=['head_index', 'relation_index', 'tail_index']),
            pd.DataFrame(prob_trips,    columns=['head_prob', 'relation_prob', 'tail_prob']),
            pd.DataFrame(prob_sc_trips, columns=['head_prob_scaled', 'relation_prob_scaled', 'tail_prob_scaled']),
        ], axis=1)
        triplet_df['path_id'] = triplet_paths
        triplet_df = triplet_frequencies(triplet_df, N_METAPATH)

        node_freq = node_frequencies(pd.DataFrame({'node_index': node_rows, 'path_id': node_paths}), N_METAPATH)

        if triplet_df.empty:
            continue

        triplet_df['head_type']     = triplet_df['head_index'].map(index_type_map)
        triplet_df['relation_type'] = triplet_df['relation_index'].map(index_type_map)
        triplet_df['tail_type']     = triplet_df['tail_index'].map(index_type_map)
        triplet_df['head_name']     = triplet_df['head_index'].map(index_name_map)
        triplet_df['tail_name']     = triplet_df['tail_index'].map(index_name_map)
        triplet_df['pair_id']       = f'{head_index}|{tail_index}'
        triplet_df['lp_score']   = prob_lp
        triplet_df['pair_in_KG'] = is_existing
        # node frequency of the two nodes of every triplet
        triplet_df['head_frequency'] = triplet_df['head_index'].map(node_freq)
        triplet_df['tail_frequency'] = triplet_df['tail_index'].map(node_freq)
        # placeholder probability 1.0 of the fixed positions (never predicted by the model) -> NA
        triplet_df[PROB_COLUMNS] = triplet_df[PROB_COLUMNS].mask(triplet_df[PROB_COLUMNS] == 1, pd.NA)

        for t in THRESHOLDS:
            keep, n_nodes, n_isolated = select_by_node_frequency(triplet_df, node_freq, t, args.connect_isolated)
            if len(keep):
                per_threshold[t].append(keep[OUT_COLUMNS])

    written = []
    for t in THRESHOLDS:
        if not per_threshold[t]:
            continue
        final_df = pd.concat(per_threshold[t], ignore_index=True)
        out_path = out_file(head_index, t)
        final_df.to_csv(out_path, index=False)
        all_saved.append(out_path)
        written.append(f"{t:.3f}: {len(final_df)} triplets")

    elapsed = (time.time() - start) / 60
    if written:
        print(f"Head {head_index}: {len(passing_js)} pair(s) in {elapsed:.3f} min — " + ", ".join(written))
    else:
        print(f"Head {head_index}: nothing above the given confidence")

total_elapsed = (time.time() - start_total) / 60
print(f"\nDone in {total_elapsed:.2f} min — {len(all_saved)} file(s) written to {output_dir}")
for t in THRESHOLDS:
    print(f"  confidence {t:.3f}: {folder[t]}")
