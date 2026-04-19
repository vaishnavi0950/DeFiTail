import os
import random
import argparse

import torch as th
import torch.nn.functional as F
import scipy.sparse as sp
import numpy as np
import dgl

from transformers import AutoTokenizer
from model import BertGCN

# -------- CONFIG --------
MODEL_PATH = "./ck/checkpoint.pth"
BERT_NAME = "bert-base-uncased"
MAX_LEN = 128
DEVICE = "cpu"
THRESHOLD = 0.50
NB_CLASS = 2

# -------- ARGUMENTS --------
parser = argparse.ArgumentParser()
parser.add_argument("--num", type=int, default=10, help="Number of .sol files to test")
parser.add_argument("--folder", type=str, default=None,
                    help="Path to .sol folder (default: ../test_pos)")
args = parser.parse_args()

# -------- LOAD MODEL --------
model = BertGCN(nb_class=NB_CLASS, pretrained_model=BERT_NAME)
ckpt = th.load(MODEL_PATH, map_location=DEVICE)

model.bert_model.load_state_dict(ckpt["bert_model"])
model.classifier.load_state_dict(ckpt["classifier"])
model.gcn.load_state_dict(ckpt["gcn"])
model.eval()

tokenizer = AutoTokenizer.from_pretrained(BERT_NAME)

# -------- READ RAW .SOL --------
def read_sol_file(file_path):
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read().replace("\n", " ")
    except Exception:
        return None

# -------- BATCH PREDICT --------
def predict_batch(texts):
    n = len(texts)

    all_ids = []
    all_masks = []

    for text in texts:
        enc = tokenizer(
            text,
            max_length=MAX_LEN,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )
        all_ids.append(enc.input_ids)
        all_masks.append(enc.attention_mask)

    input_ids = th.cat(all_ids, dim=0)
    attn_mask = th.cat(all_masks, dim=0)

    with th.no_grad():
        cls_feats = model.bert_model(
            input_ids=input_ids,
            attention_mask=attn_mask
        )[0][:, 0]

        # FIXED: proper adjacency matrix
        adj = sp.csr_matrix(np.ones((n, n), dtype=np.float32) / float(n))

        g = dgl.from_scipy(adj.astype("float32"), eweight_name="edge_weight")
        g.ndata["input_ids"] = input_ids
        g.ndata["attention_mask"] = attn_mask
        g.ndata["cls_feats"] = cls_feats

        idx = th.arange(n, dtype=th.long)
        logits = model(g, idx)
        probs = th.exp(logits)

    return probs

# -------- SINGLE SAMPLE --------
def predict_single(text):
    enc = tokenizer(
        text,
        max_length=MAX_LEN,
        truncation=True,
        padding="max_length",
        return_tensors="pt"
    )

    with th.no_grad():
        cls_feat = model.bert_model(**enc)[0][:, 0]
        logits = model.classifier(cls_feat)
        probs = F.softmax(logits, dim=1)

    return probs[0]

# -------- TEST FOLDER --------
def predict_folder():
    folder_path = args.folder

    if folder_path is None:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        folder_path = os.path.join(os.path.dirname(current_dir), "test_pos")

    if not os.path.exists(folder_path):
        print("Folder not found: {}".format(folder_path))
        return

    all_files = [f for f in os.listdir(folder_path) if f.endswith(".sol")]

    if not all_files:
        print("No .sol files found.")
        return

    random.shuffle(all_files)
    selected = all_files[:args.num]

    print("\nTesting {} files from {}\n".format(len(selected), folder_path))

    texts = []
    names = []
    failed = []

    for fname in selected:
        fpath = os.path.join(folder_path, fname)
        text = read_sol_file(fpath)

        if text is None:
            failed.append(fname)
            print("{:40s} -> READ FAILED".format(fname))
        else:
            texts.append(text)
            names.append(fname)

    vulnerable = 0
    safe = 0

    if texts:
        if len(texts) >= 2:
            probs_batch = predict_batch(texts)
        else:
            probs_batch = predict_single(texts[0]).unsqueeze(0)

        for i, fname in enumerate(names):
            safe_prob = probs_batch[i][0].item()
            vuln_prob = probs_batch[i][1].item()

            if vuln_prob > THRESHOLD:
                label = "VULNERABLE"
                confidence = vuln_prob * 100
                vulnerable += 1
            else:
                label = "SAFE"
                confidence = safe_prob * 100
                safe += 1

            print("{:40s} -> {:11s} (Conf: {:.2f}% | SAFE: {:.3f} | VULN: {:.3f})"
                  .format(fname, label, confidence, safe_prob, vuln_prob))

    print("\n------ SUMMARY ------")
    print("Total Tested   : {}".format(len(selected)))
    print("VULNERABLE     : {}".format(vulnerable))
    print("SAFE           : {}".format(safe))
    print("READ FAILED    : {}".format(len(failed)))

# -------- RUN --------
predict_folder()
