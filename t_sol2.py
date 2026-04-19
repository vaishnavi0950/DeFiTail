import os
import random
import argparse
import torch as th
import torch.nn.functional as F
from transformers import AutoTokenizer
from model import BertGCN

MODEL_PATH = './ck/checkpoint.pth'  # overridden by --ckpt if provided
BERT_NAME = 'bert-base-uncased'
MAX_LEN = 128
DEVICE = 'cuda'
THRESHOLD = 0.50
NB_CLASS = 2

parser = argparse.ArgumentParser()
parser.add_argument('--ckpt', type=str, default='./ck/checkpoint.pth', help='Path to checkpoint file')
parser.add_argument('--num', type=int, default=10)
parser.add_argument('--folder', type=str, default=None)
parser.add_argument('--seed', type=int, default=42)
args = parser.parse_args()

random.seed(args.seed)

model = BertGCN(nb_class=NB_CLASS, pretrained_model=BERT_NAME)
MODEL_PATH = args.ckpt
ckpt = th.load(MODEL_PATH, map_location=DEVICE)
model.bert_model.load_state_dict(ckpt['bert_model'])
model.classifier.load_state_dict(ckpt['classifier'])
model.gcn.load_state_dict(ckpt['gcn'])
model.eval()

tokenizer = AutoTokenizer.from_pretrained(BERT_NAME)

def read_sol_file(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read().replace('\n', ' ')
    except Exception:
        return None

def predict_single(text):
    enc = tokenizer(text, max_length=MAX_LEN, truncation=True, padding='max_length', return_tensors='pt')
    with th.no_grad():
        cls_feat = model.bert_model(**enc)[0][:, 0]
        logits = model.classifier(cls_feat)
        probs = F.softmax(logits, dim=1)
    return probs[0]

def predict_folder():
    folder_path = args.folder
    if folder_path is None:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        folder_path = os.path.join(os.path.dirname(current_dir), 'test_pos')
    if not os.path.exists(folder_path):
        print(f'Folder not found: {folder_path}')
        return

    all_files = [f for f in os.listdir(folder_path) if f.endswith('.sol')]
    if not all_files:
        print('No .sol files found.')
        return

    random.shuffle(all_files)
    selected = all_files[:args.num]
    print(f'\nTesting {len(selected)} files from {folder_path}\n')

    vulnerable = safe = failed = 0

    for fname in selected:
        fpath = os.path.join(folder_path, fname)
        text = read_sol_file(fpath)
        if text is None:
            failed += 1
            print(f'{fname:40s} -> READ FAILED')
            continue

        probs = predict_single(text)
        safe_prob = probs[0].item()
        vuln_prob = probs[1].item()

        if vuln_prob > THRESHOLD:
            label = 'VULNERABLE'
            confidence = vuln_prob * 100
            vulnerable += 1
        else:
            label = 'SAFE'
            confidence = safe_prob * 100
            safe += 1

        print(f'{fname:40s} -> {label:11s} (Conf: {confidence:.2f}% | SAFE: {safe_prob:.3f} | VULN: {vuln_prob:.3f})')

    print('\n------ SUMMARY ------')
    print(f'Total Tested   : {len(selected)}')
    print(f'VULNERABLE     : {vulnerable}')
    print(f'SAFE           : {safe}')
    print(f'READ FAILED    : {failed}')

if __name__ == '__main__':
    predict_folder()
