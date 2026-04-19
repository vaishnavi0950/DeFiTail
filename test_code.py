import os
import random
import argparse
import torch as th
from transformers import AutoTokenizer
from model import BertGCN

# -------- CONFIG --------
MODEL_PATH = "./checkpoint/bert-base-uncased_gcn_np_Access_Control/checkpoint.pth"
BERT_NAME = "bert-base-uncased"
MAX_LEN = 256
DEVICE = "cpu"
THRESHOLD = 0.60   # vulnerable probability threshold

# -------- ARGUMENTS --------
parser = argparse.ArgumentParser()
parser.add_argument("--num", type=int, required=True, help="Number of .code files to test")
args = parser.parse_args()

# -------- LOAD MODEL --------
model = BertGCN(nb_class=2, pretrained_model=BERT_NAME)
ckpt = th.load(MODEL_PATH, map_location=DEVICE)

model.bert_model.load_state_dict(ckpt['bert_model'])
model.classifier.load_state_dict(ckpt['classifier'])

model.eval()

tokenizer = AutoTokenizer.from_pretrained(BERT_NAME)

# -------- SINGLE FILE PREDICT --------
def predict_code(file_path):
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        opcode = f.read().strip()

    inputs = tokenizer(
        opcode,
        max_length=MAX_LEN,
        truncation=True,
        padding="max_length",
        return_tensors="pt"
    )

    with th.no_grad():
        outputs = model.bert_model(**inputs)[0][:, 0]
        logits = model.classifier(outputs)
        probs = th.softmax(logits, dim=1)[0]

    safe_prob = probs[0].item()
    vuln_prob = probs[1].item()

    if vuln_prob > THRESHOLD:
        label = "VULNERABLE"
        confidence = vuln_prob * 100
    else:
        label = "SAFE"
        confidence = safe_prob * 100

    return label, confidence, safe_prob, vuln_prob

# -------- FOLDER TEST --------
def predict_folder():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(current_dir)
    folder_path = os.path.join(parent_dir, "incoming")

    if not os.path.exists(folder_path):
        print("incoming folder not found")
        return

    files = [f for f in os.listdir(folder_path) if f.endswith(".code")]

    if len(files) == 0:
        print("No .code files found in incoming/")
        return

    random.shuffle(files)
    files = files[:args.num]

    vulnerable = 0
    safe = 0

    print(f"\nTesting {len(files)} files from incoming/\n")

    for file in files:
        full_path = os.path.join(folder_path, file)

        try:
            label, confidence, safe_prob, vuln_prob = predict_code(full_path)

            print(
                f"{file:30s} -> {label:11s} "
                f"(Conf: {confidence:.2f}% | SAFE: {safe_prob:.3f} | VULN: {vuln_prob:.3f})"
            )

            if label == "VULNERABLE":
                vulnerable += 1
            else:
                safe += 1

        except Exception as e:
            print(f"{file} -> ERROR: {e}")

    print("\n------ SUMMARY ------")
    print("Total Tested :", len(files))
    print("VULNERABLE  :", vulnerable)
    print("SAFE        :", safe)

# -------- RUN --------
predict_folder()
