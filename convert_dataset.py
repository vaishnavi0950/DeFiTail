import os
import random

def convert_dataset():
    base_path = "sample_data"
    pos_path = os.path.join(base_path, "positive samples")
    neg_path = os.path.join(base_path, "negative samples")

    data_dir = "data"
    corpus_dir = os.path.join(data_dir, "corpus")

    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(corpus_dir, exist_ok=True)

    data_file = os.path.join(data_dir, "np_Access_Control.txt")
    corpus_file = os.path.join(corpus_dir, "np_Access_Control.clean.txt")

    samples = []

    # negative samples (label 0)
    for file in os.listdir(neg_path):
        if file.endswith(".sol"):
            with open(os.path.join(neg_path, file), "r", encoding="utf8", errors="ignore") as f:
                content = f.read().replace("\n", " ")
                samples.append((content, 0))

    # positive samples (label 1)
    for file in os.listdir(pos_path):
        if file.endswith(".sol"):
            with open(os.path.join(pos_path, file), "r", encoding="utf8", errors="ignore") as f:
                content = f.read().replace("\n", " ")
                samples.append((content, 1))

    # shuffle dataset
    random.shuffle(samples)

    total = len(samples)
    train_size = int(0.8 * total)

    f_data = open(data_file, "w", encoding="utf8")
    f_corpus = open(corpus_file, "w", encoding="utf8")

    for idx, (content, label) in enumerate(samples):

        if idx < train_size:
            split = "train"
        else:
            split = "test"

        f_data.write(f"{idx}\t{split}\t{label}\n")
        f_corpus.write(content + "\n")

    f_data.close()
    f_corpus.close()

    print("Dataset conversion completed.")
    print("Total samples:", total)
    print("Train samples:", train_size)
    print("Test samples:", total - train_size)


if __name__ == "__main__":
    convert_dataset()
