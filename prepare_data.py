

def makedata(dataset_path_src, dataset_path_tgt, data_path, corpus_path, split):
    f_src = open(dataset_path_src, "r")
    f_tgt = open(dataset_path_tgt, "r")

    f_data_path = open(data_path, "a+", encoding='utf8')
    f_corpus_path = open(corpus_path, "a+", encoding='utf8')
    write_data_id = 0
    count, empty_ignored, limit_ignored = 0, 0, 0

    while True:
        f_line = f_src.readline()
        f_line_tgt = f_tgt.readline()

        if f_line == "":
            break
        if f_line_tgt == "":
            break

        if f_line == "" or f_line_tgt == "":
            print('WARNING: source and target in train file do not have the same number of sentences')
            break

        f_line = f_line.strip()
        f_line_tgt = f_line_tgt.strip()

        # source and/or target are empty
        if f_line == "" or f_line_tgt == "":
            print('WARNING: ignoring an empty line (' + str(count + 1) + ')')
            empty_ignored += 1
            continue

        f_line = f_line.lower()
        f_line_tgt = f_line_tgt.lower()

        f_data_path.write(str(write_data_id) + "\t" + split + "\t" + f_line_tgt + "\n")
        f_corpus_path.write(f_line + "\n")

        write_data_id += 1

    f_src.close()
    f_tgt.close()

    f_data_path.close()
    f_corpus_path.close()

    return dataset_path_src

if __name__ == '__main__':
    dir_lists = [r"Access_Control", r"Flash_Loan_attack"]

    trainpre = r"../dataset/path_selection/data/train_"
    testpre = r"../dataset/path_selection/data/test_"

    for dir in dir_lists:
        train_dataset_path_src = trainpre + dir + ".src"
        train_dataset_path_tgt = trainpre + dir + ".tgt"

        test_dataset_path_src = testpre + dir + ".src"
        test_dataset_path_tgt = testpre + dir + ".tgt"
        data_path = r"./data/np_" + dir + ".txt"
        corpus_path = r"./data/corpus/np_" + dir + ".clean.txt"

        print("prepare the training data .....")
        data_train = makedata(train_dataset_path_src, train_dataset_path_tgt, data_path, corpus_path, r"train")

        print("prepare the testing data ......")
        data_test = makedata(test_dataset_path_src, test_dataset_path_tgt, data_path, corpus_path, r"test")
