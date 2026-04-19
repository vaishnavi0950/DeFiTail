import os
import random
import re
import solcx
from pyevmasm import disassemble_all

print("Setting up compilers... please wait.")
try:
    versions = ['0.4.25', '0.5.16', '0.6.12', '0.8.19']
    for v in versions:
        if v not in [str(x) for x in solcx.get_installed_solc_versions()]:
            solcx.install_solc(v)
except Exception as e:
    print(f"Note: Some compilers might already be installed: {e}")


def brute_force_clean(content):
    """Safer cleaning (does NOT break contracts)"""
    # Remove imports
    content = re.sub(r'import\s+["\'].*?["\'];', '', content)
    content = re.sub(r'import\s+\{.*?\}\s+from\s+["\'].*?["\'];', '', content)

    # Remove 'using ... for ...'
    content = re.sub(r'using\s+.*?;', '', content)

    # Safer inheritance removal (ONLY in contract declaration)
    content = re.sub(r'(contract\s+\w+)\s+is\s+[^{]+', r'\1', content)

    return content


def try_compile(content, version):
    try:
        compiled = solcx.compile_source(
            content,
            output_values=["bin-runtime"],
            solc_version=version
        )

        if not compiled:
            return None

        contract_id = max(compiled.keys(), key=lambda x: len(compiled[x]['bin-runtime']))
        bytecode = compiled[contract_id]['bin-runtime']

        if not bytecode:
            return None

        instrs = disassemble_all(bytes.fromhex(bytecode))
        return " ".join([instr.name for instr in instrs])

    except Exception as e:
        return None


def get_opcodes(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()

        # Try WITHOUT cleaning first (important)
        versions_to_try = ["0.8.19", "0.6.12", "0.5.16", "0.4.25"]

        for version in versions_to_try:
            opcodes = try_compile(content, version)
            if opcodes:
                return opcodes

        # If failed → try cleaned version
        clean_content = brute_force_clean(content)

        for version in versions_to_try:
            opcodes = try_compile(clean_content, version)
            if opcodes:
                return opcodes

        # Debug (optional - uncomment if needed)
        # print(f"[FAILED] {file_path}")

        return None

    except Exception as e:
        print(f"[FILE ERROR] {file_path}: {e}")
        return None


def run_peacefully():
    random.seed(42)

    base_path = "sample_data"
    data_dir = "data"
    corpus_dir = os.path.join(data_dir, "corpus")

    os.makedirs(corpus_dir, exist_ok=True)

    f_data = open(os.path.join(data_dir, "np_Access_Control.txt"), "w", encoding="utf8")
    f_corpus = open(os.path.join(corpus_dir, "np_Access_Control.clean.txt"), "w", encoding="utf8")

    idx = 0
    categories = [("negative samples", "0"), ("positive samples", "1")]

    for folder, label in categories:
        path = os.path.join(base_path, folder)

        if not os.path.exists(path):
            print(f"Folder {folder} not found!")
            continue

        print(f"\n--- Processing {folder} ---")

        files = [f for f in os.listdir(path) if f.endswith(".sol")]

        for file in files:
            file_path = os.path.join(path, file)

            opcodes = get_opcodes(file_path)

            if opcodes:
                rand = random.random()
                split = "test" if rand < 0.1 else ("val" if rand < 0.2 else "train")

                f_data.write(f"{idx}\t{split}\t{label}\n")
                f_corpus.write(opcodes + "\n")

                idx += 1

                if idx % 50 == 0:
                    print(f"Processed {idx} files successfully...")

            # OPTIONAL: track failures
            # else:
            #     print(f"FAILED: {file_path}")

    f_data.close()
    f_corpus.close()

    print("\n--- FINISHED ---")
    print(f"Total successful conversions: {idx}")


if __name__ == "__main__":
    run_peacefully()

