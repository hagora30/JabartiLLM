import sys
from pathlib import Path

import pandas as pd
from cleaning import build_normalizer
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


CURRENT_WD = Path(__file__).parent
CLEAN_PATHS = [
    CURRENT_WD / "OUTPUT" / "phase1_train_cleaned.parquet",
    CURRENT_WD / "OUTPUT" / "phase2_train_cleaned.parquet",
]

OUTPUT_PATH = CURRENT_WD / "OUTPUT" / "tokenizer.json"
TEST_RESULTS_PATH = CURRENT_WD / "OUTPUT" / "tokenizer_test_results.txt"


VOCAB_SIZE = 32000
MIN_FREQUENCY = 2

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]", "[SEP]",
                  "[AR]", "[EN]",
                  "[SYS]", "[USER]", "[ASST]"]

def build_tokenizer():
    
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))

    tokenizer.normalizer = build_normalizer()
    tokenizer.pre_tokenizer = pre_tokenizers.Metaspace(prepend_scheme="always")
    tokenizer.decoder       = decoders.Metaspace(prepend_scheme="always")

    return tokenizer

def corpus_iterator(df , batch_size=1000):
    
    texts = df["text"].tolist()
    for i in range(0, len(texts), batch_size):
        yield texts[i:i+batch_size]
        
def train(tokenizer, df):
    
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=MIN_FREQUENCY,
        special_tokens=SPECIAL_TOKENS,
        show_progress=True,
    )
    
    tokenizer.train_from_iterator(corpus_iterator(df), trainer=trainer , length=len(df))
    
    return tokenizer

def main():
    print("STEP 1 : LOAD CLEANED CORPUS")
    frames = []
    for clean_path in CLEAN_PATHS:
        
        frame = pd.read_parquet(clean_path)
        print(f"{clean_path.name} : {len(frame)} ")
        frames.append(frame)
        
        df = pd.concat(frames, ignore_index=True)
    print("STEP 2 : BUILD TOKENIZER + TRAIN BPE")
    tokenizer = build_tokenizer()
    tokenizer = train(tokenizer=tokenizer, df = df)
    
    print("SANITY CHECK : ENCODE / DECODE")

    examples = [
        "جُمْهُورِيَّةُ مِصْرَ الْعَرَبِيَّة عاصمتها القاهرة",
        "أحمد إبراهيم آدم وُلد في مصر",
        "The United States and the United Nations signed the agreement",
        "machine learning models require large amounts of training data",
    ]

    with open(TEST_RESULTS_PATH, "w", encoding="utf-8") as file:
        file.write("TOKENIZER SANITY CHECK RESULTS\n")
        file.write("=" * 60 + "\n")
        file.write(f"Vocabulary size: {tokenizer.get_vocab_size()}\n")
        file.write(f"Number of test examples: {len(examples)}\n")
        file.write("=" * 60 + "\n\n")

        for text in examples:
            encoded = tokenizer.encode(text, add_special_tokens=False)
            decoded_text = tokenizer.decode(encoded.ids)

            result = (
                f"Input   : {text}\n"
                f"Tokens  : {encoded.tokens}\n"
                f"IDs     : {encoded.ids}\n"
                f"Decoded : {decoded_text}\n"
                f"{'=' * 60}\n\n"
            )

            print(result)
            file.write(result)

    print(f"Test results saved to: {TEST_RESULTS_PATH}")

    tokenizer.save(str(OUTPUT_PATH))
    
if __name__ == "__main__":
     main()   