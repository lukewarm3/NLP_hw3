import torch
import math
import random
import tqdm
from sacrebleu.metrics import BLEU, CHRF, TER


from utils import BPETokenizer, LayerNorm, PositionalEncoding, download_dataset, translate


class Embedding(torch.nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int):
        super(Embedding, self).__init__()
        # TODO: initialze weights for initial embedding and positional encodings.
        # ! TIP use torch.nn.Embedding and PositionalEncoding from utils.
        self.embedding = torch.nn.Embedding(vocab_size, embed_dim)
        self.positional_encoding = PositionalEncoding(embed_dim)

    def forward(self, x):
        # TODO: Apply initial embedding weights to x first, then positional encoding.
        return self.positional_encoding(self.embedding(x))


class FeedForward(torch.nn.Module):
    def __init__(self, embed_dim: int, ff_dim: int):
        super(FeedForward, self).__init__()
        # TODO: initialize weights for W1 and W2 with appropriate dimension mappings
        # ! TIP use torch.nn.Linear
        self.W1 = torch.nn.Linear(embed_dim, ff_dim)
        self.W2 = torch.nn.Linear(ff_dim, embed_dim)
        self.relu = torch.nn.ReLU()

    def forward(self, x):
        # TODO Apply the FFN equation.
        # ! TIP use torch.nn.ReLU
        return self.W2(self.relu(self.W1(x)))


class MaskedAttention(torch.nn.Module):
    def __init__(self, embed_dim):
        super(MaskedAttention, self).__init__()
        # TODO: initialize weights for Wq, Wk, Wv, Wo
        # ! TIP use torch.nn.Linear
        self.Wq = torch.nn.Linear(embed_dim, embed_dim)
        self.Wk = torch.nn.Linear(embed_dim, embed_dim)
        self.Wv = torch.nn.Linear(embed_dim, embed_dim)
        self.Wo = torch.nn.Linear(embed_dim, embed_dim)

    def forward(self, q, k, v, mask=None):
        # TODO: Build up to the attention equation (including softmax and Wo)
        # ! TIP function arguments: q is the x used with Wq, k is the x used with Wk, and v is the x used with Wv
        # ! TIP if mask is not None: logits = logits.masked_fill(mask == 0, -torch.inf)
        q = self.Wq(q)
        k = self.Wk(k)
        v = self.Wv(v)
        d_k = k.size(-1)
        logits = q @ k.transpose(-2, -1) / math.sqrt(d_k)
        if mask is not None:
            logits = logits.masked_fill(mask == 0, -torch.inf)
        attn = torch.nn.functional.softmax(logits, dim=-1)
        return self.Wo(attn @ v)


class Encoder(torch.nn.Module):
    def __init__(self, embed_dim: int, ff_dim: int):
        super(Encoder, self).__init__()
        # TODO: initialize weights for:
            # layer normalization (provided in utils)
            # self-attention (use MaskedAttention class)
            # feedforward (use FeedForward class)
        self.norm1 = LayerNorm(embed_dim)
        self.norm2 = LayerNorm(embed_dim)
        self.self_attention = MaskedAttention(embed_dim)
        self.ff = FeedForward(embed_dim, ff_dim)

    def forward(self, src_embs):
        # TODO: Pass src_embs through each module of the encoder block.
        # ! TIP Apply LayerNorm *before* each residual connection, but remember that in the residual connection (old + new), old is pre-LayerNorm.
        # ! TIP Residual connection is implemented simply with the + operator.
        # ! HINT For example, for the FFN, this would look like: encs = encs + self.ff(self.norm(encs)))
        normed = self.norm1(src_embs)
        encs = src_embs + self.self_attention(normed, normed, normed)
        normed = self.norm2(encs)
        encs = encs + self.ff(normed)
        return encs


class Decoder(torch.nn.Module):
    def __init__(self, embed_dim: int, ff_dim: int):
        super(Decoder, self).__init__()
        # TODO: initialize weights for:
            # layer normalization (provided in utils)
            # self-attention (use MaskedAttention class)
            # cross-attention (use MaskedAttention class)
            # feedforward (use FeedForward class)
        self.norm1 = LayerNorm(embed_dim)
        self.norm2 = LayerNorm(embed_dim)
        self.norm3 = LayerNorm(embed_dim)
        self.self_attention = MaskedAttention(embed_dim)
        self.cross_attention = MaskedAttention(embed_dim)
        self.ff = FeedForward(embed_dim, ff_dim)

    def forward(self, src_encs, tgt_embs):
        seq_len, device = tgt_embs.size(1), tgt_embs.device
        causal_mask = torch.tril(torch.ones((1, seq_len, seq_len), device=device)).bool()
        # TODO: Pass tgt_embs through each module of the decoder block.
        # ! TIP Same tips and hints as in Encoder
        # ! TIP Decoder self-attention operates on tgt_encs (remember to pass in the mask!).
        # ! TIP Cross-attention operates on tgt_encs (for query) AND src_encs (for key and value). Only tgt_encs gets LayerNorm-ed in this case. No mask for cross-attention.
        normed = self.norm1(tgt_embs)
        encs = tgt_embs + self.self_attention(normed, normed, normed, causal_mask)
        normed = self.norm2(encs)
        encs = encs + self.cross_attention(normed, src_encs, src_encs)
        normed = self.norm3(encs)
        encs = encs + self.ff(normed) # output size is (target_size, embed_size)
        return encs


class Model(torch.nn.Module):
    def __init__(self, src_vocab_size: int, tgt_vocab_size: int, embed_dim: int, ff_dim: int):
        super(Model, self).__init__()
        # TODO: initialize weights for:
            # source embeddings
            # target embeddings
            # encoder
            # decoder
            # out_proj
        self.src_embed = Embedding(src_vocab_size, embed_dim)
        self.tgt_embed = Embedding(tgt_vocab_size, embed_dim)
        self.encoder = Encoder(embed_dim, ff_dim)
        self.decoder = Decoder(embed_dim, ff_dim)
        self.out_proj = torch.nn.Linear(embed_dim, tgt_vocab_size)

    def encode(self, src_nums):
        # TODO: get source embeddings and apply encoder
        src_embs = self.src_embed(src_nums)
        return self.encoder(src_embs)

    def decode(self, src_encs, tgt_nums):
        # TODO: get target embeddings and apply decoder
        tgt_embs = self.tgt_embed(tgt_nums)
        return self.decoder(src_encs, tgt_embs)

    def forward(self, src_nums, tgt_nums):
        # TODO: call encode() and decode(), pass into out_proj
        src_encs = self.encode(src_nums)
        tgt_encs = self.decode(src_encs, tgt_nums)
        return self.out_proj(tgt_encs)

def add_bos_eos(ids, bos_id, eos_id):
    return [bos_id] + ids + [eos_id]

def main():

    ### DATA AND TOKENIZATION
    src_lang, tgt_lang = 'de', 'en'
    download_dataset('bentrevett/multi30k', src_lang, tgt_lang)

    # TODO: tokenize splits with BPETokenizer (see utils)
        # keep separate tokenizers for German (de) and English (en)
        # specify vocabulary size 10000
        # tokenizer.tokenize() produces a numberized token sequence as a list
        # use denumberize() to see the tokens as text
        # remember to add BOS and EOS
        # ! HINT src_nums = [src_tokenizer.numberize('<BOS>')] + src_tokenizer.tokenize(src_sent) + [src_tokenizer.numberize('<EOS>')]
    # TODO: assemble the train, dev, and test data to pass into the model, each as a list of tuples (src_nums, tgt_nums) corresponding to each parallel sentence
    VOCAB_SIZE = 10000
    DATA_DIR = 'data'
    TRAIN_SRC = f"{DATA_DIR}/train.{src_lang}.txt"
    TRAIN_TGT = f"{DATA_DIR}/train.{tgt_lang}.txt"
    DEV_SRC = f"{DATA_DIR}/dev.{src_lang}.txt"
    DEV_TGT = f"{DATA_DIR}/dev.{tgt_lang}.txt"
    TEST_SRC = f"{DATA_DIR}/test.{src_lang}.txt"
    TEST_TGT = f"{DATA_DIR}/test.{tgt_lang}.txt"
    src_tokenizer = BPETokenizer(src_lang, VOCAB_SIZE)
    tgt_tokenizer = BPETokenizer(tgt_lang, VOCAB_SIZE)
    src_train = []
    src_dev = []
    src_test = []
    tgt_train = []
    tgt_dev = []
    tgt_test = []
    with open(TRAIN_SRC, 'r') as f: src_train = [src_tokenizer.tokenize(line.strip()) for line in f]
    with open(TRAIN_TGT, 'r') as f: tgt_train = [tgt_tokenizer.tokenize(line.strip()) for line in f]
    with open(DEV_SRC, 'r') as f: src_dev = [src_tokenizer.tokenize(line.strip()) for line in f]
    with open(DEV_TGT, 'r') as f: tgt_dev = [tgt_tokenizer.tokenize(line.strip()) for line in f]
    with open(TEST_SRC, 'r') as f: src_test = [src_tokenizer.tokenize(line.strip()) for line in f]
    with open(TEST_TGT, 'r') as f: tgt_test = [tgt_tokenizer.tokenize(line.strip()) for line in f]

    SRC_BOS_ID = src_tokenizer.numberize('<BOS>')
    SRC_EOS_ID = src_tokenizer.numberize('<EOS>')
    TGT_BOS_ID = tgt_tokenizer.numberize('<BOS>')
    TGT_EOS_ID = tgt_tokenizer.numberize('<EOS>')

    src_train = [add_bos_eos(src, SRC_BOS_ID, SRC_EOS_ID) for src in src_train]
    tgt_train = [add_bos_eos(tgt, TGT_BOS_ID, TGT_EOS_ID) for tgt in tgt_train]
    src_dev = [add_bos_eos(src, SRC_BOS_ID, SRC_EOS_ID) for src in src_dev]
    tgt_dev = [add_bos_eos(tgt, TGT_BOS_ID, TGT_EOS_ID) for tgt in tgt_dev]
    src_test = [add_bos_eos(src, SRC_BOS_ID, SRC_EOS_ID) for src in src_test]
    tgt_test = [add_bos_eos(tgt, TGT_BOS_ID, TGT_EOS_ID) for tgt in tgt_test]

    # Report the English tokenizer’s output for the first 10 sentences of the English side of the test set.
    first_10_en_ids = tgt_test[:10]
    for i, ids in enumerate(first_10_en_ids, 1):
        print(f"{i:02d}:", ids)

    # Assemble sentence-level pairs as [(src_list, tgt_list), ...]
    train_pair = list(zip(src_train, tgt_train))
    dev_pair = list(zip(src_dev, tgt_dev))
    test_pair = list(zip(src_test, tgt_test))

    ### TRAINING

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # TODO: declare model, loss function, and optimizer
    # ! TIP use torch.nn.CrossEntropyLoss and torch.optim.Adam with embed_dim = 512, ff_dim = 1024, and lr = 3e-4
    # ! TIP put the model on the device!
    model = Model(src_tokenizer.get_vocab_size(), tgt_tokenizer.get_vocab_size(), 512, 1024)
    model.to(device)
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)

    ### LOADING
    # state_dict = torch.load(f'model.{src_lang}-{tgt_lang}.pth', map_location=device)
    # model = Model(src_tokenizer.get_vocab_size(), tgt_tokenizer.get_vocab_size(), 512, 1024)
    # model.to(device)
    # model.load_state_dict(state_dict)

    for epoch in range(5):
        # TODO: implement training loop (similar to RNN/LSTM)
        # ! TIP use the tqdm.tqdm() iterator for a progress bar
        # ! TIP remember to shuffle the training data and put do model.train()
        # ! HINT src_nums = torch.tensor(src_nums, device=device).unsqueeze(0) -- do the same for tgt_nums
        # ! HINT per-sentence loss: train_loss += loss.item() * num_tgt_tokens
        # ! HINT per-epoch average loss: train_loss /= total_tokens
        model.train()

        random.shuffle(train_pair)

        train_loss = 0
        total_tokens = 0
        for i, (src_nums, tgt_nums) in enumerate(tqdm.tqdm(train_pair, desc=f"Epoch {epoch+6}"), 1):
            src_nums = torch.tensor(src_nums, device=device).unsqueeze(0)
            tgt_nums = torch.tensor(tgt_nums, device=device).unsqueeze(0)

            logits = model(src_nums, tgt_nums[:, :-1])    # (1, target_size, vocab_size)
            logits = logits.view(-1, logits.size(-1))  # (target_size, vocab_size)
            targets = tgt_nums[:, 1:].view(-1)  # (target_size,)
            loss = loss_fn(logits, targets)
            train_loss += loss.item() * (tgt_nums.size(1) - 1)
            total_tokens += tgt_nums.size(1) - 1

            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            optimizer.zero_grad()

            if i % 5000 == 0:
              print("Train Loss: ", train_loss / total_tokens)

        train_loss /= total_tokens
        print(f"Epoch {epoch+1} Train Loss: {train_loss:.4f}")

    ### SAVING
    torch.save(model.state_dict(), f'model.{src_lang}-{tgt_lang}.pth')

    ### DEV EVALUATION
    model.eval()
    with torch.no_grad():
        dev_loss = 0
        dev_total = 0

        for src_nums, tgt_nums in tqdm.tqdm(dev_pair, desc="Evaluating Dev Set"):
            src_nums = torch.tensor(src_nums, device=device).unsqueeze(0)
            tgt_nums = torch.tensor(tgt_nums, device=device).unsqueeze(0)

            logits = model(src_nums, tgt_nums[:, :-1])  # (1, target_size, vocab_size)
            logits = logits.view(-1, logits.size(-1))  # (target_size, vocab_size)
            targets = tgt_nums[:, 1:].view(-1)  # (target_size,)

            # Compute loss
            loss = loss_fn(logits, targets)
            dev_loss += loss.item() * (tgt_nums.size(1) - 1)

            # Compute accuracy (exact token match)
            predictions = logits.argmax(dim=-1)
            #print(tgt_tokenizer.detokenize(tgt_nums.squeeze().tolist()))
            # dev_correct += (predictions == targets).sum().item()
            dev_total += tgt_nums.size(1) - 1

        dev_loss /= dev_total

        print(f"Dev Loss: {dev_loss:.4f}")

    ### TRANSLATE
    # TODO: translate test set with translate() (see utils)
    # ! TIP: remember to do model.eval() and with torch.no_grad()
    # ! TIP: looping over the test set, keep appending to a predictions list and a references list. Use tgt_tokenizer.detokenize() to produce the string that should be appended to those lists.
    model.eval()
    with torch.no_grad():
        predictions = []
        references = []
        for src_nums, tgt_nums in tqdm.tqdm(test_pair, desc=f"Translating Test Set"):
            src_nums = torch.tensor(src_nums, device=device).unsqueeze(0)
            src_encs = model.encode(src_nums)
            pred_nums = translate(src_encs, model, tgt_tokenizer)
            predictions.append(pred_nums)
            references.append(tgt_nums)

    ### EVALUATE
    # TODO: compute evaluation metrics BLEU, chrF, and TER for the test set
    # ! TIP use {metric}.corpus_score(hypotheses, [references]).score
    bleu, chrf, ter = BLEU(), CHRF(), TER()

    # Detokenize predictions and references to strings
    pred_strings = [tgt_tokenizer.detokenize(pred) for pred in predictions]
    ref_strings = [tgt_tokenizer.detokenize(ref) for ref in references]

    bleu_score = bleu.corpus_score(pred_strings, [ref_strings]).score
    chrf_score = chrf.corpus_score(pred_strings, [ref_strings]).score
    ter_score = ter.corpus_score(pred_strings, [ref_strings]).score
    print(f"BLEU Score: {bleu_score:.4f}")
    print(f"chrF Score: {chrf_score:.4f}")
    print(f"TER Score: {ter_score:.4f}")

    # look at the translation for the first 20 sentences
    first_20_predictions = predictions[:20]
    first_20_references = references[:20]
    for i, (pred, ref) in enumerate(zip(first_20_predictions, first_20_references), 1):
        print(f"{i:02d}: {tgt_tokenizer.detokenize(pred)}")
        print(f"    {tgt_tokenizer.detokenize(ref)}")
        print()


if __name__ == '__main__':
    main()
