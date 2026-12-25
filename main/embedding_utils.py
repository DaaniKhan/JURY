"""
embedding_utils.py - dataset loader, model loaders and single-molecule embedding extraction.

Imported by the embedding scripts (not a command-line script):
    extract_embeddings.py   MolecularDataset, load_model_and_tokenizer, extract_embedding
    ecfp_embeddings.py      MolecularDataset
    extract_random_init.py  MolecularDataset, extract_embedding, MODEL_LOADERS, load_model_and_tokenizer
    control_features.py     MolecularDataset

Contents:
    MolecularDataset          pre-split CSV loader (columns: smiles_standarized, label)
    *Loader, MODEL_LOADERS    one loader class per supported model, keyed by Hugging Face name
    load_model_and_tokenizer  returns (model, tokenizer, model_type)
    extract_embedding         pooler_output if the model returns one, else attention-masked mean
                              of the last hidden state (seq2seq: encoder last hidden state)

Supported models:
- ibm-research/MoLFormer-XL-both-10pct (masked)
- DeepChem/ChemBERTa-77M-MLM (masked)
- ibm-research/GP-MoLFormer-Uniq (causal/generative)
- jonghyunlee/MolGPT_pretrained-by-ZINC15 (causal/generative)
- sagawa/ZINC-t5-v2 (seq2seq)
- UdS-LSV/smole-bart (seq2seq)
- unikei/bert-base-smiles
- jonghyunlee/ChemBERT_ChEMBL_pretrained
- ChemFM/ChemFM-3B
- fabikru/MolEncoder
"""
import os
import pandas as pd
import torch

from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    T5ForConditionalGeneration,
    T5Tokenizer,
)

# ========================
# Dataset Class
# ========================
class MolecularDataset:
    """
    Dataset loader for pre-split molecular property prediction data.

    Supports both classification and regression tasks (auto-detected).

    Expected CSV format:
    - smiles_standarized: SMILES string
    - label: Binary label (0 or 1) for classification, continuous value for regression
    """
    def __init__(self, data_dir, split='test'):
        csv_path = os.path.join(data_dir, f"{split}.csv")

        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Could not find {csv_path}")

        self.df = pd.read_csv(csv_path)
        self.split = split

        required_cols = ['smiles_standarized', 'label']
        missing_cols = [col for col in required_cols if col not in self.df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

        print(f"Loaded {split} split: {len(self.df)} samples")

        self.task_type = self._detect_task_type()
        print(f"Task type: {self.task_type}")

        if self.task_type == 'classification':
            label_counts = self.df['label'].value_counts().sort_index()
            print(f"Label distribution: {dict(label_counts)}")
        else:
            print(f"Label range: [{self.df['label'].min():.4f}, {self.df['label'].max():.4f}]")
            print(f"Label mean: {self.df['label'].mean():.4f}, std: {self.df['label'].std():.4f}")

    def _detect_task_type(self):
        unique_values = set(self.df['label'].unique())
        return 'classification' if unique_values.issubset({0, 1}) else 'regression'

    def __len__(self):
        return len(self.df)

    def get_sequences(self):
        return self.df['smiles_standarized'].tolist()

    def get_labels(self):
        return self.df['label'].tolist()

    def get_ids(self):
        return list(range(len(self.df)))


# ========================
# Model Loader Classes
# ========================
class BaseModelLoader:
    def __init__(self, model_name, device, method=None):
        self.model_name = model_name
        self.device = device
        self.method = method
        self.model_type = None

    def load(self):
        raise NotImplementedError


# Hub commit of ibm-research/MoLFormer-XL-both-10pct (code + weights + tokenizer) used for all
# reported results. Pinned because later commits (2026-07-02 "Fix deprecated code" and
# 2026-07-23 "Fix tokenizer") change the remote code, which then fails under transformers==4.48.0
# (needs transformers.masking_utils).
MOLFORMER_XL_REVISION = "7b12d946c181a37f6012b9dc3b002275de070314"


class MoLFormerLoader(BaseModelLoader):
    """Loader for MoLFormer models (masked)"""
    def load(self):
        print(f"Loading MoLFormer (masked): {self.model_name}")

        tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            revision=MOLFORMER_XL_REVISION
        )
        model = AutoModel.from_pretrained(
            self.model_name,
            deterministic_eval=True,
            trust_remote_code=True,
            revision=MOLFORMER_XL_REVISION
        )

        model.eval()
        model.to(self.device)
        self.model_type = "masked"

        return model, tokenizer, self.model_type


class ChemBERTaLoader(BaseModelLoader):
    """Loader for ChemBERTa models (masked)"""
    def load(self):
        print(f"Loading ChemBERTa (masked): {self.model_name}")

        tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
        model = AutoModel.from_pretrained(self.model_name, trust_remote_code=True)

        model.eval()
        model.to(self.device)
        self.model_type = "masked"

        return model, tokenizer, self.model_type

class BertBaseSmilesLoader(BaseModelLoader):
    """Loader for unikei/bert-base-smiles (masked BERT pretrained on SMILES)"""
    def load(self):
        print(f"Loading bert-base-smiles (masked): {self.model_name}")

        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModel.from_pretrained(self.model_name)

        model.eval()
        model.to(self.device)
        self.model_type = "masked"

        return model, tokenizer, self.model_type

class ChemBERTChEMBLLoader(BaseModelLoader):
    """Loader for jonghyunlee/ChemBERT_ChEMBL_pretrained (masked BERT on ChEMBL).

    Config note: type_vocab_size=1 (only segment index 0 is valid).
    The script's token_type_ids pop in extract_embedding handles this safely —
    the model defaults to all-zero token_type_ids internally, which is the only
    valid index given type_vocab_size=1.

    Embedding dim is 256 (not 768), smaller than standard BERT.
    """
    def load(self):
        print(f"Loading ChemBERT-ChEMBL (masked): {self.model_name}")

        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        tokenizer.model_max_length = 128
        model = AutoModel.from_pretrained(self.model_name)

        model.eval()
        model.to(self.device)
        self.model_type = "masked"

        return model, tokenizer, self.model_type

class ChemFMLoader(BaseModelLoader):
    """Loader for ChemFM/ChemFM-3B (causal decoder-only, LlamaModel backbone).

    Critical notes:
    - Must use AutoModel (not AutoModelForCausalLM). AutoModel loads the bare
      LlamaModel backbone with no LM head, which is what we want for embeddings.
      AutoModelForCausalLM would add a large vocab-projection head that wastes
      memory and is irrelevant for embedding extraction.
    - Loaded in float32 (torch_dtype=torch.float32): the 3B-parameter backbone
      needs ~12GB VRAM. Embeddings cached to disk are float32 tensors, like
      every other source.
    - No trust_remote_code needed: standard Llama architecture registered
      natively in HuggingFace Transformers.
    - model_type 'causal' routes extract_embedding to the mean pooling path
      (LlamaModel has no pooler_output), consistent with MolGPT and GP-MoLFormer.
    - License: CC BY-NC 4.0 — non-commercial use only.
    """
    def load(self):
        print(f"Loading ChemFM-3B (causal, LlamaModel backbone): {self.model_name}")
        print("Note: Loading in float32 — requires ~12GB VRAM. CC BY-NC 4.0 license.")

        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModel.from_pretrained(
            self.model_name,
            torch_dtype=torch.float32,
        )

        model.eval()
        model.to(self.device)
        self.model_type = "causal"

        return model, tokenizer, self.model_type

class MolEncoderLoader(BaseModelLoader):
    """Loader for fabikru/MolEncoder (masked encoder-only, MLM on SMILES).

    Paper: 'MolEncoder: Towards Optimal Masked Language Modeling for Molecules'
    (Digital Discovery, 2025).

    token_type_ids: behaviour depends on the underlying architecture resolved
    at load time (BERT vs RoBERTa). If BERT-based, the tokenizer produces them
    and the script's extract_embedding pop handles them safely. If RoBERTa-based,
    the tokenizer doesn't produce them at all, so the pop is a no-op. Either
    way, no intervention required.

    Output: ModernBERT exposes no pooler_output, so extract_embedding falls
    through to the attention-masked mean of the last hidden state.
    """
    def load(self):
        print(f"Loading MolEncoder (masked): {self.model_name}")

        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModel.from_pretrained(self.model_name)

        model.eval()
        model.to(self.device)
        self.model_type = "masked"

        return model, tokenizer, self.model_type

class GPMoLFormerLoader(BaseModelLoader):
    """Loader for GP-MoLFormer (causal/generative)"""
    def load(self):
        print(f"Loading GP-MoLFormer (causal): {self.model_name}")

        tokenizer_name = "ibm-research/MoLFormer-XL-both-10pct"
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
        print(f"Using tokenizer from: {tokenizer_name}")

        model = AutoModelForCausalLM.from_pretrained(self.model_name, trust_remote_code=True)
        model.eval()
        model.to(self.device)
        self.model_type = "causal"

        return model, tokenizer, self.model_type


class MolGPTLoader(BaseModelLoader):
    """Loader for MolGPT models (causal)"""
    def load(self):
        print(f"Loading MolGPT (causal): {self.model_name}")

        tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(self.model_name, trust_remote_code=True)

        model.eval()
        model.to(self.device)
        self.model_type = "causal"

        return model, tokenizer, self.model_type


class ZINCT5Loader(BaseModelLoader):
    """Loader for ZINC-t5 models (seq2seq)"""
    def load(self):
        print(f"Loading ZINC-t5 (seq2seq): {self.model_name}")

        try:
            tokenizer = T5Tokenizer.from_pretrained(self.model_name, trust_remote_code=True)
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)

        model = T5ForConditionalGeneration.from_pretrained(self.model_name, trust_remote_code=True)

        model.eval()
        model.to(self.device)
        self.model_type = "seq2seq"

        print("Note: Using encoder for embeddings (seq2seq model)")
        return model, tokenizer, self.model_type


class SmoleBartLoader(BaseModelLoader):
    """Loader for UdS-LSV/smole-bart (seq2seq)"""
    def load(self):
        print(f"Loading smole-bart (seq2seq): {self.model_name}")

        tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
        model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name, trust_remote_code=True)

        model.eval()
        model.to(self.device)
        self.model_type = "seq2seq"

        print("Note: Using encoder for embeddings (seq2seq model)")
        return model, tokenizer, self.model_type


# Model registry
MODEL_LOADERS = {
    "ibm-research/MoLFormer-XL-both-10pct": MoLFormerLoader,
    "DeepChem/ChemBERTa-77M-MLM": ChemBERTaLoader,
    "ibm-research/GP-MoLFormer-Uniq": GPMoLFormerLoader,
    "jonghyunlee/MolGPT_pretrained-by-ZINC15": MolGPTLoader,
    "sagawa/ZINC-t5-v2": ZINCT5Loader,
    "UdS-LSV/smole-bart": SmoleBartLoader,
    "unikei/bert-base-smiles": BertBaseSmilesLoader,
    "jonghyunlee/ChemBERT_ChEMBL_pretrained": ChemBERTChEMBLLoader,
    "ChemFM/ChemFM-3B": ChemFMLoader,
    "fabikru/MolEncoder": MolEncoderLoader,
}

# ChemBERTa-77M, ChemBERT-ChEMBL ship without trained pooler weights, so AutoModel creates a randomly initialised (unseeded) pooler at load time. 
# This does not affect the probes: the model is loaded once per dataset (extract_embeddings.py) and the same pooler is applied to every train and test molecule of that dataset,
# so the embedding space is consistent within each dataset.

def load_model_and_tokenizer(model_name, device, method=None):
    """
    Load molecular language model and tokenizer.

    Returns:
        model: Loaded model
        tokenizer: Loaded tokenizer
        model_type: Type of model ('causal' or 'seq2seq')
    """
    if model_name not in MODEL_LOADERS:
        raise ValueError(
            f"Unsupported model: {model_name}\n"
            f"Supported models: {list(MODEL_LOADERS.keys())}"
        )

    loader_class = MODEL_LOADERS[model_name]
    loader = loader_class(model_name, device, method)
    model, tokenizer, model_type = loader.load()

    print(f"Model type: {model_type}")
    print(f"Model loaded on {device}")

    return model, tokenizer, model_type


# ========================
# Embedding Extraction
# ========================
def extract_embedding(model, tokenizer, sequence, device, model_type):
    """Extract sequence embedding using mean pooling or pooler output"""
    inputs = tokenizer(sequence, return_tensors="pt", padding=False, truncation=True)
    inputs.pop('token_type_ids', None)
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    with torch.no_grad():
        if model_type == "seq2seq":
            encoder = model.get_encoder()
            outputs = encoder(
                input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True
            )
            last_hidden = outputs.hidden_states[-1]
        else:
            outputs = model(
                input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True
            )

            if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
                return outputs.pooler_output[0].cpu()

            if hasattr(outputs, 'hidden_states') and outputs.hidden_states is not None:
                last_hidden = outputs.hidden_states[-1]
            elif hasattr(outputs, 'last_hidden_state'):
                last_hidden = outputs.last_hidden_state
            elif isinstance(outputs, tuple) and len(outputs) > 0:
                last_hidden = outputs[0]
            else:
                raise ValueError(f"Cannot extract hidden states from model output: {type(outputs)}")

        if attention_mask is not None:
            mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
            sum_embeddings = torch.sum(last_hidden * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            embedding = (sum_embeddings / sum_mask)[0]
        else:
            embedding = last_hidden[0].mean(dim=0)

    return embedding.cpu()
