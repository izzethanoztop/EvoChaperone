"""Zero-shot ESM-2 conditional epistasis.

Double difference (mission Eq. 1):

  ddlogP = [logP(m_i | c_j) - logP(w_i | c_j)] - [logP(m_i | w_j) - logP(w_i | w_j)]

computed with masked marginal scoring: position i is masked, position j carries
either the human or the compensatory residue, and the rest of the sequence is the
human wild type.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from ..config import ESM2_MODEL_PATH

DEFAULT_MODEL = ESM2_MODEL_PATH
AA = "ACDEFGHIKLMNPQRSTVWY"


@dataclass
class PairScore:
    ddlogp: float
    logp_mut_given_comp: float
    logp_wt_given_comp: float
    logp_mut_given_wt: float
    logp_wt_given_wt: float


class ESM2Scorer:
    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForMaskedLM.from_pretrained(
            model_name, torch_dtype=dtype).to(self.device).eval()
        self.mask_id = self.tokenizer.mask_token_id
        self.aa_ids = {a: self.tokenizer.convert_tokens_to_ids(a) for a in AA}
        self.model_name = model_name

    @torch.no_grad()
    def masked_logprobs(self, seqs: list[str], positions: list[int],
                        batch_size: int = 32) -> np.ndarray:
        """Return (n, 20) log-probabilities over AA at each masked position."""
        if not seqs:
            return np.zeros((0, 20))
        unique_keys: dict[tuple[str, int], int] = {}
        u_seqs: list[str] = []
        u_pos: list[int] = []
        remap: list[int] = []
        for s, p in zip(seqs, positions):
            key = (s, int(p))
            idx = unique_keys.get(key)
            if idx is None:
                idx = len(u_seqs)
                unique_keys[key] = idx
                u_seqs.append(s)
                u_pos.append(int(p))
            remap.append(idx)

        out = []
        aa_tok = [self.aa_ids[a] for a in AA]
        for start in range(0, len(u_seqs), batch_size):
            chunk = u_seqs[start:start + batch_size]
            pos = u_pos[start:start + batch_size]
            enc = self.tokenizer(chunk, return_tensors="pt", padding=True,
                                 truncation=False)
            ids = enc["input_ids"].to(self.device)
            attn = enc["attention_mask"].to(self.device)
            for b, p in enumerate(pos):
                if p < 1 or p >= ids.shape[1] - 1:
                    raise ValueError(f"position {p} outside token range {ids.shape[1]}")
                ids[b, p] = self.mask_id
            logits = self.model(input_ids=ids, attention_mask=attn).logits
            logp = torch.log_softmax(logits.float(), dim=-1)
            for b, p in enumerate(pos):
                out.append(logp[b, p, aa_tok].cpu().numpy())
        unique_arr = np.vstack(out)
        return unique_arr[remap]

    def score_single_mutations(self, seq: str,
                               muts: list[tuple[int, str, str]]) -> np.ndarray:
        """Single-site ESM-2 ddlogP per mutation: logP(mut)-logP(wt).

        ``muts`` are (position, wt, mut) with 1-based positions. The rest of the
        sequence is the human wild type.
        """
        if not muts:
            return np.zeros(0)
        lp = self.masked_logprobs([seq] * len(muts), [int(m[0]) for m in muts])
        idx = {a: k for k, a in enumerate(AA)}
        return np.array([lp[n, idx[m[2]]] - lp[n, idx[m[1]]]
                         for n, m in enumerate(muts)])

    def score_pairs(self, seq: str,
                    pairs: list[tuple[int, str, str, int, str]]) -> list[PairScore]:
        """pairs: (i, wt_i, mut_i, j, comp_j) with 1-based positions."""
        seqs, positions, meta = [], [], []
        for i, wt_i, mut_i, j, comp_j in pairs:
            if j < 1 or j > len(seq):
                raise ValueError(f"neighbor {j} outside sequence")
            base = list(seq)
            comp_seq = base.copy()
            comp_seq[j - 1] = comp_j
            seqs.append("".join(base)); positions.append(i); meta.append("wt_bg")
            seqs.append("".join(comp_seq)); positions.append(i); meta.append("comp_bg")
        lp = self.masked_logprobs(seqs, positions)
        idx = {a: k for k, a in enumerate(AA)}
        out = []
        for n, (i, wt_i, mut_i, j, comp_j) in enumerate(pairs):
            l_wt_bg = lp[2 * n]
            l_comp_bg = lp[2 * n + 1]
            dm = float(l_comp_bg[idx[mut_i]] - l_wt_bg[idx[mut_i]])
            dw = float(l_comp_bg[idx[wt_i]] - l_wt_bg[idx[wt_i]])
            out.append(PairScore(
                ddlogp=dm - dw,
                logp_mut_given_comp=float(l_comp_bg[idx[mut_i]]),
                logp_wt_given_comp=float(l_comp_bg[idx[wt_i]]),
                logp_mut_given_wt=float(l_wt_bg[idx[mut_i]]),
                logp_wt_given_wt=float(l_wt_bg[idx[wt_i]]),
            ))
        return out
