"""Your own tests for the mutant hunt. Run with: python -m pytest student/my_tests -q

The public tests in tests/ expose only some of the mutants. Write tests here that would fail
on each remaining mutant and pass on correct code, then fix the code."""
import os
import sys

import pytest
import torch  # noqa: F401

from cpen455kv.part2_bench import vanilla_generate_greedy
from student.kv_cache import KVCache, forward_with_cache, generate_window, generate_with_cache, new_cache
from nanogpt.model import GPT, GPTConfig  # noqa: E402
from cpen455kv.cache import BudgetedKVCache, forward_cached
from cpen455kv.data import collate
from student.policy import H2O, POLICIES, StreamingLLM, topk_keep

def full_logits(model, idx):
    """Logits at every position from one plain nanoGPT forward."""
    logits, _ = model(idx, targets=torch.zeros_like(idx))
    return logits

@pytest.fixture(scope="session")
def tiny_model():
    """A 2-layer random GPT with GPT-2's vocabulary and context, fp32 on CPU."""
    torch.manual_seed(0)
    m = GPT(GPTConfig(n_layer=2, n_head=4, n_embd=64, vocab_size=50257, block_size=1024, bias=True, dropout=0.0))
    return m.eval()

def test_n_v_pos(tiny_model):
    torch.manual_seed(4)
    idx = torch.randint(0, 50257, (2, 20))
    assert torch.equal(generate_window(tiny_model, idx, 12, window=15), generate_with_cache(tiny_model, idx, 12))
    

def test_temp(tiny_model):
    temp = 0.5

    torch.manual_seed(3)
    idx = torch.randint(0, 50257, (4, 32))
    ref = tiny_model.generate(idx, 24,temp)

    torch.manual_seed(3)
    idx = torch.randint(0, 50257, (4, 32))
    out = generate_with_cache(tiny_model, idx, 24,False,temp)

    assert torch.equal(out, ref)


def test_topk(tiny_model):
    topk = 2
    temp = 1.0 

    torch.manual_seed(3)
    idx = torch.randint(0, 50257, (4, 32))
    ref = tiny_model.generate(idx, 24,1.0,topk)

    torch.manual_seed(3)
    idx = torch.randint(0, 50257, (4, 32))
    out = generate_with_cache(tiny_model, idx, 24,False,temp,topk)

    assert torch.equal(out, ref)

def test_padding_doesnt_win():
    pos = torch.tensor([[[-1, 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, 2]]])
    idx = topk_keep(torch.tensor([[[0,1,1,0,0,0,0,0,0,0,0,1]]]), pos, budget=6, sink=2, recent=4)
    s = set(idx[0, 0].tolist())
    print(s)
    assert 1 in s and 2 in s and 11 in s 

