import gc
import bitsandbytes as bnb
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch
from stage3.mixed_tool import load_fp16, load_int8, load_int4, FindLayers, precision
from tools import evaluate,QUESTIONS

base_path = r"D:/hf_models/pythia-2.8b"
lora_dir  = r"../models/pythia28_v17"
device = "cuda" if torch.cuda.is_available() else "cpu"
tok  = AutoTokenizer.from_pretrained(base_path, use_fast=True)
if tok.pad_token is None: tok.pad_token = tok.eos_token
fp16_base = load_fp16(base_path)
int8_base = load_int8(base_path,threshold=6.0)
int4_base = load_int4(base_path)
n_layers = len(FindLayers(fp16_base))
plan = {
    "layer.00.*": "fp16",
    "layer.*.attn.*": "int4",
    "layer.*.mlp.*":  "int4",
    f"layer.{n_layers-1:02d}.*": "fp16",
}
target = precision(
    target_model=int8_base,
    src_fp16=fp16_base,
    src_int8=int8_base,
    src_int4=int4_base,
    plan=plan,
    default="int8",
    verbose=True,
)
target = PeftModel.from_pretrained(target, lora_dir).eval()
del_list = ["fp16_base","int8_base","int4_base"]
for name in del_list:
    if name in globals():
        del globals()[name]
torch.cuda.empty_cache()
gc.collect()
n8 = n4 = 0
for n,m in target.named_modules():
    if isinstance(m, getattr(bnb.nn, "Linear8bitLt", tuple())): n8 += 1
    if hasattr(bnb.nn, "Linear4bit") and isinstance(m, getattr(bnb.nn, "Linear4bit", tuple())): n4 += 1
print("[check] int8 layers:", n8, " int4 layers:", n4)
evaluate(target, tok, QUESTIONS, device=device, method="rank", verbose=True)