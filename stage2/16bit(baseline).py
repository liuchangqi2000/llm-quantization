import os, torch
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM
from tools import QUESTIONS
from tools import evaluate

lora_dir = r"../models/pythia28_v17"#lora path
print("Exists?", os.path.isdir(lora_dir), os.listdir(lora_dir))
base_path = r"D:\hf_models\pythia-2.8b"#base model path
device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(base_path, use_fast=True)
if tok.pad_token is None: tok.pad_token = tok.eos_token
base = AutoModelForCausalLM.from_pretrained(base_path, torch_dtype=torch.float16, device_map="auto")
ft = PeftModel.from_pretrained(base, lora_dir).eval()
evaluate(ft, tok, QUESTIONS, device=device, method="rank", verbose=True,batch_size=1)