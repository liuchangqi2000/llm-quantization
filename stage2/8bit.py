from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import torch
from tools import evaluate, QUESTIONS
torch.cuda.empty_cache()
base = r"D:/hf_models/pythia-2.8b"
lora = r"../models/pythia28_v17"
device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(base, use_fast=True)
if tok.pad_token is None: tok.pad_token = tok.eos_token
bnb8 = BitsAndBytesConfig(
    load_in_8bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)
model_8bit = AutoModelForCausalLM.from_pretrained(base, quantization_config=bnb8, device_map="auto")
ft8 = PeftModel.from_pretrained(model_8bit, lora).eval()
evaluate(ft8, tok, QUESTIONS, device=device, method="rank", verbose=True,batch_size=1)