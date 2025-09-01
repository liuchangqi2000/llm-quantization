import os
from transformers import AutoModelForCausalLM, AutoTokenizer

# 设置缓存路径到 D 盘，避免默认使用 C 盘
os.environ["HF_HOME"] = "D:/hf_cache"
os.environ["TRANSFORMERS_CACHE"] = "D:/hf_cache/transformers"

# 设置最终保存模型的路径
model_id = "Qwen/Qwen2-7B"
local_dir = "D:/hf_models/Qwen2-7B"

# 下载模型
print("Downloading model")
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    cache_dir="D:/hf_cache/transformers",
)
model.save_pretrained(local_dir)
print("Model saved to:", local_dir)

# 下载 tokenizer
print("Downloading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    model_id,
    cache_dir="D:/hf_cache/transformers"
)
tokenizer.save_pretrained(local_dir)
print("Tokenizer saved to:", local_dir)
