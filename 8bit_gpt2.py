from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import torch
import time

def get_model_param_size(model):
    total_params = 0
    total_bytes = 0
    for param in model.parameters():
        total_params += param.numel()
        total_bytes += param.numel() * param.element_size()
    print(f"Total Parameters: {total_params:,}")
    print(f"Model Size: {total_bytes / 1024**2:.2f} MB")
# set prompt
prompt = "As an expert educator, write a short paragraph explaining how artificial intelligence is transforming modern classrooms."


#FP32


# load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
model_fp32 = AutoModelForCausalLM.from_pretrained("distilgpt2")
device_fp32 = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_fp32 = model_fp32.to(device_fp32)

inputs = tokenizer(prompt, return_tensors="pt").to(device_fp32)

# clear the
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

# 开始计时
start_fp32 = time.time()
with torch.no_grad():
    outputs_fp32 = model_fp32.generate(
        **inputs,
        do_sample=True,  # 开启采样，避免死循环
        top_k=50,
        top_p=0.95,
        temperature=0.9,
        max_new_tokens=100,
        repetition_penalty=1.1,  # 可选：避免句式重复
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id
    )
end_fp32 = time.time()

# 获取结果与指标
fp32_output = tokenizer.decode(outputs_fp32[0], skip_special_tokens=True)
fp32_time = end_fp32 - start_fp32
#fp32_mem = torch.cuda.max_memory_allocated(device=device_fp32) / 1024**2 if torch.cuda.is_available() else 0
fp32_mem = get_model_param_size(model_fp32)

#4-bit Quantized


bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)

model_4bit = AutoModelForCausalLM.from_pretrained(
    "distilgpt2",
    quantization_config=bnb_config,
    device_map="auto"
)

inputs = tokenizer(prompt, return_tensors="pt").to(model_4bit.device)

if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

start_4bit = time.time()
with torch.no_grad():
    outputs_4bit = model_4bit.generate(
        **inputs,
        do_sample=True,  # 开启采样，避免死循环
        top_k=50,
        top_p=0.95,
        temperature=0.9,
        max_new_tokens=100,
        repetition_penalty=1.1,  # 可选：避免句式重复
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id
    )
end_4bit = time.time()

output_4bit = tokenizer.decode(outputs_4bit[0], skip_special_tokens=True)
time_4bit = end_4bit - start_4bit
#mem_4bit = torch.cuda.max_memory_allocated(device=model_4bit.device) / 1024**2 if torch.cuda.is_available() else 0
mem_4bit = get_model_param_size(model_4bit)
# ==============================
#print the result
print("Prompt:\n", prompt)
print("\nFP32 Output")
print(fp32_output)
print(f"Time: {fp32_time:.2f} s" )

print("\n4-bit Quantized Output")
print(output_4bit)
print(f"Time: {time_4bit:.2f} s ")