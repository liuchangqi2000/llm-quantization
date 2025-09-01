import os, json, random, argparse
import torch
from datasets import Dataset
from transformers import (AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig,
                          DataCollatorForLanguageModeling, TrainingArguments, Trainer)
from peft import LoraConfig, get_peft_model, PeftModel

LETTER = ["A","B","C","D"]

def ReadQuestion(path):
    #Read the training set from the file, supporting both JSON and JSONL formats.
    #从文件中读取训练用的题目，支持json和jsonl两种格式
    if path.endswith(".jsonl"):  # read jsonl
        with open(path, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def validate(items):
    #Verify whether the input training set format meets the requirements. This project currently only supports four-choice Q&A format.
    #判断输入的题目的格式是否符合要求，目前仅支持4选1的问答题目，而且必须含有prompt，choices，answer这三个标签
    for i, q in enumerate(items):
        assert "prompt" in q and "choices" in q and "answer" in q, f"Q{i}: missing fields"
        assert len(q["choices"]) == 4, f"Q{i}: choices != 4"
        assert q["answer"] in q["choices"], f"Q{i}: answer not in choices"

def Traintext(q):
    #Convert the questions in the training set into text that can be used for training.
    #将读取的问题转化为可以用来训练的纯文本
    index = q["choices"].index(q["answer"])
    lines = [f"Q: {q['prompt']}"]
    for i, c in enumerate(q["choices"]):
        lines.append(f"{LETTER[i]}. {c}")
    lines += [
        "",
        "Choose the single best answer. Answer with only one letter (A, B, C, or D).",
        "Answer: " + LETTER[index],
    ]
    return "\n".join(lines)

def BuildDataset(train_path, val_ratio=0.1, seed=42):
    #Construct the training set
    #构建真正的训练集
    items = ReadQuestion(train_path)
    validate(items)
    random.Random(seed).shuffle(items)
    #Fix the random seed and shuffle the dataset
    #固定随机种子，打乱题目顺序
    n_val = max(1, int(len(items) * val_ratio))
    tr, va = items[n_val:], items[:n_val]
    #Split the training set and the validation set
    #切分训练集和验证集
    return (
        Dataset.from_dict({"text": [Traintext(x) for x in tr]}),
        Dataset.from_dict({"text": [Traintext(x) for x in va]}),
    )

def PickTargets(model):
    mt = getattr(model.config, "model_type", "")
    if mt in ("gpt_neox", "neox"):   # Pythia
        return ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"]
    if mt == "llama":                 # LLaMA/Mistral family
        return ["q_proj", "k_proj", "v_proj", "o_proj"]
    if mt == "gpt2":
        return ["c_attn", "c_proj", "c_fc"]
    if mt == "opt":
        return ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]
    return ["query_key_value", "dense"]  # fallback

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", required=True)
    ap.add_argument("--train_file", required=True)
    ap.add_argument("--out_dir", default="./mc_lora_out")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    # continue training / initialize from existing LoRA
    ap.add_argument("--resume_from", default=None,
                    help="从某个 checkpoint 继续训练（会恢复优化器/全状态）")
    ap.add_argument("--lora_init", default=None,
                    help="以已有 LoRA 权重作为初始化（不恢复优化器状态）")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # data(数据)
    ds_tr, ds_va = BuildDataset(args.train_file, val_ratio=0.1, seed=args.seed)
    tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    def Tokfn(b):
        return tok(b["text"], truncation=True, max_length=args.max_len)
    ds_tr = ds_tr.map(Tokfn, batched=True, remove_columns=["text"])
    ds_va = ds_va.map(Tokfn, batched=True, remove_columns=["text"])
    collator = DataCollatorForLanguageModeling(tokenizer=tok, mlm=False)

    #4-bit
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb,
        device_map="auto",
    )

    if args.lora_init:
        print(f"[Init] Loading LoRA init from {args.lora_init}")
        model = PeftModel.from_pretrained(base, args.lora_init, is_trainable=True)
        model.train()
    else:
        targets = PickTargets(base)
        lora_cfg = LoraConfig(
            r=32, lora_alpha=32, lora_dropout=0.05,
            target_modules=targets, task_type="CAUSAL_LM"
        )
        model = get_peft_model(base, lora_cfg)

    args_t = TrainingArguments(
        output_dir=args.out_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        fp16=True,
        logging_steps=10,
        save_steps=200,
        save_total_limit=3,
        report_to="none",
        seed=args.seed,
    )

    trainer = Trainer(
        model=model, args=args_t,
        train_dataset=ds_tr, eval_dataset=ds_va,
        data_collator=collator
    )

    # train(训练)
    if args.resume_from:
        print(f"[Resume] from {args.resume_from}")
        trainer.train(resume_from_checkpoint=args.resume_from)
    else:
        trainer.train()

    #save lora（保存训练好的lora）
    trainer.model.save_pretrained(args.out_dir)
    tok.save_pretrained(args.out_dir)
    print(f"[Done] LoRA saved to {args.out_dir}")

if __name__ == "__main__":
    main()
