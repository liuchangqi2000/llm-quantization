import os, re, csv, json, time, argparse
import torch
import torch.nn as nn
from peft import PeftModel

from transformers import AutoTokenizer, AutoModelForCausalLM, LogitsProcessor
QUESTIONS = [
    {
        "prompt": "What is the capital of France?",
        "choices": ["Paris", "Berlin", "Madrid", "Rome"],
        "answer": "Paris"
    },
    {
        "prompt": "Which planet is known as the Red Planet?",
        "choices": ["Earth", "Mars", "Jupiter", "Saturn"],
        "answer": "Mars"
    },
    {
        "prompt": "What is the largest mammal?",
        "choices": ["Elephant", "Blue Whale", "Giraffe", "Hippopotamus"],
        "answer": "Blue Whale"
    },
    {
        "prompt": "How many continents are there?",
        "choices": ["5", "6", "7", "8"],
        "answer": "7"
    },
    {
        "prompt": "Who wrote 'Hamlet'?",
        "choices": ["William Shakespeare", "Charles Dickens", "Mark Twain", "Leo Tolstoy"],
        "answer": "William Shakespeare"
    },
    {
        "prompt": "What is the boiling point of water in Celsius?",
        "choices": ["90", "95", "100", "105"],
        "answer": "100"
    },
    {
        "prompt": "Which gas do plants absorb from the atmosphere?",
        "choices": ["Oxygen", "Carbon Dioxide", "Nitrogen", "Hydrogen"],
        "answer": "Carbon Dioxide"
    },
    {
        "prompt": "What is the smallest prime number?",
        "choices": ["0", "1", "2", "3"],
        "answer": "2"
    },
    {
        "prompt": "Which ocean is the largest?",
        "choices": ["Atlantic", "Indian", "Pacific", "Arctic"],
        "answer": "Pacific"
    },
    {
        "prompt": "Who painted the Mona Lisa?",
        "choices": ["Leonardo da Vinci", "Pablo Picasso", "Vincent van Gogh", "Claude Monet"],
        "answer": "Leonardo da Vinci"
    },
    {
        "prompt": "What is the chemical symbol for Gold?",
        "choices": ["Au", "Ag", "Gd", "Pt"],
        "answer": "Au"
    },
    {
        "prompt": "In which country is the Great Pyramid of Giza located?",
        "choices": ["Mexico", "Egypt", "Peru", "India"],
        "answer": "Egypt"
    },
    {
        "prompt": "Which element has the atomic number 1?",
        "choices": ["Helium", "Hydrogen", "Oxygen", "Carbon"],
        "answer": "Hydrogen"
    },
    {
        "prompt": "What is the hardest natural substance?",
        "choices": ["Gold", "Iron", "Diamond", "Quartz"],
        "answer": "Diamond"
    },
    {
        "prompt": "Which planet has the most moons?",
        "choices": ["Earth", "Jupiter", "Mars", "Saturn"],
        "answer": "Saturn"
    },
    {
        "prompt": "Who discovered penicillin?",
        "choices": ["Alexander Fleming", "Marie Curie", "Louis Pasteur", "Isaac Newton"],
        "answer": "Alexander Fleming"
    },
    {
        "prompt": "What is the largest desert in the world?",
        "choices": ["Sahara", "Arctic", "Antarctica", "Gobi"],
        "answer": "Antarctica"
    },
    {
        "prompt": "Which is the fastest land animal?",
        "choices": ["Cheetah", "Lion", "Horse", "Tiger"],
        "answer": "Cheetah"
    },
    {
        "prompt": "What is the square root of 64?",
        "choices": ["6", "7", "8", "9"],
        "answer": "8"
    },
    {
        "prompt": "What is the main ingredient in guacamole?",
        "choices": ["Tomato", "Avocado", "Cucumber", "Pepper"],
        "answer": "Avocado"
    },
    {
        "prompt": "Which instrument has keys, pedals, and strings?",
        "choices": ["Guitar", "Piano", "Violin", "Harp"],
        "answer": "Piano"
    },
    {
        "prompt": "Who was the first man to walk on the Moon?",
        "choices": ["Buzz Aldrin", "Neil Armstrong", "Yuri Gagarin", "Michael Collins"],
        "answer": "Neil Armstrong"
    },
    {
        "prompt": "Which country is known as the Land of the Rising Sun?",
        "choices": ["China", "Japan", "Thailand", "South Korea"],
        "answer": "Japan"
    },
    {
        "prompt": "What is the currency of the USA?",
        "choices": ["Dollar", "Euro", "Pound", "Yen"],
        "answer": "Dollar"
    },
    {
        "prompt": "Which metal is liquid at room temperature?",
        "choices": ["Mercury", "Lead", "Aluminum", "Zinc"],
        "answer": "Mercury"
    },
    {
        "prompt": "What is the tallest mountain in the world?",
        "choices": ["K2", "Everest", "Kangchenjunga", "Lhotse"],
        "answer": "Everest"
    },
    {
        "prompt": "How many colors are there in a rainbow?",
        "choices": ["5", "6", "7", "8"],
        "answer": "7"
    },
    {
        "prompt": "Which animal is known as the King of the Jungle?",
        "choices": ["Elephant", "Lion", "Tiger", "Leopard"],
        "answer": "Lion"
    },
    {
        "prompt": "What is the largest planet in our solar system?",
        "choices": ["Earth", "Jupiter", "Saturn", "Neptune"],
        "answer": "Jupiter"
    },
    {
        "prompt": "Who invented the telephone?",
        "choices": ["Alexander Graham Bell", "Thomas Edison", "Nikola Tesla", "Guglielmo Marconi"],
        "answer": "Alexander Graham Bell"
    },
    {
        "prompt": "Which country gifted the Statue of Liberty to the USA?",
        "choices": ["France", "Spain", "Italy", "Germany"],
        "answer": "France"
    },
    {
        "prompt": "What is the main language spoken in Brazil?",
        "choices": ["Spanish", "Portuguese", "French", "English"],
        "answer": "Portuguese"
    },
    {
        "prompt": "Which vitamin is produced when the skin is exposed to sunlight?",
        "choices": ["Vitamin A", "Vitamin B", "Vitamin C", "Vitamin D"],
        "answer": "Vitamin D"
    },
    {
        "prompt": "How many degrees are in a circle?",
        "choices": ["180", "270", "360", "90"],
        "answer": "360"
    },
    {
        "prompt": "What is the longest river in the world?",
        "choices": ["Amazon", "Nile", "Yangtze", "Mississippi"],
        "answer": "Nile"
    },
    {
        "prompt": "Which is the only mammal capable of true flight?",
        "choices": ["Bat", "Flying Squirrel", "Eagle", "Ostrich"],
        "answer": "Bat"
    },
    {
        "prompt": "Which galaxy is Earth located in?",
        "choices": ["Andromeda", "Milky Way", "Whirlpool", "Sombrero"],
        "answer": "Milky Way"
    },
    {
        "prompt": "How many teeth does a normal adult human have?",
        "choices": ["28", "30", "32", "34"],
        "answer": "32"
    },
    {
        "prompt": "Which part of the plant conducts photosynthesis?",
        "choices": ["Root", "Stem", "Leaf", "Flower"],
        "answer": "Leaf"
    },
    {
        "prompt": "What is the capital of Australia?",
        "choices": ["Sydney", "Canberra", "Melbourne", "Perth"],
        "answer": "Canberra"
    },
    {
        "prompt": "Which is the smallest country in the world?",
        "choices": ["Monaco", "Vatican City", "San Marino", "Liechtenstein"],
        "answer": "Vatican City"
    },
    {
        "prompt": "What is the freezing point of water in Celsius?",
        "choices": ["0", "32", "-1", "100"],
        "answer": "0"
    },
    {
        "prompt": "Which blood type is known as the universal donor?",
        "choices": ["A", "B", "AB", "O"],
        "answer": "O"
    },
    {
        "prompt": "How many players are there in a soccer team on the field?",
        "choices": ["9", "10", "11", "12"],
        "answer": "11"
    },
    {
        "prompt": "Which organ pumps blood through the body?",
        "choices": ["Liver", "Brain", "Heart", "Lungs"],
        "answer": "Heart"
    },
    {
        "prompt": "What is the fastest bird in the world?",
        "choices": ["Eagle", "Peregrine Falcon", "Ostrich", "Albatross"],
        "answer": "Peregrine Falcon"
    },
    {
        "prompt": "Which sea creature has three hearts?",
        "choices": ["Shark", "Octopus", "Dolphin", "Whale"],
        "answer": "Octopus"
    },
    {
        "prompt": "Who developed the theory of relativity?",
        "choices": ["Isaac Newton", "Albert Einstein", "Galileo Galilei", "Stephen Hawking"],
        "answer": "Albert Einstein"
    },
    {
        "prompt": "Which country is the origin of the sushi dish?",
        "choices": ["China", "Japan", "Thailand", "Vietnam"],
        "answer": "Japan"
    },
{
        "prompt": "What is the capital of Australia?",
        "choices": ["Perth","Melbourne","Canberra","Sydney"],
        "answer": "Canberra"
    },
    {
        "prompt": "What is the capital of Italy?",
        "choices": ["Rome","Florence","Venice","Milan"],
        "answer": "Rome"
    },
    {
        "prompt": "Who was the first President of the United States?",
        "choices": ["Thomas Jefferson","George Washington","Abraham Lincoln","John Adams"],
        "answer": "George Washington"
    },
    {
        "prompt": "Who wrote 'Harry Potter'?",
        "choices": ["J.K. Rowling","Suzanne Collins","J.R.R. Tolkien","George R.R. Martin"],
        "answer": "J.K. Rowling"
    },
    {
        "prompt": "The Great Wall is located in which country?",
        "choices": ["China","India","Japan","Mongolia"],
        "answer": "China"
    },
    {
        "prompt": "How many planets are in our solar system?",
        "choices": ["9","7","8","10"],
        "answer": "8"
    },
    {
        "prompt": "The Great Wall is located in which country?",
        "choices": ["India","Mongolia","Japan","China"],
        "answer": "China"
    },
    {
        "prompt": "Who discovered America in 1492?",
        "choices": ["Christopher Columbus","Leif Erikson","Ferdinand Magellan","Marco Polo"],
        "answer": "Christopher Columbus"
    },
    {
        "prompt": "What is the capital of Egypt?",
        "choices": ["Alexandria","Luxor","Giza","Cairo"],
        "answer": "Cairo"
    },
    {
        "prompt": "Which country is known as the Land of the Rising Sun?",
        "choices": ["Vietnam","Japan","China","Thailand"],
        "answer": "Japan"
    },
    {
        "prompt": "Which planet is known as the Red Planet?",
        "choices": ["Mercury","Venus","Jupiter","Mars"],
        "answer": "Mars"
    },
    {
        "prompt": "Which movie features the quote 'I'll be back'?",
        "choices": ["Die Hard","The Terminator","Rambo","Predator"],
        "answer": "The Terminator"
    },
    {
        "prompt": "The Great Wall is located in which country?",
        "choices": ["China","Japan","Mongolia","India"],
        "answer": "China"
    },
    {
        "prompt": "Which instrument has keys, pedals, and strings?",
        "choices": ["Violin","Piano","Guitar","Flute"],
        "answer": "Piano"
    },
    {
        "prompt": "Which part of the plant conducts photosynthesis?",
        "choices": ["Leaves","Flowers","Stem","Roots"],
        "answer": "Leaves"
    },
    {
        "prompt": "In which year did World War II end?",
        "choices": ["1939","1918","1945","1965"],
        "answer": "1945"
    },
    {
        "prompt": "What is the boiling point of water at sea level?",
        "choices": ["90\u00b0C","80\u00b0C","110\u00b0C","100\u00b0C"],
        "answer": "100\u00b0C"
    },
    {
        "prompt": "Which festival is known as the Festival of Lights in India?",
        "choices": ["Diwali","Eid","Holi","Navratri"],
        "answer": "Diwali"
    },
    {
        "prompt": "Who was the first President of the United States?",
        "choices": ["Abraham Lincoln","George Washington","Thomas Jefferson","John Adams"],
        "answer": "George Washington"
    },
    {
        "prompt": "Which festival is known as the Festival of Lights in India?",
        "choices": ["Holi","Eid","Navratri","Diwali"],
        "answer": "Diwali"
    },
    {
        "prompt": "Who wrote 'Harry Potter'?",
        "choices": ["Suzanne Collins","George R.R. Martin","J.K. Rowling","J.R.R. Tolkien"],
        "answer": "J.K. Rowling"
    },
    {
        "prompt": "Who was the first President of the United States?",
        "choices": ["Thomas Jefferson","Abraham Lincoln","George Washington","John Adams"],
        "answer": "George Washington"
    },
    {
        "prompt": "Which Shakespeare play features Romeo and Juliet?",
        "choices": ["Othello","Macbeth","Hamlet","Romeo and Juliet"],
        "answer": "Romeo and Juliet"
    },
    {
        "prompt": "What is the chemical symbol for water?",
        "choices": ["H2O","CO2","O2","NaCl"],
        "answer": "H2O"
    },
    {
        "prompt": "Which movie features the quote 'I'll be back'?",
        "choices": ["The Terminator","Rambo","Predator","Die Hard"],
        "answer": "The Terminator"
    },
    {
        "prompt": "What is the chemical symbol for water?",
        "choices": ["H2O","NaCl","CO2","O2"],
        "answer": "H2O"
    },
    {
        "prompt": "In which city is the Louvre Museum located?",
        "choices": ["Paris","Rome","London","New York"],
        "answer": "Paris"
    },
    {
        "prompt": "Which empire was ruled by Genghis Khan?",
        "choices": ["Ottoman Empire","Roman Empire","Mongol Empire","Persian Empire"],
        "answer": "Mongol Empire"
    },
    {
        "prompt": "Who was known as the Maid of Orl\u00e9ans?",
        "choices": ["Queen Victoria","Cleopatra","Marie Curie","Joan of Arc"],
        "answer": "Joan of Arc"
    },
    {
        "prompt": "Which country gifted the Statue of Liberty to the USA?",
        "choices": ["Germany","Italy","France","England"],
        "answer": "France"
    },
    {
        "prompt": "How many planets are in our solar system?",
        "choices": ["10","8","7","9"],
        "answer": "8"
    },
    {
        "prompt": "What is the capital of Italy?",
        "choices": ["Milan","Florence","Rome","Venice"],
        "answer": "Rome"
    },
    {
        "prompt": "In which year did World War II end?",
        "choices": ["1918","1945","1965","1939"],
        "answer": "1945"
    },
    {
        "prompt": "Which artist painted the Mona Lisa?",
        "choices": ["Vincent van Gogh","Claude Monet","Pablo Picasso","Leonardo da Vinci"],
        "answer": "Leonardo da Vinci"
    },
    {
        "prompt": "Which planet is known as the Red Planet?",
        "choices": ["Mercury","Jupiter","Mars","Venus"],
        "answer": "Mars"
    },
    {
        "prompt": "Who wrote 'Harry Potter'?",
        "choices": ["Suzanne Collins","J.R.R. Tolkien","George R.R. Martin","J.K. Rowling"],
        "answer": "J.K. Rowling"
    },
    {
        "prompt": "In which city is the Louvre Museum located?",
        "choices": ["London","Rome","New York","Paris"],
        "answer": "Paris"
    },
    {
        "prompt": "Which part of the plant conducts photosynthesis?",
        "choices": ["Stem","Leaves","Roots","Flowers"],
        "answer": "Leaves"
    },
    {
        "prompt": "Which desert is the largest in the world?",
        "choices": ["Gobi","Sahara","Kalahari","Arctic"],
        "answer": "Sahara"
    },
    {
        "prompt": "Which instrument has keys, pedals, and strings?",
        "choices": ["Guitar","Piano","Violin","Flute"],
        "answer": "Piano"
    },
    {
        "prompt": "What is the capital of Egypt?",
        "choices": ["Cairo","Alexandria","Giza","Luxor"],
        "answer": "Cairo"
    },
    {
        "prompt": "In which city is the Louvre Museum located?",
        "choices": ["Rome","Paris","New York","London"
        ],
        "answer": "Paris"
    },
    {
        "prompt": "Which movie features the quote 'I'll be back'?",
        "choices": ["The Terminator","Predator","Rambo","Die Hard"],
        "answer": "The Terminator"
    },
{
        "prompt": "How many planets are in our solar system?",
        "choices": ["10","9","7","8"],
        "answer": "8"
    },
    {
        "prompt": "What is the capital of Australia?",
        "choices": ["Canberra","Sydney","Perth","Melbourne"],
        "answer": "Canberra"
    },
    {
        "prompt": "Which gas is essential for humans to breathe?",
        "choices": ["Oxygen","Helium","Nitrogen","Carbon Dioxide"],
        "answer": "Oxygen"
    },
    {
        "prompt": "Which country is known as the Land of the Rising Sun?",
        "choices": ["China","Vietnam","Thailand","Japan"],
        "answer": "Japan"
    },
    {
        "prompt": "What is the speed of light?",
        "choices": ["299,792 km/s","1,000 km/s","30,000 km/s", "150,000 km/s"],
        "answer": "299,792 km/s"
    },
    {
        "prompt": "Which country is known as the Land of the Rising Sun?",
        "choices": [ "China","Thailand","Japan", "Vietnam"],
        "answer": "Japan"
    },
    {
        "prompt": "How many planets are in our solar system?",
        "choices": ["8","10","9","7"],
        "answer": "8"
    },
    {
        "prompt": "Which country is famous for the tango dance?",
        "choices": ["Mexico", "Spain","Italy", "Argentina"],
        "answer": "Argentina"
    },
]
LETTER = ["A", "B", "C", "D"]

def FormatPrompt(item):
    lines = [f"Q: {item['prompt']}"]
    for i, c in enumerate(item["choices"]):
        lines.append(f"{LETTER[i]}. {c}")
    lines += ["",
              "Choose the single best answer. Answer with only one letter (A, B, C, or D).",
              "Answer:"]
    return "\n".join(lines)


class OnlyABCD(LogitsProcessor):
    def __init__(self, tok):
        self.ids = [tok(L, add_special_tokens=False)["input_ids"][0] for L in LETTER]
    def __call__(self, input_ids, scores):
        mask = torch.full_like(scores, float("-inf"))
        mask[:, self.ids] = 0.0
        return scores + mask

@torch.inference_mode()
def evaluate(model, tokenizer, questions, device="cuda",
                method="rank", max_new_tokens=1, verbose=False,
                batch_size=1, pad_to_multiple_of=8):
    # 预检
    for i, q in enumerate(questions):
        assert len(q["choices"]) == 4, f"Q{i}: choices must be 4"
        assert q["answer"] in q["choices"], f"Q{i}: answer not in choices"

    model.eval()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    correct, lat_sum, token_sum = 0, 0.0, 0
    details = []
    logits_proc = OnlyABCD(tokenizer) if method == "gen" else None
    cand_ids = [tokenizer(L, add_special_tokens=False)["input_ids"][0] for L in LETTER]

    for s in range(0, len(questions), batch_size):
        batch = questions[s:s+batch_size]
        prompts = [FormatPrompt(q) for q in batch]

        enc = tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True,
            pad_to_multiple_of=pad_to_multiple_of
        ).to(device)

        if torch.cuda.is_available(): torch.cuda.synchronize()
        t0 = time.perf_counter()

        if method == "rank":
            out = model(**enc)  # [B, T, V]
            if torch.cuda.is_available(): torch.cuda.synchronize()
            t1 = time.perf_counter()

            # 每个样本的最后有效 token 位置
            device_logits = out.logits.device
            last_pos = enc["attention_mask"].sum(dim=1) - 1
            batch_arange = torch.arange(out.logits.size(0), device=device_logits)
            logits_last = out.logits[batch_arange, last_pos]  # [B, V]
            probs = torch.softmax(logits_last[:, cand_ids], dim=-1)  # [B, 4]
            pred_idx_batch = probs.argmax(dim=-1).tolist()
            new_tokens_batch = [1] * len(batch)

        else:
            out = model.generate(
                **enc, max_new_tokens=max_new_tokens, temperature=0.0,
                top_p=1.0, do_sample=False, logits_processor=[logits_proc],
                pad_token_id=tokenizer.eos_token_id
            )
            if torch.cuda.is_available(): torch.cuda.synchronize()
            t1 = time.perf_counter()

            gen_len = out.shape[1] - enc["input_ids"].shape[1]
            pred_idx_batch, new_tokens_batch = [], [gen_len] * len(batch)
            gen_part = out[:, -gen_len:]
            gens = tokenizer.batch_decode(gen_part, skip_special_tokens=True)
            for g in gens:
                letter = (g.strip()[:1] if g else "")
                pred_idx_batch.append(LETTER.index(letter) if letter in LETTER else -1)

        # 统计
        batch_latency = t1 - t0
        lat_sum += batch_latency
        token_sum += sum(max(t, 1) for t in new_tokens_batch)

        for q, idx in zip(batch, pred_idx_batch):
            pred = q["choices"][idx] if 0 <= idx < 4 else None
            ok = (pred == q["answer"])
            correct += int(ok)
            details.append({
                "prompt": q["prompt"],
                "pred": pred, "gold": q["answer"], "correct": ok,
                "latency_s": batch_latency/len(batch),
                "new_tokens": new_tokens_batch[0] if new_tokens_batch else 1,
            })

    acc = correct / len(questions)
    avg_lat = lat_sum / len(questions)
    tps = token_sum / lat_sum if lat_sum > 0 else float("nan")
    peak = torch.cuda.max_memory_allocated()/1024**3 if torch.cuda.is_available() else None

    print(f"\nAccuracy: {correct}/{len(questions)} = {acc:.3f}")
    print(f"Avg latency / question: {avg_lat:.4f} s")
    print(f"Throughput (new tokens / s): {tps:.2f}")
    if peak is not None:
        print(f"Peak CUDA memory: {peak:.2f} GiB")

    return {"accuracy": acc, "avg_latency_s": avg_lat, "tps": tps,
            "peak_gib": peak, "details": details}

def LogResult(csv_path, row: dict):
    head = ["run_id","model","mode","quantizer","method","num_q",
            "accuracy","avg_latency_s","tps","peak_gib","notes"]
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    exists = os.path.isfile(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=head)
        if not exists: w.writeheader()
        w.writerow({k: row.get(k) for k in head})
try:
    from hqq.core.quantize import HQQLinear, hqq_base_quant_config
except Exception as e:
    raise ImportError(
        "未找到 HQQLinear（HQQ 0.2.7）"
    ) from e

import bitsandbytes as bnb

def NamedLinears(model):
    for n, m in model.named_modules():
        if isinstance(m, nn.Linear):
            yield n, m

def name_hit(patterns, name: str) -> bool:
    return any(p.search(name) for p in patterns)

def replace_bnb(module: nn.Linear, mode: str = "4bit",
                            quant_type: str = "nf4",
                            compute_dtype: torch.dtype = torch.float16):
    in_f, out_f = module.in_features, module.out_features
    has_bias = module.bias is not None

    if mode == "4bit":
        new_linear = bnb.nn.Linear4bit(
            input_features=in_f, output_features=out_f, bias=has_bias,
            quant_type=quant_type, compute_dtype=compute_dtype
        )
    elif mode == "8bit":
        new_linear = bnb.nn.Linear8bitLt(
            input_features=in_f, output_features=out_f, bias=has_bias,
            has_fp16_weights=False, threshold=6.0
        )
    else:
        raise ValueError("mode must be '4bit' or '8bit'")

    with torch.no_grad():
        # 拷贝权重/偏置到新层（保留 bnb 的 Param 类型）
        new_linear.weight.data.copy_(module.weight.data)
        if has_bias and hasattr(new_linear, "bias") and new_linear.bias is not None:
            new_linear.bias.data.copy_(module.bias.data)
    return new_linear

def replace_hqq(module: nn.Linear,
                            n_bits=4,
                            group_size=128,
                            sym=True,
                            channel_wise=True,
                            device=None):
    # 权重必须是 float32 Tensor
    W = module.weight.detach().to(torch.float32).contiguous()
    # 偏置要是 nn.Parameter 或 None
    b = nn.Parameter(module.bias.detach().to(torch.float32).contiguous()) if module.bias is not None else None

    quant_zero = (not sym)
    axis = 1 if channel_wise else None

    cfg = hqq_base_quant_config(
        nbits=n_bits,
        group_size=group_size,
        quant_zero=quant_zero,
        quant_scale=False,
        view_as_float=False,
        axis=axis if axis is not None else 1
    )

    hqq_linear = HQQLinear.from_weights(W, b, cfg)

    if device is not None:
        hqq_linear = hqq_linear.to(device)

    return hqq_linear



def mixed(model, plan, device="cuda"):
    order = ["hqq4", "hqq8", "bnb4", "bnb8", "skip"]
    compiled = {k: [re.compile(p) for p in (plan.get(k) or [])] for k in order}
    replace_cnt = {k: 0 for k in order}
    total = 0

    for name, mod in NamedLinears(model):
        total += 1
        tag = None
        for k in order:
            if name_hit(compiled[k], name):
                tag = k
                break
        if tag is None or tag == "skip":
            continue

        parent_name = name.rsplit(".", 1)[0]
        leaf = name.split(".")[-1]
        parent = model.get_submodule(parent_name)
        assert hasattr(parent, leaf)

        if tag == "hqq4":
            new_mod = replace_hqq(mod, n_bits=4, group_size=128, device=device)
        elif tag == "hqq8":
            new_mod = replace_hqq(mod, n_bits=8, group_size=128, device=device)
        elif tag == "bnb4":
            new_mod = replace_hqq(mod, mode="4bit", quant_type="nf4", compute_dtype=torch.float16)
        elif tag == "bnb8":
            new_mod = replace_hqq(mod, mode="8bit")
        else:
            continue

        setattr(parent, leaf, new_mod)
        replace_cnt[tag] += 1

    print(f"[MixedQuant] Visited Linear layers: {total}")
    for k in order:
        if replace_cnt[k]:
            print(f"[MixedQuant]  {k}: {replace_cnt[k]} replaced")
    return model
def attach_and_merge_lora(model, lora_path, try_tie_weights=True):
    print(f"[LoRA] attach from: {lora_path}")
    model = PeftModel.from_pretrained(model, lora_path, is_trainable=False)
    print("[LoRA] merging and unloading…")
    model = model.merge_and_unload()
    if try_tie_weights and hasattr(model, "tie_weights"):
        try:
            model.tie_weights()
        except Exception:
            pass
    return model

def LoadQuestions():
    g = globals()
    if "QUESTION" in g:
        return g["QUESTION"]
    if "QUESTIONS" in g:
        return g["QUESTIONS"]
    raise ValueError("未在本文件中找到QUESTION")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="EleutherAI/pythia-2.8b")
    parser.add_argument("--device", default="cuda", help="cuda / cpu")
    parser.add_argument("--mode", default="rank", choices=["rank","gen"])
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--pad_mult", type=int, default=8)
    parser.add_argument("--run_id", default="stage4-mixed")
    parser.add_argument("--out_csv", default="runs/stage4_mixed.csv")
    parser.add_argument("--notes", default="")
    parser.add_argument("--lora_path", type=str, default="../models/pythia28_v17")
    parser.add_argument("--no_merge_lora", action="store_true",
                        help="仅挂载不合并")
    parser.add_argument("--qplan", default="auto", help="auto 或 plan.json 路径")
    args = parser.parse_args()

    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"

    print("[Load] tokenizer/model (fp16 base)…")
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        device_map="auto"  # 让 accelerate 自动分配，避免显存爆掉
    )

    # LoRA
    if args.lora_path:
        if args.no_merge_lora:
            print("[LoRA] 挂载但不合并。⚠ 后续请勿再混合量化，否则可能不兼容。")
            model = PeftModel.from_pretrained(model, args.lora_path, is_trainable=False)
        else:
            model = attach_and_merge_lora(model, args.lora_path)

    # 混合量化计划
    if args.qplan == "auto":
        plan = {
            "bnb8": ["gpt_neox\\.layers\\.[0-7]\\.", "gpt_neox\\.layers\\.(?:8|9|1[0-9]|2[0-3])\\.attention\\."],
            "hqq4": ["gpt_neox\\.layers\\.(?:8|9|1[0-9]|2[0-3])\\.mlp\\.", "gpt_neox\\.layers\\.(?:2[4-9]|3[0-1])\\."],
            "skip": ["embed_in", "embed_out", "lm_head"]
        }
    else:
        with open(args.qplan, "r", encoding="utf-8") as f:
            plan = json.load(f)

    if not args.no_merge_lora:
        print("[Quant] applying mixed plan (HQQ + bnb)…")
        model = mixed(model, plan, device=device)

    model.to(device)
    model.eval()

    # 题库：直接从同文件中的 QUESTION/QUESTIONS 读取
    questions = LoadQuestions()
    print(f"[Eval] #questions = {len(questions)}")

    metrics = evaluate(
        model=model, tokenizer=tok, questions=questions,
        device=device, method=args.mode, batch_size=args.batch_size,
        pad_to_multiple_of=args.pad_mult, verbose=False
    )

    row = {
        "run_id": args.run_id,
        "model": args.model,
        "mode": args.mode,
        "quantizer": "mixed" if not args.no_merge_lora else "fp16+lora-mounted",
        "method": "plan: HQQ+BNB" if not args.no_merge_lora else "no-quant",
        "num_q": len(questions),
        "accuracy": metrics["accuracy"],
        "avg_latency_s": metrics["avg_latency_s"],
        "tps": metrics["tps"],
        "peak_gib": metrics["peak_gib"],
        "notes": args.notes
    }
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    LogResult(args.out_csv, row)
    print("\n[Result]", json.dumps(row, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
