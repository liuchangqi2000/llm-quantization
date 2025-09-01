import torch
from torch import nn
from transformers import AutoModelForCausalLM, BitsAndBytesConfig


def FindLayers(model):
    for path in [
        "gpt_neox.layers",
        "model.gpt_neox.layers",
        "base_model.gpt_neox.layers",
        "base_model.model.gpt_neox.layers",
    ]:
        cur = model
        ok = True
        try:
            for p in path.split("."):
                cur = getattr(cur, p)
        except AttributeError:
            ok = False
        if ok and isinstance(cur, nn.ModuleList) and len(cur) > 0:
            return cur
    raise RuntimeError("Cannot find gpt_neox.layers (Pythia/NeoX).")


NAME_MAP = {
    "attn.qkv":  ("attention", "query_key_value"),
    "attn.out":  ("attention", "dense"),
    "mlp.up":    ("mlp", "dense_h_to_4h"),
    "mlp.down":  ("mlp", "dense_4h_to_h"),
}


def precision(
    target_model: nn.Module,
    src_fp16: nn.Module | None,
    src_int8: nn.Module | None,
    src_int4: nn.Module | None,
    plan: dict,
    default: str = "fp16",
    verbose: bool = True,
):
    import fnmatch
    tgt_layers = FindLayers(target_model)
    n = len(tgt_layers)
    # 源模型也取到 layers
    ref_layers = FindLayers(src_fp16) if src_fp16 else None
    q8_layers  = FindLayers(src_int8) if src_int8 else None
    q4_layers  = FindLayers(src_int4) if src_int4 else None

    def pick(key: str) -> str:
        mode = default
        for patt, m in plan.items():          # 后命中覆盖前命中
            if fnmatch.fnmatch(key, patt):
                mode = m
        return mode

    replaced = 0
    for i in range(n):
        for kind, (parent_name, attr) in NAME_MAP.items():
            key = f"layer.{i:02d}.{kind}"
            mode = pick(key)
            # 决定来源层
            if mode == "fp16":
                src_layer_list = ref_layers
            elif mode == "int8":
                src_layer_list = q8_layers
            elif mode == "int4":
                src_layer_list = q4_layers
            else:
                raise ValueError(f"unknown mode: {mode}")

            # 取到目标与来源的子模块
            tgt_parent = getattr(tgt_layers[i], parent_name)
            src_parent = getattr(src_layer_list[i], parent_name)
            if not hasattr(src_parent, attr):  # 有些权重包命名不同，可在此兼容
                continue

            setattr(tgt_parent, attr, getattr(src_parent, attr))
            replaced += 1

    # 统一设备
    device = next(target_model.parameters()).device
    if verbose:
        print(f"[splice] replaced {replaced} linear modules according to plan.")
    return target_model


def load_fp16(base_path, device_map="cuda"):
    return AutoModelForCausalLM.from_pretrained(base_path, torch_dtype=torch.float16, device_map=device_map).eval()

def load_int8(base_path, device_map="cuda", threshold=6.0):
    bnb8 = BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=threshold)
    return AutoModelForCausalLM.from_pretrained(base_path, quantization_config=bnb8, device_map=device_map).eval()

def load_int4(base_path, device_map="cuda"):
    bnb4 = BitsAndBytesConfig(load_in_4bit=True,
                              bnb_4bit_quant_type="nf4",
                              bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=torch.float16)
    return AutoModelForCausalLM.from_pretrained(base_path, quantization_config=bnb4, device_map=device_map).eval()
