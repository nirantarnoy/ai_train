from unsloth import FastLanguageModel
import torch

model_name = "Qwen/Qwen3.0-6B"
model_path = "lora_model"

print("Loading base model...")
base_model, base_tokenizer = FastLanguageModel.from_pretrained(
    model_name = model_name,
    max_seq_length = 2048,
    dtype = None,
    load_in_4bit = False, # แปลงจาก 4bit เป็นเต็ม เพื่อความแม่นยำตอนรวม
)

print("Applying LoRA adapters...")
model, tokenizer = FastLanguageModel.get_peft_model(
    base_model, base_tokenizer,
    r = 16,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"],
    lora_alpha = 16,
    lora_dropout = 0,
    use_gradient_checkpointing = False,
    random_state = 3407,
    use_rslora = False,
    loftq_config = None,
)

model.load_adapter(model_path)

print("Exporting to GGUF...")
model.save_pretrained_gguf(
    "model_gguf", 
    tokenizer,
    quantization_method = "q4_k_m", # หรือ "q5_k_m", "q8_0"
    convert_tokenizer = True
)

print("✅ Done! เช็คไฟล์ที่โฟลเดอร์ model_gguf ได้เลยครับ")