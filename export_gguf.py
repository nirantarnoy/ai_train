from unsloth import FastLanguageModel
import torch

model_path = "lora_model"

print(f"Loading LoRA model from {model_path}...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = model_path, # โหลดจากโฟลเดอร์ lora_model โดยตรง
    max_seq_length = 2048,
    dtype = None,
    load_in_4bit = False, # แปลงจาก 4bit เป็นเต็ม เพื่อความแม่นยำตอนรวมร่าง
)

print("Exporting to GGUF...")
model.save_pretrained_gguf(
    "model_gguf", 
    tokenizer,
    quantization_method = "q4_k_m", # หรือ "q5_k_m", "q8_0"
)

print("✅ Done! เช็คไฟล์ที่โฟลเดอร์ model_gguf ได้เลยครับ")