from unsloth import FastLanguageModel
import torch
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments

def main():
    print("🚀 Starting Continuous Fine-Tuning (เทรนเพิ่มเติมจากของเดิม)...")

    # 1. โหลดโมเดลตัวเดิมที่เคย Train ไว้แล้ว (จากโฟลเดอร์ lora_model)
    model_name = "lora_model" # ชี้ไปที่โฟลเดอร์ที่เราเคยเซฟไว้
    max_seq_length = 2048
    dtype = None 
    load_in_4bit = True

    print(f"Loading Previously Trained Model from: {model_name}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = model_name,
        max_seq_length = max_seq_length,
        dtype = dtype,
        load_in_4bit = load_in_4bit,
    )

    # ❌ สังเกตว่าเราตัดบล็อก `get_peft_model` ทิ้งไปเลย 
    # เพราะโมเดลที่โหลดมามี LoRA ฝังอยู่พร้อมให้เทรนต่อแล้ว

    # 2. โหลด Dataset ชุดใหม่
    # (แนะนำให้ใส่ข้อมูลเก่าผสมไปสัก 10-20% ด้วย ป้องกัน AI ลืมความรู้เก่า)
    data_file = "my_new_data.jsonl"
    try:
        print(f"Loading New Dataset from {data_file}...")
        dataset = load_dataset("json", data_files=data_file, split="train")
    except Exception as e:
        print(f"❌ Error: โหลดไฟล์ข้อมูลล้มเหลว (อาจไม่ใช่เพราะหาไฟล์ไม่เจอ แต่อาจเป็นปัญหาโค้ด/ข้อมูลด้านใน)")
        print(f"🔥 ข้อผิดพลาดที่แท้จริงคือ: {e}")
        return

    def format_prompts(examples):
        instructions = examples["instruction"]
        inputs       = examples["input"]
        outputs      = examples["output"]
        texts = []
        for instruction, input, output in zip(instructions, inputs, outputs):
            text = f"Instruction: {instruction}\nInput: {input}\nOutput: {output}"
            texts.append(text)
        return { "text" : texts }

    dataset = dataset.map(format_prompts, batched = True)

    # 3. เริ่ม Training ต่อ
    print("Initializing SFT Trainer...")
    trainer = SFTTrainer(
        model = model,
        tokenizer = tokenizer,
        train_dataset = dataset,
        dataset_text_field = "text",
        max_seq_length = max_seq_length,
        dataset_num_proc = 2,
        args = TrainingArguments(
            per_device_train_batch_size = 2,
            gradient_accumulation_steps = 4,
            warmup_steps = 5,
            max_steps = 60, # ปรับลด/เพิ่ม จำนวนรอบที่ต้องการเทรนต่อได้
            learning_rate = 2e-4,
            fp16 = not torch.cuda.is_bf16_supported(),
            bf16 = torch.cuda.is_bf16_supported(),
            logging_steps = 10,
            optim = "adamw_8bit",
            weight_decay = 0.01,
            lr_scheduler_type = "linear",
            seed = 3407,
            output_dir = "outputs_continue",
            save_strategy = "no",
        ),
    )

    print("🔥 Starting Training (Continue)...")
    trainer.train()

    # 4. บันทึกโมเดลเป็นเวอร์ชันใหม่ (จะได้ไม่ทับของเดิม)
    print("💾 Saving LoRA Model (Updated)...")
    model.save_pretrained("lora_model_v2") 
    tokenizer.save_pretrained("lora_model_v2")

    # 5. ส่งออกเป็น GGUF ก้อนใหม่
    print("📦 Exporting to GGUF format...")
    model.save_pretrained_gguf("model_gguf_v2", tokenizer, quantization_method = "q4_k_m")
    
    print("✅ เสร็จสมบูรณ์! คุณได้โฟลเดอร์ model_gguf_v2 เอาไปใช้งานใน Ollama ต่อได้เลย")

if __name__ == "__main__":
    main()
