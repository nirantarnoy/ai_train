from unsloth import FastLanguageModel
import torch
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments

def main():
    print("🚀 Starting Fine-Tuning Process...")

    # 1. โหลดโมเดล (ใช้แบบ 4-bit เพื่อประหยัด RAM)
    # สามารถเปลี่ยนเป็น "unsloth/Qwen1.5-7B" หรือเวอร์ชั่นที่ตรงกับ Qwen3.5:9B ของคุณ
    model_name = "unsloth/Qwen1.5-7B" 
    max_seq_length = 2048
    dtype = None 
    load_in_4bit = True

    print(f"Loading Model: {model_name}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = model_name,
        max_seq_length = max_seq_length,
        dtype = dtype,
        load_in_4bit = load_in_4bit,
    )

    # 2. ตั้งค่า LoRA (อัปเดตน้ำหนักเพียงบางส่วนเพื่อความรวดเร็ว)
    print("Applying LoRA parameters...")
    model = FastLanguageModel.get_peft_model(
        model,
        r = 16, # ความละเอียด (16 กำลังดี)
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                          "gate_proj", "up_proj", "down_proj",],
        lora_alpha = 16,
        lora_dropout = 0,
        bias = "none",
        use_gradient_checkpointing = "unsloth",
        random_state = 3407,
        use_rslora = False,
        loftq_config = None,
    )

    # 3. โหลดและเตรียม Dataset
    # หมายเหตุ: คุณต้องสร้างไฟล์ my_data.jsonl ให้เรียบร้อยก่อน
    try:
        print("Loading Dataset...")
        dataset = load_dataset("json", data_files="my_data.jsonl", split="train")
    except Exception as e:
        print("❌ Error: ไม่พบไฟล์ my_data.jsonl กรุณาสร้างข้อมูลตามตัวอย่างในคู่มือ")
        return

    def format_prompts(examples):
        instructions = examples["instruction"]
        inputs       = examples["input"]
        outputs      = examples["output"]
        texts = []
        for instruction, input, output in zip(instructions, inputs, outputs):
            # Format Prompt สำหรับเทรน
            text = f"Instruction: {instruction}\nInput: {input}\nOutput: {output}"
            texts.append(text)
        return { "text" : texts }

    dataset = dataset.map(format_prompts, batched = True)

    # 4. ตั้งค่า Training Arguments และเริ่ม Training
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
            max_steps = 60, # สามารถเปลี่ยนเป็น num_train_epochs = 3 แทนได้
            learning_rate = 2e-4,
            fp16 = not torch.cuda.is_bf16_supported(),
            bf16 = torch.cuda.is_bf16_supported(),
            logging_steps = 10,
            optim = "adamw_8bit",
            weight_decay = 0.01,
            lr_scheduler_type = "linear",
            seed = 3407,
            output_dir = "outputs",
        ),
    )

    print("🔥 Starting Training...")
    trainer.train()

    # 5. บันทึกโมเดล (เซฟเป็น LoRA adapters)
    print("💾 Saving LoRA Model...")
    model.save_pretrained("lora_model") 
    tokenizer.save_pretrained("lora_model")

    # 6. ส่งออกเป็น GGUF เพื่อนำไปใช้กับ Ollama
    print("📦 Exporting to GGUF format...")
    # q4_k_m คือการบีบอัดระดับกลางที่รันบน Ollama ได้ดี
    model.save_pretrained_gguf("model_gguf", tokenizer, quantization_method = "q4_k_m")
    
    print("✅ เสร็จสมบูรณ์! ตอนนี้คุณสามารถนำโฟลเดอร์ model_gguf ไปใช้งานบน Ollama ได้เลย")

if __name__ == "__main__":
    main()
