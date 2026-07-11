# คู่มือเริ่มต้น Fine-Tuning AI Model เบื้องต้นด้วย Python (สำหรับ Ollama)

ยินดีต้อนรับสู่โลกของการสร้าง AI ที่ตอบโจทย์องค์กรของคุณ! คู่มือนี้จะสอนพื้นฐานการนำโมเดลภาษาขนาดใหญ่ (LLM) เช่น **Qwen3.5:9B** มา "สอนเพิ่มเติม" หรือที่เรียกว่า **Fine-Tuning** ด้วย Python จากนั้นนำกลับไปใช้งานบน **Ollama** ที่คุณมีอยู่

---

## 📌 1. Fine-Tuning คืออะไร? ทำไมต้องทำ?
การ Fine-Tune คือการนำ AI ที่เก่งระดับนึงแล้ว (Pre-trained model) มาป้อนข้อมูลเฉพาะทางของเราเข้าไป เพื่อให้มันตอบคำถามหรือทำงานในบริบทขององค์กรเราได้ดีขึ้น
- **เปรียบเทียบ:** เหมือนรับเด็กจบใหม่ที่ฉลาดมากเข้าทำงาน (Pre-trained) แล้วมาอบรมงานเฉพาะของบริษัท 1 เดือน (Fine-Tuning) เพื่อให้ทำงานได้เป๊ะขึ้น

---

## 📌 2. สิ่งที่ต้องเตรียม (Prerequisites)
1. **GPU (การ์ดจอ):** การเทรนโมเดล 9B จำเป็นต้องใช้ VRAM อย่างน้อย 16GB-24GB (เช่น RTX 3090, 4090) หรือใช้ Cloud อย่าง Google Colab
2. **Python:** แนะนำเวอร์ชัน 3.10 ขึ้นไป
3. **Library พื้นฐาน:** เราจะใช้ไลบรารีชื่อ **[Unsloth](https://github.com/unslothai/unsloth)** เพราะช่วยให้เทรนได้เร็วขึ้น 2 เท่าและใช้แรมน้อยลงมาก

---

## 📌 3. พื้นฐาน Python สำหรับงาน AI ที่ต้องรู้
ก่อนที่จะไปรันโค้ดเทรนโมเดล เรามาทบทวนพื้นฐาน Python สั้นๆ ที่เจอบ่อยในงาน AI กันครับ:

### 3.1 การประกาศตัวแปรและ Data Type (ชนิดข้อมูล)
ใน Python ไม่ต้องบอกชนิดข้อมูลตอนประกาศตัวแปร (Dynamic Typing):
```python
# ชนิดข้อมูลพื้นฐาน
model_name = "unsloth/Qwen1.5-7B"  # String (ข้อความ)
max_seq_length = 2048             # Integer (จำนวนเต็ม)
learning_rate = 2e-4              # Float (ทศนิยม, มีค่าเท่ากับ 0.0002)
load_in_4bit = True               # Boolean (ค่าความจริง True/False)

# Data Structure ที่ใช้บ่อยใน AI (List และ Dictionary)
target_modules = ["q_proj", "k_proj", "v_proj"]  # List (เก็บข้อมูลหลายตัว เรียงลำดับ)
training_args = {"batch_size": 2, "epochs": 3}   # Dictionary (เก็บแบบ Key-Value เหมือน JSON)
```

### 3.2 การเขียน Function และ Argument
ฟังก์ชันคือการจัดกลุ่มโค้ดให้เรียกใช้ซ้ำได้ โดยเราสามารถส่งค่า (Argument) เข้าไปได้:
```python
# การสร้างฟังก์ชันแบบมี Argument ที่มีค่า Default
def format_prompt(instruction, input_text="", output_text=""):
    return f"คำสั่ง: {instruction}\nข้อมูล: {input_text}\nคำตอบ: {output_text}"

# การเรียกใช้งาน
# 1. ส่งค่าตามลำดับ (Positional Arguments)
result1 = format_prompt("สวัสดี", "", "สวัสดีจ้า") 
# 2. ระบุชื่อพารามิเตอร์ชัดเจน (Keyword Arguments - นิยมใช้มากใน AI เพราะพารามิเตอร์เยอะ)
result2 = format_prompt(
    instruction="แปลภาษา", 
    input_text="Cat", 
    output_text="แมว"
)
```

### 3.3 การจัดการไฟล์ (File Handling)
การอ่านและเขียนไฟล์มีประโยชน์มากเวลาจัดการ Dataset (เช่น ไฟล์ JSONL):
```python
import json

# การเขียนไฟล์ (โหมด "w" = write) - ใช้ with เพื่อให้ปิดไฟล์อัตโนมัติเมื่อทำเสร็จ
with open("my_data.jsonl", "w", encoding="utf-8") as file:
    data = {"instruction": "ทักทาย", "input": "", "output": "สวัสดีครับ"}
    # แปลง Dictionary เป็น JSON String แล้วเขียนลงไฟล์
    file.write(json.dumps(data, ensure_ascii=False) + "\n")

# การอ่านไฟล์ (โหมด "r" = read)
with open("my_data.jsonl", "r", encoding="utf-8") as file:
    for line in file:
        loaded_data = json.loads(line.strip())
        print(loaded_data["output"]) # ผลลัพธ์: สวัสดีครับ
```

### 3.4 การจัดการหน่วยความจำ (Memory Management)
งาน Fine-Tuning มักเจอปัญหา RAM (VRAM) การ์ดจอเต็ม การคืนพื้นที่หน่วยความจำจึงสำคัญ:
```python
import torch
import gc # Garbage Collector

# สมมติว่าเราสร้างตัวแปรหรือ Tensor ขนาดใหญ่
big_tensor = torch.randn(10000, 10000).cuda()

# เมื่อไม่ใช้แล้ว ต้องการเคลียร์แรม:
del big_tensor            # 1. ลบตัวแปรออกจากระบบ
gc.collect()              # 2. สั่ง Python คืนพื้นที่แรม (CPU RAM)
torch.cuda.empty_cache()  # 3. สั่ง PyTorch คืนพื้นที่แรมการ์ดจอ (VRAM)
```

---

## 📌 4. ขั้นตอนการ Fine-Tune (Step-by-Step)

### Step 3.1: ติดตั้งไลบรารีที่จำเป็น
ใน Terminal หรือ Jupyter Notebook ให้รันคำสั่งเหล่านี้:
```bash
pip install torch torchvision torchaudio
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
pip install --no-deps "trl<0.9.0" peft accelerate bitsandbytes
```

### Step 3.2: เตรียมข้อมูล (Dataset)
ข้อมูลต้องอยู่ในรูปแบบถาม-ตอบ มักจะใช้ JSONL (JSON Lines) เช่น:
```json
{"instruction": "ช่วยบอกชื่อบริษัทของเราหน่อย", "input": "", "output": "บริษัทของเราชื่อ บริษัท สุขใจ จำกัด"}
{"instruction": "เขียนอีเมลลาป่วยให้หน่อย", "input": "ป่วยเป็นไข้หวัด 2 วัน", "output": "เรียน หัวหน้างาน...\nเนื่องจากดิฉันมีอาการไข้หวัด..."}
```

### Step 3.3: โค้ด Python สำหรับ Fine-Tuning
เราได้สร้างไฟล์ `train.py` ไว้ให้แล้ว สามารถเรียกใช้งานได้เลย

---

## 📌 5. การส่งออก (Export) เพื่อนำไปใช้กับ Ollama

หลังจากเทรนเสร็จ โค้ดใน `train.py` จะทำการแปลงโมเดลให้อยู่ในรูปแบบ **GGUF** โดยอัตโนมัติ ซึ่งเป็นรูปแบบที่ Ollama รู้จักและทำงานได้เร็วมากบน CPU/GPU ทั่วไป

คุณจะได้ไฟล์ `.gguf` ในโฟลเดอร์ `model_gguf`

---

## 📌 6. นำเข้าโมเดลสู่ Ollama

1. นำไฟล์ `.gguf` ที่ได้มาไว้ที่เครื่องที่มี Ollama
2. สร้างไฟล์ชื่อ `Modelfile` (ไม่มีนามสกุล) ในโฟลเดอร์เดียวกัน และใส่ข้อความดังนี้:

```dockerfile
# ระบุที่อยู่ไฟล์ gguf
FROM ./model_gguf/unsloth.Q4_K_M.gguf

# กำหนด System Prompt (คำสั่งตั้งต้นของ AI)
SYSTEM """
คุณคือผู้ช่วย AI ส่วนตัวขององค์กร ตอบคำถามด้วยความเป็นมืออาชีพ เป็นภาษาไทย
"""
```

3. รันคำสั่งนำเข้าโมเดลใน Terminal:
```bash
ollama create my-qwen-company -f Modelfile
```

4. ทดลองใช้งานโมเดลใหม่ของคุณ!
```bash
ollama run my-qwen-company
```

---

## 📌 7. การนำโมเดลที่เทรนแล้วมาเทรนต่อยอด (Continuous Fine-Tuning)
หากในอนาคตคุณมีข้อมูลใหม่ และต้องการสอนโมเดลเพิ่มเติม **ห้ามนำไฟล์ .gguf มาเทรนต่อเด็ดขาด** (เพราะเป็นไฟล์ที่ถูกบีบอัดสำหรับรันเท่านั้น) สิ่งที่คุณต้องทำคือการโหลด "ส่วนเสริม (LoRA Adapter)" เดิมที่เราเคยบันทึกไว้ในโฟลเดอร์ `lora_model` มาเทรนต่อ

**ตัวอย่างโค้ดสำหรับโหลดมาเทรนต่อ:**
```python
from unsloth import FastLanguageModel

# โหลดโมเดลเดิมพร้อมส่วนเสริม (LoRA) ที่เราเคยเทรนไว้
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "lora_model", # ชี้ไปที่โฟลเดอร์ lora_model ที่เราเคยบันทึกไว้
    max_seq_length = 2048,
    dtype = None,
    load_in_4bit = True,
)

# ❌ ไม่ต้องเรียกคำสั่ง FastLanguageModel.get_peft_model(...) อีกแล้ว! 
# ✅ คุณสามารถนำตัวแปร model และ tokenizer ไปตั้งค่า Dataset และ SFTTrainer เพื่อเทรนข้อมูลชุดใหม่ต่อได้เลย
```

> [!WARNING]
> **ข้อควรระวังสำคัญในการทำ Fine-Tuning (ที่มือใหม่มักพลาด)**
> 1. **Catastrophic Forgetting (ลืมของเก่า):** หากคุณเทรนข้อมูลเรื่องใหม่เพียงอย่างเดียว โมเดลอาจจะ "ลืม" ความรู้เดิมที่เคยเทรนไปในรอบแรก **วิธีแก้:** ควรนำข้อมูลเก่าบางส่วนมาผสมกับข้อมูลใหม่ใน Dataset ก่อนนำไปเทรนรอบต่อไป
> 2. **Overfitting (จำแบบนกแก้วนกขุนทอง):** หากคุณกำหนดรอบการเทรน (`max_steps` หรือ `epochs`) สูงเกินไปกับข้อมูลที่มีน้อย โมเดลจะจำคำตอบเป๊ะๆ เหมือนท่องจำ และตอบคำถามที่พลิกแพลงนิดหน่อยไม่ได้
> 3. **ห้ามลบโฟลเดอร์ lora_model:** ไฟล์ `gguf` มีไว้ใช้งาน (Inference) เท่านั้น หากจะพัฒนาต่อต้องใช้โฟลเดอร์ `lora_model` หากลบทิ้งคุณจะต้องเริ่มเทรนใหม่ตั้งแต่ 0

---

## 💡 สรุปคำสั่งสำคัญที่ต้องจำ
- `peft` / `LoRA` : เทคนิคหลักที่ใช้เทรน (จำง่ายๆ ว่าคือการสอนโดยไม่ไปลบสมองเดิมทิ้ง)
- `SFTTrainer` : ฟังก์ชันสำหรับจัดการการเทรนให้ง่ายขึ้น (Supervised Fine-Tuning)
- `.save_pretrained_gguf()` : คำสั่งเซฟโมเดลให้เอาไปใช้กับ Ollama ได้ทันที
- `ollama create ... -f Modelfile` : คำสั่งรวมร่างโมเดลบน Ollama
