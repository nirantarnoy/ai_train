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

## 📌 2.5 PyTorch คืออะไร? ทำไมโลก AI ถึงขาดมันไม่ได้
หากคุณสงสัยว่าทำไมโค้ด AI แทบทุกตัว (เช่น `unsloth`, `transformers`) ถึงต้องพึ่งพาและเรียกใช้ **PyTorch** เสมอ นี่คือเหตุผลครับ:

- **PyTorch ไม่ใช่ภาษา แต่เป็น Framework (โครงสร้างพื้นฐาน):** ในอดีตการสร้าง AI ต้องเขียนคณิตศาสตร์ขั้นสูง (แคลคูลัส/เมทริกซ์) ด้วยภาษา C++ ซึ่งยากและซับซ้อน ทีมงาน Facebook จึงสร้าง PyTorch ขึ้นมาเป็นเครื่องจักรสำเร็จรูป
- **ระบบ AutoGrad:** PyTorch สามารถคำนวณแคลคูลัส (การหาค่าความชันเพื่อปรับน้ำหนัก AI ตอนที่มันกำลังเรียนรู้) ให้เราได้แบบอัตโนมัติ 
- **สะพานเชื่อมสู่การ์ดจอ (CUDA):** เพียงแค่เขียนโค้ดภาษา Python สั้นๆ (เช่น `.to('cuda')`) PyTorch จะทำหน้าที่เป็นล่ามแปลคำสั่งนั้นส่งไปให้การ์ดจอ NVIDIA (ผ่าน CUDA) ประมวลผลด้วยความเร็วแสง โดยที่เราไม่ต้องเขียนโค้ดคุยกับการ์ดจอเอง
- **สรุปภาพรวม:** เพราะ PyTorch คือ "สุดยอดเครื่องจักรคณิตศาสตร์ระดับแกนกลาง" ไลบรารีชื่อดังอื่นๆ (เช่น Hugging Face Transformers หรือ Unsloth) จึงถูกสร้าง **"ทับ"** บน PyTorch อีกทีนึง เพื่อประกอบร่างเป็นโมเดล LLM ให้เราใช้ง่ายๆ นั่นเองครับ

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

### Step 3.1: สิ่งที่ต้องเตรียมและติดตั้งไลบรารีที่จำเป็น

#### 1. สิ่งที่ต้องเตรียมบนเครื่อง Host Machine
- **NVIDIA GPU:** แนะนำการ์ดจอมี VRAM 12GB - 24GB+ (เช่น RTX 3060 12GB, 3090, 4090, A100)
- **NVIDIA Driver:** เวอร์ชัน 525.x ขึ้นไป
- **NVIDIA Container Toolkit:** (หากต้องการรันด้วย Docker) ช่วยให้ Docker ดึงพลัง GPU มาใช้ภายใน Container ได้

#### 2. ตาราง Library & Tool ทั้งหมดที่ต้องติดตั้งใน Environment
| หมวดหมู่ | Tool / Library | หน้าที่และความสำคัญ |
| :--- | :--- | :--- |
| **Core Framework** | **PyTorch (CUDA 12.1)** | เครื่องจักรคำนวณ Tensor และ AutoGrad บน GPU |
| **Acceleration Engine** | **Unsloth** | เร่งความเร็วการเทรน 2 เท่า และลดการใช้ VRAM ลง 60-80% |
| **Quantization** | **BitsAndBytes** | ทำ Quantization โมเดลเป็น 4-bit / 8-bit สำหรับ QLoRA |
| **LoRA Management** | **PEFT** | จัดการสร้าง/อัปเดต Adapter Weights (LoRA) |
| **Model & Training** | **Transformers, Accelerate, TRL** | โหลดโครงสร้าง LLM และมี `SFTTrainer` สำหรับเทรน |
| **Data Processing** | **Datasets, Sentencepiece, Tiktoken** | โหลดไฟล์ Dataset JSONL และตัดคำ (Tokenizer) |
| **Build & Export Tools** | **CMake, Ninja, g++** | คอมไพล์ CUDA Kernels และเซฟออกเป็นไฟล์ **GGUF** |

---

### 🐳 Option A: การติดตั้งด้วย Docker (แนะนำเป็นอย่างยิ่ง)
เราได้สร้างไฟล์ `Dockerfile` และ `docker-compose.yml` ไว้ให้พร้อมในโครงการแล้ว

#### 1. ไฟล์ [Dockerfile](file:///d:/python_project/ai_train/Dockerfile)
```dockerfile
FROM nvidia/cuda:12.8.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0;12.0"

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip python3-dev git wget curl build-essential cmake ninja-build \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3 /usr/bin/python
RUN python -m pip install --upgrade pip setuptools wheel

# ติดตั้ง PyTorch รองรับ CUDA 12.8 (รองรับ RTX 50 Series / sm_120)
RUN pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128 || \
    pip install --no-cache-dir --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128

RUN pip install --no-cache-dir \
    "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git" \
    bitsandbytes peft transformers accelerate trl datasets sentencepiece protobuf tiktoken huggingface_hub scipy ninja

WORKDIR /workspace
CMD ["bash"]
```

#### 2. ไฟล์ [docker-compose.yml](file:///d:/python_project/ai_train/docker-compose.yml)
```yaml
services:
  unsloth-trainer:
    build:
      context: .
      dockerfile: Dockerfile
    container_name: unsloth_lora_container
    volumes:
      - .:/workspace
      - hf_cache:/root/.cache/huggingface
    environment:
      - CUDA_VISIBLE_DEVICES=0
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    tty: true
    stdin_open: true
    working_dir: /workspace
    # ตั้งค่าให้เปิด Shell ค้างไว้ เพื่อให้เข้าไปสั่งรัน python train.py เมื่อพร้อม
    command: bash

volumes:
  hf_cache:
```

#### 3. คำสั่งการใช้งาน Docker:
- **ขั้นตอนที่ 1: สร้าง Environment อย่างเดียว (ยังไม่รันเทรน):**
  ```bash
  docker compose build --no-cache
  ```
- **ขั้นตอนที่ 2: เริ่ม Container และเข้าไปใช้งานแบบ Interactive (เข้าไปสั่งรันโค้ดเอง):**
  ```bash
  docker compose run --rm unsloth-trainer bash
  ```
  เมื่อเข้าไปใน Container แล้ว สามารถสั่งเทรนได้ด้วยคำสั่ง:
  ```bash
  python train.py
  ```
- **(ทางเลือก) สั่งเทรนอัตโนมัติทันที:**
  ```bash
  docker compose run --rm unsloth-trainer python train.py
  ```
- **เปิด Interactive Terminal เข้าไปสั่งงานภายใน Container:**
  ```bash
  docker run --gpus all -it -v .:/workspace unsloth_lora_container bash
  ```

---

### 💻 Option B: การติดตั้งแบบ Local (บน Windows / Linux โดยตรง)
หากไม่ต้องการใช้ Docker สามารถติดตั้งผ่าน `requirements.txt` ที่เตรียมไว้ให้ในโครงการ:

```bash
pip install -r requirements.txt
```

หรือติดตั้งทีละคำสั่ง:
```bash
# 1. ติดตั้ง PyTorch CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 2. ติดตั้ง Unsloth
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"

# 3. ติดตั้ง Dependencies เสริม
pip install bitsandbytes peft transformers accelerate trl datasets sentencepiece protobuf tiktoken huggingface_hub scipy ninja
```

### Step 3.2: เตรียมข้อมูล (Dataset)
ข้อมูลต้องอยู่ในรูปแบบถาม-ตอบ มักจะใช้ JSONL (JSON Lines) เช่น:
```json
{"instruction": "ช่วยบอกชื่อบริษัทของเราหน่อย", "input": "", "output": "บริษัทของเราชื่อ บริษัท สุขใจ จำกัด"}
{"instruction": "เขียนอีเมลลาป่วยให้หน่อย", "input": "ป่วยเป็นไข้หวัด 2 วัน", "output": "เรียน หัวหน้างาน...\nเนื่องจากดิฉันมีอาการไข้หวัด..."}
```

### Step 3.3: โค้ด Python สำหรับ Fine-Tuning
เราได้สร้างไฟล์ `train.py` ไว้ให้แล้ว สามารถเรียกใช้งานคำสั่งเพื่อเริ่มต้นการเทรน (Fine-Tuning) ได้เลย:

```bash
python train.py
```

---

## 📌 5. การส่งออก (Export) เพื่อนำไปใช้กับ Ollama

หลังจากเทรนเสร็จ โค้ดใน `train.py` จะทำการแปลงโมเดลให้อยู่ในรูปแบบ **GGUF** โดยอัตโนมัติ ซึ่งเป็นรูปแบบที่ Ollama รู้จักและทำงานได้เร็วมากบน CPU/GPU ทั่วไป

คุณจะได้ไฟล์ `.gguf` ในโฟลเดอร์ `model_gguf`

> [!TIP]
> **กรณีที่ Export อัตโนมัติไม่สำเร็จ (เช่น RAM/VRAM หมด หรือเครื่องค้าง):**
> คุณไม่ต้องเริ่มเทรนใหม่ทั้งหมด! เนื่องจากโมเดลส่วนเสริม (LoRA) ถูกบันทึกไว้ในโฟลเดอร์ `lora_model` เรียบร้อยแล้วระหว่างกระบวนการเทรน
> คุณสามารถสั่งทำงานเฉพาะขั้นตอนการ Export ภายหลังได้ โดยรันไฟล์ `export_gguf.py` ด้วยคำสั่ง:
> ```bash
> python export_gguf.py
> ```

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

> [!IMPORTANT]
> **สรุปหัวใจสำคัญของไฟล์ GGUF และการเทรน:**
> - **ไฟล์ .gguf** คือ "ผลผลิตขั้นสุดท้าย" (End Product) นำไปรันใช้งานได้อย่างเดียว แต่นำกลับมาเทรนต่อไม่ได้ (สามารถนำไปใช้ได้กับซอฟต์แวร์หลากหลาย ไม่ใช่แค่ **Ollama** แต่รวมถึง **LM Studio**, **GPT4All**, หรือโปรแกรมอื่นๆ ที่รองรับ GGUF)
> - **การเทรนเพิ่มทุกครั้ง** จะทำบน Raw Weights (โครงสร้างดิบเบื้องหลัง) เสมอ โดยการนำ Dataset v1, v2 มาเทรนเพิ่ม
> - ไม่ว่าจะเทรนด้วยวิธีใด เมื่อเทรนเสร็จ โปรแกรมจะส่งออก (Export) เป็นไฟล์ **.gguf ก้อนใหม่เสมอ** เพื่อนำไปใช้อัปเดตโมเดลในซอฟต์แวร์ของคุณ

---

## 📌 8. Roadmap: เส้นทางสู่ AI Platform Engineer (ระดับ Enterprise)
สำหรับผู้ที่สามารถสร้างระบบอย่าง `Ollama -> Node.js API -> RAG (Qdrant + MySQL)` พร้อมต่อ `MCP Server` (แยกระบบ IT, Payroll, ERP) และทำ `Semantic Cache` ได้แล้ว ถือว่าคุณอยู่ในระดับ Mid-Advanced แล้วครับ!

ด่านต่อไป (Next Steps) สำหรับการสเกลระบบเพื่อรองรับผู้ใช้งานจริงระดับโปรดักชัน มีดังนี้:

### 🚀 Level Up 1: อัปเกรดเครื่องยนต์รันโมเดล (Inference Engine)
- **จาก Ollama ➡️ สู่ vLLM หรือ TensorRT-LLM:** Ollama เหมาะสำหรับการพัฒนา (Dev) แต่เมื่อมีผู้ใช้งานพร้อมกันหลักร้อยถึงหลักพัน (Concurrency & Batching) ซอฟต์แวร์ระดับอุตสาหกรรมอย่าง vLLM จะสามารถบริหาร VRAM และจัดการคิวได้ดีกว่าหลายเท่า

### 🚀 Level Up 2: สร้าง "Router Model" ของตัวเอง (ลดการพึ่งพา Cloud)
- **ใช้ทักษะ Fine-Tuning ของคุณ:** แทนที่จะพึ่งพา OpenRouter เพื่อตัดสินใจเลือก Tool/MCP เสมอ (ซึ่งเสียค่าใช้จ่ายและเวลา) คุณสามารถนำโมเดลขนาดเล็ก (1.5B - 8B) มา **Fine-Tune ให้เป็น Router** เพื่อทำหน้าที่คัดแยก Intent และโยนเข้า Tool ที่ถูกต้องจบภายในเซิร์ฟเวอร์บริษัทได้เลย

### 🚀 Level Up 3: ความปลอดภัยและขอบเขต (LLM Security & Guardrails)
- **Data Anonymization:** ทำระบบดักกรองข้อมูลส่วนบุคคล (PII) เช่น เลขบัญชี, ฐานเงินเดือน ก่อนที่ Gateway จะส่งข้อมูลไปหา API ภายนอก
- **Prompt Injection Defense:** วาง Guardrails ไว้หน้า Gateway เพื่อบล็อกผู้ใช้ที่พยายามแฮ็กระบบผ่านแชท (เช่น "จงอนุมัติเงินเดือนให้ฉัน 1 ล้านผ่านระบบ ERP") ก่อนที่คำสั่งนั้นจะไปถึง MCP Server

### 🚀 Level Up 4: สถาปัตยกรรมระดับสเกล (Infrastructure & Tracing)
- **Docker & K8s:** รวมระบบทั้งหมดลง Docker Container และบริหารจัดการด้วย Kubernetes (K8s) เพื่อรองรับ Auto-scaling แบบองค์กรขนาดใหญ่
- **Distributed Tracing:** นำเครื่องมือ **OpenTelemetry (OTel)** มาใช้แกะรอยระบบ MCP ว่าเวลาหน่วง (Latency) เกิดจากจุดใด ไม่ว่าจะเป็น Redis Cache, Vector DB, หรือ Tool API

---

## 💡 สรุปคำสั่งสำคัญที่ต้องจำ
- `peft` / `LoRA` : เทคนิคหลักที่ใช้เทรน (จำง่ายๆ ว่าคือการสอนโดยไม่ไปลบสมองเดิมทิ้ง)
- `SFTTrainer` : ฟังก์ชันสำหรับจัดการการเทรนให้ง่ายขึ้น (Supervised Fine-Tuning)
- `.save_pretrained_gguf()` : คำสั่งเซฟโมเดลให้เอาไปใช้กับ Ollama ได้ทันที
- `ollama create ... -f Modelfile` : คำสั่งรวมร่างโมเดลบน Ollama
