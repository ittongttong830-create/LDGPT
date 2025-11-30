# LDGPT
chating robot
my-smart-chatbot/
│
├── app.py          # 챗봇 실행(대화 루프)
├── model.py        # LLM 모델 불러오기
├── memory.py       # '기억 저장/불러오기' 기능
├── data/
│   └── memory.json # 실제 기억 저장 파일
├── requirements.txt
└── README.md
import json
import os

MEMORY_PATH = "data/memory.json"

def load_memory():
    if not os.path.exists(MEMORY_PATH):
        return []
    with open(MEMORY_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def save_memory(memory):
    with open(MEMORY_PATH, "w", encoding="utf-8") as f:
        json.dump(memory, f, ensure_ascii=False, indent=2)

def add_memory(user, bot):
    memory = load_memory()
    memory.append({"user": user, "bot": bot})
    save_memory(memory)
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from memory import load_memory

model_name = "meta-llama/Llama-3-8B"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto"
)

def generate_reply(user_input):
    memory = load_memory()

    # 이전 대화 기반 context 구성
    history_text = ""
    for m in memory[-5:]:  # 최근 5개만 반영
        history_text += f"대표님: {m['user']}\nAI: {m['bot']}\n"

    prompt = (
        history_text +
        f"대표님: {user_input}\n"
        f"AI(군인식 말투로 정중하게): "
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    output = model.generate(
        **inputs,
        max_new_tokens=150,
        temperature=0.8
    )
    return tokenizer.decode(output[0], skip_special_tokens=True)
from model import generate_reply
from memory import add_memory

print("싱어송라이터 이도겸 전용 기억형 챗봇 가동 완료!")

while True:
    user_in = input("대표님 >> ")

    if user_in.lower() in ["quit", "exit"]:
        print("작전 종료합니다 대표님!")
        break

    bot_reply = generate_reply(user_in)
    print("AI >>", bot_reply)

    # 대화 저장
    add_memory(user_in, bot_reply)
transformers
torch
accelerate
pip install -r requirements.txt
python app.py
