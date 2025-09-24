from transformers.pipelines import pipeline
from app.config import LLM_MODEL, TTS_MODEL, STT_MODEL, DEVICE
import soundfile as sf
import uuid,os
from TTS.api import TTS
from elevenlabs.client import ElevenLabs
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from faster_whisper import WhisperModel
from dotenv  import load_dotenv
load_dotenv()

# LoRA 어댑터 로드
BASE_MODEL = "EleutherAI/polyglot-ko-1.3b"
LORA_PATH = "./polyglot-drowsy-lora"
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    device_map="auto",
    offload_folder="offload"
)
model = PeftModel.from_pretrained(
    model,
    LORA_PATH,
    device_map="auto",
    offload_folder="offload"
)
model.eval()

#LLM, STT
llm = pipeline("text-generation", model=LLM_MODEL, device=0 if DEVICE=="cuda" else -1)
tts = ElevenLabs(api_key=os.getenv("ELEVENLABS_API_KEY"))
stt = WhisperModel("small", device="cuda", compute_type="float16")


#  메모리 부족시 사용 taskkill /F /IM python.exe
def generate_question():
    instruction = "졸음이 감지되었습니다. 질문을 해주세요."
    prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

    if "token_type_ids" in inputs:
        del inputs["token_type_ids"]

    outputs = model.generate(
        **inputs,
        max_new_tokens=50,
        do_sample=True,
        top_p=0.9,
        temperature=0.7
    )
    output = tokenizer.decode(outputs[0], skip_special_tokens=True)
    if "### Response:" in output:
        output = output.split("### Response:")[-1].strip()
    return output

def speak_tts(text: str):
    response  = tts.text_to_speech.convert(
        voice_id="54ep7ytz1nbJ0lU1YAyD",   
        model_id="eleven_multilingual_v2", 
        text=text
    )
    audio = b"".join(response)
    return audio

def listen_stt(file_path):
    segments, info = stt.transcribe(file_path, beam_size=5)

    text = ""
    for segment in segments:
        text += segment.text.strip() + " "

    return text.strip()