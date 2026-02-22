import streamlit as st
import whisper
import torch
from transformers import PreTrainedTokenizerFast, BartForConditionalGeneration, AutoModelForCausalLM, AutoTokenizer, pipeline
from datetime import datetime
import sqlite3

# -------------------------------
# DB 초기화
# -------------------------------
DB_PATH = "medical_chat.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS consultations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT,
            timestamp TEXT,
            stt_text TEXT,
            summary TEXT,
            feedback TEXT
        )
    """)
    conn.commit()
    conn.close()

# -------------------------------
# 과거 기록 조회
# -------------------------------
def get_patient_history(patient_id):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT timestamp, summary, feedback FROM consultations WHERE patient_id=? ORDER BY timestamp DESC", (patient_id,))
    rows = cursor.fetchall()
    conn.close()
    return rows

# -------------------------------
# Whisper 로드
# -------------------------------
@st.cache_resource
def load_whisper():
    return whisper.load_model("base")

# -------------------------------
# KoBART 요약 로드
# -------------------------------
@st.cache_resource
def load_kobart():
    tokenizer = PreTrainedTokenizerFast.from_pretrained("EbanLee/kobart-summary-v3")
    model = BartForConditionalGeneration.from_pretrained("EbanLee/kobart-summary-v3")
    return tokenizer, model

def summarize_text_kobart(tokenizer, model, input_text):
    inputs = tokenizer(input_text, return_tensors="pt", padding="max_length", truncation=True, max_length=1026)
    summary_ids = model.generate(
        input_ids=inputs['input_ids'],
        attention_mask=inputs['attention_mask'],
        bos_token_id=model.config.bos_token_id,
        eos_token_id=model.config.eos_token_id,
        length_penalty=1.0,
        max_length=300,
        min_length=12,
        num_beams=6,
        repetition_penalty=1.5,
        no_repeat_ngram_size=3,  # 중복 제거
    )
    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    return remove_duplicate_sentences(summary)

# 중복 문장 제거
def remove_duplicate_sentences(text):
    seen = set()
    result = []
    for sentence in text.split('. '):
        sentence = sentence.strip()
        if sentence and sentence not in seen:
            seen.add(sentence)
            result.append(sentence)
    return '. '.join(result)

# -------------------------------
# KoAlpaca 피드백 로드
# -------------------------------
@st.cache_resource
def load_koalpaca():
    MODEL_NAME = 'beomi/KoAlpaca-Polyglot-5.8B'
    device = 0 if torch.cuda.is_available() else -1
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True
    ).to('cuda' if torch.cuda.is_available() else 'cpu')
    model.eval()
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_length=512,
        do_sample=True,
        top_k=50,
        temperature=0.7
    )
    return pipe

def generate_feedback(pipe, summary_text):
    prompt = f"환자 증상 요약: {summary_text}\n위 증상에 대한 주의사항과 권장 행동을 안내하시오."
    feedback = pipe(prompt)[0]['generated_text']
    return feedback

# -------------------------------
# Streamlit UI
# -------------------------------
def main():
    st.title("🏥 의료 상담 요약 + 피드백 시스템")
    st.write("STT → KoBART 요약 → KoAlpaca 피드백")

    init_db()

    patient_id = st.text_input("환자 ID 입력", "patient001")
    audio_file = st.file_uploader("음성 파일 업로드 (wav/mp3/m4a)", type=["wav","mp3","m4a"])

    tokenizer_kobart, model_kobart = load_kobart()
    pipe_koalpaca = load_koalpaca()

    # 과거 기록 표시
    if patient_id:
        history = get_patient_history(patient_id)
        if history:
            st.markdown("### 📜 과거 상담 기록")
            for ts, summary, feedback in history:
                st.markdown(f"<p style='font-size:13px'><b>{ts}</b><br>요약: {summary}<br>피드백: {feedback}</p>", unsafe_allow_html=True)
        else:
            st.info("과거 기록이 없습니다.")

    if st.button("STT 변환 및 요약/피드백 생성"):
        if audio_file is not None:
            st.info("음성 인식 중...")
            model_whisper = load_whisper()
            temp_path = "temp_audio.wav"
            with open(temp_path, "wb") as f:
                f.write(audio_file.read())

            result = model_whisper.transcribe(temp_path)
            stt_text = result["text"]
            st.success("✅ STT 완료")

            st.info("KoBART 요약 생성 중...")
            summary_text = summarize_text_kobart(tokenizer_kobart, model_kobart, stt_text)
            st.success("✅ 요약 완료")

            st.info("KoAlpaca 피드백 생성 중...")
            feedback_text = generate_feedback(pipe_koalpaca, summary_text)
            st.success("✅ 피드백 완료")

            # DB 저장
            conn = sqlite3.connect(DB_PATH)
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO consultations (patient_id, timestamp, stt_text, summary, feedback) VALUES (?,?,?,?,?)",
                (patient_id, datetime.now().isoformat(), stt_text, summary_text, feedback_text)
            )
            conn.commit()
            conn.close()

            st.markdown("### 🧠 STT 결과")
            st.markdown(f"<p style='font-size:14px'>{stt_text}</p>", unsafe_allow_html=True)
            st.markdown("### ✍ 요약문")
            st.markdown(f"<p style='font-size:14px'>{summary_text}</p>", unsafe_allow_html=True)
            st.markdown("### 💬 피드백")
            st.markdown(f"<p style='font-size:14px'>{feedback_text}</p>", unsafe_allow_html=True)
        else:
            st.warning("먼저 음성 파일을 업로드하세요.")

if __name__ == "__main__":
    main()
