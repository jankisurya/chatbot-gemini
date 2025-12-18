import os
import time
import streamlit as st
from dotenv import load_dotenv
import google.generativeai as genai

# =====================
# Load environment
# =====================
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY", "")

# =====================
# Streamlit config
# =====================
st.set_page_config(page_title="Gemini Chatbot", page_icon="🤖", layout="centered")
st.title("🤖 Gemini Chatbot")

# =====================
# Session state
# =====================
if "model" not in st.session_state:
    st.session_state.model = None

if "model_name" not in st.session_state:
    st.session_state.model_name = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "last_call" not in st.session_state:
    st.session_state.last_call = 0.0

# =====================
# Initialize model
# =====================
if not API_KEY:
    st.error("❌ GEMINI_API_KEY not found in .env file. Please add your API key to .env file.")
    st.stop()

if st.session_state.model is None:
    try:
        with st.spinner("Initializing model..."):
            genai.configure(api_key=API_KEY)
            
            # Get available models first
            available_models = []
            try:
                for model in genai.list_models():
                    if 'generateContent' in model.supported_generation_methods:
                        model_name = model.name.replace('models/', '')
                        available_models.append(model_name)
            except Exception as e:
                st.warning(f"Could not list models: {e}")
            
            # Try to initialize model with multiple candidates
            MODEL_CANDIDATES = [
                "gemini-2.5-flash",
                "gemini-2.0-flash",
                "gemini-1.5-flash",
                "gemini-1.5-pro",
                "gemini-pro",
                "gemini-1.0-pro"
            ]
            
            # First try preferred models
            model_initialized = False
            for m in MODEL_CANDIDATES:
                if available_models and m not in available_models:
                    continue
                try:
                    st.session_state.model = genai.GenerativeModel(m)
                    st.session_state.model_name = m
                    model_initialized = True
                    break
                except Exception as e:
                    continue
            
            # If preferred models failed, try first available model
            if not model_initialized and available_models:
                try:
                    # Prefer stable models (not preview/exp)
                    stable_models = [m for m in available_models if 'preview' not in m.lower() and 'exp' not in m.lower() and 'lite' not in m.lower()]
                    model_to_use = stable_models[0] if stable_models else available_models[0]
                    st.session_state.model = genai.GenerativeModel(model_to_use)
                    st.session_state.model_name = model_to_use
                    model_initialized = True
                except Exception:
                    pass
            
            if not model_initialized:
                error_msg = "No supported Gemini model found for this API key."
                if available_models:
                    error_msg += f"\n\nAvailable models: {', '.join(available_models[:5])}"
                else:
                    error_msg += "\n\nPlease check your API key at https://aistudio.google.com/apikey"
                raise RuntimeError(error_msg)
    
    except Exception as e:
        st.error(f"❌ Failed to initialize model: {e}")
        st.info("💡 **Tip:** Make sure your API key is valid and has access to Gemini models.")
        st.stop()

# =====================
# Show chat history
# =====================
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# =====================
# Clear Chat Button (below messages, left side)
# =====================
if st.session_state.messages:
    col1, col2 = st.columns([2, 10])
    with col1:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

# =====================
# Chat input
# =====================
prompt = st.chat_input("Ask something...")

if prompt:
    # Rate limiting (2 sec)
    if time.time() - st.session_state.last_call < 2:
        st.warning("⏳ Please wait 2 seconds between messages")
        st.stop()
    
    st.session_state.last_call = time.time()
    
    # User message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Assistant reply
    with st.chat_message("assistant"):
        try:
            # Simple generation without history for now
            response = st.session_state.model.generate_content(prompt)
            reply = response.text
            st.markdown(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})
        except Exception as e:
            error_text = str(e)
            if "429" in error_text or "quota" in error_text.lower() or "rate limit" in error_text.lower():
                st.error("⚠️ API quota exhausted. Please wait for reset or check your quota at https://aistudio.google.com/apikey")
            elif "404" in error_text or "not found" in error_text.lower():
                st.error("⚠️ Model not available. Please refresh the page to reinitialize.")
                # Reset model to force reinitialization
                st.session_state.model = None
                st.session_state.model_name = None
            elif "api key" in error_text.lower() or "authentication" in error_text.lower():
                st.error("⚠️ Invalid API key. Please check your .env file and ensure GEMINI_API_KEY is correct.")
            else:
                st.error(f"❌ Error: {error_text}")
                st.info("💡 Try refreshing the page or check your API key.")
