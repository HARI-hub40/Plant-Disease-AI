import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

# 1. பக்கத்தின் அமைப்பு
st.set_page_config(page_title="AI Plant Doctor", layout="centered")

# 2. AI மாடலை லோட் செய்தல்
@st.cache_resource
def load_my_model():
    return tf.keras.models.load_model('plant_model.h5')

model = load_my_model()

# 3. மொழித் தேர்வு (Language Selection)
lang = st.sidebar.selectbox("Choose Language / மொழியைத் தேர்ந்தெடுக்கவும்", ("English", "தமிழ்"))

# மொழிக்கேற்ப உரைகளை மாற்றுதல்
if lang == "English":
    title = "🌱 AI Plant Doctor & Cure"
    desc = "Take a photo or upload a leaf image to diagnose disease."
    upload_tab = "📁 Upload File"
    camera_tab = "📷 Take Photo"
    res_healthy = "### Result: This leaf is Healthy! ✅"
    res_diseased = "### Result: Disease Detected! ❌"
    sugg_title = "📋 Treatment Suggestions:"
    med_title = "🧪 Medicines:"
    prev_title = "🛡️ Prevention:"
    med_text = ["Neem Oil: Mix 5ml in 1L water.", "Fungicide: Use Mancozeb 2g/L."]
    prev_text = ["Remove infected leaves.", "Ensure proper air flow."]
else:
    title = "🌱 AI பயிர் மருத்துவர் & தீர்வு"
    desc = "கேமரா மூலம் படம் எடுக்கவும் அல்லது பதிவேற்றவும். AI உடனடியாகத் தீர்வை வழங்கும்."
    upload_tab = "📁 கோப்பைத் தேர்ந்தெடுக்க"
    camera_tab = "📷 படம் பிடிக்க"
    res_healthy = "### முடிவு: இந்த இலை ஆரோக்கியமாக உள்ளது! ✅"
    res_diseased = "### முடிவு: நோய் பாதிப்பு கண்டறியப்பட்டுள்ளது! ❌"
    sugg_title = "📋 மருத்துவக் குறிப்புகள்:"
    med_title = "🧪 மருந்துகள்:"
    prev_title = "🛡️ தடுப்பு முறைகள்:"
    med_text = ["வேப்ப எண்ணெய்: 1 லிட்டர் நீரில் 5 மில்லி கலந்து தெளிக்கவும்.", "பூஞ்சைக்கொல்லி: மான்கோசெப் 2g/L பயன்படுத்தவும்."]
    prev_text = ["பாதிக்கப்பட்ட இலைகளை அகற்றவும்.", "காற்றோட்டத்தை உறுதி செய்யவும்."]

# 4. முகப்புத் திரை
st.title(title)
st.write(desc)

tab1, tab2 = st.tabs([upload_tab, camera_tab])

with tab1:
    file = st.file_uploader("", type=["jpg", "png", "jpeg"], key="upload")
with tab2:
    camera_file = st.camera_input("", key="camera")

input_file = camera_file if camera_file else file

if input_file:
    image = Image.open(input_file)
    st.image(image, use_container_width=True)
    
    # Preprocessing & Prediction
    image = image.resize((224, 224))
    img_array = np.array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    prediction = model.predict(img_array)
    
    st.divider()

    if prediction[0] > 0.5:
        st.success(res_healthy)
        st.balloons()
    else:
        st.error(res_diseased)
        st.subheader(sugg_title)
        col1, col2 = st.columns(2)
        with col1:
            st.info(med_title)
            for item in med_text: st.write(f"- {item}")
        with col2:
            st.warning(prev_title)
            for item in prev_text: st.write(f"- {item}")