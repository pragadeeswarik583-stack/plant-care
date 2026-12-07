import streamlit as st
from PIL import Image
from predict import predict_image
from disease_info import disease_details

st.set_page_config(page_title="PlantCare AI", page_icon="🌿", layout="wide")

st.markdown("""
<style>
.stApp { background-color: #f4f8f4; }
.main-title { color: #176b3a; font-size: 38px; font-weight: bold; }
.subtitle { color: #64748b; font-size: 17px; }
</style>
""", unsafe_allow_html=True)

st.sidebar.title("🌿 PlantCare AI")
st.sidebar.write("AI Plant Disease Detection")
page = st.sidebar.radio("Navigation", ["Dashboard", "About Project"])

if page == "Dashboard":
    st.markdown('<div class="main-title">Plant Disease Detection</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Detect plant diseases using Artificial Intelligence</div>', unsafe_allow_html=True)
    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Upload Plant Image")
        uploaded_file = st.file_uploader("Choose a plant leaf photograph", type=["jpg", "jpeg", "png"])
        if uploaded_file:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Uploaded Plant Image", use_container_width=True)
            detect = st.button("🔍 Detect Disease", use_container_width=True)
        else:
            st.info("Please upload a plant leaf image.")
            detect = False

    with col2:
        st.subheader("Analysis Results")
        if uploaded_file and detect:
            try:
                with st.spinner("Downloading/loading the AI model and analyzing the image..."):
                    results = predict_image(image)
                st.success("Analysis completed!")
                for index, result in enumerate(results):
                    st.markdown(f"**{index + 1}. {result['disease']}**")
                    st.progress(result["confidence"] / 100)
                    st.caption(f"Confidence: {result['confidence']:.2f}%")

                best_prediction = results[0]["disease"]
                normalized_name = best_prediction.replace("_", "").lower()
                matched_details = next(
                    (value for key, value in disease_details.items()
                     if key.replace("_", "").lower() == normalized_name),
                    None
                )
                st.divider()
                st.subheader("Disease Information")
                if matched_details:
                    st.write("**Description:**", matched_details["description"])
                    st.write("**Cause:**", matched_details["cause"])
                    st.write("**Management:**", matched_details["treatment"])
                else:
                    st.info("Detailed information for this disease is not available yet.")
            except Exception as exc:
                st.error("The app could not load the model or complete the prediction.")
                st.exception(exc)

elif page == "About Project":
    st.title("About PlantCare AI")
    st.write("""
    PlantCare AI is an AI-powered plant disease detection application developed using
    deep learning. Users can upload photographs of plant leaves and receive possible
    disease predictions.
    """)
    st.subheader("Technologies Used")
    st.markdown("""
    - Python
    - PyTorch and Torchvision
    - ResNet18
    - Streamlit
    - PlantVillage dataset
    """)
    st.info("This is an educational prototype. Verify predictions before making plant treatment decisions.")
