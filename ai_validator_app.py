"""
Streamlit Interface for AI Image Validation System
"""

import streamlit as st
from ai_image_validator import AIImageValidator
from PIL import Image
import requests
import io

st.set_page_config(page_title="AI Image Validator", layout="wide")

# Initialize validator
@st.cache_resource
def load_validator():
    return AIImageValidator()

st.title("🍃 AI-Based Apple Leaf Validator")
st.markdown("### Two-Stage Validation: YOLO Object Detection + CNN Classification")

# Status indicators
validator = load_validator()
col1, col2, col3 = st.columns(3)
with col1:
    yolo_status = "✅ Active" if validator.yolo_model else "⚠️ Fallback"
    st.metric("YOLO Detection", yolo_status)
with col2:
    cnn_status = "✅ Active" if validator.cnn_model else "⚠️ Fallback"
    st.metric("CNN Classification", cnn_status)
with col3:
    st.metric("Confidence Threshold", f"{validator.confidence_threshold:.0%}")

# File uploader
uploaded_file = st.file_uploader("Upload Image", type=['jpg', 'jpeg', 'png'])

if uploaded_file:
    image = Image.open(uploaded_file).convert('RGB')
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📸 Uploaded Image")
        st.image(image, caption="Input Image")
        
        # Image info
        st.write("**Image Details:**")
        st.write(f"• Size: {image.width}x{image.height}")
        st.write(f"• Format: {image.format}")
        st.write(f"• Mode: {image.mode}")
    
    with col2:
        st.subheader("🔍 Validation Results")
        
        with st.spinner("Validating image..."):
            is_valid, confidence, message = validator.validate_image(image)
        
        # Display results
        if is_valid:
            st.success(f"**✅ VALID APPLE LEAF**")
            st.info(f"**Confidence:** {confidence:.1%}")
            st.write(f"**Message:** {message}")
            
            # Additional metrics
            st.write("**Validation Pipeline:**")
            st.write("• ✅ Stage 1: Object Detection Passed")
            st.write("• ✅ Stage 2: Apple Leaf Classification Passed")
            
        else:
            st.error(f"**❌ INVALID IMAGE**")
            st.warning(f"**Confidence:** {confidence:.1%}")
            st.write(f"**Reason:** {message}")
            
            # Rejection reasons
            st.write("**Common Rejection Reasons:**")
            st.write("• 🚫 Human faces detected")
            st.write("• 🚫 Non-plant objects found")
            st.write("• 🚫 Not an apple leaf")
            st.write("• 🚫 Low classification confidence")

# API Testing Section
st.subheader("🌐 API Testing")
with st.expander("Test Flask API"):
    api_url = st.text_input("API URL", "http://localhost:5000/validate")
    
    if st.button("Test API") and uploaded_file:
        try:
            # Reset file pointer
            uploaded_file.seek(0)
            files = {'image': uploaded_file}
            response = requests.post(api_url, files=files)
            
            if response.status_code == 200:
                result = response.json()
                st.json(result)
            else:
                st.error(f"API Error: {response.status_code}")
        except Exception as e:
            st.error(f"Connection Error: {e}")

# System Information
with st.expander("🔧 System Information"):
    st.write("**Validation Pipeline:**")
    st.write("1. **Stage 1:** YOLO Object Detection (Content Filtering)")
    st.write("   - Rejects: humans, faces, non-plant objects")
    st.write("   - Model: YOLOv8n (COCO pretrained)")
    st.write("2. **Stage 2:** CNN Classification (Apple Leaf Confirmation)")
    st.write("   - Model: MobileNetV3 (fast, CPU-friendly)")
    st.write("   - Threshold: ≥80% confidence required")
    
    st.write("**Rejected Content:**")
    st.write("• 🚫 Human faces and people")
    st.write("• 🚫 Non-apple plant species")
    st.write("• 🚫 Fruits, flowers, other objects")
    st.write("• 🚫 Low-quality or unclear images")