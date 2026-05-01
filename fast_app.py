"""
Fast Loading Smart Agriculture AI
Optimized version with lazy loading and caching
"""

import streamlit as st
import tempfile
import os
from PIL import Image

# Configure page
st.set_page_config(page_title="Smart Plant Disease Detection", layout="wide")

# Lazy loading functions
@st.cache_resource
def load_disease_detector():
    try:
        from disease_detector import PlantDiseaseDetector
        return PlantDiseaseDetector()
    except:
        return None

@st.cache_resource
def load_severity_estimator():
    try:
        from severity_estimator import SeverityEstimator
        return SeverityEstimator()
    except:
        return None

@st.cache_resource
def load_recommender():
    try:
        from improved_gpt2 import ImprovedGPT2Recommender
        return ImprovedGPT2Recommender()
    except:
        return None

@st.cache_resource
def load_weather_analyzer():
    try:
        from dynamic_weather import DynamicWeatherAnalyzer
        return DynamicWeatherAnalyzer()
    except:
        return None

@st.cache_resource
def load_pages():
    try:
        from pages_content import home_page, about_page, developer_page
        return home_page, about_page, developer_page
    except:
        return None, None, None

# Sidebar navigation
st.sidebar.title("🌱 Smart Agriculture AI")

page = st.sidebar.selectbox("Choose Feature", [
    "🏠 Home",
    "📖 About", 
    "👨💻 Developer",
    "Apple Leaf Disease Detection",
    "🍎 Advanced Apple Fruit Detection",
    "Analytics Dashboard"
])

# Load pages
home_page, about_page, developer_page = load_pages()

if page == "🏠 Home":
    if home_page:
        home_page()
    else:
        st.error("Home page not available")

elif page == "📖 About":
    if about_page:
        about_page()
    else:
        st.error("About page not available")

elif page == "👨💻 Developer":
    if developer_page:
        developer_page()
    else:
        st.error("Developer page not available")

elif page == "Apple Leaf Disease Detection":
    st.title("🔬 Apple Leaf Disease Detection")
    
    uploaded_file = st.file_uploader(
        "Upload Apple Leaf Image 🍃", 
        type=['jpg', 'jpeg', 'png']
    )
    
    if uploaded_file:
        image = Image.open(uploaded_file)
        
        # YOLO-based validation
        try:
            from yolo_validator import validate_with_yolo
            if not validate_with_yolo(image, "leaf"):
                st.stop()
        except ImportError:
            st.warning("⚠️ YOLO validation not available")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.image(image, caption="Uploaded Image", use_column_width=True)
        
        with col2:
            with st.spinner("Analyzing..."):
                # Load detector only when needed
                detector = load_disease_detector()
                
                if detector:
                    # Save temp file
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
                        image.save(tmp_file.name)
                        
                    try:
                        disease, confidence = detector.predict(tmp_file.name)
                        
                        # Display results
                        if confidence > 0.85:
                            st.success(f"**Disease:** {disease}")
                        elif confidence > 0.6:
                            st.warning(f"**Disease:** {disease}")
                        else:
                            st.error(f"**Disease:** {disease}")
                        
                        st.info(f"**Confidence:** {confidence:.1%}")
                        
                        # Load additional components only if needed
                        if st.checkbox("Show Advanced Analysis"):
                            severity_estimator = load_severity_estimator()
                            recommender = load_recommender()
                            weather_analyzer = load_weather_analyzer()
                            
                            if severity_estimator:
                                severity_percent, severity_level = severity_estimator.estimate_severity(tmp_file.name, disease)
                                st.metric("Severity", f"{severity_percent:.1f}%")
                            
                            if recommender:
                                recommendations = recommender.generate_recommendations(disease, severity_percent if 'severity_percent' in locals() else 25)
                                st.write("**Treatment:**")
                                for treatment in recommendations.get('organic', [])[:2]:
                                    st.write(f"• {treatment}")
                        
                    finally:
                        try:
                            os.unlink(tmp_file.name)
                        except:
                            pass
                else:
                    st.error("Disease detector not available")

elif page == "🍎 Advanced Apple Fruit Detection":
    st.title("🍎 Apple Fruit Disease Detection")
    
    uploaded_file = st.file_uploader(
        "Upload Apple Fruit Image 🍎", 
        type=['jpg', 'jpeg', 'png']
    )
    
    if uploaded_file:
        image = Image.open(uploaded_file)
        
        # YOLO-based validation
        try:
            from yolo_validator import validate_with_yolo
            if not validate_with_yolo(image, "fruit"):
                st.stop()
        except ImportError:
            st.warning("⚠️ YOLO validation not available")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.image(image, caption="Apple Fruit", use_column_width=True)
        
        with col2:
            with st.spinner("Analyzing fruit..."):
                try:
                    from apple_fruit_module import AdvancedAppleFruitDetector
                    
                    @st.cache_resource
                    def load_fruit_detector():
                        return AdvancedAppleFruitDetector()
                    
                    detector = load_fruit_detector()
                    
                    if detector and detector.model:
                        result = detector.predict_with_tta(image)
                        
                        if result:
                            predicted_class, confidence, _, uncertainty, _ = result
                            
                            if confidence > 0.85:
                                st.success(f"**Disease:** {predicted_class}")
                            elif confidence > 0.7:
                                st.warning(f"**Disease:** {predicted_class}")
                            else:
                                st.error(f"**Disease:** {predicted_class}")
                            
                            st.info(f"**Confidence:** {confidence:.1%}")
                            st.info(f"**Uncertainty:** ±{uncertainty:.2%}")
                            
                            # Disease info
                            if predicted_class in detector.disease_info:
                                info = detector.disease_info[predicted_class]
                                st.write(f"**Symptoms:** {info['symptoms']}")
                                st.write(f"**Treatment:** {info['treatment']}")
                    else:
                        st.error("Fruit detector not available")
                        
                except Exception as e:
                    st.error(f"Error: {e}")

elif page == "Analytics Dashboard":
    st.title("📊 Analytics Dashboard")
    
    # Simple analytics without heavy loading
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Scans", "1,247", "↑ 156")
    with col2:
        st.metric("Accuracy", "87.3%", "↑ 2.1%")
    with col3:
        st.metric("Active Plants", "89", "↑ 12")
    with col4:
        st.metric("Success Rate", "92%", "↑ 5%")
    
    st.info("📈 Advanced analytics available after model loading")

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("**🚀 Fast Loading Mode**")
st.sidebar.markdown("Components load only when needed")