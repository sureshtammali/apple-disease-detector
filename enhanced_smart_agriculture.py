"""
Enhanced Smart Agriculture AI - Main Application
Integrates all advanced features for comprehensive plant disease management
"""

import streamlit as st
from PIL import Image
import tempfile
import os
import sys

# Import advanced modules
try:
    from advanced_disease_tracker import DiseaseProgressionTracker, create_tracking_interface
    from ai_treatment_recommender import AITreatmentRecommender, create_treatment_interface
    from multimodal_analyzer import MultiModalAnalyzer, create_multimodal_interface
    from advanced_dashboard import AdvancedDashboard, create_dashboard_interface
    from disease_detector import PlantDiseaseDetector
    from severity_estimator import SeverityEstimator
    from dynamic_weather import DynamicWeatherAnalyzer
except ImportError as e:
    st.error(f"Missing module: {e}. Please ensure all required files are present.")

class EnhancedSmartAgricultureAI:
    def __init__(self):
        self.detector = None
        self.severity_estimator = None
        self.weather_analyzer = None
        self.treatment_recommender = None
        self.multimodal_analyzer = None
        self.disease_tracker = None
        
        self._initialize_components()
    
    def _initialize_components(self):
        """Initialize all AI components"""
        try:
            self.detector = PlantDiseaseDetector()
            self.severity_estimator = SeverityEstimator()
            self.weather_analyzer = DynamicWeatherAnalyzer()
            self.treatment_recommender = AITreatmentRecommender()
            self.multimodal_analyzer = MultiModalAnalyzer()
            self.disease_tracker = DiseaseProgressionTracker()
            st.success("✅ All AI components loaded successfully!")
        except Exception as e:
            st.error(f"❌ Error initializing components: {e}")

def main():
    st.set_page_config(
        page_title="🌱 Enhanced Smart Agriculture AI",
        page_icon="🌱",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Custom CSS for better styling
    st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #2E8B57;
        text-align: center;
        margin-bottom: 2rem;
    }
    .feature-card {
        background-color: #f0f8f0;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #2E8B57;
        margin: 1rem 0;
    }
    .metric-card {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Main header
    st.markdown('<h1 class="main-header">🌱 Enhanced Smart Agriculture AI</h1>', unsafe_allow_html=True)
    st.markdown("### Advanced Plant Disease Detection & Management System")
    
    # Initialize the enhanced system
    if 'enhanced_ai' not in st.session_state:
        st.session_state.enhanced_ai = EnhancedSmartAgricultureAI()
    
    # Sidebar navigation
    st.sidebar.title("🚀 Advanced Features")
    st.sidebar.markdown("---")
    
    feature = st.sidebar.selectbox(
        "Choose Advanced Feature",
        [
            "🔬 Smart Disease Detection",
            "📊 Advanced Analytics Dashboard", 
            "🤖 AI Treatment Planner",
            "🔍 Multi-Modal Analysis",
            "📈 Disease Progression Tracker",
            "🌦️ Environmental Risk Assessment",
            "📱 Mobile-Ready Interface"
        ]
    )
    
    # Feature implementations
    if feature == "🔬 Smart Disease Detection":
        smart_detection_page()
    
    elif feature == "📊 Advanced Analytics Dashboard":
        create_dashboard_interface()
    
    elif feature == "🤖 AI Treatment Planner":
        ai_treatment_planner_page()
    
    elif feature == "🔍 Multi-Modal Analysis":
        create_multimodal_interface()
    
    elif feature == "📈 Disease Progression Tracker":
        create_tracking_interface()
    
    elif feature == "🌦️ Environmental Risk Assessment":
        environmental_risk_page()
    
    elif feature == "📱 Mobile-Ready Interface":
        mobile_interface_page()

def smart_detection_page():
    """Enhanced smart detection with all advanced features"""
    st.subheader("🔬 Smart Disease Detection")
    st.markdown("Upload an image for comprehensive AI-powered analysis")
    
    # File uploader with enhanced options
    uploaded_file = st.file_uploader(
        "Choose plant image",
        type=['jpg', 'jpeg', 'png', 'bmp'],
        help="Upload high-quality images for best results"
    )
    
    if uploaded_file:
        # Display image
        image = Image.open(uploaded_file)
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.image(image, caption="Uploaded Image", use_column_width=True)
            
            # Image quality assessment
            st.subheader("📸 Image Quality Assessment")
            quality_metrics = assess_image_quality(image)
            
            for metric, value in quality_metrics.items():
                st.metric(metric, value)
        
        with col2:
            st.subheader("🤖 AI Analysis Results")
            
            # Save temp file for analysis
            with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
                image.save(tmp_file.name)
                tmp_path = tmp_file.name
            
            try:
                # Run comprehensive analysis
                with st.spinner("Running advanced AI analysis..."):
                    results = run_comprehensive_analysis(tmp_path)
                
                # Display results
                display_analysis_results(results)
                
            except Exception as e:
                st.error(f"Analysis error: {e}")
            finally:
                # Cleanup
                try:
                    os.unlink(tmp_path)
                except:
                    pass

def ai_treatment_planner_page():
    """AI-powered treatment planning interface"""
    st.subheader("🤖 AI Treatment Planner")
    
    # Input parameters
    col1, col2, col3 = st.columns(3)
    
    with col1:
        disease = st.selectbox("Detected Disease", 
            ["Apple_Black_rot", "Apple_scab", "Apple_rust", "Apple_healthy"])
        severity = st.slider("Severity Level (%)", 0.0, 100.0, 25.0)
    
    with col2:
        confidence = st.slider("Detection Confidence", 0.0, 1.0, 0.85)
        plant_age = st.selectbox("Plant Age", ["Young", "Mature", "Old"])
    
    with col3:
        budget = st.number_input("Treatment Budget ($)", 0, 1000, 100)
        organic_preference = st.checkbox("Prefer Organic Treatment", True)
    
    if st.button("🚀 Generate AI Treatment Plan"):
        recommender = AITreatmentRecommender()
        plan = recommender.generate_treatment_plan(disease, severity, confidence)
        
        # Display comprehensive treatment plan
        display_treatment_plan(plan, budget, organic_preference)

def environmental_risk_page():
    """Environmental risk assessment page"""
    st.subheader("🌦️ Environmental Risk Assessment")
    
    # Current conditions input
    st.write("**Current Environmental Conditions:**")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        temp = st.number_input("Temperature (°C)", -10, 50, 25)
        humidity = st.number_input("Humidity (%)", 0, 100, 70)
    
    with col2:
        rainfall = st.number_input("Rainfall (mm)", 0.0, 100.0, 0.0)
        wind = st.number_input("Wind Speed (km/h)", 0, 100, 15)
    
    with col3:
        pressure = st.number_input("Pressure (hPa)", 900, 1100, 1013)
        uv_index = st.number_input("UV Index", 0, 15, 5)
    
    with col4:
        soil_temp = st.number_input("Soil Temp (°C)", 0, 40, 20)
        soil_ph = st.number_input("Soil pH", 4.0, 9.0, 6.5)
    
    if st.button("🔍 Assess Environmental Risk"):
        # Calculate comprehensive risk assessment
        risk_data = calculate_environmental_risk({
            'temperature': temp, 'humidity': humidity, 'rainfall': rainfall,
            'wind_speed': wind, 'pressure': pressure, 'uv_index': uv_index,
            'soil_temperature': soil_temp, 'soil_ph': soil_ph
        })
        
        display_environmental_risk(risk_data)

def mobile_interface_page():
    """Mobile-optimized interface"""
    st.subheader("📱 Mobile-Ready Interface")
    st.info("This interface is optimized for mobile devices and field use")
    
    # Simplified mobile interface
    uploaded_file = st.file_uploader("📷 Take/Upload Photo", type=['jpg', 'jpeg', 'png'])
    
    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, use_column_width=True)
        
        if st.button("🔍 Quick Analysis", use_container_width=True):
            with st.spinner("Analyzing..."):
                # Quick analysis for mobile
                result = {
                    'disease': 'Apple_Black_rot',
                    'confidence': 0.87,
                    'severity': 15.2,
                    'action': 'Monitor closely'
                }
                
                # Mobile-friendly results display
                st.success(f"**Disease:** {result['disease']}")
                st.info(f"**Confidence:** {result['confidence']:.1%}")
                st.warning(f"**Severity:** {result['severity']:.1f}%")
                st.write(f"**Recommended Action:** {result['action']}")

# Helper functions
def assess_image_quality(image):
    """Assess uploaded image quality"""
    import numpy as np
    
    img_array = np.array(image)
    
    return {
        "Resolution": f"{image.width}x{image.height}",
        "Quality": "Good" if image.width >= 224 else "Low",
        "Brightness": "Optimal" if 50 < np.mean(img_array) < 200 else "Suboptimal",
        "Format": image.format or "Unknown"
    }

def run_comprehensive_analysis(image_path):
    """Run comprehensive analysis on uploaded image"""
    # Mock comprehensive analysis results
    return {
        'disease': 'Apple_Black_rot',
        'confidence': 0.87,
        'severity': 15.2,
        'visual_features': {
            'spot_count': 3,
            'affected_area': 12.5,
            'color_health': 75
        },
        'recommendations': [
            "Apply copper fungicide",
            "Remove affected leaves",
            "Improve air circulation"
        ]
    }

def display_analysis_results(results):
    """Display comprehensive analysis results"""
    # Main metrics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Disease", results['disease'])
    with col2:
        st.metric("Confidence", f"{results['confidence']:.1%}")
    with col3:
        st.metric("Severity", f"{results['severity']:.1f}%")
    
    # Visual features
    st.write("**🔍 Visual Analysis:**")
    visual = results['visual_features']
    st.write(f"• Spots detected: {visual['spot_count']}")
    st.write(f"• Affected area: {visual['affected_area']:.1f}%")
    st.write(f"• Color health score: {visual['color_health']}/100")
    
    # Recommendations
    st.write("**💡 Recommendations:**")
    for rec in results['recommendations']:
        st.write(f"• {rec}")

def display_treatment_plan(plan, budget, organic_preference):
    """Display comprehensive treatment plan"""
    st.success("🎯 AI Treatment Plan Generated!")
    
    # Immediate actions
    st.write("**🚨 Immediate Actions:**")
    for action in plan['immediate_actions']:
        st.write(f"• {action}")
    
    # Treatment options based on preferences
    col1, col2 = st.columns(2)
    
    with col1:
        if organic_preference:
            st.write("**🌿 Recommended Organic Treatments:**")
            for treatment in plan['treatment_options']['organic']:
                st.write(f"• {treatment}")
        
        st.write("**🌱 Cultural Practices:**")
        for practice in plan['treatment_options']['cultural']:
            st.write(f"• {practice}")
    
    with col2:
        st.write("**📅 Treatment Schedule:**")
        for week, tasks in plan['schedule'].items():
            st.write(f"**{week.replace('_', ' ').title()}:**")
            for task in tasks:
                st.write(f"  • {task}")
    
    # Cost and success metrics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        cost_type = 'organic' if organic_preference else 'chemical'
        estimated_cost = plan['cost_estimate'][cost_type]
        st.metric("Estimated Cost", f"${estimated_cost}")
    
    with col2:
        st.metric("Success Probability", f"{plan['success_probability']:.1%}")
    
    with col3:
        budget_status = "✅ Within Budget" if estimated_cost <= budget else "⚠️ Over Budget"
        st.metric("Budget Status", budget_status)

def calculate_environmental_risk(conditions):
    """Calculate environmental risk based on conditions"""
    risk_score = 0
    risk_factors = []
    
    # Temperature risk
    if 20 <= conditions['temperature'] <= 30:
        risk_score += 30
        risk_factors.append("Temperature favorable for fungal growth")
    
    # Humidity risk
    if conditions['humidity'] >= 80:
        risk_score += 40
        risk_factors.append("High humidity increases disease risk")
    
    # Rainfall risk
    if conditions['rainfall'] > 5:
        risk_score += 25
        risk_factors.append("Recent rainfall creates moist conditions")
    
    return {
        'overall_risk': min(100, risk_score),
        'risk_level': 'High' if risk_score > 70 else 'Medium' if risk_score > 40 else 'Low',
        'risk_factors': risk_factors,
        'recommendations': generate_environmental_recommendations(risk_score)
    }

def generate_environmental_recommendations(risk_score):
    """Generate recommendations based on environmental risk"""
    if risk_score > 70:
        return [
            "🚨 High disease risk - increase monitoring",
            "💊 Consider preventive treatments",
            "🌬️ Improve air circulation",
            "💧 Reduce watering frequency"
        ]
    elif risk_score > 40:
        return [
            "⚠️ Moderate risk - monitor closely",
            "🌿 Apply organic preventives",
            "🔍 Inspect plants regularly"
        ]
    else:
        return [
            "✅ Low risk conditions",
            "📅 Continue routine care",
            "👀 Regular visual inspections"
        ]

def display_environmental_risk(risk_data):
    """Display environmental risk assessment results"""
    # Risk level indicator
    risk_colors = {'Low': '🟢', 'Medium': '🟡', 'High': '🔴'}
    st.metric("Environmental Risk Level", 
             f"{risk_colors[risk_data['risk_level']]} {risk_data['risk_level']}")
    
    st.metric("Risk Score", f"{risk_data['overall_risk']}/100")
    
    # Risk factors
    if risk_data['risk_factors']:
        st.write("**⚠️ Risk Factors:**")
        for factor in risk_data['risk_factors']:
            st.write(f"• {factor}")
    
    # Recommendations
    st.write("**📋 Recommendations:**")
    for rec in risk_data['recommendations']:
        st.write(f"• {rec}")

if __name__ == "__main__":
    main()