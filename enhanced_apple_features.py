# Enhanced Apple Detection Features
# This file contains additional advanced features for Apple fruit and leaf detection

import streamlit as st
import numpy as np
import cv2
from PIL import Image
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from datetime import datetime
import json

class AdvancedAppleAnalyzer:
    def __init__(self):
        self.analysis_history = []
        
    def analyze_apple_maturity(self, image_path):
        """Analyze apple maturity and harvest readiness"""
        try:
            image = Image.open(image_path)
            img_array = np.array(image)
            hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
            
            # Color analysis for maturity
            red_mature = cv2.inRange(hsv, (0, 120, 70), (10, 255, 255))
            yellow_ripe = cv2.inRange(hsv, (20, 100, 100), (30, 255, 255))
            green_unripe = cv2.inRange(hsv, (40, 50, 50), (80, 255, 255))
            
            total_pixels = img_array.shape[0] * img_array.shape[1]
            red_ratio = np.sum(red_mature > 0) / total_pixels
            yellow_ratio = np.sum(yellow_ripe > 0) / total_pixels
            green_ratio = np.sum(green_unripe > 0) / total_pixels
            
            # Maturity score calculation
            maturity_score = (red_ratio * 100) + (yellow_ratio * 70) + (green_ratio * 30)
            
            # Harvest recommendation
            if maturity_score > 80:
                harvest_status = "Ready for harvest"
                harvest_color = "🟢"
            elif maturity_score > 60:
                harvest_status = "Nearly ready (3-5 days)"
                harvest_color = "🟡"
            else:
                harvest_status = "Not ready (1-2 weeks)"
                harvest_color = "🔴"
                
            return {
                'maturity_score': maturity_score,
                'harvest_status': harvest_status,
                'harvest_color': harvest_color,
                'color_breakdown': {
                    'red_mature': red_ratio * 100,
                    'yellow_ripe': yellow_ratio * 100,
                    'green_unripe': green_ratio * 100
                }
            }
        except Exception as e:
            st.error(f"❌ Maturity analysis error: {e}")
            return {}
    
    def detect_apple_defects(self, image_path):
        """Detect physical defects in apples"""
        try:
            image = Image.open(image_path)
            img_array = np.array(image)
            
            # Convert to different color spaces for defect detection
            hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
            lab = cv2.cvtColor(img_array, cv2.COLOR_RGB2LAB)
            
            # Detect brown spots (bruises/rot)
            brown_defects = cv2.inRange(hsv, (10, 50, 20), (20, 255, 150))
            
            # Detect dark spots (scab/disease)
            dark_defects = cv2.inRange(hsv, (0, 0, 0), (180, 255, 50))
            
            # Calculate defect percentages
            total_pixels = img_array.shape[0] * img_array.shape[1]
            brown_defect_ratio = np.sum(brown_defects > 0) / total_pixels
            dark_defect_ratio = np.sum(dark_defects > 0) / total_pixels
            
            # Overall quality assessment
            total_defects = brown_defect_ratio + dark_defect_ratio
            
            if total_defects < 0.05:
                quality_grade = "Premium (Grade A)"
                quality_color = "🟢"
            elif total_defects < 0.15:
                quality_grade = "Good (Grade B)"
                quality_color = "🟡"
            else:
                quality_grade = "Poor (Grade C)"
                quality_color = "🔴"
            
            return {
                'quality_grade': quality_grade,
                'quality_color': quality_color,
                'total_defects': total_defects * 100,
                'defect_breakdown': {
                    'brown_spots': brown_defect_ratio * 100,
                    'dark_spots': dark_defect_ratio * 100
                }
            }
        except Exception as e:
            st.error(f"❌ Defect detection error: {e}")
            return {}
    
    def estimate_apple_size(self, image_path):
        """Estimate apple size and weight"""
        try:
            image = Image.open(image_path)
            img_array = np.array(image)
            
            # Convert to grayscale and find contours
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            contours, _ = cv2.findContours(gray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                # Find largest contour (assumed to be the apple)
                largest_contour = max(contours, key=cv2.contourArea)
                area_pixels = cv2.contourArea(largest_contour)
                
                # Estimate diameter (assuming circular shape)
                diameter_pixels = 2 * np.sqrt(area_pixels / np.pi)
                
                # Rough size estimation (assuming standard camera distance)
                # This is a simplified estimation - real implementation would need calibration
                estimated_diameter_cm = diameter_pixels * 0.1  # Rough conversion factor
                estimated_weight_g = (estimated_diameter_cm ** 3) * 0.5  # Rough weight estimation
                
                # Size classification
                if estimated_diameter_cm > 8:
                    size_class = "Large"
                elif estimated_diameter_cm > 6:
                    size_class = "Medium"
                else:
                    size_class = "Small"
                
                return {
                    'estimated_diameter': estimated_diameter_cm,
                    'estimated_weight': estimated_weight_g,
                    'size_class': size_class,
                    'pixel_area': area_pixels
                }
            else:
                return {'error': 'No apple detected for size estimation'}
                
        except Exception as e:
            st.error(f"❌ Size estimation error: {e}")
            return {}

class AppleLeafHealthAnalyzer:
    def __init__(self):
        pass
    
    def analyze_leaf_chlorophyll(self, image_path):
        """Analyze chlorophyll content in apple leaves"""
        try:
            image = Image.open(image_path)
            img_array = np.array(image)
            hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
            
            # Different shades of green for chlorophyll analysis
            dark_green = cv2.inRange(hsv, (40, 100, 50), (70, 255, 255))  # Healthy chlorophyll
            light_green = cv2.inRange(hsv, (35, 50, 100), (85, 150, 255))  # Moderate chlorophyll
            yellow_green = cv2.inRange(hsv, (25, 50, 100), (35, 255, 255))  # Low chlorophyll
            
            total_pixels = img_array.shape[0] * img_array.shape[1]
            dark_green_ratio = np.sum(dark_green > 0) / total_pixels
            light_green_ratio = np.sum(light_green > 0) / total_pixels
            yellow_green_ratio = np.sum(yellow_green > 0) / total_pixels
            
            # Chlorophyll index calculation
            chlorophyll_index = (dark_green_ratio * 100) + (light_green_ratio * 60) + (yellow_green_ratio * 20)
            
            # Health assessment
            if chlorophyll_index > 70:
                health_status = "Excellent"
                health_color = "🟢"
                recommendation = "Continue current nutrition program"
            elif chlorophyll_index > 50:
                health_status = "Good"
                health_color = "🟡"
                recommendation = "Monitor and consider light fertilization"
            else:
                health_status = "Poor"
                health_color = "🔴"
                recommendation = "Immediate nutrition intervention needed"
            
            return {
                'chlorophyll_index': chlorophyll_index,
                'health_status': health_status,
                'health_color': health_color,
                'recommendation': recommendation,
                'color_distribution': {
                    'dark_green': dark_green_ratio * 100,
                    'light_green': light_green_ratio * 100,
                    'yellow_green': yellow_green_ratio * 100
                }
            }
        except Exception as e:
            st.error(f"❌ Chlorophyll analysis error: {e}")
            return {}
    
    def detect_leaf_damage_patterns(self, image_path):
        """Detect specific damage patterns in apple leaves"""
        try:
            image = Image.open(image_path)
            img_array = np.array(image)
            hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
            
            # Different damage patterns
            brown_spots = cv2.inRange(hsv, (10, 50, 20), (20, 255, 150))  # Fungal damage
            yellow_patches = cv2.inRange(hsv, (20, 100, 100), (30, 255, 255))  # Nutrient deficiency
            white_spots = cv2.inRange(hsv, (0, 0, 200), (180, 30, 255))  # Powdery mildew
            
            total_pixels = img_array.shape[0] * img_array.shape[1]
            brown_ratio = np.sum(brown_spots > 0) / total_pixels
            yellow_ratio = np.sum(yellow_patches > 0) / total_pixels
            white_ratio = np.sum(white_spots > 0) / total_pixels
            
            damage_patterns = []
            if brown_ratio > 0.05:
                damage_patterns.append("Fungal infection suspected")
            if yellow_ratio > 0.1:
                damage_patterns.append("Nutrient deficiency indicated")
            if white_ratio > 0.03:
                damage_patterns.append("Powdery mildew possible")
            
            if not damage_patterns:
                damage_patterns.append("No significant damage patterns detected")
            
            return {
                'damage_patterns': damage_patterns,
                'damage_percentages': {
                    'brown_spots': brown_ratio * 100,
                    'yellow_patches': yellow_ratio * 100,
                    'white_spots': white_ratio * 100
                },
                'overall_damage': (brown_ratio + yellow_ratio + white_ratio) * 100
            }
        except Exception as e:
            st.error(f"❌ Damage pattern analysis error: {e}")
            return {}

class ComprehensiveDashboard:
    def __init__(self):
        self.apple_analyzer = AdvancedAppleAnalyzer()
        self.leaf_analyzer = AppleLeafHealthAnalyzer()
    
    def create_fruit_analysis_dashboard(self, image_path, disease, confidence):
        """Create comprehensive fruit analysis dashboard"""
        st.subheader("🍎 Comprehensive Fruit Analysis")
        
        # Get all analysis results
        maturity_data = self.apple_analyzer.analyze_apple_maturity(image_path)
        defect_data = self.apple_analyzer.detect_apple_defects(image_path)
        size_data = self.apple_analyzer.estimate_apple_size(image_path)
        
        # Display results in organized layout
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.write("**🌟 Maturity Analysis**")
            if maturity_data:
                st.metric("Maturity Score", f"{maturity_data['maturity_score']:.1f}%")
                st.write(f"{maturity_data['harvest_color']} {maturity_data['harvest_status']}")
        
        with col2:
            st.write("**🔍 Quality Assessment**")
            if defect_data:
                st.metric("Quality Grade", defect_data['quality_grade'])
                st.write(f"Defects: {defect_data['total_defects']:.1f}%")
        
        with col3:
            st.write("**📏 Size Estimation**")
            if size_data and 'estimated_diameter' in size_data:
                st.metric("Size Class", size_data['size_class'])
                st.write(f"Est. Diameter: {size_data['estimated_diameter']:.1f} cm")
                st.write(f"Est. Weight: {size_data['estimated_weight']:.0f} g")
        
        # Detailed charts
        if maturity_data and defect_data:
            st.subheader("📊 Detailed Analysis Charts")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Maturity breakdown chart
                maturity_colors = maturity_data['color_breakdown']
                fig = px.pie(
                    values=list(maturity_colors.values()),
                    names=list(maturity_colors.keys()),
                    title="Color Distribution (Maturity)"
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Quality assessment chart
                defect_breakdown = defect_data['defect_breakdown']
                fig = px.bar(
                    x=list(defect_breakdown.keys()),
                    y=list(defect_breakdown.values()),
                    title="Defect Analysis",
                    labels={'x': 'Defect Type', 'y': 'Percentage (%)'}
                )
                st.plotly_chart(fig, use_container_width=True)
    
    def create_leaf_analysis_dashboard(self, image_path, disease, confidence):
        """Create comprehensive leaf analysis dashboard"""
        st.subheader("🌿 Comprehensive Leaf Analysis")
        
        # Get all analysis results
        chlorophyll_data = self.leaf_analyzer.analyze_leaf_chlorophyll(image_path)
        damage_data = self.leaf_analyzer.detect_leaf_damage_patterns(image_path)
        
        # Display results
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**🌱 Chlorophyll Analysis**")
            if chlorophyll_data:
                st.metric("Chlorophyll Index", f"{chlorophyll_data['chlorophyll_index']:.1f}")
                st.write(f"{chlorophyll_data['health_color']} {chlorophyll_data['health_status']}")
                st.info(f"💡 {chlorophyll_data['recommendation']}")
        
        with col2:
            st.write("**🔍 Damage Pattern Analysis**")
            if damage_data:
                st.metric("Overall Damage", f"{damage_data['overall_damage']:.1f}%")
                st.write("**Detected Patterns:**")
                for pattern in damage_data['damage_patterns']:
                    st.write(f"• {pattern}")
        
        # Detailed visualization
        if chlorophyll_data and damage_data:
            st.subheader("📈 Leaf Health Visualization")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Chlorophyll distribution
                chlorophyll_dist = chlorophyll_data['color_distribution']
                fig = px.bar(
                    x=list(chlorophyll_dist.keys()),
                    y=list(chlorophyll_dist.values()),
                    title="Chlorophyll Distribution",
                    color=list(chlorophyll_dist.values()),
                    color_continuous_scale='Greens'
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Damage pattern breakdown
                damage_breakdown = damage_data['damage_percentages']
                fig = px.pie(
                    values=list(damage_breakdown.values()),
                    names=list(damage_breakdown.keys()),
                    title="Damage Pattern Distribution"
                )
                st.plotly_chart(fig, use_container_width=True)

# Export functions for use in main app
def enhance_apple_fruit_detection(image_path, disease, confidence):
    """Enhanced apple fruit detection with advanced features"""
    dashboard = ComprehensiveDashboard()
    dashboard.create_fruit_analysis_dashboard(image_path, disease, confidence)

def enhance_apple_leaf_detection(image_path, disease, confidence):
    """Enhanced apple leaf detection with advanced features"""
    dashboard = ComprehensiveDashboard()
    dashboard.create_leaf_analysis_dashboard(image_path, disease, confidence)